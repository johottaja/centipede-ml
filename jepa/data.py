"""Sharded frame storage. Stacks are reconstructed without crossing episode boundaries."""
import json
import os
import time
import uuid
from bisect import bisect_right
from pathlib import Path
from collections import OrderedDict
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from jepa.pixels import UNIT_REWARD_KWARGS, make_rollout_env, capture_frame
from jepa.runtime import Cancellation, device_for, emit, progress, VERSION


class FrameWriter:
    def __init__(self, root, shard_size=512, prefix="frames"):
        self.prefix = prefix
        self.root, self.size = Path(root), shard_size
        self.pending, self.shards, self.count = [], [], 0

    def add(self, frame):
        index = self.count
        self.pending.append(frame)
        self.count += 1
        if len(self.pending) == self.size:
            self.flush()
        return index

    def flush(self):
        if not self.pending:
            return
        name = f'{self.prefix}_{len(self.shards):05d}.npy'
        np.save(self.root / name, np.stack(self.pending))
        self.shards.append({'file': name, 'start': self.count-len(self.pending), 'count': len(self.pending)})
        self.pending.clear()


def episode_splits(episodes, validation_episodes, seed):
    rng = np.random.default_rng(np.random.SeedSequence([seed, 2]))
    validation = set(int(i) for i in rng.permutation(episodes)[:validation_episodes])
    return ['validation' if i in validation else 'train' for i in range(episodes)]


def behavior_modes(splits, seed):
    """Balance behaviors independently within each episode-level split."""
    modes = [''] * len(splits)
    rng = np.random.default_rng(np.random.SeedSequence([seed, 4]))
    for split in ('train', 'validation'):
        ids = np.asarray([i for i, value in enumerate(splits) if value == split])
        for position, eid in enumerate(rng.permutation(ids)):
            modes[int(eid)] = ('skilled', 'exploratory', 'persistent_random')[position % 3]
    return modes


class BehaviorPolicy:
    """Return None to request C51 inference, or an exploration action."""
    def __init__(self, mode, seed, eid, exploration, hold_max):
        self.mode, self.exploration, self.hold_max = mode, exploration, hold_max
        self.rng = np.random.default_rng(np.random.SeedSequence([seed, eid, 3]))
        self.remaining = 0
        self.action = 0

    def choose(self):
        if self.mode == 'persistent_random':
            if self.remaining == 0:
                self.action = int(self.rng.integers(10))
                self.remaining = int(self.rng.integers(1, self.hold_max + 1))
            self.remaining -= 1
            return self.action
        if self.mode == 'exploratory' and self.rng.random() < self.exploration:
            return int(self.rng.integers(10))
        return None


def _rollout_worker(pipe, target, resolution, limit):
    """CPU-only spawned worker; frame files never travel over IPC."""
    import traceback
    os.environ.setdefault('SDL_VIDEODRIVER', 'dummy')
    os.environ.setdefault('SDL_AUDIODRIVER', 'dummy')
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
    os.environ.setdefault('MKL_NUM_THREADS', '1')
    torch.set_num_threads(1)
    env = None
    try:
        env = make_rollout_env()
        while True:
            command, value = pipe.recv()
            if command == 'close':
                break
            if command == 'reset':
                eid, seed = value
                writer = FrameWriter(target, prefix=f'episode_{eid:06d}_frames')
                actions, rewards, terminals, truncations = [], [], [], []
                obs, _ = env.reset(seed=seed)
                writer.add(capture_frame(env, resolution))
                pipe.send(('ok', (obs, None)))
            elif command in ('step', 'finish'):
                done = command == 'finish'
                reason = 'cancelled'
                obs = None
                if command == 'step':
                    obs, reward, terminated, truncated, _ = env.step(value)
                    writer.add(capture_frame(env, resolution))
                    actions.append(value)
                    rewards.append(float(reward))
                    terminals.append(terminated)
                    truncations.append(truncated)
                    done = terminated or truncated or len(actions) >= limit
                    reason = 'terminal' if terminated else 'truncated' if truncated else 'safety_cap'
                result = None
                if done:
                    if actions and not terminals[-1]:
                        truncations[-1] = True
                    writer.flush()
                    result = (eid, writer.shards, actions, rewards, terminals, truncations, reason)
                pipe.send(('ok', (obs, result)))
    except BaseException:
        try:
            pipe.send(('error', traceback.format_exc()))
        except (BrokenPipeError, EOFError):
            pass
    finally:
        if env is not None:
            env.close()
        pipe.close()


def parallel_episodes(c, target, policy, cancel, report):
    """Batch inference centrally, and simulate/render/write in spawned processes."""
    import multiprocessing as mp
    from jepa.policy import greedy_actions
    modes = behavior_modes(episode_splits(c['episodes'], c['validation_episodes'], c['seed']), c['seed'])
    context = mp.get_context('spawn')
    workers, active = [], {}
    next_eid = 0
    played = 0
    last_report = time.monotonic()

    def receive(pipe):
        status, value = pipe.recv()
        if status == 'error':
            raise RuntimeError('Collection worker failed:\n' + value)
        return value

    def assign(slot):
        nonlocal next_eid
        eid = next_eid
        next_eid += 1
        pipe = workers[slot][0]
        pipe.send(('reset', (eid, c['seed'] + eid)))
        obs, _ = receive(pipe)
        active[slot] = [eid, obs, BehaviorPolicy(modes[eid], c['seed'], eid, c['exploration'], c['random_hold_max'])]

    try:
        worker_env = {
            'OMP_NUM_THREADS': '1',
            'OPENBLAS_NUM_THREADS': '1',
            'MKL_NUM_THREADS': '1',
            'SDL_VIDEODRIVER': 'dummy',
            'SDL_AUDIODRIVER': 'dummy',
        }
        saved_env = {key: os.environ.get(key) for key in worker_env}
        try:
            for key, value in worker_env.items():
                os.environ.setdefault(key, value)
            for slot in range(min(c['collection_workers'], c['episodes'])):
                parent, child = context.Pipe()
                process = context.Process(target=_rollout_worker,
                                          args=(child, str(target), c['resolution'], c['episode_limit']))
                process.start()
                child.close()
                workers.append((parent, process))
        finally:
            for key, prev in saved_env.items():
                if prev is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = prev
        for slot in range(len(workers)):
            assign(slot)
        while active:
            slots = list(active)
            if cancel.cancelled:
                for slot in slots:
                    workers[slot][0].send(('finish', None))
            else:
                chosen, greedy_slots = {}, []
                for slot in slots:
                    action = active[slot][2].choose()
                    if action is None:
                        greedy_slots.append(slot)
                    else:
                        chosen[slot] = action
                if greedy_slots:
                    predicted = greedy_actions(policy, np.stack([active[slot][1] for slot in greedy_slots]))
                    chosen.update(zip(greedy_slots, map(int, predicted), strict=True))
                for slot in slots:
                    workers[slot][0].send(('step', chosen[slot]))
            if not cancel.cancelled:
                played += len(slots)
            if time.monotonic() - last_report >= 1:
                report(played)
                last_report = time.monotonic()
            for slot in slots:
                obs, result = receive(workers[slot][0])
                if result is None:
                    active[slot][1] = obs
                else:
                    del active[slot]
                    yield result
                    if not cancel.cancelled and next_eid < c['episodes']:
                        assign(slot)
    finally:
        for pipe, process in workers:
            try:
                pipe.send(('close', None))
            except (BrokenPipeError, EOFError, OSError):
                pass
        for pipe, process in workers:
            process.join(timeout=5)
            if process.is_alive():
                process.terminate()
                process.join(timeout=5)
            pipe.close()


def collect(c):
    from jepa.policy import load_c51_policy, greedy_action, resolve_policy_model
    target = Path(c['dataset'])
    if target.exists() and any(target.iterdir()):
        raise ValueError('Dataset directory is not empty. Select a new directory to preserve existing data.')
    target.mkdir(parents=True, exist_ok=True)
    cancel = Cancellation()
    splits = episode_splits(c['episodes'], c['validation_episodes'], c['seed'])
    modes = behavior_modes(splits, c['seed'])
    device = device_for(c['device'])
    emit('device', device=str(device))
    policy_path = resolve_policy_model(c['policy_model'].removesuffix('.zip'))
    policy = load_c51_policy(policy_path, device)
    writer = FrameWriter(target)
    os.environ.setdefault('SDL_VIDEODRIVER', 'dummy')
    os.environ.setdefault('SDL_AUDIODRIVER', 'dummy')
    env = make_rollout_env() if c.get('collection_workers', 1) == 1 else None
    actions, rewards, states, nexts, episode_ids, terminals, truncations = [], [], [], [], [], [], []
    episodes = []
    start = time.monotonic()
    seed = c['seed']
    emit('start', phase='collection', total=c['episodes'],
         training_episodes=c['episodes']-c['validation_episodes'], validation_episodes=c['validation_episodes'])

    reported_played = 0

    def report(played=None):
        nonlocal reported_played
        reported_played = max(reported_played, len(actions) if played is None else played)
        progress(start, len(episodes), c['episodes'], phase='collection',
                 played_transitions=reported_played, stored_transitions=len(actions),
                 episode_seed=seed)

    try:
        if env is None:
            results = parallel_episodes(c, target, policy, cancel, report)
            try:
                for eid, shards, episode_actions, episode_rewards, episode_terminals, episode_truncations, reason in results:
                    if not episode_actions:
                        for shard in shards:
                            (target / shard['file']).unlink()
                        continue
                    seed = c['seed'] + eid
                    first, begin = writer.count, len(actions)
                    for shard in shards:
                        writer.shards.append(shard | {'start': shard['start'] + first})
                        writer.count += shard['count']
                    count = len(episode_actions)
                    actions.extend(episode_actions)
                    rewards.extend(episode_rewards)
                    states.extend(range(first, first + count))
                    nexts.extend(range(first + 1, first + count + 1))
                    episode_ids.extend([len(episodes)] * count)
                    terminals.extend(episode_terminals)
                    truncations.extend(episode_truncations)
                    episodes.append({'first_frame': first, 'start': begin, 'end': len(actions),
                                     'seed': seed, 'split': splits[eid], 'behavior': modes[eid],
                                     'ended_by': reason})
                    report()
            finally:
                results.close()
        else:
            for eid in range(c['episodes']):
                if cancel.cancelled:
                    break
                seed = c['seed'] + eid
                obs, _ = env.reset(seed=seed)
                first = writer.add(capture_frame(env, c['resolution']))
                current = first
                begin = len(actions)
                behavior = BehaviorPolicy(modes[eid], c['seed'], eid, c['exploration'], c['random_hold_max'])
                terminated = truncated = False
                for _ in range(c['episode_limit']):
                    if cancel.cancelled:
                        break
                    action = behavior.choose()
                    if action is None:
                        action = greedy_action(policy, obs)
                    obs, reward, terminated, truncated, _ = env.step(action)
                    nxt = writer.add(capture_frame(env, c['resolution']))
                    actions.append(action)
                    rewards.append(float(reward))
                    states.append(current)
                    nexts.append(nxt)
                    episode_ids.append(eid)
                    terminals.append(terminated)
                    truncations.append(truncated)
                    current = nxt
                    if len(actions) % 100 == 0:
                        report()
                    if terminated or truncated:
                        break
                if len(actions) > begin:
                    if not terminated:
                        truncations[-1] = True
                    episodes.append({'first_frame': first, 'start': begin, 'end': len(actions),
                                     'seed': seed, 'split': splits[eid], 'behavior': modes[eid],
                                     'ended_by': 'terminal' if terminated else 'truncated' if truncated else
                                                 'cancelled' if cancel.cancelled else 'safety_cap'})
                    report()
                else:
                    break
    finally:
        writer.flush()
        if env is not None:
            env.close()
    if len(episodes) < 2:
        emit('log', text='Partial dataset preserved, but at least two episodes are needed for training/validation.')
    # A cancelled prefix may contain only one of the preassigned splits.
    if cancel.cancelled and len(episodes) >= 2 and len({ep['split'] for ep in episodes}) == 1:
        replacement = 'validation' if episodes[0]['split'] == 'train' else 'train'
        episodes[-1]['split'] = replacement
        emit('log', text='Partial collection: reassigned the last episode to retain both splits.')
    np.savez(target / 'transitions.npz', actions=np.asarray(actions, dtype=np.int64),
             rewards=np.asarray(rewards, dtype=np.float32),
             states=np.asarray(states, dtype=np.int64), nexts=np.asarray(nexts, dtype=np.int64),
             episodes=np.asarray(episode_ids, dtype=np.int64),
             terminals=np.asarray(terminals, dtype=bool), truncations=np.asarray(truncations, dtype=bool))
    env_defaults = dict(UNIT_REWARD_KWARGS)
    meta = {'version': VERSION, 'id': str(uuid.uuid4()), 'resolution': c['resolution'],
            'frame_stack': 4, 'frame_gap': 4, 'shards': writer.shards, 'episodes': episodes,
            'policy_model': policy_path, 'environment_defaults': env_defaults, 'config': c,
            'count': len(actions), 'collection_mode': 'mixed_consecutive',
            'sampling': 'all_transitions', 'has_rewards': True, 'cancelled': cancel.cancelled}
    (target / 'manifest.json').write_text(json.dumps(meta, indent=2))
    report()
    emit('done', dataset=str(target), cancelled=cancel.cancelled, played_transitions=len(actions),
         stored_transitions=len(actions),
         training_episodes=sum(ep['split'] == 'train' for ep in episodes),
         validation_episodes=sum(ep['split'] == 'validation' for ep in episodes))


def batch_slices(length: int, batch: int):
    """Merge a singleton tail so variance is measured on at least two windows."""
    offset = 0
    while offset < length:
        end = min(offset + batch, length)
        if length - end == 1:
            end = length
        yield slice(offset, end)
        offset = end


def _effective_shard_cache_size(requested: int | None, num_shards: int) -> int:
    """Cap open shard mmaps below the OS file-descriptor limit to avoid EMFILE."""
    try:
        import resource
        soft, _ = resource.getrlimit(resource.RLIMIT_NOFILE)
        fd_cap = max(16, soft - 128) if soft > 0 else max(num_shards, 1)
    except (ImportError, ValueError, OSError):
        fd_cap = 256
    target = max(num_shards, 1) if (requested is None or requested <= 0) else int(requested)
    return max(1, min(target, fd_cap))


def _dataloader_worker_init(_worker_id: int) -> None:
    torch.set_num_threads(1)


class TransitionDataset(Dataset):
    def __init__(self, root, split=None, *, shard_cache_size: int = 1024, preload: bool = False):
        self.root = Path(root)
        self.meta = json.loads((self.root / 'manifest.json').read_text())
        if self.meta['version'] != VERSION or self.meta['frame_stack'] != 4 or self.meta['frame_gap'] != 4:
            raise ValueError('Incompatible dataset; recollect with this experiment.')
        if shard_cache_size < 0:
            raise ValueError('shard_cache_size must be nonnegative.')
        with np.load(self.root / 'transitions.npz') as data:
            self.transitions = {key: data[key] for key in data.files}
        self.has_rewards = 'rewards' in self.transitions
        eligible = np.arange(len(self.transitions['actions']))
        self.sample_indices = np.asarray(eligible, dtype=np.int64)
        if (len(self.sample_indices) == 0 or np.any(np.diff(self.sample_indices) <= 0) or
                self.sample_indices[0] < 0 or self.sample_indices[-1] >= len(self.transitions['actions'])):
            raise ValueError('Dataset contains no transitions; collect a nonempty dataset before training.')
        self.indices = np.asarray([i for i in self.sample_indices
                                   if split is None or self.meta['episodes'][int(self.transitions['episodes'][i])]['split'] == split], dtype=np.int64)
        for episode in self.meta['episodes']:
            episode.setdefault('behavior', 'unknown')
        self.starts = [shard['start'] for shard in self.meta['shards']]
        self.shard_cache_size = _effective_shard_cache_size(shard_cache_size, len(self.meta['shards']))
        self.preload = bool(preload)
        self.cache = OrderedDict()
        self._preload_tensor = None
        self._preload_array = None
        self._preload_offsets = None
        if self.preload:
            self._load_frames_into_memory(split)

    def _load_frames_into_memory(self, split) -> None:
        """Load needed uint8 shards into one shared-memory tensor for zero-copy worker access."""
        num_shards = len(self.meta['shards'])
        needed = set()
        if split is None:
            needed = set(range(num_shards))
        else:
            for ep in self.meta['episodes']:
                if ep['split'] != split or ep['end'] <= ep['start']:
                    continue
                ep_states = self.transitions['states'][ep['start']:ep['end']]
                ep_nexts = self.transitions['nexts'][ep['start']:ep['end']]
                min_frame = min(int(ep['first_frame']), int(ep_states.min()), int(ep_nexts.min()))
                max_frame = max(int(ep['first_frame']), int(ep_states.max()), int(ep_nexts.max()))
                start_shard = bisect_right(self.starts, min_frame) - 1
                end_shard = bisect_right(self.starts, max_frame) - 1
                needed.update(range(max(start_shard, 0), min(end_shard + 1, num_shards)))

        ordered_shards = sorted(needed)
        total_frames = sum(int(self.meta['shards'][s]['count']) for s in ordered_shards)
        res = int(self.meta['resolution'])
        offsets = np.full(num_shards, -1, dtype=np.int64)
        tensor = torch.empty((total_frames, res, res), dtype=torch.uint8)
        if total_frames > 0:
            tensor.share_memory_()
        array = tensor.numpy()
        cursor = 0
        for shard_idx in ordered_shards:
            shard = self.meta['shards'][shard_idx]
            data = np.asarray(np.load(self.root / shard['file']), dtype=np.uint8)
            count = len(data)
            array[cursor:cursor + count] = data
            offsets[shard_idx] = cursor
            cursor += count
        self._preload_tensor = tensor
        self._preload_array = array
        self._preload_offsets = offsets

    def __getstate__(self):
        state = self.__dict__.copy()
        # Never pickle open np.memmap handles or numpy views over shared tensors.
        state['cache'] = OrderedDict()
        state['_preload_array'] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.cache = OrderedDict()
        self._preload_array = self._preload_tensor.numpy() if self._preload_tensor is not None else None

    def __len__(self):
        return len(self.indices)

    def frame(self, index):
        shard = bisect_right(self.starts, index) - 1
        local = index - self.starts[shard]
        if self._preload_array is not None:
            offset = int(self._preload_offsets[shard])
            if offset >= 0:
                return self._preload_array[offset + local]
        arr = self.cache.get(shard)
        if arr is None:
            arr = np.load(self.root / self.meta['shards'][shard]['file'], mmap_mode='r')
            self.cache[shard] = arr
            if len(self.cache) > self.shard_cache_size:
                self.cache.popitem(last=False)
        elif len(self.cache) >= self.shard_cache_size:
            self.cache.move_to_end(shard)
        return arr[local]

    def stack(self, frame, episode):
        first = self.meta['episodes'][episode]['first_frame']
        return np.stack([self.frame(max(first, frame-offset)) for offset in (3, 2, 1, 0)])

    def raw(self, index):
        eid = int(self.transitions['episodes'][index])
        return (self.stack(int(self.transitions['states'][index]), eid),
                int(self.transitions['actions'][index]),
                self.stack(int(self.transitions['nexts'][index]), eid))

    def __getitem__(self, index):
        s, a, ns = self.raw(int(self.indices[index]))
        return torch.from_numpy(s.astype(np.float32)/255), a, torch.from_numpy(ns.astype(np.float32)/255)

    def trajectory(self, start, horizon):
        eid = int(self.transitions['episodes'][start])
        end = min(start+horizon, self.meta['episodes'][eid]['end'])
        return [self.raw(i) for i in range(start, end)]


class SequenceDataset(TransitionDataset):
    """All starts are eligible; pad at boundaries and mask missing futures."""
    def __init__(self, root, split=None, gamma=0.99, *, shard_cache_size: int = 1024, preload: bool = False):
        super().__init__(root, split, shard_cache_size=shard_cache_size, preload=preload)
        self.gamma = float(gamma)
        valid_episodes = [
            ep for ep in self.meta['episodes']
            if (split is None or ep['split'] == split) and ep['end'] > ep['start']
        ]
        self.episode_indices = [np.arange(ep['start'], ep['end'], dtype=np.int64) for ep in valid_episodes]
        self._episode_starts = np.asarray([int(ep['start']) for ep in valid_episodes], dtype=np.int64)
        self._episode_lengths = np.asarray(
            [int(ep['end']) - int(ep['start']) for ep in valid_episodes], dtype=np.int64
        )
        # Internal terminal flags also bound a window, even in malformed old recordings.
        if np.any((self.transitions['actions'] < 0) | (self.transitions['actions'] >= 10)):
            raise ValueError('Dataset contains actions outside Discrete(10).')
        if self.has_rewards:
            self.returns, self.return_valid = self._compute_returns()
        else:
            self.returns, self.return_valid = None, None

    def _compute_returns(self):
        rewards = self.transitions['rewards']
        terminals = self.transitions['terminals']
        returns = np.zeros(len(rewards), dtype=np.float32)
        return_valid = np.zeros(len(rewards), dtype=bool)
        for ep in self.meta['episodes']:
            start, end = int(ep['start']), int(ep['end'])
            if end <= start:
                continue
            ended_terminal = bool(terminals[end - 1])
            running = 0.0
            for idx in range(end - 1, start - 1, -1):
                if terminals[idx]:
                    running = float(rewards[idx])
                else:
                    running = float(rewards[idx]) + self.gamma * running
                returns[idx] = running
                if ended_terminal or (self.gamma ** (end - idx) <= 0.01):
                    return_valid[idx] = True
        return returns, return_valid

    def sample_order(self, rng):
        chosen = rng.integers(len(self._episode_starts), size=len(self.indices))
        return self._episode_starts[chosen] + rng.integers(0, self._episode_lengths[chosen])

    def sequence_targets(self, index, horizon):
        index = int(index)
        eid = int(self.transitions['episodes'][index])
        ep = self.meta['episodes'][eid]
        first = int(ep['first_frame'])
        end = int(ep['end'])
        res = int(self.meta['resolution'])

        frames = np.empty((horizon + 1, 4, res, res), dtype=np.uint8)
        fetched = {}

        def write_stack(slot: int, frame_idx: int) -> None:
            for k, offset in enumerate((3, 2, 1, 0)):
                fid = max(first, frame_idx - offset)
                img = fetched.get(fid)
                if img is None:
                    img = self.frame(fid)
                    fetched[fid] = img
                frames[slot, k] = img

        write_stack(0, int(self.transitions['states'][index]))
        actions = np.zeros(horizon, dtype=np.int64)
        mask = np.zeros(horizon, dtype=np.float32)
        rewards = np.zeros(horizon, dtype=np.float32)
        terminals = np.zeros(horizon, dtype=np.float32)
        returns = np.zeros(horizon + 1, dtype=np.float32)
        value_mask = np.zeros(horizon, dtype=np.float32)
        v0_mask = np.array(
            1.0 if (self.return_valid is not None and self.return_valid[index]) else 0.0,
            dtype=np.float32,
        )
        if self.returns is not None:
            returns[0] = self.returns[index]
        stopped = False
        has_truncations = 'truncations' in self.transitions
        for step in range(horizon):
            current = index + step
            if stopped or current >= end:
                frames[step + 1] = frames[step]
                continue
            if int(self.transitions['episodes'][current]) != eid:
                raise ValueError('Dataset episode ranges are inconsistent.')
            write_stack(step + 1, int(self.transitions['nexts'][current]))
            actions[step] = self.transitions['actions'][current]
            mask[step] = 1.0
            is_terminal = bool(self.transitions['terminals'][current])
            is_truncated = bool(self.transitions['truncations'][current]) if has_truncations else False
            terminals[step] = 1.0 if is_terminal else 0.0
            if self.has_rewards:
                rewards[step] = float(self.transitions['rewards'][current])
                if is_terminal:
                    returns[step + 1] = 0.0
                    value_mask[step] = 1.0
                elif current + 1 < end and not is_truncated and self.return_valid[current + 1]:
                    returns[step + 1] = self.returns[current + 1]
                    value_mask[step] = 1.0
            stopped = is_terminal or is_truncated
        return {
            'frames': frames,
            'actions': actions,
            'mask': mask,
            'rewards': rewards,
            'terminals': terminals,
            'returns': returns,
            'value_mask': value_mask,
            'v0_mask': v0_mask,
        }

    def sequence(self, index, horizon):
        sample = self.sequence_targets(index, horizon)
        return sample['frames'], sample['actions'], sample['mask']

    def batch(self, indices, horizon, device, *, frame_dtype: torch.dtype = torch.float32):
        dev = torch.device(device)
        non_blocking = dev.type == 'cuda'
        rows = [self.sequence(i, horizon) for i in indices]
        frames_u8 = torch.from_numpy(np.stack([row[0] for row in rows]))
        frames = frames_u8.to(device=dev, non_blocking=non_blocking).to(dtype=frame_dtype).div_(255.0)
        actions = torch.from_numpy(np.stack([row[1] for row in rows])).to(device=dev, non_blocking=non_blocking)
        mask = torch.from_numpy(np.stack([row[2] for row in rows])).to(device=dev, non_blocking=non_blocking)
        return frames, actions, mask

    def training_batch(self, indices, horizon, device, *, frame_dtype: torch.dtype = torch.float32):
        rows = [self.sequence_targets(i, horizon) for i in indices]
        raw_batch = {
            'frames': torch.from_numpy(np.stack([row['frames'] for row in rows])),
            'actions': torch.from_numpy(np.stack([row['actions'] for row in rows])),
            'mask': torch.from_numpy(np.stack([row['mask'] for row in rows])),
            'rewards': torch.from_numpy(np.stack([row['rewards'] for row in rows])),
            'terminals': torch.from_numpy(np.stack([row['terminals'] for row in rows])),
            'returns': torch.from_numpy(np.stack([row['returns'] for row in rows])),
            'value_mask': torch.from_numpy(np.stack([row['value_mask'] for row in rows])),
            'v0_mask': torch.from_numpy(np.stack([row['v0_mask'] for row in rows])),
            'has_rewards': self.has_rewards,
        }
        return prepare_batch(raw_batch, torch.device(device), frame_dtype=frame_dtype, has_rewards=self.has_rewards)


class SequenceWindowDataset(Dataset):
    """Map-style dataset yielding compact uint8 frame stacks and targets for DataLoader workers."""

    def __init__(self, dataset: SequenceDataset, horizon: int):
        self.dataset = dataset
        self.horizon = int(horizon)

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, transition_index: int) -> dict[str, torch.Tensor]:
        sample = self.dataset.sequence_targets(int(transition_index), self.horizon)
        return {
            'frames': torch.from_numpy(sample['frames']),
            'actions': torch.from_numpy(sample['actions']),
            'mask': torch.from_numpy(sample['mask']),
            'rewards': torch.from_numpy(sample['rewards']),
            'terminals': torch.from_numpy(sample['terminals']),
            'returns': torch.from_numpy(sample['returns']),
            'value_mask': torch.from_numpy(sample['value_mask']),
            'v0_mask': torch.from_numpy(sample['v0_mask']),
        }


class EpochBatchSampler:
    """Deterministic batch sampler preserving exact order, cursor resume, and singleton tail merging."""

    def __init__(self, order: np.ndarray | None = None, batch_size: int = 64, cursor: int = 0):
        self.batch_size = int(batch_size)
        self.batches: list[list[int]] = []
        if order is not None:
            self.set_order(order, cursor)

    def set_order(self, order: np.ndarray, cursor: int = 0) -> None:
        remaining = np.asarray(order[cursor:], dtype=np.int64)
        self.batches = [
            remaining[section].tolist()
            for section in batch_slices(len(remaining), self.batch_size)
        ]

    def __iter__(self):
        return iter(self.batches)

    def __len__(self) -> int:
        return len(self.batches)


def prepare_batch(
    batch: dict,
    device: torch.device,
    *,
    frame_dtype: torch.dtype = torch.float32,
    has_rewards: bool | None = None,
) -> dict:
    """Transfer a collated uint8 batch to device asynchronously and scale frames on device."""
    non_blocking = device.type == 'cuda'
    frames = batch['frames'].to(device=device, non_blocking=non_blocking)
    if frames.dtype == torch.uint8:
        frames = frames.to(dtype=frame_dtype).div_(255.0)
    elif frames.dtype != frame_dtype:
        frames = frames.to(dtype=frame_dtype)
    v0_mask = batch.get('v0_mask')
    return {
        'frames': frames,
        'actions': batch['actions'].to(device=device, non_blocking=non_blocking),
        'mask': batch['mask'].to(device=device, non_blocking=non_blocking),
        'rewards': batch['rewards'].to(device=device, non_blocking=non_blocking),
        'terminals': batch['terminals'].to(device=device, non_blocking=non_blocking),
        'returns': batch['returns'].to(device=device, non_blocking=non_blocking),
        'value_mask': batch['value_mask'].to(device=device, non_blocking=non_blocking),
        'v0_mask': (
            v0_mask.to(device=device, non_blocking=non_blocking)
            if v0_mask is not None
            else torch.ones(frames.shape[0], device=device, dtype=torch.float32)
        ),
        'has_rewards': batch.get('has_rewards', False) if has_rewards is None else has_rewards,
    }


def make_sequence_loader(
    dataset: SequenceDataset,
    horizon: int,
    batch_sampler: EpochBatchSampler,
    *,
    num_workers: int = 0,
    pin_memory: bool = False,
    persistent_workers: bool = True,
    prefetch_factor: int = 2,
) -> DataLoader:
    """Create a DataLoader yielding raw uint8 frame batches in exact batch_sampler order."""
    workers = max(int(num_workers), 0)
    kwargs = {
        'dataset': SequenceWindowDataset(dataset, horizon),
        'batch_sampler': batch_sampler,
        'num_workers': workers,
        'pin_memory': bool(pin_memory),
    }
    if workers > 0:
        kwargs['worker_init_fn'] = _dataloader_worker_init
        kwargs['persistent_workers'] = bool(persistent_workers)
        kwargs['prefetch_factor'] = int(prefetch_factor)
    return DataLoader(**kwargs)


def close_loader(loader: DataLoader | None) -> None:
    """Explicitly shut down persistent DataLoader workers if still running."""
    if loader is None:
        return
    iterator = getattr(loader, '_iterator', None)
    if iterator is not None and hasattr(iterator, '_shutdown_workers'):
        iterator._shutdown_workers()
        loader._iterator = None
