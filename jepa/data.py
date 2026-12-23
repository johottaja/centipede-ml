"""Sharded frame storage. Stacks are reconstructed without crossing episode boundaries."""
import inspect
import json
import time
import uuid
from bisect import bisect_right
from pathlib import Path
from collections import OrderedDict
import numpy as np
import torch
from torch.utils.data import Dataset
from core.env import CentipedeEnv
from jepa.pixels import make_rollout_env, capture_frame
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
                    if done and not (terminated or truncated):
                        truncations[-1] = True
                result = None
                if done:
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
        for slot in range(min(c['collection_workers'], c['episodes'])):
            parent, child = context.Pipe()
            process = context.Process(target=_rollout_worker,
                                      args=(child, str(target), c['resolution'], c['episode_limit']))
            process.start()
            child.close()
            workers.append((parent, process))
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
                    if not (terminated or truncated) and not cancel.cancelled:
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
    signature = inspect.signature(CentipedeEnv.__init__)
    env_defaults = {k: p.default for k, p in signature.parameters.items() if k.startswith('reward_') or k == 'proximity_distance_tiles'}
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


class TransitionDataset(Dataset):
    def __init__(self, root, split=None):
        self.root = Path(root)
        self.meta = json.loads((self.root / 'manifest.json').read_text())
        if self.meta['version'] != VERSION or self.meta['frame_stack'] != 4 or self.meta['frame_gap'] != 4:
            raise ValueError('Incompatible dataset; recollect with this experiment.')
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
        self.cache = OrderedDict()

    def __len__(self):
        return len(self.indices)

    def frame(self, index):
        shard = bisect_right(self.starts, index)-1
        if shard not in self.cache:
            self.cache[shard] = np.load(self.root / self.meta['shards'][shard]['file'], mmap_mode='r')
            if len(self.cache) > 4:
                self.cache.popitem(last=False)
        self.cache.move_to_end(shard)
        return self.cache[shard][index-self.starts[shard]]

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
    def __init__(self, root, split=None, gamma=0.99):
        super().__init__(root, split)
        self.gamma = float(gamma)
        self.episode_indices = [np.arange(ep['start'], ep['end'], dtype=np.int64)
                                for ep in self.meta['episodes']
                                if (split is None or ep['split'] == split) and ep['end'] > ep['start']]
        # Internal terminal flags also bound a window, even in malformed old recordings.
        if np.any((self.transitions['actions'] < 0) | (self.transitions['actions'] >= 10)):
            raise ValueError('Dataset contains actions outside Discrete(10).')
        self.returns = self._compute_returns() if self.has_rewards else None

    def _compute_returns(self):
        rewards = self.transitions['rewards']
        terminals = self.transitions['terminals']
        returns = np.zeros(len(rewards), dtype=np.float32)
        for ep in self.meta['episodes']:
            running = 0.0
            for idx in range(ep['end'] - 1, ep['start'] - 1, -1):
                if terminals[idx]:
                    running = float(rewards[idx])
                else:
                    running = float(rewards[idx]) + self.gamma * running
                returns[idx] = running
        return returns

    def sample_order(self, rng):
        chosen = rng.integers(len(self.episode_indices), size=len(self.indices))
        return np.asarray([rng.choice(self.episode_indices[int(eid)]) for eid in chosen], dtype=np.int64)

    def sequence_targets(self, index, horizon):
        index = int(index)
        eid = int(self.transitions['episodes'][index])
        end = self.meta['episodes'][eid]['end']
        frames = [self.stack(int(self.transitions['states'][index]), eid)]
        actions = np.zeros(horizon, dtype=np.int64)
        mask = np.zeros(horizon, dtype=np.float32)
        rewards = np.zeros(horizon, dtype=np.float32)
        terminals = np.zeros(horizon, dtype=np.float32)
        returns = np.zeros(horizon + 1, dtype=np.float32)
        value_mask = np.zeros(horizon, dtype=np.float32)
        if self.returns is not None:
            returns[0] = self.returns[index]
        stopped = False
        for step in range(horizon):
            current = index + step
            if stopped or current >= end:
                frames.append(frames[-1])
                continue
            if int(self.transitions['episodes'][current]) != eid:
                raise ValueError('Dataset episode ranges are inconsistent.')
            frames.append(self.stack(int(self.transitions['nexts'][current]), eid))
            actions[step] = self.transitions['actions'][current]
            mask[step] = 1.0
            is_terminal = bool(self.transitions['terminals'][current])
            is_truncated = bool(self.transitions['truncations'][current]) if 'truncations' in self.transitions else False
            terminals[step] = 1.0 if is_terminal else 0.0
            if self.has_rewards:
                rewards[step] = float(self.transitions['rewards'][current])
                if is_terminal:
                    returns[step + 1] = 0.0
                    value_mask[step] = 1.0
                elif current + 1 < end and not is_truncated:
                    returns[step + 1] = self.returns[current + 1]
                    value_mask[step] = 1.0
            stopped = is_terminal or is_truncated
        return {
            'frames': np.stack(frames),
            'actions': actions,
            'mask': mask,
            'rewards': rewards,
            'terminals': terminals,
            'returns': returns,
            'value_mask': value_mask,
        }

    def sequence(self, index, horizon):
        sample = self.sequence_targets(index, horizon)
        return sample['frames'], sample['actions'], sample['mask']

    def batch(self, indices, horizon, device):
        rows = [self.sequence(i, horizon) for i in indices]
        frames = torch.as_tensor(np.stack([row[0] for row in rows]), device=device,
                                 dtype=torch.float32) / 255
        actions = torch.as_tensor(np.stack([row[1] for row in rows]), device=device)
        mask = torch.as_tensor(np.stack([row[2] for row in rows]), device=device)
        return frames, actions, mask

    def training_batch(self, indices, horizon, device):
        rows = [self.sequence_targets(i, horizon) for i in indices]
        return {
            'frames': torch.as_tensor(np.stack([row['frames'] for row in rows]), device=device,
                                      dtype=torch.float32) / 255.0,
            'actions': torch.as_tensor(np.stack([row['actions'] for row in rows]), device=device),
            'mask': torch.as_tensor(np.stack([row['mask'] for row in rows]), device=device),
            'rewards': torch.as_tensor(np.stack([row['rewards'] for row in rows]), device=device),
            'terminals': torch.as_tensor(np.stack([row['terminals'] for row in rows]), device=device),
            'returns': torch.as_tensor(np.stack([row['returns'] for row in rows]), device=device),
            'value_mask': torch.as_tensor(np.stack([row['value_mask'] for row in rows]), device=device),
            'has_rewards': self.has_rewards,
        }
