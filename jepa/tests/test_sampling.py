"""Mixed-policy collection, boundary flags, and worker-count reproducibility."""
import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from jepa.config import DEFAULTS
from jepa.data import (collect, FrameWriter, SequenceDataset, BehaviorPolicy,
                                    behavior_modes, episode_splits, parallel_episodes)
from jepa.pixels import UNIT_REWARD_KWARGS, make_rollout_env
from jepa.runtime import VERSION


class FakeEnv:
    def __init__(self, length=9, truncate=False):
        self.length, self.truncate = length, truncate
        self.closed = False

    def reset(self, seed):
        self.time = 0
        return np.zeros(1), {}

    def step(self, action):
        self.time += 1
        done = self.time == self.length
        return np.zeros(1), 0.25 * self.time, done and not self.truncate, done and self.truncate, {}

    def close(self):
        self.closed = True


class CollectionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.c = DEFAULTS | dict(dataset=str(self.root / 'data'), episodes=9,
            validation_episodes=3, collection_workers=1, episode_limit=20,
            resolution=64, device='cpu', seed=1000)

    def tearDown(self):
        self.temp.cleanup()

    def collect_fake(self, c=None, truncate=False):
        env = FakeEnv(truncate=truncate)
        with patch('jepa.data.make_rollout_env', return_value=env), \
             patch('jepa.data.capture_frame', side_effect=lambda e, r: np.full((r, r), e.time, dtype=np.uint8)), \
             patch('jepa.policy.resolve_policy_model', return_value='fake'), \
             patch('jepa.policy.load_c51_policy', return_value=object()), \
             patch('jepa.policy.greedy_action', return_value=9), \
             contextlib.redirect_stdout(io.StringIO()):
            collect(c or self.c)
        self.assertTrue(env.closed)
        return SequenceDataset((c or self.c)['dataset'])

    def test_balanced_behavior_and_exact_disjoint_splits(self):
        splits = episode_splits(500, 50, 0)
        self.assertEqual(splits.count('validation'), 50)
        modes = behavior_modes(splits, 0)
        for split in ('train', 'validation'):
            counts = [sum(s == split and m == mode for s, m in zip(splits, modes))
                      for mode in ('skilled', 'exploratory', 'persistent_random')]
            self.assertLessEqual(max(counts) - min(counts), 1)
        self.assertEqual(modes, behavior_modes(splits, 0))
        data = self.collect_fake()
        self.assertEqual(len(data), 81)
        self.assertNotIn('sampled_indices', data.transitions)
        self.assertIn('truncations', data.transitions)
        self.assertIn('rewards', data.transitions)
        self.assertTrue(data.has_rewards)
        self.assertTrue(data.meta['has_rewards'])
        self.assertAlmostEqual(float(data.transitions['rewards'][0]), 0.25, places=6)
        for ep in data.meta['episodes']:
            self.assertIn(ep['behavior'], modes)
            if ep['behavior'] == 'skilled':
                self.assertTrue(np.all(data.transitions['actions'][ep['start']:ep['end']] == 9))
            self.assertEqual(ep['ended_by'], 'terminal')
        self.assertEqual(data.meta['environment_defaults'], UNIT_REWARD_KWARGS)
        self.assertEqual(data.sequence(8, 5)[2].tolist(), [1, 0, 0, 0, 0])

    def test_rollout_env_uses_unit_scaled_rewards(self):
        env = make_rollout_env()
        try:
            for key, expected in UNIT_REWARD_KWARGS.items():
                self.assertEqual(getattr(env._engine, key), expected, key)
            env.reset(seed=0)
            _, reward, terminated, truncated, _ = env.step(0)
            self.assertFalse(terminated or truncated)
            self.assertEqual(reward, 0.0)
        finally:
            env.close()

    def test_truncation_separate_from_terminal(self):
        data = self.collect_fake(truncate=True)
        self.assertFalse(data.transitions['terminals'].any())
        self.assertEqual(data.transitions['truncations'].sum(), 9)
        self.assertEqual(data.sequence(7, 5)[2].tolist(), [1, 1, 0, 0, 0])

    def test_safety_cap_boundary_and_nonempty_directory_guard(self):
        data = self.collect_fake(self.c | dict(episode_limit=3))
        self.assertTrue(all(ep['ended_by'] == 'safety_cap' for ep in data.meta['episodes']))
        self.assertEqual(data.sequence(2, 4)[2].tolist(), [1, 0, 0, 0])
        with self.assertRaisesRegex(ValueError, 'not empty'):
            collect(self.c)

    def test_cancel_single_episode_preserves_partial_recording(self):
        class Cancel:
            cancelled = False
        cancel = Cancel()
        original = FakeEnv.step
        def stop(env, action):
            value = original(env, action)
            cancel.cancelled = True
            return value
        with patch('jepa.data.Cancellation', return_value=cancel), \
             patch.object(FakeEnv, 'step', stop):
            data = self.collect_fake()
        self.assertEqual(len(data), 1)
        self.assertTrue(data.meta['cancelled'])
        self.assertEqual(data.meta['episodes'][0]['ended_by'], 'cancelled')
        self.assertTrue(bool(data.transitions['truncations'][-1]))

    def test_parallel_cancel_sets_truncation_and_restores_env(self):
        class Cancel:
            cancelled = False

        cancel = Cancel()
        c = self.c | dict(episodes=4, validation_episodes=1, collection_workers=2, episode_limit=10)
        target = self.root / 'parallel_cancel'
        target.mkdir()
        calls = 0

        def fake_greedy(_policy, obs):
            nonlocal calls
            calls += 1
            if calls >= 1:
                cancel.cancelled = True
            return np.full(len(obs), 9)

        prev_omp = os.environ.get('OMP_NUM_THREADS')
        with patch('jepa.policy.greedy_actions', side_effect=fake_greedy):
            rows = list(parallel_episodes(c, target, object(), cancel, lambda *_: None))
        self.assertEqual(os.environ.get('OMP_NUM_THREADS'), prev_omp)
        nonempty = [row for row in rows if row[2]]
        self.assertTrue(nonempty)
        for _eid, _shards, _acts, _rews, terms, truncs, reason in nonempty:
            if not terms[-1]:
                self.assertTrue(truncs[-1], reason)

    def test_truncated_return_validity_masks_short_and_tail_transitions(self):
        root = self.root / 'trunc_returns'
        root.mkdir()
        writer = FrameWriter(root, shard_size=128)
        episodes = []
        states, nexts, actions, rewards, ids, terms, truncs = [], [], [], [], [], [], []
        # Ep 0: terminal length 10; Ep 1: short truncated length 10; Ep 2: long truncated length 60.
        specs = [
            ('train', 10, True, False),
            ('train', 10, False, True),
            ('validation', 60, False, True),
        ]
        for eid, (split, length, end_term, end_trunc) in enumerate(specs):
            first = writer.count
            for _ in range(length + 1):
                writer.add(np.zeros((64, 64), dtype=np.uint8))
            begin = len(states)
            for t in range(length):
                states.append(first + t)
                nexts.append(first + t + 1)
                actions.append(t % 10)
                rewards.append(1.0)
                ids.append(eid)
                terms.append(end_term and t == length - 1)
                truncs.append(end_trunc and t == length - 1)
            episodes.append(dict(first_frame=first, start=begin, end=len(states), split=split))
        writer.flush()
        np.savez(
            root / 'transitions.npz',
            states=np.asarray(states, dtype=np.int64),
            nexts=np.asarray(nexts, dtype=np.int64),
            actions=np.asarray(actions, dtype=np.int64),
            rewards=np.asarray(rewards, dtype=np.float32),
            episodes=np.asarray(ids, dtype=np.int64),
            terminals=np.asarray(terms, dtype=bool),
            truncations=np.asarray(truncs, dtype=bool),
        )
        meta = dict(
            version=VERSION, id='trunc-test', resolution=64, frame_stack=4, frame_gap=4,
            shards=writer.shards, episodes=episodes, count=len(states), has_rewards=True,
        )
        (root / 'manifest.json').write_text(json.dumps(meta))

        ds = SequenceDataset(root, gamma=0.9)
        # Ep 0 (terminal, 0..9): every transition valid.
        self.assertTrue(ds.return_valid[0:10].all())
        s0 = ds.sequence_targets(8, 3)
        self.assertEqual(float(s0['v0_mask']), 1.0)
        self.assertEqual(s0['value_mask'].tolist(), [1.0, 1.0, 0.0])

        # Ep 1 (short truncated, 10..19): 0.9**10 > 0.01, so all biased and masked out.
        self.assertFalse(ds.return_valid[10:20].any())
        s1 = ds.sequence_targets(10, 3)
        self.assertEqual(float(s1['v0_mask']), 0.0)
        self.assertEqual(s1['value_mask'].tolist(), [0.0, 0.0, 0.0])

        # Ep 2 (long truncated, 20..79): 0.9**44 <= 0.01 < 0.9**43.
        # Valid iff 80 - idx >= 44, i.e., idx <= 36.
        self.assertTrue(ds.return_valid[20:37].all())
        self.assertFalse(ds.return_valid[37:80].any())
        s_early = ds.sequence_targets(20, 3)
        self.assertEqual(float(s_early['v0_mask']), 1.0)
        self.assertEqual(s_early['value_mask'].tolist(), [1.0, 1.0, 1.0])
        s_boundary = ds.sequence_targets(35, 3)
        # current=35 -> next=36 (valid), current=36 -> next=37 (invalid), current=37 -> next=38 (invalid)
        self.assertEqual(float(s_boundary['v0_mask']), 1.0)
        self.assertEqual(s_boundary['value_mask'].tolist(), [1.0, 0.0, 0.0])
        s_tail = ds.sequence_targets(75, 3)
        self.assertEqual(float(s_tail['v0_mask']), 0.0)
        self.assertEqual(s_tail['value_mask'].tolist(), [0.0, 0.0, 0.0])

    def test_persistent_random_reproducible_and_holds(self):
        policies = [BehaviorPolicy('persistent_random', 3, 7, .3, 8) for _ in range(2)]
        left, right = ([p.choose() for _ in range(100)] for p in policies)
        self.assertEqual(left, right)
        self.assertTrue(all(0 <= a < 10 for a in left))
        self.assertGreater(sum(a == b for a, b in zip(left, left[1:])), 60)
        self.assertIsNone(BehaviorPolicy('skilled', 0, 0, 1, 8).choose())
        self.assertIsNotNone(BehaviorPolicy('exploratory', 0, 0, 1, 8).choose())

    def test_parallel_real_env_worker_count_reproducibility(self):
        # Real spawned CPU simulators, deterministic fake C51 batch predictions.
        class Cancel:
            cancelled = False
        c = self.c | dict(episodes=6, validation_episodes=3, episode_limit=4)
        def run(workers, target):
            target.mkdir()
            with patch('jepa.policy.greedy_actions', side_effect=lambda p, obs: np.full(len(obs), 9)):
                rows = list(parallel_episodes(c | dict(collection_workers=workers), target, object(), Cancel(), lambda *_: None))
            return {row[0]: row for row in rows}
        one = run(1, self.root / 'one')
        many = run(3, self.root / 'many')
        self.assertEqual(set(one), set(many))
        for eid in one:
            self.assertEqual(one[eid][2:], many[eid][2:])
            for a, b in zip(one[eid][1], many[eid][1]):
                np.testing.assert_array_equal(np.load(self.root / 'one' / a['file']),
                                              np.load(self.root / 'many' / b['file']))


if __name__ == '__main__':
    unittest.main()
