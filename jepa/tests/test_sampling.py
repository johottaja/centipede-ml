"""Mixed-policy collection, boundary flags, and worker-count reproducibility."""
import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from jepa.config import DEFAULTS
from jepa.data import (collect, SequenceDataset, BehaviorPolicy,
                                    behavior_modes, episode_splits, parallel_episodes)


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
        self.assertEqual(data.sequence(8, 5)[2].tolist(), [1, 0, 0, 0, 0])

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
