"""Joint world-model invariants and collect/train/resume integration."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from pixel_world_model.config import DEFAULTS, load, save, validate
from pixel_world_model.data import FrameWriter, SequenceDataset
from pixel_world_model.nets import JointWorldModel, VisualEncoder, embedding_regularization
from pixel_world_model.runtime import VERSION, CHECKPOINT_VERSION, load_checkpoint
from pixel_world_model.train import batch_slices, train, load_model


def fixture(root):
    root.mkdir()
    writer = FrameWriter(root, shard_size=3)
    episodes = []
    states, nexts, actions, ids, done = [], [], [], [], []
    for eid in range(3):
        first = writer.count
        for t in range(5):
            image = np.zeros((64, 64), dtype=np.uint8)
            image[8:24, 8 + t * 3:24 + t * 3] = 100 + eid * 50
            writer.add(image)
        begin = len(states)
        for t in range(4):
            states.append(first + t); nexts.append(first + t + 1); actions.append(t)
            ids.append(eid); done.append(t == 3)
        episodes.append(dict(first_frame=first, start=begin, end=len(states),
                             split='validation' if eid == 2 else 'train'))
    writer.flush()
    # A legacy sparse selection must no longer discard most transitions.
    np.savez(root / 'transitions.npz', states=states, nexts=nexts, actions=actions,
             episodes=ids, terminals=done, sampled_indices=[0, 4, 8])
    meta = dict(version=VERSION, id='fixture', resolution=64, frame_stack=4, frame_gap=4,
                shards=writer.shards, episodes=episodes, count=len(states))
    (root / 'manifest.json').write_text(json.dumps(meta))


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        fixture(self.root / 'data')
        self.c = DEFAULTS | dict(dataset=str(self.root / 'data'), device='cpu', latent_dim=8,
                                dynamics_epochs=1, dynamics_batch=4, horizon=2,
                                hidden_width=16, checkpoint_frequency=1,
                                dynamics_output=str(self.root / 'joint'))

    def tearDown(self):
        self.temp.cleanup()

    def run_train(self, c):
        with contextlib.redirect_stdout(io.StringIO()):
            train(c)
        return load_checkpoint(Path(c['dynamics_output']) / 'final.pt', 'dynamics')

    def assert_same_model(self, expected, actual):
        self.assertEqual(expected['updates'], actual['updates'])
        for key, value in expected['model'].items():
            self.assertTrue(torch.equal(value, actual['model'][key]), key)

    def test_sequence_reset_terminal_and_legacy_selection(self):
        data = SequenceDataset(self.root / 'data')
        self.assertEqual(len(data), 12)
        self.assertEqual(data.meta['episodes'][0]['behavior'], 'unknown')
        frames, actions, mask = data.sequence(2, 5)
        self.assertEqual(actions.tolist(), [2, 3, 0, 0, 0])
        self.assertEqual(mask.tolist(), [1, 1, 0, 0, 0])
        np.testing.assert_array_equal(frames[2], frames[3])
        initial, _, _ = data.sequence(4, 2)
        for frame in initial[0]:
            np.testing.assert_array_equal(frame, data.frame(5))
        self.assertEqual(frames[2, -1].max(), 100)
        train_ids = set(SequenceDataset(self.root / 'data', 'train').indices)
        val_ids = set(SequenceDataset(self.root / 'data', 'validation').indices)
        self.assertFalse(train_ids & val_ids)

    def test_uniform_episode_sampler_reproducible(self):
        data = SequenceDataset(self.root / 'data', 'train')
        left = data.sample_order(np.random.default_rng(3))
        right = data.sample_order(np.random.default_rng(3))
        np.testing.assert_array_equal(left, right)
        self.assertEqual(len(left), len(data))
        self.assertTrue(set(left) <= set(data.indices))

    def test_encoder_sizes(self):
        with torch.no_grad():
            for size in (64, 84, 128, 192, 256):
                encoder = VisualEncoder(8, size)
                self.assertEqual(encoder(torch.zeros(2, 4, size, size)).shape, (2, 8))

    def test_gradients_ema_and_collapse_penalty(self):
        model = JointWorldModel(8, 64, 16, 2)
        frames = torch.rand(3, 4, 4, 64, 64)
        actions = torch.tensor([[0, 1, 2], [4, 5, 6], [7, 8, 9]])
        mask = torch.ones(3, 3)
        loss, metrics = model.objective(frames, actions, mask)
        loss.backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.encoder.parameters()))
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.dynamics.parameters()))
        self.assertTrue(all(p.grad is None for p in model.target_encoder.parameters()))
        target = next(model.target_encoder.parameters())
        before = target.clone()
        with torch.no_grad():
            next(model.encoder.parameters()).add_(1)
        model.update_target(.9)
        torch.testing.assert_close(target, before + .1)
        collapsed, _, _ = embedding_regularization(torch.zeros(8, 8))
        spread, _, _ = embedding_regularization(torch.randn(100, 8) * 2)
        self.assertGreater(collapsed.item(), spread.item())
        self.assertTrue(all(np.isfinite(value) for value in metrics.values()))
        model.train()
        self.assertFalse(model.target_encoder.training)

    def test_mask_removes_padding_from_objective(self):
        model = JointWorldModel(8, 64, 16, 2)
        frames = torch.rand(2, 4, 4, 64, 64)
        actions = torch.zeros(2, 3, dtype=torch.long)
        mask = torch.tensor([[1., 0, 0], [1., 0, 0]])
        loss1, metrics1 = model.objective(frames, actions, mask)
        frames[:, 2:] = 20
        actions[:, 1:] = 9
        loss2, metrics2 = model.objective(frames, actions, mask)
        torch.testing.assert_close(loss1, loss2)
        self.assertEqual(metrics1['latent_mse'], metrics2['latent_mse'])

    def test_one_epoch_artifacts_and_epoch_resume(self):
        c = self.c | dict(dynamics_epochs=2)
        expected = self.run_train(c)
        output = Path(c['dynamics_output'])
        self.assertEqual(expected['version'], CHECKPOINT_VERSION)
        self.assertEqual(expected['epoch'], 2)
        self.assertTrue((output / 'tensorboard').is_dir())
        for name in ('best.pt', 'current.pt', 'epoch_0001.pt', 'metrics.jsonl', 'run_config.json'):
            self.assertTrue((output / name).exists(), name)
        self.assertFalse((self.root / 'data' / 'latent_cache').exists())
        model, _ = load_model(output / 'final.pt')
        self.assertFalse(model.training)
        resumed_c = c | dict(dynamics_resume=str(output / 'epoch_0001.pt'),
                             dynamics_output=str(self.root / 'resumed'))
        actual = self.run_train(resumed_c)
        self.assert_same_model(expected, actual)
        validation = [row for row in actual['history'] if row['type'] == 'validation']
        self.assertEqual([row['epoch'] for row in validation], [1, 2])
        for horizon in (1, 5, 15):
            self.assertIn(f'persistence_mse_{horizon}', validation[-1])
            self.assertIn(f'shuffled_action_mse_{horizon}', validation[-1])

    def test_cancel_mid_epoch_resume_matches_uninterrupted(self):
        expected = self.run_train(self.c)
        cancelled_output = self.root / 'cancelled'
        c = self.c | dict(dynamics_output=str(cancelled_output))
        class Cancel:
            cancelled = False
        cancel = Cancel()
        original = JointWorldModel.update_target
        def stop_after_one(model, decay):
            original(model, decay)
            cancel.cancelled = True
        with patch('pixel_world_model.train.Cancellation', return_value=cancel), \
             patch.object(JointWorldModel, 'update_target', stop_after_one), \
             contextlib.redirect_stdout(io.StringIO()):
            train(c)
        checkpoint = load_checkpoint(cancelled_output / 'cancelled.pt', 'dynamics')
        self.assertEqual(checkpoint['cursor'], 4)
        self.assertEqual(checkpoint['updates'], 1)
        actual = self.run_train(c | dict(dynamics_resume=str(cancelled_output / 'cancelled.pt')))
        self.assert_same_model(expected, actual)

    def test_cancel_validation_restarts_without_extra_updates(self):
        expected = self.run_train(self.c)
        class Cancel:
            cancelled = False
        cancel = Cancel()
        original = JointWorldModel.rollout_metrics
        def stop(model, *args):
            result = original(model, *args)
            cancel.cancelled = True
            return result
        c = self.c | dict(dynamics_output=str(self.root / 'cancelled_validation'))
        with patch('pixel_world_model.train.Cancellation', return_value=cancel), \
             patch.object(JointWorldModel, 'rollout_metrics', stop), \
             contextlib.redirect_stdout(io.StringIO()):
            train(c)
        ck = load_checkpoint(Path(c['dynamics_output']) / 'cancelled.pt', 'dynamics')
        self.assertEqual(ck['cursor'], 8)
        actual = self.run_train(c | dict(dynamics_resume=str(Path(c['dynamics_output']) / 'cancelled.pt')))
        self.assert_same_model(expected, actual)

    def test_validation_mse_weights_only_valid_futures(self):
        c = self.c | dict(dynamics_batch=2, horizon=3)
        ck = self.run_train(c)
        model, _ = load_model(Path(c['dynamics_output']) / 'final.pt')
        data = SequenceDataset(c['dataset'], 'validation')
        with torch.no_grad():
            _, expected = model.objective(*data.batch(data.indices, 3, 'cpu'))
        recorded = [row for row in ck['history'] if row['type'] == 'validation'][-1]
        self.assertAlmostEqual(recorded['latent_mse'], expected['latent_mse'], places=6)

    def test_resume_guards_and_preserves_previous_run(self):
        self.run_train(self.c)
        ck = self.root / 'joint' / 'final.pt'
        for override in (dict(horizon=3), dict(latent_dim=16), dict(dynamics_batch=2)):
            with self.assertRaises(ValueError), contextlib.redirect_stdout(io.StringIO()):
                train(self.c | dict(dynamics_resume=str(ck)) | override)
        (self.root / 'joint' / 'keep.txt').write_text('preserve')
        self.run_train(self.c)
        archived = list(self.root.glob('joint-previous-*'))
        self.assertEqual(len(archived), 1)
        self.assertEqual((archived[0] / 'keep.txt').read_text(), 'preserve')
        torch.save(dict(version=VERSION, stage='dynamics'), self.root / 'legacy.pt')
        with self.assertRaisesRegex(ValueError, 'incompatible checkpoint'):
            load_checkpoint(self.root / 'legacy.pt', 'dynamics')

    def test_config_migration_validation_and_batch_tail(self):
        saved = self.root / 'settings.json'
        saved.write_text(json.dumps(dict(vae_checkpoint='old.pt', horizon=15, latent_dim=512,
                                        dynamics_output='old', device='cpu')))
        migrated = load(saved)
        self.assertEqual(migrated['latent_dim'], 512)
        self.assertEqual(migrated['horizon'], 5)
        self.assertEqual(migrated['dynamics_output'], DEFAULTS['dynamics_output'])
        save(migrated, saved)
        self.assertEqual(load(saved), migrated)
        for key, value in [('horizon', 0), ('horizon', 101), ('dynamics_batch', 1),
                           ('ema_decay', 1), ('variance_weight', 0), ('covariance_weight', -1),
                           ('dynamics_lr', float('nan')), ('resolution', 100), ('seed', -1)]:
            with self.assertRaises(ValueError):
                validate(DEFAULTS | {key: value})
        self.assertEqual([(s.start, s.stop) for s in batch_slices(9, 4)], [(0, 4), (4, 9)])

    def test_dashboard_waiting_and_partial_line(self):
        from pixel_world_model.streamlit_inspector import read_metrics
        path = self.root / 'metrics.jsonl'
        self.assertEqual(read_metrics(path), [])
        path.write_text('{"type":"progress","latent_mse":1}\n{"type":')
        self.assertEqual(len(read_metrics(path)), 1)

    def test_streamlit_dashboard_waits_and_renders_metrics(self):
        from streamlit.testing.v1 import AppTest
        import sys
        path = Path(__file__).resolve().parents[1] / 'streamlit_inspector.py'
        output = self.root / 'dashboard'
        output.mkdir()
        with patch.object(sys, 'argv', [str(path), '--output', str(output)]):
            app = AppTest.from_file(str(path)).run(timeout=20)
            self.assertFalse(app.exception)
            self.assertTrue(app.info)
            rows = [dict(type='progress', epoch=1, epoch_position=.5, latent_mse=.3,
                         loss=1.1, latent_std=.2, below_target_fraction=.9),
                    dict(type='validation', epoch=1, latent_mse=.2, loss=1.,
                         latent_std=.3, below_target_fraction=.8,
                         persistence_mse_1=.4, shuffled_action_mse_1=.5)]
            (output / 'metrics.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows))
            app.run(timeout=20)
            self.assertFalse(app.exception)
            self.assertEqual(len(app.metric), 4)
            self.assertTrue(app.dataframe)
            app.checkbox[0].check().run(timeout=20)
            self.assertFalse(app.exception)

    def test_four_game_frames_per_action(self):
        from pixel_world_model.pixels import make_rollout_env
        env = make_rollout_env()
        try:
            env.reset(seed=0)
            with patch.object(env._engine, 'step', wraps=env._engine.step) as steps:
                env.step(0)
                self.assertEqual(steps.call_count, 4)
        finally:
            env.close()


if __name__ == '__main__':
    unittest.main()
