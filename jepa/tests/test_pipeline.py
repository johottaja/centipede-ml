"""Full Action-Conditioned JEPA integration: datasets, training, masking, resume, dashboard."""
import contextlib
import io
import json
import pickle
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch

from jepa.config import DEFAULTS, load, save, validate
from jepa.data import (
    EpochBatchSampler,
    FrameWriter,
    SequenceDataset,
    SequenceWindowDataset,
    make_sequence_loader,
    prepare_batch,
)
from jepa.model import ActionConditionedJEPA, PatchViTEncoder, patch_vicreg_loss
from jepa.runtime import VERSION, CHECKPOINT_VERSION, load_checkpoint
from jepa.train import batch_slices, load_model, resolve_amp_dtype, train


def fixture(root, *, include_rewards=True):
    root.mkdir()
    writer = FrameWriter(root, shard_size=3)
    episodes = []
    states, nexts, actions, rewards, ids, done = [], [], [], [], [], []
    for eid in range(3):
        first = writer.count
        for t in range(5):
            image = np.zeros((64, 64), dtype=np.uint8)
            image[8:24, 8 + t * 3:24 + t * 3] = 100 + eid * 50
            writer.add(image)
        begin = len(states)
        for t in range(4):
            states.append(first + t)
            nexts.append(first + t + 1)
            actions.append(t)
            rewards.append(0.1 * (t + 1) - (1.0 if t == 3 else 0.0))
            ids.append(eid)
            done.append(t == 3)
        episodes.append(dict(first_frame=first, start=begin, end=len(states),
                             split='validation' if eid == 2 else 'train'))
    writer.flush()
    payload = dict(states=states, nexts=nexts, actions=actions, episodes=ids,
                   terminals=done, sampled_indices=[0, 4, 8])
    if include_rewards:
        payload['rewards'] = np.asarray(rewards, dtype=np.float32)
    np.savez(root / 'transitions.npz', **payload)
    meta = dict(version=VERSION, id='fixture', resolution=64, frame_stack=4, frame_gap=4,
                shards=writer.shards, episodes=episodes, count=len(states),
                has_rewards=include_rewards)
    (root / 'manifest.json').write_text(json.dumps(meta))


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        fixture(self.root / 'data', include_rewards=True)
        self.c = DEFAULTS | dict(
            dataset=str(self.root / 'data'),
            device='cpu',
            resolution=64,
            patch_size=16,
            latent_dim=16,
            encoder_depth=1,
            encoder_heads=2,
            hidden_width=16,
            blocks=1,
            spatial_blocks=1,
            predictor_heads=2,
            dynamics_epochs=1,
            dynamics_batch=4,
            horizon=2,
            checkpoint_frequency=1,
            data_workers=0,
            dynamics_output=str(self.root / 'jepa'),
        )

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

    def test_sequence_reset_terminal_returns_and_legacy_dataset(self):
        data = SequenceDataset(self.root / 'data', gamma=0.9)
        self.assertEqual(len(data), 12)
        self.assertTrue(data.has_rewards)
        self.assertEqual(data.meta['episodes'][0]['behavior'], 'unknown')

        frames, actions, mask = data.sequence(2, 5)
        self.assertEqual(actions.tolist(), [2, 3, 0, 0, 0])
        self.assertEqual(mask.tolist(), [1, 1, 0, 0, 0])
        np.testing.assert_array_equal(frames[2], frames[3])

        # Verify discounted Monte-Carlo return computation for episode 0 (indices 0..3).
        sample = data.sequence_targets(2, 3)
        r2, r3 = 0.3, -0.6
        self.assertAlmostEqual(float(sample['returns'][0]), r2 + 0.9 * r3, places=5)
        self.assertAlmostEqual(float(sample['returns'][1]), r3, places=5)
        # Transition 3 is terminal, so next-state return at index 2 is 0.0 and valid for value training.
        self.assertAlmostEqual(float(sample['returns'][2]), 0.0, places=5)
        self.assertEqual(sample['value_mask'].tolist(), [1.0, 1.0, 0.0])

        train_ids = set(SequenceDataset(self.root / 'data', 'train').indices)
        val_ids = set(SequenceDataset(self.root / 'data', 'validation').indices)
        self.assertFalse(train_ids & val_ids)

        # Legacy rewardless dataset must still load and train cleanly.
        legacy_dir = self.root / 'legacy_data'
        fixture(legacy_dir, include_rewards=False)
        legacy_ds = SequenceDataset(legacy_dir, 'train')
        self.assertFalse(legacy_ds.has_rewards)
        ck = self.run_train(self.c | dict(dataset=str(legacy_dir), dynamics_output=str(self.root / 'legacy_run')))
        self.assertFalse(ck['has_rewards'])
        val_row = [row for row in ck['history'] if row['type'] == 'validation'][-1]
        self.assertEqual(val_row['reward_loss'], 0.0)
        self.assertGreater(val_row['continuation_loss'], 0.0)

    def test_uniform_episode_sampler_reproducible(self):
        data = SequenceDataset(self.root / 'data', 'train')
        left = data.sample_order(np.random.default_rng(3))
        right = data.sample_order(np.random.default_rng(3))
        np.testing.assert_array_equal(left, right)
        self.assertEqual(len(left), len(data))
        self.assertTrue(set(left) <= set(data.indices))

    def test_encoder_sizes(self):
        with torch.no_grad():
            for size in (64, 128, 192, 256):
                encoder = PatchViTEncoder(img_size=size, patch_size=16, embed_dim=16, depth=1, num_heads=2)
                n_patches = (size // 16) ** 2
                self.assertEqual(encoder(torch.zeros(2, 4, size, size)).shape, (2, n_patches, 16))

    def test_gradients_ema_and_collapse_penalty(self):
        model = ActionConditionedJEPA(
            latent_dim=16, img_size=64, patch_size=16, encoder_depth=1, encoder_heads=2,
            hidden_width=16, blocks=1, spatial_blocks=1, predictor_heads=2,
        )
        frames = torch.rand(3, 4, 4, 64, 64)
        actions = torch.tensor([[0, 1, 2], [4, 5, 6], [7, 8, 9]])
        mask = torch.ones(3, 3)
        loss, metrics = model.objective(frames, actions, mask)
        loss.backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.encoder.parameters()))
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.spatial_predictor.parameters()))
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.dynamics.parameters()))
        self.assertTrue(all(p.grad is None for p in model.target_encoder.parameters()))
        target = next(model.target_encoder.parameters())
        before = target.clone()
        with torch.no_grad():
            next(model.encoder.parameters()).add_(1)
        model.update_target(0.9)
        torch.testing.assert_close(target, before + 0.1)
        collapsed, _, _ = patch_vicreg_loss(torch.zeros(8, 4, 16))
        spread, _, _ = patch_vicreg_loss(torch.randn(64, 4, 16) * 2)
        self.assertGreater(collapsed.item(), spread.item())
        self.assertTrue(all(np.isfinite(value) for value in metrics.values()))
        model.train()
        self.assertFalse(model.target_encoder.training)

    def test_shared_validation_embeddings_and_tensor_metrics(self):
        model = ActionConditionedJEPA(
            latent_dim=16, img_size=64, patch_size=16, encoder_depth=1, encoder_heads=2,
            hidden_width=16, blocks=1, spatial_blocks=1, predictor_heads=2,
        ).eval()
        frames = torch.rand(3, 16, 4, 64, 64)
        actions = torch.randint(10, (3, 15))
        mask = torch.ones(3, 15)
        mask[0, 2:] = 0
        with torch.no_grad():
            expected_loss, expected = model.objective(
                frames[:, :4], actions[:, :3], mask[:, :3], mask_ratio=0.0
            )
            expected_rollout = model.rollout_metrics(frames, actions, mask)
            initial = model.encode(frames[:, 0])
            targets = model.future_targets(frames)
            with patch.object(model.encoder, 'forward', side_effect=AssertionError('encoded twice')), \
                 patch.object(model.target_encoder, 'forward', side_effect=AssertionError('encoded twice')):
                loss, metrics = model.objective(
                    frames[:, :4], actions[:, :3], mask[:, :3], mask_ratio=0.0,
                    embeddings=(initial, None, targets[:, :3]), tensor_metrics=True,
                )
                rollout = model.rollout_metrics(
                    frames, actions, mask, embeddings=(initial, targets), tensor_metrics=True,
                )
        torch.testing.assert_close(loss, expected_loss)
        for key, value in metrics.items():
            self.assertFalse(value.requires_grad)
            self.assertAlmostEqual(value.item(), expected[key], places=6)
        for key, pair in rollout.items():
            for value, expected_value in zip(pair, expected_rollout[key]):
                self.assertAlmostEqual(value.item(), expected_value, places=6)

    def test_mask_removes_padding_from_objective(self):
        model = ActionConditionedJEPA(
            latent_dim=16, img_size=64, patch_size=16, encoder_depth=1, encoder_heads=2,
            hidden_width=16, blocks=1, spatial_blocks=1, predictor_heads=2,
        ).eval()
        frames = torch.rand(2, 4, 4, 64, 64)
        actions = torch.zeros(2, 3, dtype=torch.long)
        mask = torch.tensor([[1., 0, 0], [1., 0, 0]])
        rewards = torch.tensor([[0.5, 0.0, 0.0], [0.2, 0.0, 0.0]])
        terminals = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        returns = torch.tensor([[0.5, 0.0, 0.0, 0.0], [0.2, 0.0, 0.0, 0.0]])
        g1 = torch.Generator().manual_seed(99)
        loss1, metrics1 = model.objective(
            frames, actions, mask, rewards=rewards, terminals=terminals,
            returns=returns, value_mask=mask, has_rewards=True, mask_generator=g1,
        )
        frames[:, 2:] = 20
        actions[:, 1:] = 9
        rewards[:, 1:] = 999.0
        terminals[:, 1:] = 1.0
        returns[:, 2:] = -999.0
        g2 = torch.Generator().manual_seed(99)
        loss2, metrics2 = model.objective(
            frames, actions, mask, rewards=rewards, terminals=terminals,
            returns=returns, value_mask=mask, has_rewards=True, mask_generator=g2,
        )
        torch.testing.assert_close(loss1, loss2)
        self.assertAlmostEqual(metrics1['latent_mse'], metrics2['latent_mse'], places=6)
        self.assertAlmostEqual(metrics1['reward_loss'], metrics2['reward_loss'], places=6)
        self.assertAlmostEqual(metrics1['continuation_loss'], metrics2['continuation_loss'], places=6)

    def test_one_epoch_artifacts_and_epoch_resume(self):
        c = self.c | dict(dynamics_epochs=2)
        expected = self.run_train(c)
        output = Path(c['dynamics_output'])
        self.assertEqual(expected['version'], CHECKPOINT_VERSION)
        self.assertEqual(expected['epoch'], 2)
        self.assertTrue(expected['has_rewards'])
        self.assertTrue((output / 'tensorboard').is_dir())
        for name in ('best.pt', 'current.pt', 'epoch_0001.pt', 'metrics.jsonl', 'run_config.json'):
            self.assertTrue((output / name).exists(), name)
        model, _ = load_model(output / 'final.pt')
        self.assertFalse(model.training)
        resumed_c = c | dict(dynamics_resume=str(output / 'epoch_0001.pt'),
                             dynamics_output=str(self.root / 'resumed'))
        actual = self.run_train(resumed_c)
        self.assert_same_model(expected, actual)
        validation = [row for row in actual['history'] if row['type'] == 'validation']
        self.assertEqual([row['epoch'] for row in validation], [1, 2])
        self.assertIn('spatial_mse', validation[-1])
        self.assertIn('reward_loss', validation[-1])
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
        original = ActionConditionedJEPA.update_target

        def stop_after_one(model, decay):
            original(model, decay)
            cancel.cancelled = True

        with patch('jepa.train.Cancellation', return_value=cancel), \
             patch.object(ActionConditionedJEPA, 'update_target', stop_after_one), \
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
        original = ActionConditionedJEPA.rollout_metrics

        def stop(model, *args):
            result = original(model, *args)
            cancel.cancelled = True
            return result

        c = self.c | dict(dynamics_output=str(self.root / 'cancelled_validation'))
        with patch('jepa.train.Cancellation', return_value=cancel), \
             patch.object(ActionConditionedJEPA, 'rollout_metrics', stop), \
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
            batch = data.training_batch(data.indices, 3, 'cpu')
            _, expected = model.objective(batch['frames'], batch['actions'], batch['mask'], mask_ratio=0.0)
        recorded = [row for row in ck['history'] if row['type'] == 'validation'][-1]
        self.assertAlmostEqual(recorded['latent_mse'], expected['latent_mse'], places=6)

    def test_resume_guards_and_preserves_previous_run(self):
        self.run_train(self.c)
        ck = self.root / 'jepa' / 'final.pt'
        for override in (dict(horizon=3), dict(latent_dim=32), dict(dynamics_batch=2),
                         dict(mask_ratio=0.25), dict(encoder_depth=2)):
            with self.assertRaises(ValueError), contextlib.redirect_stdout(io.StringIO()):
                train(self.c | dict(dynamics_resume=str(ck)) | override)
        (self.root / 'jepa' / 'keep.txt').write_text('preserve')
        self.run_train(self.c)
        archived = list(self.root.glob('jepa-previous-*'))
        self.assertEqual(len(archived), 1)
        self.assertEqual((archived[0] / 'keep.txt').read_text(), 'preserve')
        torch.save(dict(version=3, stage='dynamics'), self.root / 'legacy.pt')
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
        for key, value in [
            ('horizon', 0), ('horizon', 101), ('dynamics_batch', 1),
            ('ema_decay', 1), ('ema_decay_end', 0.5), ('variance_weight', 0),
            ('covariance_weight', -1), ('dynamics_lr', float('nan')),
            ('resolution', 100), ('seed', -1), ('patch_size', 15),
            ('latent_dim', 14), ('mask_ratio', 1.0), ('plan_elites', 999),
            ('data_workers', -1), ('shard_cache_size', -1),
            ('precision', 'fp16'), ('compile', 1), ('preload_dataset', 'true'),
        ]:
            with self.assertRaises(ValueError, msg=f'{key}={value}'):
                validate(DEFAULTS | {key: value})
        self.assertEqual([(s.start, s.stop) for s in batch_slices(9, 4)], [(0, 4), (4, 9)])

    def test_shard_cache_and_uint8_preload_parity(self):
        small_cache = SequenceDataset(self.root / 'data', 'train', shard_cache_size=2, preload=False)
        full_cache = SequenceDataset(self.root / 'data', 'train', shard_cache_size=0, preload=False)
        preloaded = SequenceDataset(self.root / 'data', 'train', preload=True)

        self.assertEqual(small_cache.shard_cache_size, 2)
        self.assertGreaterEqual(full_cache.shard_cache_size, len(full_cache.meta['shards']))
        self.assertIsNotNone(preloaded._preload_tensor)
        self.assertEqual(preloaded._preload_tensor.dtype, torch.uint8)
        self.assertTrue(preloaded._preload_tensor.is_shared())

        for idx in small_cache.indices:
            ref = small_cache.sequence_targets(int(idx), 3)
            full = full_cache.sequence_targets(int(idx), 3)
            ram = preloaded.sequence_targets(int(idx), 3)
            self.assertEqual(ref['frames'].dtype, np.uint8)
            for key in ref:
                np.testing.assert_array_equal(ref[key], full[key])
                np.testing.assert_array_equal(ref[key], ram[key])

        self.assertLessEqual(len(small_cache.cache), 2)
        self.assertEqual(len(preloaded.cache), 0)

        # Pickling (as done by spawn DataLoader workers) clears mmap cache and keeps preload access working.
        unpickled_mmap = pickle.loads(pickle.dumps(small_cache))
        unpickled_ram = pickle.loads(pickle.dumps(preloaded))
        self.assertEqual(len(unpickled_mmap.cache), 0)
        np.testing.assert_array_equal(
            unpickled_mmap.sequence_targets(0, 3)['frames'],
            unpickled_ram.sequence_targets(0, 3)['frames'],
        )

    def test_uint8_transfer_and_dataloader_parity(self):
        ds = SequenceDataset(self.root / 'data', 'train', preload=True)
        window_ds = SequenceWindowDataset(ds, horizon=3)
        sample = window_ds[int(ds.indices[0])]
        self.assertEqual(sample['frames'].dtype, torch.uint8)

        sampler = EpochBatchSampler(ds.indices, batch_size=4)
        loader = make_sequence_loader(ds, horizon=3, batch_sampler=sampler, num_workers=0, pin_memory=False)
        raw_batches = list(loader)
        self.assertEqual(len(raw_batches), 2)
        self.assertEqual(raw_batches[0]['frames'].dtype, torch.uint8)

        direct = ds.training_batch(ds.indices[:4], 3, 'cpu', frame_dtype=torch.float32)
        prepared_fp32 = prepare_batch(raw_batches[0], torch.device('cpu'), frame_dtype=torch.float32, has_rewards=ds.has_rewards)
        prepared_bf16 = prepare_batch(raw_batches[0], torch.device('cpu'), frame_dtype=torch.bfloat16, has_rewards=ds.has_rewards)

        self.assertEqual(prepared_fp32['frames'].dtype, torch.float32)
        self.assertEqual(prepared_bf16['frames'].dtype, torch.bfloat16)
        torch.testing.assert_close(prepared_fp32['frames'], direct['frames'], rtol=0.0, atol=0.0)
        torch.testing.assert_close(prepared_bf16['frames'].float(), direct['frames'], rtol=1e-2, atol=1e-2)
        for key in ('actions', 'mask', 'rewards', 'terminals', 'returns', 'value_mask', 'v0_mask'):
            self.assertTrue(torch.equal(prepared_fp32[key], direct[key]), key)

    def test_multiworker_preload_and_exact_resume(self):
        expected = self.run_train(self.c | dict(data_workers=0, preload_dataset=False))
        multi = self.run_train(
            self.c | dict(data_workers=2, preload_dataset=True, dynamics_output=str(self.root / 'multi'))
        )
        self.assert_same_model(expected, multi)

        # Verify mid-epoch cancellation and resume with multi-worker DataLoader.
        cancelled_output = self.root / 'multi_cancel'
        c_multi = self.c | dict(data_workers=2, preload_dataset=True, dynamics_output=str(cancelled_output))

        class Cancel:
            cancelled = False

        cancel = Cancel()
        original = ActionConditionedJEPA.update_target

        def stop_after_one(model, decay):
            original(model, decay)
            cancel.cancelled = True

        with patch('jepa.train.Cancellation', return_value=cancel), \
             patch.object(ActionConditionedJEPA, 'update_target', stop_after_one), \
             contextlib.redirect_stdout(io.StringIO()):
            train(c_multi)
        resumed = self.run_train(c_multi | dict(dynamics_resume=str(cancelled_output / 'cancelled.pt')))
        self.assert_same_model(expected, resumed)

    def test_amp_resolution_bf16_step_parity_and_mps(self):
        self.assertIsNone(resolve_amp_dtype(torch.device('cpu'), 'auto'))
        self.assertEqual(resolve_amp_dtype(torch.device('cpu'), 'bf16'), torch.bfloat16)
        self.assertIsNone(resolve_amp_dtype(torch.device('cpu'), 'fp32'))
        with patch('torch.cuda.is_bf16_supported', return_value=True):
            self.assertEqual(resolve_amp_dtype(torch.device('cuda'), 'auto'), torch.bfloat16)
            self.assertEqual(resolve_amp_dtype(torch.device('cuda'), 'bf16'), torch.bfloat16)
            self.assertIsNone(resolve_amp_dtype(torch.device('cuda'), 'fp32'))
        with patch('torch.cuda.is_bf16_supported', return_value=False):
            self.assertIsNone(resolve_amp_dtype(torch.device('cuda'), 'auto'))
            with self.assertRaises(ValueError):
                resolve_amp_dtype(torch.device('cuda'), 'bf16')

        fp32_ck = self.run_train(self.c | dict(precision='fp32', dynamics_output=str(self.root / 'fp32')))
        bf16_ck = self.run_train(self.c | dict(precision='bf16', dynamics_output=str(self.root / 'bf16')))
        fp32_val = [row for row in fp32_ck['history'] if row['type'] == 'validation'][-1]
        bf16_val = [row for row in bf16_ck['history'] if row['type'] == 'validation'][-1]
        for key in ('loss', 'latent_mse', 'spatial_mse', 'reward_loss', 'continuation_loss'):
            self.assertTrue(np.isfinite(bf16_val[key]), key)
            self.assertAlmostEqual(fp32_val[key], bf16_val[key], delta=2e-2, msg=key)

        if torch.backends.mps.is_available():
            mps_ck = self.run_train(
                self.c | dict(device='mps', precision='bf16', dynamics_output=str(self.root / 'mps_bf16'))
            )
            mps_val = [row for row in mps_ck['history'] if row['type'] == 'validation'][-1]
            self.assertTrue(all(np.isfinite(v) for k, v in mps_val.items() if isinstance(v, (int, float))))

    def test_compile_submodules_and_cli_flags(self):
        model = ActionConditionedJEPA(
            latent_dim=16, img_size=64, patch_size=16, encoder_depth=1, encoder_heads=2,
            hidden_width=16, blocks=1, spatial_blocks=1, predictor_heads=2,
        )
        orig_keys = list(model.state_dict().keys())
        model.compile_submodules(backend='eager')
        self.assertEqual(list(model.state_dict().keys()), orig_keys)
        frames = torch.rand(3, 4, 4, 64, 64)
        actions = torch.randint(10, (3, 3))
        mask = torch.ones(3, 3)
        loss, _ = model.objective(frames, actions, mask)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))

        # Verify --compile flag wires into train() without breaking checkpoint state_dict keys.
        called = []

        def fake_compile(self_model, **kwargs):
            called.append(True)
            return self_model.compile_submodules.__wrapped__(self_model, backend='eager') if hasattr(
                self_model.compile_submodules, '__wrapped__'
            ) else self_model

        with patch.object(ActionConditionedJEPA, 'compile_submodules', fake_compile):
            ck = self.run_train(self.c | dict(compile=True, dynamics_output=str(self.root / 'compiled')))
        self.assertTrue(called)
        self.assertEqual(list(ck['model'].keys()), orig_keys)

        # Verify CLI parsing of boolean flags (--compile / --no-compile, --preload-dataset).
        from jepa import cli
        captured = {}
        with patch('jepa.train.train', side_effect=lambda cfg: captured.update(cfg)):
            rc = cli.main([
                'train-jepa',
                '--dataset', str(self.root / 'data'),
                '--dynamics-output', str(self.root / 'cli_out'),
                '--compile',
                '--preload-dataset',
                '--precision', 'bf16',
                '--data-workers', '2',
                '--shard-cache-size', '256',
            ])
        self.assertEqual(rc, 0)
        self.assertTrue(captured['compile'])
        self.assertTrue(captured['preload_dataset'])
        self.assertEqual(captured['precision'], 'bf16')
        self.assertEqual(captured['data_workers'], 2)
        self.assertEqual(captured['shard_cache_size'], 256)

    def test_dashboard_waiting_and_partial_line(self):
        from jepa.streamlit_inspector import read_metrics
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
            rows = [
                dict(type='progress', epoch=1, epoch_position=0.5, latent_mse=0.3,
                     spatial_mse=0.25, reward_loss=0.1, continuation_loss=0.05, value_loss=0.2,
                     loss=1.1, latent_std=0.8, below_target_fraction=0.2),
                dict(type='validation', epoch=1, latent_mse=0.2, spatial_mse=0.18,
                     reward_loss=0.08, continuation_loss=0.04, value_loss=0.15,
                     loss=0.9, latent_std=0.9, below_target_fraction=0.1,
                     persistence_mse_1=0.4, shuffled_action_mse_1=0.5),
            ]
            (output / 'metrics.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows))
            app.run(timeout=20)
            self.assertFalse(app.exception)
            self.assertEqual(len(app.metric), 4)
            self.assertTrue(app.dataframe)
            app.checkbox[0].check().run(timeout=20)
            self.assertFalse(app.exception)

    def test_four_game_frames_per_action(self):
        from jepa.pixels import make_rollout_env
        env = make_rollout_env()
        try:
            env.reset(seed=0)
            with patch.object(env._engine, 'step', wraps=env._engine.step) as steps:
                env.step(0)
                self.assertEqual(steps.call_count, 4)
        finally:
            env.close()

    def test_nonfinite_objective_raises_before_checkpoint(self):
        orig_objective = ActionConditionedJEPA.objective

        def nan_objective(self_model, *args, **kwargs):
            loss, metrics = orig_objective(self_model, *args, **kwargs)
            nan_loss = loss * float('nan')
            return nan_loss, metrics

        out = self.root / 'nan_run'
        with patch.object(ActionConditionedJEPA, 'objective', nan_objective), \
             contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(ValueError, 'Non-finite objective'):
                train(self.c | dict(dynamics_output=str(out)))
        self.assertFalse((out / 'final.pt').exists())
        self.assertFalse((out / 'best.pt').exists())


if __name__ == '__main__':
    unittest.main()
