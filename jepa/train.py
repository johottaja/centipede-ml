"""Action-Conditioned JEPA training loop with EMA schedule, masking, and exact resume."""
from __future__ import annotations

import contextlib
import json
import random
import time
import uuid
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from jepa.config import validate
from jepa.data import (
    EpochBatchSampler,
    SequenceDataset,
    batch_slices,
    close_loader,
    make_sequence_loader,
    prepare_batch,
)
from jepa.model import ActionConditionedJEPA, ema_decay_schedule, metric_values
from jepa.runtime import (
    CHECKPOINT_VERSION,
    Cancellation,
    atomic_save,
    device_for,
    emit,
    load_checkpoint,
    progress,
)


def preprocessing(data) -> dict:
    return {k: data.meta[k] for k in ('resolution', 'frame_stack', 'frame_gap')}


def architecture_from_config(c: dict, resolution: int) -> dict:
    return {
        'latent_dim': c['latent_dim'],
        'img_size': resolution,
        'patch_size': c['patch_size'],
        'encoder_depth': c['encoder_depth'],
        'encoder_heads': c['encoder_heads'],
        'hidden_width': c['hidden_width'],
        'blocks': c['blocks'],
        'spatial_blocks': c['spatial_blocks'],
        'predictor_heads': c['predictor_heads'],
    }


def load_model(path, device='cpu') -> tuple[ActionConditionedJEPA, dict]:
    ck = load_checkpoint(path, 'dynamics', device)
    model = ActionConditionedJEPA(**ck['architecture']).to(device)
    model.load_state_dict(ck['model'])
    model.eval()
    return model, ck


def resolve_amp_dtype(device: torch.device, precision: str = 'auto') -> torch.dtype | None:
    """Return torch.bfloat16 when mixed precision should be active on device, or None for fp32."""
    if precision == 'fp32':
        return None
    if precision == 'bf16':
        if device.type == 'cuda' and not torch.cuda.is_bf16_supported():
            raise ValueError('CUDA device does not support bfloat16; choose fp32 or auto.')
        if device.type == 'mps' and not torch.amp.is_autocast_available('mps'):
            raise ValueError('MPS device does not support bfloat16 autocast; choose fp32 or auto.')
        return torch.bfloat16
    if precision == 'auto':
        if device.type == 'cuda' and torch.cuda.is_bf16_supported():
            return torch.bfloat16
        if device.type == 'mps' and torch.amp.is_autocast_available('mps'):
            return torch.bfloat16
        return None
    raise ValueError(f'Unknown precision mode: {precision}')


def autocast_context(device: torch.device, amp_dtype: torch.dtype | None):
    if amp_dtype is None:
        return contextlib.nullcontext()
    return torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=True)


def _weighted_means(sums: dict, weights: dict, device: torch.device) -> dict[str, float]:
    return metric_values(
        {key: value / torch.as_tensor(weights[key], device=device).clamp_min(1) for key, value in sums.items()}
    )


def _accumulate_metrics(sums: dict, weights: dict, metrics: dict, mask_sum, window_count: int) -> None:
    step_weighted = {'latent_mse', 'reward_loss', 'continuation_loss'}
    for key, value in metrics.items():
        weight = mask_sum if key in step_weighted else window_count
        sums[key] = sums.get(key, 0.0) + value * weight
        weights[key] = weights.get(key, 0.0) + weight


def _evaluate(
    model: ActionConditionedJEPA,
    validation: SequenceDataset,
    c: dict,
    device: torch.device,
    cancel: Cancellation,
    *,
    loader: DataLoader | None = None,
    amp_dtype: torch.dtype | None = None,
):
    model.eval()
    sums, weights, rollout_sums = {}, {}, {}
    count = 0
    val_start = time.monotonic()
    mask_rng_device = device if device.type == 'cuda' else torch.device('cpu')
    val_mask_rng = torch.Generator(device=mask_rng_device)
    val_mask_rng.manual_seed(c['seed'] + 100003)
    eval_horizon = max(15, c['horizon'])
    frame_dtype = amp_dtype if amp_dtype is not None else torch.float32
    owns_loader = loader is None
    if owns_loader:
        sampler = EpochBatchSampler(validation.indices, batch_size=c['dynamics_batch'])
        loader = make_sequence_loader(
            validation,
            eval_horizon,
            sampler,
            num_workers=c.get('data_workers', 0),
            pin_memory=device.type == 'cuda',
            persistent_workers=False,
        )

    try:
        with torch.no_grad():
            for raw_batch in loader:
                if cancel.cancelled:
                    return None
                batch = prepare_batch(
                    raw_batch, device, frame_dtype=frame_dtype, has_rewards=validation.has_rewards
                )
                frames = batch['frames']
                actions = batch['actions']
                mask = batch['mask']
                batch_count = int(frames.shape[0])
                h = c['horizon']

                need_spatial = c['mask_ratio'] > 0 and c['spatial_weight'] > 0
                with autocast_context(device, amp_dtype):
                    initial = model.encode(frames[:, 0])
                    if need_spatial:
                        all_targets = model.encode_all_targets(frames)
                        initial_target = all_targets[:, 0]
                        targets = all_targets[:, 1:]
                    else:
                        initial_target = None
                        targets = model.future_targets(frames)

                    loss, metrics = model.objective(
                        frames[:, :h + 1],
                        actions[:, :h],
                        mask[:, :h],
                        c['variance_weight'],
                        c['covariance_weight'],
                        c['std_target'],
                        mask_ratio=c['mask_ratio'],
                        mask_blocks=c['mask_blocks'],
                        spatial_weight=c['spatial_weight'],
                        task_weight=c['task_weight'],
                        rewards=batch['rewards'][:, :h],
                        terminals=batch['terminals'][:, :h],
                        returns=batch['returns'][:, :h + 1],
                        value_mask=batch['value_mask'][:, :h],
                        v0_mask=batch['v0_mask'],
                        has_rewards=batch['has_rewards'],
                        mask_generator=val_mask_rng,
                        embeddings=(initial, initial_target, targets[:, :h]),
                        tensor_metrics=True,
                    )
                    _accumulate_metrics(
                        sums, weights, {'loss': loss.detach(), **metrics}, mask[:, :h].sum(), batch_count
                    )

                    rollout = model.rollout_metrics(
                        frames[:, :16], actions[:, :15], mask[:, :15], (initial, targets[:, :15]), True
                    )
                for key, (value, weight) in rollout.items():
                    old_value, old_weight = rollout_sums.get(key, (0.0, 0.0))
                    rollout_sums[key] = (old_value + value, old_weight + weight)

                count += batch_count
                progress(val_start, count, len(validation), phase='validation')
                del raw_batch, batch
                if cancel.cancelled:
                    return None
    finally:
        if owns_loader:
            close_loader(loader)

    combined = _weighted_means(sums, weights, device)
    rollout_means = metric_values(
        {key: value / torch.as_tensor(weight, device=device).clamp_min(1) for key, (value, weight) in rollout_sums.items()}
    )
    combined.update(rollout_means)
    if not all(np.isfinite(value) for value in combined.values()):
        raise ValueError('Non-finite validation metrics.')
    return combined


def train(c: dict, stage: str = 'dynamics') -> None:
    if stage != 'dynamics':
        raise ValueError('Only joint JEPA dynamics training is supported.')
    validate(c, 'train-dynamics')
    cancel = Cancellation()
    random.seed(c['seed'])
    np.random.seed(c['seed'])
    torch.manual_seed(c['seed'])
    device = device_for(c['device'])
    amp_dtype = resolve_amp_dtype(device, c['precision'])
    frame_dtype = amp_dtype if amp_dtype is not None else torch.float32
    resolved_precision = 'bf16' if amp_dtype == torch.bfloat16 else 'fp32'
    if device.type == 'cuda':
        torch.set_float32_matmul_precision('high')
    emit('device', device=str(device), precision=resolved_precision, compiled=bool(c['compile']))

    training = SequenceDataset(
        c['dataset'],
        'train',
        shard_cache_size=c['shard_cache_size'],
        preload=c['preload_dataset'],
    )
    validation = SequenceDataset(
        c['dataset'],
        'validation',
        shard_cache_size=c['shard_cache_size'],
        preload=c['preload_dataset'],
    )
    if len(training) < 2 or not len(validation):
        raise ValueError('Need at least two training transitions and one validation transition.')
    if not training.has_rewards:
        emit('log', text='Dataset has no stored rewards; JEPA + continuation head will train, '
                         'while reward/value heads stay inactive until recollected with rewards.')

    arch = architecture_from_config(c, training.meta['resolution'])
    model = ActionConditionedJEPA(**arch).to(device)
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=c['dynamics_lr'], weight_decay=1e-4)

    rng = np.random.default_rng(c['seed'])
    mask_rng_device = device if device.type == 'cuda' else torch.device('cpu')
    mask_rng = torch.Generator(device=mask_rng_device)
    mask_rng.manual_seed(c['seed'] + 17)

    epoch = cursor = updates = 0
    order = None
    best = float('inf')
    train_sums, train_weights, train_count, history = {}, {}, 0, []
    run_id = str(uuid.uuid4())
    resume = c['dynamics_resume']

    if resume:
        ck = load_checkpoint(resume, 'dynamics', device)
        run_id = ck['run_id']
        if (
            ck['architecture'] != arch
            or ck['dataset_id'] != training.meta['id']
            or ck['preprocessing'] != preprocessing(training)
        ):
            raise ValueError('Resume requires the original architecture, dataset, and preprocessing.')
        locked = (
            'dynamics_batch', 'horizon', 'ema_decay', 'ema_decay_end',
            'mask_ratio', 'mask_blocks', 'spatial_weight', 'task_weight',
            'variance_weight', 'covariance_weight', 'std_target', 'seed',
        )
        if any(ck['config'].get(key) != c[key] for key in locked):
            raise ValueError('Resume requires unchanged batch, horizon, masking, EMA, regularization, and seed.')
        model.load_state_dict(ck['model'])
        optimizer.load_state_dict(ck['optimizer'])
        for group in optimizer.param_groups:
            group['lr'] = c['dynamics_lr']
        epoch, cursor, updates, best, order = (ck[k] for k in ('epoch', 'cursor', 'updates', 'best', 'order'))
        if epoch > c['dynamics_epochs'] or (epoch == c['dynamics_epochs'] and cursor):
            raise ValueError('Increase the total epoch budget to resume this checkpoint.')
        rng.bit_generator.state = ck['numpy_rng']
        torch.set_rng_state(ck['torch_rng'].cpu())
        if ck.get('mask_rng') is not None:
            saved_mask_rng = ck['mask_rng'].cpu()
            if saved_mask_rng.numel() == mask_rng.get_state().numel():
                mask_rng.set_state(saved_mask_rng)
        if device.type == 'cuda' and ck.get('cuda_rng') is not None:
            torch.cuda.set_rng_state_all([state.cpu() for state in ck['cuda_rng']])
        if device.type == 'mps' and ck.get('mps_rng') is not None:
            torch.mps.set_rng_state(ck['mps_rng'].cpu())
        train_sums, train_weights, train_count, history = (
            ck[k] for k in ('train_sums', 'train_weights', 'train_count', 'history')
        )

    if c['compile']:
        if device.type == 'mps':
            emit('log', text='torch.compile is skipped on MPS due to Metal inductor limitations; running eager.')
        else:
            model.compile_submodules()
            emit('log', text='Compiled JEPA submodules with torch.compile.')

    output = Path(c['dynamics_output'])
    if (
        training.root.resolve().is_relative_to(output.resolve())
        or Path(__file__).resolve().is_relative_to(output.resolve())
    ):
        raise ValueError('Run output must not contain the dataset or experiment source directory.')
    if output.exists() and any(output.iterdir()) and not resume:
        archived = output.with_name(f'{output.name}-previous-{time.time_ns()}')
        output.rename(archived)
        emit('log', text=f'Preserved previous run at {archived}')
    if resume and (output / 'current.pt').exists():
        existing = load_checkpoint(output / 'current.pt', 'dynamics', 'cpu')
        if existing['run_id'] != run_id:
            raise ValueError('Output belongs to another run; choose an empty output directory.')
    output.mkdir(parents=True, exist_ok=True)
    (output / 'run_config.json').write_text(json.dumps(c, indent=2) + '\n')
    (output / 'metrics.jsonl').write_text(''.join(json.dumps(item) + '\n' for item in history))

    def checkpoint(name: str) -> None:
        atomic_save(
            {
                'version': CHECKPOINT_VERSION,
                'stage': 'dynamics',
                'model': model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'architecture': arch,
                'run_id': run_id,
                'dataset_id': training.meta['id'],
                'preprocessing': preprocessing(training),
                'has_rewards': training.has_rewards,
                'config': c,
                'epoch': epoch,
                'cursor': cursor,
                'updates': updates,
                'best': best,
                'order': order,
                'train_sums': metric_values(train_sums),
                'train_weights': metric_values(train_weights),
                'train_count': train_count,
                'history': history,
                'numpy_rng': rng.bit_generator.state,
                'torch_rng': torch.get_rng_state(),
                'mask_rng': mask_rng.get_state().cpu(),
                'cuda_rng': torch.cuda.get_rng_state_all() if device.type == 'cuda' else None,
                'mps_rng': torch.mps.get_rng_state() if device.type == 'mps' else None,
            },
            output / name,
        )
        emit('checkpoint', path=str(output / name), epoch=epoch, updates=updates)

    start = time.monotonic()
    total = c['dynamics_epochs'] * len(training)
    updates_per_epoch = sum(1 for _ in batch_slices(len(training), c['dynamics_batch']))
    total_updates = max(c['dynamics_epochs'] * updates_per_epoch, 1)
    initial_progress = epoch * len(training) + cursor

    pin_memory = device.type == 'cuda'
    num_workers = int(c['data_workers'])
    train_sampler = EpochBatchSampler(batch_size=c['dynamics_batch'])
    train_loader = make_sequence_loader(
        training,
        c['horizon'],
        train_sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=num_workers > 0,
    )
    val_sampler = EpochBatchSampler(validation.indices, batch_size=c['dynamics_batch'])
    val_loader = make_sequence_loader(
        validation,
        max(15, c['horizon']),
        val_sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=num_workers > 0,
    )

    try:
        with SummaryWriter(
            str(output / 'tensorboard'),
            flush_secs=10,
            purge_step=updates + 1 if resume else None,
        ) as writer:
            def record(kind: str, metrics: dict, **fields) -> None:
                event = {'type': kind, 'updates': updates, **fields, **metrics}
                history.append(event)
                with (output / 'metrics.jsonl').open('a') as log:
                    log.write(json.dumps(event) + '\n')
                split = 'validation' if kind == 'validation' else 'train'
                for key, value in metrics.items():
                    writer.add_scalar(f'{key}/{split}', value, updates)
                emit(kind, **{k: v for k, v in event.items() if k != 'type'})

            writer.add_text('run/config', json.dumps(c, indent=2), updates)
            emit('start', stage='dynamics', total=total)
            for event in history:
                emit('history', event=event)
            last_report = time.monotonic()
            last_finite_check = updates

            while epoch < c['dynamics_epochs'] and not cancel.cancelled:
                if order is None:
                    order = training.sample_order(rng)
                    train_sums, train_weights, train_count = {}, {}, 0
                model.train()
                if cursor < len(order):
                    train_sampler.set_order(order, cursor)
                    for raw_batch in train_loader:
                        if cancel.cancelled:
                            break
                        batch = prepare_batch(
                            raw_batch, device, frame_dtype=frame_dtype, has_rewards=training.has_rewards
                        )
                        count = int(batch['frames'].shape[0])
                        optimizer.zero_grad(set_to_none=True)
                        with autocast_context(device, amp_dtype):
                            loss, metrics = model.objective(
                                batch['frames'],
                                batch['actions'],
                                batch['mask'],
                                c['variance_weight'],
                                c['covariance_weight'],
                                c['std_target'],
                                mask_ratio=c['mask_ratio'],
                                mask_blocks=c['mask_blocks'],
                                spatial_weight=c['spatial_weight'],
                                task_weight=c['task_weight'],
                                rewards=batch['rewards'],
                                terminals=batch['terminals'],
                                returns=batch['returns'],
                                value_mask=batch['value_mask'],
                                v0_mask=batch['v0_mask'],
                                has_rewards=batch['has_rewards'],
                                mask_generator=mask_rng,
                                tensor_metrics=True,
                            )
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(parameters, 10, error_if_nonfinite=False)
                        optimizer.step()

                        current_ema = ema_decay_schedule(updates, total_updates, c['ema_decay'], c['ema_decay_end'])
                        model.update_target(current_ema)
                        cursor += count
                        updates += 1
                        train_count += count
                        _accumulate_metrics(
                            train_sums, train_weights, {'loss': loss.detach(), **metrics}, batch['mask'].sum(), count
                        )

                        if updates % 100 == 0 or cursor == len(order) or time.monotonic() - last_report >= 2:
                            running = _weighted_means(train_sums, train_weights, device)
                            if not all(np.isfinite(v) for v in running.values()):
                                raise ValueError('Non-finite objective; inspect data or lower the learning rate.')
                            last_finite_check = updates
                            current = epoch * len(training) + cursor
                            elapsed = time.monotonic() - start
                            record(
                                'progress',
                                running,
                                current=current,
                                total=total,
                                phase='dynamics',
                                epoch=epoch + 1,
                                epoch_position=current / len(training),
                                ema_decay=current_ema,
                                elapsed=elapsed,
                                eta=elapsed / max(current - initial_progress, 1) * (total - current),
                                steps_per_sec=(current - initial_progress) / max(elapsed, 1e-6),
                            )
                            last_report = time.monotonic()
                        del raw_batch, batch, loss
                        if cancel.cancelled:
                            break

                if train_sums and last_finite_check != updates:
                    running = _weighted_means(train_sums, train_weights, device)
                    if not all(np.isfinite(v) for v in running.values()):
                        raise ValueError('Non-finite objective; inspect data or lower the learning rate.')
                    last_finite_check = updates

                if cancel.cancelled:
                    break

                val_metrics = _evaluate(
                    model, validation, c, device, cancel, loader=val_loader, amp_dtype=amp_dtype
                )
                if val_metrics is None or cancel.cancelled:
                    break
                epoch += 1
                cursor = 0
                order = None
                record('validation', val_metrics, epoch=epoch)
                if val_metrics['latent_mse'] < best:
                    best = val_metrics['latent_mse']
                    checkpoint('best.pt')
                if epoch % c['checkpoint_frequency'] == 0:
                    checkpoint(f'epoch_{epoch:04d}.pt')
                checkpoint('current.pt')
                writer.flush()

            checkpoint('cancelled.pt' if cancel.cancelled else 'final.pt')
            checkpoint('current.pt')
            writer.flush()
            emit('done', cancelled=cancel.cancelled, elapsed=time.monotonic() - start, epoch=epoch)
    finally:
        close_loader(train_loader)
        close_loader(val_loader)


if __name__ == '__main__':
    from jepa.cli import main
    raise SystemExit(main())
