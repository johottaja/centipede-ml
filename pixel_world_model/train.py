"""Joint representation/dynamics training with EMA targets and resumable rollouts."""
import json
import random
import time
import uuid
from pathlib import Path
import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter
from pixel_world_model.config import validate
from pixel_world_model.data import SequenceDataset
from pixel_world_model.nets import JointWorldModel
from pixel_world_model.runtime import (CHECKPOINT_VERSION, Cancellation, atomic_save,
                                       load_checkpoint, device_for, emit, progress)


def preprocessing(data):
    return {k: data.meta[k] for k in ('resolution', 'frame_stack', 'frame_gap')}


def load_model(path, device='cpu'):
    ck = load_checkpoint(path, 'dynamics', device)
    model = JointWorldModel(**ck['architecture']).to(device)
    model.load_state_dict(ck['model'])
    model.eval()
    return model, ck


def batch_slices(length, batch):
    """Merge a singleton tail so variance is measured on at least two windows."""
    offset = 0
    while offset < length:
        end = min(offset + batch, length)
        if length - end == 1:
            end = length
        yield slice(offset, end)
        offset = end


def train(c, stage='dynamics'):
    if stage != 'dynamics':
        raise ValueError('Only joint dynamics training is supported.')
    validate(c, 'train-dynamics')
    cancel = Cancellation()
    random.seed(c['seed']); np.random.seed(c['seed']); torch.manual_seed(c['seed'])
    device = device_for(c['device'])
    emit('device', device=str(device))
    training = SequenceDataset(c['dataset'], 'train')
    validation = SequenceDataset(c['dataset'], 'validation')
    if len(training) < 2 or not len(validation):
        raise ValueError('Need at least two training transitions and one validation transition.')
    arch = dict(latent_dim=c['latent_dim'], img_size=training.meta['resolution'],
                hidden_width=c['hidden_width'], blocks=c['blocks'])
    model = JointWorldModel(**arch).to(device)
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(parameters, lr=c['dynamics_lr'])
    rng = np.random.default_rng(c['seed'])
    epoch = cursor = updates = 0
    order = None
    best = float('inf')
    train_sums, train_weights, train_count, history = {}, {}, 0, []
    run_id = str(uuid.uuid4())
    resume = c['dynamics_resume']
    if resume:
        ck = load_checkpoint(resume, 'dynamics', device)
        run_id = ck['run_id']
        if (ck['architecture'] != arch or ck['dataset_id'] != training.meta['id']
                or ck['preprocessing'] != preprocessing(training)):
            raise ValueError('Resume requires the original architecture, dataset, and preprocessing.')
        locked = ('dynamics_batch', 'horizon', 'ema_decay', 'variance_weight',
                  'covariance_weight', 'std_target', 'seed')
        if any(ck['config'][key] != c[key] for key in locked):
            raise ValueError('Resume requires unchanged batch, horizon, EMA, regularization, and seed.')
        model.load_state_dict(ck['model']); optimizer.load_state_dict(ck['optimizer'])
        for group in optimizer.param_groups:
            group['lr'] = c['dynamics_lr']
        epoch, cursor, updates, best, order = (ck[k] for k in ('epoch', 'cursor', 'updates', 'best', 'order'))
        if epoch > c['dynamics_epochs'] or (epoch == c['dynamics_epochs'] and cursor):
            raise ValueError('Increase the total epoch budget to resume this checkpoint.')
        rng.bit_generator.state = ck['numpy_rng']
        torch.set_rng_state(ck['torch_rng'].cpu())
        if device.type == 'cuda' and ck.get('cuda_rng') is not None:
            torch.cuda.set_rng_state_all([state.cpu() for state in ck['cuda_rng']])
        if device.type == 'mps' and ck.get('mps_rng') is not None:
            torch.mps.set_rng_state(ck['mps_rng'].cpu())
        train_sums, train_weights, train_count, history = (ck[k] for k in ('train_sums', 'train_weights', 'train_count', 'history'))
    output = Path(c['dynamics_output'])
    if (training.root.resolve().is_relative_to(output.resolve())
            or Path(__file__).resolve().is_relative_to(output.resolve())):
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
    # Rebuild portable history from the checkpoint when resuming, including into a new directory.
    (output / 'metrics.jsonl').write_text(''.join(json.dumps(item) + '\n' for item in history))

    def checkpoint(name):
        atomic_save(dict(version=CHECKPOINT_VERSION, stage='dynamics',
            model=model.state_dict(), optimizer=optimizer.state_dict(), architecture=arch, run_id=run_id,
            dataset_id=training.meta['id'], preprocessing=preprocessing(training), config=c,
            epoch=epoch, cursor=cursor, updates=updates, best=best, order=order,
            train_sums=train_sums, train_weights=train_weights, train_count=train_count, history=history,
            numpy_rng=rng.bit_generator.state, torch_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state_all() if device.type == 'cuda' else None,
            mps_rng=torch.mps.get_rng_state() if device.type == 'mps' else None), output / name)
        emit('checkpoint', path=str(output / name), epoch=epoch, updates=updates)

    start = time.monotonic()
    total = c['dynamics_epochs'] * len(training)
    initial_progress = epoch * len(training) + cursor
    with SummaryWriter(str(output / 'tensorboard'), flush_secs=10,
                       purge_step=updates + 1 if resume else None) as writer:
        def record(kind, metrics, **fields):
            event = dict(type=kind, updates=updates, **fields, **metrics)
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
        while epoch < c['dynamics_epochs'] and not cancel.cancelled:
            if order is None:
                order = training.sample_order(rng)
                train_sums, train_weights, train_count = {}, {}, 0
            model.train()
            for section in batch_slices(len(order) - cursor, c['dynamics_batch']):
                if cancel.cancelled:
                    break
                # cursor advances separately; the section offset is relative to the initial cursor.
                count = section.stop - section.start
                selected = order[cursor:cursor + count]
                frames, actions, mask = training.batch(selected, c['horizon'], device)
                optimizer.zero_grad(set_to_none=True)
                loss, metrics = model.objective(frames, actions, mask, c['variance_weight'],
                                               c['covariance_weight'], c['std_target'])
                if not torch.isfinite(loss):
                    raise ValueError('Non-finite objective; inspect data or lower the learning rate.')
                loss.backward()
                torch.nn.utils.clip_grad_norm_(parameters, 10, error_if_nonfinite=True)
                optimizer.step()
                model.update_target(c['ema_decay'])
                cursor += count; updates += 1; train_count += count
                for key, value in dict(loss=loss.item(), **metrics).items():
                    weight = mask.sum().item() if key == 'latent_mse' else count
                    train_sums[key] = train_sums.get(key, 0.) + value * weight
                    train_weights[key] = train_weights.get(key, 0.) + weight
                if updates % 10 == 0 or cursor == len(order) or time.monotonic() - last_report >= 2:
                    running = {key: value / max(train_weights[key], 1) for key, value in train_sums.items()}
                    current = epoch * len(training) + cursor
                    elapsed = time.monotonic() - start
                    record('progress', running, current=current, total=total, phase='dynamics',
                           epoch=epoch + 1, epoch_position=current / len(training), elapsed=elapsed,
                           eta=elapsed / max(current - initial_progress, 1) * (total - current),
                           steps_per_sec=(current - initial_progress) / max(elapsed, 1e-6))
                    writer.flush()
                    last_report = time.monotonic()
                del frames, actions, mask, loss
            if cancel.cancelled:
                break
            model.eval()
            sums, weights, count, rollout_sums = {}, {}, 0, {}
            val_start = time.monotonic()
            with torch.no_grad():
                for section in batch_slices(len(validation), c['dynamics_batch']):
                    if cancel.cancelled:
                        break
                    selected = validation.indices[section]
                    frames, actions, mask = validation.batch(selected, max(15, c['horizon']), device)
                    loss, metrics = model.objective(frames[:, :c['horizon'] + 1],
                        actions[:, :c['horizon']], mask[:, :c['horizon']], c['variance_weight'],
                        c['covariance_weight'], c['std_target'])
                    for key, value in dict(loss=loss.item(), **metrics).items():
                        weight = mask[:, :c['horizon']].sum().item() if key == 'latent_mse' else len(selected)
                        sums[key] = sums.get(key, 0.) + value * weight
                        weights[key] = weights.get(key, 0.) + weight
                    for key, (value, weight) in model.rollout_metrics(frames[:, :16], actions[:, :15], mask[:, :15]).items():
                        old_value, old_weight = rollout_sums.get(key, (0., 0.))
                        rollout_sums[key] = (old_value + value, old_weight + weight)
                    count += len(selected)
                    progress(val_start, count, len(validation), phase='validation')
            if cancel.cancelled:
                break
            metrics = {key: value / max(weights[key], 1) for key, value in sums.items()}
            metrics.update({key: value / max(weight, 1) for key, (value, weight) in rollout_sums.items()})
            if not all(np.isfinite(value) for value in metrics.values()):
                raise ValueError('Non-finite validation metrics.')
            epoch += 1; cursor = 0; order = None
            record('validation', metrics, epoch=epoch)
            if metrics['latent_mse'] < best:
                best = metrics['latent_mse']; checkpoint('best.pt')
            if epoch % c['checkpoint_frequency'] == 0:
                checkpoint(f'epoch_{epoch:04d}.pt')
            checkpoint('current.pt')
            writer.flush()
        checkpoint('cancelled.pt' if cancel.cancelled else 'final.pt')
        checkpoint('current.pt')
        writer.flush()
        emit('done', cancelled=cancel.cancelled, elapsed=time.monotonic() - start, epoch=epoch)


if __name__ == '__main__':
    from pixel_world_model.cli import main
    raise SystemExit(main())
