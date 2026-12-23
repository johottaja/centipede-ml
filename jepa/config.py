"""Configuration for trajectory collection, Action-Conditioned JEPA training, and CEM play."""
from pathlib import Path
import json
import math

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
SETTINGS = ROOT / 'settings.json'

DEFAULTS = {
    # Data collection
    'policy_model': 'models/dqn_centipede',
    'dataset': 'jepa/data/jepa',
    'collection_workers': 4,
    'episodes': 500,
    'validation_episodes': 50,
    'resolution': 128,
    'exploration': 0.3,
    'random_hold_max': 8,
    'seed': 0,
    'episode_limit': 10000,
    # JEPA architecture
    'patch_size': 16,
    'latent_dim': 256,
    'encoder_depth': 4,
    'encoder_heads': 4,
    'hidden_width': 256,
    'blocks': 3,
    'spatial_blocks': 2,
    'predictor_heads': 4,
    # JEPA objective & optimization
    'horizon': 5,
    'mask_ratio': 0.5,
    'mask_blocks': 4,
    'spatial_weight': 1.0,
    'task_weight': 1.0,
    'dynamics_lr': 0.0001,
    'dynamics_batch': 64,
    'dynamics_epochs': 100,
    'ema_decay': 0.99,
    'ema_decay_end': 0.999,
    'variance_weight': 1.0,
    'covariance_weight': 0.04,
    'std_target': 1.0,
    'checkpoint_frequency': 5,
    'device': 'auto',
    'precision': 'auto',
    'compile': False,
    'data_workers': 4,
    'shard_cache_size': 1024,
    'preload_dataset': False,
    'dynamics_output': 'jepa/checkpoints/jepa',
    'dynamics_resume': '',
    # Latent-space CEM gameplay & evaluation
    'play_checkpoint': '',
    'plan_horizon': 8,
    'plan_samples': 64,
    'plan_elites': 12,
    'plan_iters': 3,
    'play_episodes': 5,
    'play_fps': 30,
}


def load(path=SETTINGS):
    values = DEFAULTS.copy()
    if Path(path).exists():
        saved = json.loads(Path(path).read_text())
        values.update({k: v for k, v in saved.items() if k in DEFAULTS})
        # Legacy horizon was an inspection setting, and old output/resume are incompatible.
        if 'vae_checkpoint' in saved:
            for key in ('horizon', 'dynamics_output', 'dynamics_resume'):
                values[key] = DEFAULTS[key]
    return values


def save(values, path=SETTINGS):
    Path(path).write_text(json.dumps(values, indent=2) + '\n')


def validate(c, command=None):
    for key, default in DEFAULTS.items():
        if isinstance(default, bool):
            if not isinstance(c[key], bool):
                raise ValueError(f'{key} must be a boolean')
            continue
        if isinstance(default, (int, float)):
            if isinstance(c[key], bool) or not math.isfinite(c[key]):
                raise ValueError(f'{key} must be finite')
        if isinstance(default, int) and int(c[key]) != c[key]:
            raise ValueError(f'{key} must be an integer')

    if c['seed'] < 0:
        raise ValueError('seed must be nonnegative')
    if c['data_workers'] < 0:
        raise ValueError('data_workers must be nonnegative')
    if c['shard_cache_size'] < 0:
        raise ValueError('shard_cache_size must be nonnegative')
    if c['device'] not in ('auto', 'cpu', 'mps', 'cuda'):
        raise ValueError('device must be auto, cpu, mps, or cuda')
    if c['precision'] not in ('auto', 'bf16', 'fp32'):
        raise ValueError('precision must be auto, bf16, or fp32')

    positive_ints = (
        'collection_workers', 'episodes', 'episode_limit', 'random_hold_max',
        'patch_size', 'latent_dim', 'encoder_depth', 'encoder_heads',
        'hidden_width', 'blocks', 'spatial_blocks', 'predictor_heads',
        'dynamics_epochs', 'checkpoint_frequency', 'horizon', 'mask_blocks',
        'plan_horizon', 'plan_iters', 'play_episodes', 'play_fps',
    )
    for key in positive_ints:
        if c[key] < 1:
            raise ValueError(f'{key} must be positive')

    if c['dynamics_batch'] < 2:
        raise ValueError('dynamics_batch must be at least 2 for variance regularization')
    if c['horizon'] > 100:
        raise ValueError('horizon must be between 1 and 100')
    if c['resolution'] not in (64, 84, 128, 192, 256):
        raise ValueError('resolution must be 64, 84, 128, 192, or 256')
    if c['resolution'] % c['patch_size'] != 0 or c['resolution'] // c['patch_size'] < 2:
        raise ValueError('patch_size must divide resolution with at least a 2x2 patch grid')
    if c['latent_dim'] % 4 != 0 or c['latent_dim'] % c['encoder_heads'] != 0:
        raise ValueError('latent_dim must be divisible by 4 and by encoder_heads')
    if c['hidden_width'] % 4 != 0 or c['hidden_width'] % c['predictor_heads'] != 0:
        raise ValueError('hidden_width must be divisible by 4 and by predictor_heads')

    if command in (None, 'collect') and not 1 <= c['validation_episodes'] < c['episodes']:
        raise ValueError('validation_episodes must be at least 1 and smaller than episodes')
    if not 0 <= c['exploration'] <= 1:
        raise ValueError('exploration must be in [0, 1]')
    if not 0 <= c['mask_ratio'] < 1:
        raise ValueError('mask_ratio must be in [0, 1)')
    if c['spatial_weight'] < 0 or c['task_weight'] < 0:
        raise ValueError('spatial_weight and task_weight must be nonnegative')
    if not (0 <= c['ema_decay'] <= c['ema_decay_end'] < 1):
        raise ValueError('ema_decay and ema_decay_end must satisfy 0 <= ema_decay <= ema_decay_end < 1')
    if c['variance_weight'] <= 0 or c['covariance_weight'] < 0 or c['std_target'] <= 0:
        raise ValueError('variance weight and std target must be positive; covariance weight nonnegative')
    if c['dynamics_lr'] <= 0:
        raise ValueError('learning rate must be positive')
    if c['plan_samples'] < 2 or not 1 <= c['plan_elites'] <= c['plan_samples']:
        raise ValueError('plan_samples must be >= 2 and plan_elites must be in [1, plan_samples]')
