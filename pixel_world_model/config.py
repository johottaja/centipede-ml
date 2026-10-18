"""Configuration for collection and joint latent dynamics training."""
from pathlib import Path
import json
import math

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
SETTINGS = ROOT / 'settings.json'
DEFAULTS = {
    'policy_model': 'models/dqn_centipede', 'dataset': 'pixel_world_model/data/joint',
    'collection_workers': 4, 'episodes': 500, 'validation_episodes': 50,
    'resolution': 128, 'exploration': 0.3, 'random_hold_max': 8, 'seed': 0,
    'episode_limit': 10000, 'latent_dim': 256, 'dynamics_lr': 0.0001,
    'dynamics_batch': 64, 'dynamics_epochs': 100, 'hidden_width': 256, 'blocks': 3,
    'horizon': 5, 'ema_decay': 0.99, 'variance_weight': 1.0,
    'covariance_weight': 0.04, 'std_target': 1.0,
    'checkpoint_frequency': 5, 'device': 'auto',
    'dynamics_output': 'pixel_world_model/checkpoints/joint', 'dynamics_resume': '',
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
        if isinstance(default, (int, float)) and not math.isfinite(c[key]):
            raise ValueError(f'{key} must be finite')
        if isinstance(default, int) and int(c[key]) != c[key]:
            raise ValueError(f'{key} must be an integer')
    if c['seed'] < 0:
        raise ValueError('seed must be nonnegative')
    if c['device'] not in ('auto', 'cpu', 'mps', 'cuda'):
        raise ValueError('device must be auto, cpu, mps, or cuda')
    for key in ('collection_workers', 'episodes', 'episode_limit', 'random_hold_max',
                'latent_dim', 'dynamics_epochs', 'hidden_width', 'blocks',
                'checkpoint_frequency', 'horizon'):
        if c[key] < 1:
            raise ValueError(f'{key} must be positive')
    if c['dynamics_batch'] < 2:
        raise ValueError('dynamics_batch must be at least 2 for variance regularization')
    if c['horizon'] > 100:
        raise ValueError('horizon must be between 1 and 100')
    if c['resolution'] not in (64, 84, 128, 192, 256):
        raise ValueError('resolution must be 64, 84, 128, 192, or 256')
    if command in (None, 'collect') and not 1 <= c['validation_episodes'] < c['episodes']:
        raise ValueError('validation_episodes must be at least 1 and smaller than episodes')
    if not 0 <= c['exploration'] <= 1:
        raise ValueError('exploration must be in [0,1]')
    if not 0 <= c['ema_decay'] < 1:
        raise ValueError('ema_decay must be in [0,1)')
    if c['variance_weight'] <= 0 or c['covariance_weight'] < 0 or c['std_target'] <= 0:
        raise ValueError('variance weight and std target must be positive; covariance weight nonnegative')
    if c['dynamics_lr'] <= 0:
        raise ValueError('learning rate must be positive')
