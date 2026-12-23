"""Experiment pixel capture, independent of root settings."""
import torch
from torch.nn import functional as F
import numpy as np
from core.env import CentipedeEnv
from jepa.nets import FRAME_GAP, IMG_SIZE

UNIT_REWARD_KWARGS = {
    'reward_mushroom_hit': 0.01,
    'reward_mushroom_destroy': 0.05,
    'reward_body_hit': 0.1,
    'reward_head_hit': 1.0,
    'reward_depth_discount': 0.0,
    'reward_depth_discount_fn': 'linear',
    'reward_spider_hit': 1.0,
    'reward_spider_penalty': 1.0,
    'reward_centipede_penalty': 1.0,
    'reward_survival': 0.0,
    'reward_proximity_penalty': 0.0,
    'proximity_distance_tiles': 3,
}


def resize_grayscale(rgb, resolution=IMG_SIZE):
    r = rgb[..., 0].astype(np.float32)
    g = rgb[..., 1].astype(np.float32)
    b = rgb[..., 2].astype(np.float32)
    gray = np.rint(r * np.float32(0.299) + g * np.float32(0.587) + b * np.float32(0.114))
    resized = F.interpolate(torch.from_numpy(gray)[None, None], (resolution, resolution), mode="area")
    return resized[0, 0].numpy().round().clip(0, 255).astype(np.uint8)


def capture_frame(env, resolution=IMG_SIZE):
    return resize_grayscale(env.render(), resolution)


def make_rollout_env(seed=None, **reward_overrides):
    kwargs = UNIT_REWARD_KWARGS | reward_overrides
    return CentipedeEnv(render_mode='rgb_array', frame_skip=FRAME_GAP, **kwargs)
