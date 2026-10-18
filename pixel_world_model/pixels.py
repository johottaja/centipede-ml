"""Experiment pixel capture, independent of root settings."""
import torch
from torch.nn import functional as F
import numpy as np
from core.env import CentipedeEnv
from pixel_world_model.nets import FRAME_GAP, IMG_SIZE


def resize_grayscale(rgb, resolution=IMG_SIZE):
    gray = np.rint(rgb.astype(np.float32) @ np.array([0.299, 0.587, 0.114], dtype=np.float32))
    resized = F.interpolate(torch.from_numpy(gray)[None, None], (resolution, resolution), mode="area")
    return resized[0, 0].numpy().round().clip(0, 255).astype(np.uint8)


def capture_frame(env, resolution=IMG_SIZE):
    return resize_grayscale(env.render(), resolution)


def make_rollout_env(seed=None):
    env = CentipedeEnv(render_mode='rgb_array', frame_skip=FRAME_GAP)
    return env
