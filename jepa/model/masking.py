"""2D multi-block spatial masking for I-JEPA / V-JEPA training."""
from __future__ import annotations

from typing import NamedTuple
import torch


class BlockMask(NamedTuple):
    """Disjoint patch indices partitioning every image into visible context and masked targets."""

    context_indices: torch.Tensor  # (B, N_context), int64
    target_indices: torch.Tensor   # (B, N_target), int64


def sample_block_masks(
    batch_size: int,
    grid_h: int,
    grid_w: int,
    mask_ratio: float = 0.5,
    num_blocks: int = 4,
    device: torch.device | str = 'cpu',
    generator: torch.Generator | None = None,
) -> BlockMask:
    """Sample a batch of 2D block masks with identical context/target counts across the batch."""
    num_patches = grid_h * grid_w
    if num_patches < 2:
        raise ValueError('Patch grid must contain at least 2 patches for masking.')
    if not (0.0 < mask_ratio < 1.0):
        raise ValueError(f'mask_ratio must be in (0, 1), got {mask_ratio}.')
    if num_blocks < 1:
        raise ValueError(f'num_blocks must be >= 1, got {num_blocks}.')

    out_device = torch.device(device)
    gen_device = generator.device if generator is not None else out_device
    n_target = max(1, min(num_patches - 1, int(round(num_patches * mask_ratio))))
    avg_area = max(n_target / max(num_blocks, 1), 1.0)

    scale = 0.5 + torch.rand((batch_size, num_blocks), device=gen_device, generator=generator)
    aspect = 0.75 + 0.75 * torch.rand((batch_size, num_blocks), device=gen_device, generator=generator)
    area = (avg_area * scale).clamp_min(1.0)
    block_h = (area * aspect).sqrt().round().long().clamp(1, grid_h)
    block_w = (area / aspect).sqrt().round().long().clamp(1, grid_w)

    top_span = (grid_h - block_h + 1).float()
    left_span = (grid_w - block_w + 1).float()
    top = (torch.rand((batch_size, num_blocks), device=gen_device, generator=generator) * top_span).floor().long()
    left = (torch.rand((batch_size, num_blocks), device=gen_device, generator=generator) * left_span).floor().long()
    top = torch.minimum(top, grid_h - block_h)
    left = torch.minimum(left, grid_w - block_w)

    grid_y = torch.arange(grid_h, device=gen_device).view(1, 1, grid_h, 1)
    grid_x = torch.arange(grid_w, device=gen_device).view(1, 1, 1, grid_w)
    in_y = (grid_y >= top[:, :, None, None]) & (grid_y < (top + block_h)[:, :, None, None])
    in_x = (grid_x >= left[:, :, None, None]) & (grid_x < (left + block_w)[:, :, None, None])
    masked = (in_y & in_x).any(dim=1).reshape(batch_size, num_patches)

    # All masked patches score in [1.0, 1.5), strictly above unmasked patches in [0.0, 0.5):
    # sorting descending keeps random masked patches if over target, or adds random unmasked patches if under.
    noise = torch.rand((batch_size, num_patches), device=gen_device, generator=generator)
    order = (masked.float() + 0.5 * noise).argsort(dim=1, descending=True)
    target_indices = order[:, :n_target].sort(dim=1).values
    context_indices = order[:, n_target:].sort(dim=1).values

    if gen_device != out_device:
        context_indices = context_indices.to(device=out_device, dtype=torch.long)
        target_indices = target_indices.to(device=out_device, dtype=torch.long)

    return BlockMask(context_indices=context_indices, target_indices=target_indices)
