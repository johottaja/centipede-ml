"""2D multi-block spatial masking for I-JEPA / V-JEPA training."""
from __future__ import annotations

import math
from typing import NamedTuple
import torch


class BlockMask(NamedTuple):
    """Disjoint patch indices partitioning every image into visible context and masked targets."""

    context_indices: torch.Tensor  # (B, N_context), int64
    target_indices: torch.Tensor   # (B, N_target), int64


def _sample_single_mask(
    grid_h: int,
    grid_w: int,
    n_target: int,
    num_blocks: int,
    generator: torch.Generator | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build a 2D multi-block mask on CPU with exact target count for clean batching."""
    num_patches = grid_h * grid_w
    masked = torch.zeros((grid_h, grid_w), dtype=torch.bool)
    avg_area = max(n_target / max(num_blocks, 1), 1.0)

    for _ in range(num_blocks):
        scale = 0.5 + torch.rand((), generator=generator).item()
        aspect = 0.75 + 0.75 * torch.rand((), generator=generator).item()
        area = max(1.0, avg_area * scale)
        block_h = max(1, min(grid_h, int(round(math.sqrt(area * aspect)))))
        block_w = max(1, min(grid_w, int(round(math.sqrt(area / aspect)))))
        top = int(torch.randint(0, grid_h - block_h + 1, (), generator=generator).item())
        left = int(torch.randint(0, grid_w - block_w + 1, (), generator=generator).item())
        masked[top:top + block_h, left:left + block_w] = True

    flat = masked.reshape(num_patches)
    current = int(flat.sum().item())
    if current < n_target:
        available = torch.nonzero(~flat, as_tuple=False).squeeze(1)
        perm = torch.randperm(len(available), generator=generator)
        flat[available[perm[:n_target - current]]] = True
    elif current > n_target:
        selected = torch.nonzero(flat, as_tuple=False).squeeze(1)
        perm = torch.randperm(len(selected), generator=generator)
        flat[selected[perm[:current - n_target]]] = False

    context = torch.nonzero(~flat, as_tuple=False).squeeze(1)
    target = torch.nonzero(flat, as_tuple=False).squeeze(1)
    return context, target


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

    n_target = max(1, min(num_patches - 1, int(round(num_patches * mask_ratio))))
    contexts, targets = [], []
    for _ in range(batch_size):
        ctx, tgt = _sample_single_mask(grid_h, grid_w, n_target, num_blocks, generator)
        contexts.append(ctx)
        targets.append(tgt)
    return BlockMask(
        context_indices=torch.stack(contexts, dim=0).to(device=device, dtype=torch.long),
        target_indices=torch.stack(targets, dim=0).to(device=device, dtype=torch.long),
    )
