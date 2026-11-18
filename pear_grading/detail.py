from __future__ import annotations
import math
from typing import Sequence
import torch
from torch import Tensor, nn
from torch.nn import functional as F

def _positive_size(size: int | Sequence[int], name: str) -> tuple[int, int]:
    if isinstance(size, int) and (not isinstance(size, bool)):
        size = (size, size)
    if not isinstance(size, (tuple, list, torch.Size)) or len(size) != 2:
        raise ValueError(f'{name} must be a positive integer or (height, width)')
    if any((isinstance(v, bool) or not isinstance(v, int) or v <= 0 for v in size)):
        raise ValueError(f'{name} dimensions must be positive integers')
    return (int(size[0]), int(size[1]))

def _validate_features(features: Tensor, name: str) -> None:
    if not isinstance(features, Tensor) or features.ndim != 4:
        raise ValueError(f'{name} must have shape [B, C, H, W]')
    if any((v <= 0 for v in features.shape)):
        raise ValueError(f'{name} dimensions must be nonempty')
    if not features.is_floating_point():
        raise TypeError(f'{name} must be floating point')

def _prepare_rois(features: Tensor, boxes: Tensor, batch_indices: Tensor, image_size: Sequence[int]) -> tuple[Tensor, Tensor, Tensor, tuple[int, int]]:
    height, width = _positive_size(image_size, 'image_size')
    if not isinstance(boxes, Tensor) or boxes.ndim != 2 or boxes.shape[1] != 4:
        raise ValueError('boxes must have shape [R, 4]')
    if boxes.is_complex() or boxes.dtype == torch.bool:
        raise TypeError('boxes must contain real numeric coordinates')
    if not isinstance(batch_indices, Tensor) or batch_indices.ndim != 1:
        raise ValueError('batch_indices must have shape [R]')
    if batch_indices.shape[0] != boxes.shape[0]:
        raise ValueError('boxes and batch_indices must have the same R')
    if batch_indices.is_floating_point() or batch_indices.is_complex() or batch_indices.dtype == torch.bool:
        raise TypeError('batch_indices must contain integers')
    indices = batch_indices.to(device=features.device, dtype=torch.long)
    if indices.numel() and bool(((indices < 0) | (indices >= features.shape[0])).any()):
        raise ValueError('batch_indices are outside the feature batch')
    coordinate_dtype = torch.float64 if features.dtype == torch.float64 else torch.float32
    raw = boxes.to(device=features.device, dtype=coordinate_dtype)
    finite = torch.isfinite(raw).all(dim=1)
    safe = torch.where(torch.isfinite(raw), raw, torch.zeros_like(raw))
    clipped = torch.stack((safe[:, 0].clamp(0, width), safe[:, 1].clamp(0, height), safe[:, 2].clamp(0, width), safe[:, 3].clamp(0, height)), dim=1)
    valid = finite & (safe[:, 2] > safe[:, 0]) & (safe[:, 3] > safe[:, 1]) & (clipped[:, 2] > clipped[:, 0]) & (clipped[:, 3] > clipped[:, 1])
    clipped = torch.where(valid[:, None], clipped, torch.zeros_like(clipped))
    return (clipped, indices, valid, (height, width))

def _sample_prepared(features: Tensor, boxes: Tensor, batch_indices: Tensor, valid: Tensor, image_size: tuple[int, int], output_size: tuple[int, int], chunk_size: int) -> Tensor:
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size <= 0:
        raise ValueError('chunk_size must be a positive integer')
    count, channels = (boxes.shape[0], features.shape[1])
    oh, ow = output_size
    height, width = image_size
    sample_dtype = torch.float64 if features.dtype == torch.float64 else torch.float32
    work = features.to(dtype=sample_dtype)
    anchor = work[:1, :1, :1, :1].sum() * 0.0
    output = work.new_zeros((count, channels, oh, ow)) + anchor
    active = torch.nonzero(valid, as_tuple=False).flatten()
    fy = (torch.arange(oh, device=features.device, dtype=sample_dtype) + 0.5) / oh
    fx = (torch.arange(ow, device=features.device, dtype=sample_dtype) + 0.5) / ow
    for start in range(0, active.numel(), chunk_size):
        chunk = active[start:start + chunk_size]
        for batch_id in torch.unique(batch_indices[chunk]).tolist():
            rows = chunk[batch_indices[chunk] == batch_id]
            roi = boxes[rows].to(dtype=sample_dtype)
            x = roi[:, 0, None] + (roi[:, 2] - roi[:, 0])[:, None] * fx[None, :]
            y = roi[:, 1, None] + (roi[:, 3] - roi[:, 1])[:, None] * fy[None, :]
            gx = (2.0 * x / width - 1.0)[:, None, :].expand(-1, oh, -1)
            gy = (2.0 * y / height - 1.0)[:, :, None].expand(-1, -1, ow)
            grid = torch.stack((gx, gy), dim=-1).reshape(1, rows.numel() * oh, ow, 2)
            sampled = F.grid_sample(work[batch_id:batch_id + 1], grid, mode='bilinear', padding_mode='border', align_corners=False)
            sampled = sampled.reshape(channels, rows.numel(), oh, ow).permute(1, 0, 2, 3)
            output = output.index_copy(0, rows, sampled)
    return output.to(dtype=features.dtype)
