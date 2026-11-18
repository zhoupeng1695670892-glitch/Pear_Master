from __future__ import annotations
import torch
from torch import Tensor, nn
from .detail import _positive_size, _prepare_rois, _sample_prepared, _validate_features

class LocalSupportPatchRepresentation(nn.Module):

    def __init__(self, dim=128, grid_size=28, patch_size=4, chunk_size=16):
        super().__init__()
        self.grid_size = _positive_size(grid_size, 'grid_size')
        if any((isinstance(x, bool) or not isinstance(x, int) or x < 1 for x in (dim, patch_size, chunk_size))):
            raise ValueError('dim, patch_size and chunk_size must be positive integers')
        self.dim, self.patch_size, self.chunk_size = (dim, patch_size, chunk_size)
        self.encoder = nn.Sequential(nn.Linear(3 * patch_size ** 2, dim), nn.SiLU(), nn.Linear(dim, dim), nn.LayerNorm(dim))

    def encode_patches(self, patches: Tensor, token_valid: Tensor | None=None):
        if patches.ndim != 5 or patches.shape[2:] != (3, self.patch_size, self.patch_size) or (not patches.is_floating_point()):
            raise ValueError('patches must be float [R,M,3,patch_size,patch_size]')
        if token_valid is None:
            token_valid = torch.ones(patches.shape[:2], device=patches.device, dtype=torch.bool)
        if token_valid.shape != patches.shape[:2] or token_valid.dtype != torch.bool or token_valid.device != patches.device:
            raise ValueError('token_valid must be bool [R,M] on the patch device')
        safe = patches.masked_fill(~token_valid[..., None, None, None], 0)
        if not bool(torch.isfinite(safe).all()) or bool(((safe < 0) | (safe > 1)).any()):
            raise ValueError('active RGB patches must be finite in [0,1]')
        tokens = self.encoder(2 * safe.flatten(2) - 1)
        return tokens.masked_fill(~token_valid[..., None], 0)

    def forward(self, images: Tensor, boxes: Tensor, batch_indices: Tensor, support: Tensor | None=None):
        _validate_features(images, 'images')
        if images.shape[1] != 3 or not bool(torch.isfinite(images).all()) or bool(((images < 0) | (images > 1)).any()):
            raise ValueError('images must be finite RGB BCHW in [0,1]')
        clipped, ids, valid, shape = _prepare_rois(images, boxes.detach(), batch_indices, images.shape[-2:])
        gh, gw = self.grid_size
        ps = self.patch_size
        sampled = _sample_prepared(images, clipped, ids, valid, shape, (gh * ps, gw * ps), self.chunk_size)
        patches = sampled.reshape(-1, 3, gh, ps, gw, ps).permute(0, 2, 4, 1, 3, 5)
        patches = patches.reshape(len(boxes), gh * gw, 3, ps, ps)
        support_dtype = torch.float64 if images.dtype == torch.float64 else torch.float32
        if support is None:
            observed = images.new_ones((len(boxes), gh, gw), dtype=support_dtype)
        else:
            if not isinstance(support, Tensor):
                raise ValueError('support must be a tensor')
            if support.shape == (len(boxes), 1, gh, gw):
                support = support[:, 0]
            if support.shape != (len(boxes), gh, gw) or not support.is_floating_point() or support.device != images.device:
                raise ValueError('support must be float [R,H,W] on the image device')
            observed = support.detach().clone()
            observed = observed.masked_fill(~valid[:, None, None], 0)
            if not bool(torch.isfinite(observed).all()) or bool(((observed < 0) | (observed > 1)).any()):
                raise ValueError('active support must be finite in [0,1]')
            observed = observed.to(support_dtype)
        observed = observed.masked_fill(~valid[:, None, None], 0)
        token_valid = (observed > 0).flatten(1)
        tokens = self.encode_patches(patches, token_valid)
        yy, xx = torch.meshgrid(torch.arange(gh, device=images.device), torch.arange(gw, device=images.device), indexing='ij')
        origin = clipped[:, None, None, :2]
        extent = clipped[:, None, None, 2:] - origin
        first = torch.stack(((xx * ps + 0.5) / (gw * ps), (yy * ps + 0.5) / (gh * ps)), -1)
        last = torch.stack(((xx * ps + ps - 0.5) / (gw * ps), (yy * ps + ps - 0.5) / (gh * ps)), -1)
        lower = torch.floor(origin + extent * first.to(clipped.dtype) - 0.5)
        upper = torch.floor(origin + extent * last.to(clipped.dtype) - 0.5) + 2
        limits = clipped.new_tensor([shape[1], shape[0]])
        bounds = torch.cat((lower.maximum(torch.zeros_like(lower)).minimum(limits), upper.maximum(torch.zeros_like(upper)).minimum(limits)), -1)
        bounds = bounds.masked_fill(~valid[:, None, None, None], 0).long()
        return {'tokens': tokens, 'patches': patches, 'token_valid': token_valid, 'support': observed, 'valid': valid & token_valid.any(-1), 'boxes_clipped': clipped, 'pixel_bounds': bounds, 'grid_size': self.grid_size}

def replace_local_patches(patches: Tensor, replacement: Tensor, selected: Tensor) -> Tensor:
    if replacement.shape != patches.shape or replacement.device != patches.device:
        raise ValueError('replacement must match patches')
    if selected.shape != patches.shape[:2] or selected.dtype != torch.bool or selected.device != patches.device:
        raise ValueError('selected must be bool [R,M] on the patch device')
    return torch.where(selected[..., None, None, None], replacement.detach(), patches)
__all__ = ['LocalSupportPatchRepresentation', 'replace_local_patches']
