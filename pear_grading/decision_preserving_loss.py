from __future__ import annotations
import copy
import hashlib
import math
from dataclasses import dataclass
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from .evidence_iou import EvidenceMeasureIoULoss

def _snapshot_fingerprint(head: nn.Module) -> str:
    digest = hashlib.sha256((type(head).__module__ + '.' + type(head).__qualname__).encode())
    for name, value in sorted(head.state_dict().items()):
        value = value.detach().cpu().contiguous()
        digest.update((name + str(value.shape) + str(value.dtype)).encode())
        digest.update(bytes(value.reshape(-1).view(torch.uint8).tolist()))
    for name in ('num_grades', 'num_damage_types', 'use_interactions', 'tail_fractions', 'thresholds'):
        value = getattr(head, name, None)
        if not isinstance(value, Tensor):
            digest.update((name + repr(value)).encode())
    return digest.hexdigest()

def bernoulli_kl_logits(full_logits: Tensor, retained_logits: Tensor) -> Tensor:
    u = full_logits.sigmoid()
    return u * (F.logsigmoid(full_logits) - F.logsigmoid(retained_logits)) + (1 - u) * (F.logsigmoid(-full_logits) - F.logsigmoid(-retained_logits))

def conditional_path_weights(logits: Tensor) -> Tensor:
    u = logits.sigmoid()
    return torch.cat((torch.ones_like(u[:, :1]), u[:, :-1].cumprod(-1)), -1)

@dataclass(frozen=True)
class FrozenDecisionReference:
    evidence: Tensor
    support: Tensor
    union_mask: Tensor
    full_logits: Tensor
    reference_logits: Tensor
    valid: Tensor
    eligibility: Tensor
    head_fingerprint: str

    def __post_init__(self):
        for name in ('evidence', 'support', 'union_mask', 'full_logits', 'reference_logits', 'valid', 'eligibility'):
            value = getattr(self, name)
            if not isinstance(value, Tensor):
                raise TypeError(f'{name} must be a tensor')
            object.__setattr__(self, name, value.detach().clone())
        e = self.evidence
        if e.ndim != 4 or min(e.shape[1:]) < 1 or (not e.is_floating_point()):
            raise ValueError('evidence must be floating [G,K,H,W]')
        g, _, h, w = e.shape
        if self.support.shape != (g, h, w) or self.union_mask.shape != (g, h, w):
            raise ValueError('support and union_mask must be [G,H,W]')
        if self.full_logits.ndim != 2 or self.full_logits.shape[0] != g or self.full_logits.shape[1] < 1:
            raise ValueError('full_logits must be [G,T>0]')
        if self.reference_logits.shape != self.full_logits.shape:
            raise ValueError('reference_logits must match full_logits')
        if self.valid.shape != (g,) or self.valid.dtype != torch.bool or self.eligibility.shape != (g,):
            raise ValueError('valid must be bool [G] and eligibility must be [G]')
        for name in ('evidence', 'support', 'union_mask', 'full_logits', 'reference_logits', 'valid', 'eligibility'):
            value = getattr(self, name)
            if value.device != e.device:
                raise ValueError('all reference tensors must share a device')
            if name != 'valid' and (not value.is_floating_point() or not bool(torch.isfinite(value).all())):
                raise ValueError(f'{name} must be finite floating point')
        for name in ('evidence', 'support', 'union_mask', 'eligibility'):
            value = getattr(self, name)
            if bool(((value < 0) | (value > 1)).any()):
                raise ValueError(f'{name} must lie in [0,1]')
        if not isinstance(self.head_fingerprint, str) or not self.head_fingerprint:
            raise ValueError('head_fingerprint must identify a frozen snapshot')

    def __len__(self):
        return self.evidence.shape[0]

class BlockSufficiencySelector(nn.Module):

    def __init__(self, head: nn.Module, epsilon: float=0.01, block_size: int=4):
        super().__init__()
        if not math.isfinite(epsilon) or epsilon < 0:
            raise ValueError('epsilon must be finite and nonnegative')
        if isinstance(block_size, bool) or not isinstance(block_size, int) or block_size < 1:
            raise ValueError('block_size must be a positive integer')
        self.head = copy.deepcopy(head).eval().requires_grad_(False)
        self.epsilon, self.block_size = (float(epsilon), block_size)
        self.head_fingerprint = _snapshot_fingerprint(self.head)
        self.last_diagnostics = None

    def train(self, mode=True):
        super().train(mode)
        self.head.eval()
        return self

    @torch.no_grad()
    def build_reference(self, evidence: Tensor, support: Tensor | None=None, valid: Tensor | None=None, eligibility: Tensor | None=None):
        self.head_fingerprint = _snapshot_fingerprint(self.head)
        if evidence.ndim != 4 or min(evidence.shape[1:]) < 1 or (not evidence.is_floating_point()):
            raise ValueError('evidence must be [G,K,H,W]')
        g, _, h, w = evidence.shape
        dtype = torch.float64 if evidence.dtype == torch.float64 else torch.float32
        e = evidence.detach().to(dtype)
        valid = torch.ones(g, dtype=torch.bool, device=e.device) if valid is None else valid.detach()
        if valid.shape != (g,) or valid.dtype != torch.bool or valid.device != e.device:
            raise ValueError('valid must be bool [G] on the evidence device')
        e = e.masked_fill(~valid[:, None, None, None], 0)
        support = torch.ones((g, h, w), dtype=dtype, device=e.device) if support is None else support.detach().to(dtype)
        if support.shape != (g, h, w) or support.device != e.device:
            raise ValueError('support must be [G,H,W] on the evidence device')
        support = support.masked_fill(~valid[:, None, None], 0)
        e = e.masked_fill(support[:, None] <= 0, 0)
        eligible = valid.to(dtype) if eligibility is None else eligibility.detach().to(dtype)
        if eligible.shape != (g,) or eligible.device != e.device:
            raise ValueError('eligibility must be [G] on the evidence device')
        if not bool(torch.isfinite(eligible).all()) or bool(((eligible < 0) | (eligible > 1)).any()):
            raise ValueError('eligibility must be finite in [0,1]')
        with torch.autocast(device_type=e.device.type, enabled=False):
            full = self.head(e, support=support, valid=valid, return_contributions=True)
            valid = valid & full['valid']
            eligible = eligible * valid.to(dtype)
            full_logits = full['logits']
            contributions = full['threshold_contributions']
            thresholds = full_logits.shape[-1]
            if contributions.shape != (g, thresholds, e.shape[1], h, w):
                raise ValueError('head must return [G,T,K,H,W] threshold_contributions')
            bs = self.block_size
            ny, nx = (math.ceil(h / bs), math.ceil(w / bs))
            block_ids = (torch.arange(h, device=e.device) // bs)[:, None] * nx + (torch.arange(w, device=e.device) // bs)[None]
            masks = []
            for t in range(thresholds):
                current = valid[:, None, None].expand(-1, h, w).to(dtype).clone()
                mass = F.pad(contributions[:, t].sum(1), (0, nx * bs - w, 0, ny * bs - h))
                mass = mass.reshape(g, ny, bs, nx, bs).sum((2, 4)).reshape(g, ny * nx)
                order = mass.argsort(dim=-1, stable=True)
                if g:
                    for rank in range(ny * nx):
                        erase = block_ids[None] == order[:, rank, None, None]
                        trial = current.masked_fill(erase, 0)
                        trial_logits = self.head(e * trial[:, None], support=support, valid=valid, return_contributions=False)['logits']
                        divergence = bernoulli_kl_logits(full_logits[:, t], trial_logits[:, t])
                        accept = (divergence <= self.epsilon) | ~valid
                        current = torch.where(accept[:, None, None], trial, current)
                masks.append(current)
            threshold_masks = torch.stack(masks, 1)
            union = threshold_masks.amax(1)
            reference_logits = self.head(e * union[:, None], support=support, valid=valid, return_contributions=False)['logits']
            union_kl = bernoulli_kl_logits(full_logits, reference_logits)
        self.last_diagnostics = {'threshold_masks': threshold_masks.detach(), 'union_kl': union_kl.detach(), 'blocks_per_boundary': ny * nx, 'head_trial_calls': thresholds * ny * nx if g else 0}
        return FrozenDecisionReference(e, support, union, full_logits, reference_logits, valid, eligible, self.head_fingerprint)

class DecisionPreservingIoULoss(nn.Module):

    def __init__(self, head: nn.Module, center_weight: float=1.0, reduction: str='mean', chunk_size: int=64):
        super().__init__()
        if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 1:
            raise ValueError('chunk_size must be a positive integer')
        self.geometry = EvidenceMeasureIoULoss(center_weight=center_weight, reduction='none')
        if reduction not in {'none', 'mean', 'sum'}:
            raise ValueError('reduction must be none, mean or sum')
        self.head = copy.deepcopy(head).eval().requires_grad_(False)
        self.head_fingerprint = _snapshot_fingerprint(self.head)
        self.reduction, self.chunk_size = (reduction, chunk_size)

    def train(self, mode=True):
        super().train(mode)
        self.head.eval()
        return self

    @staticmethod
    def cell_coverage(pred: Tensor, target: Tensor, height: int, width: int):
        target = target.detach()
        size = target[:, 2:] - target[:, :2]
        left = (pred[:, :2] - target[:, :2]) / size
        right = (pred[:, 2:] - target[:, :2]) / size
        x = torch.arange(width + 1, dtype=pred.dtype, device=pred.device) / width
        y = torch.arange(height + 1, dtype=pred.dtype, device=pred.device) / height
        wx = (right[:, 0, None].minimum(x[1:]) - left[:, 0, None].maximum(x[:-1])).clamp_min(0) * width
        wy = (right[:, 1, None].minimum(y[1:]) - left[:, 1, None].maximum(y[:-1])).clamp_min(0) * height
        return (wy[:, :, None] * wx[:, None, :]).clamp(0, 1)

    def forward(self, pred_boxes: Tensor, target_boxes: Tensor, reference: FrozenDecisionReference | None=None, *, gt_indices: Tensor | None=None, evidence_strength: float | Tensor=1.0, reduction: str | None=None, return_components: bool=False):
        reduction = self.reduction if reduction is None else reduction
        if reduction not in {'none', 'mean', 'sum'}:
            raise ValueError('reduction must be none, mean or sum')
        base, base_components = self.geometry(pred_boxes, target_boxes, return_components=True)
        dtype = base.dtype
        pred, target = (pred_boxes.to(dtype), target_boxes.detach().to(dtype))
        n = len(pred)
        strength = EvidenceMeasureIoULoss._strength(evidence_strength, pred, n)
        drift = pred.sum(-1) * 0
        eligibility = pred.new_zeros(n)
        if reference is not None:
            self.head_fingerprint = _snapshot_fingerprint(self.head)
            if reference.head_fingerprint != self.head_fingerprint:
                raise ValueError('reference and loss must use the same frozen head snapshot')
            if reference.evidence.device != pred.device:
                raise ValueError('reference and predictions must share a device')
            if gt_indices is None:
                if len(reference) != n:
                    raise ValueError('gt_indices required when G differs from N')
                ids = torch.arange(n, device=pred.device)
            else:
                if gt_indices.shape != (n,) or gt_indices.dtype == torch.bool or gt_indices.is_floating_point() or gt_indices.is_complex():
                    raise ValueError('gt_indices must be integer [N]')
                ids = gt_indices.detach().to(device=pred.device, dtype=torch.long)
                if bool(((ids < 0) | (ids >= len(reference))).any()):
                    raise ValueError('gt_indices outside the reference bank')
            eligibility = reference.eligibility[ids].to(dtype) * reference.valid[ids].to(dtype)
            rows = torch.where((eligibility > 0) & (strength > 0))[0]
            h, w = reference.evidence.shape[-2:]
            with torch.autocast(device_type=pred.device.type, enabled=False):
                for start in range(0, len(rows), self.chunk_size):
                    selected = rows[start:start + self.chunk_size]
                    gi = ids[selected]
                    coverage = self.cell_coverage(pred[selected], target[selected], h, w)
                    retained = reference.evidence[gi].to(dtype) * reference.union_mask[gi, None].to(dtype) * coverage[:, None]
                    new_logits = self.head(retained, support=reference.support[gi].to(dtype), valid=reference.valid[gi], return_contributions=False)['logits']
                    full = reference.full_logits[gi].to(dtype)
                    baseline = reference.reference_logits[gi].to(dtype)
                    delta = bernoulli_kl_logits(full, new_logits) - bernoulli_kl_logits(full, baseline)
                    tolerance = 1e-10 if dtype == torch.float64 else 1e-05
                    if bool((delta.detach() < -tolerance).any()):
                        raise RuntimeError('negative decision drift violates the fixed-support monotone-head contract')
                    value = (conditional_path_weights(full) * delta).sum(-1).clamp_min(0)
                    drift = drift.index_copy(0, selected, value)
        additional = strength * eligibility * drift
        values = base + additional
        loss = values if reduction == 'none' else values.sum() if reduction == 'sum' or not n else values.mean()
        if not return_components:
            return loss
        return (loss, {**base_components, 'diou_loss': base, 'decision_drift': drift, 'eligibility': eligibility, 'effective_strength': strength * eligibility, 'additional_loss': additional, 'per_sample_loss': values})
__all__ = ['FrozenDecisionReference', 'BlockSufficiencySelector', 'DecisionPreservingIoULoss', 'bernoulli_kl_logits', 'conditional_path_weights']
