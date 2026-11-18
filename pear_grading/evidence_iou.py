from __future__ import annotations
import math
from typing import Dict, Optional, Tuple, Union
import torch
from torch import Tensor, nn

class EvidenceMeasureIoULoss(nn.Module):

    def __init__(self, center_weight: float=1.0, reduction: str='mean', chunk_size: int=256, eps: float=1e-07) -> None:
        super().__init__()
        if not math.isfinite(center_weight) or center_weight < 0:
            raise ValueError('center_weight must be finite and nonnegative')
        if reduction not in {'none', 'mean', 'sum'}:
            raise ValueError("reduction must be 'none', 'mean', or 'sum'")
        if not isinstance(chunk_size, int) or isinstance(chunk_size, bool) or chunk_size < 1:
            raise ValueError('chunk_size must be a positive integer')
        if not math.isfinite(eps) or not 0 < eps < 1:
            raise ValueError('eps must be finite and in (0, 1)')
        self.center_weight = float(center_weight)
        self.reduction = reduction
        self.chunk_size = chunk_size
        self.eps = float(eps)

    def forward(self, pred_boxes: Tensor, target_boxes: Tensor, evidence: Optional[Tensor]=None, evidence_valid: Optional[Tensor]=None, evidence_strength: Union[float, Tensor]=1.0, reduction: Optional[str]=None, return_components: bool=False) -> Union[Tensor, Tuple[Tensor, Dict[str, Tensor]]]:
        reduction = self.reduction if reduction is None else reduction
        if reduction not in {'none', 'mean', 'sum'}:
            raise ValueError("reduction must be 'none', 'mean', or 'sum'")
        self._validate_boxes(pred_boxes, target_boxes)
        n = pred_boxes.shape[0]
        dtype = torch.float64 if pred_boxes.dtype == torch.float64 or target_boxes.dtype == torch.float64 else torch.float32
        pred = pred_boxes.to(dtype=dtype)
        target = target_boxes.detach().to(dtype=dtype)
        strength = self._strength(evidence_strength, pred, n)
        valid = torch.ones(n, dtype=torch.bool, device=pred.device)
        if evidence_valid is not None:
            if evidence_valid.shape != (n,) or evidence_valid.dtype != torch.bool:
                raise ValueError('evidence_valid must be a bool tensor of shape [N]')
            if evidence_valid.device != pred.device:
                raise ValueError('evidence_valid must be on the box device')
            valid = evidence_valid.detach()
        weights = None
        if evidence is not None:
            if evidence.ndim != 3 or evidence.shape[0] != n or min(evidence.shape[1:]) < 1:
                raise ValueError('evidence must have shape [N, H, W] with H,W > 0')
            if evidence.device != pred.device:
                raise ValueError('evidence must be on the box device')
            if not evidence.is_floating_point():
                raise TypeError('evidence must be floating point')
            e = evidence.detach().to(dtype=dtype)
            if not bool(torch.isfinite(e).all()) or bool((e < 0).any()):
                raise ValueError('evidence must be finite and nonnegative')
            maximum = e.amax(dim=(1, 2), keepdim=True)
            nonzero = maximum[:, 0, 0] > 0
            scaled = e / torch.where(maximum > 0, maximum, torch.ones_like(maximum))
            mass = scaled.sum(dim=(1, 2), keepdim=True)
            weights = scaled / torch.where(mass > 0, mass, torch.ones_like(mass))
            valid = valid & nonzero
        else:
            valid = torch.zeros_like(valid)
        strength = strength * valid.to(dtype=dtype)
        gt_wh = target[:, 2:] - target[:, :2]
        rel_left = (pred[:, :2] - target[:, :2]) / gt_wh
        rel_right = (pred[:, 2:] - target[:, :2]) / gt_wh
        inter_wh = (rel_right.minimum(torch.ones_like(rel_right)) - rel_left.maximum(torch.zeros_like(rel_left))).clamp_min(0)
        inter_rel = inter_wh.prod(dim=1)
        pred_rel_area = (rel_right - rel_left).prod(dim=1)
        union_rel = pred_rel_area + 1 - inter_rel
        iou = inter_rel / union_rel
        retention = pred[:, 0] * 0
        if weights is not None and n:
            retention = self._retention(rel_left, rel_right, weights)
        geometric_floor = (1 + strength).reciprocal()
        mixing_ratio = strength / (1 + strength)
        weighted_inter_rel = geometric_floor * inter_rel + mixing_ratio * retention
        evidence_iou = weighted_inter_rel / union_rel
        scale = gt_wh.amax(dim=1, keepdim=True)
        aspect = gt_wh / scale
        center_offset = ((rel_left + rel_right) * 0.5 - 0.5) * aspect
        enclosing_wh = (rel_right.maximum(torch.ones_like(rel_right)) - rel_left.minimum(torch.zeros_like(rel_left))) * aspect
        center_penalty = center_offset.square().sum(dim=1) / enclosing_wh.square().sum(dim=1).clamp_min(self.eps)
        per_sample_loss = 1 - evidence_iou + self.center_weight * center_penalty
        if reduction == 'none':
            loss = per_sample_loss
        elif reduction == 'sum' or n == 0:
            loss = per_sample_loss.sum()
        else:
            loss = per_sample_loss.mean()
        if not return_components:
            return loss
        return (loss, {'iou': iou, 'evidence_iou': evidence_iou, 'evidence_retention': retention, 'effective_strength': strength, 'mixing_ratio': mixing_ratio, 'geometric_floor': geometric_floor, 'center_penalty': center_penalty, 'per_sample_loss': per_sample_loss})

    def _retention(self, left: Tensor, right: Tensor, weights: Tensor) -> Tensor:
        n, height, width = weights.shape
        x0 = torch.arange(width, device=left.device, dtype=left.dtype) / width
        x1 = torch.arange(1, width + 1, device=left.device, dtype=left.dtype) / width
        y0 = torch.arange(height, device=left.device, dtype=left.dtype) / height
        y1 = torch.arange(1, height + 1, device=left.device, dtype=left.dtype) / height
        result = []
        for start in range(0, n, self.chunk_size):
            stop = min(start + self.chunk_size, n)
            wx = (torch.minimum(right[start:stop, 0, None], x1) - torch.maximum(left[start:stop, 0, None], x0)).clamp_min(0) * width
            wy = (torch.minimum(right[start:stop, 1, None], y1) - torch.maximum(left[start:stop, 1, None], y0)).clamp_min(0) * height
            result.append((weights[start:stop] * wy[:, :, None] * wx[:, None, :]).sum(dim=(1, 2)))
        return torch.cat(result).clamp(0, 1)

    @staticmethod
    def _strength(value: Union[float, Tensor], reference: Tensor, n: int) -> Tensor:
        strength = torch.as_tensor(value, dtype=reference.dtype, device=reference.device).detach()
        if not bool(torch.isfinite(strength).all()) or bool((strength < 0).any()):
            raise ValueError('evidence_strength must be finite and nonnegative')
        if strength.ndim == 0:
            strength = strength.expand(n)
        elif strength.shape != (n,):
            raise ValueError('evidence_strength must be scalar or shape [N]')
        return strength

    @staticmethod
    def _validate_boxes(pred: Tensor, target: Tensor) -> None:
        if pred.ndim != 2 or pred.shape[1:] != (4,) or target.shape != pred.shape:
            raise ValueError('pred_boxes and target_boxes must both have shape [N, 4]')
        if pred.device != target.device:
            raise ValueError('boxes must be on the same device')
        if not pred.is_floating_point() or not target.is_floating_point():
            raise TypeError('boxes must be floating point')
        if not bool(torch.isfinite(pred).all()) or not bool(torch.isfinite(target).all()):
            raise ValueError('boxes must be finite')
        if bool((pred[:, 2:] < pred[:, :2]).any()):
            raise ValueError('pred_boxes must have nonnegative width and height')
        if bool((target[:, 2:] <= target[:, :2]).any()):
            raise ValueError('target_boxes must have strictly positive width and height')
