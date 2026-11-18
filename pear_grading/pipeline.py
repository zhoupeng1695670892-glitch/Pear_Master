from __future__ import annotations
import copy
import torch
from torch import Tensor, nn

class EMAEvidenceHead(nn.Module):

    def __init__(self, student: nn.Module, decay: float=0.99):
        super().__init__()
        if not 0 <= decay < 1:
            raise ValueError('EMA decay must be in [0,1)')
        self.head = copy.deepcopy(student).eval().requires_grad_(False)
        self.decay = decay
        self.register_buffer('updates', torch.zeros((), dtype=torch.long))

    def train(self, mode: bool=True):
        super().train(False)
        return self

    @torch.no_grad()
    def update(self, student: nn.Module):
        for target, source in zip(self.head.parameters(), student.parameters()):
            target.lerp_(source.detach(), 1 - self.decay)
        source_buffers = dict(student.named_buffers())
        for name, target in self.head.named_buffers():
            target.copy_(source_buffers[name])
        self.updates.add_(1)

def grading_loss(out: dict, labels: Tensor, group_indices: Tensor | None=None) -> Tensor:
    labels = labels.long()
    if labels.shape != (out['logp'].shape[0],):
        raise ValueError('labels must be [R]')
    valid = out['valid'] & (labels >= 0) & (labels < out['logp'].shape[-1])
    if not valid.any():
        return out['logp'].sum() * 0
    loss = -out['logp'][valid, labels[valid]]
    if group_indices is None:
        return loss.mean()
    if group_indices.shape != labels.shape:
        raise ValueError('group_indices must be [R]')
    _, inverse, counts = torch.unique(group_indices[valid], return_inverse=True, return_counts=True)
    return (loss / counts[inverse].to(loss)).sum() / counts.numel()
