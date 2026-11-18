from __future__ import annotations
import torch
from torch import Tensor, nn

def xywh_to_xyxy(boxes: Tensor) -> Tensor:
    center, size = (boxes[..., :2], boxes[..., 2:])
    return torch.cat((center - size / 2, center + size / 2), -1)

def box_iou(a: Tensor, b: Tensor) -> Tensor:
    dtype = torch.float64 if a.dtype == torch.float64 or b.dtype == torch.float64 else torch.float32
    a, b = (a.to(dtype), b.to(dtype))
    inter = (torch.minimum(a[:, None, 2:], b[None, :, 2:]) - torch.maximum(a[:, None, :2], b[None, :, :2])).clamp_min(0).prod(-1)
    aa = (a[:, 2:] - a[:, :2]).clamp_min(0).prod(-1)
    ab = (b[:, 2:] - b[:, :2]).clamp_min(0).prod(-1)
    return inter / (aa[:, None] + ab[None] - inter).clamp_min(1e-09)

def decode_dense(preds: dict, strides: Tensor) -> tuple[Tensor, Tensor]:
    scores = preds['scores']
    if scores.ndim != 3 or scores.shape[1] != 1:
        raise ValueError('adapter requires detector nc=1; grade count is independent')
    bins = preds['boxes'].shape[1] // 4
    if bins < 1 or preds['boxes'].shape[1] != 4 * bins:
        raise ValueError('invalid box distribution shape')
    device, dtype = (scores.device, preds['boxes'].dtype)
    anchors, scales = ([], [])
    if len(strides) != len(preds['feats']):
        raise ValueError('stride/feature level mismatch')
    for feat, stride in zip(preds['feats'], strides):
        h, w = feat.shape[-2:]
        y, x = torch.meshgrid(torch.arange(h, device=device), torch.arange(w, device=device), indexing='ij')
        anchors.append(torch.stack((x, y), -1).reshape(-1, 2).to(dtype) + 0.5)
        scales.append(torch.ones((h * w, 1), device=device, dtype=dtype) * stride)
    anchors, scale = (torch.cat(anchors), torch.cat(scales))
    distances = preds['boxes'].permute(0, 2, 1)
    if distances.shape[1] != len(anchors):
        raise ValueError('anchor count mismatch')
    if bins > 1:
        distances = (distances.reshape(*distances.shape[:2], 4, bins).softmax(-1) * torch.arange(bins, device=device, dtype=dtype)).sum(-1)
    boxes = torch.cat((anchors - distances[..., :2], anchors + distances[..., 2:]), -1) * scale
    return (boxes, scores[:, 0].sigmoid())

@torch.no_grad()
def select_candidates(boxes: Tensor, scores: Tensor, image_size: tuple[int, int], max_rois: int=100, threshold: float=0.05, nms_iou: float=0.6):
    if max_rois < 1 or not 0 <= threshold <= 1 or (not 0 <= nms_iou <= 1):
        raise ValueError('invalid proposal configuration')
    h, w = image_size
    clipped = boxes.detach().clone()
    clipped[..., 0::2].clamp_(0, w)
    clipped[..., 1::2].clamp_(0, h)
    out_boxes, out_scores, image_ids, anchor_ids = ([], [], [], [])
    for batch in range(len(boxes)):
        valid = torch.isfinite(clipped[batch]).all(-1) & torch.isfinite(scores[batch])
        valid &= (clipped[batch, :, 2:] > clipped[batch, :, :2]).all(-1)
        ids = torch.where(valid & (scores[batch] >= threshold))[0]
        ids = ids[scores[batch, ids].argsort(descending=True)[:max_rois * 5]]
        kept = []
        while ids.numel() and len(kept) < max_rois:
            index = ids[0]
            kept.append(index)
            if ids.numel() == 1:
                break
            overlap = box_iou(clipped[batch, index:index + 1], clipped[batch, ids[1:]])[0]
            ids = ids[1:][overlap <= nms_iou]
        ids = torch.stack(kept) if kept else torch.empty(0, device=boxes.device, dtype=torch.long)
        out_boxes.append(clipped[batch, ids])
        out_scores.append(scores[batch, ids].detach())
        image_ids.append(torch.full_like(ids, batch))
        anchor_ids.append(ids)
    return {'boxes': torch.cat(out_boxes), 'scores': torch.cat(out_scores), 'batch_indices': torch.cat(image_ids), 'anchor_indices': torch.cat(anchor_ids)}

def unpack_ground_truth(batch: dict) -> tuple[Tensor, Tensor, Tensor]:
    h, w = batch['img'].shape[-2:]
    boxes = xywh_to_xyxy(batch['bboxes']) * batch['bboxes'].new_tensor([w, h, w, h])
    ids, labels = (batch['batch_idx'].reshape(-1).long(), batch['cls'].reshape(-1).long())
    if len(boxes) != len(ids) or len(boxes) != len(labels):
        raise ValueError('GT labels, indices and boxes are misaligned')
    if ((ids < 0) | (ids >= len(batch['img']))).any():
        raise ValueError('invalid GT image index')
    if len(ids) > 1 and (ids[1:] < ids[:-1]).any():
        raise ValueError('native preprocess requires GT rows grouped in nondecreasing batch_idx order')
    if not torch.isfinite(boxes).all() or (boxes[:, 2:] <= boxes[:, :2]).any():
        raise ValueError('invalid GT boxes')
    return (boxes, ids, labels)

class _RecordingAssigner(nn.Module):

    def __init__(self, original, context):
        super().__init__()
        self.original, self.context = (original, context)

    def forward(self, *args, **kwargs):
        out = self.original(*args, **kwargs)
        if len(out) != 5:
            raise ValueError('audited TaskAlignedAssigner five-output contract required')
        self.context['gt_idx'] = out[4].long()
        return out
