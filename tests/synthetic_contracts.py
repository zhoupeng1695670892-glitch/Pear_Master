from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F
from pear_grading.yolo_adapter import decode_dense, unpack_ground_truth

class SyntheticAssigner(nn.Module):

    def forward(self, scores, boxes, anchors, gt_labels, gt_boxes, mask_gt):
        batch_size, anchors_count, _ = scores.shape
        target_labels = torch.zeros((batch_size, anchors_count), device=boxes.device, dtype=torch.long)
        target_boxes = torch.zeros_like(boxes)
        target_scores = torch.zeros_like(scores)
        foreground = torch.zeros((batch_size, anchors_count), device=boxes.device, dtype=torch.bool)
        gt_indices = torch.zeros_like(target_labels)
        for image in range(batch_size):
            count = int(mask_gt[image].sum())
            for anchor in range(min(count, anchors_count)):
                local_gt = count - 1 - anchor
                foreground[image, anchor] = True
                gt_indices[image, anchor] = local_gt
                target_boxes[image, anchor] = gt_boxes[image, local_gt]
                target_labels[image, anchor] = gt_labels[image, local_gt, 0].long()
                target_scores[image, anchor, 0] = 0.25 if anchor == 0 else 0.75
        return (target_labels, target_boxes, target_scores, foreground, gt_indices)

class SyntheticBboxLoss(nn.Module):

    def __init__(self):
        super().__init__()
        self.calls = 0
        self.last_dfl = None

    def forward(self, pred_dist, pred_bboxes, anchor_points, target_bboxes, target_scores, target_scores_sum, fg_mask, imgsz, stride):
        self.calls += 1
        old_iou = pred_bboxes.sum() * 0 + 123.0
        dfl = pred_dist.square().mean() * 0.01 + 7.0
        self.last_dfl = dfl.detach().clone()
        return (old_iou, dfl)

class SyntheticCriterion:

    def __init__(self, strides):
        self.strides = strides
        self.assigner = SyntheticAssigner()
        self.bbox_loss = SyntheticBboxLoss()
        self.fail_after_assignment = False
        self.last_cls = None

    def __call__(self, preds, batch):
        self.last_cls = batch['cls'].detach().clone()
        pixel_boxes, scores = decode_dense(preds, self.strides)
        batch_size, anchors_count, _ = pixel_boxes.shape
        boxes, image_ids, labels = unpack_ground_truth(batch)
        counts = torch.bincount(image_ids, minlength=batch_size)
        max_gt = int(counts.max()) if counts.numel() else 0
        gt_boxes = boxes.new_zeros((batch_size, max_gt, 4))
        gt_labels = boxes.new_zeros((batch_size, max_gt, 1))
        mask_gt = torch.zeros((batch_size, max_gt, 1), dtype=torch.bool, device=boxes.device)
        for image in range(batch_size):
            selected = image_ids == image
            count = int(counts[image])
            gt_boxes[image, :count] = boxes[selected]
            gt_labels[image, :count, 0] = labels[selected].to(boxes.dtype)
            mask_gt[image, :count] = True
        anchors = pixel_boxes.new_zeros((anchors_count, 2))
        _, target_boxes, target_scores, foreground, _ = self.assigner(scores[..., None].detach(), pixel_boxes.detach(), anchors, gt_labels, gt_boxes, mask_gt)
        if self.fail_after_assignment:
            raise RuntimeError('synthetic failure after assignment')
        zero = preds['boxes'].sum() * 0
        iou, dfl = (zero, zero)
        if foreground.any():
            stride = self.strides[0]
            stride_tensor = pixel_boxes.new_full((anchors_count, 1), float(stride))
            iou, dfl = self.bbox_loss(preds['boxes'].permute(0, 2, 1), pixel_boxes / stride, anchors, target_boxes / stride, target_scores, target_scores.sum().clamp_min(1), foreground, pixel_boxes.new_tensor(batch['img'].shape[-2:]), stride_tensor)
        classification = F.binary_cross_entropy_with_logits(preds['scores'].permute(0, 2, 1), target_scores)
        items = torch.stack((iou, classification, dfl))
        return (items * batch_size, items.detach())

class SyntheticDenseHead(nn.Module):

    def __init__(self):
        super().__init__()
        self.nc = 1
        self.reg_max = 4
        self.register_buffer('stride', torch.tensor([8.0]))
        self.box = nn.Conv2d(6, 4 * self.reg_max, 1)
        self.score = nn.Conv2d(6, 1, 1)
        nn.init.normal_(self.box.weight, std=0.01)
        with torch.no_grad():
            self.box.bias.copy_(torch.tensor([-3.0, 3.0, -3.0, -3.0]).repeat(4))
        nn.init.normal_(self.score.weight, std=0.01)
        nn.init.constant_(self.score.bias, 1.0)

    def forward(self, features):
        batch_size = features.shape[0]
        return {'boxes': self.box(features).reshape(batch_size, 16, -1), 'scores': self.score(features).reshape(batch_size, 1, -1), 'feats': [features]}

class SyntheticDetector(nn.Module):

    def __init__(self):
        super().__init__()
        self.model = nn.ModuleList((nn.Conv2d(3, 4, 3, stride=4, padding=1), nn.Conv2d(4, 6, 3, stride=2, padding=1), SyntheticDenseHead()))
        self.native = SyntheticCriterion(self.model[-1].stride)

    def forward(self, images):
        p2 = self.model[0](images)
        p3 = self.model[1](p2)
        raw = self.model[2](p3)
        return raw if self.training else (images.new_empty((len(images), 5, 0)), raw)

    def init_criterion(self):
        return self.native

def make_batch(batch_size=3, empty=False):
    torch.manual_seed(5)
    if empty:
        return {'img': torch.randn(batch_size, 3, 32, 32), 'bboxes': torch.empty(0, 4), 'cls': torch.empty(0, 1), 'batch_idx': torch.empty(0, dtype=torch.long)}
    assert batch_size == 3
    return {'img': torch.randn(3, 3, 32, 32), 'bboxes': torch.tensor([[0.25, 0.25, 0.4, 0.4], [0.7, 0.7, 0.4, 0.4], [0.5, 0.5, 0.5, 0.5]]), 'cls': torch.tensor([[0.0], [2.0], [1.0]]), 'batch_idx': torch.tensor([0, 0, 2])}

class RepeatedSyntheticAssigner(SyntheticAssigner):

    def forward(self, scores, boxes, anchors, gt_labels, gt_boxes, mask_gt):
        labels, targets, weights, fg, indices = super().forward(scores, boxes, anchors, gt_labels, gt_boxes, mask_gt)
        for b in range(len(scores)):
            count = int(mask_gt[b].sum())
            for a in range(min(count * 2, scores.shape[1])):
                local_gt = count - 1 - a % count
                targets[b, a] = gt_boxes[b, local_gt]
                labels[b, a] = gt_labels[b, local_gt, 0].long()
                weights[b, a, 0] = 0.25 + 0.1 * a
                fg[b, a] = True
                indices[b, a] = local_gt
        return (labels, targets, weights, fg, indices)

def dense_batch(empty_middle=False):
    batch = make_batch()
    if not empty_middle:
        batch['img'] = batch['img'][[0, 2]]
        batch['batch_idx'] = torch.tensor([0, 0, 1])
    batch['cls'] = torch.zeros_like(batch['cls'])
    return batch
