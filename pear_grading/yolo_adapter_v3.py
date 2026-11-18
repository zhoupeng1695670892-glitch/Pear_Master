from __future__ import annotations
import math
import torch
from torch import nn
from .yolo_adapter import decode_dense, select_candidates, unpack_ground_truth, box_iou, _RecordingAssigner
from .pipeline import grading_loss
from .pipeline_v3 import DecisionEvidenceTeacher

class _DecisionBboxAdapter(nn.Module):

    def __init__(self, original, loss_fn, context):
        super().__init__()
        self.original, self.loss_fn, self.context = (original, loss_fn, context)

    def forward(self, pred_dist, pred_bboxes, anchor_points, target_bboxes, target_scores, target_scores_sum, fg_mask, imgsz, stride):
        _, dfl = self.original(pred_dist, pred_bboxes, anchor_points, target_bboxes, target_scores, target_scores_sum, fg_mask, imgsz, stride)
        if 'gt_idx' not in self.context:
            raise RuntimeError('bbox loss called before captured assignment')
        b, a = torch.where(fg_mask)
        local = self.context['gt_idx'][b, a]
        if bool(((local < 0) | (local >= self.context['counts'][b])).any()):
            raise ValueError('positive assignment contains an invalid image-local GT index')
        ids = self.context['offsets'][b] + local
        values = self.loss_fn(pred_bboxes[fg_mask], target_bboxes[fg_mask], self.context['bank'], gt_indices=ids, evidence_strength=self.context['strength'], reduction='none')
        weights = target_scores.sum(-1)[fg_mask]
        return ((values * weights).sum() / target_scores_sum, dfl)

def native_loss_with_decisions(criterion, preds, det_batch, bank, gt_batch_indices, loss_fn, evidence_strength=1.0):
    native = getattr(criterion, 'native_criterion', criterion)
    if not all((hasattr(native, key) for key in ('assigner', 'bbox_loss'))):
        raise TypeError('requires audited dense v8DetectionLoss contract')
    n = len(bank.evidence)
    bsize = len(det_batch['img'])
    if gt_batch_indices.shape != (n,) or gt_batch_indices.dtype == torch.bool or gt_batch_indices.is_floating_point() or gt_batch_indices.is_complex() or (gt_batch_indices.device != bank.evidence.device):
        raise ValueError('GT image indices must be integer [G] on the bank device')
    if bool(((gt_batch_indices < 0) | (gt_batch_indices >= bsize)).any()):
        raise ValueError('GT image indices outside the batch')
    if n > 1 and bool((gt_batch_indices[1:] < gt_batch_indices[:-1]).any()):
        raise ValueError('GT rows must follow nondecreasing image order')
    batch_ids = det_batch['batch_idx'].reshape(-1)
    if len(det_batch['bboxes']) != n or det_batch['cls'].numel() != n or batch_ids.device != gt_batch_indices.device or (not torch.equal(batch_ids, gt_batch_indices)):
        raise ValueError('reference GT rows must align with detection batch GT rows')
    counts = torch.bincount(gt_batch_indices.long(), minlength=bsize)
    context = {'bank': bank, 'strength': evidence_strength, 'offsets': counts.cumsum(0) - counts, 'counts': counts}
    assigner, bbox_loss = (native.assigner, native.bbox_loss)
    native.assigner = _RecordingAssigner(assigner, context)
    native.bbox_loss = _DecisionBboxAdapter(bbox_loss, loss_fn, context)
    try:
        return criterion(preds, det_batch)
    finally:
        native.assigner, native.bbox_loss = (assigner, bbox_loss)

class YOLOMasterPearV3(nn.Module):

    def __init__(self, detector, grading_head, max_rois=100, ema_decay=0.99, box_loss_mode='evidence', calibration_gain=0.1, consistency_gain=0.1, anchor_gain=1.0, epsilon=0.01, block_size=4):
        super().__init__()
        if int(detector.model[-1].nc) != 1:
            raise ValueError('detector must have one foreground class')
        if box_loss_mode not in {'native', 'evidence'}:
            raise ValueError('box_loss_mode must be native or evidence')
        if any((not math.isfinite(x) or x < 0 for x in (calibration_gain, consistency_gain, anchor_gain))):
            raise ValueError('loss gains must be finite and nonnegative')
        self.detector, self.grading_head = (detector, grading_head)
        self.evidence_teacher = DecisionEvidenceTeacher(grading_head, ema_decay, epsilon, block_size)
        self.max_rois, self.box_loss_mode = (max_rois, box_loss_mode)
        self.calibration_gain, self.consistency_gain, self.anchor_gain = (calibration_gain, consistency_gain, anchor_gain)
        self._native_criterion = None

    def close(self):
        pass

    def forward(self, images, *, compute_grades=True, **detector_kwargs):
        result = self.detector(images, **detector_kwargs)
        raw = result[1] if isinstance(result, tuple) else result
        if not isinstance(raw, dict) or not {'boxes', 'scores', 'feats'} <= raw.keys():
            raise ValueError('requires dense non-end2end TextGuideDetect dictionary')
        boxes, scores = decode_dense(raw, self.detector.model[-1].stride)
        proposal = select_candidates(boxes, scores, images.shape[-2:], self.max_rois)
        out = {'raw': raw, 'proposals': proposal, 'boxes': proposal['boxes'], 'batch_indices': proposal['batch_indices']}
        if compute_grades:
            grade = self.grading_head(images, proposal['boxes'], proposal['batch_indices'])
            out.update(grading=grade, grade_scores=proposal['scores'][:, None] * grade['p'])
        return out

    @staticmethod
    def _gt_slice(out, start):
        return {'local': {k: out['local'][k][start:] for k in ('patches', 'tokens', 'token_valid')}, 'race': {k: out['race'][k][start:] for k in ('token_mask', 'uncalibrated_damage', 'predicted_change', 'evidence')}, 'evidence': out['evidence'][start:]}

    def loss(self, batch, evidence_strength=1.0, grade_gain=1.0, include_gt_rois=True, match_iou=0.5, **detector_kwargs):
        if not self.training:
            raise RuntimeError('call train() before loss')
        if not 0 < match_iou <= 1 or not math.isfinite(grade_gain) or grade_gain < 0:
            raise ValueError('invalid match_iou or grade_gain')
        out = self(batch['img'], compute_grades=False, **detector_kwargs)
        gt_boxes, gt_ids, labels = unpack_ground_truth(batch)
        if bool(((labels < 0) | (labels >= self.grading_head.ordinal.num_grades)).any()):
            raise ValueError('GT grade out of range')
        support = batch.get('observation_support')
        det_batch = dict(batch)
        det_batch['cls'] = torch.zeros_like(batch['cls'])
        if self._native_criterion is None:
            self._native_criterion = self.detector.init_criterion()
        if self.box_loss_mode == 'native':
            det_loss, items = self._native_criterion(out['raw'], det_batch)
            bank, diagnostics = (None, {})
        else:
            bank, box_loss, diagnostics = self.evidence_teacher(batch['img'], gt_boxes, gt_ids, labels, support)
            det_loss, items = native_loss_with_decisions(self._native_criterion, out['raw'], det_batch, bank, gt_ids, box_loss, evidence_strength)
        roi = out['proposals']
        matched = torch.full((len(roi['boxes']),), -1, device=gt_ids.device, dtype=torch.long)
        with torch.no_grad():
            for b in range(len(batch['img'])):
                r, g = (torch.where(roi['batch_indices'] == b)[0], torch.where(gt_ids == b)[0])
                if len(r) and len(g):
                    quality, local = box_iou(roi['boxes'][r], gt_boxes[g]).max(-1)
                    keep = quality >= match_iou
                    matched[r[keep]] = g[local[keep]]
        keep = matched >= 0
        grade_boxes, grade_ids, groups = (roi['boxes'][keep], roi['batch_indices'][keep], matched[keep])
        proposal_count = len(groups)
        all_support = None
        if include_gt_rois:
            grade_boxes, grade_ids = (torch.cat((grade_boxes, gt_boxes)), torch.cat((grade_ids, gt_ids)))
            groups = torch.cat((groups, torch.arange(len(gt_boxes), device=gt_ids.device)))
            if support is not None:
                gt_support = support[:, 0] if support.ndim == 4 else support
                all_support = torch.cat((gt_support.new_ones((proposal_count, *self.grading_head.local.grid_size)), gt_support))
        grade_out = self.grading_head(batch['img'], grade_boxes, grade_ids, all_support)
        grade = grading_loss(grade_out, labels[groups], groups)
        calibration_out = self._gt_slice(grade_out, proposal_count) if include_gt_rois else self.grading_head(batch['img'], gt_boxes, gt_ids, support)
        losses = self.grading_head.calibration_objective(calibration_out, anchor_targets=batch.get('attribute_targets'), anchor_known=batch.get('attribute_known'))
        auxiliary = self.calibration_gain * (losses['calibration'] + self.consistency_gain * losses['consistency'])
        auxiliary = auxiliary + self.anchor_gain * losses['anchors']
        total = det_loss.sum() + len(batch['img']) * (grade_gain * grade + auxiliary)
        return (total, {'detection_items': items, 'grade_nll': grade.detach(), 'calibration_loss': losses['calibration'].detach(), 'consistency_loss': losses['consistency'].detach(), 'anchor_loss': losses['anchors'].detach(), 'num_grade_rois': len(groups), 'evidence_strength': evidence_strength, 'evidence_valid': None if bank is None else bank.valid, 'evidence_eligibility': None if bank is None else bank.eligibility, 'selector_diagnostics': diagnostics})

    @torch.no_grad()
    def update_teacher(self):
        self.evidence_teacher.update(self.grading_head)
__all__ = ['YOLOMasterPearV3', 'native_loss_with_decisions']
