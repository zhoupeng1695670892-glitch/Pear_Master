from __future__ import annotations
import math
import torch
from torch import nn
from .local_support import LocalSupportPatchRepresentation
from .calibrated_evidence import InterventionCalibratedRoleEvidence
from .boundary_ordinal import BoundaryEvidenceOrdinal
from .pipeline import EMAEvidenceHead
from .decision_preserving_loss import BlockSufficiencySelector, DecisionPreservingIoULoss

class PearGradingHeadV3(nn.Module):
    decision_evidence = True

    def __init__(self, text_bank, dim=128, grid_size=28, patch_size=4, num_grades=3, competition=True, interactions=True, attenuation=0.5):
        super().__init__()
        self.text_bank = text_bank
        self.local = LocalSupportPatchRepresentation(dim, grid_size, patch_size)
        self.race = InterventionCalibratedRoleEvidence(dim, text_bank.embeddings, text_bank.roles, text_bank.prompt_valid, embed_dim=dim, attenuation=attenuation, use_competition=competition)
        self.ordinal = BoundaryEvidenceOrdinal(int(text_bank.damage_indices.numel()), num_grades=num_grades, use_interactions=interactions)

    def forward(self, images, boxes, batch_indices, support=None, *, return_contributions=False):
        local = self.local(images, boxes, batch_indices, support)
        race = self.race(local['tokens'], local['token_valid'])
        h, w = self.local.grid_size
        evidence = race['damage_evidence'].transpose(1, 2).reshape(len(boxes), len(self.race.damage_indices), h, w)
        ordinal = self.ordinal(evidence, local['support'], local['valid'], return_contributions=return_contributions)
        return {'local': local, 'race': race, 'ordinal': ordinal, 'evidence': evidence, 'support': local['support'], 'p': ordinal['logp'].exp(), 'logp': ordinal['logp'], 'q': ordinal['q'], 'valid': ordinal['valid']}

    def calibration_objective(self, output, gains=(0.9, 1.1), *, anchor_targets=None, anchor_known=None):
        if not gains or any((not math.isfinite(x) or x <= 0 for x in gains)):
            raise ValueError('exposure gains must be finite and positive')
        local = output['local']
        views = []
        for gain in gains:
            changed = (local['patches'] * gain).clamp(0, 1)
            tokens = self.local.encode_patches(changed, local['token_valid'])
            views.append(self.race(tokens, local['token_valid']))
        losses = self.race.paired_loss(output['race'], views)
        zero = output['evidence'].sum() * 0
        if (anchor_targets is None) != (anchor_known is None):
            raise ValueError('anchor targets and known mask must be supplied together')
        losses['anchors'] = zero if anchor_targets is None else self.race.partial_anchor_loss(output['race']['evidence'], anchor_targets, anchor_known)
        return losses

class DecisionEvidenceTeacher(EMAEvidenceHead):

    def __init__(self, head, decay=0.99, epsilon=0.01, block_size=4, eligibility_threshold=0.5):
        super().__init__(head, decay)
        if not 0 <= eligibility_threshold <= 1:
            raise ValueError('eligibility_threshold must be in [0,1]')
        self.epsilon, self.block_size = (epsilon, block_size)
        self.eligibility_threshold = float(eligibility_threshold)

    @torch.no_grad()
    def forward(self, images, gt_boxes, batch_indices, labels, support=None):
        if labels.shape != (len(gt_boxes),) or labels.is_floating_point() or labels.is_complex() or (labels.dtype == torch.bool):
            raise ValueError('labels must be integer [G]')
        if bool(((labels < 0) | (labels >= self.head.ordinal.num_grades)).any()):
            raise ValueError('labels outside ordinal grades')
        limits = gt_boxes.new_tensor([images.shape[-1], images.shape[-2]])
        if bool(((gt_boxes[:, :2] < 0) | (gt_boxes[:, 2:] > limits)).any()):
            raise ValueError('decision reference requires GT boxes already clipped to the image')
        out = self.head(images.detach(), gt_boxes.detach(), batch_indices, support, return_contributions=False)
        confidence, predicted = out['p'].max(-1)
        eligible = out['valid'] & (predicted == labels) & (confidence >= self.eligibility_threshold)
        selector = BlockSufficiencySelector(self.head.ordinal, epsilon=self.epsilon, block_size=self.block_size)
        bank = selector.build_reference(out['evidence'], support=out['support'], valid=out['valid'], eligibility=eligible.to(out['evidence'].dtype))
        loss_fn = DecisionPreservingIoULoss(self.head.ordinal)
        return (bank, loss_fn, selector.last_diagnostics)
__all__ = ['PearGradingHeadV3', 'DecisionEvidenceTeacher']
