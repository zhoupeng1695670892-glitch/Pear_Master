from __future__ import annotations
import math
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from .protected_race import PRACE

class InterventionCalibratedRoleEvidence(nn.Module):

    def __init__(self, visual_dim, texts: Tensor, roles: Tensor, prompt_valid: Tensor | None=None, embed_dim=128, attenuation=0.5, use_competition=True, protect_nuisance=True):
        super().__init__()
        if not math.isfinite(attenuation) or not 0 <= attenuation < 1:
            raise ValueError('attenuation must be finite in [0,1)')
        if not isinstance(texts, Tensor) or texts.ndim != 3 or min(texts.shape) < 1 or (not texts.is_floating_point()):
            raise ValueError('texts must be finite float [K,P,D]')
        pv = torch.ones(texts.shape[:2], dtype=torch.bool, device=texts.device) if prompt_valid is None else prompt_valid
        if not isinstance(pv, Tensor) or pv.shape != texts.shape[:2] or pv.dtype != torch.bool or (not bool(pv.any(-1).all())):
            raise ValueError('each attribute requires at least one valid prompt')
        pv = pv.detach().to(device=texts.device)
        texts = texts.detach().masked_fill(~pv[..., None], 0)
        if not bool(torch.isfinite(texts).all()):
            raise ValueError('valid text prompts must be finite')
        roles = torch.as_tensor(roles, device=texts.device)
        if roles.shape != (texts.shape[0],) or roles.dtype == torch.bool or roles.is_floating_point() or roles.is_complex():
            raise ValueError('roles must be an integer vector [K]')
        if bool(((roles < 0) | (roles > 2)).any()):
            raise ValueError('roles must use normal=0, damage=1, nuisance=2')
        self.base = PRACE(visual_dim, texts.shape[-1], embed_dim=embed_dim, use_competition=use_competition, protect_nuisance=protect_nuisance)
        with torch.no_grad():
            normalized = F.normalize(texts.detach().double()[pv], dim=-1, eps=1e-12)
            _, singular, vh = torch.linalg.svd(normalized, full_matrices=False)
            rank = int((singular > singular.max() * 1e-10).sum()) if len(singular) else 0
            if rank > embed_dim:
                raise ValueError('embed_dim must cover the numerical span of valid prompts')
            self.base.text_projection.weight.zero_()
            self.base.text_projection.weight[:rank].copy_(vh[:rank].to(self.base.text_projection.weight))
            self.base.text_projection.weight.requires_grad_(False)
        self.register_buffer('texts', texts.detach().clone())
        self.register_buffer('roles', torch.as_tensor(roles, dtype=torch.long, device=texts.device).clone())
        self.register_buffer('prompt_valid', pv.detach().clone())
        self.register_buffer('damage_indices', torch.where(self.roles == 1)[0])
        if not len(self.damage_indices):
            raise ValueError('at least one damage attribute is required')
        self.anchor_rank = rank
        self.attenuation = float(attenuation)
        self.susceptibility = nn.Sequential(nn.Linear(4, 16), nn.SiLU(), nn.Linear(16, 1))
        nn.init.zeros_(self.susceptibility[-1].weight)
        nn.init.constant_(self.susceptibility[-1].bias, -2.0)

    def forward(self, tokens: Tensor, token_mask: Tensor | None=None):
        out = self.base(tokens, self.texts, self.roles, token_mask, self.prompt_valid)
        damage = out['evidence'].index_select(-1, self.damage_indices)
        raw = out['raw_evidence'].index_select(-1, self.damage_indices)
        normal = out['role_logits'][..., :1].sigmoid().expand_as(damage)
        nuisance = out['nuisance_residual_logits'].sigmoid()
        inputs = torch.stack((raw, out['damage_competition'], normal, nuisance), -1).detach()
        predicted_change = self.susceptibility(inputs).squeeze(-1).sigmoid()
        predicted_change = predicted_change.masked_fill(~out['token_mask'][..., None], 0)
        factor = 1 - self.attenuation * predicted_change.detach()
        evidence = out['evidence'].index_copy(-1, self.damage_indices, damage * factor)
        out.update(evidence=evidence, uncalibrated_damage=damage, predicted_change=predicted_change, attenuation_factor=factor, damage_evidence=damage * factor)
        out['summary'], out['summary_mass'] = self.base._summarize(evidence, out['projected_visual'], out['token_mask'])
        return out

    @staticmethod
    def paired_loss(factual: dict, changed: list[dict]):
        if not changed:
            raise ValueError('at least one measured paired view is required')
        base = factual['uncalibrated_damage']
        mask = factual['token_mask']
        prediction = factual['predicted_change']
        if base.ndim != 3 or not base.is_floating_point() or mask.shape != base.shape[:2] or (mask.dtype != torch.bool) or (mask.device != base.device):
            raise ValueError('paired damage/support must be float [R,J,K] and bool [R,J]')
        if prediction.shape != base.shape or prediction.device != base.device or (not prediction.is_floating_point()):
            raise ValueError('predicted_change must match paired damage')
        weight = mask[..., None].expand_as(base)
        safe_base = base.masked_fill(~weight, 0)
        safe_prediction = prediction.masked_fill(~weight, 0)
        if not bool(torch.isfinite(safe_base).all()) or not bool(torch.isfinite(safe_prediction).all()):
            raise ValueError('active paired responses must be finite')
        safe_changed = []
        for view in changed:
            damage = view['uncalibrated_damage']
            if damage.shape != base.shape or damage.device != base.device or (not damage.is_floating_point()) or (not torch.equal(view['token_mask'], mask)):
                raise ValueError('paired views must have identical aligned token support')
            safe = damage.masked_fill(~weight, 0)
            if not bool(torch.isfinite(safe).all()):
                raise ValueError('active paired responses must be finite')
            safe_changed.append(safe)
        diffs = torch.stack([(view - safe_base).abs() for view in safe_changed])
        target = diffs.amax(0).detach()
        denom = weight.sum().clamp_min(1)
        calibration = ((safe_prediction - target).square() * weight).sum() / denom
        consistency = (diffs.square() * weight[None]).sum() / (len(changed) * denom)
        return {'calibration': calibration, 'consistency': consistency, 'measured_change': target}

    @staticmethod
    def partial_anchor_loss(evidence: Tensor, targets: Tensor, known: Tensor):
        if not evidence.is_floating_point() or not targets.is_floating_point():
            raise ValueError('anchor evidence and targets must be floating point')
        if targets.shape != evidence.shape or known.shape != evidence.shape or known.dtype != torch.bool:
            raise ValueError('targets/known must match evidence; known must be bool')
        if targets.device != evidence.device or known.device != evidence.device:
            raise ValueError('anchor tensors must share a device')
        safe_targets = targets.detach().masked_fill(~known, 0)
        safe_evidence = evidence.masked_fill(~known, 0.5)
        if not bool(torch.isfinite(safe_targets).all()) or bool(((safe_targets < 0) | (safe_targets > 1)).any()):
            raise ValueError('known targets must be finite probabilities')
        if not bool(torch.isfinite(safe_evidence).all()) or bool(((safe_evidence < 0) | (safe_evidence > 1)).any()):
            raise ValueError('known evidence must be finite probabilities')
        loss = F.binary_cross_entropy(safe_evidence.clamp(1e-06, 1 - 1e-06), safe_targets, reduction='none')
        return (loss * known).sum() / known.sum().clamp_min(1)

    @staticmethod
    def labeled_intervention_loss(factual: Tensor, changed: Tensor, changed_targets: Tensor, target_known: Tensor, invariant_known: Tensor):
        if changed.shape != factual.shape or invariant_known.shape != factual.shape or invariant_known.dtype != torch.bool:
            raise ValueError('intervention tensors must align')
        if changed.device != factual.device or invariant_known.device != factual.device:
            raise ValueError('intervention tensors must share a device')
        anchor = InterventionCalibratedRoleEvidence.partial_anchor_loss(changed, changed_targets, target_known)
        if bool((target_known & invariant_known).any()):
            raise ValueError('changed and invariant supervision must be disjoint')
        safe_factual = factual.detach().masked_fill(~invariant_known, 0)
        safe_changed = changed.masked_fill(~invariant_known, 0)
        if not bool(torch.isfinite(safe_factual).all()) or not bool(torch.isfinite(safe_changed).all()):
            raise ValueError('known invariant responses must be finite')
        delta = (safe_changed - safe_factual).square()
        return anchor + delta.sum() / invariant_known.sum().clamp_min(1)
__all__ = ['InterventionCalibratedRoleEvidence']
