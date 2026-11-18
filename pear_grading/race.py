from __future__ import annotations
import math
from typing import Sequence
import torch
from torch import Tensor, nn
from torch.nn import functional as F

class RACE(nn.Module):

    def __init__(self, visual_dim: int, text_dim: int, embed_dim: int=128, prompt_temperature: float=0.2, similarity_temperature: float=0.1, competition_temperature: float=1.0, topk_ratio: float=0.1, use_competition: bool=True, deduplicate_prompts: bool=True) -> None:
        super().__init__()
        if min(visual_dim, text_dim, embed_dim) < 1:
            raise ValueError('All feature dimensions must be positive.')
        for name, value in (('prompt_temperature', prompt_temperature), ('similarity_temperature', similarity_temperature), ('competition_temperature', competition_temperature)):
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f'{name} must be finite and positive.')
        if not 0 < topk_ratio <= 1:
            raise ValueError('topk_ratio must be in (0, 1].')
        self.visual_dim = visual_dim
        self.text_dim = text_dim
        self.embed_dim = embed_dim
        self.prompt_temperature = float(prompt_temperature)
        self.similarity_temperature = float(similarity_temperature)
        self.competition_temperature = float(competition_temperature)
        self.topk_ratio = float(topk_ratio)
        self.use_competition = bool(use_competition)
        self.deduplicate_prompts = bool(deduplicate_prompts)
        self.visual_projection = nn.Linear(visual_dim, embed_dim, bias=False)
        self.text_projection = nn.Linear(text_dim, embed_dim, bias=False)

    def _summarize(self, evidence: Tensor, tokens: Tensor, mask: Tensor) -> tuple[Tensor, Tensor]:
        rois, spatial, attributes = evidence.shape
        if spatial == 0:
            zero = tokens.sum(dim=1)[:, None, :].expand(rois, attributes, -1) * 0
            return (zero, evidence.sum(dim=1))
        count = mask.sum(dim=1)
        keep_count = torch.ceil(count.to(evidence.dtype) * self.topk_ratio).long()
        max_keep = max(1, math.ceil(spatial * self.topk_ratio))
        by_attribute = evidence.transpose(1, 2)
        ranking = by_attribute.masked_fill(~mask[:, None, :], -torch.inf)
        indices = ranking.argsort(dim=-1, descending=True, stable=True)[..., :max_keep]
        values = by_attribute.gather(-1, indices)
        selected = torch.arange(max_keep, device=evidence.device)[None, None, :] < keep_count[:, None, None]
        weights = values * selected.to(values.dtype)
        mass = weights.sum(dim=-1)
        normalized = weights / mass.clamp_min(1e-08).unsqueeze(-1)
        expanded = tokens[:, None, :, :].expand(-1, attributes, -1, -1)
        chosen_tokens = expanded.gather(2, indices[..., None].expand(-1, -1, -1, self.embed_dim))
        summary = (chosen_tokens * normalized[..., None]).sum(dim=2)
        mean_selected_evidence = mass / keep_count.clamp_min(1).to(mass.dtype)[:, None]
        return (summary, mean_selected_evidence)

    def forward(self, tokens: Tensor, texts: Tensor, role_groups: Tensor | Sequence[int], token_mask: Tensor | None=None, prompt_valid: Tensor | None=None) -> dict[str, Tensor]:
        if tokens.ndim != 3 or tokens.shape[-1] != self.visual_dim:
            raise ValueError(f'tokens must have shape [R, J, {self.visual_dim}].')
        if texts.ndim != 3 or texts.shape[-1] != self.text_dim or min(texts.shape[:2]) < 1:
            raise ValueError(f'texts must have shape [K>0, P>0, {self.text_dim}].')
        if not tokens.is_floating_point() or not texts.is_floating_point():
            raise TypeError('tokens and texts must be floating point tensors.')
        rois, spatial, _ = tokens.shape
        attributes, prompts, _ = texts.shape
        roles = torch.as_tensor(role_groups, device=tokens.device)
        if roles.shape != (attributes,) or roles.dtype == torch.bool or roles.is_floating_point():
            raise ValueError('role_groups must be a one-dimensional integer vector of length K.')
        roles = roles.long()
        if bool(((roles < 0) | (roles > 2)).any()):
            raise ValueError('role_groups values must be 0, 1, or 2.')
        mask = torch.ones((rois, spatial), dtype=torch.bool, device=tokens.device) if token_mask is None else token_mask.to(device=tokens.device, dtype=torch.bool)
        valid = torch.ones((attributes, prompts), dtype=torch.bool, device=tokens.device) if prompt_valid is None else prompt_valid.to(device=tokens.device, dtype=torch.bool)
        if mask.shape != (rois, spatial) or valid.shape != (attributes, prompts):
            raise ValueError('token_mask or prompt_valid has an incompatible shape.')
        if not bool(valid.any(dim=-1).all()):
            raise ValueError('Every attribute must have at least one valid prompt.')
        frozen_texts = texts.detach().to(device=tokens.device, dtype=tokens.dtype)
        frozen_texts = frozen_texts.masked_fill(~valid[..., None], 0)
        if self.deduplicate_prompts:
            same = (frozen_texts[:, :, None, :] == frozen_texts[:, None, :, :]).all(dim=-1)
            earlier = torch.ones((prompts, prompts), device=tokens.device, dtype=torch.bool).tril(-1)
            duplicate = (same & earlier[None, :, :] & valid[:, None, :]).any(dim=-1)
            valid = valid & ~duplicate
        safe_tokens = tokens.masked_fill(~mask[..., None], 0)
        z = self.visual_projection(safe_tokens)
        t = self.text_projection(frozen_texts)
        reduction_dtype = torch.float64 if z.dtype == torch.float64 else torch.float32
        z = F.normalize(z.to(reduction_dtype), dim=-1, eps=1e-06)
        t = F.normalize(t.to(reduction_dtype), dim=-1, eps=1e-06)
        with torch.autocast(device_type=tokens.device.type, enabled=False):
            similarities = torch.einsum('rjd,kpd->rjkp', z, t) / self.similarity_temperature
        scaled = (similarities / self.prompt_temperature).masked_fill(~valid[None, None, :, :], -torch.inf)
        prompt_count = valid.sum(dim=-1).to(reduction_dtype)
        attribute_logits = self.prompt_temperature * (torch.logsumexp(scaled, dim=-1) - prompt_count.log()[None, None, :])
        role_logits = []
        for role in range(3):
            in_role = roles == role
            if bool(in_role.any()):
                role_values = attribute_logits[..., in_role] / self.competition_temperature
                role_logits.append(self.competition_temperature * (torch.logsumexp(role_values, dim=-1) - in_role.sum().to(reduction_dtype).log()))
            else:
                role_logits.append(attribute_logits.new_full((rois, spatial), -torch.finfo(reduction_dtype).max))
        role_logits_tensor = torch.stack(role_logits, dim=-1)
        competition = F.softmax(role_logits_tensor / self.competition_temperature, dim=-1)
        raw_evidence = attribute_logits.sigmoid()
        evidence = raw_evidence * competition.index_select(-1, roles) if self.use_competition else raw_evidence
        observed = mask[..., None]
        evidence = evidence.masked_fill(~observed, 0)
        raw_evidence = raw_evidence.masked_fill(~observed, 0)
        attribute_logits = attribute_logits.masked_fill(~observed, 0)
        competition = competition.masked_fill(~observed, 0)
        role_logits_tensor = role_logits_tensor.masked_fill(~observed, 0)
        summary, summary_mass = self._summarize(evidence, z, mask)
        return {'projected_visual': z, 'projected_text': t, 'evidence': evidence, 'raw_evidence': raw_evidence, 'attribute_logits': attribute_logits, 'competition': competition, 'role_logits': role_logits_tensor, 'summary': summary, 'summary_mass': summary_mass, 'token_mask': mask, 'effective_prompt_valid': valid, 'valid_roi': mask.any(dim=-1)}
