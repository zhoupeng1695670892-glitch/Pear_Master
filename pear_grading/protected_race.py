from __future__ import annotations
import torch
from torch import nn
from .race import RACE

class PRACE(RACE):

    def __init__(self, *args, protect_nuisance=True, rank_rtol=1e-05, **kwargs):
        super().__init__(*args, **kwargs)
        if not 0 < rank_rtol < 1:
            raise ValueError('rank_rtol must be in (0,1)')
        self.protect_nuisance = bool(protect_nuisance)
        self.rank_rtol = float(rank_rtol)

    def forward(self, tokens, texts, role_groups, token_mask=None, prompt_valid=None):
        out = super().forward(tokens, texts, role_groups, token_mask, prompt_valid)
        z, t = (out['projected_visual'], out['projected_text'])
        roles = torch.as_tensor(role_groups, device=z.device, dtype=torch.long)
        damage = torch.where(roles == 1)[0]
        nuisance = torch.where(roles == 2)[0]
        if not len(damage):
            raise ValueError('PRACE requires at least one damage type')
        valid = out['effective_prompt_valid']
        tau = self.competition_temperature
        neg_inf = -torch.finfo(z.dtype).max
        normal = out['role_logits'][..., 0]
        local_competition, residual_logits, residual_norms, ranks = ([], [], [], [])
        with torch.autocast(device_type=z.device.type, enabled=False):
            for k in damage.tolist():
                with torch.no_grad():
                    _, singular, vh = torch.linalg.svd(t[k, valid[k]].detach(), full_matrices=False)
                    keep = singular > singular.max() * self.rank_rtol
                    basis = vh[keep]
                ranks.append(int(keep.sum()))
                if len(nuisance):
                    nt = t[nuisance]
                    residual = nt - nt @ basis.T @ basis if self.protect_nuisance else nt
                    residual_norms.append(residual.norm(dim=-1).masked_fill(~valid[nuisance], 0).detach())
                    similarity = torch.einsum('rjd,kpd->rjkp', z, residual) / self.similarity_temperature
                    terms = (similarity / self.prompt_temperature).masked_fill(~valid[nuisance][None, None], -torch.inf)
                    na = self.prompt_temperature * (torch.logsumexp(terms, -1) - valid[nuisance].sum(-1).to(z).log())
                    ng = tau * (torch.logsumexp(na / tau, -1) - na.new_tensor(len(nuisance)).log())
                else:
                    ng = z.new_full(z.shape[:2], neg_inf)
                    residual_norms.append(t.new_zeros((0, t.shape[1])))
                dk = out['attribute_logits'][..., k]
                probability = torch.stack((normal, dk, ng), -1).div(tau).softmax(-1)[..., 1]
                local_competition.append(probability)
                residual_logits.append(ng)
            comp = torch.stack(local_competition, -1)
            new_damage = out['raw_evidence'].index_select(-1, damage)
            if self.use_competition:
                new_damage = new_damage * comp
            evidence = out['evidence'].index_copy(-1, damage, new_damage)
            evidence = evidence.masked_fill(~out['token_mask'][..., None], 0)
        out['evidence'] = evidence
        out['damage_competition'] = comp.masked_fill(~out['token_mask'][..., None], 0)
        out['nuisance_residual_logits'] = torch.stack(residual_logits, -1).masked_fill(~out['token_mask'][..., None], 0)
        out['nuisance_residual_norms'] = torch.stack(residual_norms, 0)
        out['protected_damage_indices'] = damage
        out['nuisance_prompt_indices'] = nuisance
        out['damage_span_ranks'] = torch.tensor(ranks, device=z.device)
        out['summary'], out['summary_mass'] = self._summarize(evidence, z, out['token_mask'])
        return out
