from __future__ import annotations
import math
from typing import Sequence
import torch
from torch import Tensor, nn
from torch.nn import functional as F

class BoundaryEvidenceOrdinal(nn.Module):

    def __init__(self, num_damage_types: int, num_grades: int=3, thresholds: Sequence[float]=(0.0, 0.25, 0.5, 0.75), tail_fractions: Sequence[float]=(0.01, 0.05, 0.2), use_interactions: bool=True) -> None:
        super().__init__()
        for name, value, minimum in (('num_damage_types', num_damage_types, 1), ('num_grades', num_grades, 2)):
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(f'{name} must be an integer >= {minimum}')
        levels = self._fixed_values(thresholds, 'thresholds', allow_zero=True)
        tails = self._fixed_values(tail_fractions, 'tail_fractions', allow_zero=False)
        if not isinstance(use_interactions, bool):
            raise TypeError('use_interactions must be bool')
        self.num_damage_types = num_damage_types
        self.num_grades = num_grades
        self.num_boundaries = num_grades - 1
        self.num_thresholds = len(levels)
        self.num_tails = len(tails)
        self.use_interactions = use_interactions
        self.register_buffer('thresholds', torch.tensor(levels, dtype=torch.float64))
        self.register_buffer('tail_fractions', torch.tensor(tails, dtype=torch.float64))
        self.type_pairs = tuple(((a, b) for a in range(num_damage_types) for b in range(a + 1, num_damage_types)))
        self.num_features = num_damage_types * self.num_thresholds * (self.num_tails + 2)
        if use_interactions:
            self.num_features += num_damage_types * self.num_tails + len(self.type_pairs)
        self.raw_weights = nn.Parameter(torch.full((self.num_boundaries, self.num_features), math.log(math.expm1(1.0))))
        self.bias = nn.Parameter(torch.linspace(-1.0, -2.0, self.num_boundaries))

    @staticmethod
    def _fixed_values(values: Sequence[float], name: str, *, allow_zero: bool) -> tuple[float, ...]:
        if not isinstance(values, (tuple, list)) or not values:
            raise ValueError(f'{name} must be a nonempty sequence')
        if any((isinstance(value, bool) for value in values)):
            raise ValueError(f'{name} must contain real fractions, not booleans')
        result = tuple((float(value) for value in values))
        admissible = (lambda v: 0 <= v < 1) if allow_zero else lambda v: 0 < v <= 1
        if any((not math.isfinite(value) or not admissible(value) for value in result)):
            interval = '[0,1)' if allow_zero else '(0,1]'
            raise ValueError(f'{name} must be finite and in {interval}')
        if any((a >= b for a, b in zip(result, result[1:]))):
            raise ValueError(f'{name} must be strictly increasing')
        return result

    @property
    def positive_weights(self) -> Tensor:
        return F.softplus(self.raw_weights) / self.num_features

    @staticmethod
    def _normalize_nonnegative(values: Tensor) -> tuple[Tensor, Tensor]:
        maximum = values.amax(dim=-1, keepdim=True)
        scaled = values / torch.where(maximum > 0, maximum, torch.ones_like(maximum))
        mass = scaled.sum(dim=-1, keepdim=True)
        normalized = scaled / torch.where(mass > 0, mass, torch.ones_like(mass))
        return (normalized, maximum[..., 0] > 0)

    def _prepare(self, evidence: Tensor, support: Tensor | None, valid: Tensor | None) -> tuple:
        if not isinstance(evidence, Tensor) or evidence.ndim != 4 or (not evidence.is_floating_point()):
            raise ValueError('evidence must be a floating-point [R,K,H,W] tensor')
        rois, types, height, width = evidence.shape
        if types != self.num_damage_types or height < 1 or width < 1:
            raise ValueError('evidence must have K=num_damage_types and positive H,W')
        dtype = torch.float64 if evidence.dtype == torch.float64 else torch.float32
        if valid is None:
            requested_valid = torch.ones(rois, dtype=torch.bool, device=evidence.device)
        else:
            if not isinstance(valid, Tensor) or valid.shape != (rois,) or valid.dtype != torch.bool:
                raise ValueError('valid must be a bool tensor [R]')
            requested_valid = valid.detach().to(device=evidence.device)
        if support is None:
            observed = evidence.new_ones((rois, height, width), dtype=dtype)
        else:
            if not isinstance(support, Tensor) or support.is_complex():
                raise ValueError('support must be a real tensor [R,H,W] or [R,1,H,W]')
            if support.shape == (rois, 1, height, width):
                support = support[:, 0]
            if support.shape != (rois, height, width):
                raise ValueError('support must have shape [R,H,W] or [R,1,H,W]')
            observed = support.detach().to(device=evidence.device, dtype=dtype)
        observed = observed.masked_fill(~requested_valid[:, None, None], 0).flatten(1)
        if not bool(torch.isfinite(observed).all()) or bool(((observed < 0) | (observed > 1)).any()):
            raise ValueError('active support must be finite and in [0,1]')
        site_weights, has_support = self._normalize_nonnegative(observed)
        valid_roi = requested_valid & has_support
        active = observed > 0
        damage = evidence.to(dtype).flatten(2).masked_fill(~active[:, None, :], 0)
        if not bool(torch.isfinite(damage).all()) or bool(((damage < 0) | (damage > 1)).any()):
            raise ValueError('observed evidence must be finite and in [0,1]')
        maximum = observed.amax(dim=-1, keepdim=True)
        edge_support = observed / torch.where(maximum > 0, maximum, torch.ones_like(maximum))
        return (damage, observed, site_weights, edge_support, valid_roi, height, width)

    def _statistics(self, damage: Tensor, site_weights: Tensor, edge_support: Tensor, height: int, width: int, with_maps: bool) -> tuple:
        levels = self.thresholds.to(dtype=damage.dtype)
        tails = self.tail_fractions.to(dtype=damage.dtype)
        responses = (damage[:, :, None, :] - levels[None, None, :, None]).relu()
        responses = responses / (1 - levels)[None, None, :, None]
        order = responses.argsort(dim=-1, descending=True, stable=True)
        sorted_values = responses.gather(-1, order)
        sorted_weights = site_weights[:, None, None, :].expand_as(responses).gather(-1, order)
        preceding_mass = (sorted_weights.cumsum(-1) - sorted_weights).clamp_min(0)
        remaining = (tails[None, None, None, :, None] - preceding_mass[..., None, :]).clamp_min(0)
        taken = torch.minimum(sorted_weights[..., None, :], remaining)
        tail_terms = taken * sorted_values[..., None, :] / tails[None, None, None, :, None]
        tail = tail_terms.sum(dim=-1)
        area_map = responses * site_weights[:, None, None, :]
        area = area_map.sum(dim=-1)
        lattice = torch.arange(height * width, device=damage.device).reshape(height, width)
        source = torch.cat((lattice[:, :-1].flatten(), lattice[:-1, :].flatten()))
        target = torch.cat((lattice[:, 1:].flatten(), lattice[1:, :].flatten()))
        if source.numel():
            edge_mass = torch.minimum(edge_support.index_select(-1, source), edge_support.index_select(-1, target))
            edge_weights, _ = self._normalize_nonnegative(edge_mass)
            edge_minimum = torch.minimum(responses.index_select(-1, source), responses.index_select(-1, target))
            edge_terms = edge_minimum * edge_weights[:, None, None, :]
            coherence = edge_terms.sum(dim=-1)
        else:
            edge_terms = None
            coherence = responses.sum(dim=-1) * 0
        if not with_maps:
            return (tail, area, coherence, None)
        tail_order = order[..., None, :].expand_as(tail_terms)
        tail_map = torch.zeros_like(tail_terms).scatter(-1, tail_order, tail_terms)
        coherence_map = torch.zeros_like(responses)
        if source.numel():
            source_index = source.view(1, 1, 1, -1).expand_as(edge_terms)
            target_index = target.view(1, 1, 1, -1).expand_as(edge_terms)
            coherence_map = coherence_map.scatter_add(-1, source_index, edge_terms * 0.5)
            coherence_map = coherence_map.scatter_add(-1, target_index, edge_terms * 0.5)
        return (tail, area, coherence, (tail_map, area_map, coherence_map))

    def _allocate(self, tail: Tensor, area: Tensor, maps: tuple, weights: Tensor, height: int, width: int) -> Tensor:
        tail_map, area_map, coherence_map = maps
        types, levels, fractions = (self.num_damage_types, self.num_thresholds, self.num_tails)
        tail_width, base_width = (types * levels * fractions, types * levels)
        pointer = 0
        tail_weights = weights[:, pointer:pointer + tail_width].reshape(self.num_boundaries, types, levels, fractions)
        pointer += tail_width
        contribution = torch.einsum('rklqn,tklq->rtkn', tail_map, tail_weights)
        for allocation in (area_map, coherence_map):
            block_weights = weights[:, pointer:pointer + base_width].reshape(self.num_boundaries, types, levels)
            pointer += base_width
            contribution = contribution + torch.einsum('rkln,tkl->rtkn', allocation, block_weights)
        if self.use_interactions:
            within_weights = weights[:, pointer:pointer + types * fractions].reshape(self.num_boundaries, types, fractions)
            pointer += types * fractions
            within_map = 0.5 * (area[..., None, None] * tail_map + tail[..., None] * area_map[..., None, :])
            within_map = within_map.mean(dim=2)
            contribution = contribution + torch.einsum('rkqn,tkq->rtkn', within_map, within_weights)
            mean_area = area.mean(dim=-1)
            mean_area_map = area_map.mean(dim=2)
            additions = [torch.zeros_like(contribution[:, :, 0, :]) for _ in range(types)]
            for pair_index, (first, second) in enumerate(self.type_pairs):
                half_weight = 0.5 * weights[None, :, pointer + pair_index, None]
                additions[first] = additions[first] + half_weight * mean_area[:, second, None, None] * mean_area_map[:, first, None, :]
                additions[second] = additions[second] + half_weight * mean_area[:, first, None, None] * mean_area_map[:, second, None, :]
            contribution = contribution + torch.stack(additions, dim=2)
        return contribution.reshape(tail.shape[0], self.num_boundaries, types, height, width)

    def forward(self, evidence: Tensor, support: Tensor | None=None, valid: Tensor | None=None, *, return_contributions: bool=True) -> dict[str, Tensor | None]:
        if not isinstance(return_contributions, bool):
            raise TypeError('return_contributions must be bool')
        damage, observed, site_weights, edge_support, valid_roi, height, width = self._prepare(evidence, support, valid)
        with torch.autocast(device_type=damage.device.type, enabled=False):
            tail, area, coherence, maps = self._statistics(damage, site_weights, edge_support, height, width, return_contributions)
            within = (tail * area[..., None]).mean(dim=2)
            mean_area = area.mean(dim=-1)
            if self.type_pairs:
                cross = torch.stack([mean_area[:, a] * mean_area[:, b] for a, b in self.type_pairs], dim=-1)
            else:
                cross = mean_area[:, :0]
            parts = [tail.flatten(1), area.flatten(1), coherence.flatten(1)]
            if self.use_interactions:
                parts.extend((within.flatten(1), cross))
            features = torch.cat(parts, dim=-1)
            weights = self.positive_weights.to(damage.dtype)
            increment = F.linear(features, weights)
            logits = increment + self.bias.to(damage.dtype)
            log_conditional = F.logsigmoid(logits)
            log_not_conditional = F.logsigmoid(-logits)
            log_q = log_conditional.cumsum(dim=-1)
            log_p = torch.cat((log_not_conditional[:, :1], log_q[:, :-1] + log_not_conditional[:, 1:], log_q[:, -1:]), dim=-1)
            contributions = self._allocate(tail, area, maps, weights, height, width) if return_contributions else None
        return {'tail': tail, 'area': area, 'coherence': coherence, 'within_type': within, 'cross_type': cross, 'features': features, 'logits': logits, 'logit_increment': increment, 'baseline_logits': self.bias.to(damage.dtype).expand(damage.shape[0], -1), 'u': log_conditional.exp(), 'log_conditional': log_conditional, 'log_not_conditional': log_not_conditional, 'q': log_q.exp(), 'log_q': log_q, 'p': log_p.exp(), 'logp': log_p, 'valid': valid_roi, 'valid_roi': valid_roi, 'normalized_support': site_weights.reshape(damage.shape[0], height, width), 'support_mass': observed.sum(dim=-1), 'threshold_contributions': contributions}
__all__ = ['BoundaryEvidenceOrdinal']
