import copy
import pytest
import torch
from pear_grading.boundary_ordinal import BoundaryEvidenceOrdinal

def test_fractional_tail_uses_exact_support_mass_instead_of_ceil_counts():
    head = BoundaryEvidenceOrdinal(1, thresholds=(0.0,), tail_fractions=(0.05, 0.2, 0.5), use_interactions=False).double()
    evidence = torch.tensor([[[[1.0, 0.5, 0.2, 0.0]]]], dtype=torch.float64)
    support = torch.tensor([[[0.1, 0.3, 0.4, 0.2]]], dtype=torch.float64)
    out = head(evidence, support)
    expected = torch.tensor([[[[1.0, 0.75, 0.54]]]], dtype=torch.float64)
    torch.testing.assert_close(out['tail'], expected, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(out['area'], torch.tensor([[[0.33]]], dtype=torch.float64))
    torch.testing.assert_close(out['coherence'], torch.tensor([[[0.11 / 0.6]]], dtype=torch.float64))

@pytest.mark.parametrize('interactions', [False, True])
@pytest.mark.parametrize('grades', [2, 3, 5])
def test_per_boundary_contributions_are_complete_and_nonnegative(interactions, grades):
    torch.manual_seed(93)
    head = BoundaryEvidenceOrdinal(3, num_grades=grades, use_interactions=interactions).double()
    with torch.no_grad():
        head.raw_weights.normal_()
        head.bias.normal_()
    evidence = torch.rand(4, 3, 3, 5, dtype=torch.float64)
    support = torch.rand(4, 3, 5, dtype=torch.float64)
    support[:, 0, ::2] = 0
    support[-1] = 0
    out = head(evidence, support)
    zero = head(torch.zeros_like(evidence), support)
    maps = out['threshold_contributions']
    assert maps.shape == (4, grades - 1, 3, 3, 5)
    assert (maps >= 0).all()
    torch.testing.assert_close(maps.sum((2, 3, 4)), out['logit_increment'], atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(maps.sum((2, 3, 4)), out['logits'] - zero['logits'], atol=1e-12, rtol=1e-12)
    assert (maps.masked_select((support == 0)[:, None, None].expand_as(maps)) == 0).all()
    assert out['valid'].tolist() == [True, True, True, False]
    assert (zero['threshold_contributions'] == 0).all()
    torch.testing.assert_close(out['p'].sum(-1), torch.ones(4, dtype=torch.float64))
    torch.testing.assert_close(out['q'], out['u'].cumprod(-1))
    assert (out['q'][:, :-1] >= out['q'][:, 1:]).all()
    assert (out['p'] >= 0).all()

def test_threshold_axes_are_not_collapsed():
    head = BoundaryEvidenceOrdinal(1, thresholds=(0.0,), tail_fractions=(0.2,), use_interactions=False).double()
    with torch.no_grad():
        head.raw_weights.fill_(-1000.0)
        head.raw_weights[0, 0] = 1.0
        head.raw_weights[1, 1] = 1.0
    out = head(torch.tensor([[[[0.1, 0.4, 0.8, 1.0]]]], dtype=torch.float64))
    first, second = out['threshold_contributions'][0]
    assert (first[0, 0, :3] == 0).all()
    assert (second > 0).all()
    assert not torch.allclose(first, second)
    torch.testing.assert_close(out['threshold_contributions'].sum((2, 3, 4)), out['logit_increment'])

def test_support_is_detached_and_denominator_is_fixed_after_evidence_deletion():
    head = BoundaryEvidenceOrdinal(1, thresholds=(0.0,), tail_fractions=(0.5, 1.0)).double()
    support = torch.tensor([[[1.0, 1.0, 0.0, 0.0]]], dtype=torch.float64, requires_grad=True)
    evidence = torch.tensor([[[[1.0, 1.0, 0.8, 0.8]]]], dtype=torch.float64, requires_grad=True)
    full = head(evidence, support)
    removed = evidence * torch.tensor([[[[1.0, 0.0, 1.0, 1.0]]]], dtype=torch.float64)
    deleted = head(removed, support)
    torch.testing.assert_close(full['area'], torch.ones(1, 1, 1, dtype=torch.float64))
    torch.testing.assert_close(deleted['area'], torch.full((1, 1, 1), 0.5, dtype=torch.float64))
    torch.testing.assert_close(deleted['normalized_support'], full['normalized_support'])
    assert deleted['valid'].item()
    deleted['logits'].sum().backward()
    assert support.grad is None
    assert torch.isfinite(evidence.grad).all()
    assert (evidence.grad[0, 0, 0, 1:] == 0).all()

def test_observed_weak_evidence_has_positive_gradients_and_zero_support_is_ignored():
    head = BoundaryEvidenceOrdinal(2).double()
    evidence = torch.full((2, 2, 3, 4), 0.1, dtype=torch.float64, requires_grad=True)
    support = torch.ones(2, 3, 4, dtype=torch.float64)
    support[:, 1, 2] = 0
    out = head(evidence, support)
    derivative = torch.autograd.grad(out['logits'].sum(), evidence, retain_graph=True)[0]
    observed = (support > 0)[:, None].expand_as(evidence)
    assert (derivative[observed] > 0).all()
    assert (derivative[~observed] == 0).all()
    assert (out['logit_increment'] > 0).all()
    (-out['logp'][torch.arange(2), torch.tensor([0, 2])].mean()).backward()
    assert torch.isfinite(evidence.grad).all()
    for parameter in head.parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()

def test_same_multiset_can_have_different_spatial_coherence():
    head = BoundaryEvidenceOrdinal(1, thresholds=(0.0,), use_interactions=False)
    clustered = torch.tensor([[1.0, 1.0, 1.0], [0.0, 0.0, 0.0]])
    separated = torch.tensor([[1.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
    out = head(torch.stack((clustered, separated))[:, None])
    torch.testing.assert_close(out['tail'][0], out['tail'][1])
    torch.testing.assert_close(out['area'][0], out['area'][1])
    torch.testing.assert_close(out['coherence'][0], torch.tensor([[2 / 7]]))
    assert out['coherence'][1].item() == 0

def test_fixed_support_coordinate_monotonicity():
    torch.manual_seed(37)
    head = BoundaryEvidenceOrdinal(3, num_grades=4).double()
    support = torch.rand(5, 3, 6, dtype=torch.float64)
    support[:, 0] = 0
    low = torch.rand(5, 3, 3, 6, dtype=torch.float64)
    high = low + (1 - low) * torch.rand_like(low)
    a, b = (head(low, support), head(high, support))
    for key in ('tail', 'area', 'coherence', 'features', 'logits', 'q'):
        assert (b[key] >= a[key] - 1e-12).all(), key

def test_partial_support_scale_invariance_and_small_tail_mass():
    torch.manual_seed(9)
    head = BoundaryEvidenceOrdinal(2).double()
    evidence = torch.rand(2, 2, 4, 3, dtype=torch.float64)
    support = torch.rand(2, 4, 3, dtype=torch.float64)
    support[:, ::2, ::2] = 0
    base = head(evidence, support)
    for factor in (0.03, 1e-150):
        scaled = head(evidence, support * factor)
        for key in ('tail', 'area', 'coherence', 'features', 'logits', 'threshold_contributions'):
            torch.testing.assert_close(scaled[key], base[key], atol=1e-12, rtol=1e-12)
    tiny = BoundaryEvidenceOrdinal(1, thresholds=(0.0,), tail_fractions=(0.01,), use_interactions=False)
    out = tiny(torch.ones(1, 1, 1, 2), torch.full((1, 1, 2), 1e-40))
    torch.testing.assert_close(out['tail'], torch.ones(1, 1, 1, 1))
    assert out['valid'].item()

def test_empty_batch_invalid_rows_and_nan_unsupported_pixels():
    head = BoundaryEvidenceOrdinal(2).double()
    empty = head(torch.empty(0, 2, 3, 4, dtype=torch.float64))
    assert empty['logits'].shape == (0, 2)
    assert empty['p'].shape == (0, 3)
    assert empty['threshold_contributions'].shape == (0, 2, 2, 3, 4)
    empty['logits'].sum().backward()
    assert torch.isfinite(head.raw_weights.grad).all()
    evidence = torch.full((3, 2, 3, 4), 0.5, dtype=torch.float64)
    support = torch.ones(3, 1, 3, 4, dtype=torch.float64)
    evidence[0] = torch.nan
    support[0] = torch.nan
    support[1] = 0
    evidence[1] = torch.nan
    support[2, :, 1, 1] = 0
    evidence[2, :, 1, 1] = torch.nan
    evidence.requires_grad_()
    out = head(evidence, support, torch.tensor([False, True, True]))
    assert out['valid'].tolist() == [False, False, True]
    torch.testing.assert_close(out['logits'][:2], head.bias.expand(2, -1))
    assert (out['threshold_contributions'][:2] == 0).all()
    out['logp'].sum().backward()
    assert torch.isfinite(evidence.grad).all()
    assert (evidence.grad[:2] == 0).all()
    assert (evidence.grad[2, :, 1, 1] == 0).all()

def test_single_cell_and_disconnected_support_have_zero_coherence():
    head = BoundaryEvidenceOrdinal(1).double()
    one = head(torch.tensor([[[[0.7]]]], dtype=torch.float64))
    assert (one['coherence'] == 0).all()
    torch.testing.assert_close(one['threshold_contributions'].sum((2, 3, 4)), one['logit_increment'])
    separated = head(torch.ones(1, 1, 2, 2, dtype=torch.float64), torch.tensor([[[1.0, 0.0], [0.0, 1.0]]], dtype=torch.float64))
    assert (separated['coherence'] == 0).all()
    assert separated['valid'].item()

def test_weighted_edge_allocates_half_to_each_endpoint():
    head = BoundaryEvidenceOrdinal(1, num_grades=2, thresholds=(0.0,), tail_fractions=(0.2,), use_interactions=False).double()
    with torch.no_grad():
        head.raw_weights[:, :2] = -1000
    out = head(torch.tensor([[[[0.3, 0.9]]]], dtype=torch.float64), torch.tensor([[[1.0, 0.5]]], dtype=torch.float64))
    torch.testing.assert_close(out['threshold_contributions'], torch.full((1, 1, 1, 1, 2), 0.05, dtype=torch.float64), atol=1e-07, rtol=1e-07)

def test_no_allocation_prediction_equivalence_and_roi_independence():
    torch.manual_seed(3)
    head = BoundaryEvidenceOrdinal(2)
    evidence = torch.rand(3, 2, 3, 5)
    support = torch.rand(3, 3, 5)
    full = head(evidence, support)
    no_maps = head(evidence, support, return_contributions=False)
    single = head(evidence[1:2], support[1:2])
    for key in ('features', 'logits', 'log_conditional', 'log_not_conditional', 'logp', 'q', 'u'):
        torch.testing.assert_close(no_maps[key], full[key])
        torch.testing.assert_close(single[key], full[key][1:2])
    assert no_maps['threshold_contributions'] is None
    torch.testing.assert_close(single['threshold_contributions'], full['threshold_contributions'][1:2])

def test_stable_conditional_logs_autocast_and_generic_grade_count():
    head = BoundaryEvidenceOrdinal(2, num_grades=4)
    with torch.no_grad():
        head.bias.copy_(torch.tensor([1000.0, -1000.0, 1000.0]))
    with torch.autocast('cpu', dtype=torch.bfloat16):
        out = head(torch.rand(2, 2, 3, 4))
    for key in ('log_conditional', 'log_not_conditional', 'logp'):
        assert out[key].dtype == torch.float32
        assert torch.isfinite(out[key]).all()
    torch.testing.assert_close(out['p'].sum(-1), torch.ones(2))
    torch.testing.assert_close(out['u'], out['logits'].sigmoid())

def test_default_feature_count_and_state_dict_roundtrip():
    head = BoundaryEvidenceOrdinal(4)
    assert head.num_features == 98
    replica = BoundaryEvidenceOrdinal(4)
    replica.load_state_dict(copy.deepcopy(head.state_dict()))
    evidence = torch.rand(2, 4, 3, 4)
    expected, actual = (head(evidence), replica(evidence))
    torch.testing.assert_close(actual['logits'], expected['logits'])
    torch.testing.assert_close(actual['threshold_contributions'], expected['threshold_contributions'])

@pytest.mark.parametrize('kwargs', [{'num_damage_types': 0}, {'num_grades': 1}, {'thresholds': ()}, {'thresholds': (0.0, 0.0)}, {'thresholds': (1.0,)}, {'tail_fractions': ()}, {'tail_fractions': (0.0,)}, {'tail_fractions': (1.1,)}, {'tail_fractions': (0.2, 0.1)}, {'tail_fractions': (float('nan'),)}, {'use_interactions': 1}])
def test_bad_constructor_arguments(kwargs):
    args = {'num_damage_types': 2}
    args.update(kwargs)
    with pytest.raises((ValueError, TypeError)):
        BoundaryEvidenceOrdinal(**args)

@pytest.mark.parametrize('kind', ['bad_shape', 'bad_support_shape', 'bad_valid', 'nan_support', 'negative_support', 'large_support', 'nan_evidence', 'negative_evidence', 'large_evidence'])
def test_bad_active_inputs_are_rejected(kind):
    head = BoundaryEvidenceOrdinal(2)
    evidence, support, valid = (torch.ones(1, 2, 2, 3) * 0.5, torch.ones(1, 2, 3), None)
    if kind == 'bad_shape':
        evidence = torch.ones(1, 3, 2, 3)
    elif kind == 'bad_support_shape':
        support = torch.ones(1, 2, 2, 3)
    elif kind == 'bad_valid':
        valid = torch.tensor([1.0])
    elif kind in ('nan_support', 'negative_support', 'large_support'):
        support[0, 0, 0] = {'nan_support': torch.nan, 'negative_support': -0.1, 'large_support': 1.1}[kind]
    else:
        evidence[0, 0, 0, 0] = {'nan_evidence': torch.nan, 'negative_evidence': -0.1, 'large_evidence': 1.1}[kind]
    with pytest.raises(ValueError):
        head(evidence, support, valid)
