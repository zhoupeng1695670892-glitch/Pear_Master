import math
import pytest
import torch
from torch.nn import functional as F
from pear_grading.boundary_ordinal import BoundaryEvidenceOrdinal
from pear_grading.calibrated_evidence import InterventionCalibratedRoleEvidence as ICRE
from pear_grading.local_support import LocalSupportPatchRepresentation as LSPR, replace_local_patches

def rgb_inputs(dtype=torch.float32):
    generator = torch.Generator().manual_seed(71)
    images = torch.rand(2, 3, 16, 24, generator=generator, dtype=dtype)
    boxes = torch.tensor([[1.7, 2.4, 20.2, 13.8], [0.0, 0.0, 16.0, 16.0]], dtype=dtype)
    return (images, boxes, torch.tensor([0, 1]))

def make_icre(**kwargs):
    torch.manual_seed(89)
    texts = torch.randn(4, 2, 7, requires_grad=True)
    roles = torch.tensor([0, 1, 1, 2])
    valid = torch.tensor([[True, True], [True, False], [True, True], [True, False]])
    return (ICRE(5, texts, roles, valid, embed_dim=8, **kwargs), texts)

def assert_some_finite_nonzero_grad(module):
    gradients = [parameter.grad for parameter in module.parameters() if parameter.grad is not None]
    assert gradients
    assert all((torch.isfinite(gradient).all() for gradient in gradients))
    assert any((gradient.abs().sum() > 0 for gradient in gradients))

def test_rgb_token_gradient_and_pixel_changes_stay_inside_declared_footprint():
    torch.manual_seed(3)
    model = LSPR(dim=8, grid_size=(2, 3), patch_size=2).double()
    images, boxes, ids = rgb_inputs(torch.float64)
    images.requires_grad_()
    boxes.requires_grad_()
    out = model(images, boxes, ids)
    row, col = (1, 1)
    token = row * 3 + col
    x0, y0, x1, y1 = out['pixel_bounds'][0, row, col].tolist()
    bx0, by0, bx1, by1 = boxes[0].detach().tolist()
    first_x = bx0 + (bx1 - bx0) * ((col * 2 + 0.5) / 6)
    last_x = bx0 + (bx1 - bx0) * ((col * 2 + 1.5) / 6)
    first_y = by0 + (by1 - by0) * ((row * 2 + 0.5) / 4)
    last_y = by0 + (by1 - by0) * ((row * 2 + 1.5) / 4)
    assert [x0, y0, x1, y1] == [max(0, math.floor(first_x - 0.5)), max(0, math.floor(first_y - 0.5)), min(24, math.floor(last_x - 0.5) + 2), min(16, math.floor(last_y - 0.5) + 2)]
    inside = torch.zeros_like(images, dtype=torch.bool)
    inside[0, :, y0:y1, x0:x1] = True
    gradient = torch.autograd.grad(out['tokens'][0, token, 0], images)[0]
    assert (gradient[~inside] == 0).all()
    assert gradient[inside].abs().sum() > 0
    altered = torch.where(inside, images.detach(), 1 - images.detach())
    other = model(altered, boxes, ids)
    torch.testing.assert_close(other['tokens'][0, token], out['tokens'][0, token], atol=0, rtol=0)
    assert boxes.grad is None

def test_patch_replacement_changes_only_selected_tokens_and_detaches_replacements():
    torch.manual_seed(12)
    model = LSPR(dim=8, grid_size=(2, 3), patch_size=2)
    patches = torch.rand(2, 6, 3, 2, 2, requires_grad=True)
    replacement = torch.zeros_like(patches, requires_grad=True)
    selected = torch.tensor([[True, False, False, False, True, False], [False, False, True, False, False, False]])
    original_tokens = model.encode_patches(patches)
    changed_patches = replace_local_patches(patches, replacement, selected)
    changed_tokens = model.encode_patches(changed_patches)
    torch.testing.assert_close(changed_tokens[~selected], original_tokens[~selected], atol=0, rtol=0)
    assert (changed_tokens[selected] - original_tokens[selected]).abs().sum() > 0
    changed_tokens[..., 0].sum().backward()
    assert replacement.grad is None
    assert (patches.grad[selected] == 0).all()
    assert patches.grad[~selected].abs().sum() > 0

def test_sampling_footprints_may_overlap_without_cross_token_encoding():
    model = LSPR(dim=4, grid_size=(2, 2), patch_size=2)
    images = torch.rand(1, 3, 4, 4)
    out = model(images, torch.tensor([[1.1, 1.1, 2.9, 2.9]]), torch.tensor([0]))
    bounds = out['pixel_bounds'][0]
    assert min(bounds[0, 0, 2], bounds[0, 1, 2]) > max(bounds[0, 0, 0], bounds[0, 1, 0])

def test_local_support_is_fixed_detached_and_preserves_partial_observations():
    model = LSPR(dim=8, grid_size=(2, 3), patch_size=2)
    images, boxes, ids = rgb_inputs()
    images.requires_grad_()
    support = torch.tensor([[[1.0, 0.5, 0.0], [0.2, 0.0, 1.0]], [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]], requires_grad=True)
    out = model(images, boxes, ids, support)
    torch.testing.assert_close(out['support'], support.detach())
    assert out['valid'].tolist() == [True, False]
    assert out['token_valid'].tolist() == [[True, True, False, True, False, True], [False] * 6]
    assert (out['tokens'][~out['token_valid']] == 0).all()
    out['tokens'][..., 0].sum().backward()
    assert support.grad is None
    assert torch.isfinite(images.grad).all()
    assert images.grad[0].abs().sum() > 0 and (images.grad[1] == 0).all()

def test_half_image_does_not_underflow_small_float_support():
    model = LSPR(dim=4, grid_size=2, patch_size=1).half()
    images = torch.rand(1, 3, 8, 8).half()
    support = torch.full((1, 2, 2), 1e-08)
    out = model(images, torch.tensor([[0.0, 0.0, 8.0, 8.0]]), torch.tensor([0]), support)
    assert out['support'].dtype == torch.float32
    torch.testing.assert_close(out['support'], support)
    assert out['valid'].item() and out['token_valid'].all()

def test_local_empty_rois_invalid_boxes_and_padded_nan_patches_are_safe():
    model = LSPR(dim=6, grid_size=(2, 3), patch_size=2)
    images, _, _ = rgb_inputs()
    images.requires_grad_()
    empty = model(images, torch.empty(0, 4), torch.empty(0, dtype=torch.long))
    assert empty['tokens'].shape == (0, 6, 6)
    assert empty['patches'].shape == (0, 6, 3, 2, 2)
    assert empty['pixel_bounds'].shape == (0, 2, 3, 4)
    empty['tokens'].sum().backward()
    assert images.grad is not None and torch.isfinite(images.grad).all()
    boxes = torch.tensor([[30.0, 0.0, 40.0, 5.0], [2.0, 2.0, 2.0, 4.0], [float('nan'), 0.0, 4.0, 4.0]])
    support = torch.full((3, 2, 3), torch.nan)
    invalid = model(images, boxes, torch.tensor([0, 1, 0]), support)
    assert not invalid['valid'].any()
    for key in ('tokens', 'support', 'pixel_bounds'):
        assert (invalid[key] == 0).all()
    patches = torch.full((2, 6, 3, 2, 2), torch.nan, requires_grad=True)
    encoded = model.encode_patches(patches, torch.zeros(2, 6, dtype=torch.bool))
    assert (encoded == 0).all()
    encoded.sum().backward()
    assert torch.isfinite(patches.grad).all() and (patches.grad == 0).all()

def test_fixed_svd_projection_preserves_valid_prompt_gram_matrix():
    model, raw = make_icre()
    prompts = model.texts[model.prompt_valid]
    projected = model.base.text_projection(prompts)
    original_unit = F.normalize(prompts, dim=-1, eps=1e-06)
    projected_unit = F.normalize(projected, dim=-1, eps=1e-06)
    torch.testing.assert_close(projected_unit @ projected_unit.T, original_unit @ original_unit.T, atol=1e-06, rtol=1e-06)
    assert not model.base.text_projection.weight.requires_grad
    assert not model.texts.requires_grad
    assert model.anchor_rank <= model.base.embed_dim
    assert raw.grad is None

def test_text_span_rank_and_role_validation():
    texts = torch.eye(4).reshape(4, 1, 4)
    with pytest.raises(ValueError, match='span'):
        ICRE(5, texts, torch.tensor([0, 1, 1, 2]), embed_dim=2)
    for roles in (torch.tensor([0.0, 1.0, 1.0, 2.0]), torch.tensor([0, 1, 2]), torch.tensor([0, 1, 1, 4]), torch.tensor([False, True, True, False])):
        with pytest.raises(ValueError, match='roles'):
            ICRE(5, texts, roles, embed_dim=4)
    with pytest.raises(ValueError, match='damage'):
        ICRE(5, texts, torch.tensor([0, 0, 2, 2]), embed_dim=4)

def test_invalid_text_padding_is_scrubbed_before_fixed_span_construction():
    torch.manual_seed(2)
    texts = torch.randn(3, 2, 5)
    valid = torch.tensor([[True, False], [True, True], [True, False]])
    texts[~valid] = torch.nan
    model = ICRE(4, texts, torch.tensor([0, 1, 2]), valid, embed_dim=5)
    assert torch.isfinite(model.texts).all()
    assert (model.texts[~valid] == 0).all()
    out = model(torch.randn(2, 6, 4))
    assert torch.isfinite(out['damage_evidence']).all()

def test_grade_path_does_not_update_susceptibility_but_trains_visual_evidence():
    model, raw = make_icre()
    ordinal = BoundaryEvidenceOrdinal(2)
    tokens = torch.randn(2, 6, 5, requires_grad=True)
    out = model(tokens)
    evidence = out['damage_evidence'].transpose(1, 2).reshape(2, 2, 2, 3)
    grades = ordinal(evidence, return_contributions=False)
    loss = -grades['logp'][torch.arange(2), torch.tensor([0, 2])].mean()
    loss.backward()
    assert all((parameter.grad is None for parameter in model.susceptibility.parameters()))
    assert not out['attenuation_factor'].requires_grad
    assert_some_finite_nonzero_grad(model.base.visual_projection)
    assert tokens.grad is not None and torch.isfinite(tokens.grad).all() and (tokens.grad.abs().sum() > 0)
    assert raw.grad is None and model.base.text_projection.weight.grad is None
    expected_summary, expected_mass = model.base._summarize(out['evidence'], out['projected_visual'], out['token_mask'])
    torch.testing.assert_close(out['summary'], expected_summary)
    torch.testing.assert_close(out['summary_mass'], expected_mass)

def test_paired_calibration_uses_detached_targets_and_only_updates_susceptibility():
    model, _ = make_icre()
    factual_tokens = torch.randn(2, 6, 5, requires_grad=True)
    changed_tokens = torch.randn(2, 6, 5, requires_grad=True)
    factual, changed = (model(factual_tokens), model(changed_tokens))
    losses = model.paired_loss(factual, [changed])
    expected = (changed['uncalibrated_damage'] - factual['uncalibrated_damage']).abs().detach()
    torch.testing.assert_close(losses['measured_change'], expected)
    assert not losses['measured_change'].requires_grad
    losses['calibration'].backward()
    assert_some_finite_nonzero_grad(model.susceptibility)
    assert all((parameter.grad is None for parameter in model.base.parameters()))
    assert factual_tokens.grad is None and changed_tokens.grad is None
    model.zero_grad(set_to_none=True)
    losses['consistency'].backward()
    assert all((parameter.grad is None for parameter in model.susceptibility.parameters()))
    assert_some_finite_nonzero_grad(model.base.visual_projection)
    assert torch.isfinite(factual_tokens.grad).all() and torch.isfinite(changed_tokens.grad).all()

def test_paired_maximum_over_views_and_support_alignment():
    model, _ = make_icre()
    tokens = torch.randn(2, 6, 5)
    factual, first, second = (model(tokens), model(tokens + 0.1), model(-tokens))
    losses = model.paired_loss(factual, [first, second])
    target = torch.stack([(view['uncalibrated_damage'] - factual['uncalibrated_damage']).abs() for view in (first, second)]).amax(0).detach()
    torch.testing.assert_close(losses['measured_change'], target)
    wrong = dict(first)
    wrong['token_mask'] = first['token_mask'].clone()
    wrong['token_mask'][0, 0] = False
    with pytest.raises(ValueError, match='aligned'):
        model.paired_loss(factual, [wrong])
    with pytest.raises(ValueError, match='paired view'):
        model.paired_loss(factual, [])

def test_unknown_anchors_are_not_negative_examples_and_targets_are_detached():
    evidence = torch.tensor([0.25, 0.75, float('nan'), 0.99], requires_grad=True)
    targets = torch.tensor([1.0, 0.0, float('nan'), float('nan')], requires_grad=True)
    known = torch.tensor([True, True, False, False])
    loss = ICRE.partial_anchor_loss(evidence, targets, known)
    torch.testing.assert_close(loss, torch.tensor(-math.log(0.25)))
    loss.backward()
    assert torch.isfinite(evidence.grad).all()
    assert evidence.grad[0] < 0 and evidence.grad[1] > 0
    assert (evidence.grad[2:] == 0).all()
    assert targets.grad is None

def test_no_known_anchors_returns_differentiable_finite_zero():
    evidence = torch.full((2, 3), torch.nan, requires_grad=True)
    loss = ICRE.partial_anchor_loss(evidence, torch.full_like(evidence, torch.nan), torch.zeros_like(evidence, dtype=torch.bool))
    assert loss.item() == 0 and loss.requires_grad
    loss.backward()
    assert torch.isfinite(evidence.grad).all() and (evidence.grad == 0).all()

def test_partial_labeled_interventions_scrub_unknown_nans_before_arithmetic():
    factual = torch.tensor([0.2, 0.3, float('nan'), 0.1], requires_grad=True)
    changed = torch.tensor([0.4, 0.7, float('nan'), float('nan')], requires_grad=True)
    targets = torch.tensor([0.8, float('nan'), float('nan'), float('nan')], requires_grad=True)
    known = torch.tensor([True, False, False, False])
    invariant = torch.tensor([False, True, False, False])
    loss = ICRE.labeled_intervention_loss(factual, changed, targets, known, invariant)
    expected = F.binary_cross_entropy(torch.tensor(0.4), torch.tensor(0.8)) + torch.tensor(0.4 ** 2)
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert factual.grad is None and targets.grad is None
    assert torch.isfinite(changed.grad).all()
    assert changed.grad[0] != 0 and changed.grad[1] != 0
    assert (changed.grad[2:] == 0).all()
    with pytest.raises(ValueError, match='disjoint'):
        ICRE.labeled_intervention_loss(factual, changed, targets, known, known)
    with pytest.raises(ValueError, match='known'):
        ICRE.labeled_intervention_loss(factual, changed, targets, torch.ones(4), invariant)

def test_empty_invalid_icre_and_paired_losses_are_finite():
    model, _ = make_icre()
    empty = model(torch.empty(0, 6, 5))
    assert empty['damage_evidence'].shape == (0, 6, 2)
    losses = model.paired_loss(empty, [empty])
    assert losses['calibration'].item() == 0 and losses['consistency'].item() == 0
    losses['calibration'].backward()
    assert all((parameter.grad is not None and torch.isfinite(parameter.grad).all() for parameter in model.susceptibility.parameters()))
    tokens = torch.full((2, 6, 5), torch.nan, requires_grad=True)
    invalid = model(tokens, torch.zeros(2, 6, dtype=torch.bool))
    assert (invalid['damage_evidence'] == 0).all()
    assert (invalid['predicted_change'] == 0).all()
    loss = model.paired_loss(invalid, [invalid])['consistency']
    loss.backward()
    assert torch.isfinite(tokens.grad).all() and (tokens.grad == 0).all()

def test_paired_unknown_rows_with_nan_are_masked_before_square():
    base = torch.tensor([[[0.2], [float('nan')]]], requires_grad=True)
    view = torch.tensor([[[0.4], [float('nan')]]], requires_grad=True)
    predictor = torch.tensor([[[0.3], [float('nan')]]], requires_grad=True)
    mask = torch.tensor([[True, False]])
    factual = {'uncalibrated_damage': base, 'predicted_change': predictor, 'token_mask': mask}
    changed = {'uncalibrated_damage': view, 'token_mask': mask}
    losses = ICRE.paired_loss(factual, [changed])
    torch.testing.assert_close(losses['calibration'], torch.tensor(0.01))
    torch.testing.assert_close(losses['consistency'], torch.tensor(0.04))
    (losses['calibration'] + losses['consistency']).backward()
    for tensor in (base, view, predictor):
        assert torch.isfinite(tensor.grad).all()
        assert tensor.grad[0, 1, 0] == 0

def test_local_and_calibrated_paths_support_float64_and_cpu_autocast():
    local = LSPR(dim=5, grid_size=(2, 3), patch_size=2)
    model, _ = make_icre()
    images, boxes, ids = rgb_inputs()
    with torch.autocast('cpu', dtype=torch.bfloat16):
        patches = local(images, boxes, ids)
        out = model(patches['tokens'], patches['token_valid'])
    assert torch.isfinite(out['damage_evidence']).all()
    model.double()
    doubles = model(torch.randn(2, 6, 5, dtype=torch.float64))
    assert doubles['damage_evidence'].dtype == torch.float64
    assert torch.isfinite(doubles['predicted_change']).all()

@pytest.mark.parametrize('target,evidence', [(float('nan'), 0.5), (1.2, 0.5), (0.5, float('nan')), (0.5, -0.1), (0.5, 1.1)])
def test_invalid_known_anchor_probabilities_are_rejected(target, evidence):
    with pytest.raises(ValueError, match='known'):
        ICRE.partial_anchor_loss(torch.tensor([evidence]), torch.tensor([target]), torch.tensor([True]))

@pytest.mark.parametrize('value', [float('nan'), -0.01, 1.01])
def test_invalid_active_support_is_rejected(value):
    local = LSPR(dim=4, grid_size=2, patch_size=1)
    images = torch.rand(1, 3, 8, 8)
    support = torch.ones(1, 2, 2)
    support[0, 0, 0] = value
    with pytest.raises(ValueError, match='support'):
        local(images, torch.tensor([[0.0, 0.0, 8.0, 8.0]]), torch.tensor([0]), support)
