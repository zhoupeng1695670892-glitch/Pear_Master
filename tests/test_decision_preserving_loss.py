import copy
import pytest
import torch
from pear_grading.boundary_ordinal import BoundaryEvidenceOrdinal
from pear_grading.decision_preserving_loss import BlockSufficiencySelector, DecisionPreservingIoULoss, FrozenDecisionReference, bernoulli_kl_logits, conditional_path_weights

def head_fixture(types=2, grades=3):
    head = BoundaryEvidenceOrdinal(types, num_grades=grades).double()
    with torch.no_grad():
        head.raw_weights.fill_(3.0)
    return head

def chain_logp(logits):
    a, b = (torch.nn.functional.logsigmoid(logits), torch.nn.functional.logsigmoid(-logits))
    q = a.cumsum(-1)
    return torch.cat((b[:, :1], q[:, :-1] + b[:, 1:], q[:, -1:]), -1)

@pytest.mark.parametrize('boundaries', [1, 2, 4])
def test_bernoulli_chain_decomposition_equals_full_categorical_kl(boundaries):
    torch.manual_seed(boundaries)
    full, retained = (torch.randn(7, boundaries, dtype=torch.double), torch.randn(7, boundaries, dtype=torch.double))
    lp, lq = (chain_logp(full), chain_logp(retained))
    exact = (lp.exp() * (lp - lq)).sum(-1)
    decomposed = (conditional_path_weights(full) * bernoulli_kl_logits(full, retained)).sum(-1)
    torch.testing.assert_close(exact, decomposed, atol=5e-16, rtol=1e-13)

def test_selector_per_boundary_is_block_deletion_minimal_and_union_feasible():
    torch.manual_seed(9)
    head = head_fixture()
    e = torch.rand(2, 2, 5, 6, dtype=torch.double)
    support = 0.1 + 0.9 * torch.rand(2, 5, 6, dtype=torch.double)
    selector = BlockSufficiencySelector(head, epsilon=0.001, block_size=2)
    bank = selector.build_reference(e, support)
    masks = selector.last_diagnostics['threshold_masks']
    assert (selector.last_diagnostics['union_kl'] <= 0.001 + 1e-13).all()
    assert selector.last_diagnostics['blocks_per_boundary'] == 9
    assert selector.last_diagnostics['head_trial_calls'] == 18
    for g in range(2):
        for t in range(2):
            for y in range(0, 5, 2):
                for x in range(0, 6, 2):
                    if not masks[g, t, y:y + 2, x:x + 2].any():
                        continue
                    trial = masks[g:g + 1, t].clone()
                    trial[:, y:y + 2, x:x + 2] = 0
                    out = head(e[g:g + 1] * trial[:, None], support[g:g + 1], return_contributions=False)
                    divergence = bernoulli_kl_logits(bank.full_logits[g, t], out['logits'][0, t])
                    assert divergence > 0.001 - 1e-13

def test_blank_evidence_and_zero_support_yield_empty_reference():
    head = head_fixture()
    e = torch.zeros(2, 2, 4, 4, dtype=torch.double)
    support = torch.ones(2, 4, 4, dtype=torch.double)
    support[1] = 0
    selector = BlockSufficiencySelector(head)
    bank = selector.build_reference(e, support)
    assert not bank.union_mask.any()
    torch.testing.assert_close(bank.valid, torch.tensor([True, False]))
    assert bank.eligibility[1] == 0

def test_reference_is_detached_copied_and_snapshots_ignore_student_mutation():
    torch.manual_seed(3)
    student = head_fixture()
    e = torch.rand(1, 2, 4, 4, dtype=torch.double, requires_grad=True)
    support = torch.ones(1, 4, 4, dtype=torch.double, requires_grad=True)
    selector, loss = (BlockSufficiencySelector(student), DecisionPreservingIoULoss(student))
    bank = selector.build_reference(e, support, eligibility=torch.ones(1, dtype=torch.double, requires_grad=True))
    saved = bank.evidence.clone()
    with torch.no_grad():
        e.zero_()
        student.bias.add_(10)
    torch.testing.assert_close(bank.evidence, saved)
    assert bank.evidence.data_ptr() != e.data_ptr()
    for name in ('evidence', 'support', 'union_mask', 'full_logits', 'reference_logits', 'eligibility'):
        assert not getattr(bank, name).requires_grad
    assert all((not p.requires_grad for p in loss.head.parameters()))
    assert all((not p.requires_grad for p in selector.head.parameters()))
    assert not torch.equal(student.bias, loss.head.bias)

def test_drift_is_nonnegative_equals_full_kl_difference_and_containment_is_zero():
    torch.manual_seed(12)
    head = head_fixture()
    e = torch.rand(1, 2, 4, 5, dtype=torch.double)
    bank = BlockSufficiencySelector(head, epsilon=0.0001, block_size=2).build_reference(e)
    target = torch.tensor([[0.0, 0.0, 2.0, 3.0]], dtype=torch.double).expand(3, -1)
    pred = torch.tensor([[0.2, 0.3, 1.7, 2.6], [-1.0, -0.5, 3.0, 4.0], [0.0, 0.0, 2.0, 3.0]], dtype=torch.double)
    loss = DecisionPreservingIoULoss(head, reduction='none')
    values, parts = loss(pred, target, bank, gt_indices=torch.zeros(3, dtype=torch.long), return_components=True)
    assert (parts['decision_drift'] >= 0).all()
    torch.testing.assert_close(parts['decision_drift'][1:], torch.zeros(2, dtype=torch.double), atol=1e-14, rtol=0)
    assert values[2] == pytest.approx(0.0, abs=1e-14)
    coverage = loss.cell_coverage(pred[:1], target[:1], 4, 5)
    cropped = head(e * bank.union_mask[:, None] * coverage[:, None], support=bank.support, return_contributions=False)
    full_lp = chain_logp(bank.full_logits)
    ref_lp = chain_logp(bank.reference_logits)
    predicted_lp = cropped['logp']
    exact = (full_lp.exp() * (ref_lp - predicted_lp)).sum(-1)
    torch.testing.assert_close(parts['decision_drift'][:1], exact, atol=1e-14, rtol=1e-12)

def test_box_gradient_only_and_gradcheck():
    torch.manual_seed(23)
    head = head_fixture()
    e = torch.rand(1, 2, 4, 5, dtype=torch.double, requires_grad=True)
    support = torch.ones(1, 4, 5, dtype=torch.double, requires_grad=True)
    bank = BlockSufficiencySelector(head, epsilon=0.0001, block_size=2).build_reference(e, support)
    pred = torch.tensor([[0.17, 0.23, 1.61, 2.72]], dtype=torch.double, requires_grad=True)
    target = torch.tensor([[0.0, 0.0, 2.0, 3.0]], dtype=torch.double, requires_grad=True)
    strength = torch.tensor(1.2, dtype=torch.double, requires_grad=True)
    loss = DecisionPreservingIoULoss(head)
    assert torch.autograd.gradcheck(lambda p: loss(p, target, bank, evidence_strength=strength), (pred,), eps=1e-06, atol=2e-05)
    loss(pred, target, bank, evidence_strength=strength).backward()
    assert torch.isfinite(pred.grad).all() and pred.grad.abs().sum() > 0
    assert target.grad is None and e.grad is None and (support.grad is None) and (strength.grad is None)
    assert all((p.grad is None for p in loss.head.parameters()))

def test_cell_coverage_is_exact_cell_intersection_and_scale_invariant():
    target = torch.tensor([[2.0, 3.0, 6.0, 9.0]], dtype=torch.double)
    pred = torch.tensor([[3.0, 4.5, 5.0, 7.5]], dtype=torch.double, requires_grad=True)
    coverage = DecisionPreservingIoULoss.cell_coverage(pred, target, 2, 2)
    torch.testing.assert_close(coverage, torch.full((1, 2, 2), 0.25, dtype=torch.double))
    torch.testing.assert_close(coverage.sum() * 6, torch.tensor(6.0, dtype=torch.double))
    scale = torch.tensor([3.0, 7.0, 3.0, 7.0], dtype=torch.double)
    transformed = DecisionPreservingIoULoss.cell_coverage(pred * scale, target * scale, 2, 2)
    torch.testing.assert_close(transformed, coverage)
    coverage.sum().backward()
    torch.testing.assert_close(pred.grad, torch.tensor([[-0.5, -1 / 3, 0.5, 1 / 3]], dtype=torch.double))

def test_middle_grade_can_rise_or_fall_after_monotone_evidence_deletion():
    full = torch.tensor([[2.0, 2.0], [2.0, 2.0]], dtype=torch.double)
    retained = torch.tensor([[1.9, -2.0], [-3.0, 1.9]], dtype=torch.double)
    p_full = chain_logp(full).exp()[:, 1]
    p_retained = chain_logp(retained).exp()[:, 1]
    assert p_retained[0] > p_full[0] and p_retained[1] < p_full[1]
    drift = (conditional_path_weights(full) * bernoulli_kl_logits(full, retained)).sum(-1)
    assert (drift > 0).all()

def test_indexed_bank_chunks_and_eligibility_agree_with_individual_calls():
    torch.manual_seed(8)
    head = head_fixture()
    bank = BlockSufficiencySelector(head, epsilon=0.001, block_size=2).build_reference(torch.rand(3, 2, 4, 5, dtype=torch.double), eligibility=torch.tensor([1.0, 0.0, 0.5], dtype=torch.double))
    ids = torch.tensor([2, 0, 2, 1, 0])
    target = torch.tensor([[0.0, 0.0, 2.0, 3.0]], dtype=torch.double).expand(5, -1)
    pred = torch.tensor([[0.2, 0.3, 1.7, 2.6]], dtype=torch.double).expand(5, -1)
    a, parts = DecisionPreservingIoULoss(head, chunk_size=1, reduction='none')(pred, target, bank, gt_indices=ids, return_components=True)
    b = DecisionPreservingIoULoss(head, chunk_size=64, reduction='none')(pred, target, bank, gt_indices=ids)
    torch.testing.assert_close(a, b)
    assert parts['additional_loss'][3] == 0
    no_evidence = DecisionPreservingIoULoss(head, reduction='none')(pred, target)
    assert a[3] == no_evidence[3]
    torch.testing.assert_close(DecisionPreservingIoULoss(head, reduction='none')(pred, target, bank, gt_indices=ids, evidence_strength=0), no_evidence)

def test_nonoverlap_empty_and_low_precision_are_finite():
    head = head_fixture().float()
    bank = BlockSufficiencySelector(head, block_size=2).build_reference(torch.rand(1, 2, 4, 4))
    pred = torch.tensor([[3.0, 0.1, 4.0, 0.9]], dtype=torch.float16, requires_grad=True)
    target = torch.tensor([[0.0, 0.0, 1.0, 1.0]], dtype=torch.float16)
    loss = DecisionPreservingIoULoss(head)
    value = loss(pred, target, bank)
    value.backward()
    assert value.dtype == torch.float32 and torch.isfinite(pred.grad).all()
    assert pred.grad.abs().sum() > 0
    empty = torch.empty(0, 4, requires_grad=True)
    empty_bank = BlockSufficiencySelector(head).build_reference(torch.empty(0, 2, 4, 4))
    result = loss(empty, empty, empty_bank)
    assert result.item() == 0
    result.backward()
    assert empty.grad is not None

def test_different_snapshot_and_invalid_indices_fail():
    head = head_fixture()
    bank = BlockSufficiencySelector(head).build_reference(torch.rand(1, 2, 4, 4, dtype=torch.double))
    changed = copy.deepcopy(head)
    with torch.no_grad():
        changed.bias.add_(0.1)
    boxes = torch.tensor([[0.0, 0.0, 1.0, 1.0]], dtype=torch.double)
    with pytest.raises(ValueError, match='snapshot'):
        DecisionPreservingIoULoss(changed)(boxes, boxes, bank)
    with pytest.raises(ValueError, match='outside'):
        DecisionPreservingIoULoss(head)(boxes, boxes, bank, gt_indices=torch.tensor([1]))

def test_snapshot_stamp_tracks_dtype_and_loaded_parameters_after_construction():
    head = head_fixture()
    evidence = torch.rand(1, 2, 4, 4, dtype=torch.double)
    selector = BlockSufficiencySelector(head)
    bank = selector.build_reference(evidence)
    loss = DecisionPreservingIoULoss(head)
    boxes = torch.tensor([[0.0, 0.0, 1.0, 1.0]], dtype=torch.double)
    loss.float()
    with pytest.raises(ValueError, match='snapshot'):
        loss(boxes, boxes, bank)
    selector.float()
    new_bank = selector.build_reference(evidence.float())
    assert new_bank.head_fingerprint != bank.head_fingerprint
    torch.testing.assert_close(loss(boxes.float(), boxes.float(), new_bank), torch.tensor(0.0))
    changed = copy.deepcopy(head).float()
    with torch.no_grad():
        changed.bias.add_(0.1)
    loss.head.load_state_dict(changed.state_dict())
    with pytest.raises(ValueError, match='snapshot'):
        loss(boxes.float(), boxes.float(), new_bank)

