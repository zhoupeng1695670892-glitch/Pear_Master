import pytest
import torch
from torch import nn
from synthetic_contracts import SyntheticDetector, SyntheticAssigner, make_batch
from synthetic_contracts import RepeatedSyntheticAssigner, dense_batch
from pear_grading.boundary_ordinal import BoundaryEvidenceOrdinal
from pear_grading.decision_preserving_loss import BlockSufficiencySelector, DecisionPreservingIoULoss
from pear_grading.pipeline_v3 import PearGradingHeadV3, DecisionEvidenceTeacher
from pear_grading.text_bank import AttributeTextBank
from pear_grading.yolo_adapter import unpack_ground_truth
from pear_grading.yolo_adapter_v3 import YOLOMasterPearV3, native_loss_with_decisions

def small_head():
    torch.manual_seed(507)
    text = AttributeTextBank(torch.randn(4, 2, 7), torch.tensor([0, 1, 1, 2]))
    return PearGradingHeadV3(text, dim=8, grid_size=4, patch_size=2)

def rgb_batch(empty=False):
    batch = make_batch(empty=empty)
    batch['img'] = batch['img'].sigmoid()
    return batch

def reference_fixture(count=3, eligibility=None):
    head = BoundaryEvidenceOrdinal(2)
    source = torch.rand(count, 2, 3, 5, requires_grad=True)
    bank = BlockSufficiencySelector(head, epsilon=0.001, block_size=2).build_reference(source, eligibility=eligibility)
    return (head, source, bank)

class DecisionSpy(nn.Module):

    def __init__(self, head, fail=False):
        super().__init__()
        self.actual, self.fail, self.record = (DecisionPreservingIoULoss(head), fail, None)

    def forward(self, pred, target, bank, *, gt_indices, evidence_strength, reduction):
        self.record = {'ids': gt_indices.detach().clone(), 'pred': pred.detach().clone(), 'target': target.detach().clone(), 'ptr': bank.evidence.data_ptr(), 'shape': bank.evidence.shape}
        if self.fail:
            raise RuntimeError('decision loss deliberate failure')
        return self.actual(pred, target, bank, gt_indices=gt_indices, evidence_strength=evidence_strength, reduction=reduction)

@pytest.mark.parametrize('empty_middle,stride', [(False, 4.0), (True, 8.0)])
def test_global_gt_offsets_native_stride_and_native_terms(empty_middle, stride):
    detector, batch = (SyntheticDetector(), dense_batch(empty_middle))
    detector.model[-1].stride.fill_(stride)
    detector.native.assigner = RepeatedSyntheticAssigner()
    head, evidence, bank = reference_fixture()
    spy = DecisionSpy(head)
    raw = detector(batch['img'])
    _, baseline = detector.native(raw, batch)
    originals = (detector.native.assigner, detector.native.bbox_loss)
    total, items = native_loss_with_decisions(detector.native, raw, batch, bank, batch['batch_idx'], spy)
    ids = torch.tensor([1, 0, 1, 0, 2, 2])
    torch.testing.assert_close(spy.record['ids'], ids)
    assert spy.record['ptr'] == bank.evidence.data_ptr() and spy.record['shape'][0] == 3
    target, _, _ = unpack_ground_truth(batch)
    torch.testing.assert_close(spy.record['target'], target[ids] / stride)
    expected = DecisionPreservingIoULoss(head, reduction='none')(spy.record['pred'], spy.record['target'], bank, gt_indices=ids)
    weights = torch.tensor([0.25, 0.35, 0.45, 0.55, 0.25, 0.35])
    torch.testing.assert_close(items[0], (expected * weights).sum() / weights.sum())
    torch.testing.assert_close(items[1:], baseline[1:])
    assert detector.native.assigner is originals[0] and detector.native.bbox_loss is originals[1]
    total.sum().backward()
    assert evidence.grad is None and all((p.grad is None for p in spy.actual.head.parameters()))
    assert detector.model[-1].box.weight.grad.abs().sum() > 0

@pytest.mark.parametrize('failure', ['assignment', 'decision_loss'])
def test_native_objects_restore_after_exception(failure):
    detector, batch = (SyntheticDetector(), dense_batch())
    originals = (detector.native.assigner, detector.native.bbox_loss)
    head, _, bank = reference_fixture()
    detector.native.fail_after_assignment = failure == 'assignment'
    with pytest.raises(RuntimeError, match='failure'):
        native_loss_with_decisions(detector.native, detector(batch['img']), batch, bank, batch['batch_idx'], DecisionSpy(head, fail=failure == 'decision_loss'))
    assert detector.native.assigner is originals[0] and detector.native.bbox_loss is originals[1]

def test_native_gradients_keep_boxes_scores_and_detach_reference_targets_strength():
    detector, batch = (SyntheticDetector(), dense_batch())
    batch['bboxes'].requires_grad_()
    head, evidence, bank = reference_fixture()
    source = detector(batch['img'])
    raw = {'boxes': source['boxes'].detach().requires_grad_(), 'scores': source['scores'].detach().requires_grad_(), 'feats': source['feats']}
    strength = torch.tensor(1.2, requires_grad=True)
    loss_fn = DecisionPreservingIoULoss(head)
    result, _ = native_loss_with_decisions(detector.native, raw, batch, bank, batch['batch_idx'], loss_fn, strength)
    result.sum().backward()
    for key in ('boxes', 'scores'):
        assert torch.isfinite(raw[key].grad).all() and raw[key].grad.abs().sum() > 0
    assert batch['bboxes'].grad is None and evidence.grad is None and (strength.grad is None)
    assert all((p.grad is None for p in loss_fn.head.parameters()))

@pytest.mark.parametrize('empty_gt', [True, False])
def test_no_foreground_skips_box_loss_but_keeps_negative_classification(empty_gt):

    class NoForeground(SyntheticAssigner):

        def forward(self, *args):
            labels, target, scores, fg, ids = super().forward(*args)
            return (labels, target, scores * 0, fg & False, ids)
    detector, batch = (SyntheticDetector(), rgb_batch(empty=empty_gt))
    detector.native.assigner = NoForeground()
    head, _, bank = reference_fixture(len(batch['cls']))
    spy = DecisionSpy(head, fail=True)
    result, items = native_loss_with_decisions(detector.native, detector(batch['img']), batch, bank, batch['batch_idx'], spy)
    assert spy.record is None and detector.native.bbox_loss.calls == 0
    assert items[0] == items[2] == 0 and items[1] > 0
    result.sum().backward()
    assert detector.model[-1].score.weight.grad.abs().sum() > 0

def test_composite_native_auxiliary_keeps_original_broadcast_gradient():

    class Composite:

        def __init__(self, native):
            self.native_criterion, self.aux = (native, torch.tensor(0.25, requires_grad=True))

        def __call__(self, raw, batch):
            result, items = self.native_criterion(raw, batch)
            return (result + self.aux, torch.cat((items, self.aux.detach()[None])))
    detector, batch = (SyntheticDetector(), dense_batch())
    head, _, bank = reference_fixture()
    wrapper = Composite(detector.native)
    raw = detector(batch['img'])
    _, baseline = detector.native(raw, batch)
    result, items = native_loss_with_decisions(wrapper, raw, batch, bank, batch['batch_idx'], DecisionPreservingIoULoss(head))
    torch.testing.assert_close(items[1:3], baseline[1:3])
    result.sum().backward()
    torch.testing.assert_close(wrapper.aux.grad, torch.tensor(3.0))

def test_teacher_eligibility_is_exact_agreement_and_confidence_gate():
    head, batch = (small_head(), rgb_batch())
    with torch.no_grad():
        head.ordinal.raw_weights.fill_(-10)
        head.ordinal.bias.fill_(-10)
    teacher = DecisionEvidenceTeacher(head, epsilon=0.001, block_size=2)
    boxes, ids, labels = unpack_ground_truth(batch)
    support = torch.ones(3, 4, 4)
    support[1] = 0
    bank, loss_fn, diagnostics = teacher(batch['img'], boxes, ids, labels, support)
    torch.testing.assert_close(bank.eligibility, torch.tensor([1.0, 0.0, 0.0]))
    torch.testing.assert_close(bank.valid, torch.tensor([True, False, True]))
    assert diagnostics['head_trial_calls'] == 8
    assert bank.head_fingerprint == loss_fn.head_fingerprint
    assert all((not p.requires_grad for p in teacher.parameters()))
    teacher.eligibility_threshold = 1.0
    blocked, _, _ = teacher(batch['img'], boxes, ids, labels, support)
    assert not blocked.eligibility.any()

def test_teacher_rejects_gt_clipping_that_would_change_the_reference_grid():
    teacher, batch = (DecisionEvidenceTeacher(small_head(), block_size=2), rgb_batch())
    boxes, ids, labels = unpack_ground_truth(batch)
    boxes[0, 0] = -0.1
    with pytest.raises(ValueError, match='already clipped'):
        teacher(batch['img'], boxes, ids, labels)

@pytest.mark.parametrize('empty,include_gt', [(False, True), (False, False), (True, True)])
def test_full_v3_wrapper_backward_empty_and_no_matched_proposal(empty, include_gt):
    model = YOLOMasterPearV3(SyntheticDetector(), small_head(), max_rois=3, block_size=2)
    model.train()
    batch = rgb_batch(empty)
    batch['bboxes'].requires_grad_()
    original_labels = batch['cls'].clone()
    result, report = model.loss(batch, include_gt_rois=include_gt, match_iou=1.0)
    assert result.ndim == 0 and torch.isfinite(result)
    torch.testing.assert_close(batch['cls'], original_labels)
    assert (model.detector.native.last_cls == 0).all()
    assert report['num_grade_rois'] == (len(batch['cls']) if include_gt else 0)
    if empty or not include_gt:
        assert report['grade_nll'] == 0
    result.backward()
    assert batch['bboxes'].grad is None
    assert all((p.grad is None for p in model.evidence_teacher.parameters()))
    assert model.detector.model[-1].score.weight.grad.abs().sum() > 0
    assert not model.evidence_teacher.training and (not model.evidence_teacher.head.training)
    if not empty:
        assert model.grading_head.race.susceptibility[-1].bias.grad.abs().sum() > 0
        if include_gt:
            assert model.grading_head.ordinal.bias.grad.abs().sum() > 0
    assert int(model.evidence_teacher.updates) == 0
    model.update_teacher()
    assert int(model.evidence_teacher.updates) == 1

def test_native_mode_skips_reference_selector_and_preserves_native_iou(monkeypatch):

    def forbidden(*args, **kwargs):
        raise AssertionError('native mode must skip the decision reference')
    model = YOLOMasterPearV3(SyntheticDetector(), small_head(), max_rois=2, box_loss_mode='native')
    monkeypatch.setattr(model.evidence_teacher, 'forward', forbidden)
    model.train()
    result, report = model.loss(rgb_batch())
    assert torch.isfinite(result) and report['evidence_valid'] is None
    torch.testing.assert_close(report['detection_items'][0], torch.tensor(123.0))

@pytest.mark.parametrize('kind', ['unsorted', 'length', 'float', 'negative', 'out_of_range'])
def test_helper_rejects_gt_indices_before_mutating_native_criterion(kind):
    detector, batch = (SyntheticDetector(), dense_batch())
    head, _, bank = reference_fixture()
    ids = batch['batch_idx'].clone()
    if kind == 'unsorted':
        ids = torch.tensor([0, 1, 0])
    if kind == 'length':
        ids = ids[:2]
    if kind == 'float':
        ids = ids.float()
    if kind == 'negative':
        ids[0] = -1
    if kind == 'out_of_range':
        ids[-1] = 2
    originals = (detector.native.assigner, detector.native.bbox_loss)
    with pytest.raises(ValueError):
        native_loss_with_decisions(detector.native, detector(batch['img']), batch, bank, ids, DecisionPreservingIoULoss(head))
    assert detector.native.assigner is originals[0] and detector.native.bbox_loss is originals[1]

@pytest.mark.parametrize('kind', ['missing_gt', 'wrong_image'])
def test_reference_rows_must_match_the_detection_batch(kind):
    detector, batch = (SyntheticDetector(), dense_batch())
    head, _, bank = reference_fixture(2 if kind == 'missing_gt' else 3)
    ids = batch['batch_idx'][:2] if kind == 'missing_gt' else torch.tensor([0, 1, 1])
    originals = (detector.native.assigner, detector.native.bbox_loss)
    with pytest.raises(ValueError, match='align'):
        native_loss_with_decisions(detector.native, detector(batch['img']), batch, bank, ids, DecisionPreservingIoULoss(head))
    assert detector.native.assigner is originals[0] and detector.native.bbox_loss is originals[1]

def test_invalid_local_assignment_cannot_silently_select_the_next_image_gt():

    class InvalidLocal(SyntheticAssigner):

        def forward(self, *args):
            labels, target, scores, fg, ids = super().forward(*args)
            ids[0, 0] = 2
            return (labels, target, scores, fg, ids)
    detector, batch = (SyntheticDetector(), dense_batch())
    detector.native.assigner = InvalidLocal()
    original = detector.native.assigner
    head, _, bank = reference_fixture()
    with pytest.raises(ValueError, match='image-local'):
        native_loss_with_decisions(detector.native, detector(batch['img']), batch, bank, batch['batch_idx'], DecisionPreservingIoULoss(head))
    assert detector.native.assigner is original
