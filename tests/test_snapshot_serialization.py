import pytest
import torch
from pear_grading.boundary_ordinal import BoundaryEvidenceOrdinal
from pear_grading.decision_preserving_loss import (
    _snapshot_fingerprint,
    BlockSufficiencySelector,
    DecisionPreservingIoULoss,
)


@pytest.mark.parametrize('dtype, expected', [
    (torch.float32, '86762a7a6e1e3f0e1ea3ce2fd54abd7716ac1cd50d19b3510c48c0bf56a82030'),
    (torch.float64, '98e65b2c2b0799ead23f5fe5896bbe80b8e13fc88b7deeb39d05eb4e430b9733'),
    (torch.bfloat16, '6eaaaa598c045d805282d8e0c1f0faf1fd82d98092d540dd5e303fab5527cad6'),
])
def test_snapshot_fingerprint_without_numpy_preserves_bytes(monkeypatch, dtype, expected):
    def unavailable(*args, **kwargs):
        raise RuntimeError('NumPy bridge must not be used')
    monkeypatch.setattr(torch.Tensor, 'numpy', unavailable)
    head = BoundaryEvidenceOrdinal(4).to(dtype=dtype)
    with torch.no_grad():
        head.raw_weights.fill_(1)
    assert _snapshot_fingerprint(head) == expected
    assert BlockSufficiencySelector(head).head_fingerprint == expected
    assert DecisionPreservingIoULoss(head).head_fingerprint == expected
