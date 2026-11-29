import pytest

torch = pytest.importorskip("torch")
from senate_train.common import masked_mean, masked_normalize  # noqa: E402


def test_masked_helpers():
    t = torch.tensor([[1.0, 2.0, 3.0]])
    m = torch.tensor([[1, 1, 0]])
    assert masked_mean(t, m).item() == 1.5
    assert masked_normalize(t, m, 2.0).item() == 1.5
