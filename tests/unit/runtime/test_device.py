import pytest
import torch

from neuralchessengine.runtime.device import require_cuda


def test_require_cuda_raises_if_cuda_is_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    def unexpected_allocation(*args, **kwargs):
        raise AssertionError("torch.zeros should not be called when CUDA is unavailable")

    monkeypatch.setattr(torch, "zeros", unexpected_allocation)

    with pytest.raises(RuntimeError, match="Expected CUDA backend, but torch.cuda.is_available\\(\\) is False"):
        require_cuda()


def test_require_cuda_raises_if_cuda_allocation_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    def fail_allocation(*args, **kwargs):
        raise RuntimeError("allocation failed")

    monkeypatch.setattr(torch, "zeros", fail_allocation)

    with pytest.raises(RuntimeError, match="CUDA reported available but failed a test allocation"):
        require_cuda()
