from neuralchessengine.runtime.device import default_device_type, require_cuda
import torch


def test_torch_uses_cuda_backend() -> None:
    assert default_device_type() == "cuda"
    device = require_cuda()
    assert device.type == "cuda"
    tensor = torch.zeros(1, device=device)
    assert tensor.device.type == "cuda"
