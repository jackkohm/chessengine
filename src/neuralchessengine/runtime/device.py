import torch


def default_device_type() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def require_cuda() -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError("Expected CUDA backend, but torch.cuda.is_available() is False")
    device = torch.device("cuda")
    try:
        torch.zeros(1, device=device)
    except RuntimeError as exc:
        raise RuntimeError("CUDA reported available but failed a test allocation") from exc
    return device
