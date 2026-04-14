from _bootstrap import bootstrap_local_src

bootstrap_local_src()

from neuralchessengine.runtime.device import require_cuda
import torch


def main() -> None:
    device = require_cuda()
    if device.type != "cuda":
        raise RuntimeError(f"Expected CUDA device, received {device.type}")
    probe = torch.zeros(1, device=device)
    print(
        {
            "device_type": device.type,
            "device_count": torch.cuda.device_count(),
            "device_name": torch.cuda.get_device_name(0),
            "probe_device_type": probe.device.type,
        }
    )


if __name__ == "__main__":
    main()
