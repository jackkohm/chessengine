import torch

from neuralchessengine.training.losses import total_loss


def build_optimizer(model, learning_rate: float):
    return torch.optim.AdamW(model.parameters(), lr=learning_rate)


def train_step(model, optimizer, batch, device: torch.device):
    model.train()
    first_param = next(model.parameters(), None)
    same_type = first_param is None or first_param.device.type == device.type
    same_index = (
        first_param is None
        or device.index is None
        or first_param.device.index == device.index
    )
    if not (same_type and same_index):
        raise ValueError(
            f"train_step expected model parameters on {device}, found {first_param.device}. "
            "Move the model to the target device before building the optimizer."
        )
    device_batch = batch.to(device)
    optimizer.zero_grad(set_to_none=True)
    outputs = model(device_batch.board)
    loss, metrics = total_loss(outputs, device_batch)
    loss.backward()
    optimizer.step()
    return {name: float(value.cpu()) for name, value in metrics.items()}
