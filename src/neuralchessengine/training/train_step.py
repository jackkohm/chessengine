import torch

from neuralchessengine.training.losses import total_loss


def build_optimizer(model, learning_rate: float):
    return torch.optim.AdamW(model.parameters(), lr=learning_rate)


def train_step(model, optimizer, batch, device: torch.device):
    model.train()
    model.to(device)
    device_batch = batch.to(device)
    optimizer.zero_grad(set_to_none=True)
    outputs = model(device_batch.board)
    loss, metrics = total_loss(outputs, device_batch)
    loss.backward()
    optimizer.step()
    return {name: float(value.cpu()) for name, value in metrics.items()}
