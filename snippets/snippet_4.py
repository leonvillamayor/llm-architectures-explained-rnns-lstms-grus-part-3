import torch
from torch.utils.data import DataLoader, TensorDataset

def grad_health_report(model, loader, criterion, device, max_batches=20):
    grad_norms, weights_norm, has_nan = [], [], False
    model.train()
    for xb, yb in DataLoader(loader.dataset, batch_size=64, shuffle=False):
        xb, yb = xb.to(device), yb.to(device)
        model.zero_grad(set_to_none=True)
        logits = model(xb)
        loss = criterion(logits, yb)
        loss.backward()
        for p in model.parameters():
            if p.grad is None:
                continue
            if torch.isnan(p.grad).any() or torch.isinf(p.grad).any():
                has_nan = True
            g = p.grad.detach().norm().item()
            grad_norms.append(g)
            weights_norm.append(p.detach().norm().item())
        if len(grad_norms) >= max_batches:
            break
    return {
        "grad_mean": sum(grad_norms) / len(grad_norms),
        "grad_max": max(grad_norms),
        "weight_norm_mean": sum(weights_norm) / len(weights_norm),
        "nan_or_inf": has_nan,
    }