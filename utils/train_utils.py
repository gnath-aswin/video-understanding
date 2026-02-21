# src/train_utils.py
import os
from pathlib import Path
import torch
import torch.nn.functional as F

from .data_utils import imagenet_normalize_video

@torch.no_grad()
def acc(logits, y):
    return (logits.argmax(1) == y).float().mean().item()

def save_checkpoint(path, model, opt, epoch, global_step, extra=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_state": model.state_dict(),
        "opt_state": opt.state_dict(),
        "epoch": epoch,
        "step": global_step,
        "extra": extra,
    }, str(path))

@torch.no_grad()
def validate(model, loader, device, lam=1.0):
    was_training = model.training
    model.eval()

    total_loss, total = 0.0, 0
    correct_a, correct_na = 0, 0

    for x, y, yn in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device)
        yn = yn.to(device)

        x = imagenet_normalize_video(x)

        a_logits, n_logits = model(x)
        loss = F.cross_entropy(a_logits, y) + lam * F.cross_entropy(n_logits, yn)

        bs = x.size(0)
        total_loss += loss.item() * bs
        total += bs
        correct_a += (a_logits.argmax(1) == y).sum().item()
        correct_na += (n_logits.argmax(1) == yn).sum().item()

    if was_training:
        model.train()

    return {
        "val_loss": total_loss / max(1, total),
        "val_acc_action": correct_a / max(1, total),
        "val_acc_next": correct_na / max(1, total),
    }

def train_one_epoch(model, loader, opt, device, lam=1.0, log_every=20, logger=None, global_step_start=0):
    model.train()
    global_step = global_step_start

    for step, (x, y, yn) in enumerate(loader):
        x = x.to(device, non_blocking=True)
        y = y.to(device)
        yn = yn.to(device)

        x = imagenet_normalize_video(x)

        a_logits, n_logits = model(x)
        loss_a = F.cross_entropy(a_logits, y)
        loss_n = F.cross_entropy(n_logits, yn)
        loss = loss_a + lam * loss_n

        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

        if global_step % log_every == 0:
            metrics = {
                "train_loss": loss.item(),
                "train_acc_action": acc(a_logits, y),
                "train_acc_next": acc(n_logits, yn),
            }
            print(f"step {global_step} | " +
                  " | ".join([f"{k}={v:.4f}" if "loss" in k else f"{k}={v:.3f}" for k,v in metrics.items()]))

            if logger:
                logger.log_metrics(metrics, step=global_step)

        global_step += 1

    return global_step