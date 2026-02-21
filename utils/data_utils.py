# src/data.py
import random
import torch
from torch.utils.data import DataLoader, Subset

def imagenet_normalize_video(x: torch.Tensor) -> torch.Tensor:
    """x: (B,3,T,H,W) in [0,1]"""
    mean = torch.tensor([0.485, 0.456, 0.406], device=x.device).view(1, 3, 1, 1, 1)
    std  = torch.tensor([0.229, 0.224, 0.225], device=x.device).view(1, 3, 1, 1, 1)
    return (x - mean) / std

def collate_x_a_na(batch):
    """
    Your dataset returns: (x, labels, action, next_action, vid_idx, frame_pad)
    We keep: x, action, next_action
    """
    xs, _, a, na, _, _ = zip(*batch)
    x = torch.stack(xs, dim=0)
    a = torch.tensor(a, dtype=torch.long)
    na = torch.tensor(na, dtype=torch.long)
    return x, a, na

def split_by_video(dataset, val_ratio=0.2, seed=0):
    by_vid = {}
    for i, tup in enumerate(dataset.clip_set):
        vid = int(tup[4])  # vid_idx
        by_vid.setdefault(vid, []).append(i)

    vids = sorted(by_vid.keys())
    rnd = random.Random(seed)
    rnd.shuffle(vids)

    n_val = max(1, int(len(vids) * val_ratio))
    val_vids = set(vids[:n_val])
    train_vids = set(vids[n_val:])

    train_idxs = [i for vid in train_vids for i in by_vid[vid]]
    val_idxs   = [i for vid in val_vids   for i in by_vid[vid]]

    return Subset(dataset, train_idxs), Subset(dataset, val_idxs)

def make_loaders(train_ds, val_ds, batch_size, num_workers):
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=collate_x_a_na,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=collate_x_a_na,
        drop_last=False,
    )
    return train_loader, val_loader