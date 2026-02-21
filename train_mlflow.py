# train.py
import os
import torch

from IKEAActionDataset import IKEAActionVideoClipDataset as clip_dataset
from ResNet_GRU import ResNet18GRUTwoHead

from utils.config import CFG
from utils.data_utils import split_by_video, make_loaders
from utils.train_utils import train_one_epoch, validate, save_checkpoint
from utils.mlflow_utils import MLflowLogger

def main():
    cfg = CFG()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # dataset
    clips = clip_dataset(
        dataset_path=cfg.dataset_path,
        db_filename=cfg.db_filename,
        train_filename=cfg.train_filename,
        test_filename=cfg.test_filename,
        set=cfg.set_name,
        camera=cfg.camera,
        frame_skip=cfg.frame_skip,
        frames_per_clip=cfg.frames_per_clip,
        transform=lambda x: x,
        mode="vid",
        resize=cfg.resize,
    )
    
    train_ds, val_ds = split_by_video(clips, val_ratio=cfg.val_ratio, seed=cfg.seed)
    print("Total clips:", len(clips))
    print("Train ds:", len(train_ds))
    print("Val ds:", len(val_ds))
    train_loader, val_loader = make_loaders(train_ds, val_ds, cfg.batch_size, cfg.num_workers)

    # model
    model = ResNet18GRUTwoHead(
        num_classes=cfg.num_classes,
        hidden_size=cfg.hidden_size,
        pretrained=cfg.pretrained,
        freeze_backbone=cfg.freeze_backbone,
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    # logging
    logger = None
    if cfg.use_mlflow:
        logger = MLflowLogger(
            cfg.mlflow_experiment,
            params=vars(cfg),
        )
        logger.set_tag("device", device)

    best_val = float("inf")
    global_step = 0

    for epoch in range(cfg.epochs):
        global_step = train_one_epoch(
            model, train_loader, opt, device,
            lam=cfg.lam,
            log_every=20,
            logger=logger,
            global_step_start=global_step
        )

        val_metrics = validate(model, val_loader, device, lam=cfg.lam)
        print(f"[val] epoch {epoch} | "
              f"loss={val_metrics['val_loss']:.4f} "
              f"acc_action={val_metrics['val_acc_action']:.3f} "
              f"acc_next={val_metrics['val_acc_next']:.3f}")

        if logger:
            logger.log_metrics(val_metrics, step=epoch)

        # checkpoints
        save_checkpoint(f"{cfg.ckpt_dir}/latest.pt", model, opt, epoch, global_step, extra=val_metrics)
        if logger:
            logger.log_artifact(f"{cfg.ckpt_dir}/latest.pt")

        if val_metrics["val_loss"] < best_val:
            best_val = val_metrics["val_loss"]
            save_checkpoint(f"{cfg.ckpt_dir}/best.pt", model, opt, epoch, global_step, extra=val_metrics)
            if logger:
                logger.log_artifact(f"{cfg.ckpt_dir}/best.pt")

    if logger:
        logger.close()

if __name__ == "__main__":
    main()