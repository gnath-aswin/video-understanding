
import copy
import torch
import optuna
import json
import argparse

from IKEAActionDataset import IKEAActionVideoClipDataset as clip_dataset
from ResNet_GRU import ResNet18GRUTwoHead

from utils.config import CFG
from utils.data_utils import split_by_video, make_loaders
from utils.train_utils import train_one_epoch, validate
from utils.mlflow_utils import MLflowLogger


def parse_args():
    parser = argparse.ArgumentParser(description="Optuna tuning for ResNet18-GRU on IKEA ASM")

    # Tuning control
    parser.add_argument("--epochs", type=int, default=3,
                        help="Number of epochs per trial")
    parser.add_argument("--n_trials", type=int, default=50,
                        help="Number of Optuna trials")
    parser.add_argument("--study_name", type=str, default="ikea_resnet18_gru",
                        help="Optuna study name")
    parser.add_argument("--use_mlflow", action="store_true",
                        help="Enable MLflow logging")


    return parser.parse_args()

def suggest_cfg(trial: optuna.Trial, base: CFG) -> CFG:
    """Return a modified copy of CFG with trial-suggested hyperparams."""
    cfg = copy.deepcopy(base)

    cfg.lr = trial.suggest_float("lr", 1e-6, 3e-4, log=True)
    cfg.weight_decay = trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True)
    cfg.lam = trial.suggest_float("lam", 0.5, 2.0)

    cfg.hidden_size = trial.suggest_categorical("hidden_size", [128, 256, 512])
    cfg.batch_size = trial.suggest_categorical("batch_size", [4, 8, 12])
    cfg.freeze_backbone = trial.suggest_categorical("freeze_backbone", [False, True])

    # Keep epochs small for tuning; later you train longer with best params
    cfg.epochs = base.epochs  # or override in main()

    return cfg


def objective_factory(clips, device: str, base_cfg: CFG, train_ds, val_ds):
    def objective(trial: optuna.Trial) -> float:
        cfg = suggest_cfg(trial, base_cfg)

        # Loaders (Windows/sqlite safe: num_workers=0)
        train_loader, val_loader = make_loaders(
            train_ds, val_ds,
            batch_size=cfg.batch_size,
            num_workers=cfg.num_workers
        )

        # Model
        model = ResNet18GRUTwoHead(
            num_classes=cfg.num_classes,
            hidden_size=cfg.hidden_size,
            pretrained=cfg.pretrained,
            freeze_backbone=cfg.freeze_backbone,
        ).to(device)

        opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

        # MLflow logging per trial (optional)
        logger = None
        if cfg.use_mlflow:
            logger = MLflowLogger(
                experiment_name=cfg.mlflow_experiment,
                params={**vars(cfg), "trial_number": trial.number}
            )
            logger.set_tag("device", device)
            logger.set_tag("optuna_trial", str(trial.number))

        best_val = float("inf")
        global_step = 0

        for epoch in range(cfg.epochs):
            global_step = train_one_epoch(
                model, train_loader, opt, device,
                lam=cfg.lam,
                log_every=50,              # less noisy during tuning
                logger=logger,
                global_step_start=global_step
            )

            val_metrics = validate(model, val_loader, device, lam=cfg.lam)
            val_loss = val_metrics["val_loss"]

            # report to Optuna (enables pruning)
            trial.report(val_loss, step=epoch)
            if trial.should_prune():
                if logger:
                    logger.log_metrics({"pruned_val_loss": val_loss}, step=epoch)
                    logger.close()
                raise optuna.TrialPruned()

            # log val to mlflow
            if logger:
                logger.log_metrics(val_metrics, step=epoch)

            best_val = min(best_val, val_loss)

        if logger:
            logger.log_metrics({"best_val_loss": best_val}, step=cfg.epochs)
            logger.close()

        return best_val  # minimize

    return objective


def main():
    args = parse_args()

    base_cfg = CFG()

    # ---- tuning controls ----
    base_cfg.epochs = args.epochs     # keep small for tuning
    n_trials = args.n_trials          # start small, increase later
    base_cfg.mlflow_experiment = "IKEA_ASM_Optuna_ResNetGRU"
    base_cfg.use_mlflow = True          # set False if you want no mlflow

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Dataset once (reuse across trials)
    clips = clip_dataset(
        dataset_path=base_cfg.dataset_path,
        train_filename=base_cfg.train_filename,
        test_filename=base_cfg.test_filename,
        set=base_cfg.set_name,
        camera=base_cfg.camera,
        frame_skip=base_cfg.frame_skip,
        frames_per_clip=base_cfg.frames_per_clip,
        transform=lambda x: x,
        mode="vid",
        resize=base_cfg.resize,
    )

    print("Total clips:", len(clips))
    print("Train ds:", len(train_ds))
    print("Val ds:", len(val_ds))
    
    # Fixed split for all trials (important for fairness)
    train_ds, val_ds = split_by_video(clips, val_ratio=base_cfg.val_ratio, seed=base_cfg.seed)

    # Pruner stops bad trials early
    pruner = optuna.pruners.MedianPruner(n_startup_trials=3, n_warmup_steps=1)
    sampler = optuna.samplers.TPESampler(seed=base_cfg.seed)

    study = optuna.create_study(
        study_name=args.study_name,
        direction="minimize",
        sampler=sampler,
        pruner=pruner,
        storage="sqlite:///optuna_study.db",  # persistent file
        load_if_exists=True,                  # resume if exists
    )
    objective = objective_factory(clips, device, base_cfg, train_ds, val_ds)

    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    print("\n===== OPTUNA RESULTS =====")
    print("Best value (val_loss):", study.best_value)
    print("Best params:", study.best_params)

    with open("best_optuna_params.json", "w") as f:
        json.dump(study.best_params, f, indent=4)

    print("Saved best parameters to best_optuna_params.json")

    # Optional: print top 5
    top = sorted(study.trials, key=lambda t: t.value if t.value is not None else 1e9)[:5]
    print("\nTop 5 trials:")
    for t in top:
        print(f"trial {t.number}: value={t.value} params={t.params}")


if __name__ == "__main__":
    main()