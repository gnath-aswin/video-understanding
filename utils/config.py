from dataclasses import dataclass

@dataclass
class CFG:
    # data
    dataset_path: str = "/home/y222/y222585/data/ikea_dataset"
    db_filename: str = "ikea_annotation_db_full"
    train_filename: str = "train_cross_env.txt"
    test_filename: str = "test_demo.txt"
    set_name: str = "train"
    camera: str = "dev2"
    frame_skip: int = 1
    frames_per_clip: int = 16
    resize: int = 224

    # model
    num_classes: int = 33
    hidden_size: int = 256
    pretrained: bool = True
    freeze_backbone: bool = False

    # training
    batch_size: int = 8
    lr: float = 3e-4
    weight_decay: float = 1e-4
    lam: float = 1.0
    epochs: int = 1
    val_ratio: float = 0.2
    seed: int = 0

    # system
    num_workers: int = 4   # Windows + sqlite safety
    ckpt_dir: str = "checkpoints"

    # mlflow
    use_mlflow: bool = True
    mlflow_experiment: str = "Slurm_optimize_IKEA_ASM_ResNetGRU"
