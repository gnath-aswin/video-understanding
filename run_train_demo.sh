#!/bin/bash
##----------------------- Start job description -----------------------
#SBATCH --job-name=video-understanding-optimize
#SBATCH --time=48:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --partition=standard-gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=64G
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err
##------------------------ End job description ------------------------


echo "=== Job info ==="
date

hostname
pwd
echo "SLURM_JOB_ID=$SLURM_JOB_ID"
echo

# Conda environment
source /media/beegfs/home/y222/y222585/conda/etc/profile.d/conda.sh

# Activate your environment (change name if needed)
conda activate ml-video

echo "=== Python/Conda ==="
which python
python -V
which conda
conda --version
echo

echo "=== GPU ==="
nvidia-smi || true
echo

echo "=== Torch ==="
python - <<'PY'
import torch, os
print("torch:", torch.__version__)
print("cuda available:", torch.cuda.is_available())
print("cuda device:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
print("cwd:", os.getcwd())
PY
echo

# Optional: if your CFG supports env overrides, set them here.
# (Only helps if utils/config.py reads os.environ)
# export DATASET_PATH="/path/to/demo"
# export EPOCHS="1"
# export BATCH_SIZE="2"
# export NUM_WORKERS="2"
# export USE_MLFLOW="0"

echo "=== Running training ==="
srun python -m utils.optuna_tune --study_name ikea_resnet18_gru_optim