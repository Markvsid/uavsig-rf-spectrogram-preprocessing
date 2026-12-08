#!/bin/bash
#SBATCH --job-name=cs4650_detector_final
#SBATCH --account=general
#SBATCH --partition=gpu
#SBATCH --gres=gpu:A100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=2-00:00:00
#SBATCH --array=0-11%1
#SBATCH --no-requeue
#SBATCH --output=/mnt/pixstor/data/mvsx6x/uavsig_ieco/logs/detector-final-%A_%a.out
#SBATCH --error=/mnt/pixstor/data/mvsx6x/uavsig_ieco/logs/detector-final-%A_%a.err
set -euo pipefail
umask 077
IECO_ROOT=/mnt/pixstor/data/mvsx6x/uavsig_ieco
module purge
module load python/3.13.3
unset PYTHONPATH PYTHONHOME PYTHONUSERBASE
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export TMPDIR="$IECO_ROOT/tmp"
cd "$IECO_ROOT/code_neural_smoke_v1"
NEURAL_PYTHON="$IECO_ROOT/environment/neural_venv/bin/python"
VERSION=$((SLURM_ARRAY_TASK_ID % 4 + 1))
SEEDS=(11 23 37)
SEED=${SEEDS[$((SLURM_ARRAY_TASK_ID / 4))]}
RUN_STAMP=$(date -u +%Y%m%dT%H%M%SZ)
RUN_DIR="$IECO_ROOT/models/final_${RUN_STAMP}_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}_v${VERSION}_seed${SEED}_attempt1"
"$NEURAL_PYTHON" -m experiments.neural_paper.train \
  --index "$IECO_ROOT/cache/detector_full_v1/index.json" \
  --versions experiments/ieco/config/training_versions.json \
  --version "$VERSION" --output "$RUN_DIR" --seed "$SEED" \
  --epochs 8 --batch-size 1 --min-free-gb 100 --stage final
