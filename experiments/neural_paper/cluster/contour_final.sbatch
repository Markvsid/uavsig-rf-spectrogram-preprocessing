#!/bin/bash
#SBATCH --job-name=cs4650_contour_final
#SBATCH --account=general
#SBATCH --partition=gpu
#SBATCH --gres=gpu:A100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=2-00:00:00
#SBATCH --array=0-2%1
#SBATCH --no-requeue
#SBATCH --output=/mnt/pixstor/data/mvsx6x/uavsig_ieco/logs/contour-final-%A_%a.out
#SBATCH --error=/mnt/pixstor/data/mvsx6x/uavsig_ieco/logs/contour-final-%A_%a.err
set -euo pipefail
umask 077
: "${CONTOUR_DEV_ARRAY_JOB:?Specify the completed contour development array}"
IECO_ROOT=/mnt/pixstor/data/mvsx6x/uavsig_ieco
module purge
module load python/3.13.3
unset PYTHONPATH PYTHONHOME PYTHONUSERBASE
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export TMPDIR="$IECO_ROOT/tmp"
cd "$IECO_ROOT/code_neural_contour_v1"
NEURAL_PYTHON="$IECO_ROOT/environment/neural_venv/bin/python"
"$NEURAL_PYTHON" - "$IECO_ROOT/models" "$CONTOUR_DEV_ARRAY_JOB" <<'PY'
import json,sys
from pathlib import Path
root=Path(sys.argv[1]);job=sys.argv[2]
for task,seed in enumerate((11,23,37)):
    matches=list(root.glob(f'contour_dev_*_{job}_{task}_v5_seed{seed}_attempt1'))
    assert len(matches)==1 and (matches[0]/'COMPLETE.json').is_file(),matches
    assert (matches[0]/'best.json').is_file()
PY
SEEDS=(11 23 37)
SEED=${SEEDS[$SLURM_ARRAY_TASK_ID]}
RUN_STAMP=$(date -u +%Y%m%dT%H%M%SZ)
RUN_DIR="$IECO_ROOT/models/contour_final_${RUN_STAMP}_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}_v5_seed${SEED}_attempt1"
"$NEURAL_PYTHON" -m experiments.neural_paper.train \
  --index "$IECO_ROOT/cache/detector_full_v1/index.json" \
  --versions experiments/neural_paper/config/contour_v1.json --version 5 \
  --output "$RUN_DIR" --seed "$SEED" --epochs 8 --batch-size 1 \
  --min-free-gb 100 --stage final --final-checkpoint-every 4
