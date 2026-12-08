#!/bin/bash
#SBATCH --job-name=cs4650_detector_smoke
#SBATCH --account=general
#SBATCH --partition=gpu
#SBATCH --gres=gpu:A100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --no-requeue
#SBATCH --output=/mnt/pixstor/data/mvsx6x/uavsig_ieco/logs/detector-smoke-%j.out
#SBATCH --error=/mnt/pixstor/data/mvsx6x/uavsig_ieco/logs/detector-smoke-%j.err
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
"$NEURAL_PYTHON" -c 'import torch; assert torch.cuda.is_available(); print(torch.__version__,torch.cuda.get_device_name(0),flush=True)'
test -f "$IECO_ROOT/cache/detector_full_v1/index.json"
"$NEURAL_PYTHON" -m experiments.neural_paper.validate_data "$IECO_ROOT/cache/detector_full_v1/index.json"
for VERSION in 1 2 3 4; do
  RUN_STAMP=$(date -u +%Y%m%dT%H%M%SZ)
  RUN_DIR="$IECO_ROOT/models/smoke_${RUN_STAMP}_${SLURM_JOB_ID}_v${VERSION}_seed11_attempt1"
  "$NEURAL_PYTHON" -m experiments.neural_paper.train --index "$IECO_ROOT/cache/detector_full_v1/index.json" --versions experiments/ieco/config/training_versions.json --version "$VERSION" --output "$RUN_DIR" --seed 11 --epochs 1 --limit 2 --batch-size 1 --min-free-gb 100
done
