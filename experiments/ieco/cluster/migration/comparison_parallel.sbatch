#!/bin/bash
#SBATCH --job-name=cs4650_ieco_parallel
#SBATCH --account=general
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=24:00:00
#SBATCH --array=12
#SBATCH --output=/mnt/pixstor/data/mvsx6x/uavsig_ieco/logs/parallel-%A_%a.out
#SBATCH --error=/mnt/pixstor/data/mvsx6x/uavsig_ieco/logs/parallel-%A_%a.err
set -euo pipefail
umask 077
IECO_ROOT=/mnt/pixstor/data/mvsx6x/uavsig_ieco
module purge
module load python/3.13.3
unset PYTHONPATH PYTHONHOME PYTHONUSERBASE
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export TMPDIR="$IECO_ROOT/tmp"
cd "$IECO_ROOT/code_parallel_v1"
IECO_PYTHON="$IECO_ROOT/environment/venv/bin/python"
export PYTHONPATH="$PWD"
if [[ "$SLURM_ARRAY_TASK_ID" == 12 ]]; then
  "$IECO_PYTHON" "$IECO_ROOT/migration_parallel_v1/verify_migration.py"
  "$IECO_PYTHON" -m experiments.ieco.run_search --dataset "$IECO_ROOT/cache/pilot_v4/index.json" --config "$IECO_ROOT/pilot_config.json" --family clahe_linear --optimizer ieco --seed 0 --workers 4 --output "$IECO_ROOT/results/replicate_parallel_v1_clahe_linear_ieco_seed0" --resume
else
  echo "Only IECO task 12 is allowed; random search is outside the experiment." >&2
  exit 2
fi
