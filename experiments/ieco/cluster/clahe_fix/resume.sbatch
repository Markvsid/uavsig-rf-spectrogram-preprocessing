#!/bin/bash
#SBATCH --job-name=cs4650_ieco_clahe_fix
#SBATCH --account=general
#SBATCH --partition=general
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=24:00:00
#SBATCH --output=/mnt/pixstor/data/mvsx6x/uavsig_ieco/logs/clahe-fixed-%j.out
#SBATCH --error=/mnt/pixstor/data/mvsx6x/uavsig_ieco/logs/clahe-fixed-%j.err
set -euo pipefail
umask 077
IECO_ROOT=/mnt/pixstor/data/mvsx6x/uavsig_ieco
module purge
module load python/3.13.3
unset PYTHONPATH PYTHONHOME PYTHONUSERBASE
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export TMPDIR="$IECO_ROOT/tmp"
cd "$IECO_ROOT/code_clahe_fix_v1"
test -f "$IECO_ROOT/results/clahe_fix_validation_v1/COMPLETE.json"
"$IECO_ROOT/environment/venv/bin/python" -m experiments.ieco.run_search --dataset "$IECO_ROOT/cache/pilot_v4/index.json" --config "$IECO_ROOT/pilot_config.json" --family clahe_linear --optimizer ieco --seed 0 --workers 4 --output "$IECO_ROOT/results/replicate_clahe_fix_v1_ieco_seed0" --resume
