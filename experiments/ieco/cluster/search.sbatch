#!/bin/bash
#SBATCH --job-name=cs4650_ieco_search
#SBATCH --account=general
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=24:00:00
#SBATCH --array=0-2,6-8,12-14,18-20,24-26,30-32%2
#SBATCH --output=/mnt/pixstor/data/mvsx6x/uavsig_ieco/logs/search-%A_%a.out
#SBATCH --error=/mnt/pixstor/data/mvsx6x/uavsig_ieco/logs/search-%A_%a.err
set -euo pipefail
umask 077
IECO_ROOT=/mnt/pixstor/data/mvsx6x/uavsig_ieco
module purge
module load python/3.13.3
unset PYTHONPATH PYTHONHOME PYTHONUSERBASE
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$IECO_ROOT/tmp" PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cd "$IECO_ROOT/code_clahe_fix_v1"
IECO_PYTHON="$IECO_ROOT/environment/venv/bin/python"
"$IECO_PYTHON" -m experiments.ieco.cluster.launch_search
