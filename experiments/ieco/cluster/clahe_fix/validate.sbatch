#!/bin/bash
#SBATCH --job-name=cs4650_ieco_fix_validation
#SBATCH --account=general
#SBATCH --partition=general
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=/mnt/pixstor/data/mvsx6x/uavsig_ieco/logs/clahe-fix-validation-%j.out
#SBATCH --error=/mnt/pixstor/data/mvsx6x/uavsig_ieco/logs/clahe-fix-validation-%j.err
set -euo pipefail
umask 077
IECO_ROOT=/mnt/pixstor/data/mvsx6x/uavsig_ieco
module purge
module load python/3.13.3
unset PYTHONPATH PYTHONHOME PYTHONUSERBASE
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export TMPDIR="$IECO_ROOT/tmp"
cd "$IECO_ROOT/code_clahe_fix_v1"
export PYTHONPATH="$PWD"
"$IECO_ROOT/environment/venv/bin/python" -m unittest experiments.ieco.tests.test_core experiments.ieco.tests.test_cluster experiments.ieco.tests.test_fast_clahe
"$IECO_ROOT/environment/venv/bin/python" experiments/ieco/cluster/clahe_fix/validate.py
