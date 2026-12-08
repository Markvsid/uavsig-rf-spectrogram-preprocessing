#!/bin/bash
#SBATCH --job-name=cs4650_ieco_validate
#SBATCH --account=general
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=/mnt/pixstor/data/mvsx6x/uavsig_ieco/logs/validate-%j.out
#SBATCH --error=/mnt/pixstor/data/mvsx6x/uavsig_ieco/logs/validate-%j.err
set -euo pipefail
umask 077
IECO_ROOT=/mnt/pixstor/data/mvsx6x/uavsig_ieco
module purge
module load python/3.13.3
unset PYTHONPATH PYTHONHOME PYTHONUSERBASE
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export TMPDIR="$IECO_ROOT/tmp"
cd "$IECO_ROOT/code"
IECO_PYTHON="$IECO_ROOT/environment/venv/bin/python"
"$IECO_PYTHON" -c 'import sys,numpy,scipy,skimage; print(sys.executable,numpy.__version__,scipy.__version__,skimage.__version__); assert all("/uavsig_ieco/environment/venv/" in m.__file__ for m in (numpy,scipy,skimage))'
"$IECO_PYTHON" -m unittest experiments.ieco.tests.test_core experiments.ieco.tests.test_cluster -v
"$IECO_PYTHON" -m experiments.ieco.data.make_demo --output "$IECO_ROOT/cache/synthetic_$SLURM_JOB_ID"
"$IECO_PYTHON" -m experiments.ieco.run_search \
    --dataset "$IECO_ROOT/cache/synthetic_$SLURM_JOB_ID/index.json" \
    --output "$IECO_ROOT/results/synthetic_$SLURM_JOB_ID" \
    --family clahe_linear --population 4 --iterations 6 --seed 7
