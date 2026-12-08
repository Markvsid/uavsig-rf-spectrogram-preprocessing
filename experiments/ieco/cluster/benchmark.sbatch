#!/bin/bash
#SBATCH --job-name=cs4650_ieco_benchmark
#SBATCH --account=general
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=/mnt/pixstor/data/mvsx6x/uavsig_ieco/logs/benchmark-%j.out
#SBATCH --error=/mnt/pixstor/data/mvsx6x/uavsig_ieco/logs/benchmark-%j.err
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
"$IECO_PYTHON" -m unittest experiments.ieco.tests.test_core experiments.ieco.tests.test_cluster
"$IECO_PYTHON" -m experiments.ieco.cluster.benchmark --dataset "$IECO_ROOT/cache/pilot_v4/index_smoke.json" --config "$IECO_ROOT/pilot_config.json" --output "$IECO_ROOT/results/benchmark_$SLURM_JOB_ID"
