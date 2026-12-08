#!/bin/bash
#SBATCH --job-name=cs4650_ieco_prepare
#SBATCH --account=general
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=/mnt/pixstor/data/mvsx6x/uavsig_ieco/logs/prepare-%j.out
#SBATCH --error=/mnt/pixstor/data/mvsx6x/uavsig_ieco/logs/prepare-%j.err
set -euo pipefail
umask 077
IECO_ROOT=/mnt/pixstor/data/mvsx6x/uavsig_ieco
test -f "$IECO_ROOT/download_complete.json"
module purge
module load python/3.13.3
unset PYTHONPATH PYTHONHOME PYTHONUSERBASE
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$IECO_ROOT/tmp" PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cd "$IECO_ROOT/code"
IECO_PYTHON="$IECO_ROOT/environment/venv/bin/python"
"$IECO_PYTHON" -m unittest experiments.ieco.tests.test_core experiments.ieco.tests.test_cluster -v
"$IECO_PYTHON" -c 'import sys,numpy,scipy,skimage; print(sys.executable,numpy.__version__,scipy.__version__,skimage.__version__); assert all("/uavsig_ieco/environment/venv/" in m.__file__ for m in (numpy,scipy,skimage))'
"$IECO_PYTHON" -m experiments.ieco.cluster.prepare_pilot --manifest experiments/ieco/cluster/download_manifest.json
"$IECO_PYTHON" -m experiments.ieco.cluster.calibrate
"$IECO_PYTHON" -m experiments.ieco.run_search \
  --dataset "$IECO_ROOT/cache/pilot_v4/index_smoke.json" \
  --config "$IECO_ROOT/pilot_config.json" --family clahe_linear --population 4 --iterations 6 --seed 7 \
  --output "$IECO_ROOT/results/real_smoke_$SLURM_JOB_ID"
printf 'Preparation and real-data smoke validation passed in Slurm job %s\n' "$SLURM_JOB_ID" > "$IECO_ROOT/READY.txt"
