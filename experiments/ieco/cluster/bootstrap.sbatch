#!/bin/bash
#SBATCH --job-name=cs4650_ieco_setup
#SBATCH --account=general
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=04:00:00
#SBATCH --output=/mnt/pixstor/data/mvsx6x/uavsig_ieco/logs/setup-%j.out
#SBATCH --error=/mnt/pixstor/data/mvsx6x/uavsig_ieco/logs/setup-%j.err
set -euo pipefail
umask 077
IECO_ROOT=/mnt/pixstor/data/mvsx6x/uavsig_ieco
test -f "$IECO_ROOT/EXPERIMENT_SCOPE.txt"
module purge
module load python/3.13.3
unset PYTHONPATH PYTHONHOME PYTHONUSERBASE PIP_TARGET PIP_PREFIX PIP_USER
export PIP_CONFIG_FILE=/dev/null
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$IECO_ROOT/tmp"
export PIP_CACHE_DIR="$IECO_ROOT/environment/pip-cache"
export PYTHONNOUSERSITE=1
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
cd "$IECO_ROOT/code"
if [ ! -x "$IECO_ROOT/environment/venv/bin/python" ]; then
    python3 -m venv "$IECO_ROOT/environment/venv"
fi
"$IECO_ROOT/environment/venv/bin/python" -m pip install -r experiments/ieco/requirements.txt
"$IECO_ROOT/environment/venv/bin/python" -m pip freeze > "$IECO_ROOT/environment/freeze.txt"
"$IECO_ROOT/environment/venv/bin/python" -m unittest experiments.ieco.tests.test_core -v
"$IECO_ROOT/environment/venv/bin/python" -m experiments.ieco.cluster.download \
    --manifest experiments/ieco/cluster/download_manifest.json
