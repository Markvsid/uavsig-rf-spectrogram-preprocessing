#!/bin/bash
#SBATCH --job-name=cs4650_detector_test
#SBATCH --account=general
#SBATCH --partition=gpu
#SBATCH --gres=gpu:A100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=08:00:00
#SBATCH --array=0-11%1
#SBATCH --no-requeue
#SBATCH --output=/mnt/pixstor/data/mvsx6x/uavsig_ieco/logs/detector-test-%A_%a.out
#SBATCH --error=/mnt/pixstor/data/mvsx6x/uavsig_ieco/logs/detector-test-%A_%a.err
set -euo pipefail
umask 077
: "${FINAL_ARRAY_JOB:?FINAL_ARRAY_JOB must identify the completed final-fit array}"
IECO_ROOT=/mnt/pixstor/data/mvsx6x/uavsig_ieco
module purge
module load python/3.13.3
unset PYTHONPATH PYTHONHOME PYTHONUSERBASE
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export TMPDIR="$IECO_ROOT/tmp"
cd "$IECO_ROOT/code_neural_smoke_v1"
NEURAL_PYTHON="$IECO_ROOT/environment/neural_venv/bin/python"
VERSION=$((SLURM_ARRAY_TASK_ID % 4 + 1))
SEEDS=(11 23 37)
SEED=${SEEDS[$((SLURM_ARRAY_TASK_ID / 4))]}
CHECKPOINT=$("$NEURAL_PYTHON" - "$IECO_ROOT/models" "$FINAL_ARRAY_JOB" "$SLURM_ARRAY_TASK_ID" "$VERSION" "$SEED" <<'PY'
import json,sys
from pathlib import Path
root=Path(sys.argv[1]);job,task,version,seed=sys.argv[2:]
matches=list(root.glob(f'final_*_{job}_{task}_v{version}_seed{seed}_attempt1'))
assert len(matches)==1,matches
run=matches[0]
assert (run/'COMPLETE.json').is_file()
event=json.loads((run/'latest.json').read_text())
assert event['epoch']==8
print(run/event['path'])
PY
)
RUN_STAMP=$(date -u +%Y%m%dT%H%M%SZ)
RESULT_DIR="$IECO_ROOT/evaluations/test_${RUN_STAMP}_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}_v${VERSION}_seed${SEED}"
mkdir -p "$IECO_ROOT/evaluations"
"$NEURAL_PYTHON" -m experiments.neural_paper.evaluate \
  --index "$IECO_ROOT/cache/detector_full_v1/index.json" \
  --checkpoint "$CHECKPOINT" --partition test --output "$RESULT_DIR"
