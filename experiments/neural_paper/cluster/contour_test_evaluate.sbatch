#!/bin/bash
#SBATCH --job-name=cs4650_contour_test
#SBATCH --account=general
#SBATCH --partition=gpu
#SBATCH --gres=gpu:A100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=08:00:00
#SBATCH --array=0-2%1
#SBATCH --no-requeue
#SBATCH --output=/mnt/pixstor/data/mvsx6x/uavsig_ieco/logs/contour-test-%A_%a.out
#SBATCH --error=/mnt/pixstor/data/mvsx6x/uavsig_ieco/logs/contour-test-%A_%a.err
set -euo pipefail
umask 077
: "${CONTOUR_FINAL_ARRAY_JOB:?Specify the completed contour final-fit array}"
IECO_ROOT=/mnt/pixstor/data/mvsx6x/uavsig_ieco
module purge
module load python/3.13.3
unset PYTHONPATH PYTHONHOME PYTHONUSERBASE
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export TMPDIR="$IECO_ROOT/tmp"
cd "$IECO_ROOT/code_neural_contour_v1"
NEURAL_PYTHON="$IECO_ROOT/environment/neural_venv/bin/python"
SEEDS=(11 23 37)
SEED=${SEEDS[$SLURM_ARRAY_TASK_ID]}
CHECKPOINT=$("$NEURAL_PYTHON" - "$IECO_ROOT/models" "$CONTOUR_FINAL_ARRAY_JOB" "$SLURM_ARRAY_TASK_ID" "$SEED" <<'PY'
import json,sys
from pathlib import Path
root=Path(sys.argv[1]);job,task,seed=sys.argv[2:]
matches=list(root.glob(f'contour_final_*_{job}_{task}_v5_seed{seed}_attempt1'))
assert len(matches)==1,matches
run=matches[0];assert (run/'COMPLETE.json').is_file()
event=json.loads((run/'latest.json').read_text());assert event['epoch']==8
print(run/event['path'])
PY
)
RUN_STAMP=$(date -u +%Y%m%dT%H%M%SZ)
RESULT_DIR="$IECO_ROOT/evaluations/contour_test_${RUN_STAMP}_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}_v5_seed${SEED}"
mkdir -p "$IECO_ROOT/evaluations"
"$NEURAL_PYTHON" -m experiments.neural_paper.evaluate \
  --index "$IECO_ROOT/cache/detector_full_v1/index.json" \
  --checkpoint "$CHECKPOINT" --partition test --output "$RESULT_DIR"
