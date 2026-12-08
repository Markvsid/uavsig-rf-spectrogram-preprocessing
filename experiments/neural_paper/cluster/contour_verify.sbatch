#!/bin/bash
#SBATCH --job-name=cs4650_contour_verify
#SBATCH --account=general
#SBATCH --partition=gpu
#SBATCH --gres=gpu:A100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --no-requeue
#SBATCH --output=/mnt/pixstor/data/mvsx6x/uavsig_ieco/logs/contour-verify-%j.out
#SBATCH --error=/mnt/pixstor/data/mvsx6x/uavsig_ieco/logs/contour-verify-%j.err
set -euo pipefail
umask 077
: "${CONTOUR_SMOKE_JOB_ID:?}"
IECO_ROOT=/mnt/pixstor/data/mvsx6x/uavsig_ieco
module purge
module load python/3.13.3
unset PYTHONPATH PYTHONHOME PYTHONUSERBASE
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export TMPDIR="$IECO_ROOT/tmp"
cd "$IECO_ROOT/code_neural_contour_v1"
NEURAL_PYTHON="$IECO_ROOT/environment/neural_venv/bin/python"
RUN_DIR=$("$NEURAL_PYTHON" - "$IECO_ROOT/models" "$CONTOUR_SMOKE_JOB_ID" <<'PY'
from pathlib import Path
import sys
matches=list(Path(sys.argv[1]).glob(f'contour_smoke_*_{sys.argv[2]}_v5_seed11_attempt1'))
assert len(matches)==1,matches
print(matches[0])
PY
)
SOURCE_CHECKPOINT=$("$NEURAL_PYTHON" - "$RUN_DIR" <<'PY'
import json,sys,torch
from pathlib import Path
from experiments.ieco.common import file_hash
run=Path(sys.argv[1]);assert (run/'COMPLETE.json').is_file()
events=[json.loads(s) for s in (run/'checkpoint_events.jsonl').read_text().splitlines()]
assert len(events)==2 and {e['epoch'] for e in events}=={0,1}
for event in events:
    path=run/event['path'];assert path.is_file() and file_hash(path)==event['sha256']
    state=torch.load(path,map_location='cpu',weights_only=False)
    assert state['config']['version']['version']==5
    assert 'model' in state and 'optimizer' in state and 'torch_rng' in state
assert json.loads((run/'latest.json').read_text())['path']==events[-1]['path']
assert (run/json.loads((run/'best.json').read_text())['path']).is_file()
print(run/events[-1]['path'])
PY
)
if "$NEURAL_PYTHON" -m experiments.neural_paper.train \
  --index "$IECO_ROOT/cache/detector_full_v1/index.json" \
  --versions experiments/neural_paper/config/contour_v1.json --version 5 \
  --output "$RUN_DIR" --seed 11 --epochs 1 --limit 2 --batch-size 1; then
  echo 'Existing model directory was accepted' >&2
  exit 1
fi
RUN_STAMP=$(date -u +%Y%m%dT%H%M%SZ)
RESUME_DIR="$IECO_ROOT/models/contour_resume_${RUN_STAMP}_${SLURM_JOB_ID}_v5_seed11_attempt2"
"$NEURAL_PYTHON" -m experiments.neural_paper.train \
  --index "$IECO_ROOT/cache/detector_full_v1/index.json" \
  --versions experiments/neural_paper/config/contour_v1.json --version 5 \
  --output "$RESUME_DIR" --seed 11 --epochs 2 --limit 2 --batch-size 1 \
  --min-free-gb 100 --resume-from "$SOURCE_CHECKPOINT"
"$NEURAL_PYTHON" - "$RESUME_DIR" "$SOURCE_CHECKPOINT" <<'PY'
import json,sys
from pathlib import Path
from experiments.ieco.common import file_hash
run=Path(sys.argv[1]);source=Path(sys.argv[2])
events=[json.loads(s) for s in (run/'checkpoint_events.jsonl').read_text().splitlines()]
config=json.loads((run/'config.json').read_text())
assert (run/'COMPLETE.json').is_file() and len(events)==2 and events[-1]['epoch']==2
assert config['resume_source']==str(source) and config['resume_source_sha256']==file_hash(source)
assert source.is_file()
print('contour checkpoint retention and resume verified',flush=True)
PY
