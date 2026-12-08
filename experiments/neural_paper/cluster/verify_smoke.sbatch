#!/bin/bash
#SBATCH --job-name=cs4650_detector_verify
#SBATCH --account=general
#SBATCH --partition=gpu
#SBATCH --gres=gpu:A100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --no-requeue
#SBATCH --output=/mnt/pixstor/data/mvsx6x/uavsig_ieco/logs/detector-verify-%j.out
#SBATCH --error=/mnt/pixstor/data/mvsx6x/uavsig_ieco/logs/detector-verify-%j.err
set -euo pipefail
umask 077
IECO_ROOT=/mnt/pixstor/data/mvsx6x/uavsig_ieco
module purge
module load python/3.13.3
unset PYTHONPATH PYTHONHOME PYTHONUSERBASE
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export TMPDIR="$IECO_ROOT/tmp"
cd "$IECO_ROOT/code_neural_smoke_v1"
NEURAL_PYTHON="$IECO_ROOT/environment/neural_venv/bin/python"
: "${SMOKE_JOB_ID:?SMOKE_JOB_ID must identify the prerequisite smoke job}"
"$NEURAL_PYTHON" - "$IECO_ROOT/models" "$SMOKE_JOB_ID" <<'PY'
import json,sys,torch
from pathlib import Path
from experiments.ieco.common import file_hash
root=Path(sys.argv[1]);job=sys.argv[2]
for version in (1,2,3,4):
    matches=list(root.glob(f'smoke_*_{job}_v{version}_seed11_attempt1'))
    assert len(matches)==1,(version,matches)
    run=matches[0]
    assert (run/'COMPLETE.json').exists(),run
    events=[json.loads(s) for s in (run/'checkpoint_events.jsonl').read_text().splitlines()]
    assert len(events)==2,(run,len(events))
    assert len({e['path'] for e in events})==2
    for e in events:
        path=run/e['path']
        assert path.is_file() and file_hash(path)==e['sha256'],path
        payload=torch.load(path,map_location='cpu',weights_only=False)
        assert payload['config']['version']['version']==version
        assert 'model' in payload and 'optimizer' in payload and 'torch_rng' in payload
        print('verified',version,path.name,path.stat().st_size,flush=True)
    assert json.loads((run/'latest.json').read_text())['path']==events[-1]['path']
    assert (run/json.loads((run/'best.json').read_text())['path']).exists()
PY
RUN_V1=$("$NEURAL_PYTHON" - "$IECO_ROOT/models" "$SMOKE_JOB_ID" <<'PY'
import sys
from pathlib import Path
matches=list(Path(sys.argv[1]).glob(f'smoke_*_{sys.argv[2]}_v1_seed11_attempt1'))
assert len(matches)==1,matches
print(matches[0])
PY
)
if "$NEURAL_PYTHON" -m experiments.neural_paper.train \
    --index "$IECO_ROOT/cache/detector_full_v1/index.json" \
    --versions experiments/ieco/config/training_versions.json --version 1 \
    --output "$RUN_V1" --seed 11 --epochs 1 --limit 2 --batch-size 1; then
  echo 'ERROR: existing run directory was accepted' >&2
  exit 1
fi
SOURCE_CHECKPOINT=$("$NEURAL_PYTHON" - "$RUN_V1" <<'PY'
import json,sys
from pathlib import Path
run=Path(sys.argv[1]);print(run/json.loads((run/'latest.json').read_text())['path'])
PY
)
RUN_STAMP=$(date -u +%Y%m%dT%H%M%SZ)
RESUME_DIR="$IECO_ROOT/models/smoke_resume_${RUN_STAMP}_${SLURM_JOB_ID}_v1_seed11_attempt2"
"$NEURAL_PYTHON" -m experiments.neural_paper.train \
  --index "$IECO_ROOT/cache/detector_full_v1/index.json" \
  --versions experiments/ieco/config/training_versions.json --version 1 \
  --output "$RESUME_DIR" \
  --seed 11 --epochs 2 --limit 2 --batch-size 1 --min-free-gb 100 \
  --resume-from "$SOURCE_CHECKPOINT"
"$NEURAL_PYTHON" - "$SOURCE_CHECKPOINT" "$RESUME_DIR" <<'PY'
import json,sys
from pathlib import Path
from experiments.ieco.common import file_hash
source=Path(sys.argv[1]);run=Path(sys.argv[2]);events=[json.loads(s) for s in (run/'checkpoint_events.jsonl').read_text().splitlines()]
assert (run/'COMPLETE.json').exists() and len(events)==2
assert events[-1]['epoch']==2 and json.loads((run/'config.json').read_text())['resume_source']==str(source)
assert source.is_file() and file_hash(source)==json.loads((source.parent/'latest.json').read_text())['sha256']
print('resume verified; source retained',source,flush=True)
PY
