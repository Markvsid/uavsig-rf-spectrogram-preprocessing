#!/bin/bash
#SBATCH --job-name=cs4650_contour_ready
#SBATCH --account=general
#SBATCH --partition=general
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:30:00
#SBATCH --no-requeue
#SBATCH --output=/mnt/pixstor/data/mvsx6x/uavsig_ieco/logs/contour-ready-%j.out
#SBATCH --error=/mnt/pixstor/data/mvsx6x/uavsig_ieco/logs/contour-ready-%j.err
set -euo pipefail
umask 077
: "${CONTOUR_SMOKE_JOB_ID:?}" "${CONTOUR_VERIFY_JOB_ID:?}" "${CONTOUR_PROFILE_JOB_ID:?}"
IECO_ROOT=/mnt/pixstor/data/mvsx6x/uavsig_ieco
module purge
module load python/3.13.3
unset PYTHONPATH PYTHONHOME PYTHONUSERBASE
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cd "$IECO_ROOT/code_neural_contour_v1"
"$IECO_ROOT/environment/neural_venv/bin/python" - "$SLURM_JOB_ID" "$CONTOUR_SMOKE_JOB_ID" "$CONTOUR_VERIFY_JOB_ID" "$CONTOUR_PROFILE_JOB_ID" <<'PY'
import json,math,sys
from pathlib import Path
from experiments.ieco.cluster.download import ROOT,LIMIT,usage
job,smoke_job,verify_job,profile_job=sys.argv[1:]
assert (ROOT/'EXPERIMENT_SCOPE.txt').is_file()
models=ROOT/'models'
def one(pattern):
    matches=list(models.glob(pattern))
    assert len(matches)==1,matches
    assert (matches[0]/'COMPLETE.json').is_file()
    return matches[0]
smoke=one(f'contour_smoke_*_{smoke_job}_v5_seed11_attempt1')
resume=one(f'contour_resume_*_{verify_job}_v5_seed11_attempt2')
profile=one(f'contour_profile_*_{profile_job}_v5_seed11_attempt1')
events=[json.loads(s) for s in (profile/'checkpoint_events.jsonl').read_text().splitlines()]
assert len(events)==2 and events[-1]['epoch']==1
seconds=float(events[-1]['metrics']['seconds'])
checkpoint_bytes=max((profile/e['path']).stat().st_size for e in events)
peak_gpu=int(events[-1]['metrics']['max_gpu_allocated_bytes'])
assert math.isfinite(seconds) and seconds>0 and checkpoint_bytes>0 and peak_gpu>0
baseline_keys=set();contour_keys=set()
for run in models.iterdir():
    config_path=run/'config.json'
    if not run.is_dir() or not config_path.is_file() or not (run/'COMPLETE.json').is_file():continue
    config=json.loads(config_path.read_text())
    if config.get('stage') not in ('development','final') or config.get('limit') is not None:continue
    v=config['version']['version']
    key=(config['stage'],v,config['seed'])
    if v in (1,2,3,4):baseline_keys.add(key)
    elif v==5:contour_keys.add(key)
complete_baseline=len(baseline_keys);complete_contour=len(contour_keys)
remaining_baseline_dev=max(0,12-sum(k[0]=='development' for k in baseline_keys))
remaining_baseline_final=max(0,12-sum(k[0]=='final' for k in baseline_keys))
remaining_contour_dev=max(0,3-sum(k[0]=='development' for k in contour_keys))
remaining_contour_final=max(0,3-sum(k[0]=='final' for k in contour_keys))
current=usage(ROOT)
# The existing four-version implementation retains every epoch. Version 5
# retains every development epoch, then final initialization/epochs 4 and 8.
future=(9*(remaining_baseline_dev+remaining_baseline_final+remaining_contour_dev)
        +3*remaining_contour_final)*checkpoint_bytes
reserve=30_000_000_000
projected=current+future+reserve
estimated_run_seconds=seconds*60*8
ready=projected<=LIMIT and estimated_run_seconds<=44*3600
report=dict(ready_for_full_training=ready,smoke_run=str(smoke),resume_run=str(resume),
    profile_run=str(profile),profile_seconds=seconds,peak_gpu_bytes=peak_gpu,
    checkpoint_bytes=checkpoint_bytes,complete_baseline_fits=complete_baseline,
    complete_contour_fits=complete_contour,remaining_baseline_development=remaining_baseline_dev,
    remaining_baseline_final=remaining_baseline_final,
    remaining_contour_development=remaining_contour_dev,
    remaining_contour_final=remaining_contour_final,current_personal_bytes=current,
    projected_future_checkpoint_bytes=future,reserve_bytes=reserve,
    projected_personal_bytes=projected,personal_limit_bytes=LIMIT,
    estimated_eight_epoch_run_seconds=estimated_run_seconds,
    capacity_ok=projected<=LIMIT,runtime_ok=estimated_run_seconds<=44*3600,
    note='No full contour training job is submitted by this readiness check')
path=ROOT/'logs'/f'contour_readiness_{job}.json'
with path.open('x') as stream:json.dump(report,stream,indent=2)
print(json.dumps(report),flush=True)
PY
