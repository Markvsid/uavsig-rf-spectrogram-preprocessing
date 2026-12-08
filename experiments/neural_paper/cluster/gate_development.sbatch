#!/bin/bash
#SBATCH --job-name=cs4650_detector_gate
#SBATCH --account=general
#SBATCH --partition=general
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:30:00
#SBATCH --no-requeue
#SBATCH --output=/mnt/pixstor/data/mvsx6x/uavsig_ieco/logs/detector-gate-%j.out
#SBATCH --error=/mnt/pixstor/data/mvsx6x/uavsig_ieco/logs/detector-gate-%j.err
set -euo pipefail
umask 077
IECO_ROOT=/mnt/pixstor/data/mvsx6x/uavsig_ieco
module purge
module load python/3.13.3
unset PYTHONPATH PYTHONHOME PYTHONUSERBASE
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cd "$IECO_ROOT/code_neural_smoke_v1"
: "${SMOKE_JOB_ID:?}" "${VERIFY_JOB_ID:?}" "${PROFILE_JOB_ID:?}"
"$IECO_ROOT/environment/neural_venv/bin/python" - "$IECO_ROOT" "$SLURM_JOB_ID" "$SMOKE_JOB_ID" "$VERIFY_JOB_ID" "$PROFILE_JOB_ID" <<'PY'
import json,math,subprocess,sys
from pathlib import Path
from experiments.ieco.cluster.download import ROOT,LIMIT,usage
root=Path(sys.argv[1]);job=sys.argv[2];smoke_job=sys.argv[3];verify_job=sys.argv[4];profile_job=sys.argv[5]
assert root==ROOT and (root/'EXPERIMENT_SCOPE.txt').is_file()
for version in (1,2,3,4):
    matches=list((root/'models').glob(f'smoke_*_{smoke_job}_v{version}_seed11_attempt1'))
    assert len(matches)==1 and (matches[0]/'COMPLETE.json').is_file()
resumes=list((root/'models').glob(f'smoke_resume_*_{verify_job}_v1_seed11_attempt2'))
assert len(resumes)==1 and (resumes[0]/'COMPLETE.json').is_file()
profiles=list((root/'models').glob(f'profile_*_{profile_job}_v4_seed11_attempt1'))
assert len(profiles)==1,profiles
profile=profiles[0]
assert (profile/'COMPLETE.json').is_file()
events=[json.loads(s) for s in (profile/'checkpoint_events.jsonl').read_text().splitlines()]
assert len(events)==2 and events[-1]['epoch']==1
seconds=events[-1]['metrics']['seconds'];peak=events[-1]['metrics']['max_gpu_allocated_bytes']
checkpoint_bytes=max((profile/e['path']).stat().st_size for e in events)
assert math.isfinite(seconds) and seconds>0 and checkpoint_bytes>0 and peak>0
current=usage(root)
# Both stages: 3 seeds × 4 variants × (initial + 8 epoch checkpoints).
future_checkpoint_bytes=24*9*checkpoint_bytes
reserve_bytes=30_000_000_000 # final-checkpoint second copies and failed attempts
projected=current+future_checkpoint_bytes+reserve_bytes
# Conservative profile scale: full 12,160 train / 3,040 validation versus
# 200 train / 200 validation, allowing for their different computational cost.
estimated_run_seconds=seconds*60*8
report=dict(profile_seconds=seconds,peak_gpu_bytes=peak,checkpoint_bytes=checkpoint_bytes,
    current_personal_bytes=current,future_checkpoint_bytes=future_checkpoint_bytes,
    reserve_bytes=reserve_bytes,projected_personal_bytes=projected,personal_limit_bytes=LIMIT,
    estimated_eight_epoch_run_seconds=estimated_run_seconds,
    max_slurm_seconds=48*3600,profile_job=profile_job,smoke_job=smoke_job,verify_job=verify_job)
report_path=root/'logs'/f'detector_gate_{job}.json'
with report_path.open('x') as stream:json.dump(report,stream,indent=2)
print(json.dumps(report),flush=True)
if projected>LIMIT:
    raise RuntimeError('Full two-stage checkpoint projection exceeds personal 450 GB cap; training not submitted')
if estimated_run_seconds>44*3600:
    raise RuntimeError('Projected eight-epoch run approaches 48-hour Slurm limit; training not submitted')
script=root/'code_neural_smoke_v1/experiments/neural_paper/cluster/development.sbatch'
submitted=subprocess.run(['sbatch','--parsable',str(script)],check=True,text=True,capture_output=True)
launch=dict(development_array_job=submitted.stdout.strip(),gate_job=job,report=str(report_path),script=str(script))
with (root/'logs'/f'detector_launch_{job}.json').open('x') as stream:json.dump(launch,stream,indent=2)
print(json.dumps(launch),flush=True)
PY
