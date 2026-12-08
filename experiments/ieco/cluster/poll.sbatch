#!/bin/bash
#SBATCH --job-name=cs4650_ieco_poll
#SBATCH --account=general
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=00:05:00
#SBATCH --output=/mnt/pixstor/data/mvsx6x/uavsig_ieco/logs/poll-%j.out
#SBATCH --error=/mnt/pixstor/data/mvsx6x/uavsig_ieco/logs/poll-%j.err
set -euo pipefail
umask 077
IECO_ROOT=/mnt/pixstor/data/mvsx6x/uavsig_ieco
module purge
module load python/3.13.3
unset PYTHONPATH PYTHONHOME PYTHONUSERBASE
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
cd "$IECO_ROOT/code"
mkdir -p "$IECO_ROOT/polling"
date -u +%FT%TZ
"$IECO_ROOT/environment/venv/bin/python" -m experiments.ieco.cluster.status > "$IECO_ROOT/polling/status-$SLURM_JOB_ID.json"
cat "$IECO_ROOT/polling/status-$SLURM_JOB_ID.json"
if [ -f "$IECO_ROOT/READY.txt" ]; then
    date -u +%FT%TZ > "$IECO_ROOT/polling/completed.txt"
    echo 'Preparation completed; polling stopped.'
    exit 0
fi
IECO_PREP_STATE=$(sacct -j 19579381 -n -X -o State | head -1 | tr -d ' ')
case "$IECO_PREP_STATE" in
    FAILED*|CANCELLED*|TIMEOUT*|OUT_OF_MEMORY*|NODE_FAIL*|COMPLETED*)
        printf 'Preparation ended without READY.txt: %s\n' "$IECO_PREP_STATE" > "$IECO_ROOT/polling/attention_required.txt"
        cat "$IECO_ROOT/polling/attention_required.txt"
        exit 0
        ;;
esac
IECO_SETUP_STATE=$(sacct -j 19578960 -n -X -o State | head -1 | tr -d ' ')
case "$IECO_SETUP_STATE" in
    FAILED*|CANCELLED*|TIMEOUT*|OUT_OF_MEMORY*|NODE_FAIL*)
        printf 'Download/setup failed: %s\n' "$IECO_SETUP_STATE" > "$IECO_ROOT/polling/attention_required.txt"
        exit 0
        ;;
esac
sbatch --parsable --begin=now+30minutes experiments/ieco/cluster/poll.sbatch > "$IECO_ROOT/polling/next_job.txt"
printf 'Next poll job: '
cat "$IECO_ROOT/polling/next_job.txt"
