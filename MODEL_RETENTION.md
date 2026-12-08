# Permanent model and weight retention

The project owner requires that no models or weights ever be deleted in this
project. All model artifacts must remain available for future reference. This
policy applies to local files and the project's personal Hellbender storage.

## Required training behavior

- Create a unique run ID containing variant, training seed, timestamp/UUID, and
  attempt. Refuse to overwrite an existing run or checkpoint.
- Retain initialization weights, each saved epoch checkpoint, the selected best
  checkpoint, final weights, model exports, and interrupted/failed run artifacts.
- Save complete resume state: model, optimizer, scheduler, mixed-precision scaler
  if used, RNG states, epoch/step, and data-sampler state where applicable.
- Use immutable names such as `epoch_003_step_001200_<uuid>.pt`. Save atomically
  into an unused destination. Never use an overwrite-prone rolling weight file.
- Point `best` and `latest` JSON manifests at retained artifact paths. Keep an
  append-only event log recording changes to these references.
- Disable framework checkpoint rotation, retention counts, automatic model
  cleanup, and destructive export/optimizer-stripping operations. Audit both
  application code and third-party trainer behavior before launching jobs.
- Resume from an existing checkpoint into a new attempt directory. Preserve
  all source files and record ancestry.
- Record SHA-256 hashes, source/config hashes, package versions, preprocessing
  candidate IDs, split manifests, logs, predictions, and checkpoint locations.
- Validate resume and non-overwrite behavior during the smoke test.

## Capacity and durable copies

Estimate checkpoint bytes × saved epochs × variants × seeds × attempts before
submission, including initialization/export/backup overhead and free headroom.
Account for the existing dataset and results under the 450 GB personal storage
cap. Avoid unnecessary model copies by referencing already retained artifacts.

If projected storage exceeds the cap, reduce the proposed training scope before
starting or request additional storage. Never evict, prune, or delete existing
weights. During a run, stop safely before exhausting the reserved checkpoint
headroom. Inability to save a checkpoint must be reported as a failure.

A checksum manifest verifies integrity but is not a backup. Preserve a verified
second copy of final models when storage permits; choose a backup location before
training. Do not claim archival resilience until that copy has been verified.

## Current implementation status

The neural runner is implemented in `experiments/neural_paper/train.py` with
exclusive checkpoint creation, unique run directories, complete optimizer/RNG
state, append-only checkpoint/reference events, source and data hashes, and
pre-save storage checks. The GPU smoke job must still verify checkpoint
round-trip, resume into a new attempt, and actual checkpoint size before full
training starts. See `experiments/neural_paper/STATUS.md` for the live setup.
