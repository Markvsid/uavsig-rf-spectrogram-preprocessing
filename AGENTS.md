# Project artifact retention — explicit user requirement

Never delete any model, model weights, checkpoint, or trained-model export in
this project, locally or on Hellbender. This includes partial/failed-run outputs,
pretrained initialization weights, optimizer/scheduler state, and superseded runs.
Never overwrite an existing artifact with a different model or checkpoint.

Training implementations must use unique run directories and immutable,
uniquely named checkpoint files. `best` and `latest` are metadata references to
retained checkpoints, not files repeatedly overwritten with different weights.
Disable automatic checkpoint pruning, save-limit cleanup, model-stripping
operations that replace originals, and cleanup traps that remove model files.
Resume into a new attempt directory and retain the source checkpoint.

Check available personal storage before and during training. If storage is
insufficient, stop cleanly and report the capacity requirement; never delete
models to make space. The personal Hellbender experiment cap remains 450 GB.
Do not touch group research storage or unrelated experiments.

See MODEL_RETENTION.md for implementation requirements. These instructions
apply to all future work in this repository.
