# Neural comparison preparation status

As of 2026-11-15, the four frozen variants are specified in
`../ieco/config/training_versions.json`: unfiltered linear power, unfiltered
dB, IECO Gaussian-dB, and IECO CLAHE-linear. The paper-aligned detector uses
full 512×512 windows, a 15×15×9 output, and joint detection/identity loss.
Choices not given by the paper are documented in `README.md` and
`../ieco/PAPER_REPRODUCTION_NOTES.md`.

A fifth median → Otsu → closing → contour pipeline is implemented in a
separate code snapshot and documented in `CONTOUR_PIPELINE_SCOPE.md`. The
queued jobs and gate below still cover the original four versions. The fifth
has its own smoke/profile/readiness chain and staged training/test scripts.

The fifth code snapshot is `code_neural_contour_v1`. Local and Hellbender
development-only transform checks passed. The first diagnostic figures and
statistics are in `Results/Contour Pipeline/diagnostic_v1/` locally and
`diagnostics/contour_v1_20261115_run1/` on personal Hellbender storage. One
labeled and one empty window per drone showed 687–1,051 versus 53,580–56,284
contour pixels respectively; this background-noise risk is documented in the
pipeline scope.

Fifth-version jobs **19775928** (GPU smoke), **19775944** (retention/resume),
**19775953** (200+200 window GPU profile), and **19776111** (capacity/runtime
readiness report) are queued in that order. The fifth smoke also depends on
four-version smoke job 19773026 so it does not overtake that validation.
No fifth full-training or locked-test job has been submitted. An earlier
readiness job 19775960 was canceled before it ran so its projection could be
corrected for the final-fit checkpoint schedule.

The fifth development runs retain every epoch; the fifth final fits retain
initialization, epoch 4, and fixed final epoch 8. The original four-version
trainer is unchanged. With the measured model-state size 417,807,820 bytes,
a full model+Adam checkpoint is projected at 1,253,423,460 bytes. The revised
readiness calculation budgets the unfinished four-version fits plus the fifth
fits, smoke/profile artifacts, and a 30 GB reserve under the 450 GB personal
limit. Actual checkpoint sizes and runtime still need the queued GPU profile.

## Data and environment

- Personal Hellbender root: `/mnt/pixstor/data/mvsx6x/uavsig_ieco`.
- Raw input: 96 verified one-drone MAT captures in `raw/`.
- Prepared detector cache: `cache/detector_full_v1/index.json`, 18,240 full
  windows (15,200 development; 3,040 locked test). This includes empty
  windows. `validate_data.py` passed all capture/split/box checks. Four windows
  contain two annotations in one model grid cell; the larger box is used as the
  training target, while both original annotations remain in metadata.
- Development split: capture folds 00–03 training (12,160 windows), fold 04
  validation (3,040 windows). Final fits train folds 00–04. Fold 05 is the
  locked test and has not been loaded for model tuning.
- Python 3.13.3 environment: `environment/neural_venv`. Installed versions are
  pinned in `requirements.lock`.
- Storage used by the project root at this checkpoint: about 64 GB of the
  authorized 450 GB personal cap. The shared filesystem reports 38 TB free;
  the personal 450 GB limit is the binding constraint.

## Code and verification

`prepare.py` creates the numeric full-window cache; `dataset.py` applies the
frozen transforms on demand; `model.py` and `loss.py` define the detector;
`train.py` trains into new run directories with immutable checkpoints;
`metrics.py` calculates validation metrics; `evaluate.py` saves immutable
predictions and paper-matched test metrics. A metadata audit and direct reads
of all four transformed input variants passed. Each sample has input shape
1×512×512 and target shape 15×15×9. A synthetic exact-detection/missed-
detection metric check passed. Twenty-window preprocessing timing was 0.011,
0.012, 0.015, and 0.035 seconds per image for versions 1–4 respectively on a
Hellbender login CPU; this is a small diagnostic, not full training timing.

Checkpoint creation uses exclusive file creation. Initialization and every
epoch save include model, optimizer, RNG states, hashes, and append-only
reference events. Existing run paths are rejected. Resume requires a new
output directory and preserves the source checkpoint. Capacity is checked
before starting and before every save. No pruning/cleanup is implemented.

## GPU smoke and gate

Hellbender Slurm job **19773026** is queued for one A100. It audits the index,
then runs one epoch on two training and two validation windows for each version.
It will create permanent `models/smoke_<timestamp>_19773026_v<variant>_seed11_attempt1`
directories. It requests 8 GB host memory because the A100 nodes had free
GPUs but little unallocated host memory.
At the latest scheduler check, Slurm estimated its start at 2026-11-18 08:30
cluster time; estimates can change. A `sbatch --test-only` request for the
preemptible GPU partition estimated 2026-11-25, so the normal GPU queue was
kept.

Dependent verification job **19773027** runs only after the four smoke runs
complete successfully. It checks checkpoint hashes and round-trip loading,
verifies overwrite refusal, then resumes version 1 into a new permanent
attempt directory while confirming the original checkpoint remains intact.

Dependent profile job **19773028** then runs version 4 (the slowest measured
preprocessing variant) on 200 training and 200 validation windows for one
epoch. Its retained checkpoints and timing provide the per-window GPU and
checkpoint-size measurements needed to size full runs.

Dependent CPU gate job **19773029** checks all prerequisites, projects storage
for 24 eight-epoch fits plus a 30 GB reserve, and scales measured profile time
conservatively against the 48-hour Slurm limit. If both checks pass, it submits
the twelve-run development array from `cluster/development.sbatch` (seeds 11,
23, 37 for each version; one A100 at a time). It records the decision in
`logs/detector_gate_<job>.json` and the submitted job ID in a separate launch
record. If either check fails, it stops without submitting full training.

The first pending chain (19772954, 19773001, 19773009, 19773015) was canceled
before any model artifact was created because its smoke/profile run names did
not include the required seed, timestamp, and attempt identifiers. The corrected
jobs above replace it. No other experiment jobs were touched.

Before full training, inspect the smoke logs for finite losses, input/target
shapes, GPU memory, checkpoint round-trip, immutable output behavior, and a
resume into a distinct attempt directory. Measure elapsed time and actual
checkpoint bytes, then freeze a feasible epoch budget and storage projection
for the proposed three seeds × four development runs plus twelve final fits.
Submit full runs only after these checks pass. Do not open locked test results
until checkpoint selection and evaluation rules are frozen.

The reproducibility caveat remains: architecture, box/loss encoding, optimizer,
and learning rate require declared choices because the paper does not provide
complete executable specifications. Only the unfiltered linear input follows
the paper's equation (4) exactly.

`cluster/final.sbatch` and `cluster/test_evaluate.sbatch` are staged but not
submitted. After development runs finish, their validation-selected checkpoint
references and metrics must be inspected, and the final test protocol frozen.
The final wrapper uses all five development captures for eight epochs per
seed/version; the test wrapper evaluates the fixed final-epoch checkpoint on
the sixth capture and writes immutable predictions plus metrics. The test
captures have not been used for training or checkpoint selection.

The reserved second-copy location for selected final checkpoints is
`/mnt/pixstor/data/mvsx6x/uavsig_ieco/archive/final_selected_v1`. This is
within the same personal filesystem, so it provides a verified extra copy but
does not protect against loss of the filesystem itself. It is included in the
30 GB storage reserve; no copy is claimed until its checksum is verified.
