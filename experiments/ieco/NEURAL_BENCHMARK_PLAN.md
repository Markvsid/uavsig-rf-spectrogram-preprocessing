# Implementing and benchmarking the four neural-model variants

Implementation status: `../neural_paper/STATUS.md`. Eight epochs, batch size
one, Adam at 1e-4, three seeds (11, 23, 37), and no augmentation are the
declared development settings in the staged job array. A measured runtime and
storage gate prevents that array from launching if the budget is infeasible.
The final-fit wrapper is staged and remains unsubmitted until development
results are inspected and the locked-test protocol is frozen.

## Fixed variants

Use `config/training_versions.json` as the exact preprocessing source:

1. Unfiltered normalized linear power.
2. Unfiltered dB mapped into 0–1.
3. IECO-selected Gaussian-dB (seed-2 search winner).
4. IECO-selected CLAHE-linear (seed-1 search winner).

Models are trained separately, with matching architecture and training settings.
CLAHE-dB is excluded. The completed IECO searches are not rerun in this stage.

## 1. Freeze the neural task and implementation

The project owner selected a paper-aligned reproduction. Use the paper's joint
transmission detection, time-frequency localization and physical-drone
identification task, custom YOLO-inspired residual architecture, full single-
channel 512×512 spectrograms, and 15×15×9 prediction grid. Do not substitute
an oracle-crop classifier or the paper's YOLO-Lite comparison baseline.

See [paper reproduction notes](PAPER_REPRODUCTION_NOTES.md) for verified source
settings, data-preparation requirements, matching metrics, and unresolved
implementation details. Initialization and unreported training hyperparameters
must be recovered from author code if available or explicitly documented as
our choices. All four versions must use the same choices.

Preserve float arrays and time/frequency axis conventions. Use the exact frozen
transforms, never screenshot colors. Any channel replication, resizing, scaling,
or normalization must be specified identically across variants. Verify that the
trainer does not silently re-normalize away the input-domain distinction.

## 2. Shared data and splits

Prepare full-window detector data from raw single-drone captures, including legitimate empty windows; the interior-patch-filtered IECO cache is not the full detector dataset. Use one capture-disjoint manifest for all variants. No window, augmentation or
filtered copy of a capture may cross training/validation/test partitions.
Preserve the existing replicate-05 locked test captures (16 captures). The 320 cached test windows were the proxy subset; full-window preparation changes window counts but must not change capture membership or expose test results for tuning.

A practical first comparison uses development replicates 00–03 for training and
04 for validation, with all four identities and channels represented in both.
This split must be frozen before training. All development replicates were used
by IECO, so this validation subset is not independent evidence for the selected
preprocessing. The locked test remains the final independent capture comparison.
No claim of cross-day generalization is supported by the single acquisition day.

Apply transformations consistently during training and inference; keep label
geometry aligned. Do not introduce augmentations that alter physical fingerprint
meaning without an explicit rationale. Use the same augmentation policy and
randomness across paired variant/seed runs.

## 3. Implement a resumable trainer and perform a smoke test

Build a common dataset adapter, training entry point, validation/prediction
exporter, run manifests, and Hellbender GPU Slurm wrapper. Pin dependencies.
Implement the project retention policy before training, not as a cleanup step:
see ../../MODEL_RETENTION.md and ../../AGENTS.md.

Smoke-test each of the four variants on a small development subset: valid
labels/shapes, finite loss, parameter updates, deterministic preprocessing,
checkpoint round-trip, interrupted-run resume, and refusal to overwrite prior
artifacts. Confirm input tensors match exported scientific arrays. Verify the
expected CPU/GPU memory use, epoch time, inference cost and checkpoint size.
Do not use locked test examples for smoke tests or tuning.

## 4. Matched training comparison

Proposed initial budget: three neural training seeds × four versions = **12
development training runs**. After model selection, matching the paper’s five-training-captures/one-test-capture protocol requires **12 additional final fits**, with fixed epoch budgets and no test-driven checkpoint selection. Retain all development and final models. These training seeds are separate from the IECO optimizer seeds.
Freeze architecture, initialization policy, optimizer, learning-rate schedule,
batch size, maximum epochs, augmentation policy, and checkpoint-selection rule.
Choose concrete values after the architecture and smoke profiling are available;
do not invent an execution-time estimate before measuring them.

Use a fixed epoch budget for the first comparison and select checkpoints with
the same validation criterion (primary identity metric: macro-F1). Record both
validation-selected and final epoch references; retain all saved weights. Match
resource allocation and report training wall time/GPU-hours. If tuning is added,
predeclare an equal tuning budget for all four versions.

Existing unrelated GPU jobs remain untouched. Submit only project-scoped jobs
with explicit GPU/memory/time requests and bounded concurrency after setup is
validated. This document alone does not submit jobs.

## 5. Freeze selection and benchmark on locked captures

Before reading test labels/results, freeze all four preprocessing definitions,
model checkpoints, inference/aggregation rules, and metrics. Evaluate the
predeclared four-version comparison consistently across the three seeds; do not
choose another filter or tune thresholds after seeing test outcomes.

Report the paper-matched detection precision/recall at IoU 0.5 and identity accuracy among correctly detected transmissions first. Supplement these with:

- Primary identity macro-F1, plus per-drone recall, confusion matrices and
  accuracy with the unit of prediction explicitly defined.
- Capture-level predictions using a predeclared aggregation rule; also report
  window-level results where relevant. Do not treat correlated windows as
  independent replicates.
- Each seed's result, mean/standard deviation, paired differences between
  filtered and same-domain unfiltered versions, and capture-level uncertainty.
  Any bootstrap must resample captures, preferably stratified by identity, rather
  than individual windows. Interpret the limited capture count cautiously.
- Detection AP/missed-transmission performance if the task includes detection.
- Preprocessing latency, inference latency/throughput, memory, and training cost
  measured on the same hardware and batch sizes with stated timing boundaries.

Benchmark V4 against V1 to isolate CLAHE on linear power, and V3 against V2 to
isolate Gaussian on dB. Compare V1 against V2 for the domain effect. Cross-domain
filtered comparisons change both domain and filter and should be labeled so.

## 6. Retain and document

Every run gets a permanent unique directory with configuration, source identity,
split/preprocessing manifests, logs, all saved checkpoints, predictions and
metrics. Best/latest pointers must not replace weight files. Failed runs and
resume ancestors are retained. Keep a model registry with checksums and artifact
locations, and verify durable copies of final models where capacity allows.

No model, weight, checkpoint or model export may be deleted or overwritten.
Respect the existing 450 GB personal-storage cap; stop/report capacity issues
instead of deleting old artifacts. Final reporting includes original/filtered
examples and paired per-capture results, not only the best headline score.
