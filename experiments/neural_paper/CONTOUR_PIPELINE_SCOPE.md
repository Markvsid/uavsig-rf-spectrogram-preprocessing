# Fifth detector input: median → Otsu → closing → contours

This is a fifth, separately trained and tested input for the same 512×512×1
paper-aligned detector. It uses the existing full-window numeric cache, source
transmission boxes, four drone identities, and capture-disjoint splits. The
four already queued model versions are unchanged. The pipeline has **no CLAHE
stage**.

## Frozen version 5 definition

The machine-readable definition is `config/contour_v1.json`, candidate ID
`ab70999733d41ebc81d565721263eb75711688000f48e338c8678e3bf084695f`.
It starts with the project's existing normalized dB representation, making
unfiltered dB version 2 its closest input-domain reference.

1. Apply a 3×3 median filter with reflected boundaries.
2. Compute Otsu's threshold independently for each full window and make a
   binary foreground mask. A constant window becomes an all-zero mask.
3. Apply 3×3 binary morphological closing (dilation then erosion), padding
   reflectively before closing and cropping back to 512×512.
4. Detect the 0.5 contours of the closed mask with one pixel of zero padding
   so border-crossing shapes are included. Rasterize contour coordinates into
   one 512×512 float32 channel: edges 1, background 0. No minimum contour
   length, area rule, or annotation-derived mask is applied in version 5.

The transform never sees drone IDs or boxes. The model still predicts the
original transmission boxes and identity on its 15×15×9 grid. Empty windows
remain in training and evaluation. Intermediate numeric arrays are for
diagnostics only; the model receives the contour map alone.

## Implemented files and checks

- `contour.py`: the deterministic four-stage transform.
- `dataset.py`: routes version 5 through that transform while retaining the
  existing four-version path. The Hellbender version 5 code lives in a
  separate `code_neural_contour_v1` snapshot; pending four-version jobs keep
  their original `code_neural_smoke_v1` snapshot.
- `test_contour.py`: checks candidate ID, constant and isolated-impulse inputs,
  binary output, orientation/geometry, border contours, and repeatability.
- `contour_diagnostic.py`: exports development-only stage figures and numeric
  statistics. The first run is in `Results/Contour Pipeline/diagnostic_v1/`
  locally and the personal Hellbender `diagnostics/` folder.

The first diagnostic used one labeled and one annotation-empty development
window from each physical drone. Labeled windows yielded 687–1,051 contour
pixels and 1–2 contours. Empty windows yielded 53,580–56,284 contour pixels
and 1,644–1,854 contours. Per-image Otsu can split background noise even
without a labeled transmission. This is a material model risk and must appear
in results. The exact requested pipeline remains the version 5 input; any
future contour-size filter would be a separately named candidate and would
require development-only selection before locked testing.

Across all 15,200 development windows, 15,099 have at least one source box
and 101 are annotation-empty. A small 16-window-per-kind timing check on
Hellbender's login CPU measured about 0.068 seconds per labeled window and
0.213 seconds per empty window for loading plus preprocessing. These timings
are indicative only; the queued GPU profile will measure the actual training
path.

## Matched training and testing

Version 5 uses the same detector, loss, Adam learning rate 1e-4, batch size 1,
eight-epoch budget, no augmentation, and seeds 11/23/37 as the four-version
comparison. Development fits save initialization and every epoch so validation
checkpoint selection has the same eight opportunities. Final fits retain
initialization, epoch 4, and final epoch 8; their fixed epoch-8 weights are
used for testing. This lower final checkpoint cadence preserves training
budget and the tested weights while making the five-version storage projection
fit the personal cap. Development fits use capture folds 00–03 for training and 04 for
validation; final fits use 00–04 and test only on locked fold 05. The primary
comparison is against unfiltered dB version 2, with version 3 as another dB
reference. Keep every initialization, epoch, failed/resumed checkpoint, and
final model under `AGENTS.md` and `MODEL_RETENTION.md`.

Report IoU-0.5 detection precision and recall, conditional drone accuracy,
end-to-end identity macro-F1, per-drone recall, confusion matrices,
capture-level voting, preprocessing/inference latency, GPU-hours, and paired
capture results. Keep the test set locked until model and inference rules are
fixed. Sparse signal contours and dense empty-window contours need explicit
error analysis, especially missed transmissions and false detections.

## Hellbender jobs and capacity

The personal experiment root is `/mnt/pixstor/data/mvsx6x/uavsig_ieco`.
`cluster/contour_smoke.sbatch` checks CUDA, labels, transform output, and a
two-window one-epoch training run. `cluster/contour_verify.sbatch` verifies
checkpoint hashes, rejects reuse of a run directory, and resumes into a new
attempt. `cluster/contour_profile.sbatch` measures 200 training and 200
validation windows. `cluster/contour_readiness.sbatch` estimates the six new
fits together with unfinished four-version fits and the 450 GB personal cap;
it records whether the eight-epoch runs fit the 48-hour limit. The readiness
job does not submit full training.

The development, final, and locked-test Slurm wrappers are staged separately.
Development needs three new fits; final testing needs three more final fits
before test inference. At roughly 1.2–1.3 GB per full checkpoint, the 27
development checkpoints and 9 final checkpoints would retain approximately
43–47 GB, plus smoke/profile outputs and verified final copies. This estimate must be
replaced by the GPU profile's actual file sizes before submission. If the
combined project projection exceeds 450 GB, stop and report the shortage;
never delete existing weights or use group research storage.

An initial conservative count using the model-state projection of
1,253,423,460 bytes per full checkpoint, all 18 planned smoke/verify/profile
checkpoints, 252 planned full-fit checkpoints across all five versions, the
current 68.2 GB personal usage, and a 30 GB reserve totals about **436.6 GB**.
That leaves about **13.4 GB** under the cap. Actual serialization size,
failed-attempt artifacts, and any concurrent personal-storage growth can
reduce that margin; the queued readiness job and the trainer's per-save checks
remain binding.

The fifth full training/test jobs have not been submitted. The current
four-version jobs are untouched.

Once the queued readiness report says `ready_for_full_training: true`, submit
`cluster/contour_development.sbatch` with
`--export=ALL,CONTOUR_READINESS_REPORT=<absolute report path>`. The wrapper
checks that report and the frozen candidate ID before creating a model run.
After all three development fits complete and their validation metrics are
reviewed, submit `cluster/contour_final.sbatch` with
`--dependency=afterok:<development array job ID>` and
`--export=ALL,CONTOUR_DEV_ARRAY_JOB=<development array job ID>`.
After final fits complete and the test protocol is frozen, submit
`cluster/contour_test_evaluate.sbatch` with
`--dependency=afterok:<final array job ID>` and
`--export=ALL,CONTOUR_FINAL_ARRAY_JOB=<final array job ID>`.
