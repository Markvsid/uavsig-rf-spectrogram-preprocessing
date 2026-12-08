# Four-version neural training comparison

The project also plans a separately trained fifth input pipeline (median →
Otsu → closing → contours). Its implementation and capacity gate are
documented in [the contour pipeline document](../neural_paper/CONTOUR_PIPELINE_SCOPE.md).
The four definitions and already queued four-version jobs remain frozen.

The selected comparison contains **four separate input versions**, each used to
train the same intended neural architecture. These are not channels concatenated
into a single model. The selected inputs comprise two linear-power versions and two dB versions.
CLAHE-dB is excluded from downstream training; its completed search results
remain available in the experiment report. The dB pair consists of an unfiltered
reference and Gaussian-filtered dB.

| Version | Input | Development proxy accuracy |
|---|---|---:|
| 1 | Unfiltered linear | 36.15% |
| 2 | Unfiltered db | 43.63% |
| 3 | gaussian_db | 52.10% |
| 4 | clahe_linear | 39.19% |

[Machine-readable exact parameters and candidate IDs](config/training_versions.json)

Version 4 uses CLAHE on per-image min–max normalized linear power, with clip
limit 0.00993769040852379, 16 time tiles × 4 frequency tiles, 1,024 histogram
bins, and blend 0.02545773269356607. Its output is approximately 2.55% CLAHE
and 97.45% original linear input. This is the seed-1 winner of the full sweep,
not the earlier seed-0 pilot winner.

Keep architecture, capture-level data partitions, training budget, augmentation
policy and training seeds matched across versions. Use the recorded float
preprocessing arrays, not plotted PNG colors or display scaling. Apply the same
validated transform implementation and axis conventions used by the search.
IECO seeds identify optimizer runs; neural training seeds are a separate choice
and must be fixed before comparing models.

Compare development validation first, freeze preprocessing/model choices, then
perform the predeclared comparison on locked test captures. Report macro-F1,
per-drone recall, confusion matrices, and variation across training seeds.
The proxy scores above are selection evidence, not expected neural accuracy.

The CLAHE-linear version tests whether the strongest linear-power filter helps the
neural model even though dB-based pipelines scored higher on the fixed proxy.
Do not change finalists after viewing locked-test results.

The implementation and frozen seed set are in `../neural_paper/`. The GPU smoke,
retention verification, and runtime profile are queued on Hellbender. A CPU
gate will submit the twelve-run development array only if those jobs pass and
the measured time/storage projection fits the limits. See
`../neural_paper/STATUS.md` for job IDs and current execution state.

## Implementation and retention

See [neural benchmark implementation plan](NEURAL_BENCHMARK_PLAN.md). All models, weights and checkpoints must be retained permanently; see [project retention policy](../../MODEL_RETENTION.md). No cleanup or overwriting of model artifacts is permitted.

## Paper alignment

The selected task is joint transmission detection/localization and drone identification using the paper’s custom YOLO-inspired model and full 512×512×1 inputs. See [verified paper settings and unresolved details](PAPER_REPRODUCTION_NOTES.md). All four versions share this model; preprocessing remains the experimental variable.
