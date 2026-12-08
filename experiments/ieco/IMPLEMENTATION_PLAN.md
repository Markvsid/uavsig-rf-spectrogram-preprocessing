# IECO preprocessing experiment: implementation plan

Status: implemented; IECO-only scope updated November 6, 2026. A real-data CLAHE-linear pilot is running. Random search is excluded at the project owner’s request; no deep model has been trained in this search.

Implementation update: the first runnable version now exists; see [README.md](README.md) for commands, completed engineering checks, and remaining scope. Synthetic searches and artifact audits are implemented; no real-data identity winner or deep-model result is claimed. Runtime is diagnostic-only in the first version to keep fitness deterministic.

## 1. Objective and fixed constraints

Implement IECO to select a shared preprocessing pipeline that preserves repeatable differences between physical drone transmitters across independent captures.

**No deep learning model will be trained during an IECO generation or candidate evaluation.** Instead, each candidate is scored with inexpensive, fixed fingerprint descriptors and capture-held-out nearest-reference retrieval. Deep learning training is reserved for 3–5 diverse finalists and the reference baselines after the search is complete.

This updates the model-in-the-loop proposal in the [research findings](../../Research/IECO_preprocessing_for_drone_fingerprinting.md). The literature review, author-code discrepancies, and artifact findings there remain relevant; the training-free evaluator below is the implementation target.

There are two distinct success criteria:

- **Search success:** IECO finds feasible preprocessing with improved capture-held-out proxy scores relative to the unfiltered linear-power and dB references, with stability assessed across folds and search seeds. This study does not establish IECO superiority over other optimizers.
- **Project success:** the selected preprocessing improves the intended deep model's identity performance on untouched captures, compared with normalized linear power and dB baselines.

A proxy improvement alone is not a demonstrated improvement in deep learning fingerprinting. Entropy, contrast, sharpness, and the visual difference between two captures are diagnostic measurements, not the main objective.

## 2. Data prerequisites and partitioning

### Capture manifest

Create `manifests/captures.csv` with one row per source recording:

| Field | Purpose |
|---|---|
| `capture_id`, `source_path`, `source_sha256` | Stable provenance |
| `transmitter_id`, `identity_verified` | Physical drone identity; do not infer it from filename alone |
| `session_id`, `receiver_id` | Group related acquisition conditions when known |
| `sample_rate_hz`, `center_frequency_hz` | Physical coordinate interpretation |
| `channel_id`, `operating_state`, `snr_estimate` | Available nuisance-condition metadata; unknown values remain unknown |
| `partition`, `fold_id` | Frozen development/test assignments |

Create a second manifest for windows/bursts: parent capture, sample-index range, transmission annotation, complete/partial-burst flag, and eligibility for interior or transient analysis.

The currently studied `drone_2000_02.mat` and `drone_3000_02.mat` are development examples. Their different channels and recording conditions make them insufficient to establish identity generalization. The controller sample can be retained as a preprocessing stress case but is excluded from the primary drone-identity score.

### Required evaluation mode

For closed-set fingerprinting, reference and query sets contain the same known drone identities through different captures. All windows from a capture remain together. Where multiple recordings share an acquisition session, group at session level if possible.

Target at least four independent capture groups per identity to support three development folds plus a locked test group. This is an operational minimum for the proposed split, not a claim of statistical sufficiency. Prefer more groups and channel coverage shared across identities. If grouping or missing identities prevents valid folds, reduce the fold count explicitly or stop identity scoring; never silently substitute a random-window split.

Use the following partitions:

1. **Development captures:** grouped cross-validation for IECO, comparators, and finalist selection.
2. **Locked test captures:** not accessed by IECO, descriptor design, threshold calibration, or finalist selection.

Every candidate uses the same windows, folds, offsets, and evaluation conditions. Fix a per-capture window/burst quota before search so long captures do not dominate. More windows from an existing recording do not count as new independent recordings.

If identity and channel are perfectly confounded, mark the identity-generalization experiment unsupported. Synthetic channel-position shifts cannot substitute for independent physical recordings across channels.

## 3. Cached signal representation

Reuse the current project's STFT definition for the first experiment:

- 50 MSa/s for the present samples; verify metadata on every imported capture.
- Symmetric Hamming window, length 512; hop 512; 512 time frames.
- Power computed consistently with the existing FFT scaling.
- Arrays have time on rows and frequency on columns.
- One window covers 5.24288 ms, with 10.24 µs time spacing and 97.65625 kHz frequency spacing.

Cache float linear power, coordinates, and annotations once. Derive normalized linear power and the existing dB baseline from that cache. The present dB reference uses clipping to `[-140,-30]` under the project's FFT convention; retain it as a reproducibility baseline, not an asserted calibrated dBm scale.

Use float arrays as evaluator and eventual model inputs. PNGs, color maps, axes, titles, and red annotation rectangles are visualization outputs only.

Apply candidate filters to the full image before extracting descriptor regions. This preserves the contextual behavior of CLAHE and lets the evaluator detect its spatial artifacts. Do not accidentally evaluate crop-local CLAHE while saving full-frame CLAHE for training.

## 4. Initial search spaces

Run separate searches for each family. This avoids imposing an artificial numeric distance between unrelated filter categories and keeps the first implementation interpretable.

| Family | Active parameters | Initial bounds |
|---|---|---|
| Gamma | `gamma` on normalized linear power | 0.2–1.5, with identity at 1 |
| Smooth logarithmic compression | `a` in `log1p(a*u)/log1p(a)` | 1–10,000, log-scaled; linear baseline evaluated separately |
| Blended CLAHE on linear power | Clip, time tiles, frequency tiles, bins, blend | Clip 0.001–0.03 log-scaled; tiles independently `{4,8,16}`; bins `{256,512,1024,2048}`; blend 0–1 |
| Blended CLAHE on dB | Same parameters | Same bounds; separate family and baseline |
| Mild directional Gaussian blend | Time sigma, frequency sigma, blend | Sigma 0–1 pixel per axis; blend 0–1; fixed input domain per run |

For a bounded enhancement `H(u)`, blending means `v=(1-alpha)*u+alpha*H(u)`. Bypass the enhancement entirely when `alpha=0`, ensuring exact recovery of the baseline. Handle zero Gaussian sigma explicitly as no smoothing along that axis.

Use the existing pinned scikit-image filtering semantics, including its CLAHE output rescaling. Do not substitute MATLAB or OpenCV CLAHE without treating the backend as a new experimental condition.

Defer wavelet shrinkage, noise-floor normalization, shift-averaged CLAHE, filter-order search, multi-resolution STFT, and two-channel inputs until the evaluator and first families are validated. Each expansion gets its own declared space and budget. In particular, multi-channel inputs require a separate proxy-fusion definition and model architecture comparison.

### Candidate decoding

IECO operates in a normalized `[0,1]^d` parameter space. Map to physical values linearly or logarithmically as declared. Decode discrete options into equal-width bins, including an explicit rule for the upper endpoint. Clamp invalid proposals before decoding.

Create a canonical parameter dictionary and hash it. Remove irrelevant parameters when blend is zero. Record the original vector and decoded configuration. Cache exact decoded configurations; do not round continuous parameters merely to increase cache hits.

## 5. Fixed fingerprint descriptors

The evaluator must be fixed before optimization, rather than adjusted after seeing which candidate wins. It should represent complementary aspects of the signal and exclude obvious acquisition shortcuts such as absolute channel location and image coordinates.

### Primary interior evaluator

For the first version, extract native-resolution 64×96 time-frequency patches inside annotated transmissions, with a two-pixel boundary guard. This matches the existing comparison's physical support. Use a predetermined patch-selection rule and fixed quota; do not select patches using the candidate's enhanced brightness. Record exclusions when a transmission is too small.

Annotations are allowed to define offline evaluation regions. They do not become inputs to the deployed filter. This evaluator measures fingerprint quality conditional on locating a transmission; it is not an end-to-end detector evaluation.

Extract three fixed descriptor groups:

1. **Spectral shape:** the time-averaged frequency profile, normalized by its sum with a declared numerical floor; include its first differences. This measures relative shape rather than absolute center frequency.
2. **Directional texture:** contrast, homogeneity, energy, and correlation from symmetric 32-level GLCMs at offsets 1, 2, and 4 pixels along each axis. Keep the intensity range and quantization fixed across candidates. Flag constant/degenerate cases rather than hiding undefined correlations.
3. **Multiscale detail:** a fixed two-level stationary wavelet transform, initially Haar, with detail-energy proportions by level and orientation. Fix transform boundaries and normalization. Evaluate valid interiors consistently and record zero-energy cases.

The wavelet transform here is feature extraction, not a candidate denoising stage. None of these descriptors is assumed to be an established hardware fingerprint; their cross-capture behavior is what the experiment tests.

### Secondary transient evaluator

Once enough complete transmissions exist, add a separate evaluator for onset and offset power trajectories with fixed physical support. Do not stretch variable-duration packets into the same time length or impute boundaries for truncated bursts. Report this evaluator separately at first because its eligible sample population differs from the interior evaluator.

Interior-only success can miss useful transmitter transients. Conversely, transient separation may reflect protocol or payload effects. Both need independent-capture verification.

### Feature scaling and group balance

Within each fold and candidate, estimate feature medians and interquartile ranges from reference captures only. Apply those values to query features unchanged. Use a predetermined scale floor and report dimensions with no reference variation.

Normalize each feature group's distance by its active dimension count so a long spectral profile cannot dominate a short texture vector just because it has more entries. Keep equal weights across the three groups for the primary score. Do not tune group weights in the first IECO search.

## 6. Training-free identity retrieval score

Use a deterministic nearest-reference rule with no neural network, learned embedding, SVM, or classifier optimization inside the loop.

For each reference capture and descriptor group, form a component-wise median prototype over that capture's eligible patches. This gives every capture one prototype and limits the influence of unusually numerous or extreme bursts.

For query patch `q`, reference capture `c`, and group `g`, compute:

```text
d_g(q,c) = mean squared difference between scaled feature coordinates
d(q,c)   = mean over the fixed descriptor groups of d_g(q,c)
d(q,k)   = mean of d(q,c) over reference captures belonging to identity k
prediction(q) = identity k with the smallest d(q,k)
```

This is an identity-distance retrieval rule, not a model-training step. Fix tie-breaking deterministically and record the tie rate. Reference prototypes never include the query capture or its acquisition group. Missing required identities or unusable descriptor groups invalidate a fold rather than changing its definition silently.

For each query capture, calculate the fraction of query patches assigned to its correct identity. Average these fractions across captures within each identity, then equally across identities. Finally average over fixed folds. Call the result **capture-balanced identity retrieval accuracy**, `A(theta)`.

This explicit aggregation prevents both capture duration and class frequency from dominating the score. Also retain pooled macro-F1, confusion matrices, per-identity recall, and one prediction per capture obtained by averaging identity distances across its query patches. These are secondary reports; IECO uses the declared primary aggregation consistently.

### Primary fitness and constraints

For valid, admissible candidates:

```text
J(theta) = 1 - A(theta)                 # IECO minimizes
```

Before search, calibrate and freeze guardrail thresholds on development data. Store their values, units, calibration procedure, and rationale in the run configuration. Do not let IECO tune its own acceptance thresholds.

| Guardrail | Measurement |
|---|---|
| Position sensitivity | MAE between filtering a shifted image and shifting its filtered output, on a shared valid interior |
| Weak-signal loss | Low-amplitude signal-bin collapse and signal/background rank changes relative to the same-domain baseline |
| Saturation and quantization | Signal-interior near-ceiling fraction, distinct/effective levels, and fraction collapsed to background values |
| Runtime | Preprocessing time per 512×512 tensor on a fixed environment |

Use several fixed time and frequency offsets and a fixed padding policy. Inspect the current dB 8×8/0.005 CLAHE example as a known high-sensitivity case. Near-zero background variation is not automatically a benefit.

For finite candidates violating a guardrail, return `2 + mean(normalized violations)`, capped below a fixed invalid-output penalty. Return that higher fixed penalty for NaNs, incorrect shapes, missing descriptors, or evaluation failures. Because admissible fitness lies in `[0,1]`, every admissible candidate outranks an inadmissible one. Log rejection reasons and component values.

Do not impose an arbitrary high SSIM requirement: an effective monotone compression can intentionally change SSIM. Entropy, SSIM, CNR, edge contrast, and background highpass gain remain explanatory diagnostics. Report sensitivity to plausible guardrail thresholds before making a strong conclusion.

### Checks against proxy exploitation

Report each descriptor group's retrieval score separately, as well as the combined score. Retain finalists that work across complementary groups rather than only one engineered statistic. Record same-identity and different-identity distance distributions using cross-capture pairs, stratified by shared acquisition conditions where possible.

Also perform a fixed label-permutation sanity check at capture/group level, preserving identity counts. Unexpectedly strong retrieval after permutation should trigger a leakage investigation. The permutation check is a diagnostic, not an additional score IECO optimizes.

## 7. One IECO generation

The candidate evaluator performs only filtering, feature extraction, scaling, prototype construction, and distance calculations. STFT computation and raw-file loading are cached outside the loop.

```text
For each proposed candidate in the generation:
    decode and canonicalize its parameters
    look up the candidate/evaluation cache
    if not cached:
        transform the fixed development spectrograms
        compute artifact guardrails
        extract the fixed fingerprint descriptors
        for each fixed grouped fold:
            fit feature scaling using reference captures only
            construct reference-capture prototypes
            retrieve identities for held-out query captures
        aggregate capture-balanced accuracy
        compute scalar fitness and save diagnostics
    return fitness to IECO
    apply IECO's incumbent/best-solution update

Rank the updated population and save a generation checkpoint.
Continue to the next generation or scheduled restart.
```

Cache hits return the identical previously evaluated fitness. Cache keys include parameters, backend version, source-data hashes, fold manifest, descriptor definition, guardrails, and evaluator version. Changing any of these requires a new evaluation namespace.

## 8. Optimizer implementation choice

Implement a Python port of the **released MATLAB code behavior**, pinned to the author archive reviewed in the research findings. This integrates directly with the existing Python filtering backend and avoids launching a separate runtime for every fitness call.

The port must document that the released jump update and adaptive weight differ from the printed equations. Preserve the released 2:1 subrun split, fresh second population, schedule denominators, boundary handling, ranking, and greedy best tracking. A paper-equation variant may be added later under a different name; do not silently mix interpretations.

Test individual update rules against MATLAB using supplied random draws and controlled populations. Different default random-number generators will not produce matching trajectories from the same seed alone. Log the Python RNG implementation and seed.

Preserve candidate evaluation/update ordering. The released algorithm can update its best solution while processing a population, so evaluating all proposals from a frozen best solution in parallel could change its behavior. Initially parallelize filtering/features over samples within a candidate, not the optimizer's sequential state updates.

The original wrapper evaluates both initial populations. With population `N` and `M` total update iterations, it makes `N*(M+2)` objective calls before caching. Count all calls, actual computations, cache hits, failures, and elapsed time separately.

## 9. Pilot budget and baseline comparisons

Use `N=12`, `M=18` as a small initial configuration: 240 requested objective evaluations, including both initial populations. Use three fixed optimizer seeds for the pilot if profiling supports the cost. These are proposed budgets, not proven sufficient settings.

Start with the two CLAHE families because they extend the existing experiments. Gamma and log compression also get simple grids: a sophisticated optimizer should not receive credit for beating an unnecessarily poor baseline on a one-parameter problem.

Run IECO only. Random search and differential-evolution comparisons are outside this experiment. Keep both unfiltered reference domains and the existing artifact controls. The full planned sweep is six families × three IECO seeds = 18 searches per protocol, or 36 if both replicate-held-out and channel-held-out protocols are run. The CLAHE-linear seed-0 pilot completed all 240 calls. The remaining 17 replicate-held-out IECO searches were submitted as array 19641939, each with 240 candidate calls plus two reference evaluations. The optional channel-held-out study remains unsubmitted.

Report best feasible fitness versus requested calls, distinct computed candidates, and wall time. Quantized spaces can produce many duplicates, so none of those axes alone gives a complete comparison. Record hardware and worker count for each family; use the benchmark-supported parallelism.

Use a separate pilot namespace for runtime profiling and evaluator debugging. Freeze the protocol and IECO budget before inspecting results; do not extend searches merely until they beat the references.

## 10. Finalist selection and deep-model confirmation

The selected downstream comparison contains four versions: unfiltered linear power, unfiltered dB, best Gaussian-dB, and best CLAHE-linear. CLAHE-dB has been removed from the training selection at the project owner’s request. This gives two linear-power inputs and two dB inputs, with one unfiltered reference in each domain. See [training comparison](TRAINING_COMPARISON.md) and [exact configurations](config/training_versions.json). This replaces the earlier open-ended finalist count.

For the shortlist only:

1. Generate transformed float datasets using exactly the evaluated pipelines.
2. Train the intended deep model separately for each finalist and both unfiltered reference domains, with the same architecture, training budget, augmentations, and seeds.
3. Use development validation to choose the final pipeline and training settings.
4. Freeze the choice, retrain under the declared final protocol, and evaluate on locked test captures. Baseline test comparisons are fixed in advance.
5. Report macro-F1, per-drone recall, capture-level performance, confusion matrices, acquisition-condition breakdowns, and capture/session-level uncertainty.

Do not choose another finalist after inspecting test results. If the proxy-selected filters fail to help the deep model, record that outcome: it identifies a mismatch between the handcrafted evaluator and learned fingerprints.

If the downstream task includes detection, add end-to-end class-aware detection evaluation. The annotation-assisted interior retrieval proxy does not measure missed transmissions or localization errors.

## 11. Files to implement

```text
experiments/ieco/
    README.md
    IMPLEMENTATION_PLAN.md
    config/
        pilot.yaml                 # budgets, seeds, protocol, fixed guardrails
    search_spaces/
        families.py                # bounds, decoding, canonical parameters
    manifests/
        captures.csv
        windows.csv
        folds.json
    data/
        prepare_cache.py           # validated STFT/window cache builder
    preprocessing/
        transforms.py              # pure deterministic tensor transforms
    features/
        descriptors.py             # fixed groups and degeneracy diagnostics
    objectives/
        retrieval.py               # fold scaling, prototypes, predictions
        diagnostics.py             # retention and position controls
        evaluate.py                # cache-aware scalar fitness wrapper
    optimizers/
        ieco.py                    # documented author-code port
    run_search.py                  # orchestration, checkpoints, resume
    select_finalists.py
    report.py
    tests/
        ...

Results/IECO/<run_id>/
    run_config.json
    provenance.json
    trials.jsonl
    generation_history.csv
    checkpoints/
    metrics/                       # fold/capture/identity/group results
    finalists/                     # exact configs and representative float arrays
    plots/                         # comparisons, convergence, artifact controls
    report.md
```

The filenames above are planned modules, not existing implementations. Keep large STFT caches in a separately configured cache directory under `Results/IECO/cache/`, keyed by data and extraction hashes. Do not duplicate source captures or save every candidate's entire transformed dataset. Preserve scalar/feature diagnostics for all candidates and representative images plus exact configurations for finalists.

Persist the optimizer population, fitnesses, best solution, subrun/iteration position, RNG state, and cache namespace so an interrupted run can resume reproducibly. Append trial records before announcing an evaluation complete. Save new snapshots atomically so a partial write cannot replace a valid checkpoint.

## 12. Validation and completion criteria

Before any scored search, verify:

- Capture/session groups are disjoint between reference and query sets; every scored identity has valid support.
- Identity labels never affect the deployed transform or candidate-specific crop selection.
- Repeated candidate evaluation is deterministic and cache invalidation works.
- Zero blend and identity gamma reproduce their baselines exactly within declared numerical precision.
- Arrays remain finite, correctly oriented, correctly sized, and free of rendered annotations.
- Scaling uses reference data only; a synthetic query perturbation cannot change reference scaling or prototypes.
- Capture/identity aggregation matches a small hand-computable example; ties and missing classes are explicit.
- Constant images and invalid candidates cannot obtain favorable fitness through missing values or guardrail shortcuts.
- Position controls flag the known CLAHE failure example, and unfiltered pointwise baselines behave consistently on valid interiors.
- IECO update equations, restart behavior, evaluation counts, and resume behavior match the chosen implementation contract.

Milestones:

| Milestone | Deliverable | Exit condition |
|---|---|---|
| A: data audit | Manifests and fixed folds | Verified identities and sufficient independent capture groups; otherwise artifact-only mode |
| B: evaluator | Baseline retrieval and diagnostic report | Leakage checks pass and metrics are interpretable |
| C: optimizer | Validated IECO port | Deterministic replay, correct call counts, resumable runs |
| D: pilot | IECO searches, reference baselines, and candidate archive | No model training in the loop; all results traceable |
| E: shortlist | 3–5 configurations and transformed examples | Feasible, diverse candidates chosen using development data only |
| F: model confirmation | Final baseline-versus-filter report | Locked-test identity results reported without post-test selection |

If the available data cannot support Milestone A, implement and exercise B–C using explicit synthetic tests and the existing samples for artifact checks. Label their output **engineering validation only**. Do not report those results as successful drone fingerprint identification.

## References within the project

- [IECO research review and source-code audit](../../Research/IECO_preprocessing_for_drone_fingerprinting.md)
- [Two-drone comparison and position-control findings](../../Results/CLAHE/drone_comparison/comparison_report.md)
- [Current CLAHE implementation](../clahe/clahe_sweep.py)
- [Existing image-processing measurement definitions](../../Results/CLAHE/segment_001/statistics/measurement_report.md)
