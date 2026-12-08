# IECO preprocessing experiment — full replicate-held-out sweep

**All 18 searches completed successfully. Gaussian smoothing on dB input was the strongest tested family across all three seeds.** Its best development proxy accuracy was **52.10%**, compared with **43.63%** for original unfiltered dB: a **8.48 percentage-point improvement**. CLAHE-dB was second at **47.76%**.

These are training-free development results, not neural-network or locked-test accuracy. This report covers the replicate-held-out study; the optional channel-held-out study was not run.

## Experiment scope

- Six filter families × three IECO seeds (0, 1, 2): **18 searches**.
- Population 12; 18 update iterations across two phases; **240 optimizer calls per search**, or **4,320 total**, plus two reference evaluations per search.
- Four physical drones, four channels, 96 captures from **one acquisition day**.
- **80 development captures / 1,600 windows**, evaluated in five capture-disjoint replicate folds. **16 captures / 320 test windows remain locked**.
- No random-search comparator or neural-model training was performed.
- The completed pilot supplies CLAHE-linear seed 0. Array **19641939** supplies the other 17 runs; every task completed with exit code 0.
- Four CPUs per run, up to two simultaneous runs. The CLAHE shortcut was validated for output equivalence; scoring and search budgets were unchanged.

Proxy accuracy measures correct identity assignment of fixed spectral, texture, and wavelet descriptors from interior spectrogram patches. Correctness is averaged within captures, then across identities and folds. It is **not simply whole-capture classification accuracy**. Descriptor normalization uses reference captures only within each fold.

## Final results across seeds

| Family / input | Seed 0 | Seed 1 | Seed 2 | Mean ± sample SD (percentage points) | Best |
|---|---:|---:|---:|---:|---:|
| Gamma / linear | 37.26% | 37.46% | 37.29% | 37.34 ± 0.11 | 37.46% |
| Log / linear | 35.26% | 35.38% | 35.02% | 35.22 ± 0.18 | 35.38% |
| CLAHE / linear | 37.02% | 39.19% | 37.06% | 37.76 ± 1.24 | 39.19% |
| Gaussian / linear | 38.07% | 38.58% | 37.66% | 38.10 ± 0.46 | 38.58% |
| CLAHE / dB | 45.85% | 43.71% | 47.76% | 45.77 ± 2.03 | 47.76% |
| Gaussian / dB | 50.59% | 51.79% | 52.10% | 51.49 ± 0.80 | 52.10% |

Unfiltered reference scores are identical across all runs: **linear power 36.15%**, **dB 43.63%**. The table reports the best feasible *searched* filter for each seed. In particular, all log-compression results fall below the linear reference; the no-filter reference remains eligible as the recommendation.

![Family scores across all three seeds](figures/family_seed_scores.png)

Seed variation measures variability of the optimization on the **same data**, not uncertainty from independent datasets. These are selected development maxima; no statistical significance or unseen-data improvement is claimed. Gaussian-dB improves on the dB reference in all three seeds, while CLAHE-dB varies more strongly across seeds.

## Best settings and interpretation

**Best Gaussian-dB (seed 2):** time sigma **1.000000 bins**, frequency sigma **0.401221 bins**, blend **1.000000**. This applies the Gaussian filter fully to the normalized dB array, using reflected boundaries. A time bin is 10.24 microseconds and a frequency bin is 97.65625 kHz for the fixed 512-point / 50 MHz STFT; these are local window coordinates, not a claim of continuity across acquisition gaps.

All three Gaussian-dB seeds selected **time sigma = 1**, the upper bound of the current search space. This is evidence to consider a separately declared expanded smoothing experiment; it does **not** prove that 1 is globally optimal. Smoothing may help these fixed descriptors while affecting a future neural model differently.

**Best CLAHE-dB (seed 2):** clip **0.004214509757**, time/frequency tiles **8 × 4**, **256 bins**, blend **0.088366464085** (8.84% CLAHE, remainder original dB).

| Family | Winning seed | Exact parameters |
|---|---:|---|
| Gamma / linear | 1 | `{"domain": "linear", "family": "gamma", "gamma": 0.869313959745879}` |
| Log / linear | 1 | `{"a": 1.270862091895294, "domain": "linear", "family": "log"}` |
| CLAHE / linear | 1 | `{"bins": 1024, "blend": 0.02545773269356607, "clip": 0.00993769040852379, "domain": "linear", "family": "clahe_linear", "frequency_tiles": 4, "time_tiles": 16}` |
| Gaussian / linear | 1 | `{"blend": 0.6209464621844991, "domain": "linear", "family": "gaussian_linear", "sigma_frequency": 0.5394544415966889, "sigma_time": 0.7175819489498065}` |
| CLAHE / dB | 2 | `{"bins": 256, "blend": 0.0883664640847385, "clip": 0.004214509756740363, "domain": "db", "family": "clahe_db", "frequency_tiles": 4, "time_tiles": 8}` |
| Gaussian / dB | 2 | `{"blend": 1.0, "domain": "db", "family": "gaussian_db", "sigma_frequency": 0.4012214005450361, "sigma_time": 1.0}` |

## Original inputs and best filtered images

The examples below use the **same windows** across all columns. Selection was fixed independently of their scores: channel 1, replicate 00, earliest cached eligible segment for each physical drone (segment 001). These are the same examples used in the earlier pilot report, not newly selected attractive examples. All are development data; they do not independently validate the winning filter.

“Original” means the unfiltered input representation derived from cached linear spectrogram power: per-image min–max linear power, or fixed −140 to −30 dB mapped into 0–1. It does not mean raw I/Q data. **All panels use the actual arrays with fixed color limits 0–1**, without a separate visual enhancement. Linear and dB intensities have different meanings despite sharing display limits.

![Original linear and dB inputs alongside the best CLAHE and Gaussian filters](figures/originals_and_best_filters.png)

The signal bursts have similar occupied frequency ranges because channel is held fixed. Visual similarity or smoothness alone does not establish reliable fingerprints. The following figure enlarges the **first eligible interior 64×96 patch** from each sample, using the same patch locations across methods. The three input panels retain fixed 0–1 limits; signed-difference panels have their own symmetric scales. Difference colors must therefore be read using each row's color bar.

![Matched interior patches from original dB, best Gaussian-dB, and best CLAHE-dB](figures/fingerprint_patch_details.png)

MATLAB-readable exports contain original linear/dB arrays, all three illustrated filtered variants, annotation boxes, and exact parameters:

- [drone_1000_00_segment_001_comparison.mat](examples/drone_1000_00_segment_001_comparison.mat)
- [drone_0100_00_segment_001_comparison.mat](examples/drone_0100_00_segment_001_comparison.mat)
- [drone_0010_00_segment_001_comparison.mat](examples/drone_0010_00_segment_001_comparison.mat)
- [drone_0001_00_segment_001_comparison.mat](examples/drone_0001_00_segment_001_comparison.mat)

## Where the improvement occurs

![Fold and per-drone comparisons](figures/folds_and_identities.png)

Best Gaussian-dB changes the five fold scores relative to original dB by **-0.03, +13.13, +15.53, +8.51, +5.24 percentage points**, improving **4/5 folds**. Per-drone recall remains uneven; the overall score should not be treated as uniform performance across identities.

![Pooled patch-level confusion matrices](figures/patch_confusion.png)

These confusion matrices pool descriptor-patch predictions and normalize each true-class row. They give more weight to captures with more patches, unlike the primary capture-balanced proxy. Their diagonals therefore need not average to the reported primary score.

## Search behavior and artifact checks

![Convergence of each family's winning seed](figures/convergence.png)

Curves show best feasible scores at generation checkpoints for the winning seed of each family, selected after the runs. They omit invalid/rejected scores and do not represent a new run or independent evaluation. Cached proposals still count toward each run's fixed 240-call budget.

| Family | Sum of distinct candidates within each run | Feasible candidates |
|---|---:|---:|
| Gamma / linear | 494 | 494 |
| Log / linear | 351 | 351 |
| CLAHE / linear | 572 | 399 |
| Gaussian / linear | 585 | 585 |
| CLAHE / dB | 436 | 225 |
| Gaussian / dB | 564 | 564 |

Distinct counts are summed across seeds, not deduplicated globally. Historical checkpoint replay does not create additional optimizer budget. The best Gaussian-dB result passes all three deterministic guardrails:

| Guardrail | Maximum over development windows | Threshold | Result |
|---|---:|---:|---|
| `saturation_increase` | 0.000000 | 0.020000 | Pass |
| `shift_mae` | 0.000000 | 0.005000 | Pass |
| `weak_loss_increase` | 0.000000 | 0.020000 | Pass |

The checks address shift sensitivity, additional weak-signal loss, and increased saturation. They are useful controls, not a substitute for validating identity generalization.

## Conclusions and next steps

1. **Prioritize Gaussian-dB for downstream confirmation**, with original dB and original linear inputs as fixed references. Keep CLAHE-dB as a different preprocessing finalist.
2. **Do not equate the 52.10% proxy score with neural accuracy.** The intended neural model has not been trained in this experiment.
3. **Treat the Gaussian time-sigma boundary explicitly.** Any broader smoothing range should be declared and evaluated as a new experiment, not silently folded into this completed sweep.
4. **Preserve the locked test set until selection is frozen.** Search repeatedly used the development folds; confirmation must account for selection optimism. Single-day captures do not establish cross-day generalization.
5. This study evaluates IECO-selected preprocessing utility. Without an optimizer comparator, it cannot establish that IECO is superior to random search or another optimizer.

## Files and reproducibility

- [Generation script](build_report.py): rebuilds this report and all six figures from saved artifacts.
- [Example selection and checksums](examples/selection.json): original cached windows are copied into `examples/`; hashes were checked before plotting.
- [Winning candidates and per-run output mapping](selected_results.json).
- `source/<run>/`: full final summary, exact run configuration/source hashes, generation history, and trial log for every run.
- [Original pilot report](../clahe_linear_pilot_report/REPORT.md).
- [CLAHE runtime correction and equivalence validation](../../../experiments/ieco/cluster/SLOW_CLAHE_DIAGNOSIS.md).
- [Sweep submission record](../../../experiments/ieco/cluster/SWEEP_19641939.md).

Remote source root: `/mnt/pixstor/data/mvsx6x/uavsig_ieco/results/`. Existing data and run outputs were retained. Figures are regenerated from real cached data, not screenshots or synthetic images.
