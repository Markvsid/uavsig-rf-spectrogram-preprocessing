# IECO for selecting preprocessing that preserves drone fingerprints

Prepared November 5, 2026. Status: literature review and proposed experiments; IECO has **not** been run on this dataset.

**Identity correction from the publisher's README (cluster setup):** `drone_2000_02.mat` and `drone_3000_02.mat` are both physical drone 1, on channels 2 and 3. Each filename digit is a channel assignment for a particular drone; the nonzero digit's position identifies the drone. Earlier capture comparisons remain useful artifact measurements, but are same-drone/cross-channel comparisons. The Hellbender manifest uses the documented scheme and checks it against the MAT labels. The complete single-drone subset contains 96 files: four drones × four channels × six captures.

## Recommendation

Use IECO to search for a **shared preprocessing pipeline that improves drone-identity prediction on unseen recordings**. Each candidate is a filter configuration, and its most important score comes from training and validating the downstream deep learning model. The desired effect is greater separation between identities together with greater consistency across recordings of the same identity.

The objective is **transmitter fingerprinting**. Cleaner backgrounds, sharper transmission boundaries, higher entropy, or larger differences between two screenshots are insufficient. A filter might improve all of those while removing the small transmitter-specific distortions that the model needs.

My recommended first comparison is:

1. Original normalized linear power and unfiltered dB as reference representations.
2. Smooth, global compression: gamma or parameterized logarithmic compression.
3. Mild CLAHE blended with the original representation, including rectangular tiles and histogram-resolution choices.
4. Conservative directional smoothing or wavelet shrinkage, with an unfiltered path retained.
5. A two-channel representation combining the original power image with a complementary transformed image.

Begin with a small number of independently searched pipeline families. Expand to noise-floor normalization, shift-averaged CLAHE, and alternative STFT representations after the evaluation protocol works. **An unchanged input must remain an eligible winner.**

The central research question is: *Can IECO select preprocessing that improves identity generalization across captures and channels, rather than amplifying acquisition conditions or preprocessing artifacts?*

## 1. What the IECO paper actually proposes

Source: Tang et al., *IECO: an improved educational competition optimizer for state-of-the-art engineering optimization*, Journal of Big Data 12, 200 (2025), DOI [10.1186/s40537-025-01260-0](https://doi.org/10.1186/s40537-025-01260-0). The supplied [local PDF](../s40537-025-01260-0.pdf) is the primary source. Page references below use its printed page numbers.

### Search mechanism

IECO is a population-based, gradient-free **minimizer**. It does not define a filter or learn image features itself. We supply a bounded parameter vector and an objective function; IECO proposes vectors and retains improvements.

ECO, its underlying algorithm, initializes candidates through logistic mapping, ranks their fitness, and cycles through three update rules according to iteration modulo three. Better-ranked candidates act as “schools,” and other candidates move with reference to nearby schools or the best solution. These are recurring stages, not three consecutive blocks of the run. Updates combine nearest-school selection, population or coordinate means, random terms, and Lévy steps. See pp. 7–10.

IECO introduces three modifications (pp. 11–15):

| Mechanism | Meaning | Relevance to our search |
|---|---|---|
| Jumping | The printed update quantizes parts of student movements using `floor(A / JF) * JF`. | Tries to change exploration granularity; it is an optimizer operation, not spectrogram quantization. |
| Exponential/logarithmic adaptation | Changes the movement schedules over the run. | Could help search interacting filter strengths without gradients. |
| “Early stopping” | Runs one search, discards its population, starts a fresh search, then returns the better result. | Offers another starting population within a planned search budget. It does not prevent validation-set overfitting. |

In Eqs. 18–21, with iteration `i` and planned iteration count `M`, the adaptive terms are printed as:

```text
T'  = 1 / (1 + exp(-2 * (i/M - 0.5)))
w'  = 0.1 * ln(2 - T)
P'  = 4 * randn * (1 - T)
JF' = 0.1 * exp(-10 * (i - 1) / M)
```

The text describes substituting the adapted progress variable into the weight and patience schedules. The sigmoid spans approximately 0.269–0.731 over a complete normalized run, rather than approaching 0 and 1. The jump factor starts at 0.1 and decays exponentially. These details matter when implementing the actual schedules.

The restart example allocates two-thirds of the iterations to the first population and one-third to a fresh population. Only the best final result is retained across runs. This is a scheduled restart, not a rule that detects a validation plateau. The UAV path-planning experiment explicitly omits restarting (p. 36), so that experiment does not demonstrate the complete three-component algorithm.

### Evidence and limits

The paper reports classical-function, CEC 2017/2022, engineering-design, SVM-hyperparameter, and path-planning experiments. The SVM examples optimize parameters on DARWIN and Cryotherapy, using 30 repetitions and an 80:20 split (pp. 22–23). This supports investigating IECO as a hyperparameter-search method; it does not establish performance for RF fingerprints, image preprocessing, or deep neural networks.

Two qualifications are particularly relevant:

- The conclusion explicitly limits the experiments to continuous, single-objective, stationary problems (p. 43). Choosing a categorical filter family, searching a variable-length pipeline, or maintaining a Pareto population would be our extension.
- IECO is not uniformly best in the reported results. Table 13 ties its average engineering rank with COLSHADE. The low-dimensional ablation narrative also does not match Table 2's ordering of JECO and ELAECO. We should compare actual search efficiency on our task rather than inherit the paper's broad superiority claims.

An optimizer does not replace cross-validation. It replaces the rule for proposing hyperparameters; a separate evaluation design is still needed to estimate generalization.

### Author-code audit before implementation

I inspected the MATLAB archive in the [authors' repository](https://github.com/junbolian/IECO), at commit `2956f2b523a09b1b7eab2a847492e5956999d6ef`.

- `IECO_sub.m` multiplies movement by a quantized random scalar; the printed equations quantize movement itself. These are different operations.
- The code uses a random-normal multiplier in `w`; Eq. 18 prints a fixed `0.1` multiplier.
- `IECO.m` uses a 2:1 restart split. Each subrun restarts its local iteration counter but retains the original total in schedule denominators.
- Both subruns evaluate an initial population. With population `N` and total update iterations `M`, the wrapper makes `N*(M+2)` objective calls, before caching. Equal iterations therefore need not mean equal evaluation budgets.

Pin the archive, identify whether an experiment follows the released code or printed equations, and instrument objective calls. Do not silently combine them. The repository README's DOI differs from the published PDF; use the PDF's DOI above. These observations are from source inspection, not benchmark execution.

## 2. What our current results imply for fingerprinting

The existing [two-drone comparison](../Results/CLAHE/drone_comparison/comparison_report.md) provides a concrete example of a misleading objective:

| Representation | Between/within capture texture ratio | After frequency-position control |
|---|---:|---:|
| Linear baseline | 1.00 | 1.00 |
| Linear CLAHE, 16×16, clip 0.005 | 1.11 | 1.13 |
| Linear CLAHE, 4×4, clip 0.03 | 1.55 | 1.11 |
| dB baseline | 1.54 | 1.54 |
| dB CLAHE, 8×8, clip 0.005 | 6.70 | 1.29 |

The ratios compare GLCM texture distances between two recordings with distances between two bursts within each recording. They are **not between-identity generalization scores**. The samples occupy channels approximately 9.98 MHz apart. Repositioning the same underlying B image before CLAHE dramatically reduces the apparently strongest separation.

An IECO objective that simply maximizes that original ratio could actively select the artifact. It would be succeeding at the wrong task.

The earlier [measurement report](../Results/CLAHE/segment_001/statistics/measurement_report.md) also found collapse of guarded background values in the tested linear-power CLAHE configuration. Such collapse cannot be counted automatically as successful denoising. Conversely, large background high-frequency gains in dB CLAHE may reflect amplified noise. Both need to be measured alongside identity performance.

The mild linear 16×16 / 0.005 setting remains a useful reference candidate, not an established best fingerprinting filter. Our current two drone recordings cannot distinguish hardware identity from recording-specific effects. More windows from those same files improve coverage of each recording but do not supply independent captures of each drone.

## 3. Define “meaningful feature” operationally

A useful feature should recur across independent recordings of a known transmitter and remain distinguishable from features of other transmitters under comparable acquisition conditions.

Potential cues to investigate include relative spectral shape, stable fine texture, spectral skirts, and repeatable burst-onset or decay behavior. These are hypotheses, not verified fingerprints in these samples. Channel response, signal strength, receiver characteristics, payload, and operating state can also change them.

Several implications follow:

- Do not treat all fine texture as noise. Aggressive smoothing, total variation, or thresholding could erase useful device imperfections.
- Do not assume sharper burst boundaries improve identity recognition. Boundaries can mainly describe packet timing or modulation.
- Carrier offset, amplitude, and spectral shape may contain both transmitter information and acquisition effects. Test their robustness before removing or relying on them.
- Magnitude-power spectrograms discard phase. No image filter can recover the discarded phase information. A future complex-I/Q branch would be a different representation experiment, not a stronger enhancement of the same image.
- Apply the same selected pipeline to every identity. A separate filter selected using each sample's true drone identity would leak the answer into preprocessing.

For this project, the first primary endpoint should be **macro-F1 for known drone identities on held-out captures**, with per-identity recall, confusion matrices, and capture-level accuracy reported alongside it. If the downstream model jointly localizes and identifies transmissions, use class-aware detection AP as an additional end-to-end endpoint: an identity classifier evaluated only on perfect crops does not measure missed detections.

## 4. Candidate preprocessing families

Everything in this section is a proposed experiment. The ranges are starting bounds, not values established by IECO or the current dataset. Keep time and frequency axes explicit: at the current STFT, one time pixel is 10.24 µs and one frequency pixel is 97.65625 kHz.

| Candidate | What IECO could tune | Fingerprinting hypothesis | Main concern |
|---|---|---|---|
| **Global gamma compression** | `gamma` about 0.2–1.5; include 1 | Expose weak spectral structure with a simple monotone mapping and no contextual tile grid. | Strong compression also elevates background. |
| **Parameterized log compression** | `a` about 1–10,000, searched logarithmically, in `log1p(a*u)/log1p(a)` | Smoothly adjust dynamic range between nearly linear and strongly compressed views. | Low-power bins may become disproportionately influential. |
| **Robust scaling / dB clipping** | Upper and lower quantiles, or dynamic range below a specified power reference | Reduce sensitivity to a few very strong values while preserving relative spectral shape. | Per-image scaling can erase power differences or introduce occupancy dependence. |
| **Blended CLAHE** | Clip 0.001–0.03; time/frequency tile counts independently in `{4,8,16}`; blend 0–1; bins `{256,512,1024,2048}` | Reveal local differences while retaining original texture. Rectangular tiles respect unequal axes. | Spatial artifacts, saturation, and internal quantization remain possible. More bins alone may not undo earlier integer conversion. |
| **Shift-averaged CLAHE** | A small fixed offset set and output blend | Average multiple tile alignments to reduce dependence on one grid origin. | Added runtime; averaging can smooth fingerprints. This requires direct invariance testing. |
| **Directional Gaussian smoothing** | Separate time and frequency standard deviations, initially 0–1 pixel, plus blend | Suppress variation in one direction while retaining structure in the other. | Even mild averaging may remove discriminative fluctuations. |
| **Small median filter** | `{1,3,5}` samples per axis and blend | Reduce isolated impulsive corruption. | May remove genuine narrow spectral peaks; use only if impulses are present. |
| **Bilateral / guided smoothing** | Spatial radius and intensity tolerance relative to a noise estimate | Reduce within-region noise while retaining larger boundaries. | Edge preservation does not guarantee preservation of hardware texture. |
| **Wavelet shrinkage** | Wavelet family, 1–3 levels, threshold multiplier 0–2 times a specified noise estimate, blend | Separate coarse structure and fine variation, with controlled retention of detail. | Decimated transforms can be shift-sensitive; threshold assumptions may not fit RF power noise. |
| **Noise-floor subtraction or division** | Low quantile, estimation window, strength, positive denominator floor | Reduce frequency-dependent background or receiver gain differences across captures. | Can remove transmitter spectral shape or mistake persistent transmissions for background. |
| **Local contrast normalization** | Separate axis scales, gain cap, variance floor, blend | Expose relative deviations from a slowly varying envelope. | Can normalize away identity cues and inflate low-variance background. |
| **Mild unsharp / band-pass residual** | Axis scales and residual strength, initially 0–0.5 | Expose repeatable fine structure as an auxiliary channel. | Noise and ringing can masquerade as distinctive texture. |
| **Total variation / non-local means** | Regularization or patch strength, blend | Test whether stronger structured denoising improves cross-capture consistency. | Lower priority: may flatten or synthesize-looking repeated texture relevant to identity. |
| **Multi-resolution STFT** | Window length, window family, hop, and fusion weights | Give the network complementary transient and spectral detail. | Changes physical resolution, geometry, compute, and information support; not a directly comparable filter-only experiment. |
| **Two-channel input** | Which auxiliary transform and its strength | Preserve original power while exposing a complementary view, e.g. `[linear, log]` or `[linear, mild CLAHE]`. | Changes the model's first layer; requires matched architecture controls. |

Gamma, logarithmic adjustment, and CLAHE have documented implementations in [scikit-image exposure](https://scikit-image.org/docs/stable/api/skimage.exposure.html). Bilateral, wavelet, total-variation, non-local-means, and cycle-spinning operations are available in [scikit-image restoration](https://scikit-image.org/docs/stable/api/skimage.restoration.html). These sources establish the operations, **not their effectiveness for drone fingerprinting**.

### Four particularly useful extensions

**Blend instead of replacing.** For a representation `u` and a bounded enhancement `H`, use `v = (1-alpha)*u + alpha*H(u)`. IECO tunes `alpha`, and `alpha=0` recovers the original representation. This is an easy way to test whether only a small amount of enhancement is useful. Blending can retain variation lost in the CLAHE branch, but final export quantization still needs checking.

**Optimize contextual stability.** For shift-averaged CLAHE, shift the image, filter it, undo the shift, and average the results over a fixed offset set. Use a declared padding scheme and compare a valid interior region. This adapts the general cycle-spinning idea to our observed tile issue; it is not a demonstrated cure. Compare offset-averaging cost against simply using a global monotone transform.

**Use a noise estimate without true-label access.** A candidate floor estimator could use low temporal power quantiles independently at each frequency, with smoothing and a positive floor. IECO tunes estimator parameters globally. Ground-truth rectangles may evaluate the output but must not tell the deployed estimator which pixels are background. Estimate failure under high occupancy, interference, and weak transmissions explicitly.

**Separate useful content from nuisance through controlled experiments.** Compare full-frame and deployment-feasible burst-centered representations. Evaluate both packet interiors and onsets/offsets: our previous core crops omit possible transient fingerprints. Channel centering is an ablation, not an automatic requirement, because it can remove frequency-offset information. Keep a full-frame reference and score changes on independent captures.

Hard thresholding, morphological cleanup, and aggressively flattened images are lower-priority fingerprint inputs. They may help a separate detector or mask channel, but a binary transmission silhouette contains little of the fine structure we are trying to preserve.

## 5. How to encode a candidate for IECO

### Start with separate pipeline families

Recommended initial fixed order:

```text
complex I/Q -> fixed STFT -> linear power
           -> representation / scaling
           -> optional mild denoising
           -> optional enhancement with original-image blending
           -> float tensor -> fixed deep learning training procedure
```

Do not initially optimize every filter, order, STFT parameter, and model hyperparameter together. That would make it hard to identify why a candidate wins and consume evaluations on invalid or redundant combinations.

Run separate IECO searches for, for example, gamma, logarithmic compression, blended CLAHE, and wavelet-plus-compression. Give each family a declared budget, then compare all finalists with the same training protocol. A later mixed-family search can encode family choices, but that is an explicitly modified, mixed-variable use of IECO.

For the first CLAHE search, an illustrative vector is:

```text
z = [log_clip, time_tile_choice, frequency_tile_choice,
     histogram_bin_choice, enhancement_blend]
```

The input domain is fixed within a run. For a global-compression run, search one compression parameter and optionally one scaling parameter. Smaller spaces make optimizer comparisons more informative.

### Decode and validate

Keep optimizer coordinates on a comparable scale, such as `[0,1]`, so nearest-candidate distances are not dominated by quantities expressed in large units. This defines our search parameterization and should be reported; IECO is not guaranteed invariant to reparameterization.

- Continuous quantities: map linearly to bounds.
- Positive quantities spanning orders of magnitude: map linearly in log space, then exponentiate.
- Ordered discrete choices: decode into explicitly listed allowed values and evaluate the decoded candidate.
- Unordered categories: prefer separate searches; treating Gaussian, wavelet, and CLAHE as successive numbers invents a distance between methods.
- Inactive options: canonicalize them before hashing, so equivalent pipelines share a cache entry.
- Invalid outputs: return a deterministic rejection penalty, with a reason, rather than NaN or an accidentally favorable score.

Integer choices create plateaus in the objective. Log both attempted proposals and distinct configurations evaluated. Caching is valid only when the data, code, folds, training seeds, and training budget are also identical.

Use one pinned filtering backend. Our current outputs use scikit-image, while MATLAB creates the plots. MATLAB [`adapthisteq`](https://www.mathworks.com/help/images/ref/adapthisteq.html) exposes tile, clip, histogram, and distribution settings, but matching parameter names does not establish numerical equivalence between libraries. Preserve the existing backend for the first comparison.

## 6. Fitness: reward identity generalization

### Primary model-based objective

For preprocessing parameters `theta`, train the same model recipe on transformed training data and evaluate it on transformed, capture-disjoint validation data. The transformed tensors must be used during both training and inference; evaluating a filter only with a model trained on unfiltered inputs answers a different question.

Fix the validation window quota per capture before search so long recordings do not dominate the score. Declare whether predictions are scored per window, per burst, or after capture-level aggregation; keep that choice unchanged across candidates. Report a capture-level result separately from the window-level result.

An interpretable first objective is:

```text
minimize J(theta) = 1 - mean(validation macro-F1 across fixed folds/seeds)
subject to predeclared retention, artifact, and runtime constraints
```

Where enough cross-channel data exist, a stronger objective is:

```text
minimize J_robust(theta)
    = 1 - min_g mean(validation macro-F1 in acquisition stratum g)
```

Strata might be channel or acquisition session, provided each stratum has enough examples and identity coverage. Otherwise the worst-stratum score will be unstable or undefined. Report mean performance too, because improving the worst group can trade against overall performance.

Start with the mean-score objective and a separate cross-channel stress test if the dataset cannot support a reliable worst-group score. Avoid an arbitrary weighted sum of dozens of image metrics. If penalties are needed to make constraints compatible with IECO's scalar interface, normalize them, state the weights in advance, and show how rankings change under reasonable weight choices. A Pareto plot of saved candidates is useful; it does not make the underlying optimizer multi-objective.

### Metrics that explain a result

| Measurement | Role for fingerprinting | What it cannot establish alone |
|---|---|---|
| Held-out macro-F1 and per-identity recall | Primary evidence that the representation supports identity classification | Generalization to acquisition conditions absent from evaluation |
| Cross-capture same-identity vs different-identity embedding distances | Check whether the trained representation clusters by transmitter | Independence if pairs reuse the same recording |
| Verification ROC / EER on identity pairs | Secondary evidence for recognizing matching transmitters | Open-set identity generalization without an identity-disjoint protocol |
| Position-equivariance error | Detect artifacts tied to tile or window position | Invariance to a real RF channel change |
| Weak-burst retention and signal-floor collapse | Detect loss of low-amplitude usable signal | Identification performance |
| Saturation, effective levels, and signal-interior detail loss | Diagnose information discarded by a transform | Which discarded variations are transmitter-specific |
| Background highpass gain | Flag noise amplification | A true SNR improvement or a reason to flatten every background |
| SSIM, entropy, CNR, directional GLCM, edge profiles | Interpret changes and debug candidates | A reliable ranking of fingerprinting filters |

For embedding analysis, use held-out samples from different captures for same-identity pairs. Match or stratify different-identity pairs by channel and SNR where feasible. Fit any feature scaling on training data. Report distributions rather than relying on one between/within ratio with a potentially tiny denominator.

A concrete preprocessing position-control statistic is:

```text
e_shift(theta) = mean over samples/shifts of
    MAE( T_theta(S_delta(x)), S_delta(T_theta(x)) )
```

Compute this on the shared valid interior, using a declared output scale. `S_delta` is a label-preserving image translation. Include multiple time and frequency offsets rather than only the previous -102-bin shift. Also measure identity prediction changes under the same controls. Synthetic shifts diagnose coordinate artifacts; real recordings on different RF channels are still necessary.

### Screening before expensive training

Use cheap measurements to reject broken outputs and shortlist diverse candidates. Do not optimize the existing two-recording texture ratio as the final target. If a descriptor classifier is used for screening, call it a surrogate and verify finalists with the intended deep model; its favored filters may differ from the network's.

A constant image would have excellent shift consistency and no background noise. Therefore those criteria must never stand alone. Include retention/detail checks, and let held-out identity performance determine whether an apparently attractive transformation is useful.

## 7. Data splitting is part of the experiment

First build a manifest containing true transmitter identity, source capture, acquisition session where available, channel, receiver, segment time range, and labels. Verify what the numeric filenames mean instead of assuming they identify different physical transmitters.

For closed-set fingerprinting, each identity must appear in training and evaluation through **different captures**. Splitting by identity would instead test recognition of previously unseen identities and require a different protocol, such as verification.

1. Reserve final test captures before any new optimizer search. If preserving the UAVSig paper's capture-held-out protocol, tune only inside its training portion.
2. Make training/validation folds by capture or broader acquisition session, not random spectrogram windows. Keep overlapping windows, augmented versions, and all transformed versions of a capture together.
3. Fit dataset-level scaling, noise estimates, feature normalization, and any learned preprocessing using training folds only. A deployment-defined per-image operation may operate on its own test image, but must not pool information across the test collection.
4. Use validation for optimizer decisions. Repeatedly choosing the best validation result can itself overfit; use nested grouped evaluation if resources allow, or a separate final selection set and a locked test set.
5. Match channel/receiver conditions across identities where possible. If each drone appears on only one unique channel, identity and channel cannot be disentangled by an optimizer.
6. Evaluate finalists over multiple training seeds. Estimate uncertainty by resampling independent captures or sessions, not treating thousands of correlated pixels/windows as independent observations.

Grouped splitting and nested model selection are established tools for these roles; see [grouped cross-validation](https://scikit-learn.org/stable/modules/cross_validation.html) and [nested versus non-nested evaluation](https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html). The capture-specific design above is our proposed application to UAVSig.

With only the currently examined two drone captures, we can implement the search machinery and quantify artifacts, but we cannot select a validated fingerprinting winner. True multi-capture coverage of each drone is the next data requirement.

The samples already used to design these hypotheses are exploratory development data. They should not subsequently be presented as an untouched final test of the selected method.

## 8. A practical experiment sequence

### Phase A: make the evaluator trustworthy

Reproduce the existing linear/dB baselines and the previous CLAHE settings on float arrays. Use the two-drone tile artifact as a known failure case. Confirm that it is flagged by position sensitivity, rather than rewarded as excellent separation. Add weak-burst and quantization checks. Keep rendered axes, red boxes, text, and color maps out of all model tensors.

### Phase B: compare a compact set of families

After establishing capture-disjoint data, compare:

| Priority | Experiment | Why start here? |
|---|---|---|
| 1 | Linear and dB baselines; gamma; log compression | Cheap, interpretable, no local tile grid. |
| 2 | Original-blended CLAHE; rectangular tiles and bins | Extends existing measurements while directly testing preservation. |
| 3 | Mild directional smoothing or wavelet shrinkage plus a fixed compression | Tests whether reduced within-drone variation outweighs lost texture. |
| 4 | Noise-floor normalization and shift-averaged CLAHE | Addresses acquisition/background and tile sensitivity explicitly. |
| 5 | `[linear, transformed]` channels | Lets the network retain access to the reference representation. |

Hold the architecture, optimizer, augmentation policy, data, folds, and training budget fixed across one-channel candidates. For two-channel input, include `[linear, linear]` as a matched first-layer/channel-count control, alongside `[linear, dB]`. Do not confuse a model-capacity change with a preprocessing gain.

### Phase C: make the optimization affordable and fair

One illustrative pilot per pipeline family is `N=12`, `M=18`, giving 240 objective calls in the released two-run wrapper before cache hits. This is a proposed small budget, not the paper's configuration or a demonstrated sufficient budget. Use several independent search seeds if feasible, and count initialization calls in every algorithm's budget.

Current scope (November 6, 2026): run IECO only; random search and other optimizer comparisons are excluded. Compare selected preprocessing with unfiltered normalized linear-power and dB references. Evaluate multiple IECO seeds and plot best validation score against **actual evaluations and wall-clock time**. These results can support preprocessing utility and stability, but cannot establish that IECO outperforms another search algorithm.

For context, 240 candidates × 3 folds × 2 training seeds is 1,440 training runs for one family and one optimizer seed. Multiplying that by many families and search seeds quickly becomes expensive. Profile one evaluation before setting the budget.

Cache the STFT, use a fixed short training budget for all candidates within a screening run, and fully retrain a small diverse shortlist. Do not mix short-training and full-training scores within one unadjusted IECO fitness history. Higher training budgets constitute a new evaluation stage. Do not sequentially fine-tune one shared network across candidates, because that makes scores depend on evaluation order.

### Phase D: decide whether the result is real

Freeze the final pipeline after validation, retrain with the declared final training protocol, and evaluate on the untouched test captures. Report mean and per-drone performance, cross-channel performance where possible, uncertainty, preprocessing latency, and failure cases. Ablate each selected pipeline stage. If IECO does not beat simpler search at equal cost, report that separately from whether the selected filter improves the model.

## 9. Implementation and recordkeeping proposal

This task produces a design document, not a new training run. A subsequent implementation could use the authors' MATLAB optimizer with a deterministic objective wrapper, while retaining the pinned Python filter implementation and MATLAB visualization workflow.

Suggested organization:

```text
experiments/ieco/
    search_spaces/          # allowed families, parameter bounds, decoding
    manifests/              # identities, captures, fixed folds, exclusions
    objectives/             # model training score and artifact diagnostics
    optimizers/             # pinned IECO integration
Results/IECO/<run_id>/
    run_config.json         # objective, budgets, seeds, backend versions
    trials.jsonl            # every attempt, decoded parameters, outcomes
    metrics/                # per-capture, per-identity, and artifact results
    finalists/              # float tensors, checkpoints, exact parameters
    plots/                  # convergence, comparisons, confusion matrices
    report.md               # selection rationale and held-out findings
```

Record source hashes, fold IDs, optimizer seed, training seed, raw candidate vector, decoded pipeline, cache status, all score components, rejection reason, and runtime. Keep original captures immutable. Store float inputs as the scientific data; screenshots are illustrations.

Before a full search, verify identity decoding, split isolation, candidate determinism under fixed seeds, finite outputs, baseline recovery when blend is zero, consistent transforms at training/inference, and correct accounting of the restart's evaluations. Validate the chosen IECO interpretation on a simple bounded objective before attaching expensive model training.

## 10. Most promising research hypotheses

1. **Global compression may outperform local equalization for fingerprints** because it exposes weak structure without conditioning the transform on burst position relative to a tile grid.
2. **Partial enhancement may outperform full replacement** because the network retains subtle original variations while gaining a more readable auxiliary contrast pattern.
3. **The best denoising strength may be near zero.** Repeatable fine variation can be the desired signal for identity recognition, even when it resembles noise visually.
4. **A two-channel original-plus-transformed input may be more robust than one heavily processed image.** It gives the network alternative representations without claiming to create new physical information.
5. **Optimizing cross-capture identity consistency may select very different filters from optimizing entropy, CNR, or edge contrast.** This is the main hypothesis that the project should test.
6. **IECO's value is empirical search efficiency.** The contribution would be a better validated preprocessing configuration found at a competitive compute cost, not simply attaching a named optimizer to CLAHE.

## Source and provenance notes

- IECO local PDF SHA-256: `adce5afe4596e95c19984a0c4ee0d909b012a895f9e386507f335240ca6dcc7b`.
- Author archive SHA-256: `a46440318b531a82628f3758efaa03ae8101952e96d2f381753962100cde168d`. Downloaded for read-only inspection; source snapshot and extracted paper pages are under `tmp/pdfs/ieco/`.
- Most relevant paper locations: pp. 7–10 (ECO); pp. 11–15, Eqs. 14–21 and Fig. 2 (IECO); pp. 22–23/Table 5 (SVM); pp. 33–36 (engineering comparison and omitted restart); p. 43 (limitations).
- Local evidence: [all-application measurement report](../Results/CLAHE/segment_001/statistics/measurement_report.md), [two-drone comparison](../Results/CLAHE/drone_comparison/comparison_report.md), and [20-setting comparison data](../Results/CLAHE/drone_comparison/setting_comparison.csv).
- All proposed filter ranges, fitness functions, pipeline encodings, budgets, and fingerprinting hypotheses in this document are project-specific recommendations. They are not experiments reported in the IECO paper.
