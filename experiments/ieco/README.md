# IECO preprocessing experiment

Runnable Python implementation of a **training-free** preprocessing search for drone fingerprinting. MATLAB is available for viewing exported tensors and validating the optimizer port.

For the isolated personal-storage deployment, dataset download, and Slurm commands, see [Hellbender setup](cluster/README.md). Publisher documentation confirms that the previous `drone_2000`/`drone_3000` examples are the same drone on different channels; the cluster manifest correctly identifies all four physical drones.

The [implementation plan](IMPLEMENTATION_PLAN.md) defines the design. The [research review](../../Research/IECO_preprocessing_for_drone_fingerprinting.md) documents the paper and author-code discrepancies. This implementation follows the **released MATLAB code's update behavior**, not a mixture of the printed equations and source code.

## Quick start: synthetic engineering test

Run all commands from the project root. `uv` creates an isolated environment using the pinned dependencies. Choose new output names if these examples already exist.

```bash
uv run --no-project --with-requirements experiments/ieco/requirements.txt \
  python -m experiments.ieco.data.make_demo \
  --output Results/IECO/my_demo_data

uv run --no-project --with-requirements experiments/ieco/requirements.txt \
  python -m experiments.ieco.run_search \
  --dataset Results/IECO/my_demo_data/index.json \
  --output Results/IECO/my_demo_search \
  --family clahe_linear --population 4 --iterations 3 --seed 7
```

This executes 20 optimizer calls, plus two shared baseline evaluations. The synthetic dataset has three artificial identities, three development captures per identity, and separate test captures. Test tensors are never loaded by the search. **Synthetic scores verify the software, not drone fingerprinting performance.**

For the proposed 240-call pilot, omit the population/iteration overrides (`12 * (18 + 2)`). Run IECO with several fixed seeds in separate output folders. Random search is excluded from the current experiment; comparisons retain the unfiltered linear-power and dB references. The full sweep is 18 searches per protocol (six families × three IECO seeds).

Available families: `gamma`, `log`, `clahe_linear`, `clahe_db`, `gaussian_linear`, `gaussian_db`. CLAHE and Gaussian include original-image blending. Each run searches one predefined family; arbitrary filter-order search is not implemented.

## Inside the loop

1. Decode a candidate into filter parameters.
2. Transform cached normalized linear-power or dB tensors.
3. Measure position sensitivity, weak-signal loss, saturation, and other diagnostics.
4. Extract spectral profiles, directional GLCM statistics, and two-level stationary Haar energies from fixed transmission interiors.
5. Fit reference-only robust feature scales and build one prototype per reference capture.
6. Retrieve query identities from independent captures; average success across captures within identity, identities, and folds.
7. Return `1 - retrieval_accuracy`, or a larger penalty for a guardrail violation.

No neural model, SVM, or learned embedding is trained. Identity labels enter evaluation, never filtering. Arrays are floats; annotated screenshots are not input data.

## Prepare actual data

Copy and edit [manifests/current_samples.csv](manifests/current_samples.csv). Its blank identities and `false` flags are intentional: the existing two recordings cannot support cross-capture identity validation. Do not fill in invented identities to bypass the checks.

Each row identifies a source MAT file. Paths are relative to the CSV file:

| Column | Meaning |
|---|---|
| `source_path` | Raw UAVSig MAT or an existing MATLAB-exported `data/input.mat` |
| `capture_id` | Recording identifier; all its windows retain this ID |
| `group_id` | Acquisition-session group; use capture ID if sessions are unavailable and document that limitation |
| `transmitter_id` | Verified physical drone identity, consistent across recordings |
| `identity_verified` | Literal `true` only after verifying the mapping |
| `partition` | `development` or `test` |
| `fold` | Integer development fold; `-1` for test captures |
| `segments` | Semicolon-separated, one-based 5.24288-ms segment indices; an export must match its single segment |

Provide at least two development folds containing every identity and independent test captures for every identity; three development folds are preferred. Group related captures consistently. The loader rejects capture/source/session overlap across partitions or folds. Select windows containing annotations large enough for a 64×96 core after a two-pixel guard. Ineligible windows cause an error rather than silent exclusion. The manifest defines the sample quota; use a fixed, balanced selection across candidates.

```bash
uv run --no-project --with-requirements experiments/ieco/requirements.txt \
  python -m experiments.ieco.data.prepare_cache \
  --manifest experiments/ieco/manifests/my_captures.csv \
  --output Results/IECO/my_capture_cache
```

The raw importer implements the project's 50-MSa/s, symmetric 512-point Hamming, 512-hop, 512-frame STFT. It reads one full MAT at a time, requiring enough RAM for a capture. Source files remain unchanged. Confirm the sampling convention before importing another dataset.

Copy `config/pilot.json`, calibrate guardrails on development data, document the thresholds in `guardrail_note`, and set `guardrails_calibrated` to `true`. Defaults are engineering examples and are blocked for real-data searches. Pass `--config path/to/my_config.json` and the prepared index to `run_search`.

## Audit existing samples without identity claims

```bash
uv run --no-project --with-requirements experiments/ieco/requirements.txt \
  python -m experiments.ieco.audit_samples \
  --inputs Results/CLAHE/segment_001/drone/data/input.mat \
    Results/CLAHE/drone_3000_02/segment_001/drone/data/input.mat \
  --output Results/IECO/my_sample_audit
```

This evaluates baselines and 8×8 / 16×16 CLAHE at clip 0.005 in both domains, saves 12 measurement records, and exports float MATLAB arrays. It checks artifacts only; it does not run identity optimization or validate fingerprints.

## Outputs and resume

- `report.md`, `summary.json`: baseline comparison, best searched candidate, and recommendation including no additional filtering. A tied baseline is preferred.
- `trials.jsonl`: every attempt, parameters, cache hits, scores, and timing.
- `cache/<candidate_hash>.json`: predictions, fold/identity results, descriptor scores, and artifact measurements.
- `generation_history.csv`: convergence and objective-call counts.
- `checkpoint.json`: population, best candidates, phase/iteration, and RNG state.
- `run_config.json`, `provenance.json`: data/code hashes, versions, config, and environment.

Reuse the exact command with `--resume`. Changed data, Python source, dependencies, or configuration reject resume rather than reusing stale fitness. Checkpoints are saved after initialization and each completed generation. A crash inside a generation replays it from the checkpoint, reusing cached evaluations where available; replayed attempts remain in the trial log. Optimizer counts are logical calls, while the log records actual attempts. Do not run two processes against the same output directory.

Runtime is recorded but excluded from scalar fitness: operating-system scheduling noise should not change rankings or cached scores. Apply latency limits during finalist selection after profiling. This is an explicit first-version refinement to the plan.

## Shortlist and export

```bash
uv run --no-project --with-requirements experiments/ieco/requirements.txt \
  python -m experiments.ieco.select_finalists \
  --runs Results/IECO/my_demo_search \
  --output Results/IECO/my_shortlist.json --count 3

uv run --no-project --with-requirements experiments/ieco/requirements.txt \
  python -m experiments.ieco.export_candidate \
  --run Results/IECO/my_demo_search --candidate best \
  --output Results/IECO/my_selected_examples --limit 3
```

Multiple compatible folders can follow `--runs`. The shortlist prefers one feasible candidate per family before filling remaining places by fitness. Inspect per-identity consistency and artifact metrics before deciding which 3–5 pipelines receive full model training. Train both unfiltered reference domains as controls.

`--candidate` accepts `best`, `recommended`, or a candidate hash. Exports contain baseline and transformed float arrays. In MATLAB:

```matlab
addpath('experiments/ieco');
show_ieco_example('Results/IECO/my_selected_examples/example_000.mat');
```

This viewer uses bin/frame coordinates and a common `[0,1]` scale; it is not a reproduction of the paper's physical-axis figure.

## Tests and optimizer provenance

```bash
uv run --no-project --with-requirements experiments/ieco/requirements.txt \
  python -m unittest experiments.ieco.tests.test_core -v
```

Tests cover split leakage, no-op transforms, retrieval aggregation, undefined descriptors, shift controls, call counts, and deterministic checkpoint resume.

Check the port against unmodified author MATLAB code with `python -m experiments.ieco.tests.validate_matlab_reference --help`. Shared random tapes make every proposal comparable despite different default random generators. The first check matched all 66 evaluations across both restart phases to a maximum absolute difference of approximately `3.3e-16`; see `Results/IECO/validation/matlab_reference.json`.

Source: Tang et al., *IECO: an improved educational competition optimizer for state-of-the-art engineering optimization*, DOI `10.1186/s40537-025-01260-0`; author repository commit `2956f2b523a09b1b7eab2a847492e5956999d6ef`. The port simplifies `P*E` algebraically to avoid division by zero and uses NumPy PCG64, preserving the released equations and sequential best-solution updates.

## Current scope

Implemented: cache import, explicit manifests, six filter families, interior descriptors, grouped retrieval, artifact penalties, IECO, checkpoints, reports, shortlist collection, and MATLAB-array exports.

Deferred: transient descriptors, label-permutation automation, richer channel/SNR strata, differential-evolution/grid runners, arbitrary pipeline composition, model confirmation, and formal uncertainty estimates. Feature scaling uses reference-capture medians and excludes dimensions without reference variation; an entirely unusable group invalidates a candidate rather than silently changing group weights.

The next prerequisite for a real identity search is verified multi-capture data for each drone and calibrated development-data guardrails. Synthetic scores and current-sample audits are engineering validation only.

The generic runner retains a legacy random-search option for reproducibility, but it is outside the current study and is not scheduled by the cluster launcher.

CLAHE uses an output-preserving saturated-histogram shortcut pinned to scikit-image 0.26.0. See [diagnosis and validation](cluster/SLOW_CLAHE_DIAGNOSIS.md). Evaluations report window progress without changing fitness or candidate order.
