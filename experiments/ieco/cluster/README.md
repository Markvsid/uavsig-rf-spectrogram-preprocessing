# Hellbender setup

All experiment-owned data, code, dependencies, logs, and results reside under:

```text
/mnt/pixstor/data/mvsx6x/uavsig_ieco
```

This is personal storage, accessible through `~/data/uavsig_ieco`. Nothing in the lab/group research directories is an experiment output. The setup does not cancel, alter, or restart any pre-existing job. All new jobs use the `general` account and CPU `general` partition; production arrays allow only two concurrent tasks by default.

## Data and identities

Pinned source: [UAVSig DOI 10.25346/S6/LVRRAE](https://dataverse.ucla.edu/dataset.xhtml?persistentId=doi:10.25346/S6/LVRRAE), published version **4.0**. `dataverse_metadata.json` preserves the dataset API response; `download_manifest.json` selects exactly 96 single-drone MAT files, totaling **32,173,920,761 bytes**. Publisher documentation is in `dataset_docs/`.

Each filename digit gives the channel of the corresponding physical drone. Thus `2000` and `3000` are both drone 1, while `0100` is drone 2 on channel 1. The preparer verifies this interpretation against every file's zero-based `id` annotations. All four physical identities and all four channels are represented.

Only the selected 32.17 GB raw subset is downloaded, not the approximately 239 GB complete release. Downloads are limited to two concurrent transfers, individually checked against publisher MD5 hashes and sizes. Existing matching files are reused; unexpected existing content causes an error rather than overwrite. Failed download attempts are retained for inspection, not deleted automatically.

The user-authorized ceiling is **450,000,000,000 bytes (450 decimal GB)**. Download planning reserves additional workspace, downloads/preparation check total experiment usage, and search submission requires 10 GB headroom. These are application checks, not a filesystem quota. With the fixed subset and bounded pilot, expected storage is far below the ceiling. Do not enlarge the download manifest or run arbitrary unbounded output jobs without reconsidering the storage budget.

## Prepared datasets

`cache/pilot_v4/` contains 20 eligible, non-overlapping windows spread across each capture, for 1,920 windows in total. Eligibility requires at least one 64×96 annotated interior after a two-pixel guard. It depends on published geometry, not enhancement results.

- `index.json`: five capture-replicate development folds; captures 00–04 are development, 05 is locked test. This gives 1,600 development and 320 test windows.
- `index_smoke.json`: first and last selected windows per capture, for a cheaper engineering validation (160 development, 32 test windows).
- `index_channel_holdout.json`: identical tensors and locked test captures, with four leave-one-channel-out development folds instead of replicate folds.
- `selection_audit.json`: all eligibility counts, selected segment indices, physical identities, channel IDs, and MAT-label checks.

Only the single-drone acquisition day is represented. These are capture-disjoint and optionally channel-disjoint evaluations, **not independent-day/session validation**. The publisher also reports dropped I/Q samples/random gaps; no continuous physical timeline across missing samples is assumed.

Test tensors are prepared but never loaded by the calibration or search evaluator. Splits and selection are fixed before search.

## Environment isolation

Each job clears inherited `PYTHONPATH`, `PYTHONHOME`, and user-base settings after loading the supported Python 3.13.3 module. Dependencies are installed in `environment/venv/`, with pip caches and temporary files inside this experiment. Jobs disable user-site packages and bytecode writes. The prepare job asserts that NumPy, SciPy, and scikit-image load from this virtual environment.

This matters because the login environment contains a lab-specific Python path. The initial setup attempt detected an incompatible inherited SciPy import and failed before downloads. The corrected scripts isolate the environment and do not repair or change that lab installation.

## Setup and preparation

Run from the cluster:

```bash
cd ~/data/uavsig_ieco/code
setup_job=$(sbatch --parsable experiments/ieco/cluster/bootstrap.sbatch)
sbatch --dependency=afterok:"$setup_job" experiments/ieco/cluster/prepare.sbatch
```

Setup installs pinned dependencies, runs unit tests, and verifies all selected downloads. Preparation builds the cache, calibrates guardrails on development-only mild-transform controls, and executes a 32-call real-data IECO smoke run. Preparation resumes per-capture receipts after interruption, but refuses to overwrite a finalized dataset cache. Do not rerun setup/preparation while an instance is already active.

The calibration control family is fixed in advance: baseline, gamma 0.8, a weak Gaussian blend, and a 10% mild-CLAHE blend. For each metric, the bound is `max(predeclared floor, 1.25 * maximum_control_value + 0.001)`, subject to a predeclared hard ceiling. If the envelope exceeds that ceiling, calibration stops for inspection instead of automatically weakening the constraint. Identity retrieval scores are not used to set thresholds. See `calibration.json` and `pilot_config.json` for the resulting evidence and values.

## Launch searches after successful preparation

The current study is IECO-only. Random-search job 19605397_15 was canceled at
the project owner's request. IECO job 19624556 resumes on four CPUs using
its validated `code_clahe_fix_v1` deployment (superseding 19605379_12). Do not submit a duplicate pilot.

For future runs, use the separate IECO-only deployment:

```bash
cd ~/data/uavsig_ieco/code_clahe_fix_v1

# Single CLAHE-linear IECO pilot, seed 0 (only if a new pilot is intended).
sbatch --array=12 experiments/ieco/cluster/search.sbatch

# Full replicate-held-out study: 6 families x 3 IECO seeds = 18 searches.
sbatch experiments/ieco/cluster/search.sbatch

# Optional separate cross-channel study, another 18 searches.
IECO_PROTOCOL=channel sbatch --export=ALL experiments/ieco/cluster/search.sbatch
```

Each task defaults to four CPUs, 16 GB RAM, and up to 24 hours. Up to two
searches run concurrently. No GPU or deep-model training is involved. Each
search performs 240 optimizer calls plus two unfiltered reference evaluations.

Existing task IDs are preserved: `family = task // 6`, `seed = task % 3`.
Only IDs `0-2,6-8,12-14,18-20,24-26,30-32` are allowed; former random-search
slots are rejected. Family order is gamma, log, CLAHE-linear, CLAHE-dB,
Gaussian-linear, Gaussian-dB. Every array job gets its own result directory.

The remaining 17 replicate-held-out searches were submitted as array **19641939**, excluding completed pilot task 12; see [submission record](SWEEP_19641939.md). Do not submit duplicate runs. The optional channel study remains unsubmitted. Success is assessed against unfiltered
linear-power and dB references and across IECO seeds; optimizer superiority
cannot be established without an optimizer comparator.

## Inspect only this experiment

```bash
ls ~/data/uavsig_ieco/logs
du -sh ~/data/uavsig_ieco
cat ~/data/uavsig_ieco/download_complete.json
cat ~/data/uavsig_ieco/results/real_smoke_*/report.md
```

Use the recorded setup/prepare job IDs with `squeue -j JOB_ID` or `sacct -j JOB_ID`. Do not use blanket job-cancellation commands; they would affect unrelated experiments. No cleanup or deletion commands are part of this workflow.

To download reports without copying raw captures back to the laptop:

```bash
scp -r hellbender:/mnt/pixstor/data/mvsx6x/uavsig_ieco/results/REAL_RUN_NAME ./Results/IECO/
```

The general code [README](../README.md) explains shortlist selection, candidate exports, and subsequent deep-model confirmation.

The latest deployment includes an output-preserving shortcut for saturated CLAHE histogram redistribution; see [slow-candidate diagnosis](SLOW_CLAHE_DIAGNOSIS.md) for validation and migration evidence.
