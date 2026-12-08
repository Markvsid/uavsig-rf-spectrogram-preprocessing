# Slow CLAHE candidate diagnosis — 2026-11-06

The running job 19605379_12 is computing, not deadlocked. Live Python stacks
and a 10-second, 50-Hz py-spy sample located the bottleneck in scikit-image
0.26.0's `exposure._adapthist.clip_histogram`: 1,790 of 1,841 sampled worker
stacks (97.23%) included this function. This is a stack-sample proportion,
not a precise CPU-time fraction. All four workers were in this routine in
the initial snapshot; the main thread was waiting for window results.

Candidate: `554e7d697df5c2c9d905b47052c636bf40e230b18194cdf341701844bc87dcdf`.
Its clip limit is 0.0012582150476937995, with 8 time tiles, 16 frequency
tiles, and 512 histogram bins. A 512×512 image therefore uses 64×32 tiles,
containing 2,048 pixels. The integer clip count is 2 per bin; total capacity
is only 1,024 counts. Live locals showed 1,024 excess counts remaining,
with the redistribution loop scanning hundreds of bins without progress.
The implementation eventually breaks on no progress, but performs costly
Python/NumPy scans first. This repeats for each tile and image.

Each candidate evaluates 1,600 images. The original transform plus four
shift-control transforms means 8,000 CLAHE calls, approximately 1,024,000
tile histograms for this tile layout. Python-heavy work also limits scaling
with threads; the process lifetime CPU average was about 190%, despite four
allocated CPUs. Resource contention cannot be fully excluded, but stacks
identify a concrete dominant algorithmic cost. The process used approximately
6.4 GiB RAM, below its 16 GiB allocation, with zero process swap.

The earlier benchmark tested midpoint parameters only (clip about 0.00548,
1,024 bins), missing this low-clip, insufficient-capacity regime. Thus its
speedup and extrapolated completion estimates were not representative of
all candidates. Existing candidate logs record completion only, which makes
long evaluations look stalled.

## Potential correction, not deployed

A diagnostic prototype adds an early exit before a redistribution pass when
all bins already meet the clip count. The existing implementation would scan
all bins and exit with exactly the same histogram. The prototype matched the
original on 120 synthetic histograms across 256–2,048 bins, 1,024–4,096 pixels,
five clip counts, and uniform/sparse distributions. For 200 identical sparse
512-bin histograms at clip count 2, local elapsed time was 0.1524 seconds
original versus 0.00141 seconds with this early exit. These are microbenchmark
results, not a measured end-to-end search speedup.

Before deployment, verify full-image and shift-diagnostic equivalence on real
windows, including the slow candidate and representative parameter extremes.
Use a versioned implementation and checkpoint migration if adopted. Do not
change clipping limits, drop shift controls, or reject candidates based on
runtime: those would change the experiment rather than preserve its outputs.
Add per-candidate/window progress logging in a future version.

No production source, candidate score, checkpoint, or job was changed during
this diagnosis. py-spy was installed in the personal experiment's tools
folder. Raw evidence is retained on Hellbender under
`/mnt/pixstor/data/mvsx6x/uavsig_ieco/diagnostics/slow_candidate_554e7d/`
(`stacks.txt`, `profile.txt`).

## Implementation and validation

`preprocessing/fast_clahe.py` retains the original clipping algorithm, adding
only an early exit when every bin is already at or above its limit. The
subsequent original scan would modify nothing and then stop. Private function
copies route our 2-D spectrogram CLAHE through this routine; the installed
scikit-image module is not modified. This is pinned to scikit-image 0.26.0 and
includes its license. Filters, artifact controls, retrieval scoring, and the
search space are unchanged.

All 11 local tests passed, including histogram and image equality against the
original library and verification that the original library remains untouched.
Hellbender validation job 19623989 tests 48 real image/parameter combinations
(four identities, six settings, both domains), including shift diagnostics,
and checks a full 1,600-window cached scientific result. Migration is allowed
only after its `COMPLETE.json` evidence exists.

New frozen source: `code_clahe_fix_v1` under the personal experiment root.
Validation outputs: `results/clahe_fix_validation_v1`.
Resumed run target: `results/replicate_clahe_fix_v1_ieco_seed0`.
The evaluator now logs completed windows approximately every 30 seconds while
collecting ordered results. Runtime does not enter fitness.

Validation job **19623989 completed successfully**: all 11 tests, all 48 real
image/parameter checks, and the full 1,600-window cached result matched exactly.
Real-image transform-plus-diagnostic checks took 28.81 seconds originally versus
4.82 seconds optimized in aggregate (5.98×). For the eight checks using the slow
candidate's clip/tile/bin setting across both domains: 12.89 versus 0.770 seconds
(16.74×). These are subset timings, not full-search speedups.

Stopped only old IECO job 19605379_12 after validation, then copied its stopped
run. Preserved 48 cached results and a checkpoint at 48 optimizer evaluations,
including its RNG state. The original directory remains intact. Replacement
job **19624556** started on node c025 with four CPUs and 16 GB RAM; random search
remains canceled. No scoring rule or optimizer budget was changed.
