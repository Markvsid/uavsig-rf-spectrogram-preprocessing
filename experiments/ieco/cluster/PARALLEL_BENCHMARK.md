# Parallel evaluation benchmark

Implemented optional `run_search --workers N` processing of independent windows
within one candidate. IECO candidate updates remain sequential. Threads share
read-only normalized images, avoiding separate copies of the dataset per worker.
Results are collected in original window order. Worker count is recorded in
provenance but does not alter scientific configuration. Use a new output directory
with this source version: older run checkpoints retain their original source hash.

Validation: all nine local unit tests passed, including exact scientific-result
equality between serial and two-worker evaluations for all six filter families.
Transform timing is excluded from equality checks because it is diagnostic only.
The cluster job repeats these tests before benchmarking.

## Submitted benchmark

Hellbender job **19603623** requests 8 CPUs, 24 GB RAM, and at most one hour.
It was pending immediately after submission. Code is isolated at
`/mnt/pixstor/data/mvsx6x/uavsig_ieco/code_parallel_v1`.
Existing comparison job 19598524 and GPU experiments were left unchanged.

The benchmark uses one fixed development window per capture (80 captures), two
repeats per family at each worker count 1, 2, 4, and 8. All six families use their
normalized parameter midpoint, including nonzero filter blending. Each call
bypasses the candidate cache and includes preprocessing, artifact diagnostics,
descriptors, and retrieval. Exact scientific-output hashes must match across all
worker counts and repeats. Locked test tensors are excluded by the loader.

Results are written incrementally to
`/mnt/pixstor/data/mvsx6x/uavsig_ieco/results/benchmark_19603623/benchmark.json`.
`COMPLETE.json` appears only after all measurements and equivalence checks pass.
Logs are `logs/benchmark-19603623.out` and `.err` under the personal experiment root.

## Interpreting results

Compare median elapsed seconds per family, and speedup relative to one worker.
Also compare worker count times elapsed time: lower latency can cost more CPU-hours.
Thread scaling is not assumed; if it is poor, benchmark processes with shared data
before committing to higher CPU allocations for production searches.

For a provisional full-run estimate, scale subset time by 1600/80 windows and
240 candidate evaluations, then sum six families times three IECO
seeds. Add two baseline evaluations per search. Running both replicate and channel
protocols approximately doubles this workload. This is only a planning estimate:
retrieval scaling, parameter-dependent CLAHE cost, caches, and queue delays require
confirmation on the full development set. Midpoint parameters do not bound worst
case runtime. No full production sweep was submitted by this change.

`launch_search.py` now passes `SLURM_CPUS_PER_TASK` to the evaluator. The existing
search batch script still defaults to the original code directory and one CPU;
use a reviewed versioned batch script pointing at the new code after selecting a
worker count. Do not overwrite the original deployment while comparison jobs run.

## Switch to four workers (2026-11-06)

Benchmark 19603623 completed successfully. CLAHE median subset runtime fell from
7.78 to 4.23 seconds (linear), and 7.82 to 4.37 seconds (dB), with four workers.
Eight workers did not improve CLAHE throughput. All scientific hashes matched.

At the user's request, stopped only comparison tasks 19598524_15 and
19598524_12. After Slurm confirmed they had stopped, copied the original run to
`results/replicate_parallel_v1_clahe_linear_ieco_seed0`; the original is retained.
Preserved all 15 cached results (13 search candidates and two baselines), the
12-evaluation checkpoint, and its RNG state. The partial generation replays
against cache. Only an interrupted, unfinished evaluation needs recomputation.

Migration verified unchanged dataset hash, configuration, dependency versions,
and scientific source files apart from the reviewed evaluator/runner changes.
Original provenance and configuration are retained in the copied run, with a
separate migration record documenting old/new source identities.

Replacement IECO job: **19605379_12**, four CPUs, 16 GB, 24-hour limit.
Before resuming, it must recompute the best feasible cached candidate on all
1,600 development windows and match every scientific result exactly (excluding
elapsed timing). A failed check stops the job before optimizer continuation.
Historical replacement random job (subsequently canceled): **19605397_15**, same resources, dependency
`afterok:19605379`; therefore it starts only after successful IECO completion.
The comparison still has the same 240 evaluations per optimizer, seed, data,
filter family, and guardrails. Other experiments were untouched.

Migration helper scripts are in `cluster/migration/` locally and
`/mnt/pixstor/data/mvsx6x/uavsig_ieco/migration_parallel_v1` remotely, outside the
frozen code deployment. Do not rerun the one-time copy into an existing target.

Full-data migration verification subsequently **passed**: the cached feasible
candidate `53c14dea2b0df75cf8a0ae1f64b62889972102959da3adbe39e826742b287d0a`
matched exactly on all 1,600 windows using four workers. The resumed IECO log
confirmed checkpoint replay and cache reuse (both baselines and the completed
partial-generation candidate). No errors were reported at this check.

## IECO-only scope correction (2026-11-06)

The project owner removed random search. Job 19605397_15 was canceled while
pending; IECO 19605379_12 continues unchanged on four CPUs. The historical
submission record above is retained for audit. There is no follow-on random
search. The planned full sweep is now 18 IECO searches per protocol, or 36
across both protocols. Both unfiltered reference domains remain in scope.
The old combined-runtime estimates no longer apply. Future launch scripts
reject random-search task IDs; the running job's frozen sources are unchanged.
