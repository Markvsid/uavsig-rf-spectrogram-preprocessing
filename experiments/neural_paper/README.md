# UAVSig paper-aligned detector implementation

Current Hellbender jobs, prepared data, measured checks, and next gates are
recorded in [STATUS.md](STATUS.md). The staged final-fit wrapper is
`cluster/final.sbatch`, followed by `cluster/test_evaluate.sbatch`; these are
submitted only after the development comparison has been inspected and the
locked-test protocol is frozen.

An additional median → Otsu → closing → contour input is implemented and documented in
[CONTOUR_PIPELINE_SCOPE.md](CONTOUR_PIPELINE_SCOPE.md). It is planned as a
separately trained fifth model; the queued four-version jobs are unchanged.

Implements the four frozen input variants in `../ieco/config/training_versions.json`.
Figure 1 is reconstructed as a 512×512×1 to 15×15×9 residual detector. It uses
full 512×512 windows, including empty windows, with projected transmission boxes.

**Paper gaps, declared choices:** residual downsampling in the first 3×3 conv of
each block; 1×1 projection skip; same padding; LeakyReLU slope 0.1. Last 2×2
valid conv produces 15×15. The printed loss equation's width/height and
confidence terms are ambiguous; the implementation uses squared residuals and
0.1 no-object confidence weight, with loss normalized by object count. These
choices require smoke validation and are not claimed as published code. No
public author training implementation was found in the checked paper/dataset
sources. Initialization is from scratch unless a verified author checkpoint
is found. No pretrained weights are assumed.

The full detector cache includes all nonoverlapping windows from the 96 personal
one-drone captures. Replicates 00–03 train, 04 validates, 05 remains locked.
The original IECO proxy cache is intentionally separate.

All models and checkpoints are permanent under the root AGENTS.md policy.
No training job should launch until detector data preparation, label collision
checks, GPU smoke test, retention verification and storage estimate pass.

Preparation job 19772942 completed: 18,240 windows from 96 captures, including
15,200 development and 3,040 locked test windows. Four windows have two
annotations whose centers occupy one 15×15 grid cell. The one-object-per-cell
target keeps the larger box deterministically; the full source annotations are
retained in the metadata. This choice is documented because the paper does not
specify collision handling. The current smoke job ID is recorded in STATUS.md.
