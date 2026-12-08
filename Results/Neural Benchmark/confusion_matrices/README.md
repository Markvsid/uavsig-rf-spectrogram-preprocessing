# Neural benchmark confusion matrices

These matrices cover all five preprocessing variants and seeds 11, 23, and 37. The three test views use the final epoch 8 checkpoints on the same 16 held-out recordings and 3,040 windows per model. The validation view uses the checkpoint selected by validation identity macro F1 for each development run.

Open the [Jupyter notebook](confusion_matrices.ipynb) to view or regenerate all four figures from the CSVs. The notebook can also plot each seed separately.

| View | Figure | Counts and percentages |
|---|---|---|
| Held-out identity among localized transmissions | [PNG](test_matched_transmissions.png) | [CSV](test_matched_transmissions.csv) |
| Held-out detection and identity, including false alarms and misses | [PNG](test_detection_and_identity.png) | [CSV](test_detection_and_identity.csv) |
| Held-out identity by recording | [PNG](test_recording_identity.png) | [CSV](test_recording_identity.csv) |
| Development validation identity among localized transmissions | [PNG](validation_matched_transmissions.png) | [CSV](validation_matched_transmissions.csv) |

## Reading the matrices

- Rows are actual outcomes and columns are predicted outcomes. The drone identity diagonal contains correct identifications. Each cell in a figure gives its count and its percentage of the actual row.
- Each figure pools counts across seeds. A recording matrix contains 48 votes per variant because three models evaluated each of the same 16 recordings. In each CSV, `seed=all` gives the pooled figure and `seed=11`, `23`, or `37` gives an individual training run.
- A matched transmission has a one-to-one box match at IoU ≥ 0.5. The detection and identity matrix assigns each missed annotation to the **Missed** column and each unmatched predicted box to the **False alarm** row under its predicted drone. Percentages in that row use the total number of false alarms.
- The recording matrix uses the evaluator's confidence-weighted vote across detections in each recording. The **Unknown** column covers recordings with no detections.
- Scores computed from pooled transmission counts weight seeds by their number of detections. The benchmark's reported mean metrics give each seed equal weight.

## Sources and verification

[Run sources](run_sources.csv) identifies the Hellbender evaluation, prediction checksum, final checkpoint, and validation checkpoint for every variant and seed. The [generator](../../../experiments/neural_paper/build_confusion_matrices.py) verifies the exported prediction checksums and checks the reconstructed matrices against the saved confusion counts, detection totals, per-drone F1, and recording accuracy.

The [IECO sweep report](../../IECO/full_sweep_report/REPORT.md) contains the separate [descriptor proxy confusion matrices](../../IECO/full_sweep_report/figures/patch_confusion.png).
