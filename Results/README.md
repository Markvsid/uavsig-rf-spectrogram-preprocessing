# Spectrogram results

- `Reference Spectrograms/controller/` and `Reference Spectrograms/drone/`: original paper-style dB plots and editable MATLAB figures.
- `CLAHE/segment_001/`: first 5.24288 ms of both samples, baseline plus nine CLAHE parameter combinations; see the README and parameter logs inside.
- Original full captures remain in `Sample Data/`.
- Run `show_sample_spectrogram` or `show_drone_spectrogram` for reference plots.
- Run `run_clahe_experiment` for the sweep, or pass a segment number for later segments.

Reproducible processing code is in `run_clahe_experiment.m` and `experiments/clahe/clahe_sweep.py`.

For visual comparison with the reference plots, open `CLAHE/segment_001/db_visualization/controller/comparison.png` and `CLAHE/segment_001/db_visualization/drone/comparison.png`. These contain an additional CLAHE sweep on dB display intensity. The primary linear-power sweep is stored directly in `CLAHE/segment_001/controller/` and `CLAHE/segment_001/drone/`.

Formal measurements for every CLAHE application are in `CLAHE/segment_001/statistics/measurement_report.md`, `all_applications.csv` and `per_transmission.csv`. The sortable Excel workbook is in the project folder at `outputs/clahe_statistics/CLAHE_statistics.xlsx`. Definitions, provenance hashes and comparison charts accompany the statistics.

The additional drone capture `drone_3000_02.mat` has its own matching CLAHE sweep in `CLAHE/drone_3000_02/segment_001/`, with linear results under `drone/` and dB results under `db_visualization/drone/`. Run `run_drone_clahe('drone_3000_02.mat')` in MATLAB to display both.

The two-drone cross-capture comparison is in `CLAHE/drone_comparison/comparison_report.md`, with aligned interior crops, texture statistics for all settings, and a control for CLAHE tile placement.

The IECO side experiment is implemented in `experiments/ieco/` (see its README for commands). `IECO/` contains synthetic engineering searches, an artifact-only audit of the existing drone samples, and optimizer validation against the author MATLAB code. These are not validated drone-identification results.

The [neural benchmark confusion matrices](Neural%20Benchmark/confusion_matrices/README.md) cover all five preprocessing variants on development validation and the held-out test. The figures show pooled counts and row percentages. The CSVs also contain each training seed.
