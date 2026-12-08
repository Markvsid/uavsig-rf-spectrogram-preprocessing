# RF Spectrogram Preprocessing for Drone Fingerprinting

CS 4650 Digital Image Processing final project by Mark Sidorov, University of Missouri.

This project benchmarks image preprocessing for detecting radio-frequency bursts and identifying which physical drone transmitted them. A 512-point Hamming STFT converts UAVSig receiver I/Q samples into 512 × 512 spectrograms. The benchmark compares five inputs to a reconstructed, YOLO-inspired detector.

| Input | Preprocessing |
|---|---|
| Unfiltered linear power | Per-window min–max normalization |
| Unfiltered dB | Fixed −140 to −30 dB intensity mapping |
| Gaussian on dB | Anisotropic smoothing with IECO-selected parameters |
| CLAHE on linear power | Local histogram equalization blended with normalized linear power |
| Contour map on dB | Median filter → Otsu threshold → morphological closing → contour tracing |

## Run the visual comparison

From the repository root, use Python 3.12 or later with OpenCV and Matplotlib. The viewer works with the three small spectrogram previews included here.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install opencv-python-headless==4.13.0.92 matplotlib
python -m experiments.neural_paper.show_preprocessing
```

Each preprocessing stage opens in its own window with the three samples side by side. Use `--threshold 176` for a shared manual cutoff or `--save comparison.png` for a PNG export. The OpenCV demo works on rendered image intensities and traces the threshold mask directly. The training implementation uses floating-point spectrograms and applies morphological closing before tracing.

## Results

- [Neural benchmark figures, CSVs, and runnable confusion matrix notebook](Results/Neural%20Benchmark/confusion_matrices/README.md). Each variant used three seeds and the same 16 held-out recordings. Gaussian on dB achieved the highest mean identity accuracy among matched detections at 29.07%. The contour pipeline achieved the highest mean detection precision at 90.63%.
- [OpenCV comparison of three spectrogram examples](Results/Neural%20Benchmark/preprocessing_comparison.png).
- [IECO development sweep and before-and-after figures](Results/IECO/full_sweep_report/REPORT.md). The search used fixed descriptors and capture-disjoint validation to score candidate filters without training a model for every candidate.
- [CLAHE measurements](Results/CLAHE/segment_001/statistics/measurement_report.md) and [cross-capture image comparison](Results/CLAHE/drone_comparison/comparison_report.md).
- [Technical reference](output/pdf/UAVSig_Image_Processing_Technical_Reference.pdf) and [final presentation](DIP_Final_Project_Presentation_Mark_Sidorov.pptx.pptx).

## Data and reproducibility

Download the raw captures from [UCLA Dataverse](https://doi.org/10.25346/S6/LVRRAE). The public repository contains preview PNGs and summarized results. The experiment reports also reference local MAT exports, full search artifacts, and cluster checkpoints used for reproduction.

- [IECO implementation and commands](experiments/ieco/README.md)
- [Detector, splits, and training implementation](experiments/neural_paper/README.md)
- [UAVSig download manifest and Hellbender setup](experiments/ieco/cluster/README.md)

## References

- T. Zhao et al., “Drone RF Signal Detection and Fingerprinting: UAVSig Dataset and Deep Learning Approach,” IEEE MILCOM, 2024. [Paper](https://doi.org/10.1109/MILCOM61039.2024.10773837) · [Dataset](https://doi.org/10.25346/S6/LVRRAE)
- X. Tang et al., “IECO: an improved educational competition optimizer for state-of-the-art engineering optimization,” *Journal of Big Data*, 2025. [Paper](https://doi.org/10.1186/s40537-025-01260-0)
