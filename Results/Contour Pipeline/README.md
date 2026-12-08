# Median → Otsu → closing → contours: development diagnostic

Version 5 takes the fixed dB spectrogram, applies a 3×3 median filter, a
per-window Otsu threshold, 3×3 binary closing, and contour detection. It has
no CLAHE stage. The exact implementation and cluster plan are in
`../../experiments/neural_paper/CONTOUR_PIPELINE_SCOPE.md`.

`diagnostic_v1/` contains figures and machine-readable measurements for one
labeled and one annotation-empty **development** window from each drone. Each
figure shows dB input, median, Otsu mask, closed mask, and the one-channel
contour map in that order.

| Physical drone | Labeled contours | Labeled contour pixels | Empty contours | Empty contour pixels |
|---|---:|---:|---:|---:|
| 1 | 2 | 1,051 | 1,854 | 53,834 |
| 2 | 2 | 687 | 1,644 | 56,284 |
| 3 | 1 | 948 | 1,698 | 54,542 |
| 4 | 2 | 880 | 1,745 | 53,580 |

The empty windows are substantially denser because Otsu thresholds each
window's background distribution. This is an observed risk for false
detections, not a trained-model result. Version 5 keeps the requested contour
operation without an extra contour-size filter; training and validation will
measure whether the detector can distinguish signal contours from background.
The full development cache contains 15,099 windows with annotations and 101
without; the table is a small diagnostic sample, not a dataset-wide average.

![Drone 1 labeled and empty stage outputs](diagnostic_v1/drone_1.png)

![Drone 4 labeled and empty stage outputs](diagnostic_v1/drone_4.png)
