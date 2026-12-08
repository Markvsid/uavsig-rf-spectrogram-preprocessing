# Project-specific CLAHE measurements

Coverage: all 36 existing filter applications plus four baselines. Source data: the first 5.24288 ms of each capture. Measurements use float arrays, not screenshots. Every transmission has its own measurements in per_transmission.csv.

The tables contain direct image measurements. SSIM and GLCM descriptors are computed using scikit-image; detection and boundary measurements use the original annotations. No clean signal or multiple transmitter identities are available, so neither physical SNR improvement nor fingerprint classification accuracy is inferred.

Signal masks exclude a two-pixel box boundary. Background excludes a five-pixel guard around every box. SSIM uses only complete 7x7 windows inside boxes. Boundary contrasts use two-pixel strips, exclude other labeled transmissions outside the box, and skip image-truncated sides. GLCM uses 32 fixed intensity levels and separate adjacent time/frequency pairs; pairs crossing ROI edges are excluded. Entropy uses 256 fixed bins.

## Measured results for every application

CNR gain, boundary gain and background fine-variation gain are relative to the matching unprocessed baseline. TPR is signal-pixel recall at an annotation-calibrated threshold with background false-positive rate <=1%; this is not trained-detector recall. SSIM is change relative to the input, not comparison to a clean target.

### controller, linear input

| Setting | CNR gain | TPR at <=1% FPR | Frequency-edge gain | Signal SSIM | Signal entropy (bits) | Background highpass gain |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 6.4671 | 1.0000 |
| 04x04 / 0.005 | 1.0422 | 0.9928 | 1.1974 | 0.9653 | 6.4239 | 0.3818 |
| 04x04 / 0.010 | 1.0031 | 0.9928 | 0.9780 | 0.9999 | 6.4913 | 0.3204 |
| 04x04 / 0.030 | 1.0035 | 0.9928 | 0.9781 | 0.9999 | 6.4747 | 0.3228 |
| 08x08 / 0.005 | 1.0391 | 0.9928 | 1.1826 | 0.9690 | 6.4239 | 0.3771 |
| 08x08 / 0.010 | 1.0638 | 0.9928 | 1.0760 | 0.9953 | 6.5202 | 0.3932 |
| 08x08 / 0.030 | 1.0657 | 0.9928 | 1.0770 | 0.9957 | 6.5339 | 0.3897 |
| 16x16 / 0.005 | 1.0535 | 0.9928 | 1.1668 | 0.9767 | 6.4759 | 0.3771 |
| 16x16 / 0.010 | 1.1990 | 0.9928 | 1.3872 | 0.9555 | 6.6965 | 0.6760 |
| 16x16 / 0.030 | 1.1981 | 0.9928 | 1.4070 | 0.9501 | 6.6952 | 0.6257 |

### drone, linear input

| Setting | CNR gain | TPR at <=1% FPR | Frequency-edge gain | Signal SSIM | Signal entropy (bits) | Background highpass gain |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 1.0000 | 0.9997 | 1.0000 | 1.0000 | 6.1889 | 1.0000 |
| 04x04 / 0.005 | 0.9825 | 0.9647 | 1.1713 | 0.9560 | 6.1657 | 0.0004 |
| 04x04 / 0.010 | 1.1660 | 0.9647 | 1.8051 | 0.6801 | 7.0829 | 0.0006 |
| 04x04 / 0.030 | 1.5272 | 0.9647 | 3.4666 | 0.4039 | 7.5600 | 0.0015 |
| 08x08 / 0.005 | 0.9824 | 0.9647 | 1.1567 | 0.9609 | 6.1661 | 0.0004 |
| 08x08 / 0.010 | 1.1799 | 0.9647 | 1.9205 | 0.6325 | 6.8454 | 0.0006 |
| 08x08 / 0.030 | 1.5502 | 0.9647 | 3.8095 | 0.3386 | 7.6641 | 0.0014 |
| 16x16 / 0.005 | 1.0025 | 0.9647 | 1.1628 | 0.9636 | 6.1984 | 0.0004 |
| 16x16 / 0.010 | 1.1733 | 0.9647 | 2.0489 | 0.6167 | 6.7597 | 0.0006 |
| 16x16 / 0.030 | 1.5259 | 0.9647 | 3.8427 | 0.2880 | 7.7354 | 0.0532 |

### controller, db input

| Setting | CNR gain | TPR at <=1% FPR | Frequency-edge gain | Signal SSIM | Signal entropy (bits) | Background highpass gain |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 5.0796 | 1.0000 |
| 04x04 / 0.005 | 0.9371 | 1.0000 | 0.9137 | 0.4198 | 0.0692 | 1.2526 |
| 04x04 / 0.010 | 0.5201 | 1.0000 | 0.6239 | 0.9158 | 4.4553 | 2.3281 |
| 04x04 / 0.030 | 0.2463 | 1.0000 | 0.1057 | 0.4012 | 1.7174 | 5.1901 |
| 08x08 / 0.005 | 0.8033 | 1.0000 | 0.9587 | 0.9216 | 4.5655 | 1.2367 |
| 08x08 / 0.010 | 0.5226 | 1.0000 | 0.6699 | 0.9439 | 4.5749 | 2.2863 |
| 08x08 / 0.030 | 0.2401 | 0.8913 | 0.2004 | 0.6380 | 3.5546 | 5.1659 |
| 16x16 / 0.005 | 0.8308 | 1.0000 | 1.0105 | 0.9945 | 4.8861 | 1.2275 |
| 16x16 / 0.010 | 0.4648 | 1.0000 | 0.7520 | 0.9618 | 5.1874 | 2.2816 |
| 16x16 / 0.030 | 0.2157 | 0.3768 | 0.4067 | 0.9017 | 5.1746 | 5.0757 |

### drone, db input

| Setting | CNR gain | TPR at <=1% FPR | Frequency-edge gain | Signal SSIM | Signal entropy (bits) | Background highpass gain |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 1.0000 | 0.9997 | 1.0000 | 1.0000 | 5.5941 | 1.0000 |
| 04x04 / 0.005 | 0.6787 | 0.9952 | 1.0970 | 0.9913 | 5.6565 | 1.2498 |
| 04x04 / 0.010 | 0.3994 | 0.8857 | 0.9332 | 0.8159 | 6.5850 | 2.2172 |
| 04x04 / 0.030 | 0.1430 | 0.1040 | 0.6500 | 0.5055 | 7.4010 | 4.7442 |
| 08x08 / 0.005 | 0.6180 | 0.9909 | 1.0998 | 0.9838 | 5.8380 | 1.2323 |
| 08x08 / 0.010 | 0.3434 | 0.8229 | 0.9779 | 0.7680 | 6.7125 | 2.2362 |
| 08x08 / 0.030 | 0.0925 | 0.0786 | 0.7132 | 0.4293 | 7.5962 | 4.9430 |
| 16x16 / 0.005 | 0.7956 | 0.9989 | 1.1099 | 0.9827 | 5.8186 | 1.2253 |
| 16x16 / 0.010 | 0.3530 | 0.8484 | 1.1173 | 0.7654 | 6.6474 | 2.2687 |
| 16x16 / 0.030 | 0.0629 | 0.0760 | 0.9016 | 0.3914 | 7.7406 | 4.9924 |

## Interpretation

Use CNR and boundary contrast to screen for detection/localization, and signal SSIM, rank retention, profile preservation and directional GLCM changes to audit distortion of potential fingerprint texture. Entropy, gradient strength and GLCM contrast are descriptors: increasing them can mean either exposed detail or amplified nuisance. There is no justified scalar score converting these quantities into expected training accuracy.

A background gain of zero in the linear sweep accompanies collapse to one background intensity. Do not count that as demonstrated noise removal. Missing event SSIM means the event is too short/narrow for a fully contained 7x7 window, not poor SSIM. Values are unavailable rather than invented in these cases.

The added structural measurements refine the shortlist: linear 16x16 / 0.005 is a fidelity-focused candidate (drone SSIM 0.964, frequency edge gain 1.163, CNR gain 1.003). Linear 16x16 / 0.01 doubles frequency-edge contrast and increases CNR 17%, but SSIM is 0.617. Linear 8x8 / 0.03 increases CNR 55% and frequency-edge contrast 3.81x, but SSIM is 0.339. Lower SSIM documents transformation, not proven loss of identity information. For dB input, 16x16 / 0.005 retains drone SSIM 0.983, boosts frequency edges 11%, and amplifies fine background variation 1.225x while reducing CNR. The unprocessed baseline remains required. These are distinct tradeoffs rather than a validated ranking of training accuracy.

## Files and reproducibility

- all_applications.csv: one record per image, all measured values.
- per_transmission.csv: one record per event per image.
- metric_definitions.csv: units, formulas, interpretation.
- provenance.json: source hashes, versions and measurement protocol.
- statistics_overview.png: detection, boundary and SSIM comparisons.

Run: `uv run --no-project --with numpy==2.5.4 --with scipy==1.18.1 --with scikit-image==0.26.0 --with matplotlib python experiments/clahe/measure_project_statistics.py`

Sources: [SSIM documentation](https://scikit-image.org/docs/stable/api/skimage.metrics.html#skimage.metrics.structural_similarity), [GLCM descriptors](https://scikit-image.org/docs/stable/api/skimage.feature.html#skimage.feature.graycoprops).
