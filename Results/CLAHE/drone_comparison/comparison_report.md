# Comparison of the two drone captures

**Publisher-verified identity correction:** both captures below are physical drone 1: `drone_2000_02.mat` is channel 2 and `drone_3000_02.mat` is channel 3. The filename digits encode each drone's channel, not consecutive drone identities. Interpret the measurements as same-drone, cross-channel capture differences. This strengthens the reason not to optimize their apparent separation as fingerprint discrimination. Source: UAVSig Readme, naming scheme, dataset DOI 10.25346/S6/LVRRAE, version 4.0.

A = drone_2000_02.mat; B = drone_3000_02.mat. Compared all nine matched CLAHE settings plus baseline in both linear and dB input domains.

## Main findings

**The largest apparent CLAHE separation is not the most trustworthy.** dB / 8x8 / clip 0.005 gives a between-capture versus within-capture texture-distance ratio of 6.70, but the ratio falls to 1.29 when B is repositioned to A's frequency location before filtering. No underlying image values are changed before CLAHE. This diagnoses strong tile-position dependence.

**Linear / 16x16 / clip 0.005 is the most defensible mild enhancement to investigate from these samples:** core SSIM is about 0.964 for both captures; the texture-distance ratio is 1.11 at original positions and 1.13 in the placement control. This is a small descriptive gain over the linear baseline ratio of 1.00, not evidence of identity discrimination. Linear histogram quantization loss remains a limitation.

**The unprocessed dB baseline already exposes differences without adding tile-position effects:** its between/within ratio is 1.54. None of the tested dB CLAHE settings exceeds that ratio after the placement control. dB / 16x16 / 0.005 is a gentle alternative (core SSIM about 0.983 in both captures) but does not improve this separation diagnostic.

Linear / 4x4 / 0.03 appears to give strong capture separation (ratio 1.55), but this falls to 1.11 in the placement control, while core SSIM changes to 0.406 in A and 0.648 in B. It is less convincing than the milder setting. Linear / 16x16 / 0.01 was previously a useful detection/edge candidate, but has no clear advantage in the present cross-capture texture comparison (ratio about 1.00). The screening objective matters.

## Removing the obvious differences

The captures occupy different channels: approximately 2436.511 and 2446.491 MHz. Burst timing and observed duration also differ. These alone can dominate whole-image comparisons. They are not established hardware fingerprints.

To compare interior texture, extracted a central 64x96 pixel patch from each of two annotated transmissions per capture, after excluding a two-pixel boundary. Patches retain native 10.24 us and 97.65625 kHz spacing; there is no resizing, extra intensity normalization, or artificial alignment of random payload pixels. Each patch covers 0.65536 ms by 9.375 MHz. One partial burst in each capture still contributes a core: these are interior comparisons, not complete-packet comparisons.

## What the measurements mean

- Intensity JS distance compares fixed 64-bin [0,1] histograms. It is unaffected by absolute time/frequency position.
- GLCM JS distance compares normalized symmetric 32-level adjacent-pixel co-occurrence distributions along time and frequency. It measures differences in local intensity-pair statistics.
- Between-capture distance averages all four A-B burst pairings. Within-capture distance averages the one A-A and one B-B pairing. Mean GLCM distances average the two directions equally.
- Between/within ratio >1 means these captures differ more than their two bursts differ internally under that descriptor. It is not a statistical effect size, classifier accuracy or identity-generalization result.
- Baseline SSIM measures transformation of each burst core relative to its same-domain original. Lower values can reflect intended contrast change as well as texture change.
- Background highpass gain measures RMS(image-Gaussian(image,sigma=1px)) in a guarded background mask relative to the same-domain baseline. Near-zero gain in the linear sweep accompanies quantization collapse.

## All matched settings

### linear

| Setting | Between texture JS | Within texture JS | Between/within | A core SSIM | B core SSIM | A bg gain | B bg gain |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0.1281 | 0.1285 | 0.9971 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| 04x04 / 0.005 | 0.1467 | 0.1463 | 1.0027 | 0.9559 | 0.9558 | 0.0004 | 0.0001 |
| 04x04 / 0.010 | 0.1813 | 0.1574 | 1.1512 | 0.6815 | 0.7367 | 0.0006 | 0.0002 |
| 04x04 / 0.030 | 0.3426 | 0.2204 | 1.5545 | 0.4058 | 0.6484 | 0.0015 | 0.0003 |
| 08x08 / 0.005 | 0.1484 | 0.1425 | 1.0416 | 0.9607 | 0.9612 | 0.0004 | 0.0001 |
| 08x08 / 0.010 | 0.1683 | 0.1668 | 1.0093 | 0.6307 | 0.6668 | 0.0006 | 0.0002 |
| 08x08 / 0.030 | 0.2176 | 0.1951 | 1.1156 | 0.3322 | 0.3952 | 0.0014 | 0.4984 |
| 16x16 / 0.005 | 0.1523 | 0.1375 | 1.1083 | 0.9640 | 0.9648 | 0.0004 | 0.0001 |
| 16x16 / 0.010 | 0.1651 | 0.1658 | 0.9961 | 0.6136 | 0.6279 | 0.0006 | 0.0002 |
| 16x16 / 0.030 | 0.1917 | 0.1942 | 0.9872 | 0.2854 | 0.3184 | 0.0532 | 0.0004 |

### db

| Setting | Between texture JS | Within texture JS | Between/within | A core SSIM | B core SSIM | A bg gain | B bg gain |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0.1193 | 0.0773 | 1.5435 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| 04x04 / 0.005 | 0.1646 | 0.0847 | 1.9426 | 0.9916 | 0.9829 | 1.2498 | 1.2522 |
| 04x04 / 0.010 | 0.2366 | 0.1444 | 1.6382 | 0.8110 | 0.8587 | 2.2172 | 2.2697 |
| 04x04 / 0.030 | 0.5086 | 0.3200 | 1.5896 | 0.4947 | 0.7511 | 4.7442 | 4.7476 |
| 08x08 / 0.005 | 0.6937 | 0.1036 | 6.6959 | 0.9834 | 0.8239 | 1.2323 | 1.2334 |
| 08x08 / 0.010 | 0.1540 | 0.1268 | 1.2148 | 0.7609 | 0.7928 | 2.2362 | 2.2597 |
| 08x08 / 0.030 | 0.2578 | 0.1941 | 1.3281 | 0.4071 | 0.4856 | 4.9430 | 4.9339 |
| 16x16 / 0.005 | 0.1010 | 0.0855 | 1.1813 | 0.9826 | 0.9827 | 1.2253 | 1.2260 |
| 16x16 / 0.010 | 0.1617 | 0.1968 | 0.8220 | 0.7590 | 0.7615 | 2.2687 | 2.2690 |
| 16x16 / 0.030 | 0.1908 | 0.1857 | 1.0273 | 0.3725 | 0.3987 | 4.9924 | 4.9792 |

## Limits

Only two short bursts from each of two recordings are represented. Different RF channels, receiver propagation, payload content, and burst position may cause the measured texture differences. CLAHE is spatially adaptive: a center crop of its full-image output retains dependence on tile placement and surrounding occupancy even after crop alignment. Extra apparent separation can therefore be an artifact. None of these comparisons isolates transmitter identity.

A useful next check would compare multiple captures of each known identity across the same and different channels, keeping captures separated across data partitions. A filter is promising if it increases consistent between-identity separation without similarly increasing within-identity variation, losing weak transmissions, or exaggerating the background.

Files: setting_comparison.csv (20 rows), aligned_burst_descriptors.csv (80 rows), geometry.json, provenance.json, comparison_metrics.png, aligned_texture_comparison.png, tile_placement_control.png, placement_artifact_example.png.

Sources: [GLCM definitions](https://scikit-image.org/docs/stable/api/skimage.feature.html#skimage.feature.graycoprops), [SSIM](https://scikit-image.org/docs/stable/api/skimage.metrics.html#skimage.metrics.structural_similarity). Jensen-Shannon distances use base 2 and are the square root of divergence.

## Channel-position control

Moved capture B by -102 frequency bins (about -9.961 MHz) to align its channel with capture A, applied the same CLAHE, then undid the shift before extracting the exact same pixels. This changes where the signal falls relative to the contextual tiles without changing its underlying image values. Background wraps at the image edge; these signal channels stay away from the wrapped boundary. The experiment diagnoses image-coordinate sensitivity, not physical RF channel invariance.

| Domain / setting | Original between/within | Recentered between/within | Same-B placement-change JS | Same-B placement SSIM |
|---|---:|---:|---:|---:|
| linear / baseline | 0.9971 | 0.9971 | 0.0000 | 1.0000 |
| linear / 04x04 / 0.005 | 1.0027 | 1.0037 | 0.0263 | 1.0000 |
| linear / 04x04 / 0.010 | 1.1512 | 1.0275 | 0.1380 | 0.9952 |
| linear / 04x04 / 0.030 | 1.5545 | 1.1130 | 0.1928 | 0.9770 |
| linear / 08x08 / 0.005 | 1.0416 | 1.0125 | 0.0861 | 0.9997 |
| linear / 08x08 / 0.010 | 1.0093 | 0.9954 | 0.1228 | 0.9977 |
| linear / 08x08 / 0.030 | 1.1156 | 0.9738 | 0.1848 | 0.9892 |
| linear / 16x16 / 0.005 | 1.1083 | 1.1276 | 0.0582 | 0.9999 |
| linear / 16x16 / 0.010 | 0.9961 | 0.9805 | 0.0783 | 0.9997 |
| linear / 16x16 / 0.030 | 0.9872 | 0.9912 | 0.1367 | 0.9986 |
| db / baseline | 1.5435 | 1.5435 | 0.0000 | 1.0000 |
| db / 04x04 / 0.005 | 1.9426 | 1.2428 | 0.1869 | 0.9820 |
| db / 04x04 / 0.010 | 1.6382 | 1.2369 | 0.1144 | 0.9929 |
| db / 04x04 / 0.030 | 1.5896 | 1.0897 | 0.2723 | 0.9580 |
| db / 08x08 / 0.005 | 6.6959 | 1.2873 | 0.6351 | 0.7509 |
| db / 08x08 / 0.010 | 1.2148 | 1.0699 | 0.1065 | 0.9973 |
| db / 08x08 / 0.030 | 1.3281 | 1.0239 | 0.2002 | 0.9823 |
| db / 16x16 / 0.005 | 1.1813 | 1.2789 | 0.0540 | 0.9993 |
| db / 16x16 / 0.010 | 0.8220 | 0.8541 | 0.1033 | 0.9963 |
| db / 16x16 / 0.030 | 1.0273 | 0.9683 | 0.1570 | 0.9967 |
