"""Annotation-based, descriptive audit of the saved CLAHE sweep (no training)."""
import csv
import inspect
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat
from scipy.ndimage import binary_dilation, binary_erosion
from scipy.stats import rankdata, spearmanr
import skimage.exposure._adapthist as clahe_source
from skimage.exposure import rescale_intensity
from skimage.util import img_as_uint

PROJECT = Path(__file__).resolve().parents[2]
ROOT = PROJECT / 'Results' / 'CLAHE' / 'segment_001'
OUT = ROOT / 'analysis'
OUT.mkdir(exist_ok=True)


def masks(source, erosion=2, guard=5):
    x, y = np.meshgrid(source['frequencyMHz'], source['timeMs'])
    mask = np.zeros((512, 512), dtype=bool)
    for left, top, width, height in source['boxes'].reshape(-1, 4):
        mask |= (x >= left) & (x <= left+width) & (y >= top) & (y <= top+height)
    return binary_erosion(mask, iterations=erosion), ~binary_dilation(mask, iterations=guard)


def measure(image, baseline, signal, background):
    a, b = image[signal].astype(float), image[background].astype(float)
    ranks = rankdata(np.r_[a, b])
    auc = (ranks[:a.size].sum()-a.size*(a.size+1)/2)/(a.size*b.size)
    return dict(signal_pixels=a.size, background_pixels=b.size,
                signal_mean=a.mean(), signal_std=a.std(), background_mean=b.mean(),
                background_std=b.std(),
                cnr=(a.mean()-b.mean())/np.sqrt(a.var()+b.var()), pixel_auc=auc,
                signal_rank_retention=spearmanr(baseline[signal], a).statistic,
                signal_ceiling_pct=100*np.mean(a >= .99),
                signal_at_or_below_bg_median_pct=100*np.mean(a <= np.median(b)),
                signal_unique=np.unique(a).size, background_unique=np.unique(b).size)


rows, sensitivity, quantization = [], [], []
for domain, folder in [('linear', ROOT), ('db', ROOT/'db_visualization')]:
    for kind in ('controller', 'drone'):
        src = loadmat(folder/kind/'data/input.mat', squeeze_me=True)
        data = loadmat(folder/kind/'data/processed.mat', squeeze_me=True)
        images, names = data['images'], data['names']
        for erosion, guard in [(2, 5), (1, 3), (3, 8)]:
            signal, background = masks(src, erosion, guard)
            baseline = images[:, :, 0]
            baseline_metrics = measure(baseline, baseline, signal, background)
            for i, name in enumerate(names):
                metrics = measure(images[:, :, i], baseline, signal, background)
                row = dict(domain=domain, sample=kind, variant=str(name),
                           erosion_pixels=erosion, guard_pixels=guard, **metrics)
                row['cnr_relative_to_baseline'] = metrics['cnr']/baseline_metrics['cnr']
                row['background_std_relative_to_baseline'] = metrics['background_std']/baseline_metrics['background_std']
                sensitivity.append(row)
                if (erosion, guard) == (2, 5):
                    rows.append(row)
        signal, background = masks(src)
        # Reconstruct the library's actual pre-histogram quantization, rather
        # than infer bin loss from the colored screenshot.
        quantized = np.round(rescale_intensity(img_as_uint(images[:, :, 0]),
                             out_range=(0, clahe_source.NR_OF_GRAY-1))).astype(np.uint16)
        histogram_bin = quantized // (1+clahe_source.NR_OF_GRAY//256)
        quantization.append(dict(domain=domain, sample=kind,
                                 original_background_unique=int(np.unique(images[:, :, 0][background]).size),
                                 background_histogram_bins=int(np.unique(histogram_bin[background]).size),
                                 original_signal_unique=int(np.unique(images[:, :, 0][signal]).size),
                                 signal_histogram_bins=int(np.unique(histogram_bin[signal]).size),
                                 signal_in_first_bin_pct=float(100*np.mean(histogram_bin[signal] == 0))))

for filename, data in [('metrics.csv', rows), ('mask_sensitivity.csv', sensitivity)]:
    with (OUT/filename).open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(data[0]))
        writer.writeheader(); writer.writerows(data)
(OUT/'quantization_audit.json').write_text(json.dumps(quantization, indent=2)+'\n')
(OUT/'installed_clahe_source.txt').write_text(
    'Installed implementation audited for histogram quantization.\n\n'+
    inspect.getsource(clahe_source.equalize_adapthist)+'\n'+inspect.getsource(clahe_source._clahe))

variants = [r['variant'] for r in rows if r['domain'] == 'db' and r['sample'] == 'drone' and r['variant'] != 'baseline']
lookup = {(r['domain'], r['sample'], r['variant']): r for r in rows}
labels = [f'{n[6:8]}x{n[9:11]}\n{n.split("clip_")[1].replace("p", ".")}' for n in variants]
fig, axes = plt.subplots(2, 2, figsize=(15, 10), constrained_layout=True)
panels = [('db', 'cnr_relative_to_baseline', 'dB input: separation relative to baseline'),
          ('db', 'background_std_relative_to_baseline', 'dB input: background variation amplification'),
          ('linear', 'cnr_relative_to_baseline', 'Linear input: separation relative to baseline'),
          ('linear', 'signal_rank_retention', 'Linear input: within-transmission rank retention')]
for ax, (domain, key, title) in zip(axes.flat, panels):
    for sample, color in [('controller', '#0072B2'), ('drone', '#D55E00')]:
        ax.plot(range(9), [lookup[domain, sample, n][key] for n in variants],
                'o-', color=color, label=sample, linewidth=1.5)
    ax.axhline(1, linestyle='--', color='0.4', label='baseline', linewidth=1)
    ax.set_xticks(range(9), labels, fontsize=9)
    ax.set_xlabel('Tile grid / clip limit'); ax.set_title(title, fontsize=12)
    ax.grid(alpha=.2); ax.legend(fontsize=9)
    if key == 'signal_rank_retention': ax.set_ylim(.975, 1.002)
fig.suptitle('CLAHE audit: one 5.24 ms segment per sample; descriptive metrics only', fontsize=15)
fig.savefig(OUT/'diagnostics.png', dpi=170)
plt.close(fig)

report = '''# Formal descriptive assessment of the CLAHE outputs

## Recommendation

Keep the unprocessed normalized linear-power baseline as the reference condition. No current CLAHE output has demonstrated a training advantage.

For a paper-aligned CLAHE training ablation, **16x16 tiles / clip 0.01 / linear input** is the most balanced candidate in this sweep: CNR rises by about 20% for the controller and 17% for the drone, with within-transmission rank correlations of 0.996 and 0.999. This is a candidate for validation, not a proven improvement. The 256-bin quantization issue below must be explicitly considered before interpreting it as enhanced RF detail. **8x8 / 0.01 / linear** is a useful secondary ablation with less spatial adaptation.

For a separate log-power experiment, shortlist **16x16 / 0.005 / dB** for the best transmission/background separation among tested dB CLAHE settings, and **8x8 / 0.005 / dB** as a competing candidate with less drone near-ceiling compression and slightly stronger preservation of drone pixel ranks. The dB baseline still has better CNR than either. Any log-power treatment must be compared with an unprocessed log-power baseline; comparing it only with the linear baseline confounds the log transform with CLAHE.

For the drone-focused project, also retain **8x8 / 0.03 / linear** as an aggressive contrast candidate: it has the highest drone CNR (1.586, about 55% above baseline), but lower drone rank retention (0.986) than the conservative 16x16 / 0.01 candidate (0.999). The same linear-input quantization limitation applies. The data do not establish which tradeoff a classifier would prefer.

Deprioritize clip 0.03 **on dB input**. The increased background texture does not establish useful fingerprint information. Do not select 4x4 / 0.005 / dB based on its bright controller box: it compresses 99.3% of the controller interior to >=0.99, versus 12.0% in the dB baseline, and reduces that interior to three distinct values.

## Scope and measurement method

Analyzed the float arrays in all four `processed.mat` files, not the colored screenshots: 2 samples x 2 input domains x (1 baseline + 9 variants) = 40 images. Each source contributes only its FIRST 5.24288 ms, with two annotated transmission boxes. There are not multiple drone identities or independent recordings suitable for estimating classification improvement.

Signal masks are the union of the annotation boxes, eroded by two pixels. Background masks exclude the boxes and a five-pixel guard. This gives 276 signal / 260,924 background pixels for the controller and 46,848 / 206,544 for the drone. Pixel counts are not independent sample sizes: STFT pixels are spatially correlated, and two boxes in one capture are not independent captures. Some low-level leakage/interference may remain in the background mask.

- **CNR** = (mean signal - mean background) / sqrt(signal variance + background variance), population variances. This is image contrast-to-noise ratio, not physical RF SNR. It can increase by destroying signal variation or background detail; never interpret alone.
- **Pixel AUC** = probability that a randomly chosen signal-interior pixel exceeds a background pixel, with half credit for ties. It is a brightness-separation diagnostic, not detector AP, bounding-box IoU, or classifier accuracy.
- **Background variation gain** = output background standard deviation / its input-domain baseline's value. Higher variation in unlabeled regions is a nuisance diagnostic, not proof that every variation is noise.
- **Signal rank retention** = Spearman correlation of the original and processed interior intensities. It checks relative ordering, not whether a transmitter-specific fingerprint survives.
- **Near-ceiling percentage** = signal fraction >=0.99. It flags compression near the display maximum; it is not the same as exact hard clipping.
- **Unique values** and reconstruction of the installed CLAHE histogram binning diagnose quantization. Count alone does not measure useful information.

No arbitrary weighted score, significance test, or confidence interval is used. CNR and AUC are averaged over pixels, not over identities or captures. The baseline and variants are paired on exactly the same masks.

## Important implementation finding

All nine linear-power CLAHE variants map the measured background to **one single output intensity** for each sample. The original float baselines contain about 260,000 distinct controller background values and 206,000 drone background values. This is principally quantization, not evidence of physical noise removal. With the installed scikit-image implementation, the linear input's background all falls in the first of 256 histogram bins. The implementation also converts through integer gray levels before histogram mapping; a 16-bit PNG export cannot recover information lost in this processing.

About **0.72% of controller signal-interior pixels and 3.53% of drone signal-interior pixels** fall at or below the resulting background median in every linear variant. Baseline AUC is effectively 1.0 in both samples, whereas the linear CLAHE variants are about 0.9964 and 0.9823 respectively (drone 16x16 / 0.03: 0.9795). Thus the moderate CNR gain is accompanied by lost low-level discrimination. A higher-resolution binning sensitivity study is warranted before committing training resources; do not assume more bins completely solves loss from earlier integer conversion.

On dB input, increasing clip to 0.03 amplifies background standard deviation by approximately 4.4-5.2x. Drone CNR falls from 5.676 in the dB baseline to 0.811, 0.525 and 0.357 for 4x4, 8x8 and 16x16 tiles respectively. This supports deprioritizing those settings for this project.

## Complete measured comparison

CNR values and near-ceiling percentages are absolute; background gain and rank retention are relative to that input domain's baseline. C = controller; D = drone.

'''
for domain in ('linear', 'db'):
    report += f'### {domain} input\n\n| Setting | C CNR | D CNR | C bg gain | D bg gain | C rank | D rank | D near ceiling % |\n|---|---:|---:|---:|---:|---:|---:|---:|\n'
    for name in ['baseline']+variants:
        c, d = lookup[domain, 'controller', name], lookup[domain, 'drone', name]
        setting = name.replace('tiles_', '').replace('_clip_', ' / ').replace('p', '.')
        report += (f'| {setting} | {c["cnr"]:.3f} | {d["cnr"]:.3f} | '
                   f'{c["background_std_relative_to_baseline"]:.3f} | {d["background_std_relative_to_baseline"]:.3f} | '
                   f'{c["signal_rank_retention"]:.4f} | {d["signal_rank_retention"]:.4f} | {d["signal_ceiling_pct"]:.2f} |\n')
    report += '\n'
report += '''## Sensitivity and next training decision

`mask_sensitivity.csv` repeats all measurements using erosion/guard pairs (1,3), (2,5), and (3,8) pixels. Very short controller transmissions have few remaining pixels, so their metrics are particularly sensitive to annotation boundaries. Use this sensitivity audit rather than treating a single mask definition as ground truth.

Before full training: evaluate the shortlist on multiple validation captures and all four drone identities, including weak transmissions and channel changes. Preserve the capture-level train/validation/test split. Freeze the input domain, clip and tile parameters on validation data. Then compare matched-seed training runs with the corresponding unprocessed baseline, measuring fingerprinting accuracy on matched detections, detection precision/recall, and correctly localized AND identified transmissions divided by all ground-truth transmissions. Keep test data out of parameter selection. Controller results inform localization only; they do not validate drone identity discrimination.

Training inputs must be the single-channel arrays or axis-free grayscale images. Never train on the screenshots with red labels, axes, colorbars, or colormaps. Retain the MAT float baseline: its 16-bit grayscale PNG is itself quantized and is not numerically identical to the original float input.

## Reproduce and references

Run from the project directory:

```sh
uv run --no-project --with numpy==2.5.4 --with scipy==1.18.1 --with scikit-image==0.26.0 --with matplotlib python experiments/clahe/analyze_outputs.py
```

Files: `metrics.csv` (40 main rows), `mask_sensitivity.csv` (120 rows), `quantization_audit.json`, `installed_clahe_source.txt`, and `diagnostics.png`. Existing source samples and processed outputs were not modified.

- [scikit-image CLAHE documentation](https://scikit-image.org/docs/stable/api/skimage.exposure.html#skimage.exposure.equalize_adapthist): defines tile dimensions, clip limit, and histogram bin count.
- [MathWorks adaptive histogram equalization](https://www.mathworks.com/help/images/adaptive-histogram-equalization.html): discusses limiting contrast to avoid noise amplification. The existing experiment uses scikit-image, not MATLAB adapthisteq.
- Quantization behavior was verified directly against the installed scikit-image 0.26.0 source saved alongside this report, and the actual numerical outputs. Parameter values are implementation-specific.
'''
(OUT/'assessment.md').write_text(report)
print(f'Saved formal assessment and 40-image audit to {OUT}')
for domain in ('linear', 'db'):
    for sample in ('controller', 'drone'):
        subset = [r for r in sensitivity if r['domain'] == domain and r['sample'] == sample]
        print(domain, sample)
        for e, g in [(1, 3), (2, 5), (3, 8)]:
            top = sorted([r for r in subset if r['erosion_pixels'] == e and r['variant'] != 'baseline'],
                         key=lambda r: r['cnr'], reverse=True)[0]
            print(' mask', e, g, 'highest CNR', top['variant'], round(top['cnr'], 4))
