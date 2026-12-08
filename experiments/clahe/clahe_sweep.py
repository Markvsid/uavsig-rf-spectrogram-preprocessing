"""CLAHE parameter sweep on MATLAB-exported, normalized linear-power images."""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import scipy
import skimage
from scipy.io import loadmat, savemat
from skimage.exposure import equalize_adapthist


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results_root', type=Path)
    parser.add_argument('--samples', nargs='+', choices=('controller','drone'),
                        default=('controller','drone'))
    args = parser.parse_args()
    rows = []
    input_domain = None
    for kind in args.samples:
        folder = args.results_root / kind
        source = loadmat(folder / 'data' / 'input.mat', squeeze_me=True)
        input_domain = str(source.get('inputDomain', 'linear'))
        baseline = np.asarray(source['normalizedPower'], dtype=np.float32)
        assert baseline.shape == (512, 512)
        assert np.isfinite(baseline).all() and baseline.min() >= 0 and baseline.max() <= 1
        images = [baseline]
        names = ['baseline']
        labels = ['Baseline: normalized linear power' if input_domain == 'linear'
                  else 'Baseline: dB display intensity [-140,-30]']
        rows.append(dict(sample=kind, segment=int(source['segmentIndex']), input_domain=input_domain,
                         method='baseline', tile_grid='', tile_pixels='',
                         clip_limit='', histogram_bins='', elapsed_seconds=0,
                         image=f'{kind}/images/baseline.png', plot=f'{kind}/plots/baseline.png'))
        for tiles in (4, 8, 16):
            tile_pixels = 512 // tiles
            for clip in (0.005, 0.01, 0.03):
                name = f'tiles_{tiles:02d}x{tiles:02d}_clip_{clip:.3f}'.replace('.', 'p')
                before = time.perf_counter()
                result = equalize_adapthist(baseline, kernel_size=(tile_pixels, tile_pixels),
                                           clip_limit=clip, nbins=256).astype(np.float32)
                elapsed = time.perf_counter() - before
                assert result.shape == baseline.shape and np.isfinite(result).all()
                assert result.min() >= 0 and result.max() <= 1
                images.append(result)
                names.append(name)
                labels.append(f'CLAHE: {tiles}x{tiles} tiles, clip {clip:g}')
                rows.append(dict(sample=kind, segment=int(source['segmentIndex']), input_domain=input_domain,
                                 method='CLAHE', tile_grid=f'{tiles}x{tiles}',
                                 tile_pixels=f'{tile_pixels}x{tile_pixels}', clip_limit=clip,
                                 histogram_bins=256, elapsed_seconds=elapsed,
                                 image=f'{kind}/images/{name}.png', plot=f'{kind}/plots/{name}.png'))
        savemat(folder / 'data' / 'processed.mat',
                dict(images=np.stack(images, axis=2),
                     names=np.array(names, dtype=object), labels=np.array(labels, dtype=object)),
                do_compression=True)
        print(f'{kind}: baseline + {len(images)-1} CLAHE variants generated.', flush=True)
    with (args.results_root / 'parameters.csv').open('w', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    metadata = dict(implementation='skimage.exposure.equalize_adapthist',
                    versions=dict(numpy=np.__version__, scipy=scipy.__version__,
                                  scikit_image=skimage.__version__),
                    input_domain=input_domain,
                    input=('512x512 linear power, independently min-max normalized per image'
                           if input_domain == 'linear' else
                           '512x512 power dB, clipped to [-140,-30], then linearly mapped to [0,1]'),
                    histogram_bins=256, clip_limits=[0.005, 0.01, 0.03], tile_grids=[4, 8, 16],
                    note='Clip limits use scikit-image semantics; not numerically interchangeable '
                         'with OpenCV clipLimit or guaranteed identical to MATLAB adapthisteq. '
                         'scikit-image rescales its output to [0,1].')
    (args.results_root / 'processing_parameters.json').write_text(json.dumps(metadata, indent=2)+'\n')


if __name__ == '__main__':
    main()
