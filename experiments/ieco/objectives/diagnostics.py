"""Artifact diagnostics on fixed label-defined evaluation regions."""
import numpy as np
from scipy.ndimage import binary_dilation, gaussian_filter
from ..preprocessing.transforms import transform


def masks(shape, boxes):
    signal = np.zeros(shape, dtype=bool)
    for t0, f0, t1, f1 in boxes:
        signal[max(0,t0):min(shape[0],t1), max(0,f0):min(shape[1],f1)] = True
    background = ~binary_dilation(signal, iterations=5)
    return signal, background


def shift_reflect(x, dt, df):
    pad = max(abs(dt), abs(df))
    if pad == 0:
        return x.copy()
    padded = np.pad(x, pad, mode='reflect')
    return padded[pad-dt:pad-dt+x.shape[0], pad-df:pad-df+x.shape[1]]


def measure(u, v, boxes, p, offsets):
    signal, bg = masks(u.shape, boxes)
    if not signal.any() or not bg.any():
        raise ValueError('Diagnostics require both signal and guarded background')
    bgmedian = np.median(v[bg])
    weak = signal & (u <= np.quantile(u[signal], .25))
    baseline_bgmedian = np.median(u[bg])
    loss = max(0., float(np.mean(v[weak] <= bgmedian)-np.mean(u[weak] <= baseline_bgmedian)))
    errors = []
    for dt, df in offsets:
        a = transform(shift_reflect(u, dt, df), p)
        b = shift_reflect(v, dt, df)
        margin = max(abs(dt), abs(df))+8
        if 2*margin >= min(u.shape):
            raise ValueError('Shift control has no valid interior')
        errors.append(float(np.mean(np.abs(a[margin:-margin, margin:-margin]-b[margin:-margin, margin:-margin]))))
    before = np.sqrt(np.mean((u-gaussian_filter(u, 1))[bg]**2))
    after = np.sqrt(np.mean((v-gaussian_filter(v, 1))[bg]**2))
    return {'shift_mae': max(errors, default=0.), 'weak_loss_increase': loss,
            'saturation_increase': max(0., float(np.mean(v[signal]>=.99)-np.mean(u[signal]>=.99))),
            'signal_unique_levels': int(len(np.unique(v[signal]))),
            'background_unique_levels': int(len(np.unique(v[bg]))),
            'background_highpass_gain': float(after/max(before, 1e-12)),
            'signal_floor_fraction': float(np.mean(v[signal]<=bgmedian))}
