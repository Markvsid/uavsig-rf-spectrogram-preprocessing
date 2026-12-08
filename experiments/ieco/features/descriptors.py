"""Fixed spectral, directional GLCM, and stationary Haar energy descriptors."""
import numpy as np
from scipy.ndimage import convolve1d

GROUPS = ('spectral', 'texture', 'wavelet')


def core_slices(boxes, shape, patch=(64, 96), guard=2):
    """Boxes are [time_start, frequency_start, time_end, frequency_end], exclusive ends."""
    cores = []
    for box in boxes:
        t0, f0, t1, f1 = map(int, box)
        t0, f0 = max(t0, 0)+guard, max(f0, 0)+guard
        t1, f1 = min(t1, shape[0])-guard, min(f1, shape[1])-guard
        if t1-t0 >= patch[0] and f1-f0 >= patch[1]:
            t = (t0+t1-patch[0])//2
            f = (f0+f1-patch[1])//2
            cores.append((slice(t, t+patch[0]), slice(f, f+patch[1])))
    return cores


def describe(patch):
    x = np.asarray(patch, dtype=float)
    if not np.isfinite(x).all() or np.ptp(x) <= 1e-12:
        raise ValueError('Constant/nonfinite fingerprint core')
    profile = x.mean(axis=0)
    profile /= max(profile.sum(), 1e-12)
    spectral = np.r_[profile, np.diff(profile)]
    quantized = np.minimum((np.clip(x, 0, 1)*32).astype(int), 31)
    texture, degenerate = [], 0
    ii, jj = np.indices((32, 32))
    for axis in (0, 1):
        for lag in (1, 2, 4):
            a = np.take(quantized, range(quantized.shape[axis]-lag), axis=axis).ravel()
            b = np.take(quantized, range(lag, quantized.shape[axis]), axis=axis).ravel()
            counts = np.bincount(32*a+b, minlength=1024).reshape(32, 32).astype(float)
            co = (counts+counts.T)/(2*counts.sum())
            mu = (co*ii).sum()
            var = (co*(ii-mu)**2).sum()
            if var <= 1e-12:
                degenerate += 1
                corr = 0.0  # Explicit convention; count reported separately.
            else:
                corr = (co*(ii-mu)*(jj-mu)).sum()/var
            texture.extend([(co*(ii-jj)**2).sum()/31**2,
                            (co/(1+(ii-jj)**2)).sum(), np.sqrt((co**2).sum()), corr])
    approx = x
    energies = []
    for step in (1, 2):
        low = np.zeros(step+1); low[0] = low[-1] = 1/np.sqrt(2)
        high = low.copy(); high[-1] *= -1
        lo = convolve1d(approx, low, axis=0, mode='reflect')
        hi = convolve1d(approx, high, axis=0, mode='reflect')
        for data, kernel in ((lo, high), (hi, low), (hi, high)):
            detail = convolve1d(data, kernel, axis=1, mode='reflect')
            energies.append(float(np.mean(detail[4:-4, 4:-4]**2)))
        approx = convolve1d(lo, low, axis=1, mode='reflect')
    energies = np.array(energies)
    energies /= max(energies.sum()+np.mean(approx[4:-4, 4:-4]**2), 1e-12)
    return {'spectral': spectral, 'texture': np.array(texture), 'wavelet': energies}, degenerate
