"""Pure float transforms; no labels or annotations enter preprocessing."""
import numpy as np
from scipy.ndimage import gaussian_filter
from .fast_clahe import equalize_adapthist


def representation(power, domain):
    power = np.asarray(power, dtype=np.float64)
    if power.ndim != 2 or not np.isfinite(power).all() or np.any(power < 0):
        raise ValueError('Expected finite nonnegative 2-D linear power')
    if domain == 'linear':
        span = float(np.ptp(power))
        return ((power-power.min()) / max(span, np.finfo(float).tiny)).astype(np.float32)
    if domain == 'db':
        return np.clip((10*np.log10(np.maximum(power, np.finfo(float).tiny))+140)/110,
                       0, 1).astype(np.float32)
    raise ValueError(f'Unknown domain: {domain}')


def transform(u, p):
    """Apply to an already normalized representation (also used by shift controls)."""
    family = p['family']
    if family == 'baseline':
        return u.copy()
    if family == 'gamma':
        result = u**p['gamma']
    elif family == 'log':
        result = np.log1p(p['a']*u)/np.log1p(p['a'])
    elif family.startswith('clahe'):
        if p['blend'] == 0:
            return u.copy()
        kernel = (u.shape[0]//p['time_tiles'], u.shape[1]//p['frequency_tiles'])
        if min(kernel) < 2:
            raise ValueError('CLAHE contextual tiles are too small')
        enhanced = equalize_adapthist(u, kernel_size=kernel, clip_limit=p['clip'], nbins=p['bins'])
        result = (1-p['blend'])*u + p['blend']*enhanced
    elif family.startswith('gaussian'):
        if p['blend'] == 0:
            return u.copy()
        enhanced = gaussian_filter(u, (p['sigma_time'], p['sigma_frequency']), mode='reflect')
        result = (1-p['blend'])*u+p['blend']*enhanced
    else:
        raise ValueError(f'Unknown transform {family}')
    result = np.asarray(result, dtype=np.float32)
    if result.shape != u.shape or not np.isfinite(result).all() or result.min() < -1e-6 or result.max() > 1+1e-6:
        raise ValueError('Transform produced an invalid tensor')
    return np.clip(result, 0, 1)
