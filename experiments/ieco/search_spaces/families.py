"""Normalized coordinates and explicit, reproducible decoding."""
import numpy as np

DIMENSIONS = {'gamma': 1, 'log': 1, 'clahe_linear': 5, 'clahe_db': 5,
              'gaussian_linear': 3, 'gaussian_db': 3}


def decode(family, vector):
    z = np.asarray(vector, dtype=float)
    if z.shape != (DIMENSIONS[family],) or not np.isfinite(z).all():
        raise ValueError('Candidate vector has invalid dimension or values')
    z = np.clip(z, 0, 1)
    domain = 'db' if family.endswith('_db') else 'linear'
    p = {'family': family, 'domain': domain}
    if family == 'gamma':
        p['gamma'] = float(0.2 + 1.3*z[0])
    elif family == 'log':
        p['a'] = float(10**(4*z[0]))
    elif family.startswith('clahe'):
        if z[4] == 0:
            return {'family': 'baseline', 'domain': domain}
        choice = lambda values, x: values[min(int(x*len(values)), len(values)-1)]
        p.update(clip=float(0.001 * 30**z[0]),
                 time_tiles=choice([4, 8, 16], z[1]),
                 frequency_tiles=choice([4, 8, 16], z[2]),
                 bins=choice([256, 512, 1024, 2048], z[3]), blend=float(z[4]))
    elif family.startswith('gaussian'):
        if z[2] == 0 or (z[0] == 0 and z[1] == 0):
            return {'family': 'baseline', 'domain': domain}
        p.update(sigma_time=float(z[0]), sigma_frequency=float(z[1]), blend=float(z[2]))
    return p
