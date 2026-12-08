"""Output-preserving shortcut for saturated CLAHE histograms.

clip_histogram is adapted from scikit-image 0.26.0 (BSD-3-Clause);
see SKIMAGE_LICENSE.txt. Only the all-bins-full early exit is added.
Private function clones keep the installed library untouched and avoid global
monkey-patching, including during concurrent reference validation.
"""
from types import FunctionType
import numpy as np
import skimage
from skimage.exposure import _adapthist

if skimage.__version__ != '0.26.0':
    raise RuntimeError('Revalidate CLAHE shortcut before changing scikit-image version')

def clip_histogram(hist, clip_limit):
    """Perform clipping of the histogram and redistribution of bins.

    The histogram is clipped and the number of excess pixels is counted.
    Afterwards the excess pixels are equally redistributed across the
    whole histogram (providing the bin count is smaller than the cliplimit).

    Parameters
    ----------
    hist : ndarray
        Histogram array.
    clip_limit : int
        Maximum allowed bin count.

    Returns
    -------
    hist : ndarray
        Clipped histogram.
    """
    # calculate total number of excess pixels
    excess_mask = hist > clip_limit
    excess = hist[excess_mask]
    n_excess = excess.sum() - excess.size * clip_limit
    hist[excess_mask] = clip_limit

    # Second part: clip histogram and redistribute excess pixels in each bin
    bin_incr = n_excess // hist.size  # average binincrement
    upper = clip_limit - bin_incr  # Bins larger than upper set to cliplimit

    low_mask = hist < upper
    n_excess -= hist[low_mask].size * bin_incr
    hist[low_mask] += bin_incr

    mid_mask = np.logical_and(hist >= upper, hist < clip_limit)
    mid = hist[mid_mask]
    n_excess += mid.sum() - mid.size * clip_limit
    hist[mid_mask] = clip_limit

    while n_excess > 0:  # Redistribute remaining excess
        # No bin can accept a count: the original pass is a no-op.
        if np.all(hist >= clip_limit):
            break
        prev_n_excess = n_excess
        for index in range(hist.size):
            under_mask = hist < clip_limit
            step_size = max(1, np.count_nonzero(under_mask) // n_excess)
            under_mask = under_mask[index::step_size]
            hist[index::step_size][under_mask] += 1
            n_excess -= np.count_nonzero(under_mask)
            if n_excess <= 0:
                break
        if prev_n_excess == n_excess:
            break

    return hist


def _clone(function, **overrides):
    namespace = dict(function.__globals__, **overrides)
    return FunctionType(function.__code__, namespace, function.__name__,
                        function.__defaults__, function.__closure__)


_fast_clahe = _clone(_adapthist._clahe, clip_histogram=clip_histogram)
_fast_equalize = _clone(_adapthist.equalize_adapthist.__wrapped__, _clahe=_fast_clahe)


def equalize_adapthist(image, kernel_size=None, clip_limit=.01, nbins=256):
    if image.ndim != 2:
        raise ValueError('Fingerprint CLAHE expects a two-dimensional spectrogram')
    return _fast_equalize(image, kernel_size=kernel_size, clip_limit=clip_limit, nbins=nbins)
