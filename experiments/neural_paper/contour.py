"""Median -> Otsu -> binary closing -> contour-map detector input.

The input is an already normalized, single-channel spectrogram. No labels or
annotations enter this transform.
"""
import numpy as np
from scipy.ndimage import median_filter, binary_closing
from skimage.filters import threshold_otsu
from skimage.measure import find_contours


FAMILY = 'median_otsu_closing_contour'


def apply(image, parameters, return_stages=False):
    if parameters.get('family') != FAMILY:
        raise ValueError('Wrong transform family')
    median_size = int(parameters['median_size'])
    closing_size = int(parameters['closing_size'])
    level = float(parameters['contour_level'])
    if median_size < 1 or median_size % 2 != 1 or closing_size < 1 or closing_size % 2 != 1:
        raise ValueError('Median and closing sizes must be positive odd integers')
    if level != 0.5:
        raise ValueError('Binary contour level must be 0.5')
    image = np.asarray(image, dtype=np.float32)
    if image.shape != (512, 512) or not np.isfinite(image).all() or image.min() < 0 or image.max() > 1:
        raise ValueError('Expected finite 512x512 input in [0,1]')

    median = median_filter(image, size=median_size, mode='reflect')
    threshold = float(threshold_otsu(median)) if float(np.ptp(median)) > 0 else None
    mask = (median > threshold) if threshold is not None else np.zeros_like(median, dtype=bool)

    # Pad before closing to make the operation consistent at image boundaries.
    pad = closing_size
    extended = np.pad(mask, pad, mode='reflect')
    closed_extended = binary_closing(extended, structure=np.ones((closing_size, closing_size), dtype=bool))
    closed = closed_extended[pad:-pad, pad:-pad]

    # A zero border closes paths touching the frame edge without creating a
    # label-dependent crop or suppressing legitimate border contours.
    traced = find_contours(np.pad(closed.astype(np.float32), 1), level=level)
    contour = np.zeros_like(image, dtype=np.float32)
    for path in traced:
        rows = np.rint(path[:, 0] - 1).astype(np.intp)
        cols = np.rint(path[:, 1] - 1).astype(np.intp)
        inside = (rows >= 0) & (rows < 512) & (cols >= 0) & (cols < 512)
        contour[rows[inside], cols[inside]] = 1.0
    if return_stages:
        return contour, dict(input=image, median=median, otsu_mask=mask,
                             closed_mask=closed, contours=traced, threshold=threshold)
    return contour
