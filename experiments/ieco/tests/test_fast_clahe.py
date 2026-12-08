import unittest
import numpy as np
from skimage.exposure import equalize_adapthist as reference
from skimage.exposure._adapthist import clip_histogram as reference_histogram
from ..preprocessing.fast_clahe import equalize_adapthist, clip_histogram


class FastClaheTests(unittest.TestCase):
    def test_histograms_exact(self):
        rng = np.random.default_rng(123)
        for bins in (256,512,1024,2048):
            for pixels in (1024,2048,4096):
                for limit in (1,2,4,8,16):
                    for kind in ('uniform','sparse'):
                        weights = np.ones(bins) if kind == 'uniform' else np.exp(-np.arange(bins)/3)
                        hist = rng.multinomial(pixels,weights/weights.sum())
                        np.testing.assert_array_equal(reference_histogram(hist.copy(),limit),
                                                      clip_histogram(hist.copy(),limit))

    def test_images_exact_and_library_untouched(self):
        from skimage.exposure import _adapthist
        rng = np.random.default_rng(7)
        images = [rng.random((128,128)).astype(np.float32),
                  (rng.random((128,128))**8).astype(np.float32),
                  np.ones((128,128),dtype=np.float32)]
        for image in images:
            for bins in (256,512,1024,2048):
                for clip in (.001,.005477,.03):
                    np.testing.assert_array_equal(reference(image,kernel_size=(32,16),clip_limit=clip,nbins=bins),
                                                  equalize_adapthist(image,kernel_size=(32,16),clip_limit=clip,nbins=bins))
        self.assertIs(_adapthist.clip_histogram,reference_histogram)
