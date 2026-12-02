"""Regression checks for atlas edits on real paper and on nearby surfaces."""
import unittest
from types import SimpleNamespace

import cv2 as cv
import numpy as np

import auto_repair as repair
import repair_group as geometry


class PaperEvidenceTest(unittest.TestCase):
    def setUp(self):
        self.exposure = np.full((108, 112, 3), 151, np.uint8)
        self.exposure[16:90, 20:94] = 233
        code = geometry.DICTIONARY.generateImageMarker(5, 60)
        self.exposure[23:83, 27:87] = code[..., None]
        self.ink = np.zeros(self.exposure.shape[:2], bool)
        self.ink[16:90, 20:94] = True
        self.anchor = np.float32([[27, 23], [86, 23], [86, 82], [27, 82]])

    def evaluate(self, image, anchor, static=False, occluder=None):
        h, w = self.ink.shape
        tile = repair.Tile((0, 0, w, h), image, self.ink, self.exposure, 'clear',
                           sprite=SimpleNamespace(anchor=anchor, mid=5))
        gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
        return repair.atlas_paper_supported(tile, np.eye(3), gray, static, occluder)[0]

    def test_matrix_atlas_accepts_independently_visible_marker(self):
        self.assertTrue(self.evaluate(self.exposure, self.anchor))

    def test_texture_atlas_cannot_transfer_ink_into_uniform_surface(self):
        white = np.full_like(self.exposure, 250)
        self.assertFalse(self.evaluate(white, None))
        self.assertFalse(self.evaluate(white, self.anchor))

    def test_covered_marker_is_checked_only_on_visible_paper(self):
        current = self.exposure.copy()
        foreground = np.zeros(self.ink.shape, bool)
        foreground[:58] = True
        current[foreground] = [47, 162, 211]
        self.assertTrue(self.evaluate(current, self.anchor, static=True, occluder=foreground))
        self.assertFalse(self.evaluate(current, self.anchor, static=True,
                                       occluder=np.ones_like(foreground)))


if __name__ == '__main__':
    unittest.main()
