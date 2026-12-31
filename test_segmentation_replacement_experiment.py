import unittest

import numpy as np

from model.segmentation_replacement_experiment import segment_quickshift


class QuickshiftExperimentTests(unittest.TestCase):
    def test_quickshift_preserves_shape_and_background(self):
        image = np.zeros((48, 48, 3), dtype=np.uint8)
        image[4:44, 4:44] = (45, 130, 50)
        image[16:32, 16:32] = (35, 60, 150)

        segmented = segment_quickshift(image)

        self.assertEqual(segmented.shape, image.shape)
        self.assertEqual(segmented.dtype, np.uint8)
        self.assertTrue(np.all(segmented[:4] == 0))
        np.testing.assert_array_equal(segmented, segment_quickshift(image))


if __name__ == "__main__":
    unittest.main()
