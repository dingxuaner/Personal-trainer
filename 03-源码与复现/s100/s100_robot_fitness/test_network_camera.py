import unittest
import numpy as np

from network_camera import select_eye


class StereoSelectionTests(unittest.TestCase):
    def test_left_and_right_keep_full_height_and_distinct_views(self):
        stereo = np.zeros((720, 2560, 3), dtype=np.uint8)
        stereo[:, :1280] = (10, 20, 30)
        stereo[:, 1280:] = (80, 90, 100)
        left = select_eye(stereo, 'side_by_side', 'left')
        right = select_eye(stereo, 'side_by_side', 'right')
        self.assertEqual(left.shape, (720, 1280, 3))
        self.assertEqual(right.shape, (720, 1280, 3))
        np.testing.assert_array_equal(left[500, 600], [10, 20, 30])
        np.testing.assert_array_equal(right[500, 600], [80, 90, 100])

    def test_overlay_does_not_modify_original_stereo(self):
        stereo = np.zeros((4, 8, 3), dtype=np.uint8)
        select_eye(stereo, 'side_by_side', 'left')[:] = 255
        self.assertEqual(int(stereo.sum()), 0)

    def test_odd_width_is_rejected(self):
        with self.assertRaises(ValueError):
            select_eye(np.zeros((3, 7, 3), dtype=np.uint8), 'side_by_side', 'left')


if __name__ == '__main__':
    unittest.main()
