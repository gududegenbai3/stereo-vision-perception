"""Protect resized reprojection and rejection of unsupported matches."""

from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest

import numpy as np

from src.camera_io import calibrated_inputs
from src.live_depth import LiveGeometry, LiveProcessor, load_geometry, make_depth, scaled_q


class LiveDepthTests(unittest.TestCase):
    def test_scaled_grid_has_the_same_xyz(self) -> None:
        q: np.ndarray = np.array([[1, 0, 0, -320], [0, 1, 0, -210],
                                  [0, 0, 0, 1000], [0, 0, 10, -2.5]], dtype=np.float64)
        native: np.ndarray = q @ np.array([120.5, 300.5, 40.0, 1])
        half: np.ndarray = scaled_q(q, 0.5) @ np.array([60.0, 150.0, 20.0, 1])
        np.testing.assert_allclose(half[:3] / half[3], native[:3] / native[3])

    def test_depth_preserves_invalid_matches_in_both_camera_masks(self) -> None:
        q: np.ndarray = np.array([[1, 0, 0, 0], [0, 1, 0, 0],
                                  [0, 0, 0, 20], [0, 0, 10, 0]], dtype=np.float64)
        disparity: np.ndarray = np.array([[2, 0.5, 0.5, np.nan, 1, 1, 193]], dtype=np.float32)
        inputs: dict[str, np.ndarray] = {
            "left_support": np.array([[255, 255, 255, 255, 0, 255, 255]], dtype=np.uint8),
            "right_support": np.array([[255, 0, 255, 255, 255, 255, 255]], dtype=np.uint8),
        }
        values, depth = make_depth(disparity, inputs, q, 192)
        np.testing.assert_array_equal(np.isfinite(values), [[False, False, False, False, False, True, False]])
        np.testing.assert_array_equal(np.isfinite(values), np.isfinite(depth))
        self.assertEqual(depth[0, 5], 2.0)


    def test_live_support_masks_reused_with_identical_rectification(self) -> None:
        width, height = 80, 48
        y, x = np.indices((height, width), dtype=np.float32)
        maps: dict[str, np.ndarray] = {
            "image_size": np.array([width, height]),
            "map1_x": x - 1.25, "map1_y": y,
            "map2_x": x + 1.25, "map2_y": y + 0.375,
        }
        geometry = LiveGeometry(maps, (width, height), np.eye(4), 0.5)
        processor = LiveProcessor(geometry, {}, Path("."), Path("."), 8, Event())
        rng = np.random.default_rng(1)
        first, second = rng.integers(0, 256, (2, height, 2 * width, 3), dtype=np.uint8)
        initial = processor.prepare(first)
        expected = calibrated_inputs(second[:, :width], second[:, width:], maps, 0.5)
        updated = processor.prepare(second)
        for name, value in expected.items():
            np.testing.assert_array_equal(updated[name], value)
        for name in ("left_support", "right_support"):
            self.assertIs(updated[name], initial[name])
            self.assertTrue(np.any(updated[name] == 0))
            self.assertTrue(np.any(updated[name] == 255))


    def test_existing_calibration_supports_both_size_keys(self) -> None:
        capture = {"physical_order": "left_half_is_left_camera", "rectified": False, "frame_wh": [160, 48]}
        intrinsic = np.array([[100, 0, 39.5], [0, 100, 23.5], [0, 0, 1]], dtype=np.float64)
        extrinsic = {"R": np.eye(3), "T": np.array([-0.1, 0, 0])}
        with TemporaryDirectory() as folder:
            path = Path(folder) / "calibration.npz"
            previous = None
            for key in ("image_size", "image_size_wh"):
                with self.subTest(size_key=key):
                    np.savez(path, K1=intrinsic, K2=intrinsic, D1=np.zeros(5), D2=np.zeros(5),
                             **extrinsic, **{key: np.array([80, 48])})
                    geometry = load_geometry(path, capture, 0.5)
                    self.assertEqual(geometry.native_wh, (80, 48))
                    self.assertEqual(geometry.maps["map1_x"].shape, (48, 80))
                    point = geometry.q @ np.array([20, 12, 5, 1])
                    self.assertAlmostEqual(point[2] / point[3], 1.0)
                    if previous is not None:
                        np.testing.assert_array_equal(previous, geometry.q)
                    previous = geometry.q
            with self.assertRaisesRegex(ValueError, "采集尺寸"):
                load_geometry(path, {**capture, "frame_wh": [320, 96]}, 0.5)

    def test_existing_rectification_reads_either_map_naming_scheme(self) -> None:
        capture = {"physical_order": "left_half_is_left_camera", "rectified": False, "frame_wh": [8, 4]}
        y, x = np.indices((4, 4), dtype=np.float32)
        q = np.eye(4)
        q[3, 2] = 10
        with TemporaryDirectory() as folder:
            path = Path(folder) / "rectification.npz"
            for size_key, sep in (("image_size", "_"), ("image_size_wh", "")):
                with self.subTest(size_key=size_key):
                    maps = {f"map{i}{sep}{axis}": array for i in (1, 2) for axis, array in (("x", x), ("y", y))}
                    np.savez(path, Q=q, **maps, **{size_key: np.array([4, 4])})
                    geometry = load_geometry(path, capture, 1.0)
                    np.testing.assert_array_equal(geometry.maps["map1_x"], x)
                    np.testing.assert_array_equal(geometry.q, q)


if __name__ == "__main__":
    unittest.main()
