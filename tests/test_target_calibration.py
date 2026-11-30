"""Synthetic checks for mixed-target calibration and live NPZ compatibility."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from numpy.typing import NDArray

from src.live_depth import load_geometry
from src.model import AsymmetricCircleGridSpec, ChessboardSpec, TargetSpec
from src.target_calibration import (
    BoardDetection,
    PairDetection,
    StereoCalibration,
    calibrate_stereo,
    detect_target_pair,
    save_calibration,
)
from src.target_rectification import StereoRectification, build_rectification, save_rectification


class TargetCalibrationTests(unittest.TestCase):
    def test_circle_grid_recovers_order_after_180_degree_rotation(self) -> None:
        target: AsymmetricCircleGridSpec = AsymmetricCircleGridSpec(8, 6, 0.017, 0.0135)
        expected: NDArray[np.float32] = target.object_points()[:, :2] / 0.017 * 50 + 75
        image: NDArray[np.uint8] = np.full((501, 701), 255, dtype=np.uint8)
        for x, y in expected:
            cv2.circle(image, (round(float(x)), round(float(y))), 15, 0, -1)
        rotated: NDArray[np.uint8] = cv2.rotate(image, cv2.ROTATE_180)
        detected = detect_target_pair("synthetic", image, rotated, target)
        self.assertIsNotNone(detected)
        assert detected is not None
        np.testing.assert_allclose(detected.left.corners_px, expected, atol=0.1)
        np.testing.assert_allclose(detected.right.corners_px, np.array([700, 500]) - expected, atol=0.1)

    def test_mixed_targets_export_maps_compatible_with_live_demo(self) -> None:
        size: tuple[int, int] = (640, 480)
        k: NDArray[np.float64] = np.array([[800., 0., 320.], [0., 810., 240.], [0., 0., 1.]])
        d: NDArray[np.float64] = np.zeros(5)
        baseline: NDArray[np.float64] = np.array([0.12, 0., 0.])
        targets: tuple[tuple[str, TargetSpec], ...] = (
            ("chessboard", ChessboardSpec(9, 6, 0.021)),
            ("asymmetric_circle_grid", AsymmetricCircleGridSpec(8, 6, 0.017, 0.0135)),
        )
        rng: np.random.Generator = np.random.default_rng(1415)
        detections: list[PairDetection] = []
        for index in range(16):
            name, spec = targets[index % len(targets)]
            points: NDArray[np.float32] = spec.object_points()
            rotation: NDArray[np.float64] = rng.uniform(-0.35, 0.35, 3)
            shift: NDArray[np.float64] = rng.uniform((-.08, -.09, .75), (.06, .03, 1.1))
            left: NDArray[np.float32] = cv2.projectPoints(points, rotation, shift, k, d)[0].reshape(-1, 2)
            right: NDArray[np.float32] = cv2.projectPoints(points, rotation, shift - baseline, k, d)[0].reshape(-1, 2)
            method = "classic" if name == "chessboard" else "blob"
            detections.append(PairDetection(str(index), name, points,
                                            BoardDetection(left, method), BoardDetection(right, method)))

        calibration: StereoCalibration = calibrate_stereo(detections, size)
        self.assertAlmostEqual(calibration.baseline_m, 0.12, places=4)
        self.assertLess(calibration.rms_px, 0.001)
        maps: StereoRectification = build_rectification(calibration)
        with TemporaryDirectory() as folder:
            calibration_path: Path = Path(folder) / "calibration.npz"
            rectification_path: Path = Path(folder) / "rectification.npz"
            save_calibration(calibration_path, calibration)
            save_rectification(rectification_path, maps, calibration_source=calibration_path.name)
            capture: dict[str, object] = {
                "physical_order": "left_half_is_left_camera",
                "rectified": False,
                "frame_wh": [1280, 480],
            }
            for path in (calibration_path, rectification_path):
                geometry = load_geometry(path, capture, 1.0)
                self.assertEqual(geometry.native_wh, size)
                np.testing.assert_allclose(geometry.q, maps.q)
                np.testing.assert_array_equal(geometry.maps["map1_x"], maps.map_left_x)
