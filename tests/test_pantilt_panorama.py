"""Pure-geometry checks for the pan/tilt panorama demo; no hardware or CUDA."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.pantilt_panorama import (
    _voxel_keys,
    camera_rays,
    rotation_matrix,
    transform_points,
    write_ply,
)


class RotationTests(unittest.TestCase):
    def test_identity_at_zero(self) -> None:
        rotation = rotation_matrix(0.0, 0.0, 1, 1)
        np.testing.assert_allclose(rotation, np.eye(3), atol=1e-12)

    def test_positive_pan_turns_right(self) -> None:
        rotation = rotation_matrix(90.0, 0.0, 1, 1)
        forward = rotation @ np.array([0.0, 0.0, 1.0])
        np.testing.assert_allclose(forward, [1.0, 0.0, 0.0], atol=1e-12)

    def test_positive_pitch_tilts_up(self) -> None:
        rotation = rotation_matrix(0.0, 90.0, 1, 1)
        forward = rotation @ np.array([0.0, 0.0, 1.0])
        np.testing.assert_allclose(forward, [0.0, 1.0, 0.0], atol=1e-12)

    def test_sign_reverses_direction(self) -> None:
        positive = rotation_matrix(90.0, 0.0, 1, 1) @ np.array([0.0, 0.0, 1.0])
        negative = rotation_matrix(90.0, 0.0, -1, 1) @ np.array([0.0, 0.0, 1.0])
        np.testing.assert_allclose(positive, -negative, atol=1e-12)


class CameraFrameTests(unittest.TestCase):
    def test_transform_flips_camera_y(self) -> None:
        points = np.zeros((1, 1, 3), dtype=np.float32)
        points[0, 0] = (0.0, 1.0, 2.0)
        world = transform_points(points, np.eye(3))
        np.testing.assert_allclose(world[0, 0], [0.0, -1.0, 2.0], atol=1e-6)

    def test_center_ray_points_forward(self) -> None:
        p1 = np.array([[100.0, 0.0, 50.0, 0.0], [0.0, 100.0, 25.0, 0.0], [0.0, 0.0, 1.0, 0.0]])
        rays = camera_rays(p1, 1.0, 100, 50)
        center = rays[25, 50]
        self.assertGreater(center[2], 0.99)
        self.assertAlmostEqual(float(center[0]), 0.0, places=5)
        self.assertAlmostEqual(float(center[1]), 0.0, places=5)

    def test_rays_are_unit_length(self) -> None:
        p1 = np.array([[100.0, 0.0, 50.0, 0.0], [0.0, 100.0, 25.0, 0.0], [0.0, 0.0, 1.0, 0.0]])
        rays = camera_rays(p1, 1.0, 100, 50)
        np.testing.assert_allclose(np.linalg.norm(rays, axis=2), 1.0, atol=1e-6)


class OutputTests(unittest.TestCase):
    def test_voxel_keys_are_nonnegative(self) -> None:
        points = np.array([[-0.02, 0.01, 0.03], [0.02, -0.01, -0.03]], dtype=np.float32)
        keys = _voxel_keys(points, 0.01)
        self.assertTrue((keys >= 0).all())

    def test_ply_header_and_size(self) -> None:
        points = np.array([[0.0, 0.0, 1.0], [1.0, 2.0, 3.0]], dtype=np.float32)
        colors = np.array([[255, 0, 0], [0, 255, 0]], dtype=np.uint8)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cloud.ply"
            write_ply(path, points, colors)
            payload = path.read_bytes()
        self.assertTrue(payload.startswith(b"ply\nformat binary_little_endian 1.0\n"))
        self.assertIn(b"element vertex 2\n", payload)
        self.assertGreater(len(payload), 100)


if __name__ == "__main__":
    unittest.main()
