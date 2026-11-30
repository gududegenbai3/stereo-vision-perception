"""Logic tests for dense capture/stitch helpers; no camera or serial access."""

from __future__ import annotations

import unittest

import numpy as np

from src.pantilt_dense import Edge, StitchView, _strip_mosaic, _canvas_transform, compose_transforms


def make_view(index: int, row: int, col: int) -> StitchView:
    image = np.zeros((20, 30, 3), dtype=np.uint8)
    depth = np.ones((20, 30), dtype=np.float32)
    return StitchView(index, row, col, float(col * 10), float(row * 10), float(col * 10), float(row * 10), image, depth)


class GraphTests(unittest.TestCase):
    def test_translation_edge_composes_to_second(self) -> None:
        views = [make_view(1, 0, 0), make_view(2, 0, 1)]
        translation = np.array([[1.0, 0.0, 10.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        edges = [Edge(1, 2, translation, 100)]
        transforms, _, root = compose_transforms(views, edges)
        self.assertEqual(root, 1)
        np.testing.assert_allclose(transforms[2], translation, atol=1e-12)

    def test_canvas_identity_is_image_sized(self) -> None:
        views = [make_view(1, 0, 0)]
        transforms = {1: np.eye(3)}
        _, size = _canvas_transform(transforms, views, (1000, 1000))
        self.assertEqual(size, (30, 20))

    def test_strip_mosaic_has_requested_width(self) -> None:
        images = [np.zeros((20, 30, 3), dtype=np.uint8) for _ in range(3)]
        row = _strip_mosaic(images, 90)
        self.assertEqual(row.shape[1], 90)
        self.assertEqual(row.shape[0], 20)


if __name__ == "__main__":
    unittest.main()
