"""Dense pan/tilt capture and homography-grid stitching for a depth panorama.

The capture path reuses the pan/tilt and stereo adapters from
``pantilt_panorama``.  The stitching path deliberately does **not** use the
firmware's open-loop pan angle to place clouds; it estimates pairwise image
homographies, builds a maximum-spanning grid of views and warps RGB + depth
onto a common reference canvas.  Small angular steps (high overlap) make the
homography estimates reliable; they do not remove camera translation parallax.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import heapq
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from .camera_io import write_json
from .pantilt_panorama import (
    BgrImage,
    FloatMap,
    PanoramaSettings,
    StereoViewBuilder,
    camera_rays,
    load_geometry,
    load_settings,
    panorama_depth_color,
    read_bgr,
    scan_scene,
    write_bgr,
    write_ply,
)

PointMap = NDArray[np.float32]


@dataclass(frozen=True)
class StitchView:
    """One saved view with image-space pose metadata."""

    index: int
    row: int
    col: int
    pan_cmd_deg: float
    pitch_cmd_deg: float
    pan_deg: float
    pitch_deg: float
    left_bgr: BgrImage
    depth_m: FloatMap


@dataclass(frozen=True)
class Edge:
    """Homography maps the second image into the first image."""

    first: int
    second: int
    second_to_first: NDArray[np.float64]
    inliers: int


@dataclass(frozen=True)
class StitchResult:
    rgb: BgrImage
    depth_m: FloatMap
    p1_canvas: NDArray[np.float64]
    canvas_wh: tuple[int, int]
    coverage: float
    depth_valid: float
    edges: int
    connected_views: int


def _index_path(run_dir: Path, index: int, suffix: str) -> Path | None:
    matches = sorted((run_dir / "views").glob(f"{index:02d}_*{suffix}"))
    return matches[0] if matches else None


def load_stitch_views(run_dir: Path, settings: PanoramaSettings) -> list[StitchView]:
    """Load raw depth where available; otherwise recompute from the raw frame."""
    maps, q, p1 = load_geometry(settings.calibration)
    builder = StereoViewBuilder(maps, q, p1, settings.depth, settings.calibration.scale)
    records: list[dict[str, Any]] = []
    for meta_path in sorted((run_dir / "views").glob("*.json")):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        records.append(meta)
    if not records:
        raise FileNotFoundError(f"没有视角记录：{run_dir / 'views'}")
    pitch_values = sorted({round(float(meta["pitch_cmd_deg"]), 3) for meta in records})
    pan_values = sorted({round(float(meta["pan_cmd_deg"]), 3) for meta in records})
    views: list[StitchView] = []
    for meta in sorted(records, key=lambda item: (float(item["pitch_cmd_deg"]), float(item["pan_cmd_deg"]))):
        index = int(meta["index"])
        left_path = _index_path(run_dir, index, "_left.png")
        if left_path is None:
            continue
        left = read_bgr(left_path)
        if left is None:
            continue
        depth_path = _index_path(run_dir, index, "_depth_m.npy")
        if depth_path is not None:
            depth = np.load(depth_path).astype(np.float32)
        else:
            raw_path = run_dir / "views" / f"{index:02d}_raw.png"
            raw = read_bgr(raw_path)
            if raw is None:
                continue
            _, _, depth, _, _ = builder.build(raw)
        if depth.shape != left.shape[:2]:
            raise ValueError(f"深度与左图尺寸不符：{left_path}")
        depth = np.where(np.isfinite(depth), depth, np.nan).astype(np.float32)
        views.append(StitchView(
            index=index,
            row=pitch_values.index(round(float(meta["pitch_cmd_deg"]), 3)),
            col=pan_values.index(round(float(meta["pan_cmd_deg"]), 3)),
            pan_cmd_deg=float(meta["pan_cmd_deg"]),
            pitch_cmd_deg=float(meta["pitch_cmd_deg"]),
            pan_deg=float(meta["pan_deg"]),
            pitch_deg=float(meta["pitch_deg"]),
            left_bgr=left,
            depth_m=depth,
        ))
    if not views:
        raise RuntimeError("没有可用的视图")
    return views


def estimate_homography(first: BgrImage, second: BgrImage, min_inliers: int = 20,
                        camera_matrix: NDArray[np.float64] | None = None) -> tuple[NDArray[np.float64], int] | None:
    """Return H mapping second pixels to first pixels, plus RANSAC inliers.

    When ``camera_matrix`` is supplied, H is projected to a pure-rotation
    homography ``K R K^-1``.  This removes scale/shear drift in a long chain;
    it cannot remove translation parallax, which is why the scene should be far
    and the angular steps small.
    """
    gray_first = cv2.cvtColor(first, cv2.COLOR_BGR2GRAY)
    gray_second = cv2.cvtColor(second, cv2.COLOR_BGR2GRAY)
    sift = cv2.SIFT_create(nfeatures=4000)
    kp_first, des_first = sift.detectAndCompute(gray_first, None)
    kp_second, des_second = sift.detectAndCompute(gray_second, None)
    if des_first is None or des_second is None:
        return None
    matches = cv2.BFMatcher(cv2.NORM_L2).knnMatch(des_second, des_first, k=2)
    good = [match for match, other in matches if match.distance < 0.75 * other.distance]
    if len(good) < max(8, min_inliers // 2):
        return None
    src = np.float32([kp_second[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([kp_first[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    homography, mask = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
    if homography is None or mask is None:
        return None
    inliers = int(mask.sum())
    if inliers < min_inliers or not np.isfinite(homography).all():
        return None
    if abs(homography[2, 2]) < 1e-9:
        return None
    homography = homography / homography[2, 2]
    if camera_matrix is not None:
        rotation = np.linalg.inv(camera_matrix) @ homography @ camera_matrix
        u, _, vt = np.linalg.svd(rotation)
        rotation = u @ vt
        if np.linalg.det(rotation) < 0:
            u[:, -1] *= -1
            rotation = u @ vt
        homography = camera_matrix @ rotation @ np.linalg.inv(camera_matrix)
        homography = homography / homography[2, 2]
    return homography.astype(np.float64), inliers


def build_edges(views: list[StitchView], min_inliers: int,
                camera_matrix: NDArray[np.float64] | None = None) -> tuple[list[Edge], dict[str, int]]:
    """Estimate horizontal and vertical neighbour homographies."""
    by_cell = {(view.row, view.col): view for view in views}
    rows = sorted({view.row for view in views})
    cols = sorted({view.col for view in views})
    edges: list[Edge] = []
    stats = {"pairs": 0, "failed": 0, "inliers": 0}
    for row in rows:
        for first_col, second_col in zip(cols, cols[1:]):
            first = by_cell.get((row, first_col))
            second = by_cell.get((row, second_col))
            if first is None or second is None:
                continue
            stats["pairs"] += 1
            result = estimate_homography(first.left_bgr, second.left_bgr, min_inliers, camera_matrix)
            if result is None:
                stats["failed"] += 1
                continue
            homography, inliers = result
            edges.append(Edge(first.index, second.index, homography, inliers))
            stats["inliers"] += inliers
    for col in cols:
        for first_row, second_row in zip(rows, rows[1:]):
            first = by_cell.get((first_row, col))
            second = by_cell.get((second_row, col))
            if first is None or second is None:
                continue
            stats["pairs"] += 1
            result = estimate_homography(first.left_bgr, second.left_bgr, min_inliers, camera_matrix)
            if result is None:
                stats["failed"] += 1
                continue
            homography, inliers = result
            edges.append(Edge(first.index, second.index, homography, inliers))
            stats["inliers"] += inliers
    return edges, stats


def compose_transforms(views: list[StitchView], edges: list[Edge]) -> tuple[dict[int, NDArray[np.float64]], dict[int, int], int]:
    """Maximum-spanning BFS from the view nearest the grid centre.

    ``transform[i]`` maps view-i pixels into the reference canvas.  For an edge
    ``first -> second`` with ``H`` mapping second to first, walking first ->
    second gives ``T[second] = T[first] @ H``.
    """
    if not views:
        return {}, {}, -1
    row_center = (min(view.row for view in views) + max(view.row for view in views)) / 2
    col_center = (min(view.col for view in views) + max(view.col for view in views)) / 2
    root = min(views, key=lambda view: (view.row - row_center) ** 2 + (view.col - col_center) ** 2)
    adjacency: dict[int, list[tuple[int, NDArray[np.float64], int]]] = {}
    for edge in edges:
        adjacency.setdefault(edge.first, []).append((edge.second, edge.second_to_first, edge.inliers))
        adjacency.setdefault(edge.second, []).append((edge.first, np.linalg.inv(edge.second_to_first), edge.inliers))
    transform: dict[int, NDArray[np.float64]] = {root.index: np.eye(3)}
    inlier_path: dict[int, int] = {root.index: 10**9}
    queue: list[tuple[int, int, int, NDArray[np.float64]]] = []
    for neighbor, homography, inliers in adjacency.get(root.index, []):
        heapq.heappush(queue, (-inliers, root.index, neighbor, homography))
    while queue:
        negative, current, neighbor, homography = heapq.heappop(queue)
        if neighbor in transform:
            continue
        transform[neighbor] = transform[current] @ homography
        inlier_path[neighbor] = -negative
        for next_neighbor, next_homography, next_inliers in adjacency.get(neighbor, []):
            if next_neighbor not in transform:
                heapq.heappush(queue, (-next_inliers, neighbor, next_neighbor, next_homography))
    return transform, inlier_path, root.index


def _canvas_transform(transforms: dict[int, NDArray[np.float64]], views: list[StitchView],
                      max_wh: tuple[int, int]) -> tuple[dict[int, NDArray[np.float64]], tuple[int, int]]:
    corners: list[NDArray[np.float64]] = []
    by_index = {view.index: view for view in views}
    for index, transform in transforms.items():
        view = by_index.get(index)
        if view is None:
            continue
        height, width = view.left_bgr.shape[:2]
        points = np.float32([[0, 0], [width, 0], [width, height], [0, height]]).reshape(-1, 1, 2)
        corners.append(cv2.perspectiveTransform(points, transform).reshape(-1, 2))
    if not corners:
        raise RuntimeError("没有可变换的视角")
    all_corners = np.vstack(corners)
    minimum = np.floor(all_corners.min(axis=0)).astype(np.float64)
    maximum = np.ceil(all_corners.max(axis=0)).astype(np.float64)
    raw_w = max(1.0, maximum[0] - minimum[0])
    raw_h = max(1.0, maximum[1] - minimum[1])
    scale = min(1.0, max_wh[0] / raw_w, max_wh[1] / raw_h)
    offset_x = -minimum[0] * scale
    offset_y = -minimum[1] * scale
    size = (max(1, int(round(raw_w * scale))), max(1, int(round(raw_h * scale))))
    normalizer = np.array([[scale, 0.0, offset_x], [0.0, scale, offset_y], [0.0, 0.0, 1.0]])
    return {index: normalizer @ transform for index, transform in transforms.items()}, size


def stitch_views(views: list[StitchView], p1: NDArray[np.float64], scale: float,
                 min_inliers: int, max_canvas_wh: tuple[int, int]) -> StitchResult:
    """Warp RGB/depth into a common canvas; RGB feather blend, depth nearest."""
    camera = p1[:3, :3].copy()
    camera[0, 0] *= scale
    camera[1, 1] *= scale
    camera[0, 2] = (p1[0, 2] + 0.5) * scale - 0.5
    camera[1, 2] = (p1[1, 2] + 0.5) * scale - 0.5
    edges, stats = build_edges(views, min_inliers, camera)
    if not edges:
        raise RuntimeError("没有估计出任何有效的相邻 homography；请增加重叠或换有纹理场景")
    transforms, _, root_index = compose_transforms(views, edges)
    transforms, size = _canvas_transform(transforms, views, max_canvas_wh)
    width, height = size
    rgb_sum = np.zeros((height, width, 3), dtype=np.float32)
    weight_sum = np.zeros((height, width), dtype=np.float32)
    depth_min = np.full((height, width), np.inf, dtype=np.float32)
    by_index = {view.index: view for view in views}
    for index, transform in transforms.items():
        view = by_index.get(index)
        if view is None:
            continue
        warped = cv2.warpPerspective(view.left_bgr, transform, size, flags=cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        mask = cv2.warpPerspective(np.full(view.left_bgr.shape[:2], 255, np.uint8), transform, size,
                                   flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        weight = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (31, 31), 0)
        weight[mask == 0] = 0.0
        rgb_sum += warped.astype(np.float32) * weight[..., None]
        weight_sum += weight
        warped_depth = cv2.warpPerspective(view.depth_m, transform, size, flags=cv2.INTER_NEAREST,
                                           borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        valid = np.isfinite(warped_depth) & (warped_depth > 0)
        depth_min[valid] = np.minimum(depth_min[valid], warped_depth[valid])
    occupied = weight_sum > 1e-6
    if not occupied.any():
        raise RuntimeError("画布没有有效像素")
    rgb = np.zeros((height, width, 3), dtype=np.uint8)
    rgb[occupied] = np.clip(rgb_sum[occupied] / weight_sum[occupied, None], 0, 255).astype(np.uint8)
    missing = (~occupied).astype(np.uint8) * 255
    if missing.any():
        rgb = cv2.inpaint(rgb, missing, 3, cv2.INPAINT_TELEA)
    depth = np.where(np.isfinite(depth_min), depth_min, np.nan).astype(np.float32)
    ys, xs = np.where(occupied)
    x0, x1 = max(0, int(xs.min()) - 4), min(width, int(xs.max()) + 5)
    y0, y1 = max(0, int(ys.min()) - 4), min(height, int(ys.max()) + 5)
    rgb = rgb[y0:y1, x0:x1]
    depth = depth[y0:y1, x0:x1]
    root_transform = transforms.get(root_index, np.eye(3))
    scale_canvas = float(root_transform[0, 0])
    p1_canvas = p1.copy()
    p1_canvas[0, 0] *= scale_canvas
    p1_canvas[1, 1] *= scale_canvas
    p1_canvas[0, 2] = scale_canvas * p1[0, 2] + float(root_transform[0, 2]) - x0
    p1_canvas[1, 2] = scale_canvas * p1[1, 2] + float(root_transform[1, 2]) - y0
    coverage = float(np.isfinite(depth).mean()) if depth.size else 0.0
    print(
        f"[stitch] views={len(views)} edges={len(edges)} canvas={width}x{height} "
        f"pairs={stats['pairs']} failed={stats['failed']} mean_inliers={stats['inliers'] / max(1, len(edges)):.1f} "
        f"connected={len(transforms)} depth_valid={coverage:.1%}",
        flush=True,
    )
    return StitchResult(rgb, depth, p1_canvas, (x1 - x0, y1 - y0), coverage, coverage, len(edges), len(transforms))


def panorama_point_cloud(result: StitchResult, p1: NDArray[np.float64],
                         min_m: float, max_m: float) -> tuple[PointMap, NDArray[np.uint8]]:
    """Approximate reference-camera cloud from the warped depth panorama."""
    width, height = result.canvas_wh
    rays = camera_rays(result.p1_canvas, 1.0, width, height)
    valid = np.isfinite(result.depth_m) & (result.depth_m >= min_m) & (result.depth_m <= max_m)
    depth = np.where(valid, result.depth_m, 0.0).astype(np.float32)
    points = rays * (depth / np.maximum(rays[..., 2], 1e-6))[..., None]
    points[..., 1] *= -1.0
    sample = np.zeros_like(valid)
    sample[::2, ::2] = True
    mask = valid & sample
    return np.asarray(points[mask], dtype=np.float32), result.rgb[mask][:, ::-1]


def _strip_mosaic(images: list[BgrImage], target_width: int) -> BgrImage:
    """Fallback row: central strip of each view, no overlap ghosting."""
    strip_width = max(1, target_width // max(1, len(images)))
    strips: list[BgrImage] = []
    for image in images:
        height, width = image.shape[:2]
        x0 = max(0, (width - strip_width) // 2)
        strips.append(image[:, x0:x0 + strip_width])
    row = np.hstack(strips)
    if row.shape[1] != target_width:
        row = cv2.resize(row, (target_width, max(1, int(row.shape[0] * target_width / row.shape[1]))),
                         interpolation=cv2.INTER_AREA)
    return row


def _stitch_row(images: list[BgrImage]) -> tuple[BgrImage, bool]:
    """Stitch one row with OpenCV; return the image and whether stitching succeeded."""
    if len(images) == 1:
        return images[0], True
    stitcher = cv2.Stitcher_create(cv2.STITCHER_PANORAMA)
    try:
        status, panorama = stitcher.stitch(images)
    except cv2.error:
        status, panorama = 1, None
    if status == 0 and panorama is not None:
        return panorama, True
    return np.hstack(images), False


def stitch_rows_run(run_dir: Path, settings: PanoramaSettings) -> dict[str, Any]:
    """Reliable fallback: stitch each pitch row, then stack rows vertically.

    RGB rows use OpenCV Stitcher.  Depth rows stitch the fixed-palette views;
    if that fails, the row is a central-strip mosaic.  This is a pan/tilt
    panorama of rows, not a single bundle-adjusted metric panorama.
    """
    views = load_stitch_views(run_dir, settings)
    rows: dict[int, list[StitchView]] = {}
    for view in views:
        rows.setdefault(view.row, []).append(view)
    row_images: list[tuple[int, list[BgrImage], BgrImage, bool]] = []
    for row in sorted(rows):
        ordered = sorted(rows[row], key=lambda view: view.col)
        images = [view.left_bgr for view in ordered]
        stitched, ok = _stitch_row(images)
        row_images.append((row, images, stitched, ok))
    good_widths = [image.shape[1] for _, _, image, ok in row_images if ok]
    target_width = int(np.median(good_widths)) if good_widths else 1600
    rgb_rows: list[BgrImage] = []
    depth_rows: list[BgrImage] = []
    for row, images, stitched, ok in row_images:
        if ok:
            rgb_row = stitched
        else:
            rgb_row = _strip_mosaic(images, target_width)
        ordered = sorted(rows[row], key=lambda view: view.col)
        depth_images = [
            panorama_depth_color(view.depth_m, settings.depth.min_m, settings.depth.max_m)
            for view in ordered
        ]
        depth_row, depth_ok = _stitch_row(depth_images)
        if not depth_ok:
            depth_row = _strip_mosaic(depth_images, target_width)
        rgb_rows.append(rgb_row)
        depth_rows.append(depth_row)
    width = target_width
    rgb_parts: list[BgrImage] = []
    depth_parts: list[BgrImage] = []
    for image in rgb_rows:
        scale = width / image.shape[1]
        rgb_parts.append(cv2.resize(image, (width, max(1, int(image.shape[0] * scale))),
                                    interpolation=cv2.INTER_AREA))
    for image in depth_rows:
        scale = width / image.shape[1]
        depth_parts.append(cv2.resize(image, (width, max(1, int(image.shape[0] * scale))),
                                      interpolation=cv2.INTER_NEAREST))
    rgb = np.vstack(rgb_parts)
    depth = np.vstack(depth_parts)
    write_bgr(run_dir / "panorama_rgb.png", rgb)
    write_bgr(run_dir / "panorama_depth.png", depth)
    summary = {
        "run_dir": str(run_dir),
        "mode": "rows",
        "views": len(views),
        "rows": len(rgb_rows),
        "canvas_wh": [int(rgb.shape[1]), int(rgb.shape[0])],
        "calibration_status": settings.calibration.selector_status,
        "warning": "分行 RGB 全景 + 分行深度；不是单一米制全景" if settings.calibration.allow_diagnostic else None,
    }
    write_json(run_dir / "stitch_summary.json", summary)
    return summary


def stitch_run(run_dir: Path, settings: PanoramaSettings, max_canvas_wh: tuple[int, int],
               min_inliers: int, mode: str = "rows") -> dict[str, Any]:
    """Load saved views, stitch, write panorama RGB/depth, PLY and summary."""
    if mode == "rows":
        return stitch_rows_run(run_dir, settings)
    _, _, p1 = load_geometry(settings.calibration)
    views = load_stitch_views(run_dir, settings)
    result = stitch_views(views, p1, settings.calibration.scale, min_inliers, max_canvas_wh)
    depth_color = panorama_depth_color(result.depth_m, settings.depth.min_m, settings.depth.max_m)
    write_bgr(run_dir / "panorama_rgb.png", result.rgb)
    write_bgr(run_dir / "panorama_depth.png", depth_color)
    points, colors = panorama_point_cloud(result, p1, settings.depth.min_m, settings.depth.max_m)
    write_ply(run_dir / "panorama_pointcloud.ply", points, colors)
    summary = {
        "run_dir": str(run_dir),
        "views": len(views),
        "edges": result.edges,
        "connected_views": result.connected_views,
        "canvas_wh": list(result.canvas_wh),
        "depth_valid": result.depth_valid,
        "points": int(len(points)),
        "mode": "grid",
        "calibration_status": settings.calibration.selector_status,
        "warning": "演示几何；未做独立距离精度验收" if settings.calibration.allow_diagnostic else None,
    }
    write_json(run_dir / "stitch_summary.json", summary)
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="密集云台双目采集与 homography 全景深度拼接")
    parser.add_argument("--config", type=Path, default=Path("config/pantilt_dense.local.json"))
    sub = parser.add_subparsers(dest="command", required=True)
    capture = sub.add_parser("capture", help="按 config 的网格采集")
    capture.add_argument("--max-views", type=int, default=None)
    capture.add_argument("--dry-run", action="store_true")
    stitch = sub.add_parser("stitch", help="对已有采集目录拼接")
    stitch.add_argument("--run-dir", type=Path, required=True)
    stitch.add_argument("--mode", choices=("rows", "grid"), default="rows")
    stitch.add_argument("--max-canvas", type=int, nargs=2, default=None, metavar=("W", "H"))
    stitch.add_argument("--min-inliers", type=int, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = load_settings(args.config)
    raw_config = json.loads(args.config.read_text(encoding="utf-8"))
    stitch_config = raw_config.get("stitch", {})
    max_canvas = tuple(args.max_canvas) if getattr(args, "max_canvas", None) else tuple(
        int(value) for value in stitch_config.get("max_canvas_wh", [6000, 3000])
    )
    min_inliers = args.min_inliers if getattr(args, "min_inliers", None) is not None else int(
        stitch_config.get("min_inliers", 20)
    )
    if args.command == "capture":
        if args.dry_run:
            print(json.dumps({
                "pan": settings.scan.pan_deg,
                "pitch": settings.scan.pitch_deg,
                "views": len(settings.scan.pan_deg) * len(settings.scan.pitch_deg),
                "output_root": str(settings.output_root),
            }, ensure_ascii=False, indent=2))
            return 0
        run_dir, views, timing = scan_scene(settings, max_views=args.max_views)
        print(json.dumps({"run_dir": str(run_dir), "views": len(views), "timing": timing},
                         ensure_ascii=False, indent=2))
        return 0
    summary = stitch_run(args.run_dir.resolve(), settings, (int(max_canvas[0]), int(max_canvas[1])),
                         min_inliers, args.mode)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
