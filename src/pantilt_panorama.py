"""Pan/tilt stereo panorama capture, depth fusion and 3-D reconstruction demo.

The module deliberately keeps the hardware adapters at the edge:

* ``Gimbal`` speaks the ASCII line protocol of ``pantilt-servo-driver``.
* ``FrameGrabber`` consumes native side-by-side BGR frames from FFmpeg.
* ``StereoViewBuilder`` applies the existing fixed rectification and SGBM code.
* Pure functions build the panorama, coloured point cloud and turntable render.

The calibration selector may be marked diagnostic.  In that case the caller
must opt in explicitly; the output records the warning and is not a metrology
claim.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
from datetime import datetime
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
from threading import Event, Thread
from time import perf_counter, sleep
from typing import Any, Iterable

import cv2
import numpy as np
from numpy.typing import NDArray

from .camera_io import calibrated_inputs, digest, sgbm_predict, write_json
from .live_depth import make_depth, scaled_q
from .live_source import LatestFrame, read_raw_frames

BgrImage = NDArray[np.uint8]  # H x W x 3 BGR, 0-255
FloatMap = NDArray[np.float32]  # H x W, pixels or metres
PointMap = NDArray[np.float32]  # H x W x 3, metres in the camera frame
BoolMap = NDArray[np.bool_]  # H x W


def read_bgr(path: Path) -> BgrImage | None:
    """Decode a BGR image through bytes so non-ASCII Windows paths work."""
    try:
        data: NDArray[np.uint8] = np.fromfile(path, dtype=np.uint8)
    except OSError:
        return None
    if data.size == 0:
        return None
    decoded = cv2.imdecode(data, cv2.IMREAD_COLOR)
    return None if decoded is None else np.asarray(decoded, dtype=np.uint8)


def write_bgr(path: Path, image: BgrImage) -> None:
    """Encode a BGR image through bytes so non-ASCII Windows paths work."""
    suffix = path.suffix or ".png"
    written, buffer = cv2.imencode(suffix, image)
    if not written:
        raise OSError(f"Could not encode {path}")
    buffer.tofile(path)


@dataclass(frozen=True)
class CaptureSettings:
    device_name: str
    ffmpeg_path: Path
    frame_wh: tuple[int, int]
    fps: int
    warmup_frames: int
    select_frames: int


@dataclass(frozen=True)
class CalibrationSettings:
    selector: Path
    rectification: Path
    image_size_wh: tuple[int, int]
    scale: float
    selector_status: str
    allow_diagnostic: bool


@dataclass(frozen=True)
class ScanSettings:
    pan_deg: tuple[float, ...]
    pitch_deg: tuple[float, ...]
    pan_speed_dps: float
    pan_min_command_dps: float
    pan_tolerance_deg: float
    pan_interval_s: float
    pitch_speed_dps: float
    settle_s: float
    start_delay_s: float


@dataclass(frozen=True)
class DepthSettings:
    max_disparity: int
    min_m: float
    max_m: float
    median_ksize: int
    min_component_px: int
    sgbm: dict[str, Any]


@dataclass(frozen=True)
class PanoramaSettings:
    port: str
    baud: int
    driver_root: Path
    capture: CaptureSettings
    calibration: CalibrationSettings
    scan: ScanSettings
    depth: DepthSettings
    output_root: Path
    pan_sign: int | None
    pitch_sign: int | None
    pixels_per_degree: float
    inpaint_radius_px: int
    render_frames: int
    render_fps: int
    render_size_wh: tuple[int, int]
    max_render_points: int


@dataclass(frozen=True)
class View:
    """One pose and its rectified left image, depth and camera-frame points."""

    index: int
    pan_cmd_deg: float
    pitch_cmd_deg: float
    pan_deg: float
    pitch_deg: float
    flags: int
    left_bgr: BgrImage
    disparity_px: FloatMap
    depth_m: FloatMap
    valid: BoolMap
    points_cam_m: PointMap
    capture_ms: float
    analyze_ms: float


def _resolve(base: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (base / path).resolve()


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def load_settings(path: Path) -> PanoramaSettings:
    """Parse JSON, verify the selector hash and keep configuration out of algorithms."""
    base = path.parent
    raw: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    capture_raw = raw["capture"]
    frame_wh = tuple(int(v) for v in capture_raw["frame_wh"])
    _require(len(frame_wh) == 2 and frame_wh[0] > 0 and frame_wh[1] > 0, "无效的 frame_wh")
    capture = CaptureSettings(
        device_name=str(capture_raw["device_name"]),
        ffmpeg_path=_resolve(base, str(capture_raw["ffmpeg_path"])),
        frame_wh=(frame_wh[0], frame_wh[1]),
        fps=int(capture_raw["fps"]),
        warmup_frames=int(capture_raw["warmup_frames"]),
        select_frames=int(capture_raw["select_frames"]),
    )
    _require(capture.fps > 0 and capture.warmup_frames >= 1 and capture.select_frames >= 1,
             "采集帧数或 FPS 无效")

    cal_raw = raw["calibration"]
    selector_path = _resolve(base, str(cal_raw["selector"]))
    selector: dict[str, Any] = json.loads(selector_path.read_text(encoding="utf-8"))
    rectification = _resolve(selector_path.parent, str(selector["rectification_npz"]))
    image_size_wh = tuple(int(v) for v in selector["image_size_wh"])
    _require(len(image_size_wh) == 2, "标定图像尺寸无效")
    _require(capture.frame_wh == (image_size_wh[0] * 2, image_size_wh[1]),
             "相机拼接尺寸与标定尺寸不一致")
    status = str(selector.get("status", ""))
    allow_diagnostic = bool(cal_raw.get("allow_diagnostic", False))
    if status != "display_calibration_independently_checked_geometry_only" and not allow_diagnostic:
        raise ValueError(f"标定状态不是独立检查通过：{status}")
    expected = str(selector.get("rectification_sha256", ""))
    _require(bool(expected) and digest(rectification) == expected, "校正文件哈希不匹配")
    scale = float(cal_raw["scale"])
    _require(scale in (0.5, 1.0), "本 demo 只支持半尺寸或原尺寸")
    calibration = CalibrationSettings(
        selector=selector_path,
        rectification=rectification,
        image_size_wh=(image_size_wh[0], image_size_wh[1]),
        scale=scale,
        selector_status=status,
        allow_diagnostic=allow_diagnostic,
    )

    scan_raw = raw["scan"]
    pan_deg = tuple(float(v) for v in scan_raw["pan_deg"])
    pitch_deg = tuple(float(v) for v in scan_raw["pitch_deg"])
    _require(bool(pan_deg) and bool(pitch_deg), "扫描网格不能为空")
    _require(all(-60.0 <= v <= 60.0 for v in pan_deg), "pan 目标须在 ±60° 内")
    _require(all(0.0 <= v <= 60.0 for v in pitch_deg), "pitch 目标须在 0–60° 内")
    scan = ScanSettings(
        pan_deg=pan_deg,
        pitch_deg=pitch_deg,
        pan_speed_dps=float(scan_raw["pan_speed_dps"]),
        pan_min_command_dps=float(scan_raw["pan_min_command_dps"]),
        pan_tolerance_deg=float(scan_raw["pan_tolerance_deg"]),
        pan_interval_s=float(scan_raw["pan_interval_s"]),
        pitch_speed_dps=float(scan_raw["pitch_speed_dps"]),
        settle_s=float(scan_raw["settle_s"]),
        start_delay_s=float(scan_raw.get("start_delay_s", 0.0)),
    )
    _require(scan.pan_speed_dps > 0 and scan.pan_min_command_dps > 0, "pan 速度必须为正")
    _require(scan.pan_min_command_dps <= scan.pan_speed_dps, "pan 最小命令不能大于最大速度")
    _require(0 < scan.pan_tolerance_deg < 10 and 0 < scan.pan_interval_s < 0.5, "pan 控制参数越界")
    _require(scan.pitch_speed_dps > 0 and scan.settle_s >= 0, "pitch 速度或稳定时间无效")
    _require(0 <= scan.start_delay_s <= 60, "start_delay_s 越界")

    depth_raw = raw["depth"]
    depth = DepthSettings(
        max_disparity=int(depth_raw["max_disparity"]),
        min_m=float(depth_raw["min_m"]),
        max_m=float(depth_raw["max_m"]),
        median_ksize=int(depth_raw["median_ksize"]),
        min_component_px=int(depth_raw["min_component_px"]),
        sgbm=dict(depth_raw["sgbm"]),
    )
    _require(depth.max_disparity >= 16 and depth.max_disparity % 16 == 0,
             "max_disparity 必须是 16 的正整数倍")
    _require(0 < depth.min_m < depth.max_m, "深度范围无效")
    _require(depth.median_ksize in (3, 5), "median_ksize 只能是 3 或 5")
    _require(depth.min_component_px >= 0, "最小连通域不能为负")
    _require(depth.sgbm.get("mode") == "SGBM" and depth.sgbm.get("input") == "gray",
             "demo 固定使用灰度 SGBM")

    panorama_raw = raw["panorama"]
    render_raw = raw["render"]
    pixels_per_degree = float(panorama_raw["pixels_per_degree"])
    _require(2.0 <= pixels_per_degree <= 20.0, "全景分辨率越界")
    render_size = tuple(int(v) for v in render_raw["size_wh"])
    _require(len(render_size) == 2 and render_size[0] > 0 and render_size[1] > 0,
             "渲染尺寸无效")

    pan_sign = raw.get("pan_sign")
    pitch_sign = raw.get("pitch_sign")
    for value, name in ((pan_sign, "pan_sign"), (pitch_sign, "pitch_sign")):
        if value is not None:
            _require(int(value) in (-1, 1) and int(value) == float(value), f"{name} 只能是 ±1")

    return PanoramaSettings(
        port=str(raw["port"]),
        baud=int(raw.get("baud", 115200)),
        driver_root=_resolve(base, str(raw["driver_root"])),
        capture=capture,
        calibration=calibration,
        scan=scan,
        depth=depth,
        output_root=_resolve(base, str(raw["output_root"])),
        pan_sign=None if pan_sign is None else int(pan_sign),
        pitch_sign=None if pitch_sign is None else int(pitch_sign),
        pixels_per_degree=pixels_per_degree,
        inpaint_radius_px=int(panorama_raw["inpaint_radius_px"]),
        render_frames=int(render_raw["frames"]),
        render_fps=int(render_raw["fps"]),
        render_size_wh=(render_size[0], render_size[1]),
        max_render_points=int(render_raw["max_render_points"]),
    )


def load_geometry(settings: CalibrationSettings) -> tuple[dict[str, NDArray[Any]], NDArray[np.float64], NDArray[np.float64]]:
    """Load maps, metre Q and rectified left projection matrix; verify shapes."""
    with np.load(settings.rectification, allow_pickle=False) as data:
        maps: dict[str, NDArray[Any]] = {
            name: data[name] for name in ("image_size", "map1_x", "map1_y", "map2_x", "map2_y")
        }
        q: NDArray[np.float64] = scaled_q(np.asarray(data["Q"], dtype=np.float64), settings.scale)
        p1: NDArray[np.float64] = np.asarray(data["P1"], dtype=np.float64)
    width, height = settings.image_size_wh
    _require(tuple(int(v) for v in maps["image_size"]) == (width, height), "校正图像尺寸不符")
    for name in ("map1_x", "map1_y", "map2_x", "map2_y"):
        values = maps[name]
        _require(values.shape == (height, width) and values.dtype == np.float32,
                 f"{name} 的形状或类型不符")
        _require(bool(np.isfinite(values).all()), f"{name} 含非有限值")
    _require(p1.shape == (3, 4) and np.isfinite(p1).all(), "P1 无效")
    return maps, q, p1


def rotation_matrix(pan_deg: float, pitch_deg: float, pan_sign: int, pitch_sign: int) -> NDArray[np.float64]:
    """Gimbal rotation in a right-handed X-right, Y-up, Z-forward world frame.

    A positive pan turns right; a positive pitch tilts up.  The camera-frame
    ``y`` axis points down, so callers convert ``(x, y, z)`` to ``(x, -y, z)``
    before applying this matrix.
    """
    yaw = math.radians(pan_sign * pan_deg)
    tilt = math.radians(pitch_sign * pitch_deg)
    cy, sy = math.cos(yaw), math.sin(yaw)
    ct, st = math.cos(tilt), math.sin(tilt)
    rotate_y = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    rotate_x = np.array([[1.0, 0.0, 0.0], [0.0, ct, st], [0.0, -st, ct]], dtype=np.float64)
    return rotate_y @ rotate_x


def transform_points(points_cam_m: PointMap, rotation: NDArray[np.float64]) -> PointMap:
    """Camera (x right, y down, z forward) to world (x right, y up, z forward)."""
    if points_cam_m.ndim != 3 or points_cam_m.shape[2] != 3:
        raise ValueError("points_cam_m must be H x W x 3")
    converted: NDArray[np.float32] = points_cam_m.copy()
    converted[..., 1] *= -1.0
    return np.asarray(converted @ rotation.T, dtype=np.float32)


def camera_rays(p1: NDArray[np.float64], scale: float, width: int, height: int) -> NDArray[np.float32]:
    """Unit rays in the rectified left camera frame, shape H x W x 3."""
    _require(p1.shape == (3, 4) and scale > 0, "P1 或 scale 无效")
    u_native = (np.arange(width, dtype=np.float64) + 0.5) / scale - 0.5
    v_native = (np.arange(height, dtype=np.float64) + 0.5) / scale - 0.5
    x = (u_native - p1[0, 2]) / p1[0, 0]
    y = (v_native - p1[1, 2]) / p1[1, 1]
    grid_x, grid_y = np.meshgrid(x, y)
    rays = np.stack((grid_x, grid_y, np.ones_like(grid_x)), axis=-1)
    rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
    return np.asarray(rays, dtype=np.float32)


def world_rays(rays_cam: NDArray[np.float32], rotation: NDArray[np.float64]) -> NDArray[np.float32]:
    """Rotate unit camera rays into the gimbal world frame."""
    converted: NDArray[np.float32] = rays_cam.copy()
    converted[..., 1] *= -1.0
    result: NDArray[np.float32] = np.asarray(converted @ rotation.T, dtype=np.float32)
    result /= np.maximum(np.linalg.norm(result, axis=-1, keepdims=True), 1e-9)
    return result


class StereoViewBuilder:
    """Fixed maps + SGBM + depth filtering; no scene-specific fitting."""

    def __init__(self, maps: dict[str, NDArray[Any]], q: NDArray[np.float64],
                 p1: NDArray[np.float64], settings: DepthSettings, scale: float) -> None:
        self.maps = maps
        self.q = q
        self.p1 = p1
        self.settings = settings
        self.scale = scale
        self.support_masks: dict[str, NDArray[np.uint8]] | None = None

    def build(self, raw: BgrImage) -> tuple[BgrImage, FloatMap, FloatMap, BoolMap, PointMap]:
        width, height = (int(v) for v in self.maps["image_size"])
        if raw.shape != (height, width * 2, 3) or raw.dtype != np.uint8:
            raise ValueError("原始双目拼接帧形状或类型不符")
        inputs = calibrated_inputs(
            raw[:, :width], raw[:, width:], self.maps, self.scale,
            support_masks=self.support_masks,
        )
        if self.support_masks is None:
            self.support_masks = {key: inputs[key] for key in ("left_support", "right_support")}
        arrays = {side: cv2.cvtColor(inputs[side], cv2.COLOR_BGR2RGB) for side in ("left", "right")}
        started = perf_counter()
        disparity = sgbm_predict(arrays, self.settings.sgbm, self.settings.max_disparity)
        disparity, depth = make_depth(disparity, inputs, self.q, self.settings.max_disparity)
        valid = np.isfinite(depth) & (depth >= self.settings.min_m) & (depth <= self.settings.max_m)
        if self.settings.median_ksize:
            filled = np.where(valid, depth, 0.0).astype(np.float32)
            median = cv2.medianBlur(filled, self.settings.median_ksize)
            valid &= median > 0.0
        if self.settings.min_component_px:
            count, labels, stats, _ = cv2.connectedComponentsWithStats(valid.astype(np.uint8), 8)
            keep = [index for index in range(1, count)
                    if int(stats[index, cv2.CC_STAT_AREA]) >= self.settings.min_component_px]
            valid = np.isin(labels, keep) if keep else np.zeros_like(valid, dtype=bool)
        points = cv2.reprojectImageTo3D(np.where(valid, disparity, 0.0).astype(np.float32), self.q)
        points[~valid] = np.nan
        disparity = np.where(valid, disparity, np.nan).astype(np.float32)
        depth = np.where(valid, depth, np.nan).astype(np.float32)
        return inputs["left"], disparity, depth, valid, np.asarray(points, dtype=np.float32)


class FrameGrabber:
    """One FFmpeg process; callers take the sharpest recent complete BGR frame."""

    def __init__(self, settings: CaptureSettings, log_path: Path) -> None:
        self.settings = settings
        self.log_path = log_path
        self.latest = LatestFrame()
        self.stop = Event()
        self.process: subprocess.Popen[bytes] | None = None
        self.thread: Thread | None = None
        self.stderr: Any = None

    def start(self) -> None:
        ffmpeg = shutil.which(str(self.settings.ffmpeg_path))
        if ffmpeg is None:
            raise FileNotFoundError(f"找不到 FFmpeg：{self.settings.ffmpeg_path}")
        width, height = self.settings.frame_wh
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.stderr = self.log_path.open("ab", buffering=0)
        command: list[str] = [
            ffmpeg, "-hide_banner", "-nostdin", "-loglevel", "warning",
            "-f", "dshow", "-rtbufsize", "128M", "-video_size", f"{width}x{height}",
            "-framerate", str(self.settings.fps), "-vcodec", "mjpeg",
            "-i", f"video={self.settings.device_name}",
            "-an", "-vf", f"settb=expr=1/{self.settings.fps},setpts=N",
            "-enc_time_base", f"1:{self.settings.fps}",
            "-fps_mode", "passthrough", "-pix_fmt", "bgr24", "-f", "rawvideo", "pipe:1",
        ]
        self.process = subprocess.Popen(
            command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=self.stderr,
            bufsize=0, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if self.process.stdout is None:
            raise RuntimeError("无法读取 FFmpeg 输出")
        self.thread = Thread(
            target=read_raw_frames,
            args=(self.process.stdout, self.settings.frame_wh, self.latest, self.stop),
            daemon=True,
        )
        self.thread.start()

    def capture(self) -> BgrImage:
        """Discard warm-up frames, then pick the sharpest of a short burst."""
        frame = self.latest.snapshot()[0]
        sequence = frame.sequence if frame is not None else 0
        selected: list[BgrImage] = []
        for index in range(self.settings.warmup_frames + self.settings.select_frames):
            received = self.latest.wait_after(sequence, timeout=3.0)
            if received is None:
                raise TimeoutError("等待相机帧超时；查看 camera.stderr.log")
            sequence = received.sequence
            if index >= self.settings.warmup_frames:
                selected.append(received.image.copy())
        if not selected:
            raise RuntimeError("没有采到候选帧")
        width = self.settings.frame_wh[0] // 2
        sharpness = [
            float(cv2.Laplacian(cv2.cvtColor(image[:, :width], cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
            for image in selected
        ]
        return selected[int(np.argmax(sharpness))]

    def close(self) -> None:
        self.stop.set()
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(2)
            except subprocess.TimeoutExpired:
                self.process.kill()
        if self.thread is not None:
            self.thread.join(1)
        if self.stderr is not None:
            self.stderr.close()
        self.process = None
        self.thread = None
        self.stderr = None


class Gimbal:
    """Small, typed adapter around ``pantilt_protocol.PantiltLink``.

    Pan is a velocity servo with no encoder.  Low commands can sit inside the
    mechanical/electrical deadband, so the controller uses short bursts at or
    above ``pan_min_command_dps`` and records the firmware's own angle estimate.
    """

    def __init__(self, port: str, baud: int, driver_root: Path) -> None:
        host = driver_root / "host"
        if not host.is_dir():
            raise FileNotFoundError(f"找不到云台 host 目录：{host}")
        sys.path.insert(0, str(host))
        from pantilt_protocol import PantiltLink  # type: ignore

        self.link = PantiltLink(port, baud, timeout=3.0)
        self.pan_min_command_dps = 60.0
        self.pan_speed_dps = 80.0
        self.pan_tolerance_deg = 2.0
        self.pan_interval_s = 0.05
        self.pitch_speed_dps = 25.0

    def configure(self, scan: ScanSettings) -> None:
        self.pan_min_command_dps = scan.pan_min_command_dps
        self.pan_speed_dps = scan.pan_speed_dps
        self.pan_tolerance_deg = scan.pan_tolerance_deg
        self.pan_interval_s = scan.pan_interval_s
        self.pitch_speed_dps = scan.pitch_speed_dps

    def prepare(self) -> dict[str, float]:
        cal = self.link.cal_get()
        pitch_max = min(57.0, float(cal["pitch_max_deg"]))
        self.link.telemetry(False)
        self.link.stop()
        self.link.set_limits(-62.0, 62.0, 0.0, pitch_max)
        self.link.stop()
        self.link.home()
        sleep(0.5)
        self.link.zero(0.0)
        self.link.pitch(0.0, self.pitch_speed_dps)
        self._wait_pitch(0.0)
        return cal

    def _wait_pitch(self, target: float) -> float:
        deadline = perf_counter() + 8.0
        while perf_counter() < deadline:
            state = self.link.get_state()
            if abs(state.pitch_deg - target) <= 0.8 and abs(state.pitch_dps) < 1.0:
                return float(state.pitch_deg)
            sleep(0.1)
        raise TimeoutError(f"pitch 未在 8 s 内到达 {target:.1f}°")

    def move_pitch(self, target: float) -> float:
        self.link.pitch(target, self.pitch_speed_dps)
        return self._wait_pitch(target)

    def move_pan(self, target: float) -> float:
        self.link.pan(0.0)
        sleep(0.15)
        state = self.link.get_state()
        for _ in range(500):
            error = target - float(state.pan_deg)
            if abs(error) <= self.pan_tolerance_deg:
                self.link.stop()
                sleep(0.25)
                return float(self.link.get_state().pan_deg)
            command = max(-self.pan_speed_dps, min(self.pan_speed_dps, 2.5 * error))
            if abs(command) < self.pan_min_command_dps:
                command = math.copysign(self.pan_min_command_dps, error)
            self.link.pan(command)
            sleep(self.pan_interval_s)
            state = self.link.get_state()
            if state.flags & 0x02:
                self.link.stop()
                break
        self.link.stop()
        sleep(0.25)
        return float(self.link.get_state().pan_deg)

    def state(self) -> Any:
        return self.link.get_state()

    def park(self) -> None:
        try:
            self.link.stop()
            self.link.pitch(0.0, self.pitch_speed_dps)
            self._wait_pitch(0.0)
            self.move_pan(0.0)
            self.link.stop()
        except Exception:
            try:
                self.link.stop()
            except Exception:
                pass

    def close(self) -> None:
        self.link.close()


def _make_run_dir(root: Path) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    candidate = root / stamp
    suffix = 1
    while candidate.exists():
        candidate = root / f"{stamp}_{suffix:02d}"
        suffix += 1
    candidate.mkdir(parents=True)
    return candidate


def _depth_preview(depth: FloatMap, settings: DepthSettings) -> BgrImage:
    valid = np.isfinite(depth)
    normalized = np.where(valid, (settings.max_m - depth) / (settings.max_m - settings.min_m), 0.0)
    packed = np.clip(normalized * 255.0, 0, 255).astype(np.uint8)
    preview = cv2.applyColorMap(packed, cv2.COLORMAP_TURBO)
    preview[~valid] = (113, 113, 113)
    return preview


def _save_view(run_dir: Path, view: View, settings: DepthSettings) -> None:
    name = f"{view.index:02d}_pan{view.pan_cmd_deg:+.0f}_pitch{view.pitch_cmd_deg:+.0f}"
    folder = run_dir / "views"
    folder.mkdir(exist_ok=True)
    write_bgr(folder / f"{name}_left.png", view.left_bgr)
    write_bgr(folder / f"{name}_depth.png", _depth_preview(view.depth_m, settings))
    np.save(folder / f"{name}_depth_m.npy", view.depth_m.astype(np.float16))
    write_json(folder / f"{name}.json", {
        "index": view.index,
        "pan_cmd_deg": view.pan_cmd_deg,
        "pitch_cmd_deg": view.pitch_cmd_deg,
        "pan_deg": view.pan_deg,
        "pitch_deg": view.pitch_deg,
        "flags": view.flags,
        "valid_ratio": float(view.valid.mean()),
        "depth_p05_m": float(np.nanpercentile(view.depth_m, 5)) if view.valid.any() else None,
        "depth_p50_m": float(np.nanpercentile(view.depth_m, 50)) if view.valid.any() else None,
        "depth_p95_m": float(np.nanpercentile(view.depth_m, 95)) if view.valid.any() else None,
        "capture_ms": view.capture_ms,
        "analyze_ms": view.analyze_ms,
    })


def scan_scene(settings: PanoramaSettings, max_views: int | None = None) -> tuple[Path, list[View], dict[str, float]]:
    """Move through the grid, capture each pose and write per-view evidence."""
    maps, q, p1 = load_geometry(settings.calibration)
    builder = StereoViewBuilder(maps, q, p1, settings.depth, settings.calibration.scale)
    run_dir = _make_run_dir(settings.output_root)
    write_json(run_dir / "startup.json", {
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "settings": json.loads(json.dumps(asdict(settings), default=str)),
        "calibration_status": settings.calibration.selector_status,
        "diagnostic_calibration": settings.calibration.selector_status !=
        "display_calibration_independently_checked_geometry_only",
        "warning": "演示几何；未做独立距离精度验收" if settings.calibration.allow_diagnostic else None,
    })
    gimbal = Gimbal(settings.port, settings.baud, settings.driver_root)
    gimbal.configure(settings.scan)
    grabber = FrameGrabber(settings.capture, run_dir / "camera.stderr.log")
    views: list[View] = []
    started = perf_counter()
    try:
        calibration = gimbal.prepare()
        grabber.start()
        print(f"[gimbal] limits ±62°, pitch 0–{min(57.0, calibration['pitch_max_deg']):.1f}°", flush=True)
        if settings.scan.start_delay_s > 0:
            print(f"[wait] {settings.scan.start_delay_s:.0f} s 后开始；请离开相机视野", flush=True)
            deadline = perf_counter() + settings.scan.start_delay_s
            while perf_counter() < deadline:
                print(f"  {deadline - perf_counter():4.1f} s", end="\r", flush=True)
                sleep(0.25)
            print(" " * 24, end="\r", flush=True)
        for row, pitch in enumerate(settings.scan.pitch_deg):
            gimbal.move_pitch(pitch)
            order = settings.scan.pan_deg if row % 2 == 0 else tuple(reversed(settings.scan.pan_deg))
            for pan in order:
                if max_views is not None and len(views) >= max_views:
                    break
                actual_pan = gimbal.move_pan(pan)
                sleep(settings.scan.settle_s)
                capture_started = perf_counter()
                raw = grabber.capture()
                capture_ms = (perf_counter() - capture_started) * 1000
                analyze_started = perf_counter()
                left, disparity, depth, valid, points = builder.build(raw)
                analyze_ms = (perf_counter() - analyze_started) * 1000
                state = gimbal.state()
                view = View(
                    index=len(views),
                    pan_cmd_deg=float(pan),
                    pitch_cmd_deg=float(pitch),
                    pan_deg=actual_pan,
                    pitch_deg=float(state.pitch_deg),
                    flags=int(state.flags),
                    left_bgr=left,
                    disparity_px=disparity,
                    depth_m=depth,
                    valid=valid,
                    points_cam_m=points,
                    capture_ms=capture_ms,
                    analyze_ms=analyze_ms,
                )
                _save_view(run_dir, view, settings.depth)
                write_bgr(run_dir / "views" / f"{view.index:02d}_raw.png", raw)
                views.append(view)
                print(
                    f"[{len(views):02d}] pan {actual_pan:+6.2f}° pitch {view.pitch_deg:5.2f}° "
                    f"valid {valid.mean():.1%} median {np.nanmedian(depth) if valid.any() else float('nan'):.2f} m "
                    f"({capture_ms:.0f}+{analyze_ms:.0f} ms)",
                    flush=True,
                )
            if max_views is not None and len(views) >= max_views:
                break
    finally:
        try:
            gimbal.park()
        finally:
            grabber.close()
            gimbal.close()
    if not views:
        raise RuntimeError("没有采集到任何视图")
    summary = {
        "run_dir": str(run_dir),
        "views": len(views),
        "elapsed_s": perf_counter() - started,
        "calibration": {
            "selector": str(settings.calibration.selector),
            "status": settings.calibration.selector_status,
            "diagnostic": settings.calibration.selector_status !=
            "display_calibration_independently_checked_geometry_only",
        },
    }
    write_json(run_dir / "scan_summary.json", summary)
    return run_dir, views, {"elapsed_s": summary["elapsed_s"]}


def _voxel_keys(points: NDArray[np.float32], voxel_m: float) -> NDArray[np.int64]:
    if points.size == 0:
        return np.empty(0, dtype=np.int64)
    cells = np.floor(points.astype(np.float64) / voxel_m).astype(np.int64)
    cells -= cells.min(axis=0, keepdims=True)
    return cells[:, 0] * 1_000_000 + cells[:, 1] * 1_000 + cells[:, 2]


def _overlap_score(points_a: NDArray[np.float32], points_b: NDArray[np.float32], voxel_m: float = 0.05) -> float:
    keys_a = np.unique(_voxel_keys(points_a, voxel_m))
    keys_b = np.unique(_voxel_keys(points_b, voxel_m))
    if not len(keys_a) or not len(keys_b):
        return 0.0
    intersection = len(np.intersect1d(keys_a, keys_b, assume_unique=True))
    return intersection / max(1, min(len(keys_a), len(keys_b)))


def choose_signs(views: list[View], pan_sign: int | None, pitch_sign: int | None) -> tuple[int, int, dict[str, float]]:
    """Pick pan/pitch sign by adjacent-cloud overlap unless the config overrides."""
    if pan_sign is not None and pitch_sign is not None:
        return pan_sign, pitch_sign, {"fixed": 1.0}
    candidates = [(1, 1), (1, -1), (-1, 1), (-1, -1)]
    scores: dict[str, float] = {}
    pool = views if len(views) <= 18 else views[:: max(1, len(views) // 18)]
    for candidate_pan, candidate_pitch in candidates:
        total = 0.0
        pairs = 0
        for first_index, first in enumerate(pool):
            for second in pool[first_index + 1:]:
                same_pitch = abs(first.pitch_cmd_deg - second.pitch_cmd_deg) < 1e-6
                same_pan = abs(first.pan_cmd_deg - second.pan_cmd_deg) < 1e-6
                if not (same_pitch or same_pan):
                    continue
                if same_pitch and abs(first.pan_cmd_deg - second.pan_cmd_deg) > 16.0:
                    continue
                if same_pan and abs(first.pitch_cmd_deg - second.pitch_cmd_deg) > 20.0:
                    continue
                rotation_a = rotation_matrix(first.pan_deg, first.pitch_deg, candidate_pan, candidate_pitch)
                rotation_b = rotation_matrix(second.pan_deg, second.pitch_deg, candidate_pan, candidate_pitch)
                points_a = transform_points(first.points_cam_m, rotation_a)[first.valid][::4]
                points_b = transform_points(second.points_cam_m, rotation_b)[second.valid][::4]
                total += _overlap_score(points_a, points_b)
                pairs += 1
        scores[f"pan{candidate_pan:+d}_pitch{candidate_pitch:+d}"] = total / max(1, pairs)
    best = max(scores, key=scores.get)
    selected_pan = 1 if "pan+1" in best else -1
    selected_pitch = 1 if "pitch+1" in best else -1
    return (pan_sign or selected_pan), (pitch_sign or selected_pitch), scores


@dataclass(frozen=True)
class Panorama:
    rgb: BgrImage
    depth_m: FloatMap
    yaw_min_deg: float
    yaw_max_deg: float
    pitch_min_deg: float
    pitch_max_deg: float
    valid_ratio: float


def build_panorama(views: list[View], p1: NDArray[np.float64], scale: float,
                   pan_sign: int, pitch_sign: int, pixels_per_degree: float) -> Panorama:
    """Z-buffer panorama from rotated rays; depth is axial left-camera depth."""
    if not views:
        raise ValueError("没有视图")
    width, height = views[0].left_bgr.shape[1], views[0].left_bgr.shape[0]
    fx = p1[0, 0] * scale
    fy = p1[1, 1] * scale
    fov_x = math.degrees(2.0 * math.atan((width * 0.5) / fx))
    fov_y = math.degrees(2.0 * math.atan((height * 0.5) / fy))
    pans = [pan_sign * view.pan_deg for view in views]
    pitches = [pitch_sign * view.pitch_deg for view in views]
    yaw_min = min(pans) - fov_x / 2.0 - 2.0
    yaw_max = max(pans) + fov_x / 2.0 + 2.0
    pitch_min = max(-89.0, min(pitches) - fov_y / 2.0 - 2.0)
    pitch_max = min(89.0, max(pitches) + fov_y / 2.0 + 2.0)
    out_w = max(64, int(round((yaw_max - yaw_min) * pixels_per_degree)))
    out_h = max(64, int(round((pitch_max - pitch_min) * pixels_per_degree)))
    rgb = np.zeros((out_h, out_w, 3), dtype=np.uint8)
    depth = np.full((out_h, out_w), np.nan, dtype=np.float32)
    zbuffer = np.full((out_h, out_w), np.inf, dtype=np.float32)
    rays = camera_rays(p1, scale, width, height)
    for view in views:
        if not view.valid.any():
            continue
        rotation = rotation_matrix(view.pan_deg, view.pitch_deg, pan_sign, pitch_sign)
        rays_world = world_rays(rays, rotation)
        yaw = np.degrees(np.arctan2(rays_world[..., 0], rays_world[..., 2]))
        elevation = np.degrees(np.arcsin(np.clip(rays_world[..., 1], -1.0, 1.0)))
        px = np.rint((yaw - yaw_min) * pixels_per_degree).astype(np.int32)
        py = np.rint((pitch_max - elevation) * pixels_per_degree).astype(np.int32)
        mask = view.valid & (px >= 0) & (px < out_w) & (py >= 0) & (py < out_h)
        if not mask.any():
            continue
        flat = np.flatnonzero(mask)
        colors = view.left_bgr[..., ::-1][mask]
        depths = view.depth_m[mask]
        px_flat = px.ravel()[flat]
        py_flat = py.ravel()[flat]
        order = np.argsort(depths)[::-1]
        local_depth = np.full((out_h, out_w), np.inf, dtype=np.float32)
        local_rgb = np.zeros((out_h, out_w, 3), dtype=np.uint8)
        local_rgb[py_flat[order], px_flat[order]] = colors[order]
        local_depth[py_flat[order], px_flat[order]] = depths[order]
        update = local_depth < zbuffer
        rgb[update] = local_rgb[update]
        depth[update] = local_depth[update]
        zbuffer[update] = local_depth[update]
    valid = np.isfinite(depth)
    if valid.any() and (~valid).any():
        missing = (~valid).astype(np.uint8) * 255
        rgb = cv2.inpaint(rgb, missing, 3, cv2.INPAINT_TELEA)
    return Panorama(rgb, depth, yaw_min, yaw_max, pitch_min, pitch_max, float(valid.mean()))


def panorama_depth_color(depth: FloatMap, min_m: float, max_m: float) -> BgrImage:
    valid = np.isfinite(depth)
    normalized = np.where(valid, (max_m - depth) / (max_m - min_m), 0.0)
    packed = np.clip(normalized * 255.0, 0, 255).astype(np.uint8)
    colored = cv2.applyColorMap(packed, cv2.COLORMAP_TURBO)
    colored[~valid] = (113, 113, 113)
    return colored


def merge_point_cloud(views: list[View], pan_sign: int, pitch_sign: int,
                      max_points: int = 1_800_000, sample_step: int = 2,
                      voxel_m: float = 0.008, min_voxel_count: int = 1) -> tuple[NDArray[np.float32], NDArray[np.uint8]]:
    """Transform every view into the gimbal world frame and voxel-downsample."""
    _require(sample_step >= 1 and voxel_m > 0 and min_voxel_count >= 1,
             "采样步长、体素或最小点数无效")
    point_blocks: list[NDArray[np.float32]] = []
    color_blocks: list[NDArray[np.uint8]] = []
    for view in views:
        sample = np.zeros_like(view.valid)
        sample[::sample_step, ::sample_step] = True
        mask = view.valid & sample
        if not mask.any():
            continue
        rotation = rotation_matrix(view.pan_deg, view.pitch_deg, pan_sign, pitch_sign)
        points = transform_points(view.points_cam_m, rotation)[mask]
        colors = view.left_bgr[mask][:, ::-1]
        point_blocks.append(points)
        color_blocks.append(colors)
    if not point_blocks:
        raise RuntimeError("所有视图都没有有效点")
    points = np.concatenate(point_blocks, axis=0).astype(np.float32)
    colors = np.concatenate(color_blocks, axis=0).astype(np.uint8)
    keys = _voxel_keys(points, voxel_m)
    unique, counts = np.unique(keys, return_counts=True)
    if min_voxel_count > 1:
        keep = unique[counts >= min_voxel_count]
        mask = np.isin(keys, keep)
        points = points[mask]
        colors = colors[mask]
    else:
        _, unique_indices = np.unique(keys, return_index=True)
        points = points[unique_indices]
        colors = colors[unique_indices]
    if len(points) > max_points:
        step = max(1, len(points) // max_points)
        points = points[::step]
        colors = colors[::step]
    return points, colors


def write_ply(path: Path, points: NDArray[np.float32], colors: NDArray[np.uint8]) -> None:
    """Binary little-endian coloured PLY; caller owns the directory."""
    if points.shape != colors.shape or points.shape[1] != 3:
        raise ValueError("points/colors shape mismatch")
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {len(points)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
    )
    vertex = np.empty(len(points), dtype=[
        ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
        ("red", "u1"), ("green", "u1"), ("blue", "u1"),
    ])
    vertex["x"] = points[:, 0]
    vertex["y"] = points[:, 1]
    vertex["z"] = points[:, 2]
    vertex["red"] = colors[:, 0]
    vertex["green"] = colors[:, 1]
    vertex["blue"] = colors[:, 2]
    with path.open("wb") as stream:
        stream.write(header.encode("ascii"))
        stream.write(vertex.tobytes())


def _background(width: int, height: int) -> BgrImage:
    top = np.array([36, 24, 16], dtype=np.float32)
    bottom = np.array([8, 8, 8], dtype=np.float32)
    blend = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None, None]
    image = (top[None, None, :] * (1.0 - blend) + bottom[None, None, :] * blend)
    return np.repeat(image, width, axis=1).astype(np.uint8)


def render_turntable(points: NDArray[np.float32], colors: NDArray[np.uint8],
                     output_dir: Path, settings: PanoramaSettings) -> list[Path]:
    """Software z-buffer point renderer; returns the video and hero still."""
    output_dir.mkdir(parents=True, exist_ok=True)
    frames_dir = output_dir / "frames"
    if frames_dir.exists():
        shutil.rmtree(frames_dir)
    frames_dir.mkdir()
    center = np.median(points, axis=0)
    centered = points - center
    radius = float(np.percentile(np.linalg.norm(centered, axis=1), 88))
    if radius <= 0:
        radius = 1.0
    centered = centered / radius
    if len(centered) > settings.max_render_points:
        rng = np.random.default_rng(20261130)
        take = rng.choice(len(centered), size=settings.max_render_points, replace=False)
        centered = centered[take]
        colors = colors[take]
    width, height = settings.render_size_wh
    focal = 1.0 * height
    camera = np.array([0.0, 0.18, 2.2], dtype=np.float32)
    target = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    forward = target - camera
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, np.array([0.0, 1.0, 0.0], dtype=np.float32))
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    background = _background(width, height)
    paths: list[Path] = []
    for index in range(settings.render_frames):
        theta = math.radians(-25.0 + 50.0 * index / max(1, settings.render_frames - 1))
        c, s = math.cos(theta), math.sin(theta)
        rotate_y = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float32)
        rotated = centered @ rotate_y.T
        relative = rotated - camera
        x_cam = relative @ right
        y_cam = relative @ up
        z_cam = relative @ forward
        visible = z_cam > 0.15
        if not visible.any():
            frame = background.copy()
        else:
            x_cam, y_cam, z_cam = x_cam[visible], y_cam[visible], z_cam[visible]
            color = colors[visible]
            u = (focal * x_cam / z_cam + width * 0.5)
            v = (height * 0.5 - focal * y_cam / z_cam)
            inside = (u >= 0) & (u < width - 1) & (v >= 0) & (v < height - 1)
            u, v, z_cam, color = u[inside], v[inside], z_cam[inside], color[inside]
            frame = background.copy()
            if len(z_cam):
                order = np.argsort(z_cam)[::-1]
                ui = np.rint(u[order]).astype(np.int32)
                vi = np.rint(v[order]).astype(np.int32)
                for dx, dy in ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, 1)):
                    uu = ui + dx
                    vv = vi + dy
                    inside = (uu >= 0) & (uu < width) & (vv >= 0) & (vv < height)
                    frame[vv[inside], uu[inside]] = color[order][inside]
        angle = math.degrees(theta)
        cv2.putText(frame, "Panorama point cloud", (22, 32), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (235, 240, 245), 2, cv2.LINE_AA)
        cv2.putText(frame, f"pan -60..60 deg | pitch 0..57 deg | view {angle:03.0f} deg",
                    (22, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (170, 185, 200), 1, cv2.LINE_AA)
        path = frames_dir / f"frame_{index:04d}.jpg"
        write_bgr(path, frame)
        paths.append(path)
        if index == 2 * settings.render_frames // 3:
            write_bgr(output_dir / "hero.png", frame)
    video = output_dir / "turntable.mp4"
    ffmpeg = shutil.which(str(settings.capture.ffmpeg_path))
    if ffmpeg is None:
        raise FileNotFoundError("找不到 FFmpeg，无法编码 turntable.mp4")
    subprocess.run([
        ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
        "-framerate", str(settings.render_fps), "-i", str(frames_dir / "frame_%04d.jpg"),
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(video),
    ], check=True)
    return [video, output_dir / "hero.png"]


def make_panel(panorama: Panorama, depth_color: BgrImage, hero_path: Path,
               settings: PanoramaSettings, point_count: int, view_count: int,
               signs: tuple[int, int], scores: dict[str, float]) -> BgrImage:
    """A 2x2 presentation sheet: RGB panorama, depth, 3-D still and stats."""
    width = 1400
    height = 900
    panel = np.full((height, width, 3), 245, dtype=np.uint8)
    cv2.putText(panel, "Pan/tilt stereo panorama", (28, 42), cv2.FONT_HERSHEY_SIMPLEX,
                1.0, (25, 30, 38), 2, cv2.LINE_AA)
    cv2.putText(panel, "HBVCAM-4M2403HD V22 + STM32 pan/tilt | pan -60..60 deg | pitch 0..57 deg",
                (28, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (80, 90, 100), 1, cv2.LINE_AA)
    image_width = 660
    image_height = 330
    rgb = cv2.resize(panorama.rgb, (image_width, image_height), interpolation=cv2.INTER_AREA)
    depth = cv2.resize(depth_color, (image_width, image_height), interpolation=cv2.INTER_NEAREST)
    hero = read_bgr(hero_path)
    if hero is None:
        hero = np.full((image_height, image_width, 3), 30, dtype=np.uint8)
    else:
        hero = cv2.resize(hero, (image_width, image_height), interpolation=cv2.INTER_AREA)
    panel[92:92 + image_height, 24:24 + image_width] = rgb
    panel[92:92 + image_height, 716:716 + image_width] = depth
    panel[440:440 + image_height, 24:24 + image_width] = hero
    stats = np.full((image_height, image_width, 3), 232, dtype=np.uint8)
    lines = [
        f"views: {view_count}   points: {point_count:,}",
        f"pan sign: {signs[0]:+d}   pitch sign: {signs[1]:+d}",
        f"depth: {settings.depth.min_m:g}-{settings.depth.max_m:g} m   valid panorama: {panorama.valid_ratio:.1%}",
        f"grid: {len(settings.scan.pan_deg)} pan x {len(settings.scan.pitch_deg)} pitch",
        f"calibration: {settings.calibration.selector_status}",
        "estimate only; no independent distance-accuracy acceptance",
    ]
    for index, line in enumerate(lines):
        cv2.putText(stats, line, (18, 42 + index * 38), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (35, 42, 50), 1, cv2.LINE_AA)
    panel[440:440 + image_height, 716:716 + image_width] = stats
    cv2.putText(panel, "RGB panorama", (24, 426), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (35, 42, 50), 1, cv2.LINE_AA)
    cv2.putText(panel, "Depth panorama", (716, 426), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (35, 42, 50), 1, cv2.LINE_AA)
    cv2.putText(panel, "3-D point-cloud view", (24, 880), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (35, 42, 50), 1, cv2.LINE_AA)
    return panel


def run_demo(settings: PanoramaSettings, max_views: int | None = None) -> dict[str, Any]:
    """Full capture -> fuse -> render path; returns the written artifact paths."""
    run_dir, views, timing = scan_scene(settings, max_views=max_views)
    pan_sign, pitch_sign, scores = choose_signs(views, settings.pan_sign, settings.pitch_sign)
    print(f"[signs] pan={pan_sign:+d} pitch={pitch_sign:+d} scores={scores}", flush=True)
    maps, q, p1 = load_geometry(settings.calibration)
    panorama = build_panorama(views, p1, settings.calibration.scale, pan_sign, pitch_sign,
                              settings.pixels_per_degree)
    depth_color = panorama_depth_color(panorama.depth_m, settings.depth.min_m, settings.depth.max_m)
    write_bgr(run_dir / "panorama_rgb.png", panorama.rgb)
    write_bgr(run_dir / "panorama_depth.png", depth_color)
    points, colors = merge_point_cloud(views, pan_sign, pitch_sign)
    ply_path = run_dir / "pointcloud.ply"
    write_ply(ply_path, points, colors)
    render_dir = run_dir / "render"
    rendered: list[Path] = []
    if settings.render_frames > 0:
        rendered = render_turntable(points, colors, render_dir, settings)
    hero_path = render_dir / "hero.png"
    if not hero_path.exists():
        hero_path = run_dir / "panorama_rgb.png"
    panel = make_panel(panorama, depth_color, hero_path, settings, len(points), len(views),
                       (pan_sign, pitch_sign), scores)
    write_bgr(run_dir / "demo_panel.png", panel)
    result = {
        "run_dir": str(run_dir),
        "panorama_rgb": str(run_dir / "panorama_rgb.png"),
        "panorama_depth": str(run_dir / "panorama_depth.png"),
        "demo_panel": str(run_dir / "demo_panel.png"),
        "pointcloud": str(ply_path),
        "turntable": str(rendered[0]) if rendered else None,
        "views": len(views),
        "points": int(len(points)),
        "signs": {"pan": pan_sign, "pitch": pitch_sign},
        "sign_scores": scores,
        "timing": timing,
        "calibration_status": settings.calibration.selector_status,
        "warning": "演示几何；未做独立距离精度验收" if settings.calibration.allow_diagnostic else None,
    }
    write_json(run_dir / "demo_summary.json", result)
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="云台双目全景深度与三维重建 demo")
    parser.add_argument("--config", type=Path, default=Path("config/pantilt_panorama.local.json"))
    parser.add_argument("--dry-run", action="store_true", help="只打印配置与网格，不连接硬件")
    parser.add_argument("--max-views", type=int, default=None, help="限制采集视图数，便于现场试跑")
    parser.add_argument("--pan-sign", type=int, choices=(-1, 1), default=None)
    parser.add_argument("--pitch-sign", type=int, choices=(-1, 1), default=None)
    parser.add_argument("--output", type=Path, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = load_settings(args.config)
    if args.output is not None:
        settings = replace(settings, output_root=args.output)
    if args.pan_sign is not None or args.pitch_sign is not None:
        settings = replace(
            settings,
            pan_sign=args.pan_sign if args.pan_sign is not None else settings.pan_sign,
            pitch_sign=args.pitch_sign if args.pitch_sign is not None else settings.pitch_sign,
        )
    if args.dry_run:
        print(json.dumps({
            "port": settings.port,
            "camera": {"device": settings.capture.device_name, "frame_wh": settings.capture.frame_wh},
            "calibration": {
                "status": settings.calibration.selector_status,
                "diagnostic": settings.calibration.selector_status !=
                "display_calibration_independently_checked_geometry_only",
            },
            "grid": {"pan": settings.scan.pan_deg, "pitch": settings.scan.pitch_deg},
            "views": len(settings.scan.pan_deg) * len(settings.scan.pitch_deg),
            "output_root": str(settings.output_root),
        }, ensure_ascii=False, indent=2))
        return 0
    result = run_demo(settings, max_views=args.max_views)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
