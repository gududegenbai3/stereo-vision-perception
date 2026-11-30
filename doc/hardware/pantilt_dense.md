# 密集云台双目采集与 homography 深度全景

本文件对应 `src/pantilt_dense.py`，用于“小范围、高重叠”的云台双目扫描。它和[云台双目扫描实验](pantilt_panorama.md)的区别是：

- 网格更密：pan ±30°、步进 7.5°（9 列），pitch 0–28°、步进 7°（5 行），共 45 视角；
- 水平/垂直重叠约 85%/77%，给 OpenCV Stitcher 和 homography 估计留足重叠；
- 深度范围收紧到 0.8–3.0 m，避开近处人体/桌面和远处离群点；
- 拼接不再用云台开环角度，而是图像 homography。

## 1. 运行前准备

1. 相机对着有纹理的书架/床/柜子一侧，避免 +45° 白墙和大面积白天花板；
2. 人离开画面，房间保持静止；
3. 尽量固定光照，避免自动曝光在扫描中大幅变化；
4. 确认 `config/pantilt_dense.local.json` 的串口、`driver_root`、FFmpeg 路径和标定选择文件正确。

先 dry-run 确认网格：

```powershell
python -m src.pantilt_dense --config config/pantilt_dense.local.json capture --dry-run
```

正常应看到 `45` 个视角。

## 2. 采集

```powershell
python -m src.pantilt_dense --config config/pantilt_dense.local.json capture
```

采集前有 `start_delay_s` 倒计时。每个视角保存：

- `views/NN_*_left.png`：校正后左目；
- `views/NN_*_depth.png`：SGBM 深度伪彩；
- `views/NN_*_depth_m.npy`：float16 米制深度；
- `views/NN_*_raw.png`：原始 2560×720 拼图；
- `views/NN_*.json`：pan/pitch、有效率、深度分位数、耗时。

结束后云台自动 `STOP`、pitch 回 0、pan 回 0。

## 3. 拼接

### 3.1 稳定模式：分行拼接（默认）

```powershell
python -m src.pantilt_dense --config config/pantilt_dense.local.json stitch `
  --run-dir artifacts/pantilt_dense/<run> --mode rows
```

- 每个 pitch 行用 OpenCV Stitcher 独立拼接；
- 某行失败时用该行中心条带拼接，不会把整行简单横排；
- 各行按 pitch 顺序垂直堆叠；
- 输出 `panorama_rgb.png`、`panorama_depth.png`、`stitch_summary.json`。

这是**分行全景 + 分行深度**，不是单一米制全景。它的优点是稳定、不会因一条坏边把整张图拉成 6000 px。

### 3.2 实验模式：homography 网格

```powershell
python -m src.pantilt_dense --config config/pantilt_dense.local.json stitch `
  --run-dir artifacts/pantilt_dense/<run> --mode grid
```

- 对相邻 pan/pitch 视角估 SIFT homography；
- 以中心视角为根，按内点数做最大生成树 BFS，组合每个视角到参考画布的变换；
- RGB 羽化融合，深度用 z-buffer 取最近有效值；
- 输出 `panorama_rgb.png`、`panorama_depth.png`、`panorama_pointcloud.ply`、`stitch_summary.json`。

**这是实验路径。** 相机光心不在 pan 轴上时，平移视差会让 homography 链出现尺度/平移漂移；`--mode grid` 可能把画布拉得很宽，或产生重影。先看 `stitch_summary.json` 的 `connected_views`、`edges`、`depth_valid`，再决定是否采用。旧 28 视角（pan 15°、pitch 19°）实测 grid 只连上 14/28 个视角、画布被拉到 5928×616、深度有效率 17.3%，因此它不能替代 rows 保底。

## 4. 建议的试跑顺序

1. **9 视角验证**：把 `config/pantilt_dense_quick.example.json` 复制为 `config/pantilt_dense_quick.local.json`（pan = -15, 0, 15；pitch = 0, 10, 20）。先跑 `capture`，再跑 `stitch --mode grid`。  
   如果 9 视角都重影，45 视角不会变好，直接改用 `rows` 或“点选测距”方案。

```powershell
python -m src.pantilt_dense --config config/pantilt_dense_quick.local.json capture
python -m src.pantilt_dense --config config/pantilt_dense_quick.local.json stitch `
  --run-dir artifacts/pantilt_dense_quick/<run> --mode grid
```
2. **45 视角正式采集**：9 视角通过后再跑完整网格。
3. **先 rows 后 grid**：rows 作为保底展示，grid 作为“连续全景”的尝试。

## 5. 结果判断

| 指标 | 看什么 |
|---|---|
| RGB 接缝 | 柜门、书脊、床架是否出现双边缘 |
| 深度对齐 | 深度边缘是否和 RGB 边缘大致重合 |
| `depth_valid` | 有纹理区域是否 >50% |
| `connected_views` | 是否接近 45；大量未连接说明 homography 边失败 |
| 画布尺寸 | grid 模式若宽度接近 6000 px，通常说明链式尺度漂移 |
| 人体/白墙 | 是否还有移动人体、无纹理白墙 |

## 6. 已知限制

- 小步长提高重叠，但**不消除平移视差**；近处物体仍可能重影。
- `pan` 是开环速度舵机，实际角度与固件估计有偏差；homography 不依赖云台角度，但云台定位误差会影响重叠均匀性。
- 深度图是逐视角 SGBM，不是多视角联合优化；grid 模式的深度是 warp 后的近似值。
- 标定 `printed_1280x720_v1` 仍是 diagnostic，结果不能作为米制精度验收。
- `pitch 28°` 是本次建议上限；如果场景需要更高，逐步加到 35°，并检查天花板纹理。
