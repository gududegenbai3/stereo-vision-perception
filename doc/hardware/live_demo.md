# 现场实时双目试验版

Windows 下激活 `SVP_env`，从仓库根目录运行 `.\start_live_demo.cmd`。启动器直接调用原生 FFmpeg 和 Python 窗口。摄像头断开会等待并重连。关闭窗口或按 Esc 退出。

上排显示左右目，下排并排显示 SGBM、BANet 和 IGEV。每次更新的五个画面来自同一帧。

| 操作 | 界面行为 |
| --- | --- |
| 暂停 / 继续 / 空格 | 暂停保留当前画面，继续后使用最新双目帧 |
| 深度 / 视差 | 五面板同步切换。灰色表示无有效输出 |
| 保存画面 | 保存合图、原始双目拼图和三路数值数组 |

原生 FFmpeg 经本机 TCP 交付完整 BGR24 帧。结果和日志位于 `artifacts/live_demo/`，首帧记录为 `camera-connected.json`。相机模式会自动重试。`.\start_live_replay.cmd` 优先使用自有录像，否则打开[公开静态回放](../algorithm/pretrained_comparison.md#五面板快速验收)。

## 最短启动方式

按[复现指南](../algorithm/pretrained_comparison.md#环境与模型)准备一次环境和模型，再在已激活环境的 Windows 终端选择入口。USB 实时采集需要 PATH 中有支持 DirectShow 的 FFmpeg。已激活 Conda 环境可用 `conda install -c conda-forge ffmpeg` 安装。

| 手头的文件 | 启动命令 |
| --- | --- |
| 想先看五面板，无相机或标定 | `.\start_live_replay.cmd` |
| 同一套相机已有标定结果 | `.\start_live_demo.cmd "D:\calib\calibration.npz"` |
| 同一套相机已有校正映射 | `.\start_live_demo.cmd "D:\calib\rectification.npz"` |

可以在终端输入脚本名，再把标定文件拖进终端填入路径。也可以传入整个产物目录。程序优先使用目录中的 `rectification.npz`，否则从 `calibration.npz` 生成映射。常用标定可另存为 `config/calibration.local.npz`，以后直接启动。已有的本机配置和标定索引仍可继续用。搬动已校验索引时，可把两个 NPZ 放在索引旁边。

默认设备名为 `USB Camera`。传入 NPZ 时，程序按其单目分辨率确定拼接尺寸。设备名、FFmpeg 路径或帧率需要调整时，从 [capture_ui.example.json](../../config/capture_ui.example.json) 复制为 `config/capture_ui.local.json`，修改对应项即可。默认回放使用公开 Middlebury。要切换成自有录像，在 `live_demo.local.json` 中填写 `replay_file`。

NPZ 须来自当前这套实体相机，且双目相对位置、调焦、左右顺序和实际输出模式与标定时一致。换电脑可以沿用原标定。若没有匹配的标定，可先用 USB 原图预览或公开回放；需要实拍深度时按[标定指南](camera_demo.md)获得对应参数。

自有录像须使用与当前标定一致的原生拼接模式。在关闭实时窗口后，可从已激活环境的 Windows 终端运行下例，再将 AVI 路径填写到 `replay_file`。设备名或模式需要从本机采集配置取值。

```powershell
ffmpeg -f dshow -video_size 2560x720 -framerate 30 -vcodec mjpeg -i "video=USB Camera" -an -t 10 -c:v copy artifacts/stereo_replay.avi
```

BANet 和 IGEV 使用官方预训练权重，由独立进程在首次计算时加载。可用 `igev_iterations` 选择 8 或 32 次迭代。每轮从最新的完整双目帧计算三种结果，算完后一起更新，跳过中间帧。同屏刷新率受三种算法的总耗时影响，启动时先显示双目预览。

三方法统一采用半尺寸校正图和 192 px 搜索上限。单目原始分辨率为 1280×720 时，匹配尺寸是 640×360。Q 映射到半尺寸坐标后再生成米制深度。界面中的帧率指应用更新的深度图，延迟从主机收齐帧起算。米制估计只适用于匹配有效的位置，独立测距精度待验收。

## 自动回放测速

从仓库根目录使用同一环境运行：

```powershell
python -s -m src.live_demo --run-dir artifacts/live_bench_8 --replay PATH_TO_AVI --benchmark-seconds 10 --sample-frame PATH_TO_RAW_PNG
python -s -m src.live_demo --run-dir artifacts/live_bench_32 --replay PATH_TO_AVI --benchmark-seconds 10 --sample-frame PATH_TO_RAW_PNG --igev-iterations 32
```

回放按拍照配置中的采集帧率定时，每个方法预热后依次测速。结果包含同帧深度与视差图、推理中位时间和接收到伪彩数组的延迟，Tk 控件显示开销由桌面回放单独观察。`--sample-frame` 可省略，默认展示回放首帧。实时和回放均可保留全输入的有效性差异；预测覆盖率不能作为精度。

2026-11-28 本机视频回放，CPU SGBM 与 RTX 5060 Laptop 推理结果如下。SGBM、BANet 和 IGEV8 来自同轮回放，IGEV32 来自同设置的另一次回放。BANet 本轮首次结果约需 9 秒，其中包括 CUDA 进程启动和加载权重。

| 方法 | 深度帧/秒 | 主机收到帧到伪彩数组 P95 |
| --- | ---: | ---: |
| SGBM | 12.3 | 113 ms |
| BANet | 14.6 | 110 ms |
| IGEV8 | 2.34 | 477 ms |
| IGEV32 | 0.93 | 1106 ms |

普通桌面通过外部 FFmpeg 实拍取得 2560×720 双目帧。新版桌面回放验证五个同帧面板、暂停、恢复与保存。使用 IGEV 8 次迭代时，回放连续 6 次同屏更新的速率约 2.5 次/秒，预热后收齐帧至提交 Tk 的中位耗时约 442 ms。

实时处理缓存固定校正的有效区域掩码，FFmpeg 按帧序号给原始视频流分配递增时间戳。用相同录像帧交替计时，完整 BGR 帧至 SGBM 深度伪彩的中位耗时从 91.99 ms 降至 81.50 ms。该计时覆盖校正、匹配、重投影和伪彩，实拍端到端表现仍以现场复测为准。
