# 双目立体成像项目 Agent 指南

## 1. 职责与目标

本 Agent 负责实现双目立体成像的 Python demo，依据项目文档完成图像采集、相机标定、极线校正、视差计算、深度与点云重建及结果评估。

本指南适用于整个仓库。V0 已验证 Middlebury 离线 SGBM 重建、本机 USB 拼图采集和显示屏棋盘格标定。离线标靶入口支持棋盘格和非对称圆点阵列；Windows 演示支持 SGBM、BANet 和 IGEV 同帧回放与 USB 预览。真实场景米制重建联调、独立距离精度及换机验证以活动计划为准。

## 2. 项目结构

```text
项目根目录/
├── AGENTS.md                  Agent 职责、项目导航与用户指定的严格规则
├── ARCHITECTURE.md            Python 模块职责、命名与依赖约定
├── .gitignore                 Git 忽略规则：本地环境、缓存、私有配置与运行产物
├── shortcuts.md               自然语言请求对应的 Git / GitHub 协作操作
├── README.md                  项目简介与使用入口
├── environment.yml            Conda 依赖声明与 JupyterLab 环境
├── requirements-stereo-cuda.txt  三算法演示的可选 CUDA 依赖
├── start_live_*.cmd           Windows 实时与回放入口
├── MiddEval3-Q/               仓库自带的 Middlebury 双目图与标定
├── MiddEval3-GT0/             仓库自带的 Middlebury 左视差真值与掩码
├── data/                      本机采集和标靶标定目录
├── artifacts/                 本机演示、权重缓存及公开评测产物
├── doc/                       论文、算法、硬件与项目进度信息
│   ├── literature/            论文全文及相关资料，仅在用户明确要求时读取
│   ├── chat                   组内谈话记录，仅在用户明确要求时读取
│   ├── algorithm/
│   │   ├── algorithm.md       算法流程、模块接口、输出与评估要求
│   │   └── pretrained_comparison.md  三算法复现与公开评测指南
│   ├── hardware/
│   │   ├── hardware.md        相机参数 JSON 的字段解释、使用约束与待实测事项
│   │   ├── camera_demo.md     Windows 采集和显示屏标定
│   │   ├── live_demo.md       USB 实时与回放演示
│   │   └── assets/            规格书图片：specs-page3.jpg、specs-page4.jpg
│   └── exe_plans/             执行计划与进度记录
│       ├── README.md          计划索引、状态与归档约定
│       ├── active/            当前未完成的执行计划
│       └── completed/         已验收并归档的执行计划
├── notebook/environment.ipynb 分步实验与结果展示
├── src/                       算法模块、流程编排及 CLI
├── tests/                     标定、采集、实时和评测回归测试
└── config/                    demo 运行所需配置文件
    ├── hardware.json          相机参数、来源、冲突及未决项
    ├── calibration.json       离线标靶、数据、尺度和输出路径
    ├── *.example.json         采集、显示屏标定、实时和模型模板
    ├── stereo_fair_*.json     公开评测配置与固定样本清单
    └── offline.json           Middlebury 场景、数据路径与 SGBM 参数
```

`doc/` 解释方案与事实，`src/` 实现算法，`config/` 保存运行参数。`config/offline.json` 保存离线场景、SGBM 和产物路径。CLI 通过 `pipeline.py` 串联各阶段，Notebook 可直接调用各模块查看中间结果。 `config/hardware.json` 当前为 `schema_version: 2.1.0`，是相机参数的唯一机器可读来源；来源页、`null` 语义、`uncertainties` 与 `pending_summary` 均由该文件承载。未决项统一使用 `status: pending`，每项在 `resolution` 中预留 `value/evidence/recorded_at/note`，并列出 `target_fields` 供后续实测或供应商确认后回填；不在 Markdown 中重复维护完整参数表。

离线标靶 CLI 由 `calibration_run.py` 编排，`target_calibration.py` 负责标靶检测和求解，`target_rectification.py` 负责残差与 NPZ 导出。显示屏标定使用 `display_calibration.py` 和 `display_calibration_report.py`，拟合与独立验证分开；两套流程通过 `rectification.py` 复用校正计算。实时入口由 `live_demo.py` 编排、`live_source.py` 提供双目帧、`live_depth.py` 读取两套格式的 NPZ 并计算深度。各机器按需复制模板为 `.local.json`；本机配置、采集、标定、权重和输出按 `.gitignore` 管理。

## 3. 技术栈

- Python：固定使用 **3.11**。
- OpenCV：负责图像解码、相机标定、极线校正、SGBM 视差计算及三维重投影，Python 导入名为 `cv2`。Windows USB 采集使用支持 DirectShow 的 FFmpeg。
- NumPy：按现有算法规格处理图像数组、视差、深度与标定参数。
- Python 标准库：处理路径、配置、记录与文件输出。
- IDE：JupyterLab；ipykernel 提供 Python 内核，Matplotlib 用于 Notebook 图像与指标展示。
- 演示：Pillow/Tk 提供窗口；BANet 与 IGEV 使用可选 CUDA 依赖和校验过的官方权重。默认 SGBM 离线流程使用基础环境。

Conda 依赖及版本范围记录在 `environment.yml`，环境名为 `SVP_env`；本地环境已通过依赖导入和 Adirondack 读图检查，离线 Notebook 已用 `SVP_env` 内核验证，具体解析版本未锁定。Notebook 负责实验与展示，可复用函数仍保存于 `src/`。安装、内核注册和启动命令见 README。

## 4. 问题导航与快捷命令

### 遇到问题去哪里查

- 用户要求同步、拉取、提交、推送、建分支、创建 PR 或合并：先阅读 `shortcuts.md`，按对应流程使用 Git CLI 与 GitHub 插件。
- 需要了解整体目标和使用入口：查看根目录 `README.md`。
- 需要离线验证样例：从 `MiddEval3-Q/trainingQ/<场景>/` 读取左右图与标定，从 `MiddEval3-GT0/trainingQ/<场景>/` 读取同名场景的左视差真值与掩码。下载方式与测试集路径见 [README](README.md#离线验证数据)。
- 需要用已有左右拼图进行标靶标定：查看 [标定 CLI](README.md#双目标定命令行入口) 和 `config/calibration.json`；默认真实标定图留在采集主机。
- 需要相机拍照或显示屏标定：查看 [相机入口](doc/hardware/camera_demo.md)；需要复用 NPZ、USB 实时或回放：查看 [实时说明](doc/hardware/live_demo.md)。
- 需要准备模型、重跑公开评测或查阅指标：查看 [复现指南](doc/algorithm/pretrained_comparison.md)和[固定评估协议](doc/exe_plans/completed/stereo_fair_evaluation.md)。
- 不清楚算法步骤、接口、数据格式或评估方法：查看 `doc/algorithm/algorithm.md`。
- 需要读取相机参数：先看 `config/hardware.json` 的 `conventions` 与 `ai_usage`，再按分组读取；来源页、原始值、冲突/未知项在 `document`、`raw`、`uncertainties`，未决项汇总与回填规则在 `pending_summary`。未决项统一 `status: pending`，`target_fields` 指向回填位置，`resolution` 为预留编辑区。字段解释、实测流程与风险查看 `doc/hardware/hardware.md`，原始规格图片位于 `doc/hardware/assets/`（`specs-page3.jpg`、`specs-page4.jpg`）。
- 仅在用户明确要求查阅论文时，读取 `doc/literature/` 中与指令相关的资料；日常开发优先使用算法说明、配置和执行计划。
- `doc/` 中的 `chat` 文件用于保存组内谈话，仅在用户明确要求时读取相关内容。
- 需要了解执行计划和进展：先查看 `doc/exe_plans/README.md`，再阅读 `active/` 中的活动计划；当前 V0 入口为 `doc/exe_plans/active/V0_stereo_pipeline.md`，历史已完成计划在 `completed/`。
- 需要定位 demo 的实现：查看 `src/`，模块规划见 [ARCHITECTURE.md](ARCHITECTURE.md)；需要调整其运行参数：查看 `config/`。

Python 模块的命名、职责和导入方向见 [ARCHITECTURE.md](ARCHITECTURE.md)。

### 常用命令

以下命令在仓库根目录执行：

```sh
python3.11 --version                         # 确认 Python 3.11 可用
python3.11 -c 'import cv2; print(cv2.__version__)'  # 检查 OpenCV 是否可导入及版本
rg --files doc/algorithm doc/hardware doc/exe_plans  # 列出日常开发文档
rg -n '基线|曝光|分辨率' doc/hardware/hardware.md
rg -n '标定|SGBM|评估' doc/algorithm/algorithm.md
python3.11 -m json.tool config/hardware.json  # 校验并查看相机参数 JSON
rg -n '"schema_version"|"uncertainties"|"pending_summary"|"ai_usage"' config/hardware.json  # 定位版本、未决项与 AI 约束
git status --short                          # 查看当前工作区变更
```

激活 `SVP_env` 后，从仓库根目录运行以下 CLI 命令。

```sh
python -m src.cli                              # 默认读取 config/offline.json 并按配置导出
python -m src.cli --help                       # 查看参数
python -m src.cli --config config/offline.json  # 显式指定配置
python -m src.cli --no-export                  # 仅运行计算与评估
python -m src.cli --preview --no-export        # 在桌面查看视差和深度
python -m src.cli --calibrate --config 路径      # 用本机左右拼图求解并导出标定
python -m unittest discover -q                 # 回归测试；采集测试需 Python Tk 支持和 Pillow
```

可用 `--split trainingQ|testQ` 和 `--scene 场景名` 选择图像对。例如：

```sh
python -m src.cli --split testQ --scene Australia --no-export
```

数据位于其他位置时，使用 `--image-root 路径` 和 `--ground-truth-root 路径` 覆盖配置中的根目录。训练场景需使用与图像匹配的真值目录。CLI 路径相对于当前工作目录，JSON 内的相对路径仍以配置文件所在目录为准。当前读取器支持 Middlebury Q 版目录结构。

离线重建输出场景、指标和产物目录的 JSON，标定模式输出标定质量及产物目录。离线预览需要交互式 Matplotlib 后端。参数和退出码见 [CLI 指令](ARCHITECTURE.md#cli-指令)。Windows 启动命令及依赖见 [快速开始](README.md#快速开始)。

## 5. 严格规则（仅用户可添加）

本节规则由用户制定，Agent 工作时必须遵循。Agent 不得自行添加、删除或修改本节规则；只有用户明确要求时才可代为编辑。

1. **及时同步项目逻辑。** 当项目发生变更，尤其是项目结构、功能流程或实现逻辑发生变化时，及时更新相关项目逻辑说明与文档，使文档与实际实现保持一致。
2. **代码风格与类型明确。** 代码采用下划线命名原则（`snake_case`）；数据必须明确类型，Python 变量、函数参数和返回值使用显式类型注解，图像、视差、深度等数组同时说明元素类型、形状与单位。
3. **接口分离与 function calling。** 配置数据放在 `config/`，说明、原理与进度放在 `doc/`，函数实现放在 `src/`。配置字段以独立的机器可读文件为来源，不从 Markdown 说明中解析运行参数，不在说明中重复维护完整配置。功能通过具有明确类型、输入、输出和错误语义的函数接口暴露；配置读取、参数校验与核心算法分离，由调用层传入已校验参数，避免核心函数隐式读取全局配置。对外提供 function calling 时，单独声明函数名称、用途和参数 schema，由适配层校验并调用实现；硬件 JSON 是配置数据，不等同于函数调用 schema。
4. **Git 上传命名与提交说明。** 所有 AI Agent 为本项目创建或更新 PR 时，必须保证本次新增 commit 的 message 同时包含规定的命名和本次修改的基本信息；不能仅填写版本号、用户名和修改次数，也不能只在 PR 描述中补充信息。
   - commit message 首行保留 `V<版本号>_<GitHub用户名>_<修改次数>` 命名格式，使用大写 `V` 和半角下划线 `_` 分隔；首行之后空一行，在正文中写明本次修改的基本信息。
   - 当前版本号为 `0`，因此当前格式为 `V0_<GitHub用户名>_<修改次数>`。
   - 用户名使用本次修改所属协作者的真实 GitHub 用户名。
   - 修改次数使用从 `1` 开始的正整数；同一版本、同一用户的后续修改按已使用编号递增。
   - 示例：`V0_gududegenbai3_1`，下一次修改为 `V0_gududegenbai3_2`。
   - 正文至少说明：修改了什么及涉及哪些模块或文件、修改目的，以及验证方式和结果；存在已知限制或未验证项时一并注明。
   - 未执行测试或实测时如实写明“未执行”及原因，不得编造验证结果。推送或创建、更新 PR 前检查本次新增提交的 message 是否完整。
5. **持续判断和更新项目进展。** 每次相关工作开始时，根据实际代码、配置、运行记录与硬件实测证据判断当前阶段、依赖和可推进任务；工作结束时更新 `doc/exe_plans/active/` 中对应计划的状态、验证依据、阻碍与下一步。区分计划、已实现、已验证和精度达标，不凭文档、文件数量或提交次数宣布完成。硬件与 OpenCV 算法工作按明确的数据接口并行推进，一条路线受阻不阻止其他独立任务；满足计划完成条件后才移入 `completed/` 并更新索引。
6. **论文按明确指令读取。** 未收到用户明确要求时，不读取、解析、提取或总结 `doc/literature/` 中的论文及相关资料，以节约上下文。日常代码开发、进展判断或其他文档中的引用不构成查阅授权；明确要求查阅时只读取与任务相关的资料。
7. **组内谈话按明确指令读取。** `doc/` 中的 `chat` 文件用于保存组内谈话；未收到用户明确要求时，不读取、搜索其正文、提取或总结内容。该约定同样适用于后续带扩展名或拆分归档的 chat 记录。全仓库或 `doc/` 内容搜索、批量读取和上下文收集默认排除论文资料与 chat 记录，避免间接加载。
