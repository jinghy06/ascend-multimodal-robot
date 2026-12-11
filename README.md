# 基于昇腾平台的多模态交互自主跟随与物品抓取机器人

以 Huawei Atlas 200I DK A2 为边缘计算平台，结合 ROS 2、视觉感知、语音交互和机械臂策略，探索人物跟随、激光点指引导航及物品抓取。

本仓库为 2026-10-30 整理的公开快照，包含已有代码、方案和测试证据。整机功能仍在集成；设计目标、调研结论和已经完成的实测应分别理解。

## 内容导航

| 目录 / 文件 | 内容 |
|---|---|
| [voice_control](voice_control/README.md) | KWS、流式 ASR、规则与 LLM 指令解析、ROS 2 节点、测试与模型下载工具 |
| [esp32_voice_terminal](esp32_voice_terminal/README.md) | Atlas 端串口复用、语音桥接、双摄数采录制与无雷达纯视觉跟随（`atlas_visual_follow.py`） |
| [esp32_idf_voice_terminal](esp32_idf_voice_terminal/) | ESP-IDF 5.5 固件：本地中文流式 ESP-TTS、4 状态鲸鱼娘 UI、160×28 中文字幕叠加与 Web 控车页 |
| [SmolVLA 数据采集与后训练指南](SmolVLA_LeKiwi_数据采集与后训练指南.md) | SO-101 + LeKiwi 双摄演示采集、校验与 SmolVLA 后训练流程 |
| [m1_ws](m1_ws/README.md) | M1 视觉感知：YOLOv8n-pose 人体关键点、YOLOv8n 通用物体检测、激光笔识别、雷达融合、跟随目标与抓取接口（Atlas / ROS 2） |
| [开题报告](开题报告/) | 蓝白配色 PPT、逐页讲稿（DOCX / Markdown） |
| [项目计划书](项目计划书.md) | 原始总体方案，另含独显与核显开发版本 |
| [VLA 常驻部署计划](VLA常驻与多功能低延迟部署计划.md) | 模型常驻、语音分工与 ROS 内存验证计划 |
| [部署测试](部署测试/) | Atlas / SmolVLA 实测、优化对照、语言复用和 ESP32-S3 调研 |
| [tools/atlas](tools/atlas/) | 板端推理、兼容性、权重核对、语言与内存实验脚本 |
| [presentation_source](presentation_source/) | 开题演示源数据及生成脚本 |

历史方案中出现的香橙派、不同内存配置或训练主机方案是早期设计记录，当前硬件以 Atlas 200I DK A2 为准。子目录 README 中的性能目标不表示整机已经达到。

## 已有证据与边界

- M1 视觉模块（m1_ws）已在 Atlas 200I DK A2 上实测：YOLOv8n-pose 纯推理 49.7 FPS（640×640 输入）；ROS 2 视频链路已输出人体 17 关键点、通用物体类别与激光光斑，融合测距、跟随目标和抓取接口以仿真数据验证。双模型未限流时端到端实测约 16.7 FPS（姿态）/15.6 FPS（物体），物体检测现使用独立的 2 Hz 图像流，组合性能仍需实机复测。真实相机、雷达、执行器与整机联调尚待验收。
- 无激光雷达纯视觉跟随（`esp32_voice_terminal/atlas_visual_follow.py`）已实测：复用 M1 的 `yolov8n-pose_640.om`（NPU 端到端 30–33 FPS）与红点 HSV 检测，监听语音指令驱动 LeKiwi 底盘，空闲/抓取指令下 0 ms 释放 NPU 与串口/摄像头。
- 3.5 GB 统一内存分时复用方案已在 Atlas 200I DK A2（四常驻服务全程在线、无桌面环境，待机可用内存约 2.8 GiB）上完成实测验证：SmolVLA（2 摄/256×256/5 步）常驻休眠至 CPU/Swap（`policy.to("cpu") + empty_cache`）后可用内存恢复至 `1015 MiB`，休眠期间独立进程加载运行 YOLO NPU 达 `32.4 FPS`（加载 `4.75 s`，释放 `0.0 ms`，0 冲突）；切回抓取时 SmolVLA 唤醒上 NPU 仅需 `1.71 s`（对比冷启 `113 s`），唤醒首帧 `5.78 s`，温态 `1.15 s`（`all_finite=true`，0 OOM）。
- 已有 SmolVLA 在 Ascend 310B 上的推理及 CPU / NPU 数值对照。
- 原工作配置暖机推理约 4.19 秒；单相机、低分辨率、减少迭代步数的快速配置约 0.68 秒，但动作输出差异明显，不能视为同质量替代或抓取成功证明。
- 完整语言骨干恢复的本地测试和中文意图分类结果保存在测试目录；生成文本不等于可靠理解控制指令。
- ROS 内存测量脚本存在不代表已取得板端测量结果；无原始结果支持的项仍是待验证。
- 机器人控制意图优先关注“跟着我走”“去红点那里”“捡起红色方块”等任务。规则、白名单和未知指令处理用于任务路由，模型输出不能直接作为电机控制量。
- `voice_control` 包中的代码与 PC 测试可独立使用；真实录音效果、ROS 集成和整机抓取仍需各自验收。

## 开发入门

仅运行语音包的纯逻辑测试，不需要下载模型或连接机器人：

```bash
cd voice_control
python -m venv .venv
# Linux / macOS
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install numpy pyyaml pytest
python -m pytest tests/test_command_rules.py tests/test_llm_parser.py tests/test_router.py -q
```

完整语音依赖、下载与使用方法见语音包 README。模型从其原始来源自行下载，须遵守各自的许可与使用条件。

Atlas 实验脚本保留了当时的实验目录及 CANN / Python 版本约定。执行前需按自身环境调整路径、安装匹配的 `torch` / `torch_npu` / CANN，并准备模型；这不是一键部署整机的安装包。脚本测试使用合成图像与归一化状态，不发送真实机械臂动作。

演示文稿生成脚本需要单独提供兼容的 `@oai/artifact-tool`、Python 及演示工具环境。仓库已包含生成的 PPTX / DOCX，可直接阅读，不必运行生成器。

## 公开范围

本仓库不包含密码、令牌、SSH 连接工具、个人录音、模型权重、运行缓存和设备原始日志。个人电脑路径与内网地址已替换；Office 文件的作者/修改者元数据已清理。

`PUBLIC_EXPORT_MANIFEST.json` 列出从原项目整理的文件及排除类别。原始工作目录与公开副本分开存放；以后同步前仍需检查新增文件。不要将 `.env`、连接配置、录音或私有数据提交到公开仓库。

历史测试数据保留原日期与实验局限。上游项目请通过调研文档中的链接查阅；本仓库不镜像其下载权重或完整源码。项目没有另行授予整个仓库统一的开源许可，已有文件的许可声明仍适用。
