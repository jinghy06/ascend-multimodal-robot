# 胶棒 YOLO 前视 + 腕部多角度训练指南

目标：训练一个同时适用于底部前视相机和腕部俯视相机的单类别 `gluestick` 检测器，覆盖胶棒旋转、局部遮挡、运动模糊和光照变化。

## 1. 推荐配置与时间

- GPU：建议 6 GB 显存及以上；YOLOv8n、`imgsz=640` 可从 `batch=16` 开始。
- 首轮数据：去重后的 500–1000 张图片，至少包含 200 张独立腕部图像。
- 首轮训练：50–80 epochs，`patience=20`。
- RTX 3060 Laptop 6GB 参考：50 epochs 约 10–25 分钟；数据整理和人工复核通常另需 10–30 分钟。
- 无独显时可使用 CPU，但耗时可能达到数小时，不建议在 Atlas 上训练。

训练环境独立于 Atlas 推理环境。不要使用 Atlas 安装或升级训练依赖。

## 2. 数据准备原则

### 2.1 使用原始图像

可使用：

- `示教数据/20261128/demonstrations/*/videos/chunk-000/observation.images.front/episode_000000.mp4`
- `示教数据/20261128/demonstrations/*/videos/chunk-000/observation.images.wrist/episode_000000.mp4`
- 后续实机抓取时保存的原始前视、腕部图片或视频。

不要把 `debug.jpg`、带 YOLO 框的图片、状态文字截图或拼图用于训练。图中文字、绿框和红十字会成为错误特征。

每隔 5–10 帧抽图即可，避免大量几乎相同的相邻帧。确认未抓到胶棒的 `20261128_152837` 以及遮挡、异常片段应人工检查，不应直接当正样本。

### 2.2 真实多角度采集

数据增强不能替代真实视角。建议在胶棒静止时分别采集：

- 水平旋转：0°、45°、90°、135°、180°、225°、270°、315°；
- 不同位置：画面中心、四角、左右边缘；
- 不同距离：完整小目标、正常抓取大小、局部出框；
- 不同外观：前视横向、腕部竖直和斜向；
- 不同质量：清晰、轻微运动模糊、局部阴影、反光；
- 负样本：地板、篮子、机械臂、黄色文字及其他黄色物体，且画面中无胶棒。

物理旋转胶棒并重新拍摄，比仅旋转旧图片更能提高泛化能力。

### 2.3 按视频或实机批次划分

推荐约 80% 训练、20% 验证，但**同一视频或同一实机批次的相邻帧不能同时进入训练集和验证集**。

```text
gluestick_dataset/
├── images/
│   ├── train/
│   └── val/
├── labels/
│   ├── train/
│   └── val/
└── gluestick.yaml
```

`gluestick.yaml`：

```yaml
path: /absolute/path/to/gluestick_dataset
train: images/train
val: images/val
names:
  0: gluestick
```

Windows 下 `path` 可写成 `C:/datasets/gluestick_dataset`。类别顺序必须与 `esp32_voice_terminal/gluestick_labels.txt` 一致。

## 3. 标注与复核

每张图片对应一个同名 `.txt`，每行一个目标：

```text
0 cx cy width height
```

四个值均归一化到 `[0, 1]`，分别表示目标框中心横坐标、中心纵坐标、宽度和高度。无胶棒的负样本使用空 `.txt`。

标注要求：

- 框覆盖整根可见胶棒，不只覆盖黄色端盖或标签文字。
- 胶棒部分出框时，框只覆盖可见部分。
- 保留困难负样本，不要为了提高验证指标而删除它们。
- 使用 CVAT、Label Studio 或 Roboflow 等工具人工复核。

仓库的 `scripts/prepare_gluestick_yolo.py` 可从**前视**视频生成抽帧和 HSV 伪标签：

```bash
python scripts/prepare_gluestick_yolo.py \
  /path/to/demonstrations \
  /path/to/gluestick_dataset \
  --frame-step 5
```

伪标签只能作为标注起点，训练前必须逐张检查。腕部图像也应使用原始帧并人工复核，不能把前视伪标签直接当作精标结果。

建议先输出训练集、验证集各一张标注检查图，重点检查旋转目标、边缘目标和负样本。

## 4. 安装训练环境

Windows PowerShell：

```powershell
python -m venv .venv-yolo
.venv-yolo\Scripts\python.exe -m pip install --upgrade pip
.venv-yolo\Scripts\python.exe -m pip install ultralytics onnx onnxruntime
```

Linux：

```bash
python3 -m venv .venv-yolo
.venv-yolo/bin/python -m pip install --upgrade pip
.venv-yolo/bin/python -m pip install ultralytics onnx onnxruntime
```

若官方 PyPI 网络不稳定，可在命令中临时加入：

```bash
-i https://pypi.tuna.tsinghua.edu.cn/simple
```

检查 GPU：

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

## 5. 启动多角度训练

优先使用原始自定义 `best.pt` 增量微调；找不到原权重时使用 COCO 预训练的 `yolov8n.pt`。ONNX 和 OM 用于推理，不作为这里的 Ultralytics 训练权重。

```bash
yolo detect train \
  model=yolov8n.pt \
  data=/absolute/path/to/gluestick_dataset/gluestick.yaml \
  imgsz=640 \
  epochs=80 \
  patience=20 \
  batch=16 \
  workers=4 \
  device=0 \
  degrees=180 \
  translate=0.10 \
  scale=0.50 \
  fliplr=0.5 \
  flipud=0.5 \
  hsv_h=0.015 \
  hsv_s=0.70 \
  hsv_v=0.40 \
  mosaic=0.50 \
  close_mosaic=10 \
  project=runs/gluestick \
  name=front_wrist_rotation_v1
```

关键增强：

- `degrees=180`：训练时随机旋转 `[-180°, +180°]`，覆盖完整 0–360°方向，同时变换标注框。
- `fliplr/flipud`：随机水平、垂直翻转，进一步减少方向偏置。
- `translate/scale`：改变位置和大小，降低对固定抓取点的依赖。
- `hsv_*`：增加光照和颜色扰动，但不应把胶棒颜色变得完全脱离真实外观。
- `mosaic/close_mosaic`：增加背景与尺度组合，最后 10 epochs 关闭马赛克以稳定精调。

若 6GB 显存溢出，将 `batch=16` 改为 `batch=8`，不要降低输入分辨率。若另一台电脑没有可用 CUDA，将 `device=0` 改为 `device=cpu`。

## 6. 验证，不只看 mAP

运行验证：

```bash
yolo detect val \
  model=runs/gluestick/front_wrist_rotation_v1/weights/best.pt \
  data=/absolute/path/to/gluestick_dataset/gluestick.yaml \
  imgsz=640 \
  split=val \
  device=0
```

另外保留一段完全不参与训练的前视视频和一段腕部视频，逐段检查：

- 完整胶棒是否稳定检出；
- 0°、90°、180°、270°及斜向是否都能检出；
- 局部出框和轻微模糊是否可用；
- 地板、篮子和黄色文字是否误检；
- 连续帧框是否明显跳动。

只有验证集 mAP 高、但真实腕部视频仍漏检时，应继续补该批次的难例，不能直接用训练集指标代替实机效果。

## 7. 导出 ONNX

```bash
yolo export \
  model=runs/gluestick/front_wrist_rotation_v1/weights/best.pt \
  format=onnx \
  imgsz=640 \
  opset=12 \
  simplify=True \
  dynamic=False
```

建议输出文件命名为 `gluestick_front_wrist_rotation_v1.onnx`，并保留：

- `best.pt`；
- `gluestick.yaml`；
- 数据划分清单；
- 训练参数和 `results.csv`；
- 独立前视、腕部验证结果。

## 8. 转 OM 与 Atlas 验证

将 ONNX 传到 Atlas 后，按项目既有工具链转换。当前驱动 `23.0.rc3` 使用 **CANN 7.0.RC1** 转换，避免 CANN 8 转换导致的性能退化：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
bash m1_ws/scripts/atc_convert.sh \
  gluestick_front_wrist_rotation_v1.onnx \
  /root/models/gluestick_front_wrist_rotation_v1_640
```

先用原始前视、腕部图片进行推理对照，再替换抓取程序中的 `--model`。保留旧 OM，出现误检或漏检时可立即切回。

实机验收顺序：

1. 原图检测：前视和俯视均准确框住胶棒，无文字或篮子误检。
2. 连续视频：目标框稳定，无长时间丢失。
3. 不驱动电机运行抓取状态机，确认识别和状态切换符合预期。
4. 清空周围区域后进行实机抓取，分别记录流程完成、实际夹起和实际入篮，不能只以 `DONE` 判断物理成功。
