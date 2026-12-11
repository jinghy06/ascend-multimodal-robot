# 拆装机械臂或移动相机后的抓取校准

本流程用于重新生成 `grasp_poses.gluestick.json` 和前视对准比例。机械臂重新校准、连杆拆装、
夹爪更换、相机位置或角度变化后，不要直接沿用旧航点执行 `--execute`。

## 1. 准备与安全检查

- 清空机械臂周围，保持急停可用，首次动作由一人近距离监护。
- 确认 LeRobot 已使用重新校准后的机器人 ID 和校准文件。
- 用手柄小步检查六个关节的正负方向、零点和夹爪开合；若这些不正确，先解决机械臂校准，
  不要用航点 JSON 补偿错误的零点和方向。
- 确认前视和腕部相机画面清晰，无其他程序占用相机或舵机串口。

## 2. 录制一条人工确认成功的校准示教

使用现有手柄程序低速完成一次“接近 → 张爪对准 → 闭合 → 抬升 5～10 cm → 保持 1 秒”。
例如：

```bash
cd /root/so101-lekiwi
/root/smolvla-test-20261020/venv/bin/python so101_lekiwi_gamepad.py \
  --input-backend usb --rate 10 --arm-step 0.5 --record-fps 10 \
  --demo-task "calibrate gluestick"
```

这条示教用于提取位置，不要求加入模型训练。若碰撞、未夹住或抬升时滑落，按 `Start + Y` 放弃并重录。

## 3. 确定五个关键帧

播放本条前视和腕部视频，记录对应帧号；10 fps 时 `帧号 = 秒数 × 10`。

| 航点 | 应选择的画面和动作 |
|---|---|
| `home` | 底盘接近前，机械臂处于一致、安全的准备姿态，夹爪打开 |
| `pregrasp` | 底盘已停止，夹爪位于胶棒上方或两侧、尚未闭合 |
| `grasp` | 两指已对准胶棒、即将闭合；夹爪仍打开 |
| `close` | 两指已夹紧胶棒、尚未开始抬升 |
| `lift` | 胶棒稳定离开地面约 5～10 cm，并保持短暂静止 |

同时记录 `pregrasp` 帧中完整胶棒的像素框 `(x1, y1, x2, y2)`。可用 CVAT、Label Studio
或其他图像标注工具读取坐标；框应覆盖整根胶棒，而不是仅覆盖黄色标签。

## 4. 生成新航点和相机比例

仓库提供 `scripts/extract_grasp_calibration.py`，直接读取所选帧的真实 `action`，避免手抄关节值。
以下仅为命令格式示例，帧号和 bbox 必须替换为新示教的实际值：

```bash
python scripts/extract_grasp_calibration.py \
  /root/so101-lekiwi/demonstrations/NEW_EPISODE \
  /root/so101-lekiwi/grasp_poses.gluestick.new.json \
  --home-frame 0 \
  --pregrasp-frame 50 \
  --grasp-frame 65 \
  --close-frame 75 \
  --lift-frame 90 \
  --bbox 50 200 120 250
```

工具会：

- 从 parquet 中生成五个六关节航点；
- 校验帧号、action 维度、NaN/Inf 和 bbox 边界；
- 输出类似下面的相机参数：

```text
--target-x-ratio 0.1771
--target-bottom-ratio 0.6944
```

计算公式为：

```text
target_x_ratio = (x1 + x2) / (2 × 图像宽度)
target_bottom_ratio = y2 / 图像高度
```

默认拒绝覆盖已有文件，检查新 JSON 后才显式使用 `--force`。

## 5. 分阶段验证

1. 对照腕部视频逐帧检查新 JSON 的五个姿态，尤其确认 `grasp` 是张爪、`close` 是夹紧。
2. 无电机运行 YOLO 程序，确认识别框和新的前视对准点：

   ```bash
   python esp32_voice_terminal/atlas_yolo_grasp.py \
     --model /root/models/gluestick_yolov8n_640.om \
     --poses /root/so101-lekiwi/grasp_poses.gluestick.new.json \
     --target-x-ratio <新值> \
     --target-bottom-ratio <新值> \
     --max-frames 100
   ```

3. 先用手柄低速复现各航点，再运行自动程序。首次自动测试清空周围区域、有人监护、急停可用，
   并显式使用 `--max-joint-speed 5`。
4. 若目标对准但夹爪仍偏移，优先检查机械臂航点和相机相对位置；若检测框漂移或漏检，
   先补充新相机视角的 YOLO 数据，不要用底盘参数掩盖检测问题。

## 6. 对既有模型的影响

- YOLO 检测权重可先验证后复用；新视角漏检增多时，用新图片增量微调。
- 旧 SmolVLA 模型受关节校准、动作统计和相机分布变化影响，只能作为初始化权重，
  需使用新校准下的数据重新评估归一化统计并微调，不能未经空跑验证直接部署。
- 每次机械臂或相机布局改变后，应保留对应版本的航点 JSON、校准 ID、相机照片和验证记录，
  避免混用不同硬件时期的参数。
