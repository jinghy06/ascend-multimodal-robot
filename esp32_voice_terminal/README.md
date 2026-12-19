# ESP32-S3 无线语音终端（第一版）

基于 ESP32-S3 N8R16、INMP441、MAX98357A 和 ST7735S 的开发版本。当前固件提供 16 kHz、单声道、16-bit PCM 的双向 UDP 音频和屏幕状态显示，供 Wi-Fi 语音链路逐项验证。

## 当前边界

已实现源代码：Wi-Fi SoftAP、INMP441 采集与 80 Hz 高通滤波、MAX98357A 播放队列、ST7735S 三态表情、离线测试网页、本地 3 秒 WAV 录音、电脑与扬声器回放、串口目标地址设置，以及电脑端 WAV/UDP 工具。网页可通过 ESP32 原生 USB 串口直接启动、停止 Atlas 手柄控制，并返回真实进程状态。

表情状态：待机时青色眨眼；滤波后 20 ms 帧 RMS 超过阈值时显示绿色 `LISTENING`；本地测试音、录音回放或 UDP 播放时显示黄色 `SPEAKING` 和嘴巴动画。详细包计数与 RMS 仍由网页和串口提供。屏幕使用 160×128 离屏画布后整帧推送，避免直接清屏重绘造成闪烁；音频连续输出，不做逐采样硬归零，语音保持时间为 600 ms。

验证状态：`esp32:esp32 4.0.0` 下编译通过；电脑端 UDP/WAV 录音与播放回环测试通过；用户已通过离线网页确认真实麦克风与功放测试正常。ESP32 直连 Atlas 的 `/atlas/start` 实测返回 `ok:true`、`status:started`、PID 2283，随后 `/atlas/stop` 返回 `status:stopped`，进程正常结束。三态表情及最新滤波的主观听感仍以用户现场反馈为准。


尚未完成：Opus、回声消除、Atlas ASR/TTS 对接、USB ECM/RNDIS 网桥、电机状态或视频转发。不要把当前版本描述为已完成整机语音或无线网卡。默认热点密码仅用于实验室，正式部署应修改且不要开放到互联网。

## 接线

断电接线，所有模块共地。引脚可按实际板卡修改固件顶部常量。

### INMP441

| 模块 | ESP32-S3 |
|---|---|
| VDD | 3V3（不要接 5V） |
| GND | GND |
| SCK | GPIO4 |
| WS | GPIO5 |
| SD | GPIO6 |
| L/R | GND（左声道） |

### MAX98357A

| 模块 | ESP32-S3 / 扬声器 |
|---|---|
| VIN | 5V |
| GND | GND |
| BCLK | GPIO4 |
| LRC | GPIO5 |
| DIN | GPIO7 |
| SD、GAIN | 常见模块可暂不连接 |
| OUT+、OUT- | 4–8Ω 扬声器；OUT- 不接 GND |

INMP441 与 MAX98357A 共用 BCLK/WS，输入与输出数据线分开。

### ST7735S（四线 SPI）

| 模块丝印 | ESP32-S3 |
|---|---|
| VCC | 3V3 |
| GND | GND |
| SCL/SCK | GPIO12 |
| SDA/MOSI | GPIO11 |
| CS | GPIO10 |
| DC/A0 | GPIO13 |
| RES/RST | GPIO14 |
| BLK/LED | GPIO15 |

GPIO19/20 保留给原生 USB。不同屏幕模块的电压和色板配置可能不同，若花屏或偏移，应按模块资料调整供电、初始化和旋转参数。

## 构建与烧录

安装 [Arduino CLI](https://arduino.github.io/arduino-cli/) 后：

```bash
arduino-cli core install esp32:esp32@4.0.0 \
  --additional-urls https://espressif.github.io/arduino-esp32/package_esp32_index.json
arduino-cli lib install "Adafruit GFX Library" "Adafruit ST7735 and ST7789 Library"
```

使用 ESP32-S3 N8R16 的 8MB Flash 与 OPI PSRAM 配置：

```bash
arduino-cli compile --clean \
  --fqbn esp32:esp32:esp32s3:FlashSize=8M,PSRAM=opi,USBMode=hwcdc,CDCOnBoot=cdc \
  esp32_voice_terminal
arduino-cli upload -p COM12 \
  --fqbn esp32:esp32:esp32s3:FlashSize=8M,PSRAM=opi,USBMode=hwcdc,CDCOnBoot=cdc \
  esp32_voice_terminal
```

Linux 下将 `COM12` 换成实际串口。上传期间不要同时打开串口监视器。

## 最简单的离线网页测试

无需电脑端工具或互联网：连接热点 `ATLAS_VOICE`，浏览器打开 `http://192.168.4.1`。页面每 500 ms 刷新 INMP441 峰值与 RMS，并提供 MAX98357A 的 1 秒、440 Hz 本地测试音。“录制 3 秒并回放”将滤波后的音频直接保存在 ESP32 内存中，再以标准 WAV 在浏览器回放，不经过 UDP。“让扬声器播放最近录音”则从同一内存缓冲区逐帧送往 MAX98357A，播放期间显示 `SPEAKING`。切换热点会暂时断开其他网络，测试后切回原来的 Wi-Fi 即可。

## Atlas 手柄遥控网页启动

推荐使用 `atlas_serial_control.py` 进行 ESP32 与 Atlas 的 USB 直连，不依赖电脑或网卡。将 `atlas_serial_control.py`、`atlas_control_server.py` 与手柄脚本放在同一目录，运行：

```bash
nohup /root/smolvla-test-20261020/venv/bin/python atlas_serial_control.py > serial_control.log 2>&1 </dev/null &
```

ESP32 的原生 USB 从电脑移到 Atlas USB 主机口后，默认识别为 `/dev/ttyACM1`。网页请求 ESP32 的 `/atlas/start` 或 `/atlas/stop`，ESP32 再通过 USB JSON 调用 Atlas。只有 Atlas 启动进程并通过 2 秒存活检查才返回 `ok:true`、`status:started` 和 PID；已在运行时返回 `already_running`，超时或异常会返回真实错误。USB 断开时 Atlas 服务会停止手柄进程。

备用 HTTP 服务仍为 `atlas_control_server.py`，健康检查为 `GET /api/health`。它只适合电脑同时通过 Wi-Fi 连接 ESP32、通过 USB 网络连接 Atlas 的调试拓扑，不是当前默认直连路径。服务仅用于实验室局域网，不应暴露到互联网。

USB ECM/RNDIS、视频和电机状态转发仍未实现；USB 串口直连只承担启停命令与状态。

## Wi-Fi 音频测试

1. 电脑连接热点 `ATLAS_VOICE`，开发密码 `atlas123`。
2. ESP32 地址为 `192.168.4.1`，默认音频目标为 `192.168.4.2`。
3. 若电脑获得其他地址，在串口执行 `target <电脑IPv4>`；`status` 查看计数。
4. 电脑录音：

```bash
python udp_audio_tool.py record --seconds 5 --output mic_capture.wav
```

5. 向 ESP32 播放 WAV：

```bash
python udp_audio_tool.py play mic_capture.wav --target 192.168.4.1
```

工具只接受 16 kHz、单声道、16-bit PCM WAV。麦克风 UDP 端口为 5004，扬声器为 5006，每包 320 个采样（20 ms）。防火墙需要允许相应 UDP 流量。

## 后续阶段

USB ECM/RNDIS 将基于乐鑫 USB Device/ESP-IoT-Bridge 单独集成，再与音频任务联调。视频流不应通过音频队列处理；其带宽与延迟需要单独验收。

## 器件与接口资料

- [INMP441 数据手册](https://www.mouser.com/datasheet/2/400/INMP441-1112508.pdf)
- [MAX98357A 数据手册](https://www.analog.com/media/en/technical-documentation/data-sheets/max98357a-max98357b.pdf)
- [Arduino ESP32 I2S API](https://docs.espressif.com/projects/arduino-esp32/en/latest/api/i2s.html)
- [ESP32-S3 USB Device](https://docs.espressif.com/projects/esp-usb/en/latest/esp32s3/usb_device.html)
- [ESP-IoT-Bridge](https://documentation.espressif.com/esp-iot-bridge/master/components/iot_bridge/User_Guide.md)

## YOLO 视觉抓取（实验性）

`atlas_yolo_grasp.py` 将前视 YOLO 检测、LeKiwi 底盘接近和 SO-101 固定航点抓取串成状态机：
`SEARCH → APPROACH → PREGRASP → GRASP → CLOSE → LIFT`。目标丢失、状态超时和进程退出都会停止底盘；
底盘仅在机械臂处于 `home` 且已到位时运动。关节命令同时受实际反馈、每周期增量和 LeRobot 二次限幅约束；
目标短暂丢失会重新累计稳定帧，过近时低速后退，抓取前目标丢失或明显偏离会终止任务。
程序默认不连接电机，只有显式 `--execute` 才驱动真实机器人。
`grasp_poses.gluestick.json` 是 21 条胶棒示教的统计航点，不是经过运动学校准的通用抓取位姿。
机械臂拆装、重新校准或相机偏移后，必须按 [YOLO 抓取校准流程](YOLO_GRASP_CALIBRATION.md)
重新提取航点和前视比例；`scripts/extract_grasp_calibration.py` 可从人工确认的关键帧生成新配置。

### YOLO 是否需要训练

完整的前视 + 腕部多角度数据准备、旋转增强、训练和导出步骤见
[胶棒 YOLO 前视 + 腕部多角度训练指南](YOLO_TRAINING_GUIDE.md)。

胶棒不属于 COCO 80 类，现有 `yolov8n_640.om` 只能用于其他已包含类别的实验，不能可靠地区分胶棒。
应使用现场前视图片训练单类别 `gluestick` 检测模型。可从现有视频每隔 5～10 帧抽图，首轮标注约
300～500 张，覆盖不同位置、遮挡、光照和背景；按 episode 划分训练/验证集，避免同一视频的相邻帧同时进入两边。
训练集加入不含胶棒的负样本，标注框应覆盖整根胶棒而不是局部黄色区域。

可用 `scripts/prepare_gluestick_yolo.py` 从现有前视视频生成抽帧和颜色伪标签，再用标注工具人工复核。
伪标签不能直接视为人工精标；最早两段遮挡/异常示教和确认未抓起的 `20261128_152837` 必须排除。
前视无胶棒但腕部确认抓起的片段可保留为检测负样本。

在独立 YOLO 环境训练并导出 ONNX，不要改变 Atlas 推理环境：

```bash
yolo detect train model=yolov8n.pt data=gluestick.yaml imgsz=640 epochs=100
yolo export model=runs/detect/train/weights/best.pt format=onnx imgsz=640 opset=12 simplify=True
```

`gluestick.yaml` 的类别顺序必须是一行一个类别的 `gluestick_labels.txt` 所对应的顺序。将 ONNX 传到 Atlas 后：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
bash m1_ws/scripts/atc_convert.sh gluestick.onnx /root/models/gluestick_yolov8n_640
```

> **重要**：板上驱动 `23.0.rc3` 必须使用 `/usr/local/Ascend/ascend-toolkit/set_env.sh`（**CANN 7.0.RC1**）编译 `.om`，实测纯 NPU 约 **15.2 ms**（端到端 **35.5~36.9 FPS**）。若误用 `/opt/Ascend/ascend-toolkit/set_env.sh`（CANN 8.0.RC2）转换，同模型会退化到约 **411 ms**（2.35 FPS）。

### 无电机与实机运行

先用录制视频或仅相机运行，确认检测框、目标对准点和状态切换：

```bash
python esp32_voice_terminal/atlas_yolo_grasp.py \
  --model /root/models/gluestick_yolov8n_640.om \
  --max-frames 100 --debug-image outputs/yolo_grasp_debug.jpg
```

也可在电脑使用 `.onnx` 加 `--video sample.mp4`；录制视频禁止与 `--execute` 同用。实机首次测试需清空周围区域、
保持急停可用、有人近距离监护，使用现有校准 ID，并降低关节速度：

```bash
python esp32_voice_terminal/atlas_yolo_grasp.py \
  --model /root/models/gluestick_yolov8n_640.om \
  --execute --max-joint-speed 5
```

如需由 ESP32 语音（「请拿起胶棒」等）按需触发，可使用 `--mode voice` 监听 `/root/so101-lekiwi/last_voice_command.json`（空闲时 0 NPU/相机占用，每次触发以独立子进程执行并支持 `stop_all` 中途急停）：

```bash
# 无电机干跑监听
python esp32_voice_terminal/atlas_yolo_grasp.py --mode voice

# 实机低速监听（确认校准与安全条件后再开启）
python esp32_voice_terminal/atlas_yolo_grasp.py --mode voice --execute --max-joint-speed 5
```

前视对准点默认 `x=0.20`、目标框底边 `y=0.61`，来自已有示教统计；改变相机或机械臂安装后必须通过
`--target-x-ratio`、`--target-bottom-ratio` 和航点 JSON 重新标定。`LIFT` 完成只表示机械臂抬升，
程序不会将其伪报为抓取成功。

### 当前验证边界

新增逻辑及既有底盘/视觉回归共 53 项测试通过，包含电机卡住、检测闪烁、目标偏离和清理异常等故障注入。
独立代码复核确认反馈限速与稳定计数缺陷已修复。21 条真实示教前视视频已进行开环回放：
使用黄色分割代替 YOLO、理想化机械臂到位后，6 条进入并完成状态机；抽帧确认触发框位于胶棒，
但部分只覆盖局部，且代理检测平均覆盖率仅 42.55%。回放不会改变原视频中的机器人状态，因此这些数字
不是 YOLO 准确率、闭环成功率或真机抓取成功率。实际可靠性仍需自定义模型验证和低速真机测试。
