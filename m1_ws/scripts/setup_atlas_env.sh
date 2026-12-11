#!/usr/bin/env bash
# Atlas 200I DK A2 环境检查清单。驱动、固件和 CANN 安装包需按实际版本人工执行。
set -uo pipefail

echo "== 1) 驱动、固件与 NPU =="
echo "  使用 Atlas 200I DK A2 配套 run 包安装驱动和固件，版本必须配套。"
echo "  npu-smi info   # 应看到 310B4 与健康状态"

echo "== 2) CANN toolkit =="
echo "  实测版本：7.0.RC1；安装后 source /usr/local/Ascend/ascend-toolkit/set_env.sh"

echo "== 3) ROS 2 Humble =="
echo "  当前实测系统为 openEuler 22.03，使用 RoboStack 环境："
echo "  source /root/resident-integration-20261021/ros/setup.bash"
echo "  若在 Ubuntu 22.04 重建，也可使用 /opt/ros/humble，但须另行验证 pyACL 与 Python 版本。"

echo "== 4) 构建本工作区 =="
echo "  cd /root/ascend-multimodal-robot"
echo "  git submodule update --init --recursive"
echo "  cd m1_ws && ln -s ../../voice_control src/voice_control  # 已存在时跳过"
echo "  colcon build --symlink-install --packages-select m1_msgs vision_msgs m1_vision voice_control --cmake-args -DBUILD_TESTING=OFF"
echo "  source install/setup.bash"

echo "== 5) 验证 =="
echo "  python3 scripts/bench_om.py /root/models/yolov8n-pose_640.om"
echo "  ros2 launch m1_vision m1_mock.launch.py"
