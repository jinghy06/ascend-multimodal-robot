#!/usr/bin/env bash
# Atlas 200I DK A2 板上执行：ONNX → OM（昇腾 310B4）
# 前置（必须与板端驱动 23.0.rc3 配套，切勿使用 /opt/Ascend 8.0.RC2，否则单帧耗时约 411 ms）：
#   source /usr/local/Ascend/ascend-toolkit/set_env.sh
set -euo pipefail

if [[ "${ASCEND_TOOLKIT_HOME:-}" == *"/opt/Ascend"* ]] || [[ "${ASCEND_TOOLKIT_HOME:-}" == *"8.0"* ]]; then
    echo "警告：检测到 ASCEND_TOOLKIT_HOME=${ASCEND_TOOLKIT_HOME}（非 7.0.RC1），Atlas 200I DK A2（驱动 23.0.rc3）上实测会导致 YOLOv8n OM 推理从 ~16 ms 退化到 ~411 ms；建议改用 source /usr/local/Ascend/ascend-toolkit/set_env.sh" >&2
fi

ONNX=${1:-yolov8n-pose.onnx}
OUT=${2:-yolov8n-pose_640}

atc --model="${ONNX}" \
    --framework=5 \
    --soc_version=Ascend310B4 \
    --output="${OUT}" \
    --input_shape="images:1,3,640,640"

echo "生成 ${OUT}.om —— 默认 FP16；帧率不达标再评估 INT8（需 100-200 张校准图，见设计文档 6.4）"
