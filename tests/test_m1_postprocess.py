"""M1 后处理的框专用快速路径必须与完整关键点路径一致。"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "m1_ws" / "src" / "m1_vision"))

from m1_vision import yolo_postprocess as yp


def test_pose_boxes_fast_path_matches_full_decode():
    output = np.zeros((1, 56, 3), dtype=np.float32)
    for i, box in enumerate(([320, 320, 100, 200], [100, 100, 40, 40], [500, 400, 80, 80])):
        output[0, :4, i] = box
    output[0, 4, :] = [0.9, 0.2, 0.8]
    output[0, 5:, :] = 0.7

    boxes, scores = yp.decode_pose_boxes(output, 0.5)
    full_boxes, full_scores, keypoints = yp.decode_pose_output(output, 0.5)
    assert np.array_equal(boxes, full_boxes)
    assert np.array_equal(scores, full_scores)
    assert keypoints.shape == (2, 17, 3)

    scaled, ignored = yp.scale_back(
        yp.cxcywh_to_xyxy(boxes), None, 0.5, (0.0, 0.0), (1280, 1280, 3))
    assert scaled.shape == (2, 4) and ignored is None
