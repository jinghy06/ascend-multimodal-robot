import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from scripts.extract_grasp_calibration import extract_calibration
from scripts.prepare_gluestick_yolo import yolo_label


def make_episode(root: Path):
    (root / "data/chunk-000").mkdir(parents=True)
    (root / "meta").mkdir()
    actions = [[float(index)] * 6 + [0.0, 0.0, 0.0] for index in range(6)]
    pq.write_table(pa.table({"action": actions}), root / "data/chunk-000/episode_000000.parquet")
    info = {"features": {"observation.images.front": {"shape": [100, 200, 3]}}}
    (root / "meta/info.json").write_text(json.dumps(info), encoding="utf-8")


def test_yolo_label_normalizes_full_box():
    assert yolo_label((20, 30, 80, 90), 200, 100) == "0 0.250000 0.600000 0.300000 0.600000\n"


def test_extract_calibration_reads_selected_actions_and_ratios(tmp_path):
    make_episode(tmp_path)
    frames = {"home": 0, "pregrasp": 1, "grasp": 2, "close": 3, "lift": 5}
    poses, ratios = extract_calibration(tmp_path, frames, (20, 30, 80, 90))
    assert poses["home"]["arm_shoulder_pan.pos"] == 0.0
    assert poses["pregrasp"]["arm_gripper.pos"] == 1.0
    assert poses["lift"]["arm_wrist_roll.pos"] == 5.0
    assert ratios == {"target_x_ratio": 0.25, "target_bottom_ratio": 0.9}


def test_extract_calibration_rejects_bad_frame_and_bbox(tmp_path):
    make_episode(tmp_path)
    frames = {"home": 0, "pregrasp": 1, "grasp": 2, "close": 3, "lift": 99}
    with pytest.raises(ValueError, match="帧号"):
        extract_calibration(tmp_path, frames)
    frames["lift"] = 5
    with pytest.raises(ValueError, match="bbox"):
        extract_calibration(tmp_path, frames, (-1, 0, 50, 50))
