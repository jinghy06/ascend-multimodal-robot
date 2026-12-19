import json
import sys
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "esp32_voice_terminal"))

import atlas_visual_follow as avf  # noqa: E402


def test_person_velocity_left_and_far():
    cfg = avf.FollowConfig()
    # Person on left (cx=120 < 320) and far (height=144 -> h_ratio=0.30 < 0.72)
    box = avf.PersonBox(x1=80, y1=100, x2=160, y2=244, score=0.9)
    vx, omega = avf.compute_person_velocity(box, cfg)
    assert omega > 0, "Target on left should rotate CCW (positive omega)"
    assert vx > 0, "Far target should move forward (positive vx)"
    assert vx <= cfg.max_linear_fwd
    assert omega <= cfg.max_angular


def test_person_velocity_right_and_too_close():
    cfg = avf.FollowConfig()
    # Person on right (cx=500 > 320) and too close (height=384 -> h_ratio=0.80 > 0.72)
    box = avf.PersonBox(x1=420, y1=40, x2=580, y2=424, score=0.95)
    vx, omega = avf.compute_person_velocity(box, cfg)
    assert omega < 0, "Target on right should rotate CW (negative omega)"
    assert vx < 0, "Too-close target should gently reverse"
    assert vx >= -cfg.max_linear_rev


def test_person_velocity_deadband_zero():
    cfg = avf.FollowConfig()
    # Centered (cx=320), exact target height
    box = avf.PersonBox(x1=240, y1=50.0, x2=400, y2=50.0 + cfg.target_h_ratio * cfg.frame_height, score=0.9)
    vx, omega = avf.compute_person_velocity(box, cfg)
    assert vx == 0.0
    assert omega == 0.0


def test_target_lock_keeps_previous_person():
    p_left = avf.PersonBox(x1=100, y1=100, x2=200, y2=340, score=0.9)
    p_right_big = avf.PersonBox(x1=420, y1=50, x2=580, y2=400, score=0.92)
    # Without history, picks larger box
    first = avf.select_person_target([p_left, p_right_big], None, 640, 480)
    assert first is p_right_big
    # With history on p_left, keeps tracking p_left even if p_right_big appears
    p_left_moved = avf.PersonBox(x1=110, y1=102, x2=210, y2=342, score=0.88)
    locked = avf.select_person_target([p_left_moved, p_right_big], p_left, 640, 480)
    assert locked is p_left_moved


def test_voice_state_machine_transitions():
    ctrl = avf.FollowController()
    assert ctrl.mode == "idle"

    ctrl.apply_voice_command({"task_id": "follow_start", "params": {}})
    assert ctrl.mode == "person"

    old_ratio = ctrl.cfg.target_h_ratio
    ctrl.apply_voice_command({"task_id": "follow_adjust", "params": {"distance": "near"}})
    assert ctrl.cfg.target_h_ratio > old_ratio
    ctrl.apply_voice_command({"task_id": "follow_adjust", "params": {"distance": "far"}})
    assert abs(ctrl.cfg.target_h_ratio - old_ratio) < 1e-6

    ctrl.apply_voice_command({"task_id": "pause", "params": {}})
    assert ctrl.mode == "idle"
    ctrl.apply_voice_command({"task_id": "resume", "params": {}})
    assert ctrl.mode == "person"

    ctrl.apply_voice_command({"task_id": "laser_start", "params": {}})
    assert ctrl.mode == "laser"
    ctrl.apply_voice_command({"task_id": "grasp", "params": {"color": "red", "object": "cup"}})
    assert ctrl.mode == "idle"
    ctrl.apply_voice_command({"task_id": "follow_start", "params": {}})
    assert ctrl.mode == "person"
    ctrl.apply_voice_command({"task_id": "stop_all", "params": {}})
    assert ctrl.mode == "idle"
    # After stop_all, resume should stay idle
    ctrl.apply_voice_command({"task_id": "resume", "params": {}})
    assert ctrl.mode == "idle"


def test_target_lost_coast_search_stop():
    ctrl = avf.FollowController(initial_mode="person")
    # See person on the left at t=10.0
    box = avf.PersonBox(x1=80, y1=120, x2=180, y2=320, score=0.9)
    vx, omega, locked, alert = ctrl.step_person([box], now=10.0)
    assert locked is box and omega > 0 and alert is None

    # Coast phase (0.2s later)
    vx1, om1, locked1, alert1 = ctrl.step_person([], now=10.2)
    assert locked1 is None and alert1 is None
    assert abs(vx1) < abs(vx)

    # Search phase (1.0s later): vx=0, rotates left (positive) toward last seen side
    vx2, om2, _, alert2 = ctrl.step_person([], now=11.0)
    assert vx2 == 0.0 and om2 > 0 and alert2 is None

    # Full stop after lost_search_sec (5.0s later): stops and emits alert once
    vx3, om3, _, alert3 = ctrl.step_person([], now=15.0)
    assert vx3 == 0.0 and om3 == 0.0 and alert3 is not None
    _, _, _, alert4 = ctrl.step_person([], now=15.5)
    assert alert4 is None


def test_detect_laser_spot_synthetic():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    # Draw a bright red dot at (200, 180) in BGR
    cv2.circle(frame, (200, 180), 6, (0, 0, 255), -1)
    spot = avf.detect_laser_spot(frame)
    assert spot is not None
    u, v, strength = spot
    assert abs(u - 200.0) < 1.5
    assert abs(v - 180.0) < 1.5
    assert strength > 0.9

    vx, omega = avf.compute_laser_velocity(spot, avf.FollowConfig())
    assert omega > 0, "Laser dot on left should turn CCW"
    assert vx > 0, "Laser dot high in frame (far) should move forward"


def test_rotate_frame_orientations():
    frame = np.zeros((2, 3, 3), dtype=np.uint8)
    frame[0, 0] = [10, 20, 30]  # top-left

    r0 = avf.rotate_frame(frame, 0)
    assert r0.shape == (2, 3, 3)
    assert np.array_equal(r0[0, 0], [10, 20, 30])

    r90 = avf.rotate_frame(frame, 90)
    assert r90.shape == (3, 2, 3)
    assert np.array_equal(r90[0, 1], [10, 20, 30])  # top-right

    r180 = avf.rotate_frame(frame, 180)
    assert r180.shape == (2, 3, 3)
    assert np.array_equal(r180[1, 2], [10, 20, 30])  # bottom-right

    r270 = avf.rotate_frame(frame, 270)
    assert r270.shape == (3, 2, 3)
    assert np.array_equal(r270[2, 0], [10, 20, 30])  # bottom-left


def test_load_and_save_follow_pose(tmp_path):
    missing = tmp_path / "missing.json"
    assert avf.load_follow_pose(missing) == (None, None)

    flat_path = tmp_path / "flat.json"
    flat_path.write_text(
        json.dumps({"arm_shoulder_pan.pos": 1.5, "arm_shoulder_lift.pos": -25.0, "unknown": 99}),
        encoding="utf-8",
    )
    pose, rot = avf.load_follow_pose(flat_path)
    assert pose == {"arm_shoulder_pan.pos": 1.5, "arm_shoulder_lift.pos": -25.0}
    assert rot is None

    wrapped_path = tmp_path / "wrapped.json"
    sample_pose = {joint: float(idx) for idx, joint in enumerate(avf.ARM_JOINTS)}
    avf.save_follow_pose(wrapped_path, sample_pose, rotate=180)
    loaded_pose, loaded_rot = avf.load_follow_pose(wrapped_path)
    assert loaded_pose == sample_pose
    assert loaded_rot == 180


def test_resolve_camera_index_roles():
    assert avf._resolve_camera_index("wrist", requested=5) == 5
    assert avf._resolve_camera_index("front", requested=3) == 3

    with mock.patch("atlas_demo_recorder.resolve_camera_index", side_effect=lambda role: {"wrist": 4, "front": 0}[role]):
        assert avf._resolve_camera_index("wrist") == 4
        assert avf._resolve_camera_index("front") == 0

    with mock.patch("atlas_demo_recorder.resolve_camera_index", side_effect=RuntimeError("no sysfs")):
        assert avf._resolve_camera_index("wrist") == 2
        assert avf._resolve_camera_index("front") == 0


class _DummyRobot:
    def __init__(self):
        self.is_connected = True
        self.actions: list[dict[str, float]] = []

    def send_action(self, action):
        self.actions.append(dict(action))


def test_move_arm_to_pose_keeps_zero_wheel_velocity():
    driver = avf.LeKiwiBaseDriver(dry_run=False)
    robot = _DummyRobot()
    driver.robot = robot
    driver.arm_hold = {joint: 0.0 for joint in avf.ARM_JOINTS}

    target = {
        "arm_shoulder_pan.pos": 10.0,
        "arm_shoulder_lift.pos": -20.0,
        "arm_elbow_flex.pos": 30.0,
        "arm_wrist_flex.pos": 40.0,
        "arm_wrist_roll.pos": 0.0,
        "arm_gripper.pos": 25.0,
    }
    driver.move_arm_to_pose(target, duration_s=0.1, hz=50.0)

    assert len(robot.actions) == 5
    for action in robot.actions:
        assert action["x.vel"] == 0.0
        assert action["y.vel"] == 0.0
        assert action["theta.vel"] == 0.0

    for joint, value in target.items():
        assert driver.arm_hold[joint] == value
        assert robot.actions[-1][joint] == value


def test_compute_person_velocity_speed_and_turn_scale():
    cfg = avf.FollowConfig()
    # Centered person at h=0.35 (frame_height=480 -> height=168)
    centered = avf.PersonBox(270, 156, 370, 324, 0.9)
    vx, omega = avf.compute_person_velocity(centered, cfg)
    assert vx >= 0.25
    assert omega == 0.0

    # Gentle turn: err_x = 0.30 (cx = 320 * 0.70 = 224) keeps forward speed > 0.05
    turning = avf.PersonBox(174, 156, 274, 324, 0.9)
    vx_t, omega_t = avf.compute_person_velocity(turning, cfg)
    assert vx_t > 0.05
    assert omega_t > 0.0
