import sys
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "esp32_voice_terminal"))
sys.path.insert(0, str(ROOT / "m1_ws/src/m1_vision"))

import atlas_yolo_grasp as grasp  # noqa: E402
from m1_vision import yolo_postprocess  # noqa: E402


def target_box(cx=128.0, bottom_ratio=0.61, label="gluestick"):
    return grasp.ObjectBox(cx - 20.0, bottom_ratio * 480.0 - 40.0, cx + 20.0, bottom_ratio * 480.0, 0.9, label)


def test_approach_directions_and_aligned_stop():
    cfg = grasp.GraspConfig()
    vx, omega, aligned = grasp.compute_approach_velocity(target_box(cx=60.0, bottom_ratio=0.50), cfg)
    assert vx > 0.0 and omega > 0.0 and not aligned

    vx, omega, aligned = grasp.compute_approach_velocity(target_box(cx=200.0, bottom_ratio=0.50), cfg)
    assert vx > 0.0 and omega < 0.0 and not aligned

    vx, omega, aligned = grasp.compute_approach_velocity(target_box(), cfg)
    assert vx == 0.0 and omega == 0.0 and aligned

    vx, _, aligned = grasp.compute_approach_velocity(target_box(bottom_ratio=0.95), cfg)
    assert vx < 0.0 and not aligned


def test_target_selection_filters_class_and_keeps_track():
    old = target_box(cx=180.0)
    other = grasp.ObjectBox(400.0, 100.0, 600.0, 400.0, 0.99, "bottle")
    moved = grasp.ObjectBox(190.0, 340.0, 230.0, 390.0, 0.8, "gluestick")
    selected = grasp.select_target([other, moved], "gluestick", old, (480, 640, 3))
    assert selected is moved
    assert grasp.select_target([other], "gluestick", old, (480, 640, 3)) is None


def test_controller_full_grasp_sequence():
    controller = grasp.GraspController(grasp.GraspConfig(stable_frames=2, close_dwell=0.5))
    command = controller.step([], now=100.0)
    assert controller.state == "SEARCH" and command.vx == 0.0

    controller.step([target_box()], now=100.1)
    command = controller.step([target_box()], now=100.2)
    assert controller.state == "PREGRASP" and command.pose == "pregrasp"
    assert command.vx == 0.0 and command.omega == 0.0

    command = controller.step([target_box()], now=100.3, pose_done=True)
    assert controller.state == "GRASP" and command.pose == "grasp"
    command = controller.step([target_box()], now=100.4, pose_done=True)
    assert controller.state == "CLOSE" and command.pose == "close"
    controller.step([], now=100.5, pose_done=True)
    command = controller.step([], now=101.1, pose_done=True)
    assert controller.state == "LIFT" and command.pose == "lift"
    command = controller.step([], now=101.2, pose_done=True)
    assert controller.state == "DONE" and command.finished
    assert "仍需" in command.message


def test_lost_target_stops_then_searches_and_times_out():
    controller = grasp.GraspController(grasp.GraspConfig(search_timeout=2.0, lost_timeout=0.5))
    controller.step([target_box(bottom_ratio=0.55)], now=50.0)
    command = controller.step([], now=50.1)
    assert command.vx == 0.0 and command.omega == 0.0
    controller.step([], now=51.0)
    command = controller.step([], now=51.1)
    assert controller.state == "SEARCH" and command.vx == 0.0 and command.omega > 0.0
    command = controller.step([], now=53.2)
    assert controller.state == "ABORT" and command.finished
    assert command.vx == 0.0 and command.omega == 0.0


def test_first_search_at_monotonic_time_does_not_instantly_timeout():
    controller = grasp.GraspController()
    command = controller.step([], now=100000.0)
    assert controller.state == "SEARCH" and not command.finished


def test_dry_run_driver_limits_joints_and_blocks_base_until_home():
    poses = grasp.load_poses(grasp.DEFAULT_POSES)
    driver = grasp.LeKiwiGraspDriver(poses, execute=False, rate=10.0, max_joint_speed=20.0)
    driver.connect()
    command = grasp.GraspCommand(vx=0.08, omega=20.0, pose="home")
    driver.apply(command)
    assert driver.last_action["x.vel"] == 0.0
    assert driver.last_action["theta.vel"] == 0.0
    driver.apply(command)
    assert driver.pose_reached
    assert driver.last_action["x.vel"] == 0.08

    driver.apply(grasp.GraspCommand(vx=0.08, omega=20.0, pose="pregrasp"))
    assert driver.last_action["x.vel"] == 0.0
    assert driver.last_action["theta.vel"] == 0.0
    assert driver.arm_command["arm_shoulder_lift.pos"] - poses["home"]["arm_shoulder_lift.pos"] == 2.0
    driver.close()
    assert not driver.connected


def test_single_class_yolo_output_is_transposed_and_decoded():
    output = np.zeros((1, 5, 8400), dtype=np.float32)
    output[0, :4, 0] = [320.0, 240.0, 100.0, 200.0]
    output[0, 4, 0] = 0.9
    boxes, scores, class_ids = yolo_postprocess.decode_detection_output(output, conf_th=0.45)
    assert boxes.shape == (1, 4)
    assert np.isclose(scores[0], 0.9)
    assert class_ids.tolist() == [0]


def test_real_motion_is_opt_in_and_video_cannot_execute():
    args = grasp.parse_args([])
    assert args.execute is False
    with pytest.raises(SystemExit):
        grasp.parse_args(["--video", "sample.mp4", "--execute"])


class StuckRobot:
    def __init__(self, observation):
        self.observation = dict(observation)
        self.actions = []
        self.is_connected = True

    def send_action(self, action):
        self.actions.append(dict(action))
        return dict(action)

    def get_observation(self):
        return dict(self.observation)

    def stop_base(self):
        raise RuntimeError("simulated stop failure")

    def disconnect(self):
        self.is_connected = False
        raise RuntimeError("simulated disconnect failure")


def test_stuck_actuator_command_stays_one_step_from_feedback():
    poses = grasp.load_poses(grasp.DEFAULT_POSES)
    robot = StuckRobot(poses["home"])
    driver = grasp.LeKiwiGraspDriver(poses, execute=True, rate=10.0, max_joint_speed=20.0)
    driver.robot = robot
    driver.observation = dict(poses["home"])
    driver.arm_command = dict(poses["home"])

    for _ in range(50):
        driver.apply(grasp.GraspCommand(pose="pregrasp"))

    shoulder = "arm_shoulder_lift.pos"
    assert driver.observation[shoulder] == poses["home"][shoulder]
    assert driver.arm_command[shoulder] == poses["home"][shoulder] + 2.0
    assert robot.actions[-1][shoulder] == poses["home"][shoulder] + 2.0
    driver.close()
    assert not driver.connected and driver.robot is None


def test_detection_flicker_resets_required_stable_frames():
    controller = grasp.GraspController(grasp.GraspConfig(stable_frames=5))
    for index in range(4):
        controller.step([target_box()], now=10.0 + index * 0.1)
    assert controller.stable_count == 4
    controller.step([], now=10.4)
    assert controller.stable_count == 0
    command = controller.step([target_box()], now=10.5)
    assert controller.state == "APPROACH" and controller.stable_count == 1
    assert command.pose == "home"


def test_preclose_transition_requires_current_visual_target():
    controller = grasp.GraspController(grasp.GraspConfig(stable_frames=1))
    controller.step([target_box()], now=20.0)
    command = controller.step([], now=20.1, pose_done=True)
    assert controller.state == "PREGRASP" and command.pose == "pregrasp"
    command = controller.step([target_box()], now=20.2, pose_done=True)
    assert controller.state == "GRASP" and command.pose == "grasp"


def test_preclose_lost_or_moved_target_aborts():
    controller = grasp.GraspController(grasp.GraspConfig(stable_frames=1, preclose_lost_timeout=0.5))
    controller.step([target_box()], now=30.0)
    command = controller.step([], now=30.7)
    assert controller.state == "ABORT" and command.finished

    controller = grasp.GraspController(grasp.GraspConfig(stable_frames=1))
    controller.step([target_box()], now=40.0)
    command = controller.step([target_box(cx=500.0)], now=40.1)
    assert controller.state == "ABORT" and "偏离" in command.message


def test_approach_and_arm_timeouts_abort_with_zero_base_velocity():
    controller = grasp.GraspController(grasp.GraspConfig(approach_timeout=0.5))
    controller.step([target_box(bottom_ratio=0.4)], now=50.0)
    command = controller.step([target_box(bottom_ratio=0.4)], now=50.7)
    assert controller.state == "ABORT" and command.vx == 0.0 and command.omega == 0.0

    controller = grasp.GraspController(grasp.GraspConfig(stable_frames=1, arm_timeout=0.5))
    controller.step([target_box()], now=60.0)
    command = controller.step([target_box()], now=60.7, pose_done=False)
    assert controller.state == "ABORT" and command.vx == 0.0 and command.omega == 0.0


def test_load_poses_rejects_missing_nonfinite_and_out_of_range(tmp_path):
    payload = json.loads(grasp.DEFAULT_POSES.read_text(encoding="utf-8"))
    del payload["home"]["arm_gripper.pos"]
    path = tmp_path / "poses.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(KeyError):
        grasp.load_poses(path)

    payload = json.loads(grasp.DEFAULT_POSES.read_text(encoding="utf-8"))
    payload["home"]["arm_gripper.pos"] = float("nan")
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="有限数"):
        grasp.load_poses(path)

    payload = json.loads(grasp.DEFAULT_POSES.read_text(encoding="utf-8"))
    payload["home"]["arm_gripper.pos"] = 101.0
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="超出"):
        grasp.load_poses(path)


def test_model_label_channel_mismatch_fails_before_confidence_filtering():
    detector = grasp.YoloObjectDetector.__new__(grasp.YoloObjectDetector)
    detector.labels = ["gluestick"]
    detector._validate_output_shape(np.zeros((1, 5, 8400), dtype=np.float32))
    with pytest.raises(RuntimeError, match="通道"):
        detector._validate_output_shape(np.zeros((1, 6, 8400), dtype=np.float32))


def test_backend_arm_only_response_keeps_base_status_keys():
    class ArmOnlyRobot(StuckRobot):
        def send_action(self, action):
            return {joint: action[joint] for joint in grasp.ARM_JOINTS}

    poses = grasp.load_poses(grasp.DEFAULT_POSES)
    driver = grasp.LeKiwiGraspDriver(poses, execute=True)
    driver.robot = ArmOnlyRobot(poses["home"])
    driver.observation = dict(poses["home"])
    driver.arm_command = dict(poses["home"])
    driver.apply(grasp.GraspCommand(pose="home"))
    assert driver.last_action["x.vel"] == 0.0
    assert driver.last_action["y.vel"] == 0.0
    assert driver.last_action["theta.vel"] == 0.0


def test_voice_grasp_trigger_matches_target_and_retry():
    triggered, ts, last_obj = grasp.match_voice_grasp_trigger(
        {"timestamp": 100.0, "ok": True, "task_id": "grasp", "params": {"object": "cup"}},
        "gluestick",
        last_ts=50.0,
    )
    assert not triggered and ts == 100.0 and last_obj == "cup"

    triggered, ts, last_obj = grasp.match_voice_grasp_trigger(
        {"timestamp": 101.0, "ok": True, "task_id": "grasp", "params": {"object": "gluestick"}},
        "gluestick",
        last_ts=ts,
        last_object=last_obj,
    )
    assert triggered and ts == 101.0 and last_obj == "gluestick"

    # Stale timestamp must not retrigger
    triggered_stale, ts_stale, _ = grasp.match_voice_grasp_trigger(
        {"timestamp": 101.0, "ok": True, "task_id": "grasp", "params": {"object": "gluestick"}},
        "gluestick",
        last_ts=ts,
        last_object=last_obj,
    )
    assert not triggered_stale and ts_stale == 101.0

    # grasp_retry follows last_object == target_class
    triggered_retry, ts_retry, _ = grasp.match_voice_grasp_trigger(
        {"timestamp": 105.0, "ok": True, "task_id": "grasp_retry", "params": {}},
        "gluestick",
        last_ts=ts_stale,
        last_object=last_obj,
    )
    assert triggered_retry and ts_retry == 105.0


def test_voice_stop_command_interrupts_only_newer_stop_tasks():
    assert not grasp.is_voice_stop_command({"timestamp": 100.0, "ok": True, "task_id": "stop_all"}, after_ts=100.0)
    assert not grasp.is_voice_stop_command({"timestamp": 102.0, "ok": True, "task_id": "grasp"}, after_ts=100.0)
    assert not grasp.is_voice_stop_command({"timestamp": 102.0, "ok": False, "task_id": "stop_all"}, after_ts=100.0)
    assert grasp.is_voice_stop_command({"timestamp": 102.0, "ok": True, "task_id": "stop_all"}, after_ts=100.0)
    assert grasp.is_voice_stop_command({"timestamp": 103.0, "ok": True, "task_id": "follow_start"}, after_ts=100.0)


def test_voice_mode_cli_validation_and_subprocess_builder():
    with pytest.raises(SystemExit):
        grasp.parse_args(["--mode", "voice", "--video", "sample.mp4"])
    args = grasp.parse_args(["--mode", "voice", "--execute", "--max-joint-speed", "5", "--no-search"])
    cmd = grasp.build_once_subprocess_cmd(args, trigger_ts=123.5, script_path=grasp.Path("atlas_yolo_grasp.py"))
    assert "--mode" in cmd and cmd[cmd.index("--mode") + 1] == "once"
    assert "--trigger-ts" in cmd and cmd[cmd.index("--trigger-ts") + 1] == "123.5"
    assert "--execute" in cmd and "--no-search" in cmd
    assert cmd[cmd.index("--max-joint-speed") + 1] == "5.0"
