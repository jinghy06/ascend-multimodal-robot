import json
import time

import numpy as np
import pytest

from atlas_vla_service import (
    ACTION_KEYS,
    HardwareSession,
    MockSmolVLARunner,
    ResidentVLAController,
    clamp_lekiwi_action,
    discover_smolvla_checkpoints,
    resolve_smolvla_checkpoint,
    select_policy_camera_inputs,
    voice_params_to_vla_task,
)
from atlas_voice_logic import match_bridge_shortcut


def test_voice_params_to_vla_task_maps_slots():
    assert voice_params_to_vla_task({"color": "orange", "object": "orange"}) == "pick up the orange"
    assert voice_params_to_vla_task({"color": "red", "object": "cup"}) == "pick up the red cup"
    assert voice_params_to_vla_task({"object": "sponge"}) == "pick up the sponge"
    assert voice_params_to_vla_task({"object": "gluestick"}) == "pick up the gluestick"
    assert voice_params_to_vla_task({"object": "glue"}) == "pick up the gluestick"
    assert voice_params_to_vla_task({}) == "pick up the orange"
    assert voice_params_to_vla_task({}, default_task="pick up the gluestick") == "pick up the gluestick"


def test_voice_shortcut_matches_gluestick():
    hit = match_bridge_shortcut("抓固体胶")
    assert hit is not None
    assert hit["task_id"] == "grasp"
    assert hit["params"] == {"object": "gluestick"}
    assert voice_params_to_vla_task(hit["params"]) == "pick up the gluestick"

    hit2 = match_bridge_shortcut("帮我把胶棒拿起来")
    assert hit2 is not None
    assert hit2["params"] == {"object": "gluestick"}


def test_select_policy_camera_inputs_omits_empty_camera_and_preserves_order():
    front = np.full((10, 10, 3), 1, dtype=np.uint8)
    wrist = np.full((10, 10, 3), 2, dtype=np.uint8)
    # Intentionally pass reversed dict order to ensure canonical front -> wrist order.
    images = {"observation.images.wrist": wrist, "observation.images.front": front}

    selected = select_policy_camera_inputs(
        ["observation.images.front", "observation.images.wrist", "observation.images.empty_camera_0"],
        images,
    )
    assert list(selected.keys()) == ["observation.images.front", "observation.images.wrist"]
    assert "observation.images.empty_camera_0" not in selected
    assert int(selected["observation.images.front"][0, 0, 0]) == 1
    assert int(selected["observation.images.wrist"][0, 0, 0]) == 2

    # Positional fallback for base checkpoints using camera1/camera2/camera3.
    base_selected = select_policy_camera_inputs(
        ["observation.images.camera1", "observation.images.camera2", "observation.images.camera3"],
        images,
    )
    assert list(base_selected.keys()) == ["observation.images.camera1", "observation.images.camera2"]
    assert int(base_selected["observation.images.camera1"][0, 0, 0]) == 1
    assert int(base_selected["observation.images.camera2"][0, 0, 0]) == 2


def test_clamp_lekiwi_action_limits_deltas_and_rejects_nan():
    obs = {k: 0.0 for k in ACTION_KEYS}
    raw = np.array([50.0, -50.0, 120.0, 0.0, 0.0, -20.0, 0.5, -0.5, 90.0], dtype=np.float32)

    clamped = clamp_lekiwi_action(raw, obs, max_arm_delta=8.0, max_lin_vel=0.15, max_ang_vel=35.0)
    assert clamped["arm_shoulder_pan.pos"] == 8.0
    assert clamped["arm_shoulder_lift.pos"] == -8.0
    assert clamped["arm_gripper.pos"] == 0.0
    assert clamped["x.vel"] == pytest.approx(0.15)
    assert clamped["y.vel"] == pytest.approx(-0.15)
    assert clamped["theta.vel"] == pytest.approx(35.0)

    with pytest.raises(ValueError, match="Non-finite"):
        clamp_lekiwi_action(np.array([np.nan] * 9), obs)


def test_resident_vla_controller_completes_and_preempts_cleanly(tmp_path):
    runner = MockSmolVLARunner(chunk_size=4, action_dim=9)
    closed = []

    class TrackingSession(HardwareSession):
        def stop_and_close(self):
            closed.append(True)
            super().stop_and_close()

    ctrl = ResidentVLAController(
        runner,
        session_factory=lambda: TrackingSession(dry_run=True),
        work_dir=tmp_path,
        fps=50.0,
        max_steps=6,
    )

    (tmp_path / "last_voice_command.json").write_text(
        json.dumps({"timestamp": time.time() + 10, "ok": True, "task_id": "grasp", "params": {"color": "red", "object": "cup"}}),
        encoding="utf-8",
    )
    cmd, task = ctrl.check_commands()
    assert cmd == "start"
    assert task == "pick up the red cup"

    res = ctrl.run_task(task)
    assert res["state"] == "succeeded"
    assert res["event"] == "grasp_confirmed_held"
    assert res["steps"] == 6
    assert len(closed) == 1

    # Now verify immediate preemption by stop_all
    ctrl2 = ResidentVLAController(
        runner,
        session_factory=lambda: TrackingSession(dry_run=True),
        work_dir=tmp_path,
        fps=50.0,
        max_steps=50,
    )
    (tmp_path / "last_voice_command.json").write_text(
        json.dumps({"timestamp": time.time() + 20, "ok": True, "task_id": "stop_all", "params": {}}),
        encoding="utf-8",
    )
    stop_res = ctrl2.run_task("pick up the orange")
    assert stop_res["state"] == "stopped"
    assert stop_res["event"] == "stopped_confirmed"
    assert stop_res["steps"] == 0
    assert len(closed) == 2


def test_resident_vla_controller_respects_replan_steps(tmp_path):
    calls = []

    class CountingRunner(MockSmolVLARunner):
        def predict_chunk(self, state_vec, images_dict, task_prompt):
            calls.append(task_prompt)
            return super().predict_chunk(state_vec, images_dict, task_prompt)

    runner = CountingRunner(chunk_size=20, action_dim=9)
    ctrl = ResidentVLAController(
        runner,
        session_factory=lambda: HardwareSession(dry_run=True),
        work_dir=tmp_path,
        fps=200.0,
        max_steps=6,
        replan_steps=2,
    )
    res = ctrl.run_task("pick up the gluestick")
    assert res["state"] == "succeeded"
    assert res["steps"] == 6
    assert len(calls) == 3  # 6 steps / replan_steps=2 -> 3 replans instead of 1


def test_checkpoint_discovery_prefers_trained_over_base(tmp_path):
    models_root = tmp_path / "models"
    for name in ("smolvla_base", "smolvla-gluestick-20261201", "incomplete_dir"):
        d = models_root / name
        d.mkdir(parents=True)
        (d / "config.json").write_text("{}", encoding="utf-8")
        if name != "incomplete_dir":
            (d / "model.safetensors").write_bytes(b"fake")

    found = discover_smolvla_checkpoints([models_root])
    assert [p.name for p in found] == ["smolvla-gluestick-20261201", "smolvla_base"]
    assert resolve_smolvla_checkpoint(None, [models_root]).name == "smolvla-gluestick-20261201"
    assert resolve_smolvla_checkpoint("smolvla_base", [models_root]).name == "smolvla_base"
    assert resolve_smolvla_checkpoint("does_not_exist", [models_root]) is None


def test_execute_pending_and_older_voice_stop_handling(tmp_path):
    runner = MockSmolVLARunner(chunk_size=4, action_dim=9)
    now = time.time()
    # Older voice stop_all should NOT abort a newer web vla_command.json start.
    (tmp_path / "last_voice_command.json").write_text(
        json.dumps({"timestamp": now - 2.0, "ok": True, "task_id": "stop_all", "params": {}}),
        encoding="utf-8",
    )
    (tmp_path / "vla_command.json").write_text(
        json.dumps({"timestamp": now, "active": True, "task": "pick up the gluestick"}),
        encoding="utf-8",
    )
    ctrl = ResidentVLAController(
        runner,
        session_factory=lambda: HardwareSession(dry_run=True),
        work_dir=tmp_path,
        fps=200.0,
        max_steps=4,
        checkpoint_name="smolvla-gluestick-20261201",
        no_hardware=True,
        execute_pending=True,
    )
    cmd, task = ctrl.check_commands()
    assert cmd == "start"
    assert task == "pick up the gluestick"

    res = ctrl.run_task(task)
    assert res["state"] == "succeeded"
    assert res["steps"] == 4
    assert res["checkpoint"] == "smolvla-gluestick-20261201"
    assert res["no_hardware"] is True

    # If user clicked stop during cold start, execute_pending sees active=False and does not run.
    (tmp_path / "vla_command.json").write_text(
        json.dumps({"timestamp": now + 10.0, "active": False}),
        encoding="utf-8",
    )
    ctrl_stopped = ResidentVLAController(
        runner,
        session_factory=lambda: HardwareSession(dry_run=True),
        work_dir=tmp_path,
        fps=200.0,
        max_steps=4,
        execute_pending=True,
    )
    assert ctrl_stopped.check_commands() == ("stop", None)


def test_resident_vla_handles_grasp_retry_and_arm_preemption(tmp_path):
    runner = MockSmolVLARunner(chunk_size=4, action_dim=9)
    ctrl = ResidentVLAController(
        runner,
        session_factory=lambda: HardwareSession(dry_run=True),
        work_dir=tmp_path,
        fps=50.0,
        max_steps=4,
    )
    base_ts = time.time() + 10
    (tmp_path / "last_voice_command.json").write_text(
        json.dumps({"timestamp": base_ts, "ok": True, "task_id": "grasp", "params": {"object": "cup"}}),
        encoding="utf-8",
    )
    assert ctrl.check_commands() == ("start", "pick up the cup")

    (tmp_path / "last_voice_command.json").write_text(
        json.dumps({"timestamp": base_ts + 1, "ok": True, "task_id": "grasp_retry", "params": {}}),
        encoding="utf-8",
    )
    assert ctrl.check_commands() == ("start", "pick up the cup")

    (tmp_path / "last_voice_command.json").write_text(
        json.dumps({"timestamp": base_ts + 2, "ok": True, "task_id": "arm_relax", "params": {}}),
        encoding="utf-8",
    )
    assert ctrl.check_commands() == ("stop", None)
