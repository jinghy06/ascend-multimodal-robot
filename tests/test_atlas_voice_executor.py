import json
import sys
import time
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "voice_control"))

from atlas_visual_follow import FollowController
from atlas_voice_executor import (
    DEFAULT_FOLD_POSE,
    DEFAULT_HOME_POSE,
    VoiceExecutorController,
    format_battery_speech,
)
from atlas_voice_logic import (
    DIRECT_WAKE_COMMANDS,
    UNSUPPORTED_NAV_REPLIES,
    StateEventWatcher,
    build_status_report,
    execute_demo_shortcut,
    match_bridge_shortcut,
)
from so101_lekiwi_control import make_robot_config
from voice_control.asr_engine import AsrPipeline, VadSegmenter
from voice_control.command_rules import CommandCatalog


class FakeDriver:
    def __init__(self, port_available: bool = True, voltage: float | None = 12.1, raise_err: str | None = None):
        self.port_available = port_available
        self.voltage = voltage
        self.raise_err = raise_err
        self.calls: list[tuple[str, object]] = []

    def is_port_available(self) -> bool:
        return self.port_available

    def move_to_pose(self, target_pose, **kwargs):
        if self.raise_err:
            raise RuntimeError(self.raise_err)
        self.calls.append(("move_to_pose", dict(target_pose)))
        return True, self.voltage

    def open_gripper(self, target_pos=45.0, **kwargs):
        if self.raise_err:
            raise RuntimeError(self.raise_err)
        self.calls.append(("open_gripper", float(target_pos)))
        return True, self.voltage

    def relax_torque(self):
        if self.raise_err:
            raise RuntimeError(self.raise_err)
        self.calls.append(("relax_torque", None))
        return self.voltage

    def enable_torque_hold(self):
        if self.raise_err:
            raise RuntimeError(self.raise_err)
        self.calls.append(("enable_torque_hold", None))
        return self.voltage

    def read_voltage(self):
        if self.raise_err:
            raise RuntimeError(self.raise_err)
        self.calls.append(("read_voltage", None))
        return self.voltage


def test_shortcuts_rules_and_filler_phrases():
    for phrase in ("卸力", "机械臂卸力", "请给机械臂卸力", "放松手臂", "关闭力矩", "小车卸力"):
        hit = match_bridge_shortcut(phrase)
        assert hit is not None and hit["task_id"] == "arm_relax", phrase

    for phrase in ("上力", "机械臂上力", "锁紧机械臂", "保持姿态"):
        hit = match_bridge_shortcut(phrase)
        assert hit is not None and hit["task_id"] == "arm_enable", phrase

    for phrase in ("急停", "别动", "请停住"):
        hit = match_bridge_shortcut(phrase)
        assert hit is not None and hit["task_id"] == "stop_all", phrase

    bat = match_bridge_shortcut("帮我查一下电量")
    assert bat is not None and bat["task_id"] == "query_battery"

    class _FakeSeg:
        samples = [0.25, -0.5]

    arr = VadSegmenter._segment_samples(_FakeSeg())
    assert arr.dtype == np.float32 and list(arr) == [0.25, -0.5]

    # "松开夹爪" must NOT collide with arm_relax; it belongs to catalog "place"
    assert match_bridge_shortcut("松开夹爪") is None
    assert match_bridge_shortcut("帮我把那个固体胶拿起来")["params"] == {"object": "gluestick"}
    assert match_bridge_shortcut("抓一下胶棒")["params"] == {"object": "gluestick"}

    cat = CommandCatalog()
    assert len(cat.command_ids) == 20
    m = cat.match("抓黄色固体胶")
    assert m is not None and m.command_id == "grasp"
    assert m.params == {"color": "yellow", "object": "gluestick"}
    assert cat.match("松开夹爪").command_id == "place"
    assert cat.match("机械臂回零").command_id == "arm_reset"

    assert DIRECT_WAKE_COMMANDS["小车停下"] == "stop_all"
    assert DIRECT_WAKE_COMMANDS["小车卸力"] == "arm_relax"
    assert "where_am_i" in UNSUPPORTED_NAV_REPLIES


def test_execute_demo_shortcut_checks_active_recorder(tmp_path):
    res = execute_demo_shortcut("start", tmp_path, check_recorder=lambda: False)
    assert res["ok"] is False
    assert "遥控" in res["error"]

    res_ok = execute_demo_shortcut("start", tmp_path, check_recorder=lambda: True)
    assert res_ok["ok"] is True


def test_asr_pipeline_cancel_recording_and_silence_config():
    class DummyKws:
        def feed(self, _samples):
            return "你好小车"

    class DummyAsr:
        sample_rate = 16000

        def new_stream(self):
            return object()

        def accept(self, _s, _x):
            pass

        def decode(self, _s):
            pass

        def partial_text(self, _s):
            return "停止"

        def finalize(self, _s):
            return "停止"

    class DummyVad:
        available = True

        def __init__(self):
            self.flushed = 0

        def flush(self):
            self.flushed += 1
            return []

        def feed(self, _s):
            return []

        def is_speech_detected(self):
            return False

    vad = DummyVad()
    pipe = AsrPipeline(DummyKws(), DummyAsr(), vad=vad, post_speech_silence_sec=0.15)
    assert pipe.post_speech_silence_samples == 2400

    ev = pipe.feed(np.zeros(960, dtype=np.float32))
    assert ev == [{"type": "wake", "keyword": "你好小车"}]
    assert pipe.state == AsrPipeline.RECORDING
    assert vad.flushed == 1

    pipe.cancel_recording()
    assert pipe.state == AsrPipeline.LISTENING
    assert vad.flushed == 2


def test_make_robot_config_torque_flag_and_follow_preempt():
    cfg_hold = make_robot_config("COM9", "my_awesome_kiwi", disable_torque_on_disconnect=False)
    assert cfg_hold.disable_torque_on_disconnect is False

    fc = FollowController(initial_mode="person")
    fc.apply_voice_command({"task_id": "arm_relax"})
    assert fc.mode == "idle"

    fc2 = FollowController(initial_mode="laser")
    fc2.apply_voice_command({"task_id": "arm_enable"})
    assert fc2.mode == "idle"


def test_voice_executor_boot_arm_ops_and_battery(tmp_path):
    stop_calls = []
    driver = FakeDriver(port_available=True, voltage=11.9)
    ctrl = VoiceExecutorController(
        work_dir=tmp_path,
        driver=driver,
        webui_stop_fn=lambda: stop_calls.append(True),
    )

    boot = ctrl.boot_home(wait_sec=0.1)
    assert boot["state"] == "home"
    assert boot["boot_homed"] is True
    assert boot["torque_enabled"] is True
    assert driver.calls[-1] == ("move_to_pose", DEFAULT_HOME_POSE)

    # Graceful degradation when no CH343 is plugged in
    no_hw = VoiceExecutorController(work_dir=tmp_path, driver=FakeDriver(port_available=False))
    boot_no = no_hw.boot_home(wait_sec=0.01)
    assert boot_no["state"] == "no_hardware"
    assert boot_no["boot_homed"] is False

    # arm_relax -> stops conflicts + relax_torque
    ctrl.handle_command({"ok": True, "task_id": "arm_relax"})
    st = json.loads((tmp_path / "arm_status.json").read_text(encoding="utf-8"))
    assert st["state"] == "relaxed"
    assert st["torque_enabled"] is False
    assert st["event"] == "arm_relaxed"
    assert len(stop_calls) >= 1

    # arm_enable -> enable_torque_hold
    ctrl.handle_command({"ok": True, "task_id": "arm_enable"})
    st = json.loads((tmp_path / "arm_status.json").read_text(encoding="utf-8"))
    assert st["state"] == "holding"
    assert st["torque_enabled"] is True
    assert st["event"] == "arm_enabled"

    # arm_fold & place
    ctrl.handle_command({"ok": True, "task_id": "arm_fold"})
    assert driver.calls[-1] == ("move_to_pose", DEFAULT_FOLD_POSE)
    st = json.loads((tmp_path / "arm_status.json").read_text(encoding="utf-8"))
    assert st["state"] == "fold"

    ctrl.handle_command({"ok": True, "task_id": "place"})
    assert driver.calls[-1] == ("open_gripper", 45.0)
    st = json.loads((tmp_path / "arm_status.json").read_text(encoding="utf-8"))
    assert st["state"] == "placed"

    # query_battery
    driver.voltage = 10.5
    ctrl.handle_command({"ok": True, "task_id": "query_battery"})
    st = json.loads((tmp_path / "arm_status.json").read_text(encoding="utf-8"))
    assert st["event"] == "battery_report"
    assert "10.5伏" in st["speech"] and "偏低" in st["speech"]
    assert "未检测" in format_battery_speech(None)

    # Error speech when hardware missing during command
    err_ctrl = VoiceExecutorController(work_dir=tmp_path, driver=FakeDriver(raise_err="未检测到机械臂串口，请检查连线"))
    err_ctrl.handle_command({"ok": True, "task_id": "arm_reset"})
    st_err = json.loads((tmp_path / "arm_status.json").read_text(encoding="utf-8"))
    assert st_err["event"] == "arm_error"
    assert "串口" in st_err["speech"]


def test_voice_executor_yolo_grasp_dispatch_and_stop(tmp_path):
    (tmp_path / "atlas_yolo_grasp.py").write_text("print('stub')\n", encoding="utf-8")
    (tmp_path / "grasp_poses.gluestick.json").write_text(json.dumps({"home": DEFAULT_HOME_POSE}), encoding="utf-8")
    yolo_model = tmp_path / "gluestick_yolov8n_640.om"
    yolo_model.write_bytes(b"om")

    class FakeProc:
        pid = 43210

        def __init__(self):
            self._code = None

        def poll(self):
            return self._code

        def terminate(self):
            self._code = -15

        def wait(self, timeout=None):
            self._code = -15
            return -15

        def kill(self):
            self._code = -9

    fake_proc = FakeProc()
    ctrl = VoiceExecutorController(
        work_dir=tmp_path,
        driver=FakeDriver(),
        grasp_backend="yolo",
        yolo_model=yolo_model,
        webui_stop_fn=lambda: None,
    )

    with mock.patch("atlas_voice_executor.subprocess.Popen", return_value=fake_proc) as popen_mock:
        ctrl.handle_command({"ok": True, "task_id": "grasp", "params": {"object": "gluestick"}})
        assert popen_mock.called
        assert ctrl._grasp_proc is fake_proc

        # Instant preemption on stop_all marks user_stopped=True so StateEventWatcher stays quiet
        ctrl.handle_command({"ok": True, "task_id": "stop_all"})
        assert ctrl._grasp_proc is None
        yolo_st = json.loads((tmp_path / "yolo_grasp_status.json").read_text(encoding="utf-8"))
        assert yolo_st["user_stopped"] is True

        # Retry uses remembered last_grasp_params
        ctrl.handle_command({"ok": True, "task_id": "grasp_retry"})
        assert popen_mock.call_count == 2


def test_state_watcher_arm_yolo_laser_and_status_report(tmp_path):
    watcher = StateEventWatcher(tmp_path, style_select=None)
    assert watcher.poll() == []

    # 1. Laser started
    (tmp_path / "visual_follow_status.json").write_text(
        json.dumps({"mode": "laser", "active": True, "target_found": True}),
        encoding="utf-8",
    )
    assert watcher.poll() == [("laser_started", "激光指引已启动。")]

    # 2. Arm status event
    (tmp_path / "arm_status.json").write_text(
        json.dumps({"state": "home", "voltage_v": 12.2, "event": "arm_boot_homed", "speech": "系统就绪，机械臂已归位。", "timestamp": 100.0}),
        encoding="utf-8",
    )
    assert watcher.poll() == [("arm_boot_homed", "系统就绪，机械臂已归位。")]

    # 3. YOLO DONE event
    (tmp_path / "yolo_grasp_status.json").write_text(
        json.dumps({"state": "DONE", "finished": True, "user_stopped": False, "timestamp": 101.0}),
        encoding="utf-8",
    )
    evs = watcher.poll()
    assert len(evs) == 1 and evs[0][0] == "grasp_confirmed_held"

    # 4. Status report string
    report = build_status_report(tmp_path)
    assert "激光指引跟随" in report
    assert "机械臂已归位" in report
    assert "12.2伏" in report


def test_full_voice_capability_matrix(tmp_path):
    from atlas_webui_agent import AtlasWebUIAgent
    from voice_control.router import Router

    cat = CommandCatalog()
    router = Router(cat, llm=None)
    assert len(cat.command_ids) == 20

    # 1. Every single one of the 20 catalog commands must route cleanly
    samples = {
        "follow_start": "跟着我",
        "follow_stop": "停止跟随",
        "follow_adjust": "跟近一点",
        "nav_to": "去厨房",
        "nav_cancel": "取消导航",
        "go_home": "回出发点",
        "grasp": "抓黄色固体胶",
        "place": "松开夹爪",
        "grasp_retry": "再抓一次",
        "arm_reset": "机械臂归位",
        "arm_fold": "收起手臂",
        "laser_start": "激光笔模式",
        "laser_stop": "关闭指引模式",
        "pause": "暂停",
        "resume": "继续",
        "stop_all": "全部停止",
        "report_status": "当前状态",
        "query_battery": "电量多少",
        "where_am_i": "我在哪",
        "who_are_you": "你是谁",
    }
    assert set(samples.keys()) == set(cat.command_ids)
    for cid, phrase in samples.items():
        outcome = router.route(phrase)
        assert outcome.ok is True, (cid, phrase, outcome)
        assert outcome.command_id == cid, (cid, phrase, outcome)
        if cid in UNSUPPORTED_NAV_REPLIES:
            assert UNSUPPORTED_NAV_REPLIES[cid]
        if cid == "who_are_you":
            assert "导航" not in outcome.reply
            assert "机械臂控制" in outcome.reply

    # 2. Bare-object & filler grasp, relax/enable, stop/battery shortcuts, demo shortcuts
    assert router.route("抓固体胶").command_id == "grasp"
    assert match_bridge_shortcut("帮我把那个固体胶拿起来")["params"] == {"object": "gluestick"}
    assert match_bridge_shortcut("机械臂卸力")["task_id"] == "arm_relax"
    assert match_bridge_shortcut("机械臂上力")["task_id"] == "arm_enable"
    assert match_bridge_shortcut("紧急停止")["task_id"] == "stop_all"
    assert match_bridge_shortcut("看看电压")["task_id"] == "query_battery"
    assert match_bridge_shortcut("开始示教")["action"] == "start"
    assert match_bridge_shortcut("结束示教")["action"] == "stop"
    assert match_bridge_shortcut("放弃示教")["action"] == "discard"

    # 3. Direct wake-free KWS keywords
    assert DIRECT_WAKE_COMMANDS == {"小车停下": "stop_all", "小车急停": "stop_all", "小车卸力": "arm_relax"}

    # 4. Hardware executor handles every arm/grasp/safety/battery action
    driver = FakeDriver(port_available=True, voltage=12.0)
    ctrl = VoiceExecutorController(work_dir=tmp_path, driver=driver, grasp_backend="yolo", yolo_model=tmp_path / "missing.om", webui_stop_fn=lambda: None)
    assert ctrl.boot_home(wait_sec=0.05)["state"] == "home"
    for tid in ("arm_reset", "arm_fold", "arm_relax", "arm_enable", "place", "pause", "stop_all", "query_battery"):
        ctrl.handle_command({"ok": True, "task_id": tid, "params": {}})
    # Grasp without model reports honest unavailable instead of silent drop
    ctrl.handle_command({"ok": True, "task_id": "grasp", "params": {"object": "gluestick"}})
    assert json.loads((tmp_path / "arm_status.json").read_text(encoding="utf-8"))["event"] == "grasp_unavailable"

    # 5. WebUI agent exposes arm status alongside vla/visual_follow/demo and shuts down cleanly without serve_forever()
    agent = AtlasWebUIAgent(bind_host="127.0.0.1", port=0, work_dir=tmp_path, dry_run=True, tts_udp_port=0)
    try:
        st = agent.build_status()
        assert st["ok"] is True
        assert "arm" in st and st["arm"]["event"] == "grasp_unavailable"
        assert "vla" in st and "visual_follow" in st and "demo" in st
    finally:
        agent.shutdown()


def test_esp_text_speaker_echo_gate_and_torque_preserving_connect(tmp_path):
    from atlas_voice_bridge import EspTextSpeaker
    from atlas_voice_executor import ArmHardwareDriver

    spk = EspTextSpeaker("127.0.0.1", 59999)
    try:
        spk.say("我在")
        assert spk.is_speaking is True
        # Room noise during USB/UART lag BEFORE ESP32 starts muting must NOT prematurely clear speaking.
        assert spk.observe_mic_peak(500) is True
        assert spk.is_speaking is True
        # After >=2 strict-zero echo-mute frames from ESP32, subsequent real mic audio clears speaking.
        assert spk.observe_mic_peak(0) is True
        assert spk.observe_mic_peak(0) is True
        assert spk.observe_mic_peak(200) is False
        assert spk.is_speaking is False
    finally:
        spk.close()

    # Verify _connect_preserving_torque skips configure() when torque is already enabled (no mid-air drop)
    class FakeBus:
        def __init__(self, torque_val):
            self.torque_val = torque_val
            self.writes = []

        def connect(self):
            pass

        def read(self, reg, motor, normalize=False):
            return self.torque_val

        def sync_read(self, reg, motors):
            return {m: 10.0 for m in motors}

        def sync_write(self, reg, val, num_retry=0):
            self.writes.append((reg, val))

    class FakeRobot:
        arm_motors = ["arm_shoulder_pan", "arm_shoulder_lift"]
        base_motors = ["base_left_wheel"]
        cameras = {}

        def __init__(self, torque_val):
            self.bus = FakeBus(torque_val)
            self.configured = False

        def configure(self):
            self.configured = True

    drv = ArmHardwareDriver(work_dir=tmp_path, dry_run=True)
    r_on = FakeRobot(1)
    drv._connect_preserving_torque(r_on)
    assert r_on.configured is False
    assert any(reg == "Goal_Position" for reg, _ in r_on.bus.writes)

    r_off = FakeRobot(0)
    drv._connect_preserving_torque(r_off)
    assert r_off.configured is True
