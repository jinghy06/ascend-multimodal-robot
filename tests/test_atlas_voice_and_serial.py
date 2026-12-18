import json
import socket
import struct
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "voice_control"))

import atlas_serial_control as serial_ctrl
from atlas_demo_recorder import DemoCommandManager
from atlas_voice_logic import (
    STOP_INTERRUPT_COMMANDS,
    LocalLlamaIntentClient,
    StateEventWatcher,
    execute_demo_shortcut,
    match_bridge_shortcut,
)
from voice_control.command_rules import CommandCatalog
from voice_control.router import Router


def test_bridge_shortcuts_cover_bare_objects_and_demo_controls(tmp_path):
    m_orange = match_bridge_shortcut("抓起橘子")
    assert m_orange is not None
    assert m_orange["task_id"] == "grasp"
    assert m_orange["params"] == {"color": "orange", "object": "orange"}

    m_cup = match_bridge_shortcut("把杯子拿起来")
    assert m_cup is not None
    assert m_cup["params"] == {"object": "cup"}

    m_demo = match_bridge_shortcut("开始示教")
    assert m_demo is not None and m_demo["kind"] == "demo" and m_demo["action"] == "start"

    res_start = execute_demo_shortcut("start", tmp_path)
    assert res_start["ok"] is True
    assert json.loads((tmp_path / "demo_command.json").read_text(encoding="utf-8"))["active"] is True

    res_stop = execute_demo_shortcut("stop", tmp_path)
    assert res_stop["ok"] is True
    assert json.loads((tmp_path / "demo_command.json").read_text(encoding="utf-8"))["active"] is False

    assert "stop_all" in STOP_INTERRUPT_COMMANDS


def test_local_llama_intent_client_routes_through_whitelist():
    responses = iter(
        [
            '{"task_id":"nav_to","params":{"location":"kitchen"},"reply":"好的，去厨房。"}',
            '{"task_id":"unknown","params":{},"reply":""}',
        ]
    )

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            _ = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            body = json.dumps({"choices": [{"message": {"content": next(responses)}}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        catalog = CommandCatalog()
        client = LocalLlamaIntentClient(catalog, url=f"http://127.0.0.1:{srv.server_address[1]}/v1/chat/completions")
        router = Router(catalog, llm=client)

        hit = router.route("麻烦你移步到做饭的房间那边")
        assert hit.ok is True
        assert hit.source == "llm"
        assert hit.command_id == "nav_to"
        assert hit.params == {"location": "kitchen"}

        miss = router.route("今天天气真不错")
        assert miss.ok is False
        assert miss.source == "fallback"
    finally:
        srv.shutdown()
        srv.server_close()


def test_state_event_watcher_emits_transitions_only(tmp_path):
    (tmp_path / "visual_follow_status.json").write_text(
        json.dumps({"mode": "idle", "active": False, "target_found": False}), encoding="utf-8"
    )
    (tmp_path / "vla_status.json").write_text(
        json.dumps({"state": "idle", "event": None, "timestamp": 1.0}), encoding="utf-8"
    )
    (tmp_path / "demo_status.json").write_text(
        json.dumps({"recording": False, "status": "idle", "episode_id": None}), encoding="utf-8"
    )

    watcher = StateEventWatcher(tmp_path, style_select=None)
    assert watcher.poll() == []

    # 1. Visual follow started
    (tmp_path / "visual_follow_status.json").write_text(
        json.dumps({"mode": "person", "active": True, "target_found": True}), encoding="utf-8"
    )
    events = watcher.poll()
    assert events and events[0][0] == "follow_started"

    # 2. VLA grasp confirmed
    (tmp_path / "vla_status.json").write_text(
        json.dumps({"state": "succeeded", "event": "grasp_confirmed_held", "timestamp": time.time() + 5}),
        encoding="utf-8",
    )
    events = watcher.poll()
    assert events and events[0][0] == "grasp_confirmed_held"

    # 3. Demo saved
    ep_meta = tmp_path / "demonstrations" / "20261127_001" / "meta"
    ep_meta.mkdir(parents=True)
    (ep_meta / "info.json").write_text(json.dumps({"total_episodes": 1, "total_frames": 10}), encoding="utf-8")
    (tmp_path / "demo_status.json").write_text(
        json.dumps({"recording": False, "status": "saved", "episode_id": "20261127_001"}), encoding="utf-8"
    )
    events = watcher.poll()
    assert events == [("demo_saved", "示教已保存，共1条")]


def test_serial_control_dispatch_new_commands(tmp_path):
    class FakeManager:
        def start(self):
            return {"ok": True}

        def stop(self):
            return {"ok": True}

        def status(self):
            return {"running": False, "pid": None}

    ep_meta = tmp_path / "demonstrations" / "20261127_01" / "meta"
    ep_meta.mkdir(parents=True)
    (ep_meta / "info.json").write_text(json.dumps({"total_episodes": 1, "total_frames": 10}), encoding="utf-8")
    demo_mgr = DemoCommandManager(FakeManager(), tmp_path)

    res_vla = serial_ctrl.dispatch(FakeManager(), "vla_start", demo_mgr, {"task": "pick up the red cup"}, work_dir=tmp_path)
    assert res_vla["ok"] is True
    assert json.loads((tmp_path / "vla_command.json").read_text(encoding="utf-8"))["active"] is True

    res_stop = serial_ctrl.dispatch(FakeManager(), "vla_stop", demo_mgr, {}, work_dir=tmp_path)
    assert res_stop["ok"] is True
    assert json.loads((tmp_path / "vla_command.json").read_text(encoding="utf-8"))["active"] is False
    assert json.loads((tmp_path / "last_voice_command.json").read_text(encoding="utf-8"))["task_id"] == "stop_all"

    res_sys = serial_ctrl.dispatch(FakeManager(), "system_status", demo_mgr, {}, work_dir=tmp_path)
    assert res_sys["ok"] is True and res_sys["saved_episodes"] == 1

    res_disc = serial_ctrl.dispatch(FakeManager(), "demo_discard", demo_mgr, {}, work_dir=tmp_path)
    assert res_disc["ok"] is True and res_disc["saved_episodes"] == 0


def test_serial_control_esp32_leader_dispatch_and_teleop_passthrough(tmp_path):
    class FakeManager:
        def start(self):
            return {"ok": True}

        def stop(self):
            return {"ok": True}

        def status(self):
            return {"running": False, "pid": None}

    calls = []

    def fake_agent(path, method="GET", body=None, timeout=10.0):
        calls.append((path, method, body))
        if path == "/api/mode/leader":
            return {"ok": True, "active_mode": "leader", "pid": 123}
        if path == "/api/mode/stop":
            return {"ok": True, "active_mode": "idle"}
        if path == "/api/estop":
            return {"ok": True, "status": "estop_triggered"}
        if path == "/api/status":
            return {
                "ok": True,
                "mem_available_mib": 1950,
                "active_mode": "leader",
                "running": True,
                "demo": {"recording": True, "status": "recording", "frames": 12, "saved_episodes": 2},
                "visual_follow": {"mode": "idle", "active": False},
                "vla": {"state": "offline"},
            }
        if path == "/api/demos":
            return {
                "ok": True,
                "summary": {"valid": 1, "empty": 0, "corrupt": 0, "valid_frames": 120},
                "episodes": [{"name": "20261128_100000", "status": "valid", "frames": 120, "tasks": ["pick up the orange"], "max_arm_delta": 3.2, "max_vel_delta": 0.05, "issues": []}],
            }
        if path == "/api/demos/prune":
            return {"ok": True, "removed": []}
        if path == "/api/demos/20261128_100000" and method == "DELETE":
            return {"ok": True, "deleted": "20261128_100000"}
        if path == "/api/demos/merge":
            return {"ok": True, "total_episodes": 1, "total_frames": 120, "tasks": ["pick up the orange"]}
        raise AssertionError(f"unexpected path: {path}")

    assert serial_ctrl.dispatch(FakeManager(), "leader_start", work_dir=tmp_path, agent_caller=fake_agent)["active_mode"] == "leader"
    assert serial_ctrl.dispatch(FakeManager(), "leader_stop", work_dir=tmp_path, agent_caller=fake_agent)["active_mode"] == "idle"
    assert serial_ctrl.dispatch(FakeManager(), "estop", work_dir=tmp_path, agent_caller=fake_agent)["status"] == "estop_triggered"
    st = serial_ctrl.dispatch(FakeManager(), "webui_status", work_dir=tmp_path, agent_caller=fake_agent)
    assert st["transport"] == "esp32_wifi"
    assert st["demo"]["frames"] == 12
    demos = serial_ctrl.dispatch(FakeManager(), "demos_list", work_dir=tmp_path, agent_caller=fake_agent)
    assert demos["summary"]["valid"] == 1 and demos["episodes"][0]["name"] == "20261128_100000"
    assert serial_ctrl.dispatch(FakeManager(), "demos_prune", work_dir=tmp_path, agent_caller=fake_agent)["ok"] is True
    assert serial_ctrl.dispatch(FakeManager(), "demos_delete", payload={"task": "20261128_100000"}, work_dir=tmp_path, agent_caller=fake_agent)["deleted"] == "20261128_100000"
    assert serial_ctrl.dispatch(FakeManager(), "demos_delete", payload={"task": "../bad"}, work_dir=tmp_path, agent_caller=fake_agent)["ok"] is False
    assert serial_ctrl.dispatch(FakeManager(), "demos_merge", work_dir=tmp_path, agent_caller=fake_agent)["total_frames"] == 120
    assert len(calls) == 8

    # Binary USB_FRAME_TELEOP_UP -> UDP loopback server -> UDP ACK -> USB_FRAME_TELEOP_DOWN
    udp_srv = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    udp_srv.bind(("127.0.0.1", 0))
    udp_srv.settimeout(2.0)
    teleop_port = udp_srv.getsockname()[1]

    up_payload = b'{"seq":1,"arm":{"arm_shoulder_pan.pos":5.0}}'
    down_payload = b'{"ok":true,"acks":1}'
    up_frame = struct.pack("<2sBBH", serial_ctrl.USB_AUDIO_MAGIC, serial_ctrl.USB_FRAME_TELEOP_UP, 0, len(up_payload)) + up_payload

    class FakeSerial:
        def __init__(self, initial_bytes):
            self.rx = bytearray(initial_bytes)
            self.tx = bytearray()
            self.down_event = threading.Event()

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        @property
        def in_waiting(self):
            return len(self.rx)

        def read(self, n):
            if self.rx:
                chunk = bytes(self.rx[:n])
                del self.rx[:n]
                return chunk
            time.sleep(0.02)
            return b""

        def write(self, data):
            self.tx.extend(data)
            if serial_ctrl.USB_AUDIO_MAGIC + bytes([serial_ctrl.USB_FRAME_TELEOP_DOWN]) in self.tx:
                self.down_event.set()
            return len(data)

        def flush(self):
            pass

    fake_link = FakeSerial(up_frame)
    received = {}

    def udp_echo():
        data, addr = udp_srv.recvfrom(1024)
        received["data"] = data
        udp_srv.sendto(down_payload, addr)

    t_udp = threading.Thread(target=udp_echo, daemon=True)
    t_udp.start()

    with mock.patch.object(serial_ctrl.serial, "Serial", return_value=fake_link):
        t_srv = threading.Thread(
            target=serial_ctrl.serve,
            args=(FakeManager(), "FAKE_PORT"),
            kwargs={"mic_udp_port": 0, "speaker_udp_port": 0, "tts_udp_port": 0, "subtitle_udp_port": 0, "teleop_udp_port": teleop_port, "enable_audio": False},
            daemon=True,
        )
        t_srv.start()
        assert fake_link.down_event.wait(timeout=3.0)

    t_udp.join(timeout=1.0)
    udp_srv.close()
    assert received["data"] == up_payload
    expected_down = struct.pack("<2sBBH", serial_ctrl.USB_AUDIO_MAGIC, serial_ctrl.USB_FRAME_TELEOP_DOWN, 0, len(down_payload)) + down_payload
    assert expected_down in fake_link.tx


def test_vla_test_manager_and_dispatch_lifecycle(tmp_path):
    class TrackingGamepad:
        def __init__(self):
            self.running = True
            self.stopped = False

        def start(self):
            self.running = True
            return {"ok": True}

        def stop(self):
            self.running = False
            self.stopped = True
            return {"ok": True}

        def status(self):
            return {"running": self.running, "pid": 999 if self.running else None}

    models_dir = tmp_path / "models" / "smolvla-gluestick-20261201"
    models_dir.mkdir(parents=True)
    (models_dir / "config.json").write_text("{}", encoding="utf-8")
    (models_dir / "model.safetensors").write_bytes(b"fake")

    (tmp_path / "visual_follow_status.json").write_text(
        json.dumps({"mode": "person", "active": True}), encoding="utf-8"
    )

    agent_calls = []

    def fake_agent(path, method="GET", body=None, timeout=10.0):
        agent_calls.append((path, method))
        return {"ok": True}

    gp = TrackingGamepad()
    vla_mgr = serial_ctrl.VlaTestManager(
        work_dir=tmp_path,
        checkpoint_roots=[tmp_path / "models"],
        device="cpu",
    )

    try:
        # Missing explicit checkpoint fails cleanly when dry_run=False.
        miss = serial_ctrl.dispatch(
            gp,
            "vla_test_start",
            payload={"task": "pick up the gluestick", "checkpoint": "nonexistent", "dry_run": False},
            work_dir=tmp_path,
            agent_caller=fake_agent,
            vla_manager=vla_mgr,
        )
        assert miss["ok"] is False
        assert "nonexistent" in miss["error"]

        # Start dry_run model test: stops gamepad + leader + visual_follow (via follow_stop) and runs to completion.
        res = serial_ctrl.dispatch(
            gp,
            "vla_test_start",
            payload={"task": "pick up the gluestick", "dry_run": True, "max_steps": 6, "replan_steps": 3},
            work_dir=tmp_path,
            agent_caller=fake_agent,
            vla_manager=vla_mgr,
        )
        assert res["ok"] is True
        assert res["cold_start"] is True
        assert gp.stopped is True
        assert ("/api/mode/stop", "POST") in agent_calls
        voice_cmd = json.loads((tmp_path / "last_voice_command.json").read_text(encoding="utf-8"))
        assert voice_cmd["task_id"] == "follow_stop"

        # Wait for the spawned dry-run atlas_vla_service.py to complete all 6 steps.
        deadline = time.time() + 15.0
        st = {}
        while time.time() < deadline:
            st = serial_ctrl.dispatch(gp, "vla_test_status", work_dir=tmp_path, vla_manager=vla_mgr)
            if st.get("state") == "succeeded":
                break
            time.sleep(0.15)
        assert st.get("state") == "succeeded", f"Unexpected VLA status: {st}"
        assert st.get("steps") == 6
        assert st.get("checkpoint") == "smolvla-gluestick-20261201"
        assert st.get("available_checkpoints") == ["smolvla-gluestick-20261201"]
        first_pid = st["pid"]
        assert first_pid is not None

        # Second test changing no_hardware & max_steps still reuses warm process (zero cold-start reload).
        res2 = serial_ctrl.dispatch(
            gp,
            "vla_test_start",
            payload={"task": "pick up the gluestick", "dry_run": True, "no_hardware": True, "max_steps": 8, "replan_steps": 4},
            work_dir=tmp_path,
            agent_caller=fake_agent,
            vla_manager=vla_mgr,
        )
        assert res2["ok"] is True
        assert res2["cold_start"] is False
        assert res2["pid"] == first_pid
        cmd_written = json.loads((tmp_path / "vla_command.json").read_text(encoding="utf-8"))
        assert cmd_written["no_hardware"] is True
        assert cmd_written["max_steps"] == 8
        assert cmd_written["replan_steps"] == 4

        # Stop test writes stop commands while keeping process warm.
        stop_res = serial_ctrl.dispatch(gp, "vla_test_stop", work_dir=tmp_path, vla_manager=vla_mgr)
        assert stop_res["ok"] is True
        assert json.loads((tmp_path / "vla_command.json").read_text(encoding="utf-8"))["active"] is False

        # Unload terminates background VLA process and resets status to offline.
        unload_res = serial_ctrl.dispatch(gp, "vla_unload", work_dir=tmp_path, vla_manager=vla_mgr)
        assert unload_res["ok"] is True
        assert unload_res["service_running"] is False
        assert unload_res["state"] == "offline"
    finally:
        vla_mgr.unload()


def test_esp32_web_ui_and_main_expose_model_test_feature():
    root = Path(__file__).resolve().parents[1] / "esp32_idf_voice_terminal" / "main"
    web_ui = (root / "web_ui.h").read_text(encoding="utf-8")
    main_c = (root / "main.c").read_text(encoding="utf-8")

    assert "开始模型测试" in web_ui
    assert "pick up the gluestick" in web_ui
    for route in ("/vla/test/start", "/vla/test/stop", "/vla/test/status", "/vla/unload"):
        assert route in web_ui
        assert route in main_c
    assert "vla_test_start" in main_c
    assert "vla_unload" in main_c


def test_serial_control_resends_audio_on_after_mic_silence():
    class FakeManager:
        def start(self):
            return {"ok": True}

        def stop(self):
            return {"ok": True}

        def status(self):
            return {"running": False, "pid": None}

    mic_frame = struct.pack("<2sBBH", serial_ctrl.USB_AUDIO_MAGIC, serial_ctrl.USB_FRAME_MIC, 0, serial_ctrl.PCM_FRAME_BYTES) + b"\x00" * serial_ctrl.PCM_FRAME_BYTES

    class FakeSerialAudio:
        def __init__(self):
            self.rx = bytearray(mic_frame)
            self.audio_on_count = 0
            self.recovered = threading.Event()
            self.started = time.monotonic()

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        @property
        def in_waiting(self):
            return len(self.rx)

        def read(self, n):
            if self.rx:
                chunk = bytes(self.rx[:n])
                del self.rx[:n]
                return chunk
            time.sleep(0.05)
            if time.monotonic() - self.started > 4.2:
                raise serial_ctrl.serial.SerialException("done")
            return b""

        def write(self, data):
            if b'"audio_on"' in data:
                self.audio_on_count += 1
                if self.audio_on_count >= 2:
                    self.recovered.set()
            return len(data)

        def flush(self):
            pass

    fake_link = FakeSerialAudio()
    with mock.patch.object(serial_ctrl.serial, "Serial", return_value=fake_link):
        t = threading.Thread(
            target=serial_ctrl.serve,
            args=(FakeManager(), "FAKE_PORT"),
            kwargs={"mic_udp_port": 0, "speaker_udp_port": 0, "tts_udp_port": 0, "subtitle_udp_port": 0, "teleop_udp_port": 0, "enable_audio": True},
            daemon=True,
        )
        t.start()
        assert fake_link.recovered.wait(timeout=6.0)
        assert fake_link.audio_on_count >= 2
