"""Lightweight Atlas HTTP control, dual-camera MJPEG preview, and dataset manager."""

from __future__ import annotations

import argparse
import io
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

from atlas_demo_recorder import DemoCommandManager, is_valid_episode_dir, read_json, write_json
from atlas_serial_control import VlaTestManager, read_mem_available_mib
from lerobot_dataset_tools import inspect_demos, merge_v21_datasets

DEFAULT_WORK_DIR = Path("/root/so101-lekiwi")
DEFAULT_PREVIEW_DIR = Path("/dev/shm/atlas_cam") if sys.platform.startswith("linux") else None


def _send_udp_tts(payload: str | dict[str, Any], port: int = 5007, host: str = "127.0.0.1") -> None:
    if not port or port <= 0:
        return
    raw = json.dumps(payload, ensure_ascii=False) if isinstance(payload, dict) else str(payload).strip()
    if not raw:
        return
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.sendto(raw.encode("utf-8"), (host, port))
    except OSError:
        pass
    finally:
        sock.close()


def _render_standby_jpeg(cam_name: str, label: str = "IDLE / STANDBY") -> bytes:
    img = np.zeros((240, 320, 3), dtype=np.uint8)
    img[:, :, 0] = 36
    img[:, :, 1] = 26
    img[:, :, 2] = 18
    cv2.putText(img, f"{cam_name.upper()} CAMERA", (18, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (120, 210, 255), 2)
    cv2.putText(img, label, (18, 132), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 200, 220), 1)
    cv2.putText(img, time.strftime("%H:%M:%S"), (18, 170), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (130, 150, 170), 1)
    ok, encoded = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
    return encoded.tobytes() if ok else b""


class _AgentControlAdapter:
    """Adapts AtlasModeManager to the GamepadManager interface expected by DemoCommandManager."""

    def __init__(self, mode_manager: "AtlasModeManager"):
        self.mode_manager = mode_manager

    def status(self) -> dict[str, Any]:
        st = self.mode_manager.status()
        return {"running": st["active_mode"] != "idle", "pid": st.get("pid")}

    def start(self) -> dict[str, Any]:
        st = self.mode_manager.status()
        if st["active_mode"] != "idle":
            return {"ok": True, "status": "already_running", **st}
        return self.mode_manager.start_gamepad()

    def stop(self) -> dict[str, Any]:
        return self.mode_manager.stop_mode()


class AtlasModeManager:
    """Manages mutually exclusive teleop daemons (leader vs gamepad) on Atlas."""

    def __init__(
        self,
        work_dir: str | Path,
        preview_dir: str | Path | None = None,
        dry_run: bool = False,
        tts_udp_port: int = 5007,
    ):
        self.work_dir = Path(work_dir)
        self.preview_dir = Path(preview_dir) if preview_dir is not None else (self.work_dir / ".preview_cache")
        self.dry_run = dry_run
        self.tts_udp_port = tts_udp_port
        self._lock = threading.Lock()
        self._mode = "idle"
        self._proc: subprocess.Popen | None = None
        self._log_handle = None
        self._leader_udp_port = 5055

    def _stop_visual_follow(self) -> None:
        write_json(
            self.work_dir / "last_voice_command.json",
            {
                "timestamp": time.time(),
                "text": "停止",
                "ok": True,
                "source": "webui",
                "task_id": "stop_all",
                "params": {},
                "reply": "好的，全部停止。",
            },
        )

    def _reap_locked(self) -> None:
        if self._proc is not None and self._proc.poll() is not None:
            self._proc = None
            self._mode = "idle"
            if self._log_handle is not None:
                try:
                    self._log_handle.close()
                except OSError:
                    pass
                self._log_handle = None

    def status(self) -> dict[str, Any]:
        with self._lock:
            self._reap_locked()
            running = self._proc is not None and self._proc.poll() is None
            return {
                "active_mode": self._mode if running else "idle",
                "running": running,
                "pid": self._proc.pid if running else None,
                "leader_udp_port": self._leader_udp_port,
            }

    def _stop_locked(self) -> None:
        self._reap_locked()
        if self._proc is not None:
            proc = self._proc
            demo_st = read_json(self.work_dir / "demo_status.json", {}).get("status")
            wait_sec = 30 if demo_st in ("saving", "recording") else 4
            proc.terminate()
            try:
                proc.wait(timeout=wait_sec)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2)
            self._proc = None
        self._mode = "idle"
        if self._log_handle is not None:
            try:
                self._log_handle.close()
            except OSError:
                pass
            self._log_handle = None

    def stop_mode(self) -> dict[str, Any]:
        with self._lock:
            self._stop_locked()
        return {"ok": True, "active_mode": "idle"}

    def start_leader(
        self,
        udp_port: int = 5055,
        rate: float = 30.0,
        record_fps: int = 10,
        dry_run: bool | None = None,
    ) -> dict[str, Any]:
        use_dry = self.dry_run if dry_run is None else bool(dry_run)
        script_dir = Path(__file__).resolve().parent
        script = self.work_dir / "atlas_leader_host.py"
        if not script.is_file():
            script = script_dir / "atlas_leader_host.py"
        if not script.is_file():
            raise RuntimeError(f"Missing {script}")

        with self._lock:
            self._reap_locked()
            if self._mode == "leader" and self._proc is not None and self._leader_udp_port == int(udp_port):
                return {"ok": True, "status": "already_running", "active_mode": "leader", "pid": self._proc.pid, "leader_udp_port": self._leader_udp_port}
            self._stop_locked()
            self._stop_visual_follow()

            log_path = self.work_dir / "leader_host.log"
            self.work_dir.mkdir(parents=True, exist_ok=True)
            self._log_handle = log_path.open("ab", buffering=0)
            cmd = [
                sys.executable,
                "-u",
                str(script),
                "--udp-port",
                str(int(udp_port)),
                "--rate",
                str(float(rate)),
                "--record-fps",
                str(int(record_fps)),
                "--work-dir",
                str(self.work_dir),
                "--preview-dir",
                str(self.preview_dir),
                "--tts-udp-port",
                str(0 if use_dry else self.tts_udp_port),
            ]
            if use_dry:
                cmd.append("--dry-run")
            env = dict(os.environ)
            env["PYTHONPATH"] = f"{script_dir}{os.pathsep}{self.work_dir}"
            self._proc = subprocess.Popen(
                cmd,
                cwd=str(self.work_dir),
                stdin=subprocess.DEVNULL,
                stdout=self._log_handle,
                stderr=subprocess.STDOUT,
                env=env,
            )
            self._mode = "leader"
            self._leader_udp_port = int(udp_port)
            time.sleep(0.4)
            if self._proc.poll() is not None:
                code = self._proc.returncode
                self._stop_locked()
                tail = log_path.read_text(errors="replace")[-1200:] if log_path.is_file() else ""
                raise RuntimeError(f"atlas_leader_host exited ({code}): {tail}")
            return {"ok": True, "status": "started", "active_mode": "leader", "pid": self._proc.pid, "leader_udp_port": self._leader_udp_port}

    def start_gamepad(self) -> dict[str, Any]:
        script_dir = Path(__file__).resolve().parent
        script = self.work_dir / "so101_lekiwi_gamepad.py"
        if not script.is_file():
            script = script_dir / "so101_lekiwi_gamepad.py"
        if not script.is_file():
            raise RuntimeError(f"Missing {script}")

        with self._lock:
            self._reap_locked()
            if self._mode == "gamepad" and self._proc is not None:
                return {"ok": True, "status": "already_running", "active_mode": "gamepad", "pid": self._proc.pid}
            self._stop_locked()
            self._stop_visual_follow()

            log_path = self.work_dir / "gamepad.log"
            self.work_dir.mkdir(parents=True, exist_ok=True)
            self._log_handle = log_path.open("ab", buffering=0)
            cmd = [
                sys.executable,
                "-u",
                str(script),
                "--input-backend",
                "usb",
                "--arm-step",
                "0.7",
                "--rate",
                "30",
                "--record-fps",
                "10",
            ]
            self._proc = subprocess.Popen(
                cmd,
                cwd=str(self.work_dir),
                stdin=subprocess.DEVNULL,
                stdout=self._log_handle,
                stderr=subprocess.STDOUT,
            )
            self._mode = "gamepad"
            time.sleep(0.5)
            if self._proc.poll() is not None:
                code = self._proc.returncode
                self._stop_locked()
                tail = log_path.read_text(errors="replace")[-1200:] if log_path.is_file() else ""
                raise RuntimeError(f"so101_lekiwi_gamepad exited ({code}): {tail}")
            return {"ok": True, "status": "started", "active_mode": "gamepad", "pid": self._proc.pid}


def _safe_child(parent: Path, name: str) -> Path:
    if not name or "/" in name or "\\" in name or name in (".", ".."):
        raise ValueError("invalid name")
    resolved_parent = parent.resolve()
    candidate = (resolved_parent / name).resolve()
    if candidate.parent != resolved_parent:
        raise ValueError("path traversal blocked")
    return candidate


_SYSTEMD_SERVICES = (
    "atlas-serial-control",
    "atlas-voice-bridge",
    "atlas-visual-follow",
    "atlas-qwen-cpu",
    "atlas-voice-executor",
)
_SYSTEMD_CACHE_LOCK = threading.Lock()
_SYSTEMD_CACHE: tuple[float, dict[str, str]] = (0.0, {})


def _query_systemd_services(ttl_sec: float = 5.0) -> dict[str, str]:
    if not sys.platform.startswith("linux"):
        return {}
    global _SYSTEMD_CACHE
    now = time.monotonic()
    with _SYSTEMD_CACHE_LOCK:
        if now - _SYSTEMD_CACHE[0] < ttl_sec and _SYSTEMD_CACHE[1]:
            return dict(_SYSTEMD_CACHE[1])
    out: dict[str, str] = {}
    try:
        res = subprocess.run(
            ["systemctl", "is-active", *_SYSTEMD_SERVICES],
            capture_output=True,
            text=True,
            timeout=2,
        )
        lines = [ln.strip() for ln in res.stdout.splitlines()]
        for idx, svc in enumerate(_SYSTEMD_SERVICES):
            out[svc] = lines[idx] if idx < len(lines) and lines[idx] else "unknown"
    except Exception:
        out = {svc: "unknown" for svc in _SYSTEMD_SERVICES}
    with _SYSTEMD_CACHE_LOCK:
        _SYSTEMD_CACHE = (now, out)
    return dict(out)


class _AgentServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, addr, handler, agent: "AtlasWebUIAgent"):
        super().__init__(addr, handler)
        self.agent = agent


class AtlasWebUIAgent:
    """Coordinates Atlas status, mode processes, MJPEG preview, dataset QA/merge, and estop."""

    def __init__(
        self,
        bind_host: str = "0.0.0.0",
        port: int = 8766,
        work_dir: str | Path = DEFAULT_WORK_DIR,
        preview_dir: str | Path | None = DEFAULT_PREVIEW_DIR,
        dry_run: bool = False,
        tts_udp_port: int = 5007,
    ):
        self.work_dir = Path(work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.preview_dir = Path(preview_dir) if preview_dir is not None else (self.work_dir / ".preview_cache")
        self.preview_dir.mkdir(parents=True, exist_ok=True)
        self.thumb_dir = self.work_dir / ".demo_previews"
        self.tts_udp_port = tts_udp_port
        self.mode_manager = AtlasModeManager(
            self.work_dir,
            preview_dir=self.preview_dir,
            dry_run=dry_run,
            tts_udp_port=tts_udp_port,
        )
        self.demo_manager = DemoCommandManager(_AgentControlAdapter(self.mode_manager), self.work_dir)
        self.vla_manager = VlaTestManager(self.work_dir, device="cpu" if dry_run else "npu")
        self.stop_event = threading.Event()
        self._serving = False
        self.server = _AgentServer((bind_host, port), _make_agent_handler(), self)
        self.port = int(self.server.server_address[1])

    def build_status(self) -> dict[str, Any]:
        mode_st = self.mode_manager.status()
        demo_st = self.demo_manager.status()
        visual_st = read_json(self.work_dir / "visual_follow_status.json", {"mode": "idle", "active": False})
        vla_st = self.vla_manager.status()
        arm_st = read_json(self.work_dir / "arm_status.json", {"state": "unknown", "torque_enabled": False})
        preview_active = any(
            (self.preview_dir / f"{cam}.jpg").is_file()
            and (time.time() - (self.preview_dir / f"{cam}.jpg").stat().st_mtime) < 3.0
            for cam in ("front", "wrist")
        )
        return {
            "ok": True,
            "mem_available_mib": vla_st.get("mem_available_mib") or read_mem_available_mib(),
            **mode_st,
            "demo": demo_st,
            "visual_follow": visual_st,
            "vla": vla_st,
            "arm": arm_st,
            "services": _query_systemd_services(),
            "preview_active": preview_active,
        }

    def estop(self) -> dict[str, Any]:
        now = time.time()
        self.mode_manager.stop_mode()
        write_json(self.work_dir / "vla_command.json", {"active": False, "timestamp": now})
        write_json(
            self.work_dir / "last_voice_command.json",
            {
                "timestamp": now,
                "text": "急停",
                "ok": True,
                "source": "webui_estop",
                "task_id": "stop_all",
                "params": {},
                "reply": "已急停。",
            },
        )
        _send_udp_tts({"cmd": "tts_cancel"}, port=self.tts_udp_port)
        return {"ok": True, "status": "estop_triggered", "timestamp": now}

    def serve_forever(self) -> None:
        self._serving = True
        try:
            self.server.serve_forever(poll_interval=0.2)
        finally:
            self._serving = False

    def shutdown(self) -> None:
        self.stop_event.set()
        self.mode_manager.stop_mode()
        if self.vla_manager.process is not None:
            self.vla_manager.unload()
        if self._serving:
            self.server.shutdown()
        self.server.server_close()


def _make_agent_handler():
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.end_headers()
            self.wfile.write(body)

        def _read_json_body(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length") or 0)
            if length <= 0:
                return {}
            raw = self.rfile.read(length)
            try:
                data = json.loads(raw.decode("utf-8"))
                return data if isinstance(data, dict) else {}
            except json.JSONDecodeError:
                return {}

        def do_OPTIONS(self):
            self._send_json(200, {"ok": True})

        def do_GET(self):
            agent: AtlasWebUIAgent = self.server.agent
            path = self.path.split("?", 1)[0]
            try:
                if path == "/api/status":
                    self._send_json(200, agent.build_status())
                    return

                if path == "/api/vla/status":
                    self._send_json(200, agent.vla_manager.status())
                    return

                if path == "/api/demos":
                    demos_dir = agent.work_dir / "demonstrations"
                    report = inspect_demos(demos_dir, export_preview_dir=agent.thumb_dir)
                    self._send_json(200, {"ok": True, **report})
                    return

                if path.startswith("/api/demos/") and path.endswith("/preview.jpg"):
                    ep_name = path[len("/api/demos/") : -len("/preview.jpg")]
                    img_path = _safe_child(agent.thumb_dir, f"{ep_name}.jpg")
                    if not img_path.is_file():
                        self._send_json(404, {"ok": False, "error": "preview not found"})
                        return
                    data = img_path.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Content-Length", str(len(data)))
                    self.send_header("Access-Control-Allow-Origin", "*")
                    self.end_headers()
                    self.wfile.write(data)
                    return

                if path.startswith("/api/demos/download/") and path.endswith(".tar.gz"):
                    name = path[len("/api/demos/download/") : -len(".tar.gz")]
                    target_dir = _safe_child(agent.work_dir, name)
                    if not target_dir.is_dir():
                        self._send_json(404, {"ok": False, "error": "dataset not found"})
                        return
                    tmp_path: Path | None = None
                    try:
                        with tempfile.NamedTemporaryFile(
                            prefix=f".{target_dir.name}_",
                            suffix=".tar.gz",
                            dir=str(agent.work_dir),
                            delete=False,
                        ) as tmp_f:
                            tmp_path = Path(tmp_f.name)
                        with tarfile.open(tmp_path, mode="w:gz", compresslevel=1) as tf:
                            tf.add(target_dir, arcname=target_dir.name)
                        total_bytes = tmp_path.stat().st_size
                        self.send_response(200)
                        self.send_header("Content-Type", "application/gzip")
                        self.send_header("Content-Disposition", f'attachment; filename="{target_dir.name}.tar.gz"')
                        self.send_header("Content-Length", str(total_bytes))
                        self.send_header("Access-Control-Allow-Origin", "*")
                        self.end_headers()
                        with tmp_path.open("rb") as fp:
                            shutil.copyfileobj(fp, self.wfile, length=65536)
                    finally:
                        if tmp_path is not None:
                            try:
                                tmp_path.unlink(missing_ok=True)
                            except OSError:
                                pass
                    return

                if path in ("/stream/front.mjpg", "/stream/wrist.mjpg"):
                    cam = "front" if "front" in path else "wrist"
                    self.send_response(200)
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                    self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
                    self.send_header("Access-Control-Allow-Origin", "*")
                    self.end_headers()
                    jpg_file = agent.preview_dir / f"{cam}.jpg"
                    standby = _render_standby_jpeg(cam)
                    while not agent.stop_event.is_set():
                        frame_bytes = standby
                        try:
                            if jpg_file.is_file() and (time.time() - jpg_file.stat().st_mtime) < 3.0:
                                raw = jpg_file.read_bytes()
                                if raw:
                                    frame_bytes = raw
                        except OSError:
                            pass
                        try:
                            header = (
                                b"--frame\r\n"
                                b"Content-Type: image/jpeg\r\n"
                                + f"Content-Length: {len(frame_bytes)}\r\n\r\n".encode("ascii")
                            )
                            self.wfile.write(header + frame_bytes + b"\r\n")
                            self.wfile.flush()
                        except (BrokenPipeError, ConnectionResetError, OSError):
                            break
                        agent.stop_event.wait(0.1)
                    return

                self._send_json(404, {"ok": False, "error": "not found"})
            except Exception as exc:
                self._send_json(500, {"ok": False, "error": str(exc)})

        def do_POST(self):
            agent: AtlasWebUIAgent = self.server.agent
            path = self.path.split("?", 1)[0]
            body = self._read_json_body()
            try:
                if path == "/api/mode/leader":
                    res = agent.mode_manager.start_leader(
                        udp_port=int(body.get("udp_port", 5055)),
                        rate=float(body.get("rate", 30.0)),
                        record_fps=int(body.get("record_fps", 10)),
                        dry_run=body.get("dry_run"),
                    )
                    self._send_json(200, res)
                    return
                if path == "/api/mode/gamepad":
                    self._send_json(200, agent.mode_manager.start_gamepad())
                    return
                if path == "/api/mode/stop":
                    self._send_json(200, agent.mode_manager.stop_mode())
                    return
                if path == "/api/demo/start":
                    task = str(body.get("task") or "pick up the gluestick").strip() or "pick up the gluestick"
                    try:
                        (agent.work_dir / "last_demo_task.txt").write_text(task, encoding="utf-8")
                    except OSError:
                        pass
                    self._send_json(200, agent.demo_manager.start(task=task))
                    return
                if path == "/api/demo/task":
                    task = str(body.get("task") or "").strip()
                    if task:
                        (agent.work_dir / "last_demo_task.txt").write_text(task, encoding="utf-8")
                    self._send_json(200, {"ok": True, "task": task})
                    return
                if path == "/api/demo/stop":
                    self._send_json(200, agent.demo_manager.stop())
                    return
                if path == "/api/demo/discard":
                    self._send_json(200, agent.demo_manager.discard_last())
                    return
                if path == "/api/demos/prune":
                    removed = agent.demo_manager.prune_empty_dirs()
                    self._send_json(200, {"ok": True, "removed": removed, "count": len(removed)})
                    return
                if path == "/api/demos/merge":
                    out_name = str(body.get("output_name") or "merged_lekiwi_v21").strip()
                    out_dir = _safe_child(agent.work_dir, out_name)
                    task_filter = body.get("task") or None
                    min_frames = int(body.get("min_frames", 10))
                    summary = merge_v21_datasets(
                        agent.work_dir / "demonstrations",
                        out_dir,
                        task_filter=task_filter,
                        min_frames=min_frames,
                        copy_mode="auto",
                    )
                    self._send_json(
                        200,
                        {"ok": True, **summary, "download_url": f"/api/demos/download/{out_dir.name}.tar.gz"},
                    )
                    return
                if path == "/api/vla/start":
                    task = str(body.get("task") or "pick up the gluestick").strip() or "pick up the gluestick"
                    res = agent.vla_manager.start_test(
                        task=task,
                        checkpoint=body.get("checkpoint"),
                        no_hardware=body.get("no_hardware", False),
                        dry_run=body.get("dry_run", agent.mode_manager.dry_run),
                        max_steps=body.get("max_steps", 80),
                        replan_steps=body.get("replan_steps", 8),
                    )
                    self._send_json(200, res)
                    return
                if path == "/api/vla/stop":
                    self._send_json(200, agent.vla_manager.stop_test())
                    return
                if path == "/api/vla/sleep":
                    write_json(
                        agent.work_dir / "vla_command.json",
                        {"active": False, "action": "sleep", "timestamp": time.time()},
                    )
                    self._send_json(200, {"ok": True, "status": "sleeping"})
                    return
                if path == "/api/vla/unload":
                    self._send_json(200, agent.vla_manager.unload())
                    return
                if path == "/api/voice/cmd":
                    task_id = str(body.get("task_id") or "").strip()
                    if task_id:
                        write_json(
                            agent.work_dir / "last_voice_command.json",
                            {
                                "timestamp": time.time(),
                                "text": str(body.get("text") or task_id),
                                "ok": True,
                                "source": "webui",
                                "task_id": task_id,
                                "params": body.get("params") or {},
                                "reply": str(body.get("reply") or ""),
                            },
                        )
                    tts_text = str(body.get("tts") or "").strip()
                    if tts_text:
                        _send_udp_tts(tts_text, port=agent.tts_udp_port)
                    self._send_json(200, {"ok": True, "task_id": task_id, "tts": tts_text})
                    return
                if path == "/api/estop":
                    self._send_json(200, agent.estop())
                    return

                self._send_json(404, {"ok": False, "error": "not found"})
            except Exception as exc:
                self._send_json(500, {"ok": False, "error": str(exc)})

        def do_DELETE(self):
            agent: AtlasWebUIAgent = self.server.agent
            path = self.path.split("?", 1)[0]
            try:
                if path.startswith("/api/demos/"):
                    ep_name = path[len("/api/demos/") :]
                    demos_dir = agent.work_dir / "demonstrations"
                    target = _safe_child(demos_dir, ep_name)
                    demo_st = agent.demo_manager.status()
                    if demo_st.get("recording") and demo_st.get("episode_id") == ep_name:
                        self._send_json(409, {"ok": False, "error": "cannot delete active recording"})
                        return
                    if not target.is_dir():
                        self._send_json(404, {"ok": False, "error": "episode not found"})
                        return
                    shutil.rmtree(target, ignore_errors=True)
                    thumb = agent.thumb_dir / f"{ep_name}.jpg"
                    if thumb.is_file():
                        thumb.unlink()
                    self._send_json(200, {"ok": True, "deleted": ep_name, "saved_episodes": sum(1 for d in demos_dir.iterdir() if d.is_dir() and is_valid_episode_dir(d))})
                    return
                self._send_json(404, {"ok": False, "error": "not found"})
            except Exception as exc:
                self._send_json(500, {"ok": False, "error": str(exc)})

    return Handler


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Atlas WebUI Agent (control, MJPEG preview, dataset tools)")
    parser.add_argument("--bind", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--work-dir", default=str(DEFAULT_WORK_DIR))
    parser.add_argument("--preview-dir", default=str(DEFAULT_PREVIEW_DIR) if DEFAULT_PREVIEW_DIR else None)
    parser.add_argument("--tts-udp-port", type=int, default=5007)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    agent = AtlasWebUIAgent(
        bind_host=args.bind,
        port=args.port,
        work_dir=args.work_dir,
        preview_dir=args.preview_dir,
        dry_run=args.dry_run,
        tts_udp_port=args.tts_udp_port,
    )

    def _stop(*_):
        threading.Thread(target=agent.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    print(f"[WEBUI-AGENT] Listening on http://{args.bind}:{agent.port} (work_dir={agent.work_dir})", flush=True)
    agent.serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
