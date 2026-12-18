import argparse
import glob
import json
import os
import shlex
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import serial

from atlas_control_server import GamepadManager
from atlas_demo_recorder import DemoCommandManager, read_json, write_json
from atlas_vla_service import (
    DEFAULT_CHECKPOINT_DIR,
    discover_smolvla_checkpoints,
    resolve_smolvla_checkpoint,
)

USB_AUDIO_MAGIC = b"\xaa\x55"
USB_FRAME_MIC = 0x01
USB_FRAME_SPK = 0x02
USB_FRAME_SUBTITLE = 0x03
USB_FRAME_TELEOP_UP = 0x04
USB_FRAME_TELEOP_DOWN = 0x05
PCM_FRAME_BYTES = 640  # 20 ms @ 16 kHz, 16-bit mono
SUBTITLE_FRAME_BYTES = 560  # 160x28 1-bit bitmap (top 14px + bottom 14px)


def _call_local_webui_agent(
    path: str,
    method: str = "GET",
    body: dict | None = None,
    port: int = 8766,
    timeout: float = 10.0,
) -> dict:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    data = json.dumps(body, ensure_ascii=False).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(f"http://127.0.0.1:{int(port)}{path}", data=data, headers=headers, method=method)
    with opener.open(req, timeout=timeout) as resp:
        return json.load(resp)


def read_mem_available_mib(meminfo_path="/proc/meminfo"):
    try:
        for line in Path(meminfo_path).read_text(encoding="utf-8").splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) // 1024
    except (OSError, ValueError, IndexError):
        return None
    return None


def _parse_bool(val, default=False):
    if val is None:
        return default
    if isinstance(val, bool):
        return val
    return str(val).strip().lower() in ("1", "true", "yes", "on")


def _parse_int(val, default, low, high):
    try:
        n = int(val)
    except (TypeError, ValueError):
        return default
    return max(low, min(high, n))


class VlaTestManager:
    """Manages on-demand / warm trained SmolVLA test service on Atlas."""

    def __init__(
        self,
        work_dir,
        script_path=None,
        checkpoint_roots=None,
        python_exe=None,
        device="npu",
        ascend_env_script="/opt/Ascend/ascend-toolkit/set_env.sh",
    ):
        self.work_dir = Path(work_dir)
        self.script_path = Path(script_path) if script_path is not None else (Path(__file__).resolve().parent / "atlas_vla_service.py")
        self.checkpoint_roots = (
            [Path(p) for p in checkpoint_roots]
            if checkpoint_roots is not None
            else [self.work_dir / "models", DEFAULT_CHECKPOINT_DIR.parent]
        )
        self.python_exe = python_exe or sys.executable
        self.device = device
        self.ascend_env_script = Path(ascend_env_script)
        self.log_path = self.work_dir / "vla_service.log"
        self._lock = threading.Lock()
        self.process = None
        self.log_handle = None
        self._active_cfg = None
        self._active_checkpoint_name = None

    def available_checkpoints(self):
        return [p.name for p in discover_smolvla_checkpoints(self.checkpoint_roots)]

    def _external_pid_alive(self, raw_status):
        if not sys.platform.startswith("linux") or not isinstance(raw_status, dict):
            return None
        if raw_status.get("state") in (None, "offline", "failed"):
            return None
        pid = raw_status.get("pid")
        if not isinstance(pid, int) or pid <= 1 or pid == os.getpid():
            return None
        try:
            os.kill(pid, 0)
        except OSError:
            return None
        try:
            cmdline = Path(f"/proc/{pid}/cmdline").read_text(encoding="utf-8", errors="ignore")
            if "atlas_vla_service" in cmdline:
                return pid
        except OSError:
            pass
        return None

    def _reap_locked(self):
        if self.process is not None and self.process.poll() is not None:
            code = self.process.returncode
            self.process = None
            self._active_cfg = None
            if self.log_handle is not None:
                try:
                    self.log_handle.close()
                except OSError:
                    pass
                self.log_handle = None
            return code
        return None

    def _log_tail(self, max_chars=800):
        if not self.log_path.is_file():
            return ""
        try:
            return self.log_path.read_text(encoding="utf-8", errors="replace")[-max_chars:].strip()
        except OSError:
            return ""

    def _stop_process_locked(self):
        self._reap_locked()
        if self.process is not None:
            proc = self.process
            try:
                if sys.platform.startswith("linux") and hasattr(os, "killpg"):
                    os.killpg(proc.pid, signal.SIGTERM)
                else:
                    proc.terminate()
            except OSError:
                proc.terminate()
            try:
                proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                try:
                    if sys.platform.startswith("linux") and hasattr(os, "killpg"):
                        os.killpg(proc.pid, signal.SIGKILL)
                    else:
                        proc.kill()
                except OSError:
                    proc.kill()
                proc.wait(timeout=2)
            self.process = None
        self._active_cfg = None
        self._active_checkpoint_name = None
        if self.log_handle is not None:
            try:
                self.log_handle.close()
            except OSError:
                pass
            self.log_handle = None

    def _stop_conflicting_modes(self, gamepad_manager=None, agent_caller=None):
        if gamepad_manager is not None:
            try:
                if gamepad_manager.status().get("running"):
                    gamepad_manager.stop()
            except Exception:
                pass
        if agent_caller is not None:
            try:
                agent_caller("/api/mode/stop", method="POST", body={}, timeout=4.0)
            except Exception:
                pass
        visual_st = read_json(self.work_dir / "visual_follow_status.json", {})
        if visual_st.get("active"):
            write_json(
                self.work_dir / "last_voice_command.json",
                {
                    "timestamp": time.time(),
                    "text": "停止跟随",
                    "ok": True,
                    "source": "vla_test",
                    "task_id": "follow_stop",
                    "params": {},
                    "reply": "停止跟随以启动模型测试。",
                },
            )
            time.sleep(0.25)

    def _build_launch_cmd(self, ckpt_path, task, no_hardware, dry_run, max_steps, replan_steps):
        py_cmd = [
            self.python_exe,
            "-u",
            str(self.script_path),
            "--work-dir",
            str(self.work_dir),
            "--device",
            self.device,
            "--num-steps",
            "3",
            "--resize",
            "256",
            "--max-steps",
            str(max_steps),
            "--replan-steps",
            str(replan_steps),
            "--default-task",
            task,
            "--execute-pending",
        ]
        if ckpt_path is not None:
            py_cmd.extend(["--checkpoint", str(ckpt_path)])
        if no_hardware:
            py_cmd.append("--no-hardware")
        if dry_run:
            py_cmd.append("--dry-run")
        if sys.platform.startswith("linux") and self.device == "npu" and self.ascend_env_script.is_file():
            joined = " ".join(shlex.quote(arg) for arg in py_cmd)
            exports = (
                "export HOME=/root "
                "USE_TF=0 "
                "USE_FLAX=0 "
                "USE_TORCH=1 "
                "PYTORCH_NPU_ALLOC_CONF=expandable_segments:False "
                "TE_PARALLEL_COMPILER=1 "
                "MAX_COMPILE_CORE_NUMBER=1 "
                "OMP_NUM_THREADS=4 "
                "HF_HUB_OFFLINE=1 "
                "TOKENIZERS_PARALLELISM=false"
            )
            return ["bash", "-lc", f"{exports} && source {shlex.quote(str(self.ascend_env_script))} && exec {joined}"]
        return py_cmd

    def start_test(
        self,
        task="pick up the gluestick",
        checkpoint=None,
        no_hardware=False,
        dry_run=False,
        max_steps=80,
        replan_steps=8,
        gamepad_manager=None,
        agent_caller=None,
    ):
        task = str(task or "pick up the gluestick").strip() or "pick up the gluestick"
        no_hardware = _parse_bool(no_hardware, False)
        dry_run = _parse_bool(dry_run, False)
        max_steps = _parse_int(max_steps, 80, 5, 600)
        replan_steps = _parse_int(replan_steps, 8, 0, 50)
        requested_ckpt = str(checkpoint or os.environ.get("VLA_CHECKPOINT") or "").strip() or None

        ckpt_path = resolve_smolvla_checkpoint(requested_ckpt, self.checkpoint_roots)
        if not dry_run and ckpt_path is None:
            avail = self.available_checkpoints()
            msg = (
                f"未找到指定模型 {requested_ckpt}"
                if requested_ckpt
                else "未找到已训练的 SmolVLA 模型权重（请上传到板端 /root/smolvla-test-20261020/models/ 或 /root/so101-lekiwi/models/）"
            )
            return {"ok": False, "error": msg, "available_checkpoints": avail}
        if not self.script_path.is_file():
            return {"ok": False, "error": f"缺少推理脚本: {self.script_path}"}

        self._stop_conflicting_modes(gamepad_manager=gamepad_manager, agent_caller=agent_caller)

        ckpt_name = ckpt_path.name if ckpt_path is not None else "mock"
        # Only reload the NPU model if checkpoint or mock dry_run changes;
        # no_hardware / max_steps / replan_steps are applied dynamically per run.
        target_cfg = (str(ckpt_path) if ckpt_path is not None else "", dry_run)
        cmd_payload = {
            "active": True,
            "task": task,
            "no_hardware": no_hardware,
            "max_steps": max_steps,
            "replan_steps": replan_steps,
            "timestamp": time.time(),
        }

        with self._lock:
            self._reap_locked()
            running = self.process is not None and self.process.poll() is None
            raw_status = read_json(self.work_dir / "vla_status.json", {})
            ext_pid = None if running else self._external_pid_alive(raw_status)
            if ext_pid is not None and (
                (not requested_ckpt or raw_status.get("checkpoint") == ckpt_name)
                and bool(raw_status.get("dry_run", False)) == dry_run
            ):
                cmd_payload["timestamp"] = time.time()
                write_json(self.work_dir / "vla_command.json", cmd_payload)
                st = self._status_locked()
                st.update({"ok": True, "status": "starting", "task": task, "no_hardware": no_hardware, "cold_start": False})
                return st
            if running and self._active_cfg == target_cfg:
                cmd_payload["timestamp"] = time.time()
                write_json(self.work_dir / "vla_command.json", cmd_payload)
                st = self._status_locked()
                st.update({"ok": True, "status": "starting", "task": task, "no_hardware": no_hardware, "cold_start": False})
                return st

            if running:
                write_json(self.work_dir / "vla_command.json", {"active": False, "timestamp": time.time()})
                self._stop_process_locked()

            now = time.time()
            cmd_payload["timestamp"] = now
            self.work_dir.mkdir(parents=True, exist_ok=True)
            write_json(
                self.work_dir / "vla_status.json",
                {
                    "state": "loading",
                    "event": None,
                    "task": task,
                    "steps": 0,
                    "max_steps": max_steps,
                    "replan_steps": replan_steps,
                    "checkpoint": ckpt_name,
                    "dry_run": dry_run,
                    "no_hardware": no_hardware,
                    "latency_ms": 0.0,
                    "mem_available_mib": read_mem_available_mib(),
                    "error": None,
                    "timestamp": now,
                },
            )
            write_json(self.work_dir / "vla_command.json", cmd_payload)

            self.log_handle = self.log_path.open("ab", buffering=0)
            cmd = self._build_launch_cmd(ckpt_path, task, no_hardware, dry_run, max_steps, replan_steps)
            popen_kwargs = {
                "cwd": str(self.work_dir),
                "stdin": subprocess.DEVNULL,
                "stdout": self.log_handle,
                "stderr": subprocess.STDOUT,
            }
            if sys.platform.startswith("linux"):
                popen_kwargs["start_new_session"] = True
            self.process = subprocess.Popen(cmd, **popen_kwargs)
            self._active_cfg = target_cfg
            self._active_checkpoint_name = ckpt_name
            time.sleep(0.35)
            if self.process.poll() is not None:
                code = self.process.returncode
                self._stop_process_locked()
                tail = self._log_tail()
                err = f"SmolVLA 启动失败 (code={code}): {tail}" if tail else f"SmolVLA 启动失败 (code={code})"
                write_json(
                    self.work_dir / "vla_status.json",
                    {
                        "state": "failed",
                        "event": None,
                        "task": task,
                        "steps": 0,
                        "max_steps": max_steps,
                        "replan_steps": replan_steps,
                        "checkpoint": ckpt_name,
                        "dry_run": dry_run,
                        "no_hardware": no_hardware,
                        "latency_ms": 0.0,
                        "mem_available_mib": read_mem_available_mib(),
                        "error": err,
                        "timestamp": time.time(),
                    },
                )
                return {"ok": False, "error": err, "available_checkpoints": self.available_checkpoints()}

            st = self._status_locked()
            st.update({"ok": True, "status": "loading", "cold_start": True})
            return st

    def stop_test(self):
        now = time.time()
        write_json(self.work_dir / "vla_command.json", {"active": False, "timestamp": now})
        write_json(
            self.work_dir / "last_voice_command.json",
            {
                "timestamp": now,
                "text": "急停",
                "ok": True,
                "source": "web",
                "task_id": "stop_all",
                "params": {},
                "reply": "好的，全部停止。",
            },
        )
        with self._lock:
            st = self._status_locked()
            st.update({"ok": True, "status": "stopping"})
            return st

    def unload(self):
        now = time.time()
        write_json(self.work_dir / "vla_command.json", {"active": False, "timestamp": now})
        with self._lock:
            self._stop_process_locked()
            write_json(
                self.work_dir / "vla_status.json",
                {
                    "state": "offline",
                    "event": None,
                    "task": None,
                    "steps": 0,
                    "max_steps": 80,
                    "replan_steps": 8,
                    "checkpoint": None,
                    "dry_run": False,
                    "no_hardware": False,
                    "latency_ms": 0.0,
                    "mem_available_mib": read_mem_available_mib(),
                    "error": None,
                    "timestamp": time.time(),
                },
            )
            st = self._status_locked()
            st.update({"ok": True, "status": "unloaded"})
            return st

    def _status_locked(self):
        exit_code = self._reap_locked()
        running = self.process is not None and self.process.poll() is None
        raw = read_json(self.work_dir / "vla_status.json", {"state": "offline"})
        if not isinstance(raw, dict):
            raw = {"state": "offline"}
        st = dict(raw)
        if exit_code is not None and exit_code != 0 and st.get("state") in ("loading", "running", "idle", None):
            tail = self._log_tail(400)
            st["state"] = "failed"
            st["error"] = st.get("error") or (f"进程异常退出 (code={exit_code}): {tail}" if tail else f"进程异常退出 (code={exit_code})")
        st["ok"] = True
        ext_pid = None if running else self._external_pid_alive(raw)
        st["service_running"] = running or (ext_pid is not None)
        st["pid"] = self.process.pid if running else ext_pid
        st["checkpoint"] = st.get("checkpoint") or self._active_checkpoint_name
        st["available_checkpoints"] = self.available_checkpoints()
        st["mem_available_mib"] = read_mem_available_mib()
        return st

    def status(self):
        with self._lock:
            return self._status_locked()


def dispatch(manager, command, demo_manager=None, payload=None, work_dir=None, agent_caller=None, vla_manager=None):
    payload = payload or {}
    caller = agent_caller or _call_local_webui_agent
    base_dir = Path(work_dir) if work_dir is not None else (
        demo_manager.directory if demo_manager is not None else Path(__file__).resolve().parent
    )

    if command == "start":
        return manager.start()
    if command == "stop":
        return manager.stop()
    if command == "status":
        return {"ok": True, "status": "status", **manager.status()}
    if command == "leader_start":
        return caller("/api/mode/leader", method="POST", body={"udp_port": 5055, "rate": 30, "record_fps": 10}, timeout=12.0)
    if command == "leader_stop":
        return caller("/api/mode/stop", method="POST", body={}, timeout=8.0)
    if command == "estop":
        try:
            return caller("/api/estop", method="POST", body={}, timeout=6.0)
        except Exception:
            now = time.time()
            write_json(base_dir / "vla_command.json", {"active": False, "timestamp": now})
            write_json(
                base_dir / "last_voice_command.json",
                {
                    "timestamp": now,
                    "text": "急停",
                    "ok": True,
                    "source": "esp32_estop",
                    "task_id": "stop_all",
                    "params": {},
                    "reply": "已急停。",
                },
            )
            return {"ok": True, "status": "estop_triggered", "timestamp": now}
    if command == "webui_status":
        try:
            st = caller("/api/status", method="GET", timeout=3.0)
            demo = st.get("demo") or {}
            vf = st.get("visual_follow") or {}
            vla = st.get("vla") or {}
            return {
                "ok": True,
                "mem_available_mib": st.get("mem_available_mib"),
                "active_mode": st.get("active_mode", "idle"),
                "running": bool(st.get("running", False)),
                "demo": {
                    "recording": bool(demo.get("recording", False)),
                    "status": demo.get("status", "idle"),
                    "frames": int(demo.get("frames", 0)),
                    "saved_episodes": int(demo.get("saved_episodes", 0)),
                },
                "visual_follow": {"mode": vf.get("mode", "idle"), "active": bool(vf.get("active", False))},
                "vla": {"state": vla.get("state", "offline")},
                "preview_active": False,
                "transport": "esp32_wifi",
            }
        except Exception:
            demo_st = demo_manager.status() if demo_manager else read_json(base_dir / "demo_status.json", {})
            visual_st = read_json(base_dir / "visual_follow_status.json", {})
            vla_st = read_json(base_dir / "vla_status.json", {})
            return {
                "ok": True,
                "mem_available_mib": read_mem_available_mib(),
                "active_mode": "idle",
                "running": False,
                "demo": {
                    "recording": bool(demo_st.get("recording", False)),
                    "status": demo_st.get("status", "idle"),
                    "frames": int(demo_st.get("frames", 0)),
                    "saved_episodes": int(demo_st.get("saved_episodes", 0)),
                },
                "visual_follow": {"mode": visual_st.get("mode", "idle"), "active": bool(visual_st.get("active", False))},
                "vla": {"state": vla_st.get("state", "offline")},
                "preview_active": False,
                "transport": "esp32_wifi",
            }
    if command == "demos_list":
        res = caller("/api/demos", method="GET", timeout=12.0)
        compact_eps = [
            {
                "name": ep.get("name"),
                "status": ep.get("status"),
                "frames": ep.get("frames", 0),
                "tasks": ep.get("tasks") or [],
                "max_arm_delta": ep.get("max_arm_delta", 0),
                "max_vel_delta": ep.get("max_vel_delta", 0),
                "issues": ep.get("issues") or [],
            }
            for ep in (res.get("episodes") or [])[-35:]
        ]
        return {
            "ok": bool(res.get("ok", True)),
            "summary": res.get("summary") or {},
            "episodes": compact_eps,
            "transport": "esp32_wifi",
        }
    if command == "demos_prune":
        return caller("/api/demos/prune", method="POST", body={}, timeout=12.0)
    if command == "demos_delete":
        name = str(payload.get("task") or payload.get("name") or "").strip()
        if not name or "/" in name or "\\" in name or name in (".", ".."):
            return {"ok": False, "error": "invalid episode name"}
        return caller(f"/api/demos/{name}", method="DELETE", timeout=10.0)
    if command == "demos_merge":
        return caller(
            "/api/demos/merge",
            method="POST",
            body={"output_name": "merged_lekiwi_v21", "min_frames": 10},
            timeout=55.0,
        )
    if command == "demo_start":
        if not demo_manager:
            return {"ok": False, "error": "demo unavailable"}
        return demo_manager.start(task=payload.get("task") or "pick up the orange")
    if command == "demo_stop":
        return demo_manager.stop() if demo_manager else {"ok": False, "error": "demo unavailable"}
    if command == "demo_cancel":
        return demo_manager.cancel() if demo_manager else {"ok": False, "error": "demo unavailable"}
    if command == "demo_discard":
        return demo_manager.discard_last() if demo_manager else {"ok": False, "error": "demo unavailable"}
    if command == "demo_status":
        return {"ok": True, **(demo_manager.status() if demo_manager else {"status": "unavailable"})}
    if command == "vla_test_start":
        if vla_manager is not None:
            return vla_manager.start_test(
                task=payload.get("task") or "pick up the gluestick",
                checkpoint=payload.get("checkpoint"),
                no_hardware=payload.get("no_hardware", False),
                dry_run=payload.get("dry_run", False),
                max_steps=payload.get("max_steps", 80),
                replan_steps=payload.get("replan_steps", 8),
                gamepad_manager=manager,
                agent_caller=caller,
            )
        task = str(payload.get("task") or "pick up the gluestick").strip() or "pick up the gluestick"
        write_json(base_dir / "vla_command.json", {"active": True, "task": task, "timestamp": time.time()})
        vla_status = read_json(base_dir / "vla_status.json", {})
        return {"ok": True, "status": "starting", "task": task, **vla_status}
    if command == "vla_test_stop":
        if vla_manager is not None:
            return vla_manager.stop_test()
        command = "vla_stop"
    if command == "vla_test_status":
        if vla_manager is not None:
            return vla_manager.status()
        vla_status = read_json(base_dir / "vla_status.json", {"state": "offline"})
        return {
            "ok": True,
            "service_running": False,
            "available_checkpoints": [p.name for p in discover_smolvla_checkpoints([base_dir / "models", DEFAULT_CHECKPOINT_DIR.parent])],
            **vla_status,
        }
    if command == "vla_unload":
        if vla_manager is not None:
            return vla_manager.unload()
        write_json(base_dir / "vla_command.json", {"active": False, "timestamp": time.time()})
        return {"ok": True, "status": "unloaded", "state": "offline"}
    if command == "vla_sleep":
        write_json(base_dir / "vla_command.json", {"active": False, "action": "sleep", "timestamp": time.time()})
        return {"ok": True, "status": "sleeping"}
    if command == "vla_start":
        if vla_manager is not None:
            return vla_manager.start_test(
                task=payload.get("task") or "pick up the gluestick",
                checkpoint=payload.get("checkpoint"),
                no_hardware=payload.get("no_hardware", False),
                dry_run=payload.get("dry_run", False),
                max_steps=payload.get("max_steps", 80),
                replan_steps=payload.get("replan_steps", 8),
                gamepad_manager=manager,
                agent_caller=caller,
            )
        task = str(payload.get("task") or "pick up the orange").strip() or "pick up the orange"
        write_json(base_dir / "vla_command.json", {"active": True, "task": task, "timestamp": time.time()})
        vla_status = read_json(base_dir / "vla_status.json", {})
        return {"ok": True, "status": "starting", "task": task, **vla_status}
    if command == "vla_stop":
        if vla_manager is not None:
            return vla_manager.stop_test()
        now = time.time()
        write_json(base_dir / "vla_command.json", {"active": False, "timestamp": now})
        write_json(
            base_dir / "last_voice_command.json",
            {
                "timestamp": now,
                "text": "急停",
                "ok": True,
                "source": "web",
                "task_id": "stop_all",
                "params": {},
                "reply": "好的，全部停止。",
            },
        )
        return {"ok": True, "status": "stopping"}
    if command == "vla_status":
        if vla_manager is not None:
            return vla_manager.status()
        vla_status = read_json(base_dir / "vla_status.json", {"state": "offline"})
        return {"ok": True, **vla_status}
    if command == "system_status":
        demo_st = demo_manager.status() if demo_manager else read_json(base_dir / "demo_status.json", {})
        visual_st = read_json(base_dir / "visual_follow_status.json", {})
        vla_st = vla_manager.status() if vla_manager is not None else read_json(base_dir / "vla_status.json", {})
        return {
            "ok": True,
            "mem_available_mib": read_mem_available_mib(),
            "saved_episodes": demo_st.get("saved_episodes", 0),
            "demo_recording": bool(demo_st.get("recording", False)),
            "visual_mode": visual_st.get("mode", "idle"),
            "vla_state": vla_st.get("state", "offline"),
            "vla_checkpoint": vla_st.get("checkpoint"),
            "gamepad_running": bool(manager.status().get("running", False)),
        }
    return {"ok": False, "error": "unknown command"}


def _speaker_udp_loop(link, write_lock, stop_event, speaker_port):
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", speaker_port))
    sock.settimeout(0.2)
    header_prefix = struct.pack("<2sBBH", USB_AUDIO_MAGIC, USB_FRAME_SPK, 0, PCM_FRAME_BYTES)
    try:
        while not stop_event.is_set():
            try:
                data, _ = sock.recvfrom(2048)
            except socket.timeout:
                continue
            except OSError:
                break
            if len(data) != PCM_FRAME_BYTES:
                continue
            try:
                with write_lock:
                    link.write(header_prefix + data)
            except serial.SerialException:
                break
    finally:
        sock.close()


def _handle_json_line(line, link, write_lock, manager, demo_manager, vla_manager=None):
    try:
        request = json.loads(line)
    except json.JSONDecodeError:
        return
    if not isinstance(request, dict):
        return
    req_id = request.get("id")
    try:
        response = dispatch(manager, request.get("cmd"), demo_manager, request, vla_manager=vla_manager)
    except Exception as exc:
        response = {"ok": False, "error": str(exc)}
    if req_id is not None and isinstance(response, dict):
        response = {**response, "id": req_id}
    raw = json.dumps(response, ensure_ascii=False).encode() + b"\n"
    with write_lock:
        link.write(raw)
        link.flush()


def _tts_text_udp_loop(link, write_lock, stop_event, tts_port):
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", tts_port))
    sock.settimeout(0.2)
    try:
        while not stop_event.is_set():
            try:
                data, _ = sock.recvfrom(4096)
            except socket.timeout:
                continue
            except OSError:
                break
            text = data.decode("utf-8", "replace").strip()
            if not text:
                continue
            if text.startswith("{"):
                raw = text.encode("utf-8") + b"\n"
            else:
                raw = json.dumps({"cmd": "tts", "text": text}, ensure_ascii=False).encode("utf-8") + b"\n"
            try:
                with write_lock:
                    link.write(raw)
                    link.flush()
            except serial.SerialException:
                break
    finally:
        sock.close()


def _subtitle_udp_loop(link, write_lock, stop_event, subtitle_port):
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", subtitle_port))
    sock.settimeout(0.2)
    header_prefix = struct.pack("<2sBBH", USB_AUDIO_MAGIC, USB_FRAME_SUBTITLE, 0, SUBTITLE_FRAME_BYTES)
    try:
        while not stop_event.is_set():
            try:
                data, _ = sock.recvfrom(2048)
            except socket.timeout:
                continue
            except OSError:
                break
            if len(data) != SUBTITLE_FRAME_BYTES:
                continue
            try:
                with write_lock:
                    link.write(header_prefix + data)
                    link.flush()
            except serial.SerialException:
                break
    finally:
        sock.close()


def _teleop_ack_udp_loop(teleop_sock, link, write_lock, stop_event):
    while not stop_event.is_set():
        try:
            data, _ = teleop_sock.recvfrom(1024)
        except socket.timeout:
            continue
        except OSError:
            break
        if not data or len(data) > 1024:
            continue
        header = struct.pack("<2sBBH", USB_AUDIO_MAGIC, USB_FRAME_TELEOP_DOWN, 0, len(data))
        try:
            with write_lock:
                link.write(header + data)
                link.flush()
        except serial.SerialException:
            break


def serve(
    manager,
    port,
    demo_manager=None,
    vla_manager=None,
    mic_udp_port=5004,
    speaker_udp_port=5006,
    tts_udp_port=5007,
    subtitle_udp_port=5008,
    teleop_udp_port=5055,
    enable_audio=True,
):
    mic_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    teleop_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    teleop_sock.bind(("127.0.0.1", 0))
    teleop_sock.settimeout(0.2)
    write_lock = threading.Lock()
    stop_event = threading.Event()
    try:
        with serial.Serial(port, 115200, timeout=0.05) as link:
            print(
                f"Listening on {port} (mic->{mic_udp_port}, spk<-{speaker_udp_port}, "
                f"tts<-{tts_udp_port}, sub<-{subtitle_udp_port}, teleop->{teleop_udp_port})",
                flush=True,
            )
            spk_thread = threading.Thread(
                target=_speaker_udp_loop,
                args=(link, write_lock, stop_event, speaker_udp_port),
                daemon=True,
            )
            spk_thread.start()
            tts_thread = threading.Thread(
                target=_tts_text_udp_loop,
                args=(link, write_lock, stop_event, tts_udp_port),
                daemon=True,
            )
            tts_thread.start()
            sub_thread = threading.Thread(
                target=_subtitle_udp_loop,
                args=(link, write_lock, stop_event, subtitle_udp_port),
                daemon=True,
            )
            sub_thread.start()
            teleop_ack_thread = threading.Thread(
                target=_teleop_ack_udp_loop,
                args=(teleop_sock, link, write_lock, stop_event),
                daemon=True,
            )
            teleop_ack_thread.start()
            last_audio_req = 0.0
            last_mic_rx = 0.0
            mic_frames = 0
            if enable_audio:
                with write_lock:
                    link.write(b'{"cmd":"audio_on"}\n')
                    link.flush()
                last_audio_req = time.monotonic()

            buf = bytearray()
            with ThreadPoolExecutor(max_workers=3, thread_name_prefix="serial-json") as json_pool:
                while True:
                    now_m = time.monotonic()
                    if enable_audio and (last_mic_rx == 0.0 or now_m - last_mic_rx >= 3.0) and now_m - last_audio_req >= 1.5:
                        with write_lock:
                            link.write(b'{"cmd":"audio_on"}\n')
                            link.flush()
                        last_audio_req = now_m
                    chunk = link.read(max(1, min(4096, link.in_waiting or 1)))
                    if not chunk:
                        continue
                    buf.extend(chunk)
                    while buf:
                        b0 = buf[0]
                        if b0 == 0xAA:
                            if len(buf) < 6:
                                break
                            if buf[1] != 0x55:
                                del buf[0]
                                continue
                            frame_type = buf[2]
                            payload_len = buf[4] | (buf[5] << 8)
                            if payload_len > 2048:
                                del buf[:2]
                                continue
                            if len(buf) < 6 + payload_len:
                                break
                            payload = bytes(buf[6 : 6 + payload_len])
                            del buf[: 6 + payload_len]
                            if frame_type == USB_FRAME_MIC and payload_len == PCM_FRAME_BYTES:
                                if mic_frames == 0:
                                    print("[AUDIO] Mic stream active", flush=True)
                                mic_frames += 1
                                last_mic_rx = time.monotonic()
                                try:
                                    mic_sock.sendto(payload, ("127.0.0.1", mic_udp_port))
                                except OSError:
                                    pass
                            elif frame_type == USB_FRAME_TELEOP_UP and 0 < payload_len <= 1024:
                                try:
                                    teleop_sock.sendto(payload, ("127.0.0.1", teleop_udp_port))
                                except OSError:
                                    pass
                        elif b0 == ord("{"):
                            nl = buf.find(b"\n")
                            if nl < 0:
                                if len(buf) > 1024:
                                    del buf[:]
                                break
                            line = bytes(buf[:nl]).decode("utf-8", "replace").strip()
                            del buf[: nl + 1]
                            if line:
                                json_pool.submit(_handle_json_line, line, link, write_lock, manager, demo_manager, vla_manager)
                        else:
                            next_aa = buf.find(b"\xaa")
                            next_lb = buf.find(b"{")
                            candidates = [i for i in (next_aa, next_lb) if i > 0]
                            if candidates:
                                del buf[: min(candidates)]
                            else:
                                del buf[:]
    finally:
        stop_event.set()
        mic_sock.close()
        teleop_sock.close()


def resolve_port(pattern):
    matches = sorted(glob.glob(pattern))
    return matches[0] if matches else pattern


def _safe_cleanup(manager, demo_manager, vla_manager=None):
    if vla_manager is not None:
        try:
            vla_manager.unload()
        except Exception as exc:
            print(f"Cleanup VLA stop error: {exc}", flush=True)
    try:
        demo_manager.stop()
    except Exception as exc:
        print(f"Cleanup demo stop error: {exc}", flush=True)
    try:
        manager.stop()
    except Exception as exc:
        print(f"Cleanup gamepad stop error: {exc}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Atlas USB serial control and audio multiplexer")
    parser.add_argument("--port", default="/dev/serial/by-id/usb-Espressif_USB_JTAG_serial_debug_unit_*-if00")
    parser.add_argument("--mic-udp-port", type=int, default=5004)
    parser.add_argument("--speaker-udp-port", type=int, default=5006)
    parser.add_argument("--tts-udp-port", type=int, default=5007)
    parser.add_argument("--teleop-udp-port", type=int, default=5055)
    parser.add_argument("--no-audio", action="store_true")
    args = parser.parse_args()
    base_dir = Path(__file__).resolve().parent
    manager = GamepadManager()
    demo_manager = DemoCommandManager(manager, base_dir)
    vla_manager = VlaTestManager(base_dir)
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(SystemExit(0)))
    last_serial_err = None
    last_err_log = 0.0
    try:
        while True:
            try:
                serve(
                    manager,
                    resolve_port(args.port),
                    demo_manager,
                    vla_manager=vla_manager,
                    mic_udp_port=args.mic_udp_port,
                    speaker_udp_port=args.speaker_udp_port,
                    tts_udp_port=args.tts_udp_port,
                    teleop_udp_port=args.teleop_udp_port,
                    enable_audio=not args.no_audio,
                )
                last_serial_err = None
            except serial.SerialException as exc:
                # 串口瞬断重连时不强杀正在运行的手柄遥控，避免电机启动/USB抖动导致遥控中断
                err_str = str(exc)
                now_m = time.monotonic()
                if err_str != last_serial_err or (now_m - last_err_log) >= 30.0:
                    print(f"Serial unavailable: {err_str}; retrying (keeping gamepad alive)", flush=True)
                    last_serial_err = err_str
                    last_err_log = now_m
                time.sleep(1.0)
    finally:
        _safe_cleanup(manager, demo_manager, vla_manager)


if __name__ == "__main__":
    main()
