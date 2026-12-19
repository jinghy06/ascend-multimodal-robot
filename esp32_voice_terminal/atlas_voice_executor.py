"""Atlas 语音硬件执行守护进程：开机机械臂自动定位、语音卸力/上力、复位/收臂/松爪、抓取调度与电压查询。

核心职责：
1. 开机后等待 LeKiwi CH343 舵机串口就绪（无串口时优雅降级并支持热插拔），将机械臂平滑移动至 home 准备姿态并保持上力。
2. 监听 /root/so101-lekiwi/last_voice_command.json：
   - arm_reset  ("手臂归位"/"机械臂复位") -> 平滑回到 home 姿态（保持力矩）
   - arm_fold   ("收起手臂"/"折叠手臂")   -> 平滑收起至 fold 安全折叠姿态（保持力矩）
   - arm_relax  ("机械臂卸力"/"小车卸力") -> 抢占冲突任务，不触发抖动地直接关闭舵机力矩
   - arm_enable ("机械臂上力"/"锁定机械臂") -> 读取当前位置写入 Goal_Position 后重新上力锁定
   - place      ("放下"/"松手"/"张开夹爪") -> 保持手臂当前位置，平滑张开夹爪
   - grasp / grasp_retry -> 停止视觉跟随与遥控冲突，优先复用常驻 VLA；未运行 VLA 时优先调度 YOLO 抓取（如固体胶），或按需拉起 SmolVLA
   - stop_all   ("停止"/"小车停下")       -> 立即终止 YOLO 抓取、置位 VLA 停止并通知 WebUI 停止主从/手柄遥控
   - query_battery ("电量多少")           -> 读取舵机总线 Present_Voltage 并写入 arm_status.json 供语音播报
3. 状态通过 arm_status.json 原子写回，由 atlas_voice_bridge.py 的 StateEventWatcher 统一播报。
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import shlex
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable, Sequence

from atlas_demo_recorder import read_json, write_json
from atlas_vla_service import (
    DEFAULT_CHECKPOINT_DIR,
    HardwareSession,
    resolve_smolvla_checkpoint,
    voice_params_to_vla_task,
)

DEFAULT_WORK_DIR = Path("/root/so101-lekiwi")
DEFAULT_YOLO_MODEL = Path("/root/models/gluestick_yolov8n_640.om")
DEFAULT_YOLO_LABELS = "gluestick_labels.txt"
DEFAULT_YOLO_POSES = "grasp_poses.gluestick.json"
DEFAULT_ASCEND_ENV = Path("/opt/Ascend/ascend-toolkit/set_env.sh")

ARM_JOINTS = (
    "arm_shoulder_pan.pos",
    "arm_shoulder_lift.pos",
    "arm_elbow_flex.pos",
    "arm_wrist_flex.pos",
    "arm_wrist_roll.pos",
    "arm_gripper.pos",
)

DEFAULT_HOME_POSE: dict[str, float] = {
    "arm_shoulder_pan.pos": -15.43,
    "arm_shoulder_lift.pos": -13.36,
    "arm_elbow_flex.pos": 14.37,
    "arm_wrist_flex.pos": 81.10,
    "arm_wrist_roll.pos": 2.51,
    "arm_gripper.pos": 28.0,
}

DEFAULT_FOLD_POSE: dict[str, float] = {
    "arm_shoulder_pan.pos": -15.0,
    "arm_shoulder_lift.pos": -68.0,
    "arm_elbow_flex.pos": 68.0,
    "arm_wrist_flex.pos": 65.0,
    "arm_wrist_roll.pos": 0.0,
    "arm_gripper.pos": 5.0,
}


def load_arm_poses(work_dir: str | Path) -> tuple[dict[str, float], dict[str, float]]:
    """Load home/fold poses from grasp_poses.gluestick.json when available."""
    work_dir = Path(work_dir)
    home = dict(DEFAULT_HOME_POSE)
    fold = dict(DEFAULT_FOLD_POSE)
    raw = read_json(work_dir / DEFAULT_YOLO_POSES, {})
    if isinstance(raw, dict):
        if isinstance(raw.get("home"), dict):
            for j in ARM_JOINTS:
                if j in raw["home"]:
                    try:
                        val = float(raw["home"][j])
                        if math.isfinite(val):
                            home[j] = val
                    except (TypeError, ValueError):
                        pass
        if isinstance(raw.get("fold"), dict):
            for j in ARM_JOINTS:
                if j in raw["fold"]:
                    try:
                        val = float(raw["fold"][j])
                        if math.isfinite(val):
                            fold[j] = val
                    except (TypeError, ValueError):
                        pass
    return home, fold


def format_battery_speech(voltage_v: float | None) -> str:
    if voltage_v is None or not math.isfinite(voltage_v):
        return "当前未检测到舵机电源电压。"
    if voltage_v < 5.4:
        return f"当前供电电压{voltage_v:.1f}伏，电量偏低，请及时充电。"
    return f"当前供电电压{voltage_v:.1f}伏，电量正常。"


def _connect_bus_with_retry(
    bus,
    *,
    handshake: bool = True,
    attempts: int = 3,
    delay_sec: float = 0.08,
) -> None:
    """Connect Feetech bus with optional handshake retries for flaky single-ping reads."""
    total_attempts = max(1, int(attempts)) if handshake else 1
    last_exc: Exception | None = None
    for attempt in range(total_attempts):
        try:
            try:
                bus.connect(handshake=handshake)
            except TypeError:
                bus.connect()
            return
        except Exception as exc:
            last_exc = exc
            try:
                if getattr(bus, "is_connected", False):
                    bus.disconnect(disable_torque=False)
            except Exception:
                pass
            if attempt + 1 < total_attempts:
                time.sleep(delay_sec)
    if last_exc is not None:
        raise last_exc


def _read_bus_voltage(bus) -> float | None:
    for motor in ("arm_shoulder_pan", "arm_shoulder_lift", "base_left_wheel"):
        if hasattr(bus, "motors") and motor not in bus.motors:
            continue
        try:
            raw = bus.read("Present_Voltage", motor, normalize=False)
            val = float(raw) / 10.0
            if 3.0 <= val <= 30.0:
                return round(val, 2)
        except Exception:
            continue
    return None


def _default_webui_stop(port: int = 8766, timeout: float = 2.0) -> None:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req = urllib.request.Request(
        f"http://127.0.0.1:{int(port)}/api/mode/stop",
        data=b"{}",
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with opener.open(req, timeout=timeout):
            pass
    except Exception:
        pass


def _is_external_vla_alive(work_dir: Path) -> bool:
    st = read_json(work_dir / "vla_status.json", {})
    if not isinstance(st, dict):
        return False
    if st.get("state") in (None, "offline", "failed"):
        return False
    pid = st.get("pid")
    if not isinstance(pid, int) or pid <= 1 or pid == os.getpid():
        return False
    if not sys.platform.startswith("linux"):
        return False
    try:
        os.kill(pid, 0)
        cmdline = Path(f"/proc/{pid}/cmdline").read_text(encoding="utf-8", errors="ignore")
        return "atlas_vla_service" in cmdline
    except OSError:
        return False


def _is_teleop_proc_running() -> bool:
    proc_root = Path("/proc")
    if not proc_root.is_dir():
        return False
    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            cmdline = (entry / "cmdline").read_text(errors="ignore")
        except OSError:
            continue
        if "so101_lekiwi_gamepad.py" in cmdline or "atlas_leader_host.py" in cmdline:
            return True
    return False


class ArmHardwareDriver:
    """Smooth LeKiwi arm control, twitch-free torque relax/enable, and voltage read."""

    def __init__(
        self,
        work_dir: str | Path = DEFAULT_WORK_DIR,
        port: str | None = None,
        robot_id: str = "my_awesome_kiwi",
        dry_run: bool = False,
    ):
        self.work_dir = Path(work_dir)
        self.port = port
        self.robot_id = robot_id
        self.dry_run = bool(dry_run)
        self._lock_path = self.work_dir / ".lekiwi_bus.lock"
        self._mock_pose = dict(DEFAULT_HOME_POSE)
        self._mock_torque = True
        self._mock_voltage = 12.1

    def _resolve_port(self) -> str | None:
        if self.dry_run:
            return "DRY_RUN"
        if self.port:
            return self.port if (not sys.platform.startswith("linux") or Path(self.port).exists()) else None
        from so101_lekiwi_control import find_ch343_port

        return find_ch343_port()

    def is_port_available(self) -> bool:
        return self._resolve_port() is not None

    @contextlib.contextmanager
    def _bus_lock(self, timeout_sec: float = 3.0):
        self.work_dir.mkdir(parents=True, exist_ok=True)
        if not sys.platform.startswith("linux"):
            yield
            return
        import fcntl

        fh = self._lock_path.open("a+", encoding="utf-8")
        deadline = time.monotonic() + timeout_sec
        acquired = False
        try:
            while True:
                try:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    acquired = True
                    break
                except BlockingIOError:
                    if time.monotonic() >= deadline:
                        raise TimeoutError("机械臂总线正忙，请稍后再试")
                    time.sleep(0.05)
            yield
        finally:
            if acquired:
                try:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
                except OSError:
                    pass
            fh.close()

    def _make_robot(self, *, disable_torque_on_disconnect: bool):
        from lerobot.robots.lekiwi import LeKiwi
        from so101_lekiwi_control import configure_bus_retries, ensure_calibration, make_robot_config

        port = self._resolve_port()
        if not port:
            raise RuntimeError("未检测到机械臂串口，请检查连线")
        robot = LeKiwi(
            make_robot_config(
                port,
                self.robot_id,
                disable_torque_on_disconnect=disable_torque_on_disconnect,
            )
        )
        configure_bus_retries(robot)
        ensure_calibration(robot, calibrate=False)
        return robot

    def _connect_preserving_torque(self, robot) -> None:
        """Connect without dropping existing arm torque (prevents mid-air dip on place/fold/reset)."""
        _connect_bus_with_retry(robot.bus, handshake=True, attempts=3)
        already_enabled = False
        try:
            already_enabled = bool(int(robot.bus.read("Torque_Enable", "arm_shoulder_lift", normalize=False)))
        except Exception:
            already_enabled = False
        if already_enabled:
            try:
                present = robot.bus.sync_read("Present_Position", robot.arm_motors)
                robot.bus.sync_write("Goal_Position", present)
                robot.bus.sync_write("Goal_Velocity", dict.fromkeys(robot.base_motors, 0), num_retry=3)
                for cam in robot.cameras.values():
                    cam.connect()
                return
            except Exception:
                pass
        robot.configure()

    def move_to_pose(
        self,
        target_pose: dict[str, float],
        *,
        max_step: float = 3.0,
        rate: float = 20.0,
        should_abort: Callable[[], bool] | None = None,
    ) -> tuple[bool, float | None]:
        if self.dry_run:
            self._mock_torque = True
            self._mock_pose.update({j: float(target_pose.get(j, self._mock_pose[j])) for j in ARM_JOINTS})
            return True, self._mock_voltage

        with self._bus_lock():
            robot = self._make_robot(disable_torque_on_disconnect=False)
            self._connect_preserving_torque(robot)
            try:
                obs = robot.get_observation()
                current = {j: float(obs.get(j, 0.0)) for j in ARM_JOINTS}
                goals = {j: float(target_pose.get(j, current[j])) for j in ARM_JOINTS}
                max_diff = max((abs(goals[j] - current[j]) for j in ARM_JOINTS), default=0.0)
                n_steps = max(1, int(math.ceil(max_diff / max(0.5, float(max_step)))))
                period = 1.0 / max(5.0, float(rate))
                for step in range(1, n_steps + 1):
                    if should_abort is not None and should_abort():
                        robot.stop_base()
                        return False, _read_bus_voltage(robot.bus)
                    alpha = step / n_steps
                    cmd = {j: current[j] + alpha * (goals[j] - current[j]) for j in ARM_JOINTS}
                    cmd["x.vel"] = 0.0
                    cmd["y.vel"] = 0.0
                    cmd["theta.vel"] = 0.0
                    robot.send_action(cmd)
                    time.sleep(period)
                return True, _read_bus_voltage(robot.bus)
            finally:
                try:
                    if robot.is_connected:
                        robot.stop_base()
                        robot.disconnect()
                except Exception:
                    pass

    def open_gripper(
        self,
        target_pos: float = 45.0,
        *,
        max_step: float = 4.0,
        rate: float = 20.0,
        should_abort: Callable[[], bool] | None = None,
    ) -> tuple[bool, float | None]:
        if self.dry_run:
            self._mock_torque = True
            self._mock_pose["arm_gripper.pos"] = float(target_pos)
            return True, self._mock_voltage

        with self._bus_lock():
            robot = self._make_robot(disable_torque_on_disconnect=False)
            _connect_bus_with_retry(robot.bus, handshake=False, attempts=1)
            try:
                start_g = float(robot.bus.read("Present_Position", "arm_gripper", num_retry=3))
                try:
                    robot.bus.write("Torque_Enable", "arm_gripper", 1, normalize=False, num_retry=3)
                except Exception:
                    pass
                goal_g = max(0.0, min(100.0, float(target_pos)))
                n_steps = max(1, int(math.ceil(abs(goal_g - start_g) / max(0.5, float(max_step)))))
                period = 1.0 / max(5.0, float(rate))
                for step in range(1, n_steps + 1):
                    if should_abort is not None and should_abort():
                        try:
                            robot.bus.sync_write("Goal_Velocity", dict.fromkeys(robot.base_motors, 0), num_retry=3)
                        except Exception:
                            pass
                        return False, _read_bus_voltage(robot.bus)
                    alpha = step / n_steps
                    val = start_g + alpha * (goal_g - start_g)
                    robot.bus.write("Goal_Position", "arm_gripper", val, num_retry=3)
                    time.sleep(period)
                return True, _read_bus_voltage(robot.bus)
            finally:
                try:
                    if robot.bus.is_connected:
                        try:
                            robot.bus.sync_write("Goal_Velocity", dict.fromkeys(robot.base_motors, 0), num_retry=3)
                        except Exception:
                            pass
                        robot.bus.disconnect(disable_torque=False)
                except Exception:
                    pass

    def relax_torque(self) -> float | None:
        """Disable torque directly via bus without handshake abort (zero twitch, tolerates flaky IDs)."""
        if self.dry_run:
            self._mock_torque = False
            return self._mock_voltage

        with self._bus_lock():
            robot = self._make_robot(disable_torque_on_disconnect=True)
            _connect_bus_with_retry(robot.bus, handshake=False, attempts=1)
            try:
                try:
                    robot.bus.sync_write("Goal_Velocity", dict.fromkeys(robot.base_motors, 0), num_retry=3)
                except Exception:
                    pass
                voltage = _read_bus_voltage(robot.bus)
                motors = list(getattr(robot.bus, "motors", ()) or ())
                if motors:
                    relaxed = 0
                    failed: list[str] = []
                    for motor in motors:
                        try:
                            robot.bus.disable_torque(motor, num_retry=3)
                            relaxed += 1
                        except TypeError:
                            robot.bus.disable_torque(motor)
                            relaxed += 1
                        except Exception:
                            failed.append(str(motor))
                    if relaxed == 0 and failed:
                        raise RuntimeError("舵机总线无响应，请检查舵机供电或串口")
                    if failed:
                        print(f"[EXECUTOR] relax_torque skipped unreachable motors: {failed}", flush=True)
                else:
                    robot.bus.disable_torque()
                return voltage
            finally:
                try:
                    if robot.bus.is_connected:
                        robot.bus.disconnect(disable_torque=False)
                except Exception:
                    pass

    def enable_torque_hold(self) -> float | None:
        """Hold current arm pose before enabling torque to avoid sudden jerks."""
        if self.dry_run:
            self._mock_torque = True
            return self._mock_voltage

        with self._bus_lock():
            robot = self._make_robot(disable_torque_on_disconnect=False)
            _connect_bus_with_retry(robot.bus, handshake=False, attempts=1)
            try:
                try:
                    robot.bus.sync_write("Goal_Velocity", dict.fromkeys(robot.base_motors, 0), num_retry=3)
                except Exception:
                    pass
                enabled = 0
                failed: list[str] = []
                for motor in list(getattr(robot, "arm_motors", ()) or ()):
                    try:
                        pos = robot.bus.read("Present_Position", motor, num_retry=3)
                        robot.bus.write("Goal_Position", motor, pos, num_retry=3)
                        robot.bus.enable_torque(motor, num_retry=3)
                        enabled += 1
                    except Exception:
                        failed.append(str(motor))
                for motor in list(getattr(robot, "base_motors", ()) or ()):
                    try:
                        robot.bus.enable_torque(motor, num_retry=3)
                    except Exception:
                        pass
                if enabled == 0 and failed:
                    raise RuntimeError("舵机总线无响应，请检查舵机供电或串口")
                if failed:
                    print(f"[EXECUTOR] enable_torque_hold skipped unreachable motors: {failed}", flush=True)
                return _read_bus_voltage(robot.bus)
            finally:
                try:
                    if robot.bus.is_connected:
                        robot.bus.disconnect(disable_torque=False)
                except Exception:
                    pass

    def read_voltage(self) -> float | None:
        if self.dry_run:
            return self._mock_voltage

        with self._bus_lock(timeout_sec=1.5):
            robot = self._make_robot(disable_torque_on_disconnect=False)
            _connect_bus_with_retry(robot.bus, handshake=False, attempts=1)
            try:
                return _read_bus_voltage(robot.bus)
            finally:
                try:
                    if robot.bus.is_connected:
                        robot.bus.disconnect(disable_torque=False)
                except Exception:
                    pass


class VoiceExecutorController:
    """Processes voice hardware commands without blocking urgent preemption."""

    def __init__(
        self,
        work_dir: str | Path = DEFAULT_WORK_DIR,
        driver: Any | None = None,
        *,
        grasp_backend: str = "auto",
        yolo_model: str | Path = DEFAULT_YOLO_MODEL,
        webui_stop_fn: Callable[[], None] | None = None,
        dry_run: bool = False,
        execute_pending: bool = False,
    ):
        self.work_dir = Path(work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.driver = driver if driver is not None else ArmHardwareDriver(self.work_dir, dry_run=dry_run)
        self.grasp_backend = grasp_backend
        self.yolo_model = Path(yolo_model)
        self.webui_stop_fn = webui_stop_fn or _default_webui_stop
        self.dry_run = bool(dry_run)
        self.home_pose, self.fold_pose = load_arm_poses(self.work_dir)
        self.voice_cmd_path = self.work_dir / "last_voice_command.json"
        self.arm_status_path = self.work_dir / "arm_status.json"
        self.yolo_status_path = self.work_dir / "yolo_grasp_status.json"
        self.vla_cmd_path = self.work_dir / "vla_command.json"
        self.follow_status_path = self.work_dir / "visual_follow_status.json"
        self._last_voice_ts = 0.0 if execute_pending else float(read_json(self.voice_cmd_path, {}).get("timestamp", 0.0))
        self.last_grasp_params: dict[str, Any] = {"object": "gluestick"}
        self.last_grasp_task: str = "pick up the gluestick"
        self._grasp_proc: subprocess.Popen | None = None
        self._grasp_log = None
        self._vla_manager = None
        self._last_voltage: float | None = None
        self._arm_state: str = "unknown"
        self._torque_enabled: bool = False
        self._boot_homed: bool = False

    def _write_arm_status(
        self,
        state: str,
        *,
        torque_enabled: bool,
        event: str | None = None,
        speech: str | None = None,
        voltage_v: float | None = None,
        error: str | None = None,
    ) -> dict[str, Any]:
        self._arm_state = state
        self._torque_enabled = torque_enabled
        if voltage_v is not None:
            self._last_voltage = voltage_v
        payload = {
            "state": state,
            "torque_enabled": torque_enabled,
            "boot_homed": self._boot_homed,
            "voltage_v": self._last_voltage,
            "event": event,
            "speech": speech,
            "error": error,
            "pid": os.getpid(),
            "timestamp": time.time(),
        }
        write_json(self.arm_status_path, payload)
        return payload

    def _has_newer_interrupt(self) -> bool:
        rec = read_json(self.voice_cmd_path, {})
        ts = float(rec.get("timestamp", 0.0))
        if ts <= self._last_voice_ts or not rec.get("ok"):
            return False
        tid = str(rec.get("task_id") or "")
        return tid in ("stop_all", "pause", "arm_relax")

    def _wait_visual_follow_idle(self, timeout_sec: float = 2.5) -> None:
        deadline = time.monotonic() + timeout_sec
        while time.monotonic() < deadline:
            st = read_json(self.follow_status_path, {})
            if not isinstance(st, dict) or not st.get("active"):
                return
            time.sleep(0.1)

    def _stop_grasp_proc(self, *, mark_user_stopped: bool = True) -> None:
        if self._grasp_proc is not None:
            proc = self._grasp_proc
            if proc.poll() is None:
                try:
                    if sys.platform.startswith("linux") and hasattr(os, "killpg"):
                        os.killpg(proc.pid, signal.SIGTERM)
                    else:
                        proc.terminate()
                except OSError:
                    proc.terminate()
                try:
                    proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    try:
                        if sys.platform.startswith("linux") and hasattr(os, "killpg"):
                            os.killpg(proc.pid, signal.SIGKILL)
                        else:
                            proc.kill()
                    except OSError:
                        proc.kill()
                    proc.wait(timeout=2.0)
            self._grasp_proc = None
        if self._grasp_log is not None:
            try:
                self._grasp_log.close()
            except OSError:
                pass
            self._grasp_log = None
        if mark_user_stopped:
            cur = read_json(self.yolo_status_path, {})
            if isinstance(cur, dict) and cur:
                cur["finished"] = True
                cur["user_stopped"] = True
                cur["timestamp"] = time.time()
                write_json(self.yolo_status_path, cur)

    def _stop_all_conflicts(self, *, stop_teleop: bool = True) -> None:
        self._stop_grasp_proc(mark_user_stopped=True)
        write_json(self.vla_cmd_path, {"active": False, "timestamp": time.time()})
        if self._vla_manager is not None:
            try:
                self._vla_manager.stop_test()
            except Exception:
                pass
        if stop_teleop:
            try:
                self.webui_stop_fn()
            except Exception:
                pass
        self._wait_visual_follow_idle(timeout_sec=2.5)

    def poll_background(self) -> None:
        """Reap exited YOLO grasp subprocess and ensure final timestamped status exists."""
        if self._grasp_proc is None:
            return
        code = self._grasp_proc.poll()
        if code is None:
            return
        self._grasp_proc = None
        if self._grasp_log is not None:
            try:
                self._grasp_log.close()
            except OSError:
                pass
            self._grasp_log = None
        st = read_json(self.yolo_status_path, {})
        if not isinstance(st, dict) or not st:
            st = {}
        if not st.get("finished"):
            st["state"] = "DONE" if code == 0 else "ABORT"
            st["finished"] = True
            st["message"] = st.get("message") or ("抓取完成" if code == 0 else f"视觉抓取退出 (code={code})")
        if "timestamp" not in st:
            st["timestamp"] = time.time()
        write_json(self.yolo_status_path, st)

    def boot_home(self, wait_sec: float = 12.0) -> dict[str, Any]:
        deadline = time.monotonic() + max(0.0, wait_sec)
        while not self.driver.is_port_available():
            if time.monotonic() >= deadline:
                return self._write_arm_status(
                    "no_hardware",
                    torque_enabled=False,
                    event=None,
                    speech=None,
                )
            time.sleep(0.5)
        if _is_teleop_proc_running():
            return self._write_arm_status("busy", torque_enabled=True, event=None, speech=None)
        self._write_arm_status("moving", torque_enabled=True)
        try:
            ok, voltage = self.driver.move_to_pose(self.home_pose, should_abort=self._has_newer_interrupt)
            if ok:
                self._boot_homed = True
                return self._write_arm_status(
                    "home",
                    torque_enabled=True,
                    event="arm_boot_homed",
                    speech="系统就绪，机械臂已归位。",
                    voltage_v=voltage,
                )
            return self._write_arm_status("stopped", torque_enabled=True, voltage_v=voltage)
        except Exception as exc:
            return self._write_arm_status(
                "error",
                torque_enabled=False,
                event=None,
                speech=None,
                error=str(exc),
            )

    def _spawn_yolo_grasp(self) -> dict[str, Any]:
        yolo_script = self.work_dir / "atlas_yolo_grasp.py"
        if not yolo_script.is_file():
            yolo_script = Path(__file__).resolve().parent / "atlas_yolo_grasp.py"
        poses_path = self.work_dir / DEFAULT_YOLO_POSES
        labels_path = self.work_dir / DEFAULT_YOLO_LABELS
        if not yolo_script.is_file() or not self.yolo_model.is_file() or not poses_path.is_file():
            return {"ok": False, "error": "YOLO 抓取脚本或模型缺失"}

        write_json(
            self.yolo_status_path,
            {"state": "SEARCH", "finished": False, "user_stopped": False, "timestamp": time.time()},
        )
        cmd = [
            sys.executable,
            "-u",
            str(yolo_script),
            "--model",
            str(self.yolo_model),
            "--poses",
            str(poses_path),
            "--status-out",
            str(self.yolo_status_path),
        ]
        if labels_path.is_file():
            cmd.extend(["--labels", str(labels_path)])
        if not self.dry_run:
            cmd.append("--execute")
        else:
            cmd.extend(["--max-frames", "5"])

        if sys.platform.startswith("linux") and DEFAULT_ASCEND_ENV.is_file():
            joined = " ".join(shlex.quote(arg) for arg in cmd)
            launch_cmd = ["bash", "-lc", f"source {shlex.quote(str(DEFAULT_ASCEND_ENV))} && exec {joined}"]
        else:
            launch_cmd = cmd

        log_path = self.work_dir / "yolo_grasp.log"
        self._grasp_log = log_path.open("ab", buffering=0)
        popen_kwargs: dict[str, Any] = {
            "cwd": str(self.work_dir),
            "stdin": subprocess.DEVNULL,
            "stdout": self._grasp_log,
            "stderr": subprocess.STDOUT,
        }
        if sys.platform.startswith("linux"):
            popen_kwargs["start_new_session"] = True
        self._grasp_proc = subprocess.Popen(launch_cmd, **popen_kwargs)
        return {"ok": True, "backend": "yolo", "pid": self._grasp_proc.pid}

    def _start_vla_grasp(self, task: str) -> dict[str, Any]:
        ckpt = resolve_smolvla_checkpoint(None, [self.work_dir / "models", DEFAULT_CHECKPOINT_DIR.parent])
        if ckpt is None and not self.dry_run:
            return {"ok": False, "error": "没有可用的 SmolVLA 模型"}
        if self._vla_manager is None:
            from atlas_serial_control import VlaTestManager

            self._vla_manager = VlaTestManager(
                self.work_dir,
                checkpoint_roots=[self.work_dir / "models", DEFAULT_CHECKPOINT_DIR.parent],
                device="cpu" if self.dry_run else "npu",
            )
        status_before = self._vla_manager.status()
        if not status_before.get("service_running"):
            self._write_arm_status(
                "busy",
                torque_enabled=self._torque_enabled,
                event="vla_loading",
                speech="正在加载抓取模型，请稍候。",
            )
        return self._vla_manager.start_test(
            task=task,
            dry_run=self.dry_run,
            agent_caller=lambda path, method="GET", body=None, timeout=4.0: self.webui_stop_fn(),
        )

    def _handle_grasp(self, params: dict[str, Any] | None) -> None:
        if params:
            self.last_grasp_params = dict(params)
        task = voice_params_to_vla_task(self.last_grasp_params, default_task=self.last_grasp_task)
        self.last_grasp_task = task

        if _is_external_vla_alive(self.work_dir):
            # Stop any active YOLO grasp or WebUI teleop before external VLA claims the serial bus.
            self._stop_grasp_proc(mark_user_stopped=True)
            try:
                self.webui_stop_fn()
            except Exception:
                pass
            return

        self._stop_all_conflicts(stop_teleop=True)
        obj = str((self.last_grasp_params or {}).get("object") or "").strip().lower()
        can_yolo = (
            self.grasp_backend in ("auto", "yolo")
            and obj in ("", "gluestick", "glue_stick", "glue")
            and self.yolo_model.is_file()
            and (self.work_dir / DEFAULT_YOLO_POSES).is_file()
        )
        if can_yolo:
            res = self._spawn_yolo_grasp()
            if res.get("ok"):
                return
        if self.grasp_backend in ("auto", "vla"):
            res = self._start_vla_grasp(task)
            if res.get("ok"):
                return

        self._write_arm_status(
            self._arm_state,
            torque_enabled=self._torque_enabled,
            event="grasp_unavailable",
            speech="当前没有可用的抓取模型。",
        )

    def handle_command(self, rec: dict[str, Any]) -> None:
        if not isinstance(rec, dict) or not rec.get("ok"):
            return
        tid = str(rec.get("task_id") or "").strip()
        if not tid:
            return

        if tid == "stop_all":
            self._stop_all_conflicts(stop_teleop=True)
            return

        if tid == "pause":
            self._stop_grasp_proc(mark_user_stopped=True)
            write_json(self.vla_cmd_path, {"active": False, "timestamp": time.time()})
            return

        if tid in ("follow_start", "laser_start"):
            self._stop_grasp_proc(mark_user_stopped=True)
            write_json(self.vla_cmd_path, {"active": False, "timestamp": time.time()})
            return

        if tid == "arm_relax":
            self._stop_all_conflicts(stop_teleop=True)
            try:
                voltage = self.driver.relax_torque()
                self._write_arm_status(
                    "relaxed",
                    torque_enabled=False,
                    event="arm_relaxed",
                    speech="机械臂已卸力，可以手动调整。",
                    voltage_v=voltage,
                )
            except Exception as exc:
                self._write_arm_status(
                    "error",
                    torque_enabled=self._torque_enabled,
                    event="arm_error",
                    speech=str(exc) if "串口" in str(exc) else "机械臂卸力失败，请检查串口。",
                    error=str(exc),
                )
            return

        if tid == "arm_enable":
            self._stop_all_conflicts(stop_teleop=True)
            try:
                voltage = self.driver.enable_torque_hold()
                self._write_arm_status(
                    "holding",
                    torque_enabled=True,
                    event="arm_enabled",
                    speech="机械臂已上力锁定。",
                    voltage_v=voltage,
                )
            except Exception as exc:
                self._write_arm_status(
                    "error",
                    torque_enabled=self._torque_enabled,
                    event="arm_error",
                    speech=str(exc) if "串口" in str(exc) else "机械臂上力失败，请检查串口。",
                    error=str(exc),
                )
            return

        if tid in ("arm_reset", "arm_fold"):
            self._stop_all_conflicts(stop_teleop=True)
            pose = self.home_pose if tid == "arm_reset" else self.fold_pose
            target_state = "home" if tid == "arm_reset" else "fold"
            ev_name = "arm_reset_done" if tid == "arm_reset" else "arm_fold_done"
            done_speech = "机械臂已归位。" if tid == "arm_reset" else "机械臂已收起。"
            self._write_arm_status("moving", torque_enabled=True)
            try:
                ok, voltage = self.driver.move_to_pose(pose, should_abort=self._has_newer_interrupt)
                if ok:
                    self._write_arm_status(
                        target_state,
                        torque_enabled=True,
                        event=ev_name,
                        speech=done_speech,
                        voltage_v=voltage,
                    )
                else:
                    self._write_arm_status("stopped", torque_enabled=True, voltage_v=voltage)
            except Exception as exc:
                self._write_arm_status(
                    "error",
                    torque_enabled=self._torque_enabled,
                    event="arm_error",
                    speech=str(exc) if "串口" in str(exc) else "机械臂动作失败，请检查串口。",
                    error=str(exc),
                )
            return

        if tid == "place":
            self._stop_all_conflicts(stop_teleop=True)
            self._write_arm_status("moving", torque_enabled=True)
            try:
                ok, voltage = self.driver.open_gripper(45.0, should_abort=self._has_newer_interrupt)
                if ok:
                    self._write_arm_status(
                        "placed",
                        torque_enabled=True,
                        event="arm_placed",
                        speech="已松开夹爪。",
                        voltage_v=voltage,
                    )
                else:
                    self._write_arm_status("stopped", torque_enabled=True, voltage_v=voltage)
            except Exception as exc:
                self._write_arm_status(
                    "error",
                    torque_enabled=self._torque_enabled,
                    event="arm_error",
                    speech=str(exc) if "串口" in str(exc) else "松爪失败，请检查串口。",
                    error=str(exc),
                )
            return

        if tid == "grasp":
            self._handle_grasp(rec.get("params") or {})
            return

        if tid == "grasp_retry":
            self._handle_grasp(None)
            return

        if tid == "query_battery":
            voltage = None
            try:
                if not _is_teleop_proc_running() and (self._grasp_proc is None or self._grasp_proc.poll() is not None):
                    voltage = self.driver.read_voltage()
            except Exception:
                voltage = self._last_voltage
            if voltage is None:
                voltage = self._last_voltage
            self._write_arm_status(
                self._arm_state,
                torque_enabled=self._torque_enabled,
                event="battery_report",
                speech=format_battery_speech(voltage),
                voltage_v=voltage,
            )

    def poll_once(self) -> bool:
        self.poll_background()
        rec = read_json(self.voice_cmd_path, {})
        ts = float(rec.get("timestamp", 0.0)) if isinstance(rec, dict) else 0.0
        if ts > self._last_voice_ts:
            self._last_voice_ts = ts
            self.handle_command(rec)
            return True
        return False

    def close(self) -> None:
        self._stop_grasp_proc(mark_user_stopped=True)
        if self._vla_manager is not None:
            try:
                self._vla_manager.unload()
            except Exception:
                pass


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Atlas voice hardware executor daemon")
    parser.add_argument("--work-dir", default=str(DEFAULT_WORK_DIR))
    parser.add_argument("--port", default=None)
    parser.add_argument("--id", default="my_awesome_kiwi")
    parser.add_argument("--grasp-backend", choices=("auto", "yolo", "vla"), default="auto")
    parser.add_argument("--yolo-model", default=str(DEFAULT_YOLO_MODEL))
    parser.add_argument("--home-on-boot", action="store_true", help="Move arm to home pose on startup")
    parser.add_argument("--boot-wait-sec", type=float, default=12.0)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    driver = ArmHardwareDriver(args.work_dir, port=args.port, robot_id=args.id, dry_run=args.dry_run)
    ctrl = VoiceExecutorController(
        work_dir=args.work_dir,
        driver=driver,
        grasp_backend=args.grasp_backend,
        yolo_model=args.yolo_model,
        dry_run=args.dry_run,
    )

    running = True

    def _stop(*_):
        nonlocal running
        running = False

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)

    if args.home_on_boot:
        boot_res = ctrl.boot_home(wait_sec=args.boot_wait_sec)
        print(f"[EXECUTOR] Boot home: state={boot_res['state']} err={boot_res.get('error')}", flush=True)
    else:
        ctrl._write_arm_status("idle", torque_enabled=False)

    print(f"[EXECUTOR] Ready (work_dir={args.work_dir}, dry_run={args.dry_run})", flush=True)
    try:
        while running:
            ctrl.poll_once()
            time.sleep(0.05)
    finally:
        ctrl.close()
        print("[EXECUTOR] Stopped cleanly", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
