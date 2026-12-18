"""Atlas + YOLO 的 LeKiwi/SO-101 视觉抓取状态机。

默认仅检测并打印动作；显式指定 --execute 才连接电机。机械臂航点由 JSON 提供，
随附胶棒航点取自现有示教统计，首次实机仍须清空周围区域并低速验证。
"""

from __future__ import annotations

import argparse
import json
import math
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import cv2
import numpy as np

from atlas_visual_follow import _ensure_aicpu_cgroup, open_front_camera

ARM_JOINTS = (
    "arm_shoulder_pan.pos",
    "arm_shoulder_lift.pos",
    "arm_elbow_flex.pos",
    "arm_wrist_flex.pos",
    "arm_wrist_roll.pos",
    "arm_gripper.pos",
)
BASE_JOINTS = ("x.vel", "y.vel", "theta.vel")
POSE_NAMES = ("home", "pregrasp", "grasp", "close", "lift")
DEFAULT_MODEL = "/root/models/gluestick_yolov8n_640.om"
DEFAULT_POSES = Path(__file__).with_name("grasp_poses.gluestick.json")
DEFAULT_LABELS = Path(__file__).with_name("gluestick_labels.txt")
DEFAULT_M1_VISION_ROOT = Path("/root/ascend-multimodal-robot/m1_ws/src/m1_vision")
DEFAULT_VOICE_CMD = "/root/so101-lekiwi/last_voice_command.json"
VOICE_STOP_TASKS = frozenset({"stop_all", "pause", "nav_cancel", "follow_start", "follow_stop", "laser_start"})


@dataclass(frozen=True)
class ObjectBox:
    x1: float
    y1: float
    x2: float
    y2: float
    score: float
    label: str

    @property
    def cx(self) -> float:
        return (self.x1 + self.x2) / 2.0

    @property
    def cy(self) -> float:
        return (self.y1 + self.y2) / 2.0

    @property
    def area(self) -> float:
        return max(0.0, self.x2 - self.x1) * max(0.0, self.y2 - self.y1)


@dataclass
class GraspConfig:
    frame_width: int = 640
    frame_height: int = 480
    target_class: str = "gluestick"
    target_x_ratio: float = 0.20
    target_bottom_ratio: float = 0.61
    x_deadband: float = 0.06
    bottom_deadband: float = 0.05
    kp_linear: float = 0.35
    kp_angular: float = 35.0
    max_linear: float = 0.08
    max_reverse: float = 0.04
    max_angular: float = 25.0
    stable_frames: int = 5
    allow_search: bool = True
    search_angular: float = 12.0
    search_timeout: float = 15.0
    lost_timeout: float = 1.5
    approach_timeout: float = 45.0
    arm_timeout: float = 25.0
    preclose_lost_timeout: float = 2.0
    arm_target_x_tolerance: float = 0.18
    arm_target_bottom_tolerance: float = 0.18
    close_dwell: float = 0.7


@dataclass
class GraspCommand:
    vx: float = 0.0
    omega: float = 0.0
    pose: Optional[str] = None
    finished: bool = False
    message: Optional[str] = None
    target: Optional[ObjectBox] = None


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def compute_approach_velocity(target: ObjectBox, cfg: GraspConfig) -> tuple[float, float, bool]:
    """由目标框中心和底边估计转向及前进/后退速度。"""
    err_x = cfg.target_x_ratio - target.cx / max(cfg.frame_width, 1.0)
    err_bottom = cfg.target_bottom_ratio - target.y2 / max(cfg.frame_height, 1.0)
    if abs(err_x) <= cfg.x_deadband:
        omega = 0.0
    else:
        effective = math.copysign(abs(err_x) - cfg.x_deadband, err_x)
        omega = _clamp(cfg.kp_angular * effective, -cfg.max_angular, cfg.max_angular)
    if abs(err_bottom) <= cfg.bottom_deadband:
        vx = 0.0
    else:
        effective_bottom = math.copysign(abs(err_bottom) - cfg.bottom_deadband, err_bottom)
        vx = _clamp(cfg.kp_linear * effective_bottom, -cfg.max_reverse, cfg.max_linear)
        if vx > 0.0:
            vx *= _clamp(1.0 - max(0.0, abs(err_x) - 0.12) / 0.35, 0.0, 1.0)
    aligned = abs(err_x) <= cfg.x_deadband and abs(err_bottom) <= cfg.bottom_deadband
    return vx, omega, aligned


def select_target(
    detections: Sequence[ObjectBox],
    target_class: str,
    previous: Optional[ObjectBox],
    frame_shape: tuple[int, ...],
) -> Optional[ObjectBox]:
    candidates = [det for det in detections if det.label == target_class]
    if not candidates:
        return None
    if previous is None:
        return max(candidates, key=lambda det: det.area * max(det.score, 1e-6))
    height, width = frame_shape[:2]
    diagonal = max(math.hypot(width, height), 1.0)
    return min(
        candidates,
        key=lambda det: math.hypot(det.cx - previous.cx, det.cy - previous.cy) / diagonal
        - 0.05 * det.score,
    )


class GraspController:
    """纯逻辑状态机；执行器只需返回当前命名航点是否已到位。"""

    ARM_TRANSITIONS = {
        "PREGRASP": ("pregrasp", "GRASP"),
        "GRASP": ("grasp", "CLOSE"),
        "LIFT": ("lift", "DONE"),
    }

    def __init__(self, cfg: Optional[GraspConfig] = None):
        self.cfg = cfg or GraspConfig()
        self.state = "SEARCH"
        self.entered_at = 0.0
        self.last_seen_at = 0.0
        self.stable_count = 0
        self.previous: Optional[ObjectBox] = None
        self.close_ready_at: Optional[float] = None
        self.message: Optional[str] = None

    def _enter(self, state: str, now: float) -> None:
        self.state = state
        self.entered_at = now
        self.stable_count = 0
        if state != "CLOSE":
            self.close_ready_at = None

    def abort(self, message: str, now: float = 0.0) -> None:
        self.message = message
        self._enter("ABORT", now)

    def step(
        self,
        detections: Sequence[ObjectBox],
        now: float,
        pose_done: bool = False,
    ) -> GraspCommand:
        if self.entered_at == 0.0:
            self.entered_at = now
        if self.state == "DONE":
            return GraspCommand(pose="lift", finished=True, message=self.message)
        if self.state == "ABORT":
            return GraspCommand(finished=True, message=self.message)

        target = select_target(
            detections, self.cfg.target_class, self.previous, (self.cfg.frame_height, self.cfg.frame_width)
        )
        if target is not None:
            self.previous = target
            self.last_seen_at = now

        if self.state == "SEARCH":
            if now - self.entered_at > self.cfg.search_timeout:
                self.abort("未找到目标，已停止", now)
                return GraspCommand(finished=True, message=self.message)
            if target is None:
                omega = self.cfg.search_angular if self.cfg.allow_search else 0.0
                return GraspCommand(omega=omega, pose="home")
            self._enter("APPROACH", now)

        if self.state == "APPROACH":
            if now - self.entered_at > self.cfg.approach_timeout:
                self.abort("底盘接近目标超时", now)
                return GraspCommand(finished=True, message=self.message)
            if target is None:
                self.stable_count = 0
                if now - self.last_seen_at > self.cfg.lost_timeout:
                    self._enter("SEARCH", now)
                return GraspCommand(pose="home")
            vx, omega, aligned = compute_approach_velocity(target, self.cfg)
            self.stable_count = self.stable_count + 1 if aligned else 0
            if self.stable_count >= self.cfg.stable_frames:
                self._enter("PREGRASP", now)
                return GraspCommand(pose="pregrasp", target=target)
            return GraspCommand(vx=vx, omega=omega, pose="home", target=target)

        if self.state in ("PREGRASP", "GRASP", "CLOSE", "LIFT"):
            if now - self.entered_at > self.cfg.arm_timeout:
                self.abort(f"机械臂状态 {self.state} 超时", now)
                return GraspCommand(finished=True, message=self.message)
            if self.state in ("PREGRASP", "GRASP"):
                if now - self.last_seen_at > self.cfg.preclose_lost_timeout:
                    self.abort(f"{self.state} 阶段目标丢失", now)
                    return GraspCommand(finished=True, message=self.message)
                if target is not None:
                    err_x = self.cfg.target_x_ratio - target.cx / max(self.cfg.frame_width, 1.0)
                    err_bottom = self.cfg.target_bottom_ratio - target.y2 / max(self.cfg.frame_height, 1.0)
                    if (
                        abs(err_x) > self.cfg.arm_target_x_tolerance
                        or abs(err_bottom) > self.cfg.arm_target_bottom_tolerance
                    ):
                        self.abort(f"{self.state} 阶段目标明显偏离抓取区", now)
                        return GraspCommand(finished=True, message=self.message)
                if target is None:
                    return GraspCommand(pose=self.state.lower())
            if self.state == "CLOSE":
                if pose_done:
                    if self.close_ready_at is None:
                        self.close_ready_at = now
                    elif now - self.close_ready_at >= self.cfg.close_dwell:
                        self._enter("LIFT", now)
                        return GraspCommand(pose="lift")
                return GraspCommand(pose="close")
            pose, next_state = self.ARM_TRANSITIONS[self.state]
            if pose_done:
                self._enter(next_state, now)
                if next_state == "DONE":
                    self.message = "机械臂已抬升；抓取是否成功仍需视觉或人工确认"
                    return GraspCommand(pose="lift", finished=True, message=self.message)
                next_pose = {"GRASP": "grasp", "CLOSE": "close"}[next_state]
                return GraspCommand(pose=next_pose)
            return GraspCommand(pose=pose)

        raise RuntimeError(f"unknown grasp state: {self.state}")


def load_poses(path: str | Path) -> dict[str, dict[str, float]]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    poses = {}
    for name in POSE_NAMES:
        source = payload.get(name)
        if not isinstance(source, dict):
            raise ValueError(f"航点文件缺少 {name}")
        pose = {}
        for joint in ARM_JOINTS:
            value = float(source[joint])
            if not math.isfinite(value):
                raise ValueError(f"{name}/{joint} 不是有限数")
            low, high = (0.0, 100.0) if joint == "arm_gripper.pos" else (-100.0, 100.0)
            if not low <= value <= high:
                raise ValueError(f"{name}/{joint}={value} 超出 [{low}, {high}]")
            pose[joint] = value
        poses[name] = pose
    return poses


class LeKiwiGraspDriver:
    """底盘与机械臂统一动作入口；机械臂关节命令限速，异常退出先停轮。"""

    def __init__(
        self,
        poses: dict[str, dict[str, float]],
        port: Optional[str] = None,
        robot_id: str = "my_awesome_kiwi",
        execute: bool = False,
        rate: float = 10.0,
        max_joint_speed: float = 20.0,
        position_tolerance: float = 2.0,
    ):
        self.poses = poses
        self.port = port
        self.robot_id = robot_id
        self.execute = execute
        self.rate = rate
        self.max_joint_step = max_joint_speed / rate
        self.position_tolerance = position_tolerance
        self.robot = None
        self.observation: Optional[dict[str, float]] = None
        self.arm_command: Optional[dict[str, float]] = None
        self.current_pose: Optional[str] = None
        self.pose_reached = False
        self.last_action: dict[str, float] = {}

    @property
    def connected(self) -> bool:
        return self.observation is not None

    def connect(self) -> None:
        if self.connected:
            return
        if not self.execute:
            self.observation = dict(self.poses["home"])
        else:
            from lerobot.robots.lekiwi import LeKiwi
            from so101_lekiwi_control import configure_bus_retries, ensure_calibration, find_ch343_port, make_robot_config

            port = self.port or find_ch343_port()
            if not port:
                raise RuntimeError("未找到 LeKiwi CH343 串口")
            self.robot = LeKiwi(make_robot_config(port, self.robot_id, disable_torque_on_disconnect=False))
            self.robot.config.max_relative_target = max(1, int(math.ceil(self.max_joint_step)))
            configure_bus_retries(self.robot)
            ensure_calibration(self.robot, calibrate=False)
            self.robot.connect(calibrate=False)
            raw = self.robot.get_observation()
            self.observation = {joint: float(raw[joint]) for joint in ARM_JOINTS}
        self.arm_command = dict(self.observation)

    def apply(self, command: GraspCommand) -> None:
        if not self.connected or self.arm_command is None or self.observation is None:
            raise RuntimeError("driver.connect() must be called first")
        target_pose = self.poses.get(command.pose) if command.pose else None
        if target_pose is not None:
            if self.current_pose != command.pose:
                self.current_pose = command.pose
                self.pose_reached = False
            for joint, target in target_pose.items():
                feedback_delta = _clamp(
                    target - self.observation[joint], -self.max_joint_step, self.max_joint_step
                )
                desired = self.observation[joint] + feedback_delta
                command_delta = _clamp(
                    desired - self.arm_command[joint], -self.max_joint_step, self.max_joint_step
                )
                self.arm_command[joint] += command_delta
        base_allowed = command.pose == "home" and self.pose_reached
        action = {
            **self.arm_command,
            "x.vel": command.vx if base_allowed else 0.0,
            "y.vel": 0.0,
            "theta.vel": command.omega if base_allowed else 0.0,
        }
        if self.execute:
            actual = self.robot.send_action(action)
            self.arm_command = {
                joint: float(actual.get(joint, self.arm_command[joint])) for joint in ARM_JOINTS
            }
            action = {
                **dict(actual),
                "x.vel": float(actual.get("x.vel", action["x.vel"])),
                "y.vel": float(actual.get("y.vel", action["y.vel"])),
                "theta.vel": float(actual.get("theta.vel", action["theta.vel"])),
            }
            raw = self.robot.get_observation()
            self.observation = {joint: float(raw[joint]) for joint in ARM_JOINTS}
        else:
            self.observation = dict(self.arm_command)
        if not all(math.isfinite(self.observation[joint]) for joint in ARM_JOINTS):
            raise RuntimeError("机械臂反馈包含 NaN/Inf，停止当前任务")
        self.last_action = action
        self.pose_reached = bool(
            target_pose is not None
            and all(abs(self.observation[joint] - target_pose[joint]) <= self.position_tolerance for joint in ARM_JOINTS)
        )

    def close(self) -> None:
        try:
            if self.robot is not None:
                try:
                    if self.robot.is_connected:
                        self.robot.stop_base()
                except Exception as exc:
                    print(f"[GRASP] stop_base error: {exc}", file=sys.stderr, flush=True)
                try:
                    if self.robot.is_connected:
                        self.robot.disconnect()
                except Exception as exc:
                    print(f"[GRASP] disconnect error: {exc}", file=sys.stderr, flush=True)
        finally:
            self.robot = None
            self.observation = None
            self.arm_command = None
            self.current_pose = None
            self.pose_reached = False


class YoloObjectDetector:
    """自定义 YOLOv8 检测器，Atlas 使用 OM/NPU，调试可用 ONNX/CPU。"""

    def __init__(
        self,
        model_path: str | Path,
        labels_path: str | Path,
        m1_vision_root: str | Path = DEFAULT_M1_VISION_ROOT,
        input_size: int = 640,
        confidence: float = 0.45,
        nms_threshold: float = 0.45,
    ):
        self.labels = [line.strip() for line in Path(labels_path).read_text(encoding="utf-8").splitlines() if line.strip()]
        if not self.labels:
            raise ValueError("类别文件为空")
        root = str(m1_vision_root)
        if root not in sys.path:
            sys.path.insert(0, root)
        from m1_vision import yolo_postprocess as yp

        self.yp = yp
        self.input_size = input_size
        self.confidence = confidence
        self.nms_threshold = nms_threshold
        self.model_path = Path(model_path)
        self.backend = self.model_path.suffix.lower()
        if self.backend == ".om":
            _ensure_aicpu_cgroup()
            from m1_vision.acl_inference import OmModel

            self.model = OmModel(str(self.model_path))
        elif self.backend == ".onnx":
            import onnxruntime as ort

            self.model = ort.InferenceSession(str(self.model_path), providers=["CPUExecutionProvider"])
        else:
            raise ValueError("模型必须是 .om 或 .onnx")

    def _validate_output_shape(self, output: np.ndarray) -> None:
        pred = np.squeeze(output, axis=0) if output.ndim == 3 else output
        if pred.ndim != 2:
            raise RuntimeError(f"不支持的 YOLO 输出形状: {output.shape}")
        channels = min(pred.shape)
        expected = 4 + len(self.labels)
        if channels != expected:
            raise RuntimeError(
                f"模型输出为 {channels} 通道，但类别文件需要 {expected} 通道（4 + {len(self.labels)}）"
            )

    def detect(self, frame_bgr: np.ndarray) -> list[ObjectBox]:
        image, ratio, padding = self.yp.letterbox(frame_bgr, self.input_size)
        tensor = self.yp.to_input_tensor(image)
        if self.backend == ".om":
            output = self.model.infer(tensor)[0]
        else:
            input_name = self.model.get_inputs()[0].name
            output = self.model.run(None, {input_name: tensor})[0]
        self._validate_output_shape(output)
        boxes, scores, class_ids = self.yp.decode_detection_output(output, self.confidence)
        if len(boxes) == 0:
            return []
        if np.any(class_ids >= len(self.labels)):
            raise RuntimeError(f"模型输出类别数与 {len(self.labels)} 行类别文件不匹配")
        xyxy = self.yp.cxcywh_to_xyxy(boxes)
        keep = self.yp.class_aware_nms(xyxy, scores, class_ids, self.nms_threshold, max_det=20)
        if len(keep) == 0:
            return []
        scaled, _ = self.yp.scale_back(xyxy[keep], None, ratio, padding, frame_bgr.shape)
        return [
            ObjectBox(*[float(value) for value in box], float(score), self.labels[int(class_id)])
            for box, score, class_id in zip(scaled, scores[keep], class_ids[keep])
        ]

    def close(self) -> None:
        if self.backend == ".om":
            self.model.close()


def write_status(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {**payload, "timestamp": payload.get("timestamp") or time.time()}
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def read_voice_command(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def match_voice_grasp_trigger(
    record: dict,
    target_class: str,
    last_ts: float,
    last_object: Optional[str] = None,
) -> tuple[bool, float, Optional[str]]:
    """判断语音指令是否应触发本次 YOLO 目标抓取，并更新已处理时间戳与最近目标。"""
    if not record:
        return False, last_ts, last_object
    try:
        ts = float(record.get("timestamp", 0.0))
    except (TypeError, ValueError):
        return False, last_ts, last_object
    if not math.isfinite(ts) or ts <= last_ts:
        return False, last_ts, last_object
    if not record.get("ok"):
        return False, ts, last_object
    tid = str(record.get("task_id") or "").strip()
    params = record.get("params") or {}
    if not isinstance(params, dict):
        params = {}
    if tid == "grasp":
        obj = str(params.get("object") or "").strip()
        next_object = obj or last_object
        return obj == target_class, ts, next_object
    if tid == "grasp_retry":
        return last_object == target_class, ts, last_object
    return False, ts, last_object


def is_voice_stop_command(record: dict, after_ts: float) -> bool:
    """检查是否有晚于 trigger_ts 的停止/抢占类语音指令。"""
    if not record or not record.get("ok"):
        return False
    try:
        ts = float(record.get("timestamp", 0.0))
    except (TypeError, ValueError):
        return False
    if not math.isfinite(ts) or ts <= after_ts:
        return False
    return str(record.get("task_id") or "").strip() in VOICE_STOP_TASKS


def build_once_subprocess_cmd(
    args: argparse.Namespace,
    trigger_ts: float,
    script_path: Optional[Path] = None,
) -> list[str]:
    """构造独立子进程命令，避免同一进程内 pyACL finalize 后无法二次初始化 NPU。"""
    cmd = [
        sys.executable,
        "-u",
        str(script_path or Path(__file__).resolve()),
        "--mode",
        "once",
        "--model",
        args.model,
        "--labels",
        args.labels,
        "--poses",
        args.poses,
        "--m1-vision-root",
        args.m1_vision_root,
        "--camera",
        str(args.camera),
        "--target-class",
        args.target_class,
        "--target-x-ratio",
        str(args.target_x_ratio),
        "--target-bottom-ratio",
        str(args.target_bottom_ratio),
        "--confidence",
        str(args.confidence),
        "--id",
        args.id,
        "--rate",
        str(args.rate),
        "--max-joint-speed",
        str(args.max_joint_speed),
        "--status-out",
        args.status_out,
        "--voice-cmd",
        args.voice_cmd,
        "--trigger-ts",
        str(trigger_ts),
    ]
    if args.port:
        cmd.extend(["--port", args.port])
    if args.no_search:
        cmd.append("--no-search")
    if args.execute:
        cmd.append("--execute")
    if args.debug_image:
        cmd.extend(["--debug-image", args.debug_image])
    if args.max_frames > 0:
        cmd.extend(["--max-frames", str(args.max_frames)])
    return cmd


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="YOLO + LeKiwi 底盘 + SO-101 机械臂视觉抓取")
    parser.add_argument("--mode", choices=("once", "voice"), default="once", help="once=立即执行单次任务, voice=常驻监听语音指令按需启动")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="自定义 YOLOv8 .om 或 .onnx")
    parser.add_argument("--labels", default=str(DEFAULT_LABELS), help="类别名称文件，每行一类")
    parser.add_argument("--poses", default=str(DEFAULT_POSES), help="五个机械臂航点 JSON")
    parser.add_argument("--m1-vision-root", default=str(DEFAULT_M1_VISION_ROOT))
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--video", default="", help="使用视频离线测试；禁止与 --execute 同用")
    parser.add_argument("--target-class", default="gluestick")
    parser.add_argument("--target-x-ratio", type=float, default=0.20, help="前视对准点横坐标/画面宽度")
    parser.add_argument("--target-bottom-ratio", type=float, default=0.61, help="接近完成时目标框底边/画面高度")
    parser.add_argument("--confidence", type=float, default=0.45)
    parser.add_argument("--port", default=None)
    parser.add_argument("--id", default="my_awesome_kiwi")
    parser.add_argument("--rate", type=float, default=10.0)
    parser.add_argument("--max-joint-speed", type=float, default=20.0, help="关节命令单位/秒")
    parser.add_argument("--no-search", action="store_true")
    parser.add_argument("--execute", action="store_true", help="显式允许连接并驱动真实电机")
    parser.add_argument("--status-out", default="yolo_grasp_status.json")
    parser.add_argument("--debug-image", default="", help="可选：周期写入标注图像")
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--voice-cmd", default=DEFAULT_VOICE_CMD, help="voice 模式监听或中途停止检查的语音指令 JSON 路径")
    parser.add_argument("--poll-interval", type=float, default=0.25, help="voice 模式空闲轮询间隔秒")
    parser.add_argument("--trigger-ts", type=float, default=0.0, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.video and args.execute:
        parser.error("录制视频不能驱动真实机器人；请去掉 --execute")
    if args.video and args.mode == "voice":
        parser.error("--mode voice 不能与 --video 同用")
    if args.rate <= 0 or args.max_joint_speed <= 0:
        parser.error("--rate 和 --max-joint-speed 必须大于 0")
    if args.poll_interval <= 0:
        parser.error("--poll-interval 必须大于 0")
    if not 0.0 <= args.target_x_ratio <= 1.0 or not 0.0 <= args.target_bottom_ratio <= 1.0:
        parser.error("目标对准比例必须位于 [0, 1]")
    if not 0.0 < args.confidence < 1.0:
        parser.error("--confidence 必须位于 (0, 1)")
    return args


def run_once(args: argparse.Namespace) -> int:
    cfg = GraspConfig(
        target_class=args.target_class,
        target_x_ratio=args.target_x_ratio,
        target_bottom_ratio=args.target_bottom_ratio,
        allow_search=not args.no_search,
    )
    controller = GraspController(cfg)
    poses = load_poses(args.poses)
    driver = LeKiwiGraspDriver(
        poses,
        port=args.port,
        robot_id=args.id,
        execute=args.execute,
        rate=args.rate,
        max_joint_speed=args.max_joint_speed,
    )
    detector = None
    capture = None
    running = True

    def handle_stop(*_):
        nonlocal running
        running = False

    signal.signal(signal.SIGINT, handle_stop)
    signal.signal(signal.SIGTERM, handle_stop)
    status_path = Path(args.status_out)
    voice_cmd_path = Path(args.voice_cmd)
    started = time.monotonic()
    frames = 0
    last_log = 0.0
    try:
        detector = YoloObjectDetector(
            args.model,
            args.labels,
            m1_vision_root=args.m1_vision_root,
            confidence=args.confidence,
        )
        capture = cv2.VideoCapture(args.video) if args.video else open_front_camera(args.camera, fps=10)
        if not capture.isOpened():
            raise RuntimeError("无法打开视频或前视相机")
        driver.connect()
        print(f"[GRASP] ready state=SEARCH execute={args.execute} target={args.target_class}", flush=True)
        while running:
            loop_started = time.monotonic()
            if args.trigger_ts > 0.0 and is_voice_stop_command(read_voice_command(voice_cmd_path), args.trigger_ts):
                controller.abort("收到语音停止指令，已停止", loop_started)
                driver.apply(GraspCommand(finished=True, message=controller.message))
                print(f"[GRASP] {controller.message}", flush=True)
                break
            ok, frame = capture.read()
            if not ok or frame is None:
                if args.video:
                    break
                driver.apply(GraspCommand())
                time.sleep(0.05)
                continue
            cfg.frame_height, cfg.frame_width = frame.shape[:2]
            detections = detector.detect(frame)
            command = controller.step(detections, loop_started, pose_done=driver.pose_reached)
            driver.apply(command)
            frames += 1
            if loop_started - last_log >= 0.5:
                detection = command.target
                print(
                    f"[GRASP] state={controller.state} vx={driver.last_action['x.vel']:+.3f} "
                    f"omega={driver.last_action['theta.vel']:+.1f} pose={command.pose} "
                    f"target={detection.label if detection else '-'} "
                    f"conf={detection.score if detection else 0.0:.2f}",
                    flush=True,
                )
                write_status(
                    status_path,
                    {
                        "state": controller.state,
                        "finished": command.finished,
                        "message": command.message,
                        "execute": args.execute,
                        "target": detection.label if detection else None,
                        "confidence": detection.score if detection else None,
                        "vx": driver.last_action["x.vel"],
                        "omega": driver.last_action["theta.vel"],
                        "pose": command.pose,
                        "pose_reached": driver.pose_reached,
                        "elapsed_sec": loop_started - started,
                    },
                )
                if args.debug_image:
                    debug = frame.copy()
                    for det in detections:
                        cv2.rectangle(debug, (int(det.x1), int(det.y1)), (int(det.x2), int(det.y2)), (0, 255, 0), 2)
                        cv2.putText(debug, f"{det.label} {det.score:.2f}", (int(det.x1), max(20, int(det.y1) - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                    cv2.putText(debug, controller.state, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                    debug_path = Path(args.debug_image)
                    debug_path.parent.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(debug_path), debug)
                last_log = loop_started
            if command.finished:
                print(f"[GRASP] {command.message}", flush=True)
                break
            if args.max_frames > 0 and frames >= args.max_frames:
                break
            remaining = 1.0 / args.rate - (time.monotonic() - loop_started)
            if remaining > 0:
                time.sleep(remaining)
    except Exception as exc:
        controller.abort(str(exc), time.monotonic())
        write_status(status_path, {"state": "ABORT", "finished": True, "message": str(exc), "execute": args.execute})
        print(f"[GRASP] ERROR: {exc}", file=sys.stderr, flush=True)
        return 1
    finally:
        driver.close()
        if capture is not None:
            capture.release()
        if detector is not None:
            try:
                detector.close()
            except Exception as exc:
                print(f"[GRASP] detector close error: {exc}", file=sys.stderr, flush=True)
        write_status(
            status_path,
            {
                "state": controller.state,
                "finished": controller.state in ("DONE", "ABORT"),
                "message": controller.message,
                "execute": args.execute,
                "frames": frames,
            },
        )
    return 0


def run_voice_daemon(args: argparse.Namespace) -> int:
    voice_cmd_path = Path(args.voice_cmd)
    status_path = Path(args.status_out)
    running = True
    active_proc: Optional[subprocess.Popen] = None

    def handle_stop(*_):
        nonlocal running
        running = False
        if active_proc is not None and active_proc.poll() is None:
            active_proc.terminate()

    signal.signal(signal.SIGINT, handle_stop)
    signal.signal(signal.SIGTERM, handle_stop)

    try:
        last_ts = float(read_voice_command(voice_cmd_path).get("timestamp", 0.0) or 0.0)
    except (TypeError, ValueError):
        last_ts = 0.0
    last_object: Optional[str] = None

    write_status(
        status_path,
        {"state": "IDLE", "finished": False, "message": "等待语音抓取指令", "execute": args.execute},
    )
    print(
        f"[GRASP] voice daemon ready execute={args.execute} target={args.target_class} voice_cmd={voice_cmd_path}",
        flush=True,
    )
    try:
        while running:
            record = read_voice_command(voice_cmd_path)
            triggered, last_ts, last_object = match_voice_grasp_trigger(
                record, args.target_class, last_ts, last_object
            )
            if triggered:
                cmd = build_once_subprocess_cmd(args, trigger_ts=last_ts)
                print(f"[GRASP] voice trigger -> spawning once run for {args.target_class}", flush=True)
                active_proc = subprocess.Popen(cmd)
                while running and active_proc.poll() is None:
                    time.sleep(args.poll_interval)
                if not running and active_proc.poll() is None:
                    active_proc.terminate()
                try:
                    active_proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    active_proc.kill()
                    active_proc.wait(timeout=2.0)
                active_proc = None
                try:
                    latest_ts = float(read_voice_command(voice_cmd_path).get("timestamp", 0.0) or 0.0)
                    last_ts = max(last_ts, latest_ts)
                except (TypeError, ValueError):
                    pass
                if running:
                    write_status(
                        status_path,
                        {"state": "IDLE", "finished": False, "message": "等待语音抓取指令", "execute": args.execute},
                    )
            time.sleep(args.poll_interval)
    finally:
        if active_proc is not None and active_proc.poll() is None:
            active_proc.terminate()
            try:
                active_proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                active_proc.kill()
                active_proc.wait(timeout=2.0)
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.mode == "voice":
        return run_voice_daemon(args)
    return run_once(args)


if __name__ == "__main__":
    raise SystemExit(main())
