"""Atlas 端无激光雷达纯视觉自主跟随模块（人体跟随 + 红点激光指引）。

核心特性：
- 直接在 Atlas 200I DK A2 昇腾 310B4 NPU 上运行 YOLOv8n-pose OM 模型（~49 FPS），
  与常驻语音唤醒/ASR + Qwen3.5 CPU 共存零 OOM。
- 复用 m1_vision 的 pyACL 封装（OmModel）、后处理（yolo_postprocess）及激光光斑 HSV 检测算法。
- 直接监听 /root/so101-lekiwi/last_voice_command.json 语音指令：
    * follow_start ("跟着我/跟我走/开始跟随") -> 开启纯视觉人体跟随
    * follow_stop  ("停止跟随/别跟了")       -> 停止并释放摄像头与舵机串口
    * follow_adjust("跟近一点/跟远一点")      -> 动态调整目标跟随距离
    * laser_start  ("激光笔模式/指引模式")    -> 开启红点激光指引跟随
    * laser_stop   ("关闭指引模式")           -> 停止并释放硬件
    * stop_all / pause / resume              -> 紧急停止 / 暂停 / 恢复
- 空闲（idle）状态下完全释放腕部/前视摄像头和舵机串口，与手柄遥控、SmolVLA 数据采集零冲突。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import signal
import socket
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Sequence

import cv2
import numpy as np


def read_json(path, default):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return default


class _MtimeJsonCache:
    """Only re-reads and parses a JSON file when its (mtime_ns, size) changes."""

    def __init__(self, path: str | Path, default=None):
        self.path = Path(path)
        self.default = default
        self._sig: tuple[int, int] | None = None
        self._value = default

    def read(self):
        try:
            st = self.path.stat()
        except OSError:
            self._sig = None
            return self.default
        sig = (st.st_mtime_ns, st.st_size)
        if sig == self._sig:
            return self._value
        val = read_json(self.path, self.default)
        self._sig = sig
        self._value = val
        return val


_LASER_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
_LASER_LOWER_1 = np.array([0, 120, 150], dtype=np.uint8)
_LASER_UPPER_1 = np.array([10, 255, 255], dtype=np.uint8)
_LASER_LOWER_2 = np.array([170, 120, 150], dtype=np.uint8)
_LASER_UPPER_2 = np.array([180, 255, 255], dtype=np.uint8)


def write_json(path, payload):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def rotate_frame(frame: np.ndarray, degrees: int) -> np.ndarray:
    """Rotate BGR frame clockwise by 0/90/180/270 degrees."""
    deg = int(degrees) % 360
    if deg == 90:
        return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    if deg == 180:
        return cv2.rotate(frame, cv2.ROTATE_180)
    if deg == 270:
        return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return frame


def load_follow_pose(path: str | Path) -> tuple[Optional[dict[str, float]], Optional[int]]:
    """Load calibrated follow look-ahead arm pose and optional rotation from JSON."""
    data = read_json(path, None)
    if not isinstance(data, dict):
        return None, None
    pose_src = data.get("pose") if isinstance(data.get("pose"), dict) else data
    pose: dict[str, float] = {}
    for joint in ARM_JOINTS:
        if joint in pose_src:
            try:
                pose[joint] = float(pose_src[joint])
            except (TypeError, ValueError):
                continue
    if not pose:
        return None, None
    rot: Optional[int] = None
    if "rotate" in data:
        try:
            cand = int(data["rotate"])
            if cand in (0, 90, 180, 270):
                rot = cand
        except (TypeError, ValueError):
            rot = None
    return pose, rot


def save_follow_pose(path: str | Path, pose: dict[str, float], rotate: int = 0) -> None:
    """Save calibrated follow look-ahead arm pose and image rotation to JSON."""
    clean_pose = {joint: round(float(pose[joint]), 2) for joint in ARM_JOINTS if joint in pose}
    write_json(
        path,
        {
            "pose": clean_pose,
            "rotate": int(rotate),
            "updated_at": time.time(),
        },
    )


def open_camera(index: int, width: int = 640, height: int = 480, fps: int = 15):
    try:
        from atlas_demo_recorder import open_v4l2_camera

        return open_v4l2_camera(index, width=width, height=height, fps=fps)
    except Exception:
        cap = cv2.VideoCapture(index, cv2.CAP_V4L2)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_FPS, fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap


def open_front_camera(index: int, width: int = 640, height: int = 480, fps: int = 15):
    return open_camera(index, width=width, height=height, fps=fps)

DEFAULT_M1_VISION_ROOT = Path("/root/ascend-multimodal-robot/m1_ws/src/m1_vision")
DEFAULT_MODEL_PATH = Path("/root/models/yolov8n-pose_640.om")
DEFAULT_VOICE_CMD_PATH = Path("/root/so101-lekiwi/last_voice_command.json")
DEFAULT_STATUS_PATH = Path("/root/so101-lekiwi/visual_follow_status.json")
DEFAULT_FOLLOW_POSE_PATH = Path("/root/so101-lekiwi/follow_pose.json")

ARM_JOINTS = (
    "arm_shoulder_pan.pos",
    "arm_shoulder_lift.pos",
    "arm_elbow_flex.pos",
    "arm_wrist_flex.pos",
    "arm_wrist_roll.pos",
    "arm_gripper.pos",
)


@dataclass
class PersonBox:
    x1: float
    y1: float
    x2: float
    y2: float
    score: float

    @property
    def cx(self) -> float:
        return 0.5 * (self.x1 + self.x2)

    @property
    def cy(self) -> float:
        return 0.5 * (self.y1 + self.y2)

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        return self.width * self.height


@dataclass
class FollowConfig:
    frame_width: int = 640
    frame_height: int = 480
    # 人体跟随参数
    target_h_ratio: float = 0.72
    min_h_ratio: float = 0.35
    max_h_ratio: float = 0.88
    h_ratio_step: float = 0.08
    person_x_deadband: float = 0.08
    person_z_deadband: float = 0.05
    kp_linear: float = 0.95
    kp_angular: float = 75.0
    max_linear_fwd: float = 0.30
    max_linear_rev: float = 0.16
    max_angular: float = 65.0
    # 激光红点跟随参数
    laser_target_v_ratio: float = 0.78
    laser_x_deadband: float = 0.07
    laser_v_deadband: float = 0.05
    laser_kp_linear: float = 0.35
    laser_kp_angular: float = 50.0
    # 平滑与丢失处理
    ema_alpha: float = 0.65
    lost_coast_sec: float = 0.6
    lost_search_sec: float = 3.5
    search_angular: float = 18.0
    enable_search: bool = True


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def box_iou(a: PersonBox, b: PersonBox) -> float:
    xx1 = max(a.x1, b.x1)
    yy1 = max(a.y1, b.y1)
    xx2 = min(a.x2, b.x2)
    yy2 = min(a.y2, b.y2)
    inter = max(0.0, xx2 - xx1) * max(0.0, yy2 - yy1)
    denom = a.area + b.area - inter
    return inter / denom if denom > 1e-6 else 0.0


def select_person_target(
    detections: Sequence[PersonBox],
    prev_target: Optional[PersonBox],
    frame_width: int,
    frame_height: int,
) -> Optional[PersonBox]:
    """选择要跟随的人体目标：无历史目标时选画面中面积最大者；有历史目标时优先保持跟踪锁定。"""
    if not detections:
        return None
    if prev_target is None:
        return max(detections, key=lambda d: d.area)

    diag = math.hypot(frame_width, frame_height)
    best = None
    best_score = -1.0
    for det in detections:
        iou = box_iou(det, prev_target)
        dist = math.hypot(det.cx - prev_target.cx, det.cy - prev_target.cy) / max(diag, 1.0)
        area_norm = det.area / max(frame_width * frame_height, 1.0)
        # IoU 与中心接近度占主导，面积作为平局与显著度加权
        score = 2.0 * iou + 1.2 * max(0.0, 1.0 - 2.5 * dist) + 0.4 * area_norm
        if score > best_score:
            best_score = score
            best = det
    return best


def fuse_person_detections(
    primary_dets: Sequence[PersonBox],
    aux_dets: Sequence[PersonBox],
    frame_width: int,
    frame_height: int,
    front_err_bias: float = 0.0,
    prev_target: Optional[PersonBox] = None,
    bias_alpha: float = 0.10,
    max_bias: float = 0.35,
) -> tuple[list[PersonBox], float, str]:
    """Fuse primary (wrist) and auxiliary (front/bottom) person detections.

    Learns horizontal mounting offset `front_err_bias ≈ wrist_err_x - front_err_x`
    online via EMA when both cameras see a person. Uses the primary (wrist) camera
    height for distance scale so a narrower-FOV bottom camera does not falsely
    inflate `h_ratio`, while stabilizing horizontal `cx` and falling back to the
    bias-corrected auxiliary detection when the primary camera temporarily loses sight.
    """
    half_w = 0.5 * max(frame_width, 1)
    primary = select_person_target(primary_dets, prev_target, frame_width, frame_height) if primary_dets else None
    aux = max(aux_dets, key=lambda d: d.area) if aux_dets else None

    if primary is not None and aux is not None:
        w_err_x = (half_w - primary.cx) / half_w
        f_err_x = (half_w - aux.cx) / half_w
        raw_bias = w_err_x - f_err_x
        new_bias = _clamp((1.0 - bias_alpha) * front_err_bias + bias_alpha * raw_bias, -max_bias, max_bias)
        fused_err_x = 0.75 * w_err_x + 0.25 * (f_err_x + new_bias)
        fused_cx = _clamp(half_w * (1.0 - fused_err_x), 0.0, float(frame_width))
        fused_h = primary.height
        fused_w = primary.width
        fused_cy = primary.cy
        x1 = _clamp(fused_cx - 0.5 * fused_w, 0.0, float(frame_width))
        x2 = _clamp(fused_cx + 0.5 * fused_w, 0.0, float(frame_width))
        y1 = _clamp(fused_cy - 0.5 * fused_h, 0.0, float(frame_height))
        y2 = _clamp(fused_cy + 0.5 * fused_h, 0.0, float(frame_height))
        return (
            [PersonBox(x1=x1, y1=y1, x2=x2, y2=y2, score=max(primary.score, aux.score))],
            new_bias,
            "both",
        )

    if primary is not None:
        return [primary], front_err_bias, "wrist"

    if aux is not None:
        f_err_x = (half_w - aux.cx) / half_w
        corr_err_x = _clamp(f_err_x + front_err_bias, -1.0, 1.0)
        corr_cx = _clamp(half_w * (1.0 - corr_err_x), 0.0, float(frame_width))
        half_bw = 0.5 * aux.width
        x1 = _clamp(corr_cx - half_bw, 0.0, float(frame_width))
        x2 = _clamp(corr_cx + half_bw, 0.0, float(frame_width))
        return (
            [PersonBox(x1=x1, y1=aux.y1, x2=x2, y2=aux.y2, score=aux.score)],
            front_err_bias,
            "front",
        )

    return [], front_err_bias, "none"


def compute_person_velocity(
    target: PersonBox,
    cfg: FollowConfig,
) -> tuple[float, float]:
    """根据人体框位置与高度占比计算 (vx m/s, omega deg/s)。

    坐标约定与 so101_lekiwi_control.py 一致：
    - vx > 0 前进, vx < 0 后退
    - omega > 0 左转 (CCW), omega < 0 右转 (CW)
    """
    half_w = 0.5 * cfg.frame_width
    err_x = (half_w - target.cx) / max(half_w, 1.0)  # 目标偏左 -> err_x > 0 -> 左转
    h_ratio = target.height / max(cfg.frame_height, 1.0)
    err_z = cfg.target_h_ratio - h_ratio  # 目标偏远(框小) -> err_z > 0 -> 前进

    if abs(err_x) < cfg.person_x_deadband:
        omega = 0.0
    else:
        eff_x = math.copysign(abs(err_x) - cfg.person_x_deadband, err_x)
        omega = _clamp(cfg.kp_angular * eff_x, -cfg.max_angular, cfg.max_angular)

    if abs(err_z) < cfg.person_z_deadband:
        vx = 0.0
    else:
        eff_z = math.copysign(abs(err_z) - cfg.person_z_deadband, err_z)
        vx = _clamp(cfg.kp_linear * eff_z, -cfg.max_linear_rev, cfg.max_linear_fwd)

    # 目标偏离画面中心过大时先减速转向，避免画大弧线撞障碍
    if vx > 0.0:
        if abs(err_x) >= 0.75:
            turn_scale = 0.0
        else:
            turn_scale = max(0.25, 1.0 - max(0.0, abs(err_x) - 0.20) / 0.60)
        vx *= turn_scale

    return vx, omega


def detect_laser_spot(
    frame_bgr: np.ndarray,
    sat_min: int = 120,
    val_min: int = 150,
    area_min: float = 5.0,
    area_max: float = 2000.0,
    circularity_min: float = 0.55,
) -> Optional[tuple[float, float, float]]:
    """红点激光光斑检测（算法与 m1_vision/laser_spot_node.py 对齐）。

    返回 (u, v, strength) 或 None。
    """
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    if sat_min == 120 and val_min == 150:
        l1, u1, l2, u2 = _LASER_LOWER_1, _LASER_UPPER_1, _LASER_LOWER_2, _LASER_UPPER_2
    else:
        l1 = np.array([0, sat_min, val_min], dtype=np.uint8)
        u1 = np.array([10, 255, 255], dtype=np.uint8)
        l2 = np.array([170, sat_min, val_min], dtype=np.uint8)
        u2 = np.array([180, 255, 255], dtype=np.uint8)
    m1 = cv2.inRange(hsv, l1, u1)
    m2 = cv2.inRange(hsv, l2, u2)
    mask = cv2.bitwise_or(m1, m2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, _LASER_KERNEL)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, _LASER_KERNEL)

    val_channel = hsv[:, :, 2]
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best = None
    best_peak = -1.0
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if not (area_min <= area <= area_max):
            continue
        perimeter = cv2.arcLength(cnt, True)
        if perimeter <= 0:
            continue
        circularity = 4.0 * math.pi * area / (perimeter * perimeter)
        if circularity < circularity_min:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        roi_mask = mask[y : y + h, x : x + w]
        roi_val = val_channel[y : y + h, x : x + w].astype(np.float32)
        roi_val[roi_mask == 0] = 0.0
        total = float(roi_val.sum())
        if total <= 0.0:
            continue
        col_sum = roi_val.sum(axis=0)
        row_sum = roi_val.sum(axis=1)
        u = float(x + np.dot(col_sum, np.arange(w, dtype=np.float32)) / total)
        v = float(y + np.dot(row_sum, np.arange(h, dtype=np.float32)) / total)
        peak = float(roi_val.max())
        if peak > best_peak:
            best_peak = peak
            best = (u, v, peak / 255.0)
    return best


def compute_laser_velocity(
    spot: tuple[float, float, float],
    cfg: FollowConfig,
) -> tuple[float, float]:
    """根据红点像素坐标 (u, v, strength) 计算 (vx, omega)。"""
    u, v, _ = spot
    half_w = 0.5 * cfg.frame_width
    err_x = (half_w - u) / max(half_w, 1.0)
    v_ratio = v / max(cfg.frame_height, 1.0)
    err_v = cfg.laser_target_v_ratio - v_ratio  # 光斑偏上(较远) -> err_v > 0 -> 前进

    if abs(err_x) < cfg.laser_x_deadband:
        omega = 0.0
    else:
        eff_x = math.copysign(abs(err_x) - cfg.laser_x_deadband, err_x)
        omega = _clamp(cfg.laser_kp_angular * eff_x, -cfg.max_angular, cfg.max_angular)

    if err_v <= cfg.laser_v_deadband:
        vx = 0.0
    else:
        eff_v = err_v - cfg.laser_v_deadband
        vx = _clamp(cfg.laser_kp_linear * eff_v, 0.0, cfg.max_linear_fwd)
        turn_scale = max(0.0, 1.0 - max(0.0, abs(err_x) - 0.15) / 0.55)
        vx *= turn_scale

    return vx, omega


class FollowController:
    """带语音状态机、速度平滑与目标丢失恢复的纯视觉跟随控制器（纯逻辑，可独立单测）。"""

    def __init__(self, cfg: Optional[FollowConfig] = None, initial_mode: str = "idle"):
        self.cfg = cfg or FollowConfig()
        self.mode = initial_mode  # "idle" | "person" | "laser"
        self.last_active_mode: Optional[str] = initial_mode if initial_mode != "idle" else None
        self.prev_target: Optional[PersonBox] = None
        self.last_seen_time: float = 0.0
        self.last_err_x: float = 0.0
        self.lost_notified: bool = False
        self.vx: float = 0.0
        self.omega: float = 0.0

    def reset_motion(self) -> None:
        self.prev_target = None
        self.vx = 0.0
        self.omega = 0.0
        self.lost_notified = False

    def apply_voice_command(self, record: dict) -> Optional[str]:
        """解析 last_voice_command.json，返回可选语音播报提示。"""
        task_id = record.get("task_id") or ""
        params = record.get("params") or {}
        if task_id == "follow_start":
            self.mode = "person"
            self.last_active_mode = "person"
            self.reset_motion()
            return None
        if task_id == "follow_stop":
            self.mode = "idle"
            self.reset_motion()
            return None
        if task_id == "follow_adjust":
            dist = params.get("distance")
            if dist == "near":
                self.cfg.target_h_ratio = _clamp(
                    self.cfg.target_h_ratio + self.cfg.h_ratio_step,
                    self.cfg.min_h_ratio,
                    self.cfg.max_h_ratio,
                )
            elif dist == "far":
                self.cfg.target_h_ratio = _clamp(
                    self.cfg.target_h_ratio - self.cfg.h_ratio_step,
                    self.cfg.min_h_ratio,
                    self.cfg.max_h_ratio,
                )
            return None
        if task_id == "laser_start":
            self.mode = "laser"
            self.last_active_mode = "laser"
            self.reset_motion()
            return None
        if task_id == "laser_stop":
            self.mode = "idle"
            self.reset_motion()
            return None
        if task_id in ("stop_all", "pause", "grasp", "place", "grasp_retry", "arm_reset", "arm_fold", "arm_relax", "arm_enable"):
            if task_id != "pause":
                self.last_active_mode = None
            self.mode = "idle"
            self.reset_motion()
            return None
        if task_id == "resume" and self.last_active_mode:
            self.mode = self.last_active_mode
            self.reset_motion()
            return None
        return None

    def step_person(
        self,
        detections: Sequence[PersonBox],
        now: float,
    ) -> tuple[float, float, Optional[PersonBox], Optional[str]]:
        """返回 (vx, omega, locked_target, tts_alert)。"""
        target = select_person_target(
            detections, self.prev_target, self.cfg.frame_width, self.cfg.frame_height
        )
        if target is not None:
            self.prev_target = target
            self.last_seen_time = now
            self.lost_notified = False
            half_w = 0.5 * self.cfg.frame_width
            self.last_err_x = (half_w - target.cx) / max(half_w, 1.0)
            raw_vx, raw_omega = compute_person_velocity(target, self.cfg)
            self.vx = self.cfg.ema_alpha * raw_vx + (1.0 - self.cfg.ema_alpha) * self.vx
            self.omega = self.cfg.ema_alpha * raw_omega + (1.0 - self.cfg.ema_alpha) * self.omega
            return self.vx, self.omega, target, None

        return self._handle_lost(now, "没看到人，先停一下")

    def step_laser(
        self,
        spot: Optional[tuple[float, float, float]],
        now: float,
    ) -> tuple[float, float, Optional[tuple[float, float, float]], Optional[str]]:
        if spot is not None:
            self.last_seen_time = now
            self.lost_notified = False
            half_w = 0.5 * self.cfg.frame_width
            self.last_err_x = (half_w - spot[0]) / max(half_w, 1.0)
            raw_vx, raw_omega = compute_laser_velocity(spot, self.cfg)
            self.vx = self.cfg.ema_alpha * raw_vx + (1.0 - self.cfg.ema_alpha) * self.vx
            self.omega = self.cfg.ema_alpha * raw_omega + (1.0 - self.cfg.ema_alpha) * self.omega
            return self.vx, self.omega, spot, None

        return self._handle_lost(now, None)

    def _handle_lost(
        self, now: float, lost_msg: Optional[str]
    ) -> tuple[float, float, None, Optional[str]]:
        if self.last_seen_time <= 0.0:
            self.vx = 0.0
            self.omega = 0.0
            return 0.0, 0.0, None, None
        lost_dt = now - self.last_seen_time
        if lost_dt < self.cfg.lost_coast_sec:
            self.vx *= 0.5
            self.omega *= 0.5
            return self.vx, self.omega, None, None
        if self.cfg.enable_search and lost_dt < self.cfg.lost_search_sec and abs(self.last_err_x) > 0.12:
            self.vx = 0.0
            self.omega = math.copysign(self.cfg.search_angular, self.last_err_x)
            return self.vx, self.omega, None, None
        self.vx = 0.0
        self.omega = 0.0
        self.prev_target = None
        alert = None
        if lost_msg and not self.lost_notified:
            self.lost_notified = True
            alert = lost_msg
        return 0.0, 0.0, None, alert


def _ensure_aicpu_cgroup() -> None:
    """Atlas 200I DK A2 上 systemctl daemon-reload 可能清理空的 AICPU cpuset cgroup，
    且 systemd 默认不设 HOME（TDT HandleAICPUPackage 报错 ret=507033）；
    启动 NPU 前自动确保 cgroup 与 HOME 均就绪。"""
    if not os.environ.get("HOME"):
        os.environ["HOME"] = "/root"
    aicpu = Path("/sys/fs/cgroup/cpuset/AICPU")
    ctrl = Path("/sys/fs/cgroup/cpuset/CtrlCPU")
    if not ctrl.is_dir() or aicpu.is_dir():
        return
    try:
        aicpu.mkdir(parents=True, exist_ok=True)
        (aicpu / "cpuset.cpus").write_text("3\n", encoding="utf-8")
        (aicpu / "cpuset.mems").write_text("0\n", encoding="utf-8")
    except OSError:
        pass


class NpuPoseDetector:
    """复用 m1_vision 的 pyACL OmModel + yolo_postprocess 进行人体框检测。"""

    def __init__(
        self,
        model_path: Path,
        m1_vision_root: Path = DEFAULT_M1_VISION_ROOT,
        input_size: int = 640,
        conf_threshold: float = 0.45,
        nms_threshold: float = 0.45,
        device_id: int = 0,
    ):
        _ensure_aicpu_cgroup()
        root_str = str(m1_vision_root)
        if root_str not in sys.path:
            sys.path.insert(0, root_str)
        from m1_vision import yolo_postprocess as yp
        from m1_vision.acl_inference import OmModel

        self._yp = yp
        self.input_size = input_size
        self.conf_threshold = conf_threshold
        self.nms_threshold = nms_threshold
        self.model = OmModel(str(model_path), device_id=device_id)

    def detect(self, frame_bgr: np.ndarray) -> list[PersonBox]:
        img_lb, ratio, dwdh = self._yp.letterbox(frame_bgr, self.input_size)
        output = self.model.infer(self._yp.to_input_tensor(img_lb))[0]
        if hasattr(self._yp, "decode_pose_boxes"):
            boxes, scores = self._yp.decode_pose_boxes(output, self.conf_threshold)
            kpts = None
        else:
            boxes, scores, kpts = self._yp.decode_pose_output(output, self.conf_threshold)
        if len(boxes) == 0:
            return []
        xyxy = self._yp.cxcywh_to_xyxy(boxes)
        keep = self._yp.nms(xyxy, scores, self.nms_threshold, max_det=10)
        if len(keep) == 0:
            return []
        scaled_boxes, _ = self._yp.scale_back(
            xyxy[keep],
            kpts[keep] if kpts is not None else None,
            ratio,
            dwdh,
            frame_bgr.shape,
        )
        kept_scores = scores[keep]
        return [
            PersonBox(
                x1=float(b[0]),
                y1=float(b[1]),
                x2=float(b[2]),
                y2=float(b[3]),
                score=float(s),
            )
            for b, s in zip(scaled_boxes, kept_scores)
        ]

    def close(self) -> None:
        self.model.close()


class LeKiwiBaseDriver:
    """仅驱动 LeKiwi 底盘速度（保持机械臂在初始位置不动），释放时自动停轮断连。"""

    def __init__(self, port: Optional[str] = None, robot_id: str = "my_awesome_kiwi", dry_run: bool = False):
        self.port = port
        self.robot_id = robot_id
        self.dry_run = dry_run
        self.robot = None
        self.arm_hold: dict[str, float] = {}

    @property
    def connected(self) -> bool:
        return self.dry_run or (self.robot is not None and self.robot.is_connected)

    def connect(self) -> None:
        if self.dry_run or self.connected:
            return
        from lerobot.robots.lekiwi import LeKiwi
        from so101_lekiwi_control import configure_bus_retries, ensure_calibration, find_ch343_port, make_robot_config

        port = self.port or find_ch343_port()
        if not port:
            raise RuntimeError("未找到 LeKiwi 舵机串口 (CH343)")
        robot = LeKiwi(make_robot_config(port, self.robot_id, disable_torque_on_disconnect=False))
        configure_bus_retries(robot)
        ensure_calibration(robot, calibrate=False)
        robot.connect(calibrate=False)
        obs = robot.get_observation()
        self.arm_hold = {joint: float(obs[joint]) for joint in ARM_JOINTS if joint in obs}
        self.robot = robot

    def read_arm_pose(self) -> dict[str, float]:
        if self.dry_run or not self.connected:
            return dict(self.arm_hold)
        obs = self.robot.get_observation()
        return {joint: float(obs[joint]) for joint in ARM_JOINTS if joint in obs}

    def move_arm_to_pose(self, target_pose: dict[str, float], duration_s: float = 1.2, hz: float = 25.0) -> None:
        """Smoothly move the arm to target_pose while holding chassis velocities at zero."""
        final_pose = dict(self.arm_hold)
        for joint in ARM_JOINTS:
            if joint in target_pose:
                final_pose[joint] = float(target_pose[joint])
        if self.dry_run or not self.connected:
            self.arm_hold = final_pose
            return
        start_pose = {joint: float(self.arm_hold.get(joint, final_pose.get(joint, 0.0))) for joint in final_pose}
        steps = max(1, int(duration_s * hz))
        dt = 1.0 / max(hz, 1.0)
        for step in range(1, steps + 1):
            alpha = step / steps
            interp = {
                joint: start_pose[joint] + (final_pose[joint] - start_pose[joint]) * alpha
                for joint in final_pose
            }
            self.robot.send_action({**interp, "x.vel": 0.0, "y.vel": 0.0, "theta.vel": 0.0})
            if step < steps:
                time.sleep(dt)
        self.arm_hold = final_pose

    def send_velocity(self, vx: float, vy: float, omega: float) -> None:
        if self.dry_run or not self.connected:
            return
        action = {
            **self.arm_hold,
            "x.vel": float(vx),
            "y.vel": float(vy),
            "theta.vel": float(omega),
        }
        self.robot.send_action(action)

    def stop_and_disconnect(self) -> None:
        if self.robot is None:
            return
        try:
            if self.robot.is_connected:
                self.robot.stop_base()
        except Exception as exc:
            print(f"[FOLLOW] stop_base error: {exc}", flush=True)
        try:
            if self.robot.is_connected:
                self.robot.disconnect()
        except Exception as exc:
            print(f"[FOLLOW] disconnect error: {exc}", flush=True)
        self.robot = None
        self.arm_hold = {}


def send_esp_tts(text: str, host: str = "127.0.0.1", port: int = 5007) -> None:
    text = (text or "").strip()
    if not text:
        return
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.sendto(text.encode("utf-8"), (host, port))
    except OSError:
        pass
    finally:
        sock.close()


_PROC_BUSY_CACHE: tuple[float, bool] = (0.0, False)


def _is_gamepad_running() -> bool:
    """检查手柄/主臂/YOLO抓取进程是否正在占用底盘串口（带 0.5s TTL 缓存）。"""
    global _PROC_BUSY_CACHE
    now = time.monotonic()
    if now - _PROC_BUSY_CACHE[0] < 0.5:
        return _PROC_BUSY_CACHE[1]
    proc_root = Path("/proc")
    if not proc_root.is_dir():
        _PROC_BUSY_CACHE = (now, False)
        return False
    busy_scripts = ("so101_lekiwi_gamepad.py", "atlas_leader_host.py", "atlas_yolo_grasp.py")
    busy = False
    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            cmdline = (entry / "cmdline").read_text(errors="ignore")
        except OSError:
            continue
        if any(name in cmdline for name in busy_scripts):
            busy = True
            break
    _PROC_BUSY_CACHE = (now, busy)
    return busy


def _is_bus_busy(
    work_dir: Path,
    *,
    vla_cache: Optional[_MtimeJsonCache] = None,
    arm_cache: Optional[_MtimeJsonCache] = None,
    should_abort: Optional[Callable[[], bool]] = None,
) -> str | None:
    """检查其他控制进程或常驻任务是否正在使用串口；等待短时机械臂动作完成（可被立即中断）。"""
    if _is_gamepad_running():
        return "请先关闭手柄或主臂遥控"
    vla_st = vla_cache.read() if vla_cache is not None else read_json(work_dir / "vla_status.json", {})
    if isinstance(vla_st, dict) and vla_st.get("state") == "running":
        return "正在执行抓取任务"
    deadline = time.monotonic() + 1.5
    while time.monotonic() < deadline:
        if should_abort is not None and should_abort():
            return "已取消"
        arm_st = arm_cache.read() if arm_cache is not None else read_json(work_dir / "arm_status.json", {})
        if not isinstance(arm_st, dict) or arm_st.get("state") != "moving":
            break
        time.sleep(0.03)
    return None


def _resolve_camera_index(role: str, requested: int = -1) -> int:
    if requested >= 0:
        return requested
    try:
        from atlas_demo_recorder import resolve_camera_index

        return resolve_camera_index(role)
    except Exception:
        return 2 if role == "wrist" else 0


def _resolve_front_camera_index(requested: int) -> int:
    return _resolve_camera_index("front", requested)


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Atlas 无激光雷达纯视觉跟随（NPU 人体跟随 + 红点指引）")
    parser.add_argument("--mode", choices=("voice", "person", "laser"), default="voice", help="启动模式：voice=常驻等待语音指令, person=立即人体跟随, laser=立即红点跟随")
    parser.add_argument("--camera", type=int, default=-1, help="前视摄像头 V4L2 索引（默认 -1=按 USB VID:PID 自动识别）")
    parser.add_argument("--person-camera-role", choices=("wrist", "front"), default="wrist", help="人体跟随模式摄像头角色（默认 wrist 腕部摄像头）")
    parser.add_argument("--laser-camera-role", choices=("front", "wrist"), default="front", help="激光指引模式摄像头角色（默认 front 前视摄像头）")
    parser.add_argument("--person-camera", type=int, default=-1, help="人体跟随显式 V4L2 索引覆盖（默认 -1=按 role 自动识别）")
    parser.add_argument("--person-rotate", type=int, choices=(0, 90, 180, 270), default=0, help="人体跟随画面顺时针旋转角度")
    parser.add_argument("--follow-pose-file", default=str(DEFAULT_FOLLOW_POSE_PATH), help="人体跟随抬臂瞭望姿态 JSON 路径")
    parser.add_argument("--no-move-arm", action="store_true", help="进入人体跟随时不自动抬臂至 follow_pose")
    parser.add_argument("--record-follow-pose", action="store_true", help="连接机械臂读取当前姿态保存为 follow_pose.json 后退出")
    parser.add_argument("--model", default=str(DEFAULT_MODEL_PATH), help="YOLOv8n-pose OM 模型路径")
    parser.add_argument("--m1-vision-root", default=str(DEFAULT_M1_VISION_ROOT), help="m1_vision 源码目录")
    parser.add_argument("--port", default=None, help="LeKiwi 舵机串口（留空自动查找 CH343）")
    parser.add_argument("--id", default="my_awesome_kiwi", help="LeRobot 校准 ID")
    parser.add_argument("--voice-cmd", default=str(DEFAULT_VOICE_CMD_PATH), help="语音指令 JSON 路径")
    parser.add_argument("--status-out", default=str(DEFAULT_STATUS_PATH), help="状态输出 JSON 路径")
    parser.add_argument("--rate", type=float, default=15.0, help="视觉跟随控制频率 Hz")
    parser.add_argument("--target-h-ratio", type=float, default=0.72, help="目标人体框占画面高度比")
    parser.add_argument("--max-linear", type=float, default=0.30, help="最大前进线速度 m/s")
    parser.add_argument("--max-angular", type=float, default=65.0, help="最大转向角速度 deg/s")
    parser.add_argument("--forward-angle-deg", type=float, default=120.0, help="机械臂/相机正前方相对底盘 +x 轴的逆时针夹角（度）；默认 120 对齐三轮 120° 对称")
    parser.add_argument("--aux-front-camera", action=argparse.BooleanOptionalAction, default=True, help="人体跟随时同时打开底部前视相机作辅助参考与遮挡兜底")
    parser.add_argument("--keep-npu-warm", action=argparse.BooleanOptionalAction, default=True, help="空闲时保持人体检测 NPU 模型常驻以加速启动，VLA 启动时自动释放")
    parser.add_argument("--no-search", action="store_true", help="目标丢失时不原地慢转寻找")
    parser.add_argument("--dry-run", action="store_true", help="仅运行相机与 NPU 检测并打印速度，不连接底盘电机")
    parser.add_argument("--max-frames", type=int, default=0, help=">0 时运行指定帧数后退出（便于测试）")
    args = parser.parse_args(argv)

    if args.record_follow_pose:
        rec_driver = LeKiwiBaseDriver(port=args.port, robot_id=args.id, dry_run=args.dry_run)
        rec_driver.connect()
        try:
            pose = rec_driver.read_arm_pose()
            if not pose:
                raise RuntimeError("未能读取到机械臂关节位置")
            save_follow_pose(args.follow_pose_file, pose, rotate=args.person_rotate)
            print(f"[FOLLOW] Saved follow_pose to {args.follow_pose_file} (rotate={args.person_rotate}): {pose}", flush=True)
        finally:
            rec_driver.stop_and_disconnect()
        return

    cfg = FollowConfig(
        target_h_ratio=args.target_h_ratio,
        max_linear_fwd=args.max_linear,
        max_angular=args.max_angular,
        enable_search=not args.no_search,
    )
    initial_mode = "idle" if args.mode == "voice" else args.mode
    controller = FollowController(cfg, initial_mode=initial_mode)
    driver = LeKiwiBaseDriver(port=args.port, robot_id=args.id, dry_run=args.dry_run)

    voice_cmd_path = Path(args.voice_cmd)
    status_path = Path(args.status_out)
    voice_cache = _MtimeJsonCache(voice_cmd_path, {})
    vla_cache = _MtimeJsonCache(voice_cmd_path.parent / "vla_status.json", {})
    arm_cache = _MtimeJsonCache(voice_cmd_path.parent / "arm_status.json", {})
    last_cmd_ts = float(voice_cache.read().get("timestamp", 0.0))

    detector: Optional[NpuPoseDetector] = None
    capture = None
    capture_role: Optional[str] = None
    current_primary_idx: int = -1
    aux_capture = None
    front_err_bias = 0.0
    primary_fail_count = 0
    primary_lost_since: Optional[float] = None
    last_primary_reopen = 0.0
    aux_fail_count = 0
    last_aux_reopen = 0.0
    arm_in_follow_pose = False
    pose_rotate: Optional[int] = None
    running = True

    def _handle_stop(*_):
        nonlocal running
        running = False

    signal.signal(signal.SIGTERM, _handle_stop)
    signal.signal(signal.SIGINT, _handle_stop)

    def _safe_send_velocity(vx_b: float, vy_b: float, omega_b: float) -> None:
        try:
            driver.send_velocity(vx_b, vy_b, omega_b)
        except Exception as exc:
            print(f"[FOLLOW] send_velocity error: {exc}", flush=True)

    def _try_open_aux_front(primary_idx: int) -> None:
        nonlocal aux_capture, aux_fail_count
        if aux_capture is not None:
            return
        front_idx = _resolve_camera_index("front", -1)
        if front_idx != primary_idx:
            acap = open_camera(front_idx, width=640, height=480, fps=10)
            if acap.isOpened():
                aux_capture = acap
                aux_fail_count = 0
                print(f"[FOLLOW] Aux front camera /dev/video{front_idx} opened", flush=True)
            else:
                acap.release()
                print(f"[FOLLOW] Aux front camera /dev/video{front_idx} unavailable; using wrist only", flush=True)

    def _poll_voice_switch() -> bool:
        nonlocal last_cmd_ts
        if args.mode != "voice":
            return False
        rec = voice_cache.read()
        if not isinstance(rec, dict):
            return False
        ts = float(rec.get("timestamp", 0.0))
        if ts <= last_cmd_ts:
            return False
        last_cmd_ts = ts
        prev_mode = controller.mode
        controller.apply_voice_command(rec)
        if controller.mode != prev_mode:
            print(f"[FOLLOW] Voice switch: {prev_mode} -> {controller.mode} (task={rec.get('task_id')})", flush=True)
            if controller.mode == "idle":
                _release_hw(release_npu=not args.keep_npu_warm)
                write_json(status_path, {"mode": "idle", "active": False, "vx": 0.0, "omega": 0.0, "error": None})
            return True
        return False

    def _release_hw(release_npu: bool = True):
        nonlocal capture, capture_role, current_primary_idx, aux_capture, front_err_bias
        nonlocal primary_fail_count, primary_lost_since, last_primary_reopen, aux_fail_count, last_aux_reopen
        nonlocal detector, arm_in_follow_pose, pose_rotate
        driver.stop_and_disconnect()
        if aux_capture is not None:
            aux_capture.release()
            aux_capture = None
        front_err_bias = 0.0
        aux_fail_count = 0
        last_aux_reopen = 0.0
        if capture is not None:
            capture.release()
            capture = None
        capture_role = None
        current_primary_idx = -1
        primary_fail_count = 0
        primary_lost_since = None
        last_primary_reopen = 0.0
        arm_in_follow_pose = False
        pose_rotate = None
        if release_npu and detector is not None:
            t_rel = time.monotonic()
            detector.close()
            detector = None
            print(f"[FOLLOW] NPU detector released in {(time.monotonic() - t_rel)*1000:.0f} ms", flush=True)

    def _ensure_hw(mode: str) -> bool:
        nonlocal capture, capture_role, current_primary_idx, aux_capture, detector, arm_in_follow_pose, pose_rotate
        nonlocal primary_fail_count, primary_lost_since, last_aux_reopen
        need_npu = mode == "person"
        desired_role = args.person_camera_role if mode == "person" else args.laser_camera_role
        explicit_idx = (args.person_camera if args.person_camera >= 0 else args.camera) if mode == "person" else args.camera

        if not args.dry_run and not driver.connected:
            busy_reason = _is_bus_busy(
                voice_cmd_path.parent,
                vla_cache=vla_cache,
                arm_cache=arm_cache,
                should_abort=lambda: (not running) or (_poll_voice_switch() and controller.mode == "idle"),
            )
            if busy_reason:
                print(f"[FOLLOW] Servo bus busy ({busy_reason}); cannot claim servo bus", flush=True)
                if busy_reason != "已取消":
                    send_esp_tts(busy_reason)
                return False
            driver.connect()
            print(f"[FOLLOW] LeKiwi connected (id={args.id})", flush=True)

        if mode == "person" and not args.no_move_arm and not arm_in_follow_pose:
            loaded_pose, loaded_rot = load_follow_pose(args.follow_pose_file)
            pose_rotate = loaded_rot
            if loaded_pose:
                driver.move_arm_to_pose(loaded_pose, duration_s=0.7)
                print(f"[FOLLOW] Arm moved to follow_pose ({args.follow_pose_file})", flush=True)
            else:
                print("[FOLLOW] No follow_pose.json found; holding current arm pose", flush=True)
            arm_in_follow_pose = True
        elif mode != "person":
            arm_in_follow_pose = False
            pose_rotate = None

        if capture is not None and capture_role != desired_role:
            capture.release()
            capture = None
            capture_role = None
            current_primary_idx = -1

        if capture is None:
            cam_idx = _resolve_camera_index(desired_role, explicit_idx)
            cam_fps = 10 if desired_role == "wrist" else 15
            cap = open_camera(cam_idx, width=cfg.frame_width, height=cfg.frame_height, fps=cam_fps)
            if not cap.isOpened():
                cap.release()
                raise RuntimeError(f"无法打开 {desired_role} 摄像头 /dev/video{cam_idx}")
            capture = cap
            capture_role = desired_role
            current_primary_idx = cam_idx
            primary_fail_count = 0
            primary_lost_since = None
            print(f"[FOLLOW] Camera role={desired_role} /dev/video{cam_idx} opened", flush=True)
            if mode == "person" and args.aux_front_camera and desired_role == "wrist" and aux_capture is None:
                try:
                    _try_open_aux_front(cam_idx)
                    last_aux_reopen = time.monotonic()
                except Exception as exc:
                    print(f"[FOLLOW] Aux front camera skipped: {exc}", flush=True)
        if need_npu and detector is None:
            detector = NpuPoseDetector(Path(args.model), Path(args.m1_vision_root))
            print(f"[FOLLOW] NPU YOLOv8n-pose ready: {args.model}", flush=True)
        return True

    period = 1.0 / max(args.rate, 1.0)
    fwd_rad = math.radians(args.forward_angle_deg)
    fwd_cos = math.cos(fwd_rad)
    fwd_sin = math.sin(fwd_rad)
    frames_done = 0
    last_log = 0.0
    print(f"[FOLLOW] Service ready (mode={args.mode}, dry_run={args.dry_run})", flush=True)
    print(f"[FOLLOW] Forward axis angle: {args.forward_angle_deg:.1f} deg (cos={fwd_cos:+.2f}, sin={fwd_sin:+.2f})", flush=True)
    if args.mode == "voice" and args.keep_npu_warm and not args.dry_run:
        vla_st = vla_cache.read()
        if not (isinstance(vla_st, dict) and vla_st.get("state") in ("running", "loading")):
            try:
                t_w = time.monotonic()
                detector = NpuPoseDetector(Path(args.model), Path(args.m1_vision_root))
                print(
                    f"[FOLLOW] Warm NPU YOLOv8n-pose ready in {(time.monotonic() - t_w)*1000:.0f} ms: {args.model}",
                    flush=True,
                )
            except Exception as exc:
                print(f"[FOLLOW] Warm NPU preload skipped: {exc}", flush=True)
    write_json(status_path, {"mode": controller.mode, "active": False, "vx": 0.0, "omega": 0.0, "error": None})

    try:
        while running:
            t0 = time.monotonic()
            # 1. 轮询语音指令（mtime 缓存，零无谓磁盘读）
            _poll_voice_switch()

            if controller.mode == "idle":
                if detector is not None:
                    vla_st = vla_cache.read()
                    if isinstance(vla_st, dict) and vla_st.get("state") in ("running", "loading"):
                        detector.close()
                        detector = None
                        print("[FOLLOW] Released warm NPU detector for VLA", flush=True)
                time.sleep(0.03)
                continue

            # 2. 按需打开硬件与 NPU（恢复期内跳过 _ensure_hw 以便执行自动重连）
            if primary_lost_since is None:
                try:
                    if not _ensure_hw(controller.mode):
                        controller.mode = "idle"
                        _release_hw()
                        continue
                except Exception as exc:
                    print(f"[FOLLOW] Hardware init error: {exc}", flush=True)
                    send_esp_tts("视觉跟随启动失败")
                    write_json(status_path, {"mode": "idle", "active": False, "vx": 0.0, "omega": 0.0, "error": str(exc)})
                    controller.mode = "idle"
                    _release_hw()
                    if args.mode != "voice":
                        break
                    continue

            # 3. 读帧 + 推理 + 控制（支持 USB 闪断/重新枚举自动重连）
            if capture is not None:
                ok, frame = capture.read()
            else:
                ok, frame = False, None

            if not ok or frame is None:
                _safe_send_velocity(0.0, 0.0, 0.0)
                primary_fail_count += 1
                if capture is None or primary_fail_count >= 5:
                    now_rec = time.monotonic()
                    if primary_lost_since is None:
                        primary_lost_since = now_rec
                    desired_role = args.person_camera_role if controller.mode == "person" else args.laser_camera_role
                    explicit_idx = (
                        (args.person_camera if args.person_camera >= 0 else args.camera)
                        if controller.mode == "person"
                        else args.camera
                    )
                    if capture is not None:
                        print(f"[FOLLOW] Primary camera ({capture_role or desired_role}) read failed; reopening...", flush=True)
                        capture.release()
                        capture = None
                        primary_fail_count = 0
                        if aux_capture is not None and aux_fail_count >= 2:
                            aux_capture.release()
                            aux_capture = None
                            aux_fail_count = 0
                    if now_rec - last_primary_reopen >= 1.0:
                        last_primary_reopen = now_rec
                        reopened = False
                        try:
                            cam_idx = _resolve_camera_index(desired_role, explicit_idx)
                            cam_fps = 10 if desired_role == "wrist" else 15
                            cap = open_camera(cam_idx, width=cfg.frame_width, height=cfg.frame_height, fps=cam_fps)
                            if cap.isOpened():
                                capture = cap
                                capture_role = desired_role
                                current_primary_idx = cam_idx
                                primary_fail_count = 0
                                primary_lost_since = None
                                last_aux_reopen = 0.0
                                reopened = True
                                print(f"[FOLLOW] Primary camera ({desired_role}) recovered on /dev/video{cam_idx}", flush=True)
                            else:
                                cap.release()
                        except Exception as exc:
                            print(f"[FOLLOW] Primary camera reopen failed: {exc}", flush=True)
                        if not reopened and primary_lost_since is not None and (now_rec - primary_lost_since) >= 8.0:
                            err_msg = f"Primary camera ({desired_role}) lost for >8s"
                            print(f"[FOLLOW] {err_msg}; stopping follow", flush=True)
                            send_esp_tts("摄像头断开，跟随已停止")
                            write_json(status_path, {"mode": "idle", "active": False, "vx": 0.0, "omega": 0.0, "error": err_msg})
                            controller.mode = "idle"
                            _release_hw()
                            if args.mode != "voice":
                                break
                time.sleep(0.05)
                continue

            primary_fail_count = 0
            primary_lost_since = None

            now = time.monotonic()
            target_found = False
            alert = None
            log_extra = ""
            if controller.mode == "person":
                rot = pose_rotate if pose_rotate is not None else args.person_rotate
                if rot != 0:
                    frame = rotate_frame(frame, rot)
                cfg.frame_height, cfg.frame_width = frame.shape[:2]
                dets = detector.detect(frame)
                aux_dets: list[PersonBox] = []
                if aux_capture is not None:
                    ok_f, frame_f = aux_capture.read()
                    if ok_f and frame_f is not None:
                        aux_fail_count = 0
                        if frame_f.shape[:2] != frame.shape[:2]:
                            frame_f = cv2.resize(frame_f, (cfg.frame_width, cfg.frame_height))
                        aux_dets = detector.detect(frame_f)
                    else:
                        aux_fail_count += 1
                        if aux_fail_count >= 5:
                            print("[FOLLOW] Aux front camera read failed; will auto-reopen", flush=True)
                            aux_capture.release()
                            aux_capture = None
                            aux_fail_count = 0
                            last_aux_reopen = time.monotonic()
                elif args.aux_front_camera and capture_role == "wrist" and (time.monotonic() - last_aux_reopen) >= 2.5:
                    last_aux_reopen = time.monotonic()
                    try:
                        _try_open_aux_front(current_primary_idx)
                    except Exception as exc:
                        print(f"[FOLLOW] Aux front camera reopen skipped: {exc}", flush=True)
                cam_src = "wrist" if dets else "none"
                if aux_capture is not None:
                    dets, front_err_bias, cam_src = fuse_person_detections(
                        dets,
                        aux_dets,
                        cfg.frame_width,
                        cfg.frame_height,
                        front_err_bias=front_err_bias,
                        prev_target=controller.prev_target,
                    )
                vx, omega, locked, alert = controller.step_person(dets, now)
                target_found = locked is not None
                if locked is not None:
                    half_w = 0.5 * cfg.frame_width
                    err_x = (half_w - locked.cx) / max(half_w, 1.0)
                    h_ratio = locked.height / max(cfg.frame_height, 1.0)
                    log_extra = f" cam={cam_src} bias={front_err_bias:+.2f} err_x={err_x:+.2f} h={h_ratio:.2f}"
                else:
                    log_extra = f" cam={cam_src} bias={front_err_bias:+.2f}"
            else:
                cfg.frame_height, cfg.frame_width = frame.shape[:2]
                spot = detect_laser_spot(frame)
                vx, omega, locked_spot, alert = controller.step_laser(spot, now)
                target_found = locked_spot is not None

            _safe_send_velocity(vx * fwd_cos, vx * fwd_sin, omega)
            if alert:
                send_esp_tts(alert)

            frames_done += 1
            if now - last_log >= 0.5:
                dt_ms = (time.monotonic() - t0) * 1000.0
                print(
                    f"[FOLLOW] mode={controller.mode} found={target_found}"
                    f"{log_extra} vx={vx:+.3f} m/s omega={omega:+.1f} deg/s ({dt_ms:.1f} ms)",
                    flush=True,
                )
                write_json(
                    status_path,
                    {
                        "mode": controller.mode,
                        "active": True,
                        "camera_role": capture_role,
                        "target_found": target_found,
                        "vx": round(vx, 4),
                        "omega": round(omega, 2),
                        "target_h_ratio": round(cfg.target_h_ratio, 3),
                        "frame_ms": round(dt_ms, 1),
                        "error": None,
                    },
                )
                last_log = now

            if args.max_frames > 0 and frames_done >= args.max_frames:
                break

            sleep_for = period - (time.monotonic() - t0)
            if sleep_for > 0:
                time.sleep(sleep_for)
    finally:
        _release_hw()
        if detector is not None:
            detector.close()
        write_json(status_path, {"mode": "idle", "active": False, "vx": 0.0, "omega": 0.0, "error": None})
        print("[FOLLOW] Stopped cleanly", flush=True)


if __name__ == "__main__":
    main()
