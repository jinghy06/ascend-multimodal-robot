import errno
import inspect
import json
import os
import shutil
import socket
import sys
import threading
import time
import traceback
from pathlib import Path


def _is_voice_bridge_running():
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
        if "atlas_voice_bridge.py" in cmdline:
            return True
    return False


def _notify_tts(text, port):
    if not port or port <= 0 or not text:
        return
    if _is_voice_bridge_running():
        return
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.sendto(str(text).encode("utf-8"), ("127.0.0.1", int(port)))
    except OSError:
        pass
    finally:
        sock.close()

import cv2

DEFAULT_RECORD_SHAPE = (360, 480, 3)  # H, W, C
_FAST_PNG_PATCHED = False


def _enable_fast_png_writer():
    """Patch LeRobot's temp PNG writer to use compress_level=0 so 10 fps never backlogs."""
    global _FAST_PNG_PATCHED
    if _FAST_PNG_PATCHED:
        return
    try:
        from lerobot.datasets import image_writer as _iw

        orig_convert = getattr(_iw, "image_array_to_pil_image", None)
        orig_write = getattr(_iw, "write_image", None)
        if orig_write is None:
            _FAST_PNG_PATCHED = True
            return

        def _fast_write_image(image, fpath):
            try:
                if orig_convert is not None and not hasattr(image, "save"):
                    img = orig_convert(image)
                else:
                    img = image
                if str(fpath).lower().endswith(".png"):
                    img.save(fpath, compress_level=0)
                else:
                    img.save(fpath)
            except Exception as exc:
                print(f"Error writing image {fpath}: {exc}")

        _iw.write_image = _fast_write_image
        _FAST_PNG_PATCHED = True
    except Exception:
        pass


def _load_lerobot_dataset_api():
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.datasets.utils import build_dataset_frame, hw_to_dataset_features

    _enable_fast_png_writer()
    return LeRobotDataset, build_dataset_frame, hw_to_dataset_features


def read_json(path, default):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return default


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


_ADD_FRAME_ACCEPTS_TASK: dict[type, bool] = {}


def add_dataset_frame(dataset, frame, task, timestamp):
    ds_type = type(dataset)
    accepts_task = _ADD_FRAME_ACCEPTS_TASK.get(ds_type)
    if accepts_task is None:
        accepts_task = "task" in inspect.signature(dataset.add_frame).parameters
        _ADD_FRAME_ACCEPTS_TASK[ds_type] = accepts_task
    if accepts_task:
        dataset.add_frame(frame, task=task, timestamp=timestamp)
    else:
        frame["task"] = task
        frame["timestamp"] = timestamp
        dataset.add_frame(frame)


def is_valid_episode_dir(path):
    """Return True only when an episode directory has saved frames in meta/info.json."""
    info_path = Path(path) / "meta" / "info.json"
    if not info_path.is_file():
        return False
    info = read_json(info_path, None)
    if not isinstance(info, dict):
        return False
    return int(info.get("total_episodes") or 0) > 0 and int(info.get("total_frames") or 0) > 0


# 1e45:0209 exposes 7 isochronous altsettings; with uvcvideo quirks=0x80
# (UVC_QUIRK_FIX_BANDWIDTH), YUYV 640x480@10fps uses altsetting 3 (1024 B/uframe)
# so it coexists on the same USB 2.0 hub with 4c4a:4a55 (fixed 3069 B/uframe).
YUYV_BANDWIDTH_FIX_USB_IDS = frozenset({("1e45", "0209")})
CAMERA_USB_IDS = {
    "front": ("4c4a", "4a55"),
    "wrist": ("1e45", "0209"),
}
DEFAULT_CAMERA_INDICES = {"front": 0, "wrist": 2}


def resolve_camera_index(
    name,
    sysfs_root="/sys/class/video4linux",
    camera_usb_ids=None,
    defaults=None,
):
    """Resolve /dev/videoN index by USB VID:PID so USB node drift never breaks capture."""
    usb_map = camera_usb_ids or CAMERA_USB_IDS
    fallback_map = defaults or DEFAULT_CAMERA_INDICES
    target_usb = usb_map.get(name)
    root = Path(sysfs_root)
    if target_usb is not None and root.is_dir():
        candidates = []
        for entry in root.iterdir():
            if entry.name.startswith("video") and entry.name[5:].isdigit():
                candidates.append((int(entry.name[5:]), entry))
        first_match = None
        for idx, entry in sorted(candidates, key=lambda item: item[0]):
            if detect_usb_vid_pid(idx, sysfs_root=sysfs_root) != target_usb:
                continue
            index_file = entry / "index"
            dev_idx = index_file.read_text(encoding="utf-8", errors="ignore").strip() if index_file.is_file() else ""
            if dev_idx == "0":
                return idx
            if first_match is None:
                first_match = idx
        if first_match is not None:
            return first_match
        fallback_idx = fallback_map.get(name, 0)
        owner = detect_usb_vid_pid(fallback_idx, sysfs_root=sysfs_root)
        if owner is not None and owner != target_usb:
            raise RuntimeError(
                f"Camera {name} ({target_usb[0]}:{target_usb[1]}) not found; "
                f"video{fallback_idx} belongs to {owner[0]}:{owner[1]}"
            )
    return fallback_map.get(name, 0)


def find_usb_device_sysfs(index, sysfs_root="/sys/class/video4linux"):
    device_path = Path(sysfs_root) / f"video{index}" / "device"
    if not device_path.exists():
        return None
    current = device_path.resolve()
    for _ in range(4):
        vid_path = current / "idVendor"
        pid_path = current / "idProduct"
        if vid_path.is_file() and pid_path.is_file():
            return current
        if current.parent == current:
            break
        current = current.parent
    return None


def detect_usb_vid_pid(index, sysfs_root="/sys/class/video4linux"):
    usb_dir = find_usb_device_sysfs(index, sysfs_root=sysfs_root)
    if usb_dir is None:
        return None
    return (
        (usb_dir / "idVendor").read_text().strip().lower(),
        (usb_dir / "idProduct").read_text().strip().lower(),
    )


def reset_usb_camera(name, sysfs_root="/sys/class/video4linux", camera_usb_ids=None):
    """Best-effort Linux USB reset (USBDEVFS_RESET ioctl, fallback to sysfs authorized toggle)."""
    if not sys.platform.startswith("linux"):
        return False
    usb_map = camera_usb_ids or CAMERA_USB_IDS
    target_usb = usb_map.get(name)
    try:
        idx = resolve_camera_index(name, sysfs_root=sysfs_root, camera_usb_ids=usb_map)
    except RuntimeError:
        return False
    usb_dir = find_usb_device_sysfs(idx, sysfs_root=sysfs_root)
    if usb_dir is None:
        return False
    if target_usb is not None:
        try:
            vid = (usb_dir / "idVendor").read_text().strip().lower()
            pid = (usb_dir / "idProduct").read_text().strip().lower()
            if (vid, pid) != target_usb:
                return False
        except OSError:
            return False

    def _wait_reappear(timeout=3.0):
        deadline = time.monotonic() + timeout
        root = Path(sysfs_root)
        while time.monotonic() < deadline:
            if target_usb is None:
                return True
            if root.is_dir():
                for entry in root.iterdir():
                    if entry.name.startswith("video") and entry.name[5:].isdigit():
                        v_idx = int(entry.name[5:])
                        if detect_usb_vid_pid(v_idx, sysfs_root=sysfs_root) == target_usb:
                            return True
            time.sleep(0.2)
        return False

    try:
        bus_num = int((usb_dir / "busnum").read_text().strip())
        dev_num = int((usb_dir / "devnum").read_text().strip())
        dev_node = f"/dev/bus/usb/{bus_num:03d}/{dev_num:03d}"
        import fcntl

        fd = os.open(dev_node, os.O_WRONLY)
        try:
            fcntl.ioctl(fd, 21780, 0)  # USBDEVFS_RESET
        finally:
            os.close(fd)
        return _wait_reappear(3.0)
    except OSError as exc:
        if exc.errno == errno.ENODEV:
            return _wait_reappear(3.0)

    auth_file = usb_dir / "authorized"
    if auth_file.is_file():
        try:
            auth_file.write_text("0", encoding="utf-8")
            time.sleep(0.5)
            auth_file.write_text("1", encoding="utf-8")
            return _wait_reappear(3.0)
        except OSError:
            return False
    return False


def preferred_camera_fourcc(index, usb_id=None):
    if usb_id is None:
        usb_id = detect_usb_vid_pid(index)
    if usb_id in YUYV_BANDWIDTH_FIX_USB_IDS:
        return "YUYV"
    return "MJPG"


def open_v4l2_camera(index, width=640, height=480, fps=10, fourcc=None):
    capture = cv2.VideoCapture(index, cv2.CAP_V4L2)
    codec = fourcc or preferred_camera_fourcc(index)
    capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*codec))
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    capture.set(cv2.CAP_PROP_FPS, fps)
    capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return capture


class AsyncCameraGrabber:
    """Background reader thread keeping the latest RGB frame without blocking teleop."""

    def __init__(
        self,
        name,
        capture,
        max_consecutive_failures=10,
        preview_dir=None,
        preview_interval=0.1,
        target_size=None,
        reopen_factory=None,
        usb_reset_fn=None,
        max_recoveries=1,
    ):
        self.name = name
        self.capture = capture
        self.max_consecutive_failures = max_consecutive_failures
        self.preview_dir = Path(preview_dir) if preview_dir is not None else None
        self.preview_interval = float(preview_interval)
        self.target_size = tuple(int(v) for v in target_size) if target_size is not None else None
        self.reopen_factory = reopen_factory
        self.usb_reset_fn = usb_reset_fn
        self.max_recoveries = int(max_recoveries)
        self._last_preview = 0.0
        if self.preview_dir is not None:
            self.preview_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._frame = None
        self._error = None
        self._running = True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def is_healthy(self):
        return (
            self._running
            and self._error is None
            and self._thread is not None
            and self._thread.is_alive()
        )

    def _maybe_write_preview(self, bgr, now):
        if self.preview_dir is None or (now - self._last_preview) < self.preview_interval:
            return
        self._last_preview = now
        try:
            thumb = cv2.resize(bgr, (320, 240))
            ok, encoded = cv2.imencode(".jpg", thumb, [int(cv2.IMWRITE_JPEG_QUALITY), 65])
            if ok:
                target = self.preview_dir / f"{self.name}.jpg"
                tmp = self.preview_dir / f".{self.name}.jpg.tmp"
                tmp.write_bytes(encoded.tobytes())
                tmp.replace(target)
        except Exception:
            pass

    def _try_recover(self, cap):
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass
        print(f"[CAMERA] {self.name} stalled/failed; attempting USB reset & reopen", flush=True)
        if self.usb_reset_fn is not None:
            try:
                self.usb_reset_fn()
            except Exception as exc:
                print(f"[CAMERA] {self.name} USB reset error: {exc}", flush=True)
            time.sleep(0.3)
        new_cap = self.reopen_factory()
        with self._cond:
            self.capture = new_cap
        return new_cap

    def _run(self):
        failures = 0
        recoveries = 0
        cap = self.capture
        try:
            while self._running:
                t0 = time.monotonic()
                try:
                    ok, bgr = cap.read() if cap is not None else (False, None)
                except Exception as exc:
                    if self.reopen_factory is not None and recoveries < self.max_recoveries and self._running:
                        recoveries += 1
                        failures = 0
                        try:
                            cap = self._try_recover(cap)
                            continue
                        except Exception as rec_exc:
                            exc = rec_exc
                    with self._cond:
                        self._error = exc
                        self._cond.notify_all()
                    break
                if ok and bgr is not None:
                    self._maybe_write_preview(bgr, t0)
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    if self.target_size is not None and (rgb.shape[1], rgb.shape[0]) != self.target_size:
                        rgb = cv2.resize(rgb, self.target_size, interpolation=cv2.INTER_AREA)
                    failures = 0
                    with self._cond:
                        self._frame = rgb
                        self._error = None
                        self._cond.notify_all()
                else:
                    failures += 1
                    slow_stall = (time.monotonic() - t0) >= 2.0
                    if (
                        self.reopen_factory is not None
                        and (slow_stall or failures >= self.max_consecutive_failures)
                        and recoveries < self.max_recoveries
                        and self._running
                    ):
                        recoveries += 1
                        failures = 0
                        try:
                            cap = self._try_recover(cap)
                            continue
                        except Exception as exc:
                            with self._cond:
                                self._error = exc
                                self._cond.notify_all()
                            break
                    if failures >= self.max_consecutive_failures:
                        with self._cond:
                            self._error = RuntimeError(f"Camera {self.name} returned no frame after retries")
                            self._cond.notify_all()
                        break
                if time.monotonic() - t0 < 0.002:
                    time.sleep(0.005)
        finally:
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass
            with self._cond:
                self.capture = None

    def latest(self, timeout=2.0):
        deadline = time.monotonic() + timeout
        with self._cond:
            while self._frame is None and self._error is None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise RuntimeError(f"Camera {self.name} timed out waiting for frame")
                self._cond.wait(timeout=remaining)
            if self._error is not None:
                raise self._error
            return self._frame

    def release(self):
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            thread_alive = self._thread.is_alive()
            if not thread_alive:
                self._thread = None
        else:
            thread_alive = False
        if not thread_alive and self.capture is not None:
            try:
                self.capture.release()
            except Exception:
                pass
            self.capture = None


class EpisodeRecorder:
    def __init__(
        self,
        robot,
        command_path,
        status_path,
        fps=10,
        dataset_factory=None,
        capture_factory=None,
        capture_names=("front", "wrist"),
        preview_dir=None,
        image_shape=DEFAULT_RECORD_SHAPE,
        async_save=False,
        tts_udp_port=0,
    ):
        self.robot = robot
        self.command_path = Path(command_path)
        self.status_path = Path(status_path)
        self.fps = fps
        self.capture_names = capture_names
        self.preview_dir = Path(preview_dir) if preview_dir is not None else None
        self.image_shape = tuple(int(v) for v in image_shape)
        self.async_save = bool(async_save)
        self.tts_udp_port = int(tts_udp_port or 0)
        self.dataset_factory = dataset_factory or (
            lambda **kwargs: _load_lerobot_dataset_api()[0].create(**kwargs)
        )
        self._uses_default_capture = capture_factory is None
        self.capture_factory = capture_factory or (lambda index: open_v4l2_camera(index, fps=self.fps))
        self.dataset = None
        self.captures = {}
        self.episode_id = None
        self.root = None
        self.task = None
        self.episode_started = 0.0
        self.frames = 0
        self.last_command_check = 0.0
        self.command = {"active": False}
        self.failed_episode_id = None
        self._last_record_time = 0.0
        self._last_status_write = 0.0
        self._save_lock = threading.Lock()
        self._save_thread = None
        self._saving = False

    @property
    def recording(self):
        return self.dataset is not None

    @property
    def saving(self):
        with self._save_lock:
            return self._saving

    def _refresh_command(self):
        now = time.monotonic()
        if now - self.last_command_check >= 0.1:
            self.command = read_json(self.command_path, {"active": False})
            self.last_command_check = now
        return now

    def wants_observation(self):
        now = self._refresh_command()
        if not self.recording:
            return bool(
                not self.saving
                and self.command.get("active")
                and self.failed_episode_id != self.command.get("episode_id")
            )
        if not self.command.get("active"):
            return False
        if self.frames == 0:
            return True
        return (now - self._last_record_time) >= (1.0 / self.fps) - 0.005

    def _write_status(self, status, error=None):
        self._last_status_write = time.monotonic()
        write_json(
            self.status_path,
            {
                "recording": self.recording,
                "status": status,
                "episode_id": self.episode_id,
                "root": str(self.root) if self.root else None,
                "frames": self.frames,
                "task": self.task,
                "error": error,
            },
        )

    def _ensure_captures(self):
        target_size = (self.image_shape[1], self.image_shape[0])
        for name in self.capture_names:
            existing = self.captures.get(name)
            if existing is not None and not existing.is_healthy():
                existing.release()
                self.captures.pop(name, None)
            if name not in self.captures:
                cam_index = resolve_camera_index(name)
                usb_reset = (lambda n=name: reset_usb_camera(n)) if self._uses_default_capture else None
                self.captures[name] = AsyncCameraGrabber(
                    name,
                    self.capture_factory(cam_index),
                    preview_dir=self.preview_dir,
                    target_size=target_size,
                    reopen_factory=lambda n=name: self.capture_factory(resolve_camera_index(n)),
                    usb_reset_fn=usb_reset,
                )

    def _release_captures(self):
        for capture in self.captures.values():
            capture.release()
        self.captures = {}

    def _release_broken_captures(self):
        for name in list(self.captures.keys()):
            grabber = self.captures[name]
            with grabber._cond:
                has_frame = grabber._frame is not None
                has_error = grabber._error is not None
            if not grabber.is_healthy() or has_error or not has_frame:
                grabber.release()
                self.captures.pop(name, None)

    def _start(self):
        _, _, hw_to_dataset_features = _load_lerobot_dataset_api()
        self.episode_id = self.command["episode_id"]
        self.root = Path(self.command["root"])
        self.task = self.command["task"]
        # Pre-verify both cameras produce valid frames before creating any episode folder on disk
        self._ensure_captures()
        self._read_images(timeout=12.0 if self._uses_default_capture else 2.0)
        image_features = hw_to_dataset_features(
            {name: self.image_shape for name in self.capture_names}, "observation"
        )
        self.features = {
            **hw_to_dataset_features(self.robot.action_features, "action"),
            **hw_to_dataset_features(self.robot.observation_features, "observation"),
            **image_features,
        }
        self.dataset = self.dataset_factory(
            repo_id=f"local/{self.episode_id}",
            root=self.root,
            fps=self.fps,
            features=self.features,
            robot_type="lekiwi",
            use_videos=True,
            image_writer_threads=2,
        )
        self.frames = 0
        self.episode_started = time.monotonic()
        self._last_record_time = 0.0
        self._write_status("recording")

    def _read_images(self, timeout=2.0):
        return {name: grabber.latest(timeout=timeout) for name, grabber in self.captures.items()}

    def _save(self):
        if not self.async_save:
            self._write_status("saving")
            self.dataset.save_episode()
            self.dataset = None
            self._write_status("saved")
            return

        ds = self.dataset
        ep_id = self.episode_id
        root = self.root
        frames = self.frames
        task = self.task
        # Detach immediately so 30 Hz teleop continues without pausing during AV1 encode
        self.dataset = None
        with self._save_lock:
            self._saving = True
        write_json(
            self.status_path,
            {
                "recording": False,
                "status": "saving",
                "episode_id": ep_id,
                "root": str(root) if root else None,
                "frames": frames,
                "task": task,
                "error": None,
            },
        )

        def _bg_save():
            try:
                ds.save_episode()
                with self._save_lock:
                    self._saving = False
                if not self.recording:
                    write_json(
                        self.status_path,
                        {
                            "recording": False,
                            "status": "saved",
                            "episode_id": ep_id,
                            "root": str(root) if root else None,
                            "frames": frames,
                            "task": task,
                            "error": None,
                        },
                    )
                if self.tts_udp_port > 0:
                    _notify_tts("示教已保存", self.tts_udp_port)
            except Exception as exc:
                traceback.print_exc()
                with self._save_lock:
                    self._saving = False
                if not self.recording:
                    write_json(
                        self.status_path,
                        {
                            "recording": False,
                            "status": "error",
                            "episode_id": ep_id,
                            "root": str(root) if root else None,
                            "frames": frames,
                            "task": task,
                            "error": str(exc),
                        },
                    )

        self._save_thread = threading.Thread(target=_bg_save, daemon=True)
        self._save_thread.start()

    def _discard(self):
        if self.dataset is not None:
            if hasattr(self.dataset, "stop_image_writer"):
                try:
                    self.dataset.stop_image_writer()
                except Exception:
                    pass
            if hasattr(self.dataset, "clear_episode_buffer"):
                try:
                    self.dataset.clear_episode_buffer()
                except Exception:
                    pass
        self.dataset = None
        if self.root is not None:
            shutil.rmtree(self.root, ignore_errors=True)
        self.frames = 0
        self._write_status("discarded")

    def record(self, observation, action):
        now = self._refresh_command()
        try:
            if (
                self.command.get("active")
                and not self.recording
                and not self.saving
                and self.failed_episode_id != self.command.get("episode_id")
            ):
                self._start()
            if self.recording and not self.command.get("active"):
                if self.command.get("discard"):
                    self._discard()
                else:
                    self._save()
                return
            if not self.recording:
                return
            if self.frames > 0 and (now - self._last_record_time) < (1.0 / self.fps) - 0.005:
                return
            obs_values = {
                **action,
                **observation,
                **self._read_images(),
            }
            act_values = dict(action)
            _, build_dataset_frame, _ = _load_lerobot_dataset_api()
            frame = build_dataset_frame(self.features, obs_values, "observation")
            frame.update(build_dataset_frame(self.features, act_values, "action"))
            add_dataset_frame(self.dataset, frame, self.task, self.frames / self.fps)
            self.frames += 1
            self._last_record_time = now
            if self.frames == 1 or (now - self._last_status_write) >= 0.5:
                self._write_status("recording")
        except Exception as exc:
            traceback.print_exc()
            self.failed_episode_id = self.episode_id
            self._release_broken_captures()
            if self.dataset is not None:
                if hasattr(self.dataset, "stop_image_writer"):
                    try:
                        self.dataset.stop_image_writer()
                    except Exception:
                        pass
                if hasattr(self.dataset, "clear_episode_buffer"):
                    try:
                        self.dataset.clear_episode_buffer()
                    except Exception:
                        pass
                self.dataset = None
            if (
                self.frames == 0
                and self.root is not None
                and self.root.exists()
                and not is_valid_episode_dir(self.root)
            ):
                shutil.rmtree(self.root, ignore_errors=True)
            if self.command.get("active") and self.command.get("episode_id") == self.episode_id:
                write_json(self.command_path, {"active": False})
                self.command = {"active": False}
            self._write_status("error", str(exc))

    def close(self):
        if self.recording:
            self._save()
        if self._save_thread is not None and self._save_thread.is_alive():
            self._save_thread.join(timeout=60.0)
        self._release_captures()


class DemoCommandManager:
    def __init__(self, gamepad_manager, directory):
        self.gamepad_manager = gamepad_manager
        self.directory = Path(directory)
        self.command_path = self.directory / "demo_command.json"
        self.status_path = self.directory / "demo_status.json"
        self._dir_cache: tuple[int, list[Path]] | None = None
        self._valid_cache: dict[Path, tuple[int, int, bool]] = {}

    def _valid_episode_dirs(self):
        demos_dir = self.directory / "demonstrations"
        try:
            dir_mtime_ns = demos_dir.stat().st_mtime_ns
        except OSError:
            self._dir_cache = None
            return []
        if self._dir_cache is not None and self._dir_cache[0] == dir_mtime_ns:
            candidates = self._dir_cache[1]
        else:
            candidates = sorted((item for item in demos_dir.iterdir() if item.is_dir()), key=lambda p: p.name)
            self._dir_cache = (dir_mtime_ns, candidates)

        valid = []
        for item in candidates:
            info_path = item / "meta" / "info.json"
            try:
                st = info_path.stat()
            except OSError:
                self._valid_cache.pop(item, None)
                continue
            cached = self._valid_cache.get(item)
            if cached is not None and cached[0] == st.st_mtime_ns and cached[1] == st.st_size:
                ok = cached[2]
            else:
                ok = is_valid_episode_dir(item)
                self._valid_cache[item] = (st.st_mtime_ns, st.st_size, ok)
            if ok:
                valid.append(item)
        return valid

    def _saved_episode_count(self):
        return len(self._valid_episode_dirs())

    def _reconcile_stale_recording(self, current):
        if not current.get("recording"):
            return current
        status_fn = getattr(self.gamepad_manager, "status", None)
        if not callable(status_fn):
            return current
        try:
            gp_status = status_fn()
        except Exception:
            return current
        if isinstance(gp_status, dict) and gp_status.get("running") is False:
            write_json(self.command_path, {"active": False})
            reconciled = {
                **current,
                "recording": False,
                "status": "idle",
            }
            write_json(self.status_path, reconciled)
            return reconciled
        return current

    def status(self):
        current = read_json(
            self.status_path,
            {"recording": False, "status": "idle", "episode_id": None, "root": None, "frames": 0},
        )
        current = self._reconcile_stale_recording(current)
        valid_dirs = self._valid_episode_dirs()
        current["saved_episodes"] = len(valid_dirs)
        current["last_episode_id"] = valid_dirs[-1].name if valid_dirs else None
        return current

    def _wait(self, predicate, timeout=20):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            status = self.status()
            if predicate(status):
                return status
            if status.get("status") == "error":
                raise RuntimeError(status.get("error") or "Demo recorder error")
            time.sleep(0.1)
        raise TimeoutError("Timed out waiting for demo recorder status")

    def start(self, task="pick up the orange"):
        task = (task or "").strip() or "pick up the orange"
        if self.status().get("recording"):
            return {"ok": True, "status": "already_recording", **self.status()}
        self.gamepad_manager.start()
        base_id = time.strftime("%Y%m%d_%H%M%S")
        episode_id = base_id
        root = self.directory / "demonstrations" / episode_id
        suffix = 1
        while root.exists():
            episode_id = f"{base_id}_{suffix:02d}"
            root = self.directory / "demonstrations" / episode_id
            suffix += 1
        write_json(
            self.status_path,
            {
                "recording": False,
                "status": "starting",
                "episode_id": episode_id,
                "root": str(root),
                "frames": 0,
                "task": task,
                "error": None,
            },
        )
        write_json(
            self.command_path,
            {"active": True, "episode_id": episode_id, "root": str(root), "task": task},
        )
        status = self._wait(lambda current: current.get("recording", False), timeout=20)
        return {"ok": True, "status": "recording", **status}

    def stop(self):
        if self.status().get("status") == "error":
            return {"ok": False, **self.status()}
        if not self.status().get("recording"):
            return {"ok": True, "status": "already_stopped", **self.status()}
        write_json(self.command_path, {"active": False})
        status = self._wait(lambda current: not current.get("recording", False), timeout=120)
        return {"ok": True, **status}

    def cancel(self):
        if not self.status().get("recording"):
            return {"ok": True, "status": "already_stopped", **self.status()}
        write_json(self.command_path, {"active": False, "discard": True})
        status = self._wait(lambda current: not current.get("recording", False), timeout=20)
        return {"ok": True, **status}

    def discard_last(self):
        current = self.status()
        if current.get("recording"):
            return self.cancel()
        valid_dirs = self._valid_episode_dirs()
        if not valid_dirs:
            return {
                "ok": False,
                "status": "empty",
                "error": "没有可丢弃的示教记录",
                "saved_episodes": 0,
                "last_episode_id": None,
            }
        target = valid_dirs[-1]
        shutil.rmtree(target, ignore_errors=True)
        remaining = self._valid_episode_dirs()
        payload = {
            "recording": False,
            "status": "discarded",
            "episode_id": target.name,
            "discarded_episode_id": target.name,
            "root": None,
            "frames": 0,
            "task": current.get("task"),
            "error": None,
        }
        write_json(self.status_path, payload)
        return {
            "ok": True,
            **payload,
            "saved_episodes": len(remaining),
            "last_episode_id": remaining[-1].name if remaining else None,
        }

    def prune_empty_dirs(self):
        demos_dir = self.directory / "demonstrations"
        if not demos_dir.is_dir():
            return []
        current = self.status()
        active_root = Path(current["root"]).resolve() if current.get("recording") and current.get("root") else None
        removed = []
        for item in sorted(demos_dir.iterdir()):
            if not item.is_dir():
                continue
            if active_root is not None and item.resolve() == active_root:
                continue
            if not is_valid_episode_dir(item):
                shutil.rmtree(item, ignore_errors=True)
                removed.append(item.name)
        return removed
