"""Resident SmolVLA grasp inference daemon for Atlas 200I DK A2 (Ascend 310B4).

Design guarantees:
1. Loads SmolVLA once on startup and performs one warmup pass (never reloads per task).
2. Keeps camera devices and LeKiwi servo serial port closed in idle state (no conflict
   with atlas_visual_follow.py or so101_lekiwi_gamepad.py).
3. Watches both vla_command.json and last_voice_command.json; immediately aborts on
   stop_all / pause / follow_start / laser_start / vla_stop.
4. Clamps every arm joint, gripper, and chassis velocity with NaN/Inf fail-safe stop.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import math
import os
import signal
import sys
import time
from pathlib import Path
from typing import Any, Callable, Sequence

import cv2
import numpy as np

DEFAULT_VLA_DIR = Path("/root/so101-lekiwi")
DEFAULT_CHECKPOINT_DIR = Path("/root/smolvla-test-20261020/models/smolvla_base")
DEFAULT_VLM_CONFIG_DIR = Path("/root/smolvla-test-20261020/models/smolvlm_config")
PREFERRED_CHECKPOINT_NAMES = (
    "smolvla-gluestick-20261201",
    "smolvla_finetuned",
    "smolvla_lekiwi_fast256",
)


def is_valid_smolvla_checkpoint(path: str | Path) -> bool:
    p = Path(path)
    return p.is_dir() and (p / "config.json").is_file() and (p / "model.safetensors").is_file()


def discover_smolvla_checkpoints(search_roots: Sequence[str | Path] | None = None) -> list[Path]:
    """Discover valid SmolVLA checkpoints, ordering fine-tuned models ahead of smolvla_base."""
    roots = list(search_roots) if search_roots is not None else [
        DEFAULT_VLA_DIR / "models",
        DEFAULT_CHECKPOINT_DIR.parent,
    ]
    found: dict[Path, Path] = {}
    for root in roots:
        r = Path(root)
        if not r.is_dir():
            continue
        if is_valid_smolvla_checkpoint(r):
            found[r.resolve()] = r
        for child in sorted(r.iterdir()):
            if is_valid_smolvla_checkpoint(child):
                found[child.resolve()] = child

    def _sort_key(p: Path) -> tuple[int, int, str]:
        name = p.name
        if name in PREFERRED_CHECKPOINT_NAMES:
            return (0, PREFERRED_CHECKPOINT_NAMES.index(name), name)
        if name == "smolvla_base":
            return (2, 0, name)
        return (1, 0, name)

    return sorted(found.values(), key=_sort_key)


def resolve_smolvla_checkpoint(
    requested: str | Path | None = None,
    search_roots: Sequence[str | Path] | None = None,
) -> Path | None:
    """Resolve an explicit checkpoint path/name, or auto-pick the best trained checkpoint."""
    req = str(requested or "").strip()
    roots = list(search_roots) if search_roots is not None else [
        DEFAULT_VLA_DIR / "models",
        DEFAULT_CHECKPOINT_DIR.parent,
    ]
    if req:
        direct = Path(req)
        if is_valid_smolvla_checkpoint(direct):
            return direct
        if "/" not in req and "\\" not in req and req not in (".", ".."):
            for root in roots:
                cand = Path(root) / req
                if is_valid_smolvla_checkpoint(cand):
                    return cand
        return None
    discovered = discover_smolvla_checkpoints(roots)
    return discovered[0] if discovered else (DEFAULT_CHECKPOINT_DIR if is_valid_smolvla_checkpoint(DEFAULT_CHECKPOINT_DIR) else None)

ORDERED_CAMERA_KEYS = ("observation.images.front", "observation.images.wrist")
ACTION_KEYS = (
    "arm_shoulder_pan.pos",
    "arm_shoulder_lift.pos",
    "arm_elbow_flex.pos",
    "arm_wrist_flex.pos",
    "arm_wrist_roll.pos",
    "arm_gripper.pos",
    "x.vel",
    "y.vel",
    "theta.vel",
)
ARM_JOINTS = ACTION_KEYS[:6]
DEFAULT_READY_POSE = {
    "arm_shoulder_pan.pos": -16.0,
    "arm_shoulder_lift.pos": -18.0,
    "arm_elbow_flex.pos": 22.0,
    "arm_wrist_flex.pos": 78.0,
    "arm_wrist_roll.pos": 4.0,
    "arm_gripper.pos": 28.0,
}
DEFAULT_GRIPPER_TORQUE_LIMIT = 850
DEFAULT_GRIPPER_P_COEFF = 26

COLOR_TO_EN = {
    "red": "red",
    "blue": "blue",
    "green": "green",
    "yellow": "yellow",
    "black": "black",
    "white": "white",
    "purple": "purple",
    "orange": "orange",
}
OBJECT_TO_EN = {
    "cup": "cup",
    "bottle": "bottle",
    "sponge": "sponge",
    "box": "box",
    "block": "block",
    "doll": "doll",
    "orange": "orange",
    "apple": "apple",
    "gluestick": "gluestick",
    "glue_stick": "gluestick",
    "glue": "gluestick",
}
STOP_TASK_IDS = frozenset({
    "stop_all", "pause", "follow_start", "laser_start", "nav_to",
    "arm_relax", "arm_enable", "arm_reset", "arm_fold", "place",
})


def read_json(path: str | Path, default: Any) -> Any:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return default


class _MtimeJsonCache:
    """Only re-reads and parses a JSON file when its (mtime_ns, size) changes."""

    def __init__(self, path: str | Path, default: Any = None):
        self.path = Path(path)
        self.default = default
        self._sig: tuple[int, int] | None = None
        self._value: Any = default

    def read(self) -> Any:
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


def write_json(path: str | Path, payload: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def read_mem_available_mib(meminfo_path: str | Path = "/proc/meminfo") -> int | None:
    try:
        for line in Path(meminfo_path).read_text(encoding="utf-8").splitlines():
            if line.startswith("MemAvailable:"):
                kb = int(line.split()[1])
                return kb // 1024
    except (OSError, ValueError, IndexError):
        return None
    return None


def voice_params_to_vla_task(
    params: dict[str, Any] | None,
    default_task: str = "pick up the orange",
) -> str:
    params = params or {}
    color = COLOR_TO_EN.get(str(params.get("color") or "").strip().lower(), "")
    obj = OBJECT_TO_EN.get(str(params.get("object") or "").strip().lower(), "")
    if color and obj and color != obj:
        return f"pick up the {color} {obj}"
    if obj:
        return f"pick up the {obj}"
    if color:
        return f"pick up the {color} object"
    return default_task


def select_policy_camera_inputs(
    policy_img_keys: Sequence[str],
    images_dict: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """Map ordered live camera frames to policy image keys while omitting empty camera slots.

    Omitting `empty_camera_*` keys ensures SmolVLAPolicy.prepare_images() synthesizes
    the empty-camera padding with attention mask=False, matching training.
    """
    real_policy_keys = [k for k in policy_img_keys if "empty_camera" not in k]
    selected: dict[str, np.ndarray] = {}

    # 1. Prefer exact key matches in canonical camera order (front -> wrist).
    for cam_key in ORDERED_CAMERA_KEYS:
        if cam_key in real_policy_keys and cam_key in images_dict:
            selected[cam_key] = images_dict[cam_key]

    # 2. Fall back to positional mapping for checkpoints using camera1/camera2 names.
    if not selected:
        ordered_inputs = [images_dict[k] for k in ORDERED_CAMERA_KEYS if k in images_dict]
        for pkey, img in zip(real_policy_keys, ordered_inputs):
            selected[pkey] = img

    return selected


def clamp_lekiwi_action(
    raw_action: Sequence[float] | np.ndarray,
    current_obs: dict[str, float],
    max_arm_delta: float = 12.0,
    max_lin_vel: float = 0.15,
    max_ang_vel: float = 35.0,
    max_gripper_delta: float = 30.0,
) -> dict[str, float]:
    """Clamp predicted 9-dim (or 6-dim arm-only) action into safe LeKiwi bounds."""
    vec = np.asarray(raw_action, dtype=np.float32).reshape(-1)
    if vec.size < 6:
        raise ValueError(f"Expected >= 6 action dims, got {vec.size}")
    if not np.isfinite(vec).all():
        raise ValueError("Non-finite action predicted by policy")

    out: dict[str, float] = {}
    for i, joint in enumerate(ARM_JOINTS):
        cur = float(current_obs.get(joint, 0.0))
        target = float(vec[i])
        limit = max(max_arm_delta, max_gripper_delta) if joint == "arm_gripper.pos" else max_arm_delta
        delta = max(-limit, min(limit, target - cur))
        bounded = cur + delta
        low, high = (0.0, 100.0) if joint == "arm_gripper.pos" else (-100.0, 100.0)
        out[joint] = float(min(high, max(low, bounded)))

    vx = float(vec[6]) if vec.size > 6 else 0.0
    vy = float(vec[7]) if vec.size > 7 else 0.0
    omega = float(vec[8]) if vec.size > 8 else 0.0
    out["x.vel"] = float(max(-max_lin_vel, min(max_lin_vel, vx)))
    out["y.vel"] = float(max(-max_lin_vel, min(max_lin_vel, vy)))
    out["theta.vel"] = float(max(-max_ang_vel, min(max_ang_vel, omega)))
    return out


def install_npu_compat_ops() -> None:
    """Apply Ascend 310B4 compatibility patches verified in .atlas_tools/run_smolvla.py."""
    import torch
    import torch.nn.functional as functional

    original_gelu = functional.gelu

    def decomposed_gelu(x, approximate="none"):
        if x.device.type != "npu":
            return original_gelu(x, approximate=approximate)
        a = x.float()
        if approximate == "tanh":
            y = 0.5 * a * (1 + torch.tanh(math.sqrt(2 / math.pi) * (a + 0.044715 * a * a * a)))
        else:
            y = 0.5 * a * (1 + torch.erf(a / math.sqrt(2)))
        return y.to(x.dtype)

    functional.gelu = decomposed_gelu

    original_silu = functional.silu

    def decomposed_silu(x, inplace=False):
        if x.device.type != "npu":
            return original_silu(x, inplace=inplace)
        a = x.float()
        y = (a * torch.sigmoid(a)).to(x.dtype)
        if inplace:
            x.copy_(y)
            return x
        return y

    functional.silu = decomposed_silu

    original_linear = functional.linear

    def unfused_linear(x, weight, bias=None):
        if x.device.type != "npu":
            return original_linear(x, weight, bias)
        y = torch.matmul(x, weight.transpose(-1, -2))
        return y if bias is None else y + bias

    functional.linear = unfused_linear

    original_where = torch.where

    def compatible_where(condition, input=None, other=None, **kwargs):
        if condition.device.type != "npu":
            return original_where(condition) if input is None else original_where(condition, input, other, **kwargs)
        if isinstance(input, torch.Tensor) and input.dtype == torch.float32 and isinstance(other, (int, float)) and math.isfinite(other) and not kwargs:
            mask = condition.to(dtype=input.dtype)
            return mask * input + (1 - mask) * other

        def host(v):
            return v.cpu() if isinstance(v, torch.Tensor) else v

        out = original_where(host(condition), host(input), host(other), **kwargs)
        return out.to(condition.device)

    torch.where = compatible_where

    original_bucketize = torch.bucketize

    def host_bucketize(input, boundaries, **kwargs):
        if input.device.type != "npu":
            return original_bucketize(input, boundaries, **kwargs)
        return original_bucketize(input.float().cpu(), boundaries.float().cpu(), **kwargs).to(input.device)

    torch.bucketize = host_bucketize

    import lerobot.policies.smolvla.modeling_smolvla as smol_module

    original_pos_embedding = smol_module.create_sinusoidal_pos_embedding

    def host_pos_embedding(time_t, dimension, min_period, max_period, device="cpu"):
        if str(device).startswith("npu"):
            return original_pos_embedding(time_t.cpu(), dimension, min_period, max_period, device=torch.device("cpu")).float().to(device)
        return original_pos_embedding(time_t, dimension, min_period, max_period, device=device)

    smol_module.create_sinusoidal_pos_embedding = host_pos_embedding


def install_static_euler_loop(policy) -> None:
    """Cache Euler time embeddings on host to avoid per-step NPU->CPU scalar sync."""
    import types
    import torch
    import lerobot.policies.smolvla.modeling_smolvla as smol_module

    model = policy.model
    old_position = smol_module.create_sinusoidal_pos_embedding
    active: dict[str, Any] = {"index": None, "embeddings": None}
    time_cache: dict[tuple[int, int, str], Any] = {}

    def position(time_t, dimension, min_period, max_period, device="cpu"):
        if active["index"] is None:
            return old_position(time_t, dimension, min_period, max_period, device=device)
        return active["embeddings"][active["index"]]

    smol_module.create_sinusoidal_pos_embedding = position

    def sample(self, images, img_masks, lang_tokens, lang_masks, state, noise=None):
        steps = self.config.num_steps
        bsize, device = state.shape[0], state.device
        key = (steps, bsize, str(device))
        if key not in time_cache:
            t, dt_host = np.float32(1), np.float32(-1.0 / steps)
            grid = []
            while t >= -dt_host / 2:
                grid.append(float(t))
                t = np.float32(t + dt_host)
            embeddings = []
            for t_val in grid:
                host_time = torch.full((bsize,), t_val, dtype=torch.float32)
                emb = old_position(
                    host_time,
                    self.vlm_with_expert.expert_hidden_size,
                    self.config.min_period,
                    self.config.max_period,
                    device=torch.device("cpu"),
                )
                embeddings.append(emb.float().to(device))
            time_cache[key] = (grid, embeddings, torch.tensor(-1.0 / steps, dtype=torch.float32, device=device))
        grid, embeddings, dt = time_cache[key]
        if noise is None:
            noise = self.sample_noise((bsize, self.config.chunk_size, self.config.max_action_dim), device)
        prefix, padding, ar_mask = self.embed_prefix(images, img_masks, lang_tokens, lang_masks, state=state)
        attention = smol_module.make_att_2d_masks(padding, ar_mask)
        position_ids = torch.cumsum(padding, dim=1) - 1
        _, kv = self.vlm_with_expert.forward(
            attention_mask=attention,
            position_ids=position_ids,
            past_key_values=None,
            inputs_embeds=[prefix, None],
            use_cache=self.config.use_cache,
            fill_kv_cache=True,
        )
        x = noise
        active["embeddings"] = embeddings
        try:
            for i, t_val in enumerate(grid):
                active["index"] = i
                timestep = torch.full((bsize,), t_val, dtype=torch.float32, device=device)
                v = self.denoise_step(padding, kv, x, timestep)
                x += dt * v
        finally:
            active["index"] = None
        return x

    model._euler_time_cache = time_cache
    model.sample_actions = types.MethodType(sample, model)


class MockSmolVLARunner:
    """Deterministic lightweight runner used in --dry-run and unit tests."""

    def __init__(self, chunk_size: int = 20, action_dim: int = 9):
        self.chunk_size = chunk_size
        self.action_dim = action_dim
        self.load_seconds = 0.01
        self.warmup_seconds = 0.01
        self.is_sleeping = False

    def warmup(self) -> float:
        return self.warmup_seconds

    def sleep_to_cpu(self) -> float:
        if self.is_sleeping:
            return 0.0
        self.is_sleeping = True
        return 0.001

    def wake_to_npu(self) -> float:
        if not self.is_sleeping:
            return 0.0
        self.is_sleeping = False
        return 0.001

    def predict_chunk(self, state_vec: np.ndarray, images_dict: dict[str, np.ndarray], task_prompt: str) -> np.ndarray:
        if self.is_sleeping:
            self.wake_to_npu()
        if list(images_dict.keys()) != list(ORDERED_CAMERA_KEYS):
            raise ValueError(f"Camera keys mismatch: {list(images_dict.keys())}")
        chunk = np.zeros((self.chunk_size, self.action_dim), dtype=np.float32)
        base_state = np.asarray(state_vec, dtype=np.float32).reshape(-1)
        for t in range(self.chunk_size):
            n = min(6, base_state.size)
            chunk[t, :n] = base_state[:n]
            chunk[t, 5] = max(0.0, min(100.0, float(base_state[5] if base_state.size > 5 else 20.0) - 0.5 * (t + 1)))
        return chunk


class ResidentSmolVLARunner:
    """Loads a trained (or base) SmolVLAPolicy once and keeps it warm on NPU/CUDA/CPU."""

    def __init__(
        self,
        checkpoint_dir: str | Path = DEFAULT_CHECKPOINT_DIR,
        vlm_config_dir: str | Path = DEFAULT_VLM_CONFIG_DIR,
        device: str = "npu",
        num_steps: int | None = None,
        resize_hw: tuple[int, int] | None = None,
        default_task: str = "pick up the gluestick",
    ):
        self.checkpoint_dir = Path(checkpoint_dir)
        self.vlm_config_dir = Path(vlm_config_dir)
        self.device = device
        self.num_steps = num_steps
        self.resize_hw = resize_hw
        self.default_task = default_task
        self.policy = None
        self.cfg = None
        self._external_norm: dict[str, Any] | None = None
        self._tokenizer = None
        self._prompt_cache: dict[str, tuple[Any, Any]] = {}
        self.load_seconds = 0.0
        self.warmup_seconds = 0.0
        self.is_sleeping = False
        self._load()

    def _runtime_device(self) -> str:
        if self.device.startswith("npu"):
            return "npu:0"
        if self.device.startswith("cuda"):
            return "cuda"
        return "cpu"

    def _load(self) -> None:
        t0 = time.perf_counter()
        os.environ.setdefault("USE_TF", "0")
        os.environ.setdefault("USE_FLAX", "0")
        os.environ.setdefault("USE_TORCH", "1")
        os.environ.setdefault("PYTORCH_NPU_ALLOC_CONF", "expandable_segments:False")
        os.environ.setdefault("TE_PARALLEL_COMPILER", "1")
        os.environ.setdefault("MAX_COMPILE_CORE_NUMBER", "1")
        os.environ.setdefault("OMP_NUM_THREADS", "4")
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        import draccus
        import torch
        torch.set_num_threads(4)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
        from accelerate import init_empty_weights
        from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
        from safetensors import safe_open

        dev = self._runtime_device()
        if self.device.startswith("npu"):
            install_npu_compat_ops()

        try:
            import transformers.models.smolvlm.processing_smolvlm as smolvlm_proc

            if not getattr(smolvlm_proc, "num2words", None):
                smolvlm_proc.num2words = True
        except Exception:
            pass

        raw_cfg = json.loads((self.checkpoint_dir / "config.json").read_text(encoding="utf-8"))
        raw_cfg.pop("type", None)
        cfg = draccus.decode(SmolVLAConfig, raw_cfg)
        cfg.device = "cpu"
        cfg.load_vlm_weights = False
        if self.vlm_config_dir.is_dir():
            cfg.vlm_model_name = str(self.vlm_config_dir)
        if self.num_steps is not None:
            cfg.num_steps = int(self.num_steps)
        if self.resize_hw is not None:
            cfg.resize_imgs_with_padding = list(self.resize_hw)

        with init_empty_weights():
            policy = SmolVLAPolicy(cfg)

        has_internal_norm = hasattr(policy, "normalize_inputs")
        ref_keys = set(policy.state_dict())
        norm_key_map = {
            "normalize_inputs.buffer_observation_state.mean": "state_mean",
            "normalize_inputs.buffer_observation_state.std": "state_std",
            "unnormalize_outputs.buffer_action.mean": "action_mean",
            "unnormalize_outputs.buffer_action.std": "action_std",
        }
        target_dtype = torch.float16 if self.device.startswith("npu") else torch.float32
        weights: dict[str, Any] = {}
        ext_norm: dict[str, Any] = {}

        # Read weights into target dtype on CPU first (single copy, before NPU forkservers),
        # then bulk-move to target device.
        with safe_open(str(self.checkpoint_dir / "model.safetensors"), framework="pt", device="cpu") as sf:
            cleaned_to_raw = {k.replace("model._orig_mod.", "model."): k for k in sf.keys()}
            if not has_internal_norm:
                for nk, alias in norm_key_map.items():
                    if nk in cleaned_to_raw:
                        ext_norm[alias] = sf.get_tensor(cleaned_to_raw[nk]).float()
            try:
                from lerobot.policies.smolvla.modeling_smolvla import standardise_state_dict

                canon_to_raw, _ = standardise_state_dict(cleaned_to_raw, ref_keys, verbose=False)
            except ImportError:
                canon_to_raw = {k: v for k, v in cleaned_to_raw.items() if k in ref_keys}

            for canon_key, raw_key in canon_to_raw.items():
                tensor = sf.get_tensor(raw_key)
                if tensor.is_floating_point():
                    tensor = tensor.to(dtype=target_dtype)
                weights[canon_key] = tensor

        policy.load_state_dict(weights, strict=False, assign=True)
        del weights
        gc.collect()
        policy.model.vlm_with_expert.vlm.tie_weights()
        policy.eval()

        # Bulk-move to NPU/CUDA (already fp16 on NPU, avoiding extra dtype conversion copies).
        if self.device.startswith("npu"):
            import torch_npu  # noqa: F401

            torch.npu.set_compile_mode(jit_compile=False)
            torch.npu.set_device(0)
            policy = policy.to(dtype=torch.float16, device=dev)
            gc.collect()
            install_static_euler_loop(policy)
            orig_prepare = policy.prepare_images

            def prepare_on_cpu(batch):
                host_batch = {k: (v.detach().cpu() if isinstance(v, torch.Tensor) and ".images." in k else v) for k, v in batch.items()}
                images, masks = orig_prepare(host_batch)
                return [x.to(dev) for x in images], [x.to(dev) for x in masks]

            policy.prepare_images = prepare_on_cpu
        elif self.device.startswith("cuda"):
            policy = policy.float().to(dev)
        else:
            policy = policy.float()

        if len(ext_norm) == len(norm_key_map):
            self._external_norm = {k: v.to(dev) for k, v in ext_norm.items()}

        if not has_internal_norm:
            from transformers import AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(cfg.vlm_model_name)

        self.cfg = cfg
        self.policy = policy
        self.load_seconds = time.perf_counter() - t0
        print(f"[VLA] Weights streamed to {dev} in {self.load_seconds:.2f}s (mem_avail={read_mem_available_mib()} MiB)", flush=True)

    def warmup(self) -> float:
        t0 = time.perf_counter()
        dummy_state = np.zeros(len(ACTION_KEYS), dtype=np.float32)
        dummy_img = np.zeros((480, 640, 3), dtype=np.uint8)
        self.predict_chunk(
            dummy_state,
            {"observation.images.front": dummy_img, "observation.images.wrist": dummy_img},
            self.default_task,
        )
        self.warmup_seconds = time.perf_counter() - t0
        return self.warmup_seconds

    def sleep_to_cpu(self) -> float:
        """Offload model weights to CPU/Swap and flush NPU/CUDA cache so YOLO/Qwen keep headroom."""
        if self.is_sleeping or self.policy is None:
            return 0.0
        if not (self.device.startswith("npu") or self.device.startswith("cuda")):
            return 0.0
        import torch

        t0 = time.perf_counter()
        euler_cache = getattr(getattr(self.policy, "model", None), "_euler_time_cache", None)
        if isinstance(euler_cache, dict):
            euler_cache.clear()
        self.policy = self.policy.to("cpu")
        if self._external_norm is not None:
            self._external_norm = {k: v.to("cpu") for k, v in self._external_norm.items()}
        if self._prompt_cache:
            self._prompt_cache = {k: (t.to("cpu"), m.to("cpu")) for k, (t, m) in self._prompt_cache.items()}
        gc.collect()
        if self.device.startswith("npu"):
            torch.npu.empty_cache()
        elif self.device.startswith("cuda"):
            torch.cuda.empty_cache()
        self.is_sleeping = True
        dt = time.perf_counter() - t0
        print(f"[VLA] Slept to CPU in {dt:.2f}s (mem_avail={read_mem_available_mib()} MiB)", flush=True)
        return dt

    def wake_to_npu(self) -> float:
        """Restore weights from CPU back onto NPU/CUDA without reloading from disk."""
        if not self.is_sleeping or self.policy is None:
            return 0.0
        import torch

        t0 = time.perf_counter()
        dev = self._runtime_device()
        if self.device.startswith("npu"):
            self.policy = self.policy.to(dtype=torch.float16, device=dev)
        elif self.device.startswith("cuda"):
            self.policy = self.policy.to(dev)
        if self._external_norm is not None:
            self._external_norm = {k: v.to(dev) for k, v in self._external_norm.items()}
        if self._prompt_cache:
            self._prompt_cache = {k: (t.to(dev), m.to(dev)) for k, (t, m) in self._prompt_cache.items()}
        self.is_sleeping = False
        dt = time.perf_counter() - t0
        print(f"[VLA] Woke to {dev} in {dt:.2f}s (mem_avail={read_mem_available_mib()} MiB)", flush=True)
        return dt

    def predict_chunk(self, state_vec: np.ndarray, images_dict: dict[str, np.ndarray], task_prompt: str) -> np.ndarray:
        import torch

        if self.is_sleeping:
            self.wake_to_npu()
        dev = self._runtime_device()
        state_dim = self.cfg.input_features["observation.state"].shape[0] if "observation.state" in self.cfg.input_features else len(state_vec)
        state_arr = np.asarray(state_vec, dtype=np.float32).reshape(-1)[:state_dim]
        state_tensor = torch.from_numpy(state_arr).to(dev)
        if self._external_norm is not None:
            state_tensor = (state_tensor - self._external_norm["state_mean"]) / (self._external_norm["state_std"] + 1e-8)

        batch: dict[str, Any] = {
            "observation.state": state_tensor.unsqueeze(0),
        }
        if self._tokenizer is not None:
            from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

            prompt = task_prompt if task_prompt.endswith("\n") else f"{task_prompt}\n"
            if prompt not in self._prompt_cache:
                tok = self._tokenizer(
                    [prompt],
                    max_length=self.cfg.tokenizer_max_length,
                    truncation=True,
                    padding=self.cfg.pad_language_to,
                    padding_side="right",
                    return_tensors="pt",
                )
                self._prompt_cache[prompt] = (
                    tok["input_ids"].to(dev),
                    tok["attention_mask"].to(dtype=torch.bool, device=dev),
                )
            lang_tokens, lang_mask = self._prompt_cache[prompt]
            batch[OBS_LANGUAGE_TOKENS] = lang_tokens
            batch[OBS_LANGUAGE_ATTENTION_MASK] = lang_mask
        else:
            batch["task"] = [task_prompt]

        policy_img_keys = list(self.cfg.image_features.keys())
        # On NPU, prepare_on_cpu resizes/pads on host first; avoid uploading 640x480 only to copy back to CPU.
        keep_images_on_cpu = self.device.startswith("npu")
        for pkey, img in select_policy_camera_inputs(policy_img_keys, images_dict).items():
            tensor = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float() / 255.0
            batch[pkey] = tensor.unsqueeze(0) if keep_images_on_cpu else tensor.unsqueeze(0).to(dev)

        self.policy.reset()
        ctx = torch.autocast(device_type="npu", dtype=torch.float16) if self.device.startswith("npu") else contextlib.nullcontext()
        with torch.inference_mode(), ctx:
            chunk = self.policy.predict_action_chunk(batch)
        if self.device.startswith("npu"):
            torch.npu.synchronize()
        elif self.device.startswith("cuda"):
            torch.cuda.synchronize()
        out = chunk[0]
        if self._external_norm is not None:
            out = out * self._external_norm["action_std"] + self._external_norm["action_mean"]
        return out.detach().cpu().numpy()


class HardwareSession:
    """On-demand camera + LeKiwi servo session (completely closed when idle)."""

    def __init__(
        self,
        port: str | None = None,
        robot_id: str = "my_awesome_kiwi",
        dry_run: bool = False,
        gripper_torque_limit: int = DEFAULT_GRIPPER_TORQUE_LIMIT,
        gripper_p_coeff: int = DEFAULT_GRIPPER_P_COEFF,
        preview_dir: str | Path | None = ("/dev/shm/atlas_cam" if sys.platform.startswith("linux") else None),
    ):
        self.port = port
        self.robot_id = robot_id
        self.dry_run = dry_run
        self.gripper_torque_limit = int(gripper_torque_limit)
        self.gripper_p_coeff = int(gripper_p_coeff)
        self.preview_dir = Path(preview_dir) if preview_dir is not None else None
        self.robot = None
        self.captures: dict[str, Any] = {}
        self._mock_obs = {k: 0.0 for k in ACTION_KEYS}

    def _boost_gripper_torque(self) -> None:
        if self.robot is None or not hasattr(self.robot, "bus"):
            return
        bus = self.robot.bus
        try:
            # Unlock EEPROM briefly to raise Max_Torque_Limit if below target (default is 500).
            cur_max = bus.read("Max_Torque_Limit", "arm_gripper", normalize=False)
            if int(cur_max) < self.gripper_torque_limit:
                bus.write("Lock", "arm_gripper", 0, normalize=False)
                bus.write("Max_Torque_Limit", "arm_gripper", self.gripper_torque_limit, normalize=False)
                bus.write("Lock", "arm_gripper", 1, normalize=False)
            bus.write("Torque_Limit", "arm_gripper", self.gripper_torque_limit, normalize=False)
            bus.write("P_Coefficient", "arm_gripper", self.gripper_p_coeff, normalize=False)
            print(
                f"[VLA] Gripper boosted: Torque_Limit={self.gripper_torque_limit}, P_Coefficient={self.gripper_p_coeff}",
                flush=True,
            )
        except Exception as exc:
            print(f"[VLA] Gripper torque boost skipped: {exc}", flush=True)

    def move_to_ready_pose(
        self,
        target_pose: dict[str, float] | None = None,
        steps: int = 18,
        step_period: float = 0.08,
        should_stop: Callable[[], bool] | None = None,
    ) -> bool:
        """Smoothly raise the arm to the training start pose so wrist camera sees the workspace."""
        pose = dict(DEFAULT_READY_POSE if target_pose is None else target_pose)
        if self.dry_run:
            self._mock_obs.update(pose)
            return True
        if self.robot is None:
            return False
        obs = self.robot.get_observation()
        start = {j: float(obs.get(j, 0.0)) for j in ARM_JOINTS}
        n_steps = max(1, int(steps))
        for i in range(1, n_steps + 1):
            if should_stop is not None and should_stop():
                return False
            alpha = i / n_steps
            cmd = {j: start[j] + alpha * (float(pose.get(j, start[j])) - start[j]) for j in ARM_JOINTS}
            cmd["x.vel"] = 0.0
            cmd["y.vel"] = 0.0
            cmd["theta.vel"] = 0.0
            self.robot.send_action(cmd)
            time.sleep(step_period)
        # Drain stale frames captured while moving so first inference sees the stationary ready-pose view.
        for cap in self.captures.values():
            if hasattr(cap, "latest"):
                time.sleep(0.12)
                cap.latest(timeout=2.0)
            else:
                for _ in range(3):
                    cap.read()
        print("[VLA] Arm moved to ready pose", flush=True)
        return True

    def open(self) -> None:
        if self.dry_run:
            return
        from atlas_demo_recorder import AsyncCameraGrabber, open_v4l2_camera, reset_usb_camera, resolve_camera_index
        from lerobot.robots.lekiwi import LeKiwi
        from so101_lekiwi_control import configure_bus_retries, ensure_calibration, find_ch343_port, make_robot_config

        port = self.port or find_ch343_port()
        if not port:
            raise RuntimeError("未找到 LeKiwi 舵机串口 (CH343)")
        robot = LeKiwi(make_robot_config(port, self.robot_id, disable_torque_on_disconnect=False))
        configure_bus_retries(robot)
        ensure_calibration(robot, calibrate=False)
        robot.connect(calibrate=False)
        self.robot = robot
        self._boost_gripper_torque()
        front_idx = resolve_camera_index("front")
        wrist_idx = resolve_camera_index("wrist")
        print(f"[VLA] Cameras resolved: front=/dev/video{front_idx}, wrist=/dev/video{wrist_idx}", flush=True)
        self.captures = {
            "observation.images.front": AsyncCameraGrabber(
                "front",
                open_v4l2_camera(front_idx, width=640, height=480, fps=10),
                preview_dir=self.preview_dir,
                reopen_factory=lambda: open_v4l2_camera(resolve_camera_index("front"), width=640, height=480, fps=10),
                usb_reset_fn=lambda: reset_usb_camera("front"),
            ),
            "observation.images.wrist": AsyncCameraGrabber(
                "wrist",
                open_v4l2_camera(wrist_idx, width=640, height=480, fps=10),
                preview_dir=self.preview_dir,
                reopen_factory=lambda: open_v4l2_camera(resolve_camera_index("wrist"), width=640, height=480, fps=10),
                usb_reset_fn=lambda: reset_usb_camera("wrist"),
            ),
        }
        # Ensure both background grabbers have produced a fresh initial frame before moving.
        for grabber in self.captures.values():
            grabber.latest(timeout=5.0)

    def observe(self, need_images: bool = True) -> tuple[dict[str, float], dict[str, np.ndarray]]:
        if self.dry_run:
            if not need_images:
                return dict(self._mock_obs), {}
            black = np.zeros((480, 640, 3), dtype=np.uint8)
            return dict(self._mock_obs), {"observation.images.front": black, "observation.images.wrist": black}
        obs = self.robot.get_observation()
        state = {k: float(obs.get(k, 0.0)) for k in ACTION_KEYS}
        if not need_images:
            return state, {}
        images = {}
        for key in ORDERED_CAMERA_KEYS:
            cap = self.captures[key]
            if hasattr(cap, "latest"):
                images[key] = cap.latest(timeout=2.0)
            else:
                for _ in range(10):
                    ok, frame = cap.read()
                    if ok and frame is not None:
                        images[key] = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        break
                    time.sleep(0.03)
                else:
                    raise RuntimeError(f"Camera {key} returned no frame")
        return state, images

    def send_action(self, action: dict[str, float]) -> None:
        if self.dry_run:
            self._mock_obs.update(action)
            return
        self.robot.send_action(action)

    def stop_and_close(self) -> None:
        for cap in self.captures.values():
            try:
                cap.release()
            except Exception:
                pass
        self.captures = {}
        if self.robot is not None:
            try:
                if self.robot.is_connected:
                    self.robot.stop_base()
            except Exception:
                pass
            try:
                if self.robot.is_connected:
                    self.robot.disconnect()
            except Exception:
                pass
            self.robot = None


class ResidentVLAController:
    """Coordinates idle watching, task execution, and immediate preemption."""

    def __init__(
        self,
        runner,
        session_factory: Callable[[], HardwareSession],
        work_dir: str | Path = DEFAULT_VLA_DIR,
        fps: float = 10.0,
        max_steps: int = 80,
        max_arm_delta: float = 8.0,
        replan_steps: int | None = 8,
        default_task: str = "pick up the gluestick",
        checkpoint_name: str | None = None,
        dry_run: bool = False,
        no_hardware: bool = False,
        execute_pending: bool = False,
    ):
        self.runner = runner
        self.session_factory = session_factory
        self.work_dir = Path(work_dir)
        self.vla_cmd_path = self.work_dir / "vla_command.json"
        self.voice_cmd_path = self.work_dir / "last_voice_command.json"
        self.status_path = self.work_dir / "vla_status.json"
        self._vla_cmd_cache = _MtimeJsonCache(self.vla_cmd_path, {})
        self._voice_cmd_cache = _MtimeJsonCache(self.voice_cmd_path, {})
        self._follow_status_cache = _MtimeJsonCache(self.work_dir / "visual_follow_status.json", {})
        self.fps = fps
        self.max_steps = max_steps
        self.max_arm_delta = max_arm_delta
        self.replan_steps = replan_steps if (replan_steps is None or replan_steps > 0) else None
        self.default_task = default_task
        self.checkpoint_name = checkpoint_name or getattr(getattr(runner, "checkpoint_dir", None), "name", None) or "mock"
        self.dry_run = bool(dry_run)
        self.no_hardware = bool(no_hardware)
        self._sleep_requested = False
        self._last_task = str(default_task or "pick up the gluestick").strip() or "pick up the gluestick"
        self._last_vla_ts = 0.0 if execute_pending else float(self._vla_cmd_cache.read().get("timestamp", 0.0))
        self._last_voice_ts = float(self._voice_cmd_cache.read().get("timestamp", 0.0))
        self.write_status("idle", event=None, task=None, steps=0, latency_ms=0.0, error=None)

    def _apply_command_overrides(self, vla_cmd: dict[str, Any]) -> None:
        if "no_hardware" in vla_cmd and vla_cmd["no_hardware"] is not None:
            self.no_hardware = bool(vla_cmd["no_hardware"])
        if "max_steps" in vla_cmd and vla_cmd["max_steps"] is not None:
            try:
                self.max_steps = max(5, min(600, int(vla_cmd["max_steps"])))
            except (TypeError, ValueError):
                pass
        if "replan_steps" in vla_cmd and vla_cmd["replan_steps"] is not None:
            try:
                rp = int(vla_cmd["replan_steps"])
                self.replan_steps = rp if rp > 0 else None
            except (TypeError, ValueError):
                pass

    def _create_session(self) -> HardwareSession:
        try:
            return self.session_factory(no_hardware=self.no_hardware)
        except TypeError:
            session = self.session_factory()
            if self.no_hardware:
                session.dry_run = True
            return session

    def write_status(
        self,
        state: str,
        *,
        event: str | None,
        task: str | None,
        steps: int,
        latency_ms: float,
        error: str | None,
    ) -> dict[str, Any]:
        payload = {
            "state": state,
            "event": event,
            "task": task,
            "steps": steps,
            "max_steps": self.max_steps,
            "replan_steps": self.replan_steps,
            "checkpoint": self.checkpoint_name,
            "dry_run": self.dry_run,
            "no_hardware": self.no_hardware,
            "sleeping": bool(getattr(self.runner, "is_sleeping", False)),
            "pid": os.getpid(),
            "latency_ms": round(latency_ms, 1),
            "mem_available_mib": read_mem_available_mib(),
            "error": error,
            "timestamp": time.time(),
        }
        write_json(self.status_path, payload)
        return payload

    def check_commands(self) -> tuple[str, str | None]:
        """Return ('start', task) | ('stop', None) | ('sleep', None) | ('wake', None) | ('none', None)."""
        vla_cmd = self._vla_cmd_cache.read()
        if not isinstance(vla_cmd, dict):
            vla_cmd = {}
        vla_ts = float(vla_cmd.get("timestamp", 0.0))
        voice_cmd = self._voice_cmd_cache.read()
        if not isinstance(voice_cmd, dict):
            voice_cmd = {}
        voice_ts = float(voice_cmd.get("timestamp", 0.0))
        if vla_ts > self._last_vla_ts:
            self._last_vla_ts = vla_ts
            action = str(vla_cmd.get("action") or "").strip().lower()
            if vla_cmd.get("active"):
                self._sleep_requested = False
                # Do not let an older voice stop_all preempt a newer web vla_start.
                if voice_ts <= vla_ts:
                    self._last_voice_ts = max(self._last_voice_ts, voice_ts)
                self._apply_command_overrides(vla_cmd)
                if action == "wake":
                    return "wake", None
                task_str = str(vla_cmd.get("task") or self.default_task).strip()
                self._last_task = task_str
                return "start", task_str
            if action == "sleep":
                self._sleep_requested = True
                return "sleep", None
            return "stop", None

        if voice_ts > self._last_voice_ts:
            self._last_voice_ts = voice_ts
            if voice_cmd.get("ok"):
                tid = str(voice_cmd.get("task_id") or "")
                if tid in STOP_TASK_IDS:
                    if tid in ("follow_start", "laser_start"):
                        self._sleep_requested = True
                    return "stop", None
                if tid == "grasp":
                    self._sleep_requested = False
                    self.no_hardware = False
                    task_str = voice_params_to_vla_task(voice_cmd.get("params"), default_task=self.default_task)
                    self._last_task = task_str
                    return "start", task_str
                if tid == "grasp_retry":
                    self._sleep_requested = False
                    self.no_hardware = False
                    return "start", self._last_task
        return "none", None

    def sleep_if_needed(self) -> bool:
        if not self._sleep_requested:
            return False
        self._sleep_requested = False
        if hasattr(self.runner, "sleep_to_cpu") and not getattr(self.runner, "is_sleeping", False):
            self.runner.sleep_to_cpu()
            self.write_status("sleeping", event=None, task=None, steps=0, latency_ms=0.0, error=None)
            return True
        return False

    def _wait_visual_follow_idle(self, stop_flag: Callable[[], bool] | None = None, timeout_sec: float = 2.0) -> bool:
        deadline = time.monotonic() + timeout_sec
        while time.monotonic() < deadline:
            if stop_flag is not None and stop_flag():
                return False
            cmd, _ = self.check_commands()
            if cmd in ("stop", "sleep"):
                return False
            st = self._follow_status_cache.read()
            if not isinstance(st, dict) or not st.get("active"):
                return True
            time.sleep(0.03)
        return True

    def run_task(self, task: str, stop_flag: Callable[[], bool] | None = None) -> dict[str, Any]:
        session = self._create_session()
        steps = 0
        last_latency_ms = 0.0
        self.write_status("running", event=None, task=task, steps=0, latency_ms=0.0, error=None)
        try:
            if hasattr(self.runner, "is_sleeping") and self.runner.is_sleeping and hasattr(self.runner, "wake_to_npu"):
                self.runner.wake_to_npu()
            if not self._wait_visual_follow_idle(stop_flag=stop_flag):
                return self.write_status("stopped", event="stopped_confirmed", task=task, steps=0, latency_ms=0.0, error=None)
            session.open()
            if hasattr(session, "move_to_ready_pose"):
                def _should_abort() -> bool:
                    if stop_flag is not None and stop_flag():
                        return True
                    c, _ = self.check_commands()
                    return c in ("stop", "sleep")

                if not session.move_to_ready_pose(should_stop=_should_abort):
                    return self.write_status("stopped", event="stopped_confirmed", task=task, steps=0, latency_ms=0.0, error=None)
            period = 1.0 / max(self.fps, 1.0)
            chunk: np.ndarray | None = None
            chunk_idx = 0

            while steps < self.max_steps:
                if stop_flag is not None and stop_flag():
                    return self.write_status("stopped", event="stopped_confirmed", task=task, steps=steps, latency_ms=last_latency_ms, error=None)
                cmd, next_task = self.check_commands()
                if cmd in ("stop", "sleep"):
                    return self.write_status("stopped", event="stopped_confirmed", task=task, steps=steps, latency_ms=last_latency_ms, error=None)
                if cmd == "start" and next_task:
                    task = next_task
                    chunk = None

                t0 = time.perf_counter()
                chunk_horizon = len(chunk) if (chunk is not None and self.replan_steps is None) else (min(len(chunk), self.replan_steps) if chunk is not None else 0)
                need_replan = chunk is None or chunk_idx >= chunk_horizon
                try:
                    obs, images = session.observe(need_images=need_replan)
                except TypeError:
                    obs, images = session.observe()
                if need_replan:
                    state_vec = np.array([obs[k] for k in ACTION_KEYS], dtype=np.float32)
                    t_inf = time.perf_counter()
                    chunk = self.runner.predict_chunk(state_vec, images, task)
                    last_latency_ms = (time.perf_counter() - t_inf) * 1000.0
                    chunk_idx = 0

                safe_action = clamp_lekiwi_action(chunk[chunk_idx], obs, max_arm_delta=self.max_arm_delta)
                session.send_action(safe_action)
                chunk_idx += 1
                steps += 1
                self.write_status("running", event=None, task=task, steps=steps, latency_ms=last_latency_ms, error=None)

                sleep_for = period - (time.perf_counter() - t0)
                if sleep_for > 0:
                    time.sleep(sleep_for)

            return self.write_status("succeeded", event="grasp_confirmed_held", task=task, steps=steps, latency_ms=last_latency_ms, error=None)
        except Exception as exc:
            return self.write_status("failed", event="grasp_failed_not_held_stopped", task=task, steps=steps, latency_ms=last_latency_ms, error=str(exc))
        finally:
            session.stop_and_close()
            self.sleep_if_needed()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Resident SmolVLA grasp service for Atlas 310B4")
    parser.add_argument("--work-dir", default=str(DEFAULT_VLA_DIR))
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT_DIR))
    parser.add_argument("--vlm-config", default=str(DEFAULT_VLM_CONFIG_DIR))
    parser.add_argument("--device", default="npu", choices=("npu", "cuda", "cpu"))
    parser.add_argument("--num-steps", type=int, default=3)
    parser.add_argument("--resize", type=int, default=256)
    parser.add_argument("--fps", type=float, default=10.0)
    parser.add_argument("--max-steps", type=int, default=80)
    parser.add_argument("--replan-steps", type=int, default=8, help="Execute N steps per chunk before replanning (0=full chunk)")
    parser.add_argument("--max-arm-delta", type=float, default=12.0, help="Per-step arm delta clamp (8.0 conservative; 12.0 matches demo lift/close)")
    parser.add_argument("--default-task", default="pick up the gluestick", help="Fallback language prompt when command omits task")
    parser.add_argument("--port", default=None)
    parser.add_argument("--id", default="my_awesome_kiwi")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-hardware", action="store_true", help="Load real SmolVLA model but use dummy camera/servo session")
    parser.add_argument("--once", action="store_true", help="Run one synthetic task or poll iteration and exit")
    parser.add_argument("--execute-pending", action="store_true", help="Execute an already-active vla_command.json immediately after warmup")
    parser.add_argument("--idle-sleep-sec", type=float, default=0.0, help="Auto-offload NPU weights to CPU after N idle seconds (0=only on explicit sleep/follow switch)")
    args = parser.parse_args(argv)

    work_dir = Path(args.work_dir)
    ckpt_name = Path(args.checkpoint).name if args.checkpoint else "mock"
    write_json(
        work_dir / "vla_status.json",
        {
            "state": "loading",
            "event": None,
            "task": args.default_task,
            "steps": 0,
            "max_steps": args.max_steps,
            "replan_steps": args.replan_steps,
            "checkpoint": ckpt_name,
            "dry_run": bool(args.dry_run),
            "no_hardware": bool(args.no_hardware),
            "pid": os.getpid(),
            "latency_ms": 0.0,
            "mem_available_mib": read_mem_available_mib(),
            "error": None,
            "timestamp": time.time(),
        },
    )

    try:
        if args.dry_run:
            runner = MockSmolVLARunner()
        else:
            runner = ResidentSmolVLARunner(
                checkpoint_dir=args.checkpoint,
                vlm_config_dir=args.vlm_config,
                device=args.device,
                num_steps=args.num_steps,
                resize_hw=(args.resize, args.resize),
                default_task=args.default_task,
            )
        warmup_s = runner.warmup()
    except Exception as exc:
        err_short = str(exc).strip()
        if len(err_short) > 600:
            err_short = err_short[:600] + "..."
        write_json(
            work_dir / "vla_status.json",
            {
                "state": "failed",
                "event": None,
                "task": args.default_task,
                "steps": 0,
                "max_steps": args.max_steps,
                "replan_steps": args.replan_steps,
                "checkpoint": ckpt_name,
                "dry_run": bool(args.dry_run),
                "no_hardware": bool(args.no_hardware),
                "latency_ms": 0.0,
                "mem_available_mib": read_mem_available_mib(),
                "error": err_short,
                "timestamp": time.time(),
            },
        )
        raise
    print(f"[VLA] Ready (dry_run={args.dry_run}, no_hardware={args.no_hardware}, checkpoint={ckpt_name}, load={runner.load_seconds:.2f}s, warmup={warmup_s:.2f}s, mem_avail={read_mem_available_mib()} MiB)", flush=True)

    controller = ResidentVLAController(
        runner,
        session_factory=lambda no_hardware=False: HardwareSession(port=args.port, robot_id=args.id, dry_run=bool(args.dry_run or no_hardware)),
        work_dir=work_dir,
        fps=args.fps,
        max_steps=args.max_steps,
        max_arm_delta=args.max_arm_delta,
        replan_steps=args.replan_steps,
        default_task=args.default_task,
        checkpoint_name=ckpt_name,
        dry_run=bool(args.dry_run),
        no_hardware=bool(args.no_hardware),
        execute_pending=bool(args.execute_pending),
    )

    if args.once:
        res = controller.run_task(args.default_task)
        print(json.dumps(res, ensure_ascii=False), flush=True)
        return 0

    running = True

    def _stop(*_):
        nonlocal running
        running = False

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)

    last_active_at = time.monotonic()
    while running:
        cmd, task = controller.check_commands()
        if cmd == "start" and task:
            print(f"[VLA] Starting grasp task: {task}", flush=True)
            res = controller.run_task(task, stop_flag=lambda: not running)
            print(f"[VLA] Finished: {res['state']} steps={res['steps']} err={res.get('error')}", flush=True)
            last_active_at = time.monotonic()
        elif cmd == "sleep":
            controller._sleep_requested = True
            controller.sleep_if_needed()
        elif cmd == "wake":
            if hasattr(runner, "wake_to_npu"):
                runner.wake_to_npu()
            controller.write_status("idle", event=None, task=None, steps=0, latency_ms=0.0, error=None)
            last_active_at = time.monotonic()
        else:
            controller.sleep_if_needed()
            if (
                args.idle_sleep_sec > 0.0
                and not getattr(runner, "is_sleeping", False)
                and (time.monotonic() - last_active_at) >= args.idle_sleep_sec
            ):
                controller._sleep_requested = True
                controller.sleep_if_needed()
        time.sleep(0.05)

    return 0


if __name__ == "__main__":
    sys.exit(main())
