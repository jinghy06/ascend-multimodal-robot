"""Offline evaluation & diagnostic suite for trained SmolVLA (LeRobot 0.3.x) checkpoints.

Supports loading LeRobot 0.3.x checkpoints (with embedded normalize/unnormalize buffers in
model.safetensors) on both LeRobot 0.4.x and 0.3.x environments using local RTX CUDA / CPU.

Diagnostics included:
1. Open-loop chunked replay (replan every 20 steps & every 5 steps) across local demos:
   - Per-joint MAE / RMSE / correlation
   - Safety & smoothness checks (NaN/Inf, max delta vs max_arm_delta=8.0, joint limits)
   - GPU inference latency
2. Visual sensitivity / anti-shortcut probing (identical state + identical noise seed):
   - black_front, black_wrist, black_both, swap_wrist_ep, shifted_wrist (+80px), wrong_prompt
3. Flow-matching stability:
   - num_steps=3 vs num_steps=10 comparison
   - Multi-seed sampling variance (5 seeds)
4. High-res matplotlib plots & JSON report.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import av
import cv2
import draccus
import matplotlib
import numpy as np
import pyarrow.parquet as pq
import torch
from safetensors.torch import load_file
from transformers import AutoTokenizer
import transformers.models.smolvlm.processing_smolvlm as smolvlm_proc

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

ACTION_NAMES = (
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
ARM_NAMES = ACTION_NAMES[:6]
SHORT_ARM_NAMES = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)


def decode_video_rgb(video_path: Path) -> np.ndarray:
    """Decode an MP4/AV1 video into uint8 RGB array of shape (T, H, W, 3)."""
    frames: list[np.ndarray] = []
    with av.open(str(video_path)) as container:
        for frame in container.decode(video=0):
            frames.append(frame.to_ndarray(format="rgb24"))
    if not frames:
        raise RuntimeError(f"No frames decoded from {video_path}")
    return np.stack(frames, axis=0)


def load_episode(ep_dir: Path) -> dict[str, Any]:
    """Load one single-episode LeRobot v2.1 folder."""
    parquet_path = ep_dir / "data" / "chunk-000" / "episode_000000.parquet"
    front_path = ep_dir / "videos" / "chunk-000" / "observation.images.front" / "episode_000000.mp4"
    wrist_path = ep_dir / "videos" / "chunk-000" / "observation.images.wrist" / "episode_000000.mp4"
    meta_ep_path = ep_dir / "meta" / "episodes.jsonl"

    table = pq.read_table(parquet_path)
    states = np.asarray(table["observation.state"].to_pylist(), dtype=np.float32)
    actions = np.asarray(table["action"].to_pylist(), dtype=np.float32)
    timestamps = np.asarray(table["timestamp"].to_pylist(), dtype=np.float32).reshape(-1)

    front = decode_video_rgb(front_path)
    wrist = decode_video_rgb(wrist_path)

    n = min(len(states), len(actions), len(front), len(wrist))
    task = "pick up the gluestick"
    if meta_ep_path.is_file():
        first_line = meta_ep_path.read_text(encoding="utf-8").splitlines()[0]
        tasks = json.loads(first_line).get("tasks") or []
        if tasks:
            task = str(tasks[0])

    return {
        "name": ep_dir.name,
        "task": task,
        "length": n,
        "states": states[:n],
        "actions": actions[:n],
        "timestamps": timestamps[:n],
        "front": front[:n],
        "wrist": wrist[:n],
    }


class LocalSmolVLAEvaluator:
    """Loads a LeRobot 0.3.x SmolVLA checkpoint on LeRobot 0.4.x with exact normalization."""

    def __init__(
        self,
        checkpoint_dir: Path,
        vlm_config_dir: Path,
        device: str = "cuda",
    ) -> None:
        self.checkpoint_dir = checkpoint_dir
        self.vlm_config_dir = vlm_config_dir
        self.device = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")

        # SmolVLMProcessor only uses num2words for optional video timestamp verbalization, not SmolVLA.
        if not getattr(smolvlm_proc, "num2words", None):
            smolvlm_proc.num2words = True

        raw_cfg = json.loads((checkpoint_dir / "config.json").read_text(encoding="utf-8"))
        raw_cfg.pop("type", None)
        cfg = draccus.decode(SmolVLAConfig, raw_cfg)
        cfg.device = str(self.device)
        cfg.load_vlm_weights = False
        if vlm_config_dir.is_dir():
            cfg.vlm_model_name = str(vlm_config_dir)

        self.cfg = cfg
        self.policy = SmolVLAPolicy(cfg)

        weights = load_file(str(checkpoint_dir / "model.safetensors"), device="cpu")
        weights = {k.replace("model._orig_mod.", "model."): v for k, v in weights.items()}

        # Extract LeRobot 0.3.x normalization buffers explicitly
        self.state_mean = weights.pop("normalize_inputs.buffer_observation_state.mean").float().to(self.device)
        self.state_std = weights.pop("normalize_inputs.buffer_observation_state.std").float().to(self.device)
        self.action_mean = weights.pop("unnormalize_outputs.buffer_action.mean").float().to(self.device)
        self.action_std = weights.pop("unnormalize_outputs.buffer_action.std").float().to(self.device)
        weights.pop("normalize_targets.buffer_action.mean", None)
        weights.pop("normalize_targets.buffer_action.std", None)

        res = self.policy.load_state_dict(weights, strict=False)
        if res.missing_keys:
            raise RuntimeError(f"Unexpected missing keys when loading checkpoint: {res.missing_keys}")
        if res.unexpected_keys:
            print(f"[WARN] Remaining unexpected keys: {res.unexpected_keys}")

        self.policy.model.vlm_with_expert.vlm.tie_weights()
        self.policy.to(self.device)
        self.policy.eval()

        self.tokenizer = AutoTokenizer.from_pretrained(cfg.vlm_model_name)
        self._prompt_cache: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

    def _tokenize(self, task: str) -> tuple[torch.Tensor, torch.Tensor]:
        prompt = task if task.endswith("\n") else f"{task}\n"
        if prompt not in self._prompt_cache:
            tok = self.tokenizer(
                [prompt],
                max_length=self.cfg.tokenizer_max_length,
                truncation=True,
                padding=self.cfg.pad_language_to,
                padding_side="right",
                return_tensors="pt",
            )
            self._prompt_cache[prompt] = (
                tok["input_ids"].to(self.device),
                tok["attention_mask"].to(dtype=torch.bool, device=self.device),
            )
        return self._prompt_cache[prompt]

    def make_noise(self, seed: int) -> torch.Tensor:
        gen = torch.Generator(device="cpu").manual_seed(seed)
        shape = (1, self.cfg.chunk_size, self.cfg.max_action_dim)
        return torch.randn(shape, generator=gen, dtype=torch.float32).to(self.device)

    @torch.inference_mode()
    def predict_chunk(
        self,
        state: np.ndarray,
        front_rgb: np.ndarray,
        wrist_rgb: np.ndarray,
        task: str,
        *,
        noise: torch.Tensor | None = None,
        num_steps: int | None = None,
    ) -> tuple[np.ndarray, float]:
        """Predict unnormalized (chunk_size, 9) action chunk and return (chunk, latency_ms)."""
        state_t = torch.from_numpy(np.asarray(state, dtype=np.float32)).to(self.device)
        state_norm = (state_t - self.state_mean) / (self.state_std + 1e-8)

        front_t = torch.from_numpy(np.ascontiguousarray(front_rgb)).permute(2, 0, 1).float().unsqueeze(0).to(self.device) / 255.0
        wrist_t = torch.from_numpy(np.ascontiguousarray(wrist_rgb)).permute(2, 0, 1).float().unsqueeze(0).to(self.device) / 255.0
        lang_tokens, lang_mask = self._tokenize(task)

        # Intentionally omit empty_camera_0 so SmolVLAPolicy.prepare_images pads it with mask=False.
        batch = {
            "observation.state": state_norm.unsqueeze(0),
            "observation.images.front": front_t,
            "observation.images.wrist": wrist_t,
            OBS_LANGUAGE_TOKENS: lang_tokens,
            OBS_LANGUAGE_ATTENTION_MASK: lang_mask,
        }

        orig_steps = self.policy.config.num_steps
        if num_steps is not None:
            self.policy.config.num_steps = int(num_steps)

        try:
            self.policy.reset()
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            raw_chunk = self.policy.predict_action_chunk(batch, noise=noise)
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            latency_ms = (time.perf_counter() - t0) * 1000.0
        finally:
            self.policy.config.num_steps = orig_steps

        unnorm = raw_chunk[0] * self.action_std + self.action_mean
        return unnorm.detach().cpu().numpy().astype(np.float32), latency_ms


def replay_episode(
    evaluator: LocalSmolVLAEvaluator,
    ep: dict[str, Any],
    replan_every: int,
    seed: int = 42,
) -> dict[str, Any]:
    """Run open-loop chunked replay over one episode."""
    n = ep["length"]
    preds = np.zeros((n, 9), dtype=np.float32)
    latencies: list[float] = []
    chunk_starts: list[int] = []

    t = 0
    step_idx = 0
    while t < n:
        noise = evaluator.make_noise(seed + step_idx)
        chunk, lat_ms = evaluator.predict_chunk(
            ep["states"][t],
            ep["front"][t],
            ep["wrist"][t],
            ep["task"],
            noise=noise,
        )
        latencies.append(lat_ms)
        chunk_starts.append(t)
        span = min(replan_every, len(chunk), n - t)
        preds[t : t + span] = chunk[:span]
        t += span
        step_idx += 1

    gt = ep["actions"]
    err = preds - gt
    abs_err = np.abs(err)

    mae_per_dim = abs_err.mean(axis=0)
    rmse_per_dim = np.sqrt((err ** 2).mean(axis=0))
    max_abs_per_dim = abs_err.max(axis=0)

    corrs = []
    for d in range(6):
        if np.std(gt[:, d]) > 1e-4 and np.std(preds[:, d]) > 1e-4:
            corrs.append(float(np.corrcoef(gt[:, d], preds[:, d])[0, 1]))
        else:
            corrs.append(float("nan"))

    # Smoothness & safety checks against atlas_vla_service.py limits
    arm_deltas = np.abs(np.diff(preds[:, :6], axis=0))
    max_step_delta = float(arm_deltas.max()) if arm_deltas.size else 0.0
    over_delta_8_ratio = float((arm_deltas > 8.0).any(axis=1).mean()) if arm_deltas.size else 0.0
    gt_arm_deltas = np.abs(np.diff(gt[:, :6], axis=0))
    gt_max_step_delta = float(gt_arm_deltas.max()) if gt_arm_deltas.size else 0.0

    # Check delta relative to current state at each replan boundary
    replan_jumps = [float(np.abs(preds[s, :6] - ep["states"][s, :6]).max()) for s in chunk_starts]
    out_of_bounds = bool(
        (preds[:, :5] < -100.0).any()
        or (preds[:, :5] > 100.0).any()
        or (preds[:, 5] < -5.0).any()
        or (preds[:, 5] > 105.0).any()
    )

    return {
        "episode": ep["name"],
        "length": n,
        "replan_every": replan_every,
        "preds": preds,
        "chunk_starts": chunk_starts,
        "has_nan_inf": bool(not np.isfinite(preds).all()),
        "arm_mae": float(mae_per_dim[:6].mean()),
        "arm_rmse": float(rmse_per_dim[:6].mean()),
        "gripper_mae": float(mae_per_dim[5]),
        "mae_per_dim": [float(x) for x in mae_per_dim],
        "rmse_per_dim": [float(x) for x in rmse_per_dim],
        "max_abs_per_dim": [float(x) for x in max_abs_per_dim],
        "corr_arm": corrs,
        "max_step_delta": max_step_delta,
        "gt_max_step_delta": gt_max_step_delta,
        "over_delta_8_ratio": over_delta_8_ratio,
        "max_replan_jump": float(max(replan_jumps)) if replan_jumps else 0.0,
        "out_of_bounds": out_of_bounds,
        "mean_latency_ms": float(np.mean(latencies)),
    }


def shift_image_x(img: np.ndarray, dx: int) -> np.ndarray:
    """Shift an RGB image horizontally by dx pixels with edge replication."""
    h, w = img.shape[:2]
    M = np.float32([[1, 0, dx], [0, 1, 0]])
    return cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)


def run_visual_sensitivity(
    evaluator: LocalSmolVLAEvaluator,
    episodes: list[dict[str, Any]],
) -> dict[str, Any]:
    """Probe how much predictions respond to visual and prompt perturbations (fixed state & noise)."""
    probe_eps = episodes[:: max(1, len(episodes) // 5)][:5]
    fracs = (0.2, 0.4, 0.6, 0.8)
    conditions = (
        "black_front",
        "black_wrist",
        "black_both",
        "swap_wrist_ep",
        "shift_wrist_right80",
        "shift_wrist_left80",
        "wrong_prompt",
    )
    diffs_first5: dict[str, list[np.ndarray]] = {c: [] for c in conditions}
    diffs_full20: dict[str, list[np.ndarray]] = {c: [] for c in conditions}

    fixed_noise = evaluator.make_noise(12345)
    for ep_i, ep in enumerate(probe_eps):
        other_ep = episodes[(ep_i + len(episodes) // 2) % len(episodes)]
        if other_ep["name"] == ep["name"] and len(episodes) > 1:
            other_ep = episodes[(ep_i + 1) % len(episodes)]

        for frac in fracs:
            t = min(ep["length"] - 1, max(0, int(ep["length"] * frac)))
            t_other = min(other_ep["length"] - 1, max(0, int(other_ep["length"] * frac)))
            state = ep["states"][t]
            front = ep["front"][t]
            wrist = ep["wrist"][t]
            black_f = np.zeros_like(front)
            black_w = np.zeros_like(wrist)

            base_chunk, _ = evaluator.predict_chunk(state, front, wrist, ep["task"], noise=fixed_noise)

            perturbs = {
                "black_front": (black_f, wrist, ep["task"]),
                "black_wrist": (front, black_w, ep["task"]),
                "black_both": (black_f, black_w, ep["task"]),
                "swap_wrist_ep": (front, other_ep["wrist"][t_other], ep["task"]),
                "shift_wrist_right80": (front, shift_image_x(wrist, 80), ep["task"]),
                "shift_wrist_left80": (front, shift_image_x(wrist, -80), ep["task"]),
                "wrong_prompt": (front, wrist, "pick up the blue cup"),
            }
            for cname, (pf, pw, pt) in perturbs.items():
                p_chunk, _ = evaluator.predict_chunk(state, pf, pw, pt, noise=fixed_noise)
                d_all = np.abs(p_chunk[:, :6] - base_chunk[:, :6])
                diffs_first5[cname].append(d_all[:5].mean(axis=0))
                diffs_full20[cname].append(d_all.mean(axis=0))

    summary: dict[str, Any] = {}
    for c in conditions:
        arr5 = np.stack(diffs_first5[c], axis=0)   # (N_probes, 6)
        arr20 = np.stack(diffs_full20[c], axis=0)
        summary[c] = {
            "mean_arm_l1_first5": float(arr5.mean()),
            "mean_arm_l1_full20": float(arr20.mean()),
            "per_joint_l1_full20": [float(x) for x in arr20.mean(axis=0)],
            "max_probe_arm_l1_full20": float(arr20.mean(axis=1).max()),
        }
    return summary


def run_denoising_and_seed_check(
    evaluator: LocalSmolVLAEvaluator,
    episodes: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compare num_steps=3 vs 10 and measure multi-seed sampling variance."""
    probe_eps = episodes[:: max(1, len(episodes) // 5)][:5]
    fracs = (0.3, 0.7)
    step3_vs_10_diffs: list[np.ndarray] = []
    lat3_list: list[float] = []
    lat10_list: list[float] = []
    seed_stds: list[np.ndarray] = []

    for ep in probe_eps:
        for frac in fracs:
            t = min(ep["length"] - 1, max(0, int(ep["length"] * frac)))
            state, front, wrist, task = ep["states"][t], ep["front"][t], ep["wrist"][t], ep["task"]

            noise0 = evaluator.make_noise(777)
            c3, l3 = evaluator.predict_chunk(state, front, wrist, task, noise=noise0, num_steps=3)
            c10, l10 = evaluator.predict_chunk(state, front, wrist, task, noise=noise0, num_steps=10)
            lat3_list.append(l3)
            lat10_list.append(l10)
            step3_vs_10_diffs.append(np.abs(c3[:, :6] - c10[:, :6]).mean(axis=0))

            samples = []
            for s in range(5):
                cs, _ = evaluator.predict_chunk(state, front, wrist, task, noise=evaluator.make_noise(1000 + s), num_steps=3)
                samples.append(cs[:, :6])
            samples_arr = np.stack(samples, axis=0)  # (5, 20, 6)
            seed_stds.append(samples_arr.std(axis=0).mean(axis=0))

    d_arr = np.stack(step3_vs_10_diffs, axis=0)
    s_arr = np.stack(seed_stds, axis=0)
    return {
        "num_steps_3_vs_10_arm_l1": float(d_arr.mean()),
        "num_steps_3_vs_10_per_joint": [float(x) for x in d_arr.mean(axis=0)],
        "latency_3steps_ms": float(np.mean(lat3_list)),
        "latency_10steps_ms": float(np.mean(lat10_list)),
        "multi_seed_5_arm_std": float(s_arr.mean()),
        "multi_seed_5_per_joint_std": [float(x) for x in s_arr.mean(axis=0)],
    }


def plot_episode_trajectory(
    ep: dict[str, Any],
    res20: dict[str, Any],
    res5: dict[str, Any],
    out_path: Path,
    tag: str,
) -> None:
    """Plot 6 arm joints: GT action vs replan=20 vs replan=5 vs observation.state."""
    t_axis = np.arange(ep["length"]) / 10.0
    fig, axes = plt.subplots(3, 2, figsize=(14, 9), sharex=True)
    axes = axes.flatten()

    for j in range(6):
        ax = axes[j]
        ax.plot(t_axis, ep["actions"][:, j], label="GT Action", color="#111111", linewidth=2.0)
        ax.plot(t_axis, res20["preds"][:, j], label="Pred (replan=20)", color="#e63946", linewidth=1.6, linestyle="--")
        ax.plot(t_axis, res5["preds"][:, j], label="Pred (replan=5)", color="#1d70b8", linewidth=1.3, alpha=0.85)
        ax.plot(t_axis, ep["states"][:, j], label="Obs State", color="#888888", linewidth=1.0, alpha=0.5)
        for s in res20["chunk_starts"]:
            ax.axvline(s / 10.0, color="#cccccc", linestyle=":", linewidth=0.8)
        mae20 = res20["mae_per_dim"][j]
        mae5 = res5["mae_per_dim"][j]
        ax.set_title(f"{SHORT_ARM_NAMES[j]}  (MAE@20={mae20:.2f}, MAE@5={mae5:.2f})", fontsize=10)
        ax.grid(True, alpha=0.25)
        if j == 0:
            ax.legend(loc="best", fontsize=8)
        if j >= 4:
            ax.set_xlabel("Time (s)")
        ax.set_ylabel("Servo units")

    fig.suptitle(
        f"SmolVLA Offline Replay [{tag}] - Episode {ep['name']} (len={ep['length']}, "
        f"Arm MAE@20={res20['arm_mae']:.2f}, MAE@5={res5['arm_mae']:.2f})",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def plot_summary_charts(
    results20: list[dict[str, Any]],
    results5: list[dict[str, Any]],
    vis_sens: dict[str, Any],
    denoise_info: dict[str, Any],
    out_dir: Path,
) -> None:
    # 1. Per-episode MAE bar chart
    names = [r["episode"].replace("20261128_", "") for r in results20]
    mae20 = [r["arm_mae"] for r in results20]
    mae5 = [r["arm_mae"] for r in results5]
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(13, 4.8))
    ax.bar(x - 0.18, mae20, width=0.36, label=f"Replan=20 (mean={np.mean(mae20):.2f})", color="#e63946")
    ax.bar(x + 0.18, mae5, width=0.36, label=f"Replan=5 (mean={np.mean(mae5):.2f})", color="#1d70b8")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("6-DOF Arm MAE (servo units)")
    ax.set_title("Per-Episode Open-Loop Arm MAE across All Local Demonstrations")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "per_episode_mae.png", dpi=140)
    plt.close(fig)

    # 2. Visual sensitivity + noise floor bar chart
    labels = [
        "black_front",
        "black_wrist",
        "black_both",
        "swap_wrist_ep",
        "shift_wrist_right80",
        "shift_wrist_left80",
        "wrong_prompt",
        "num_steps 3 vs 10",
        "multi-seed std (5x)",
    ]
    vals = [
        vis_sens["black_front"]["mean_arm_l1_full20"],
        vis_sens["black_wrist"]["mean_arm_l1_full20"],
        vis_sens["black_both"]["mean_arm_l1_full20"],
        vis_sens["swap_wrist_ep"]["mean_arm_l1_full20"],
        vis_sens["shift_wrist_right80"]["mean_arm_l1_full20"],
        vis_sens["shift_wrist_left80"]["mean_arm_l1_full20"],
        vis_sens["wrong_prompt"]["mean_arm_l1_full20"],
        denoise_info["num_steps_3_vs_10_arm_l1"],
        denoise_info["multi_seed_5_arm_std"],
    ]
    colors = ["#457b9d", "#e63946", "#9d0208", "#f4a261", "#2a9d8f", "#2a9d8f", "#8338ec", "#6c757d", "#adb5bd"]
    fig, ax = plt.subplots(figsize=(11, 5.0))
    bars = ax.barh(labels[::-1], vals[::-1], color=colors[::-1])
    for bar, v in zip(bars, vals[::-1]):
        ax.text(v + 0.15, bar.get_y() + bar.get_height() / 2, f"{v:.2f}", va="center", fontsize=9)
    ax.set_xlabel("Mean 6-DOF Arm Action Shift (L1, servo units, 20-step chunk)")
    ax.set_title("Visual & Language Sensitivity vs Sampling Noise Baseline (Fixed State & Noise)")
    ax.grid(True, axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "visual_sensitivity.png", dpi=140)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Offline SmolVLA evaluation on local LeKiwi demonstrations")
    parser.add_argument("--checkpoint", default="models/smolvla-gluestick-20261201")
    parser.add_argument("--vlm-config", default=".atlas_tools/downloads/smolvlm_config")
    parser.add_argument("--demos-dir", default="示教数据/20261128/demonstrations")
    parser.add_argument("--out-dir", default="outputs/eval_smolvla_gluestick")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-episodes", type=int, default=0, help="0 = evaluate all episodes")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/4] Loading SmolVLA from {args.checkpoint} on {args.device}...", flush=True)
    t_load = time.perf_counter()
    evaluator = LocalSmolVLAEvaluator(
        checkpoint_dir=Path(args.checkpoint),
        vlm_config_dir=Path(args.vlm_config),
        device=args.device,
    )
    load_s = time.perf_counter() - t_load
    print(f"      Loaded in {load_s:.2f}s (device={evaluator.device}, chunk_size={evaluator.cfg.chunk_size}, num_steps={evaluator.cfg.num_steps})", flush=True)

    ep_dirs = sorted([p for p in Path(args.demos_dir).iterdir() if p.is_dir()])
    if args.max_episodes > 0:
        ep_dirs = ep_dirs[: args.max_episodes]
    print(f"[2/4] Decoding {len(ep_dirs)} episodes from {args.demos_dir}...", flush=True)
    episodes = [load_episode(p) for p in ep_dirs]

    # Warmup GPU
    _, warm_ms = evaluator.predict_chunk(
        episodes[0]["states"][0],
        episodes[0]["front"][0],
        episodes[0]["wrist"][0],
        episodes[0]["task"],
        noise=evaluator.make_noise(0),
    )
    print(f"      Warmup chunk inference: {warm_ms:.1f} ms", flush=True)

    print(f"[3/4] Running open-loop replay (replan=20 and replan=5) across {len(episodes)} episodes...", flush=True)
    results20 = []
    results5 = []
    for idx, ep in enumerate(episodes):
        r20 = replay_episode(evaluator, ep, replan_every=20, seed=42 + idx * 100)
        r5 = replay_episode(evaluator, ep, replan_every=5, seed=42 + idx * 100)
        results20.append(r20)
        results5.append(r5)
        print(
            f"      [{idx+1:2d}/{len(episodes)}] {ep['name']} (len={ep['length']:3d}) | "
            f"MAE@20={r20['arm_mae']:5.2f} (grip={r20['gripper_mae']:5.2f}) | "
            f"MAE@5={r5['arm_mae']:5.2f} (grip={r5['gripper_mae']:5.2f}) | "
            f"lat={r20['mean_latency_ms']:.1f}ms",
            flush=True,
        )

    print("[4/4] Running visual sensitivity & denoising stability probes...", flush=True)
    vis_sens = run_visual_sensitivity(evaluator, episodes)
    denoise_info = run_denoising_and_seed_check(evaluator, episodes)

    # Pick best, median, worst episodes by MAE@20 for trajectory plots
    order = np.argsort([r["arm_mae"] for r in results20])
    picks = [
        ("best", int(order[0])),
        ("median", int(order[len(order) // 2])),
        ("worst", int(order[-1])),
    ]
    plot_files = []
    for tag, idx in picks:
        p = out_dir / f"trajectory_{tag}_{episodes[idx]['name']}.png"
        plot_episode_trajectory(episodes[idx], results20[idx], results5[idx], p, tag=tag)
        plot_files.append(str(p))

    plot_summary_charts(results20, results5, vis_sens, denoise_info, out_dir)
    plot_files.extend([str(out_dir / "per_episode_mae.png"), str(out_dir / "visual_sensitivity.png")])

    def _agg(res_list: list[dict[str, Any]]) -> dict[str, Any]:
        mae_mat = np.array([r["mae_per_dim"] for r in res_list])
        rmse_mat = np.array([r["rmse_per_dim"] for r in res_list])
        corr_mat = np.array([r["corr_arm"] for r in res_list])
        return {
            "overall_arm_mae": float(np.mean([r["arm_mae"] for r in res_list])),
            "overall_arm_rmse": float(np.mean([r["arm_rmse"] for r in res_list])),
            "overall_gripper_mae": float(np.mean([r["gripper_mae"] for r in res_list])),
            "per_dim_mae": {ACTION_NAMES[i]: float(mae_mat[:, i].mean()) for i in range(9)},
            "per_dim_rmse": {ACTION_NAMES[i]: float(rmse_mat[:, i].mean()) for i in range(9)},
            "per_arm_corr_mean": {ARM_NAMES[i]: float(np.nanmean(corr_mat[:, i])) for i in range(6)},
            "any_nan_inf": any(r["has_nan_inf"] for r in res_list),
            "any_out_of_bounds": any(r["out_of_bounds"] for r in res_list),
            "max_step_delta_across_all": float(max(r["max_step_delta"] for r in res_list)),
            "gt_max_step_delta_across_all": float(max(r["gt_max_step_delta"] for r in res_list)),
            "mean_over_delta_8_ratio": float(np.mean([r["over_delta_8_ratio"] for r in res_list])),
            "max_replan_jump_across_all": float(max(r["max_replan_jump"] for r in res_list)),
            "mean_latency_ms": float(np.mean([r["mean_latency_ms"] for r in res_list])),
        }

    report = {
        "checkpoint": str(args.checkpoint),
        "device": str(evaluator.device),
        "load_seconds": round(load_s, 3),
        "num_episodes": len(episodes),
        "total_frames": int(sum(e["length"] for e in episodes)),
        "normalization_stats": {
            "state_mean": [float(x) for x in evaluator.state_mean.cpu().tolist()],
            "state_std": [float(x) for x in evaluator.state_std.cpu().tolist()],
            "action_mean": [float(x) for x in evaluator.action_mean.cpu().tolist()],
            "action_std": [float(x) for x in evaluator.action_std.cpu().tolist()],
        },
        "replay_replan20": _agg(results20),
        "replay_replan5": _agg(results5),
        "visual_sensitivity": vis_sens,
        "denoising_and_seed": denoise_info,
        "per_episode": [
            {k: v for k, v in r.items() if k not in ("preds", "chunk_starts")}
            for r in results20
        ],
        "plots": plot_files,
    }
    report_path = out_dir / "report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n================ SUMMARY ================")
    print(f"Replan=20 | Arm MAE={report['replay_replan20']['overall_arm_mae']:.2f}, RMSE={report['replay_replan20']['overall_arm_rmse']:.2f}, Gripper MAE={report['replay_replan20']['overall_gripper_mae']:.2f}, Latency={report['replay_replan20']['mean_latency_ms']:.1f}ms")
    print(f"Replan= 5 | Arm MAE={report['replay_replan5']['overall_arm_mae']:.2f}, RMSE={report['replay_replan5']['overall_arm_rmse']:.2f}, Gripper MAE={report['replay_replan5']['overall_gripper_mae']:.2f}")
    print("Per-joint MAE (replan=20 -> replan=5):")
    for name in ARM_NAMES:
        print(f"  {name:24s}: {report['replay_replan20']['per_dim_mae'][name]:6.2f} -> {report['replay_replan5']['per_dim_mae'][name]:6.2f}  (r={report['replay_replan20']['per_arm_corr_mean'][name]:.3f})")
    print("Visual sensitivity (20-step mean arm L1 shift, fixed state & noise):")
    for k, v in vis_sens.items():
        print(f"  {k:22s}: {v['mean_arm_l1_full20']:6.2f}  (per-joint: {[round(x, 2) for x in v['per_joint_l1_full20']]})")
    print(f"Denoising 3 vs 10 steps L1: {denoise_info['num_steps_3_vs_10_arm_l1']:.2f}  (3-step={denoise_info['latency_3steps_ms']:.1f}ms, 10-step={denoise_info['latency_10steps_ms']:.1f}ms)")
    print(f"Multi-seed (5x) arm std:    {denoise_info['multi_seed_5_arm_std']:.2f}")
    print(f"Report saved to: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
