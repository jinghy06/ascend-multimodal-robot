"""从一条人工确认的抓取示教提取机械臂航点和前视对准比例。"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import pyarrow.parquet as pq

ARM_JOINTS = (
    "arm_shoulder_pan.pos",
    "arm_shoulder_lift.pos",
    "arm_elbow_flex.pos",
    "arm_wrist_flex.pos",
    "arm_wrist_roll.pos",
    "arm_gripper.pos",
)
POSE_NAMES = ("home", "pregrasp", "grasp", "close", "lift")


def extract_calibration(
    episode: str | Path,
    frames: dict[str, int],
    bbox: tuple[int, int, int, int] | None = None,
) -> tuple[dict[str, dict[str, float]], dict[str, float] | None]:
    episode = Path(episode)
    table = pq.read_table(episode / "data/chunk-000/episode_000000.parquet")
    actions = table["action"].to_pylist()
    if set(frames) != set(POSE_NAMES):
        raise ValueError(f"必须提供这些航点帧号：{POSE_NAMES}")
    if any(frame < 0 or frame >= len(actions) for frame in frames.values()):
        raise ValueError(f"航点帧号必须位于 [0, {len(actions) - 1}]")
    poses = {}
    for name in POSE_NAMES:
        action = actions[frames[name]]
        if len(action) < len(ARM_JOINTS):
            raise ValueError("action 维度不足")
        pose = {joint: float(action[index]) for index, joint in enumerate(ARM_JOINTS)}
        if not all(math.isfinite(value) for value in pose.values()):
            raise ValueError(f"{name} 航点包含 NaN/Inf")
        poses[name] = pose
    ratios = None
    if bbox is not None:
        info = json.loads((episode / "meta/info.json").read_text(encoding="utf-8"))
        shape = info["features"]["observation.images.front"]["shape"]
        height, width = int(shape[0]), int(shape[1])
        x1, y1, x2, y2 = bbox
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            raise ValueError(f"bbox 必须位于图像 {width}x{height} 内")
        ratios = {
            "target_x_ratio": (x1 + x2) / (2.0 * width),
            "target_bottom_ratio": y2 / float(height),
        }
    return poses, ratios


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path)
    parser.add_argument("output", type=Path, help="新 JSON；默认拒绝覆盖")
    for name in POSE_NAMES:
        parser.add_argument(f"--{name}-frame", type=int, required=True)
    parser.add_argument(
        "--bbox",
        type=int,
        nargs=4,
        metavar=("X1", "Y1", "X2", "Y2"),
        help="pregrasp 帧中胶棒的完整前视框，用于计算对准比例",
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.output.exists() and not args.force:
        raise SystemExit(f"输出已存在：{args.output}；如需覆盖请显式使用 --force")
    frames = {name: getattr(args, f"{name}_frame") for name in POSE_NAMES}
    poses, ratios = extract_calibration(args.episode, frames, tuple(args.bbox) if args.bbox else None)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(poses, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"航点已写入：{args.output}")
    if ratios:
        print(f"--target-x-ratio {ratios['target_x_ratio']:.4f}")
        print(f"--target-bottom-ratio {ratios['target_bottom_ratio']:.4f}")
    print("使用前请人工核对五个航点，并先以 --max-joint-speed 5 做空场低速验证。")


if __name__ == "__main__":
    main()
