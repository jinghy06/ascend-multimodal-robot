"""从 LeKiwi 前视示教视频生成单类别 YOLO 伪标注数据集。"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np

DEFAULT_VAL_EPISODES = ("20261128_150020", "20261128_150619", "20261128_151518", "20261128_150703")


def yellow_gluestick_box(frame: np.ndarray) -> tuple[int, int, int, int] | None:
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([15, 45, 70]), np.array([48, 255, 255]))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    height, width = frame.shape[:2]
    candidates = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < 40.0 or area > width * height * 0.15:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        if y + h < height * 0.25 or w > width * 0.75 or h > height * 0.75:
            continue
        candidates.append((area, x, y, w, h))
    if not candidates:
        return None
    _, x, y, w, h = max(candidates)
    padding = 4
    return (
        max(0, x - padding),
        max(0, y - padding),
        min(width, x + w + padding),
        min(height, y + h + padding),
    )


def yolo_label(box: tuple[int, int, int, int], width: int, height: int) -> str:
    x1, y1, x2, y2 = box
    return f"0 {(x1 + x2) / (2 * width):.6f} {(y1 + y2) / (2 * height):.6f} {(x2 - x1) / width:.6f} {(y2 - y1) / height:.6f}\n"


def make_review_sheet(records: list[dict], output: Path, columns: int = 4) -> None:
    if not records:
        return
    thumbs = []
    for record in records:
        image = cv2.imread(record["image"])
        if record["box"] is not None:
            x1, y1, x2, y2 = record["box"]
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 0, 255), 2)
        label = f"{record['episode']} f{record['frame']}"
        cv2.putText(image, label, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 255), 1)
        thumbs.append(cv2.resize(image, (240, 180)))
    while len(thumbs) % columns:
        thumbs.append(np.zeros_like(thumbs[0]))
    rows = [np.hstack(thumbs[i : i + columns]) for i in range(0, len(thumbs), columns)]
    output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output), np.vstack(rows))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("demonstrations", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--frame-step", type=int, default=5)
    parser.add_argument("--val-episodes", default=",".join(DEFAULT_VAL_EPISODES))
    parser.add_argument("--exclude-episodes", default="")
    parser.add_argument("--review-dir", type=Path, default=Path("outputs/yolo_label_review"))
    args = parser.parse_args()
    if args.frame_step <= 0:
        parser.error("--frame-step 必须大于 0")
    if args.output.exists():
        raise SystemExit(f"输出目录已存在：{args.output}；请先人工检查或更换目录")
    val_episodes = {name.strip() for name in args.val_episodes.split(",") if name.strip()}
    exclude_episodes = {name.strip() for name in args.exclude_episodes.split(",") if name.strip()}
    for split in ("train", "val"):
        (args.output / "images" / split).mkdir(parents=True)
        (args.output / "labels" / split).mkdir(parents=True)
    (args.output / "gluestick.yaml").write_text(
        f"path: {args.output.resolve().as_posix()}\ntrain: images/train\nval: images/val\nnames:\n  0: gluestick\n",
        encoding="utf-8",
    )
    summary = []
    review_records = []
    videos = sorted(args.demonstrations.glob("*/videos/chunk-000/observation.images.front/episode_000000.mp4"))
    for video in videos:
        episode = video.parts[-5]
        if episode in exclude_episodes:
            continue
        split = "val" if episode in val_episodes else "train"
        capture = cv2.VideoCapture(str(video))
        frames = positives = saved = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if frames % args.frame_step == 0:
                box = yellow_gluestick_box(frame)
                name = f"{episode}_f{frames:06d}.jpg"
                image_path = args.output / "images" / split / name
                label_path = args.output / "labels" / split / f"{Path(name).stem}.txt"
                cv2.imwrite(str(image_path), frame)
                label_path.write_text(yolo_label(box, *frame.shape[:2][::-1]) if box else "", encoding="utf-8")
                saved += 1
                positives += box is not None
                review_records.append(
                    {"image": str(image_path), "box": box, "episode": episode, "frame": frames, "split": split}
                )
            frames += 1
        capture.release()
        summary.append({"episode": episode, "split": split, "saved": saved, "positive": positives})
        print(f"{episode} {split} images={saved} positive={positives}")
    random.seed(1000)
    for split in ("train", "val"):
        candidates = [record for record in review_records if record["split"] == split]
        positives = [record for record in candidates if record["box"] is not None]
        negatives = [record for record in candidates if record["box"] is None]
        selected = random.sample(positives, min(12, len(positives))) + random.sample(negatives, min(4, len(negatives)))
        random.shuffle(selected)
        make_review_sheet(selected, args.review_dir / f"{split}.jpg")
    report = {
        "label_type": "yellow_hsv_pseudo_labels",
        "frame_step": args.frame_step,
        "excluded_episodes": sorted(exclude_episodes),
        "episodes": summary,
        "train_images": sum(row["saved"] for row in summary if row["split"] == "train"),
        "val_images": sum(row["saved"] for row in summary if row["split"] == "val"),
        "train_positive": sum(row["positive"] for row in summary if row["split"] == "train"),
        "val_positive": sum(row["positive"] for row in summary if row["split"] == "val"),
        "warning": "伪标签仅供流程验证；训练前必须人工检查并修正 boxes，验证指标不等于人工标注精度。",
    }
    (args.output / "pseudo_label_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({key: value for key, value in report.items() if key != "episodes"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
