from __future__ import annotations

import argparse
from pathlib import Path
import cv2


VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv"}


def extract_frames_from_video(video_path: Path, out_dir: Path, every_n: int = 15, max_frames: int = 80) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return 0

    saved = 0
    frame_idx = 0
    while saved < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_idx % every_n == 0:
            out_file = out_dir / f"{video_path.stem}_{saved:04d}.jpg"
            cv2.imwrite(str(out_file), frame)
            saved += 1
        frame_idx += 1

    cap.release()
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract frames from videos into class folders.")
    parser.add_argument("--video_root", type=str, required=True, help="Folder with real/ and fake/ subfolders")
    parser.add_argument("--output_root", type=str, required=True, help="Output frames folder")
    parser.add_argument("--every_n", type=int, default=15)
    parser.add_argument("--max_frames", type=int, default=80)
    args = parser.parse_args()

    video_root = Path(args.video_root)
    output_root = Path(args.output_root)

    total = 0
    for label in ["real", "fake"]:
        class_dir = video_root / label
        if not class_dir.exists():
            continue
        for video in class_dir.rglob("*"):
            if video.suffix.lower() in VIDEO_EXTS:
                target = output_root / label / video.stem
                total += extract_frames_from_video(video, target, every_n=args.every_n, max_frames=args.max_frames)

    print(f"Extracted {total} frames into {output_root}")


if __name__ == "__main__":
    main()
