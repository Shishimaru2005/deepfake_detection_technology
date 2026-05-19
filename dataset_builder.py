from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv"}


def build_manifest(input_dir: Path) -> pd.DataFrame:
    rows = []
    for label_name in ["real", "fake"]:
        label_dir = input_dir / label_name
        if not label_dir.exists():
            continue
        for path in sorted(label_dir.rglob("*")):
            if path.suffix.lower() in IMAGE_EXTS:
                rows.append({"filepath": str(path), "label": label_name, "type": "image"})
            elif path.suffix.lower() in VIDEO_EXTS:
                rows.append({"filepath": str(path), "label": label_name, "type": "video"})
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build dataset metadata CSV.")
    parser.add_argument("--input_dir", type=str, required=True, help="Path to dataset/frames or dataset/raw")
    parser.add_argument("--output_csv", type=str, required=True, help="Output CSV path")
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    df = build_manifest(input_dir)
    df["label_id"] = df["label"].map({"real": 0, "fake": 1})
    output_csv = Path(args.output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False)
    print(f"Saved {len(df)} records to {output_csv}")


if __name__ == "__main__":
    main()
