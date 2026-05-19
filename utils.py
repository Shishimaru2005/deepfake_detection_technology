from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms


IMG_SIZE = 224

image_transform = transforms.Compose(
    [
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)

train_transform = transforms.Compose(
    [
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(8),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.10, hue=0.02),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)


def load_image(path: str | Path) -> Image.Image:
    return Image.open(path).convert("RGB")


def pil_to_tensor(image: Image.Image) -> torch.Tensor:
    return image_transform(image)


def read_video_frames(video_path: str | Path, max_frames: int = 16, step: int = 10) -> List[np.ndarray]:
    """Read evenly sampled frames from a video."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []

    frames = []
    idx = 0
    while len(frames) < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % step == 0:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame)
        idx += 1

    cap.release()
    return frames


def frame_to_tensor(frame: np.ndarray) -> torch.Tensor:
    image = Image.fromarray(frame)
    return image_transform(image)


def tensor_from_pil(image: Image.Image) -> torch.Tensor:
    return image_transform(image)
