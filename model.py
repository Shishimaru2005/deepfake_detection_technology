from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import torch
import torch.nn as nn
from torchvision import models


@dataclass
class Prediction:
    label: str
    fake_probability: float
    real_probability: float


def build_model(num_classes: int = 2, pretrained: bool = True) -> nn.Module:
    """Build EfficientNet-B0 with a new classification head."""
    weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
    model = models.efficientnet_b0(weights=weights)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(in_features, num_classes),
    )
    return model


def load_checkpoint(checkpoint_path: str | Path, device: torch.device) -> nn.Module:
    checkpoint_path = Path(checkpoint_path)
    model = build_model(pretrained=False)
    state = torch.load(checkpoint_path, map_location=device)
    if isinstance(state, dict) and "model_state_dict" in state:
        model.load_state_dict(state["model_state_dict"])
    else:
        model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


def predict_proba(model: nn.Module, tensor: torch.Tensor, device: torch.device) -> Tuple[float, float]:
    """Return (real_prob, fake_prob)."""
    model.eval()
    with torch.no_grad():
        tensor = tensor.unsqueeze(0).to(device)
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0]
        real_prob = float(probs[0].item())
        fake_prob = float(probs[1].item())
        return real_prob, fake_prob


def classify_probabilities(real_prob: float, fake_prob: float, threshold: float = 0.5) -> Prediction:
    label = "FAKE" if fake_prob >= threshold else "REAL"
    return Prediction(label=label, fake_probability=fake_prob, real_probability=real_prob)
