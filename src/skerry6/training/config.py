from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class TrainingConfig:
    epochs: int = 10
    batch_size: int = 4
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    device: str = "auto"
    mixed_precision: bool = True
    grad_clip: float | None = 1.0
    seed: int = 42
    num_workers: int = 0
    checkpoint_dir: str | None = None
    log_every: int = 1
    image_size: int | None = None
    normalize_mean: tuple[float, ...] = (0.485, 0.456, 0.406)
    normalize_std: tuple[float, ...] = (0.229, 0.224, 0.225)
    extra: dict[str, Any] = field(default_factory=dict)