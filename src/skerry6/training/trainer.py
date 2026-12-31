from __future__ import annotations

import random
from pathlib import Path
from typing import Any

from skerry6.runtime.device import select_device
from skerry6.training.config import TrainingConfig
from skerry6.training.metrics import dice_coefficient, iou_score

_TORCH_AVAILABLE = False
try:
    import torch
    from torch import nn
    from torch.utils.data import DataLoader

    _TORCH_AVAILABLE = True
except Exception:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    DataLoader = None  # type: ignore[assignment,misc]


def _require_torch() -> None:
    if not _TORCH_AVAILABLE:
        raise RuntimeError("torch is required for training")


def set_seed(seed: int) -> None:
    _require_torch()
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _make_scaler() -> Any:
    amp = getattr(torch, "amp", None)
    if amp is not None and hasattr(amp, "GradScaler"):
        return amp.GradScaler("cuda")
    return torch.cuda.amp.GradScaler()


def _autocast_cuda() -> Any:
    amp = getattr(torch, "amp", None)
    if amp is not None and hasattr(amp, "autocast"):
        return amp.autocast(device_type="cuda")
    return torch.cuda.amp.autocast()


class Trainer:
    """Minimal but robust training driver for segmentation models."""

    def __init__(
        self,
        model: Any,
        config: TrainingConfig | None = None,
        optimizer: Any = None,
        loss_fn: Any = None,
        scheduler: Any = None,
    ) -> None:
        _require_torch()
        self.config = config or TrainingConfig()
        self.device = select_device(self.config.device)
        set_seed(self.config.seed)
        self.model = model.to(self.device)
        if optimizer is None:
            optimizer = torch.optim.AdamW(  # type: ignore[attr-defined]
                self.model.parameters(),
                lr=self.config.learning_rate,
                weight_decay=self.config.weight_decay,
            )
        self.optimizer = optimizer
        if loss_fn is None:
            from skerry6.models.unetbaseline import dice_loss

            def _loss(logits: Any, targets: Any) -> Any:
                return dice_loss(logits, targets)

            loss_fn = _loss
        self.loss_fn = loss_fn
        self.scheduler = scheduler
        self.use_amp = bool(self.config.mixed_precision and self.device == "cuda" and torch.cuda.is_available())
        self.scaler = _make_scaler() if self.use_amp else None
        self.history: list[dict[str, Any]] = []

    def _move(self, batch: Any) -> tuple[Any, Any]:
        images, masks = batch
        return images.to(self.device, non_blocking=True), masks.to(self.device, non_blocking=True)

    def train_epoch(self, loader: Any) -> dict[str, float]:
        self.model.train()
        total_loss = 0.0
        total_dice = 0.0
        count = 0
        for batch in loader:
            images, masks = self._move(batch)
            self.optimizer.zero_grad(set_to_none=True)
            if self.use_amp:
                with _autocast_cuda():
                    logits = self.model(images)
                    loss = self.loss_fn(logits, masks)
                assert self.scaler is not None
                self.scaler.scale(loss).backward()
                if self.config.grad_clip is not None:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                logits = self.model(images)
                loss = self.loss_fn(logits, masks)
                loss.backward()
                if self.config.grad_clip is not None:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip)
                self.optimizer.step()
            if self.scheduler is not None:
                self.scheduler.step()
            total_loss += float(loss.detach().item())
            total_dice += dice_coefficient(logits.detach(), masks)
            count += 1
        if count == 0:
            return {"loss": 0.0, "dice": 0.0, "batches": 0}
        return {"loss": total_loss / count, "dice": total_dice / count, "batches": count}

    def validate(self, loader: Any) -> dict[str, float]:
        _require_torch()
        self.model.eval()
        total_loss = 0.0
        total_dice = 0.0
        total_iou = 0.0
        count = 0
        with torch.no_grad():
            for batch in loader:
                images, masks = self._move(batch)
                logits = self.model(images)
                loss = self.loss_fn(logits, masks)
                total_loss += float(loss.detach().item())
                total_dice += dice_coefficient(logits, masks)
                total_iou += iou_score(logits, masks)
                count += 1
        if count == 0:
            return {"loss": 0.0, "dice": 0.0, "iou": 0.0, "batches": 0}
        return {
            "loss": total_loss / count,
            "dice": total_dice / count,
            "iou": total_iou / count,
            "batches": count,
        }

    def fit(
        self,
        train_loader: Any,
        val_loader: Any = None,
        epochs: int | None = None,
    ) -> list[dict[str, Any]]:
        epochs = epochs if epochs is not None else self.config.epochs
        for epoch in range(1, epochs + 1):
            train_metrics = self.train_epoch(train_loader)
            record: dict[str, Any] = {"epoch": epoch, "train": train_metrics}
            if val_loader is not None:
                record["val"] = self.validate(val_loader)
            self.history.append(record)
            if self.config.log_every > 0 and epoch % self.config.log_every == 0:
                msg = f"epoch {epoch}/{epochs} train_loss={train_metrics['loss']:.4f} train_dice={train_metrics['dice']:.4f}"
                if val_loader is not None:
                    msg += f" val_dice={record['val']['dice']:.4f}"
                print(msg)
            if self.config.checkpoint_dir is not None:
                self.save_checkpoint(Path(self.config.checkpoint_dir) / f"checkpoint_epoch_{epoch}.pt")
        return self.history

    def save_checkpoint(self, path: Any) -> None:
        _require_torch()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "epoch": len(self.history),
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "history": self.history,
            "config": self.config.__dict__,
        }
        if self.scaler is not None:
            payload["scaler_state_dict"] = self.scaler.state_dict()
        torch.save(payload, path)

    def load_checkpoint(self, path: Any, strict: bool = True) -> dict[str, Any]:
        _require_torch()
        payload = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(payload["model_state_dict"], strict=strict)
        if "optimizer_state_dict" in payload:
            self.optimizer.load_state_dict(payload["optimizer_state_dict"])
            for state in self.optimizer.state.values():
                for key, value in state.items():
                    if torch.is_tensor(value):
                        state[key] = value.to(self.device)
        if self.scaler is not None and "scaler_state_dict" in payload:
            self.scaler.load_state_dict(payload["scaler_state_dict"])
        if "history" in payload:
            self.history = payload["history"]
        result: dict[str, Any] = payload
        return result