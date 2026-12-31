from __future__ import annotations

import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from skerry6.models.unetbaseline import build_compact_unet, dice_loss  # noqa: E402
from skerry6.training import ImageMaskDataset, Trainer, TrainingConfig, load_image_mask_pairs  # noqa: E402


def test_dice_loss_shapes():
    logits = torch.zeros(2, 1, 8, 8)
    targets = torch.zeros(2, 8, 8)
    loss = dice_loss(logits, targets)
    assert torch.isfinite(loss)


def test_dataset_and_training_step():
    imgs = [torch.rand(3, 16, 16) * 255 for _ in range(4)]
    msks = [torch.zeros(16, 16) for _ in range(4)]
    ds = ImageMaskDataset(imgs, msks, image_size=16)
    assert len(ds) == 4
    x, y = ds[0]
    assert x.shape == (3, 16, 16)
    assert y.shape == (1, 16, 16)
    from torch.utils.data import DataLoader

    loader = DataLoader(ds, batch_size=2)
    model = build_compact_unet(base_channels=4)
    trainer = Trainer(model, TrainingConfig(epochs=1, device="cpu", mixed_precision=False))
    metrics = trainer.train_epoch(loader)
    assert metrics["batches"] == 2
    assert "loss" in metrics


def test_checkpoint_roundtrip(tmp_path):
    imgs = [torch.rand(3, 16, 16) * 255 for _ in range(4)]
    msks = [torch.zeros(16, 16) for _ in range(4)]
    ds = ImageMaskDataset(imgs, msks, image_size=16)
    from torch.utils.data import DataLoader

    loader = DataLoader(ds, batch_size=2)
    model = build_compact_unet(base_channels=4)
    trainer = Trainer(model, TrainingConfig(epochs=1, device="cpu", mixed_precision=False, checkpoint_dir=str(tmp_path)))
    trainer.fit(loader, epochs=1)
    ckpt = tmp_path / "checkpoint_epoch_1.pt"
    assert ckpt.exists()
    trainer2 = Trainer(build_compact_unet(base_channels=4), TrainingConfig(epochs=1, device="cpu", mixed_precision=False))
    trainer2.load_checkpoint(ckpt)
    assert len(trainer2.history) == 1


def test_odd_input_and_batch_size_one():
    model = build_compact_unet(base_channels=4)
    model.train()
    out = model(torch.randn(1, 3, 7, 9))
    assert out.shape == (1, 1, 7, 9)
    loss = dice_loss(out, torch.zeros(1, 7, 9))
    loss.backward()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device not available")
def test_cuda_mixed_precision_step_and_checkpoint(tmp_path):
    from torch.utils.data import DataLoader

    imgs = [torch.rand(3, 32, 32) * 255 for _ in range(2)]
    msks = [torch.zeros(32, 32) for _ in range(2)]
    ds = ImageMaskDataset(imgs, msks, image_size=32)
    loader = DataLoader(ds, batch_size=2)
    config = TrainingConfig(epochs=1, device="cuda", mixed_precision=True, checkpoint_dir=str(tmp_path))
    model = build_compact_unet(base_channels=4)
    trainer = Trainer(model, config)
    assert trainer.device == "cuda"
    assert trainer.use_amp
    metrics = trainer.train_epoch(loader)
    assert metrics["batches"] == 1
    assert math.isfinite(metrics["loss"])
    ckpt = tmp_path / "gpu_checkpoint.pt"
    trainer.save_checkpoint(ckpt)
    trainer2 = Trainer(build_compact_unet(base_channels=4), TrainingConfig(epochs=1, device="cuda", mixed_precision=True))
    trainer2.load_checkpoint(ckpt)
    assert trainer2.scaler is not None
    trainer2.model.eval()
    with torch.no_grad():
        out = trainer2.model(torch.rand(1, 3, 32, 32, device="cuda"))
    assert out.shape == (1, 1, 32, 32)
    assert torch.isfinite(out).all()


def test_load_image_mask_pairs(tmp_path):
    from PIL import Image

    img_dir = tmp_path / "images"
    msk_dir = tmp_path / "masks"
    img_dir.mkdir()
    msk_dir.mkdir()
    arr = (np.random.rand(8, 8, 3) * 255).astype("uint8")
    Image.fromarray(arr).save(img_dir / "a.png")
    Image.fromarray(np.zeros((8, 8), dtype="uint8")).save(msk_dir / "a.png")
    images, masks = load_image_mask_pairs(img_dir, msk_dir)
    assert len(images) == 1
    assert len(masks) == 1