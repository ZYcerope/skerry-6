# Training

GPU-ready segmentation training with mixed precision and checkpoint resume.

| File | Role |
|---|---|
| `config.py` | Training configuration dataclass |
| `dataset.py` | Image and mask dataset plus directory pair loader |
| `metrics.py` | Dice and IoU metrics |
| `trainer.py` | Training loop, mixed precision, validation, and checkpoints |
