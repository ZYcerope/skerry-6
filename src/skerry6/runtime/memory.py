from __future__ import annotations

from dataclasses import dataclass

from skerry6.utils.errors import ResourceLimitError


@dataclass(frozen=True)
class MemoryBudget:
    max_decoded_bytes: int
    max_working_bytes: int

    def check(self, required_bytes: int, label: str) -> None:
        if required_bytes > self.max_working_bytes:
            raise ResourceLimitError(
                "working memory budget exceeded",
                stage="memory",
                details={"label": label, "required_bytes": required_bytes, "budget_bytes": self.max_working_bytes},
            )


def decoded_image_bytes(width: int, height: int, channels: int = 3, bytes_per_channel: int = 1) -> int:
    return int(width) * int(height) * int(channels) * int(bytes_per_channel)


def estimate_tiled_peak_bytes(width: int, height: int, tile_size: int, channels: int = 3, probability_bytes: int = 4) -> int:
    return width * height * probability_bytes + tile_size * tile_size * channels * 4
