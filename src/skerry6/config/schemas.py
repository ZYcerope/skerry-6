from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class ConfigEnvelope(BaseModel):
    model_config = ConfigDict(extra="forbid")

    config_version: str = Field(default="1.0.0")
    task: str
    values: dict[str, Any] = Field(default_factory=dict)
