from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class ModelProfile(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    profile_id: str = Field(min_length=1)
    task: str = Field(min_length=1)
    backend: str = Field(min_length=1)
    experimental: bool = False
    input_width: int = Field(gt=0)
    input_height: int = Field(gt=0)
    min_short_edge_px: int = Field(gt=0)
    min_defect_pixels_at_input: float = Field(gt=0.0)
    resolution_floor_px: int = Field(gt=0)
    memory_estimate_mb: int = Field(ge=0)
    precision: str = "fp32"
    notes: str = ""


PROFILES: tuple[ModelProfile, ...] = (
    ModelProfile(
        profile_id="reference_surface_cpu",
        task="surface_segmentation",
        backend="reference",
        experimental=False,
        input_width=640,
        input_height=640,
        min_short_edge_px=320,
        min_defect_pixels_at_input=3.0,
        resolution_floor_px=2,
        memory_estimate_mb=256,
        notes="deterministic local-contrast baseline; not a trained model",
    ),
    ModelProfile(
        profile_id="reference_detection_cpu",
        task="object_detection",
        backend="reference",
        experimental=False,
        input_width=640,
        input_height=640,
        min_short_edge_px=320,
        min_defect_pixels_at_input=3.0,
        resolution_floor_px=2,
        memory_estimate_mb=256,
        notes="deterministic reference detection backend",
    ),
    ModelProfile(
        profile_id="anomaly_reference_cpu",
        task="anomaly_localization",
        backend="reference_anomaly_baseline",
        experimental=True,
        input_width=640,
        input_height=640,
        min_short_edge_px=320,
        min_defect_pixels_at_input=3.0,
        resolution_floor_px=2,
        memory_estimate_mb=256,
        notes="uncalibrated anomaly score baseline",
    ),
    ModelProfile(
        profile_id="rfdetr_small_cpu",
        task="object_detection",
        backend="rfdetr",
        experimental=True,
        input_width=640,
        input_height=640,
        min_short_edge_px=640,
        min_defect_pixels_at_input=4.0,
        resolution_floor_px=3,
        memory_estimate_mb=2048,
        notes="requires rfdetr package and approved Apache-2.0 weights; weights not shipped",
    ),
    ModelProfile(
        profile_id="anomalib_efficientad_gpu",
        task="anomaly_localization",
        backend="anomalib-efficiency",
        experimental=True,
        input_width=640,
        input_height=640,
        min_short_edge_px=640,
        min_defect_pixels_at_input=4.0,
        resolution_floor_px=3,
        memory_estimate_mb=4096,
        notes="optional experimental anomalib path; requires validated scorer and license review",
    ),
)


def list_profiles() -> list[dict[str, Any]]:
    return [profile.model_dump() for profile in PROFILES]


def select_profile(
    task: str,
    input_width: int,
    input_height: int,
    *,
    available_memory_mb: int | None = None,
    required_min_defect_pixels: float = 2.0,
    allow_experimental: bool = False,
) -> dict[str, Any]:
    if input_width <= 0 or input_height <= 0:
        return {"status": "unsupported", "reason_codes": ["invalid_input_dimensions"], "selected": None, "evaluated_profiles": []}
    if required_min_defect_pixels <= 0:
        return {"status": "unsupported", "reason_codes": ["invalid_defect_requirement"], "selected": None, "evaluated_profiles": []}
    rejected: list[dict[str, Any]] = []
    candidates: list[ModelProfile] = []
    short_edge = min(input_width, input_height)
    long_edge = max(input_width, input_height)
    for profile in PROFILES:
        reasons: list[str] = []
        if profile.task != task:
            reasons.append("task_mismatch")
        if profile.experimental and not allow_experimental:
            reasons.append("experimental_disabled")
        if short_edge < profile.min_short_edge_px:
            reasons.append("input_below_profile_min_short_edge")
        if available_memory_mb is not None and profile.memory_estimate_mb > available_memory_mb:
            reasons.append("memory_budget_exceeded")
        scale = min(1.0, float(max(input_width, input_height)) / float(max(profile.input_width, profile.input_height)))
        effective_defect_px = profile.min_defect_pixels_at_input * scale
        if effective_defect_px < required_min_defect_pixels:
            reasons.append("defect_resolution_below_requirement")
        if profile.resolution_floor_px > max(1, short_edge // max(1, int(required_min_defect_pixels))):
            reasons.append("resolution_floor_violated")
        if reasons:
            rejected.append({"profile_id": profile.profile_id, "reason_codes": reasons})
            continue
        candidates.append(profile)
    if not candidates:
        codes = sorted({code for item in rejected for code in item["reason_codes"]})
        return {
            "status": "unsupported",
            "reason_codes": codes,
            "selected": None,
            "evaluated_profiles": rejected,
            "policy": "deterministic_no_silent_resolution_downgrade",
            "long_edge": long_edge,
        }
    candidates.sort(key=lambda item: (item.memory_estimate_mb, item.profile_id))
    chosen = candidates[0]
    return {
        "status": "selected",
        "reason_codes": [],
        "selected": chosen.model_dump(),
        "candidates": [item.profile_id for item in candidates],
        "evaluated_profiles": rejected,
        "policy": "deterministic_no_silent_resolution_downgrade",
        "required_min_defect_pixels": float(required_min_defect_pixels),
    }
