from __future__ import annotations

from typing import Any

from skerry6.utils.errors import InputValidationError

DEFECT_TAXONOMY_VERSION = "1.0.0"

TAXONOMY: dict[str, dict[str, Any]] = {
    "crack_visible": {
        "family": "crack",
        "inclusion": "narrow linear discontinuity visible on the surface",
        "exclusion": "shadow edges, joints, or drawn markings that do not follow surface discontinuities",
        "borderline": "hairline features below the declared minimum width at the measured ground sampling distance",
        "suitable_materials": ["concrete", "masonry", "pavement", "asphalt", "plaster"],
    },
    "crack_network_visible": {
        "family": "crack",
        "inclusion": "connected network of multiple visible cracks over a surface region",
        "exclusion": "single linear crack with no branching",
        "borderline": "two intersecting cracks on a small region",
        "suitable_materials": ["concrete", "masonry", "pavement", "plaster"],
    },
    "spalling_visible": {
        "family": "material_loss",
        "inclusion": "surface layer loss exposing coarse aggregate or substrate",
        "exclusion": "surface staining without visible material loss",
        "borderline": "shallow scaling near a corner or edge",
        "suitable_materials": ["concrete", "masonry"],
    },
    "scaling_visible": {
        "family": "material_loss",
        "inclusion": "thin flaking or peeling of the surface layer",
        "exclusion": "paint delamination limited to a coating layer",
        "borderline": "shallow surface erosion",
        "suitable_materials": ["concrete", "masonry", "render"],
    },
    "surface_corrosion_stain": {
        "family": "deposit",
        "inclusion": "visible rust or corrosion product staining on the surface",
        "exclusion": "paint color or mineral deposits that are not corrosion stains",
        "borderline": "light discoloration near reinforcement or fixtures",
        "suitable_materials": ["concrete", "steel", "masonry"],
    },
    "coating_failure_visible": {
        "family": "coating",
        "inclusion": "visible blistering, peeling, or cracking of a surface coating",
        "exclusion": "intentional pattern or color variation",
        "borderline": "isolated pinhole or small blister",
        "suitable_materials": ["coated_concrete", "coated_steel", "painted_surface"],
    },
    "moisture_stain_visible": {
        "family": "deposit",
        "inclusion": "darkened or discolored area consistent with visible moisture staining",
        "exclusion": "measured moisture content, leaks, or subsurface water claims",
        "borderline": "uniform shadow or low-light region",
        "suitable_materials": ["concrete", "masonry", "roof", "pavement"],
    },
    "efflorescence_visible": {
        "family": "deposit",
        "inclusion": "white crystalline deposit visible on the surface",
        "exclusion": "glare, paint, or dust",
        "borderline": "thin white film near joints",
        "suitable_materials": ["concrete", "masonry"],
    },
    "exposed_aggregate_visible": {
        "family": "material_loss",
        "inclusion": "coarse aggregate visible where the surface layer is absent",
        "exclusion": "decorative exposed-aggregate finish",
        "borderline": "localized small patch near an edge",
        "suitable_materials": ["concrete", "pavement"],
    },
    "joint_sealant_failure_visible": {
        "family": "joint",
        "inclusion": "visible gap, separation, or loss in joint sealant",
        "exclusion": "joint without sealant by design",
        "borderline": "surface depression without visible open gap",
        "suitable_materials": ["pavement", "concrete", "facade"],
    },
    "surface_deformation_visible": {
        "family": "geometry",
        "inclusion": "visible surface distortion or deflection under oblique lighting",
        "exclusion": "perspective distortion or lens distortion without calibration",
        "borderline": "subtle waviness that may be lighting artifact",
        "suitable_materials": ["pavement", "metal", "facade"],
    },
    "vegetation_intrusion_visible": {
        "family": "site",
        "inclusion": "visible vegetation on the asset surface or in a drainage path",
        "exclusion": "landscaping adjacent to the asset",
        "borderline": "small weeds in a joint",
        "suitable_materials": ["concrete", "pavement", "drainage", "masonry"],
    },
    "drainage_obstruction_visible": {
        "family": "site",
        "inclusion": "visible debris or blockage in a drainage feature",
        "exclusion": "subsurface blockage or flow capacity inference",
        "borderline": "light sediment deposit",
        "suitable_materials": ["drainage", "pavement", "roof"],
    },
    "unknown_surface_anomaly": {
        "family": "unknown",
        "inclusion": "visible surface deviation not matched to a named class",
        "exclusion": "any claim about material condition or cause",
        "borderline": "any feature with uncertain label assignment",
        "suitable_materials": ["any"],
    },
}

TAXONOMY_LABELS: tuple[str, ...] = tuple(TAXONOMY.keys())
NON_CLAIMS = (
    "labels are visual screening categories only",
    "crack depth, internal condition, and structural capacity are not assessed",
    "all consequential findings require qualified human review",
)


def normalize_label(label: str) -> str:
    return label.strip().lower().replace(" ", "_").replace("-", "_")


def validate_label(label: str, *, strict: bool = True) -> str:
    normalized = normalize_label(label)
    if normalized not in TAXONOMY:
        if strict:
            raise InputValidationError("label is not in the defect taxonomy", stage="taxonomy", details={"label": label})
        return "unknown_surface_anomaly"
    return normalized


def taxonomy_records() -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for index, (label, entry) in enumerate(TAXONOMY.items()):
        record = dict(entry)
        record["class_id"] = index
        record["label"] = label
        record["taxonomy_version"] = DEFECT_TAXONOMY_VERSION
        record["visual_only"] = True
        records.append(record)
    return records


def taxonomy_document() -> dict[str, Any]:
    return {
        "taxonomy_version": DEFECT_TAXONOMY_VERSION,
        "labels": taxonomy_records(),
        "visual_only": True,
        "non_claims": list(NON_CLAIMS),
    }
