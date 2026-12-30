# Product Definition

## Product

Skerry-6 is a camera-first computer vision and geospatial evidence engine for visible object inspection and built-environment documentation.

## Primary users

- Computer vision engineers evaluating inspection models.
- Geospatial engineers associating images with coordinate reference systems.
- Surveyors reviewing limits of image-derived spatial information.
- Construction and infrastructure professionals documenting visible conditions.
- Research teams building surface anomaly datasets.
- Engineers integrating inspection outputs into other systems.

## Core use cases

1. Validate and document a captured image or frame.
2. Report task-specific image quality limits before expensive inference.
3. Produce candidate visible anomaly regions with explicit uncertainty language.
4. Preserve provenance from source asset to derived evidence.
5. Associate image observations with world coordinates only when geometry is defensible.

## Non-goals

- Flight control, drone autopilot, mission planning, camera actuation, or targeting.
- Structural certification, safety grading, crack depth, material strength, or subsurface measurement.
- User interfaces of any kind.
- YOLO-family models.
- Automatic download or upload of private data.

## Success criteria for 0.2.22

- A tested CPU vertical slice from image input to validated evidence bundle.
- Explicit capability status that matches code and tests.
- No fabricated benchmarks, tags, or accuracy claims.
