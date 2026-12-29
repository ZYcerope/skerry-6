# Camera Calibration and Geometry

## Coordinate spaces

| Space | Meaning | Units |
|---|---|---|
| Source pixel | Stored image pixels before orientation | pixel |
| Oriented pixel | Working image pixels after EXIF orientation | pixel |
| Undistorted pixel | Pixels after lens model inversion | pixel |
| Camera | `x` right, `y` down, `z` forward | metres or unitless |
| Local site | Metric local frame with declared CRS | metre |
| Geographic / projected | CRS-declared coordinates | degree or metre |

Values named `pixel_xy`, `camera_xyz`, and `projected_xy` keep the frame explicit. `world_position` is not used without transform provenance.

## Calibration record

`CameraCalibration` stores intrinsics, distortion model and coefficients, resolution, board metadata, image count, reprojection statistics (mean, median, p95, maximum), tool version, status, and held-out validation flag.

Validation rules:

- Intrinsics must be 3x3 with positive focal lengths, zero skew, unit bottom-right, principal point inside the image.
- Distortion-free model must have no coefficients.
- `plumb_bob` accepts 0, 4, 5, 8, 12, or 14 coefficients; `fisheye` requires 4.
- Reprojection statistics must be ordered.
- Metric eligibility requires `status == "validated"`, held-out validation, at least 10 images, and acceptable errors.

A calibration scaled to another resolution becomes `provisional` and loses held-out validation.

## Distortion

`distort_points` and `undistort_points` support Brown-Conrady (`k1, k2, p1, p2, k3`) and equidistant fisheye point models. Undistortion uses fixed-point iteration with tolerance. A distortion-free model is an exact identity.

## Pose

`RigidTransform` stores a proper rotation and translation. It validates orthonormality, determinant `+1`, and finiteness. Euler construction uses `zyx` intrinsic order. Composition, inversion, and application are tested.

## Pixel to world

`pixel_to_world_on_plane` requires a validated calibration, a camera-to-world transform, and a reference plane. It intersects world rays with the plane. Rays parallel to the plane, rays behind the camera, and unvalidated calibrations are rejected.

## Measurement limits

- Pixels alone are not a physical length.
- A homography or plane intersection is valid only on the modeled plane.
- `metric_from_pixels` returns `unavailable` unless a positive scale and provenance are supplied.
- Report uncertainty and method; never imply survey-grade accuracy.
