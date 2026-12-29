# Geospatial Association

## Principle

An image observation has a world coordinate only when the chain of evidence supports it: valid calibration, camera pose, scene geometry or reference surface, coordinate reference system, and an uncertainty model with control provenance. Otherwise the bundle keeps image-space evidence and lists reason codes.

## CRS support

- EPSG identifiers are parsed and range-checked.
- Built-in transforms: EPSG:4326 to EPSG:3857 and reverse, via spherical Web Mercator formulas.
- UTM north and south zones are recognized as projected metric CRS.
- Other CRS pairs require `pyproj`; without it a typed `GeospatialError` is raised.
- WKT strings are accepted as references but not transformed without `pyproj`.

## Transform chains

`TransformChain` records source CRS, target CRS, and method for each step. Non-contiguous steps are rejected.

## Association prerequisites

`associate_pixel_points` returns unavailable when any of these is missing:

- calibration
- validated calibration with held-out evidence
- camera pose
- scene geometry or reference plane
- source CRS
- positive horizontal uncertainty
- control or checkpoint provenance

It also rejects local metric CRS to geographic CRS shortcuts that lack a datum transform, and geometry rejections such as rays parallel to the plane.

## Precision formatting

Output precision is derived from stated uncertainty. A 0.5 m uncertainty is formatted to two decimals, not six.

## Camera tags

EXIF or GNSS camera position is recorded as `camera_position_not_object_position` with `is_object_coordinate: false`.

## Validation guidance

Use independent checkpoints, not the control points used in optimization. Report RMSE, sample count, horizontal and vertical components, CRS, datum, and whether accuracy is relative or absolute. A planar homography is not valid for vertical walls, sloped roofs, or multi-level structures.
