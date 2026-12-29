use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use skerry6core::geometry::{clip_box, iou};
use skerry6core::masks::{count_true, decode_rle, encode_rle};
use skerry6core::tiling::plan_tiles;
use skerry6core::CoreError;

fn map_error(error: CoreError) -> PyErr {
    match error {
        CoreError::TileLimitExceeded { .. } => PyRuntimeError::new_err(error.to_string()),
        CoreError::InvalidDimensions
        | CoreError::InvalidTileSize
        | CoreError::InvalidOverlap
        | CoreError::InvalidMaxTiles
        | CoreError::InvalidBox
        | CoreError::InvalidMaskSize
        | CoreError::InvalidRle => PyValueError::new_err(error.to_string()),
    }
}

#[pyfunction]
fn backend_name() -> &'static str {
    "rust"
}

type TileTuple = (usize, i64, i64, i64, i64);

#[pyfunction]
fn plan_tiles_native(
    width: i64,
    height: i64,
    tile_size: i64,
    overlap: i64,
    max_tiles: usize,
) -> PyResult<Vec<TileTuple>> {
    let tiles = plan_tiles(width, height, tile_size, overlap, max_tiles).map_err(map_error)?;
    Ok(tiles
        .into_iter()
        .map(|tile| (tile.index, tile.x, tile.y, tile.width, tile.height))
        .collect())
}

#[pyfunction]
fn box_iou_native(a: (f64, f64, f64, f64), b: (f64, f64, f64, f64)) -> f64 {
    iou(a, b)
}

#[pyfunction]
fn clip_box_native(
    x_min: f64,
    y_min: f64,
    x_max: f64,
    y_max: f64,
    width: f64,
    height: f64,
) -> PyResult<((f64, f64, f64, f64), bool)> {
    clip_box((x_min, y_min, x_max, y_max), width, height).map_err(map_error)
}

#[pyfunction]
fn encode_rle_native(mask: Vec<bool>) -> Vec<usize> {
    encode_rle(&mask)
}

#[pyfunction]
fn decode_rle_native(counts: Vec<usize>, size: usize) -> PyResult<Vec<bool>> {
    decode_rle(&counts, size).map_err(map_error)
}

#[pyfunction]
fn count_true_native(mask: Vec<bool>) -> usize {
    count_true(&mask)
}

#[pymodule]
fn skerry6native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(backend_name, module)?)?;
    module.add_function(wrap_pyfunction!(plan_tiles_native, module)?)?;
    module.add_function(wrap_pyfunction!(box_iou_native, module)?)?;
    module.add_function(wrap_pyfunction!(clip_box_native, module)?)?;
    module.add_function(wrap_pyfunction!(encode_rle_native, module)?)?;
    module.add_function(wrap_pyfunction!(decode_rle_native, module)?)?;
    module.add_function(wrap_pyfunction!(count_true_native, module)?)?;
    module.add("__version__", "0.2.20")?;
    Ok(())
}
