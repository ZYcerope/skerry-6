use crate::CoreError;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Tile {
    pub index: usize,
    pub x: i64,
    pub y: i64,
    pub width: i64,
    pub height: i64,
}

impl Tile {
    pub fn x_max(&self) -> i64 {
        self.x + self.width
    }

    pub fn y_max(&self) -> i64 {
        self.y + self.height
    }
}

fn axis_starts(length: i64, tile: i64, overlap: i64) -> Vec<i64> {
    if length <= tile {
        return vec![0];
    }
    let step = tile - overlap;
    let mut starts: Vec<i64> = Vec::new();
    let mut position = 0;
    while position <= length - tile {
        starts.push(position);
        position += step;
    }
    let last = length - tile;
    if starts.last().copied() != Some(last) {
        starts.push(last);
    }
    starts
}

pub fn plan_tiles(
    width: i64,
    height: i64,
    tile_size: i64,
    overlap: i64,
    max_tiles: usize,
) -> Result<Vec<Tile>, CoreError> {
    if width <= 0 || height <= 0 {
        return Err(CoreError::InvalidDimensions);
    }
    if tile_size <= 0 {
        return Err(CoreError::InvalidTileSize);
    }
    if overlap < 0 || overlap >= tile_size {
        return Err(CoreError::InvalidOverlap);
    }
    if max_tiles == 0 {
        return Err(CoreError::InvalidMaxTiles);
    }
    let x_starts = axis_starts(width, tile_size, overlap);
    let y_starts = axis_starts(height, tile_size, overlap);
    let count = x_starts
        .len()
        .checked_mul(y_starts.len())
        .ok_or(CoreError::TileLimitExceeded {
            count: usize::MAX,
            max: max_tiles,
        })?;
    if count > max_tiles {
        return Err(CoreError::TileLimitExceeded {
            count,
            max: max_tiles,
        });
    }
    let mut tiles = Vec::with_capacity(count);
    let mut index = 0;
    for y in &y_starts {
        for x in &x_starts {
            tiles.push(Tile {
                index,
                x: *x,
                y: *y,
                width: tile_size.min(width - *x),
                height: tile_size.min(height - *y),
            });
            index += 1;
        }
    }
    Ok(tiles)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn small_image_yields_single_tile() {
        let tiles = plan_tiles(300, 200, 640, 96, 16).unwrap();
        assert_eq!(tiles.len(), 1);
        assert_eq!(
            tiles[0],
            Tile {
                index: 0,
                x: 0,
                y: 0,
                width: 300,
                height: 200
            }
        );
    }

    #[test]
    fn non_divisible_dimensions_cover_last_strip() {
        let tiles = plan_tiles(1000, 700, 640, 64, 16).unwrap();
        assert_eq!(tiles.len(), 4);
        let max_x = tiles.iter().map(|t| t.x_max()).max().unwrap();
        let max_y = tiles.iter().map(|t| t.y_max()).max().unwrap();
        assert_eq!(max_x, 1000);
        assert_eq!(max_y, 700);
    }

    #[test]
    fn tile_limit_is_enforced() {
        let error = plan_tiles(5000, 5000, 640, 64, 4).unwrap_err();
        assert!(matches!(error, CoreError::TileLimitExceeded { .. }));
    }

    #[test]
    fn invalid_overlap_is_rejected() {
        assert_eq!(
            plan_tiles(100, 100, 64, 64, 4).unwrap_err(),
            CoreError::InvalidOverlap
        );
    }

}
