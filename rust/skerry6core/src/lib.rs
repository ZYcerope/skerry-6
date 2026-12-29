pub mod geometry;
pub mod masks;
pub mod tiling;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CoreError {
    InvalidDimensions,
    InvalidTileSize,
    InvalidOverlap,
    InvalidMaxTiles,
    TileLimitExceeded { count: usize, max: usize },
    InvalidBox,
    InvalidMaskSize,
    InvalidRle,
}

impl std::fmt::Display for CoreError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CoreError::InvalidDimensions => write!(formatter, "dimensions must be positive"),
            CoreError::InvalidTileSize => write!(formatter, "tile size must be positive"),
            CoreError::InvalidOverlap => write!(formatter, "overlap must be in [0, tile_size)"),
            CoreError::InvalidMaxTiles => write!(formatter, "max_tiles must be positive"),
            CoreError::TileLimitExceeded { count, max } => {
                write!(formatter, "tile count {count} exceeds max {max}")
            }
            CoreError::InvalidBox => write!(formatter, "box coordinates are invalid"),
            CoreError::InvalidMaskSize => write!(formatter, "mask size is invalid"),
            CoreError::InvalidRle => write!(formatter, "rle payload is inconsistent"),
        }
    }
}

impl std::error::Error for CoreError {}
