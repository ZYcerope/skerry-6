use crate::CoreError;

pub fn encode_rle(mask: &[bool]) -> Vec<usize> {
    if mask.is_empty() {
        return Vec::new();
    }
    let mut counts: Vec<usize> = Vec::new();
    let mut current = false;
    let mut run = 0usize;
    for value in mask {
        if *value == current {
            run += 1;
        } else {
            counts.push(run);
            current = *value;
            run = 1;
        }
    }
    counts.push(run);
    counts
}

pub fn decode_rle(counts: &[usize], size: usize) -> Result<Vec<bool>, CoreError> {
    if size == 0 {
        return Err(CoreError::InvalidMaskSize);
    }
    let total: usize = counts.iter().sum();
    if total != size {
        return Err(CoreError::InvalidRle);
    }
    let mut output: Vec<bool> = Vec::with_capacity(size);
    let mut current = false;
    for count in counts {
        for _ in 0..*count {
            output.push(current);
        }
        current = !current;
    }
    Ok(output)
}

pub fn count_true(mask: &[bool]) -> usize {
    mask.iter().filter(|value| **value).count()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rle_round_trip_preserves_mask() {
        let mask = vec![
            false, false, true, true, true, false, true, false, false, true,
        ];
        let counts = encode_rle(&mask);
        let decoded = decode_rle(&counts, mask.len()).unwrap();
        assert_eq!(decoded, mask);
    }

    #[test]
    fn empty_mask_encodes_to_empty_counts() {
        assert!(encode_rle(&[]).is_empty());
    }

    #[test]
    fn inconsistent_counts_are_rejected() {
        assert_eq!(decode_rle(&[2, 3], 4).unwrap_err(), CoreError::InvalidRle);
    }

    #[test]
    fn counts_true_pixels() {
        assert_eq!(count_true(&[true, false, true]), 2);
    }
}
