use crate::CoreError;

pub type BoxRect = (f64, f64, f64, f64);

pub fn box_area(b: BoxRect) -> f64 {
    (b.2 - b.0).max(0.0) * (b.3 - b.1).max(0.0)
}

pub fn intersection_area(a: BoxRect, b: BoxRect) -> f64 {
    let x_min = a.0.max(b.0);
    let y_min = a.1.max(b.1);
    let x_max = a.2.min(b.2);
    let y_max = a.3.min(b.3);
    if x_max <= x_min || y_max <= y_min {
        return 0.0;
    }
    (x_max - x_min) * (y_max - y_min)
}

pub fn iou(a: BoxRect, b: BoxRect) -> f64 {
    let intersection = intersection_area(a, b);
    if intersection <= 0.0 {
        return 0.0;
    }
    let union = box_area(a) + box_area(b) - intersection;
    if union <= 0.0 {
        0.0
    } else {
        intersection / union
    }
}

pub fn clip_box(b: BoxRect, width: f64, height: f64) -> Result<(BoxRect, bool), CoreError> {
    if !(b.0.is_finite() && b.1.is_finite() && b.2.is_finite() && b.3.is_finite()) {
        return Err(CoreError::InvalidBox);
    }
    if !(width.is_finite() && height.is_finite()) || width <= 0.0 || height <= 0.0 {
        return Err(CoreError::InvalidBox);
    }
    if b.2 <= b.0 || b.3 <= b.1 {
        return Err(CoreError::InvalidBox);
    }
    let clipped = (
        b.0.clamp(0.0, width),
        b.1.clamp(0.0, height),
        b.2.clamp(0.0, width),
        b.3.clamp(0.0, height),
    );
    if clipped.2 <= clipped.0 || clipped.3 <= clipped.1 {
        return Err(CoreError::InvalidBox);
    }
    let changed = clipped != b;
    Ok((clipped, changed))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identical_boxes_have_unit_iou() {
        let a = (0.0, 0.0, 10.0, 10.0);
        assert!((iou(a, a) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn disjoint_boxes_have_zero_iou() {
        let a = (0.0, 0.0, 10.0, 10.0);
        let b = (20.0, 20.0, 30.0, 30.0);
        assert_eq!(iou(a, b), 0.0);
    }

    #[test]
    fn clipping_detects_change() {
        let (box_out, changed) = clip_box((-5.0, -5.0, 15.0, 15.0), 10.0, 10.0).unwrap();
        assert!(changed);
        assert_eq!(box_out, (0.0, 0.0, 10.0, 10.0));
    }

    #[test]
    fn fully_outside_box_is_rejected() {
        assert_eq!(
            clip_box((20.0, 20.0, 30.0, 30.0), 10.0, 10.0).unwrap_err(),
            CoreError::InvalidBox
        );
    }

    #[test]
    fn non_finite_canvas_is_rejected() {
        assert_eq!(
            clip_box((0.0, 0.0, 5.0, 5.0), f64::NAN, 10.0).unwrap_err(),
            CoreError::InvalidBox
        );
        assert_eq!(
            clip_box((0.0, 0.0, 5.0, 5.0), 10.0, f64::INFINITY).unwrap_err(),
            CoreError::InvalidBox
        );
    }
}
