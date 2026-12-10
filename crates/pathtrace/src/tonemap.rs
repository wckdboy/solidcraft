//! Display transfer: exposure, a filmic curve, background compositing and sRGB encoding.
//! The CPU twin of the shader's `tonemap_main`.
//!
//! The curve is Krzysztof Narkowicz's rational fit of the ACES reference rendering transform
//! ("ACES Filmic Tone Mapping Curve", 2016), applied per channel to linear radiance scaled by
//! `2^exposure`. It is an approximation of the ACES look, not an ACES pipeline.

/// Narkowicz's ACES fit, clamped to [0, 1].
pub fn aces(x: f32) -> f32 {
    // Saturated well before 1e4; the bound keeps x * x finite.
    let x = x.clamp(0.0, 1e4);
    ((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14)).clamp(0.0, 1.0)
}

/// Linear [0, 1] → sRGB-encoded [0, 1] (the IEC 61966-2-1 piecewise curve).
pub fn encode_srgb(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.003_130_8 { c * 12.92 } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 }
}

/// One accumulated pixel `(sum of radiance * coverage, sum of coverage)` over `samples` to
/// straight-alpha sRGB8. `background` is linear; `transparent` leaves uncovered area clear.
pub fn pixel(sum: [f32; 4], samples: u32, exposure: f32, background: [f32; 3], transparent: bool) -> [u8; 4] {
    let n = samples.max(1) as f32;
    let coverage = (sum[3] / n).clamp(0.0, 1.0);
    let mapped = if coverage > 0.0 { [0, 1, 2].map(|i| aces(sum[i] / n / coverage * exposure)) } else { [0.0; 3] };
    let mapped = mapped.map(|c| if c.is_finite() { c } else { 0.0 });
    let byte = |c: f32| (encode_srgb(c) * 255.0 + 0.5).floor().clamp(0.0, 255.0) as u8;
    if transparent {
        [byte(mapped[0]), byte(mapped[1]), byte(mapped[2]), (coverage * 255.0 + 0.5).floor().clamp(0.0, 255.0) as u8]
    } else {
        let c = [0, 1, 2].map(|i| mapped[i] * coverage + background[i] * (1.0 - coverage));
        [byte(c[0]), byte(c[1]), byte(c[2]), 255]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn curve_is_monotonic_bounded_and_finite() {
        let mut last = 0.0;
        for i in 0..10_000 {
            let y = aces(i as f32 * 0.01);
            assert!(y >= last && y <= 1.0 && y.is_finite());
            last = y;
        }
        assert_eq!(aces(0.0), 0.0);
        assert_eq!(aces(-5.0), 0.0);
        assert!(aces(1e30) <= 1.0);
        assert!((encode_srgb(1.0) - 1.0).abs() < 1e-6);
        assert!((encode_srgb(0.5) - 0.735_356_7).abs() < 1e-5);
    }

    #[test]
    fn coverage_composites_over_the_background_or_becomes_alpha() {
        let bg = [1.0, 0.0, 0.0];
        assert_eq!(pixel([0.0; 4], 4, 1.0, bg, false), [255, 0, 0, 255]);
        assert_eq!(pixel([0.0; 4], 4, 1.0, bg, true), [0, 0, 0, 0]);
        let half = pixel([2.0, 2.0, 2.0, 2.0], 4, 1.0, bg, true);
        assert_eq!(half[3], 128);
        assert_eq!(half[0], half[1]);
        assert_eq!(pixel([f32::NAN, 0.0, 0.0, 4.0], 4, 1.0, bg, false)[0], 0, "non-finite input never reaches the image");
    }
}
