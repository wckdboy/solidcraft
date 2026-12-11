//! Denoising a few-sample render: an edge-avoiding à-trous wavelet filter (Dammertz, Sewtz,
//! Hanika and Lensch 2010, "Edge-Avoiding À-Trous Wavelet Transform for fast Global
//! Illumination Filtering"), guided by each pixel's first-hit albedo and normal.
//!
//! Radiance is divided by the albedo first, so the filter smooths lighting and not the colours
//! and patterns of the surfaces, which are multiplied back in afterwards. Each of five passes
//! blurs with the B3-spline kernel at twice the previous spacing (1, 2, 4, 8, 16 pixels); a
//! neighbour counts less the more its normal, albedo or (filtered) lighting differs, so edges,
//! creases and colour boundaries stay sharp. The lighting tolerance halves every pass, as the
//! paper does. Coverage (alpha) is never filtered, and uncovered pixels neither take part nor
//! change.

/// Per pixel: linear radiance and coverage (as the accumulation averages them), first-hit albedo
/// and normal (zero where nothing was hit).
pub struct Image<'a> {
    pub width: usize,
    pub height: usize,
    pub color: &'a [[f32; 4]],
    pub albedo: &'a [[f32; 3]],
    pub normal: &'a [[f32; 3]],
}

/// The B3-spline taps.
const KERNEL: [f32; 5] = [1.0 / 16.0, 1.0 / 4.0, 3.0 / 8.0, 1.0 / 4.0, 1.0 / 16.0];
const PASSES: u32 = 5;
/// How sharply each guide stops the blur: lighting (relative, halving each pass), albedo, normal
/// (cosine power).
const SIGMA_LIGHT: f32 = 2.0;
const SIGMA_ALBEDO: f32 = 0.1;
const NORMAL_POWER: i32 = 64;
/// Albedo below this is treated as this when dividing it out (black surfaces, background).
const MIN_ALBEDO: f32 = 0.02;

fn luma(c: [f32; 3]) -> f32 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

fn finite3(c: [f32; 3]) -> bool {
    c.iter().all(|v| v.is_finite())
}

/// The denoised radiance (coverage unchanged). An image whose buffers don't match its size is
/// returned as it was.
pub fn denoise(img: &Image) -> Vec<[f32; 4]> {
    let n = img.width * img.height;
    if img.color.len() != n || img.albedo.len() != n || img.normal.len() != n || n == 0 {
        return img.color.to_vec();
    }
    let covered: Vec<bool> = img.color.iter().map(|c| c[3] > 0.0).collect();
    let albedo: Vec<[f32; 3]> = img.albedo.iter().map(|a| a.map(|v| if v.is_finite() { v.max(MIN_ALBEDO) } else { MIN_ALBEDO })).collect();
    // Lighting: radiance with the surface colour divided out (per unit coverage).
    let mut light: Vec<[f32; 3]> = (0..n)
        .map(|i| {
            let c = img.color[i];
            let cov = c[3].max(1e-6);
            let l = [c[0] / cov / albedo[i][0], c[1] / cov / albedo[i][1], c[2] / cov / albedo[i][2]];
            if finite3(l) { l } else { [0.0; 3] }
        })
        .collect();
    let (w, h) = (img.width as isize, img.height as isize);
    for pass in 0..PASSES {
        let step = 1isize << pass;
        let sigma = SIGMA_LIGHT * 0.5f32.powi(pass as i32);
        let mut next = light.clone();
        for y in 0..h {
            for x in 0..w {
                let p = (y * w + x) as usize;
                if !covered[p] {
                    continue;
                }
                let (lp, ap, np) = (light[p], albedo[p], img.normal[p]);
                let lum_p = luma(lp).abs();
                let (mut sum, mut total) = ([0.0f32; 3], 0.0f32);
                for (j, ky) in KERNEL.iter().enumerate() {
                    let qy = y + (j as isize - 2) * step;
                    if qy < 0 || qy >= h {
                        continue;
                    }
                    for (i, kx) in KERNEL.iter().enumerate() {
                        let qx = x + (i as isize - 2) * step;
                        if qx < 0 || qx >= w {
                            continue;
                        }
                        let q = (qy * w + qx) as usize;
                        if !covered[q] {
                            continue;
                        }
                        let (lq, aq, nq) = (light[q], albedo[q], img.normal[q]);
                        // Relative to both pixels' brightness, so bright and dark regions filter
                        // alike, and symmetric, so a dark pixel takes its bright neighbours as
                        // readily as a bright one takes its dark ones (no darkening).
                        let scale = ((lum_p + luma(lq).abs()) * 0.5 + 0.05) * sigma;
                        let dl = luma([lq[0] - lp[0], lq[1] - lp[1], lq[2] - lp[2]]).abs() / scale;
                        let da = (0..3).map(|k| (aq[k] - ap[k]).powi(2)).sum::<f32>() / (SIGMA_ALBEDO * SIGMA_ALBEDO);
                        let cos = (np[0] * nq[0] + np[1] * nq[1] + np[2] * nq[2]).max(0.0);
                        let wt = kx * ky * (-dl * dl - da).exp() * cos.powi(NORMAL_POWER);
                        if !(wt > 0.0) || !wt.is_finite() {
                            continue;
                        }
                        for k in 0..3 {
                            sum[k] += lq[k] * wt;
                        }
                        total += wt;
                    }
                }
                if total > 0.0 {
                    next[p] = [sum[0] / total, sum[1] / total, sum[2] / total];
                }
            }
        }
        light = next;
    }
    (0..n)
        .map(|i| {
            let c = img.color[i];
            if !covered[i] {
                return c;
            }
            let cov = c[3];
            let l = light[i];
            let out = [l[0] * albedo[i][0] * cov, l[1] * albedo[i][1] * cov, l[2] * albedo[i][2] * cov, cov];
            if out.iter().all(|v| v.is_finite()) { out } else { c }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A deterministic noise source for tests (xorshift).
    fn noise(seed: &mut u32) -> f32 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 17;
        *seed ^= *seed << 5;
        (*seed as f32 / u32::MAX as f32) * 2.0 - 1.0
    }

    fn mean_and_rmse(values: &[f32], truth: f32) -> (f32, f32) {
        let mean = values.iter().sum::<f32>() / values.len() as f32;
        let rmse = (values.iter().map(|v| (v - truth).powi(2)).sum::<f32>() / values.len() as f32).sqrt();
        (mean, rmse)
    }

    /// A flat, evenly lit wall seen through heavy sample noise comes out close to its true
    /// brightness: the error falls several times and the mean stays put.
    #[test]
    fn noise_on_a_flat_wall_falls_and_its_brightness_stays() {
        let (w, h) = (64, 64);
        let truth = 0.5;
        let mut seed = 7u32;
        let color: Vec<[f32; 4]> = (0..w * h)
            .map(|_| {
                let v = truth * 0.8 * (1.0 + 0.6 * noise(&mut seed));
                [v, v, v, 1.0]
            })
            .collect();
        let albedo = vec![[0.8; 3]; w * h];
        let normal = vec![[0.0, 0.0, 1.0]; w * h];
        let out = denoise(&Image { width: w, height: h, color: &color, albedo: &albedo, normal: &normal });
        let before: Vec<f32> = color.iter().map(|c| c[0]).collect();
        let after: Vec<f32> = out.iter().map(|c| c[0]).collect();
        let (_, noisy) = mean_and_rmse(&before, truth * 0.8);
        let (mean, clean) = mean_and_rmse(&after, truth * 0.8);
        assert!(clean < noisy / 4.0, "the error falls: {noisy} → {clean}");
        assert!((mean - truth * 0.8).abs() < 0.01, "the brightness stays: {mean}");
    }

    /// Two faces meeting at a crease (different normals) and a colour boundary on one face keep
    /// their edges: neither side's value bleeds across.
    #[test]
    fn creases_and_colour_boundaries_stay_sharp() {
        let (w, h) = (48, 16);
        let mut seed = 3u32;
        let mut color = Vec::new();
        let mut albedo = Vec::new();
        let mut normal = Vec::new();
        for _y in 0..h {
            for x in 0..w {
                // Left: a dim face turned away; middle: a bright face; right: same face, red paint.
                let (light, a, nrm) = if x < 16 {
                    (0.1, [0.8; 3], [1.0, 0.0, 0.0])
                } else if x < 32 {
                    (1.0, [0.8; 3], [0.0, 0.0, 1.0])
                } else {
                    (1.0, [0.8, 0.1, 0.1], [0.0, 0.0, 1.0])
                };
                let k = 1.0 + 0.3 * noise(&mut seed);
                color.push([light * a[0] * k, light * a[1] * k, light * a[2] * k, 1.0]);
                albedo.push(a);
                normal.push(nrm);
            }
        }
        let out = denoise(&Image { width: w, height: h, color: &color, albedo: &albedo, normal: &normal });
        let row = h / 2 * w;
        // Next to each edge, each side keeps its own value.
        assert!((out[row + 15][0] - 0.08).abs() < 0.03, "dim face by the crease: {:?}", out[row + 15]);
        assert!((out[row + 16][0] - 0.8).abs() < 0.12, "bright face by the crease: {:?}", out[row + 16]);
        assert!((out[row + 31][1] - 0.8).abs() < 0.12, "grey paint by the boundary: {:?}", out[row + 31]);
        assert!((out[row + 32][1] - 0.1).abs() < 0.03, "red paint by the boundary keeps its green low: {:?}", out[row + 32]);
    }

    /// Background (uncovered) pixels are left exactly as they were, coverage is never changed,
    /// and a constant image is a fixed point.
    #[test]
    fn background_and_coverage_are_untouched_and_a_clean_image_stays_clean() {
        let (w, h) = (16, 16);
        let color: Vec<[f32; 4]> = (0..w * h).map(|i| if i % 5 == 0 { [0.2, 0.3, 0.4, 0.0] } else { [0.4, 0.4, 0.4, 0.75] }).collect();
        let albedo: Vec<[f32; 3]> = (0..w * h).map(|i| if i % 5 == 0 { [0.0; 3] } else { [0.5; 3] }).collect();
        let normal = vec![[0.0, 1.0, 0.0]; w * h];
        let out = denoise(&Image { width: w, height: h, color: &color, albedo: &albedo, normal: &normal });
        for (i, (a, b)) in color.iter().zip(&out).enumerate() {
            if i % 5 == 0 {
                assert_eq!(a, b, "background pixel {i}");
            } else {
                assert_eq!(a[3], b[3], "coverage {i}");
                assert!((a[0] - b[0]).abs() < 1e-5, "constant stays constant at {i}: {a:?} → {b:?}");
            }
        }
    }

    /// Mismatched buffers and hostile values never panic nor produce non-finite pixels.
    #[test]
    fn hostile_input_is_returned_or_stays_finite() {
        let color = vec![[f32::NAN, 1.0, f32::INFINITY, 1.0], [1.0, 1.0, 1.0, 1.0]];
        let albedo = vec![[f32::NAN, 0.0, 1.0], [0.5; 3]];
        let normal = vec![[0.0, 0.0, 1.0]; 2];
        assert_eq!(denoise(&Image { width: 3, height: 1, color: &color, albedo: &albedo, normal: &normal }).len(), 2);
        let out = denoise(&Image { width: 2, height: 1, color: &color, albedo: &albedo, normal: &normal });
        assert!(out[1].iter().all(|v| v.is_finite()), "{:?}", out[1]);
    }
}
