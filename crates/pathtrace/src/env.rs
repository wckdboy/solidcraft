//! Environment lighting: an equirectangular radiance map and its importance-sampling tables.
//!
//! Directions are in the environment's own Z-up frame (the camera's Z-up frame, rotated by
//! the setup's environment rotation): `v = theta / pi` from +Z at the top row, `u = phi / 2pi`
//! from +X towards +Y. Radiance is piecewise constant per pixel (nearest lookup), so the
//! sampling density below is exact for the map it samples.
//!
//! Sampling follows the standard 2D piecewise-constant scheme (PBRT 3rd edition, §13.6.7 and
//! §14.2.4): a marginal CDF over rows and a conditional CDF within each row of
//! `luminance * sin(theta)`, giving a solid-angle pdf of
//! `p(x, y) * W * H / (2 pi^2 sin(theta))`. [`Environment::sample`] and [`Environment::pdf`]
//! are the CPU twins of the shader's `env_sample` and `env_pdf`.

use std::f64::consts::PI;

use solidcraft_geom::Vec3;

use crate::{Error, Result, reserve};

/// Largest admitted map: the Radiance input's own limit (2048 × 1024).
pub const MAX_WIDTH: u32 = 2048;
pub const MAX_HEIGHT: u32 = 1024;
/// Largest admitted radiance value (the Radiance decoder's corrected-channel bound).
pub const MAX_RADIANCE: f32 = 1e8;

#[derive(Clone, Debug, PartialEq)]
pub struct Environment {
    width: u32,
    height: u32,
    pixels: Vec<[f32; 3]>,
}

/// Packed tables as the shader reads them, plus the distribution's normaliser.
pub struct Tables {
    /// `width * height` texels (r, g, b, conditional CDF within the row), then `height` rows
    /// (marginal CDF, row weight, 0, 0).
    pub data: Vec<[f32; 4]>,
    /// Sum of `luminance * sin(theta)` over all pixels; zero means nothing to sample.
    pub total: f32,
}

pub fn luminance(c: [f32; 3]) -> f32 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

impl Environment {
    /// A map from linear RGB pixels, row by row from the top (+Z). Values must be finite and
    /// within [0, [`MAX_RADIANCE`]].
    pub fn from_pixels(width: u32, height: u32, pixels: Vec<[f32; 3]>) -> Result<Self> {
        if width == 0 || height == 0 || width > MAX_WIDTH || height > MAX_HEIGHT {
            return Err(Error::InvalidRequest(format!("environment maps must be 1..={MAX_WIDTH} by 1..={MAX_HEIGHT} pixels")));
        }
        if pixels.len() != width as usize * height as usize {
            return Err(Error::InvalidRequest("environment pixel count does not match its size".into()));
        }
        if pixels.iter().flatten().any(|c| !c.is_finite() || *c < 0.0 || *c > MAX_RADIANCE) {
            return Err(Error::InvalidRequest("environment radiance must be finite and nonnegative".into()));
        }
        Ok(Environment { width, height, pixels })
    }

    /// Uniform radiance `rgb` from every direction (the white-furnace environment).
    pub fn constant(rgb: [f32; 3]) -> Result<Self> {
        Self::from_pixels(4, 2, vec![rgb; 8])
    }

    /// Decoded Radiance pixels ([`solidcraft_render::lighting::DecodedHdr`]). Values are used
    /// as linear RGB in their source colour space; no gamut conversion is applied.
    pub fn from_hdr(hdr: &solidcraft_render::lighting::DecodedHdr) -> Result<Self> {
        let info = hdr.info();
        Self::from_pixels(info.width, info.height, hdr.pixels().to_vec())
    }

    /// SolidCraft's original neutral studio: a soft grey dome over a darker floor, with three
    /// round soft boxes in the directions and relative strengths of the preview's fixed lights
    /// ([`solidcraft_render::studio::LIGHTS`]), so final renders read like the previews. Each
    /// box has radiance `strength / solid angle`, giving the preview light's irradiance.
    pub fn studio() -> Self {
        const W: u32 = 512;
        const H: u32 = 256;
        let radius = 14f64.to_radians();
        let soft = 2f64.to_radians();
        let solid_angle = 2.0 * PI * (1.0 - radius.cos());
        let lights: Vec<(Vec3, f64)> =
            solidcraft_render::studio::LIGHTS.iter().filter_map(|(d, s)| d.normalized().map(|d| (d, s / solid_angle))).collect();
        let mut pixels = Vec::with_capacity((W * H) as usize);
        for y in 0..H {
            let theta = PI * (f64::from(y) + 0.5) / f64::from(H);
            for x in 0..W {
                let phi = 2.0 * PI * (f64::from(x) + 0.5) / f64::from(W);
                let d = Vec3::new(theta.sin() * phi.cos(), theta.sin() * phi.sin(), theta.cos());
                // Dome: 0.25 at the horizon to 0.4 overhead; floor 0.08 with a soft horizon.
                let sky = 0.25 + 0.15 * d.z.max(0.0);
                let floor = 0.08;
                let t = ((d.z + 0.05) / 0.1).clamp(0.0, 1.0);
                let mut c = floor + (sky - floor) * t * t * (3.0 - 2.0 * t);
                for (l, radiance) in &lights {
                    let angle = d.dot(*l).clamp(-1.0, 1.0).acos();
                    let edge = ((radius + soft * 0.5 - angle) / soft).clamp(0.0, 1.0);
                    c += radiance * edge;
                }
                pixels.push([c as f32; 3]);
            }
        }
        Environment { width: W, height: H, pixels }
    }

    pub fn width(&self) -> u32 {
        self.width
    }
    pub fn height(&self) -> u32 {
        self.height
    }

    fn texel(&self, x: u32, y: u32) -> [f32; 3] {
        self.pixels.get((y.min(self.height - 1) * self.width + x.min(self.width - 1)) as usize).copied().unwrap_or_default()
    }

    fn row_sin(&self, y: u32) -> f32 {
        (PI * (f64::from(y) + 0.5) / f64::from(self.height)).sin() as f32
    }

    /// The pixel a direction falls in.
    fn pixel_of(&self, d: Vec3) -> (u32, u32, f64) {
        let z = d.z.clamp(-1.0, 1.0);
        let theta = z.acos();
        let mut u = d.y.atan2(d.x) / (2.0 * PI);
        if u < 0.0 {
            u += 1.0;
        }
        let x = ((u * f64::from(self.width)) as u32).min(self.width - 1);
        let y = ((theta / PI * f64::from(self.height)) as u32).min(self.height - 1);
        (x, y, theta.sin())
    }

    /// Radiance arriving from direction `d` (environment frame).
    pub fn radiance(&self, d: Vec3) -> [f32; 3] {
        let (x, y, _) = self.pixel_of(d);
        self.texel(x, y)
    }

    /// The packed sampling tables.
    pub fn tables(&self) -> Result<Tables> {
        let (w, h) = (self.width as usize, self.height as usize);
        let mut data = reserve(w * h + h)?;
        let mut rows = reserve(h)?;
        let mut total = 0.0f64;
        for y in 0..self.height {
            let s = self.row_sin(y);
            let mut acc = 0.0f64;
            let start = data.len();
            for x in 0..self.width {
                let c = self.texel(x, y);
                acc += f64::from(luminance(c) * s);
                data.push([c[0], c[1], c[2], acc as f32]);
            }
            for t in data.get_mut(start..).unwrap_or_default() {
                t[3] = if acc > 0.0 { (f64::from(t[3]) / acc) as f32 } else { 0.0 };
            }
            // Rounding must never leave the last entry short of one.
            if let Some(last) = data.last_mut() {
                last[3] = 1.0;
            }
            rows.push(acc);
            total += acc;
        }
        let mut acc = 0.0f64;
        for row in &rows {
            acc += row;
            data.push([if total > 0.0 { (acc / total) as f32 } else { 0.0 }, *row as f32, 0.0, 0.0]);
        }
        if let Some(last) = data.last_mut() {
            last[0] = 1.0;
        }
        Ok(Tables { data, total: total as f32 })
    }

    /// Solid-angle pdf of [`Environment::sample`] producing direction `d`.
    pub fn pdf(&self, tables: &Tables, d: Vec3) -> f64 {
        if !(tables.total > 0.0) {
            return 0.0;
        }
        let (x, y, sin) = self.pixel_of(d);
        if sin < 1e-6 {
            return 0.0;
        }
        let f = f64::from(luminance(self.texel(x, y)) * self.row_sin(y));
        f / f64::from(tables.total) * f64::from(self.width) * f64::from(self.height) / (2.0 * PI * PI * sin)
    }

    /// A direction drawn proportionally to `luminance * sin(theta)` per pixel (uniform within
    /// it), with its solid-angle pdf; `None` when the map is black.
    pub fn sample(&self, tables: &Tables, u1: f64, u2: f64) -> Option<(Vec3, f64)> {
        if !(tables.total > 0.0) {
            return None;
        }
        let (w, h) = (self.width as usize, self.height as usize);
        let marginal = tables.data.get(w * h..)?;
        let y = search(marginal.len(), u1 as f32, |i| marginal.get(i).map_or(1.0, |m| m[0]));
        let (lo, hi) = (if y > 0 { marginal.get(y - 1).map_or(0.0, |m| m[0]) } else { 0.0 }, marginal.get(y).map_or(1.0, |m| m[0]));
        let fy = if hi > lo { ((u1 as f32 - lo) / (hi - lo)).clamp(0.0, 1.0) } else { 0.5 };
        let row = tables.data.get(y * w..(y + 1) * w)?;
        let x = search(row.len(), u2 as f32, |i| row.get(i).map_or(1.0, |t| t[3]));
        let (lo, hi) = (if x > 0 { row.get(x - 1).map_or(0.0, |t| t[3]) } else { 0.0 }, row.get(x).map_or(1.0, |t| t[3]));
        let fx = if hi > lo { ((u2 as f32 - lo) / (hi - lo)).clamp(0.0, 1.0) } else { 0.5 };
        let u = (x as f64 + f64::from(fx)) / w as f64;
        let v = (y as f64 + f64::from(fy)) / h as f64;
        let (theta, phi) = (v * PI, u * 2.0 * PI);
        let d = Vec3::new(theta.sin() * phi.cos(), theta.sin() * phi.sin(), theta.cos());
        let pdf = self.pdf(tables, d);
        (pdf > 0.0).then_some((d, pdf))
    }
}

/// The first index whose CDF value exceeds `u` (the last index if none does).
fn search(len: usize, u: f32, cdf: impl Fn(usize) -> f32) -> usize {
    let (mut lo, mut hi) = (0usize, len.saturating_sub(1));
    while lo < hi {
        let mid = (lo + hi) / 2;
        if cdf(mid) > u { hi = mid } else { lo = mid + 1 }
    }
    lo
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    fn integrate(f: impl Fn(Vec3) -> f64) -> f64 {
        let (nt, np) = (1024, 2048);
        let mut s = 0.0;
        for i in 0..nt {
            let theta = PI * (i as f64 + 0.5) / nt as f64;
            for j in 0..np {
                let phi = 2.0 * PI * (j as f64 + 0.5) / np as f64;
                s += f(Vec3::new(theta.sin() * phi.cos(), theta.sin() * phi.sin(), theta.cos())) * theta.sin();
            }
        }
        s * (PI / nt as f64) * (2.0 * PI / np as f64)
    }

    #[test]
    fn pdf_integrates_to_one_and_matches_samples() {
        for env in [Environment::studio(), Environment::constant([1.0; 3]).unwrap(), {
            let mut px = vec![[0.0f32; 3]; 64 * 32];
            px[5 * 64 + 7] = [50.0, 10.0, 1.0];
            px[20 * 64 + 40] = [0.5, 0.5, 0.5];
            Environment::from_pixels(64, 32, px).unwrap()
        }] {
            let t = env.tables().unwrap();
            let total = integrate(|d| env.pdf(&t, d));
            assert!((total - 1.0).abs() < 0.01, "pdf integral {total}");
            let mut rng = Rng::new(5, 0, 0);
            for _ in 0..20_000 {
                let (d, pdf) = env.sample(&t, rng.next_f64(), rng.next_f64()).unwrap();
                assert!((d.len() - 1.0).abs() < 1e-9);
                let again = env.pdf(&t, d);
                assert!((pdf - again).abs() <= 1e-9 * again, "{pdf} vs {again}");
                assert!(luminance(env.radiance(d)) > 0.0, "samples never land on black pixels");
            }
        }
    }

    /// Importance sampling estimates the environment's irradiance on an upward plane without
    /// bias: compare with quadrature.
    #[test]
    fn importance_sampled_irradiance_is_unbiased() {
        let env = Environment::studio();
        let t = env.tables().unwrap();
        let reference = integrate(|d| f64::from(luminance(env.radiance(d))) * d.z.max(0.0));
        let mut rng = Rng::new(11, 0, 0);
        let n = 400_000;
        let mut est = 0.0;
        for _ in 0..n {
            if let Some((d, pdf)) = env.sample(&t, rng.next_f64(), rng.next_f64()) {
                est += f64::from(luminance(env.radiance(d))) * d.z.max(0.0) / pdf;
            }
        }
        est /= f64::from(n);
        assert!((est - reference).abs() < 0.01 * reference, "{est} vs {reference}");
    }

    #[test]
    fn hostile_maps_are_refused_and_black_maps_do_not_sample() {
        assert!(Environment::from_pixels(0, 1, vec![]).is_err());
        assert!(Environment::from_pixels(2, 1, vec![[1.0; 3]]).is_err());
        assert!(Environment::from_pixels(1, 1, vec![[f32::NAN, 0.0, 0.0]]).is_err());
        assert!(Environment::from_pixels(1, 1, vec![[-1.0, 0.0, 0.0]]).is_err());
        assert!(Environment::from_pixels(MAX_WIDTH + 1, 1, vec![[0.0; 3]; MAX_WIDTH as usize + 1]).is_err());
        let black = Environment::constant([0.0; 3]).unwrap();
        let t = black.tables().unwrap();
        assert_eq!(t.total, 0.0);
        assert!(black.sample(&t, 0.5, 0.5).is_none());
        assert_eq!(black.pdf(&t, Vec3::Z), 0.0);
    }
}
