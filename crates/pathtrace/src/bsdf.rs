//! The traced surface response, the CPU twin of the shader's `bsdf_*` functions.
//!
//! Evaluation is SolidCraft's own opaque metallic/roughness BRDF
//! ([`solidcraft_render::surface::OpaqueSurface::brdf`], see docs/render-surface.md): GGX
//! distribution (Walter, Marschner, Li and Torrance, "Microfacet Models for Refraction through
//! Rough Surfaces", EGSR 2007), separable Smith visibility, Schlick Fresnel, and a Lambert
//! diffuse attenuated by the entry and exit Fresnel terms. The path tracer must agree with
//! the preview executors on what a look means, so it evaluates the same function.
//!
//! Sampling picks a lobe with a probability from the view-direction Fresnel weight, then
//! draws either a cosine-weighted direction (diffuse) or a GGX visible normal (Heitz,
//! "Sampling the GGX Distribution of Visible Normals", JCGT 7(4), 2018) reflected about it.
//! The returned pdf is the full mixture pdf, so the weight `f cos / pdf` stays unbiased for the
//! whole BRDF and the same pdf serves multiple importance sampling (Veach and Guibas 1995).
//!
//! Everything here works in a local frame with the shading normal along +Z.

use std::f64::consts::PI;

use solidcraft_geom::Vec3;

use crate::scene::Material;

/// Material parameters as the shader derives them from a [`Material`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bsdf {
    pub base: Vec3,
    pub metallic: f64,
    /// GGX alpha = perceptual roughness squared.
    pub alpha: f64,
    pub f0: Vec3,
    /// Pure Lambert: `base / pi`, cosine sampling only.
    pub lambertian: bool,
}

/// A sampled direction with its estimator weight `f * cos / pdf` and mixture pdf.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sample {
    pub wi: Vec3,
    pub weight: Vec3,
    pub pdf: f64,
}

fn avg(v: Vec3) -> f64 {
    (v.x + v.y + v.z) / 3.0
}

impl Bsdf {
    pub fn new(m: &Material) -> Self {
        let base = Vec3::new(f64::from(m.base_color[0]), f64::from(m.base_color[1]), f64::from(m.base_color[2]));
        let ior = f64::from(m.ior);
        let r = (ior - 1.0) / (ior + 1.0);
        let metallic = f64::from(m.metallic);
        let dielectric = Vec3::new(r * r, r * r, r * r);
        let rough = f64::from(m.roughness);
        Bsdf { base, metallic, alpha: rough * rough, f0: dielectric + (base - dielectric) * metallic, lambertian: m.lambertian }
    }

    fn fresnel(&self, cos: f64) -> Vec3 {
        let k = (1.0 - cos.clamp(0.0, 1.0)).powi(5);
        self.f0 + (Vec3::new(1.0, 1.0, 1.0) - self.f0) * k
    }

    fn d(&self, nh: f64) -> f64 {
        let a2 = self.alpha * self.alpha;
        let denom = (1.0 - nh * nh) + nh * nh * a2;
        a2 / (PI * denom * denom)
    }

    /// Smith G1 for GGX.
    fn g1(&self, cos: f64) -> f64 {
        let a2 = self.alpha * self.alpha;
        2.0 * cos / (cos + (a2 + (1.0 - a2) * cos * cos).sqrt())
    }

    /// Probability of drawing from the specular lobe, from the view direction only.
    pub fn specular_probability(&self, nv: f64) -> f64 {
        if self.lambertian {
            return 0.0;
        }
        let f = self.fresnel(nv);
        let spec = avg(f);
        let diff = avg(Vec3::new((1.0 - f.x) * self.base.x, (1.0 - f.y) * self.base.y, (1.0 - f.z) * self.base.z)) * (1.0 - self.metallic);
        if diff <= 0.0 {
            return 1.0;
        }
        if spec + diff <= 0.0 {
            return 0.5;
        }
        (spec / (spec + diff)).clamp(0.1, 0.9)
    }

    /// The BRDF (1/sr); zero below either horizon.
    pub fn eval(&self, wo: Vec3, wi: Vec3) -> Vec3 {
        let (nv, nl) = (wo.z, wi.z);
        if nv <= 0.0 || nl <= 0.0 {
            return Vec3::ZERO;
        }
        if self.lambertian {
            return self.base / PI;
        }
        let Some(h) = (wo + wi).normalized() else { return Vec3::ZERO };
        let (nh, vh) = (h.z.clamp(0.0, 1.0), wo.dot(h).clamp(0.0, 1.0));
        let specular = self.d(nh) * self.g1(nv) * self.g1(nl) / (4.0 * nv * nl);
        let f = self.fresnel(vh);
        let (fv, fl) = (self.fresnel(nv), self.fresnel(nl));
        let diffuse = self.base * ((1.0 - self.metallic) / PI);
        Vec3::new(
            f.x * specular + (1.0 - fv.x) * (1.0 - fl.x) * diffuse.x,
            f.y * specular + (1.0 - fv.y) * (1.0 - fl.y) * diffuse.y,
            f.z * specular + (1.0 - fv.z) * (1.0 - fl.z) * diffuse.z,
        )
    }

    /// The mixture pdf (per steradian) of [`Bsdf::sample`] drawing `wi`.
    pub fn pdf(&self, wo: Vec3, wi: Vec3) -> f64 {
        let (nv, nl) = (wo.z, wi.z);
        if nv <= 0.0 || nl <= 0.0 {
            return 0.0;
        }
        let ps = self.specular_probability(nv);
        if ps <= 0.0 {
            return nl / PI;
        }
        let Some(h) = (wo + wi).normalized() else { return 0.0 };
        // VNDF pdf of the reflected direction: D(h) G1(v) / (4 n.v).
        let spec = self.d(h.z.clamp(0.0, 1.0)) * self.g1(nv) / (4.0 * nv);
        ps * spec + (1.0 - ps) * nl / PI
    }

    /// Draws a direction from three uniform numbers; `None` below the horizon.
    pub fn sample(&self, wo: Vec3, u: [f64; 3]) -> Option<Sample> {
        if wo.z <= 0.0 {
            return None;
        }
        let ps = self.specular_probability(wo.z);
        let wi = if u[0] < ps {
            let h = sample_vndf(wo, self.alpha, u[1], u[2]);
            h * (2.0 * wo.dot(h)) - wo
        } else {
            cosine_hemisphere(u[1], u[2])
        };
        if wi.z <= 0.0 {
            return None;
        }
        let pdf = self.pdf(wo, wi);
        if !(pdf > 0.0) || !pdf.is_finite() {
            return None;
        }
        let weight = self.eval(wo, wi) * (wi.z / pdf);
        weight.is_finite().then_some(Sample { wi, weight, pdf })
    }
}

/// Cosine-weighted hemisphere direction (Malley's method: a uniform disk point lifted).
pub fn cosine_hemisphere(u1: f64, u2: f64) -> Vec3 {
    let r = u1.sqrt();
    let phi = 2.0 * PI * u2;
    Vec3::new(r * phi.cos(), r * phi.sin(), (1.0 - u1).max(0.0).sqrt())
}

/// A GGX visible normal for view `v` (local frame, isotropic alpha): Heitz 2018, listing 1.
pub fn sample_vndf(v: Vec3, alpha: f64, u1: f64, u2: f64) -> Vec3 {
    let vh = Vec3::new(alpha * v.x, alpha * v.y, v.z).normalized().unwrap_or(Vec3::Z);
    let lensq = vh.x * vh.x + vh.y * vh.y;
    let t1 = if lensq > 0.0 { Vec3::new(-vh.y, vh.x, 0.0) / lensq.sqrt() } else { Vec3::X };
    let t2 = vh.cross(t1);
    let r = u1.sqrt();
    let phi = 2.0 * PI * u2;
    let p1 = r * phi.cos();
    let s = 0.5 * (1.0 + vh.z);
    let p2 = (1.0 - s) * (1.0 - p1 * p1).max(0.0).sqrt() + s * r * phi.sin();
    let nh = t1 * p1 + t2 * p2 + vh * (1.0 - p1 * p1 - p2 * p2).max(0.0).sqrt();
    Vec3::new(alpha * nh.x, alpha * nh.y, nh.z.max(0.0)).normalized().unwrap_or(Vec3::Z)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;
    use solidcraft_render::surface::OpaqueSurface;

    fn material(base: f32, metallic: f32, roughness: f32, ior: f32) -> Material {
        Material { base_color: [base, base * 0.7, base * 0.4], opacity: 1.0, metallic, roughness, ior, lambertian: false }
    }

    fn dir(theta: f64, phi: f64) -> Vec3 {
        Vec3::new(theta.sin() * phi.cos(), theta.sin() * phi.sin(), theta.cos())
    }

    const CASES: [(f32, f32, f32, f32); 8] = [
        (1.0, 0.0, 1.0, 1.5),
        (0.8, 0.0, 0.5, 1.5),
        (0.8, 0.0, 0.2, 3.0),
        (0.9, 1.0, 0.3, 1.5),
        (0.9, 1.0, 0.8, 1.5),
        (0.5, 0.5, 0.5, 1.5),
        (0.3, 0.0, 0.045, 1.5),
        (1.0, 0.0, 1.0, 1.0),
    ];

    #[test]
    fn evaluation_is_the_documented_opaque_brdf_and_reciprocal() {
        for (b, m, r, ior) in CASES {
            let mat = material(b, m, r, ior);
            let bsdf = Bsdf::new(&mat);
            let surface =
                OpaqueSurface::new(Vec3::new(f64::from(b), f64::from(b * 0.7), f64::from(b * 0.4)), f64::from(m), f64::from(r), f64::from(ior))
                    .unwrap();
            for (wo, wi) in [(dir(0.3, 0.1), dir(0.9, 2.0)), (dir(1.2, 0.0), dir(1.2, 3.1)), (dir(0.0, 0.0), dir(0.5, 1.0))] {
                let a = bsdf.eval(wo, wi);
                let reference = surface.brdf(Vec3::Z, wo, wi).unwrap();
                assert!((a - reference).len() <= 1e-6 * (1.0 + reference.len()), "{a:?} vs {reference:?}");
                assert!((a - bsdf.eval(wi, wo)).len() <= 1e-9 * (1.0 + a.len()), "reciprocity");
            }
            assert_eq!(bsdf.eval(dir(0.3, 0.0), dir(2.0, 0.0)), Vec3::ZERO);
        }
    }

    /// The sampled pdf is the pdf `Bsdf::pdf` reports, and it integrates to at most one (to
    /// one minus the VNDF mass reflected below the horizon) over the hemisphere.
    #[test]
    fn sampling_pdf_is_consistent_and_normalised() {
        for (b, m, r, ior) in CASES {
            let bsdf = Bsdf::new(&material(b, m, r, ior));
            for theta in [0.1, 0.8, 1.4] {
                let wo = dir(theta, 0.4);
                // Quadrature of the pdf over the hemisphere (fine near the specular peak).
                let (nt, np) = (1024, 512);
                let mut integral = 0.0;
                for i in 0..nt {
                    let mu = (i as f64 + 0.5) / nt as f64;
                    for j in 0..np {
                        let phi = 2.0 * PI * (j as f64 + 0.5) / np as f64;
                        let s = (1.0 - mu * mu).sqrt();
                        integral += bsdf.pdf(wo, Vec3::new(s * phi.cos(), s * phi.sin(), mu));
                    }
                }
                integral *= 2.0 * PI / (nt * np) as f64;
                // Fraction of samples that land above the horizon, by sampling.
                let mut rng = Rng::new(1, 2, 3);
                let n = 40_000;
                let mut valid = 0;
                for _ in 0..n {
                    let u = [rng.next_f64(), rng.next_f64(), rng.next_f64()];
                    if let Some(s) = bsdf.sample(wo, u) {
                        valid += 1;
                        let pdf = bsdf.pdf(wo, s.wi);
                        assert!((s.pdf - pdf).abs() <= 1e-9 * pdf, "sampled pdf matches the evaluated pdf");
                    }
                }
                let fraction = valid as f64 / n as f64;
                if r >= 0.2 {
                    assert!(integral <= 1.0 + 1e-2, "pdf integral {integral} (r={r}, theta={theta})");
                    assert!((integral - fraction).abs() < 0.02, "pdf mass {integral} vs accepted fraction {fraction} (r={r}, theta={theta})");
                }
            }
        }
    }

    /// The sampling estimator of directional albedo agrees with quadrature of f cos, and no
    /// material reflects more than it receives.
    #[test]
    fn sampled_albedo_matches_quadrature_and_conserves_energy() {
        for (b, m, r, ior) in CASES {
            if r < 0.2 {
                continue;
            }
            let bsdf = Bsdf::new(&material(b, m, r, ior));
            for theta in [0.2, 1.0, 1.45] {
                let wo = dir(theta, 1.0);
                let (nt, np) = (512, 256);
                let mut q = Vec3::ZERO;
                for i in 0..nt {
                    let mu = (i as f64 + 0.5) / nt as f64;
                    for j in 0..np {
                        let phi = 2.0 * PI * (j as f64 + 0.5) / np as f64;
                        let s = (1.0 - mu * mu).sqrt();
                        q += bsdf.eval(wo, Vec3::new(s * phi.cos(), s * phi.sin(), mu)) * mu;
                    }
                }
                q = q * (2.0 * PI / (nt * np) as f64);
                let mut rng = Rng::new(9, 9, 9);
                let n = 200_000;
                let mut e = Vec3::ZERO;
                for _ in 0..n {
                    if let Some(s) = bsdf.sample(wo, [rng.next_f64(), rng.next_f64(), rng.next_f64()]) {
                        e += s.weight;
                    }
                }
                e = e / n as f64;
                assert!(q.x <= 1.0 + 1e-2 && e.x <= 1.0 + 2e-2, "energy: quadrature {q:?}, sampled {e:?}");
                assert!((e - q).len() < 0.02 * (1.0 + q.len()), "m={m} r={r} theta={theta}: sampled {e:?} vs quadrature {q:?}");
            }
        }
    }

    #[test]
    fn white_lambertian_has_unit_albedo() {
        // f = 1/pi exactly: the furnace test's material.
        let bsdf = Bsdf::new(&Material::lambertian([1.0; 3]));
        assert_eq!(bsdf.eval(dir(0.3, 0.0), dir(1.0, 2.0)), Vec3::new(1.0, 1.0, 1.0) / PI);
        let wo = dir(0.7, 0.0);
        let mut rng = Rng::new(3, 1, 4);
        let n = 100_000;
        let mut e = 0.0;
        for _ in 0..n {
            if let Some(s) = bsdf.sample(wo, [rng.next_f64(), rng.next_f64(), rng.next_f64()]) {
                e += s.weight.x;
            }
        }
        e /= f64::from(n);
        assert!((e - 1.0).abs() < 0.01, "{e}");
    }
}
