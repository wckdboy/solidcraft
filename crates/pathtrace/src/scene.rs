//! Product scene → flat triangle and material lists for the tracer.
//!
//! Meshes are already in world space (the product scene's contract); positions are re-centred
//! on the scene's bounds so f32 keeps its precision far from the origin. Looks follow the
//! document policy the CPU image executor uses: a body's look, replaced on a face by the last
//! face appearance assigned to it. Opaque PBR looks keep their exact optical parameters; a
//! legacy scalar look becomes a rough dielectric of its colour ([`Material::scalar`]), with its
//! opacity traced as stochastic coverage (not refraction).

use std::collections::{BTreeMap, HashMap};

use solidcraft_geom::Vec3;
use solidcraft_render::ProductScene;
use solidcraft_render::surface::{OpaqueSurface, srgb8_to_linear};

use crate::{Error, Result, reserve};

/// Most triangles the tracer admits (all bodies together).
pub const MAX_TRIANGLES: usize = 524_288;
/// Most product bodies (the product extraction's own cap).
pub const MAX_BODIES: usize = 16_384;
/// Most distinct materials.
pub const MAX_MATERIALS: usize = 65_536;

/// Perceptual roughness a legacy scalar look is traced with.
pub const SCALAR_ROUGHNESS: f32 = 0.5;
/// Dielectric IOR a legacy scalar look is traced with.
pub const SCALAR_IOR: f32 = 1.5;

/// A traced surface response: linear-sRGB base colour, coverage and metallic/roughness/IOR,
/// with the same meaning and bounds as [`OpaqueSurface`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Material {
    pub base_color: [f32; 3],
    pub opacity: f32,
    pub metallic: f32,
    /// Perceptual roughness in [0.045, 1].
    pub roughness: f32,
    pub ior: f32,
    /// A pure Lambertian reflector of `base_color` (no Fresnel or specular lobe). Product looks
    /// never set it; it serves the white-furnace test and a future clay override.
    pub lambertian: bool,
}

impl Material {
    /// A pure Lambertian reflector with linear albedo `albedo`.
    pub fn lambertian(albedo: [f32; 3]) -> Self {
        Material { base_color: albedo, opacity: 1.0, metallic: 0.0, roughness: 1.0, ior: 1.0, lambertian: true }
    }

    pub fn from_surface(s: OpaqueSurface) -> Self {
        let c = s.base_color();
        Material {
            base_color: [c.x as f32, c.y as f32, c.z as f32],
            opacity: 1.0,
            metallic: s.metallic() as f32,
            roughness: s.roughness() as f32,
            ior: s.dielectric_ior() as f32,
            lambertian: false,
        }
    }

    /// A legacy colour/opacity look: a dielectric of that colour.
    pub fn scalar(color: [u8; 3], opacity: f64) -> Result<Self> {
        if !opacity.is_finite() || !(0.0..=1.0).contains(&opacity) {
            return Err(Error::InvalidScene("opacity must be finite and in [0, 1]".into()));
        }
        Ok(Material {
            base_color: color.map(|c| srgb8_to_linear(c) as f32),
            opacity: opacity as f32,
            metallic: 0.0,
            roughness: SCALAR_ROUGHNESS,
            ior: SCALAR_IOR,
            lambertian: false,
        })
    }

    fn key(&self) -> [u32; 8] {
        let [r, g, b] = self.base_color;
        let [r, g, b, o, m, ro, i] = [r, g, b, self.opacity, self.metallic, self.roughness, self.ior].map(f32::to_bits);
        [r, g, b, o, m, ro, i, u32::from(self.lambertian)]
    }
}

/// One triangle, relative to [`FlatScene::origin`], with per-corner shading normals.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Triangle {
    pub v: [[f32; 3]; 3],
    pub n: [[f32; 3]; 3],
    pub material: u32,
}

impl Triangle {
    pub fn min(&self) -> [f32; 3] {
        let [a, b, c] = self.v;
        [0, 1, 2].map(|i| a[i].min(b[i]).min(c[i]))
    }
    pub fn max(&self) -> [f32; 3] {
        let [a, b, c] = self.v;
        [0, 1, 2].map(|i| a[i].max(b[i]).max(c[i]))
    }
    pub fn centroid(&self) -> [f32; 3] {
        let [a, b, c] = self.v;
        [0, 1, 2].map(|i| (a[i] + b[i] + c[i]) * (1.0 / 3.0))
    }
}

/// The traced scene: triangles, materials, and the world point they are relative to.
#[derive(Clone, Debug, Default)]
pub struct FlatScene {
    pub triangles: Vec<Triangle>,
    pub materials: Vec<Material>,
    /// World position of the local origin (the centre of the geometry's bounds), mm.
    pub origin: Vec3,
    /// Largest dimension of the geometry's bounds, mm (0 for an empty scene).
    pub extent: f64,
}

/// Counts a scene before flattening it: triangles, and whether any body is too large.
pub fn count_triangles(scene: &ProductScene) -> Result<usize> {
    if scene.meshes.len() > MAX_BODIES {
        return Err(Error::Limit(format!("more than {MAX_BODIES} product bodies")));
    }
    let mut n = 0usize;
    for body in &scene.meshes {
        n = n.checked_add(body.mesh.triangles.len()).ok_or_else(|| Error::Limit("triangle count overflow".into()))?;
        if n > MAX_TRIANGLES {
            return Err(Error::Limit(format!("the scene has more than {MAX_TRIANGLES} triangles")));
        }
    }
    Ok(n)
}

fn finite(v: Vec3) -> bool {
    v.x.is_finite() && v.y.is_finite() && v.z.is_finite()
}

fn f32x3(v: Vec3) -> [f32; 3] {
    [v.x as f32, v.y as f32, v.z as f32]
}

/// Flattens `scene`. `cancelled` is polled once per body. Degenerate (zero-area) triangles are
/// dropped; non-finite positions, bad indices and invalid looks are errors, never panics.
pub fn flatten(scene: &ProductScene, cancelled: &dyn Fn() -> bool) -> Result<FlatScene> {
    let count = count_triangles(scene)?;
    // Bounds of the referenced geometry (the scene's own bounds may be empty in a fixture).
    let (mut lo, mut hi) =
        (Vec3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY), Vec3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY));
    for body in &scene.meshes {
        for p in &body.mesh.positions {
            if !finite(*p) {
                return Err(Error::InvalidScene(format!("body {:?} has a non-finite vertex", body.name)));
            }
            lo = Vec3::new(lo.x.min(p.x), lo.y.min(p.y), lo.z.min(p.z));
            hi = Vec3::new(hi.x.max(p.x), hi.y.max(p.y), hi.z.max(p.z));
        }
    }
    let mut flat = FlatScene { triangles: reserve(count)?, materials: Vec::new(), origin: Vec3::ZERO, extent: 0.0 };
    if count == 0 || !(lo.x <= hi.x) {
        return Ok(flat);
    }
    let origin = (lo + hi) * 0.5;
    let extent = (hi.x - lo.x).max(hi.y - lo.y).max(hi.z - lo.z);
    if !origin.is_finite() || !extent.is_finite() || extent > 1e12 {
        return Err(Error::InvalidScene("the scene's bounds are not finite".into()));
    }
    flat.origin = origin;
    flat.extent = extent;
    let mut ids: HashMap<[u32; 8], u32> = HashMap::new();
    let mut material = |m: Material, materials: &mut Vec<Material>| -> Result<u32> {
        if let Some(id) = ids.get(&m.key()) {
            return Ok(*id);
        }
        if materials.len() >= MAX_MATERIALS {
            return Err(Error::Limit(format!("more than {MAX_MATERIALS} distinct looks")));
        }
        let id = materials.len() as u32;
        materials.push(m);
        ids.insert(m.key(), id);
        Ok(id)
    };
    for body in &scene.meshes {
        if cancelled() {
            return Err(Error::Cancelled);
        }
        let look = match body.surface {
            Some(s) => {
                if body.opacity != 1.0 {
                    return Err(Error::InvalidScene("opaque PBR requires opacity 1".into()));
                }
                Material::from_surface(s)
            }
            None => Material::scalar(body.color, body.opacity)?,
        };
        let body_id = material(look, &mut flat.materials)?;
        // The last appearance assigned to a face wins (the document's policy).
        let mut faces: BTreeMap<u32, u32> = BTreeMap::new();
        for face in &body.faces {
            let m = match face.surface {
                Some(s) => {
                    if face.opacity != 1.0 {
                        return Err(Error::InvalidScene("opaque PBR requires opacity 1".into()));
                    }
                    Material::from_surface(s)
                }
                None => Material::scalar(face.color, face.opacity)?,
            };
            faces.insert(face.face, material(m, &mut flat.materials)?);
        }
        let mesh = &body.mesh;
        let smooth = mesh.normals.len() == mesh.positions.len();
        for (i, tri) in mesh.triangles.iter().enumerate() {
            let corner = |k: usize| -> Result<Vec3> {
                let idx = tri.get(k).copied().unwrap_or(u32::MAX) as usize;
                mesh.positions
                    .get(idx)
                    .map(|p| *p - origin)
                    .ok_or_else(|| Error::InvalidScene(format!("body {:?} has a triangle index out of range", body.name)))
            };
            let (a, b, c) = (corner(0)?, corner(1)?, corner(2)?);
            let Some(geometric) = (b - a).cross(c - a).normalized() else { continue };
            let normal = |k: usize| -> Vec3 {
                if !smooth {
                    return geometric;
                }
                let idx = tri.get(k).copied().unwrap_or(u32::MAX) as usize;
                mesh.normals.get(idx).filter(|n| finite(**n)).and_then(|n| n.normalized()).unwrap_or(geometric)
            };
            let id = mesh.tri_face.get(i).and_then(|f| faces.get(f)).copied().unwrap_or(body_id);
            flat.triangles.push(Triangle {
                v: [f32x3(a), f32x3(b), f32x3(c)],
                n: [f32x3(normal(0)), f32x3(normal(1)), f32x3(normal(2))],
                material: id,
            });
        }
    }
    Ok(flat)
}

#[cfg(test)]
mod tests {
    use super::*;
    use solidcraft_geom::{Aabb3, Mesh};
    use solidcraft_render::{FaceAppearance, ProductMesh};
    use std::sync::Arc;

    fn quad(offset: Vec3) -> Mesh {
        Mesh {
            positions: vec![
                Vec3::new(0.0, 0.0, 0.0) + offset,
                Vec3::new(1.0, 0.0, 0.0) + offset,
                Vec3::new(1.0, 1.0, 0.0) + offset,
                Vec3::new(0.0, 1.0, 0.0) + offset,
            ],
            normals: vec![Vec3::Z; 4],
            triangles: vec![[0, 1, 2], [0, 2, 3]],
            tri_face: vec![0, 1],
            ..Default::default()
        }
    }

    fn body(mesh: Mesh, faces: Vec<FaceAppearance>) -> ProductMesh {
        ProductMesh { name: "b".into(), mesh: Arc::new(mesh), color: [255, 0, 0], opacity: 1.0, surface: None, faces }
    }

    #[test]
    fn looks_follow_face_precedence_and_are_shared() {
        let pbr = OpaqueSurface::new(Vec3::new(0.5, 0.5, 0.5), 1.0, 0.3, 1.5).unwrap();
        let faces = vec![
            FaceAppearance { face: 1, color: [0, 255, 0], opacity: 1.0, surface: None },
            FaceAppearance { face: 1, color: [0, 0, 0], opacity: 1.0, surface: Some(pbr) },
        ];
        let scene =
            ProductScene { meshes: vec![body(quad(Vec3::ZERO), faces), body(quad(Vec3::new(5.0, 0.0, 0.0)), Vec::new())], bounds: Aabb3::EMPTY };
        let flat = flatten(&scene, &|| false).unwrap();
        assert_eq!(flat.triangles.len(), 4);
        // Red (shared by both bodies), the replaced green face look and the PBR face look.
        assert_eq!(flat.materials.len(), 3, "the red look is shared by both bodies");
        let m = flat.materials[flat.triangles[1].material as usize];
        assert_eq!((m.metallic, m.roughness), (1.0, 0.3), "the last face assignment wins");
        assert_eq!(flat.triangles[0].material, flat.triangles[2].material);
        assert!((flat.origin - Vec3::new(3.0, 0.5, 0.0)).len() < 1e-12);
        assert_eq!(flat.extent, 6.0);
        assert_eq!(flat.triangles[0].v[0], [-3.0, -0.5, 0.0]);
    }

    #[test]
    fn hostile_geometry_is_an_error_or_dropped_never_a_panic() {
        let mut bad = quad(Vec3::ZERO);
        bad.positions[1] = Vec3::new(f64::NAN, 0.0, 0.0);
        let scene = ProductScene { meshes: vec![body(bad, Vec::new())], bounds: Aabb3::EMPTY };
        assert!(matches!(flatten(&scene, &|| false), Err(Error::InvalidScene(_))));
        let mut oob = quad(Vec3::ZERO);
        oob.triangles.push([0, 1, 99]);
        let scene = ProductScene { meshes: vec![body(oob, Vec::new())], bounds: Aabb3::EMPTY };
        assert!(matches!(flatten(&scene, &|| false), Err(Error::InvalidScene(_))));
        let mut degenerate = quad(Vec3::ZERO);
        degenerate.triangles.push([0, 0, 1]);
        degenerate.normals.clear();
        let scene = ProductScene { meshes: vec![body(degenerate, Vec::new())], bounds: Aabb3::EMPTY };
        let flat = flatten(&scene, &|| false).unwrap();
        assert_eq!(flat.triangles.len(), 2);
        assert_eq!(flat.triangles[0].n[0], [0.0, 0.0, 1.0], "missing normals fall back to the face normal");
        let mut opacity = body(quad(Vec3::ZERO), Vec::new());
        opacity.opacity = f64::NAN;
        assert!(flatten(&ProductScene { meshes: vec![opacity], bounds: Aabb3::EMPTY }, &|| false).is_err());
        let scene = ProductScene { meshes: vec![body(quad(Vec3::ZERO), Vec::new())], bounds: Aabb3::EMPTY };
        assert_eq!(flatten(&scene, &|| true).err(), Some(Error::Cancelled));
    }
}
