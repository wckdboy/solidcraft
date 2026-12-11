//! GPU smoke tests: the furnace, BRDF agreement with the CPU mirror, determinism, and the
//! executor through the render job host. They skip (with a note) on a machine without a GPU
//! adapter; `SOLIDCRAFT_REQUIRE_GPU=1` makes a missing adapter a failure.

use std::f64::consts::PI;
use std::sync::{Arc, OnceLock};

use solidcraft_geom::{Aabb3, Mesh, Vec3};
use solidcraft_pathtrace::bsdf::Bsdf;
use solidcraft_pathtrace::env::Environment;
use solidcraft_pathtrace::executor::PathTraceExecutor;
use solidcraft_pathtrace::gpu::{Gpu, Settings, Tracer};
use solidcraft_pathtrace::scene::{FlatScene, Material, Triangle};
use solidcraft_pathtrace::{bvh, scene};
use solidcraft_render::job::{CpuHost, ErrorCode, ImageRequest, JobId, Phase};
use solidcraft_render::surface::OpaqueSurface;
use solidcraft_render::{Camera, ProductMesh, ProductScene, RenderMode, StandardView};

fn gpu() -> Option<Arc<Gpu>> {
    static GPU: OnceLock<Result<Arc<Gpu>, String>> = OnceLock::new();
    match GPU.get_or_init(|| Gpu::headless().map(Arc::new).map_err(|e| e.to_string())) {
        Ok(g) => {
            eprintln!("GPU: {}", g.adapter_name());
            Some(g.clone())
        }
        Err(e) if std::env::var_os("SOLIDCRAFT_REQUIRE_GPU").is_some() => panic!("a GPU is required here: {e}"),
        Err(e) => {
            eprintln!("skipping: {e}");
            None
        }
    }
}

/// A UV sphere of radius `r` about `c`, with exact normals.
fn sphere(c: Vec3, r: f64, stacks: u32, slices: u32) -> Mesh {
    let mut m = Mesh::default();
    for i in 0..=stacks {
        let theta = PI * f64::from(i) / f64::from(stacks);
        for j in 0..=slices {
            let phi = 2.0 * PI * f64::from(j) / f64::from(slices);
            let n = Vec3::new(theta.sin() * phi.cos(), theta.sin() * phi.sin(), theta.cos());
            m.positions.push(c + n * r);
            m.normals.push(n);
        }
    }
    let row = slices + 1;
    for i in 0..stacks {
        for j in 0..slices {
            let (a, b, cc, d) = (i * row + j, i * row + j + 1, (i + 1) * row + j, (i + 1) * row + j + 1);
            m.triangles.push([a, cc, b]);
            m.triangles.push([b, cc, d]);
            m.tri_face.extend([0, 0]);
        }
    }
    m
}

/// A box with flat faces.
fn cuboid(lo: Vec3, hi: Vec3) -> Mesh {
    let mut m = Mesh::default();
    let faces = [
        (Vec3::X, [Vec3::new(hi.x, lo.y, lo.z), Vec3::new(hi.x, hi.y, lo.z), Vec3::new(hi.x, hi.y, hi.z), Vec3::new(hi.x, lo.y, hi.z)]),
        (-Vec3::X, [Vec3::new(lo.x, lo.y, lo.z), Vec3::new(lo.x, lo.y, hi.z), Vec3::new(lo.x, hi.y, hi.z), Vec3::new(lo.x, hi.y, lo.z)]),
        (Vec3::Y, [Vec3::new(lo.x, hi.y, lo.z), Vec3::new(lo.x, hi.y, hi.z), Vec3::new(hi.x, hi.y, hi.z), Vec3::new(hi.x, hi.y, lo.z)]),
        (-Vec3::Y, [Vec3::new(lo.x, lo.y, lo.z), Vec3::new(hi.x, lo.y, lo.z), Vec3::new(hi.x, lo.y, hi.z), Vec3::new(lo.x, lo.y, hi.z)]),
        (Vec3::Z, [Vec3::new(lo.x, lo.y, hi.z), Vec3::new(hi.x, lo.y, hi.z), Vec3::new(hi.x, hi.y, hi.z), Vec3::new(lo.x, hi.y, hi.z)]),
        (-Vec3::Z, [Vec3::new(lo.x, lo.y, lo.z), Vec3::new(lo.x, hi.y, lo.z), Vec3::new(hi.x, hi.y, lo.z), Vec3::new(hi.x, lo.y, lo.z)]),
    ];
    for (f, (n, q)) in faces.iter().enumerate() {
        let base = m.positions.len() as u32;
        m.positions.extend_from_slice(q);
        m.normals.extend([*n; 4]);
        m.triangles.push([base, base + 1, base + 2]);
        m.triangles.push([base, base + 2, base + 3]);
        m.tri_face.extend([f as u32, f as u32]);
    }
    m
}

/// Flat scene of `meshes`, all with material `m` (bypassing product looks).
fn flat(meshes: &[Mesh], m: Material) -> FlatScene {
    let mut s = FlatScene { materials: vec![m], ..Default::default() };
    let mut lo = Vec3::new(f64::MAX, f64::MAX, f64::MAX);
    let mut hi = -lo;
    for mesh in meshes {
        for p in &mesh.positions {
            lo = Vec3::new(lo.x.min(p.x), lo.y.min(p.y), lo.z.min(p.z));
            hi = Vec3::new(hi.x.max(p.x), hi.y.max(p.y), hi.z.max(p.z));
        }
        for t in &mesh.triangles {
            let v = t.map(|i| mesh.positions[i as usize]).map(|p| [p.x as f32, p.y as f32, p.z as f32]);
            let n = t.map(|i| mesh.normals[i as usize]).map(|p| [p.x as f32, p.y as f32, p.z as f32]);
            s.triangles.push(Triangle { v, n, material: 0 });
        }
    }
    s.extent = (hi.x - lo.x).max(hi.y - lo.y).max(hi.z - lo.z);
    s
}

fn ortho(view: StandardView, distance: f64) -> Camera {
    let mut c = Camera { fov: 0.0, distance, ..Default::default() };
    c.set_view(view);
    c
}

fn render(gpu: &Arc<Gpu>, scene: &FlatScene, env: &Environment, settings: Settings, samples: u32) -> Vec<[f32; 4]> {
    let bvh = bvh::build(&scene.triangles, &|| false).unwrap();
    let mut t = Tracer::new(gpu.clone(), scene, &bvh, env, settings).unwrap();
    t.sample(samples).unwrap();
    assert_eq!(t.samples(), samples);
    t.radiance().unwrap()
}

fn covered_mean(px: &[[f32; 4]]) -> (f64, usize) {
    let full: Vec<_> = px.iter().filter(|p| p[3] >= 1.0).collect();
    let mean = full.iter().map(|p| f64::from(p[0] + p[1] + p[2]) / 3.0).sum::<f64>() / full.len().max(1) as f64;
    (mean, full.len())
}

/// White Lambertian geometry under a uniform white environment reflects exactly the incident
/// radiance, after any number of bounces: every covered pixel converges to 1. A sphere resting
/// in a box corner (concave, so light bounces between them) tests transport, traversal,
/// next-event estimation with MIS, and Russian roulette together; BSDF-only sampling must
/// agree.
#[test]
fn white_furnace_converges_to_the_environment_radiance() {
    let Some(gpu) = gpu() else { return };
    let scene = flat(
        &[
            sphere(Vec3::new(0.0, 0.0, 6.0), 6.0, 32, 64),
            cuboid(Vec3::new(-12.0, -12.0, -2.0), Vec3::new(12.0, 12.0, 0.0)),
            cuboid(Vec3::new(-12.0, 4.0, 0.0), Vec3::new(12.0, 6.0, 14.0)),
        ],
        Material::lambertian([1.0; 3]),
    );
    let env = Environment::constant([1.0; 3]).unwrap();
    for next_event in [true, false] {
        let settings = Settings { camera: ortho(StandardView::Iso, 60.0), width: 48, height: 48, max_bounces: 64, next_event, ..Default::default() };
        let t0 = std::time::Instant::now();
        let px = render(&gpu, &scene, &env, settings, 256);
        let (mean, n) = covered_mean(&px);
        eprintln!("furnace (NEE {next_event}): mean {mean:.4} over {n} covered pixels, {:?}", t0.elapsed());
        assert!(n > 400, "the scene covers the image ({n})");
        assert!((mean - 1.0).abs() < 0.02, "furnace mean {mean}");
        let worst = px.iter().filter(|p| p[3] >= 1.0).map(|p| (f64::from(p[0]) - 1.0).abs()).fold(0.0, f64::max);
        assert!(worst < 0.35, "per-pixel noise at 256 spp ({worst})");
        assert!(px.iter().all(|p| p.iter().all(|c| c.is_finite() && *c >= 0.0)));
    }
}

/// The shader's BRDF, sampling and environment estimator agree with the CPU mirror: a convex
/// sphere under a uniform environment shows, at its centre (seen head-on by an orthographic
/// camera), exactly the directional albedo of its look at normal incidence.
#[test]
fn centre_of_a_sphere_shows_the_cpu_directional_albedo() {
    let Some(gpu) = gpu() else { return };
    let env = Environment::constant([1.0; 3]).unwrap();
    for (base, metallic, roughness) in [(0.8f32, 0.0f32, 0.5f32), (0.9, 1.0, 0.3), (0.6, 0.5, 0.8)] {
        let m = Material { base_color: [base; 3], opacity: 1.0, metallic, roughness, ior: 1.5, lambertian: false };
        let scene = flat(&[sphere(Vec3::ZERO, 10.0, 64, 128)], m);
        let settings = Settings { camera: ortho(StandardView::Front, 30.0), width: 33, height: 33, max_bounces: 4, ..Default::default() };
        let px = render(&gpu, &scene, &env, settings, 2048);
        let mut centre = 0.0;
        for y in 15..18 {
            for x in 15..18 {
                centre += f64::from(px[y * 33 + x][0]);
            }
        }
        centre /= 9.0;
        // Quadrature of f cos over the hemisphere at normal incidence.
        let bsdf = Bsdf::new(&m);
        let (nt, np) = (1024, 256);
        let mut albedo = 0.0;
        for i in 0..nt {
            let mu = (i as f64 + 0.5) / nt as f64;
            for j in 0..np {
                let phi = 2.0 * PI * (j as f64 + 0.5) / np as f64;
                let s = (1.0 - mu * mu).sqrt();
                albedo += bsdf.eval(Vec3::Z, Vec3::new(s * phi.cos(), s * phi.sin(), mu)).x * mu;
            }
        }
        albedo *= 2.0 * PI / (nt * np) as f64;
        eprintln!("m={metallic} r={roughness}: GPU centre {centre:.4}, CPU albedo {albedo:.4}");
        assert!((centre - albedo).abs() < 0.02 * albedo.max(0.1), "GPU {centre} vs CPU {albedo}");
    }
}

#[test]
fn the_same_seed_renders_the_same_image() {
    let Some(gpu) = gpu() else { return };
    let scene =
        flat(&[sphere(Vec3::ZERO, 10.0, 16, 32)], Material::from_surface(OpaqueSurface::new(Vec3::new(0.7, 0.4, 0.2), 0.3, 0.4, 1.5).unwrap()));
    let env = Environment::studio();
    let settings = Settings { camera: ortho(StandardView::Iso, 30.0), width: 40, height: 30, ..Default::default() };
    let a = render(&gpu, &scene, &env, settings.clone(), 8);
    let b = render(&gpu, &scene, &env, settings.clone(), 8);
    assert_eq!(a, b);
    let c = render(&gpu, &scene, &env, Settings { seed: 1, ..settings }, 8);
    assert_ne!(a, c);
}

fn product() -> ProductScene {
    let gold = OpaqueSurface::new(Vec3::new(0.9, 0.6, 0.2), 1.0, 0.3, 1.5).unwrap();
    let meshes = vec![
        ProductMesh {
            name: "Ball".into(),
            mesh: Arc::new(sphere(Vec3::new(0.0, 0.0, 10.0), 10.0, 24, 48)),
            color: [200, 150, 60],
            opacity: 1.0,
            surface: Some(gold),
            faces: Vec::new(),
        },
        ProductMesh {
            name: "Base".into(),
            mesh: Arc::new(cuboid(Vec3::new(-30.0, -30.0, -4.0), Vec3::new(30.0, 30.0, 0.0))),
            color: [180, 185, 190],
            opacity: 1.0,
            surface: None,
            faces: Vec::new(),
        },
    ];
    let bounds = meshes.iter().fold(Aabb3::EMPTY, |b, m| b.union(&m.mesh.bounds()));
    ProductScene { meshes, bounds }
}

fn request(mode: RenderMode, samples: Option<u32>) -> ImageRequest {
    let mut camera = Camera { fov: 0.6, ..Default::default() };
    camera.set_view(StandardView::Iso);
    camera.fit(&product().bounds);
    ImageRequest { camera, width: 96, height: 64, mode, samples, ..Default::default() }
}

/// The executor runs through the same host and job protocol as the CPU executor: Final routes
/// to `gpu-pathtrace`, Preview still to `cpu-product`, and a sample count on a preview request
/// is refused rather than silently ignored.
#[test]
fn executor_renders_a_png_through_the_job_host() {
    let Some(gpu) = gpu() else { return };
    let host = CpuHost::cooperative_with(vec![Arc::new(PathTraceExecutor::new(gpu))]).unwrap();
    let ids: Vec<String> = host.descriptors().unwrap().iter().map(|d| d.id.as_str().to_string()).collect();
    assert_eq!(ids, ["cpu-product", "gpu-pathtrace"]);
    let job = host.submit(JobId { session: 1, serial: 1, generation: 1 }, 1, product(), request(RenderMode::Final, Some(16))).unwrap();
    assert_eq!(job.status().unwrap().resolved.executor.as_str(), "gpu-pathtrace");
    let mut last = 0;
    let mut glimpsed_while_running = false;
    for _ in 0..10_000 {
        if !host.pump(4096).unwrap() {
            break;
        }
        let p = job.status().unwrap().progress;
        assert!(p.done >= last || p.phase != Phase::Running, "progress does not go back");
        last = p.done;
        if p.phase == Phase::Running
            && let Some(g) = job.glimpse().unwrap()
        {
            assert_eq!((g.width, g.height, g.rgba.len()), (96, 64, 96 * 64 * 4), "a whole image so far");
            glimpsed_while_running = true;
        }
    }
    assert!(glimpsed_while_running, "the image so far is there to watch while it renders");
    let status = job.status().unwrap();
    assert_eq!(status.progress.phase, Phase::Completed, "{:?}", status.error);
    let frame = job.frame().unwrap().unwrap();
    assert_eq!(frame.info.executor.as_str(), "gpu-pathtrace");
    let img = image::load_from_memory(frame.png()).unwrap().to_rgba8();
    assert_eq!(img.dimensions(), (96, 64));
    // The gold ball is lit: its centre is neither background nor black.
    let c = img.get_pixel(48, 26).0;
    assert!(c[0] > 40 && c[0] > c[2], "{c:?}");
    // The last glimpse is the finished image.
    let last = job.glimpse().unwrap().unwrap();
    assert_eq!(last.rgba, img.into_raw(), "the last glimpse is the frame");

    let preview = host.submit(JobId { session: 1, serial: 2, generation: 2 }, 1, product(), request(RenderMode::Preview, None)).unwrap();
    assert_eq!(preview.status().unwrap().resolved.executor.as_str(), "cpu-product");
    preview.cancel().unwrap();
    let err = host.submit(JobId { session: 1, serial: 3, generation: 3 }, 1, product(), request(RenderMode::Preview, Some(4))).err().unwrap();
    assert_eq!(err.code, ErrorCode::HostUnavailable, "{err}");
    assert!(err.message.contains("Progressive"), "{err}");
}

#[test]
fn limits_and_cancellation_are_errors_not_crashes() {
    let Some(gpu) = gpu() else { return };
    let host = CpuHost::cooperative_with(vec![Arc::new(PathTraceExecutor::new(gpu.clone()))]).unwrap();
    let mut big = request(RenderMode::Final, None);
    big.width = 4096;
    big.height = 4096;
    assert!(host.admit(&product(), &big).is_err(), "over the pixel limit");
    let mut bad = request(RenderMode::Final, Some(70_000));
    assert!(host.admit(&product(), &bad).is_err());
    bad.samples = Some(4);
    bad.exposure_ev = f64::NAN;
    assert!(host.admit(&product(), &bad).is_err());
    // Cancel mid-render: the job ends cancelled, publishes nothing, and the host keeps working.
    let job = host.submit(JobId { session: 2, serial: 1, generation: 1 }, 1, product(), request(RenderMode::Final, Some(4000))).unwrap();
    host.pump(1).unwrap();
    host.pump(1).unwrap();
    job.cancel().unwrap();
    while host.pump(1).unwrap() {}
    assert_eq!(job.status().unwrap().progress.phase, Phase::Cancelled);
    assert!(job.frame().unwrap().is_none());
    assert_eq!(host.admitted_bytes(), 0);
    // An executor without a device is listed as unavailable and never selected.
    let none = CpuHost::cooperative_with(vec![Arc::new(PathTraceExecutor::unavailable("no adapter in this test"))]).unwrap();
    assert!(none.submit(JobId { session: 3, serial: 1, generation: 1 }, 1, product(), request(RenderMode::Final, None)).is_err());
    let _ = scene::MAX_TRIANGLES;
}

/// A few-sample render, denoised, is much closer to the converged image than the same samples
/// undenoised, and as bright: a sphere in a box corner under the studio (shadows, creases and
/// bounced light to keep).
#[test]
fn a_denoised_few_sample_render_is_closer_to_the_converged_one() {
    let Some(gpu) = gpu() else { return };
    let m = Material::from_surface(OpaqueSurface::new(Vec3::new(0.7, 0.6, 0.5), 0.0, 0.6, 1.5).unwrap());
    let scene = flat(
        &[
            sphere(Vec3::new(0.0, 0.0, 8.0), 8.0, 48, 96),
            cuboid(Vec3::new(-30.0, -30.0, -2.0), Vec3::new(30.0, 30.0, 0.0)),
            cuboid(Vec3::new(-30.0, 12.0, 0.0), Vec3::new(30.0, 14.0, 30.0)),
        ],
        m,
    );
    let env = Environment::studio();
    let settings = Settings { camera: ortho(StandardView::Iso, 80.0), width: 96, height: 72, ..Default::default() };
    let bvh = bvh::build(&scene.triangles, &|| false).unwrap();
    let take = |samples: u32, seed: u32, denoise: bool| {
        let mut t = Tracer::new(gpu.clone(), &scene, &bvh, &env, Settings { seed, denoise, ..settings.clone() }).unwrap();
        t.sample(samples).unwrap();
        if denoise {
            t.denoise().unwrap();
        }
        t.radiance().unwrap()
    };
    let truth = take(1024, 7, false);
    let noisy = take(4, 1, false);
    let clean = take(4, 1, true);
    let compare = |img: &[[f32; 4]]| {
        let (mut se, mut sum, mut sum_truth, mut n) = (0.0f64, 0.0f64, 0.0f64, 0usize);
        for (a, b) in img.iter().zip(&truth) {
            if a[3] >= 1.0 && b[3] >= 1.0 {
                for k in 0..3 {
                    let (x, y) = (f64::from(a[k].min(4.0)), f64::from(b[k].min(4.0)));
                    se += (x - y).powi(2);
                    sum += x;
                    sum_truth += y;
                }
                n += 3;
            }
        }
        ((se / n.max(1) as f64).sqrt(), sum / n.max(1) as f64, sum_truth / n.max(1) as f64)
    };
    let (noisy_err, noisy_mean, _) = compare(&noisy);
    eprintln!("4 spp mean {noisy_mean:.4}");
    let (clean_err, mean, mean_truth) = compare(&clean);
    eprintln!("4 spp error {noisy_err:.4}, denoised {clean_err:.4}; mean {mean:.4} vs converged {mean_truth:.4}");
    assert!(clean_err < noisy_err * 0.5, "denoising halves the error at least: {noisy_err} → {clean_err}");
    assert!((mean - mean_truth).abs() < 0.02 * mean_truth, "and keeps the brightness: {mean} vs {mean_truth}");
}
