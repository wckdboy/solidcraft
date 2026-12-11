//! The `gpu-pathtrace` image executor: the path tracer behind the render job host's
//! [`ImageExecutor`] seam, so it runs through the same `render.preflight` / `render.start` /
//! `render.status` / `render.cancel` / `render.export` commands as the CPU product executor.
//!
//! Profile: Final / Image / PNG with the `pbr` and `progressive` features. It does not
//! advertise `hdri` (no Radiance file reaches it through a render request yet; it lights with
//! the built-in studio environment), `refraction` or EXR.

use std::sync::Arc;

use solidcraft_render::job::{
    Admission, CancelToken, ErrorCode, Glimpse, ImageExecutor, ImageRequest, ImageWork, JobError, Phase, Progress, TaskPoll,
};
use solidcraft_render::{
    Availability, ExecutorDescriptor, ExecutorId, ProductScene, RenderFeature, RenderFormat, RenderLimits, RenderMode, RenderOperation,
    RenderProfile, ScratchLayout,
};

use crate::env::Environment;
use crate::gpu::{Gpu, Settings, Tracer, gpu_bytes};
use crate::{Error, bvh, scene};

/// Samples per pixel when a request names none.
pub const DEFAULT_SAMPLES: u32 = 128;
/// Most samples per pixel a request may ask for.
pub const MAX_SAMPLES: u32 = 65_536;
/// Bounces after the first hit.
pub const DEFAULT_BOUNCES: u32 = 8;
/// Host-memory admission per job (scene, hierarchy, upload copies, read-back and PNG).
pub const MAX_JOB_BYTES: u64 = 384 * 1024 * 1024;
/// Pixel-samples submitted between two waits (bounds a step's latency and cancellation).
const PIXEL_SAMPLES_PER_STEP: u64 = 4_000_000;

/// Pixel scratch per output pixel: a float RGBA accumulator, packed RGBA8 on the GPU and its
/// read-back copy, and an encoding allowance.
pub const SCRATCH: ScratchLayout =
    ScratchLayout { sample_scale: 1, sample_bytes_per_pixel: 16, output_bytes_per_pixel: 8, encoding_bytes_per_pixel: 8 };

fn job_error(e: Error) -> JobError {
    let code = match &e {
        Error::Cancelled => ErrorCode::Cancelled,
        Error::Limit(_) => ErrorCode::LimitExceeded,
        Error::InvalidScene(_) => ErrorCode::InvalidScene,
        Error::InvalidRequest(_) => ErrorCode::InvalidRequest,
        Error::Allocation => ErrorCode::AllocationFailed,
        Error::NoAdapter(_) | Error::Device(_) | Error::DeviceLost => ErrorCode::HostUnavailable,
        Error::Gpu(_) => ErrorCode::Internal,
    };
    JobError::new(code, e.to_string())
}

/// The path tracer as an image executor. Holds its device (or why there is none) and the
/// environment it lights with.
pub struct PathTraceExecutor {
    gpu: std::result::Result<Arc<Gpu>, String>,
    environment: Arc<Environment>,
}

impl PathTraceExecutor {
    /// On an existing device (an application's), lit by the studio environment.
    pub fn new(gpu: Arc<Gpu>) -> Self {
        PathTraceExecutor { gpu: Ok(gpu), environment: Arc::new(Environment::studio()) }
    }

    /// On a device of its own; without one it stays installed but reports itself unavailable
    /// (with the reason) in discovery, and requests for it fail rather than fall back.
    pub fn headless() -> Self {
        match Gpu::headless() {
            Ok(gpu) => Self::new(Arc::new(gpu)),
            Err(e) => Self::unavailable(e.to_string()),
        }
    }

    pub fn unavailable(reason: impl Into<String>) -> Self {
        PathTraceExecutor { gpu: Err(reason.into()), environment: Arc::new(Environment::studio()) }
    }

    /// Lights renders with `environment` instead of the studio.
    pub fn with_environment(mut self, environment: Environment) -> Self {
        self.environment = Arc::new(environment);
        self
    }

    pub fn gpu(&self) -> Option<&Arc<Gpu>> {
        self.gpu.as_ref().ok()
    }

    fn device(&self) -> solidcraft_render::job::Result<&Arc<Gpu>> {
        match &self.gpu {
            Ok(g) if g.is_lost() => Err(job_error(Error::DeviceLost)),
            Ok(g) => Ok(g),
            Err(reason) => Err(JobError::new(ErrorCode::HostUnavailable, format!("the GPU path tracer is unavailable: {reason}"))),
        }
    }

    /// Limits from the device: 4096 per side, and no more pixels than its largest storage
    /// binding holds as float accumulators (4,194,304 at most).
    pub fn limits(&self) -> RenderLimits {
        let defaults = RenderLimits::default();
        let pixels = self.gpu.as_ref().map_or(defaults.max_pixels, |g| (g.max_binding() / 16).min(defaults.max_pixels));
        RenderLimits { max_dimension: defaults.max_dimension, max_pixels: pixels, max_scratch_bytes: defaults.max_scratch_bytes }
    }
}

impl ImageExecutor for PathTraceExecutor {
    fn descriptor(&self) -> solidcraft_render::job::Result<ExecutorDescriptor> {
        let availability = match self.device() {
            Ok(_) => Availability::Available,
            Err(e) => Availability::Unavailable { reason: e.message },
        };
        Ok(ExecutorDescriptor {
            id: ExecutorId::new(crate::EXECUTOR_ID).map_err(|e| JobError::new(ErrorCode::Internal, e.to_string()))?,
            availability,
            profiles: vec![RenderProfile {
                mode: RenderMode::Final,
                operation: RenderOperation::Image,
                formats: vec![RenderFormat::Png],
                features: vec![RenderFeature::Pbr, RenderFeature::Progressive],
            }],
            limits: self.limits(),
            scratch: SCRATCH,
        })
    }

    fn admit(&self, scene: &ProductScene, request: &ImageRequest) -> solidcraft_render::job::Result<Admission> {
        let gpu = self.device()?;
        let invalid = |m: &str| JobError::new(ErrorCode::InvalidRequest, m);
        if !request.camera.is_valid() {
            return Err(invalid("invalid image camera"));
        }
        if request.samples.is_some_and(|n| !(1..=MAX_SAMPLES).contains(&n)) {
            return Err(invalid("samples must be 1..=65536"));
        }
        if !request.exposure_ev.is_finite() || !(-32.0..=32.0).contains(&request.exposure_ev) {
            return Err(invalid("exposure must be finite and in [-32, 32]"));
        }
        if !request.environment_intensity.is_finite() || !(0.0..=100.0).contains(&request.environment_intensity) {
            return Err(invalid("environment intensity must be finite and in [0, 100]"));
        }
        if !request.environment_rotation.is_finite() || request.environment_rotation.abs() > 1e6 {
            return Err(invalid("environment rotation must be finite"));
        }
        let limits = self.limits();
        let (w, h) = (u64::from(request.width), u64::from(request.height));
        if w == 0 || h == 0 || w > limits.max_dimension || h > limits.max_dimension || w * h > limits.max_pixels {
            return Err(JobError::new(ErrorCode::LimitExceeded, "image size exceeds the path tracer's limits"));
        }
        let triangles = scene::count_triangles(scene).map_err(job_error)?;
        let mut faces = 0u64;
        for body in &scene.meshes {
            faces += body.faces.len() as u64;
            if !body.opacity.is_finite()
                || !(0.0..=1.0).contains(&body.opacity)
                || body.faces.iter().any(|f| !f.opacity.is_finite() || !(0.0..=1.0).contains(&f.opacity))
            {
                return Err(JobError::new(ErrorCode::InvalidScene, "invalid opacity"));
            }
        }
        let pixels = w * h;
        let texels = self.environment.width() as usize * self.environment.height() as usize + self.environment.height() as usize;
        // Materials are at most one per body plus one per face appearance.
        let materials = (scene.meshes.len() + faces as usize).min(scene::MAX_MATERIALS);
        let need = gpu_bytes(2 * triangles.max(1), triangles, materials, texels, pixels)
            .ok_or_else(|| JobError::new(ErrorCode::LimitExceeded, "GPU size overflow"))?;
        let max = gpu.max_binding();
        if need.iter().any(|b| *b > max) {
            return Err(JobError::new(
                ErrorCode::LimitExceeded,
                format!("the render needs a GPU buffer larger than this device binds ({max} bytes)"),
            ));
        }
        let t = triangles as u64;
        // Flattened triangles, centroids and leaf order, hierarchy nodes.
        let geometry = t * (std::mem::size_of::<scene::Triangle>() as u64 + 16) + 2 * t * std::mem::size_of::<bvh::Node>() as u64;
        // The packed scene and environment tables, each held twice while uploading.
        let preparation = 2 * (need[0] + need[1]) + 65_536;
        let pixel_scratch = SCRATCH.estimate(w, h).map_err(|e| JobError::new(ErrorCode::LimitExceeded, e.to_string()))?;
        let total = geometry
            .checked_add(preparation)
            .and_then(|n| n.checked_add(pixel_scratch))
            .ok_or_else(|| JobError::new(ErrorCode::LimitExceeded, "memory estimate overflow"))?;
        if total > MAX_JOB_BYTES {
            return Err(JobError::new(ErrorCode::LimitExceeded, "path tracer job exceeds its 384 MiB admission estimate"));
        }
        Ok(Admission {
            triangles: t,
            face_appearances: faces,
            geometry_bytes: geometry,
            pixel_scratch_bytes: pixel_scratch,
            preparation_bytes: preparation,
            estimated_total_bytes: total,
            encoded_limit: pixels * 8 + 65_536,
        })
    }

    fn begin(&self, scene: ProductScene, request: ImageRequest, cancel: CancelToken) -> solidcraft_render::job::Result<Box<dyn ImageWork>> {
        cancel.check()?;
        let gpu = self.device()?.clone();
        let samples = request.samples.unwrap_or(DEFAULT_SAMPLES);
        let pixels = u64::from(request.width) * u64::from(request.height);
        let per_step = (PIXEL_SAMPLES_PER_STEP / pixels.max(1)).clamp(1, u64::from(MAX_SAMPLES)) as u32;
        Ok(Box::new(Work { gpu, environment: self.environment.clone(), request, cancel, samples, per_step, stage: Stage::Prepare(Box::new(scene)) }))
    }
}

enum Stage {
    Prepare(Box<ProductScene>),
    Trace(Box<Tracer>),
    /// The developed image, shown as the last glimpse, to encode next.
    Encode(Vec<u8>),
    Done,
}

struct Work {
    gpu: Arc<Gpu>,
    environment: Arc<Environment>,
    request: ImageRequest,
    cancel: CancelToken,
    samples: u32,
    per_step: u32,
    stage: Stage,
}

impl Work {
    fn settings(&self) -> Settings {
        Settings {
            camera: self.request.camera,
            width: self.request.width,
            height: self.request.height,
            max_bounces: DEFAULT_BOUNCES,
            seed: 0,
            exposure_ev: self.request.exposure_ev,
            environment_rotation: self.request.environment_rotation,
            environment_intensity: self.request.environment_intensity,
            background: self.request.background,
            transparent_background: self.request.transparent_background,
            sample_clamp: 0.0,
            next_event: true,
            // A final render is developed denoised: far fewer samples look clean.
            denoise: true,
        }
    }
}

impl ImageWork for Work {
    fn step(&mut self, _units: usize) -> solidcraft_render::job::Result<TaskPoll> {
        self.cancel.check()?;
        match std::mem::replace(&mut self.stage, Stage::Done) {
            Stage::Prepare(scene) => {
                let cancel = self.cancel.clone();
                let cancelled = move || cancel.is_cancelled();
                let flat = scene::flatten(&scene, &cancelled).map_err(job_error)?;
                drop(scene);
                let bvh = bvh::build(&flat.triangles, &cancelled).map_err(job_error)?;
                self.cancel.check()?;
                let tracer = Tracer::new(self.gpu.clone(), &flat, &bvh, &self.environment, self.settings()).map_err(job_error)?;
                self.stage = Stage::Trace(Box::new(tracer));
                Ok(TaskPoll::Pending(Progress { phase: Phase::Running, done: 0, total: u64::from(self.samples) }))
            }
            Stage::Trace(mut tracer) => {
                let remaining = self.samples.saturating_sub(tracer.samples());
                if remaining > 0 {
                    tracer.sample(remaining.min(self.per_step)).map_err(job_error)?;
                    let done = tracer.samples();
                    let progress = Progress { phase: Phase::Running, done: u64::from(done), total: u64::from(self.samples) };
                    // The image so far, to watch it clear (not yet denoised: that is the end's).
                    let rgba = tracer.rgba8().map_err(job_error)?;
                    self.stage = Stage::Trace(tracer);
                    return Ok(TaskPoll::Glimpse(progress, Glimpse { width: self.request.width, height: self.request.height, rgba }));
                }
                if tracer.settings().denoise {
                    tracer.denoise().map_err(job_error)?;
                }
                let rgba = tracer.rgba8().map_err(job_error)?;
                drop(tracer);
                self.cancel.check()?;
                // The finished image shows while it is encoded, and stays shown after.
                self.stage = Stage::Encode(rgba.clone());
                let progress = Progress { phase: Phase::Encoding, done: u64::from(self.samples), total: u64::from(self.samples) };
                Ok(TaskPoll::Glimpse(progress, Glimpse { width: self.request.width, height: self.request.height, rgba }))
            }
            Stage::Encode(rgba) => {
                self.cancel.check()?;
                Ok(TaskPoll::Complete(encode_png(self.request.width, self.request.height, &rgba).map_err(job_error)?))
            }
            Stage::Done => Err(JobError::new(ErrorCode::NotCompleted, "render result already consumed")),
        }
    }
}

/// Straight-alpha RGBA8 with an sRGB chunk, as the CPU executor writes.
pub fn encode_png(width: u32, height: u32, rgba: &[u8]) -> crate::Result<Vec<u8>> {
    if rgba.len() as u64 != u64::from(width) * u64::from(height) * 4 {
        return Err(Error::Gpu("the developed image has the wrong size".into()));
    }
    let mut out = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut out, width, height);
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Eight);
        encoder.set_source_srgb(png::SrgbRenderingIntent::Perceptual);
        let mut writer = encoder.write_header().map_err(|e| Error::Gpu(format!("PNG encoding: {e}")))?;
        writer.write_image_data(rgba).map_err(|e| Error::Gpu(format!("PNG encoding: {e}")))?;
    }
    Ok(out)
}
