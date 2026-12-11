//! The GPU side: pipelines on a device ([`Gpu`]) and one render's buffers ([`Tracer`]).
//!
//! Everything is a compute dispatch over storage buffers; no texture formats, ray-tracing
//! extensions or optional features are required, and every binding stays within the device's
//! own `max_storage_buffer_binding_size` (checked before any allocation). Each sample is split
//! into bands of rows submitted separately ([`TILE_PIXELS`] per submission), so no single
//! command buffer runs long enough to trip a mobile GPU watchdog. Device loss, validation and
//! out-of-memory errors come back as [`Error`]s, never panics.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use solidcraft_geom::Vec3;
use solidcraft_render::Camera;
use wgpu::util::DeviceExt;

use crate::bvh::Bvh;
use crate::env::Environment;
use crate::scene::FlatScene;
use crate::{Error, Result, reserve};

/// Most pixels one submission traces (a band of whole rows, at least one row).
pub const TILE_PIXELS: u32 = 256 * 1024;
/// Longest wait for one batch of submissions before the render is failed.
pub const WAIT: std::time::Duration = std::time::Duration::from_secs(60);
/// Bytes of the trace uniform block.
const PARAMS_BYTES: usize = 12 * 16;
const TONE_BYTES: usize = 2 * 16;

/// What a render traces and how its pixels are developed.
#[derive(Clone, Debug, PartialEq)]
pub struct Settings {
    pub camera: Camera,
    pub width: u32,
    pub height: u32,
    /// Surface interactions after the first hit (0 = direct lighting only).
    pub max_bounces: u32,
    pub seed: u32,
    pub exposure_ev: f64,
    /// Radians about the world up axis.
    pub environment_rotation: f64,
    pub environment_intensity: f64,
    /// Linear-light background behind uncovered pixels (sRGB bytes, decoded).
    pub background: [u8; 3],
    pub transparent_background: bool,
    /// Luminance clamp per sample (0 = off). Clamping trades bias for fewer fireflies.
    pub sample_clamp: f32,
    /// Next-event estimation against the environment (off only for tests of the BSDF path).
    pub next_event: bool,
    /// Denoise the developed image ([`crate::denoise`]); off keeps the plain sample average.
    pub denoise: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            camera: Camera::default(),
            width: 256,
            height: 256,
            max_bounces: 8,
            seed: 0,
            exposure_ev: 0.0,
            environment_rotation: 0.0,
            environment_intensity: 1.0,
            background: [236, 240, 245],
            transparent_background: false,
            sample_clamp: 0.0,
            next_event: true,
            denoise: false,
        }
    }
}

/// The error a popped error scope caught. Native devices answer at once; a browser's answer
/// comes later and is not waited for.
fn popped(f: impl std::future::Future<Output = Option<wgpu::Error>>) -> Option<wgpu::Error> {
    let mut f = std::pin::pin!(f);
    match f.as_mut().poll(&mut std::task::Context::from_waker(std::task::Waker::noop())) {
        std::task::Poll::Ready(e) => e,
        std::task::Poll::Pending => None,
    }
}

fn scopes(device: &wgpu::Device) -> [wgpu::ErrorScopeGuard; 3] {
    [wgpu::ErrorFilter::OutOfMemory, wgpu::ErrorFilter::Internal, wgpu::ErrorFilter::Validation].map(|f| device.push_error_scope(f))
}

fn caught(scopes: [wgpu::ErrorScopeGuard; 3]) -> Option<String> {
    let mut failed = None;
    for scope in scopes.into_iter().rev() {
        if let Some(e) = popped(scope.pop()) {
            failed.get_or_insert(e.to_string());
        }
    }
    failed
}

/// The tracer's pipelines on one device.
pub struct Gpu {
    adapter: String,
    device: wgpu::Device,
    queue: wgpu::Queue,
    lost: Arc<AtomicBool>,
    trace: wgpu::ComputePipeline,
    trace_layout: wgpu::BindGroupLayout,
    tone: wgpu::ComputePipeline,
    tone_layout: wgpu::BindGroupLayout,
}

impl Gpu {
    /// Builds the pipelines on a device the caller owns (an application's window device).
    /// `lost` is a flag the caller's device-lost handling sets; a device has one lost callback,
    /// so this never installs its own on a shared device.
    pub fn new(adapter: impl Into<String>, device: wgpu::Device, queue: wgpu::Queue, lost: Arc<AtomicBool>) -> Result<Self> {
        let guard = scopes(&device);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("solidcraft pathtrace"),
            source: wgpu::ShaderSource::Wgsl(crate::SHADER.into()),
        });
        let entry = |binding: u32, ty: wgpu::BufferBindingType| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        };
        let storage = |read_only| wgpu::BufferBindingType::Storage { read_only };
        let trace_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("pathtrace trace"),
            entries: &[
                entry(0, wgpu::BufferBindingType::Uniform),
                entry(1, storage(true)),
                entry(2, storage(true)),
                entry(3, storage(false)),
                entry(7, storage(false)),
            ],
        });
        let tone_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("pathtrace tonemap"),
            entries: &[entry(4, wgpu::BufferBindingType::Uniform), entry(5, storage(true)), entry(6, storage(false))],
        });
        let pipeline = |layout: &wgpu::BindGroupLayout, entry: &str| {
            let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(entry),
                bind_group_layouts: &[Some(layout)],
                immediate_size: 0,
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&pl),
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let trace = pipeline(&trace_layout, "trace_main");
        let tone = pipeline(&tone_layout, "tonemap_main");
        if let Some(e) = caught(guard) {
            return Err(Error::Gpu(format!("the path tracing pipeline could not be built: {e}")));
        }
        Ok(Gpu { adapter: adapter.into(), device, queue, lost, trace, trace_layout, tone, tone_layout })
    }

    /// A device of its own, without a window (native only): the highest-performance adapter
    /// wgpu offers on this platform's native backends (Metal on Apple platforms).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn headless() -> Result<Self> {
        let mut desc = wgpu::InstanceDescriptor::new_without_display_handle_from_env();
        // Metal on Apple platforms, Vulkan or D3D12 elsewhere: backends with compute shaders.
        desc.backends &= wgpu::Backends::PRIMARY;
        let instance = wgpu::Instance::new(desc);
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            compatible_surface: None,
            ..Default::default()
        }))
        .map_err(|e| Error::NoAdapter(e.to_string()))?;
        let have = adapter.limits();
        // Ask for no more than the adapter has, and no more than the tracer uses.
        let limits = wgpu::Limits {
            max_storage_buffer_binding_size: have.max_storage_buffer_binding_size.min(1 << 30),
            max_buffer_size: have.max_buffer_size.min(1 << 30),
            ..wgpu::Limits::downlevel_defaults().using_resolution(have.clone())
        };
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("solidcraft pathtrace"),
            required_features: wgpu::Features::empty(),
            required_limits: limits,
            ..Default::default()
        }))
        .map_err(|e| Error::Device(e.to_string()))?;
        device.on_uncaptured_error(Arc::new(|e: wgpu::Error| log::error!("GPU path tracer: {e}")));
        let lost = Arc::new(AtomicBool::new(false));
        let seen = lost.clone();
        device.set_device_lost_callback(move |reason, message| {
            log::error!("GPU path tracer: the device was lost ({reason:?}): {message}");
            seen.store(true, Ordering::Release);
        });
        Self::new(adapter.get_info().name, device, queue, lost)
    }

    pub fn adapter_name(&self) -> &str {
        &self.adapter
    }

    pub fn is_lost(&self) -> bool {
        self.lost.load(Ordering::Acquire)
    }

    /// Largest storage binding (and buffer) this device takes, bytes.
    pub fn max_binding(&self) -> u64 {
        let l = self.device.limits();
        l.max_storage_buffer_binding_size.min(l.max_buffer_size)
    }
}

/// GPU bytes a render needs: (scene table, environment table, accumulation, output).
pub fn gpu_bytes(nodes: usize, triangles: usize, materials: usize, env_texels: usize, pixels: u64) -> Option<[u64; 4]> {
    let scene = (2 * nodes as u64).checked_add(6 * triangles as u64)?.checked_add(2 * materials as u64)?.checked_mul(16)?.max(16);
    let env = (env_texels as u64).checked_mul(16)?;
    Some([scene, env, pixels.checked_mul(16)?, pixels.checked_mul(4)?])
}

fn bits(v: [f32; 3], w: u32) -> [u32; 4] {
    [v[0].to_bits(), v[1].to_bits(), v[2].to_bits(), w]
}

/// The scene table (see the shader's header): nodes, triangles in leaf order, materials.
pub fn pack_scene(scene: &FlatScene, bvh: &Bvh) -> Result<(Vec<[u32; 4]>, u32, u32)> {
    let mut out = reserve(2 * bvh.nodes.len() + 6 * scene.triangles.len() + 2 * scene.materials.len() + 1)?;
    for n in &bvh.nodes {
        out.push(bits(n.min, n.first));
        out.push(bits(n.max, n.count));
    }
    let tri_offset = out.len();
    for &t in &bvh.order {
        let tri = scene.triangles.get(t as usize).ok_or_else(|| Error::Gpu("hierarchy names a missing triangle".into()))?;
        let [a, b, c] = tri.v;
        let e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        out.push(bits(a, tri.material));
        out.push(bits(e1, 0));
        out.push(bits(e2, 0));
        for n in tri.n {
            out.push(bits(n, 0));
        }
    }
    let mat_offset = out.len();
    for m in &scene.materials {
        let [r, g, b] = m.base_color;
        out.push([r.to_bits(), g.to_bits(), b.to_bits(), m.opacity.to_bits()]);
        out.push([m.metallic.to_bits(), m.roughness.to_bits(), m.ior.to_bits(), u32::from(m.lambertian)]);
    }
    if out.is_empty() {
        out.push([0; 4]);
    }
    let offset = |n: usize| u32::try_from(n).map_err(|_| Error::Limit("scene table too large".into()));
    Ok((out, offset(tri_offset)?, offset(mat_offset)?))
}

fn bytes<const N: usize, T: Copy>(data: &[[T; N]], to: impl Fn(T) -> [u8; 4]) -> Result<Vec<u8>> {
    let mut out = reserve(data.len() * N * 4)?;
    for v in data {
        for c in v {
            out.extend_from_slice(&to(*c));
        }
    }
    Ok(out)
}

/// One render on the GPU: uploaded scene, accumulated samples, and the read-back path.
pub struct Tracer {
    gpu: Arc<Gpu>,
    settings: Settings,
    params: [[u32; 4]; 12],
    params_buf: wgpu::Buffer,
    accum: wgpu::Buffer,
    /// The denoiser's guides (albedo and hit, normal), two per pixel, summed like `accum`.
    guide: wgpu::Buffer,
    out: wgpu::Buffer,
    tone_buf: wgpu::Buffer,
    trace_bind: wgpu::BindGroup,
    tone_bind: wgpu::BindGroup,
    samples: u32,
    _scene: wgpu::Buffer,
    _env: wgpu::Buffer,
}

impl Tracer {
    /// Uploads `scene` (with its hierarchy) and `env`, and allocates the accumulation buffers.
    /// Sizes are checked against the device before anything is allocated.
    pub fn new(gpu: Arc<Gpu>, scene: &FlatScene, bvh: &Bvh, env: &Environment, settings: Settings) -> Result<Self> {
        if gpu.is_lost() {
            return Err(Error::DeviceLost);
        }
        let (w, h) = (settings.width, settings.height);
        if w == 0 || h == 0 || w > 8192 || h > 8192 {
            return Err(Error::InvalidRequest("image size must be 1..=8192 per side".into()));
        }
        if !settings.camera.is_valid() {
            return Err(Error::InvalidRequest("invalid camera".into()));
        }
        for (v, name) in [
            (settings.exposure_ev, "exposure"),
            (settings.environment_rotation, "environment rotation"),
            (settings.environment_intensity, "environment intensity"),
        ] {
            if !v.is_finite() {
                return Err(Error::InvalidRequest(format!("{name} must be finite")));
            }
        }
        if !(0.0..=1e6).contains(&settings.environment_intensity) || !(-64.0..=64.0).contains(&settings.exposure_ev) {
            return Err(Error::InvalidRequest("environment intensity or exposure out of range".into()));
        }
        if settings.max_bounces > 1024 || !settings.sample_clamp.is_finite() || settings.sample_clamp < 0.0 {
            return Err(Error::InvalidRequest("bounce count or sample clamp out of range".into()));
        }
        let pixels = u64::from(w) * u64::from(h);
        let tables = env.tables()?;
        let need = gpu_bytes(bvh.nodes.len(), scene.triangles.len(), scene.materials.len(), tables.data.len(), pixels)
            .ok_or_else(|| Error::Limit("GPU buffer size overflow".into()))?;
        let max = gpu.max_binding();
        let guide_bytes = need[2].checked_mul(2).ok_or_else(|| Error::Limit("GPU buffer size overflow".into()))?;
        for (bytes, what) in need.iter().chain([&guide_bytes]).zip(["scene", "environment", "accumulation", "output", "denoising guide"]) {
            if *bytes > max {
                return Err(Error::Limit(format!("the {what} buffer needs {bytes} bytes; this GPU binds at most {max}")));
            }
        }
        let (table, tri_offset, mat_offset) = pack_scene(scene, bvh)?;
        let params = Self::params(&settings, scene, bvh, env, &tables, tri_offset, mat_offset)?;
        let device = &gpu.device;
        let guard = scopes(device);
        let storage = wgpu::BufferUsages::STORAGE;
        let scene_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("pathtrace scene"),
            contents: &bytes(&table, u32::to_le_bytes)?,
            usage: storage,
        });
        drop(table);
        let env_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("pathtrace environment"),
            contents: &bytes(&tables.data, f32::to_le_bytes)?,
            usage: storage,
        });
        let params_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pathtrace params"),
            size: PARAMS_BYTES as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let accum = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pathtrace accumulation"),
            size: need[2],
            usage: storage | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let guide = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pathtrace denoising guide"),
            size: guide_bytes,
            usage: storage | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let out = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pathtrace output"),
            size: need[3],
            usage: storage | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let tone_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pathtrace tonemap params"),
            size: TONE_BYTES as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let trace_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pathtrace trace"),
            layout: &gpu.trace_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: scene_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: env_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: accum.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: guide.as_entire_binding() },
            ],
        });
        let tone_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pathtrace tonemap"),
            layout: &gpu.tone_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 4, resource: tone_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: accum.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: out.as_entire_binding() },
            ],
        });
        if let Some(e) = caught(guard) {
            return Err(Error::Gpu(format!("allocating the render's buffers: {e}")));
        }
        Ok(Tracer {
            gpu,
            settings,
            params,
            params_buf,
            accum,
            guide,
            out,
            tone_buf,
            trace_bind,
            tone_bind,
            samples: 0,
            _scene: scene_buf,
            _env: env_buf,
        })
    }

    fn params(
        settings: &Settings,
        scene: &FlatScene,
        bvh: &Bvh,
        env: &Environment,
        tables: &crate::env::Tables,
        tri: u32,
        mat: u32,
    ) -> Result<[[u32; 4]; 12]> {
        let cam = &settings.camera;
        let (r, u, b) = cam.basis();
        let hh = cam.half_height();
        let aspect = f64::from(settings.width) / f64::from(settings.height);
        let local = |p: Vec3| p - scene.origin;
        let ortho = cam.fov <= 0.0;
        let eye = if ortho { local(cam.target + b * (cam.distance * 4.0)) } else { local(cam.eye()) };
        let fwd = -b * cam.distance;
        let right = r * (hh * aspect);
        let up = u * hh;
        // World -> environment frame: the camera's Z-up frame, then the setup's rotation.
        let rot = settings.environment_rotation;
        let row = |axis: usize| -> Vec3 {
            // Row `axis` of R = Rz(-rot) * to_frame, as the images of the world basis.
            let image = |e: Vec3| {
                let f = cam.to_frame(e);
                let (s, c) = (-rot).sin_cos();
                let v = Vec3::new(c * f.x - s * f.y, s * f.x + c * f.y, f.z);
                [v.x, v.y, v.z][axis]
            };
            Vec3::new(image(Vec3::X), image(Vec3::Y), image(Vec3::Z))
        };
        let eps = (scene.extent * 2e-5).max(1e-6);
        let f = |v: Vec3, w: f32| [(v.x as f32).to_bits(), (v.y as f32).to_bits(), (v.z as f32).to_bits(), w.to_bits()];
        let vectors = [eye, fwd, right, up, row(0), row(1), row(2)];
        if vectors.iter().any(|v| !v.is_finite()) || !(eps.is_finite()) {
            return Err(Error::InvalidRequest("the camera does not give finite rays".into()));
        }
        let count = |n: usize| u32::try_from(n).map_err(|_| Error::Limit("scene too large".into()));
        Ok([
            f(eye, if ortho { 1.0 } else { 0.0 }),
            f(fwd, 0.0),
            f(right, 0.0),
            f(up, 0.0),
            f(row(0), 0.0),
            f(row(1), 0.0),
            f(row(2), 0.0),
            [settings.width, settings.height, 0, settings.height],
            [tri, mat, count(scene.triangles.len())?, count(bvh.nodes.len())?],
            [0, settings.seed, settings.max_bounces, env.width()],
            [env.height(), u32::from(settings.next_event && tables.total > 0.0), 0, 0],
            [tables.total.to_bits(), (settings.environment_intensity as f32).to_bits(), (eps as f32).to_bits(), settings.sample_clamp.to_bits()],
        ])
    }

    /// What this render was set up with.
    pub fn settings(&self) -> &Settings {
        &self.settings
    }

    pub fn samples(&self) -> u32 {
        self.samples
    }

    /// Submits `count` more samples per pixel and waits for them. Each sample is split into
    /// row bands of at most [`TILE_PIXELS`], one submission each.
    pub fn sample(&mut self, count: u32) -> Result<()> {
        let gpu = self.gpu.clone();
        if gpu.is_lost() {
            return Err(Error::DeviceLost);
        }
        let (w, h) = (self.settings.width, self.settings.height);
        let rows = (TILE_PIXELS / w).clamp(1, h);
        let guard = scopes(&gpu.device);
        let mut last = None;
        for _ in 0..count {
            let index = self.samples;
            let mut y = 0;
            while y < h {
                let band = rows.min(h - y);
                let mut p = self.params;
                p[7] = [w, h, y, band];
                p[9][0] = index;
                gpu.queue.write_buffer(&self.params_buf, 0, &bytes(&p, u32::to_le_bytes)?);
                let mut enc = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("pathtrace sample") });
                {
                    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("pathtrace sample"), timestamp_writes: None });
                    pass.set_pipeline(&gpu.trace);
                    pass.set_bind_group(0, &self.trace_bind, &[]);
                    pass.dispatch_workgroups(w.div_ceil(8), band.div_ceil(8), 1);
                }
                last = Some(gpu.queue.submit([enc.finish()]));
                if gpu.is_lost() {
                    return Err(Error::DeviceLost);
                }
                y += band;
            }
            self.samples = self.samples.checked_add(1).ok_or_else(|| Error::Limit("sample count overflow".into()))?;
        }
        if let Some(e) = caught(guard) {
            return Err(Error::Gpu(e));
        }
        if let Some(index) = last {
            self.wait(index)?;
        }
        Ok(())
    }

    fn wait(&self, index: wgpu::SubmissionIndex) -> Result<()> {
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.gpu
                .device
                .poll(wgpu::PollType::Wait { submission_index: Some(index), timeout: Some(WAIT) })
                .map_err(|e| if self.gpu.is_lost() { Error::DeviceLost } else { Error::Gpu(format!("waiting for samples: {e}")) })?;
        }
        #[cfg(target_arch = "wasm32")]
        let _ = index;
        if self.gpu.is_lost() {
            return Err(Error::DeviceLost);
        }
        Ok(())
    }

    /// Copies `src` back to the CPU (native only).
    fn read(&self, src: &wgpu::Buffer, size: u64, prepare: impl FnOnce(&mut wgpu::CommandEncoder)) -> Result<Vec<u8>> {
        let gpu = &self.gpu;
        if gpu.is_lost() {
            return Err(Error::DeviceLost);
        }
        let guard = scopes(&gpu.device);
        let read = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pathtrace read-back"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("pathtrace read-back") });
        prepare(&mut enc);
        enc.copy_buffer_to_buffer(src, 0, &read, 0, size);
        let index = gpu.queue.submit([enc.finish()]);
        if let Some(e) = caught(guard) {
            return Err(Error::Gpu(e));
        }
        let slice = read.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.wait(index)?;
        match rx.try_recv() {
            Ok(Ok(())) => {}
            Ok(Err(e)) => return Err(Error::Gpu(format!("reading the image back: {e}"))),
            Err(_) => return Err(Error::Gpu("reading the image back without waiting is not supported here".into())),
        }
        let data = slice.get_mapped_range().map_err(|e| Error::Gpu(format!("reading the image back: {e}")))?;
        let mut out = reserve(size as usize)?;
        out.extend_from_slice(&data);
        Ok(out)
    }

    /// The averaged radiance and coverage per pixel (row-major, top row first).
    pub fn radiance(&self) -> Result<Vec<[f32; 4]>> {
        let pixels = u64::from(self.settings.width) * u64::from(self.settings.height);
        let raw = self.read(&self.accum, pixels * 16, |_| {})?;
        let n = self.samples.max(1) as f32;
        let mut out = reserve(pixels as usize)?;
        for px in raw.as_chunks::<16>().0 {
            let c = |i: usize| px.get(i * 4..i * 4 + 4).and_then(|b| b.try_into().ok()).map_or(0.0, f32::from_le_bytes) / n;
            out.push([c(0), c(1), c(2), c(3)]);
        }
        Ok(out)
    }

    /// Denoise the samples so far in place ([`crate::denoise`]): the developed image and
    /// [`Self::radiance`] show the result. More samples after this add to the denoised sum, so
    /// denoise once, after the last sample.
    pub fn denoise(&mut self) -> Result<()> {
        if self.samples == 0 {
            return Ok(());
        }
        let (w, h) = (self.settings.width as usize, self.settings.height as usize);
        let pixels = (w * h) as u64;
        let color = self.radiance()?;
        let raw = self.read(&self.guide, pixels * 32, |_| {})?;
        let float = |px: &[u8], i: usize| px.get(i * 4..i * 4 + 4).and_then(|b| b.try_into().ok()).map_or(0.0, f32::from_le_bytes);
        let mut albedo = reserve(w * h)?;
        let mut normal = reserve(w * h)?;
        for px in raw.as_chunks::<32>().0 {
            // The albedo averaged over the samples that hit a surface; the normals' mean direction.
            let hits = float(px, 3);
            albedo.push(if hits > 0.0 { [float(px, 0) / hits, float(px, 1) / hits, float(px, 2) / hits] } else { [0.0; 3] });
            let n = [float(px, 4), float(px, 5), float(px, 6)];
            let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
            normal.push(if len > 1e-6 { [n[0] / len, n[1] / len, n[2] / len] } else { [0.0; 3] });
        }
        let clean = crate::denoise::denoise(&crate::denoise::Image { width: w, height: h, color: &color, albedo: &albedo, normal: &normal });
        // Back into the accumulation as a sum, as the tone map expects.
        let n = self.samples as f32;
        let summed: Vec<[f32; 4]> = clean.iter().map(|c| c.map(|v| v * n)).collect();
        self.gpu.queue.write_buffer(&self.accum, 0, &bytes(&summed, f32::to_le_bytes)?);
        Ok(())
    }

    /// The developed image: straight-alpha sRGB8 RGBA, row-major, top row first.
    pub fn rgba8(&self) -> Result<Vec<u8>> {
        let (w, h) = (self.settings.width, self.settings.height);
        let bg = self.settings.background.map(|c| solidcraft_render::surface::srgb8_to_linear(c) as f32);
        let exposure = (2f64.powf(self.settings.exposure_ev)) as f32;
        let tone: [[u32; 4]; 2] = [
            [w, h, self.samples, u32::from(self.settings.transparent_background)],
            [bg[0].to_bits(), bg[1].to_bits(), bg[2].to_bits(), exposure.to_bits()],
        ];
        self.gpu.queue.write_buffer(&self.tone_buf, 0, &bytes(&tone, u32::to_le_bytes)?);
        let gpu = self.gpu.clone();
        let size = u64::from(w) * u64::from(h) * 4;
        self.read(&self.out, size, |enc| {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("pathtrace tonemap"), timestamp_writes: None });
            pass.set_pipeline(&gpu.tone);
            pass.set_bind_group(0, &self.tone_bind, &[]);
            pass.dispatch_workgroups(w.div_ceil(8), h.div_ceil(8), 1);
        })
    }
}
