# GPU path tracer (`gpu-pathtrace`)

`crates/pathtrace` (`solidcraft-pathtrace`, layer 5) is a progressive, physically based path
tracer for product images. It runs on the GPU through wgpu compute shaders (Metal on iPad and
Mac, Vulkan or D3D12 elsewhere) and needs no ray-tracing hardware extension: compute pipelines
and storage buffers only, sized against the device's own limits. It is an image executor in
the existing [job host](render-jobs.md), so it uses the same `render.preflight`,
`render.start`, `render.status`, `render.cancel` and `render.export` commands, ownership,
cancellation and PNG export as the CPU product executor.

## What it renders

- **Scene:** the captured product scene the CPU executor draws (visible bodies, world-space
  meshes, body/face looks with the document's precedence). Positions are re-centred on the
  scene bounds for f32 precision.
- **Acceleration:** a binned-SAH BVH built on the CPU, stored depth first and walked with a
  64-entry stack (tree depth is capped at 48).
- **Surfaces:** SolidCraft's opaque metallic/roughness BRDF ([surface reference](render-surface.md)),
  evaluated exactly as the preview executors evaluate it, so a look means the same thing in
  preview and final. Sampling mixes a cosine lobe and GGX visible-normal sampling, with the
  full mixture pdf. A legacy colour-only look is traced as a dielectric of that colour
  (roughness 0.5, IOR 1.5); its opacity is stochastic coverage, **not** refraction.
- **Lighting:** an equirectangular environment, importance sampled (marginal/conditional CDF
  of luminance × sin θ), combined with BSDF sampling by multiple importance sampling (power
  heuristic). Render requests light with the built-in original studio: a grey dome and floor
  with three soft boxes in the directions and relative strengths of the preview's fixed
  lights. The setup's `environment_intensity`, `environment_rotation` (about the camera's up
  axis) and `exposure_ev` apply.
- **Transport:** up to 8 bounces after the first hit, Russian roulette after 3, non-finite
  samples discarded on the GPU.
- **Denoising:** final renders are denoised before they are developed (`crates/pathtrace/src/denoise.rs`):
  each pixel's first-hit albedo and normal are accumulated with the samples, the lighting
  (radiance with the albedo divided out) goes through five edge-avoiding à-trous passes
  (Dammertz et al. 2010) that stop at creases, colour boundaries and lighting changes, and the
  albedo is multiplied back. Coverage is never filtered. On the test scene (a sphere in a box
  corner under the studio) four samples' error against a 1,024-sample image falls by 64 %,
  with the brightness within 1 %. `Settings::denoise` (on for the executor) turns it off.
- **Output:** a float accumulation buffer averaged over the samples, exposure, the Narkowicz
  ACES-fit tone curve, then sRGB8 straight alpha. Uncovered pixels show the setup's
  background (or stay clear with `transparent_background`).
- **Determinism:** samples are seeded from (seed, sample index, pixel); the same request
  renders the same image on the same device.

Sources for each method are listed in [ATTRIBUTION.md](../ATTRIBUTION.md#path-tracer-methods).

## Executor profile and limits

```json
{
  "id": "gpu-pathtrace",
  "profiles": [{"mode": "final", "operation": "image", "formats": ["png"], "features": ["pbr", "progressive"]}],
  "limits": {"max_dimension": 4096, "max_pixels": 4194304, "max_scratch_bytes": 268435456},
  "scratch": {"sample_scale": 1, "sample_bytes_per_pixel": 16, "output_bytes_per_pixel": 8, "encoding_bytes_per_pixel": 8}
}
```

`max_pixels` is lowered on a device whose largest storage binding cannot hold that many
16-byte accumulators. It does **not** advertise `hdri` (no Radiance file reaches it through a
render request yet), `refraction`, `exr` or a preview profile. Without a GPU device it stays
listed as unavailable, with the reason, and final requests fail instead of falling back.

Mode and features choose the executor (strict resolution, lexicographic order): **Preview**
requests still go to `cpu-product`; **Final** requests go to `gpu-pathtrace`. A request with a
sample count requires `progressive`, so the single-pass CPU executor is never chosen for it,
and the CPU executor refuses non-default exposure or environment values rather than drop them.

Admission, per job: at most 524,288 triangles, 16,384 bodies and 65,536 distinct looks;
1–65,536 samples (default 128); every GPU buffer within the device's
`max_storage_buffer_binding_size`; at most 384 MiB of estimated host memory (scene,
hierarchy, upload copies, read-back and PNG), inside the host's shared 512 MiB pool. Each
sample is submitted in bands of at most 262,144 pixels, one command buffer each, so a single
submission stays short on mobile GPUs; the worker waits after about 4 million pixel-samples,
which bounds cancellation latency. Device loss, validation and out-of-memory errors, bad
geometry and non-finite values fail the job with an error; they never panic.

`render.start` / `render.preflight` take an optional runtime `samples` (1..=65536). It is not
saved in the document. `ImageRequest` gained `mode`, `samples`, `exposure_ev`,
`environment_rotation` and `environment_intensity`, all with defaults equal to what earlier
requests meant, so older JSON still deserializes.

## Run it

```sh
solidcraft-cli render examples/render-opaque-studio.json --out studio.png \
  --width 1280 --height 720 --mode final --samples 256
```

`--mode final` (or a saved setup whose mode is final, or `--samples`) opens a GPU device and
installs the path tracer beside the CPU executor; the reply's `preflight.resolved.executor`
names the executor that ran. A one-shot `solidcraft-cli exec render.start ...` does not keep a
host alive to finish a job; use `render` (or a persistent MCP session with a host installed)
for images. `render.backends` lists `gpu-pathtrace` in any session whose host installed it.

Measured on an Apple M3 Pro (Metal, macOS, dev build), `examples/render-opaque-studio.json`
at 1280 × 720, whole CLI run including model evaluation and device start: 1 spp 0.45 s,
256 spp 1.33 s, 1024 spp 3.85 s, about 3.3 ms per full-frame sample. These are single-machine
measurements, not iPad figures.

For a host application (such as an iPad shell) that owns a wgpu device, build the executor on
that device, `PathTraceExecutor::new(Arc::new(Gpu::new(name, device, queue, lost_flag)?))`,
and pass it to `CpuHost::for_platform_with`. `Gpu::new` never installs a device-lost callback
on a shared device; the caller sets the flag from its own handler.

## Tests

- CPU: BVH traversal equals brute force on random and axis-aligned rays; hierarchy structure;
  BSDF equals the documented opaque BRDF, reciprocity, sampled pdf equals evaluated pdf, pdf
  normalisation, sampled albedo equals quadrature (energy ≤ 1); environment pdf integrates
  to 1 and matches its samples, unbiased importance-sampled irradiance; tone curve and
  compositing; hostile geometry and maps are errors.
- GPU (skip without an adapter; `SOLIDCRAFT_REQUIRE_GPU=1` makes that a failure): a white
  Lambertian furnace (sphere in a box corner, uniform white environment) converges to 1.0
  within 2 %, with and without next-event estimation; the centre of a sphere matches the CPU
  directional albedo of three looks; same seed, same image; the executor renders a PNG
  through the job host, Preview still routes to `cpu-product`; limits and cancellation.

## Not yet

- **Workspace UI:** the Render workspace's Render Image section offers **Path traced (GPU)**, with
  **Samples per pixel** (128 to start), whenever the app's image host has a progressive final
  executor: Preflight and Start then send `mode: final` with that `samples`. The choice isn't
  saved in the render setup, so a document stays renderable where there is no GPU, and an
  executor that is listed but unavailable shows its reason instead. The SolidCraft desktop app
  and the MCP server don't install the path tracer yet (a host such as Trigon does); next is to
  build it on the app's wgpu device in `crates/ui-egui/src/lib.rs`, where the CPU host is made.
- **Progressive display:** jobs publish only the finished PNG. A viewport would read the
  accumulation buffer between samples.
- **Learned denoising** (the à-trous filter blurs fine detail it can't tell from noise, such
  as thin grooves in shadow), **adaptive sampling**, **textures** (the [texture input](render-texture-input.md)
  contracts exist), **transmission/glass** with refraction, **HDRI files** through a render
  request (the decoder exists: `Environment::from_hdr`), emission (the material model has
  none), EXR output.
- **iPad watchdog tiling:** bands are whole rows of at most 262,144 pixels; a fixed time
  budget per submission (smaller tiles on slower GPUs) is still to be measured on devices.
