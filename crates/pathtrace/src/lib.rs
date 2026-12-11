//! SolidCraft's progressive path tracer: product scenes traced on the GPU in WGSL compute
//! shaders through wgpu (Metal on iPad and Mac, Vulkan or D3D12 elsewhere). No ray-tracing
//! hardware extension is used: compute shaders and storage buffers only, sized against the
//! device's own limits.
//!
//! The pipeline:
//! - [`scene::flatten`] turns a [`solidcraft_render::ProductScene`] (the same captured product
//!   scene the CPU image executor draws) into world-space triangles and materials;
//! - [`bvh::build`] builds a binned-SAH bounding volume hierarchy on the CPU and flattens it
//!   depth first, so the GPU walks it with a small fixed stack;
//! - [`env::Environment`] is an equirectangular radiance map (the built-in studio, a constant,
//!   or decoded Radiance pixels) with the tables that importance-sample it;
//! - [`gpu::Tracer`] uploads all of that and accumulates samples progressively in a float
//!   buffer, then tone maps to 8-bit sRGB ([`tonemap`]);
//! - [`executor::PathTraceExecutor`] (native) is the `gpu-pathtrace` image executor the
//!   render job host runs: Final / Image / PNG with opaque PBR and progressive sampling.
//!
//! [`bsdf`], [`env`] and [`rng`] carry CPU mirrors of the shader's math so it can be tested
//! without a GPU. Sources for each method are noted where it is implemented and in
//! ATTRIBUTION.md; nothing is copied from another renderer.
#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unimplemented, clippy::todo, clippy::unreachable)]
#![forbid(unsafe_code)]

pub mod bsdf;
pub mod bvh;
pub mod denoise;
pub mod env;
#[cfg(not(target_arch = "wasm32"))]
pub mod executor;
pub mod gpu;
pub mod rng;
pub mod scene;
pub mod tonemap;

/// The executor ID registered with the render backend discovery.
pub const EXECUTOR_ID: &str = "gpu-pathtrace";

/// The WGSL kernels: ray generation, BVH traversal, the BSDF, environment sampling and the
/// tone map.
pub const SHADER: &str = include_str!("pathtrace.wgsl");

#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum Error {
    #[error("render cancelled")]
    Cancelled,
    #[error("path tracer limit exceeded: {0}")]
    Limit(String),
    #[error("invalid scene for the path tracer: {0}")]
    InvalidScene(String),
    #[error("invalid path tracer request: {0}")]
    InvalidRequest(String),
    #[error("could not reserve path tracer memory")]
    Allocation,
    #[error("no GPU adapter is available for the path tracer: {0}")]
    NoAdapter(String),
    #[error("the GPU device could not be opened: {0}")]
    Device(String),
    #[error("the GPU path tracer failed: {0}")]
    Gpu(String),
    #[error("the GPU device was lost (the graphics driver was reset); the render cannot continue")]
    DeviceLost,
}

pub type Result<T> = std::result::Result<T, Error>;

/// A `Vec` with `count` reserved, or [`Error::Allocation`] instead of an abort.
pub(crate) fn reserve<T>(count: usize) -> Result<Vec<T>> {
    let mut v = Vec::new();
    v.try_reserve_exact(count).map_err(|_| Error::Allocation)?;
    Ok(v)
}
