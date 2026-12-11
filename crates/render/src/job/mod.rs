//! CPU product-image work and its device-independent, session-scoped protocol.
//! Hosts own execution; documents and history never contain these values.

use std::fmt;
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

use serde::{Deserialize, Serialize};

use crate::{BackendId, Camera, ExecutorDescriptor, ExecutorId, ProductScene, RenderMode};

mod host;
mod image;
pub use host::{CpuHost, HostKind, JobHandle, JobStatus, RenderFrame};
pub use image::{Admission, CpuProduct, Glimpse, ImageTask, TaskPoll, admit};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct JobId {
    pub session: u64,
    pub serial: u64,
    pub generation: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Phase {
    Queued,
    Preparing,
    Running,
    Encoding,
    Cancelling,
    Cancelled,
    Completed,
    Failed,
}

impl Phase {
    pub fn terminal(self) -> bool {
        matches!(self, Self::Cancelled | Self::Completed | Self::Failed)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct Progress {
    pub phase: Phase,
    pub done: u64,
    pub total: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ErrorCode {
    InvalidRequest,
    LimitExceeded,
    AllocationFailed,
    HostUnavailable,
    QueueFull,
    TimedOut,
    Cancelled,
    InvalidScene,
    EncodingFailed,
    WrongOwner,
    UnknownJob,
    NotCompleted,
    Internal,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct JobError {
    pub code: ErrorCode,
    pub message: String,
}

impl JobError {
    pub fn new(code: ErrorCode, message: impl Into<String>) -> Self {
        Self { code, message: message.into() }
    }
}

impl fmt::Display for JobError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}: {}", self.code, self.message)
    }
}
impl std::error::Error for JobError {}

pub type Result<T> = std::result::Result<T, JobError>;

#[derive(Clone, Default)]
pub struct CancelToken(Arc<AtomicBool>);

impl CancelToken {
    pub fn cancel(&self) {
        self.0.store(true, Ordering::Release);
    }
    pub fn is_cancelled(&self) -> bool {
        self.0.load(Ordering::Acquire)
    }
    pub fn check(&self) -> Result<()> {
        if self.is_cancelled() { Err(JobError::new(ErrorCode::Cancelled, "render cancelled")) } else { Ok(()) }
    }
}

/// Fully resolved input; no mutable session, topology graph or GPU resources.
///
/// The fields after `transparent_background` were added for progressive executors; they
/// default to the values every earlier request implied (preview mode, no sample count,
/// neutral exposure and environment), so older JSON requests still deserialize unchanged.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ImageRequest {
    pub camera: Camera,
    pub width: u32,
    pub height: u32,
    pub background: [u8; 3],
    pub transparent_background: bool,
    /// The requested mode; the host resolves the executor from it.
    #[serde(default = "preview_mode")]
    pub mode: RenderMode,
    /// Samples per pixel for a progressive executor. `None` uses the executor's default;
    /// a single-pass executor refuses an explicit count (strict policy, no silent downgrade).
    #[serde(default)]
    pub samples: Option<u32>,
    /// Exposure in stops, from the render setup.
    #[serde(default)]
    pub exposure_ev: f64,
    /// Environment rotation about the world up axis, radians, from the render setup.
    #[serde(default)]
    pub environment_rotation: f64,
    /// Environment radiance scale, from the render setup.
    #[serde(default = "unit_intensity")]
    pub environment_intensity: f64,
}

fn preview_mode() -> RenderMode {
    RenderMode::Preview
}
fn unit_intensity() -> f64 {
    1.0
}

impl Default for ImageRequest {
    fn default() -> Self {
        Self {
            camera: Camera::default(),
            width: 1024,
            height: 768,
            background: [236, 240, 245],
            transparent_background: false,
            mode: RenderMode::Preview,
            samples: None,
            exposure_ev: 0.0,
            environment_rotation: 0.0,
            environment_intensity: 1.0,
        }
    }
}

impl ImageRequest {
    /// Whether exposure and environment are at their neutral values (all a fixed-light executor
    /// can honour).
    pub fn neutral_lighting(&self) -> bool {
        self.exposure_ev == 0.0 && self.environment_rotation == 0.0 && self.environment_intensity == 1.0
    }
}

/// An image executor a host runs on its worker: the built-in CPU product rasterizer
/// ([`CpuProduct`]), or one an application installs from a higher layer (a GPU path tracer).
/// Implementations own their device resources; nothing here names a device type.
pub trait ImageExecutor: Send + Sync {
    /// The executor's complete, honest capability description.
    fn descriptor(&self) -> Result<ExecutorDescriptor>;
    /// Validates the scene and request against this executor's limits and estimates the host
    /// memory a job holds. Never allocates the job's buffers.
    fn admit(&self, scene: &ProductScene, request: &ImageRequest) -> Result<Admission>;
    /// Starts a job. Called on the host's worker; preparation may continue in [`ImageWork::step`].
    fn begin(&self, scene: ProductScene, request: ImageRequest, cancel: CancelToken) -> Result<Box<dyn ImageWork>>;
}

/// One job's incremental work. Each step does a bounded amount and checks cancellation.
pub trait ImageWork: Send {
    fn step(&mut self, units: usize) -> Result<TaskPoll>;
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ColourEncoding {
    Srgb,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum AlphaConvention {
    Straight,
}

#[derive(Clone, Debug, Serialize)]
pub struct FrameInfo {
    pub job: JobId,
    pub scene_generation: u64,
    pub backend: BackendId,
    pub executor: ExecutorId,
    pub width: u32,
    pub height: u32,
    pub encoding: ColourEncoding,
    pub alpha: AlphaConvention,
}
