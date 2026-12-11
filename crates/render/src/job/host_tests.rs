use super::*;
use crate::job::Glimpse;
use crate::{Camera, RenderFeature};
use solidcraft_geom::{Aabb3, Mesh};

fn request() -> ImageRequest {
    ImageRequest { camera: Default::default(), width: 16, height: 16, background: [40, 80, 120], transparent_background: false, ..Default::default() }
}
fn empty() -> ProductScene {
    ProductScene { meshes: Vec::new(), bounds: Aabb3::EMPTY }
}
fn id(owner: u64, serial: u64) -> JobId {
    JobId { session: owner, serial, generation: serial }
}
fn drain(host: &CpuHost) {
    for _ in 0..10_000 {
        if !host.pump(4096).unwrap() {
            return;
        }
    }
    panic!("small cooperative jobs did not drain");
}

#[test]
fn queue_is_bounded_and_cancelled_entries_release_their_reservations() {
    let host = CpuHost::cooperative();
    let a = host.submit(id(10, 1), 100, empty(), request()).unwrap();
    let b = host.submit(id(20, 1), 200, empty(), request()).unwrap();
    let before = host.admitted_bytes();
    assert_eq!(host.submit(id(30, 1), 300, empty(), request()).err().unwrap().code, ErrorCode::QueueFull);
    assert_eq!(host.admitted_bytes(), before);
    assert_eq!(a.cancel().unwrap().progress.phase, Phase::Cancelled);
    let c = host.submit(id(30, 1), 300, empty(), request()).unwrap();
    drain(&host);
    assert_eq!(a.status().unwrap().progress.phase, Phase::Cancelled);
    for (handle, owner, generation) in [(&b, 20, 200), (&c, 30, 300)] {
        let frame = handle.frame().unwrap().unwrap();
        assert_eq!(frame.info.job, id(owner, 1));
        assert_eq!(frame.info.scene_generation, generation);
        assert_eq!(frame.info.executor.as_str(), "cpu-product");
        assert_eq!(image::load_from_memory(frame.png()).unwrap().width(), 16);
    }
    assert!(host.admitted_bytes() > 0 && host.admitted_bytes() < before);
    let frame = b.frame().unwrap().unwrap();
    drop(b);
    drop(c);
    assert!(host.admitted_bytes() > 0, "an externally retained frame retains its lease");
    drop(frame);
    assert_eq!(host.admitted_bytes(), 0);
}

#[test]
fn cancellation_while_encoding_cannot_publish_a_late_frame() {
    let host = CpuHost::cooperative();
    let job = host.submit(id(1, 1), 8, empty(), request()).unwrap();
    for _ in 0..10_000 {
        host.pump(64).unwrap();
        let status = job.status().unwrap();
        if status.progress.phase == Phase::Encoding && status.progress.done > 0 {
            break;
        }
    }
    assert_eq!(job.status().unwrap().progress.phase, Phase::Encoding);
    assert_eq!(job.cancel().unwrap().progress.phase, Phase::Cancelling);
    drain(&host);
    assert_eq!(job.status().unwrap().progress.phase, Phase::Cancelled);
    assert!(job.frame().unwrap().is_none());
    assert_eq!(host.admitted_bytes(), 0);
}

#[test]
fn malformed_preparation_fails_the_job_without_stopping_the_host() {
    let host = CpuHost::cooperative();
    let scene = ProductScene {
        bounds: Aabb3::EMPTY,
        meshes: vec![crate::ProductMesh {
            name: "Broken".into(),
            mesh: Arc::new(Mesh { triangles: vec![[99, 99, 99]], ..Default::default() }),
            color: [0; 3],
            opacity: 1.0,
            surface: None,
            faces: Vec::new(),
        }],
    };
    let broken = host.submit(id(1, 1), 1, scene, request()).unwrap();
    drain(&host);
    let status = broken.status().unwrap();
    assert_eq!(status.progress.phase, Phase::Failed);
    assert_eq!(status.error.unwrap().code, ErrorCode::InvalidScene);
    assert!(broken.frame().unwrap().is_none());
    assert!(host.is_available());
    let healthy = host.submit(id(1, 2), 1, empty(), request()).unwrap();
    drain(&host);
    assert_eq!(healthy.status().unwrap().progress.phase, Phase::Completed);
}

#[test]
fn closing_the_host_cancels_active_and_queued_work() {
    let host = CpuHost::cooperative();
    let budget = host.0.shared.budget.clone();
    let active = host.submit(id(1, 1), 1, empty(), request()).unwrap();
    let queued = host.submit(id(2, 1), 1, empty(), request()).unwrap();
    host.pump(1).unwrap();
    drop(host);
    assert_eq!(active.status().unwrap().progress.phase, Phase::Cancelled);
    assert_eq!(queued.status().unwrap().progress.phase, Phase::Cancelled);
    assert_eq!(budget.used.load(Ordering::Acquire), 0);
}

#[test]
fn a_foreign_frame_is_rejected_even_if_a_broken_host_puts_it_in_the_result_slot() {
    let host = CpuHost::cooperative();
    let job = host.submit(id(1, 1), 1, empty(), request()).unwrap();
    drain(&host);
    {
        let mut data = job.0.data.lock().unwrap();
        let frame = Arc::get_mut(data.frame.as_mut().unwrap()).unwrap();
        frame.info.job.session = 2;
    }
    assert_eq!(job.frame().err().unwrap().code, ErrorCode::WrongOwner);
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn native_job_finishes_without_any_poll_or_ui_pump() {
    let host = CpuHost::for_platform().unwrap();
    assert_eq!(host.kind(), HostKind::NativeWorker);
    let job = host.submit(id(1, 1), 12, empty(), request()).unwrap();
    // A generous deadlock watchdog, not a performance assertion.
    let status = job.wait_timeout(std::time::Duration::from_secs(60)).unwrap();
    assert_eq!(status.progress.phase, Phase::Completed);
    assert_eq!(job.frame().unwrap().unwrap().info.scene_generation, 12);
}

/// A stand-in for an installed (GPU) executor: Final / Image / PNG, progressive, one PNG byte
/// per step; panics while starting when asked to.
struct Stub {
    id: &'static str,
    panic_on_begin: bool,
}
struct StubWork(u32);
impl ImageWork for StubWork {
    fn step(&mut self, _units: usize) -> Result<TaskPoll> {
        self.0 += 1;
        if self.0 < 3 {
            Ok(TaskPoll::Pending(Progress { phase: Phase::Running, done: u64::from(self.0), total: 3 }))
        } else {
            Ok(TaskPoll::Complete(vec![7]))
        }
    }
}
impl ImageExecutor for Stub {
    fn descriptor(&self) -> Result<ExecutorDescriptor> {
        Ok(ExecutorDescriptor {
            id: ExecutorId::new(self.id).unwrap(),
            availability: Availability::Available,
            profiles: vec![crate::RenderProfile {
                mode: crate::RenderMode::Final,
                operation: RenderOperation::Image,
                formats: vec![RenderFormat::Png],
                features: vec![RenderFeature::Pbr, RenderFeature::Progressive],
            }],
            limits: crate::RenderLimits::default(),
            scratch: crate::ScratchLayout::CPU_RASTER,
        })
    }
    fn admit(&self, scene: &ProductScene, request: &ImageRequest) -> Result<Admission> {
        crate::job::admit(scene, &ImageRequest { mode: crate::RenderMode::Preview, ..request.clone() })
    }
    fn begin(&self, _scene: ProductScene, _request: ImageRequest, _cancel: CancelToken) -> Result<Box<dyn ImageWork>> {
        assert!(!self.panic_on_begin, "stub executor panics while starting");
        Ok(Box::new(StubWork(0)))
    }
}

#[test]
fn installed_executors_are_resolved_by_mode_and_features_strictly() {
    let host = CpuHost::cooperative_with(vec![Arc::new(Stub { id: "gpu-stub", panic_on_begin: false })]).unwrap();
    let ids: Vec<_> = host.descriptors().unwrap().into_iter().map(|d| d.id).collect();
    assert_eq!(ids.iter().map(ExecutorId::as_str).collect::<Vec<_>>(), ["cpu-product", "gpu-stub"]);
    assert_eq!(host.descriptor().unwrap().id.as_str(), "cpu-product", "the single-descriptor API still names the CPU executor");
    let final_request = ImageRequest { mode: crate::RenderMode::Final, samples: Some(3), exposure_ev: 1.0, ..request() };
    let job = host.submit(id(1, 1), 5, empty(), final_request.clone()).unwrap();
    assert_eq!(job.status().unwrap().resolved.executor.as_str(), "gpu-stub");
    drain(&host);
    let frame = job.frame().unwrap().unwrap();
    assert_eq!((frame.png(), frame.info.executor.as_str()), (&[7u8][..], "gpu-stub"));
    // Preview stays on the CPU executor; it refuses what it cannot honour instead of dropping it.
    let preview = host.submit(id(1, 2), 5, empty(), request()).unwrap();
    assert_eq!(preview.status().unwrap().resolved.executor.as_str(), "cpu-product");
    drain(&host);
    let sampled = ImageRequest { samples: Some(4), ..request() };
    assert!(host.submit(id(1, 3), 5, empty(), sampled).err().unwrap().message.contains("Progressive"));
    let lit = ImageRequest { exposure_ev: 1.0, ..request() };
    assert_eq!(host.submit(id(1, 4), 5, empty(), lit).err().unwrap().code, ErrorCode::InvalidRequest);
    // Only the built-in host has no final executor.
    assert!(CpuHost::cooperative().submit(id(1, 5), 5, empty(), final_request).is_err());
    // Duplicate IDs and viewport profiles are refused when the host is built.
    assert!(CpuHost::cooperative_with(vec![Arc::new(Stub { id: "cpu-product", panic_on_begin: false })]).is_err());
    assert!(
        CpuHost::cooperative_with(vec![Arc::new(Stub { id: "gpu-a", panic_on_begin: false }), Arc::new(Stub { id: "gpu-a", panic_on_begin: false })])
            .is_err()
    );
}

#[test]
fn an_executor_panicking_while_starting_fails_its_job_and_the_host_survives() {
    let host = CpuHost::cooperative_with(vec![Arc::new(Stub { id: "gpu-stub", panic_on_begin: true })]).unwrap();
    let job = host.submit(id(1, 1), 1, empty(), ImageRequest { mode: crate::RenderMode::Final, ..request() }).unwrap();
    drain(&host);
    let status = job.status().unwrap();
    assert_eq!(status.progress.phase, Phase::Failed);
    assert_eq!(status.error.unwrap().code, ErrorCode::Internal);
    assert_eq!(host.admitted_bytes(), 0);
    let healthy = host.submit(id(1, 2), 1, empty(), request()).unwrap();
    drain(&host);
    assert_eq!(healthy.status().unwrap().progress.phase, Phase::Completed);
}

#[test]
fn older_requests_without_the_progressive_fields_still_deserialize() {
    let old: ImageRequest = serde_json::from_value(serde_json::json!({
        "camera": Camera::default(), "width": 8, "height": 4, "background": [1, 2, 3], "transparent_background": false
    }))
    .unwrap();
    assert_eq!((old.mode, old.samples, old.environment_intensity), (crate::RenderMode::Preview, None, 1.0));
    assert!(old.neutral_lighting());
}

/// A job that shows two glimpses of its image, then completes.
struct Glimpsing(u32);
impl ImageWork for Glimpsing {
    fn step(&mut self, _units: usize) -> Result<TaskPoll> {
        self.0 += 1;
        let progress = Progress { phase: Phase::Running, done: u64::from(self.0), total: 3 };
        match self.0 {
            1 => Ok(TaskPoll::Glimpse(progress, Glimpse { width: 2, height: 1, rgba: vec![10; 8] })),
            2 => Ok(TaskPoll::Glimpse(progress, Glimpse { width: 2, height: 1, rgba: vec![20; 8] })),
            _ => Ok(TaskPoll::Complete(vec![7])),
        }
    }
}
struct GlimpseStub;
impl ImageExecutor for GlimpseStub {
    fn descriptor(&self) -> Result<ExecutorDescriptor> {
        Stub { id: "gpu-glimpse", panic_on_begin: false }.descriptor()
    }
    fn admit(&self, scene: &ProductScene, request: &ImageRequest) -> Result<Admission> {
        Stub { id: "gpu-glimpse", panic_on_begin: false }.admit(scene, request)
    }
    fn begin(&self, _scene: ProductScene, _request: ImageRequest, _cancel: CancelToken) -> Result<Box<dyn ImageWork>> {
        Ok(Box::new(Glimpsing(0)))
    }
}

/// A progressive job's latest glimpse of its image is there to show while it runs, counts as
/// progress, and the last one stays once it completes.
#[test]
fn a_running_job_shows_its_latest_glimpse_and_keeps_the_last() {
    let host = CpuHost::cooperative_with(vec![Arc::new(GlimpseStub)]).unwrap();
    let job = host.submit(id(1, 1), 5, empty(), ImageRequest { mode: crate::RenderMode::Final, samples: Some(3), ..request() }).unwrap();
    assert!(job.glimpse().unwrap().is_none(), "nothing yet");
    // Starting the job takes the host's first pumps; then each step is one pump.
    for _ in 0..10 {
        if job.glimpse().unwrap().is_some() {
            break;
        }
        host.pump(1).unwrap();
    }
    let first = job.glimpse().unwrap();
    assert!(first.as_ref().is_some_and(|g| (g.width, g.height, g.rgba[0]) == (2, 1, 10)), "the first glimpse");
    assert_eq!(job.status().unwrap().progress.phase, Phase::Running, "still running");
    host.pump(1).unwrap();
    assert!(job.glimpse().unwrap().is_some_and(|g| g.rgba[0] == 20), "the latest replaces it");
    drain(&host);
    assert_eq!(job.status().unwrap().progress.phase, Phase::Completed);
    assert!(job.glimpse().unwrap().is_some_and(|g| g.rgba[0] == 20), "the last stays to look at");
}
