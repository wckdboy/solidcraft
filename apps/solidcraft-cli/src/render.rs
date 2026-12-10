//! Complete headless image-job workflow through the same engine commands as the UI/MCP.
//! The host runs the CPU product executor and the GPU path tracer (`--mode final`).
use std::sync::Arc;

use serde_json::json;
use solidcraft_engine::{
    doc::render_settings::RenderSetup,
    render::{
        RenderMode,
        job::{CpuHost, ImageExecutor, JobId, Phase},
    },
};
use solidcraft_pathtrace::executor::PathTraceExecutor;

pub fn run(args: &[String]) -> Result<(), String> {
    let input = args.first().filter(|p| !p.starts_with('-')).ok_or("render requires an input design or script")?;
    let mut out = None;
    let mut setup = None;
    let mut width = None;
    let mut height = None;
    let mut transparent = false;
    let mut mode = None;
    let mut samples: Option<u32> = None;
    let mut overwrite = false;
    let mut timeout = 120u64;
    let mut i = 1;
    while let Some(arg) = args.get(i) {
        match arg.as_str() {
            "--transparent" => transparent = true,
            "--overwrite" => overwrite = true,
            "--out" | "--setup" | "--width" | "--height" | "--timeout" | "--mode" | "--samples" => {
                i += 1;
                let value = args.get(i).ok_or_else(|| format!("missing value for {arg}"))?;
                match arg.as_str() {
                    "--out" => out = Some(value.clone()),
                    "--setup" => setup = Some(value.clone()),
                    "--width" => width = Some(value.parse::<u32>().map_err(|_| "invalid width")?),
                    "--height" => height = Some(value.parse::<u32>().map_err(|_| "invalid height")?),
                    "--mode" => {
                        mode = Some(match value.as_str() {
                            "preview" => RenderMode::Preview,
                            "final" => RenderMode::Final,
                            _ => return Err("render mode must be preview or final".into()),
                        })
                    }
                    "--samples" => samples = Some(value.parse::<u32>().map_err(|_| "invalid sample count")?),
                    _ => timeout = value.parse::<u64>().map_err(|_| "invalid timeout")?,
                }
            }
            _ => return Err(format!("unknown render option: {arg}")),
        }
        i += 1;
    }
    if !(1..=3600).contains(&timeout) {
        return Err("render timeout must be 1..3600 seconds".into());
    }
    let out = out.ok_or("render requires --out FILE.png")?;
    let mut session = crate::load(input)?;
    session.execute("render.scene", &json!({})).map_err(|e| e.to_string())?;
    let mut settings = if let Some(name) = setup {
        session.doc.render.setups.get(&name).cloned().ok_or("no saved render setup with that name")?
    } else {
        let mut settings = RenderSetup::default();
        if let Some(camera) = session.camera {
            settings.camera = camera;
        } else {
            settings.camera.fit(&solidcraft_engine::product_scene::extract(&session).map_err(|e| e.to_string())?.bounds);
        }
        settings
    };
    if let Some(width) = width {
        settings.width = width;
    }
    if let Some(height) = height {
        settings.height = height;
    }
    if let Some(mode) = mode {
        settings.mode = mode;
    }
    // The GPU path tracer is opened only for a final or sampled request; without a device it
    // is listed as unavailable and such a request fails instead of falling back.
    let extra: Vec<Arc<dyn ImageExecutor>> =
        if settings.mode == RenderMode::Final || samples.is_some() { vec![Arc::new(PathTraceExecutor::headless())] } else { Vec::new() };
    session.set_render_job_host(Some(CpuHost::for_platform_with(extra).map_err(|e| e.to_string())?)).map_err(|e| e.to_string())?;
    let mut params = json!({"settings":settings,"transparent_background":transparent});
    if let Some(samples) = samples {
        params["samples"] = json!(samples);
    }
    let preflight = session.execute("render.preflight", &params).map_err(|e| e.to_string())?;
    let started = session.execute("render.start", &params).map_err(|e| e.to_string())?;
    let id: JobId = serde_json::from_value(started["job"].clone()).map_err(|e| e.to_string())?;
    let handle = session.render_job_handle(id).map_err(|e| e.to_string())?;
    let status = match handle.wait_timeout(std::time::Duration::from_secs(timeout)) {
        Ok(status) => status,
        Err(e) => {
            let _ = session.execute("render.cancel", &json!({"job":id}));
            return Err(e.to_string());
        }
    };
    if status.progress.phase != Phase::Completed {
        return Err(status.error.map_or_else(|| "render cancelled".into(), |e| e.to_string()));
    }
    let exported = session.execute("render.export", &json!({"job":id,"path":out,"overwrite":overwrite})).map_err(|e| e.to_string())?;
    println!("{}", crate::pretty(&json!({"preflight":preflight,"export":exported})));
    Ok(())
}
