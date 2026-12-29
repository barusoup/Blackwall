use crate::config::ServerLifecycle;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

#[cfg(windows)]
use std::os::windows::process::CommandExt;

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

/// Checks a provider's optional health URL. Returns `(reachable, loaded)`.
pub fn check_health(lc: &ServerLifecycle) -> (bool, bool) {
    let Some(url) = lc.health_url.as_deref() else {
        return (true, true);
    };
    let agent = ureq::AgentBuilder::new()
        .timeout(Duration::from_millis(800))
        .build();
    match agent.get(url).call() {
        Ok(resp) => {
            if let Ok(val) = resp.into_json::<serde_json::Value>() {
                let loaded = val.get("loaded").and_then(|v| v.as_bool()).unwrap_or(true);
                (true, loaded)
            } else {
                (true, true)
            }
        }
        Err(_) => (false, false),
    }
}

/// Ensures an externally managed server is running and (if configured) its model is loaded.
pub fn ensure_started_and_loaded(lc: &ServerLifecycle) -> Result<(), String> {
    let (up, loaded) = check_health(lc);
    if !up {
        if let Some(cmd_str) = lc.start_cmd.as_deref() {
            // Allow a quoted executable path in config while still passing
            // arguments separately via start_args.
            let mut cmd = Command::new(cmd_str.trim().trim_matches('"'));
            cmd.args(&lc.start_args)
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null());
            if let Some(wd) = lc.working_dir.as_deref() {
                cmd.current_dir(wd);
            }
            #[cfg(windows)]
            cmd.creation_flags(CREATE_NO_WINDOW);
            cmd.spawn().map_err(|e| format!("start server: {e}"))?;

            let deadline = Instant::now() + Duration::from_secs(30);
            let mut came_up = false;
            while Instant::now() < deadline {
                let (now_up, _) = check_health(lc);
                if now_up {
                    came_up = true;
                    break;
                }
                std::thread::sleep(Duration::from_millis(200));
            }
            if !came_up {
                return Err(format!(
                    "server did not become healthy{} within 30s",
                    lc.health_url
                        .as_deref()
                        .map(|u| format!(" at {u}"))
                        .unwrap_or_default()
                ));
            }
        } else {
            return Err("server is not reachable and no start_cmd is configured".into());
        }
    }

    if !loaded {
        let Some(load_url) = lc.load_url.as_deref() else {
            return Err(
                "server is running but the model is not loaded and no load_url is configured"
                    .into(),
            );
        };
        let body = lc
            .load_body
            .clone()
            .unwrap_or_else(|| serde_json::json!({}));
        let agent = ureq::AgentBuilder::new()
            // Loading a large local model can take minutes (disk reads, GPU
            // init); do not cut the loader off while it is working.
            .timeout(Duration::from_secs(240))
            .build();
        agent
            .post(load_url)
            .send_json(body)
            .map_err(|e| format!("load model: {e}"))?;
        // The load endpoint may return before the model is actually ready.
        let deadline = Instant::now() + Duration::from_secs(240);
        loop {
            let (up_now, now_loaded) = check_health(lc);
            if up_now && now_loaded {
                break;
            }
            if Instant::now() >= deadline {
                return Err("model load did not report ready within 240s".into());
            }
            std::thread::sleep(Duration::from_millis(250));
        }
    }
    Ok(())
}

pub fn request_unload(lc: &ServerLifecycle) {
    if let Some(url) = lc.unload_url.as_deref() {
        let agent = ureq::AgentBuilder::new()
            .timeout(Duration::from_secs(5))
            .build();
        let _ = agent.post(url).send_json(serde_json::json!({}));
    }
}

pub fn request_shutdown(lc: &ServerLifecycle) {
    if let Some(url) = lc.shutdown_url.as_deref() {
        let agent = ureq::AgentBuilder::new()
            .timeout(Duration::from_secs(5))
            .build();
        let _ = agent.post(url).send_json(serde_json::json!({}));
    }
}
