//! In-process Tauri IPC bridge backed directly by [`locode_core::desktop_store::host::DesktopHost`].
//!
//! Replaces the legacy `node.exe` / `agent.mjs` stdio child sidecar with zero-copy
//! in-process dispatch while preserving the exact `bridge::request` command signature
//! and `"agent"` Tauri event channel contract.

use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use locode_core::desktop_store::host::DesktopHost;
use serde_json::Value;
use tauri::{AppHandle, Emitter, Manager, State};

#[derive(Default)]
struct WorkerState {
    host: Option<Arc<DesktopHost>>,
    shutting_down: bool,
}

#[derive(Default)]
pub struct Worker(Mutex<WorkerState>);

fn resolve_bundled_server(app: &AppHandle) -> PathBuf {
    let base = if cfg!(debug_assertions) {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
    } else {
        app.path()
            .resource_dir()
            .unwrap_or_else(|_| PathBuf::from(env!("CARGO_MANIFEST_DIR")))
    };
    let exe = if cfg!(windows) {
        "llama-server.exe"
    } else {
        "llama-server"
    };
    base.join("agent").join("llama").join(exe)
}

impl Worker {
    fn get_or_init_with<F>(&self, init: F) -> Result<Arc<DesktopHost>, String>
    where
        F: FnOnce() -> Result<Arc<DesktopHost>, String>,
    {
        let mut guard = self
            .0
            .lock()
            .map_err(|_| "Engine state unavailable".to_string())?;
        if guard.shutting_down {
            return Err("Engine shutting down.".into());
        }
        if let Some(ref existing) = guard.host {
            if existing.is_shutting_down() {
                guard.shutting_down = true;
                return Err("Engine shutting down.".into());
            }
            return Ok(Arc::clone(existing));
        }
        let host = init()?;
        guard.host = Some(Arc::clone(&host));
        Ok(host)
    }

    fn get_or_init(&self, app: &AppHandle) -> Result<Arc<DesktopHost>, String> {
        self.get_or_init_with(|| {
            let data_dir = app.path().app_local_data_dir().map_err(|e| e.to_string())?;
            let bundled_server = resolve_bundled_server(app);
            let emitter_app = app.clone();
            Ok(DesktopHost::new(
                data_dir,
                bundled_server,
                Arc::new(move |event| {
                    let _ = emitter_app.emit("agent", event);
                }),
            ))
        })
    }

    /// Synchronously cancels active tasks and closes all PTY terminals.
    pub fn shutdown_sync(&self) {
        let host = self.0.lock().ok().and_then(|mut g| {
            g.shutting_down = true;
            g.host.take()
        });
        if let Some(h) = host {
            h.shutdown_sync();
        }
    }

    /// Full graceful shutdown awaiting local inference server termination.
    pub async fn shutdown(&self) {
        let host = self.0.lock().ok().and_then(|mut g| {
            g.shutting_down = true;
            g.host.take()
        });
        if let Some(h) = host {
            h.shutdown().await;
        }
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        self.shutdown_sync();
    }
}

#[tauri::command]
pub async fn request(
    app: AppHandle,
    worker: State<'_, Worker>,
    message: Value,
) -> Result<(), String> {
    let host = worker.get_or_init(&app)?;
    host.handle_message(message).await;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use locode_core::desktop_store::host::{NON_RPC_REQUEST_TYPES, RPC_HANDLER_KEYS};
    use serde_json::json;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static BRIDGE_TEST_SEQ: AtomicUsize = AtomicUsize::new(0);

    fn temp_data_dir() -> PathBuf {
        let seq = BRIDGE_TEST_SEQ.fetch_add(1, Ordering::SeqCst);
        let dir =
            std::env::temp_dir().join(format!("locode-bridge-test-{}-{seq}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp data dir");
        dir
    }

    #[tokio::test]
    async fn worker_dispatches_in_process_and_shuts_down_cleanly() {
        let data_dir = temp_data_dir();
        let events: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
        let sink_events = Arc::clone(&events);
        let host = DesktopHost::new(
            data_dir.clone(),
            PathBuf::from("llama-server"),
            Arc::new(move |evt| {
                sink_events.lock().expect("events lock").push(evt);
            }),
        );

        let worker = Worker(Mutex::new(WorkerState {
            host: Some(Arc::clone(&host)),
            shutting_down: false,
        }));
        host.handle_message(json!({ "type": "prompts", "rid": "r1", "op": "list" }))
            .await;

        let captured = events.lock().expect("events lock").clone();
        assert!(captured.iter().any(|e| {
            e.get("type") == Some(&json!("reply"))
                && e.get("rid") == Some(&json!("r1"))
                && e.get("value").is_some_and(Value::is_array)
        }));
        assert_eq!(RPC_HANDLER_KEYS.len(), 13);
        assert_eq!(NON_RPC_REQUEST_TYPES.len(), 14);

        worker.shutdown().await;
        assert!(host.is_shutting_down());
        assert_eq!(host.active_terminal_count(), 0);
        assert!(worker.0.lock().expect("worker lock").host.is_none());
        assert!(worker.0.lock().expect("worker lock").shutting_down);

        let _ = std::fs::remove_dir_all(data_dir);
    }

    #[test]
    fn worker_drop_triggers_shutdown_sync() {
        let data_dir = temp_data_dir();
        let host = DesktopHost::new(
            data_dir.clone(),
            PathBuf::from("llama-server"),
            Arc::new(|_| {}),
        );
        {
            let _worker = Worker(Mutex::new(WorkerState {
                host: Some(Arc::clone(&host)),
                shutting_down: false,
            }));
        }
        assert!(host.is_shutting_down());
        let _ = std::fs::remove_dir_all(data_dir);
    }

    #[tokio::test]
    async fn worker_get_or_init_blocks_respawn_during_and_after_shutdown() {
        let data_dir = temp_data_dir();
        let init_calls = Arc::new(AtomicUsize::new(0));
        let host = DesktopHost::new(
            data_dir.clone(),
            PathBuf::from("llama-server"),
            Arc::new(|_| {}),
        );

        // Case 1: explicit shutdown marks worker shutting_down and blocks future get_or_init.
        let worker = Worker(Mutex::new(WorkerState {
            host: Some(Arc::clone(&host)),
            shutting_down: false,
        }));
        worker.shutdown().await;
        let calls_ref = Arc::clone(&init_calls);
        let dir_clone = data_dir.clone();
        let err = match worker.get_or_init_with(|| {
            calls_ref.fetch_add(1, Ordering::SeqCst);
            Ok(DesktopHost::new(
                dir_clone,
                PathBuf::from("llama-server"),
                Arc::new(|_| {}),
            ))
        }) {
            Ok(_) => panic!("expected shutdown error after shutdown()"),
            Err(e) => e,
        };
        assert_eq!(err, "Engine shutting down.");
        assert_eq!(init_calls.load(Ordering::SeqCst), 0);

        // Case 2: existing host already shutting down blocks fallthrough respawn.
        let host2 = DesktopHost::new(
            data_dir.clone(),
            PathBuf::from("llama-server"),
            Arc::new(|_| {}),
        );
        host2.shutdown_sync();
        let worker2 = Worker(Mutex::new(WorkerState {
            host: Some(host2),
            shutting_down: false,
        }));
        let calls_ref2 = Arc::clone(&init_calls);
        let dir_clone2 = data_dir.clone();
        let err2 = match worker2.get_or_init_with(|| {
            calls_ref2.fetch_add(1, Ordering::SeqCst);
            Ok(DesktopHost::new(
                dir_clone2,
                PathBuf::from("llama-server"),
                Arc::new(|_| {}),
            ))
        }) {
            Ok(_) => panic!("expected shutdown error when existing host is shutting down"),
            Err(e) => e,
        };
        assert_eq!(err2, "Engine shutting down.");
        assert_eq!(init_calls.load(Ordering::SeqCst), 0);
        assert!(worker2.0.lock().expect("worker lock").shutting_down);

        let _ = std::fs::remove_dir_all(data_dir);
    }
}
