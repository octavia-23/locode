use serde_json::Value;
use std::{
    io::{BufRead, BufReader, Write},
    process::{Child, Command, Stdio},
    sync::Mutex,
};
use tauri::{AppHandle, Emitter, Manager, State};

#[derive(Default)]
pub struct Worker(Mutex<Option<Child>>);

impl Drop for Worker {
    fn drop(&mut self) {
        if let Ok(Some(child)) = self.0.get_mut().map(Option::as_mut) {
            // EOF lets the agent shut down its owned llama-server before we exit.
            drop(child.stdin.take());
            for _ in 0..40 {
                if let Ok(Some(_)) = child.try_wait() {
                    return;
                }
                std::thread::sleep(std::time::Duration::from_millis(50));
            }
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

fn start(app: AppHandle) -> Result<Child, String> {
    let dir = if cfg!(debug_assertions) {
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
    } else {
        app.path().resource_dir().map_err(|e| e.to_string())?
    }
    .join("agent");
    let data = app.path().app_local_data_dir().map_err(|e| e.to_string())?;
    let mut command = Command::new(dir.join(if cfg!(windows) { "node.exe" } else { "node" }));
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(0x08000000);
    }
    let mut child = command
        .current_dir(&dir)
        .arg("agent.mjs")
        .arg(data)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .map_err(|e| format!("Could not launch Locode engine: {e}"))?;
    let output = child.stdout.take().unwrap();
    std::thread::spawn(move || {
        for line in BufReader::new(output).lines().map_while(Result::ok) {
            if let Some(payload) = line.strip_prefix("LOCODE:") {
                if let Ok(event) = serde_json::from_str::<Value>(payload) {
                    let _ = app.emit("agent", event);
                }
            }
        }
        let _ = app.emit("agent", serde_json::json!({"type":"exit"}));
    });
    Ok(child)
}

#[tauri::command]
pub async fn request(
    app: AppHandle,
    worker: State<'_, Worker>,
    message: Value,
) -> Result<(), String> {
    let mut slot = worker.0.lock().map_err(|_| "Engine unavailable")?;
    if let Some(child) = slot.as_mut() {
        if child.try_wait().map_err(|e| e.to_string())?.is_some() {
            *slot = None;
        }
    }
    if slot.is_none() {
        *slot = Some(start(app)?);
    }
    let input = slot
        .as_mut()
        .and_then(|c| c.stdin.as_mut())
        .ok_or("Missing agent input")?;
    writeln!(input, "{message}").map_err(|e| e.to_string())
}
