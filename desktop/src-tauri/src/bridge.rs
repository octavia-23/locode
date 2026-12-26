use serde_json::Value;
use std::{
    collections::VecDeque,
    io::{BufRead, BufReader, Write},
    process::{Child, ChildStdin, Command, Stdio},
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};
use tauri::{AppHandle, Emitter, Manager, State};

const GRACEFUL_WAIT_ATTEMPTS: usize = 40;
const GRACEFUL_WAIT_STEP: Duration = Duration::from_millis(50);
const MAX_STDERR_LINE_BYTES: usize = 4096;
const MAX_STDERR_TAIL_LINES: usize = 20;
const STDERR_EMIT_BURST_PER_SEC: usize = 20;

#[cfg(windows)]
mod job {
    use std::ffi::c_void;
    use std::num::NonZeroUsize;
    use std::os::windows::io::AsRawHandle;
    use std::process::Child;

    const JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS: i32 = 9;
    const JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE: u32 = 0x0000_2000;

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct IoCounters {
        read_operation_count: u64,
        write_operation_count: u64,
        other_operation_count: u64,
        read_transfer_count: u64,
        write_transfer_count: u64,
        other_transfer_count: u64,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct JobObjectBasicLimitInformation {
        per_process_user_time_limit: i64,
        per_job_user_time_limit: i64,
        limit_flags: u32,
        minimum_working_set_size: usize,
        maximum_working_set_size: usize,
        active_process_limit: u32,
        affinity: usize,
        priority_class: u32,
        scheduling_class: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub(super) struct JobObjectExtendedLimitInformation {
        basic_limit_information: JobObjectBasicLimitInformation,
        io_info: IoCounters,
        process_memory_limit: usize,
        job_memory_limit: usize,
        peak_process_memory_used: usize,
        peak_job_memory_used: usize,
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn CreateJobObjectW(lp_job_attributes: *const c_void, lp_name: *const u16) -> *mut c_void;
        fn SetInformationJobObject(
            h_job: *mut c_void,
            job_object_information_class: i32,
            lp_job_object_information: *const c_void,
            cb_job_object_information_length: u32,
        ) -> i32;
        fn AssignProcessToJobObject(h_job: *mut c_void, h_process: *mut c_void) -> i32;
        fn CloseHandle(h_object: *mut c_void) -> i32;
    }

    pub(super) struct JobObject(NonZeroUsize);

    // Win32 kernel Job Object handles are thread-safe and closed exactly once in Drop.
    unsafe impl Send for JobObject {}
    unsafe impl Sync for JobObject {}

    impl Drop for JobObject {
        fn drop(&mut self) {
            unsafe {
                let _ = CloseHandle(self.0.get() as *mut c_void);
            }
        }
    }

    pub(super) fn assign_kill_on_close(child: &Child) -> Result<JobObject, String> {
        let handle = unsafe { CreateJobObjectW(std::ptr::null(), std::ptr::null()) };
        let Some(nz) = NonZeroUsize::new(handle as usize) else {
            return Err("CreateJobObjectW returned null".to_string());
        };
        let job = JobObject(nz);

        let mut info = JobObjectExtendedLimitInformation::default();
        info.basic_limit_information.limit_flags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;

        let set_ok = unsafe {
            SetInformationJobObject(
                job.0.get() as *mut c_void,
                JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS,
                (&info as *const JobObjectExtendedLimitInformation).cast::<c_void>(),
                std::mem::size_of::<JobObjectExtendedLimitInformation>() as u32,
            )
        };
        if set_ok == 0 {
            return Err(format!(
                "SetInformationJobObject failed: {}",
                std::io::Error::last_os_error()
            ));
        }

        let assign_ok = unsafe {
            AssignProcessToJobObject(
                job.0.get() as *mut c_void,
                child.as_raw_handle().cast::<c_void>(),
            )
        };
        if assign_ok == 0 {
            return Err(format!(
                "AssignProcessToJobObject failed: {}",
                std::io::Error::last_os_error()
            ));
        }

        Ok(job)
    }

    #[cfg(test)]
    mod tests {
        use super::{assign_kill_on_close, JobObjectExtendedLimitInformation};
        use std::os::windows::process::CommandExt;
        use std::process::{Command, Stdio};
        use std::time::{Duration, Instant};

        #[test]
        fn extended_limit_info_matches_win32_layout() {
            #[cfg(target_pointer_width = "64")]
            assert_eq!(
                std::mem::size_of::<JobObjectExtendedLimitInformation>(),
                144
            );
            #[cfg(target_pointer_width = "32")]
            assert_eq!(
                std::mem::size_of::<JobObjectExtendedLimitInformation>(),
                112
            );
        }

        #[test]
        fn kill_on_close_terminates_assigned_child() {
            let mut child = Command::new("cmd.exe")
                .args(["/c", "ping -n 30 127.0.0.1 >nul"])
                .creation_flags(0x08000000)
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
                .expect("spawn dummy child");

            let job = match assign_kill_on_close(&child) {
                Ok(job) => job,
                Err(err) => {
                    let _ = child.kill();
                    let _ = child.wait();
                    panic!("assign_kill_on_close failed: {err}");
                }
            };

            assert!(
                child.try_wait().unwrap().is_none(),
                "child should still be running"
            );
            drop(job);

            let deadline = Instant::now() + Duration::from_secs(3);
            let exited = loop {
                if let Some(status) = child.try_wait().unwrap() {
                    break Some(status);
                }
                if Instant::now() >= deadline {
                    break None;
                }
                std::thread::sleep(Duration::from_millis(25));
            };
            if exited.is_none() {
                let _ = child.kill();
                let _ = child.wait();
                panic!("child was not terminated when JobObject handle closed");
            }
        }
    }
}

struct RunningWorker {
    child: Child,
    #[cfg(windows)]
    _job: Option<job::JobObject>,
}

type SharedStdin = Arc<Mutex<Option<ChildStdin>>>;

#[derive(Default)]
struct WorkerState {
    process: Option<RunningWorker>,
    stdin: Option<SharedStdin>,
    shutting_down: bool,
}

#[derive(Default)]
pub struct Worker(Arc<Mutex<WorkerState>>);

fn close_stdin_nonblocking(stdin_slot: Option<SharedStdin>) -> bool {
    let Some(stdin_arc) = stdin_slot else {
        return false;
    };
    let closed = if let Ok(mut guard) = stdin_arc.try_lock() {
        drop(guard.take());
        true
    } else {
        false
    };
    closed
}

impl Drop for Worker {
    fn drop(&mut self) {
        let (process, stdin_slot) = {
            let mut state = self.0.lock().unwrap_or_else(|e| e.into_inner());
            state.shutting_down = true;
            (state.process.take(), state.stdin.take())
        };
        let Some(mut running) = process else {
            return;
        };
        // Send EOF only if stdin is not currently blocked inside a pipe write so Drop never deadlocks.
        let sent_eof = close_stdin_nonblocking(stdin_slot);
        if sent_eof {
            for _ in 0..GRACEFUL_WAIT_ATTEMPTS {
                if let Ok(Some(_)) = running.child.try_wait() {
                    return;
                }
                std::thread::sleep(GRACEFUL_WAIT_STEP);
            }
        }
        let _ = running.child.kill();
        let _ = running.child.wait();
        // `running._job` drops here, closing the Job Object and terminating any surviving descendants.
    }
}

fn read_bounded_line<R: BufRead>(
    reader: &mut R,
    max_bytes: usize,
) -> std::io::Result<Option<String>> {
    let mut buf = Vec::new();
    let mut truncated = false;
    loop {
        let available = reader.fill_buf()?;
        if available.is_empty() {
            break;
        }
        if let Some(pos) = available.iter().position(|&b| b == b'\n') {
            let chunk = &available[..pos];
            if !truncated {
                let remaining = max_bytes.saturating_sub(buf.len());
                if chunk.len() > remaining {
                    buf.extend_from_slice(&chunk[..remaining]);
                    truncated = true;
                } else {
                    buf.extend_from_slice(chunk);
                }
            }
            reader.consume(pos + 1);
            break;
        }
        let chunk_len = available.len();
        if !truncated {
            let remaining = max_bytes.saturating_sub(buf.len());
            if chunk_len > remaining {
                buf.extend_from_slice(&available[..remaining]);
                truncated = true;
            } else {
                buf.extend_from_slice(available);
            }
        }
        reader.consume(chunk_len);
    }
    if buf.is_empty() && !truncated {
        return Ok(None);
    }
    if buf.last() == Some(&b'\r') {
        buf.pop();
    }
    let mut line = String::from_utf8_lossy(&buf).into_owned();
    if truncated {
        line.push_str("… [truncated]");
    }
    Ok(Some(line))
}

struct StderrRateLimiter {
    window_start: Option<Instant>,
    emitted: usize,
    limit: usize,
}

impl StderrRateLimiter {
    fn new(limit: usize) -> Self {
        Self {
            window_start: None,
            emitted: 0,
            limit,
        }
    }

    fn allow(&mut self, now: Instant) -> bool {
        match self.window_start {
            Some(start) if now.duration_since(start) < Duration::from_secs(1) => {}
            _ => {
                self.window_start = Some(now);
                self.emitted = 0;
            }
        }
        if self.emitted >= self.limit {
            return false;
        }
        self.emitted += 1;
        true
    }
}

fn push_tail(tail: &Mutex<VecDeque<String>>, line: String) {
    let mut guard = tail.lock().unwrap_or_else(|e| e.into_inner());
    if guard.len() >= MAX_STDERR_TAIL_LINES {
        guard.pop_front();
    }
    guard.push_back(line);
}

fn snapshot_tail(tail: &Mutex<VecDeque<String>>) -> String {
    let guard = tail.lock().unwrap_or_else(|e| e.into_inner());
    guard.iter().cloned().collect::<Vec<_>>().join("\n")
}

fn start(app: AppHandle) -> Result<(RunningWorker, SharedStdin), String> {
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
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("Could not launch Locode engine: {e}"))?;

    #[cfg(windows)]
    let job = match job::assign_kill_on_close(&child) {
        Ok(job) => Some(job),
        Err(err) => {
            eprintln!(
                "[locode-agent] Warning: failed to bind worker to kill-on-close job object: {err}"
            );
            None
        }
    };

    let stdin = child.stdin.take().ok_or("Missing agent input")?;
    let output = child.stdout.take().ok_or("Missing agent output")?;
    let stderr = child.stderr.take().ok_or("Missing agent stderr")?;

    let stderr_tail: Arc<Mutex<VecDeque<String>>> = Arc::new(Mutex::new(VecDeque::new()));
    let stderr_tail_writer = Arc::clone(&stderr_tail);
    let stderr_app = app.clone();
    std::thread::spawn(move || {
        let mut reader = BufReader::new(stderr);
        let mut limiter = StderrRateLimiter::new(STDERR_EMIT_BURST_PER_SEC);
        while let Ok(Some(line)) = read_bounded_line(&mut reader, MAX_STDERR_LINE_BYTES) {
            if line.trim().is_empty() {
                continue;
            }
            push_tail(&stderr_tail_writer, line.clone());
            if limiter.allow(Instant::now()) {
                eprintln!("[locode-agent] {line}");
                let _ = stderr_app.emit(
                    "agent",
                    serde_json::json!({ "type": "stderr", "text": line }),
                );
            }
        }
    });

    std::thread::spawn(move || {
        for line in BufReader::new(output).lines().map_while(Result::ok) {
            if let Some(payload) = line.strip_prefix("LOCODE:") {
                if let Ok(event) = serde_json::from_str::<Value>(payload) {
                    let _ = app.emit("agent", event);
                }
            }
        }
        let tail = snapshot_tail(&stderr_tail);
        let exit_event = if tail.is_empty() {
            serde_json::json!({ "type": "exit" })
        } else {
            serde_json::json!({ "type": "exit", "stderr": tail })
        };
        let _ = app.emit("agent", exit_event);
    });

    let stdin_arc = Arc::new(Mutex::new(Some(stdin)));
    Ok((
        RunningWorker {
            child,
            #[cfg(windows)]
            _job: job,
        },
        stdin_arc,
    ))
}

fn send_request(
    state_arc: &Arc<Mutex<WorkerState>>,
    app: AppHandle,
    payload: &[u8],
) -> Result<(), String> {
    // Acquire lifecycle mutex only to check/spawn and clone the stdin handle.
    let stdin_arc = {
        let mut state = state_arc.lock().map_err(|_| "Engine unavailable")?;
        if state.shutting_down {
            return Err("Engine shutting down".to_string());
        }
        if let Some(running) = state.process.as_mut() {
            if running
                .child
                .try_wait()
                .map_err(|e| e.to_string())?
                .is_some()
            {
                // Dropping the old RunningWorker closes its Job Object and reaps any orphans.
                state.process = None;
                let _ = close_stdin_nonblocking(state.stdin.take());
            }
        }
        if state.process.is_none() {
            let (running, stdin_arc) = start(app)?;
            state.process = Some(running);
            state.stdin = Some(Arc::clone(&stdin_arc));
        }
        state.stdin.clone().ok_or("Missing agent input")?
    };

    // Perform blocking pipe I/O outside the lifecycle mutex so status/kill/drop never deadlock.
    let mut guard = stdin_arc.lock().map_err(|_| "Engine input unavailable")?;
    let input = guard.as_mut().ok_or("Missing agent input")?;
    input
        .write_all(payload)
        .and_then(|()| input.flush())
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn request(
    app: AppHandle,
    worker: State<'_, Worker>,
    message: Value,
) -> Result<(), String> {
    let mut payload = serde_json::to_vec(&message).map_err(|e| e.to_string())?;
    payload.push(b'\n');
    let state_arc = Arc::clone(&worker.0);
    tauri::async_runtime::spawn_blocking(move || send_request(&state_arc, app, &payload))
        .await
        .map_err(|e| format!("Engine request task failed: {e}"))?
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn read_bounded_line_handles_normal_crlf_and_eof() {
        let mut cursor = Cursor::new(b"first\nsecond\r\nlast");
        assert_eq!(
            read_bounded_line(&mut cursor, 64).unwrap().as_deref(),
            Some("first")
        );
        assert_eq!(
            read_bounded_line(&mut cursor, 64).unwrap().as_deref(),
            Some("second")
        );
        assert_eq!(
            read_bounded_line(&mut cursor, 64).unwrap().as_deref(),
            Some("last")
        );
        assert_eq!(read_bounded_line(&mut cursor, 64).unwrap(), None);
    }

    #[test]
    fn read_bounded_line_truncates_and_resyncs_newline() {
        let mut cursor = Cursor::new(b"0123456789abcdef\nnext\n");
        assert_eq!(
            read_bounded_line(&mut cursor, 6).unwrap().as_deref(),
            Some("012345… [truncated]")
        );
        assert_eq!(
            read_bounded_line(&mut cursor, 6).unwrap().as_deref(),
            Some("next")
        );
        assert_eq!(read_bounded_line(&mut cursor, 6).unwrap(), None);
    }

    #[test]
    fn stderr_tail_keeps_latest_lines() {
        let tail = Mutex::new(VecDeque::new());
        for i in 0..(MAX_STDERR_TAIL_LINES + 5) {
            push_tail(&tail, format!("line-{i}"));
        }
        let text = snapshot_tail(&tail);
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), MAX_STDERR_TAIL_LINES);
        assert_eq!(lines[0], "line-5");
        assert_eq!(
            lines[MAX_STDERR_TAIL_LINES - 1],
            format!("line-{}", MAX_STDERR_TAIL_LINES + 4)
        );
    }

    #[test]
    fn rate_limiter_caps_burst_and_resets_after_window() {
        let start = Instant::now();
        let mut limiter = StderrRateLimiter::new(2);
        assert!(limiter.allow(start));
        assert!(limiter.allow(start));
        assert!(!limiter.allow(start + Duration::from_millis(999)));
        assert!(limiter.allow(start + Duration::from_secs(1)));
    }
}
