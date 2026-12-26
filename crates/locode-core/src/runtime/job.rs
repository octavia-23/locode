//! Reusable Win32 Job Object (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`) helper.
//!
//! Matches the safety invariants in `desktop/src-tauri/src/bridge.rs` so child
//! inference processes (and any grandchildren they spawn) are guaranteed to
//! terminate when their owning handle drops. No-op stub on non-Windows targets.

use thiserror::Error;

/// Error returned when creating or configuring a kill-on-close Job Object.
#[derive(Debug, Error)]
pub enum JobError {
    #[error("CreateJobObjectW returned null")]
    CreateFailed,
    #[error("SetInformationJobObject failed: {0}")]
    SetInfoFailed(#[source] std::io::Error),
    #[error("AssignProcessToJobObject failed: {0}")]
    AssignFailed(#[source] std::io::Error),
    #[error("Child process has no OS handle (already exited or not spawned)")]
    MissingHandle,
}

#[cfg(windows)]
mod imp {
    use super::JobError;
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

    /// Owns a Win32 Job Object configured with `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`.
    ///
    /// Closing this handle via [`Drop`] terminates every process assigned to the job
    /// and any descendants they spawned.
    pub struct JobObject(NonZeroUsize);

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

    impl JobObject {
        /// Creates a new anonymous Job Object configured to kill assigned processes on close.
        pub fn new_kill_on_close() -> Result<Self, JobError> {
            let handle = unsafe { CreateJobObjectW(std::ptr::null(), std::ptr::null()) };
            let Some(nz) = NonZeroUsize::new(handle as usize) else {
                return Err(JobError::CreateFailed);
            };
            let job = Self(nz);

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
                return Err(JobError::SetInfoFailed(std::io::Error::last_os_error()));
            }
            Ok(job)
        }

        /// Assigns a raw Win32 process handle to this Job Object.
        ///
        /// # Safety
        /// `process_handle` must be a valid open Win32 process handle.
        pub unsafe fn assign_raw_handle(
            &self,
            process_handle: *mut c_void,
        ) -> Result<(), JobError> {
            if process_handle.is_null() {
                return Err(JobError::MissingHandle);
            }
            let assign_ok = AssignProcessToJobObject(self.0.get() as *mut c_void, process_handle);
            if assign_ok == 0 {
                return Err(JobError::AssignFailed(std::io::Error::last_os_error()));
            }
            Ok(())
        }
    }

    /// Creates a kill-on-close Job Object and assigns `child` to it.
    pub fn assign_kill_on_close(child: &Child) -> Result<JobObject, JobError> {
        let job = JobObject::new_kill_on_close()?;
        unsafe {
            job.assign_raw_handle(child.as_raw_handle().cast::<c_void>())?;
        }
        Ok(job)
    }

    /// Creates a kill-on-close Job Object and assigns a `tokio::process::Child` to it.
    pub fn assign_tokio_kill_on_close(
        child: &tokio::process::Child,
    ) -> Result<JobObject, JobError> {
        let raw = child.raw_handle().ok_or(JobError::MissingHandle)?;
        let job = JobObject::new_kill_on_close()?;
        unsafe {
            job.assign_raw_handle(raw.cast::<c_void>())?;
        }
        Ok(job)
    }
}

#[cfg(not(windows))]
mod imp {
    use super::JobError;
    use std::process::Child;

    /// No-op stub on non-Windows platforms.
    pub struct JobObject(());

    impl JobObject {
        pub fn new_kill_on_close() -> Result<Self, JobError> {
            Ok(Self(()))
        }
    }

    pub fn assign_kill_on_close(_child: &Child) -> Result<JobObject, JobError> {
        Ok(JobObject(()))
    }

    pub fn assign_tokio_kill_on_close(
        _child: &tokio::process::Child,
    ) -> Result<JobObject, JobError> {
        Ok(JobObject(()))
    }
}

pub use imp::{assign_kill_on_close, assign_tokio_kill_on_close, JobObject};

/// Terminates a spawned `tokio::process::Child` cleanly on Windows using `CREATE_NO_WINDOW`.
#[cfg(windows)]
pub const CREATE_NO_WINDOW: u32 = 0x0800_0000;

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(windows)]
    #[test]
    fn extended_limit_info_matches_win32_layout() {
        #[cfg(target_pointer_width = "64")]
        assert_eq!(
            std::mem::size_of::<imp::JobObjectExtendedLimitInformation>(),
            144
        );
        #[cfg(target_pointer_width = "32")]
        assert_eq!(
            std::mem::size_of::<imp::JobObjectExtendedLimitInformation>(),
            112
        );
    }

    #[cfg(windows)]
    #[test]
    fn kill_on_close_terminates_assigned_std_child() {
        use std::os::windows::process::CommandExt;
        use std::process::{Command, Stdio};
        use std::time::{Duration, Instant};

        let mut child = Command::new("cmd.exe")
            .args(["/c", "ping -n 30 127.0.0.1 >nul"])
            .creation_flags(CREATE_NO_WINDOW)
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
            child.try_wait().expect("try_wait").is_none(),
            "child should still be running"
        );
        drop(job);

        let deadline = Instant::now() + Duration::from_secs(3);
        let exited = loop {
            if let Some(status) = child.try_wait().expect("try_wait") {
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

    #[cfg(windows)]
    #[tokio::test]
    async fn kill_on_close_terminates_assigned_tokio_child() {
        use std::process::Stdio;
        use std::time::{Duration, Instant};
        use tokio::process::Command;

        let mut child = Command::new("cmd.exe")
            .args(["/c", "ping -n 30 127.0.0.1 >nul"])
            .creation_flags(CREATE_NO_WINDOW)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn dummy tokio child");

        let job = match assign_tokio_kill_on_close(&child) {
            Ok(job) => job,
            Err(err) => {
                let _ = child.kill().await;
                let _ = child.wait().await;
                panic!("assign_tokio_kill_on_close failed: {err}");
            }
        };

        assert!(
            child.try_wait().expect("try_wait").is_none(),
            "tokio child should still be running"
        );
        drop(job);

        let deadline = Instant::now() + Duration::from_secs(3);
        let exited = loop {
            if let Some(status) = child.try_wait().expect("try_wait") {
                break Some(status);
            }
            if Instant::now() >= deadline {
                break None;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        };
        if exited.is_none() {
            let _ = child.kill().await;
            let _ = child.wait().await;
            panic!("tokio child was not terminated when JobObject handle closed");
        }
    }

    #[cfg(not(windows))]
    #[test]
    fn non_windows_stub_succeeds() {
        assert!(JobObject::new_kill_on_close().is_ok());
    }
}
