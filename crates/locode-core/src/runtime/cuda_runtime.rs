//! Managed CUDA `llama.cpp` runtime discovery, resumable download, SHA-256 verification,
//! DLL preflight, atomic install/rollback, and guarded removal.
//!
//! Faithful port of `desktop/cuda-runtime.ts` (`FP-D06`).

use std::collections::BTreeSet;
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use thiserror::Error;
use tokio::io::AsyncWriteExt;
use tokio::process::Command;

use crate::runtime::catalog::{evaluate_disk_space, verify_file_sha256};
use crate::runtime::job::assign_tokio_kill_on_close;
use crate::runtime::manager::CancelSignal;

const DOWNLOAD_CONNECT_TIMEOUT: Duration = Duration::from_secs(30);
const DOWNLOAD_IDLE_TIMEOUT: Duration = Duration::from_secs(60);
const EXTRACT_TIMEOUT: Duration = Duration::from_secs(180);
const NVIDIA_SMI_TIMEOUT: Duration = Duration::from_secs(4);
const MAX_DOWNLOAD_RETRIES: u32 = 2;
const DEFAULT_RESERVE_BYTES: u64 = 512 * 1024 * 1024;

/// A single pinned archive inside a [`CudaRuntimeManifest`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CudaRuntimeArchive {
    pub name: String,
    pub url: String,
    pub size: u64,
    pub sha256: String,
}

/// Pinned manifest describing a managed CUDA `llama.cpp` runtime bundle.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CudaRuntimeManifest {
    pub version: String,
    pub cuda_version: String,
    pub platform: String,
    pub arch: String,
    pub required_files: Vec<String>,
    pub archives: Vec<CudaRuntimeArchive>,
}

/// Pinned `ggml-org/llama.cpp` `b13598` Windows x64 CUDA 12.4 runtime pair.
/// Hashes verified directly against GitHub Releases API for tag `b13598`.
pub fn cuda_runtime_manifest() -> CudaRuntimeManifest {
    CudaRuntimeManifest {
        version: "b13598".to_string(),
        cuda_version: "12.4".to_string(),
        platform: "win32".to_string(),
        arch: "x64".to_string(),
        required_files: vec![
            "llama-server.exe".to_string(),
            "ggml-cuda.dll".to_string(),
            "cudart64_12.dll".to_string(),
            "cublas64_12.dll".to_string(),
            "cublasLt64_12.dll".to_string(),
        ],
        archives: vec![
            CudaRuntimeArchive {
                name: "llama-b13598-bin-win-cuda-12.4-x64.zip".to_string(),
                url: "https://github.com/ggml-org/llama.cpp/releases/download/b13598/llama-b13598-bin-win-cuda-12.4-x64.zip".to_string(),
                size: 407_689_599,
                sha256: "f265868822d2ca3159245a1325a105f0eef4117c21f041e79ceb630c039df160".to_string(),
            },
            CudaRuntimeArchive {
                name: "cudart-llama-bin-win-cuda-12.4-x64.zip".to_string(),
                url: "https://github.com/ggml-org/llama.cpp/releases/download/b13598/cudart-llama-bin-win-cuda-12.4-x64.zip".to_string(),
                size: 391_443_627,
                sha256: "8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6".to_string(),
            },
        ],
    }
}

/// Phase emitted during CUDA runtime installation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CudaRuntimeProgressPhase {
    Checking,
    Downloading,
    Verifying,
    Extracting,
    Installing,
    Done,
}

/// Progress update emitted during CUDA runtime installation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CudaRuntimeProgress {
    pub phase: CudaRuntimeProgressPhase,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub archive_name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub archive_index: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub archive_count: Option<usize>,
    pub bytes: u64,
    pub total_bytes: u64,
    pub message: String,
}

/// Result of checking required CUDA runtime DLLs in a directory.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CudaPreflightResult {
    pub ok: bool,
    pub missing_files: Vec<String>,
}

/// Installed/supported status of the managed CUDA runtime.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CudaRuntimeStatus {
    pub supported: bool,
    pub installed: bool,
    pub version: String,
    pub cuda_version: String,
    pub install_dir: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub server_path: Option<String>,
    pub missing_files: Vec<String>,
    pub installed_bytes: u64,
    pub download_bytes: u64,
    pub nvidia_detected: bool,
}

/// Errors produced by CUDA runtime operations.
#[derive(Debug, Error)]
pub enum CudaRuntimeError {
    #[error("Operation aborted")]
    Aborted,
    #[error("Managed CUDA runtime downloads are currently available on Windows x64 only.")]
    UnsupportedPlatform,
    #[error("Free up disk space before installing CUDA runtime ({available_gb:.1} GB free, {needed_gb:.1} GB needed).")]
    InsufficientDiskSpace { available_gb: f64, needed_gb: f64 },
    #[error("Unsafe path rejected: {0}")]
    UnsafePath(String),
    #[error("Unexpected HTTP {status} while resuming {archive}.")]
    UnexpectedResumeStatus { status: u16, archive: String },
    #[error("Could not download {archive} (HTTP {status}).")]
    DownloadHttp { status: u16, archive: String },
    #[error("Empty response body for {0}.")]
    EmptyBody(String),
    #[error("Downloaded size mismatch for {archive} ({actual} vs {expected}).")]
    SizeMismatch {
        archive: String,
        actual: u64,
        expected: u64,
    },
    #[error("SHA-256 verification failed for {0}. Retry the download.")]
    ChecksumMismatch(String),
    #[error("Extracted CUDA runtime is missing required files: {0}.")]
    MissingRequiredFiles(String),
    #[error("Extraction failed: {0}")]
    ExtractionFailed(String),
    #[error("HTTP error: {0}")]
    Http(#[from] reqwest::Error),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("Catalog verification error: {0}")]
    Catalog(String),
}

/// Returns `<data_dir>/runtimes/cuda`.
pub fn get_cuda_runtime_dir(data_dir: &Path) -> PathBuf {
    data_dir.join("runtimes").join("cuda")
}

/// Returns `true` when `platform`/`arch` match the managed CUDA runtime bundle.
/// Accepts Node-style (`win32`/`x64`) or Rust-style (`windows`/`x86_64`).
pub fn is_cuda_runtime_platform_supported(platform: &str, arch: &str) -> bool {
    let plat_ok = matches!(platform, "win32" | "windows");
    let arch_ok = matches!(arch, "x64" | "x86_64");
    plat_ok && arch_ok
}

/// Validates that `name` is a single safe filename without path traversal.
pub fn is_safe_archive_or_file_name(name: &str) -> bool {
    if name.is_empty() || name.contains('\0') || name.contains('/') || name.contains('\\') {
        return false;
    }
    let mut comps = Path::new(name).components();
    matches!(
        (comps.next(), comps.next()),
        (Some(Component::Normal(_)), None)
    )
}

fn is_file(path: &Path) -> bool {
    fs::metadata(path).map(|m| m.is_file()).unwrap_or(false)
}

fn dir_size_bytes(dir: &Path) -> u64 {
    let Ok(entries) = fs::read_dir(dir) else {
        return 0;
    };
    let mut total = 0u64;
    for entry in entries.flatten() {
        if let Ok(meta) = entry.metadata() {
            if meta.is_file() {
                total = total.saturating_add(meta.len());
            }
        }
    }
    total
}

/// Verifies every required CUDA runtime file exists as a regular file inside `dir`.
pub fn preflight_cuda_dlls<S: AsRef<str>>(dir: &Path, required_files: &[S]) -> CudaPreflightResult {
    let mut missing_files = Vec::new();
    for file in required_files {
        let name = file.as_ref();
        if !is_safe_archive_or_file_name(name) || !is_file(&dir.join(name)) {
            missing_files.push(name.to_string());
        }
    }
    CudaPreflightResult {
        ok: missing_files.is_empty(),
        missing_files,
    }
}

/// Checks for an NVIDIA GPU via explicit-argv `nvidia-smi` (zero shell interpolation).
pub async fn detect_nvidia_gpu() -> bool {
    let mut cmd = Command::new("nvidia-smi");
    cmd.args(["--query-gpu=name", "--format=csv,noheader"])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .kill_on_drop(true);
    #[cfg(windows)]
    cmd.creation_flags(crate::runtime::job::CREATE_NO_WINDOW);

    let Ok(child) = cmd.spawn() else {
        return false;
    };
    let _job = assign_tokio_kill_on_close(&child).ok();
    match tokio::time::timeout(NVIDIA_SMI_TIMEOUT, child.wait_with_output()).await {
        Ok(Ok(out)) => {
            out.status.success() && !String::from_utf8_lossy(&out.stdout).trim().is_empty()
        }
        _ => false,
    }
}

/// Options for [`get_cuda_runtime_status`].
pub struct StatusOptions {
    pub manifest: Option<CudaRuntimeManifest>,
    pub nvidia_detected: Option<bool>,
    pub platform: Option<String>,
    pub arch: Option<String>,
}

/// Inspects the current CUDA runtime install status.
pub async fn get_cuda_runtime_status(
    data_dir: &Path,
    options: Option<StatusOptions>,
) -> CudaRuntimeStatus {
    let opts = options.unwrap_or(StatusOptions {
        manifest: None,
        nvidia_detected: None,
        platform: None,
        arch: None,
    });
    let manifest = opts.manifest.unwrap_or_else(cuda_runtime_manifest);
    let install_dir = get_cuda_runtime_dir(data_dir);
    let platform = opts.platform.as_deref().unwrap_or(std::env::consts::OS);
    let arch = opts.arch.as_deref().unwrap_or(std::env::consts::ARCH);
    let supported = is_cuda_runtime_platform_supported(platform, arch);
    let preflight = preflight_cuda_dlls(&install_dir, &manifest.required_files);
    let installed_bytes = dir_size_bytes(&install_dir);
    let nvidia_detected = match opts.nvidia_detected {
        Some(v) => v,
        None => detect_nvidia_gpu().await,
    };
    let server_path = install_dir.join("llama-server.exe");
    let installed = preflight.ok;
    let download_bytes = manifest
        .archives
        .iter()
        .fold(0u64, |acc, a| acc.saturating_add(a.size));

    CudaRuntimeStatus {
        supported,
        installed,
        version: manifest.version,
        cuda_version: manifest.cuda_version,
        install_dir: install_dir.to_string_lossy().into_owned(),
        server_path: installed.then(|| server_path.to_string_lossy().into_owned()),
        missing_files: preflight.missing_files,
        installed_bytes,
        download_bytes,
        nvidia_detected,
    }
}

/// Extractor callback signature used by [`install_cuda_runtime`].
pub type ZipExtractor = Arc<dyn Fn(&Path, &Path) -> Result<(), CudaRuntimeError> + Send + Sync>;

/// Options for [`install_cuda_runtime`].
pub struct InstallCudaOptions {
    pub cancel: Option<CancelSignal>,
    pub manifest: Option<CudaRuntimeManifest>,
    pub on_progress: Option<Arc<dyn Fn(CudaRuntimeProgress) + Send + Sync>>,
    pub extract_zip: Option<ZipExtractor>,
    pub reserve_bytes: Option<u64>,
    pub available_disk_bytes: Option<u64>,
}

/// Downloads a single archive with HTTP `Range` resumption and bounded retries.
pub async fn download_archive_with_resume<F>(
    client: &reqwest::Client,
    archive: &CudaRuntimeArchive,
    target_path: &Path,
    cancel: &CancelSignal,
    on_bytes: F,
) -> Result<(), CudaRuntimeError>
where
    F: Fn(u64),
{
    if !is_safe_archive_or_file_name(&archive.name) {
        return Err(CudaRuntimeError::UnsafePath(archive.name.clone()));
    }
    let partial_path = PathBuf::from(format!("{}.part", target_path.display()));
    if let Ok(meta) = fs::metadata(target_path) {
        if meta.is_file() && meta.len() == archive.size {
            on_bytes(archive.size);
            return Ok(());
        }
    }

    let mut start = fs::metadata(&partial_path)
        .ok()
        .filter(|m| m.is_file())
        .map(|m| m.len())
        .unwrap_or(0);
    if start > archive.size {
        let _ = fs::remove_file(&partial_path);
        start = 0;
    }

    if start < archive.size {
        for attempt in 0..=MAX_DOWNLOAD_RETRIES {
            if cancel.is_cancelled() {
                return Err(CudaRuntimeError::Aborted);
            }
            let result = async {
                let mut req = client.get(&archive.url);
                if start > 0 {
                    req = req.header(reqwest::header::RANGE, format!("bytes={start}-"));
                }
                let res = tokio::select! {
                    _ = cancel.cancelled() => return Err(CudaRuntimeError::Aborted),
                    r = tokio::time::timeout(DOWNLOAD_CONNECT_TIMEOUT, req.send()) => {
                        r.map_err(|_| CudaRuntimeError::Catalog(format!(
                            "Connection timed out downloading {}",
                            archive.name
                        )))??
                    }
                };
                let status = res.status().as_u16();
                let append = if status == 200 && start > 0 {
                    // Server ignored Range header; restart cleanly from 0.
                    start = 0;
                    false
                } else if start > 0 && status != 206 {
                    return Err(CudaRuntimeError::UnexpectedResumeStatus {
                        status,
                        archive: archive.name.clone(),
                    });
                } else if !(200..300).contains(&status) {
                    return Err(CudaRuntimeError::DownloadHttp {
                        status,
                        archive: archive.name.clone(),
                    });
                } else {
                    start > 0
                };

                let mut file = tokio::fs::OpenOptions::new()
                    .create(true)
                    .write(true)
                    .append(append)
                    .truncate(!append)
                    .open(&partial_path)
                    .await?;

                let mut downloaded = start;
                let mut stream = res.bytes_stream();
                while let Some(chunk_res) = tokio::select! {
                    _ = cancel.cancelled() => return Err(CudaRuntimeError::Aborted),
                    item = tokio::time::timeout(DOWNLOAD_IDLE_TIMEOUT, stream.next()) => {
                        item.map_err(|_| CudaRuntimeError::Catalog(format!(
                            "Download stalled while receiving {}",
                            archive.name
                        )))?
                    }
                } {
                    let chunk = chunk_res?;
                    if chunk.is_empty() {
                        continue;
                    }
                    file.write_all(&chunk).await?;
                    downloaded = downloaded.saturating_add(chunk.len() as u64);
                    on_bytes(downloaded);
                }
                file.flush().await?;
                file.sync_all().await?;
                Ok(())
            }
            .await;

            match result {
                Ok(()) => break,
                Err(CudaRuntimeError::Aborted) => return Err(CudaRuntimeError::Aborted),
                Err(err) => {
                    if attempt >= MAX_DOWNLOAD_RETRIES || cancel.is_cancelled() {
                        return Err(err);
                    }
                    start = fs::metadata(&partial_path)
                        .ok()
                        .filter(|m| m.is_file())
                        .map(|m| m.len())
                        .unwrap_or(0);
                    let backoff = Duration::from_secs(1u64 << attempt);
                    tokio::select! {
                        _ = cancel.cancelled() => return Err(CudaRuntimeError::Aborted),
                        _ = tokio::time::sleep(backoff) => {}
                    }
                }
            }
        }
    }

    let final_size = fs::metadata(&partial_path)
        .map_err(CudaRuntimeError::Io)?
        .len();
    if final_size != archive.size {
        let _ = fs::remove_file(&partial_path);
        return Err(CudaRuntimeError::SizeMismatch {
            archive: archive.name.clone(),
            actual: final_size,
            expected: archive.size,
        });
    }
    fs::rename(&partial_path, target_path)?;
    Ok(())
}

async fn default_extract_zip(zip_path: &Path, dest_dir: &Path) -> Result<(), CudaRuntimeError> {
    fs::create_dir_all(dest_dir)?;
    let mut cmd = Command::new(if cfg!(windows) { "tar.exe" } else { "tar" });
    cmd.arg("-xf")
        .arg(zip_path)
        .arg("-C")
        .arg(dest_dir)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    #[cfg(windows)]
    cmd.creation_flags(crate::runtime::job::CREATE_NO_WINDOW);

    let child = cmd
        .spawn()
        .map_err(|e| CudaRuntimeError::ExtractionFailed(e.to_string()))?;
    let _job = assign_tokio_kill_on_close(&child).ok();
    let out = tokio::time::timeout(EXTRACT_TIMEOUT, child.wait_with_output())
        .await
        .map_err(|_| CudaRuntimeError::ExtractionFailed("Extraction timed out".to_string()))?
        .map_err(|e| CudaRuntimeError::ExtractionFailed(e.to_string()))?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(CudaRuntimeError::ExtractionFailed(
            stderr.trim().to_string(),
        ));
    }
    Ok(())
}

fn copy_dir_recursive(src: &Path, dst: &Path) -> std::io::Result<()> {
    fs::create_dir_all(dst)?;
    for entry in fs::read_dir(src)? {
        let entry = entry?;
        let ty = entry.file_type()?;
        let dst_path = dst.join(entry.file_name());
        if ty.is_dir() {
            copy_dir_recursive(&entry.path(), &dst_path)?;
        } else if ty.is_file() {
            fs::copy(entry.path(), dst_path)?;
        }
    }
    Ok(())
}

/// Validates and installs the pinned CUDA runtime into `<data_dir>/runtimes/cuda` atomically.
pub async fn install_cuda_runtime(
    data_dir: &Path,
    options: Option<InstallCudaOptions>,
) -> Result<CudaRuntimeStatus, CudaRuntimeError> {
    let opts = options.unwrap_or(InstallCudaOptions {
        cancel: None,
        manifest: None,
        on_progress: None,
        extract_zip: None,
        reserve_bytes: None,
        available_disk_bytes: None,
    });
    let cancel = opts.cancel.unwrap_or_default();
    let custom_manifest = opts.manifest.is_some();
    let manifest = opts.manifest.unwrap_or_else(cuda_runtime_manifest);

    if !custom_manifest
        && !is_cuda_runtime_platform_supported(std::env::consts::OS, std::env::consts::ARCH)
    {
        return Err(CudaRuntimeError::UnsupportedPlatform);
    }

    // Validate all manifest entry names before touching disk.
    let mut seen_archives = BTreeSet::new();
    for a in &manifest.archives {
        if !is_safe_archive_or_file_name(&a.name) || !seen_archives.insert(a.name.clone()) {
            return Err(CudaRuntimeError::UnsafePath(a.name.clone()));
        }
    }
    for req in &manifest.required_files {
        if !is_safe_archive_or_file_name(req) {
            return Err(CudaRuntimeError::UnsafePath(req.clone()));
        }
    }

    let install_dir = get_cuda_runtime_dir(data_dir);
    let runtimes_dir = data_dir.join("runtimes");
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let pid = std::process::id();
    let cache_dir = runtimes_dir
        .join(".cache")
        .join(format!("cuda-{}", manifest.version));
    let staging_dir = runtimes_dir.join(format!(".staging-cuda-{pid}-{nonce}"));
    let backup_dir = runtimes_dir.join(format!(".backup-cuda-{pid}-{nonce}"));
    let total_bytes = manifest
        .archives
        .iter()
        .fold(0u64, |acc, a| acc.saturating_add(a.size));

    let report = |p: CudaRuntimeProgress| {
        if let Some(cb) = &opts.on_progress {
            cb(p);
        }
    };

    report(CudaRuntimeProgress {
        phase: CudaRuntimeProgressPhase::Checking,
        archive_name: None,
        archive_index: None,
        archive_count: None,
        bytes: 0,
        total_bytes,
        message: format!(
            "Checking disk space for llama.cpp CUDA {} ({})...",
            manifest.cuda_version, manifest.version
        ),
    });

    fs::create_dir_all(&cache_dir)?;
    let required_bytes = (total_bytes as f64 * 2.2).ceil() as u64;
    let reserve_bytes = opts.reserve_bytes.unwrap_or(DEFAULT_RESERVE_BYTES);
    if let Some(avail) = opts.available_disk_bytes {
        let check = evaluate_disk_space(avail, required_bytes, Some(reserve_bytes));
        if !check.ok {
            return Err(CudaRuntimeError::InsufficientDiskSpace {
                available_gb: check.available_bytes as f64 / 1_073_741_824.0,
                needed_gb: (check.required_bytes + check.reserve_bytes) as f64 / 1_073_741_824.0,
            });
        }
    }

    let client = reqwest::Client::builder().build()?;
    let mut archive_paths = Vec::with_capacity(manifest.archives.len());
    let mut completed_before = 0u64;

    let mut moved_to_backup = false;
    let result: Result<CudaRuntimeStatus, CudaRuntimeError> = async {
        for (i, archive) in manifest.archives.iter().enumerate() {
            if cancel.is_cancelled() {
                return Err(CudaRuntimeError::Aborted);
            }
            let target_path = cache_dir.join(&archive.name);
            report(CudaRuntimeProgress {
                phase: CudaRuntimeProgressPhase::Downloading,
                archive_name: Some(archive.name.clone()),
                archive_index: Some(i),
                archive_count: Some(manifest.archives.len()),
                bytes: completed_before,
                total_bytes,
                message: format!(
                    "Downloading {} ({}/{})...",
                    archive.name,
                    i + 1,
                    manifest.archives.len()
                ),
            });

            download_archive_with_resume(&client, archive, &target_path, &cancel, |bytes| {
                report(CudaRuntimeProgress {
                    phase: CudaRuntimeProgressPhase::Downloading,
                    archive_name: Some(archive.name.clone()),
                    archive_index: Some(i),
                    archive_count: Some(manifest.archives.len()),
                    bytes: total_bytes.min(completed_before.saturating_add(bytes)),
                    total_bytes,
                    message: format!(
                        "Downloading {} ({}/{})...",
                        archive.name,
                        i + 1,
                        manifest.archives.len()
                    ),
                });
            })
            .await?;

            report(CudaRuntimeProgress {
                phase: CudaRuntimeProgressPhase::Verifying,
                archive_name: Some(archive.name.clone()),
                archive_index: Some(i),
                archive_count: Some(manifest.archives.len()),
                bytes: completed_before.saturating_add(archive.size),
                total_bytes,
                message: format!("Verifying SHA-256 for {}...", archive.name),
            });

            let verify_path = target_path.clone();
            let expected_sha = archive.sha256.clone();
            let check = tokio::task::spawn_blocking(move || {
                verify_file_sha256(&verify_path, &expected_sha)
            })
            .await
            .map_err(|e| CudaRuntimeError::Catalog(e.to_string()))?
            .map_err(|e| CudaRuntimeError::Catalog(e.to_string()))?;

            if !check.ok {
                let _ = fs::remove_file(&target_path);
                return Err(CudaRuntimeError::ChecksumMismatch(archive.name.clone()));
            }
            archive_paths.push(target_path);
            completed_before = completed_before.saturating_add(archive.size);
        }

        if cancel.is_cancelled() {
            return Err(CudaRuntimeError::Aborted);
        }

        fs::create_dir_all(&staging_dir)?;
        for (i, archive_path) in archive_paths.iter().enumerate() {
            let name = manifest.archives[i].name.clone();
            report(CudaRuntimeProgress {
                phase: CudaRuntimeProgressPhase::Extracting,
                archive_name: Some(name.clone()),
                archive_index: Some(i),
                archive_count: Some(manifest.archives.len()),
                bytes: total_bytes,
                total_bytes,
                message: format!("Extracting {name}..."),
            });
            if let Some(extractor) = &opts.extract_zip {
                extractor(archive_path, &staging_dir)?;
            } else {
                default_extract_zip(archive_path, &staging_dir).await?;
            }
        }

        let preflight = preflight_cuda_dlls(&staging_dir, &manifest.required_files);
        if !preflight.ok {
            return Err(CudaRuntimeError::MissingRequiredFiles(
                preflight.missing_files.join(", "),
            ));
        }

        report(CudaRuntimeProgress {
            phase: CudaRuntimeProgressPhase::Installing,
            archive_name: None,
            archive_index: None,
            archive_count: None,
            bytes: total_bytes,
            total_bytes,
            message: "Activating CUDA runtime...".to_string(),
        });

        fs::create_dir_all(&runtimes_dir)?;
        let had_previous = install_dir.exists();
        if had_previous {
            if backup_dir.exists() {
                fs::remove_dir_all(&backup_dir)?;
            }
            fs::rename(&install_dir, &backup_dir)?;
            moved_to_backup = true;
        }
        if fs::rename(&staging_dir, &install_dir).is_err() {
            copy_dir_recursive(&staging_dir, &install_dir)?;
            let _ = fs::remove_dir_all(&staging_dir);
        }
        if had_previous {
            let _ = fs::remove_dir_all(&backup_dir);
            moved_to_backup = false;
        }
        let _ = fs::remove_dir_all(&cache_dir);

        report(CudaRuntimeProgress {
            phase: CudaRuntimeProgressPhase::Done,
            archive_name: None,
            archive_index: None,
            archive_count: None,
            bytes: total_bytes,
            total_bytes,
            message: format!(
                "Installed llama.cpp CUDA {} ({}).",
                manifest.cuda_version, manifest.version
            ),
        });

        Ok(get_cuda_runtime_status(
            data_dir,
            Some(StatusOptions {
                manifest: Some(manifest.clone()),
                nvidia_detected: None,
                platform: None,
                arch: None,
            }),
        )
        .await)
    }
    .await;

    if result.is_err() {
        let _ = fs::remove_dir_all(&staging_dir);
        if moved_to_backup && backup_dir.exists() {
            if install_dir.exists() {
                let _ = fs::remove_dir_all(&install_dir);
            }
            let _ = fs::rename(&backup_dir, &install_dir);
        }
    }

    result
}

/// Removes `<data_dir>/runtimes/cuda` safely after verifying it does not escape `data_dir`.
pub fn remove_cuda_runtime(data_dir: &Path) -> Result<(), CudaRuntimeError> {
    let target = get_cuda_runtime_dir(data_dir);
    if !target.exists() {
        return Ok(());
    }
    let meta = fs::symlink_metadata(&target)?;
    if meta.file_type().is_symlink() {
        return Err(CudaRuntimeError::UnsafePath(
            target.to_string_lossy().into_owned(),
        ));
    }
    let canon_data = fs::canonicalize(data_dir)?;
    let canon_target = fs::canonicalize(&target)?;
    if !canon_target.starts_with(&canon_data) || canon_target == canon_data {
        return Err(CudaRuntimeError::UnsafePath(
            target.to_string_lossy().into_owned(),
        ));
    }
    fs::remove_dir_all(&canon_target)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::util::sha256_hex;
    use std::sync::Mutex;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(label: &str) -> Self {
            let nonce = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .expect("clock")
                .as_nanos();
            let dir = std::env::temp_dir().join(format!(
                "locode-cuda-test-{label}-{}-{nonce}",
                std::process::id()
            ));
            fs::create_dir_all(&dir).expect("create temp dir");
            Self(dir)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    async fn spawn_payload_server(payload: Vec<u8>) -> (u16, tokio::task::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let port = listener.local_addr().expect("local_addr").port();
        let handle = tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                let data = payload.clone();
                tokio::spawn(async move {
                    let mut buf = [0u8; 2048];
                    let n = match sock.read(&mut buf).await {
                        Ok(n) if n > 0 => n,
                        _ => return,
                    };
                    let req = String::from_utf8_lossy(&buf[..n]);
                    let range_start = req.lines().find_map(|line| {
                        let lower = line.to_ascii_lowercase();
                        let rest = lower.strip_prefix("range: bytes=")?;
                        let start_str = rest.split('-').next()?.trim();
                        start_str.parse::<usize>().ok()
                    });
                    if let Some(start) = range_start.filter(|&s| s < data.len()) {
                        let slice = &data[start..];
                        let header = format!(
                            "HTTP/1.1 206 Partial Content\r\nContent-Length: {}\r\nContent-Range: bytes {}-{}/{}\r\nConnection: close\r\n\r\n",
                            slice.len(),
                            start,
                            data.len() - 1,
                            data.len()
                        );
                        let _ = sock.write_all(header.as_bytes()).await;
                        let _ = sock.write_all(slice).await;
                    } else {
                        let header = format!(
                            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            data.len()
                        );
                        let _ = sock.write_all(header.as_bytes()).await;
                        let _ = sock.write_all(&data).await;
                    }
                    let _ = sock.shutdown().await;
                });
            }
        });
        (port, handle)
    }

    #[test]
    fn manifest_pins_real_b13598_sha256_and_required_dlls() {
        let m = cuda_runtime_manifest();
        assert_eq!(m.version, "b13598");
        assert_eq!(m.cuda_version, "12.4");
        assert_eq!(m.archives.len(), 2);
        for a in &m.archives {
            assert_eq!(a.sha256.len(), 64);
            assert!(a
                .sha256
                .chars()
                .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()));
            assert!(a.size > 100_000_000);
            assert!(a
                .url
                .starts_with("https://github.com/ggml-org/llama.cpp/releases/download/b13598/"));
        }
        assert!(m.required_files.iter().any(|f| f == "llama-server.exe"));
        assert!(m.required_files.iter().any(|f| f == "ggml-cuda.dll"));
        assert!(m.required_files.iter().any(|f| f == "cudart64_12.dll"));
        assert!(is_cuda_runtime_platform_supported("win32", "x64"));
        assert!(is_cuda_runtime_platform_supported("windows", "x86_64"));
        assert!(!is_cuda_runtime_platform_supported("darwin", "arm64"));
        assert!(!is_safe_archive_or_file_name("../evil.dll"));
        assert!(!is_safe_archive_or_file_name("sub/file.zip"));
    }

    #[tokio::test]
    async fn install_verifies_sha256_preflights_dlls_resumes_and_removes_cleanly() {
        let dir = TempDir::new("install");
        let payload = b"synthetic-cuda-archive-payload-for-resume-and-sha256".to_vec();
        let sha = sha256_hex(&payload);
        let (port, srv) = spawn_payload_server(payload.clone()).await;

        let manifest = CudaRuntimeManifest {
            version: "test-b1".to_string(),
            cuda_version: "12.4".to_string(),
            platform: "win32".to_string(),
            arch: "x64".to_string(),
            required_files: vec!["llama-server.exe".to_string(), "ggml-cuda.dll".to_string()],
            archives: vec![CudaRuntimeArchive {
                name: "test-cuda.zip".to_string(),
                url: format!("http://127.0.0.1:{port}/test-cuda.zip"),
                size: payload.len() as u64,
                sha256: sha,
            }],
        };

        // 1. Bad checksum must reject and leave runtime uninstalled.
        let mut bad_manifest = manifest.clone();
        bad_manifest.archives[0].sha256 = "0".repeat(64);
        let err = install_cuda_runtime(
            &dir.0,
            Some(InstallCudaOptions {
                cancel: None,
                manifest: Some(bad_manifest),
                on_progress: None,
                extract_zip: Some(Arc::new(|_zip, dest| {
                    fs::write(dest.join("llama-server.exe"), b"exe")?;
                    fs::write(dest.join("ggml-cuda.dll"), b"dll")?;
                    Ok(())
                })),
                reserve_bytes: Some(0),
                available_disk_bytes: Some(1024 * 1024),
            }),
        )
        .await
        .expect_err("bad sha256 should fail");
        assert!(matches!(err, CudaRuntimeError::ChecksumMismatch(_)));

        let after_fail = get_cuda_runtime_status(
            &dir.0,
            Some(StatusOptions {
                manifest: Some(manifest.clone()),
                nvidia_detected: Some(true),
                platform: None,
                arch: None,
            }),
        )
        .await;
        assert!(!after_fail.installed);

        // 2. Missing required DLL must reject cleanly.
        let err_dll = install_cuda_runtime(
            &dir.0,
            Some(InstallCudaOptions {
                cancel: None,
                manifest: Some(manifest.clone()),
                on_progress: None,
                extract_zip: Some(Arc::new(|_zip, dest| {
                    fs::write(dest.join("llama-server.exe"), b"exe")?;
                    Ok(())
                })),
                reserve_bytes: Some(0),
                available_disk_bytes: Some(1024 * 1024),
            }),
        )
        .await
        .expect_err("missing dll should fail");
        assert!(err_dll.to_string().contains("ggml-cuda.dll"));

        // 3. Seed partial file to test HTTP 206 resume, then install cleanly.
        let cache_dir = dir.0.join("runtimes").join(".cache").join("cuda-test-b1");
        fs::create_dir_all(&cache_dir).expect("mkdir cache");
        fs::write(cache_dir.join("test-cuda.zip.part"), &payload[..12]).expect("seed part");

        let phases = Arc::new(Mutex::new(Vec::new()));
        let phases_cb = Arc::clone(&phases);
        let status = install_cuda_runtime(
            &dir.0,
            Some(InstallCudaOptions {
                cancel: None,
                manifest: Some(manifest.clone()),
                on_progress: Some(Arc::new(move |p| {
                    phases_cb.lock().expect("lock").push(p.phase);
                })),
                extract_zip: Some(Arc::new(|_zip, dest| {
                    fs::write(dest.join("llama-server.exe"), b"exe-bytes")?;
                    fs::write(dest.join("ggml-cuda.dll"), b"dll-bytes")?;
                    Ok(())
                })),
                reserve_bytes: Some(0),
                available_disk_bytes: Some(1024 * 1024),
            }),
        )
        .await
        .expect("valid install");

        assert!(status.installed);
        assert!(status.missing_files.is_empty());
        let recorded = phases.lock().expect("lock").clone();
        assert!(recorded.contains(&CudaRuntimeProgressPhase::Verifying));
        assert!(recorded.contains(&CudaRuntimeProgressPhase::Extracting));
        assert!(recorded.contains(&CudaRuntimeProgressPhase::Done));

        let preflight =
            preflight_cuda_dlls(&get_cuda_runtime_dir(&dir.0), &manifest.required_files);
        assert!(preflight.ok);

        // 4. Remove cleanly.
        remove_cuda_runtime(&dir.0).expect("remove");
        let after_remove = get_cuda_runtime_status(
            &dir.0,
            Some(StatusOptions {
                manifest: Some(manifest),
                nvidia_detected: Some(false),
                platform: None,
                arch: None,
            }),
        )
        .await;
        assert!(!after_remove.installed);

        // 5. Insufficient disk space guard.
        let disk_err = install_cuda_runtime(
            &dir.0,
            Some(InstallCudaOptions {
                cancel: None,
                manifest: Some(CudaRuntimeManifest {
                    version: "test-b2".to_string(),
                    cuda_version: "12.4".to_string(),
                    platform: "win32".to_string(),
                    arch: "x64".to_string(),
                    required_files: vec!["llama-server.exe".to_string()],
                    archives: vec![CudaRuntimeArchive {
                        name: "big.zip".to_string(),
                        url: format!("http://127.0.0.1:{port}/big.zip"),
                        size: 1000,
                        sha256: "0".repeat(64),
                    }],
                }),
                on_progress: None,
                extract_zip: None,
                reserve_bytes: Some(1000),
                available_disk_bytes: Some(500),
            }),
        )
        .await
        .expect_err("insufficient disk");
        assert!(matches!(
            disk_err,
            CudaRuntimeError::InsufficientDiskSpace { .. }
        ));

        srv.abort();
    }

    #[tokio::test]
    async fn upgrade_preserves_healthy_install_on_pre_swap_failure_and_cleans_backup_on_success() {
        let dir = TempDir::new("locode-cuda-stale-backup");
        let install_dir = get_cuda_runtime_dir(&dir.0);
        let runtimes_dir = dir.0.join("runtimes");
        fs::create_dir_all(&install_dir).expect("mkdir install");
        fs::write(install_dir.join("llama-server.exe"), b"healthy-v1").expect("write healthy");

        let payload = b"zip-v2".to_vec();
        let good_sha = sha256_hex(&payload);
        let payload_srv = payload.clone();
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let port = listener.local_addr().expect("addr").port();
        let srv = tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                let mut buf = [0u8; 1024];
                let _ = sock.read(&mut buf).await;
                let hdr = format!(
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    payload_srv.len()
                );
                let _ = sock.write_all(hdr.as_bytes()).await;
                let _ = sock.write_all(&payload_srv).await;
            }
        });

        // Pre-swap failure (bad sha256) MUST keep healthy install intact.
        let bad_manifest = CudaRuntimeManifest {
            version: "test-v2".to_string(),
            cuda_version: "12.4".to_string(),
            platform: "win32".to_string(),
            arch: "x64".to_string(),
            required_files: vec!["llama-server.exe".to_string()],
            archives: vec![CudaRuntimeArchive {
                name: "v2.zip".to_string(),
                url: format!("http://127.0.0.1:{port}/v2.zip"),
                size: payload.len() as u64,
                sha256: "f".repeat(64),
            }],
        };
        assert!(install_cuda_runtime(
            &dir.0,
            Some(InstallCudaOptions {
                cancel: None,
                manifest: Some(bad_manifest),
                on_progress: None,
                extract_zip: None,
                reserve_bytes: Some(0),
                available_disk_bytes: Some(100_000),
            }),
        )
        .await
        .is_err());
        assert_eq!(
            fs::read(install_dir.join("llama-server.exe")).expect("healthy still intact"),
            b"healthy-v1"
        );

        // Successful upgrade replaces install_dir and leaves no .backup-cuda-* directory behind.
        let good_manifest = CudaRuntimeManifest {
            version: "test-v2".to_string(),
            cuda_version: "12.4".to_string(),
            platform: "win32".to_string(),
            arch: "x64".to_string(),
            required_files: vec!["llama-server.exe".to_string()],
            archives: vec![CudaRuntimeArchive {
                name: "v2.zip".to_string(),
                url: format!("http://127.0.0.1:{port}/v2.zip"),
                size: payload.len() as u64,
                sha256: good_sha,
            }],
        };
        let extractor: ZipExtractor = Arc::new(|_zip, dest| {
            fs::create_dir_all(dest)?;
            fs::write(dest.join("llama-server.exe"), b"healthy-v2")?;
            Ok(())
        });
        let status = install_cuda_runtime(
            &dir.0,
            Some(InstallCudaOptions {
                cancel: None,
                manifest: Some(good_manifest),
                on_progress: None,
                extract_zip: Some(extractor),
                reserve_bytes: Some(0),
                available_disk_bytes: Some(100_000),
            }),
        )
        .await
        .expect("upgrade ok");
        assert!(status.installed);
        assert_eq!(
            fs::read(install_dir.join("llama-server.exe")).expect("v2 installed"),
            b"healthy-v2"
        );
        let leftover_backups: Vec<_> = fs::read_dir(&runtimes_dir)
            .expect("read runtimes")
            .filter_map(Result::ok)
            .filter(|e| e.file_name().to_string_lossy().starts_with(".backup-cuda-"))
            .collect();
        assert!(
            leftover_backups.is_empty(),
            "leftover backups: {leftover_backups:?}"
        );

        srv.abort();
    }
}
