use serde::Serialize;
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};
use sysinfo::{
    CpuRefreshKind, MemoryRefreshKind, Pid, ProcessRefreshKind, ProcessesToUpdate, RefreshKind,
    System,
};

#[derive(Serialize)]
pub struct GpuInfo {
    pub name: String,
    pub used_bytes: u64,
    pub budget_bytes: u64,
    pub dedicated_bytes: u64,
    pub shared: bool,
}

#[derive(Serialize)]
pub struct ProcInfo {
    pub pid: u32,
    pub name: String,
    pub memory_bytes: u64,
    pub vram_bytes: u64,
    pub cpu_percent: f32,
}

#[derive(Serialize)]
pub struct SystemSnapshot {
    pub cpu_percent: f32,
    pub cpu_cores: usize,
    pub ram_used_bytes: u64,
    pub ram_total_bytes: u64,
    pub gpus: Vec<GpuInfo>,
    pub processes: Vec<ProcInfo>,
    pub locode_memory_bytes: u64,
    pub locode_vram_bytes: u64,
}

pub struct Monitor(Arc<Mutex<Inner>>);

struct Inner {
    system: System,
    initialized: bool,
}

impl Default for Monitor {
    fn default() -> Self {
        let system = System::new_with_specifics(
            RefreshKind::nothing()
                .with_cpu(CpuRefreshKind::nothing().with_cpu_usage())
                .with_memory(MemoryRefreshKind::everything()),
        );
        Self(Arc::new(Mutex::new(Inner {
            system,
            initialized: false,
        })))
    }
}

#[cfg(any(windows, test))]
const MAX_PDH_BUFFER_BYTES: usize = 16 * 1024 * 1024;

#[cfg(any(windows, test))]
fn pdh_buffer_len(buf_size: u32, elem_size: usize) -> Option<usize> {
    let bytes = buf_size as usize;
    if bytes == 0 || bytes > MAX_PDH_BUFFER_BYTES || elem_size == 0 {
        return None;
    }
    Some(bytes.div_ceil(elem_size))
}

#[cfg(windows)]
fn read_pdh_gpu_dedicated() -> (HashMap<String, u64>, HashMap<u32, u64>) {
    use windows::core::{w, PCWSTR};
    use windows::Win32::System::Performance::{
        PdhAddEnglishCounterW, PdhCloseQuery, PdhCollectQueryData, PdhGetFormattedCounterArrayW,
        PdhOpenQueryW, PDH_FMT_COUNTERVALUE_ITEM_W, PDH_FMT_LARGE, PDH_HCOUNTER, PDH_HQUERY,
    };

    let mut by_luid: HashMap<String, u64> = HashMap::new();
    let mut by_pid: HashMap<u32, u64> = HashMap::new();

    fn parse_luid_key(instance: &str) -> Option<String> {
        let lower = instance.to_ascii_lowercase();
        let idx = lower.find("luid_")?;
        let rest = &lower[idx..];
        let end = rest.find("_phys").unwrap_or(rest.len());
        Some(rest[..end].to_string())
    }

    fn parse_pid(instance: &str) -> Option<u32> {
        let lower = instance.to_ascii_lowercase();
        let rest = lower.strip_prefix("pid_")?;
        let end = rest.find('_')?;
        rest[..end].parse::<u32>().ok()
    }

    fn read_counter_array(counter: PDH_HCOUNTER) -> Vec<(String, u64)> {
        let mut out = Vec::new();
        let mut buf_size = 0u32;
        let mut item_count = 0u32;
        unsafe {
            // First call gets required buffer size (returns PDH_MORE_DATA).
            let _ = PdhGetFormattedCounterArrayW(
                counter,
                PDH_FMT_LARGE,
                &mut buf_size,
                &mut item_count,
                None,
            );
            if buf_size == 0 {
                return out;
            }
            let elem_size = std::mem::size_of::<PDH_FMT_COUNTERVALUE_ITEM_W>();
            let Some(vec_len) = pdh_buffer_len(buf_size, elem_size) else {
                return out;
            };
            let mut buffer: Vec<PDH_FMT_COUNTERVALUE_ITEM_W> = vec![std::mem::zeroed(); vec_len];
            let status = PdhGetFormattedCounterArrayW(
                counter,
                PDH_FMT_LARGE,
                &mut buf_size,
                &mut item_count,
                Some(buffer.as_mut_ptr()),
            );
            if status != 0 {
                return out;
            }
            for item in buffer.iter().take((item_count as usize).min(vec_len)) {
                if item.szName.is_null() {
                    continue;
                }
                // PDH_CSTATUS_VALID_DATA (0) or PDH_CSTATUS_NEW_DATA (1)
                if item.FmtValue.CStatus > 1 {
                    continue;
                }
                let name = PCWSTR(item.szName.0).to_string().unwrap_or_default();
                let val = item.FmtValue.Anonymous.largeValue;
                if val > 0 {
                    out.push((name, val as u64));
                }
            }
        }
        out
    }

    let mut query = PDH_HQUERY::default();
    unsafe {
        if PdhOpenQueryW(PCWSTR::null(), 0, &mut query) != 0 {
            return (by_luid, by_pid);
        }
        let mut adapter_counter = PDH_HCOUNTER::default();
        let mut proc_counter = PDH_HCOUNTER::default();
        let ok_adapter = PdhAddEnglishCounterW(
            query,
            w!("\\GPU Adapter Memory(*)\\Dedicated Usage"),
            0,
            &mut adapter_counter,
        ) == 0;
        let ok_proc = PdhAddEnglishCounterW(
            query,
            w!("\\GPU Process Memory(*)\\Dedicated Usage"),
            0,
            &mut proc_counter,
        ) == 0;

        if (ok_adapter || ok_proc) && PdhCollectQueryData(query) == 0 {
            if ok_adapter {
                for (inst, bytes) in read_counter_array(adapter_counter) {
                    if let Some(luid) = parse_luid_key(&inst) {
                        let entry = by_luid.entry(luid).or_insert(0);
                        *entry = (*entry).saturating_add(bytes);
                    }
                }
            }
            if ok_proc {
                for (inst, bytes) in read_counter_array(proc_counter) {
                    if let Some(pid) = parse_pid(&inst) {
                        let entry = by_pid.entry(pid).or_insert(0);
                        *entry = (*entry).saturating_add(bytes);
                    }
                }
            }
        }
        let _ = PdhCloseQuery(query);
    }
    (by_luid, by_pid)
}

#[cfg(windows)]
fn query_gpus(adapter_usage: &HashMap<String, u64>) -> Vec<GpuInfo> {
    use windows::core::Interface;
    use windows::Win32::Graphics::Dxgi::{
        CreateDXGIFactory1, IDXGIAdapter3, IDXGIFactory1, DXGI_ADAPTER_FLAG_SOFTWARE,
        DXGI_MEMORY_SEGMENT_GROUP_LOCAL, DXGI_QUERY_VIDEO_MEMORY_INFO,
    };

    let mut gpus = Vec::new();
    let factory: IDXGIFactory1 = match unsafe { CreateDXGIFactory1() } {
        Ok(f) => f,
        Err(_) => return gpus,
    };

    let mut index = 0u32;
    while let Ok(adapter1) = unsafe { factory.EnumAdapters1(index) } {
        index += 1;
        let desc = match unsafe { adapter1.GetDesc1() } {
            Ok(d) => d,
            Err(_) => continue,
        };
        if (desc.Flags & (DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32)) != 0 {
            continue;
        }
        let end = desc
            .Description
            .iter()
            .position(|&c| c == 0)
            .unwrap_or(desc.Description.len());
        let name = String::from_utf16_lossy(&desc.Description[..end])
            .trim()
            .to_string();
        if name.is_empty() {
            continue;
        }

        let dedicated_bytes = desc.DedicatedVideoMemory as u64;
        let luid_key = format!(
            "luid_0x{:08x}_0x{:08x}",
            desc.AdapterLuid.HighPart as u32, desc.AdapterLuid.LowPart
        );
        // Prefer system-wide PDH dedicated usage (captures llama-server.exe and other apps).
        // Fall back to DXGI process-local usage only if PDH had no entry for this adapter.
        let mut used_bytes = adapter_usage.get(&luid_key).copied().unwrap_or(0);
        let mut budget_bytes = dedicated_bytes;

        if let Ok(adapter3) = adapter1.cast::<IDXGIAdapter3>() {
            let mut info = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
            if unsafe {
                adapter3.QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut info)
            }
            .is_ok()
            {
                if used_bytes == 0 {
                    used_bytes = info.CurrentUsage;
                }
                if info.Budget > 0 && dedicated_bytes == 0 {
                    budget_bytes = info.Budget;
                }
            }
        }

        gpus.push(GpuInfo {
            name,
            used_bytes,
            budget_bytes,
            dedicated_bytes,
            shared: dedicated_bytes == 0,
        });
    }

    gpus.sort_by(|a, b| {
        a.shared
            .cmp(&b.shared)
            .then_with(|| b.dedicated_bytes.cmp(&a.dedicated_bytes))
    });
    gpus
}

#[cfg(not(windows))]
fn read_pdh_gpu_dedicated() -> (HashMap<String, u64>, HashMap<u32, u64>) {
    (HashMap::new(), HashMap::new())
}

#[cfg(not(windows))]
fn query_gpus(_adapter_usage: &HashMap<String, u64>) -> Vec<GpuInfo> {
    Vec::new()
}

fn friendly_name(raw: &str, pid: u32, root_pid: u32) -> String {
    if pid == root_pid {
        return "Locode".to_string();
    }
    raw.strip_suffix(".exe").unwrap_or(raw).to_string()
}

fn collect_snapshot(inner_mutex: &Mutex<Inner>) -> Result<SystemSnapshot, String> {
    let mut inner = inner_mutex.lock().map_err(|_| "Monitor unavailable")?;
    let proc_refresh = ProcessRefreshKind::nothing()
        .with_cpu()
        .with_memory()
        .with_cmd(sysinfo::UpdateKind::Never)
        .with_exe(sysinfo::UpdateKind::Never);

    if !inner.initialized {
        inner.system.refresh_cpu_usage();
        inner.system.refresh_memory();
        inner
            .system
            .refresh_processes_specifics(ProcessesToUpdate::All, true, proc_refresh);
        std::thread::sleep(std::time::Duration::from_millis(120));
        inner.initialized = true;
    }

    inner.system.refresh_cpu_usage();
    inner.system.refresh_memory();
    inner
        .system
        .refresh_processes_specifics(ProcessesToUpdate::All, true, proc_refresh);

    let (adapter_vram, proc_vram) = read_pdh_gpu_dedicated();

    let root_pid = std::process::id();
    let mut children_map: HashMap<u32, Vec<u32>> = HashMap::new();
    for (pid, proc_) in inner.system.processes() {
        if let Some(parent) = proc_.parent() {
            children_map
                .entry(parent.as_u32())
                .or_default()
                .push(pid.as_u32());
        }
    }

    let mut tree = HashSet::new();
    let mut stack = vec![root_pid];
    while let Some(pid) = stack.pop() {
        if tree.insert(pid) {
            if let Some(kids) = children_map.get(&pid) {
                stack.extend(kids.iter().copied());
            }
        }
    }

    let cpu_cores = inner.system.cpus().len().max(1);
    let mut processes: Vec<ProcInfo> = Vec::new();
    let mut locode_memory_bytes = 0u64;
    let mut locode_vram_bytes = 0u64;

    for pid_u32 in tree {
        if let Some(proc_) = inner.system.process(Pid::from_u32(pid_u32)) {
            let mem = proc_.memory();
            let vram = proc_vram.get(&pid_u32).copied().unwrap_or(0);
            locode_memory_bytes = locode_memory_bytes.saturating_add(mem);
            locode_vram_bytes = locode_vram_bytes.saturating_add(vram);
            let raw_name = proc_.name().to_string_lossy();
            processes.push(ProcInfo {
                pid: pid_u32,
                name: friendly_name(&raw_name, pid_u32, root_pid),
                memory_bytes: mem,
                vram_bytes: vram,
                cpu_percent: (proc_.cpu_usage() / cpu_cores as f32).clamp(0.0, 100.0),
            });
        }
    }

    processes.sort_by(|a, b| {
        (a.pid != root_pid)
            .cmp(&(b.pid != root_pid))
            .then_with(|| b.vram_bytes.cmp(&a.vram_bytes))
            .then_with(|| b.memory_bytes.cmp(&a.memory_bytes))
    });

    Ok(SystemSnapshot {
        cpu_percent: inner.system.global_cpu_usage().clamp(0.0, 100.0),
        cpu_cores,
        ram_used_bytes: inner.system.used_memory(),
        ram_total_bytes: inner.system.total_memory(),
        gpus: query_gpus(&adapter_vram),
        processes,
        locode_memory_bytes,
        locode_vram_bytes,
    })
}

#[tauri::command]
pub async fn hardware_stats(monitor: tauri::State<'_, Monitor>) -> Result<SystemSnapshot, String> {
    let inner = Arc::clone(&monitor.0);
    tauri::async_runtime::spawn_blocking(move || collect_snapshot(&inner))
        .await
        .map_err(|e| format!("Monitor task failed: {e}"))?
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pdh_buffer_len_enforces_bounds() {
        assert_eq!(pdh_buffer_len(0, 24), None);
        assert_eq!(pdh_buffer_len(24, 0), None);
        assert_eq!(pdh_buffer_len((MAX_PDH_BUFFER_BYTES + 1) as u32, 24), None);
        assert_eq!(pdh_buffer_len(u32::MAX, 24), None);
        assert_eq!(pdh_buffer_len(25, 24), Some(2));
        assert_eq!(
            pdh_buffer_len(MAX_PDH_BUFFER_BYTES as u32, 24),
            Some(MAX_PDH_BUFFER_BYTES.div_ceil(24))
        );
    }
}
