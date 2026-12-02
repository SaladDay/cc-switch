use crate::config::get_app_config_dir;
use crate::error::AppError;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::path::PathBuf;
use std::process::Command;

use super::discovery::atomic_write_json;
use super::domain::{calc_vram_budget_from_gpus, GpuSlot};
use super::engine_installer::managed_llama_server_path;
#[cfg(target_os = "macos")]
use super::engine_installer::managed_mlx_python_path;
use super::types::{
    DeviceKind, DeviceNodeDto, EngineAvailabilityDto, GpuDescriptorDto, HardwareVendor,
    LocalEngine, OsFamily,
};

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct PersistedNodesState {
    #[serde(default = "default_local_device_id")]
    pub active_device_id: String,
    #[serde(default)]
    pub ssh_nodes: Vec<PersistedSshNode>,
}

fn default_local_device_id() -> String {
    "local".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PersistedSshNode {
    pub device_id: String,
    pub display_name: String,
    pub target: String,
    #[serde(default)]
    pub cached: Option<DeviceNodeDto>,
}

fn nodes_file_path() -> PathBuf {
    get_app_config_dir().join("local").join("nodes.json")
}

pub fn load_nodes_state() -> PersistedNodesState {
    let path = nodes_file_path();
    match std::fs::read_to_string(path) {
        Ok(raw) => serde_json::from_str(&raw).unwrap_or_default(),
        Err(_) => PersistedNodesState::default(),
    }
}

pub fn save_nodes_state(state: &PersistedNodesState) -> Result<(), AppError> {
    atomic_write_json(&nodes_file_path(), state)
}

fn apply_no_window(cmd: &mut Command) {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x08000000);
    }
    #[cfg(not(windows))]
    {
        let _ = cmd;
    }
}

fn run_command_stdout(program: &str, args: &[&str]) -> Option<String> {
    let mut cmd = Command::new(program);
    cmd.args(args);
    apply_no_window(&mut cmd);
    let out = cmd.output().ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if text.is_empty() {
        None
    } else {
        Some(text)
    }
}

pub fn resolve_binary_path(bin: &str) -> Option<String> {
    if bin == "llama-server" || bin == "llama-server.exe" {
        if let Some(managed) = managed_llama_server_path() {
            return Some(managed.to_string_lossy().to_string());
        }
    }

    let names: Vec<String> = if cfg!(target_os = "windows") && !bin.ends_with(".exe") {
        vec![format!("{bin}.exe"), bin.to_string()]
    } else {
        vec![bin.to_string()]
    };

    if let Some(path_var) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path_var) {
            for name in &names {
                let candidate = dir.join(name);
                if candidate.is_file() {
                    return Some(candidate.to_string_lossy().to_string());
                }
            }
        }
    }

    #[cfg(target_os = "windows")]
    {
        let mut extra_dirs = Vec::new();
        if let Ok(local_app) = std::env::var("LOCALAPPDATA") {
            let base = PathBuf::from(local_app);
            extra_dirs.push(base.join("Programs").join("Ollama"));
            extra_dirs.push(base.join("Microsoft").join("WinGet").join("Links"));
        }
        if let Ok(pf) = std::env::var("ProgramFiles") {
            extra_dirs.push(PathBuf::from(pf).join("Ollama"));
        }
        for dir in extra_dirs {
            for name in &names {
                let candidate = dir.join(name);
                if candidate.is_file() {
                    return Some(candidate.to_string_lossy().to_string());
                }
            }
        }
    }

    #[cfg(not(target_os = "windows"))]
    {
        for prefix in ["/opt/homebrew/bin", "/usr/local/bin", "/usr/bin"] {
            let candidate = std::path::Path::new(prefix).join(bin);
            if candidate.is_file() {
                return Some(candidate.to_string_lossy().to_string());
            }
        }
        if let Ok(home) = std::env::var("HOME") {
            let candidate = std::path::Path::new(&home).join(".local/bin").join(bin);
            if candidate.is_file() {
                return Some(candidate.to_string_lossy().to_string());
            }
        }
    }
    None
}

fn detect_tool_binary(engine: LocalEngine, bin: &str, version_arg: &str) -> EngineAvailabilityDto {
    let path_opt = resolve_binary_path(bin);

    let version = path_opt
        .as_deref()
        .and_then(|p| run_command_stdout(p, &[version_arg]))
        .map(|line| line.lines().next().unwrap_or("").trim().to_string())
        .filter(|s| !s.is_empty());

    EngineAvailabilityDto {
        engine,
        installed: path_opt.is_some(),
        running: false,
        version,
        executable_path: path_opt,
    }
}

#[cfg(target_os = "macos")]
fn probe_python_mlx(py_path: &str) -> Option<String> {
    run_command_stdout(
        py_path,
        &[
            "-c",
            "import importlib.metadata, mlx_lm.server; print(importlib.metadata.version('mlx-lm'))",
        ],
    )
}

#[cfg(target_os = "macos")]
fn detect_mlx_engine() -> EngineAvailabilityDto {
    let cli = detect_tool_binary(LocalEngine::Mlx, "mlx_lm.server", "--help");
    if cli.installed {
        return EngineAvailabilityDto {
            engine: LocalEngine::Mlx,
            installed: true,
            running: false,
            version: None,
            executable_path: cli.executable_path,
        };
    }

    if let Ok(managed_py) = managed_mlx_python_path() {
        if managed_py.is_file() {
            let py_str = managed_py.to_string_lossy().to_string();
            if let Some(ver) = probe_python_mlx(&py_str) {
                return EngineAvailabilityDto {
                    engine: LocalEngine::Mlx,
                    installed: true,
                    running: false,
                    version: Some(ver),
                    executable_path: Some(py_str),
                };
            }
        }
    }

    let py_path = resolve_binary_path("python3");
    let py_ver = py_path.as_deref().and_then(probe_python_mlx);
    EngineAvailabilityDto {
        engine: LocalEngine::Mlx,
        installed: py_ver.is_some(),
        running: false,
        version: py_ver.clone(),
        executable_path: if py_ver.is_some() { py_path } else { None },
    }
}

pub fn detect_local_engine(engine: LocalEngine) -> EngineAvailabilityDto {
    match engine {
        LocalEngine::Ollama => detect_tool_binary(LocalEngine::Ollama, "ollama", "--version"),
        LocalEngine::LlamaCpp => {
            detect_tool_binary(LocalEngine::LlamaCpp, "llama-server", "--version")
        }
        LocalEngine::Mlx => {
            #[cfg(target_os = "macos")]
            {
                detect_mlx_engine()
            }
            #[cfg(not(target_os = "macos"))]
            {
                EngineAvailabilityDto {
                    engine: LocalEngine::Mlx,
                    installed: false,
                    running: false,
                    version: None,
                    executable_path: None,
                }
            }
        }
        other => EngineAvailabilityDto {
            engine: other,
            installed: false,
            running: false,
            version: None,
            executable_path: None,
        },
    }
}

pub fn parse_nvidia_smi_probe_excluding_pids(
    gpu_csv: &str,
    compute_apps_csv: &str,
    managed_pids: &HashSet<u32>,
) -> Vec<GpuDescriptorDto> {
    let mut busy_gpu_keys: HashSet<String> = HashSet::new();
    for line in compute_apps_csv.lines() {
        let parts: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
        if parts.len() < 2 {
            continue;
        }
        let key = parts[0];
        if key.is_empty() {
            continue;
        }
        let Ok(pid) = parts[1].parse::<u32>() else {
            continue;
        };
        if pid > 0 && !managed_pids.contains(&pid) {
            busy_gpu_keys.insert(key.to_string());
        }
    }

    let mut gpus = Vec::new();
    for line in gpu_csv.lines() {
        let parts: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
        if parts.len() < 4 {
            continue;
        }
        let Ok(index) = parts[0].parse::<u32>() else {
            continue;
        };
        let total_mib = parts[2].parse::<f64>().unwrap_or(0.0);
        let free_mib = parts[3].parse::<f64>().unwrap_or(0.0);
        if total_mib <= 0.0 {
            continue;
        }
        let gpu_uuid = parts
            .get(4)
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        let driver_version = parts
            .get(5)
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        let in_use_by_external = gpu_uuid
            .as_deref()
            .is_some_and(|uuid| busy_gpu_keys.contains(uuid))
            || busy_gpu_keys.contains(&index.to_string());
        gpus.push(GpuDescriptorDto {
            index,
            name: parts[1].to_string(),
            total_vram_gb: (total_mib / 1024.0 * 10.0).round() / 10.0,
            free_vram_gb: (free_mib / 1024.0 * 10.0).round() / 10.0,
            in_use_by_external,
            gpu_uuid,
            driver_version,
        });
    }
    gpus
}

pub fn parse_nvidia_smi_probe(gpu_csv: &str, compute_apps_csv: &str) -> Vec<GpuDescriptorDto> {
    parse_nvidia_smi_probe_excluding_pids(gpu_csv, compute_apps_csv, &HashSet::new())
}

pub fn parse_nvidia_smi_csv(raw: &str) -> Vec<GpuDescriptorDto> {
    parse_nvidia_smi_probe(raw, "")
}

#[cfg(target_os = "macos")]
fn infer_apple_bandwidth_gbps(chip_name: &str, total_gb: f64) -> f64 {
    let lower = chip_name.to_ascii_lowercase();
    if lower.contains("ultra") {
        800.0
    } else if lower.contains("m4 max") {
        546.0
    } else if lower.contains("max") {
        400.0
    } else if lower.contains("m4 pro") {
        273.0
    } else if lower.contains("m3 pro") {
        150.0
    } else if lower.contains("pro") {
        200.0
    } else if lower.contains("m4") || total_gb >= 24.0 {
        120.0
    } else {
        100.0
    }
}

#[cfg(target_os = "macos")]
fn infer_apple_sku_id(chip_name: &str, total_gb: f64) -> Option<String> {
    let lower = chip_name.to_ascii_lowercase();
    if lower.contains("m2 ultra") && total_gb >= 180.0 {
        Some("apple-m2-ultra-192g".to_string())
    } else if lower.contains("m4 max") && total_gb >= 120.0 {
        Some("apple-m4-max-128g".to_string())
    } else if lower.contains("m3 pro") && (total_gb - 18.0).abs() <= 4.0 {
        Some("apple-m3-pro-18g".to_string())
    } else {
        None
    }
}

fn infer_nvidia_sku_id(gpus: &[GpuDescriptorDto]) -> Option<String> {
    let first = gpus.first()?;
    let lower = first.name.to_ascii_lowercase();
    if lower.contains("5090") {
        Some("nvidia-rtx-5090-32g".to_string())
    } else if lower.contains("4090") {
        Some("nvidia-rtx-4090-24g".to_string())
    } else if lower.contains("a100") && first.total_vram_gb >= 75.0 {
        Some("nvidia-a100-80g".to_string())
    } else {
        None
    }
}

fn infer_nvidia_bandwidth_gbps(gpus: &[GpuDescriptorDto]) -> f64 {
    let count = gpus.len().max(1) as f64;
    let first_lower = gpus
        .first()
        .map(|g| g.name.to_ascii_lowercase())
        .unwrap_or_default();
    let single = if first_lower.contains("5090") {
        1792.0
    } else if first_lower.contains("a100") && gpus.first().is_some_and(|g| g.total_vram_gb >= 75.0)
    {
        2039.0
    } else if first_lower.contains("4090") {
        1008.0
    } else if first_lower.contains("3090") {
        936.0
    } else {
        600.0
    };
    single * count
}

pub fn probe_local_device() -> DeviceNodeDto {
    let ollama = detect_tool_binary(LocalEngine::Ollama, "ollama", "--version");
    let llama_cpp = detect_tool_binary(LocalEngine::LlamaCpp, "llama-server", "--version");

    #[cfg(target_os = "macos")]
    {
        let chip = run_command_stdout("sysctl", &["-n", "machdep.cpu.brand_string"])
            .unwrap_or_else(|| "Apple Silicon".to_string());
        let bytes: u64 = run_command_stdout("sysctl", &["-n", "hw.memsize"])
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(16 * 1024 * 1024 * 1024);
        let total_gb = ((bytes as f64) / (1024.0 * 1024.0 * 1024.0) * 10.0).round() / 10.0;
        let pool_gb = ((total_gb * 0.75) * 10.0).round() / 10.0;
        let bw = infer_apple_bandwidth_gbps(&chip, total_gb);
        let matched_sku_id = infer_apple_sku_id(&chip, total_gb);
        let mlx = detect_mlx_engine();

        DeviceNodeDto {
            device_id: "local".to_string(),
            display_name: format!("{chip} · {:.0} GB", total_gb),
            kind: DeviceKind::Local,
            vendor: if chip.to_ascii_lowercase().contains("apple") {
                HardwareVendor::Apple
            } else {
                HardwareVendor::Cpu
            },
            os_family: OsFamily::Macos,
            matched_sku_id,
            ssh_target: None,
            reachable: true,
            error_message: None,
            memory_pool_gb: pool_gb,
            total_memory_gb: total_gb,
            memory_bandwidth_gbps: bw,
            gpus: vec![GpuDescriptorDto {
                index: 0,
                name: format!("{chip} Metal"),
                total_vram_gb: pool_gb,
                free_vram_gb: pool_gb,
                in_use_by_external: false,
                gpu_uuid: None,
                driver_version: None,
            }],
            engines: vec![ollama, mlx, llama_cpp],
        }
    }

    #[cfg(not(target_os = "macos"))]
    {
        let nvidia_out = run_command_stdout(
            "nvidia-smi",
            &[
                "--query-gpu=index,name,memory.total,memory.free,gpu_uuid,driver_version",
                "--format=csv,noheader,nounits",
            ],
        );
        let apps_out = run_command_stdout(
            "nvidia-smi",
            &["--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"],
        );
        let gpus = nvidia_out
            .as_deref()
            .map(|raw| parse_nvidia_smi_probe(raw, apps_out.as_deref().unwrap_or("")))
            .unwrap_or_default();
        let sys_ram_gb = detect_host_ram_gb();
        let total_vram: f64 = gpus.iter().map(|g| g.total_vram_gb).sum();
        let fallback_vendor = if gpus.is_empty() {
            detect_non_nvidia_vendor()
        } else {
            HardwareVendor::Nvidia
        };
        let pool_gb = if gpus.is_empty() {
            ((sys_ram_gb * 0.70) * 10.0).round() / 10.0
        } else {
            let slots: Vec<GpuSlot> = gpus
                .iter()
                .map(|g| GpuSlot {
                    index: g.index,
                    total_vram_gb: g.total_vram_gb,
                    free_vram_gb: g.free_vram_gb,
                    in_use_by_external: g.in_use_by_external,
                })
                .collect();
            calc_vram_budget_from_gpus(&slots)
        };
        let vendor = if gpus.is_empty() {
            fallback_vendor
        } else {
            HardwareVendor::Nvidia
        };
        let matched_sku_id = infer_nvidia_sku_id(&gpus);
        let bw = if gpus.is_empty() {
            match vendor {
                HardwareVendor::Amd | HardwareVendor::Intel => 90.0,
                _ => 60.0,
            }
        } else {
            infer_nvidia_bandwidth_gbps(&gpus)
        };
        let os_family = if cfg!(target_os = "windows") {
            OsFamily::Windows
        } else {
            OsFamily::Linux
        };
        let display_name = gpus
            .first()
            .map(|g| {
                if gpus.len() > 1 {
                    format!("{}x {} · {:.0} GB", gpus.len(), g.name, total_vram)
                } else {
                    format!("{} · {:.0} GB", g.name, total_vram)
                }
            })
            .unwrap_or_else(|| match vendor {
                HardwareVendor::Amd => format!("AMD Vulkan · {:.0} GB", sys_ram_gb),
                HardwareVendor::Intel => format!("Intel Vulkan · {:.0} GB", sys_ram_gb),
                _ => format!("Local Machine · {:.0} GB", sys_ram_gb),
            });

        DeviceNodeDto {
            device_id: "local".to_string(),
            display_name,
            kind: DeviceKind::Local,
            vendor,
            os_family,
            matched_sku_id,
            ssh_target: None,
            reachable: true,
            error_message: None,
            memory_pool_gb: pool_gb,
            total_memory_gb: if gpus.is_empty() {
                sys_ram_gb
            } else {
                total_vram.max(sys_ram_gb)
            },
            memory_bandwidth_gbps: bw,
            gpus,
            engines: vec![ollama, llama_cpp],
        }
    }
}

#[cfg(not(target_os = "macos"))]
fn detect_host_ram_gb() -> f64 {
    #[cfg(target_os = "windows")]
    {
        use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
        let mut status = MEMORYSTATUSEX {
            dwLength: std::mem::size_of::<MEMORYSTATUSEX>() as u32,
            ..Default::default()
        };
        let ok = unsafe { GlobalMemoryStatusEx(&mut status) } != 0;
        if ok && status.ullTotalPhys > 0 {
            return ((status.ullTotalPhys as f64 / (1024.0 * 1024.0 * 1024.0)) * 10.0).round()
                / 10.0;
        }
    }
    #[cfg(target_os = "linux")]
    {
        if let Ok(meminfo) = std::fs::read_to_string("/proc/meminfo") {
            for line in meminfo.lines() {
                if let Some(rest) = line.strip_prefix("MemTotal:") {
                    if let Some(kb) = rest
                        .split_whitespace()
                        .next()
                        .and_then(|s| s.parse::<f64>().ok())
                    {
                        return ((kb / (1024.0 * 1024.0)) * 10.0).round() / 10.0;
                    }
                }
            }
        }
    }
    16.0
}

#[cfg(not(target_os = "macos"))]
fn detect_non_nvidia_vendor() -> HardwareVendor {
    #[cfg(target_os = "linux")]
    {
        if let Ok(entries) = std::fs::read_dir("/sys/class/drm") {
            let mut found_intel = false;
            for entry in entries.flatten() {
                let name = entry.file_name();
                let name_str = name.to_string_lossy();
                if !name_str.starts_with("card") || name_str.contains('-') {
                    continue;
                }
                let vendor_path = entry.path().join("device").join("vendor");
                if let Ok(raw) = std::fs::read_to_string(vendor_path) {
                    let trimmed = raw.trim().to_ascii_lowercase();
                    if trimmed == "0x1002" {
                        return HardwareVendor::Amd;
                    }
                    if trimmed == "0x8086" {
                        found_intel = true;
                    }
                }
            }
            if found_intel {
                return HardwareVendor::Intel;
            }
        }
    }
    #[cfg(target_os = "windows")]
    {
        if let Some(raw) = run_command_stdout(
            "powershell",
            &[
                "-NoProfile",
                "-Command",
                "(Get-CimInstance Win32_VideoController | Select-Object -ExpandProperty Name) -join '`n'",
            ],
        ) {
            let lower = raw.to_ascii_lowercase();
            if lower.contains("amd") || lower.contains("radeon") {
                return HardwareVendor::Amd;
            }
            if lower.contains("intel") || lower.contains("arc") {
                return HardwareVendor::Intel;
            }
        }
    }
    HardwareVendor::Cpu
}

pub fn local_has_gpu_accel() -> bool {
    #[cfg(target_os = "macos")]
    {
        cfg!(target_arch = "aarch64")
            || run_command_stdout("sysctl", &["-n", "machdep.cpu.brand_string"])
                .is_some_and(|s| s.to_ascii_lowercase().contains("apple"))
    }
    #[cfg(not(target_os = "macos"))]
    {
        let nvidia = run_command_stdout("nvidia-smi", &["-L"]).is_some();
        nvidia
            || matches!(
                detect_non_nvidia_vendor(),
                HardwareVendor::Amd | HardwareVendor::Intel
            )
    }
}

pub fn validate_ssh_target(raw: &str) -> Result<String, AppError> {
    let target = raw.trim();
    if target.is_empty()
        || target.starts_with('-')
        || target.len() > 128
        || target.chars().any(|c| {
            c.is_whitespace()
                || matches!(
                    c,
                    ';' | '&' | '|' | '$' | '`' | '>' | '<' | '(' | ')' | '\\' | '"' | '\''
                )
        })
    {
        return Err(AppError::InvalidInput(
            "Invalid SSH target format; expected host or user@host".to_string(),
        ));
    }
    Ok(target.to_string())
}

pub fn probe_ssh_device(
    device_id: &str,
    target: &str,
    display_name_override: Option<&str>,
) -> Result<DeviceNodeDto, AppError> {
    let clean_target = validate_ssh_target(target)?;
    let script = concat!(
        "uname -s; ",
        "echo '---GPU---'; ",
        "nvidia-smi --query-gpu=index,name,memory.total,memory.free,gpu_uuid --format=csv,noheader,nounits 2>/dev/null || true; ",
        "echo '---APPS---'; ",
        "nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader 2>/dev/null || true; ",
        "echo '---MGD_PIDS---'; ",
        "for c in $(docker ps -q --filter label=ccs.managed=true 2>/dev/null); do docker top \"$c\" -eo pid 2>/dev/null | tail -n +2; done || true; ",
        "echo '---MEM---'; ",
        "awk '/MemTotal/ {print $2}' /proc/meminfo 2>/dev/null || sysctl -n hw.memsize 2>/dev/null || true; ",
        "echo '---ENG---'; ",
        "command -v ollama >/dev/null 2>&1 && echo ollama; ",
        "command -v vllm >/dev/null 2>&1 && echo vllm; ",
        "command -v llama-server >/dev/null 2>&1 && echo llama_cpp; ",
        "command -v docker >/dev/null 2>&1 && echo docker; ",
        "command -v python3 >/dev/null 2>&1 && python3 -c \"import sglang\" >/dev/null 2>&1 && echo sglang; ",
        "command -v nvidia-container-runtime >/dev/null 2>&1 && echo nvidia_container_runtime; ",
        "true"
    );
    let output = Command::new("ssh")
        .args([
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=5",
            "-o",
            "StrictHostKeyChecking=accept-new",
            &clean_target,
            script,
        ])
        .output()
        .map_err(|e| AppError::Message(format!("Failed to execute ssh: {e}")))?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
        return Err(AppError::Message(if stderr.is_empty() {
            format!("SSH connection to {clean_target} failed")
        } else {
            stderr
        }));
    }

    let stdout = String::from_utf8_lossy(&output.stdout);
    let mut section = "os";
    let mut os_raw = String::new();
    let mut gpu_raw = String::new();
    let mut apps_raw = String::new();
    let mut mgd_pids_raw = String::new();
    let mut mem_raw = String::new();
    let mut eng_raw = String::new();

    for line in stdout.lines() {
        match line.trim() {
            "---GPU---" => section = "gpu",
            "---APPS---" => section = "apps",
            "---MGD_PIDS---" => section = "mgd_pids",
            "---MEM---" => section = "mem",
            "---ENG---" => section = "eng",
            _ => match section {
                "os" if os_raw.is_empty() => {
                    os_raw.push_str(line.trim());
                }
                "gpu" => {
                    gpu_raw.push_str(line);
                    gpu_raw.push('\n');
                }
                "apps" => {
                    apps_raw.push_str(line);
                    apps_raw.push('\n');
                }
                "mgd_pids" => {
                    mgd_pids_raw.push_str(line);
                    mgd_pids_raw.push('\n');
                }
                "mem" if mem_raw.is_empty() => {
                    mem_raw.push_str(line.trim());
                }
                "eng" => {
                    eng_raw.push_str(line.trim());
                    eng_raw.push('\n');
                }
                _ => {}
            },
        }
    }

    let managed_pids: HashSet<u32> = mgd_pids_raw
        .split_whitespace()
        .filter_map(|s| s.parse::<u32>().ok())
        .collect();
    let gpus = if apps_raw.trim().is_empty() {
        parse_nvidia_smi_csv(&gpu_raw)
    } else if managed_pids.is_empty() {
        parse_nvidia_smi_probe(&gpu_raw, &apps_raw)
    } else {
        parse_nvidia_smi_probe_excluding_pids(&gpu_raw, &apps_raw, &managed_pids)
    };
    let total_vram_gb: f64 = gpus.iter().map(|g| g.total_vram_gb).sum();
    let sys_mem_gb = mem_raw
        .parse::<f64>()
        .map(|v| {
            if v > 1_000_000_000.0 {
                v / (1024.0 * 1024.0 * 1024.0)
            } else {
                v / (1024.0 * 1024.0)
            }
        })
        .unwrap_or(16.0);
    let total_memory_gb = ((total_vram_gb.max(sys_mem_gb)) * 10.0).round() / 10.0;
    let pool_gb = if !gpus.is_empty() {
        let slots: Vec<GpuSlot> = gpus
            .iter()
            .map(|g| GpuSlot {
                index: g.index,
                total_vram_gb: g.total_vram_gb,
                free_vram_gb: g.free_vram_gb,
                in_use_by_external: g.in_use_by_external,
            })
            .collect();
        calc_vram_budget_from_gpus(&slots)
    } else {
        (sys_mem_gb * 0.75 * 10.0).round() / 10.0
    };
    let vendor = if !gpus.is_empty() {
        HardwareVendor::Nvidia
    } else if os_raw.eq_ignore_ascii_case("Darwin") {
        HardwareVendor::Apple
    } else {
        HardwareVendor::Cpu
    };
    let os_family = if os_raw.eq_ignore_ascii_case("Darwin") {
        OsFamily::Macos
    } else {
        OsFamily::Linux
    };
    let matched_sku_id = infer_nvidia_sku_id(&gpus);
    let bw = if !gpus.is_empty() {
        infer_nvidia_bandwidth_gbps(&gpus)
    } else {
        80.0
    };

    let has_docker = eng_raw.lines().any(|line| line.trim() == "docker");
    let mut installed_set: HashSet<LocalEngine> = eng_raw
        .lines()
        .filter_map(LocalEngine::from_str_opt)
        .collect();
    if has_docker && !gpus.is_empty() {
        installed_set.insert(LocalEngine::Sglang);
        installed_set.insert(LocalEngine::Vllm);
    }
    let engines = [
        LocalEngine::Ollama,
        LocalEngine::Sglang,
        LocalEngine::Vllm,
        LocalEngine::LlamaCpp,
    ]
    .into_iter()
    .map(|engine| EngineAvailabilityDto {
        engine,
        installed: installed_set.contains(&engine),
        running: false,
        version: None,
        executable_path: None,
    })
    .collect();

    let fallback_label = if let Some(first) = gpus.first() {
        if gpus.len() > 1 {
            format!(
                "{clean_target} ({}x {} · {:.0} GB)",
                gpus.len(),
                first.name,
                total_vram_gb
            )
        } else {
            format!("{clean_target} ({} · {:.0} GB)", first.name, total_vram_gb)
        }
    } else {
        format!("{clean_target} ({pool_gb:.0} GB)")
    };

    Ok(DeviceNodeDto {
        device_id: device_id.to_string(),
        display_name: display_name_override
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .unwrap_or(fallback_label),
        kind: DeviceKind::Ssh,
        vendor,
        os_family,
        matched_sku_id,
        ssh_target: Some(clean_target),
        reachable: true,
        error_message: None,
        memory_pool_gb: pool_gb,
        total_memory_gb,
        memory_bandwidth_gbps: bw,
        gpus,
        engines,
    })
}
