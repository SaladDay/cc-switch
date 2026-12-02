use crate::config::get_app_config_dir;
use crate::error::AppError;
use process_wrap::tokio::{KillOnDrop, TokioCommandWrap};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::{Mutex, OnceLock};
use std::time::Duration;
use tokio::io::AsyncReadExt;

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
    pub cache_dir: Option<String>,
    #[serde(default)]
    pub registry_mirror: Option<String>,
    #[serde(default)]
    pub hf_endpoint: Option<String>,
    #[serde(default)]
    pub cached: Option<DeviceNodeDto>,
}

static NODES_FILE_LOCK: OnceLock<Mutex<()>> = OnceLock::new();

fn nodes_file_lock() -> &'static Mutex<()> {
    NODES_FILE_LOCK.get_or_init(|| Mutex::new(()))
}

fn nodes_file_path() -> PathBuf {
    get_app_config_dir().join("local").join("nodes.json")
}

pub(crate) fn quarantine_corrupt_json(path: &std::path::Path) {
    let ts = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("nodes.json");
    let backup = path.with_file_name(format!("{file_name}.corrupt.{ts}"));
    let _ = std::fs::rename(path, &backup);
}

fn load_nodes_state_strict_unlocked() -> Result<PersistedNodesState, AppError> {
    let path = nodes_file_path();
    match std::fs::read_to_string(&path) {
        Ok(raw) => match serde_json::from_str(&raw) {
            Ok(state) => Ok(state),
            Err(err) => {
                log::warn!(
                    "[local_models] Corrupt nodes state at {}: {err}; quarantining",
                    path.display()
                );
                quarantine_corrupt_json(&path);
                Err(AppError::Config(format!(
                    "Corrupt local nodes configuration at {}: {err}",
                    path.display()
                )))
            }
        },
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            Ok(PersistedNodesState::default())
        }
        Err(err) => Err(AppError::io(&path, err)),
    }
}

pub fn load_nodes_state() -> PersistedNodesState {
    let _guard = nodes_file_lock().lock().unwrap_or_else(|e| e.into_inner());
    match load_nodes_state_strict_unlocked() {
        Ok(state) => state,
        Err(err) => {
            log::warn!("[local_models] Falling back to default nodes state: {err}");
            PersistedNodesState::default()
        }
    }
}

pub(crate) fn update_nodes_state<F, T>(mutator: F) -> Result<T, AppError>
where
    F: FnOnce(&mut PersistedNodesState) -> Result<T, AppError>,
{
    let _guard = nodes_file_lock().lock().unwrap_or_else(|e| e.into_inner());
    let mut state = load_nodes_state_strict_unlocked()?;
    let res = mutator(&mut state)?;
    atomic_write_json(&nodes_file_path(), &state)?;
    Ok(res)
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

fn probe_tool_version(program: &str, version_arg: &str) -> Option<String> {
    let mut cmd = Command::new(program);
    cmd.arg(version_arg);
    #[cfg(target_os = "linux")]
    if let Some(parent) = std::path::Path::new(program).parent() {
        let mut paths = vec![parent.to_path_buf()];
        if let Some(existing) = std::env::var_os("LD_LIBRARY_PATH") {
            paths.extend(std::env::split_paths(&existing));
        }
        if let Ok(joined) = std::env::join_paths(paths) {
            cmd.env("LD_LIBRARY_PATH", joined);
        }
    }
    apply_no_window(&mut cmd);
    let out = cmd.output().ok()?;
    if !out.status.success() {
        return None;
    }
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    let first_non_empty = |text: &str| -> Option<String> {
        text.lines()
            .map(str::trim)
            .find(|l| !l.is_empty())
            .map(str::to_string)
    };
    if let Some(line) = first_non_empty(&stdout) {
        return Some(line);
    }
    if let Some(line) = stderr
        .lines()
        .map(str::trim)
        .find(|l| l.to_ascii_lowercase().contains("version:"))
    {
        return Some(line.to_string());
    }
    Some(first_non_empty(&stderr).unwrap_or_default())
}

fn detect_tool_binary(engine: LocalEngine, bin: &str, version_arg: &str) -> EngineAvailabilityDto {
    let path_opt = resolve_binary_path(bin);

    let probed = path_opt
        .as_deref()
        .and_then(|p| probe_tool_version(p, version_arg));

    EngineAvailabilityDto {
        engine,
        installed: probed.is_some(),
        running: false,
        version: probed.filter(|s| !s.is_empty()),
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
fn candidate_python_binaries() -> Vec<String> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    let mut push_path = |path: String| {
        if seen.insert(path.clone()) {
            out.push(path);
        }
    };

    for bin in [
        "python3",
        "python3.13",
        "python3.12",
        "python3.11",
        "python3.10",
    ] {
        if let Some(p) = resolve_binary_path(bin) {
            push_path(p);
        }
    }

    let mut extra_dirs = vec![
        PathBuf::from("/opt/homebrew/bin"),
        PathBuf::from("/usr/local/bin"),
    ];
    if let Ok(home) = std::env::var("HOME") {
        extra_dirs.push(PathBuf::from(home).join(".local/bin"));
    }
    if let Ok(entries) = std::fs::read_dir("/Library/Frameworks/Python.framework/Versions") {
        for entry in entries.flatten() {
            extra_dirs.push(entry.path().join("bin"));
        }
    }
    for dir in extra_dirs {
        for bin in [
            "python3",
            "python3.13",
            "python3.12",
            "python3.11",
            "python3.10",
        ] {
            let candidate = dir.join(bin);
            if candidate.is_file() {
                push_path(candidate.to_string_lossy().to_string());
            }
        }
    }
    out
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

    if let Some(mlx_lm_path) = resolve_binary_path("mlx_lm") {
        if let Some(ver) = run_command_stdout(&mlx_lm_path, &["--version"]).or_else(|| {
            run_command_stdout(&mlx_lm_path, &["server", "--help"]).map(|_| String::new())
        }) {
            return EngineAvailabilityDto {
                engine: LocalEngine::Mlx,
                installed: true,
                running: false,
                version: (!ver.trim().is_empty()).then(|| ver.trim().to_string()),
                executable_path: Some(mlx_lm_path),
            };
        }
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

    for py_path in candidate_python_binaries() {
        if let Some(ver) = probe_python_mlx(&py_path) {
            return EngineAvailabilityDto {
                engine: LocalEngine::Mlx,
                installed: true,
                running: false,
                version: Some(ver),
                executable_path: Some(py_path),
            };
        }
    }

    EngineAvailabilityDto {
        engine: LocalEngine::Mlx,
        installed: false,
        running: false,
        version: None,
        executable_path: None,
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
    } else if lower.contains("3090") {
        Some("nvidia-rtx-3090-24g".to_string())
    } else if lower.contains("a100") && first.total_vram_gb >= 75.0 {
        Some("nvidia-a100-sxm4-80g".to_string())
    } else {
        None
    }
}

fn single_nvidia_bandwidth_gbps(gpu: &GpuDescriptorDto) -> f64 {
    let lower = gpu.name.to_ascii_lowercase();
    if lower.contains("5090") {
        1792.0
    } else if lower.contains("a100") && gpu.total_vram_gb >= 75.0 {
        2039.0
    } else if lower.contains("4090") {
        1008.0
    } else if lower.contains("3090") {
        936.0
    } else {
        600.0
    }
}

fn infer_nvidia_bandwidth_gbps(gpus: &[GpuDescriptorDto]) -> f64 {
    if gpus.is_empty() {
        return 600.0;
    }
    gpus.iter().map(single_nvidia_bandwidth_gbps).sum()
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
        let is_apple_silicon =
            cfg!(target_arch = "aarch64") || chip.to_ascii_lowercase().contains("apple");
        let (vendor, bw, matched_sku_id, gpus, mlx) = if is_apple_silicon {
            (
                HardwareVendor::Apple,
                infer_apple_bandwidth_gbps(&chip, total_gb),
                infer_apple_sku_id(&chip, total_gb),
                vec![GpuDescriptorDto {
                    index: 0,
                    name: format!("{chip} Metal"),
                    total_vram_gb: pool_gb,
                    free_vram_gb: pool_gb,
                    in_use_by_external: false,
                    gpu_uuid: None,
                    driver_version: None,
                }],
                detect_mlx_engine(),
            )
        } else {
            (
                HardwareVendor::Cpu,
                40.0,
                None,
                Vec::new(),
                EngineAvailabilityDto {
                    engine: LocalEngine::Mlx,
                    installed: false,
                    running: false,
                    version: None,
                    executable_path: None,
                },
            )
        };

        DeviceNodeDto {
            device_id: "local".to_string(),
            display_name: format!("{chip} · {:.0} GB", total_gb),
            kind: DeviceKind::Local,
            vendor,
            os_family: OsFamily::Macos,
            matched_sku_id,
            ssh_target: None,
            reachable: true,
            error_message: None,
            runtime_warning: None,
            memory_pool_gb: pool_gb,
            total_memory_gb: total_gb,
            memory_bandwidth_gbps: bw,
            gpus,
            engines: vec![ollama, mlx, llama_cpp],
        }
    }

    #[cfg(not(target_os = "macos"))]
    {
        let nvidia_smi_bin = resolve_binary_path("nvidia-smi").unwrap_or_else(|| {
            #[cfg(target_os = "windows")]
            {
                if let Ok(pf) = std::env::var("ProgramFiles") {
                    let p = PathBuf::from(pf)
                        .join("NVIDIA Corporation")
                        .join("NVSMI")
                        .join("nvidia-smi.exe");
                    if p.is_file() {
                        return p.to_string_lossy().to_string();
                    }
                }
                if let Ok(sr) = std::env::var("SystemRoot") {
                    let p = PathBuf::from(sr).join("System32").join("nvidia-smi.exe");
                    if p.is_file() {
                        return p.to_string_lossy().to_string();
                    }
                }
            }
            "nvidia-smi".to_string()
        });
        let nvidia_out = run_command_stdout(
            &nvidia_smi_bin,
            &[
                "--query-gpu=index,name,memory.total,memory.free,gpu_uuid,driver_version",
                "--format=csv,noheader,nounits",
            ],
        );
        let apps_out = run_command_stdout(
            &nvidia_smi_bin,
            &["--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"],
        );
        let managed_pids: HashSet<u32> = super::discovery::load_persisted_services()
            .into_iter()
            .filter(|rec| !rec.is_remote)
            .filter_map(|rec| rec.pid)
            .collect();
        let gpus = nvidia_out
            .as_deref()
            .map(|raw| {
                let apps = apps_out.as_deref().unwrap_or("");
                if managed_pids.is_empty() {
                    parse_nvidia_smi_probe(raw, apps)
                } else {
                    parse_nvidia_smi_probe_excluding_pids(raw, apps, &managed_pids)
                }
            })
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
            let idle_budget = calc_vram_budget_from_gpus(&slots);
            if idle_budget <= 0.0 && gpus.len() == 1 {
                ((gpus[0].free_vram_gb * 0.90) * 10.0).round() / 10.0
            } else {
                idle_budget
            }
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
            runtime_warning: None,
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
                r#"(Get-CimInstance Win32_VideoController | Select-Object -ExpandProperty Name) -join "`n""#,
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

#[cfg(not(target_os = "macos"))]
pub fn local_has_vulkan_runtime() -> bool {
    #[cfg(target_os = "windows")]
    {
        use windows_sys::Win32::Foundation::FreeLibrary;
        use windows_sys::Win32::System::LibraryLoader::LoadLibraryW;

        let wide: Vec<u16> = "vulkan-1.dll\0".encode_utf16().collect();
        let handle = unsafe { LoadLibraryW(wide.as_ptr()) };
        if !handle.is_null() {
            unsafe {
                FreeLibrary(handle);
            }
            return true;
        }
        false
    }
    #[cfg(target_os = "linux")]
    {
        let handle = unsafe { libc::dlopen(c"libvulkan.so.1".as_ptr(), libc::RTLD_LAZY) };
        if !handle.is_null() {
            unsafe {
                libc::dlclose(handle);
            }
            return true;
        }
        [
            "/usr/lib/x86_64-linux-gnu/libvulkan.so.1",
            "/usr/lib/aarch64-linux-gnu/libvulkan.so.1",
            "/usr/lib/libvulkan.so.1",
            "/usr/lib64/libvulkan.so.1",
        ]
        .iter()
        .any(|p| std::path::Path::new(p).exists())
    }
    #[cfg(not(any(target_os = "windows", target_os = "linux")))]
    {
        false
    }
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
        let has_hw = nvidia
            || matches!(
                detect_non_nvidia_vendor(),
                HardwareVendor::Amd | HardwareVendor::Intel
            );
        has_hw && local_has_vulkan_runtime()
    }
}

pub fn parse_ssh_target(raw: &str) -> Result<(String, Option<u16>), AppError> {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed.len() > 256
        || trimmed.chars().any(|c| {
            c.is_control()
                || matches!(
                    c,
                    ';' | '&' | '|' | '$' | '`' | '>' | '<' | '(' | ')' | '\\' | '"' | '\''
                )
        })
    {
        return Err(AppError::InvalidInput(
            "Invalid SSH target format; expected host, user@host, or ssh user@host -p port"
                .to_string(),
        ));
    }

    let normalized_uri = trimmed
        .strip_prefix("ssh://")
        .or_else(|| trimmed.strip_prefix("SSH://"));
    let body = if let Some(rest) = normalized_uri {
        rest.trim_end_matches('/').to_string()
    } else {
        let tokens: Vec<&str> = trimmed.split_whitespace().collect();
        if tokens.is_empty() {
            return Err(AppError::InvalidInput(
                "Invalid SSH target format; expected host or user@host".to_string(),
            ));
        }
        let iter_tokens = if tokens[0].eq_ignore_ascii_case("ssh") {
            &tokens[1..]
        } else {
            &tokens[..]
        };
        let mut port_from_flag: Option<u16> = None;
        let mut host_token: Option<&str> = None;
        let mut idx = 0;
        while idx < iter_tokens.len() {
            let tok = iter_tokens[idx];
            if tok == "-p" {
                idx += 1;
                let Some(port_str) = iter_tokens.get(idx) else {
                    return Err(AppError::InvalidInput(
                        "Missing SSH port number after -p".to_string(),
                    ));
                };
                let parsed: u16 = port_str.parse().ok().filter(|&p| p > 0).ok_or_else(|| {
                    AppError::InvalidInput(format!("Invalid SSH port '{port_str}'"))
                })?;
                port_from_flag = Some(parsed);
            } else if let Some(port_str) = tok.strip_prefix("-p") {
                let parsed: u16 = port_str.parse().ok().filter(|&p| p > 0).ok_or_else(|| {
                    AppError::InvalidInput(format!("Invalid SSH port '{port_str}'"))
                })?;
                port_from_flag = Some(parsed);
            } else if tok.starts_with('-') {
                return Err(AppError::InvalidInput(format!(
                    "Unsupported SSH option '{tok}'; paste user@host or ssh user@host -p port"
                )));
            } else if host_token.is_none() {
                host_token = Some(tok);
            } else {
                return Err(AppError::InvalidInput(
                    "Invalid SSH target format; expected a single host or user@host".to_string(),
                ));
            }
            idx += 1;
        }
        let host = host_token.ok_or_else(|| {
            AppError::InvalidInput(
                "Invalid SSH target format; expected host or user@host".to_string(),
            )
        })?;
        if let Some(p) = port_from_flag {
            return parse_host_and_optional_port(host, Some(p));
        }
        host.to_string()
    };

    parse_host_and_optional_port(&body, None)
}

fn parse_host_and_optional_port(
    raw_host: &str,
    explicit_port: Option<u16>,
) -> Result<(String, Option<u16>), AppError> {
    let host_str = raw_host.trim();
    if host_str.is_empty()
        || host_str.starts_with('-')
        || host_str.len() > 128
        || host_str.chars().any(char::is_whitespace)
    {
        return Err(AppError::InvalidInput(
            "Invalid SSH target format; expected host or user@host".to_string(),
        ));
    }

    let (user_prefix, addr_part) = match host_str.split_once('@') {
        Some((user, addr)) if !user.is_empty() && !addr.is_empty() => (Some(user), addr),
        Some(_) => {
            return Err(AppError::InvalidInput(
                "Invalid SSH target format; empty username or hostname".to_string(),
            ));
        }
        None => (None, host_str),
    };

    let (clean_addr, parsed_port) = if let Some(bracket_rest) = addr_part.strip_prefix('[') {
        let Some((inside, after)) = bracket_rest.split_once(']') else {
            return Err(AppError::InvalidInput(
                "Invalid bracketed IPv6 SSH host".to_string(),
            ));
        };
        if inside.is_empty() {
            return Err(AppError::InvalidInput("Empty SSH host".to_string()));
        }
        let port = if let Some(p_str) = after.strip_prefix(':') {
            Some(
                p_str
                    .parse::<u16>()
                    .ok()
                    .filter(|&p| p > 0)
                    .ok_or_else(|| AppError::InvalidInput(format!("Invalid SSH port '{p_str}'")))?,
            )
        } else if after.is_empty() {
            None
        } else {
            return Err(AppError::InvalidInput(format!(
                "Invalid SSH target suffix '{after}'"
            )));
        };
        (inside, port)
    } else if addr_part.matches(':').count() == 1 {
        if let Some((host, p_str)) = addr_part.split_once(':') {
            if host.is_empty() {
                return Err(AppError::InvalidInput("Empty SSH host".to_string()));
            }
            let port = p_str
                .parse::<u16>()
                .ok()
                .filter(|&p| p > 0)
                .ok_or_else(|| AppError::InvalidInput(format!("Invalid SSH port '{p_str}'")))?;
            (host, Some(port))
        } else {
            (addr_part, None)
        }
    } else {
        (addr_part, None)
    };

    if clean_addr.is_empty() || clean_addr.starts_with('-') {
        return Err(AppError::InvalidInput(
            "Invalid SSH target format; expected host or user@host".to_string(),
        ));
    }

    let final_target = match user_prefix {
        Some(user) => format!("{user}@{clean_addr}"),
        None => clean_addr.to_string(),
    };
    Ok((final_target, explicit_port.or(parsed_port)))
}

pub fn validate_ssh_target(raw: &str) -> Result<String, AppError> {
    let (target, port) = parse_ssh_target(raw)?;
    Ok(match port {
        Some(p) => {
            if let Some((user, host)) = target.split_once('@') {
                if host.contains(':') {
                    format!("{user}@[{host}]:{p}")
                } else {
                    format!("{target}:{p}")
                }
            } else if target.contains(':') {
                format!("[{target}]:{p}")
            } else {
                format!("{target}:{p}")
            }
        }
        None => target,
    })
}

pub fn classify_ssh_error(raw: &str, target: &str) -> String {
    let lower = raw.to_ascii_lowercase();
    if lower.contains("permission denied") || lower.contains("publickey") {
        format!(
            "SSH authentication failed for {target}: CC Switch connects non-interactively using SSH keys; configure key login (ssh-copy-id) or ~/.ssh/config."
        )
    } else if lower.contains("remote host identification has changed") {
        let keygen_target = match parse_ssh_target(target) {
            Ok((clean, port)) => {
                let host = clean
                    .split('@')
                    .next_back()
                    .unwrap_or(&clean)
                    .trim_matches(|c| c == '[' || c == ']');
                match port {
                    Some(p) => format!("\"[{host}]:{p}\""),
                    None => host.to_string(),
                }
            }
            Err(_) => target.split('@').next_back().unwrap_or(target).to_string(),
        };
        format!(
            "SSH host key changed for {target}. If the server was rebuilt, run: ssh-keygen -R {keygen_target}"
        )
    } else if lower.contains("host key verification failed") {
        format!(
            "SSH host key verification failed for {target}. Connect once in a terminal to accept the fingerprint."
        )
    } else if lower.contains("os error 2")
        || lower.contains("program not found")
        || (lower.contains("ssh") && lower.contains("not found"))
    {
        "OpenSSH client ('ssh') was not found on PATH. Install OpenSSH Client and try again."
            .to_string()
    } else if lower.contains("timed out") || lower.contains("operation timed out") {
        format!("SSH connection to {target} timed out. Check the host IP, port, VPN, or firewall.")
    } else if lower.contains("connection refused") {
        format!(
            "SSH connection to {target} was refused. Verify sshd is running and check the SSH port."
        )
    } else if lower.contains("could not resolve hostname")
        || lower.contains("nodename nor servname")
    {
        format!("Could not resolve SSH host '{target}'. Check the hostname or ~/.ssh/config alias.")
    } else {
        raw.trim().to_string()
    }
}

#[derive(Debug, Clone)]
pub struct SshProbeSnapshot {
    pub device: DeviceNodeDto,
    pub uid_gid: Option<(u32, u32)>,
    pub docker_root_dir: Option<String>,
    #[cfg(test)]
    pub docker_accessible: bool,
    #[cfg(test)]
    pub has_nvidia_runtime: bool,
}

pub fn parse_ssh_docker_info(raw: &str) -> (bool, Option<String>, bool) {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed == "__NO_DOCKER_ACCESS__" {
        return (false, None, false);
    }
    let (root_raw, runtimes_raw) = trimmed.split_once('|').unwrap_or((trimmed, ""));
    let docker_root = {
        let r = root_raw.trim();
        (!r.is_empty()).then(|| r.to_string())
    };
    let lower_runtimes = runtimes_raw.to_ascii_lowercase();
    let has_nvidia =
        lower_runtimes.contains("\"nvidia\"") || lower_runtimes.contains("nvidia-container");
    (true, docker_root, has_nvidia)
}

const SSH_PROBE_SCRIPT: &str = concat!(
    "uname -s; ",
    "echo '---GPU---'; ",
    "nvidia-smi --query-gpu=index,name,memory.total,memory.free,gpu_uuid,driver_version --format=csv,noheader,nounits 2>/dev/null || true; ",
    "echo '---APPS---'; ",
    "nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader 2>/dev/null || true; ",
    "echo '---MGD_PIDS---'; ",
    "for c in $(docker ps -q --filter label=ccs.managed=true 2>/dev/null); do docker top \"$c\" -eo pid 2>/dev/null | tail -n +2; done || true; ",
    "echo '---MEM---'; ",
    "awk '/MemTotal/ {print $2}' /proc/meminfo 2>/dev/null || sysctl -n hw.memsize 2>/dev/null || true; ",
    "echo '---DOCKER---'; ",
    "docker info --format '{{.DockerRootDir}}|{{json .Runtimes}}' 2>/dev/null || echo '__NO_DOCKER_ACCESS__'; ",
    "echo '---UID---'; ",
    "printf '%s:%s\\n' \"$(id -u)\" \"$(id -g)\"; ",
    "echo '---ENG---'; ",
    "command -v ollama >/dev/null 2>&1 && echo ollama; ",
    "command -v llama-server >/dev/null 2>&1 && echo llama_cpp; ",
    "command -v docker >/dev/null 2>&1 && echo docker_cli; ",
    "command -v podman >/dev/null 2>&1 && echo podman; ",
    "command -v apptainer >/dev/null 2>&1 && echo apptainer; ",
    "command -v singularity >/dev/null 2>&1 && echo singularity; ",
    "command -v nvidia-container-runtime >/dev/null 2>&1 && echo nvidia_container_runtime; ",
    "command -v nvidia-ctk >/dev/null 2>&1 && echo nvidia_ctk; ",
    "true"
);

fn parse_ssh_probe_output(
    device_id: &str,
    clean_target: String,
    display_name_override: Option<&str>,
    stdout: &str,
) -> Result<SshProbeSnapshot, AppError> {
    let mut section = "os";
    let mut os_raw = String::new();
    let mut gpu_raw = String::new();
    let mut apps_raw = String::new();
    let mut mgd_pids_raw = String::new();
    let mut mem_raw = String::new();
    let mut docker_raw = String::new();
    let mut uid_raw = String::new();
    let mut eng_raw = String::new();

    for line in stdout.lines() {
        match line.trim() {
            "---GPU---" => section = "gpu",
            "---APPS---" => section = "apps",
            "---MGD_PIDS---" => section = "mgd_pids",
            "---MEM---" => section = "mem",
            "---DOCKER---" => section = "docker",
            "---UID---" => section = "uid",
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
                "docker" if docker_raw.is_empty() => {
                    docker_raw.push_str(line.trim());
                }
                "uid" if uid_raw.is_empty() => {
                    uid_raw.push_str(line.trim());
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
    let is_darwin = os_raw.eq_ignore_ascii_case("Darwin");
    let sys_mem_gb = mem_raw
        .parse::<f64>()
        .map(|v| {
            if is_darwin {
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

    let (docker_accessible, docker_root_dir, docker_nvidia_runtime) =
        parse_ssh_docker_info(&docker_raw);
    let eng_lines: HashSet<&str> = eng_raw.lines().map(str::trim).collect();
    let has_docker_cli = eng_lines.contains("docker_cli");
    let has_nvidia_runtime = docker_nvidia_runtime
        || eng_lines.contains("nvidia_container_runtime")
        || eng_lines.contains("nvidia_ctk");
    let docker_gpu_ready = docker_accessible && has_nvidia_runtime && !gpus.is_empty();

    let runtime_warning = if gpus.is_empty() {
        Some(format!(
            "No NVIDIA GPU was detected on {clean_target}. Remote SSH deployment currently requires an NVIDIA GPU with Docker and NVIDIA Container Toolkit."
        ))
    } else if !docker_gpu_ready {
        let mut alt = Vec::new();
        if eng_lines.contains("podman") {
            alt.push("podman");
        }
        if eng_lines.contains("apptainer") || eng_lines.contains("singularity") {
            alt.push("apptainer");
        }
        let alt_suffix = if alt.is_empty() {
            String::new()
        } else {
            format!(" (detected: {})", alt.join(", "))
        };
        if !has_docker_cli {
            Some(format!(
                "Docker is not installed on {clean_target}{alt_suffix}; container deploy requires Docker + NVIDIA Container Toolkit or an external endpoint tunnel."
            ))
        } else if !docker_accessible {
            Some(format!(
                "Current SSH user cannot access the Docker daemon on {clean_target} (add user to the docker group){alt_suffix}."
            ))
        } else {
            Some(format!(
                "Docker on {clean_target} lacks NVIDIA GPU runtime support (run nvidia-ctk runtime configure --runtime=docker){alt_suffix}."
            ))
        }
    } else {
        None
    };

    let uid_gid = uid_raw
        .trim()
        .split_once(':')
        .and_then(|(u, g)| Some((u.trim().parse::<u32>().ok()?, g.trim().parse::<u32>().ok()?)));

    let mut installed_set: HashSet<LocalEngine> = HashSet::new();
    if eng_lines.contains("ollama") {
        installed_set.insert(LocalEngine::Ollama);
    }
    if eng_lines.contains("llama_cpp") {
        installed_set.insert(LocalEngine::LlamaCpp);
    }
    if docker_gpu_ready {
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

    Ok(SshProbeSnapshot {
        device: DeviceNodeDto {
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
            runtime_warning,
            memory_pool_gb: pool_gb,
            total_memory_gb,
            memory_bandwidth_gbps: bw,
            gpus,
            engines,
        },
        uid_gid,
        docker_root_dir,
        #[cfg(test)]
        docker_accessible,
        #[cfg(test)]
        has_nvidia_runtime,
    })
}

pub async fn probe_ssh_device_snapshot_async(
    device_id: &str,
    target: &str,
    display_name_override: Option<&str>,
) -> Result<SshProbeSnapshot, AppError> {
    let (ssh_host, ssh_port) = parse_ssh_target(target)?;
    let clean_target = validate_ssh_target(target)?;
    let quoted_script = super::ssh_deploy::shell_quote(SSH_PROBE_SCRIPT);
    let remote_sh = format!("sh -c {quoted_script}");

    let mut cmd = tokio::process::Command::new("ssh");
    cmd.args([
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=5",
        "-o",
        "ServerAliveInterval=5",
        "-o",
        "ServerAliveCountMax=2",
        "-o",
        "StrictHostKeyChecking=accept-new",
    ]);
    if let Some(port) = ssh_port {
        cmd.args(["-p", &port.to_string()]);
    }
    cmd.args([&ssh_host, &remote_sh])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let mut wrap = TokioCommandWrap::from(cmd);
    wrap.wrap(KillOnDrop);
    #[cfg(unix)]
    wrap.wrap(process_wrap::tokio::ProcessGroup::leader());
    #[cfg(windows)]
    {
        let mut flags = process_wrap::tokio::CreationFlags(Default::default());
        flags.0 .0 = 0x08000000;
        wrap.wrap(flags).wrap(process_wrap::tokio::JobObject);
    }

    let mut child = wrap
        .spawn()
        .map_err(|e| AppError::Message(classify_ssh_error(&e.to_string(), &clean_target)))?;

    let stdout_task = child.inner_mut().stdout.take().map(|mut s| {
        tokio::spawn(async move {
            let mut buf = Vec::new();
            let _ = s.read_to_end(&mut buf).await;
            String::from_utf8_lossy(&buf).to_string()
        })
    });
    let stderr_task = child.inner_mut().stderr.take().map(|mut s| {
        tokio::spawn(async move {
            let mut buf = Vec::new();
            let _ = s.read_to_end(&mut buf).await;
            String::from_utf8_lossy(&buf).to_string()
        })
    });

    let wait_res = tokio::time::timeout(Duration::from_secs(7), Box::into_pin(child.wait())).await;
    let status = match wait_res {
        Ok(res) => res.map_err(|e| AppError::Message(format!("SSH probe wait failed: {e}")))?,
        Err(_) => {
            return Err(AppError::Message(format!(
                "SSH probe timed out for {clean_target}"
            )));
        }
    };

    let stdout = match stdout_task {
        Some(t) => t.await.unwrap_or_default(),
        None => String::new(),
    };
    let stderr = match stderr_task {
        Some(t) => t.await.unwrap_or_default(),
        None => String::new(),
    };
    if !status.success() {
        let trimmed = stderr.trim();
        return Err(AppError::Message(if trimmed.is_empty() {
            format!("SSH connection to {clean_target} failed")
        } else if status.code() == Some(255) {
            classify_ssh_error(trimmed, &clean_target)
        } else {
            trimmed.to_string()
        }));
    }

    parse_ssh_probe_output(device_id, clean_target, display_name_override, &stdout)
}
