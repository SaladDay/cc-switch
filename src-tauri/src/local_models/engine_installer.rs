use std::fs::OpenOptions;
use std::path::{Component, Path, PathBuf};
use std::process::Stdio;
use std::sync::OnceLock;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tokio::io::{AsyncReadExt, AsyncWriteExt};

use crate::config::get_app_config_dir;
use crate::error::AppError;

use super::discovery::{atomic_write_json, build_no_proxy_client};
use super::hardware::{detect_local_engine, local_has_gpu_accel};
use super::types::{EngineAvailabilityDto, LocalEngine, OsFamily};
use super::CancellationToken;

const OLLAMA_TAGS_URL: &str = "http://127.0.0.1:11434/api/tags";
pub const LLAMA_CPP_RELEASE_TAG: &str = "b12919";
const DEFAULT_LLAMA_CPP_RELEASE_BASE: &str =
    "https://github.com/ggml-org/llama.cpp/releases/download/b12919";
const FALLBACK_LLAMA_CPP_MIRRORS: [&str; 2] = [
    "https://gh-proxy.com/https://github.com/ggml-org/llama.cpp/releases/download/b12919",
    "https://ghfast.top/https://github.com/ggml-org/llama.cpp/releases/download/b12919",
];

static LLAMA_INSTALL_LOCK: OnceLock<tokio::sync::Mutex<()>> = OnceLock::new();

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArchiveKind {
    TarGz,
    Zip,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PortableBinaryAsset {
    pub tag: &'static str,
    pub asset_name: &'static str,
    pub sha256: &'static str,
    pub archive_kind: ArchiveKind,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct VerifiedRuntimeManifest {
    tag: String,
    asset: String,
    sha256: String,
    exe_rel_path: String,
    #[serde(default)]
    variant: Option<String>,
}

pub fn truncate_tail_utf8(text: &str, max_bytes: usize) -> String {
    if text.len() <= max_bytes {
        return text.to_string();
    }
    let mut start = text.len() - max_bytes;
    while start < text.len() && !text.is_char_boundary(start) {
        start += 1;
    }
    text[start..].to_string()
}

pub fn managed_venv_dir() -> Result<PathBuf, AppError> {
    Ok(get_app_config_dir()
        .join("local-models")
        .join("venvs")
        .join("mlx"))
}

pub fn managed_mlx_python_path() -> Result<PathBuf, AppError> {
    let venv = managed_venv_dir()?;
    #[cfg(target_os = "windows")]
    {
        Ok(venv.join("Scripts").join("python.exe"))
    }
    #[cfg(not(target_os = "windows"))]
    {
        Ok(venv.join("bin").join("python3"))
    }
}

pub fn managed_llama_cpp_dir() -> PathBuf {
    get_app_config_dir()
        .join("local-models")
        .join("runtimes")
        .join("llama-cpp")
        .join(LLAMA_CPP_RELEASE_TAG)
}

pub fn managed_llama_server_path() -> Option<PathBuf> {
    let base_dir = managed_llama_cpp_dir();
    let manifest_path = base_dir.join(".verified.json");
    let raw = std::fs::read_to_string(manifest_path).ok()?;
    let manifest: VerifiedRuntimeManifest = serde_json::from_str(&raw).ok()?;
    if manifest.tag != LLAMA_CPP_RELEASE_TAG || manifest.exe_rel_path.trim().is_empty() {
        return None;
    }
    let rel = Path::new(&manifest.exe_rel_path);
    if rel.is_absolute()
        || rel.components().any(|c| {
            matches!(
                c,
                Component::ParentDir | Component::RootDir | Component::Prefix(_)
            )
        })
    {
        return None;
    }
    let candidate = base_dir.join(rel);
    candidate.is_file().then_some(candidate)
}

pub fn managed_llama_variant() -> Option<String> {
    let manifest_path = managed_llama_cpp_dir().join(".verified.json");
    let raw = std::fs::read_to_string(manifest_path).ok()?;
    let manifest: VerifiedRuntimeManifest = serde_json::from_str(&raw).ok()?;
    manifest.variant
}

pub fn current_os_family() -> OsFamily {
    if cfg!(target_os = "macos") {
        OsFamily::Macos
    } else if cfg!(target_os = "windows") {
        OsFamily::Windows
    } else {
        OsFamily::Linux
    }
}

pub fn select_llama_cpp_asset(
    os: OsFamily,
    arch: &str,
    has_gpu: bool,
) -> Result<PortableBinaryAsset, AppError> {
    let norm_arch = match arch {
        "x86_64" | "amd64" | "x64" => "x86_64",
        "aarch64" | "arm64" => "aarch64",
        other => {
            return Err(AppError::InvalidInput(format!(
                "Unsupported CPU architecture for portable llama-server: {other}"
            )));
        }
    };

    match (os, norm_arch, has_gpu) {
        (OsFamily::Macos, "aarch64", _) => Ok(PortableBinaryAsset {
            tag: LLAMA_CPP_RELEASE_TAG,
            asset_name: "llama-b12919-bin-macos-arm64.tar.gz",
            sha256: "73687ab3e5030cde08ce557d118018913841cedefff9f077cc953372545e4d2c",
            archive_kind: ArchiveKind::TarGz,
        }),
        (OsFamily::Macos, "x86_64", _) => Ok(PortableBinaryAsset {
            tag: LLAMA_CPP_RELEASE_TAG,
            asset_name: "llama-b12919-bin-macos-x64.tar.gz",
            sha256: "83d31fe2446f88f67f882b77291be9d23f8650a33473f02471d1d407e7e27b59",
            archive_kind: ArchiveKind::TarGz,
        }),
        (OsFamily::Windows, "x86_64", true) => Ok(PortableBinaryAsset {
            tag: LLAMA_CPP_RELEASE_TAG,
            asset_name: "llama-b12919-bin-win-vulkan-x64.zip",
            sha256: "1089e2e53fdfd988fc3c1705d40980aab0b86b936a646506efab13463dee887c",
            archive_kind: ArchiveKind::Zip,
        }),
        (OsFamily::Windows, "x86_64", false) => Ok(PortableBinaryAsset {
            tag: LLAMA_CPP_RELEASE_TAG,
            asset_name: "llama-b12919-bin-win-cpu-x64.zip",
            sha256: "c096f968acf46d457e881bef2854d6b694e8c44eb006faabbfd03d47964464e5",
            archive_kind: ArchiveKind::Zip,
        }),
        (OsFamily::Windows, "aarch64", true) => Ok(PortableBinaryAsset {
            tag: LLAMA_CPP_RELEASE_TAG,
            asset_name: "llama-b12919-bin-win-vulkan-arm64.zip",
            sha256: "339a004e55fe0a56f27ecc8cdec049da61b26db40c6a7f891126ffb166ffd6d3",
            archive_kind: ArchiveKind::Zip,
        }),
        (OsFamily::Windows, "aarch64", false) => Ok(PortableBinaryAsset {
            tag: LLAMA_CPP_RELEASE_TAG,
            asset_name: "llama-b12919-bin-win-cpu-arm64.zip",
            sha256: "8b0fbebdf52eeec42ba5452b99a3977ce7771056f723b0e32093ca27d2492df7",
            archive_kind: ArchiveKind::Zip,
        }),
        (OsFamily::Linux, "x86_64", true) => Ok(PortableBinaryAsset {
            tag: LLAMA_CPP_RELEASE_TAG,
            asset_name: "llama-b12919-bin-ubuntu-vulkan-x64.tar.gz",
            sha256: "93cc24f1b2f3824bf829071eb673e36af6e4fdd5e3c27026a7250ba2da27aff5",
            archive_kind: ArchiveKind::TarGz,
        }),
        (OsFamily::Linux, "x86_64", false) => Ok(PortableBinaryAsset {
            tag: LLAMA_CPP_RELEASE_TAG,
            asset_name: "llama-b12919-bin-ubuntu-x64.tar.gz",
            sha256: "960e7e8d38f19e193ea9c6464cb3ed0145371c8f31e3d0a9ec9c0092a5d2c152",
            archive_kind: ArchiveKind::TarGz,
        }),
        (OsFamily::Linux, "aarch64", true) => Ok(PortableBinaryAsset {
            tag: LLAMA_CPP_RELEASE_TAG,
            asset_name: "llama-b12919-bin-ubuntu-vulkan-arm64.tar.gz",
            sha256: "ec2359aab759f7ecb1814df7671c5780810be67d9933084a379725eb936d51da",
            archive_kind: ArchiveKind::TarGz,
        }),
        (OsFamily::Linux, "aarch64", false) => Ok(PortableBinaryAsset {
            tag: LLAMA_CPP_RELEASE_TAG,
            asset_name: "llama-b12919-bin-ubuntu-arm64.tar.gz",
            sha256: "0df13eb94bec2453192c746bbf76905c5afb32250e51a51afaf6b53472cfa5da",
            archive_kind: ArchiveKind::TarGz,
        }),
        _ => unreachable!(),
    }
}

#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct SystemProxyEnv {
    pub http_proxy: Option<String>,
    pub https_proxy: Option<String>,
    pub all_proxy: Option<String>,
}

fn format_proxy_url(scheme: &str, host: &str, port: &str) -> String {
    let formatted_host = if host.contains(':') && !host.starts_with('[') {
        format!("[{host}]")
    } else {
        host.to_string()
    };
    format!("{scheme}://{formatted_host}:{port}")
}

pub fn parse_macos_scutil_proxy(raw: &str) -> SystemProxyEnv {
    let mut http_enable = false;
    let mut http_host = String::new();
    let mut http_port = String::new();
    let mut https_enable = false;
    let mut https_host = String::new();
    let mut https_port = String::new();
    let mut socks_enable = false;
    let mut socks_host = String::new();
    let mut socks_port = String::new();

    for line in raw.lines() {
        let Some((k, v)) = line.split_once(':') else {
            continue;
        };
        let key = k.trim();
        let val = v.trim();
        match key {
            "HTTPEnable" => http_enable = val == "1",
            "HTTPProxy" => http_host = val.to_string(),
            "HTTPPort" => http_port = val.to_string(),
            "HTTPSEnable" => https_enable = val == "1",
            "HTTPSProxy" => https_host = val.to_string(),
            "HTTPSPort" => https_port = val.to_string(),
            "SOCKSEnable" => socks_enable = val == "1",
            "SOCKSProxy" => socks_host = val.to_string(),
            "SOCKSPort" => socks_port = val.to_string(),
            _ => {}
        }
    }

    let http_proxy = (http_enable && !http_host.is_empty() && !http_port.is_empty())
        .then(|| format_proxy_url("http", &http_host, &http_port));
    let https_proxy = (https_enable && !https_host.is_empty() && !https_port.is_empty())
        .then(|| format_proxy_url("http", &https_host, &https_port));
    let all_proxy = (socks_enable
        && !socks_host.is_empty()
        && !socks_port.is_empty()
        && (http_proxy.is_none() || https_proxy.is_none()))
    .then(|| format_proxy_url("socks5h", &socks_host, &socks_port));

    SystemProxyEnv {
        http_proxy,
        https_proxy,
        all_proxy,
    }
}

#[cfg(any(target_os = "windows", test))]
fn normalize_proxy_url(raw: &str, default_scheme: &str) -> Option<String> {
    let trimmed = raw.trim().trim_end_matches('/');
    if trimmed.is_empty() {
        return None;
    }
    if trimmed.contains("://") {
        if default_scheme == "socks5h" {
            if let Some(rest) = trimmed.strip_prefix("socks5://") {
                return Some(format!("socks5h://{rest}"));
            }
            if let Some(rest) = trimmed.strip_prefix("socks://") {
                return Some(format!("socks5h://{rest}"));
            }
        }
        Some(trimmed.to_string())
    } else if !trimmed.starts_with('[') && trimmed.matches(':').count() > 1 {
        if let Some((host, port)) = trimmed.rsplit_once(':') {
            Some(format!("{default_scheme}://[{host}]:{port}"))
        } else {
            Some(format!("{default_scheme}://{trimmed}"))
        }
    } else {
        Some(format!("{default_scheme}://{trimmed}"))
    }
}

#[cfg(any(target_os = "windows", test))]
pub fn parse_windows_proxy_server(raw: &str) -> SystemProxyEnv {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return SystemProxyEnv::default();
    }
    if !trimmed.contains('=') {
        let url = normalize_proxy_url(trimmed, "http");
        return SystemProxyEnv {
            http_proxy: url.clone(),
            https_proxy: url,
            all_proxy: None,
        };
    }

    let mut env = SystemProxyEnv::default();
    for entry in trimmed.split(';') {
        let Some((scheme, target)) = entry.split_once('=') else {
            continue;
        };
        let key = scheme.trim().to_ascii_lowercase();
        match key.as_str() {
            "http" => env.http_proxy = normalize_proxy_url(target, "http"),
            "https" => env.https_proxy = normalize_proxy_url(target, "http"),
            "socks" | "socks5" => env.all_proxy = normalize_proxy_url(target, "socks5h"),
            _ => {}
        }
    }
    if env.https_proxy.is_none() {
        env.https_proxy = env.http_proxy.clone();
    }
    if env.http_proxy.is_some() && env.https_proxy.is_some() {
        env.all_proxy = None;
    }
    env
}

pub fn detect_system_proxy_env() -> SystemProxyEnv {
    #[cfg(target_os = "macos")]
    {
        let Ok(output) = std::process::Command::new("scutil").arg("--proxy").output() else {
            return SystemProxyEnv::default();
        };
        if !output.status.success() {
            return SystemProxyEnv::default();
        }
        parse_macos_scutil_proxy(&String::from_utf8_lossy(&output.stdout))
    }
    #[cfg(target_os = "windows")]
    {
        let hkcu = winreg::RegKey::predef(winreg::enums::HKEY_CURRENT_USER);
        let Ok(key) =
            hkcu.open_subkey("Software\\Microsoft\\Windows\\CurrentVersion\\Internet Settings")
        else {
            return SystemProxyEnv::default();
        };
        let enabled: u32 = key.get_value("ProxyEnable").unwrap_or(0);
        if enabled != 1 {
            return SystemProxyEnv::default();
        }
        let server: String = key.get_value("ProxyServer").unwrap_or_default();
        parse_windows_proxy_server(&server)
    }
    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    {
        SystemProxyEnv::default()
    }
}

fn env_var_non_empty(key: &str) -> bool {
    std::env::var(key)
        .ok()
        .is_some_and(|v| !v.trim().is_empty())
}

fn non_self_proxy_url(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || crate::proxy::http_client::is_self_proxy_url(trimmed) {
        return None;
    }
    Some(trimmed.to_string())
}

fn non_empty_env_proxy(keys: &[&str]) -> Option<String> {
    keys.iter()
        .find_map(|key| std::env::var(key).ok().and_then(|v| non_self_proxy_url(&v)))
}

pub fn proxy_env_overrides() -> Vec<(&'static str, String)> {
    let has_env = |upper: &str, lower: &str| env_var_non_empty(upper) || env_var_non_empty(lower);
    let mut vars = Vec::new();
    let global_url =
        crate::proxy::http_client::get_current_proxy_url().and_then(|u| non_self_proxy_url(&u));

    if let Some(url) = global_url {
        let lower = url.to_ascii_lowercase();
        if lower.starts_with("socks") {
            if !has_env("ALL_PROXY", "all_proxy") {
                vars.push(("ALL_PROXY", url.clone()));
                vars.push(("all_proxy", url));
            }
        } else {
            if !has_env("HTTP_PROXY", "http_proxy") {
                vars.push(("HTTP_PROXY", url.clone()));
                vars.push(("http_proxy", url.clone()));
            }
            if !has_env("HTTPS_PROXY", "https_proxy") {
                vars.push(("HTTPS_PROXY", url.clone()));
                vars.push(("https_proxy", url));
            }
        }
    } else {
        let sys = detect_system_proxy_env();
        if let Some(url) = sys.http_proxy.and_then(|u| non_self_proxy_url(&u)) {
            if !has_env("HTTP_PROXY", "http_proxy") {
                vars.push(("HTTP_PROXY", url.clone()));
                vars.push(("http_proxy", url));
            }
        }
        if let Some(url) = sys.https_proxy.and_then(|u| non_self_proxy_url(&u)) {
            if !has_env("HTTPS_PROXY", "https_proxy") {
                vars.push(("HTTPS_PROXY", url.clone()));
                vars.push(("https_proxy", url));
            }
        }
        if let Some(url) = sys.all_proxy.and_then(|u| non_self_proxy_url(&u)) {
            if !has_env("ALL_PROXY", "all_proxy") {
                vars.push(("ALL_PROXY", url.clone()));
                vars.push(("all_proxy", url));
            }
        }
    }

    if !vars.is_empty() && !has_env("NO_PROXY", "no_proxy") {
        let no_proxy = "127.0.0.1,localhost,::1".to_string();
        vars.push(("NO_PROXY", no_proxy.clone()));
        vars.push(("no_proxy", no_proxy));
    }
    vars
}

fn finish_external_http_client(mut builder: reqwest::ClientBuilder) -> reqwest::Client {
    builder = builder.no_proxy();
    let no_proxy = reqwest::NoProxy::from_string("127.0.0.1,localhost,::1");
    if let Some(global_url) =
        crate::proxy::http_client::get_current_proxy_url().and_then(|u| non_self_proxy_url(&u))
    {
        if let Ok(p) = reqwest::Proxy::all(&global_url) {
            builder = builder.proxy(p.no_proxy(no_proxy));
        }
        return builder.build().unwrap_or_else(|_| reqwest::Client::new());
    }

    let env_https = non_empty_env_proxy(&["HTTPS_PROXY", "https_proxy"]);
    let env_http = non_empty_env_proxy(&["HTTP_PROXY", "http_proxy"]);
    let env_all = non_empty_env_proxy(&["ALL_PROXY", "all_proxy"]);
    if env_https.is_some() || env_http.is_some() || env_all.is_some() {
        if let Some(url) = env_https {
            if let Ok(p) = reqwest::Proxy::https(&url) {
                builder = builder.proxy(p.no_proxy(no_proxy.clone()));
            }
        }
        if let Some(url) = env_http {
            if let Ok(p) = reqwest::Proxy::http(&url) {
                builder = builder.proxy(p.no_proxy(no_proxy.clone()));
            }
        }
        if let Some(url) = env_all {
            if let Ok(p) = reqwest::Proxy::all(&url) {
                builder = builder.proxy(p.no_proxy(no_proxy));
            }
        }
        return builder.build().unwrap_or_else(|_| reqwest::Client::new());
    }

    let env_has_any_proxy = [
        "HTTPS_PROXY",
        "https_proxy",
        "HTTP_PROXY",
        "http_proxy",
        "ALL_PROXY",
        "all_proxy",
    ]
    .iter()
    .any(|k| env_var_non_empty(k));

    if !env_has_any_proxy {
        let sys = detect_system_proxy_env();
        if let Some(url) = sys.https_proxy.and_then(|u| non_self_proxy_url(&u)) {
            if let Ok(p) = reqwest::Proxy::https(&url) {
                builder = builder.proxy(p.no_proxy(no_proxy.clone()));
            }
        }
        if let Some(url) = sys.http_proxy.and_then(|u| non_self_proxy_url(&u)) {
            if let Ok(p) = reqwest::Proxy::http(&url) {
                builder = builder.proxy(p.no_proxy(no_proxy.clone()));
            }
        }
        if let Some(url) = sys.all_proxy.and_then(|u| non_self_proxy_url(&u)) {
            if let Ok(p) = reqwest::Proxy::all(&url) {
                builder = builder.proxy(p.no_proxy(no_proxy));
            }
        }
    }

    builder.build().unwrap_or_else(|_| reqwest::Client::new())
}

pub fn build_streaming_http_client() -> reqwest::Client {
    finish_external_http_client(
        reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(15))
            .read_timeout(Duration::from_secs(30)),
    )
}

pub fn build_metadata_http_client() -> reqwest::Client {
    finish_external_http_client(
        reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(10))
            .timeout(Duration::from_secs(15)),
    )
}

fn candidate_llama_cpp_bases(bases_override: Option<&[String]>) -> Vec<String> {
    if let Some(custom) = bases_override {
        let list: Vec<String> = custom
            .iter()
            .map(|s| s.trim().trim_end_matches('/').to_string())
            .filter(|s| !s.is_empty())
            .collect();
        if !list.is_empty() {
            return list;
        }
    }
    let mut bases = Vec::new();
    if let Ok(mirror) = std::env::var("CC_SWITCH_LLAMA_CPP_MIRROR_BASE") {
        let trimmed = mirror.trim().trim_end_matches('/').to_string();
        if !trimmed.is_empty() {
            bases.push(trimmed);
        }
    }
    bases.push(DEFAULT_LLAMA_CPP_RELEASE_BASE.to_string());
    for mirror in FALLBACK_LLAMA_CPP_MIRRORS {
        if !bases.iter().any(|b| b == mirror) {
            bases.push(mirror.to_string());
        }
    }
    bases
}

fn find_llama_server_recursive(dir: &Path) -> Option<PathBuf> {
    let expected = if cfg!(target_os = "windows") {
        "llama-server.exe"
    } else {
        "llama-server"
    };
    let entries = std::fs::read_dir(dir).ok()?;
    let mut subdirs = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_file()
            && path
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n == expected || n == "llama-server" || n == "llama-server.exe")
        {
            return Some(path);
        }
        if path.is_dir() {
            subdirs.push(path);
        }
    }
    for sub in subdirs {
        if let Some(found) = find_llama_server_recursive(&sub) {
            return Some(found);
        }
    }
    None
}

pub(crate) fn extract_zip_archive(archive_path: &Path, dest_dir: &Path) -> Result<(), AppError> {
    let file = std::fs::File::open(archive_path).map_err(|e| AppError::io(archive_path, e))?;
    let mut archive = zip::ZipArchive::new(file).map_err(|e| {
        AppError::Message(format!(
            "Invalid zip archive {}: {e}",
            archive_path.display()
        ))
    })?;

    for idx in 0..archive.len() {
        let mut entry = archive
            .by_index(idx)
            .map_err(|e| AppError::Message(format!("Failed reading zip entry {idx}: {e}")))?;
        if entry.is_symlink() {
            return Err(AppError::InvalidInput(format!(
                "Refusing symlink inside archive '{}'",
                entry.name()
            )));
        }
        let Some(rel_path) = entry.enclosed_name() else {
            return Err(AppError::InvalidInput(format!(
                "Refusing unsafe path inside archive '{}'",
                entry.name()
            )));
        };
        let out_path = dest_dir.join(rel_path);
        if entry.is_dir() {
            std::fs::create_dir_all(&out_path).map_err(|e| AppError::io(&out_path, e))?;
            continue;
        }
        if let Some(parent) = out_path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| AppError::io(parent, e))?;
        }
        let mut outfile =
            std::fs::File::create(&out_path).map_err(|e| AppError::io(&out_path, e))?;
        std::io::copy(&mut entry, &mut outfile).map_err(|e| AppError::io(&out_path, e))?;
        #[cfg(unix)]
        if let Some(mode) = entry.unix_mode() {
            use std::os::unix::fs::PermissionsExt;
            let _ =
                std::fs::set_permissions(&out_path, std::fs::Permissions::from_mode(mode & 0o777));
        }
    }
    Ok(())
}

fn validated_tar_rel_path(raw: &Path) -> Result<PathBuf, AppError> {
    if raw.is_absolute()
        || raw.components().any(|c| {
            matches!(
                c,
                Component::ParentDir | Component::RootDir | Component::Prefix(_)
            )
        })
    {
        return Err(AppError::InvalidInput(format!(
            "Refusing unsafe tar archive entry '{}'",
            raw.display()
        )));
    }
    Ok(raw.to_path_buf())
}

pub(crate) fn extract_tar_gz_archive_blocking(
    archive_path: &Path,
    dest_dir: &Path,
) -> Result<(), AppError> {
    let file = std::fs::File::open(archive_path).map_err(|e| AppError::io(archive_path, e))?;
    let decoder = flate2::read::GzDecoder::new(file);
    let mut archive = tar::Archive::new(decoder);
    let entries = archive.entries().map_err(|e| {
        AppError::Message(format!(
            "Failed reading tar.gz archive '{}': {e}",
            archive_path.display()
        ))
    })?;

    for entry_res in entries {
        let mut entry = entry_res.map_err(|e| {
            AppError::Message(format!(
                "Failed reading entry in tar.gz archive '{}': {e}",
                archive_path.display()
            ))
        })?;
        let entry_type = entry.header().entry_type();
        let entry_path = entry.path().map_err(|e| {
            AppError::Message(format!(
                "Invalid path in tar.gz archive '{}': {e}",
                archive_path.display()
            ))
        })?;
        let rel_path = validated_tar_rel_path(&entry_path)?;
        if entry_type.is_symlink() || entry_type.is_hard_link() {
            return Err(AppError::InvalidInput(format!(
                "Refusing link entry inside tar.gz archive '{}'",
                rel_path.display()
            )));
        }
        if entry_type.is_dir() {
            let out_dir = dest_dir.join(&rel_path);
            std::fs::create_dir_all(&out_dir).map_err(|e| AppError::io(&out_dir, e))?;
            continue;
        }
        if !entry_type.is_file() {
            continue;
        }
        let out_path = dest_dir.join(&rel_path);
        if let Some(parent) = out_path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| AppError::io(parent, e))?;
        }
        let mut outfile =
            std::fs::File::create(&out_path).map_err(|e| AppError::io(&out_path, e))?;
        std::io::copy(&mut entry, &mut outfile).map_err(|e| AppError::io(&out_path, e))?;
        #[cfg(unix)]
        if let Ok(mode) = entry.header().mode() {
            use std::os::unix::fs::PermissionsExt;
            let _ =
                std::fs::set_permissions(&out_path, std::fs::Permissions::from_mode(mode & 0o777));
        }
    }
    Ok(())
}

async fn extract_tar_gz_archive(archive_path: &Path, dest_dir: &Path) -> Result<(), AppError> {
    let ap = archive_path.to_path_buf();
    let dest = dest_dir.to_path_buf();
    tokio::task::spawn_blocking(move || extract_tar_gz_archive_blocking(&ap, &dest))
        .await
        .map_err(|e| AppError::Message(format!("Tar extract join failed: {e}")))?
}

pub(crate) async fn sha256_file_hex_cancellable<F>(
    path: &Path,
    expected_size: u64,
    cancel: &CancellationToken,
    mut on_progress: F,
) -> Result<String, AppError>
where
    F: FnMut(u64, u64),
{
    let mut file = tokio::fs::File::open(path)
        .await
        .map_err(|e| AppError::io(path, e))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0_u8; 256 * 1024];
    let mut hashed = 0_u64;
    let mut last_emit: Option<std::time::Instant> = None;
    loop {
        if cancel.is_cancelled() {
            return Err(AppError::Message("Deploy cancelled by user".to_string()));
        }
        let n = file
            .read(&mut buf)
            .await
            .map_err(|e| AppError::io(path, e))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        hashed = hashed.saturating_add(n as u64);
        let now = std::time::Instant::now();
        if last_emit
            .map(|t| now.duration_since(t) >= Duration::from_millis(250))
            .unwrap_or(true)
        {
            on_progress(hashed, expected_size);
            last_emit = Some(now);
        }
    }
    let digest = hasher.finalize();
    Ok(digest.iter().map(|b| format!("{b:02x}")).collect())
}

pub(crate) fn content_range_matches_offset(resp: &reqwest::Response, offset: u64) -> bool {
    resp.headers()
        .get(reqwest::header::CONTENT_RANGE)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|raw| raw.trim().starts_with(&format!("bytes {offset}-")))
}

async fn download_and_verify_asset_once<F>(
    client: &reqwest::Client,
    url: &str,
    archive_path: &Path,
    expected_sha256: &str,
    cancel: &CancellationToken,
    on_progress: &mut F,
) -> Result<(), AppError>
where
    F: FnMut(Option<f64>, &str),
{
    let offset = tokio::fs::metadata(archive_path)
        .await
        .map(|m| if m.is_file() { m.len() } else { 0 })
        .unwrap_or(0);

    let mut req = client.get(url);
    if offset > 0 {
        req = req.header(reqwest::header::RANGE, format!("bytes={offset}-"));
    }

    let mut resp = tokio::select! {
        _ = cancel.cancelled() => {
            return Err(AppError::Message("Deploy cancelled by user".to_string()));
        }
        res = req.send() => {
            res.map_err(|e| AppError::Message(format!("Failed downloading '{url}': {e}")))?
        }
    };

    if resp.status() == reqwest::StatusCode::RANGE_NOT_SATISFIABLE {
        if offset > 0 {
            let actual_hex = sha256_file_hex_cancellable(archive_path, offset, cancel, |_, _| {})
                .await
                .unwrap_or_default();
            if actual_hex.eq_ignore_ascii_case(expected_sha256) {
                return Ok(());
            }
            let _ = tokio::fs::remove_file(archive_path).await;
        }
        return Err(AppError::Message(format!(
            "Download returned HTTP 416 for '{url}'"
        )));
    }

    if !resp.status().is_success() {
        return Err(AppError::Message(format!(
            "Download returned HTTP {} for '{url}'",
            resp.status()
        )));
    }

    let is_partial = resp.status() == reqwest::StatusCode::PARTIAL_CONTENT;
    if is_partial && offset > 0 && !content_range_matches_offset(&resp, offset) {
        let _ = tokio::fs::remove_file(archive_path).await;
        return Err(AppError::Message(format!(
            "Download server returned mismatched Content-Range for offset {offset} on '{url}'; reset partial file"
        )));
    }
    let total = if is_partial {
        resp.content_length()
            .map(|len| offset.saturating_add(len))
            .unwrap_or(0)
    } else {
        resp.content_length().unwrap_or(0)
    };
    let mut file = if is_partial && offset > 0 {
        tokio::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(archive_path)
            .await
            .map_err(|e| AppError::io(archive_path, e))?
    } else {
        tokio::fs::File::create(archive_path)
            .await
            .map_err(|e| AppError::io(archive_path, e))?
    };
    let mut downloaded = if is_partial && offset > 0 { offset } else { 0 };
    let mut last_emit: Option<std::time::Instant> = None;
    let mut last_emitted_bytes: Option<u64> = None;

    loop {
        tokio::select! {
            _ = cancel.cancelled() => {
                return Err(AppError::Message("Deploy cancelled by user".to_string()));
            }
            chunk = resp.chunk() => {
                match chunk {
                    Ok(Some(bytes)) => {
                        file.write_all(&bytes).await.map_err(|e| AppError::io(archive_path, e))?;
                        downloaded = downloaded.saturating_add(bytes.len() as u64);
                        if total > 0 {
                            let now = std::time::Instant::now();
                            if downloaded >= total
                                || last_emit
                                    .map(|t| now.duration_since(t) >= Duration::from_millis(200))
                                    .unwrap_or(true)
                            {
                                let pct =
                                    (3.0 + ((downloaded as f64) / (total as f64)) * 12.0).min(15.0);
                                on_progress(Some(pct), "Downloading portable llama-server runtime");
                                last_emit = Some(now);
                                last_emitted_bytes = Some(downloaded);
                            }
                        }
                    }
                    Ok(None) => break,
                    Err(e) => {
                        return Err(AppError::Message(format!("Runtime download stream failed: {e}")));
                    }
                }
            }
        }
    }
    file.flush()
        .await
        .map_err(|e| AppError::io(archive_path, e))?;
    if total > 0 && last_emitted_bytes != Some(downloaded) {
        let pct = (3.0 + ((downloaded as f64) / (total as f64)) * 12.0).min(15.0);
        on_progress(Some(pct), "Downloading portable llama-server runtime");
    }

    let actual_hex =
        sha256_file_hex_cancellable(archive_path, downloaded, cancel, |_, _| {}).await?;
    if !actual_hex.eq_ignore_ascii_case(expected_sha256) {
        let _ = tokio::fs::remove_file(archive_path).await;
        return Err(AppError::Message(format!(
            "Checksum mismatch for portable runtime '{url}': expected {expected_sha256}, got {actual_hex}"
        )));
    }
    Ok(())
}

async fn download_and_verify_asset<F>(
    client: &reqwest::Client,
    url: &str,
    archive_path: &Path,
    expected_sha256: &str,
    cancel: &CancellationToken,
    on_progress: &mut F,
) -> Result<(), AppError>
where
    F: FnMut(Option<f64>, &str),
{
    let delays_ms = [500_u64, 1500];
    let mut last_err = None;
    for attempt in 0..=delays_ms.len() {
        match download_and_verify_asset_once(
            client,
            url,
            archive_path,
            expected_sha256,
            cancel,
            on_progress,
        )
        .await
        {
            Ok(()) => return Ok(()),
            Err(err) => {
                if cancel.is_cancelled() {
                    return Err(err);
                }
                last_err = Some(err);
                if attempt < delays_ms.len() {
                    tokio::select! {
                        _ = cancel.cancelled() => {
                            return Err(AppError::Message("Deploy cancelled by user".to_string()));
                        }
                        _ = tokio::time::sleep(Duration::from_millis(delays_ms[attempt])) => {}
                    }
                }
            }
        }
    }
    Err(last_err.unwrap_or_else(|| {
        AppError::Message(format!("Failed downloading portable runtime '{url}'"))
    }))
}

fn smoke_test_llama_server(exe_path: &Path) -> Result<(), AppError> {
    let mut cmd = std::process::Command::new(exe_path);
    cmd.arg("--version")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if let Some(parent) = exe_path.parent() {
        #[cfg(target_os = "linux")]
        {
            let existing = std::env::var("LD_LIBRARY_PATH").unwrap_or_default();
            let joined = if existing.trim().is_empty() {
                parent.to_string_lossy().to_string()
            } else {
                format!("{}:{existing}", parent.display())
            };
            cmd.env("LD_LIBRARY_PATH", joined);
        }
        let _ = parent;
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x08000000);
    }
    let out = cmd
        .output()
        .map_err(|e| AppError::Message(format!("Failed executing llama-server smoke test: {e}")))?;
    if !out.status.success() {
        #[cfg(windows)]
        if out.status.code() == Some(-1073741515_i32) {
            let arch_label = if cfg!(target_arch = "aarch64") {
                "ARM64"
            } else {
                "x64"
            };
            return Err(AppError::Message(format!(
                "llama-server failed to start due to missing DLL dependencies (0xC0000135); install Microsoft Visual C++ Redistributable ({arch_label}) or Vulkan Runtime"
            )));
        }
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(AppError::Message(format!(
            "llama-server smoke test failed ({}): {}",
            out.status,
            truncate_tail_utf8(stderr.trim(), 300)
        )));
    }
    Ok(())
}

pub async fn ensure_portable_llama_server<F>(
    os: OsFamily,
    arch: &str,
    has_gpu: bool,
    bases_override: Option<&[String]>,
    cancel: &CancellationToken,
    mut on_progress: F,
) -> Result<PathBuf, AppError>
where
    F: FnMut(Option<f64>, &str),
{
    if cancel.is_cancelled() {
        return Err(AppError::Message("Deploy cancelled by user".to_string()));
    }
    let _lock = LLAMA_INSTALL_LOCK
        .get_or_init(|| tokio::sync::Mutex::new(()))
        .lock()
        .await;
    if bases_override.is_none() {
        if let Some(existing) = managed_llama_server_path() {
            return Ok(existing);
        }
    }

    let install_dir = managed_llama_cpp_dir();
    if let Some(parent) = install_dir.parent() {
        tokio::fs::create_dir_all(parent)
            .await
            .map_err(|e| AppError::io(parent, e))?;
    }

    let gpu_candidates: Vec<bool> = if has_gpu && os != OsFamily::Macos {
        vec![true, false]
    } else {
        vec![has_gpu]
    };

    let client = build_streaming_http_client();
    let bases = candidate_llama_cpp_bases(bases_override);
    let mut last_variant_err = None;

    for attempt_gpu in gpu_candidates {
        let asset = select_llama_cpp_asset(os, arch, attempt_gpu)?;
        let variant_name = match (os, attempt_gpu) {
            (OsFamily::Macos, true) => "metal",
            (OsFamily::Macos, false) => "cpu",
            (_, true) => "vulkan",
            (_, false) => "cpu",
        };
        let staging_dir = install_dir.with_file_name(format!(
            "{LLAMA_CPP_RELEASE_TAG}.staging.{}",
            uuid::Uuid::new_v4().simple()
        ));
        tokio::fs::create_dir_all(&staging_dir)
            .await
            .map_err(|e| AppError::io(&staging_dir, e))?;

        let archive_path = staging_dir.join(format!("{}.part", asset.asset_name));
        on_progress(Some(3.0), "Downloading portable llama-server runtime");

        let mut last_err = None;
        let mut downloaded_ok = false;
        for base in &bases {
            let url = format!("{base}/{}", asset.asset_name);
            match download_and_verify_asset(
                &client,
                &url,
                &archive_path,
                asset.sha256,
                cancel,
                &mut on_progress,
            )
            .await
            {
                Ok(()) => {
                    downloaded_ok = true;
                    break;
                }
                Err(err) => {
                    if cancel.is_cancelled() {
                        let _ = tokio::fs::remove_dir_all(&staging_dir).await;
                        return Err(err);
                    }
                    last_err = Some(err);
                }
            }
        }
        if !downloaded_ok {
            let _ = tokio::fs::remove_dir_all(&staging_dir).await;
            last_variant_err = Some(last_err.unwrap_or_else(|| {
                AppError::Message("Failed to download portable llama-server archive".to_string())
            }));
            continue;
        }

        on_progress(Some(16.0), "Extracting portable llama-server runtime");
        let extract_res = match asset.archive_kind {
            ArchiveKind::Zip => {
                let ap = archive_path.clone();
                let dest = staging_dir.clone();
                tokio::task::spawn_blocking(move || extract_zip_archive(&ap, &dest))
                    .await
                    .map_err(|e| AppError::Message(format!("Zip extract join failed: {e}")))?
            }
            ArchiveKind::TarGz => extract_tar_gz_archive(&archive_path, &staging_dir).await,
        };
        if let Err(err) = extract_res {
            let _ = tokio::fs::remove_dir_all(&staging_dir).await;
            last_variant_err = Some(err);
            continue;
        }
        let _ = tokio::fs::remove_file(&archive_path).await;

        let Some(staged_exe) = find_llama_server_recursive(&staging_dir) else {
            let _ = tokio::fs::remove_dir_all(&staging_dir).await;
            last_variant_err = Some(AppError::Message(format!(
                "Portable runtime archive '{}' did not contain llama-server",
                asset.asset_name
            )));
            continue;
        };

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(&staged_exe, std::fs::Permissions::from_mode(0o755));
        }
        #[cfg(target_os = "macos")]
        {
            let _ = tokio::process::Command::new("xattr")
                .args(["-dr", "com.apple.quarantine"])
                .arg(&staging_dir)
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status()
                .await;
        }

        let staged_check = staged_exe.clone();
        let smoke_res = tokio::task::spawn_blocking(move || smoke_test_llama_server(&staged_check))
            .await
            .map_err(|e| AppError::Message(format!("Smoke test task failed: {e}")))?;
        if let Err(err) = smoke_res {
            log::warn!("[local_models] llama-server {variant_name} smoke check failed: {err}");
            let _ = tokio::fs::remove_dir_all(&staging_dir).await;
            if err.to_string().contains("0xC0000135") && !attempt_gpu {
                return Err(err);
            }
            last_variant_err = Some(err);
            continue;
        }

        let rel_str = staged_exe
            .strip_prefix(&staging_dir)
            .map_err(|e| AppError::Message(format!("Invalid extracted runtime path: {e}")))?
            .to_string_lossy()
            .to_string();

        if install_dir.exists() {
            let mut removed = false;
            for _ in 0..5 {
                if tokio::fs::remove_dir_all(&install_dir).await.is_ok() {
                    removed = true;
                    break;
                }
                tokio::time::sleep(Duration::from_millis(150)).await;
            }
            if !removed && install_dir.exists() {
                let _ = tokio::fs::remove_dir_all(&staging_dir).await;
                return Err(AppError::Message(format!(
                    "Existing runtime directory '{}' is locked by another process",
                    install_dir.display()
                )));
            }
        }
        let rename_delays_ms = [150_u64, 300, 500, 800, 1200];
        let mut rename_err = None;
        for attempt in 0..=rename_delays_ms.len() {
            match tokio::fs::rename(&staging_dir, &install_dir).await {
                Ok(()) => {
                    rename_err = None;
                    break;
                }
                Err(err) => {
                    rename_err = Some(err);
                    if attempt < rename_delays_ms.len() {
                        tokio::time::sleep(Duration::from_millis(rename_delays_ms[attempt])).await;
                    }
                }
            }
        }
        if let Some(err) = rename_err {
            let _ = std::fs::remove_dir_all(&staging_dir);
            return Err(AppError::io(&install_dir, err));
        }

        let exe_path = install_dir.join(&rel_str);
        atomic_write_json(
            &install_dir.join(".verified.json"),
            &VerifiedRuntimeManifest {
                tag: asset.tag.to_string(),
                asset: asset.asset_name.to_string(),
                sha256: asset.sha256.to_string(),
                exe_rel_path: rel_str,
                variant: Some(variant_name.to_string()),
            },
        )?;

        return Ok(exe_path);
    }

    Err(last_variant_err.unwrap_or_else(|| {
        AppError::Message("Failed to install and verify portable llama-server runtime".to_string())
    }))
}

async fn ensure_ollama_daemon_running<F>(
    executable_path: Option<&str>,
    cancel: &CancellationToken,
    on_progress: &mut F,
) -> Result<(), AppError>
where
    F: FnMut(Option<f64>, &str),
{
    let client = build_no_proxy_client(Duration::from_secs(2));
    if let Ok(resp) = client.get(OLLAMA_TAGS_URL).send().await {
        if resp.status().is_success() {
            return Ok(());
        }
    }

    if cancel.is_cancelled() {
        return Err(AppError::Message("Deploy cancelled by user".to_string()));
    }

    on_progress(Some(4.0), "Starting Ollama daemon");

    let logs_dir = get_app_config_dir().join("local-models").join("logs");
    std::fs::create_dir_all(&logs_dir).map_err(|e| AppError::io(&logs_dir, e))?;
    let log_path = logs_dir.join("ollama.log");
    let stdout_file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&log_path)
        .map_err(|e| AppError::io(&log_path, e))?;
    let stderr_file = stdout_file
        .try_clone()
        .map_err(|e| AppError::io(&log_path, e))?;

    let bin = executable_path.unwrap_or("ollama");
    let mut cmd = std::process::Command::new(bin);
    for (k, v) in proxy_env_overrides() {
        cmd.env(k, v);
    }
    cmd.arg("serve")
        .stdin(Stdio::null())
        .stdout(Stdio::from(stdout_file))
        .stderr(Stdio::from(stderr_file));

    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x08000000 | 0x00000200);
    }

    let mut child = cmd
        .spawn()
        .map_err(|e| AppError::Message(format!("Failed to spawn '{bin} serve': {e}")))?;

    for _ in 0..60 {
        if cancel.is_cancelled() {
            let _ = child.kill();
            let _ = child.wait();
            return Err(AppError::Message("Deploy cancelled by user".to_string()));
        }
        if let Ok(Some(status)) = child.try_wait() {
            let log_tail = std::fs::read_to_string(&log_path)
                .map(|s| truncate_tail_utf8(s.trim(), 600))
                .unwrap_or_default();
            return Err(AppError::Message(if log_tail.is_empty() {
                format!("Ollama daemon exited immediately with status {status}")
            } else {
                format!("Ollama daemon exited immediately ({status}): {log_tail}")
            }));
        }
        if let Ok(resp) = client.get(OLLAMA_TAGS_URL).send().await {
            if resp.status().is_success() {
                #[cfg(unix)]
                std::thread::spawn(move || {
                    let _ = child.wait();
                });
                return Ok(());
            }
        }
        tokio::select! {
            _ = cancel.cancelled() => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(AppError::Message("Deploy cancelled by user".to_string()));
            }
            _ = tokio::time::sleep(Duration::from_millis(500)) => {}
        }
    }

    let _ = child.kill();
    let _ = child.wait();
    Err(AppError::Message(format!(
        "Ollama daemon did not become ready within 30s (logs: {})",
        log_path.display()
    )))
}

pub async fn ensure_local_engine_ready<F>(
    engine: LocalEngine,
    cancel: &CancellationToken,
    mut on_progress: F,
) -> Result<EngineAvailabilityDto, AppError>
where
    F: FnMut(Option<f64>, &str),
{
    if cancel.is_cancelled() {
        return Err(AppError::Message("Deploy cancelled by user".to_string()));
    }

    match engine {
        LocalEngine::LlamaCpp => {
            let exe = if let Some(existing) = managed_llama_server_path() {
                existing
            } else {
                let has_gpu = tokio::task::spawn_blocking(local_has_gpu_accel)
                    .await
                    .unwrap_or(false);
                ensure_portable_llama_server(
                    current_os_family(),
                    std::env::consts::ARCH,
                    has_gpu,
                    None,
                    cancel,
                    &mut on_progress,
                )
                .await?
            };
            Ok(EngineAvailabilityDto {
                engine: LocalEngine::LlamaCpp,
                installed: true,
                running: false,
                version: Some(LLAMA_CPP_RELEASE_TAG.to_string()),
                executable_path: Some(exe.to_string_lossy().to_string()),
            })
        }
        LocalEngine::Ollama => {
            let mut avail = detect_local_engine(LocalEngine::Ollama);
            if !avail.installed {
                return Err(AppError::Message(
                    "Ollama was not found on this machine. Install Ollama from https://ollama.com/download or choose the built-in llama.cpp recipe."
                        .to_string(),
                ));
            }
            ensure_ollama_daemon_running(avail.executable_path.as_deref(), cancel, &mut on_progress)
                .await?;
            avail.running = true;
            Ok(avail)
        }
        LocalEngine::Mlx => {
            let avail = detect_local_engine(LocalEngine::Mlx);
            if !avail.installed {
                return Err(AppError::Message(
                    "mlx_lm.server was not found on this machine. Use the built-in llama.cpp recipe or install mlx-lm externally."
                        .to_string(),
                ));
            }
            Ok(avail)
        }
        LocalEngine::LmStudio => Err(AppError::InvalidInput(
            "LM Studio is external discovery only; launch LM Studio separately or use the built-in llama.cpp recipe."
                .to_string(),
        )),
        LocalEngine::Vllm | LocalEngine::Sglang => Err(AppError::InvalidInput(format!(
            "{} deploys over SSH to remote Linux NVIDIA GPU hosts rather than local desktop auto-install",
            engine.as_str()
        ))),
    }
}
