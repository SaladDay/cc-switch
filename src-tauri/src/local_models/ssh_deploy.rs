use std::process::Stdio;
use std::time::Duration;

use process_wrap::tokio::{KillOnDrop, TokioChildWrapper, TokioCommandWrap};
use tokio::io::{AsyncBufReadExt, AsyncReadExt};

use crate::error::AppError;

use super::catalog::CatalogLaunchTemplate;
use super::domain::SourceId;
use super::engine_installer::truncate_tail_utf8;
use super::hardware::{classify_ssh_error, parse_ssh_target};
use super::types::LocalEngine;
use super::CancellationToken;

pub const MANAGED_LABEL: &str = "ccs.managed=true";
pub const DEFAULT_SGLANG_IMAGE: &str = "lmsysorg/sglang:v0.5.9";
pub const DEFAULT_VLLM_IMAGE: &str = "vllm/vllm-openai:v0.11.0";
pub const SGLANG_CONTAINER_PORT: u16 = 30000;
pub const VLLM_CONTAINER_PORT: u16 = 8000;

#[derive(Debug, Clone)]
pub struct RemoteDockerLaunchSpec {
    pub source_id: String,
    pub engine: LocalEngine,
    pub model_repo: String,
    pub container_name: String,
    pub remote_port: Option<u16>,
    pub context_tokens: u32,
    pub native_max_tokens: Option<u32>,
    pub extension_method: Option<String>,
    pub gpu_indices: Vec<u32>,
    pub gpu_uuids: Vec<String>,
    pub hf_cache_host_dir: Option<String>,
    pub remote_uid_gid: Option<(u32, u32)>,
    pub hf_endpoint: Option<String>,
    pub http_proxy: Option<String>,
    pub hf_token: Option<String>,
    pub registry_mirror: Option<String>,
    pub gpu_memory_utilization: Option<f64>,
    pub launch_template: Option<CatalogLaunchTemplate>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RemoteLaunchResult {
    pub container_name: String,
    pub remote_port: u16,
    pub gpu_indices: Vec<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RemoteContainerInfo {
    pub name: String,
    pub state: String,
    pub running: bool,
    pub source_id: Option<String>,
    pub remote_port: Option<u16>,
}

pub fn container_name_for_source(source_id: &str) -> String {
    let raw = source_id.strip_prefix("ccs-local:").unwrap_or(source_id);
    let mut slug = String::with_capacity(raw.len() + 4);
    let mut prev_dash = false;
    for ch in raw.chars() {
        let mapped = if ch.is_ascii_alphanumeric() || matches!(ch, '_' | '.') {
            prev_dash = false;
            ch.to_ascii_lowercase()
        } else {
            if prev_dash || slug.is_empty() {
                continue;
            }
            prev_dash = true;
            '-'
        };
        slug.push(mapped);
        if slug.len() >= 59 {
            break;
        }
    }
    while slug.ends_with('-') {
        slug.pop();
    }
    if slug.is_empty() {
        slug.push_str("model");
    }
    format!("ccs-{slug}")
}

pub fn validate_container_name(raw: &str) -> Result<&str, AppError> {
    let name = raw.trim();
    if !name.starts_with("ccs-")
        || name.len() > 64
        || !name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
    {
        return Err(AppError::InvalidInput(format!(
            "Invalid managed container name: {raw}"
        )));
    }
    Ok(name)
}

pub fn shell_quote(arg: &str) -> String {
    format!("'{}'", arg.replace('\'', "'\"'\"'"))
}

pub fn build_ssh_remote_command(args: &[String]) -> String {
    let inner = args
        .iter()
        .map(|a| shell_quote(a))
        .collect::<Vec<_>>()
        .join(" ");
    format!("sh -c {}", shell_quote(&inner))
}

pub fn redact_sensitive_text(text: &str, secrets: &[Option<&str>]) -> String {
    let mut out = text.to_string();
    for secret in secrets.iter().flatten() {
        let clean = secret.trim();
        if clean.len() >= 4 {
            out = out.replace(clean, "[REDACTED]");
        }
    }
    out
}

pub fn resolve_docker_image(
    engine: LocalEngine,
    launch_template: Option<&CatalogLaunchTemplate>,
    registry_mirror: Option<&str>,
) -> String {
    let default_image = match engine {
        LocalEngine::Sglang => DEFAULT_SGLANG_IMAGE,
        LocalEngine::Vllm => DEFAULT_VLLM_IMAGE,
        _ => DEFAULT_VLLM_IMAGE,
    };
    let image = launch_template
        .and_then(|t| t.docker_image.as_deref())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(default_image);

    let Some(mirror_raw) = registry_mirror
        .map(str::trim)
        .filter(|s| !s.is_empty() && !s.chars().any(|c| c.is_control() || c.is_whitespace()))
    else {
        return image.to_string();
    };
    let mirror = mirror_raw
        .trim_start_matches("https://")
        .trim_start_matches("http://")
        .trim_end_matches('/');
    if mirror.is_empty() {
        return image.to_string();
    }
    let first_seg = image.split('/').next().unwrap_or("");
    let already_qualified = first_seg.contains('.') || first_seg.contains(':');
    if already_qualified {
        image.to_string()
    } else {
        format!("{mirror}/{image}")
    }
}

pub fn container_port_for_engine(engine: LocalEngine) -> Result<u16, AppError> {
    match engine {
        LocalEngine::Sglang => Ok(SGLANG_CONTAINER_PORT),
        LocalEngine::Vllm => Ok(VLLM_CONTAINER_PORT),
        other => Err(AppError::InvalidInput(format!(
            "Remote Docker GPU deployment only supports sglang or vllm; got '{}'",
            other.as_str()
        ))),
    }
}

fn clean_safe_value(raw: Option<&str>) -> Option<&str> {
    raw.map(str::trim)
        .filter(|s| !s.is_empty() && !s.chars().any(|c| c.is_control()))
}

pub fn build_docker_run_args(spec: &RemoteDockerLaunchSpec) -> Result<Vec<String>, AppError> {
    let container_name = validate_container_name(&spec.container_name)?;
    let source_id =
        SourceId::parse(&spec.source_id).map_err(|e| AppError::InvalidInput(e.to_string()))?;
    let model_repo = spec.model_repo.trim();
    if model_repo.is_empty()
        || model_repo
            .chars()
            .any(|c| c.is_control() || c.is_whitespace())
    {
        return Err(AppError::InvalidInput(format!(
            "Invalid model repository identifier: {}",
            spec.model_repo
        )));
    }
    if spec.gpu_indices.is_empty() {
        return Err(AppError::InvalidInput(
            "At least one GPU index is required for remote Docker launch".to_string(),
        ));
    }
    if let Some(port) = spec.remote_port {
        if port == 0 {
            return Err(AppError::InvalidInput(
                "Remote loopback port must be non-zero".to_string(),
            ));
        }
    }

    let container_port = container_port_for_engine(spec.engine)?;
    let valid_uuids: Vec<&str> = spec
        .gpu_uuids
        .iter()
        .map(String::as_str)
        .map(str::trim)
        .filter(|u| !u.is_empty() && !u.chars().any(|c| c.is_control() || c.is_whitespace()))
        .collect();
    let gpu_selector = if valid_uuids.len() == spec.gpu_indices.len() && !valid_uuids.is_empty() {
        valid_uuids.join(",")
    } else {
        spec.gpu_indices
            .iter()
            .map(|i| i.to_string())
            .collect::<Vec<_>>()
            .join(",")
    };
    let tp = spec.gpu_indices.len();
    let publish_binding = match spec.remote_port {
        Some(port) => format!("127.0.0.1:{port}:{container_port}"),
        None => format!("127.0.0.1::{container_port}"),
    };

    let mut args = vec![
        "docker".to_string(),
        "run".to_string(),
        "-d".to_string(),
        "--name".to_string(),
        container_name.to_string(),
        "--label".to_string(),
        MANAGED_LABEL.to_string(),
        "--label".to_string(),
        format!("ccs.source_id={}", source_id.as_str()),
        "--gpus".to_string(),
        format!("\"device={gpu_selector}\""),
        "-p".to_string(),
        publish_binding,
    ];

    if tp > 1 {
        args.push("--ipc=host".to_string());
        args.push("--shm-size=16g".to_string());
    } else {
        args.push("--ipc=private".to_string());
        args.push("--shm-size=8g".to_string());
    }

    let non_root_uid_gid = spec.remote_uid_gid.filter(|(uid, _)| *uid != 0);
    if let Some((uid, gid)) = non_root_uid_gid {
        args.extend([
            "-u".to_string(),
            format!("{uid}:{gid}"),
            "-e".to_string(),
            "HOME=/tmp".to_string(),
            "-e".to_string(),
            "USER=ccs".to_string(),
            "-e".to_string(),
            "LOGNAME=ccs".to_string(),
            "-e".to_string(),
            "XDG_CACHE_HOME=/tmp/xdg".to_string(),
            "-e".to_string(),
            "TRITON_CACHE_DIR=/tmp/triton".to_string(),
            "-e".to_string(),
            "TORCHINDUCTOR_CACHE_DIR=/tmp/inductor".to_string(),
            "-e".to_string(),
            "FLASHINFER_WORKSPACE_BASE=/tmp/flashinfer".to_string(),
            "-e".to_string(),
            "VLLM_CACHE_ROOT=/tmp/vllm".to_string(),
            "-e".to_string(),
            "NUMBA_CACHE_DIR=/tmp/numba".to_string(),
        ]);
    }

    if let Some(cache_dir) = clean_safe_value(spec.hf_cache_host_dir.as_deref()) {
        if non_root_uid_gid.is_some() {
            args.extend([
                "-v".to_string(),
                format!("{cache_dir}:/cache/hf"),
                "-e".to_string(),
                "HF_HOME=/cache/hf".to_string(),
                "-e".to_string(),
                "HUGGINGFACE_HUB_CACHE=/cache/hf/hub".to_string(),
            ]);
        } else {
            args.extend([
                "-v".to_string(),
                format!("{cache_dir}:/root/.cache/huggingface"),
            ]);
        }
    } else if non_root_uid_gid.is_some() {
        args.extend([
            "-e".to_string(),
            "HF_HOME=/tmp/hf".to_string(),
            "-e".to_string(),
            "HUGGINGFACE_HUB_CACHE=/tmp/hf/hub".to_string(),
        ]);
    }

    if let Some(hf_ep) = clean_safe_value(spec.hf_endpoint.as_deref()) {
        args.push("-e".to_string());
        args.push(format!("HF_ENDPOINT={hf_ep}"));
    }
    if let Some(proxy) = clean_safe_value(spec.http_proxy.as_deref())
        .filter(|url| !crate::proxy::http_client::is_loopback_url(url))
    {
        args.extend([
            "-e".to_string(),
            format!("HTTP_PROXY={proxy}"),
            "-e".to_string(),
            format!("HTTPS_PROXY={proxy}"),
            "-e".to_string(),
            "NO_PROXY=127.0.0.1,localhost".to_string(),
        ]);
    }
    if let Some(token) = clean_safe_value(spec.hf_token.as_deref()) {
        args.push("-e".to_string());
        args.push(format!("HF_TOKEN={token}"));
    }

    let yarn_override = spec.native_max_tokens.and_then(|orig| {
        if orig > 0
            && spec.context_tokens > orig
            && spec
                .extension_method
                .as_deref()
                .is_some_and(|m| m.eq_ignore_ascii_case("yarn"))
        {
            let factor = ((spec.context_tokens as f64) / (orig as f64))
                .ceil()
                .max(2.0);
            Some((orig, factor))
        } else {
            None
        }
    });
    if spec.engine == LocalEngine::Vllm && yarn_override.is_some() {
        args.push("-e".to_string());
        args.push("VLLM_ALLOW_LONG_MAX_MODEL_LEN=1".to_string());
    }

    let image = resolve_docker_image(
        spec.engine,
        spec.launch_template.as_ref(),
        spec.registry_mirror.as_deref(),
    );
    args.push(image);

    if let Some(lt) = &spec.launch_template {
        if !lt.supported_tp_degrees.is_empty() && !lt.supported_tp_degrees.contains(&(tp as u32)) {
            log::warn!(
                "Launching {} with tp={tp}, outside catalog supported_tp_degrees {:?}",
                spec.model_repo,
                lt.supported_tp_degrees
            );
        }
    }

    let mem_fraction = spec.gpu_memory_utilization.map(|v| v.clamp(0.20, 0.90));
    match spec.engine {
        LocalEngine::Sglang => {
            args.extend([
                "python3".to_string(),
                "-m".to_string(),
                "sglang.launch_server".to_string(),
                "--model-path".to_string(),
                model_repo.to_string(),
                "--host".to_string(),
                "0.0.0.0".to_string(),
                "--port".to_string(),
                container_port.to_string(),
                "--context-length".to_string(),
                spec.context_tokens.to_string(),
            ]);
            if let Some(frac) = mem_fraction {
                args.push("--mem-fraction-static".to_string());
                args.push(format!("{frac:.2}"));
            }
            if tp > 1 {
                args.push("--tp".to_string());
                args.push(tp.to_string());
            }
            if let Some((orig, factor)) = yarn_override {
                let has_override = spec.launch_template.as_ref().is_some_and(|lt| {
                    lt.extra_args
                        .iter()
                        .any(|a| a.trim() == "--json-model-override-args")
                });
                if !has_override {
                    args.push("--json-model-override-args".to_string());
                    args.push(
                        serde_json::json!({
                            "rope_scaling": {
                                "rope_type": "yarn",
                                "factor": factor,
                                "original_max_position_embeddings": orig
                            }
                        })
                        .to_string(),
                    );
                }
            }
            if let Some(lt) = &spec.launch_template {
                if let Some(parser) = clean_safe_value(lt.tool_call_parser.as_deref()) {
                    args.push("--tool-call-parser".to_string());
                    args.push(parser.to_string());
                }
                if let Some(r_parser) = clean_safe_value(lt.reasoning_parser.as_deref()) {
                    args.push("--reasoning-parser".to_string());
                    args.push(r_parser.to_string());
                }
                for extra in &lt.extra_args {
                    let trimmed = extra.trim();
                    if !trimmed.is_empty() {
                        args.push(trimmed.to_string());
                    }
                }
            }
        }
        LocalEngine::Vllm => {
            args.extend([
                "--model".to_string(),
                model_repo.to_string(),
                "--host".to_string(),
                "0.0.0.0".to_string(),
                "--port".to_string(),
                container_port.to_string(),
                "--max-model-len".to_string(),
                spec.context_tokens.to_string(),
            ]);
            if let Some(util) = mem_fraction {
                args.push("--gpu-memory-utilization".to_string());
                args.push(format!("{util:.2}"));
            }
            if tp > 1 {
                args.push("--tensor-parallel-size".to_string());
                args.push(tp.to_string());
            }
            if let Some((orig, factor)) = yarn_override {
                let has_rope = spec
                    .launch_template
                    .as_ref()
                    .is_some_and(|lt| lt.extra_args.iter().any(|a| a.trim() == "--rope-scaling"));
                if !has_rope {
                    args.push("--rope-scaling".to_string());
                    args.push(
                        serde_json::json!({
                            "rope_type": "yarn",
                            "factor": factor,
                            "original_max_position_embeddings": orig
                        })
                        .to_string(),
                    );
                }
            }
            if let Some(lt) = &spec.launch_template {
                if let Some(parser) = clean_safe_value(lt.tool_call_parser.as_deref()) {
                    if !lt
                        .extra_args
                        .iter()
                        .any(|a| a.trim() == "--enable-auto-tool-choice")
                    {
                        args.push("--enable-auto-tool-choice".to_string());
                    }
                    args.push("--tool-call-parser".to_string());
                    args.push(parser.to_string());
                }
                if let Some(r_parser) = clean_safe_value(lt.reasoning_parser.as_deref()) {
                    args.push("--reasoning-parser".to_string());
                    args.push(r_parser.to_string());
                }
                for extra in &lt.extra_args {
                    let trimmed = extra.trim();
                    if !trimmed.is_empty() {
                        args.push(trimmed.to_string());
                    }
                }
            }
        }
        _ => unreachable!(),
    }

    Ok(args)
}

pub fn build_ssh_tunnel_args(
    ssh_target: &str,
    local_port: u16,
    remote_port: u16,
) -> Result<Vec<String>, AppError> {
    let (ssh_host, ssh_port) = parse_ssh_target(ssh_target)?;
    if local_port == 0 || remote_port == 0 {
        return Err(AppError::InvalidInput(
            "Tunnel local and remote ports must be non-zero".to_string(),
        ));
    }
    let mut args = vec![
        "-N".to_string(),
        "-o".to_string(),
        "BatchMode=yes".to_string(),
        "-o".to_string(),
        "ConnectTimeout=8".to_string(),
        "-o".to_string(),
        "ExitOnForwardFailure=yes".to_string(),
        "-o".to_string(),
        "ServerAliveInterval=15".to_string(),
        "-o".to_string(),
        "ServerAliveCountMax=2".to_string(),
        "-o".to_string(),
        "TCPKeepAlive=yes".to_string(),
        "-o".to_string(),
        "StrictHostKeyChecking=accept-new".to_string(),
    ];
    if let Some(port) = ssh_port {
        args.push("-p".to_string());
        args.push(port.to_string());
    }
    args.push("-L".to_string());
    args.push(format!("127.0.0.1:{local_port}:127.0.0.1:{remote_port}"));
    args.push(ssh_host);
    Ok(args)
}

async fn run_ssh_command(
    ssh_target: &str,
    remote_command: &str,
    connect_timeout_secs: u64,
    cancel: &CancellationToken,
) -> Result<(bool, String, String), AppError> {
    let (ssh_host, ssh_port) = parse_ssh_target(ssh_target)?;
    if cancel.is_cancelled() {
        return Err(AppError::Message("Deploy cancelled by user".to_string()));
    }

    let mut cmd = tokio::process::Command::new("ssh");
    cmd.args([
        "-o",
        "BatchMode=yes",
        "-o",
        &format!("ConnectTimeout={connect_timeout_secs}"),
        "-o",
        "ServerAliveInterval=15",
        "-o",
        "ServerAliveCountMax=3",
        "-o",
        "StrictHostKeyChecking=accept-new",
    ]);
    if let Some(port) = ssh_port {
        cmd.args(["-p", &port.to_string()]);
    }
    cmd.args([&ssh_host, remote_command])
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
        .map_err(|e| AppError::Message(format!("Failed to spawn ssh command: {e}")))?;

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

    let status = tokio::select! {
        _ = cancel.cancelled() => {
            let _ = child.start_kill();
            let _ = tokio::time::timeout(Duration::from_secs(2), Box::into_pin(child.wait())).await;
            return Err(AppError::Message("Deploy cancelled by user".to_string()));
        }
        res = Box::into_pin(child.wait()) => {
            res.map_err(|e| AppError::Message(format!("SSH command wait failed: {e}")))?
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
    let final_stderr = if status.success() {
        stderr
    } else if status.code() == Some(255) {
        classify_ssh_error(&stderr, ssh_target)
    } else {
        stderr
    };

    Ok((status.success(), stdout, final_stderr))
}

pub async fn probe_remote_hf_cache_dir(
    ssh_target: &str,
    preferred_dir: Option<&str>,
) -> Result<Option<String>, AppError> {
    if let Some(custom) = clean_safe_value(preferred_dir) {
        let resolved_custom = if custom == "~" || custom.starts_with("~/") {
            let suffix = custom.strip_prefix("~/").unwrap_or("");
            let script = if suffix.is_empty() {
                "sh -c 'mkdir -p \"$HOME\" && printf \"%s\" \"$HOME\"'".to_string()
            } else {
                format!(
                    "sh -c 'target=\"$HOME/$1\"; mkdir -p \"$target\" && printf \"%s\" \"$target\"' sh {}",
                    shell_quote(suffix)
                )
            };
            let (ok, stdout, stderr) =
                run_ssh_command(ssh_target, &script, 5, &CancellationToken::never()).await?;
            if !ok {
                return Err(AppError::Message(format!(
                    "Failed to prepare configured remote cache directory '{custom}': {}",
                    stderr.trim()
                )));
            }
            stdout.trim().to_string()
        } else {
            let cmd = build_ssh_remote_command(&[
                "mkdir".to_string(),
                "-p".to_string(),
                custom.to_string(),
            ]);
            let (ok, _, stderr) =
                run_ssh_command(ssh_target, &cmd, 5, &CancellationToken::never()).await?;
            if !ok {
                return Err(AppError::Message(format!(
                    "Failed to prepare configured remote cache directory '{custom}': {}",
                    stderr.trim()
                )));
            }
            custom.to_string()
        };
        if resolved_custom.is_empty() || resolved_custom.chars().any(|c| c.is_control()) {
            return Err(AppError::Message(format!(
                "Invalid resolved remote cache directory for '{custom}'"
            )));
        }
        return Ok(Some(resolved_custom));
    }

    let script = "sh -c 'if [ -d \"$HOME/.cache/huggingface\" ]; then printf \"%s\" \"$HOME/.cache/huggingface\"; else mkdir -p \"$HOME/.cache/huggingface\" 2>/dev/null && printf \"%s\" \"$HOME/.cache/huggingface\" || true; fi'";
    let (ok, stdout, _) =
        run_ssh_command(ssh_target, script, 5, &CancellationToken::never()).await?;
    if !ok {
        return Ok(None);
    }
    let dir = stdout.trim();
    if dir.is_empty() || dir.chars().any(|c| c.is_control()) {
        Ok(None)
    } else {
        Ok(Some(dir.to_string()))
    }
}

async fn probe_df_avail_gb(ssh_target: &str, path: &str) -> Option<f64> {
    let cmd = build_ssh_remote_command(&["df".to_string(), "-Pk".to_string(), path.to_string()]);
    let (ok, stdout, _) = run_ssh_command(ssh_target, &cmd, 5, &CancellationToken::never())
        .await
        .ok()?;
    if !ok {
        return None;
    }
    let line = stdout.lines().nth(1)?.trim();
    let cols: Vec<&str> = line.split_whitespace().collect();
    let avail_kb = cols.get(3)?.parse::<f64>().ok()?;
    Some((avail_kb / (1024.0 * 1024.0) * 10.0).round() / 10.0)
}

pub async fn check_remote_disk_space(
    ssh_target: &str,
    docker_root_dir: Option<&str>,
    cache_dir: Option<&str>,
    need_image_pull: bool,
    weight_gb: f64,
) -> Result<(), AppError> {
    if need_image_pull {
        let docker_path = docker_root_dir.unwrap_or("/var/lib/docker");
        if let Some(avail_gb) = probe_df_avail_gb(ssh_target, docker_path).await {
            if avail_gb < 35.0 {
                return Err(AppError::Message(format!(
                    "Insufficient disk space under Docker storage '{docker_path}' on {ssh_target}: {avail_gb:.1} GB free, >= 35.0 GB required to pull runtime image"
                )));
            }
        }
    }
    if let Some(cache_path) = cache_dir {
        let needed_gb = (weight_gb * 1.25).ceil().max(4.0);
        if let Some(avail_gb) = probe_df_avail_gb(ssh_target, cache_path).await {
            if avail_gb < needed_gb {
                return Err(AppError::Message(format!(
                    "Insufficient disk space in cache directory '{cache_path}' on {ssh_target}: {avail_gb:.1} GB free, >= {needed_gb:.1} GB required"
                )));
            }
        }
    }
    Ok(())
}

pub async fn remote_image_exists(ssh_target: &str, image: &str) -> Result<bool, AppError> {
    let cmd = build_ssh_remote_command(&[
        "docker".to_string(),
        "image".to_string(),
        "inspect".to_string(),
        image.to_string(),
    ]);
    let (ok, _, _) = run_ssh_command(ssh_target, &cmd, 6, &CancellationToken::never()).await?;
    Ok(ok)
}

pub async fn pull_remote_docker_image<F>(
    ssh_target: &str,
    image: &str,
    cancel: &CancellationToken,
    mut on_progress: F,
) -> Result<(), AppError>
where
    F: FnMut(Option<f64>, &str),
{
    let (clean_target, port) = parse_ssh_target(ssh_target)?;
    if cancel.is_cancelled() {
        return Err(AppError::Message("Deploy cancelled by user".to_string()));
    }
    let remote_cmd =
        build_ssh_remote_command(&["docker".to_string(), "pull".to_string(), image.to_string()]);
    let mut cmd = tokio::process::Command::new("ssh");
    cmd.args([
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=10",
        "-o",
        "ServerAliveInterval=15",
        "-o",
        "ServerAliveCountMax=3",
        "-o",
        "StrictHostKeyChecking=accept-new",
    ]);
    if let Some(p) = port {
        cmd.args(["-p", &p.to_string()]);
    }
    cmd.args([&clean_target, &remote_cmd])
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
        .map_err(|e| AppError::Message(classify_ssh_error(&e.to_string(), ssh_target)))?;

    let stdout_task = child.inner_mut().stdout.take().map(|out| {
        tokio::spawn(async move {
            let mut reader = tokio::io::BufReader::new(out).lines();
            let mut count = 0_u64;
            while let Ok(Some(_line)) = reader.next_line().await {
                count = count.saturating_add(1);
            }
            count
        })
    });
    let stderr_task = child.inner_mut().stderr.take().map(|mut err| {
        tokio::spawn(async move {
            let mut buf = Vec::new();
            let _ = err.read_to_end(&mut buf).await;
            String::from_utf8_lossy(&buf).to_string()
        })
    });

    on_progress(Some(32.0), &format!("Pulling container image {image}"));
    let mut step = 0_u64;
    let status = loop {
        if cancel.is_cancelled() {
            let _ = child.start_kill();
            let _ = tokio::time::timeout(Duration::from_secs(2), Box::into_pin(child.wait())).await;
            return Err(AppError::Message("Deploy cancelled by user".to_string()));
        }
        if let Some(st) = child
            .try_wait()
            .map_err(|e| AppError::Message(format!("docker pull try_wait failed: {e}")))?
        {
            break st;
        }
        tokio::select! {
            _ = cancel.cancelled() => {
                let _ = child.start_kill();
                let _ = tokio::time::timeout(Duration::from_secs(2), Box::into_pin(child.wait())).await;
                return Err(AppError::Message("Deploy cancelled by user".to_string()));
            }
            _ = tokio::time::sleep(Duration::from_secs(1)) => {
                step = step.saturating_add(1);
                if step % 3 == 0 {
                    let pct = (32.0 + ((step / 3) as f64) * 0.5).min(43.0);
                    on_progress(Some(pct), &format!("Pulling container image {image}"));
                }
            }
        }
    };

    if let Some(t) = stdout_task {
        let _ = t.await;
    }
    let stderr = match stderr_task {
        Some(t) => t.await.unwrap_or_default(),
        None => String::new(),
    };
    if !status.success() {
        let msg = if status.code() == Some(255) {
            classify_ssh_error(stderr.trim(), ssh_target)
        } else {
            stderr.trim().to_string()
        };
        return Err(AppError::Message(format!(
            "Failed to pull Docker image '{image}' on {clean_target}: {}",
            truncate_tail_utf8(&msg, 500)
        )));
    }
    Ok(())
}

pub async fn remote_cache_dir_bytes(ssh_target: &str, cache_dir: &str) -> Option<u64> {
    let cmd =
        build_ssh_remote_command(&["du".to_string(), "-sk".to_string(), cache_dir.to_string()]);
    let (ok, stdout, _) = run_ssh_command(ssh_target, &cmd, 5, &CancellationToken::never())
        .await
        .ok()?;
    if !ok {
        return None;
    }
    let kb = stdout
        .split_whitespace()
        .next()
        .and_then(|s| s.parse::<u64>().ok())?;
    Some(kb.saturating_mul(1024))
}

pub fn parse_docker_port_output(raw: &str) -> Option<u16> {
    for line in raw.lines() {
        let trimmed = line.trim();
        if let Some((_, port_str)) = trimmed.rsplit_once(':') {
            if let Ok(port) = port_str.trim().parse::<u16>() {
                if port > 0 {
                    return Some(port);
                }
            }
        }
    }
    None
}

pub async fn query_remote_container_port(
    ssh_target: &str,
    container_name: &str,
    container_port: u16,
) -> Result<u16, AppError> {
    let clean_name = validate_container_name(container_name)?;
    let cmd = build_ssh_remote_command(&[
        "docker".to_string(),
        "port".to_string(),
        clean_name.to_string(),
        format!("{container_port}/tcp"),
    ]);
    let (ok, stdout, stderr) =
        run_ssh_command(ssh_target, &cmd, 6, &CancellationToken::never()).await?;
    if !ok {
        return Err(AppError::Message(format!(
            "Failed querying assigned port for container '{clean_name}': {}",
            stderr.trim()
        )));
    }
    parse_docker_port_output(&stdout).ok_or_else(|| {
        AppError::Message(format!(
            "Could not parse remote port mapping for '{clean_name}': '{}'",
            stdout.trim()
        ))
    })
}

enum ManagedContainerState {
    NotFound,
    Managed,
    Unmanaged,
}

async fn check_remote_container_managed(
    ssh_target: &str,
    container_name: &str,
) -> Result<ManagedContainerState, AppError> {
    let clean_name = validate_container_name(container_name)?;
    let cmd = build_ssh_remote_command(&[
        "docker".to_string(),
        "inspect".to_string(),
        "--format".to_string(),
        "{{index .Config.Labels \"ccs.managed\"}}".to_string(),
        clean_name.to_string(),
    ]);
    let (ok, stdout, stderr) =
        run_ssh_command(ssh_target, &cmd, 6, &CancellationToken::never()).await?;
    if !ok {
        let lower = stderr.to_ascii_lowercase();
        if lower.contains("no such object") || lower.contains("no such container") {
            return Ok(ManagedContainerState::NotFound);
        }
        return Err(AppError::Message(format!(
            "Failed to inspect remote container '{clean_name}': {}",
            stderr.trim()
        )));
    }
    if stdout.trim() == "true" {
        Ok(ManagedContainerState::Managed)
    } else {
        Ok(ManagedContainerState::Unmanaged)
    }
}

pub async fn launch_remote_docker_container(
    ssh_target: &str,
    spec: &RemoteDockerLaunchSpec,
    cancel: &CancellationToken,
) -> Result<RemoteLaunchResult, AppError> {
    match check_remote_container_managed(ssh_target, &spec.container_name).await? {
        ManagedContainerState::Managed => {
            remove_remote_managed_container(ssh_target, &spec.container_name).await?;
        }
        ManagedContainerState::Unmanaged => {
            return Err(AppError::Message(format!(
                "Refusing to replace unmanaged remote container '{}'",
                spec.container_name
            )));
        }
        ManagedContainerState::NotFound => {}
    }

    let docker_args = build_docker_run_args(spec)?;
    let remote_cmd = build_ssh_remote_command(&docker_args);
    let (ok, _, stderr) = run_ssh_command(ssh_target, &remote_cmd, 10, cancel).await?;
    if !ok {
        let redacted = redact_sensitive_text(stderr.trim(), &[spec.hf_token.as_deref()]);
        return Err(AppError::Message(format!(
            "Remote docker run failed on {ssh_target}: {redacted}"
        )));
    }

    let container_port = container_port_for_engine(spec.engine)?;
    let remote_port = match spec.remote_port {
        Some(p) => p,
        None => {
            query_remote_container_port(ssh_target, &spec.container_name, container_port).await?
        }
    };

    Ok(RemoteLaunchResult {
        container_name: spec.container_name.clone(),
        remote_port,
        gpu_indices: spec.gpu_indices.clone(),
    })
}

pub async fn open_ssh_tunnel_with_options(
    ssh_target: &str,
    local_port: u16,
    remote_port: u16,
    keep_alive: bool,
    cancel: &CancellationToken,
) -> Result<Box<dyn TokioChildWrapper>, AppError> {
    if cancel.is_cancelled() {
        return Err(AppError::Message("Deploy cancelled by user".to_string()));
    }
    let args = build_ssh_tunnel_args(ssh_target, local_port, remote_port)?;
    let log_path = crate::config::get_app_config_dir()
        .join("local-models")
        .join("logs")
        .join(format!("tunnel-{local_port}.log"));
    let stderr_stdio = if let Some(parent) = log_path.parent() {
        let _ = std::fs::create_dir_all(parent);
        std::fs::OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&log_path)
            .map(Stdio::from)
            .unwrap_or_else(|_| Stdio::null())
    } else {
        Stdio::null()
    };

    let mut cmd = tokio::process::Command::new("ssh");
    cmd.args(&args)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(stderr_stdio);

    let mut wrap = TokioCommandWrap::from(cmd);
    #[cfg(unix)]
    wrap.wrap(process_wrap::tokio::ProcessGroup::leader());
    #[cfg(windows)]
    {
        let mut flags = process_wrap::tokio::CreationFlags(Default::default());
        flags.0 .0 = 0x08000000 | 0x00000200;
        wrap.wrap(flags);
    }
    let _ = keep_alive;

    let mut child = wrap
        .spawn()
        .map_err(|e| AppError::Message(classify_ssh_error(&e.to_string(), ssh_target)))?;

    let deadline = tokio::time::Instant::now() + Duration::from_secs(12);
    while tokio::time::Instant::now() < deadline {
        if cancel.is_cancelled() {
            let _ = child.start_kill();
            let _ = tokio::time::timeout(Duration::from_secs(2), Box::into_pin(child.wait())).await;
            return Err(AppError::Message("Deploy cancelled by user".to_string()));
        }
        if let Ok(Some(status)) = child.try_wait() {
            let raw = std::fs::read_to_string(&log_path).unwrap_or_default();
            let classified = classify_ssh_error(raw.trim(), ssh_target);
            let detail = truncate_tail_utf8(&classified, 600);
            return Err(AppError::Message(if detail.is_empty() {
                format!("SSH tunnel exited prematurely with status {status}")
            } else {
                format!("SSH tunnel failed: {detail}")
            }));
        }
        if tokio::time::timeout(
            Duration::from_millis(200),
            tokio::net::TcpStream::connect(("127.0.0.1", local_port)),
        )
        .await
        .is_ok_and(|res| res.is_ok())
        {
            return Ok(child);
        }
        tokio::select! {
            _ = cancel.cancelled() => {
                let _ = child.start_kill();
                let _ = tokio::time::timeout(Duration::from_secs(2), Box::into_pin(child.wait())).await;
                return Err(AppError::Message("Deploy cancelled by user".to_string()));
            }
            _ = tokio::time::sleep(Duration::from_millis(150)) => {}
        }
    }

    let _ = child.start_kill();
    let _ = tokio::time::timeout(Duration::from_secs(2), Box::into_pin(child.wait())).await;
    let raw = std::fs::read_to_string(&log_path).unwrap_or_default();
    let classified = classify_ssh_error(raw.trim(), ssh_target);
    let detail = truncate_tail_utf8(&classified, 500);
    Err(AppError::Message(if detail.is_empty() {
        format!("Timed out waiting for SSH loopback tunnel on 127.0.0.1:{local_port}")
    } else {
        format!("Timed out waiting for SSH loopback tunnel on 127.0.0.1:{local_port}: {detail}")
    }))
}

#[cfg(test)]
pub async fn open_ssh_tunnel(
    ssh_target: &str,
    local_port: u16,
    remote_port: u16,
    cancel: &CancellationToken,
) -> Result<Box<dyn TokioChildWrapper>, AppError> {
    open_ssh_tunnel_with_options(ssh_target, local_port, remote_port, false, cancel).await
}

pub async fn start_remote_managed_container(
    ssh_target: &str,
    container_name: &str,
) -> Result<(), AppError> {
    let clean_name = validate_container_name(container_name)?;
    match check_remote_container_managed(ssh_target, clean_name).await? {
        ManagedContainerState::Managed => {}
        ManagedContainerState::NotFound => {
            return Err(AppError::Message(format!(
                "Managed remote container '{clean_name}' was not found on {ssh_target}"
            )));
        }
        ManagedContainerState::Unmanaged => {
            return Err(AppError::Message(format!(
                "Refusing to start unmanaged remote container '{clean_name}'"
            )));
        }
    }

    let cmd = build_ssh_remote_command(&[
        "docker".to_string(),
        "start".to_string(),
        clean_name.to_string(),
    ]);
    let (ok, _, stderr) = run_ssh_command(ssh_target, &cmd, 8, &CancellationToken::never()).await?;
    if !ok {
        return Err(AppError::Message(format!(
            "Failed to start remote container '{clean_name}': {}",
            stderr.trim()
        )));
    }
    Ok(())
}

pub async fn stop_remote_managed_container(
    ssh_target: &str,
    container_name: &str,
) -> Result<(), AppError> {
    let clean_name = validate_container_name(container_name)?;
    match check_remote_container_managed(ssh_target, clean_name).await? {
        ManagedContainerState::Managed => {}
        ManagedContainerState::NotFound => return Ok(()),
        ManagedContainerState::Unmanaged => {
            return Err(AppError::Message(format!(
                "Refusing to stop unmanaged remote container '{clean_name}'"
            )));
        }
    }

    let cmd = build_ssh_remote_command(&[
        "docker".to_string(),
        "stop".to_string(),
        clean_name.to_string(),
    ]);
    let (ok, _, stderr) = run_ssh_command(ssh_target, &cmd, 8, &CancellationToken::never()).await?;
    if !ok {
        return Err(AppError::Message(format!(
            "Failed to stop remote container '{clean_name}': {}",
            stderr.trim()
        )));
    }
    Ok(())
}

pub async fn remove_remote_managed_container(
    ssh_target: &str,
    container_name: &str,
) -> Result<(), AppError> {
    let clean_name = validate_container_name(container_name)?;
    match check_remote_container_managed(ssh_target, clean_name).await? {
        ManagedContainerState::Managed => {}
        ManagedContainerState::NotFound => return Ok(()),
        ManagedContainerState::Unmanaged => {
            return Err(AppError::Message(format!(
                "Refusing to remove unmanaged remote container '{clean_name}'"
            )));
        }
    }

    let cmd = build_ssh_remote_command(&[
        "docker".to_string(),
        "rm".to_string(),
        "-f".to_string(),
        clean_name.to_string(),
    ]);
    let (ok, _, stderr) = run_ssh_command(ssh_target, &cmd, 8, &CancellationToken::never()).await?;
    if !ok {
        return Err(AppError::Message(format!(
            "Failed to remove remote container '{clean_name}': {}",
            stderr.trim()
        )));
    }
    Ok(())
}

pub async fn remote_container_state(
    ssh_target: &str,
    container_name: &str,
) -> Result<Option<String>, AppError> {
    let clean_name = validate_container_name(container_name)?;
    let cmd = build_ssh_remote_command(&[
        "docker".to_string(),
        "inspect".to_string(),
        "--format".to_string(),
        "{{.State.Status}}".to_string(),
        clean_name.to_string(),
    ]);
    let (ok, stdout, stderr) =
        run_ssh_command(ssh_target, &cmd, 5, &CancellationToken::never()).await?;
    if !ok {
        let lower = stderr.to_ascii_lowercase();
        if lower.contains("no such object") || lower.contains("no such container") {
            return Ok(None);
        }
        return Err(AppError::Message(stderr.trim().to_string()));
    }
    Ok(Some(stdout.trim().to_ascii_lowercase()))
}

pub async fn read_remote_container_logs_tail(ssh_target: &str, container_name: &str) -> String {
    let Ok(clean_name) = validate_container_name(container_name) else {
        return String::new();
    };
    if !matches!(
        check_remote_container_managed(ssh_target, clean_name).await,
        Ok(ManagedContainerState::Managed)
    ) {
        return String::new();
    }
    let cmd = build_ssh_remote_command(&[
        "docker".to_string(),
        "logs".to_string(),
        "--tail".to_string(),
        "30".to_string(),
        clean_name.to_string(),
    ]);
    match run_ssh_command(ssh_target, &cmd, 5, &CancellationToken::never()).await {
        Ok((_, stdout, stderr)) => {
            let combined = format!("{stdout}\n{stderr}");
            truncate_tail_utf8(combined.trim(), 800)
        }
        Err(_) => String::new(),
    }
}

fn parse_loopback_host_port(ports_field: &str) -> Option<u16> {
    for part in ports_field.split(',') {
        let trimmed = part.trim();
        if let Some(rest) = trimmed.strip_prefix("127.0.0.1:") {
            if let Some((port_str, _)) = rest.split_once("->") {
                if let Ok(port) = port_str.parse::<u16>() {
                    return Some(port);
                }
            }
        }
    }
    None
}

pub fn parse_remote_containers_output(raw: &str) -> Vec<RemoteContainerInfo> {
    let mut out = Vec::new();
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let cols: Vec<&str> = trimmed.split('\t').collect();
        if cols.len() < 2 {
            continue;
        }
        let name = cols[0].trim().to_string();
        let state = cols[1].trim().to_ascii_lowercase();
        let source_id = cols
            .get(2)
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        let remote_port = cols.get(3).and_then(|s| parse_loopback_host_port(s));
        out.push(RemoteContainerInfo {
            name,
            running: state == "running",
            state,
            source_id,
            remote_port,
        });
    }
    out
}

pub async fn inspect_remote_managed_containers(
    ssh_target: &str,
) -> Result<Vec<RemoteContainerInfo>, AppError> {
    let cmd = build_ssh_remote_command(&[
        "docker".to_string(),
        "ps".to_string(),
        "-a".to_string(),
        "--filter".to_string(),
        format!("label={MANAGED_LABEL}"),
        "--format".to_string(),
        "{{.Names}}\t{{.State}}\t{{.Label \"ccs.source_id\"}}\t{{.Ports}}".to_string(),
    ]);
    let (ok, stdout, stderr) =
        run_ssh_command(ssh_target, &cmd, 5, &CancellationToken::never()).await?;
    if !ok {
        return Err(AppError::Message(format!(
            "Failed to inspect remote containers on {ssh_target}: {}",
            stderr.trim()
        )));
    }
    Ok(parse_remote_containers_output(&stdout))
}
