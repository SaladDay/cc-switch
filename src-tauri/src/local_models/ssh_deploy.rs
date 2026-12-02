use std::net::TcpListener;
use std::process::Stdio;
use std::time::Duration;

use process_wrap::tokio::{KillOnDrop, TokioChildWrapper, TokioCommandWrap};
use tokio::io::AsyncReadExt;

use crate::error::AppError;

use super::catalog::CatalogLaunchTemplate;
use super::domain::SourceId;
use super::hardware::validate_ssh_target;
use super::types::LocalEngine;
use super::CancellationToken;

pub const MANAGED_LABEL: &str = "ccs.managed=true";
pub const DEFAULT_SGLANG_IMAGE: &str = "lmsysorg/sglang:v0.5.9";
pub const DEFAULT_VLLM_IMAGE: &str = "vllm/vllm-openai:latest";
pub const SGLANG_CONTAINER_PORT: u16 = 30000;
pub const VLLM_CONTAINER_PORT: u16 = 8000;

#[derive(Debug, Clone)]
pub struct RemoteDockerLaunchSpec {
    pub source_id: String,
    pub engine: LocalEngine,
    pub model_repo: String,
    pub container_name: String,
    pub remote_port: u16,
    pub context_tokens: u32,
    pub gpu_indices: Vec<u32>,
    pub hf_cache_host_dir: Option<String>,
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
    args.iter()
        .map(|a| shell_quote(a))
        .collect::<Vec<_>>()
        .join(" ")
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
    if spec.remote_port == 0 {
        return Err(AppError::InvalidInput(
            "Remote loopback port must be non-zero".to_string(),
        ));
    }

    let container_port = container_port_for_engine(spec.engine)?;
    let gpu_csv = spec
        .gpu_indices
        .iter()
        .map(|i| i.to_string())
        .collect::<Vec<_>>()
        .join(",");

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
        "--ipc=host".to_string(),
        "--gpus".to_string(),
        format!("\"device={gpu_csv}\""),
        "-p".to_string(),
        format!("127.0.0.1:{}:{container_port}", spec.remote_port),
    ];

    if let Some(cache_dir) = spec
        .hf_cache_host_dir
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty() && !s.chars().any(|c| c.is_control()))
    {
        args.push("-v".to_string());
        args.push(format!("{cache_dir}:/root/.cache/huggingface"));
    }

    let default_image = match spec.engine {
        LocalEngine::Sglang => DEFAULT_SGLANG_IMAGE,
        LocalEngine::Vllm => DEFAULT_VLLM_IMAGE,
        _ => unreachable!(),
    };
    let image = spec
        .launch_template
        .as_ref()
        .and_then(|t| t.docker_image.as_deref())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(default_image);
    args.push(image.to_string());

    let tp = spec.gpu_indices.len();
    if let Some(lt) = &spec.launch_template {
        if !lt.supported_tp_degrees.is_empty() && !lt.supported_tp_degrees.contains(&(tp as u32)) {
            log::warn!(
                "Launching {} with tp={tp}, outside catalog supported_tp_degrees {:?}",
                spec.model_repo,
                lt.supported_tp_degrees
            );
        }
    }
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
            if tp > 1 {
                args.push("--tp".to_string());
                args.push(tp.to_string());
            }
            if let Some(lt) = &spec.launch_template {
                if let Some(parser) = lt
                    .tool_call_parser
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    args.push("--tool-call-parser".to_string());
                    args.push(parser.to_string());
                }
                if let Some(r_parser) = lt
                    .reasoning_parser
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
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
            if tp > 1 {
                args.push("--tensor-parallel-size".to_string());
                args.push(tp.to_string());
            }
            if let Some(lt) = &spec.launch_template {
                if let Some(parser) = lt
                    .tool_call_parser
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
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
                if let Some(r_parser) = lt
                    .reasoning_parser
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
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
    let clean_target = validate_ssh_target(ssh_target)?;
    if local_port == 0 || remote_port == 0 {
        return Err(AppError::InvalidInput(
            "Tunnel local and remote ports must be non-zero".to_string(),
        ));
    }
    Ok(vec![
        "-N".to_string(),
        "-o".to_string(),
        "BatchMode=yes".to_string(),
        "-o".to_string(),
        "ConnectTimeout=8".to_string(),
        "-o".to_string(),
        "ExitOnForwardFailure=yes".to_string(),
        "-o".to_string(),
        "ServerAliveInterval=30".to_string(),
        "-o".to_string(),
        "ServerAliveCountMax=3".to_string(),
        "-L".to_string(),
        format!("127.0.0.1:{local_port}:127.0.0.1:{remote_port}"),
        clean_target,
    ])
}

async fn run_ssh_command(
    ssh_target: &str,
    remote_command: &str,
    connect_timeout_secs: u64,
    cancel: &CancellationToken,
) -> Result<(bool, String, String), AppError> {
    let clean_target = validate_ssh_target(ssh_target)?;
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
        "StrictHostKeyChecking=accept-new",
        &clean_target,
        remote_command,
    ])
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

    Ok((status.success(), stdout, stderr))
}

pub async fn probe_remote_free_port(ssh_target: &str) -> Result<u16, AppError> {
    let script = "python3 -c 'import socket; s=socket.socket(); s.bind((\"127.0.0.1\", 0)); print(s.getsockname()[1]); s.close()'";
    let (ok, stdout, stderr) =
        run_ssh_command(ssh_target, script, 6, &CancellationToken::never()).await?;
    if !ok {
        return Err(AppError::Message(format!(
            "Failed to probe remote free port on {ssh_target}: {}",
            stderr.trim()
        )));
    }
    stdout
        .trim()
        .parse::<u16>()
        .ok()
        .filter(|&p| p > 0)
        .ok_or_else(|| {
            AppError::Message(format!(
                "Invalid remote free port output from {ssh_target}: '{}'",
                stdout.trim()
            ))
        })
}

pub async fn probe_remote_hf_cache_dir(ssh_target: &str) -> Result<Option<String>, AppError> {
    let script = "if [ -d \"$HOME/.cache/huggingface\" ]; then printf '%s' \"$HOME/.cache/huggingface\"; else mkdir -p \"$HOME/.cache/huggingface\" 2>/dev/null && printf '%s' \"$HOME/.cache/huggingface\" || true; fi";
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
        return Err(AppError::Message(format!(
            "Remote docker run failed on {ssh_target}: {}",
            stderr.trim()
        )));
    }

    Ok(RemoteLaunchResult {
        container_name: spec.container_name.clone(),
        remote_port: spec.remote_port,
        gpu_indices: spec.gpu_indices.clone(),
    })
}

pub async fn open_ssh_tunnel(
    ssh_target: &str,
    local_port: u16,
    remote_port: u16,
    cancel: &CancellationToken,
) -> Result<Box<dyn TokioChildWrapper>, AppError> {
    if cancel.is_cancelled() {
        return Err(AppError::Message("Deploy cancelled by user".to_string()));
    }
    let args = build_ssh_tunnel_args(ssh_target, local_port, remote_port)?;
    let mut cmd = tokio::process::Command::new("ssh");
    cmd.args(&args)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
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
        .map_err(|e| AppError::Message(format!("Failed to start SSH tunnel: {e}")))?;

    for _ in 0..50 {
        if cancel.is_cancelled() {
            let _ = child.start_kill();
            return Err(AppError::Message("Deploy cancelled by user".to_string()));
        }
        if let Ok(Some(status)) = child.try_wait() {
            let mut err_buf = Vec::new();
            if let Some(mut stderr) = child.inner_mut().stderr.take() {
                let _ = stderr.read_to_end(&mut err_buf).await;
            }
            let detail = String::from_utf8_lossy(&err_buf).trim().to_string();
            return Err(AppError::Message(if detail.is_empty() {
                format!("SSH tunnel exited prematurely with status {status}")
            } else {
                format!("SSH tunnel failed: {detail}")
            }));
        }
        if TcpListener::bind(("127.0.0.1", local_port)).is_err() {
            return Ok(child);
        }
        tokio::select! {
            _ = cancel.cancelled() => {
                let _ = child.start_kill();
                return Err(AppError::Message("Deploy cancelled by user".to_string()));
            }
            _ = tokio::time::sleep(Duration::from_millis(150)) => {}
        }
    }

    let _ = child.start_kill();
    Err(AppError::Message(format!(
        "Timed out waiting for SSH loopback tunnel on 127.0.0.1:{local_port}"
    )))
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
            let trimmed = combined.trim();
            if trimmed.len() > 800 {
                trimmed[trimmed.len() - 800..].to_string()
            } else {
                trimmed.to_string()
            }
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
