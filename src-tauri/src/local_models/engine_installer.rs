use std::fs::OpenOptions;
use std::path::PathBuf;
use std::process::Stdio;
use std::time::Duration;

use process_wrap::tokio::{KillOnDrop, TokioCommandWrap};
use tokio::io::AsyncReadExt;

use crate::config::get_app_config_dir;
use crate::error::AppError;

use super::discovery::build_no_proxy_client;
use super::hardware::{detect_local_engine, resolve_binary_path};
use super::types::{EngineAvailabilityDto, LocalEngine, OsFamily};
use super::CancellationToken;

const OLLAMA_TAGS_URL: &str = "http://127.0.0.1:11434/api/tags";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InstallCommandSpec {
    pub program: String,
    pub args: Vec<String>,
    pub description: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InstallPlan {
    pub engine: LocalEngine,
    pub steps: Vec<InstallCommandSpec>,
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

pub fn current_os_family() -> OsFamily {
    if cfg!(target_os = "macos") {
        OsFamily::Macos
    } else if cfg!(target_os = "windows") {
        OsFamily::Windows
    } else {
        OsFamily::Linux
    }
}

pub fn install_plan_for<F>(
    engine: LocalEngine,
    os: OsFamily,
    arch: &str,
    tool_resolver: F,
) -> Result<InstallPlan, AppError>
where
    F: Fn(&str) -> Option<String>,
{
    match engine {
        LocalEngine::Ollama => match os {
            OsFamily::Macos => {
                let brew = tool_resolver("brew").ok_or_else(|| {
                    AppError::Message(
                        "Homebrew was not found; install Homebrew or Ollama manually from https://ollama.com/download".to_string(),
                    )
                })?;
                Ok(InstallPlan {
                    engine,
                    steps: vec![InstallCommandSpec {
                        program: brew,
                        args: vec!["install".to_string(), "ollama".to_string()],
                        description: "Installing Ollama via Homebrew".to_string(),
                    }],
                })
            }
            OsFamily::Linux => {
                let sh = tool_resolver("sh").unwrap_or_else(|| "sh".to_string());
                Ok(InstallPlan {
                    engine,
                    steps: vec![InstallCommandSpec {
                        program: sh,
                        args: vec![
                            "-c".to_string(),
                            "curl -fsSL https://ollama.com/install.sh | sh".to_string(),
                        ],
                        description: "Installing Ollama via official install script".to_string(),
                    }],
                })
            }
            OsFamily::Windows => {
                let winget = tool_resolver("winget").unwrap_or_else(|| "winget".to_string());
                Ok(InstallPlan {
                    engine,
                    steps: vec![InstallCommandSpec {
                        program: winget,
                        args: vec![
                            "install".to_string(),
                            "-e".to_string(),
                            "--id".to_string(),
                            "Ollama.Ollama".to_string(),
                            "--accept-package-agreements".to_string(),
                            "--accept-source-agreements".to_string(),
                        ],
                        description: "Installing Ollama via winget".to_string(),
                    }],
                })
            }
        },
        LocalEngine::Mlx => {
            if os != OsFamily::Macos || arch != "aarch64" {
                return Err(AppError::InvalidInput(
                    "MLX auto-install requires macOS on Apple Silicon (arm64)".to_string(),
                ));
            }
            let venv_dir = managed_venv_dir()?;
            let venv_dir_str = venv_dir.to_string_lossy().to_string();
            let venv_py_str = managed_mlx_python_path()?.to_string_lossy().to_string();

            if let Some(uv) = tool_resolver("uv") {
                return Ok(InstallPlan {
                    engine,
                    steps: vec![
                        InstallCommandSpec {
                            program: uv.clone(),
                            args: vec![
                                "venv".to_string(),
                                venv_dir_str,
                                "--python".to_string(),
                                "3.11".to_string(),
                            ],
                            description: "Creating isolated MLX Python environment".to_string(),
                        },
                        InstallCommandSpec {
                            program: uv,
                            args: vec![
                                "pip".to_string(),
                                "install".to_string(),
                                "--python".to_string(),
                                venv_py_str,
                                "mlx-lm".to_string(),
                            ],
                            description: "Installing mlx-lm into isolated environment".to_string(),
                        },
                    ],
                });
            }

            let python3 = tool_resolver("python3").ok_or_else(|| {
                AppError::Message(
                    "Neither uv nor python3 was found to create the isolated MLX environment"
                        .to_string(),
                )
            })?;
            let pip_path = venv_dir
                .join("bin")
                .join("pip")
                .to_string_lossy()
                .to_string();
            Ok(InstallPlan {
                engine,
                steps: vec![
                    InstallCommandSpec {
                        program: python3,
                        args: vec!["-m".to_string(), "venv".to_string(), venv_dir_str],
                        description: "Creating isolated MLX Python environment".to_string(),
                    },
                    InstallCommandSpec {
                        program: pip_path,
                        args: vec!["install".to_string(), "mlx-lm".to_string()],
                        description: "Installing mlx-lm into isolated environment".to_string(),
                    },
                ],
            })
        }
        LocalEngine::LlamaCpp => match os {
            OsFamily::Macos | OsFamily::Linux => {
                let brew = tool_resolver("brew").ok_or_else(|| {
                    AppError::Message(
                        "Homebrew was not found; install Homebrew or llama.cpp manually".to_string(),
                    )
                })?;
                Ok(InstallPlan {
                    engine,
                    steps: vec![InstallCommandSpec {
                        program: brew,
                        args: vec!["install".to_string(), "llama.cpp".to_string()],
                        description: "Installing llama.cpp via Homebrew".to_string(),
                    }],
                })
            }
            OsFamily::Windows => {
                if let Some(brew) = tool_resolver("brew") {
                    return Ok(InstallPlan {
                        engine,
                        steps: vec![InstallCommandSpec {
                            program: brew,
                            args: vec!["install".to_string(), "llama.cpp".to_string()],
                            description: "Installing llama.cpp via Homebrew".to_string(),
                        }],
                    });
                }
                let winget = tool_resolver("winget").unwrap_or_else(|| "winget".to_string());
                Ok(InstallPlan {
                    engine,
                    steps: vec![InstallCommandSpec {
                        program: winget,
                        args: vec![
                            "install".to_string(),
                            "-e".to_string(),
                            "--id".to_string(),
                            "ggml.llama.cpp".to_string(),
                            "--accept-package-agreements".to_string(),
                            "--accept-source-agreements".to_string(),
                        ],
                        description: "Installing llama.cpp via winget".to_string(),
                    }],
                })
            }
        },
        LocalEngine::Vllm | LocalEngine::Sglang => Err(AppError::InvalidInput(format!(
            "{} deploys over SSH to remote Linux NVIDIA GPU hosts rather than local desktop auto-install",
            engine.as_str()
        ))),
        LocalEngine::LmStudio => Err(AppError::InvalidInput(
            "LM Studio must be installed manually from lmstudio.ai".to_string(),
        )),
    }
}

pub fn install_plan_for_host(engine: LocalEngine) -> Result<InstallPlan, AppError> {
    install_plan_for(
        engine,
        current_os_family(),
        std::env::consts::ARCH,
        resolve_binary_path,
    )
}

#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct SystemProxyEnv {
    pub http_proxy: Option<String>,
    pub https_proxy: Option<String>,
    pub all_proxy: Option<String>,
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
        .then(|| format!("http://{http_host}:{http_port}"));
    let https_proxy = (https_enable && !https_host.is_empty() && !https_port.is_empty())
        .then(|| format!("http://{https_host}:{https_port}"));
    let all_proxy = (socks_enable
        && !socks_host.is_empty()
        && !socks_port.is_empty()
        && http_proxy.is_none()
        && https_proxy.is_none())
    .then(|| format!("socks5://{socks_host}:{socks_port}"));

    SystemProxyEnv {
        http_proxy,
        https_proxy,
        all_proxy,
    }
}

fn detect_system_proxy_env() -> SystemProxyEnv {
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
    #[cfg(not(target_os = "macos"))]
    {
        SystemProxyEnv::default()
    }
}

fn proxy_env_overrides() -> Vec<(&'static str, String)> {
    let sys = detect_system_proxy_env();
    let has_env = |upper: &str, lower: &str| {
        std::env::var_os(upper).is_some() || std::env::var_os(lower).is_some()
    };
    let mut vars = Vec::new();
    if let Some(url) = sys.http_proxy {
        if !has_env("HTTP_PROXY", "http_proxy") {
            vars.push(("HTTP_PROXY", url.clone()));
            vars.push(("http_proxy", url));
        }
    }
    if let Some(url) = sys.https_proxy {
        if !has_env("HTTPS_PROXY", "https_proxy") {
            vars.push(("HTTPS_PROXY", url.clone()));
            vars.push(("https_proxy", url));
        }
    }
    if let Some(url) = sys.all_proxy {
        if !has_env("ALL_PROXY", "all_proxy") {
            vars.push(("ALL_PROXY", url.clone()));
            vars.push(("all_proxy", url));
        }
    }
    if !vars.is_empty() && !has_env("NO_PROXY", "no_proxy") {
        let no_proxy = "127.0.0.1,localhost,::1".to_string();
        vars.push(("NO_PROXY", no_proxy.clone()));
        vars.push(("no_proxy", no_proxy));
    }
    vars
}

async fn run_cancellable_step(
    step: &InstallCommandSpec,
    cancel: &CancellationToken,
) -> Result<(), AppError> {
    if cancel.is_cancelled() {
        return Err(AppError::Message("Deploy cancelled by user".to_string()));
    }

    let mut cmd = tokio::process::Command::new(&step.program);
    for (k, v) in proxy_env_overrides() {
        cmd.env(k, v);
    }
    cmd.args(&step.args)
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

    let mut child = wrap.spawn().map_err(|e| {
        AppError::Message(format!("Failed to run installer '{}': {e}", step.program))
    })?;

    let stderr_handle = child.inner_mut().stderr.take().map(|mut stderr| {
        tokio::spawn(async move {
            let mut buf = Vec::new();
            let _ = stderr.read_to_end(&mut buf).await;
            let text = String::from_utf8_lossy(&buf).trim().to_string();
            if text.len() > 800 {
                text[text.len() - 800..].to_string()
            } else {
                text
            }
        })
    });

    let status = tokio::select! {
        _ = cancel.cancelled() => {
            let _ = child.start_kill();
            let _ = tokio::time::timeout(Duration::from_secs(2), Box::into_pin(child.wait())).await;
            return Err(AppError::Message("Deploy cancelled by user".to_string()));
        }
        res = Box::into_pin(child.wait()) => {
            res.map_err(|e| AppError::Message(format!("Failed waiting for '{}': {e}", step.program)))?
        }
    };

    let stderr_tail = match stderr_handle {
        Some(h) => h.await.unwrap_or_default(),
        None => String::new(),
    };

    if !status.success() {
        let detail = if stderr_tail.is_empty() {
            format!("exit code {:?}", status.code())
        } else {
            stderr_tail
        };
        return Err(AppError::Message(format!(
            "{} failed: {detail}",
            step.description
        )));
    }

    Ok(())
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

    cmd.spawn()
        .map_err(|e| AppError::Message(format!("Failed to spawn '{bin} serve': {e}")))?;

    for _ in 0..60 {
        if cancel.is_cancelled() {
            return Err(AppError::Message("Deploy cancelled by user".to_string()));
        }
        if let Ok(resp) = client.get(OLLAMA_TAGS_URL).send().await {
            if resp.status().is_success() {
                return Ok(());
            }
        }
        tokio::select! {
            _ = cancel.cancelled() => {
                return Err(AppError::Message("Deploy cancelled by user".to_string()));
            }
            _ = tokio::time::sleep(Duration::from_millis(500)) => {}
        }
    }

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

    if matches!(
        engine,
        LocalEngine::Vllm | LocalEngine::Sglang | LocalEngine::LmStudio
    ) {
        let _ = install_plan_for_host(engine)?;
    }

    let mut avail = detect_local_engine(engine);
    if !avail.installed {
        let plan = install_plan_for_host(engine)?;
        let total = plan.steps.len().max(1);
        for (idx, step) in plan.steps.iter().enumerate() {
            let pct = 2.0 + ((idx as f64) / (total as f64)) * 8.0;
            on_progress(Some(pct), &step.description);
            run_cancellable_step(step, cancel).await?;
        }
        avail = detect_local_engine(engine);
        if !avail.installed {
            return Err(AppError::Message(format!(
                "Installed {} but runtime executable was still not detected",
                engine.as_str()
            )));
        }
    }

    if engine == LocalEngine::Ollama {
        ensure_ollama_daemon_running(avail.executable_path.as_deref(), cancel, &mut on_progress)
            .await?;
        avail.running = true;
    }

    Ok(avail)
}
