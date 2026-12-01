use crate::error::AppError;
use crate::store::AppState;
use process_wrap::tokio::{KillOnDrop, TokioChildWrapper, TokioCommandWrap};
use serde::Deserialize;
use std::collections::{HashMap, HashSet};
use std::net::TcpListener;
use std::process::Stdio;
use std::sync::Arc;
use std::time::Duration;
use tauri::{AppHandle, Emitter};
use tokio::io::AsyncBufReadExt;
use tokio::sync::{watch, Mutex};

use super::catalog::{find_recipe, CATALOG};
use super::discovery::{
    build_no_proxy_client, discover_services, load_persisted_services, probe_ollama,
    remove_persisted_service, upsert_persisted_service, PersistedServiceRecord,
};
use super::domain::{ContextTokens, ServedName, SourceId, MIN_CODING_CONTEXT_TOKENS};
use super::hardware::probe_local_device;
use super::provider_upsert::apply_bindings_for_service;
use super::types::{
    DeployProgressEvent, DeployRequest, DeployStartResponse, DeployStage, LocalEngine,
    LocalServiceDto, ServiceStatus, UpgradeContextResult,
};

pub const DEPLOY_PROGRESS_EVENT: &str = "local-models://deploy-progress";
const DEFAULT_OLLAMA_BASE_URL: &str = "http://127.0.0.1:11434";

struct RunningChild {
    source_id: String,
    keep_alive: bool,
    child: Box<dyn TokioChildWrapper>,
}

struct ActiveSourceGuard {
    active_sources: Arc<Mutex<HashSet<String>>>,
    source_id: String,
}

impl Drop for ActiveSourceGuard {
    fn drop(&mut self) {
        if self.source_id.is_empty() {
            return;
        }
        if let Ok(mut guard) = self.active_sources.try_lock() {
            guard.remove(&self.source_id);
        } else {
            let active = self.active_sources.clone();
            let id = std::mem::take(&mut self.source_id);
            if let Ok(handle) = tokio::runtime::Handle::try_current() {
                handle.spawn(async move {
                    active.lock().await.remove(&id);
                });
            }
        }
    }
}

pub struct LocalRuntimeManager {
    children: Arc<Mutex<HashMap<String, RunningChild>>>,
    deploy_cancels: Arc<Mutex<HashMap<String, watch::Sender<bool>>>>,
    active_sources: Arc<Mutex<HashSet<String>>>,
    ollama_base_url: String,
}

impl Default for LocalRuntimeManager {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Debug, Deserialize)]
struct OllamaPullChunk {
    #[serde(default)]
    status: Option<String>,
    #[serde(default)]
    completed: Option<u64>,
    #[serde(default)]
    total: Option<u64>,
    #[serde(default)]
    error: Option<String>,
}

fn sanitize_ollama_coding_variant_name(base_model: &str, target_ctx: u32) -> String {
    let suffix = if target_ctx >= ContextTokens::M1.get() {
        "-1m"
    } else if target_ctx >= ContextTokens::K256.get() {
        "-256k"
    } else if target_ctx >= ContextTokens::K128.get() {
        "-128k"
    } else {
        "-64k"
    };
    let clean_base = base_model
        .trim()
        .trim_end_matches("-64k")
        .trim_end_matches("-128k")
        .trim_end_matches("-256k")
        .trim_end_matches("-1m");
    format!("{clean_base}{suffix}")
}

fn allocate_loopback_port(preferred_start: u16) -> Result<u16, AppError> {
    for port in preferred_start..preferred_start.saturating_add(120) {
        if TcpListener::bind(("127.0.0.1", port)).is_ok() {
            return Ok(port);
        }
    }
    let listener = TcpListener::bind(("127.0.0.1", 0))
        .map_err(|e| AppError::Message(format!("Failed to bind ephemeral loopback port: {e}")))?;
    let port = listener
        .local_addr()
        .map_err(|e| AppError::Message(format!("Failed to read bound port: {e}")))?
        .port();
    Ok(port)
}

fn emit_progress(app: &Option<AppHandle>, event: &DeployProgressEvent) {
    if let Some(handle) = app {
        let _ = handle.emit(DEPLOY_PROGRESS_EVENT, event);
    }
}

impl LocalRuntimeManager {
    pub fn new() -> Self {
        Self {
            children: Arc::new(Mutex::new(HashMap::new())),
            deploy_cancels: Arc::new(Mutex::new(HashMap::new())),
            active_sources: Arc::new(Mutex::new(HashSet::new())),
            ollama_base_url: DEFAULT_OLLAMA_BASE_URL.to_string(),
        }
    }

    #[cfg(test)]
    pub fn with_ollama_base_url(url: impl Into<String>) -> Self {
        Self {
            children: Arc::new(Mutex::new(HashMap::new())),
            deploy_cancels: Arc::new(Mutex::new(HashMap::new())),
            active_sources: Arc::new(Mutex::new(HashSet::new())),
            ollama_base_url: url.into().trim_end_matches('/').to_string(),
        }
    }

    pub async fn upgrade_ollama_context(
        &self,
        endpoint_url: &str,
        served_name: &str,
        target_ctx: u32,
    ) -> Result<UpgradeContextResult, AppError> {
        let ctx = ContextTokens::new(target_ctx.max(MIN_CODING_CONTEXT_TOKENS))
            .map_err(|e| AppError::InvalidInput(e.to_string()))?;
        let new_served_name = sanitize_ollama_coding_variant_name(served_name, ctx.get());
        ServedName::parse(&new_served_name).map_err(|e| AppError::InvalidInput(e.to_string()))?;

        let client = build_no_proxy_client(Duration::from_secs(120));
        let create_url = format!("{}/api/create", endpoint_url.trim_end_matches('/'));

        // Ollama >= 0.5 supports {"model", "from", "parameters": {"num_ctx": ...}}.
        let primary_payload = serde_json::json!({
            "model": new_served_name,
            "from": served_name,
            "parameters": {
                "num_ctx": ctx.get()
            },
            "stream": false
        });
        let resp = client
            .post(&create_url)
            .json(&primary_payload)
            .send()
            .await
            .map_err(|e| AppError::Message(format!("Ollama /api/create request failed: {e}")))?;

        if !resp.status().is_success() {
            // Fallback for older Ollama servers expecting `modelfile`.
            let fallback_payload = serde_json::json!({
                "model": new_served_name,
                "modelfile": format!("FROM {served_name}\nPARAMETER num_ctx {}\n", ctx.get()),
                "stream": false
            });
            let fallback_resp = client
                .post(&create_url)
                .json(&fallback_payload)
                .send()
                .await
                .map_err(|e| {
                    AppError::Message(format!("Ollama fallback /api/create failed: {e}"))
                })?;
            if !fallback_resp.status().is_success() {
                let err_body = fallback_resp.text().await.unwrap_or_default();
                return Err(AppError::Message(format!(
                    "Ollama context upgrade failed: {err_body}"
                )));
            }
        }

        let old_source_id = SourceId::from_parts(LocalEngine::Ollama, "local", served_name)
            .as_str()
            .to_string();
        let new_source_id = SourceId::from_parts(LocalEngine::Ollama, "local", &new_served_name)
            .as_str()
            .to_string();

        Ok(UpgradeContextResult {
            old_source_id,
            new_source_id,
            new_served_name,
            effective_context: ctx.get(),
        })
    }

    pub async fn start_deploy(
        &self,
        state: AppState,
        app_handle: Option<AppHandle>,
        req: DeployRequest,
    ) -> Result<DeployStartResponse, AppError> {
        let model = CATALOG.models.get(&req.model_id).ok_or_else(|| {
            AppError::InvalidInput(format!("Unknown catalog model: {}", req.model_id))
        })?;
        let recipe = find_recipe(&req.model_id, &req.recipe_id).ok_or_else(|| {
            AppError::InvalidInput(format!(
                "Unknown recipe '{}' for model '{}'",
                req.recipe_id, req.model_id
            ))
        })?;

        let served_name = if recipe.engine == LocalEngine::Ollama {
            sanitize_ollama_coding_variant_name(
                &recipe.artifact.repo,
                recipe.context_policy.min_tokens.max(MIN_CODING_CONTEXT_TOKENS),
            )
        } else {
            recipe.artifact.repo.clone()
        };
        let source_id = SourceId::from_parts(recipe.engine, "local", &served_name)
            .as_str()
            .to_string();

        {
            let mut active = self.active_sources.lock().await;
            if !active.insert(source_id.clone()) {
                return Err(AppError::InvalidInput(format!(
                    "Deployment already in progress for '{source_id}'"
                )));
            }
        }

        let job_id = format!(
            "deploy-{}",
            &uuid::Uuid::new_v4().simple().to_string()[..10]
        );

        let (cancel_tx, cancel_rx) = watch::channel(false);
        self.deploy_cancels
            .lock()
            .await
            .insert(job_id.clone(), cancel_tx);

        let mgr = Self {
            children: self.children.clone(),
            deploy_cancels: self.deploy_cancels.clone(),
            active_sources: self.active_sources.clone(),
            ollama_base_url: self.ollama_base_url.clone(),
        };
        let ret_job_id = job_id.clone();
        let ret_source_id = source_id.clone();
        let model_id = model.model_id.clone();
        let display_name = model.display_name.clone();
        let recipe_clone = recipe.clone();
        let cancel_status_rx = cancel_rx.clone();

        tokio::spawn(async move {
            let mut active_guard = ActiveSourceGuard {
                active_sources: mgr.active_sources.clone(),
                source_id: source_id.clone(),
            };

            let outcome = mgr
                .execute_deploy_job(
                    state,
                    app_handle.clone(),
                    job_id.clone(),
                    req,
                    model_id.clone(),
                    display_name,
                    recipe_clone.clone(),
                    served_name,
                    source_id.clone(),
                    cancel_rx,
                )
                .await;

            mgr.deploy_cancels.lock().await.remove(&job_id);
            mgr.active_sources.lock().await.remove(&source_id);
            active_guard.source_id.clear();

            match outcome {
                Ok(()) => {
                    emit_progress(
                        &app_handle,
                        &DeployProgressEvent {
                            job_id,
                            model_id,
                            recipe_id: recipe_clone.recipe_id,
                            engine: recipe_clone.engine,
                            source_id,
                            stage: DeployStage::Ready,
                            progress_pct: Some(100.0),
                            message: Some("Model is ready".to_string()),
                            error: None,
                        },
                    );
                }
                Err(err) => {
                    let stage = if *cancel_status_rx.borrow() {
                        DeployStage::Cancelled
                    } else {
                        DeployStage::Failed
                    };
                    emit_progress(
                        &app_handle,
                        &DeployProgressEvent {
                            job_id,
                            model_id,
                            recipe_id: recipe_clone.recipe_id,
                            engine: recipe_clone.engine,
                            source_id,
                            stage,
                            progress_pct: None,
                            message: None,
                            error: Some(err.to_string()),
                        },
                    );
                }
            }
        });

        Ok(DeployStartResponse {
            job_id: ret_job_id,
            source_id: ret_source_id,
        })
    }

    pub async fn cancel_deploy(&self, job_id: &str) -> Result<bool, AppError> {
        let guard = self.deploy_cancels.lock().await;
        if let Some(tx) = guard.get(job_id) {
            let _ = tx.send(true);
            Ok(true)
        } else {
            Ok(false)
        }
    }

    #[allow(clippy::too_many_arguments)]
    async fn execute_deploy_job(
        &self,
        state: AppState,
        app_handle: Option<AppHandle>,
        job_id: String,
        req: DeployRequest,
        model_id: String,
        display_name: String,
        recipe: super::catalog::CatalogRecipe,
        served_name: String,
        source_id: String,
        mut cancel_rx: watch::Receiver<bool>,
    ) -> Result<(), AppError> {
        let make_ev =
            |stage: DeployStage, pct: Option<f64>, msg: Option<&str>| DeployProgressEvent {
                job_id: job_id.clone(),
                model_id: model_id.clone(),
                recipe_id: recipe.recipe_id.clone(),
                engine: recipe.engine,
                source_id: source_id.clone(),
                stage,
                progress_pct: pct,
                message: msg.map(str::to_string),
                error: None,
            };

        emit_progress(
            &app_handle,
            &make_ev(DeployStage::Preparing, Some(2.0), Some("Checking local runtime")),
        );
        if *cancel_rx.borrow() {
            return Err(AppError::Message("Deploy cancelled by user".into()));
        }

        let target_ctx = recipe
            .context_policy
            .min_tokens
            .max(MIN_CODING_CONTEXT_TOKENS);

        let endpoint_url = match recipe.engine {
            LocalEngine::Ollama => {
                let ollama_url = self.ollama_base_url.trim_end_matches('/').to_string();
                let client = build_no_proxy_client(Duration::from_secs(3600));
                if client
                    .get(format!("{ollama_url}/api/version"))
                    .send()
                    .await
                    .is_err()
                {
                    return Err(AppError::Message(format!(
                        "Ollama service is not reachable at {ollama_url}. Launch Ollama and try again."
                    )));
                }

                emit_progress(
                    &app_handle,
                    &make_ev(
                        DeployStage::Downloading,
                        Some(5.0),
                        Some(&format!("Pulling {}", recipe.artifact.repo)),
                    ),
                );

                let mut resp = client
                    .post(format!("{ollama_url}/api/pull"))
                    .json(&serde_json::json!({
                        "model": recipe.artifact.repo,
                        "stream": true
                    }))
                    .send()
                    .await
                    .map_err(|e| AppError::Message(format!("Failed to pull Ollama model: {e}")))?;

                if !resp.status().is_success() {
                    let text = resp.text().await.unwrap_or_default();
                    return Err(AppError::Message(format!("Ollama pull error: {text}")));
                }

                let mut buf = Vec::new();
                loop {
                    tokio::select! {
                        changed = cancel_rx.changed() => {
                            if changed.is_ok() && *cancel_rx.borrow() {
                                return Err(AppError::Message("Deploy cancelled by user".into()));
                            }
                        }
                        chunk_res = resp.chunk() => {
                            match chunk_res {
                                Ok(Some(bytes)) => {
                                    buf.extend_from_slice(&bytes);
                                    while let Some(pos) = buf.iter().position(|&b| b == b'\n') {
                                        let line_bytes: Vec<u8> = buf.drain(..=pos).collect();
                                        let line = String::from_utf8_lossy(&line_bytes);
                                        let trimmed = line.trim();
                                        if trimmed.is_empty() {
                                            continue;
                                        }
                                        if let Ok(parsed) = serde_json::from_str::<OllamaPullChunk>(trimmed) {
                                            if let Some(err) = parsed.error {
                                                return Err(AppError::Message(err));
                                            }
                                            let pct = match (parsed.completed, parsed.total) {
                                                (Some(c), Some(t)) if t > 0 => {
                                                    Some(((c as f64 / t as f64) * 80.0 + 5.0).min(85.0))
                                                }
                                                _ => None,
                                            };
                                            emit_progress(
                                                &app_handle,
                                                &make_ev(
                                                    DeployStage::Downloading,
                                                    pct,
                                                    parsed.status.as_deref(),
                                                ),
                                            );
                                        }
                                    }
                                }
                                Ok(None) => break,
                                Err(e) => return Err(AppError::Message(format!("Download stream interrupted: {e}"))),
                            }
                        }
                    }
                }

                if *cancel_rx.borrow() {
                    return Err(AppError::Message("Deploy cancelled by user".into()));
                }

                emit_progress(
                    &app_handle,
                    &make_ev(
                        DeployStage::Configuring,
                        Some(88.0),
                        Some("Configuring coding context window"),
                    ),
                );
                let upgraded = self
                    .upgrade_ollama_context(&ollama_url, &recipe.artifact.repo, target_ctx)
                    .await?;
                upsert_persisted_service(PersistedServiceRecord {
                    source_id: upgraded.new_source_id,
                    device_id: req.device_id.clone(),
                    display_name: display_name.clone(),
                    served_name: upgraded.new_served_name,
                    model_id: Some(model_id.clone()),
                    engine: LocalEngine::Ollama,
                    endpoint_url: ollama_url.clone(),
                    effective_context: upgraded.effective_context,
                    weight_gb: recipe.artifact.weight_gb,
                    managed: true,
                    keep_alive: true,
                    recipe_id: Some(recipe.recipe_id.clone()),
                })?;
                ollama_url
            }
            LocalEngine::Mlx | LocalEngine::LlamaCpp => {
                let port = allocate_loopback_port(if recipe.engine == LocalEngine::Mlx {
                    47100
                } else {
                    48100
                })?;
                let endpoint_url = format!("http://127.0.0.1:{port}");
                emit_progress(
                    &app_handle,
                    &make_ev(
                        DeployStage::Starting,
                        Some(60.0),
                        Some(&format!("Starting {} runtime", recipe.engine.as_str())),
                    ),
                );

                self.spawn_managed_runtime(
                    &source_id,
                    recipe.engine,
                    &recipe.artifact.repo,
                    port,
                    target_ctx,
                    req.keep_alive,
                )
                .await?;

                emit_progress(
                    &app_handle,
                    &make_ev(
                        DeployStage::Verifying,
                        Some(90.0),
                        Some("Waiting for health check"),
                    ),
                );
                self.wait_for_openai_health(&endpoint_url, &mut cancel_rx)
                    .await?;

                upsert_persisted_service(PersistedServiceRecord {
                    source_id: source_id.clone(),
                    device_id: req.device_id.clone(),
                    display_name: display_name.clone(),
                    served_name: served_name.clone(),
                    model_id: Some(model_id.clone()),
                    engine: recipe.engine,
                    endpoint_url: endpoint_url.clone(),
                    effective_context: target_ctx,
                    weight_gb: recipe.artifact.weight_gb,
                    managed: true,
                    keep_alive: req.keep_alive,
                    recipe_id: Some(recipe.recipe_id.clone()),
                })?;
                endpoint_url
            }
            other => {
                return Err(AppError::InvalidInput(format!(
                    "One-click local deploy supports ollama/mlx/llama_cpp in M1; got '{}'",
                    other.as_str()
                )));
            }
        };

        if !req.bind_tools.is_empty() {
            emit_progress(
                &app_handle,
                &make_ev(
                    DeployStage::Verifying,
                    Some(96.0),
                    Some("Binding selected coding tools"),
                ),
            );
            let svc = LocalServiceDto {
                source_id,
                device_id: req.device_id,
                display_name,
                served_name,
                model_id: Some(model_id),
                engine: recipe.engine,
                engine_version: None,
                status: ServiceStatus::Running,
                endpoint_url,
                effective_context: target_ctx,
                needs_context_upgrade: false,
                measured_tok_s: None,
                weight_gb: recipe.artifact.weight_gb,
                managed: true,
                keep_alive: req.keep_alive,
                removable: true,
                supports_anthropic: recipe.engine.supports_anthropic(),
                bound_tools: Vec::new(),
            };
            apply_bindings_for_service(&state, &svc, &req.bind_tools)?;
        }

        Ok(())
    }

    async fn spawn_managed_runtime(
        &self,
        source_id: &str,
        engine: LocalEngine,
        repo_or_model: &str,
        port: u16,
        target_ctx: u32,
        keep_alive: bool,
    ) -> Result<(), AppError> {
        let local_dev = probe_local_device();
        let avail = local_dev
            .engines
            .iter()
            .find(|e| e.engine == engine && e.installed);

        let mut cmd = match engine {
            LocalEngine::Mlx => {
                let exe = avail
                    .and_then(|e| e.executable_path.as_deref())
                    .ok_or_else(|| {
                        AppError::Message("mlx_lm runtime is not installed on this device".into())
                    })?;
                let mut c = if exe.ends_with("python3") {
                    let mut py = tokio::process::Command::new(exe);
                    py.args(["-m", "mlx_lm.server"]);
                    py
                } else {
                    tokio::process::Command::new(exe)
                };
                c.args([
                    "--model",
                    repo_or_model,
                    "--host",
                    "127.0.0.1",
                    "--port",
                    &port.to_string(),
                ]);
                c
            }
            LocalEngine::LlamaCpp => {
                let exe = avail
                    .and_then(|e| e.executable_path.as_deref())
                    .ok_or_else(|| {
                        AppError::Message("llama-server is not installed on this device".into())
                    })?;
                let mut c = tokio::process::Command::new(exe);
                c.args([
                    "-hf",
                    repo_or_model,
                    "--host",
                    "127.0.0.1",
                    "--port",
                    &port.to_string(),
                    "-c",
                    &target_ctx.to_string(),
                    "--jinja",
                    "-fa",
                ]);
                c
            }
            other => {
                return Err(AppError::InvalidInput(format!(
                    "Managed runtime spawn does not support engine '{}'",
                    other.as_str()
                )));
            }
        };

        cmd.stdin(Stdio::null())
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

        let mut child = wrap.spawn().map_err(|e| {
            AppError::Message(format!("Failed to start {} runtime: {e}", engine.as_str()))
        })?;

        if let Some(stderr) = child.inner_mut().stderr.take() {
            let sid = source_id.to_string();
            tokio::spawn(async move {
                let mut reader = tokio::io::BufReader::new(stderr).lines();
                while let Ok(Some(line)) = reader.next_line().await {
                    log::debug!("[local_models:{sid}] {line}");
                }
            });
        }

        let mut guard = self.children.lock().await;
        if let Some(mut old) = guard.remove(source_id) {
            let _ = old.child.start_kill();
        }
        guard.insert(
            source_id.to_string(),
            RunningChild {
                source_id: source_id.to_string(),
                keep_alive,
                child,
            },
        );
        Ok(())
    }

    async fn wait_for_openai_health(
        &self,
        endpoint_url: &str,
        cancel_rx: &mut watch::Receiver<bool>,
    ) -> Result<(), AppError> {
        let client = build_no_proxy_client(Duration::from_secs(2));
        let health_url = format!("{endpoint_url}/v1/models");
        for _ in 0..90 {
            if *cancel_rx.borrow() {
                return Err(AppError::Message("Deploy cancelled by user".into()));
            }
            if let Ok(resp) = client.get(&health_url).send().await {
                if resp.status().is_success() {
                    return Ok(());
                }
            }
            tokio::select! {
                _ = cancel_rx.changed() => {
                    if *cancel_rx.borrow() {
                        return Err(AppError::Message("Deploy cancelled by user".into()));
                    }
                }
                _ = tokio::time::sleep(Duration::from_secs(1)) => {}
            }
        }
        Err(AppError::Message(format!(
            "Timed out waiting for runtime health check at {health_url}"
        )))
    }

    pub async fn start_service(&self, source_id: &str) -> Result<(), AppError> {
        let records = load_persisted_services();
        let Some(rec) = records.into_iter().find(|r| r.source_id == source_id) else {
            return Err(AppError::InvalidInput(format!(
                "No persisted managed configuration for service '{source_id}'"
            )));
        };
        if rec.engine == LocalEngine::Ollama {
            return Ok(());
        }
        let port = super::domain::LoopbackUrl::parse(&rec.endpoint_url)
            .map(|u| u.port().get())
            .unwrap_or_else(|_| allocate_loopback_port(47100).unwrap_or(47100));
        self.spawn_managed_runtime(
            &rec.source_id,
            rec.engine,
            &rec.served_name,
            port,
            rec.effective_context.max(MIN_CODING_CONTEXT_TOKENS),
            rec.keep_alive,
        )
        .await
    }

    pub async fn stop_service(&self, source_id: &str) -> Result<(), AppError> {
        let mut guard = self.children.lock().await;
        if let Some(mut running) = guard.remove(source_id) {
            let _ = running.child.start_kill();
            let _ = tokio::time::timeout(
                Duration::from_secs(3),
                Box::into_pin(running.child.wait()),
            )
            .await;
            return Ok(());
        }
        drop(guard);

        let persisted = load_persisted_services();
        let resolved = persisted
            .into_iter()
            .find(|r| r.source_id == source_id && r.engine == LocalEngine::Ollama)
            .map(|r| {
                let endpoint = if r.endpoint_url.trim().is_empty() {
                    self.ollama_base_url.clone()
                } else {
                    r.endpoint_url
                };
                (endpoint, r.served_name)
            });

        let client = build_no_proxy_client(Duration::from_secs(10));
        let target = match resolved {
            Some(pair) => Some(pair),
            None => {
                let (_, models) = probe_ollama(&client, &self.ollama_base_url).await;
                models.into_iter().find_map(|m| {
                    let sid = SourceId::from_parts(LocalEngine::Ollama, "local", &m.name);
                    (sid.as_str() == source_id).then(|| (self.ollama_base_url.clone(), m.name))
                })
            }
        };

        if let Some((endpoint_url, served_name)) = target {
            let generate_url = format!("{}/api/generate", endpoint_url.trim_end_matches('/'));
            let resp = client
                .post(&generate_url)
                .json(&serde_json::json!({
                    "model": served_name,
                    "keep_alive": 0
                }))
                .send()
                .await
                .map_err(|e| {
                    AppError::Message(format!(
                        "Failed to unload Ollama model '{served_name}': {e}"
                    ))
                })?;
            if !resp.status().is_success() {
                let body = resp.text().await.unwrap_or_default();
                return Err(AppError::Message(format!(
                    "Ollama unload failed for '{served_name}': {body}"
                )));
            }
        }
        Ok(())
    }

    pub async fn remove_service(
        &self,
        state: &AppState,
        source_id: &str,
        delete_weights: bool,
    ) -> Result<(), AppError> {
        let _ = self.stop_service(source_id).await;
        let services = discover_services(&state.db, "local").await?;
        if let Some(svc) = services.iter().find(|s| s.source_id == source_id) {
            let _ = apply_bindings_for_service(state, svc, &[]);
            if delete_weights && svc.engine == LocalEngine::Ollama {
                let client = build_no_proxy_client(Duration::from_secs(10));
                let del_url = format!("{}/api/delete", svc.endpoint_url.trim_end_matches('/'));
                let _ = client
                    .delete(del_url)
                    .json(&serde_json::json!({ "model": svc.served_name }))
                    .send()
                    .await;
            }
        }
        let _ = remove_persisted_service(source_id)?;
        Ok(())
    }

    pub async fn set_keep_alive(&self, source_id: &str, keep_alive: bool) -> Result<(), AppError> {
        if let Some(entry) = self.children.lock().await.get_mut(source_id) {
            entry.keep_alive = keep_alive;
        }
        let mut records = load_persisted_services();
        if let Some(rec) = records.iter_mut().find(|r| r.source_id == source_id) {
            rec.keep_alive = keep_alive;
            super::discovery::save_persisted_services(&records)?;
        }
        Ok(())
    }

    pub async fn shutdown_non_keepalive(&self) {
        let mut guard = self.children.lock().await;
        let to_stop: Vec<String> = guard
            .iter()
            .filter_map(|(id, child)| (!child.keep_alive).then(|| id.clone()))
            .collect();
        for id in to_stop {
            if let Some(mut running) = guard.remove(&id) {
                log::info!(
                    "Stopping non-keep-alive local model runtime: {}",
                    running.source_id
                );
                let _ = running.child.start_kill();
                let _ = tokio::time::timeout(
                    Duration::from_secs(2),
                    Box::into_pin(running.child.wait()),
                )
                .await;
            }
        }
    }
}
