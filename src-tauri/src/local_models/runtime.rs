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
use super::domain::{
    estimate_vram, select_free_gpus_for_tp_budget, ContextTokens, EngineRuntimeClass, GpuSlot,
    KvDtype, ServedName, SourceId, GIB_BYTES, MIN_CODING_CONTEXT_TOKENS,
};
use super::engine_installer::{ensure_local_engine_ready, managed_llama_server_path};
use super::gguf_downloader::download_gguf_recipe;
use super::hardware::{
    load_nodes_state, probe_local_device, probe_ssh_device_snapshot, resolve_binary_path,
};
use super::provider_upsert::{apply_bindings_for_service, ensure_local_proxy_takeover};
use super::ssh_deploy::{
    check_remote_disk_space, container_name_for_source, container_port_for_engine,
    launch_remote_docker_container, open_ssh_tunnel, probe_remote_hf_cache_dir,
    pull_remote_docker_image, query_remote_container_port, read_remote_container_logs_tail,
    remote_cache_dir_bytes, remote_container_state, remote_image_exists,
    remove_remote_managed_container, resolve_docker_image, start_remote_managed_container,
    stop_remote_managed_container, RemoteDockerLaunchSpec,
};
use super::types::{
    DeployProgressEvent, DeployRequest, DeployStage, DeployStartResponse, LocalEngine,
    LocalServiceDto, ServiceStatus, UpgradeContextResult,
};
use super::CancellationToken;
use std::path::{Path, PathBuf};

pub const DEPLOY_PROGRESS_EVENT: &str = "local-models://deploy-progress";
const DEFAULT_OLLAMA_BASE_URL: &str = "http://127.0.0.1:11434";

struct RunningChild {
    source_id: String,
    keep_alive: bool,
    is_remote: bool,
    ssh_target: Option<String>,
    remote_container_name: Option<String>,
    tunnel_cancel: Option<watch::Sender<bool>>,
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
                recipe
                    .context_policy
                    .min_tokens
                    .max(MIN_CODING_CONTEXT_TOKENS),
            )
        } else {
            recipe.artifact.repo.clone()
        };
        let is_remote = req.device_id != "local";
        let host_slug = if is_remote {
            req.device_id.as_str()
        } else {
            "local"
        };
        let source_id = SourceId::from_parts(recipe.engine, host_slug, &served_name)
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
        let model_clone = model.clone();
        let model_id = model.model_id.clone();
        let recipe_clone = recipe.clone();
        let cancel_status_rx = cancel_rx.clone();

        tokio::spawn(async move {
            let mut active_guard = ActiveSourceGuard {
                active_sources: mgr.active_sources.clone(),
                source_id: source_id.clone(),
            };

            let outcome = mgr
                .execute_deploy_job(DeployJobContext {
                    state,
                    app_handle: app_handle.clone(),
                    job_id: job_id.clone(),
                    req,
                    target_ctx: recipe_clone
                        .context_policy
                        .min_tokens
                        .max(MIN_CODING_CONTEXT_TOKENS),
                    model: model_clone,
                    recipe: recipe_clone.clone(),
                    served_name,
                    source_id: source_id.clone(),
                    cancel: CancellationToken::from_watch(cancel_rx.clone()),
                    cancel_rx,
                })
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
}

struct DeployJobContext {
    state: AppState,
    app_handle: Option<AppHandle>,
    job_id: String,
    req: DeployRequest,
    model: super::catalog::CatalogModel,
    recipe: super::catalog::CatalogRecipe,
    served_name: String,
    source_id: String,
    target_ctx: u32,
    cancel: CancellationToken,
    cancel_rx: watch::Receiver<bool>,
}

impl DeployJobContext {
    fn emit(&self, stage: DeployStage, pct: Option<f64>, msg: Option<&str>) {
        emit_progress(
            &self.app_handle,
            &DeployProgressEvent {
                job_id: self.job_id.clone(),
                model_id: self.model.model_id.clone(),
                recipe_id: self.recipe.recipe_id.clone(),
                engine: self.recipe.engine,
                source_id: self.source_id.clone(),
                stage,
                progress_pct: pct,
                message: msg.map(str::to_string),
                error: None,
            },
        );
    }
}

impl LocalRuntimeManager {
    async fn execute_deploy_job(&self, mut ctx: DeployJobContext) -> Result<(), AppError> {
        ctx.emit(DeployStage::Preparing, Some(2.0), Some("Checking runtime"));
        if ctx.cancel.is_cancelled() {
            return Err(AppError::Message("Deploy cancelled by user".into()));
        }

        let (endpoint_url, is_remote, ssh_target_out, gpu_indices_out) =
            if ctx.req.device_id != "local" {
                let (ep, target, gpus) = self.deploy_remote_ssh(&mut ctx).await?;
                (ep, true, Some(target), gpus)
            } else {
                let ep = self.deploy_local(&mut ctx).await?;
                (ep, false, None, Vec::new())
            };

        if !ctx.req.bind_tools.is_empty() {
            ctx.emit(
                DeployStage::Verifying,
                Some(96.0),
                Some("Binding selected coding tools"),
            );
            let svc = LocalServiceDto {
                source_id: ctx.source_id,
                device_id: ctx.req.device_id,
                display_name: ctx.model.display_name,
                served_name: ctx.served_name,
                model_id: Some(ctx.model.model_id),
                engine: ctx.recipe.engine,
                engine_version: None,
                status: ServiceStatus::Running,
                endpoint_url,
                effective_context: ctx.target_ctx,
                needs_context_upgrade: false,
                measured_tok_s: None,
                weight_gb: ctx.recipe.artifact.weight_gb,
                managed: true,
                keep_alive: ctx.req.keep_alive,
                removable: true,
                supports_anthropic: ctx.recipe.engine.supports_anthropic(),
                is_remote,
                ssh_target: ssh_target_out,
                gpu_indices: gpu_indices_out,
                bound_tools: Vec::new(),
            };
            let (bound_tools, mut bind_warnings) =
                apply_bindings_for_service(&ctx.state, &svc, &ctx.req.bind_tools)?;
            ensure_local_proxy_takeover(&ctx.state, &bound_tools, &mut bind_warnings).await;
            for warning in bind_warnings {
                log::warn!("[local_models] post-deploy bind warning: {warning}");
            }
        }

        Ok(())
    }

    async fn deploy_local(&self, ctx: &mut DeployJobContext) -> Result<String, AppError> {
        match ctx.recipe.engine {
            LocalEngine::Ollama => {
                if self.ollama_base_url == DEFAULT_OLLAMA_BASE_URL {
                    ensure_local_engine_ready(LocalEngine::Ollama, &ctx.cancel, |pct, msg| {
                        ctx.emit(DeployStage::InstallingEngine, pct, Some(msg));
                    })
                    .await?;
                }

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

                ctx.emit(
                    DeployStage::Downloading,
                    Some(5.0),
                    Some(&format!("Pulling {}", ctx.recipe.artifact.repo)),
                );

                let mut resp = client
                    .post(format!("{ollama_url}/api/pull"))
                    .json(&serde_json::json!({
                        "model": ctx.recipe.artifact.repo,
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
                        changed = ctx.cancel_rx.changed() => {
                            if changed.is_ok() && *ctx.cancel_rx.borrow() {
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
                                            ctx.emit(
                                                DeployStage::Downloading,
                                                pct,
                                                parsed.status.as_deref(),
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

                if ctx.cancel.is_cancelled() {
                    return Err(AppError::Message("Deploy cancelled by user".into()));
                }

                ctx.emit(
                    DeployStage::Configuring,
                    Some(88.0),
                    Some("Configuring coding context window"),
                );
                let upgraded = self
                    .upgrade_ollama_context(&ollama_url, &ctx.recipe.artifact.repo, ctx.target_ctx)
                    .await?;
                upsert_persisted_service(PersistedServiceRecord {
                    source_id: upgraded.new_source_id,
                    device_id: ctx.req.device_id.clone(),
                    display_name: ctx.model.display_name.clone(),
                    served_name: upgraded.new_served_name,
                    model_id: Some(ctx.model.model_id.clone()),
                    engine: LocalEngine::Ollama,
                    endpoint_url: ollama_url.clone(),
                    effective_context: upgraded.effective_context,
                    weight_gb: ctx.recipe.artifact.weight_gb,
                    managed: true,
                    keep_alive: true,
                    recipe_id: Some(ctx.recipe.recipe_id.clone()),
                    is_remote: false,
                    ssh_target: None,
                    remote_container_name: None,
                    remote_port: None,
                    gpu_indices: Vec::new(),
                    local_model_path: None,
                    pid: None,
                })?;
                Ok(ollama_url)
            }
            LocalEngine::LlamaCpp => {
                ensure_local_engine_ready(LocalEngine::LlamaCpp, &ctx.cancel, |pct, msg| {
                    ctx.emit(DeployStage::InstallingEngine, pct, Some(msg));
                })
                .await?;

                let model_path = download_gguf_recipe(
                    &ctx.model.model_id,
                    &ctx.recipe.recipe_id,
                    &ctx.recipe.artifact.repo,
                    ctx.recipe.artifact.file_pattern.as_deref(),
                    None,
                    &ctx.cancel,
                    |pct, msg| {
                        ctx.emit(DeployStage::Downloading, pct, Some(msg));
                    },
                )
                .await?;

                let port = allocate_loopback_port(48100)?;
                let endpoint_url = format!("http://127.0.0.1:{port}");
                ctx.emit(
                    DeployStage::Starting,
                    Some(84.0),
                    Some("Starting llama-server runtime"),
                );

                let pid = self
                    .spawn_managed_llama_server(
                        &ctx.source_id,
                        &model_path,
                        &ctx.served_name,
                        port,
                        ctx.target_ctx,
                        ctx.req.keep_alive,
                    )
                    .await?;

                ctx.emit(
                    DeployStage::Verifying,
                    Some(92.0),
                    Some("Waiting for health check"),
                );
                if let Err(err) = self
                    .wait_for_openai_health(&endpoint_url, &mut ctx.cancel_rx, 90)
                    .await
                {
                    let _ = self.stop_service(&ctx.source_id).await;
                    return Err(err);
                }

                upsert_persisted_service(PersistedServiceRecord {
                    source_id: ctx.source_id.clone(),
                    device_id: ctx.req.device_id.clone(),
                    display_name: ctx.model.display_name.clone(),
                    served_name: ctx.served_name.clone(),
                    model_id: Some(ctx.model.model_id.clone()),
                    engine: LocalEngine::LlamaCpp,
                    endpoint_url: endpoint_url.clone(),
                    effective_context: ctx.target_ctx,
                    weight_gb: ctx.recipe.artifact.weight_gb,
                    managed: true,
                    keep_alive: ctx.req.keep_alive,
                    recipe_id: Some(ctx.recipe.recipe_id.clone()),
                    is_remote: false,
                    ssh_target: None,
                    remote_container_name: None,
                    remote_port: None,
                    gpu_indices: Vec::new(),
                    local_model_path: Some(model_path.to_string_lossy().to_string()),
                    pid,
                })?;
                Ok(endpoint_url)
            }
            LocalEngine::Mlx => {
                ensure_local_engine_ready(LocalEngine::Mlx, &ctx.cancel, |pct, msg| {
                    ctx.emit(DeployStage::InstallingEngine, pct, Some(msg));
                })
                .await?;

                let port = allocate_loopback_port(47100)?;
                let endpoint_url = format!("http://127.0.0.1:{port}");
                ctx.emit(
                    DeployStage::Starting,
                    Some(60.0),
                    Some("Starting mlx runtime"),
                );

                let pid = self
                    .spawn_managed_runtime(
                        &ctx.source_id,
                        LocalEngine::Mlx,
                        &ctx.recipe.artifact.repo,
                        port,
                        ctx.target_ctx,
                        ctx.req.keep_alive,
                    )
                    .await?;

                ctx.emit(
                    DeployStage::Verifying,
                    Some(90.0),
                    Some("Waiting for health check"),
                );
                if let Err(err) = self
                    .wait_for_openai_health(&endpoint_url, &mut ctx.cancel_rx, 90)
                    .await
                {
                    let _ = self.stop_service(&ctx.source_id).await;
                    return Err(err);
                }

                upsert_persisted_service(PersistedServiceRecord {
                    source_id: ctx.source_id.clone(),
                    device_id: ctx.req.device_id.clone(),
                    display_name: ctx.model.display_name.clone(),
                    served_name: ctx.served_name.clone(),
                    model_id: Some(ctx.model.model_id.clone()),
                    engine: LocalEngine::Mlx,
                    endpoint_url: endpoint_url.clone(),
                    effective_context: ctx.target_ctx,
                    weight_gb: ctx.recipe.artifact.weight_gb,
                    managed: true,
                    keep_alive: ctx.req.keep_alive,
                    recipe_id: Some(ctx.recipe.recipe_id.clone()),
                    is_remote: false,
                    ssh_target: None,
                    remote_container_name: None,
                    remote_port: None,
                    gpu_indices: Vec::new(),
                    local_model_path: None,
                    pid,
                })?;
                Ok(endpoint_url)
            }
            other => Err(AppError::InvalidInput(format!(
                "Local desktop deploy supports ollama/mlx/llama_cpp; '{}' requires an SSH Linux NVIDIA GPU host",
                other.as_str()
            ))),
        }
    }

    async fn deploy_remote_ssh(
        &self,
        ctx: &mut DeployJobContext,
    ) -> Result<(String, String, Vec<u32>), AppError> {
        if !matches!(ctx.recipe.engine, LocalEngine::Sglang | LocalEngine::Vllm) {
            return Err(AppError::InvalidInput(format!(
                "Remote SSH GPU deployment supports sglang and vllm; got '{}'",
                ctx.recipe.engine.as_str()
            )));
        }

        let nodes_state = load_nodes_state();
        let ssh_node = nodes_state
            .ssh_nodes
            .into_iter()
            .find(|n| n.device_id == ctx.req.device_id)
            .ok_or_else(|| {
                AppError::InvalidInput(format!("Unknown SSH device '{}'", ctx.req.device_id))
            })?;
        let ssh_target = ssh_node.target.clone();
        let ssh_display = ssh_node.display_name.clone();
        let dev_id = ctx.req.device_id.clone();

        ctx.emit(
            DeployStage::Preparing,
            Some(10.0),
            Some("Probing remote GPU availability"),
        );
        let probe_target = ssh_target.clone();
        let snapshot = tokio::task::spawn_blocking(move || {
            probe_ssh_device_snapshot(&dev_id, &probe_target, Some(&ssh_display))
        })
        .await
        .map_err(|e| AppError::Message(format!("Remote GPU probe task failed: {e}")))??;
        let remote_dev = snapshot.device;

        if remote_dev.gpus.is_empty() {
            return Err(AppError::Message(format!(
                "No NVIDIA GPUs detected on SSH host '{ssh_target}'"
            )));
        }
        let engine_ready = remote_dev
            .engines
            .iter()
            .any(|e| e.engine == ctx.recipe.engine && e.installed);
        if !engine_ready {
            let reason = remote_dev.runtime_warning.unwrap_or_else(|| {
                format!(
                    "Docker + NVIDIA runtime is required on '{ssh_target}' to deploy {}",
                    ctx.recipe.engine.as_str()
                )
            });
            return Err(AppError::Message(reason));
        }

        let gpu_slots: Vec<GpuSlot> = remote_dev
            .gpus
            .iter()
            .map(|g| GpuSlot {
                index: g.index,
                total_vram_gb: g.total_vram_gb,
                free_vram_gb: g.free_vram_gb,
                in_use_by_external: g.in_use_by_external,
            })
            .collect();
        let kv_dtype = ctx
            .recipe
            .context_policy
            .preferred_kv_dtypes
            .first()
            .map(|s| KvDtype::from_str_loose(s))
            .unwrap_or(KvDtype::Q8);
        let weight_bytes = (ctx.recipe.artifact.weight_gb * (GIB_BYTES as f64)).round() as u64;
        let ctx_tok = ContextTokens::new(ctx.target_ctx).unwrap_or(ContextTokens::K64);
        let supported_tp = ctx
            .recipe
            .launch_template
            .as_ref()
            .map(|lt| lt.supported_tp_degrees.as_slice())
            .unwrap_or(&[]);
        let kv_arch = ctx.model.kv_arch();
        let gpu_indices = select_free_gpus_for_tp_budget(&gpu_slots, supported_tp, |tp| {
            let est = estimate_vram(
                &super::domain::VramBudgetParams {
                    weight_bytes,
                    kv_arch,
                    kv: kv_dtype,
                    tp,
                    runtime_class: EngineRuntimeClass::CudaPaged,
                    budget_bytes: u64::MAX,
                },
                ctx_tok,
                1,
            );
            ((est.total_bytes as f64 / GIB_BYTES as f64) * 10.0).ceil() / 10.0
        })?;
        let gpu_uuids: Vec<String> = gpu_indices
            .iter()
            .filter_map(|idx| remote_dev.gpus.iter().find(|g| g.index == *idx))
            .filter_map(|g| g.gpu_uuid.clone())
            .collect();
        let gpu_memory_utilization = gpu_indices
            .iter()
            .filter_map(|idx| remote_dev.gpus.iter().find(|g| g.index == *idx))
            .filter(|g| g.total_vram_gb > 0.0)
            .map(|g| (g.free_vram_gb / g.total_vram_gb) * 0.90)
            .fold(0.88_f64, f64::min)
            .clamp(0.70, 0.88);

        if ctx.cancel.is_cancelled() {
            return Err(AppError::Message("Deploy cancelled by user".into()));
        }

        ctx.emit(
            DeployStage::Configuring,
            Some(22.0),
            Some(&format!(
                "Scheduled GPUs {:?}; checking remote storage & image",
                gpu_indices
            )),
        );

        let local_port = allocate_loopback_port(if ctx.recipe.engine == LocalEngine::Sglang {
            30000
        } else {
            49100
        })?;
        let hf_cache_host_dir =
            probe_remote_hf_cache_dir(&ssh_target, ssh_node.cache_dir.as_deref()).await?;
        let image = resolve_docker_image(
            ctx.recipe.engine,
            ctx.recipe.launch_template.as_ref(),
            ssh_node.registry_mirror.as_deref(),
        );
        let has_image = remote_image_exists(&ssh_target, &image)
            .await
            .unwrap_or(false);
        check_remote_disk_space(
            &ssh_target,
            snapshot.docker_root_dir.as_deref(),
            hf_cache_host_dir.as_deref(),
            !has_image,
            ctx.recipe.artifact.weight_gb,
        )
        .await?;

        if !has_image {
            pull_remote_docker_image(&ssh_target, &image, &ctx.cancel, |pct, msg| {
                ctx.emit(DeployStage::Downloading, pct, Some(msg));
            })
            .await?;
        }

        let container_name = container_name_for_source(&ctx.source_id);
        let hf_endpoint = ssh_node
            .hf_endpoint
            .clone()
            .or_else(|| std::env::var("HF_ENDPOINT").ok());
        let http_proxy = std::env::var("HTTPS_PROXY")
            .ok()
            .or_else(|| std::env::var("HTTP_PROXY").ok());
        let hf_token = std::env::var("HF_TOKEN").ok();

        ctx.emit(
            DeployStage::Starting,
            Some(45.0),
            Some(&format!(
                "Launching {} container on {ssh_target}",
                ctx.recipe.engine.as_str()
            )),
        );

        let launch_spec = RemoteDockerLaunchSpec {
            source_id: ctx.source_id.clone(),
            engine: ctx.recipe.engine,
            model_repo: ctx.recipe.artifact.repo.clone(),
            container_name: container_name.clone(),
            remote_port: None,
            context_tokens: ctx.target_ctx,
            gpu_indices: gpu_indices.clone(),
            gpu_uuids,
            hf_cache_host_dir: hf_cache_host_dir.clone(),
            remote_uid_gid: snapshot.uid_gid,
            hf_endpoint,
            http_proxy,
            hf_token,
            registry_mirror: ssh_node.registry_mirror.clone(),
            gpu_memory_utilization: Some(gpu_memory_utilization),
            launch_template: ctx.recipe.launch_template.clone(),
        };
        let launched =
            launch_remote_docker_container(&ssh_target, &launch_spec, &ctx.cancel).await?;
        let remote_port = launched.remote_port;

        if let Err(err) = self
            .attach_supervised_remote_tunnel(
                RemoteTunnelSpec {
                    source_id: &ctx.source_id,
                    ssh_target: &ssh_target,
                    container_name: &container_name,
                    engine: ctx.recipe.engine,
                    local_port,
                    remote_port,
                    keep_alive: ctx.req.keep_alive,
                },
                &ctx.cancel,
            )
            .await
        {
            let _ = remove_remote_managed_container(&ssh_target, &container_name).await;
            return Err(err);
        }

        let endpoint_url = format!("http://127.0.0.1:{local_port}");
        ctx.emit(
            DeployStage::Verifying,
            Some(75.0),
            Some("Waiting for remote model server health check"),
        );

        if let Err(err) = self
            .wait_for_remote_openai_health(
                &endpoint_url,
                &ssh_target,
                &container_name,
                hf_cache_host_dir.as_deref(),
                &mut ctx.cancel_rx,
            )
            .await
        {
            self.kill_child_only(&ctx.source_id).await;
            let _ = remove_remote_managed_container(&ssh_target, &container_name).await;
            return Err(err);
        }

        upsert_persisted_service(PersistedServiceRecord {
            source_id: ctx.source_id.clone(),
            device_id: ctx.req.device_id.clone(),
            display_name: ctx.model.display_name.clone(),
            served_name: ctx.recipe.artifact.repo.clone(),
            model_id: Some(ctx.model.model_id.clone()),
            engine: ctx.recipe.engine,
            endpoint_url: endpoint_url.clone(),
            effective_context: ctx.target_ctx,
            weight_gb: ctx.recipe.artifact.weight_gb,
            managed: true,
            keep_alive: ctx.req.keep_alive,
            recipe_id: Some(ctx.recipe.recipe_id.clone()),
            is_remote: true,
            ssh_target: Some(ssh_target.clone()),
            remote_container_name: Some(container_name),
            remote_port: Some(remote_port),
            gpu_indices: gpu_indices.clone(),
            local_model_path: None,
            pid: None,
        })?;

        Ok((endpoint_url, ssh_target, gpu_indices))
    }
}

async fn terminate_running_child(mut running: RunningChild) {
    if let Some(tx) = running.tunnel_cancel.take() {
        let _ = tx.send(true);
    }
    #[cfg(unix)]
    if let Some(pid) = running.child.id() {
        if pid > 1 {
            unsafe {
                libc::kill(-(pid as i32), libc::SIGTERM);
            }
            if tokio::time::timeout(Duration::from_secs(3), Box::into_pin(running.child.wait()))
                .await
                .is_ok()
            {
                return;
            }
        }
    }
    let _ = running.child.start_kill();
    let _ = tokio::time::timeout(Duration::from_secs(3), Box::into_pin(running.child.wait())).await;
}

async fn terminate_detached_pid(pid: u32) {
    if pid <= 1 {
        return;
    }
    #[cfg(unix)]
    {
        unsafe {
            libc::kill(-(pid as i32), libc::SIGTERM);
        }
        for _ in 0..20 {
            let alive = unsafe { libc::kill(pid as i32, 0) } == 0;
            if !alive {
                return;
            }
            tokio::time::sleep(Duration::from_millis(150)).await;
        }
        unsafe {
            libc::kill(-(pid as i32), libc::SIGKILL);
        }
    }
    #[cfg(windows)]
    {
        let mut cmd = tokio::process::Command::new("taskkill");
        cmd.args(["/PID", &pid.to_string(), "/T", "/F"])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .creation_flags(0x08000000);
        let _ = tokio::time::timeout(Duration::from_secs(5), cmd.status()).await;
    }
}

fn spawn_command_for_runtime(
    mut cmd: tokio::process::Command,
    keep_alive: bool,
    label: &str,
) -> Result<Box<dyn TokioChildWrapper>, AppError> {
    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let mut wrap = TokioCommandWrap::from(cmd);
    if !keep_alive {
        wrap.wrap(KillOnDrop);
    }
    #[cfg(unix)]
    wrap.wrap(process_wrap::tokio::ProcessGroup::leader());
    #[cfg(windows)]
    {
        let mut flags = process_wrap::tokio::CreationFlags(Default::default());
        flags.0 .0 = if keep_alive {
            0x08000000 | 0x00000200
        } else {
            0x08000000
        };
        wrap.wrap(flags);
        if !keep_alive {
            wrap.wrap(process_wrap::tokio::JobObject);
        }
    }

    wrap.spawn()
        .map_err(|e| AppError::Message(format!("Failed to start {label} runtime: {e}")))
}

impl LocalRuntimeManager {
    async fn kill_child_only(&self, source_id: &str) {
        let removed = self.children.lock().await.remove(source_id);
        if let Some(running) = removed {
            terminate_running_child(running).await;
        }
    }

    async fn spawn_managed_llama_server(
        &self,
        source_id: &str,
        model_path: &Path,
        served_name: &str,
        port: u16,
        target_ctx: u32,
        keep_alive: bool,
    ) -> Result<Option<u32>, AppError> {
        let exe = managed_llama_server_path()
            .or_else(|| resolve_binary_path("llama-server").map(PathBuf::from))
            .ok_or_else(|| {
                AppError::Message(
                    "llama-server runtime binary is not available on this device".into(),
                )
            })?;
        let model_dir = model_path.parent().ok_or_else(|| {
            AppError::InvalidInput(format!(
                "GGUF model path '{}' has no parent directory",
                model_path.display()
            ))
        })?;
        let file_name = model_path
            .file_name()
            .and_then(|n| n.to_str())
            .ok_or_else(|| {
                AppError::InvalidInput(format!(
                    "GGUF model path '{}' has invalid filename",
                    model_path.display()
                ))
            })?;

        let mut cmd = tokio::process::Command::new(&exe);
        cmd.current_dir(model_dir).args([
            "-m",
            file_name,
            "--host",
            "127.0.0.1",
            "--port",
            &port.to_string(),
            "-c",
            &target_ctx.to_string(),
            "-np",
            "1",
            "-ngl",
            "99",
            "-fa",
            "on",
            "-ctk",
            "q8_0",
            "-ctv",
            "q8_0",
            "--jinja",
            "--alias",
            served_name,
        ]);

        let mut child = spawn_command_for_runtime(cmd, keep_alive, "llama_cpp")?;
        let pid = child.id();

        if let Some(stderr) = child.inner_mut().stderr.take() {
            let sid = source_id.to_string();
            tokio::spawn(async move {
                let mut reader = tokio::io::BufReader::new(stderr).lines();
                while let Ok(Some(line)) = reader.next_line().await {
                    log::debug!("[local_models:{sid}] {line}");
                }
            });
        }

        let previous = {
            let mut guard = self.children.lock().await;
            let prev = guard.remove(source_id);
            guard.insert(
                source_id.to_string(),
                RunningChild {
                    source_id: source_id.to_string(),
                    keep_alive,
                    is_remote: false,
                    ssh_target: None,
                    remote_container_name: None,
                    tunnel_cancel: None,
                    child,
                },
            );
            prev
        };
        if let Some(old) = previous {
            terminate_running_child(old).await;
        }
        Ok(pid)
    }

    async fn spawn_managed_runtime(
        &self,
        source_id: &str,
        engine: LocalEngine,
        repo_or_model: &str,
        port: u16,
        _target_ctx: u32,
        keep_alive: bool,
    ) -> Result<Option<u32>, AppError> {
        let local_dev = probe_local_device();
        let avail = local_dev
            .engines
            .iter()
            .find(|e| e.engine == engine && e.installed);

        let cmd = match engine {
            LocalEngine::Mlx => {
                let exe = avail
                    .and_then(|e| e.executable_path.as_deref())
                    .ok_or_else(|| {
                        AppError::Message("mlx_lm runtime is not installed on this device".into())
                    })?;
                let mut c = if exe.ends_with("python3")
                    || exe.ends_with("python.exe")
                    || exe.ends_with("python")
                {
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
            other => {
                return Err(AppError::InvalidInput(format!(
                    "Managed runtime spawn does not support engine '{}'",
                    other.as_str()
                )));
            }
        };

        let mut child = spawn_command_for_runtime(cmd, keep_alive, engine.as_str())?;
        let pid = child.id();

        if let Some(stderr) = child.inner_mut().stderr.take() {
            let sid = source_id.to_string();
            tokio::spawn(async move {
                let mut reader = tokio::io::BufReader::new(stderr).lines();
                while let Ok(Some(line)) = reader.next_line().await {
                    log::debug!("[local_models:{sid}] {line}");
                }
            });
        }

        let previous = {
            let mut guard = self.children.lock().await;
            let prev = guard.remove(source_id);
            guard.insert(
                source_id.to_string(),
                RunningChild {
                    source_id: source_id.to_string(),
                    keep_alive,
                    is_remote: false,
                    ssh_target: None,
                    remote_container_name: None,
                    tunnel_cancel: None,
                    child,
                },
            );
            prev
        };
        if let Some(old) = previous {
            terminate_running_child(old).await;
        }
        Ok(pid)
    }
}

struct RemoteTunnelSpec<'a> {
    source_id: &'a str,
    ssh_target: &'a str,
    container_name: &'a str,
    engine: LocalEngine,
    local_port: u16,
    remote_port: u16,
    keep_alive: bool,
}

impl LocalRuntimeManager {
    async fn attach_supervised_remote_tunnel(
        &self,
        spec: RemoteTunnelSpec<'_>,
        cancel: &CancellationToken,
    ) -> Result<(), AppError> {
        let initial_child =
            open_ssh_tunnel(spec.ssh_target, spec.local_port, spec.remote_port, cancel).await?;
        let (tunnel_tx, mut tunnel_rx) = watch::channel(false);

        let previous = {
            let mut guard = self.children.lock().await;
            let prev = guard.remove(spec.source_id);
            guard.insert(
                spec.source_id.to_string(),
                RunningChild {
                    source_id: spec.source_id.to_string(),
                    keep_alive: spec.keep_alive,
                    is_remote: true,
                    ssh_target: Some(spec.ssh_target.to_string()),
                    remote_container_name: Some(spec.container_name.to_string()),
                    tunnel_cancel: Some(tunnel_tx),
                    child: initial_child,
                },
            );
            prev
        };
        if let Some(old) = previous {
            terminate_running_child(old).await;
        }

        let children = self.children.clone();
        let source_id = spec.source_id.to_string();
        let ssh_target = spec.ssh_target.to_string();
        let container_name = spec.container_name.to_string();
        let container_port = container_port_for_engine(spec.engine)?;
        let local_port = spec.local_port;
        let mut active_remote_port = spec.remote_port;

        tokio::spawn(async move {
            let backoff_secs = [1_u64, 2, 5, 15];
            let mut failures = 0_usize;
            let mut last_healthy_since = std::time::Instant::now();

            loop {
                tokio::select! {
                    changed = tunnel_rx.changed() => {
                        if changed.is_err() || *tunnel_rx.borrow() {
                            break;
                        }
                    }
                    _ = tokio::time::sleep(Duration::from_secs(5)) => {}
                }
                if *tunnel_rx.borrow() {
                    break;
                }

                let exited = {
                    let mut guard = children.lock().await;
                    let Some(entry) = guard.get_mut(&source_id) else {
                        break;
                    };
                    match entry.child.try_wait() {
                        Ok(None) => false,
                        Ok(Some(_)) | Err(_) => true,
                    }
                };
                if !exited {
                    if last_healthy_since.elapsed() >= Duration::from_secs(30) {
                        failures = 0;
                    }
                    continue;
                }

                match remote_container_state(&ssh_target, &container_name).await {
                    Ok(Some(state)) if state == "running" => {}
                    _ => break,
                }

                if let Ok(live_port) =
                    query_remote_container_port(&ssh_target, &container_name, container_port).await
                {
                    active_remote_port = live_port;
                }

                let wait_secs = backoff_secs[failures.min(backoff_secs.len() - 1)];
                tokio::select! {
                    _ = tunnel_rx.changed() => {
                        if *tunnel_rx.borrow() {
                            break;
                        }
                    }
                    _ = tokio::time::sleep(Duration::from_secs(wait_secs)) => {}
                }
                if *tunnel_rx.borrow() {
                    break;
                }

                let stop_tok = CancellationToken::from_watch(tunnel_rx.clone());
                match open_ssh_tunnel(&ssh_target, local_port, active_remote_port, &stop_tok).await
                {
                    Ok(new_child) => {
                        let mut guard = children.lock().await;
                        if let Some(entry) = guard.get_mut(&source_id) {
                            entry.child = new_child;
                            last_healthy_since = std::time::Instant::now();
                            failures = 0;
                        } else {
                            break;
                        }
                    }
                    Err(err) => {
                        failures = failures.saturating_add(1);
                        log::debug!(
                            "[local_models:{source_id}] SSH tunnel reconnect attempt #{failures} failed: {err}"
                        );
                    }
                }
            }
        });

        Ok(())
    }

    async fn wait_for_openai_health(
        &self,
        endpoint_url: &str,
        cancel_rx: &mut watch::Receiver<bool>,
        max_attempts: u32,
    ) -> Result<(), AppError> {
        let client = build_no_proxy_client(Duration::from_secs(2));
        let health_url = format!("{endpoint_url}/v1/models");
        for _ in 0..max_attempts {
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

    async fn wait_for_remote_openai_health(
        &self,
        endpoint_url: &str,
        ssh_target: &str,
        container_name: &str,
        cache_dir: Option<&str>,
        cancel_rx: &mut watch::Receiver<bool>,
    ) -> Result<(), AppError> {
        let client = build_no_proxy_client(Duration::from_secs(2));
        let health_url = format!("{endpoint_url}/v1/models");
        let start = std::time::Instant::now();
        let mut last_progress = std::time::Instant::now();
        let mut last_cache_bytes = 0_u64;
        let mut last_logs_tail = String::new();
        let max_total = Duration::from_secs(1800);
        let stall_limit = Duration::from_secs(240);

        for attempt in 0_u32.. {
            if *cancel_rx.borrow() {
                return Err(AppError::Message("Deploy cancelled by user".into()));
            }
            if let Ok(resp) = client.get(&health_url).send().await {
                if resp.status().is_success() {
                    return Ok(());
                }
            }
            if start.elapsed() >= max_total {
                break;
            }
            if attempt > 0 && attempt % 5 == 0 {
                if let Ok(state_opt) = remote_container_state(ssh_target, container_name).await {
                    let exited = !matches!(state_opt.as_deref(), Some("running") | Some("created"));
                    let logs = read_remote_container_logs_tail(ssh_target, container_name).await;
                    if exited {
                        return Err(AppError::Message(if logs.is_empty() {
                            format!(
                                "Remote container '{container_name}' exited before becoming ready (state: {:?})",
                                state_opt
                            )
                        } else {
                            format!(
                                "Remote container '{container_name}' exited before becoming ready: {logs}"
                            )
                        }));
                    }
                    if !logs.is_empty() && logs != last_logs_tail {
                        last_logs_tail = logs;
                        last_progress = std::time::Instant::now();
                    }
                }
                if let Some(dir) = cache_dir {
                    if let Some(bytes) = remote_cache_dir_bytes(ssh_target, dir).await {
                        if bytes > last_cache_bytes {
                            last_cache_bytes = bytes;
                            last_progress = std::time::Instant::now();
                        }
                    }
                }
                if last_progress.elapsed() >= stall_limit {
                    return Err(AppError::Message(format!(
                        "Remote container '{container_name}' stalled with no download or startup progress for {}s: {last_logs_tail}",
                        stall_limit.as_secs()
                    )));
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
            "Timed out waiting for remote runtime health check at {health_url}"
        )))
    }

    pub async fn start_service(&self, source_id: &str) -> Result<(), AppError> {
        let records = load_persisted_services();
        let Some(mut rec) = records.into_iter().find(|r| r.source_id == source_id) else {
            return Err(AppError::InvalidInput(format!(
                "No persisted managed configuration for service '{source_id}'"
            )));
        };

        if rec.is_remote {
            let ssh_target = rec.ssh_target.clone().ok_or_else(|| {
                AppError::InvalidInput(format!(
                    "Remote service '{source_id}' is missing ssh_target"
                ))
            })?;
            let container_name = rec
                .remote_container_name
                .clone()
                .unwrap_or_else(|| container_name_for_source(&rec.source_id));
            let container_port = container_port_for_engine(rec.engine)?;
            let already_running = matches!(
                remote_container_state(&ssh_target, &container_name)
                    .await
                    .ok()
                    .flatten()
                    .as_deref(),
                Some("running")
            );
            if !already_running {
                start_remote_managed_container(&ssh_target, &container_name).await?;
            }

            let remote_port =
                match query_remote_container_port(&ssh_target, &container_name, container_port)
                    .await
                {
                    Ok(p) => {
                        if rec.remote_port != Some(p) {
                            rec.remote_port = Some(p);
                            upsert_persisted_service(rec.clone())?;
                        }
                        p
                    }
                    Err(err) => rec.remote_port.ok_or(err)?,
                };

            let preferred_port = super::domain::LoopbackUrl::parse(&rec.endpoint_url)
                .map(|u| u.port().get())
                .unwrap_or(30000);
            let local_port = if TcpListener::bind(("127.0.0.1", preferred_port)).is_ok() {
                preferred_port
            } else {
                let fresh_port = allocate_loopback_port(30000)?;
                rec.endpoint_url = format!("http://127.0.0.1:{fresh_port}");
                upsert_persisted_service(rec.clone())?;
                fresh_port
            };

            self.attach_supervised_remote_tunnel(
                RemoteTunnelSpec {
                    source_id,
                    ssh_target: &ssh_target,
                    container_name: &container_name,
                    engine: rec.engine,
                    local_port,
                    remote_port,
                    keep_alive: rec.keep_alive,
                },
                &CancellationToken::never(),
            )
            .await?;

            let (_tx, mut rx) = watch::channel(false);
            let endpoint_url = format!("http://127.0.0.1:{local_port}");
            return self
                .wait_for_openai_health(&endpoint_url, &mut rx, 90)
                .await;
        }

        if rec.engine == LocalEngine::Ollama {
            return Ok(());
        }
        let port = super::domain::LoopbackUrl::parse(&rec.endpoint_url)
            .map(|u| u.port().get())
            .unwrap_or_else(|_| allocate_loopback_port(48100).unwrap_or(48100));
        let target_ctx = rec.effective_context.max(MIN_CODING_CONTEXT_TOKENS);
        if rec.engine == LocalEngine::LlamaCpp {
            let model_path = rec
                .local_model_path
                .as_deref()
                .map(PathBuf::from)
                .filter(|p| p.is_file())
                .ok_or_else(|| {
                    AppError::InvalidInput(format!(
                        "GGUF model weights for '{}' are missing locally; reinstall the model recipe",
                        rec.display_name
                    ))
                })?;
            let pid = self
                .spawn_managed_llama_server(
                    &rec.source_id,
                    &model_path,
                    &rec.served_name,
                    port,
                    target_ctx,
                    rec.keep_alive,
                )
                .await?;
            rec.pid = pid;
            upsert_persisted_service(rec)?;
            let (_tx, mut rx) = watch::channel(false);
            return self
                .wait_for_openai_health(&format!("http://127.0.0.1:{port}"), &mut rx, 90)
                .await;
        }
        let pid = self
            .spawn_managed_runtime(
                &rec.source_id,
                rec.engine,
                &rec.served_name,
                port,
                target_ctx,
                rec.keep_alive,
            )
            .await?;
        rec.pid = pid;
        upsert_persisted_service(rec)?;
        Ok(())
    }

    pub async fn stop_service(&self, source_id: &str) -> Result<(), AppError> {
        let removed_child = {
            let mut guard = self.children.lock().await;
            guard.remove(source_id)
        };
        if let Some(running) = removed_child {
            let is_remote = running.is_remote;
            let ssh_target = running.ssh_target.clone();
            let remote_container_name = running.remote_container_name.clone();
            terminate_running_child(running).await;
            let mut persisted = load_persisted_services();
            if let Some(rec) = persisted.iter_mut().find(|r| r.source_id == source_id) {
                if rec.pid.take().is_some() {
                    let _ = super::discovery::save_persisted_services(&persisted);
                }
            }
            if !is_remote {
                return Ok(());
            }
            if let (Some(ssh_target), Some(container_name)) = (ssh_target, remote_container_name) {
                return stop_remote_managed_container(&ssh_target, &container_name).await;
            }
        }

        let mut persisted = load_persisted_services();
        if let Some(rec) = persisted.iter_mut().find(|r| r.source_id == source_id) {
            if rec.is_remote {
                let ssh_target = rec.ssh_target.clone();
                let container_name = rec
                    .remote_container_name
                    .clone()
                    .unwrap_or_else(|| container_name_for_source(&rec.source_id));
                if let Some(target) = ssh_target {
                    return stop_remote_managed_container(&target, &container_name).await;
                }
                return Ok(());
            }
            if let Some(pid) = rec.pid.take() {
                terminate_detached_pid(pid).await;
                let _ = super::discovery::save_persisted_services(&persisted);
                return Ok(());
            }
        }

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
        let persisted_rec = load_persisted_services()
            .into_iter()
            .find(|r| r.source_id == source_id);
        let _ = self.stop_service(source_id).await;

        let services = discover_services(&state.db, "local").await?;
        if let Some(svc) = services.iter().find(|s| s.source_id == source_id) {
            let _ = apply_bindings_for_service(state, svc, &[]);
            if delete_weights && !svc.is_remote && svc.engine == LocalEngine::Ollama {
                let client = build_no_proxy_client(Duration::from_secs(10));
                let del_url = format!("{}/api/delete", svc.endpoint_url.trim_end_matches('/'));
                let _ = client
                    .delete(del_url)
                    .json(&serde_json::json!({ "model": svc.served_name }))
                    .send()
                    .await;
            }
        }

        if let Some(rec) = persisted_rec {
            if rec.is_remote {
                if let Some(ssh_target) = rec.ssh_target.as_deref() {
                    let container_name = rec
                        .remote_container_name
                        .as_deref()
                        .map(str::to_string)
                        .unwrap_or_else(|| container_name_for_source(&rec.source_id));
                    remove_remote_managed_container(ssh_target, &container_name).await?;
                }
            } else if delete_weights && rec.engine == LocalEngine::LlamaCpp {
                if let Some(model_path) = rec.local_model_path.as_deref() {
                    let models_root = crate::config::get_app_config_dir()
                        .join("local-models")
                        .join("models");
                    if let (Ok(root_canon), Some(parent)) = (
                        std::fs::canonicalize(&models_root),
                        Path::new(model_path).parent(),
                    ) {
                        if let Ok(parent_canon) = std::fs::canonicalize(parent) {
                            if parent_canon.starts_with(&root_canon) && parent_canon != root_canon {
                                let _ = tokio::fs::remove_dir_all(&parent_canon).await;
                            }
                        }
                    }
                }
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
        let mut stopped = Vec::new();
        {
            let mut guard = self.children.lock().await;
            let to_stop: Vec<String> = guard
                .iter()
                .filter(|(_, child)| !child.keep_alive)
                .map(|(id, _)| id.clone())
                .collect();
            for id in to_stop {
                if let Some(running) = guard.remove(&id) {
                    stopped.push(running);
                }
            }
        }

        for running in stopped {
            log::info!(
                "Stopping non-keep-alive local model runtime: {}",
                running.source_id
            );
            let is_remote = running.is_remote;
            let ssh_target = running.ssh_target.clone();
            let remote_container_name = running.remote_container_name.clone();
            terminate_running_child(running).await;
            if is_remote {
                if let (Some(target), Some(container)) = (ssh_target, remote_container_name) {
                    let _ = tokio::time::timeout(
                        Duration::from_secs(5),
                        stop_remote_managed_container(&target, &container),
                    )
                    .await;
                }
            }
        }
    }
}
