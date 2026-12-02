use crate::config::get_app_config_dir;
use crate::error::AppError;
use crate::store::AppState;
use process_wrap::tokio::{TokioChildWrapper, TokioCommandWrap};
use serde::Deserialize;
use std::collections::{HashMap, HashSet};
use std::net::TcpListener;
use std::process::Stdio;
use std::sync::Arc;
use std::time::Duration;
use tauri::{AppHandle, Emitter};
use tokio::sync::{watch, Mutex};

use super::catalog::{find_recipe, CATALOG};
use super::discovery::{
    build_no_proxy_client, discover_services, load_persisted_services, ollama_tag_matches,
    probe_ollama, probe_openai_compat, remove_persisted_service, update_persisted_services,
    upsert_persisted_service, PersistedServiceRecord,
};
use super::domain::{
    estimate_vram, select_free_gpus_for_tp_budget, ContextTokens, EngineRuntimeClass, GpuSlot,
    KvDtype, ServedName, SourceId, GIB_BYTES, MIN_CODING_CONTEXT_TOKENS,
};
use super::engine_installer::{
    ensure_local_engine_ready, managed_llama_server_path, managed_llama_variant, truncate_tail_utf8,
};
use super::gguf_downloader::download_gguf_recipe;
use super::hardware::{
    load_nodes_state, probe_local_device, probe_ssh_device_snapshot_async, resolve_binary_path,
};
use super::provider_upsert::{
    apply_bindings_for_service, is_active_local_row, sync_bound_provider_endpoints,
    unbind_and_cleanup_source,
};
use super::ssh_deploy::{
    check_remote_disk_space, container_name_for_source, container_port_for_engine,
    launch_remote_docker_container, open_ssh_tunnel_with_options, probe_remote_hf_cache_dir,
    pull_remote_docker_image, query_remote_container_port, read_remote_container_logs_tail,
    remote_cache_dir_bytes, remote_container_state, remote_image_exists,
    remove_remote_managed_container, resolve_docker_image, start_remote_managed_container,
    stop_remote_managed_container, RemoteDockerLaunchSpec,
};
use super::types::{
    BindableAppId, DeployProgressEvent, DeployRequest, DeployStage, DeployStartResponse,
    LocalEngine, LocalServiceDto, LocalServiceTestResult, ServiceStatus, UpgradeContextResult,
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
    active_jobs: Arc<std::sync::Mutex<HashMap<String, DeployProgressEvent>>>,
    job_id: String,
}

impl Drop for ActiveSourceGuard {
    fn drop(&mut self) {
        if !self.job_id.is_empty() {
            if let Ok(mut guard) = self.active_jobs.lock() {
                guard.remove(&self.job_id);
            }
        }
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
    active_jobs: Arc<std::sync::Mutex<HashMap<String, DeployProgressEvent>>>,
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

fn strip_ctx_suffix(value: &str) -> &str {
    value
        .trim_end_matches("-64k")
        .trim_end_matches("-128k")
        .trim_end_matches("-256k")
        .trim_end_matches("-1m")
}

pub(crate) fn sanitize_ollama_coding_variant_name(base_model: &str, target_ctx: u32) -> String {
    let suffix = if target_ctx >= ContextTokens::M1.get() {
        "-1m"
    } else if target_ctx >= ContextTokens::K256.get() {
        "-256k"
    } else if target_ctx >= ContextTokens::K128.get() {
        "-128k"
    } else {
        "-64k"
    };
    let trimmed = base_model.trim();
    match trimmed.rsplit_once(':') {
        Some((name, tag)) => {
            let clean_tag = strip_ctx_suffix(tag.trim());
            let clean_name = strip_ctx_suffix(name.trim());
            if clean_tag.is_empty() || clean_tag.eq_ignore_ascii_case("latest") {
                format!("{clean_name}{suffix}")
            } else {
                format!("{clean_name}:{clean_tag}{suffix}")
            }
        }
        None => {
            let clean_name = strip_ctx_suffix(trimmed);
            format!("{clean_name}{suffix}")
        }
    }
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

fn emit_progress(
    app: &Option<AppHandle>,
    active_jobs: &Arc<std::sync::Mutex<HashMap<String, DeployProgressEvent>>>,
    event: &DeployProgressEvent,
) {
    if let Ok(mut guard) = active_jobs.lock() {
        if matches!(
            event.stage,
            DeployStage::Ready | DeployStage::Failed | DeployStage::Cancelled
        ) {
            guard.remove(&event.job_id);
        } else {
            guard.insert(event.job_id.clone(), event.clone());
        }
    }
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
            active_jobs: Arc::new(std::sync::Mutex::new(HashMap::new())),
            ollama_base_url: DEFAULT_OLLAMA_BASE_URL.to_string(),
        }
    }

    #[cfg(test)]
    pub fn with_ollama_base_url(url: impl Into<String>) -> Self {
        Self {
            children: Arc::new(Mutex::new(HashMap::new())),
            deploy_cancels: Arc::new(Mutex::new(HashMap::new())),
            active_sources: Arc::new(Mutex::new(HashSet::new())),
            active_jobs: Arc::new(std::sync::Mutex::new(HashMap::new())),
            ollama_base_url: url.into().trim_end_matches('/').to_string(),
        }
    }

    pub async fn active_deploy_snapshots(&self) -> Vec<DeployProgressEvent> {
        self.active_jobs
            .lock()
            .map(|guard| guard.values().cloned().collect())
            .unwrap_or_default()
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
            active_jobs: self.active_jobs.clone(),
            ollama_base_url: self.ollama_base_url.clone(),
        };
        let ret_job_id = job_id.clone();
        let ret_source_id = source_id.clone();
        let model_clone = model.clone();
        let model_id = model.model_id.clone();
        let recipe_clone = recipe.clone();
        let cancel_status_rx = cancel_rx.clone();

        let initial_event = DeployProgressEvent {
            job_id: job_id.clone(),
            model_id: model_id.clone(),
            recipe_id: recipe_clone.recipe_id.clone(),
            engine: recipe_clone.engine,
            source_id: source_id.clone(),
            stage: DeployStage::Preparing,
            progress_pct: Some(1.0),
            message: Some("Preparing deployment".to_string()),
            error: None,
            bound_tools: Vec::new(),
            warnings: Vec::new(),
        };
        emit_progress(&app_handle, &mgr.active_jobs, &initial_event);

        tokio::spawn(async move {
            let mut active_guard = ActiveSourceGuard {
                active_sources: mgr.active_sources.clone(),
                source_id: source_id.clone(),
                active_jobs: mgr.active_jobs.clone(),
                job_id: job_id.clone(),
            };

            let outcome = mgr
                .execute_deploy_job(DeployJobContext {
                    state,
                    app_handle: app_handle.clone(),
                    active_jobs: mgr.active_jobs.clone(),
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
                Ok((bound_tools, warnings)) => {
                    emit_progress(
                        &app_handle,
                        &mgr.active_jobs,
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
                            bound_tools,
                            warnings,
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
                        &mgr.active_jobs,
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
                            bound_tools: Vec::new(),
                            warnings: Vec::new(),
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
    active_jobs: Arc<std::sync::Mutex<HashMap<String, DeployProgressEvent>>>,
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
            &self.active_jobs,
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
                bound_tools: Vec::new(),
                warnings: Vec::new(),
            },
        );
    }
}

impl LocalRuntimeManager {
    async fn execute_deploy_job(
        &self,
        mut ctx: DeployJobContext,
    ) -> Result<(Vec<BindableAppId>, Vec<String>), AppError> {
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

        let mut bound_app_ids = Vec::new();
        let mut warnings_out = Vec::new();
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
            let (bound_tools, bind_warnings) =
                apply_bindings_for_service(&ctx.state, &svc, &ctx.req.bind_tools).await?;
            bound_app_ids = bound_tools.into_iter().map(|b| b.app_type).collect();
            for warning in &bind_warnings {
                log::warn!("[local_models] post-deploy bind warning: {warning}");
            }
            warnings_out = bind_warnings;
        }

        Ok((bound_app_ids, warnings_out))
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

                let yarn_orig_ctx = (ctx.target_ctx > ctx.model.context.native_max_tokens
                    && ctx
                        .model
                        .context
                        .extension_method
                        .eq_ignore_ascii_case("yarn")
                    && ctx.model.context.native_max_tokens > 0)
                    .then_some(ctx.model.context.native_max_tokens);

                ctx.emit(
                    DeployStage::Verifying,
                    Some(92.0),
                    Some("Waiting for health check"),
                );
                let pid = self
                    .launch_llama_server_with_fallback(
                        &LlamaLaunchSpec {
                            source_id: &ctx.source_id,
                            model_path: &model_path,
                            served_name: &ctx.served_name,
                            port,
                            target_ctx: ctx.target_ctx,
                            keep_alive: ctx.req.keep_alive,
                            yarn_orig_ctx,
                        },
                        &mut ctx.cancel_rx,
                    )
                    .await?;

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
                let log_path = service_log_path(&ctx.source_id);
                if let Err(err) = self
                    .wait_for_local_openai_health_stall_aware(
                        &OpenAiHealthTarget {
                            source_id: Some(&ctx.source_id),
                            log_path: Some(&log_path),
                            endpoint_url: &endpoint_url,
                            expected_model: Some(&ctx.recipe.artifact.repo),
                        },
                        &mut ctx.cancel_rx,
                        Duration::from_secs(1800),
                        Duration::from_secs(240),
                    )
                    .await
                {
                    let _ = self.stop_service(&ctx.state, &ctx.source_id).await;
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
        let snapshot =
            probe_ssh_device_snapshot_async(&dev_id, &ssh_target, Some(&ssh_display)).await?;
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
            .clamp(0.20, 0.90);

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
            ctx.recipe.artifact.disk_download_gb(),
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
            .or_else(|| std::env::var("HTTP_PROXY").ok())
            .filter(|url| !crate::proxy::http_client::is_loopback_url(url));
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
            native_max_tokens: Some(ctx.model.context.native_max_tokens),
            extension_method: (!ctx.model.context.extension_method.trim().is_empty())
                .then(|| ctx.model.context.extension_method.clone()),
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

        let tunnel_pid = match self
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
            Ok(pid) => pid,
            Err(err) => {
                let _ = remove_remote_managed_container(&ssh_target, &container_name).await;
                return Err(err);
            }
        };

        let endpoint_url = format!("http://127.0.0.1:{local_port}");
        ctx.emit(
            DeployStage::Verifying,
            Some(75.0),
            Some("Waiting for remote model server health check"),
        );

        if let Err(err) = self
            .wait_for_remote_openai_health(
                &OpenAiHealthTarget {
                    source_id: Some(&ctx.source_id),
                    log_path: None,
                    endpoint_url: &endpoint_url,
                    expected_model: Some(&ctx.recipe.artifact.repo),
                },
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
            pid: tunnel_pid,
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

fn service_log_path(source_id: &str) -> PathBuf {
    let mut full_slug: String = source_id
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.') {
                c
            } else {
                '_'
            }
        })
        .collect();
    if full_slug.len() > 64 {
        let mut hash: u32 = 0x811c_9dc5;
        for b in source_id.as_bytes() {
            hash ^= u32::from(*b);
            hash = hash.wrapping_mul(0x0100_0193);
        }
        full_slug.truncate(55);
        let prefix = full_slug.trim_end_matches('_');
        full_slug = format!("{prefix}_{hash:08x}");
    }
    let trimmed = full_slug.trim_matches(|c| c == '_' || c == '.');
    let name = if trimmed.is_empty() {
        "service"
    } else {
        trimmed
    };
    get_app_config_dir()
        .join("local-models")
        .join("logs")
        .join(format!("{name}.log"))
}

fn default_llama_use_gpu() -> bool {
    if cfg!(all(target_os = "macos", not(target_arch = "aarch64"))) {
        return false;
    }
    !matches!(managed_llama_variant().as_deref(), Some("cpu"))
}

fn pid_markers_for_record(rec: &PersistedServiceRecord) -> (Vec<&'static str>, Vec<String>) {
    let mut arg_markers = Vec::new();
    if let Ok(port) = super::domain::LoopbackUrl::parse(&rec.endpoint_url).map(|u| u.port().get()) {
        arg_markers.push(port.to_string());
    }
    let engine_markers = if rec.is_remote {
        vec!["ssh"]
    } else {
        match rec.engine {
            LocalEngine::LlamaCpp => vec!["llama-server"],
            LocalEngine::Mlx => vec!["mlx_lm", "python"],
            _ => vec!["llama-server", "mlx_lm", "python", "ssh"],
        }
    };
    (engine_markers, arg_markers)
}

async fn pid_matches_markers(pid: u32, engine_markers: &[&str], arg_markers: &[String]) -> bool {
    if engine_markers.is_empty() {
        return true;
    }
    #[cfg(unix)]
    {
        let mut cmd = tokio::process::Command::new("ps");
        cmd.args(["-p", &pid.to_string(), "-o", "command="])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        let Ok(Ok(out)) = tokio::time::timeout(Duration::from_secs(2), cmd.output()).await else {
            return false;
        };
        if !out.status.success() {
            return false;
        }
        let text = String::from_utf8_lossy(&out.stdout).to_ascii_lowercase();
        let engine_ok = engine_markers
            .iter()
            .any(|m| text.contains(&m.to_ascii_lowercase()));
        let arg_ok = arg_markers.is_empty()
            || arg_markers
                .iter()
                .any(|m| text.contains(&m.to_ascii_lowercase()));
        engine_ok && arg_ok
    }
    #[cfg(windows)]
    {
        use windows_sys::Win32::Foundation::CloseHandle;
        use windows_sys::Win32::System::Threading::{
            OpenProcess, QueryFullProcessImageNameW, PROCESS_QUERY_LIMITED_INFORMATION,
        };

        let _ = arg_markers;
        let handle = unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid) };
        if handle.is_null() {
            return false;
        }
        let mut buf = vec![0_u16; 1024];
        let mut len = buf.len() as u32;
        let ok = unsafe { QueryFullProcessImageNameW(handle, 0, buf.as_mut_ptr(), &mut len) };
        unsafe { CloseHandle(handle) };
        if ok == 0 || len == 0 {
            return false;
        }
        let exe_path = String::from_utf16_lossy(&buf[..len as usize]).to_ascii_lowercase();
        engine_markers
            .iter()
            .any(|m| exe_path.contains(&m.to_ascii_lowercase()))
    }
}

async fn terminate_detached_pid(pid: u32, engine_markers: &[&str], arg_markers: &[String]) {
    if pid <= 1 || !pid_matches_markers(pid, engine_markers, arg_markers).await {
        return;
    }
    #[cfg(unix)]
    {
        let res = unsafe { libc::kill(-(pid as i32), libc::SIGTERM) };
        if res != 0 && std::io::Error::last_os_error().raw_os_error() == Some(libc::ESRCH) {
            unsafe {
                libc::kill(pid as i32, libc::SIGTERM);
            }
        }
        for _ in 0..20 {
            let alive = unsafe { libc::kill(pid as i32, 0) } == 0;
            if !alive {
                return;
            }
            tokio::time::sleep(Duration::from_millis(150)).await;
        }
        let res = unsafe { libc::kill(-(pid as i32), libc::SIGKILL) };
        if res != 0 && std::io::Error::last_os_error().raw_os_error() == Some(libc::ESRCH) {
            unsafe {
                libc::kill(pid as i32, libc::SIGKILL);
            }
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

fn open_stdio_pair_for_log(log_path: Option<&Path>) -> (Stdio, Stdio) {
    if let Some(path) = log_path {
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        if let Ok(stdout_file) = std::fs::OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(path)
        {
            if let Ok(stderr_file) = stdout_file.try_clone() {
                return (Stdio::from(stdout_file), Stdio::from(stderr_file));
            }
            return (Stdio::from(stdout_file), Stdio::null());
        }
    }
    (Stdio::null(), Stdio::null())
}

fn spawn_command_for_runtime(
    mut cmd: tokio::process::Command,
    _keep_alive: bool,
    label: &str,
    log_path: Option<&Path>,
) -> Result<Box<dyn TokioChildWrapper>, AppError> {
    let (stdout_io, stderr_io) = open_stdio_pair_for_log(log_path);
    cmd.stdin(Stdio::null()).stdout(stdout_io).stderr(stderr_io);

    let mut wrap = TokioCommandWrap::from(cmd);
    #[cfg(unix)]
    wrap.wrap(process_wrap::tokio::ProcessGroup::leader());
    #[cfg(windows)]
    {
        let mut flags = process_wrap::tokio::CreationFlags(Default::default());
        flags.0 .0 = 0x08000000 | 0x00000200;
        wrap.wrap(flags);
    }

    wrap.spawn()
        .map_err(|e| AppError::Message(format!("Failed to start {label} runtime: {e}")))
}

struct OpenAiHealthTarget<'a> {
    source_id: Option<&'a str>,
    log_path: Option<&'a Path>,
    endpoint_url: &'a str,
    expected_model: Option<&'a str>,
}

struct LlamaLaunchSpec<'a> {
    source_id: &'a str,
    model_path: &'a Path,
    served_name: &'a str,
    port: u16,
    target_ctx: u32,
    keep_alive: bool,
    yarn_orig_ctx: Option<u32>,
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
        spec: &LlamaLaunchSpec<'_>,
        use_gpu: bool,
        use_kv_v_quant: bool,
        log_path: Option<&Path>,
    ) -> Result<Option<u32>, AppError> {
        let exe = managed_llama_server_path()
            .or_else(|| resolve_binary_path("llama-server").map(PathBuf::from))
            .ok_or_else(|| {
                AppError::Message(
                    "llama-server runtime binary is not available on this device".into(),
                )
            })?;
        let model_dir = spec.model_path.parent().ok_or_else(|| {
            AppError::InvalidInput(format!(
                "GGUF model path '{}' has no parent directory",
                spec.model_path.display()
            ))
        })?;
        let file_name = spec
            .model_path
            .file_name()
            .and_then(|n| n.to_str())
            .ok_or_else(|| {
                AppError::InvalidInput(format!(
                    "GGUF model path '{}' has invalid filename",
                    spec.model_path.display()
                ))
            })?;

        let mut cmd = tokio::process::Command::new(&exe);
        #[cfg(target_os = "linux")]
        if let Some(parent) = exe.parent() {
            let existing = std::env::var("LD_LIBRARY_PATH").unwrap_or_default();
            let joined = if existing.trim().is_empty() {
                parent.to_string_lossy().to_string()
            } else {
                format!("{}:{existing}", parent.display())
            };
            cmd.env("LD_LIBRARY_PATH", joined);
        }

        let port_str = spec.port.to_string();
        let ctx_str = spec.target_ctx.to_string();
        let mut args = vec![
            "-m",
            file_name,
            "--host",
            "127.0.0.1",
            "--port",
            &port_str,
            "-c",
            &ctx_str,
            "-np",
            "1",
            "-ctk",
            "q8_0",
            "--jinja",
            "--alias",
            spec.served_name,
        ];
        if use_gpu {
            args.extend(["-ngl", "99", "-fa", "auto"]);
            if use_kv_v_quant {
                args.extend(["-ctv", "q8_0"]);
            }
        } else {
            args.extend(["-ngl", "0", "-fa", "off"]);
        }
        let rope_scale_str;
        let yarn_orig_str;
        if let Some(orig_ctx) = spec
            .yarn_orig_ctx
            .filter(|c| *c > 0 && spec.target_ctx > *c)
        {
            rope_scale_str = format!("{:.2}", (spec.target_ctx as f64) / (orig_ctx as f64));
            yarn_orig_str = orig_ctx.to_string();
            args.extend([
                "--rope-scaling",
                "yarn",
                "--rope-scale",
                &rope_scale_str,
                "--yarn-orig-ctx",
                &yarn_orig_str,
            ]);
        }
        cmd.current_dir(model_dir).args(args);

        let child = spawn_command_for_runtime(cmd, spec.keep_alive, "llama_cpp", log_path)?;
        let pid = child.id();

        let previous = {
            let mut guard = self.children.lock().await;
            let prev = guard.remove(spec.source_id);
            guard.insert(
                spec.source_id.to_string(),
                RunningChild {
                    source_id: spec.source_id.to_string(),
                    keep_alive: spec.keep_alive,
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

    async fn launch_llama_server_with_fallback(
        &self,
        spec: &LlamaLaunchSpec<'_>,
        cancel_rx: &mut watch::Receiver<bool>,
    ) -> Result<Option<u32>, AppError> {
        let log_path = service_log_path(spec.source_id);
        let endpoint_url = format!("http://127.0.0.1:{}", spec.port);
        let initial_gpu = default_llama_use_gpu();
        let modes: Vec<(bool, bool)> = if initial_gpu {
            vec![(true, true), (true, false), (false, false)]
        } else {
            vec![(false, false)]
        };

        let mut last_err = None;
        for (idx, (use_gpu, use_kv_v_quant)) in modes.into_iter().enumerate() {
            let pid = self
                .spawn_managed_llama_server(spec, use_gpu, use_kv_v_quant, Some(&log_path))
                .await?;
            match self
                .wait_for_openai_health(
                    Some(spec.source_id),
                    Some(&log_path),
                    &endpoint_url,
                    Some(spec.served_name),
                    cancel_rx,
                    90,
                )
                .await
            {
                Ok(()) => return Ok(pid),
                Err(err) => {
                    self.kill_child_only(spec.source_id).await;
                    if *cancel_rx.borrow() {
                        return Err(err);
                    }
                    last_err = Some(err);
                    log::warn!(
                        "[local_models:{}] llama-server launch attempt #{} (gpu={use_gpu}, ctv={use_kv_v_quant}) failed",
                        spec.source_id,
                        idx + 1
                    );
                }
            }
        }
        Err(last_err.unwrap_or_else(|| {
            AppError::Message("Failed to start llama-server runtime".to_string())
        }))
    }

    async fn spawn_managed_runtime(
        &self,
        source_id: &str,
        engine: LocalEngine,
        repo_or_model: &str,
        port: u16,
        target_ctx: u32,
        keep_alive: bool,
    ) -> Result<Option<u32>, AppError> {
        let local_dev = tokio::task::spawn_blocking(probe_local_device)
            .await
            .map_err(|e| AppError::Message(format!("Device probe task failed: {e}")))?;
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
                let file_name = Path::new(exe)
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("")
                    .to_ascii_lowercase();
                let mut c = if file_name.starts_with("python") {
                    let mut py = tokio::process::Command::new(exe);
                    py.args(["-m", "mlx_lm.server"]);
                    py
                } else if file_name == "mlx_lm" || file_name == "mlx_lm.exe" {
                    let mut mlx = tokio::process::Command::new(exe);
                    mlx.arg("server");
                    mlx
                } else {
                    tokio::process::Command::new(exe)
                };
                for (k, v) in super::engine_installer::proxy_env_overrides() {
                    c.env(k, v);
                }
                let max_toks = (target_ctx / 4).clamp(4096, 16384);
                c.args([
                    "--model",
                    repo_or_model,
                    "--host",
                    "127.0.0.1",
                    "--port",
                    &port.to_string(),
                    "--max-tokens",
                    &max_toks.to_string(),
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

        let log_path = service_log_path(source_id);
        let child = spawn_command_for_runtime(cmd, keep_alive, engine.as_str(), Some(&log_path))?;
        let pid = child.id();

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
    ) -> Result<Option<u32>, AppError> {
        let initial_child = open_ssh_tunnel_with_options(
            spec.ssh_target,
            spec.local_port,
            spec.remote_port,
            spec.keep_alive,
            cancel,
        )
        .await?;
        let initial_pid = initial_child.id();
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
        let keep_alive = spec.keep_alive;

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
                    Ok(_) => break,
                    Err(err) => {
                        failures = failures.saturating_add(1);
                        let wait_secs = backoff_secs[failures.min(backoff_secs.len() - 1)];
                        log::debug!(
                            "[local_models:{source_id}] transient remote state check error (retry in {wait_secs}s): {err}"
                        );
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
                        continue;
                    }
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
                match open_ssh_tunnel_with_options(
                    &ssh_target,
                    local_port,
                    active_remote_port,
                    keep_alive,
                    &stop_tok,
                )
                .await
                {
                    Ok(mut new_child) => {
                        let new_pid = new_child.id();
                        let mut updated = false;
                        {
                            let mut guard = children.lock().await;
                            if let Some(entry) = guard.get_mut(&source_id) {
                                entry.child = new_child;
                                last_healthy_since = std::time::Instant::now();
                                failures = 0;
                                updated = true;
                            } else {
                                let _ = new_child.start_kill();
                                let _ = tokio::time::timeout(
                                    Duration::from_secs(2),
                                    Box::into_pin(new_child.wait()),
                                )
                                .await;
                            }
                        }
                        if !updated {
                            break;
                        }
                        let sid = source_id.clone();
                        let _ = update_persisted_services(move |records| {
                            if let Some(rec) = records.iter_mut().find(|r| r.source_id == sid) {
                                rec.pid = new_pid;
                            }
                            Ok(())
                        });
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

        Ok(initial_pid)
    }

    async fn child_exited_error(
        &self,
        source_id: &str,
        log_path: Option<&Path>,
        ssh_target: Option<&str>,
    ) -> Result<(), AppError> {
        let exited = {
            let mut guard = self.children.lock().await;
            match guard.get_mut(source_id) {
                Some(entry) => match entry.child.try_wait() {
                    Ok(Some(status)) => {
                        guard.remove(source_id);
                        Some(status)
                    }
                    _ => None,
                },
                None => None,
            }
        };
        let Some(status) = exited else {
            return Ok(());
        };
        let log_tail = log_path
            .and_then(|p| std::fs::read_to_string(p).ok())
            .map(|raw| {
                let text = if let Some(target) = ssh_target {
                    super::hardware::classify_ssh_error(raw.trim(), target)
                } else {
                    raw.trim().to_string()
                };
                truncate_tail_utf8(&text, 800)
            })
            .unwrap_or_default();
        let dll_hint = if matches!(status.code(), Some(-1073741515)) {
            " (Windows missing DLL 0xC0000135: install Microsoft VC++ Redistributable or Vulkan Runtime)"
        } else {
            ""
        };
        Err(AppError::Message(if log_tail.is_empty() {
            format!("Runtime exited immediately with status {status}{dll_hint}")
        } else {
            format!("Runtime exited immediately with status {status}{dll_hint}: {log_tail}")
        }))
    }

    async fn endpoint_serving_model(
        client: &reqwest::Client,
        endpoint_url: &str,
        expected_model: Option<&str>,
    ) -> bool {
        let Some(entries) = probe_openai_compat(client, endpoint_url).await else {
            return false;
        };
        if entries.is_empty() {
            return false;
        }
        expected_model.is_none_or(|m| entries.iter().any(|e| e.id.eq_ignore_ascii_case(m)))
    }

    async fn wait_for_openai_health(
        &self,
        source_id: Option<&str>,
        log_path: Option<&Path>,
        endpoint_url: &str,
        expected_model: Option<&str>,
        cancel_rx: &mut watch::Receiver<bool>,
        max_attempts: u32,
    ) -> Result<(), AppError> {
        let client = build_no_proxy_client(Duration::from_secs(2));
        for _ in 0..max_attempts {
            if *cancel_rx.borrow() {
                return Err(AppError::Message("Deploy cancelled by user".into()));
            }
            if let Some(sid) = source_id {
                self.child_exited_error(sid, log_path, None).await?;
            }
            if Self::endpoint_serving_model(&client, endpoint_url, expected_model).await {
                return Ok(());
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
            "Timed out waiting for runtime health check at {endpoint_url}/v1/models"
        )))
    }

    async fn wait_for_local_openai_health_stall_aware(
        &self,
        target: &OpenAiHealthTarget<'_>,
        cancel_rx: &mut watch::Receiver<bool>,
        max_total: Duration,
        stall_limit: Duration,
    ) -> Result<(), AppError> {
        let client = build_no_proxy_client(Duration::from_secs(2));
        let start = std::time::Instant::now();
        let mut last_progress = std::time::Instant::now();
        let mut last_log_len = 0_u64;
        let mut last_log_tail = String::new();

        for attempt in 0_u32.. {
            if *cancel_rx.borrow() {
                return Err(AppError::Message("Deploy cancelled by user".into()));
            }
            if let Some(sid) = target.source_id {
                self.child_exited_error(sid, target.log_path, None).await?;
            }
            if Self::endpoint_serving_model(&client, target.endpoint_url, target.expected_model)
                .await
            {
                return Ok(());
            }
            if start.elapsed() >= max_total {
                break;
            }
            if attempt > 0 && attempt % 5 == 0 {
                if let Some(path) = target.log_path {
                    if let Ok(meta) = std::fs::metadata(path) {
                        let len = meta.len();
                        if len > last_log_len {
                            last_log_len = len;
                            last_progress = std::time::Instant::now();
                        }
                    }
                    if let Ok(raw) = std::fs::read_to_string(path) {
                        let tail = truncate_tail_utf8(raw.trim(), 500);
                        if !tail.is_empty() && tail != last_log_tail {
                            last_log_tail = tail;
                            last_progress = std::time::Instant::now();
                        }
                    }
                }
                if last_progress.elapsed() >= stall_limit {
                    return Err(AppError::Message(format!(
                        "Runtime stalled with no startup progress for {}s: {last_log_tail}",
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
            "Timed out waiting for runtime health check at {}/v1/models",
            target.endpoint_url
        )))
    }

    async fn wait_for_remote_openai_health(
        &self,
        target: &OpenAiHealthTarget<'_>,
        ssh_target: &str,
        container_name: &str,
        cache_dir: Option<&str>,
        cancel_rx: &mut watch::Receiver<bool>,
    ) -> Result<(), AppError> {
        let client = build_no_proxy_client(Duration::from_secs(2));
        let start = std::time::Instant::now();
        let mut last_progress = std::time::Instant::now();
        let mut last_cache_bytes = 0_u64;
        let mut last_logs_tail = String::new();
        let max_total = Duration::from_secs(1800);
        let stall_limit = Duration::from_secs(240);
        let tunnel_log = super::domain::LoopbackUrl::parse(target.endpoint_url)
            .ok()
            .map(|u| {
                get_app_config_dir()
                    .join("local-models")
                    .join("logs")
                    .join(format!("tunnel-{}.log", u.port().get()))
            });

        for attempt in 0_u32.. {
            if *cancel_rx.borrow() {
                return Err(AppError::Message("Deploy cancelled by user".into()));
            }
            if let Some(sid) = target.source_id {
                self.child_exited_error(sid, tunnel_log.as_deref(), Some(ssh_target))
                    .await?;
            }
            if Self::endpoint_serving_model(&client, target.endpoint_url, target.expected_model)
                .await
            {
                return Ok(());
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
            "Timed out waiting for remote runtime health check at {}/v1/models",
            target.endpoint_url
        )))
    }

    fn service_dto_from_persisted_record(rec: &PersistedServiceRecord) -> LocalServiceDto {
        let (effective_context, needs_context_upgrade) =
            super::discovery::classify_observed_context(rec.effective_context);
        LocalServiceDto {
            source_id: rec.source_id.clone(),
            device_id: rec.device_id.clone(),
            display_name: rec.display_name.clone(),
            served_name: rec.served_name.clone(),
            model_id: rec.model_id.clone(),
            engine: rec.engine,
            engine_version: None,
            status: ServiceStatus::Running,
            endpoint_url: rec.endpoint_url.clone(),
            effective_context,
            needs_context_upgrade,
            measured_tok_s: None,
            weight_gb: rec.weight_gb,
            managed: rec.managed,
            keep_alive: rec.keep_alive,
            removable: rec.managed,
            supports_anthropic: rec.engine.supports_anthropic(),
            is_remote: rec.is_remote,
            ssh_target: rec.ssh_target.clone(),
            gpu_indices: rec.gpu_indices.clone(),
            bound_tools: Vec::new(),
        }
    }

    pub async fn start_service(&self, state: &AppState, source_id: &str) -> Result<(), AppError> {
        {
            let mut active = self.active_sources.lock().await;
            if !active.insert(source_id.to_string()) {
                return Err(AppError::InvalidInput(format!(
                    "Service operation already in progress for '{source_id}'"
                )));
            }
        }
        let _active_guard = ActiveSourceGuard {
            active_sources: self.active_sources.clone(),
            source_id: source_id.to_string(),
            active_jobs: self.active_jobs.clone(),
            job_id: String::new(),
        };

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
                    Ok(p) => p,
                    Err(err) => rec.remote_port.ok_or(err)?,
                };

            let preferred_port = super::domain::LoopbackUrl::parse(&rec.endpoint_url)
                .map(|u| u.port().get())
                .unwrap_or(30000);
            let local_port = if TcpListener::bind(("127.0.0.1", preferred_port)).is_ok() {
                preferred_port
            } else {
                allocate_loopback_port(30000)?
            };

            let tunnel_pid = self
                .attach_supervised_remote_tunnel(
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
            let cache_dir = load_nodes_state()
                .ssh_nodes
                .into_iter()
                .find(|h| h.device_id == rec.device_id)
                .and_then(|h| h.cache_dir);
            if let Err(err) = self
                .wait_for_remote_openai_health(
                    &OpenAiHealthTarget {
                        source_id: Some(source_id),
                        log_path: None,
                        endpoint_url: &endpoint_url,
                        expected_model: Some(&rec.served_name),
                    },
                    &ssh_target,
                    &container_name,
                    cache_dir.as_deref(),
                    &mut rx,
                )
                .await
            {
                self.kill_child_only(source_id).await;
                return Err(err);
            }

            let sid = rec.source_id.clone();
            let ep_clone = endpoint_url.clone();
            rec.endpoint_url = endpoint_url;
            rec.remote_port = Some(remote_port);
            rec.pid = tunnel_pid;
            update_persisted_services(move |records| {
                if let Some(entry) = records.iter_mut().find(|r| r.source_id == sid) {
                    entry.endpoint_url = ep_clone;
                    entry.remote_port = Some(remote_port);
                    entry.pid = tunnel_pid;
                }
                Ok(())
            })?;

            let dto = Self::service_dto_from_persisted_record(&rec);
            sync_bound_provider_endpoints(state, &dto).await?;
            return Ok(());
        }

        if rec.engine == LocalEngine::Ollama {
            if self.ollama_base_url == DEFAULT_OLLAMA_BASE_URL {
                ensure_local_engine_ready(
                    LocalEngine::Ollama,
                    &CancellationToken::never(),
                    |_, _| {},
                )
                .await?;
            } else {
                let client = build_no_proxy_client(Duration::from_secs(5));
                let ver_url = format!("{}/api/version", self.ollama_base_url.trim_end_matches('/'));
                let resp = client.get(&ver_url).send().await.map_err(|e| {
                    AppError::Message(format!(
                        "Ollama service is not reachable at {}: {e}",
                        self.ollama_base_url
                    ))
                })?;
                if !resp.status().is_success() {
                    return Err(AppError::Message(format!(
                        "Ollama service at {} returned HTTP {}",
                        self.ollama_base_url,
                        resp.status()
                    )));
                }
            }
            return Ok(());
        }

        let default_base = if rec.engine == LocalEngine::Mlx {
            47100
        } else {
            48100
        };
        let preferred_port = super::domain::LoopbackUrl::parse(&rec.endpoint_url)
            .map(|u| u.port().get())
            .unwrap_or(default_base);
        let port = if TcpListener::bind(("127.0.0.1", preferred_port)).is_ok() {
            preferred_port
        } else {
            let client = build_no_proxy_client(Duration::from_secs(2));
            let already_serving = super::discovery::probe_openai_compat(&client, &rec.endpoint_url)
                .await
                .is_some_and(|entries| {
                    entries
                        .iter()
                        .any(|e| e.id.eq_ignore_ascii_case(&rec.served_name))
                });
            if already_serving {
                let dto = Self::service_dto_from_persisted_record(&rec);
                sync_bound_provider_endpoints(state, &dto).await?;
                return Ok(());
            }
            allocate_loopback_port(default_base)?
        };
        let endpoint_url = format!("http://127.0.0.1:{port}");

        let target_ctx = rec.effective_context.max(MIN_CODING_CONTEXT_TOKENS);
        if rec.engine == LocalEngine::LlamaCpp {
            if managed_llama_server_path().is_none()
                && resolve_binary_path("llama-server").is_none()
            {
                ensure_local_engine_ready(
                    LocalEngine::LlamaCpp,
                    &CancellationToken::never(),
                    |_, _| {},
                )
                .await?;
            }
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
            let yarn_orig_ctx = rec
                .model_id
                .as_deref()
                .and_then(|id| CATALOG.models.get(id))
                .and_then(|m| {
                    (target_ctx > m.context.native_max_tokens
                        && m.context.extension_method.eq_ignore_ascii_case("yarn")
                        && m.context.native_max_tokens > 0)
                        .then_some(m.context.native_max_tokens)
                });
            let (_tx, mut rx) = watch::channel(false);
            let pid = self
                .launch_llama_server_with_fallback(
                    &LlamaLaunchSpec {
                        source_id: &rec.source_id,
                        model_path: &model_path,
                        served_name: &rec.served_name,
                        port,
                        target_ctx,
                        keep_alive: rec.keep_alive,
                        yarn_orig_ctx,
                    },
                    &mut rx,
                )
                .await?;
            let sid = rec.source_id.clone();
            let ep_clone = endpoint_url.clone();
            rec.endpoint_url = endpoint_url;
            rec.pid = pid;
            update_persisted_services(move |records| {
                if let Some(entry) = records.iter_mut().find(|r| r.source_id == sid) {
                    entry.endpoint_url = ep_clone;
                    entry.pid = pid;
                }
                Ok(())
            })?;
            let dto = Self::service_dto_from_persisted_record(&rec);
            sync_bound_provider_endpoints(state, &dto).await?;
            return Ok(());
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
        let log_path = service_log_path(&rec.source_id);
        let (_tx, mut rx) = watch::channel(false);
        if let Err(err) = self
            .wait_for_local_openai_health_stall_aware(
                &OpenAiHealthTarget {
                    source_id: Some(&rec.source_id),
                    log_path: Some(&log_path),
                    endpoint_url: &endpoint_url,
                    expected_model: Some(&rec.served_name),
                },
                &mut rx,
                Duration::from_secs(1800),
                Duration::from_secs(240),
            )
            .await
        {
            self.kill_child_only(&rec.source_id).await;
            return Err(err);
        }
        let sid = rec.source_id.clone();
        let ep_clone = endpoint_url.clone();
        rec.endpoint_url = endpoint_url;
        rec.pid = pid;
        update_persisted_services(move |records| {
            if let Some(entry) = records.iter_mut().find(|r| r.source_id == sid) {
                entry.endpoint_url = ep_clone;
                entry.pid = pid;
            }
            Ok(())
        })?;
        let dto = Self::service_dto_from_persisted_record(&rec);
        sync_bound_provider_endpoints(state, &dto).await?;
        Ok(())
    }

    pub async fn stop_service(&self, state: &AppState, source_id: &str) -> Result<(), AppError> {
        if let Err(err) = unbind_and_cleanup_source(state, source_id, false).await {
            log::warn!("[local_models:{source_id}] unbind before stop failed: {err}");
        }
        self.stop_runtime_only(source_id).await
    }

    async fn stop_runtime_only(&self, source_id: &str) -> Result<(), AppError> {
        let removed_child = {
            let mut guard = self.children.lock().await;
            guard.remove(source_id)
        };
        if let Some(running) = removed_child {
            let is_remote = running.is_remote;
            let ssh_target = running.ssh_target.clone();
            let remote_container_name = running.remote_container_name.clone();
            terminate_running_child(running).await;
            let sid = source_id.to_string();
            let _ = update_persisted_services(move |records| {
                if let Some(rec) = records.iter_mut().find(|r| r.source_id == sid) {
                    rec.pid = None;
                }
                Ok(())
            });
            if !is_remote {
                return Ok(());
            }
            if let (Some(ssh_target), Some(container_name)) = (ssh_target, remote_container_name) {
                return stop_remote_managed_container(&ssh_target, &container_name).await;
            }
        }

        let persisted = load_persisted_services();
        if let Some(rec) = persisted.iter().find(|r| r.source_id == source_id) {
            if rec.is_remote {
                let ssh_target = rec.ssh_target.clone();
                let container_name = rec
                    .remote_container_name
                    .clone()
                    .unwrap_or_else(|| container_name_for_source(&rec.source_id));
                if let Some(pid) = rec.pid {
                    let (eng_markers, arg_markers) = pid_markers_for_record(rec);
                    terminate_detached_pid(pid, &eng_markers, &arg_markers).await;
                    let sid = source_id.to_string();
                    let _ = update_persisted_services(move |records| {
                        if let Some(entry) = records.iter_mut().find(|r| r.source_id == sid) {
                            entry.pid = None;
                        }
                        Ok(())
                    });
                }
                if let Some(target) = ssh_target {
                    return stop_remote_managed_container(&target, &container_name).await;
                }
                return Ok(());
            }
            if let Some(pid) = rec.pid {
                let (eng_markers, arg_markers) = pid_markers_for_record(rec);
                terminate_detached_pid(pid, &eng_markers, &arg_markers).await;
                let sid = source_id.to_string();
                let _ = update_persisted_services(move |records| {
                    if let Some(entry) = records.iter_mut().find(|r| r.source_id == sid) {
                        entry.pid = None;
                    }
                    Ok(())
                });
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
                    let tagless = m.name.strip_suffix(":latest").unwrap_or(&m.name);
                    let sid_tagless = SourceId::from_parts(LocalEngine::Ollama, "local", tagless);
                    (sid.as_str() == source_id || sid_tagless.as_str() == source_id)
                        .then(|| (self.ollama_base_url.clone(), m.name))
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
        unbind_and_cleanup_source(state, source_id, true).await?;

        let persisted_rec = load_persisted_services()
            .into_iter()
            .find(|r| r.source_id == source_id);
        let _ = self.stop_runtime_only(source_id).await;

        if delete_weights {
            let is_ollama_rec = persisted_rec
                .as_ref()
                .is_some_and(|r| !r.is_remote && r.engine == LocalEngine::Ollama);
            if is_ollama_rec || persisted_rec.is_none() {
                let ollama_target = if let Some(ref r) = persisted_rec {
                    Some((r.endpoint_url.clone(), r.served_name.clone()))
                } else {
                    let client = build_no_proxy_client(Duration::from_secs(5));
                    let (_, models) = probe_ollama(&client, &self.ollama_base_url).await;
                    models.into_iter().find_map(|m| {
                        let sid = SourceId::from_parts(LocalEngine::Ollama, "local", &m.name);
                        let tagless = m.name.strip_suffix(":latest").unwrap_or(&m.name);
                        let sid_tagless =
                            SourceId::from_parts(LocalEngine::Ollama, "local", tagless);
                        (sid.as_str() == source_id
                            || sid_tagless.as_str() == source_id
                            || ollama_tag_matches(source_id, &m.name))
                        .then(|| (self.ollama_base_url.clone(), m.name))
                    })
                };
                if let Some((endpoint_url, served_name)) = ollama_target {
                    let client = build_no_proxy_client(Duration::from_secs(10));
                    let del_url = format!("{}/api/delete", endpoint_url.trim_end_matches('/'));
                    let _ = client
                        .delete(del_url)
                        .json(&serde_json::json!({ "model": served_name }))
                        .send()
                        .await;
                }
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
                    if let Err(err) =
                        remove_remote_managed_container(ssh_target, &container_name).await
                    {
                        log::warn!(
                            "[local_models:{source_id}] remote container cleanup failed (continuing local removal): {err}"
                        );
                    }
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
                                for attempt in 0..5 {
                                    if tokio::fs::remove_dir_all(&parent_canon).await.is_ok() {
                                        break;
                                    }
                                    if attempt < 4 {
                                        tokio::time::sleep(Duration::from_millis(150)).await;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        let _ = remove_persisted_service(source_id)?;
        Ok(())
    }

    pub async fn test_service(
        &self,
        state: &AppState,
        source_id: &str,
    ) -> Result<LocalServiceTestResult, AppError> {
        let services = discover_services(&state.db, "local").await?;
        let target = services
            .into_iter()
            .find(|s| s.source_id == source_id)
            .or_else(|| {
                load_persisted_services()
                    .into_iter()
                    .find(|r| r.source_id == source_id)
                    .map(|r| Self::service_dto_from_persisted_record(&r))
            })
            .ok_or_else(|| {
                AppError::InvalidInput(format!("Local service '{source_id}' not found"))
            })?;

        let base = target.endpoint_url.trim_end_matches('/');
        let chat_url = if base.ends_with("/v1") {
            format!("{base}/chat/completions")
        } else {
            format!("{base}/v1/chat/completions")
        };
        let started = std::time::Instant::now();
        let client = build_no_proxy_client(Duration::from_secs(75));
        let resp = match client
            .post(&chat_url)
            .header(reqwest::header::AUTHORIZATION, "Bearer ccs-local")
            .json(&serde_json::json!({
                "model": target.served_name,
                "messages": [{ "role": "user", "content": "Reply with OK." }],
                "max_tokens": 64,
                "temperature": 0
            }))
            .send()
            .await
        {
            Ok(r) => r,
            Err(err) => {
                return Ok(LocalServiceTestResult {
                    ok: false,
                    latency_ms: started.elapsed().as_millis() as u64,
                    reply_preview: None,
                    error: Some(err.to_string()),
                });
            }
        };

        let status = resp.status();
        let latency_ms = started.elapsed().as_millis() as u64;
        if !status.is_success() {
            let body = resp.text().await.unwrap_or_default();
            return Ok(LocalServiceTestResult {
                ok: false,
                latency_ms,
                reply_preview: None,
                error: Some(format!(
                    "HTTP {status}: {}",
                    truncate_tail_utf8(body.trim(), 240)
                )),
            });
        }
        let body: serde_json::Value = match resp.json().await {
            Ok(v) => v,
            Err(err) => {
                return Ok(LocalServiceTestResult {
                    ok: false,
                    latency_ms,
                    reply_preview: None,
                    error: Some(format!("Invalid JSON response from model endpoint: {err}")),
                });
            }
        };
        let Some(first_choice) = body
            .get("choices")
            .and_then(|c| c.as_array())
            .and_then(|arr| arr.first())
        else {
            return Ok(LocalServiceTestResult {
                ok: false,
                latency_ms,
                reply_preview: None,
                error: Some("Model response is missing a non-empty 'choices' array".to_string()),
            });
        };
        let msg = &first_choice["message"];
        let text = msg["content"]
            .as_str()
            .filter(|s| !s.trim().is_empty())
            .or_else(|| {
                msg["reasoning_content"]
                    .as_str()
                    .filter(|s| !s.trim().is_empty())
            })
            .or_else(|| msg["reasoning"].as_str().filter(|s| !s.trim().is_empty()))
            .or_else(|| {
                msg["tool_calls"]
                    .as_array()
                    .is_some_and(|a| !a.is_empty())
                    .then_some("[tool call]")
            })
            .map(|s| s.trim().to_string());
        let Some(reply) = text else {
            return Ok(LocalServiceTestResult {
                ok: false,
                latency_ms,
                reply_preview: None,
                error: Some("Model returned an empty completion message".to_string()),
            });
        };
        Ok(LocalServiceTestResult {
            ok: true,
            latency_ms,
            reply_preview: Some(truncate_tail_utf8(&reply, 120)),
            error: None,
        })
    }

    pub async fn reconcile_on_startup(&self, state: AppState) {
        let records = load_persisted_services();
        let mut sources_to_start: HashSet<String> = HashSet::new();
        if let Ok(rows) = state.db.list_active_local_source_bindings() {
            for row in rows {
                if is_active_local_row(&state.db, &row) {
                    sources_to_start.insert(row.source_id);
                }
            }
        }

        let health_client = build_no_proxy_client(Duration::from_secs(2));
        let mut stale_pids: Vec<(String, u32, Vec<&'static str>, Vec<String>)> = Vec::new();
        let mut healthy_bound: HashSet<String> = HashSet::new();
        for rec in &records {
            if !sources_to_start.contains(&rec.source_id) {
                if !rec.keep_alive {
                    if let Some(pid) = rec.pid {
                        let (eng, args) = pid_markers_for_record(rec);
                        stale_pids.push((rec.source_id.clone(), pid, eng, args));
                    }
                }
                continue;
            }
            if rec.is_remote {
                if let Some(pid) = rec.pid {
                    let (eng, args) = pid_markers_for_record(rec);
                    stale_pids.push((rec.source_id.clone(), pid, eng, args));
                }
                continue;
            }
            let already_serving = if rec.engine == LocalEngine::Ollama {
                let ver_url = format!("{}/api/version", rec.endpoint_url.trim_end_matches('/'));
                health_client
                    .get(&ver_url)
                    .send()
                    .await
                    .is_ok_and(|r| r.status().is_success())
            } else {
                Self::endpoint_serving_model(
                    &health_client,
                    &rec.endpoint_url,
                    Some(&rec.served_name),
                )
                .await
            };
            if already_serving {
                healthy_bound.insert(rec.source_id.clone());
            } else if !rec.keep_alive {
                if let Some(pid) = rec.pid {
                    let (eng, args) = pid_markers_for_record(rec);
                    stale_pids.push((rec.source_id.clone(), pid, eng, args));
                }
            }
        }

        if !stale_pids.is_empty() {
            let mut cleared_ids = HashSet::new();
            for (sid, pid, eng, args) in stale_pids {
                terminate_detached_pid(pid, &eng, &args).await;
                cleared_ids.insert(sid);
            }
            let _ = update_persisted_services(move |items| {
                for rec in items.iter_mut() {
                    if cleared_ids.contains(&rec.source_id) {
                        rec.pid = None;
                    }
                }
                Ok(())
            });
        }

        for rec in records {
            if !rec.managed {
                continue;
            }
            if !sources_to_start.contains(&rec.source_id) {
                continue;
            }
            if healthy_bound.contains(&rec.source_id) {
                continue;
            }
            log::info!(
                "[local_models] Auto-starting bound runtime on startup: {}",
                rec.source_id
            );
            if let Err(err) = self.start_service(&state, &rec.source_id).await {
                log::warn!(
                    "[local_models] Failed auto-starting '{}' on startup: {err}",
                    rec.source_id
                );
            }
        }
    }

    pub async fn set_keep_alive(&self, source_id: &str, keep_alive: bool) -> Result<(), AppError> {
        if let Some(entry) = self.children.lock().await.get_mut(source_id) {
            entry.keep_alive = keep_alive;
        }
        let sid = source_id.to_string();
        update_persisted_services(move |records| {
            if let Some(rec) = records.iter_mut().find(|r| r.source_id == sid) {
                rec.keep_alive = keep_alive;
            }
            Ok(())
        })?;
        Ok(())
    }

    pub async fn shutdown_non_keepalive(&self) {
        let mut stopped = Vec::new();
        let mut stopped_ids = HashSet::new();
        {
            let mut guard = self.children.lock().await;
            let to_stop: Vec<String> = guard
                .iter()
                .filter(|(_, child)| !child.keep_alive)
                .map(|(id, _)| id.clone())
                .collect();
            for id in to_stop {
                if let Some(running) = guard.remove(&id) {
                    stopped_ids.insert(id);
                    stopped.push(running);
                }
            }
        }

        let detached_to_stop: Vec<(String, u32, Vec<&'static str>, Vec<String>)> =
            load_persisted_services()
                .into_iter()
                .filter(|rec| !rec.keep_alive && !stopped_ids.contains(&rec.source_id))
                .filter_map(|rec| {
                    let pid = rec.pid?;
                    let (eng, args) = pid_markers_for_record(&rec);
                    Some((rec.source_id, pid, eng, args))
                })
                .collect();

        let child_tasks = stopped.into_iter().map(|running| async move {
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
                        Duration::from_secs(3),
                        stop_remote_managed_container(&target, &container),
                    )
                    .await;
                }
            }
        });
        let detached_tasks = detached_to_stop.iter().map(|(sid, pid, eng, args)| {
            let sid_str = sid.as_str();
            let pid_val = *pid;
            async move {
                log::info!("Stopping detached non-keep-alive runtime: {sid_str} (pid={pid_val})");
                terminate_detached_pid(pid_val, eng, args).await;
            }
        });
        futures::future::join(
            futures::future::join_all(child_tasks),
            futures::future::join_all(detached_tasks),
        )
        .await;

        let mut all_cleared = stopped_ids;
        for (sid, _, _, _) in detached_to_stop {
            all_cleared.insert(sid);
        }
        if !all_cleared.is_empty() {
            let _ = update_persisted_services(move |records| {
                for rec in records.iter_mut() {
                    if all_cleared.contains(&rec.source_id) {
                        rec.pid = None;
                    }
                }
                Ok(())
            });
        }
    }
}
