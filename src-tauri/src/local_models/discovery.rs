use crate::config::get_app_config_dir;
use crate::database::Database;
use crate::error::AppError;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::time::Duration;

use super::catalog::match_catalog_model_id_by_served_name;
use super::domain::{ContextTokens, M1ObservedContext, SourceId, MIN_CODING_CONTEXT_TOKENS};
use super::types::{ActiveBindingDto, BindableAppId, LocalEngine, LocalServiceDto, ServiceStatus};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PersistedServiceRecord {
    pub source_id: String,
    pub device_id: String,
    pub display_name: String,
    pub served_name: String,
    #[serde(default)]
    pub model_id: Option<String>,
    pub engine: LocalEngine,
    pub endpoint_url: String,
    pub effective_context: u32,
    pub weight_gb: f64,
    pub managed: bool,
    pub keep_alive: bool,
    #[serde(default)]
    pub recipe_id: Option<String>,
    #[serde(default)]
    pub is_remote: bool,
    #[serde(default)]
    pub ssh_target: Option<String>,
    #[serde(default)]
    pub remote_container_name: Option<String>,
    #[serde(default)]
    pub remote_port: Option<u16>,
    #[serde(default)]
    pub gpu_indices: Vec<u32>,
    #[serde(default)]
    pub local_model_path: Option<String>,
    #[serde(default)]
    pub pid: Option<u32>,
}

pub(crate) fn atomic_write_json<T: Serialize + ?Sized>(
    path: &Path,
    value: &T,
) -> Result<(), AppError> {
    let json = serde_json::to_string_pretty(value).map_err(|e| {
        AppError::Config(format!(
            "failed to serialize JSON for {}: {e}",
            path.display()
        ))
    })?;
    crate::config::atomic_write(path, json.as_bytes())
}

static SERVICES_FILE_LOCK: std::sync::OnceLock<std::sync::Mutex<()>> = std::sync::OnceLock::new();

fn services_file_lock() -> &'static std::sync::Mutex<()> {
    SERVICES_FILE_LOCK.get_or_init(|| std::sync::Mutex::new(()))
}

fn services_file_path() -> PathBuf {
    get_app_config_dir().join("local").join("services.json")
}

fn load_persisted_services_strict_unlocked() -> Result<Vec<PersistedServiceRecord>, AppError> {
    let path = services_file_path();
    match std::fs::read_to_string(&path) {
        Ok(raw) => match serde_json::from_str(&raw) {
            Ok(records) => Ok(records),
            Err(err) => {
                log::warn!(
                    "[local_models] Corrupt services state at {}: {err}; quarantining",
                    path.display()
                );
                super::hardware::quarantine_corrupt_json(&path);
                Err(AppError::Config(format!(
                    "Corrupt local services configuration at {}: {err}",
                    path.display()
                )))
            }
        },
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(Vec::new()),
        Err(err) => Err(AppError::io(&path, err)),
    }
}

pub fn load_persisted_services() -> Vec<PersistedServiceRecord> {
    let _guard = services_file_lock()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    match load_persisted_services_strict_unlocked() {
        Ok(records) => records,
        Err(err) => {
            log::warn!("[local_models] Falling back to empty persisted services list: {err}");
            Vec::new()
        }
    }
}

pub(crate) fn update_persisted_services<F, T>(mutator: F) -> Result<T, AppError>
where
    F: FnOnce(&mut Vec<PersistedServiceRecord>) -> Result<T, AppError>,
{
    let _guard = services_file_lock()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let mut records = load_persisted_services_strict_unlocked()?;
    let res = mutator(&mut records)?;
    atomic_write_json(&services_file_path(), &records)?;
    Ok(res)
}

pub(crate) fn ollama_tag_matches(a: &str, b: &str) -> bool {
    fn norm(s: &str) -> &str {
        let t = s.trim();
        t.strip_suffix(":latest").unwrap_or(t)
    }
    norm(a).eq_ignore_ascii_case(norm(b))
}

pub fn upsert_persisted_service(record: PersistedServiceRecord) -> Result<(), AppError> {
    update_persisted_services(|records| {
        if let Some(slot) = records.iter_mut().find(|r| r.source_id == record.source_id) {
            *slot = record;
        } else {
            records.push(record);
        }
        Ok(())
    })
}

pub fn remove_persisted_service(
    source_id: &str,
) -> Result<Option<PersistedServiceRecord>, AppError> {
    update_persisted_services(|records| {
        let idx = records.iter().position(|r| r.source_id == source_id);
        Ok(idx.map(|i| records.remove(i)))
    })
}

pub fn parse_ollama_num_ctx_from_show(json: &serde_json::Value) -> u32 {
    if let Some(params_str) = json.get("parameters").and_then(|v| v.as_str()) {
        if let Some(val) = extract_num_ctx_line(params_str) {
            return val;
        }
    }
    if let Some(modelfile_str) = json.get("modelfile").and_then(|v| v.as_str()) {
        if let Some(val) = extract_num_ctx_line(modelfile_str) {
            return val;
        }
    }
    // Ollama silently defaults runtime context to 4096 tokens unless num_ctx is explicitly raised.
    4096
}

fn extract_num_ctx_line(text: &str) -> Option<u32> {
    for line in text.lines() {
        let trimmed = line.trim();
        let tokens: Vec<&str> = trimmed.split_whitespace().collect();
        for window in tokens.windows(2) {
            if window[0].eq_ignore_ascii_case("num_ctx") {
                if let Ok(parsed) = window[1].parse::<u32>() {
                    if parsed > 0 {
                        return Some(parsed);
                    }
                }
            }
        }
    }
    None
}

pub(crate) fn classify_observed_context(raw_tokens: u32) -> (u32, bool) {
    let obs = M1ObservedContext::classify(raw_tokens.max(1))
        .unwrap_or(M1ObservedContext::Adequate(ContextTokens::K64));
    (obs.tokens(), obs.needs_upgrade())
}

#[derive(Debug, Clone)]
pub struct ProbedOllamaModel {
    pub name: String,
    pub size: u64,
    pub effective_context: u32,
    pub needs_context_upgrade: bool,
}

#[derive(Debug, Deserialize)]
struct OllamaTagsResponse {
    #[serde(default)]
    models: Vec<OllamaTagModel>,
}

#[derive(Debug, Deserialize)]
struct OllamaTagModel {
    name: String,
    #[serde(default)]
    size: u64,
}

#[derive(Debug, Deserialize)]
struct OllamaPsResponse {
    #[serde(default)]
    models: Vec<OllamaPsModel>,
}

#[derive(Debug, Deserialize)]
struct OllamaPsModel {
    name: String,
    #[serde(default)]
    context_length: Option<u32>,
}

#[derive(Debug, Deserialize)]
struct OpenAiModelsResponse {
    #[serde(default)]
    data: Vec<OpenAiModelEntry>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct OpenAiModelEntry {
    pub id: String,
    #[serde(default)]
    pub max_model_len: Option<u32>,
}

pub async fn probe_ollama(
    client: &reqwest::Client,
    endpoint_url: &str,
) -> (Option<String>, Vec<ProbedOllamaModel>) {
    let base = endpoint_url.trim_end_matches('/');
    let version = match client.get(format!("{base}/api/version")).send().await {
        Ok(resp) if resp.status().is_success() => {
            resp.json::<serde_json::Value>().await.ok().and_then(|v| {
                v.get("version")
                    .and_then(|s| s.as_str())
                    .map(str::to_string)
            })
        }
        Ok(resp) if !resp.status().is_server_error() => None,
        _ => return (None, Vec::new()),
    };

    let Ok(tags_resp) = client.get(format!("{base}/api/tags")).send().await else {
        return (version, Vec::new());
    };
    if !tags_resp.status().is_success() {
        return (version, Vec::new());
    }
    let Ok(tags) = tags_resp.json::<OllamaTagsResponse>().await else {
        return (version, Vec::new());
    };

    let ps_map: HashMap<String, Option<u32>> =
        match client.get(format!("{base}/api/ps")).send().await {
            Ok(resp) if resp.status().is_success() => resp
                .json::<OllamaPsResponse>()
                .await
                .map(|ps| {
                    ps.models
                        .into_iter()
                        .map(|m| (m.name, m.context_length))
                        .collect()
                })
                .unwrap_or_default(),
            _ => HashMap::new(),
        };

    let show_futs = tags.models.into_iter().map(|model| {
        let show_url = format!("{base}/api/show");
        let ps_ctx_opt = ps_map.get(&model.name).copied().flatten();
        async move {
            let mut raw_ctx = 4096_u32;
            if let Ok(show_resp) = client
                .post(&show_url)
                .json(&serde_json::json!({ "model": model.name }))
                .send()
                .await
            {
                if show_resp.status().is_success() {
                    if let Ok(show_json) = show_resp.json::<serde_json::Value>().await {
                        raw_ctx = parse_ollama_num_ctx_from_show(&show_json);
                    }
                }
            }
            if let Some(ps_ctx) = ps_ctx_opt {
                if ps_ctx >= raw_ctx {
                    raw_ctx = ps_ctx;
                }
            }
            let base_tagless = model.name.strip_suffix(":latest").unwrap_or(&model.name);
            if raw_ctx < MIN_CODING_CONTEXT_TOKENS
                && (base_tagless.ends_with("-64k")
                    || base_tagless.ends_with("-128k")
                    || base_tagless.ends_with("-256k")
                    || base_tagless.ends_with("-1m"))
            {
                raw_ctx = MIN_CODING_CONTEXT_TOKENS;
            }
            let (effective_context, needs_context_upgrade) = classify_observed_context(raw_ctx);
            ProbedOllamaModel {
                name: model.name,
                size: model.size,
                effective_context,
                needs_context_upgrade,
            }
        }
    });
    let out = futures::future::join_all(show_futs).await;

    (version, out)
}

pub async fn probe_openai_compat(
    client: &reqwest::Client,
    endpoint_url: &str,
) -> Option<Vec<OpenAiModelEntry>> {
    let base = endpoint_url.trim_end_matches('/');
    let models_url = if base.ends_with("/v1") {
        format!("{base}/models")
    } else {
        format!("{base}/v1/models")
    };
    let resp = client.get(&models_url).send().await.ok()?;
    if !resp.status().is_success() {
        return None;
    }
    let parsed = resp.json::<OpenAiModelsResponse>().await.ok()?;
    Some(parsed.data)
}

pub fn build_no_proxy_client(timeout: Duration) -> reqwest::Client {
    reqwest::Client::builder()
        .no_proxy()
        .timeout(timeout)
        .build()
        .unwrap_or_else(|_| reqwest::Client::new())
}

pub async fn discover_services(
    db: &Database,
    _active_device_id: &str,
) -> Result<Vec<LocalServiceDto>, AppError> {
    let client = build_no_proxy_client(Duration::from_secs(2));
    let persisted = load_persisted_services();
    let persisted_by_source: HashMap<String, PersistedServiceRecord> = persisted
        .iter()
        .cloned()
        .map(|r| (r.source_id.clone(), r))
        .collect();
    let persisted_by_url_and_name: HashMap<(String, String), PersistedServiceRecord> = persisted
        .iter()
        .cloned()
        .map(|r| {
            (
                (
                    r.endpoint_url
                        .trim_end_matches('/')
                        .trim_end_matches("/v1")
                        .to_string(),
                    r.served_name.to_ascii_lowercase(),
                ),
                r,
            )
        })
        .collect();

    let in_use_claude = crate::mode::current::provider_for(
        db,
        &crate::app_config::AppType::Claude,
        crate::mode::current::Purpose::InUse,
    )
    .ok()
    .flatten();
    let in_use_codex = crate::mode::current::provider_for(
        db,
        &crate::app_config::AppType::Codex,
        crate::mode::current::Purpose::InUse,
    )
    .ok()
    .flatten();

    let bindings: Vec<crate::database::LocalSourceBindingRow> =
        db.list_active_local_source_bindings()?;
    let mut bindings_by_source: HashMap<String, Vec<ActiveBindingDto>> = HashMap::new();
    for row in bindings {
        let Some(app_type) = BindableAppId::from_app_str(&row.app_type) else {
            continue;
        };
        let (active, is_current) = match app_type {
            BindableAppId::Opencode => {
                let live = row.live_config_managed.unwrap_or(true);
                (live, live)
            }
            BindableAppId::Claude => {
                let cur = in_use_claude.as_deref() == Some(row.provider_id.as_str());
                (cur, cur)
            }
            BindableAppId::Codex => {
                let cur = in_use_codex.as_deref() == Some(row.provider_id.as_str());
                (cur, cur)
            }
            BindableAppId::Gemini => (false, false),
        };
        if active {
            bindings_by_source
                .entry(row.source_id)
                .or_default()
                .push(ActiveBindingDto {
                    app_type,
                    provider_id: row.provider_id,
                    is_current,
                });
        }
    }

    let ollama_url = "http://127.0.0.1:11434";
    let (
        (ollama_ver, ollama_models),
        lmstudio_models,
        llamacpp_models,
        mlx_vllm_models,
        sglang_models,
        docker_mr_models,
    ) = tokio::join!(
        probe_ollama(&client, ollama_url),
        probe_openai_compat(&client, "http://127.0.0.1:1234"),
        probe_openai_compat(&client, "http://127.0.0.1:8080"),
        probe_openai_compat(&client, "http://127.0.0.1:8000"),
        probe_openai_compat(&client, "http://127.0.0.1:30000"),
        probe_openai_compat(&client, "http://127.0.0.1:12434/engines"),
    );

    let mut services: Vec<LocalServiceDto> = Vec::new();
    let mut seen_source_ids: HashSet<String> = HashSet::new();

    for model in ollama_models {
        let tagless = model.name.strip_suffix(":latest").unwrap_or(&model.name);
        let candidate_primary = SourceId::from_parts(LocalEngine::Ollama, "local", &model.name)
            .as_str()
            .to_string();
        let candidate_tagless = SourceId::from_parts(LocalEngine::Ollama, "local", tagless)
            .as_str()
            .to_string();
        let persisted_rec = persisted_by_source
            .get(&candidate_primary)
            .or_else(|| persisted_by_source.get(&candidate_tagless))
            .or_else(|| {
                persisted.iter().find(|r| {
                    !r.is_remote
                        && r.engine == LocalEngine::Ollama
                        && ollama_tag_matches(&r.served_name, &model.name)
                })
            });
        let source_id = persisted_rec
            .map(|r| r.source_id.clone())
            .unwrap_or(candidate_primary);
        if !seen_source_ids.insert(source_id.clone()) {
            continue;
        }
        let weight_gb = ((model.size as f64) / (1024.0 * 1024.0 * 1024.0) * 10.0).round() / 10.0;
        let model_id = persisted_rec
            .and_then(|r| r.model_id.clone())
            .or_else(|| match_catalog_model_id_by_served_name(&model.name));
        let bound_tools = bindings_by_source.remove(&source_id).unwrap_or_default();

        services.push(LocalServiceDto {
            source_id,
            device_id: persisted_rec
                .map(|r| r.device_id.clone())
                .unwrap_or_else(|| "local".to_string()),
            display_name: persisted_rec
                .map(|r| r.display_name.clone())
                .unwrap_or_else(|| model.name.clone()),
            served_name: model.name,
            model_id,
            engine: LocalEngine::Ollama,
            engine_version: ollama_ver.clone(),
            status: ServiceStatus::Running,
            endpoint_url: ollama_url.to_string(),
            effective_context: model.effective_context,
            needs_context_upgrade: model.needs_context_upgrade,
            measured_tok_s: None,
            weight_gb: if weight_gb > 0.0 {
                weight_gb
            } else {
                persisted_rec.map(|r| r.weight_gb).unwrap_or(0.0)
            },
            managed: persisted_rec.map(|r| r.managed).unwrap_or(false),
            keep_alive: persisted_rec.map(|r| r.keep_alive).unwrap_or(true),
            removable: true,
            supports_anthropic: LocalEngine::Ollama.supports_anthropic(),
            is_remote: persisted_rec.map(|r| r.is_remote).unwrap_or(false),
            ssh_target: persisted_rec.and_then(|r| r.ssh_target.clone()),
            gpu_indices: persisted_rec
                .map(|r| r.gpu_indices.clone())
                .unwrap_or_default(),
            bound_tools,
        });
    }

    let openai_endpoints = [
        (
            LocalEngine::LmStudio,
            "http://127.0.0.1:1234",
            lmstudio_models,
        ),
        (
            LocalEngine::LlamaCpp,
            "http://127.0.0.1:8080",
            llamacpp_models,
        ),
        (
            if cfg!(target_os = "macos") {
                LocalEngine::Mlx
            } else {
                LocalEngine::Vllm
            },
            "http://127.0.0.1:8000",
            mlx_vllm_models,
        ),
        (LocalEngine::Sglang, "http://127.0.0.1:30000", sglang_models),
        (
            LocalEngine::LlamaCpp,
            "http://127.0.0.1:12434/engines",
            docker_mr_models,
        ),
    ];

    for (default_engine, url, entries_opt) in openai_endpoints {
        let Some(entries) = entries_opt else {
            continue;
        };
        let norm_url = url
            .trim_end_matches('/')
            .trim_end_matches("/v1")
            .to_string();
        for entry in entries {
            let matched_rec =
                persisted_by_url_and_name.get(&(norm_url.clone(), entry.id.to_ascii_lowercase()));
            let engine = matched_rec.map(|r| r.engine).unwrap_or(default_engine);
            let source_id = matched_rec.map(|r| r.source_id.clone()).unwrap_or_else(|| {
                SourceId::from_parts(engine, "local", &entry.id)
                    .as_str()
                    .to_string()
            });
            if !seen_source_ids.insert(source_id.clone()) {
                continue;
            }
            let raw_ctx = entry
                .max_model_len
                .or_else(|| matched_rec.map(|r| r.effective_context))
                .unwrap_or(MIN_CODING_CONTEXT_TOKENS);
            let (effective_context, needs_context_upgrade) = classify_observed_context(raw_ctx);
            let model_id = matched_rec
                .and_then(|r| r.model_id.clone())
                .or_else(|| match_catalog_model_id_by_served_name(&entry.id));
            let bound_tools = bindings_by_source.remove(&source_id).unwrap_or_default();

            services.push(LocalServiceDto {
                source_id,
                device_id: matched_rec
                    .map(|r| r.device_id.clone())
                    .unwrap_or_else(|| "local".to_string()),
                display_name: matched_rec
                    .map(|r| r.display_name.clone())
                    .unwrap_or_else(|| entry.id.clone()),
                served_name: entry.id,
                model_id,
                engine,
                engine_version: None,
                status: ServiceStatus::Running,
                endpoint_url: url.to_string(),
                effective_context,
                needs_context_upgrade,
                measured_tok_s: None,
                weight_gb: matched_rec.map(|r| r.weight_gb).unwrap_or(0.0),
                managed: matched_rec.map(|r| r.managed).unwrap_or(false),
                keep_alive: matched_rec.map(|r| r.keep_alive).unwrap_or(false),
                removable: matched_rec.is_some(),
                supports_anthropic: engine.supports_anthropic(),
                is_remote: matched_rec.map(|r| r.is_remote).unwrap_or(false),
                ssh_target: matched_rec.and_then(|r| r.ssh_target.clone()),
                gpu_indices: matched_rec
                    .map(|r| r.gpu_indices.clone())
                    .unwrap_or_default(),
                bound_tools,
            });
        }
    }

    let remaining_persisted: Vec<PersistedServiceRecord> = persisted
        .into_iter()
        .filter(|rec| seen_source_ids.insert(rec.source_id.clone()))
        .collect();
    let probe_futs = remaining_persisted.into_iter().map(|rec| {
        let client_ref = &client;
        async move {
            let clean_url = rec.endpoint_url.trim_end_matches('/').to_string();
            let should_probe = !(rec.managed
                && !rec.is_remote
                && rec.pid.is_none()
                && rec.engine != LocalEngine::Ollama);
            let is_running = if should_probe {
                probe_openai_compat(client_ref, &clean_url)
                    .await
                    .is_some_and(|entries| {
                        entries
                            .iter()
                            .any(|e| e.id.eq_ignore_ascii_case(&rec.served_name))
                    })
            } else {
                false
            };
            (rec, clean_url, is_running)
        }
    });
    for (rec, clean_url, is_running) in futures::future::join_all(probe_futs).await {
        let bound_tools = bindings_by_source
            .remove(&rec.source_id)
            .unwrap_or_default();
        let (effective_context, needs_context_upgrade) =
            classify_observed_context(rec.effective_context);

        services.push(LocalServiceDto {
            source_id: rec.source_id,
            device_id: rec.device_id,
            display_name: rec.display_name,
            served_name: rec.served_name,
            model_id: rec.model_id,
            engine: rec.engine,
            engine_version: None,
            status: if is_running {
                ServiceStatus::Running
            } else {
                ServiceStatus::Stopped
            },
            endpoint_url: clean_url,
            effective_context,
            needs_context_upgrade,
            measured_tok_s: None,
            weight_gb: rec.weight_gb,
            managed: rec.managed,
            keep_alive: rec.keep_alive,
            removable: rec.managed,
            supports_anthropic: rec.engine.supports_anthropic(),
            is_remote: rec.is_remote,
            ssh_target: rec.ssh_target,
            gpu_indices: rec.gpu_indices,
            bound_tools,
        });
    }

    services.sort_by(|a, b| {
        let status_rank = |s: ServiceStatus| match s {
            ServiceStatus::Running => 0,
            ServiceStatus::External => 1,
            ServiceStatus::TunnelDisconnected => 2,
            ServiceStatus::Stopped => 3,
            ServiceStatus::Error => 4,
        };
        status_rank(a.status)
            .cmp(&status_rank(b.status))
            .then_with(|| b.bound_tools.len().cmp(&a.bound_tools.len()))
            .then_with(|| a.display_name.cmp(&b.display_name))
    });

    Ok(services)
}
