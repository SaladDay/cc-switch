use crate::app_config::AppType;
use crate::error::AppError;
use crate::provider::{LocalSourceMeta, Provider, ProviderMeta};
use crate::services::ProviderService;
use crate::store::AppState;
use serde_json::{json, Value};
use std::collections::HashSet;

use super::domain::{ContextTokens, LoopbackUrl, ServedName, SourceId};
use super::types::{ActiveBindingDto, BindableAppId, LocalServiceDto};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LocalBindCapability {
    Supported { is_additive: bool },
    Unsupported { reason: &'static str },
}

pub const fn local_bind_capability(app: &AppType) -> LocalBindCapability {
    match app {
        AppType::Claude => LocalBindCapability::Supported { is_additive: false },
        AppType::Codex => LocalBindCapability::Supported { is_additive: false },
        AppType::Gemini => LocalBindCapability::Unsupported {
            reason: "Gemini CLI requires native Gemini endpoints; local OpenAI-compatible translation is not yet supported",
        },
        AppType::OpenCode => LocalBindCapability::Supported { is_additive: true },
        AppType::ClaudeDesktop => LocalBindCapability::Unsupported {
            reason: "Claude Desktop uses managed gateway routing rather than local direct configs",
        },
        AppType::GrokBuild => LocalBindCapability::Unsupported {
            reason: "Grok Build local model binding is deferred beyond M1",
        },
        AppType::OpenClaw => LocalBindCapability::Unsupported {
            reason: "OpenClaw local model binding is deferred beyond M1",
        },
        AppType::Hermes => LocalBindCapability::Unsupported {
            reason: "Hermes local model binding is deferred beyond M1",
        },
        AppType::Pi => LocalBindCapability::Unsupported {
            reason: "Pi local model binding is deferred beyond M1",
        },
        AppType::Mcode => LocalBindCapability::Unsupported {
            reason: "Mcode local model binding is deferred beyond M1",
        },
        AppType::Kimi => LocalBindCapability::Unsupported {
            reason: "Kimi CLI local model binding is deferred beyond M1",
        },
        AppType::Dsh => LocalBindCapability::Unsupported {
            reason: "Dsh local model binding is deferred beyond M1",
        },
        AppType::Agy => LocalBindCapability::Unsupported {
            reason: "Antigravity local model binding is deferred beyond M1",
        },
        AppType::Omp => LocalBindCapability::Unsupported {
            reason: "OMP local model binding is deferred beyond M1",
        },
        AppType::Copilot => LocalBindCapability::Unsupported {
            reason: "Copilot CLI local model binding is deferred beyond M1",
        },
        AppType::WorkBuddy => LocalBindCapability::Unsupported {
            reason: "WorkBuddy local model binding is deferred beyond M1",
        },
    }
}

fn require_bind_capability(app: &AppType) -> Result<bool, AppError> {
    match local_bind_capability(app) {
        LocalBindCapability::Supported { is_additive } => Ok(is_additive),
        LocalBindCapability::Unsupported { reason } => Err(AppError::InvalidInput(format!(
            "App '{}' does not support local model binding: {reason}",
            app.as_str()
        ))),
    }
}

pub fn build_local_provider_payload(
    app: &AppType,
    service: &LocalServiceDto,
    effective_ctx: ContextTokens,
) -> Result<(Value, ProviderMeta), AppError> {
    let endpoint = LoopbackUrl::parse(&service.endpoint_url)
        .map_err(|e| AppError::InvalidInput(e.to_string()))?;
    let served = ServedName::parse(&service.served_name)
        .map_err(|e| AppError::InvalidInput(e.to_string()))?;
    let source_id =
        SourceId::parse(&service.source_id).map_err(|e| AppError::InvalidInput(e.to_string()))?;

    let raw_root = endpoint.to_url_string();
    let trimmed_root = raw_root.trim_end_matches('/');
    let base_root = trimmed_root
        .strip_suffix("/v1")
        .unwrap_or(trimmed_root)
        .trim_end_matches('/')
        .to_string();
    let openai_v1 = format!("{base_root}/v1");
    let model = served.as_str();

    let mut meta = ProviderMeta {
        local_source: Some(LocalSourceMeta {
            source_id: source_id.as_str().to_string(),
            device_id: Some(service.device_id.clone()),
            engine: Some(service.engine.as_str().to_string()),
            served_name: model.to_string(),
            effective_context: Some(effective_ctx.get()),
            model_id: service.model_id.clone(),
            endpoint_url: Some(base_root.clone()),
        }),
        ..Default::default()
    };

    let settings_config = match app {
        AppType::Claude => {
            let auto_compact = ((effective_ctx.get() as f64) * 0.85).round() as u64;
            let max_output_tokens = (effective_ctx.get() / 8).clamp(4096, 16384);
            meta.api_format = Some("openai_chat".to_string());
            json!({
                "env": {
                    "ANTHROPIC_AUTH_TOKEN": "ccs-local",
                    "ANTHROPIC_BASE_URL": base_root,
                    "ANTHROPIC_MODEL": model,
                    "ANTHROPIC_SMALL_FAST_MODEL": model,
                    "ANTHROPIC_DEFAULT_SONNET_MODEL": model,
                    "ANTHROPIC_DEFAULT_OPUS_MODEL": model,
                    "ANTHROPIC_DEFAULT_HAIKU_MODEL": model,
                    "CLAUDE_CODE_MAX_CONTEXT_TOKENS": effective_ctx.get().to_string(),
                    "CLAUDE_CODE_MAX_OUTPUT_TOKENS": max_output_tokens.to_string(),
                    "CLAUDE_CODE_AUTO_COMPACT_WINDOW": auto_compact.to_string(),
                    "CLAUDE_CODE_AUTO_MODE_SERVER": "0",
                    "CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS": "1",
                    "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1"
                }
            })
        }
        AppType::Codex => {
            meta.api_format = Some("openai_chat".to_string());
            let mut provider_table = toml_edit::Table::new();
            provider_table.insert("name", toml_edit::value("custom"));
            provider_table.insert("base_url", toml_edit::value(openai_v1));
            provider_table.insert("wire_api", toml_edit::value("responses"));
            provider_table.insert("requires_openai_auth", toml_edit::value(true));

            let mut providers_table = toml_edit::Table::new();
            providers_table.set_implicit(true);
            providers_table.insert("custom", toml_edit::Item::Table(provider_table));

            let auto_compact_limit = ((effective_ctx.get() as f64) * 0.85).round() as i64;
            let mut doc = toml_edit::DocumentMut::new();
            doc.insert("model_provider", toml_edit::value("custom"));
            doc.insert("model", toml_edit::value(model));
            doc.insert("web_search", toml_edit::value("disabled"));
            doc.insert(
                "model_context_window",
                toml_edit::value(effective_ctx.get() as i64),
            );
            doc.insert(
                "model_auto_compact_token_limit",
                toml_edit::value(auto_compact_limit),
            );
            doc.insert("model_providers", toml_edit::Item::Table(providers_table));
            let config_toml = doc.to_string();
            crate::codex_config::validate_config_toml(&config_toml)?;
            json!({
                "auth": {
                    "OPENAI_API_KEY": "ccs-local"
                },
                "config": config_toml,
                "modelCatalog": {
                    "models": [
                        {
                            "model": model,
                            "displayName": service.display_name,
                            "contextWindow": effective_ctx.get()
                        }
                    ]
                }
            })
        }
        AppType::OpenCode => {
            let output_limit = (effective_ctx.get() / 8).clamp(4096, 16384);
            json!({
                "npm": "@ai-sdk/openai-compatible",
                "name": format!("{} ({})", service.display_name, service.engine.as_str()),
                "options": {
                    "baseURL": openai_v1,
                    "apiKey": "ccs-local"
                },
                "models": {
                    model: {
                        "name": service.display_name,
                        "limit": {
                            "context": effective_ctx.get(),
                            "output": output_limit
                        }
                    }
                }
            })
        }
        other => {
            return Err(AppError::InvalidInput(format!(
                "Unsupported local bind target: {}",
                other.as_str()
            )));
        }
    };

    Ok((settings_config, meta))
}

fn deterministic_local_provider_id(source_id: &str) -> String {
    let raw = source_id.strip_prefix("ccs-local:").unwrap_or(source_id);
    let mut slug: String = raw
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c.to_ascii_lowercase()
            } else {
                '-'
            }
        })
        .collect();
    if slug.len() > 48 {
        slug.truncate(48);
    }
    format!("local-{slug}")
}

fn opencode_prev_model_backup_path() -> std::path::PathBuf {
    crate::config::get_app_config_dir()
        .join("local")
        .join("opencode_prev_model.json")
}

fn save_opencode_prev_model_if_unbacked() {
    let backup_path = opencode_prev_model_backup_path();
    let has_valid_backup = std::fs::read_to_string(&backup_path)
        .ok()
        .and_then(|raw| serde_json::from_str::<Value>(&raw).ok())
        .and_then(|v| {
            v.get("model")
                .and_then(Value::as_str)
                .map(|s| !s.is_empty())
        })
        .unwrap_or(false);
    if has_valid_backup {
        return;
    }
    if let Ok(Some(cur)) = crate::opencode_config::get_default_model() {
        let trimmed = cur.trim();
        if !trimmed.is_empty() && !trimmed.starts_with("local-") {
            let _ = super::discovery::atomic_write_json(&backup_path, &json!({ "model": trimmed }));
        }
    }
}

fn restore_opencode_prev_model_if_pointing_to(provider_id: &str) {
    let prefix = format!("{provider_id}/");
    let Ok(Some(cur)) = crate::opencode_config::get_default_model() else {
        return;
    };
    if !cur.starts_with(&prefix) {
        return;
    }
    let backup_path = opencode_prev_model_backup_path();
    let prev = std::fs::read_to_string(&backup_path)
        .ok()
        .and_then(|raw| serde_json::from_str::<Value>(&raw).ok())
        .and_then(|v| v.get("model").and_then(Value::as_str).map(str::to_string));
    if let Some(prev_model) = prev.filter(|m| !m.trim().is_empty()) {
        if let Err(err) = crate::opencode_config::set_default_model(&prev_model) {
            log::warn!("[local_models] Failed to restore OpenCode default model: {err}");
        }
        let _ = std::fs::remove_file(&backup_path);
    } else if let Err(err) = crate::opencode_config::clear_default_model() {
        log::warn!("[local_models] Failed to clear OpenCode default model: {err}");
    }
}

async fn upsert_and_activate_app(
    state: &AppState,
    bindable: BindableAppId,
    service: &LocalServiceDto,
    effective_ctx: ContextTokens,
) -> Result<ActiveBindingDto, AppError> {
    let app = bindable.to_app_type();
    let is_additive = require_bind_capability(&app)?;
    let (settings_config, local_meta) = build_local_provider_payload(&app, service, effective_ctx)?;
    let app_str = bindable.as_str();
    let display_name = format!("{} (Local)", service.display_name);

    let existing = state
        .db
        .find_provider_by_local_source_id(app_str, &service.source_id)?;

    let provider_id = if let Some(mut prev) = existing {
        let orig_id = prev.id.clone();
        prev.name = display_name;
        prev.settings_config = settings_config;
        prev.website_url = Some(service.endpoint_url.clone());
        prev.category = Some("custom".to_string());
        let mut merged_meta = prev.meta.unwrap_or_default();
        merged_meta.local_source = local_meta.local_source;
        if matches!(bindable, BindableAppId::Claude | BindableAppId::Codex) {
            merged_meta.api_format = local_meta.api_format;
        }
        if is_additive {
            merged_meta.live_config_managed = Some(true);
            prev.meta = Some(merged_meta);
            ProviderService::update(state, app.clone(), Some(&orig_id), prev)?;
        } else {
            prev.meta = Some(merged_meta);
            state.db.save_provider(app_str, &prev)?;
        }
        orig_id
    } else {
        let mut candidate_id = deterministic_local_provider_id(&service.source_id);
        if state
            .db
            .get_provider_by_id(&candidate_id, app_str)?
            .is_some()
        {
            candidate_id = format!("local-{}", &uuid::Uuid::new_v4().simple().to_string()[..12]);
        }
        let mut provider = Provider::with_id(
            candidate_id.clone(),
            display_name,
            settings_config,
            Some(service.endpoint_url.clone()),
        );
        provider.category = Some("custom".to_string());
        provider.created_at = Some(chrono::Utc::now().timestamp_millis());
        let mut meta = local_meta;
        if is_additive {
            meta.live_config_managed = Some(true);
            provider.meta = Some(meta);
            ProviderService::add(state, app.clone(), provider, false)?;
        } else {
            provider.meta = Some(meta);
            state.db.save_provider(app_str, &provider)?;
        }
        candidate_id
    };

    if is_additive {
        if bindable == BindableAppId::Opencode {
            save_opencode_prev_model_if_unbacked();
        }
        ProviderService::switch(state, app, &provider_id)?;
        if bindable == BindableAppId::Opencode {
            if let Ok(model) = ServedName::parse(&service.served_name) {
                if let Err(err) = crate::opencode_config::set_default_model(&format!(
                    "{provider_id}/{}",
                    model.as_str()
                )) {
                    log::warn!("[local_models] Failed to set OpenCode default model: {err}");
                }
            }
        }
    } else {
        let mode = crate::mode::current::mode_state(&app);
        let res = if mode.is_proxy() && mode.attached {
            if mode.routes_to(&provider_id) {
                crate::mode::controller::resync_route(state, &app).await
            } else {
                crate::mode::controller::set_route(state, &app, &provider_id)
                    .await
                    .map(|_| ())
            }
        } else {
            crate::mode::controller::enter_with_route(state, &app, false, Some(&provider_id)).await
        };
        res.map_err(|err| {
            AppError::Message(format!(
                "Failed activating CC Switch local proxy for {}: {err}",
                bindable.as_str()
            ))
        })?;
    }

    Ok(ActiveBindingDto {
        app_type: bindable,
        provider_id,
        is_current: true,
    })
}

pub(crate) fn is_active_local_row(
    db: &crate::database::Database,
    row: &crate::database::LocalSourceBindingRow,
) -> bool {
    let Some(bindable) = BindableAppId::from_app_str(&row.app_type) else {
        return false;
    };
    match bindable {
        BindableAppId::Opencode => row.live_config_managed.unwrap_or(true),
        BindableAppId::Claude | BindableAppId::Codex => {
            let app = bindable.to_app_type();
            let in_use =
                crate::mode::current::provider_for(db, &app, crate::mode::current::Purpose::InUse)
                    .ok()
                    .flatten();
            in_use.as_deref() == Some(row.provider_id.as_str())
        }
        BindableAppId::Gemini => false,
    }
}

async fn unbind_proxy_app_from_local_provider(
    state: &AppState,
    app: &AppType,
    local_provider_id: &str,
) -> Result<Option<String>, AppError> {
    let in_use =
        crate::mode::current::provider_for(&state.db, app, crate::mode::current::Purpose::InUse)?;
    let direct = crate::mode::current::direct_provider(&state.db, app)?;
    let direct_is_non_local = direct.as_ref().is_some_and(|p| {
        p.meta
            .as_ref()
            .and_then(|m| m.local_source.as_ref())
            .is_none()
    });
    let in_use_matches = in_use.as_deref() == Some(local_provider_id)
        || direct.as_ref().is_some_and(|p| p.id == local_provider_id);
    if !in_use_matches {
        return Ok(None);
    }

    let is_proxy = crate::mode::current::is_proxy(app);
    if direct_is_non_local {
        if is_proxy {
            crate::mode::controller::exit(state, app)
                .await
                .map_err(|e| {
                    AppError::Message(format!("Failed exiting proxy for {}: {e}", app.as_str()))
                })?;
        } else if let Some(d) = direct {
            ProviderService::switch(state, app.clone(), &d.id)?;
        }
        return Ok(None);
    }

    let providers = state.db.get_all_providers(app.as_str())?;
    let fallback_id = providers
        .iter()
        .find(|(id, p)| {
            id.as_str() != local_provider_id
                && p.meta
                    .as_ref()
                    .and_then(|m| m.local_source.as_ref())
                    .is_none()
        })
        .map(|(id, _)| id.clone());

    if is_proxy {
        crate::mode::controller::exit(state, app)
            .await
            .map_err(|e| {
                AppError::Message(format!("Failed exiting proxy for {}: {e}", app.as_str()))
            })?;
    }

    if let Some(fid) = fallback_id {
        ProviderService::switch(state, app.clone(), &fid)?;
        return Ok(None);
    }

    if direct.as_ref().is_some_and(|p| p.id == local_provider_id) {
        let _ = crate::settings::set_current_provider(app, None);
        let _ = state.db.set_current_provider(app.as_str(), "");
    }

    Ok(Some(format!(
        "{} has no other provider to switch back to; exited local proxy routing",
        app.as_str()
    )))
}

pub async fn apply_bindings_for_service(
    state: &AppState,
    service: &LocalServiceDto,
    target_apps: &[BindableAppId],
) -> Result<(Vec<ActiveBindingDto>, Vec<String>), AppError> {
    let mut deduped_apps: Vec<BindableAppId> = Vec::new();
    let mut seen: HashSet<BindableAppId> = HashSet::new();
    for &app in target_apps {
        if seen.insert(app) {
            deduped_apps.push(app);
        }
    }

    let effective_ctx = ContextTokens::new(service.effective_context.max(ContextTokens::K64.get()))
        .unwrap_or(ContextTokens::K64);

    let existing_bindings: Vec<_> = state
        .db
        .list_active_local_source_bindings()?
        .into_iter()
        .filter(|b| b.source_id == service.source_id && is_active_local_row(&state.db, b))
        .collect();

    let mut active_bindings = Vec::new();
    let mut warnings = Vec::new();

    for bindable in deduped_apps {
        let bound = upsert_and_activate_app(state, bindable, service, effective_ctx).await?;
        active_bindings.push(bound);
    }

    for old in existing_bindings {
        let Some(old_bindable) = BindableAppId::from_app_str(&old.app_type) else {
            continue;
        };
        if seen.contains(&old_bindable) {
            continue;
        }
        let app = old_bindable.to_app_type();
        let is_additive = matches!(
            local_bind_capability(&app),
            LocalBindCapability::Supported { is_additive: true }
        );
        if is_additive {
            if old_bindable == BindableAppId::Opencode {
                restore_opencode_prev_model_if_pointing_to(&old.provider_id);
            }
            ProviderService::remove_from_live_config(state, app, &old.provider_id)?;
        } else if let Some(warn) =
            unbind_proxy_app_from_local_provider(state, &app, &old.provider_id).await?
        {
            warnings.push(warn);
        }
    }

    Ok((active_bindings, warnings))
}

pub async fn unbind_and_cleanup_source(
    state: &AppState,
    source_id: &str,
    delete_db_rows: bool,
) -> Result<Vec<String>, AppError> {
    let rows: Vec<_> = state
        .db
        .list_active_local_source_bindings()?
        .into_iter()
        .filter(|b| b.source_id == source_id)
        .collect();
    let mut warnings = Vec::new();

    for row in rows {
        let Some(bindable) = BindableAppId::from_app_str(&row.app_type) else {
            continue;
        };
        let app = bindable.to_app_type();
        let is_additive = matches!(
            local_bind_capability(&app),
            LocalBindCapability::Supported { is_additive: true }
        );
        if is_additive {
            if is_active_local_row(&state.db, &row) {
                if bindable == BindableAppId::Opencode {
                    restore_opencode_prev_model_if_pointing_to(&row.provider_id);
                }
                if let Err(err) =
                    ProviderService::remove_from_live_config(state, app.clone(), &row.provider_id)
                {
                    warnings.push(format!(
                        "Failed removing {} live entry '{}': {err}",
                        app.as_str(),
                        row.provider_id
                    ));
                }
            }
            if delete_db_rows {
                if let Err(err) = ProviderService::delete(state, app.clone(), &row.provider_id) {
                    warnings.push(format!(
                        "Failed deleting DB provider '{}' for {}: {err}",
                        row.provider_id,
                        app.as_str()
                    ));
                }
            }
            continue;
        }

        let has_other_non_local_provider = state
            .db
            .get_all_providers(app.as_str())
            .map(|all| {
                all.iter().any(|(id, p)| {
                    id.as_str() != row.provider_id
                        && p.meta
                            .as_ref()
                            .and_then(|m| m.local_source.as_ref())
                            .is_none()
                })
            })
            .unwrap_or(false);

        if delete_db_rows && !has_other_non_local_provider {
            if is_active_local_row(&state.db, &row) && crate::mode::current::is_proxy(&app) {
                if let Err(err) = crate::mode::controller::exit(state, &app).await {
                    warnings.push(format!("Failed exiting proxy for {}: {err}", app.as_str()));
                }
            }
            if crate::mode::stack::is_member(&app, &row.provider_id).unwrap_or(false) {
                if let Err(err) =
                    crate::mode::controller::set_stack_member(state, &app, &row.provider_id, false)
                        .await
                {
                    warnings.push(format!(
                        "Failed removing {} stack member '{}': {}",
                        app.as_str(),
                        row.provider_id,
                        err.message
                    ));
                }
            }
            if crate::mode::current::direct_provider(&state.db, &app)
                .ok()
                .flatten()
                .is_some_and(|p| p.id == row.provider_id)
            {
                let _ = crate::settings::set_current_provider(&app, None);
                let _ = state.db.set_current_provider(app.as_str(), "");
            }
            if !crate::mode::current::is_referenced(&state.db, &app, &row.provider_id)
                .unwrap_or(true)
            {
                if let Err(err) = state.db.delete_provider(app.as_str(), &row.provider_id) {
                    warnings.push(format!(
                        "Failed deleting DB provider '{}' for {}: {err}",
                        row.provider_id,
                        app.as_str()
                    ));
                }
            }
            continue;
        }

        let needs_unbind = is_active_local_row(&state.db, &row)
            || crate::mode::current::direct_provider(&state.db, &app)
                .ok()
                .flatten()
                .is_some_and(|p| p.id == row.provider_id);
        if needs_unbind {
            match unbind_proxy_app_from_local_provider(state, &app, &row.provider_id).await {
                Ok(Some(w)) => warnings.push(w),
                Ok(None) => {}
                Err(err) => warnings.push(err.to_string()),
            }
        }
        if delete_db_rows
            && !crate::mode::current::is_referenced(&state.db, &app, &row.provider_id)
                .unwrap_or(true)
        {
            if let Err(err) = ProviderService::delete(state, app.clone(), &row.provider_id) {
                warnings.push(format!(
                    "Failed deleting DB provider '{}' for {}: {err}",
                    row.provider_id,
                    app.as_str()
                ));
            }
        }
    }

    Ok(warnings)
}

pub async fn sync_bound_provider_endpoints(
    state: &AppState,
    service: &LocalServiceDto,
) -> Result<(), AppError> {
    let effective_ctx = ContextTokens::new(service.effective_context.max(ContextTokens::K64.get()))
        .unwrap_or(ContextTokens::K64);
    let rows: Vec<_> = state
        .db
        .list_active_local_source_bindings()?
        .into_iter()
        .filter(|b| b.source_id == service.source_id)
        .collect();

    for row in rows {
        let Some(bindable) = BindableAppId::from_app_str(&row.app_type) else {
            continue;
        };
        let app = bindable.to_app_type();
        let Ok(Some(mut provider)) = state.db.get_provider_by_id(&row.provider_id, app.as_str())
        else {
            continue;
        };
        let (settings_config, local_meta) =
            build_local_provider_payload(&app, service, effective_ctx)?;
        provider.settings_config = settings_config;
        provider.website_url = Some(service.endpoint_url.clone());
        let mut merged = provider.meta.unwrap_or_default();
        merged.local_source = local_meta.local_source;
        if matches!(bindable, BindableAppId::Claude | BindableAppId::Codex) {
            merged.api_format = local_meta.api_format;
        }
        provider.meta = Some(merged);

        if bindable == BindableAppId::Opencode {
            ProviderService::update(state, app.clone(), Some(&row.provider_id), provider)?;
            if row.live_config_managed.unwrap_or(true) {
                ProviderService::switch(state, app, &row.provider_id)?;
            }
        } else if matches!(bindable, BindableAppId::Claude | BindableAppId::Codex) {
            state.db.save_provider(app.as_str(), &provider)?;
            if is_active_local_row(&state.db, &row) && crate::mode::current::is_proxy(&app) {
                let _ = crate::mode::controller::resync_route(state, &app).await;
            }
        }
    }

    Ok(())
}
