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

    let base_root = endpoint.to_url_string();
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
            meta.api_format = Some("openai_chat".to_string());
            json!({
                "env": {
                    "ANTHROPIC_AUTH_TOKEN": "ccs-local",
                    "ANTHROPIC_BASE_URL": base_root,
                    "ANTHROPIC_MODEL": model,
                    "ANTHROPIC_DEFAULT_SONNET_MODEL": model,
                    "ANTHROPIC_DEFAULT_OPUS_MODEL": model,
                    "ANTHROPIC_DEFAULT_HAIKU_MODEL": model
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
                "config": config_toml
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

fn upsert_and_activate_app(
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
        }
        prev.meta = Some(merged_meta);

        ProviderService::update(state, app.clone(), Some(&orig_id), prev)?;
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
        }
        provider.meta = Some(meta);

        ProviderService::add(state, app.clone(), provider, is_additive)?;
        candidate_id
    };

    ProviderService::switch(state, app, &provider_id)?;

    Ok(ActiveBindingDto {
        app_type: bindable,
        provider_id,
        is_current: true,
    })
}

pub fn apply_bindings_for_service(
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
        .filter(|b| b.source_id == service.source_id)
        .collect();

    let mut active_bindings = Vec::new();
    let mut warnings = Vec::new();

    for bindable in deduped_apps {
        let bound = upsert_and_activate_app(state, bindable, service, effective_ctx)?;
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
            ProviderService::remove_from_live_config(state, app, &old.provider_id)?;
        } else if old.is_current {
            let providers = state.db.get_all_providers(old_bindable.as_str())?;
            if let Some((fallback_id, _)) = providers.iter().find(|(id, p)| {
                id.as_str() != old.provider_id
                    && p.meta
                        .as_ref()
                        .and_then(|m| m.local_source.as_ref())
                        .is_none()
            }) {
                ProviderService::switch(state, app, fallback_id)?;
            } else {
                warnings.push(format!(
                    "{} has no other provider to switch back to; kept active",
                    old_bindable.as_str()
                ));
                active_bindings.push(ActiveBindingDto {
                    app_type: old_bindable,
                    provider_id: old.provider_id,
                    is_current: true,
                });
            }
        }
    }

    Ok((active_bindings, warnings))
}

pub async fn ensure_local_proxy_takeover(
    state: &AppState,
    bound_tools: &[ActiveBindingDto],
    warnings: &mut Vec<String>,
) {
    for binding in bound_tools {
        if !matches!(
            binding.app_type,
            BindableAppId::Claude | BindableAppId::Codex
        ) {
            continue;
        }
        let app = binding.app_type.to_app_type();
        let mode = crate::mode::current::mode_state(&app);
        let res = if mode.is_proxy() {
            crate::mode::controller::set_route(state, &app, &binding.provider_id)
                .await
                .map(|_| ())
        } else {
            crate::mode::controller::enter_with_route(
                state,
                &app,
                false,
                Some(&binding.provider_id),
            )
            .await
        };
        if let Err(err) = res {
            warnings.push(format!(
                "{} connected, but enabling CC Switch proxy takeover failed: {err}",
                binding.app_type.as_str()
            ));
        }
    }
}
