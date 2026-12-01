use std::num::NonZeroU8;
use std::sync::Arc;

use axum::{
    body::Body,
    extract::State as AxumState,
    http::StatusCode,
    response::Response,
    routing::{get, post},
    Json, Router,
};
use serde_json::{json, Value};
use tokio::sync::{Mutex, Notify};

use crate::app_config::AppType;
use crate::database::Database;
use crate::error::AppError;
use crate::local_models::catalog::{discover_models_for_device, CATALOG};
use crate::local_models::discovery::{
    build_no_proxy_client, load_persisted_services, parse_ollama_num_ctx_from_show, probe_ollama,
    probe_openai_compat, upsert_persisted_service, PersistedServiceRecord,
};
use crate::local_models::domain::{
    compute_pareto_frontier_ids, compute_safe_auto_context, estimate_vram, ContextTokens,
    EngineRuntimeClass, KvArch, KvDtype, LoopbackUrl, M1ObservedContext, ServedName, SourceId,
    GIB_BYTES,
};
use crate::local_models::hardware::parse_nvidia_smi_csv;
use crate::local_models::provider_upsert::{
    apply_bindings_for_service, build_local_provider_payload, local_bind_capability,
    LocalBindCapability,
};
use crate::local_models::runtime::LocalRuntimeManager;
use crate::local_models::types::{
    BindableAppId, DeployRequest, DeviceKind, DeviceNodeDto, FitStatus, HardwareVendor,
    LocalEngine, LocalServiceDto, OsFamily, ServiceStatus,
};
use crate::provider::Provider;
use crate::store::AppState;
use crate::test_support::TempUserHome;

fn make_test_state() -> AppState {
    let db = Arc::new(Database::memory().expect("in-memory DB"));
    AppState::new(db)
}

fn sample_service(engine: LocalEngine, url: &str, served_name: &str, ctx: u32) -> LocalServiceDto {
    LocalServiceDto {
        source_id: SourceId::from_parts(engine, "local", served_name)
            .as_str()
            .to_string(),
        device_id: "local".to_string(),
        display_name: "Qwen3-Coder-30B-A3B".to_string(),
        served_name: served_name.to_string(),
        model_id: Some("qwen3-coder-30b-a3b".to_string()),
        engine,
        engine_version: Some("0.6.4".to_string()),
        status: ServiceStatus::Running,
        endpoint_url: url.to_string(),
        effective_context: ctx,
        needs_context_upgrade: ctx < 65_536,
        measured_tok_s: Some(94.0),
        weight_gb: 18.0,
        managed: true,
        keep_alive: true,
        removable: true,
        supports_anthropic: engine.supports_anthropic(),
        bound_tools: Vec::new(),
    }
}

async fn spawn_test_server(router: Router) -> (String, tokio::task::JoinHandle<()>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind ephemeral loopback port");
    let addr = listener.local_addr().expect("local addr");
    let handle = tokio::spawn(async move {
        let _ = axum::serve(listener, router).await;
    });
    (format!("http://{addr}"), handle)
}

#[test]
fn domain_rejects_below_64k_and_remote_urls() {
    assert!(LoopbackUrl::parse("http://127.0.0.1:11434").is_ok());
    assert!(LoopbackUrl::parse("http://[::1]:8000/v1").is_ok());
    assert!(LoopbackUrl::parse("http://localhost:11434").is_err());
    assert!(LoopbackUrl::parse("http://0.0.0.0:11434").is_err());
    assert!(LoopbackUrl::parse("https://127.0.0.1:11434").is_err());

    assert!(ContextTokens::new(4096).is_err());
    assert!(ContextTokens::new(65_536).is_ok());

    let obs_4k = M1ObservedContext::classify(4096).expect("4k classifies");
    assert!(obs_4k.needs_upgrade());
    let obs_64k = M1ObservedContext::classify(65_536).expect("64k classifies");
    assert!(!obs_64k.needs_upgrade());

    assert!(ServedName::parse("qwen2.5-coder:7b-64k").is_ok());
    assert!(ServedName::parse("${OPENAI_API_KEY}").is_err());
    assert!(ServedName::parse("!cmd").is_err());
}

#[test]
fn kv_math_covers_four_regimes_and_tp_replication() {
    let gqa = KvArch::Gqa {
        n_kv_heads: 2,
        global_bytes_per_tok_fp16: 131_072,
    };
    let tp4 = NonZeroU8::new(4).unwrap();
    assert_eq!(gqa.kv_replication_factor(tp4), 2);

    let mla = KvArch::Mla {
        global_bytes_per_tok_fp16: 70_272,
    };
    assert_eq!(mla.kv_replication_factor(tp4), 4);

    let sliding = KvArch::SlidingHybrid {
        n_kv_heads: 4,
        global_bytes_per_tok_fp16: 65_536,
        local_bytes_per_tok_fp16: 196_608,
        sliding_window_tokens: 1024,
    };
    let kv_64k = sliding.kv_bytes_for_cluster(65_536, KvDtype::Fp16, NonZeroU8::MIN, 1);
    let expected = 65_536_u64 * 65_536 + 1024 * 196_608;
    assert_eq!(kv_64k, expected);

    let linear = KvArch::LinearHybrid {
        n_kv_heads: 2,
        global_bytes_per_tok_fp16: 32_768,
        fixed_state_bytes: 512 * 1024 * 1024,
    };
    let est = estimate_vram(
        18 * GIB_BYTES,
        linear,
        ContextTokens::K64,
        KvDtype::Q8,
        NonZeroU8::MIN,
        EngineRuntimeClass::AppleMetalOrGguf,
        1,
        144 * GIB_BYTES,
    );
    assert!(est.fits_within_85pct_budget);

    let safe = compute_safe_auto_context(
        18 * GIB_BYTES,
        linear,
        KvDtype::Q8,
        NonZeroU8::MIN,
        EngineRuntimeClass::AppleMetalOrGguf,
        144 * GIB_BYTES,
        1_048_576,
        1_048_576,
    );
    assert!(safe.is_some_and(|c| c.get() >= 262_144));
}

#[test]
fn pareto_frontier_eliminates_dominated_points() {
    let pts = vec![
        ("fast-weak".to_string(), 100.0, 60.0, ()),
        ("balanced-pareto".to_string(), 75.0, 80.0, ()),
        ("slow-strong".to_string(), 30.0, 86.0, ()),
        ("dominated".to_string(), 70.0, 79.0, ()),
    ];
    let frontier = compute_pareto_frontier_ids(&pts);
    assert!(frontier.contains("fast-weak"));
    assert!(frontier.contains("balanced-pareto"));
    assert!(frontier.contains("slow-strong"));
    assert!(!frontier.contains("dominated"));
}

#[test]
fn embedded_catalog_loads_and_scores_device() {
    assert_eq!(CATALOG.stats.model_count, 15);
    assert!(CATALOG.stats.models_supporting_1m_context >= 4);

    let device = DeviceNodeDto {
        device_id: "local".to_string(),
        display_name: "Apple M3 Pro · 18 GB".to_string(),
        kind: DeviceKind::Local,
        vendor: HardwareVendor::Apple,
        os_family: OsFamily::Macos,
        matched_sku_id: Some("apple-m3-pro-18g".to_string()),
        ssh_target: None,
        reachable: true,
        error_message: None,
        memory_pool_gb: 14.3,
        total_memory_gb: 18.0,
        memory_bandwidth_gbps: 150.0,
        gpus: Vec::new(),
        engines: Vec::new(),
    };
    let models = discover_models_for_device(&device, &[]);
    assert_eq!(models.len(), 15);
    assert!(models.iter().any(|m| m.is_pareto));
    assert!(models.iter().any(|m| m.fit_status == FitStatus::Fit));
    assert!(models.iter().any(|m| m.fit_status == FitStatus::NoFit));

    let sweet_spots: Vec<_> = models.iter().filter(|m| m.is_sweet_spot).collect();
    assert_eq!(sweet_spots.len(), 1);
    assert_ne!(sweet_spots[0].fit_status, FitStatus::NoFit);
    assert!(sweet_spots[0].is_pareto);
}

#[test]
fn parsers_handle_ollama_show_and_nvidia_smi() {
    let show_default = json!({ "parameters": "temperature 0.7\n" });
    assert_eq!(parse_ollama_num_ctx_from_show(&show_default), 4096);

    let show_64k = json!({ "parameters": "num_ctx 65536\ntemperature 0.2" });
    assert_eq!(parse_ollama_num_ctx_from_show(&show_64k), 65_536);

    let gpus =
        parse_nvidia_smi_csv("0, NVIDIA RTX 4090, 24564, 23100\n1, NVIDIA RTX 4090, 24564, 24000\n");
    assert_eq!(gpus.len(), 2);
    assert_eq!(gpus[0].index, 0);
    assert!((gpus[0].total_vram_gb - 24.0).abs() < 0.2);
}

#[test]
fn capability_table_and_settings_builders_are_valid() {
    assert_eq!(
        local_bind_capability(&AppType::Claude),
        LocalBindCapability::Supported { is_additive: false }
    );
    assert_eq!(
        local_bind_capability(&AppType::OpenCode),
        LocalBindCapability::Supported { is_additive: true }
    );
    assert!(matches!(
        local_bind_capability(&AppType::OpenClaw),
        LocalBindCapability::Unsupported { .. }
    ));

    let svc = sample_service(
        LocalEngine::Ollama,
        "http://127.0.0.1:11434",
        "qwen3-coder:30b-64k",
        65_536,
    );
    let (codex_cfg, meta) =
        build_local_provider_payload(&AppType::Codex, &svc, ContextTokens::K64).expect("codex cfg");
    assert_eq!(
        meta.local_source.as_ref().map(|l| l.source_id.as_str()),
        Some(svc.source_id.as_str())
    );
    let toml_text = codex_cfg["config"].as_str().expect("toml config");
    crate::codex_config::validate_config_toml(toml_text).expect("valid codex toml");
}

#[test]
fn db_local_source_lookup_and_partial_unique_index() {
    let state = make_test_state();
    let svc = sample_service(
        LocalEngine::Ollama,
        "http://127.0.0.1:11434",
        "qwen2.5-coder:7b-64k",
        65_536,
    );

    let (cfg, meta) =
        build_local_provider_payload(&AppType::Claude, &svc, ContextTokens::K64).expect("claude cfg");
    let mut p = Provider::with_id("local-keep-me".to_string(), "Test Local".to_string(), cfg, None);
    p.sort_index = Some(42);
    p.created_at = Some(1_700_000_000_000);
    p.notes = Some("keep user note".to_string());
    p.in_failover_queue = true;
    p.meta = Some(meta);
    state.db.save_provider("claude", &p).expect("save seed");

    let mut dup = p.clone();
    dup.id = "local-duplicate-id".to_string();
    let err = state.db.save_provider("claude", &dup).unwrap_err();
    assert!(
        err.to_string().contains("UNIQUE constraint failed")
            || err.to_string().contains("idx_providers_app_local_source")
    );

    let found = state
        .db
        .find_provider_by_local_source_id("claude", &svc.source_id)
        .expect("lookup")
        .expect("found");
    assert_eq!(found.id, "local-keep-me");
    assert_eq!(found.sort_index, Some(42));
    assert_eq!(found.notes.as_deref(), Some("keep user note"));
    assert!(found.in_failover_queue);

    state
        .db
        .set_current_provider("claude", "local-keep-me")
        .expect("set current");
    let bindings = state
        .db
        .list_active_local_source_bindings()
        .expect("list bindings");
    assert_eq!(bindings.len(), 1);
    assert_eq!(bindings[0].provider_id, "local-keep-me");
    assert!(bindings[0].is_current);
}

#[tokio::test]
async fn loopback_probe_ollama_and_openai_compat() {
    let app = Router::new()
        .route("/api/version", get(|| async { Json(json!({ "version": "0.6.4" })) }))
        .route(
            "/api/tags",
            get(|| async {
                Json(json!({
                    "models": [
                        { "name": "qwen2.5-coder:7b", "size": 4_500_000_000_u64 },
                        { "name": "qwen2.5-coder:7b-64k", "size": 4_500_000_000_u64 }
                    ]
                }))
            }),
        )
        .route("/api/ps", get(|| async { Json(json!({ "models": [] })) }))
        .route(
            "/api/show",
            post(|Json(body): Json<Value>| async move {
                let model = body.get("model").and_then(|v| v.as_str()).unwrap_or("");
                if model == "qwen2.5-coder:7b-64k" {
                    Json(json!({ "parameters": "num_ctx 65536\ntemperature 0.2" }))
                } else {
                    Json(json!({ "parameters": "temperature 0.7" }))
                }
            }),
        )
        .route(
            "/v1/models",
            get(|| async {
                Json(json!({
                    "data": [
                        { "id": "Qwen3-Coder-30B-A3B", "max_model_len": 131072 }
                    ]
                }))
            }),
        );

    let (base_url, server) = spawn_test_server(app).await;
    let client = build_no_proxy_client(std::time::Duration::from_secs(5));

    let (ver, ollama_models) = probe_ollama(&client, &base_url).await;
    assert_eq!(ver.as_deref(), Some("0.6.4"));
    assert_eq!(ollama_models.len(), 2);

    let m_4k = ollama_models
        .iter()
        .find(|m| m.name == "qwen2.5-coder:7b")
        .expect("4k model");
    assert_eq!(m_4k.effective_context, 4096);
    assert!(m_4k.needs_context_upgrade);

    let m_64k = ollama_models
        .iter()
        .find(|m| m.name == "qwen2.5-coder:7b-64k")
        .expect("64k model");
    assert_eq!(m_64k.effective_context, 65_536);
    assert!(!m_64k.needs_context_upgrade);

    let openai_models = probe_openai_compat(&client, &base_url)
        .await
        .expect("openai models");
    assert_eq!(openai_models.len(), 1);
    assert_eq!(openai_models[0].id, "Qwen3-Coder-30B-A3B");
    assert_eq!(openai_models[0].max_model_len, Some(131_072));

    server.abort();
}

#[tokio::test]
async fn loopback_upgrade_ollama_context_primary_and_legacy_fallback() {
    #[derive(Clone)]
    struct CreateState {
        reject_primary: bool,
        calls: Arc<Mutex<Vec<Value>>>,
    }

    let handler = |AxumState(st): AxumState<CreateState>, Json(body): Json<Value>| async move {
        st.calls.lock().await.push(body.clone());
        if st.reject_primary && body.get("parameters").is_some() {
            (
                StatusCode::BAD_REQUEST,
                Json(json!({ "error": "legacy server rejects parameters object" })),
            )
        } else {
            (StatusCode::OK, Json(json!({ "status": "success" })))
        }
    };

    let primary_calls = Arc::new(Mutex::new(Vec::new()));
    let primary_app = Router::new()
        .route("/api/create", post(handler))
        .with_state(CreateState {
            reject_primary: false,
            calls: primary_calls.clone(),
        });
    let (primary_url, primary_srv) = spawn_test_server(primary_app).await;
    let mgr = LocalRuntimeManager::new();
    let res = mgr
        .upgrade_ollama_context(&primary_url, "qwen2.5-coder:7b", 65_536)
        .await
        .expect("primary upgrade");
    assert_eq!(res.new_served_name, "qwen2.5-coder:7b-64k");
    assert_eq!(res.effective_context, 65_536);
    {
        let recorded = primary_calls.lock().await;
        assert_eq!(recorded.len(), 1);
        assert_eq!(recorded[0]["parameters"]["num_ctx"], 65_536);
    }
    primary_srv.abort();

    let fallback_calls = Arc::new(Mutex::new(Vec::new()));
    let fallback_app = Router::new()
        .route("/api/create", post(handler))
        .with_state(CreateState {
            reject_primary: true,
            calls: fallback_calls.clone(),
        });
    let (fallback_url, fallback_srv) = spawn_test_server(fallback_app).await;
    let res2 = mgr
        .upgrade_ollama_context(&fallback_url, "qwen2.5-coder:7b", 65_536)
        .await
        .expect("fallback upgrade");
    assert_eq!(res2.new_served_name, "qwen2.5-coder:7b-64k");
    {
        let recorded = fallback_calls.lock().await;
        assert_eq!(recorded.len(), 2);
        assert!(recorded[0].get("parameters").is_some());
        let modelfile = recorded[1]["modelfile"].as_str().expect("modelfile payload");
        assert!(modelfile.contains("FROM qwen2.5-coder:7b"));
        assert!(modelfile.contains("PARAMETER num_ctx 65536"));
    }
    fallback_srv.abort();
}

#[tokio::test]
#[serial_test::serial]
async fn loopback_ollama_deploy_duplicate_guard_cancel_and_atomic_persist() {
    let _home = TempUserHome::new();
    let state = make_test_state();

    #[derive(Clone)]
    struct MockOllamaState {
        pull_gate: Arc<Mutex<Option<Arc<Notify>>>>,
        create_calls: Arc<Mutex<Vec<Value>>>,
    }

    let pull_handler = |AxumState(st): AxumState<MockOllamaState>| async move {
        let gate = st.pull_gate.lock().await.clone();
        let stream = async_stream::stream! {
            yield Ok::<_, std::io::Error>(bytes::Bytes::from("{\"status\":\"pulling manifest\"}\n"));
            if let Some(notify) = gate {
                notify.notified().await;
            } else {
                yield Ok(bytes::Bytes::from("{\"status\":\"downloading\",\"completed\":50,\"total\":100}\n"));
                yield Ok(bytes::Bytes::from("{\"status\":\"success\",\"completed\":100,\"total\":100}\n"));
            }
        };
        Response::builder()
            .status(StatusCode::OK)
            .body(Body::from_stream(stream))
            .unwrap()
    };

    let gate = Arc::new(Notify::new());
    let server_state = MockOllamaState {
        pull_gate: Arc::new(Mutex::new(Some(gate.clone()))),
        create_calls: Arc::new(Mutex::new(Vec::new())),
    };

    let app = Router::new()
        .route("/api/version", get(|| async { Json(json!({ "version": "0.6.4" })) }))
        .route("/api/pull", post(pull_handler))
        .route(
            "/api/create",
            post(|AxumState(st): AxumState<MockOllamaState>, Json(body): Json<Value>| async move {
                st.create_calls.lock().await.push(body);
                Json(json!({ "status": "success" }))
            }),
        )
        .with_state(server_state.clone());

    let (base_url, server) = spawn_test_server(app).await;
    let mgr = LocalRuntimeManager::with_ollama_base_url(&base_url);

    let req = DeployRequest {
        device_id: "local".to_string(),
        model_id: "qwen25-coder-7b".to_string(),
        recipe_id: "ollama-q4".to_string(),
        bind_tools: Vec::new(),
        keep_alive: true,
    };

    let first = mgr
        .start_deploy(state.clone(), None, req.clone())
        .await
        .expect("first deploy starts");

    let dup_err = mgr
        .start_deploy(state.clone(), None, req.clone())
        .await
        .unwrap_err();
    assert!(
        matches!(dup_err, AppError::InvalidInput(_)),
        "expected InvalidInput, got: {dup_err}"
    );

    assert!(mgr.cancel_deploy(&first.job_id).await.expect("cancel"));
    gate.notify_waiters();

    *server_state.pull_gate.lock().await = None;

    let mut second = None;
    for _ in 0..40 {
        match mgr.start_deploy(state.clone(), None, req.clone()).await {
            Ok(resp) => {
                second = Some(resp);
                break;
            }
            Err(AppError::InvalidInput(_)) => {
                tokio::time::sleep(std::time::Duration::from_millis(25)).await;
            }
            Err(other) => panic!("unexpected deploy retry error: {other}"),
        }
    }
    let second = second.expect("second deploy should start after cancellation cleanup");
    assert_eq!(second.source_id, first.source_id);

    let mut persisted = Vec::new();
    for _ in 0..80 {
        persisted = load_persisted_services();
        if !persisted.is_empty() {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(25)).await;
    }
    assert_eq!(persisted.len(), 1);
    assert_eq!(persisted[0].source_id, first.source_id);
    assert_eq!(persisted[0].served_name, "qwen2.5-coder:7b-64k");
    assert_eq!(persisted[0].engine, LocalEngine::Ollama);
    assert_eq!(persisted[0].effective_context, 65_536);

    let creates = server_state.create_calls.lock().await;
    assert_eq!(creates.len(), 1);
    assert_eq!(creates[0]["model"], "qwen2.5-coder:7b-64k");

    server.abort();
}

#[tokio::test]
#[serial_test::serial]
async fn loopback_stop_service_unloads_ollama_with_keep_alive_zero() {
    let _home = TempUserHome::new();
    let generate_calls: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
    let calls_ref = generate_calls.clone();

    let app = Router::new().route(
        "/api/generate",
        post(move |Json(body): Json<Value>| {
            let calls = calls_ref.clone();
            async move {
                calls.lock().await.push(body);
                Json(json!({ "done": true }))
            }
        }),
    );

    let (base_url, server) = spawn_test_server(app).await;
    let source_id = SourceId::from_parts(LocalEngine::Ollama, "local", "qwen2.5-coder:7b-64k")
        .as_str()
        .to_string();
    upsert_persisted_service(PersistedServiceRecord {
        source_id: source_id.clone(),
        device_id: "local".to_string(),
        display_name: "Qwen2.5-Coder-7B".to_string(),
        served_name: "qwen2.5-coder:7b-64k".to_string(),
        model_id: Some("qwen25-coder-7b".to_string()),
        engine: LocalEngine::Ollama,
        endpoint_url: base_url.clone(),
        effective_context: 65_536,
        weight_gb: 4.7,
        managed: true,
        keep_alive: true,
        recipe_id: Some("ollama-q4".to_string()),
    })
    .expect("persist service");

    let mgr = LocalRuntimeManager::with_ollama_base_url(&base_url);
    mgr.stop_service(&source_id)
        .await
        .expect("stop_service should unload ollama");

    let recorded = generate_calls.lock().await;
    assert_eq!(recorded.len(), 1);
    assert_eq!(recorded[0]["model"], "qwen2.5-coder:7b-64k");
    assert_eq!(recorded[0]["keep_alive"], 0);

    server.abort();
}

#[test]
#[serial_test::serial]
fn apply_bindings_e2e_writes_live_configs_is_idempotent_and_unbinds_cleanly() {
    let _home = TempUserHome::new();
    let state = make_test_state();
    let svc = sample_service(
        LocalEngine::Ollama,
        "http://127.0.0.1:11434",
        "qwen3-coder:30b-64k",
        65_536,
    );

    let all_apps = [
        BindableAppId::Claude,
        BindableAppId::Codex,
        BindableAppId::Opencode,
        BindableAppId::Gemini,
    ];
    let (bindings, warnings) =
        apply_bindings_for_service(&state, &svc, &all_apps).expect("initial bind");
    assert!(warnings.is_empty());
    assert_eq!(bindings.len(), 4);

    let claude_json: Value = serde_json::from_str(
        &std::fs::read_to_string(crate::config::get_claude_settings_path())
            .expect("claude live settings"),
    )
    .expect("parse claude settings");
    assert_eq!(
        claude_json["env"]["ANTHROPIC_BASE_URL"],
        "http://127.0.0.1:11434"
    );
    assert_eq!(claude_json["env"]["ANTHROPIC_MODEL"], "qwen3-coder:30b-64k");

    let codex_toml =
        std::fs::read_to_string(crate::codex_config::get_codex_config_path()).expect("codex toml");
    assert!(codex_toml.contains("qwen3-coder:30b-64k"));
    assert!(codex_toml.contains("http://127.0.0.1:11434/v1"));
    assert!(codex_toml.contains("ccs-local"));

    let opencode_json: Value = serde_json::from_str(
        &std::fs::read_to_string(
            crate::opencode_config::get_opencode_config_path().expect("opencode path"),
        )
        .expect("opencode live config"),
    )
    .expect("parse opencode config");
    let oc_binding = bindings
        .iter()
        .find(|b| b.app_type == BindableAppId::Opencode)
        .expect("opencode binding");
    assert_eq!(
        opencode_json["provider"][&oc_binding.provider_id]["options"]["baseURL"],
        "http://127.0.0.1:11434/v1"
    );

    let gemini_env =
        std::fs::read_to_string(crate::gemini_config::get_gemini_env_path()).expect("gemini env");
    assert!(gemini_env.contains("GEMINI_MODEL=qwen3-coder:30b-64k"));

    for app in ["claude", "codex", "opencode", "gemini"] {
        let p = state
            .db
            .find_provider_by_local_source_id(app, &svc.source_id)
            .expect("db lookup")
            .expect("provider row");
        assert_eq!(
            p.meta
                .as_ref()
                .and_then(|m| m.local_source.as_ref())
                .map(|l| l.source_id.as_str()),
            Some(svc.source_id.as_str())
        );
    }

    let mut claude_row = state
        .db
        .find_provider_by_local_source_id("claude", &svc.source_id)
        .expect("lookup claude")
        .expect("claude row");
    let orig_id = claude_row.id.clone();
    let orig_created_at = claude_row.created_at;
    claude_row.sort_index = Some(77);
    claude_row.notes = Some("pinned local note".to_string());
    state
        .db
        .save_provider("claude", &claude_row)
        .expect("update user metadata");
    state
        .db
        .add_to_failover_queue("claude", &orig_id)
        .expect("add to failover queue");

    apply_bindings_for_service(&state, &svc, &all_apps).expect("idempotent re-bind");

    let all_claude = state.db.get_all_providers("claude").expect("all claude");
    assert_eq!(all_claude.len(), 1);
    let after = all_claude.get(&orig_id).expect("same provider id");
    assert_eq!(after.sort_index, Some(77));
    assert_eq!(after.created_at, orig_created_at);
    assert_eq!(after.notes.as_deref(), Some("pinned local note"));
    assert!(after.in_failover_queue);

    let fallback = Provider::with_id(
        "claude-cloud-fallback".to_string(),
        "Cloud Fallback".to_string(),
        json!({
            "env": {
                "ANTHROPIC_AUTH_TOKEN": "sk-ant-fallback",
                "ANTHROPIC_BASE_URL": "https://api.anthropic.com"
            }
        }),
        None,
    );
    state
        .db
        .save_provider("claude", &fallback)
        .expect("save fallback");

    let (remaining, unbind_warnings) = apply_bindings_for_service(
        &state,
        &svc,
        &[BindableAppId::Codex, BindableAppId::Gemini],
    )
    .expect("unbind claude and opencode");
    assert!(unbind_warnings.is_empty());
    assert_eq!(remaining.len(), 2);

    assert_eq!(
        state
            .db
            .get_current_provider("claude")
            .expect("current claude")
            .as_deref(),
        Some("claude-cloud-fallback")
    );
    let claude_after: Value = serde_json::from_str(
        &std::fs::read_to_string(crate::config::get_claude_settings_path())
            .expect("claude live after unbind"),
    )
    .expect("parse claude live after unbind");
    assert_eq!(
        claude_after["env"]["ANTHROPIC_BASE_URL"],
        "https://api.anthropic.com"
    );

    let opencode_after: Value = serde_json::from_str(
        &std::fs::read_to_string(
            crate::opencode_config::get_opencode_config_path().expect("opencode path"),
        )
        .expect("opencode live after unbind"),
    )
    .expect("parse opencode live after unbind");
    assert!(
        opencode_after
            .get("provider")
            .and_then(|p| p.get(&oc_binding.provider_id))
            .is_none(),
        "OpenCode local provider should be removed from live config on unbind"
    );
}
