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
use crate::local_models::catalog::{
    discover_models_for_device, find_recipe, CatalogLaunchTemplate, CATALOG,
};
use crate::local_models::discovery::{
    build_no_proxy_client, load_persisted_services, ollama_tag_matches,
    parse_ollama_num_ctx_from_show, probe_ollama, probe_openai_compat, update_persisted_services,
    upsert_persisted_service, PersistedServiceRecord,
};
use crate::local_models::domain::{
    calc_vram_budget_from_gpus, compute_pareto_frontier_ids, compute_safe_auto_context,
    estimate_vram, select_free_gpus, select_free_gpus_for_tp_budget, ContextTokens,
    EngineRuntimeClass, GpuSlot, KvArch, KvDtype, LoopbackUrl, M1ObservedContext, ServedName,
    SourceId, VramBudgetParams, GIB_BYTES,
};
use crate::local_models::engine_installer::{
    ensure_local_engine_ready, ensure_portable_llama_server, extract_tar_gz_archive_blocking,
    extract_zip_archive, managed_llama_cpp_dir, managed_llama_server_path, managed_mlx_python_path,
    managed_venv_dir, parse_macos_scutil_proxy, parse_windows_proxy_server, select_llama_cpp_asset,
    truncate_tail_utf8, ArchiveKind, SystemProxyEnv, LLAMA_CPP_RELEASE_TAG,
};
use crate::local_models::gguf_downloader::{
    download_gguf_recipe, glob_match_ci, validate_safe_rel_path,
};
use crate::local_models::hardware::{
    classify_ssh_error, load_nodes_state, parse_nvidia_smi_csv, parse_nvidia_smi_probe,
    parse_nvidia_smi_probe_excluding_pids, parse_ssh_docker_info, parse_ssh_target,
    probe_ssh_device_snapshot_async, update_nodes_state,
};
use crate::local_models::provider_upsert::{
    apply_bindings_for_service, build_local_provider_payload, local_bind_capability,
    unbind_and_cleanup_source, LocalBindCapability,
};
use crate::local_models::runtime::LocalRuntimeManager;
use crate::local_models::ssh_deploy::{
    build_docker_run_args, build_ssh_remote_command, build_ssh_tunnel_args,
    container_name_for_source, inspect_remote_managed_containers, open_ssh_tunnel,
    parse_docker_port_output, parse_remote_containers_output, query_remote_container_port,
    redact_sensitive_text, remove_remote_managed_container, resolve_docker_image, shell_quote,
    stop_remote_managed_container, RemoteDockerLaunchSpec, DEFAULT_VLLM_IMAGE,
};
use crate::local_models::types::{
    BindableAppId, DeployRequest, DeviceKind, DeviceNodeDto, FitStatus, GpuDescriptorDto,
    HardwareVendor, LocalEngine, LocalServiceDto, OsFamily, ServiceStatus,
};
use crate::local_models::CancellationToken;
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
        is_remote: false,
        ssh_target: None,
        gpu_indices: Vec::new(),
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
    let linear_params = VramBudgetParams {
        weight_bytes: 18 * GIB_BYTES,
        kv_arch: linear,
        kv: KvDtype::Q8,
        tp: NonZeroU8::MIN,
        runtime_class: EngineRuntimeClass::AppleMetalOrGguf,
        budget_bytes: 144 * GIB_BYTES,
    };
    let est = estimate_vram(&linear_params, ContextTokens::K64, 1);
    assert!(est.fits_within_85pct_budget);

    let safe = compute_safe_auto_context(&linear_params, 1_048_576, 1_048_576);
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
    assert_eq!(CATALOG.stats.model_count, 16);
    assert!(CATALOG.stats.models_supporting_1m_context >= 3);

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
        runtime_warning: None,
        memory_pool_gb: 14.3,
        total_memory_gb: 18.0,
        memory_bandwidth_gbps: 150.0,
        gpus: Vec::new(),
        engines: Vec::new(),
    };
    let models = discover_models_for_device(&device, &[]);
    assert_eq!(models.len(), 15);
    assert!(!models.iter().any(|m| m.model_id == "deepseek-r1-0528"));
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

    let gpus = parse_nvidia_smi_csv(
        "0, NVIDIA RTX 4090, 24564, 23100\n1, NVIDIA RTX 4090, 24564, 24000\n",
    );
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
        local_bind_capability(&AppType::Codex),
        LocalBindCapability::Supported { is_additive: false }
    );
    assert_eq!(
        local_bind_capability(&AppType::OpenCode),
        LocalBindCapability::Supported { is_additive: true }
    );
    assert!(matches!(
        local_bind_capability(&AppType::Gemini),
        LocalBindCapability::Unsupported { .. }
    ));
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
    let (claude_cfg, claude_meta) =
        build_local_provider_payload(&AppType::Claude, &svc, ContextTokens::K64)
            .expect("claude cfg");
    assert_eq!(claude_meta.api_format.as_deref(), Some("openai_chat"));
    assert_eq!(
        claude_cfg["env"]["ANTHROPIC_BASE_URL"],
        "http://127.0.0.1:11434"
    );

    let (codex_cfg, meta) =
        build_local_provider_payload(&AppType::Codex, &svc, ContextTokens::K64).expect("codex cfg");
    assert_eq!(meta.api_format.as_deref(), Some("openai_chat"));
    assert_eq!(
        meta.local_source.as_ref().map(|l| l.source_id.as_str()),
        Some(svc.source_id.as_str())
    );
    let toml_text = codex_cfg["config"].as_str().expect("toml config");
    crate::codex_config::validate_config_toml(toml_text).expect("valid codex toml");
    assert!(toml_text.contains("model_context_window = 65536"));
    assert!(toml_text.contains("model_auto_compact_token_limit = 55706"));

    let (opencode_cfg, _) =
        build_local_provider_payload(&AppType::OpenCode, &svc, ContextTokens::K64)
            .expect("opencode cfg");
    assert_eq!(
        opencode_cfg["models"]["qwen3-coder:30b-64k"]["limit"]["context"],
        65_536
    );
    assert_eq!(
        opencode_cfg["models"]["qwen3-coder:30b-64k"]["limit"]["output"],
        8_192
    );

    assert!(build_local_provider_payload(&AppType::Gemini, &svc, ContextTokens::K64).is_err());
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

    let (cfg, meta) = build_local_provider_payload(&AppType::Claude, &svc, ContextTokens::K64)
        .expect("claude cfg");
    let mut p = Provider::with_id(
        "local-keep-me".to_string(),
        "Test Local".to_string(),
        cfg,
        None,
    );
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
        .route(
            "/api/version",
            get(|| async { Json(json!({ "version": "0.6.4" })) }),
        )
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
        let modelfile = recorded[1]["modelfile"]
            .as_str()
            .expect("modelfile payload");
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
        .route(
            "/api/version",
            get(|| async { Json(json!({ "version": "0.6.4" })) }),
        )
        .route("/api/pull", post(pull_handler))
        .route(
            "/api/create",
            post(
                |AxumState(st): AxumState<MockOllamaState>, Json(body): Json<Value>| async move {
                    st.create_calls.lock().await.push(body);
                    Json(json!({ "status": "success" }))
                },
            ),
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
        is_remote: false,
        ssh_target: None,
        remote_container_name: None,
        remote_port: None,
        gpu_indices: Vec::new(),
        local_model_path: None,
        pid: None,
    })
    .expect("persist service");

    let state = make_test_state();
    let mgr = LocalRuntimeManager::with_ollama_base_url(&base_url);
    mgr.stop_service(&state, &source_id)
        .await
        .expect("stop_service should unload ollama");

    let recorded = generate_calls.lock().await;
    assert_eq!(recorded.len(), 1);
    assert_eq!(recorded[0]["model"], "qwen2.5-coder:7b-64k");
    assert_eq!(recorded[0]["keep_alive"], 0);

    server.abort();
}

#[tokio::test]
#[serial_test::serial]
async fn apply_bindings_e2e_writes_live_configs_is_idempotent_and_unbinds_cleanly() {
    let _home = TempUserHome::new();
    let state = make_test_state();
    let mut cfg = state
        .db
        .get_global_proxy_config()
        .await
        .expect("read proxy cfg");
    cfg.listen_port = 0;
    state
        .db
        .update_global_proxy_config(cfg)
        .await
        .expect("set ephemeral proxy port");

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
        .expect("save initial claude direct fallback");
    crate::services::ProviderService::switch(&state, AppType::Claude, "claude-cloud-fallback")
        .expect("activate claude direct fallback");

    let svc = sample_service(
        LocalEngine::Ollama,
        "http://127.0.0.1:11434",
        "qwen3-coder:30b-64k",
        65_536,
    );

    let supported_apps = [
        BindableAppId::Claude,
        BindableAppId::Codex,
        BindableAppId::Opencode,
    ];
    let (bindings, warnings) = apply_bindings_for_service(&state, &svc, &supported_apps)
        .await
        .expect("initial bind");
    assert!(warnings.is_empty(), "unexpected warnings: {warnings:?}");
    assert_eq!(bindings.len(), 3);

    let gemini_err = apply_bindings_for_service(&state, &svc, &[BindableAppId::Gemini])
        .await
        .expect_err("gemini should reject unsupported local bind");
    assert!(matches!(gemini_err, AppError::InvalidInput(_)));

    assert!(crate::mode::current::is_proxy(&AppType::Claude));
    assert!(crate::mode::current::is_proxy(&AppType::Codex));
    let claude_in_use = crate::mode::current::provider_for(
        &state.db,
        &AppType::Claude,
        crate::mode::current::Purpose::InUse,
    )
    .expect("in_use claude")
    .expect("claude in_use present");
    assert_ne!(claude_in_use, "claude-cloud-fallback");
    assert_eq!(
        crate::mode::current::provider_for(
            &state.db,
            &AppType::Claude,
            crate::mode::current::Purpose::Direct,
        )
        .expect("direct claude")
        .as_deref(),
        Some("claude-cloud-fallback"),
        "binding local model must preserve Direct pointer without overwriting it"
    );

    let claude_json: Value = serde_json::from_str(
        &std::fs::read_to_string(crate::config::get_claude_settings_path())
            .expect("claude live settings"),
    )
    .expect("parse claude settings");
    let claude_base_url = claude_json["env"]["ANTHROPIC_BASE_URL"]
        .as_str()
        .expect("claude proxy base url");
    assert!(
        claude_base_url.starts_with("http://127.0.0.1:"),
        "expected claude live URL via local proxy, got {claude_base_url}"
    );
    assert!(claude_json["env"]["ANTHROPIC_DEFAULT_SONNET_MODEL"].is_string());
    assert_eq!(
        claude_json["env"]["ANTHROPIC_DEFAULT_SONNET_MODEL_NAME"],
        "qwen3-coder:30b-64k"
    );
    assert_eq!(
        claude_json["env"]["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"],
        "1"
    );

    let codex_toml =
        std::fs::read_to_string(crate::codex_config::get_codex_config_path()).expect("codex toml");
    assert!(codex_toml.contains("http://127.0.0.1:"));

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
    assert_eq!(
        opencode_json["provider"][&oc_binding.provider_id]["models"]["qwen3-coder:30b-64k"]
            ["limit"]["context"],
        65_536
    );

    for app in ["claude", "codex", "opencode"] {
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
        assert!(
            !crate::proxy::provider_router::provider_supports_failover(app, &p),
            "local providers must be exempt from cloud failover queue"
        );
        if matches!(app, "claude" | "codex") {
            assert_eq!(
                p.meta.as_ref().and_then(|m| m.api_format.as_deref()),
                Some("openai_chat")
            );
        }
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

    apply_bindings_for_service(&state, &svc, &supported_apps)
        .await
        .expect("idempotent re-bind");

    let all_claude = state.db.get_all_providers("claude").expect("all claude");
    assert_eq!(all_claude.len(), 2);
    let after = all_claude.get(&orig_id).expect("same provider id");
    assert_eq!(after.sort_index, Some(77));
    assert_eq!(after.created_at, orig_created_at);
    assert_eq!(after.notes.as_deref(), Some("pinned local note"));

    let (remaining, unbind_warnings) =
        apply_bindings_for_service(&state, &svc, &[BindableAppId::Codex])
            .await
            .expect("unbind claude and opencode");
    assert!(unbind_warnings.is_empty());
    assert_eq!(remaining.len(), 1);
    assert!(!crate::mode::current::is_proxy(&AppType::Claude));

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

    unbind_and_cleanup_source(&state, &svc.source_id, true)
        .await
        .expect("cleanup local source rows on remove");
    assert!(!crate::mode::current::is_proxy(&AppType::Codex));
    for app in ["claude", "codex", "opencode"] {
        assert!(
            state
                .db
                .find_provider_by_local_source_id(app, &svc.source_id)
                .expect("db lookup after remove")
                .is_none(),
            "local provider row should be deleted from {app} on remove"
        );
    }

    let _ = state.proxy_service.stop().await;
}

#[test]
fn gpu_scheduler_excludes_external_and_packs_smallest_tp_group() {
    let gpus = vec![
        GpuSlot {
            index: 0,
            total_vram_gb: 24.0,
            free_vram_gb: 23.0,
            in_use_by_external: true,
        },
        GpuSlot {
            index: 1,
            total_vram_gb: 24.0,
            free_vram_gb: 22.0,
            in_use_by_external: false,
        },
        GpuSlot {
            index: 2,
            total_vram_gb: 24.0,
            free_vram_gb: 22.0,
            in_use_by_external: false,
        },
        GpuSlot {
            index: 3,
            total_vram_gb: 24.0,
            free_vram_gb: 0.5,
            in_use_by_external: false,
        },
    ];

    assert_eq!(calc_vram_budget_from_gpus(&gpus), 44.0);
    assert_eq!(
        select_free_gpus(&gpus, 18.0).expect("single idle gpu"),
        vec![1]
    );
    assert_eq!(
        select_free_gpus(&gpus, 40.0).expect("tp2 idle gpus"),
        vec![1, 2]
    );
    assert!(matches!(
        select_free_gpus(&gpus, 50.0),
        Err(AppError::Message(msg)) if msg.contains("No free GPUs available")
    ));

    let uneven = vec![
        GpuSlot {
            index: 0,
            total_vram_gb: 24.0,
            free_vram_gb: 10.0,
            in_use_by_external: false,
        },
        GpuSlot {
            index: 1,
            total_vram_gb: 24.0,
            free_vram_gb: 22.0,
            in_use_by_external: false,
        },
        GpuSlot {
            index: 2,
            total_vram_gb: 24.0,
            free_vram_gb: 22.0,
            in_use_by_external: false,
        },
    ];
    assert_eq!(
        select_free_gpus(&uneven, 40.0).expect("skips gpu 0 below 20GB shard"),
        vec![1, 2]
    );
}

#[test]
fn nvidia_probe_maps_compute_apps_uuids_and_excludes_managed_pids() {
    let gpu_csv = "\
0, NVIDIA RTX 4090, 24564, 23000, GPU-aaaa-0000
1, NVIDIA RTX 4090, 24564, 23500, GPU-bbbb-1111
2, NVIDIA RTX 4090, 24564, 12000, GPU-cccc-2222
";
    let apps_csv = "\
GPU-aaaa-0000, 4123
GPU-cccc-2222, 9876
";

    let probed = parse_nvidia_smi_probe(gpu_csv, apps_csv);
    assert_eq!(probed.len(), 3);
    assert!(probed[0].in_use_by_external);
    assert!(!probed[1].in_use_by_external);
    assert!(probed[2].in_use_by_external);

    let mut managed = std::collections::HashSet::new();
    managed.insert(9876);
    let filtered = parse_nvidia_smi_probe_excluding_pids(gpu_csv, apps_csv, &managed);
    assert!(filtered[0].in_use_by_external);
    assert!(!filtered[1].in_use_by_external);
    assert!(!filtered[2].in_use_by_external);
}

#[test]
fn discover_models_respects_nvidia_free_vram_excluding_external_gpus() {
    let busy_host = DeviceNodeDto {
        device_id: "ssh-1".to_string(),
        display_name: "2x RTX 4090".to_string(),
        kind: DeviceKind::Ssh,
        vendor: HardwareVendor::Nvidia,
        os_family: OsFamily::Linux,
        matched_sku_id: None,
        ssh_target: Some("gpu@host".to_string()),
        reachable: true,
        error_message: None,
        runtime_warning: None,
        memory_pool_gb: 48.0,
        total_memory_gb: 48.0,
        memory_bandwidth_gbps: 2016.0,
        gpus: vec![
            GpuDescriptorDto {
                index: 0,
                name: "NVIDIA RTX 4090".to_string(),
                total_vram_gb: 24.0,
                free_vram_gb: 2.0,
                in_use_by_external: true,
                gpu_uuid: None,
                driver_version: None,
            },
            GpuDescriptorDto {
                index: 1,
                name: "NVIDIA RTX 4090".to_string(),
                total_vram_gb: 24.0,
                free_vram_gb: 2.0,
                in_use_by_external: true,
                gpu_uuid: None,
                driver_version: None,
            },
        ],
        engines: Vec::new(),
    };

    let models = discover_models_for_device(&busy_host, &[]);
    assert!(models.iter().all(|m| m.fit_status == FitStatus::NoFit));
}

#[test]
#[serial_test::serial]
fn engine_installer_paths_assets_proxies_and_utf8_tail_are_safe() {
    let home = TempUserHome::new();
    let venv = managed_venv_dir().expect("venv dir");
    let py = managed_mlx_python_path().expect("mlx py");
    assert!(venv.starts_with(home.path()));
    assert!(venv.ends_with("local-models/venvs/mlx"));
    assert!(py.starts_with(&venv));

    let llama_dir = managed_llama_cpp_dir();
    assert!(llama_dir.starts_with(home.path()));
    assert!(llama_dir.ends_with(format!(
        "local-models/runtimes/llama-cpp/{LLAMA_CPP_RELEASE_TAG}"
    )));
    assert!(managed_llama_server_path().is_none());

    let mac_arm = select_llama_cpp_asset(OsFamily::Macos, "aarch64", true).expect("mac arm asset");
    assert_eq!(mac_arm.archive_kind, ArchiveKind::TarGz);
    assert!(mac_arm.asset_name.contains("macos-arm64"));

    let win_vk = select_llama_cpp_asset(OsFamily::Windows, "x86_64", true).expect("win vulkan");
    assert_eq!(win_vk.archive_kind, ArchiveKind::Zip);
    assert!(win_vk.asset_name.contains("win-vulkan-x64"));

    let win_cpu = select_llama_cpp_asset(OsFamily::Windows, "x86_64", false).expect("win cpu");
    assert!(win_cpu.asset_name.contains("win-cpu-x64"));

    let linux_vk = select_llama_cpp_asset(OsFamily::Linux, "x86_64", true).expect("linux vulkan");
    assert!(linux_vk.asset_name.contains("ubuntu-vulkan-x64"));

    assert_eq!(
        parse_windows_proxy_server("127.0.0.1:7890"),
        SystemProxyEnv {
            http_proxy: Some("http://127.0.0.1:7890".to_string()),
            https_proxy: Some("http://127.0.0.1:7890".to_string()),
            all_proxy: None,
        }
    );
    assert_eq!(
        parse_windows_proxy_server("http=127.0.0.1:8080;https=127.0.0.1:8443;socks=127.0.0.1:1080"),
        SystemProxyEnv {
            http_proxy: Some("http://127.0.0.1:8080".to_string()),
            https_proxy: Some("http://127.0.0.1:8443".to_string()),
            all_proxy: None,
        }
    );

    let bar = "tqdm: ███████━━━ done";
    let tail = truncate_tail_utf8(bar, 10);
    assert!(tail.ends_with("done"));
    assert!(bar.ends_with(&tail));
}

#[test]
fn desktop_catalog_offers_gguf_for_all_14_models_and_excludes_vllm_on_local() {
    let win_desktop = DeviceNodeDto {
        device_id: "local".to_string(),
        display_name: "NVIDIA RTX 4090 · 24 GB".to_string(),
        kind: DeviceKind::Local,
        vendor: HardwareVendor::Nvidia,
        os_family: OsFamily::Windows,
        matched_sku_id: None,
        ssh_target: None,
        reachable: true,
        error_message: None,
        runtime_warning: None,
        memory_pool_gb: 24.0,
        total_memory_gb: 24.0,
        memory_bandwidth_gbps: 1008.0,
        gpus: vec![GpuDescriptorDto {
            index: 0,
            name: "NVIDIA RTX 4090".to_string(),
            total_vram_gb: 24.0,
            free_vram_gb: 23.5,
            in_use_by_external: false,
            gpu_uuid: None,
            driver_version: Some("566.36".to_string()),
        }],
        engines: Vec::new(),
    };
    let models = discover_models_for_device(&win_desktop, &[]);
    assert_eq!(models.len(), 15);
    let gguf_models = models
        .iter()
        .filter(|m| {
            m.install_options
                .iter()
                .any(|o| o.engine == LocalEngine::LlamaCpp)
        })
        .count();
    assert_eq!(gguf_models, 15);
    for m in &models {
        assert_ne!(m.recommended_engine, LocalEngine::Vllm);
        assert_ne!(m.recommended_engine, LocalEngine::Sglang);
        assert_eq!(m.recommended_engine, LocalEngine::LlamaCpp);
    }
}

#[tokio::test]
#[serial_test::serial]
async fn gguf_downloader_resolves_resumes_verifies_sha256_and_falls_back_to_mirror() {
    use axum::extract::Path as AxumPath;
    use axum::http::HeaderMap;
    use sha2::{Digest, Sha256};

    let _home = TempUserHome::new();
    assert!(glob_match_ci("*Q4_K_M.gguf", "qwen-Test-q4_k_m.gguf"));
    assert!(validate_safe_rel_path("../secret.gguf").is_err());

    let shard1 = b"SHARD_ONE_GGUF_HEADER_AND_PAYLOAD_BYTES".to_vec();
    let shard2 = b"SHARD_TWO_GGUF_CONTINUATION_BYTES".to_vec();
    let hex_of = |data: &[u8]| -> String {
        Sha256::digest(data)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect()
    };
    let h1 = hex_of(&shard1);
    let h2 = hex_of(&shard2);

    #[derive(Clone)]
    struct MirrorState {
        shard1: Vec<u8>,
        shard2: Vec<u8>,
        h1: String,
        h2: String,
        range_seen: Arc<Mutex<bool>>,
    }

    let st = MirrorState {
        shard1: shard1.clone(),
        shard2: shard2.clone(),
        h1: h1.clone(),
        h2: h2.clone(),
        range_seen: Arc::new(Mutex::new(false)),
    };

    let primary_fail_app = Router::new().route(
        "/api/models/org/repo/tree/main",
        get(|| async { StatusCode::SERVICE_UNAVAILABLE }),
    );
    let (bad_base, bad_srv) = spawn_test_server(primary_fail_app).await;

    let mirror_app = Router::new()
        .route(
            "/api/models/:org/:repo/tree/main",
            get(|| async move {
                Json(json!([
                    { "type": "directory", "path": "Q4_K_M" }
                ]))
            }),
        )
        .route(
            "/api/models/:org/:repo/tree/main/Q4_K_M",
            get(|AxumState(st): AxumState<MirrorState>| async move {
                Json(json!([
                    {
                        "type": "file",
                        "path": "Q4_K_M/model-Q4_K_M-00001-of-00002.gguf",
                        "size": st.shard1.len(),
                        "lfs": { "oid": st.h1, "size": st.shard1.len() }
                    },
                    {
                        "type": "file",
                        "path": "Q4_K_M/model-Q4_K_M-00002-of-00002.gguf",
                        "size": st.shard2.len(),
                        "lfs": { "oid": st.h2, "size": st.shard2.len() }
                    }
                ]))
            }),
        )
        .route(
            "/:org/:repo/resolve/main/Q4_K_M/:file",
            get(
                |AxumState(st): AxumState<MirrorState>,
                 AxumPath((_org, _repo, file)): AxumPath<(String, String, String)>,
                 headers: HeaderMap| async move {
                    let data = if file.contains("00001") {
                        &st.shard1
                    } else {
                        &st.shard2
                    };
                    if let Some(range) = headers
                        .get(axum::http::header::RANGE)
                        .and_then(|v| v.to_str().ok())
                    {
                        if let Some(start_str) = range
                            .strip_prefix("bytes=")
                            .and_then(|r| r.strip_suffix('-'))
                        {
                            if let Ok(start) = start_str.parse::<usize>() {
                                if start < data.len() {
                                    *st.range_seen.lock().await = true;
                                    return Response::builder()
                                        .status(StatusCode::PARTIAL_CONTENT)
                                        .body(Body::from(data[start..].to_vec()))
                                        .unwrap();
                                }
                            }
                        }
                    }
                    Response::builder()
                        .status(StatusCode::OK)
                        .body(Body::from(data.clone()))
                        .unwrap()
                },
            ),
        )
        .with_state(st.clone());
    let (mirror_base, mirror_srv) = spawn_test_server(mirror_app).await;

    let part_dir = crate::local_models::gguf_downloader::managed_model_dir("test-gguf", "q4");
    std::fs::create_dir_all(&part_dir).expect("mkdir");
    std::fs::write(
        part_dir.join("model-Q4_K_M-00001-of-00002.gguf.part"),
        &shard1[..8],
    )
    .expect("seed partial shard1");

    let bases = vec![bad_base, mirror_base.clone()];
    let out_path = download_gguf_recipe(
        "test-gguf",
        "q4",
        "org/repo",
        Some("*Q4_K_M.gguf"),
        Some(&bases),
        &CancellationToken::never(),
        |_, _| {},
    )
    .await
    .expect("gguf download with mirror fallback & 206 resume");

    assert!(*st.range_seen.lock().await);
    assert!(out_path.ends_with("model-Q4_K_M-00001-of-00002.gguf"));
    assert_eq!(std::fs::read(&out_path).expect("read shard1"), shard1);
    assert_eq!(
        std::fs::read(part_dir.join("model-Q4_K_M-00002-of-00002.gguf")).expect("read shard2"),
        shard2
    );

    bad_srv.abort();
    mirror_srv.abort();
}

#[tokio::test]
async fn ensure_local_engine_ready_aborts_immediately_when_cancelled() {
    let (tx, token) = CancellationToken::channel();
    let _ = tx.send(true);
    let err = ensure_local_engine_ready(LocalEngine::Ollama, &token, |_, _| {})
        .await
        .unwrap_err();
    assert!(err.to_string().to_ascii_lowercase().contains("cancel"));
}

#[test]
fn catalog_parses_launch_templates_and_ssh_deploy_builds_safe_loopback_commands() {
    let recipe = find_recipe("deepseek-r1-70b", "sglang-fp8").expect("sglang recipe in catalog");
    let lt = recipe
        .launch_template
        .as_ref()
        .expect("launchTemplate should be parsed");
    assert_eq!(lt.tool_call_parser.as_deref(), Some("llama3"));
    assert_eq!(lt.reasoning_parser.as_deref(), Some("deepseek-r1"));

    let source_id = SourceId::from_parts(LocalEngine::Sglang, "ssh-1", &recipe.artifact.repo)
        .as_str()
        .to_string();
    let container_name = container_name_for_source(&source_id);
    assert!(container_name.starts_with("ccs-"));

    assert!(!DEFAULT_VLLM_IMAGE.ends_with(":latest"));

    let args = build_docker_run_args(&RemoteDockerLaunchSpec {
        source_id: source_id.clone(),
        engine: LocalEngine::Sglang,
        model_repo: recipe.artifact.repo.clone(),
        container_name: container_name.clone(),
        remote_port: None,
        context_tokens: 65_536,
        native_max_tokens: None,
        extension_method: None,
        gpu_indices: vec![1, 2],
        gpu_uuids: vec!["GPU-uuid-1".to_string(), "GPU-uuid-2".to_string()],
        hf_cache_host_dir: Some("/data/hf-cache".to_string()),
        remote_uid_gid: Some((1001, 1001)),
        hf_endpoint: Some("https://hf-mirror.com".to_string()),
        http_proxy: Some("http://127.0.0.1:7890".to_string()),
        hf_token: Some("hf_secret_token_12345".to_string()),
        registry_mirror: Some("docker.1ms.run".to_string()),
        gpu_memory_utilization: Some(0.84),
        launch_template: Some(lt.clone()),
    })
    .expect("docker args");

    assert!(args
        .windows(2)
        .any(|w| w == ["--label", "ccs.managed=true"]));
    assert!(args
        .windows(2)
        .any(|w| w[0] == "--label" && w[1] == format!("ccs.source_id={source_id}")));
    assert!(args.windows(2).any(|w| w == ["-p", "127.0.0.1::30000"]));
    assert!(!args.iter().any(|a| a.contains("0.0.0.0:30000")));
    assert!(args
        .windows(2)
        .any(|w| w == ["--gpus", "\"device=GPU-uuid-1,GPU-uuid-2\""]));
    assert!(args.windows(2).any(|w| w == ["-u", "1001:1001"]));
    assert!(args
        .windows(2)
        .any(|w| w == ["-v", "/data/hf-cache:/cache/hf"]));
    assert!(args.contains(&"HF_HOME=/cache/hf".to_string()));
    assert!(args.contains(&"HOME=/tmp".to_string()));
    assert!(args.contains(&"HF_ENDPOINT=https://hf-mirror.com".to_string()));
    assert!(args.contains(&"docker.1ms.run/lmsysorg/sglang:v0.5.9".to_string()));
    assert!(args.contains(&"--ipc=host".to_string()));
    assert!(args.contains(&"--shm-size=16g".to_string()));
    assert!(args.windows(2).any(|w| w == ["--tp", "2"]));
    assert!(args
        .windows(2)
        .any(|w| w == ["--mem-fraction-static", "0.84"]));
    assert!(args
        .windows(2)
        .any(|w| w == ["--tool-call-parser", "llama3"]));

    let single_vllm_args = build_docker_run_args(&RemoteDockerLaunchSpec {
        source_id: source_id.clone(),
        engine: LocalEngine::Vllm,
        model_repo: "mistralai/Devstral-Small-2505".to_string(),
        container_name,
        remote_port: Some(39124),
        context_tokens: 65_536,
        native_max_tokens: None,
        extension_method: None,
        gpu_indices: vec![0],
        gpu_uuids: Vec::new(),
        hf_cache_host_dir: None,
        remote_uid_gid: None,
        hf_endpoint: None,
        http_proxy: None,
        hf_token: None,
        registry_mirror: None,
        gpu_memory_utilization: Some(0.80),
        launch_template: Some(CatalogLaunchTemplate {
            docker_image: Some("custom/vllm:test".to_string()),
            tool_call_parser: Some("mistral".to_string()),
            reasoning_parser: None,
            extra_args: vec!["--enable-prefix-caching".to_string()],
            supported_tp_degrees: vec![1, 2],
        }),
    })
    .expect("vllm args");

    assert!(single_vllm_args.contains(&"custom/vllm:test".to_string()));
    assert!(single_vllm_args.contains(&"--ipc=private".to_string()));
    assert!(single_vllm_args.contains(&"--shm-size=8g".to_string()));
    assert!(single_vllm_args
        .windows(2)
        .any(|w| w == ["-p", "127.0.0.1:39124:8000"]));
    assert!(single_vllm_args
        .windows(2)
        .any(|w| w == ["--gpu-memory-utilization", "0.80"]));
    assert!(single_vllm_args.contains(&"--enable-auto-tool-choice".to_string()));

    let mirrored =
        resolve_docker_image(LocalEngine::Vllm, None, Some("https://mirror.example.com/"));
    assert!(mirrored.starts_with("mirror.example.com/vllm/vllm-openai:"));
    assert_eq!(
        redact_sensitive_text(
            "failed with HF_TOKEN=hf_secret_token_12345 in cmd",
            &[Some("hf_secret_token_12345")]
        ),
        "failed with HF_TOKEN=[REDACTED] in cmd"
    );
    assert_eq!(
        parse_docker_port_output("127.0.0.1:41234\n[::1]:41234\n"),
        Some(41234)
    );
    assert_eq!(
        parse_ssh_docker_info("__NO_DOCKER_ACCESS__"),
        (false, None, false)
    );
    assert_eq!(
        parse_ssh_docker_info("/data/docker|{\"nvidia\":{}}"),
        (true, Some("/data/docker".to_string()), true)
    );
    assert_eq!(
        parse_ssh_docker_info("/var/lib/docker|{\"runc\":{}}"),
        (true, Some("/var/lib/docker".to_string()), false)
    );

    let tp_slots = vec![
        GpuSlot {
            index: 0,
            total_vram_gb: 24.0,
            free_vram_gb: 23.0,
            in_use_by_external: false,
        },
        GpuSlot {
            index: 1,
            total_vram_gb: 24.0,
            free_vram_gb: 23.0,
            in_use_by_external: false,
        },
    ];
    let picked_tp =
        select_free_gpus_for_tp_budget(
            &tp_slots,
            &[2],
            |tp| {
                if tp.get() == 1 {
                    20.0
                } else {
                    25.0
                }
            },
        )
        .expect("respects allowed tp=2");
    assert_eq!(picked_tp, vec![0, 1]);

    let tunnel_args = build_ssh_tunnel_args("gpu@10.0.0.8", 49100, 39123).expect("tunnel args");
    assert!(tunnel_args.contains(&"-N".to_string()));
    assert!(tunnel_args.contains(&"ExitOnForwardFailure=yes".to_string()));
    assert!(tunnel_args.contains(&"ServerAliveInterval=15".to_string()));
    assert!(tunnel_args.contains(&"127.0.0.1:49100:127.0.0.1:39123".to_string()));
    assert!(build_ssh_tunnel_args("gpu@10.0.0.8;rm -rf /", 49100, 39123).is_err());

    let quoted = shell_quote("a'b;rm");
    assert_eq!(quoted, "'a'\"'\"'b;rm'");
    let cmd =
        build_ssh_remote_command(&["docker".to_string(), "rm".to_string(), "ccs-x".to_string()]);
    assert_eq!(
        cmd,
        "sh -c ''\"'\"'docker'\"'\"' '\"'\"'rm'\"'\"' '\"'\"'ccs-x'\"'\"''"
    );

    let parsed = parse_remote_containers_output(
        "ccs-sglang-1\trunning\tccs-local:sglang-ssh-1-ds\t127.0.0.1:39123->30000/tcp\nccs-vllm-2\texited\t\t\n",
    );
    assert_eq!(parsed.len(), 2);
    assert!(parsed[0].running);
    assert_eq!(parsed[0].remote_port, Some(39123));
    assert!(!parsed[1].running);
    assert_eq!(parsed[1].remote_port, None);
}

#[test]
fn persisted_service_record_is_backward_compatible_with_legacy_json() {
    let legacy_json = r#"{
        "sourceId": "ccs-local:ollama-local-qwen2-5-coder-7b-64k",
        "deviceId": "local",
        "displayName": "Qwen2.5-Coder-7B",
        "servedName": "qwen2.5-coder:7b-64k",
        "modelId": "qwen25-coder-7b",
        "engine": "ollama",
        "endpointUrl": "http://127.0.0.1:11434",
        "effectiveContext": 65536,
        "weightGb": 4.7,
        "managed": true,
        "keepAlive": true
    }"#;
    let rec: PersistedServiceRecord =
        serde_json::from_str(legacy_json).expect("legacy json deserializes");
    assert!(!rec.is_remote);
    assert!(rec.ssh_target.is_none());
    assert!(rec.remote_container_name.is_none());
    assert!(rec.remote_port.is_none());
    assert!(rec.gpu_indices.is_empty());
}

#[test]
fn parses_macos_scutil_proxy_configurations() {
    let full = "\
<dictionary> {
  HTTPEnable : 1
  HTTPPort : 7890
  HTTPProxy : 127.0.0.1
  HTTPSEnable : 1
  HTTPSPort : 7890
  HTTPSProxy : 127.0.0.1
  SOCKSEnable : 1
  SOCKSPort : 7890
  SOCKSProxy : 127.0.0.1
}";
    assert_eq!(
        parse_macos_scutil_proxy(full),
        SystemProxyEnv {
            http_proxy: Some("http://127.0.0.1:7890".to_string()),
            https_proxy: Some("http://127.0.0.1:7890".to_string()),
            all_proxy: None,
        }
    );

    let socks_only = "\
  HTTPEnable : 0
  HTTPSEnable : 0
  SOCKSEnable : 1
  SOCKSProxy : 127.0.0.1
  SOCKSPort : 1080";
    assert_eq!(
        parse_macos_scutil_proxy(socks_only),
        SystemProxyEnv {
            http_proxy: None,
            https_proxy: None,
            all_proxy: Some("socks5h://127.0.0.1:1080".to_string()),
        }
    );

    assert_eq!(
        parse_macos_scutil_proxy("HTTPEnable : 0\nHTTPSEnable : 0\nSOCKSEnable : 0"),
        SystemProxyEnv::default()
    );
}

#[ignore]
#[tokio::test]
async fn real_e2e_local_ollama_auto_install_pull_upgrade_and_infer() {
    let cancel = CancellationToken::never();
    let avail = ensure_local_engine_ready(LocalEngine::Ollama, &cancel, |pct, msg| {
        println!("[ollama-install] {pct:?}: {msg}");
    })
    .await
    .expect("ensure_local_engine_ready(Ollama) succeeds");
    assert!(avail.installed, "Ollama executable should be detected");
    assert!(
        avail.running,
        "Ollama daemon should be running on 127.0.0.1:11434"
    );

    let client = build_no_proxy_client(std::time::Duration::from_secs(600));
    let pull_resp = client
        .post("http://127.0.0.1:11434/api/pull")
        .json(&json!({
            "model": "qwen2.5-coder:0.5b",
            "stream": false
        }))
        .send()
        .await
        .expect("pull qwen2.5-coder:0.5b request");
    let pull_status = pull_resp.status();
    let pull_body = pull_resp.text().await.unwrap_or_default();
    assert!(
        pull_status.is_success(),
        "Ollama pull failed with HTTP {pull_status}: {pull_body}"
    );

    let (ver_before, models_before) = probe_ollama(&client, "http://127.0.0.1:11434").await;
    assert!(ver_before.is_some(), "Ollama version should be reported");
    let base_model = models_before
        .iter()
        .find(|m| m.name == "qwen2.5-coder:0.5b")
        .expect("qwen2.5-coder:0.5b should appear in /api/tags");
    assert_eq!(base_model.effective_context, 4096);
    assert!(base_model.needs_context_upgrade);

    let mgr = LocalRuntimeManager::new();
    let upgrade = mgr
        .upgrade_ollama_context("http://127.0.0.1:11434", "qwen2.5-coder:0.5b", 65_536)
        .await
        .expect("upgrade_ollama_context to 64k");
    assert_eq!(upgrade.effective_context, 65_536);

    let (_, models_after) = probe_ollama(&client, "http://127.0.0.1:11434").await;
    let upgraded_model = models_after
        .iter()
        .find(|m| m.name == upgrade.new_served_name)
        .expect("upgraded -64k Ollama variant should appear in /api/tags");
    assert_eq!(upgraded_model.effective_context, 65_536);
    assert!(!upgraded_model.needs_context_upgrade);

    let chat_resp = client
        .post("http://127.0.0.1:11434/v1/chat/completions")
        .json(&json!({
            "model": upgrade.new_served_name,
            "messages": [{"role": "user", "content": "Reply with only OK"}],
            "max_tokens": 16
        }))
        .send()
        .await
        .expect("chat completions call");
    assert!(
        chat_resp.status().is_success(),
        "inference HTTP {}",
        chat_resp.status()
    );
    let chat_json: Value = chat_resp.json().await.expect("parse chat JSON");
    let content = chat_json["choices"][0]["message"]["content"]
        .as_str()
        .unwrap_or("")
        .trim()
        .to_string();
    assert!(!content.is_empty(), "assistant reply must not be empty");
    println!(
        "[ollama-e2e] upgraded={} reply={content}",
        upgrade.new_served_name
    );

    let _ = client
        .post("http://127.0.0.1:11434/api/generate")
        .json(&json!({
            "model": upgrade.new_served_name,
            "keep_alive": 0
        }))
        .send()
        .await;
}

#[ignore]
#[tokio::test]
#[serial_test::serial]
async fn real_e2e_portable_llama_server_download_gguf_and_proxy_infer() {
    use crate::local_models::types::OsFamily as LOs;
    let _home = TempUserHome::new();
    let state = make_test_state();
    let mut cfg = state
        .db
        .get_global_proxy_config()
        .await
        .expect("read proxy config");
    cfg.listen_port = 0;
    state
        .db
        .update_global_proxy_config(cfg)
        .await
        .expect("set ephemeral proxy port");

    let cancel = CancellationToken::never();
    let os = if cfg!(target_os = "macos") {
        LOs::Macos
    } else if cfg!(target_os = "windows") {
        LOs::Windows
    } else {
        LOs::Linux
    };
    let exe =
        ensure_portable_llama_server(os, std::env::consts::ARCH, true, None, &cancel, |p, m| {
            println!("[portable-llama] {p:?}: {m}");
        })
        .await
        .expect("download and verify portable llama-server b12919");
    assert!(exe.is_file());

    let model_path = download_gguf_recipe(
        "qwen25-coder-05b-e2e",
        "llamacpp-q4km",
        "Qwen/Qwen2.5-Coder-0.5B-Instruct-GGUF",
        Some("*q4_k_m*.gguf"),
        None,
        &cancel,
        |p, m| {
            println!("[gguf-e2e] {p:?}: {m}");
        },
    )
    .await
    .expect("download real Qwen2.5-Coder-0.5B GGUF");
    assert!(model_path.is_file());

    let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).expect("llama port");
    let llama_port = listener.local_addr().expect("addr").port();
    drop(listener);
    let endpoint_url = format!("http://127.0.0.1:{llama_port}");

    let model_dir = model_path.parent().expect("model dir");
    let file_name = model_path
        .file_name()
        .and_then(|n| n.to_str())
        .expect("file name");
    let mut child = tokio::process::Command::new(&exe)
        .current_dir(model_dir)
        .args([
            "-m",
            file_name,
            "--host",
            "127.0.0.1",
            "--port",
            &llama_port.to_string(),
            "-c",
            "65536",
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
            "qwen25-05b-local",
        ])
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .expect("spawn portable llama-server");

    let client = build_no_proxy_client(std::time::Duration::from_secs(60));
    let mut ready = false;
    for _ in 0..90 {
        if let Ok(Some(st)) = child.try_wait() {
            panic!("portable llama-server exited early with {st}");
        }
        if let Ok(resp) = client.get(format!("{endpoint_url}/v1/models")).send().await {
            if resp.status().is_success() {
                ready = true;
                break;
            }
        }
        tokio::time::sleep(std::time::Duration::from_millis(500)).await;
    }
    assert!(ready, "portable llama-server did not become healthy");

    let svc = sample_service(
        LocalEngine::LlamaCpp,
        &endpoint_url,
        "qwen25-05b-local",
        65_536,
    );
    let (bound_tools, warnings) =
        apply_bindings_for_service(&state, &svc, &[BindableAppId::Claude, BindableAppId::Codex])
            .await
            .expect("bind claude and codex");
    assert_eq!(bound_tools.len(), 2);
    assert!(warnings.is_empty(), "takeover warnings: {warnings:?}");

    let status = state
        .proxy_service
        .get_status()
        .await
        .expect("proxy status");
    assert!(status.running);
    let proxy_base = format!("http://{}:{}", status.address, status.port);

    let count_resp = client
        .post(format!("{proxy_base}/v1/messages/count_tokens"))
        .json(&json!({
            "model": "qwen25-05b-local",
            "messages": [{"role": "user", "content": "Hello Rust"}]
        }))
        .send()
        .await
        .expect("count_tokens request");
    assert_eq!(count_resp.status(), StatusCode::OK);
    let count_json: Value = count_resp.json().await.expect("count_tokens json");
    assert!(count_json["input_tokens"].as_u64().unwrap_or(0) >= 1);

    let claude_resp = client
        .post(format!("{proxy_base}/v1/messages"))
        .header("x-api-key", "PROXY_MANAGED")
        .header("anthropic-version", "2023-06-01")
        .json(&json!({
            "model": "qwen25-05b-local",
            "max_tokens": 16,
            "system": "x-anthropic-billing-header: cch=deadbeef;\n\nAnswer concisely.",
            "messages": [{"role": "user", "content": "Say only OK"}]
        }))
        .send()
        .await
        .expect("claude proxy messages");
    assert!(
        claude_resp.status().is_success(),
        "Claude via proxy failed: {}",
        claude_resp.status()
    );
    let claude_json: Value = claude_resp.json().await.expect("claude json");
    assert!(!claude_json["content"][0]["text"]
        .as_str()
        .unwrap_or("")
        .trim()
        .is_empty());

    let codex_resp = client
        .post(format!("{proxy_base}/v1/responses"))
        .header("authorization", "Bearer PROXY_MANAGED")
        .json(&json!({
            "model": "qwen25-05b-local",
            "stream": false,
            "input": [{"role": "user", "content": [{"type": "input_text", "text": "Reply with OK"}]}]
        }))
        .send()
        .await
        .expect("codex proxy responses");
    assert!(
        codex_resp.status().is_success(),
        "Codex /v1/responses via proxy failed: {}",
        codex_resp.status()
    );

    let _ = crate::mode::controller::exit_all(&state).await;
    let _ = state.proxy_service.stop().await;
    let _ = child.kill().await;
}

#[ignore]
#[tokio::test]
async fn real_e2e_ssh_zju_a100_2_probe_gpu_guard_and_loopback_tunnel() {
    let target = "zju_a100_2";
    let snapshot = probe_ssh_device_snapshot_async("ssh-e2e", target, Some(target))
        .await
        .expect("probe_ssh_device_snapshot_async(zju_a100_2) succeeds");
    let dev = snapshot.device;
    assert!(dev.reachable);
    assert!(snapshot.docker_accessible);
    assert!(snapshot.has_nvidia_runtime);
    assert!(snapshot.uid_gid.is_some());
    assert_eq!(dev.vendor, HardwareVendor::Nvidia);
    assert_eq!(dev.gpus.len(), 8);
    assert!(dev.gpus.iter().all(|g| g.gpu_uuid.is_some()));
    assert!(dev
        .engines
        .iter()
        .any(|e| e.engine == LocalEngine::Sglang && e.installed));
    assert!(dev
        .engines
        .iter()
        .any(|e| e.engine == LocalEngine::Vllm && e.installed));

    let slots: Vec<GpuSlot> = dev
        .gpus
        .iter()
        .map(|g| GpuSlot {
            index: g.index,
            total_vram_gb: g.total_vram_gb,
            free_vram_gb: g.free_vram_gb,
            in_use_by_external: g.in_use_by_external,
        })
        .collect();
    let busy_count = slots.iter().filter(|g| g.in_use_by_external).count();
    let free_indices: Vec<u32> = slots
        .iter()
        .filter(|g| !g.in_use_by_external && g.free_vram_gb >= 20.0)
        .map(|g| g.index)
        .collect();
    println!(
        "[ssh-e2e] gpus={} external_busy={busy_count} free_ge_20gb={free_indices:?} uid_gid={:?}",
        slots.len(),
        snapshot.uid_gid
    );
    match select_free_gpus(&slots, 20.0) {
        Ok(picked) => {
            for idx in &picked {
                assert!(
                    free_indices.contains(idx),
                    "picked GPU {idx} must not be externally occupied"
                );
            }
        }
        Err(_) => {
            assert!(
                free_indices.is_empty(),
                "scheduler rejected despite free GPUs {free_indices:?}"
            );
        }
    }

    let local_listener =
        std::net::TcpListener::bind(("127.0.0.1", 0)).expect("ephemeral local port");
    let local_port = local_listener.local_addr().expect("local addr").port();
    drop(local_listener);

    let managed_name = "ccs-e2e-ssh-probe";
    let unmanaged_name = "ccs-e2e-unmanaged-guard";
    let cleanup_cmd = build_ssh_remote_command(&[
        "docker".to_string(),
        "rm".to_string(),
        "-f".to_string(),
        managed_name.to_string(),
        unmanaged_name.to_string(),
    ]);
    let _ = std::process::Command::new("ssh")
        .args(["-o", "BatchMode=yes", target, &cleanup_cmd])
        .output();

    let server_script = r#"import json
from http.server import BaseHTTPRequestHandler, HTTPServer
class H(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.end_headers()
        self.wfile.write(json.dumps({'object':'list','data':[{'id':'e2e-ssh-ok','max_model_len':65536}]}).encode())
    def do_POST(self):
        self.rfile.read(int(self.headers.get('Content-Length', 0)))
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.end_headers()
        self.wfile.write(json.dumps({'choices':[{'message':{'role':'assistant','content':'TUNNEL_OK'}}]}).encode())
    def log_message(self, *args):
        pass
HTTPServer(('0.0.0.0', 8000), H).serve_forever()"#;

    let run_managed = build_ssh_remote_command(&[
        "docker".to_string(),
        "run".to_string(),
        "-d".to_string(),
        "--name".to_string(),
        managed_name.to_string(),
        "--label".to_string(),
        "ccs.managed=true".to_string(),
        "--label".to_string(),
        "ccs.source_id=ccs-local:sglang-ssh-e2e-probe".to_string(),
        "-p".to_string(),
        "127.0.0.1::8000".to_string(),
        "python:3.12".to_string(),
        "python3".to_string(),
        "-c".to_string(),
        server_script.to_string(),
    ]);
    let run_unmanaged = build_ssh_remote_command(&[
        "docker".to_string(),
        "run".to_string(),
        "-d".to_string(),
        "--name".to_string(),
        unmanaged_name.to_string(),
        "python:3.12".to_string(),
        "sleep".to_string(),
        "120".to_string(),
    ]);

    let managed_out = std::process::Command::new("ssh")
        .args(["-o", "BatchMode=yes", target, &run_managed])
        .output()
        .expect("spawn remote managed docker");
    assert!(
        managed_out.status.success(),
        "remote managed container failed: {}",
        String::from_utf8_lossy(&managed_out.stderr)
    );
    let unmanaged_out = std::process::Command::new("ssh")
        .args(["-o", "BatchMode=yes", target, &run_unmanaged])
        .output()
        .expect("spawn remote unmanaged docker");
    assert!(
        unmanaged_out.status.success(),
        "remote unmanaged container failed: {}",
        String::from_utf8_lossy(&unmanaged_out.stderr)
    );

    let test_result: Result<(), String> = async {
        let remote_port = query_remote_container_port(target, managed_name, 8000)
            .await
            .map_err(|e| e.to_string())?;
        let managed_list = inspect_remote_managed_containers(target)
            .await
            .map_err(|e| e.to_string())?;
        if !managed_list
            .iter()
            .any(|c| c.name == managed_name && c.running)
        {
            return Err(
                "Managed container not reported running by inspect_remote_managed_containers"
                    .into(),
            );
        }
        if managed_list.iter().any(|c| c.name == unmanaged_name) {
            return Err("Unmanaged container leaked into managed list".into());
        }

        match stop_remote_managed_container(target, unmanaged_name).await {
            Err(e) if e.to_string().contains("Refusing") => {}
            other => {
                return Err(format!(
                    "Expected refusal stopping unmanaged container, got {other:?}"
                ))
            }
        }
        match remove_remote_managed_container(target, unmanaged_name).await {
            Err(e) if e.to_string().contains("Refusing") => {}
            other => {
                return Err(format!(
                    "Expected refusal removing unmanaged container, got {other:?}"
                ))
            }
        }

        let mut tunnel =
            open_ssh_tunnel(target, local_port, remote_port, &CancellationToken::never())
                .await
                .map_err(|e| e.to_string())?;

        let client = build_no_proxy_client(std::time::Duration::from_secs(5));
        let mut models_ok = false;
        for _ in 0..20 {
            if let Ok(resp) = client
                .get(format!("http://127.0.0.1:{local_port}/v1/models"))
                .send()
                .await
            {
                if resp.status().is_success() {
                    let body: Value = resp.json().await.map_err(|e| e.to_string())?;
                    if body["data"][0]["id"] == "e2e-ssh-ok" {
                        models_ok = true;
                        break;
                    }
                }
            }
            tokio::time::sleep(std::time::Duration::from_millis(250)).await;
        }
        if !models_ok {
            let _ = tunnel.start_kill();
            return Err("Failed to query /v1/models through real SSH loopback tunnel".into());
        }

        let chat = client
            .post(format!("http://127.0.0.1:{local_port}/v1/chat/completions"))
            .json(&json!({"model": "e2e-ssh-ok", "messages": []}))
            .send()
            .await
            .map_err(|e| e.to_string())?;
        let chat_json: Value = chat.json().await.map_err(|e| e.to_string())?;
        if chat_json["choices"][0]["message"]["content"] != "TUNNEL_OK" {
            let _ = tunnel.start_kill();
            return Err(format!("Unexpected tunnel inference payload: {chat_json}"));
        }

        let _ = tunnel.start_kill();
        stop_remote_managed_container(target, managed_name)
            .await
            .map_err(|e| e.to_string())?;
        remove_remote_managed_container(target, managed_name)
            .await
            .map_err(|e| e.to_string())?;
        Ok(())
    }
    .await;

    let rm_unmanaged_cmd = build_ssh_remote_command(&[
        "docker".to_string(),
        "rm".to_string(),
        "-f".to_string(),
        unmanaged_name.to_string(),
    ]);
    let _ = std::process::Command::new("ssh")
        .args(["-o", "BatchMode=yes", target, &rm_unmanaged_cmd])
        .output();
    let _ = remove_remote_managed_container(target, managed_name).await;

    test_result.expect("real SSH loopback tunnel and container guard E2E");
    let remaining = inspect_remote_managed_containers(target)
        .await
        .expect("re-inspect managed containers after teardown");
    assert!(
        !remaining.iter().any(|c| c.name == managed_name),
        "managed test container should be fully removed"
    );
}

#[test]
fn parse_ssh_target_and_classify_ssh_error_handle_common_user_formats_and_errors() {
    assert_eq!(
        parse_ssh_target("alice@gpu.example.com").expect("plain target"),
        ("alice@gpu.example.com".to_string(), None)
    );
    assert_eq!(
        parse_ssh_target("ssh -p 2222 root@10.0.0.8").expect("ssh command"),
        ("root@10.0.0.8".to_string(), Some(2222))
    );
    assert_eq!(
        parse_ssh_target("ssh://ubuntu@gpu.internal:2200").expect("ssh url"),
        ("ubuntu@gpu.internal".to_string(), Some(2200))
    );
    assert_eq!(
        parse_ssh_target("bob@gpu-box:2022").expect("host:port"),
        ("bob@gpu-box".to_string(), Some(2022))
    );
    assert!(parse_ssh_target("-oProxyCommand=id").is_err());

    let auth_msg = classify_ssh_error("Permission denied (publickey,password).", "alice@gpu");
    assert!(auth_msg.contains("alice@gpu"));
    let host_msg = classify_ssh_error("Host key verification failed.", "alice@gpu");
    assert!(host_msg.contains("Connect once in a terminal"));
    let dns_msg = classify_ssh_error("Could not resolve hostname foo: nodename", "foo");
    assert!(dns_msg.contains("foo"));
}

#[test]
fn eight_gb_laptop_fits_small_coder_and_exposes_real_vram_at_64k() {
    let laptop_8gb = DeviceNodeDto {
        device_id: "local".to_string(),
        display_name: "8 GB Windows Laptop".to_string(),
        kind: DeviceKind::Local,
        vendor: HardwareVendor::Nvidia,
        os_family: OsFamily::Windows,
        matched_sku_id: None,
        ssh_target: None,
        reachable: true,
        error_message: None,
        runtime_warning: None,
        memory_pool_gb: 6.4,
        total_memory_gb: 8.0,
        memory_bandwidth_gbps: 192.0,
        gpus: vec![GpuDescriptorDto {
            index: 0,
            name: "RTX 4060 Laptop".to_string(),
            total_vram_gb: 8.0,
            free_vram_gb: 6.4,
            in_use_by_external: false,
            gpu_uuid: None,
            driver_version: Some("566.36".to_string()),
        }],
        engines: Vec::new(),
    };
    let models = discover_models_for_device(&laptop_8gb, &[]);
    let small = models
        .iter()
        .find(|m| m.model_id == "qwen25-coder-3b")
        .expect("qwen25-coder-3b present");
    assert_ne!(small.fit_status, FitStatus::NoFit);
    assert!(small.est_vram_gb_at_64k > small.install_options[0].weight_gb);
    assert!(small.install_options[0].est_vram_gb_at_64k > 0.0);
}

#[test]
fn ssh_device_restricts_recipes_to_container_engines_and_isolates_installed_flags_by_device() {
    let ssh_dev = DeviceNodeDto {
        device_id: "ssh-lab-1".to_string(),
        display_name: "Lab RTX 4090".to_string(),
        kind: DeviceKind::Ssh,
        vendor: HardwareVendor::Nvidia,
        os_family: OsFamily::Linux,
        matched_sku_id: None,
        ssh_target: Some("alice@lab-gpu".to_string()),
        reachable: true,
        error_message: None,
        runtime_warning: None,
        memory_pool_gb: 24.0,
        total_memory_gb: 24.0,
        memory_bandwidth_gbps: 1008.0,
        gpus: vec![GpuDescriptorDto {
            index: 0,
            name: "NVIDIA GeForce RTX 4090".to_string(),
            total_vram_gb: 24.0,
            free_vram_gb: 22.0,
            in_use_by_external: false,
            gpu_uuid: None,
            driver_version: Some("560.35".to_string()),
        }],
        engines: Vec::new(),
    };

    let mut local_installed = sample_service(
        LocalEngine::LlamaCpp,
        "http://127.0.0.1:18080",
        "qwen3-8b",
        65_536,
    );
    local_installed.model_id = Some("qwen3-8b".to_string());
    local_installed.device_id = "local".to_string();

    let models = discover_models_for_device(&ssh_dev, &[local_installed]);
    let qwen3_8b = models
        .iter()
        .find(|m| m.model_id == "qwen3-8b")
        .expect("qwen3-8b present");
    assert!(
        !qwen3_8b.is_installed,
        "service installed on local must not mark remote SSH device model as installed"
    );
    for opt in &qwen3_8b.install_options {
        assert!(
            matches!(opt.engine, LocalEngine::Sglang | LocalEngine::Vllm),
            "SSH NVIDIA device should only expose Sglang/Vllm container recipes, got {:?}",
            opt.engine
        );
    }
}

#[test]
fn parse_macos_scutil_proxy_keeps_socks5h_when_http_enabled_without_https() {
    let scutil = "\
  HTTPEnable : 1
  HTTPProxy : 127.0.0.1
  HTTPPort : 7890
  HTTPSEnable : 0
  SOCKSEnable : 1
  SOCKSProxy : 127.0.0.1
  SOCKSPort : 7891";
    assert_eq!(
        parse_macos_scutil_proxy(scutil),
        SystemProxyEnv {
            http_proxy: Some("http://127.0.0.1:7890".to_string()),
            https_proxy: None,
            all_proxy: Some("socks5h://127.0.0.1:7891".to_string()),
        }
    );
}

#[test]
fn sanitize_ollama_variant_handles_latest_and_upgrades_idempotently() {
    use crate::local_models::runtime::sanitize_ollama_coding_variant_name;
    assert_eq!(
        sanitize_ollama_coding_variant_name("llama3:latest", 65_536),
        "llama3-64k"
    );
    assert_eq!(
        sanitize_ollama_coding_variant_name("llama3-64k:latest", 131_072),
        "llama3-128k"
    );
    assert_eq!(
        sanitize_ollama_coding_variant_name("qwen2.5-coder:32b", 65_536),
        "qwen2.5-coder:32b-64k"
    );
    assert_eq!(
        sanitize_ollama_coding_variant_name("qwen2.5-coder:32b-64k", 131_072),
        "qwen2.5-coder:32b-128k"
    );
}

#[test]
fn docker_args_hardening_sets_tmp_home_filters_loopback_proxy_and_clamps_util() {
    assert_eq!(DEFAULT_VLLM_IMAGE, "vllm/vllm-openai:v0.11.0");
    let args = build_docker_run_args(&RemoteDockerLaunchSpec {
        source_id: "ccs-local:vllm-ssh-test-model".to_string(),
        engine: LocalEngine::Vllm,
        model_repo: "RedHatAI/Qwen2.5-Coder-32B-Instruct-FP8-dynamic".to_string(),
        container_name: "ccs-vllm-test".to_string(),
        remote_port: None,
        context_tokens: 65_536,
        native_max_tokens: None,
        extension_method: None,
        gpu_indices: vec![0],
        gpu_uuids: Vec::new(),
        hf_cache_host_dir: None,
        remote_uid_gid: Some((1000, 1000)),
        hf_endpoint: None,
        http_proxy: Some("http://127.0.0.1:7890".to_string()),
        hf_token: None,
        registry_mirror: None,
        gpu_memory_utilization: Some(0.45),
        launch_template: None,
    })
    .expect("docker args");
    assert!(args.contains(&"HOME=/tmp".to_string()));
    assert!(args.contains(&"HF_HOME=/tmp/hf".to_string()));
    assert!(!args.iter().any(|a| a.contains("127.0.0.1:7890")));
    assert!(args
        .windows(2)
        .any(|w| w == ["--gpu-memory-utilization", "0.45"]));
}

#[test]
fn discover_models_prioritizes_deployable_engines_and_does_not_leak_sku_rec_across_recipes() {
    let mac = DeviceNodeDto {
        device_id: "local".to_string(),
        display_name: "Mac M3 Pro 36 GB".to_string(),
        kind: DeviceKind::Local,
        vendor: HardwareVendor::Apple,
        os_family: OsFamily::Macos,
        matched_sku_id: Some("apple-m3-pro-36g".to_string()),
        ssh_target: None,
        reachable: true,
        error_message: None,
        runtime_warning: None,
        memory_pool_gb: 28.0,
        total_memory_gb: 36.0,
        memory_bandwidth_gbps: 150.0,
        gpus: Vec::new(),
        engines: Vec::new(),
    };
    let models = discover_models_for_device(&mac, &[]);
    for m in &models {
        for opt in &m.install_options {
            assert!(
                !matches!(opt.engine, LocalEngine::Vllm | LocalEngine::Sglang),
                "Local Mac must never fall back to vLLM/SGLang in '{}'",
                m.model_id
            );
        }
        if m.fit_status != FitStatus::NoFit
            && m.install_options
                .iter()
                .any(|o| o.fit_status != FitStatus::NoFit && o.engine == LocalEngine::LlamaCpp)
            && m.install_options
                .iter()
                .any(|o| o.engine != LocalEngine::LlamaCpp && !o.engine_installed)
        {
            assert!(
                m.recommended_engine == LocalEngine::LlamaCpp
                    || m.install_options[0].engine_installed,
                "Model '{}' should recommend deployable llama_cpp or installed engine, got {:?}",
                m.model_id,
                m.recommended_engine
            );
            assert!(
                !m.has_verified_benchmark || m.install_options[0].recipe_id == "mlx-4bit",
                "Verified benchmark flag must not leak onto non-matching recipe for '{}'",
                m.model_id
            );
        }
    }
}

#[tokio::test]
#[serial_test::serial]
async fn bind_claude_with_zero_providers_never_promotes_local_row_to_direct() {
    let _home = TempUserHome::new();
    let db = Arc::new(Database::memory().expect("in-memory db"));
    let state = AppState::new(db);

    let svc = sample_service(
        LocalEngine::LlamaCpp,
        "http://127.0.0.1:18080/v1",
        "qwen3-8b",
        65_536,
    );
    let (settings_cfg, _) =
        build_local_provider_payload(&AppType::Claude, &svc, ContextTokens::K64).expect("payload");
    assert_eq!(
        settings_cfg["env"]["ANTHROPIC_BASE_URL"],
        "http://127.0.0.1:18080"
    );
    assert_eq!(settings_cfg["env"]["CLAUDE_CODE_MAX_OUTPUT_TOKENS"], "8192");

    let (_bindings, _warnings) = apply_bindings_for_service(&state, &svc, &[BindableAppId::Claude])
        .await
        .expect("bind zero-provider claude");
    assert!(
        crate::mode::current::direct_provider(&state.db, &AppType::Claude)
            .expect("direct")
            .is_none(),
        "Binding a local model when Claude has 0 cloud providers must not set local row as Direct"
    );

    unbind_and_cleanup_source(&state, &svc.source_id, true)
        .await
        .expect("cleanup");
}

#[tokio::test]
#[serial_test::serial]
async fn gguf_precheck_skips_http_when_part_complete_and_preserves_truncated_part() {
    use sha2::{Digest, Sha256};

    let _home = TempUserHome::new();
    let payload = b"GGUF-COMPLETE-PAYLOAD-1234567890".to_vec();
    let mut hasher = Sha256::new();
    hasher.update(&payload);
    let sha_hex: String = hasher
        .finalize()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    let total_len = payload.len() as u64;

    let tree_resp = serde_json::json!([
        {
            "type": "file",
            "path": "model-Q4_K_M.gguf",
            "size": total_len,
            "lfs": { "oid": sha_hex, "size": total_len }
        }
    ]);

    #[derive(Clone)]
    struct MockState {
        tree: Value,
        hits: Arc<Mutex<u32>>,
        mode: Arc<Mutex<&'static str>>,
    }

    async fn tree_handler(AxumState(st): AxumState<MockState>) -> Json<Value> {
        Json(st.tree)
    }

    async fn gguf_handler(AxumState(st): AxumState<MockState>) -> Response {
        let mut h = st.hits.lock().await;
        *h += 1;
        let mode = *st.mode.lock().await;
        if mode == "bad_range" {
            Response::builder()
                .status(StatusCode::PARTIAL_CONTENT)
                .header("Content-Range", "bytes 0-3/32")
                .body(Body::from("GGUF"))
                .unwrap()
        } else if mode == "truncated" {
            Response::builder()
                .status(StatusCode::OK)
                .body(Body::from("GGUF-SHORT"))
                .unwrap()
        } else {
            Response::builder()
                .status(StatusCode::INTERNAL_SERVER_ERROR)
                .body(Body::empty())
                .unwrap()
        }
    }

    let st = MockState {
        tree: tree_resp,
        hits: Arc::new(Mutex::new(0)),
        mode: Arc::new(Mutex::new("truncated")),
    };
    let app = Router::new()
        .route(
            "/api/models/test-org/test-repo/tree/main",
            get(tree_handler),
        )
        .route(
            "/test-org/test-repo/resolve/main/model-Q4_K_M.gguf",
            get(gguf_handler),
        )
        .with_state(st.clone());

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind");
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    let base = format!("http://{addr}");

    let err = download_gguf_recipe(
        "qwen3-8b",
        "llamacpp-q4km",
        "test-org/test-repo",
        Some("*Q4_K_M*.gguf"),
        Some(std::slice::from_ref(&base)),
        &CancellationToken::never(),
        |_, _| {},
    )
    .await
    .expect_err("truncated stream must fail");
    assert!(err.to_string().contains("ended early"));

    let part_file =
        crate::local_models::gguf_downloader::managed_model_dir("qwen3-8b", "llamacpp-q4km")
            .join("model-Q4_K_M.gguf.part");
    assert!(part_file.is_file(), "truncated .part must be preserved");

    *st.hits.lock().await = 0;
    *st.mode.lock().await = "500";
    tokio::fs::write(&part_file, &payload)
        .await
        .expect("seed complete part");
    let final_path = download_gguf_recipe(
        "qwen3-8b",
        "llamacpp-q4km",
        "test-org/test-repo",
        Some("*Q4_K_M*.gguf"),
        Some(&[base]),
        &CancellationToken::never(),
        |_, _| {},
    )
    .await
    .expect("complete .part must verify without HTTP GET");
    assert_eq!(*st.hits.lock().await, 0);
    assert!(final_path.is_file());
    assert!(final_path.with_extension("gguf.sha256").is_file());
}

#[test]
#[serial_test::serial]
fn opencode_remove_provider_clears_matching_default_model() {
    let _home = TempUserHome::new();
    crate::opencode_config::set_default_model("local-qwen/qwen3-8b").expect("set default");
    crate::opencode_config::remove_provider("local-qwen").expect("remove provider");
    assert_eq!(
        crate::opencode_config::get_default_model().expect("get default"),
        None
    );
}

#[test]
fn catalog_stats_parsers_and_yarn_flags_are_valid() {
    assert_eq!(CATALOG.stats.model_count, CATALOG.models.len());
    assert_eq!(CATALOG.stats.recipe_count, CATALOG.recipes.len());
    assert_eq!(CATALOG.stats.benchmark_count, CATALOG.benchmarks.len());
    assert_eq!(CATALOG.stats.recipe_count, 44);
    assert_eq!(CATALOG.stats.benchmark_count, 9);

    let valid_vllm_tool_parsers = ["hermes", "mistral", "llama4_pythonic", "qwen3_coder"];
    let valid_sglang_tool_parsers = ["qwen25", "qwen3_coder", "llama3", "deepseekv3"];
    let valid_sglang_reasoning_parsers = ["qwen3", "deepseek-r1"];
    let valid_vllm_mlx_reasoning_parsers = ["qwen3", "deepseek_r1"];

    for recipe in CATALOG.recipes.values() {
        let Some(lt) = &recipe.launch_template else {
            continue;
        };
        if let Some(parser) = lt.tool_call_parser.as_deref() {
            match recipe.engine {
                LocalEngine::Vllm => assert!(
                    valid_vllm_tool_parsers.contains(&parser),
                    "unexpected vllm parser '{parser}' in {}",
                    recipe.recipe_id
                ),
                LocalEngine::Sglang => assert!(
                    valid_sglang_tool_parsers.contains(&parser),
                    "unexpected sglang parser '{parser}' in {}",
                    recipe.recipe_id
                ),
                _ => {}
            }
        }
        if let Some(rp) = lt.reasoning_parser.as_deref() {
            match recipe.engine {
                LocalEngine::Sglang => assert!(
                    valid_sglang_reasoning_parsers.contains(&rp),
                    "unexpected sglang reasoning parser '{rp}' in {}",
                    recipe.recipe_id
                ),
                LocalEngine::Vllm | LocalEngine::Mlx => assert!(
                    valid_vllm_mlx_reasoning_parsers.contains(&rp),
                    "unexpected reasoning parser '{rp}' in {}",
                    recipe.recipe_id
                ),
                _ => {}
            }
        }
    }

    let devstral = find_recipe("devstral-small-24b", "vllm-4bit").expect("devstral recipe");
    assert!((devstral.artifact.weight_gb - 44.0).abs() < 0.2);
    let devstral_lt = devstral.launch_template.as_ref().expect("lt");
    assert!(devstral_lt
        .extra_args
        .contains(&"--tokenizer-mode".to_string()));
    assert!(devstral_lt.extra_args.contains(&"mistral".to_string()));

    let glm = find_recipe("glm-4-32b-coder", "sglang-4bit").expect("glm recipe");
    assert_eq!(glm.artifact.disk_download_gb(), 60.7);
    assert_eq!(
        glm.launch_template
            .as_ref()
            .and_then(|lt| lt.tool_call_parser.as_deref()),
        None
    );

    let vllm_yarn_args = build_docker_run_args(&RemoteDockerLaunchSpec {
        source_id: "ccs-local:vllm-ssh-qwen25-32b".to_string(),
        engine: LocalEngine::Vllm,
        model_repo: "Qwen/Qwen2.5-Coder-32B-Instruct-AWQ".to_string(),
        container_name: "ccs-vllm-yarn".to_string(),
        remote_port: None,
        context_tokens: 65_536,
        native_max_tokens: Some(32_768),
        extension_method: Some("yarn".to_string()),
        gpu_indices: vec![0],
        gpu_uuids: Vec::new(),
        hf_cache_host_dir: None,
        remote_uid_gid: Some((1000, 1000)),
        hf_endpoint: None,
        http_proxy: None,
        hf_token: None,
        registry_mirror: None,
        gpu_memory_utilization: Some(0.85),
        launch_template: None,
    })
    .expect("vllm yarn args");
    assert!(vllm_yarn_args.contains(&"VLLM_ALLOW_LONG_MAX_MODEL_LEN=1".to_string()));
    assert!(vllm_yarn_args
        .windows(2)
        .any(|w| w[0] == "--rope-scaling" && w[1].contains("\"rope_type\":\"yarn\"")));
    assert!(vllm_yarn_args.contains(&"USER=ccs".to_string()));
    assert!(vllm_yarn_args.contains(&"LOGNAME=ccs".to_string()));
    assert!(vllm_yarn_args.contains(&"TORCHINDUCTOR_CACHE_DIR=/tmp/inductor".to_string()));
    assert!(vllm_yarn_args.contains(&"FLASHINFER_WORKSPACE_BASE=/tmp/flashinfer".to_string()));
    assert!(vllm_yarn_args.contains(&"VLLM_CACHE_ROOT=/tmp/vllm".to_string()));
    assert!(vllm_yarn_args.contains(&"NUMBA_CACHE_DIR=/tmp/numba".to_string()));

    let sglang_yarn_args = build_docker_run_args(&RemoteDockerLaunchSpec {
        source_id: "ccs-local:sglang-ssh-qwen3-14b".to_string(),
        engine: LocalEngine::Sglang,
        model_repo: "Qwen/Qwen3-14B-FP8".to_string(),
        container_name: "ccs-sglang-yarn".to_string(),
        remote_port: None,
        context_tokens: 65_536,
        native_max_tokens: Some(40_960),
        extension_method: Some("yarn".to_string()),
        gpu_indices: vec![0],
        gpu_uuids: Vec::new(),
        hf_cache_host_dir: None,
        remote_uid_gid: None,
        hf_endpoint: None,
        http_proxy: None,
        hf_token: None,
        registry_mirror: None,
        gpu_memory_utilization: Some(0.85),
        launch_template: None,
    })
    .expect("sglang yarn args");
    assert!(sglang_yarn_args
        .windows(2)
        .any(|w| w[0] == "--json-model-override-args" && w[1].contains("\"rope_type\":\"yarn\"")));
}

#[test]
fn gpu_scheduler_picks_roomiest_rejects_unsupported_tp_and_guards_sku_gpu_count() {
    let slots = vec![
        GpuSlot {
            index: 0,
            total_vram_gb: 24.0,
            free_vram_gb: 12.0,
            in_use_by_external: false,
        },
        GpuSlot {
            index: 1,
            total_vram_gb: 24.0,
            free_vram_gb: 23.0,
            in_use_by_external: false,
        },
    ];
    let picked =
        select_free_gpus_for_tp_budget(&slots, &[1, 2], |_| 18.0).expect("picks roomiest GPU #1");
    assert_eq!(picked, vec![1]);

    let unsupported = select_free_gpus_for_tp_budget(&slots, &[8], |_| 18.0)
        .expect_err("must reject when no idle GPU count matches supported_tp");
    assert!(unsupported
        .to_string()
        .contains("supported tensor-parallel"));

    let single_gpu_local_busy = DeviceNodeDto {
        device_id: "local".to_string(),
        display_name: "RTX 4090".to_string(),
        kind: DeviceKind::Local,
        vendor: HardwareVendor::Nvidia,
        os_family: OsFamily::Linux,
        matched_sku_id: Some("nvidia-rtx-4090-24g".to_string()),
        ssh_target: None,
        reachable: true,
        error_message: None,
        runtime_warning: None,
        memory_pool_gb: 21.6,
        total_memory_gb: 24.0,
        memory_bandwidth_gbps: 1008.0,
        gpus: vec![GpuDescriptorDto {
            index: 0,
            name: "NVIDIA GeForce RTX 4090".to_string(),
            total_vram_gb: 24.0,
            free_vram_gb: 21.6,
            in_use_by_external: true,
            gpu_uuid: None,
            driver_version: None,
        }],
        engines: Vec::new(),
    };
    let models = discover_models_for_device(&single_gpu_local_busy, &[]);
    assert!(models.iter().any(|m| m.fit_status != FitStatus::NoFit));

    let mut unreachable_ssh = single_gpu_local_busy.clone();
    unreachable_ssh.kind = DeviceKind::Ssh;
    unreachable_ssh.reachable = false;
    assert!(discover_models_for_device(&unreachable_ssh, &[]).is_empty());

    let two_a100_ssh = DeviceNodeDto {
        device_id: "ssh-1".to_string(),
        display_name: "2x A100".to_string(),
        kind: DeviceKind::Ssh,
        vendor: HardwareVendor::Nvidia,
        os_family: OsFamily::Linux,
        matched_sku_id: Some("nvidia-a100-sxm4-80g".to_string()),
        ssh_target: Some("gpu@host".to_string()),
        reachable: true,
        error_message: None,
        runtime_warning: None,
        memory_pool_gb: 140.0,
        total_memory_gb: 160.0,
        memory_bandwidth_gbps: 4078.0,
        gpus: vec![
            GpuDescriptorDto {
                index: 0,
                name: "NVIDIA A100-SXM4-80GB".to_string(),
                total_vram_gb: 80.0,
                free_vram_gb: 78.0,
                in_use_by_external: false,
                gpu_uuid: None,
                driver_version: None,
            },
            GpuDescriptorDto {
                index: 1,
                name: "NVIDIA A100-SXM4-80GB".to_string(),
                total_vram_gb: 80.0,
                free_vram_gb: 78.0,
                in_use_by_external: false,
                gpu_uuid: None,
                driver_version: None,
            },
        ],
        engines: Vec::new(),
    };
    let a100_models = discover_models_for_device(&two_a100_ssh, &[]);
    let qwen_coder = a100_models
        .iter()
        .find(|m| m.model_id == "qwen3-coder-30b-a3b")
        .expect("qwen3 coder");
    assert!(
        !qwen_coder.has_verified_benchmark,
        "4-GPU benchmark/SKU must not apply to a 2-GPU A100 node"
    );
}

#[test]
fn source_id_truncation_hashes_and_ollama_latest_normalizes() {
    let a = SourceId::from_parts(
        LocalEngine::LlamaCpp,
        "local",
        "very-long-model-repository-name-with-same-sixty-character-prefix-variant-alpha",
    );
    let b = SourceId::from_parts(
        LocalEngine::LlamaCpp,
        "local",
        "very-long-model-repository-name-with-same-sixty-character-prefix-variant-beta",
    );
    assert_ne!(a, b);
    assert!(SourceId::parse(a.as_str()).is_ok());

    assert!(ollama_tag_matches("qwen3:latest", "qwen3"));
    assert!(ollama_tag_matches("QWEN3", "qwen3:latest"));
    assert!(!ollama_tag_matches("qwen3:8b", "qwen3:14b"));

    let payload = build_local_provider_payload(
        &AppType::Codex,
        &sample_service(
            LocalEngine::LlamaCpp,
            "http://127.0.0.1:48100",
            "qwen3",
            65_536,
        ),
        ContextTokens::K64,
    )
    .expect("codex payload");
    let cfg = payload.0["config"].as_str().expect("toml config");
    assert!(cfg.contains("web_search = \"disabled\""));
}

#[test]
#[serial_test::serial]
fn corrupt_state_json_is_quarantined_and_never_silently_overwritten() {
    let _home = TempUserHome::new();
    let local_dir = crate::config::get_app_config_dir().join("local");
    std::fs::create_dir_all(&local_dir).expect("mkdir local");

    let services_path = local_dir.join("services.json");
    std::fs::write(&services_path, "{corrupt json").expect("write corrupt services");
    let err =
        update_persisted_services(|_| Ok(())).expect_err("must fail on corrupt services.json");
    assert!(err.to_string().contains("Corrupt local services"));
    let backups: Vec<_> = std::fs::read_dir(&local_dir)
        .expect("readdir")
        .filter_map(|e| e.ok())
        .filter(|e| {
            e.file_name()
                .to_string_lossy()
                .starts_with("services.json.corrupt.")
        })
        .collect();
    assert_eq!(backups.len(), 1);

    let nodes_path = local_dir.join("nodes.json");
    std::fs::write(&nodes_path, "{corrupt nodes").expect("write corrupt nodes");
    let err = update_nodes_state(|_| Ok(())).expect_err("must fail on corrupt nodes.json");
    assert!(err.to_string().contains("Corrupt local nodes"));
    let _ = load_nodes_state();
}

#[test]
fn in_process_tar_and_zip_reject_symlinks_and_extract_regular_files() {
    use flate2::write::GzEncoder;
    use flate2::Compression;

    let tmp = tempfile::tempdir().expect("tempdir");
    let good_tar = tmp.path().join("good.tar.gz");
    {
        let file = std::fs::File::create(&good_tar).expect("create good tar");
        let enc = GzEncoder::new(file, Compression::default());
        let mut builder = tar::Builder::new(enc);
        let content = b"hello llama";
        let mut header = tar::Header::new_gnu();
        header.set_size(content.len() as u64);
        header.set_mode(0o755);
        header.set_cksum();
        builder
            .append_data(&mut header, "bin/llama-server", &content[..])
            .expect("append file");
        builder
            .into_inner()
            .expect("finish tar")
            .finish()
            .expect("finish gz");
    }
    let out_dir = tmp.path().join("out_good");
    extract_tar_gz_archive_blocking(&good_tar, &out_dir).expect("safe tar extracts");
    assert_eq!(
        std::fs::read(out_dir.join("bin/llama-server")).expect("read extracted"),
        b"hello llama"
    );

    let sym_tar = tmp.path().join("sym.tar.gz");
    {
        let file = std::fs::File::create(&sym_tar).expect("create sym tar");
        let enc = GzEncoder::new(file, Compression::default());
        let mut builder = tar::Builder::new(enc);
        let mut header = tar::Header::new_gnu();
        header.set_entry_type(tar::EntryType::Symlink);
        header.set_size(0);
        header.set_mode(0o777);
        builder
            .append_link(&mut header, "evil_link", "/etc/passwd")
            .expect("append symlink");
        builder
            .into_inner()
            .expect("finish tar")
            .finish()
            .expect("finish gz");
    }
    let err = extract_tar_gz_archive_blocking(&sym_tar, &tmp.path().join("out_sym"))
        .expect_err("symlink tar must fail");
    assert!(err.to_string().contains("link entry"));

    let sym_zip = tmp.path().join("sym.zip");
    {
        let file = std::fs::File::create(&sym_zip).expect("create sym zip");
        let mut zw = zip::ZipWriter::new(file);
        let opts = zip::write::SimpleFileOptions::default().unix_permissions(0o120777);
        zw.add_symlink("evil_zip_link", "/etc/passwd", opts)
            .expect("add zip symlink");
        zw.finish().expect("finish zip");
    }
    let err = extract_zip_archive(&sym_zip, &tmp.path().join("out_zip"))
        .expect_err("symlink zip must fail");
    assert!(err.to_string().contains("symlink"));
}

#[tokio::test]
#[serial_test::serial]
async fn opencode_previous_default_model_restores_on_unbind() {
    let _home = TempUserHome::new();
    crate::opencode_config::set_default_model("openai/gpt-5").expect("seed default model");
    let state = make_test_state();
    let svc = sample_service(
        LocalEngine::LlamaCpp,
        "http://127.0.0.1:48100",
        "qwen3-coder",
        65_536,
    );

    let (bindings, warnings) = apply_bindings_for_service(&state, &svc, &[BindableAppId::Opencode])
        .await
        .expect("bind opencode");
    assert!(warnings.is_empty());
    assert_eq!(bindings.len(), 1);
    let local_def = crate::opencode_config::get_default_model().expect("get local default");
    assert!(local_def
        .as_deref()
        .is_some_and(|m| m.starts_with(&format!("{}/", bindings[0].provider_id))));

    let unbind_warnings = unbind_and_cleanup_source(&state, &svc.source_id, true)
        .await
        .expect("unbind opencode");
    assert!(unbind_warnings.is_empty());
    assert_eq!(
        crate::opencode_config::get_default_model().expect("restored default"),
        Some("openai/gpt-5".to_string())
    );
}
