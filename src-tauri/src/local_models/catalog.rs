use serde::{Deserialize, Deserializer};
use std::collections::{HashMap, HashSet};
use std::num::NonZeroU8;
use std::sync::LazyLock;

use super::domain::{
    calc_vram_budget_from_gpus, compute_pareto_frontier_ids, compute_safe_auto_context,
    estimate_vram, select_free_gpus_for_tp_budget, usable_gpu_vram_gb, ContextTokens,
    EngineRuntimeClass, GpuSlot, KvArch, KvDtype, GIB_BYTES,
};
use super::types::{
    DeviceKind, DeviceNodeDto, DiscoverModelDto, FitStatus, HardwareVendor, LocalEngine,
    LocalServiceDto, ModelInstallOptionDto,
};

const CATALOG_JSON: &str = include_str!("../../resources/local_models_catalog.v1.json");

pub static CATALOG: LazyLock<Catalog> = LazyLock::new(|| {
    serde_json::from_str::<Catalog>(CATALOG_JSON)
        .unwrap_or_else(|e| panic!("failed to parse embedded local_models_catalog.v1.json: {e}"))
});

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CatalogStatus {
    #[default]
    Active,
    #[serde(other)]
    Inactive,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CatalogAttentionType {
    Mla,
    SlidingHybrid,
    LinearHybrid,
    #[serde(other)]
    Gqa,
}

fn deserialize_catalog_fit_level<'de, D>(deserializer: D) -> Result<FitStatus, D::Error>
where
    D: Deserializer<'de>,
{
    let raw = String::deserialize(deserializer)?;
    Ok(match raw.trim().to_ascii_lowercase().as_str() {
        "comfortable" | "fit" => FitStatus::Fit,
        "tight" => FitStatus::Tight,
        _ => FitStatus::NoFit,
    })
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Catalog {
    #[cfg(test)]
    pub stats: CatalogStats,
    pub models: HashMap<String, CatalogModel>,
    pub recipes: HashMap<String, CatalogRecipe>,
    #[serde(default)]
    pub benchmarks: Vec<CatalogBenchmark>,
    #[serde(default)]
    pub sku_recommendations: HashMap<String, CatalogSkuRecommendation>,
}

#[cfg(test)]
#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CatalogStats {
    pub model_count: usize,
    #[serde(default)]
    pub recipe_count: usize,
    #[serde(default)]
    pub benchmark_count: usize,
    #[serde(default, rename = "modelsSupporting1MContext")]
    pub models_supporting_1m_context: usize,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CatalogModel {
    pub model_id: String,
    pub display_name: String,
    pub family: String,
    pub hf_repo_id: String,
    pub license: String,
    pub architecture: CatalogArchitecture,
    pub context: CatalogContext,
    pub kv_cache: CatalogKvCache,
    pub evals: CatalogEvals,
    pub capabilities: CatalogCapabilities,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub status: CatalogStatus,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CatalogArchitecture {
    pub total_params_billions: f64,
    pub active_params_billions: f64,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CatalogContext {
    pub native_max_tokens: u32,
    pub extended_max_tokens: Option<u32>,
    #[serde(default)]
    pub extension_method: String,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CatalogKvCache {
    pub attention_type: CatalogAttentionType,
    pub global_bytes_per_tok_fp16: u64,
    #[serde(default)]
    pub local_bytes_per_tok_fp16: u64,
    #[serde(default)]
    pub sliding_window_tokens: u32,
    #[serde(default)]
    pub fixed_state_bytes: u64,
    #[serde(default)]
    pub num_kv_heads: u32,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CatalogEvals {
    pub coding_score: f64,
    pub benchmark_name: String,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CatalogCapabilities {
    #[serde(default)]
    pub tool_call: bool,
    #[serde(default)]
    pub reasoning: bool,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CatalogLaunchTemplate {
    #[serde(default)]
    pub docker_image: Option<String>,
    #[serde(default)]
    pub tool_call_parser: Option<String>,
    #[serde(default)]
    pub reasoning_parser: Option<String>,
    #[serde(default)]
    pub extra_args: Vec<String>,
    #[serde(default)]
    pub supported_tp_degrees: Vec<u32>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CatalogRecipe {
    pub recipe_id: String,
    pub model_id: String,
    pub engine: LocalEngine,
    pub quant: String,
    pub weight_bytes_per_param: f64,
    pub artifact: CatalogArtifact,
    pub context_policy: CatalogContextPolicy,
    #[serde(default)]
    pub launch_template: Option<CatalogLaunchTemplate>,
    #[serde(default)]
    pub status: CatalogStatus,
}

fn default_one_u32() -> u32 {
    1
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CatalogArtifact {
    pub source: String,
    pub repo: String,
    pub weight_gb: f64,
    #[serde(default)]
    pub download_gb: Option<f64>,
    #[serde(default)]
    pub file_pattern: Option<String>,
}

impl CatalogArtifact {
    pub fn disk_download_gb(&self) -> f64 {
        self.download_gb.unwrap_or(self.weight_gb)
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CatalogContextPolicy {
    pub min_tokens: u32,
    pub default_auto_cap_tokens: u32,
    #[serde(default)]
    pub preferred_kv_dtypes: Vec<String>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CatalogBenchmark {
    pub model_id: String,
    pub sku_id: String,
    #[serde(default = "default_one_u32")]
    pub gpu_count: u32,
    pub recipe_id: String,
    pub median_decode_tok_s: f64,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CatalogSkuRecommendation {
    #[serde(default = "default_one_u32")]
    pub gpu_count: u32,
    pub fit_models: Vec<CatalogSkuFitModel>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CatalogSkuFitModel {
    pub model_id: String,
    pub recommended_recipe_id: String,
    #[serde(deserialize_with = "deserialize_catalog_fit_level")]
    pub fit_level: FitStatus,
    pub safe_auto_context_tokens: u32,
    pub total_gb_at_64k: f64,
    pub est_decode_tok_s: f64,
    pub has_verified_benchmark: bool,
}

impl CatalogModel {
    pub fn max_context_tokens(&self) -> u32 {
        self.context
            .extended_max_tokens
            .unwrap_or(self.context.native_max_tokens)
            .max(self.context.native_max_tokens)
    }

    pub fn supports_1m_context(&self) -> bool {
        self.max_context_tokens() >= 1_000_000
    }

    pub fn kv_arch(&self) -> KvArch {
        let g = self.kv_cache.global_bytes_per_tok_fp16;
        let heads = self.kv_cache.num_kv_heads.max(1);
        match self.kv_cache.attention_type {
            CatalogAttentionType::Mla => KvArch::Mla {
                global_bytes_per_tok_fp16: g,
            },
            CatalogAttentionType::SlidingHybrid => KvArch::SlidingHybrid {
                n_kv_heads: heads,
                global_bytes_per_tok_fp16: g,
                local_bytes_per_tok_fp16: self.kv_cache.local_bytes_per_tok_fp16,
                sliding_window_tokens: self.kv_cache.sliding_window_tokens,
            },
            CatalogAttentionType::LinearHybrid => KvArch::LinearHybrid {
                n_kv_heads: heads,
                global_bytes_per_tok_fp16: g,
                fixed_state_bytes: self.kv_cache.fixed_state_bytes,
            },
            CatalogAttentionType::Gqa => KvArch::Gqa {
                n_kv_heads: heads,
                global_bytes_per_tok_fp16: g,
            },
        }
    }
}

pub fn find_recipe(model_id: &str, recipe_id: &str) -> Option<&'static CatalogRecipe> {
    let direct_key = format!("{model_id}/{recipe_id}");
    CATALOG.recipes.get(&direct_key).or_else(|| {
        CATALOG
            .recipes
            .values()
            .find(|r| r.model_id == model_id && r.recipe_id == recipe_id)
    })
}

pub fn match_catalog_model_id_by_served_name(served_name: &str) -> Option<String> {
    let normalized = served_name
        .trim()
        .to_ascii_lowercase()
        .trim_end_matches("-64k")
        .trim_end_matches("-128k")
        .trim_end_matches("-256k")
        .trim_end_matches("-1m")
        .to_string();

    for recipe in CATALOG.recipes.values() {
        let repo_lower = recipe.artifact.repo.to_ascii_lowercase();
        let repo_tail = repo_lower.rsplit('/').next().unwrap_or(&repo_lower);
        if normalized == repo_lower || normalized == repo_tail {
            return Some(recipe.model_id.clone());
        }
    }

    for model in CATALOG.models.values() {
        let id_lower = model.model_id.to_ascii_lowercase();
        let display_lower = model.display_name.to_ascii_lowercase();
        let repo_lower = model.hf_repo_id.to_ascii_lowercase();
        if normalized.contains(&id_lower)
            || normalized.contains(&display_lower)
            || normalized == repo_lower
        {
            return Some(model.model_id.clone());
        }
    }

    None
}

const fn engine_compatible_with_device(engine: LocalEngine, device: &DeviceNodeDto) -> bool {
    match device.kind {
        DeviceKind::Local => match device.vendor {
            HardwareVendor::Apple => matches!(
                engine,
                LocalEngine::LlamaCpp
                    | LocalEngine::Ollama
                    | LocalEngine::Mlx
                    | LocalEngine::LmStudio
            ),
            HardwareVendor::Nvidia
            | HardwareVendor::Amd
            | HardwareVendor::Intel
            | HardwareVendor::Cpu => matches!(
                engine,
                LocalEngine::LlamaCpp | LocalEngine::Ollama | LocalEngine::LmStudio
            ),
        },
        DeviceKind::Ssh => match device.vendor {
            HardwareVendor::Nvidia => matches!(engine, LocalEngine::Sglang | LocalEngine::Vllm),
            HardwareVendor::Apple
            | HardwareVendor::Amd
            | HardwareVendor::Intel
            | HardwareVendor::Cpu => false,
        },
    }
}

const fn engine_priority_rank(engine: LocalEngine, kind: DeviceKind) -> u8 {
    match kind {
        DeviceKind::Local => match engine {
            LocalEngine::LlamaCpp => 0,
            LocalEngine::Ollama => 1,
            LocalEngine::Mlx => 2,
            LocalEngine::LmStudio => 3,
            LocalEngine::Vllm => 4,
            LocalEngine::Sglang => 5,
        },
        DeviceKind::Ssh => match engine {
            LocalEngine::Sglang => 0,
            LocalEngine::Vllm => 1,
            LocalEngine::Ollama => 2,
            LocalEngine::LlamaCpp => 3,
            LocalEngine::Mlx => 4,
            LocalEngine::LmStudio => 5,
        },
    }
}

fn gpus_are_homogeneous(device: &DeviceNodeDto) -> bool {
    let Some(first) = device.gpus.first() else {
        return true;
    };
    device.gpus.iter().all(|g| {
        g.name.eq_ignore_ascii_case(&first.name)
            && (g.total_vram_gb - first.total_vram_gb).abs() <= 2.0
    })
}

fn sku_matches_device(sku_gpu_count: u32, device: &DeviceNodeDto) -> bool {
    if !gpus_are_homogeneous(device) {
        return false;
    }
    if device.vendor == HardwareVendor::Apple || device.gpus.is_empty() {
        return sku_gpu_count <= 1;
    }
    device.gpus.len() == sku_gpu_count as usize
}

fn estimate_decode_tok_s(
    model: &CatalogModel,
    recipe: &CatalogRecipe,
    device: &DeviceNodeDto,
) -> f64 {
    if let Some(sku_id) = &device.matched_sku_id {
        if let Some(bench) = CATALOG.benchmarks.iter().find(|b| {
            b.model_id == model.model_id
                && &b.sku_id == sku_id
                && b.recipe_id == recipe.recipe_id
                && sku_matches_device(b.gpu_count, device)
        }) {
            return (bench.median_decode_tok_s * 10.0).round() / 10.0;
        }
    }

    let active_gb =
        (model.architecture.active_params_billions * recipe.weight_bytes_per_param).max(0.4);
    let bw = device.memory_bandwidth_gbps.max(40.0);
    let efficiency = match recipe.engine {
        LocalEngine::Mlx => 0.78,
        LocalEngine::Vllm | LocalEngine::Sglang => 0.74,
        LocalEngine::LlamaCpp => 0.68,
        LocalEngine::Ollama => 0.64,
        LocalEngine::LmStudio => 0.62,
    };
    let raw = (bw * efficiency) / active_gb;
    let clamped = raw.clamp(1.0, 240.0);
    (clamped * 10.0).round() / 10.0
}

const fn runtime_class_for(engine: LocalEngine, vendor: HardwareVendor) -> EngineRuntimeClass {
    match (engine, vendor) {
        (LocalEngine::Vllm | LocalEngine::Sglang, _) => EngineRuntimeClass::CudaPaged,
        (_, HardwareVendor::Apple) => EngineRuntimeClass::AppleMetalOrGguf,
        _ => EngineRuntimeClass::AppleMetalOrGguf,
    }
}

pub fn discover_models_for_device(
    device: &DeviceNodeDto,
    services: &[LocalServiceDto],
) -> Vec<DiscoverModelDto> {
    if !device.reachable {
        return Vec::new();
    }

    let gpu_slots: Vec<GpuSlot> = device
        .gpus
        .iter()
        .map(|g| GpuSlot {
            index: g.index,
            total_vram_gb: g.total_vram_gb,
            free_vram_gb: g.free_vram_gb,
            in_use_by_external: g.in_use_by_external,
        })
        .collect();

    let (budget_gb, active_gpu_count) =
        if device.vendor == HardwareVendor::Nvidia && !gpu_slots.is_empty() {
            let idle_count = gpu_slots
                .iter()
                .filter(|g| !g.in_use_by_external && g.free_vram_gb >= 1.0)
                .count();
            let raw_budget = calc_vram_budget_from_gpus(&gpu_slots);
            let eff_budget =
                if raw_budget <= 0.0 && device.kind == DeviceKind::Local && gpu_slots.len() == 1 {
                    device.memory_pool_gb.max(1.0)
                } else {
                    raw_budget
                };
            (eff_budget, idle_count.max(1))
        } else {
            (device.memory_pool_gb.max(1.0), device.gpus.len().max(1))
        };
    let budget_bytes = (budget_gb * (GIB_BYTES as f64)) as u64;
    let tp = NonZeroU8::new(active_gpu_count.clamp(1, 8) as u8).unwrap_or(NonZeroU8::MIN);
    let installed_engines: HashSet<LocalEngine> = device
        .engines
        .iter()
        .filter(|e| e.installed)
        .map(|e| e.engine)
        .collect();

    let sku_rec_map: HashMap<&str, &CatalogSkuFitModel> = device
        .matched_sku_id
        .as_deref()
        .and_then(|sku_id| CATALOG.sku_recommendations.get(sku_id))
        .filter(|rec| sku_matches_device(rec.gpu_count, device))
        .map(|rec| {
            rec.fit_models
                .iter()
                .map(|m| (m.model_id.as_str(), m))
                .collect()
        })
        .unwrap_or_default();

    let installed_by_model: HashMap<&str, &LocalServiceDto> = services
        .iter()
        .filter(|s| s.device_id == device.device_id)
        .filter_map(|s| s.model_id.as_deref().map(|mid| (mid, s)))
        .collect();

    let mut drafts: Vec<DiscoverModelDto> = Vec::new();
    let mut pareto_inputs: Vec<(String, f64, f64, ())> = Vec::new();

    let mut models: Vec<&CatalogModel> = CATALOG
        .models
        .values()
        .filter(|m| m.status == CatalogStatus::Active)
        .collect();
    models.sort_by(|a, b| {
        b.evals
            .coding_score
            .partial_cmp(&a.evals.coding_score)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.model_id.cmp(&b.model_id))
    });

    for model in models {
        let recipes: Vec<&CatalogRecipe> = CATALOG
            .recipes
            .values()
            .filter(|r| {
                r.status == CatalogStatus::Active
                    && r.model_id == model.model_id
                    && engine_compatible_with_device(r.engine, device)
            })
            .collect();
        if recipes.is_empty() {
            continue;
        }

        let kv_arch = model.kv_arch();
        let max_ctx = model.max_context_tokens();

        let mut options: Vec<ModelInstallOptionDto> = recipes
            .iter()
            .map(|recipe| {
                let kv_dtype = recipe
                    .context_policy
                    .preferred_kv_dtypes
                    .first()
                    .map(|s| KvDtype::from_str_loose(s))
                    .unwrap_or(KvDtype::Q8);
                let weight_bytes = (recipe.artifact.weight_gb * (GIB_BYTES as f64)).round() as u64;
                let rc = runtime_class_for(recipe.engine, device.vendor);
                let (fit_status, safe_ctx, est_vram_gb_at_64k) = if device.kind == DeviceKind::Ssh
                    && device.vendor == HardwareVendor::Nvidia
                    && !gpu_slots.is_empty()
                {
                    let supported_tp = recipe
                        .launch_template
                        .as_ref()
                        .map(|lt| lt.supported_tp_degrees.as_slice())
                        .unwrap_or(&[]);
                    let required_gb_for = |tp_val: NonZeroU8, ctx: ContextTokens| {
                        let est = estimate_vram(
                            &super::domain::VramBudgetParams {
                                weight_bytes,
                                kv_arch,
                                kv: kv_dtype,
                                tp: tp_val,
                                runtime_class: rc,
                                budget_bytes: u64::MAX,
                            },
                            ctx,
                            1,
                        );
                        ((est.total_bytes as f64 / GIB_BYTES as f64) * 10.0).ceil() / 10.0
                    };
                    let cap = max_ctx
                        .min(
                            recipe
                                .context_policy
                                .default_auto_cap_tokens
                                .max(ContextTokens::K64.get()),
                        )
                        .max(ContextTokens::K64.get());
                    let mut best_safe: Option<ContextTokens> = None;
                    for ctx_candidate in [
                        ContextTokens::M1,
                        ContextTokens::K256,
                        ContextTokens::K128,
                        ContextTokens::K64,
                    ] {
                        if ctx_candidate.get() > cap {
                            continue;
                        }
                        if select_free_gpus_for_tp_budget(&gpu_slots, supported_tp, |tp_val| {
                            required_gb_for(tp_val, ctx_candidate)
                        })
                        .is_ok()
                        {
                            best_safe = Some(ctx_candidate);
                            break;
                        }
                    }

                    let picked_64k =
                        select_free_gpus_for_tp_budget(&gpu_slots, supported_tp, |tp_val| {
                            required_gb_for(tp_val, ContextTokens::K64)
                        })
                        .ok();
                    if let Some(picked_indices) = picked_64k {
                        let picked_tp = NonZeroU8::new(picked_indices.len().clamp(1, 8) as u8)
                            .unwrap_or(NonZeroU8::MIN);
                        let picked_budget_gb: f64 = picked_indices
                            .iter()
                            .filter_map(|idx| gpu_slots.iter().find(|g| g.index == *idx))
                            .map(usable_gpu_vram_gb)
                            .sum();
                        let picked_budget_bytes =
                            ((picked_budget_gb * (GIB_BYTES as f64)).round() as u64).max(1);
                        let est = estimate_vram(
                            &super::domain::VramBudgetParams {
                                weight_bytes,
                                kv_arch,
                                kv: kv_dtype,
                                tp: picked_tp,
                                runtime_class: rc,
                                budget_bytes: picked_budget_bytes,
                            },
                            ContextTokens::K64,
                            1,
                        );
                        let est_gb =
                            ((est.total_bytes as f64) / (GIB_BYTES as f64) * 10.0).round() / 10.0;
                        let fit = if best_safe.is_some() {
                            if est.utilization_pct <= 78.0 {
                                FitStatus::Fit
                            } else {
                                FitStatus::Tight
                            }
                        } else {
                            FitStatus::Tight
                        };
                        (fit, best_safe, est_gb)
                    } else {
                        let preview_tp = supported_tp
                            .iter()
                            .copied()
                            .filter(|&d| (d as usize) <= gpu_slots.len())
                            .max()
                            .and_then(|d| u8::try_from(d).ok())
                            .and_then(NonZeroU8::new)
                            .unwrap_or(tp);
                        let est = estimate_vram(
                            &super::domain::VramBudgetParams {
                                weight_bytes,
                                kv_arch,
                                kv: kv_dtype,
                                tp: preview_tp,
                                runtime_class: rc,
                                budget_bytes,
                            },
                            ContextTokens::K64,
                            1,
                        );
                        let est_gb =
                            ((est.total_bytes as f64) / (GIB_BYTES as f64) * 10.0).round() / 10.0;
                        (FitStatus::NoFit, None, est_gb)
                    }
                } else {
                    let vram_params = super::domain::VramBudgetParams {
                        weight_bytes,
                        kv_arch,
                        kv: kv_dtype,
                        tp,
                        runtime_class: rc,
                        budget_bytes,
                    };
                    let safe_ctx = compute_safe_auto_context(
                        &vram_params,
                        max_ctx,
                        recipe
                            .context_policy
                            .default_auto_cap_tokens
                            .max(ContextTokens::K64.get()),
                    );
                    let est = estimate_vram(&vram_params, ContextTokens::K64, 1);
                    let est_vram_gb_at_64k =
                        ((est.total_bytes as f64) / (GIB_BYTES as f64) * 10.0).round() / 10.0;
                    let fit_status = if safe_ctx.is_some() {
                        if est.utilization_pct <= 78.0 {
                            FitStatus::Fit
                        } else {
                            FitStatus::Tight
                        }
                    } else if est.total_bytes <= budget_bytes {
                        FitStatus::Tight
                    } else {
                        FitStatus::NoFit
                    };
                    (fit_status, safe_ctx, est_vram_gb_at_64k)
                };

                let engine_installed = installed_engines.contains(&recipe.engine);
                let speed = estimate_decode_tok_s(model, recipe, device);

                ModelInstallOptionDto {
                    recipe_id: recipe.recipe_id.clone(),
                    engine: recipe.engine,
                    quant: recipe.quant.clone(),
                    weight_gb: recipe.artifact.weight_gb,
                    artifact_repo: recipe.artifact.repo.clone(),
                    artifact_source: recipe.artifact.source.clone(),
                    file_pattern: recipe.artifact.file_pattern.clone(),
                    engine_installed,
                    recommended: false,
                    fit_status,
                    safe_context_tokens: safe_ctx
                        .map(|c| c.get())
                        .unwrap_or(ContextTokens::K64.get()),
                    est_decode_tok_s: speed,
                    est_vram_gb_at_64k,
                    kv_dtype: kv_dtype.as_str().to_string(),
                }
            })
            .collect();

        let is_auto_or_installed = |o: &ModelInstallOptionDto| {
            device.kind == DeviceKind::Ssh
                || o.engine == LocalEngine::LlamaCpp
                || o.engine_installed
        };
        options.sort_by(|a, b| {
            (a.fit_status == FitStatus::NoFit)
                .cmp(&(b.fit_status == FitStatus::NoFit))
                .then_with(|| is_auto_or_installed(b).cmp(&is_auto_or_installed(a)))
                .then_with(|| a.fit_status.sort_rank().cmp(&b.fit_status.sort_rank()))
                .then_with(|| b.engine_installed.cmp(&a.engine_installed))
                .then_with(|| {
                    engine_priority_rank(a.engine, device.kind)
                        .cmp(&engine_priority_rank(b.engine, device.kind))
                })
                .then_with(|| {
                    b.est_decode_tok_s
                        .partial_cmp(&a.est_decode_tok_s)
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
        });

        let sku_rec = sku_rec_map.get(model.model_id.as_str()).copied();
        if let Some(rec) = sku_rec {
            if let Some(idx) = options.iter().position(|o| {
                o.recipe_id == rec.recommended_recipe_id
                    && o.fit_status != FitStatus::NoFit
                    && is_auto_or_installed(o)
            }) {
                let chosen = options.remove(idx);
                options.insert(0, chosen);
            }
        }
        if let Some(first) = options.first_mut() {
            first.recommended = true;
        }

        let best = &options[0];
        let matched_sku_rec = sku_rec.filter(|rec| best.recipe_id == rec.recommended_recipe_id);
        let fit_status = if let Some(rec) = matched_sku_rec {
            match (best.fit_status, rec.fit_level) {
                (FitStatus::NoFit, _) => FitStatus::NoFit,
                (_, FitStatus::Fit | FitStatus::Tight) => rec.fit_level,
                (_, FitStatus::NoFit) => best.fit_status,
            }
        } else {
            best.fit_status
        };

        let est_decode = matched_sku_rec
            .map(|r| r.est_decode_tok_s)
            .unwrap_or(best.est_decode_tok_s);
        let safe_ctx = matched_sku_rec
            .map(|r| r.safe_auto_context_tokens)
            .unwrap_or(best.safe_context_tokens);
        let est_vram_64k = matched_sku_rec
            .map(|r| r.total_gb_at_64k)
            .unwrap_or(best.est_vram_gb_at_64k);
        let has_verified_benchmark = matched_sku_rec
            .map(|r| r.has_verified_benchmark)
            .unwrap_or(false);

        if fit_status != FitStatus::NoFit {
            pareto_inputs.push((
                model.model_id.clone(),
                est_decode,
                model.evals.coding_score,
                (),
            ));
        }

        let installed_svc = installed_by_model.get(model.model_id.as_str()).copied();

        drafts.push(DiscoverModelDto {
            model_id: model.model_id.clone(),
            display_name: model.display_name.clone(),
            family: model.family.clone(),
            license: model.license.clone(),
            total_params_b: model.architecture.total_params_billions,
            active_params_b: model.architecture.active_params_billions,
            coding_score: model.evals.coding_score,
            benchmark_name: model.evals.benchmark_name.clone(),
            native_max_tokens: model.max_context_tokens(),
            supports_1m_context: model.supports_1m_context(),
            tool_call: model.capabilities.tool_call,
            reasoning: model.capabilities.reasoning,
            tags: model.tags.clone(),
            fit_status,
            recommended_engine: best.engine,
            recommended_recipe_id: best.recipe_id.clone(),
            safe_auto_context_tokens: safe_ctx,
            est_decode_tok_s: est_decode,
            est_vram_gb_at_64k: est_vram_64k,
            is_pareto: false,
            is_sweet_spot: false,
            is_featured: false,
            has_verified_benchmark,
            is_installed: installed_svc.is_some(),
            installed_source_id: installed_svc.map(|s| s.source_id.clone()),
            install_options: options,
        });
    }

    let pareto_ids = compute_pareto_frontier_ids(&pareto_inputs);
    for item in &mut drafts {
        let in_pareto = pareto_ids.contains(&item.model_id);
        item.is_pareto = in_pareto;
        item.is_featured = in_pareto;
    }

    let mut frontier_indices: Vec<usize> = drafts
        .iter()
        .enumerate()
        .filter(|(_, d)| d.is_pareto && d.fit_status != FitStatus::NoFit)
        .map(|(idx, _)| idx)
        .collect();
    frontier_indices.sort_by(|&a, &b| {
        drafts[b]
            .coding_score
            .partial_cmp(&drafts[a].coding_score)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| drafts[a].model_id.cmp(&drafts[b].model_id))
    });
    if !frontier_indices.is_empty() {
        let sweet_idx = frontier_indices[frontier_indices.len() / 2];
        drafts[sweet_idx].is_sweet_spot = true;
    } else if let Some((top_idx, _)) = drafts
        .iter()
        .enumerate()
        .find(|(_, d)| d.fit_status != FitStatus::NoFit)
    {
        drafts[top_idx].is_sweet_spot = true;
    }

    let mut featured_count = drafts.iter().filter(|d| d.is_featured).count();
    if featured_count < 4 {
        for item in &mut drafts {
            if !item.is_featured && item.fit_status != FitStatus::NoFit {
                item.is_featured = true;
                featured_count += 1;
                if featured_count >= 4 {
                    break;
                }
            }
        }
    }

    drafts.sort_by(|a, b| {
        a.fit_status
            .sort_rank()
            .cmp(&b.fit_status.sort_rank())
            .then_with(|| b.is_pareto.cmp(&a.is_pareto))
            .then_with(|| {
                b.coding_score
                    .partial_cmp(&a.coding_score)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
    });

    drafts
}
