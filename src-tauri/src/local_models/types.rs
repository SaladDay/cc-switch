use serde::{Deserialize, Serialize};

use crate::app_config::AppType;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum DeviceKind {
    Local,
    Ssh,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum HardwareVendor {
    Apple,
    Nvidia,
    Amd,
    Intel,
    Cpu,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum OsFamily {
    Macos,
    Linux,
    Windows,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum FitStatus {
    Fit,
    Tight,
    NoFit,
}

impl FitStatus {
    pub const fn sort_rank(self) -> u8 {
        match self {
            Self::Fit => 0,
            Self::Tight => 1,
            Self::NoFit => 2,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LocalEngine {
    Ollama,
    Mlx,
    LlamaCpp,
    LmStudio,
    Vllm,
    Sglang,
}

impl LocalEngine {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Ollama => "ollama",
            Self::Mlx => "mlx",
            Self::LlamaCpp => "llama_cpp",
            Self::LmStudio => "lm_studio",
            Self::Vllm => "vllm",
            Self::Sglang => "sglang",
        }
    }

    pub fn from_str_opt(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "ollama" => Some(Self::Ollama),
            "mlx" => Some(Self::Mlx),
            "llama_cpp" | "llamacpp" | "llama.cpp" => Some(Self::LlamaCpp),
            "lm_studio" | "lmstudio" => Some(Self::LmStudio),
            "vllm" => Some(Self::Vllm),
            "sglang" => Some(Self::Sglang),
            _ => None,
        }
    }

    pub const fn supports_anthropic(self) -> bool {
        matches!(self, Self::Ollama | Self::LlamaCpp | Self::Sglang)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum ServiceStatus {
    Running,
    Stopped,
    External,
    TunnelDisconnected,
    Error,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum DeployStage {
    Preparing,
    InstallingEngine,
    Downloading,
    Configuring,
    Starting,
    Verifying,
    Ready,
    Failed,
    Cancelled,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum BindableAppId {
    Claude,
    Codex,
    Opencode,
    Gemini,
}

impl BindableAppId {
    pub const fn to_app_type(self) -> AppType {
        match self {
            Self::Claude => AppType::Claude,
            Self::Codex => AppType::Codex,
            Self::Opencode => AppType::OpenCode,
            Self::Gemini => AppType::Gemini,
        }
    }

    pub fn from_app_str(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "claude" => Some(Self::Claude),
            "codex" => Some(Self::Codex),
            "opencode" => Some(Self::Opencode),
            "gemini" => Some(Self::Gemini),
            _ => None,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Claude => "claude",
            Self::Codex => "codex",
            Self::Opencode => "opencode",
            Self::Gemini => "gemini",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LocalModelsOverview {
    pub active_device_id: String,
    pub devices: Vec<DeviceNodeDto>,
    pub discover_models: Vec<DiscoverModelDto>,
    pub services: Vec<LocalServiceDto>,
    #[serde(default)]
    pub active_deploys: Vec<DeployProgressEvent>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GpuDescriptorDto {
    pub index: u32,
    pub name: String,
    pub total_vram_gb: f64,
    pub free_vram_gb: f64,
    #[serde(default)]
    pub in_use_by_external: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_uuid: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub driver_version: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EngineAvailabilityDto {
    pub engine: LocalEngine,
    pub installed: bool,
    pub running: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub version: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub executable_path: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DeviceNodeDto {
    pub device_id: String,
    pub display_name: String,
    pub kind: DeviceKind,
    pub vendor: HardwareVendor,
    pub os_family: OsFamily,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub matched_sku_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ssh_target: Option<String>,
    pub reachable: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error_message: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub runtime_warning: Option<String>,
    pub memory_pool_gb: f64,
    pub total_memory_gb: f64,
    pub memory_bandwidth_gbps: f64,
    pub gpus: Vec<GpuDescriptorDto>,
    pub engines: Vec<EngineAvailabilityDto>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelInstallOptionDto {
    pub recipe_id: String,
    pub engine: LocalEngine,
    pub quant: String,
    pub weight_gb: f64,
    pub artifact_repo: String,
    pub artifact_source: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub file_pattern: Option<String>,
    pub engine_installed: bool,
    pub recommended: bool,
    pub fit_status: FitStatus,
    pub safe_context_tokens: u32,
    pub est_decode_tok_s: f64,
    #[serde(default)]
    pub est_vram_gb_at_64k: f64,
    pub kv_dtype: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DiscoverModelDto {
    pub model_id: String,
    pub display_name: String,
    pub family: String,
    pub license: String,
    pub total_params_b: f64,
    pub active_params_b: f64,
    pub coding_score: f64,
    pub benchmark_name: String,
    pub native_max_tokens: u32,
    pub supports_1m_context: bool,
    pub tool_call: bool,
    pub reasoning: bool,
    pub tags: Vec<String>,
    pub fit_status: FitStatus,
    pub recommended_engine: LocalEngine,
    pub recommended_recipe_id: String,
    pub safe_auto_context_tokens: u32,
    pub est_decode_tok_s: f64,
    pub est_vram_gb_at_64k: f64,
    pub is_pareto: bool,
    pub is_sweet_spot: bool,
    pub is_featured: bool,
    pub has_verified_benchmark: bool,
    pub is_installed: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub installed_source_id: Option<String>,
    pub install_options: Vec<ModelInstallOptionDto>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct ActiveBindingDto {
    pub app_type: BindableAppId,
    pub provider_id: String,
    pub is_current: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LocalServiceDto {
    pub source_id: String,
    pub device_id: String,
    pub display_name: String,
    pub served_name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model_id: Option<String>,
    pub engine: LocalEngine,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub engine_version: Option<String>,
    pub status: ServiceStatus,
    pub endpoint_url: String,
    pub effective_context: u32,
    pub needs_context_upgrade: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub measured_tok_s: Option<f64>,
    pub weight_gb: f64,
    pub managed: bool,
    pub keep_alive: bool,
    pub removable: bool,
    pub supports_anthropic: bool,
    #[serde(default)]
    pub is_remote: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ssh_target: Option<String>,
    #[serde(default)]
    pub gpu_indices: Vec<u32>,
    pub bound_tools: Vec<ActiveBindingDto>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DeployRequest {
    pub device_id: String,
    pub model_id: String,
    pub recipe_id: String,
    #[serde(default)]
    pub bind_tools: Vec<BindableAppId>,
    #[serde(default)]
    pub keep_alive: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DeployStartResponse {
    pub job_id: String,
    pub source_id: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DeployProgressEvent {
    pub job_id: String,
    pub model_id: String,
    pub recipe_id: String,
    pub engine: LocalEngine,
    pub source_id: String,
    pub stage: DeployStage,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub progress_pct: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub bound_tools: Vec<BindableAppId>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LocalServiceTestResult {
    pub ok: bool,
    pub latency_ms: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reply_preview: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BindToolsRequest {
    pub source_id: String,
    pub target_apps: Vec<BindableAppId>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BindToolsResult {
    pub source_id: String,
    pub upgraded_context: bool,
    pub effective_source_id: String,
    pub bound_tools: Vec<ActiveBindingDto>,
    pub warnings: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct UpgradeContextResult {
    pub old_source_id: String,
    pub new_source_id: String,
    pub new_served_name: String,
    pub effective_context: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SshScanRequest {
    pub target: String,
    #[serde(default)]
    pub display_name: Option<String>,
    #[serde(default)]
    pub cache_dir: Option<String>,
    #[serde(default)]
    pub registry_mirror: Option<String>,
    #[serde(default)]
    pub hf_endpoint: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SshScanResult {
    pub device: DeviceNodeDto,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RemoveServiceRequest {
    pub source_id: String,
    #[serde(default)]
    pub delete_weights: bool,
}
