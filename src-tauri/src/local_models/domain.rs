#![forbid(unsafe_code)]

use std::fmt;
use std::net::{Ipv4Addr, Ipv6Addr};
use std::num::{NonZeroU16, NonZeroU8};

use super::types::LocalEngine;
use crate::error::AppError;

pub const MIN_CODING_CONTEXT_TOKENS: u32 = 65_536;
pub const GIB_BYTES: u64 = 1024 * 1024 * 1024;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DomainError {
    InvalidLoopbackUrl(String),
    ContextBelowFloor { got: u32, min: u32 },
    InvalidTruncatedContext(u32),
    InvalidServedName(String),
    InvalidSourceId(String),
}

impl fmt::Display for DomainError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidLoopbackUrl(u) => write!(f, "invalid loopback URL: {u}"),
            Self::ContextBelowFloor { got, min } => {
                write!(f, "context tokens {got} below coding floor {min}")
            }
            Self::InvalidTruncatedContext(v) => write!(f, "invalid truncated context: {v}"),
            Self::InvalidServedName(s) => write!(f, "invalid served name: {s}"),
            Self::InvalidSourceId(s) => write!(f, "invalid source id: {s}"),
        }
    }
}

impl std::error::Error for DomainError {}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LoopbackIp {
    V4,
    V6,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct LoopbackUrl {
    ip: LoopbackIp,
    port: NonZeroU16,
    path_prefix: String,
}

impl LoopbackUrl {
    pub fn parse(raw: &str) -> Result<Self, DomainError> {
        let trimmed = raw.trim();
        let rest = trimmed
            .strip_prefix("http://")
            .ok_or_else(|| DomainError::InvalidLoopbackUrl(raw.to_string()))?;

        if rest.is_empty()
            || rest.contains('@')
            || rest.contains('?')
            || rest.contains('#')
            || rest.chars().any(|c| c.is_control() || c.is_whitespace())
        {
            return Err(DomainError::InvalidLoopbackUrl(raw.to_string()));
        }

        let (authority, path_raw) = match rest.find('/') {
            Some(idx) => (&rest[..idx], &rest[idx..]),
            None => (rest, ""),
        };

        let (ip, port_str) = if let Some(after_v6) = authority.strip_prefix("[::1]:") {
            if "::1".parse::<Ipv6Addr>().is_err() {
                return Err(DomainError::InvalidLoopbackUrl(raw.to_string()));
            }
            (LoopbackIp::V6, after_v6)
        } else if let Some(after_v4) = authority.strip_prefix("127.0.0.1:") {
            if "127.0.0.1".parse::<Ipv4Addr>().is_err() {
                return Err(DomainError::InvalidLoopbackUrl(raw.to_string()));
            }
            (LoopbackIp::V4, after_v4)
        } else {
            return Err(DomainError::InvalidLoopbackUrl(raw.to_string()));
        };

        if port_str.is_empty() || !port_str.bytes().all(|b| b.is_ascii_digit()) {
            return Err(DomainError::InvalidLoopbackUrl(raw.to_string()));
        }
        let port_num: u16 = port_str
            .parse()
            .map_err(|_| DomainError::InvalidLoopbackUrl(raw.to_string()))?;
        let port =
            NonZeroU16::new(port_num).ok_or_else(|| DomainError::InvalidLoopbackUrl(raw.into()))?;

        let path_prefix = path_raw.trim_end_matches('/').to_string();
        if path_prefix.contains("..") {
            return Err(DomainError::InvalidLoopbackUrl(raw.to_string()));
        }

        Ok(Self {
            ip,
            port,
            path_prefix,
        })
    }

    pub const fn port(&self) -> NonZeroU16 {
        self.port
    }

    pub fn to_url_string(&self) -> String {
        let host = match self.ip {
            LoopbackIp::V4 => "127.0.0.1",
            LoopbackIp::V6 => "[::1]",
        };
        format!("http://{host}:{}{}", self.port.get(), self.path_prefix)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ContextTokens(u32);

impl ContextTokens {
    pub const K64: Self = Self(65_536);
    pub const K128: Self = Self(131_072);
    pub const K256: Self = Self(262_144);
    pub const K512: Self = Self(524_288);
    pub const M1: Self = Self(1_048_576);
    pub const TIERS: [u32; 8] = [
        Self::K64.0,
        Self::K128.0,
        Self::K256.0,
        Self::K512.0,
        Self::M1.0,
        2_097_152,
        4_194_304,
        10_485_760,
    ];

    pub fn new(tokens: u32) -> Result<Self, DomainError> {
        if tokens < MIN_CODING_CONTEXT_TOKENS {
            return Err(DomainError::ContextBelowFloor {
                got: tokens,
                min: MIN_CODING_CONTEXT_TOKENS,
            });
        }
        Ok(Self(tokens))
    }

    pub const fn get(self) -> u32 {
        self.0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TruncatedContext(u32);

impl TruncatedContext {
    pub fn new(tokens: u32) -> Result<Self, DomainError> {
        if tokens == 0 || tokens >= MIN_CODING_CONTEXT_TOKENS {
            return Err(DomainError::InvalidTruncatedContext(tokens));
        }
        Ok(Self(tokens))
    }

    pub const fn get(self) -> u32 {
        self.0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum M1ObservedContext {
    Adequate(ContextTokens),
    Truncated(TruncatedContext),
}

impl M1ObservedContext {
    pub fn classify(tokens: u32) -> Result<Self, DomainError> {
        if tokens >= MIN_CODING_CONTEXT_TOKENS {
            Ok(Self::Adequate(ContextTokens::new(tokens)?))
        } else {
            Ok(Self::Truncated(TruncatedContext::new(tokens)?))
        }
    }

    pub const fn tokens(self) -> u32 {
        match self {
            Self::Adequate(c) => c.get(),
            Self::Truncated(t) => t.get(),
        }
    }

    pub const fn needs_upgrade(self) -> bool {
        matches!(self, Self::Truncated(_))
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ServedName(String);

impl ServedName {
    pub fn parse(raw: &str) -> Result<Self, DomainError> {
        let s = raw.trim();
        if s.len() < 2 || s.len() > 96 {
            return Err(DomainError::InvalidServedName(raw.to_string()));
        }
        if s.starts_with('!')
            || s.contains("${")
            || s.contains("{env:")
            || s.contains("{file:")
            || has_bare_env_reference(s)
        {
            return Err(DomainError::InvalidServedName(raw.to_string()));
        }
        let mut chars = s.chars();
        let first_ok = chars.next().is_some_and(|c| c.is_ascii_alphanumeric());
        let rest_ok =
            chars.all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | ':' | '/' | '-'));
        if !first_ok || !rest_ok {
            return Err(DomainError::InvalidServedName(raw.to_string()));
        }
        Ok(Self(s.to_string()))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

fn has_bare_env_reference(s: &str) -> bool {
    let bytes = s.as_bytes();
    for (idx, &b) in bytes.iter().enumerate() {
        if b == b'$' {
            if let Some(&next) = bytes.get(idx + 1) {
                if next == b'_' || next.is_ascii_alphabetic() {
                    return true;
                }
            }
        }
    }
    false
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct SourceId(String);

impl SourceId {
    pub fn parse(raw: &str) -> Result<Self, DomainError> {
        let s = raw.trim();
        let slug = s
            .strip_prefix("ccs-local:")
            .ok_or_else(|| DomainError::InvalidSourceId(raw.to_string()))?;
        if slug.len() < 4 || slug.len() > 64 {
            return Err(DomainError::InvalidSourceId(raw.to_string()));
        }
        let mut chars = slug.chars();
        let first_ok = chars
            .next()
            .is_some_and(|c| c.is_ascii_lowercase() || c.is_ascii_digit());
        let rest_ok =
            chars.all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || matches!(c, '-' | '_'));
        if !first_ok || !rest_ok {
            return Err(DomainError::InvalidSourceId(raw.to_string()));
        }
        Ok(Self(s.to_string()))
    }

    pub fn from_parts(engine: LocalEngine, host_slug: &str, model_name: &str) -> Self {
        let raw = format!("{}-{host_slug}-{model_name}", engine.as_str());
        let mut full_slug = String::with_capacity(raw.len().min(64));
        let mut prev_dash = false;
        for ch in raw.chars() {
            let mapped = if ch.is_ascii_alphanumeric() {
                prev_dash = false;
                ch.to_ascii_lowercase()
            } else {
                if prev_dash || full_slug.is_empty() {
                    continue;
                }
                prev_dash = true;
                '-'
            };
            full_slug.push(mapped);
        }
        while full_slug.ends_with('-') {
            full_slug.pop();
        }
        let mut slug = if full_slug.len() > 60 {
            let mut hash: u32 = 0x811c_9dc5;
            for b in raw.as_bytes() {
                hash ^= u32::from(*b);
                hash = hash.wrapping_mul(0x0100_0193);
            }
            let mut prefix = full_slug[..51].trim_end_matches('-').to_string();
            prefix.push('-');
            prefix.push_str(&format!("{hash:08x}"));
            prefix
        } else {
            full_slug
        };
        while slug.len() < 4 {
            slug.push('0');
        }
        Self(format!("ccs-local:{slug}"))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvDtype {
    Fp16,
    Fp8,
    Q8,
    Q4,
}

impl KvDtype {
    pub fn from_str_loose(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "fp16" | "bf16" => Self::Fp16,
            "fp8" => Self::Fp8,
            "q4" => Self::Q4,
            _ => Self::Q8,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Fp16 => "fp16",
            Self::Fp8 => "fp8",
            Self::Q8 => "q8",
            Self::Q4 => "q4",
        }
    }

    pub const fn scale_bps(self) -> u64 {
        match self {
            Self::Fp16 => 10_000,
            Self::Fp8 | Self::Q8 => 5_500,
            Self::Q4 => 3_100,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EngineRuntimeClass {
    AppleMetalOrGguf,
    CudaPaged,
}

pub const fn estimate_overhead_bytes(
    runtime_class: EngineRuntimeClass,
    tp: NonZeroU8,
    cluster_kv_bytes: u64,
) -> u64 {
    let tp_u64 = tp.get() as u64;
    let per_rank_fixed = match runtime_class {
        EngineRuntimeClass::AppleMetalOrGguf => (GIB_BYTES * 3) / 4,
        EngineRuntimeClass::CudaPaged => {
            let nccl = if tp_u64 > 1 { GIB_BYTES / 2 } else { 0 };
            (GIB_BYTES * 2).saturating_add(nccl)
        }
    };
    let linear_bps = match runtime_class {
        EngineRuntimeClass::AppleMetalOrGguf => 100,
        EngineRuntimeClass::CudaPaged => 150,
    };
    let fixed_total = per_rank_fixed.saturating_mul(tp_u64);
    let dynamic_total = cluster_kv_bytes.saturating_mul(linear_bps).div_ceil(10_000);
    fixed_total.saturating_add(dynamic_total)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvArch {
    Gqa {
        n_kv_heads: u32,
        global_bytes_per_tok_fp16: u64,
    },
    Mla {
        global_bytes_per_tok_fp16: u64,
    },
    SlidingHybrid {
        n_kv_heads: u32,
        global_bytes_per_tok_fp16: u64,
        local_bytes_per_tok_fp16: u64,
        sliding_window_tokens: u32,
    },
    LinearHybrid {
        n_kv_heads: u32,
        global_bytes_per_tok_fp16: u64,
        fixed_state_bytes: u64,
    },
}

impl KvArch {
    pub const fn global_bytes_per_tok_fp16(self) -> u64 {
        match self {
            Self::Gqa {
                global_bytes_per_tok_fp16,
                ..
            }
            | Self::Mla {
                global_bytes_per_tok_fp16,
            }
            | Self::SlidingHybrid {
                global_bytes_per_tok_fp16,
                ..
            }
            | Self::LinearHybrid {
                global_bytes_per_tok_fp16,
                ..
            } => global_bytes_per_tok_fp16,
        }
    }

    pub const fn local_bytes_per_tok_fp16(self) -> u64 {
        match self {
            Self::SlidingHybrid {
                local_bytes_per_tok_fp16,
                ..
            } => local_bytes_per_tok_fp16,
            _ => 0,
        }
    }

    pub const fn sliding_window_tokens(self) -> u32 {
        match self {
            Self::SlidingHybrid {
                sliding_window_tokens,
                ..
            } => sliding_window_tokens,
            _ => 0,
        }
    }

    pub const fn fixed_state_bytes(self) -> u64 {
        match self {
            Self::LinearHybrid {
                fixed_state_bytes, ..
            } => fixed_state_bytes,
            _ => 0,
        }
    }

    pub const fn kv_replication_factor(self, tp: NonZeroU8) -> u64 {
        let tp_u64 = tp.get() as u64;
        match self {
            Self::Mla { .. } => tp_u64,
            Self::Gqa { n_kv_heads, .. }
            | Self::SlidingHybrid { n_kv_heads, .. }
            | Self::LinearHybrid { n_kv_heads, .. } => {
                let heads = if n_kv_heads == 0 {
                    1
                } else {
                    n_kv_heads as u64
                };
                tp_u64.div_ceil(heads)
            }
        }
    }

    pub const fn kv_bytes_for_cluster(
        self,
        ctx_tokens: u32,
        kv: KvDtype,
        tp: NonZeroU8,
        concurrency: u32,
    ) -> u64 {
        let ctx_u64 = ctx_tokens as u64;
        let global = ctx_u64.saturating_mul(self.global_bytes_per_tok_fp16());
        let w = self.sliding_window_tokens();
        let local_tokens = if w > 0 && ctx_tokens > w {
            w as u64
        } else if w > 0 {
            ctx_u64
        } else {
            0
        };
        let local = local_tokens.saturating_mul(self.local_bytes_per_tok_fp16());
        let linear_fp16 = global.saturating_add(local);
        let scaled = linear_fp16
            .saturating_mul(kv.scale_bps())
            .div_ceil(10_000)
            .saturating_mul(self.kv_replication_factor(tp));
        let conc = if concurrency == 0 {
            1
        } else {
            concurrency as u64
        };
        self.fixed_state_bytes()
            .saturating_add(scaled)
            .saturating_mul(conc)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct VramEstimate {
    pub weight_bytes: u64,
    pub kv_bytes: u64,
    pub overhead_bytes: u64,
    pub total_bytes: u64,
    pub budget_bytes: u64,
    pub utilization_pct: f64,
    pub fits_within_85pct_budget: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct VramBudgetParams {
    pub weight_bytes: u64,
    pub kv_arch: KvArch,
    pub kv: KvDtype,
    pub tp: NonZeroU8,
    pub runtime_class: EngineRuntimeClass,
    pub budget_bytes: u64,
}

pub fn estimate_vram(
    params: &VramBudgetParams,
    ctx: ContextTokens,
    concurrency: u32,
) -> VramEstimate {
    let kv_bytes =
        params
            .kv_arch
            .kv_bytes_for_cluster(ctx.get(), params.kv, params.tp, concurrency);
    let overhead_bytes = estimate_overhead_bytes(params.runtime_class, params.tp, kv_bytes);
    let total_bytes = params
        .weight_bytes
        .saturating_add(kv_bytes)
        .saturating_add(overhead_bytes);
    let utilization_pct = if params.budget_bytes == 0 {
        100.0
    } else {
        (total_bytes as f64 / params.budget_bytes as f64) * 100.0
    };
    let fits_within_85pct_budget =
        u128::from(total_bytes) * 100 <= u128::from(params.budget_bytes) * 85;
    VramEstimate {
        weight_bytes: params.weight_bytes,
        kv_bytes,
        overhead_bytes,
        total_bytes,
        budget_bytes: params.budget_bytes,
        utilization_pct,
        fits_within_85pct_budget,
    }
}

pub fn compute_safe_auto_context(
    params: &VramBudgetParams,
    model_max_tokens: u32,
    auto_cap_tokens: u32,
) -> Option<ContextTokens> {
    let safe_budget = params.budget_bytes.saturating_mul(85) / 100;
    let fixed_overhead = estimate_overhead_bytes(params.runtime_class, params.tp, 0);
    let reserved = params
        .weight_bytes
        .saturating_add(fixed_overhead)
        .saturating_add(params.kv_arch.fixed_state_bytes());
    let avail_gross = safe_budget.checked_sub(reserved)?;
    if avail_gross == 0 {
        return None;
    }

    let linear_overhead_bps = match params.runtime_class {
        EngineRuntimeClass::AppleMetalOrGguf => 10_100_u64,
        EngineRuntimeClass::CudaPaged => 10_150_u64,
    };
    let avail = avail_gross.saturating_mul(10_000) / linear_overhead_bps;

    let scale = params.kv.scale_bps();
    let rep = params.kv_arch.kv_replication_factor(params.tp);
    let g_fp16 = params.kv_arch.global_bytes_per_tok_fp16();
    let l_fp16 = params.kv_arch.local_bytes_per_tok_fp16();
    let w = u64::from(params.kv_arch.sliding_window_tokens());

    let scale_divisor = scale.saturating_mul(rep).max(1);
    let avail_fp16_equiv = ((u128::from(avail) * 10_000) / u128::from(scale_divisor)) as u64;
    let max_u64 = u64::from(model_max_tokens.min(auto_cap_tokens));
    let l_mem = if w > 0 && l_fp16 > 0 {
        let rate_both = g_fp16.saturating_add(l_fp16).max(1);
        let at_w = w.saturating_mul(rate_both);
        if avail_fp16_equiv <= at_w {
            avail_fp16_equiv / rate_both
        } else {
            avail_fp16_equiv
                .saturating_sub(w.saturating_mul(l_fp16))
                .checked_div(g_fp16)
                .unwrap_or(max_u64)
        }
    } else {
        avail_fp16_equiv.checked_div(g_fp16).unwrap_or(max_u64)
    };

    let cap = l_mem.min(max_u64);
    let mut best: Option<ContextTokens> = None;
    for &tier in &ContextTokens::TIERS {
        if u64::from(tier) <= cap {
            if let Ok(ct) = ContextTokens::new(tier) {
                best = Some(ct);
            }
        }
    }
    best
}

pub fn compute_pareto_frontier_ids<T>(
    points: &[(String, f64, f64, T)],
) -> std::collections::HashSet<String> {
    let mut frontier = std::collections::HashSet::new();
    for (idx, (id_a, speed_a, score_a, _)) in points.iter().enumerate() {
        if !speed_a.is_finite() || !score_a.is_finite() || *speed_a <= 0.0 || *score_a <= 0.0 {
            continue;
        }
        let dominated = points
            .iter()
            .enumerate()
            .any(|(jdx, (_, speed_b, score_b, _))| {
                if idx == jdx {
                    return false;
                }
                *speed_b >= *speed_a
                    && *score_b >= *score_a
                    && (*speed_b > *speed_a || *score_b > *score_a)
            });
        if !dominated {
            frontier.insert(id_a.clone());
        }
    }
    frontier
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GpuSlot {
    pub index: u32,
    pub total_vram_gb: f64,
    pub free_vram_gb: f64,
    pub in_use_by_external: bool,
}

pub fn calc_vram_budget_from_gpus(gpus: &[GpuSlot]) -> f64 {
    let sum: f64 = gpus
        .iter()
        .filter(|g| !g.in_use_by_external && g.free_vram_gb.is_finite() && g.free_vram_gb >= 1.0)
        .map(|g| g.free_vram_gb)
        .sum();
    (sum * 10.0).round() / 10.0
}

#[cfg(test)]
pub fn select_free_gpus(gpus: &[GpuSlot], required_vram_gb: f64) -> Result<Vec<u32>, AppError> {
    if !required_vram_gb.is_finite() || required_vram_gb < 0.0 {
        return Err(AppError::InvalidInput(
            "Required VRAM must be a finite non-negative number".to_string(),
        ));
    }

    let mut eligible: Vec<GpuSlot> = gpus
        .iter()
        .copied()
        .filter(|g| !g.in_use_by_external && g.free_vram_gb.is_finite() && g.free_vram_gb >= 1.0)
        .collect();
    eligible.sort_by_key(|g| g.index);

    let total_free: f64 = eligible.iter().map(|g| g.free_vram_gb).sum();
    if eligible.is_empty() {
        return Err(AppError::Message(format!(
            "No free GPUs available to satisfy {required_vram_gb:.1} GB VRAM (all GPUs busy or < 1.0 GB free)"
        )));
    }

    if let Some(single) = eligible
        .iter()
        .find(|g| g.free_vram_gb + 1e-6 >= required_vram_gb)
    {
        return Ok(vec![single.index]);
    }

    let mut group_sizes: Vec<usize> = [2_usize, 4, 8]
        .into_iter()
        .filter(|&n| n <= eligible.len())
        .collect();
    if eligible.len() >= 2 && !group_sizes.contains(&eligible.len()) {
        group_sizes.push(eligible.len());
    }
    group_sizes.sort_unstable();
    group_sizes.dedup();

    for count in group_sizes {
        let shard = required_vram_gb / (count as f64);
        let matching: Vec<GpuSlot> = eligible
            .iter()
            .copied()
            .filter(|g| g.free_vram_gb + 1e-6 >= shard)
            .collect();
        if matching.len() >= count {
            let picked: Vec<GpuSlot> = matching.into_iter().take(count).collect();
            let sum: f64 = picked.iter().map(|g| g.free_vram_gb).sum();
            if sum + 1e-6 >= required_vram_gb {
                return Ok(picked.into_iter().map(|g| g.index).collect());
            }
        }
    }

    Err(AppError::Message(format!(
        "No free GPUs available to satisfy {required_vram_gb:.1} GB VRAM (idle GPUs: {}, total free: {total_free:.1} GB)",
        eligible.len()
    )))
}

pub(crate) fn usable_gpu_vram_gb(gpu: &GpuSlot) -> f64 {
    let free_cap = (gpu.free_vram_gb * 0.90).max(0.0);
    if gpu.total_vram_gb > 0.0 {
        free_cap.min(gpu.total_vram_gb * 0.88)
    } else {
        free_cap
    }
}

pub fn select_free_gpus_for_tp_budget<F>(
    gpus: &[GpuSlot],
    supported_tp: &[u32],
    required_vram_for_tp: F,
) -> Result<Vec<u32>, AppError>
where
    F: Fn(NonZeroU8) -> f64,
{
    let mut eligible: Vec<GpuSlot> = gpus
        .iter()
        .copied()
        .filter(|g| !g.in_use_by_external && g.free_vram_gb.is_finite() && g.free_vram_gb >= 1.0)
        .collect();
    eligible.sort_by(|a, b| {
        usable_gpu_vram_gb(b)
            .partial_cmp(&usable_gpu_vram_gb(a))
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.index.cmp(&b.index))
    });

    let req_tp1 = required_vram_for_tp(NonZeroU8::MIN);
    if eligible.is_empty() {
        return Err(AppError::Message(format!(
            "No free GPUs available to satisfy {req_tp1:.1} GB VRAM (all GPUs busy or < 1.0 GB free)"
        )));
    }

    let mut candidates: Vec<usize> = [1_usize, 2, 4, 8]
        .into_iter()
        .filter(|&n| n <= eligible.len())
        .collect();
    if !supported_tp.is_empty() {
        candidates.retain(|n| supported_tp.contains(&(*n as u32)));
        if candidates.is_empty() {
            return Err(AppError::Message(format!(
                "No idle GPU count satisfies supported tensor-parallel degrees {:?} (idle GPUs: {})",
                supported_tp,
                eligible.len()
            )));
        }
    }

    for count in candidates {
        let Some(tp_nz) = u8::try_from(count).ok().and_then(NonZeroU8::new) else {
            continue;
        };
        let req_gb = required_vram_for_tp(tp_nz);
        let shard = req_gb / (count as f64);
        let matching: Vec<GpuSlot> = eligible
            .iter()
            .copied()
            .filter(|g| usable_gpu_vram_gb(g) + 1e-6 >= shard)
            .collect();
        if matching.len() >= count {
            let mut picked: Vec<GpuSlot> = matching.into_iter().take(count).collect();
            let sum: f64 = picked.iter().map(usable_gpu_vram_gb).sum();
            if sum + 1e-6 >= req_gb {
                picked.sort_by_key(|g| g.index);
                return Ok(picked.into_iter().map(|g| g.index).collect());
            }
        }
    }

    let total_usable: f64 = eligible.iter().map(usable_gpu_vram_gb).sum();
    Err(AppError::Message(format!(
        "No free GPUs available to satisfy {req_tp1:.1}+ GB VRAM across allowed TP degrees {:?} (idle GPUs: {}, usable free: {total_usable:.1} GB)",
        supported_tp,
        eligible.len()
    )))
}
