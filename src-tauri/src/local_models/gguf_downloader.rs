use std::path::{Path, PathBuf};
use std::time::Duration;

use serde::Deserialize;
use sha2::{Digest, Sha256};
use tokio::io::{AsyncReadExt, AsyncWriteExt};

use crate::config::get_app_config_dir;
use crate::error::AppError;

use super::engine_installer::build_external_http_client;
use super::CancellationToken;

const DEFAULT_HF_BASES: [&str; 2] = ["https://huggingface.co", "https://hf-mirror.com"];

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedGgufFile {
    pub path: String,
    pub size: u64,
    pub sha256: Option<String>,
}

#[derive(Debug, Deserialize)]
struct HfTreeEntry {
    #[serde(rename = "type")]
    entry_type: String,
    path: String,
    #[serde(default)]
    size: u64,
    #[serde(default)]
    lfs: Option<HfTreeLfs>,
}

#[derive(Debug, Deserialize)]
struct HfTreeLfs {
    #[serde(default)]
    oid: String,
    #[serde(default)]
    size: u64,
}

fn sanitize_slug(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() || matches!(ch, '-' | '_' | '.') {
            out.push(ch);
        } else {
            out.push('-');
        }
    }
    let trimmed = out.trim_matches(|c| c == '-' || c == '.');
    if trimmed.is_empty() {
        "model".to_string()
    } else {
        trimmed.to_string()
    }
}

pub fn validate_safe_rel_path(rel: &str) -> Result<&str, AppError> {
    let trimmed = rel.trim();
    if trimmed.is_empty()
        || trimmed.starts_with('/')
        || trimmed.contains('\\')
        || trimmed.contains('\0')
        || trimmed
            .split('/')
            .any(|seg| seg.is_empty() || seg == "." || seg == "..")
    {
        return Err(AppError::InvalidInput(format!(
            "Unsafe relative GGUF path: {rel}"
        )));
    }
    Ok(trimmed)
}

pub fn glob_match_ci(pattern: &str, candidate: &str) -> bool {
    let pat = pattern.to_ascii_lowercase().into_bytes();
    let txt = candidate.to_ascii_lowercase().into_bytes();
    let (mut pi, mut ti) = (0_usize, 0_usize);
    let (mut star, mut match_idx) = (None::<usize>, 0_usize);

    while ti < txt.len() {
        if pi < pat.len() && pat[pi] == txt[ti] {
            pi += 1;
            ti += 1;
        } else if pi < pat.len() && pat[pi] == b'*' {
            star = Some(pi);
            match_idx = ti;
            pi += 1;
        } else if let Some(s) = star {
            pi = s + 1;
            match_idx += 1;
            ti = match_idx;
        } else {
            return false;
        }
    }

    while pi < pat.len() && pat[pi] == b'*' {
        pi += 1;
    }
    pi == pat.len()
}

pub fn default_hf_bases(override_bases: Option<&[String]>) -> Vec<String> {
    if let Some(custom) = override_bases {
        let cleaned: Vec<String> = custom
            .iter()
            .map(|b| b.trim().trim_end_matches('/').to_string())
            .filter(|b| !b.is_empty())
            .collect();
        if !cleaned.is_empty() {
            return cleaned;
        }
    }
    let mut bases = Vec::new();
    if let Ok(env_ep) = std::env::var("HF_ENDPOINT") {
        let trimmed = env_ep.trim().trim_end_matches('/').to_string();
        if !trimmed.is_empty() {
            bases.push(trimmed);
        }
    }
    for base in DEFAULT_HF_BASES {
        if !bases.iter().any(|b| b == base) {
            bases.push(base.to_string());
        }
    }
    bases
}

fn validate_hf_repo_id(repo: &str) -> Result<&str, AppError> {
    let clean = repo.trim().trim_matches('/');
    let Some((owner, name)) = clean.split_once('/') else {
        return Err(AppError::InvalidInput(format!(
            "Invalid HuggingFace repository id '{repo}'"
        )));
    };
    if owner.is_empty()
        || name.is_empty()
        || name.contains('/')
        || clean
            .chars()
            .any(|c| c.is_whitespace() || c.is_control() || matches!(c, '?' | '#' | '\\'))
    {
        return Err(AppError::InvalidInput(format!(
            "Invalid HuggingFace repository id '{repo}'"
        )));
    }
    Ok(clean)
}

fn split_subdir_pattern(file_pattern: Option<&str>) -> (Option<String>, String) {
    let raw = file_pattern
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("*.gguf");
    match raw.rsplit_once('/') {
        Some((dir, pat)) if !dir.trim().is_empty() => (
            Some(dir.trim_matches('/').to_string()),
            if pat.trim().is_empty() {
                "*.gguf".to_string()
            } else {
                pat.trim().to_string()
            },
        ),
        _ => (None, raw.to_string()),
    }
}

fn quant_stem_from_glob(glob: &str) -> Option<String> {
    let lower = glob.to_ascii_lowercase();
    let stripped = lower
        .trim_start_matches('*')
        .trim_end_matches(".gguf")
        .trim_matches(|c| c == '-' || c == '_' || c == '*');
    if stripped.len() >= 3 {
        Some(stripped.to_string())
    } else {
        None
    }
}

fn collect_matching_gguf(entries: &[HfTreeEntry], file_glob: &str) -> Vec<ResolvedGgufFile> {
    let mut matched = Vec::new();
    let mut all_gguf = Vec::new();

    for entry in entries {
        if entry.entry_type != "file" {
            continue;
        }
        let Ok(clean_path) = validate_safe_rel_path(&entry.path) else {
            continue;
        };
        if !clean_path.to_ascii_lowercase().ends_with(".gguf") {
            continue;
        }
        let base_name = clean_path.rsplit('/').next().unwrap_or(clean_path);
        let size = entry
            .lfs
            .as_ref()
            .map(|l| l.size)
            .filter(|&s| s > 0)
            .unwrap_or(entry.size);
        let sha256 = entry
            .lfs
            .as_ref()
            .map(|l| l.oid.trim().to_ascii_lowercase())
            .filter(|oid| oid.len() == 64 && oid.bytes().all(|b| b.is_ascii_hexdigit()));

        let item = ResolvedGgufFile {
            path: clean_path.to_string(),
            size,
            sha256,
        };
        if glob_match_ci(file_glob, base_name) {
            matched.push(item.clone());
        }
        all_gguf.push(item);
    }

    if matched.is_empty() {
        if let Some(stem) = quant_stem_from_glob(file_glob) {
            matched = all_gguf
                .into_iter()
                .filter(|item| {
                    let lower = item.path.to_ascii_lowercase();
                    lower.contains(&format!("{stem}-0")) && lower.contains("-of-")
                })
                .collect();
        }
    }

    matched.sort_by(|a, b| a.path.cmp(&b.path));
    matched
}

async fn fetch_tree_entries(
    client: &reqwest::Client,
    url: &str,
    cancel: &CancellationToken,
) -> Result<Vec<HfTreeEntry>, AppError> {
    let resp = tokio::select! {
        _ = cancel.cancelled() => {
            return Err(AppError::Message("Deploy cancelled by user".to_string()));
        }
        res = client.get(url).send() => {
            res.map_err(|e| AppError::Message(format!("Failed querying model tree '{url}': {e}")))?
        }
    };
    if !resp.status().is_success() {
        return Err(AppError::Message(format!(
            "HuggingFace tree API returned HTTP {} for '{url}'",
            resp.status()
        )));
    }
    resp.json::<Vec<HfTreeEntry>>()
        .await
        .map_err(|e| AppError::Message(format!("Failed parsing HF tree response: {e}")))
}

pub async fn resolve_gguf_files(
    client: &reqwest::Client,
    bases: &[String],
    repo: &str,
    file_pattern: Option<&str>,
    cancel: &CancellationToken,
) -> Result<(String, Vec<ResolvedGgufFile>), AppError> {
    let clean_repo = validate_hf_repo_id(repo)?;
    let (subdir, file_glob) = split_subdir_pattern(file_pattern);
    if let Some(dir) = subdir.as_deref() {
        validate_safe_rel_path(dir)?;
    }

    let mut last_err = None;
    for base in bases {
        if cancel.is_cancelled() {
            return Err(AppError::Message("Deploy cancelled by user".to_string()));
        }
        let tree_url = match subdir.as_deref() {
            Some(dir) => format!("{base}/api/models/{clean_repo}/tree/main/{dir}"),
            None => format!("{base}/api/models/{clean_repo}/tree/main"),
        };
        let entries = match fetch_tree_entries(client, &tree_url, cancel).await {
            Ok(list) => list,
            Err(err) => {
                if cancel.is_cancelled() {
                    return Err(err);
                }
                last_err = Some(err);
                continue;
            }
        };

        let mut matched = collect_matching_gguf(&entries, &file_glob);
        if matched.is_empty() && subdir.is_none() {
            if let Some(stem) = quant_stem_from_glob(&file_glob) {
                if let Some(dir_entry) = entries.iter().find(|e| {
                    e.entry_type == "directory"
                        && e.path.eq_ignore_ascii_case(&stem)
                        && validate_safe_rel_path(&e.path).is_ok()
                }) {
                    let sub_url = format!(
                        "{base}/api/models/{clean_repo}/tree/main/{}",
                        dir_entry.path
                    );
                    if let Ok(sub_entries) = fetch_tree_entries(client, &sub_url, cancel).await {
                        matched = collect_matching_gguf(&sub_entries, "*.gguf");
                    }
                }
            }
        }

        if !matched.is_empty() {
            return Ok((base.clone(), matched));
        }
        last_err = Some(AppError::Message(format!(
            "No GGUF files matching '{}' found in '{clean_repo}'",
            file_pattern.unwrap_or("*.gguf")
        )));
    }

    Err(last_err.unwrap_or_else(|| {
        AppError::Message(format!("Failed to resolve GGUF files for '{clean_repo}'"))
    }))
}

pub fn managed_model_dir(model_id: &str, recipe_id: &str) -> PathBuf {
    get_app_config_dir()
        .join("local-models")
        .join("models")
        .join(sanitize_slug(model_id))
        .join(sanitize_slug(recipe_id))
}

async fn sha256_file_hex(path: &Path) -> Result<String, AppError> {
    let mut file = tokio::fs::File::open(path)
        .await
        .map_err(|e| AppError::io(path, e))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0_u8; 256 * 1024];
    loop {
        let n = file
            .read(&mut buf)
            .await
            .map_err(|e| AppError::io(path, e))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let digest = hasher.finalize();
    Ok(digest.iter().map(|b| format!("{b:02x}")).collect())
}

fn sha256_sidecar_matches(
    final_path: &Path,
    expected_sha256: Option<&str>,
    expected_size: u64,
) -> bool {
    let Ok(meta) = std::fs::metadata(final_path) else {
        return false;
    };
    if !meta.is_file() {
        return false;
    }
    if expected_size > 0 && meta.len() != expected_size {
        return false;
    }
    match expected_sha256 {
        Some(expected) => {
            let sidecar = final_path.with_extension("gguf.sha256");
            std::fs::read_to_string(sidecar)
                .map(|raw| raw.trim().eq_ignore_ascii_case(expected))
                .unwrap_or(false)
        }
        None => meta.len() > 0,
    }
}

struct GgufTransferRequest<'a> {
    url: &'a str,
    final_path: &'a Path,
    expected_size: u64,
    expected_sha256: Option<&'a str>,
    completed_before: u64,
    total_all_bytes: u64,
}

struct GgufStreamParams<'a> {
    part_path: &'a Path,
    initial_downloaded: u64,
    completed_before: u64,
    total_all_bytes: u64,
}

async fn stream_gguf_chunks<F>(
    resp: &mut reqwest::Response,
    file: &mut tokio::fs::File,
    params: GgufStreamParams<'_>,
    cancel: &CancellationToken,
    on_progress: &mut F,
) -> Result<(), AppError>
where
    F: FnMut(u64, u64),
{
    let mut downloaded = params.initial_downloaded;
    let mut last_emit: Option<std::time::Instant> = None;
    let mut last_emitted_done: Option<u64> = None;

    loop {
        tokio::select! {
            _ = cancel.cancelled() => {
                return Err(AppError::Message("Deploy cancelled by user".to_string()));
            }
            chunk = resp.chunk() => {
                match chunk {
                    Ok(Some(bytes)) => {
                        file.write_all(&bytes).await.map_err(|e| AppError::io(params.part_path, e))?;
                        downloaded = downloaded.saturating_add(bytes.len() as u64);
                        let done = params.completed_before.saturating_add(downloaded);
                        let now = std::time::Instant::now();
                        if (params.total_all_bytes > 0 && done >= params.total_all_bytes)
                            || last_emit
                                .map(|t| now.duration_since(t) >= Duration::from_millis(200))
                                .unwrap_or(true)
                        {
                            on_progress(done, params.total_all_bytes);
                            last_emit = Some(now);
                            last_emitted_done = Some(done);
                        }
                    }
                    Ok(None) => break,
                    Err(e) => return Err(AppError::Message(format!("GGUF stream failed: {e}"))),
                }
            }
        }
    }
    file.flush()
        .await
        .map_err(|e| AppError::io(params.part_path, e))?;
    let final_done = params.completed_before.saturating_add(downloaded);
    if downloaded > 0 && last_emitted_done != Some(final_done) {
        on_progress(final_done, params.total_all_bytes);
    }
    Ok(())
}

async fn download_single_gguf_from_base<F>(
    client: &reqwest::Client,
    req_spec: &GgufTransferRequest<'_>,
    cancel: &CancellationToken,
    on_progress: &mut F,
) -> Result<(), AppError>
where
    F: FnMut(u64, u64),
{
    let url = req_spec.url;
    let final_path = req_spec.final_path;
    let expected_size = req_spec.expected_size;
    let expected_sha256 = req_spec.expected_sha256;
    let completed_before = req_spec.completed_before;
    let total_all_bytes = req_spec.total_all_bytes;
    let part_path = final_path.with_extension("gguf.part");
    let mut offset = tokio::fs::metadata(&part_path)
        .await
        .map(|m| m.len())
        .unwrap_or(0);
    if expected_size > 0 && offset > expected_size {
        let _ = tokio::fs::remove_file(&part_path).await;
        offset = 0;
    }

    let mut req = client.get(url);
    if offset > 0 {
        req = req.header(reqwest::header::RANGE, format!("bytes={offset}-"));
    }

    let mut resp = tokio::select! {
        _ = cancel.cancelled() => {
            return Err(AppError::Message("Deploy cancelled by user".to_string()));
        }
        res = req.send() => {
            res.map_err(|e| AppError::Message(format!("GGUF download request failed for '{url}': {e}")))?
        }
    };

    if resp.status() == reqwest::StatusCode::RANGE_NOT_SATISFIABLE
        && expected_size > 0
        && offset == expected_size
    {
    } else if resp.status() == reqwest::StatusCode::PARTIAL_CONTENT {
        let mut file = tokio::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&part_path)
            .await
            .map_err(|e| AppError::io(&part_path, e))?;
        stream_gguf_chunks(
            &mut resp,
            &mut file,
            GgufStreamParams {
                part_path: &part_path,
                initial_downloaded: offset,
                completed_before,
                total_all_bytes,
            },
            cancel,
            on_progress,
        )
        .await?;
    } else if resp.status().is_success() {
        let mut file = tokio::fs::File::create(&part_path)
            .await
            .map_err(|e| AppError::io(&part_path, e))?;
        stream_gguf_chunks(
            &mut resp,
            &mut file,
            GgufStreamParams {
                part_path: &part_path,
                initial_downloaded: 0,
                completed_before,
                total_all_bytes,
            },
            cancel,
            on_progress,
        )
        .await?;
    } else {
        return Err(AppError::Message(format!(
            "GGUF download failed with HTTP {} for '{url}'",
            resp.status()
        )));
    }

    if let Some(expected) = expected_sha256 {
        let actual = sha256_file_hex(&part_path).await?;
        if !actual.eq_ignore_ascii_case(expected) {
            let _ = tokio::fs::remove_file(&part_path).await;
            return Err(AppError::Message(format!(
                "GGUF checksum mismatch for {}: expected {expected}, got {actual}",
                final_path.display()
            )));
        }
        let sidecar = final_path.with_extension("gguf.sha256");
        let _ = tokio::fs::write(&sidecar, expected).await;
    }

    tokio::fs::rename(&part_path, final_path)
        .await
        .map_err(|e| AppError::io(final_path, e))?;
    Ok(())
}

pub async fn download_gguf_recipe<F>(
    model_id: &str,
    recipe_id: &str,
    repo: &str,
    file_pattern: Option<&str>,
    bases_override: Option<&[String]>,
    cancel: &CancellationToken,
    mut on_progress: F,
) -> Result<PathBuf, AppError>
where
    F: FnMut(Option<f64>, &str),
{
    if cancel.is_cancelled() {
        return Err(AppError::Message("Deploy cancelled by user".to_string()));
    }

    let client = build_external_http_client(Duration::from_secs(3600));
    let bases = default_hf_bases(bases_override);
    let clean_repo = validate_hf_repo_id(repo)?;

    on_progress(Some(18.0), &format!("Resolving GGUF files in {clean_repo}"));
    let (primary_base, files) =
        resolve_gguf_files(&client, &bases, clean_repo, file_pattern, cancel).await?;

    let target_dir = managed_model_dir(model_id, recipe_id);
    tokio::fs::create_dir_all(&target_dir)
        .await
        .map_err(|e| AppError::io(&target_dir, e))?;

    let total_bytes: u64 = files.iter().map(|f| f.size).sum();
    let mut completed_before: u64 = 0;
    let mut first_shard_path: Option<PathBuf> = None;

    let mut ordered_bases = vec![primary_base];
    for base in bases {
        if !ordered_bases.iter().any(|b| b == &base) {
            ordered_bases.push(base);
        }
    }

    for (idx, file) in files.iter().enumerate() {
        let rel = validate_safe_rel_path(&file.path)?;
        let file_name = rel.rsplit('/').next().unwrap_or(rel);
        let safe_name = sanitize_slug(file_name);
        let final_path = target_dir.join(&safe_name);
        if idx == 0 {
            first_shard_path = Some(final_path.clone());
        }

        if sha256_sidecar_matches(&final_path, file.sha256.as_deref(), file.size) {
            completed_before = completed_before.saturating_add(file.size);
            let pct = if total_bytes > 0 {
                20.0 + ((completed_before as f64) / (total_bytes as f64)) * 60.0
            } else {
                50.0
            };
            on_progress(Some(pct.min(80.0)), &format!("Verified {safe_name}"));
            continue;
        }

        let mut last_err = None;
        let mut ok = false;
        for base in &ordered_bases {
            let download_url = format!("{base}/{clean_repo}/resolve/main/{rel}");
            let label = format!("Downloading {safe_name}");
            let transfer_req = GgufTransferRequest {
                url: &download_url,
                final_path: &final_path,
                expected_size: file.size,
                expected_sha256: file.sha256.as_deref(),
                completed_before,
                total_all_bytes: total_bytes,
            };
            match download_single_gguf_from_base(
                &client,
                &transfer_req,
                cancel,
                &mut |done, total| {
                    let pct = if total > 0 {
                        Some((20.0 + ((done as f64) / (total as f64)) * 60.0).min(80.0))
                    } else {
                        None
                    };
                    on_progress(pct, &label);
                },
            )
            .await
            {
                Ok(()) => {
                    ok = true;
                    break;
                }
                Err(err) => {
                    if cancel.is_cancelled() {
                        return Err(err);
                    }
                    last_err = Some(err);
                }
            }
        }
        if !ok {
            return Err(last_err.unwrap_or_else(|| {
                AppError::Message(format!("Failed downloading GGUF shard '{rel}'"))
            }));
        }
        completed_before = completed_before.saturating_add(file.size);
    }

    first_shard_path.ok_or_else(|| {
        AppError::Message(format!("No GGUF shards were resolved for '{clean_repo}'"))
    })
}
