use std::path::{Path, PathBuf};
use std::time::Duration;

use serde::Deserialize;
use tokio::io::AsyncWriteExt;

use crate::config::get_app_config_dir;
use crate::error::AppError;

use super::domain::GIB_BYTES;
use super::engine_installer::{
    build_metadata_http_client, build_streaming_http_client, sha256_file_hex_cancellable,
};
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

fn parse_gguf_shard(filename: &str) -> Option<(String, u32, u32)> {
    let lower = filename.to_ascii_lowercase();
    let stem = lower.strip_suffix(".gguf")?;
    let (left, total_str) = stem.rsplit_once("-of-")?;
    if total_str.is_empty() || !total_str.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    let total = total_str.parse::<u32>().ok()?;
    let (prefix, idx_str) = left.rsplit_once('-')?;
    if prefix.is_empty() || idx_str.is_empty() || !idx_str.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    let idx = idx_str.parse::<u32>().ok()?;
    if total == 0 || idx == 0 || idx > total {
        return None;
    }
    Some((prefix.to_string(), idx, total))
}

fn append_url_rel_path(
    base: &str,
    prefix_segments: &[&str],
    rel: &str,
) -> Result<String, AppError> {
    let mut parsed = url::Url::parse(base)
        .map_err(|e| AppError::InvalidInput(format!("Invalid URL base '{base}': {e}")))?;
    {
        let mut segs = parsed.path_segments_mut().map_err(|_| {
            AppError::InvalidInput(format!("URL base cannot carry path segments: '{base}'"))
        })?;
        segs.pop_if_empty();
        for seg in prefix_segments {
            for part in seg.split('/') {
                if !part.is_empty() {
                    segs.push(part);
                }
            }
        }
        for part in rel.split('/') {
            if !part.is_empty() {
                segs.push(part);
            }
        }
    }
    Ok(parsed.to_string())
}

fn collect_matching_gguf(entries: &[HfTreeEntry], file_glob: &str) -> Vec<ResolvedGgufFile> {
    use std::collections::HashMap;

    let glob_lower = file_glob.to_ascii_lowercase();
    let want_mmproj = glob_lower.contains("mmproj");
    let want_ud = glob_lower.contains("ud-") || glob_lower.contains("ud_");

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
        if !want_mmproj && base_name.to_ascii_lowercase().contains("mmproj") {
            continue;
        }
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
                    let base = item.path.rsplit('/').next().unwrap_or(&item.path);
                    parse_gguf_shard(base).is_some_and(|(prefix, _, _)| prefix.contains(&stem))
                })
                .collect();
        }
    }

    if matched.len() <= 1 {
        if matched.len() == 1 {
            let base = matched[0]
                .path
                .rsplit('/')
                .next()
                .unwrap_or(&matched[0].path);
            if let Some((_, _, total)) = parse_gguf_shard(base) {
                if total > 1 {
                    return Vec::new();
                }
            }
        }
        return matched;
    }

    let mut sharded_groups: HashMap<(String, String, u32), Vec<(u32, ResolvedGgufFile)>> =
        HashMap::new();
    let mut unsharded: Vec<ResolvedGgufFile> = Vec::new();

    for item in matched {
        let (parent, base) = match item.path.rsplit_once('/') {
            Some((p, b)) => (p.to_string(), b),
            None => (String::new(), item.path.as_str()),
        };
        if let Some((prefix, idx, total)) = parse_gguf_shard(base) {
            sharded_groups
                .entry((parent, prefix, total))
                .or_default()
                .push((idx, item));
        } else {
            unsharded.push(item);
        }
    }

    struct CompleteShardGroup {
        parent: String,
        prefix: String,
        files: Vec<ResolvedGgufFile>,
    }

    let mut complete_groups: Vec<CompleteShardGroup> = sharded_groups
        .into_iter()
        .filter_map(|((parent, prefix, total), mut shards)| {
            shards.sort_by_key(|(idx, _)| *idx);
            shards.dedup_by_key(|(idx, _)| *idx);
            let contiguous = shards.len() == total as usize
                && shards
                    .iter()
                    .enumerate()
                    .all(|(pos, (idx, _))| *idx == (pos as u32) + 1);
            contiguous.then(|| CompleteShardGroup {
                parent,
                prefix,
                files: shards.into_iter().map(|(_, f)| f).collect(),
            })
        })
        .collect();

    if !complete_groups.is_empty() {
        complete_groups.sort_by(|a, b| {
            let ud_a = !want_ud && (a.prefix.contains("ud-") || a.prefix.contains("ud_"));
            let ud_b = !want_ud && (b.prefix.contains("ud-") || b.prefix.contains("ud_"));
            ud_a.cmp(&ud_b)
                .then_with(|| a.prefix.len().cmp(&b.prefix.len()))
                .then_with(|| a.parent.cmp(&b.parent))
                .then_with(|| a.prefix.cmp(&b.prefix))
        });
        return complete_groups
            .into_iter()
            .next()
            .map(|g| g.files)
            .unwrap_or_default();
    }

    if !unsharded.is_empty() {
        if let Some(best) = unsharded.into_iter().min_by_key(|item| {
            let name = item.path.rsplit('/').next().unwrap_or(&item.path);
            let lower = name.to_ascii_lowercase();
            let ud_penalty = !want_ud && (lower.contains("ud-") || lower.contains("ud_"));
            (ud_penalty, name.len(), item.path.clone())
        }) {
            return vec![best];
        }
    }

    Vec::new()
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
            Some(dir) => {
                append_url_rel_path(base, &["api", "models", clean_repo, "tree", "main"], dir)?
            }
            None => append_url_rel_path(base, &["api", "models", clean_repo, "tree", "main"], "")?,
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
                    if let Ok(sub_url) = append_url_rel_path(
                        base,
                        &["api", "models", clean_repo, "tree", "main"],
                        &dir_entry.path,
                    ) {
                        if let Ok(sub_entries) = fetch_tree_entries(client, &sub_url, cancel).await
                        {
                            matched = collect_matching_gguf(&sub_entries, "*.gguf");
                        }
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

fn available_disk_bytes(path: &Path) -> Option<u64> {
    #[cfg(unix)]
    {
        use std::ffi::CString;
        use std::os::unix::ffi::OsStrExt;

        let c_path = CString::new(path.as_os_str().as_bytes()).ok()?;
        let mut stat: libc::statvfs = unsafe { std::mem::zeroed() };
        if unsafe { libc::statvfs(c_path.as_ptr(), &mut stat) } == 0 {
            let avail = (stat.f_bavail as u64).saturating_mul(stat.f_frsize as u64);
            return Some(avail);
        }
        None
    }
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::ffi::OsStrExt;
        use windows_sys::Win32::Storage::FileSystem::GetDiskFreeSpaceExW;

        let wide: Vec<u16> = path
            .as_os_str()
            .encode_wide()
            .chain(std::iter::once(0))
            .collect();
        let mut free_caller = 0_u64;
        let ok = unsafe {
            GetDiskFreeSpaceExW(
                wide.as_ptr(),
                &mut free_caller,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            )
        };
        (ok != 0).then_some(free_caller)
    }
}

#[cfg(target_os = "windows")]
fn move_file_replace_sync(src: &Path, dst: &Path) -> std::io::Result<()> {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::Storage::FileSystem::{MoveFileExW, MOVEFILE_REPLACE_EXISTING};

    let src_w: Vec<u16> = src
        .as_os_str()
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();
    let dst_w: Vec<u16> = dst
        .as_os_str()
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();
    let ok = unsafe { MoveFileExW(src_w.as_ptr(), dst_w.as_ptr(), MOVEFILE_REPLACE_EXISTING) };
    if ok == 0 {
        Err(std::io::Error::last_os_error())
    } else {
        Ok(())
    }
}

async fn rename_with_retry(src: &Path, dst: &Path) -> Result<(), AppError> {
    let delays_ms = [150_u64, 300, 500, 800, 1000];
    let mut last_err = None;
    for attempt in 0..=delays_ms.len() {
        #[cfg(target_os = "windows")]
        let res = {
            let src_p = src.to_path_buf();
            let dst_p = dst.to_path_buf();
            tokio::task::spawn_blocking(move || move_file_replace_sync(&src_p, &dst_p))
                .await
                .unwrap_or_else(|e| Err(std::io::Error::other(e.to_string())))
        };
        #[cfg(not(target_os = "windows"))]
        let res = tokio::fs::rename(src, dst).await;
        match res {
            Ok(()) => return Ok(()),
            Err(err) => {
                last_err = Some(err);
                if attempt < delays_ms.len() {
                    tokio::time::sleep(Duration::from_millis(delays_ms[attempt])).await;
                }
            }
        }
    }
    Err(AppError::io(
        dst,
        last_err.unwrap_or_else(|| std::io::Error::other("rename failed")),
    ))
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

enum GgufTransferProgress {
    Download(u64, u64),
    Verify(u64, u64),
}

async fn download_single_gguf_from_base<F>(
    client: &reqwest::Client,
    req_spec: &GgufTransferRequest<'_>,
    cancel: &CancellationToken,
    on_progress: &mut F,
) -> Result<(), AppError>
where
    F: FnMut(GgufTransferProgress),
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
    } else if expected_size > 0 && offset == expected_size {
        if let Some(expected) = expected_sha256 {
            let actual = sha256_file_hex_cancellable(&part_path, expected_size, cancel, |h, t| {
                on_progress(GgufTransferProgress::Verify(h, t));
            })
            .await?;
            if actual.eq_ignore_ascii_case(expected) {
                return Ok(());
            }
            let _ = tokio::fs::remove_file(&part_path).await;
            offset = 0;
        } else {
            return Ok(());
        }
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

    let mut emit_dl = |done, total| on_progress(GgufTransferProgress::Download(done, total));
    if resp.status() == reqwest::StatusCode::RANGE_NOT_SATISFIABLE {
        let _ = tokio::fs::remove_file(&part_path).await;
        return Err(AppError::Message(format!(
            "GGUF server rejected byte range (HTTP 416) for '{url}'; reset partial file"
        )));
    } else if resp.status() == reqwest::StatusCode::PARTIAL_CONTENT {
        if offset > 0 && !super::engine_installer::content_range_matches_offset(&resp, offset) {
            let _ = tokio::fs::remove_file(&part_path).await;
            return Err(AppError::Message(format!(
                "GGUF server returned mismatched Content-Range for offset {offset} on '{url}'; reset partial file"
            )));
        }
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
            &mut emit_dl,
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
            &mut emit_dl,
        )
        .await?;
    } else {
        return Err(AppError::Message(format!(
            "GGUF download failed with HTTP {} for '{url}'",
            resp.status()
        )));
    }

    if expected_size > 0 {
        let actual_len = tokio::fs::metadata(&part_path)
            .await
            .map(|m| m.len())
            .unwrap_or(0);
        if actual_len < expected_size {
            return Err(AppError::Message(format!(
                "GGUF stream ended early for '{url}': got {actual_len} of {expected_size} bytes"
            )));
        }
        if actual_len > expected_size {
            let _ = tokio::fs::remove_file(&part_path).await;
            return Err(AppError::Message(format!(
                "GGUF file size exceeded expected bytes for '{url}': got {actual_len}, expected {expected_size}"
            )));
        }
    }

    if let Some(expected) = expected_sha256 {
        let actual = sha256_file_hex_cancellable(&part_path, expected_size, cancel, |h, t| {
            on_progress(GgufTransferProgress::Verify(h, t));
        })
        .await?;
        if !actual.eq_ignore_ascii_case(expected) {
            let _ = tokio::fs::remove_file(&part_path).await;
            return Err(AppError::Message(format!(
                "GGUF checksum mismatch for {}: expected {expected}, got {actual}",
                final_path.display()
            )));
        }
    }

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

    let meta_client = build_metadata_http_client();
    let stream_client = build_streaming_http_client();
    let bases = default_hf_bases(bases_override);
    let clean_repo = validate_hf_repo_id(repo)?;

    on_progress(Some(18.0), &format!("Resolving GGUF files in {clean_repo}"));
    let (primary_base, files) =
        resolve_gguf_files(&meta_client, &bases, clean_repo, file_pattern, cancel).await?;

    let target_dir = managed_model_dir(model_id, recipe_id);
    tokio::fs::create_dir_all(&target_dir)
        .await
        .map_err(|e| AppError::io(&target_dir, e))?;

    let total_bytes: u64 = files.iter().map(|f| f.size).sum();
    let mut remaining_bytes: u64 = 0;
    for file in &files {
        let rel = validate_safe_rel_path(&file.path)?;
        let file_name = rel.rsplit('/').next().unwrap_or(rel);
        let final_path = target_dir.join(sanitize_slug(file_name));
        if sha256_sidecar_matches(&final_path, file.sha256.as_deref(), file.size) {
            continue;
        }
        let part_len = std::fs::metadata(final_path.with_extension("gguf.part"))
            .map(|m| m.len().min(file.size))
            .unwrap_or(0);
        remaining_bytes = remaining_bytes.saturating_add(file.size.saturating_sub(part_len));
    }
    if remaining_bytes > 0 {
        if let Some(avail) = available_disk_bytes(&target_dir) {
            let required = remaining_bytes.saturating_add(2 * GIB_BYTES);
            if avail < required {
                return Err(AppError::Message(format!(
                    "Insufficient local disk space in {}: need ~{:.1} GB (including 2 GB headroom), only {:.1} GB free",
                    target_dir.display(),
                    required as f64 / GIB_BYTES as f64,
                    avail as f64 / GIB_BYTES as f64
                )));
            }
        }
    }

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
        let retry_delays_ms = [500_u64, 1500, 3000];
        'bases: for base in &ordered_bases {
            let download_url = append_url_rel_path(base, &[clean_repo, "resolve", "main"], rel)?;
            let transfer_req = GgufTransferRequest {
                url: &download_url,
                final_path: &final_path,
                expected_size: file.size,
                expected_sha256: file.sha256.as_deref(),
                completed_before,
                total_all_bytes: total_bytes,
            };
            for attempt in 0..=retry_delays_ms.len() {
                match download_single_gguf_from_base(
                    &stream_client,
                    &transfer_req,
                    cancel,
                    &mut |ev| match ev {
                        GgufTransferProgress::Download(done, total) => {
                            let pct = if total > 0 {
                                Some((20.0 + ((done as f64) / (total as f64)) * 60.0).min(80.0))
                            } else {
                                None
                            };
                            let label = if total > 0 {
                                format!(
                                    "Downloading {safe_name} ({:.1} / {:.1} GB)",
                                    done as f64 / GIB_BYTES as f64,
                                    total as f64 / GIB_BYTES as f64
                                )
                            } else {
                                format!("Downloading {safe_name}")
                            };
                            on_progress(pct, &label);
                        }
                        GgufTransferProgress::Verify(hashed, shard_total) => {
                            let msg = if shard_total > 0 {
                                format!(
                                    "Verifying {safe_name} ({:.0}%)",
                                    ((hashed as f64 / shard_total as f64) * 100.0).min(100.0)
                                )
                            } else {
                                format!("Verifying {safe_name}")
                            };
                            let pct = (shard_total > 0).then(|| {
                                80.0 + ((hashed as f64 / shard_total as f64).min(1.0)) * 4.0
                            });
                            on_progress(pct, &msg);
                        }
                    },
                )
                .await
                {
                    Ok(()) => {
                        ok = true;
                        break 'bases;
                    }
                    Err(err) => {
                        if cancel.is_cancelled() {
                            return Err(err);
                        }
                        last_err = Some(err);
                        if attempt < retry_delays_ms.len() {
                            tokio::select! {
                                _ = cancel.cancelled() => {
                                    return Err(AppError::Message("Deploy cancelled by user".to_string()));
                                }
                                _ = tokio::time::sleep(Duration::from_millis(retry_delays_ms[attempt])) => {}
                            }
                        }
                    }
                }
            }
        }
        if !ok {
            return Err(last_err.unwrap_or_else(|| {
                AppError::Message(format!("Failed downloading GGUF shard '{rel}'"))
            }));
        }

        let part_path = final_path.with_extension("gguf.part");
        if part_path.exists() {
            rename_with_retry(&part_path, &final_path).await?;
        }
        if let Some(expected) = file.sha256.as_deref() {
            let sidecar = final_path.with_extension("gguf.sha256");
            let _ = tokio::fs::write(&sidecar, expected).await;
        }
        completed_before = completed_before.saturating_add(file.size);
    }

    first_shard_path.ok_or_else(|| {
        AppError::Message(format!("No GGUF shards were resolved for '{clean_repo}'"))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn collect_matching_gguf_prefers_single_shortest_match_when_unsplit() {
        let entries = vec![
            HfTreeEntry {
                entry_type: "file".to_string(),
                path: "Qwen3-8B-Q4_K_M-extra-imatrix.gguf".to_string(),
                size: 4_800_000_000,
                lfs: None,
            },
            HfTreeEntry {
                entry_type: "file".to_string(),
                path: "Qwen3-8B-Q4_K_M.gguf".to_string(),
                size: 4_700_000_000,
                lfs: None,
            },
        ];
        let unsplit = collect_matching_gguf(&entries, "*q4_k_m*.gguf");
        assert_eq!(unsplit.len(), 1);
        assert_eq!(unsplit[0].path, "Qwen3-8B-Q4_K_M.gguf");

        let split_entries = vec![
            HfTreeEntry {
                entry_type: "file".to_string(),
                path: "Model-Q4_K_M-00001-of-00002.gguf".to_string(),
                size: 2_500_000_000,
                lfs: None,
            },
            HfTreeEntry {
                entry_type: "file".to_string(),
                path: "Model-Q4_K_M-00002-of-00002.gguf".to_string(),
                size: 2_500_000_000,
                lfs: None,
            },
        ];
        let split = collect_matching_gguf(&split_entries, "*q4_k_m*.gguf");
        assert_eq!(split.len(), 2);
    }

    #[test]
    fn collect_matching_gguf_excludes_mmproj_separates_ud_shards_and_rejects_incomplete() {
        let entries = vec![
            HfTreeEntry {
                entry_type: "file".to_string(),
                path: "mmproj-model-f16.gguf".to_string(),
                size: 1_000_000,
                lfs: None,
            },
            HfTreeEntry {
                entry_type: "file".to_string(),
                path: "Model-Q4_K_M-00002-of-00002.gguf".to_string(),
                size: 2_000_000,
                lfs: None,
            },
            HfTreeEntry {
                entry_type: "file".to_string(),
                path: "Model-Q4_K_M-00001-of-00002.gguf".to_string(),
                size: 2_000_000,
                lfs: None,
            },
            HfTreeEntry {
                entry_type: "file".to_string(),
                path: "Model-UD-Q4_K_M-00001-of-00002.gguf".to_string(),
                size: 2_100_000,
                lfs: None,
            },
            HfTreeEntry {
                entry_type: "file".to_string(),
                path: "Model-UD-Q4_K_M-00002-of-00002.gguf".to_string(),
                size: 2_100_000,
                lfs: None,
            },
        ];
        let selected = collect_matching_gguf(&entries, "*q4_k_m*.gguf");
        assert_eq!(
            selected.iter().map(|f| f.path.as_str()).collect::<Vec<_>>(),
            vec![
                "Model-Q4_K_M-00001-of-00002.gguf",
                "Model-Q4_K_M-00002-of-00002.gguf"
            ]
        );

        let incomplete = vec![HfTreeEntry {
            entry_type: "file".to_string(),
            path: "Model-Q4_K_M-00001-of-00002.gguf".to_string(),
            size: 2_000_000,
            lfs: None,
        }];
        assert!(collect_matching_gguf(&incomplete, "*q4_k_m*.gguf").is_empty());

        let encoded = append_url_rel_path(
            "https://huggingface.co",
            &["org/repo+1", "resolve", "main"],
            "sub dir/Model Q4#1.gguf",
        )
        .expect("url");
        assert_eq!(
            encoded,
            "https://huggingface.co/org/repo+1/resolve/main/sub%20dir/Model%20Q4%231.gguf"
        );
    }
}
