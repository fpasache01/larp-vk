//! Stage-A DXIL -> SPIR-V bridge and persistent SPIR-V cache.

use anyhow::{Context, Result, bail};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

pub const SPIRV_MAGIC: u32 = 0x0723_0203;
// v3 requires the larp-vk global-heap split patch in tools/dxil-spirv-bindless-global-heap.patch.
const CACHE_FORMAT: &[u8] = b"larp-vk-spirv-v3\0";

/// Translation settings that affect shader interfaces and therefore the cache key.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TranslateOptions {
    /// Use dxil-spirv's type-separated bindless descriptor model (sets 0..5 + push constants).
    pub bindless: bool,
}

impl Default for TranslateOptions {
    fn default() -> Self {
        Self::bindless_standard()
    }
}

impl TranslateOptions {
    pub fn bindless_standard() -> Self {
        Self { bindless: true }
    }

    pub fn direct() -> Self {
        Self { bindless: false }
    }

    pub fn cache_key(&self) -> &'static str {
        if self.bindless { "bindless" } else { "direct" }
    }
}

static TEMP_ID: AtomicU64 = AtomicU64::new(0);

fn temp_path(prefix: &str, ext: &str) -> PathBuf {
    let id = TEMP_ID.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!("{prefix}-{}-{id}.{ext}", std::process::id()))
}

fn is_spirv(bytes: &[u8]) -> bool {
    bytes.len() >= 20
        && bytes.len() % 4 == 0
        && u32::from_le_bytes(bytes[0..4].try_into().unwrap()) == SPIRV_MAGIC
}

/// Extracts a raw DXBC container from a cached shader entry (`VSH1` prefix + DXBC)
/// or accepts an already raw DXBC container.
pub fn extract_dxil_from_cache(bytes: &[u8]) -> Option<&[u8]> {
    if bytes.starts_with(b"DXBC") {
        return Some(bytes);
    }
    let off = bytes.windows(4).position(|w| w == b"DXBC")?;
    let rest = &bytes[off..];
    if rest.len() < 12 {
        return None;
    }
    let total = u32::from_le_bytes(rest[8..12].try_into().ok()?) as usize;
    if total >= 32 && total <= rest.len() {
        Some(&rest[..total])
    } else {
        Some(rest)
    }
}

#[derive(Debug, Clone)]
pub struct ShaderBridge {
    compiler: PathBuf,
}

impl ShaderBridge {
    pub fn new(compiler: impl Into<PathBuf>) -> Self {
        Self {
            compiler: compiler.into(),
        }
    }

    /// Resolve `LARP_DXIL_SPIRV`, then `dxil-spirv` on `PATH`.
    pub fn discover() -> Result<Self> {
        if let Some(path) = std::env::var_os("LARP_DXIL_SPIRV").filter(|v| !v.is_empty()) {
            return Ok(Self::new(path));
        }
        if let Some(paths) = std::env::var_os("PATH") {
            for dir in std::env::split_paths(&paths) {
                let candidate = dir.join("dxil-spirv");
                if candidate.is_file() {
                    return Ok(Self::new(candidate));
                }
            }
        }
        bail!("dxil-spirv compiler not found; set LARP_DXIL_SPIRV or add dxil-spirv to PATH")
    }

    pub fn compiler(&self) -> &Path {
        &self.compiler
    }

    /// Translate one raw DXIL/DXBC container to binary SPIR-V using the bindless layout.
    pub fn translate_dxil(&self, dxil: &[u8]) -> Result<Vec<u8>> {
        self.translate_dxil_with_options(dxil, TranslateOptions::default())
    }

    /// Translate one raw DXIL/DXBC container with explicit descriptor-layout options.
    pub fn translate_dxil_with_options(
        &self,
        dxil: &[u8],
        options: TranslateOptions,
    ) -> Result<Vec<u8>> {
        if !dxil.starts_with(b"DXBC") {
            bail!("input is not a DXBC/DXIL container");
        }
        let input = temp_path("larp-vk-shader-in", "dxbc");
        let output = temp_path("larp-vk-shader-out", "spv");
        fs::write(&input, dxil).with_context(|| format!("write {}", input.display()))?;
        let mut command = Command::new(&self.compiler);
        command.arg(&input);
        if options.bindless {
            command.arg("--bindless");
        }
        let result = command
            .arg("--output")
            .arg(&output)
            .output()
            .with_context(|| format!("run {}", self.compiler.display()));
        let _ = fs::remove_file(&input);
        let out = match result {
            Ok(out) => out,
            Err(e) => {
                let _ = fs::remove_file(&output);
                return Err(e);
            }
        };
        if !out.status.success() {
            let _ = fs::remove_file(&output);
            bail!(
                "dxil-spirv failed ({}): {}",
                out.status,
                String::from_utf8_lossy(&out.stderr).trim()
            );
        }
        let spirv = match fs::read(&output) {
            Ok(bytes) => bytes,
            Err(e) => {
                let _ = fs::remove_file(&output);
                return Err(e).with_context(|| format!("read {}", output.display()));
            }
        };
        let _ = fs::remove_file(&output);
        if !is_spirv(&spirv) {
            bail!(
                "dxil-spirv produced an invalid SPIR-V binary ({} bytes)",
                spirv.len()
            );
        }
        Ok(spirv)
    }
}

/// Run `spirv-val` on a SPIR-V binary.
pub fn validate_spirv(validator: &Path, spirv: &[u8]) -> Result<()> {
    let file = temp_path("larp-vk-spirv-val", "spv");
    fs::write(&file, spirv).with_context(|| format!("write {}", file.display()))?;
    let out = Command::new(validator).arg(&file).output();
    let _ = fs::remove_file(&file);
    let out = out.with_context(|| format!("run {}", validator.display()))?;
    if !out.status.success() {
        bail!(
            "spirv-val failed ({}): {}",
            out.status,
            String::from_utf8_lossy(&out.stderr).trim()
        );
    }
    Ok(())
}

/// Parse execution models from SPIR-V `OpEntryPoint` instructions.
pub fn execution_models(spirv: &[u8]) -> Vec<u32> {
    let mut models = Vec::new();
    if !is_spirv(spirv) {
        return models;
    }
    let mut i = 5usize;
    let words = spirv.len() / 4;
    while i < words {
        let word = u32::from_le_bytes(spirv[i * 4..i * 4 + 4].try_into().unwrap());
        let count = (word >> 16) as usize;
        let opcode = word & 0xffff;
        if count == 0 {
            break;
        }
        if opcode == 15 && i + 1 < words {
            let model = u32::from_le_bytes(spirv[(i + 1) * 4..(i + 2) * 4].try_into().unwrap());
            if !models.contains(&model) {
                models.push(model);
            }
        }
        i += count;
    }
    models
}

pub fn execution_model_name(model: u32) -> &'static str {
    match model {
        0 => "vertex",
        1 => "tess_control",
        2 => "tess_eval",
        3 => "geometry",
        4 => "fragment",
        5 => "compute",
        6 => "kernel",
        5268 => "task_nv",
        5269 => "mesh_nv",
        5364 => "task_ext",
        5365 => "mesh_ext",
        _ => "other",
    }
}

#[derive(Debug, Clone)]
pub struct CachedShader {
    pub key: String,
    pub spirv: Vec<u8>,
    pub cache_hit: bool,
}

/// Content-addressed SPIR-V cache keyed by DXIL source, bridge version, and target feature key.
#[derive(Debug, Clone)]
pub struct ShaderCache {
    root: PathBuf,
    bridge: ShaderBridge,
}

impl ShaderCache {
    pub fn new(root: impl Into<PathBuf>, bridge: ShaderBridge) -> Self {
        Self {
            root: root.into(),
            bridge,
        }
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn bridge(&self) -> &ShaderBridge {
        &self.bridge
    }

    /// Cache key for a DXIL container plus a device/feature fingerprint.
    pub fn key(dxil: &[u8], feature_key: &str) -> String {
        Self::key_with_options(dxil, feature_key, TranslateOptions::default())
    }

    /// Cache key including descriptor-layout translation options.
    pub fn key_with_options(dxil: &[u8], feature_key: &str, options: TranslateOptions) -> String {
        let mut hash = blake3::Hasher::new();
        hash.update(CACHE_FORMAT);
        hash.update(feature_key.as_bytes());
        hash.update(&[0]);
        hash.update(options.cache_key().as_bytes());
        hash.update(&[0]);
        hash.update(dxil);
        hash.finalize().to_hex().to_string()
    }

    pub fn entry_path(&self, key: &str) -> PathBuf {
        self.root.join(&key[..2]).join(format!("{key}.spv"))
    }

    pub fn translate_dxil(&self, dxil: &[u8], feature_key: &str) -> Result<CachedShader> {
        self.translate_dxil_with_options(dxil, feature_key, TranslateOptions::default())
    }

    pub fn translate_dxil_with_options(
        &self,
        dxil: &[u8],
        feature_key: &str,
        options: TranslateOptions,
    ) -> Result<CachedShader> {
        let key = Self::key_with_options(dxil, feature_key, options);
        let path = self.entry_path(&key);
        if let Ok(bytes) = fs::read(&path) {
            if is_spirv(&bytes) {
                return Ok(CachedShader {
                    key,
                    spirv: bytes,
                    cache_hit: true,
                });
            }
        }
        let spirv = self.bridge.translate_dxil_with_options(dxil, options)?;
        let dir = path.parent().context("cache entry has no parent")?;
        fs::create_dir_all(dir).with_context(|| format!("create {}", dir.display()))?;
        let tmp = temp_path("larp-vk-spirv-cache", "tmp");
        fs::write(&tmp, &spirv).with_context(|| format!("write {}", tmp.display()))?;
        fs::rename(&tmp, &path)
            .with_context(|| format!("move {} to {}", tmp.display(), path.display()))?;
        Ok(CachedShader {
            key,
            spirv,
            cache_hit: false,
        })
    }
}

/// Recursively list regular files under `root`.
pub fn list_files(root: &Path) -> Result<Vec<PathBuf>> {
    let mut out = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        for entry in
            fs::read_dir(&dir).with_context(|| format!("read directory {}", dir.display()))?
        {
            let entry = entry?;
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
            } else if path.is_file()
                && path
                    .file_name()
                    .is_none_or(|n| !n.to_string_lossy().starts_with('.'))
            {
                out.push(path);
            }
        }
    }
    out.sort();
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_dxbc_from_cache_entry_and_keeps_size() {
        let mut bytes = b"VSH1\x05\x00\x00\x00\x02\xb0\x00\x00".to_vec();
        let container = b"DXBC\x00\x00\x00\x00\x20\x00\x00\x00rest-of-container";
        bytes.extend_from_slice(container);
        let got = extract_dxil_from_cache(&bytes).unwrap();
        assert!(got.starts_with(b"DXBC"));
        assert_eq!(got.len(), container.len());
    }

    #[test]
    fn cache_key_depends_on_source_and_feature_fingerprint() {
        let a = ShaderCache::key(b"DXBCone", "nvidia");
        let b = ShaderCache::key(b"DXBCtwo", "nvidia");
        let c = ShaderCache::key(b"DXBCone", "radv");
        assert_eq!(a, ShaderCache::key(b"DXBCone", "nvidia"));
        assert_ne!(a, b);
        assert_ne!(a, c);
        assert_ne!(
            ShaderCache::key_with_options(
                b"DXBCone",
                "nvidia",
                TranslateOptions::bindless_standard()
            ),
            ShaderCache::key_with_options(b"DXBCone", "nvidia", TranslateOptions::direct())
        );
    }

    #[test]
    fn parses_entry_point_execution_models() {
        let mut spv = Vec::new();
        for word in [SPIRV_MAGIC, 0x0001_0000, 0, 0, 0] {
            spv.extend_from_slice(&word.to_le_bytes());
        }
        // OpEntryPoint model=4 Fragment, id=1, name="main"
        for word in [15u32 | (6u32 << 16), 4, 1, 0x6e69_616d, 0] {
            spv.extend_from_slice(&word.to_le_bytes());
        }
        assert!(is_spirv(&spv));
        assert_eq!(execution_models(&spv), vec![4]);
        assert_eq!(execution_model_name(4), "fragment");
    }
}
