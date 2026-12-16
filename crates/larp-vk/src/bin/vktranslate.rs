use anyhow::{Context, Result, bail};
use larp_vk::shader::{
    ShaderBridge, ShaderCache, TranslateOptions, execution_model_name, execution_models,
    extract_dxil_from_cache, list_files, validate_spirv,
};
use std::collections::BTreeMap;
use std::path::PathBuf;

struct Args {
    cache_in: PathBuf,
    cache_out: PathBuf,
    compiler: Option<PathBuf>,
    limit: usize,
    validate: bool,
    options: TranslateOptions,
}

fn find_on_path(name: &str) -> Option<PathBuf> {
    std::env::var_os("PATH").and_then(|paths| {
        std::env::split_paths(&paths)
            .map(|p| p.join(name))
            .find(|p| p.is_file())
    })
}

fn parse_args() -> Result<Args> {
    let mut cache_in = std::env::var_os("LARP_SHADER_CACHE").map(PathBuf::from);
    let mut cache_out = std::env::var_os("LARP_VK_SPIRV_CACHE")
        .map(PathBuf::from)
        .unwrap_or_else(|| std::env::temp_dir().join("larp-vk-spirv-cache"));
    let mut compiler = std::env::var_os("LARP_DXIL_SPIRV")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from);
    let mut limit = 64usize;
    let mut validate = false;
    let mut options = TranslateOptions::default();
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--cache" => cache_in = Some(PathBuf::from(it.next().context("--cache needs a path")?)),
            "--out-cache" => {
                cache_out = PathBuf::from(it.next().context("--out-cache needs a path")?)
            }
            "--compiler" => {
                compiler = Some(PathBuf::from(it.next().context("--compiler needs a path")?))
            }
            "--limit" => limit = it.next().context("--limit needs a number")?.parse()?,
            "--validate" => validate = true,
            "--direct" => options = TranslateOptions::direct(),
            "--bindless" => options = TranslateOptions::bindless_standard(),
            "-h" | "--help" => {
                println!(
                    "usage: vktranslate --cache <larp shader cache> [--out-cache <dir>] [--compiler <dxil-spirv>] [--limit N|0 for all] [--validate] [--bindless|--direct]"
                );
                std::process::exit(0);
            }
            other => bail!("unknown argument {other:?}"),
        }
    }
    Ok(Args {
        cache_in: cache_in.context("--cache is required (or set LARP_SHADER_CACHE)")?,
        cache_out,
        compiler,
        limit,
        validate,
        options,
    })
}

fn main() -> Result<()> {
    let args = parse_args()?;
    let bridge = match args.compiler {
        Some(path) => ShaderBridge::new(path),
        None => ShaderBridge::discover()?,
    };
    let validator = if args.validate {
        let path = std::env::var_os("LARP_SPIRV_VAL")
            .map(PathBuf::from)
            .or_else(|| find_on_path("spirv-val"))
            .context("--validate needs spirv-val on PATH or LARP_SPIRV_VAL")?;
        Some(path)
    } else {
        None
    };
    let cache = ShaderCache::new(&args.cache_out, bridge.clone());
    let feature_key = std::env::var("LARP_VK_SHADER_FEATURES")
        .unwrap_or_else(|_| "stage-a:vulkan1.3:wave32-default".into());
    let files = list_files(&args.cache_in)?;
    let target = if args.limit == 0 {
        files.len()
    } else {
        args.limit.min(files.len())
    };
    let step = (files.len() / target.max(1)).max(1);
    println!(
        "bridge={} layout={} files={} target={} cache={} validate={}",
        bridge.compiler().display(),
        args.options.cache_key(),
        files.len(),
        target,
        cache.root().display(),
        args.validate
    );
    let (mut ok, mut failed, mut skipped, mut hits) = (0usize, 0usize, 0usize, 0usize);
    let mut stages: BTreeMap<String, usize> = BTreeMap::new();
    let mut failures = Vec::new();
    let mut index = 0usize;
    while index < files.len() && ok + failed < target {
        let path = &files[index];
        index += step;
        let bytes = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
        let Some(dxil) = extract_dxil_from_cache(&bytes) else {
            skipped += 1;
            continue;
        };
        match cache.translate_dxil_with_options(dxil, &feature_key, args.options) {
            Ok(shader) => {
                if let Some(val) = &validator {
                    if let Err(e) = validate_spirv(val, &shader.spirv) {
                        failed += 1;
                        failures.push((path.display().to_string(), format!("{e:#}")));
                        continue;
                    }
                }
                if shader.cache_hit {
                    hits += 1;
                }
                let models = execution_models(&shader.spirv);
                if models.is_empty() {
                    stages
                        .entry("unknown".into())
                        .and_modify(|n| *n += 1)
                        .or_insert(1);
                } else {
                    for m in models {
                        stages
                            .entry(execution_model_name(m).into())
                            .and_modify(|n| *n += 1)
                            .or_insert(1);
                    }
                }
                ok += 1;
            }
            Err(e) => {
                failed += 1;
                failures.push((path.display().to_string(), format!("{e:#}")));
            }
        }
    }
    println!("translated={ok} failed={failed} skipped={skipped} cache_hits={hits}");
    println!(
        "stages: {}",
        stages
            .iter()
            .map(|(k, v)| format!("{k}={v}"))
            .collect::<Vec<_>>()
            .join(" ")
    );
    for (path, error) in failures.iter().take(10) {
        eprintln!("FAILED {path}: {error}");
    }
    if failed > 0 {
        bail!("{failed} shader(s) failed to translate to valid SPIR-V");
    }
    Ok(())
}
