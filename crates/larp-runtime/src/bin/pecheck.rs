//! Offline PE32+ inventory tool for the native Linux runtime bring-up.

use anyhow::{Context, Result, bail};
use larp_runtime::pe::RelocationKind;
use larp_runtime::{HostRegistry, LoadOptions, LoadedImage, PeImage};
use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

fn usage() -> ! {
    eprintln!("usage: pecheck --image <path> [--map] [--base <hex-or-decimal>] [--no-modules]");
    std::process::exit(2);
}

fn main() -> Result<()> {
    let mut image_path: Option<PathBuf> = None;
    let mut do_map = false;
    let mut base: Option<u64> = None;
    let mut list_modules = true;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--image" => image_path = Some(PathBuf::from(args.next().unwrap_or_else(|| usage()))),
            "--map" => do_map = true,
            "--no-modules" => list_modules = false,
            "--base" => {
                let raw = args.next().unwrap_or_else(|| usage());
                let parsed = if let Some(hex) = raw.strip_prefix("0x") {
                    u64::from_str_radix(hex, 16)
                } else {
                    raw.parse()
                }
                .with_context(|| format!("invalid base address {raw:?}"))?;
                base = Some(parsed);
                do_map = true;
            }
            "-h" | "--help" => usage(),
            other if image_path.is_none() => image_path = Some(PathBuf::from(other)),
            other => bail!("unexpected argument {other:?}"),
        }
    }
    let path = image_path.unwrap_or_else(|| usage());
    let bytes = std::fs::read(&path).with_context(|| format!("read {}", path.display()))?;
    let pe = PeImage::parse(&bytes).with_context(|| format!("parse {}", path.display()))?;
    let info = &pe.info;

    println!("image: {} ({} bytes)", path.display(), bytes.len());
    println!(
        "pe32+: machine={:#06x} image_base={:#x} size_of_image={:#x} headers={:#x} entry_rva={:#x} subsystem={}",
        info.machine,
        info.image_base,
        info.size_of_image,
        info.size_of_headers,
        info.entry_point_rva,
        info.subsystem
    );
    println!(
        "sections: {} | imports: {} | relocations: {} | tls: {} | runtime_functions: {}",
        info.sections.len(),
        info.imports.len(),
        info.relocations.len(),
        if info.tls.is_some() {
            "present"
        } else {
            "absent"
        },
        info.runtime_function_count
    );

    println!("section table:");
    for section in &info.sections {
        let mut perms = String::new();
        perms.push(if section.readable() { 'r' } else { '-' });
        perms.push(if section.writable() { 'w' } else { '-' });
        perms.push(if section.executable() { 'x' } else { '-' });
        println!(
            "  {:<8} rva={:#010x} vsize={:#x} raw={:#x}@{:#x} perms={perms}",
            section.name,
            section.virtual_address,
            section.virtual_size,
            section.size_of_raw_data,
            section.pointer_to_raw_data
        );
    }

    let present_dirs: Vec<String> = info
        .directories
        .iter()
        .enumerate()
        .filter(|(_, d)| d.present())
        .map(|(i, d)| format!("{i}:{:#x}+{:#x}", d.rva, d.size))
        .collect();
    println!("data directories (present): {}", present_dirs.join(" "));

    let mut per_module: BTreeMap<&str, Vec<String>> = BTreeMap::new();
    for import in &info.imports {
        let symbol = match (&import.name, import.ordinal) {
            (Some(name), _) => name.clone(),
            (None, Some(ordinal)) => format!("#{ordinal}"),
            _ => "#?".into(),
        };
        per_module.entry(&import.module).or_default().push(symbol);
    }
    if list_modules {
        println!(
            "import modules: {} ({} functions)",
            per_module.len(),
            info.imports.len()
        );
        for (module, symbols) in &per_module {
            let sample: Vec<&str> = symbols.iter().take(4).map(String::as_str).collect();
            let suffix = if symbols.len() > sample.len() {
                ", ..."
            } else {
                ""
            };
            println!(
                "  {module}: {} [{}]",
                symbols.len(),
                format!("{}{}", sample.join(", "), suffix)
            );
        }
    }

    let mut reloc_types: BTreeMap<&'static str, usize> = BTreeMap::new();
    let mut unsupported = BTreeSet::new();
    for relocation in &info.relocations {
        let name = relocation.kind.name();
        *reloc_types.entry(name).or_default() += 1;
        if let RelocationKind::Unsupported(code) = relocation.kind {
            unsupported.insert(code);
        }
    }
    let reloc_summary: Vec<String> = reloc_types
        .iter()
        .map(|(kind, count)| format!("{kind}={count}"))
        .collect();
    println!("relocation kinds: {}", reloc_summary.join(" "));
    if !unsupported.is_empty() {
        println!("unsupported relocation codes: {unsupported:?}");
    }

    if let Some(tls) = &info.tls {
        println!(
            "tls: dir={:#x}+{:#x} raw=[{:#x},{:#x}) index={:#x} callbacks={:#x} zero_fill={:#x}",
            tls.directory.rva,
            tls.directory.size,
            tls.start_address_of_raw_data,
            tls.end_address_of_raw_data,
            tls.address_of_index,
            tls.address_of_callbacks,
            tls.size_of_zero_fill
        );
    }

    if do_map {
        let mut options = LoadOptions::default();
        options.base = base;
        let registry = HostRegistry::new();
        let loaded = LoadedImage::load_with_options(&bytes, &registry, options)
            .with_context(|| format!("map {}", path.display()))?;
        println!(
            "mapped: base={:#x} preferred={:#x} delta={:#x} relocated={} mapped_size={:#x} entry={:?}",
            loaded.base(),
            info.image_base,
            loaded.relocations.delta,
            loaded.relocations.applied,
            loaded.mapped_size(),
            loaded.entry_point()
        );
        let resolved = loaded.imports().len();
        let registered = loaded.imports().iter().filter(|i| i.registered).count();
        println!(
            "imports resolved to thunks: {resolved} (registered handlers: {registered}, fallback: {})",
            resolved - registered
        );
        println!("entry point not executed (inventory only)");
    }
    Ok(())
}
