use anyhow::{Context, Result, bail};
use larp_vk::replay::{FrameTrace, demo_trace, replay_frame, write_ppm};
use std::path::PathBuf;

fn main() -> Result<()> {
    let mut trace_path = None;
    let mut fixture_path = None;
    let mut capture_rgba = None;
    let mut out_trace = None;
    let mut width = None;
    let mut height = None;
    let mut device_name = String::from("auto");
    let mut out_path = None;
    let mut reference_rgba = None;
    let mut tolerance = 0u8;
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--trace" => {
                trace_path = Some(PathBuf::from(it.next().context("--trace needs a path")?))
            }
            "--make-fixture" => {
                fixture_path = Some(PathBuf::from(
                    it.next().context("--make-fixture needs a path")?,
                ))
            }
            "--capture-rgba" => {
                capture_rgba = Some(PathBuf::from(
                    it.next().context("--capture-rgba needs a path")?,
                ))
            }
            "--out-trace" => {
                out_trace = Some(PathBuf::from(
                    it.next().context("--out-trace needs a path")?,
                ))
            }
            "--width" => width = Some(it.next().context("--width needs a number")?.parse()?),
            "--height" => height = Some(it.next().context("--height needs a number")?.parse()?),
            "--device" => device_name = it.next().context("--device needs a name or index")?,
            "--out" => out_path = Some(PathBuf::from(it.next().context("--out needs a path")?)),
            "--reference-rgba" => {
                reference_rgba = Some(PathBuf::from(
                    it.next().context("--reference-rgba needs a path")?,
                ))
            }
            "--tolerance" => tolerance = it.next().context("--tolerance needs 0..255")?.parse()?,
            "-h" | "--help" => {
                println!(
                    "usage:\n  vkreplay --make-fixture <file.lvkt>\n  vkreplay --capture-rgba <frame.rgba> --width W --height H --out-trace <captured.lvkt>\n  vkreplay --trace <file.lvkt> [--device auto|nvidia|amd|N] [--out <frame.ppm>]\n           [--reference-rgba <frame.rgba>] [--tolerance <0..255>]"
                );
                return Ok(());
            }
            other => bail!("unknown argument {other:?}"),
        }
    }
    if let Some(path) = fixture_path {
        let trace = demo_trace();
        trace.write_to_file(&path)?;
        println!(
            "wrote {}x{} synthetic LVKT fixture {} ({} bytes)",
            trace.width,
            trace.height,
            path.display(),
            std::fs::metadata(&path)?.len()
        );
        if trace_path.is_none() && capture_rgba.is_none() {
            return Ok(());
        }
    }
    if let Some(path) = capture_rgba {
        let width = width.context("--capture-rgba needs --width")?;
        let height = height.context("--capture-rgba needs --height")?;
        let rgba = std::fs::read(&path).with_context(|| format!("read {}", path.display()))?;
        let trace = FrameTrace::from_captured_rgba(width, height, rgba)?;
        let out = out_trace.context("--capture-rgba needs --out-trace")?;
        trace.write_to_file(&out)?;
        println!(
            "wrote {}x{} captured-frame LVKT trace {} ({} bytes)",
            width,
            height,
            out.display(),
            std::fs::metadata(&out)?.len()
        );
        if trace_path.is_none() {
            return Ok(());
        }
    }
    let trace_path = trace_path.context("--trace is required")?;
    let trace = FrameTrace::read_from_file(&trace_path)?;
    let validation = std::env::var_os("LARP_VK_VALIDATION").is_some();
    let device = larp_vk::Device::new_headless(&device_name, validation)?;
    println!(
        "replaying {}x{} trace on {}",
        trace.width, trace.height, device.info.name
    );
    let out = replay_frame(&device, &trace)?;
    println!(
        "replay OK: {}x{} pixels, pipeline key {}",
        out.width, out.height, out.pipeline_key
    );
    if let Some(path) = out_path {
        write_ppm(&path, out.width, out.height, &out.rgba)?;
        println!("wrote {}", path.display());
    }
    if let Some(path) = reference_rgba {
        let reference = std::fs::read(&path).with_context(|| format!("read {}", path.display()))?;
        if reference.len() != out.rgba.len() {
            bail!(
                "reference has {} bytes, replay produced {} for {}x{}",
                reference.len(),
                out.rgba.len(),
                out.width,
                out.height
            );
        }
        let mut max_diff = 0u8;
        let mut over_tolerance = 0usize;
        let mut differing_channels = 0usize;
        for (a, b) in out.rgba.iter().zip(&reference) {
            let d = a.abs_diff(*b);
            if d != 0 {
                differing_channels += 1;
            }
            max_diff = max_diff.max(d);
            if d > tolerance {
                over_tolerance += 1;
            }
        }
        println!(
            "reference compare: {}x{} pixels, differing_channels={} max_diff={} tolerance={} over_tolerance={}",
            out.width, out.height, differing_channels, max_diff, tolerance, over_tolerance
        );
        if over_tolerance != 0 {
            bail!("replay differs from reference beyond tolerance {tolerance}");
        }
    }
    Ok(())
}
