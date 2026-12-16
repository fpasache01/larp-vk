use std::env;
use std::path::PathBuf;
use std::process::Command;

fn compile(source: &str, output: &str) {
    let out = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR"));
    let source = PathBuf::from(source);
    let target = out.join(output);
    println!("cargo:rerun-if-changed={}", source.display());
    let status = Command::new("glslangValidator")
        .args(["-V", "--target-env", "vulkan1.3"])
        .arg(&source)
        .arg("-o")
        .arg(&target)
        .status()
        .expect("run glslangValidator");
    assert!(
        status.success(),
        "glslangValidator failed for {}",
        source.display()
    );
}

fn main() {
    compile("shaders/pattern.comp", "pattern.spv");
    compile("shaders/image.comp", "image.spv");
    compile("shaders/triangle.vert", "triangle.vert.spv");
    compile("shaders/triangle.frag", "triangle.frag.spv");
    compile("shaders/pattern.vert", "pattern.vert.spv");
    compile("shaders/pattern.frag", "pattern.frag.spv");
    compile("shaders/bindless.comp", "bindless.comp.spv");
    compile("shaders/dynamic.comp", "dynamic.comp.spv");
    compile("shaders/replay.vert", "replay.vert.spv");
    compile("shaders/replay.frag", "replay.frag.spv");
    compile("shaders/mesh.task", "mesh.task.spv");
    compile("shaders/mesh.mesh", "mesh.mesh.spv");
    compile("shaders/texel.comp", "texel.comp.spv");
}
