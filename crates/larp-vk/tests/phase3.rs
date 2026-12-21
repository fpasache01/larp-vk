use anyhow::{Result, anyhow};
use ash::vk;
use larp_vk::barrier::{LayoutTracker, record_transition};
use larp_vk::descriptors::BindlessHeap;
use larp_vk::format::{self, DxgiFormat};
use larp_vk::pipeline::{PipelineCache, PipelineLayout, create_shader_module, pipeline_key};
use larp_vk::reflection::{ArraySize, reflect};
use larp_vk::resources::{GpuAllocator, GpuBuffer, GpuImage, MemoryClass, copy_image_to_buffer};
use larp_vk::shader::{
    ShaderBridge, ShaderCache, execution_model_name, execution_models, extract_dxil_from_cache,
    list_files, validate_spirv,
};
use larp_vk::{Device, PATTERN_FRAG_SPV, PATTERN_VERT_SPV};
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::CStr;
use std::path::{Path, PathBuf};

fn find_on_path(name: &str) -> Option<PathBuf> {
    std::env::var_os("PATH").and_then(|paths| {
        std::env::split_paths(&paths)
            .map(|p| p.join(name))
            .find(|p| p.is_file())
    })
}

fn shader_cache_root() -> Option<PathBuf> {
    let path = PathBuf::from(std::env::var_os("LARP_SHADER_CACHE").filter(|v| !v.is_empty())?);
    path.is_dir().then_some(path)
}

fn compiler() -> Option<PathBuf> {
    if let Some(path) = std::env::var_os("LARP_DXIL_SPIRV").filter(|v| !v.is_empty()) {
        return Some(PathBuf::from(path));
    }
    find_on_path("dxil-spirv")
}

#[test]
fn translates_representative_cached_shaders_to_valid_spirv() {
    let Some(root) = shader_cache_root() else {
        eprintln!("skip: no local shader cache; set LARP_SHADER_CACHE");
        return;
    };
    let Some(compiler) = compiler() else {
        eprintln!("skip: dxil-spirv not found; set LARP_DXIL_SPIRV");
        return;
    };
    let validator = std::env::var_os("LARP_SPIRV_VAL")
        .map(PathBuf::from)
        .or_else(|| find_on_path("spirv-val"))
        .expect("spirv-val is required for the Phase 3 oracle test");
    let validation = std::env::var_os("LARP_VK_VALIDATION").is_some();
    let mut vk_devices = Vec::new();
    for requested in ["nvidia", "amd"] {
        if let Ok(device) = larp_vk::Device::new_headless(requested, validation) {
            println!(
                "{} shader features: {}",
                device.info.name,
                device.shader_feature_key()
            );
            vk_devices.push(device);
        }
    }

    let files = list_files(&root).expect("list shader cache");
    assert!(files.len() > 1000);
    let out = std::env::temp_dir().join(format!("larp-vk-phase3-cache-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&out);
    let cache = ShaderCache::new(&out, ShaderBridge::new(&compiler));
    let target = 120usize.min(files.len());
    let step = (files.len() / target).max(1);
    let mut stages: BTreeMap<String, usize> = BTreeMap::new();
    let mut binding_kinds: BTreeMap<&'static str, usize> = BTreeMap::new();
    let (mut ok, mut skipped) = (0usize, 0usize);
    let (mut total_bindings, mut runtime_bindings, mut push_constant_blocks) =
        (0usize, 0usize, 0usize);
    let mut binding_sets = BTreeSet::new();
    let mut failures: Vec<String> = Vec::new();
    let mut checked_cache = false;
    let mut index = 0usize;
    while index < files.len() && ok + failures.len() < target {
        let path = &files[index];
        index += step;
        let bytes = std::fs::read(path).expect("read cache entry");
        let Some(dxil) = extract_dxil_from_cache(&bytes) else {
            skipped += 1;
            continue;
        };
        match cache.translate_dxil(dxil, "phase3-test:vulkan1.3:wave32") {
            Ok(shader) => {
                if let Err(e) = validate_spirv(&validator, &shader.spirv) {
                    failures.push(format!("{}: {e:#}", path.display()));
                    continue;
                }
                if !checked_cache {
                    let again = cache
                        .translate_dxil(dxil, "phase3-test:vulkan1.3:wave32")
                        .expect("cached translate");
                    assert!(
                        again.cache_hit,
                        "second translation should come from disk cache"
                    );
                    assert_eq!(again.spirv, shader.spirv);
                    checked_cache = true;
                }
                let models = execution_models(&shader.spirv);
                assert!(!models.is_empty(), "no OpEntryPoint in translated SPIR-V");
                for m in models {
                    *stages.entry(execution_model_name(m).into()).or_default() += 1;
                }
                let reflection = reflect(&shader.spirv)
                    .unwrap_or_else(|e| panic!("reflection failed for {}: {e:#}", path.display()));
                assert!(!reflection.entry_points.is_empty());
                let reflected_models: BTreeSet<u32> = reflection
                    .entry_points
                    .iter()
                    .map(|e| e.execution_model)
                    .collect();
                let translated_models: BTreeSet<u32> =
                    execution_models(&shader.spirv).into_iter().collect();
                assert_eq!(reflected_models, translated_models);
                for b in &reflection.bindings {
                    total_bindings += 1;
                    binding_sets.insert(b.set);
                    *binding_kinds.entry(b.kind.name()).or_default() += 1;
                    if matches!(b.array, ArraySize::Runtime) {
                        runtime_bindings += 1;
                    }
                }
                for block in &reflection.push_constants {
                    assert_eq!(
                        block.size,
                        Some(larp_vk::descriptors::BINDLESS_ROOT_PARAMETERS_BYTES),
                        "unexpected root-constant block size in {}",
                        path.display()
                    );
                }
                push_constant_blocks += reflection.push_constants.len();
                let words = ash::util::read_spv(&mut std::io::Cursor::new(&shader.spirv))
                    .expect("SPIR-V words");
                for device in &vk_devices {
                    let info = ash::vk::ShaderModuleCreateInfo::default().code(&words);
                    // SAFETY: the device is live and the words come from spirv-val-validated SPIR-V.
                    let module = unsafe {
                        device
                            .device
                            .create_shader_module(&info, None)
                            .unwrap_or_else(|e| {
                                panic!("{} rejected {}: {e:?}", device.info.name, path.display())
                            })
                    };
                    // SAFETY: module is no longer used.
                    unsafe { device.device.destroy_shader_module(module, None) };
                }
                ok += 1;
            }
            Err(e) => failures.push(format!("{}: {e:#}", path.display())),
        }
    }
    println!(
        "translated {ok} shaders, skipped {skipped}, failures {}; stages: {:?}",
        failures.len(),
        stages
    );
    println!(
        "reflected {total_bindings} bindings ({runtime_bindings} runtime-array, {push_constant_blocks} push-constant blocks) in sets {:?}: {:?}",
        binding_sets, binding_kinds
    );
    for f in failures.iter().take(10) {
        eprintln!("FAILED {f}");
    }
    assert!(
        failures.is_empty(),
        "{} of {} shaders failed",
        failures.len(),
        ok + failures.len()
    );
    assert!(
        ok >= 100,
        "expected at least 100 translated shaders, got {ok}"
    );
    assert!(stages.get("fragment").copied().unwrap_or(0) > 0);
    assert!(stages.get("compute").copied().unwrap_or(0) > 0);
    assert!(stages.get("vertex").copied().unwrap_or(0) > 0);
    assert!(stages.get("mesh_ext").copied().unwrap_or(0) > 0);
    assert!(
        total_bindings > 100,
        "expected reflected descriptor bindings"
    );
    assert!(
        runtime_bindings > 0,
        "expected bindless runtime descriptor arrays"
    );
    assert!(
        push_constant_blocks > 0,
        "expected root-constant push blocks"
    );
    assert!(
        binding_sets
            .iter()
            .all(|s| *s < larp_vk::descriptors::BINDLESS_SET_COUNT as u32),
        "bindless shader uses descriptor sets outside the heap model: {binding_sets:?}"
    );
    assert!(binding_kinds.contains_key("sampled-image"));
    assert!(binding_kinds.contains_key("uniform-buffer"));
    let _ = std::fs::remove_dir_all(Path::new(&out));
}

fn expected_pattern(width: u32, height: u32) -> Vec<u8> {
    let mut pixels = Vec::with_capacity((width * height * 4) as usize);
    for y in 0..height {
        for x in 0..width {
            let h = (x * 73 + y * 151 + ((x * y) >> 3)) & 7;
            pixels.push(if h & 1 != 0 { 255 } else { 0 });
            pixels.push(if h & 2 != 0 { 255 } else { 0 });
            pixels.push(if h & 4 != 0 { 255 } else { 0 });
            pixels.push(255);
        }
    }
    pixels
}

fn render_known_pattern(device: &Device) -> Result<Vec<u8>> {
    const W: u32 = 64;
    const H: u32 = 64;
    let info = *format::info(DxgiFormat::R8G8B8A8Unorm).unwrap();
    let props = device.format_properties(info.vk);
    let need = vk::FormatFeatureFlags::COLOR_ATTACHMENT | vk::FormatFeatureFlags::TRANSFER_SRC;
    assert!(
        props.optimal_tiling_features.contains(need),
        "{} lacks {need:?} for {:?}",
        device.info.name,
        info.vk
    );
    let mut alloc = GpuAllocator::new(device);
    let extent = vk::Extent3D {
        width: W,
        height: H,
        depth: 1,
    };
    let image = GpuImage::new(
        device,
        &mut alloc,
        info,
        extent,
        vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
        1,
        1,
    )?;
    let view = image.create_view(vk::ImageViewType::TYPE_2D, 0, 1, 0, 1)?;
    let readback = GpuBuffer::new(
        device,
        &mut alloc,
        (W * H * 4) as u64,
        vk::BufferUsageFlags::TRANSFER_DST,
        MemoryClass::Readback,
    )?;

    let vert_words = ash::util::read_spv(&mut std::io::Cursor::new(PATTERN_VERT_SPV))?;
    let frag_words = ash::util::read_spv(&mut std::io::Cursor::new(PATTERN_FRAG_SPV))?;
    // SAFETY: shader words are valid SPIR-V and the device is live.
    let (vert, frag) = unsafe {
        (
            device.device.create_shader_module(
                &vk::ShaderModuleCreateInfo::default().code(&vert_words),
                None,
            )?,
            device.device.create_shader_module(
                &vk::ShaderModuleCreateInfo::default().code(&frag_words),
                None,
            )?,
        )
    };
    let entry = CStr::from_bytes_with_nul(b"main\0").unwrap();
    let stages = [
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(vert)
            .name(entry),
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(frag)
            .name(entry),
    ];
    // SAFETY: empty pipeline layout create info is valid.
    let pipeline_layout = unsafe {
        device
            .device
            .create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default(), None)?
    };
    let vertex_input = vk::PipelineVertexInputStateCreateInfo::default();
    let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
    let viewport_state = vk::PipelineViewportStateCreateInfo::default()
        .viewport_count(1)
        .scissor_count(1);
    let raster = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(vk::PolygonMode::FILL)
        .cull_mode(vk::CullModeFlags::NONE)
        .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
        .line_width(1.0);
    let multisample = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(vk::SampleCountFlags::TYPE_1);
    let attachment = vk::PipelineColorBlendAttachmentState::default()
        .blend_enable(false)
        .color_write_mask(vk::ColorComponentFlags::RGBA);
    let blend = vk::PipelineColorBlendStateCreateInfo::default()
        .attachments(std::slice::from_ref(&attachment));
    let dynamic_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);
    let mut rendering = vk::PipelineRenderingCreateInfo::default()
        .color_attachment_formats(std::slice::from_ref(&info.vk));
    let pipeline_info = vk::GraphicsPipelineCreateInfo::default()
        .stages(&stages)
        .vertex_input_state(&vertex_input)
        .input_assembly_state(&input_assembly)
        .viewport_state(&viewport_state)
        .rasterization_state(&raster)
        .multisample_state(&multisample)
        .color_blend_state(&blend)
        .dynamic_state(&dynamic)
        .layout(pipeline_layout)
        .push_next(&mut rendering);
    // SAFETY: all referenced pipeline state structs are live through this call.
    let pipeline = unsafe {
        device
            .device
            .create_graphics_pipelines(vk::PipelineCache::null(), &[pipeline_info], None)
    }
    .map_err(|(_, e)| anyhow!("create pattern pipeline on {}: {e:?}", device.info.name))?[0];

    let pool = device.create_command_pool()?;
    let command = device.allocate_one(pool)?;
    let mut tracker = LayoutTracker::new();
    let range = image.subresource_range(0, 1, 0, 1, info.aspect);
    // SAFETY: command buffer is freshly allocated and all handles belong to the device.
    unsafe {
        device.device.begin_command_buffer(
            command,
            &vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
        )?;
        record_transition(
            device,
            command,
            &mut tracker,
            image.image,
            range,
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            vk::PipelineStageFlags2::TOP_OF_PIPE,
            vk::AccessFlags2::NONE,
            vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
            vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
        );
        let clear = vk::ClearValue {
            color: vk::ClearColorValue {
                float32: [0.0, 0.0, 0.0, 1.0],
            },
        };
        let color_attachment = vk::RenderingAttachmentInfo::default()
            .image_view(view)
            .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .clear_value(clear);
        let area = vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: vk::Extent2D {
                width: W,
                height: H,
            },
        };
        let rendering_info = vk::RenderingInfo::default()
            .render_area(area)
            .layer_count(1)
            .color_attachments(std::slice::from_ref(&color_attachment));
        device.device.cmd_begin_rendering(command, &rendering_info);
        let viewport = vk::Viewport {
            x: 0.0,
            y: 0.0,
            width: W as f32,
            height: H as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        };
        device.device.cmd_set_viewport(command, 0, &[viewport]);
        device.device.cmd_set_scissor(command, 0, &[area]);
        device
            .device
            .cmd_bind_pipeline(command, vk::PipelineBindPoint::GRAPHICS, pipeline);
        device.device.cmd_draw(command, 3, 1, 0, 0);
        device.device.cmd_end_rendering(command);
        record_transition(
            device,
            command,
            &mut tracker,
            image.image,
            range,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
            vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
            vk::PipelineStageFlags2::TRANSFER,
            vk::AccessFlags2::TRANSFER_READ,
        );
        copy_image_to_buffer(device, command, &image, readback.buffer, 0, 1, 0);
        device.device.end_command_buffer(command)?;
    }
    device.submit_single(command)?;
    let pixels = readback.map_read::<u8>()?.to_vec();
    readback.unmap();
    // SAFETY: queue is idle after submit_single and these objects are no longer in use.
    unsafe {
        device.device.destroy_command_pool(pool, None);
        device.device.destroy_pipeline(pipeline, None);
        device.device.destroy_pipeline_layout(pipeline_layout, None);
        device.device.destroy_shader_module(vert, None);
        device.device.destroy_shader_module(frag, None);
        device.device.destroy_image_view(view, None);
    }
    readback.destroy();
    image.destroy();
    Ok(pixels)
}

#[test]
fn standalone_known_pattern_renders_identically_on_both_gpus() {
    let validation = std::env::var_os("LARP_VK_VALIDATION").is_some();
    let expected = expected_pattern(64, 64);
    let mut outputs = Vec::new();
    for requested in ["nvidia", "amd"] {
        let device = match Device::new_headless(requested, validation) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("skip {requested}: {e:#}");
                continue;
            }
        };
        let pixels = render_known_pattern(&device)
            .unwrap_or_else(|e| panic!("pattern render on {} failed: {e:#}", device.info.name));
        if let Some((i, (got, want))) = pixels
            .iter()
            .zip(&expected)
            .enumerate()
            .find(|(_, (g, w))| g != w)
        {
            let pixel = i / 4;
            panic!(
                "{} pattern mismatch at pixel ({}, {}) channel {}: got {got}, expected {want}",
                device.info.name,
                pixel % 64,
                pixel / 64,
                i % 4
            );
        }
        println!(
            "{} standalone 64x64 pattern render exactly matches CPU oracle",
            device.info.name
        );
        outputs.push((device.info.name.clone(), pixels));
    }
    assert!(
        !outputs.is_empty(),
        "no Vulkan GPU available for pattern test"
    );
    if outputs.len() == 2 {
        assert_eq!(
            outputs[0].1, outputs[1].1,
            "NVIDIA and RADV pattern outputs differ"
        );
        println!("NVIDIA and RADV standalone pattern outputs are byte-identical");
    }
}

#[test]
fn real_compute_shaders_create_pipelines_on_both_gpus() {
    let Some(root) = shader_cache_root() else {
        eprintln!("skip: no local shader cache; set LARP_SHADER_CACHE");
        return;
    };
    let Some(compiler) = compiler() else {
        eprintln!("skip: dxil-spirv not found; set LARP_DXIL_SPIRV");
        return;
    };
    let validator = std::env::var_os("LARP_SPIRV_VAL")
        .map(PathBuf::from)
        .or_else(|| find_on_path("spirv-val"))
        .expect("spirv-val is required for the compute pipeline test");
    let validation = std::env::var_os("LARP_VK_VALIDATION").is_some();
    let files = list_files(&root).expect("list shader cache");
    let out =
        std::env::temp_dir().join(format!("larp-vk-phase4-pipe-cache-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&out);
    let cache = ShaderCache::new(&out, ShaderBridge::new(&compiler));

    let mut devices = Vec::new();
    for requested in ["nvidia", "amd"] {
        if let Ok(device) = Device::new_headless(requested, validation) {
            let heap = BindlessHeap::new(&device, 64).expect("bindless heap");
            let layout = PipelineLayout::bindless(&device, &heap, vk::ShaderStageFlags::COMPUTE)
                .expect("bindless pipeline layout");
            let pipelines = PipelineCache::new(&device).expect("pipeline cache");
            devices.push((device, heap, layout, pipelines));
        }
    }
    assert!(!devices.is_empty(), "no Vulkan GPU available");
    let target = 6usize;
    let mut created = vec![0usize; devices.len()];
    let mut found = 0usize;
    let step = (files.len() / 240).max(1);
    let mut index = 0usize;
    while index < files.len() && found < target {
        let path = &files[index];
        index += step;
        let bytes = std::fs::read(path).expect("read cache entry");
        let Some(dxil) = extract_dxil_from_cache(&bytes) else {
            continue;
        };
        let shader = match cache.translate_dxil(dxil, "phase4-real-compute-pipelines:bindless") {
            Ok(s) => s,
            Err(e) => panic!("translate {}: {e:#}", path.display()),
        };
        let reflection = reflect(&shader.spirv).expect("reflect");
        if !reflection
            .entry_points
            .iter()
            .any(|e| e.execution_model == 5)
        {
            continue;
        }
        validate_spirv(&validator, &shader.spirv).expect("spirv-val");
        for (slot, (device, _heap, layout, pipelines)) in devices.iter_mut().enumerate() {
            let module = create_shader_module(device, &shader.spirv)
                .unwrap_or_else(|e| panic!("{} shader module: {e:#}", device.info.name));
            let stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(module)
                .name(c"main");
            let info = vk::ComputePipelineCreateInfo::default()
                .stage(stage)
                .layout(layout.handle);
            let feature_key = device.shader_feature_key();
            let key = pipeline_key(&[
                b"phase4-real-compute-v1",
                &shader.spirv,
                feature_key.as_bytes(),
            ]);
            let (pipeline, hit) = pipelines
                .get_or_create_compute(device, key, info)
                .unwrap_or_else(|e| {
                    panic!(
                        "{} create compute pipeline for {}: {e:#}",
                        device.info.name,
                        path.display()
                    )
                });
            assert!(!hit);
            assert_ne!(pipeline, vk::Pipeline::null());
            // SAFETY: pipeline owns its compiled module now.
            unsafe { device.device.destroy_shader_module(module, None) };
            created[slot] += 1;
        }
        found += 1;
        println!(
            "  real compute pipeline {} on {} GPUs: sets {:?}",
            &shader.key[..12],
            devices.len(),
            reflection
                .bindings
                .iter()
                .map(|b| b.set)
                .collect::<BTreeSet<_>>()
        );
    }
    println!("real compute pipelines created: {found} shaders -> {created:?}");
    assert_eq!(found, target, "not enough sample compute shaders found");
    assert!(created.iter().all(|&n| n == target));
    for (device, heap, layout, pipelines) in devices {
        pipelines.destroy(&device);
        layout.destroy(&device);
        heap.destroy(&device);
    }
    let _ = std::fs::remove_dir_all(Path::new(&out));
}
