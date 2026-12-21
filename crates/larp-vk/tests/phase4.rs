use anyhow::{Context, Result};
use ash::vk;
use larp_vk::barrier::{LayoutTracker, record_buffer_transition, record_transition};
use larp_vk::descriptors::{
    BindlessHeap, DescriptorAllocator, DescriptorBindingSpec, DescriptorSetLayout, write_buffer,
    write_storage_image,
};
use larp_vk::format::{self, DxgiFormat};
use larp_vk::pipeline::{
    PipelineCache, PipelineLayout, cmd_push_constants, create_shader_module, pipeline_key,
};
use larp_vk::reflection::{ArraySize, DescriptorKind, reflect};
use larp_vk::replay::{
    FrameTrace, TraceDraw, TracePipeline, TraceTexture, replay_frame, write_ppm,
};
use larp_vk::resources::{
    GpuAllocator, GpuBuffer, GpuImage, MemoryClass, copy_buffer_to_buffer, copy_buffer_to_image,
    copy_image_to_buffer,
};
use larp_vk::{
    BINDLESS_COMP_SPV, DYNAMIC_COMP_SPV, Device, MESH_SPV, MESH_TASK_SPV, PATTERN_FRAG_SPV,
    REPLAY_FRAG_SPV, REPLAY_VERT_SPV, TEXEL_COMP_SPV,
};

fn validation() -> bool {
    std::env::var_os("LARP_VK_VALIDATION").is_some()
}

fn pattern_rgba(width: u32, height: u32) -> Vec<u8> {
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

fn assert_bytes_eq(label: &str, actual: &[u8], expected: &[u8]) {
    if let Some((i, (a, e))) = actual
        .iter()
        .zip(expected)
        .enumerate()
        .find(|(_, (a, e))| a != e)
    {
        panic!(
            "{label}: byte {i} (pixel {}, channel {}) got {a}, expected {e}",
            i / 4,
            i % 4
        );
    }
    assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
}

fn bytes_u32(words: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for word in words {
        out.extend_from_slice(&word.to_le_bytes());
    }
    out
}

fn bindless_roundtrip(device: &Device) -> Result<()> {
    const W: u32 = 64;
    const H: u32 = 32;
    let reflection = reflect(BINDLESS_COMP_SPV)?;
    assert_eq!(reflection.entry_points[0].execution_model, 5);
    assert_eq!(reflection.push_constants.len(), 1);
    assert_eq!(reflection.push_constants[0].size, Some(32));
    let sets: Vec<u32> = reflection.bindings.iter().map(|b| b.set).collect();
    assert!(sets.contains(&0) && sets.contains(&2) && sets.contains(&3) && sets.contains(&5));
    assert!(
        reflection
            .bindings
            .iter()
            .all(|b| matches!(b.array, ArraySize::Runtime))
    );
    assert!(
        reflection
            .bindings
            .iter()
            .any(|b| b.kind == DescriptorKind::SampledImage)
    );
    assert!(
        reflection
            .bindings
            .iter()
            .any(|b| b.kind == DescriptorKind::StorageImage)
    );
    assert!(
        reflection
            .bindings
            .iter()
            .any(|b| b.kind == DescriptorKind::UniformBuffer)
    );

    let info = *format::info(DxgiFormat::R8G8B8A8Unorm).unwrap();
    let input_pixels = pattern_rgba(W, H);
    let mut alloc = GpuAllocator::new(device);
    let extent = vk::Extent3D {
        width: W,
        height: H,
        depth: 1,
    };
    let input_stage = GpuBuffer::new(
        device,
        &mut alloc,
        input_pixels.len() as u64,
        vk::BufferUsageFlags::TRANSFER_SRC,
        MemoryClass::Staging,
    )?;
    input_stage
        .map_write::<u8>()?
        .copy_from_slice(&input_pixels);
    input_stage.unmap();
    let input_image = GpuImage::new(
        device,
        &mut alloc,
        info,
        extent,
        vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
        1,
        1,
    )?;
    let input_view = input_image.create_view(vk::ImageViewType::TYPE_2D, 0, 1, 0, 1)?;
    let output_image = GpuImage::new(
        device,
        &mut alloc,
        info,
        extent,
        vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::TRANSFER_SRC,
        1,
        1,
    )?;
    let output_view = output_image.create_view(vk::ImageViewType::TYPE_2D, 0, 1, 0, 1)?;
    let readback = GpuBuffer::new(
        device,
        &mut alloc,
        (W * H * 4) as u64,
        vk::BufferUsageFlags::TRANSFER_DST,
        MemoryClass::Readback,
    )?;
    let mut ubo_bytes = Vec::new();
    for value in [1.0f32; 4] {
        ubo_bytes.extend_from_slice(&value.to_le_bytes());
    }
    let ubo = GpuBuffer::new(
        device,
        &mut alloc,
        ubo_bytes.len() as u64,
        vk::BufferUsageFlags::UNIFORM_BUFFER,
        MemoryClass::Staging,
    )?;
    ubo.map_write::<u8>()?.copy_from_slice(&ubo_bytes);
    ubo.unmap();
    let sampler_info = vk::SamplerCreateInfo::default()
        .mag_filter(vk::Filter::NEAREST)
        .min_filter(vk::Filter::NEAREST)
        .mipmap_mode(vk::SamplerMipmapMode::NEAREST);
    // SAFETY: valid sampler create info.
    let sampler = unsafe { device.device.create_sampler(&sampler_info, None)? };

    let heap = BindlessHeap::new(device, 16)?;
    heap.sampled_image(device, 3, input_view)?;
    heap.sampler(device, 2, sampler)?;
    heap.storage_image(device, 5, output_view)?;
    heap.uniform_buffer(device, 1, ubo.buffer, 0, 16)?;

    let pipeline_layout = PipelineLayout::bindless(device, &heap, vk::ShaderStageFlags::COMPUTE)?;
    let shader = create_shader_module(device, BINDLESS_COMP_SPV)?;
    let entry = c"main";
    let stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(shader)
        .name(entry);
    let pipeline_info = vk::ComputePipelineCreateInfo::default()
        .stage(stage)
        .layout(pipeline_layout.handle);
    let mut cache = PipelineCache::new(device)?;
    let key = pipeline_key(&[b"phase4-bindless-comp", BINDLESS_COMP_SPV]);
    let (pipeline, first_hit) = cache.get_or_create_compute(device, &key, pipeline_info)?;
    assert!(!first_hit);
    let (pipeline_again, second_hit) = cache.get_or_create_compute(device, &key, pipeline_info)?;
    assert!(second_hit);
    assert_eq!(pipeline, pipeline_again);
    assert_eq!(cache.compute_count(), 1);

    // Persist the driver cache blob, reload it into a fresh cache, and verify that
    // pipelines can still be created through the reloaded cache.
    let cache_path = std::env::temp_dir().join(format!(
        "larp-vk-pipeline-cache-{}-{}.bin",
        std::process::id(),
        blake3::hash(device.info.name.as_bytes()).to_hex()
    ));
    cache.save_to_file(device, &cache_path)?;
    assert!(cache_path.is_file());
    let mut reloaded = PipelineCache::load_from_file(device, &cache_path)?;
    let _ = std::fs::remove_file(&cache_path);
    let (reloaded_pipeline, reloaded_hit) =
        reloaded.get_or_create_compute(device, &key, pipeline_info)?;
    assert!(!reloaded_hit);
    assert_ne!(reloaded_pipeline, vk::Pipeline::null());
    assert_eq!(reloaded.compute_count(), 1);
    reloaded.destroy(device);

    // SAFETY: the pipeline compiled the module; the module is no longer used.
    unsafe { device.device.destroy_shader_module(shader, None) };

    let pool = device.create_command_pool()?;
    let command = device.allocate_one(pool)?;
    let mut tracker = LayoutTracker::new();
    let input_range = input_image.subresource_range(0, 1, 0, 1, info.aspect);
    let output_range = output_image.subresource_range(0, 1, 0, 1, info.aspect);
    let push = bytes_u32(&[3, 2, 5, 1, 0, 0, 0, 0]);
    // SAFETY: command buffer is freshly allocated and all objects belong to this device.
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
            input_image.image,
            input_range,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            vk::PipelineStageFlags2::TOP_OF_PIPE,
            vk::AccessFlags2::NONE,
            vk::PipelineStageFlags2::TRANSFER,
            vk::AccessFlags2::TRANSFER_WRITE,
        );
        copy_buffer_to_image(device, command, input_stage.buffer, &input_image, 0, 1, 0);
        record_transition(
            device,
            command,
            &mut tracker,
            input_image.image,
            input_range,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            vk::PipelineStageFlags2::TRANSFER,
            vk::AccessFlags2::TRANSFER_WRITE,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_READ,
        );
        record_transition(
            device,
            command,
            &mut tracker,
            output_image.image,
            output_range,
            vk::ImageLayout::GENERAL,
            vk::PipelineStageFlags2::TOP_OF_PIPE,
            vk::AccessFlags2::NONE,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_WRITE,
        );
        device
            .device
            .cmd_bind_pipeline(command, vk::PipelineBindPoint::COMPUTE, pipeline);
        device.device.cmd_bind_descriptor_sets(
            command,
            vk::PipelineBindPoint::COMPUTE,
            pipeline_layout.handle,
            0,
            &heap.sets,
            &[],
        );
        cmd_push_constants(
            device,
            command,
            pipeline_layout.handle,
            vk::ShaderStageFlags::COMPUTE,
            0,
            &push,
        );
        device.device.cmd_dispatch(command, W / 8, H / 8, 1);
        record_transition(
            device,
            command,
            &mut tracker,
            output_image.image,
            output_range,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_WRITE,
            vk::PipelineStageFlags2::TRANSFER,
            vk::AccessFlags2::TRANSFER_READ,
        );
        copy_image_to_buffer(device, command, &output_image, readback.buffer, 0, 1, 0);
        device.device.end_command_buffer(command)?;
    }
    device.submit_single(command)?;
    let actual = readback.map_read::<u8>()?.to_vec();
    assert_bytes_eq("bindless sampled->storage copy", &actual, &input_pixels);
    println!("  bindless sampled-image + sampler + UBO + storage-image + push constants OK");
    readback.unmap();
    // SAFETY: queue is idle and no handles below are in use.
    unsafe {
        device.device.destroy_command_pool(pool, None);
        device.device.destroy_image_view(output_view, None);
        device.device.destroy_image_view(input_view, None);
        device.device.destroy_sampler(sampler, None);
    }
    readback.destroy();
    output_image.destroy();
    input_image.destroy();
    input_stage.destroy();
    ubo.destroy();
    cache.destroy(device);
    pipeline_layout.destroy(device);
    heap.destroy(device);
    Ok(())
}

fn dynamic_offset_indirect(device: &Device) -> Result<()> {
    const W: u32 = 64;
    const H: u32 = 32;
    let info = *format::info(DxgiFormat::R8G8B8A8Unorm).unwrap();
    let props = unsafe {
        device
            .instance
            .get_physical_device_properties(device.physical)
    };
    let align = u64::from(props.limits.min_uniform_buffer_offset_alignment.max(16));
    let mut alloc = GpuAllocator::new(device);
    let ubo = GpuBuffer::new(
        device,
        &mut alloc,
        align * 2,
        vk::BufferUsageFlags::UNIFORM_BUFFER,
        MemoryClass::Staging,
    )?;
    {
        let mapped = ubo.map_write::<u8>()?;
        mapped.fill(0);
        let red = [1.0f32, 0.0, 0.0, 1.0];
        let green = [0.0f32, 1.0, 0.0, 1.0];
        for (slot, color) in [red, green].into_iter().enumerate() {
            let at = slot * align as usize;
            for (i, value) in color.into_iter().enumerate() {
                mapped[at + i * 4..at + i * 4 + 4].copy_from_slice(&value.to_le_bytes());
            }
        }
    }
    ubo.unmap();

    let extent = vk::Extent3D {
        width: W,
        height: H,
        depth: 1,
    };
    let output_image = GpuImage::new(
        device,
        &mut alloc,
        info,
        extent,
        vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::TRANSFER_SRC,
        1,
        1,
    )?;
    let output_view = output_image.create_view(vk::ImageViewType::TYPE_2D, 0, 1, 0, 1)?;
    let readback_a = GpuBuffer::new(
        device,
        &mut alloc,
        (W * H * 4) as u64,
        vk::BufferUsageFlags::TRANSFER_DST,
        MemoryClass::Readback,
    )?;
    let readback_b = GpuBuffer::new(
        device,
        &mut alloc,
        (W * H * 4) as u64,
        vk::BufferUsageFlags::TRANSFER_DST,
        MemoryClass::Readback,
    )?;
    let indirect = GpuBuffer::new(
        device,
        &mut alloc,
        std::mem::size_of::<vk::DispatchIndirectCommand>() as u64,
        vk::BufferUsageFlags::INDIRECT_BUFFER,
        MemoryClass::Staging,
    )?;
    indirect.map_write::<vk::DispatchIndirectCommand>()?[0] = vk::DispatchIndirectCommand {
        x: W / 8,
        y: H / 8,
        z: 1,
    };
    indirect.unmap();

    let bindings = [
        DescriptorBindingSpec::new(0, vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC),
        DescriptorBindingSpec::new(1, vk::DescriptorType::STORAGE_IMAGE),
    ];
    let set_layout = DescriptorSetLayout::new(device, &bindings)?;
    let pool_sizes = [
        vk::DescriptorPoolSize {
            ty: vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC,
            descriptor_count: 1,
        },
        vk::DescriptorPoolSize {
            ty: vk::DescriptorType::STORAGE_IMAGE,
            descriptor_count: 1,
        },
    ];
    let allocator = DescriptorAllocator::new(
        device,
        1,
        &pool_sizes,
        vk::DescriptorPoolCreateFlags::empty(),
    )?;
    let set = allocator.allocate(device, &[set_layout.handle], None)?[0];
    write_buffer(
        device,
        set,
        0,
        0,
        vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC,
        ubo.buffer,
        0,
        16,
    );
    write_storage_image(device, set, 1, 0, output_view, vk::ImageLayout::GENERAL);
    let layout_handles = [set_layout.handle];
    let pipeline_layout = PipelineLayout::new(device, &layout_handles, &[])?;
    let shader = create_shader_module(device, DYNAMIC_COMP_SPV)?;
    let stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(shader)
        .name(c"main");
    let pipeline_info = vk::ComputePipelineCreateInfo::default()
        .stage(stage)
        .layout(pipeline_layout.handle);
    let mut cache = PipelineCache::new(device)?;
    let key = pipeline_key(&[b"phase4-dynamic-comp", DYNAMIC_COMP_SPV]);
    let (pipeline, _) = cache.get_or_create_compute(device, &key, pipeline_info)?;
    // SAFETY: pipeline owns compiled module now.
    unsafe { device.device.destroy_shader_module(shader, None) };

    let pool = device.create_command_pool()?;
    let command = device.allocate_one(pool)?;
    let mut tracker = LayoutTracker::new();
    let range = output_image.subresource_range(0, 1, 0, 1, info.aspect);
    // SAFETY: command buffer is fresh and handles belong to the device.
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
            output_image.image,
            range,
            vk::ImageLayout::GENERAL,
            vk::PipelineStageFlags2::TOP_OF_PIPE,
            vk::AccessFlags2::NONE,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_WRITE,
        );
        device
            .device
            .cmd_bind_pipeline(command, vk::PipelineBindPoint::COMPUTE, pipeline);
        device.device.cmd_bind_descriptor_sets(
            command,
            vk::PipelineBindPoint::COMPUTE,
            pipeline_layout.handle,
            0,
            &[set],
            &[0],
        );
        device
            .device
            .cmd_dispatch_indirect(command, indirect.buffer, 0);
        record_transition(
            device,
            command,
            &mut tracker,
            output_image.image,
            range,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_WRITE,
            vk::PipelineStageFlags2::TRANSFER,
            vk::AccessFlags2::TRANSFER_READ,
        );
        copy_image_to_buffer(device, command, &output_image, readback_a.buffer, 0, 1, 0);

        record_transition(
            device,
            command,
            &mut tracker,
            output_image.image,
            range,
            vk::ImageLayout::GENERAL,
            vk::PipelineStageFlags2::TRANSFER,
            vk::AccessFlags2::TRANSFER_READ,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_WRITE,
        );
        device.device.cmd_bind_descriptor_sets(
            command,
            vk::PipelineBindPoint::COMPUTE,
            pipeline_layout.handle,
            0,
            &[set],
            &[align as u32],
        );
        device.device.cmd_dispatch(command, W / 8, H / 8, 1);
        record_transition(
            device,
            command,
            &mut tracker,
            output_image.image,
            range,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_WRITE,
            vk::PipelineStageFlags2::TRANSFER,
            vk::AccessFlags2::TRANSFER_READ,
        );
        copy_image_to_buffer(device, command, &output_image, readback_b.buffer, 0, 1, 0);
        device.device.end_command_buffer(command)?;
    }
    device.submit_single(command)?;
    let a = readback_a.map_read::<u8>()?.to_vec();
    let b = readback_b.map_read::<u8>()?.to_vec();
    let red_expected: Vec<u8> = [255u8, 0, 0, 255].repeat((W * H) as usize);
    let green_expected: Vec<u8> = [0u8, 255, 0, 255].repeat((W * H) as usize);
    assert_bytes_eq("indirect dispatch + dynamic offset 0", &a, &red_expected);
    assert_bytes_eq(
        &format!("direct dispatch + dynamic offset {align}"),
        &b,
        &green_expected,
    );
    println!("  dynamic uniform-buffer offsets + indirect dispatch OK (alignment {align})");
    readback_a.unmap();
    readback_b.unmap();
    // SAFETY: queue is idle and objects are no longer referenced.
    unsafe {
        device.device.destroy_command_pool(pool, None);
        device.device.destroy_image_view(output_view, None);
    }
    readback_a.destroy();
    readback_b.destroy();
    output_image.destroy();
    indirect.destroy();
    ubo.destroy();
    cache.destroy(device);
    pipeline_layout.destroy(device);
    allocator.destroy(device);
    set_layout.destroy(device);
    Ok(())
}

fn replay_push_constants() -> Vec<u8> {
    let mut bytes = Vec::with_capacity(32);
    bytes.extend_from_slice(&0u32.to_le_bytes()); // texture index
    bytes.extend_from_slice(&0u32.to_le_bytes()); // sampler index
    bytes.extend_from_slice(&[0u8; 8]); // pad to vec4 alignment
    for value in [1.0f32, 1.0, 1.0, 1.0] {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    bytes
}

fn replay_trace(draw: TraceDraw) -> FrameTrace {
    let pixels = pattern_rgba(64, 64);
    FrameTrace {
        width: 64,
        height: 64,
        clear_color: [0.25, 0.5, 0.75, 1.0],
        pipeline: TracePipeline::Raster {
            vertex_spirv: REPLAY_VERT_SPV.to_vec(),
            fragment_spirv: REPLAY_FRAG_SPV.to_vec(),
        },
        push_constants: replay_push_constants(),
        draw,
        texture: Some(TraceTexture {
            width: 64,
            height: 64,
            rgba: pixels,
        }),
    }
}

fn replay_checks(device: &Device) -> Result<Vec<u8>> {
    let indirect = replay_trace(TraceDraw::Indirect {
        vertex_count: 3,
        instance_count: 1,
        first_vertex: 0,
        first_instance: 0,
    });
    let encoded = indirect.encode()?;
    assert_eq!(FrameTrace::decode(&encoded)?, indirect);
    let out = replay_frame(device, &indirect)?;
    assert_eq!(out.width, 64);
    assert_eq!(out.height, 64);
    let expected = indirect.texture.as_ref().unwrap().rgba.clone();
    if let Some((i, (a, e))) = out
        .rgba
        .iter()
        .zip(&expected)
        .enumerate()
        .find(|(_, (a, b))| a != b)
    {
        panic!(
            "{} replay indirect mismatch at pixel ({}, {}) channel {}: got {a}, expected {e}",
            device.info.name,
            (i / 4) % 64,
            i / 256,
            i % 4
        );
    }
    let direct = replay_trace(TraceDraw::Direct {
        vertex_count: 3,
        instance_count: 1,
    });
    let direct_out = replay_frame(device, &direct)?;
    assert_eq!(
        direct_out.rgba, out.rgba,
        "direct vs indirect replay differs"
    );
    let mesh = FrameTrace {
        width: 64,
        height: 64,
        clear_color: [0.0, 0.0, 0.0, 1.0],
        pipeline: TracePipeline::Mesh {
            task_spirv: Some(MESH_TASK_SPV.to_vec()),
            mesh_spirv: MESH_SPV.to_vec(),
            fragment_spirv: PATTERN_FRAG_SPV.to_vec(),
        },
        push_constants: Vec::new(),
        draw: TraceDraw::MeshTasks {
            group_count: [1, 1, 1],
        },
        texture: None,
    };
    let mesh_encoded = mesh.encode()?;
    assert_eq!(FrameTrace::decode(&mesh_encoded)?, mesh);
    let mesh_out = replay_frame(device, &mesh)?;
    assert_bytes_eq(
        &format!("{} mesh trace replay", device.info.name),
        &mesh_out.rgba,
        &pattern_rgba(64, 64),
    );
    let _ = write_ppm(
        &std::env::temp_dir().join(format!("larp-vk-replay-{}.ppm", device.info.vendor_id)),
        out.width,
        out.height,
        &out.rgba,
    );
    println!(
        "  frame trace encode/decode + offline replay (direct, indirect, task+mesh) on {} OK: pipeline {}",
        device.info.name, out.pipeline_key
    );
    Ok(out.rgba)
}

fn bindless_texel_roundtrip(device: &Device) -> Result<()> {
    const W: u32 = 64;
    let input_pixels = pattern_rgba(W, 1);
    let bytes = input_pixels.len() as u64;
    let mut alloc = GpuAllocator::new(device);
    let input = GpuBuffer::new(
        device,
        &mut alloc,
        bytes,
        vk::BufferUsageFlags::UNIFORM_TEXEL_BUFFER,
        MemoryClass::Staging,
    )?;
    input.map_write::<u8>()?.copy_from_slice(&input_pixels);
    input.unmap();
    let output = GpuBuffer::new(
        device,
        &mut alloc,
        bytes,
        vk::BufferUsageFlags::STORAGE_TEXEL_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC,
        MemoryClass::DeviceLocal,
    )?;
    let readback = GpuBuffer::new(
        device,
        &mut alloc,
        bytes,
        vk::BufferUsageFlags::TRANSFER_DST,
        MemoryClass::Readback,
    )?;
    let make_view = |buffer| -> Result<vk::BufferView> {
        let info = vk::BufferViewCreateInfo::default()
            .buffer(buffer)
            .format(vk::Format::R8G8B8A8_UNORM)
            .offset(0)
            .range(bytes);
        // SAFETY: valid buffer view create info on this device.
        unsafe {
            device
                .device
                .create_buffer_view(&info, None)
                .context("create texel buffer view")
        }
    };
    let input_view = make_view(input.buffer)?;
    let output_view = make_view(output.buffer)?;
    let heap = BindlessHeap::new(device, 16)?;
    heap.uniform_texel_buffer(device, 0, input_view)?;
    heap.storage_texel_buffer(device, 1, output_view)?;
    let pipeline_layout = PipelineLayout::bindless(device, &heap, vk::ShaderStageFlags::COMPUTE)?;
    let shader = create_shader_module(device, TEXEL_COMP_SPV)?;
    let stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(shader)
        .name(c"main");
    let pipeline_info = vk::ComputePipelineCreateInfo::default()
        .stage(stage)
        .layout(pipeline_layout.handle);
    let mut cache = PipelineCache::new(device)?;
    let key = pipeline_key(&[b"phase4-texel-comp", TEXEL_COMP_SPV]);
    let (pipeline, _) = cache.get_or_create_compute(device, &key, pipeline_info)?;
    // SAFETY: pipeline owns compiled module now.
    unsafe { device.device.destroy_shader_module(shader, None) };

    let pool = device.create_command_pool()?;
    let command = device.allocate_one(pool)?;
    let push = bytes_u32(&[0, 1, W]);
    // SAFETY: command buffer is fresh and handles belong to this device.
    unsafe {
        device.device.begin_command_buffer(
            command,
            &vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
        )?;
        record_buffer_transition(
            device,
            command,
            input.buffer,
            0,
            bytes,
            vk::PipelineStageFlags2::HOST,
            vk::AccessFlags2::HOST_WRITE,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_READ,
        );
        record_buffer_transition(
            device,
            command,
            output.buffer,
            0,
            bytes,
            vk::PipelineStageFlags2::TOP_OF_PIPE,
            vk::AccessFlags2::NONE,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_WRITE,
        );
        device
            .device
            .cmd_bind_pipeline(command, vk::PipelineBindPoint::COMPUTE, pipeline);
        device.device.cmd_bind_descriptor_sets(
            command,
            vk::PipelineBindPoint::COMPUTE,
            pipeline_layout.handle,
            0,
            &heap.sets,
            &[],
        );
        cmd_push_constants(
            device,
            command,
            pipeline_layout.handle,
            vk::ShaderStageFlags::COMPUTE,
            0,
            &push,
        );
        device.device.cmd_dispatch(command, 1, 1, 1);
        record_buffer_transition(
            device,
            command,
            output.buffer,
            0,
            bytes,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_WRITE,
            vk::PipelineStageFlags2::TRANSFER,
            vk::AccessFlags2::TRANSFER_READ,
        );
        copy_buffer_to_buffer(device, command, output.buffer, readback.buffer, bytes);
        device.device.end_command_buffer(command)?;
    }
    device.submit_single(command)?;
    let actual = readback.map_read::<u8>()?.to_vec();
    assert_bytes_eq("bindless texel-buffer copy", &actual, &input_pixels);
    println!("  bindless uniform-texel-buffer set 1 -> storage-texel-buffer set 4 OK");
    readback.unmap();
    // SAFETY: queue is idle and objects below are no longer referenced.
    unsafe {
        device.device.destroy_command_pool(pool, None);
        device.device.destroy_buffer_view(input_view, None);
        device.device.destroy_buffer_view(output_view, None);
    }
    readback.destroy();
    output.destroy();
    input.destroy();
    cache.destroy(device);
    pipeline_layout.destroy(device);
    heap.destroy(device);
    Ok(())
}

fn render_mesh_pattern(device: &Device) -> Result<Vec<u8>> {
    const W: u32 = 64;
    const H: u32 = 64;
    let task_reflection = reflect(MESH_TASK_SPV)?;
    assert_eq!(task_reflection.entry_points[0].execution_model, 5364);
    let mesh_reflection = reflect(MESH_SPV)?;
    assert_eq!(mesh_reflection.entry_points[0].execution_model, 5365);
    let info = *format::info(DxgiFormat::R8G8B8A8Unorm).unwrap();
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
    let task = create_shader_module(device, MESH_TASK_SPV)?;
    let mesh = create_shader_module(device, MESH_SPV)?;
    let frag = create_shader_module(device, PATTERN_FRAG_SPV)?;
    let entry = c"main";
    let stages = [
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::TASK_EXT)
            .module(task)
            .name(entry),
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::MESH_EXT)
            .module(mesh)
            .name(entry),
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(frag)
            .name(entry),
    ];
    let pipeline_layout = PipelineLayout::new(device, &[], &[])?;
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
    let blend_attachment = vk::PipelineColorBlendAttachmentState::default()
        .blend_enable(false)
        .color_write_mask(vk::ColorComponentFlags::RGBA);
    let blend = vk::PipelineColorBlendStateCreateInfo::default()
        .attachments(std::slice::from_ref(&blend_attachment));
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
        .layout(pipeline_layout.handle)
        .push_next(&mut rendering);
    let key = pipeline_key(&[
        b"phase4-mesh-pipeline",
        MESH_TASK_SPV,
        MESH_SPV,
        PATTERN_FRAG_SPV,
    ]);
    let mut cache = PipelineCache::new(device)?;
    let (pipeline, first_hit) = cache.get_or_create_graphics(device, &key, pipeline_info)?;
    assert!(!first_hit);
    let (pipeline_again, second_hit) = cache.get_or_create_graphics(device, &key, pipeline_info)?;
    assert!(second_hit);
    assert_eq!(pipeline, pipeline_again);
    assert_eq!(cache.graphics_count(), 1);
    // SAFETY: pipelines own compiled modules; modules are no longer used.
    unsafe {
        device.device.destroy_shader_module(task, None);
        device.device.destroy_shader_module(mesh, None);
        device.device.destroy_shader_module(frag, None);
    }
    let mesh_fn = ash::ext::mesh_shader::Device::new(&device.instance, &device.device);
    let pool = device.create_command_pool()?;
    let command = device.allocate_one(pool)?;
    let mut tracker = LayoutTracker::new();
    let range = image.subresource_range(0, 1, 0, 1, info.aspect);
    // SAFETY: command buffer is fresh and handles belong to this device.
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
        mesh_fn.cmd_draw_mesh_tasks(command, 1, 1, 1);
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
    // SAFETY: queue is idle and resources are no longer referenced.
    unsafe {
        device.device.destroy_command_pool(pool, None);
        device.device.destroy_image_view(view, None);
    }
    readback.destroy();
    image.destroy();
    cache.destroy(device);
    pipeline_layout.destroy(device);
    Ok(pixels)
}

#[test]
fn mesh_task_pipeline_renders_pattern_and_caches_on_both_gpus() -> Result<()> {
    let validation = validation();
    let expected = pattern_rgba(64, 64);
    let mut outputs = Vec::new();
    for requested in ["nvidia", "amd"] {
        let device = match Device::new_headless(requested, validation) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("skip {requested}: {e:#}");
                continue;
            }
        };
        println!("=== {}", device.info.name);
        let pixels = render_mesh_pattern(&device)
            .with_context(|| format!("mesh pipeline on {}", device.info.name))?;
        assert_bytes_eq(
            &format!("{} mesh pattern", device.info.name),
            &pixels,
            &expected,
        );
        println!(
            "  task + mesh + fragment pipeline renders 64x64 pattern; graphics pipeline cache hit OK"
        );
        outputs.push(pixels);
    }
    assert!(!outputs.is_empty(), "no Vulkan GPU available for mesh test");
    if outputs.len() == 2 {
        assert_eq!(
            outputs[0], outputs[1],
            "NVIDIA and RADV mesh outputs differ"
        );
    }
    Ok(())
}

#[test]
fn bindless_texel_buffer_sets_on_both_gpus() -> Result<()> {
    let mut tested = 0;
    for requested in ["nvidia", "amd"] {
        let device = match Device::new_headless(requested, validation()) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("skip {requested}: {e:#}");
                continue;
            }
        };
        println!("=== {}", device.info.name);
        bindless_texel_roundtrip(&device)
            .with_context(|| format!("texel buffers on {}", device.info.name))?;
        tested += 1;
    }
    assert!(tested > 0, "no Vulkan GPU available for texel-buffer test");
    Ok(())
}

#[test]
fn bindless_descriptor_heap_push_constants_and_pipeline_cache_on_both_gpus() -> Result<()> {
    let mut tested = 0;
    for requested in ["nvidia", "amd"] {
        let device = match Device::new_headless(requested, validation()) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("skip {requested}: {e:#}");
                continue;
            }
        };
        println!("=== {}", device.info.name);
        bindless_roundtrip(&device).with_context(|| format!("bindless on {}", device.info.name))?;
        tested += 1;
    }
    assert!(
        tested > 0,
        "no Vulkan GPU available for Phase 4 descriptor test"
    );
    Ok(())
}

#[test]
fn dynamic_offsets_and_indirect_dispatch_on_both_gpus() -> Result<()> {
    let mut tested = 0;
    for requested in ["nvidia", "amd"] {
        let device = match Device::new_headless(requested, validation()) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("skip {requested}: {e:#}");
                continue;
            }
        };
        println!("=== {}", device.info.name);
        dynamic_offset_indirect(&device)
            .with_context(|| format!("dynamic/indirect on {}", device.info.name))?;
        tested += 1;
    }
    assert!(
        tested > 0,
        "no Vulkan GPU available for Phase 4 dynamic test"
    );
    Ok(())
}

#[test]
fn offline_frame_trace_replays_identically_on_both_gpus() -> Result<()> {
    let mut outputs = Vec::new();
    for requested in ["nvidia", "amd"] {
        let device = match Device::new_headless(requested, validation()) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("skip {requested}: {e:#}");
                continue;
            }
        };
        println!("=== {}", device.info.name);
        let rgba =
            replay_checks(&device).with_context(|| format!("replay on {}", device.info.name))?;
        outputs.push(rgba);
    }
    assert!(
        !outputs.is_empty(),
        "no Vulkan GPU available for replay test"
    );
    if outputs.len() == 2 {
        assert_eq!(
            outputs[0], outputs[1],
            "NVIDIA and RADV replay outputs differ"
        );
        println!("NVIDIA and RADV offline replay outputs are byte-identical");
    }
    Ok(())
}
