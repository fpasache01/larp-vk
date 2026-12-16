use anyhow::{Result, anyhow};
use ash::vk;
use larp_vk::barrier::{D3d12State, LayoutTracker, map_image_state, record_transition};
use larp_vk::format::{self, DxgiFormat};
use larp_vk::resources::{
    GpuAllocator, GpuBuffer, GpuImage, MemoryClass, copy_buffer_to_image, copy_image_to_buffer,
};
use larp_vk::{Device, IMAGE_COMP_SPV};
use std::io::Cursor;

fn validation() -> bool {
    std::env::var_os("LARP_VK_VALIDATION").is_some()
}

fn for_each_gpu(mut f: impl FnMut(&str, &Device) -> Result<()>) {
    for requested in ["nvidia", "amd"] {
        let device = match Device::new_headless(requested, validation()) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("skip {requested}: {e:#}");
                continue;
            }
        };
        println!("=== {} ({requested})", device.info.name);
        f(requested, &device).expect("Phase 2 GPU check");
    }
}

fn roundtrip_format(device: &Device, dxgi: DxgiFormat, width: u32, height: u32) -> Result<()> {
    let info = *format::info(dxgi).expect("format table entry");
    let props = device.format_properties(info.vk);
    let need = vk::FormatFeatureFlags::TRANSFER_DST | vk::FormatFeatureFlags::TRANSFER_SRC;
    assert!(
        props.optimal_tiling_features.contains(need),
        "{} does not support image transfer {need:?}: {:?}",
        device.info.name,
        props.optimal_tiling_features
    );
    let bytes = info.copy_bytes(width, height) as usize;
    let mut data: Vec<u8> = (0..bytes)
        .map(|i| (i.wrapping_mul(37).wrapping_add(11) & 0xff) as u8)
        .collect();
    if info.depth {
        for (i, chunk) in data.chunks_exact_mut(4).enumerate() {
            // Keep depth payloads in [0, 1] and exactly representable as f32.
            let value = (i % 4) as f32 * 0.25;
            chunk.copy_from_slice(&value.to_le_bytes());
        }
    }
    let mut alloc = GpuAllocator::new(device);
    let stage = GpuBuffer::new(
        device,
        &mut alloc,
        bytes as u64,
        vk::BufferUsageFlags::TRANSFER_SRC,
        MemoryClass::Staging,
    )?;
    let mapped = stage.map_write::<u8>()?;
    mapped.copy_from_slice(&data);
    stage.unmap();

    let readback = GpuBuffer::new(
        device,
        &mut alloc,
        bytes as u64,
        vk::BufferUsageFlags::TRANSFER_DST,
        MemoryClass::Readback,
    )?;
    let mut usage = vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::TRANSFER_SRC;
    if !info.depth {
        usage |= vk::ImageUsageFlags::SAMPLED;
    }
    let extent = vk::Extent3D {
        width,
        height,
        depth: 1,
    };
    let image = GpuImage::new(device, &mut alloc, info, extent, usage, 1, 1)?;
    let pool = device.create_command_pool()?;
    let command = device.allocate_one(pool)?;
    let begin =
        vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
    let mut tracker = LayoutTracker::new();
    let range = image.subresource_range(0, 1, 0, 1, info.aspect);
    unsafe {
        device.device.begin_command_buffer(command, &begin)?;
        let dst = map_image_state(D3d12State::CopyDest);
        record_transition(
            device,
            command,
            &mut tracker,
            image.image,
            range,
            dst.layout,
            vk::PipelineStageFlags2::TOP_OF_PIPE,
            vk::AccessFlags2::NONE,
            dst.stage,
            dst.access,
        );
        copy_buffer_to_image(device, command, stage.buffer, &image, 0, 1, 0);
        let src = map_image_state(D3d12State::CopySource);
        record_transition(
            device,
            command,
            &mut tracker,
            image.image,
            range,
            src.layout,
            dst.stage,
            dst.access,
            src.stage,
            src.access,
        );
        copy_image_to_buffer(device, command, &image, readback.buffer, 0, 1, 0);
        device.device.end_command_buffer(command)?;
    }
    device.submit_single(command)?;
    let actual = readback.map_read::<u8>()?;
    assert_eq!(actual.len(), data.len());
    if let Some((i, (a, e))) = actual
        .iter()
        .zip(&data)
        .enumerate()
        .find(|(_, (a, e))| a != e)
    {
        return Err(anyhow!(
            "{} roundtrip mismatch for {dxgi:?} at byte {i}: got {a:#x}, expected {e:#x}",
            device.info.name
        ));
    }
    readback.unmap();
    unsafe {
        device.device.destroy_command_pool(pool, None);
    }
    readback.destroy();
    image.destroy();
    stage.destroy();
    assert!(alloc.allocated_total() > 0);
    println!(
        "  roundtrip {dxgi:?} -> {:?} {width}x{height} ({bytes} bytes) OK",
        info.vk
    );
    Ok(())
}

fn compute_image_roundtrip(device: &Device) -> Result<()> {
    const W: u32 = 64;
    const H: u32 = 32;
    let info = *format::info(DxgiFormat::R8G8B8A8Unorm).unwrap();
    let props = device.format_properties(info.vk);
    assert!(
        props
            .optimal_tiling_features
            .contains(vk::FormatFeatureFlags::STORAGE_IMAGE)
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
        vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::TRANSFER_SRC,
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
    let binding = [vk::DescriptorSetLayoutBinding::default()
        .binding(0)
        .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
        .descriptor_count(1)
        .stage_flags(vk::ShaderStageFlags::COMPUTE)];
    let set_layout = unsafe {
        device.device.create_descriptor_set_layout(
            &vk::DescriptorSetLayoutCreateInfo::default().bindings(&binding),
            None,
        )?
    };
    let layouts = [set_layout];
    let pipeline_layout = unsafe {
        device.device.create_pipeline_layout(
            &vk::PipelineLayoutCreateInfo::default().set_layouts(&layouts),
            None,
        )?
    };
    let words = ash::util::read_spv(&mut Cursor::new(IMAGE_COMP_SPV))?;
    let module = unsafe {
        device
            .device
            .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)?
    };
    let entry = c"main";
    let pipeline_info = [vk::ComputePipelineCreateInfo::default()
        .stage(
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(module)
                .name(entry),
        )
        .layout(pipeline_layout)];
    let pipeline = unsafe {
        device
            .device
            .create_compute_pipelines(vk::PipelineCache::null(), &pipeline_info, None)
    }
    .map_err(|(_, e)| anyhow!("compute pipeline: {e:?}"))?[0];
    let pool_sizes = [vk::DescriptorPoolSize {
        ty: vk::DescriptorType::STORAGE_IMAGE,
        descriptor_count: 1,
    }];
    let descriptor_pool = unsafe {
        device.device.create_descriptor_pool(
            &vk::DescriptorPoolCreateInfo::default()
                .max_sets(1)
                .pool_sizes(&pool_sizes),
            None,
        )?
    };
    let set = unsafe {
        device.device.allocate_descriptor_sets(
            &vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(descriptor_pool)
                .set_layouts(&layouts),
        )?
    }[0];
    let image_info = [vk::DescriptorImageInfo::default()
        .image_view(view)
        .image_layout(vk::ImageLayout::GENERAL)];
    let write = [vk::WriteDescriptorSet::default()
        .dst_set(set)
        .dst_binding(0)
        .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
        .image_info(&image_info)];
    unsafe { device.device.update_descriptor_sets(&write, &[]) };

    let command_pool = device.create_command_pool()?;
    let command = device.allocate_one(command_pool)?;
    let mut tracker = LayoutTracker::new();
    let range = image.subresource_range(0, 1, 0, 1, info.aspect);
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
            pipeline_layout,
            0,
            &[set],
            &[],
        );
        device.device.cmd_dispatch(command, W / 8, H / 8, 1);
        let src = map_image_state(D3d12State::CopySource);
        record_transition(
            device,
            command,
            &mut tracker,
            image.image,
            range,
            src.layout,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_WRITE,
            src.stage,
            src.access,
        );
        copy_image_to_buffer(device, command, &image, readback.buffer, 0, 1, 0);
        device.device.end_command_buffer(command)?;
    }
    device.submit_single(command)?;
    let pixels = readback.map_read::<u8>()?;
    for y in 0..H {
        for x in 0..W {
            let i = ((y * W + x) * 4) as usize;
            let er = ((x as f32 / W as f32) * 255.0).round() as i32;
            let eg = ((y as f32 / H as f32) * 255.0).round() as i32;
            let p = &pixels[i..i + 4];
            let eb = 127i32;
            if (p[0] as i32 - er).abs() > 1
                || (p[1] as i32 - eg).abs() > 1
                || (p[2] as i32 - eb).abs() > 1
                || p[3] != 255
            {
                return Err(anyhow!(
                    "compute image mismatch at ({x},{y}): got {:?}, expected [{er}, {eg}, {eb}, 255]",
                    p
                ));
            }
        }
    }
    readback.unmap();
    unsafe {
        device.device.destroy_command_pool(command_pool, None);
        device.device.destroy_descriptor_pool(descriptor_pool, None);
        device.device.destroy_pipeline(pipeline, None);
        device.device.destroy_pipeline_layout(pipeline_layout, None);
        device
            .device
            .destroy_descriptor_set_layout(set_layout, None);
        device.device.destroy_shader_module(module, None);
        device.device.destroy_image_view(view, None);
    }
    readback.destroy();
    image.destroy();
    println!("  compute write + transfer readback {W}x{H} RGBA8 OK");
    Ok(())
}

#[test]
fn memory_budgets_and_format_support_on_both_gpus() {
    for_each_gpu(|_, device| {
        let budgets = device.heap_budgets()?;
        assert!(!budgets.is_empty());
        let mut total_budget = 0;
        for b in &budgets {
            println!(
                "  heap {}: size={:.2} GiB budget={:.2} GiB usage={:.2} GiB local={}",
                b.index,
                b.size as f64 / (1u64 << 30) as f64,
                b.budget as f64 / (1u64 << 30) as f64,
                b.usage as f64 / (1u64 << 30) as f64,
                b.device_local
            );
            total_budget += b.budget;
        }
        assert!(total_budget > 0);
        for dxgi in [
            DxgiFormat::R8G8B8A8UnormSrgb,
            DxgiFormat::B8G8R8A8UnormSrgb,
            DxgiFormat::R16G16B16A16Float,
            DxgiFormat::R11G11B10Ufloat,
            DxgiFormat::Bc7Unorm,
            DxgiFormat::Bc7UnormSrgb,
            DxgiFormat::D32Float,
        ] {
            let info = format::info(dxgi).unwrap();
            let props = device.format_properties(info.vk);
            assert!(
                props
                    .optimal_tiling_features
                    .contains(vk::FormatFeatureFlags::TRANSFER_DST),
                "{} lacks TRANSFER_DST for {dxgi:?} ({:?})",
                device.info.name,
                info.vk
            );
            if info.is_compressed() {
                assert!(
                    props
                        .optimal_tiling_features
                        .contains(vk::FormatFeatureFlags::SAMPLED_IMAGE)
                );
            }
        }
        Ok(())
    });
}

#[test]
fn staging_upload_and_readback_for_block_compressed_and_depth_images() {
    for_each_gpu(|_, device| {
        roundtrip_format(device, DxgiFormat::Bc7UnormSrgb, 64, 64)?;
        roundtrip_format(device, DxgiFormat::Bc1Unorm, 64, 64)?;
        roundtrip_format(device, DxgiFormat::D32Float, 64, 32)?;
        Ok(())
    });
}

#[test]
fn compute_image_write_and_readback_on_both_gpus() {
    for_each_gpu(|_, device| compute_image_roundtrip(device));
}
