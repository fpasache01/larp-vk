use anyhow::{Context, Result, anyhow, bail};
use ash::vk;
use larp_vk::{enumerate_devices, enumerate_instance, select_device};
use std::ffi::CStr;
use std::time::Instant;

const COUNT: usize = 256;
const LOCAL_SIZE: u32 = 64;
const SHADER: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/pattern.spv"));

struct Args {
    device: String,
    list_only: bool,
    iterations: u32,
}

fn parse_args() -> Result<Args> {
    let mut args = Args {
        device: "auto".into(),
        list_only: false,
        iterations: 1,
    };
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--list" => args.list_only = true,
            "--device" => args.device = it.next().context("--device needs a value")?,
            "--iterations" => {
                args.iterations = it.next().context("--iterations needs a value")?.parse()?
            }
            other => bail!(
                "unknown argument {other:?}; usage: vkproof [--list] [--device auto|nvidia|amd|cpu|<index>] [--iterations N]"
            ),
        }
    }
    Ok(args)
}

fn find_memory_type(
    mem: &vk::PhysicalDeviceMemoryProperties,
    type_bits: u32,
    required: vk::MemoryPropertyFlags,
) -> Option<u32> {
    for i in 0..mem.memory_type_count {
        let bit = 1u32 << i;
        if type_bits & bit != 0
            && mem.memory_types[i as usize]
                .property_flags
                .contains(required)
        {
            return Some(i);
        }
    }
    None
}

fn main() -> Result<()> {
    let args = parse_args()?;
    // SAFETY: loading the Vulkan loader has no Rust-side preconditions.
    let entry = unsafe { ash::Entry::load().context("load Vulkan loader")? };
    let instance = enumerate_instance(&entry)?;
    let devices = enumerate_devices(&instance)?;
    for d in &devices {
        print!("{}", d.summary());
    }
    if args.list_only {
        return Ok(());
    }
    let index = select_device(&devices, &args.device)?;
    let info = &devices[index];
    println!("selected: GPU{} {}", info.index, info.name);

    // SAFETY: instance is alive; handles returned by Vulkan are valid while their owners live.
    unsafe { run_compute(&instance, &entry, index, args.iterations) }
}

#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn run_compute(
    instance: &ash::Instance,
    entry: &ash::Entry,
    index: usize,
    iterations: u32,
) -> Result<()> {
    let physical = instance.enumerate_physical_devices()?[index];
    let family = instance
        .get_physical_device_queue_family_properties(physical)
        .into_iter()
        .position(|q| {
            q.queue_flags
                .contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE)
                && q.queue_count > 0
        })
        .context("no graphics+compute queue family")? as u32;

    let priorities = [1.0f32];
    let queue_info = [vk::DeviceQueueCreateInfo::default()
        .queue_family_index(family)
        .queue_priorities(&priorities)];
    let device_info = vk::DeviceCreateInfo::default().queue_create_infos(&queue_info);
    let device = instance
        .create_device(physical, &device_info, None)
        .context("create logical device")?;
    let queue = device.get_device_queue(family, 0);

    let mem_props = instance.get_physical_device_memory_properties(physical);
    let size = (COUNT * std::mem::size_of::<u32>()) as vk::DeviceSize;
    let buffer_info = vk::BufferCreateInfo::default()
        .size(size)
        .usage(
            vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::TRANSFER_DST
                | vk::BufferUsageFlags::TRANSFER_SRC,
        )
        .sharing_mode(vk::SharingMode::EXCLUSIVE);
    let buffer = device
        .create_buffer(&buffer_info, None)
        .context("create storage buffer")?;
    let req = device.get_buffer_memory_requirements(buffer);
    let memory_type = find_memory_type(
        &mem_props,
        req.memory_type_bits,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    )
    .context("no host-visible coherent memory type for proof buffer")?;
    let alloc_info = vk::MemoryAllocateInfo::default()
        .allocation_size(req.size)
        .memory_type_index(memory_type);
    let memory = device
        .allocate_memory(&alloc_info, None)
        .context("allocate proof buffer memory")?;
    device.bind_buffer_memory(buffer, memory, 0)?;
    let mapped = device.map_memory(memory, 0, req.size, vk::MemoryMapFlags::empty())? as *mut u32;

    let code =
        ash::util::read_spv(&mut std::io::Cursor::new(SHADER)).context("read compute SPIR-V")?;
    let module_info = vk::ShaderModuleCreateInfo::default().code(&code);
    let module = device
        .create_shader_module(&module_info, None)
        .context("create compute shader module")?;

    let binding = [vk::DescriptorSetLayoutBinding::default()
        .binding(0)
        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
        .descriptor_count(1)
        .stage_flags(vk::ShaderStageFlags::COMPUTE)];
    let set_layout_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&binding);
    let set_layout = device.create_descriptor_set_layout(&set_layout_info, None)?;
    let push_ranges: [vk::PushConstantRange; 0] = [];
    let layouts = [set_layout];
    let pipeline_layout_info = vk::PipelineLayoutCreateInfo::default()
        .set_layouts(&layouts)
        .push_constant_ranges(&push_ranges);
    let pipeline_layout = device.create_pipeline_layout(&pipeline_layout_info, None)?;

    let entry_name = CStr::from_bytes_with_nul(b"main\0").unwrap();
    let stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(module)
        .name(entry_name);
    let pipeline_info = [vk::ComputePipelineCreateInfo::default()
        .stage(stage)
        .layout(pipeline_layout)];
    let pipeline = device
        .create_compute_pipelines(vk::PipelineCache::null(), &pipeline_info, None)
        .map_err(|(_, e)| anyhow!("create compute pipeline: {e:?}"))?[0];

    let pool_sizes = [vk::DescriptorPoolSize {
        ty: vk::DescriptorType::STORAGE_BUFFER,
        descriptor_count: 1,
    }];
    let pool_info = vk::DescriptorPoolCreateInfo::default()
        .max_sets(1)
        .pool_sizes(&pool_sizes);
    let descriptor_pool = device.create_descriptor_pool(&pool_info, None)?;
    let set_layouts = [set_layout];
    let alloc_sets = vk::DescriptorSetAllocateInfo::default()
        .descriptor_pool(descriptor_pool)
        .set_layouts(&set_layouts);
    let set = device.allocate_descriptor_sets(&alloc_sets)?[0];
    let buffer_data = [vk::DescriptorBufferInfo::default()
        .buffer(buffer)
        .offset(0)
        .range(size)];
    let write = [vk::WriteDescriptorSet::default()
        .dst_set(set)
        .dst_binding(0)
        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
        .buffer_info(&buffer_data)];
    device.update_descriptor_sets(&write, &[]);

    let command_pool_info = vk::CommandPoolCreateInfo::default()
        .queue_family_index(family)
        .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
    let command_pool = device.create_command_pool(&command_pool_info, None)?;
    let command_alloc = vk::CommandBufferAllocateInfo::default()
        .command_pool(command_pool)
        .level(vk::CommandBufferLevel::PRIMARY)
        .command_buffer_count(1);
    let command = device.allocate_command_buffers(&command_alloc)?[0];
    let fence = device.create_fence(&vk::FenceCreateInfo::default(), None)?;

    println!(
        "running {iterations} compute dispatch(es), {COUNT} u32 elements, groups={}",
        COUNT as u32 / LOCAL_SIZE
    );
    let start = Instant::now();
    for _ in 0..iterations {
        std::ptr::write_bytes(mapped, 0, COUNT);
        device.reset_fences(&[fence])?;
        device.reset_command_buffer(command, vk::CommandBufferResetFlags::empty())?;
        let begin = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        device.begin_command_buffer(command, &begin)?;
        device.cmd_bind_pipeline(command, vk::PipelineBindPoint::COMPUTE, pipeline);
        device.cmd_bind_descriptor_sets(
            command,
            vk::PipelineBindPoint::COMPUTE,
            pipeline_layout,
            0,
            &[set],
            &[],
        );
        device.cmd_dispatch(command, COUNT as u32 / LOCAL_SIZE, 1, 1);
        let barrier = [vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags::HOST_READ)];
        device.cmd_pipeline_barrier(
            command,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::PipelineStageFlags::HOST,
            vk::DependencyFlags::empty(),
            &barrier,
            &[] as &[vk::BufferMemoryBarrier],
            &[] as &[vk::ImageMemoryBarrier],
        );
        device.end_command_buffer(command)?;
        let commands = [command];
        let submits = [vk::SubmitInfo::default().command_buffers(&commands)];
        device.queue_submit(queue, &submits, fence)?;
        device.wait_for_fences(&[fence], true, 30_000_000_000)?;
    }
    let elapsed = start.elapsed();
    let values = std::slice::from_raw_parts(mapped, COUNT);
    for (i, &value) in values.iter().enumerate() {
        let expected = ((i as u32) * 3 + 7) ^ ((i as u32) << 8);
        if value != expected {
            bail!("compute mismatch at {i}: got {value:#x}, expected {expected:#x}");
        }
    }
    println!(
        "OK: {COUNT} values verified, first=[{:#x}, {:#x}, {:#x}, {:#x}], {:.3} ms",
        values[0],
        values[1],
        values[2],
        values[3],
        elapsed.as_secs_f64() * 1000.0
    );

    device.unmap_memory(memory);
    device.destroy_fence(fence, None);
    device.destroy_command_pool(command_pool, None);
    device.destroy_descriptor_pool(descriptor_pool, None);
    device.destroy_pipeline(pipeline, None);
    device.destroy_pipeline_layout(pipeline_layout, None);
    device.destroy_descriptor_set_layout(set_layout, None);
    device.destroy_shader_module(module, None);
    device.destroy_buffer(buffer, None);
    device.free_memory(memory, None);
    device.destroy_device(None);
    let _ = entry;
    Ok(())
}
