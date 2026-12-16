use anyhow::{Context, Result, anyhow, bail};
use ash::vk;
use raw_window_handle::{HasDisplayHandle, HasWindowHandle};
use std::ffi::CStr;
use std::sync::Arc;
use winit::application::ApplicationHandler;
use winit::event::WindowEvent;
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::window::{Window, WindowId};

const VERT: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/triangle.vert.spv"));
const FRAG: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/triangle.frag.spv"));

#[allow(dead_code)]
struct Vk {
    entry: ash::Entry,
    instance: ash::Instance,
    surface_fn: ash::khr::surface::Instance,
    surface: vk::SurfaceKHR,
    physical: vk::PhysicalDevice,
    device: ash::Device,
    swapchain_fn: ash::khr::swapchain::Device,
    queue: vk::Queue,
    command_pool: vk::CommandPool,
    command: vk::CommandBuffer,
    fence: vk::Fence,
    image_available: vk::Semaphore,
    render_finished: vk::Semaphore,
    swapchain: vk::SwapchainKHR,
    swapchain_images: Vec<vk::Image>,
    image_views: Vec<vk::ImageView>,
    format: vk::Format,
    extent: vk::Extent2D,
    pipeline_layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
}

impl Vk {
    fn new(window: &Window, requested: &str) -> Result<Self> {
        let entry = unsafe { ash::Entry::load().context("load Vulkan loader")? };
        let display = window.display_handle()?.as_raw();
        let window_handle = window.window_handle()?.as_raw();
        let mut extensions = ash_window::enumerate_required_extensions(display)
            .context("enumerate surface extensions")?
            .to_vec();
        if std::env::var_os("LARP_VK_VALIDATION").is_some() {
            extensions.push(ash::ext::debug_utils::NAME.as_ptr());
        }
        let app_name = CStr::from_bytes_with_nul(b"larp-vk triangle\0").unwrap();
        let app = vk::ApplicationInfo::default()
            .application_name(app_name)
            .api_version(vk::make_api_version(0, 1, 3, 0));
        let layers: Vec<*const i8> = if std::env::var_os("LARP_VK_VALIDATION").is_some() {
            vec![
                CStr::from_bytes_with_nul(b"VK_LAYER_KHRONOS_validation\0")
                    .unwrap()
                    .as_ptr(),
            ]
        } else {
            Vec::new()
        };
        let instance_info = vk::InstanceCreateInfo::default()
            .application_info(&app)
            .enabled_extension_names(&extensions)
            .enabled_layer_names(&layers);
        let instance = unsafe {
            entry
                .create_instance(&instance_info, None)
                .context("create instance")?
        };
        let surface =
            unsafe { ash_window::create_surface(&entry, &instance, display, window_handle, None) }
                .context("create Wayland surface")?;
        let surface_fn = ash::khr::surface::Instance::new(&entry, &instance);

        let devices = unsafe { instance.enumerate_physical_devices()? };
        let mut chosen = None;
        for device in devices {
            let props = unsafe { instance.get_physical_device_properties(device) };
            let name = unsafe { CStr::from_ptr(props.device_name.as_ptr()) }
                .to_string_lossy()
                .into_owned();
            let lower = name.to_ascii_lowercase();
            let matches = requested.is_empty()
                || requested == "auto"
                || lower.contains(&requested.to_ascii_lowercase())
                || (requested == "amd" && props.vendor_id == 0x1002)
                || (requested == "nvidia" && props.vendor_id == 0x10de);
            if !matches {
                continue;
            }
            if requested.is_empty() || requested == "auto" {
                if props.device_type == vk::PhysicalDeviceType::DISCRETE_GPU {
                    chosen = Some((device, name));
                    break;
                }
                continue;
            }
            chosen = Some((device, name));
            break;
        }
        let (physical, name) = chosen.context("no matching Vulkan physical device")?;
        println!("surface device: {name}");
        let families = unsafe { instance.get_physical_device_queue_family_properties(physical) };
        let family = families
            .iter()
            .enumerate()
            .find_map(|(i, q)| {
                let present = unsafe {
                    surface_fn.get_physical_device_surface_support(physical, i as u32, surface)
                }
                .ok()?;
                (present && q.queue_flags.contains(vk::QueueFlags::GRAPHICS)).then_some(i as u32)
            })
            .context("no graphics+present queue family")?;

        let priorities = [1.0f32];
        let queue_info = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(family)
            .queue_priorities(&priorities)];
        let device_exts = [ash::khr::swapchain::NAME.as_ptr()];
        let mut features13 = vk::PhysicalDeviceVulkan13Features::default();
        features13.dynamic_rendering = vk::TRUE;
        features13.synchronization2 = vk::TRUE;
        let device_info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queue_info)
            .enabled_extension_names(&device_exts)
            .push_next(&mut features13);
        let device = unsafe {
            instance
                .create_device(physical, &device_info, None)
                .context("create device")?
        };
        let queue = unsafe { device.get_device_queue(family, 0) };
        let swapchain_fn = ash::khr::swapchain::Device::new(&instance, &device);

        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(family)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        let command_pool = unsafe { device.create_command_pool(&pool_info, None)? };
        let alloc = vk::CommandBufferAllocateInfo::default()
            .command_pool(command_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        let command = unsafe { device.allocate_command_buffers(&alloc)?[0] };
        let fence = unsafe {
            device.create_fence(
                &vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED),
                None,
            )?
        };
        let image_available =
            unsafe { device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None)? };
        let render_finished =
            unsafe { device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None)? };

        let mut vk = Vk {
            entry,
            instance,
            surface_fn,
            surface,
            physical,
            device,
            swapchain_fn,
            queue,
            command_pool,
            command,
            fence,
            image_available,
            render_finished,
            swapchain: vk::SwapchainKHR::null(),
            swapchain_images: Vec::new(),
            image_views: Vec::new(),
            format: vk::Format::UNDEFINED,
            extent: vk::Extent2D::default(),
            pipeline_layout: vk::PipelineLayout::null(),
            pipeline: vk::Pipeline::null(),
        };
        let surface_formats = unsafe {
            vk.surface_fn
                .get_physical_device_surface_formats(vk.physical, vk.surface)?
        };
        let preferred = surface_formats
            .iter()
            .copied()
            .find(|f| {
                matches!(
                    f.format,
                    vk::Format::B8G8R8A8_SRGB | vk::Format::R8G8B8A8_SRGB
                ) && f.color_space == vk::ColorSpaceKHR::SRGB_NONLINEAR
            })
            .or_else(|| surface_formats.first().copied())
            .context("no surface formats")?;
        vk.format = preferred.format;
        vk.create_pipeline()?;
        vk.create_swapchain()?;
        Ok(vk)
    }

    fn create_pipeline(&mut self) -> Result<()> {
        let vert_words = ash::util::read_spv(&mut std::io::Cursor::new(VERT))?;
        let frag_words = ash::util::read_spv(&mut std::io::Cursor::new(FRAG))?;
        let vert = unsafe {
            self.device.create_shader_module(
                &vk::ShaderModuleCreateInfo::default().code(&vert_words),
                None,
            )?
        };
        let frag = unsafe {
            self.device.create_shader_module(
                &vk::ShaderModuleCreateInfo::default().code(&frag_words),
                None,
            )?
        };
        let entry_name = CStr::from_bytes_with_nul(b"main\0").unwrap();
        let stages = [
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::VERTEX)
                .module(vert)
                .name(entry_name),
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(frag)
                .name(entry_name),
        ];
        let pipeline_layout_info = vk::PipelineLayoutCreateInfo::default();
        self.pipeline_layout = unsafe {
            self.device
                .create_pipeline_layout(&pipeline_layout_info, None)?
        };

        let vertex_input = vk::PipelineVertexInputStateCreateInfo::default();
        let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let viewport = vk::PipelineViewportStateCreateInfo::default()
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
        let format = self.format;
        let mut rendering = vk::PipelineRenderingCreateInfo::default()
            .color_attachment_formats(std::slice::from_ref(&format));
        let pipeline_info = vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vertex_input)
            .input_assembly_state(&input_assembly)
            .viewport_state(&viewport)
            .rasterization_state(&raster)
            .multisample_state(&multisample)
            .color_blend_state(&blend)
            .dynamic_state(&dynamic)
            .layout(self.pipeline_layout)
            .push_next(&mut rendering);
        let pipelines = unsafe {
            self.device
                .create_graphics_pipelines(vk::PipelineCache::null(), &[pipeline_info], None)
        }
        .map_err(|(_, e)| anyhow!("create graphics pipeline: {e:?}"))?;
        self.pipeline = pipelines[0];
        unsafe {
            self.device.destroy_shader_module(vert, None);
            self.device.destroy_shader_module(frag, None);
        }
        Ok(())
    }

    fn create_swapchain(&mut self) -> Result<()> {
        let caps = unsafe {
            self.surface_fn
                .get_physical_device_surface_capabilities(self.physical, self.surface)?
        };
        let formats = unsafe {
            self.surface_fn
                .get_physical_device_surface_formats(self.physical, self.surface)?
        };
        let format = formats
            .iter()
            .copied()
            .find(|f| {
                matches!(
                    f.format,
                    vk::Format::B8G8R8A8_SRGB | vk::Format::R8G8B8A8_SRGB
                ) && f.color_space == vk::ColorSpaceKHR::SRGB_NONLINEAR
            })
            .or_else(|| formats.first().copied())
            .context("no surface formats")?;
        let modes = unsafe {
            self.surface_fn
                .get_physical_device_surface_present_modes(self.physical, self.surface)?
        };
        let mode = if modes.contains(&vk::PresentModeKHR::FIFO) {
            vk::PresentModeKHR::FIFO
        } else {
            modes[0]
        };
        let extent = if caps.current_extent.width != u32::MAX {
            caps.current_extent
        } else {
            vk::Extent2D {
                width: 960,
                height: 640,
            }
        };
        if self.format != format.format {
            self.format = format.format;
            let mut rendering = vk::PipelineRenderingCreateInfo::default()
                .color_attachment_formats(std::slice::from_ref(&self.format));
            let vert_words = ash::util::read_spv(&mut std::io::Cursor::new(VERT))?;
            let frag_words = ash::util::read_spv(&mut std::io::Cursor::new(FRAG))?;
            let vert = unsafe {
                self.device.create_shader_module(
                    &vk::ShaderModuleCreateInfo::default().code(&vert_words),
                    None,
                )?
            };
            let frag = unsafe {
                self.device.create_shader_module(
                    &vk::ShaderModuleCreateInfo::default().code(&frag_words),
                    None,
                )?
            };
            let entry_name = CStr::from_bytes_with_nul(b"main\0").unwrap();
            let stages = [
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::VERTEX)
                    .module(vert)
                    .name(entry_name),
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::FRAGMENT)
                    .module(frag)
                    .name(entry_name),
            ];
            let vertex_input = vk::PipelineVertexInputStateCreateInfo::default();
            let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
                .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
            let viewport = vk::PipelineViewportStateCreateInfo::default()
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
            let dynamic =
                vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);
            let info = vk::GraphicsPipelineCreateInfo::default()
                .stages(&stages)
                .vertex_input_state(&vertex_input)
                .input_assembly_state(&input_assembly)
                .viewport_state(&viewport)
                .rasterization_state(&raster)
                .multisample_state(&multisample)
                .color_blend_state(&blend)
                .dynamic_state(&dynamic)
                .layout(self.pipeline_layout)
                .push_next(&mut rendering);
            let pipelines = unsafe {
                self.device
                    .create_graphics_pipelines(vk::PipelineCache::null(), &[info], None)
            }
            .map_err(|(_, e)| anyhow!("pipeline: {e:?}"))?;
            unsafe {
                self.device.destroy_pipeline(self.pipeline, None);
            }
            self.pipeline = pipelines[0];
            unsafe {
                self.device.destroy_shader_module(vert, None);
                self.device.destroy_shader_module(frag, None);
            }
        }
        let count = if caps.max_image_count == 0 {
            caps.min_image_count.max(2)
        } else {
            caps.min_image_count.max(2).min(caps.max_image_count)
        };
        let composite = [
            vk::CompositeAlphaFlagsKHR::OPAQUE,
            vk::CompositeAlphaFlagsKHR::PRE_MULTIPLIED,
            vk::CompositeAlphaFlagsKHR::POST_MULTIPLIED,
            vk::CompositeAlphaFlagsKHR::INHERIT,
        ]
        .into_iter()
        .find(|f| caps.supported_composite_alpha.contains(*f))
        .unwrap_or(vk::CompositeAlphaFlagsKHR::OPAQUE);
        let info = vk::SwapchainCreateInfoKHR::default()
            .surface(self.surface)
            .min_image_count(count)
            .image_format(format.format)
            .image_color_space(format.color_space)
            .image_extent(extent)
            .image_array_layers(1)
            .image_usage(vk::ImageUsageFlags::COLOR_ATTACHMENT)
            .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
            .pre_transform(caps.current_transform)
            .composite_alpha(composite)
            .present_mode(mode)
            .clipped(true)
            .old_swapchain(self.swapchain);
        let swapchain = unsafe {
            self.swapchain_fn
                .create_swapchain(&info, None)
                .context("create swapchain")?
        };
        let images = unsafe { self.swapchain_fn.get_swapchain_images(swapchain)? };
        let mut views = Vec::with_capacity(images.len());
        for image in &images {
            let view_info = vk::ImageViewCreateInfo::default()
                .image(*image)
                .view_type(vk::ImageViewType::TYPE_2D)
                .format(format.format)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                });
            views.push(unsafe { self.device.create_image_view(&view_info, None)? });
        }
        if self.swapchain != vk::SwapchainKHR::null() {
            for v in self.image_views.drain(..) {
                unsafe {
                    self.device.destroy_image_view(v, None);
                }
            }
            unsafe {
                self.swapchain_fn.destroy_swapchain(self.swapchain, None);
            }
        }
        self.swapchain = swapchain;
        self.swapchain_images = images;
        self.image_views = views;
        self.extent = extent;
        Ok(())
    }

    fn render(&mut self) -> Result<bool> {
        unsafe { self.device.wait_for_fences(&[self.fence], true, u64::MAX)? };
        let acquired = unsafe {
            self.swapchain_fn.acquire_next_image(
                self.swapchain,
                u64::MAX,
                self.image_available,
                vk::Fence::null(),
            )
        };
        let image_index = match acquired {
            Ok((i, _)) => i,
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                self.create_swapchain()?;
                return Ok(true);
            }
            Err(e) => return Err(e.into()),
        };
        unsafe {
            self.device.reset_fences(&[self.fence])?;
            self.device
                .reset_command_buffer(self.command, vk::CommandBufferResetFlags::empty())?;
            self.device.begin_command_buffer(
                self.command,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
            let barrier = vk::ImageMemoryBarrier::default()
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(self.swapchain_images[image_index as usize])
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .src_access_mask(vk::AccessFlags::empty())
                .dst_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE);
            self.device.cmd_pipeline_barrier(
                self.command,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                std::slice::from_ref(&barrier),
            );
            let clear = vk::ClearValue {
                color: vk::ClearColorValue {
                    float32: [0.015, 0.02, 0.035, 1.0],
                },
            };
            let attachment = vk::RenderingAttachmentInfo::default()
                .image_view(self.image_views[image_index as usize])
                .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::STORE)
                .clear_value(clear);
            let area = vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: self.extent,
            };
            let rendering = vk::RenderingInfo::default()
                .render_area(area)
                .layer_count(1)
                .color_attachments(std::slice::from_ref(&attachment));
            self.device.cmd_begin_rendering(self.command, &rendering);
            let viewport = vk::Viewport {
                x: 0.0,
                y: 0.0,
                width: self.extent.width as f32,
                height: self.extent.height as f32,
                min_depth: 0.0,
                max_depth: 1.0,
            };
            self.device.cmd_set_viewport(self.command, 0, &[viewport]);
            self.device.cmd_set_scissor(self.command, 0, &[area]);
            self.device.cmd_bind_pipeline(
                self.command,
                vk::PipelineBindPoint::GRAPHICS,
                self.pipeline,
            );
            self.device.cmd_draw(self.command, 3, 1, 0, 0);
            self.device.cmd_end_rendering(self.command);
            let to_present = vk::ImageMemoryBarrier::default()
                .old_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .new_layout(vk::ImageLayout::PRESENT_SRC_KHR)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(self.swapchain_images[image_index as usize])
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
                .dst_access_mask(vk::AccessFlags::empty());
            self.device.cmd_pipeline_barrier(
                self.command,
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                std::slice::from_ref(&to_present),
            );
            self.device.end_command_buffer(self.command)?;
            let wait_sems = [self.image_available];
            let wait_stages = [vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT];
            let signal_sems = [self.render_finished];
            let commands = [self.command];
            let submit = [vk::SubmitInfo::default()
                .wait_semaphores(&wait_sems)
                .wait_dst_stage_mask(&wait_stages)
                .command_buffers(&commands)
                .signal_semaphores(&signal_sems)];
            self.device.queue_submit(self.queue, &submit, self.fence)?;
            let swaps = [self.swapchain];
            let indices = [image_index];
            let present = vk::PresentInfoKHR::default()
                .wait_semaphores(&signal_sems)
                .swapchains(&swaps)
                .image_indices(&indices);
            match self.swapchain_fn.queue_present(self.queue, &present) {
                Ok(_)
                | Err(vk::Result::SUBOPTIMAL_KHR)
                | Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {}
                Err(e) => return Err(e.into()),
            }
            self.device.queue_wait_idle(self.queue)?;
        }
        Ok(true)
    }
}

struct App {
    window: Option<Arc<Window>>,
    vk: Option<Vk>,
    device: String,
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        let attrs = Window::default_attributes()
            .with_title("larp-vk: native Vulkan triangle")
            .with_inner_size(winit::dpi::LogicalSize::new(960.0, 640.0))
            .with_resizable(false);
        let window = match event_loop.create_window(attrs) {
            Ok(w) => Arc::new(w),
            Err(e) => {
                eprintln!("window: {e}");
                event_loop.exit();
                return;
            }
        };
        match Vk::new(&window, &self.device) {
            Ok(vk) => {
                self.window = Some(window.clone());
                self.vk = Some(vk);
                window.request_redraw();
            }
            Err(e) => {
                eprintln!("Vulkan setup failed: {e:#}");
                event_loop.exit();
            }
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::KeyboardInput { event, .. }
                if event.physical_key
                    == winit::keyboard::PhysicalKey::Code(winit::keyboard::KeyCode::Escape) =>
            {
                event_loop.exit()
            }
            WindowEvent::RedrawRequested => {
                if let Some(vk) = self.vk.as_mut() {
                    if let Err(e) = vk.render() {
                        eprintln!("render failed: {e:#}");
                        event_loop.exit();
                    }
                }
                if let Some(w) = &self.window {
                    w.request_redraw();
                }
            }
            _ => {}
        }
    }
}

fn main() -> Result<()> {
    let mut device = "auto".to_string();
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        if a == "--device" {
            device = args.next().context("--device needs a value")?;
        } else {
            bail!("usage: vktriangle [--device auto|nvidia|amd|<substring>]");
        }
    }
    let event_loop = EventLoop::new()?;
    let mut app = App {
        window: None,
        vk: None,
        device,
    };
    event_loop.run_app(&mut app)?;
    Ok(())
}
