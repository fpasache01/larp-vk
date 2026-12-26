//! Headless Vulkan device ownership for the native Linux backend.

use crate::alloc_trace::{self, Site};
use crate::{DeviceInfo, enumerate_devices, select_device};
use anyhow::{Context, Result, bail};
use ash::vk;
use std::ffi::CStr;

const MEMORY_BUDGET_EXT: &CStr = c"VK_EXT_memory_budget";
const MEMORY_PRIORITY_EXT: &CStr = c"VK_EXT_memory_priority";
const PAGEABLE_MEMORY_EXT: &CStr = c"VK_EXT_pageable_device_local_memory";
const MESH_SHADER_EXT: &CStr = c"VK_EXT_mesh_shader";
const FRAGMENT_BARYCENTRIC_EXT: &CStr = c"VK_KHR_fragment_shader_barycentric";
const SHADER_IMAGE_INT64_ATOMICS_EXT: &CStr = c"VK_EXT_shader_image_atomic_int64";
const COMPUTE_SHADER_DERIVATIVES_EXT: &CStr = c"VK_KHR_compute_shader_derivatives";

/// Device feature bits relevant to DXIL -> SPIR-V output and shader-cache keying.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ShaderFeatures {
    pub shader_draw_parameters: bool,
    pub shader_int64: bool,
    pub shader_buffer_int64_atomics: bool,
    pub shader_shared_int64_atomics: bool,
    pub shader_image_int64_atomics: bool,
    pub vulkan_memory_model: bool,
    pub descriptor_indexing: bool,
    pub runtime_descriptor_array: bool,
    pub sampled_image_array_non_uniform_indexing: bool,
    pub storage_image_array_non_uniform_indexing: bool,
    pub uniform_texel_buffer_array_non_uniform_indexing: bool,
    pub storage_texel_buffer_array_non_uniform_indexing: bool,
    pub buffer_device_address: bool,
    pub maintenance4: bool,
    pub shader_demote_to_helper_invocation: bool,
    pub fragment_shader_barycentric: bool,
    pub mesh_shader: bool,
    pub task_shader: bool,
    pub compute_derivative_group_linear: bool,
    pub compute_derivative_group_quads: bool,
}

impl ShaderFeatures {
    /// Stable fingerprint suitable for the SPIR-V cache key. It changes whenever a feature that
    /// affects accepted SPIR-V changes on the target device.
    pub fn cache_key(&self) -> String {
        let mut flags = Vec::new();
        if self.vulkan_memory_model {
            flags.push("vmm");
        }
        if self.descriptor_indexing {
            flags.push("desc-index");
        }
        if self.runtime_descriptor_array {
            flags.push("rda");
        }
        if self.sampled_image_array_non_uniform_indexing {
            flags.push("sampled-nonuniform");
        }
        if self.storage_image_array_non_uniform_indexing {
            flags.push("storage-image-nonuniform");
        }
        if self.uniform_texel_buffer_array_non_uniform_indexing {
            flags.push("utext-nonuniform");
        }
        if self.storage_texel_buffer_array_non_uniform_indexing {
            flags.push("stext-nonuniform");
        }
        if self.shader_draw_parameters {
            flags.push("draw-params");
        }
        if self.shader_int64 {
            flags.push("i64");
        }
        if self.shader_buffer_int64_atomics {
            flags.push("i64-buffer-atomic");
        }
        if self.shader_shared_int64_atomics {
            flags.push("i64-shared-atomic");
        }
        if self.shader_image_int64_atomics {
            flags.push("i64-image-atomic");
        }
        if self.buffer_device_address {
            flags.push("bda");
        }
        if self.maintenance4 {
            flags.push("m4");
        }
        if self.shader_demote_to_helper_invocation {
            flags.push("demote");
        }
        if self.fragment_shader_barycentric {
            flags.push("barycentric");
        }
        if self.mesh_shader {
            flags.push("mesh");
        }
        if self.task_shader {
            flags.push("task");
        }
        if self.compute_derivative_group_linear {
            flags.push("compute-dx-linear");
        }
        if self.compute_derivative_group_quads {
            flags.push("compute-dx-quads");
        }
        format!("larp-vk:vulkan1.3:{}", flags.join(","))
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct HeapBudget {
    pub index: u32,
    pub size: u64,
    pub budget: u64,
    pub usage: u64,
    pub device_local: bool,
}

impl HeapBudget {
    pub fn available(&self) -> u64 {
        self.budget.saturating_sub(self.usage)
    }
}

pub struct Device {
    pub entry: ash::Entry,
    pub instance: ash::Instance,
    pub physical: vk::PhysicalDevice,
    pub device: ash::Device,
    pub queue: vk::Queue,
    pub queue_family: u32,
    pub info: DeviceInfo,
    pub memory_properties: vk::PhysicalDeviceMemoryProperties,
    pub memory_budget_supported: bool,
    pub memory_priority_supported: bool,
    pub pageable_memory_supported: bool,
    pub shader_features: ShaderFeatures,
}

impl Device {
    /// Create a headless Vulkan 1.3 device with graphics+compute and memory-budget support.
    pub fn new_headless(requested: &str, validation: bool) -> Result<Self> {
        // SAFETY: loading the Vulkan loader is safe.
        let entry = unsafe { ash::Entry::load().context("load Vulkan loader")? };
        let app_name = c"larp-vk";
        let app = vk::ApplicationInfo::default()
            .application_name(app_name)
            .api_version(vk::make_api_version(0, 1, 3, 0));
        let layers: Vec<*const i8> = if validation {
            vec![c"VK_LAYER_KHRONOS_validation".as_ptr()]
        } else {
            Vec::new()
        };
        let instance_info = vk::InstanceCreateInfo::default()
            .application_info(&app)
            .enabled_layer_names(&layers);
        let instance = unsafe {
            entry
                .create_instance(&instance_info, None)
                .context("create instance")?
        };
        let devices = enumerate_devices(&instance)?;
        let index = select_device(&devices, requested)?;
        let info = devices[index].clone();
        let physical = unsafe { instance.enumerate_physical_devices()?[index] };
        let family = unsafe { instance.get_physical_device_queue_family_properties(physical) }
            .iter()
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
        let mut device_exts = Vec::new();
        let memory_budget_supported = info.has_extension(MEMORY_BUDGET_EXT.to_str()?);
        if memory_budget_supported {
            device_exts.push(MEMORY_BUDGET_EXT.as_ptr());
        }
        let memory_priority_supported = info.has_extension(MEMORY_PRIORITY_EXT.to_str()?);
        if memory_priority_supported {
            device_exts.push(MEMORY_PRIORITY_EXT.as_ptr());
        }
        let pageable_memory_supported = info.has_extension(PAGEABLE_MEMORY_EXT.to_str()?);
        if pageable_memory_supported {
            device_exts.push(PAGEABLE_MEMORY_EXT.as_ptr());
        }
        let mesh_supported = info.has_extension(MESH_SHADER_EXT.to_str()?);
        if mesh_supported {
            device_exts.push(MESH_SHADER_EXT.as_ptr());
        }
        let barycentric_supported = info.has_extension(FRAGMENT_BARYCENTRIC_EXT.to_str()?);
        if barycentric_supported {
            device_exts.push(FRAGMENT_BARYCENTRIC_EXT.as_ptr());
        }
        let image_int64_atomics_supported =
            info.has_extension(SHADER_IMAGE_INT64_ATOMICS_EXT.to_str()?);
        if image_int64_atomics_supported {
            device_exts.push(SHADER_IMAGE_INT64_ATOMICS_EXT.as_ptr());
        }
        let compute_derivatives_supported =
            info.has_extension(COMPUTE_SHADER_DERIVATIVES_EXT.to_str()?);
        if compute_derivatives_supported {
            device_exts.push(COMPUTE_SHADER_DERIVATIVES_EXT.as_ptr());
        }

        // Query the core 1.1/1.2/1.3 feature sets plus the optional shader extensions in use.
        let mut q11 = vk::PhysicalDeviceVulkan11Features::default();
        let mut q12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut q13 = vk::PhysicalDeviceVulkan13Features::default();
        let mut q_features = vk::PhysicalDeviceFeatures2::default()
            .push_next(&mut q11)
            .push_next(&mut q12)
            .push_next(&mut q13);
        // SAFETY: all chained structs are valid and live through the call.
        unsafe { instance.get_physical_device_features2(physical, &mut q_features) };
        let base_features = q_features.features;

        let mut q_mesh = vk::PhysicalDeviceMeshShaderFeaturesEXT::default();
        if mesh_supported {
            let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut q_mesh);
            // SAFETY: extension is supported on this physical device.
            unsafe { instance.get_physical_device_features2(physical, &mut f2) };
        }
        let mut q_barycentric = vk::PhysicalDeviceFragmentShaderBarycentricFeaturesKHR::default();
        if barycentric_supported {
            let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut q_barycentric);
            // SAFETY: extension is supported on this physical device.
            unsafe { instance.get_physical_device_features2(physical, &mut f2) };
        }
        let mut q_image_int64 = vk::PhysicalDeviceShaderImageAtomicInt64FeaturesEXT::default();
        if image_int64_atomics_supported {
            let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut q_image_int64);
            // SAFETY: extension is supported on this physical device.
            unsafe { instance.get_physical_device_features2(physical, &mut f2) };
        }
        let mut q_derivatives = vk::PhysicalDeviceComputeShaderDerivativesFeaturesNV::default();
        if compute_derivatives_supported {
            let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut q_derivatives);
            // SAFETY: extension is supported on this physical device.
            unsafe { instance.get_physical_device_features2(physical, &mut f2) };
        }

        let mut enabled11 = vk::PhysicalDeviceVulkan11Features::default();
        enabled11.shader_draw_parameters = q11.shader_draw_parameters;

        let mut enabled12 = vk::PhysicalDeviceVulkan12Features::default();
        enabled12.shader_buffer_int64_atomics = q12.shader_buffer_int64_atomics;
        enabled12.shader_shared_int64_atomics = q12.shader_shared_int64_atomics;
        enabled12.descriptor_indexing = q12.descriptor_indexing;
        enabled12.shader_input_attachment_array_dynamic_indexing =
            q12.shader_input_attachment_array_dynamic_indexing;
        enabled12.shader_uniform_texel_buffer_array_dynamic_indexing =
            q12.shader_uniform_texel_buffer_array_dynamic_indexing;
        enabled12.shader_storage_texel_buffer_array_dynamic_indexing =
            q12.shader_storage_texel_buffer_array_dynamic_indexing;
        enabled12.shader_uniform_buffer_array_non_uniform_indexing =
            q12.shader_uniform_buffer_array_non_uniform_indexing;
        enabled12.shader_sampled_image_array_non_uniform_indexing =
            q12.shader_sampled_image_array_non_uniform_indexing;
        enabled12.shader_storage_buffer_array_non_uniform_indexing =
            q12.shader_storage_buffer_array_non_uniform_indexing;
        enabled12.shader_storage_image_array_non_uniform_indexing =
            q12.shader_storage_image_array_non_uniform_indexing;
        enabled12.shader_input_attachment_array_non_uniform_indexing =
            q12.shader_input_attachment_array_non_uniform_indexing;
        enabled12.shader_uniform_texel_buffer_array_non_uniform_indexing =
            q12.shader_uniform_texel_buffer_array_non_uniform_indexing;
        enabled12.shader_storage_texel_buffer_array_non_uniform_indexing =
            q12.shader_storage_texel_buffer_array_non_uniform_indexing;
        enabled12.runtime_descriptor_array = q12.runtime_descriptor_array;
        enabled12.vulkan_memory_model = q12.vulkan_memory_model;
        enabled12.buffer_device_address = q12.buffer_device_address;
        enabled12.descriptor_binding_uniform_buffer_update_after_bind =
            q12.descriptor_binding_uniform_buffer_update_after_bind;
        enabled12.descriptor_binding_sampled_image_update_after_bind =
            q12.descriptor_binding_sampled_image_update_after_bind;
        enabled12.descriptor_binding_storage_image_update_after_bind =
            q12.descriptor_binding_storage_image_update_after_bind;
        enabled12.descriptor_binding_storage_buffer_update_after_bind =
            q12.descriptor_binding_storage_buffer_update_after_bind;
        enabled12.descriptor_binding_uniform_texel_buffer_update_after_bind =
            q12.descriptor_binding_uniform_texel_buffer_update_after_bind;
        enabled12.descriptor_binding_storage_texel_buffer_update_after_bind =
            q12.descriptor_binding_storage_texel_buffer_update_after_bind;
        enabled12.descriptor_binding_update_unused_while_pending =
            q12.descriptor_binding_update_unused_while_pending;
        enabled12.descriptor_binding_partially_bound = q12.descriptor_binding_partially_bound;
        enabled12.descriptor_binding_variable_descriptor_count =
            q12.descriptor_binding_variable_descriptor_count;

        let mut enabled13 = vk::PhysicalDeviceVulkan13Features::default();
        enabled13.dynamic_rendering = q13.dynamic_rendering;
        enabled13.synchronization2 = q13.synchronization2;
        enabled13.maintenance4 = q13.maintenance4;
        enabled13.shader_demote_to_helper_invocation = q13.shader_demote_to_helper_invocation;

        let mut enabled_mesh = vk::PhysicalDeviceMeshShaderFeaturesEXT::default();
        enabled_mesh.task_shader = q_mesh.task_shader;
        enabled_mesh.mesh_shader = q_mesh.mesh_shader;
        let mut enabled_barycentric =
            vk::PhysicalDeviceFragmentShaderBarycentricFeaturesKHR::default();
        enabled_barycentric.fragment_shader_barycentric = q_barycentric.fragment_shader_barycentric;
        let mut enabled_image_int64 =
            vk::PhysicalDeviceShaderImageAtomicInt64FeaturesEXT::default();
        enabled_image_int64.shader_image_int64_atomics = q_image_int64.shader_image_int64_atomics;
        let mut enabled_derivatives =
            vk::PhysicalDeviceComputeShaderDerivativesFeaturesNV::default();
        enabled_derivatives.compute_derivative_group_quads =
            q_derivatives.compute_derivative_group_quads;
        enabled_derivatives.compute_derivative_group_linear =
            q_derivatives.compute_derivative_group_linear;

        let mut enabled_f2 = vk::PhysicalDeviceFeatures2::default()
            .features(base_features)
            .push_next(&mut enabled11)
            .push_next(&mut enabled12)
            .push_next(&mut enabled13);
        if mesh_supported {
            enabled_f2 = enabled_f2.push_next(&mut enabled_mesh);
        }
        if barycentric_supported {
            enabled_f2 = enabled_f2.push_next(&mut enabled_barycentric);
        }
        if image_int64_atomics_supported {
            enabled_f2 = enabled_f2.push_next(&mut enabled_image_int64);
        }
        if compute_derivatives_supported {
            enabled_f2 = enabled_f2.push_next(&mut enabled_derivatives);
        }
        let device_info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queue_info)
            .enabled_extension_names(&device_exts)
            .push_next(&mut enabled_f2);
        let device = unsafe {
            instance
                .create_device(physical, &device_info, None)
                .context("create logical device")?
        };
        let queue = unsafe { device.get_device_queue(family, 0) };
        let memory_properties = unsafe { instance.get_physical_device_memory_properties(physical) };

        let shader_features = ShaderFeatures {
            shader_draw_parameters: q11.shader_draw_parameters == vk::TRUE,
            shader_int64: base_features.shader_int64 == vk::TRUE,
            shader_buffer_int64_atomics: q12.shader_buffer_int64_atomics == vk::TRUE,
            shader_shared_int64_atomics: q12.shader_shared_int64_atomics == vk::TRUE,
            shader_image_int64_atomics: image_int64_atomics_supported
                && q_image_int64.shader_image_int64_atomics == vk::TRUE,
            vulkan_memory_model: q12.vulkan_memory_model == vk::TRUE,
            descriptor_indexing: q12.descriptor_indexing == vk::TRUE,
            runtime_descriptor_array: q12.runtime_descriptor_array == vk::TRUE,
            sampled_image_array_non_uniform_indexing: q12
                .shader_sampled_image_array_non_uniform_indexing
                == vk::TRUE,
            storage_image_array_non_uniform_indexing: q12
                .shader_storage_image_array_non_uniform_indexing
                == vk::TRUE,
            uniform_texel_buffer_array_non_uniform_indexing: q12
                .shader_uniform_texel_buffer_array_non_uniform_indexing
                == vk::TRUE,
            storage_texel_buffer_array_non_uniform_indexing: q12
                .shader_storage_texel_buffer_array_non_uniform_indexing
                == vk::TRUE,
            buffer_device_address: q12.buffer_device_address == vk::TRUE,
            maintenance4: q13.maintenance4 == vk::TRUE,
            shader_demote_to_helper_invocation: q13.shader_demote_to_helper_invocation == vk::TRUE,
            fragment_shader_barycentric: barycentric_supported
                && q_barycentric.fragment_shader_barycentric == vk::TRUE,
            mesh_shader: mesh_supported && q_mesh.mesh_shader == vk::TRUE,
            task_shader: mesh_supported && q_mesh.task_shader == vk::TRUE,
            compute_derivative_group_linear: compute_derivatives_supported
                && q_derivatives.compute_derivative_group_linear == vk::TRUE,
            compute_derivative_group_quads: compute_derivatives_supported
                && q_derivatives.compute_derivative_group_quads == vk::TRUE,
        };

        Ok(Self {
            entry,
            instance,
            physical,
            device,
            queue,
            queue_family: family,
            info,
            memory_properties,
            memory_budget_supported,
            memory_priority_supported,
            pageable_memory_supported,
            shader_features,
        })
    }

    /// Cache-key fingerprint describing the shader features enabled on this device.
    pub fn shader_feature_key(&self) -> String {
        self.shader_features.cache_key()
    }

    pub fn heap_budgets(&self) -> Result<Vec<HeapBudget>> {
        // SAFETY: the property structs are valid, chained, and live through the call.
        unsafe {
            let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
            let mut props2 = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget);
            self.instance
                .get_physical_device_memory_properties2(self.physical, &mut props2);
            let props = props2.memory_properties;
            let mut out = Vec::with_capacity(props.memory_heap_count as usize);
            for i in 0..props.memory_heap_count as usize {
                let size = props.memory_heaps[i].size;
                let (budget_bytes, usage_bytes) = if self.memory_budget_supported {
                    (budget.heap_budget[i], budget.heap_usage[i])
                } else {
                    (size, 0)
                };
                out.push(HeapBudget {
                    index: i as u32,
                    size,
                    budget: budget_bytes,
                    usage: usage_bytes,
                    device_local: props.memory_heaps[i]
                        .flags
                        .contains(vk::MemoryHeapFlags::DEVICE_LOCAL),
                });
            }
            Ok(out)
        }
    }

    pub fn format_properties(&self, format: vk::Format) -> vk::FormatProperties {
        // SAFETY: plain format query on a live physical device.
        unsafe {
            self.instance
                .get_physical_device_format_properties(self.physical, format)
        }
    }

    pub fn wait_idle(&self) -> Result<()> {
        // SAFETY: queue belongs to this device.
        unsafe {
            self.device
                .queue_wait_idle(self.queue)
                .context("queue wait idle")?
        };
        Ok(())
    }

    pub fn create_command_pool(&self) -> Result<vk::CommandPool> {
        let info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(self.queue_family)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        // SAFETY: valid create info on this device.
        let pool = unsafe {
            self.device
                .create_command_pool(&info, None)
                .context("create command pool")?
        };
        alloc_trace::record_alloc(Site::CommandPool, 0);
        Ok(pool)
    }

    pub fn destroy_command_pool(&self, pool: vk::CommandPool) {
        // SAFETY: pool belongs to this device and all command buffers from it are idle.
        unsafe { self.device.destroy_command_pool(pool, None) };
        alloc_trace::record_free(Site::CommandPool, 0);
    }

    pub fn allocate_one(&self, pool: vk::CommandPool) -> Result<vk::CommandBuffer> {
        let info = vk::CommandBufferAllocateInfo::default()
            .command_pool(pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        // SAFETY: pool belongs to this device.
        let buffers = unsafe {
            self.device
                .allocate_command_buffers(&info)
                .context("allocate command buffer")?
        };
        let cmd = buffers
            .first()
            .copied()
            .context("no command buffer returned")?;
        alloc_trace::record_alloc(Site::CommandBuffer, 0);
        Ok(cmd)
    }

    pub fn create_binary_semaphore(&self) -> Result<vk::Semaphore> {
        // SAFETY: valid create info on this device.
        unsafe {
            self.device
                .create_semaphore(&vk::SemaphoreCreateInfo::default(), None)
                .context("create semaphore")
        }
    }

    pub fn create_fence(&self, signaled: bool) -> Result<vk::Fence> {
        let flags = if signaled {
            vk::FenceCreateFlags::SIGNALED
        } else {
            vk::FenceCreateFlags::empty()
        };
        // SAFETY: valid create info on this device.
        unsafe {
            self.device
                .create_fence(&vk::FenceCreateInfo::default().flags(flags), None)
                .context("create fence")
        }
    }

    pub fn submit_single(&self, command: vk::CommandBuffer) -> Result<()> {
        let fence = self.create_fence(false)?;
        let commands = [command];
        let submit = [vk::SubmitInfo::default().command_buffers(&commands)];
        // SAFETY: command buffer is valid, queue belongs to this device, and we wait for completion.
        let result = unsafe {
            self.device
                .queue_submit(self.queue, &submit, fence)
                .context("queue submit")
                .and_then(|()| {
                    self.device
                        .wait_for_fences(&[fence], true, 30_000_000_000)
                        .context("wait fence")
                })
        };
        // SAFETY: fence is no longer in use after the wait (or failed submit path).
        unsafe { self.device.destroy_fence(fence, None) };
        result
    }

    pub fn format_supported(&self, format: vk::Format, usage: vk::FormatFeatureFlags) -> bool {
        let props = self.format_properties(format);
        let supported = match usage {
            u if u.contains(vk::FormatFeatureFlags::SAMPLED_IMAGE) => {
                props.optimal_tiling_features.contains(usage)
            }
            u if u == vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT => {
                props.optimal_tiling_features.contains(usage)
            }
            _ => {
                props.optimal_tiling_features.contains(usage)
                    || props.buffer_features.contains(usage)
            }
        };
        supported && format != vk::Format::UNDEFINED
    }
}

impl Drop for Device {
    fn drop(&mut self) {
        // SAFETY: the owner must destroy child resources before dropping Device.
        unsafe {
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

/// Verify a format is not an unknown placeholder and return a readable error when unsupported.
pub fn require_format(
    device: &Device,
    format: vk::Format,
    usage: vk::FormatFeatureFlags,
) -> Result<()> {
    if device
        .format_properties(format)
        .optimal_tiling_features
        .is_empty()
        && device.format_properties(format).buffer_features.is_empty()
    {
        bail!("format {format:?} has no features");
    }
    if matches!(usage, u if u.contains(vk::FormatFeatureFlags::SAMPLED_IMAGE))
        && !device.format_supported(format, usage)
    {
        bail!(
            "format {format:?} does not support {usage:?} on {}",
            device.info.name
        );
    }
    Ok(())
}
