//! Descriptor-set layouts, allocation, updates, and the dxil-spirv bindless heap model.

use crate::Device;
use anyhow::{Context, Result, bail};
use ash::vk;

/// Descriptor sets emitted by `dxil-spirv --bindless`. Each set has one runtime-sized array at
/// binding 0, holding descriptors of a single Vulkan type.
pub const BINDLESS_SAMPLED_IMAGE_SET: u32 = 0;
pub const BINDLESS_UNIFORM_TEXEL_BUFFER_SET: u32 = 1;
pub const BINDLESS_SAMPLER_SET: u32 = 2;
pub const BINDLESS_STORAGE_IMAGE_SET: u32 = 3;
pub const BINDLESS_STORAGE_TEXEL_BUFFER_SET: u32 = 4;
pub const BINDLESS_UNIFORM_BUFFER_SET: u32 = 5;
pub const BINDLESS_SET_COUNT: usize = 6;
/// `dxil-spirv --bindless` reserves eight dwords (32 bytes) for the root-parameter block.
pub const BINDLESS_ROOT_PARAMETERS_BYTES: u32 = 32;

#[derive(Debug, Clone)]
pub struct DescriptorBindingSpec {
    pub binding: u32,
    pub ty: vk::DescriptorType,
    pub count: u32,
    pub stage_flags: vk::ShaderStageFlags,
    pub flags: vk::DescriptorBindingFlags,
    pub immutable_samplers: Vec<vk::Sampler>,
}

impl DescriptorBindingSpec {
    pub fn new(binding: u32, ty: vk::DescriptorType) -> Self {
        Self {
            binding,
            ty,
            count: 1,
            stage_flags: vk::ShaderStageFlags::ALL_GRAPHICS | vk::ShaderStageFlags::COMPUTE,
            flags: vk::DescriptorBindingFlags::empty(),
            immutable_samplers: Vec::new(),
        }
    }

    pub fn count(mut self, count: u32) -> Self {
        self.count = count;
        self
    }

    pub fn stages(mut self, stage_flags: vk::ShaderStageFlags) -> Self {
        self.stage_flags = stage_flags;
        self
    }

    pub fn flags(mut self, flags: vk::DescriptorBindingFlags) -> Self {
        self.flags = flags;
        self
    }

    pub fn variable_count_max(mut self, max: u32) -> Self {
        self.count = max;
        self.flags |= vk::DescriptorBindingFlags::VARIABLE_DESCRIPTOR_COUNT;
        self
    }

    pub fn immutable_samplers(mut self, samplers: &[vk::Sampler]) -> Self {
        self.immutable_samplers = samplers.to_vec();
        self
    }
}

/// Owned `VkDescriptorSetLayout` plus the binding descriptions used to build it.
pub struct DescriptorSetLayout {
    pub handle: vk::DescriptorSetLayout,
    pub bindings: Vec<DescriptorBindingSpec>,
}

impl DescriptorSetLayout {
    pub fn new(device: &Device, bindings: &[DescriptorBindingSpec]) -> Result<Self> {
        let vk_bindings: Vec<vk::DescriptorSetLayoutBinding> = bindings
            .iter()
            .map(|b| {
                let binding = vk::DescriptorSetLayoutBinding::default()
                    .binding(b.binding)
                    .descriptor_type(b.ty)
                    .descriptor_count(b.count)
                    .stage_flags(b.stage_flags);
                // ash's immutable_samplers() sets descriptor_count from the slice length, so only
                // call it when immutable samplers are actually present.
                if b.immutable_samplers.is_empty() {
                    binding
                } else {
                    binding.immutable_samplers(&b.immutable_samplers)
                }
            })
            .collect();
        let binding_flags: Vec<vk::DescriptorBindingFlags> =
            bindings.iter().map(|b| b.flags).collect();
        let has_flags = binding_flags.iter().any(|f| !f.is_empty());
        let update_after_bind = bindings.iter().any(|b| {
            b.flags
                .contains(vk::DescriptorBindingFlags::UPDATE_AFTER_BIND)
        });
        let mut flags_info =
            vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&binding_flags);
        let mut info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&vk_bindings);
        if update_after_bind {
            info = info.flags(vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL);
        }
        if has_flags {
            info = info.push_next(&mut flags_info);
        }
        // SAFETY: all descriptor binding arrays live through the call and use supported features.
        let handle = unsafe {
            device
                .device
                .create_descriptor_set_layout(&info, None)
                .context("create descriptor set layout")?
        };
        Ok(Self {
            handle,
            bindings: bindings.to_vec(),
        })
    }

    pub fn bindings(&self) -> &[DescriptorBindingSpec] {
        &self.bindings
    }

    pub fn variable_binding(&self) -> Option<u32> {
        self.bindings.iter().find_map(|b| {
            b.flags
                .contains(vk::DescriptorBindingFlags::VARIABLE_DESCRIPTOR_COUNT)
                .then_some(b.binding)
        })
    }

    pub fn destroy(self, device: &Device) {
        // SAFETY: the caller destroys dependent pipeline layouts and sets first.
        unsafe {
            device
                .device
                .destroy_descriptor_set_layout(self.handle, None);
        }
    }
}

/// Thin wrapper around a `VkDescriptorPool` with single- or variable-count set allocation.
pub struct DescriptorAllocator {
    pub pool: vk::DescriptorPool,
    pub max_sets: u32,
}

impl DescriptorAllocator {
    pub fn new(
        device: &Device,
        max_sets: u32,
        pool_sizes: &[vk::DescriptorPoolSize],
        flags: vk::DescriptorPoolCreateFlags,
    ) -> Result<Self> {
        let info = vk::DescriptorPoolCreateInfo::default()
            .flags(flags)
            .max_sets(max_sets)
            .pool_sizes(pool_sizes);
        // SAFETY: valid create info on this device.
        let pool = unsafe {
            device
                .device
                .create_descriptor_pool(&info, None)
                .context("create descriptor pool")?
        };
        Ok(Self { pool, max_sets })
    }

    pub fn allocate(
        &self,
        device: &Device,
        layouts: &[vk::DescriptorSetLayout],
        variable_counts: Option<&[u32]>,
    ) -> Result<Vec<vk::DescriptorSet>> {
        if let Some(counts) = variable_counts {
            if counts.len() != layouts.len() {
                bail!(
                    "{} variable descriptor counts for {} layouts",
                    counts.len(),
                    layouts.len()
                );
            }
            let mut vc = vk::DescriptorSetVariableDescriptorCountAllocateInfo::default()
                .descriptor_counts(counts);
            let info = vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(self.pool)
                .set_layouts(layouts)
                .push_next(&mut vc);
            // SAFETY: layouts and variable counts live through the call.
            return unsafe {
                device
                    .device
                    .allocate_descriptor_sets(&info)
                    .context("allocate descriptor sets")
            };
        }
        let info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(self.pool)
            .set_layouts(layouts);
        // SAFETY: layouts live through the call.
        unsafe {
            device
                .device
                .allocate_descriptor_sets(&info)
                .context("allocate descriptor sets")
        }
    }

    pub fn reset(&self, device: &Device) -> Result<()> {
        // SAFETY: caller must not have sets in flight on any queue.
        unsafe {
            device
                .device
                .reset_descriptor_pool(self.pool, vk::DescriptorPoolResetFlags::empty())
                .context("reset descriptor pool")
        }
    }

    pub fn destroy(self, device: &Device) {
        // SAFETY: all descriptor sets from this pool are no longer in use.
        unsafe {
            device.device.destroy_descriptor_pool(self.pool, None);
        }
    }
}

pub fn write_sampled_image(
    device: &Device,
    set: vk::DescriptorSet,
    binding: u32,
    index: u32,
    view: vk::ImageView,
    layout: vk::ImageLayout,
) {
    let info = [vk::DescriptorImageInfo::default()
        .image_view(view)
        .image_layout(layout)];
    let write = [vk::WriteDescriptorSet::default()
        .dst_set(set)
        .dst_binding(binding)
        .dst_array_element(index)
        .descriptor_count(1)
        .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
        .image_info(&info)];
    // SAFETY: descriptor set is live and `info` outlives this call.
    unsafe { device.device.update_descriptor_sets(&write, &[]) };
}

pub fn write_storage_image(
    device: &Device,
    set: vk::DescriptorSet,
    binding: u32,
    index: u32,
    view: vk::ImageView,
    layout: vk::ImageLayout,
) {
    let info = [vk::DescriptorImageInfo::default()
        .image_view(view)
        .image_layout(layout)];
    let write = [vk::WriteDescriptorSet::default()
        .dst_set(set)
        .dst_binding(binding)
        .dst_array_element(index)
        .descriptor_count(1)
        .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
        .image_info(&info)];
    // SAFETY: descriptor set is live and `info` outlives this call.
    unsafe { device.device.update_descriptor_sets(&write, &[]) };
}

pub fn write_sampler(
    device: &Device,
    set: vk::DescriptorSet,
    binding: u32,
    index: u32,
    sampler: vk::Sampler,
) {
    let info = [vk::DescriptorImageInfo::default().sampler(sampler)];
    let write = [vk::WriteDescriptorSet::default()
        .dst_set(set)
        .dst_binding(binding)
        .dst_array_element(index)
        .descriptor_count(1)
        .descriptor_type(vk::DescriptorType::SAMPLER)
        .image_info(&info)];
    // SAFETY: descriptor set is live and `info` outlives this call.
    unsafe { device.device.update_descriptor_sets(&write, &[]) };
}

pub fn write_buffer(
    device: &Device,
    set: vk::DescriptorSet,
    binding: u32,
    index: u32,
    ty: vk::DescriptorType,
    buffer: vk::Buffer,
    offset: u64,
    range: u64,
) {
    let info = [vk::DescriptorBufferInfo::default()
        .buffer(buffer)
        .offset(offset)
        .range(range)];
    let write = [vk::WriteDescriptorSet::default()
        .dst_set(set)
        .dst_binding(binding)
        .dst_array_element(index)
        .descriptor_count(1)
        .descriptor_type(ty)
        .buffer_info(&info)];
    // SAFETY: descriptor set is live and `info` outlives this call.
    unsafe { device.device.update_descriptor_sets(&write, &[]) };
}

pub fn write_texel_buffer(
    device: &Device,
    set: vk::DescriptorSet,
    binding: u32,
    index: u32,
    ty: vk::DescriptorType,
    view: vk::BufferView,
) {
    let write = [vk::WriteDescriptorSet::default()
        .dst_set(set)
        .dst_binding(binding)
        .dst_array_element(index)
        .descriptor_count(1)
        .descriptor_type(ty)
        .texel_buffer_view(std::slice::from_ref(&view))];
    // SAFETY: descriptor set is live and `view` outlives this call.
    unsafe { device.device.update_descriptor_sets(&write, &[]) };
}

/// The type-separated descriptor heaps expected by `dxil-spirv --bindless` shaders.
pub struct BindlessHeap {
    pub capacity: u32,
    pub layouts: Vec<DescriptorSetLayout>,
    pub sets: Vec<vk::DescriptorSet>,
    pub allocator: DescriptorAllocator,
}

impl BindlessHeap {
    pub fn new(device: &Device, capacity: u32) -> Result<Self> {
        if capacity == 0 {
            bail!("bindless heap capacity must be greater than zero");
        }
        let types = [
            vk::DescriptorType::SAMPLED_IMAGE,
            vk::DescriptorType::UNIFORM_TEXEL_BUFFER,
            vk::DescriptorType::SAMPLER,
            vk::DescriptorType::STORAGE_IMAGE,
            vk::DescriptorType::STORAGE_TEXEL_BUFFER,
            vk::DescriptorType::UNIFORM_BUFFER,
        ];
        let flags = vk::DescriptorBindingFlags::VARIABLE_DESCRIPTOR_COUNT
            | vk::DescriptorBindingFlags::PARTIALLY_BOUND
            | vk::DescriptorBindingFlags::UPDATE_AFTER_BIND;
        let mut layouts = Vec::with_capacity(BINDLESS_SET_COUNT);
        for ty in types {
            let binding = DescriptorBindingSpec::new(0, ty)
                .count(capacity)
                .flags(flags);
            layouts.push(DescriptorSetLayout::new(device, &[binding])?);
        }
        let pool_sizes: Vec<vk::DescriptorPoolSize> = types
            .iter()
            .map(|ty| vk::DescriptorPoolSize {
                ty: *ty,
                descriptor_count: capacity,
            })
            .collect();
        let allocator = DescriptorAllocator::new(
            device,
            BINDLESS_SET_COUNT as u32,
            &pool_sizes,
            vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND,
        )?;
        let layout_handles: Vec<vk::DescriptorSetLayout> =
            layouts.iter().map(|l| l.handle).collect();
        let variable_counts = [capacity; BINDLESS_SET_COUNT];
        let sets = allocator.allocate(device, &layout_handles, Some(&variable_counts))?;
        Ok(Self {
            capacity,
            layouts,
            sets,
            allocator,
        })
    }

    pub fn layout_handles(&self) -> Vec<vk::DescriptorSetLayout> {
        self.layouts.iter().map(|l| l.handle).collect()
    }

    pub fn sampled_image(&self, device: &Device, index: u32, view: vk::ImageView) -> Result<()> {
        self.check_index(index)?;
        write_sampled_image(
            device,
            self.sets[BINDLESS_SAMPLED_IMAGE_SET as usize],
            0,
            index,
            view,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        );
        Ok(())
    }

    pub fn uniform_texel_buffer(
        &self,
        device: &Device,
        index: u32,
        view: vk::BufferView,
    ) -> Result<()> {
        self.check_index(index)?;
        write_texel_buffer(
            device,
            self.sets[BINDLESS_UNIFORM_TEXEL_BUFFER_SET as usize],
            0,
            index,
            vk::DescriptorType::UNIFORM_TEXEL_BUFFER,
            view,
        );
        Ok(())
    }

    pub fn sampler(&self, device: &Device, index: u32, sampler: vk::Sampler) -> Result<()> {
        self.check_index(index)?;
        write_sampler(
            device,
            self.sets[BINDLESS_SAMPLER_SET as usize],
            0,
            index,
            sampler,
        );
        Ok(())
    }

    pub fn storage_image(&self, device: &Device, index: u32, view: vk::ImageView) -> Result<()> {
        self.check_index(index)?;
        write_storage_image(
            device,
            self.sets[BINDLESS_STORAGE_IMAGE_SET as usize],
            0,
            index,
            view,
            vk::ImageLayout::GENERAL,
        );
        Ok(())
    }

    pub fn storage_texel_buffer(
        &self,
        device: &Device,
        index: u32,
        view: vk::BufferView,
    ) -> Result<()> {
        self.check_index(index)?;
        write_texel_buffer(
            device,
            self.sets[BINDLESS_STORAGE_TEXEL_BUFFER_SET as usize],
            0,
            index,
            vk::DescriptorType::STORAGE_TEXEL_BUFFER,
            view,
        );
        Ok(())
    }

    pub fn uniform_buffer(
        &self,
        device: &Device,
        index: u32,
        buffer: vk::Buffer,
        offset: u64,
        range: u64,
    ) -> Result<()> {
        self.check_index(index)?;
        write_buffer(
            device,
            self.sets[BINDLESS_UNIFORM_BUFFER_SET as usize],
            0,
            index,
            vk::DescriptorType::UNIFORM_BUFFER,
            buffer,
            offset,
            range,
        );
        Ok(())
    }

    fn check_index(&self, index: u32) -> Result<()> {
        if index >= self.capacity {
            bail!("bindless index {index} exceeds capacity {}", self.capacity);
        }
        Ok(())
    }

    pub fn destroy(self, device: &Device) {
        self.allocator.destroy(device);
        for layout in self.layouts {
            layout.destroy(device);
        }
    }
}
