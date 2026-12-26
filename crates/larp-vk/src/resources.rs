//! Buffers, images, image views, and a tracked Vulkan memory allocator.

use crate::Device;
use crate::alloc_trace::{self, Site};
use crate::format::FormatInfo;
use anyhow::{Context, Result, bail};
use ash::vk;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryClass {
    DeviceLocal,
    Staging,
    Readback,
}

#[derive(Debug, Clone, Copy)]
pub struct Allocation {
    pub memory: vk::DeviceMemory,
    pub size: u64,
    pub type_index: u32,
    pub heap_index: u32,
    pub properties: vk::MemoryPropertyFlags,
}

impl Allocation {
    pub fn destroy(self, device: &Device) {
        // SAFETY: the allocation is owned by the caller and all bound resources are destroyed first.
        unsafe { device.device.free_memory(self.memory, None) };
    }
}

pub struct GpuAllocator<'a> {
    pub device: &'a Device,
    allocated_by_heap: Vec<u64>,
}

impl<'a> GpuAllocator<'a> {
    pub fn new(device: &'a Device) -> Self {
        Self {
            device,
            allocated_by_heap: vec![0; device.memory_properties.memory_heap_count as usize],
        }
    }

    pub fn allocated_by_heap(&self) -> &[u64] {
        &self.allocated_by_heap
    }

    pub fn allocated_total(&self) -> u64 {
        self.allocated_by_heap.iter().sum()
    }

    pub fn deallocate(&mut self, allocation: &Allocation) {
        let heap = allocation.heap_index as usize;
        if let Some(v) = self.allocated_by_heap.get_mut(heap) {
            *v = v.saturating_sub(allocation.size);
        }
        alloc_trace::record_free(Site::DeviceMemory, allocation.size);
    }

    pub fn choose_type(&self, type_bits: u32, class: MemoryClass) -> Result<u32> {
        let mut candidates = Vec::new();
        for i in 0..self.device.memory_properties.memory_type_count {
            if type_bits & (1 << i) == 0 {
                continue;
            }
            let t = self.device.memory_properties.memory_types[i as usize];
            let f = t.property_flags;
            let score = match class {
                MemoryClass::DeviceLocal => {
                    if !f.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL) {
                        continue;
                    }
                    if f.contains(vk::MemoryPropertyFlags::HOST_VISIBLE) {
                        1
                    } else {
                        10
                    }
                }
                MemoryClass::Staging | MemoryClass::Readback => {
                    if !f.contains(
                        vk::MemoryPropertyFlags::HOST_VISIBLE
                            | vk::MemoryPropertyFlags::HOST_COHERENT,
                    ) {
                        continue;
                    }
                    let mut s = 0;
                    if !f.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL) {
                        s += 10;
                    }
                    if f.contains(vk::MemoryPropertyFlags::HOST_CACHED) {
                        s += 3;
                    }
                    if matches!(class, MemoryClass::Readback)
                        && f.contains(vk::MemoryPropertyFlags::HOST_CACHED)
                    {
                        s += 4;
                    }
                    s
                }
            };
            candidates.push((score, i));
        }
        candidates.sort_by_key(|(score, _)| std::cmp::Reverse(*score));
        candidates
            .first()
            .map(|(_, i)| *i)
            .with_context(|| format!("no memory type for {class:?} (type bits {type_bits:#x})"))
    }

    pub fn allocate(
        &mut self,
        requirements: vk::MemoryRequirements,
        class: MemoryClass,
    ) -> Result<Allocation> {
        let type_index = self.choose_type(requirements.memory_type_bits, class)?;
        let mt = self.device.memory_properties.memory_types[type_index as usize];
        let heap_index = mt.heap_index;
        let info = vk::MemoryAllocateInfo::default()
            .allocation_size(requirements.size)
            .memory_type_index(type_index);
        // SAFETY: type index came from the device's memory types and matches the requirements bits.
        let memory = unsafe {
            self.device
                .device
                .allocate_memory(&info, None)
                .with_context(|| format!("allocate {} bytes for {class:?}", requirements.size))?
        };
        self.allocated_by_heap[heap_index as usize] += requirements.size;
        alloc_trace::record_alloc(Site::DeviceMemory, requirements.size);
        Ok(Allocation {
            memory,
            size: requirements.size,
            type_index,
            heap_index,
            properties: mt.property_flags,
        })
    }
}

pub struct GpuBuffer<'a> {
    pub buffer: vk::Buffer,
    pub allocation: Allocation,
    pub size: u64,
    device: &'a Device,
}

impl<'a> GpuBuffer<'a> {
    pub fn new(
        device: &'a Device,
        allocator: &mut GpuAllocator<'a>,
        size: u64,
        usage: vk::BufferUsageFlags,
        class: MemoryClass,
    ) -> Result<Self> {
        let info = vk::BufferCreateInfo::default()
            .size(size.max(1))
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        // SAFETY: valid buffer create info.
        let buffer = unsafe {
            device
                .device
                .create_buffer(&info, None)
                .context("create buffer")?
        };
        // SAFETY: buffer is live.
        let req = unsafe { device.device.get_buffer_memory_requirements(buffer) };
        let allocation = match allocator.allocate(req, class) {
            Ok(a) => a,
            Err(e) => {
                // SAFETY: buffer is live and unbound.
                unsafe { device.device.destroy_buffer(buffer, None) };
                return Err(e);
            }
        };
        // SAFETY: allocation satisfies the buffer's requirements.
        if let Err(e) = unsafe {
            device
                .device
                .bind_buffer_memory(buffer, allocation.memory, 0)
        } {
            // SAFETY: buffer and allocation are live; buffer was not successfully bound.
            allocator.deallocate(&allocation);
            unsafe {
                device.device.destroy_buffer(buffer, None);
                device.device.free_memory(allocation.memory, None);
            }
            return Err(e).context("bind buffer memory");
        }
        alloc_trace::record_alloc(Site::Buffer, size);
        Ok(Self {
            buffer,
            allocation,
            size,
            device,
        })
    }

    pub fn map_read<T>(&self) -> Result<&[T]> {
        if self
            .allocation
            .properties
            .contains(vk::MemoryPropertyFlags::HOST_VISIBLE)
        {
            // SAFETY: host-visible allocation; caller reads after queue wait and keep the buffer alive.
            let ptr = unsafe {
                self.device.device.map_memory(
                    self.allocation.memory,
                    0,
                    self.allocation.size,
                    vk::MemoryMapFlags::empty(),
                )?
            } as *const T;
            let count = self.size as usize / std::mem::size_of::<T>();
            // SAFETY: mapped range covers self.size bytes.
            Ok(unsafe { std::slice::from_raw_parts(ptr, count) })
        } else {
            bail!("buffer memory is not host-visible")
        }
    }

    pub fn map_write<T>(&self) -> Result<&mut [T]> {
        if self
            .allocation
            .properties
            .contains(vk::MemoryPropertyFlags::HOST_VISIBLE)
        {
            // SAFETY: host-visible allocation; the caller holds &mut self and writes before submission.
            let ptr = unsafe {
                self.device.device.map_memory(
                    self.allocation.memory,
                    0,
                    self.allocation.size,
                    vk::MemoryMapFlags::empty(),
                )?
            } as *mut T;
            let count = self.size as usize / std::mem::size_of::<T>();
            // SAFETY: mapped range covers self.size bytes.
            Ok(unsafe { std::slice::from_raw_parts_mut(ptr, count) })
        } else {
            bail!("buffer memory is not host-visible")
        }
    }

    pub fn unmap(&self) {
        if self
            .allocation
            .properties
            .contains(vk::MemoryPropertyFlags::HOST_VISIBLE)
        {
            // SAFETY: mapping belongs to this allocation.
            unsafe { self.device.device.unmap_memory(self.allocation.memory) };
        }
    }

    pub fn destroy_with(self, allocator: &mut GpuAllocator<'_>) {
        allocator.deallocate(&self.allocation);
        self.destroy();
    }

    pub fn destroy(self) {
        // SAFETY: caller has finished all GPU use of the buffer.
        unsafe {
            self.device.device.destroy_buffer(self.buffer, None);
            self.device.device.free_memory(self.allocation.memory, None);
        }
        alloc_trace::record_free(Site::Buffer, self.size);
    }
}

pub struct GpuImage<'a> {
    pub image: vk::Image,
    pub allocation: Allocation,
    pub format: FormatInfo,
    pub extent: vk::Extent3D,
    pub mip_levels: u32,
    pub array_layers: u32,
    device: &'a Device,
}

impl<'a> GpuImage<'a> {
    pub fn new(
        device: &'a Device,
        allocator: &mut GpuAllocator<'a>,
        format: FormatInfo,
        extent: vk::Extent3D,
        usage: vk::ImageUsageFlags,
        mip_levels: u32,
        array_layers: u32,
    ) -> Result<Self> {
        let info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(format.vk)
            .extent(extent)
            .mip_levels(mip_levels.max(1))
            .array_layers(array_layers.max(1))
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        // SAFETY: valid image create info.
        let image = unsafe {
            device
                .device
                .create_image(&info, None)
                .context("create image")?
        };
        // SAFETY: image is live.
        let req = unsafe { device.device.get_image_memory_requirements(image) };
        let allocation = match allocator.allocate(req, MemoryClass::DeviceLocal) {
            Ok(a) => a,
            Err(e) => {
                unsafe { device.device.destroy_image(image, None) };
                return Err(e);
            }
        };
        // SAFETY: allocation satisfies the image's requirements.
        if let Err(e) = unsafe { device.device.bind_image_memory(image, allocation.memory, 0) } {
            allocator.deallocate(&allocation);
            unsafe {
                device.device.destroy_image(image, None);
                device.device.free_memory(allocation.memory, None);
            }
            return Err(e).context("bind image memory");
        }
        alloc_trace::record_alloc(Site::Image, allocation.size);
        Ok(Self {
            image,
            allocation,
            format,
            extent,
            mip_levels: mip_levels.max(1),
            array_layers: array_layers.max(1),
            device,
        })
    }

    pub fn subresource_range(
        &self,
        base_mip: u32,
        level_count: u32,
        base_layer: u32,
        layer_count: u32,
        aspect: vk::ImageAspectFlags,
    ) -> vk::ImageSubresourceRange {
        vk::ImageSubresourceRange {
            aspect_mask: aspect,
            base_mip_level: base_mip,
            level_count,
            base_array_layer: base_layer,
            layer_count,
        }
    }

    pub fn create_view(
        &self,
        view_type: vk::ImageViewType,
        base_mip: u32,
        level_count: u32,
        base_layer: u32,
        layer_count: u32,
    ) -> Result<vk::ImageView> {
        let info = vk::ImageViewCreateInfo::default()
            .image(self.image)
            .view_type(view_type)
            .format(self.format.vk)
            .subresource_range(self.subresource_range(
                base_mip,
                level_count,
                base_layer,
                layer_count,
                self.format.aspect,
            ));
        // SAFETY: valid image view create info.
        unsafe {
            self.device
                .device
                .create_image_view(&info, None)
                .context("create image view")
        }
    }

    pub fn destroy_with(self, allocator: &mut GpuAllocator<'_>) {
        allocator.deallocate(&self.allocation);
        self.destroy();
    }

    pub fn destroy(self) {
        // SAFETY: caller has destroyed views and finished GPU use.
        unsafe {
            self.device.device.destroy_image(self.image, None);
            self.device.device.free_memory(self.allocation.memory, None);
        }
        alloc_trace::record_free(Site::Image, self.allocation.size);
    }
}

pub fn copy_buffer_to_image(
    device: &Device,
    command: vk::CommandBuffer,
    buffer: vk::Buffer,
    image: &GpuImage<'_>,
    base_layer: u32,
    layer_count: u32,
    mip_level: u32,
) {
    let region = vk::BufferImageCopy::default()
        .buffer_offset(0)
        .buffer_row_length(0)
        .buffer_image_height(0)
        .image_subresource(vk::ImageSubresourceLayers {
            aspect_mask: image.format.aspect,
            mip_level,
            base_array_layer: base_layer,
            layer_count,
        })
        .image_offset(vk::Offset3D { x: 0, y: 0, z: 0 })
        .image_extent(image.extent);
    // SAFETY: command buffer is recording and handles are valid for its device.
    unsafe {
        device.device.cmd_copy_buffer_to_image(
            command,
            buffer,
            image.image,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            &[region],
        )
    };
}

pub fn copy_image_to_buffer(
    device: &Device,
    command: vk::CommandBuffer,
    image: &GpuImage<'_>,
    buffer: vk::Buffer,
    base_layer: u32,
    layer_count: u32,
    mip_level: u32,
) {
    let region = vk::BufferImageCopy::default()
        .buffer_offset(0)
        .buffer_row_length(0)
        .buffer_image_height(0)
        .image_subresource(vk::ImageSubresourceLayers {
            aspect_mask: image.format.aspect,
            mip_level,
            base_array_layer: base_layer,
            layer_count,
        })
        .image_offset(vk::Offset3D { x: 0, y: 0, z: 0 })
        .image_extent(image.extent);
    // SAFETY: command buffer is recording and handles are valid for its device.
    unsafe {
        device.device.cmd_copy_image_to_buffer(
            command,
            image.image,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            buffer,
            &[region],
        )
    };
}

pub fn copy_buffer_to_buffer(
    device: &Device,
    command: vk::CommandBuffer,
    src: vk::Buffer,
    dst: vk::Buffer,
    bytes: u64,
) {
    let region = vk::BufferCopy::default()
        .src_offset(0)
        .dst_offset(0)
        .size(bytes);
    // SAFETY: command buffer is recording and ranges fit the buffers.
    unsafe { device.device.cmd_copy_buffer(command, src, dst, &[region]) };
}
