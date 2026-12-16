//! Vulkan synchronization2 image-barrier recorder with per-subresource layout tracking.

use crate::Device;
use ash::vk;
use ash::vk::Handle;
use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ImageKey {
    pub image: u64,
    pub aspect: u32,
    pub base_mip: u32,
    pub level_count: u32,
    pub base_layer: u32,
    pub layer_count: u32,
}

impl ImageKey {
    pub fn new(image: vk::Image, range: vk::ImageSubresourceRange) -> Self {
        Self {
            image: image.as_raw(),
            aspect: range.aspect_mask.as_raw(),
            base_mip: range.base_mip_level,
            level_count: range.level_count,
            base_layer: range.base_array_layer,
            layer_count: range.layer_count,
        }
    }
}

/// Tracks the current Vulkan image layout for every recorded subresource range.
#[derive(Default)]
pub struct LayoutTracker {
    layouts: HashMap<ImageKey, vk::ImageLayout>,
}

impl LayoutTracker {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn get(&self, image: vk::Image, range: vk::ImageSubresourceRange) -> vk::ImageLayout {
        self.layouts
            .get(&ImageKey::new(image, range))
            .copied()
            .unwrap_or(vk::ImageLayout::UNDEFINED)
    }

    pub fn set(
        &mut self,
        image: vk::Image,
        range: vk::ImageSubresourceRange,
        layout: vk::ImageLayout,
    ) {
        self.layouts.insert(ImageKey::new(image, range), layout);
    }

    pub fn len(&self) -> usize {
        self.layouts.len()
    }

    pub fn is_empty(&self) -> bool {
        self.layouts.is_empty()
    }
}

/// Build a sync2 image memory barrier from one layout to another.
#[allow(clippy::too_many_arguments)]
pub fn image_barrier2(
    image: vk::Image,
    range: vk::ImageSubresourceRange,
    old_layout: vk::ImageLayout,
    new_layout: vk::ImageLayout,
    src_stage: vk::PipelineStageFlags2,
    src_access: vk::AccessFlags2,
    dst_stage: vk::PipelineStageFlags2,
    dst_access: vk::AccessFlags2,
) -> vk::ImageMemoryBarrier2<'static> {
    vk::ImageMemoryBarrier2::default()
        .src_stage_mask(src_stage)
        .src_access_mask(src_access)
        .dst_stage_mask(dst_stage)
        .dst_access_mask(dst_access)
        .old_layout(old_layout)
        .new_layout(new_layout)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(image)
        .subresource_range(range)
}

/// Record a barrier and update the layout tracker.
#[allow(clippy::too_many_arguments)]
pub fn record_transition(
    device: &Device,
    command: vk::CommandBuffer,
    tracker: &mut LayoutTracker,
    image: vk::Image,
    range: vk::ImageSubresourceRange,
    new_layout: vk::ImageLayout,
    src_stage: vk::PipelineStageFlags2,
    src_access: vk::AccessFlags2,
    dst_stage: vk::PipelineStageFlags2,
    dst_access: vk::AccessFlags2,
) {
    let old_layout = tracker.get(image, range);
    let barrier = image_barrier2(
        image, range, old_layout, new_layout, src_stage, src_access, dst_stage, dst_access,
    );
    let dependency =
        vk::DependencyInfo::default().image_memory_barriers(std::slice::from_ref(&barrier));
    // SAFETY: command buffer is recording and barrier handles belong to its device.
    unsafe { device.device.cmd_pipeline_barrier2(command, &dependency) };
    tracker.set(image, range, new_layout);
}

/// Record a synchronization2 buffer memory barrier.
#[allow(clippy::too_many_arguments)]
pub fn record_buffer_transition(
    device: &Device,
    command: vk::CommandBuffer,
    buffer: vk::Buffer,
    offset: u64,
    size: u64,
    src_stage: vk::PipelineStageFlags2,
    src_access: vk::AccessFlags2,
    dst_stage: vk::PipelineStageFlags2,
    dst_access: vk::AccessFlags2,
) {
    let barrier = vk::BufferMemoryBarrier2::default()
        .src_stage_mask(src_stage)
        .src_access_mask(src_access)
        .dst_stage_mask(dst_stage)
        .dst_access_mask(dst_access)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .buffer(buffer)
        .offset(offset)
        .size(size);
    let dependency =
        vk::DependencyInfo::default().buffer_memory_barriers(std::slice::from_ref(&barrier));
    // SAFETY: command buffer is recording and buffer belongs to its device.
    unsafe {
        device.device.cmd_pipeline_barrier2(command, &dependency);
    }
}

/// D3D12-style state names mapped to Vulkan image layouts and sync2 stages/accesses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum D3d12State {
    Common,
    RenderTarget,
    DepthWrite,
    ShaderResource,
    UnorderedAccess,
    CopySource,
    CopyDest,
    Present,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImageState {
    pub layout: vk::ImageLayout,
    pub stage: vk::PipelineStageFlags2,
    pub access: vk::AccessFlags2,
}

pub fn map_image_state(state: D3d12State) -> ImageState {
    use vk::AccessFlags2 as A;
    use vk::ImageLayout as L;
    use vk::PipelineStageFlags2 as S;
    match state {
        D3d12State::Common => ImageState {
            layout: L::GENERAL,
            stage: S::ALL_COMMANDS,
            access: A::MEMORY_READ | A::MEMORY_WRITE,
        },
        D3d12State::RenderTarget => ImageState {
            layout: L::COLOR_ATTACHMENT_OPTIMAL,
            stage: S::COLOR_ATTACHMENT_OUTPUT,
            access: A::COLOR_ATTACHMENT_READ | A::COLOR_ATTACHMENT_WRITE,
        },
        D3d12State::DepthWrite => ImageState {
            layout: L::DEPTH_ATTACHMENT_OPTIMAL,
            stage: S::EARLY_FRAGMENT_TESTS | S::LATE_FRAGMENT_TESTS,
            access: A::DEPTH_STENCIL_ATTACHMENT_READ | A::DEPTH_STENCIL_ATTACHMENT_WRITE,
        },
        D3d12State::ShaderResource => ImageState {
            layout: L::SHADER_READ_ONLY_OPTIMAL,
            stage: S::ALL_GRAPHICS | S::COMPUTE_SHADER,
            access: A::SHADER_SAMPLED_READ | A::SHADER_READ,
        },
        D3d12State::UnorderedAccess => ImageState {
            layout: L::GENERAL,
            stage: S::COMPUTE_SHADER,
            access: A::SHADER_READ | A::SHADER_WRITE,
        },
        D3d12State::CopySource => ImageState {
            layout: L::TRANSFER_SRC_OPTIMAL,
            stage: S::TRANSFER,
            access: A::TRANSFER_READ,
        },
        D3d12State::CopyDest => ImageState {
            layout: L::TRANSFER_DST_OPTIMAL,
            stage: S::TRANSFER,
            access: A::TRANSFER_WRITE,
        },
        D3d12State::Present => ImageState {
            layout: L::PRESENT_SRC_KHR,
            stage: S::BOTTOM_OF_PIPE,
            access: A::empty(),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn state_map_covers_required_layouts() {
        assert_eq!(
            map_image_state(D3d12State::CopyDest).layout,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL
        );
        assert_eq!(
            map_image_state(D3d12State::CopySource).layout,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL
        );
        assert_eq!(
            map_image_state(D3d12State::ShaderResource).layout,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
        );
        assert_eq!(
            map_image_state(D3d12State::RenderTarget).layout,
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL
        );
        assert_eq!(
            map_image_state(D3d12State::Present).layout,
            vk::ImageLayout::PRESENT_SRC_KHR
        );
        assert!(
            map_image_state(D3d12State::DepthWrite)
                .access
                .contains(vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE)
        );
    }

    #[test]
    fn tracker_keeps_per_subresource_layouts() {
        let image = vk::Image::from_raw(0x1234);
        let range_a = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        };
        let range_b = vk::ImageSubresourceRange {
            base_mip_level: 1,
            ..range_a
        };
        let mut tracker = LayoutTracker::new();
        assert_eq!(tracker.get(image, range_a), vk::ImageLayout::UNDEFINED);
        tracker.set(image, range_a, vk::ImageLayout::TRANSFER_DST_OPTIMAL);
        tracker.set(image, range_b, vk::ImageLayout::TRANSFER_SRC_OPTIMAL);
        assert_eq!(
            tracker.get(image, range_a),
            vk::ImageLayout::TRANSFER_DST_OPTIMAL
        );
        assert_eq!(
            tracker.get(image, range_b),
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL
        );
    }
}
