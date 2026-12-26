//! Shader modules, pipeline layouts, push constants, and cached pipelines.

use crate::Device;
use crate::alloc_trace::{self, Site};
use crate::descriptors::{BINDLESS_ROOT_PARAMETERS_BYTES, BindlessHeap};
use anyhow::{Context, Result, anyhow};
use ash::vk;
use std::collections::HashMap;
use std::fs;
use std::io::Cursor;
use std::path::Path;

pub fn create_shader_module(device: &Device, spirv: &[u8]) -> Result<vk::ShaderModule> {
    let words = ash::util::read_spv(&mut Cursor::new(spirv))
        .with_context(|| format!("parse SPIR-V ({} bytes)", spirv.len()))?;
    let info = vk::ShaderModuleCreateInfo::default().code(&words);
    // SAFETY: `words` is a valid SPIR-V word slice for the duration of the call.
    let module = unsafe {
        device
            .device
            .create_shader_module(&info, None)
            .context("create shader module")?
    };
    alloc_trace::record_alloc(Site::ShaderModule, spirv.len() as u64);
    Ok(module)
}

/// Destroy a shader module previously created with [`create_shader_module`].
pub fn destroy_shader_module(device: &Device, module: vk::ShaderModule) {
    // SAFETY: module belongs to this device and is no longer used by pipelines.
    unsafe { device.device.destroy_shader_module(module, None) };
    alloc_trace::record_free(Site::ShaderModule, 0);
}

/// Owned `VkPipelineLayout` referencing descriptor-set layouts owned by the caller.
pub struct PipelineLayout {
    pub handle: vk::PipelineLayout,
    pub set_layouts: Vec<vk::DescriptorSetLayout>,
    pub push_constant_ranges: Vec<vk::PushConstantRange>,
}

impl PipelineLayout {
    pub fn new(
        device: &Device,
        set_layouts: &[vk::DescriptorSetLayout],
        push_constant_ranges: &[vk::PushConstantRange],
    ) -> Result<Self> {
        let info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(set_layouts)
            .push_constant_ranges(push_constant_ranges);
        // SAFETY: referenced layouts and ranges live through the call.
        let handle = unsafe {
            device
                .device
                .create_pipeline_layout(&info, None)
                .context("create pipeline layout")?
        };
        Ok(Self {
            handle,
            set_layouts: set_layouts.to_vec(),
            push_constant_ranges: push_constant_ranges.to_vec(),
        })
    }

    pub fn bindless(
        device: &Device,
        heap: &BindlessHeap,
        stages: vk::ShaderStageFlags,
    ) -> Result<Self> {
        let layouts = heap.layout_handles();
        let range = vk::PushConstantRange::default()
            .stage_flags(stages)
            .offset(0)
            .size(BINDLESS_ROOT_PARAMETERS_BYTES);
        Self::new(device, &layouts, &[range])
    }

    pub fn destroy(self, device: &Device) {
        // SAFETY: pipelines using this layout must already be destroyed.
        unsafe {
            device.device.destroy_pipeline_layout(self.handle, None);
        }
    }
}

/// Push bytes into a pipeline layout's root-constant range.
pub fn cmd_push_constants(
    device: &Device,
    command: vk::CommandBuffer,
    layout: vk::PipelineLayout,
    stages: vk::ShaderStageFlags,
    offset: u32,
    data: &[u8],
) {
    assert_eq!(
        data.len() % 4,
        0,
        "push-constant data must be 32-bit aligned"
    );
    // SAFETY: command buffer is recording and the layout belongs to the same device.
    unsafe {
        device
            .device
            .cmd_push_constants(command, layout, stages, offset, data);
    }
}

/// Stable hash for pipeline-cache keys built from SPIR-V and state bytes.
pub fn pipeline_key(parts: &[&[u8]]) -> String {
    let mut hasher = blake3::Hasher::new();
    for part in parts {
        hasher.update(&(part.len() as u64).to_le_bytes());
        hasher.update(part);
    }
    hasher.finalize().to_hex().to_string()
}

/// Owned `VkPipelineCache` plus in-memory compute/graphics pipeline maps.
pub struct PipelineCache {
    pub handle: vk::PipelineCache,
    compute: HashMap<String, vk::Pipeline>,
    graphics: HashMap<String, vk::Pipeline>,
}

impl PipelineCache {
    pub fn new(device: &Device) -> Result<Self> {
        Self::with_data(device, &[])
    }

    /// Create a pipeline cache seeded with a previously saved driver cache blob.
    pub fn with_data(device: &Device, data: &[u8]) -> Result<Self> {
        let info = if data.is_empty() {
            vk::PipelineCacheCreateInfo::default()
        } else {
            vk::PipelineCacheCreateInfo::default().initial_data(data)
        };
        // SAFETY: valid pipeline-cache create info; `data` lives through the call.
        let handle = unsafe {
            device
                .device
                .create_pipeline_cache(&info, None)
                .context("create pipeline cache")?
        };
        alloc_trace::record_alloc(Site::Pipeline, 0);
        Ok(Self {
            handle,
            compute: HashMap::new(),
            graphics: HashMap::new(),
        })
    }

    /// Export the driver-owned pipeline cache blob for warm startup reuse.
    pub fn data(&self, device: &Device) -> Result<Vec<u8>> {
        // SAFETY: `self.handle` belongs to this device and is not destroyed.
        unsafe {
            device
                .device
                .get_pipeline_cache_data(self.handle)
                .context("get pipeline cache data")
                .map(|slice| slice.to_vec())
        }
    }

    /// Load a cache blob from `path`, or start empty if the file does not exist.
    pub fn load_from_file(device: &Device, path: &Path) -> Result<Self> {
        let data = match fs::read(path) {
            Ok(data) => data,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Vec::new(),
            Err(error) => {
                return Err(error)
                    .with_context(|| format!("read pipeline cache {}", path.display()));
            }
        };
        Self::with_data(device, &data)
    }

    /// Persist the driver cache blob atomically for the next process start.
    pub fn save_to_file(&self, device: &Device, path: &Path) -> Result<()> {
        let data = self.data(device)?;
        if data.is_empty() {
            return Ok(());
        }
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(parent)
                .with_context(|| format!("create pipeline cache directory {}", parent.display()))?;
        }
        let tmp = path.with_extension(format!("tmp-{}", std::process::id()));
        fs::write(&tmp, &data)
            .with_context(|| format!("write pipeline cache {}", tmp.display()))?;
        fs::rename(&tmp, path)
            .with_context(|| format!("publish pipeline cache {}", path.display()))?;
        Ok(())
    }

    /// Returns `(pipeline, cache_hit)`.
    pub fn get_or_create_compute(
        &mut self,
        device: &Device,
        key: impl Into<String>,
        info: vk::ComputePipelineCreateInfo<'_>,
    ) -> Result<(vk::Pipeline, bool)> {
        let key = key.into();
        if let Some(&pipeline) = self.compute.get(&key) {
            return Ok((pipeline, true));
        }
        // SAFETY: create info and all referenced objects live through the call.
        let pipelines = unsafe {
            device
                .device
                .create_compute_pipelines(self.handle, &[info], None)
        }
        .map_err(|(_, err)| anyhow!("create compute pipeline: {err:?}"))?;
        let pipeline = pipelines[0];
        self.compute.insert(key, pipeline);
        alloc_trace::record_alloc(Site::Pipeline, 0);
        Ok((pipeline, false))
    }

    /// Returns `(pipeline, cache_hit)`.
    pub fn get_or_create_graphics(
        &mut self,
        device: &Device,
        key: impl Into<String>,
        info: vk::GraphicsPipelineCreateInfo<'_>,
    ) -> Result<(vk::Pipeline, bool)> {
        let key = key.into();
        if let Some(&pipeline) = self.graphics.get(&key) {
            return Ok((pipeline, true));
        }
        // SAFETY: create info and all referenced objects live through the call.
        let pipelines = unsafe {
            device
                .device
                .create_graphics_pipelines(self.handle, &[info], None)
        }
        .map_err(|(_, err)| anyhow!("create graphics pipeline: {err:?}"))?;
        let pipeline = pipelines[0];
        self.graphics.insert(key, pipeline);
        alloc_trace::record_alloc(Site::Pipeline, 0);
        Ok((pipeline, false))
    }

    pub fn compute_count(&self) -> usize {
        self.compute.len()
    }

    pub fn graphics_count(&self) -> usize {
        self.graphics.len()
    }

    pub fn has_compute(&self, key: &str) -> bool {
        self.compute.contains_key(key)
    }

    pub fn has_graphics(&self, key: &str) -> bool {
        self.graphics.contains_key(key)
    }

    pub fn destroy(self, device: &Device) {
        // SAFETY: device is idle and all pipelines belong to this cache/device.
        unsafe {
            for pipeline in self.compute.into_values() {
                device.device.destroy_pipeline(pipeline, None);
                alloc_trace::record_free(Site::Pipeline, 0);
            }
            for pipeline in self.graphics.into_values() {
                device.device.destroy_pipeline(pipeline, None);
                alloc_trace::record_free(Site::Pipeline, 0);
            }
            device.device.destroy_pipeline_cache(self.handle, None);
            alloc_trace::record_free(Site::Pipeline, 0);
        }
    }
}
