//! Simple frame/command trace format and offline Vulkan replay.

use crate::Device;
use crate::barrier::{LayoutTracker, record_transition};
use crate::descriptors::BindlessHeap;
use crate::format::{self, DxgiFormat};
use crate::pipeline::{
    PipelineCache, PipelineLayout, cmd_push_constants, create_shader_module, pipeline_key,
};
use crate::resources::{
    GpuAllocator, GpuBuffer, GpuImage, MemoryClass, copy_buffer_to_image, copy_image_to_buffer,
};
use anyhow::{Context, Result, bail};
use ash::vk;
use std::fs;
use std::path::Path;

pub const TRACE_MAGIC: &[u8; 4] = b"LVKT";
pub const TRACE_VERSION: u32 = 1;
pub const TRACE_VERSION_V2: u32 = 2;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TraceDraw {
    Direct {
        vertex_count: u32,
        instance_count: u32,
    },
    Indirect {
        vertex_count: u32,
        instance_count: u32,
        first_vertex: u32,
        first_instance: u32,
    },
    MeshTasks {
        group_count: [u32; 3],
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TracePipeline {
    Raster {
        vertex_spirv: Vec<u8>,
        fragment_spirv: Vec<u8>,
    },
    Mesh {
        task_spirv: Option<Vec<u8>>,
        mesh_spirv: Vec<u8>,
        fragment_spirv: Vec<u8>,
    },
}

impl TracePipeline {
    fn validate(&self) -> Result<()> {
        match self {
            Self::Raster {
                vertex_spirv,
                fragment_spirv,
            } => {
                if vertex_spirv.is_empty() || fragment_spirv.is_empty() {
                    bail!("raster trace must embed vertex and fragment SPIR-V");
                }
            }
            Self::Mesh {
                task_spirv,
                mesh_spirv,
                fragment_spirv,
            } => {
                if task_spirv.as_ref().is_some_and(|s| s.is_empty()) {
                    bail!("mesh trace has an empty task shader");
                }
                if mesh_spirv.is_empty() || fragment_spirv.is_empty() {
                    bail!("mesh trace must embed mesh and fragment SPIR-V");
                }
            }
        }
        Ok(())
    }

    fn is_mesh(&self) -> bool {
        matches!(self, Self::Mesh { .. })
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TraceTexture {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

/// Minimal captured frame: fullscreen graphics pass with embedded SPIR-V, push constants,
/// optional bindless texture, and a direct or indirect draw. The format is versioned so later
/// Proton captures can add sections without breaking old fixtures.
#[derive(Debug, Clone, PartialEq)]
pub struct FrameTrace {
    pub width: u32,
    pub height: u32,
    pub clear_color: [f32; 4],
    pub pipeline: TracePipeline,
    pub push_constants: Vec<u8>,
    pub draw: TraceDraw,
    pub texture: Option<TraceTexture>,
}

#[derive(Debug, Clone)]
pub struct ReplayOutput {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
    pub pipeline_key: String,
}

fn push_u32(out: &mut Vec<u8>, value: u32) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn push_bytes(out: &mut Vec<u8>, bytes: &[u8]) {
    push_u32(out, bytes.len() as u32);
    out.extend_from_slice(bytes);
}

impl FrameTrace {
    /// Build a presentation-blit trace from a captured RGBA8 frame: a fullscreen bindless textured
    /// triangle reuses the frame's own pixels as the sampled image. The capture data stays outside
    /// source control; only metadata/hashes belong in the repository.
    pub fn from_captured_rgba(width: u32, height: u32, rgba: Vec<u8>) -> Result<Self> {
        if width == 0 || height == 0 {
            bail!("captured frame dimensions must be nonzero");
        }
        let expected = (width as usize)
            .checked_mul(height as usize)
            .and_then(|n| n.checked_mul(4))
            .context("captured frame size overflow")?;
        if rgba.len() != expected {
            bail!(
                "captured frame has {} RGBA bytes, expected {expected} for {width}x{height}",
                rgba.len()
            );
        }
        Ok(Self {
            width,
            height,
            clear_color: [0.0, 0.0, 0.0, 1.0],
            pipeline: TracePipeline::Raster {
                vertex_spirv: crate::REPLAY_VERT_SPV.to_vec(),
                fragment_spirv: crate::REPLAY_FRAG_SPV.to_vec(),
            },
            push_constants: replay_root_constants(),
            draw: TraceDraw::Indirect {
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            texture: Some(TraceTexture {
                width,
                height,
                rgba,
            }),
        })
    }

    pub fn encode(&self) -> Result<Vec<u8>> {
        if self.width == 0 || self.height == 0 {
            bail!("trace dimensions must be nonzero");
        }
        self.pipeline.validate()?;
        if self.pipeline.is_mesh() != matches!(self.draw, TraceDraw::MeshTasks { .. }) {
            bail!("mesh pipeline requires MeshTasks draw and vice versa");
        }
        if self.push_constants.len() % 4 != 0 {
            bail!("push constants must be 32-bit aligned");
        }
        if let Some(tex) = &self.texture {
            if tex.width == 0 || tex.height == 0 {
                bail!("texture dimensions must be nonzero");
            }
            let expected = tex.width as usize * tex.height as usize * 4;
            if tex.rgba.len() != expected {
                bail!(
                    "texture has {} bytes, expected {expected} for {}x{} RGBA8",
                    tex.rgba.len(),
                    tex.width,
                    tex.height
                );
            }
        }
        let mut out = Vec::new();
        out.extend_from_slice(TRACE_MAGIC);
        push_u32(&mut out, TRACE_VERSION_V2);
        push_u32(&mut out, self.width);
        push_u32(&mut out, self.height);
        for c in self.clear_color {
            out.extend_from_slice(&c.to_le_bytes());
        }
        match self.draw {
            TraceDraw::Direct {
                vertex_count,
                instance_count,
            } => {
                push_u32(&mut out, 0);
                push_u32(&mut out, vertex_count);
                push_u32(&mut out, instance_count);
            }
            TraceDraw::Indirect {
                vertex_count,
                instance_count,
                first_vertex,
                first_instance,
            } => {
                push_u32(&mut out, 1);
                push_u32(&mut out, vertex_count);
                push_u32(&mut out, instance_count);
                push_u32(&mut out, first_vertex);
                push_u32(&mut out, first_instance);
            }
            TraceDraw::MeshTasks { group_count } => {
                push_u32(&mut out, 2);
                push_u32(&mut out, group_count[0]);
                push_u32(&mut out, group_count[1]);
                push_u32(&mut out, group_count[2]);
            }
        }
        push_bytes(&mut out, &self.push_constants);
        match &self.pipeline {
            TracePipeline::Raster {
                vertex_spirv,
                fragment_spirv,
            } => {
                push_u32(&mut out, 0);
                push_bytes(&mut out, vertex_spirv);
                push_bytes(&mut out, fragment_spirv);
            }
            TracePipeline::Mesh {
                task_spirv,
                mesh_spirv,
                fragment_spirv,
            } => {
                push_u32(&mut out, 1);
                push_bytes(&mut out, task_spirv.as_deref().unwrap_or(&[]));
                push_bytes(&mut out, mesh_spirv);
                push_bytes(&mut out, fragment_spirv);
            }
        }
        match &self.texture {
            None => push_u32(&mut out, 0),
            Some(tex) => {
                push_u32(&mut out, 1);
                push_u32(&mut out, tex.width);
                push_u32(&mut out, tex.height);
                push_bytes(&mut out, &tex.rgba);
            }
        }
        Ok(out)
    }

    pub fn decode(bytes: &[u8]) -> Result<Self> {
        let mut r = Reader::new(bytes);
        if r.take(4)? != TRACE_MAGIC {
            bail!("not an LVKT frame trace");
        }
        let version = r.u32()?;
        if version != TRACE_VERSION && version != TRACE_VERSION_V2 {
            bail!("unsupported LVKT trace version {version}");
        }
        let width = r.u32()?;
        let height = r.u32()?;
        if width == 0 || height == 0 || width > 16384 || height > 16384 {
            bail!("invalid trace dimensions {width}x{height}");
        }
        let clear_color = [r.f32()?, r.f32()?, r.f32()?, r.f32()?];
        let draw = match r.u32()? {
            0 if version == TRACE_VERSION || version == TRACE_VERSION_V2 => TraceDraw::Direct {
                vertex_count: r.u32()?,
                instance_count: r.u32()?,
            },
            1 if version == TRACE_VERSION || version == TRACE_VERSION_V2 => TraceDraw::Indirect {
                vertex_count: r.u32()?,
                instance_count: r.u32()?,
                first_vertex: r.u32()?,
                first_instance: r.u32()?,
            },
            2 if version == TRACE_VERSION_V2 => TraceDraw::MeshTasks {
                group_count: [r.u32()?, r.u32()?, r.u32()?],
            },
            other => bail!("unknown trace draw mode {other} for version {version}"),
        };
        let push_constants = r.bytes()?.to_vec();
        if push_constants.len() % 4 != 0 || push_constants.len() > 4096 {
            bail!("invalid push-constant byte length {}", push_constants.len());
        }
        let pipeline = if version == TRACE_VERSION {
            let vertex_spirv = r.bytes()?.to_vec();
            let fragment_spirv = r.bytes()?.to_vec();
            TracePipeline::Raster {
                vertex_spirv,
                fragment_spirv,
            }
        } else {
            match r.u32()? {
                0 => TracePipeline::Raster {
                    vertex_spirv: r.bytes()?.to_vec(),
                    fragment_spirv: r.bytes()?.to_vec(),
                },
                1 => {
                    let task = r.bytes()?.to_vec();
                    TracePipeline::Mesh {
                        task_spirv: (!task.is_empty()).then_some(task),
                        mesh_spirv: r.bytes()?.to_vec(),
                        fragment_spirv: r.bytes()?.to_vec(),
                    }
                }
                other => bail!("unknown trace pipeline kind {other}"),
            }
        };
        pipeline.validate()?;
        if pipeline.is_mesh() != matches!(draw, TraceDraw::MeshTasks { .. }) {
            bail!("trace pipeline and draw mode disagree");
        }
        let texture = match r.u32()? {
            0 => None,
            1 => {
                let tw = r.u32()?;
                let th = r.u32()?;
                if tw == 0 || th == 0 || tw > 16384 || th > 16384 {
                    bail!("invalid texture dimensions {tw}x{th}");
                }
                let pixels = r.bytes()?;
                let expected = (tw as usize)
                    .checked_mul(th as usize)
                    .and_then(|n| n.checked_mul(4))
                    .context("texture size overflow")?;
                if pixels.len() != expected {
                    bail!("texture byte length {} != {expected}", pixels.len());
                }
                Some(TraceTexture {
                    width: tw,
                    height: th,
                    rgba: pixels.to_vec(),
                })
            }
            other => bail!("unknown texture presence flag {other}"),
        };
        if !r.is_empty() {
            bail!("trailing bytes in LVKT trace");
        }
        Ok(Self {
            width,
            height,
            clear_color,
            pipeline,
            push_constants,
            draw,
            texture,
        })
    }

    pub fn write_to_file(&self, path: &Path) -> Result<()> {
        fs::write(path, self.encode()?).with_context(|| format!("write {}", path.display()))
    }

    pub fn read_from_file(path: &Path) -> Result<Self> {
        let bytes = fs::read(path).with_context(|| format!("read {}", path.display()))?;
        Self::decode(&bytes)
    }
}

struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn take(&mut self, len: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(len)
            .filter(|&end| end <= self.data.len())
            .context("truncated LVKT trace")?;
        let slice = &self.data[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn u32(&mut self) -> Result<u32> {
        let bytes: [u8; 4] = self.take(4)?.try_into().unwrap();
        Ok(u32::from_le_bytes(bytes))
    }

    fn f32(&mut self) -> Result<f32> {
        let bytes: [u8; 4] = self.take(4)?.try_into().unwrap();
        Ok(f32::from_le_bytes(bytes))
    }

    fn bytes(&mut self) -> Result<&'a [u8]> {
        let len = self.u32()? as usize;
        self.take(len)
    }

    fn is_empty(&self) -> bool {
        self.pos == self.data.len()
    }
}

/// Replay a frame trace offscreen using dynamic rendering, bindless heaps, push constants and
/// direct or indirect draw.
pub fn replay_frame(device: &Device, trace: &FrameTrace) -> Result<ReplayOutput> {
    let props = unsafe {
        device
            .instance
            .get_physical_device_properties(device.physical)
    };
    if trace.push_constants.len() as u32 > props.limits.max_push_constants_size {
        bail!(
            "trace push constants ({} bytes) exceed device limit {}",
            trace.push_constants.len(),
            props.limits.max_push_constants_size
        );
    }
    let info = *format::info(DxgiFormat::R8G8B8A8Unorm).unwrap();
    let need_color =
        vk::FormatFeatureFlags::COLOR_ATTACHMENT | vk::FormatFeatureFlags::TRANSFER_SRC;
    let need_tex = vk::FormatFeatureFlags::SAMPLED_IMAGE | vk::FormatFeatureFlags::TRANSFER_DST;
    assert!(
        device
            .format_properties(info.vk)
            .optimal_tiling_features
            .contains(need_color),
        "{} lacks {need_color:?} for {:?}",
        device.info.name,
        info.vk
    );
    if trace.texture.is_some() {
        assert!(
            device
                .format_properties(info.vk)
                .optimal_tiling_features
                .contains(need_tex),
            "{} lacks {need_tex:?} for {:?}",
            device.info.name,
            info.vk
        );
    }

    let mut alloc = GpuAllocator::new(device);
    let extent = vk::Extent3D {
        width: trace.width,
        height: trace.height,
        depth: 1,
    };
    let output_image = GpuImage::new(
        device,
        &mut alloc,
        info,
        extent,
        vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
        1,
        1,
    )?;
    let output_view = output_image.create_view(vk::ImageViewType::TYPE_2D, 0, 1, 0, 1)?;
    let readback = GpuBuffer::new(
        device,
        &mut alloc,
        trace.width as u64 * trace.height as u64 * 4,
        vk::BufferUsageFlags::TRANSFER_DST,
        MemoryClass::Readback,
    )?;

    let heap = BindlessHeap::new(device, 16)?;

    let (texture_stage, texture_image, texture_view, sampler) = if let Some(tex) = &trace.texture {
        let stage = GpuBuffer::new(
            device,
            &mut alloc,
            tex.rgba.len() as u64,
            vk::BufferUsageFlags::TRANSFER_SRC,
            MemoryClass::Staging,
        )?;
        stage.map_write::<u8>()?.copy_from_slice(&tex.rgba);
        stage.unmap();
        let texture_extent = vk::Extent3D {
            width: tex.width,
            height: tex.height,
            depth: 1,
        };
        let image = GpuImage::new(
            device,
            &mut alloc,
            info,
            texture_extent,
            vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
            1,
            1,
        )?;
        let view = image.create_view(vk::ImageViewType::TYPE_2D, 0, 1, 0, 1)?;
        let sampler_info = vk::SamplerCreateInfo::default()
            .mag_filter(vk::Filter::NEAREST)
            .min_filter(vk::Filter::NEAREST)
            .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
            .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE);
        // SAFETY: valid sampler create info.
        let sampler = unsafe {
            device
                .device
                .create_sampler(&sampler_info, None)
                .context("create replay sampler")?
        };
        heap.sampled_image(device, 0, view)?;
        heap.sampler(device, 0, sampler)?;
        (Some(stage), Some(image), Some(view), Some(sampler))
    } else {
        (None, None, None, None)
    };

    let indirect_buffer = if matches!(trace.draw, TraceDraw::Indirect { .. }) {
        let buffer = GpuBuffer::new(
            device,
            &mut alloc,
            std::mem::size_of::<vk::DrawIndirectCommand>() as u64,
            vk::BufferUsageFlags::INDIRECT_BUFFER,
            MemoryClass::Staging,
        )?;
        if let TraceDraw::Indirect {
            vertex_count,
            instance_count,
            first_vertex,
            first_instance,
        } = trace.draw
        {
            buffer.map_write::<vk::DrawIndirectCommand>()?[0] = vk::DrawIndirectCommand {
                vertex_count,
                instance_count,
                first_vertex,
                first_instance,
            };
            buffer.unmap();
        }
        Some(buffer)
    } else {
        None
    };

    let mut ranges = Vec::new();
    if !trace.push_constants.is_empty() {
        ranges.push(
            vk::PushConstantRange::default()
                .stage_flags(vk::ShaderStageFlags::ALL_GRAPHICS)
                .offset(0)
                .size(trace.push_constants.len() as u32),
        );
    }
    let set_layouts = heap.layout_handles();
    let pipeline_layout = PipelineLayout::new(device, &set_layouts, &ranges)?;

    let entry = c"main";
    let mut modules = Vec::new();
    let mut stages = Vec::new();
    match &trace.pipeline {
        TracePipeline::Raster {
            vertex_spirv,
            fragment_spirv,
        } => {
            let vert = create_shader_module(device, vertex_spirv)?;
            modules.push(vert);
            let frag = create_shader_module(device, fragment_spirv)?;
            modules.push(frag);
            stages.push(
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::VERTEX)
                    .module(vert)
                    .name(entry),
            );
            stages.push(
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::FRAGMENT)
                    .module(frag)
                    .name(entry),
            );
        }
        TracePipeline::Mesh {
            task_spirv,
            mesh_spirv,
            fragment_spirv,
        } => {
            if let Some(task_spirv) = task_spirv {
                let task = create_shader_module(device, task_spirv)?;
                modules.push(task);
                stages.push(
                    vk::PipelineShaderStageCreateInfo::default()
                        .stage(vk::ShaderStageFlags::TASK_EXT)
                        .module(task)
                        .name(entry),
                );
            }
            let mesh = create_shader_module(device, mesh_spirv)?;
            modules.push(mesh);
            stages.push(
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::MESH_EXT)
                    .module(mesh)
                    .name(entry),
            );
            let frag = create_shader_module(device, fragment_spirv)?;
            modules.push(frag);
            stages.push(
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::FRAGMENT)
                    .module(frag)
                    .name(entry),
            );
        }
    }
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
    let push_constant_size = (trace.push_constants.len() as u32).to_le_bytes();
    let key = match &trace.pipeline {
        TracePipeline::Raster {
            vertex_spirv,
            fragment_spirv,
        } => pipeline_key(&[
            b"larp-vk-replay-graphics-v2",
            vertex_spirv,
            fragment_spirv,
            &push_constant_size,
        ]),
        TracePipeline::Mesh {
            task_spirv,
            mesh_spirv,
            fragment_spirv,
        } => pipeline_key(&[
            b"larp-vk-replay-mesh-v2",
            task_spirv.as_deref().unwrap_or(&[]),
            mesh_spirv,
            fragment_spirv,
            &push_constant_size,
        ]),
    };
    let mut pipeline_cache = PipelineCache::new(device)?;
    let (pipeline, _) =
        pipeline_cache.get_or_create_graphics(device, key.clone(), pipeline_info)?;
    // SAFETY: pipeline owns the compiled modules now; modules are no longer used.
    unsafe {
        for module in modules {
            device.device.destroy_shader_module(module, None);
        }
    }

    let pool = device.create_command_pool()?;
    let command = device.allocate_one(pool)?;
    let mut tracker = LayoutTracker::new();
    let out_range = output_image.subresource_range(0, 1, 0, 1, info.aspect);
    // SAFETY: command buffer is freshly allocated and all handles belong to the device.
    unsafe {
        device.device.begin_command_buffer(
            command,
            &vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
        )?;

        if let (Some(stage), Some(image), Some(view)) =
            (&texture_stage, &texture_image, texture_view)
        {
            let _ = view;
            let tex_range = image.subresource_range(0, 1, 0, 1, info.aspect);
            record_transition(
                device,
                command,
                &mut tracker,
                image.image,
                tex_range,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::PipelineStageFlags2::TOP_OF_PIPE,
                vk::AccessFlags2::NONE,
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_WRITE,
            );
            copy_buffer_to_image(device, command, stage.buffer, image, 0, 1, 0);
            record_transition(
                device,
                command,
                &mut tracker,
                image.image,
                tex_range,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_WRITE,
                vk::PipelineStageFlags2::FRAGMENT_SHADER,
                vk::AccessFlags2::SHADER_READ,
            );
        }

        record_transition(
            device,
            command,
            &mut tracker,
            output_image.image,
            out_range,
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            vk::PipelineStageFlags2::TOP_OF_PIPE,
            vk::AccessFlags2::NONE,
            vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
            vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
        );
        let clear = vk::ClearValue {
            color: vk::ClearColorValue {
                float32: trace.clear_color,
            },
        };
        let color_attachment = vk::RenderingAttachmentInfo::default()
            .image_view(output_view)
            .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .clear_value(clear);
        let area = vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: vk::Extent2D {
                width: trace.width,
                height: trace.height,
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
            width: trace.width as f32,
            height: trace.height as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        };
        device.device.cmd_set_viewport(command, 0, &[viewport]);
        device.device.cmd_set_scissor(command, 0, &[area]);
        device
            .device
            .cmd_bind_pipeline(command, vk::PipelineBindPoint::GRAPHICS, pipeline);
        device.device.cmd_bind_descriptor_sets(
            command,
            vk::PipelineBindPoint::GRAPHICS,
            pipeline_layout.handle,
            0,
            &heap.sets,
            &[],
        );
        if !trace.push_constants.is_empty() {
            cmd_push_constants(
                device,
                command,
                pipeline_layout.handle,
                vk::ShaderStageFlags::ALL_GRAPHICS,
                0,
                &trace.push_constants,
            );
        }
        match trace.draw {
            TraceDraw::Direct {
                vertex_count,
                instance_count,
            } => {
                if trace.pipeline.is_mesh() {
                    bail!("mesh pipeline cannot use a Direct draw");
                }
                device
                    .device
                    .cmd_draw(command, vertex_count, instance_count, 0, 0);
            }
            TraceDraw::Indirect { .. } => {
                if trace.pipeline.is_mesh() {
                    bail!("mesh pipeline cannot use an Indirect draw");
                }
                let buffer = indirect_buffer
                    .as_ref()
                    .context("indirect buffer missing")?;
                device.device.cmd_draw_indirect(
                    command,
                    buffer.buffer,
                    0,
                    1,
                    std::mem::size_of::<vk::DrawIndirectCommand>() as u32,
                );
            }
            TraceDraw::MeshTasks { group_count } => {
                if !trace.pipeline.is_mesh() {
                    bail!("raster pipeline cannot use a MeshTasks draw");
                }
                let mesh_fn = ash::ext::mesh_shader::Device::new(&device.instance, &device.device);
                mesh_fn.cmd_draw_mesh_tasks(
                    command,
                    group_count[0],
                    group_count[1],
                    group_count[2],
                );
            }
        }
        device.device.cmd_end_rendering(command);
        record_transition(
            device,
            command,
            &mut tracker,
            output_image.image,
            out_range,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
            vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
            vk::PipelineStageFlags2::TRANSFER,
            vk::AccessFlags2::TRANSFER_READ,
        );
        copy_image_to_buffer(device, command, &output_image, readback.buffer, 0, 1, 0);
        device.device.end_command_buffer(command)?;
    }
    device.submit_single(command)?;
    let rgba = readback.map_read::<u8>()?.to_vec();
    readback.unmap();
    // SAFETY: queue is idle after submit_single and these handles are no longer in use.
    unsafe {
        device.device.destroy_command_pool(pool, None);
        device.device.destroy_image_view(output_view, None);
    }
    readback.destroy();
    output_image.destroy();
    if let Some(stage) = texture_stage {
        stage.destroy();
    }
    if let Some(image) = texture_image {
        image.destroy();
    }
    if let Some(view) = texture_view {
        // SAFETY: view is no longer used by any command buffer.
        unsafe { device.device.destroy_image_view(view, None) };
    }
    if let Some(sampler) = sampler {
        // SAFETY: sampler is no longer used by any command buffer.
        unsafe { device.device.destroy_sampler(sampler, None) };
    }
    if let Some(buffer) = indirect_buffer {
        buffer.destroy();
    }
    heap.destroy(device);
    pipeline_cache.destroy(device);
    pipeline_layout.destroy(device);
    Ok(ReplayOutput {
        width: trace.width,
        height: trace.height,
        rgba,
        pipeline_key: key,
    })
}

fn replay_root_constants() -> Vec<u8> {
    let mut push_constants = Vec::with_capacity(32);
    push_constants.extend_from_slice(&0u32.to_le_bytes()); // texture index
    push_constants.extend_from_slice(&0u32.to_le_bytes()); // sampler index
    push_constants.extend_from_slice(&[0u8; 8]); // pad to vec4 alignment
    for value in [1.0f32, 1.0, 1.0, 1.0] {
        push_constants.extend_from_slice(&value.to_le_bytes());
    }
    push_constants
}

/// Synthetic fixture trace used to exercise the offline replay path without external assets.
pub fn demo_trace() -> FrameTrace {
    let push_constants = replay_root_constants();
    let width = 64u32;
    let height = 64u32;
    let mut rgba = Vec::with_capacity((width * height * 4) as usize);
    for y in 0..height {
        for x in 0..width {
            let h = (x * 73 + y * 151 + ((x * y) >> 3)) & 7;
            rgba.push(if h & 1 != 0 { 255 } else { 0 });
            rgba.push(if h & 2 != 0 { 255 } else { 0 });
            rgba.push(if h & 4 != 0 { 255 } else { 0 });
            rgba.push(255);
        }
    }
    FrameTrace {
        width,
        height,
        clear_color: [0.25, 0.5, 0.75, 1.0],
        pipeline: TracePipeline::Raster {
            vertex_spirv: crate::REPLAY_VERT_SPV.to_vec(),
            fragment_spirv: crate::REPLAY_FRAG_SPV.to_vec(),
        },
        push_constants,
        draw: TraceDraw::Indirect {
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        texture: Some(TraceTexture {
            width,
            height,
            rgba,
        }),
    }
}

/// Write RGBA8 pixels as a binary PPM (P6) for artifacts/inspection.
pub fn write_ppm(path: &Path, width: u32, height: u32, rgba: &[u8]) -> Result<()> {
    let expected = width as usize * height as usize * 4;
    if rgba.len() != expected {
        bail!("RGBA byte length {} != {expected}", rgba.len());
    }
    let mut out = Vec::with_capacity(32 + width as usize * height as usize * 3);
    out.extend_from_slice(format!("P6\n{width} {height}\n255\n").as_bytes());
    for pixel in rgba.chunks_exact(4) {
        out.extend_from_slice(&pixel[..3]);
    }
    fs::write(path, out).with_context(|| format!("write {}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_trace() -> FrameTrace {
        FrameTrace {
            width: 2,
            height: 2,
            clear_color: [0.1, 0.2, 0.3, 1.0],
            pipeline: TracePipeline::Raster {
                vertex_spirv: crate::REPLAY_VERT_SPV.to_vec(),
                fragment_spirv: crate::REPLAY_FRAG_SPV.to_vec(),
            },
            push_constants: vec![0u8; 32],
            draw: TraceDraw::Indirect {
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            texture: Some(TraceTexture {
                width: 1,
                height: 1,
                rgba: vec![10, 20, 30, 255],
            }),
        }
    }

    #[test]
    fn trace_roundtrips_and_rejects_corruption() {
        let trace = sample_trace();
        let bytes = trace.encode().unwrap();
        assert_eq!(FrameTrace::decode(&bytes).unwrap(), trace);
        assert!(FrameTrace::decode(&bytes[..bytes.len() - 1]).is_err());
        assert!(FrameTrace::decode(b"not a trace").is_err());
    }

    #[test]
    fn captured_rgba_trace_validates_dimensions() {
        let trace = FrameTrace::from_captured_rgba(
            2,
            2,
            vec![1, 2, 3, 255, 4, 5, 6, 255, 7, 8, 9, 255, 10, 11, 12, 255],
        )
        .unwrap();
        let bytes = trace.encode().unwrap();
        assert_eq!(FrameTrace::decode(&bytes).unwrap(), trace);
        assert!(FrameTrace::from_captured_rgba(2, 2, vec![0; 15]).is_err());
        assert!(FrameTrace::from_captured_rgba(0, 2, vec![]).is_err());
    }
}
