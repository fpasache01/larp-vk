//! Minimal SPIR-V reflection: entry points, capabilities, descriptor bindings and push constants.
//!
//! The reflection is deliberately independent of `dxil-spirv` and `spirv-cross` so the Vulkan
//! backend can build pipeline layouts and bindless descriptor tables directly from the SPIR-V it
//! cached.

use anyhow::{Result, bail};
use std::collections::HashMap;

const HEADER_WORDS: usize = 5;
const SPIRV_MAGIC: u32 = 0x0723_0203;

const OP_NAME: u16 = 5;
const OP_EXTENSION: u16 = 10;
const OP_ENTRY_POINT: u16 = 15;
const OP_CAPABILITY: u16 = 17;
const OP_TYPE_BOOL: u16 = 20;
const OP_TYPE_INT: u16 = 21;
const OP_TYPE_FLOAT: u16 = 22;
const OP_TYPE_VECTOR: u16 = 23;
const OP_TYPE_MATRIX: u16 = 24;
const OP_TYPE_IMAGE: u16 = 25;
const OP_TYPE_SAMPLER: u16 = 26;
const OP_TYPE_SAMPLED_IMAGE: u16 = 27;
const OP_TYPE_ARRAY: u16 = 28;
const OP_TYPE_RUNTIME_ARRAY: u16 = 29;
const OP_TYPE_STRUCT: u16 = 30;
const OP_TYPE_POINTER: u16 = 32;
const OP_CONSTANT: u16 = 43;
const OP_VARIABLE: u16 = 59;
const OP_DECORATE: u16 = 71;
const OP_MEMBER_DECORATE: u16 = 72;
const OP_TYPE_RAY_QUERY_KHR: u16 = 4472;
const OP_TYPE_ACCELERATION_STRUCTURE_KHR: u16 = 5341;

const DECORATION_BLOCK: u32 = 2;
const DECORATION_BUFFER_BLOCK: u32 = 3;
const DECORATION_BINDING: u32 = 33;
const DECORATION_DESCRIPTOR_SET: u32 = 34;
const DECORATION_OFFSET: u32 = 35;

const STORAGE_UNIFORM_CONSTANT: u32 = 0;
const STORAGE_UNIFORM: u32 = 2;
const STORAGE_PUSH_CONSTANT: u32 = 9;
const STORAGE_STORAGE_BUFFER: u32 = 12;

const DIM_BUFFER: u32 = 5;
const DIM_SUBPASS_DATA: u32 = 6;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EntryPoint {
    pub execution_model: u32,
    pub name: String,
    pub interface: Vec<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ArraySize {
    Scalar,
    Fixed(u32),
    Runtime,
}

impl ArraySize {
    pub fn count(&self) -> Option<u32> {
        match self {
            Self::Fixed(n) => Some(*n),
            Self::Scalar => Some(1),
            Self::Runtime => None,
        }
    }

    pub fn is_array(&self) -> bool {
        !matches!(self, Self::Scalar)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImageType {
    pub sampled_type: u32,
    pub dim: u32,
    pub depth: u32,
    pub arrayed: bool,
    pub multisampled: bool,
    pub sampled: u32,
    pub format: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DescriptorKind {
    Sampler,
    SampledImage,
    StorageImage,
    UniformBuffer,
    StorageBuffer,
    UniformTexelBuffer,
    StorageTexelBuffer,
    InputAttachment,
    AccelerationStructure,
    Other,
}

impl DescriptorKind {
    pub fn name(self) -> &'static str {
        match self {
            Self::Sampler => "sampler",
            Self::SampledImage => "sampled-image",
            Self::StorageImage => "storage-image",
            Self::UniformBuffer => "uniform-buffer",
            Self::StorageBuffer => "storage-buffer",
            Self::UniformTexelBuffer => "uniform-texel-buffer",
            Self::StorageTexelBuffer => "storage-texel-buffer",
            Self::InputAttachment => "input-attachment",
            Self::AccelerationStructure => "acceleration-structure",
            Self::Other => "other",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DescriptorBinding {
    pub variable_id: u32,
    pub name: String,
    pub set: u32,
    pub binding: u32,
    pub storage_class: u32,
    pub kind: DescriptorKind,
    pub array: ArraySize,
    pub image: Option<ImageType>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PushConstantMember {
    pub offset: u32,
    pub size: Option<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PushConstantBlock {
    pub variable_id: u32,
    pub name: String,
    pub size: Option<u32>,
    pub members: Vec<PushConstantMember>,
}

#[derive(Debug, Clone, Default)]
pub struct SpirvReflection {
    pub version_major: u8,
    pub version_minor: u8,
    pub capabilities: Vec<u32>,
    pub extensions: Vec<String>,
    pub entry_points: Vec<EntryPoint>,
    pub bindings: Vec<DescriptorBinding>,
    pub push_constants: Vec<PushConstantBlock>,
}

impl SpirvReflection {
    pub fn bindings_for(&self, set: u32, binding: u32) -> Vec<&DescriptorBinding> {
        self.bindings
            .iter()
            .filter(|b| b.set == set && b.binding == binding)
            .collect()
    }

    pub fn max_binding_by_set(&self) -> Vec<(u32, u32)> {
        let mut max: HashMap<u32, u32> = HashMap::new();
        for b in &self.bindings {
            let slot = match b.array {
                ArraySize::Fixed(n) => b.binding.saturating_add(n.max(1) - 1),
                _ => b.binding,
            };
            let entry = max.entry(b.set).or_insert(0);
            *entry = (*entry).max(slot);
        }
        let mut out: Vec<(u32, u32)> = max.into_iter().collect();
        out.sort_unstable();
        out
    }
}

#[derive(Debug, Clone)]
enum TypeNode {
    Scalar { bytes: u32 },
    Vector { component: u32, count: u32 },
    Matrix { column: u32, count: u32 },
    Image(ImageType),
    Sampler,
    SampledImage { image: u32 },
    Array { element: u32, length: u32 },
    RuntimeArray { element: u32 },
    Struct { members: Vec<u32> },
    Pointer { storage_class: u32, pointee: u32 },
    AccelerationStructure,
    RayQuery,
}

#[derive(Debug, Clone, Default)]
struct Decoration {
    descriptor_set: Option<u32>,
    binding: Option<u32>,
    block: bool,
    buffer_block: bool,
}

fn string_words(words: &[u32]) -> String {
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for word in words {
        bytes.extend_from_slice(&word.to_le_bytes());
    }
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..end]).into_owned()
}

fn word(inst: &[u32], index: usize) -> Result<u32> {
    inst.get(index)
        .copied()
        .ok_or_else(|| anyhow::anyhow!("truncated SPIR-V instruction"))
}

fn parse_spirv(spirv: &[u8]) -> Result<Vec<Vec<u32>>> {
    if spirv.len() < HEADER_WORDS * 4 || spirv.len() % 4 != 0 {
        bail!("SPIR-V binary has invalid size {}", spirv.len());
    }
    let words: Vec<u32> = spirv
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    if words[0] != SPIRV_MAGIC {
        bail!("bad SPIR-V magic {:#x}", words[0]);
    }
    let mut instructions = Vec::new();
    let mut i = HEADER_WORDS;
    while i < words.len() {
        let head = words[i];
        let count = (head >> 16) as usize;
        if count == 0 || i + count > words.len() {
            bail!("malformed SPIR-V instruction at word {i}");
        }
        instructions.push(words[i..i + count].to_vec());
        i += count;
    }
    Ok(instructions)
}

fn decode_image(inst: &[u32]) -> Result<ImageType> {
    // OpTypeImage result-id sampled-type dim depth arrayed ms sampled format
    Ok(ImageType {
        sampled_type: word(inst, 2)?,
        dim: word(inst, 3)?,
        depth: word(inst, 4)?,
        arrayed: word(inst, 5)? != 0,
        multisampled: word(inst, 6)? != 0,
        sampled: word(inst, 7)?,
        format: word(inst, 8)?,
    })
}

fn type_size(
    ty: u32,
    types: &HashMap<u32, TypeNode>,
    constants: &HashMap<u32, u32>,
    member_offsets: &HashMap<u32, HashMap<u32, u32>>,
    depth: u32,
) -> Option<u32> {
    if depth > 32 {
        return None;
    }
    match types.get(&ty)? {
        TypeNode::Scalar { bytes } => Some(*bytes),
        TypeNode::Vector { component, count } => {
            Some(type_size(*component, types, constants, member_offsets, depth + 1)? * count)
        }
        TypeNode::Matrix { column, count } => {
            Some(type_size(*column, types, constants, member_offsets, depth + 1)? * count)
        }
        TypeNode::Array { element, length } => {
            let len = *constants.get(length)?;
            Some(type_size(*element, types, constants, member_offsets, depth + 1)? * len)
        }
        TypeNode::Struct { members } => {
            let offsets = member_offsets.get(&ty);
            let mut end = 0u32;
            for (index, member) in members.iter().enumerate() {
                let size = type_size(*member, types, constants, member_offsets, depth + 1)?;
                let offset = offsets
                    .and_then(|m| m.get(&(index as u32)))
                    .copied()
                    .unwrap_or(end);
                end = end.max(offset.checked_add(size)?);
            }
            Some(end)
        }
        _ => None,
    }
}

fn classify_pointee(
    pointee: u32,
    storage_class: u32,
    types: &HashMap<u32, TypeNode>,
    constants: &HashMap<u32, u32>,
    decorations: &HashMap<u32, Decoration>,
) -> (DescriptorKind, ArraySize, Option<ImageType>) {
    let mut ty = pointee;
    let mut array = ArraySize::Scalar;
    for _ in 0..8 {
        match types.get(&ty) {
            Some(TypeNode::Array { element, length }) => {
                if let Some(n) = constants.get(length) {
                    array = ArraySize::Fixed(*n);
                }
                ty = *element;
            }
            Some(TypeNode::RuntimeArray { element }) => {
                array = ArraySize::Runtime;
                ty = *element;
            }
            _ => break,
        }
    }
    let node = types.get(&ty);
    let image = match node {
        Some(TypeNode::Image(image)) => Some(image.clone()),
        Some(TypeNode::SampledImage { image }) => match types.get(image) {
            Some(TypeNode::Image(image)) => Some(image.clone()),
            _ => None,
        },
        _ => None,
    };
    if storage_class == STORAGE_PUSH_CONSTANT {
        return (DescriptorKind::Other, array, image);
    }
    if storage_class == STORAGE_STORAGE_BUFFER {
        return (DescriptorKind::StorageBuffer, array, image);
    }
    if storage_class == STORAGE_UNIFORM {
        let is_buffer_block = decorations
            .get(&ty)
            .is_some_and(|d| d.buffer_block && !d.block);
        let kind = if is_buffer_block {
            DescriptorKind::StorageBuffer
        } else {
            DescriptorKind::UniformBuffer
        };
        return (kind, array, image);
    }
    if storage_class != STORAGE_UNIFORM_CONSTANT {
        return (DescriptorKind::Other, array, image);
    }
    match node {
        Some(TypeNode::Sampler) => (DescriptorKind::Sampler, array, None),
        Some(TypeNode::SampledImage { .. }) => (DescriptorKind::SampledImage, array, image),
        Some(TypeNode::AccelerationStructure) => {
            (DescriptorKind::AccelerationStructure, array, None)
        }
        Some(TypeNode::Image(img)) => {
            let kind = if img.dim == DIM_BUFFER {
                if img.sampled == 2 {
                    DescriptorKind::StorageTexelBuffer
                } else {
                    DescriptorKind::UniformTexelBuffer
                }
            } else if img.dim == DIM_SUBPASS_DATA {
                DescriptorKind::InputAttachment
            } else if img.sampled == 2 {
                DescriptorKind::StorageImage
            } else {
                DescriptorKind::SampledImage
            };
            (kind, array, Some(img.clone()))
        }
        _ => (DescriptorKind::Other, array, image),
    }
}

/// Reflect a validated SPIR-V binary into entry points, descriptors and push-constant ranges.
pub fn reflect(spirv: &[u8]) -> Result<SpirvReflection> {
    let instructions = parse_spirv(spirv)?;
    let version = u32::from_le_bytes([spirv[4], spirv[5], spirv[6], spirv[7]]);
    let mut out = SpirvReflection {
        version_major: ((version >> 16) & 0xff) as u8,
        version_minor: ((version >> 8) & 0xff) as u8,
        ..Default::default()
    };
    let mut names: HashMap<u32, String> = HashMap::new();
    let mut types: HashMap<u32, TypeNode> = HashMap::new();
    let mut constants: HashMap<u32, u32> = HashMap::new();
    let mut decorations: HashMap<u32, Decoration> = HashMap::new();
    let mut member_offsets: HashMap<u32, HashMap<u32, u32>> = HashMap::new();
    let mut variables: Vec<(u32, u32, u32)> = Vec::new(); // (id, pointer type, storage class)

    for inst in &instructions {
        let opcode = (inst[0] & 0xffff) as u16;
        match opcode {
            OP_NAME => {
                if inst.len() >= 3 {
                    names.insert(inst[1], string_words(&inst[2..]));
                }
            }
            OP_EXTENSION => {
                if inst.len() >= 2 {
                    out.extensions.push(string_words(&inst[1..]));
                }
            }
            OP_ENTRY_POINT => {
                if inst.len() >= 4 {
                    let execution_model = inst[1];
                    let function_id = inst[2];
                    let mut string_end = 3;
                    while string_end < inst.len() {
                        if inst[string_end].to_le_bytes().contains(&0) {
                            break;
                        }
                        string_end += 1;
                    }
                    if string_end >= inst.len() {
                        bail!("unterminated OpEntryPoint name");
                    }
                    let name = string_words(&inst[3..=string_end]);
                    let interface = inst[string_end + 1..].to_vec();
                    let _ = function_id;
                    out.entry_points.push(EntryPoint {
                        execution_model,
                        name,
                        interface,
                    });
                }
            }
            OP_CAPABILITY => {
                if inst.len() >= 2 {
                    out.capabilities.push(inst[1]);
                }
            }
            OP_TYPE_BOOL => {
                if inst.len() >= 2 {
                    types.insert(inst[1], TypeNode::Scalar { bytes: 1 });
                }
            }
            OP_TYPE_INT | OP_TYPE_FLOAT => {
                if inst.len() >= 3 {
                    let bytes = if inst[2] == 64 { 8 } else { 4 };
                    types.insert(inst[1], TypeNode::Scalar { bytes });
                }
            }
            OP_TYPE_VECTOR => {
                if inst.len() >= 4 {
                    types.insert(
                        inst[1],
                        TypeNode::Vector {
                            component: inst[2],
                            count: inst[3],
                        },
                    );
                }
            }
            OP_TYPE_MATRIX => {
                if inst.len() >= 4 {
                    types.insert(
                        inst[1],
                        TypeNode::Matrix {
                            column: inst[2],
                            count: inst[3],
                        },
                    );
                }
            }
            OP_TYPE_IMAGE => {
                if inst.len() >= 9 {
                    let id = inst[1];
                    let image = decode_image(inst)?;
                    types.insert(id, TypeNode::Image(image));
                }
            }
            OP_TYPE_SAMPLER => {
                if inst.len() >= 2 {
                    types.insert(inst[1], TypeNode::Sampler);
                }
            }
            OP_TYPE_SAMPLED_IMAGE => {
                if inst.len() >= 3 {
                    types.insert(inst[1], TypeNode::SampledImage { image: inst[2] });
                }
            }
            OP_TYPE_ARRAY => {
                if inst.len() >= 4 {
                    types.insert(
                        inst[1],
                        TypeNode::Array {
                            element: inst[2],
                            length: inst[3],
                        },
                    );
                }
            }
            OP_TYPE_RUNTIME_ARRAY => {
                if inst.len() >= 3 {
                    types.insert(inst[1], TypeNode::RuntimeArray { element: inst[2] });
                }
            }
            OP_TYPE_STRUCT => {
                if inst.len() >= 2 {
                    types.insert(
                        inst[1],
                        TypeNode::Struct {
                            members: inst[2..].to_vec(),
                        },
                    );
                }
            }
            OP_TYPE_POINTER => {
                if inst.len() >= 4 {
                    types.insert(
                        inst[1],
                        TypeNode::Pointer {
                            storage_class: inst[2],
                            pointee: inst[3],
                        },
                    );
                }
            }
            OP_TYPE_RAY_QUERY_KHR => {
                if inst.len() >= 2 {
                    types.insert(inst[1], TypeNode::RayQuery);
                }
            }
            OP_TYPE_ACCELERATION_STRUCTURE_KHR => {
                if inst.len() >= 2 {
                    types.insert(inst[1], TypeNode::AccelerationStructure);
                }
            }
            OP_CONSTANT => {
                if inst.len() >= 4 {
                    constants.insert(inst[2], inst[3]);
                }
            }
            OP_VARIABLE => {
                if inst.len() >= 4 {
                    variables.push((inst[2], inst[1], inst[3]));
                }
            }
            OP_DECORATE => {
                if inst.len() >= 3 {
                    let deco = decorations.entry(inst[1]).or_default();
                    match inst[2] {
                        DECORATION_DESCRIPTOR_SET => deco.descriptor_set = Some(word(inst, 3)?),
                        DECORATION_BINDING => deco.binding = Some(word(inst, 3)?),
                        DECORATION_BLOCK => deco.block = true,
                        DECORATION_BUFFER_BLOCK => deco.buffer_block = true,
                        _ => {}
                    }
                }
            }
            OP_MEMBER_DECORATE => {
                if inst.len() >= 5 && inst[3] == DECORATION_OFFSET {
                    member_offsets
                        .entry(inst[1])
                        .or_default()
                        .insert(inst[2], inst[4]);
                }
            }
            _ => {}
        }
    }

    if out.entry_points.is_empty() {
        bail!("SPIR-V has no OpEntryPoint");
    }

    for (variable_id, pointer_type, storage_class) in variables {
        if storage_class == STORAGE_PUSH_CONSTANT {
            let pointee = match types.get(&pointer_type) {
                Some(TypeNode::Pointer { pointee, .. }) => Some(*pointee),
                _ => None,
            };
            let members = pointee
                .and_then(|p| match types.get(&p) {
                    Some(TypeNode::Struct { members }) => Some(members.clone()),
                    _ => None,
                })
                .map(|members| {
                    let offsets = pointee
                        .and_then(|p| member_offsets.get(&p))
                        .cloned()
                        .unwrap_or_default();
                    let mut end = 0u32;
                    members
                        .iter()
                        .enumerate()
                        .map(|(index, member)| {
                            let size = type_size(*member, &types, &constants, &member_offsets, 0);
                            let offset = offsets.get(&(index as u32)).copied().unwrap_or(end);
                            if let Some(size) = size {
                                end = end.max(offset.saturating_add(size));
                            }
                            PushConstantMember { offset, size }
                        })
                        .collect::<Vec<_>>()
                })
                .unwrap_or_default();
            let size = pointee.and_then(|p| type_size(p, &types, &constants, &member_offsets, 0));
            out.push_constants.push(PushConstantBlock {
                variable_id,
                name: names.get(&variable_id).cloned().unwrap_or_default(),
                size,
                members,
            });
            continue;
        }
        let Some(TypeNode::Pointer {
            storage_class: pointer_storage,
            pointee,
        }) = types.get(&pointer_type).cloned()
        else {
            continue;
        };
        if pointer_storage != storage_class {
            continue;
        }
        if !matches!(
            storage_class,
            STORAGE_UNIFORM_CONSTANT | STORAGE_UNIFORM | STORAGE_STORAGE_BUFFER
        ) {
            continue;
        }
        let deco = decorations.get(&variable_id).cloned().unwrap_or_default();
        let (kind, array, image) =
            classify_pointee(pointee, storage_class, &types, &constants, &decorations);
        if kind == DescriptorKind::Other && deco.descriptor_set.is_none() && deco.binding.is_none()
        {
            continue;
        }
        out.bindings.push(DescriptorBinding {
            variable_id,
            name: names.get(&variable_id).cloned().unwrap_or_default(),
            set: deco.descriptor_set.unwrap_or(0),
            binding: deco.binding.unwrap_or(0),
            storage_class,
            kind,
            array,
            image,
        });
    }
    out.bindings
        .sort_by_key(|b| (b.set, b.binding, b.variable_id));
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reflects_image_compute_binding() {
        let r = reflect(crate::IMAGE_COMP_SPV).unwrap();
        assert_eq!(r.entry_points.len(), 1);
        assert_eq!(r.entry_points[0].execution_model, 5);
        assert_eq!(r.entry_points[0].name, "main");
        let b = r.bindings_for(0, 0);
        assert_eq!(b.len(), 1);
        assert_eq!(b[0].kind, DescriptorKind::StorageImage);
        assert_eq!(b[0].array, ArraySize::Scalar);
        let img = b[0].image.as_ref().unwrap();
        assert_eq!(img.dim, 1); // 2D
        assert_eq!(img.sampled, 2); // storage
        assert!(!r.capabilities.is_empty());
    }

    #[test]
    fn detects_truncated_spirv() {
        assert!(reflect(&[0u8; 8]).is_err());
        let mut bad = crate::IMAGE_COMP_SPV.to_vec();
        bad[0] = 0;
        assert!(reflect(&bad).is_err());
    }
}
