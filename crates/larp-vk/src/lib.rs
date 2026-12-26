//! Native Vulkan backend foundations for a Linux compatibility layer.

pub mod alloc_trace;
pub mod barrier;
pub mod descriptors;
pub mod device;
pub mod format;
pub mod pipeline;
pub mod reflection;
pub mod replay;
pub mod resources;
pub mod shader;

pub use device::{Device, HeapBudget, ShaderFeatures};
pub use format::{DxgiFormat, FormatInfo};

/// SPIR-V for the RGBA8 storage-image compute proof in the Phase 2 integration tests.
pub const IMAGE_COMP_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/image.spv"));

/// SPIR-V for the standalone known-pattern graphics proof in the Phase 3 tests.
pub const PATTERN_VERT_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/pattern.vert.spv"));
pub const PATTERN_FRAG_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/pattern.frag.spv"));

/// SPIR-V shaders for the Phase 4 descriptor, push-constant, indirect and replay proofs.
pub const BINDLESS_COMP_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/bindless.comp.spv"));
pub const DYNAMIC_COMP_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/dynamic.comp.spv"));
pub const REPLAY_VERT_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/replay.vert.spv"));
pub const REPLAY_FRAG_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/replay.frag.spv"));

/// SPIR-V task + mesh shaders for the mesh pipeline proof.
pub const MESH_TASK_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/mesh.task.spv"));
pub const MESH_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/mesh.mesh.spv"));

/// SPIR-V shader exercising the bindless uniform/storage texel-buffer sets (1 and 4).
pub const TEXEL_COMP_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/texel.comp.spv"));

use anyhow::{Context, Result, bail};
use ash::vk;
use std::ffi::CStr;

/// Features the Vulkan migration plan cares about, reported for each GPU.
pub const TRACKED_EXTENSIONS: &[(&str, &str)] = &[
    ("VK_KHR_synchronization2", "sync2"),
    ("VK_KHR_dynamic_rendering", "dynamic-rendering"),
    ("VK_EXT_descriptor_indexing", "descriptor-indexing"),
    ("VK_KHR_buffer_device_address", "buffer-device-address"),
    ("VK_EXT_mesh_shader", "mesh-shader"),
    ("VK_KHR_acceleration_structure", "acceleration-structure"),
    ("VK_KHR_ray_query", "ray-query"),
    ("VK_EXT_memory_budget", "memory-budget"),
    ("VK_KHR_maintenance1", "maintenance1"),
    ("VK_KHR_timeline_semaphore", "timeline-semaphore"),
];

#[derive(Debug, Clone)]
pub struct DeviceInfo {
    pub index: usize,
    pub name: String,
    pub vendor_id: u32,
    pub device_id: u32,
    pub device_type: vk::PhysicalDeviceType,
    pub api_version: u32,
    pub driver_version: u32,
    pub heaps: Vec<(u64, vk::MemoryHeapFlags)>,
    pub memory_types: Vec<(vk::MemoryPropertyFlags, u32)>,
    pub extensions: Vec<String>,
}

impl DeviceInfo {
    pub fn summary(&self) -> String {
        let mut out = format!(
            "GPU{}: {} [vendor={:#06x} device={:#06x} type={:?} api={}.{}.{} driver={:#x}]\n",
            self.index,
            self.name,
            self.vendor_id,
            self.device_id,
            self.device_type,
            vk::api_version_major(self.api_version),
            vk::api_version_minor(self.api_version),
            vk::api_version_patch(self.api_version),
            self.driver_version,
        );
        out.push_str("  heaps:\n");
        for (i, (bytes, flags)) in self.heaps.iter().enumerate() {
            out.push_str(&format!(
                "    heap {i}: {:.2} GiB ({bytes} bytes) {:?}\n",
                *bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                flags
            ));
        }
        out.push_str("  memory types:\n");
        for (i, (flags, heap)) in self.memory_types.iter().enumerate() {
            out.push_str(&format!("    type {i}: heap={heap} {flags:?}\n"));
        }
        out.push_str("  tracked extensions:\n");
        for (full, short) in TRACKED_EXTENSIONS {
            let present = self.extensions.iter().any(|e| e == full);
            out.push_str(&format!(
                "    {short:<26} {}\n",
                if present { "yes" } else { "no" }
            ));
        }
        out
    }

    pub fn has_extension(&self, name: &str) -> bool {
        self.extensions.iter().any(|e| e == name)
    }
}

pub fn enumerate_instance(entry: &ash::Entry) -> Result<ash::Instance> {
    let app_name = CStr::from_bytes_with_nul(b"larp-vk\0").unwrap();
    let engine_name = CStr::from_bytes_with_nul(b"larp\0").unwrap();
    let app = vk::ApplicationInfo::default()
        .application_name(app_name)
        .application_version(vk::make_api_version(0, 0, 1, 0))
        .engine_name(engine_name)
        .engine_version(vk::make_api_version(0, 1, 4, 1))
        .api_version(vk::make_api_version(0, 1, 3, 0));
    let info = vk::InstanceCreateInfo::default().application_info(&app);
    // SAFETY: the create info references live stack values only for this call.
    unsafe {
        entry
            .create_instance(&info, None)
            .context("create Vulkan instance")
    }
}

pub fn enumerate_devices(instance: &ash::Instance) -> Result<Vec<DeviceInfo>> {
    // SAFETY: instance is alive and valid.
    let devices = unsafe {
        instance
            .enumerate_physical_devices()
            .context("enumerate physical devices")?
    };
    let mut out = Vec::with_capacity(devices.len());
    for (index, device) in devices.into_iter().enumerate() {
        let props = unsafe { instance.get_physical_device_properties(device) };
        let name = unsafe { CStr::from_ptr(props.device_name.as_ptr()) }
            .to_string_lossy()
            .into_owned();
        let mem = unsafe { instance.get_physical_device_memory_properties(device) };
        let mut heaps = Vec::new();
        for i in 0..mem.memory_heap_count as usize {
            let h = mem.memory_heaps[i];
            heaps.push((h.size, h.flags));
        }
        let mut memory_types = Vec::new();
        for i in 0..mem.memory_type_count as usize {
            let t = mem.memory_types[i];
            memory_types.push((t.property_flags, t.heap_index));
        }
        let raw_exts = unsafe {
            instance
                .enumerate_device_extension_properties(device)
                .context("enumerate device extensions")?
        };
        let extensions = raw_exts
            .iter()
            .map(|e| {
                unsafe { CStr::from_ptr(e.extension_name.as_ptr()) }
                    .to_string_lossy()
                    .into_owned()
            })
            .collect();
        out.push(DeviceInfo {
            index,
            name,
            vendor_id: props.vendor_id,
            device_id: props.device_id,
            device_type: props.device_type,
            api_version: props.api_version,
            driver_version: props.driver_version,
            heaps,
            memory_types,
            extensions,
        });
    }
    Ok(out)
}

/// Select a GPU by index or by a substring: `auto`, `nvidia`, `amd`, `intel`, `cpu`, or a number.
/// `auto` prefers a discrete GPU, then an integrated GPU, then any device.
pub fn select_device(devices: &[DeviceInfo], requested: &str) -> Result<usize> {
    let q = requested.trim().to_ascii_lowercase();
    if q.is_empty() || q == "auto" {
        if let Some(d) = devices
            .iter()
            .find(|d| d.device_type == vk::PhysicalDeviceType::DISCRETE_GPU)
        {
            return Ok(d.index);
        }
        if let Some(d) = devices
            .iter()
            .find(|d| d.device_type == vk::PhysicalDeviceType::INTEGRATED_GPU)
        {
            return Ok(d.index);
        }
        return devices
            .first()
            .map(|d| d.index)
            .context("no Vulkan physical devices");
    }
    if let Ok(index) = q.parse::<usize>() {
        if devices.iter().any(|d| d.index == index) {
            return Ok(index);
        }
        bail!("no Vulkan device index {index}");
    }
    let found = devices.iter().find(|d| {
        let name = d.name.to_ascii_lowercase();
        name.contains(&q)
            || (q == "amd" && d.vendor_id == 0x1002)
            || (q == "nvidia" && d.vendor_id == 0x10de)
            || (q == "intel" && d.vendor_id == 0x8086)
            || (q == "cpu" && d.device_type == vk::PhysicalDeviceType::CPU)
    });
    found
        .map(|d| d.index)
        .with_context(|| format!("no Vulkan device matches {requested:?}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn device(index: usize, name: &str, vendor_id: u32, ty: vk::PhysicalDeviceType) -> DeviceInfo {
        DeviceInfo {
            index,
            name: name.into(),
            vendor_id,
            device_id: 0,
            device_type: ty,
            api_version: vk::make_api_version(0, 1, 3, 0),
            driver_version: 0,
            heaps: Vec::new(),
            memory_types: Vec::new(),
            extensions: Vec::new(),
        }
    }

    fn gpus() -> Vec<DeviceInfo> {
        vec![
            device(
                0,
                "AMD Radeon 780M",
                0x1002,
                vk::PhysicalDeviceType::INTEGRATED_GPU,
            ),
            device(
                1,
                "NVIDIA GeForce RTX 4050",
                0x10de,
                vk::PhysicalDeviceType::DISCRETE_GPU,
            ),
        ]
    }

    #[test]
    fn auto_prefers_discrete_and_substrings_select_either_gpu() {
        let gpus = gpus();
        assert_eq!(select_device(&gpus, "auto").unwrap(), 1);
        assert_eq!(select_device(&gpus, "amd").unwrap(), 0);
        assert_eq!(select_device(&gpus, "nvidia").unwrap(), 1);
        assert_eq!(select_device(&gpus, "780m").unwrap(), 0);
        assert_eq!(select_device(&gpus, "1").unwrap(), 1);
        assert!(select_device(&gpus, "intel").is_err());
    }
}
