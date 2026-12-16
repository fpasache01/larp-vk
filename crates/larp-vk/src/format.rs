//! D3D12/DXGI format compatibility table for the Vulkan backend.

use ash::vk;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DxgiFormat {
    R8G8B8A8Unorm,
    R8G8B8A8UnormSrgb,
    B8G8R8A8Unorm,
    B8G8R8A8UnormSrgb,
    R16G16B16A16Float,
    R11G11B10Ufloat,
    R32Float,
    R32Uint,
    R16Uint,
    R8Unorm,
    R8Uint,
    D32Float,
    D24UnormS8Uint,
    D16Unorm,
    Bc1Unorm,
    Bc1UnormSrgb,
    Bc3Unorm,
    Bc3UnormSrgb,
    Bc4Unorm,
    Bc5Unorm,
    Bc7Unorm,
    Bc7UnormSrgb,
}

#[derive(Debug, Clone, Copy)]
pub struct FormatInfo {
    pub dxgi: DxgiFormat,
    pub vk: vk::Format,
    pub aspect: vk::ImageAspectFlags,
    pub block_width: u32,
    pub block_height: u32,
    pub block_bytes: u64,
    pub srgb: bool,
    pub depth: bool,
}

pub const FORMATS: &[FormatInfo] = &[
    f(
        DxgiFormat::R8G8B8A8Unorm,
        vk::Format::R8G8B8A8_UNORM,
        color(4),
    ),
    f(
        DxgiFormat::R8G8B8A8UnormSrgb,
        vk::Format::R8G8B8A8_SRGB,
        srgb(4),
    ),
    f(
        DxgiFormat::B8G8R8A8Unorm,
        vk::Format::B8G8R8A8_UNORM,
        color(4),
    ),
    f(
        DxgiFormat::B8G8R8A8UnormSrgb,
        vk::Format::B8G8R8A8_SRGB,
        srgb(4),
    ),
    f(
        DxgiFormat::R16G16B16A16Float,
        vk::Format::R16G16B16A16_SFLOAT,
        color(8),
    ),
    f(
        DxgiFormat::R11G11B10Ufloat,
        vk::Format::B10G11R11_UFLOAT_PACK32,
        color(4),
    ),
    f(DxgiFormat::R32Float, vk::Format::R32_SFLOAT, color(4)),
    f(DxgiFormat::R32Uint, vk::Format::R32_UINT, color(4)),
    f(DxgiFormat::R16Uint, vk::Format::R16_UINT, color(2)),
    f(DxgiFormat::R8Unorm, vk::Format::R8_UNORM, color(1)),
    f(DxgiFormat::R8Uint, vk::Format::R8_UINT, color(1)),
    FormatInfo {
        dxgi: DxgiFormat::D32Float,
        vk: vk::Format::D32_SFLOAT,
        aspect: vk::ImageAspectFlags::DEPTH,
        block_width: 1,
        block_height: 1,
        block_bytes: 4,
        srgb: false,
        depth: true,
    },
    FormatInfo {
        dxgi: DxgiFormat::D24UnormS8Uint,
        vk: vk::Format::D24_UNORM_S8_UINT,
        aspect: vk::ImageAspectFlags::DEPTH,
        block_width: 1,
        block_height: 1,
        block_bytes: 4,
        srgb: false,
        depth: true,
    },
    FormatInfo {
        dxgi: DxgiFormat::D16Unorm,
        vk: vk::Format::D16_UNORM,
        aspect: vk::ImageAspectFlags::DEPTH,
        block_width: 1,
        block_height: 1,
        block_bytes: 2,
        srgb: false,
        depth: true,
    },
    compressed8(
        DxgiFormat::Bc1Unorm,
        vk::Format::BC1_RGBA_UNORM_BLOCK,
        false,
    ),
    compressed8(
        DxgiFormat::Bc1UnormSrgb,
        vk::Format::BC1_RGBA_SRGB_BLOCK,
        true,
    ),
    compressed(DxgiFormat::Bc3Unorm, vk::Format::BC3_UNORM_BLOCK, false),
    compressed(DxgiFormat::Bc3UnormSrgb, vk::Format::BC3_SRGB_BLOCK, true),
    compressed(DxgiFormat::Bc4Unorm, vk::Format::BC4_UNORM_BLOCK, false),
    compressed(DxgiFormat::Bc5Unorm, vk::Format::BC5_UNORM_BLOCK, false),
    compressed(DxgiFormat::Bc7Unorm, vk::Format::BC7_UNORM_BLOCK, false),
    compressed(DxgiFormat::Bc7UnormSrgb, vk::Format::BC7_SRGB_BLOCK, true),
];

const fn color(bytes: u64) -> (vk::ImageAspectFlags, u32, u32, u64, bool, bool) {
    (vk::ImageAspectFlags::COLOR, 1, 1, bytes, false, false)
}
const fn srgb(bytes: u64) -> (vk::ImageAspectFlags, u32, u32, u64, bool, bool) {
    (vk::ImageAspectFlags::COLOR, 1, 1, bytes, true, false)
}
const fn compressed(dxgi: DxgiFormat, vk: vk::Format, srgb: bool) -> FormatInfo {
    compressed_bytes(dxgi, vk, srgb, 16)
}

const fn compressed8(dxgi: DxgiFormat, vk: vk::Format, srgb: bool) -> FormatInfo {
    compressed_bytes(dxgi, vk, srgb, 8)
}

const fn compressed_bytes(
    dxgi: DxgiFormat,
    vk: vk::Format,
    srgb: bool,
    block_bytes: u64,
) -> FormatInfo {
    FormatInfo {
        dxgi,
        vk,
        aspect: vk::ImageAspectFlags::COLOR,
        block_width: 4,
        block_height: 4,
        block_bytes,
        srgb,
        depth: false,
    }
}
const fn f(
    dxgi: DxgiFormat,
    vk: vk::Format,
    (aspect, bw, bh, bytes, srgb, depth): (vk::ImageAspectFlags, u32, u32, u64, bool, bool),
) -> FormatInfo {
    FormatInfo {
        dxgi,
        vk,
        aspect,
        block_width: bw,
        block_height: bh,
        block_bytes: bytes,
        srgb,
        depth,
    }
}

pub fn info(dxgi: DxgiFormat) -> Option<&'static FormatInfo> {
    FORMATS.iter().find(|f| f.dxgi == dxgi)
}

pub fn vk_format(dxgi: DxgiFormat) -> Option<vk::Format> {
    info(dxgi).map(|f| f.vk)
}

impl FormatInfo {
    pub fn is_compressed(&self) -> bool {
        self.block_width > 1 || self.block_height > 1
    }

    /// Bytes needed to copy a tightly packed `width x height` image (one array layer, one mip).
    pub fn copy_bytes(&self, width: u32, height: u32) -> u64 {
        let blocks_x = width.div_ceil(self.block_width) as u64;
        let blocks_y = height.div_ceil(self.block_height) as u64;
        blocks_x * blocks_y * self.block_bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_core_formats_and_sizes() {
        let rgba = info(DxgiFormat::R8G8B8A8UnormSrgb).unwrap();
        assert_eq!(rgba.vk, vk::Format::R8G8B8A8_SRGB);
        assert!(rgba.srgb);
        assert_eq!(rgba.copy_bytes(64, 32), 64 * 32 * 4);
        let bc7 = info(DxgiFormat::Bc7UnormSrgb).unwrap();
        assert_eq!(bc7.vk, vk::Format::BC7_SRGB_BLOCK);
        assert!(bc7.is_compressed());
        assert_eq!(bc7.copy_bytes(64, 64), 16 * 16 * 16);
        assert_eq!(bc7.copy_bytes(65, 65), 17 * 17 * 16);
        let bc1 = info(DxgiFormat::Bc1Unorm).unwrap();
        assert!(bc1.is_compressed());
        assert_eq!(bc1.copy_bytes(64, 64), 16 * 16 * 8);
        let depth = info(DxgiFormat::D32Float).unwrap();
        assert!(depth.depth);
        assert_eq!(depth.aspect, vk::ImageAspectFlags::DEPTH);
    }

    #[test]
    fn every_table_entry_is_unique() {
        let mut formats = std::collections::HashSet::new();
        for entry in FORMATS {
            assert!(formats.insert(entry.vk), "duplicate {:?}", entry.vk);
            assert_ne!(entry.vk, vk::Format::UNDEFINED);
        }
    }
}
