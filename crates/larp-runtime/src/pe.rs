//! Bounds-checked PE32+ parser: headers, sections, imports, base relocations, TLS, and
//! exception directory inventory.

use anyhow::{Context, Result, bail, ensure};

const PE32_PLUS_MAGIC: u16 = 0x20b;
const IMAGE_FILE_MACHINE_AMD64: u16 = 0x8664;
const DIR_EXPORT: usize = 0;
const DIR_IMPORT: usize = 1;
const DIR_EXCEPTION: usize = 3;
const DIR_BASERELOC: usize = 5;
const DIR_TLS: usize = 9;

const IMAGE_SCN_MEM_EXECUTE: u32 = 0x2000_0000;
const IMAGE_SCN_MEM_READ: u32 = 0x4000_0000;
const IMAGE_SCN_MEM_WRITE: u32 = 0x8000_0000;

const MAX_SECTIONS: usize = 96;
const MAX_DIRECTORIES: usize = 16;
const MAX_IMPORT_DESCRIPTORS: usize = 4096;
const MAX_IMPORTS_PER_DLL: usize = 65_536;
const MAX_IMPORT_NAME: usize = 4096;
const MAX_RELOC_BLOCKS: usize = 262_144;

#[derive(Debug, Clone)]
pub struct Section {
    pub name: String,
    pub characteristics: u32,
    pub virtual_size: u32,
    pub virtual_address: u32,
    pub size_of_raw_data: u32,
    pub pointer_to_raw_data: u32,
}

impl Section {
    pub fn executable(&self) -> bool {
        self.characteristics & IMAGE_SCN_MEM_EXECUTE != 0
    }

    pub fn readable(&self) -> bool {
        self.characteristics & IMAGE_SCN_MEM_READ != 0
    }

    pub fn writable(&self) -> bool {
        self.characteristics & IMAGE_SCN_MEM_WRITE != 0
    }

    /// Virtual span covered by the section: max(VirtualSize, SizeOfRawData).
    pub fn virtual_span(&self) -> u64 {
        u64::from(self.virtual_size.max(self.size_of_raw_data))
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct DataDirectory {
    pub rva: u32,
    pub size: u32,
}

impl DataDirectory {
    pub fn present(&self) -> bool {
        self.rva != 0 && self.size != 0
    }
}

#[derive(Debug, Clone)]
pub struct ImportedFunction {
    pub module: String,
    pub name: Option<String>,
    pub ordinal: Option<u16>,
    pub hint: u16,
    /// RVA of the import address table slot that must receive the resolved address.
    pub iat_rva: u32,
}

impl ImportedFunction {
    pub fn display_name(&self) -> String {
        match (&self.name, self.ordinal) {
            (Some(name), _) => format!("{}!{name}", self.module),
            (None, Some(ordinal)) => format!("{}!#{ordinal}", self.module),
            (None, None) => format!("{}!#?", self.module),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RelocationKind {
    /// IMAGE_REL_BASED_ABSOLUTE (padding, no-op).
    Absolute,
    /// IMAGE_REL_BASED_HIGHLOW (32-bit delta).
    HighLow,
    /// IMAGE_REL_BASED_DIR64 (64-bit delta).
    Dir64,
    /// Any other relocation type.
    Unsupported(u16),
}

impl RelocationKind {
    pub fn from_nibble(nibble: u16) -> Self {
        match nibble {
            0 => Self::Absolute,
            3 => Self::HighLow,
            10 => Self::Dir64,
            other => Self::Unsupported(other),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Absolute => "ABSOLUTE",
            Self::HighLow => "HIGHLOW",
            Self::Dir64 => "DIR64",
            Self::Unsupported(_) => "UNSUPPORTED",
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Relocation {
    pub rva: u32,
    pub kind: RelocationKind,
}

#[derive(Debug, Clone)]
pub struct TlsInfo {
    pub directory: DataDirectory,
    pub start_address_of_raw_data: u64,
    pub end_address_of_raw_data: u64,
    pub address_of_index: u64,
    pub address_of_callbacks: u64,
    pub size_of_zero_fill: u32,
    pub characteristics: u32,
}

#[derive(Debug, Clone)]
pub struct PeInfo {
    pub machine: u16,
    pub timestamp: u32,
    pub characteristics: u16,
    pub image_base: u64,
    pub entry_point_rva: u32,
    pub section_alignment: u32,
    pub file_alignment: u32,
    pub size_of_image: u32,
    pub size_of_headers: u32,
    pub subsystem: u16,
    pub dll_characteristics: u16,
    pub directories: Vec<DataDirectory>,
    pub sections: Vec<Section>,
    pub imports: Vec<ImportedFunction>,
    pub relocations: Vec<Relocation>,
    pub tls: Option<TlsInfo>,
    pub runtime_function_count: usize,
}

/// Parsed view over a PE32+ image supplied in memory.
pub struct PeImage<'a> {
    bytes: &'a [u8],
    pub info: PeInfo,
}

impl<'a> PeImage<'a> {
    pub fn parse(bytes: &'a [u8]) -> Result<Self> {
        ensure!(bytes.len() >= 0x40, "image smaller than DOS header");
        ensure!(&bytes[0..2] == b"MZ", "missing MZ DOS signature");
        let lfanew = read_u32(bytes, 0x3c)? as usize;
        ensure!(
            lfanew.checked_add(24).is_some_and(|end| end <= bytes.len()),
            "e_lfanew out of bounds"
        );
        ensure!(
            &bytes[lfanew..lfanew + 4] == b"PE\0\0",
            "missing PE signature"
        );

        let coff = lfanew + 4;
        let machine = read_u16(bytes, coff)?;
        let number_of_sections = read_u16(bytes, coff + 2)? as usize;
        let timestamp = read_u32(bytes, coff + 4)?;
        let size_of_optional = read_u16(bytes, coff + 16)? as usize;
        let characteristics = read_u16(bytes, coff + 18)?;
        ensure!(
            machine == IMAGE_FILE_MACHINE_AMD64,
            "unsupported PE machine {machine:#06x} (expected x86-64)"
        );
        ensure!(
            number_of_sections > 0 && number_of_sections <= MAX_SECTIONS,
            "invalid section count {number_of_sections}"
        );
        ensure!(
            size_of_optional >= 112,
            "optional header too small for PE32+ ({size_of_optional} bytes)"
        );

        let optional = coff + 20;
        ensure!(
            optional + size_of_optional <= bytes.len(),
            "optional header out of bounds"
        );
        let magic = read_u16(bytes, optional)?;
        ensure!(
            magic == PE32_PLUS_MAGIC,
            "unsupported optional header magic {magic:#06x} (expected PE32+)"
        );

        let entry_point_rva = read_u32(bytes, optional + 16)?;
        let image_base = read_u64(bytes, optional + 24)?;
        let section_alignment = read_u32(bytes, optional + 32)?;
        let file_alignment = read_u32(bytes, optional + 36)?;
        let size_of_image = read_u32(bytes, optional + 56)?;
        let size_of_headers = read_u32(bytes, optional + 60)?;
        let subsystem = read_u16(bytes, optional + 68)?;
        let dll_characteristics = read_u16(bytes, optional + 70)?;
        let number_of_rva_and_sizes = read_u32(bytes, optional + 108)? as usize;

        ensure!(
            section_alignment.is_power_of_two(),
            "invalid section alignment"
        );
        ensure!(file_alignment.is_power_of_two(), "invalid file alignment");
        ensure!(
            size_of_headers <= bytes.len() as u32 && size_of_headers <= size_of_image,
            "invalid SizeOfHeaders"
        );
        ensure!(
            u64::from(size_of_image) >= u64::from(size_of_headers),
            "invalid SizeOfImage"
        );

        let dir_count = number_of_rva_and_sizes.min(MAX_DIRECTORIES);
        ensure!(
            112 + dir_count * 8 <= size_of_optional,
            "data directories exceed optional header"
        );
        let mut directories = Vec::with_capacity(MAX_DIRECTORIES);
        for index in 0..MAX_DIRECTORIES {
            if index < dir_count {
                directories.push(DataDirectory {
                    rva: read_u32(bytes, optional + 112 + index * 8)?,
                    size: read_u32(bytes, optional + 112 + index * 8 + 4)?,
                });
            } else {
                directories.push(DataDirectory::default());
            }
        }

        let section_table = optional + size_of_optional;
        ensure!(
            section_table + number_of_sections * 40 <= bytes.len(),
            "section table out of bounds"
        );
        let mut sections = Vec::with_capacity(number_of_sections);
        for index in 0..number_of_sections {
            let at = section_table + index * 40;
            let raw_name = &bytes[at..at + 8];
            let end = raw_name.iter().position(|&b| b == 0).unwrap_or(8);
            let name = String::from_utf8_lossy(&raw_name[..end]).into_owned();
            let virtual_size = read_u32(bytes, at + 8)?;
            let virtual_address = read_u32(bytes, at + 12)?;
            let size_of_raw_data = read_u32(bytes, at + 16)?;
            let pointer_to_raw_data = read_u32(bytes, at + 20)?;
            let characteristics = read_u32(bytes, at + 36)?;
            ensure!(
                u64::from(virtual_address)
                    + u64::from(virtual_size).max(u64::from(size_of_raw_data))
                    <= u64::from(size_of_image),
                "section {name:?} exceeds SizeOfImage"
            );
            sections.push(Section {
                name,
                characteristics,
                virtual_size,
                virtual_address,
                size_of_raw_data,
                pointer_to_raw_data,
            });
        }

        let mut image = Self {
            bytes,
            info: PeInfo {
                machine,
                timestamp,
                characteristics,
                image_base,
                entry_point_rva,
                section_alignment,
                file_alignment,
                size_of_image,
                size_of_headers,
                subsystem,
                dll_characteristics,
                directories,
                sections,
                imports: Vec::new(),
                relocations: Vec::new(),
                tls: None,
                runtime_function_count: 0,
            },
        };
        image.info.imports = image.parse_imports()?;
        image.info.relocations = image.parse_relocations()?;
        image.info.tls = image.parse_tls()?;
        let exception = image.directory(DIR_EXCEPTION);
        if exception.present() {
            // x64 exception entries are 12-byte RUNTIME_FUNCTION records.
            image.info.runtime_function_count = (exception.size as usize) / 12;
        }
        Ok(image)
    }

    pub fn bytes(&self) -> &'a [u8] {
        self.bytes
    }

    pub fn directory(&self, index: usize) -> DataDirectory {
        self.info
            .directories
            .get(index)
            .copied()
            .unwrap_or_default()
    }

    pub fn export_directory(&self) -> DataDirectory {
        self.directory(DIR_EXPORT)
    }

    /// Translate an RVA to a file offset, or `None` if it is only zero-filled virtual memory.
    pub fn rva_to_offset(&self, rva: u32) -> Option<usize> {
        if rva < self.info.size_of_headers {
            let off = rva as usize;
            return (off < self.bytes.len()).then_some(off);
        }
        for section in &self.info.sections {
            let start = u64::from(section.virtual_address);
            let span = section.virtual_span();
            let rva = u64::from(rva);
            if rva >= start && rva < start + span {
                let delta = rva - start;
                if delta >= u64::from(section.size_of_raw_data) {
                    return None;
                }
                let off = u64::from(section.pointer_to_raw_data) + delta;
                return (off < self.bytes.len() as u64).then_some(off as usize);
            }
        }
        None
    }

    fn rva_bytes(&self, rva: u32, len: usize) -> Option<&'a [u8]> {
        let off = self.rva_to_offset(rva)?;
        let end = off.checked_add(len)?;
        (end <= self.bytes.len()).then(|| &self.bytes[off..end])
    }

    fn read_rva_u64(&self, rva: u32) -> Option<u64> {
        let bytes = self.rva_bytes(rva, 8)?;
        Some(u64::from_le_bytes(bytes.try_into().ok()?))
    }

    fn cstr_at_rva(&self, rva: u32, limit: usize) -> Result<String> {
        let off = self
            .rva_to_offset(rva)
            .with_context(|| format!("string RVA {rva:#x} is not backed by file data"))?;
        let slice = &self.bytes[off..];
        let end = slice
            .iter()
            .take(limit)
            .position(|&b| b == 0)
            .with_context(|| format!("unterminated C string at RVA {rva:#x}"))?;
        Ok(String::from_utf8_lossy(&slice[..end]).into_owned())
    }

    fn parse_imports(&self) -> Result<Vec<ImportedFunction>> {
        let directory = self.directory(DIR_IMPORT);
        if !directory.present() {
            return Ok(Vec::new());
        }
        let mut imports = Vec::new();
        for descriptor_index in 0..MAX_IMPORT_DESCRIPTORS {
            let desc_rva = directory
                .rva
                .checked_add((descriptor_index * 20) as u32)
                .context("import descriptor RVA overflow")?;
            let Some(desc) = self.rva_bytes(desc_rva, 20) else {
                if descriptor_index == 0 {
                    bail!(
                        "import directory RVA {:#x} not backed by file data",
                        directory.rva
                    );
                }
                break;
            };
            let original_first_thunk = u32::from_le_bytes(desc[0..4].try_into().unwrap());
            let name_rva = u32::from_le_bytes(desc[12..16].try_into().unwrap());
            let first_thunk = u32::from_le_bytes(desc[16..20].try_into().unwrap());
            if original_first_thunk == 0 && name_rva == 0 && first_thunk == 0 {
                break;
            }
            ensure!(name_rva != 0, "import descriptor has no DLL name RVA");
            ensure!(first_thunk != 0, "import descriptor has no FirstThunk");
            let module = self.cstr_at_rva(name_rva, MAX_IMPORT_NAME)?;
            let lookup_thunk = if original_first_thunk != 0 {
                original_first_thunk
            } else {
                first_thunk
            };
            for slot in 0..MAX_IMPORTS_PER_DLL {
                let thunk_rva = lookup_thunk
                    .checked_add((slot * 8) as u32)
                    .context("import thunk RVA overflow")?;
                let Some(value) = self.read_rva_u64(thunk_rva) else {
                    if slot == 0 {
                        bail!("import thunk table {lookup_thunk:#x} not backed by file data");
                    }
                    break;
                };
                if value == 0 {
                    break;
                }
                let iat_rva = first_thunk
                    .checked_add((slot * 8) as u32)
                    .context("import IAT RVA overflow")?;
                let high_bit = 1u64 << 63;
                if value & high_bit != 0 {
                    imports.push(ImportedFunction {
                        module: module.clone(),
                        name: None,
                        ordinal: Some((value & 0xffff) as u16),
                        hint: 0,
                        iat_rva,
                    });
                } else {
                    let name_rva = u32::try_from(value & 0x7fff_ffff)
                        .context("import name RVA exceeds 32 bits")?;
                    let hint_bytes = self
                        .rva_bytes(name_rva, 2)
                        .with_context(|| format!("import hint/name RVA {name_rva:#x} invalid"))?;
                    let hint = u16::from_le_bytes(hint_bytes.try_into().unwrap());
                    let name = self.cstr_at_rva(name_rva + 2, MAX_IMPORT_NAME)?;
                    imports.push(ImportedFunction {
                        module: module.clone(),
                        name: Some(name),
                        ordinal: None,
                        hint,
                        iat_rva,
                    });
                }
            }
        }
        Ok(imports)
    }

    fn parse_relocations(&self) -> Result<Vec<Relocation>> {
        let directory = self.directory(DIR_BASERELOC);
        if !directory.present() {
            return Ok(Vec::new());
        }
        let end = directory
            .rva
            .checked_add(directory.size)
            .context("base relocation directory overflow")?;
        let mut relocations = Vec::new();
        let mut cursor = directory.rva;
        let mut blocks = 0usize;
        while cursor < end {
            ensure!(
                blocks < MAX_RELOC_BLOCKS,
                "base relocation directory has too many blocks"
            );
            let header = self
                .rva_bytes(cursor, 8)
                .with_context(|| format!("relocation block {cursor:#x} not backed by file data"))?;
            let page_rva = u32::from_le_bytes(header[0..4].try_into().unwrap());
            let block_size = u32::from_le_bytes(header[4..8].try_into().unwrap());
            ensure!(
                block_size >= 8 && block_size % 4 == 0,
                "invalid relocation block size"
            );
            let block_end = cursor
                .checked_add(block_size)
                .context("relocation block overflow")?;
            ensure!(block_end <= end, "relocation block exceeds directory");
            let entry_count = (block_size - 8) / 4;
            for entry_index in 0..entry_count {
                let entry_rva = cursor + 8 + entry_index * 4;
                let entry = read_u16(
                    self.bytes,
                    self.rva_to_offset(entry_rva).with_context(|| {
                        format!("relocation entry {entry_rva:#x} not backed by file data")
                    })?,
                )?;
                let kind = RelocationKind::from_nibble(entry >> 12);
                let offset = u32::from(entry & 0x0fff);
                let rva = page_rva
                    .checked_add(offset)
                    .context("relocation target RVA overflow")?;
                if !matches!(kind, RelocationKind::Absolute) {
                    ensure!(
                        u64::from(rva) < u64::from(self.info.size_of_image),
                        "relocation target {rva:#x} outside image"
                    );
                    relocations.push(Relocation { rva, kind });
                }
            }
            cursor = block_end;
            blocks += 1;
        }
        Ok(relocations)
    }

    fn parse_tls(&self) -> Result<Option<TlsInfo>> {
        let directory = self.directory(DIR_TLS);
        if !directory.present() {
            return Ok(None);
        }
        let raw = self.rva_bytes(directory.rva, 40).with_context(|| {
            format!(
                "TLS directory RVA {:#x} not backed by file data",
                directory.rva
            )
        })?;
        Ok(Some(TlsInfo {
            directory,
            start_address_of_raw_data: u64::from_le_bytes(raw[0..8].try_into().unwrap()),
            end_address_of_raw_data: u64::from_le_bytes(raw[8..16].try_into().unwrap()),
            address_of_index: u64::from_le_bytes(raw[16..24].try_into().unwrap()),
            address_of_callbacks: u64::from_le_bytes(raw[24..32].try_into().unwrap()),
            size_of_zero_fill: u32::from_le_bytes(raw[32..36].try_into().unwrap()),
            characteristics: u32::from_le_bytes(raw[36..40].try_into().unwrap()),
        }))
    }
}

fn read_u16(bytes: &[u8], offset: usize) -> Result<u16> {
    let slice = bytes
        .get(offset..offset + 2)
        .with_context(|| format!("read u16 at {offset:#x} out of bounds"))?;
    Ok(u16::from_le_bytes(slice.try_into().unwrap()))
}

fn read_u32(bytes: &[u8], offset: usize) -> Result<u32> {
    let slice = bytes
        .get(offset..offset + 4)
        .with_context(|| format!("read u32 at {offset:#x} out of bounds"))?;
    Ok(u32::from_le_bytes(slice.try_into().unwrap()))
}

fn read_u64(bytes: &[u8], offset: usize) -> Result<u64> {
    let slice = bytes
        .get(offset..offset + 8)
        .with_context(|| format!("read u64 at {offset:#x} out of bounds"))?;
    Ok(u64::from_le_bytes(slice.try_into().unwrap()))
}
