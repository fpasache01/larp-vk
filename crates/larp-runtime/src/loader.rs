//! Linux PE64 loader: maps a PE32+ image with `mmap`, applies base relocations, resolves
//! imports to Win64 ABI host thunks, and sets page protections.

#[cfg(not(target_os = "linux"))]
compile_error!("larp-runtime's PE loader currently supports Linux only");

use crate::host::{self, HostRegistry};
use crate::pe::{PeImage, PeInfo, RelocationKind};
use crate::tls::{self, TlsReport, TlsState};
use crate::win64::{call_entry_win64, dispatch_address};
use anyhow::{Context, Result, bail, ensure};
use std::sync::Arc;

const MAP_FIXED_NOREPLACE: libc::c_int = 0x10_0000;

/// How to map the image. Default tries `ImageBase`, then falls back to relocating anywhere.
#[derive(Debug, Clone, Copy)]
pub struct LoadOptions {
    /// Require the image at this page-aligned address and apply relocations relative to it.
    pub base: Option<u64>,
    /// Maximum recorded host calls retained for inspection.
    pub max_records: usize,
}

impl Default for LoadOptions {
    fn default() -> Self {
        Self {
            base: None,
            max_records: 4096,
        }
    }
}

impl LoadOptions {
    pub fn with_base(base: u64) -> Self {
        Self {
            base: Some(base),
            ..Self::default()
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct RelocationReport {
    pub applied: usize,
    /// Actual mapping base minus the image's preferred `ImageBase`.
    pub delta: u64,
}

#[derive(Debug, Clone)]
pub struct ResolvedImport {
    pub module: String,
    pub name: Option<String>,
    pub ordinal: Option<u16>,
    pub iat_rva: u32,
    pub iat_va: u64,
    pub thunk_index: u32,
    pub thunk_va: u64,
    pub registered: bool,
}

impl ResolvedImport {
    pub fn key(&self) -> String {
        match (&self.name, self.ordinal) {
            (Some(name), _) => format!("{}!{name}", self.module),
            (None, Some(ordinal)) => format!("{}!#{ordinal}", self.module),
            (None, None) => format!("{}!#?", self.module),
        }
    }
}

struct Mapping {
    ptr: *mut u8,
    len: usize,
}

impl Mapping {
    fn map_anon(len: usize, at: Option<u64>) -> Result<Self> {
        ensure!(len > 0, "cannot map zero-length region");
        let addr = at
            .map(|a| a as *mut libc::c_void)
            .unwrap_or(std::ptr::null_mut());
        let mut flags = libc::MAP_PRIVATE | libc::MAP_ANONYMOUS;
        if at.is_some() {
            flags |= MAP_FIXED_NOREPLACE;
        }
        // SAFETY: anonymous private mapping with valid length; address is only a hint or a
        // NOREPLACE target so existing mappings are never overwritten.
        let ptr =
            unsafe { libc::mmap(addr, len, libc::PROT_READ | libc::PROT_WRITE, flags, -1, 0) };
        if ptr == libc::MAP_FAILED {
            return Err(std::io::Error::last_os_error())
                .with_context(|| format!("mmap {len} bytes at hint {at:?}"));
        }
        Ok(Self {
            ptr: ptr.cast::<u8>(),
            len,
        })
    }

    fn base(&self) -> u64 {
        self.ptr as u64
    }

    fn protect(&self, offset: usize, len: usize, prot: i32) -> Result<()> {
        ensure!(offset + len <= self.len, "mprotect range outside mapping");
        // SAFETY: range is contained in this live mapping.
        let rc = unsafe { libc::mprotect(self.ptr.add(offset).cast::<libc::c_void>(), len, prot) };
        if rc != 0 {
            return Err(std::io::Error::last_os_error())
                .with_context(|| format!("mprotect offset {offset:#x} len {len:#x} prot {prot}"));
        }
        Ok(())
    }
}

impl Drop for Mapping {
    fn drop(&mut self) {
        // SAFETY: the mapping is owned by this value and unmapped once.
        unsafe {
            libc::munmap(self.ptr.cast::<libc::c_void>(), self.len);
        }
    }
}

/// A mapped PE32+ image with imports wired to host thunks.
pub struct LoadedImage {
    image: Mapping,
    thunk_arena: Option<Mapping>,
    auth: Arc<host::HostContext>,
    pub info: PeInfo,
    pub imports: Vec<ResolvedImport>,
    pub relocations: RelocationReport,
    tls: Option<TlsState>,
}

impl LoadedImage {
    pub fn load(bytes: &[u8], registry: &HostRegistry) -> Result<Self> {
        Self::load_with_options(bytes, registry, LoadOptions::default())
    }

    pub fn load_with_options(
        bytes: &[u8],
        registry: &HostRegistry,
        options: LoadOptions,
    ) -> Result<Self> {
        let parsed = PeImage::parse(bytes)?;
        let info = parsed.info.clone();
        let page = page_size();
        let image_size = align_up(u64::from(info.size_of_image), page as u64)?
            .try_into()
            .context("image size overflow")?;

        for section in &info.sections {
            if section.size_of_raw_data == 0 {
                continue;
            }
            let file_end = u64::from(section.pointer_to_raw_data)
                .checked_add(u64::from(section.size_of_raw_data))
                .context("section file range overflow")?;
            ensure!(
                file_end <= bytes.len() as u64,
                "section {:?} raw data exceeds file",
                section.name
            );
            let virtual_end = u64::from(section.virtual_address)
                .checked_add(u64::from(section.size_of_raw_data))
                .context("section virtual range overflow")?;
            ensure!(
                virtual_end <= u64::from(info.size_of_image),
                "section {:?} raw data exceeds SizeOfImage",
                section.name
            );
        }

        let image = match options.base {
            Some(addr) => {
                ensure!(
                    addr % page as u64 == 0,
                    "base override must be page-aligned"
                );
                Mapping::map_anon(image_size, Some(addr))
                    .with_context(|| format!("map image at requested base {addr:#x}"))?
            }
            None => {
                let preferred = info.image_base;
                if preferred % page as u64 == 0 {
                    match Mapping::map_anon(image_size, Some(preferred)) {
                        Ok(mapping) => mapping,
                        Err(_) => Mapping::map_anon(image_size, None)
                            .context("map image after preferred base was unavailable")?,
                    }
                } else {
                    Mapping::map_anon(image_size, None).context("map image")?
                }
            }
        };
        let base = image.base();

        // Copy headers and section raw data into the zero-filled image mapping.
        let header_len = (info.size_of_headers as usize).min(bytes.len());
        // SAFETY: mapping is at least image_size >= size_of_headers bytes and writable.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), image.ptr, header_len);
        }
        for section in &info.sections {
            if section.size_of_raw_data == 0 {
                continue;
            }
            let src = section.pointer_to_raw_data as usize;
            let dst = section.virtual_address as usize;
            let len = section.size_of_raw_data as usize;
            // SAFETY: source and destination ranges were bounds-checked above.
            unsafe {
                std::ptr::copy_nonoverlapping(bytes.as_ptr().add(src), image.ptr.add(dst), len);
            }
        }

        // Apply base relocations.
        let delta = base.wrapping_sub(info.image_base);
        let mut applied = 0usize;
        if delta != 0 {
            for relocation in &info.relocations {
                let rva = relocation.rva as usize;
                match relocation.kind {
                    RelocationKind::Dir64 => {
                        ensure!(rva + 8 <= image_size, "DIR64 relocation outside image");
                        // SAFETY: rva range is checked and the mapping is writable.
                        let slot = unsafe { image.ptr.add(rva).cast::<u64>() };
                        // SAFETY: aligned read/write within mapping.
                        let value = unsafe { slot.read_unaligned() };
                        // SAFETY: write back relocated pointer value.
                        unsafe { slot.write_unaligned(value.wrapping_add(delta)) };
                        applied += 1;
                    }
                    RelocationKind::HighLow => {
                        ensure!(rva + 4 <= image_size, "HIGHLOW relocation outside image");
                        // SAFETY: rva range is checked and the mapping is writable.
                        let slot = unsafe { image.ptr.add(rva).cast::<u32>() };
                        let value = unsafe { slot.read_unaligned() };
                        unsafe { slot.write_unaligned(value.wrapping_add(delta as u32)) };
                        applied += 1;
                    }
                    RelocationKind::Absolute => {}
                    RelocationKind::Unsupported(kind) => {
                        bail!("unsupported base relocation type {kind} at RVA {rva:#x}");
                    }
                }
            }
        }

        // Build one executable stub per imported function:
        //   mov r10d, index      (caller-saved; preserves Win64 callee-saved RDI/RSI)
        //   mov r11, dispatch    (caller-saved absolute target)
        //   jmp r11
        let imports = &info.imports;
        let stub_size = 32usize;
        let thunk_arena = if imports.is_empty() {
            None
        } else {
            let arena_len = align_up((imports.len() * stub_size) as u64, page as u64)? as usize;
            Some(Mapping::map_anon(arena_len, None).context("map import thunk arena")?)
        };
        let thunk_base = thunk_arena.as_ref().map(|m| m.base()).unwrap_or(0);
        let dispatch = dispatch_address();
        if !imports.is_empty() {
            ensure!(
                dispatch != 0,
                "Win64 ABI dispatch bridge unavailable on this host"
            );
        }
        let mut resolved = Vec::with_capacity(imports.len());
        let mut context_entries = Vec::with_capacity(imports.len());
        for (index, import) in imports.iter().enumerate() {
            let thunk_index = index as u32;
            let handler =
                registry.handler_for(&import.module, import.name.as_deref(), import.ordinal);
            let registered = handler.is_some();
            context_entries.push((
                match (&import.name, import.ordinal) {
                    (Some(name), _) => format!("{}!{name}", import.module),
                    (None, Some(ordinal)) => format!("{}!#{ordinal}", import.module),
                    (None, None) => format!("{}!#?", import.module),
                },
                handler,
            ));
            let thunk_va = thunk_base + (index * stub_size) as u64;
            let mut stub = [0x90u8; 32];
            stub[0] = 0x41; // mov r10d, imm32
            stub[1] = 0xBA;
            stub[2..6].copy_from_slice(&thunk_index.to_le_bytes());
            stub[6] = 0x49; // mov r11, imm64
            stub[7] = 0xBB;
            stub[8..16].copy_from_slice(&dispatch.to_le_bytes());
            stub[16] = 0x41; // jmp r11
            stub[17] = 0xFF;
            stub[18] = 0xE3;
            let arena = thunk_arena.as_ref().unwrap();
            // SAFETY: arena was sized for imports.len() * 32 bytes and is writable.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    stub.as_ptr(),
                    arena.ptr.add(index * stub_size),
                    stub.len(),
                );
            }
            ensure!(
                u64::from(import.iat_rva) + 8 <= u64::from(info.size_of_image),
                "import IAT RVA {:#x} outside image",
                import.iat_rva
            );
            let iat_va = base + u64::from(import.iat_rva);
            // SAFETY: IAT slot lies inside the mapped writable image.
            unsafe {
                (iat_va as *mut u64).write_unaligned(thunk_va);
            }
            resolved.push(ResolvedImport {
                module: import.module.clone(),
                name: import.name.clone(),
                ordinal: import.ordinal,
                iat_rva: import.iat_rva,
                iat_va,
                thunk_index,
                thunk_va,
                registered,
            });
        }

        if let Some(arena) = &thunk_arena {
            // Publish stubs read+execute only after writing all of them.
            arena.protect(0, arena.len, libc::PROT_READ | libc::PROT_EXEC)?;
        }

        // Apply final per-page protections based on section flags.
        let writable_runs = apply_protections(&image, &info, page)?;
        crate::hle_core::register_image_writable_runs(
            image.base(),
            image.len as u64,
            writable_runs,
        );

        let context = host::build_context(context_entries, options.max_records, registry.clone());
        host::set_active(context.clone());

        Ok(Self {
            image,
            thunk_arena,
            auth: context,
            info,
            imports: resolved,
            relocations: RelocationReport { applied, delta },
            tls: None,
        })
    }

    /// Initialize this image's TLS block and run its TLS callbacks for process attach.
    ///
    /// `teb_base` must point to a writable Windows TEB buffer whose `GS:[0x58]` is used by the
    /// image. Must be called after `GS` points at the TEB and before the entry point.
    pub fn setup_tls(&mut self, teb_base: u64) -> Result<Option<TlsReport>> {
        let Some(info) = self.info.tls.clone() else {
            return Ok(None);
        };
        let preferred_base = self.info.image_base;
        let base = self.base();
        let mapped_size = self.image.len;
        // SAFETY: the image is mapped and host thunks are active; TEB is caller-owned and writable.
        let (state, report) = unsafe {
            tls::initialize(base, preferred_base, mapped_size, &info, teb_base)
                .context("initialize image TLS")?
        };
        self.tls = Some(state);
        Ok(Some(report))
    }

    pub fn base(&self) -> u64 {
        self.image.base()
    }

    pub fn mapped_size(&self) -> usize {
        self.image.len
    }

    pub fn entry_point(&self) -> Option<u64> {
        (self.info.entry_point_rva != 0).then(|| self.base() + u64::from(self.info.entry_point_rva))
    }

    pub fn imports(&self) -> &[ResolvedImport] {
        &self.imports
    }

    pub fn records(&self) -> Vec<host::HostCallRecord> {
        self.auth.records()
    }

    pub fn total_calls(&self) -> u64 {
        self.auth.total_calls()
    }

    /// Execute the image's entry point using the Windows x64 ABI.
    ///
    /// # Safety
    /// Runs arbitrary code from the mapped image. The image size, relocations, and host thunks
    /// are valid, but the entry point may still fault on unimplemented host services.
    pub unsafe fn call_entry(&self) -> Result<u64> {
        let entry = self
            .entry_point()
            .context("image has no entry point (AddressOfEntryPoint is zero)")?;
        // SAFETY: entry lies within the mapped executable image; caller accepts risk.
        Ok(unsafe { call_entry_win64(entry) })
    }
}

impl Drop for LoadedImage {
    fn drop(&mut self) {
        crate::hle_core::unregister_image_writable_runs(self.base());
        host::clear_active(&self.auth);
        let _ = &self.thunk_arena;
    }
}

fn page_size() -> usize {
    // SAFETY: sysconf(_SC_PAGESIZE) has no preconditions.
    let size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    if size > 0 { size as usize } else { 4096 }
}

fn align_up(value: u64, alignment: u64) -> Result<u64> {
    ensure!(
        alignment.is_power_of_two(),
        "alignment must be power of two"
    );
    value
        .checked_add(alignment - 1)
        .map(|v| v & !(alignment - 1))
        .context("alignment overflow")
}

fn apply_protections(image: &Mapping, info: &PeInfo, page: usize) -> Result<Vec<(u64, u64)>> {
    let page_count = image.len / page;
    let mut perms = vec![libc::PROT_READ as u8; page_count];
    let header_pages = (info.size_of_headers as usize)
        .div_ceil(page)
        .min(page_count);
    for perm in perms.iter_mut().take(header_pages) {
        *perm = libc::PROT_READ as u8;
    }
    for section in &info.sections {
        let mut flags = libc::PROT_READ;
        if section.writable() {
            flags |= libc::PROT_WRITE;
        }
        if section.executable() {
            flags |= libc::PROT_EXEC;
        }
        let start_rva = (section.virtual_address as usize) / page * page;
        let span = section.virtual_span() as usize;
        let end_rva = align_up(
            (section.virtual_address as usize + span) as u64,
            page as u64,
        )? as usize;
        let start_page = start_rva / page;
        let end_page = end_rva.div_ceil(page).min(page_count);
        for perm in perms.iter_mut().take(end_page).skip(start_page) {
            *perm |= flags as u8;
        }
    }
    let mut writable_runs = Vec::new();
    let mut run_start = 0usize;
    while run_start < page_count {
        let flags = perms[run_start];
        let mut run_end = run_start + 1;
        while run_end < page_count && perms[run_end] == flags {
            run_end += 1;
        }
        image.protect(
            run_start * page,
            (run_end - run_start) * page,
            i32::from(flags),
        )?;
        if flags as i32 & libc::PROT_WRITE != 0 {
            writable_runs.push((
                (run_start * page) as u64,
                ((run_end - run_start) * page) as u64,
            ));
        }
        run_start = run_end;
    }
    Ok(writable_runs)
}
