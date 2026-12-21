//! Minimal platform-neutral host services needed by early PE/CRT startup.
//!
//! These handlers demonstrate the HLE boundary: the loaded image calls Windows x64 imports,
//! the loader routes them through generated thunks, and these Rust functions service them on
//! Linux without Wine/Proton.

use crate::host::{HostRegistry, resolve_dynamic_export};
use crate::win64::call_entry_win64;
use std::collections::HashMap;
use std::sync::atomic::{AtomicI32, AtomicU32, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};

const WINDOWS_EPOCH_OFFSET_SECS: u64 = 11_644_473_600;
const FILE_TIME_TICKS_PER_SEC: u64 = 10_000_000;
const QPC_FREQUENCY: u64 = 10_000_000;
static LAST_ERROR: AtomicU32 = AtomicU32::new(0);
static COMMODE: AtomicI32 = AtomicI32::new(0);
static ARGC: AtomicI32 = AtomicI32::new(0);
static ARGV: AtomicU64 = AtomicU64::new(0);
static NEW_MODE: AtomicI32 = AtomicI32::new(0);
static IMAGE_BASE: AtomicU64 = AtomicU64::new(0);
static NEXT_HANDLE: AtomicU64 = AtomicU64::new(0x1000);

fn next_handle() -> u64 {
    NEXT_HANDLE.fetch_add(4, Ordering::Relaxed)
}

const PAGE_SIZE: u64 = 4096;
const MAX_VIRTUAL_ALLOC: u64 = 0x100_0000_0000; // 1 TiB sanity bound for HLE reservations

struct ModuleTable {
    by_name: HashMap<String, u64>,
    by_handle: HashMap<u64, String>,
    next_handle: u64,
}

impl ModuleTable {
    fn new() -> Self {
        Self {
            by_name: HashMap::new(),
            by_handle: HashMap::new(),
            next_handle: 0x7ff8_0000_0000,
        }
    }

    fn create(&mut self, name: &str) -> u64 {
        if let Some(&handle) = self.by_name.get(name) {
            return handle;
        }
        let handle = self.next_handle;
        self.next_handle = self.next_handle.wrapping_add(0x10_0000);
        self.by_name.insert(name.to_string(), handle);
        self.by_handle.insert(handle, name.to_string());
        handle
    }
}

fn module_table() -> &'static Mutex<ModuleTable> {
    static MODULES: OnceLock<Mutex<ModuleTable>> = OnceLock::new();
    MODULES.get_or_init(|| Mutex::new(ModuleTable::new()))
}

fn normalize_module_name(name: &str) -> String {
    let trimmed = name.trim();
    let base = trimmed.rsplit(['\\', '/']).next().unwrap_or(trimmed);
    let mut normalized = base.to_ascii_lowercase();
    if !normalized.is_empty() && !normalized.contains('.') {
        normalized.push_str(".dll");
    }
    normalized
}

fn is_always_loaded_module(name: &str) -> bool {
    name.starts_with("api-ms-win-")
        || name.starts_with("ext-ms-win-")
        || matches!(
            name,
            "ntdll.dll"
                | "kernel32.dll"
                | "kernelbase.dll"
                | "advapi32.dll"
                | "ucrtbase.dll"
                | "vcruntime140.dll"
                | "vcruntime140_1.dll"
                | "bcrypt.dll"
                | "user32.dll"
                | "gdi32.dll"
                | "d3d12_xs.dll"
                | "xmem.dll"
                | "xapu.dll"
                | "xg_xs.dll"
                | "chad.dll"
                | "gameinput.dll"
                | "xboxbvhbuilder.dll"
                | "amd_fidelityfx_loader_xbox.dll"
        )
}

const FAKE_COM_VTABLE_SLOTS: usize = 64;

/// Build (once) a synthetic COM object for `xgameruntime.dll!QueryApiImpl`.
///
/// The returned interface has a vtable whose slots dispatch to registered
/// `xgameruntime.dll!QueryApiImpl#methodN` handlers, so calls such as Release (slot 2) and
/// interface methods can be observed and implemented incrementally.
fn query_api_impl_object() -> u64 {
    static OBJECT: OnceLock<u64> = OnceLock::new();
    *OBJECT.get_or_init(|| {
        let mut vtable = vec![0u64; FAKE_COM_VTABLE_SLOTS].into_boxed_slice();
        for (index, slot) in vtable.iter_mut().enumerate() {
            let name = format!("QueryApiImpl#method{index}");
            *slot = resolve_dynamic_export("xgameruntime.dll", &name).unwrap_or(0);
        }
        let vtable = Box::leak(vtable);
        let vtable_ptr = vtable.as_ptr() as u64;
        let object: &'static mut u64 = Box::leak(Box::new(vtable_ptr));
        object as *mut u64 as u64
    })
}

fn load_module_handle(name: &str) -> Option<u64> {
    let normalized = normalize_module_name(name);
    if normalized.is_empty() {
        return None;
    }
    Some(
        module_table()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .create(&normalized),
    )
}

fn module_handle_for_get(name: &str) -> Option<u64> {
    let normalized = normalize_module_name(name);
    if normalized.is_empty() {
        return None;
    }
    let mut table = module_table()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if let Some(&handle) = table.by_name.get(&normalized) {
        return Some(handle);
    }
    if is_always_loaded_module(&normalized) {
        return Some(table.create(&normalized));
    }
    None
}

fn module_name_for_handle(handle: u64) -> Option<String> {
    if handle == 0 {
        return None;
    }
    if handle == IMAGE_BASE.load(Ordering::Relaxed) {
        return Some("<main>".into());
    }
    module_table()
        .lock()
        .ok()
        .and_then(|table| table.by_handle.get(&handle).cloned())
}

fn read_wide_string(address: u64) -> Option<String> {
    if address == 0 {
        return None;
    }
    let mut units = Vec::new();
    for index in 0..32_768usize {
        // SAFETY: caller supplies a NUL-terminated UTF-16 string pointer.
        let unit = unsafe { (address as *const u16).add(index).read_unaligned() };
        if unit == 0 {
            return Some(String::from_utf16_lossy(&units));
        }
        units.push(unit);
    }
    None
}

fn read_c_string(address: u64) -> Option<String> {
    if address == 0 {
        return None;
    }
    let mut bytes = Vec::new();
    for index in 0..65_536usize {
        // SAFETY: caller supplies a NUL-terminated ANSI string pointer.
        let byte = unsafe { (address as *const u8).add(index).read_unaligned() };
        if byte == 0 {
            return Some(String::from_utf8_lossy(&bytes).into_owned());
        }
        bytes.push(byte);
    }
    None
}

fn hle_strcmp(left: u64, right: u64) -> u64 {
    if left == 0 || right == 0 {
        return 0;
    }
    for index in 0..1_000_000usize {
        // SAFETY: caller passes NUL-terminated C strings.
        let (a, b) = unsafe {
            (
                (left as *const u8).add(index).read_unaligned(),
                (right as *const u8).add(index).read_unaligned(),
            )
        };
        if a != b {
            return i32::from(a).wrapping_sub(i32::from(b)) as u32 as u64;
        }
        if a == 0 {
            return 0;
        }
    }
    0
}

fn hle_strnicmp(left: u64, right: u64, count: usize) -> u64 {
    if left == 0 || right == 0 {
        return 0;
    }
    for index in 0..count {
        // SAFETY: caller passes buffers of at least `count` bytes or NUL-terminated strings.
        let (a, b) = unsafe {
            (
                (left as *const u8).add(index).read_unaligned(),
                (right as *const u8).add(index).read_unaligned(),
            )
        };
        let (la, lb) = (a.to_ascii_lowercase(), b.to_ascii_lowercase());
        if la != lb {
            return i32::from(la).wrapping_sub(i32::from(lb)) as u32 as u64;
        }
        if a == 0 {
            return 0;
        }
    }
    0
}

fn hle_strchr(address: u64, needle: u64, find_last: bool) -> u64 {
    if address == 0 {
        return 0;
    }
    let target = needle as u8;
    let mut result = 0u64;
    for index in 0..1_000_000usize {
        // SAFETY: caller passes a NUL-terminated C string.
        let byte = unsafe { (address as *const u8).add(index).read_unaligned() };
        if byte == target {
            result = address + index as u64;
            if !find_last {
                return result;
            }
        }
        if byte == 0 {
            break;
        }
    }
    result
}

fn hle_wcsrchr(address: u64, needle: u64) -> u64 {
    if address == 0 {
        return 0;
    }
    let target = needle as u16;
    let mut result = 0u64;
    for index in 0..1_000_000usize {
        // SAFETY: caller passes a NUL-terminated UTF-16 string.
        let unit = unsafe { (address as *const u16).add(index).read_unaligned() };
        if unit == target {
            result = address + (index as u64) * 2;
        }
        if unit == 0 {
            break;
        }
    }
    result
}

fn hle_strstr(haystack: u64, needle: u64) -> u64 {
    if haystack == 0 || needle == 0 {
        return 0;
    }
    // SAFETY: caller passes NUL-terminated C strings.
    let needle_len = unsafe {
        let mut len = 0usize;
        while (needle as *const u8).add(len).read_unaligned() != 0 {
            len += 1;
        }
        len
    };
    if needle_len == 0 {
        return haystack;
    }
    for index in 0..1_000_000usize {
        let mut matched = true;
        for offset in 0..needle_len {
            // SAFETY: both strings are NUL-terminated; mismatch stops before overrun.
            let (a, b) = unsafe {
                (
                    (haystack as *const u8).add(index + offset).read_unaligned(),
                    (needle as *const u8).add(offset).read_unaligned(),
                )
            };
            if a != b {
                matched = false;
                break;
            }
            if a == 0 {
                break;
            }
        }
        if matched {
            return haystack + index as u64;
        }
        // SAFETY: haystack is NUL-terminated.
        if unsafe { (haystack as *const u8).add(index).read_unaligned() } == 0 {
            break;
        }
    }
    0
}

fn hle_memcmp(left: u64, right: u64, count: u64) -> u64 {
    if left == 0 || right == 0 || count == 0 {
        return 0;
    }
    for index in 0..count as usize {
        // SAFETY: caller passes buffers of at least `count` bytes.
        let (a, b) = unsafe {
            (
                (left as *const u8).add(index).read_unaligned(),
                (right as *const u8).add(index).read_unaligned(),
            )
        };
        if a != b {
            return i32::from(a).wrapping_sub(i32::from(b)) as u32 as u64;
        }
    }
    0
}

fn hle_memchr(address: u64, needle: u64, count: u64) -> u64 {
    if address == 0 {
        return 0;
    }
    let target = needle as u8;
    for index in 0..count as usize {
        // SAFETY: caller passes a buffer of at least `count` bytes.
        let byte = unsafe { (address as *const u8).add(index).read_unaligned() };
        if byte == target {
            return address + index as u64;
        }
    }
    0
}

fn virtual_allocations() -> &'static Mutex<HashMap<u64, u64>> {
    static ALLOCS: OnceLock<Mutex<HashMap<u64, u64>>> = OnceLock::new();
    ALLOCS.get_or_init(|| Mutex::new(HashMap::new()))
}

fn virtual_protect(fl_protect: u32) -> i32 {
    match fl_protect & 0xff {
        0x01 => libc::PROT_NONE,
        0x02 => libc::PROT_READ,
        0x04 | 0x08 => libc::PROT_READ | libc::PROT_WRITE,
        0x10 => libc::PROT_EXEC,
        0x20 => libc::PROT_READ | libc::PROT_EXEC,
        0x40 | 0x80 => libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC,
        // Xbox-specific protection bit combinations (e.g. 0x21) fall back to RW.
        _ => libc::PROT_READ | libc::PROT_WRITE,
    }
}

/// Reserve/commit a range with `mmap`, tracking the reservation for later free.
fn hle_virtual_alloc(address: u64, size: u64, alloc_type: u32, protect: u32) -> u64 {
    if size == 0 || size > MAX_VIRTUAL_ALLOC {
        return 0;
    }
    let len = match size.checked_add(PAGE_SIZE - 1) {
        Some(v) => v & !(PAGE_SIZE - 1),
        None => return 0,
    };
    // Committing a sub-range of an existing reservation is a no-op because HLE reservations are
    // mapped read/write from the start.
    if address != 0 {
        if let Ok(allocs) = virtual_allocations().lock() {
            for (&base, &reserved) in allocs.iter() {
                if address >= base && address < base.saturating_add(reserved) {
                    return address;
                }
            }
        }
    }
    let ptr = if address != 0 {
        if address % PAGE_SIZE != 0 {
            return 0;
        }
        // SAFETY: fixed-address anonymous mapping with NOREPLACE never overwrites existing maps.
        unsafe {
            libc::mmap(
                address as *mut libc::c_void,
                len as usize,
                virtual_protect(protect),
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE | 0x10_0000, // MAP_FIXED_NOREPLACE
                -1,
                0,
            )
        }
    } else {
        // SAFETY: anonymous private mapping; pages are materialized lazily on first touch.
        unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len as usize,
                virtual_protect(protect),
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE,
                -1,
                0,
            )
        }
    };
    if ptr == libc::MAP_FAILED {
        return 0;
    }
    let base = ptr as u64;
    if let Ok(mut allocs) = virtual_allocations().lock() {
        // Only reserve-only and reserve|commit calls create a tracked reservation; if the caller
        // passed MEM_COMMIT without an existing reservation treat it as a fresh mapping too.
        let _ = alloc_type;
        allocs.insert(base, len);
    }
    base
}

fn hle_virtual_free(address: u64) -> u64 {
    if address == 0 {
        return 0;
    }
    let tracked = virtual_allocations()
        .lock()
        .ok()
        .and_then(|mut allocs| allocs.remove(&address));
    let Some(len) = tracked else {
        return 0;
    };
    // SAFETY: address/len came from our own tracked anonymous mapping.
    let rc = unsafe { libc::munmap(address as *mut libc::c_void, len as usize) };
    if rc == 0 { 1 } else { 0 }
}

fn register_crt_memory(registry: &mut HostRegistry, module: &str) {
    registry.register(module, "memset", |call| {
        if call.rcx != 0 && call.r8 != 0 {
            // SAFETY: Windows caller passes destination, byte value, and byte count.
            unsafe {
                std::ptr::write_bytes(call.rcx as *mut u8, call.rdx as u8, call.r8 as usize);
            }
        }
        call.rcx
    });
    registry.register(module, "memcpy", |call| {
        if call.rcx != 0 && call.rdx != 0 && call.r8 != 0 {
            // SAFETY: Windows caller passes non-overlapping buffers of `count` bytes.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    call.rdx as *const u8,
                    call.rcx as *mut u8,
                    call.r8 as usize,
                );
            }
        }
        call.rcx
    });
    registry.register(module, "memmove", |call| {
        if call.rcx != 0 && call.rdx != 0 && call.r8 != 0 {
            // SAFETY: Windows caller passes buffers of `count` bytes (may overlap for memmove).
            unsafe {
                std::ptr::copy(call.rdx as *const u8, call.rcx as *mut u8, call.r8 as usize);
            }
        }
        call.rcx
    });
    registry.register(module, "strlen", |call| {
        if call.rcx == 0 {
            return 0;
        }
        let mut len = 0usize;
        // SAFETY: caller passes a NUL-terminated C string.
        while unsafe { *(call.rcx as *const u8).add(len) } != 0 {
            len += 1;
        }
        len as u64
    });
    registry.register(module, "strcmp", |call| hle_strcmp(call.rcx, call.rdx));
    registry.register(module, "_stricmp", |call| {
        hle_strnicmp(call.rcx, call.rdx, usize::MAX)
    });
    registry.register(module, "_strnicmp", |call| {
        hle_strnicmp(call.rcx, call.rdx, call.r8 as usize)
    });
    registry.register(module, "strchr", |call| {
        hle_strchr(call.rcx, call.rdx, false)
    });
    registry.register(module, "strrchr", |call| {
        hle_strchr(call.rcx, call.rdx, true)
    });
    registry.register(module, "wcsrchr", |call| hle_wcsrchr(call.rcx, call.rdx));
    registry.register(module, "strstr", |call| hle_strstr(call.rcx, call.rdx));
    registry.register(module, "memcmp", |call| {
        hle_memcmp(call.rcx, call.rdx, call.r8)
    });
    registry.register(module, "memchr", |call| {
        hle_memchr(call.rcx, call.rdx, call.r8)
    });
}

/// Inform core services of the mapped image base used for module handles.
pub fn set_image_base(base: u64) {
    IMAGE_BASE.store(base, Ordering::Relaxed);
    if base != 0 {
        module_table()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .by_handle
            .insert(base, "<main>".into());
    }
}

fn write_u64(address: u64, value: u64) {
    if address != 0 {
        // SAFETY: the Windows caller supplied a writable out-pointer argument.
        unsafe { (address as *mut u64).write_unaligned(value) };
    }
}

fn ensure_argv() -> u64 {
    let existing = ARGV.load(Ordering::Relaxed);
    if existing != 0 {
        return existing;
    }
    let exe = command_line_ansi();
    let leaked = Box::leak(vec![exe, 0u64].into_boxed_slice());
    let pointer = leaked.as_ptr() as u64;
    ARGV.store(pointer, Ordering::Relaxed);
    ARGC.store(1, Ordering::Relaxed);
    pointer
}

fn command_line_ansi() -> u64 {
    static POINTER: OnceLock<u64> = OnceLock::new();
    *POINTER.get_or_init(|| {
        // SAFETY: string literal has no interior NUL; ownership is intentionally leaked.
        unsafe { libc::strdup(c"app.exe".as_ptr()).cast::<libc::c_char>() as u64 }
    })
}

fn command_line_wide() -> u64 {
    static POINTER: OnceLock<u64> = OnceLock::new();
    *POINTER.get_or_init(|| {
        let mut wide: Vec<u16> = "app.exe".encode_utf16().collect();
        wide.push(0);
        let boxed = wide.into_boxed_slice();
        Box::leak(boxed).as_ptr() as u64
    })
}

fn write_module_file_name_a(buffer: u64, capacity: u32) -> u64 {
    const NAME: &[u8] = b"app.exe\0";
    if buffer == 0 || capacity == 0 {
        return 0;
    }
    let copy = (NAME.len() - 1).min(capacity as usize - 1);
    // SAFETY: caller supplies a writable buffer of at least `capacity` bytes.
    unsafe {
        std::ptr::copy_nonoverlapping(NAME.as_ptr(), buffer as *mut u8, copy);
        (buffer as *mut u8).add(copy).write(0);
    }
    copy as u64
}

fn write_module_file_name_w(buffer: u64, capacity: u32) -> u64 {
    let wide: Vec<u16> = "app.exe".encode_utf16().collect();
    if buffer == 0 || capacity == 0 {
        return 0;
    }
    let copy = wide.len().min(capacity as usize - 1);
    // SAFETY: caller supplies a writable UTF-16 buffer of `capacity` elements.
    unsafe {
        let dst = buffer as *mut u16;
        for (index, unit) in wide.iter().take(copy).enumerate() {
            dst.add(index).write_unaligned(*unit);
        }
        dst.add(copy).write_unaligned(0);
    }
    copy as u64
}

fn startup_info_w(address: u64) -> u64 {
    // STARTUPINFOW is 104 bytes on x64; zeroed fields with cb = sizeof(STARTUPINFOW).
    if address != 0 {
        // SAFETY: caller supplies a writable STARTUPINFOW buffer.
        unsafe {
            std::ptr::write_bytes(address as *mut u8, 0, 104);
            (address as *mut u32).write_unaligned(104);
        }
    }
    0
}

fn unix_filetime() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| {
            (d.as_secs().saturating_add(WINDOWS_EPOCH_OFFSET_SECS))
                .saturating_mul(FILE_TIME_TICKS_PER_SEC)
                + u64::from(d.subsec_nanos()) / 100
        })
        .unwrap_or(0)
}

/// Convert a Windows FILETIME (100 ns ticks since 1601) into a SYSTEMTIME (UTC).
fn filetime_to_systemtime(filetime: u64) -> [u16; 8] {
    let secs_since_1601 = (filetime / FILE_TIME_TICKS_PER_SEC) as i64;
    let secs = secs_since_1601 - WINDOWS_EPOCH_OFFSET_SECS as i64;
    let mut tm: libc::tm = unsafe { std::mem::zeroed() };
    // SAFETY: gmtime_r writes into the provided tm and does not retain the pointer.
    let ok = unsafe { !libc::gmtime_r(&secs as *const i64, &mut tm).is_null() };
    if !ok {
        return [0; 8];
    }
    let millis = ((filetime % FILE_TIME_TICKS_PER_SEC) / 10_000) as u16;
    [
        (tm.tm_year + 1900).clamp(0, u16::MAX as i32) as u16,
        (tm.tm_mon + 1).clamp(0, 12) as u16,
        tm.tm_wday.clamp(0, 6) as u16,
        tm.tm_mday.clamp(0, 31) as u16,
        tm.tm_hour.clamp(0, 23) as u16,
        tm.tm_min.clamp(0, 59) as u16,
        tm.tm_sec.clamp(0, 60) as u16,
        millis,
    ]
}

fn write_systemtime(address: u64, fields: [u16; 8]) {
    if address == 0 {
        return;
    }
    // SAFETY: caller supplies a writable 16-byte SYSTEMTIME buffer.
    unsafe {
        let dst = address as *mut u16;
        for (index, value) in fields.iter().enumerate() {
            dst.add(index).write_unaligned(*value);
        }
    }
}

fn get_logical_processor_information(buffer: u64, returned_length: u64) -> u64 {
    // One RelationProcessorCore entry (32 bytes on x64) describing a single logical CPU.
    const ENTRY_SIZE: u32 = 32;
    if returned_length == 0 {
        LAST_ERROR.store(87, Ordering::Relaxed); // ERROR_INVALID_PARAMETER
        return 0;
    }
    // SAFETY: caller supplies a writable DWORD length pointer.
    let capacity = unsafe { (returned_length as *mut u32).read_unaligned() };
    if buffer == 0 || capacity < ENTRY_SIZE {
        // SAFETY: length pointer was validated above.
        unsafe { (returned_length as *mut u32).write_unaligned(ENTRY_SIZE) };
        LAST_ERROR.store(122, Ordering::Relaxed); // ERROR_INSUFFICIENT_BUFFER
        return 0;
    }
    // SAFETY: caller supplied a buffer of at least 32 bytes.
    unsafe {
        std::ptr::write_bytes(buffer as *mut u8, 0, ENTRY_SIZE as usize);
        // ProcessorMask = 1 (first logical processor); Relationship = RelationProcessorCore (0).
        (buffer as *mut u64).write_unaligned(1);
        (returned_length as *mut u32).write_unaligned(ENTRY_SIZE);
    }
    LAST_ERROR.store(0, Ordering::Relaxed);
    1
}

fn monotonic_counter() -> u64 {
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: valid timespec pointer and clock id.
    let rc = unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts) };
    if rc != 0 {
        return 0;
    }
    let nanos = (ts.tv_sec as u64).saturating_mul(1_000_000_000) + ts.tv_nsec as u64;
    // 100 ns ticks, matching the reported 10 MHz frequency.
    nanos / 100
}

fn current_tid() -> u32 {
    // SAFETY: SYS_gettid has no preconditions.
    let tid = unsafe { libc::syscall(libc::SYS_gettid) };
    if tid > 0 { tid as u32 } else { 0 }
}

/// Register the built-in core host services in `registry`.
pub fn install_core(registry: &mut HostRegistry) {
    registry.register("kernel32.dll", "GetCurrentProcessId", |_| {
        // SAFETY: getpid has no preconditions.
        unsafe { libc::getpid() as u64 }
    });
    registry.register(
        "api-ms-win-core-processthreads-l1-1-0.dll",
        "GetCurrentProcessId",
        |_| {
            // SAFETY: getpid has no preconditions.
            unsafe { libc::getpid() as u64 }
        },
    );
    registry.register(
        "api-ms-win-core-processthreads-l1-1-0.dll",
        "GetCurrentThreadId",
        |_| current_tid() as u64,
    );
    registry.register(
        "api-ms-win-core-sysinfo-l1-1-0.dll",
        "GetSystemTimeAsFileTime",
        |call| {
            write_u64(call.rcx, unix_filetime());
            0
        },
    );
    registry.register(
        "api-ms-win-core-sysinfo-l1-2-0.dll",
        "GetSystemTimePreciseAsFileTime",
        |call| {
            write_u64(call.rcx, unix_filetime());
            0
        },
    );
    registry.register(
        "api-ms-win-core-sysinfo-l1-1-0.dll",
        "GetSystemTime",
        |call| {
            let fields = filetime_to_systemtime(unix_filetime());
            write_systemtime(call.rcx, fields);
            0
        },
    );
    registry.register(
        "api-ms-win-core-sysinfo-l1-1-0.dll",
        "GetLocalTime",
        |call| {
            let fields = filetime_to_systemtime(unix_filetime());
            write_systemtime(call.rcx, fields);
            0
        },
    );
    registry.register(
        "api-ms-win-core-sysinfo-l1-1-0.dll",
        "GetLogicalProcessorInformation",
        |call| get_logical_processor_information(call.rcx, call.rdx),
    );
    registry.register(
        "api-ms-win-core-profile-l1-1-0.dll",
        "QueryPerformanceCounter",
        |call| {
            write_u64(call.rcx, monotonic_counter());
            1
        },
    );
    registry.register(
        "api-ms-win-core-profile-l1-1-0.dll",
        "QueryPerformanceFrequency",
        |call| {
            write_u64(call.rcx, QPC_FREQUENCY);
            1
        },
    );
    registry.register(
        "api-ms-win-core-errorhandling-l1-1-0.dll",
        "GetLastError",
        |_| LAST_ERROR.load(Ordering::Relaxed) as u64,
    );
    registry.register(
        "api-ms-win-core-errorhandling-l1-1-0.dll",
        "SetLastError",
        |call| {
            LAST_ERROR.store(call.rcx as u32, Ordering::Relaxed);
            0
        },
    );
    registry.register("api-ms-win-crt-runtime-l1-1-0.dll", "_initterm_e", |call| {
        let mut cursor = call.rcx;
        let end = call.rdx;
        while cursor < end {
            // SAFETY: the CRT table lies within the loaded image and was bounds-checked by caller.
            let function = unsafe { (cursor as *const u64).read_unaligned() };
            if function != 0 {
                // SAFETY: non-null CRT initializer entries are executable Win64 functions.
                let result = unsafe { call_entry_win64(function) } as i32;
                if result != 0 {
                    return result as u64;
                }
            }
            cursor = cursor.wrapping_add(8);
        }
        0
    });
    registry.register("api-ms-win-crt-runtime-l1-1-0.dll", "_initterm", |call| {
        let mut cursor = call.rcx;
        let end = call.rdx;
        while cursor < end {
            // SAFETY: the CRT table lies within the loaded image and was bounds-checked by caller.
            let function = unsafe { (cursor as *const u64).read_unaligned() };
            if function != 0 {
                // SAFETY: non-null CRT initializer entries are executable Win64 functions.
                let _ = unsafe { call_entry_win64(function) };
            }
            cursor = cursor.wrapping_add(8);
        }
        0
    });
    registry.register("api-ms-win-crt-runtime-l1-1-0.dll", "_set_app_type", |_| 0);
    registry.register(
        "api-ms-win-crt-runtime-l1-1-0.dll",
        "_configthreadlocale",
        |_| 0,
    );
    registry.register("api-ms-win-crt-runtime-l1-1-0.dll", "__p___argc", |_| {
        ensure_argv();
        ARGC.as_ptr() as u64
    });
    registry.register("api-ms-win-crt-runtime-l1-1-0.dll", "__p___argv", |_| {
        ensure_argv();
        ARGV.as_ptr() as u64
    });
    registry.register(
        "api-ms-win-crt-runtime-l1-1-0.dll",
        "_get_initial_narrow_environment",
        |_| {
            static ENV: OnceLock<u64> = OnceLock::new();
            *ENV.get_or_init(|| Box::leak(Box::new([0u64])).as_ptr() as u64)
        },
    );
    registry.register(
        "api-ms-win-crt-runtime-l1-1-0.dll",
        "_get_initial_wide_environment",
        |_| {
            static ENV: OnceLock<u64> = OnceLock::new();
            *ENV.get_or_init(|| Box::leak(Box::new([0u64])).as_ptr() as u64)
        },
    );
    for (module, name) in [
        (
            "api-ms-win-core-psm-appnotify-l1-1-0.dll",
            "RegisterAppStateChangeNotification",
        ),
        (
            "api-ms-win-core-psm-appnotify-l1-1-1.dll",
            "RegisterAppConstrainedChangeNotification",
        ),
    ] {
        registry.register(module, name, |_| 0);
    }
    registry.register(
        "api-ms-win-core-psm-appnotify-l1-1-0.dll",
        "UnregisterAppStateChangeNotification",
        |_| 0,
    );
    registry.register(
        "api-ms-win-core-psm-appnotify-l1-1-1.dll",
        "UnregisterAppConstrainedChangeNotification",
        |_| 0,
    );
    registry.register("api-ms-win-crt-stdio-l1-1-0.dll", "_set_fmode", |_| 0);
    registry.register("api-ms-win-crt-stdio-l1-1-0.dll", "__p__commode", |_| {
        COMMODE.as_ptr() as u64
    });
    registry.register("api-ms-win-crt-heap-l1-1-0.dll", "_set_new_mode", |call| {
        let previous = NEW_MODE.swap(call.rcx as i32, Ordering::Relaxed);
        previous as u64
    });
    registry.register(
        "api-ms-win-core-synch-l1-1-0.dll",
        "InitializeCriticalSectionAndSpinCount",
        |call| {
            // RTL_CRITICAL_SECTION is 40 bytes on x64; zero it as an unlocked critical section.
            if call.rcx != 0 {
                // SAFETY: caller supplied a writable critical-section structure.
                unsafe {
                    std::ptr::write_bytes(call.rcx as *mut u8, 0, 40);
                }
            }
            1 // TRUE
        },
    );
    registry.register(
        "api-ms-win-core-synch-l1-1-0.dll",
        "InitializeSListHead",
        |call| {
            if call.rcx != 0 {
                // SAFETY: caller supplied a writable 16-byte SLIST_HEADER.
                unsafe {
                    std::ptr::write_bytes(call.rcx as *mut u8, 0, 16);
                }
            }
            0
        },
    );
    registry.register(
        "api-ms-win-core-libraryloader-l1-2-0.dll",
        "GetModuleHandleW",
        |call| {
            if call.rcx == 0 {
                return IMAGE_BASE.load(Ordering::Relaxed);
            }
            read_wide_string(call.rcx)
                .and_then(|name| module_handle_for_get(&name))
                .unwrap_or_else(|| {
                    LAST_ERROR.store(126, Ordering::Relaxed); // ERROR_MOD_NOT_FOUND
                    0
                })
        },
    );
    registry.register(
        "api-ms-win-core-libraryloader-l1-2-0.dll",
        "GetModuleHandleA",
        |call| {
            if call.rcx == 0 {
                return IMAGE_BASE.load(Ordering::Relaxed);
            }
            read_c_string(call.rcx)
                .and_then(|name| module_handle_for_get(&name))
                .unwrap_or_else(|| {
                    LAST_ERROR.store(126, Ordering::Relaxed);
                    0
                })
        },
    );
    registry.register(
        "api-ms-win-core-libraryloader-l1-2-0.dll",
        "GetProcAddress",
        |call| {
            let Some(module) = module_name_for_handle(call.rcx) else {
                LAST_ERROR.store(126, Ordering::Relaxed);
                return 0;
            };
            if call.rdx == 0 {
                LAST_ERROR.store(87, Ordering::Relaxed);
                return 0;
            }
            let function = if call.rdx < 0x1_0000 {
                format!("#{}", call.rdx as u16)
            } else {
                let Some(name) = read_c_string(call.rdx) else {
                    LAST_ERROR.store(87, Ordering::Relaxed);
                    return 0;
                };
                name
            };
            match resolve_dynamic_export(&module, &function) {
                Some(address) => {
                    LAST_ERROR.store(0, Ordering::Relaxed);
                    address
                }
                None => {
                    LAST_ERROR.store(127, Ordering::Relaxed); // ERROR_PROC_NOT_FOUND
                    0
                }
            }
        },
    );
    registry.register(
        "api-ms-win-core-libraryloader-l1-2-0.dll",
        "LoadLibraryExW",
        |call| {
            read_wide_string(call.rcx)
                .and_then(|name| load_module_handle(&name))
                .unwrap_or_else(|| {
                    LAST_ERROR.store(126, Ordering::Relaxed);
                    0
                })
        },
    );
    registry.register(
        "api-ms-win-core-libraryloader-l1-2-1.dll",
        "LoadLibraryW",
        |call| {
            read_wide_string(call.rcx)
                .and_then(|name| load_module_handle(&name))
                .unwrap_or_else(|| {
                    LAST_ERROR.store(126, Ordering::Relaxed);
                    0
                })
        },
    );
    registry.register(
        "api-ms-win-core-libraryloader-l1-2-0.dll",
        "LoadLibraryExA",
        |call| {
            read_c_string(call.rcx)
                .and_then(|name| load_module_handle(&name))
                .unwrap_or_else(|| {
                    LAST_ERROR.store(126, Ordering::Relaxed);
                    0
                })
        },
    );
    registry.register(
        "api-ms-win-core-libraryloader-l1-2-0.dll",
        "LoadLibraryA",
        |call| {
            read_c_string(call.rcx)
                .and_then(|name| load_module_handle(&name))
                .unwrap_or_else(|| {
                    LAST_ERROR.store(126, Ordering::Relaxed);
                    0
                })
        },
    );
    registry.register(
        "api-ms-win-core-libraryloader-l1-2-0.dll",
        "FreeLibrary",
        |call| {
            if call.rcx == 0 {
                LAST_ERROR.store(6, Ordering::Relaxed);
                0
            } else {
                1
            }
        },
    );
    registry.register(
        "api-ms-win-core-libraryloader-l1-2-0.dll",
        "GetModuleFileNameA",
        |call| write_module_file_name_a(call.rdx, call.r8 as u32),
    );
    registry.register(
        "api-ms-win-core-libraryloader-l1-2-0.dll",
        "GetModuleFileNameW",
        |call| write_module_file_name_w(call.rdx, call.r8 as u32),
    );
    registry.register(
        "api-ms-win-core-processenvironment-l1-1-0.dll",
        "GetCommandLineA",
        |_| command_line_ansi(),
    );
    registry.register("KERNEL32.dll", "GetCommandLineW", |_| command_line_wide());
    registry.register(
        "api-ms-win-core-processthreads-l1-1-0.dll",
        "GetCurrentProcess",
        |_| u64::MAX,
    );
    registry.register(
        "api-ms-win-core-processthreads-l1-1-0.dll",
        "GetStartupInfoW",
        |call| startup_info_w(call.rcx),
    );
    registry.register(
        "api-ms-win-core-sysinfo-l1-1-0.dll",
        "GetTickCount64",
        |_| monotonic_counter() / 10_000,
    );
    registry.register(
        "api-ms-win-core-debug-l1-1-0.dll",
        "IsDebuggerPresent",
        |_| 0,
    );
    registry.register(
        "api-ms-win-core-debug-l1-1-0.dll",
        "OutputDebugStringA",
        |_| 0,
    );
    registry.register("api-ms-win-core-synch-l1-1-0.dll", "CreateEventW", |_| {
        next_handle()
    });
    registry.register("api-ms-win-core-synch-l1-1-0.dll", "CreateEventA", |_| {
        next_handle()
    });
    registry.register("api-ms-win-core-synch-l1-1-0.dll", "CreateMutexA", |_| {
        next_handle()
    });
    registry.register("api-ms-win-core-synch-l1-1-0.dll", "CreateMutexW", |_| {
        next_handle()
    });
    registry.register(
        "api-ms-win-core-synch-l1-1-0.dll",
        "CreateSemaphoreExW",
        |_| next_handle(),
    );
    registry.register("api-ms-win-core-synch-l1-1-0.dll", "ReleaseMutex", |_| 1);
    registry.register(
        "api-ms-win-core-synch-l1-1-0.dll",
        "ReleaseSemaphore",
        |call| {
            // lpPreviousCount out-pointer is optional; report a plausible previous count.
            if call.r8 != 0 {
                // SAFETY: caller supplies a writable LONG out-pointer.
                unsafe { (call.r8 as *mut u32).write_unaligned(0) };
            }
            1
        },
    );
    registry.register(
        "api-ms-win-core-synch-l1-1-0.dll",
        "DeleteCriticalSection",
        |_| 0,
    );
    registry.register(
        "api-ms-win-core-synch-l1-1-0.dll",
        "AcquireSRWLockExclusive",
        |_| 0,
    );
    registry.register(
        "api-ms-win-core-synch-l1-1-0.dll",
        "ReleaseSRWLockExclusive",
        |_| 0,
    );
    registry.register(
        "api-ms-win-core-synch-l1-1-0.dll",
        "WaitForSingleObjectEx",
        |_| 0,
    );
    registry.register("api-ms-win-core-synch-l1-1-0.dll", "SetEvent", |_| 1);
    registry.register("api-ms-win-core-synch-l1-1-0.dll", "ResetEvent", |_| 1);
    registry.register(
        "api-ms-win-core-synch-l1-1-0.dll",
        "WaitForSingleObject",
        |_| 0,
    );
    registry.register(
        "api-ms-win-core-synch-l1-2-1.dll",
        "WaitForSingleObject",
        |_| 0,
    );
    registry.register(
        "api-ms-win-core-synch-l1-2-1.dll",
        "WaitForMultipleObjects",
        |_| 0,
    );
    registry.register("api-ms-win-core-synch-l1-2-0.dll", "Sleep", |_| 0);
    for module in [
        "api-ms-win-core-synch-l1-1-0.dll",
        "api-ms-win-core-synch-l1-2-0.dll",
        "kernel32.dll",
    ] {
        registry.register(module, "SleepConditionVariableCS", |_| 1);
        registry.register(module, "SleepConditionVariableSRW", |_| 1);
        registry.register(module, "WakeConditionVariable", |_| 0);
        registry.register(module, "WakeAllConditionVariable", |_| 0);
        registry.register(module, "InitializeConditionVariable", |call| {
            if call.rcx != 0 {
                // SAFETY: caller supports a writable CONDITION_VARIABLE (8 bytes on x64).
                unsafe { std::ptr::write_bytes(call.rcx as *mut u8, 0, 8) };
            }
            0
        });
    }
    registry.register("api-ms-win-core-handle-l1-1-0.dll", "CloseHandle", |call| {
        if call.rcx == 0 { 0 } else { 1 }
    });
    registry.register(
        "api-ms-win-core-synch-l1-1-0.dll",
        "EnterCriticalSection",
        |_| 0,
    );
    registry.register(
        "api-ms-win-core-synch-l1-1-0.dll",
        "LeaveCriticalSection",
        |_| 0,
    );
    registry.register(
        "api-ms-win-core-synch-l1-1-0.dll",
        "TryEnterCriticalSection",
        |_| 1,
    );
    registry.register(
        "api-ms-win-core-synch-l1-1-0.dll",
        "InitializeCriticalSectionEx",
        |call| {
            if call.rcx != 0 {
                // SAFETY: caller supplies a writable RTL_CRITICAL_SECTION buffer.
                unsafe {
                    std::ptr::write_bytes(call.rcx as *mut u8, 0, 40);
                }
            }
            1
        },
    );
    registry.register("ADVAPI32.dll", "RegOpenKeyW", |call| {
        // Report missing keys as ERROR_FILE_NOT_FOUND and clear the output handle.
        if call.r8 != 0 {
            // SAFETY: caller supplies a writable HKEY out-pointer.
            unsafe { (call.r8 as *mut u64).write_unaligned(0) };
        }
        2
    });
    registry.register("ADVAPI32.dll", "RegQueryValueExW", |_| 2);
    registry.register("ADVAPI32.dll", "RegCloseKey", |_| 0);
    registry.register("api-ms-win-crt-runtime-l1-1-0.dll", "_crt_atexit", |_| 0);
    registry.register(
        "api-ms-win-crt-runtime-l1-1-0.dll",
        "_register_thread_local_exe_atexit_callback",
        |_| 0,
    );
    registry.register(
        "api-ms-win-crt-runtime-l1-1-0.dll",
        "_get_narrow_winmain_command_line",
        |_| command_line_ansi(),
    );
    registry.register(
        "api-ms-win-crt-runtime-l1-1-0.dll",
        "_get_wide_winmain_command_line",
        |_| command_line_wide(),
    );
    for (name, handler) in [
        ("InitializeApiImpl", 0u64),
        ("InitializeApiImplEx", 0),
        ("InitializeApiImplEx2", 0),
        ("UninitializeApiImpl", 0),
        ("XErrorReport", 0),
    ] {
        registry.register("xgameruntime.dll", name, move |_| handler);
    }
    registry.register("xgameruntime.dll", "QueryApiImpl", |call| {
        let object = query_api_impl_object();
        if object == 0 {
            LAST_ERROR.store(14, Ordering::Relaxed); // ERROR_OUTOFMEMORY
            return 0x8007_000E;
        }
        if call.r8 != 0 {
            write_u64(call.r8, object);
        }
        0
    });
    for index in 0..FAKE_COM_VTABLE_SLOTS {
        let name = format!("QueryApiImpl#method{index}");
        registry.register("xgameruntime.dll", &name, move |_| 0);
    }
    registry.register("kernel32.dll", "GetProcAddress", |call| {
        let Some(module) = module_name_for_handle(call.rcx) else {
            LAST_ERROR.store(126, Ordering::Relaxed);
            return 0;
        };
        let Some(name) = read_c_string(call.rdx) else {
            LAST_ERROR.store(87, Ordering::Relaxed);
            return 0;
        };
        resolve_dynamic_export(&module, &name).unwrap_or_else(|| {
            LAST_ERROR.store(127, Ordering::Relaxed);
            0
        })
    });
    registry.register("kernel32.dll", "LoadLibraryExW", |call| {
        read_wide_string(call.rcx)
            .and_then(|name| load_module_handle(&name))
            .unwrap_or(0)
    });
    registry.register("kernel32.dll", "LoadLibraryW", |call| {
        read_wide_string(call.rcx)
            .and_then(|name| load_module_handle(&name))
            .unwrap_or(0)
    });
    registry.register("kernel32.dll", "FreeLibrary", |call| {
        if call.rcx == 0 { 0 } else { 1 }
    });
    registry.register("d3d12_xs.dll", "D3D12ConfigureVirtualMemoryX", |_| 0);
    registry.register("xmem.dll", "XMemVirtualAlloc", |call| {
        hle_virtual_alloc(call.rcx, call.rdx, call.r8 as u32, call.r9 as u32)
    });
    registry.register("xmem.dll", "XMemFree", |call| hle_virtual_free(call.rcx));
    registry.register("xmem.dll", "XMemAlloc", |call| {
        // XMemAlloc(size_t size, uint32_t flags): flags are not needed for a plain RW allocation.
        hle_virtual_alloc(0, call.rcx, 0x3000, 0x04)
    });
    registry.register("xmem.dll", "XMemAllocDefault", |call| {
        hle_virtual_alloc(0, call.rcx, 0x3000, 0x04)
    });
    register_crt_memory(registry, "VCRUNTIME140.dll");
    register_crt_memory(registry, "api-ms-win-crt-string-l1-1-0.dll");
    register_crt_memory(registry, "api-ms-win-crt-stdio-l1-1-0.dll");
}
