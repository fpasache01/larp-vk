//! Minimal Windows x64 thread-local storage (TLS) initialization.
//!
//! Windows x64 code accesses TLS through the TEB field `ThreadLocalStoragePointer` at
//! `GS:[0x58]`, which points to a per-thread array of module TLS-block pointers indexed by the
//! module's `_tls_index`. The loader calls [`initialize`] after mapping the image and setting up
//! the TEB, before invoking the entry point or module TLS callbacks.

use crate::pe::TlsInfo;
use crate::win64::call_win64_args;
use anyhow::{Context, Result, ensure};
use std::sync::{Mutex, OnceLock};

/// Offset of `NT_TIB`-following `ThreadLocalStoragePointer` in the x64 TEB.
pub const TEB_TLS_POINTER_OFFSET: usize = 0x58;
/// Maximum supported modules in a thread's TLS pointer array.
pub const MAX_TLS_MODULES: usize = 64;
const MAX_TLS_CALLBACKS: usize = 64;
const DLL_PROCESS_ATTACH: u32 = 1;
const DLL_THREAD_ATTACH: u32 = 2;
const DLL_THREAD_DETACH: u32 = 3;

/// Backing storage keeping the TLS pointer array and this module's TLS block alive.
pub struct TlsState {
    _array: Box<[u64]>,
    _block: Box<[u8]>,
}

/// Backing storage for a non-main thread's TLS pointer array and block.
pub struct ThreadTlsState {
    _array: Box<[u64]>,
    _block: Box<[u8]>,
    image_base: u64,
    callbacks: Vec<u64>,
}

impl ThreadTlsState {
    /// Invoke the image's TLS callbacks for thread detach.
    ///
    /// # Safety
    /// The host thunks and mapped image must remain live, and the current thread must still
    /// have the TEB/GS state it had while running guest code.
    pub unsafe fn run_thread_detach(&self) {
        // SAFETY: callback addresses were validated inside the mapped image during
        // [`initialize`], and the Windows x64 TLS callback ABI is
        // `void NTAPI callback(PVOID DllHandle, DWORD Reason, PVOID Reserved)`.
        for &callback in &self.callbacks {
            let _ = unsafe {
                call_win64_args(callback, self.image_base, u64::from(DLL_THREAD_DETACH), 0)
            };
        }
    }
}

#[derive(Clone)]
struct TlsTemplate {
    raw: Vec<u8>,
    zero_fill: usize,
    image_base: u64,
    callbacks: Vec<u64>,
}

fn template_slot() -> &'static Mutex<Option<TlsTemplate>> {
    static TEMPLATE: OnceLock<Mutex<Option<TlsTemplate>>> = OnceLock::new();
    TEMPLATE.get_or_init(|| Mutex::new(None))
}

/// Initialize TLS for a newly created thread from the template captured for the loaded image.
///
/// Allocates a fresh TLS block and per-thread pointer array, copies the raw template, zero-fills
/// the remainder, writes the array pointer to `teb_base + 0x58`, and then invokes the image's TLS
/// callbacks with `DLL_THREAD_ATTACH`. Returns `Ok(None)` when the loaded image has no TLS
/// directory. The caller must keep the returned state alive for the thread's lifetime.
///
/// # Safety
/// `teb_base` must point to a writable TEB-sized buffer owned by the current thread.
pub unsafe fn initialize_thread(teb_base: u64) -> Result<Option<ThreadTlsState>> {
    ensure!(teb_base != 0, "TEB base cannot be null");
    let template = template_slot()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .clone();
    let Some(template) = template else {
        return Ok(None);
    };
    let block_size = template
        .raw
        .len()
        .checked_add(template.zero_fill)
        .context("thread TLS block size overflow")?;
    ensure!(block_size != 0, "thread TLS block size is zero");

    let mut block = vec![0u8; block_size].into_boxed_slice();
    block[..template.raw.len()].copy_from_slice(&template.raw);
    let block_ptr = block.as_mut_ptr() as u64;

    let mut array = vec![0u64; MAX_TLS_MODULES].into_boxed_slice();
    array[0] = block_ptr;
    // SAFETY: caller supplied a writable TEB; offset 0x58 holds an 8-byte pointer.
    unsafe {
        ((teb_base as *mut u8).add(TEB_TLS_POINTER_OFFSET) as *mut u64)
            .write_unaligned(array.as_ptr() as u64);
    }
    // SAFETY: the array and TEB pointer are installed above; the callbacks were validated
    // inside the mapped image during process TLS initialization.
    unsafe {
        for &callback in &template.callbacks {
            let _ = call_win64_args(
                callback,
                template.image_base,
                u64::from(DLL_THREAD_ATTACH),
                0,
            );
        }
    }
    Ok(Some(ThreadTlsState {
        _array: array,
        _block: block,
        image_base: template.image_base,
        callbacks: template.callbacks,
    }))
}

/// Summary of one TLS initialization.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TlsReport {
    /// Module index written to `_tls_index`.
    pub index: u32,
    /// Bytes copied from the image's TLS raw-data template.
    pub raw_size: usize,
    /// Zero-fill bytes appended after the raw template.
    pub zero_fill: u32,
    /// Number of TLS callback functions invoked.
    pub callbacks_run: usize,
}

/// Allocate the module TLS block and per-thread pointer array, point `GS:[0x58]` (via the supplied
/// TEB buffer) at the array, write `_tls_index`, and run TLS callbacks for process attach.
///
/// # Safety
/// `teb_base` must point to a writable TEB-sized buffer, `base` must be the live mapped image
/// base, and the host must have wired host thunks before callbacks execute.
pub unsafe fn initialize(
    base: u64,
    preferred_base: u64,
    mapped_size: usize,
    info: &TlsInfo,
    teb_base: u64,
) -> Result<(TlsState, TlsReport)> {
    ensure!(base != 0, "image base cannot be null");
    ensure!(teb_base != 0, "TEB base cannot be null");
    let delta = base.wrapping_sub(preferred_base);

    let reloc = |va: u64| if va == 0 { 0 } else { va.wrapping_add(delta) };

    let raw_start = reloc(info.start_address_of_raw_data);
    let raw_end = reloc(info.end_address_of_raw_data);
    ensure!(
        raw_end >= raw_start,
        "TLS raw data range is reversed ({raw_start:#x}..{raw_end:#x})"
    );
    let raw_size = usize::try_from(raw_end - raw_start).context("TLS raw size overflow")?;
    if raw_size != 0 {
        let image_end = base
            .checked_add(mapped_size as u64)
            .context("mapped image range overflow")?;
        ensure!(
            raw_start >= base && raw_end <= image_end,
            "TLS raw data {raw_start:#x}..{raw_end:#x} outside mapped image"
        );
    }
    let zero_fill = info.size_of_zero_fill;
    let block_size = raw_size
        .checked_add(zero_fill as usize)
        .context("TLS block size overflow")?;
    ensure!(block_size != 0, "TLS block size is zero");

    let mut block = vec![0u8; block_size].into_boxed_slice();
    if raw_size != 0 {
        // SAFETY: raw range was checked against the live mapped image above.
        unsafe {
            std::ptr::copy_nonoverlapping(raw_start as *const u8, block.as_mut_ptr(), raw_size);
        }
    }
    let block_ptr = block.as_mut_ptr() as u64;

    let mut array = vec![0u64; MAX_TLS_MODULES].into_boxed_slice();
    const INDEX: u32 = 0;
    array[INDEX as usize] = block_ptr;

    let index_va = reloc(info.address_of_index);
    if index_va != 0 {
        let image_end = base
            .checked_add(mapped_size as u64)
            .context("mapped image range overflow")?;
        ensure!(
            index_va >= base && index_va + 4 <= image_end,
            "TLS index address {index_va:#x} outside mapped image"
        );
        // SAFETY: index slot was bounds-checked inside the writable mapping.
        unsafe { (index_va as *mut u32).write_unaligned(INDEX) };
    }

    // SAFETY: TEB buffer is caller-supplied and writable; pointer field is 8 bytes at offset 0x58.
    unsafe {
        ((teb_base as *mut u8).add(TEB_TLS_POINTER_OFFSET) as *mut u64)
            .write_unaligned(array.as_ptr() as u64);
    }

    let mut callbacks_run = 0usize;
    let mut callbacks = Vec::new();
    let callbacks_va = reloc(info.address_of_callbacks);
    if callbacks_va != 0 {
        let image_end = base
            .checked_add(mapped_size as u64)
            .context("mapped image range overflow")?;
        ensure!(
            callbacks_va >= base && callbacks_va + 8 <= image_end,
            "TLS callback array {callbacks_va:#x} outside mapped image"
        );
        loop {
            let entry_va = callbacks_va + (callbacks_run as u64) * 8;
            ensure!(
                entry_va + 8 <= image_end,
                "TLS callback array has no terminator inside image"
            );
            ensure!(callbacks_run < MAX_TLS_CALLBACKS, "too many TLS callbacks");
            // SAFETY: entry slot was bounds-checked inside the mapped image.
            let callback = unsafe { (entry_va as *const u64).read_unaligned() };
            if callback == 0 {
                break;
            }
            callbacks.push(callback);
            // SAFETY: Windows x64 TLS callback signature is
            // `void NTAPI callback(PVOID DllHandle, DWORD Reason, PVOID Reserved)`.
            unsafe {
                let _ = call_win64_args(callback, base, u64::from(DLL_PROCESS_ATTACH), 0);
            }
            callbacks_run += 1;
        }
    }

    // Capture the template so threads created later by the image get their own TLS block copies
    // and run the same callbacks for thread attach/detach.
    if let Ok(mut slot) = template_slot().lock() {
        *slot = Some(TlsTemplate {
            raw: block[..raw_size].to_vec(),
            zero_fill: zero_fill as usize,
            image_base: base,
            callbacks,
        });
    }

    Ok((
        TlsState {
            _array: array,
            _block: block,
        },
        TlsReport {
            index: INDEX,
            raw_size,
            zero_fill,
            callbacks_run,
        },
    ))
}
