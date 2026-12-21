//! Minimal platform-neutral host services needed by early PE/CRT startup.
//!
//! These handlers demonstrate the HLE boundary: the loaded image calls Windows x64 imports,
//! the loader routes them through generated thunks, and these Rust functions service them on
//! Linux without Wine/Proton.

use crate::host::HostRegistry;
use crate::win64::call_entry_win64;
use std::sync::atomic::{AtomicI32, AtomicU32, AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

const WINDOWS_EPOCH_OFFSET_SECS: u64 = 11_644_473_600;
const FILE_TIME_TICKS_PER_SEC: u64 = 10_000_000;
const QPC_FREQUENCY: u64 = 10_000_000;
static LAST_ERROR: AtomicU32 = AtomicU32::new(0);
static COMMODE: AtomicI32 = AtomicI32::new(0);
static ARGC: AtomicI32 = AtomicI32::new(0);
static NEW_MODE: AtomicI32 = AtomicI32::new(0);
static IMAGE_BASE: AtomicU64 = AtomicU64::new(0);
static NEXT_HANDLE: AtomicU64 = AtomicU64::new(0x1000);

fn next_handle() -> u64 {
    NEXT_HANDLE.fetch_add(4, Ordering::Relaxed)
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
}

/// Inform core services of the mapped image base used for module handles.
pub fn set_image_base(base: u64) {
    IMAGE_BASE.store(base, Ordering::Relaxed);
}

fn write_u64(address: u64, value: u64) {
    if address != 0 {
        // SAFETY: the Windows caller supplied a writable out-pointer argument.
        unsafe { (address as *mut u64).write_unaligned(value) };
    }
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
        ARGC.as_ptr() as u64
    });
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
        |_| IMAGE_BASE.load(Ordering::Relaxed),
    );
    registry.register("api-ms-win-core-synch-l1-1-0.dll", "CreateEventW", |_| {
        next_handle()
    });
    registry.register("api-ms-win-core-synch-l1-1-0.dll", "CreateEventA", |_| {
        next_handle()
    });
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
    registry.register("api-ms-win-core-handle-l1-1-0.dll", "CloseHandle", |call| {
        if call.rcx == 0 { 0 } else { 1 }
    });
    register_crt_memory(registry, "VCRUNTIME140.dll");
    register_crt_memory(registry, "api-ms-win-crt-string-l1-1-0.dll");
    register_crt_memory(registry, "api-ms-win-crt-stdio-l1-1-0.dll");
}
