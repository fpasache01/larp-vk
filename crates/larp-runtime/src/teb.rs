//! Minimal Windows x64 TEB helpers for native Linux threads.
//!
//! Windows x64 code accesses the TEB through `GS` (not `FS`, which Linux keeps for its own
//! thread-local storage). New host threads created on behalf of guest code therefore receive a
//! small synthetic TEB installed as their per-thread `GS` base before the Win64 entry routine runs.

/// Minimum size of each synthetic TEB buffer.
pub const TEB_SIZE: usize = 0x2000;
const TEB_STACK_BASE_OFFSET: usize = 0x08;
const TEB_STACK_LIMIT_OFFSET: usize = 0x10;
const TEB_SELF_OFFSET: usize = 0x30;
const TEB_CLIENT_ID_PROCESS_OFFSET: usize = 0x40;
const TEB_CLIENT_ID_THREAD_OFFSET: usize = 0x48;
const TEB_PEB_OFFSET: usize = 0x60;
const ARCH_SET_GS: libc::c_ulong = 0x1001;
const ARCH_GET_GS: libc::c_ulong = 0x1004;

/// Owned synthetic TEB for a spawned guest thread.
pub struct ThreadTeb {
    buffer: Box<[u8]>,
    base: u64,
}

impl ThreadTeb {
    /// Allocate a synthetic TEB for the calling thread, referencing `peb_base` as the PEB and
    /// reporting `thread_id` through the client-id fields.
    pub fn new(peb_base: u64, thread_id: u32) -> Self {
        let mut buffer = vec![0u8; TEB_SIZE].into_boxed_slice();
        let base = buffer.as_mut_ptr() as u64;
        let marker = 0u64;
        let stack_probe = (&marker as *const u64 as u64) & !0xfff;
        let stack_base = stack_probe.saturating_add(0x10_000);
        let stack_limit = stack_base.saturating_sub(8 * 1024 * 1024);
        write_u64(&mut buffer, TEB_STACK_BASE_OFFSET, stack_base);
        write_u64(&mut buffer, TEB_STACK_LIMIT_OFFSET, stack_limit);
        write_u64(&mut buffer, TEB_SELF_OFFSET, base);
        // SAFETY: getpid has no preconditions.
        let pid = unsafe { libc::getpid() } as u64;
        write_u64(&mut buffer, TEB_CLIENT_ID_PROCESS_OFFSET, pid);
        write_u64(
            &mut buffer,
            TEB_CLIENT_ID_THREAD_OFFSET,
            u64::from(thread_id),
        );
        write_u64(&mut buffer, TEB_PEB_OFFSET, peb_base);
        Self { buffer, base }
    }

    pub fn base(&self) -> u64 {
        self.base
    }

    pub fn as_bytes(&self) -> &[u8] {
        &self.buffer
    }
}

fn write_u64(buffer: &mut [u8], offset: usize, value: u64) {
    buffer[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
}

/// Read the current thread's synthetic TEB self-pointer (`GS:[0x30]`).
pub fn current_teb() -> u64 {
    #[cfg(target_arch = "x86_64")]
    {
        let value: u64;
        // SAFETY: reads a naturally aligned pointer from the active GS segment only.
        unsafe {
            core::arch::asm!(
                "mov {}, gs:[0x30]",
                out(reg) value,
                options(nostack, readonly, preserves_flags)
            );
        }
        value
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        0
    }
}

/// Read the current thread's PEB pointer (`GS:[0x60]`).
pub fn current_peb() -> u64 {
    #[cfg(target_arch = "x86_64")]
    {
        let value: u64;
        // SAFETY: reads a naturally aligned pointer from the active GS segment only.
        unsafe {
            core::arch::asm!(
                "mov {}, gs:[0x60]",
                out(reg) value,
                options(nostack, readonly, preserves_flags)
            );
        }
        value
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        0
    }
}

/// Read the current thread's client-id thread field (`GS:[0x48]`).
///
/// Returns `None` when no TEB is installed on the calling thread (GS base 0, as on plain host
/// threads): a GS-relative read there would fault, so such threads have no guest thread id.
pub fn current_thread_id() -> Option<u32> {
    #[cfg(target_arch = "x86_64")]
    {
        let mut gs_base: u64 = 0;
        // SAFETY: ARCH_GET_GS writes the calling thread's GS base to the supplied pointer.
        let rc =
            unsafe { libc::syscall(libc::SYS_arch_prctl, ARCH_GET_GS, &mut gs_base as *mut u64) };
        if rc != 0 || gs_base == 0 {
            return None;
        }
        let value: u64;
        // SAFETY: reads a naturally aligned pointer-sized field from the active GS segment only.
        unsafe {
            core::arch::asm!(
                "mov {}, gs:[0x48]",
                out(reg) value,
                options(nostack, readonly, preserves_flags)
            );
        }
        (value != 0).then_some(value as u32)
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        None
    }
}

/// Install `base` as the calling thread's `GS` base via `arch_prctl(ARCH_SET_GS)`.
pub fn set_current_gs_base(base: u64) -> std::io::Result<()> {
    // SAFETY: arch_prctl operates on the calling thread; ARCH_SET_GS takes a user-space address
    // supplied by the caller.
    let rc = unsafe { libc::syscall(libc::SYS_arch_prctl, ARCH_SET_GS, base) };
    if rc == 0 {
        Ok(())
    } else {
        Err(std::io::Error::last_os_error())
    }
}
