//! Windows x64 ABI trampolines for the Linux PE loader proof.
//!
//! Import thunks jump to [`dispatch_address`], which saves the four integer argument registers,
//! XMM0..XMM3 and the caller stack pointer, then invokes the Rust host callback using the SysV
//! ABI. [`call_entry_win64`] performs the inverse transition for calling a PE entry point from
//! Rust, including the 32-byte Windows shadow space.

use crate::host::{HostCall, dispatch_active};

/// Frame layout written by `larp_win64_dispatch`.
#[repr(C)]
pub struct WinCallFrame {
    pub rcx: u64,
    pub rdx: u64,
    pub r8: u64,
    pub r9: u64,
    pub xmm0: [u8; 16],
    pub xmm1: [u8; 16],
    pub xmm2: [u8; 16],
    pub xmm3: [u8; 16],
    /// Stack pointer at callee entry, pointing at the return address.
    pub original_rsp: u64,
}

#[cfg(target_arch = "x86_64")]
core::arch::global_asm!(
    r#"
    .text

    .globl larp_win64_dispatch
    .type larp_win64_dispatch, @function
    larp_win64_dispatch:
        sub rsp, 0x128
        mov [rsp + 0x00], rcx
        mov [rsp + 0x08], rdx
        mov [rsp + 0x10], r8
        mov [rsp + 0x18], r9
        movdqu [rsp + 0x20], xmm0
        movdqu [rsp + 0x30], xmm1
        movdqu [rsp + 0x40], xmm2
        movdqu [rsp + 0x50], xmm3
        lea rax, [rsp + 0x128]
        mov [rsp + 0x60], rax
        mov [rsp + 0x68], rdi
        mov [rsp + 0x70], rsi
        movdqu [rsp + 0x80], xmm6
        movdqu [rsp + 0x90], xmm7
        movdqu [rsp + 0xa0], xmm8
        movdqu [rsp + 0xb0], xmm9
        movdqu [rsp + 0xc0], xmm10
        movdqu [rsp + 0xd0], xmm11
        movdqu [rsp + 0xe0], xmm12
        movdqu [rsp + 0xf0], xmm13
        movdqu [rsp + 0x100], xmm14
        movdqu [rsp + 0x110], xmm15
        stmxcsr [rsp + 0x120]
        mov rsi, rsp
        mov edi, r10d
        call larp_win64_host_call
        movq xmm0, rax
        mov rdi, [rsp + 0x68]
        mov rsi, [rsp + 0x70]
        ldmxcsr [rsp + 0x120]
        movdqu xmm6, [rsp + 0x80]
        movdqu xmm7, [rsp + 0x90]
        movdqu xmm8, [rsp + 0xa0]
        movdqu xmm9, [rsp + 0xb0]
        movdqu xmm10, [rsp + 0xc0]
        movdqu xmm11, [rsp + 0xd0]
        movdqu xmm12, [rsp + 0xe0]
        movdqu xmm13, [rsp + 0xf0]
        movdqu xmm14, [rsp + 0x100]
        movdqu xmm15, [rsp + 0x110]
        add rsp, 0x128
        ret
    .size larp_win64_dispatch, .-larp_win64_dispatch

    .globl larp_call_win64_entry
    .type larp_call_win64_entry, @function
    larp_call_win64_entry:
        sub rsp, 0x28
        call rdi
        add rsp, 0x28
        ret
    .size larp_call_win64_entry, .-larp_call_win64_entry

    .globl larp_call_win64_args
    .type larp_call_win64_args, @function
    larp_call_win64_args:
        sub rsp, 0x28
        mov rax, rdi
        mov r8, rcx
        mov rcx, rsi
        call rax
        add rsp, 0x28
        ret
    .size larp_call_win64_args, .-larp_call_win64_args
    "#
);

#[cfg(target_arch = "x86_64")]
unsafe extern "C" {
    fn larp_win64_dispatch();
    fn larp_call_win64_entry(func: u64) -> u64;
    fn larp_call_win64_args(func: u64, a0: u64, a1: u64, a2: u64) -> u64;
}

/// Address of the common import-dispatch trampoline, used to assemble per-import stubs.
pub fn dispatch_address() -> u64 {
    #[cfg(target_arch = "x86_64")]
    {
        larp_win64_dispatch as *const () as usize as u64
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        0
    }
}

/// Allocate a standalone executable page containing a dynamic import stub for `index`.
///
/// The stub follows the same convention as static import stubs: `r10d = index`,
/// `r11 = larp_win64_dispatch`, `jmp r11`. Returns the stub address, or `None` if the mapping
/// failed. The page is mapped writable, populated, then made read+execute only.
pub(crate) fn spawn_dynamic_thunk(index: u32) -> Option<u64> {
    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    {
        let dispatch = dispatch_address();
        if dispatch == 0 {
            return None;
        }
        // SAFETY: sysconf(_SC_PAGESIZE) has no preconditions.
        let page_size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        let page_size = if page_size > 0 {
            page_size as usize
        } else {
            4096
        };
        // SAFETY: anonymous private mapping owned by this function until published.
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                page_size,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if ptr == libc::MAP_FAILED {
            return None;
        }
        let mut stub = [0x90u8; 32];
        stub[0] = 0x41; // mov r10d, imm32
        stub[1] = 0xBA;
        stub[2..6].copy_from_slice(&index.to_le_bytes());
        stub[6] = 0x49; // mov r11, imm64
        stub[7] = 0xBB;
        stub[8..16].copy_from_slice(&dispatch.to_le_bytes());
        stub[16] = 0x41; // jmp r11
        stub[17] = 0xFF;
        stub[18] = 0xE3;
        // SAFETY: mapping is writable and at least a page long.
        unsafe {
            std::ptr::copy_nonoverlapping(stub.as_ptr(), ptr.cast::<u8>(), stub.len());
        }
        // SAFETY: publishes the stub page as executable only.
        let rc = unsafe { libc::mprotect(ptr, page_size, libc::PROT_READ | libc::PROT_EXEC) };
        if rc != 0 {
            // SAFETY: unmap the failed page before returning.
            unsafe {
                libc::munmap(ptr, page_size);
            }
            return None;
        }
        Some(ptr as u64)
    }
    #[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
    {
        let _ = index;
        None
    }
}

/// Call a PE entry point using the Windows x64 ABI from Rust (SysV) code.
///
/// # Safety
/// The address must point to executable Windows x64 code with no required arguments (or
/// arguments that may be garbage in the caller-saved registers).
pub unsafe fn call_entry_win64(entry: u64) -> u64 {
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: caller guarantees `entry` is executable Win64 code.
        unsafe { larp_call_win64_entry(entry) }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = entry;
        panic!("Win64 entry bridge requires x86-64");
    }
}

/// Call a Windows x64 function with three integer arguments from Rust (System V) code.
///
/// # Safety
/// The address must point to executable Windows x64 code accepting `(RCX, RDX, R8)`.
pub unsafe fn call_win64_args(func: u64, a0: u64, a1: u64, a2: u64) -> u64 {
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: caller guarantees `func` is executable Win64 code.
        unsafe { larp_call_win64_args(func, a0, a1, a2) }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (func, a0, a1, a2);
        panic!("Win64 argument bridge requires x86-64");
    }
}

/// Rust-side callback invoked by the assembly dispatch trampoline.
///
/// # Safety
/// Only call from `larp_win64_dispatch` with a valid frame pointer.
#[cfg(target_arch = "x86_64")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn larp_win64_host_call(thunk_index: u32, frame: *const WinCallFrame) -> u64 {
    // SAFETY: the trampoline passes a stack-resident frame valid for the call duration.
    let frame = unsafe { &*frame };
    let call = HostCall::from_frame(thunk_index, frame);
    dispatch_active(&call)
}
