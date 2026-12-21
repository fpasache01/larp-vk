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
    "#
);

#[cfg(target_arch = "x86_64")]
unsafe extern "C" {
    fn larp_win64_dispatch();
    fn larp_call_win64_entry(func: u64) -> u64;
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
