//! Forked, timeout-guarded probe that maps a PE32+ image and executes its entry point with
//! fallback host thunks. Used to capture the first host-service calls without Wine/Proton.
//!
//! This is a bring-up diagnostic: the child process runs untrusted native code and is killed
//! on timeout or exits on a signal/crash without affecting the parent.

use anyhow::{Context, Result, anyhow, bail};
use larp_runtime::{HostRegistry, LoadedImage};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

const ARCH_SET_GS: libc::c_ulong = 0x1001;

extern "C" fn crash_handler(sig: libc::c_int, info: *mut libc::siginfo_t, ctx: *mut libc::c_void) {
    // SAFETY: kernel supplies a valid siginfo/ucontext for SA_SIGINFO handlers; only diagnostic
    // formatting is performed before the child exits.
    unsafe {
        let uc = &*(ctx as *const libc::ucontext_t);
        let gregs = &uc.uc_mcontext.gregs;
        let rip = gregs[libc::REG_RIP as usize] as u64;
        let rsp = gregs[libc::REG_RSP as usize] as u64;
        let rax = gregs[libc::REG_RAX as usize] as u64;
        let rcx = gregs[libc::REG_RCX as usize] as u64;
        let rdx = gregs[libc::REG_RDX as usize] as u64;
        let addr = if info.is_null() {
            0
        } else {
            (*info).si_addr() as u64
        };
        write_fd2(&format!(
            "perun: signal {sig} rip={rip:#x} rsp={rsp:#x} addr={addr:#x} rax={rax:#x} rcx={rcx:#x} rdx={rdx:#x}\n"
        ));
        // Best-effort stack and register dump for post-mortem diagnosis without gdb.
        let mut stack = String::from("perun: stack:");
        for index in 0..96usize {
            let slot = rsp.wrapping_add((index * 8) as u64);
            if slot < 0x1000 || slot > 0x0000_7fff_ffff_ffff {
                break;
            }
            let value = *(slot as *const u64);
            stack.push_str(&format!(" +{:#x}={:#x}", index * 8, value));
        }
        stack.push('\n');
        write_fd2(&stack);
        let extended = format!(
            "perun: regs rbx={:#x} rbp={:#x} rsi={:#x} rdi={:#x} r8={:#x} r9={:#x} r10={:#x} r11={:#x} r12={:#x} r13={:#x} r14={:#x} r15={:#x}\n",
            gregs[libc::REG_RBX as usize] as u64,
            gregs[libc::REG_RBP as usize] as u64,
            gregs[libc::REG_RSI as usize] as u64,
            gregs[libc::REG_RDI as usize] as u64,
            gregs[libc::REG_R8 as usize] as u64,
            gregs[libc::REG_R9 as usize] as u64,
            gregs[libc::REG_R10 as usize] as u64,
            gregs[libc::REG_R11 as usize] as u64,
            gregs[libc::REG_R12 as usize] as u64,
            gregs[libc::REG_R13 as usize] as u64,
            gregs[libc::REG_R14 as usize] as u64,
            gregs[libc::REG_R15 as usize] as u64,
        );
        write_fd2(&extended);
        // Temporary post-mortem dump of the arena/pool globals.
        let u32_at =
            |address: u64| -> u32 { unsafe { std::ptr::read_unaligned(address as *const u32) } };
        let u64_at =
            |address: u64| -> u64 { unsafe { std::ptr::read_unaligned(address as *const u64) } };
        write_fd2(&format!(
            "perun: globals g1={:#x} g2={:#x} g3={:#x} m14={:#x} m15={:#x}\n",
            u32_at(0x14a94393c),
            u32_at(0x14a943940),
            u32_at(0x14a943944),
            u32_at(0x14a943914),
            u32_at(0x14a943910),
        ));
        for (index, base) in [
            0x1475e7378u64,
            0x1475e73c0,
            0x1475e7408,
            0x1475e7450,
            0x1475e7498,
        ]
        .into_iter()
        .enumerate()
        {
            let mut line = format!("perun: ctx{index} {base:#x}:");
            for offset in (0..0x48).step_by(8) {
                line.push_str(&format!(" +{offset:#x}={:#x}", u64_at(base + offset)));
            }
            line.push('\n');
            write_fd2(&line);
        }
        write_fd2(&format!(
            "perun: pool e0={:#x} e8={:#x} f0={:#x} f8={:#x} 500={:#x} 520={:#x} 538={:#x}\n",
            u64_at(0x1475e74e0),
            u64_at(0x1475e74e8),
            u64_at(0x1475e74f0),
            u64_at(0x1475e74f8),
            u64_at(0x1475e7500),
            u64_at(0x1475e7520),
            u64_at(0x1475e7538),
        ));
        // Temporary post-mortem dump of the guest hash-map lookup state: entry in R12 and
        // the map object (base = RSI - 0x2c8, the lock word lives at +0x2c8).
        let readable = |address: u64| address >= 0x1000 && address < 0x0000_7fff_ffff_ffff;
        let r12 = gregs[libc::REG_R12 as usize] as u64;
        if readable(r12) {
            let mut line = format!("perun: entry {r12:#x}:");
            for offset in (0..0x48).step_by(8) {
                line.push_str(&format!(" +{offset:#x}={:#x}", u64_at(r12 + offset)));
            }
            line.push('\n');
            write_fd2(&line);
        }
        let map_base = (gregs[libc::REG_RSI as usize] as u64).wrapping_sub(0x2c8);
        if readable(map_base) {
            let mut line = format!("perun: map {map_base:#x}:");
            for offset in [
                0x60u64, 0x68, 0x70, 0x78, 0x80, 0x88, 0x90, 0x98, 0x2c8, 0x2d0,
            ] {
                line.push_str(&format!(" +{offset:#x}={:#x}", u64_at(map_base + offset)));
            }
            line.push('\n');
            write_fd2(&line);
            let hash = gregs[libc::REG_RDX as usize] as u64;
            let mask = u64_at(map_base + 0x90);
            let buckets = u64_at(map_base + 0x78);
            let bucket = buckets.wrapping_add((hash & mask).wrapping_mul(16));
            if readable(bucket) {
                write_fd2(&format!(
                    "perun: bucket {bucket:#x} hash={hash:#x}: +0={:#x} +8={:#x}\n",
                    u64_at(bucket),
                    u64_at(bucket + 8)
                ));
            }
            let mut walk = gregs[libc::REG_R12 as usize] as u64;
            for step in 0..16 {
                if !readable(walk) || walk == 0 {
                    break;
                }
                write_fd2(&format!(
                    "perun: chain[{step}] {walk:#x}: +0={:#x} +8={:#x} +10={:#x} +18={:#x} +20={:#x} +40={:#x}\n",
                    u64_at(walk),
                    u64_at(walk + 8),
                    u64_at(walk + 0x10),
                    u64_at(walk + 0x18),
                    u64_at(walk + 0x20),
                    u64_at(walk + 0x40),
                ));
                walk = u64_at(walk + 8);
            }
        }
        libc::_exit(128 + sig);
    }
}

fn install_crash_handler() {
    // SAFETY: sigaction with a valid handler function pointer and zero-initialized struct.
    unsafe {
        let mut action: libc::sigaction = std::mem::zeroed();
        action.sa_sigaction = crash_handler as *const () as usize;
        action.sa_flags = libc::SA_SIGINFO;
        libc::sigemptyset(&mut action.sa_mask);
        for sig in [
            libc::SIGSEGV,
            libc::SIGBUS,
            libc::SIGILL,
            libc::SIGFPE,
            libc::SIGTRAP,
            libc::SIGABRT,
        ] {
            libc::sigaction(sig, &action, std::ptr::null_mut());
        }
    }
}

fn usage() -> ! {
    eprintln!("usage: perun --image <path> [--max-calls N] [--timeout-secs N]");
    std::process::exit(2);
}

fn write_fd2(message: &str) {
    let mut remaining = message.as_bytes();
    while !remaining.is_empty() {
        // SAFETY: direct write to inherited stderr; handles partial writes and EINTR poorly but
        // the probe is a short-lived diagnostic.
        let written = unsafe {
            libc::write(
                2,
                remaining.as_ptr().cast::<libc::c_void>(),
                remaining.len(),
            )
        };
        if written <= 0 {
            break;
        }
        remaining = &remaining[written as usize..];
    }
}

fn put_u64(buffer: &mut [u8], offset: usize, value: u64) {
    buffer[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
}

/// Allocate a minimal fake TEB/PEB, point GS at the TEB, and return the leaked backing pointers.
///
/// Only the fields reachable by early startup code are populated. Real TEB/PEB/loader structures
/// are a later Phase 5 deliverable.
fn install_fake_teb_peb(image_base: u64) -> Result<(u64, u64)> {
    let marker = 0u64;
    let stack_probe = (&marker as *const u64 as u64) & !0xfff;
    let stack_base = stack_probe.saturating_add(0x10_000);
    let stack_limit = stack_base.saturating_sub(8 * 1024 * 1024);

    let mut peb = vec![0u8; 0x2000].into_boxed_slice();
    let peb_base = peb.as_mut_ptr() as u64;
    put_u64(&mut peb, 0x10, image_base); // ImageBaseAddress
    let peb = Box::leak(peb);

    let mut teb = vec![0u8; 0x2000].into_boxed_slice();
    let teb_base = teb.as_mut_ptr() as u64;
    put_u64(&mut teb, 0x08, stack_base); // NtTib.StackBase
    put_u64(&mut teb, 0x10, stack_limit); // NtTib.StackLimit
    put_u64(&mut teb, 0x30, teb_base); // NtTib.Self
    let pid = unsafe { libc::getpid() } as u64;
    let tid = unsafe { libc::syscall(libc::SYS_gettid) } as u64;
    put_u64(&mut teb, 0x40, pid); // ClientId.UniqueProcess
    put_u64(&mut teb, 0x48, tid); // ClientId.UniqueThread
    put_u64(&mut teb, 0x60, peb_base); // ProcessEnvironmentBlock
    let _teb = Box::leak(teb);
    let _ = peb;

    // SAFETY: arch_prctl(ARCH_SET_GS) sets the current thread's GS base to the allocated TEB.
    let rc = unsafe { libc::syscall(libc::SYS_arch_prctl, ARCH_SET_GS, teb_base) };
    if rc != 0 {
        return Err(std::io::Error::last_os_error())
            .context("arch_prctl(ARCH_SET_GS) for fake TEB");
    }
    Ok((teb_base, peb_base))
}

fn run_child(path: &Path, max_calls: usize) -> ! {
    install_crash_handler();
    let bytes = match std::fs::read(path) {
        Ok(bytes) => bytes,
        Err(error) => {
            write_fd2(&format!("perun: read image: {error}\n"));
            unsafe { libc::_exit(2) };
        }
    };
    let calls = Arc::new(AtomicUsize::new(0));
    let calls_for_observer = calls.clone();
    let mut registry = HostRegistry::new();
    larp_runtime::hle_core::install_core(&mut registry);
    registry.set_observer(move |call, registered, result| {
        let index = calls_for_observer.fetch_add(1, Ordering::SeqCst) + 1;
        let args = call.int_args4();
        // SAFETY: `original_rsp` points at the call frame's return address slot.
        let ret = unsafe { std::ptr::read_unaligned(call.original_rsp as *const u64) };
        write_fd2(&format!(
            "host-call[{index}]: tid={:#x} ret={:#x} {} rcx={:#018x} rdx={:#018x} r8={:#018x} r9={:#018x} registered={} result={:#x}\n",
            call.tid, ret, call.key, args[0], args[1], args[2], args[3], registered, result
        ));
        if index >= max_calls {
            unsafe { libc::_exit(0) };
        }
    });
    let mut loaded = match LoadedImage::load(&bytes, &registry) {
        Ok(loaded) => loaded,
        Err(error) => {
            write_fd2(&format!("perun: load image: {error:#}\n"));
            unsafe { libc::_exit(2) };
        }
    };
    let Some(entry) = loaded.entry_point() else {
        write_fd2("perun: image has no entry point\n");
        unsafe { libc::_exit(2) };
    };
    larp_runtime::hle_core::set_image_base(loaded.base());
    let (teb_base, _peb_base) = match install_fake_teb_peb(loaded.base()) {
        Ok(pointers) => pointers,
        Err(error) => {
            write_fd2(&format!("perun: {error:#}\n"));
            unsafe { libc::_exit(2) };
        }
    };
    match loaded.setup_tls(teb_base) {
        Ok(Some(report)) => write_fd2(&format!(
            "perun: tls index={} raw={} zero={} callbacks={}\n",
            report.index, report.raw_size, report.zero_fill, report.callbacks_run
        )),
        Ok(None) => write_fd2("perun: tls absent\n"),
        Err(error) => {
            write_fd2(&format!("perun: tls setup error: {error:#}\n"));
            unsafe { libc::_exit(2) };
        }
    }
    write_fd2(&format!(
        "perun: mapped base={:#x} entry={entry:#x} imports={}\n",
        loaded.base(),
        loaded.imports().len()
    ));
    // SAFETY: diagnostic child process; isolation is provided by fork + timeout in the parent.
    match unsafe { loaded.call_entry() } {
        Ok(value) => {
            write_fd2(&format!(
                "perun: entry returned {value:#x} after {} host calls\n",
                calls.load(Ordering::SeqCst)
            ));
            unsafe { libc::_exit(0) };
        }
        Err(error) => {
            write_fd2(&format!("perun: entry error: {error:#}\n"));
            unsafe { libc::_exit(1) };
        }
    }
}

fn main() -> Result<()> {
    let mut image: Option<PathBuf> = None;
    let mut max_calls = 32usize;
    let mut timeout_secs = 10u64;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--image" => image = Some(PathBuf::from(args.next().unwrap_or_else(|| usage()))),
            "--max-calls" => {
                let raw = args.next().unwrap_or_else(|| usage());
                max_calls = raw
                    .parse()
                    .with_context(|| format!("invalid max-calls {raw:?}"))?;
            }
            "--timeout-secs" => {
                let raw = args.next().unwrap_or_else(|| usage());
                timeout_secs = raw
                    .parse()
                    .with_context(|| format!("invalid timeout-secs {raw:?}"))?;
            }
            "-h" | "--help" => usage(),
            other if image.is_none() => image = Some(PathBuf::from(other)),
            other => bail!("unexpected argument {other:?}"),
        }
    }
    let path = image.unwrap_or_else(|| usage());
    if max_calls == 0 {
        return Err(anyhow!("max-calls must be at least 1"));
    }

    // Flush parent output before fork to avoid duplicated buffered text in the child.
    use std::io::Write;
    let _ = std::io::stdout().flush();
    let _ = std::io::stderr().flush();

    // SAFETY: fork before spawning any threads in this single-threaded CLI process.
    let pid = unsafe { libc::fork() };
    if pid < 0 {
        return Err(std::io::Error::last_os_error()).context("fork");
    }
    if pid == 0 {
        run_child(&path, max_calls);
    }

    let deadline = Instant::now() + Duration::from_secs(timeout_secs);
    let mut status = 0i32;
    loop {
        // SAFETY: waitpid on our child with WNOHANG.
        let result = unsafe { libc::waitpid(pid, &mut status, libc::WNOHANG) };
        if result == pid {
            break;
        }
        if result < 0 {
            return Err(std::io::Error::last_os_error()).context("waitpid");
        }
        if Instant::now() >= deadline {
            // SAFETY: child still running; terminate and reap it.
            unsafe {
                libc::kill(pid, libc::SIGKILL);
                libc::waitpid(pid, &mut status, 0);
            }
            println!("perun: timeout after {timeout_secs}s (child killed)");
            std::process::exit(124);
        }
        std::thread::sleep(Duration::from_millis(10));
    }

    if libc::WIFEXITED(status) {
        let code = libc::WEXITSTATUS(status);
        println!("perun: child exited with status {code}");
        if code != 0 {
            std::process::exit(code);
        }
    } else if libc::WIFSIGNALED(status) {
        let signal = libc::WTERMSIG(status);
        println!("perun: child terminated by signal {signal}");
        std::process::exit(128 + signal);
    } else {
        println!("perun: child ended with wait status {status:#x}");
    }
    Ok(())
}
