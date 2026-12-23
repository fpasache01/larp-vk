use larp_runtime::{HostRegistry, LoadOptions, LoadedImage, PeImage};
use std::sync::{Arc, Mutex};

const IMAGE_BASE: u64 = 0x1_4000_0000;
const ENTRY_RVA: u64 = 0x1000;
const DATA_RVA: u64 = 0x3000;
const IAT_RVA: u64 = 0x2060;

fn put_u16(bytes: &mut [u8], offset: usize, value: u16) {
    bytes[offset..offset + 2].copy_from_slice(&value.to_le_bytes());
}

fn put_u32(bytes: &mut [u8], offset: usize, value: u32) {
    bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}

fn put_u64(bytes: &mut [u8], offset: usize, value: u64) {
    bytes[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
}

fn section_header(
    bytes: &mut [u8],
    offset: usize,
    name: &[u8],
    virtual_size: u32,
    virtual_address: u32,
    raw_size: u32,
    raw_pointer: u32,
    characteristics: u32,
) {
    bytes[offset..offset + name.len()].copy_from_slice(name);
    put_u32(bytes, offset + 8, virtual_size);
    put_u32(bytes, offset + 12, virtual_address);
    put_u32(bytes, offset + 16, raw_size);
    put_u32(bytes, offset + 20, raw_pointer);
    put_u32(bytes, offset + 36, characteristics);
}

/// Synthetic PE32+ image:
/// - entry point calls `host.dll!GetAnswer(0x11111111, 0x22222222, 0x33333333, 0x44444444)`
/// - `.data` holds a DIR64-relocated pointer to the entry point
fn synthetic_pe() -> Vec<u8> {
    let mut bytes = vec![0u8; 0xA00];
    bytes[0..2].copy_from_slice(b"MZ");
    put_u32(&mut bytes, 0x3c, 0x80);
    bytes[0x80..0x84].copy_from_slice(b"PE\0\0");
    put_u16(&mut bytes, 0x84, 0x8664); // AMD64
    put_u16(&mut bytes, 0x86, 3); // sections
    put_u16(&mut bytes, 0x94, 0xF0); // SizeOfOptionalHeader
    put_u16(&mut bytes, 0x96, 0x0022); // executable | large address aware

    let opt = 0x98;
    put_u16(&mut bytes, opt, 0x20b); // PE32+
    put_u32(&mut bytes, opt + 16, ENTRY_RVA as u32);
    put_u32(&mut bytes, opt + 20, ENTRY_RVA as u32);
    put_u64(&mut bytes, opt + 24, IMAGE_BASE);
    put_u32(&mut bytes, opt + 32, 0x1000);
    put_u32(&mut bytes, opt + 36, 0x200);
    put_u32(&mut bytes, opt + 56, 0x4000); // SizeOfImage
    put_u32(&mut bytes, opt + 60, 0x200); // SizeOfHeaders
    put_u16(&mut bytes, opt + 68, 3); // console subsystem
    put_u64(&mut bytes, opt + 72, 0x10_0000);
    put_u64(&mut bytes, opt + 80, 0x1000);
    put_u64(&mut bytes, opt + 88, 0x10_0000);
    put_u64(&mut bytes, opt + 96, 0x1000);
    put_u32(&mut bytes, opt + 108, 16); // NumberOfRvaAndSizes
    let dirs = opt + 112;
    put_u32(&mut bytes, dirs + 1 * 8, 0x2000); // import directory
    put_u32(&mut bytes, dirs + 1 * 8 + 4, 0x28);
    put_u32(&mut bytes, dirs + 5 * 8, 0x2100); // base relocation directory
    put_u32(&mut bytes, dirs + 5 * 8 + 4, 12);

    let sections = opt + 0xF0;
    section_header(
        &mut bytes,
        sections,
        b".text",
        0x200,
        0x1000,
        0x200,
        0x200,
        0x6000_0020,
    );
    section_header(
        &mut bytes,
        sections + 40,
        b".rdata",
        0x400,
        0x2000,
        0x400,
        0x400,
        0x4000_0040,
    );
    section_header(
        &mut bytes,
        sections + 80,
        b".data",
        0x200,
        0x3000,
        0x200,
        0x800,
        0xC000_0040,
    );

    // Entry point machine code.
    #[rustfmt::skip]
    let code: &[u8] = &[
        0x48, 0x83, 0xEC, 0x28,                   // sub rsp, 0x28 (shadow space)
        0xB9, 0x11, 0x11, 0x11, 0x11,             // mov ecx, 0x11111111
        0xBA, 0x22, 0x22, 0x22, 0x22,             // mov edx, 0x22222222
        0x41, 0xB8, 0x33, 0x33, 0x33, 0x33,       // mov r8d, 0x33333333
        0x41, 0xB9, 0x44, 0x44, 0x44, 0x44,       // mov r9d, 0x44444444
        0xFF, 0x15, 0x40, 0x10, 0x00, 0x00,       // call qword ptr [rip + 0x1040] -> RVA 0x2060
        0x48, 0x83, 0xC4, 0x28,                   // add rsp, 0x28
        0xC3,                                     // ret
    ];
    bytes[0x200..0x200 + code.len()].copy_from_slice(code);

    // .rdata at raw 0x400 (RVA 0x2000).
    put_u32(&mut bytes, 0x400, 0x2040); // OriginalFirstThunk
    put_u32(&mut bytes, 0x400 + 12, 0x2080); // Name
    put_u32(&mut bytes, 0x400 + 16, IAT_RVA as u32);
    put_u64(&mut bytes, 0x440, 0x20A0); // INT[0] -> hint/name
    put_u64(&mut bytes, 0x460, 0x20A0); // IAT[0] placeholder
    bytes[0x480..0x489].copy_from_slice(b"host.dll\0");
    put_u16(&mut bytes, 0x4A0, 0);
    bytes[0x4A2..0x4AC].copy_from_slice(b"GetAnswer\0");

    // Relocation block at RVA 0x2100 (raw 0x500): DIR64 at RVA 0x3000.
    put_u32(&mut bytes, 0x500, DATA_RVA as u32);
    put_u32(&mut bytes, 0x504, 12);
    put_u16(&mut bytes, 0x508, 0xA000);

    // .data at raw 0x800: pointer to entry point in preferred-base form.
    put_u64(&mut bytes, 0x800, IMAGE_BASE + ENTRY_RVA);
    bytes
}

static SERIAL: Mutex<()> = Mutex::new(());

#[cfg(target_arch = "x86_64")]
core::arch::global_asm!(
    r#"
    .globl test_clobber_win64_callee_saved
    .type test_clobber_win64_callee_saved, @function
    test_clobber_win64_callee_saved:
        pxor xmm6, xmm6
        xor edi, edi
        xor esi, esi
        ret
    .size test_clobber_win64_callee_saved, .-test_clobber_win64_callee_saved
    "#
);

#[cfg(target_arch = "x86_64")]
unsafe extern "C" {
    fn test_clobber_win64_callee_saved();
}

/// Entry code that loads sentinels into RDI, RSI, and XMM6, calls the host import, then verifies
/// all three callee-saved values survived and returns 0xA1 (or 0xBAD on mismatch).
fn build_abi_check_code() -> Vec<u8> {
    let mut code = Vec::new();
    let mut jne_fixups = Vec::new();
    let emit = |code: &mut Vec<u8>, bytes: &[u8]| code.extend_from_slice(bytes);
    emit(&mut code, &[0x48, 0x83, 0xEC, 0x28]); // sub rsp, 0x28
    emit(&mut code, &[0x48, 0xBF]); // mov rdi, imm64
    code.extend_from_slice(&0x1122_3344_5566_7788u64.to_le_bytes());
    emit(&mut code, &[0x48, 0xBE]); // mov rsi, imm64
    code.extend_from_slice(&0x8877_6655_4433_2211u64.to_le_bytes());
    emit(&mut code, &[0x48, 0xB8]); // mov rax, imm64
    code.extend_from_slice(&0xDEAD_BEEF_CAFE_F00Du64.to_le_bytes());
    emit(&mut code, &[0x66, 0x48, 0x0F, 0x6E, 0xF0]); // movq xmm6, rax
    emit(&mut code, &[0xB9, 0x11, 0x11, 0x11, 0x11]); // mov ecx, 0x11111111
    emit(&mut code, &[0xBA, 0x22, 0x22, 0x22, 0x22]); // mov edx, 0x22222222
    emit(&mut code, &[0x41, 0xB8, 0x33, 0x33, 0x33, 0x33]); // mov r8d, 0x33333333
    emit(&mut code, &[0x41, 0xB9, 0x44, 0x44, 0x44, 0x44]); // mov r9d, 0x44444444
    emit(&mut code, &[0xFF, 0x15]); // call qword ptr [rip + disp32]
    let next_rip = ENTRY_RVA + code.len() as u64 + 4;
    let disp = (IMAGE_BASE + IAT_RVA) as i64 - (IMAGE_BASE + next_rip) as i64;
    code.extend_from_slice(&(disp as i32).to_le_bytes());
    let emit_jne_fail = |code: &mut Vec<u8>, fixups: &mut Vec<usize>| {
        emit(code, &[0x0F, 0x85, 0, 0, 0, 0]); // jne rel32
        fixups.push(code.len() - 4);
    };
    emit(&mut code, &[0x48, 0xB9]); // mov rcx, 0x1122334455667788
    code.extend_from_slice(&0x1122_3344_5566_7788u64.to_le_bytes());
    emit(&mut code, &[0x48, 0x39, 0xCF]); // cmp rdi, rcx
    emit_jne_fail(&mut code, &mut jne_fixups);
    emit(&mut code, &[0x48, 0xB9]); // mov rcx, 0x8877665544332211
    code.extend_from_slice(&0x8877_6655_4433_2211u64.to_le_bytes());
    emit(&mut code, &[0x48, 0x39, 0xCE]); // cmp rsi, rcx
    emit_jne_fail(&mut code, &mut jne_fixups);
    emit(&mut code, &[0x66, 0x48, 0x0F, 0x7E, 0xF0]); // movq rax, xmm6
    emit(&mut code, &[0x48, 0xB9]); // mov rcx, 0xDEADBEEFCAFEF00D
    code.extend_from_slice(&0xDEAD_BEEF_CAFE_F00Du64.to_le_bytes());
    emit(&mut code, &[0x48, 0x39, 0xC8]); // cmp rax, rcx
    emit_jne_fail(&mut code, &mut jne_fixups);
    emit(&mut code, &[0xB8, 0xA1, 0x00, 0x00, 0x00]); // mov eax, 0xA1
    emit(&mut code, &[0x48, 0x83, 0xC4, 0x28]); // add rsp, 0x28
    emit(&mut code, &[0xC3]); // ret
    let fail_offset = code.len();
    emit(&mut code, &[0xB8, 0xAD, 0x0B, 0x00, 0x00]); // mov eax, 0xBAD
    emit(&mut code, &[0x48, 0x83, 0xC4, 0x28]);
    emit(&mut code, &[0xC3]);
    for fixup in jne_fixups {
        let next = fixup + 4;
        let rel = (fail_offset as i64 - next as i64) as i32;
        code[fixup..fixup + 4].copy_from_slice(&rel.to_le_bytes());
    }
    code
}

#[test]
fn thunk_preserves_windows_callee_saved_registers() {
    let _guard = SERIAL.lock().unwrap();
    let mut bytes = synthetic_pe();
    let code = build_abi_check_code();
    assert!(code.len() <= 0x200);
    bytes[0x200..0x400].fill(0xCC);
    bytes[0x200..0x200 + code.len()].copy_from_slice(&code);
    let mut registry = HostRegistry::new();
    registry.register("host.dll", "GetAnswer", |_| {
        // SAFETY: intentionally clobbers caller's callee-saved state as seen by the Win64 ABI;
        // the thunk bridge must preserve it around the host callback.
        unsafe { test_clobber_win64_callee_saved() };
        0x42
    });
    let loaded = LoadedImage::load(&bytes, &registry).expect("load ABI-check PE");
    // SAFETY: generated entry code only calls the registered thunk and verifies registers.
    let result = unsafe { loaded.call_entry() }.expect("call ABI-check entry");
    assert_eq!(
        result, 0xA1,
        "callee-saved register was clobbered across host thunk"
    );
}

#[test]
fn parses_pe32_plus_headers_imports_and_relocations() {
    let bytes = synthetic_pe();
    let image = PeImage::parse(&bytes).expect("parse synthetic PE");
    assert_eq!(image.info.machine, 0x8664);
    assert_eq!(image.info.image_base, IMAGE_BASE);
    assert_eq!(image.info.entry_point_rva as u64, ENTRY_RVA);
    assert_eq!(image.info.sections.len(), 3);
    assert_eq!(image.info.imports.len(), 1);
    let import = &image.info.imports[0];
    assert_eq!(import.module, "host.dll");
    assert_eq!(import.name.as_deref(), Some("GetAnswer"));
    assert_eq!(import.iat_rva, IAT_RVA as u32);
    assert_eq!(image.info.relocations.len(), 1);
    assert_eq!(image.info.relocations[0].rva, DATA_RVA as u32);

    assert!(PeImage::parse(&bytes[..0x50]).is_err());
    let mut windows32 = bytes.clone();
    put_u16(&mut windows32, 0x98, 0x10b);
    assert!(PeImage::parse(&windows32).is_err());
}

#[test]
fn loads_image_and_bridges_win64_import_call_to_host_handler() {
    let _guard = SERIAL.lock().unwrap();
    let bytes = synthetic_pe();
    let seen: Arc<Mutex<Option<[u64; 4]>>> = Arc::new(Mutex::new(None));
    let seen_by_handler = seen.clone();
    let mut registry = HostRegistry::new();
    registry.register("host.dll", "GetAnswer", move |call| {
        *seen_by_handler.lock().unwrap() = Some(call.int_args4());
        0x1234_5678_9ABC_DEF0
    });

    let loaded = LoadedImage::load(&bytes, &registry).expect("load synthetic PE");
    assert_eq!(loaded.base(), IMAGE_BASE);
    assert_eq!(loaded.relocations.delta, 0);
    assert_eq!(loaded.relocations.applied, 0);
    assert_eq!(loaded.imports.len(), 1);
    let import = &loaded.imports[0];
    assert_eq!(import.key(), "host.dll!GetAnswer");
    assert!(import.registered);
    assert_eq!(import.iat_va, IMAGE_BASE + IAT_RVA);

    // SAFETY: synthetic entry point only calls the registered host thunk and returns.
    let result = unsafe { loaded.call_entry() }.expect("call synthetic entry point");
    assert_eq!(result, 0x1234_5678_9ABC_DEF0);
    assert_eq!(
        *seen.lock().unwrap(),
        Some([0x1111_1111, 0x2222_2222, 0x3333_3333, 0x4444_4444])
    );
    let records = loaded.records();
    assert_eq!(records.len(), 1);
    assert_eq!(records[0].key, "host.dll!GetAnswer");
    assert_eq!(records[0].returned, 0x1234_5678_9ABC_DEF0);
    assert!(records[0].registered);
    assert_eq!(loaded.total_calls(), 1);
}

#[test]
fn import_thunk_places_float_return_in_xmm0() {
    let _guard = SERIAL.lock().unwrap();
    let mut bytes = synthetic_pe();
    #[rustfmt::skip]
    let code: &[u8] = &[
        0x48, 0x83, 0xEC, 0x28,                         // sub rsp, 0x28
        0xFF, 0x15, 0x56, 0x10, 0x00, 0x00,             // call qword ptr [rip + 0x1056] -> IAT
        0x66, 0x0F, 0x7E, 0xC0,                         // movd eax, xmm0
        0x48, 0x83, 0xC4, 0x28,                         // add rsp, 0x28
        0xC3,                                           // ret
    ];
    bytes[0x200..0x200 + code.len()].copy_from_slice(code);
    let mut registry = HostRegistry::new();
    registry.register("host.dll", "GetAnswer", |_| 0x3fc0_0000);
    let loaded = LoadedImage::load(&bytes, &registry).expect("load synthetic PE");
    // SAFETY: entry only calls a registered host thunk and returns XMM0 bits in EAX.
    let result = unsafe { loaded.call_entry() }.expect("call entry");
    assert_eq!(result, 0x3fc0_0000);
}

#[test]
fn unresolved_import_logs_call_and_returns_zero() {
    let _guard = SERIAL.lock().unwrap();
    let bytes = synthetic_pe();
    let registry = HostRegistry::new();
    let loaded = LoadedImage::load(&bytes, &registry).expect("load synthetic PE");
    assert!(!loaded.imports[0].registered);
    // SAFETY: synthetic entry point only calls the fallback thunk and returns.
    let result = unsafe { loaded.call_entry() }.expect("call synthetic entry point");
    assert_eq!(result, 0);
    let records = loaded.records();
    assert_eq!(records.len(), 1);
    assert_eq!(records[0].key, "host.dll!GetAnswer");
    assert!(!records[0].registered);
    assert_eq!(
        records[0].args,
        [0x1111_1111, 0x2222_2222, 0x3333_3333, 0x4444_4444]
    );
}

#[test]
fn relocates_dir64_and_executes_at_forced_base() {
    let _guard = SERIAL.lock().unwrap();
    let bytes = synthetic_pe();
    let base = 0x1_8000_0000u64;
    let mut registry = HostRegistry::new();
    registry.register("host.dll", "GetAnswer", |_| 0x77);
    let loaded = LoadedImage::load_with_options(&bytes, &registry, LoadOptions::with_base(base))
        .expect("load synthetic PE at forced base");
    assert_eq!(loaded.base(), base);
    assert_eq!(loaded.relocations.delta, base - IMAGE_BASE);
    assert_eq!(loaded.relocations.applied, 1);
    // SAFETY: reading the mapped .data qword after relocation.
    let relocated = unsafe { ((loaded.base() + DATA_RVA) as *const u64).read_unaligned() };
    assert_eq!(relocated, base + ENTRY_RVA);
    // SAFETY: synthetic entry point only calls the registered host thunk and returns.
    let result = unsafe { loaded.call_entry() }.expect("call relocated entry point");
    assert_eq!(result, 0x77);
}

const TLS_INDEX_RVA: u64 = 0x3040;
const TLS_CALLBACK_RCX_RVA: u64 = 0x3048;
const TLS_CALLBACK_RDX_RVA: u64 = 0x3050;
const TLS_CALLBACK_FLAG_RVA: u64 = 0x3058;

/// Synthetic PE32+ image with a TLS directory, one callback, and an entry point that returns
/// the first qword of its TLS block read through `GS:[0x58]`.
fn synthetic_tls_pe() -> Vec<u8> {
    let mut bytes = synthetic_pe();
    let opt = 0x98;
    let dirs = opt + 112;
    put_u32(&mut bytes, dirs + 9 * 8, 0x2300); // TLS directory RVA
    put_u32(&mut bytes, dirs + 9 * 8 + 4, 40);

    // Entry point: return *(u64*)(*(u64*)(GS:[0x58])). Low 32-bit form uses the TLS index.
    #[rustfmt::skip]
    let entry: &[u8] = &[
        0x48, 0x83, 0xEC, 0x28,                         // sub rsp, 0x28
        0x65, 0x48, 0x8B, 0x04, 0x25, 0x58, 0x00, 0x00, 0x00, // mov rax, gs:[0x58]
        0x48, 0x8B, 0x00,                               // mov rax, [rax]
        0x48, 0x8B, 0x00,                               // mov rax, [rax]
        0x48, 0x83, 0xC4, 0x28,                         // add rsp, 0x28
        0xC3,                                           // ret
    ];
    bytes[0x200..0x200 + entry.len()].copy_from_slice(entry);

    // Callback at RVA 0x1100 records its (DllHandle, Reason) arguments and a flag in .data.
    #[rustfmt::skip]
    let callback: &[u8] = &[
        0x48, 0x89, 0x0D, 0x41, 0x1F, 0x00, 0x00,       // mov [rip+0x1f41], rcx -> RVA 0x3048
        0x48, 0x89, 0x15, 0x42, 0x1F, 0x00, 0x00,       // mov [rip+0x1f42], rdx -> RVA 0x3050
        0xC6, 0x05, 0x43, 0x1F, 0x00, 0x00, 0x01,       // mov byte [rip+0x1f43], 1 -> RVA 0x3058
        0xC3,                                           // ret
    ];
    bytes[0x300..0x300 + callback.len()].copy_from_slice(callback);

    // TLS directory at RVA 0x2300, callback array at 0x2330, raw template at 0x2340.
    put_u64(&mut bytes, 0x700, IMAGE_BASE + 0x2340);
    put_u64(&mut bytes, 0x708, IMAGE_BASE + 0x2348);
    put_u64(&mut bytes, 0x710, IMAGE_BASE + TLS_INDEX_RVA);
    put_u64(&mut bytes, 0x718, IMAGE_BASE + 0x2330);
    put_u32(&mut bytes, 0x720, 24); // SizeOfZeroFill
    put_u32(&mut bytes, 0x724, 0);
    put_u64(&mut bytes, 0x730, IMAGE_BASE + 0x1100);
    put_u64(&mut bytes, 0x738, 0);
    put_u64(&mut bytes, 0x740, 0x1122_3344_5566_7788);
    bytes
}

struct GsGuard(u64);

impl Drop for GsGuard {
    fn drop(&mut self) {
        // SAFETY: restores the GS base saved before the test changed it.
        unsafe {
            libc::syscall(0x1001 /* ARCH_SET_GS */, self.0);
        }
    }
}

#[test]
fn initializes_tls_block_and_runs_callbacks() {
    let _guard = SERIAL.lock().unwrap();
    let bytes = synthetic_tls_pe();
    let registry = HostRegistry::new();
    let mut loaded = LoadedImage::load(&bytes, &registry).expect("load TLS synthetic PE");
    assert_eq!(loaded.base(), IMAGE_BASE);

    let mut teb = vec![0u8; 0x2000];
    let teb_base = teb.as_mut_ptr() as u64;
    let mut previous_gs = 0u64;
    // SAFETY: reads the current thread's GS base into a valid local buffer.
    let get_rc = unsafe {
        libc::syscall(
            libc::SYS_arch_prctl,
            0x1004, /* ARCH_GET_GS */
            &mut previous_gs as *mut u64,
        )
    };
    assert_eq!(get_rc, 0, "ARCH_GET_GS failed");
    // SAFETY: installs the test-owned TEB as this thread's GS base; restored by GsGuard.
    let set_rc = unsafe { libc::syscall(libc::SYS_arch_prctl, 0x1001, teb_base) };
    assert_eq!(set_rc, 0, "ARCH_SET_GS failed");
    let _restore = GsGuard(previous_gs);

    let report = loaded
        .setup_tls(teb_base)
        .expect("setup_tls succeeds")
        .expect("image has TLS");
    assert_eq!(report.index, 0);
    assert_eq!(report.raw_size, 8);
    assert_eq!(report.zero_fill, 24);
    assert_eq!(report.callbacks_run, 1);

    // SAFETY: offsets are within the mapped writable image.
    unsafe {
        let index = (loaded.base() + TLS_INDEX_RVA) as *const u32;
        assert_eq!(index.read_unaligned(), 0);
        let rcx = ((loaded.base() + TLS_CALLBACK_RCX_RVA) as *const u64).read_unaligned();
        let rdx = ((loaded.base() + TLS_CALLBACK_RDX_RVA) as *const u64).read_unaligned();
        let flag = *((loaded.base() + TLS_CALLBACK_FLAG_RVA) as *const u8);
        assert_eq!(rcx, IMAGE_BASE);
        assert_eq!(rdx, 1); // DLL_PROCESS_ATTACH
        assert_eq!(flag, 1);
    }

    // SAFETY: TEB is the live test buffer; pointer chain targets the leaked TLS block.
    let block_ptr = unsafe {
        let array = *((teb_base + 0x58) as *const u64);
        assert_ne!(array, 0);
        let block = *(array as *const u64);
        assert_ne!(block, 0);
        let first = *(block as *const u64);
        assert_eq!(first, 0x1122_3344_5566_7788);
        let zero_fill = std::slice::from_raw_parts((block + 8) as *const u8, 24);
        assert!(zero_fill.iter().all(|&b| b == 0));
        block
    };
    assert_ne!(block_ptr, 0);

    // SAFETY: entry only reads its TLS block via GS and returns.
    let result = unsafe { loaded.call_entry() }.expect("call TLS entry");
    assert_eq!(result, 0x1122_3344_5566_7788);

    // A thread created later gets a fresh copy of the TLS block and a DLL_THREAD_ATTACH
    // callback before its start routine runs.
    let mut teb2 = vec![0u8; 0x2000];
    let teb2_base = teb2.as_mut_ptr() as u64;
    // SAFETY: teb2 is a live writable TEB-sized buffer.
    let state = unsafe { larp_runtime::tls::initialize_thread(teb2_base) }
        .expect("initialize thread TLS")
        .expect("image has TLS");
    // SAFETY: offsets are within the mapped writable image.
    unsafe {
        let rdx = ((loaded.base() + TLS_CALLBACK_RDX_RVA) as *const u64).read_unaligned();
        assert_eq!(rdx, 2); // DLL_THREAD_ATTACH
        let flag = *((loaded.base() + TLS_CALLBACK_FLAG_RVA) as *const u8);
        assert_eq!(flag, 1);
    }
    // SAFETY: TEB2 is the live test buffer; pointer chain targets the leaked thread TLS block.
    unsafe {
        let array = *((teb2_base + 0x58) as *const u64);
        assert_ne!(array, 0);
        let block = *(array as *const u64);
        assert_ne!(block, 0);
        assert_ne!(block, block_ptr);
        assert_eq!(*(block as *const u64), 0x1122_3344_5566_7788);
    }
    // SAFETY: the image and thunks are still live and the callback only records its arguments.
    unsafe { state.run_thread_detach() };
    // SAFETY: offsets are within the mapped writable image.
    unsafe {
        let rdx = ((loaded.base() + TLS_CALLBACK_RDX_RVA) as *const u64).read_unaligned();
        assert_eq!(rdx, 3); // DLL_THREAD_DETACH
    }
}

#[test]
fn local_image_inventory_when_supplied() {
    let Some(path) = std::env::var_os("LARP_RUNTIME_IMAGE") else {
        return;
    };
    let _guard = SERIAL.lock().unwrap();
    let bytes = std::fs::read(&path).expect("read local PE image");
    let image = PeImage::parse(&bytes).expect("parse local PE image");
    assert_eq!(image.info.machine, 0x8664);
    assert_eq!(image.info.sections.len() > 0, true);
    assert_eq!(image.info.imports.len() > 0, true);
    assert!(image.info.relocations.iter().all(|r| {
        matches!(
            r.kind,
            larp_runtime::RelocationKind::Dir64
                | larp_runtime::RelocationKind::HighLow
                | larp_runtime::RelocationKind::Absolute
        )
    }));
    let registry = HostRegistry::new();
    let loaded = LoadedImage::load(&bytes, &registry).expect("map local PE image");
    assert_ne!(loaded.base(), 0);
    assert_eq!(loaded.imports().len(), image.info.imports.len());
}
