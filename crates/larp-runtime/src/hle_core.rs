//! Minimal platform-neutral host services needed by early PE/CRT startup.
//!
//! These handlers demonstrate the HLE boundary: the loaded image calls Windows x64 imports,
//! the loader routes them through generated thunks, and these Rust functions service them on
//! Linux without Wine/Proton.

use crate::host::{HostCall, HostRegistry, resolve_dynamic_export};
use crate::teb;
use crate::win64::{call_entry_win64, call_win64_args};
use std::collections::{HashMap, HashSet};
use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicI32, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, RwLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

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
static NEXT_THREAD_ID: AtomicU32 = AtomicU32::new(0x1000);
static RAND_STATE: AtomicU32 = AtomicU32::new(1);
static CRT_ERRNO: AtomicI32 = AtomicI32::new(0);
static ONEXIT_TABLE: OnceLock<u64> = OnceLock::new();

fn next_thread_id() -> u32 {
    NEXT_THREAD_ID.fetch_add(1, Ordering::Relaxed)
}

struct ThreadState {
    started: bool,
    finished: bool,
    exit_code: u32,
}

/// Host-side object for a guest thread created through `CreateThread`.
struct ThreadObject {
    state: Mutex<ThreadState>,
    start_cv: Condvar,
    done_cv: Condvar,
}

impl ThreadObject {
    fn new(suspended: bool) -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(ThreadState {
                started: !suspended,
                finished: false,
                exit_code: 0,
            }),
            start_cv: Condvar::new(),
            done_cv: Condvar::new(),
        })
    }

    fn wait_until_started(&self) {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        while !state.started {
            state = self
                .start_cv
                .wait(state)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
        }
    }

    fn resume(&self) -> u32 {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let was_suspended = !state.started;
        state.started = true;
        drop(state);
        self.start_cv.notify_all();
        u32::from(was_suspended)
    }

    fn finish(&self, exit_code: u32) {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        state.exit_code = exit_code;
        state.finished = true;
        drop(state);
        self.done_cv.notify_all();
    }

    /// Wait with Windows `WaitForSingleObject` timeout semantics.
    fn wait(&self, timeout_ms: u32) -> u64 {
        const WAIT_OBJECT_0: u64 = 0;
        const WAIT_TIMEOUT: u64 = 0x102;
        const INFINITE: u32 = u32::MAX;
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if state.finished {
            return WAIT_OBJECT_0;
        }
        if timeout_ms == 0 {
            return WAIT_TIMEOUT;
        }
        if timeout_ms == INFINITE {
            while !state.finished {
                state = self
                    .done_cv
                    .wait(state)
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
            }
            return WAIT_OBJECT_0;
        }
        let deadline = Instant::now() + Duration::from_millis(u64::from(timeout_ms));
        loop {
            if state.finished {
                return WAIT_OBJECT_0;
            }
            let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
                return WAIT_TIMEOUT;
            };
            let (next, result) = self
                .done_cv
                .wait_timeout(state, remaining)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            state = next;
            if result.timed_out() && !state.finished {
                return WAIT_TIMEOUT;
            }
        }
    }

    fn exit_code(&self) -> u32 {
        let state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if state.finished {
            state.exit_code
        } else {
            259 // STILL_ACTIVE
        }
    }

    fn is_finished(&self) -> bool {
        self.state
            .lock()
            .map(|state| state.finished)
            .unwrap_or(true)
    }
}

fn thread_table() -> &'static Mutex<HashMap<u64, Arc<ThreadObject>>> {
    static THREADS: OnceLock<Mutex<HashMap<u64, Arc<ThreadObject>>>> = OnceLock::new();
    THREADS.get_or_init(|| Mutex::new(HashMap::new()))
}

fn lookup_thread(handle: u64) -> Option<Arc<ThreadObject>> {
    thread_table()
        .lock()
        .ok()
        .and_then(|table| table.get(&handle).cloned())
}

enum SyncKind {
    Event { manual_reset: bool, signaled: bool },
    Semaphore { count: u32, maximum: u32 },
    Mutex { owner: Option<u32>, recursion: u32 },
}

struct SyncObject {
    kind: Mutex<SyncKind>,
    cv: Condvar,
}

impl SyncObject {
    fn event(manual_reset: bool, initial_state: bool) -> Arc<Self> {
        Arc::new(Self {
            kind: Mutex::new(SyncKind::Event {
                manual_reset,
                signaled: initial_state,
            }),
            cv: Condvar::new(),
        })
    }

    fn semaphore(initial: u32, maximum: u32) -> Arc<Self> {
        Arc::new(Self {
            kind: Mutex::new(SyncKind::Semaphore {
                count: initial.min(maximum),
                maximum: maximum.max(1),
            }),
            cv: Condvar::new(),
        })
    }

    fn mutex(initial_owner: bool) -> Arc<Self> {
        Arc::new(Self {
            kind: Mutex::new(SyncKind::Mutex {
                owner: if initial_owner {
                    Some(current_tid())
                } else {
                    None
                },
                recursion: u32::from(initial_owner),
            }),
            cv: Condvar::new(),
        })
    }

    fn is_available(&self, _tid: u32) -> bool {
        let state = self
            .kind
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        match &*state {
            SyncKind::Event { signaled, .. } => *signaled,
            SyncKind::Semaphore { count, .. } => *count > 0,
            SyncKind::Mutex { owner, .. } => owner.is_none() || *owner == Some(current_tid()),
        }
    }

    /// Consume a signaled state after a successful wait (auto-reset event, semaphore count, mutex).
    fn consume(&self) {
        let tid = current_tid();
        let mut state = self
            .kind
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        match &mut *state {
            SyncKind::Event {
                manual_reset,
                signaled,
            } => {
                if !*manual_reset {
                    *signaled = false;
                }
            }
            SyncKind::Semaphore { count, .. } => {
                if *count > 0 {
                    *count -= 1;
                }
            }
            SyncKind::Mutex { owner, recursion } => {
                if owner.is_none() {
                    *owner = Some(tid);
                    *recursion = 1;
                } else if *owner == Some(tid) {
                    *recursion = recursion.saturating_add(1);
                }
            }
        }
    }

    fn wait(&self, timeout_ms: u32, alertable_ignored: bool) -> u64 {
        let _ = alertable_ignored;
        const WAIT_OBJECT_0: u64 = 0;
        const WAIT_TIMEOUT: u64 = 0x102;
        const INFINITE: u32 = u32::MAX;
        let tid = current_tid();
        let mut state = self
            .kind
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let deadline = if timeout_ms == INFINITE || timeout_ms == 0 {
            None
        } else {
            Some(Instant::now() + Duration::from_millis(u64::from(timeout_ms)))
        };
        loop {
            let ready = match &mut *state {
                SyncKind::Event {
                    signaled,
                    manual_reset,
                } => {
                    if *signaled {
                        if !*manual_reset {
                            *signaled = false;
                        }
                        true
                    } else {
                        false
                    }
                }
                SyncKind::Semaphore { count, .. } => {
                    if *count > 0 {
                        *count -= 1;
                        true
                    } else {
                        false
                    }
                }
                SyncKind::Mutex { owner, recursion } => {
                    if owner.is_none() {
                        *owner = Some(tid);
                        *recursion = 1;
                        true
                    } else if *owner == Some(tid) {
                        *recursion = recursion.saturating_add(1);
                        true
                    } else {
                        false
                    }
                }
            };
            if ready {
                return WAIT_OBJECT_0;
            }
            if timeout_ms == 0 {
                return WAIT_TIMEOUT;
            }
            if let Some(deadline) = deadline {
                let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
                    return WAIT_TIMEOUT;
                };
                let (next, outcome) = self
                    .cv
                    .wait_timeout(state, remaining)
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                state = next;
                if outcome.timed_out() && Instant::now() >= deadline {
                    return WAIT_TIMEOUT;
                }
            } else {
                state = self
                    .cv
                    .wait(state)
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
            }
        }
    }

    fn set_event(&self) {
        let mut state = self
            .kind
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let SyncKind::Event { signaled, .. } = &mut *state {
            *signaled = true;
            drop(state);
            self.cv.notify_all();
        }
    }

    fn reset_event(&self) {
        let mut state = self
            .kind
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let SyncKind::Event { signaled, .. } = &mut *state {
            *signaled = false;
        }
    }

    fn release_semaphore(&self, release_count: u32) -> Option<u32> {
        if release_count == 0 {
            return None;
        }
        let mut state = self
            .kind
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let SyncKind::Semaphore { count, maximum } = &mut *state {
            let previous = *count;
            let next = previous.checked_add(release_count)?;
            if next > *maximum {
                return None;
            }
            *count = next;
            drop(state);
            self.cv.notify_all();
            Some(previous)
        } else {
            None
        }
    }

    fn release_mutex(&self) -> bool {
        let tid = current_tid();
        let mut state = self
            .kind
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let SyncKind::Mutex { owner, recursion } = &mut *state {
            if *owner != Some(tid) {
                return false;
            }
            if *recursion > 1 {
                *recursion -= 1;
            } else {
                *owner = None;
                *recursion = 0;
                drop(state);
                self.cv.notify_all();
            }
            true
        } else {
            false
        }
    }
}

fn sync_table() -> &'static Mutex<HashMap<u64, Arc<SyncObject>>> {
    static SYNCS: OnceLock<Mutex<HashMap<u64, Arc<SyncObject>>>> = OnceLock::new();
    SYNCS.get_or_init(|| Mutex::new(HashMap::new()))
}

fn lookup_sync(handle: u64) -> Option<Arc<SyncObject>> {
    sync_table()
        .lock()
        .ok()
        .and_then(|table| table.get(&handle).cloned())
}

fn insert_sync(object: Arc<SyncObject>) -> u64 {
    let handle = next_handle();
    if let Ok(mut table) = sync_table().lock() {
        table.insert(handle, object);
    }
    handle
}

fn handle_is_satisfied(handle: u64) -> bool {
    if let Some(thread) = lookup_thread(handle) {
        thread.is_finished()
    } else if let Some(sync) = lookup_sync(handle) {
        sync.is_available(current_tid())
    } else {
        true
    }
}

fn consume_handle(handle: u64) {
    if let Some(sync) = lookup_sync(handle) {
        sync.consume();
    }
}

struct ReentrantState {
    owner: Option<u32>,
    recursion: u32,
}

struct ReentrantLock {
    state: Mutex<ReentrantState>,
    cv: Condvar,
}

fn critical_section_table() -> &'static Mutex<HashMap<u64, Arc<ReentrantLock>>> {
    static LOCKS: OnceLock<Mutex<HashMap<u64, Arc<ReentrantLock>>>> = OnceLock::new();
    LOCKS.get_or_init(|| Mutex::new(HashMap::new()))
}

fn critical_section_for(address: u64) -> Arc<ReentrantLock> {
    let mut table = critical_section_table()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    table
        .entry(address)
        .or_insert_with(|| {
            Arc::new(ReentrantLock {
                state: Mutex::new(ReentrantState {
                    owner: None,
                    recursion: 0,
                }),
                cv: Condvar::new(),
            })
        })
        .clone()
}

fn enter_critical_section(address: u64) {
    if address == 0 {
        return;
    }
    let tid = current_tid();
    let lock = critical_section_for(address);
    let mut state = lock
        .state
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    while state.owner.is_some() && state.owner != Some(tid) {
        state = lock
            .cv
            .wait(state)
            .unwrap_or_else(|poisoned| poisoned.into_inner());
    }
    if state.owner == Some(tid) {
        state.recursion = state.recursion.saturating_add(1);
    } else {
        state.owner = Some(tid);
        state.recursion = 1;
    }
}

fn leave_critical_section(address: u64) {
    if address == 0 {
        return;
    }
    let tid = current_tid();
    let Some(lock) = critical_section_table()
        .lock()
        .ok()
        .and_then(|table| table.get(&address).cloned())
    else {
        return;
    };
    let mut state = lock
        .state
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if state.owner != Some(tid) {
        return;
    }
    if state.recursion > 1 {
        state.recursion -= 1;
    } else {
        state.owner = None;
        state.recursion = 0;
        drop(state);
        lock.cv.notify_all();
    }
}

fn try_enter_critical_section(address: u64) -> bool {
    if address == 0 {
        return false;
    }
    let tid = current_tid();
    let lock = critical_section_for(address);
    let mut state = lock
        .state
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if state.owner.is_none() {
        state.owner = Some(tid);
        state.recursion = 1;
        true
    } else if state.owner == Some(tid) {
        state.recursion = state.recursion.saturating_add(1);
        true
    } else {
        false
    }
}

struct SrwState {
    readers: u32,
    writer: Option<u32>,
    waiting_writers: u32,
}

struct SrwLock {
    state: Mutex<SrwState>,
    cv: Condvar,
}

fn srw_table() -> &'static Mutex<HashMap<u64, Arc<SrwLock>>> {
    static LOCKS: OnceLock<Mutex<HashMap<u64, Arc<SrwLock>>>> = OnceLock::new();
    LOCKS.get_or_init(|| Mutex::new(HashMap::new()))
}

fn srw_for(address: u64) -> Arc<SrwLock> {
    let mut table = srw_table()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    table
        .entry(address)
        .or_insert_with(|| {
            Arc::new(SrwLock {
                state: Mutex::new(SrwState {
                    readers: 0,
                    writer: None,
                    waiting_writers: 0,
                }),
                cv: Condvar::new(),
            })
        })
        .clone()
}

fn acquire_srw_exclusive(address: u64) {
    if address == 0 {
        return;
    }
    let lock = srw_for(address);
    let tid = current_tid();
    let mut state = lock
        .state
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    state.waiting_writers = state.waiting_writers.saturating_add(1);
    while state.writer.is_some() || state.readers != 0 {
        state = lock
            .cv
            .wait(state)
            .unwrap_or_else(|poisoned| poisoned.into_inner());
    }
    state.waiting_writers = state.waiting_writers.saturating_sub(1);
    state.writer = Some(tid);
}

fn try_acquire_srw_exclusive(address: u64) -> bool {
    if address == 0 {
        return false;
    }
    let lock = srw_for(address);
    let tid = current_tid();
    let mut state = lock
        .state
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if state.writer.is_none() && state.readers == 0 {
        state.writer = Some(tid);
        true
    } else {
        false
    }
}

fn release_srw_exclusive(address: u64) {
    if address == 0 {
        return;
    }
    let Some(lock) = srw_table()
        .lock()
        .ok()
        .and_then(|table| table.get(&address).cloned())
    else {
        return;
    };
    let mut state = lock
        .state
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if state.writer.take().is_some() {
        drop(state);
        lock.cv.notify_all();
    }
}

fn acquire_srw_shared(address: u64) {
    if address == 0 {
        return;
    }
    let lock = srw_for(address);
    let mut state = lock
        .state
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    while state.writer.is_some() || state.waiting_writers != 0 {
        state = lock
            .cv
            .wait(state)
            .unwrap_or_else(|poisoned| poisoned.into_inner());
    }
    state.readers = state.readers.saturating_add(1);
}

fn try_acquire_srw_shared(address: u64) -> bool {
    if address == 0 {
        return false;
    }
    let lock = srw_for(address);
    let mut state = lock
        .state
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if state.writer.is_none() && state.waiting_writers == 0 {
        state.readers = state.readers.saturating_add(1);
        true
    } else {
        false
    }
}

struct CondObject {
    generation: Mutex<u64>,
    cv: Condvar,
}

fn cond_table() -> &'static Mutex<HashMap<u64, Arc<CondObject>>> {
    static CONDS: OnceLock<Mutex<HashMap<u64, Arc<CondObject>>>> = OnceLock::new();
    CONDS.get_or_init(|| Mutex::new(HashMap::new()))
}

fn cond_for(address: u64) -> Arc<CondObject> {
    let mut table = cond_table()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    table
        .entry(address)
        .or_insert_with(|| {
            Arc::new(CondObject {
                generation: Mutex::new(0),
                cv: Condvar::new(),
            })
        })
        .clone()
}

fn wake_condition_variable(address: u64, wake_all: bool) {
    let cond = cond_for(address);
    let mut generation = cond
        .generation
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    *generation = generation.wrapping_add(1);
    drop(generation);
    if wake_all {
        cond.cv.notify_all();
    } else {
        cond.cv.notify_one();
    }
}

fn sleep_condition_variable(
    address: u64,
    timeout_ms: u32,
    unlock: impl FnOnce(),
    relock: impl FnOnce(),
) -> u64 {
    let cond = cond_for(address);
    let mut state = cond
        .generation
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let watched = *state;
    unlock();
    let mut signaled = false;
    if *state != watched {
        signaled = true;
    } else if timeout_ms == u32::MAX {
        while *state == watched {
            state = cond
                .cv
                .wait(state)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
        }
        signaled = true;
    } else if timeout_ms != 0 {
        let deadline = Instant::now() + Duration::from_millis(u64::from(timeout_ms));
        loop {
            if *state != watched {
                signaled = true;
                break;
            }
            let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
                break;
            };
            let (next, outcome) = cond
                .cv
                .wait_timeout(state, remaining)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            state = next;
            if *state != watched {
                signaled = true;
                break;
            }
            if outcome.timed_out() && Instant::now() >= deadline {
                break;
            }
        }
    }
    drop(state);
    relock();
    if signaled {
        1
    } else {
        LAST_ERROR.store(1460, Ordering::Relaxed); // ERROR_TIMEOUT
        0
    }
}

fn release_srw_shared(address: u64) {
    if address == 0 {
        return;
    }
    let Some(lock) = srw_table()
        .lock()
        .ok()
        .and_then(|table| table.get(&address).cloned())
    else {
        return;
    };
    let mut state = lock
        .state
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if state.readers > 0 {
        state.readers -= 1;
        if state.readers == 0 {
            drop(state);
            lock.cv.notify_all();
        }
    }
}

fn fs_root() -> PathBuf {
    static ROOT: OnceLock<PathBuf> = OnceLock::new();
    ROOT.get_or_init(|| {
        std::env::var_os("LARP_FS_ROOT")
            .map(PathBuf::from)
            .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")))
    })
    .clone()
}

/// Translate a Windows guest path (`X:\dir\file`, `\\?\X:\...`, or relative) into a Linux path
/// rooted at the configured filesystem root (process working directory by default).
fn resolve_guest_path(name: &str) -> PathBuf {
    let mut normalized = name.replace('\\', "/");
    if let Some(rest) = normalized.strip_prefix("//?/") {
        normalized = rest.to_string();
    }
    let bytes = normalized.as_bytes();
    if bytes.len() >= 2 && bytes[1] == b':' && bytes[0].is_ascii_alphabetic() {
        normalized = normalized[2..].to_string();
    }
    let mut path = fs_root();
    for component in normalized.split('/') {
        if component.is_empty() || component == "." {
            continue;
        }
        if component == ".." {
            path.pop();
        } else {
            path.push(component);
        }
    }
    path
}

fn read_guest_path(address: u64, wide: bool) -> Option<String> {
    if wide {
        read_wide_string(address)
    } else {
        read_c_string(address)
    }
}

struct FileObject {
    file: Mutex<File>,
}

fn file_table() -> &'static Mutex<HashMap<u64, Arc<FileObject>>> {
    static FILES: OnceLock<Mutex<HashMap<u64, Arc<FileObject>>>> = OnceLock::new();
    FILES.get_or_init(|| Mutex::new(HashMap::new()))
}

fn lookup_file(handle: u64) -> Option<Arc<FileObject>> {
    file_table()
        .lock()
        .ok()
        .and_then(|table| table.get(&handle).cloned())
}

fn insert_file(file: File) -> u64 {
    let handle = next_handle();
    let object = Arc::new(FileObject {
        file: Mutex::new(file),
    });
    if let Ok(mut table) = file_table().lock() {
        table.insert(handle, object);
    }
    handle
}

fn hle_create_file(call: &HostCall, wide: bool) -> u64 {
    let Some(name) = read_guest_path(call.rcx, wide) else {
        LAST_ERROR.store(87, Ordering::Relaxed);
        return u64::MAX;
    };
    let path = resolve_guest_path(&name);
    let access = call.rdx as u32;
    // SAFETY: ABI-compliant callers supply dwCreationDisposition and dwFlagsAndAttributes.
    let disposition = unsafe { call.int_arg(4) } as u32;
    let _flags = unsafe { call.int_arg(5) } as u32;
    let generic_read = (access & 0x8000_0000) != 0 || (access & 0x0000_0001) != 0;
    let generic_write = (access & 0x4000_0000) != 0 || (access & 0x0000_0002) != 0;
    let mut options = OpenOptions::new();
    match disposition {
        1 => {
            options.create_new(true).write(true);
        }
        2 => {
            options.create(true).truncate(true).write(true);
        }
        3 => {}
        4 => {
            options.create(true).write(true);
        }
        5 => {
            options.truncate(true).write(true);
        }
        _ => {}
    }
    if generic_read || !generic_write {
        options.read(true);
    }
    if generic_write {
        options.write(true);
    }
    match options.open(&path) {
        Ok(file) => {
            LAST_ERROR.store(0, Ordering::Relaxed);
            insert_file(file)
        }
        Err(error) => {
            let code = match error.kind() {
                std::io::ErrorKind::NotFound => 2,
                std::io::ErrorKind::PermissionDenied => 5,
                std::io::ErrorKind::AlreadyExists => 80,
                _ => 1,
            };
            LAST_ERROR.store(code, Ordering::Relaxed);
            u64::MAX
        }
    }
}

fn hle_get_file_attributes(call: &HostCall, wide: bool) -> u64 {
    let Some(name) = read_guest_path(call.rcx, wide) else {
        LAST_ERROR.store(87, Ordering::Relaxed);
        return u64::from(u32::MAX);
    };
    let path = resolve_guest_path(&name);
    match std::fs::metadata(&path) {
        Ok(metadata) => {
            LAST_ERROR.store(0, Ordering::Relaxed);
            if metadata.is_dir() {
                0x10 // FILE_ATTRIBUTE_DIRECTORY
            } else {
                0x80 // FILE_ATTRIBUTE_NORMAL
            }
        }
        Err(_) => {
            LAST_ERROR.store(2, Ordering::Relaxed);
            u64::from(u32::MAX)
        }
    }
}

fn write_u32(address: u64, value: u32) {
    if address != 0 {
        // SAFETY: optional out-pointer is writable when non-null.
        unsafe { (address as *mut u32).write_unaligned(value) };
    }
}

fn hle_read_file(call: &HostCall) -> u64 {
    let Some(object) = lookup_file(call.rcx) else {
        LAST_ERROR.store(6, Ordering::Relaxed);
        return 0;
    };
    let buffer = call.rdx;
    let count = call.r8 as usize;
    if buffer == 0 && count != 0 {
        LAST_ERROR.store(87, Ordering::Relaxed);
        return 0;
    }
    let mut bytes = vec![0u8; count];
    let mut file = object
        .file
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    // SAFETY: ABI-compliant callers pass lpOverlapped in stack slot 5.
    let overlapped = unsafe { call.int_arg(4) };
    let explicit_offset = if overlapped != 0 {
        // SAFETY: non-null Overlapped points at a readable OVERLAPPED struct.
        unsafe {
            let low = (overlapped.wrapping_add(0x10) as *const u32).read_unaligned();
            let high = (overlapped.wrapping_add(0x14) as *const u32).read_unaligned();
            Some((u64::from(high) << 32) | u64::from(low))
        }
    } else {
        None
    };
    let result = match explicit_offset {
        Some(offset) => std::os::unix::fs::FileExt::read_at(&*file, &mut bytes, offset),
        None => file.read(&mut bytes),
    };
    drop(file);
    match result {
        Ok(read) => {
            if read != 0 {
                // SAFETY: caller provides a writable buffer of at least `count` bytes.
                unsafe {
                    std::ptr::copy_nonoverlapping(bytes.as_ptr(), buffer as *mut u8, read);
                }
            }
            if overlapped != 0 {
                // SAFETY: non-null Overlapped points to a writable OVERLAPPED struct.
                unsafe {
                    (overlapped as *mut u64).write_unaligned(0);
                    (overlapped.wrapping_add(8) as *mut u64).write_unaligned(read as u64);
                }
            }
            write_u32(call.r9, read as u32);
            1
        }
        Err(_) => {
            LAST_ERROR.store(1, Ordering::Relaxed);
            0
        }
    }
}

fn hle_write_file(call: &HostCall) -> u64 {
    let Some(object) = lookup_file(call.rcx) else {
        LAST_ERROR.store(6, Ordering::Relaxed);
        return 0;
    };
    let buffer = call.rdx;
    let count = call.r8 as usize;
    // SAFETY: caller provides a readable buffer of `count` bytes when non-null.
    let data: &[u8] = if count == 0 {
        &[]
    } else if buffer == 0 {
        LAST_ERROR.store(87, Ordering::Relaxed);
        return 0;
    } else {
        unsafe { std::slice::from_raw_parts(buffer as *const u8, count) }
    };
    // SAFETY: ABI-compliant callers pass lpOverlapped in stack slot 5.
    let overlapped = unsafe { call.int_arg(4) };
    let explicit_offset = if overlapped != 0 {
        // SAFETY: non-null Overlapped points at a readable OVERLAPPED struct.
        unsafe {
            let low = (overlapped.wrapping_add(0x10) as *const u32).read_unaligned();
            let high = (overlapped.wrapping_add(0x14) as *const u32).read_unaligned();
            Some((u64::from(high) << 32) | u64::from(low))
        }
    } else {
        None
    };
    let mut file = object
        .file
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let result = match explicit_offset {
        Some(offset) => std::os::unix::fs::FileExt::write_at(&*file, data, offset),
        None => file.write(data),
    };
    drop(file);
    match result {
        Ok(written) => {
            if overlapped != 0 {
                // SAFETY: non-null Overlapped points to a writable OVERLAPPED struct.
                unsafe {
                    (overlapped as *mut u64).write_unaligned(0);
                    (overlapped.wrapping_add(8) as *mut u64).write_unaligned(written as u64);
                }
            }
            write_u32(call.r9, written as u32);
            1
        }
        Err(_) => {
            LAST_ERROR.store(1, Ordering::Relaxed);
            0
        }
    }
}

fn hle_get_file_size_ex(handle: u64, out_size: u64) -> u64 {
    let Some(object) = lookup_file(handle) else {
        LAST_ERROR.store(6, Ordering::Relaxed);
        return 0;
    };
    match object
        .file
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .metadata()
    {
        Ok(metadata) if out_size != 0 => {
            // SAFETY: caller supplies a writable LARGE_INTEGER out-pointer.
            unsafe { (out_size as *mut i64).write_unaligned(metadata.len() as i64) };
            1
        }
        Ok(_) => {
            LAST_ERROR.store(87, Ordering::Relaxed);
            0
        }
        Err(_) => {
            LAST_ERROR.store(1, Ordering::Relaxed);
            0
        }
    }
}

fn hle_get_file_size(handle: u64, out_high: u64) -> u64 {
    let Some(object) = lookup_file(handle) else {
        LAST_ERROR.store(6, Ordering::Relaxed);
        return 0;
    };
    match object
        .file
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .metadata()
    {
        Ok(metadata) => {
            if out_high != 0 {
                // SAFETY: optional high-dword out-pointer is writable when non-null.
                unsafe { (out_high as *mut u32).write_unaligned((metadata.len() >> 32) as u32) };
            }
            metadata.len() as u32 as u64
        }
        Err(_) => {
            LAST_ERROR.store(1, Ordering::Relaxed);
            0
        }
    }
}

fn hle_set_file_pointer_ex(call: &HostCall) -> u64 {
    let Some(object) = lookup_file(call.rcx) else {
        LAST_ERROR.store(6, Ordering::Relaxed);
        return 0;
    };
    let distance = call.rdx as i64;
    let out_new = call.r8;
    let method = call.r9 as u32;
    let mut file = object
        .file
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let seek = match method {
        0 => file.seek(SeekFrom::Start(distance.max(0) as u64)),
        1 => file.seek(SeekFrom::Current(distance)),
        2 => file.seek(SeekFrom::End(distance)),
        _ => {
            LAST_ERROR.store(87, Ordering::Relaxed);
            return 0;
        }
    };
    match seek {
        Ok(position) => {
            if out_new != 0 {
                // SAFETY: optional LARGE_INTEGER out-pointer is writable when non-null.
                unsafe { (out_new as *mut i64).write_unaligned(position as i64) };
            }
            1
        }
        Err(_) => {
            LAST_ERROR.store(1, Ordering::Relaxed);
            0
        }
    }
}

fn hle_get_file_time(call: &HostCall) -> u64 {
    let Some(object) = lookup_file(call.rcx) else {
        LAST_ERROR.store(6, Ordering::Relaxed);
        return 0;
    };
    let timestamp = object
        .file
        .lock()
        .ok()
        .and_then(|file| file.metadata().ok())
        .and_then(|metadata| metadata.modified().ok())
        .and_then(|time| time.duration_since(UNIX_EPOCH).ok())
        .map(|duration| {
            (duration.as_secs().saturating_add(WINDOWS_EPOCH_OFFSET_SECS))
                .saturating_mul(FILE_TIME_TICKS_PER_SEC)
                + u64::from(duration.subsec_nanos()) / 100
        })
        .unwrap_or_else(unix_filetime);
    for out in [call.rdx, call.r8, call.r9] {
        if out != 0 {
            // SAFETY: optional FILETIME out-pointer is writable when non-null.
            unsafe { (out as *mut u64).write_unaligned(timestamp) };
        }
    }
    1
}

fn hle_flush_file_buffers(handle: u64) -> u64 {
    if let Some(object) = lookup_file(handle) {
        let _ = object
            .file
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .sync_all();
        1
    } else {
        LAST_ERROR.store(6, Ordering::Relaxed);
        0
    }
}

fn create_guest_thread(
    start: u64,
    parameter: u64,
    stack_size: u64,
    creation_flags: u64,
    thread_id: u32,
) -> Option<Arc<ThreadObject>> {
    if start == 0 {
        return None;
    }
    let suspended = (creation_flags & 0x4) != 0; // CREATE_SUSPENDED
    let object = ThreadObject::new(suspended);
    let object_for_thread = object.clone();
    let stack_size = if stack_size == 0 {
        1024 * 1024
    } else {
        stack_size.clamp(64 * 1024, 16 * 1024 * 1024) as usize
    };
    let peb = teb::current_peb();
    let spawn = std::thread::Builder::new()
        .name(format!("larp-guest-{thread_id}"))
        .stack_size(stack_size)
        .spawn(move || {
            object_for_thread.wait_until_started();
            let thread_teb = teb::ThreadTeb::new(peb, thread_id);
            if let Err(error) = teb::set_current_gs_base(thread_teb.base()) {
                eprintln!("larp-runtime: guest thread GS setup failed: {error}");
                object_for_thread.finish(0);
                return;
            }
            let _tls_state = match unsafe { crate::tls::initialize_thread(thread_teb.base()) } {
                Ok(state) => state,
                Err(error) => {
                    eprintln!("larp-runtime: guest thread TLS setup failed: {error:#}");
                    object_for_thread.finish(0);
                    let _ = teb::set_current_gs_base(0);
                    return;
                }
            };
            // SAFETY: the image's thread start routine uses the Windows x64 ABI with one
            // parameter; the image and host thunks stay mapped for the process lifetime.
            let exit_code = unsafe { call_win64_args(start, parameter, 0, 0) } as u32;
            if let Some(tls_state) = _tls_state.as_ref() {
                // SAFETY: the image and host thunks are still mapped and GS points at this
                // thread's TEB; Windows runs TLS callbacks with DLL_THREAD_DETACH on exit.
                unsafe { tls_state.run_thread_detach() };
            }
            object_for_thread.finish(exit_code);
            drop(_tls_state);
            // Detach GS before the TEB buffer is dropped with this closure.
            let _ = teb::set_current_gs_base(0);
            drop(thread_teb);
        });
    match spawn {
        Ok(_join_handle) => Some(object),
        Err(_) => None,
    }
}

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

/// Build a synthetic COM object whose vtable slots dispatch to registered
/// `module!prefix#methodN` handlers. The returned pointer references a heap-owned vtable pointer.
fn build_synthetic_com(module: &str, prefix: &str, slots: usize) -> u64 {
    let mut vtable = vec![0u64; slots].into_boxed_slice();
    for (index, slot) in vtable.iter_mut().enumerate() {
        let name = format!("{prefix}#method{index}");
        *slot = resolve_dynamic_export(module, &name).unwrap_or(0);
    }
    let vtable = Box::leak(vtable);
    let vtable_ptr = vtable.as_ptr() as u64;
    // Back the object with a zeroed 4 KiB block (vtable pointer at +0): guest code reads
    // and writes fields well past the first qword (e.g. +0x18 flags, +0x68 slots).
    let mut object = vec![0u64; 512].into_boxed_slice();
    object[0] = vtable_ptr;
    let object = Box::leak(object);
    object.as_mut_ptr() as u64
}

/// Build (once) a synthetic COM object for `xgameruntime.dll!QueryApiImpl`.
fn query_api_impl_object() -> u64 {
    static OBJECT: OnceLock<u64> = OnceLock::new();
    *OBJECT.get_or_init(|| {
        build_synthetic_com("xgameruntime.dll", "QueryApiImpl", FAKE_COM_VTABLE_SLOTS)
    })
}

/// Build (once) a synthetic COM object for `GameInput.dll!#1` (`GameInputCreate`).
fn game_input_object() -> u64 {
    static OBJECT: OnceLock<u64> = OnceLock::new();
    *OBJECT.get_or_init(|| {
        build_synthetic_com("GameInput.dll", "GameInputCreate", FAKE_COM_VTABLE_SLOTS)
    })
}

/// Build (once) a synthetic COM object for `XCRDAPI.dll!DStorageGetFactory`.
fn direct_storage_object() -> u64 {
    static OBJECT: OnceLock<u64> = OnceLock::new();
    *OBJECT.get_or_init(|| {
        build_synthetic_com("XCRDAPI.dll", "DStorageGetFactory", FAKE_COM_VTABLE_SLOTS)
    })
}

/// Number of vtable slots exposed by the synthetic D3D12 device. The real `ID3D12Device` /
/// Xbox-extended device interface is large; a generous slot count lets early bring-up observe
/// which methods the application invokes before a native GPU host surface is wired in.
const D3D12_DEVICE_SLOTS: usize = 512;

/// Build (once) a synthetic COM object for `d3d12_xs.dll!D3D12XboxCreateDevice`.
fn d3d12_device_object() -> u64 {
    static OBJECT: OnceLock<u64> = OnceLock::new();
    *OBJECT.get_or_init(|| build_synthetic_com("d3d12_xs.dll", "D3D12Device", D3D12_DEVICE_SLOTS))
}

/// Vtable slots for synthetic D3D12 child objects (queues, allocators, fences, resources...).
/// The widest observed child interface calls slot 132, so size this like the device vtable.
const D3D12_CHILD_SLOTS: usize = 512;

/// Shared vtable for synthetic D3D12 child objects, built once.
fn d3d12_child_vtable() -> u64 {
    static VTABLE: OnceLock<u64> = OnceLock::new();
    *VTABLE.get_or_init(|| {
        let mut vtable = vec![0u64; D3D12_CHILD_SLOTS].into_boxed_slice();
        for (index, slot) in vtable.iter_mut().enumerate() {
            let name = format!("D3D12Child#method{index}");
            *slot = resolve_dynamic_export("d3d12_xs.dll", &name).unwrap_or(0);
        }
        Box::leak(vtable).as_ptr() as u64
    })
}

/// Backing buffer for the synthetic serialized-root-signature blob.
fn d3d12_blob_buffer() -> u64 {
    static BUFFER: OnceLock<u64> = OnceLock::new();
    *BUFFER.get_or_init(|| Box::leak(vec![0u8; 0x1000].into_boxed_slice()).as_ptr() as u64)
}

/// Build (once) a synthetic `ID3DBlob` for serialized root signatures (slots 3/4 expose a
/// zeroed 4 KiB buffer/size; the guest consumes only those before handing bytes to the device).
fn d3d12_blob_object() -> u64 {
    static OBJECT: OnceLock<u64> = OnceLock::new();
    *OBJECT.get_or_init(|| build_synthetic_com("d3d12_xs.dll", "D3D12Blob", 8))
}

/// Shared vtable for synthetic `XboxBvhBuilder` objects, built once.
fn xbox_bvh_builder_vtable() -> u64 {
    static VTABLE: OnceLock<u64> = OnceLock::new();
    *VTABLE.get_or_init(|| {
        let object = build_synthetic_com(
            "XboxBvhBuilder.dll",
            "XboxBvhBuilder",
            FAKE_COM_VTABLE_SLOTS,
        );
        // SAFETY: build_synthetic_com returns a pointer to a leaked qword holding the vtable.
        unsafe { (object as *const u64).read_unaligned() }
    })
}

/// Allocate a fresh synthetic D3D12 child object referencing the shared child vtable.
/// Backed by a zeroed 4 KiB block for the same reason as `build_synthetic_com` objects.
fn new_d3d12_child() -> u64 {
    let vtable_ptr = d3d12_child_vtable();
    let mut object = vec![0u64; 512].into_boxed_slice();
    object[0] = vtable_ptr;
    let object = Box::leak(object);
    let address = object.as_mut_ptr() as u64;
    if let Ok(mut refs) = d3d12_child_refs().lock() {
        refs.insert(address, 1);
    }
    address
}

/// Synthetic child objects whose slot 9 reports the unified-memory GPU VA (resources created
/// by device slot 14). Other children are COM/HRESULT-style interfaces whose slot 9 result
/// is tested as a 32-bit HRESULT (`eax >= 0`), so they must report 0 rather than a VA whose
/// low dword can have the sign bit set.
fn d3d12_gpu_va_children() -> &'static Mutex<HashSet<u64>> {
    static GPU_VA: OnceLock<Mutex<HashSet<u64>>> = OnceLock::new();
    GPU_VA.get_or_init(|| Mutex::new(HashSet::new()))
}

fn new_d3d12_child_kind(gpu_va: bool) -> u64 {
    let address = new_d3d12_child();
    if gpu_va {
        d3d12_gpu_va_children()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .insert(address);
    }
    address
}

fn d3d12_child_has_gpu_va(object: u64) -> bool {
    d3d12_gpu_va_children()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .contains(&object)
}

fn d3d12_child_refs() -> &'static Mutex<HashMap<u64, u32>> {
    static REFS: OnceLock<Mutex<HashMap<u64, u32>>> = OnceLock::new();
    REFS.get_or_init(|| Mutex::new(HashMap::new()))
}

fn d3d12_child_add_ref(object: u64) -> u64 {
    if object == 0 {
        return 0;
    }
    let mut refs = d3d12_child_refs()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let count = refs.entry(object).or_insert(1);
    *count = count.saturating_add(1);
    *count as u64
}

fn d3d12_child_release(object: u64) -> u64 {
    if object == 0 {
        return 0;
    }
    let mut refs = d3d12_child_refs()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let count = refs.entry(object).or_insert(1);
    *count = count.saturating_sub(1);
    *count as u64
}

/// Element stride reported by `D3D12Device#method15` for a resource category. The guest
/// multiplies element counts by this value to size its unified-memory slices, uses it as the
/// node stride of the per-category pools, and stores `0x1688` itself as the size of a main
/// resource descriptor, so category 0 must be exactly `0x1688`. Other categories only need to
/// be large enough for their node objects and non-overlapping.
fn d3d12_type_stride(kind: u64) -> u64 {
    match kind {
        0 => 0x1688,
        _ => 0x1000,
    }
}

/// GPU virtual address assigned to each resource child created through device slot 14.
fn d3d12_child_gpu_vas() -> &'static Mutex<HashMap<u64, u64>> {
    static BASES: OnceLock<Mutex<HashMap<u64, u64>>> = OnceLock::new();
    BASES.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Bump cursor for synthetic GPU VAs inside the guest's unified-memory reservation.
static D3D12_GPU_VA_CURSOR: AtomicU64 = AtomicU64::new(0);

thread_local! {
    /// Explicit base requested by the guest for the next slot-14 resource child. The guest
    /// passes an XMem sub-range base to slot 15 and then expects child slot 9 to return it.
    static D3D12_PENDING_BASE: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Read a guest value after checking the address is inside a writable (hence readable) run.
fn read_guest_u64(address: u64) -> Option<u64> {
    if address == 0 || !try_write_range(address, 8) {
        return None;
    }
    // SAFETY: the range check above confirms the address belongs to a mapped writable run.
    Some(unsafe { (address as *const u64).read_unaligned() })
}

fn read_guest_u32(address: u64) -> Option<u32> {
    if address == 0 || !try_write_range(address, 4) {
        return None;
    }
    // SAFETY: the range check above confirms the address belongs to a mapped writable run.
    Some(unsafe { (address as *const u32).read_unaligned() })
}

/// Reserve `size` bytes of GPU VA from the unified-memory reservation. The guest's arena
/// setup records the end of its two CPU-visible regions at `0x1475df138`; the descriptor /
/// alignment region after it is otherwise untouched by the synthetic paths, so bump from
/// there. Returns 0 when the reservation is not set up yet.
fn allocate_d3d12_gpu_va(size: u64) -> u64 {
    let start = read_guest_u64(0x1475df138).unwrap_or(0);
    if start == 0 {
        return 0;
    }
    let size = size.max(0x1000).saturating_add(0xfff) & !0xfff;
    let mut cursor = D3D12_GPU_VA_CURSOR.load(Ordering::Relaxed);
    if cursor == 0 {
        let _ = D3D12_GPU_VA_CURSOR.compare_exchange(0, start, Ordering::SeqCst, Ordering::Relaxed);
        cursor = D3D12_GPU_VA_CURSOR.load(Ordering::Relaxed);
    }
    loop {
        let next = cursor.saturating_add(size);
        match D3D12_GPU_VA_CURSOR.compare_exchange(
            cursor,
            next,
            Ordering::SeqCst,
            Ordering::Relaxed,
        ) {
            Ok(_) => return cursor,
            Err(observed) => cursor = observed,
        }
    }
}

/// Emulate the XS-side descriptor-heap bump. The guest registers a heap struct
/// `{used, capacity}` (capacity 0x4000000 or 0x5200000) on its stack and later asserts
/// `capacity - used <= 0x1fffff`; only the real XS DLL side effects advance `used`.
/// Our slot stubs must therefore bump it: scan the guest stack upward from the call frame
/// for the distinctive capacity qword and advance `used` by half the capacity (capped).
fn bump_guest_descriptor_heap(original_rsp: u64) {
    if original_rsp == 0 {
        return;
    }
    let mut address = original_rsp.wrapping_add(7) & !7;
    for _ in 0..2048 {
        if range_writable(address, 16) {
            // SAFETY: range_writable verified both qwords lie in a writable mapping.
            let used = unsafe { (address as *const u64).read_unaligned() };
            let capacity = unsafe { (address.wrapping_add(8) as *const u64).read_unaligned() };
            if (capacity == 0x400_0000 || capacity == 0x520_0000) && used <= capacity {
                let bumped = used.saturating_add(capacity / 2).min(capacity);
                write_u64(address, bumped);
                return;
            }
        }
        address = address.wrapping_add(8);
    }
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

fn read_wide_units(address: u64) -> Vec<u16> {
    let mut units = Vec::new();
    if address == 0 {
        return units;
    }
    // SAFETY: caller supplies a NUL-terminated UTF-16 string pointer.
    let mut index = 0usize;
    loop {
        let unit = unsafe { (address as *const u16).add(index).read_unaligned() };
        if unit == 0 {
            break;
        }
        units.push(unit);
        index += 1;
    }
    units
}

fn format_unsigned(mut value: u64, base: u64, upper: bool, zero: bool, width: usize) -> String {
    let digits: &[u8] = if upper {
        b"0123456789ABCDEF"
    } else {
        b"0123456789abcdef"
    };
    let mut chars = Vec::new();
    if value == 0 {
        chars.push('0');
    }
    while value != 0 {
        chars.push(digits[(value % base) as usize] as char);
        value /= base;
    }
    chars.reverse();
    let mut text: String = chars.into_iter().collect();
    if text.len() < width {
        let pad = if zero { '0' } else { ' ' };
        let mut padded = String::with_capacity(width);
        padded.extend(std::iter::repeat_n(pad, width - text.len()));
        padded.push_str(&text);
        text = padded;
    }
    text
}

/// Minimal `printf` formatter for the internal UCRT `__stdio_common_*` entry points.
///
/// Supports the integer, pointer, character, and string conversions commonly used for status
/// and diagnostic strings. The Windows x64 `va_list` is a contiguous array of 8-byte slots.
fn format_from_va(format: &str, va_list: u64, wide_strings: bool) -> Vec<char> {
    let mut output = Vec::new();
    let mut chars = format.chars().peekable();
    let mut arg_index = 0usize;
    let next_arg = |index: &mut usize| -> u64 {
        let value = if va_list == 0 {
            0
        } else {
            // SAFETY: Windows x64 va_list points to one 8-byte slot per variadic argument.
            unsafe { ((va_list + (*index as u64) * 8) as *const u64).read_unaligned() }
        };
        *index += 1;
        value
    };
    while let Some(ch) = chars.next() {
        if ch != '%' {
            output.push(ch);
            continue;
        }
        if chars.peek() == Some(&'%') {
            chars.next();
            output.push('%');
            continue;
        }
        let mut zero_pad = false;
        let mut left_align = false;
        let mut width = 0usize;
        loop {
            match chars.peek().copied() {
                Some('0') => {
                    zero_pad = true;
                    chars.next();
                }
                Some('-') => {
                    left_align = true;
                    chars.next();
                }
                Some('+') | Some(' ') | Some('#') => {
                    chars.next();
                }
                _ => break,
            }
        }
        while let Some(digit) = chars.peek().copied() {
            if let Some(value) = digit.to_digit(10) {
                width = width.saturating_mul(10).saturating_add(value as usize);
                chars.next();
            } else {
                break;
            }
        }
        if chars.peek() == Some(&'.') {
            chars.next();
            while let Some(digit) = chars.peek().copied() {
                if digit.is_ascii_digit() {
                    chars.next();
                } else {
                    break;
                }
            }
        }
        let mut long_count = 0usize;
        let mut short_count = 0usize;
        let mut size_t_modifier = false;
        let mut i64_modifier = false;
        loop {
            match chars.peek().copied() {
                Some('l') => {
                    long_count += 1;
                    chars.next();
                }
                Some('h') => {
                    short_count += 1;
                    chars.next();
                }
                Some('z') | Some('t') | Some('j') => {
                    size_t_modifier = true;
                    chars.next();
                }
                Some('I') => {
                    chars.next();
                    if chars.peek() == Some(&'6') {
                        chars.next();
                        if chars.peek() == Some(&'4') {
                            chars.next();
                        }
                    }
                    i64_modifier = true;
                }
                _ => break,
            }
        }
        let Some(conversion) = chars.next() else {
            break;
        };
        let mut piece = String::new();
        let mut numeric = false;
        match conversion {
            's' | 'S' => {
                let pointer = next_arg(&mut arg_index);
                if pointer == 0 {
                    piece.push_str("(null)");
                } else {
                    let wide = if wide_strings {
                        short_count == 0
                    } else {
                        long_count > 0
                    };
                    if wide {
                        let units = read_wide_units(pointer);
                        piece = String::from_utf16_lossy(&units);
                    } else {
                        piece = read_c_string(pointer).unwrap_or_default();
                    }
                }
            }
            'c' => {
                let value = next_arg(&mut arg_index) as u8;
                piece.push(value as char);
            }
            'd' | 'i' => {
                let raw = next_arg(&mut arg_index);
                let value = if long_count >= 2 || size_t_modifier || i64_modifier {
                    raw as i64
                } else if short_count >= 2 {
                    (raw as i8) as i64
                } else {
                    (raw as i32) as i64
                };
                piece = value.to_string();
                numeric = true;
            }
            'u' | 'x' | 'X' | 'o' => {
                let raw = next_arg(&mut arg_index);
                let value = if long_count >= 2 || size_t_modifier || i64_modifier {
                    raw
                } else if short_count >= 2 {
                    u64::from(raw as u8)
                } else if short_count == 1 {
                    u64::from(raw as u16)
                } else {
                    u64::from(raw as u32)
                };
                let base = match conversion {
                    'o' => 8,
                    'x' | 'X' => 16,
                    _ => 10,
                };
                piece = format_unsigned(value, base, conversion == 'X', zero_pad, width);
                width = 0;
                numeric = true;
            }
            'p' => {
                let value = next_arg(&mut arg_index);
                piece = format_unsigned(value, 16, true, true, width.max(16));
                width = 0;
                numeric = true;
            }
            _ => {
                piece.push('%');
                piece.push(conversion);
            }
        }
        let _ = numeric;
        if piece.chars().count() < width {
            let padding = width - piece.chars().count();
            if left_align {
                piece.extend(std::iter::repeat_n(' ', padding));
            } else {
                let pad = if zero_pad && numeric { '0' } else { ' ' };
                let mut padded = String::with_capacity(width);
                padded.extend(std::iter::repeat_n(pad, padding));
                padded.push_str(&piece);
                piece = padded;
            }
        }
        output.extend(piece.chars());
    }
    output
}

fn hle_vsprintf_ansi(call: &HostCall) -> u64 {
    let buffer = call.rdx;
    let capacity = call.r8 as usize;
    let Some(format) = read_c_string(call.r9) else {
        return u64::MAX;
    };
    // SAFETY: the internal UCRT entry supplies a valid va_list pointer as its sixth argument.
    let va_list = unsafe { call.int_arg(5) };
    let chars = format_from_va(&format, va_list, false);
    let bytes: Vec<u8> = chars
        .into_iter()
        .map(|ch| if (ch as u32) <= 0xff { ch as u8 } else { b'?' })
        .collect();
    if buffer != 0 && capacity != 0 {
        let copy = bytes.len().min(capacity - 1);
        // SAFETY: caller provides a writable buffer of at least `capacity` bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), buffer as *mut u8, copy);
            (buffer as *mut u8).add(copy).write(0);
        }
        copy as u64
    } else {
        bytes.len() as u64
    }
}

fn hle_vswprintf_s(call: &HostCall) -> u64 {
    let buffer = call.rdx;
    let capacity = call.r8 as usize;
    let Some(format) = read_wide_string(call.r9) else {
        return u64::MAX;
    };
    // SAFETY: the internal UCRT entry supplies a valid va_list pointer as its sixth argument.
    let va_list = unsafe { call.int_arg(5) };
    let chars = format_from_va(&format, va_list, true);
    let units: Vec<u16> = chars
        .into_iter()
        .map(|ch| {
            let value = ch as u32;
            if value <= 0xffff {
                value as u16
            } else {
                0xfffd
            }
        })
        .collect();
    if buffer != 0 && capacity != 0 {
        let copy = units.len().min(capacity - 1);
        // SAFETY: caller provides a writable UTF-16 buffer of `capacity` elements.
        unsafe {
            let destination = buffer as *mut u16;
            for (index, unit) in units.iter().take(copy).enumerate() {
                destination.add(index).write_unaligned(*unit);
            }
            destination.add(copy).write_unaligned(0);
        }
        copy as u64
    } else {
        units.len() as u64
    }
}

fn hle_time64(destination: u64) -> u64 {
    let seconds = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs() as i64)
        .unwrap_or(0);
    if destination != 0 {
        // SAFETY: caller supplies a writable __time64_t out-pointer.
        unsafe { (destination as *mut i64).write_unaligned(seconds) };
    }
    seconds as u64
}

fn hle_multi_byte_to_wide_char(call: &HostCall) -> u64 {
    let code_page = call.rcx as u32;
    let source = call.r8;
    let source_len = call.r9 as i32;
    // SAFETY: ABI-compliant callers pass destination and capacity in stack slots 5 and 6.
    let destination = unsafe { call.int_arg(4) };
    let capacity = unsafe { call.int_arg(5) } as i32;
    if source == 0 || source_len < -1 {
        LAST_ERROR.store(87, Ordering::Relaxed);
        return 0;
    }
    let include_nul = source_len == -1;
    let bytes = if include_nul {
        let mut bytes = Vec::new();
        for index in 0..16_777_216usize {
            // SAFETY: source is a NUL-terminated multibyte string.
            let byte = unsafe { (source as *const u8).add(index).read_unaligned() };
            if byte == 0 {
                break;
            }
            bytes.push(byte);
        }
        bytes
    } else {
        let mut bytes = Vec::with_capacity(source_len as usize);
        for index in 0..source_len as usize {
            // SAFETY: caller supplies a buffer of `source_len` bytes.
            bytes.push(unsafe { (source as *const u8).add(index).read_unaligned() });
        }
        bytes
    };
    let text = if code_page == 0 || code_page == 65001 {
        String::from_utf8_lossy(&bytes).into_owned()
    } else {
        bytes
            .iter()
            .map(|&byte| char::from(byte))
            .collect::<String>()
    };
    let mut units: Vec<u16> = text.encode_utf16().collect();
    if include_nul {
        units.push(0);
    }
    let required = units.len();
    if destination == 0 || capacity == 0 {
        return required as u64;
    }
    if capacity < 0 || (capacity as usize) < required {
        LAST_ERROR.store(122, Ordering::Relaxed); // ERROR_INSUFFICIENT_BUFFER
        return 0;
    }
    // SAFETY: destination is writable for `capacity` UTF-16 units and `required <= capacity`.
    unsafe {
        let output = destination as *mut u16;
        for (index, unit) in units.iter().enumerate() {
            output.add(index).write_unaligned(*unit);
        }
    }
    required as u64
}

fn hle_wide_char_to_multi_byte(call: &HostCall) -> u64 {
    let code_page = call.rcx as u32;
    let source = call.r8;
    let source_len = call.r9 as i32;
    // SAFETY: ABI-compliant callers pass destination, capacity, default char, used-default flag.
    let destination = unsafe { call.int_arg(4) };
    let capacity = unsafe { call.int_arg(5) } as i32;
    if source == 0 || source_len < -1 {
        LAST_ERROR.store(87, Ordering::Relaxed);
        return 0;
    }
    let include_nul = source_len == -1;
    let mut units = Vec::new();
    if include_nul {
        let mut index = 0usize;
        loop {
            // SAFETY: source is a NUL-terminated UTF-16 string.
            let unit = unsafe { (source as *const u16).add(index).read_unaligned() };
            if unit == 0 {
                break;
            }
            units.push(unit);
            index += 1;
        }
    } else {
        for index in 0..source_len as usize {
            // SAFETY: caller supplies `source_len` UTF-16 units.
            units.push(unsafe { (source as *const u16).add(index).read_unaligned() });
        }
    }
    let text = String::from_utf16_lossy(&units);
    let mut bytes: Vec<u8> = if code_page == 0 || code_page == 65001 {
        text.into_bytes()
    } else {
        text.chars()
            .map(|ch| if (ch as u32) <= 0xff { ch as u8 } else { b'?' })
            .collect()
    };
    if include_nul {
        bytes.push(0);
    }
    let required = bytes.len();
    if destination == 0 || capacity == 0 {
        return required as u64;
    }
    if capacity < 0 || (capacity as usize) < required {
        LAST_ERROR.store(122, Ordering::Relaxed);
        return 0;
    }
    // SAFETY: destination is writable for `capacity` bytes and `required <= capacity`.
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), destination as *mut u8, required);
    }
    required as u64
}

fn hle_strcspn(source: u64, reject: u64) -> u64 {
    if source == 0 || reject == 0 {
        return 0;
    }
    let mut index = 0usize;
    loop {
        // SAFETY: both pointers reference NUL-terminated C strings.
        let byte = unsafe { (source as *const u8).add(index).read_unaligned() };
        if byte == 0 {
            return index as u64;
        }
        let mut reject_index = 0usize;
        loop {
            // SAFETY: reject is NUL-terminated.
            let candidate = unsafe { (reject as *const u8).add(reject_index).read_unaligned() };
            if candidate == 0 {
                break;
            }
            if candidate == byte {
                return index as u64;
            }
            reject_index += 1;
        }
        index += 1;
    }
}

fn hle_strtok_s(call: &HostCall) -> u64 {
    // char* strtok_s(char* str, const char* delimiters, char** context)
    let mut string = call.rcx;
    let delimiters = call.rdx;
    let context = call.r8;
    if context == 0 || delimiters == 0 {
        return 0;
    }
    if string == 0 {
        // SAFETY: context is a valid char** supplied by the caller.
        string = unsafe { (context as *const u64).read_unaligned() };
    }
    if string == 0 {
        return 0;
    }
    let mut cursor = string;
    // Skip leading delimiters.
    loop {
        // SAFETY: string is NUL-terminated.
        let byte = unsafe { (cursor as *const u8).read_unaligned() };
        if byte == 0 {
            // SAFETY: context is valid.
            unsafe { (context as *mut u64).write_unaligned(0) };
            return 0;
        }
        let mut is_delimiter = false;
        let mut index = 0usize;
        loop {
            // SAFETY: delimiters is NUL-terminated.
            let candidate = unsafe { (delimiters as *const u8).add(index).read_unaligned() };
            if candidate == 0 {
                break;
            }
            if candidate == byte {
                is_delimiter = true;
                break;
            }
            index += 1;
        }
        if !is_delimiter {
            break;
        }
        cursor = cursor.wrapping_add(1);
    }
    let token = cursor;
    loop {
        // SAFETY: string is NUL-terminated.
        let byte = unsafe { (cursor as *const u8).read_unaligned() };
        if byte == 0 {
            // SAFETY: context is valid.
            unsafe { (context as *mut u64).write_unaligned(0) };
            return token;
        }
        let mut is_delimiter = false;
        let mut index = 0usize;
        loop {
            let candidate = unsafe { (delimiters as *const u8).add(index).read_unaligned() };
            if candidate == 0 {
                break;
            }
            if candidate == byte {
                is_delimiter = true;
                break;
            }
            index += 1;
        }
        if is_delimiter {
            // SAFETY: terminate the token in the caller-owned mutable string buffer.
            unsafe {
                (cursor as *mut u8).write(0);
                (context as *mut u64).write_unaligned(cursor.wrapping_add(1));
            }
            return token;
        }
        cursor = cursor.wrapping_add(1);
    }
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

fn hle_strncmp(left: u64, right: u64, count: usize) -> u64 {
    if left == 0 || right == 0 || count == 0 {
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
        if a != b {
            return i32::from(a).wrapping_sub(i32::from(b)) as u32 as u64;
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
    bump_maps_generation();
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
    if rc == 0 {
        bump_maps_generation();
        1
    } else {
        0
    }
}

/// Win32 `VirtualFree(lpAddress, dwSize, dwFreeType)` shim over the tracked reservations.
/// `MEM_RELEASE` (0x8000) with `dwSize == 0` releases the whole reservation; `MEM_DECOMMIT`
/// (0x4000) is a no-op here because HLE reservations are mapped read/write from the start.
fn hle_win32_virtual_free(address: u64, size: u64, free_type: u32) -> u64 {
    const MEM_DECOMMIT: u32 = 0x4000;
    const MEM_RELEASE: u32 = 0x8000;
    if address == 0 {
        LAST_ERROR.store(487, Ordering::Relaxed); // ERROR_INVALID_PARAMETER
        return 0;
    }
    if free_type == MEM_RELEASE {
        if size != 0 {
            LAST_ERROR.store(87, Ordering::Relaxed); // ERROR_INVALID_PARAMETER
            return 0;
        }
        let result = hle_virtual_free(address);
        if result == 0 {
            LAST_ERROR.store(487, Ordering::Relaxed);
        }
        return result;
    }
    // 0x8002 is the Xbox-style sub-range carve the guest allocator uses between
    // XMemVirtualAlloc sub-allocations: it expects success for addresses inside the
    // reservation. HLE reservations stay mapped RW, so this is a successful no-op.
    const MEM_CARVE_SUBRANGE: u32 = 0x8002;
    if free_type == MEM_CARVE_SUBRANGE {
        let inside = virtual_allocations().lock().map_or(false, |allocs| {
            allocs
                .iter()
                .any(|(&base, &len)| address >= base && address < base.saturating_add(len))
        });
        if inside {
            return 1;
        }
        LAST_ERROR.store(487, Ordering::Relaxed);
        return 0;
    }
    if free_type == MEM_DECOMMIT {
        let inside = virtual_allocations().lock().map_or(false, |allocs| {
            allocs
                .iter()
                .any(|(&base, &len)| address >= base && address < base.saturating_add(len))
        });
        if inside {
            return 1;
        }
        LAST_ERROR.store(487, Ordering::Relaxed);
        return 0;
    }
    LAST_ERROR.store(87, Ordering::Relaxed);
    0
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
    registry.register(module, "strncmp", |call| {
        hle_strncmp(call.rcx, call.rdx, call.r8 as usize)
    });
    registry.register(module, "strnlen", |call| {
        if call.rcx == 0 {
            return 0;
        }
        let limit = call.rdx as usize;
        let mut len = 0usize;
        while len < limit {
            // SAFETY: caller passes a buffer of at least `limit` bytes.
            if unsafe { (call.rcx as *const u8).add(len).read_unaligned() } == 0 {
                break;
            }
            len += 1;
        }
        len as u64
    });
    registry.register(module, "strcpy", |call| {
        if call.rcx == 0 || call.rdx == 0 {
            return call.rcx;
        }
        let mut index = 0usize;
        loop {
            // SAFETY: source is NUL-terminated; destination has room for the full string.
            let byte = unsafe { (call.rdx as *const u8).add(index).read_unaligned() };
            unsafe { (call.rcx as *mut u8).add(index).write(byte) };
            if byte == 0 {
                break;
            }
            index += 1;
        }
        call.rcx
    });
    registry.register(module, "strncpy", |call| {
        if call.rcx == 0 || call.rdx == 0 {
            return call.rcx;
        }
        let count = call.r8 as usize;
        let mut index = 0usize;
        while index < count {
            // SAFETY: source is NUL-terminated and destination holds `count` bytes.
            let byte = unsafe { (call.rdx as *const u8).add(index).read_unaligned() };
            unsafe { (call.rcx as *mut u8).add(index).write(byte) };
            index += 1;
            if byte == 0 {
                break;
            }
        }
        while index < count {
            // SAFETY: remaining destination range is writable.
            unsafe { (call.rcx as *mut u8).add(index).write(0) };
            index += 1;
        }
        call.rcx
    });
    registry.register(module, "wcscmp", |call| {
        if call.rcx == 0 || call.rdx == 0 {
            return 0;
        }
        let mut index = 0usize;
        loop {
            // SAFETY: both pointers reference NUL-terminated UTF-16 strings.
            let (a, b) = unsafe {
                (
                    (call.rcx as *const u16).add(index).read_unaligned(),
                    (call.rdx as *const u16).add(index).read_unaligned(),
                )
            };
            if a != b {
                return i32::from(a).wrapping_sub(i32::from(b)) as u32 as u64;
            }
            if a == 0 {
                return 0;
            }
            index += 1;
        }
    });
    registry.register(module, "wcsncmp", |call| {
        if call.rcx == 0 || call.rdx == 0 {
            return 0;
        }
        let count = call.r8 as usize;
        for index in 0..count {
            // SAFETY: caller passes buffers of at least `count` UTF-16 units or terminated strings.
            let (a, b) = unsafe {
                (
                    (call.rcx as *const u16).add(index).read_unaligned(),
                    (call.rdx as *const u16).add(index).read_unaligned(),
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
    });
    registry.register(module, "wcslen", |call| {
        if call.rcx == 0 {
            return 0;
        }
        let mut len = 0usize;
        // SAFETY: caller passes a NUL-terminated UTF-16 string.
        while unsafe { (call.rcx as *const u16).add(len).read_unaligned() } != 0 {
            len += 1;
        }
        len as u64
    });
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
    let _ = try_write_u64(address, value);
}

/// Per-image writable page runs (absolute-offset pairs) registered by the loader from the
/// exact per-page protections it applied. Authoritative for addresses inside an image:
/// a write into a read-only section (e.g. `.rdata`) is rejected instead of faulting.
struct ImageWritableRuns {
    base: u64,
    size: u64,
    runs: Vec<(u64, u64)>,
}

static IMAGE_WRITABLE_RUNS: OnceLock<RwLock<Vec<ImageWritableRuns>>> = OnceLock::new();
static MAPS_GENERATION: AtomicU64 = AtomicU64::new(0);
static MAPS_CACHE: OnceLock<RwLock<(u64, Arc<Vec<(u64, u64)>>)>> = OnceLock::new();

fn bump_maps_generation() {
    MAPS_GENERATION.fetch_add(1, Ordering::Relaxed);
}

/// Register the writable page runs of a mapped image (called by the loader after applying
/// final protections). Re-registering the same base replaces the previous entry.
pub fn register_image_writable_runs(base: u64, size: u64, runs: Vec<(u64, u64)>) {
    let registry = IMAGE_WRITABLE_RUNS.get_or_init(|| RwLock::new(Vec::new()));
    let mut entries = registry.write().unwrap_or_else(|p| p.into_inner());
    entries.retain(|entry| entry.base != base);
    entries.push(ImageWritableRuns { base, size, runs });
    drop(entries);
    bump_maps_generation();
}

/// Remove a mapped image's writable-run registration (called when the image is dropped).
pub fn unregister_image_writable_runs(base: u64) {
    let registry = IMAGE_WRITABLE_RUNS.get_or_init(|| RwLock::new(Vec::new()));
    registry
        .write()
        .unwrap_or_else(|p| p.into_inner())
        .retain(|entry| entry.base != base);
    bump_maps_generation();
}

fn parse_writable_maps() -> Vec<(u64, u64)> {
    let Ok(text) = std::fs::read_to_string("/proc/self/maps") else {
        return Vec::new();
    };
    let mut ranges = Vec::new();
    for line in text.lines() {
        let mut fields = line.split_whitespace();
        let (Some(range), Some(perms)) = (fields.next(), fields.next()) else {
            continue;
        };
        if perms.as_bytes().get(1) != Some(&b'w') {
            continue;
        }
        let Some((start, end)) = range.split_once('-') else {
            continue;
        };
        let (Ok(start), Ok(end)) = (u64::from_str_radix(start, 16), u64::from_str_radix(end, 16))
        else {
            continue;
        };
        if end > start {
            ranges.push((start, end));
        }
    }
    ranges
}

fn maps_writable_ranges(force_refresh: bool) -> Arc<Vec<(u64, u64)>> {
    let cache = MAPS_CACHE.get_or_init(|| RwLock::new((u64::MAX, Arc::new(Vec::new()))));
    let generation = MAPS_GENERATION.load(Ordering::Relaxed);
    if !force_refresh {
        let snapshot = cache.read().unwrap_or_else(|p| p.into_inner());
        if snapshot.0 == generation {
            return Arc::clone(&snapshot.1);
        }
    }
    let mut snapshot = cache.write().unwrap_or_else(|p| p.into_inner());
    let generation = MAPS_GENERATION.load(Ordering::Relaxed);
    if !force_refresh && snapshot.0 == generation {
        return Arc::clone(&snapshot.1);
    }
    let ranges = Arc::new(parse_writable_maps());
    *snapshot = (generation, Arc::clone(&ranges));
    ranges
}

/// Whether `[address, address+len)` lies within a single writable mapping. Image ranges are
/// answered from the loader-registered runs; everything else (stack/heap/reservations) from a
/// generation-cached `/proc/self/maps` snapshot, refreshed once on a miss.
fn range_writable(address: u64, len: u64) -> bool {
    if len == 0 {
        return true;
    }
    if address < 0x1_0000 {
        return false;
    }
    let Some(end) = address.checked_add(len) else {
        return false;
    };
    let high = address >> 47;
    if high != 0 && high != 0x1_ffff {
        return false;
    }
    if let Some(registry) = IMAGE_WRITABLE_RUNS.get() {
        let entries = registry.read().unwrap_or_else(|p| p.into_inner());
        if let Some(image) = entries
            .iter()
            .find(|entry| address >= entry.base && address < entry.base.saturating_add(entry.size))
        {
            let offset = address - image.base;
            return image
                .runs
                .iter()
                .any(|&(start, run_len)| offset >= start && end - image.base <= start + run_len);
        }
    }
    let contains = |force: bool| {
        let ranges = maps_writable_ranges(force);
        let index = ranges.partition_point(|&(start, _)| start <= address);
        index != 0 && {
            let (start, range_end) = ranges[index - 1];
            address >= start && end <= range_end
        }
    };
    contains(false) || contains(true)
}

/// Guarded guest-pointer write: succeeds only if the 8-byte range is writable.
fn try_write_u64(address: u64, value: u64) -> bool {
    if !range_writable(address, 8) {
        return false;
    }
    // SAFETY: range_writable just verified a writable mapping contains the full span.
    unsafe { (address as *mut u64).write_unaligned(value) };
    true
}

/// Guarded span validation for multi-qword handlers (validate once, then write unchecked).
fn try_write_range(address: u64, len: u64) -> bool {
    range_writable(address, len)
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
    if !try_write_range(address, 16) {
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

fn global_memory_status_ex(address: u64) -> u64 {
    // MEMORYSTATUSEX is 64 bytes on x64.
    if address == 0 {
        LAST_ERROR.store(87, Ordering::Relaxed); // ERROR_INVALID_PARAMETER
        return 0;
    }
    if !try_write_range(address, 64) {
        LAST_ERROR.store(87, Ordering::Relaxed);
        return 0;
    }
    const GIB: u64 = 1 << 30;
    let mut info: libc::sysinfo = unsafe { std::mem::zeroed() };
    // SAFETY: `info` is a valid, zero-initialised sysinfo buffer for the call.
    let ok = unsafe { libc::sysinfo(&mut info) } == 0;
    let (total_phys, avail_phys, total_page_file, avail_page_file) = if ok {
        let unit = u64::from(info.mem_unit.max(1));
        let total = (info.totalram as u64).saturating_mul(unit);
        let avail = (info.freeram as u64).saturating_mul(unit);
        let swap_total = (info.totalswap as u64).saturating_mul(unit);
        let swap_free = (info.freeswap as u64).saturating_mul(unit);
        if total == 0 {
            (16 * GIB, 8 * GIB, 16 * GIB, 8 * GIB)
        } else {
            (
                total,
                avail.min(total),
                total.saturating_add(swap_total),
                avail.saturating_add(swap_free),
            )
        }
    } else {
        (16 * GIB, 8 * GIB, 16 * GIB, 8 * GIB)
    };
    let memory_load = if total_phys > 0 {
        ((total_phys - avail_phys.min(total_phys)) * 100 / total_phys).min(100) as u32
    } else {
        0
    };
    let total_virtual = 128 * 1024 * GIB;
    // SAFETY: caller supplies a writable 64-byte MEMORYSTATUSEX buffer.
    unsafe {
        let base = address as *mut u8;
        (base.add(0) as *mut u32).write_unaligned(64); // dwLength / cbSize
        (base.add(4) as *mut u32).write_unaligned(memory_load); // dwMemoryLoad
    }
    write_u64(address.wrapping_add(8), total_phys);
    write_u64(address.wrapping_add(16), avail_phys);
    write_u64(address.wrapping_add(24), total_page_file);
    write_u64(address.wrapping_add(32), avail_page_file);
    write_u64(address.wrapping_add(40), total_virtual);
    write_u64(address.wrapping_add(48), total_virtual);
    write_u64(address.wrapping_add(56), 0); // ullAvailExtendedVirtual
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

fn hle_wait_single_object(handle: u64, timeout_ms: u32) -> u64 {
    const WAIT_TIMEOUT: u64 = 0x102;
    let result = if let Some(object) = lookup_thread(handle) {
        object.wait(timeout_ms)
    } else if let Some(sync) = lookup_sync(handle) {
        sync.wait(timeout_ms, false)
    } else {
        0xFFFF_FFFF // WAIT_FAILED for unknown handles
    };
    if result == WAIT_TIMEOUT {
        // Polling loops (e.g. thread-spawn completion gates) rely on the worker thread
        // getting scheduled; yield so a busy guest thread cannot starve it.
        std::thread::yield_now();
    }
    result
}

fn hle_wait_multiple_objects(count: u64, handles: u64, wait_all: bool, timeout_ms: u32) -> u64 {
    const WAIT_OBJECT_0: u64 = 0;
    const WAIT_TIMEOUT: u64 = 0x102;
    const INFINITE: u32 = u32::MAX;
    if count == 0 || count > 64 || handles == 0 {
        return 0xFFFF_FFFF; // WAIT_FAILED
    }
    let list: Vec<u64> = (0..count as usize)
        // SAFETY: caller supplies an array of `count` HANDLE values.
        .map(|index| unsafe { (handles as *const u64).add(index).read_unaligned() })
        .collect();
    let deadline = if timeout_ms == INFINITE || timeout_ms == 0 {
        None
    } else {
        Some(Instant::now() + Duration::from_millis(u64::from(timeout_ms)))
    };
    loop {
        if wait_all {
            if list.iter().all(|&handle| handle_is_satisfied(handle)) {
                for &handle in &list {
                    consume_handle(handle);
                }
                return WAIT_OBJECT_0;
            }
        } else if let Some(index) = list.iter().position(|&handle| handle_is_satisfied(handle)) {
            consume_handle(list[index]);
            return WAIT_OBJECT_0 + index as u64;
        }
        if timeout_ms == 0 {
            return WAIT_TIMEOUT;
        }
        if let Some(deadline) = deadline {
            if Instant::now() >= deadline {
                return WAIT_TIMEOUT;
            }
        }
        std::thread::sleep(Duration::from_millis(1));
    }
}

fn f32_result(value: f32) -> u64 {
    u64::from(value.to_bits())
}

fn f64_result(value: f64) -> u64 {
    value.to_bits()
}

fn read_c_long(address: u64, base: u32) -> (i64, u64) {
    if address == 0 {
        return (0, 0);
    }
    let mut end = std::ptr::null_mut::<libc::c_char>();
    // SAFETY: caller passes a NUL-terminated C string; libc writes the end pointer into `end`.
    let value = unsafe {
        libc::strtoll(
            address as *const libc::c_char,
            &mut end as *mut *mut libc::c_char,
            base as libc::c_int,
        )
    };
    (value, end as u64)
}

fn read_c_ulong(address: u64, base: u32) -> (u64, u64) {
    if address == 0 {
        return (0, 0);
    }
    let mut end = std::ptr::null_mut::<libc::c_char>();
    // SAFETY: caller passes a NUL-terminated C string; libc writes the end pointer into `end`.
    let value = unsafe {
        libc::strtoull(
            address as *const libc::c_char,
            &mut end as *mut *mut libc::c_char,
            base as libc::c_int,
        )
    };
    (value, end as u64)
}

fn register_crt_convert(registry: &mut HostRegistry) {
    let module = "api-ms-win-crt-convert-l1-1-0.dll";
    registry.register(module, "atoi", |call| {
        let (value, _) = read_c_long(call.rcx, 10);
        (value as i32 as u32) as u64
    });
    registry.register(module, "atoll", |call| read_c_long(call.rcx, 10).0 as u64);
    registry.register(module, "strtol", |call| {
        let (value, end) = read_c_long(call.rcx, call.r8 as u32);
        write_u64(call.rdx, end);
        (value as i32 as u32) as u64
    });
    registry.register(module, "strtoul", |call| {
        let (value, end) = read_c_ulong(call.rcx, call.r8 as u32);
        write_u64(call.rdx, end);
        (value as u32) as u64
    });
    registry.register(module, "strtoll", |call| {
        let (value, end) = read_c_long(call.rcx, call.r8 as u32);
        write_u64(call.rdx, end);
        value as u64
    });
    registry.register(module, "_strtoi64", |call| {
        let (value, end) = read_c_long(call.rcx, call.r8 as u32);
        write_u64(call.rdx, end);
        value as u64
    });
    registry.register(module, "strtoull", |call| {
        let (value, end) = read_c_ulong(call.rcx, call.r8 as u32);
        write_u64(call.rdx, end);
        value
    });
    registry.register(module, "_strtoui64", |call| {
        let (value, end) = read_c_ulong(call.rcx, call.r8 as u32);
        write_u64(call.rdx, end);
        value
    });
    registry.register(module, "atof", |call| {
        if call.rcx == 0 {
            return 0;
        }
        // SAFETY: caller passes a NUL-terminated C string.
        let value = unsafe { libc::strtod(call.rcx as *const libc::c_char, std::ptr::null_mut()) };
        value.to_bits()
    });
    registry.register(module, "strtod", |call| {
        if call.rcx == 0 {
            write_u64(call.rdx, 0);
            return 0;
        }
        let mut end = std::ptr::null_mut::<libc::c_char>();
        // SAFETY: caller passes a NUL-terminated C string.
        let value = unsafe { libc::strtod(call.rcx as *const libc::c_char, &mut end as *mut _) };
        write_u64(call.rdx, end as u64);
        value.to_bits()
    });
    registry.register(module, "strtof", |call| {
        if call.rcx == 0 {
            write_u64(call.rdx, 0);
            return 0;
        }
        let mut end = std::ptr::null_mut::<libc::c_char>();
        // SAFETY: caller passes a NUL-terminated C string.
        let value = unsafe { libc::strtod(call.rcx as *const libc::c_char, &mut end as *mut _) };
        write_u64(call.rdx, end as u64);
        f32_result(value as f32)
    });
    registry.register(module, "_itoa", |call| {
        if call.rdx == 0 {
            return 0;
        }
        let value = call.rcx as i32;
        let radix = (call.r8 as u32).clamp(2, 36);
        let mut text = if radix == 10 {
            value.to_string()
        } else {
            let negative = value < 0;
            let mut magnitude = (value as i64).unsigned_abs();
            let digits = b"0123456789abcdefghijklmnopqrstuvwxyz";
            let mut out = Vec::new();
            if magnitude == 0 {
                out.push(b'0');
            }
            while magnitude != 0 {
                out.push(digits[(magnitude % u64::from(radix)) as usize]);
                magnitude /= u64::from(radix);
            }
            if negative {
                out.push(b'-');
            }
            out.reverse();
            String::from_utf8(out).unwrap_or_default()
        };
        text.push('\0');
        // SAFETY: caller supplies a writable buffer large enough for the converted string.
        unsafe {
            std::ptr::copy_nonoverlapping(text.as_ptr(), call.rdx as *mut u8, text.len());
        }
        call.rdx
    });
}

fn register_crt_utility(registry: &mut HostRegistry) {
    let module = "api-ms-win-crt-utility-l1-1-0.dll";
    registry.register(module, "srand", |call| {
        RAND_STATE.store(call.rcx as u32, Ordering::Relaxed);
        0
    });
    registry.register(module, "rand", |_| {
        let mut state = RAND_STATE.load(Ordering::Relaxed);
        state = state.wrapping_mul(214013).wrapping_add(2531011);
        RAND_STATE.store(state, Ordering::Relaxed);
        u64::from((state >> 16) & 0x7fff)
    });
    registry.register(module, "qsort", |call| {
        let base = call.rcx;
        let count = call.rdx as usize;
        let width = call.r8 as usize;
        let comparator = call.r9;
        if base == 0 || count <= 1 || width == 0 || comparator == 0 {
            return 0;
        }
        let mut items: Vec<Vec<u8>> = (0..count)
            .map(|index| {
                // SAFETY: caller supplies `count` elements of `width` bytes each.
                unsafe {
                    std::slice::from_raw_parts((base as *const u8).add(index * width), width)
                        .to_vec()
                }
            })
            .collect();
        items.sort_by(|left, right| {
            // SAFETY: comparator is a Win64 function taking two element pointers.
            let result = unsafe {
                call_win64_args(comparator, left.as_ptr() as u64, right.as_ptr() as u64, 0)
            } as i32;
            result.cmp(&0)
        });
        for (index, item) in items.iter().enumerate() {
            // SAFETY: destination range is the caller-provided array of `count` elements.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    item.as_ptr(),
                    (base as *mut u8).add(index * width),
                    width,
                );
            }
        }
        0
    });
    registry.register(module, "bsearch", |call| {
        let key = call.rcx;
        let base = call.rdx;
        let count = call.r8 as usize;
        let width = call.r9 as usize;
        // SAFETY: ABI-compliant callers pass comparator and result pointer on the stack.
        let comparator = unsafe { call.int_arg(4) };
        let result_out = unsafe { call.int_arg(5) };
        if base == 0 || width == 0 || comparator == 0 {
            if result_out != 0 {
                write_u64(result_out, 0);
            }
            return 0;
        }
        let mut low = 0usize;
        let mut high = count;
        while low < high {
            let mid = low + (high - low) / 2;
            let element = (base as *const u8).wrapping_add(mid * width);
            // SAFETY: comparator is a Win64 function taking two element pointers.
            let ord = unsafe { call_win64_args(comparator, key, element as u64, 0) as i32 };
            if ord == 0 {
                if result_out != 0 {
                    write_u64(result_out, element as u64);
                }
                return element as u64;
            } else if ord < 0 {
                high = mid;
            } else {
                low = mid + 1;
            }
        }
        if result_out != 0 {
            write_u64(result_out, 0);
        }
        0
    });
}

fn register_crt_ctype(registry: &mut HostRegistry) {
    let module = "api-ms-win-crt-string-l1-1-0.dll";
    registry.register(module, "isspace", |call| {
        u64::from(matches!(
            call.rcx as u8,
            b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c
        ))
    });
    registry.register(module, "isdigit", |call| {
        u64::from((call.rcx as u8).is_ascii_digit())
    });
    registry.register(module, "isxdigit", |call| {
        u64::from((call.rcx as u8).is_ascii_hexdigit())
    });
    registry.register(module, "isalpha", |call| {
        u64::from((call.rcx as u8).is_ascii_alphabetic())
    });
    registry.register(module, "isalnum", |call| {
        u64::from((call.rcx as u8).is_ascii_alphanumeric())
    });
    registry.register(module, "islower", |call| {
        u64::from((call.rcx as u8).is_ascii_lowercase())
    });
    registry.register(module, "isupper", |call| {
        u64::from((call.rcx as u8).is_ascii_uppercase())
    });
    registry.register(module, "isprint", |call| {
        let byte = call.rcx as u8;
        u64::from((0x20..=0x7e).contains(&byte))
    });
    registry.register(module, "isgraph", |call| {
        let byte = call.rcx as u8;
        u64::from((0x21..=0x7e).contains(&byte))
    });
    registry.register(module, "ispunct", |call| {
        let byte = call.rcx as u8;
        u64::from(byte.is_ascii_punctuation())
    });
    registry.register(module, "iscntrl", |call| {
        let byte = call.rcx as u8;
        u64::from(byte < 0x20 || byte == 0x7f)
    });
    registry.register(module, "tolower", |call| {
        u64::from((call.rcx as u8).to_ascii_lowercase())
    });
    registry.register(module, "toupper", |call| {
        u64::from((call.rcx as u8).to_ascii_uppercase())
    });
}

fn register_crt_heap(registry: &mut HostRegistry) {
    let module = "api-ms-win-crt-heap-l1-1-0.dll";
    registry.register(module, "malloc", |call| {
        // SAFETY: allocation failure is reported as a null return value.
        unsafe { libc::malloc(call.rcx as usize) as u64 }
    });
    registry.register(module, "free", |call| {
        if call.rcx != 0 {
            // SAFETY: caller passes a pointer previously returned by malloc/calloc/realloc.
            unsafe { libc::free(call.rcx as *mut libc::c_void) };
        }
        0
    });
    registry.register(module, "calloc", |call| {
        // SAFETY: allocation failure is reported as a null return value.
        unsafe { libc::calloc(call.rcx as usize, call.rdx as usize) as u64 }
    });
    registry.register(module, "realloc", |call| {
        // SAFETY: caller passes a live allocation pointer or null.
        unsafe { libc::realloc(call.rcx as *mut libc::c_void, call.rdx as usize) as u64 }
    });
    registry.register(module, "_aligned_malloc", |call| {
        let size = call.rcx as usize;
        let alignment = (call.rdx as usize).max(std::mem::size_of::<usize>());
        let mut pointer = std::ptr::null_mut::<libc::c_void>();
        // SAFETY: posix_memalign writes the allocated pointer on success.
        let rc = unsafe { libc::posix_memalign(&mut pointer, alignment, size) };
        if rc == 0 { pointer as u64 } else { 0 }
    });
    registry.register(module, "_aligned_free", |call| {
        if call.rcx != 0 {
            // SAFETY: pointer was returned by posix_memalign through _aligned_malloc.
            unsafe { libc::free(call.rcx as *mut libc::c_void) };
        }
        0
    });
}

fn hle_vsscanf(call: &HostCall) -> u64 {
    let Some(input) = read_c_string(call.rdx) else {
        return u64::MAX;
    };
    let Some(format) = read_c_string(call.r9) else {
        return u64::MAX;
    };
    // SAFETY: the internal UCRT entry supplies a valid va_list pointer as its sixth argument.
    let va_list = unsafe { call.int_arg(5) };
    let input_bytes = input.into_bytes();
    let mut input_pos = 0usize;
    let mut assigned = 0usize;
    let mut arg_index = 0usize;
    let format_chars: Vec<char> = format.chars().collect();
    let mut format_pos = 0usize;
    let skip_ws = |pos: &mut usize| {
        while *pos < input_bytes.len() && input_bytes[*pos].is_ascii_whitespace() {
            *pos += 1;
        }
    };
    while format_pos < format_chars.len() {
        let ch = format_chars[format_pos];
        format_pos += 1;
        if ch.is_ascii_whitespace() {
            skip_ws(&mut input_pos);
            continue;
        }
        if ch != '%' {
            if input_pos >= input_bytes.len() || input_bytes[input_pos] != ch as u8 {
                break;
            }
            input_pos += 1;
            continue;
        }
        if format_pos >= format_chars.len() {
            break;
        }
        if format_chars[format_pos] == '%' {
            format_pos += 1;
            if input_pos >= input_bytes.len() || input_bytes[input_pos] != b'%' {
                break;
            }
            input_pos += 1;
            continue;
        }
        let mut suppress = false;
        if format_pos < format_chars.len() && format_chars[format_pos] == '*' {
            suppress = true;
            format_pos += 1;
        }
        let mut width = 0usize;
        while format_pos < format_chars.len() {
            if let Some(digit) = format_chars[format_pos].to_digit(10) {
                width = width.saturating_mul(10).saturating_add(digit as usize);
                format_pos += 1;
            } else {
                break;
            }
        }
        let mut long_count = 0usize;
        let mut short_count = 0usize;
        let mut i64_modifier = false;
        while format_pos < format_chars.len() {
            match format_chars[format_pos] {
                'l' => {
                    long_count += 1;
                    format_pos += 1;
                }
                'h' => {
                    short_count += 1;
                    format_pos += 1;
                }
                'I' => {
                    format_pos += 1;
                    if format_pos < format_chars.len() && format_chars[format_pos] == '6' {
                        format_pos += 1;
                        if format_pos < format_chars.len() && format_chars[format_pos] == '4' {
                            format_pos += 1;
                        }
                    }
                    i64_modifier = true;
                }
                'z' | 't' | 'j' => {
                    long_count += 1;
                    format_pos += 1;
                }
                _ => break,
            }
        }
        if format_pos >= format_chars.len() {
            break;
        }
        let conversion = format_chars[format_pos];
        format_pos += 1;
        let destination = if suppress || va_list == 0 {
            0
        } else {
            // SAFETY: Windows x64 va_list points to one 8-byte slot per variadic argument.
            let pointer =
                unsafe { ((va_list + (arg_index as u64) * 8) as *const u64).read_unaligned() };
            arg_index += 1;
            pointer
        };
        match conversion {
            's' | 'S' => {
                skip_ws(&mut input_pos);
                if input_pos >= input_bytes.len() {
                    break;
                }
                let limit = if width == 0 { usize::MAX } else { width };
                let start = input_pos;
                while input_pos < input_bytes.len()
                    && input_pos - start < limit
                    && !input_bytes[input_pos].is_ascii_whitespace()
                {
                    input_pos += 1;
                }
                if input_pos == start {
                    break;
                }
                if destination != 0 {
                    // SAFETY: destination points to a writable buffer of at least token length + 1.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            input_bytes.as_ptr().add(start),
                            destination as *mut u8,
                            input_pos - start,
                        );
                        (destination as *mut u8).add(input_pos - start).write(0);
                    }
                }
                if !suppress {
                    assigned += 1;
                }
            }
            'c' => {
                let count_chars = width.max(1);
                if input_pos + count_chars > input_bytes.len() {
                    break;
                }
                if destination != 0 {
                    // SAFETY: destination has room for width characters.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            input_bytes.as_ptr().add(input_pos),
                            destination as *mut u8,
                            count_chars,
                        );
                    }
                }
                input_pos += count_chars;
                if !suppress {
                    assigned += 1;
                }
            }
            'd' | 'i' | 'u' | 'x' | 'X' | 'o' | 'p' => {
                skip_ws(&mut input_pos);
                let mut negative = false;
                if input_pos < input_bytes.len()
                    && (input_bytes[input_pos] == b'+' || input_bytes[input_pos] == b'-')
                {
                    negative = input_bytes[input_pos] == b'-';
                    input_pos += 1;
                }
                let radix = match conversion {
                    'x' | 'X' | 'p' => 16,
                    'o' => 8,
                    _ => 10,
                };
                if radix == 16
                    && input_pos + 2 < input_bytes.len()
                    && input_bytes[input_pos] == b'0'
                    && matches!(input_bytes[input_pos + 1], b'x' | b'X')
                    && (input_bytes[input_pos + 2] as char).is_ascii_hexdigit()
                {
                    input_pos += 2;
                }
                let mut value: u64 = 0;
                let mut digits = 0usize;
                while input_pos < input_bytes.len() {
                    let byte = input_bytes[input_pos];
                    let digit = match (byte as char).to_digit(radix) {
                        Some(digit) => digit,
                        None => break,
                    };
                    value = value
                        .wrapping_mul(u64::from(radix))
                        .wrapping_add(u64::from(digit));
                    input_pos += 1;
                    digits += 1;
                }
                if digits == 0 {
                    break;
                }
                if negative {
                    value = (value as i64).wrapping_neg() as u64;
                }
                if destination != 0 {
                    let wide = long_count >= 2 || i64_modifier || conversion == 'p';
                    // SAFETY: destination points to an integer variable matching the conversion.
                    unsafe {
                        if wide {
                            (destination as *mut u64).write_unaligned(value);
                        } else if short_count >= 2 {
                            (destination as *mut u8).write_unaligned(value as u8);
                        } else if short_count == 1 {
                            (destination as *mut u16).write_unaligned(value as u16);
                        } else {
                            (destination as *mut u32).write_unaligned(value as u32);
                        }
                    }
                }
                if !suppress {
                    assigned += 1;
                }
            }
            'f' | 'e' | 'E' | 'g' | 'G' | 'a' | 'A' => {
                skip_ws(&mut input_pos);
                let start = input_pos;
                while input_pos < input_bytes.len()
                    && matches!(
                        input_bytes[input_pos],
                        b'0'..=b'9' | b'+' | b'-' | b'.' | b'e' | b'E' | b'x' | b'X' | b'p' | b'P'
                    )
                {
                    input_pos += 1;
                }
                let Some(text) = std::str::from_utf8(&input_bytes[start..input_pos]).ok() else {
                    break;
                };
                let Ok(value) = text.parse::<f64>() else {
                    break;
                };
                if destination != 0 {
                    // SAFETY: destination points to a float or double per the length modifier.
                    unsafe {
                        if long_count > 0 {
                            (destination as *mut f64).write_unaligned(value);
                        } else {
                            (destination as *mut f32).write_unaligned(value as f32);
                        }
                    }
                }
                if !suppress {
                    assigned += 1;
                }
            }
            _ => break,
        }
    }
    assigned as u64
}

fn register_crt_math(registry: &mut HostRegistry) {
    let module = "api-ms-win-crt-math-l1-1-0.dll";
    registry.register(module, "sinf", |call| {
        f32_result(call.float_args4()[0].sin())
    });
    registry.register(module, "cosf", |call| {
        f32_result(call.float_args4()[0].cos())
    });
    registry.register(module, "tanf", |call| {
        f32_result(call.float_args4()[0].tan())
    });
    registry.register(module, "asinf", |call| {
        f32_result(call.float_args4()[0].asin())
    });
    registry.register(module, "acosf", |call| {
        f32_result(call.float_args4()[0].acos())
    });
    registry.register(module, "atanf", |call| {
        f32_result(call.float_args4()[0].atan())
    });
    registry.register(module, "atan2f", |call| {
        let args = call.float_args4();
        f32_result(args[0].atan2(args[1]))
    });
    registry.register(module, "powf", |call| {
        let args = call.float_args4();
        f32_result(args[0].powf(args[1]))
    });
    registry.register(module, "expf", |call| {
        f32_result(call.float_args4()[0].exp())
    });
    registry.register(module, "exp2f", |call| {
        f32_result(call.float_args4()[0].exp2())
    });
    registry.register(module, "logf", |call| {
        f32_result(call.float_args4()[0].ln())
    });
    registry.register(module, "log2f", |call| {
        f32_result(call.float_args4()[0].log2())
    });
    registry.register(module, "log10f", |call| {
        f32_result(call.float_args4()[0].log10())
    });
    registry.register(module, "sqrtf", |call| {
        f32_result(call.float_args4()[0].sqrt())
    });
    registry.register(module, "fabsf", |call| {
        f32_result(call.float_args4()[0].abs())
    });
    registry.register(module, "floorf", |call| {
        f32_result(call.float_args4()[0].floor())
    });
    registry.register(module, "ceilf", |call| {
        f32_result(call.float_args4()[0].ceil())
    });
    registry.register(module, "roundf", |call| {
        f32_result(call.float_args4()[0].round())
    });
    registry.register(module, "truncf", |call| {
        f32_result(call.float_args4()[0].trunc())
    });
    registry.register(module, "fmodf", |call| {
        let args = call.float_args4();
        f32_result(args[0] % args[1])
    });
    registry.register(module, "hypotf", |call| {
        let args = call.float_args4();
        f32_result(args[0].hypot(args[1]))
    });
    registry.register(module, "sin", |call| {
        f64_result(call.double_args4()[0].sin())
    });
    registry.register(module, "cos", |call| {
        f64_result(call.double_args4()[0].cos())
    });
    registry.register(module, "tan", |call| {
        f64_result(call.double_args4()[0].tan())
    });
    registry.register(module, "asin", |call| {
        f64_result(call.double_args4()[0].asin())
    });
    registry.register(module, "acos", |call| {
        f64_result(call.double_args4()[0].acos())
    });
    registry.register(module, "atan", |call| {
        f64_result(call.double_args4()[0].atan())
    });
    registry.register(module, "atan2", |call| {
        let args = call.double_args4();
        f64_result(args[0].atan2(args[1]))
    });
    registry.register(module, "pow", |call| {
        let args = call.double_args4();
        f64_result(args[0].powf(args[1]))
    });
    registry.register(module, "exp", |call| {
        f64_result(call.double_args4()[0].exp())
    });
    registry.register(module, "exp2", |call| {
        f64_result(call.double_args4()[0].exp2())
    });
    registry.register(module, "log", |call| {
        f64_result(call.double_args4()[0].ln())
    });
    registry.register(module, "log10", |call| {
        f64_result(call.double_args4()[0].log10())
    });
    registry.register(module, "sqrt", |call| {
        f64_result(call.double_args4()[0].sqrt())
    });
    registry.register(module, "fabs", |call| {
        f64_result(call.double_args4()[0].abs())
    });
    registry.register(module, "floor", |call| {
        f64_result(call.double_args4()[0].floor())
    });
    registry.register(module, "ceil", |call| {
        f64_result(call.double_args4()[0].ceil())
    });
    registry.register(module, "fmod", |call| {
        let args = call.double_args4();
        f64_result(args[0] % args[1])
    });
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
        |_| u64::from(teb::current_thread_id().unwrap_or_else(current_tid)),
    );
    registry.register("kernel32.dll", "GetCurrentThreadId", |_| {
        u64::from(teb::current_thread_id().unwrap_or_else(current_tid))
    });
    registry.register(
        "api-ms-win-core-processthreads-l1-1-1.dll",
        "IsProcessorFeaturePresent",
        |call| {
            // PF_* ids reported present on the host (winbase.h): 0=PF_FLOATING_POINT_PRESENT,
            // 1=PF_COMPARE_EXCHANGE_DOUBLE, 2=PF_486_CPU_PRESENT,
            // 3=PF_MMX_INSTRUCTIONS_AVAILABLE, 4=PF_PPC_MOVEMM64_INSTRUCTIONS_AVAILABLE,
            // 5=PF_ALPHA_BYTE_INSTRUCTIONS_AVAILABLE, 6=PF_XMMI_INSTRUCTIONS_AVAILABLE (SSE),
            // 10=PF_XMMI64_INSTRUCTIONS_AVAILABLE (SSE2), 13=PF_SSE3_INSTRUCTIONS_AVAILABLE.
            match call.rcx as u32 {
                0..=6 | 10 | 13 => 1,
                _ => 0,
            }
        },
    );
    registry.register(
        "api-ms-win-core-processthreads-l1-1-1.dll",
        "GetCurrentThreadStackLimits",
        |call| {
            // Approximate the current stack pointer with a local's address:
            // high = RSP rounded up to 64K + 64K, low = high - 8 MiB.
            let marker = 0u8;
            let rsp = &marker as *const u8 as u64;
            let high = (rsp.wrapping_add(0xFFFF) & !0xFFFFu64).wrapping_add(0x1_0000);
            let low = high.wrapping_sub(8 * 1024 * 1024);
            write_u64(call.rcx, low);
            write_u64(call.rdx, high);
            0
        },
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
        "api-ms-win-core-sysinfo-l1-1-0.dll",
        "GlobalMemoryStatusEx",
        |call| global_memory_status_ex(call.rcx),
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
        "api-ms-win-core-memory-l1-1-0.dll",
        "VirtualAlloc",
        |call| hle_virtual_alloc(call.rcx, call.rdx, call.r8 as u32, call.r9 as u32),
    );
    registry.register("api-ms-win-core-memory-l1-1-0.dll", "VirtualFree", |call| {
        hle_win32_virtual_free(call.rcx, call.rdx, call.r8 as u32)
    });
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
    registry.register("api-ms-win-crt-runtime-l1-1-0.dll", "_errno", |_| {
        &CRT_ERRNO as *const AtomicI32 as u64
    });
    registry.register("api-ms-win-crt-runtime-l1-1-0.dll", "_get_errno", |call| {
        if call.rcx != 0 {
            // SAFETY: caller supplies a writable int* out-pointer.
            unsafe {
                (call.rcx as *mut i32).write_unaligned(CRT_ERRNO.load(Ordering::Relaxed));
            }
        }
        0
    });
    registry.register("api-ms-win-crt-runtime-l1-1-0.dll", "_set_errno", |call| {
        CRT_ERRNO.store(call.rcx as i32, Ordering::Relaxed);
        0
    });
    registry.register(
        "api-ms-win-crt-runtime-l1-1-0.dll",
        "_initialize_onexit_table",
        |call| {
            let table = *ONEXIT_TABLE.get_or_init(|| {
                // SAFETY: ownership is intentionally leaked so the table address stays valid.
                Box::leak(Box::new([0u64; 2])).as_ptr() as u64
            });
            write_u64(call.rcx, table);
            0
        },
    );
    registry.register("api-ms-win-crt-runtime-l1-1-0.dll", "_set_app_type", |_| 0);
    registry.register(
        "api-ms-win-crt-runtime-l1-1-0.dll",
        "_configthreadlocale",
        |_| 0,
    );
    registry.register(
        "api-ms-win-crt-locale-l1-1-0.dll",
        "_configthreadlocale",
        |_| 0,
    );
    registry.register(
        "api-ms-win-crt-runtime-l1-1-0.dll",
        "_initialize_narrow_environment",
        |_| 0,
    );
    registry.register(
        "api-ms-win-crt-runtime-l1-1-0.dll",
        "_configure_narrow_argv",
        |_| 0,
    );
    registry.register(
        "api-ms-win-crt-runtime-l1-1-0.dll",
        "_set_invalid_parameter_handler",
        |_| 0,
    );
    registry.register("VCRUNTIME140.dll", "_set_purecall_handler", |_| 0);
    registry.register(
        "api-ms-win-core-errorhandling-l1-1-0.dll",
        "SetUnhandledExceptionFilter",
        |_| 0,
    );
    registry.register(
        "api-ms-win-crt-stdio-l1-1-0.dll",
        "__stdio_common_vsprintf",
        |call| hle_vsprintf_ansi(call),
    );
    registry.register(
        "api-ms-win-crt-stdio-l1-1-0.dll",
        "__stdio_common_vswprintf_s",
        |call| hle_vswprintf_s(call),
    );
    registry.register(
        "api-ms-win-crt-stdio-l1-1-0.dll",
        "__stdio_common_vswprintf",
        |call| hle_vswprintf_s(call),
    );
    registry.register(
        "api-ms-win-core-string-l1-1-0.dll",
        "MultiByteToWideChar",
        |call| hle_multi_byte_to_wide_char(call),
    );
    registry.register(
        "api-ms-win-core-string-l1-1-0.dll",
        "WideCharToMultiByte",
        |call| hle_wide_char_to_multi_byte(call),
    );
    registry.register("kernel32.dll", "MultiByteToWideChar", |call| {
        hle_multi_byte_to_wide_char(call)
    });
    registry.register("kernel32.dll", "WideCharToMultiByte", |call| {
        hle_wide_char_to_multi_byte(call)
    });
    registry.register(
        "api-ms-win-core-localization-l1-2-0.dll",
        "GetUserDefaultLocaleName",
        |call| {
            let units = [
                b'e' as u16,
                b'n' as u16,
                b'-' as u16,
                b'U' as u16,
                b'S' as u16,
                0,
            ];
            if call.rcx != 0 && call.rdx != 0 {
                let capacity = call.rdx as usize;
                let copy = units.len().min(capacity.saturating_sub(1));
                // SAFETY: caller supplies a writable UTF-16 buffer of `capacity` elements.
                unsafe {
                    for (index, unit) in units.iter().take(copy).enumerate() {
                        (call.rcx as *mut u16).add(index).write_unaligned(*unit);
                    }
                    (call.rcx as *mut u16).add(copy).write_unaligned(0);
                }
                (copy + 1) as u64
            } else {
                0
            }
        },
    );
    registry.register(
        "api-ms-win-core-localization-l1-2-0.dll",
        "LocaleNameToLCID",
        |_| 0x0409,
    );
    registry.register(
        "api-ms-win-core-localization-l1-2-0.dll",
        "FormatMessageA",
        |_| 0,
    );
    registry.register(
        "api-ms-win-core-localization-l1-2-3.dll",
        "GetUserDefaultGeoName",
        |call| {
            let buffer = call.rcx;
            let capacity = call.rdx as i32;
            let units = [b'U' as u16, b'S' as u16, 0];
            if buffer == 0 || capacity == 0 {
                return units.len() as u64;
            }
            if capacity < units.len() as i32 {
                LAST_ERROR.store(122, Ordering::Relaxed);
                return 162; // ERROR_INSUFFICIENT_BUFFER (approx)
            }
            // SAFETY: caller supplies a writable UTF-16 buffer of `capacity` elements.
            unsafe {
                for (index, unit) in units.iter().enumerate() {
                    (buffer as *mut u16).add(index).write_unaligned(*unit);
                }
            }
            units.len() as u64
        },
    );
    registry.register(
        "api-ms-win-core-processthreads-l1-1-2.dll",
        "SetProcessPriorityBoost",
        |_| 1,
    );
    for module in [
        "api-ms-win-core-file-l1-1-0.dll",
        "api-ms-win-core-file-l1-1-1.dll",
        "api-ms-win-core-file-l1-2-0.dll",
        "kernel32.dll",
    ] {
        registry.register(module, "CreateFileW", |call| hle_create_file(call, true));
        registry.register(module, "CreateFileA", |call| hle_create_file(call, false));
        registry.register(module, "GetFileAttributesW", |call| {
            hle_get_file_attributes(call, true)
        });
        registry.register(module, "GetFileAttributesA", |call| {
            hle_get_file_attributes(call, false)
        });
        registry.register(module, "FlushFileBuffers", |call| {
            hle_flush_file_buffers(call.rcx)
        });
        registry.register(module, "ReadFile", |call| hle_read_file(call));
        registry.register(module, "WriteFile", |call| hle_write_file(call));
        registry.register(module, "GetFileSizeEx", |call| {
            hle_get_file_size_ex(call.rcx, call.rdx)
        });
        registry.register(module, "GetFileSize", |call| {
            hle_get_file_size(call.rcx, call.rdx)
        });
        registry.register(module, "SetFilePointerEx", |call| {
            hle_set_file_pointer_ex(call)
        });
        registry.register(module, "GetFileTime", |call| hle_get_file_time(call));
        registry.register(module, "GetFileInformationByHandle", |call| {
            let Some(object) = lookup_file(call.rcx) else {
                LAST_ERROR.store(6, Ordering::Relaxed);
                return 0;
            };
            let Ok(metadata) = object
                .file
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .metadata()
            else {
                LAST_ERROR.store(1, Ordering::Relaxed);
                return 0;
            };
            if call.rdx != 0 {
                // BY_HANDLE_FILE_INFORMATION is 52 bytes on x64; populate attributes and sizes.
                // SAFETY: caller supplies a writable BY_HANDLE_FILE_INFORMATION buffer.
                unsafe {
                    std::ptr::write_bytes(call.rdx as *mut u8, 0, 52);
                    let attributes: u32 = if metadata.is_dir() { 0x10 } else { 0x80 };
                    (call.rdx as *mut u32).write_unaligned(attributes);
                    (call.rdx as *mut u32)
                        .add(7)
                        .write_unaligned((metadata.len() >> 32) as u32);
                    (call.rdx as *mut u32)
                        .add(8)
                        .write_unaligned(metadata.len() as u32);
                }
            }
            1
        });
    }
    registry.register("api-ms-win-crt-string-l1-1-0.dll", "strcspn", |call| {
        hle_strcspn(call.rcx, call.rdx)
    });
    registry.register("api-ms-win-crt-string-l1-1-0.dll", "strtok_s", |call| {
        hle_strtok_s(call)
    });
    registry.register("api-ms-win-crt-stdio-l1-1-0.dll", "_wfopen", |_| 0);
    registry.register("api-ms-win-crt-time-l1-1-0.dll", "_time64", |call| {
        hle_time64(call.rcx)
    });
    registry.register("api-ms-win-crt-string-l1-1-0.dll", "wcslen", |call| {
        if call.rcx == 0 {
            return 0;
        }
        let mut len = 0usize;
        // SAFETY: caller passes a NUL-terminated UTF-16 string.
        unsafe {
            while (call.rcx as *const u16).add(len).read_unaligned() != 0 {
                len += 1;
            }
        }
        len as u64
    });
    registry.register("MSVCP140.dll", "?_Random_device@std@@YAIXZ", |_| {
        static SEED: AtomicU64 = AtomicU64::new(0x9e37_79b9_7f4a_7c15);
        let mut state = SEED.load(Ordering::Relaxed);
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        SEED.store(state, Ordering::Relaxed);
        state as u32 as u64
    });
    registry.register_ordinal("WS2_32.dll", 115, |call| {
        // WSAStartup(wVersionRequested, lpWSAData): report Winsock 2.2 and fill version fields.
        if call.rdx != 0 {
            // SAFETY: caller supplies a writable WSADATA structure; set the leading version words.
            unsafe {
                (call.rdx as *mut u16).write_unaligned(0x0202);
                (call.rdx as *mut u16).add(1).write_unaligned(0x0202);
            }
        }
        0
    });
    registry.register("dbghelp.dll", "MiniDumpWriteDump", |_| 0);
    registry.register("rpcrt4.dll", "UuidCreate", |call| {
        if call.rcx != 0 {
            static COUNTER: AtomicU64 = AtomicU64::new(1);
            let value = COUNTER.fetch_add(1, Ordering::Relaxed);
            // SAFETY: caller supplies a writable 16-byte UUID out-pointer.
            unsafe {
                let bytes = call.rcx as *mut u8;
                for index in 0..16usize {
                    bytes
                        .add(index)
                        .write((value.wrapping_mul(37) >> (index % 8)) as u8);
                }
            }
        }
        0
    });
    registry.register(
        "api-ms-win-crt-stdio-l1-1-0.dll",
        "__stdio_common_vsscanf",
        |call| hle_vsscanf(call),
    );
    register_crt_math(registry);
    register_crt_ctype(registry);
    register_crt_heap(registry);
    register_crt_convert(registry);
    register_crt_utility(registry);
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
    for module in ["api-ms-win-core-interlocked-l1-1-0.dll", "kernel32.dll"] {
        registry.register(module, "InitializeSListHead", |call| {
            if call.rcx != 0 {
                // SAFETY: caller supplied a writable 16-byte SLIST_HEADER.
                unsafe {
                    std::ptr::write_bytes(call.rcx as *mut u8, 0, 16);
                }
            }
            0
        });
    }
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
    for module in [
        "api-ms-win-core-synch-l1-1-0.dll",
        "api-ms-win-core-synch-l1-2-0.dll",
        "api-ms-win-core-synch-l1-2-1.dll",
        "kernel32.dll",
    ] {
        registry.register(module, "CreateEventW", |call| {
            let manual_reset = call.rdx != 0;
            let initial_state = call.r8 != 0;
            insert_sync(SyncObject::event(manual_reset, initial_state))
        });
        registry.register(module, "CreateEventA", |call| {
            let manual_reset = call.rdx != 0;
            let initial_state = call.r8 != 0;
            insert_sync(SyncObject::event(manual_reset, initial_state))
        });
        registry.register(module, "CreateSemaphoreW", |call| {
            let initial = call.rdx as u32;
            let maximum = call.r8 as u32;
            insert_sync(SyncObject::semaphore(initial, maximum))
        });
        registry.register(module, "CreateSemaphoreExW", |call| {
            let initial = call.rdx as u32;
            let maximum = call.r8 as u32;
            insert_sync(SyncObject::semaphore(initial, maximum))
        });
        registry.register(module, "CreateMutexA", |call| {
            insert_sync(SyncObject::mutex(call.r8 != 0))
        });
        registry.register(module, "CreateMutexW", |call| {
            insert_sync(SyncObject::mutex(call.r8 != 0))
        });
        registry.register(module, "SetEvent", |call| {
            if let Some(sync) = lookup_sync(call.rcx) {
                sync.set_event();
                1
            } else {
                LAST_ERROR.store(6, Ordering::Relaxed);
                0
            }
        });
        registry.register(module, "ResetEvent", |call| {
            if let Some(sync) = lookup_sync(call.rcx) {
                sync.reset_event();
                1
            } else {
                LAST_ERROR.store(6, Ordering::Relaxed);
                0
            }
        });
        registry.register(module, "ReleaseMutex", |call| {
            if lookup_sync(call.rcx).is_some_and(|sync| sync.release_mutex()) {
                1
            } else {
                LAST_ERROR.store(6, Ordering::Relaxed);
                0
            }
        });
        registry.register(module, "ReleaseSemaphore", |call| {
            let release_count = call.rdx as u32;
            let Some(sync) = lookup_sync(call.rcx) else {
                LAST_ERROR.store(6, Ordering::Relaxed);
                return 0;
            };
            match sync.release_semaphore(release_count) {
                Some(previous) => {
                    if call.r8 != 0 {
                        // SAFETY: caller supplies a writable LONG out-pointer.
                        unsafe { (call.r8 as *mut u32).write_unaligned(previous) };
                    }
                    1
                }
                None => {
                    LAST_ERROR.store(87, Ordering::Relaxed);
                    0
                }
            }
        });
    }
    registry.register(
        "api-ms-win-core-synch-l1-1-0.dll",
        "DeleteCriticalSection",
        |_| 0,
    );
    for module in [
        "api-ms-win-core-synch-l1-1-0.dll",
        "api-ms-win-core-synch-l1-2-0.dll",
        "kernel32.dll",
    ] {
        registry.register(module, "AcquireSRWLockExclusive", |call| {
            acquire_srw_exclusive(call.rcx);
            0
        });
        registry.register(module, "ReleaseSRWLockExclusive", |call| {
            release_srw_exclusive(call.rcx);
            0
        });
        registry.register(module, "AcquireSRWLockShared", |call| {
            acquire_srw_shared(call.rcx);
            0
        });
        registry.register(module, "ReleaseSRWLockShared", |call| {
            release_srw_shared(call.rcx);
            0
        });
        registry.register(module, "TryAcquireSRWLockExclusive", |call| {
            u64::from(try_acquire_srw_exclusive(call.rcx))
        });
        registry.register(module, "TryAcquireSRWLockShared", |call| {
            u64::from(try_acquire_srw_shared(call.rcx))
        });
        registry.register(module, "InitializeSRWLock", |call| {
            if call.rcx != 0 {
                // SAFETY: caller supplies a writable SRWLOCK (pointer-sized).
                unsafe { std::ptr::write_bytes(call.rcx as *mut u8, 0, 8) };
            }
            0
        });
    }
    for module in [
        "api-ms-win-core-synch-l1-1-0.dll",
        "api-ms-win-core-synch-l1-2-1.dll",
        "kernel32.dll",
    ] {
        registry.register(module, "WaitForSingleObjectEx", |call| {
            hle_wait_single_object(call.rcx, call.rdx as u32)
        });
        registry.register(module, "WaitForSingleObject", |call| {
            hle_wait_single_object(call.rcx, call.rdx as u32)
        });
        registry.register(module, "WaitForMultipleObjects", |call| {
            hle_wait_multiple_objects(call.rcx, call.rdx, call.r8 != 0, call.r9 as u32)
        });
        registry.register(module, "WaitForMultipleObjectsEx", |call| {
            hle_wait_multiple_objects(call.rcx, call.rdx, call.r8 != 0, call.r9 as u32)
        });
    }
    for module in [
        "api-ms-win-core-synch-l1-1-0.dll",
        "api-ms-win-core-synch-l1-1-2.dll",
        "api-ms-win-core-synch-l1-1-1.dll",
        "kernel32.dll",
    ] {
        registry.register(module, "EnterCriticalSection", |call| {
            enter_critical_section(call.rcx);
            0
        });
        registry.register(module, "LeaveCriticalSection", |call| {
            leave_critical_section(call.rcx);
            0
        });
        registry.register(module, "TryEnterCriticalSection", |call| {
            u64::from(try_enter_critical_section(call.rcx))
        });
    }
    for module in [
        "api-ms-win-core-synch-l1-1-0.dll",
        "api-ms-win-core-synch-l1-1-2.dll",
        "api-ms-win-core-synch-l1-2-0.dll",
        "kernel32.dll",
    ] {
        registry.register(module, "Sleep", |call| {
            let millis = call.rcx.min(10_000);
            if millis == 0 {
                std::thread::yield_now();
            } else {
                std::thread::sleep(Duration::from_millis(millis));
            }
            0
        });
    }
    for module in [
        "api-ms-win-core-synch-l1-1-0.dll",
        "api-ms-win-core-synch-l1-2-0.dll",
        "kernel32.dll",
    ] {
        registry.register(module, "SleepConditionVariableCS", |call| {
            let condition = call.rcx;
            let critical_section = call.rdx;
            sleep_condition_variable(
                condition,
                call.r8 as u32,
                || leave_critical_section(critical_section),
                || enter_critical_section(critical_section),
            )
        });
        registry.register(module, "SleepConditionVariableSRW", |call| {
            let condition = call.rcx;
            let srw = call.rdx;
            let shared = (call.r9 & 1) != 0;
            sleep_condition_variable(
                condition,
                call.r8 as u32,
                || {
                    if shared {
                        release_srw_shared(srw);
                    } else {
                        release_srw_exclusive(srw);
                    }
                },
                || {
                    if shared {
                        acquire_srw_shared(srw);
                    } else {
                        acquire_srw_exclusive(srw);
                    }
                },
            )
        });
        registry.register(module, "WakeConditionVariable", |call| {
            wake_condition_variable(call.rcx, false);
            0
        });
        registry.register(module, "WakeAllConditionVariable", |call| {
            wake_condition_variable(call.rcx, true);
            0
        });
        registry.register(module, "InitializeConditionVariable", |call| {
            if call.rcx != 0 {
                // SAFETY: caller supports a writable CONDITION_VARIABLE (8 bytes on x64).
                unsafe { std::ptr::write_bytes(call.rcx as *mut u8, 0, 8) };
            }
            0
        });
    }
    registry.register("api-ms-win-core-handle-l1-1-0.dll", "CloseHandle", |call| {
        if call.rcx == 0 {
            return 0;
        }
        if let Ok(mut table) = thread_table().lock() {
            table.remove(&call.rcx);
        }
        if let Ok(mut table) = sync_table().lock() {
            table.remove(&call.rcx);
        }
        if let Ok(mut table) = file_table().lock() {
            table.remove(&call.rcx);
        }
        1
    });
    for module in [
        "api-ms-win-core-synch-l1-1-0.dll",
        "api-ms-win-core-synch-l1-1-2.dll",
        "kernel32.dll",
    ] {
        registry.register(module, "InitializeCriticalSection", |call| {
            if call.rcx != 0 {
                // SAFETY: caller supplies a writable RTL_CRITICAL_SECTION buffer.
                unsafe {
                    std::ptr::write_bytes(call.rcx as *mut u8, 0, 40);
                }
            }
            0
        });
    }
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
    registry.register_ordinal("GameInput.dll", 1, |call| {
        let object = game_input_object();
        if call.rcx != 0 {
            write_u64(call.rcx, object);
        }
        0 // S_OK
    });
    for index in 0..FAKE_COM_VTABLE_SLOTS {
        let name = format!("GameInputCreate#method{index}");
        registry.register("GameInput.dll", &name, move |_| 0);
    }
    registry.register("XCRDAPI.dll", "DStorageGetFactory", |call| {
        let object = direct_storage_object();
        if call.rdx != 0 {
            write_u64(call.rdx, object);
        }
        0 // S_OK
    });
    for index in 0..FAKE_COM_VTABLE_SLOTS {
        let name = format!("DStorageGetFactory#method{index}");
        registry.register("XCRDAPI.dll", &name, move |_| 0);
    }
    // Factory creation slots observed in guest sdsm wrappers: out-pointer in R9 (slots
    // 10 and 4) or stack arg5 (slot 5). S_OK with nothing written leaves the caller's
    // object field null, dereferenced hundreds of calls later.
    for slot in [4usize, 10] {
        let name = format!("DStorageGetFactory#method{slot}");
        registry.register("XCRDAPI.dll", &name, |call| {
            let out = call.r9;
            if out == 0 || !try_write_range(out, 8) {
                return 0x8000_4003; // E_POINTER
            }
            write_u64(out, new_d3d12_child());
            0
        });
    }
    registry.register("XCRDAPI.dll", "DStorageGetFactory#method5", |call| {
        // SAFETY: ABI-compliant callers pass the out pointer as the fifth (stack) argument.
        let out = unsafe { call.int_arg(4) };
        if out == 0 || !try_write_range(out, 8) {
            return 0x8000_4003; // E_POINTER
        }
        write_u64(out, new_d3d12_child());
        0
    });
    for module in ["api-ms-win-core-processtopology-l1-1-0.dll", "kernel32.dll"] {
        registry.register(module, "GetThreadGroupAffinity", |call| {
            if call.rdx != 0 {
                // SAFETY: caller supplies a writable GROUP_AFFINITY (16 bytes on x64).
                unsafe {
                    std::ptr::write_bytes(call.rdx as *mut u8, 0, 16);
                    (call.rdx as *mut u64).write_unaligned(1); // processor 0
                }
            }
            1
        });
        registry.register(module, "SetThreadGroupAffinity", |call| {
            if call.r8 != 0 {
                // SAFETY: optional PreviousGroupAffinity out-pointer is writable when non-null.
                unsafe {
                    std::ptr::write_bytes(call.r8 as *mut u8, 0, 16);
                    (call.r8 as *mut u64).write_unaligned(1);
                }
            }
            1
        });
    }
    for module in ["api-ms-win-core-processthreads-l1-1-0.dll", "kernel32.dll"] {
        registry.register(module, "GetProcessId", |_| {
            // SAFETY: getpid has no preconditions.
            unsafe { libc::getpid() as u64 }
        });
        registry.register(module, "OpenThread", |call| {
            let target_tid = call.r8 as u32;
            if target_tid == current_tid() {
                u64::MAX - 1 // pseudo current-thread handle
            } else {
                LAST_ERROR.store(87, Ordering::Relaxed);
                0
            }
        });
    }
    registry.register("d3d12_xs.dll", "D3D12ConfigureVirtualMemoryX", |_| 0);
    registry.register("d3d12_xs.dll", "D3D12XboxCreateDevice", |call| {
        // The fourth argument (R9) is the `void**` out-device pointer in the Xbox create call.
        let out = call.r9;
        if out == 0 || !try_write_range(out, 8) {
            return 0x8000_4003; // E_POINTER
        }
        let device = d3d12_device_object();
        write_u64(out, device);
        0 // S_OK
    });
    registry.register(
        "d3d12_xs.dll",
        "D3D12SerializeVersionedRootSignature",
        |call| {
            // Bring-up serializer: hand back a synthetic blob over a zeroed 4 KiB buffer and
            // a null error blob. The guest factory treats any failure HRESULT here as fatal
            // for the whole interned-resource path, so success must be reported.
            if call.rdx == 0 || !try_write_range(call.rdx, 8) {
                return 0x8000_4003; // E_POINTER
            }
            write_u64(call.rdx, d3d12_blob_object());
            if call.r8 != 0 {
                write_u64(call.r8, 0);
            }
            0 // S_OK
        },
    );
    // Synthetic ID3DBlob vtable (slots 3/4 = GetBufferPointer/GetBufferSize).
    registry.register("d3d12_xs.dll", "D3D12Blob#method0", |call| {
        if call.r8 != 0 {
            write_u64(call.r8, 0);
        }
        0x8000_4002 // E_NOINTERFACE
    });
    registry.register("d3d12_xs.dll", "D3D12Blob#method1", |_| 1); // AddRef
    registry.register("d3d12_xs.dll", "D3D12Blob#method2", |_| 1); // Release
    registry.register("d3d12_xs.dll", "D3D12Blob#method3", |_| d3d12_blob_buffer());
    registry.register("d3d12_xs.dll", "D3D12Blob#method4", |_| 0x1000);
    for index in 5..8 {
        let name = format!("D3D12Blob#method{index}");
        registry.register("d3d12_xs.dll", &name, move |_| 0);
    }
    // Synthetic D3D12 device vtable. IUnknown slots behave like a minimal COM object; every
    // other method returns S_OK by default so bring-up can proceed until a native GPU host
    // surface replaces these stubs with real semantics.
    registry.register("d3d12_xs.dll", "D3D12Device#method0", |call| {
        if call.r8 != 0 {
            write_u64(call.r8, 0);
        }
        0x8000_4002 // E_NOINTERFACE
    });
    registry.register("d3d12_xs.dll", "D3D12Device#method1", |_| 1); // AddRef
    registry.register("d3d12_xs.dll", "D3D12Device#method2", |_| 1); // Release
    for index in 3..D3D12_DEVICE_SLOTS {
        let name = format!("D3D12Device#method{index}");
        registry.register("d3d12_xs.dll", &name, move |_| 0);
    }
    // Creation-style device methods observed during bring-up. Slot 48 takes `(desc, riid,
    // void** out)` with the out pointer in R9. Slot 36 (CreateFence-like) takes
    // `(initialValue, flags, riid, void** out)` with the out pointer as the fifth (stack) arg.
    registry.register("d3d12_xs.dll", "D3D12Device#method48", |call| {
        let out = call.r9;
        if out == 0 || !try_write_range(out, 8) {
            return 0x8000_4003; // E_POINTER
        }
        write_u64(out, new_d3d12_child());
        0
    });
    registry.register("d3d12_xs.dll", "D3D12Device#method36", |call| {
        // SAFETY: ABI-compliant callers pass the out pointer as the fifth (stack) argument.
        let out = unsafe { call.int_arg(4) };
        if out == 0 || !try_write_range(out, 8) {
            return 0x8000_4003; // E_POINTER
        }
        write_u64(out, new_d3d12_child());
        0
    });
    // Slot 9 (CreateCommandAllocator-like): `(type, riid, void** out)` with out in R9.
    registry.register("d3d12_xs.dll", "D3D12Device#method9", |call| {
        let out = call.r9;
        if out == 0 || !try_write_range(out, 8) {
            return 0x8000_4003; // E_POINTER
        }
        write_u64(out, new_d3d12_child());
        0
    });
    // Slot 73 (CreateCommittedResource-like): out pointer is the sixth (stack) argument.
    registry.register("d3d12_xs.dll", "D3D12Device#method73", |call| {
        // SAFETY: ABI-compliant callers pass the out pointer as the sixth (stack) argument.
        let out = unsafe { call.int_arg(5) };
        if out == 0 || !try_write_range(out, 8) {
            return 0x8000_4003; // E_POINTER
        }
        write_u64(out, new_d3d12_child());
        0
    });
    // Slot 15 reports the element stride of a resource category (the guest multiplies counts
    // by it to size unified-memory slices and uses it as pool node stride). When called with
    // an XMem sub-range base it also registers that base for the next slot-14 child, which the
    // guest expects child slot 9 to report back (Xbox unified memory: GPU VA == CPU VA).
    registry.register("d3d12_xs.dll", "D3D12Device#method15", |call| {
        if call.r8 != 0 && call.r9 != 0 {
            let inside = virtual_allocations().lock().map_or(false, |allocs| {
                allocs
                    .iter()
                    .any(|(&base, &len)| call.r8 >= base && call.r8 < base.saturating_add(len))
            });
            if inside {
                D3D12_PENDING_BASE.with(|pending| pending.set(call.r8));
            }
        }
        d3d12_type_stride(call.rdx)
    });
    // Slot 14 follows the same `(desc, riid, void** out)` creation shape as slots 9/48. The
    // descriptor at RDX is `{type, count, flag, 1}` and sizes the GPU VA range of the resource.
    registry.register("d3d12_xs.dll", "D3D12Device#method14", |call| {
        let out = call.r9;
        if out == 0 || !try_write_range(out, 8) {
            return 0x8000_4003; // E_POINTER
        }
        let kind = read_guest_u32(call.rdx).unwrap_or(0) as u64;
        let count = read_guest_u32(call.rdx.wrapping_add(4)).unwrap_or(1) as u64;
        let size = d3d12_type_stride(kind).saturating_mul(count.max(1));
        let explicit = D3D12_PENDING_BASE.with(|pending| pending.replace(0));
        let base = if explicit != 0 {
            explicit
        } else {
            allocate_d3d12_gpu_va(size)
        };
        let child = new_d3d12_child_kind(true);
        d3d12_child_gpu_vas()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .insert(child, base);
        write_u64(out, child);
        0
    });
    // Slot 20 is the guest's per-item slot allocation: the real XS side advances the
    // registered descriptor heap's used-bytes here, which the guest later budget-checks.
    registry.register("d3d12_xs.dll", "D3D12Device#method20", |call| {
        bump_guest_descriptor_heap(call.original_rsp);
        0
    });
    // Slot 25 is an allocation-info query: the guest reads a 16-byte struct from RCX and
    // checks `+8 == 0x1000` (alignment) and dword `+4 == 0`. Report a minimal 4K block.
    registry.register("d3d12_xs.dll", "D3D12Device#method25", |call| {
        if call.rcx == 0 || !try_write_range(call.rcx, 16) {
            return 0x8000_4003; // E_POINTER
        }
        write_u64(call.rcx, 0x1000);
        write_u64(call.rcx.wrapping_add(8), 0x1000);
        0
    });
    // Slot 108 is the texture-computer side's allocation-info query: same 16-byte
    // `{SizeInBytes, Alignment}` layout as slot 25 (out struct in RCX). The guest asserts
    // the high dword of SizeInBytes is zero and Alignment is 0x1000.
    registry.register("d3d12_xs.dll", "D3D12Device#method108", |call| {
        if call.rcx == 0 || !try_write_range(call.rcx, 16) {
            return 0x8000_4003; // E_POINTER
        }
        write_u64(call.rcx, 0x10_0000);
        write_u64(call.rcx.wrapping_add(8), 0x1000);
        0
    });
    // Slot 67 materializes the object cached at a map entry: `(this, entryValue, riid,
    // void** out)` with out in R9. The guest stores the result next to the cache entry and
    // dereferences it on later lookups, so it must be a real object.
    registry.register("d3d12_xs.dll", "D3D12Device#method67", |call| {
        let out = call.r9;
        if out == 0 || !try_write_range(out, 8) {
            return 0x8000_4003; // E_POINTER
        }
        write_u64(out, new_d3d12_child());
        0
    });
    // Slot 55 creates an interned object (pipeline state / cached resource): `(this, key,
    // count, descs, staticDesc, void** out)`. The out pointer is the sixth argument (stack
    // slot after the static descriptor). The guest stores the returned pointer in its
    // interning table and AddRefs it later.
    registry.register("d3d12_xs.dll", "D3D12Device#method55", |call| {
        // SAFETY: ABI-compliant callers pass the out pointer as the sixth (stack) argument
        // (index 5: entry_rsp + 0x30, after the fifth argument blob at entry_rsp + 0x28).
        let out = unsafe { call.int_arg(5) };
        if out == 0 || !try_write_range(out, 8) {
            return 0x8000_4003; // E_POINTER
        }
        write_u64(out, new_d3d12_child());
        0
    });
    // Slot 18 (GPU clock/timestamp query): writes a u64 value to the `out` pointer in RDX.
    registry.register("d3d12_xs.dll", "D3D12Device#method18", |call| {
        if call.rdx != 0 && try_write_range(call.rdx, 8) {
            write_u64(call.rdx, monotonic_counter());
        }
        0
    });
    // Slot 39 (CreateQueryHeap): `(desc, riid, void** out)` with out in R9.
    registry.register("d3d12_xs.dll", "D3D12Device#method39", |call| {
        let out = call.r9;
        if out == 0 || !try_write_range(out, 8) {
            return 0x8000_4003; // E_POINTER
        }
        write_u64(out, new_d3d12_child());
        0
    });
    // Slot 27 (CreateCommittedResource variant): out pointer is the eighth (stack) argument.
    registry.register("d3d12_xs.dll", "D3D12Device#method27", |call| {
        // SAFETY: ABI-compliant callers pass the out pointer as the eighth (stack) argument.
        let out = unsafe { call.int_arg(7) };
        if out == 0 || !try_write_range(out, 8) {
            return 0x8000_4003; // E_POINTER
        }
        write_u64(out, new_d3d12_child());
        0
    });
    // Slot 16 creates the factory sub-resource from serialized bytes: out pointer is the
    // sixth (stack) argument (`int_arg(5)`), after the IID stack argument.
    registry.register("d3d12_xs.dll", "D3D12Device#method16", |call| {
        // SAFETY: ABI-compliant callers pass the out pointer as the sixth (stack) argument.
        let out = unsafe { call.int_arg(5) };
        if out == 0 || !try_write_range(out, 8) {
            return 0x8000_4003; // E_POINTER
        }
        write_u64(out, new_d3d12_child());
        0
    });
    // Slot 8 follows the `(desc, riid, void** out)` creation shape as slots 9/48.
    registry.register("d3d12_xs.dll", "D3D12Device#method8", |call| {
        let out = call.r9;
        if out == 0 || !try_write_range(out, 8) {
            return 0x8000_4003; // E_POINTER
        }
        write_u64(out, new_d3d12_child());
        0
    });
    // Slot 74 takes `(allocationBase, pageCount, void** out)` with out in R9 (observed
    // wrapping a freshly mapped physical-page range before slot 8 is used the same way).
    registry.register("d3d12_xs.dll", "D3D12Device#method74", |call| {
        let out = call.r9;
        if out == 0 || !try_write_range(out, 8) {
            return 0x8000_4003; // E_POINTER
        }
        write_u64(out, new_d3d12_child());
        0
    });
    // Synthetic D3D12 child vtable: IUnknown slots plus S_OK defaults for bring-up.
    registry.register("d3d12_xs.dll", "D3D12Child#method0", |call| {
        if call.r8 != 0 {
            write_u64(call.r8, 0);
        }
        0x8000_4002 // E_NOINTERFACE
    });
    registry.register("d3d12_xs.dll", "D3D12Child#method1", |call| {
        d3d12_child_add_ref(call.rcx)
    }); // AddRef
    registry.register("d3d12_xs.dll", "D3D12Child#method2", |call| {
        d3d12_child_release(call.rcx)
    }); // Release
    for index in 3..D3D12_CHILD_SLOTS {
        let name = format!("D3D12Child#method{index}");
        registry.register("d3d12_xs.dll", &name, move |_| 0);
    }
    // DirectStorage status arrays (`IDStorageStatusArrayX`) and queues share the synthetic
    // child vtable: slot 3 is `IsComplete(index)` on the status array (bool) and
    // `EnqueueRequest` on the queue (void). Reporting "complete" satisfies the status poll
    // and is ignored by the enqueue. Without this the worker spins forever after Submit.
    registry.register("d3d12_xs.dll", "D3D12Child#method3", |_| 1);
    // Child slot 3 (`IsComplete` / `EnqueueRequest`), see comment below.
    registry.register("d3d12_xs.dll", "D3D12Child#method18", |call| {
        if call.rdx != 0 && try_write_range(call.rdx, 8) {
            write_u64(call.rdx, monotonic_counter() / 10);
        }
        0
    });
    // Child slot 9 (`GetGPUVirtualAddress`-like): resource children created via device slot 14
    // report the GPU VA assigned to them (the explicitly registered XMem base when the guest
    // supplied one, otherwise a fresh slice of the unified-memory reservation). Other children
    // are COM interfaces whose slot 9 result is HRESULT-checked as a signed 32-bit value, so
    // they must return a non-negative HRESULT (0).
    registry.register("d3d12_xs.dll", "D3D12Child#method9", |call| {
        if d3d12_child_has_gpu_va(call.rcx) {
            d3d12_child_gpu_vas()
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .get(&call.rcx)
                .copied()
                .unwrap_or(0)
        } else {
            0
        }
    });
    // XboxBvhBuilder constructor `(this, device, bool)`: install the synthetic vtable into
    // the caller-allocated object and return `this`, as an MSVC ctor does.
    registry.register(
        "XboxBvhBuilder.dll",
        "??0XboxBvhBuilder@@QEAA@PEAUID3D12Device11@@_N@Z",
        |call| {
            if call.rcx != 0 {
                write_u64(call.rcx, xbox_bvh_builder_vtable());
            }
            call.rcx
        },
    );
    registry.register("XboxBvhBuilder.dll", "XboxBvhBuilder#method0", |call| {
        if call.r8 != 0 {
            write_u64(call.r8, 0);
        }
        0x8000_4002 // E_NOINTERFACE
    });
    registry.register("XboxBvhBuilder.dll", "XboxBvhBuilder#method1", |_| 1); // AddRef
    registry.register("XboxBvhBuilder.dll", "XboxBvhBuilder#method2", |_| 1); // Release
    for index in 3..FAKE_COM_VTABLE_SLOTS {
        let name = format!("XboxBvhBuilder#method{index}");
        registry.register("XboxBvhBuilder.dll", &name, move |_| 0);
    }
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
    registry.register("xmem.dll", "XMemAllocatePhysicalPages", |call| {
        // `(flags, &countStruct, pfnBuffer)`: the caller stores the total page count in the
        // first qword of the struct and expects the buffer filled with that many physical
        // page addresses. Fill sequential fake pages and report success; the count qword
        // is left unchanged (callers verify it still matches their request).
        if call.rdx != 0 && call.r8 != 0 {
            // SAFETY: ABI-compliant callers pass a writable struct pointer whose first
            // qword is the requested page count; the count is capped before filling.
            let count = unsafe { (call.rdx as *const u64).read_unaligned() }.min(1_000_000);
            if !try_write_range(call.r8, count.saturating_mul(8)) {
                return 0;
            }
            for i in 0..count {
                write_u64(call.r8.wrapping_add(i * 8), 0x10_0000 + i * 0x1000);
            }
        }
        1
    });
    registry.register("xmem.dll", "XMemFreePhysicalPages", |_| 1);
    registry.register("xmem.dll", "XMemFreeDefault", |call| {
        if call.rcx != 0 { 1 } else { 0 }
    });
    registry.register("xmem.dll", "XMemMapPhysicalPages", |call| {
        // `(baseAddress, numberOfPages, physicalPagesArray)`: returns the mapped base
        // (callers test it for non-null). RDX is a count here, never an out-pointer.
        if call.rcx != 0 { call.rcx } else { 1 }
    });
    registry.register("xmem.dll", "XMemMapPhysicalPagesScatter", |_| 1);
    registry.register("xg_xs.dll", "XGSuggestSwizzleMode", |call| {
        // `(desc, flags, *outMode, ...)`: report the standard swizzle mode (0).
        if call.r8 != 0 && try_write_range(call.r8, 4) {
            // SAFETY: validated a writable 4-byte span at the caller-supplied out pointer.
            unsafe { (call.r8 as *mut u32).write_unaligned(0) };
        }
        0
    });
    registry.register("xg_xs.dll", "XGCreateTextureComputer", |call| {
        // `(desc, void** out, nativePtr, desc2)`: the out pointer is the second argument;
        // the guest immediately calls vtable slot 8 on the returned object.
        let out = call.rdx;
        if out == 0 || !try_write_range(out, 8) {
            return 0x8000_4003; // E_POINTER
        }
        write_u64(out, new_d3d12_child());
        0
    });
    registry.register("xmem.dll", "XMemTransferMemory", |_| 1);
    registry.register("xmem.dll", "XMemGetWorkingSetStatistics", |call| {
        if call.rdx != 0 {
            // Fill a plausible two-qword working-set statistics block.
            write_u64(call.rdx, 0);
            write_u64(call.rdx.wrapping_add(8), 0);
        }
        1
    });
    registry.register("xmem.dll", "XMemIsToolsMemAvailable", |_| 0);
    for module in ["api-ms-win-core-processthreads-l1-1-0.dll", "kernel32.dll"] {
        registry.register(module, "CreateThread", |call| {
            let start = call.r8;
            let parameter = call.r9;
            let stack_size = call.rdx;
            // SAFETY: ABI-compliant callers supply the fifth and sixth stack slots for
            // dwCreationFlags and lpThreadId.
            let (creation_flags, thread_id_out) = unsafe { (call.int_arg(4), call.int_arg(5)) };
            if start == 0 {
                LAST_ERROR.store(87, Ordering::Relaxed); // ERROR_INVALID_PARAMETER
                return 0;
            }
            let thread_id = next_thread_id();
            match create_guest_thread(start, parameter, stack_size, creation_flags, thread_id) {
                Some(object) => {
                    let handle = next_handle();
                    if let Ok(mut table) = thread_table().lock() {
                        table.insert(handle, object);
                    }
                    if thread_id_out != 0 {
                        // SAFETY: optional lpThreadId out-pointer is writable when non-null.
                        unsafe { (thread_id_out as *mut u32).write_unaligned(thread_id) };
                    }
                    LAST_ERROR.store(0, Ordering::Relaxed);
                    handle
                }
                None => {
                    LAST_ERROR.store(8, Ordering::Relaxed); // ERROR_NOT_ENOUGH_MEMORY
                    0
                }
            }
        });
        registry.register(module, "GetCurrentThread", |_| u64::MAX - 1);
        registry.register(module, "GetExitCodeThread", |call| {
            if let Some(object) = lookup_thread(call.rcx) {
                if call.rdx != 0 {
                    // SAFETY: caller supplies a writable DWORD out-pointer.
                    unsafe {
                        (call.rdx as *mut u32).write_unaligned(object.exit_code());
                    }
                }
                1
            } else {
                LAST_ERROR.store(6, Ordering::Relaxed); // ERROR_INVALID_HANDLE
                0
            }
        });
        registry.register(module, "ResumeThread", |call| {
            lookup_thread(call.rcx).map_or(u64::from(u32::MAX), |object| u64::from(object.resume()))
        });
        registry.register(module, "SuspendThread", |call| {
            lookup_thread(call.rcx).map_or(u64::from(u32::MAX), |_| 0)
        });
        registry.register(module, "TerminateThread", |call| {
            if let Some(object) = lookup_thread(call.rcx) {
                object.finish(call.rdx as u32);
                1
            } else {
                LAST_ERROR.store(6, Ordering::Relaxed);
                0
            }
        });
        registry.register(module, "SetThreadPriority", |call| {
            u64::from(lookup_thread(call.rcx).is_some())
        });
        registry.register(module, "GetThreadPriority", |call| {
            if lookup_thread(call.rcx).is_some() {
                0 // THREAD_PRIORITY_NORMAL
            } else {
                0x7fff_ffff // THREAD_PRIORITY_ERROR_RETURN
            }
        });
        registry.register(module, "SwitchToThread", |_| 0);
    }
    for module in [
        "ext-ms-win-rtcore-ntuser-window-ansi-l1-1-0.dll",
        "ext-ms-win-rtcore-ntuser-window-l1-1-0.dll",
        "user32.dll",
    ] {
        registry.register(module, "RegisterClassExA", |_| 0xc001);
        registry.register(module, "RegisterClassExW", |_| 0xc001);
        registry.register(module, "RegisterClassA", |_| 0xc001);
        registry.register(module, "RegisterClassW", |_| 0xc001);
        registry.register(module, "UnregisterClassA", |_| 1);
        registry.register(module, "UnregisterClassW", |_| 1);
        registry.register(module, "CreateWindowExA", |_| 0x1001);
        registry.register(module, "CreateWindowExW", |_| 0x1001);
        registry.register(module, "DestroyWindow", |_| 1);
        registry.register(module, "ShowWindow", |_| 1);
        registry.register(module, "UpdateWindow", |_| 1);
        registry.register(module, "IsWindow", |_| 1);
        registry.register(module, "DefWindowProcA", |_| 0);
        registry.register(module, "DefWindowProcW", |_| 0);
        registry.register(module, "SendMessageA", |_| 0);
        registry.register(module, "SendMessageW", |_| 0);
        registry.register(module, "PostMessageA", |_| 1);
        registry.register(module, "PostMessageW", |_| 1);
        registry.register(module, "PostQuitMessage", |_| 0);
        registry.register(module, "TranslateMessage", |_| 1);
        registry.register(module, "DispatchMessageA", |_| 0);
        registry.register(module, "DispatchMessageW", |_| 0);
        registry.register(module, "PeekMessageA", |_| 0);
        registry.register(module, "PeekMessageW", |_| 0);
    }
    register_crt_memory(registry, "VCRUNTIME140.dll");
    register_crt_memory(registry, "api-ms-win-crt-string-l1-1-0.dll");
    register_crt_memory(registry, "api-ms-win-crt-stdio-l1-1-0.dll");
}
