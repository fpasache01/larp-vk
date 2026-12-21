//! Host-call registry and dispatch state for imports resolved by the Linux loader.

use crate::win64::{WinCallFrame, spawn_dynamic_thunk};
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

/// Registered implementation of a host function. Inputs use the Windows x64 ABI layout and the
/// return value is placed in `RAX`.
pub type Handler = Arc<dyn Fn(&HostCall) -> u64 + Send + Sync>;
/// Optional observer invoked after every host call (handled or fallback).
pub type CallObserver = Arc<dyn Fn(&HostCall, bool, u64) + Send + Sync>;

/// Current guest thread id: the TEB client-id thread field when a TEB is installed on this
/// thread, falling back to the OS thread id on plain host threads.
fn current_tid() -> u32 {
    crate::teb::current_thread_id().unwrap_or_else(|| {
        // SAFETY: SYS_gettid has no preconditions.
        let tid = unsafe { libc::syscall(libc::SYS_gettid) };
        if tid > 0 { tid as u32 } else { 0 }
    })
}

/// Snapshot of one Windows x64 call into a host thunk.
#[derive(Debug, Clone)]
pub struct HostCall {
    pub thunk_index: u32,
    /// Guest thread id of the calling thread, captured at call entry.
    pub tid: u32,
    /// Import key (`module!function`) supplied by the dispatch table.
    pub key: String,
    pub rcx: u64,
    pub rdx: u64,
    pub r8: u64,
    pub r9: u64,
    /// Raw bytes of XMM0..XMM3 as saved at thunk entry.
    pub xmm: [[u8; 16]; 4],
    /// Stack pointer at the callee entry, pointing at the return address.
    pub original_rsp: u64,
}

impl HostCall {
    pub fn from_frame(thunk_index: u32, frame: &WinCallFrame) -> Self {
        Self {
            thunk_index,
            tid: current_tid(),
            key: String::new(),
            rcx: frame.rcx,
            rdx: frame.rdx,
            r8: frame.r8,
            r9: frame.r9,
            xmm: [frame.xmm0, frame.xmm1, frame.xmm2, frame.xmm3],
            original_rsp: frame.original_rsp,
        }
    }

    /// Integer argument `index` using the Windows x64 convention: RCX, RDX, R8, R9, then
    /// consecutive 8-byte stack slots starting at `[entry_rsp + 0x28]`.
    ///
    /// # Safety
    /// For `index >= 4`, the caller must have supplied those stack arguments on the original
    /// call frame, exactly as an ABI-compliant callee would assume.
    pub unsafe fn int_arg(&self, index: usize) -> u64 {
        match index {
            0 => self.rcx,
            1 => self.rdx,
            2 => self.r8,
            3 => self.r9,
            n => {
                let slot = self.original_rsp + 0x28 + ((n - 4) as u64) * 8;
                // SAFETY: caller guarantees a valid stack slot for the supplied argument index.
                unsafe { std::ptr::read_unaligned(slot as *const u64) }
            }
        }
    }

    pub fn int_args4(&self) -> [u64; 4] {
        [self.rcx, self.rdx, self.r8, self.r9]
    }

    /// First four floating-point arguments (XMM0..XMM3) interpreted as `f32`.
    pub fn float_args4(&self) -> [f32; 4] {
        let mut values = [0.0f32; 4];
        for (index, slot) in self.xmm.iter().enumerate() {
            values[index] = f32::from_le_bytes([slot[0], slot[1], slot[2], slot[3]]);
        }
        values
    }

    /// First four floating-point arguments (XMM0..XMM3) interpreted as `f64`.
    pub fn double_args4(&self) -> [f64; 4] {
        let mut values = [0.0f64; 4];
        for (index, slot) in self.xmm.iter().enumerate() {
            let mut bytes = [0u8; 8];
            bytes.copy_from_slice(&slot[..8]);
            values[index] = f64::from_le_bytes(bytes);
        }
        values
    }
}

#[derive(Debug, Clone)]
pub struct HostCallRecord {
    pub thunk_index: u32,
    pub key: String,
    /// Guest thread id captured at dispatch time.
    pub tid: u32,
    pub args: [u64; 4],
    pub registered: bool,
    pub returned: u64,
}

struct HostSlot {
    key: String,
    handler: Option<Handler>,
}

/// Dispatch table and call recorder installed as the active host for the loaded image.
pub struct HostContext {
    slots: RwLock<Vec<HostSlot>>,
    records: Mutex<Vec<HostCallRecord>>,
    total_calls: AtomicU64,
    max_records: usize,
    observer: Option<CallObserver>,
    registry: HostRegistry,
    /// Resolved `module!function` name to the lazily allocated thunk address.
    dynamic_exports: Mutex<HashMap<String, u64>>,
}

impl HostContext {
    fn new(
        slots: Vec<HostSlot>,
        max_records: usize,
        observer: Option<CallObserver>,
        registry: HostRegistry,
    ) -> Self {
        Self {
            slots: RwLock::new(slots),
            records: Mutex::new(Vec::new()),
            total_calls: AtomicU64::new(0),
            max_records,
            observer,
            registry,
            dynamic_exports: Mutex::new(HashMap::new()),
        }
    }

    pub fn slot_count(&self) -> usize {
        self.slots
            .read()
            .map(|slots| slots.len())
            .unwrap_or_default()
    }

    pub fn total_calls(&self) -> u64 {
        self.total_calls.load(Ordering::Relaxed)
    }

    pub fn records(&self) -> Vec<HostCallRecord> {
        self.records.lock().map(|r| r.clone()).unwrap_or_default()
    }

    fn dispatch(&self, call: &HostCall) -> u64 {
        // Clone the slot handler and release the lock before invoking it: handlers such as
        // GetProcAddress may re-enter the context to register dynamic exports.
        let (key, handler) = self
            .slots
            .read()
            .ok()
            .and_then(|slots| {
                slots
                    .get(call.thunk_index as usize)
                    .map(|slot| (slot.key.clone(), slot.handler.clone()))
            })
            .unwrap_or_else(|| ("<invalid>".into(), None));
        let registered = handler.is_some();
        // Capture thread attribution at dispatch time so the handler, observer, and record all
        // agree on the dispatching guest thread even if the call was constructed elsewhere.
        let tid = current_tid();
        let mut contextual = call.clone();
        contextual.key = key.clone();
        contextual.tid = tid;
        let result = match handler {
            Some(handler) => handler(&contextual),
            None => 0,
        };
        if let Some(observer) = &self.observer {
            observer(&contextual, registered, result);
        }
        self.total_calls.fetch_add(1, Ordering::Relaxed);
        if let Ok(mut records) = self.records.lock() {
            if records.len() < self.max_records {
                records.push(HostCallRecord {
                    thunk_index: call.thunk_index,
                    key,
                    tid,
                    args: call.int_args4(),
                    registered,
                    returned: result,
                });
            }
        }
        result
    }

    /// Resolve a dynamically looked-up export to a Win64 thunk. Returns `None` when the
    /// registry has no handler for `module!function` or the thunk could not be allocated.
    fn resolve_export(&self, module: &str, function: &str) -> Option<u64> {
        let handler = self.registry.lookup(module, function)?;
        let cache_key = HostRegistry::key(module, function);
        let mut dynamic = self.dynamic_exports.lock().ok()?;
        if let Some(&thunk) = dynamic.get(&cache_key) {
            return Some(thunk);
        }
        let mut slots = self.slots.write().ok()?;
        let index = u32::try_from(slots.len()).ok()?;
        let key = format!("{module}!{function}");
        slots.push(HostSlot {
            key,
            handler: Some(handler),
        });
        drop(slots);
        match spawn_dynamic_thunk(index) {
            Some(thunk) => {
                dynamic.insert(cache_key, thunk);
                Some(thunk)
            }
            None => {
                if let Ok(mut slots) = self.slots.write() {
                    // Only roll back if this call appended the last slot.
                    if slots.len() == index as usize + 1 {
                        slots.pop();
                    }
                }
                None
            }
        }
    }
}

/// Case-insensitive module / exact function registry supplied by HLE modules.
#[derive(Clone, Default)]
pub struct HostRegistry {
    handlers: HashMap<String, Handler>,
    fallback: Option<Handler>,
    pub(crate) observer: Option<CallObserver>,
}

impl HostRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    fn key(module: &str, function: &str) -> String {
        format!("{}!{function}", module.to_ascii_lowercase())
    }

    pub fn register<F>(&mut self, module: &str, function: &str, handler: F) -> Option<Handler>
    where
        F: Fn(&HostCall) -> u64 + Send + Sync + 'static,
    {
        self.handlers
            .insert(Self::key(module, function), Arc::new(handler))
    }

    pub fn register_ordinal<F>(&mut self, module: &str, ordinal: u16, handler: F) -> Option<Handler>
    where
        F: Fn(&HostCall) -> u64 + Send + Sync + 'static,
    {
        self.handlers
            .insert(Self::key(module, &format!("#{ordinal}")), Arc::new(handler))
    }

    /// Handler used for imports without a specific registration.
    pub fn set_fallback<F>(&mut self, handler: F)
    where
        F: Fn(&HostCall) -> u64 + Send + Sync + 'static,
    {
        self.fallback = Some(Arc::new(handler));
    }

    /// Observe every dispatched host call after it returns.
    pub fn set_observer<F>(&mut self, observer: F)
    where
        F: Fn(&HostCall, bool, u64) + Send + Sync + 'static,
    {
        self.observer = Some(Arc::new(observer));
    }

    fn lookup(&self, module: &str, function: &str) -> Option<Handler> {
        self.handlers.get(&Self::key(module, function)).cloned()
    }
}

pub(crate) fn build_context(
    imports: impl IntoIterator<Item = (String, Option<Handler>)>,
    max_records: usize,
    registry: HostRegistry,
) -> Arc<HostContext> {
    let slots = imports
        .into_iter()
        .map(|(key, handler)| HostSlot { key, handler })
        .collect();
    let observer = registry.observer.clone();
    Arc::new(HostContext::new(slots, max_records, observer, registry))
}

impl HostRegistry {
    pub(crate) fn handler_for(
        &self,
        module: &str,
        name: Option<&str>,
        ordinal: Option<u16>,
    ) -> Option<Handler> {
        let specific = match (name, ordinal) {
            (Some(name), _) => self.lookup(module, name),
            (None, Some(ordinal)) => self.lookup(module, &format!("#{ordinal}")),
            _ => None,
        };
        specific.or_else(|| self.fallback.clone())
    }
}

static ACTIVE: OnceLock<Mutex<Option<Arc<HostContext>>>> = OnceLock::new();

fn active_slot() -> &'static Mutex<Option<Arc<HostContext>>> {
    ACTIVE.get_or_init(|| Mutex::new(None))
}

pub(crate) fn set_active(context: Arc<HostContext>) {
    if let Ok(mut active) = active_slot().lock() {
        *active = Some(context);
    }
}

pub(crate) fn clear_active(context: &Arc<HostContext>) {
    if let Ok(mut active) = active_slot().lock() {
        if active
            .as_ref()
            .is_some_and(|current| Arc::ptr_eq(current, context))
        {
            *active = None;
        }
    }
}

pub(crate) fn dispatch_active(call: &HostCall) -> u64 {
    let context = active_slot().lock().ok().and_then(|active| active.clone());
    context.map(|context| context.dispatch(call)).unwrap_or(0)
}

/// Resolve an export looked up at runtime (for example by `GetProcAddress`) to a callable
/// Win64 thunk bound to the active loaded-image context.
pub(crate) fn resolve_dynamic_export(module: &str, function: &str) -> Option<u64> {
    let context = active_slot()
        .lock()
        .ok()
        .and_then(|active| active.clone())?;
    context.resolve_export(module, function)
}
