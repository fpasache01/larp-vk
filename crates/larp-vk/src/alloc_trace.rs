//! Lightweight allocation counters by site for leak/perf debugging.

use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};

#[derive(Clone, Copy, Debug)]
#[repr(usize)]
pub enum Site {
    ShaderModule,
    PipelineLayout,
    Pipeline,
    CommandPool,
    CommandBuffer,
    DescriptorSet,
    DescriptorPool,
    Buffer,
    Image,
    DeviceMemory,
    Fence,
    Semaphore,
    Count,
}

const N: usize = Site::Count as usize;

static LIVE: [AtomicI64; N] = [const { AtomicI64::new(0) }; N];
static TOTAL: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];
static BYTES_LIVE: [AtomicI64; N] = [const { AtomicI64::new(0) }; N];

fn idx(site: Site) -> usize {
    site as usize
}

pub fn record_alloc(site: Site, bytes: u64) {
    let i = idx(site);
    LIVE[i].fetch_add(1, Ordering::Relaxed);
    TOTAL[i].fetch_add(1, Ordering::Relaxed);
    if bytes != 0 {
        BYTES_LIVE[i].fetch_add(bytes as i64, Ordering::Relaxed);
    }
}

pub fn record_free(site: Site, bytes: u64) {
    let i = idx(site);
    LIVE[i].fetch_sub(1, Ordering::Relaxed);
    if bytes != 0 {
        BYTES_LIVE[i].fetch_sub(bytes as i64, Ordering::Relaxed);
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct SiteStats {
    pub live: i64,
    pub total: u64,
    pub bytes_live: i64,
}

pub fn stats(site: Site) -> SiteStats {
    let i = idx(site);
    SiteStats {
        live: LIVE[i].load(Ordering::Relaxed),
        total: TOTAL[i].load(Ordering::Relaxed),
        bytes_live: BYTES_LIVE[i].load(Ordering::Relaxed),
    }
}

pub fn dump() -> String {
    let names = [
        "ShaderModule",
        "PipelineLayout",
        "Pipeline",
        "CommandPool",
        "CommandBuffer",
        "DescriptorSet",
        "DescriptorPool",
        "Buffer",
        "Image",
        "DeviceMemory",
        "Fence",
        "Semaphore",
    ];
    let mut out = String::from("alloc_trace:\n");
    for (i, name) in names.iter().enumerate() {
        let live = LIVE[i].load(Ordering::Relaxed);
        let total = TOTAL[i].load(Ordering::Relaxed);
        let bytes = BYTES_LIVE[i].load(Ordering::Relaxed);
        out.push_str(&format!(
            "  {name}: live={live} total={total} bytes_live={bytes}\n"
        ));
    }
    out
}
