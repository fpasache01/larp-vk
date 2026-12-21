//! Native Linux runtime foundations: PE64 image loading, Windows x64 ABI bridging, and
//! the host-call dispatch boundary used by HLE modules.

#![cfg_attr(not(target_os = "linux"), allow(dead_code))]

pub mod hle_core;
pub mod host;
pub mod loader;
pub mod pe;
pub mod teb;
pub mod tls;
pub mod win64;

pub use host::{Handler, HostCall, HostCallRecord, HostContext, HostRegistry};
pub use loader::{LoadOptions, LoadedImage, RelocationReport, ResolvedImport};
pub use pe::{
    DataDirectory, ImportedFunction, PeImage, PeInfo, Relocation, RelocationKind, Section, TlsInfo,
};
pub use tls::TlsReport;
