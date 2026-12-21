# Architecture and migration notes

## Goal

Move a D3D12-based Linux compatibility stack to a native Vulkan backend while keeping the existing working translation/fallback path intact until the native path is ready.

```text
before:  application → compatibility layer (Wine/Proton + D3D12 translation)
after:   application → Linux PE/HLE runtime → native Vulkan backend
```

The native path is intended to remove D3D12, vkd3d-proton, and Wine/Proton from the runtime path, not merely replace one shader translator with another.

## Design principles

1. **Backend-neutral seam.** GPU operations sit behind a seam so the runtime/HLE layer does not depend on Vulkan-specific details at every call site.
2. **Validation-first bring-up.** Every new GPU feature has a focused test that runs on both AMD RADV and NVIDIA Vulkan.
3. **Traceable frames.** The `LVKT` trace format makes captured or synthetic frames replayable offline and comparable byte-for-byte across vendors.
4. **No assets in source control.** Proprietary binaries, shaders, textures, captures, saves, and derived oracle pixels stay outside the repository.
5. **Incremental migration.** Phases are validated independently before the next runtime layer is replaced.

## Implemented layers

### Device and feature discovery

`larp-vk` enumerates Vulkan instances/physical devices, reports heaps/memory types and tracked extensions, and selects GPUs by role (`amd`, `nvidia`, `cpu`, substring, or index). The headless device path enables only features present on the physical device and exposes a stable feature fingerprint for shader cache keys.

### Resources and synchronization

The allocator separates device-local, staging, and readback memory classes and tracks per-heap allocation totals. Image helpers create views, copy buffers/images, and calculate format sizes. `barrier.rs` maps D3D12 resource states onto Vulkan image layouts and stage/access masks using `synchronization2` barriers and a per-subresource layout tracker.

### Shader bridge

Cached shader entries are scanned for raw DXBC/DXIL containers. The external `dxil-spirv` compiler translates them to SPIR-V, optionally in bindless layout mode. Results are validated with `spirv-val`, cached by BLAKE3 of source + translation options + device feature fingerprint, and reflected to discover descriptor bindings, runtime arrays, and push constants.

### Bindless descriptor model

`dxil-spirv --bindless` output uses runtime descriptor arrays grouped by resource class. `BindlessHeap` maps those into six descriptor sets:

| Set | Resource class |
|---:|---|
| 0 | Sampled images |
| 1 | Uniform texel buffers |
| 2 | Samplers |
| 3 | Storage images |
| 4 | Storage texel buffers |
| 5 | Uniform buffers / CBV heap |

The included `tools/dxil-spirv-bindless-global-heap.patch` updates global-heap resources (`ResourceDescriptorHeap[]`) to follow the same type-separated layout.

### Pipelines and replay

`PipelineCache` creates compute, raster, and task/mesh pipelines with BLAKE3 keys and tracks cache hits. Driver-owned pipeline cache blobs can be loaded at startup and saved atomically at shutdown via `load_from_file`/`save_to_file`, avoiding first-frame pipeline compilation on warm starts. `LVKT` v2 serializes embedded SPIR-V, push constants, draw/dispatch arguments, optional texture data, and pipeline kind. `vkreplay` runs these traces headlessly and can compare the RGBA output against a reference with a configurable tolerance.

Release builds use whole-program LTO with a single codegen unit, matching the optimization profile used by performance-tuned D3D12-to-Vulkan compatibility layers.

### Linux PE/HLE runtime (Phase 5 foundation)

`larp-runtime` is a separate, platform-neutral host runtime crate for x86-64 Linux. It is the first part of the path that replaces Wine/Proton and the D3D12 translation layer:

| Module | Responsibility |
|---|---|
| `pe.rs` | Bounds-checked PE32+ parser: headers, sections, import descriptors, base relocations, TLS directory, exception runtime-function count |
| `loader.rs` | Anonymous `mmap` at the preferred (or forced) base, section copy/protection, `DIR64`/`HIGHLOW` relocation, per-import RWX→RX thunk stubs, IAT patching |
| `win64.rs` | Hand-written x86-64 trampolines bridging the Windows x64 ABI (RCX/RDX/R8/R9, shadow space, floating-point returns via XMM0, callee-saved RDI/RSI/XMM6–15, MXCSR) to the System V ABI used by Rust host handlers; entry/callback argument bridges and lazily allocated dynamic import thunks |
| `tls.rs` | PE TLS initialization: raw template copy, zero-fill, per-module index/TEB pointer array, `DLL_PROCESS_ATTACH` callback execution, and independent TLS blocks for spawned guest threads |
| `teb.rs` | Minimal synthetic Windows x64 TEB helpers for native guest threads (`GS` base installation, self/PEB/client-id fields, current-thread queries) |
| `host.rs` | Case-insensitive module/function host registry, fallback handler, per-call observer, bounded call-record log, and dynamic export resolution to callable Win64 thunks |
| `hle_core.rs` | Core/CRT HLE services: `mmap`-backed virtual memory, guarded guest-pointer writes (loader-registered image writable runs plus a generation-cached `/proc/self/maps` snapshot, so writes into read-only image sections fail cleanly instead of faulting the host), module/loader registry, clocks/QPC, process/thread IDs, last-error, native guest threads with per-thread TEB/TLS, event/semaphore/mutex/condition-variable/critical-section/SRW synchronization, overlapped file I/O rooted at the configurable filesystem root, `_initterm`/`_initterm_e`, argc/argv, memory/string/convert/utility/heap/ctype/math/time/stdio-format-scan helpers, and an extensible synthetic COM interface factory |

Binaries: `pecheck` produces an offline image inventory (and can map/relocate without executing the entry point); `perun` runs the entry point inside a forked child with a timeout, installs a fake TEB/PEB and TLS, logs host-service calls through the real generated thunks, and dumps crash/register/stack context.

Verified so far on synthetic PE fixtures (parse/rejection, registered and unresolved import calls, forced-base `DIR64` relocation, callee-saved register preservation across a host call, floating-point return delivery through XMM0, TLS template/zero-fill/callback setup) and against a local application image: the probe initializes TLS, completes CRT startup, resolves runtime modules and delayed exports, spawns native guest threads with per-thread TEB/TLS, services semaphore/condition-variable/critical-section synchronization, opens and parses archive-backed data through positioned/overlapped reads, runs CRT string/convert/utility/math/heap services, and proceeds through synthetic graphics bring-up: device creation (`D3D12XboxCreateDevice`) with wide synthetic device/child vtables, queue/fence/allocator/query/resource-style creation out-parameters, `XMem` virtual/physical page allocation and mapping, sub-range carving of reservations, allocation-info queries, and heap-bump accounting for guest descriptor pools. The probe currently stops inside a guest resource-factory lookup that returns null for its first key. A native D3D12-to-Vulkan host surface, SEH/unwind, full window/input/audio modules, real TEB/PEB loader structures, and broader HLE modules are still outstanding.

## Hardening and test matrix

Tests cover both available Vulkan devices and skip a vendor cleanly when it is absent:

- Phase 2: format table and GPU round trips (BC1/BC4/BC5/BC7, depth formats), memory budgets, compute storage-image readback
- Phase 3: representative cached-shader translation and reflection, exact known-pattern rendering
- Phase 4: bindless descriptors, push constants, pipeline cache, dynamic UBO offsets, indirect dispatch, texel-buffer sets 1/4, task/mesh pipeline rendering, direct/indirect/mesh `LVKT` replay
- Phase 5: PE32+ parse/rejection, Win64→SysV import bridging and callee-saved preservation, floating-point return delivery through XMM0, unresolved-import fallback logging, forced-base relocation execution, TLS initialization/callback execution, optional local-image inventory/mapping test

The cross-vendor replay checks assert byte-identical output between AMD RADV and NVIDIA where both are present.

## Next phase

Phase 5 is the runtime integration layer:

1. Backend-neutral GPU host seam sitting above `larp-vk`
2. Linux PE loader/ABI/TEB/SEH and HLE module integration
   - done: PE32+ parsing, Linux mapping/relocations, Win64 ABI thunks, host registry, TLS initialization, dynamic export thunks, module loader registry, native guest threads with per-thread TEB/TLS, synchronization primitives, overlapped filesystem HLE, core/CRT startup and math/string/convert/utility/heap services, forked entry probe
   - next: native D3D12-compatible host surface above the backend-neutral GPU seam, Windows SEH/unwind handling, full TEB/PEB loader structures, and HLE modules covering remaining window, input, audio, networking, and runtime modules
3. Full application command-stream capture into `LVKT` (or a capture adapter) for multi-pass validation
4. Native Linux frame loop, presentation, input, and audio host interfaces
5. Remove the compatibility-layer fallback from the default path once native parity is validated

## Hardware notes

- **AMD Radeon 780M (RADV PHOENIX):** integrated GPU with shared system memory; Vulkan reports a large device-local budget and host-visible device-local types. The native tests use the same code path as discrete GPUs, with memory budgets treated as shared capacity.
- **NVIDIA GeForce RTX 4050 Laptop GPU (6 GB):** discrete GPU with 6 GB local memory; the reference compatibility profile needs conservative VRAM settings, while the native Vulkan tests run validation and replay cleanly on both cards.
