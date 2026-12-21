# larp-vk

Application-agnostic Vulkan backend foundations for migrating a D3D12 compatibility layer to a **native Linux Vulkan path**.

The long-term target is:

```text
application x86-64 / PE image
        ↓
Linux PE/HLE runtime
        ↓
native Vulkan backend
```

with **no Proton, Wine, vkd3d-proton, or D3D12 translation layer** in the target runtime path. The working compatibility-layer setup remains available as a reference/fallback while the native backend is brought up.

No proprietary binaries, shaders, textures, saves, captures, or derived assets are included in this repository. The shader tests use synthetic fixtures or a user-supplied local cache.

## Highlights

- Native Vulkan 1.3 device layer for **AMD RADV** and **NVIDIA proprietary Vulkan**
- Resource allocator, subresource layout tracking, `synchronization2` barriers, and D3D12/DXGI format mapping
- DXIL/DXBC → SPIR-V shader bridge with BLAKE3 content-addressed cache, SPIR-V validation, reflection, and bindless layout support
- Type-separated bindless descriptor heap (sets 0–5), push constants, dynamic offsets, indirect dispatch, and persisted driver pipeline cache
- Task/mesh pipeline support and an `LVKT` v2 frame/command trace format with offline Vulkan replay
- Exact cross-GPU replay verification: identical output on AMD RADV and NVIDIA Vulkan
- Phase 5 runtime foundation (`larp-runtime`): bounds-checked PE32+ parser, Linux `mmap` loader with DIR64 relocations, per-import Win64 ABI thunks (integer and floating-point returns), dynamic `GetProcAddress` export thunks, TLS template/initialization and callbacks, per-thread TEB/TLS for native guest threads, real synchronization primitives (events, semaphores, mutexes, condition variables, critical sections, SRW locks), an overlapped-capable filesystem HLE rooted at a configurable filesystem root, core/CRT startup services, forked timeout-guarded entry probing, and synthetic D3D12/XMem device bring-up (wide synthetic device/child vtables, physical-page allocation, reservation carving, allocation-info queries)

## Tested GPUs

| GPU | Driver / backend | Vulkan | Memory tested |
|---|---|---|---|
| **AMD Radeon 780M Graphics (RADV PHOENIX)** | Mesa RADV 26.2.3 | 1.4.354 | shared-memory iGPU, ~10.8 GiB reported |
| **NVIDIA GeForce RTX 4050 Laptop GPU** | NVIDIA 595.104.02 | 1.4.329 | 6 GB discrete |

Other Vulkan 1.3 devices with mesh shaders, descriptor indexing, buffer device address, and synchronization2 are supported by the same code paths.

## FPS benchmarks

These measurements are from the **compatibility-layer reference path** before the native Vulkan runtime is complete. They establish the performance baseline and show how the target hardware behaves; native-backend FPS will be added as Phase 5 integration progresses.

### AMD Radeon 780M (RADV PHOENIX)

All rows at native display output with borderless fullscreen, reduced detail/shadow settings, and 60 fps target. Memory use stayed around **3.5–4.2 GB of an 8.64 GB card budget** with no memory-pressure trims.

| Output resolution | Upscaler mode | Internal render | FPS (in world) |
|---|---|---|---:|
| 1280×720 | FSR Ultra Performance | 432×240 | **43.9–45.4 fps** |
| 1600×900 (normalized 1600×896) | FSR Ultra Performance | 528×304 | **43.5–44.2 fps** |
| 1920×1080 | FSR Ultra Performance | 640×368 | **35.8–39.8 fps** |
| 1920×1080 | FSR Performance | 960×544 | **28.4–34.7 fps** |
| 1920×1080 | FSR Balanced | 1120×624 | **25.7–30.5 fps** (~29 fps steady) |

The 780M profile was also tested as a lower-VRAM alternative to the RTX 4050: it entered the world in ~28–30 s and showed no device-removed crashes or GPU failures in testing.

### NVIDIA GeForce RTX 4050 Laptop GPU (6 GB)

RT-enabled capped-VRAM reference profile at 1280×720, DLSS Upscaling, textures two levels down:

| Output resolution | Upscaler mode | FPS (in world) |
|---|---|---:|
| 1280×720 | DLSS Performance | **20.4 fps median** (120 s sample) |
| 1280×720 | DLSS Ultra Performance | **29.5 fps median** (90 s sample) |

Frame generation at 2× with a 70% VRAM cap was tested and rejected on the 6 GB card because of out-of-VRAM warnings; the stable profile leaves frame generation off. The RTX 4050 profile used smaller RT position pools, root-signature sharing, and memory-pressure cleanup to avoid device removal.

### Native Vulkan backend validation

The native crate is not yet running the full application frame loop; Phase 4 validates real shader translation, pipelines, descriptors, and offline replay:

- 120/120 representative cached shaders translated, validated with `spirv-val`, reflected, and accepted by both GPUs
- 500/500 batch shader translations validated; second pass served 500/500 from the SPIR-V cache
- 6/6 real compute pipelines compiled on both GPUs with zero validation errors
- Captured 640×360 frame replayed through the native Vulkan path on both GPUs:
  - **NVIDIA:** differing channels = 0, max diff = 0
  - **AMD RADV:** differing channels = 0, max diff = 0
  - **0 Khronos validation errors**

Captured application pixels and derived oracle files were kept local and are not part of this repository.

## Architecture

The `larp-vk` crate is split into focused modules:

| Module | Responsibility |
|---|---|
| `lib.rs` | Vulkan instance/device enumeration, feature reporting, GPU selection |
| `device.rs` | Headless Vulkan 1.3 device, queues, memory budget, feature profile, command helpers |
| `resources.rs` | GPU allocator, buffers/images, staging/readback, buffer/image copies |
| `format.rs` | D3D12/DXGI → Vulkan format mapping, block sizes, copy sizing |
| `barrier.rs` | Subresource layout tracker, `synchronization2` image/buffer barriers, D3D12 state mapping |
| `shader.rs` | DXIL/DXBC extraction, external `dxil-spirv` translation, `spirv-val`, SPIR-V cache |
| `reflection.rs` | Standalone SPIR-V reflection including runtime descriptor arrays |
| `descriptors.rs` | Descriptor layouts/allocator and six-set bindless heap (sampled images, uniform texel buffers, samplers, storage images, storage texel buffers, uniform buffers) |
| `pipeline.rs` | Shader modules, bindless pipeline layouts, push constants, pipeline cache and disk persistence |
| `replay.rs` | `LVKT` v1/v2 trace codec and offline raster/mesh replay |

### Binaries

- `vkproof` — headless compute proof; verifies storage-buffer writes on a selected GPU
- `vktriangle` — Wayland swapchain + dynamic-rendering triangle proof
- `vktranslate` — offline DXIL/DXBC → SPIR-V batch translator with cache and validation
- `vkreplay` — create/replay `LVKT` traces; compare replay output with an RGBA reference
- `pecheck` (`larp-runtime`) — offline PE32+ header/section/import/relocation/TLS/exception inventory; optional `--map` relocation smoke test
- `perun` (`larp-runtime`) — forked, timeout-guarded probe that maps a PE image natively and logs host-service calls through the real generated thunks (bring-up diagnostic only; set `LARP_FS_ROOT` or run from the image's data directory when the image opens relative/virtual files)

## Migration phases

| Phase | Status | Result |
|---|---|---|
| 0 — Hardware/baseline inventory | complete | Both GPUs expose Vulkan 1.4 with required extensions/features |
| 1 — Vulkan proof of life | complete | Device selection, compute proof, Wayland triangle |
| 2 — Resources, formats, barriers | complete | Allocator, BC/depth/compute tests, memory budgets, validation clean |
| 3 — Shader bridge + reflection | complete | DXIL→SPIR-V, cache, validation, reflection, exact pattern render |
| 4 — Descriptors, pipelines, replay | complete | Bindless heap, push constants, indirect, task/mesh, `LVKT` v2, exact oracle replay |
| 5 — Runtime integration | in progress | Linux PE loader + Win64 ABI thunks + TLS + dynamic exports + module registry + native guest threads/synchronization + overlapped file HLE + core/CRT startup services verified on synthetic fixtures and local images; the probe completes CRT startup, starts worker threads, parses archive-backed files, and reaches the graphics device creation boundary; the D3D12 host surface, SEH/unwind, and broader HLE modules remain next |

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for detailed phase notes and the migration roadmap.

## Build

### Requirements

- Rust stable (edition 2024; Rust 1.85+)
- `glslangValidator` (`glslang-tools`) for compiling the crate's test shaders to SPIR-V
- `spirv-val` (`spirv-tools`) for shader validation tests
- Vulkan 1.3 drivers; optionally `vulkan-validationlayers`
- For shader-bridge tests: a built `dxil-spirv`, and a local shader cache supplied via `LARP_SHADER_CACHE`
- On Wayland, a working `WAYLAND_DISPLAY`/`XDG_RUNTIME_DIR` for `vktriangle`

```bash
# Install common tooling on Debian/Ubuntu-family systems:
sudo apt install build-essential glslang-tools spirv-tools vulkan-tools \
  vulkan-validationlayers libvulkan-dev libwayland-dev

# Build all workspace targets:
cargo build

# Run unit tests and GPU tests (those requiring a missing local cache skip cleanly):
cargo test -p larp-vk --lib
cargo test -p larp-vk --test phase2 -- --nocapture
cargo test -p larp-vk --test phase3 -- --nocapture
cargo test -p larp-vk --test phase4 -- --nocapture
cargo test -p larp-runtime --test phase5 -- --nocapture

# Optional: exercise the real-image parse/map path against a local PE file (not committed)
LARP_RUNTIME_IMAGE=/path/to/app.exe cargo test -p larp-runtime local_image_inventory
```

Enable Khronos validation with:

```bash
LARP_VK_VALIDATION=1 cargo test -p larp-vk --test phase4 -- --nocapture
```

### Quick commands

```bash
# List GPUs and tracked Vulkan features
cargo run -p larp-vk --bin vkproof -- --list

# Headless compute proof on each GPU
cargo run -p larp-vk --bin vkproof -- --device amd
cargo run -p larp-vk --bin vkproof -- --device nvidia

# Windowed triangle proof
WAYLAND_DISPLAY=wayland-1 XDG_RUNTIME_DIR=/run/user/1000 \
  cargo run -p larp-vk --bin vktriangle -- --device amd

# Create and replay a synthetic LVKT trace
cargo run -p larp-vk --bin vkreplay -- --make-fixture /tmp/demo.lvkt
cargo run -p larp-vk --bin vkreplay -- --trace /tmp/demo.lvkt --device amd --out /tmp/frame.ppm
cargo run -p larp-vk --bin vkreplay -- --trace /tmp/demo.lvkt --device nvidia --out /tmp/frame-nv.ppm

# Native PE inspection (offline) and entry probe (forked, timeout-guarded)
cargo run -p larp-runtime --bin pecheck -- --image /path/to/app.exe
cargo run -p larp-runtime --bin pecheck -- --image /path/to/app.exe --map
cargo run -p larp-runtime --bin perun -- --image /path/to/app.exe --max-calls 40 --timeout-secs 10
```

### Shader translation bridge

`dxil-spirv` is an external MIT-licensed tool and is not vendored here. For bindless global-heap tests, apply the included remapper patch to a `dxil-spirv` checkout and rebuild:

```bash
git apply /path/to/larp-vk/tools/dxil-spirv-bindless-global-heap.patch
cargo build --release
```

The patch splits `ResourceDescriptorHeap[]` resources into the type-separated bindless sets used by `larp-vk`.

### Environment variables

| Variable | Purpose |
|---|---|
| `LARP_VK_VALIDATION=1` | Enable Khronos validation layers in tests/bins |
| `LARP_DXIL_SPIRV=/path/to/dxil-spirv` | Explicit `dxil-spirv` binary |
| `LARP_SHADER_CACHE=/path/to/cache` | Local cached-shader directory for Phase 3/4 translation tests |
| `LARP_VK_SPIRV_CACHE=/path/to/dir` | Persistent SPIR-V cache output directory |
| `LARP_SPIRV_VAL=/path/to/spirv-val` | Explicit `spirv-val` binary |
| `LARP_RUNTIME_IMAGE=/path/to/app.exe` | Optional local PE image for the `phase5` parse/map test (skips when unset) |
| `LARP_FS_ROOT=/path/to/root` | Filesystem root used to resolve guest paths/drive letters (`X:\...` maps below this directory; defaults to the process working directory) |

## `LVKT` frame trace

`LVKT` is a small versioned binary trace format used to move captured or synthetic frames into the native Vulkan replay path. Version 2 supports raster and task/mesh pipelines, direct/indirect draws, optional RGBA8 textures, push constants, and a reference comparison command. The format is designed to grow into multi-pass command streams while keeping fixtures reproducible.

## License

GPL-3.0-or-later. See [`LICENSE`](LICENSE). `dxil-spirv` is an external MIT-licensed dependency and is not redistributed in this repository.
