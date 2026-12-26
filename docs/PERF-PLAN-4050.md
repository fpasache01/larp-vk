# Plan final de performance — larp-vk (Vulkan) / RTX 4050 Laptop 6 GB

## Objetivo
- **1080p salida + 30 FPS estables** (p95 < 33.3 ms), sin `device removed` / OOM.
- VRAM real **<= 5.2–5.8 GB** (tope duro 6 GB; spill a RAM = stutter/freeze).
- Regla: primero cerrar fugas (mediciones comparables), luego residencia VRAM, luego coste por frame.

## Línea base observada (port actual / referencia)
- GPU cuello principal (GPU ~100%). VRAM cerca del límite provoca hitch/freeze.
- Caso crítico visto: `5301/5492 MB (96%)`, `private +128.4 MB/min`, `0x887A0005` ~7 min, `120038 objects let go at once`.
- Cuando VRAM se controla (~4.9 GB) hubo 36–47 FPS (720p, DLSS ultra/perf) pero apareció crash independiente (0x80000003).

---

## Fase 0 — Cerrar la fuga (bloqueante)
> Sin esto no hay mediciones comparables.

### 0.1 Instrumentación (bajo riesgo)
- Agregar `alloc_trace.rs` con contadores por sitio (`ShaderModule`, `PipelineLayout`, `Pipeline`, `CommandPool/Buffer`, `Descriptor*`, `Buffer/Image/DeviceMemory`, `Fence/Semaphore`).
- Hook en wrappers de `device.rs` / `pipeline.rs` / allocator; dump cada 30 s.
- Criterio: identificar el site que crece linealmente en sesión de 3 min.

### 0.2 Shader modules (fix inmediato)
- Destruir `VkShaderModule` justo después de `create_*_pipelines` (hit o miss).
- Verificar todos los call sites (`replay.rs`, bins, tests). Evitar módulos vivos por miles de pipelines.

### 0.3 Pipeline layouts (dedupe + ownership)
- Dedupe por hash de `(set_layouts, push_constant_ranges)` (ej. `HashMap<LayoutKey, Arc<PipelineLayout>>`).
- `PipelineCache` debe destruir/compartir layouts correctamente (no huérfanos).
- Ahorro esperado: 60–90% layouts duplicados.

### 0.4 Frame ring + backpressure
- Reemplazar asignación sin límite por ring de frames en vuelo (`MAX_FRAMES=2`).
- Un `CommandPool` por slot, `vkResetCommandPool` al reutilizar; fence por slot.
- Esperar fence antes de reutilizar slot (corta “13 submissions ahead of 271 lists”).
- `allocate_one` solo para tests/headless; path real usa batch por pool.

### 0.5 Extensiones de memoria/debug (si disponibles)
- Habilitar condicionalmente: `VK_EXT_memory_priority`, `VK_EXT_pageable_device_local_memory`, `VK_EXT_device_memory_report`.
- `memory_priority`: RT/depth=1.0, buffers persistentes=0.8, texturas=0.3-0.5, staging=0.1.
- `device_memory_report` para atribución por call-site (si driver lo soporta).

### 0.6 Presión de memoria real
- Calcular presión efectiva = `max(vram_pressure, private_pressure)`.
- Trimmar agresivo con `effective > 0.90` (no 0.95).
- Corregir detección de `LARP_PIPELINES_RELEASE Pressure` (hoy reporta 0 aunque hay presión).

### 0.7 Shader I/O / validación
- Evitar `spirv-val` en path caliente de producción (solo tests/debug).
- Si hay cache miss de traducción: pipes/tmpfs para temporales de `dxil-spirv`.

**Gate Fase 0:** 10 min sin `device removed`, `private` plano, `heap_budgets()` estable.

---

## Fase 1 — Baseline y medición (comparabilidad)
- Medir con MangoHud/`nvidia-smi -l 1`: FPS avg, 1% low, frametime, VRAM usada, GPU util, GPU power.
- Agregar bench reproducible (`vkreplay --bench N --percentiles` p50/p95/p99).
- 3 corridas misma escena/config; varianza < 5%.
- Regla: cambio que no mejora p99 no entra.

## Fase 2 — Residencia VRAM (la puerta del régimen)
### 2.1 Presupuesto explícito (4050 6GB)
- Card budget efectivo <= 5800 MB (headroom compositor/driver).
- Streaming budget inicial 1600–2500 MB según escena (subir solo si no hay spill).
- Texturas `2 levels down` por defecto.
- Frame Generation off en baseline.

### 2.2 Prioridad/eviction
- Asignar `memory_priority` por tipo de recurso.
- Evictar mips no usados bajo presión antes que mips base.
- No subir textura hasta primer uso.
- Consumir `VK_EXT_memory_budget` (`heap_budgets()`) en decisiones reales.

### 2.3 Staging/arenas acotadas
- Arenas de staging 16 MB, 2 warm max; en <=6.5GB conservar solo ~64 MB inactivos.
- Reutilizar arenas (no recrear por upload).
- Marcar paginable lo grande/larga vida cuando aplique.

**Gate Fase 2:** 30 min con VRAM plana < 5.8 GB, private plano, sin picos > 100 ms.

## Fase 3 — Coste por frame (CPU/GPU)
### 3.1 Barreras
- Merge de barreras compatibles (`pipelineBarrier2`).
- Eliminar barreras redundantes por “last writer/layout correcto”.
- Cobertura completa -> `REMAINING_*` en una barrera.

### 3.2 Descriptores / layouts
- Dirty-set tracking (actualizar solo lo que cambió).
- Reusar layouts/pipelines (dedupe Fase 0.3).
- Evaluar `VK_KHR_descriptor_buffer` si disponible; si no, optimizar pool bindless.
- Empaquetar push constants por rango.

### 3.3 Draw batching
- Merge instancias con mismo pipeline/estado/formato.
- Usar `vkCmdDrawIndexedIndirect` (+ count buffer) donde aplique.

**Gate Fase 3:** menos barreras/draw calls por frame, p99 mejor, oracle replay cross-vendor sigue `diff=0`.

## Fase 4 — Shaders y pipelines
- `dxil-spirv` pineado/parcheado (evitar regresiones de traducción).
- `spirv-opt -O` opcional detrás de flag + validación oracle.
- `PipelineCache` load/save cableado en runtime; flush periódico en idle (no solo shutdown limpio).
- Reducir variantes (specialization/constants) y precalentar shaders comunes.
- `nv-profile --mb 1024` (o 2048 si estable) para heap de shaders NVIDIA.

## Fase 5 — Runtime/HLE (cuando corra frame loop completo)
- Thunks Win64->SysV directos para imports calientes.
- Sincronización con futex (no polling).
- I/O con `io_uring`/pread + `posix_fadvise(WILLNEED)` para assets calientes.
- Reusar threads guest/TEB/TLS.

## Fase 6 — Presentación
- Present mode: `MAILBOX` (o `FIFO_RELAXED`), evitar `FIFO` estricto si limita.
- 2 buffers en 6GB (3 solo con headroom).
- `vkQueueSubmit2` + fences por frame; sin `vkDeviceWaitIdle` en camino caliente.

## Fase 7 — Regresión CI
- `vkreplay --bench` con umbrales p50/p99.
- Cross-vendor byte-identical (NVIDIA diff=0, RADV diff=0) obligatorio.
- Versionar resultados en `docs/PERF.md`.

---

## Orden de ejecución recomendado
1. Fase 0.1 alloc_trace
2. Fase 0.2 destruir shader modules
3. Fase 0.4 frame ring/backpressure
4. Fase 0.3 dedupe pipeline layouts
5. Fase 0.5 + 0.6 extensiones/presión real
6. Fase 0.7 I/O shader en caliente
7. Gate Fase 0
8. Fase 1 baseline/harness
9. Fase 2 residencia VRAM
10. Fase 3 barreras/descriptores/batching
11. Fase 4 shaders/pipelines
12. Fase 5 runtime HLE
13. Fase 6 presentación
14. Fase 7 CI

## Quick wins operativos (port actual, mientras madura larp-vk nativo)
- 720p/1080p salida con escalado interno agresivo (DLSS Performance/Ultra Performance).
- `frame_generation off`, `texture_detail 2 levels down`, stream budget 1600–2200, vram limit 50%.
- RT/sombras off o mínimo.
- Verificar en logs VRAM < 5.8 GB y ausencia de spill/swap.
