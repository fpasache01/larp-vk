# Uso rápido — GTX/RTX 4050 6GB (larp-dilih / GTA VI port)

## Requisitos
- Pop!_OS/Linux con driver NVIDIA funcionando.
- Port instalado en `~/Games/ViceLauncher-ports/larp-dilih`.
- Steam + Proton Experimental + SteamLinuxRuntime 4 instalados (rutas usadas por `play-plan.json`).
- ICD NVIDIA presente (`/usr/share/vulkan/icd.d/nvidia_icd.json`).

## Lanzar (NVIDIA 4050)
Desde el repo:

```bash
python3 launch-nvidia.py
```

El script:
- carga el plan de `~/Games/ViceLauncher-ports/larp-dilih/play-plan.json`,
- fuerza GPU NVIDIA (PRIME offload + ICD NVIDIA),
- aplica fixes de estabilidad/VRAM,
- ejecuta `precompile --if-needed --progress` y luego lanza el juego.

## Perfil actual (estable / 6GB)
- Salida: `1280x720` (720p real)
- `upscaler_mode = performance` (DLSS)
- `frame_rate = 30`, `frame_pacing = on`
- `texture_detail = 2 levels down`
- `vram_limit = 50%`
- `--stream-budget 1600`
- RT/sombras desactivadas o al mínimo (`rt_* off`, `bvh_quality low`, sombras off)
- `LARP_RT_POSITIONS_MB=64`, `LARP_SMALL_CARD_TRIM=1`, `LARP_HEAPS_BUDGET=1`, `LARP_HEAPS_FREE_RANGES=1`

Ajustes del juego: `~/Games/ViceLauncher-ports/larp-dilih/app/data/7952987A/settings.ini`

## Monitoreo
En otra terminal:

```bash
nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv -l 1
```

Objetivo: VRAM usada <= ~5.6 GB (evitar spill sobre 6 GB).

## Logs
- Launcher/juego: `~/Games/ViceLauncher-ports/larp-dilih/compatdata/pfx/drive_c/users/steamuser/AppData/Local/dilih-stable/launcher/logs/`
- Salida del launcher: `/tmp/larp-launch.out` (si se lanzó con nohup)

## Si se congela / pantalla negra
Matar procesos (host):

```bash
pkill -9 -f steam_app_0; pkill -9 -f wineserver; pkill -9 -f proton; pkill -9 -f pressure-vessel; pkill -9 -f game_scarlett; pkill -9 -f larp-avx2; pkill -9 -f wine
```

Verificar:

```bash
pgrep -af "steam|wine|proton|larp|game_scarlett|pressure-vessel" | grep -v pgrep || echo "sin procesos"
```

Si queda una ventana zombie (sin proceso), cerrar sesión COSMIC o `pkill -9 Xwayland` (cierra apps X11).

## Ajustes rápidos
- Más FPS pero más borroso: `upscaler_mode = ultra performance`
- Más estabilidad VRAM: bajar `--stream-budget` (1600 -> 1400) en `launch-nvidia.py`
- Si crashea tras cambios “seguros”, revertir `DXVK_CONFIG`/overrides experimentales.

## Notas
- 4050 Laptop 6GB no equivale a PS5 en este port (PS5 tiene memoria unificada y build optimizado). El límite principal aquí es VRAM.
- Precalentar cache ayuda a stutter/carga, no mucho al FPS promedio.
