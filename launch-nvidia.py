#!/usr/bin/env python3
"""Launch the patched larp-dilih port (demo) on the NVIDIA RTX 4050.

Same profile as the port's play-terminal.py, but selects the NVIDIA Vulkan ICD
instead of the AMD Radeon 780M and stops hiding the NVIDIA GPU from Proton.
"""
import json
import os
import signal
import shutil
import subprocess
import sys
from pathlib import Path

port = Path.home() / "Games/YourPortFolder"  # TODO: set port folder
plan_file = port / "play-plan.json"
if not plan_file.exists():
    sys.exit(f"Missing launch plan: {plan_file}")

already = subprocess.run(
    ["pgrep", "-f", r"game_executable\\.exe"]  # TODO: set executable name, capture_output=True, text=True
)
if already.stdout.strip():
    sys.exit("the game is already running.")

plan = json.loads(plan_file.read_text())
# Quick-win 4050 6GB profile: 1080p output / DLSS Ultra Performance / 30fps cap.
# Keep a proven 6GB stream budget (checkpoint: 3000 MB stable on RTX 4050 6GB).
argv = list(plan["argv"])
if "--stream-budget" in argv:
    i = argv.index("--stream-budget")
    argv[i + 1] = "1600"
else:
    # insert before --execute if present
    if "--execute" in argv:
        j = argv.index("--execute")
        argv[j:j] = ["--stream-budget", "1600"]
    else:
        argv += ["--stream-budget", "3000"]
env = dict(plan["env"])
# Pick NVIDIA Vulkan ICD if present; avoid pinning a non-existent path.
nvidia_icd = None
for cand in [
    "/usr/share/vulkan/icd.d/nvidia_icd.json",
    "/usr/share/vulkan/icd.d/nvidia_icd.x86_64.json",
    "/etc/vulkan/icd.d/nvidia_icd.json",
]:
    if Path(cand).exists():
        nvidia_icd = cand
        break

windows_port = str(port).replace("/", "\\")
env.update({
    "LARP_CACHE_DIR": windows_port + "\\app\\cache",
    "LARP_DATA_DIR": windows_port + "\\app\\data",
    "LARP_DLSS_PATH": windows_port + "\\app\\bin\\dlss",
    "LARP_FSR_PATH": windows_port + "\\app\\bin\\fsr",
    "LARP_LOG_DIR": "C:\\users\\steamuser\\AppData\\Local\\game-port\\launcher\\logs",
    "LARP_LUMASHARPEN": "0",
    "LARP_MFG_UNLOCKER": "0",
    # Controller workaround: Wine/SDL GameInput misses buttons on Xbox-360-mode pads.
    "SDL_JOYSTICK_GAMEINPUT": "0",
    # Shadow-flicker workaround: disable the risky 1.4.1 barrier/RT-build optimizations.
    "LARP_DEEP_BARRIERS": "0",
    "LARP_RT_PARALLEL_BUILDS": "0",
    # Shadow-flicker test switch: restore the tiled shadow shaders' safety check
    # (re-translates shaders once).
    "LARP_TILED_GUARD": "whole",
    "LARP_MNK": "1",
    "LARP_MNK_BINDINGS": windows_port + "\\app\\bin\\bindings.ini",
    "LARP_NATIVE_BINDINGS": windows_port + "\\app\\bin\\bindings.ini",
    "LARP_NATIVE_INPUT": "1",
    "LARP_SHARPEN_MODE": "nis",
    "LARP_VERSION": "1.4.1",
    "LARP_VIBRANCE": "0",
    "LARP_VISE": "0",
    "VISE_DISABLE_BOOTSTRAP": "1",
    "LARP_SMALL_CARD_TRIM": "1",
    "LARP_KEPT_AGAIN": "1",
    "LARP_SPIKE_GIVE_BACK": "1",
    "LARP_HEAPS_BUDGET": "1",
    "LARP_HEAPS_FREE_RANGES": "1",
    "LARP_RT_REHYDRATE_SLIM": "compact",
    "LARP_RT_POSITIONS_MB": "64",
    "LARP_PIPELINES_CAP": "0",
    # Keep both the AMD and NVIDIA pipeline caches (prune drops the other GPU's set).
    "LARP_CACHE_PRUNE": "0",
    # Fine-tune profile: hold the shorter object-detail distance and cap crowds/traffic.
    "LARP_LOD_HOLD": "1",
    "LARP_CROWD_DENSITY": "50%",
    "LARP_TRAFFIC_DENSITY": "50%",
    # Always start borderless fullscreen over the monitor.
    "LARP_DISPLAY_MODE": "borderless",
    # Use the discrete NVIDIA RTX 4050 for this launch.
    "PROTON_HIDE_NVIDIA_GPU": "0",
    "PROTON_ENABLE_NVAPI": "1",
    "__NV_PRIME_RENDER_OFFLOAD": "1",
    "__GLX_VENDOR_LIBRARY_NAME": "nvidia",
    "DRI_PRIME": "1",
    # Shader/pipeline cache stability (reduce stutter/recompiles)
    "__GL_SHADER_DISK_CACHE": "1",
    "__GL_SHADER_DISK_CACHE_SKIP_CLEANUP": "1",
    "__GL_SHADER_DISK_CACHE_SIZE": "10737418240",
    "DXVK_STATE_CACHE": "1",
    "VKD3D_SHADER_CACHE_PATH": windows_port + "\\app\\cache\\vkd3d",
})
if nvidia_icd:
    env["VK_ICD_FILENAMES"] = nvidia_icd
    env["VK_DRIVER_FILES"] = nvidia_icd
    print(f"Using NVIDIA ICD: {nvidia_icd}", flush=True)
else:
    # No system NVIDIA ICD found; do not pin a missing file (loader would misbehave).
    print("WARNING: No NVIDIA Vulkan ICD found in /usr/share|/etc/vulkan/icd.d; using driver default + PRIME offload.", flush=True)

for passthrough in ("LARP_LOG", "LARP_NO_LIVE_QUADS", "LARP_FG_BACKEND"):
    if passthrough in os.environ:
        env[passthrough] = os.environ[passthrough]

if os.environ.get("LARP_SKIP_PRECOMPILE") == "1":
    print("Skipping shader precompilation; the game compiles shaders on demand.", flush=True)
else:
    print("Preparing shaders and cached pipelines...", flush=True)
    larp_arg = next((i for i, arg in enumerate(plan["argv"]) if arg.lower().endswith("launcher.exe")), None)
    if larp_arg is None:
        sys.exit("The launch plan has no launcher.exe argument.")
    prepare = argv[: larp_arg + 1] + ["precompile", "--if-needed", "--progress"]
    prepared = subprocess.run(prepare, cwd=plan["cwd"], env=env)
    if prepared.returncode != 0:
        sys.exit(f"Shader preparation failed with exit code {prepared.returncode}.")

print("Launching the game on NVIDIA (4050 6GB: 1080p/30fps, DLSS UltraPerf, stream 1600MB, textures -2, vram 50%, RT min)...", flush=True)
print(f"Logs: {port}/compatdata/pfx/drive_c/users/steamuser/AppData/Local/game-port/launcher/logs", flush=True)

process = subprocess.Popen(
    argv,
    cwd=plan["cwd"],
    env=env,
    start_new_session=True,
)
try:
    code = process.wait()
except KeyboardInterrupt:
    try:
        os.killpg(process.pid, signal.SIGTERM)
        code = process.wait(timeout=10)
    except (ProcessLookupError, subprocess.TimeoutExpired):
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        code = 130
sys.exit(code)
