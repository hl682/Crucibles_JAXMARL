# Crucibles_JAXMARL — Godot 4.7 Forward+ Studio Live Client

This Godot 4.7 Forward+ project connects directly to the Pure-JAX WebSocket bridge (`crucibles godot-serve`), loads all **12 Blender 4.2 LTS PBR `.glb` models** (`assets/models/`) and **RTX 5090 Cycles arena floor textures** (`assets/textures/`) at runtime via `GLTFDocument`, and renders with **ACES Filmic tone mapping, SSAO, Glow/Bloom, MSAA 4×, and a golden-twilight `ProceduralSkyMaterial`**.

## Quick Launch (Windows / Linux / macOS)

1. Start the Pure-JAX simulation server (zero external dependencies beyond the installed package):
   ```powershell
   python -m crucibles_jaxmarl.cli godot-serve --env sky_sumo_3d --port 8765
   ```
2. Launch Godot 4.7 directly on this project:
   ```powershell
   "F:\tools\godot\Godot_v4.7.2-stable_win64.exe" --path godot_project
   ```
3. Controls:
   - **P1**: `WASD` + `Space` (action) + `Shift` (jump) or **Gamepad 0**
   - **P2**: `Arrow Keys` + `Enter` (action) + `Ctrl` (jump) or **Gamepad 1**
   - **`1` / `2`**: Live hot-swap between `sky_sumo_3d` (Samurai Sumo Mechs) and `robo_soccer_3d` (Rocket Battle-Cars + Energy Sphere) over WebSocket!
