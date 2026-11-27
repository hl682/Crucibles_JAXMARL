# Crucibles_JAXMARL — Godot 4.3 Live Client

Connects the Godot 4.3 3D/2.5D engine directly to any of the **32 Pure-JAX MARL environments** over a zero-dependency RFC-6455 WebSocket bridge, with dual keyboard + dual gamepad support (`Input.get_connected_joypads()`).

## Quick Start (3 Steps)
1. Start the Pure-JAX WebSocket bridge from the repository root:
   ```bash
   python -m crucibles_jaxmarl.cli godot-serve --env sky_sumo_3d --port 8765
   ```
2. Open `godot_project/project.godot` in **Godot 4.3+** (Forward Plus or Compatibility renderer).
3. Press **F5** to launch `scenes/CruciblesClient.tscn` and control 1P (`WASD` + `Space` / Gamepad 0) and 2P (`Arrows` + `Enter` / Gamepad 1) live against JAX!
