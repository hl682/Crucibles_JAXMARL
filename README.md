# Crucibles_JAXMARL v2.2 Studio Edition — 32 Two-Player Pure-JAX Multi-Paradigm MARL Suite

[简体中文](./README.zh-CN.md) | **English** | [Live Web Arcade (GitHub Pages)](https://hl682.github.io/Crucibles_JAXMARL/)

`Crucibles_JAXMARL` v2.2 pairs **32 two-player Pure-JAX functional MARL environments** (`JaxMARL`-aligned `reset` / `step` / `step_env` / `vmap` / `jit`, zero host loops) with a studio-grade multi-engine visual ecosystem:
- **Blender 4.2 LTS (Cycles OptiX GPU) Art Pipeline**: 12 smooth-beveled PBR `.glb` hero/prop 3D models, 18 bespoke 960×540 3D-lit scenic arena backdrops, 113 studio RGBA sprites, and 10 seamless PBR wall/floor textures (0 external API credits).
- **Three.js Studio WebGL (`threeStage.ts`)**: `RoomEnvironment` IBL metallic reflections, `UnrealBloomPass` + `ACESFilmic` post-processing, panoramic sky domes, 3D spark bursts, and contact shadows across all 4 true-3D spatial physics games.
- **Textured First-Person 3D DDA Raycaster (`raycastPack.ts`)**: 180-column UV texture-mapped Blender PBR walls, atmospheric fog, depth-buffered sprite billboards, and first-person weapon/scanner viewmodels.
- **PixiJS v8 + `pixi-filters`**: GPU particle bloom and full scenic backdrops/hero sprites across all 2D/2.5D packs.
- **Godot 4.7 Forward+ Live Client (`godot_project/`)**: Runtime `GLTFDocument` `.glb` loader, ACES Filmic, SSAO, Glow/Bloom, and Procedural Sky connected live to `crucibles godot-serve` over RFC-6455 WebSocket.
- **Keyboard + Mouse + Dual Gamepad (`navigator.getGamepads()` + dual-rumble)** & built-in **Human Baseline Calibration (`crucibles_human_baselines.json`)** with JAX-measured Random & Heuristic reference scores for computing Human-Normalized Score (`HNS%`).

```mermaid
flowchart LR
  subgraph JAX["Pure-JAX MARL Kernel (32 Envs · num_agents=2)"]
    REG["registry.py (32 Envs)"]
    HEUR["heuristics.py (32 Scripted AIs)"]
    VMAP["jax.jit + jax.vmap (10K–3.0M steps/s)"]
  end
  subgraph ART["Blender 4.2 LTS Cycles OptiX Studio Pipeline"]
    SPR["113 Studio Sprites + 18 Scenic Backdrops"]
    GLB["12 Smooth-Beveled PBR 3D Models (.glb) + 10 PBR Textures"]
  end
  subgraph CLIENTS["Human Play & Baseline Clients (KB + Mouse + Dual Gamepad)"]
    WEB["Web Arcade: PixiJS v8 + Textured Raycast + Three.js Bloom/IBL"]
    GODOT["Godot 4.7 Forward+ Live Client (WebSocket Bridge)"]
    HBL["Human Baseline Store -> crucibles_human_baselines.json"]
  end

  REG --> VMAP
  REG --> HEUR
  REG --> GODOT
  SPR --> WEB
  GLB --> WEB
  GLB --> GODOT
  VMAP --> HBL
  WEB --> HBL

  classDef blue fill:#D6E0E2,stroke:#7A949A,color:#2C3A3E
  classDef green fill:#D8E2DC,stroke:#849B8F,color:#2D3A33
  classDef sand fill:#EFE6DD,stroke:#B8A390,color:#40352C
  classDef rose fill:#EAD7D7,stroke:#B58989,color:#422D2D
  classDef lav fill:#E2DCE8,stroke:#9689A3,color:#362E3E
  class REG,HEUR,VMAP blue
  class SPR,GLB sand
  class WEB green
  class GODOT lav
  class HBL rose
```

## Full 32-Environment Catalog (All 2-Player Pure-JAX)

| Family | Dimension / Renderer | Environments (Env IDs) | Mode | Control Paradigms |
| :--- | :---: | :--- | :---: | :--- |
| **1. Flagship & 2.5D Remasters (6)** | 2.5D PixiJS + Blender | `conveyor_workshop_v2`, `crossbar_couriers_v2`, `washwater_bistro_v2`, `twin_lockway_v2`, `mist_ctf_v2`, `cavern_rescue_v2` | 5 Co-op / 1 PvP | Grid sorting, relay handoff, dishwashing, canal sluices, fog CTF, O2 sharing |
| **2. Asymmetric Side-Scrollers (4)** | 2D Gravity PixiJS | `nail_and_hammer_v2`, `sap_and_match_v2`, `polarity_twins_v2`, `fire_frost_temple_v2` | 4 Co-op | Jump + nail perches, bouncy sap/sparks, magnetic super-flings, ice/fire elements |
| **3. 360° Twin-Stick & Shooters (4)** | 2D/2.5D PixiJS | `raycast_rovers_v2`, `suroi_duel_v2`, `ricochet_tanks_v2`, `knights_archers_v2` | 3 PvP / 1 Co-op | Mouse 360° / Right-Stick aim, storm battle-royale, wall-bouncing shells, cleave+bow |
| **4. Rigid-Body & Rope Physics (4)** | 2D Continuous 25Hz | `orbital_tug_v2`, `neon_air_hockey_v2`, `tether_climbers_v2`, `pinball_coop_v2` | 3 Co-op / 1 PvP | Mouse mallet, gravity well, elastic safety rope climbing, dual pinball flippers |
| **5. First-Person 3D Raycast & Optics (4)** | FPV DDA 3D / 2.5D | `corridor_lasertag_3d`, `vault_heist_3d`, `echo_bats_3d`, `prism_heist_25d` | 1 PvP / 3 Co-op | Split-screen 64-ray DDA 3D corridors, stealth hacking, sonar pulses, 45° mirrors |
| **6. True-3D Spatial Physics (4)** | 3D Three.js + Blender GLB | `sky_sumo_3d`, `robo_soccer_3d`, `hover_rescue_3d`, `voxel_bridge_3d` | 2 PvP / 2 Co-op | 3D shrinking sky ring, rocket-car soccer, twin-drone Z-axis crane, voxel bridges |
| **7. Tactical & Mouse Strategy (6)** | 2.5D PixiJS | `blast_arena_v2`, `fog_tactics_v2`, `frontline_hex_v2`, `coop_bastion_td_v2`, `shepherd_pasture_v2`, `drone_swarm_cmd_v2` | 4 PvP / 2 Co-op | Bomberman, 4-skill fog raid, hex warfare, ice/fire TD, Boids herding, RTS swarm |

## Quickstart

### 1. Python Pure-JAX Backend (32 Envs)
```bash
uv venv .venv --python 3.12
uv pip install --python .venv -e ".[dev]"
pytest -q
python -m crucibles_jaxmarl.cli list
python -m crucibles_jaxmarl.cli benchmark --env sky_sumo_3d --num-envs 1024 --steps 200
```

### 2. Web Arcade Portal (`web/`, Keyboard + Mouse + Dual Gamepad + Human Baselines)
```bash
cd web
npm install
npm run dev
```
Click **📊 Human Baselines (32)** in the top bar after playing to inspect Human-Normalized Scores (`HNS%`) and export `crucibles_human_baselines.json`.

### 3. Godot 4.3 Live Engine Bridge (`godot_project/`)
```bash
python -m crucibles_jaxmarl.cli godot-serve --env sky_sumo_3d --port 8765
```
Then open `godot_project/project.godot` in Godot 4.3+ and press **F5**.

### 4. Headless Blender 4.2 LTS 2D/3D Art Pipeline (`art_pipeline/`)
```bash
blender --background --python art_pipeline/render_blender_assets.py
blender --background --python art_pipeline/render_extra_sprites.py
blender --background --python art_pipeline/export_blender_glb.py
```
