# Crucibles_JAXMARL v2 — High-Craft Pure-JAX Multi-Agent Arcade Suite

[简体中文](./README.zh-CN.md) | **English**

`Crucibles_JAXMARL` v2 pairs a **1M+ steps/s Pure-JAX functional MARL backend** (`JaxMARL`-aligned `reset` / `step` / `vmap` / `jit`) with an **instant-play `<0.5s` PixiJS v8 Web Arcade** featuring Blender 4.2 3D-to-2D isometric/oblique studio sprites, 4-direction pixel heroes, procedural WebAudio `ZzFX` sound effects, and smart built-in cooperative AI partners.

## Phase 1 Flagship Environments

| Environment ID | Title | Inspiration | Pure-JAX `vmap(1024)` Throughput | Core Co-op Mechanics |
| :--- | :--- | :--- | :---: | :--- |
| `conveyor_workshop_v2` | **Conveyor Workshop · Crystal Foundry** | *shapez.io* | **1.22M steps/s** (CPU) | Diverter gate sorting, cutter press jam recovery, dual-gem Prism Infuser fusion, Overdrive 2X |
| `crossbar_couriers_v2` | **Crossbar Couriers · Turbo Relay** | *Overcooked* / *Bomberman* | **1.68M steps/s** (CPU) | Dual-ingredient parcel packing, central Relay Counter handoff, EMP crossbar shields, patrol drone dodging |

## Quickstart

### 1. Python Pure-JAX Backend
```bash
uv venv .venv --python 3.12
uv pip install --python .venv -e ".[dev]"
pytest -v
python -m crucibles_jaxmarl.cli benchmark --num-envs 1024 --steps 200
```

```python
import jax
from crucibles_jaxmarl import make

env = make("conveyor_workshop_v2")
key = jax.random.PRNGKey(0)
obs, state = env.reset(key)

# Vectorize across 1,024 parallel environments with auto-reset
keys = jax.random.split(key, 1024)
v_obs, v_state = jax.jit(jax.vmap(env.reset))(keys)
```

### 2. Instant Web Arcade (`web/`)
```bash
cd web
npm install
npm run dev
```

### 3. Offline Art & Preview Pipeline (`art_pipeline/`)
- **Blender 4.2 LTS 45° Studio** (`zero API cost`):
  ```bash
  blender --background --python art_pipeline/render_blender_assets.py
  ```
- **PixelLab v2 4-Direction Character Generator** (reads `PIXELLAB_API_KEY` from gitignored `.env`, disk-cached):
  ```bash
  python art_pipeline/fetch_pixellab_characters.py
  ```
- **FFmpeg VP9 WebM Gameplay Previews**:
  ```bash
  python art_pipeline/render_preview_videos.py
  ```
