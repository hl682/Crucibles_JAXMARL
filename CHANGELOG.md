# Changes

## 2.2.0 — Studio Art & Multi-Engine Visual Overhaul (RTX 5090 Cycles OptiX + Three.js Bloom/IBL + Textured FPV + Godot 4.7 Forward+)

- **RTX 5090 Blender 4.2 LTS OptiX Studio Pipeline (`art_pipeline/render_studio_assets.py` & `export_blender_glb.py`)**:
  - Upgraded to **12 sculpted, smooth-beveled PBR 3D `.glb` hero & prop models** (`sumo_mech_p1/p2`, `rocket_car_p1/p2`, `energy_sphere`, `rescue_drone`, `reactor_core`, `voxel_builder_p1`, `voxel_knight_p2`, `gold_payload_cart`, `sky_slime`, `crystal_beacon`) synced to both `web/public/assets/models/` and `godot_project/assets/models/`.
  - Raytraced **18 bespoke 960×540 3D-lit scenic arena backdrops** (`web/public/assets/backdrops/`), **30 studio 256×256 RGBA hero & prop sprites** (113 total sprites), **6 seamless 256×256 FPV raycast wall textures**, and **4 seamless 512×512 3D PBR arena floor textures** on NVIDIA GeForce RTX 5090 OptiX in 42.8 seconds (0 external API credits).
- **Three.js Studio Pipeline (`threeStage.ts` + `three3dPack.ts`)**: Added `PMREMGenerator` + `RoomEnvironment` IBL metallic reflections, `EffectComposer` + `UnrealBloomPass` + `OutputPass` (ACES Filmic), 4 panoramic atmospheric Sky Domes (`sky`, `stadium`, `canyon`, `islands`), PBR arena floor textures, 3D spark bursts, contact shadows, and micro camera shake.
- **Texture-Mapped FPV 3D Raycaster (`raycastPack.ts`)**: Upgraded all 3 first-person raycast games (`corridor_lasertag_3d`, `vault_heist_3d`, `echo_bats_3d`) from flat untextured columns to 180-column UV texture-mapped Blender PBR walls, atmospheric distance fog, depth-buffered Blender hero/object billboards, glowing sonar pulse waves, and first-person weapon/scanner viewmodels.
- **PixiJS v8 Studio Polish (`pixi-filters` + all 2D/2.5D packs)**: Added GPU `GlowFilter` on particle layers (`vfx.ts`) and wired all 18 Cycles scenic backdrops + 30 studio hero/prop sprites across `remasterPack`, `platformerPack`, `twinstickPack`, `physicsPack`, `raycastPack`, and `strategyPack`.
- **Godot 4.7 Forward+ Live Client (`godot_project/`)**: Upgraded to Godot 4.7 Forward+ with runtime `GLTFDocument` `.glb` loading, Cycles PBR deck textures, `WorldEnvironment` (ACES Filmic, SSAO, Glow Bloom, Procedural Twilight Sky, MSAA 4×), and verified live against `crucibles godot-serve`.

## 2.1.0 — 32 Two-Player Pure-JAX Multi-Paradigm Suite (2D/2.5D/Raycast/Three.js/Godot/Gamepad)

- Expanded `Crucibles_JAXMARL` from 6 flagship games to **32 two-player (`num_agents = 2`) Pure-JAX environments** across 7 distinct packs (`remaster_pack`, `platformer_pack`, `twinstick_pack`, `physics_pack`, `raycast_pack`, `three3d_pack`, `strategy_pack`) + unified `registry.py` and `heuristics.py`.
- Added headless **Blender 4.2 LTS** offline asset scripts exporting **20 new 2.5D Cycles RGBA sprites** (`render_extra_sprites.py`) and **7 low-poly PBR `.glb` 3D models** (`export_blender_glb.py`) with 0 external API credits consumed.
- Added shared **Three.js WebGL (`threeStage.ts`)** true-3D stage alongside **PixiJS v8** + **First-Person 3D DDA Raycaster** split-screen rendering, keeping WebGL contexts `<= 2`.
- Added **Dual W3C Gamepad API (`gamepad.ts`)** with dual-rumble haptics and **Human Baseline Calibration (`humanBaseline.ts` + `assets/baselines.json`)** exporting `crucibles_human_baselines.json` with JAX-measured Random/Heuristic reference scores and `HNS%`.
- Added **Godot 4.3 Live Client (`godot_project/`)** and zero-dependency Python stdlib RFC-6455 WebSocket bridge (`crucibles godot-serve`, verified by `tests/test_godot_bridge.py`).
- Narrowed `.github/workflows/pages.yml` trigger to `[main]` so `v2` branch pushes do not trigger Pages environment protection errors.

## Original-art local worlds and follow views

- Reuse the existing flood and orchard art in live role views. Hidden map cells,
  entities and private achievements remain outside ordinary role views.
- Add finite native construction/resource/report and harvest/dry/plant/water
  demonstrations; original recordings remain preserved and linked separately.
- Featured GI214-217 cards display these original-art walkthroughs. Add 2x-4x
  role-follow zoom with coordinate-correct clicks and object action menus.
- These are engineering and presentation checks, not all-game playability,
  human benchmarking or completed scientific experiments.

## Shared-water consequence follow-up

GI214 reuses the original six-role Magnet Frontier art in live play. A four-step
native demonstration and six one-action controls check mining, bridge/rail
construction and powered freight movement while all worker positions stay fixed.
Its world-object menus expose gathering, magnetic power and polarity controls.

GI215 now shows native water levels, drain packets, valve orientation, dirty-pan
spots and sliced prepared ingredients. A paired ten-step walkthrough changes
only the diversion action: the unprotected pan is contaminated and cannot
prepare food; the diverted branch catches the water and prepares successfully.
Original recording bytes and the environment kernel are unchanged. These are
engineering walkthroughs, not training results or human scores.

## Development: playable interaction follow-up

- Restore 29 original scene viewports without rewriting original GIF pixels or game rules; the remaining original layouts still need review.
- Add quick play and optional direct native-action controls. GI215 clicks on adjacent items/stations use original action IDs.
- Reuse the original GI215 kitchen art for live washing, preparation, filled bowls and served-order effects. Display interpolation never advances the environment.
- Verify a first order from the original reset and a single-action no-wash control. The browser also executes the order through actual keyboard, object clicks and joint actions. This is not all-game playability acceptance or a human score.

## 0.1.2

- Replace keyword-assigned categories with a curated per-game mechanism classification for all 256 identities. Source-word matching retrieves supporting evidence only; it cannot assign a label.
- Exclude rendering/debug instructions from classification evidence and match word starts, preventing “arrivals” from producing an adversarial “rival” label or “block” from producing a transport “lock” label.
- Regenerate both-language manuals, catalogs and offline package with corrected labels. Native rules and all active GIFs remain unchanged.

## 0.1.1

- Game display names, summaries, controls and active GIF text are English. Original manifests and all 256 native sources remain byte-identical to 0.1.0.
- Separate English and Chinese sites with a corresponding-game language switch; separate README files.
- Every one of the 256 catalog cards displays its own world-only GIF. Each recording replays frozen verification actions through its original kernel, preserving the full population and episode horizon. All 256 GIF hashes and actual endpoints have receipts.
- 512 per-game manuals cover names, explanations, objectives, gameplay, controls, roles, information permissions, design questions and reinforcement-learning integration/evaluation. Each manual can be downloaded as Markdown.
- Full bilingual design philosophy and classification rationale, with seven overlapping mechanism filters and per-game source-field evidence.
- Both-language search, interface/mechanism filtering, language-switch navigation, all-image loading and mobile overflow checks passed. Twelve representative games were rechecked through real browser controls, including two phase-dependent games and all four window-v1 identities.
- Archive the 0.1.0 summary before updating the current engineering audit. Old recordings, failed trajectories, zero effects and numerical uncertainty remain available. No new training or scientific performance claim.
