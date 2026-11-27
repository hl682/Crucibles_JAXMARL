# Crucibles v2 Game-Pack Specification (games 7-32)

Every pack adds **new** 2-player pure-JAX environments plus matching browser modules.
Sole repo root: `F:\正在进行项目\RL环境\Crucibles_JAXMARL` (J: is write-protected; never touch it).
Never touch `h:\lab-hub\...`. Never write secrets. Use **0** PixelLab API calls.

## Hard invariants (checked by `tests/test_all_envs.py`)
1. `num_agents == 2`, `agents == ["agent_0", "agent_1"]`.
2. Subclass `crucibles_jaxmarl.core.MultiAgentEnv`; implement `reset(key)`, `step_env(key, state, actions)`,
   `observation_spaces`, `action_spaces` (dict keyed by agent). `step()` with auto-reset is inherited.
3. `state` is a frozen `@dataclass` registered with `jax.tree_util.register_pytree_node_class`
   (see `src/crucibles_jaxmarl/envs/orbital_tug.py` for the exact pattern: `tree_flatten`/`tree_unflatten`).
4. Pure functional JAX: fixed shapes, no Python `if` on traced values, no host loops over batch,
   `jax.lax.fori_loop`/`scan`/`jnp.where` only. Must pass `jax.jit(jax.vmap(env.reset))` and
   `jax.jit(jax.vmap(env.step))` for batch 64 with 0 NaN/Inf, and run > 10,000 env-steps/s on CPU at batch 256.
5. Observations: flat `float32` `Box(-inf..inf or bounded, shape=(obs_dim,))` per agent. Actions: `Discrete(n)`
   (factorize move x buttons into one integer, document the encoding in the class docstring) or `Box`.
   Rewards dict has both agents as `float32` scalars; dones dict has both agents and `"__all__"` (bool scalar).
   Co-op games: both agents get the same shared reward. PvP games: zero-sum-ish (agent_1 reward = -agent_0 reward is allowed).
6. Episode length 600-1500 steps max (`max_steps`) so a human round is 45-60 s at the module's `stepMs`.
7. Python file exports **exactly**:
   ```python
   PACK_ENVS: dict[str, type[MultiAgentEnv]]            # env_id -> class (no-arg constructor)
   PACK_HEURISTICS: dict[str, Callable]                 # env_id -> f(state, agent_idx:int, key) -> action (jnp int32 scalar or float vec)
   ```
   Heuristics must be jit/vmap friendly (pure jnp) and must meaningfully beat a random policy.
8. Do NOT edit `registry.py`, `heuristics.py`, `__init__.py`, `web/src/main.ts`, `web/src/render/arcadeCanvas.ts`,
   `web/index.html`, `web/src/style.css`, `web/src/games/types.ts`, or any other pack's files.
   The lead agent wires registry + catalog centrally.
9. Add your own test file `tests/test_pack_<name>.py`:
   - for each env: reset/step shapes, `obs_space.contains`, jit+vmap(64) x 40 steps NaN-free, heuristic beats random
     over >= 16 seeded episodes (mean heuristic return > mean random return) and finishes episodes with `__all__`.
   - run with `$env:OPENBLAS_NUM_THREADS='4'; .\.venv\Scripts\python.exe -m pytest tests/test_pack_<name>.py -q`.

## Web module contract
- Implement `ArcadeGameModule` from `web/src/games/types.ts` (read it first). Export `export const GAMES: ArcadeGameModule[]`
  from `web/src/games/<name>Pack.ts`. Put heavy shared helpers in `web/src/games/<name>Shared.ts` if needed.
- The browser module is a faithful TypeScript mirror of the JAX rules (same constants, same mechanics, fixed-step `step()`),
  rendered with PixiJS v8 `Graphics` / `Sprite` / `Text` inside `ctx.root`. Never create a canvas or Application.
  3D games (`dimension: "3D"`) use `ctx.three` (Three.js scene/camera already created; add meshes to `ctx.three.scene`,
  lights included; call `ctx.three.clearScene()` in `destroy()` and hide in `setVisible`).
- Use only these textures via `ctx.atlas.tex(key)` (missing keys fall back to a white badge, so always prefer Graphics for
  anything important): existing Blender sprites listed in `web/src/render/assets.ts` plus optional new ones
  `pot_stove, chop_board, canal_boat, lock_gate, iron_nail, war_hammer, magnet_red, magnet_blue, sheep_white, sheep_gold,
  mirror_prism, battle_tank_p1, battle_tank_p2, flag_cyan, flag_rose, o2_canister, tower_ice, tower_fire, pinball_bumper, loot_crate`.
  Characters: `ctx.atlas.charTex("engineer_p1"|"engineer_p2"|"courier_p1"|"courier_p2", dir 1..4)`.
- Draw **in-canvas callout badges** (use `CalloutBadge` from `web/src/render/vfx.ts`) for: "1P 你"/"1P YOU", the partner
  ("AI 队友"/"AI PARTNER" in co-op, "AI 对手"/"AI RIVAL" in PvP, "2P" in 2P mode) and the main objective landmarks.
  Use `VfxManager` from `vfx.ts` for bursts, popups and screen shake.
- Controls: players never see key codes in the canvas. `PlayerInput` already merges keyboard, mouse and gamepad.
  Aim with `aimBoardX/Y` when not null else `stickAimX/Y` else movement direction. Strategy games use `clickBoardX/Y`.
- Plain-language text: `descZh/descEn` (1-2 sentences), `missionZh/missionEn` (concrete key names, 2-3 sentences),
  `controlsZh/controlsEn` (HTML `<span><kbd>WASD</kbd> 移动</span>` snippets including the mouse AND gamepad, e.g. `<kbd>🎮 左摇杆</kbd>`).
- `hud()` fills the 3 metric boxes (Co-op: team score / combo-or-progress / objective count. PvP: your score or HP /
  rival score or HP / third stat) and the end modal fields. `baselineScore` is P1 score for PvP, team score for co-op.
  `rank`: co-op -> "S"|"A"|"B"|"C" by team score thresholds you tune against the heuristic; PvP -> "WIN"|"TIE"|"GG".
- `aiInput(idx)` = a competent scripted controller (mirror of the Python heuristic) returning a PlayerInput.
- Verify with `cd web; npx tsc --noEmit 2>&1 | Select-String "<yourfile>"` (other packs may be mid-edit; ignore their errors).
- PixiJS v8 gotchas: call `.moveTo(startX, startY)` right before `.arc(...)`; Graphics: shapes first, then `.fill()/.stroke()`;
  Y axis points down, so increasing angle rotates clockwise.

## Quality bar (the user will play every game)
- Understandable in 3 seconds with zero rules reading: landmarks labelled, goals visible, rank/verdict at the end.
- Real control variety (aim, dash, aim-and-click, tether, flippers...), not just WASD + one button.
- Distinct art direction per game (palette + silhouettes), drawn with Graphics or the Blender sprites.
- 45-60 s rounds; the scripted AI must be able to score but a human must be able to beat it.
- Original designs only (no copyrighted characters/logos); "inspired by" mechanics are fine.

## Deliverable report (final message to lead)
List files created, env ids, action encodings, heuristic vs random mean scores (so baselines can be seeded),
pytest result line, and `tsc` result for your files. Do NOT commit or push; the lead commits.
