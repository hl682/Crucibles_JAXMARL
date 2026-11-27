"""Measure real JAX Random vs Heuristic scores & vectorized throughput for all 32 envs.

Writes ``web/public/assets/baselines.json`` used by the Web Arcade's Human Baseline
Tracker & Human-Normalized Score (HNS) calibration panel.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp

from crucibles_jaxmarl.heuristics import _FLAGSHIP_HEURISTICS, _load_pack_heuristics
from crucibles_jaxmarl.registry import make, registered_envs

META: dict[str, dict[str, object]] = {
    "conveyor_workshop_v2": {"family": "workshop", "dimension": "2.5D", "isPvp": False},
    "crossbar_couriers_v2": {"family": "workshop", "dimension": "2.5D", "isPvp": False},
    "blast_arena_v2": {"family": "strategy", "dimension": "2.5D", "isPvp": True},
    "raycast_rovers_v2": {"family": "twinstick", "dimension": "2D", "isPvp": True},
    "orbital_tug_v2": {"family": "physics", "dimension": "2D", "isPvp": False},
    "fog_tactics_v2": {"family": "strategy", "dimension": "2.5D", "isPvp": True},
    "washwater_bistro_v2": {"family": "remaster", "dimension": "2.5D", "isPvp": False},
    "twin_lockway_v2": {"family": "remaster", "dimension": "2.5D", "isPvp": False},
    "mist_ctf_v2": {"family": "remaster", "dimension": "2.5D", "isPvp": True},
    "cavern_rescue_v2": {"family": "remaster", "dimension": "2.5D", "isPvp": False},
    "nail_and_hammer_v2": {"family": "platformer", "dimension": "2D", "isPvp": False},
    "sap_and_match_v2": {"family": "platformer", "dimension": "2D", "isPvp": False},
    "polarity_twins_v2": {"family": "platformer", "dimension": "2D", "isPvp": False},
    "fire_frost_temple_v2": {"family": "platformer", "dimension": "2D", "isPvp": False},
    "suroi_duel_v2": {"family": "twinstick", "dimension": "2D", "isPvp": True},
    "ricochet_tanks_v2": {"family": "twinstick", "dimension": "2.5D", "isPvp": True},
    "knights_archers_v2": {"family": "twinstick", "dimension": "2D", "isPvp": False},
    "neon_air_hockey_v2": {"family": "physics", "dimension": "2D", "isPvp": True},
    "tether_climbers_v2": {"family": "physics", "dimension": "2D", "isPvp": False},
    "pinball_coop_v2": {"family": "physics", "dimension": "2D", "isPvp": False},
    "corridor_lasertag_3d": {"family": "raycast", "dimension": "FPV", "isPvp": True},
    "vault_heist_3d": {"family": "raycast", "dimension": "FPV", "isPvp": False},
    "echo_bats_3d": {"family": "raycast", "dimension": "FPV", "isPvp": False},
    "prism_heist_25d": {"family": "raycast", "dimension": "2.5D", "isPvp": False},
    "sky_sumo_3d": {"family": "three3d", "dimension": "3D", "isPvp": True},
    "robo_soccer_3d": {"family": "three3d", "dimension": "3D", "isPvp": True},
    "hover_rescue_3d": {"family": "three3d", "dimension": "3D", "isPvp": False},
    "voxel_bridge_3d": {"family": "three3d", "dimension": "3D", "isPvp": False},
    "frontline_hex_v2": {"family": "strategy", "dimension": "2.5D", "isPvp": True},
    "coop_bastion_td_v2": {"family": "strategy", "dimension": "2.5D", "isPvp": False},
    "shepherd_pasture_v2": {"family": "strategy", "dimension": "2.5D", "isPvp": False},
    "drone_swarm_cmd_v2": {"family": "strategy", "dimension": "2.5D", "isPvp": True},
}


def measure_throughput(env, batch: int = 256, steps: int = 40) -> float:
    reset = jax.jit(jax.vmap(env.reset))
    step = jax.jit(jax.vmap(env.step))
    n_act = env.action_spaces["agent_0"].n
    _, st = reset(jax.random.split(jax.random.PRNGKey(1), batch))
    ks = jax.random.split(jax.random.PRNGKey(2), batch)
    acts = {
        "agent_0": jax.random.randint(jax.random.PRNGKey(3), (batch,), 0, n_act),
        "agent_1": jax.random.randint(jax.random.PRNGKey(4), (batch,), 0, n_act),
    }
    _, st, _, _, _ = step(ks, st, acts)
    jax.block_until_ready(st)
    t0 = time.perf_counter()
    for _ in range(steps):
        _, st, _, _, _ = step(ks, st, acts)
    jax.block_until_ready(st)
    return float((batch * steps) / max(time.perf_counter() - t0, 1e-6))


def eval_pack_env(env, heur_fn, is_pvp: bool, n_ep: int = 8) -> tuple[float, float]:
    n_act = env.action_spaces["agent_0"].n
    max_s = int(getattr(env, "max_steps", 600))

    def run_one(key, use_h: bool):
        k0, key = jax.random.split(key)
        _, st = env.reset(k0)

        def body(c, k):
            s, alive, tot = c
            ka, kb, ks = jax.random.split(k, 3)
            if use_h:
                a0 = heur_fn(s, 0, ka)
                a1 = jax.random.randint(kb, (), 0, n_act) if is_pvp else heur_fn(s, 1, kb)
            else:
                a0 = jax.random.randint(ka, (), 0, n_act)
                a1 = jax.random.randint(kb, (), 0, n_act)
            _, s2, r, d, _ = env.step_env(ks, s, {"agent_0": a0, "agent_1": a1})
            tot = tot + alive * r["agent_0"]
            alive2 = alive * (1.0 - d["__all__"].astype(jnp.float32))
            return (s2, alive2, tot), None

        (_, _, tot), _ = jax.lax.scan(
            body, (st, jnp.float32(1.0), jnp.float32(0.0)), jax.random.split(key, max_s)
        )
        return tot

    keys = jax.random.split(jax.random.PRNGKey(42), n_ep)
    r_mean = float(jax.jit(jax.vmap(lambda k: run_one(k, False)))(keys).mean())
    h_mean = float(jax.jit(jax.vmap(lambda k: run_one(k, True)))(keys).mean())
    return r_mean, h_mean


def eval_flagship_env(env, heur_fn, is_pvp: bool, n_ep: int = 3) -> tuple[float, float]:
    n_act = env.action_spaces["agent_0"].n
    max_s = min(int(getattr(env, "max_steps", 300)), 300)
    step_jit = jax.jit(env.step_env)

    def _run(use_h: bool) -> float:
        vals = []
        for ep in range(n_ep):
            key = jax.random.PRNGKey(100 + ep)
            key, kr = jax.random.split(key)
            _, st = env.reset(kr)
            tot = 0.0
            for _ in range(max_s):
                key, k0, k1, ks = jax.random.split(key, 4)
                if use_h:
                    a0 = jnp.int32(heur_fn(st, 0))
                    a1 = jax.random.randint(k1, (), 0, n_act) if is_pvp else jnp.int32(heur_fn(st, 1))
                else:
                    a0 = jax.random.randint(k0, (), 0, n_act)
                    a1 = jax.random.randint(k1, (), 0, n_act)
                _, st, r, d, _ = step_jit(ks, st, {"agent_0": a0, "agent_1": a1})
                tot += float(r["agent_0"])
                if bool(d["__all__"]):
                    break
            vals.append(tot)
        return float(sum(vals) / max(len(vals), 1))

    return _run(False), _run(True)


def main():
    pack_h = _load_pack_heuristics()
    out: dict[str, dict[str, object]] = {}
    for env_id in registered_envs():
        env = make(env_id)
        meta = META.get(env_id, {"family": "remaster", "dimension": "2D", "isPvp": False})
        is_pvp = bool(meta["isPvp"])
        sps = measure_throughput(env)
        if env_id in _FLAGSHIP_HEURISTICS:
            r_sc, h_sc = eval_flagship_env(env, _FLAGSHIP_HEURISTICS[env_id], is_pvp)
        else:
            r_sc, h_sc = eval_pack_env(env, pack_h[env_id], is_pvp)
        out[env_id] = {
            **meta,
            "randomScore": round(r_sc, 2),
            "heuristicScore": round(h_sc, 2),
            "stepsPerSec": int(round(sps)),
        }
        print(f"[{env_id}] random={r_sc:.2f} heuristic={h_sc:.2f} sps={sps:,.0f}")

    dest = Path(__file__).resolve().parent.parent / "web" / "public" / "assets" / "baselines.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps({"generatedAt": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "envs": out}, indent=2), encoding="utf-8")
    print(f"Saved {len(out)} env baselines -> {dest}")


if __name__ == "__main__":
    main()
