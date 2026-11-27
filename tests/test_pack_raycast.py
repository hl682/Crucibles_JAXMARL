"""Tests for Crucibles v2 batch-5 raycast pack (``crucibles_jaxmarl.envs.raycast_pack``)."""

from __future__ import annotations

import time

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from crucibles_jaxmarl.core import MultiAgentEnv
from crucibles_jaxmarl.envs import raycast_pack as rp
from crucibles_jaxmarl.envs.raycast_pack import PACK_ENVS, PACK_HEURISTICS

IDS = list(PACK_ENVS.keys())
PVP = {"corridor_lasertag_3d"}
N_EPISODES = 16


def test_exports():
    assert set(PACK_ENVS) == set(PACK_HEURISTICS) == {
        "corridor_lasertag_3d",
        "vault_heist_3d",
        "echo_bats_3d",
        "prism_heist_25d",
    }
    for cls in PACK_ENVS.values():
        assert issubclass(cls, MultiAgentEnv)


def test_maps_valid():
    n = 16
    for rows in (rp.LT_ROWS, rp.VAULT_ROWS, rp.BATS_ROWS, rp.PRISM_ROWS):
        assert len(rows) == n and all(len(r) == n for r in rows)
    g = np.asarray(rp.LT_GRID)
    assert (g == g[::-1]).all() and (g == g[:, ::-1]).all()  # symmetric maze (fair PvP)
    # spawns are on free cells and mutually reachable
    sp = np.asarray(rp.LT_SPAWN)
    for x, y in sp:
        assert g[int(y), int(x)] == 0
    tab = np.asarray(rp.LT_TABLE)
    a = int(sp[0][1]) * 16 + int(sp[0][0])
    b = int(sp[1][1]) * 16 + int(sp[1][0])
    assert tab[a, b] < 100
    # vault: core and exit reachable from spawn (gates passable)
    vt = np.asarray(rp.VT_TABLE)
    s = int(2.5 // 1 + 16 * (4.5 // 1))
    for tgt in (rp.VT_CORE_HOME, rp.VT_EXIT, rp.VT_TERM[0], rp.VT_TERM[1]):
        t = int(int(tgt[1]) * 16 + int(tgt[0]))
        assert vt[t, s] < 100
    # bats: both spawns reach the pad
    bt = np.asarray(rp.BT_TABLE)
    pad = int(int(rp.BT_PAD[1]) * 16 + int(rp.BT_PAD[0]))
    for p in np.asarray(rp.BT_SPAWN):
        assert bt[pad, int(p[1]) * 16 + int(p[0])] < 100


def test_raycaster_basic():
    grid = rp.LT_GRID
    d, code, side, cell = rp._cast_fov(grid, jnp.array([1.5, 7.5]), jnp.float32(0.0))
    assert d.shape == (64,) and code.shape == (64,)
    assert float(d.min()) > 0.0 and float(d.max()) <= rp.MAX_DIST + 1e-4
    # straight ahead: wall at x=6 (col 6 is '#') -> distance 4.5
    assert abs(float(d[31:33].mean()) - 4.5) < 0.2
    # accent walls are reported with code 2 (row 4 col 4 is '+')
    dd, cc, _, _ = rp._cast_dir(grid, jnp.array([4.5, 3.5]), jnp.array([0.0, 1.0]))
    assert int(cc) == 2 and abs(float(dd) - 0.5) < 1e-3


@pytest.mark.parametrize("env_id", IDS)
def test_spec_invariants(env_id):
    env = PACK_ENVS[env_id]()
    assert env.num_agents == 2 and env.agents == ["agent_0", "agent_1"]
    key = jax.random.PRNGKey(0)
    obs, state = env.reset(key)
    for a in env.agents:
        sp = env.observation_spaces[a]
        assert obs[a].shape == sp.shape and obs[a].dtype == jnp.float32
        assert bool(sp.contains(obs[a])), f"{env_id}: obs outside declared Box"
        assert env.action_spaces[a].n == 60
    acts = {a: env.action_spaces[a].sample(jax.random.PRNGKey(i)) for i, a in enumerate(env.agents)}
    obs2, state2, rew, dones, info = env.step_env(key, state, acts)
    obs3, state3, rew3, dones3, _ = env.step(key, state, acts)
    for a in env.agents:
        assert obs2[a].shape == obs[a].shape
        assert rew[a].dtype == jnp.float32 and rew[a].shape == ()
        assert dones[a].shape == () and dones["__all__"].dtype == jnp.bool_
        assert bool(env.observation_spaces[a].contains(obs3[a]))
    if env_id not in PVP:
        assert float(rew["agent_0"]) == float(rew["agent_1"])
    else:
        assert float(rew["agent_0"]) == -float(rew["agent_1"])


@pytest.mark.parametrize("env_id", IDS)
def test_jit_vmap_40_steps_nan_free(env_id):
    env = PACK_ENVS[env_id]()
    B = 64
    keys = jax.random.split(jax.random.PRNGKey(1), B)
    reset = jax.jit(jax.vmap(env.reset))
    step = jax.jit(jax.vmap(env.step))
    obs, state = reset(keys)
    for t in range(40):
        ks = jax.random.split(jax.random.PRNGKey(100 + t), B)
        acts = {
            a: jax.random.randint(jax.random.fold_in(ks[0], i), (B,), 0, 60) for i, a in enumerate(env.agents)
        }
        obs, state, rew, dones, _ = step(ks, state, acts)
        for a in env.agents:
            assert bool(jnp.all(jnp.isfinite(obs[a]))) and bool(jnp.all(jnp.isfinite(rew[a])))
    assert all(bool(jnp.all(jnp.isfinite(x.astype(jnp.float32)))) for x in jax.tree.leaves(state))


def _make_runner(env, pol0: str, pol1: str, n: int):
    h = PACK_HEURISTICS[env.name]
    T = env.max_steps

    def policy(kind, state, idx, key):
        if kind == "h":
            return h(state, idx, key)
        return jax.random.randint(key, (), 0, 60)

    def episode(key):
        k0, key = jax.random.split(key)
        _, s = env.reset(k0)

        def body(c, k):
            s, alive, tot = c
            ka, kb, ks = jax.random.split(k, 3)
            a0 = policy(pol0, s, 0, ka)
            a1 = policy(pol1, s, 1, kb)
            _, s2, r, d, info = env.step_env(ks, s, {"agent_0": a0, "agent_1": a1})
            tot = tot + alive * jnp.stack([r["agent_0"], r["agent_1"]])
            alive2 = alive * (1.0 - d["__all__"].astype(jnp.float32))
            return (s2, alive2, tot), (d["__all__"])

        keys = jax.random.split(key, T)
        (s, alive, tot), dn = jax.lax.scan(body, (s, jnp.float32(1.0), jnp.zeros(2, jnp.float32)), keys)
        return tot, jnp.any(dn), s

    return jax.jit(jax.vmap(episode))


@pytest.fixture(scope="module")
def results():
    return {}


@pytest.mark.parametrize("env_id", IDS)
def test_heuristic_beats_random(env_id, results):
    env = PACK_ENVS[env_id]()
    keys = jax.random.split(jax.random.PRNGKey(7), N_EPISODES)
    tot_r, fin_r, _ = _make_runner(env, "r", "r", N_EPISODES)(keys)
    if env_id in PVP:
        tot_h, fin_h, _ = _make_runner(env, "h", "r", N_EPISODES)(keys)
        assert bool(jnp.all(fin_h)) and bool(jnp.all(fin_r)), "episodes must finish with __all__"
        h0 = float(tot_h[:, 0].mean())
        r0 = float(tot_r[:, 0].mean())
        results[env_id] = (h0, r0)
        print(f"[{env_id}] heuristic(agent_0) mean={h0:.3f} random mean={r0:.3f}")
        assert h0 > r0
        assert h0 > 1.0  # clearly wins the duel
    else:
        # co-op: both agents scripted must clearly solve the level and beat random
        tot_hh, fin_hh, _ = _make_runner(env, "h", "h", N_EPISODES)(keys)
        assert bool(jnp.all(fin_hh)) and bool(jnp.all(fin_r)), "episodes must finish with __all__"
        hh = float(tot_hh[:, 0].mean())
        r0 = float(tot_r[:, 0].mean())
        results[env_id] = (hh, r0)
        print(f"[{env_id}] heuristic team mean={hh:.3f} random mean={r0:.3f}")
        assert hh > r0 + 2.0


@pytest.mark.parametrize("env_id", IDS)
def test_throughput_batch256(env_id):
    env = PACK_ENVS[env_id]()
    B = 256
    keys = jax.random.split(jax.random.PRNGKey(3), B)
    _, state = jax.jit(jax.vmap(env.reset))(keys)
    step = jax.jit(jax.vmap(env.step))
    acts = {a: jnp.zeros((B,), jnp.int32) + 6 for a in env.agents}
    out = step(keys, state, acts)
    jax.block_until_ready(out)
    t0 = time.time()
    n = 20
    for i in range(n):
        out = step(keys, state, acts)
    jax.block_until_ready(out)
    sps = n * B / (time.time() - t0)
    print(f"[{env_id}] {sps:.0f} env-steps/s at batch 256")
    assert sps > 10000
