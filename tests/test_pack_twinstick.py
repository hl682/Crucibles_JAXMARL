"""Contract, vmap/NaN, heuristic, and throughput tests for Batch 3 (twinstick_pack)."""

from __future__ import annotations

import time
import jax
import jax.numpy as jnp
import pytest

from crucibles_jaxmarl.envs.twinstick_pack import PACK_ENVS, PACK_HEURISTICS

ENV_IDS = list(PACK_ENVS.keys())
PVP = {"suroi_duel_v2", "ricochet_tanks_v2"}


@pytest.mark.parametrize("env_id", ENV_IDS)
def test_basic_contract(env_id):
    env = PACK_ENVS[env_id]()
    assert env.num_agents == 2 and env.agents == ["agent_0", "agent_1"]
    obs, st = env.reset(jax.random.PRNGKey(0))
    for a in env.agents:
        sp = env.observation_spaces[a]
        assert obs[a].shape == sp.shape and obs[a].dtype == jnp.float32
        assert bool(sp.contains(obs[a]))
    acts = {a: env.action_spaces[a].sample(jax.random.PRNGKey(i)) for i, a in enumerate(env.agents)}
    obs2, st2, rew, done, _ = env.step_env(jax.random.PRNGKey(1), st, acts)
    for a in env.agents:
        assert rew[a].shape == () and rew[a].dtype == jnp.float32
        assert bool(env.observation_spaces[a].contains(obs2[a]))
        assert done[a].shape == ()
    assert done["__all__"].dtype == jnp.bool_
    if env_id in PVP:
        assert float(rew["agent_0"]) == pytest.approx(-float(rew["agent_1"]))
    else:
        assert float(rew["agent_0"]) == pytest.approx(float(rew["agent_1"]))


@pytest.mark.parametrize("env_id", ENV_IDS)
def test_jit_vmap_batch64_nan_free(env_id):
    env = PACK_ENVS[env_id]()
    n = 64
    reset = jax.jit(jax.vmap(env.reset))
    step = jax.jit(jax.vmap(env.step))
    obs, st = reset(jax.random.split(jax.random.PRNGKey(2), n))
    key = jax.random.PRNGKey(3)
    for _ in range(40):
        key, k1, k2, k3 = jax.random.split(key, 4)
        acts = {
            "agent_0": jax.random.randint(k1, (n,), 0, env.action_spaces["agent_0"].n),
            "agent_1": jax.random.randint(k2, (n,), 0, env.action_spaces["agent_1"].n),
        }
        obs, st, rew, _, _ = step(jax.random.split(k3, n), st, acts)
        for a in env.agents:
            assert bool(jnp.all(jnp.isfinite(obs[a])))
            assert bool(jnp.all(jnp.isfinite(rew[a])))
    assert all(bool(jnp.all(jnp.isfinite(x.astype(jnp.float32)))) for x in jax.tree.leaves(st))


@pytest.mark.parametrize("env_id", ENV_IDS)
def test_heuristic_beats_random(env_id):
    env = PACK_ENVS[env_id]()
    heur = PACK_HEURISTICS[env_id]
    n_act = env.action_spaces["agent_0"].n

    def run_ep(key, mode_h: bool):
        k0, key = jax.random.split(key)
        _, st = env.reset(k0)

        def body(c, k):
            s, alive, tot = c
            k0, k1, ks = jax.random.split(k, 3)
            if mode_h:
                a0 = heur(s, 0, k0)
                a1 = jax.random.randint(k1, (), 0, n_act) if env_id in PVP else heur(s, 1, k1)
            else:
                a0 = jax.random.randint(k0, (), 0, n_act)
                a1 = jax.random.randint(k1, (), 0, n_act)
            _, s2, r, d, _ = env.step_env(ks, s, {"agent_0": a0, "agent_1": a1})
            tot = tot + alive * r["agent_0"]
            alive2 = alive * (1.0 - d["__all__"].astype(jnp.float32))
            return (s2, alive2, tot), d["__all__"]

        (_, _, tot), dns = jax.lax.scan(
            body, (st, jnp.float32(1.0), jnp.float32(0.0)), jax.random.split(key, env.max_steps)
        )
        return tot, jnp.any(dns)

    keys = jax.random.split(jax.random.PRNGKey(9), 16)
    h_ret, h_fin = jax.jit(jax.vmap(lambda k: run_ep(k, True)))(keys)
    r_ret, r_fin = jax.jit(jax.vmap(lambda k: run_ep(k, False)))(keys)
    assert bool(jnp.all(h_fin)) and bool(jnp.all(r_fin))
    assert float(h_ret.mean()) > float(r_ret.mean()) + 5.0, (float(h_ret.mean()), float(r_ret.mean()))


@pytest.mark.parametrize("env_id", ENV_IDS)
def test_throughput_batch256(env_id):
    env = PACK_ENVS[env_id]()
    n = 256
    _, st = jax.jit(jax.vmap(env.reset))(jax.random.split(jax.random.PRNGKey(11), n))
    vstep = jax.jit(jax.vmap(env.step))
    acts = {"agent_0": jnp.zeros((n,), jnp.int32), "agent_1": jnp.zeros((n,), jnp.int32)}
    ks = jax.random.split(jax.random.PRNGKey(12), n)
    _, st, _, _, _ = vstep(ks, st, acts)
    jax.block_until_ready(st)
    t0 = time.perf_counter()
    for _ in range(30):
        _, st, _, _, _ = vstep(ks, st, acts)
    jax.block_until_ready(st)
    sps = (n * 30) / max(time.perf_counter() - t0, 1e-6)
    assert sps > 10_000.0, f"{env_id}: {sps:.0f} steps/s"
