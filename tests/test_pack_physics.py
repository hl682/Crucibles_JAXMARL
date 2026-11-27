"""Tests for the batch-4 physics pack (air hockey, tether climbers, pinball)."""

from __future__ import annotations

import time

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from crucibles_jaxmarl.envs.physics_pack import PACK_ENVS, PACK_HEURISTICS

ENV_IDS = sorted(PACK_ENVS)
PVP = {"neon_air_hockey_v2"}


def _random_action(env, agent: str, key):
    return env.action_spaces[agent].sample(key)


def rollout_returns(env_id: str, policy: str, n: int = 16, seed: int = 0, heur_agent: int = 0):
    """Roll out n episodes without auto-reset.

    policy "heuristic": `heur_agent` is driven by the heuristic, the other agent is random
    (co-op games: both agents use the heuristic). policy "random": both agents random.
    Returns (agent_0 return, agent_1 return, finished flags, final infos).
    """
    env = PACK_ENVS[env_id]()
    heur = PACK_HEURISTICS[env_id]
    coop = env_id not in PVP
    keys = jax.random.split(jax.random.PRNGKey(seed), n)
    _, st = jax.vmap(env.reset)(keys)

    def pick(i, s, k):
        if policy == "random" or (not coop and i != heur_agent):
            return _random_action(env, f"agent_{i}", k)
        return heur(s, i, k)

    def body(carry, k):
        s, ret, done = carry
        ks = jax.random.split(k, n * 3).reshape(n, 3, -1)
        a0 = jax.vmap(lambda ss, kk: pick(0, ss, kk))(s, ks[:, 0])
        a1 = jax.vmap(lambda ss, kk: pick(1, ss, kk))(s, ks[:, 1])
        _, s2, r, d, info = jax.vmap(env.step_env)(ks[:, 2], s, {"agent_0": a0, "agent_1": a1})
        live = (~done).astype(jnp.float32)
        ret = ret + jnp.stack([r["agent_0"] * live, r["agent_1"] * live], axis=-1)
        s2 = jax.tree.map(lambda old, new: jnp.where(done.reshape((-1,) + (1,) * (old.ndim - 1)), old, new), s, s2)
        done = done | d["__all__"]
        return (s2, ret, done), None

    run = jax.jit(
        lambda s0, k0: jax.lax.scan(
            body,
            (s0, jnp.zeros((n, 2), jnp.float32), jnp.zeros((n,), jnp.bool_)),
            jax.random.split(k0, env.max_steps),
        )[0]
    )
    s_end, ret, done = run(st, jax.random.PRNGKey(seed + 1000))
    return np.asarray(ret), np.asarray(done), s_end


@pytest.mark.parametrize("env_id", ENV_IDS)
def test_reset_step_shapes_and_spaces(env_id):
    env = PACK_ENVS[env_id]()
    assert env.num_agents == 2
    assert env.agents == ["agent_0", "agent_1"]
    obs, state = env.reset(jax.random.PRNGKey(0))
    assert hasattr(state, "tree_flatten")
    for a in env.agents:
        o = obs[a]
        assert o.shape == env.observation_spaces[a].shape
        assert o.dtype == jnp.float32
        assert bool(env.observation_spaces[a].contains(o))
    key = jax.random.PRNGKey(1)
    for _ in range(5):
        key, k1, k2, k3 = jax.random.split(key, 4)
        acts = {
            "agent_0": env.action_spaces["agent_0"].sample(k1),
            "agent_1": env.action_spaces["agent_1"].sample(k2),
        }
        obs, state, rew, done, _ = env.step(k3, state, acts)
        for a in env.agents:
            assert obs[a].shape == env.observation_spaces[a].shape
            assert bool(env.observation_spaces[a].contains(obs[a]))
            assert rew[a].shape == () and rew[a].dtype == jnp.float32
            assert done[a].shape == ()
        assert done["__all__"].dtype == jnp.bool_
    assert 600 <= env.max_steps <= 1500


@pytest.mark.parametrize("env_id", ENV_IDS)
def test_jit_vmap_batch64_nan_free(env_id):
    env = PACK_ENVS[env_id]()
    n = 64
    keys = jax.random.split(jax.random.PRNGKey(3), n)
    obs, state = jax.jit(jax.vmap(env.reset))(keys)
    vstep = jax.jit(jax.vmap(env.step))
    key = jax.random.PRNGKey(4)
    for _ in range(40):
        key, k1, k2, k3 = jax.random.split(key, 4)
        acts = {
            "agent_0": jax.vmap(env.action_spaces["agent_0"].sample)(jax.random.split(k1, n)),
            "agent_1": jax.vmap(env.action_spaces["agent_1"].sample)(jax.random.split(k2, n)),
        }
        obs, state, rew, done, _ = vstep(jax.random.split(k3, n), state, acts)
        for a in env.agents:
            assert bool(jnp.all(jnp.isfinite(obs[a])))
            assert bool(jnp.all(jnp.isfinite(rew[a])))
    leaves = jax.tree_util.tree_leaves(state)
    assert all(bool(jnp.all(jnp.isfinite(x.astype(jnp.float32)))) for x in leaves)


@pytest.mark.parametrize("env_id", ENV_IDS)
def test_heuristic_beats_random(env_id):
    n = 16
    h_ret, h_done, _ = rollout_returns(env_id, "heuristic", n=n, seed=11, heur_agent=0)
    r_ret, r_done, _ = rollout_returns(env_id, "random", n=n, seed=11)
    assert h_done.all() and r_done.all(), "episodes must terminate with __all__"
    if env_id in PVP:
        h1_ret, h1_done, _ = rollout_returns(env_id, "heuristic", n=n, seed=12, heur_agent=1)
        assert h1_done.all()
        h_mean = 0.5 * (h_ret[:, 0].mean() + h1_ret[:, 1].mean())
        r_mean = 0.5 * (r_ret[:, 0].mean() + r_ret[:, 1].mean())
        assert h_mean > r_mean + 1.0, (h_mean, r_mean)
    else:
        assert h_ret[:, 0].mean() > r_ret[:, 0].mean() + 5.0, (h_ret[:, 0].mean(), r_ret[:, 0].mean())


@pytest.mark.parametrize("env_id", ENV_IDS)
def test_throughput_batch256(env_id):
    env = PACK_ENVS[env_id]()
    n = 256
    keys = jax.random.split(jax.random.PRNGKey(5), n)
    _, state = jax.jit(jax.vmap(env.reset))(keys)
    vstep = jax.jit(jax.vmap(env.step))
    acts = {
        "agent_0": jnp.zeros((n,), jnp.int32),
        "agent_1": jnp.zeros((n,), jnp.int32),
    }
    ks = jax.random.split(jax.random.PRNGKey(6), n)
    out = vstep(ks, state, acts)
    jax.block_until_ready(out)
    iters = 20
    t0 = time.perf_counter()
    for i in range(iters):
        ks = jax.random.split(jax.random.PRNGKey(10 + i), n)
        out = vstep(ks, out[1], acts)
    jax.block_until_ready(out)
    sps = n * iters / (time.perf_counter() - t0)
    assert sps > 10_000, f"{env_id}: {sps:.0f} env-steps/s"
