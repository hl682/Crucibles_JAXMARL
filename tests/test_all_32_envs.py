"""Unified contract test verifying all 32 registered 2-player Pure-JAX environments."""

from __future__ import annotations

import time
import jax
import jax.numpy as jnp
import pytest

from crucibles_jaxmarl.registry import make, registered_envs


def test_registry_has_32_envs():
    envs = registered_envs()
    assert len(envs) == 32, f"Expected 32 registered envs, got {len(envs)}: {envs}"


@pytest.mark.parametrize("env_id", registered_envs())
def test_all_32_jit_vmap_and_throughput(env_id):
    env = make(env_id)
    assert env.num_agents == 2
    assert env.agents == ["agent_0", "agent_1"]

    obs0, st0 = env.reset(jax.random.PRNGKey(0))
    for a in env.agents:
        sp = env.observation_spaces[a]
        assert obs0[a].shape == sp.shape
        assert obs0[a].dtype == jnp.float32
        assert bool(sp.contains(obs0[a]))

    # Vectorized batch=64 x 40 steps NaN-free + throughput check
    n = 64
    reset = jax.jit(jax.vmap(env.reset))
    step = jax.jit(jax.vmap(env.step))
    obs, st = reset(jax.random.split(jax.random.PRNGKey(1), n))
    ks = jax.random.split(jax.random.PRNGKey(2), n)
    n_act = env.action_spaces["agent_0"].n
    acts = {
        "agent_0": jax.random.randint(jax.random.PRNGKey(3), (n,), 0, n_act),
        "agent_1": jax.random.randint(jax.random.PRNGKey(4), (n,), 0, n_act),
    }
    # Warmup compile
    obs, st, rew, _, _ = step(ks, st, acts)
    jax.block_until_ready(obs)

    t0 = time.perf_counter()
    for _ in range(40):
        obs, st, rew, _, _ = step(ks, st, acts)
    jax.block_until_ready(obs)
    sps = (n * 40) / max(time.perf_counter() - t0, 1e-6)

    for a in env.agents:
        assert bool(jnp.all(jnp.isfinite(obs[a])))
        assert bool(jnp.all(jnp.isfinite(rew[a])))
    assert sps > 10_000.0, f"{env_id}: throughput too low ({sps:.0f} steps/s)"
