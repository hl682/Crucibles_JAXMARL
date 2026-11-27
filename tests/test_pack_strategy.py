"""Tests for the strategy pack (frontline_hex_v2, coop_bastion_td_v2, shepherd_pasture_v2, drone_swarm_cmd_v2)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from crucibles_jaxmarl.envs.strategy_pack import PACK_ENVS, PACK_HEURISTICS

ENV_IDS = list(PACK_ENVS.keys())
PVP = {"frontline_hex_v2", "drone_swarm_cmd_v2"}
EPISODES = 16


def _rand_act(env, key, agent):
    return env.action_spaces[agent].sample(key)


def rollout(env_id: str, mode: str, episodes: int = EPISODES, seed: int = 0):
    """mode: 'heur' (agent_0 heuristic; partner heuristic for co-op, random for PvP),
    'random' (everyone random), 'hh' (heuristic vs heuristic, PvP only).

    Returns dict with mean agent_0 return, mean agent_1 return, finished fraction, info of the last step.
    """
    env = PACK_ENVS[env_id]()
    heur = PACK_HEURISTICS[env_id]
    coop = env_id not in PVP
    T = env.max_steps + 2

    def episode(key):
        k0, kr = jax.random.split(key)
        obs, st = env.reset(k0)

        def body(carry, k):
            st, ret0, ret1, alive_ep, finished = carry
            ka, kb, ks = jax.random.split(k, 3)
            if mode == "random":
                a0 = _rand_act(env, ka, "agent_0")
                a1 = _rand_act(env, kb, "agent_1")
            else:
                a0 = heur(st, 0, ka)
                if mode == "hh" or coop:
                    a1 = heur(st, 1, kb)
                else:
                    a1 = _rand_act(env, kb, "agent_1")
            obs, st2, rew, done, info = env.step(ks, st, {"agent_0": a0, "agent_1": a1})
            ret0 = ret0 + rew["agent_0"] * alive_ep
            ret1 = ret1 + rew["agent_1"] * alive_ep
            finished = finished | (done["__all__"] & (alive_ep > 0))
            alive_ep = alive_ep * (1.0 - done["__all__"].astype(jnp.float32))
            return (st2, ret0, ret1, alive_ep, finished), info

        init = (st, jnp.float32(0), jnp.float32(0), jnp.float32(1), jnp.bool_(False))
        (stf, r0, r1, _, fin), infos = jax.lax.scan(body, init, jax.random.split(kr, T))
        return r0, r1, fin, infos

    keys = jax.random.split(jax.random.PRNGKey(seed), episodes)
    r0, r1, fin, infos = jax.jit(jax.vmap(episode))(keys)
    return {
        "ret0": float(jnp.mean(r0)),
        "ret1": float(jnp.mean(r1)),
        "finished": float(jnp.mean(fin.astype(jnp.float32))),
        "r0": np.asarray(r0),
        "infos": infos,
    }


@pytest.mark.parametrize("env_id", ENV_IDS)
def test_basic_contract(env_id):
    env = PACK_ENVS[env_id]()
    assert env.num_agents == 2 and env.agents == ["agent_0", "agent_1"]
    obs, st = env.reset(jax.random.PRNGKey(0))
    for a in env.agents:
        sp = env.observation_spaces[a]
        assert obs[a].shape == sp.shape and obs[a].dtype == jnp.float32
        assert bool(sp.contains(obs[a]))
        assert env.action_spaces[a].n >= 18
    acts = {a: jnp.int32(1) for a in env.agents}
    obs2, st2, rew, done, info = env.step_env(jax.random.PRNGKey(1), st, acts)
    for a in env.agents:
        assert rew[a].shape == () and rew[a].dtype == jnp.float32
        assert bool(env.observation_spaces[a].contains(obs2[a]))
        assert done[a].shape == ()
    assert done["__all__"].dtype == jnp.bool_
    assert 600 >= env.max_steps >= 300


@pytest.mark.parametrize("env_id", ENV_IDS)
def test_jit_vmap_nan_free(env_id):
    env = PACK_ENVS[env_id]()
    n = 64
    rk = jax.vmap(env.reset)
    sk = jax.vmap(env.step)
    reset = jax.jit(rk)
    step = jax.jit(sk)
    keys = jax.random.split(jax.random.PRNGKey(3), n)
    obs, st = reset(keys)
    key = jax.random.PRNGKey(4)
    for _ in range(40):
        key, k1, k2, k3 = jax.random.split(key, 4)
        acts = {
            "agent_0": jax.random.randint(k1, (n,), 0, env.action_spaces["agent_0"].n),
            "agent_1": jax.random.randint(k2, (n,), 0, env.action_spaces["agent_1"].n),
        }
        obs, st, rew, done, info = step(jax.random.split(k3, n), st, acts)
        for a in env.agents:
            assert bool(jnp.all(jnp.isfinite(obs[a])))
            assert bool(jnp.all(jnp.isfinite(rew[a])))
    assert all(bool(jnp.all(jnp.isfinite(x.astype(jnp.float32)))) for x in jax.tree_util.tree_leaves(st))


@pytest.mark.parametrize("env_id", ENV_IDS)
def test_heuristic_beats_random_and_finishes(env_id):
    h = rollout(env_id, "heur")
    r = rollout(env_id, "random")
    assert h["finished"] == 1.0, "every heuristic episode must reach __all__"
    assert r["finished"] == 1.0
    assert h["ret0"] > r["ret0"], f"{env_id}: heuristic {h['ret0']:.3f} !> random {r['ret0']:.3f}"
    if env_id in PVP:
        assert h["ret0"] > 0.0
    print(f"{env_id}: heuristic {h['ret0']:.3f} random {r['ret0']:.3f}")


def test_hex_connected_and_symmetric():
    from crucibles_jaxmarl.envs import strategy_pack as sp

    assert sp.HEX_N == 61
    assert int(sp.DIST_CIT[0, int(sp.CIT[1])]) < 99
    assert int(jnp.max(jnp.where(sp.MOUNT, 0, sp.DIST_CIT[0]))) < 99
    assert int(jnp.max(jnp.where(sp.MOUNT, 0, sp.DIST_CIT[1]))) < 99


def test_td_path_and_waves():
    from crucibles_jaxmarl.envs import strategy_pack as sp

    assert sp.TD_L > 20 and sp.TD_NB + sp.TD_L == sp.TD_W * sp.TD_H
    assert sp.TD_M == sum(sp.TD_WAVES)
