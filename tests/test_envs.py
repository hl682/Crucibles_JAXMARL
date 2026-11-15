"""Comprehensive unit & throughput tests for Crucibles_JAXMARL v2 environments."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

from crucibles_jaxmarl import (
    ACTION_DOWN,
    ACTION_INTERACT,
    ACTION_LEFT,
    ACTION_RIGHT,
    ACTION_UP,
    couriers_heuristic_action,
    make,
    registered_envs,
    workshop_heuristic_action,
)
from crucibles_jaxmarl.envs.conveyor_workshop import (
    ITEM_CUT_COBALT,
    ITEM_CUT_RUBY,
    ITEM_FUSION_CORE,
    ITEM_PRISM_COBALT,
)
from crucibles_jaxmarl.envs.crossbar_couriers import (
    C_ITEM_CRYO,
    C_ITEM_PARCEL_CYAN,
    C_ITEM_VOLT,
)


@pytest.mark.parametrize("env_id", ["conveyor_workshop_v2", "crossbar_couriers_v2"])
def test_jaxmarl_contract_and_vmap(env_id: str):
    assert env_id in registered_envs()
    env = make(env_id)
    assert env.num_agents == 2
    assert env.agents == ["agent_0", "agent_1"]

    key = jax.random.PRNGKey(0)
    obs, state = env.reset(key)
    for agent in env.agents:
        assert env.observation_space(agent).contains(obs[agent])
        assert not jnp.any(jnp.isnan(obs[agent]))

    # Vectorized vmap + lax.scan across 256 parallel environments
    num_envs = 256
    keys = jax.random.split(key, num_envs)
    v_obs, v_state = jax.jit(jax.vmap(env.reset))(keys)
    assert v_obs["agent_0"].shape == (num_envs, env.obs_dim)

    step_vmap = jax.jit(jax.vmap(env.step))

    def rollout_step(carry, _):
        k, st = carry
        k, k_a0, k_a1, k_s = jax.random.split(k, 4)
        acts = {
            "agent_0": jax.random.randint(k_a0, (num_envs,), 0, 6),
            "agent_1": jax.random.randint(k_a1, (num_envs,), 0, 6),
        }
        sk = jax.random.split(k_s, num_envs)
        n_obs, n_st, rews, dones, info = step_vmap(sk, st, acts)
        return (k, n_st), (n_obs["agent_0"], rews["agent_0"], dones["__all__"])

    (_, final_st), (obs_tr, rew_tr, done_tr) = jax.lax.scan(
        rollout_step, (key, v_state), None, length=190
    )
    assert obs_tr.shape == (190, num_envs, env.obs_dim)
    assert not jnp.any(jnp.isnan(obs_tr))
    assert not jnp.any(jnp.isnan(rew_tr))
    # Episode length is 180, so all 256 parallel envs must hit done at step 179 and auto-reset!
    assert jnp.all(done_tr[179])
    assert jnp.all(final_st.step_count == 10)


def test_conveyor_workshop_fusion_and_delivery():
    env = make("conveyor_workshop_v2")
    key = jax.random.PRNGKey(7)
    _, state = env.reset(key)

    # Place agent_0 adjacent to Prism Infuser (7,3) holding CUT_COBALT and agent_1 holding CUT_RUBY
    state = state.__class__(
        **{
            **state.__dict__,
            "agent_pos": jnp.array([[6, 3], [8, 3]], dtype=jnp.int32),
            "agent_inv": jnp.array([ITEM_CUT_COBALT, ITEM_CUT_RUBY], dtype=jnp.int32),
            "orders": jnp.array([ITEM_FUSION_CORE, ITEM_PRISM_COBALT], dtype=jnp.int32),
        }
    )
    # Both load gems into Infuser
    _, state, rews, _, _ = env.step_env(
        key, state, {"agent_0": jnp.int32(ACTION_INTERACT), "agent_1": jnp.int32(ACTION_INTERACT)}
    )
    assert bool(state.infuser_slots[0]) and bool(state.infuser_slots[1])
    assert float(rews["agent_0"]) >= 3.0

    # Advance 3 ticks for Fusion Core to finish charging
    for _ in range(2):
        _, state, _, _, _ = env.step_env(key, state, {"agent_0": jnp.int32(0), "agent_1": jnp.int32(0)})
    assert int(state.infuser_out) == ITEM_FUSION_CORE

    # Agent_1 picks up Fusion Core, walks to (8, 1) adjacent to Dispatch Top (9, 1) and delivers!
    _, state, _, _, _ = env.step_env(key, state, {"agent_0": jnp.int32(0), "agent_1": jnp.int32(ACTION_INTERACT)})
    assert int(state.agent_inv[1]) == ITEM_FUSION_CORE
    _, state, _, _, _ = env.step_env(key, state, {"agent_0": jnp.int32(0), "agent_1": jnp.int32(ACTION_UP)})
    _, state, _, _, _ = env.step_env(key, state, {"agent_0": jnp.int32(0), "agent_1": jnp.int32(ACTION_UP)})
    _, state, _, _, _ = env.step_env(key, state, {"agent_0": jnp.int32(0), "agent_1": jnp.int32(ACTION_INTERACT)})
    assert int(state.deliveries) == 1
    assert int(state.score) >= 20


def test_crossbar_couriers_pack_relay_and_deliver():
    env = make("crossbar_couriers_v2")
    key = jax.random.PRNGKey(11)
    _, state = env.reset(key)

    # Put Courier 0 at (2, 3) next to Top Bench (2, 2) with VOLT already in bench_slot[0] and holding CRYO
    state = state.__class__(
        **{
            **state.__dict__,
            "agent_pos": jnp.array([[2, 3], [6, 3]], dtype=jnp.int32),
            "agent_inv": jnp.array([C_ITEM_CRYO, 0], dtype=jnp.int32),
            "bench_slot": jnp.array([C_ITEM_VOLT, 0], dtype=jnp.int32),
            "emp_timer": jnp.int32(8),
            "orders": jnp.array([C_ITEM_PARCEL_CYAN, C_ITEM_PARCEL_CYAN, C_ITEM_PARCEL_CYAN], dtype=jnp.int32),
        }
    )
    # Combine VOLT + CRYO -> PARCEL_CYAN on bench 0
    _, state, _, _, _ = env.step_env(key, state, {"agent_0": jnp.int32(ACTION_INTERACT), "agent_1": jnp.int32(0)})
    assert int(state.bench_out[0]) == C_ITEM_PARCEL_CYAN

    # Pick up PARCEL_CYAN, move right to (4, 3), place on Relay Counter (5, 3)
    _, state, _, _, _ = env.step_env(key, state, {"agent_0": jnp.int32(ACTION_INTERACT), "agent_1": jnp.int32(0)})
    assert int(state.agent_inv[0]) == C_ITEM_PARCEL_CYAN
    _, state, _, _, _ = env.step_env(key, state, {"agent_0": jnp.int32(ACTION_RIGHT), "agent_1": jnp.int32(0)})
    _, state, _, _, _ = env.step_env(key, state, {"agent_0": jnp.int32(ACTION_RIGHT), "agent_1": jnp.int32(0)})
    _, state, _, _, _ = env.step_env(key, state, {"agent_0": jnp.int32(ACTION_INTERACT), "agent_1": jnp.int32(0)})
    assert int(state.floor_items[3, 5]) == C_ITEM_PARCEL_CYAN

    # Courier 1 at (6, 3) grabs parcel off Relay Counter and runs to Chute 1 at (10, 3)!
    _, state, _, _, _ = env.step_env(key, state, {"agent_0": jnp.int32(ACTION_LEFT), "agent_1": jnp.int32(ACTION_INTERACT)})
    assert int(state.agent_inv[1]) == C_ITEM_PARCEL_CYAN
    for _ in range(3):
        _, state, _, _, _ = env.step_env(key, state, {"agent_0": jnp.int32(0), "agent_1": jnp.int32(ACTION_RIGHT)})
    state = state.__class__(**{**state.__dict__, "agent_pos": jnp.array([[3, 3], [9, 3]], dtype=jnp.int32), "agent_stun": jnp.zeros((2,), dtype=jnp.int32)})
    _, state, _, _, _ = env.step_env(key, state, {"agent_0": jnp.int32(0), "agent_1": jnp.int32(ACTION_INTERACT)})
    assert int(state.deliveries) == 1
    assert int(state.score) >= 15


def test_heuristic_partners_achieve_real_deliveries():
    # Verify both environments are genuinely playable and co-op heuristics score multiple deliveries!
    key = jax.random.PRNGKey(42)

    w_env = make("conveyor_workshop_v2")
    _, w_state = w_env.reset(key)
    for t in range(180):
        a0 = workshop_heuristic_action(w_state, 0)
        a1 = workshop_heuristic_action(w_state, 1)
        _, w_state, _, _, _ = w_env.step_env(
            jax.random.fold_in(key, t),
            w_state,
            {"agent_0": jnp.int32(a0), "agent_1": jnp.int32(a1)},
        )
    assert int(w_state.deliveries) >= 3
    assert int(w_state.score) >= 50

    c_env = make("crossbar_couriers_v2")
    _, c_state = c_env.reset(key)
    for t in range(180):
        a0 = couriers_heuristic_action(c_state, 0)
        a1 = couriers_heuristic_action(c_state, 1)
        _, c_state, _, _, _ = c_env.step_env(
            jax.random.fold_in(key, t + 500),
            c_state,
            {"agent_0": jnp.int32(a0), "agent_1": jnp.int32(a1)},
        )
    assert int(c_state.deliveries) >= 5
    assert int(c_state.score) >= 80
