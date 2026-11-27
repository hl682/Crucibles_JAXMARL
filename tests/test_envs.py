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
from crucibles_jaxmarl.envs.blast_arena import (
    TILE_CRATE,
    TILE_EMPTY,
    TILE_POWER_BOMB,
    TILE_POWER_RANGE,
    TILE_POWER_SPEED,
    TILE_WALL,
)


@pytest.mark.parametrize("env_id", ["conveyor_workshop_v2", "crossbar_couriers_v2", "fog_tactics_v2", "orbital_tug_v2", "raycast_rovers_v2"])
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


def test_orbital_tug_physics_impulse_and_baumgarte():
    env = make("orbital_tug_v2")
    key = jax.random.PRNGKey(42)
    _, state = env.reset(key)

    # Set up direct horizontal collision:
    # Tug 0 at (9.0, 10.0) moving right at +4.0 m/s
    # Tug 1 safely far away at (2.0, 2.0)
    # Cargo at (10.0, 10.0) with zero velocity
    # Overlap delta = (0.5 + 1.2) - 1.0 = 0.7 > 0
    body_pos = jnp.array([[9.0, 10.0], [2.0, 2.0], [10.0, 10.0]], dtype=jnp.float32)
    body_vel = jnp.array([[4.0, 0.0], [0.0, 0.0], [0.0, 0.0]], dtype=jnp.float32)
    state = state.__class__(**{**state.__dict__, "body_pos": body_pos, "body_vel": body_vel})

    _, next_state, _, _, _ = env.step_env(
        key, state, {"agent_0": jnp.int32(0), "agent_1": jnp.int32(0)}
    )

    # Cargo must gain positive x velocity from Tug 0's impact
    assert float(next_state.body_vel[2, 0]) > 0.0
    # Tug 0 velocity must decrease significantly due to the heavy cargo inertia
    assert float(next_state.body_vel[0, 0]) < 4.0
    # Baumgarte projection must increase center-to-center distance away from overlap
    dx_after = float(next_state.body_pos[2, 0] - next_state.body_pos[0, 0])
    assert dx_after > 1.0


def test_orbital_tug_docking_and_scoring():
    env = make("orbital_tug_v2")
    key = jax.random.PRNGKey(101)
    _, state = env.reset(key)

    dock_pos = jnp.array([16.0, 16.0], dtype=jnp.float32)
    # Place cargo directly inside dock zone with near-complete docking progress
    body_pos = jnp.array([[12.0, 12.0], [13.0, 13.0], [16.0, 16.0]], dtype=jnp.float32)
    body_vel = jnp.zeros((3, 2), dtype=jnp.float32)
    state = state.__class__(
        **{
            **state.__dict__,
            "body_pos": body_pos,
            "body_vel": body_vel,
            "target_dock_pos": dock_pos,
            "docked_progress": jnp.float32(0.96),
        }
    )

    _, next_state, rews, _, info = env.step_env(
        key, state, {"agent_0": jnp.int32(0), "agent_1": jnp.int32(0)}
    )

    # Delivery should trigger: score increases and delivery count increments
    assert int(next_state.deliveries) == 1
    assert int(next_state.score) >= 25
    assert float(rews["agent_0"]) >= 20.0
    assert bool(next_state.docked)


def test_orbital_tug_boundary_clamping_and_restitution():
    env = make("orbital_tug_v2")
    key = jax.random.PRNGKey(7)
    _, state = env.reset(key)

    # Place Tug 0 near left wall moving left with negative velocity
    body_pos = jnp.array([[0.3, 10.0], [15.0, 15.0], [10.0, 10.0]], dtype=jnp.float32)
    body_vel = jnp.array([[-3.0, 0.0], [0.0, 0.0], [0.0, 0.0]], dtype=jnp.float32)
    state = state.__class__(**{**state.__dict__, "body_pos": body_pos, "body_vel": body_vel})

    _, next_state, _, _, _ = env.step_env(
        key, state, {"agent_0": jnp.int32(0), "agent_1": jnp.int32(0)}
    )

    # Position must be clamped inside arena >= radius (0.5)
    assert float(next_state.body_pos[0, 0]) >= 0.5
    # Velocity must reflect with restitution (positive x direction)
    assert float(next_state.body_vel[0, 0]) > 0.0


def test_blast_arena_contract_and_vmap():
    env_id = "blast_arena_v2"
    assert env_id in registered_envs()
    env = make(env_id)
    assert env.num_agents == 2
    assert env.agents == ["agent_0", "agent_1"]

    key = jax.random.PRNGKey(0)
    obs, state = env.reset(key)
    for agent in env.agents:
        assert env.observation_space(agent).contains(obs[agent])
        assert not jnp.any(jnp.isnan(obs[agent]))

    num_envs = 256
    keys = jax.random.split(key, num_envs)
    v_reset = jax.jit(jax.vmap(env.reset))
    v_step = jax.jit(jax.vmap(env.step))

    v_obs, v_state = v_reset(keys)
    assert v_obs["agent_0"].shape == (num_envs, env.obs_dim)

    # Rollout across 256 environments with random actions
    def rollout_step(carry, _):
        k, st = carry
        k, k_a0, k_a1, k_s = jax.random.split(k, 4)
        acts = {
            "agent_0": jax.random.randint(k_a0, (num_envs,), 0, 6),
            "agent_1": jax.random.randint(k_a1, (num_envs,), 0, 6),
        }
        sk = jax.random.split(k_s, num_envs)
        n_obs, n_st, rews, dones, info = v_step(sk, st, acts)
        return (k, n_st), (n_obs["agent_0"], rews["agent_0"], dones["__all__"])

    (_, final_st), (obs_tr, rew_tr, done_tr) = jax.lax.scan(
        rollout_step, (key, v_state), None, length=60
    )
    assert obs_tr.shape == (60, num_envs, env.obs_dim)
    assert not jnp.any(jnp.isnan(obs_tr))
    assert not jnp.any(jnp.isnan(rew_tr))


def test_blast_arena_motion_conflicts():
    env = make("blast_arena_v2")
    key = jax.random.PRNGKey(42)

    # 1. Same target arrival conflict -> both bounce back
    _, state = env.reset(key)
    state = state.__class__(
        **{**state.__dict__, "agent_pos": jnp.array([[1, 2], [1, 4]], dtype=jnp.int32)}
    )
    # Agent 0 moves down (Action 2) toward (1, 3); Agent 1 moves up (Action 1) toward (1, 3)
    _, next_state, _, _, _ = env.step_env(
        key, state, {"agent_0": jnp.int32(ACTION_DOWN), "agent_1": jnp.int32(ACTION_UP)}
    )
    assert jnp.all(next_state.agent_pos == state.agent_pos)

    # 2. Head-on swap conflict -> both bounce back
    state = state.__class__(
        **{**state.__dict__, "agent_pos": jnp.array([[1, 2], [1, 3]], dtype=jnp.int32)}
    )
    _, next_state, _, _, _ = env.step_env(
        key, state, {"agent_0": jnp.int32(ACTION_DOWN), "agent_1": jnp.int32(ACTION_UP)}
    )
    assert jnp.all(next_state.agent_pos == state.agent_pos)

    # 3. Moving into wall/crate -> blocked
    state = state.__class__(
        **{**state.__dict__, "agent_pos": jnp.array([[1, 1], [9, 9]], dtype=jnp.int32)}
    )
    # Agent 0 attempts to move left (Action 3) into outer wall (0, 1)
    _, next_state, _, _, _ = env.step_env(
        key, state, {"agent_0": jnp.int32(ACTION_LEFT), "agent_1": jnp.int32(0)}
    )
    assert jnp.all(next_state.agent_pos[0] == jnp.array([1, 1]))


def test_blast_arena_powerup_collection():
    env = make("blast_arena_v2")
    key = jax.random.PRNGKey(10)
    _, state = env.reset(key)

    # Place powerups on (2, 1), (3, 1), (4, 1)
    state = state.__class__(
        **{
            **state.__dict__,
            "grid": state.grid.at[1, 2]
            .set(TILE_POWER_BOMB)
            .at[1, 3]
            .set(TILE_POWER_RANGE)
            .at[1, 4]
            .set(TILE_POWER_SPEED),
            "agent_pos": jnp.array([[1, 1], [9, 9]], dtype=jnp.int32),
        }
    )

    # Pick up PowerBomb at (2, 1)
    _, state, rews, _, _ = env.step_env(
        key, state, {"agent_0": jnp.int32(ACTION_RIGHT), "agent_1": jnp.int32(0)}
    )
    assert float(rews["agent_0"]) == 0.5
    assert int(state.agent_max_bombs[0]) == 2
    assert int(state.agent_bombs_avail[0]) == 2
    assert int(state.grid[1, 2]) == TILE_EMPTY

    # Pick up PowerRange at (3, 1)
    _, state, rews, _, _ = env.step_env(
        key, state, {"agent_0": jnp.int32(ACTION_RIGHT), "agent_1": jnp.int32(0)}
    )
    assert float(rews["agent_0"]) == 0.5
    assert int(state.agent_range[0]) == 3
    assert int(state.grid[1, 3]) == TILE_EMPTY

    # Pick up PowerSpeed at (4, 1)
    _, state, rews, _, _ = env.step_env(
        key, state, {"agent_0": jnp.int32(ACTION_RIGHT), "agent_1": jnp.int32(0)}
    )
    assert float(rews["agent_0"]) == 0.5
    assert int(state.agent_speed[0]) == 2
    assert int(state.grid[1, 4]) == TILE_EMPTY


def test_blast_arena_bomb_placement_detonation_and_kills():
    env = make("blast_arena_v2")
    key = jax.random.PRNGKey(42)

    _, state = env.reset(key)
    empty_grid = jnp.where(state.grid == TILE_WALL, TILE_WALL, TILE_EMPTY)
    # Agent 0 at (1, 1), Agent 1 at (1, 3) (directly in line of fire)
    state = state.__class__(
        **{
            **state.__dict__,
            "grid": empty_grid,
            "agent_pos": jnp.array([[1, 1], [1, 3]], dtype=jnp.int32),
        }
    )

    # Step 1: Agent 0 places bomb at (1, 1)
    _, state, _, _, _ = env.step_env(
        key, state, {"agent_0": jnp.int32(ACTION_INTERACT), "agent_1": jnp.int32(0)}
    )
    assert bool(state.bomb_active[0])
    assert int(state.bomb_timer[0]) == 8
    assert int(state.agent_bombs_avail[0]) == 0

    # Step 2, 3, 4: Agent 0 escapes to safe haven (3, 2)
    _, state, _, _, _ = env.step_env(
        key, state, {"agent_0": jnp.int32(ACTION_RIGHT), "agent_1": jnp.int32(0)}
    )
    _, state, _, _, _ = env.step_env(
        key, state, {"agent_0": jnp.int32(ACTION_RIGHT), "agent_1": jnp.int32(0)}
    )
    _, state, _, _, _ = env.step_env(
        key, state, {"agent_0": jnp.int32(ACTION_DOWN), "agent_1": jnp.int32(0)}
    )
    assert jnp.all(state.agent_pos[0] == jnp.array([3, 2]))

    # Step until detonation (5 more steps: ticks down from 5 to 0)
    for t in range(4):
        _, state, _, _, _ = env.step_env(
            jax.random.fold_in(key, t), state, {"agent_0": jnp.int32(0), "agent_1": jnp.int32(0)}
        )
    # 5th step triggers detonation
    _, state, rews, dones, _ = env.step_env(
        jax.random.fold_in(key, 99), state, {"agent_0": jnp.int32(0), "agent_1": jnp.int32(0)}
    )
    assert not bool(state.bomb_active[0])
    assert int(state.agent_bombs_avail[0]) == 1  # Bomb capacity refunded!
    assert bool(state.agent_alive[0])             # Escaped safely
    assert not bool(state.agent_alive[1])         # Eliminated by blast
    assert float(rews["agent_0"]) == 10.0         # +10.0 kill reward
    assert float(rews["agent_1"]) == 0.0
    assert bool(dones["__all__"])                 # Episode terminated upon opponent elimination


def test_blast_arena_multi_degree_chain_detonation():
    """Verify fully transitive multi-degree chain detonation (B0 -> B1 -> B2)."""
    env = make("blast_arena_v2")
    key = jax.random.PRNGKey(42)
    _, state = env.reset(key)

    # Clean grid: preserve outer walls and pillars, clear other tiles
    empty_grid = jnp.where(state.grid == TILE_WALL, TILE_WALL, TILE_EMPTY)
    # Place a crate directly behind Bomb 2 at (6, 1)
    grid = empty_grid.at[1, 6].set(TILE_CRATE)

    # Set up a 3-bomb line: B0 at (1, 1) -> B1 at (3, 1) -> B2 at (5, 1)
    # All ranges = 2. Bomb 0 timer = 1 (explodes this tick), Bombs 1 and 2 timer = 5.
    # Agent 0 safe at (1, 9), Agent 1 at (5, 2) (directly adjacent to Bomb 2)
    bomb_pos = (
        jnp.zeros((8, 2), dtype=jnp.int32)
        .at[0].set(jnp.array([1, 1], dtype=jnp.int32))
        .at[1].set(jnp.array([3, 1], dtype=jnp.int32))
        .at[2].set(jnp.array([5, 1], dtype=jnp.int32))
    )
    bomb_timer = jnp.zeros((8,), dtype=jnp.int32).at[0].set(1).at[1].set(5).at[2].set(5)
    bomb_range = jnp.zeros((8,), dtype=jnp.int32).at[0].set(2).at[1].set(2).at[2].set(2)
    bomb_owner = jnp.zeros((8,), dtype=jnp.int32)
    bomb_active = jnp.zeros((8,), dtype=jnp.bool_).at[0].set(True).at[1].set(True).at[2].set(True)

    state = state.__class__(
        **{
            **state.__dict__,
            "grid": grid,
            "agent_pos": jnp.array([[1, 9], [5, 2]], dtype=jnp.int32),
            "agent_alive": jnp.array([True, True], dtype=jnp.bool_),
            "agent_bombs_avail": jnp.array([0, 1], dtype=jnp.int32),
            "agent_max_bombs": jnp.array([3, 1], dtype=jnp.int32),
            "bomb_pos": bomb_pos,
            "bomb_timer": bomb_timer,
            "bomb_range": bomb_range,
            "bomb_owner": bomb_owner,
            "bomb_active": bomb_active,
            "blast_grid": jnp.zeros((11, 11), dtype=jnp.int32),
        }
    )

    # Step with NOOP actions
    _, next_state, rews, dones, _ = env.step_env(
        key, state, {"agent_0": jnp.int32(0), "agent_1": jnp.int32(0)}
    )

    # Verify all 3 bombs chain detonated in a single tick
    assert not bool(next_state.bomb_active[0]), "Bomb 0 should have detonated"
    assert not bool(next_state.bomb_active[1]), "Bomb 1 should have chain detonated (degree 1)"
    assert not bool(next_state.bomb_active[2]), "Bomb 2 should have chain detonated (degree 2)"

    assert int(next_state.bomb_timer[0]) == 0
    assert int(next_state.bomb_timer[1]) == 0
    assert int(next_state.bomb_timer[2]) == 0

    # Verify bomb capacity refund for agent 0 (all 3 bombs refunded)
    assert int(next_state.agent_bombs_avail[0]) == 3

    # Verify crate behind Bomb 2 at (6, 1) was destroyed
    assert int(next_state.grid[1, 6]) != TILE_CRATE, "Crate behind Bomb 2 at (6, 1) should be destroyed"

    # Verify opponent behind Bomb 2 at (5, 2) was eliminated
    assert bool(next_state.agent_alive[0]), "Agent 0 should be safe at (1, 9)"
    assert not bool(next_state.agent_alive[1]), "Agent 1 at (5, 2) should be eliminated by Bomb 2 blast"

    # Verify rewards: 1.0 (crate) + 10.0 (opponent kill) = 11.0
    assert float(rews["agent_0"]) == 11.0
    assert float(rews["agent_1"]) == 0.0

    # Verify terminal condition
    assert bool(dones["__all__"]), "Game should be done upon opponent elimination"


