"""Comprehensive unit and vectorized throughput test suite for Fog Tactics (v2)."""

from __future__ import annotations

import time
import jax
import jax.numpy as jnp
import pytest

from crucibles_jaxmarl import (
    ACTION_DOWN,
    ACTION_INTERACT,
    ACTION_LEFT,
    ACTION_NOOP,
    ACTION_RIGHT,
    ACTION_UP,
    FogTacticsEnv,
    FogTacticsState,
    fog_tactics_heuristic_action,
    make,
    registered_envs,
)
from crucibles_jaxmarl.envs.fog_tactics import (
    ACTION_ATTACK,
    ACTION_DASH,
    ACTION_HARVEST,
    ACTION_SHIELD,
    ARENA_H,
    ARENA_W,
    CD_ATTACK,
    CD_DASH,
    CD_SHIELD,
    MAX_CARGO,
    MAX_HP,
    MAX_SHIELD,
    SHIELD_BOOST,
)


def test_fog_tactics_registered_and_contract():
    assert "fog_tactics_v2" in registered_envs()
    env = make("fog_tactics_v2")
    assert env.num_agents == 2
    assert env.agents == ["agent_0", "agent_1"]

    key = jax.random.PRNGKey(123)
    obs, state = env.reset(key)

    assert isinstance(state, FogTacticsState)
    assert state.step_count == 0
    assert state.unit_pos.shape == (2, 2)
    assert bool(state.unit_alive[0]) and bool(state.unit_alive[1])

    for agent in env.agents:
        assert agent in obs
        assert obs[agent].shape == (env.obs_dim,)
        assert not jnp.any(jnp.isnan(obs[agent]))
        assert env.observation_space(agent).contains(obs[agent])
        assert env.action_space(agent).n == 9

    # Test step_env
    actions = {"agent_0": jnp.int32(ACTION_DOWN), "agent_1": jnp.int32(ACTION_UP)}
    next_obs, next_st, rewards, dones, info = env.step_env(key, state, actions)

    assert next_st.step_count == 1
    assert "agent_0" in rewards and "agent_1" in rewards
    assert "agent_0" in dones and "agent_1" in dones and "__all__" in dones
    assert not bool(dones["__all__"])
    assert "team0_score" in info and "team1_score" in info


def test_broadcast_fog_of_war_and_dynamic_masking():
    env = make("fog_tactics_v2")
    key = jax.random.PRNGKey(42)
    _, state = env.reset(key)

    # Initial positions: agent_0 (Team 0) at (2, 3), agent_1 (Team 1) at (13, 12)
    # Team 0 base at (2, 2), Team 1 base at (13, 13)
    team_vis = env._compute_team_vis(state.unit_pos, state.unit_alive, state.unit_team, state.base_pos)
    assert team_vis.shape == (2, ARENA_H, ARENA_W)

    # (2, 3) must be visible to Team 0 and NOT to Team 1
    assert bool(team_vis[0, 3, 2])
    assert not bool(team_vis[1, 3, 2])

    # (13, 12) must be visible to Team 1 and NOT to Team 0
    assert bool(team_vis[1, 12, 13])
    assert not bool(team_vis[0, 12, 13])

    # Dynamic observation masking test:
    obs = env._get_obs(state)
    obs_0 = obs["agent_0"]

    # Since agent_1 at (13, 12) is outside Team 0 FoW, its position in agent_0 obs MUST be masked to -1.0
    # Enemy features are located in obs_0:
    # 256 (FoW) + 8 (bases) + 16 (nodes) + 10 (friendly) = 290 offset
    enemy_pos_x = float(obs_0[290])
    enemy_pos_y = float(obs_0[291])
    assert enemy_pos_x == -1.0
    assert enemy_pos_y == -1.0

    # Now move agent_1 into Team 0's vision range (e.g. at (3, 3), adjacent to agent_0)
    revealed_st = state.__class__(
        **{
            **state.__dict__,
            "unit_pos": jnp.array([[2, 3], [3, 3]], dtype=jnp.int32),
        }
    )
    rev_obs = env._get_obs(revealed_st)
    rev_obs_0 = rev_obs["agent_0"]

    # Enemy at (3, 3) is now revealed in agent_0 observation!
    rev_enemy_pos_x = float(rev_obs_0[290])
    rev_enemy_pos_y = float(rev_obs_0[291])
    assert rev_enemy_pos_x == pytest.approx(3.0 / 15.0, abs=1e-4)
    assert rev_enemy_pos_y == pytest.approx(3.0 / 15.0, abs=1e-4)


def test_resource_harvesting_and_banking():
    env = make("fog_tactics_v2")
    key = jax.random.PRNGKey(77)
    _, state = env.reset(key)

    # Node 0 is at (3, 8) with initial capacity 10.
    # Place agent_0 at (3, 7) (adjacent to Node 0, |dx|+|dy| = 1) with 0 cargo.
    st_harvest = state.__class__(
        **{
            **state.__dict__,
            "unit_pos": jnp.array([[3, 7], [13, 12]], dtype=jnp.int32),
            "unit_cargo": jnp.array([0, 0], dtype=jnp.int32),
        }
    )

    # Agent 0 performs ACTION_HARVEST
    _, st_after_h, rews, _, _ = env.step_env(
        key,
        st_harvest,
        {"agent_0": jnp.int32(ACTION_HARVEST), "agent_1": jnp.int32(ACTION_NOOP)},
    )

    assert int(st_after_h.node_capacity[0]) == 9
    assert int(st_after_h.unit_cargo[0]) == 1
    assert float(rews["agent_0"]) >= 0.5  # Harvest reward

    # Now place agent_0 at (2, 3) (adjacent to Team 0 Base at (2, 2)) holding 1 cargo.
    st_bank = st_after_h.__class__(
        **{
            **st_after_h.__dict__,
            "unit_pos": jnp.array([[2, 3], [13, 12]], dtype=jnp.int32),
        }
    )

    # Agent 0 performs ACTION_HARVEST to deposit at base depot
    _, st_after_b, b_rews, _, b_info = env.step_env(
        key,
        st_bank,
        {"agent_0": jnp.int32(ACTION_HARVEST), "agent_1": jnp.int32(ACTION_NOOP)},
    )

    assert int(st_after_b.unit_cargo[0]) == 0
    assert int(st_after_b.base_resources[0]) == 1
    assert int(st_after_b.score[0]) == 10
    assert float(b_rews["agent_0"]) >= 2.0  # Banking delivery reward
    assert b_info["team0_resources"] == 1


def test_ability_cooldowns_dash_shield_attack():
    env = make("fog_tactics_v2")
    key = jax.random.PRNGKey(99)
    _, state = env.reset(key)

    # 1. Dash Ability: Facing DOWN (2), unit at (2, 3)
    st_dash = state.__class__(
        **{
            **state.__dict__,
            "unit_pos": jnp.array([[2, 3], [13, 12]], dtype=jnp.int32),
            "unit_dir": jnp.array([ACTION_DOWN, ACTION_UP], dtype=jnp.int32),
            "unit_cooldowns": jnp.zeros((2, 3), dtype=jnp.int32),
        }
    )

    _, st_dashed, _, _, _ = env.step_env(
        key,
        st_dash,
        {"agent_0": jnp.int32(ACTION_DASH), "agent_1": jnp.int32(ACTION_NOOP)},
    )

    # Dash moves 2 tiles down: (2, 3) -> (2, 5)
    assert int(st_dashed.unit_pos[0, 0]) == 2
    assert int(st_dashed.unit_pos[0, 1]) == 5
    # Dash cooldown set to CD_DASH = 3
    assert int(st_dashed.unit_cooldowns[0, 0]) == CD_DASH

    # Step again attempting DASH while on cooldown: move does not dash, cd decrements
    _, st_cd_wait, _, _, _ = env.step_env(
        key,
        st_dashed,
        {"agent_0": jnp.int32(ACTION_DASH), "agent_1": jnp.int32(ACTION_NOOP)},
    )
    assert int(st_cd_wait.unit_pos[0, 1]) == 5  # No position change
    assert int(st_cd_wait.unit_cooldowns[0, 0]) == CD_DASH - 1

    # 2. Shield Ability
    _, st_shielded, _, _, _ = env.step_env(
        key,
        st_cd_wait,
        {"agent_0": jnp.int32(ACTION_SHIELD), "agent_1": jnp.int32(ACTION_NOOP)},
    )
    assert int(st_shielded.unit_shield[0]) == SHIELD_BOOST
    assert int(st_shielded.unit_cooldowns[0, 1]) == CD_SHIELD

    # 3. Attack Ability: Place agent_1 at (2, 7) (dist = 2, in range R_ATTACK = 3)
    st_combat = st_shielded.__class__(
        **{
            **st_shielded.__dict__,
            "unit_pos": jnp.array([[2, 5], [2, 7]], dtype=jnp.int32),
            "unit_hp": jnp.array([100, 100], dtype=jnp.int32),
            "unit_shield": jnp.array([0, 10], dtype=jnp.int32),  # Target has 10 shield
            "unit_cooldowns": jnp.zeros((2, 3), dtype=jnp.int32),
        }
    )

    _, st_attacked, atk_rews, _, _ = env.step_env(
        key,
        st_combat,
        {"agent_0": jnp.int32(ACTION_ATTACK), "agent_1": jnp.int32(ACTION_NOOP)},
    )

    # 20 damage: target 10 shield absorbed completely -> 0 shield, remaining 10 dmg to HP -> 90 HP
    assert int(st_attacked.unit_shield[1]) == 0
    assert int(st_attacked.unit_hp[1]) == 90
    assert int(st_attacked.unit_cooldowns[0, 2]) == CD_ATTACK
    assert float(atk_rews["agent_0"]) > 0.0


def test_fog_tactics_4_agents():
    # 4-agent cooperative / competitive team configuration
    env = make("fog_tactics_v2", num_agents=4)
    assert env.num_agents == 4
    assert env.agents == ["agent_0", "agent_1", "agent_2", "agent_3"]

    key = jax.random.PRNGKey(101)
    obs, state = env.reset(key)

    assert state.unit_pos.shape == (4, 2)
    assert jnp.array_equal(state.unit_team, jnp.array([0, 0, 1, 1], dtype=jnp.int32))

    for ag in env.agents:
        assert ag in obs
        assert obs[ag].shape == (env.obs_dim,)

    # Shared team vision test:
    # Team 0 unit 0 is at (2, 3), Team 0 unit 1 is at (3, 2).
    # Both contribute to Team 0's FoW mask!
    team_vis = env._compute_team_vis(state.unit_pos, state.unit_alive, state.unit_team, state.base_pos)
    assert bool(team_vis[0, 3, 2])  # Visible from Unit 0
    assert bool(team_vis[0, 2, 3])  # Visible from Unit 1

    actions = {ag: jnp.int32(ACTION_NOOP) for ag in env.agents}
    next_obs, next_st, rews, dones, _ = env.step_env(key, state, actions)
    assert next_st.step_count == 1
    assert len(rews) == 4
    assert not bool(dones["__all__"])


def test_vectorized_vmap_rollout_and_throughput():
    env = make("fog_tactics_v2")
    num_envs = 256
    rollout_len = 100

    key = jax.random.PRNGKey(2026)
    keys = jax.random.split(key, num_envs)

    # JIT-compiled vectorized reset
    v_reset = jax.jit(jax.vmap(env.reset))
    v_obs, v_state = v_reset(keys)

    assert v_obs["agent_0"].shape == (num_envs, env.obs_dim)
    assert v_state.unit_pos.shape == (num_envs, 2, 2)

    v_step = jax.jit(jax.vmap(env.step))

    def scan_body(carry, _):
        k, st = carry
        k, k_a0, k_a1, k_s = jax.random.split(k, 4)
        acts = {
            "agent_0": jax.random.randint(k_a0, (num_envs,), 0, 9),
            "agent_1": jax.random.randint(k_a1, (num_envs,), 0, 9),
        }
        step_keys = jax.random.split(k_s, num_envs)
        n_obs, n_st, rews, dones, info = v_step(step_keys, st, acts)
        return (k, n_st), (n_obs["agent_0"], rews["agent_0"], dones["__all__"])

    run_scan = jax.jit(lambda k, s: jax.lax.scan(scan_body, (k, s), None, length=rollout_len))

    # Warmup compilation (same compiled rollout length so timing excludes XLA compile)
    (w_k, w_st), warmup_out = run_scan(key, v_state)
    warmup_out[0].block_until_ready()

    # Benchmark timed rollout
    t0 = time.perf_counter()
    (_, final_state), (obs_traj, rew_traj, done_traj) = run_scan(w_k, w_st)
    # Block until JAX execution completes
    final_pos = final_state.unit_pos.block_until_ready()
    elapsed = time.perf_counter() - t0

    total_steps = num_envs * rollout_len
    throughput = total_steps / elapsed

    print(f"\n[fog_tactics_v2] Throughput: {throughput:,.0f} steps/s (elapsed: {elapsed:.4f}s for {total_steps:,} steps)")

    assert not jnp.any(jnp.isnan(obs_traj))
    assert not jnp.any(jnp.isnan(rew_traj))
    assert throughput > 10_000, f"Throughput {throughput} steps/s fell below 10,000 steps/s requirement"


def test_heuristic_bot_skirmish_execution():
    env = make("fog_tactics_v2")
    key = jax.random.PRNGKey(555)
    _, state = env.reset(key)

    total_harvests = 0
    for t in range(60):
        a0 = fog_tactics_heuristic_action(state, 0)
        a1 = fog_tactics_heuristic_action(state, 1)

        step_k = jax.random.fold_in(key, t)
        _, state, rews, dones, info = env.step_env(
            step_k,
            state,
            {"agent_0": jnp.int32(a0), "agent_1": jnp.int32(a1)},
        )
        if bool(dones["__all__"]):
            break

    # Verify that agents actively navigated, mined, or scored points during the 60 steps
    combined_score = int(state.score[0] + state.score[1])
    combined_cargo = int(state.unit_cargo[0] + state.unit_cargo[1])
    combined_resources = int(state.base_resources[0] + state.base_resources[1])
    total_activity = combined_score + combined_cargo + combined_resources
    assert total_activity > 0, "Heuristic agents should successfully harvest or score minerals"
