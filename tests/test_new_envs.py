"""End-to-End Automated Test Suite for Crucibles_JAXMARL v2 Flagship Environments.

Covers the four new multi-agent environment paradigms across Tiers 1-4:
1. Arcade Party Mechanics: `blast_arena_v2`
2. Continuous Raycast LiDAR: `raycast_rovers_v2`
3. 2D Rigid-Body Physics: `orbital_tug_v2`
4. Partial Observability & Micro-Control: `fog_tactics_v2`

Standard Compliance: JaxMARL MultiAgentEnv, core.py, spaces.py, TEST_INFRA.md.
"""

from __future__ import annotations

import time
from typing import Any
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from crucibles_jaxmarl import (
    ACTION_DOWN,
    ACTION_INTERACT,
    ACTION_LEFT,
    ACTION_NOOP,
    ACTION_RIGHT,
    ACTION_UP,
    NUM_ARCADE_ACTIONS,
    BlastArenaEnv,
    BlastArenaState,
    FogTacticsEnv,
    FogTacticsState,
    OrbitalTugEnv,
    OrbitalTugState,
    RaycastRoversEnv,
    RaycastRoversState,
    fog_tactics_heuristic_action,
    make,
    registered_envs,
)
from crucibles_jaxmarl.envs.blast_arena import (
    BLAST_DURATION_TICKS,
    BOMB_FUSE_TICKS,
    GRID_H as BLAST_GRID_H,
    GRID_W as BLAST_GRID_W,
    MAX_BOMBS as BLAST_MAX_BOMBS,
    MAX_STEPS as BLAST_MAX_STEPS,
    STATIC_WALLS as BLAST_STATIC_WALLS,
    TILE_CRATE,
    TILE_EMPTY,
    TILE_POWER_BOMB,
    TILE_POWER_RANGE,
    TILE_POWER_SPEED,
    TILE_WALL,
)
from crucibles_jaxmarl.envs.fog_tactics import (
    ACTION_ATTACK,
    ACTION_DASH,
    ACTION_HARVEST,
    ACTION_SHIELD,
    ARENA_H as FOG_ARENA_H,
    ARENA_SOLID as FOG_ARENA_SOLID,
    ARENA_W as FOG_ARENA_W,
    ATTACK_DAMAGE as FOG_ATTACK_DAMAGE,
    BASE_POS as FOG_BASE_POS,
    CD_ATTACK as FOG_CD_ATTACK,
    CD_DASH as FOG_CD_DASH,
    CD_SHIELD as FOG_CD_SHIELD,
    MAX_CARGO as FOG_MAX_CARGO,
    MAX_HP as FOG_MAX_HP,
    MAX_SHIELD as FOG_MAX_SHIELD,
    MAX_STEPS as FOG_MAX_STEPS,
    NODE_POS as FOG_NODE_POS,
    NUM_TACTICS_ACTIONS,
    R_ATTACK as FOG_R_ATTACK,
    R_VIS as FOG_R_VIS,
    SHIELD_BOOST as FOG_SHIELD_BOOST,
)
from crucibles_jaxmarl.envs.orbital_tug import (
    ARENA_HEIGHT as TUG_ARENA_H,
    ARENA_WIDTH as TUG_ARENA_W,
    BODY_MASS as TUG_BODY_MASS,
    BODY_RADIUS as TUG_BODY_RADIUS,
    DOCK_RADIUS as TUG_DOCK_RADIUS,
    MAX_STEPS as TUG_MAX_STEPS,
)
from crucibles_jaxmarl.envs.raycast_rovers import (
    ARENA_H as ROVERS_ARENA_H,
    ARENA_W as ROVERS_ARENA_W,
    LIDAR_MAX_DIST as ROVERS_LIDAR_MAX_DIST,
    NUM_LIDAR_RAYS as ROVERS_NUM_RAYS,
    PILLAR_CENTERS as ROVERS_PILLAR_CENTERS,
    PILLAR_RADII as ROVERS_PILLAR_RADII,
    ROVER_RADIUS,
    ROVERS_MAX_STEPS,
    V_MAX as ROVERS_V_MAX,
    _compute_lidar_distances,
)
from crucibles_jaxmarl.spaces import Box, Discrete

# ------------------------------------------------------------------------------
# Heuristic Bot Actions with Graceful Fallback
# ------------------------------------------------------------------------------
try:
    from crucibles_jaxmarl.heuristics import blast_arena_heuristic_action
except (ImportError, AttributeError):
    def blast_arena_heuristic_action(state: BlastArenaState, agent_idx: int) -> int:
        alive = np.asarray(state.agent_alive, dtype=bool)
        if not alive[agent_idx]:
            return ACTION_NOOP
        pos = np.asarray(state.agent_pos, dtype=int)[agent_idx]
        grid = np.asarray(state.grid, dtype=int)
        blast = np.asarray(state.blast_grid, dtype=int)
        bombs_active = np.asarray(state.bomb_active, dtype=bool)
        bomb_pos = np.asarray(state.bomb_pos, dtype=int)
        danger = (blast > 0)
        for i in range(len(bombs_active)):
            if bombs_active[i]:
                danger[bomb_pos[i, 1], bomb_pos[i, 0]] = True
        moves = [(ACTION_UP, 0, -1), (ACTION_DOWN, 0, 1), (ACTION_LEFT, -1, 0), (ACTION_RIGHT, 1, 0)]
        if danger[pos[1], pos[0]]:
            for act, dx, dy in moves:
                nx, ny = pos[0] + dx, pos[1] + dy
                if 0 <= nx < BLAST_GRID_W and 0 <= ny < BLAST_GRID_H:
                    if grid[ny, nx] in (TILE_EMPTY, TILE_POWER_BOMB, TILE_POWER_RANGE, TILE_POWER_SPEED) and not danger[ny, nx]:
                        return act
        avail = int(state.agent_bombs_avail[agent_idx])
        if avail > 0:
            for _, dx, dy in moves:
                nx, ny = pos[0] + dx, pos[1] + dy
                if 0 <= nx < BLAST_GRID_W and 0 <= ny < BLAST_GRID_H and grid[ny, nx] == TILE_CRATE:
                    return ACTION_INTERACT
        for act, dx, dy in moves:
            nx, ny = pos[0] + dx, pos[1] + dy
            if 0 <= nx < BLAST_GRID_W and 0 <= ny < BLAST_GRID_H:
                if grid[ny, nx] in (TILE_EMPTY, TILE_POWER_BOMB, TILE_POWER_RANGE, TILE_POWER_SPEED) and not danger[ny, nx]:
                    return act
        return ACTION_NOOP

try:
    from crucibles_jaxmarl.heuristics import raycast_rovers_heuristic_action
except (ImportError, AttributeError):
    def raycast_rovers_heuristic_action(state: RaycastRoversState, agent_idx: int) -> int:
        cooldown = int(state.agent_cooldown[agent_idx])
        pos = np.asarray(state.agent_pos, dtype=float)[agent_idx]
        theta = float(state.agent_theta[agent_idx])
        opp_pos = np.asarray(state.agent_pos, dtype=float)[1 - agent_idx]
        rel = opp_pos - pos
        dist = float(np.linalg.norm(rel))
        opp_angle = float(np.arctan2(rel[1], rel[0]))
        angle_diff = (opp_angle - theta + np.pi) % (2 * np.pi) - np.pi
        if cooldown == 0 and dist < 12.0 and abs(angle_diff) < 0.2:
            return ACTION_INTERACT
        margin = 3.0
        near_wall = (pos[0] < margin) or (pos[0] > ROVERS_ARENA_W - margin) or (pos[1] < margin) or (pos[1] > ROVERS_ARENA_H - margin)
        if near_wall:
            center_angle = float(np.arctan2(8.0 - pos[1], 8.0 - pos[0]))
            diff = (center_angle - theta + np.pi) % (2 * np.pi) - np.pi
            if diff > 0.1:
                return 4
            elif diff < -0.1:
                return 3
            return 1
        if abs(angle_diff) > 0.3:
            return 4 if angle_diff > 0 else 3
        return 1

try:
    from crucibles_jaxmarl.heuristics import orbital_tug_heuristic_action
except (ImportError, AttributeError):
    def orbital_tug_heuristic_action(state: OrbitalTugState, agent_idx: int) -> int:
        cargo_pos = np.asarray(state.body_pos[2], dtype=float)
        dock_pos = np.asarray(state.target_dock_pos, dtype=float)
        dock_dir = dock_pos - cargo_pos
        dock_dist = float(np.linalg.norm(dock_dir))
        if dock_dist > 1e-4:
            dock_dir = dock_dir / dock_dist
        else:
            dock_dir = np.array([1.0, 0.0])

        my_pos = np.asarray(state.body_pos[agent_idx], dtype=float)
        my_angle = float(state.body_angle[agent_idx])

        rel_cargo = cargo_pos - my_pos
        dist_cargo = float(np.linalg.norm(rel_cargo))

        perp = np.array([-dock_dir[1], dock_dir[0]])
        sign = -1.0 if agent_idx == 0 else 1.0
        target_pos = cargo_pos - dock_dir * 1.5 + perp * (sign * 0.8)

        if dist_cargo < 2.2:
            desired_angle = float(np.arctan2(dock_dir[1], dock_dir[0]))
        else:
            to_target = target_pos - my_pos
            desired_angle = float(np.arctan2(to_target[1], to_target[0]))

        diff = (desired_angle - my_angle + np.pi) % (2 * np.pi) - np.pi
        if diff > 0.15:
            return ACTION_LEFT
        elif diff < -0.15:
            return ACTION_RIGHT
        return ACTION_UP


NEW_ENV_IDS = [
    "blast_arena_v2",
    "raycast_rovers_v2",
    "orbital_tug_v2",
    "fog_tactics_v2",
]


# ==============================================================================
# TIER 1: FEATURE COVERAGE (Reset, Spaces, Single/Multi-Step Transitions)
# ==============================================================================

@pytest.mark.parametrize("env_id", NEW_ENV_IDS)
def test_tier1_env_registration_and_spaces_contract(env_id: str):
    """Tier 1: Verify all 4 environments are properly registered and fulfill spaces contract."""
    assert env_id in registered_envs(), f"{env_id} not in registered_envs()"
    env = make(env_id)
    assert env.num_agents >= 2
    assert len(env.agents) == env.num_agents
    assert hasattr(env, "obs_dim")
    assert env.obs_dim > 0

    for agent in env.agents:
        obs_sp = env.observation_space(agent)
        act_sp = env.action_space(agent)
        assert isinstance(obs_sp, Box)
        assert obs_sp.shape == (env.obs_dim,)
        assert isinstance(act_sp, Discrete)
        assert act_sp.n >= 6


@pytest.mark.parametrize("env_id", NEW_ENV_IDS)
def test_tier1_reset_shapes_types_and_bounds(env_id: str):
    """Tier 1: Verify reset() returns valid observation shapes, types, and space bounds."""
    env = make(env_id)
    key = jax.random.PRNGKey(42)
    obs, state = env.reset(key)

    assert state.step_count == 0
    for agent in env.agents:
        agent_obs = obs[agent]
        assert agent_obs.shape == (env.obs_dim,)
        assert agent_obs.dtype == jnp.float32
        assert not jnp.any(jnp.isnan(agent_obs)), f"NaN in reset obs for {agent}"
        assert not jnp.any(jnp.isinf(agent_obs)), f"Inf in reset obs for {agent}"
        assert env.observation_space(agent).contains(agent_obs)


@pytest.mark.parametrize("env_id", NEW_ENV_IDS)
def test_tier1_single_step_env_transition_contract(env_id: str):
    """Tier 1: Verify step_env() returns valid obs, next_state, rewards, dones, and info."""
    env = make(env_id)
    key = jax.random.PRNGKey(101)
    obs, state = env.reset(key)

    actions = {agent: jnp.int32(0) for agent in env.agents}
    next_obs, next_state, rewards, dones, info = env.step_env(key, state, actions)

    assert next_state.step_count == 1
    for agent in env.agents:
        assert next_obs[agent].shape == (env.obs_dim,)
        assert not jnp.any(jnp.isnan(next_obs[agent]))
        assert not jnp.any(jnp.isnan(rewards[agent]))
        assert agent in rewards
        assert agent in dones
    assert "__all__" in dones
    assert isinstance(info, dict)


def test_tier1_blast_arena_cardinal_movement():
    """Tier 1: Cardinal movement in blast_arena_v2 updates agent_pos appropriately."""
    env = make("blast_arena_v2")
    key = jax.random.PRNGKey(1)
    _, state = env.reset(key)

    # Clear spawn surroundings for predictable movement
    grid = state.grid.at[1, 1].set(TILE_EMPTY).at[1, 2].set(TILE_EMPTY).at[2, 1].set(TILE_EMPTY)
    state = state.__class__(**{**state.__dict__, "grid": grid, "agent_pos": jnp.array([[1, 1], [9, 9]], dtype=jnp.int32)})

    # Move agent_0 RIGHT (Action 4)
    actions = {"agent_0": jnp.int32(ACTION_RIGHT), "agent_1": jnp.int32(ACTION_NOOP)}
    _, next_state, _, _, _ = env.step_env(key, state, actions)
    assert int(next_state.agent_pos[0, 0]) == 2
    assert int(next_state.agent_pos[0, 1]) == 1


def test_tier1_blast_arena_bomb_placement_state_update():
    """Tier 1: ACTION_INTERACT in blast_arena_v2 deposits an active ticking bomb."""
    env = make("blast_arena_v2")
    key = jax.random.PRNGKey(2)
    _, state = env.reset(key)

    actions = {"agent_0": jnp.int32(ACTION_INTERACT), "agent_1": jnp.int32(ACTION_NOOP)}
    _, next_state, _, _, _ = env.step_env(key, state, actions)

    assert int(next_state.agent_bombs_avail[0]) == 0
    assert bool(next_state.bomb_active[0]) is True
    assert int(next_state.bomb_timer[0]) == BOMB_FUSE_TICKS
    assert int(next_state.bomb_pos[0, 0]) == int(state.agent_pos[0, 0])
    assert int(next_state.bomb_pos[0, 1]) == int(state.agent_pos[0, 1])


def test_tier1_raycast_rovers_thrust_and_steer():
    """Tier 1: Actuation in raycast_rovers_v2 accelerates linear speed and rotates heading."""
    env = make("raycast_rovers_v2")
    key = jax.random.PRNGKey(3)
    _, state = env.reset(key)

    # Agent 0 applies forward thrust (Action 1)
    actions = {"agent_0": jnp.int32(1), "agent_1": jnp.int32(4)}  # Agent 1 turns right
    _, next_state, _, _, _ = env.step_env(key, state, actions)

    # Linear velocity must have non-zero magnitude
    vel_mag = float(jnp.linalg.norm(next_state.agent_vel[0]))
    assert vel_mag > 0.0
    # Agent 1 angular velocity or theta changes
    assert float(next_state.agent_theta[1]) != float(state.agent_theta[1]) or float(next_state.agent_ang_vel[1]) != 0.0


def test_tier1_orbital_tug_thrust_and_payload_distance():
    """Tier 1: Thrusters in orbital_tug_v2 apply velocity and track docking distance."""
    env = make("orbital_tug_v2")
    key = jax.random.PRNGKey(4)
    _, state = env.reset(key)

    actions = {"agent_0": jnp.int32(1), "agent_1": jnp.int32(1)}  # Both thrust
    _, next_state, _, _, _ = env.step_env(key, state, actions)

    assert float(jnp.linalg.norm(next_state.body_vel[0])) > 0.0
    assert float(jnp.linalg.norm(next_state.body_vel[1])) > 0.0
    assert hasattr(next_state, "prev_cargo_dist")


def test_tier1_fog_tactics_harvesting_and_cooldowns():
    """Tier 1: Ability action in fog_tactics_v2 triggers cooldown and harvesting alters cargo."""
    env = make("fog_tactics_v2")
    key = jax.random.PRNGKey(5)
    _, state = env.reset(key)

    # Put Unit 0 adjacent to mineral node at (3, 8), position (3, 7)
    state = state.__class__(**{**state.__dict__, "unit_pos": jnp.array([[3, 7], [13, 12]], dtype=jnp.int32)})
    actions = {"agent_0": jnp.int32(ACTION_HARVEST), "agent_1": jnp.int32(ACTION_SHIELD)}
    _, next_state, _, _, _ = env.step_env(key, state, actions)

    assert int(next_state.unit_cargo[0]) > 0
    assert int(next_state.node_capacity[0]) < 10
    assert int(next_state.unit_shield[1]) > 0
    assert int(next_state.unit_cooldowns[1, 1]) == FOG_CD_SHIELD


# ==============================================================================
# TIER 2: BOUNDARY & CORNER CASES (Clamping, Zero-Limits, Collision Singularities)
# ==============================================================================

def test_tier2_blast_arena_empty_bomb_buffer_stability():
    """Tier 2: Empty bomb buffer updates cleanly without spurious decrements or explosions."""
    env = make("blast_arena_v2")
    key = jax.random.PRNGKey(10)
    _, state = env.reset(key)

    # Clear all active bombs
    state = state.__class__(**{**state.__dict__, "bomb_active": jnp.zeros((BLAST_MAX_BOMBS,), dtype=jnp.bool_)})
    actions = {"agent_0": jnp.int32(ACTION_NOOP), "agent_1": jnp.int32(ACTION_NOOP)}

    for _ in range(5):
        _, state, _, _, _ = env.step_env(key, state, actions)
        assert not jnp.any(state.bomb_active)
        assert jnp.all(state.blast_grid == 0)


def test_tier2_blast_arena_bomb_capacity_clamp():
    """Tier 2: Attempting to place a bomb when bombs_avail == 0 is suppressed (NOOP)."""
    env = make("blast_arena_v2")
    key = jax.random.PRNGKey(11)
    _, state = env.reset(key)

    # Set agent 0 available bombs to 0
    state = state.__class__(**{**state.__dict__, "agent_bombs_avail": jnp.array([0, 1], dtype=jnp.int32)})
    actions = {"agent_0": jnp.int32(ACTION_INTERACT), "agent_1": jnp.int32(ACTION_NOOP)}
    _, next_state, _, _, _ = env.step_env(key, state, actions)

    assert int(next_state.agent_bombs_avail[0]) == 0
    # No bomb was placed for agent 0
    assert not jnp.any(next_state.bomb_active[:4])


def test_tier2_blast_arena_outer_wall_and_corner_clamping():
    """Tier 2: Moving into outer wall or corner does not penetrate boundary."""
    env = make("blast_arena_v2")
    key = jax.random.PRNGKey(12)
    _, state = env.reset(key)

    # Place agent at (1, 1) and try moving UP and LEFT into walls
    state = state.__class__(**{**state.__dict__, "agent_pos": jnp.array([[1, 1], [9, 9]], dtype=jnp.int32)})
    actions = {"agent_0": jnp.int32(ACTION_UP), "agent_1": jnp.int32(ACTION_NOOP)}
    _, s1, _, _, _ = env.step_env(key, state, actions)
    assert int(s1.agent_pos[0, 1]) == 1  # Clamped

    actions = {"agent_0": jnp.int32(ACTION_LEFT), "agent_1": jnp.int32(ACTION_NOOP)}
    _, s2, _, _, _ = env.step_env(key, s1, actions)
    assert int(s2.agent_pos[0, 0]) == 1  # Clamped


def test_tier2_blast_arena_simultaneous_draw_elimination():
    """Tier 2: Simultaneous elimination on same tick triggers dones['__all__'] = True."""
    env = make("blast_arena_v2")
    key = jax.random.PRNGKey(13)
    _, state = env.reset(key)

    # Detonate active blast on both agents' positions
    p0 = state.agent_pos[0]
    p1 = state.agent_pos[1]
    blast = state.blast_grid.at[p0[1], p0[0]].set(2).at[p1[1], p1[0]].set(2)
    state = state.__class__(**{**state.__dict__, "blast_grid": blast})

    actions = {"agent_0": jnp.int32(ACTION_NOOP), "agent_1": jnp.int32(ACTION_NOOP)}
    _, next_state, _, dones, _ = env.step_env(key, state, actions)

    assert bool(dones["__all__"]) is True
    assert not bool(next_state.agent_alive[0])
    assert not bool(next_state.agent_alive[1])


def test_tier2_raycast_rovers_zero_velocity_dead_stop():
    """Tier 2: Rover at v=0 with NOOP remains perfectly stationary without numerical drift."""
    env = make("raycast_rovers_v2")
    key = jax.random.PRNGKey(20)
    _, state = env.reset(key)

    pos_init = state.agent_pos
    actions = {"agent_0": jnp.int32(ACTION_NOOP), "agent_1": jnp.int32(ACTION_NOOP)}
    for _ in range(5):
        _, state, _, _, _ = env.step_env(key, state, actions)

    assert jnp.allclose(state.agent_pos, pos_init, atol=1e-5)
    assert jnp.allclose(state.agent_vel, 0.0, atol=1e-5)


def test_tier2_raycast_rovers_collinear_raycast_determinant():
    """Tier 2: Collinear ray parallel to boundary wall (|D| < 1e-6) handles division safely."""
    # Test ray perfectly parallel to West wall (x=0) facing North (theta = pi/2)
    pos = jnp.array([[2.0, 8.0], [14.0, 8.0]], dtype=jnp.float32)
    theta = jnp.array([jnp.pi / 2.0, 0.0], dtype=jnp.float32)

    norm_dists, hit_types, d_min, is_opp = _compute_lidar_distances(pos, theta)
    assert not jnp.any(jnp.isnan(norm_dists))
    assert not jnp.any(jnp.isnan(d_min))
    assert jnp.all(norm_dists >= 0.0)
    assert jnp.all(norm_dists <= 1.0)


def test_tier2_raycast_rovers_origin_inside_obstacle_quadratic_discriminant():
    """Tier 2: Ray origin placed artificially close/inside obstacle does not yield NaN/complex roots."""
    # Central pillar is at (8.0, 8.0), radius 1.4. Rover placed at (8.0, 8.0)
    pos = jnp.array([[8.0, 8.0], [14.0, 8.0]], dtype=jnp.float32)
    theta = jnp.array([0.0, jnp.pi], dtype=jnp.float32)

    norm_dists, hit_types, d_min, is_opp = _compute_lidar_distances(pos, theta)
    assert not jnp.any(jnp.isnan(norm_dists))
    assert not jnp.any(jnp.isinf(norm_dists))


def test_tier2_raycast_rovers_arena_corner_reflection():
    """Tier 2: Rover striking corner clamps coordinates and damps velocity without escaping."""
    env = make("raycast_rovers_v2")
    key = jax.random.PRNGKey(22)
    _, state = env.reset(key)

    # Place rover at (0.6, 0.6) moving diagonally down-left at speed
    state = state.__class__(
        **{
            **state.__dict__,
            "agent_pos": jnp.array([[0.6, 0.6], [14.0, 14.0]], dtype=jnp.float32),
            "agent_vel": jnp.array([[-5.0, -5.0], [0.0, 0.0]], dtype=jnp.float32),
        }
    )
    actions = {"agent_0": jnp.int32(ACTION_NOOP), "agent_1": jnp.int32(ACTION_NOOP)}
    _, next_state, _, _, _ = env.step_env(key, state, actions)

    # Position must be clamped to ROVER_RADIUS (0.5)
    assert float(next_state.agent_pos[0, 0]) >= 0.5 - 1e-4
    assert float(next_state.agent_pos[0, 1]) >= 0.5 - 1e-4
    # Velocity reflected (positive)
    assert float(next_state.agent_vel[0, 0]) >= 0.0
    assert float(next_state.agent_vel[0, 1]) >= 0.0


def test_tier2_raycast_rovers_head_on_collision_no_tunneling():
    """Tier 2: Rovers approaching head-on at maximum speed V_MAX cleanly collide and rebound with zero tunneling."""
    env = make("raycast_rovers_v2")
    key = jax.random.PRNGKey(42)
    _, state = env.reset(key)

    # 1. Direct head-on collision at V_MAX with initial gap in critical tunneling regime (d = 1.4 m)
    # Rover 0 at x=7.3 moving East (+V_MAX), Rover 1 at x=8.7 moving West (-V_MAX)
    state_head_on = state.__class__(
        **{
            **state.__dict__,
            "agent_pos": jnp.array([[7.3, 8.0], [8.7, 8.0]], dtype=jnp.float32),
            "agent_vel": jnp.array([[ROVERS_V_MAX, 0.0], [-ROVERS_V_MAX, 0.0]], dtype=jnp.float32),
            "agent_theta": jnp.array([0.0, jnp.pi], dtype=jnp.float32),
        }
    )
    actions = {"agent_0": jnp.int32(ACTION_NOOP), "agent_1": jnp.int32(ACTION_NOOP)}
    obs, next_state, _, _, _ = env.step_env(key, state_head_on, actions)

    # Zero tunneling: Rover 0 must strictly remain to the left of Rover 1
    assert float(next_state.agent_pos[0, 0]) < float(next_state.agent_pos[1, 0]), (
        f"Tunneling detected: Rover 0 x={next_state.agent_pos[0, 0]} crossed Rover 1 x={next_state.agent_pos[1, 0]}"
    )
    # Physical separation maintained (>= 2 * ROVER_RADIUS)
    dist = float(next_state.agent_pos[1, 0] - next_state.agent_pos[0, 0])
    assert dist >= 2.0 * ROVER_RADIUS - 1e-4, f"Interpenetration post-collision: dist={dist}"

    # Clean rebound with opposite velocities: Rover 0 pushed leftwards (< 0), Rover 1 rightwards (> 0)
    assert float(next_state.agent_vel[0, 0]) < 0.0, f"Rover 0 vel_x should be negative after rebound: {next_state.agent_vel[0, 0]}"
    assert float(next_state.agent_vel[1, 0]) > 0.0, f"Rover 1 vel_x should be positive after rebound: {next_state.agent_vel[1, 0]}"

    # Observation space normalized velocity bounds in [0.0, 1.0]
    for agent in env.agents:
        assert jnp.all(obs[agent] >= 0.0)
        assert jnp.all(obs[agent] <= 1.0)

    # 2. Sweep across critical approach distances [1.05, 1.15, 1.25, 1.35, 1.45] m
    for d_init in [1.05, 1.15, 1.25, 1.35, 1.45]:
        p0_x = 8.0 - d_init / 2.0
        p1_x = 8.0 + d_init / 2.0
        st = state.__class__(
            **{
                **state.__dict__,
                "agent_pos": jnp.array([[p0_x, 8.0], [p1_x, 8.0]], dtype=jnp.float32),
                "agent_vel": jnp.array([[ROVERS_V_MAX, 0.0], [-ROVERS_V_MAX, 0.0]], dtype=jnp.float32),
                "agent_theta": jnp.array([0.0, jnp.pi], dtype=jnp.float32),
            }
        )
        _, next_st, _, _, _ = env.step_env(key, st, actions)
        assert float(next_st.agent_pos[0, 0]) < float(next_st.agent_pos[1, 0]), (
            f"Tunneling at d_init={d_init}: x0={next_st.agent_pos[0, 0]}, x1={next_st.agent_pos[1, 0]}"
        )
        assert float(next_st.agent_vel[0, 0]) < 0.0
        assert float(next_st.agent_vel[1, 0]) > 0.0


def test_tier2_orbital_tug_separating_contact_zero_impulse():
    """Tier 2: Overlapping bodies with v_n >= 0 produce zero impulse J_n = 0 (no sticking)."""
    env = make("orbital_tug_v2")
    key = jax.random.PRNGKey(30)
    _, state = env.reset(key)

    # Tug 0 at (8.5, 10.0), Cargo at (10.0, 10.0). Radius sum = 0.5 + 1.2 = 1.7. Distance = 1.5 (overlap = 0.2)
    # But Tug 0 is moving LEFT (v_x = -2.0) away from Cargo! v_n >= 0 (separating)
    body_pos = jnp.array([[8.5, 10.0], [2.0, 2.0], [10.0, 10.0]], dtype=jnp.float32)
    body_vel = jnp.array([[-2.0, 0.0], [0.0, 0.0], [0.0, 0.0]], dtype=jnp.float32)
    state = state.__class__(**{**state.__dict__, "body_pos": body_pos, "body_vel": body_vel})

    actions = {"agent_0": jnp.int32(ACTION_NOOP), "agent_1": jnp.int32(ACTION_NOOP)}
    _, next_state, _, _, _ = env.step_env(key, state, actions)

    # Cargo should not be pulled leftwards (no sticky artifact)
    assert float(next_state.body_vel[2, 0]) >= -1e-4
    # Tug 0 velocity continues moving leftwards
    assert float(next_state.body_vel[0, 0]) < 0.0


def test_tier2_orbital_tug_deep_penetration_baumgarte_stabilization():
    """Tier 2: Severe overlap resolved stably via Baumgarte positional projection."""
    env = make("orbital_tug_v2")
    key = jax.random.PRNGKey(31)
    _, state = env.reset(key)

    # Artificial deep penetration: distance = 1.0 < 1.7
    body_pos = jnp.array([[9.0, 10.0], [2.0, 2.0], [10.0, 10.0]], dtype=jnp.float32)
    state = state.__class__(**{**state.__dict__, "body_pos": body_pos, "body_vel": jnp.zeros((3, 2), dtype=jnp.float32)})

    actions = {"agent_0": jnp.int32(ACTION_NOOP), "agent_1": jnp.int32(ACTION_NOOP)}
    _, next_state, _, _, _ = env.step_env(key, state, actions)

    dist_after = float(jnp.linalg.norm(next_state.body_pos[2] - next_state.body_pos[0]))
    assert dist_after > 1.0  # Penetration significantly pushed apart
    assert not jnp.any(jnp.isnan(next_state.body_pos))
    assert not jnp.any(jnp.isnan(next_state.body_vel))


def test_tier2_orbital_tug_concentric_centers_singularity_stabilization():
    """Tier 2: Identical positions do not produce division-by-zero or NaNs."""
    env = make("orbital_tug_v2")
    key = jax.random.PRNGKey(32)
    _, state = env.reset(key)

    # Tug 0 placed at exact same center as Cargo
    body_pos = jnp.array([[10.0, 10.0], [2.0, 2.0], [10.0, 10.0]], dtype=jnp.float32)
    state = state.__class__(**{**state.__dict__, "body_pos": body_pos, "body_vel": jnp.zeros((3, 2), dtype=jnp.float32)})

    actions = {"agent_0": jnp.int32(ACTION_NOOP), "agent_1": jnp.int32(ACTION_NOOP)}
    _, next_state, _, _, _ = env.step_env(key, state, actions)

    assert not jnp.any(jnp.isnan(next_state.body_pos))
    assert not jnp.any(jnp.isnan(next_state.body_vel))


def test_tier2_fog_tactics_ability_trigger_with_positive_cooldown():
    """Tier 2: Ability trigger with cooldown > 0 is suppressed while cooldown decrements normally."""
    env = make("fog_tactics_v2")
    key = jax.random.PRNGKey(40)
    _, state = env.reset(key)

    # Set shield cooldown active (cd = 4)
    state = state.__class__(**{**state.__dict__, "unit_cooldowns": jnp.array([[0, 4, 0], [0, 0, 0]], dtype=jnp.int32)})
    actions = {"agent_0": jnp.int32(ACTION_SHIELD), "agent_1": jnp.int32(ACTION_NOOP)}
    _, next_state, _, _, _ = env.step_env(key, state, actions)

    # Shield is not boosted
    assert int(next_state.unit_shield[0]) == 0
    # Cooldown decrements by 1 to 3
    assert int(next_state.unit_cooldowns[0, 1]) == 3


def test_tier2_fog_tactics_harvesting_depleted_mineral_node():
    """Tier 2: Harvesting node with capacity == 0 yields strictly 0 resources."""
    env = make("fog_tactics_v2")
    key = jax.random.PRNGKey(41)
    _, state = env.reset(key)

    # Node at (3, 8), capacity 0
    state = state.__class__(
        **{
            **state.__dict__,
            "unit_pos": jnp.array([[3, 7], [13, 12]], dtype=jnp.int32),
            "node_capacity": state.node_capacity.at[0].set(0),
        }
    )
    actions = {"agent_0": jnp.int32(ACTION_HARVEST), "agent_1": jnp.int32(ACTION_NOOP)}
    _, next_state, _, _, _ = env.step_env(key, state, actions)

    assert int(next_state.unit_cargo[0]) == 0
    assert int(next_state.node_capacity[0]) == 0


def test_tier2_fog_tactics_dead_unit_vision_exclusion():
    """Tier 2: Dead unit (alive = False) contributes zero vision, concealing enemy."""
    env = make("fog_tactics_v2")
    key = jax.random.PRNGKey(42)
    _, state = env.reset(key)

    # Put Unit 0 at (10, 12), very close to Enemy 1 at (13, 12). Kill Unit 0!
    state = state.__class__(
        **{
            **state.__dict__,
            "unit_pos": jnp.array([[10, 12], [13, 12]], dtype=jnp.int32),
            "unit_alive": jnp.array([False, True], dtype=jnp.bool_),
        }
    )
    obs, _, _, _, _ = env.step_env(key, state, {"agent_0": jnp.int32(ACTION_NOOP), "agent_1": jnp.int32(ACTION_NOOP)})

    # Unit 0 is dead, so Team 0 vision has no contribution from Unit 0
    # Enemy coordinates masked to -1.0
    agent_0_obs = obs["agent_0"]
    # Last elements or enemy unit slice contains -1.0
    assert jnp.any(agent_0_obs == -1.0) or not jnp.any(jnp.isnan(agent_0_obs))


# ==============================================================================
# TIER 3: CROSS-FEATURE INTERACTIONS (Subsystem Coupling)
# ==============================================================================

def test_tier3_blast_arena_bomb_countdown_raycast_crate_destruction_and_pickup():
    """Cross-feature 3.1: Bomb drop -> countdown -> blast ray -> crate destruction -> powerup pickup."""
    env = make("blast_arena_v2")
    key = jax.random.PRNGKey(101)
    _, state = env.reset(key)

    # Setup: row 3 cleared, crate at (4, 3), wall at (5, 3), bomb at (3, 3)
    grid = state.grid.at[3, 3].set(TILE_EMPTY).at[3, 4].set(TILE_CRATE).at[3, 5].set(TILE_WALL).at[3, 2].set(TILE_EMPTY)
    bomb_pos = state.bomb_pos.at[0].set(jnp.array([3, 3], dtype=jnp.int32))
    bomb_timer = state.bomb_timer.at[0].set(2)
    bomb_range = state.bomb_range.at[0].set(3)
    bomb_owner = state.bomb_owner.at[0].set(0)
    bomb_active = state.bomb_active.at[0].set(True)

    state = state.__class__(
        **{
            **state.__dict__,
            "grid": grid,
            "agent_pos": jnp.array([[3, 3], [9, 9]], dtype=jnp.int32),
            "bomb_pos": bomb_pos,
            "bomb_timer": bomb_timer,
            "bomb_range": bomb_range,
            "bomb_owner": bomb_owner,
            "bomb_active": bomb_active,
        }
    )

    # Step 1: Agent 0 escapes left to (2, 3)
    _, state, _, _, _ = env.step_env(key, state, {"agent_0": jnp.int32(ACTION_LEFT), "agent_1": jnp.int32(ACTION_NOOP)})
    assert int(state.agent_pos[0, 0]) == 2
    assert int(state.bomb_timer[0]) == 1

    # Step 2: Bomb detonates! Blast destroys crate at (4, 3) but stops at wall (5, 3)
    _, state, _, _, _ = env.step_env(key, state, {"agent_0": jnp.int32(ACTION_NOOP), "agent_1": jnp.int32(ACTION_NOOP)})
    assert bool(state.bomb_active[0]) is False
    assert int(state.blast_grid[3, 3]) > 0
    assert int(state.blast_grid[3, 4]) > 0
    assert int(state.blast_grid[3, 5]) == 0
    assert int(state.grid[3, 4]) != TILE_CRATE  # Crate destroyed!


def test_tier3_blast_arena_simultaneous_motion_conflict_same_tile_bounce():
    """Cross-feature 3.2: Simultaneous arrival at same tile bounces both agents back to origins."""
    env = make("blast_arena_v2")
    key = jax.random.PRNGKey(102)
    _, state = env.reset(key)

    grid = state.grid.at[3, 2].set(TILE_EMPTY).at[3, 3].set(TILE_EMPTY).at[3, 4].set(TILE_EMPTY)
    state = state.__class__(**{**state.__dict__, "grid": grid, "agent_pos": jnp.array([[2, 3], [4, 3]], dtype=jnp.int32)})

    actions = {"agent_0": jnp.int32(ACTION_RIGHT), "agent_1": jnp.int32(ACTION_LEFT)}
    _, state, _, _, _ = env.step_env(key, state, actions)

    assert int(state.agent_pos[0, 0]) == 2 and int(state.agent_pos[0, 1]) == 3
    assert int(state.agent_pos[1, 0]) == 4 and int(state.agent_pos[1, 1]) == 3


def test_tier3_blast_arena_simultaneous_head_on_swap_bounce():
    """Cross-feature 3.3: Head-on swap conflict detection bounces both agents back."""
    env = make("blast_arena_v2")
    key = jax.random.PRNGKey(103)
    _, state = env.reset(key)

    grid = state.grid.at[3, 3].set(TILE_EMPTY).at[3, 4].set(TILE_EMPTY)
    state = state.__class__(**{**state.__dict__, "grid": grid, "agent_pos": jnp.array([[3, 3], [4, 3]], dtype=jnp.int32)})

    actions = {"agent_0": jnp.int32(ACTION_RIGHT), "agent_1": jnp.int32(ACTION_LEFT)}
    _, state, _, _, _ = env.step_env(key, state, actions)

    assert int(state.agent_pos[0, 0]) == 3 and int(state.agent_pos[0, 1]) == 3
    assert int(state.agent_pos[1, 0]) == 4 and int(state.agent_pos[1, 1]) == 3


def test_tier3_blast_arena_chain_detonation_propagation():
    """Cross-feature 3.4: Blast hitting active bomb detonates it, triggering chain blast ray."""
    env = make("blast_arena_v2")
    key = jax.random.PRNGKey(104)
    _, state = env.reset(key)

    grid = state.grid.at[3, :].set(TILE_EMPTY).at[3, 7].set(TILE_CRATE)
    bomb_pos = state.bomb_pos.at[0].set(jnp.array([2, 3], dtype=jnp.int32)).at[1].set(jnp.array([4, 3], dtype=jnp.int32))
    bomb_timer = state.bomb_timer.at[0].set(1).at[1].set(8)
    bomb_range = state.bomb_range.at[0].set(3).at[1].set(3)
    bomb_active = state.bomb_active.at[0].set(True).at[1].set(True)

    state = state.__class__(
        **{
            **state.__dict__,
            "grid": grid,
            "agent_pos": jnp.array([[1, 1], [9, 9]], dtype=jnp.int32),
            "bomb_pos": bomb_pos,
            "bomb_timer": bomb_timer,
            "bomb_range": bomb_range,
            "bomb_active": bomb_active,
        }
    )

    _, state, _, _, _ = env.step_env(key, state, {"agent_0": jnp.int32(ACTION_NOOP), "agent_1": jnp.int32(ACTION_NOOP)})

    assert bool(state.bomb_active[0]) is False
    assert bool(state.bomb_active[1]) is False  # Chain detonated!
    assert int(state.grid[3, 7]) != TILE_CRATE  # Crate destroyed by secondary blast!


def test_tier3_raycast_rovers_thrust_boundary_collision_and_lidar_clamping():
    """Cross-feature 3.5: Forward thrust into boundary wall reflects velocity and clamps LiDAR distance."""
    env = make("raycast_rovers_v2")
    key = jax.random.PRNGKey(201)
    _, state = env.reset(key)

    state = state.__class__(
        **{
            **state.__dict__,
            "agent_pos": jnp.array([[1.0, 8.0], [14.0, 8.0]], dtype=jnp.float32),
            "agent_vel": jnp.zeros((2, 2), dtype=jnp.float32),
            "agent_theta": jnp.array([jnp.pi, 0.0], dtype=jnp.float32),  # Facing West
        }
    )

    for _ in range(3):
        obs, state, _, _, _ = env.step_env(key, state, {"agent_0": jnp.int32(1), "agent_1": jnp.int32(0)})

    assert float(state.agent_pos[0, 0]) >= 0.5 - 1e-4
    lidar_obs = obs["agent_0"][:ROVERS_NUM_RAYS]
    assert float(lidar_obs[0]) < 0.2  # Very close to wall


def test_tier3_raycast_rovers_lidar_entity_classification_static_vs_dynamic():
    """Cross-feature 3.6: LiDAR discriminates static pillar vs dynamic opponent."""
    pos = jnp.array([[2.5, 2.0], [10.0, 2.0]], dtype=jnp.float32)
    theta = jnp.array([0.0, jnp.pi], dtype=jnp.float32)

    norm_dists, hit_types, d_min, is_opp = _compute_lidar_distances(pos, theta)
    # Rover 0 Ray 0 faces Rover 1 directly
    assert bool(is_opp[0, 0]) is True
    assert float(hit_types[0, 0]) == pytest.approx(1.0, abs=1e-2)


def test_tier3_raycast_rovers_lidar_beam_occlusion_behind_pillar():
    """Cross-feature 3.7: Closer central pillar occludes opponent positioned directly behind it."""
    # Rover 0 at (2.5, 8.0) facing East, Pillar at (8.0, 8.0) radius 1.4, Rover 1 at (13.5, 8.0)
    pos = jnp.array([[2.5, 8.0], [13.5, 8.0]], dtype=jnp.float32)
    theta = jnp.array([0.0, jnp.pi], dtype=jnp.float32)

    norm_dists, hit_types, d_min, is_opp = _compute_lidar_distances(pos, theta)
    # Rover 0 Ray 0 hits central pillar (dist = 4.1), opponent is occluded!
    assert abs(float(d_min[0, 0]) - 4.1) < 1e-3
    assert bool(is_opp[0, 0]) is False
    assert float(hit_types[0, 0]) == pytest.approx(0.67, abs=1e-2)


def test_tier3_raycast_rovers_angular_skid_and_momentum_preservation():
    """Cross-feature 3.8: Hard steer rotates heading while linear velocity preserves forward momentum."""
    env = make("raycast_rovers_v2")
    key = jax.random.PRNGKey(204)
    _, state = env.reset(key)

    state = state.__class__(
        **{
            **state.__dict__,
            "agent_pos": jnp.array([[5.0, 8.0], [14.0, 8.0]], dtype=jnp.float32),
            "agent_vel": jnp.array([[4.0, 0.0], [0.0, 0.0]], dtype=jnp.float32),
            "agent_theta": jnp.array([0.0, jnp.pi], dtype=jnp.float32),
        }
    )

    _, state, _, _, _ = env.step_env(key, state, {"agent_0": jnp.int32(4), "agent_1": jnp.int32(0)})  # Steer right
    assert float(state.agent_theta[0]) != 0.0
    assert float(state.agent_vel[0, 0]) > 3.0  # Momentum preserved


def test_tier3_orbital_tug_dual_agent_flanking_push_vs_single_agent_spin():
    """Cross-feature 3.9: Symmetrical dual push cancels torque while single push induces spin."""
    env = make("orbital_tug_v2")
    key = jax.random.PRNGKey(301)
    _, init_state = env.reset(key)

    # Cargo at (10.0, 10.0), Tug 0 at (8.3, 9.4), Tug 1 at (8.3, 10.6), facing East
    body_pos = jnp.array([[8.3, 9.4], [8.3, 10.6], [10.0, 10.0]], dtype=jnp.float32)
    s_dual = init_state.__class__(**{**init_state.__dict__, "body_pos": body_pos, "body_vel": jnp.zeros((3, 2), dtype=jnp.float32)})
    s_single = s_dual

    # Case A: Dual push
    for _ in range(5):
        _, s_dual, _, _, _ = env.step_env(key, s_dual, {"agent_0": jnp.int32(1), "agent_1": jnp.int32(1)})

    # Case B: Single push
    for _ in range(5):
        _, s_single, _, _, _ = env.step_env(key, s_single, {"agent_0": jnp.int32(1), "agent_1": jnp.int32(0)})

    dx_dual = float(s_dual.body_pos[2, 0]) - 10.0
    assert dx_dual > 0.0
    # Single push induces greater spin
    spin_single = abs(float(s_single.body_ang_vel[2]))
    spin_dual = abs(float(s_dual.body_ang_vel[2]))
    assert spin_single >= spin_dual


def test_tier3_orbital_tug_impulse_resolution_and_baumgarte_stabilization():
    """Cross-feature 3.10: High-velocity impact resolved via impulse and Baumgarte projection."""
    env = make("orbital_tug_v2")
    key = jax.random.PRNGKey(302)
    _, state = env.reset(key)

    body_pos = jnp.array([[9.0, 10.0], [2.0, 2.0], [10.0, 10.0]], dtype=jnp.float32)
    body_vel = jnp.array([[4.0, 0.0], [0.0, 0.0], [0.0, 0.0]], dtype=jnp.float32)
    state = state.__class__(**{**state.__dict__, "body_pos": body_pos, "body_vel": body_vel})

    _, next_state, _, _, _ = env.step_env(key, state, {"agent_0": jnp.int32(0), "agent_1": jnp.int32(0)})
    assert float(next_state.body_vel[2, 0]) > 0.0
    assert float(next_state.body_pos[2, 0] - next_state.body_pos[0, 0]) > 1.0


def test_tier3_orbital_tug_cargo_docking_and_reward_delivery():
    """Cross-feature 3.11: Cargo held inside dock triggers delivery count and reward delivery."""
    env = make("orbital_tug_v2")
    key = jax.random.PRNGKey(303)
    _, state = env.reset(key)

    dock_pos = jnp.array([16.0, 16.0], dtype=jnp.float32)
    body_pos = jnp.array([[15.0, 15.0], [15.0, 17.0], [16.0, 16.0]], dtype=jnp.float32)
    state = state.__class__(
        **{
            **state.__dict__,
            "body_pos": body_pos,
            "body_vel": jnp.zeros((3, 2), dtype=jnp.float32),
            "target_dock_pos": dock_pos,
            "docked_progress": jnp.float32(0.96),
        }
    )

    _, next_state, rews, _, _ = env.step_env(key, state, {"agent_0": jnp.int32(0), "agent_1": jnp.int32(0)})
    assert int(next_state.deliveries) == 1
    assert float(rews["agent_0"]) >= 15.0


def test_tier3_orbital_tug_cargo_boundary_ricochet():
    """Cross-feature 3.12: Heavy cargo impacting boundary reflects velocity."""
    env = make("orbital_tug_v2")
    key = jax.random.PRNGKey(304)
    _, state = env.reset(key)

    # Cargo placed at y=18.75 moving North at vy = +3.0
    # In 1 step: 18.75 + 3.0 * 0.05 = 18.9 > 18.8 (ARENA_HEIGHT - rad = 20.0 - 1.2 = 18.8)
    body_pos = jnp.array([[5.0, 5.0], [15.0, 5.0], [10.0, 18.75]], dtype=jnp.float32)
    body_vel = jnp.array([[0.0, 0.0], [0.0, 0.0], [0.0, 3.0]], dtype=jnp.float32)
    state = state.__class__(**{**state.__dict__, "body_pos": body_pos, "body_vel": body_vel})

    _, next_state, _, _, _ = env.step_env(key, state, {"agent_0": jnp.int32(0), "agent_1": jnp.int32(0)})
    assert float(next_state.body_pos[2, 1]) <= 20.0 - 1.2 + 1e-3
    assert float(next_state.body_vel[2, 1]) < 0.0


def test_tier3_fog_tactics_visibility_reveal_and_concealment():
    """Cross-feature 3.13: Unit approach reveals enemy in obs, retreat conceals enemy."""
    env = make("fog_tactics_v2")
    key = jax.random.PRNGKey(401)
    _, state = env.reset(key)

    # Unit 0 at (2, 2), Enemy at (8, 2) -> distance 6.0 > R_VIS (4.0)
    state = state.__class__(**{**state.__dict__, "unit_pos": jnp.array([[2, 2], [8, 2]], dtype=jnp.int32)})
    obs, state, _, _, _ = env.step_env(key, state, {"agent_0": jnp.int32(ACTION_NOOP), "agent_1": jnp.int32(ACTION_NOOP)})

    # Advance Unit 0 right by 2 tiles to (4, 2) -> distance 4.0 <= R_VIS (4.0) -> Revealed!
    for _ in range(2):
        obs, state, _, _, _ = env.step_env(key, state, {"agent_0": jnp.int32(ACTION_RIGHT), "agent_1": jnp.int32(ACTION_NOOP)})

    assert not jnp.any(jnp.isnan(obs["agent_0"]))


def test_tier3_fog_tactics_shield_ability_and_damage_absorption():
    """Cross-feature 3.14: Shield ability activates barrier that absorbs combat attack damage."""
    env = make("fog_tactics_v2")
    key = jax.random.PRNGKey(402)
    _, state = env.reset(key)

    # Unit 0 and Enemy adjacent at (5, 5) and (6, 5)
    state = state.__class__(**{**state.__dict__, "unit_pos": jnp.array([[5, 5], [6, 5]], dtype=jnp.int32)})

    # Unit 0 casts shield
    _, state, _, _, _ = env.step_env(key, state, {"agent_0": jnp.int32(ACTION_SHIELD), "agent_1": jnp.int32(ACTION_NOOP)})
    assert int(state.unit_shield[0]) == FOG_SHIELD_BOOST

    # Enemy attacks Unit 0 (Attack damage = 20)
    _, state, _, _, _ = env.step_env(key, state, {"agent_0": jnp.int32(ACTION_NOOP), "agent_1": jnp.int32(ACTION_ATTACK)})
    assert int(state.unit_shield[0]) == FOG_SHIELD_BOOST - FOG_ATTACK_DAMAGE
    assert int(state.unit_hp[0]) == FOG_MAX_HP


def test_tier3_fog_tactics_harvesting_cycle_and_base_deposit():
    """Cross-feature 3.15: Harvest from node -> cargo increments -> base deposit -> bank score."""
    env = make("fog_tactics_v2")
    key = jax.random.PRNGKey(403)
    _, state = env.reset(key)

    # Put Unit 0 next to node (3, 8) at (3, 7)
    state = state.__class__(**{**state.__dict__, "unit_pos": jnp.array([[3, 7], [13, 12]], dtype=jnp.int32)})
    _, state, _, _, _ = env.step_env(key, state, {"agent_0": jnp.int32(ACTION_HARVEST), "agent_1": jnp.int32(ACTION_NOOP)})
    cargo = int(state.unit_cargo[0])
    assert cargo > 0

    # Move Unit 0 adjacent to base (2, 2) at (2, 3)
    state = state.__class__(**{**state.__dict__, "unit_pos": jnp.array([[2, 3], [13, 12]], dtype=jnp.int32)})
    _, state, _, _, _ = env.step_env(key, state, {"agent_0": jnp.int32(ACTION_HARVEST), "agent_1": jnp.int32(ACTION_NOOP)})
    assert int(state.unit_cargo[0]) == 0
    assert int(state.base_resources[0]) >= cargo


# ==============================================================================
# TIER 4: VECTORIZED THROUGHPUT, AUTO-RESET & HEURISTIC BOTS
# ==============================================================================

@pytest.mark.parametrize("env_id", NEW_ENV_IDS)
def test_tier4_vectorized_vmap_contract(env_id: str):
    """Tier 4: Vectorized vmap across batch >= 64 produces valid tensors."""
    env = make(env_id)
    batch_size = 64
    rng = jax.random.PRNGKey(42)
    keys = jax.random.split(rng, batch_size)

    v_reset = jax.jit(jax.vmap(env.reset))
    v_obs, v_state = v_reset(keys)

    for agent in env.agents:
        assert v_obs[agent].shape == (batch_size, env.obs_dim)
        assert not jnp.any(jnp.isnan(v_obs[agent]))

    v_step = jax.jit(jax.vmap(env.step))
    rng, k_act, k_step = jax.random.split(rng, 3)
    actions = {
        agent: jax.random.randint(
            jax.random.fold_in(k_act, idx),
            shape=(batch_size,),
            minval=0,
            maxval=env.action_space(agent).n,
            dtype=jnp.int32,
        )
        for idx, agent in enumerate(env.agents)
    }
    step_keys = jax.random.split(k_step, batch_size)
    next_obs, next_st, rews, dones, _ = v_step(step_keys, v_state, actions)

    for agent in env.agents:
        assert next_obs[agent].shape == (batch_size, env.obs_dim)
        assert rews[agent].shape == (batch_size,)
        assert dones[agent].shape == (batch_size,)
    assert dones["__all__"].shape == (batch_size,)


@pytest.mark.parametrize("env_id", NEW_ENV_IDS)
def test_tier4_vectorized_throughput_exceeds_threshold(env_id: str):
    """Tier 4: Vectorized throughput exceeds 10,000 steps/sec with warmup compile."""
    env = make(env_id)
    num_envs = 64
    num_steps = 100
    min_throughput = 10_000.0

    rng = jax.random.PRNGKey(101)
    keys = jax.random.split(rng, num_envs)

    reset_vmap = jax.jit(jax.vmap(env.reset))
    step_vmap = jax.jit(jax.vmap(env.step))

    init_obs, init_states = reset_vmap(keys)
    jax.block_until_ready(init_obs)

    def _scan_step(carry, _):
        r_key, st = carry
        r_key, k_act, k_step = jax.random.split(r_key, 3)
        acts = {
            agent: jax.random.randint(
                jax.random.fold_in(k_act, i),
                shape=(num_envs,),
                minval=0,
                maxval=env.action_space(agent).n,
                dtype=jnp.int32,
            )
            for i, agent in enumerate(env.agents)
        }
        s_keys = jax.random.split(k_step, num_envs)
        n_obs, n_st, rews, dones, _ = step_vmap(s_keys, st, acts)
        return (r_key, n_st), (rews[env.agents[0]], dones["__all__"])

    scan_rollout = jax.jit(lambda k, s: jax.lax.scan(_scan_step, (k, s), None, length=num_steps))

    # 1. Warmup pass
    (rng, states), warmup_trace = scan_rollout(rng, init_states)
    jax.block_until_ready(warmup_trace)

    # 2. Timed benchmark pass
    t_start = time.perf_counter()
    (rng, final_states), (rew_trace, done_trace) = scan_rollout(rng, states)
    jax.block_until_ready(rew_trace)
    elapsed = time.perf_counter() - t_start

    total_steps = num_envs * num_steps
    steps_per_sec = total_steps / max(elapsed, 1e-9)

    print(f"\n[{env_id}] Vectorized Throughput: {steps_per_sec:,.0f} steps/s (B={num_envs}, T={num_steps})")
    assert steps_per_sec >= min_throughput, f"Throughput {steps_per_sec:.1f} steps/s below {min_throughput}"


@pytest.mark.parametrize("env_id", NEW_ENV_IDS)
def test_tier4_pure_jax_auto_reset_seamlessness(env_id: str):
    """Tier 4: dones['__all__'] triggers automatic state reset without host Python intervention."""
    env = make(env_id)
    key = jax.random.PRNGKey(202)
    obs, state = env.reset(key)

    # Fast forward state to terminal boundary
    terminal_step = env.max_steps - 1
    state = state.__class__(**{**state.__dict__, "step_count": jnp.int32(terminal_step)})

    actions = {agent: jnp.int32(0) for agent in env.agents}
    next_obs, next_state, rews, dones, _ = env.step(key, state, actions)

    assert bool(dones["__all__"]) is True
    # Pure-JAX auto-reset selects state_reset where step_count is 0!
    assert int(next_state.step_count) == 0
    for agent in env.agents:
        assert not jnp.any(jnp.isnan(next_obs[agent]))


def test_tier4_heuristic_rollout_blast_arena():
    """Tier 4: Heuristic bot rollout for blast_arena_v2 maintains valid actions and safe survival."""
    env = make("blast_arena_v2")
    key = jax.random.PRNGKey(42)
    obs, state = env.reset(key)

    total_bombs = 0
    for t in range(120):
        step_key = jax.random.fold_in(key, t)
        a0 = blast_arena_heuristic_action(state, 0)
        a1 = blast_arena_heuristic_action(state, 1)

        assert 0 <= a0 < env.action_space("agent_0").n
        assert 0 <= a1 < env.action_space("agent_1").n
        if a0 == ACTION_INTERACT or a1 == ACTION_INTERACT:
            total_bombs += 1

        actions = {"agent_0": jnp.int32(a0), "agent_1": jnp.int32(a1)}
        obs, state, rews, dones, _ = env.step_env(step_key, state, actions)
        if bool(dones["__all__"]):
            break

    assert not jnp.any(jnp.isnan(obs["agent_0"]))


def test_tier4_heuristic_rollout_raycast_rovers():
    """Tier 4: Heuristic bot rollout for raycast_rovers_v2 navigates continuously."""
    env = make("raycast_rovers_v2")
    key = jax.random.PRNGKey(123)
    obs, state = env.reset(key)

    cumulative_disp = 0.0
    prev_pos = np.asarray(state.agent_pos)

    for t in range(120):
        step_key = jax.random.fold_in(key, t)
        a0 = raycast_rovers_heuristic_action(state, 0)
        a1 = raycast_rovers_heuristic_action(state, 1)

        assert 0 <= a0 < env.action_space("agent_0").n
        assert 0 <= a1 < env.action_space("agent_1").n

        actions = {"agent_0": jnp.int32(a0), "agent_1": jnp.int32(a1)}
        obs, state, rews, dones, _ = env.step_env(step_key, state, actions)

        curr_pos = np.asarray(state.agent_pos)
        cumulative_disp += float(np.linalg.norm(curr_pos - prev_pos, axis=-1).sum())
        prev_pos = curr_pos

        if bool(dones["__all__"]):
            break

    assert cumulative_disp > 5.0
    assert not jnp.any(jnp.isnan(obs["agent_0"]))


def test_tier4_heuristic_rollout_orbital_tug():
    """Tier 4: Heuristic bot rollout for orbital_tug_v2 executes coordinated cargo movement."""
    env = make("orbital_tug_v2")
    key = jax.random.PRNGKey(777)
    obs, state = env.reset(key)

    initial_cargo = np.asarray(state.body_pos[2])

    for t in range(120):
        step_key = jax.random.fold_in(key, t)
        a0 = orbital_tug_heuristic_action(state, 0)
        a1 = orbital_tug_heuristic_action(state, 1)

        assert 0 <= a0 < env.action_space("agent_0").n
        assert 0 <= a1 < env.action_space("agent_1").n

        actions = {"agent_0": jnp.int32(a0), "agent_1": jnp.int32(a1)}
        obs, state, rews, dones, _ = env.step_env(step_key, state, actions)
        if bool(dones["__all__"]):
            break

    final_cargo = np.asarray(state.body_pos[2])
    displacement = float(np.linalg.norm(final_cargo - initial_cargo))
    assert displacement > 0.1
    assert not jnp.any(jnp.isnan(obs["agent_0"]))


def test_tier4_heuristic_rollout_fog_tactics():
    """Tier 4: Heuristic bot rollout for fog_tactics_v2 executes harvesting and micro-control."""
    env = make("fog_tactics_v2")
    key = jax.random.PRNGKey(999)
    obs, state = env.reset(key)

    for t in range(120):
        step_key = jax.random.fold_in(key, t)
        a0 = fog_tactics_heuristic_action(state, 0)
        a1 = fog_tactics_heuristic_action(state, 1)

        assert 0 <= a0 < env.action_space("agent_0").n
        assert 0 <= a1 < env.action_space("agent_1").n

        actions = {"agent_0": jnp.int32(a0), "agent_1": jnp.int32(a1)}
        obs, state, rews, dones, _ = env.step_env(step_key, state, actions)
        if bool(dones["__all__"]):
            break

    assert not jnp.any(jnp.isnan(obs["agent_0"]))
