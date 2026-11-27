"""Continuous 2D coordinates with raycast LiDAR flagship multi-agent environment."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Any

import jax
import jax.numpy as jnp

from crucibles_jaxmarl.core import (
    ACTION_DOWN,
    ACTION_INTERACT,
    ACTION_LEFT,
    ACTION_NOOP,
    ACTION_RIGHT,
    ACTION_UP,
    MultiAgentEnv,
    NUM_ARCADE_ACTIONS,
)
from crucibles_jaxmarl.spaces import Box, Discrete

# Arena continuous dimensions [0, ARENA_W] x [0, ARENA_H]
ARENA_W: float = 16.0
ARENA_H: float = 16.0

# Rover physical properties
ROVER_RADIUS: float = 0.5
ROVER_MASS: float = 1.0
ROVER_INERTIA: float = 0.5
LINEAR_DRAG: float = 0.5
ANGULAR_DRAG: float = 1.0
DT: float = 0.05
RESTITUTION: float = 0.5

# Actuation forces & limits
F_THRUST_MAX: float = 8.0
TAU_STEER_MAX: float = 4.0

# Raycasting LiDAR sensor configuration
NUM_LIDAR_RAYS: int = 16
LIDAR_MAX_DIST: float = 20.0
LASER_RANGE: float = 12.0
LASER_COOLDOWN_TICKS: int = 8

# Limits for state normalization
V_MAX: float = 10.0
OMEGA_MAX: float = 6.0
MAX_HEALTH: int = 10
ROVERS_MAX_STEPS: int = 180

# Arena boundary segments: A and s = B - A
# Segment 0: [(0, 0), (W, 0)]
# Segment 1: [(W, 0), (W, H)]
# Segment 2: [(W, H), (0, H)]
# Segment 3: [(0, H), (0, 0)]
WALL_A = jnp.array(
    [
        [0.0, 0.0],
        [ARENA_W, 0.0],
        [ARENA_W, ARENA_H],
        [0.0, ARENA_H],
    ],
    dtype=jnp.float32,
)

WALL_S = jnp.array(
    [
        [ARENA_W, 0.0],
        [0.0, ARENA_H],
        [-ARENA_W, 0.0],
        [0.0, -ARENA_H],
    ],
    dtype=jnp.float32,
)

# Circular pillars placed in the arena (4 corner satellites + 1 central pillar)
PILLAR_CENTERS = jnp.array(
    [
        [4.0, 4.0],
        [12.0, 4.0],
        [4.0, 12.0],
        [12.0, 12.0],
        [8.0, 8.0],
    ],
    dtype=jnp.float32,
)

PILLAR_RADII = jnp.array([1.0, 1.0, 1.0, 1.0, 1.4], dtype=jnp.float32)

# Discrete 6-action mapping matching NUM_ARCADE_ACTIONS:
# 0: NOOP (0.0 thrust, 0.0 steer)
# 1: FORWARD (1.0 thrust, 0.0 steer)
# 2: REVERSE (-0.5 thrust, 0.0 steer)
# 3: TURN_LEFT (0.0 thrust, -1.0 steer)
# 4: TURN_RIGHT (0.0 thrust, 1.0 steer)
# 5: INTERACT / BOOST / LASER (0.5 thrust, triggers laser when cooldown == 0)
ACTION_THRUST = jnp.array([0.0, 1.0, -0.5, 0.0, 0.0, 0.5], dtype=jnp.float32)
ACTION_STEER = jnp.array([0.0, 0.0, 0.0, -1.0, 1.0, 0.0], dtype=jnp.float32)


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class RaycastRoversState:
    step_count: jax.Array  # () int32
    agent_pos: jax.Array  # (2, 2) float32 [x, y]
    agent_vel: jax.Array  # (2, 2) float32 [vx, vy]
    agent_theta: jax.Array  # (2,) float32 heading angle in [-pi, pi)
    agent_ang_vel: jax.Array  # (2,) float32 angular velocity omega
    agent_cooldown: jax.Array  # (2,) int32 laser cooldown ticks
    agent_health: jax.Array  # (2,) int32 health points
    agent_score: jax.Array  # (2,) int32 score
    agent_hits: jax.Array  # (2,) int32 laser hits scored
    laser_active: jax.Array  # (2,) bool laser fired this tick
    laser_hit: jax.Array  # (2,) bool laser hit opponent this tick

    def tree_flatten(self):
        children = (
            self.step_count,
            self.agent_pos,
            self.agent_vel,
            self.agent_theta,
            self.agent_ang_vel,
            self.agent_cooldown,
            self.agent_health,
            self.agent_score,
            self.agent_hits,
            self.laser_active,
            self.laser_hit,
        )
        return children, None

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        return cls(*children)


def _compute_lidar_distances(
    agent_pos: jax.Array,  # (2, 2)
    agent_theta: jax.Array,  # (2,)
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Computes vectorized raycasting LiDAR for 2 rovers against walls, pillars, and opponent.

    Returns:
        norm_dists: (2, 16) normalized distances in [0.0, 1.0]
        hit_types: (2, 16) normalized hit classification in [0.0, 1.0]
                   (0.0 = none/max range, 0.33 = wall, 0.67 = pillar, 1.0 = opponent)
        d_min: (2, 16) raw minimum distance along each ray
        is_opp: (2, 16) boolean mask of whether closest hit is the opponent rover
    """
    # 1. Generate ray directions: 16 rays evenly spaced in [-pi, pi)
    k_indices = jnp.arange(NUM_LIDAR_RAYS, dtype=jnp.float32)
    ray_offsets = 2.0 * jnp.pi * k_indices / float(NUM_LIDAR_RAYS)
    ray_angles = agent_theta[:, None] + ray_offsets[None, :]  # (2, 16)
    ray_dirs = jnp.stack([jnp.cos(ray_angles), jnp.sin(ray_angles)], axis=-1)  # (2, 16, 2)
    ray_origins = agent_pos[:, None, :]  # (2, 1, 2)

    # 2. Vectorized 2D ray-segment determinant solver against 4 arena walls
    o_b = ray_origins[:, :, None, :]  # (2, 1, 1, 2)
    d_b = ray_dirs[:, :, None, :]  # (2, 16, 1, 2)
    A_b = WALL_A[None, None, :, :]  # (1, 1, 4, 2)
    s_b = WALL_S[None, None, :, :]  # (1, 1, 4, 2)

    w = A_b - o_b  # (2, 1, 4, 2)
    w_x, w_y = w[..., 0], w[..., 1]
    d_x, d_y = d_b[..., 0], d_b[..., 1]
    s_x, s_y = s_b[..., 0], s_b[..., 1]

    D = d_x * s_y - d_y * s_x  # (2, 16, 4)
    safe_D = jnp.where(jnp.abs(D) > 1e-6, D, 1.0)

    t_wall = (w_x * s_y - w_y * s_x) / safe_D
    u_wall = (w_x * d_y - w_y * d_x) / safe_D

    valid_wall = (jnp.abs(D) > 1e-6) & (t_wall > 1e-4) & (u_wall >= 0.0) & (u_wall <= 1.0)
    t_wall_clamped = jnp.where(valid_wall, t_wall, LIDAR_MAX_DIST)
    d_walls = jnp.min(t_wall_clamped, axis=-1)  # (2, 16)

    # 3. Vectorized quadratic ray-circle solver against circular pillars
    C_p = PILLAR_CENTERS[None, None, :, :]  # (1, 1, P, 2)
    R_p = PILLAR_RADII[None, None, :]  # (1, 1, P)

    m_pillar = o_b - C_p  # (2, 1, P, 2)
    m_dot_d = jnp.sum(m_pillar * d_b, axis=-1)  # (2, 16, P)
    m_sq = jnp.sum(m_pillar * m_pillar, axis=-1)  # (2, 16, P)
    c_p = m_sq - R_p * R_p  # (2, 16, P)

    delta_p = m_dot_d * m_dot_d - c_p
    safe_delta_p = jnp.maximum(0.0, delta_p)
    root_p = -m_dot_d - jnp.sqrt(safe_delta_p)

    valid_pillar = (delta_p >= 0.0) & (root_p > 1e-4)
    t_pillars_clamped = jnp.where(valid_pillar, root_p, LIDAR_MAX_DIST)
    d_pillars = jnp.min(t_pillars_clamped, axis=-1)  # (2, 16)

    # 4. Vectorized quadratic ray-circle solver against opponent rover
    opp_pos = jnp.stack([agent_pos[1], agent_pos[0]], axis=0)[:, None, None, :]  # (2, 1, 1, 2)
    m_opp = o_b - opp_pos  # (2, 1, 1, 2)
    m_dot_d_opp = jnp.sum(m_opp * d_b, axis=-1)  # (2, 16, 1)
    m_sq_opp = jnp.sum(m_opp * m_opp, axis=-1)  # (2, 16, 1)
    c_opp = m_sq_opp - ROVER_RADIUS * ROVER_RADIUS  # (2, 16, 1)

    delta_opp = m_dot_d_opp * m_dot_d_opp - c_opp
    safe_delta_opp = jnp.maximum(0.0, delta_opp)
    root_opp = -m_dot_d_opp - jnp.sqrt(safe_delta_opp)

    valid_opp = (delta_opp >= 0.0) & (root_opp > 1e-4)
    t_opp_clamped = jnp.where(valid_opp, root_opp, LIDAR_MAX_DIST)
    d_opp = t_opp_clamped[..., 0]  # (2, 16)

    # 5. Fuse distances and entity classification
    d_min = jnp.minimum(jnp.minimum(d_walls, d_pillars), jnp.minimum(d_opp, LIDAR_MAX_DIST))
    norm_dists = jnp.clip(d_min / LIDAR_MAX_DIST, 0.0, 1.0)

    # Classification
    is_none = d_min >= (LIDAR_MAX_DIST - 1e-3)
    is_opp = (~is_none) & (jnp.abs(d_min - d_opp) < 1e-3)
    is_pillar = (~is_none) & (~is_opp) & (jnp.abs(d_min - d_pillars) < 1e-3)
    is_wall = (~is_none) & (~is_opp) & (~is_pillar)

    hit_types = jnp.where(is_opp, 1.0, jnp.where(is_pillar, 0.67, jnp.where(is_wall, 0.33, 0.0)))
    return norm_dists, hit_types, d_min, is_opp


def _resolve_arena_bounds(pos: jax.Array, vel: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Clamps rovers to arena bounding box [r, W-r] x [r, H-r] with elastic velocity reflection."""
    min_x, max_x = ROVER_RADIUS, ARENA_W - ROVER_RADIUS
    min_y, max_y = ROVER_RADIUS, ARENA_H - ROVER_RADIUS

    hit_left = pos[..., 0] < min_x
    hit_right = pos[..., 0] > max_x
    hit_bot = pos[..., 1] < min_y
    hit_top = pos[..., 1] > max_y

    clamped_x = jnp.clip(pos[..., 0], min_x, max_x)
    clamped_y = jnp.clip(pos[..., 1], min_y, max_y)
    clamped_pos = jnp.stack([clamped_x, clamped_y], axis=-1)

    vx = jnp.where(hit_left | hit_right, -RESTITUTION * vel[..., 0], vel[..., 0])
    vy = jnp.where(hit_bot | hit_top, -RESTITUTION * vel[..., 1], vel[..., 1])
    reflected_vel = jnp.stack([vx, vy], axis=-1)
    return clamped_pos, reflected_vel


def _resolve_pillar_collisions(pos: jax.Array, vel: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Resolves circle-circle collisions between rovers and static arena pillars vectorized across all pillars."""
    # pos: (2, 2), vel: (2, 2)
    # diff: (2, 5, 2), dist: (2, 5, 1)
    diff = pos[:, None, :] - PILLAR_CENTERS[None, :, :]
    dist = jnp.linalg.norm(diff, axis=-1, keepdims=True) + 1e-6
    r_min = (ROVER_RADIUS + PILLAR_RADII)[None, :, None]
    overlap = jnp.maximum(0.0, r_min - dist)
    norm = diff / dist

    # Positional push summed across colliding pillars
    push = jnp.sum(overlap * norm, axis=1)
    new_pos = pos + push

    # Elastic reflection impulse
    vn = jnp.sum(vel[:, None, :] * norm, axis=-1, keepdims=True)
    needs_reflect = (overlap > 0.0) & (vn < 0.0)
    impulse_v = jnp.where(needs_reflect, -(1.0 + RESTITUTION) * vn * norm, 0.0)
    new_vel = vel + jnp.sum(impulse_v, axis=1)
    return new_pos, new_vel


def _resolve_rover_collisions(pos: jax.Array, vel: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Resolves mutual circle-circle collision between the two rovers with elastic impulse."""
    diff = pos[1] - pos[0]  # (2,) pointing from 0 to 1
    dist = jnp.linalg.norm(diff) + 1e-6
    overlap = jnp.maximum(0.0, 2.0 * ROVER_RADIUS - dist)
    norm = diff / dist  # (2,)

    # Symmetrical positional separation
    pos_0 = pos[0] - 0.5 * overlap * norm
    pos_1 = pos[1] + 0.5 * overlap * norm
    new_pos = jnp.stack([pos_0, pos_1], axis=0)

    # Relative normal velocity & impulse
    vn = jnp.sum((vel[1] - vel[0]) * norm)
    needs_impulse = (overlap > 0.0) & (vn < 0.0)
    impulse = jnp.where(needs_impulse, -0.5 * (1.0 + RESTITUTION) * vn, 0.0)
    vel_0 = vel[0] - impulse * norm
    vel_1 = vel[1] + impulse * norm
    new_vel = jnp.stack([vel_0, vel_1], axis=0)
    return new_pos, new_vel


class RaycastRoversEnv(MultiAgentEnv[RaycastRoversState]):
    """Continuous 2D coordinates with raycast LiDAR flagship multi-agent arena environment."""

    def __init__(self, max_steps: int = ROVERS_MAX_STEPS):
        self.name = "raycast_rovers_v2"
        self.max_steps = max_steps
        self.num_agents = 2
        self.agents = ["agent_0", "agent_1"]

        # Observation dimension:
        # - 16 normalized LiDAR distance channels
        # - 16 hit entity classification channels
        # - 8 rover state features (pos_x, pos_y, vel_x, vel_y, cos_th, sin_th, ang_vel, cooldown)
        # - 6 opponent relative features (rel_x, rel_y, rel_dist, cos_rel, sin_rel, opp_cooldown)
        # - 2 game state features (health, step_progress)
        # Total = 48 continuous features cleanly normalized in [0.0, 1.0]
        self.obs_dim = 48

        self.observation_spaces = {
            a: Box(low=0.0, high=1.0, shape=(self.obs_dim,), dtype=jnp.float32)
            for a in self.agents
        }
        self.action_spaces = {
            a: Discrete(NUM_ARCADE_ACTIONS) for a in self.agents
        }

    @partial(jax.jit, static_argnums=(0,))
    def reset(self, key: jax.Array) -> tuple[dict[str, jax.Array], RaycastRoversState]:
        k0, k1 = jax.random.split(key)
        # Spawn rovers on opposite sides of arena with slight jitter
        jitter_pos = jax.random.uniform(k0, shape=(2, 2), minval=-0.2, maxval=0.2)
        base_pos = jnp.array([[2.5, 8.0], [13.5, 8.0]], dtype=jnp.float32)
        init_pos = base_pos + jitter_pos

        jitter_theta = jax.random.uniform(k1, shape=(2,), minval=-0.1, maxval=0.1)
        base_theta = jnp.array([0.0, jnp.pi], dtype=jnp.float32)
        cand_theta = base_theta + jitter_theta
        init_theta = jnp.arctan2(jnp.sin(cand_theta), jnp.cos(cand_theta))

        state = RaycastRoversState(
            step_count=jnp.int32(0),
            agent_pos=init_pos,
            agent_vel=jnp.zeros((2, 2), dtype=jnp.float32),
            agent_theta=init_theta,
            agent_ang_vel=jnp.zeros((2,), dtype=jnp.float32),
            agent_cooldown=jnp.zeros((2,), dtype=jnp.int32),
            agent_health=jnp.full((2,), MAX_HEALTH, dtype=jnp.int32),
            agent_score=jnp.zeros((2,), dtype=jnp.int32),
            agent_hits=jnp.zeros((2,), dtype=jnp.int32),
            laser_active=jnp.zeros((2,), dtype=jnp.bool_),
            laser_hit=jnp.zeros((2,), dtype=jnp.bool_),
        )
        return self._get_obs(state), state

    @partial(jax.jit, static_argnums=(0,))
    def step_env(
        self,
        key: jax.Array,
        state: RaycastRoversState,
        actions: dict[str, jax.Array],
    ) -> tuple[
        dict[str, jax.Array],
        RaycastRoversState,
        dict[str, jax.Array],
        dict[str, jax.Array],
        dict[str, Any],
    ]:
        act_arr = jnp.stack(
            [
                jnp.asarray(actions["agent_0"], jnp.int32),
                jnp.asarray(actions["agent_1"], jnp.int32),
            ]
        )

        # 1. Action translation: thrust & steering torques
        u_thrust = ACTION_THRUST[act_arr]  # (2,)
        u_steer = ACTION_STEER[act_arr]  # (2,)

        # Kinematic force integration
        heading_vec = jnp.stack([jnp.cos(state.agent_theta), jnp.sin(state.agent_theta)], axis=-1)
        f_thrust = u_thrust[:, None] * F_THRUST_MAX * heading_vec
        accel = f_thrust / ROVER_MASS - LINEAR_DRAG * state.agent_vel
        new_vel = state.agent_vel + accel * DT

        # Clamp velocity magnitude to V_MAX to eliminate tunneling and maintain observation fidelity
        speed = jnp.linalg.norm(new_vel, axis=-1, keepdims=True)
        new_vel = jnp.where(speed > V_MAX, new_vel * (V_MAX / jnp.maximum(speed, 1e-6)), new_vel)

        tau = u_steer * TAU_STEER_MAX
        ang_accel = tau / ROVER_INERTIA - ANGULAR_DRAG * state.agent_ang_vel
        new_ang_vel = state.agent_ang_vel + ang_accel * DT

        cand_pos = state.agent_pos + new_vel * DT
        cand_theta = state.agent_theta + new_ang_vel * DT
        new_theta = jnp.arctan2(jnp.sin(cand_theta), jnp.cos(cand_theta))

        # 2. Collision resolution (Arena boundaries -> static pillars -> mutual rovers)
        pos_b, vel_b = _resolve_arena_bounds(cand_pos, new_vel)
        pos_p, vel_p = _resolve_pillar_collisions(pos_b, vel_b)
        final_pos, final_vel = _resolve_rover_collisions(pos_p, vel_p)

        # 3. Raycasting LiDAR computation
        norm_dists, hit_types, d_min, is_opp = _compute_lidar_distances(final_pos, new_theta)

        # 4. Action 5: Laser weapon trigger & hit resolution
        # Ray index 0 is aligned with heading theta
        can_fire = (act_arr == ACTION_INTERACT) & (state.agent_cooldown == 0)
        laser_hit = can_fire & is_opp[:, 0] & (d_min[:, 0] <= LASER_RANGE)
        laser_active = can_fire

        new_cooldown = jnp.where(
            can_fire,
            LASER_COOLDOWN_TICKS,
            jnp.maximum(0, state.agent_cooldown - 1),
        )
        new_hits = state.agent_hits + jnp.where(laser_hit, 1, 0)

        # Health & Score updates
        dmg_on_0 = laser_hit[1].astype(jnp.int32)
        dmg_on_1 = laser_hit[0].astype(jnp.int32)
        new_health = jnp.maximum(0, state.agent_health - jnp.stack([dmg_on_0, dmg_on_1]))

        new_score = state.agent_score + jnp.where(laser_hit, 10, 0)

        # Reward formulation:
        # +2.0 for landing laser hit, -1.0 for being hit
        # Small shaping reward for orienting towards the opponent
        angle_to_1 = jnp.arctan2(final_pos[1, 1] - final_pos[0, 1], final_pos[1, 0] - final_pos[0, 0])
        angle_to_0 = jnp.arctan2(final_pos[0, 1] - final_pos[1, 1], final_pos[0, 0] - final_pos[1, 0])
        align_0 = jnp.cos(angle_to_1 - new_theta[0]) * 0.01
        align_1 = jnp.cos(angle_to_0 - new_theta[1]) * 0.01

        rew_0 = jnp.where(laser_hit[0], 2.0, 0.0) - jnp.where(laser_hit[1], 1.0, 0.0) + align_0
        rew_1 = jnp.where(laser_hit[1], 2.0, 0.0) - jnp.where(laser_hit[0], 1.0, 0.0) + align_1

        next_step = state.step_count + 1
        done = next_step >= self.max_steps
        dones = {"agent_0": done, "agent_1": done, "__all__": done}
        rewards = {"agent_0": rew_0, "agent_1": rew_1}

        next_state = RaycastRoversState(
            step_count=next_step,
            agent_pos=final_pos,
            agent_vel=final_vel,
            agent_theta=new_theta,
            agent_ang_vel=new_ang_vel,
            agent_cooldown=new_cooldown,
            agent_health=new_health,
            agent_score=new_score,
            agent_hits=new_hits,
            laser_active=laser_active,
            laser_hit=laser_hit,
        )

        obs = self._get_obs(next_state)
        info = {
            "score_0": next_state.agent_score[0],
            "score_1": next_state.agent_score[1],
            "hits_0": next_state.agent_hits[0],
            "hits_1": next_state.agent_hits[1],
            "laser_hit_0": laser_hit[0],
            "laser_hit_1": laser_hit[1],
            "step": next_step,
        }
        return obs, next_state, rewards, dones, info

    def _get_obs(self, state: RaycastRoversState) -> dict[str, jax.Array]:
        norm_dists, hit_types, _, _ = _compute_lidar_distances(state.agent_pos, state.agent_theta)

        pos = state.agent_pos  # (2, 2)
        vel = state.agent_vel  # (2, 2)
        theta = state.agent_theta  # (2,)
        ang_vel = state.agent_ang_vel  # (2,)
        cooldown = state.agent_cooldown  # (2,)
        health = state.agent_health  # (2,)

        # Rover self state (8 channels)
        arena_size = jnp.array([ARENA_W, ARENA_H], dtype=jnp.float32)
        norm_pos = pos / arena_size  # (2, 2)
        norm_vel = (vel + V_MAX) / (2.0 * V_MAX)  # (2, 2)
        norm_heading = jnp.stack([(jnp.cos(theta) + 1.0) * 0.5, (jnp.sin(theta) + 1.0) * 0.5], axis=-1)  # (2, 2)
        norm_ang_vel = (ang_vel[:, None] + OMEGA_MAX) / (2.0 * OMEGA_MAX)  # (2, 1)
        norm_cooldown = cooldown[:, None].astype(jnp.float32) / float(LASER_COOLDOWN_TICKS)  # (2, 1)

        # Opponent relative features (6 channels)
        opp_pos = jnp.stack([pos[1], pos[0]], axis=0)  # (2, 2)
        opp_cooldown = jnp.stack([cooldown[1], cooldown[0]], axis=0)[:, None].astype(jnp.float32) / float(LASER_COOLDOWN_TICKS)

        rel_vec = opp_pos - pos  # (2, 2)
        norm_rel_pos = (rel_vec / arena_size + 1.0) * 0.5  # (2, 2)
        rel_dist = jnp.linalg.norm(rel_vec, axis=-1, keepdims=True)  # (2, 1)
        norm_rel_dist = rel_dist / LIDAR_MAX_DIST  # (2, 1)

        angle_to_opp = jnp.arctan2(rel_vec[:, 1], rel_vec[:, 0])  # (2,)
        rel_heading = angle_to_opp - theta  # (2,)
        norm_rel_heading = jnp.stack([(jnp.cos(rel_heading) + 1.0) * 0.5, (jnp.sin(rel_heading) + 1.0) * 0.5], axis=-1)  # (2, 2)

        # Game state features (2 channels)
        norm_health = health[:, None].astype(jnp.float32) / float(MAX_HEALTH)  # (2, 1)
        norm_step = jnp.full((2, 1), state.step_count.astype(jnp.float32) / float(self.max_steps), dtype=jnp.float32)  # (2, 1)

        # Full observation concatenation: 16 + 16 + 8 + 6 + 2 = 48 channels
        all_obs = jnp.concatenate(
            [
                norm_dists,
                hit_types,
                norm_pos,
                norm_vel,
                norm_heading,
                norm_ang_vel,
                norm_cooldown,
                norm_rel_pos,
                norm_rel_dist,
                norm_rel_heading,
                opp_cooldown,
                norm_health,
                norm_step,
            ],
            axis=-1,
        )
        all_obs = jnp.clip(all_obs, 0.0, 1.0)
        return {"agent_0": all_obs[0], "agent_1": all_obs[1]}
