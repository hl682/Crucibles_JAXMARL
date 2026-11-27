"""Orbital Tug: Pure-JAX 2D Rigid-Body Physics Multi-Agent Environment (v2 Flagship).

Two cooperative space tugs navigate continuous 2D space, applying discrete thrusters
and rotational torques to transport a heavy cargo payload into a designated orbital docking bay.
Physics engine is implemented purely in JAX using semi-implicit Euler numerical integration,
pairwise normal impulse collision dynamics, Baumgarte positional overlap projection,
aerodynamic drag, and boundary restitution.
"""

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

# Arena and physical constants
ARENA_WIDTH = 20.0
ARENA_HEIGHT = 20.0
MAX_STEPS = 180
DT = 0.05
LINEAR_DRAG = 0.05
ANGULAR_DRAG = 0.1
RESTITUTION = 0.4
BAUMGARTE_BETA = 0.5
WALL_RESTITUTION = 0.5
V_MAX = 15.0
OMEGA_MAX = 10.0

# Thruster forces
F_MAIN = 8.0
F_REVERSE = 4.0
TORQUE_STEER = 6.0
F_BOOST = 14.0

# Docking parameters
DOCK_RADIUS = 2.5
DOCK_MAX_SPEED = 1.2
DOCK_PROGRESS_RATE = 0.05
DOCK_DECAY_RATE = 0.02

# Body properties: 0: Tug 0, 1: Tug 1, 2: Heavy Cargo Payload
BODY_MASS = jnp.array([1.0, 1.0, 10.0], dtype=jnp.float32)
BODY_INV_MASS = jnp.array([1.0, 1.0, 0.1], dtype=jnp.float32)
BODY_RADIUS = jnp.array([0.5, 0.5, 1.2], dtype=jnp.float32)
# Moment of inertia for solid disks: I = 0.5 * m * r^2
BODY_INERTIA = 0.5 * BODY_MASS * (BODY_RADIUS**2)
BODY_INV_INERTIA = 1.0 / (BODY_INERTIA + 1e-6)


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class OrbitalTugState:
    step_count: jax.Array  # () int32
    body_pos: jax.Array  # (3, 2) float32 [Tug 0, Tug 1, Cargo]
    body_vel: jax.Array  # (3, 2) float32
    body_angle: jax.Array  # (3,) float32 heading radians in [-pi, pi]
    body_ang_vel: jax.Array  # (3,) float32 angular velocity
    body_mass: jax.Array  # (3,) float32 [1.0, 1.0, 10.0]
    body_inv_mass: jax.Array  # (3,) float32 [1.0, 1.0, 0.1]
    body_radius: jax.Array  # (3,) float32 [0.5, 0.5, 1.2]
    target_dock_pos: jax.Array  # (2,) float32 docking coordinates
    docked_progress: jax.Array  # () float32 hold progress in [0, 1]
    step_rewards: jax.Array  # (2,) float32
    score: jax.Array  # () int32
    deliveries: jax.Array  # () int32
    docked: jax.Array  # () bool
    prev_cargo_dist: jax.Array  # () float32 distance to dock on previous step

    def tree_flatten(self):
        children = (
            self.step_count,
            self.body_pos,
            self.body_vel,
            self.body_angle,
            self.body_ang_vel,
            self.body_mass,
            self.body_inv_mass,
            self.body_radius,
            self.target_dock_pos,
            self.docked_progress,
            self.step_rewards,
            self.score,
            self.deliveries,
            self.docked,
            self.prev_cargo_dist,
        )
        return children, None

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        return cls(*children)


class OrbitalTugEnv(MultiAgentEnv[OrbitalTugState]):
    """Pure-JAX 2D Rigid-Body Physics Multi-Agent Space Tug and Cargo Transport Environment."""

    name = "orbital_tug_v2"

    def __init__(
        self,
        max_steps: int = MAX_STEPS,
        arena_width: float = ARENA_WIDTH,
        arena_height: float = ARENA_HEIGHT,
    ):
        self.max_steps = max_steps
        self.arena_width = arena_width
        self.arena_height = arena_height
        self.num_agents = 2
        self.agents = ["agent_0", "agent_1"]
        # 32-dimensional normalized float32 observation vector in [0.0, 1.0]
        self.obs_dim = 32
        self.observation_spaces = {
            a: Box(low=0.0, high=1.0, shape=(self.obs_dim,), dtype=jnp.float32)
            for a in self.agents
        }
        self.action_spaces = {
            a: Discrete(NUM_ARCADE_ACTIONS) for a in self.agents
        }

    @partial(jax.jit, static_argnums=(0,))
    def reset(self, key: jax.Array) -> tuple[dict[str, jax.Array], OrbitalTugState]:
        k_c, k_d, k_a0, k_a1 = jax.random.split(key, 4)

        # Cargo placed in center-left quadrant
        cargo_pos = jnp.array(
            [
                7.0 + 3.0 * jax.random.uniform(k_c),
                7.0 + 3.0 * jax.random.uniform(jax.random.fold_in(k_c, 1)),
            ],
            dtype=jnp.float32,
        )

        # Dock placed in upper-right quadrant
        dock_pos = jnp.array(
            [
                15.0 + 3.0 * jax.random.uniform(k_d),
                15.0 + 3.0 * jax.random.uniform(jax.random.fold_in(k_d, 1)),
            ],
            dtype=jnp.float32,
        )

        # Tugs flanking cargo on perimeter
        pos_0 = cargo_pos + jnp.array(
            [
                -2.2 + 0.4 * jax.random.uniform(k_a0),
                -1.2 + 0.4 * jax.random.uniform(jax.random.fold_in(k_a0, 1)),
            ],
            dtype=jnp.float32,
        )
        pos_1 = cargo_pos + jnp.array(
            [
                -1.2 + 0.4 * jax.random.uniform(k_a1),
                -2.2 + 0.4 * jax.random.uniform(jax.random.fold_in(k_a1, 1)),
            ],
            dtype=jnp.float32,
        )

        body_pos = jnp.stack([pos_0, pos_1, cargo_pos], axis=0)
        body_vel = jnp.zeros((3, 2), dtype=jnp.float32)

        # Initial headings point toward dock
        ang_0 = jnp.arctan2(dock_pos[1] - pos_0[1], dock_pos[0] - pos_0[0])
        ang_1 = jnp.arctan2(dock_pos[1] - pos_1[1], dock_pos[0] - pos_1[0])
        body_angle = jnp.array([ang_0, ang_1, 0.0], dtype=jnp.float32)
        body_ang_vel = jnp.zeros((3,), dtype=jnp.float32)

        init_dist = jnp.linalg.norm(cargo_pos - dock_pos)

        state = OrbitalTugState(
            step_count=jnp.int32(0),
            body_pos=body_pos,
            body_vel=body_vel,
            body_angle=body_angle,
            body_ang_vel=body_ang_vel,
            body_mass=BODY_MASS,
            body_inv_mass=BODY_INV_MASS,
            body_radius=BODY_RADIUS,
            target_dock_pos=dock_pos,
            docked_progress=jnp.float32(0.0),
            step_rewards=jnp.zeros((2,), dtype=jnp.float32),
            score=jnp.int32(0),
            deliveries=jnp.int32(0),
            docked=jnp.bool_(False),
            prev_cargo_dist=init_dist,
        )
        return self._get_obs(state), state

    @partial(jax.jit, static_argnums=(0,))
    def step_env(
        self,
        key: jax.Array,
        state: OrbitalTugState,
        actions: dict[str, jax.Array],
    ) -> tuple[
        dict[str, jax.Array],
        OrbitalTugState,
        dict[str, jax.Array],
        dict[str, jax.Array],
        dict[str, Any],
    ]:
        a0 = actions["agent_0"]
        a1 = actions["agent_1"]
        acts = jnp.stack([a0, a1], axis=0)

        # 1. Map discrete actions to thruster force & rotational torque for the two tugs
        # Tug 0
        h0 = jnp.array([jnp.cos(state.body_angle[0]), jnp.sin(state.body_angle[0])], dtype=jnp.float32)
        f_mag0 = jnp.where(acts[0] == ACTION_UP, F_MAIN, 0.0)
        f_mag0 = jnp.where(acts[0] == ACTION_DOWN, -F_REVERSE, f_mag0)
        f_mag0 = jnp.where(acts[0] == ACTION_INTERACT, F_BOOST, f_mag0)
        force_0 = f_mag0 * h0
        torque_0 = jnp.where(acts[0] == ACTION_LEFT, TORQUE_STEER, 0.0)
        torque_0 = jnp.where(acts[0] == ACTION_RIGHT, -TORQUE_STEER, torque_0)

        # Tug 1
        h1 = jnp.array([jnp.cos(state.body_angle[1]), jnp.sin(state.body_angle[1])], dtype=jnp.float32)
        f_mag1 = jnp.where(acts[1] == ACTION_UP, F_MAIN, 0.0)
        f_mag1 = jnp.where(acts[1] == ACTION_DOWN, -F_REVERSE, f_mag1)
        f_mag1 = jnp.where(acts[1] == ACTION_INTERACT, F_BOOST, f_mag1)
        force_1 = f_mag1 * h1
        torque_1 = jnp.where(acts[1] == ACTION_LEFT, TORQUE_STEER, 0.0)
        torque_1 = jnp.where(acts[1] == ACTION_RIGHT, -TORQUE_STEER, torque_1)

        # Cargo (index 2) has no thrusters
        forces = jnp.stack([force_0, force_1, jnp.zeros((2,), dtype=jnp.float32)], axis=0)  # (3, 2)
        torques = jnp.stack([torque_0, torque_1, jnp.float32(0.0)], axis=0)  # (3,)

        # 2. Semi-implicit Euler numerical integration
        # Acceleration with linear and angular drag
        acc = forces * state.body_inv_mass[:, None] - LINEAR_DRAG * state.body_vel
        ang_acc = torques * BODY_INV_INERTIA - ANGULAR_DRAG * state.body_ang_vel

        vel_unclamped = state.body_vel + acc * DT
        ang_vel_unclamped = state.body_ang_vel + ang_acc * DT

        # Velocity and angular velocity clamping
        speed = jnp.linalg.norm(vel_unclamped, axis=-1, keepdims=True)
        scale = jnp.minimum(1.0, V_MAX / (speed + 1e-6))
        new_vel = vel_unclamped * scale
        new_ang_vel = jnp.clip(ang_vel_unclamped, -OMEGA_MAX, OMEGA_MAX)

        # 3. Pure-JAX Pairwise Normal Impulse Collision Dynamics
        # Pairwise displacement: dp[i, j] = pos[j] - pos[i]
        dp = state.body_pos[None, :, :] - state.body_pos[:, None, :]  # (3, 3, 2)
        dist = jnp.linalg.norm(dp, axis=-1, keepdims=True)  # (3, 3, 1)
        n = dp / (dist + 1e-6)  # (3, 3, 2) normal pointing from i to j

        radii_sum = state.body_radius[:, None, None] + state.body_radius[None, :, None]  # (3, 3, 1)
        delta = jnp.maximum(0.0, radii_sum - dist)  # (3, 3, 1) overlap

        # Relative velocity: dv[i, j] = vel[j] - vel[i]
        dv = new_vel[None, :, :] - new_vel[:, None, :]  # (3, 3, 2)
        v_n = jnp.sum(dv * n, axis=-1, keepdims=True)  # (3, 3, 1)

        is_colliding = (delta > 0.0) & (v_n < 0.0)
        diag_mask = ~jnp.eye(3, dtype=jnp.bool_)[:, :, None]
        valid_collision = is_colliding & diag_mask

        inv_m_sum = state.body_inv_mass[:, None, None] + state.body_inv_mass[None, :, None]  # (3, 3, 1)
        J_n = jnp.where(valid_collision, -(1.0 + RESTITUTION) * v_n / (inv_m_sum + 1e-6), 0.0)  # (3, 3, 1)

        # Normal impulse on body i: -J_n * n
        impulse_i = -J_n * n  # (3, 3, 2)
        net_impulse = jnp.sum(impulse_i, axis=1)  # (3, 2)
        resolved_vel = new_vel + net_impulse * state.body_inv_mass[:, None]

        # Tangential contact friction and spin coupling
        t_vec = jnp.stack([-n[:, :, 1], n[:, :, 0]], axis=-1)  # (3, 3, 2)
        v_surf_i = resolved_vel[:, None, :] + (new_ang_vel[:, None, None] * state.body_radius[:, None, None]) * t_vec
        v_surf_j = resolved_vel[None, :, :] - (new_ang_vel[None, :, None] * state.body_radius[None, :, None]) * t_vec
        dv_surf = v_surf_j - v_surf_i
        v_t = jnp.sum(dv_surf * t_vec, axis=-1, keepdims=True)

        rot_denom = (
            inv_m_sum
            + (state.body_radius[:, None, None] ** 2) * BODY_INV_INERTIA[:, None, None]
            + (state.body_radius[None, :, None] ** 2) * BODY_INV_INERTIA[None, :, None]
        )
        mu = 0.2
        J_t_raw = -v_t / (rot_denom + 1e-6)
        J_t = jnp.where(valid_collision, jnp.clip(J_t_raw, -mu * J_n, mu * J_n), 0.0)

        tangent_impulse_i = -J_t * t_vec
        net_t_impulse = jnp.sum(tangent_impulse_i, axis=1)
        resolved_vel = resolved_vel + net_t_impulse * state.body_inv_mass[:, None]

        torque_impulse_i = jnp.sum(-J_t[:, :, 0] * state.body_radius[:, None], axis=1)
        resolved_ang_vel = new_ang_vel + torque_impulse_i * BODY_INV_INERTIA

        # 4. Baumgarte Positional Overlap Projection (prevents interpenetration)
        m_sum = state.body_mass[:, None, None] + state.body_mass[None, :, None]
        mass_weight = state.body_mass[None, :, None] / (m_sum + 1e-6)
        dp_proj = jnp.where(diag_mask, -mass_weight * delta * n * BAUMGARTE_BETA, 0.0)
        net_dp = jnp.sum(dp_proj, axis=1)
        corrected_pos = state.body_pos + net_dp

        # 5. Position & Heading Update
        pos = corrected_pos + resolved_vel * DT
        ang = state.body_angle + resolved_ang_vel * DT
        # Normalize heading angle to [-pi, pi]
        ang = jnp.arctan2(jnp.sin(ang), jnp.cos(ang))

        # 6. Arena Boundary Collisions & Clamping [0, ARENA_WIDTH] x [0, ARENA_HEIGHT]
        rad = state.body_radius
        vel = resolved_vel

        # Left wall
        hit_left = (pos[:, 0] < rad) & (vel[:, 0] < 0.0)
        vel = vel.at[:, 0].set(jnp.where(hit_left, -WALL_RESTITUTION * vel[:, 0], vel[:, 0]))
        pos = pos.at[:, 0].set(jnp.maximum(pos[:, 0], rad))

        # Right wall
        hit_right = (pos[:, 0] > self.arena_width - rad) & (vel[:, 0] > 0.0)
        vel = vel.at[:, 0].set(jnp.where(hit_right, -WALL_RESTITUTION * vel[:, 0], vel[:, 0]))
        pos = pos.at[:, 0].set(jnp.minimum(pos[:, 0], self.arena_width - rad))

        # Bottom wall
        hit_bot = (pos[:, 1] < rad) & (vel[:, 1] < 0.0)
        vel = vel.at[:, 1].set(jnp.where(hit_bot, -WALL_RESTITUTION * vel[:, 1], vel[:, 1]))
        pos = pos.at[:, 1].set(jnp.maximum(pos[:, 1], rad))

        # Top wall
        hit_top = (pos[:, 1] > self.arena_height - rad) & (vel[:, 1] > 0.0)
        vel = vel.at[:, 1].set(jnp.where(hit_top, -WALL_RESTITUTION * vel[:, 1], vel[:, 1]))
        pos = pos.at[:, 1].set(jnp.minimum(pos[:, 1], self.arena_height - rad))

        # 7. Docking & Delivery Logic
        cargo_pos = pos[2]
        cargo_vel = vel[2]
        cargo_speed = jnp.linalg.norm(cargo_vel)
        dock_pos = state.target_dock_pos
        curr_cargo_dist = jnp.linalg.norm(cargo_pos - dock_pos)

        in_dock_zone = (curr_cargo_dist <= DOCK_RADIUS) & (cargo_speed <= DOCK_MAX_SPEED)
        docked_progress = jnp.where(
            in_dock_zone,
            jnp.minimum(1.0, state.docked_progress + DOCK_PROGRESS_RATE),
            jnp.maximum(0.0, state.docked_progress - DOCK_DECAY_RATE),
        )
        is_docked = docked_progress >= 1.0

        # Rewards
        # (a) Dense progress reward for cargo approaching target dock
        progress_reward = 2.0 * (state.prev_cargo_dist - curr_cargo_dist)
        # (b) Holding reward while stabilized inside docking zone
        dock_hold_reward = jnp.where(in_dock_zone, 0.1, 0.0)
        # (c) Completion reward on sustained docking
        delivery_reward = jnp.where(is_docked, 25.0, 0.0)
        # (d) Step & thruster energy conservation penalties
        act_firing_0 = acts[0] != ACTION_NOOP
        act_firing_1 = acts[1] != ACTION_NOOP
        energy_penalty = 0.002 * (act_firing_0.astype(jnp.float32) + act_firing_1.astype(jnp.float32))
        step_penalty = 0.005

        step_rew = progress_reward + dock_hold_reward + delivery_reward - energy_penalty - step_penalty
        step_rewards = jnp.array([step_rew, step_rew], dtype=jnp.float32)

        new_score = state.score + jnp.where(is_docked, jnp.int32(25), jnp.int32(0))
        new_deliveries = state.deliveries + jnp.where(is_docked, jnp.int32(1), jnp.int32(0))

        # When cargo is delivered, reposition cargo and dock target for continuous play
        k_respawn, k_dock = jax.random.split(key)
        new_cargo_pos = jnp.array(
            [
                6.0 + 3.0 * jax.random.uniform(k_respawn),
                6.0 + 3.0 * jax.random.uniform(jax.random.fold_in(k_respawn, 1)),
            ],
            dtype=jnp.float32,
        )
        new_dock_pos = jnp.array(
            [
                15.0 + 3.0 * jax.random.uniform(k_dock),
                15.0 + 3.0 * jax.random.uniform(jax.random.fold_in(k_dock, 1)),
            ],
            dtype=jnp.float32,
        )

        pos = pos.at[2].set(jnp.where(is_docked, new_cargo_pos, pos[2]))
        vel = vel.at[2].set(jnp.where(is_docked, jnp.zeros(2, dtype=jnp.float32), vel[2]))
        target_dock = jnp.where(is_docked, new_dock_pos, dock_pos)
        docked_progress = jnp.where(is_docked, 0.0, docked_progress)

        next_prev_dist = jnp.where(is_docked, jnp.linalg.norm(pos[2] - target_dock), curr_cargo_dist)

        next_step = state.step_count + 1
        done = next_step >= self.max_steps

        next_state = OrbitalTugState(
            step_count=next_step,
            body_pos=pos,
            body_vel=vel,
            body_angle=ang,
            body_ang_vel=resolved_ang_vel,
            body_mass=state.body_mass,
            body_inv_mass=state.body_inv_mass,
            body_radius=state.body_radius,
            target_dock_pos=target_dock,
            docked_progress=docked_progress,
            step_rewards=step_rewards,
            score=new_score,
            deliveries=new_deliveries,
            docked=is_docked,
            prev_cargo_dist=next_prev_dist,
        )

        obs = self._get_obs(next_state)
        rewards = {"agent_0": step_rew, "agent_1": step_rew}
        dones = {"agent_0": done, "agent_1": done, "__all__": done}
        info = {
            "score": new_score,
            "deliveries": new_deliveries,
            "docked_progress": docked_progress,
            "step": next_step,
        }
        return obs, next_state, rewards, dones, info

    def _get_obs(self, state: OrbitalTugState) -> dict[str, jax.Array]:
        W, H = self.arena_width, self.arena_height
        diag = jnp.sqrt(W * W + H * H)
        v_scale = V_MAX
        w_scale = OMEGA_MAX

        cargo_pos = state.body_pos[2]
        cargo_vel = state.body_vel[2]
        cargo_angle = state.body_angle[2]
        cargo_ang_vel = state.body_ang_vel[2]
        dock_pos = state.target_dock_pos

        cargo_dock_dist = jnp.linalg.norm(cargo_pos - dock_pos)
        norm_cargo_dock_dist = jnp.clip(cargo_dock_dist / diag, 0.0, 1.0)

        obs_dict: dict[str, jax.Array] = {}
        for idx, name in enumerate(self.agents):
            other = 1 - idx
            ego_pos = state.body_pos[idx]
            ego_vel = state.body_vel[idx]
            ego_angle = state.body_angle[idx]
            ego_ang_vel = state.body_ang_vel[idx]

            other_pos = state.body_pos[other]
            other_vel = state.body_vel[other]
            other_angle = state.body_angle[other]

            ego_cargo_dist = jnp.linalg.norm(ego_pos - cargo_pos)
            norm_ego_cargo_dist = jnp.clip(ego_cargo_dist / diag, 0.0, 1.0)

            obs = jnp.array(
                [
                    # 1. Ego position (2)
                    jnp.clip(ego_pos[0] / W, 0.0, 1.0),
                    jnp.clip(ego_pos[1] / H, 0.0, 1.0),
                    # 2. Ego velocity (2)
                    jnp.clip((ego_vel[0] / v_scale) * 0.5 + 0.5, 0.0, 1.0),
                    jnp.clip((ego_vel[1] / v_scale) * 0.5 + 0.5, 0.0, 1.0),
                    # 3. Ego heading unit vector (2)
                    jnp.clip(jnp.cos(ego_angle) * 0.5 + 0.5, 0.0, 1.0),
                    jnp.clip(jnp.sin(ego_angle) * 0.5 + 0.5, 0.0, 1.0),
                    # 4. Ego angular velocity (1)
                    jnp.clip((ego_ang_vel / w_scale) * 0.5 + 0.5, 0.0, 1.0),
                    # 5. Partner relative position (2)
                    jnp.clip(((other_pos[0] - ego_pos[0]) / W) * 0.5 + 0.5, 0.0, 1.0),
                    jnp.clip(((other_pos[1] - ego_pos[1]) / H) * 0.5 + 0.5, 0.0, 1.0),
                    # 6. Partner relative velocity (2)
                    jnp.clip(((other_vel[0] - ego_vel[0]) / (2.0 * v_scale)) * 0.5 + 0.5, 0.0, 1.0),
                    jnp.clip(((other_vel[1] - ego_vel[1]) / (2.0 * v_scale)) * 0.5 + 0.5, 0.0, 1.0),
                    # 7. Partner heading (2)
                    jnp.clip(jnp.cos(other_angle) * 0.5 + 0.5, 0.0, 1.0),
                    jnp.clip(jnp.sin(other_angle) * 0.5 + 0.5, 0.0, 1.0),
                    # 8. Cargo relative position (2)
                    jnp.clip(((cargo_pos[0] - ego_pos[0]) / W) * 0.5 + 0.5, 0.0, 1.0),
                    jnp.clip(((cargo_pos[1] - ego_pos[1]) / H) * 0.5 + 0.5, 0.0, 1.0),
                    # 9. Cargo absolute position (2)
                    jnp.clip(cargo_pos[0] / W, 0.0, 1.0),
                    jnp.clip(cargo_pos[1] / H, 0.0, 1.0),
                    # 10. Cargo velocity (2)
                    jnp.clip((cargo_vel[0] / v_scale) * 0.5 + 0.5, 0.0, 1.0),
                    jnp.clip((cargo_vel[1] / v_scale) * 0.5 + 0.5, 0.0, 1.0),
                    # 11. Cargo heading (2)
                    jnp.clip(jnp.cos(cargo_angle) * 0.5 + 0.5, 0.0, 1.0),
                    jnp.clip(jnp.sin(cargo_angle) * 0.5 + 0.5, 0.0, 1.0),
                    # 12. Cargo angular velocity (1)
                    jnp.clip((cargo_ang_vel / w_scale) * 0.5 + 0.5, 0.0, 1.0),
                    # 13. Target dock relative to cargo (2)
                    jnp.clip(((dock_pos[0] - cargo_pos[0]) / W) * 0.5 + 0.5, 0.0, 1.0),
                    jnp.clip(((dock_pos[1] - cargo_pos[1]) / H) * 0.5 + 0.5, 0.0, 1.0),
                    # 14. Target dock relative to ego tug (2)
                    jnp.clip(((dock_pos[0] - ego_pos[0]) / W) * 0.5 + 0.5, 0.0, 1.0),
                    jnp.clip(((dock_pos[1] - ego_pos[1]) / H) * 0.5 + 0.5, 0.0, 1.0),
                    # 15. Target dock absolute position (2)
                    jnp.clip(dock_pos[0] / W, 0.0, 1.0),
                    jnp.clip(dock_pos[1] / H, 0.0, 1.0),
                    # 16. Cargo to dock distance normalized (1)
                    norm_cargo_dock_dist,
                    # 17. Ego to cargo distance normalized (1)
                    norm_ego_cargo_dist,
                    # 18. Docked progress (1)
                    jnp.clip(state.docked_progress, 0.0, 1.0),
                    # 19. Step progress (1)
                    jnp.clip(state.step_count.astype(jnp.float32) / float(self.max_steps), 0.0, 1.0),
                ],
                dtype=jnp.float32,
            )
            obs_dict[name] = obs
        return obs_dict
