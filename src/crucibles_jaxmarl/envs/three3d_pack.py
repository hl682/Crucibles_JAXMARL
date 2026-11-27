"""Crucibles v2 / Batch 6 — True-3D Spatial Physics Pack (4 two-player pure-JAX envs).

All 4 games operate in true 3D ``(x, y, z)`` space at 25Hz (dt=0.04) and pair with the
Three.js WebGL renderer + Blender ``.glb`` PBR models in the Web Arcade:

* ``sky_sumo_3d`` (1v1 PvP): 3D floating sky-ring mech brawler with jumping, charge dash,
  and shockwave knockback on a shrinking hexagonal platform. ``Discrete(36)``.
* ``robo_soccer_3d`` (1v1 PvP): 3D rocket-car arena soccer with nitro boost, jump-headers,
  and a 3D bouncing energy sphere. ``Discrete(36)``.
* ``hover_rescue_3d`` (Co-op): two 3D altitude-synced hover-drones tether & lift heavy
  reactor pods over 3D canyon pillars onto landing pads. ``Discrete(30)``.
* ``voxel_bridge_3d`` (Co-op): P0 places 3D voxel bridges across sky-island chasms while
  P1 escorts the payload cart and smashes 3D sky-slimes. ``Discrete(30)``.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from functools import partial
from typing import Callable

import jax
import jax.numpy as jnp

from crucibles_jaxmarl.core import MultiAgentEnv
from crucibles_jaxmarl.spaces import Box, Discrete

F32 = jnp.float32
I32 = jnp.int32

D3_DT = 0.04
D3_G = -22.0
D3_MAX_STEPS = 1200

_MV9 = jnp.array(
    [
        [0.0, 0.0],
        [0.0, -1.0],
        [0.0, 1.0],
        [-1.0, 0.0],
        [1.0, 0.0],
        [-0.707, -0.707],
        [0.707, -0.707],
        [-0.707, 0.707],
        [0.707, 0.707],
    ],
    dtype=F32,
)
_MV5 = _MV9[:5]


def _pytree(cls):
    cls = dataclass(frozen=True)(cls)
    names = [f.name for f in dataclasses.fields(cls)]

    def tree_flatten(self):
        return tuple(getattr(self, n) for n in names), None

    @classmethod
    def tree_unflatten(klass, aux, children):
        del aux
        return klass(*children)

    cls.tree_flatten = tree_flatten
    cls.tree_unflatten = tree_unflatten
    return jax.tree_util.register_pytree_node_class(cls)


def _dones(done: jax.Array) -> dict[str, jax.Array]:
    d = jnp.asarray(done, jnp.bool_)
    return {"agent_0": d, "agent_1": d, "__all__": d}


def _vec_to_mv9(vec: jax.Array, dead: float = 0.2) -> jax.Array:
    lx = vec[0] < -dead
    rx = vec[0] > dead
    uy = vec[1] < -dead
    dy = vec[1] > dead
    return jnp.where(
        lx & uy, 5,
        jnp.where(rx & uy, 6,
        jnp.where(lx & dy, 7,
        jnp.where(rx & dy, 8,
        jnp.where(uy, 1, jnp.where(dy, 2, jnp.where(lx, 3, jnp.where(rx, 4, 0)))))))
    ).astype(I32)


def _vec_to_mv5(vec: jax.Array, dead: float = 0.2) -> jax.Array:
    use_x = jnp.abs(vec[0]) >= jnp.abs(vec[1])
    mx = jnp.where(vec[0] > dead, 4, jnp.where(vec[0] < -dead, 3, 0))
    my = jnp.where(vec[1] > dead, 2, jnp.where(vec[1] < -dead, 1, 0))
    return jnp.where(use_x, mx, my).astype(I32)


# ======================================================================================
# 1. sky_sumo_3d (1v1 PvP 3D Shrinking Sky-Ring Mech Sumo)
# ======================================================================================
@_pytree
class SkySumoState:
    step_count: jax.Array
    pos: jax.Array       # (2, 3) x, y, z
    vel: jax.Array       # (2, 3)
    dash_cd: jax.Array   # (2,) int32
    ring_outs: jax.Array # (2,) int32
    score: jax.Array     # (2,) float32


class SkySumo3DEnv(MultiAgentEnv[SkySumoState]):
    """1v1 PvP 3D mech sumo on a shrinking elevated sky platform.

    Action ``Discrete(36)``: ``move9(0..8) + 9*jump(0..1) + 18*dash_slam(0..1)``.
    """

    name = "sky_sumo_3d"

    def __init__(self, max_steps: int = D3_MAX_STEPS):
        self.max_steps = max_steps
        self.num_agents = 2
        self.agents = ["agent_0", "agent_1"]
        self.obs_dim = 18
        self.observation_spaces = {a: Box(-2.0, 2.0, (self.obs_dim,), F32) for a in self.agents}
        self.action_spaces = {a: Discrete(36) for a in self.agents}

    def _ring_r(self, step):
        return jnp.maximum(4.2, 7.6 - 3.4 * (step / float(self.max_steps)))

    def _obs(self, s: SkySumoState) -> dict[str, jax.Array]:
        rr = self._ring_r(s.step_count)
        out = {}
        for i, a in enumerate(self.agents):
            o = 1 - i
            v = jnp.array(
                [
                    s.pos[i, 0] / 8.0,
                    s.pos[i, 1] / 8.0,
                    s.pos[i, 2] / 6.0,
                    s.vel[i, 0] / 12.0,
                    s.vel[i, 1] / 12.0,
                    s.vel[i, 2] / 12.0,
                    s.pos[o, 0] / 8.0,
                    s.pos[o, 1] / 8.0,
                    s.pos[o, 2] / 6.0,
                    s.vel[o, 0] / 12.0,
                    s.vel[o, 1] / 12.0,
                    s.dash_cd[i] / 24.0,
                    s.dash_cd[o] / 24.0,
                    rr / 8.0,
                    s.ring_outs[i] / 5.0,
                    s.ring_outs[o] / 5.0,
                    float(i),
                    s.step_count / float(self.max_steps),
                ],
                dtype=F32,
            )
            out[a] = jnp.clip(v, -2.0, 2.0)
        return out

    @partial(jax.jit, static_argnums=(0,))
    def reset(self, key: jax.Array):
        j = jax.random.uniform(key, (2, 2), minval=-0.3, maxval=0.3)
        pos = jnp.array([[-2.6, 0.0, 0.0], [2.6, 0.0, 0.0]], F32).at[:, :2].add(j)
        s = SkySumoState(
            step_count=jnp.int32(0),
            pos=pos,
            vel=jnp.zeros((2, 3), F32),
            dash_cd=jnp.zeros((2,), I32),
            ring_outs=jnp.zeros((2,), I32),
            score=jnp.zeros((2,), F32),
        )
        return self._obs(s), s

    @partial(jax.jit, static_argnums=(0,))
    def step_env(self, key: jax.Array, state: SkySumoState, actions):
        del key
        a = jnp.clip(jnp.stack([actions["agent_0"], actions["agent_1"]]).astype(I32), 0, 35)
        mv = a % 9
        jump = ((a // 9) % 2) == 1
        dash = (a // 18) == 1

        rr = self._ring_r(state.step_count)
        r_xy = jnp.sqrt(jnp.sum(state.pos[:, :2] ** 2, axis=-1))
        on_plat = (r_xy <= rr) & (state.pos[:, 2] <= 0.05) & (state.pos[:, 2] >= -0.4)

        vel = state.vel
        accel = _MV9[mv] * 22.0
        vel = vel.at[:, :2].set(vel[:, :2] * 0.90 + accel * D3_DT)
        vel = vel.at[:, 2].set(jnp.where(jump & on_plat, 8.8, vel[:, 2]) + D3_G * D3_DT)

        # Dash burst toward movement or opponent
        cd = jnp.maximum(state.dash_cd - 1, 0)
        do_d = dash & (cd == 0)
        to_o = state.pos[::-1, :2] - state.pos[:, :2]
        to_on = to_o / (jnp.sqrt(jnp.sum(to_o * to_o, axis=-1, keepdims=True)) + 1e-5)
        d_dir = jnp.where((mv > 0)[:, None], _MV9[mv], to_on)
        vel = vel.at[:, :2].add(jnp.where(do_d[:, None], d_dir * 9.5, 0.0))
        cd = jnp.where(do_d, 22, cd)

        pos = state.pos + vel * D3_DT
        # Floor support inside ring
        r_xy2 = jnp.sqrt(jnp.sum(pos[:, :2] ** 2, axis=-1))
        land = (r_xy2 <= rr) & (pos[:, 2] < 0.0) & (state.pos[:, 2] >= -0.35)
        pos = pos.at[:, 2].set(jnp.where(land, 0.0, pos[:, 2]))
        vel = vel.at[:, 2].set(jnp.where(land, jnp.maximum(0.0, vel[:, 2]), vel[:, 2]))

        # Mech-to-mech 3D collision + sumo knockback!
        diff = pos[1] - pos[0]
        dist3 = jnp.sqrt(jnp.sum(diff * diff) + 1e-6)
        hit = dist3 < 1.35
        n_xy = diff[:2] / (jnp.sqrt(jnp.sum(diff[:2] ** 2)) + 1e-5)
        imp0 = jnp.where(do_d[0], 11.5, 5.5)
        imp1 = jnp.where(do_d[1], 11.5, 5.5)
        vel = vel.at[1, :2].add(jnp.where(hit, n_xy * imp0, 0.0))
        vel = vel.at[0, :2].add(jnp.where(hit, -n_xy * imp1, 0.0))
        vel = vel.at[:, 2].add(jnp.where(hit, 2.2, 0.0))
        pos = pos.at[0, :2].add(jnp.where(hit, -n_xy * 0.35, 0.0))
        pos = pos.at[1, :2].add(jnp.where(hit, n_xy * 0.35, 0.0))

        # Ring-out detection
        fell = pos[:, 2] < -2.2
        ring_outs = state.ring_outs + fell[::-1].astype(I32)
        respawn = jnp.array([[-2.4, 0.0, 0.5], [2.4, 0.0, 0.5]], F32)
        pos = jnp.where(fell[:, None], respawn, pos)
        vel = jnp.where(fell[:, None], 0.0, vel)

        # Reward: ring-outs + center control shaping
        g0 = jnp.where(fell[1], 30.0, 0.0) + jnp.where(hit & do_d[0], 2.0, 0.0) + (r_xy2[1] - r_xy2[0]) * 0.02
        g1 = jnp.where(fell[0], 30.0, 0.0) + jnp.where(hit & do_d[1], 2.0, 0.0) + (r_xy2[0] - r_xy2[1]) * 0.02
        r0 = (g0 - g1).astype(F32)
        score = state.score + jnp.stack([jnp.where(fell[1], 30.0, 0.0), jnp.where(fell[0], 30.0, 0.0)]).astype(F32)

        nxt = state.step_count + 1
        done = (nxt >= self.max_steps) | (jnp.max(ring_outs) >= 5)
        ns = SkySumoState(step_count=nxt, pos=pos, vel=vel, dash_cd=cd, ring_outs=ring_outs, score=score)
        return self._obs(ns), ns, {"agent_0": r0, "agent_1": -r0}, _dones(done), {
            "score_0": score[0], "score_1": score[1], "ko_0": ring_outs[0], "ko_1": ring_outs[1],
        }


def _ss_heuristic(state: SkySumoState, agent_idx, key) -> jax.Array:
    del key
    idx = jnp.asarray(agent_idx, I32)
    me, en = state.pos[idx, :2], state.pos[1 - idx, :2]
    r_me = jnp.sqrt(jnp.sum(me * me))
    rr = jnp.maximum(4.2, 7.6 - 3.4 * (state.step_count / float(D3_MAX_STEPS)))
    # Stay inside safe center if near edge, else charge rival toward the rim
    near_edge = r_me > rr * 0.72
    tgt_vec = jnp.where(near_edge, -me, en - me)
    mv = _vec_to_mv9(tgt_vec, 0.15)
    dist = jnp.sqrt(jnp.sum((en - me) ** 2))
    dash = (~near_edge) & (dist < 3.6) & (state.dash_cd[idx] == 0)
    return (mv + 18 * dash.astype(I32)).astype(I32)


# ======================================================================================
# 2. robo_soccer_3d (1v1 PvP 3D Rocket-Car Soccer)
# ======================================================================================
RS_X = 11.0
RS_Y = 7.0
RS_Z = 6.5
RS_GOAL_Y = 2.6


@_pytree
class RoboSoccerState:
    step_count: jax.Array
    pos: jax.Array       # (2, 3)
    vel: jax.Array       # (2, 3)
    boost: jax.Array     # (2,) float32 (0..100)
    ball_pos: jax.Array  # (3,)
    ball_vel: jax.Array  # (3,)
    goals: jax.Array     # (2,) int32
    score: jax.Array     # (2,) float32


class RoboSoccer3DEnv(MultiAgentEnv[RoboSoccerState]):
    """1v1 PvP 3D Rocket-Car Soccer with nitro boost, jump-headers & 3D bouncing sphere.

    Action ``Discrete(36)``: ``move9(0..8) + 9*jump(0..1) + 18*boost(0..1)``.
    """

    name = "robo_soccer_3d"

    def __init__(self, max_steps: int = D3_MAX_STEPS):
        self.max_steps = max_steps
        self.num_agents = 2
        self.agents = ["agent_0", "agent_1"]
        self.obs_dim = 22
        self.observation_spaces = {a: Box(-2.0, 2.0, (self.obs_dim,), F32) for a in self.agents}
        self.action_spaces = {a: Discrete(36) for a in self.agents}

    def _obs(self, s: RoboSoccerState) -> dict[str, jax.Array]:
        out = {}
        for i, a in enumerate(self.agents):
            o = 1 - i
            v = jnp.array(
                [
                    s.pos[i, 0] / RS_X, s.pos[i, 1] / RS_Y, s.pos[i, 2] / RS_Z,
                    s.vel[i, 0] / 14.0, s.vel[i, 1] / 14.0, s.vel[i, 2] / 12.0,
                    s.boost[i] / 100.0,
                    s.pos[o, 0] / RS_X, s.pos[o, 1] / RS_Y, s.pos[o, 2] / RS_Z,
                    s.ball_pos[0] / RS_X, s.ball_pos[1] / RS_Y, s.ball_pos[2] / RS_Z,
                    s.ball_vel[0] / 16.0, s.ball_vel[1] / 16.0, s.ball_vel[2] / 14.0,
                    (s.ball_pos[0] - s.pos[i, 0]) / RS_X,
                    (s.ball_pos[1] - s.pos[i, 1]) / RS_Y,
                    s.goals[i] / 5.0,
                    s.goals[o] / 5.0,
                    float(i),
                    s.step_count / float(self.max_steps),
                ],
                dtype=F32,
            )
            out[a] = jnp.clip(v, -2.0, 2.0)
        return out

    @partial(jax.jit, static_argnums=(0,))
    def reset(self, key: jax.Array):
        j = jax.random.uniform(key, (2,), minval=-0.3, maxval=0.3)
        s = RoboSoccerState(
            step_count=jnp.int32(0),
            pos=jnp.array([[-6.5, 0.0, 0.0], [6.5, 0.0, 0.0]], F32),
            vel=jnp.zeros((2, 3), F32),
            boost=jnp.array([100.0, 100.0], F32),
            ball_pos=jnp.array([0.0, j[0], 1.2], F32),
            ball_vel=jnp.array([0.0, j[1], 0.0], F32),
            goals=jnp.zeros((2,), I32),
            score=jnp.zeros((2,), F32),
        )
        return self._obs(s), s

    @partial(jax.jit, static_argnums=(0,))
    def step_env(self, key: jax.Array, state: RoboSoccerState, actions):
        del key
        a = jnp.clip(jnp.stack([actions["agent_0"], actions["agent_1"]]).astype(I32), 0, 35)
        mv = a % 9
        jump = ((a // 9) % 2) == 1
        bst = ((a // 18) == 1) & (state.boost > 5.0)

        accel = _MV9[mv] * jnp.where(bst, 42.0, 25.0)[:, None]
        vel = state.vel
        vel = vel.at[:, :2].set(vel[:, :2] * 0.90 + accel * D3_DT)
        on_g = state.pos[:, 2] <= 0.05
        vel = vel.at[:, 2].set(jnp.where(jump & on_g, 8.5, vel[:, 2]) + D3_G * D3_DT)
        boost = jnp.where(bst, jnp.maximum(0.0, state.boost - 2.2), jnp.minimum(100.0, state.boost + 0.9))

        pos = state.pos + vel * D3_DT
        pos = pos.at[:, 0].set(jnp.clip(pos[:, 0], -RS_X + 0.8, RS_X - 0.8))
        pos = pos.at[:, 1].set(jnp.clip(pos[:, 1], -RS_Y + 0.8, RS_Y - 0.8))
        pos = pos.at[:, 2].set(jnp.maximum(0.0, pos[:, 2]))
        vel = vel.at[:, 2].set(jnp.where(pos[:, 2] <= 0.0, jnp.maximum(0.0, vel[:, 2]), vel[:, 2]))

        # 3D ball integration + arena bounce
        bv = state.ball_vel * 0.992
        bv = bv.at[2].add(D3_G * 0.65 * D3_DT)
        bp = state.ball_pos + bv * D3_DT

        # Floor & ceiling bounce
        hit_fl = bp[2] < 0.85
        bp = bp.at[2].set(jnp.where(hit_fl, 0.85, jnp.minimum(RS_Z - 0.85, bp[2])))
        bv = bv.at[2].set(jnp.where(hit_fl, jnp.abs(bv[2]) * 0.72, bv[2]))
        # Side wall bounce
        hit_sy = jnp.abs(bp[1]) > (RS_Y - 0.85)
        bp = bp.at[1].set(jnp.clip(bp[1], -(RS_Y - 0.85), RS_Y - 0.85))
        bv = bv.at[1].set(jnp.where(hit_sy, -bv[1] * 0.85, bv[1]))

        # Car-ball 3D collisions
        touch = jnp.zeros((2,), jnp.bool_)
        for i in range(2):
            diff = bp - (pos[i] + jnp.array([0.0, 0.0, 0.55], F32))
            d = jnp.sqrt(jnp.sum(diff * diff) + 1e-6)
            hit = d < 1.65
            n = diff / d
            kick = jnp.where(bst[i], 13.0, 8.8)
            bv = jnp.where(hit, n * kick + vel[i] * 0.65 + jnp.array([0.0, 0.0, 2.6], F32), bv)
            bp = jnp.where(hit, bp + n * (1.65 - d), bp)
            touch = touch.at[i].set(hit)

        # Goal check (x > RS_X - 0.7 and |y| < RS_GOAL_Y -> P0 scores; x < -RS_X + 0.7 -> P1 scores)
        in_mouth = (jnp.abs(bp[1]) < RS_GOAL_Y) & (bp[2] < 3.6)
        g0_hit = (bp[0] > RS_X - 0.85) & in_mouth
        g1_hit = (bp[0] < -RS_X + 0.85) & in_mouth
        # Non-goal end wall bounce
        hit_end = (jnp.abs(bp[0]) > RS_X - 0.85) & (~in_mouth)
        bp = bp.at[0].set(jnp.where(hit_end, jnp.clip(bp[0], -(RS_X - 0.85), RS_X - 0.85), bp[0]))
        bv = bv.at[0].set(jnp.where(hit_end, -bv[0] * 0.85, bv[0]))

        scored = g0_hit | g1_hit
        goals = state.goals + jnp.stack([g0_hit, g1_hit]).astype(I32)
        bp = jnp.where(scored, jnp.array([0.0, 0.0, 1.4], F32), bp)
        bv = jnp.where(scored, jnp.zeros((3,), F32), bv)
        pos = jnp.where(scored, jnp.array([[-6.5, 0.0, 0.0], [6.5, 0.0, 0.0]], F32), pos)
        vel = jnp.where(scored, jnp.zeros((2, 3), F32), vel)

        # Zero-sum reward with gentle ball-x progress shaping
        dx_ball = jnp.where(scored, 0.0, bp[0] - state.ball_pos[0])
        r0 = (
            jnp.where(g0_hit, 30.0, 0.0)
            - jnp.where(g1_hit, 30.0, 0.0)
            + dx_ball * 0.25
            + jnp.where(touch[0], 0.4, 0.0)
            - jnp.where(touch[1], 0.4, 0.0)
        ).astype(F32)
        score = state.score + jnp.stack([jnp.where(g0_hit, 30.0, 0.0), jnp.where(g1_hit, 30.0, 0.0)]).astype(F32)

        nxt = state.step_count + 1
        done = (nxt >= self.max_steps) | (jnp.max(goals) >= 5)
        ns = RoboSoccerState(
            step_count=nxt, pos=pos, vel=vel, boost=boost, ball_pos=bp, ball_vel=bv, goals=goals, score=score,
        )
        return self._obs(ns), ns, {"agent_0": r0, "agent_1": -r0}, _dones(done), {
            "score_0": score[0], "score_1": score[1], "goals_0": goals[0], "goals_1": goals[1],
        }


def _rs_heuristic(state: RoboSoccerState, agent_idx, key) -> jax.Array:
    del key
    idx = jnp.asarray(agent_idx, I32)
    me = state.pos[idx, :2]
    bp = state.ball_pos[:2]
    # Target opponent goal center: P0 attacks (+RS_X, 0), P1 attacks (-RS_X, 0)
    goal = jnp.array([jnp.where(idx == 0, RS_X, -RS_X), 0.0], F32)
    to_g = goal - bp
    to_g_n = to_g / (jnp.sqrt(jnp.sum(to_g * to_g)) + 1e-5)
    # Staging point directly behind the ball along the shot line toward the goal
    behind = bp - to_g_n * 1.8
    me_to_b = bp - me
    d_mb = jnp.sqrt(jnp.sum(me_to_b * me_to_b) + 1e-5)
    align_cos = jnp.sum((me_to_b / d_mb) * to_g_n)
    aligned = (align_cos > 0.72) & (d_mb < 4.5)
    # If on wrong side of ball, loop slightly sideways so we never own-goal
    wrong_side = align_cos < 0.0
    side_y = jnp.where(me[1] >= bp[1], 1.8, -1.8)
    detour = jnp.array([behind[0], jnp.clip(bp[1] + side_y, -RS_Y + 1.0, RS_Y - 1.0)], F32)
    tgt = jnp.where(aligned, bp + to_g_n * 1.2, jnp.where(wrong_side & (d_mb < 2.2), detour, behind))
    mv = _vec_to_mv9(tgt - me, 0.15)
    jump = aligned & (state.ball_pos[2] > 1.6) & (d_mb < 2.0)
    bst = aligned & (state.boost[idx] > 10.0)
    return (mv + 9 * jump.astype(I32) + 18 * bst.astype(I32)).astype(I32)


# ======================================================================================
# 3. hover_rescue_3d (Co-op 3D Twin-Thruster Canyon Reactor Lift)
# ======================================================================================
HR_W, HR_D, HR_H = 16.0, 10.0, 8.0
HR_WALL_X = 8.0
HR_WALL_Z = 3.4
HR_PAD = jnp.array([13.2, 5.0, 1.0], dtype=F32)
HR_PICKUP = jnp.array([2.8, 5.0, 0.8], dtype=F32)


@_pytree
class HoverRescueState:
    step_count: jax.Array
    pos: jax.Array        # (2, 3)
    vel: jax.Array        # (2, 3)
    pod_pos: jax.Array    # (3,)
    pod_vel: jax.Array    # (3,)
    tethered: jax.Array   # (2,) bool
    deliveries: jax.Array # () int32
    score: jax.Array      # () float32


class HoverRescue3DEnv(MultiAgentEnv[HoverRescueState]):
    """Co-op 3D twin-drone crane rescue: lift heavy reactor pods over a 3D canyon wall.

    Action ``Discrete(30)``: ``moveXY(0..4) + 5*moveZ(0=hover,1=up,2=down) + 15*winch(0,1)``.
    """

    name = "hover_rescue_3d"

    def __init__(self, max_steps: int = D3_MAX_STEPS):
        self.max_steps = max_steps
        self.num_agents = 2
        self.agents = ["agent_0", "agent_1"]
        self.obs_dim = 22
        self.observation_spaces = {a: Box(-2.0, 2.0, (self.obs_dim,), F32) for a in self.agents}
        self.action_spaces = {a: Discrete(30) for a in self.agents}

    def _obs(self, s: HoverRescueState) -> dict[str, jax.Array]:
        out = {}
        for i, a in enumerate(self.agents):
            o = 1 - i
            v = jnp.array(
                [
                    s.pos[i, 0] / HR_W, s.pos[i, 1] / HR_D, s.pos[i, 2] / HR_H,
                    s.vel[i, 0] / 8.0, s.vel[i, 1] / 8.0, s.vel[i, 2] / 8.0,
                    s.pos[o, 0] / HR_W, s.pos[o, 1] / HR_D, s.pos[o, 2] / HR_H,
                    s.pod_pos[0] / HR_W, s.pod_pos[1] / HR_D, s.pod_pos[2] / HR_H,
                    (s.pod_pos[0] - s.pos[i, 0]) / HR_W,
                    (s.pod_pos[1] - s.pos[i, 1]) / HR_D,
                    (s.pod_pos[2] - s.pos[i, 2]) / HR_H,
                    (HR_PAD[0] - s.pod_pos[0]) / HR_W,
                    (HR_PAD[1] - s.pod_pos[1]) / HR_D,
                    s.tethered[i].astype(F32),
                    s.tethered[o].astype(F32),
                    s.deliveries / 8.0,
                    float(i),
                    s.step_count / float(self.max_steps),
                ],
                dtype=F32,
            )
            out[a] = jnp.clip(v, -2.0, 2.0)
        return out

    @partial(jax.jit, static_argnums=(0,))
    def reset(self, key: jax.Array):
        j = jax.random.uniform(key, (), minval=-1.2, maxval=1.2)
        s = HoverRescueState(
            step_count=jnp.int32(0),
            pos=jnp.array([[2.2, 3.2, 3.2], [3.4, 6.8, 3.2]], F32),
            vel=jnp.zeros((2, 3), F32),
            pod_pos=HR_PICKUP + jnp.array([0.0, j, 0.0], F32),
            pod_vel=jnp.zeros((3,), F32),
            tethered=jnp.zeros((2,), jnp.bool_),
            deliveries=jnp.int32(0),
            score=jnp.float32(0.0),
        )
        return self._obs(s), s

    @partial(jax.jit, static_argnums=(0,))
    def step_env(self, key: jax.Array, state: HoverRescueState, actions):
        a = jnp.clip(jnp.stack([actions["agent_0"], actions["agent_1"]]).astype(I32), 0, 29)
        mv = a % 5
        mz = (a // 5) % 3
        winch = (a // 15) == 1
        vz_cmd = jnp.where(mz == 1, 4.8, jnp.where(mz == 2, -4.8, 0.0))

        vel = jnp.concatenate([_MV5[mv] * 5.2, vz_cmd[:, None]], axis=-1)
        pos = state.pos + vel * D3_DT
        pos = jnp.clip(pos, jnp.array([0.8, 0.8, 1.0], F32), jnp.array([HR_W - 0.8, HR_D - 0.8, HR_H - 0.6], F32))

        # Tether engages when winch active & drone within 4.2m of reactor pod
        d_dp = jnp.sqrt(jnp.sum((pos - state.pod_pos[None, :]) ** 2, axis=-1))
        tethered = winch & (d_dp < 4.5)
        n_teth = jnp.sum(tethered.astype(F32))

        # Reactor pod physics: requires BOTH drones (n_teth==2) to lift strongly above canyon wall!
        mid_t = jnp.sum(jnp.where(tethered[:, None], pos, 0.0), axis=0) / jnp.maximum(n_teth, 1.0)
        lift_target = mid_t - jnp.array([0.0, 0.0, 1.5], F32)
        pull = jnp.where(n_teth >= 2.0, (lift_target - state.pod_pos) * 5.5,
                         jnp.where(n_teth >= 1.0, (lift_target - state.pod_pos) * 1.6, jnp.zeros((3,), F32)))
        pod_vel = state.pod_vel * 0.85 + (pull + jnp.array([0.0, 0.0, -5.5], F32)) * D3_DT
        pod_pos = state.pod_pos + pod_vel * D3_DT
        # Canyon divider wall at x in [7.2, 8.8], z < HR_WALL_Z
        hit_wall = (pod_pos[0] > 7.2) & (pod_pos[0] < 8.8) & (pod_pos[2] < HR_WALL_Z)
        pod_pos = pod_pos.at[0].set(jnp.where(hit_wall, state.pod_pos[0], pod_pos[0]))
        pod_pos = jnp.clip(pod_pos, jnp.array([0.8, 0.8, 0.8], F32), jnp.array([HR_W - 0.8, HR_D - 0.8, HR_H - 1.0], F32))
        pod_vel = pod_vel.at[2].set(jnp.where(pod_pos[2] <= 0.81, jnp.maximum(0.0, pod_vel[2]), pod_vel[2]))

        # Delivery onto landing pad
        d_pad = jnp.sqrt(jnp.sum((pod_pos[:2] - HR_PAD[:2]) ** 2))
        delivered = (d_pad < 1.8) & (pod_pos[2] < 2.2)
        old_d = jnp.sqrt(jnp.sum((state.pod_pos[:2] - HR_PAD[:2]) ** 2))
        shaping = jnp.where(delivered, 0.0, (old_d - d_pad) * 1.4) + jnp.where(n_teth >= 2.0, 0.08, 0.0)
        rew = jnp.where(delivered, 45.0, 0.0) + shaping

        deliveries = state.deliveries + delivered.astype(I32)
        jy = jax.random.uniform(key, (), minval=-1.5, maxval=1.5)
        pod_pos = jnp.where(delivered, HR_PICKUP + jnp.array([0.0, jy, 0.0], F32), pod_pos)
        pod_vel = jnp.where(delivered, jnp.zeros((3,), F32), pod_vel)

        nxt = state.step_count + 1
        done = nxt >= self.max_steps
        score = state.score + rew
        ns = HoverRescueState(
            step_count=nxt, pos=pos, vel=vel, pod_pos=pod_pos, pod_vel=pod_vel,
            tethered=tethered, deliveries=deliveries, score=score.astype(F32),
        )
        r = rew.astype(F32)
        return self._obs(ns), ns, {"agent_0": r, "agent_1": r}, _dones(done), {
            "score": score, "deliveries": deliveries,
        }


def _hr_heuristic(state: HoverRescueState, agent_idx, key) -> jax.Array:
    del key
    idx = jnp.asarray(agent_idx, I32)
    me = state.pos[idx]
    pod = state.pod_pos
    both = jnp.all(state.tethered)
    # Offset drones slightly left/right of pod in Y
    y_off = jnp.where(idx == 0, -1.0, 1.0)
    # Phase 1: fly above pod and engage winch; Phase 2: lift high over wall (z=6.2), cross to pad, then descend
    over_wall = (pod[0] < 9.5) & (pod[2] < 4.2)
    near_pad = jnp.abs(pod[0] - HR_PAD[0]) < 1.6
    des_xy = jnp.where(both, jnp.where(over_wall, jnp.array([pod[0] + 0.5, HR_PAD[1] + y_off]), jnp.array([HR_PAD[0], HR_PAD[1] + y_off])), jnp.array([pod[0], pod[1] + y_off]))
    des_z = jnp.where(both, jnp.where(near_pad, 2.2, 6.2), pod[2] + 1.5)
    mv = _vec_to_mv5(des_xy - me[:2], 0.25)
    mz = jnp.where(des_z > me[2] + 0.3, 1, jnp.where(des_z < me[2] - 0.3, 2, 0))
    winch = jnp.sqrt(jnp.sum((me - pod) ** 2)) < 4.2
    return (mv + 5 * mz + 15 * winch.astype(I32)).astype(I32)


# ======================================================================================
# 4. voxel_bridge_3d (Co-op 3D Sky-Island Voxel Builder & Payload Escort)
# ======================================================================================
# 3 sky islands along X in [0..18], Y in [0..8]:
# Island 1: x in [0, 5], Gap 1: x in [5, 7] (2 bridge slots), Island 2: x in [7, 11],
# Gap 2: x in [11, 13] (2 bridge slots), Island 3 (Goal): x in [13, 18]
VB_W, VB_D = 18.0, 8.0
VB_SLOTS = jnp.array([[5.5, 4.0], [6.5, 4.0], [11.5, 4.0], [12.5, 4.0]], dtype=F32)
VB_GOAL = jnp.array([15.8, 4.0], dtype=F32)


@_pytree
class VoxelBridgeState:
    step_count: jax.Array
    pos: jax.Array        # (2, 3) P0=Builder, P1=Escort
    vel: jax.Array        # (2, 3)
    bridges: jax.Array    # (4,) bool placed voxel bridge blocks
    cart_x: jax.Array     # () float32 payload cart X along y=4.0
    slime_pos: jax.Array  # (2, 2) 3D sky slimes harassing cart
    slime_hp: jax.Array   # (2,) int32
    deliveries: jax.Array # () int32
    score: jax.Array      # () float32


class VoxelBridge3DEnv(MultiAgentEnv[VoxelBridgeState]):
    """Co-op 3D sky-island builder: P0 places voxel bridges, P1 escorts payload & clears slimes.

    Action ``Discrete(30)``: ``moveXY(0..4) + 5*jump(0,1) + 10*action(0=none,1=build/push,2=smash)``.
    """

    name = "voxel_bridge_3d"

    def __init__(self, max_steps: int = D3_MAX_STEPS):
        self.max_steps = max_steps
        self.num_agents = 2
        self.agents = ["agent_0", "agent_1"]
        self.obs_dim = 24
        self.observation_spaces = {a: Box(-2.0, 2.0, (self.obs_dim,), F32) for a in self.agents}
        self.action_spaces = {a: Discrete(30) for a in self.agents}

    def _obs(self, s: VoxelBridgeState) -> dict[str, jax.Array]:
        out = {}
        for i, a in enumerate(self.agents):
            o = 1 - i
            v = jnp.concatenate(
                [
                    jnp.array(
                        [
                            s.pos[i, 0] / VB_W, s.pos[i, 1] / VB_D, s.pos[i, 2] / 4.0,
                            s.pos[o, 0] / VB_W, s.pos[o, 1] / VB_D, s.pos[o, 2] / 4.0,
                            s.cart_x / VB_W,
                            (s.cart_x - s.pos[i, 0]) / VB_W,
                            (4.0 - s.pos[i, 1]) / VB_D,
                            s.slime_pos[0, 0] / VB_W, s.slime_pos[0, 1] / VB_D,
                            s.slime_pos[1, 0] / VB_W, s.slime_pos[1, 1] / VB_D,
                            s.slime_hp[0] / 2.0, s.slime_hp[1] / 2.0,
                            s.deliveries / 6.0,
                            float(i),
                            s.step_count / float(self.max_steps),
                        ],
                        dtype=F32,
                    ),
                    s.bridges.astype(F32),
                    jnp.array([s.score / 250.0, (VB_GOAL[0] - s.cart_x) / VB_W], dtype=F32),
                ]
            )
            out[a] = jnp.clip(v, -2.0, 2.0)
        return out

    @partial(jax.jit, static_argnums=(0,))
    def reset(self, key: jax.Array):
        del key
        s = VoxelBridgeState(
            step_count=jnp.int32(0),
            pos=jnp.array([[3.5, 4.0, 0.0], [2.2, 4.0, 0.0]], F32),
            vel=jnp.zeros((2, 3), F32),
            bridges=jnp.zeros((4,), jnp.bool_),
            cart_x=jnp.float32(2.5),
            slime_pos=jnp.array([[9.0, 2.0], [14.0, 6.0]], F32),
            slime_hp=jnp.array([2, 2], I32),
            deliveries=jnp.int32(0),
            score=jnp.float32(0.0),
        )
        return self._obs(s), s

    @partial(jax.jit, static_argnums=(0,))
    def step_env(self, key: jax.Array, state: VoxelBridgeState, actions):
        del key
        a = jnp.clip(jnp.stack([actions["agent_0"], actions["agent_1"]]).astype(I32), 0, 29)
        mv = a % 5
        jump = ((a // 5) % 2) == 1
        act = a // 10

        vel = state.vel
        vel = vel.at[:, :2].set(_MV5[mv] * 5.6)
        vel = vel.at[:, 2].set(jnp.where(jump & (state.pos[:, 2] <= 0.05), 8.2, vel[:, 2]) + D3_G * D3_DT)
        pos = state.pos + vel * D3_DT
        pos = pos.at[:, 0].set(jnp.clip(pos[:, 0], 0.6, VB_W - 0.6))
        pos = pos.at[:, 1].set(jnp.clip(pos[:, 1], 0.8, VB_D - 0.8))

        # Ground support: islands OR placed bridge slots
        gap1_ok = state.bridges[0] & state.bridges[1]
        gap2_ok = state.bridges[2] & state.bridges[3]
        in_gap1 = (pos[:, 0] > 5.0) & (pos[:, 0] < 7.0) & (~(gap1_ok & (jnp.abs(pos[:, 1] - 4.0) < 1.6)))
        in_gap2 = (pos[:, 0] > 11.0) & (pos[:, 0] < 13.0) & (~(gap2_ok & (jnp.abs(pos[:, 1] - 4.0) < 1.6)))
        over_void = in_gap1 | in_gap2
        # Prevent walking blindly into void unless jumping
        pos = pos.at[:, 0].set(jnp.where(over_void & (pos[:, 2] <= 0.05), state.pos[:, 0], pos[:, 0]))
        pos = pos.at[:, 2].set(jnp.maximum(0.0, pos[:, 2]))
        vel = vel.at[:, 2].set(jnp.where(pos[:, 2] <= 0.0, jnp.maximum(0.0, vel[:, 2]), vel[:, 2]))

        # P0 Builder places nearest unbuilt voxel bridge within 2.6m (action 1)
        d_sl = jnp.sqrt(jnp.sum((pos[0, :2][None, :] - VB_SLOTS) ** 2, axis=-1))
        can_b = (act[0] == 1) & (~state.bridges) & (d_sl < 2.8)
        b_idx = jnp.argmin(jnp.where(can_b, d_sl, 99.0))
        placed = jnp.any(can_b)
        bridges = state.bridges.at[b_idx].set(jnp.where(placed, True, state.bridges[b_idx]))

        # Slimes move toward cart; P1 smashes slimes within 2.4m (action 2 or 1)
        cart_pt = jnp.array([state.cart_x, 4.0], F32)
        s_to_c = cart_pt[None, :] - state.slime_pos
        s_d = jnp.sqrt(jnp.sum(s_to_c * s_to_c, axis=-1, keepdims=True) + 1e-6)
        slime_pos = state.slime_pos + (s_to_c / s_d) * (1.2 * D3_DT)
        d_p1s = jnp.sqrt(jnp.sum((pos[1, :2][None, :] - slime_pos) ** 2, axis=-1))
        smash = (act[1] >= 1) & (d_p1s < 2.4) & (state.slime_hp > 0)
        slime_hp = jnp.maximum(0, state.slime_hp - smash.astype(I32))
        s_kill = (state.slime_hp > 0) & (slime_hp <= 0)
        slime_pos = jnp.where(s_kill[:, None], jnp.array([[9.0, 1.5], [14.5, 6.5]], F32), slime_pos)
        slime_hp = jnp.where(s_kill, 2, slime_hp)

        # Payload cart advances when either hero is near (especially P1 pushing) & bridge ahead is built
        d_cart = jnp.min(jnp.sqrt(jnp.sum((pos[:, :2] - cart_pt[None, :]) ** 2, axis=-1)))
        push_spd = jnp.where(d_cart < 2.2, 2.4, 0.25)
        nx_cart = state.cart_x + push_spd * D3_DT
        blk1 = (nx_cart > 4.9) & (nx_cart < 7.0) & (~(bridges[0] & bridges[1]))
        blk2 = (nx_cart > 10.9) & (nx_cart < 13.0) & (~(bridges[2] & bridges[3]))
        cart_x = jnp.where(blk1 | blk2, state.cart_x, nx_cart)

        delivered = cart_x >= VB_GOAL[0]
        rew = (
            jnp.where(placed, 12.0, 0.0)
            + jnp.sum(s_kill.astype(F32)) * 8.0
            + (cart_x - state.cart_x) * 2.0
            + jnp.where(delivered, 45.0, 0.0)
        )
        deliveries = state.deliveries + delivered.astype(I32)
        cart_x = jnp.where(delivered, 2.5, cart_x)
        bridges = jnp.where(delivered, jnp.zeros((4,), jnp.bool_), bridges)
        pos = jnp.where(delivered, jnp.array([[3.5, 4.0, 0.0], [2.2, 4.0, 0.0]], F32), pos)

        nxt = state.step_count + 1
        done = nxt >= self.max_steps
        score = state.score + rew
        ns = VoxelBridgeState(
            step_count=nxt, pos=pos, vel=vel, bridges=bridges, cart_x=cart_x.astype(F32),
            slime_pos=slime_pos, slime_hp=slime_hp, deliveries=deliveries, score=score.astype(F32),
        )
        r = rew.astype(F32)
        return self._obs(ns), ns, {"agent_0": r, "agent_1": r}, _dones(done), {
            "score": score, "deliveries": deliveries,
        }


def _vb_heuristic(state: VoxelBridgeState, agent_idx, key) -> jax.Array:
    del key
    idx = jnp.asarray(agent_idx, I32)
    me = state.pos[idx, :2]
    # P0 runs to first unbuilt bridge slot & places blocks; P1 stays with cart & smashes slimes
    unb = ~state.bridges
    bid = jnp.argmin(jnp.where(unb, jnp.arange(4, dtype=F32), 99.0))
    tgt0 = jnp.where(jnp.any(unb), VB_SLOTS[bid] - jnp.array([1.2, 0.0]), jnp.array([state.cart_x, 4.0]))
    tgt1 = jnp.array([state.cart_x + 0.6, 4.0], F32)
    tgt = jnp.where(idx == 0, tgt0, tgt1)
    mv = _vec_to_mv5(tgt - me, 0.2)
    act0 = jnp.where(jnp.any(unb) & (jnp.sqrt(jnp.sum((me - VB_SLOTS[bid]) ** 2)) < 2.7), 1, 0)
    act1 = jnp.int32(2)
    act = jnp.where(idx == 0, act0, act1)
    return (mv + 10 * act).astype(I32)


PACK_ENVS: dict[str, type[MultiAgentEnv]] = {
    "sky_sumo_3d": SkySumo3DEnv,
    "robo_soccer_3d": RoboSoccer3DEnv,
    "hover_rescue_3d": HoverRescue3DEnv,
    "voxel_bridge_3d": VoxelBridge3DEnv,
}

PACK_HEURISTICS: dict[str, Callable] = {
    "sky_sumo_3d": _ss_heuristic,
    "robo_soccer_3d": _rs_heuristic,
    "hover_rescue_3d": _hr_heuristic,
    "voxel_bridge_3d": _vb_heuristic,
}
