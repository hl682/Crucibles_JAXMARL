"""Crucibles v2 Physics Pack (batch 4): three continuous rigid-body / spring games in pure JAX.

Environments (all ``num_agents == 2``, ``agents == ["agent_0", "agent_1"]``, 40 ms per step):

``neon_air_hockey_v2`` (PvP, zero-sum)
    900x560 px table, goals centred on the two short ends. Each player sets a TARGET point
    inside its own half; the mallet is a velocity-limited body chasing that point (mouse-direct feel).
    Elastic mallet/puck and wall collisions with friction, 4 sub-steps per step. A centre
    "gravity well" pad (skill, once per 6 s) pulls the puck towards the activating mallet for 1.2 s.
    First to 7 goals or most goals after 1500 steps (60 s).
    Action ``Discrete(162)``: ``a = cell * 2 + skill`` with ``cell = row * 9 + col`` (9x9 target grid
    over the OWN half). ``col`` 0 = nearest the own goal line, 8 = nearest the centre line (for agent_1
    the table is mirrored), ``row`` 0 = top edge, 8 = bottom edge. ``skill`` 1 = fire the well.
    Reward: +1 / -1 per goal scored / conceded, +-2 win bonus at the end (agent_1 = -agent_0).

``tether_climbers_v2`` (co-op)
    Side-view cliff, two climbers joined by a Hooke's-law elastic rope (rest 3 tiles, hard limit 5.5
    tiles). Climbers swing, jump and GRIP onto rock holds within reach to anchor; an anchored climber
    is a pendulum pivot that lets the partner swing up. Reach the summit flag within 1500 steps.
    Action ``Discrete(20)``: ``a = move * 4 + jump * 2 + grip`` with ``move`` in
    {0 none, 1 left, 2 right, 3 up-reach (pull-up / longer reach), 4 down (lower / fast fall)}.
    Shared reward = increase of the team height record (mean climber height) + summit bonus.

``pinball_coop_v2`` (co-op)
    520x760 table with plunger lane, 4 flippers, 3 bumpers, 2 slingshots, 4 drop targets, a spinner,
    gravity, bumper-chain multiplier (x1..x5) and 3 shared balls. P1 owns the LEFT flippers (+ magnet
    saver), P2 owns the RIGHT flippers (+ plunger launch). Both can nudge.
    Action ``Discrete(8)``: ``a = flip + 2 * aux + 4 * nudge`` (all bits 0/1). ``aux`` is the magnet
    saver for agent_0 and the plunger launch for agent_1. Shared reward = score delta / 100.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from functools import partial
from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np

from crucibles_jaxmarl.core import MultiAgentEnv
from crucibles_jaxmarl.spaces import Box, Discrete

_F32 = jnp.float32
_I32 = jnp.int32


def _pytree_state(cls):
    """Register a frozen dataclass as a pytree node (tree_flatten / tree_unflatten pattern)."""
    names = [f.name for f in dataclasses.fields(cls)]

    def tree_flatten(self):
        return tuple(getattr(self, n) for n in names), None

    def tree_unflatten(klass, aux_data, children):
        return klass(*children)

    cls.tree_flatten = tree_flatten
    cls.tree_unflatten = classmethod(tree_unflatten)
    return jax.tree_util.register_pytree_node_class(cls)


def _norm(v: jax.Array, axis: int = -1, keepdims: bool = False) -> jax.Array:
    return jnp.sqrt(jnp.sum(v * v, axis=axis, keepdims=keepdims) + 1e-12)


def _done_dict(done: jax.Array) -> dict[str, jax.Array]:
    return {"agent_0": done, "agent_1": done, "__all__": done}


# =====================================================================================
# 1. NEON AIR HOCKEY
# =====================================================================================
HK_W = 900.0
HK_H = 560.0
HK_DT = 0.04
HK_SUB = 4
HK_SDT = HK_DT / HK_SUB
HK_RM = 34.0  # mallet radius
HK_RP = 20.0  # puck radius
HK_GOAL_HALF = 100.0
HK_MAL_VMAX = 820.0
HK_MAL_K = 16.0
HK_PUCK_VMAX = 1400.0
HK_PUCK_DRAG = 0.5
HK_WALL_E = 0.9
HK_WALL_FRIC = 0.97
HK_MAL_E = 0.88
HK_WIN = 7
HK_MAX_STEPS = 1500
HK_SERVE_STEPS = 30
HK_WELL_STEPS = 30
HK_WELL_CD = 150
HK_WELL_R = 170.0
HK_WELL_ACC = 2400.0
HK_STALL_STEPS = 60
HK_NUM_ACTIONS = 162
HK_GRID_U = np.linspace(HK_RM + 10.0, HK_W / 2 - HK_RM - 6.0, 9).astype(np.float32)
HK_GRID_Y = np.linspace(HK_RM + 8.0, HK_H - HK_RM - 8.0, 9).astype(np.float32)
HK_HOME = np.array([[110.0, HK_H / 2], [HK_W - 110.0, HK_H / 2]], dtype=np.float32)


@_pytree_state
@dataclass(frozen=True)
class AirHockeyState:
    step_count: jax.Array  # () int32
    mallet_pos: jax.Array  # (2, 2)
    mallet_vel: jax.Array  # (2, 2)
    target: jax.Array  # (2, 2) last commanded target points
    puck_pos: jax.Array  # (2,)
    puck_vel: jax.Array  # (2,)
    score: jax.Array  # (2,) int32 goals
    skill_cd: jax.Array  # (2,) int32 steps until the well is ready
    well_t: jax.Array  # () int32 remaining well steps
    well_owner: jax.Array  # () int32
    serve_t: jax.Array  # () int32 frozen-puck countdown after a goal / at start
    stall_t: jax.Array  # () int32
    last_hit: jax.Array  # () int32 (-1 none)
    goal_flag: jax.Array  # () int32 (-1 none, 0/1 = scorer this step)


def _hk_grid_target(a: jax.Array) -> tuple[jax.Array, jax.Array]:
    cell = a // 2
    skill = (a % 2) == 1
    row = cell // 9
    col = cell % 9
    u = jnp.asarray(HK_GRID_U)[col]
    y = jnp.asarray(HK_GRID_Y)[row]
    return jnp.stack([u, y], axis=-1), skill


class NeonAirHockeyEnv(MultiAgentEnv[AirHockeyState]):
    """Neon Air Hockey v2 (1v1 PvP). See module docstring for the action encoding."""

    name = "neon_air_hockey_v2"

    def __init__(self, max_steps: int = HK_MAX_STEPS):
        self.max_steps = max_steps
        self.num_agents = 2
        self.agents = ["agent_0", "agent_1"]
        self.obs_dim = 20
        self.observation_spaces = {
            a: Box(low=-2.0, high=2.0, shape=(self.obs_dim,), dtype=_F32) for a in self.agents
        }
        self.action_spaces = {a: Discrete(HK_NUM_ACTIONS) for a in self.agents}

    @partial(jax.jit, static_argnums=(0,))
    def reset(self, key: jax.Array):
        k1, k2 = jax.random.split(key)
        sign = jnp.where(jax.random.bernoulli(k1), 1.0, -1.0)
        vy = jax.random.uniform(k2, (), minval=-120.0, maxval=120.0)
        state = AirHockeyState(
            step_count=jnp.int32(0),
            mallet_pos=jnp.asarray(HK_HOME),
            mallet_vel=jnp.zeros((2, 2), _F32),
            target=jnp.asarray(HK_HOME),
            puck_pos=jnp.array([HK_W / 2, HK_H / 2], _F32),
            puck_vel=jnp.stack([sign * 160.0, vy]).astype(_F32),
            score=jnp.zeros((2,), _I32),
            skill_cd=jnp.zeros((2,), _I32),
            well_t=jnp.int32(0),
            well_owner=jnp.int32(0),
            serve_t=jnp.int32(12),
            stall_t=jnp.int32(0),
            last_hit=jnp.int32(-1),
            goal_flag=jnp.int32(-1),
        )
        return self._get_obs(state), state

    @partial(jax.jit, static_argnums=(0,))
    def step_env(self, key, state: AirHockeyState, actions):
        a = jnp.clip(jnp.stack([actions["agent_0"], actions["agent_1"]]).astype(_I32), 0, HK_NUM_ACTIONS - 1)
        uy, want_skill = _hk_grid_target(a)  # (2,2) own-frame (u, y), (2,)
        is1 = jnp.arange(2) == 1
        target = jnp.stack([jnp.where(is1, HK_W - uy[:, 0], uy[:, 0]), uy[:, 1]], axis=-1)

        # skill (gravity-well pad)
        cd = jnp.maximum(state.skill_cd - 1, 0)
        well_t = jnp.maximum(state.well_t - 1, 0)
        ready = want_skill & (cd == 0) & (well_t == 0)
        prefer1 = (state.step_count % 2) == 1
        pick = jnp.where(ready[0] & ready[1], prefer1.astype(_I32), jnp.where(ready[1], 1, 0)).astype(_I32)
        trig = ready[0] | ready[1]
        well_owner = jnp.where(trig, pick, state.well_owner)
        well_t = jnp.where(trig, jnp.int32(HK_WELL_STEPS), well_t)
        cd = cd.at[pick].set(jnp.where(trig, jnp.int32(HK_WELL_CD), cd[pick]))

        active = state.serve_t == 0
        lo_x = jnp.array([HK_RM, HK_W / 2 + HK_RM], _F32)
        hi_x = jnp.array([HK_W / 2 - HK_RM, HK_W - HK_RM], _F32)
        center = jnp.array([HK_W / 2, HK_H / 2], _F32)

        def sub(_, c):
            mpos, mvel, ppos, pvel, g, last_hit = c
            # --- mallets chase their targets (velocity-limited)
            v = HK_MAL_K * (target - mpos)
            sp = _norm(v, keepdims=True)
            v = v * jnp.minimum(1.0, HK_MAL_VMAX / (sp + 1e-6))
            npos = mpos + v * HK_SDT
            npos = jnp.stack(
                [jnp.clip(npos[:, 0], lo_x, hi_x), jnp.clip(npos[:, 1], HK_RM, HK_H - HK_RM)], axis=-1
            )
            mv = (npos - mpos) / HK_SDT
            # --- gravity well
            in_well = (well_t > 0) & (_norm(ppos - center) < HK_WELL_R)
            dvec = npos[well_owner] - ppos
            dvec = dvec / (_norm(dvec) + 1e-6)
            pv = pvel + jnp.where(in_well, HK_WELL_ACC, 0.0) * dvec * HK_SDT
            # --- puck integration
            pv = pv * (1.0 - HK_PUCK_DRAG * HK_SDT)
            pv = pv * jnp.minimum(1.0, HK_PUCK_VMAX / (_norm(pv) + 1e-6))
            pp = ppos + pv * HK_SDT
            pv = jnp.where(active, pv, jnp.zeros(2, _F32))
            pp = jnp.where(active, pp, ppos)
            # --- mallet / puck elastic collisions
            for j in range(2):
                dd = pp - npos[j]
                dist = _norm(dd)
                fallback = jnp.array([1.0 - 2.0 * j, 0.0], _F32)
                n = jnp.where(dist > 1e-3, dd / (dist + 1e-9), fallback)
                hit = (dist < HK_RM + HK_RP) & active
                pp = jnp.where(hit, npos[j] + n * (HK_RM + HK_RP), pp)
                vrel = pv - mv[j]
                vn = jnp.sum(vrel * n)
                vt = vrel - vn * n
                pv_new = pv - (1.0 + HK_MAL_E) * vn * n - 0.06 * vt
                pv = jnp.where(hit & (vn < 0), pv_new, pv)
                last_hit = jnp.where(hit, jnp.int32(j), last_hit)
            # --- walls / goals
            in_slot = jnp.abs(pp[1] - HK_H / 2) < HK_GOAL_HALF - HK_RP * 0.5
            top = pp[1] < HK_RP
            bot = pp[1] > HK_H - HK_RP
            vy = jnp.where(top & (pv[1] < 0), -HK_WALL_E * pv[1], pv[1])
            vy = jnp.where(bot & (pv[1] > 0), -HK_WALL_E * pv[1], vy)
            vx = jnp.where((top | bot), pv[0] * HK_WALL_FRIC, pv[0])
            py = jnp.clip(pp[1], HK_RP, HK_H - HK_RP)
            wl = (pp[0] < HK_RP) & ~in_slot
            wr = (pp[0] > HK_W - HK_RP) & ~in_slot
            vx = jnp.where(wl & (vx < 0), -HK_WALL_E * vx, vx)
            vx = jnp.where(wr & (vx > 0), -HK_WALL_E * vx, vx)
            vy = jnp.where(wl | wr, vy * HK_WALL_FRIC, vy)
            px = jnp.where(wl, HK_RP, jnp.where(wr, HK_W - HK_RP, pp[0]))
            g0 = (px > HK_W + 4.0) & in_slot
            g1 = (px < -4.0) & in_slot
            g = g | jnp.stack([g0, g1])
            return npos, mv, jnp.stack([px, py]), jnp.stack([vx, vy]), g, last_hit

        mpos, mvel, ppos, pvel, g, last_hit = jax.lax.fori_loop(
            0,
            HK_SUB,
            sub,
            (state.mallet_pos, state.mallet_vel, state.puck_pos, state.puck_vel, jnp.zeros(2, jnp.bool_), state.last_hit),
        )

        # --- stall breaker: a motionless puck is nudged back towards the centre of its half
        slow = (_norm(pvel) < 15.0) & active
        stall_t = jnp.where(slow, state.stall_t + 1, 0)
        stalled = stall_t >= HK_STALL_STEPS
        half_cx = jnp.where(ppos[0] < HK_W / 2, HK_W / 4, 3 * HK_W / 4)
        to_c = jnp.array([half_cx, HK_H / 2], _F32) - ppos
        pvel = jnp.where(stalled, 280.0 * to_c / (_norm(to_c) + 1e-6), pvel)
        stall_t = jnp.where(stalled, 0, stall_t)

        # --- goals
        scored = g[0] | g[1]
        goal_flag = jnp.where(g[0], jnp.int32(0), jnp.where(g[1], jnp.int32(1), jnp.int32(-1)))
        score = state.score + g.astype(_I32)
        # conceding player's half receives the puck
        serve_x = jnp.where(g[0], HK_W * 0.75 - 10.0, HK_W * 0.25 + 10.0)
        ppos = jnp.where(scored, jnp.stack([serve_x, jnp.float32(HK_H / 2)]), ppos)
        pvel = jnp.where(scored, jnp.zeros(2, _F32), pvel)
        mpos = jnp.where(scored, jnp.asarray(HK_HOME), mpos)
        mvel = jnp.where(scored, jnp.zeros((2, 2), _F32), mvel)
        serve_t = jnp.where(scored, jnp.int32(HK_SERVE_STEPS), jnp.maximum(state.serve_t - 1, 0))
        well_t = jnp.where(scored, 0, well_t)

        next_step = state.step_count + 1
        done = (score.max() >= HK_WIN) | (next_step >= self.max_steps)
        diff = (score[0] - score[1]).astype(_F32)
        r0 = (g[0].astype(_F32) - g[1].astype(_F32)) + jnp.where(done, 2.0 * jnp.sign(diff), 0.0)

        next_state = AirHockeyState(
            step_count=next_step,
            mallet_pos=mpos,
            mallet_vel=mvel,
            target=target,
            puck_pos=ppos,
            puck_vel=pvel,
            score=score,
            skill_cd=cd,
            well_t=well_t,
            well_owner=well_owner,
            serve_t=serve_t,
            stall_t=stall_t,
            last_hit=last_hit,
            goal_flag=goal_flag,
        )
        rewards = {"agent_0": r0.astype(_F32), "agent_1": (-r0).astype(_F32)}
        info = {"score_0": score[0], "score_1": score[1], "step": next_step}
        return self._get_obs(next_state), next_state, rewards, _done_dict(done), info

    def _get_obs(self, s: AirHockeyState) -> dict[str, jax.Array]:
        out = {}
        for idx, name in enumerate(self.agents):
            o = 1 - idx
            sg = 1.0 if idx == 0 else -1.0

            def fx(x):
                return x if idx == 0 else HK_W - x

            ego = s.mallet_pos[idx]
            opp = s.mallet_pos[o]
            obs = jnp.stack(
                [
                    fx(ego[0]) / HK_W,
                    ego[1] / HK_H,
                    sg * s.mallet_vel[idx, 0] / HK_MAL_VMAX,
                    s.mallet_vel[idx, 1] / HK_MAL_VMAX,
                    fx(opp[0]) / HK_W,
                    opp[1] / HK_H,
                    sg * s.mallet_vel[o, 0] / HK_MAL_VMAX,
                    s.mallet_vel[o, 1] / HK_MAL_VMAX,
                    fx(s.puck_pos[0]) / HK_W,
                    s.puck_pos[1] / HK_H,
                    sg * s.puck_vel[0] / HK_PUCK_VMAX,
                    s.puck_vel[1] / HK_PUCK_VMAX,
                    s.score[idx].astype(_F32) / HK_WIN,
                    s.score[o].astype(_F32) / HK_WIN,
                    s.skill_cd[idx].astype(_F32) / HK_WELL_CD,
                    s.skill_cd[o].astype(_F32) / HK_WELL_CD,
                    (s.well_t > 0).astype(_F32),
                    (s.well_owner == idx).astype(_F32) * (s.well_t > 0).astype(_F32),
                    s.step_count.astype(_F32) / self.max_steps,
                    (s.serve_t > 0).astype(_F32),
                ]
            )
            out[name] = jnp.clip(obs, -2.0, 2.0).astype(_F32)
        return out


def _hk_heuristic(state: AirHockeyState, agent_idx, key) -> jax.Array:
    idx = jnp.asarray(agent_idx, _I32)
    own1 = idx == 1
    sg = jnp.where(own1, -1.0, 1.0)

    def fx(x):
        return jnp.where(own1, HK_W - x, x)

    pu, py = fx(state.puck_pos[0]), state.puck_pos[1]
    pvu, pvy = sg * state.puck_vel[0], state.puck_vel[1]
    mal = state.mallet_pos[idx]
    mu, my = fx(mal[0]), mal[1]
    opp = state.mallet_pos[1 - idx]
    oy = opp[1]
    half = HK_W / 2

    # defence: fold the predicted y at the defence line into the table
    def_u = 64.0
    t_arr = jnp.clip((pu - def_u) / jnp.maximum(-pvu, 1.0), 0.0, 0.6)
    span = HK_H - 2 * HK_RP
    yy = jnp.mod(py + pvy * t_arr - HK_RP, 2 * span)
    yy = jnp.where(yy > span, 2 * span - yy, yy) + HK_RP
    coming = pvu < -150.0
    defend_tgt = jnp.stack([def_u + 10.0, jnp.clip(yy, 90.0, HK_H - 90.0)])

    # attack: line up behind the puck, then drive it at the far goal corner
    aim_y = HK_H / 2 + jnp.where(oy > HK_H / 2, -1.0, 1.0) * HK_GOAL_HALF * 0.5
    dvec = jnp.stack([HK_W - pu, aim_y - py])
    d = dvec / (_norm(dvec) + 1e-6)
    rel = jnp.stack([mu - pu, my - py])
    behind = jnp.sum(rel * d)
    perp = jnp.stack([-d[1], d[0]])
    perp_off = jnp.sum(rel * perp)
    stand = HK_RM + HK_RP + 26.0
    puck = jnp.stack([pu, py])
    tgt_strike = puck + d * 70.0
    tgt_behind = puck - d * stand
    side = jnp.where(perp_off >= 0, 1.0, -1.0)
    tgt_detour = puck - d * (stand + 20.0) + perp * side * 75.0
    strike_ok = (behind < -8.0) & (jnp.abs(perp_off) < 44.0)
    attack_tgt = jnp.where(
        strike_ok, tgt_strike, jnp.where(behind < -stand * 0.7, tgt_behind, tgt_detour)
    )

    idle_tgt = jnp.stack([105.0, HK_H / 2 + 0.5 * (py - HK_H / 2)])
    in_own = pu < half - 8.0
    hot = coming & (pu < 230.0)  # puck rushing at our goal: block first
    tgt = jnp.where(hot, defend_tgt, jnp.where(in_own, attack_tgt, idle_tgt))

    cu = jnp.clip(
        jnp.round((tgt[0] - HK_GRID_U[0]) / (HK_GRID_U[-1] - HK_GRID_U[0]) * 8.0), 0, 8
    ).astype(_I32)
    cy = jnp.clip(
        jnp.round((tgt[1] - HK_GRID_Y[0]) / (HK_GRID_Y[-1] - HK_GRID_Y[0]) * 8.0), 0, 8
    ).astype(_I32)
    pc = jnp.stack([state.puck_pos[0] - HK_W / 2, state.puck_pos[1] - HK_H / 2])
    use_skill = (
        (state.skill_cd[idx] == 0)
        & (state.well_t == 0)
        & (_norm(pc) < HK_WELL_R - 20.0)
        & (pu < half + 40.0)
        & (_norm(state.puck_vel) < 420.0)
        & (state.serve_t == 0)
    )
    return ((cy * 9 + cu) * 2 + use_skill.astype(_I32)).astype(_I32)


# =====================================================================================
# 2. TETHER CLIMBERS
# =====================================================================================
CL_DT = 0.04
CL_SUB = 2
CL_SDT = CL_DT / CL_SUB
CL_G = 22.0
CL_W = 20.0
CL_R = 0.4
CL_L0 = 3.0
CL_LMAX = 5.5
CL_K = 55.0
CL_C = 3.0
CL_REACH = 2.0
CL_REACH_UP = 2.8
CL_ARM_MAX = 2.2
CL_JUMP = 9.2
CL_AIR = 12.0
CL_GROUND = 36.0
CL_SWING = 16.0
CL_VMAX = 16.0
CL_LEVELS = 15
CL_SPACING = 3.0
CL_Y0 = 2.6
CL_SUMMIT = CL_Y0 + (CL_LEVELS - 1) * CL_SPACING + 2.4
CL_NH = 2 * CL_LEVELS
CL_MAX_STEPS = 1500
CL_NUM_ACTIONS = 20


@_pytree_state
@dataclass(frozen=True)
class ClimbState:
    step_count: jax.Array  # () int32
    pos: jax.Array  # (2, 2) x, y (y up, tiles)
    vel: jax.Array  # (2, 2)
    grip: jax.Array  # (2,) int32 hold index or -1
    grip_cd: jax.Array  # (2,) int32
    holds: jax.Array  # (NH, 2) hold positions; index = level * 2 + chain
    best_h: jax.Array  # () float32 team height record (mean height above the floor)
    score: jax.Array  # () int32
    summit: jax.Array  # () bool
    ground: jax.Array  # (2,) bool standing on the floor (render/obs)
    bonus: jax.Array  # () int32 summit bonus


def _cl_gen_holds(key: jax.Array) -> jax.Array:
    ka, kb, kc = jax.random.split(key, 3)

    def chain(k, x0, lo, hi):
        kx, ky = jax.random.split(k)
        dx = jax.random.uniform(kx, (CL_LEVELS,), minval=-3.0, maxval=3.0)
        jy = jax.random.uniform(ky, (CL_LEVELS,), minval=-0.3, maxval=0.3)

        def f(x, d):
            nx = jnp.clip(x + d, lo, hi)
            return nx, nx

        _, xs = jax.lax.scan(f, jnp.float32(x0), dx)
        ys = CL_Y0 + CL_SPACING * jnp.arange(CL_LEVELS, dtype=_F32) + jy
        return xs, ys

    x0, y0 = chain(ka, 5.5, 2.0, 11.0)
    x1, y1 = chain(kb, 14.5, 9.0, 18.0)
    xs = jnp.stack([x0, x1], axis=1).reshape(-1)
    ys = jnp.stack([y0, y1], axis=1).reshape(-1)
    del kc
    return jnp.stack([xs, ys], axis=-1).astype(_F32)


class TetherClimbersEnv(MultiAgentEnv[ClimbState]):
    """Tether Climbers v2 (co-op). See module docstring for the action encoding."""

    name = "tether_climbers_v2"

    def __init__(self, max_steps: int = CL_MAX_STEPS):
        self.max_steps = max_steps
        self.num_agents = 2
        self.agents = ["agent_0", "agent_1"]
        self.obs_dim = 30
        self.observation_spaces = {
            a: Box(low=-4.0, high=4.0, shape=(self.obs_dim,), dtype=_F32) for a in self.agents
        }
        self.action_spaces = {a: Discrete(CL_NUM_ACTIONS) for a in self.agents}

    @partial(jax.jit, static_argnums=(0,))
    def reset(self, key: jax.Array):
        holds = _cl_gen_holds(key)
        pos = jnp.array([[7.5, CL_R], [10.5, CL_R]], _F32)
        state = ClimbState(
            step_count=jnp.int32(0),
            pos=pos,
            vel=jnp.zeros((2, 2), _F32),
            grip=-jnp.ones((2,), _I32),
            grip_cd=jnp.zeros((2,), _I32),
            holds=holds,
            best_h=jnp.float32(0.0),
            score=jnp.int32(0),
            summit=jnp.bool_(False),
            ground=jnp.ones((2,), jnp.bool_),
            bonus=jnp.int32(0),
        )
        return self._get_obs(state), state

    @partial(jax.jit, static_argnums=(0,))
    def step_env(self, key, state: ClimbState, actions):
        a = jnp.clip(jnp.stack([actions["agent_0"], actions["agent_1"]]).astype(_I32), 0, CL_NUM_ACTIONS - 1)
        move = a // 4
        jump_b = ((a // 2) % 2) == 1
        grip_b = (a % 2) == 1
        mx = (move == 2).astype(_F32) - (move == 1).astype(_F32)
        up = move == 3
        down = move == 4

        pos, vel = state.pos, state.vel
        gripped0 = state.grip >= 0
        gcd = jnp.maximum(state.grip_cd - 1, 0)
        on_ground = pos[:, 1] <= CL_R + 0.02
        release = gripped0 & ~grip_b
        jump_g = gripped0 & jump_b
        grip = jnp.where(release | jump_g, -1, state.grip)
        gcd = jnp.where(release, 3, jnp.where(jump_g, 8, gcd))
        # jumps (standing or off a hold)
        jump_ground = jump_b & on_ground & ~gripped0
        vy = vel[:, 1]
        vy = jnp.where(jump_ground, CL_JUMP, vy)
        vy = jnp.where(jump_g, jnp.maximum(vy, 0.0) + 1.05 * CL_JUMP, vy)
        vx = vel[:, 0] + jnp.where(jump_g, 3.6 * mx, 0.0)
        vel = jnp.stack([vx, vy], axis=-1)
        # grab the best hold in reach (highest reachable when reaching UP, else nearest)
        dist_h = _norm(state.holds[None, :, :] - pos[:, None, :])  # (2, NH)
        reach = jnp.where(up, CL_REACH_UP, CL_REACH)
        ok = dist_h <= reach[:, None]
        score_h = jnp.where(up[:, None], -state.holds[None, :, 1], dist_h)
        nearest = jnp.argmin(jnp.where(ok, score_h, 1e9), axis=1).astype(_I32)
        can_grab = grip_b & (grip < 0) & (gcd == 0) & ok.any(axis=1)
        grip = jnp.where(can_grab, nearest, grip)
        vel = jnp.where(can_grab[:, None], vel * 0.5, vel)

        gripped = grip >= 0
        hold_pos = state.holds[jnp.maximum(grip, 0)]  # (2, 2)

        def sub(_, c):
            p, v = c
            d = p[1] - p[0]
            L = _norm(d)
            n = d / L
            relv = jnp.sum((v[1] - v[0]) * n)
            fs = jnp.where(L > CL_L0, jnp.maximum(CL_K * (L - CL_L0) + CL_C * relv, 0.0), 0.0)
            acc_rope = jnp.stack([fs * n, -fs * n])
            ground = p[:, 1] <= CL_R + 0.02
            ax = jnp.where(gripped, CL_SWING, jnp.where(ground, CL_GROUND, CL_AIR)) * mx
            ay = -CL_G + jnp.where(down & ~gripped, -10.0, 0.0)
            rel = p - hold_pos
            dist = _norm(rel, keepdims=True)
            dirv = rel / dist
            des = jnp.where(up, 0.5, jnp.where(down, 2.0, 1.3))[:, None]
            radial_v = jnp.sum(v * dirv, axis=-1, keepdims=True)
            acc_arm = jnp.where(gripped[:, None], -40.0 * (dist - des) * dirv - 5.0 * radial_v * dirv, 0.0)
            acc = jnp.stack([ax, ay], axis=-1) + acc_rope + acc_arm
            damp = jnp.where(gripped, 0.7, 0.15)[:, None]
            v = v * (1.0 - damp * CL_SDT) + acc * CL_SDT
            v = v * jnp.minimum(1.0, CL_VMAX / (_norm(v, keepdims=True) + 1e-6))
            fric = jnp.where(ground & (mx == 0.0) & ~gripped, 0.8, 1.0)
            v = v.at[:, 0].multiply(fric)
            p = p + v * CL_SDT
            wts = jnp.where(gripped, 0.15, 1.0)
            for _it in range(2):
                d = p[1] - p[0]
                L = _norm(d)
                n = d / L
                over = L > CL_LMAX
                corr = jnp.where(over, L - CL_LMAX, 0.0)
                s0 = wts[0] / (wts[0] + wts[1])
                p = p.at[0].add(n * corr * s0)
                p = p.at[1].add(-n * corr * (1.0 - s0))
                relv = jnp.sum((v[1] - v[0]) * n)
                imp = jnp.where(over & (relv > 0), relv / (wts[0] + wts[1]), 0.0)
                v = v.at[0].add(n * imp * wts[0])
                v = v.at[1].add(-n * imp * wts[1])
                rel = p - hold_pos
                dist = _norm(rel, keepdims=True)
                dirv = rel / dist
                beyond = gripped[:, None] & (dist > CL_ARM_MAX)
                p = jnp.where(beyond, hold_pos + dirv * CL_ARM_MAX, p)
                vr = jnp.sum(v * dirv, axis=-1, keepdims=True)
                v = jnp.where(beyond & (vr > 0), v - vr * dirv, v)
            below = p[:, 1] < CL_R
            v = v.at[:, 1].set(jnp.where(below & (v[:, 1] < 0), 0.0, v[:, 1]))
            p = p.at[:, 1].set(jnp.maximum(p[:, 1], CL_R))
            outx = (p[:, 0] < CL_R) | (p[:, 0] > CL_W - CL_R)
            v = v.at[:, 0].set(jnp.where(outx, -0.2 * v[:, 0], v[:, 0]))
            p = p.at[:, 0].set(jnp.clip(p[:, 0], CL_R, CL_W - CL_R))
            return p, v

        pos, vel = jax.lax.fori_loop(0, CL_SUB, sub, (pos, vel))

        heights = pos[:, 1] - CL_R
        mean_h = jnp.mean(heights)
        new_best = jnp.maximum(state.best_h, mean_h)
        reached = (jnp.max(pos[:, 1]) >= CL_SUMMIT) & ~state.summit
        next_step = state.step_count + 1
        remaining = jnp.maximum(self.max_steps - next_step, 0)
        bonus = jnp.where(reached, 200 + remaining // 5, state.bonus).astype(_I32)
        summit = state.summit | reached
        score = jnp.maximum(jnp.round(new_best * 10.0).astype(_I32), 0) + bonus
        done = summit | (next_step >= self.max_steps)
        reward = (new_best - state.best_h) + jnp.where(reached, 10.0 + remaining.astype(_F32) * 0.01, 0.0)
        ground = pos[:, 1] <= CL_R + 0.02
        next_state = ClimbState(
            step_count=next_step,
            pos=pos,
            vel=vel,
            grip=grip,
            grip_cd=gcd,
            holds=state.holds,
            best_h=new_best,
            score=score,
            summit=summit,
            ground=ground,
            bonus=bonus,
        )
        rew = reward.astype(_F32)
        info = {"score": score, "height": new_best, "summit": summit, "step": next_step}
        return self._get_obs(next_state), next_state, {"agent_0": rew, "agent_1": rew}, _done_dict(done), info

    def _get_obs(self, s: ClimbState) -> dict[str, jax.Array]:
        out = {}
        d = _norm(s.holds[None, :, :] - s.pos[:, None, :])  # (2, NH)
        order = jnp.argsort(d, axis=1)[:, :4]
        rope_len = _norm(s.pos[1] - s.pos[0])
        for idx, name in enumerate(self.agents):
            o = 1 - idx
            me = s.pos[idx]
            gh = s.grip[idx]
            hold = s.holds[jnp.maximum(gh, 0)]
            hold_rel = jnp.where(gh >= 0, hold - me, jnp.zeros(2, _F32))
            near = (s.holds[order[idx]] - me[None, :]).reshape(-1)
            obs = jnp.concatenate(
                [
                    jnp.stack(
                        [
                            me[0] / CL_W,
                            me[1] / CL_SUMMIT,
                            s.vel[idx, 0] / 12.0,
                            s.vel[idx, 1] / 12.0,
                            (gh >= 0).astype(_F32),
                            s.grip_cd[idx].astype(_F32) / 8.0,
                            s.ground[idx].astype(_F32),
                        ]
                    ),
                    hold_rel / 2.0,
                    (s.pos[o] - me) / 6.0,
                    (s.vel[o] - s.vel[idx]) / 12.0,
                    jnp.stack(
                        [
                            (s.grip[o] >= 0).astype(_F32),
                            (rope_len - CL_L0) / (CL_LMAX - CL_L0),
                            s.best_h / CL_SUMMIT,
                            s.step_count.astype(_F32) / self.max_steps,
                            (CL_SUMMIT - me[1]) / CL_SUMMIT,
                        ]
                    ),
                    near / 4.0,
                    jnp.zeros((4,), _F32),
                ]
            )
            out[name] = jnp.clip(obs, -4.0, 4.0).astype(_F32)
        return out


def _cl_heuristic(state: ClimbState, agent_idx, key) -> jax.Array:
    del key
    idx = jnp.asarray(agent_idx, _I32)
    me = state.pos[idx]
    pa = state.pos[1 - idx]
    gh = state.grip[idx]
    gripped = gh >= 0
    hold_me = state.holds[jnp.maximum(gh, 0)]
    ref = jnp.where(gripped, hold_me, me)
    # Consider all holds higher than current hold/position; prefer nearest horizontally in same vertical tier
    dy_all = state.holds[:, 1] - ref[1]
    dx_all = jnp.abs(state.holds[:, 0] - me[0])
    dx_pa = jnp.abs(state.holds[:, 0] - pa[0])
    valid = (dy_all > 0.8) & (dy_all < 5.5) & (dx_pa < 5.2)
    cost = dy_all + 0.85 * dx_all
    k = jnp.argmin(jnp.where(valid, cost, 1e6))
    tgt = jnp.where(valid.any(), state.holds[k], jnp.array([CL_W / 2, CL_SUMMIT + 1.0], _F32))
    dx = tgt[0] - me[0]
    lateral = jnp.where(dx > 0.35, 2, jnp.where(dx < -0.35, 1, 0)).astype(_I32)
    dist_t = _norm(tgt - me)
    gap = me[1] - pa[1]
    rope_len = _norm(pa - me)
    leader_wait = gripped & (gap > 3.2) & (rope_len > 4.0)
    # Equilibrium hanging distance while pulling up is 0.5 + g/40 = 1.05 below hold_me[1]
    pulled = me[1] > hold_me[1] - 1.35
    ground = state.ground[idx]

    # gripped: pull up with UP (3) until settled, then launch toward target
    g_move = jnp.where(pulled, jnp.where(jnp.abs(dx) > 1.0, lateral, 3), 3)
    g_jump = pulled
    g_move = jnp.where(leader_wait, 0, g_move)
    g_jump = g_jump & ~leader_wait
    # free: reach UP (3) whenever rising or close to target hold so we grab the highest reachable hold
    near_any_higher = (dist_t < CL_REACH_UP + 0.35) | ((state.vel[idx, 1] > 0.5) & (jnp.abs(dx) < 1.6))
    air_move = jnp.where(near_any_higher, 3, lateral)
    f_move = jnp.where(ground, jnp.where(jnp.abs(dx) > 0.8, lateral, 3), air_move)
    f_jump = ground & (state.grip_cd[idx] == 0)
    move = jnp.where(gripped, g_move, f_move)
    jump = jnp.where(gripped, g_jump, f_jump)
    return (move.astype(_I32) * 4 + jump.astype(_I32) * 2 + 1).astype(_I32)


# =====================================================================================
# 3. PINBALL CO-OP
# =====================================================================================
PB_W = 520.0
PB_H = 760.0
PB_DT = 0.04
PB_SUB = 5
PB_SDT = PB_DT / PB_SUB
PB_G = 900.0
PB_R = 10.0  # ball radius
PB_VMAX = 1200.0
PB_FLIP_W = 15.0  # flipper angular speed (rad/s)
PB_FLIP_E = 0.3
PB_FLIP_R = 7.0
PB_LAUNCH_V = 1200.0
PB_LANE_POS = (490.0, 725.0)
PB_DRAIN_Y = 800.0
PB_BUMP_R = 26.0
PB_TGT_R = 12.0
PB_MAX_STEPS = 1500
PB_BALLS = 3
PB_AUTO_LAUNCH = 75
PB_COMBO_T = 60
PB_MAGNET_STEPS = 30
PB_MAGNET_CD = 200
PB_NUDGE_CD = 30
PB_NUM_ACTIONS = 8
PB_SLING_KICK = 320.0
PB_BUMP_KICK = 300.0

# static segments: (ax, ay, bx, by, restitution, kick)
_PB_SEGS = np.array(
    [
        [10, 140, 10, 800, 0.5, 0],  # 0 left wall
        [510, 140, 510, 740, 0.5, 0],  # 1 right wall
        [140, 10, 380, 10, 0.5, 0],  # 2 top wall
        [10, 140, 140, 10, 0.5, 0],  # 3 left chamfer
        [510, 140, 380, 10, 0.5, 0],  # 4 right chamfer
        [470, 170, 470, 735, 0.5, 0],  # 5 plunger-lane divider
        [470, 735, 510, 735, 0.2, 0],  # 6 lane floor
        [40, 600, 150, 690, 0.4, 0],  # 7 left guide
        [440, 600, 330, 690, 0.4, 0],  # 8 right guide
        [65, 500, 105, 580, 0.6, PB_SLING_KICK],  # 9 left slingshot
        [415, 500, 375, 580, 0.6, PB_SLING_KICK],  # 10 right slingshot
    ],
    dtype=np.float32,
)
PB_NSEG = _PB_SEGS.shape[0]
PB_SLING_IDX = (9, 10)
# flippers: pivot x, y, length, rest angle, active angle, owner
_PB_FLIPS = np.array(
    [
        [150, 690, 82, 0.50, -0.42, 0],  # 0 left main
        [330, 690, 82, np.pi - 0.50, np.pi + 0.42, 1],  # 1 right main
        [22, 440, 60, 0.45, -0.50, 0],  # 2 left mini
        [458, 440, 60, np.pi - 0.45, np.pi + 0.50, 1],  # 3 right mini
    ],
    dtype=np.float32,
)
PB_NF = 4
PB_FLIP_OWNER = _PB_FLIPS[:, 5].astype(np.int32)
PB_BUMPERS = np.array([[150, 290], [330, 290], [240, 385]], dtype=np.float32)
PB_NB = 3
PB_TARGETS = np.array([[130, 190], [200, 190], [270, 190], [340, 190]], dtype=np.float32)
PB_NT = 4
PB_SPIN = np.array([405.0, 380.0], dtype=np.float32)
PB_SPIN_R = 34.0
PB_K = PB_NSEG + PB_NF + PB_NB + PB_NT
PB_I_FLIP = PB_NSEG
PB_I_BUMP = PB_NSEG + PB_NF
PB_I_TGT = PB_NSEG + PB_NF + PB_NB


@_pytree_state
@dataclass(frozen=True)
class PinballState:
    step_count: jax.Array  # () int32
    ball_pos: jax.Array  # (2,)
    ball_vel: jax.Array  # (2,)
    waiting: jax.Array  # () bool ball resting in the plunger lane
    wait_t: jax.Array  # () int32
    flip_ang: jax.Array  # (4,)
    targets_up: jax.Array  # (4,) bool
    spin_ang: jax.Array  # () float32
    spin_w: jax.Array  # () float32
    combo: jax.Array  # () int32
    combo_t: jax.Array  # () int32
    score: jax.Array  # () int32
    balls_left: jax.Array  # () int32 (including the one in play)
    magnet_t: jax.Array  # () int32
    magnet_cd: jax.Array  # () int32
    nudge_cd: jax.Array  # (2,) int32
    stall_t: jax.Array  # () int32
    bumper_hits: jax.Array  # () int32 total bumper hits (stat)
    last_gain: jax.Array  # () int32 score gained on the last step


def _pb_geometry(flip_ang: jax.Array, targets_up: jax.Array):
    """Candidate capsule list (A, B, radius, restitution, kick, active, pivot)."""
    segs = jnp.asarray(_PB_SEGS)
    fl = jnp.asarray(_PB_FLIPS)
    pivot = fl[:, 0:2]
    tip = pivot + fl[:, 2:3] * jnp.stack([jnp.cos(flip_ang), jnp.sin(flip_ang)], axis=-1)
    bump = jnp.asarray(PB_BUMPERS)
    tg = jnp.asarray(PB_TARGETS)
    A = jnp.concatenate([segs[:, 0:2], pivot, bump, tg], axis=0)
    B = jnp.concatenate([segs[:, 2:4], tip, bump, tg], axis=0)
    R = jnp.concatenate(
        [
            jnp.zeros((PB_NSEG,), _F32),
            jnp.full((PB_NF,), PB_FLIP_R, _F32),
            jnp.full((PB_NB,), PB_BUMP_R, _F32),
            jnp.full((PB_NT,), PB_TGT_R, _F32),
        ]
    )
    E = jnp.concatenate(
        [
            segs[:, 4],
            jnp.full((PB_NF,), PB_FLIP_E, _F32),
            jnp.full((PB_NB,), 0.9, _F32),
            jnp.full((PB_NT,), 0.5, _F32),
        ]
    )
    KICK = jnp.concatenate(
        [
            segs[:, 5],
            jnp.zeros((PB_NF,), _F32),
            jnp.full((PB_NB,), PB_BUMP_KICK, _F32),
            jnp.zeros((PB_NT,), _F32),
        ]
    )
    act = jnp.concatenate([jnp.ones((PB_K - PB_NT,), jnp.bool_), targets_up])
    piv_all = jnp.concatenate([jnp.zeros((PB_NSEG, 2), _F32), pivot, jnp.zeros((PB_NB + PB_NT, 2), _F32)])
    return A, B, R, E, KICK, act, piv_all


def _pb_resolve(p, v, A, B, R, E, KICK, act, piv_all, omega, hits):
    ab = B - A
    denom = jnp.sum(ab * ab, axis=-1)
    t = jnp.clip(jnp.sum((p[None, :] - A) * ab, axis=-1) / jnp.maximum(denom, 1e-6), 0.0, 1.0)
    q = A + t[:, None] * ab
    dd = p[None, :] - q
    dist = _norm(dd)
    pen = (PB_R + R) - dist
    valid = act & (pen > 0)
    k = jnp.argmax(jnp.where(valid, pen, -1e9))
    anyc = valid.any()
    n = jnp.where(dist[k] > 1e-4, dd[k] / (dist[k] + 1e-9), jnp.array([0.0, -1.0], _F32))
    rp = q[k] - piv_all[k]
    vs = omega[k] * jnp.stack([-rp[1], rp[0]])
    vrel = v - vs
    vn = jnp.sum(vrel * n)
    appr = anyc & (vn < 0)
    vt = vrel - vn * n
    v_new = v - (1.0 + E[k]) * vn * n + KICK[k] * n - 0.01 * vt
    v = jnp.where(appr, v_new, v)
    p = jnp.where(anyc, p + n * (pen[k] + 0.02), p)
    hits = hits | (jnp.arange(PB_K) == k) & appr
    return p, v, hits


class PinballCoopEnv(MultiAgentEnv[PinballState]):
    """Pinball Co-op v2. See module docstring for the action encoding."""

    name = "pinball_coop_v2"

    def __init__(self, max_steps: int = PB_MAX_STEPS):
        self.max_steps = max_steps
        self.num_agents = 2
        self.agents = ["agent_0", "agent_1"]
        self.obs_dim = 28
        self.observation_spaces = {
            a: Box(low=-2.0, high=2.0, shape=(self.obs_dim,), dtype=_F32) for a in self.agents
        }
        self.action_spaces = {a: Discrete(PB_NUM_ACTIONS) for a in self.agents}

    @partial(jax.jit, static_argnums=(0,))
    def reset(self, key: jax.Array):
        del key
        fl = jnp.asarray(_PB_FLIPS)
        state = PinballState(
            step_count=jnp.int32(0),
            ball_pos=jnp.array(PB_LANE_POS, _F32),
            ball_vel=jnp.zeros((2,), _F32),
            waiting=jnp.bool_(True),
            wait_t=jnp.int32(0),
            flip_ang=fl[:, 3],
            targets_up=jnp.ones((PB_NT,), jnp.bool_),
            spin_ang=jnp.float32(0.0),
            spin_w=jnp.float32(0.0),
            combo=jnp.int32(0),
            combo_t=jnp.int32(0),
            score=jnp.int32(0),
            balls_left=jnp.int32(PB_BALLS),
            magnet_t=jnp.int32(0),
            magnet_cd=jnp.int32(0),
            nudge_cd=jnp.zeros((2,), _I32),
            stall_t=jnp.int32(0),
            bumper_hits=jnp.int32(0),
            last_gain=jnp.int32(0),
        )
        return self._get_obs(state), state

    @partial(jax.jit, static_argnums=(0,))
    def step_env(self, key, state: PinballState, actions):
        a = jnp.clip(jnp.stack([actions["agent_0"], actions["agent_1"]]).astype(_I32), 0, PB_NUM_ACTIONS - 1)
        flip = (a % 2) == 1
        aux = ((a // 2) % 2) == 1
        nudge = ((a // 4) % 2) == 1
        owner = jnp.asarray(PB_FLIP_OWNER)
        cmd = flip[owner]  # (4,)
        fl = jnp.asarray(_PB_FLIPS)
        tgt_ang = jnp.where(cmd, fl[:, 4], fl[:, 3])
        k_launch, k_stall = jax.random.split(key)

        # --- plunger (P2 aux, auto after a while)
        wait_t = jnp.where(state.waiting, state.wait_t + 1, 0)
        launch = state.waiting & (aux[1] | (wait_t >= PB_AUTO_LAUNCH))
        lnoise = jax.random.uniform(k_launch, (2,), minval=-1.0, maxval=1.0)
        bvel = jnp.where(launch, jnp.stack([lnoise[0] * 25.0, -PB_LAUNCH_V + lnoise[1] * 40.0]), state.ball_vel)
        waiting = state.waiting & ~launch
        bpos = state.ball_pos

        # --- magnet saver (P1 aux)
        mcd = jnp.maximum(state.magnet_cd - 1, 0)
        mt = jnp.maximum(state.magnet_t - 1, 0)
        trig_m = aux[0] & (mcd == 0) & (mt == 0)
        mt = jnp.where(trig_m, PB_MAGNET_STEPS, mt)
        mcd = jnp.where(trig_m, PB_MAGNET_CD, mcd)

        # --- nudges
        ncd = jnp.maximum(state.nudge_cd - 1, 0)
        ok_n = nudge & (ncd == 0) & ~waiting & (bpos[1] < 700.0)
        dirs = jnp.array([1.0, -1.0], _F32)
        bvel = bvel + jnp.sum(jnp.where(ok_n, 1.0, 0.0)[:, None] * jnp.stack([dirs * 110.0, jnp.full((2,), -140.0)], axis=-1), axis=0)
        ncd = jnp.where(ok_n, PB_NUDGE_CD, ncd)

        def sub(_, c):
            p, v, ang, hits, saved = c
            new_ang = ang + jnp.clip(tgt_ang - ang, -PB_FLIP_W * PB_SDT, PB_FLIP_W * PB_SDT)
            omega4 = (new_ang - ang) / PB_SDT
            omega = jnp.concatenate([jnp.zeros((PB_NSEG,), _F32), omega4, jnp.zeros((PB_NB + PB_NT,), _F32)])
            A, B, R, E, KICK, act, piv = _pb_geometry(new_ang, state.targets_up)
            frozen = waiting
            v2 = v + jnp.array([0.0, PB_G * PB_SDT], _F32)
            v2 = v2 * (1.0 - 0.05 * PB_SDT)
            v2 = v2 * jnp.minimum(1.0, PB_VMAX / (_norm(v2) + 1e-6))
            p2 = p + v2 * PB_SDT
            v2 = jnp.where(frozen, v, v2)
            p2 = jnp.where(frozen, p, p2)
            # magnet saver kick
            kick = (mt > 0) & (p2[1] > 735.0) & (p2[0] < 470.0) & ~frozen
            v2 = jnp.where(kick, jnp.stack([0.35 * (240.0 - p2[0]), jnp.float32(-950.0)]), v2)
            p2 = jnp.where(kick, jnp.stack([p2[0], jnp.float32(728.0)]), p2)
            for _i in range(2):
                p3, v3, hits = _pb_resolve(p2, v2, A, B, R, E, KICK, act, piv, omega, hits)
                p2 = jnp.where(frozen, p2, p3)
                v2 = jnp.where(frozen, v2, v3)
            return p2, v2, new_ang, hits, saved | kick

        bpos, bvel, ang, hits, saved = jax.lax.fori_loop(
            0, PB_SUB, sub, (bpos, bvel, state.flip_ang, jnp.zeros((PB_K,), jnp.bool_), jnp.bool_(False))
        )
        mt = jnp.where(saved, 0, mt)

        # --- scoring
        bump_h = hits[PB_I_BUMP : PB_I_BUMP + PB_NB]
        tgt_h = hits[PB_I_TGT : PB_I_TGT + PB_NT] & state.targets_up
        sling_h = hits[PB_NSEG - 2 : PB_NSEG]
        n_b = jnp.sum(bump_h.astype(_I32))
        n_t = jnp.sum(tgt_h.astype(_I32))
        n_s = jnp.sum(sling_h.astype(_I32))
        chain_hit = (n_b + n_t) > 0
        combo = jnp.where(chain_hit, state.combo + n_b + n_t, state.combo)
        combo_t = jnp.where(chain_hit, PB_COMBO_T, jnp.maximum(state.combo_t - 1, 0))
        combo = jnp.where(combo_t == 0, 0, combo)
        mult = 1 + jnp.minimum(combo // 2, 4)
        # spinner
        near_spin = _norm(bpos - jnp.asarray(PB_SPIN)) < PB_SPIN_R
        spin_w = state.spin_w * (1.0 - 1.6 * PB_DT) + jnp.where(near_spin & ~waiting, _norm(bvel) * 0.02, 0.0)
        spin_w = jnp.minimum(spin_w, 40.0)
        spin_ang = state.spin_ang + spin_w * PB_DT
        ticks = (jnp.floor(spin_ang / jnp.pi) - jnp.floor(state.spin_ang / jnp.pi)).astype(_I32)
        targets_up = state.targets_up & ~tgt_h
        all_down = ~targets_up.any()
        targets_up = jnp.where(all_down, jnp.ones((PB_NT,), jnp.bool_), targets_up)
        gain = mult * (100 * n_b + 250 * n_t + 20 * n_s + 15 * ticks) + jnp.where(all_down, 1000, 0)
        gain = gain.astype(_I32)

        # --- stall breaker (ball jammed somewhere)
        slow = (_norm(bvel) < 10.0) & ~waiting
        stall_t = jnp.where(slow, state.stall_t + 1, 0)
        jam = stall_t >= 60
        jn = jax.random.uniform(k_stall, (2,), minval=-1.0, maxval=1.0)
        bvel = jnp.where(jam, jnp.stack([jn[0] * 120.0, -150.0 - 60.0 * jnp.abs(jn[1])]), bvel)
        stall_t = jnp.where(jam, 0, stall_t)

        # --- drain
        drained = (bpos[1] > PB_DRAIN_Y) & ~waiting
        balls_left = state.balls_left - drained.astype(_I32)
        bpos = jnp.where(drained, jnp.array(PB_LANE_POS, _F32), bpos)
        bvel = jnp.where(drained, jnp.zeros(2, _F32), bvel)
        waiting = waiting | drained
        wait_t = jnp.where(drained, 0, wait_t)
        combo = jnp.where(drained, 0, combo)
        combo_t = jnp.where(drained, 0, combo_t)
        mt = jnp.where(drained, 0, mt)

        next_step = state.step_count + 1
        score = state.score + gain
        done = (balls_left <= 0) | (next_step >= self.max_steps)
        rew = gain.astype(_F32) * 0.01 - jnp.where(drained, 0.3, 0.0)
        next_state = PinballState(
            step_count=next_step,
            ball_pos=bpos,
            ball_vel=bvel,
            waiting=waiting,
            wait_t=wait_t,
            flip_ang=ang,
            targets_up=targets_up,
            spin_ang=spin_ang,
            spin_w=spin_w,
            combo=combo,
            combo_t=combo_t,
            score=score,
            balls_left=balls_left,
            magnet_t=mt,
            magnet_cd=mcd,
            nudge_cd=ncd,
            stall_t=stall_t,
            bumper_hits=state.bumper_hits + n_b,
            last_gain=gain,
        )
        rew = rew.astype(_F32)
        info = {"score": score, "balls_left": balls_left, "combo": combo, "step": next_step}
        return self._get_obs(next_state), next_state, {"agent_0": rew, "agent_1": rew}, _done_dict(done), info

    def _get_obs(self, s: PinballState) -> dict[str, jax.Array]:
        out = {}
        fl = jnp.asarray(_PB_FLIPS)
        prog = (s.flip_ang - fl[:, 3]) / (fl[:, 4] - fl[:, 3])  # 0 rest .. 1 active
        mult = 1 + jnp.minimum(s.combo // 2, 4)
        for idx, name in enumerate(self.agents):
            own = [0, 2] if idx == 0 else [1, 3]
            oth = [1, 3] if idx == 0 else [0, 2]
            obs = jnp.concatenate(
                [
                    jnp.stack(
                        [
                            s.ball_pos[0] / PB_W,
                            s.ball_pos[1] / PB_H,
                            s.ball_vel[0] / PB_VMAX,
                            s.ball_vel[1] / PB_VMAX,
                            s.waiting.astype(_F32),
                        ]
                    ),
                    prog[jnp.array(own)],
                    prog[jnp.array(oth)],
                    s.targets_up.astype(_F32),
                    jnp.stack(
                        [
                            s.spin_w / 40.0,
                            s.combo.astype(_F32) / 10.0,
                            mult.astype(_F32) / 5.0,
                            s.balls_left.astype(_F32) / PB_BALLS,
                            (s.magnet_t > 0).astype(_F32),
                            s.magnet_cd.astype(_F32) / PB_MAGNET_CD,
                            s.nudge_cd[idx].astype(_F32) / PB_NUDGE_CD,
                            s.step_count.astype(_F32) / self.max_steps,
                            s.score.astype(_F32) / 20000.0,
                            jnp.float32(idx),
                            (s.wait_t.astype(_F32) / PB_AUTO_LAUNCH),
                        ]
                    ),
                    jnp.zeros((4,), _F32),
                ]
            )
            out[name] = jnp.clip(obs, -2.0, 2.0).astype(_F32)
        return out


def _pb_heuristic(state: PinballState, agent_idx, key) -> jax.Array:
    idx = jnp.asarray(agent_idx, _I32)
    bp, bv = state.ball_pos, state.ball_vel
    fl = jnp.asarray(_PB_FLIPS)
    A = fl[:, 0:2]
    B = A + fl[:, 2:3] * jnp.stack([jnp.cos(fl[:, 3]), jnp.sin(fl[:, 3])], axis=-1)
    ab = B - A
    t = jnp.clip(jnp.sum((bp[None, :] - A) * ab, axis=-1) / jnp.sum(ab * ab, axis=-1), 0.0, 1.0)
    dist = _norm(bp[None, :] - (A + t[:, None] * ab))
    thresh = jnp.array([52.0, 52.0, 42.0, 42.0], _F32)
    mine = jnp.asarray(PB_FLIP_OWNER) == idx
    near = mine & (dist < thresh) & (bv[1] > -120.0) & ~state.waiting
    # Pulse flippers (2 steps up, 1 step reset) so the ball gets active angular kick instead of resting on a frozen raised flipper
    press = near.any() & ((state.step_count % 3) != 0)
    lane = bp[0] > 470.0
    magnet = (
        (idx == 0)
        & (bp[1] > 690.0)
        & (bv[1] > 0.0)
        & ~lane
        & ~state.waiting
        & (state.magnet_cd == 0)
        & (state.magnet_t == 0)
    )
    plunge = (idx == 1) & state.waiting
    aux = magnet | plunge
    spd = _norm(bv)
    jammed = (spd < 40.0) & ~state.waiting & (bp[1] < 690.0) & (state.nudge_cd[idx] == 0)
    return (press.astype(_I32) + 2 * aux.astype(_I32) + 4 * jammed.astype(_I32)).astype(_I32)


PACK_ENVS: dict[str, type[MultiAgentEnv]] = {
    "neon_air_hockey_v2": NeonAirHockeyEnv,
    "tether_climbers_v2": TetherClimbersEnv,
    "pinball_coop_v2": PinballCoopEnv,
}

PACK_HEURISTICS: dict[str, Callable] = {
    "neon_air_hockey_v2": _hk_heuristic,
    "tether_climbers_v2": _cl_heuristic,
    "pinball_coop_v2": _pb_heuristic,
}
