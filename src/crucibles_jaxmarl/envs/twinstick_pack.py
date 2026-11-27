"""Crucibles v2 / Batch 3 — 360° Twin-Stick / Mouse-Aim Pack (3 pure-JAX environments).

All 3 games run at 25Hz (dt=0.04) and share an 8-sector twin-stick discrete action encoding
``Discrete(80)``: ``move (0..4) + 5 * aim8 (0..7) + 40 * primary (0..1)``.
(In the Web Arcade, mouse cursor or gamepad right-stick maps smoothly to 360° aim.)

Environments
============
* ``suroi_duel_v2`` (1v1 PvP Battle-Royale): break loot crates for SMG/Shotgun/Sniper +
  shield upgrades, take cover behind boulders, fight inside a shrinking storm ring.
* ``ricochet_tanks_v2`` (1v1 PvP Bank-Shot Tanks): fire shells that bounce off arena
  walls and interior barriers to snipe rivals around corners.
* ``knights_archers_v2`` (Co-op Asymmetric Arena): P0 Vanguard Knight cleaves & shield-bashes
  enemies; P1 Arcane Ranger fires piercing arrows that deal bonus damage to staggered foes.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from functools import partial
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np

from crucibles_jaxmarl.core import MultiAgentEnv
from crucibles_jaxmarl.spaces import Box, Discrete

F32 = jnp.float32
I32 = jnp.int32

TS_DT = 0.04
TS_MAX_STEPS = 1200
TS_NUM_ACTIONS = 80  # 5 move * 8 aim * 2 primary

_MV5 = jnp.array([[0.0, 0.0], [0.0, -1.0], [0.0, 1.0], [-1.0, 0.0], [1.0, 0.0]], dtype=F32)
_AIM_ANGLES = np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False, dtype=np.float32)
_AIM8 = jnp.asarray(np.stack([np.cos(_AIM_ANGLES), np.sin(_AIM_ANGLES)], axis=-1), dtype=F32)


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


def _decode_ts(a: jax.Array):
    mv = a % 5
    aim = (a // 5) % 8
    pri = (a // 40) == 1
    return mv, aim, pri


def _dir_to_aim8(vec: jax.Array) -> jax.Array:
    ang = jnp.arctan2(vec[1], vec[0])
    ang = jnp.mod(ang + 2.0 * jnp.pi, 2.0 * jnp.pi)
    return (jnp.round(ang / (np.pi / 4.0)).astype(I32)) % 8


def _vec_to_mv5(vec: jax.Array, dead: float = 0.2) -> jax.Array:
    ax, ay = jnp.abs(vec[0]), jnp.abs(vec[1])
    use_x = ax >= ay
    mx = jnp.where(vec[0] > dead, 4, jnp.where(vec[0] < -dead, 3, 0))
    my = jnp.where(vec[1] > dead, 2, jnp.where(vec[1] < -dead, 1, 0))
    return jnp.where(use_x, mx, my).astype(I32)


# ======================================================================================
# 1. suroi_duel_v2 (1v1 PvP Top-Down Battle Royale)
# ======================================================================================
SR_W, SR_H = 18.0, 14.0
SR_ROCKS = jnp.array([[5.5, 4.5], [12.5, 4.5], [5.5, 9.5], [12.5, 9.5]], dtype=F32)
SR_ROCK_R = 1.05
SR_CRATE_POS = jnp.array(
    [[9.0, 3.0], [9.0, 11.0], [3.5, 7.0], [14.5, 7.0], [7.5, 7.0], [10.5, 7.0]], dtype=F32
)
SR_MAX_BUL = 8  # 4 per player


@_pytree
class SuroiState:
    step_count: jax.Array
    pos: jax.Array         # (2, 2)
    aim: jax.Array         # (2,) int32 0..7
    hp: jax.Array          # (2,) float32 (max 100)
    shield: jax.Array      # (2,) float32 (max 50)
    weapon: jax.Array      # (2,) int32: 0=pistol, 1=SMG, 2=rifle
    cd: jax.Array          # (2,) int32
    crate_hp: jax.Array    # (6,) float32
    bul_pos: jax.Array     # (8, 2)
    bul_vel: jax.Array     # (8, 2)
    bul_own: jax.Array     # (8,) int32 (0 or 1)
    bul_act: jax.Array     # (8,) bool
    bul_dmg: jax.Array     # (8,) float32
    bul_slot: jax.Array    # (2,) int32
    kills: jax.Array       # (2,) int32
    score: jax.Array       # (2,) float32


class SuroiDuelEnv(MultiAgentEnv[SuroiState]):
    """1v1 PvP 2D Battle-Royale shooter with loot crates, cover rocks, and shrinking storm.

    Action ``Discrete(80)``: ``move(0..4) + 5*aim8(0..7) + 40*fire(0..1)``.
    """

    name = "suroi_duel_v2"

    def __init__(self, max_steps: int = TS_MAX_STEPS):
        self.max_steps = max_steps
        self.num_agents = 2
        self.agents = ["agent_0", "agent_1"]
        self.obs_dim = 26
        self.observation_spaces = {a: Box(-2.0, 2.0, (self.obs_dim,), F32) for a in self.agents}
        self.action_spaces = {a: Discrete(TS_NUM_ACTIONS) for a in self.agents}

    def _obs(self, s: SuroiState) -> dict[str, jax.Array]:
        storm_r = jnp.maximum(3.5, 10.5 - 7.0 * (s.step_count / float(self.max_steps)))
        out = {}
        for i, a in enumerate(self.agents):
            o = 1 - i
            v = jnp.concatenate(
                [
                    jnp.array(
                        [
                            s.pos[i, 0] / SR_W,
                            s.pos[i, 1] / SR_H,
                            s.pos[o, 0] / SR_W,
                            s.pos[o, 1] / SR_H,
                            (s.pos[o, 0] - s.pos[i, 0]) / SR_W,
                            (s.pos[o, 1] - s.pos[i, 1]) / SR_H,
                            s.hp[i] / 100.0,
                            s.shield[i] / 50.0,
                            s.weapon[i] / 2.0,
                            s.cd[i] / 14.0,
                            s.hp[o] / 100.0,
                            s.shield[o] / 50.0,
                            s.weapon[o] / 2.0,
                            storm_r / 11.0,
                            (SR_W * 0.5 - s.pos[i, 0]) / SR_W,
                            (SR_H * 0.5 - s.pos[i, 1]) / SR_H,
                            s.kills[i] / 5.0,
                            s.kills[o] / 5.0,
                            float(i),
                            s.step_count / float(self.max_steps),
                        ],
                        dtype=F32,
                    ),
                    (s.crate_hp > 0).astype(F32),
                ]
            )
            out[a] = jnp.clip(v, -2.0, 2.0)
        return out

    @partial(jax.jit, static_argnums=(0,))
    def reset(self, key: jax.Array):
        j = jax.random.uniform(key, (2, 2), minval=-0.5, maxval=0.5)
        s = SuroiState(
            step_count=jnp.int32(0),
            pos=jnp.array([[2.2, 7.0], [15.8, 7.0]], F32) + j,
            aim=jnp.array([0, 4], I32),
            hp=jnp.array([100.0, 100.0], F32),
            shield=jnp.array([15.0, 15.0], F32),
            weapon=jnp.zeros((2,), I32),
            cd=jnp.zeros((2,), I32),
            crate_hp=jnp.full((6,), 30.0, F32),
            bul_pos=jnp.zeros((SR_MAX_BUL, 2), F32),
            bul_vel=jnp.zeros((SR_MAX_BUL, 2), F32),
            bul_own=jnp.array([0, 0, 0, 0, 1, 1, 1, 1], I32),
            bul_act=jnp.zeros((SR_MAX_BUL,), jnp.bool_),
            bul_dmg=jnp.full((SR_MAX_BUL,), 18.0, F32),
            bul_slot=jnp.zeros((2,), I32),
            kills=jnp.zeros((2,), I32),
            score=jnp.zeros((2,), F32),
        )
        return self._obs(s), s

    @partial(jax.jit, static_argnums=(0,))
    def step_env(self, key: jax.Array, state: SuroiState, actions):
        del key
        a = jnp.clip(jnp.stack([actions["agent_0"], actions["agent_1"]]).astype(I32), 0, TS_NUM_ACTIONS - 1)
        mv, aim, fire = _decode_ts(a)

        # Move agents & resolve rock cover pushout
        cand = state.pos + _MV5[mv] * (5.2 * TS_DT)
        cand = jnp.clip(cand, jnp.array([0.7, 0.7], F32), jnp.array([SR_W - 0.7, SR_H - 0.7], F32))
        for r_i in range(SR_ROCKS.shape[0]):
            diff = cand - SR_ROCKS[r_i][None, :]
            d = jnp.sqrt(jnp.sum(diff * diff, axis=-1, keepdims=True) + 1e-6)
            push = (diff / d) * jnp.maximum(0.0, SR_ROCK_R + 0.55 - d)
            cand = cand + push
        pos = jnp.clip(cand, jnp.array([0.7, 0.7], F32), jnp.array([SR_W - 0.7, SR_H - 0.7], F32))

        # Spawn bullets
        bul_pos, bul_vel, bul_act, bul_dmg = state.bul_pos, state.bul_vel, state.bul_act, state.bul_dmg
        bul_slot = state.bul_slot
        cd = jnp.maximum(state.cd - 1, 0)
        w_cd = jnp.array([10, 6, 13], I32)
        w_dmg = jnp.array([18.0, 14.0, 32.0], F32)
        w_spd = jnp.array([16.0, 18.0, 23.0], F32)

        for i in range(2):
            do_f = fire[i] & (cd[i] == 0)
            idx = i * 4 + (bul_slot[i] % 4)
            dvec = _AIM8[aim[i]]
            bul_pos = bul_pos.at[idx].set(jnp.where(do_f, pos[i] + dvec * 0.7, bul_pos[idx]))
            bul_vel = bul_vel.at[idx].set(jnp.where(do_f, dvec * w_spd[state.weapon[i]], bul_vel[idx]))
            bul_act = bul_act.at[idx].set(jnp.where(do_f, True, bul_act[idx]))
            bul_dmg = bul_dmg.at[idx].set(jnp.where(do_f, w_dmg[state.weapon[i]], bul_dmg[idx]))
            bul_slot = bul_slot.at[i].set(jnp.where(do_f, (bul_slot[i] + 1) % 4, bul_slot[i]))
            cd = cd.at[i].set(jnp.where(do_f, w_cd[state.weapon[i]], cd[i]))

        # Advance bullets & collide with walls, rocks, crates, and rival
        bul_pos = jnp.where(bul_act[:, None], bul_pos + bul_vel * TS_DT, bul_pos)
        oob = (bul_pos[:, 0] < 0.2) | (bul_pos[:, 0] > SR_W - 0.2) | (bul_pos[:, 1] < 0.2) | (bul_pos[:, 1] > SR_H - 0.2)
        hit_rock = jnp.any(
            jnp.sqrt(jnp.sum((bul_pos[:, None, :] - SR_ROCKS[None, :, :]) ** 2, axis=-1)) < SR_ROCK_R,
            axis=1,
        )
        bul_act = bul_act & (~oob) & (~hit_rock)

        # Crate hits -> break crate grants weapon upgrade + shield!
        d_bc = jnp.sqrt(jnp.sum((bul_pos[:, None, :] - SR_CRATE_POS[None, :, :]) ** 2, axis=-1))
        hit_c = bul_act[:, None] & (state.crate_hp[None, :] > 0) & (d_bc < 0.95)
        crate_dmg = jnp.sum(jnp.where(hit_c, bul_dmg[:, None], 0.0), axis=0)
        crate_hp = jnp.maximum(0.0, state.crate_hp - crate_dmg)
        broke = (state.crate_hp > 0) & (crate_hp <= 0)
        # Who broke each crate?
        broke_by0 = broke & jnp.any(hit_c & (state.bul_own[:, None] == 0), axis=0)
        broke_by1 = broke & jnp.any(hit_c & (state.bul_own[:, None] == 1), axis=0)
        weapon = jnp.stack([
            jnp.minimum(2, state.weapon[0] + jnp.any(broke_by0).astype(I32)),
            jnp.minimum(2, state.weapon[1] + jnp.any(broke_by1).astype(I32)),
        ])
        shield = jnp.stack([
            jnp.minimum(50.0, state.shield[0] + jnp.sum(broke_by0.astype(F32)) * 20.0),
            jnp.minimum(50.0, state.shield[1] + jnp.sum(broke_by1.astype(F32)) * 20.0),
        ])
        bul_act = bul_act & (~jnp.any(hit_c, axis=1))

        # Agent hits
        d_ba = jnp.sqrt(jnp.sum((bul_pos[:, None, :] - pos[None, :, :]) ** 2, axis=-1))  # (8, 2)
        hit_a = bul_act[:, None] & (state.bul_own[:, None] != jnp.arange(2)[None, :]) & (d_ba < 0.72)
        dmg_taken = jnp.sum(jnp.where(hit_a, bul_dmg[:, None], 0.0), axis=0)
        bul_act = bul_act & (~jnp.any(hit_a, axis=1))

        # Storm damage outside shrinking circle
        center = jnp.array([SR_W * 0.5, SR_H * 0.5], F32)
        storm_r = jnp.maximum(3.5, 10.5 - 7.0 * (state.step_count / float(self.max_steps)))
        in_storm = jnp.sqrt(jnp.sum((pos - center[None, :]) ** 2, axis=-1)) > storm_r
        dmg_taken = dmg_taken + jnp.where(in_storm, 0.35, 0.0)

        # Apply shield absorption then HP
        abs_s = jnp.minimum(shield, dmg_taken)
        shield = shield - abs_s
        hp = state.hp - (dmg_taken - abs_s)

        killed = hp <= 0.0
        kills = state.kills + killed[::-1].astype(I32)
        respawn_pos = jnp.array([[2.2, 7.0], [15.8, 7.0]], F32)
        pos = jnp.where(killed[:, None], respawn_pos, pos)
        hp = jnp.where(killed, 100.0, hp)
        shield = jnp.where(killed, 15.0, shield)

        # Zero-sum PvP reward (damage + kills + crate bonus)
        g0 = dmg_taken[1] * 0.2 + jnp.where(killed[1], 25.0, 0.0) + jnp.sum(broke_by0.astype(F32)) * 3.0
        g1 = dmg_taken[0] * 0.2 + jnp.where(killed[0], 25.0, 0.0) + jnp.sum(broke_by1.astype(F32)) * 3.0
        r0 = (g0 - g1).astype(F32)
        score = state.score + jnp.stack([g0, g1]).astype(F32)

        nxt = state.step_count + 1
        done = (nxt >= self.max_steps) | (jnp.max(kills) >= 5)
        ns = SuroiState(
            step_count=nxt, pos=pos, aim=aim, hp=hp, shield=shield, weapon=weapon, cd=cd,
            crate_hp=crate_hp, bul_pos=bul_pos, bul_vel=bul_vel, bul_own=state.bul_own,
            bul_act=bul_act, bul_dmg=bul_dmg, bul_slot=bul_slot, kills=kills, score=score,
        )
        return self._obs(ns), ns, {"agent_0": r0, "agent_1": -r0}, _dones(done), {
            "score_0": score[0], "score_1": score[1], "kills_0": kills[0], "kills_1": kills[1],
        }


def _sr_heuristic(state: SuroiState, agent_idx, key) -> jax.Array:
    del key
    idx = jnp.asarray(agent_idx, I32)
    me = state.pos[idx]
    en = state.pos[1 - idx]
    center = jnp.array([SR_W * 0.5, SR_H * 0.5], F32)
    storm_r = jnp.maximum(3.5, 10.5 - 7.0 * (state.step_count / float(TS_MAX_STEPS)))
    far_storm = jnp.sqrt(jnp.sum((me - center) ** 2)) > (storm_r - 1.2)
    # Grab 1 loot crate if weapon==0, else duel enemy directly
    d_cr = jnp.sqrt(jnp.sum((SR_CRATE_POS - me[None, :]) ** 2, axis=-1))
    has_cr = state.crate_hp > 0
    cid = jnp.argmin(jnp.where(has_cr, d_cr, 999.0))
    want_loot = (state.weapon[idx] == 0) & jnp.any(has_cr) & (d_cr[cid] < 5.0)
    aim_tgt = jnp.where(want_loot, SR_CRATE_POS[cid], en)
    rel = en - me
    dist_en = jnp.sqrt(jnp.sum(rel * rel) + 1e-6)
    move_vec = jnp.where(far_storm, center - me, jnp.where(dist_en > 4.5, rel, jnp.array([-rel[1], rel[0]])))
    mv = _vec_to_mv5(move_vec, 0.15)
    aim = _dir_to_aim8(aim_tgt - me)
    return (mv + 5 * aim + 40).astype(I32)


# ======================================================================================
# 2. ricochet_tanks_v2 (1v1 PvP Wall-Bouncing Tank Duel)
# ======================================================================================
RT_W, RT_H = 16.0, 12.0
# Two symmetric vertical baffle walls: x in [5.4, 6.2], y in [2.5, 6.5] and x in [9.8, 10.6], y in [5.5, 9.5]
RT_WALLS = jnp.array(
    [
        [5.4, 6.2, 2.2, 6.4],
        [9.8, 10.6, 5.6, 9.8],
    ],
    dtype=F32,
)
RT_MAX_SH = 6  # 3 shells per tank


@_pytree
class TankState:
    step_count: jax.Array
    pos: jax.Array         # (2, 2)
    aim: jax.Array         # (2,)
    hp: jax.Array          # (2,) int32 (max 5)
    cd: jax.Array          # (2,) int32
    sh_pos: jax.Array      # (6, 2)
    sh_vel: jax.Array      # (6, 2)
    sh_own: jax.Array      # (6,) int32
    sh_bnc: jax.Array      # (6,) int32 remaining wall bounces
    sh_act: jax.Array      # (6,) bool
    sh_slot: jax.Array     # (2,) int32
    kills: jax.Array       # (2,) int32
    score: jax.Array       # (2,) float32


class RicochetTanksEnv(MultiAgentEnv[TankState]):
    """1v1 PvP Wii-Tanks style duel where shells ricochet off arena & baffle walls.

    Action ``Discrete(80)``: ``move(0..4) + 5*aim8(0..7) + 40*fire(0..1)``.
    """

    name = "ricochet_tanks_v2"

    def __init__(self, max_steps: int = TS_MAX_STEPS):
        self.max_steps = max_steps
        self.num_agents = 2
        self.agents = ["agent_0", "agent_1"]
        self.obs_dim = 22
        self.observation_spaces = {a: Box(-2.0, 2.0, (self.obs_dim,), F32) for a in self.agents}
        self.action_spaces = {a: Discrete(TS_NUM_ACTIONS) for a in self.agents}

    def _obs(self, s: TankState) -> dict[str, jax.Array]:
        out = {}
        for i, a in enumerate(self.agents):
            o = 1 - i
            v = jnp.concatenate(
                [
                    jnp.array(
                        [
                            s.pos[i, 0] / RT_W,
                            s.pos[i, 1] / RT_H,
                            s.pos[o, 0] / RT_W,
                            s.pos[o, 1] / RT_H,
                            (s.pos[o, 0] - s.pos[i, 0]) / RT_W,
                            (s.pos[o, 1] - s.pos[i, 1]) / RT_H,
                            s.hp[i] / 5.0,
                            s.hp[o] / 5.0,
                            s.cd[i] / 14.0,
                            s.kills[i] / 5.0,
                            s.kills[o] / 5.0,
                            float(i),
                        ],
                        dtype=F32,
                    ),
                    (s.sh_pos[:4] / jnp.array([RT_W, RT_H], F32)).reshape(-1),
                    jnp.array([s.sh_act[0].astype(F32), s.step_count / float(self.max_steps)], dtype=F32),
                ]
            )
            out[a] = jnp.clip(v, -2.0, 2.0)
        return out

    @partial(jax.jit, static_argnums=(0,))
    def reset(self, key: jax.Array):
        j = jax.random.uniform(key, (2, 2), minval=-0.4, maxval=0.4)
        s = TankState(
            step_count=jnp.int32(0),
            pos=jnp.array([[2.0, 6.0], [14.0, 6.0]], F32) + j,
            aim=jnp.array([0, 4], I32),
            hp=jnp.array([5, 5], I32),
            cd=jnp.zeros((2,), I32),
            sh_pos=jnp.zeros((RT_MAX_SH, 2), F32),
            sh_vel=jnp.zeros((RT_MAX_SH, 2), F32),
            sh_own=jnp.array([0, 0, 0, 1, 1, 1], I32),
            sh_bnc=jnp.ones((RT_MAX_SH,), I32),
            sh_act=jnp.zeros((RT_MAX_SH,), jnp.bool_),
            sh_slot=jnp.zeros((2,), I32),
            kills=jnp.zeros((2,), I32),
            score=jnp.zeros((2,), F32),
        )
        return self._obs(s), s

    @partial(jax.jit, static_argnums=(0,))
    def step_env(self, key: jax.Array, state: TankState, actions):
        del key
        a = jnp.clip(jnp.stack([actions["agent_0"], actions["agent_1"]]).astype(I32), 0, TS_NUM_ACTIONS - 1)
        mv, aim, fire = _decode_ts(a)

        cand = jnp.clip(state.pos + _MV5[mv] * (4.4 * TS_DT), jnp.array([0.8, 0.8], F32), jnp.array([RT_W - 0.8, RT_H - 0.8], F32))
        # Block against baffle walls
        hit_w = jnp.zeros((2,), jnp.bool_)
        for wi in range(2):
            w = RT_WALLS[wi]
            hit_w = hit_w | ((cand[:, 0] > w[0] - 0.55) & (cand[:, 0] < w[1] + 0.55) & (cand[:, 1] > w[2] - 0.55) & (cand[:, 1] < w[3] + 0.55))
        pos = jnp.where(hit_w[:, None], state.pos, cand)

        sh_pos, sh_vel, sh_bnc, sh_act = state.sh_pos, state.sh_vel, state.sh_bnc, state.sh_act
        sh_slot = state.sh_slot
        cd = jnp.maximum(state.cd - 1, 0)
        for i in range(2):
            do_f = fire[i] & (cd[i] == 0)
            idx = i * 3 + (sh_slot[i] % 3)
            dvec = _AIM8[aim[i]]
            sh_pos = sh_pos.at[idx].set(jnp.where(do_f, pos[i] + dvec * 0.75, sh_pos[idx]))
            sh_vel = sh_vel.at[idx].set(jnp.where(do_f, dvec * 13.5, sh_vel[idx]))
            sh_bnc = sh_bnc.at[idx].set(jnp.where(do_f, 1, sh_bnc[idx]))
            sh_act = sh_act.at[idx].set(jnp.where(do_f, True, sh_act[idx]))
            sh_slot = sh_slot.at[i].set(jnp.where(do_f, (sh_slot[i] + 1) % 3, sh_slot[i]))
            cd = cd.at[i].set(jnp.where(do_f, 14, cd[i]))

        # Advance shells with true outer-wall + baffle ricochet!
        np_pos = jnp.where(sh_act[:, None], sh_pos + sh_vel * TS_DT, sh_pos)
        hit_x = sh_act & ((np_pos[:, 0] < 0.3) | (np_pos[:, 0] > RT_W - 0.3))
        hit_y = sh_act & ((np_pos[:, 1] < 0.3) | (np_pos[:, 1] > RT_H - 0.3))
        for wi in range(2):
            w = RT_WALLS[wi]
            in_b = sh_act & (np_pos[:, 0] >= w[0]) & (np_pos[:, 0] <= w[1]) & (np_pos[:, 1] >= w[2]) & (np_pos[:, 1] <= w[3])
            was_out_x = (sh_pos[:, 0] < w[0]) | (sh_pos[:, 0] > w[1])
            hit_x = hit_x | (in_b & was_out_x)
            hit_y = hit_y | (in_b & (~was_out_x))

        bounced = hit_x | hit_y
        sh_vel = sh_vel.at[:, 0].set(jnp.where(hit_x, -sh_vel[:, 0], sh_vel[:, 0]))
        sh_vel = sh_vel.at[:, 1].set(jnp.where(hit_y, -sh_vel[:, 1], sh_vel[:, 1]))
        sh_pos = jnp.where(bounced[:, None], sh_pos + sh_vel * TS_DT, np_pos)
        sh_act = sh_act & (~(bounced & (sh_bnc <= 0)))
        sh_bnc = jnp.where(bounced, sh_bnc - 1, sh_bnc)

        # Hit rival tank (also bonus points for bank-shot kills when sh_bnc == 0!)
        d_sa = jnp.sqrt(jnp.sum((sh_pos[:, None, :] - pos[None, :, :]) ** 2, axis=-1))
        hit_a = sh_act[:, None] & (state.sh_own[:, None] != jnp.arange(2)[None, :]) & (d_sa < 0.8)
        hits_on = jnp.sum(hit_a.astype(I32), axis=0)
        bank_bonus = jnp.sum((hit_a & (sh_bnc[:, None] == 0)).astype(F32), axis=0)
        sh_act = sh_act & (~jnp.any(hit_a, axis=1))

        hp = state.hp - hits_on
        killed = hp <= 0
        kills = state.kills + killed[::-1].astype(I32)
        pos = jnp.where(killed[:, None], jnp.array([[2.0, 6.0], [14.0, 6.0]], F32), pos)
        hp = jnp.where(killed, 5, hp)

        g0 = hits_on[1].astype(F32) * 8.0 + bank_bonus[1] * 6.0 + jnp.where(killed[1], 25.0, 0.0)
        g1 = hits_on[0].astype(F32) * 8.0 + bank_bonus[0] * 6.0 + jnp.where(killed[0], 25.0, 0.0)
        r0 = (g0 - g1).astype(F32)
        score = state.score + jnp.stack([g0, g1]).astype(F32)
        nxt = state.step_count + 1
        done = (nxt >= self.max_steps) | (jnp.max(kills) >= 5)
        ns = TankState(
            step_count=nxt, pos=pos, aim=aim, hp=hp, cd=cd, sh_pos=sh_pos, sh_vel=sh_vel,
            sh_own=state.sh_own, sh_bnc=sh_bnc, sh_act=sh_act, sh_slot=sh_slot, kills=kills, score=score,
        )
        return self._obs(ns), ns, {"agent_0": r0, "agent_1": -r0}, _dones(done), {
            "score_0": score[0], "score_1": score[1], "kills_0": kills[0], "kills_1": kills[1],
        }


def _rt_heuristic(state: TankState, agent_idx, key) -> jax.Array:
    del key
    idx = jnp.asarray(agent_idx, I32)
    me, en = state.pos[idx], state.pos[1 - idx]
    rel = en - me
    # Navigate around central baffles: if separated by baffle X, route via bottom open lane y=10.6 (for P0) or top lane y=1.4 (for P1)
    baffle_between = ((me[0] < 6.4) & (en[0] > 5.2)) | ((me[0] > 9.6) & (en[0] < 10.8))
    lane_y = jnp.where(me[1] > 6.0, 10.7, 1.3)
    in_baffle_y = (me[1] > 1.8) & (me[1] < 10.2)
    nav_tgt = jnp.where(baffle_between & in_baffle_y, jnp.array([me[0], lane_y], F32), en)
    dist = jnp.sqrt(jnp.sum(rel * rel) + 1e-6)
    mv_vec = jnp.where(dist > 4.5, nav_tgt - me, jnp.array([0.0, jnp.where(me[1] > 6.0, -1.0, 1.0)], F32))
    mv = _vec_to_mv5(mv_vec, 0.2)
    aim = _dir_to_aim8(rel)
    return (mv + 5 * aim + 40).astype(I32)


# ======================================================================================
# 3. knights_archers_v2 (Co-op Asymmetric Knight + Archer Wave Defense)
# ======================================================================================
KA_W, KA_H = 16.0, 12.0
KA_CRYSTAL = jnp.array([8.0, 6.0], dtype=F32)
KA_N_FOES = 6
KA_N_ARROWS = 4
KA_SPAWNS = jnp.array(
    [[1.0, 1.5], [15.0, 1.5], [1.0, 10.5], [15.0, 10.5], [8.0, 0.8], [8.0, 11.2]], dtype=F32
)


@_pytree
class KnightsState:
    step_count: jax.Array
    pos: jax.Array          # (2, 2) P0=Knight, P1=Archer
    aim: jax.Array          # (2,)
    cd: jax.Array           # (2,)
    foe_pos: jax.Array      # (6, 2)
    foe_hp: jax.Array       # (6,) float32
    foe_stag: jax.Array     # (6,) int32 staggered timer (takes 2x arrow dmg!)
    arr_pos: jax.Array      # (4, 2)
    arr_vel: jax.Array      # (4, 2)
    arr_act: jax.Array      # (4,) bool
    arr_slot: jax.Array     # () int32
    crystal_hp: jax.Array   # () float32 (max 100)
    kills: jax.Array        # () int32
    score: jax.Array        # () float32


class KnightsArchersEnv(MultiAgentEnv[KnightsState]):
    """Co-op asymmetric wave survival: P0 Knight shield-cleaves & staggers, P1 Archer snipes.

    Action ``Discrete(80)``: ``move(0..4) + 5*aim8(0..7) + 40*attack(0..1)``.
    """

    name = "knights_archers_v2"

    def __init__(self, max_steps: int = TS_MAX_STEPS):
        self.max_steps = max_steps
        self.num_agents = 2
        self.agents = ["agent_0", "agent_1"]
        self.obs_dim = 28
        self.observation_spaces = {a: Box(-2.0, 2.0, (self.obs_dim,), F32) for a in self.agents}
        self.action_spaces = {a: Discrete(TS_NUM_ACTIONS) for a in self.agents}

    def _obs(self, s: KnightsState) -> dict[str, jax.Array]:
        out = {}
        for i, a in enumerate(self.agents):
            o = 1 - i
            frel = ((s.foe_pos - s.pos[i][None, :]) / jnp.array([KA_W, KA_H], F32)).reshape(-1)
            v = jnp.concatenate(
                [
                    jnp.array(
                        [
                            s.pos[i, 0] / KA_W,
                            s.pos[i, 1] / KA_H,
                            s.pos[o, 0] / KA_W,
                            s.pos[o, 1] / KA_H,
                            s.cd[i] / 12.0,
                            s.crystal_hp / 100.0,
                            s.kills / 30.0,
                            float(i),
                        ],
                        dtype=F32,
                    ),
                    frel,
                    (s.foe_hp / 40.0),
                    jnp.array([s.step_count / float(self.max_steps), s.score / 300.0], dtype=F32),
                ]
            )
            out[a] = jnp.clip(v, -2.0, 2.0)
        return out

    @partial(jax.jit, static_argnums=(0,))
    def reset(self, key: jax.Array):
        j = jax.random.uniform(key, (KA_N_FOES, 2), minval=-0.4, maxval=0.4)
        s = KnightsState(
            step_count=jnp.int32(0),
            pos=jnp.array([[6.2, 6.0], [9.8, 6.0]], F32),
            aim=jnp.array([4, 0], I32),
            cd=jnp.zeros((2,), I32),
            foe_pos=KA_SPAWNS + j,
            foe_hp=jnp.full((KA_N_FOES,), 36.0, F32),
            foe_stag=jnp.zeros((KA_N_FOES,), I32),
            arr_pos=jnp.zeros((KA_N_ARROWS, 2), F32),
            arr_vel=jnp.zeros((KA_N_ARROWS, 2), F32),
            arr_act=jnp.zeros((KA_N_ARROWS,), jnp.bool_),
            arr_slot=jnp.int32(0),
            crystal_hp=jnp.float32(100.0),
            kills=jnp.int32(0),
            score=jnp.float32(0.0),
        )
        return self._obs(s), s

    @partial(jax.jit, static_argnums=(0,))
    def step_env(self, key: jax.Array, state: KnightsState, actions):
        a = jnp.clip(jnp.stack([actions["agent_0"], actions["agent_1"]]).astype(I32), 0, TS_NUM_ACTIONS - 1)
        mv, aim, atk = _decode_ts(a)
        pos = jnp.clip(state.pos + _MV5[mv] * (5.2 * TS_DT), jnp.array([0.7, 0.7], F32), jnp.array([KA_W - 0.7, KA_H - 0.7], F32))
        cd = jnp.maximum(state.cd - 1, 0)

        # P0 Vanguard Knight: melee shield cleave (radius 2.4, knocks back + staggers + 20 dmg)
        do_cleave = atk[0] & (cd[0] == 0)
        f_rel0 = state.foe_pos - pos[0][None, :]
        f_d0 = jnp.sqrt(jnp.sum(f_rel0 * f_rel0, axis=-1) + 1e-6)
        aim_v0 = _AIM8[aim[0]]
        dot0 = jnp.sum((f_rel0 / f_d0[:, None]) * aim_v0[None, :], axis=-1)
        cleave_hit = do_cleave & (f_d0 < 2.6) & (dot0 > 0.1)
        foe_pos = state.foe_pos + jnp.where(cleave_hit[:, None], (f_rel0 / f_d0[:, None]) * 1.6, 0.0)
        foe_hp = state.foe_hp - jnp.where(cleave_hit, 20.0, 0.0)
        foe_stag = jnp.where(cleave_hit, 35, jnp.maximum(state.foe_stag - 1, 0))
        cd = cd.at[0].set(jnp.where(do_cleave, 10, cd[0]))

        # P1 Arcane Ranger: piercing arrow (22 dmg, 40 dmg vs staggered foes!)
        do_shot = atk[1] & (cd[1] == 0)
        arr_pos, arr_vel, arr_act = state.arr_pos, state.arr_vel, state.arr_act
        slot = state.arr_slot
        aim_v1 = _AIM8[aim[1]]
        arr_pos = arr_pos.at[slot].set(jnp.where(do_shot, pos[1] + aim_v1 * 0.6, arr_pos[slot]))
        arr_vel = arr_vel.at[slot].set(jnp.where(do_shot, aim_v1 * 18.0, arr_vel[slot]))
        arr_act = arr_act.at[slot].set(jnp.where(do_shot, True, arr_act[slot]))
        arr_slot = jnp.where(do_shot, (slot + 1) % KA_N_ARROWS, slot)
        cd = cd.at[1].set(jnp.where(do_shot, 9, cd[1]))

        arr_pos = jnp.where(arr_act[:, None], arr_pos + arr_vel * TS_DT, arr_pos)
        aoob = (arr_pos[:, 0] < 0.1) | (arr_pos[:, 0] > KA_W - 0.1) | (arr_pos[:, 1] < 0.1) | (arr_pos[:, 1] > KA_H - 0.1)
        arr_act = arr_act & (~aoob)

        d_af = jnp.sqrt(jnp.sum((arr_pos[:, None, :] - foe_pos[None, :, :]) ** 2, axis=-1))  # (4, 6)
        hit_af = arr_act[:, None] & (d_af < 0.95)
        arrow_dmg = jnp.where(foe_stag > 0, 40.0, 22.0)
        foe_hp = foe_hp - jnp.sum(hit_af.astype(F32), axis=0) * arrow_dmg
        combo_hits = jnp.sum(jnp.any(hit_af, axis=0) & (foe_stag > 0))
        arr_act = arr_act & (~jnp.any(hit_af, axis=1))

        # Foes march toward central crystal
        to_c = KA_CRYSTAL[None, :] - foe_pos
        dc = jnp.sqrt(jnp.sum(to_c * to_c, axis=-1, keepdims=True) + 1e-6)
        f_spd = jnp.where(foe_stag > 0, 0.7, 1.85)[:, None]
        foe_pos = foe_pos + (to_c / dc) * (f_spd * TS_DT)

        hit_crys = dc[:, 0] < 1.15
        crystal_hp = jnp.maximum(0.0, state.crystal_hp - jnp.sum(hit_crys.astype(F32)) * 8.0)

        # Respawn killed or crystal-impacted foes at edges
        dead_f = (foe_hp <= 0.0) | hit_crys
        got_kills = jnp.sum((foe_hp <= 0.0).astype(I32))
        jitter = jax.random.uniform(key, (KA_N_FOES, 2), minval=-0.5, maxval=0.5)
        foe_pos = jnp.where(dead_f[:, None], KA_SPAWNS + jitter, foe_pos)
        foe_hp = jnp.where(dead_f, 36.0, foe_hp)
        foe_stag = jnp.where(dead_f, 0, foe_stag)

        rew = (
            got_kills.astype(F32) * 14.0
            + combo_hits.astype(F32) * 4.0
            + jnp.sum(cleave_hit.astype(F32)) * 2.0
            - jnp.sum(hit_crys.astype(F32)) * 4.0
        )
        kills = state.kills + got_kills
        nxt = state.step_count + 1
        done = (crystal_hp <= 0.0) | (nxt >= self.max_steps)
        score = state.score + rew
        ns = KnightsState(
            step_count=nxt, pos=pos, aim=aim, cd=cd, foe_pos=foe_pos, foe_hp=foe_hp, foe_stag=foe_stag,
            arr_pos=arr_pos, arr_vel=arr_vel, arr_act=arr_act, arr_slot=arr_slot,
            crystal_hp=crystal_hp, kills=kills, score=score.astype(F32),
        )
        r = rew.astype(F32)
        return self._obs(ns), ns, {"agent_0": r, "agent_1": r}, _dones(done), {
            "score": score, "kills": kills, "crystal_hp": crystal_hp,
        }


def _ka_heuristic(state: KnightsState, agent_idx, key) -> jax.Array:
    del key
    idx = jnp.asarray(agent_idx, I32)
    me = state.pos[idx]
    # Pick foe closest to crystal
    dc = jnp.sqrt(jnp.sum((state.foe_pos - KA_CRYSTAL[None, :]) ** 2, axis=-1))
    fid = jnp.argmin(dc)
    ftgt = state.foe_pos[fid]
    rel = ftgt - me
    dist = jnp.sqrt(jnp.sum(rel * rel) + 1e-6)
    # P0 Knight closes in for melee cleave; P1 Archer kites around crystal and snipes
    mv_k = _vec_to_mv5(rel, 0.2)
    kite_pt = KA_CRYSTAL - (ftgt - KA_CRYSTAL) * 0.35
    mv_a = _vec_to_mv5(kite_pt - me, 0.3)
    mv = jnp.where(idx == 0, mv_k, mv_a)
    aim = _dir_to_aim8(rel)
    fire = jnp.where(idx == 0, dist < 2.5, True)
    return (mv + 5 * aim + 40 * fire.astype(I32)).astype(I32)


PACK_ENVS: dict[str, type[MultiAgentEnv]] = {
    "suroi_duel_v2": SuroiDuelEnv,
    "ricochet_tanks_v2": RicochetTanksEnv,
    "knights_archers_v2": KnightsArchersEnv,
}

PACK_HEURISTICS: dict[str, Callable] = {
    "suroi_duel_v2": _sr_heuristic,
    "ricochet_tanks_v2": _rt_heuristic,
    "knights_archers_v2": _ka_heuristic,
}
