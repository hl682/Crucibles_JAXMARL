"""Crucibles v2 / Batch 2 — Asymmetric 2D Side-Scrolling Platformer Pack (4 pure-JAX envs).

All 4 games share smooth 25Hz (dt=0.04) side-scrolling gravity, jumping, and platform
collision physics with asymmetric co-op tool combos (100% original mechanics):

* ``nail_and_hammer_v2`` (Co-op): P0 throws/recalls horizontal iron nails into soft-wood
  pillars to build temporary perches; P1 swings a heavy hammer to smash crystal switches
  and vault off nails so both reach the summit gate. ``Discrete(18)``.
* ``sap_and_match_v2`` (Co-op): P0 sprays sticky amber sap onto chasms (bouncy trampoline)
  and bramble barriers; P1 shoots ignition sparks to burn sap-coated brambles and gather
  unlocked sprout cores. ``Discrete(18)``.
* ``polarity_twins_v2`` (Co-op): Red & Blue magnet heroes toggle Attract/Repel polarity
  to fling each other across chasms and hoist steel crates onto elevated pressure plates.
  ``Discrete(12)``.
* ``fire_frost_temple_v2`` (Co-op): Frost freezes water pools into solid ice bridges for
  Ember; Ember melts ice barriers blocking Frost so both gather elemental gems & reach shrines.
  ``Discrete(12)``.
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

PL_W = 20.0
PL_H = 11.0
PL_DT = 0.04
PL_G = -26.0
PL_VX = 6.2
PL_JUMP = 11.8
PL_R = 0.42
PL_MAX_STEPS = 1200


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


def _platform_step(pos, vel, move_x, jump, platforms, active_mask, jump_boost=None):
    """Integrate 2 agents with gravity & one-way landing platforms (x0, x1, y)."""
    # One-way platform standing check
    x, y = pos[:, 0], pos[:, 1]
    px0, px1, py = platforms[:, 0], platforms[:, 1], platforms[:, 2]
    on_floor = y <= PL_R + 0.04
    above_p = (
        active_mask[None, :]
        & (x[:, None] >= px0[None, :] - 0.15)
        & (x[:, None] <= px1[None, :] + 0.15)
        & (jnp.abs((y[:, None] - PL_R) - py[None, :]) < 0.18)
        & (vel[:, 1:2] <= 0.2)
    )
    grounded = on_floor | jnp.any(above_p, axis=1)

    vx = move_x * PL_VX
    jb = PL_JUMP if jump_boost is None else jump_boost
    vy = jnp.where(jump & grounded, jb, vel[:, 1])
    vy = vy + PL_G * PL_DT

    nx = jnp.clip(x + vx * PL_DT, PL_R, PL_W - PL_R)
    ny = y + vy * PL_DT

    # Landing on any active platform while descending
    crossed = (
        active_mask[None, :]
        & (nx[:, None] >= px0[None, :] - 0.15)
        & (nx[:, None] <= px1[None, :] + 0.15)
        & (y[:, None] - PL_R >= py[None, :] - 0.18)
        & (ny[:, None] - PL_R <= py[None, :] + 0.05)
        & (vy[:, None] <= 0.0)
    )
    land_y = jnp.max(jnp.where(crossed, py[None, :] + PL_R, -10.0), axis=1)
    did_land = jnp.any(crossed, axis=1)
    ny = jnp.where(did_land, land_y, ny)
    vy = jnp.where(did_land, 0.0, vy)

    # Ground clamp
    hit_g = ny <= PL_R
    ny = jnp.where(hit_g, PL_R, ny)
    vy = jnp.where(hit_g, jnp.maximum(vy, 0.0), vy)
    ny = jnp.minimum(ny, PL_H - PL_R)

    return jnp.stack([nx, ny], axis=-1), jnp.stack([vx, vy], axis=-1), (hit_g | did_land)


# ======================================================================================
# 1. nail_and_hammer_v2
# ======================================================================================
NH_PLAT = jnp.array(
    [
        [0.0, 6.0, 2.2],
        [14.0, 20.0, 2.2],
        [4.0, 9.5, 4.4],
        [11.0, 16.5, 6.2],
        [7.0, 13.0, 8.4],  # Summit gate deck
    ],
    dtype=F32,
)
NH_WALL_X = jnp.array([10.0, 10.0], dtype=F32)  # Center soft-wood pillar x=10
NH_SWITCHES = jnp.array([[6.5, 5.2], [13.5, 7.0], [10.0, 9.1]], dtype=F32)
NH_GATE = jnp.array([10.0, 9.2], dtype=F32)


@_pytree
class NailHammerState:
    step_count: jax.Array
    pos: jax.Array          # (2, 2)
    vel: jax.Array          # (2, 2)
    grounded: jax.Array     # (2,) bool
    nail_pos: jax.Array     # (2, 2) embedded iron nails
    nail_active: jax.Array  # (2,) bool
    nail_slot: jax.Array    # () int32 next nail slot
    switches: jax.Array     # (3,) bool smashed
    stages: jax.Array       # () int32
    score: jax.Array        # () float32


class NailAndHammerEnv(MultiAgentEnv[NailHammerState]):
    """Co-op asymmetric side-scroller: P0 throws perch nails, P1 smashes switches & vaults.

    Action ``Discrete(18)``: ``moveX(0,1=L,2=R) + 3*jump(0,1) + 6*tool(0=none,1=primary,2=secondary)``.
    """

    name = "nail_and_hammer_v2"

    def __init__(self, max_steps: int = PL_MAX_STEPS):
        self.max_steps = max_steps
        self.num_agents = 2
        self.agents = ["agent_0", "agent_1"]
        self.obs_dim = 26
        self.observation_spaces = {a: Box(-2.0, 2.0, (self.obs_dim,), F32) for a in self.agents}
        self.action_spaces = {a: Discrete(18) for a in self.agents}

    def _obs(self, s: NailHammerState) -> dict[str, jax.Array]:
        out = {}
        for i, a in enumerate(self.agents):
            o = 1 - i
            v = jnp.concatenate(
                [
                    jnp.array(
                        [
                            s.pos[i, 0] / PL_W,
                            s.pos[i, 1] / PL_H,
                            s.vel[i, 0] / 10.0,
                            s.vel[i, 1] / 15.0,
                            s.grounded[i].astype(F32),
                            s.pos[o, 0] / PL_W,
                            s.pos[o, 1] / PL_H,
                            s.nail_pos[0, 0] / PL_W,
                            s.nail_pos[0, 1] / PL_H,
                            s.nail_active[0].astype(F32),
                            s.nail_pos[1, 0] / PL_W,
                            s.nail_pos[1, 1] / PL_H,
                            s.nail_active[1].astype(F32),
                            float(i),
                        ],
                        dtype=F32,
                    ),
                    s.switches.astype(F32),
                    ((NH_SWITCHES - s.pos[i][None, :]) / jnp.array([PL_W, PL_H], F32)).reshape(-1),
                    jnp.array([s.stages / 5.0, s.step_count / float(self.max_steps), s.score / 200.0], dtype=F32),
                ]
            )
            out[a] = jnp.clip(v, -2.0, 2.0)
        return out

    @partial(jax.jit, static_argnums=(0,))
    def reset(self, key: jax.Array):
        del key
        s = NailHammerState(
            step_count=jnp.int32(0),
            pos=jnp.array([[3.0, PL_R], [16.5, PL_R]], dtype=F32),
            vel=jnp.zeros((2, 2), dtype=F32),
            grounded=jnp.ones((2,), dtype=jnp.bool_),
            nail_pos=jnp.array([[10.0, 3.3], [10.0, 5.4]], dtype=F32),
            nail_active=jnp.array([False, False], dtype=jnp.bool_),
            nail_slot=jnp.int32(0),
            switches=jnp.zeros((3,), dtype=jnp.bool_),
            stages=jnp.int32(0),
            score=jnp.float32(0.0),
        )
        return self._obs(s), s

    @partial(jax.jit, static_argnums=(0,))
    def step_env(self, key: jax.Array, state: NailHammerState, actions):
        del key
        a = jnp.clip(jnp.stack([actions["agent_0"], actions["agent_1"]]).astype(I32), 0, 17)
        mx_code = a % 3
        mx = jnp.where(mx_code == 2, 1.0, jnp.where(mx_code == 1, -1.0, 0.0))
        jump = ((a // 3) % 2) == 1
        tool = a // 6

        # P0 throws nail (tool==1) into central wood pillar at P0's elevation + 0.6, or recalls (tool==2)
        throw_nail = tool[0] == 1
        recall_nail = tool[0] == 2
        nail_y = jnp.clip(state.pos[0, 1] + 0.8, 2.5, 7.6)
        # Alternate sides of central pillar x=10 (left or right based on P0 side)
        nail_x = jnp.where(state.pos[0, 0] < 10.0, 9.8, 10.2)
        slot = state.nail_slot
        nail_pos = state.nail_pos.at[slot].set(
            jnp.where(throw_nail, jnp.array([nail_x, nail_y], F32), state.nail_pos[slot])
        )
        nail_active = state.nail_active.at[slot].set(jnp.where(throw_nail, True, state.nail_active[slot]))
        nail_active = jnp.where(recall_nail, jnp.zeros((2,), jnp.bool_), nail_active)
        nail_slot = jnp.where(throw_nail, (slot + 1) % 2, slot)

        # Combine static platforms + 2 active nail perches
        nail_plats = jnp.stack(
            [nail_pos[:, 0] - 1.35, nail_pos[:, 0] + 1.35, nail_pos[:, 1]], axis=-1
        )
        all_plats = jnp.concatenate([NH_PLAT, nail_plats], axis=0)
        all_act = jnp.concatenate([jnp.ones((NH_PLAT.shape[0],), jnp.bool_), nail_active], axis=0)

        # P1 hammer-vault boost when jumping near a nail
        d_nail_p1 = jnp.min(
            jnp.where(
                nail_active,
                jnp.sqrt(jnp.sum((state.pos[1][None, :] - nail_pos) ** 2, axis=-1)),
                99.0,
            )
        )
        p1_vault = (tool[1] == 1) & (d_nail_p1 < 2.2)
        jb = jnp.array([PL_JUMP, jnp.where(p1_vault, 13.4, PL_JUMP)], dtype=F32)
        pos, vel, grounded = _platform_step(state.pos, state.vel, mx, jump | p1_vault, all_plats, all_act, jb)

        # P1 hammer smash on switches (no exploitable reward for spamming nail throws)
        d_sw = jnp.sqrt(jnp.sum((pos[1][None, :] - NH_SWITCHES) ** 2, axis=-1))
        hit_sw = (tool[1] == 1) & (d_sw < 2.2) & (~state.switches)
        switches = state.switches | hit_sw
        rew = jnp.sum(hit_sw.astype(F32)) * 18.0

        # Stage clear when all 3 switches smashed and either hero reaches summit gate
        all_sw = jnp.all(switches)
        at_gate = all_sw & jnp.any(jnp.sqrt(jnp.sum((pos - NH_GATE[None, :]) ** 2, axis=-1)) < 2.0)
        rew = rew + jnp.where(at_gate, 45.0, 0.0)
        stages = state.stages + at_gate.astype(I32)
        # Reset hero positions & switches for next tower stage
        pos = jnp.where(at_gate, jnp.array([[3.0, PL_R], [16.5, PL_R]], F32), pos)
        vel = jnp.where(at_gate, jnp.zeros((2, 2), F32), vel)
        switches = jnp.where(at_gate, jnp.zeros((3,), jnp.bool_), switches)
        nail_active = jnp.where(at_gate, jnp.zeros((2,), jnp.bool_), nail_active)

        nxt = state.step_count + 1
        done = nxt >= self.max_steps
        score = state.score + rew
        ns = NailHammerState(
            step_count=nxt,
            pos=pos,
            vel=vel,
            grounded=grounded,
            nail_pos=nail_pos,
            nail_active=nail_active,
            nail_slot=nail_slot,
            switches=switches,
            stages=stages,
            score=score.astype(F32),
        )
        r = rew.astype(F32)
        return self._obs(ns), ns, {"agent_0": r, "agent_1": r}, _dones(done), {
            "score": score,
            "stages": stages,
        }


def _nh_heuristic(state: NailHammerState, agent_idx, key) -> jax.Array:
    del key
    idx = jnp.asarray(agent_idx, I32)
    me = state.pos[idx]
    # P0 climbs left ledge [0..6, y=2.2] -> mid-left [4..9.5, y=4.4] and embeds nails at y=3.3 and y=5.5
    want_n0 = ~state.nail_active[0]
    want_n1 = state.nail_active[0] & (~state.nail_active[1])
    tgt0 = jnp.where(
        me[1] < 2.5,
        jnp.array([3.8, 2.7]),
        jnp.where(want_n0, jnp.array([5.0, 2.7]), jnp.array([7.5, 4.9])),
    )
    # P1 climbs step-by-step using grounded elevation tiers so it never reverses mid-air off a ledge
    sw0_done, sw1_done, sw2_done = state.switches[0], state.switches[1], state.switches[2]
    on_tier0 = me[1] < 2.5
    on_tier1 = (me[1] >= 2.5) & (me[1] < 4.7)
    on_tier2 = (me[1] >= 4.7) & (me[1] < 6.5)
    tgt1 = jnp.where(
        on_tier0,
        jnp.array([3.8, 2.7]),
        jnp.where(
            on_tier1,
            jnp.array([5.5, 4.9]),
            jnp.where(
                ~sw0_done,
                NH_SWITCHES[0],
                jnp.where(
                    on_tier2,
                    jnp.where(~sw1_done, jnp.array([11.8, 6.7]), jnp.array([9.5, 8.9])),
                    jnp.where(~sw1_done, NH_SWITCHES[1], jnp.where(~sw2_done, NH_SWITCHES[2], NH_GATE)),
                ),
            ),
        ),
    )
    tgt = jnp.where(idx == 0, tgt0, tgt1)
    dx = tgt[0] - me[0]
    mx = jnp.where(dx > 0.35, 2, jnp.where(dx < -0.35, 1, 0))
    jump = (tgt[1] > me[1] + 0.35) & state.grounded[idx] & (jnp.abs(dx) < 1.8)
    near_sw = jnp.any((jnp.sqrt(jnp.sum((me[None, :] - NH_SWITCHES) ** 2, axis=-1)) < 2.3) & (~state.switches))
    tool0 = jnp.where((want_n0 & (me[1] > 2.5)) | (want_n1 & (me[1] > 4.6)), 1, 0)
    tool1 = jnp.where(near_sw | ((tgt[1] > me[1] + 1.0) & (jnp.abs(dx) < 2.6) & state.grounded[idx]), 1, 0)
    tool = jnp.where(idx == 0, tool0, tool1)
    return (mx + 3 * jump.astype(I32) + 6 * tool).astype(I32)


# ======================================================================================
# 2. sap_and_match_v2
# ======================================================================================
SM_PLAT = jnp.array(
    [
        [0.0, 8.0, 2.4],
        [12.0, 20.0, 2.4],
        [4.0, 16.0, 5.4],
        [7.0, 13.0, 8.2],
    ],
    dtype=F32,
)
SM_BRAMBLES = jnp.array([[6.5, 3.1], [13.5, 3.1], [10.0, 6.1]], dtype=F32)
SM_CORES = jnp.array([[6.5, 4.0], [13.5, 4.0], [10.0, 8.9]], dtype=F32)


@_pytree
class SapMatchState:
    step_count: jax.Array
    pos: jax.Array           # (2, 2)
    vel: jax.Array           # (2, 2)
    grounded: jax.Array      # (2,)
    sap_coated: jax.Array    # (3,) bool bramble coated in sap
    bramble_up: jax.Array    # (3,) bool bramble still blocking
    core_taken: jax.Array    # (3,) bool
    sap_pad: jax.Array       # (2,) bouncy sap trampoline position
    sap_pad_on: jax.Array    # () bool
    clears: jax.Array        # () int32
    score: jax.Array         # () float32


class SapAndMatchEnv(MultiAgentEnv[SapMatchState]):
    """Co-op asymmetric combo platformer: P0 sprays sap pads/coats brambles, P1 ignites & collects.

    Action ``Discrete(18)``: ``moveX(0,1=L,2=R) + 3*jump(0,1) + 6*tool(0=none,1=spray/spark,2=pad/dash)``.
    """

    name = "sap_and_match_v2"

    def __init__(self, max_steps: int = PL_MAX_STEPS):
        self.max_steps = max_steps
        self.num_agents = 2
        self.agents = ["agent_0", "agent_1"]
        self.obs_dim = 26
        self.observation_spaces = {a: Box(-2.0, 2.0, (self.obs_dim,), F32) for a in self.agents}
        self.action_spaces = {a: Discrete(18) for a in self.agents}

    def _obs(self, s: SapMatchState) -> dict[str, jax.Array]:
        out = {}
        for i, a in enumerate(self.agents):
            o = 1 - i
            v = jnp.concatenate(
                [
                    jnp.array(
                        [
                            s.pos[i, 0] / PL_W,
                            s.pos[i, 1] / PL_H,
                            s.vel[i, 0] / 10.0,
                            s.vel[i, 1] / 15.0,
                            s.grounded[i].astype(F32),
                            s.pos[o, 0] / PL_W,
                            s.pos[o, 1] / PL_H,
                            s.sap_pad[0] / PL_W,
                            s.sap_pad[1] / PL_H,
                            s.sap_pad_on.astype(F32),
                            float(i),
                        ],
                        dtype=F32,
                    ),
                    s.sap_coated.astype(F32),
                    s.bramble_up.astype(F32),
                    s.core_taken.astype(F32),
                    ((SM_CORES - s.pos[i][None, :]) / jnp.array([PL_W, PL_H], F32)).reshape(-1)[:5],
                    jnp.array([s.step_count / float(self.max_steps)], dtype=F32),
                ]
            )
            out[a] = jnp.clip(v, -2.0, 2.0)
        return out

    @partial(jax.jit, static_argnums=(0,))
    def reset(self, key: jax.Array):
        del key
        s = SapMatchState(
            step_count=jnp.int32(0),
            pos=jnp.array([[2.5, PL_R], [17.5, PL_R]], dtype=F32),
            vel=jnp.zeros((2, 2), dtype=F32),
            grounded=jnp.ones((2,), dtype=jnp.bool_),
            sap_coated=jnp.zeros((3,), dtype=jnp.bool_),
            bramble_up=jnp.ones((3,), dtype=jnp.bool_),
            core_taken=jnp.zeros((3,), dtype=jnp.bool_),
            sap_pad=jnp.array([10.0, PL_R], dtype=F32),
            sap_pad_on=jnp.bool_(False),
            clears=jnp.int32(0),
            score=jnp.float32(0.0),
        )
        return self._obs(s), s

    @partial(jax.jit, static_argnums=(0,))
    def step_env(self, key: jax.Array, state: SapMatchState, actions):
        del key
        a = jnp.clip(jnp.stack([actions["agent_0"], actions["agent_1"]]).astype(I32), 0, 17)
        mx = jnp.where((a % 3) == 2, 1.0, jnp.where((a % 3) == 1, -1.0, 0.0))
        jump = ((a // 3) % 2) == 1
        tool = a // 6

        pos, vel, grounded = _platform_step(
            state.pos, state.vel, mx, jump, SM_PLAT, jnp.ones((SM_PLAT.shape[0],), jnp.bool_)
        )

        # P0 sprays sap: tool==1 coats nearby bramble; tool==2 drops bouncy trampoline pad
        d_b0 = jnp.sqrt(jnp.sum((pos[0][None, :] - SM_BRAMBLES) ** 2, axis=-1))
        coat = (tool[0] == 1) & (d_b0 < 3.0) & state.bramble_up & (~state.sap_coated)
        sap_coated = state.sap_coated | coat
        drop_pad = tool[0] == 2
        sap_pad = jnp.where(drop_pad, pos[0], state.sap_pad)
        sap_pad_on = state.sap_pad_on | drop_pad

        # Trampoline bounce for both heroes
        on_pad = sap_pad_on & (jnp.sqrt(jnp.sum((pos - sap_pad[None, :]) ** 2, axis=-1)) < 1.3)
        vel = vel.at[:, 1].set(jnp.where(on_pad, 14.2, vel[:, 1]))

        # P1 fires ignition spark (tool==1) burning sap-coated brambles within range 4.0
        d_b1 = jnp.sqrt(jnp.sum((pos[1][None, :] - SM_BRAMBLES) ** 2, axis=-1))
        ignite = (tool[1] == 1) & (d_b1 < 4.0) & state.bramble_up & sap_coated
        bramble_up = state.bramble_up & (~ignite)

        # Collect unlocked sprout cores
        d_c = jnp.min(jnp.sqrt(jnp.sum((pos[:, None, :] - SM_CORES[None, :, :]) ** 2, axis=-1)), axis=0)
        take_c = (d_c < 1.35) & (~bramble_up) & (~state.core_taken)
        core_taken = state.core_taken | take_c

        rew = (
            jnp.sum(coat.astype(F32)) * 4.0
            + jnp.sum(ignite.astype(F32)) * 15.0
            + jnp.sum(take_c.astype(F32)) * 22.0
        )

        # Respawn wave when all 3 sprout cores gathered
        wave = jnp.all(core_taken)
        rew = rew + jnp.where(wave, 30.0, 0.0)
        clears = state.clears + wave.astype(I32)
        sap_coated = jnp.where(wave, jnp.zeros((3,), jnp.bool_), sap_coated)
        bramble_up = jnp.where(wave, jnp.ones((3,), jnp.bool_), bramble_up)
        core_taken = jnp.where(wave, jnp.zeros((3,), jnp.bool_), core_taken)

        nxt = state.step_count + 1
        done = nxt >= self.max_steps
        score = state.score + rew
        ns = SapMatchState(
            step_count=nxt,
            pos=pos,
            vel=vel,
            grounded=grounded,
            sap_coated=sap_coated,
            bramble_up=bramble_up,
            core_taken=core_taken,
            sap_pad=sap_pad,
            sap_pad_on=sap_pad_on,
            clears=clears,
            score=score.astype(F32),
        )
        r = rew.astype(F32)
        return self._obs(ns), ns, {"agent_0": r, "agent_1": r}, _dones(done), {
            "score": score,
            "clears": clears,
        }


def _sm_heuristic(state: SapMatchState, agent_idx, key) -> jax.Array:
    del key
    idx = jnp.asarray(agent_idx, I32)
    me = state.pos[idx]
    # P0 targets first uncoated live bramble, else unclaimed core
    u_br = state.bramble_up & (~state.sap_coated)
    b0_id = jnp.argmin(jnp.where(u_br, jnp.arange(3, dtype=F32), 99.0))
    c_id = jnp.argmin(jnp.where(~state.core_taken, jnp.arange(3, dtype=F32), 99.0))
    tgt0 = jnp.where(jnp.any(u_br), SM_BRAMBLES[b0_id], SM_CORES[c_id])

    # P1 targets first coated live bramble, else unlocked unclaimed core
    c_br = state.bramble_up & state.sap_coated
    b1_id = jnp.argmin(jnp.where(c_br, jnp.arange(3, dtype=F32), 99.0))
    tgt1 = jnp.where(jnp.any(c_br), SM_BRAMBLES[b1_id], SM_CORES[c_id])

    tgt = jnp.where(idx == 0, tgt0, tgt1)
    dx = tgt[0] - me[0]
    mx = jnp.where(dx > 0.35, 2, jnp.where(dx < -0.35, 1, 0))
    jump = (tgt[1] > me[1] + 0.5) & state.grounded[idx]
    d_tgt = jnp.sqrt(jnp.sum((me - tgt) ** 2))
    tool = jnp.where((idx == 0) & jnp.any(u_br) & (d_tgt < 2.9), 1,
                     jnp.where((idx == 1) & jnp.any(c_br) & (d_tgt < 3.8), 1, 0))
    return (mx + 3 * jump.astype(I32) + 6 * tool).astype(I32)


# ======================================================================================
# 3. polarity_twins_v2
# ======================================================================================
PT_PLAT = jnp.array(
    [
        [0.0, 6.5, 2.5],
        [13.5, 20.0, 2.5],
        [6.5, 13.5, 5.2],
        [2.0, 7.0, 7.6],
        [13.0, 18.0, 7.6],
    ],
    dtype=F32,
)
PT_STAR_SPAWNS = jnp.array(
    [[4.0, 3.5], [16.0, 3.5], [10.0, 6.2], [4.5, 8.6], [15.5, 8.6]], dtype=F32
)


@_pytree
class PolarityState:
    step_count: jax.Array
    pos: jax.Array        # (2, 2)
    vel: jax.Array        # (2, 2)
    grounded: jax.Array   # (2,)
    polarity: jax.Array   # (2,) int32 (0=North/Red, 1=South/Blue)
    fling_cd: jax.Array   # () int32
    star_pos: jax.Array   # (2,) active magnetic star
    star_idx: jax.Array   # () int32
    stars: jax.Array      # () int32
    score: jax.Array      # () float32


class PolarityTwinsEnv(MultiAgentEnv[PolarityState]):
    """Co-op magnetic platformer: toggle Attract/Repel to sling each other to high stars.

    Action ``Discrete(12)``: ``moveX(0,1=L,2=R) + 3*jump(0,1) + 6*polarity(0=North,1=South)``.
    """

    name = "polarity_twins_v2"

    def __init__(self, max_steps: int = PL_MAX_STEPS):
        self.max_steps = max_steps
        self.num_agents = 2
        self.agents = ["agent_0", "agent_1"]
        self.obs_dim = 18
        self.observation_spaces = {a: Box(-2.0, 2.0, (self.obs_dim,), F32) for a in self.agents}
        self.action_spaces = {a: Discrete(12) for a in self.agents}

    def _obs(self, s: PolarityState) -> dict[str, jax.Array]:
        out = {}
        for i, a in enumerate(self.agents):
            o = 1 - i
            v = jnp.array(
                [
                    s.pos[i, 0] / PL_W,
                    s.pos[i, 1] / PL_H,
                    s.vel[i, 0] / 12.0,
                    s.vel[i, 1] / 15.0,
                    s.grounded[i].astype(F32),
                    s.polarity[i].astype(F32),
                    s.pos[o, 0] / PL_W,
                    s.pos[o, 1] / PL_H,
                    s.polarity[o].astype(F32),
                    (s.pos[o, 0] - s.pos[i, 0]) / PL_W,
                    (s.pos[o, 1] - s.pos[i, 1]) / PL_H,
                    s.star_pos[0] / PL_W,
                    s.star_pos[1] / PL_H,
                    (s.star_pos[0] - s.pos[i, 0]) / PL_W,
                    (s.star_pos[1] - s.pos[i, 1]) / PL_H,
                    s.fling_cd / 20.0,
                    s.stars / 20.0,
                    s.step_count / float(self.max_steps),
                ],
                dtype=F32,
            )
            out[a] = jnp.clip(v, -2.0, 2.0)
        return out

    @partial(jax.jit, static_argnums=(0,))
    def reset(self, key: jax.Array):
        idx = jax.random.randint(key, (), 0, PT_STAR_SPAWNS.shape[0])
        s = PolarityState(
            step_count=jnp.int32(0),
            pos=jnp.array([[8.5, PL_R], [11.5, PL_R]], dtype=F32),
            vel=jnp.zeros((2, 2), dtype=F32),
            grounded=jnp.ones((2,), dtype=jnp.bool_),
            polarity=jnp.array([0, 1], dtype=I32),
            fling_cd=jnp.int32(0),
            star_pos=PT_STAR_SPAWNS[idx],
            star_idx=idx.astype(I32),
            stars=jnp.int32(0),
            score=jnp.float32(0.0),
        )
        return self._obs(s), s

    @partial(jax.jit, static_argnums=(0,))
    def step_env(self, key: jax.Array, state: PolarityState, actions):
        del key
        a = jnp.clip(jnp.stack([actions["agent_0"], actions["agent_1"]]).astype(I32), 0, 11)
        mx = jnp.where((a % 3) == 2, 1.0, jnp.where((a % 3) == 1, -1.0, 0.0))
        jump = ((a // 3) % 2) == 1
        pol = a // 6

        # Magnetic interaction between the two twins
        diff = state.pos[1] - state.pos[0]
        dist = jnp.sqrt(jnp.sum(diff * diff) + 1e-4)
        same_pol = pol[0] == pol[1]
        can_fling = same_pol & (dist < 2.8) & (state.fling_cd == 0)
        # Repel launches both upward + outward; attract pulls gently together
        u = diff / dist
        vel_in = state.vel
        attract_dv = jnp.where((~same_pol) & (dist < 6.5) & (dist > 1.0), 0.45 * u, 0.0)
        vel_in = vel_in.at[0].add(attract_dv).at[1].add(-attract_dv)
        vel_in = jnp.where(
            can_fling,
            vel_in + jnp.array([[-3.0 * u[0], 12.2], [3.0 * u[0], 12.2]], F32),
            vel_in,
        )
        fling_cd = jnp.where(can_fling, 18, jnp.maximum(state.fling_cd - 1, 0))

        pos, vel, grounded = _platform_step(
            state.pos, vel_in, mx, jump, PT_PLAT, jnp.ones((PT_PLAT.shape[0],), jnp.bool_)
        )

        # Collect active magnetic star
        d_star = jnp.min(jnp.sqrt(jnp.sum((pos - state.star_pos[None, :]) ** 2, axis=-1)))
        got = d_star < 1.35
        next_idx = jnp.where(got, (state.star_idx + 1) % PT_STAR_SPAWNS.shape[0], state.star_idx)
        star_pos = PT_STAR_SPAWNS[next_idx]
        stars = state.stars + got.astype(I32)
        rew = jnp.where(got, 20.0, 0.0) + jnp.where(can_fling, 1.0, 0.0)

        nxt = state.step_count + 1
        done = nxt >= self.max_steps
        score = state.score + rew
        ns = PolarityState(
            step_count=nxt,
            pos=pos,
            vel=vel,
            grounded=grounded,
            polarity=pol,
            fling_cd=fling_cd.astype(I32),
            star_pos=star_pos,
            star_idx=next_idx.astype(I32),
            stars=stars,
            score=score.astype(F32),
        )
        r = rew.astype(F32)
        return self._obs(ns), ns, {"agent_0": r, "agent_1": r}, _dones(done), {
            "score": score,
            "stars": stars,
        }


def _pt_heuristic(state: PolarityState, agent_idx, key) -> jax.Array:
    del key
    idx = jnp.asarray(agent_idx, I32)
    me = state.pos[idx]
    pa = state.pos[1 - idx]
    tgt = state.star_pos
    dx = tgt[0] - me[0]
    mx = jnp.where(dx > 0.35, 2, jnp.where(dx < -0.35, 1, 0))
    jump = (tgt[1] > me[1] + 0.5) & state.grounded[idx]
    dist_p = jnp.sqrt(jnp.sum((pa - me) ** 2))
    # Use REPEL (both 0) when near partner & star is high; else ATTRACT (0 vs 1)
    want_repel = (tgt[1] > me[1] + 1.8) & (dist_p < 2.6)
    pol = jnp.where(want_repel, 0, idx)
    return (mx + 3 * jump.astype(I32) + 6 * pol).astype(I32)


# ======================================================================================
# 4. fire_frost_temple_v2
# ======================================================================================
FF_PLAT = jnp.array(
    [
        [0.0, 7.0, 2.5],
        [13.0, 20.0, 2.5],
        [5.5, 14.5, 5.2],
        [1.5, 6.5, 7.6],
        [13.5, 18.5, 7.6],
    ],
    dtype=F32,
)
FF_POOL = jnp.array([7.0, 13.0, 2.5], dtype=F32)  # Water bridge Frost freezes for Ember
FF_ICEWALL = jnp.array([10.0, 5.9], dtype=F32)    # Ice barrier Ember melts for Frost
FF_RED_GEMS = jnp.array([[15.5, 3.3], [16.0, 8.4]], dtype=F32)
FF_BLUE_GEMS = jnp.array([[4.0, 3.3], [4.0, 8.4]], dtype=F32)


@_pytree
class FireFrostState:
    step_count: jax.Array
    pos: jax.Array         # (2, 2) P0=Ember, P1=Frost
    vel: jax.Array         # (2, 2)
    grounded: jax.Array    # (2,)
    bridge_frozen: jax.Array  # () bool
    wall_melted: jax.Array    # () bool
    red_taken: jax.Array      # (2,) bool
    blue_taken: jax.Array     # (2,) bool
    clears: jax.Array         # () int32
    score: jax.Array          # () float32


class FireFrostTempleEnv(MultiAgentEnv[FireFrostState]):
    """Co-op elemental platformer: Frost freezes water bridges, Ember melts ice barriers.

    Action ``Discrete(12)``: ``moveX(0,1=L,2=R) + 3*jump(0,1) + 6*cast(0,1)``.
    """

    name = "fire_frost_temple_v2"

    def __init__(self, max_steps: int = PL_MAX_STEPS):
        self.max_steps = max_steps
        self.num_agents = 2
        self.agents = ["agent_0", "agent_1"]
        self.obs_dim = 22
        self.observation_spaces = {a: Box(-2.0, 2.0, (self.obs_dim,), F32) for a in self.agents}
        self.action_spaces = {a: Discrete(12) for a in self.agents}

    def _obs(self, s: FireFrostState) -> dict[str, jax.Array]:
        out = {}
        for i, a in enumerate(self.agents):
            o = 1 - i
            v = jnp.concatenate(
                [
                    jnp.array(
                        [
                            s.pos[i, 0] / PL_W,
                            s.pos[i, 1] / PL_H,
                            s.vel[i, 0] / 10.0,
                            s.vel[i, 1] / 15.0,
                            s.grounded[i].astype(F32),
                            s.pos[o, 0] / PL_W,
                            s.pos[o, 1] / PL_H,
                            s.bridge_frozen.astype(F32),
                            s.wall_melted.astype(F32),
                            float(i),
                        ],
                        dtype=F32,
                    ),
                    s.red_taken.astype(F32),
                    s.blue_taken.astype(F32),
                    ((FF_RED_GEMS - s.pos[i][None, :]) / jnp.array([PL_W, PL_H], F32)).reshape(-1),
                    ((FF_BLUE_GEMS - s.pos[i][None, :]) / jnp.array([PL_W, PL_H], F32)).reshape(-1)[:3],
                    jnp.array([s.step_count / float(self.max_steps)], dtype=F32),
                ]
            )
            out[a] = jnp.clip(v, -2.0, 2.0)
        return out

    @partial(jax.jit, static_argnums=(0,))
    def reset(self, key: jax.Array):
        del key
        s = FireFrostState(
            step_count=jnp.int32(0),
            pos=jnp.array([[3.0, PL_R], [17.0, PL_R]], dtype=F32),
            vel=jnp.zeros((2, 2), dtype=F32),
            grounded=jnp.ones((2,), dtype=jnp.bool_),
            bridge_frozen=jnp.bool_(False),
            wall_melted=jnp.bool_(False),
            red_taken=jnp.zeros((2,), dtype=jnp.bool_),
            blue_taken=jnp.zeros((2,), dtype=jnp.bool_),
            clears=jnp.int32(0),
            score=jnp.float32(0.0),
        )
        return self._obs(s), s

    @partial(jax.jit, static_argnums=(0,))
    def step_env(self, key: jax.Array, state: FireFrostState, actions):
        del key
        a = jnp.clip(jnp.stack([actions["agent_0"], actions["agent_1"]]).astype(I32), 0, 11)
        mx = jnp.where((a % 3) == 2, 1.0, jnp.where((a % 3) == 1, -1.0, 0.0))
        jump = ((a // 3) % 2) == 1
        cast = (a // 6) == 1

        # Frost (P1) freezes water bridge; Ember (P0) melts ice wall
        do_freeze = cast[1] & (~state.bridge_frozen) & (jnp.abs(state.pos[1, 0] - 10.0) < 5.0)
        do_melt = cast[0] & (~state.wall_melted) & (jnp.sqrt(jnp.sum((state.pos[0] - FF_ICEWALL) ** 2)) < 4.5)
        bridge_frozen = state.bridge_frozen | do_freeze
        wall_melted = state.wall_melted | do_melt

        plats = jnp.concatenate([FF_PLAT, FF_POOL[None, :]], axis=0)
        act = jnp.concatenate([jnp.ones((FF_PLAT.shape[0],), jnp.bool_), bridge_frozen[None]], axis=0)
        pos, vel, grounded = _platform_step(state.pos, state.vel, mx, jump, plats, act)

        # Unmelted ice wall pushes Frost back on upper-mid deck
        hit_ice = (~wall_melted) & (jnp.abs(pos[1, 0] - FF_ICEWALL[0]) < 0.8) & (jnp.abs(pos[1, 1] - FF_ICEWALL[1]) < 1.2)
        pos = pos.at[1, 0].set(jnp.where(hit_ice, state.pos[1, 0], pos[1, 0]))

        # Collect elemental gems (P0 -> Red, P1 -> Blue)
        dr = jnp.sqrt(jnp.sum((pos[0][None, :] - FF_RED_GEMS) ** 2, axis=-1))
        db = jnp.sqrt(jnp.sum((pos[1][None, :] - FF_BLUE_GEMS) ** 2, axis=-1))
        got_r = (dr < 1.35) & (~state.red_taken)
        got_b = (db < 1.35) & (~state.blue_taken)
        red_taken = state.red_taken | got_r
        blue_taken = state.blue_taken | got_b

        rew = (
            jnp.where(do_freeze, 10.0, 0.0)
            + jnp.where(do_melt, 10.0, 0.0)
            + jnp.sum(got_r.astype(F32)) * 18.0
            + jnp.sum(got_b.astype(F32)) * 18.0
        )

        # Stage reset when all 4 gems collected
        wave = jnp.all(red_taken) & jnp.all(blue_taken)
        rew = rew + jnp.where(wave, 35.0, 0.0)
        clears = state.clears + wave.astype(I32)
        bridge_frozen = jnp.where(wave, False, bridge_frozen)
        wall_melted = jnp.where(wave, False, wall_melted)
        red_taken = jnp.where(wave, jnp.zeros((2,), jnp.bool_), red_taken)
        blue_taken = jnp.where(wave, jnp.zeros((2,), jnp.bool_), blue_taken)
        pos = jnp.where(wave, jnp.array([[3.0, PL_R], [17.0, PL_R]], F32), pos)

        nxt = state.step_count + 1
        done = nxt >= self.max_steps
        score = state.score + rew
        ns = FireFrostState(
            step_count=nxt,
            pos=pos,
            vel=vel,
            grounded=grounded,
            bridge_frozen=bridge_frozen,
            wall_melted=wall_melted,
            red_taken=red_taken,
            blue_taken=blue_taken,
            clears=clears,
            score=score.astype(F32),
        )
        r = rew.astype(F32)
        return self._obs(ns), ns, {"agent_0": r, "agent_1": r}, _dones(done), {
            "score": score,
            "clears": clears,
        }


def _ff_heuristic(state: FireFrostState, agent_idx, key) -> jax.Array:
    del key
    idx = jnp.asarray(agent_idx, I32)
    me = state.pos[idx]
    # P0 Ember: melt ice wall first, then collect Red gems
    r_id = jnp.argmin(jnp.where(~state.red_taken, jnp.arange(2, dtype=F32), 99.0))
    tgt0 = jnp.where(~state.wall_melted, FF_ICEWALL, FF_RED_GEMS[r_id])
    # P1 Frost: freeze bridge first, then collect Blue gems
    b_id = jnp.argmin(jnp.where(~state.blue_taken, jnp.arange(2, dtype=F32), 99.0))
    tgt1 = jnp.where(~state.bridge_frozen, jnp.array([11.5, 2.9], F32), FF_BLUE_GEMS[b_id])

    tgt = jnp.where(idx == 0, tgt0, tgt1)
    dx = tgt[0] - me[0]
    mx = jnp.where(dx > 0.35, 2, jnp.where(dx < -0.35, 1, 0))
    jump = (tgt[1] > me[1] + 0.5) & state.grounded[idx]
    cast = jnp.where(
        idx == 0,
        (~state.wall_melted) & (jnp.sqrt(jnp.sum((me - FF_ICEWALL) ** 2)) < 4.2),
        (~state.bridge_frozen) & (jnp.abs(me[0] - 10.0) < 4.8),
    )
    return (mx + 3 * jump.astype(I32) + 6 * cast.astype(I32)).astype(I32)


PACK_ENVS: dict[str, type[MultiAgentEnv]] = {
    "nail_and_hammer_v2": NailAndHammerEnv,
    "sap_and_match_v2": SapAndMatchEnv,
    "polarity_twins_v2": PolarityTwinsEnv,
    "fire_frost_temple_v2": FireFrostTempleEnv,
}

PACK_HEURISTICS: dict[str, Callable] = {
    "nail_and_hammer_v2": _nh_heuristic,
    "sap_and_match_v2": _sm_heuristic,
    "polarity_twins_v2": _pt_heuristic,
    "fire_frost_temple_v2": _ff_heuristic,
}
