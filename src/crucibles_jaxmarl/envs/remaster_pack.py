"""Crucibles v2 / Batch 1 — Legacy Remaster Pack (4 two-player pure-JAX environments).

Environments
============
* ``washwater_bistro_v2`` (Co-op 2.5D Kitchen): chop veggies, simmer soup, wash dirty
  plates at the sink so clean plates stay stocked, and serve dishes. ``Discrete(6)``.
* ``twin_lockway_v2`` (Co-op 2.5D Canal Locks): operate West/East lock gates and
  water-level sluices across North & South canal lanes to escort barges. ``Discrete(6)``.
* ``mist_ctf_v2`` (1v1 PvP Fog-of-War CTF): steal the rival flag through fog-of-war,
  tag carriers in melee, and launch reveal flares. ``Discrete(10)``.
* ``cavern_rescue_v2`` (Co-op 2.5D Subterranean Rescue): drill rubble walls, share
  oxygen tanks, and carry stranded miners back to the elevator. ``Discrete(8)``.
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

_DELTAS_5 = jnp.array(
    [[0, 0], [0, -1], [0, 1], [-1, 0], [1, 0]],
    dtype=I32,
)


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


def _step_toward(me: jax.Array, tgt: jax.Array) -> jax.Array:
    """Return cardinal move action (0..4) stepping from grid coord ``me`` to ``tgt``."""
    dx = tgt[0] - me[0]
    dy = tgt[1] - me[1]
    prefer_x = jnp.abs(dx) >= jnp.abs(dy)
    act_x = jnp.where(dx > 0, 4, jnp.where(dx < 0, 3, 0))
    act_y = jnp.where(dy > 0, 2, jnp.where(dy < 0, 1, 0))
    return jnp.where(prefer_x, act_x, act_y).astype(I32)


# ======================================================================================
# 1. washwater_bistro_v2 (Co-op Kitchen + Dishwashing Loop)
# ======================================================================================
WB_W, WB_H = 9, 7
WB_MAX_STEPS = 600
WB_COOK_TIME = 6

# Station coordinates (x, y)
WB_CRATE = jnp.array([1, 1], I32)
WB_CHOP = jnp.array([1, 5], I32)
WB_POT = jnp.array([4, 1], I32)
WB_RACK = jnp.array([7, 1], I32)
WB_SERVE = jnp.array([7, 5], I32)
WB_SINK = jnp.array([4, 5], I32)

# Held items: 0=none, 1=raw_veg, 2=chop_veg, 3=clean_plate, 4=plated_soup, 5=dirty_plate
WB_NONE = 0
WB_RAW = 1
WB_CHOPPED = 2
WB_PLATE = 3
WB_SOUP = 4
WB_DIRTY = 5


@_pytree
class BistroState:
    step_count: jax.Array
    pos: jax.Array           # (2, 2) int32
    held: jax.Array          # (2,) int32
    pot_state: jax.Array     # () int32: 0=empty, 1=cooking, 2=ready
    pot_timer: jax.Array     # () int32
    clean_plates: jax.Array  # () int32 (0..4)
    dirty_plates: jax.Array  # () int32 (0..4)
    served: jax.Array        # () int32
    washed: jax.Array        # () int32
    score: jax.Array         # () float32


class WashwaterBistroEnv(MultiAgentEnv[BistroState]):
    """Co-op 2.5D bistro with chop -> simmer -> plate -> serve -> wash loop.

    Action ``Discrete(6)``: 0=noop, 1=up, 2=down, 3=left, 4=right, 5=interact.
    """

    name = "washwater_bistro_v2"

    def __init__(self, max_steps: int = WB_MAX_STEPS):
        self.max_steps = max_steps
        self.num_agents = 2
        self.agents = ["agent_0", "agent_1"]
        self.obs_dim = 22
        self.observation_spaces = {
            a: Box(-2.0, 2.0, (self.obs_dim,), F32) for a in self.agents
        }
        self.action_spaces = {a: Discrete(6) for a in self.agents}

    def _obs(self, s: BistroState) -> dict[str, jax.Array]:
        out = {}
        for i, a in enumerate(self.agents):
            o = 1 - i
            v = jnp.array(
                [
                    s.pos[i, 0] / float(WB_W),
                    s.pos[i, 1] / float(WB_H),
                    s.pos[o, 0] / float(WB_W),
                    s.pos[o, 1] / float(WB_H),
                    s.held[i] / 5.0,
                    s.held[o] / 5.0,
                    s.pot_state / 2.0,
                    s.pot_timer / float(WB_COOK_TIME),
                    s.clean_plates / 4.0,
                    s.dirty_plates / 4.0,
                    (WB_CRATE[0] - s.pos[i, 0]) / float(WB_W),
                    (WB_CRATE[1] - s.pos[i, 1]) / float(WB_H),
                    (WB_CHOP[0] - s.pos[i, 0]) / float(WB_W),
                    (WB_CHOP[1] - s.pos[i, 1]) / float(WB_H),
                    (WB_POT[0] - s.pos[i, 0]) / float(WB_W),
                    (WB_POT[1] - s.pos[i, 1]) / float(WB_H),
                    (WB_RACK[0] - s.pos[i, 0]) / float(WB_W),
                    (WB_SERVE[0] - s.pos[i, 0]) / float(WB_W),
                    (WB_SINK[0] - s.pos[i, 0]) / float(WB_W),
                    (WB_SINK[1] - s.pos[i, 1]) / float(WB_H),
                    s.served / 20.0,
                    s.step_count / float(self.max_steps),
                ],
                dtype=F32,
            )
            out[a] = jnp.clip(v, -2.0, 2.0)
        return out

    @partial(jax.jit, static_argnums=(0,))
    def reset(self, key: jax.Array):
        del key
        s = BistroState(
            step_count=jnp.int32(0),
            pos=jnp.array([[2, 3], [6, 3]], dtype=I32),
            held=jnp.zeros((2,), dtype=I32),
            pot_state=jnp.int32(0),
            pot_timer=jnp.int32(0),
            clean_plates=jnp.int32(3),
            dirty_plates=jnp.int32(1),
            served=jnp.int32(0),
            washed=jnp.int32(0),
            score=jnp.float32(0.0),
        )
        return self._obs(s), s

    @partial(jax.jit, static_argnums=(0,))
    def step_env(self, key: jax.Array, state: BistroState, actions):
        del key
        a = jnp.clip(
            jnp.stack([actions["agent_0"], actions["agent_1"]]).astype(I32), 0, 5
        )
        move_idx = jnp.where(a < 5, a, 0)
        cand = state.pos + _DELTAS_5[move_idx]
        cand = jnp.clip(cand, jnp.array([1, 1], I32), jnp.array([WB_W - 2, WB_H - 2], I32))
        # Center island block at (4, 3)
        hit_island = (cand[:, 0] == 4) & (cand[:, 1] == 3)
        cand = jnp.where(hit_island[:, None], state.pos, cand)
        # Prevent overlap
        same_cell = jnp.all(cand[0] == cand[1])
        pos = jnp.where(same_cell, state.pos, cand)

        # Advance stove simmering
        cooking = state.pot_state == 1
        next_timer = jnp.where(cooking, jnp.maximum(state.pot_timer - 1, 0), state.pot_timer)
        pot_state = jnp.where(cooking & (next_timer == 0), 2, state.pot_state)
        pot_timer = next_timer

        held = state.held
        clean = state.clean_plates
        dirty = state.dirty_plates
        served = state.served
        washed = state.washed
        rew = jnp.float32(0.0)

        def _near(p, st):
            return (jnp.abs(p[0] - st[0]) + jnp.abs(p[1] - st[1])) <= 1

        # Process agent_0 then agent_1 interactions sequentially (pure jnp)
        for i in range(2):
            do_int = a[i] == 5
            p = pos[i]
            h = held[i]

            # 1) Grab raw veg at crate
            take_raw = do_int & (h == WB_NONE) & _near(p, WB_CRATE)
            h = jnp.where(take_raw, WB_RAW, h)

            # 2) Chop raw veg at chopping board
            do_chop = do_int & (h == WB_RAW) & _near(p, WB_CHOP)
            h = jnp.where(do_chop, WB_CHOPPED, h)
            rew = rew + jnp.where(do_chop, 1.5, 0.0)

            # 3) Load chopped veg into empty pot
            do_load = do_int & (h == WB_CHOPPED) & _near(p, WB_POT) & (pot_state == 0)
            h = jnp.where(do_load, WB_NONE, h)
            pot_state = jnp.where(do_load, 1, pot_state)
            pot_timer = jnp.where(do_load, WB_COOK_TIME, pot_timer)
            rew = rew + jnp.where(do_load, 2.5, 0.0)

            # 4) Take clean plate from rack
            take_plate = do_int & (h == WB_NONE) & _near(p, WB_RACK) & (clean > 0)
            h = jnp.where(take_plate, WB_PLATE, h)
            clean = jnp.where(take_plate, clean - 1, clean)

            # 5) Scoop ready soup onto clean plate
            do_scoop = do_int & (h == WB_PLATE) & _near(p, WB_POT) & (pot_state == 2)
            h = jnp.where(do_scoop, WB_SOUP, h)
            pot_state = jnp.where(do_scoop, 0, pot_state)
            rew = rew + jnp.where(do_scoop, 3.0, 0.0)

            # 6) Serve soup at serve counter
            do_serve = do_int & (h == WB_SOUP) & _near(p, WB_SERVE)
            h = jnp.where(do_serve, WB_NONE, h)
            dirty = jnp.where(do_serve, jnp.minimum(dirty + 1, 4), dirty)
            served = jnp.where(do_serve, served + 1, served)
            rew = rew + jnp.where(do_serve, 20.0, 0.0)

            # 7) Wash dirty plate directly at sink -> returns clean plate to rack
            do_wash = do_int & (h == WB_NONE) & _near(p, WB_SINK) & (dirty > 0) & (clean < 4)
            dirty = jnp.where(do_wash, dirty - 1, dirty)
            clean = jnp.where(do_wash, clean + 1, clean)
            washed = jnp.where(do_wash, washed + 1, washed)
            rew = rew + jnp.where(do_wash, 3.5, 0.0)

            held = held.at[i].set(h)

        nxt = state.step_count + 1
        done = nxt >= self.max_steps
        score = state.score + rew
        ns = BistroState(
            step_count=nxt,
            pos=pos,
            held=held,
            pot_state=pot_state.astype(I32),
            pot_timer=pot_timer.astype(I32),
            clean_plates=clean.astype(I32),
            dirty_plates=dirty.astype(I32),
            served=served.astype(I32),
            washed=washed.astype(I32),
            score=score.astype(F32),
        )
        r = rew.astype(F32)
        return self._obs(ns), ns, {"agent_0": r, "agent_1": r}, _dones(done), {
            "score": score,
            "served": served,
            "washed": washed,
        }


def _wb_heuristic(state: BistroState, agent_idx, key) -> jax.Array:
    del key
    idx = jnp.asarray(agent_idx, I32)
    me = state.pos[idx]
    h = state.held[idx]
    # Role split: P0 prioritizes cooking & plating; P1 prioritizes dishwashing & serving
    need_wash = (idx == 1) & (h == WB_NONE) & (state.dirty_plates > 0) & (state.clean_plates < 3)
    want_plate = (h == WB_NONE) & (state.pot_state >= 1) & (state.clean_plates > 0) & (
        (idx == 1) | (state.pot_state == 2)
    )
    tgt = jnp.where(
        h == WB_SOUP,
        WB_SERVE,
        jnp.where(
            h == WB_PLATE,
            WB_POT,
            jnp.where(
                h == WB_CHOPPED,
                WB_POT,
                jnp.where(
                    h == WB_RAW,
                    WB_CHOP,
                    jnp.where(need_wash, WB_SINK, jnp.where(want_plate, WB_RACK, WB_CRATE)),
                ),
            ),
        ),
    )
    dist = jnp.abs(me[0] - tgt[0]) + jnp.abs(me[1] - tgt[1])
    # Wait near pot if holding plate and soup is still cooking
    wait_cook = (h == WB_PLATE) & (state.pot_state == 1) & (dist <= 1)
    # Detour around center island (4,3) horizontally so vertical traversal never oscillates
    raw_move = _step_toward(me, tgt)
    cand = me + _DELTAS_5[raw_move]
    hit_mid = (cand[0] == 4) & (cand[1] == 3)
    move = jnp.where(hit_mid, jnp.where(tgt[0] >= 4, 4, 3), raw_move)
    return jnp.where(dist <= 1, jnp.where(wait_cook, 0, 5), move).astype(I32)


# ======================================================================================
# 2. twin_lockway_v2 (Co-op 2.5D Canal Lockkeepers)
# ======================================================================================
TL_W, TL_H = 11, 7
TL_MAX_STEPS = 600

# Two canal lanes: lane 0 (North, y=1, boat goes East 0->10, West=LOW 0, East=HIGH 1)
#                  lane 1 (South, y=5, boat goes West 10->0, East=HIGH 1, West=LOW 0)
# Control consoles: lane 0 at y=2, x in {2=WestGate, 5=Sluice, 8=EastGate}
#                   lane 1 at y=4, x in {2=WestGate, 5=Sluice, 8=EastGate}


@_pytree
class LockwayState:
    step_count: jax.Array
    pos: jax.Array         # (2, 2) int32
    boat_x: jax.Array      # (2,) float32 in [0, 10]
    west_open: jax.Array   # (2,) bool
    east_open: jax.Array   # (2,) bool
    water_hi: jax.Array    # (2,) bool (False=low/west, True=high/east)
    entered: jax.Array     # (2,) bool (scored entry bonus this trip)
    passed: jax.Array      # () int32
    score: jax.Array       # () float32


class TwinLockwayEnv(MultiAgentEnv[LockwayState]):
    """Co-op 2.5D canal lock control: equalize water levels and cycle gates for barges.

    Action ``Discrete(6)``: 0=noop, 1=up, 2=down, 3=left, 4=right, 5=toggle lever.
    """

    name = "twin_lockway_v2"

    def __init__(self, max_steps: int = TL_MAX_STEPS):
        self.max_steps = max_steps
        self.num_agents = 2
        self.agents = ["agent_0", "agent_1"]
        self.obs_dim = 20
        self.observation_spaces = {
            a: Box(-2.0, 2.0, (self.obs_dim,), F32) for a in self.agents
        }
        self.action_spaces = {a: Discrete(6) for a in self.agents}

    def _obs(self, s: LockwayState) -> dict[str, jax.Array]:
        out = {}
        for i, a in enumerate(self.agents):
            o = 1 - i
            v = jnp.array(
                [
                    s.pos[i, 0] / float(TL_W),
                    s.pos[i, 1] / float(TL_H),
                    s.pos[o, 0] / float(TL_W),
                    s.pos[o, 1] / float(TL_H),
                    s.boat_x[0] / 10.0,
                    s.boat_x[1] / 10.0,
                    s.west_open[0].astype(F32),
                    s.east_open[0].astype(F32),
                    s.water_hi[0].astype(F32),
                    s.west_open[1].astype(F32),
                    s.east_open[1].astype(F32),
                    s.water_hi[1].astype(F32),
                    s.entered[0].astype(F32),
                    s.entered[1].astype(F32),
                    (s.boat_x[i] - s.pos[i, 0]) / 10.0,
                    (2.0 - s.pos[i, 0]) / 10.0,
                    (5.0 - s.pos[i, 0]) / 10.0,
                    (8.0 - s.pos[i, 0]) / 10.0,
                    s.passed / 15.0,
                    s.step_count / float(self.max_steps),
                ],
                dtype=F32,
            )
            out[a] = jnp.clip(v, -2.0, 2.0)
        return out

    @partial(jax.jit, static_argnums=(0,))
    def reset(self, key: jax.Array):
        del key
        s = LockwayState(
            step_count=jnp.int32(0),
            pos=jnp.array([[2, 2], [8, 4]], dtype=I32),
            boat_x=jnp.array([0.8, 9.2], dtype=F32),
            west_open=jnp.array([False, False], dtype=jnp.bool_),
            east_open=jnp.array([False, False], dtype=jnp.bool_),
            water_hi=jnp.array([False, True], dtype=jnp.bool_),
            entered=jnp.array([False, False], dtype=jnp.bool_),
            passed=jnp.int32(0),
            score=jnp.float32(0.0),
        )
        return self._obs(s), s

    @partial(jax.jit, static_argnums=(0,))
    def step_env(self, key: jax.Array, state: LockwayState, actions):
        del key
        a = jnp.clip(
            jnp.stack([actions["agent_0"], actions["agent_1"]]).astype(I32), 0, 5
        )
        mv = jnp.where(a < 5, a, 0)
        cand = state.pos + _DELTAS_5[mv]
        cand = jnp.clip(cand, jnp.array([1, 2], I32), jnp.array([9, 4], I32))
        # Row 3 is cross-bridge only at x in {1, 5, 9}
        on_mid = (cand[:, 1] == 3) & ~((cand[:, 0] == 1) | (cand[:, 0] == 5) | (cand[:, 0] == 9))
        pos = jnp.where(on_mid[:, None], state.pos, cand)

        west_open = state.west_open
        east_open = state.east_open
        water_hi = state.water_hi
        rew = jnp.float32(0.0)

        for i in range(2):
            act_i = a[i] == 5
            px, py = pos[i, 0], pos[i, 1]
            for lane, row in ((0, 2), (1, 4)):
                on_row = act_i & (py == row)
                # West gate lever at x=2 (opens only if water is LOW)
                at_w = on_row & (jnp.abs(px - 2) <= 1)
                can_w = ~water_hi[lane]
                new_w = jnp.where(west_open[lane], False, can_w)
                west_open = west_open.at[lane].set(jnp.where(at_w, new_w, west_open[lane]))

                # Sluice valve at x=5 (closes gates & flips water level)
                at_s = on_row & (jnp.abs(px - 5) <= 1)
                west_open = west_open.at[lane].set(jnp.where(at_s, False, west_open[lane]))
                east_open = east_open.at[lane].set(jnp.where(at_s, False, east_open[lane]))
                water_hi = water_hi.at[lane].set(jnp.where(at_s, ~water_hi[lane], water_hi[lane]))

                # East gate lever at x=8 (opens only if water is HIGH)
                at_e = on_row & (jnp.abs(px - 8) <= 1)
                can_e = water_hi[lane]
                new_e = jnp.where(east_open[lane], False, can_e)
                east_open = east_open.at[lane].set(jnp.where(at_e, new_e, east_open[lane]))

        # Advance boats: Lane 0 moves East (+0.35), Lane 1 moves West (-0.35)
        bx0 = state.boat_x[0]
        # Blocked at west gate (x=3.0) if closed; blocked at east gate (x=7.0) if closed
        nxt0 = bx0 + 0.38
        blk0_w = (bx0 < 3.0) & (nxt0 >= 2.8) & (~west_open[0])
        blk0_e = (bx0 < 7.0) & (nxt0 >= 6.8) & (~east_open[0])
        bx0_new = jnp.where(blk0_w, jnp.minimum(bx0, 2.7), jnp.where(blk0_e, jnp.minimum(bx0, 6.7), nxt0))

        bx1 = state.boat_x[1]
        nxt1 = bx1 - 0.38
        blk1_e = (bx1 > 7.0) & (nxt1 <= 7.2) & (~east_open[1])
        blk1_w = (bx1 > 3.0) & (nxt1 <= 3.2) & (~west_open[1])
        bx1_new = jnp.where(blk1_e, jnp.maximum(bx1, 7.3), jnp.where(blk1_w, jnp.maximum(bx1, 3.3), nxt1))

        in_lock0 = (bx0_new >= 3.6) & (bx0_new <= 6.4) & (~state.entered[0])
        in_lock1 = (bx1_new >= 3.6) & (bx1_new <= 6.4) & (~state.entered[1])
        done0 = bx0_new >= 9.8
        done1 = bx1_new <= 0.2

        rew = rew + jnp.where(in_lock0, 5.0, 0.0) + jnp.where(in_lock1, 5.0, 0.0)
        rew = rew + jnp.where(done0, 25.0, 0.0) + jnp.where(done1, 25.0, 0.0)
        passed = state.passed + done0.astype(I32) + done1.astype(I32)

        entered = jnp.stack([
            jnp.where(done0, False, state.entered[0] | in_lock0),
            jnp.where(done1, False, state.entered[1] | in_lock1),
        ])
        boat_x = jnp.stack([
            jnp.where(done0, 0.4, bx0_new),
            jnp.where(done1, 9.6, bx1_new),
        ]).astype(F32)

        nxt = state.step_count + 1
        done = nxt >= self.max_steps
        score = state.score + rew
        ns = LockwayState(
            step_count=nxt,
            pos=pos,
            boat_x=boat_x,
            west_open=west_open,
            east_open=east_open,
            water_hi=water_hi,
            entered=entered,
            passed=passed,
            score=score.astype(F32),
        )
        r = rew.astype(F32)
        return self._obs(ns), ns, {"agent_0": r, "agent_1": r}, _dones(done), {
            "score": score,
            "passed": passed,
        }


def _tl_heuristic(state: LockwayState, agent_idx, key) -> jax.Array:
    del key
    idx = jnp.asarray(agent_idx, I32)
    me = state.pos[idx]
    row = jnp.where(idx == 0, 2, 4)
    bx = state.boat_x[idx]
    w_open = state.west_open[idx]
    e_open = state.east_open[idx]
    hi = state.water_hi[idx]

    # Lane 0 (Eastbound): before lock (bx < 3.6) -> need LOW water & west_open;
    #   in lock (3.6 <= bx <= 6.8) -> need HIGH water & east_open
    want_x0 = jnp.where(
        bx < 3.6,
        jnp.where(hi, 5, jnp.where(~w_open, 2, 5)),
        jnp.where(bx < 7.0, jnp.where(~hi, 5, jnp.where(~e_open, 8, 5)), 5),
    )
    need_act0 = jnp.where(
        bx < 3.6,
        hi | (~w_open),
        (bx < 7.0) & ((~hi) | (~e_open)),
    )

    # Lane 1 (Westbound): before lock (bx > 6.4) -> need HIGH water & east_open;
    #   in lock (3.2 <= bx <= 6.4) -> need LOW water & west_open
    want_x1 = jnp.where(
        bx > 6.4,
        jnp.where(~hi, 5, jnp.where(~e_open, 8, 5)),
        jnp.where(bx > 3.0, jnp.where(hi, 5, jnp.where(~w_open, 2, 5)), 5),
    )
    need_act1 = jnp.where(
        bx > 6.4,
        (~hi) | (~e_open),
        (bx > 3.0) & (hi | (~w_open)),
    )

    tx = jnp.where(idx == 0, want_x0, want_x1)
    need_act = jnp.where(idx == 0, need_act0, need_act1)
    tgt = jnp.stack([tx, row]).astype(I32)
    at_console = (me[1] == row) & (jnp.abs(me[0] - tx) == 0)
    return jnp.where(at_console, jnp.where(need_act, 5, 0), _step_toward(me, tgt)).astype(I32)


# ======================================================================================
# 3. mist_ctf_v2 (1v1 PvP Fog-of-War Capture the Flag)
# ======================================================================================
CTF_W, CTF_H = 13, 9
CTF_MAX_STEPS = 600
CTF_HOME = jnp.array([[1.5, 4.5], [11.5, 4.5]], dtype=F32)
CTF_FOG_R = 4.2
CTF_FLARE_DUR = 22
CTF_FLARE_CD = 45
CTF_PILLARS = jnp.array([[4.5, 2.5], [4.5, 6.5], [8.5, 2.5], [8.5, 6.5], [6.5, 4.5]], dtype=F32)


@_pytree
class MistCTFState:
    step_count: jax.Array
    pos: jax.Array         # (2, 2) float32
    flag_pos: jax.Array    # (2, 2) float32 (flag 0 belongs to P0, flag 1 to P1)
    carrier: jax.Array     # (2,) int32: carrier[f] = -1 home/ground, 0=P0, 1=P1
    stun: jax.Array        # (2,) int32
    flare_t: jax.Array     # (2,) int32
    flare_cd: jax.Array    # (2,) int32
    captures: jax.Array    # (2,) int32
    tags: jax.Array        # (2,) int32
    score: jax.Array       # (2,) float32


class MistCTFEnv(MultiAgentEnv[MistCTFState]):
    """1v1 PvP Fog-of-War Capture the Flag with melee tagging & reveal flares.

    Action ``Discrete(10)``: ``move (0..4) + 5 * ability (0=none, 1=tag/flare)``.
    """

    name = "mist_ctf_v2"

    def __init__(self, max_steps: int = CTF_MAX_STEPS):
        self.max_steps = max_steps
        self.num_agents = 2
        self.agents = ["agent_0", "agent_1"]
        self.obs_dim = 20
        self.observation_spaces = {
            a: Box(-2.0, 2.0, (self.obs_dim,), F32) for a in self.agents
        }
        self.action_spaces = {a: Discrete(10) for a in self.agents}

    def _obs(self, s: MistCTFState) -> dict[str, jax.Array]:
        out = {}
        for i, a in enumerate(self.agents):
            o = 1 - i
            dist = jnp.sqrt(jnp.sum((s.pos[o] - s.pos[i]) ** 2) + 1e-6)
            vis = (dist <= CTF_FOG_R) | (s.flare_t[i] > 0) | (s.carrier[i] == o)
            en_rel = jnp.where(vis, (s.pos[o] - s.pos[i]) / jnp.array([CTF_W, CTF_H], F32), 0.0)
            v = jnp.array(
                [
                    s.pos[i, 0] / CTF_W,
                    s.pos[i, 1] / CTF_H,
                    en_rel[0],
                    en_rel[1],
                    vis.astype(F32),
                    (s.flag_pos[o, 0] - s.pos[i, 0]) / CTF_W,
                    (s.flag_pos[o, 1] - s.pos[i, 1]) / CTF_H,
                    (s.flag_pos[i, 0] - s.pos[i, 0]) / CTF_W,
                    (s.flag_pos[i, 1] - s.pos[i, 1]) / CTF_H,
                    (CTF_HOME[i, 0] - s.pos[i, 0]) / CTF_W,
                    (CTF_HOME[i, 1] - s.pos[i, 1]) / CTF_H,
                    (s.carrier[o] == i).astype(F32),
                    (s.carrier[i] == o).astype(F32),
                    s.stun[i] / 12.0,
                    s.flare_t[i] / float(CTF_FLARE_DUR),
                    s.flare_cd[i] / float(CTF_FLARE_CD),
                    s.captures[i] / 5.0,
                    s.captures[o] / 5.0,
                    float(i),
                    s.step_count / float(self.max_steps),
                ],
                dtype=F32,
            )
            out[a] = jnp.clip(v, -2.0, 2.0)
        return out

    @partial(jax.jit, static_argnums=(0,))
    def reset(self, key: jax.Array):
        jitter = jax.random.uniform(key, (2, 2), minval=-0.2, maxval=0.2)
        s = MistCTFState(
            step_count=jnp.int32(0),
            pos=(CTF_HOME + jitter).astype(F32),
            flag_pos=CTF_HOME.astype(F32),
            carrier=jnp.array([-1, -1], dtype=I32),
            stun=jnp.zeros((2,), dtype=I32),
            flare_t=jnp.zeros((2,), dtype=I32),
            flare_cd=jnp.zeros((2,), dtype=I32),
            captures=jnp.zeros((2,), dtype=I32),
            tags=jnp.zeros((2,), dtype=I32),
            score=jnp.zeros((2,), dtype=F32),
        )
        return self._obs(s), s

    @partial(jax.jit, static_argnums=(0,))
    def step_env(self, key: jax.Array, state: MistCTFState, actions):
        del key
        a = jnp.clip(
            jnp.stack([actions["agent_0"], actions["agent_1"]]).astype(I32), 0, 9
        )
        mv = a % 5
        ab = (a // 5) == 1

        # Movement (slightly slower while carrying flag, frozen while stunned)
        carrying = jnp.stack([state.carrier[1] == 0, state.carrier[0] == 1])
        spd = jnp.where(state.stun > 0, 0.0, jnp.where(carrying, 0.44, 0.54))
        delta = _DELTAS_5[mv].astype(F32) * spd[:, None]
        cand = jnp.clip(state.pos + delta, jnp.array([0.5, 0.5], F32), jnp.array([CTF_W - 0.5, CTF_H - 0.5], F32))
        # Pillar collision pushout
        d_pil = jnp.sqrt(jnp.sum((cand[:, None, :] - CTF_PILLARS[None, :, :]) ** 2, axis=-1))
        hit_pil = jnp.any(d_pil < 0.72, axis=1)
        pos = jnp.where(hit_pil[:, None], state.pos, cand)

        # Tagging vs Flare
        dist_ab = jnp.sqrt(jnp.sum((pos[0] - pos[1]) ** 2) + 1e-6)
        in_tag = dist_ab < 1.5
        tag_hit = ab & (state.stun == 0) & in_tag
        do_flare = ab & (state.stun == 0) & (~in_tag) & (state.flare_cd == 0)

        stun = jnp.maximum(state.stun - 1, 0)
        stun = jnp.where(tag_hit[::-1], 12, stun)
        flare_t = jnp.where(do_flare, CTF_FLARE_DUR, jnp.maximum(state.flare_t - 1, 0))
        flare_cd = jnp.where(do_flare, CTF_FLARE_CD, jnp.maximum(state.flare_cd - 1, 0))

        # Flag pickup / drop on tag
        carrier = state.carrier
        flag_pos = state.flag_pos
        # If player 0 tagged player 1, player 1 drops flag 0
        drop0 = tag_hit[0] & (carrier[0] == 1)
        drop1 = tag_hit[1] & (carrier[1] == 0)
        carrier = jnp.stack([
            jnp.where(drop0, -1, carrier[0]),
            jnp.where(drop1, -1, carrier[1]),
        ])
        flag_pos = jnp.stack([
            jnp.where(drop0, CTF_HOME[0], flag_pos[0]),
            jnp.where(drop1, CTF_HOME[1], flag_pos[1]),
        ])

        # Steal enemy flag
        steal0 = (carrier[1] == -1) & (stun[0] == 0) & (jnp.sqrt(jnp.sum((pos[0] - flag_pos[1]) ** 2)) < 0.95)
        steal1 = (carrier[0] == -1) & (stun[1] == 0) & (jnp.sqrt(jnp.sum((pos[1] - flag_pos[0]) ** 2)) < 0.95)
        carrier = jnp.stack([
            jnp.where(steal1, 1, carrier[0]),
            jnp.where(steal0, 0, carrier[1]),
        ])
        flag_pos = jnp.stack([
            jnp.where(carrier[0] == 1, pos[1], flag_pos[0]),
            jnp.where(carrier[1] == 0, pos[0], flag_pos[1]),
        ])

        # Capture at home base
        cap0 = (carrier[1] == 0) & (jnp.sqrt(jnp.sum((pos[0] - CTF_HOME[0]) ** 2)) < 1.1)
        cap1 = (carrier[0] == 1) & (jnp.sqrt(jnp.sum((pos[1] - CTF_HOME[1]) ** 2)) < 1.1)
        carrier = jnp.stack([
            jnp.where(cap1, -1, carrier[0]),
            jnp.where(cap0, -1, carrier[1]),
        ])
        flag_pos = jnp.stack([
            jnp.where(cap1, CTF_HOME[0], flag_pos[0]),
            jnp.where(cap0, CTF_HOME[1], flag_pos[1]),
        ])

        captures = state.captures + jnp.stack([cap0, cap1]).astype(I32)
        tags = state.tags + tag_hit.astype(I32)
        d0 = (
            jnp.where(cap0, 25.0, 0.0)
            + jnp.where(steal0, 3.0, 0.0)
            + jnp.where(tag_hit[0], 4.0, 0.0)
        )
        d1 = (
            jnp.where(cap1, 25.0, 0.0)
            + jnp.where(steal1, 3.0, 0.0)
            + jnp.where(tag_hit[1], 4.0, 0.0)
        )
        r0 = (d0 - d1).astype(F32)
        score = state.score + jnp.stack([d0, d1]).astype(F32)
        nxt = state.step_count + 1
        done = (nxt >= self.max_steps) | (jnp.max(captures) >= 4)
        ns = MistCTFState(
            step_count=nxt,
            pos=pos,
            flag_pos=flag_pos,
            carrier=carrier.astype(I32),
            stun=stun.astype(I32),
            flare_t=flare_t.astype(I32),
            flare_cd=flare_cd.astype(I32),
            captures=captures,
            tags=tags,
            score=score,
        )
        return self._obs(ns), ns, {"agent_0": r0, "agent_1": -r0}, _dones(done), {
            "score_0": score[0],
            "score_1": score[1],
            "captures_0": captures[0],
            "captures_1": captures[1],
        }


def _ctf_heuristic(state: MistCTFState, agent_idx, key) -> jax.Array:
    del key
    idx = jnp.asarray(agent_idx, I32)
    oth = 1 - idx
    me = state.pos[idx]
    en = state.pos[oth]
    has_flag = state.carrier[oth] == idx
    en_has_mine = state.carrier[idx] == oth
    tgt = jnp.where(has_flag, CTF_HOME[idx], jnp.where(en_has_mine, en, state.flag_pos[oth]))
    # Route cleanly along upper/lower corridor (y=1.2) past center pillars so carrier never stalls on rocks
    mid_x = (me[0] > 3.2) & (me[0] < 9.8)
    need_corridor = mid_x & (jnp.abs(me[1] - 4.5) < 3.0) & (jnp.abs(tgt[0] - me[0]) > 2.0)
    wp = jnp.where(need_corridor, jnp.array([tgt[0], 1.2], F32), tgt)
    dx = wp[0] - me[0]
    dy = wp[1] - me[1]
    prefer_x = jnp.abs(dx) >= jnp.abs(dy)
    act_x = jnp.where(dx > 0.25, 4, jnp.where(dx < -0.25, 3, 0))
    act_y = jnp.where(dy > 0.25, 2, jnp.where(dy < -0.25, 1, 0))
    mv = jnp.where(prefer_x, act_x, act_y)
    # Dodge pillar right ahead
    cand = me + _DELTAS_5[mv].astype(F32) * 0.55
    hit_p = jnp.any(jnp.sqrt(jnp.sum((cand[None, :] - CTF_PILLARS) ** 2, axis=-1)) < 0.85)
    alt = jnp.where(prefer_x, jnp.where(me[1] > 4.5, 2, 1), jnp.where(dx >= 0, 4, 3))
    mv = jnp.where(hit_p, alt, mv)
    dist_en = jnp.sqrt(jnp.sum((en - me) ** 2))
    ab = (dist_en < 1.45) | ((state.flare_cd[idx] == 0) & (dist_en > CTF_FOG_R))
    return (mv + 5 * ab.astype(I32)).astype(I32)


# ======================================================================================
# 4. cavern_rescue_v2 (Co-op 2.5D Oxygen Sharing & Miner Extraction)
# ======================================================================================
CR_W, CR_H = 11, 9
CR_MAX_STEPS = 600
CR_ELEV = jnp.array([1, 4], I32)
CR_MINER_HOME = jnp.array([[6, 2], [9, 2], [6, 6], [9, 6]], dtype=I32)
CR_RUBBLE_POS = jnp.array([[4, 2], [4, 6], [7, 4]], dtype=I32)


@_pytree
class CavernState:
    step_count: jax.Array
    pos: jax.Array         # (2, 2) int32
    o2: jax.Array          # (2,) float32 in [0, 100]
    carrying: jax.Array    # (2,) int32: -1 or miner idx 0..3
    miner_pos: jax.Array   # (4, 2) int32
    miner_saved: jax.Array # (4,) bool
    rubble_hp: jax.Array   # (3,) int32
    rescued: jax.Array     # () int32
    score: jax.Array       # () float32


class CavernRescueEnv(MultiAgentEnv[CavernState]):
    """Co-op 2.5D subterranean rescue: drill rubble, share O2, carry miners to elevator.

    Action ``Discrete(8)``: 0=noop, 1=U, 2=D, 3=L, 4=R, 5=drill/pickup, 6=share O2, 7=sprint-right/up.
    """

    name = "cavern_rescue_v2"

    def __init__(self, max_steps: int = CR_MAX_STEPS):
        self.max_steps = max_steps
        self.num_agents = 2
        self.agents = ["agent_0", "agent_1"]
        self.obs_dim = 26
        self.observation_spaces = {
            a: Box(-2.0, 2.0, (self.obs_dim,), F32) for a in self.agents
        }
        self.action_spaces = {a: Discrete(8) for a in self.agents}

    def _obs(self, s: CavernState) -> dict[str, jax.Array]:
        out = {}
        for i, a in enumerate(self.agents):
            o = 1 - i
            mrel = ((s.miner_pos - s.pos[i][None, :]) / jnp.array([CR_W, CR_H], F32)).reshape(-1)
            v = jnp.concatenate(
                [
                    jnp.array(
                        [
                            s.pos[i, 0] / float(CR_W),
                            s.pos[i, 1] / float(CR_H),
                            s.pos[o, 0] / float(CR_W),
                            s.pos[o, 1] / float(CR_H),
                            s.o2[i] / 100.0,
                            s.o2[o] / 100.0,
                            (s.carrying[i] >= 0).astype(F32),
                            (s.carrying[o] >= 0).astype(F32),
                            (CR_ELEV[0] - s.pos[i, 0]) / float(CR_W),
                            (CR_ELEV[1] - s.pos[i, 1]) / float(CR_H),
                        ],
                        dtype=F32,
                    ),
                    mrel,
                    s.miner_saved.astype(F32),
                    s.rubble_hp.astype(F32) / 3.0,
                    jnp.array([s.step_count / float(self.max_steps)], dtype=F32),
                ]
            )
            out[a] = jnp.clip(v, -2.0, 2.0)
        return out

    @partial(jax.jit, static_argnums=(0,))
    def reset(self, key: jax.Array):
        del key
        s = CavernState(
            step_count=jnp.int32(0),
            pos=jnp.array([[1, 3], [1, 5]], dtype=I32),
            o2=jnp.array([100.0, 100.0], dtype=F32),
            carrying=jnp.array([-1, -1], dtype=I32),
            miner_pos=CR_MINER_HOME,
            miner_saved=jnp.zeros((4,), dtype=jnp.bool_),
            rubble_hp=jnp.array([2, 2, 2], dtype=I32),
            rescued=jnp.int32(0),
            score=jnp.float32(0.0),
        )
        return self._obs(s), s

    @partial(jax.jit, static_argnums=(0,))
    def step_env(self, key: jax.Array, state: CavernState, actions):
        del key
        a = jnp.clip(
            jnp.stack([actions["agent_0"], actions["agent_1"]]).astype(I32), 0, 7
        )
        # Action 7 = emergency dash toward elevator (left)
        mv = jnp.where(a < 5, a, jnp.where(a == 7, 3, 0))
        cand = state.pos + _DELTAS_5[mv]
        cand = jnp.clip(cand, jnp.array([1, 1], I32), jnp.array([CR_W - 2, CR_H - 2], I32))
        # Rubble blocks tiles while hp > 0
        hit_r = jnp.any(
            (cand[:, None, 0] == CR_RUBBLE_POS[None, :, 0])
            & (cand[:, None, 1] == CR_RUBBLE_POS[None, :, 1])
            & (state.rubble_hp[None, :] > 0),
            axis=1,
        )
        pos = jnp.where(hit_r[:, None], state.pos, cand)

        rubble_hp = state.rubble_hp
        carrying = state.carrying
        miner_pos = state.miner_pos
        miner_saved = state.miner_saved
        o2 = state.o2
        rescued = state.rescued
        rew = jnp.float32(0.0)

        # Share O2 (action 6 when within Manhattan distance <= 2)
        pdist = jnp.abs(pos[0, 0] - pos[1, 0]) + jnp.abs(pos[0, 1] - pos[1, 1])
        for i in range(2):
            o = 1 - i
            do_share = (a[i] == 6) & (pdist <= 2) & (o2[i] > 35.0) & (o2[o] < 80.0)
            xfer = jnp.where(do_share, jnp.minimum(22.0, o2[i] - 20.0), 0.0)
            o2 = o2.at[i].add(-xfer).at[o].set(jnp.minimum(100.0, o2[o] + xfer))
            rew = rew + jnp.where(do_share, 1.0, 0.0)

        # Drill rubble & pickup miners (action 5)
        for i in range(2):
            do_act = a[i] == 5
            p = pos[i]
            # Drill adjacent rubble
            dr = jnp.abs(p[0] - CR_RUBBLE_POS[:, 0]) + jnp.abs(p[1] - CR_RUBBLE_POS[:, 1])
            adj_r = (dr <= 1) & (rubble_hp > 0)
            hit_any_r = do_act & jnp.any(adj_r)
            r_idx = jnp.argmin(jnp.where(adj_r, dr, 99))
            rubble_hp = rubble_hp.at[r_idx].set(
                jnp.where(hit_any_r, jnp.maximum(rubble_hp[r_idx] - 1, 0), rubble_hp[r_idx])
            )
            rew = rew + jnp.where(hit_any_r, 1.5, 0.0)

            # Pick up nearby unsaved, uncarried miner
            dm = jnp.abs(p[0] - miner_pos[:, 0]) + jnp.abs(p[1] - miner_pos[:, 1])
            avail = (~miner_saved) & (carrying[1 - i] != jnp.arange(4)) & (dm <= 1)
            can_pick = do_act & (~hit_any_r) & (carrying[i] < 0) & jnp.any(avail)
            m_idx = jnp.argmin(jnp.where(avail, dm, 99))
            carrying = carrying.at[i].set(jnp.where(can_pick, m_idx.astype(I32), carrying[i]))
            rew = rew + jnp.where(can_pick, 3.0, 0.0)

        # Move carried miners with their carrier & extract at elevator
        for i in range(2):
            c = carrying[i]
            is_c = c >= 0
            miner_pos = miner_pos.at[jnp.maximum(c, 0)].set(
                jnp.where(is_c, pos[i], miner_pos[jnp.maximum(c, 0)])
            )
            at_elev = is_c & ((jnp.abs(pos[i, 0] - CR_ELEV[0]) + jnp.abs(pos[i, 1] - CR_ELEV[1])) <= 1)
            miner_saved = miner_saved.at[jnp.maximum(c, 0)].set(
                jnp.where(at_elev, True, miner_saved[jnp.maximum(c, 0)])
            )
            carrying = carrying.at[i].set(jnp.where(at_elev, -1, carrying[i]))
            rescued = rescued + at_elev.astype(I32)
            rew = rew + jnp.where(at_elev, 25.0, 0.0)

        # Oxygen drain & recharge at elevator
        in_elev = (pos[:, 0] <= 2) & (jnp.abs(pos[:, 1] - CR_ELEV[1]) <= 2)
        o2 = jnp.where(in_elev, jnp.minimum(100.0, o2 + 12.0), jnp.maximum(0.0, o2 - 1.1))
        fainted = o2 <= 0.0
        pos = jnp.where(fainted[:, None], CR_ELEV[None, :], pos)
        o2 = jnp.where(fainted, 80.0, o2)
        carrying = jnp.where(fainted, -1, carrying)
        rew = rew - jnp.sum(fainted.astype(F32)) * 6.0

        # Respawn wave if all 4 miners rescued
        wave_clear = jnp.all(miner_saved)
        miner_saved = jnp.where(wave_clear, jnp.zeros((4,), jnp.bool_), miner_saved)
        miner_pos = jnp.where(wave_clear, CR_MINER_HOME, miner_pos)
        rubble_hp = jnp.where(wave_clear, jnp.array([2, 2, 2], I32), rubble_hp)
        rew = rew + jnp.where(wave_clear, 15.0, 0.0)

        nxt = state.step_count + 1
        done = nxt >= self.max_steps
        score = state.score + rew
        ns = CavernState(
            step_count=nxt,
            pos=pos,
            o2=o2.astype(F32),
            carrying=carrying.astype(I32),
            miner_pos=miner_pos.astype(I32),
            miner_saved=miner_saved,
            rubble_hp=rubble_hp.astype(I32),
            rescued=rescued.astype(I32),
            score=score.astype(F32),
        )
        r = rew.astype(F32)
        return self._obs(ns), ns, {"agent_0": r, "agent_1": r}, _dones(done), {
            "score": score,
            "rescued": rescued,
        }


def _cr_heuristic(state: CavernState, agent_idx, key) -> jax.Array:
    del key
    idx = jnp.asarray(agent_idx, I32)
    me = state.pos[idx]
    low_o2 = state.o2[idx] < 32.0
    has_m = state.carrying[idx] >= 0

    # Pick nearest unsaved miner (prefer top half for P0, bottom half for P1)
    dm = jnp.abs(me[0] - state.miner_pos[:, 0]) + jnp.abs(me[1] - state.miner_pos[:, 1])
    pref = jnp.where(idx == 0, jnp.array([0, 0, 4, 4], I32), jnp.array([4, 4, 0, 0], I32))
    avail = (~state.miner_saved) & (state.carrying[1 - idx] != jnp.arange(4))
    m_id = jnp.argmin(jnp.where(avail, dm + pref, 999))
    tgt = jnp.where(has_m | low_o2, CR_ELEV, state.miner_pos[m_id])

    # Check if adjacent to live rubble blocking us -> drill
    dr = jnp.abs(me[0] - CR_RUBBLE_POS[:, 0]) + jnp.abs(me[1] - CR_RUBBLE_POS[:, 1])
    adj_r = jnp.any((dr <= 1) & (state.rubble_hp > 0))
    at_miner = (~has_m) & (~low_o2) & (dm[m_id] <= 1) & avail[m_id]
    mv = _step_toward(me, tgt)
    return jnp.where(adj_r | at_miner, 5, mv).astype(I32)


PACK_ENVS: dict[str, type[MultiAgentEnv]] = {
    "washwater_bistro_v2": WashwaterBistroEnv,
    "twin_lockway_v2": TwinLockwayEnv,
    "mist_ctf_v2": MistCTFEnv,
    "cavern_rescue_v2": CavernRescueEnv,
}

PACK_HEURISTICS: dict[str, Callable] = {
    "washwater_bistro_v2": _wb_heuristic,
    "twin_lockway_v2": _tl_heuristic,
    "mist_ctf_v2": _ctf_heuristic,
    "cavern_rescue_v2": _cr_heuristic,
}
