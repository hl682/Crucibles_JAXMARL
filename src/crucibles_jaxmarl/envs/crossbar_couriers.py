"""Crossbar Couriers: Turbo Relay (v2 Flagship JAX MARL Environment).

Inspired by Overcooked cooperative kitchen relay & arcade arena action:
- 2 couriers coordinate across a divided 11x7 logistics arena with rhythmic laser
  crossbars and patrol drones.
- Left Zone: 3 component dispensers (Volt, Cryo, Holo) + 2 Packing Benches that
  combine pairs of components into sealed Express Parcels.
- Center Divider: Pass parcels across the Relay Counter (5, 3) OR hold EMP Gate
  Pads to deactivate laser crossbars and sprint across!
- Right Zone: 3 Express Drop Chutes with urgency timers, combo multipliers, and
  rank progression.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Any
import jax
import jax.numpy as jnp

from crucibles_jaxmarl.core import (
    ACTION_DELTAS,
    ACTION_INTERACT,
    MultiAgentEnv,
    NUM_ARCADE_ACTIONS,
)
from crucibles_jaxmarl.spaces import Box, Discrete

ARENA_W = 11
ARENA_H = 7
COURIERS_MAX_STEPS = 180

# Item IDs
C_ITEM_NONE = 0
C_ITEM_VOLT = 1          # Raw ingredient 1
C_ITEM_CRYO = 2          # Raw ingredient 2
C_ITEM_HOLO = 3          # Raw ingredient 3
C_ITEM_PARCEL_CYAN = 4   # VOLT (1) + CRYO (2)
C_ITEM_PARCEL_VIOLET = 5 # CRYO (2) + HOLO (3)
C_ITEM_PARCEL_AMBER = 6  # VOLT (1) + HOLO (3)

# Static Arena Tile Types
CTILE_FLOOR = 0
CTILE_WALL = 1
CTILE_DISP_VOLT = 2      # (0, 1)
CTILE_DISP_CRYO = 3      # (0, 3)
CTILE_DISP_HOLO = 4      # (0, 5)
CTILE_PACK_TOP = 5       # (2, 2)
CTILE_PACK_BOT = 6       # (2, 4)
CTILE_RELAY_COUNTER = 7  # (5, 3) pass-through counter in divider wall
CTILE_CROSSBAR_TOP = 8   # (5, 1) gated laser passage
CTILE_CROSSBAR_BOT = 9   # (5, 5) gated laser passage
CTILE_EMP_PAD = 10       # (3, 1) and (7, 5) walkable pressure/EMP pads
CTILE_CHUTE_0 = 11       # (10, 1)
CTILE_CHUTE_1 = 12       # (10, 3)
CTILE_CHUTE_2 = 13       # (10, 5)


def _pair_to_parcel(a: jax.Array, b: jax.Array) -> jax.Array:
    lo = jnp.minimum(a, b)
    hi = jnp.maximum(a, b)
    is_cyan = jnp.logical_and(lo == C_ITEM_VOLT, hi == C_ITEM_CRYO)
    is_violet = jnp.logical_and(lo == C_ITEM_CRYO, hi == C_ITEM_HOLO)
    is_amber = jnp.logical_and(lo == C_ITEM_VOLT, hi == C_ITEM_HOLO)
    return jnp.where(
        is_cyan,
        C_ITEM_PARCEL_CYAN,
        jnp.where(is_violet, C_ITEM_PARCEL_VIOLET, jnp.where(is_amber, C_ITEM_PARCEL_AMBER, C_ITEM_NONE)),
    )


def _build_arena_layout() -> tuple[jax.Array, jax.Array]:
    layout = jnp.zeros((ARENA_H, ARENA_W), dtype=jnp.int32)
    layout = layout.at[0, :].set(CTILE_WALL)
    layout = layout.at[ARENA_H - 1, :].set(CTILE_WALL)
    layout = layout.at[:, 0].set(CTILE_WALL)
    layout = layout.at[:, ARENA_W - 1].set(CTILE_WALL)

    # Central divider barrier at col x=5
    layout = layout.at[:, 5].set(CTILE_WALL)
    layout = layout.at[1, 5].set(CTILE_CROSSBAR_TOP)
    layout = layout.at[3, 5].set(CTILE_RELAY_COUNTER)
    layout = layout.at[5, 5].set(CTILE_CROSSBAR_BOT)

    # Supply dispensers on left wall
    layout = layout.at[1, 0].set(CTILE_DISP_VOLT)
    layout = layout.at[3, 0].set(CTILE_DISP_CRYO)
    layout = layout.at[5, 0].set(CTILE_DISP_HOLO)

    # Packing benches
    layout = layout.at[2, 2].set(CTILE_PACK_TOP)
    layout = layout.at[4, 2].set(CTILE_PACK_BOT)

    # EMP pads (walkable!)
    layout = layout.at[1, 3].set(CTILE_EMP_PAD)
    layout = layout.at[5, 7].set(CTILE_EMP_PAD)

    # Right delivery chutes
    layout = layout.at[1, 10].set(CTILE_CHUTE_0)
    layout = layout.at[3, 10].set(CTILE_CHUTE_1)
    layout = layout.at[5, 10].set(CTILE_CHUTE_2)

    solid = jnp.isin(
        layout,
        jnp.array(
            [
                CTILE_WALL,
                CTILE_DISP_VOLT,
                CTILE_DISP_CRYO,
                CTILE_DISP_HOLO,
                CTILE_PACK_TOP,
                CTILE_PACK_BOT,
                CTILE_RELAY_COUNTER,
                CTILE_CHUTE_0,
                CTILE_CHUTE_1,
                CTILE_CHUTE_2,
            ],
            dtype=jnp.int32,
        ),
    )
    return layout, solid


ARENA_LAYOUT, ARENA_SOLID = _build_arena_layout()


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class CouriersState:
    step_count: jax.Array      # () int32
    agent_pos: jax.Array       # (2, 2) int32 [x, y]
    agent_dir: jax.Array       # (2,) int32 1..4
    agent_inv: jax.Array       # (2,) int32 item id
    agent_stun: jax.Array      # (2,) int32 stun ticks remaining
    floor_items: jax.Array     # (H, W) int32 dropped items + relay counter item at (3, 5)
    bench_slot: jax.Array      # (2,) int32 first ingredient sitting in [top_bench, bot_bench]
    bench_out: jax.Array       # (2,) int32 sealed parcel sitting on [top_bench, bot_bench]
    emp_timer: jax.Array       # () int32 >0 disables laser crossbars & slows drones
    laser_phase: jax.Array     # () int32 cyclic phase 0..7 (active on 0..3 unless emp_timer>0)
    drone_y: jax.Array         # (2,) int32 y positions of patrol drones at col x=4 and x=6
    drone_vy: jax.Array        # (2,) int32 +1 or -1
    orders: jax.Array          # (3,) int32 requested parcel IDs (4, 5, 6) for chutes 0..2
    order_timers: jax.Array    # (3,) int32 ticks left
    combo: jax.Array           # () int32 0..4
    score: jax.Array           # () int32
    deliveries: jax.Array      # () int32

    def tree_flatten(self):
        return (
            self.step_count,
            self.agent_pos,
            self.agent_dir,
            self.agent_inv,
            self.agent_stun,
            self.floor_items,
            self.bench_slot,
            self.bench_out,
            self.emp_timer,
            self.laser_phase,
            self.drone_y,
            self.drone_vy,
            self.orders,
            self.order_timers,
            self.combo,
            self.score,
            self.deliveries,
        ), None

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        return cls(*children)


class CrossbarCouriersEnv(MultiAgentEnv[CouriersState]):
    """Pure-JAX 2-Agent High-Tempo Cooperative Express Relay environment."""

    name = "crossbar_couriers_v2"

    def __init__(self, max_steps: int = COURIERS_MAX_STEPS):
        self.max_steps = max_steps
        self.num_agents = 2
        self.agents = ["agent_0", "agent_1"]
        self.obs_dim = ARENA_H * ARENA_W + 40
        self.observation_spaces = {
            a: Box(low=0.0, high=1.0, shape=(self.obs_dim,), dtype=jnp.float32)
            for a in self.agents
        }
        self.action_spaces = {
            a: Discrete(NUM_ARCADE_ACTIONS) for a in self.agents
        }

    @partial(jax.jit, static_argnums=(0,))
    def reset(self, key: jax.Array) -> tuple[dict[str, jax.Array], CouriersState]:
        k0, k1, k2 = jax.random.split(key, 3)
        parcel_choices = jnp.array(
            [C_ITEM_PARCEL_CYAN, C_ITEM_PARCEL_VIOLET, C_ITEM_PARCEL_AMBER], dtype=jnp.int32
        )
        init_orders = jnp.array(
            [
                C_ITEM_PARCEL_CYAN,
                jax.random.choice(k1, parcel_choices),
                jax.random.choice(k2, parcel_choices),
            ],
            dtype=jnp.int32,
        )
        _ = k0
        state = CouriersState(
            step_count=jnp.int32(0),
            agent_pos=jnp.array([[2, 3], [8, 3]], dtype=jnp.int32),
            agent_dir=jnp.array([3, 4], dtype=jnp.int32),
            agent_inv=jnp.zeros((2,), dtype=jnp.int32),
            agent_stun=jnp.zeros((2,), dtype=jnp.int32),
            floor_items=jnp.zeros((ARENA_H, ARENA_W), dtype=jnp.int32),
            bench_slot=jnp.zeros((2,), dtype=jnp.int32),
            bench_out=jnp.zeros((2,), dtype=jnp.int32),
            emp_timer=jnp.int32(0),
            laser_phase=jnp.int32(4),  # starts in safe window for smooth opening
            drone_y=jnp.array([1, 5], dtype=jnp.int32),
            drone_vy=jnp.array([1, -1], dtype=jnp.int32),
            orders=init_orders,
            order_timers=jnp.array([45, 52, 60], dtype=jnp.int32),
            combo=jnp.int32(0),
            score=jnp.int32(0),
            deliveries=jnp.int32(0),
        )
        return self._get_obs(state), state

    @partial(jax.jit, static_argnums=(0,))
    def step_env(
        self,
        key: jax.Array,
        state: CouriersState,
        actions: dict[str, jax.Array],
    ) -> tuple[
        dict[str, jax.Array],
        CouriersState,
        dict[str, jax.Array],
        dict[str, jax.Array],
        dict[str, Any],
    ]:
        k0, k1, k2 = jax.random.split(key, 3)
        parcel_choices = jnp.array(
            [C_ITEM_PARCEL_CYAN, C_ITEM_PARCEL_VIOLET, C_ITEM_PARCEL_AMBER], dtype=jnp.int32
        )
        act_arr = jnp.stack([jnp.asarray(actions["agent_0"], jnp.int32), jnp.asarray(actions["agent_1"], jnp.int32)])

        # Decrement stun first; stunned couriers cannot move or interact this tick
        stun_now = state.agent_stun > 0
        eff_act = jnp.where(stun_now, 0, act_arr)
        agent_stun = jnp.maximum(state.agent_stun - 1, 0)

        # 1. Movement
        is_move = jnp.logical_and(eff_act >= 1, eff_act <= 4)
        new_dir = jnp.where(is_move, eff_act, state.agent_dir)
        deltas = ACTION_DELTAS[jnp.clip(eff_act, 0, 5)]
        cand_pos = state.agent_pos + deltas
        cx = jnp.clip(cand_pos[:, 0], 0, ARENA_W - 1)
        cy = jnp.clip(cand_pos[:, 1], 0, ARENA_H - 1)
        passable = jnp.logical_not(ARENA_SOLID[cy, cx])
        pos0 = jnp.where(passable[0], jnp.stack([cx[0], cy[0]]), state.agent_pos[0])
        pos1_c = jnp.where(passable[1], jnp.stack([cx[1], cy[1]]), state.agent_pos[1])
        pos1 = jnp.where(jnp.all(pos1_c == pos0), state.agent_pos[1], pos1_c)
        agent_pos = jnp.stack([pos0, pos1])

        # Stepping onto either EMP Pad ((3,1) or (7,5)) refreshes EMP safe window!
        on_emp0 = jnp.logical_or(
            jnp.logical_and(agent_pos[0, 0] == 3, agent_pos[0, 1] == 1),
            jnp.logical_and(agent_pos[0, 0] == 7, agent_pos[0, 1] == 5),
        )
        on_emp1 = jnp.logical_or(
            jnp.logical_and(agent_pos[1, 0] == 3, agent_pos[1, 1] == 1),
            jnp.logical_and(agent_pos[1, 0] == 7, agent_pos[1, 1] == 5),
        )
        emp_timer = jnp.where(jnp.logical_or(on_emp0, on_emp1), jnp.int32(8), jnp.maximum(state.emp_timer - 1, 0))

        reward = jnp.float32(0.0)
        agent_inv = state.agent_inv
        floor_items = state.floor_items
        bench_slot = state.bench_slot
        bench_out = state.bench_out
        orders = state.orders
        order_timers = state.order_timers
        combo = state.combo
        score = state.score
        deliveries = state.deliveries

        chute_ys = jnp.array([1, 3, 5], dtype=jnp.int32)
        ord_keys = (k0, k1, k2)

        # 2. Contextual INTERACT for each courier
        for idx in range(2):
            do_act = eff_act[idx] == ACTION_INTERACT
            ax, ay = agent_pos[idx, 0], agent_pos[idx, 1]
            dx = ACTION_DELTAS[new_dir[idx], 0]
            dy = ACTION_DELTAS[new_dir[idx], 1]
            fx = jnp.clip(ax + dx, 0, ARENA_W - 1)
            fy = jnp.clip(ay + dy, 0, ARENA_H - 1)
            held = agent_inv[idx]

            near_volt = (jnp.abs(ax - 0) + jnp.abs(ay - 1)) <= 1
            near_cryo = (jnp.abs(ax - 0) + jnp.abs(ay - 3)) <= 1
            near_holo = (jnp.abs(ax - 0) + jnp.abs(ay - 5)) <= 1
            near_bench_top = (jnp.abs(ax - 2) + jnp.abs(ay - 2)) <= 1
            near_bench_bot = (jnp.abs(ax - 2) + jnp.abs(ay - 4)) <= 1
            near_relay = (jnp.abs(ax - 5) + jnp.abs(ay - 3)) <= 1

            # (a) Grab raw components from Dispensers
            grab_v = jnp.logical_and(do_act, jnp.logical_and(held == C_ITEM_NONE, near_volt))
            held = jnp.where(grab_v, C_ITEM_VOLT, held)
            do_act = jnp.logical_and(do_act, jnp.logical_not(grab_v))

            grab_c = jnp.logical_and(do_act, jnp.logical_and(held == C_ITEM_NONE, near_cryo))
            held = jnp.where(grab_c, C_ITEM_CRYO, held)
            do_act = jnp.logical_and(do_act, jnp.logical_not(grab_c))

            grab_h = jnp.logical_and(do_act, jnp.logical_and(held == C_ITEM_NONE, near_holo))
            held = jnp.where(grab_h, C_ITEM_HOLO, held)
            do_act = jnp.logical_and(do_act, jnp.logical_not(grab_h))

            # (b) Packing Benches (0 = top at (2,2), 1 = bot at (2,4))
            for b_idx, near_b in ((0, near_bench_top), (1, near_bench_bot)):
                # Pick up finished parcel
                take_parcel = jnp.logical_and(
                    do_act, jnp.logical_and(near_b, jnp.logical_and(held == C_ITEM_NONE, bench_out[b_idx] != C_ITEM_NONE))
                )
                held = jnp.where(take_parcel, bench_out[b_idx], held)
                bench_out = bench_out.at[b_idx].set(jnp.where(take_parcel, C_ITEM_NONE, bench_out[b_idx]))
                do_act = jnp.logical_and(do_act, jnp.logical_not(take_parcel))

                # Place raw ingredient (1..3) into bench
                is_raw = jnp.logical_and(held >= C_ITEM_VOLT, held <= C_ITEM_HOLO)
                put_first = jnp.logical_and(
                    do_act,
                    jnp.logical_and(
                        near_b,
                        jnp.logical_and(
                            is_raw, jnp.logical_and(bench_slot[b_idx] == C_ITEM_NONE, bench_out[b_idx] == C_ITEM_NONE)
                        ),
                    ),
                )
                bench_slot = bench_slot.at[b_idx].set(jnp.where(put_first, held, bench_slot[b_idx]))
                held = jnp.where(put_first, C_ITEM_NONE, held)
                reward = reward + jnp.where(put_first, 0.5, 0.0)
                do_act = jnp.logical_and(do_act, jnp.logical_not(put_first))

                put_second = jnp.logical_and(
                    do_act,
                    jnp.logical_and(
                        near_b,
                        jnp.logical_and(
                            is_raw,
                            jnp.logical_and(
                                bench_slot[b_idx] != C_ITEM_NONE,
                                jnp.logical_and(bench_slot[b_idx] != held, bench_out[b_idx] == C_ITEM_NONE),
                            ),
                        ),
                    ),
                )
                crafted = _pair_to_parcel(bench_slot[b_idx], held)
                bench_out = bench_out.at[b_idx].set(jnp.where(put_second, crafted, bench_out[b_idx]))
                bench_slot = bench_slot.at[b_idx].set(jnp.where(put_second, C_ITEM_NONE, bench_slot[b_idx]))
                held = jnp.where(put_second, C_ITEM_NONE, held)
                reward = reward + jnp.where(put_second, 2.0, 0.0)
                do_act = jnp.logical_and(do_act, jnp.logical_not(put_second))

            # (c) Center Relay Counter at (row=3, col=5)
            relay_item = floor_items[3, 5]
            take_relay = jnp.logical_and(
                do_act, jnp.logical_and(near_relay, jnp.logical_and(held == C_ITEM_NONE, relay_item != C_ITEM_NONE))
            )
            held = jnp.where(take_relay, relay_item, held)
            floor_items = floor_items.at[3, 5].set(jnp.where(take_relay, C_ITEM_NONE, relay_item))
            reward = reward + jnp.where(take_relay, 1.0, 0.0)
            do_act = jnp.logical_and(do_act, jnp.logical_not(take_relay))

            put_relay = jnp.logical_and(
                do_act, jnp.logical_and(near_relay, jnp.logical_and(held != C_ITEM_NONE, floor_items[3, 5] == C_ITEM_NONE))
            )
            floor_items = floor_items.at[3, 5].set(jnp.where(put_relay, held, floor_items[3, 5]))
            reward = reward + jnp.where(jnp.logical_and(put_relay, held >= C_ITEM_PARCEL_CYAN), 1.5, 0.0)
            held = jnp.where(put_relay, C_ITEM_NONE, held)
            do_act = jnp.logical_and(do_act, jnp.logical_not(put_relay))

            # (d) Deliver sealed parcels to Right Express Chutes (col=10, rows 1, 3, 5)
            for c_idx in range(3):
                cy_chute = chute_ys[c_idx]
                near_chute = (jnp.abs(ax - 10) + jnp.abs(ay - cy_chute)) <= 1
                can_deliv = jnp.logical_and(do_act, jnp.logical_and(near_chute, held == orders[c_idx]))
                rush_bonus = jnp.where(order_timers[c_idx] >= 25, 5, 0)
                pts = 15 + rush_bonus + combo * 4
                score = score + jnp.where(can_deliv, pts, 0)
                deliveries = deliveries + jnp.where(can_deliv, 1, 0)
                combo = jnp.where(can_deliv, jnp.minimum(combo + 1, 4), combo)
                reward = reward + jnp.where(can_deliv, pts * 0.5, 0.0)
                held = jnp.where(can_deliv, C_ITEM_NONE, held)
                new_req = jax.random.choice(ord_keys[c_idx], parcel_choices)
                orders = orders.at[c_idx].set(jnp.where(can_deliv, new_req, orders[c_idx]))
                order_timers = order_timers.at[c_idx].set(jnp.where(can_deliv, jnp.int32(52), order_timers[c_idx]))
                do_act = jnp.logical_and(do_act, jnp.logical_not(can_deliv))

            # (e) Pick up / drop items on walkable floor
            here_it = floor_items[ay, ax]
            pick_here = jnp.logical_and(do_act, jnp.logical_and(held == C_ITEM_NONE, here_it != C_ITEM_NONE))
            held = jnp.where(pick_here, here_it, held)
            floor_items = floor_items.at[ay, ax].set(jnp.where(pick_here, C_ITEM_NONE, here_it))
            do_act = jnp.logical_and(do_act, jnp.logical_not(pick_here))

            can_drop = jnp.logical_and(
                do_act,
                jnp.logical_and(
                    held != C_ITEM_NONE,
                    jnp.logical_and(jnp.logical_not(ARENA_SOLID[fy, fx]), floor_items[fy, fx] == C_ITEM_NONE),
                ),
            )
            floor_items = floor_items.at[fy, fx].set(jnp.where(can_drop, held, floor_items[fy, fx]))
            held = jnp.where(can_drop, C_ITEM_NONE, held)

            agent_inv = agent_inv.at[idx].set(held)

        # 3. Advance Laser Crossbars & Patrol Sweep Drones
        laser_phase = (state.laser_phase + 1) % 8
        laser_active = jnp.logical_and(laser_phase < 3, emp_timer == 0)

        # Drones move every 3 ticks when EMP is inactive
        move_drones = jnp.logical_and(((state.step_count + 1) % 3) == 0, emp_timer == 0)
        cand_dy = state.drone_y + jnp.where(move_drones, state.drone_vy, 0)
        hit_top = cand_dy < 1
        hit_bot = cand_dy > 5
        drone_vy = jnp.where(hit_top, 1, jnp.where(hit_bot, -1, state.drone_vy))
        drone_y = jnp.clip(cand_dy, 1, 5)

        # Hazard collisions: Crossbar tiles (5, 1) & (5, 5) when laser_active, OR Drones at (4, drone_y[0]) & (6, drone_y[1])
        for idx in range(2):
            ax, ay = agent_pos[idx, 0], agent_pos[idx, 1]
            in_laser = jnp.logical_and(
                laser_active,
                jnp.logical_and(ax == 5, jnp.logical_or(ay == 1, ay == 5)),
            )
            hit_drone0 = jnp.logical_and(emp_timer == 0, jnp.logical_and(ax == 4, ay == drone_y[0]))
            hit_drone1 = jnp.logical_and(emp_timer == 0, jnp.logical_and(ax == 6, ay == drone_y[1]))
            zapped = jnp.logical_or(in_laser, jnp.logical_or(hit_drone0, hit_drone1))
            agent_stun = agent_stun.at[idx].set(jnp.where(zapped, jnp.int32(2), agent_stun[idx]))
            # Knock back out of crossbar gate if zapped on x=5
            push_x = jnp.where(ax == 5, jnp.where(idx == 0, 4, 6), ax)
            agent_pos = agent_pos.at[idx, 0].set(jnp.where(zapped, push_x, ax))
            reward = reward - jnp.where(zapped, 0.5, 0.0)

        # 4. Order Timers
        order_timers = order_timers - 1
        expired = order_timers <= 0
        combo = jnp.where(jnp.any(expired), jnp.int32(0), combo)
        order_timers = jnp.where(expired, jnp.int32(52), order_timers)

        next_step = state.step_count + 1
        done = next_step >= self.max_steps

        next_state = CouriersState(
            step_count=next_step,
            agent_pos=agent_pos,
            agent_dir=new_dir,
            agent_inv=agent_inv,
            agent_stun=agent_stun,
            floor_items=floor_items,
            bench_slot=bench_slot,
            bench_out=bench_out,
            emp_timer=emp_timer,
            laser_phase=laser_phase,
            drone_y=drone_y,
            drone_vy=drone_vy,
            orders=orders,
            order_timers=order_timers,
            combo=combo,
            score=score,
            deliveries=deliveries,
        )

        obs = self._get_obs(next_state)
        rewards = {"agent_0": reward, "agent_1": reward}
        dones = {"agent_0": done, "agent_1": done, "__all__": done}
        info = {
            "score": score,
            "deliveries": deliveries,
            "combo": combo,
            "step": next_step,
        }
        return obs, next_state, rewards, dones, info

    def _get_obs(self, state: CouriersState) -> dict[str, jax.Array]:
        floor_norm = state.floor_items.reshape(-1).astype(jnp.float32) / 6.0
        laser_active = jnp.logical_and(state.laser_phase < 3, state.emp_timer == 0)
        shared_tail = jnp.concatenate(
            [
                state.bench_slot.astype(jnp.float32) / 3.0,
                state.bench_out.astype(jnp.float32) / 6.0,
                jnp.array(
                    [
                        state.emp_timer / 8.0,
                        state.laser_phase / 7.0,
                        laser_active.astype(jnp.float32),
                        state.drone_y[0] / 6.0,
                        state.drone_y[1] / 6.0,
                        (state.drone_vy[0] + 1.0) * 0.5,
                        (state.drone_vy[1] + 1.0) * 0.5,
                    ],
                    dtype=jnp.float32,
                ),
                jax.nn.one_hot(state.orders[0] - 4, 3),
                jax.nn.one_hot(state.orders[1] - 4, 3),
                jax.nn.one_hot(state.orders[2] - 4, 3),
                state.order_timers.astype(jnp.float32) / 60.0,
                jnp.array(
                    [
                        state.combo / 4.0,
                        state.step_count / float(self.max_steps),
                    ],
                    dtype=jnp.float32,
                ),
            ]
        )

        obs_dict: dict[str, jax.Array] = {}
        for idx, name in enumerate(self.agents):
            other = 1 - idx
            ego = jnp.concatenate(
                [
                    jnp.array(
                        [
                            state.agent_pos[idx, 0] / float(ARENA_W - 1),
                            state.agent_pos[idx, 1] / float(ARENA_H - 1),
                            state.agent_dir[idx] / 4.0,
                            state.agent_stun[idx] / 2.0,
                        ],
                        dtype=jnp.float32,
                    ),
                    jax.nn.one_hot(state.agent_inv[idx], 7),
                    jnp.array(
                        [
                            state.agent_pos[other, 0] / float(ARENA_W - 1),
                            state.agent_pos[other, 1] / float(ARENA_H - 1),
                            state.agent_inv[other] / 6.0,
                            state.agent_stun[other] / 2.0,
                        ],
                        dtype=jnp.float32,
                    ),
                ]
            )
            # 77 + 15 + 25 = 117 floats
            obs_dict[name] = jnp.concatenate([floor_norm, ego, shared_tail])
        return obs_dict
