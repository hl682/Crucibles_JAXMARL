"""Conveyor Workshop: Crystal Foundry (v2 Flagship JAX MARL Environment).

Inspired by shapez.io & Overcooked factory logistics:
- Zero debug text; pure tensor grid + machine state representation.
- 2 cooperative engineers route mixed ore streams via diverter gates, unjam cutter
  presses, fuse charged crystals in the central Prism Infuser, and fulfill urgent
  dispatch pod orders for combo multipliers.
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

GRID_W = 10
GRID_H = 7
MAX_STEPS = 180

# Item IDs
ITEM_NONE = 0
ITEM_RAW_COBALT = 1
ITEM_RAW_RUBY = 2
ITEM_CUT_COBALT = 3
ITEM_CUT_RUBY = 4
ITEM_PRISM_COBALT = 5
ITEM_PRISM_RUBY = 6
ITEM_FUSION_CORE = 7

# Tile types (static layout map)
TILE_FLOOR = 0
TILE_WALL = 1
TILE_BELT_EAST = 2
TILE_BELT_SOUTH = 3
TILE_BELT_NORTH = 4
TILE_DIVERTER_TOP = 5     # (3, 1)
TILE_DIVERTER_BOT = 6     # (3, 5)
TILE_EXTRACTOR_COBALT = 7 # (0, 1)
TILE_EXTRACTOR_RUBY = 8   # (0, 5)
TILE_CUTTER_COBALT = 9    # (5, 1)
TILE_CUTTER_RUBY = 10     # (5, 5)
TILE_TRAY = 11            # (4, 3), (6, 1), (6, 5)
TILE_INFUSER = 12         # (7, 3)
TILE_DISPATCH_TOP = 13    # (9, 1)
TILE_DISPATCH_BOT = 14    # (9, 5)
TILE_INCINERATOR = 15     # (7, 0)
TILE_OVERDRIVE_PAD = 16   # (7, 6)


def _build_static_layout() -> tuple[jax.Array, jax.Array]:
    layout = jnp.zeros((GRID_H, GRID_W), dtype=jnp.int32)
    # Top & bottom walls, left & right station walls
    layout = layout.at[0, :].set(TILE_WALL)
    layout = layout.at[GRID_H - 1, :].set(TILE_WALL)
    layout = layout.at[:, 0].set(TILE_WALL)
    layout = layout.at[:, GRID_W - 1].set(TILE_WALL)

    # Extractors & Dispatch Pods & Wall Stations
    layout = layout.at[1, 0].set(TILE_EXTRACTOR_COBALT)
    layout = layout.at[5, 0].set(TILE_EXTRACTOR_RUBY)
    layout = layout.at[1, 9].set(TILE_DISPATCH_TOP)
    layout = layout.at[5, 9].set(TILE_DISPATCH_BOT)
    layout = layout.at[0, 7].set(TILE_INCINERATOR)
    layout = layout.at[6, 7].set(TILE_OVERDRIVE_PAD)

    # Belt lanes
    layout = layout.at[1, 1].set(TILE_BELT_EAST)
    layout = layout.at[1, 2].set(TILE_BELT_EAST)
    layout = layout.at[1, 3].set(TILE_DIVERTER_TOP)
    layout = layout.at[1, 4].set(TILE_BELT_EAST)

    layout = layout.at[5, 1].set(TILE_BELT_EAST)
    layout = layout.at[5, 2].set(TILE_BELT_EAST)
    layout = layout.at[5, 3].set(TILE_DIVERTER_BOT)
    layout = layout.at[5, 4].set(TILE_BELT_EAST)

    # Cross-routing belts into center tray (4, 3) -> row 3, col 4
    layout = layout.at[2, 3].set(TILE_BELT_SOUTH)
    layout = layout.at[3, 3].set(TILE_BELT_EAST)
    layout = layout.at[4, 3].set(TILE_BELT_NORTH)

    # Machines & Trays
    layout = layout.at[1, 5].set(TILE_CUTTER_COBALT)
    layout = layout.at[5, 5].set(TILE_CUTTER_RUBY)
    layout = layout.at[1, 6].set(TILE_TRAY)
    layout = layout.at[5, 6].set(TILE_TRAY)
    layout = layout.at[3, 4].set(TILE_TRAY)
    layout = layout.at[3, 7].set(TILE_INFUSER)

    solid = jnp.isin(
        layout,
        jnp.array(
            [
                TILE_WALL,
                TILE_EXTRACTOR_COBALT,
                TILE_EXTRACTOR_RUBY,
                TILE_CUTTER_COBALT,
                TILE_CUTTER_RUBY,
                TILE_INFUSER,
                TILE_DISPATCH_TOP,
                TILE_DISPATCH_BOT,
                TILE_INCINERATOR,
                TILE_OVERDRIVE_PAD,
            ],
            dtype=jnp.int32,
        ),
    )
    return layout, solid


STATIC_LAYOUT, SOLID_MASK = _build_static_layout()


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class WorkshopState:
    step_count: jax.Array          # () int32
    agent_pos: jax.Array           # (2, 2) int32 [x, y]
    agent_dir: jax.Array           # (2,) int32 1..4
    agent_inv: jax.Array           # (2,) int32 item id
    grid_items: jax.Array          # (H, W) int32 items resting on belts/trays
    diverters: jax.Array           # (2,) int32 0=straight, 1=branch to center
    cutter_input: jax.Array        # (2,) int32 [top_cutter, bot_cutter]
    cutter_prog: jax.Array         # (2,) int32 0..3
    cutter_jammed: jax.Array       # (2,) bool
    infuser_slots: jax.Array       # (2,) bool [has_cut_cobalt, has_cut_ruby]
    infuser_prog: jax.Array        # () int32 0..3
    infuser_out: jax.Array         # () int32 finished crystal waiting
    orders: jax.Array              # (2,) int32 target item id (5, 6, or 7)
    order_timers: jax.Array        # (2,) int32 remaining ticks
    overdrive_ticks: jax.Array     # () int32 >0 means 2x machine speed
    overdrive_cd: jax.Array        # () int32 cooldown
    combo: jax.Array               # () int32 0..4
    score: jax.Array               # () int32
    deliveries: jax.Array          # () int32

    def tree_flatten(self):
        children = (
            self.step_count,
            self.agent_pos,
            self.agent_dir,
            self.agent_inv,
            self.grid_items,
            self.diverters,
            self.cutter_input,
            self.cutter_prog,
            self.cutter_jammed,
            self.infuser_slots,
            self.infuser_prog,
            self.infuser_out,
            self.orders,
            self.order_timers,
            self.overdrive_ticks,
            self.overdrive_cd,
            self.combo,
            self.score,
            self.deliveries,
        )
        return children, None

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        return cls(*children)


class ConveyorWorkshopEnv(MultiAgentEnv[WorkshopState]):
    """Pure-JAX 2-Agent Cooperative Conveyor Workshop environment."""

    name = "conveyor_workshop_v2"

    def __init__(self, max_steps: int = MAX_STEPS):
        self.max_steps = max_steps
        self.num_agents = 2
        self.agents = ["agent_0", "agent_1"]
        # Flat structured observation vector (length 108, normalized float32 in [0, 1])
        self.obs_dim = GRID_H * GRID_W + 38
        self.observation_spaces = {
            a: Box(low=0.0, high=1.0, shape=(self.obs_dim,), dtype=jnp.float32)
            for a in self.agents
        }
        self.action_spaces = {
            a: Discrete(NUM_ARCADE_ACTIONS) for a in self.agents
        }

    @partial(jax.jit, static_argnums=(0,))
    def reset(self, key: jax.Array) -> tuple[dict[str, jax.Array], WorkshopState]:
        k1, k2 = jax.random.split(key)
        init_orders = jnp.array(
            [
                jax.random.choice(k1, jnp.array([ITEM_PRISM_COBALT, ITEM_FUSION_CORE], dtype=jnp.int32)),
                jax.random.choice(k2, jnp.array([ITEM_PRISM_RUBY, ITEM_FUSION_CORE], dtype=jnp.int32)),
            ],
            dtype=jnp.int32,
        )
        grid_items = jnp.zeros((GRID_H, GRID_W), dtype=jnp.int32)
        grid_items = grid_items.at[1, 1].set(ITEM_RAW_COBALT)
        grid_items = grid_items.at[5, 1].set(ITEM_RAW_RUBY)

        state = WorkshopState(
            step_count=jnp.int32(0),
            agent_pos=jnp.array([[2, 2], [6, 4]], dtype=jnp.int32),
            agent_dir=jnp.array([4, 3], dtype=jnp.int32),
            agent_inv=jnp.zeros((2,), dtype=jnp.int32),
            grid_items=grid_items,
            diverters=jnp.zeros((2,), dtype=jnp.int32),
            cutter_input=jnp.zeros((2,), dtype=jnp.int32),
            cutter_prog=jnp.zeros((2,), dtype=jnp.int32),
            cutter_jammed=jnp.zeros((2,), dtype=jnp.bool_),
            infuser_slots=jnp.zeros((2,), dtype=jnp.bool_),
            infuser_prog=jnp.int32(0),
            infuser_out=jnp.int32(ITEM_NONE),
            orders=init_orders,
            order_timers=jnp.array([45, 50], dtype=jnp.int32),
            overdrive_ticks=jnp.int32(0),
            overdrive_cd=jnp.int32(0),
            combo=jnp.int32(0),
            score=jnp.int32(0),
            deliveries=jnp.int32(0),
        )
        return self._get_obs(state), state

    @partial(jax.jit, static_argnums=(0,))
    def step_env(
        self,
        key: jax.Array,
        state: WorkshopState,
        actions: dict[str, jax.Array],
    ) -> tuple[
        dict[str, jax.Array],
        WorkshopState,
        dict[str, jax.Array],
        dict[str, jax.Array],
        dict[str, Any],
    ]:
        k_spawn_top, k_spawn_bot, k_ord0, k_ord1 = jax.random.split(key, 4)
        act_arr = jnp.stack([jnp.asarray(actions["agent_0"], jnp.int32), jnp.asarray(actions["agent_1"], jnp.int32)])

        # 1. Agent movement (cardinal actions 1..4)
        is_move = jnp.logical_and(act_arr >= 1, act_arr <= 4)
        new_dir = jnp.where(is_move, act_arr, state.agent_dir)
        deltas = ACTION_DELTAS[jnp.clip(act_arr, 0, 5)]
        cand_pos = state.agent_pos + deltas
        cand_x = jnp.clip(cand_pos[:, 0], 0, GRID_W - 1)
        cand_y = jnp.clip(cand_pos[:, 1], 0, GRID_H - 1)
        passable = jnp.logical_not(SOLID_MASK[cand_y, cand_x])
        pos0 = jnp.where(passable[0], jnp.stack([cand_x[0], cand_y[0]]), state.agent_pos[0])
        pos1_cand = jnp.where(passable[1], jnp.stack([cand_x[1], cand_y[1]]), state.agent_pos[1])
        # Prevent two agents occupying identical cell simultaneously
        same_cell = jnp.all(pos1_cand == pos0)
        pos1 = jnp.where(same_cell, state.agent_pos[1], pos1_cand)
        agent_pos = jnp.stack([pos0, pos1])

        reward = jnp.float32(0.0)
        agent_inv = state.agent_inv
        grid_items = state.grid_items
        diverters = state.diverters
        cutter_input = state.cutter_input
        cutter_prog = state.cutter_prog
        cutter_jammed = state.cutter_jammed
        infuser_slots = state.infuser_slots
        infuser_prog = state.infuser_prog
        infuser_out = state.infuser_out
        orders = state.orders
        order_timers = state.order_timers
        overdrive_ticks = state.overdrive_ticks
        overdrive_cd = state.overdrive_cd
        combo = state.combo
        score = state.score
        deliveries = state.deliveries

        # 2. Contextual INTERACT handling for each engineer sequentially (0 then 1)
        for idx in range(2):
            do_act = act_arr[idx] == ACTION_INTERACT
            ax, ay = agent_pos[idx, 0], agent_pos[idx, 1]
            dx = ACTION_DELTAS[new_dir[idx], 0]
            dy = ACTION_DELTAS[new_dir[idx], 1]
            fx = jnp.clip(ax + dx, 0, GRID_W - 1)
            fy = jnp.clip(ay + dy, 0, GRID_H - 1)
            held = agent_inv[idx]

            # Adjacency helpers (Manhattan distance <= 1)
            near_top_cutter = (jnp.abs(ax - 5) + jnp.abs(ay - 1)) <= 1
            near_bot_cutter = (jnp.abs(ax - 5) + jnp.abs(ay - 5)) <= 1
            near_top_div = (jnp.abs(ax - 3) + jnp.abs(ay - 1)) <= 1
            near_bot_div = (jnp.abs(ax - 3) + jnp.abs(ay - 5)) <= 1
            near_infuser = (jnp.abs(ax - 7) + jnp.abs(ay - 3)) <= 1
            near_disp_top = (jnp.abs(ax - 9) + jnp.abs(ay - 1)) <= 1
            near_disp_bot = (jnp.abs(ax - 9) + jnp.abs(ay - 5)) <= 1
            near_incin = (jnp.abs(ax - 7) + jnp.abs(ay - 0)) <= 1
            near_overdrive = (jnp.abs(ax - 7) + jnp.abs(ay - 6)) <= 1

            # (a) Unjam cutters first
            unjam_top = jnp.logical_and(do_act, jnp.logical_and(near_top_cutter, cutter_jammed[0]))
            cutter_jammed = cutter_jammed.at[0].set(jnp.where(unjam_top, False, cutter_jammed[0]))
            cutter_input = cutter_input.at[0].set(jnp.where(unjam_top, ITEM_NONE, cutter_input[0]))
            cutter_prog = cutter_prog.at[0].set(jnp.where(unjam_top, 0, cutter_prog[0]))
            reward = reward + jnp.where(unjam_top, 1.0, 0.0)
            do_act = jnp.logical_and(do_act, jnp.logical_not(unjam_top))

            unjam_bot = jnp.logical_and(do_act, jnp.logical_and(near_bot_cutter, cutter_jammed[1]))
            cutter_jammed = cutter_jammed.at[1].set(jnp.where(unjam_bot, False, cutter_jammed[1]))
            cutter_input = cutter_input.at[1].set(jnp.where(unjam_bot, ITEM_NONE, cutter_input[1]))
            cutter_prog = cutter_prog.at[1].set(jnp.where(unjam_bot, 0, cutter_prog[1]))
            reward = reward + jnp.where(unjam_bot, 1.0, 0.0)
            do_act = jnp.logical_and(do_act, jnp.logical_not(unjam_bot))

            # (b) Overdrive trigger
            trig_od = jnp.logical_and(do_act, jnp.logical_and(near_overdrive, overdrive_cd == 0))
            overdrive_ticks = jnp.where(trig_od, jnp.int32(14), overdrive_ticks)
            overdrive_cd = jnp.where(trig_od, jnp.int32(35), overdrive_cd)
            reward = reward + jnp.where(trig_od, 0.5, 0.0)
            do_act = jnp.logical_and(do_act, jnp.logical_not(trig_od))

            # (c) Deliver to Dispatch Pods
            can_deliv_top = jnp.logical_and(do_act, jnp.logical_and(near_disp_top, held == orders[0]))
            pts_top = jnp.where(held == ITEM_FUSION_CORE, 20, 12) + combo * 3
            score = score + jnp.where(can_deliv_top, pts_top, 0)
            deliveries = deliveries + jnp.where(can_deliv_top, 1, 0)
            combo = jnp.where(can_deliv_top, jnp.minimum(combo + 1, 4), combo)
            reward = reward + jnp.where(can_deliv_top, pts_top * 0.5, 0.0)
            held = jnp.where(can_deliv_top, ITEM_NONE, held)
            next_ord_top = jax.random.choice(
                k_ord0, jnp.array([ITEM_PRISM_COBALT, ITEM_PRISM_RUBY, ITEM_FUSION_CORE], dtype=jnp.int32)
            )
            orders = orders.at[0].set(jnp.where(can_deliv_top, next_ord_top, orders[0]))
            order_timers = order_timers.at[0].set(jnp.where(can_deliv_top, jnp.int32(48), order_timers[0]))
            do_act = jnp.logical_and(do_act, jnp.logical_not(can_deliv_top))

            can_deliv_bot = jnp.logical_and(do_act, jnp.logical_and(near_disp_bot, held == orders[1]))
            pts_bot = jnp.where(held == ITEM_FUSION_CORE, 20, 12) + combo * 3
            score = score + jnp.where(can_deliv_bot, pts_bot, 0)
            deliveries = deliveries + jnp.where(can_deliv_bot, 1, 0)
            combo = jnp.where(can_deliv_bot, jnp.minimum(combo + 1, 4), combo)
            reward = reward + jnp.where(can_deliv_bot, pts_bot * 0.5, 0.0)
            held = jnp.where(can_deliv_bot, ITEM_NONE, held)
            next_ord_bot = jax.random.choice(
                k_ord1, jnp.array([ITEM_PRISM_COBALT, ITEM_PRISM_RUBY, ITEM_FUSION_CORE], dtype=jnp.int32)
            )
            orders = orders.at[1].set(jnp.where(can_deliv_bot, next_ord_bot, orders[1]))
            order_timers = order_timers.at[1].set(jnp.where(can_deliv_bot, jnp.int32(48), order_timers[1]))
            do_act = jnp.logical_and(do_act, jnp.logical_not(can_deliv_bot))

            # (d) Interact with Prism Infuser (load cut gems or pick up finished prism/core)
            pick_infuser = jnp.logical_and(
                do_act, jnp.logical_and(near_infuser, jnp.logical_and(held == ITEM_NONE, infuser_out != ITEM_NONE))
            )
            held = jnp.where(pick_infuser, infuser_out, held)
            infuser_out = jnp.where(pick_infuser, ITEM_NONE, infuser_out)
            reward = reward + jnp.where(pick_infuser, 1.0, 0.0)
            do_act = jnp.logical_and(do_act, jnp.logical_not(pick_infuser))

            load_cob = jnp.logical_and(
                do_act,
                jnp.logical_and(
                    near_infuser,
                    jnp.logical_and(
                        held == ITEM_CUT_COBALT,
                        jnp.logical_and(jnp.logical_not(infuser_slots[0]), infuser_out == ITEM_NONE),
                    ),
                ),
            )
            infuser_slots = infuser_slots.at[0].set(jnp.where(load_cob, True, infuser_slots[0]))
            held = jnp.where(load_cob, ITEM_NONE, held)
            reward = reward + jnp.where(load_cob, 1.5, 0.0)
            do_act = jnp.logical_and(do_act, jnp.logical_not(load_cob))

            load_rub = jnp.logical_and(
                do_act,
                jnp.logical_and(
                    near_infuser,
                    jnp.logical_and(
                        held == ITEM_CUT_RUBY,
                        jnp.logical_and(jnp.logical_not(infuser_slots[1]), infuser_out == ITEM_NONE),
                    ),
                ),
            )
            infuser_slots = infuser_slots.at[1].set(jnp.where(load_rub, True, infuser_slots[1]))
            held = jnp.where(load_rub, ITEM_NONE, held)
            reward = reward + jnp.where(load_rub, 1.5, 0.0)
            do_act = jnp.logical_and(do_act, jnp.logical_not(load_rub))

            # Start solo-crystal infusion when 1 slot is loaded and engineer triggers Infuser
            one_slot_ready = jnp.logical_and(
                jnp.logical_xor(infuser_slots[0], infuser_slots[1]),
                jnp.logical_and(infuser_prog == 0, infuser_out == ITEM_NONE),
            )
            start_solo = jnp.logical_and(do_act, jnp.logical_and(near_infuser, one_slot_ready))
            infuser_prog = jnp.where(start_solo, jnp.int32(1), infuser_prog)
            do_act = jnp.logical_and(do_act, jnp.logical_not(start_solo))

            # (e) Scrap incinerator disposal
            burn_item = jnp.logical_and(do_act, jnp.logical_and(near_incin, held != ITEM_NONE))
            held = jnp.where(burn_item, ITEM_NONE, held)
            do_act = jnp.logical_and(do_act, jnp.logical_not(burn_item))

            # (f) Manually feed raw ore into matching Cutter
            feed_top = jnp.logical_and(
                do_act,
                jnp.logical_and(
                    near_top_cutter,
                    jnp.logical_and(
                        held == ITEM_RAW_COBALT,
                        jnp.logical_and(cutter_input[0] == ITEM_NONE, jnp.logical_not(cutter_jammed[0])),
                    ),
                ),
            )
            cutter_input = cutter_input.at[0].set(jnp.where(feed_top, ITEM_RAW_COBALT, cutter_input[0]))
            held = jnp.where(feed_top, ITEM_NONE, held)
            reward = reward + jnp.where(feed_top, 0.8, 0.0)
            do_act = jnp.logical_and(do_act, jnp.logical_not(feed_top))

            feed_bot = jnp.logical_and(
                do_act,
                jnp.logical_and(
                    near_bot_cutter,
                    jnp.logical_and(
                        held == ITEM_RAW_RUBY,
                        jnp.logical_and(cutter_input[1] == ITEM_NONE, jnp.logical_not(cutter_jammed[1])),
                    ),
                ),
            )
            cutter_input = cutter_input.at[1].set(jnp.where(feed_bot, ITEM_RAW_RUBY, cutter_input[1]))
            held = jnp.where(feed_bot, ITEM_NONE, held)
            reward = reward + jnp.where(feed_bot, 0.8, 0.0)
            do_act = jnp.logical_and(do_act, jnp.logical_not(feed_bot))

            # (g) Pick up from current cell or faced cell (trays / belts)
            here_item = grid_items[ay, ax]
            face_item = grid_items[fy, fx]
            pick_here = jnp.logical_and(do_act, jnp.logical_and(held == ITEM_NONE, here_item != ITEM_NONE))
            held = jnp.where(pick_here, here_item, held)
            grid_items = grid_items.at[ay, ax].set(jnp.where(pick_here, ITEM_NONE, here_item))
            do_act = jnp.logical_and(do_act, jnp.logical_not(pick_here))

            pick_face = jnp.logical_and(do_act, jnp.logical_and(held == ITEM_NONE, face_item != ITEM_NONE))
            held = jnp.where(pick_face, face_item, held)
            grid_items = grid_items.at[fy, fx].set(jnp.where(pick_face, ITEM_NONE, grid_items[fy, fx]))
            do_act = jnp.logical_and(do_act, jnp.logical_not(pick_face))

            # (h) Toggle Diverter Gate if adjacent (when not picking/placing)
            tog_top = jnp.logical_and(do_act, near_top_div)
            diverters = diverters.at[0].set(jnp.where(tog_top, 1 - diverters[0], diverters[0]))
            do_act = jnp.logical_and(do_act, jnp.logical_not(tog_top))

            tog_bot = jnp.logical_and(do_act, near_bot_div)
            diverters = diverters.at[1].set(jnp.where(tog_bot, 1 - diverters[1], diverters[1]))
            do_act = jnp.logical_and(do_act, jnp.logical_not(tog_bot))

            # (i) Place held item onto empty tray/floor in front or underfoot
            can_drop_face = jnp.logical_and(
                do_act,
                jnp.logical_and(
                    held != ITEM_NONE,
                    jnp.logical_and(jnp.logical_not(SOLID_MASK[fy, fx]), grid_items[fy, fx] == ITEM_NONE),
                ),
            )
            grid_items = grid_items.at[fy, fx].set(jnp.where(can_drop_face, held, grid_items[fy, fx]))
            held = jnp.where(can_drop_face, ITEM_NONE, held)

            agent_inv = agent_inv.at[idx].set(held)

        # 3. Machine Processing (Cutters & Prism Infuser)
        speed_step = jnp.where(overdrive_ticks > 0, jnp.int32(2), jnp.int32(1))

        # Top Cutter at (5, 1) -> outputs to Tray (6, 1)
        top_active = jnp.logical_and(cutter_input[0] == ITEM_RAW_COBALT, jnp.logical_not(cutter_jammed[0]))
        top_prog_next = jnp.where(top_active, cutter_prog[0] + speed_step, 0)
        top_done = jnp.logical_and(top_active, jnp.logical_and(top_prog_next >= 3, grid_items[1, 6] == ITEM_NONE))
        grid_items = grid_items.at[1, 6].set(jnp.where(top_done, ITEM_CUT_COBALT, grid_items[1, 6]))
        cutter_input = cutter_input.at[0].set(jnp.where(top_done, ITEM_NONE, cutter_input[0]))
        cutter_prog = cutter_prog.at[0].set(jnp.where(top_done, 0, jnp.minimum(top_prog_next, 3)))

        # Bottom Cutter at (5, 5) -> outputs to Tray (6, 5)
        bot_active = jnp.logical_and(cutter_input[1] == ITEM_RAW_RUBY, jnp.logical_not(cutter_jammed[1]))
        bot_prog_next = jnp.where(bot_active, cutter_prog[1] + speed_step, 0)
        bot_done = jnp.logical_and(bot_active, jnp.logical_and(bot_prog_next >= 3, grid_items[5, 6] == ITEM_NONE))
        grid_items = grid_items.at[5, 6].set(jnp.where(bot_done, ITEM_CUT_RUBY, grid_items[5, 6]))
        cutter_input = cutter_input.at[1].set(jnp.where(bot_done, ITEM_NONE, cutter_input[1]))
        cutter_prog = cutter_prog.at[1].set(jnp.where(bot_done, 0, jnp.minimum(bot_prog_next, 3)))

        # Prism Infuser at (7, 3): auto-fuses when BOTH slots are filled, or advances started solo infusion
        both_slots = jnp.logical_and(infuser_slots[0], infuser_slots[1])
        inf_running = jnp.logical_and(
            infuser_out == ITEM_NONE,
            jnp.logical_or(both_slots, jnp.logical_and(jnp.logical_or(infuser_slots[0], infuser_slots[1]), infuser_prog > 0)),
        )
        inf_prog_next = jnp.where(inf_running, infuser_prog + speed_step, 0)
        inf_done = jnp.logical_and(inf_running, inf_prog_next >= 3)
        produced = jnp.where(
            both_slots,
            ITEM_FUSION_CORE,
            jnp.where(infuser_slots[0], ITEM_PRISM_COBALT, ITEM_PRISM_RUBY),
        )
        infuser_out = jnp.where(inf_done, produced, infuser_out)
        infuser_slots = jnp.where(inf_done, jnp.zeros((2,), dtype=jnp.bool_), infuser_slots)
        infuser_prog = jnp.where(inf_done, jnp.int32(0), jnp.minimum(inf_prog_next, 3))

        # 4. Conveyor Belt Advancement (downstream to upstream to prevent double-stepping)
        # (a) Belt (4, 1) -> Top Cutter (5, 1)
        in_top = grid_items[1, 4]
        can_enter_top = jnp.logical_and(
            in_top != ITEM_NONE,
            jnp.logical_and(cutter_input[0] == ITEM_NONE, jnp.logical_not(cutter_jammed[0])),
        )
        wrong_top = jnp.logical_and(can_enter_top, in_top != ITEM_RAW_COBALT)
        cutter_jammed = cutter_jammed.at[0].set(jnp.where(wrong_top, True, cutter_jammed[0]))
        cutter_input = cutter_input.at[0].set(jnp.where(can_enter_top, in_top, cutter_input[0]))
        grid_items = grid_items.at[1, 4].set(jnp.where(can_enter_top, ITEM_NONE, in_top))
        reward = reward - jnp.where(wrong_top, 0.5, 0.0)

        # (b) Belt (4, 5) -> Bot Cutter (5, 5)
        in_bot = grid_items[5, 4]
        can_enter_bot = jnp.logical_and(
            in_bot != ITEM_NONE,
            jnp.logical_and(cutter_input[1] == ITEM_NONE, jnp.logical_not(cutter_jammed[1])),
        )
        wrong_bot = jnp.logical_and(can_enter_bot, in_bot != ITEM_RAW_RUBY)
        cutter_jammed = cutter_jammed.at[1].set(jnp.where(wrong_bot, True, cutter_jammed[1]))
        cutter_input = cutter_input.at[1].set(jnp.where(can_enter_bot, in_bot, cutter_input[1]))
        grid_items = grid_items.at[5, 4].set(jnp.where(can_enter_bot, ITEM_NONE, in_bot))
        reward = reward - jnp.where(wrong_bot, 0.5, 0.0)

        # (c) Center branch (3, 3) -> Center Tray (4, 3) [row=3, col=3 -> row=3, col=4]
        move_33_43 = jnp.logical_and(grid_items[3, 3] != ITEM_NONE, grid_items[3, 4] == ITEM_NONE)
        grid_items = grid_items.at[3, 4].set(jnp.where(move_33_43, grid_items[3, 3], grid_items[3, 4]))
        grid_items = grid_items.at[3, 3].set(jnp.where(move_33_43, ITEM_NONE, grid_items[3, 3]))

        # (3, 2) -> (3, 3) and (3, 4) -> (3, 3) [row=2,col=3 and row=4,col=3]
        move_top_branch = jnp.logical_and(grid_items[2, 3] != ITEM_NONE, grid_items[3, 3] == ITEM_NONE)
        grid_items = grid_items.at[3, 3].set(jnp.where(move_top_branch, grid_items[2, 3], grid_items[3, 3]))
        grid_items = grid_items.at[2, 3].set(jnp.where(move_top_branch, ITEM_NONE, grid_items[2, 3]))

        move_bot_branch = jnp.logical_and(grid_items[4, 3] != ITEM_NONE, grid_items[3, 3] == ITEM_NONE)
        grid_items = grid_items.at[3, 3].set(jnp.where(move_bot_branch, grid_items[4, 3], grid_items[3, 3]))
        grid_items = grid_items.at[4, 3].set(jnp.where(move_bot_branch, ITEM_NONE, grid_items[4, 3]))

        # (d) Diverter Top (row=1, col=3)
        div_top_item = grid_items[1, 3]
        top_to_east = jnp.logical_and(
            div_top_item != ITEM_NONE, jnp.logical_and(diverters[0] == 0, grid_items[1, 4] == ITEM_NONE)
        )
        top_to_south = jnp.logical_and(
            div_top_item != ITEM_NONE, jnp.logical_and(diverters[0] == 1, grid_items[2, 3] == ITEM_NONE)
        )
        grid_items = grid_items.at[1, 4].set(jnp.where(top_to_east, div_top_item, grid_items[1, 4]))
        grid_items = grid_items.at[2, 3].set(jnp.where(top_to_south, div_top_item, grid_items[2, 3]))
        grid_items = grid_items.at[1, 3].set(
            jnp.where(jnp.logical_or(top_to_east, top_to_south), ITEM_NONE, div_top_item)
        )

        # (e) Diverter Bot (row=5, col=3)
        div_bot_item = grid_items[5, 3]
        bot_to_east = jnp.logical_and(
            div_bot_item != ITEM_NONE, jnp.logical_and(diverters[1] == 0, grid_items[5, 4] == ITEM_NONE)
        )
        bot_to_north = jnp.logical_and(
            div_bot_item != ITEM_NONE, jnp.logical_and(diverters[1] == 1, grid_items[4, 3] == ITEM_NONE)
        )
        grid_items = grid_items.at[5, 4].set(jnp.where(bot_to_east, div_bot_item, grid_items[5, 4]))
        grid_items = grid_items.at[4, 3].set(jnp.where(bot_to_north, div_bot_item, grid_items[4, 3]))
        grid_items = grid_items.at[5, 3].set(
            jnp.where(jnp.logical_or(bot_to_east, bot_to_north), ITEM_NONE, div_bot_item)
        )

        # (f) Upstream belt segments: (2,1)->(3,1), (1,1)->(2,1), (2,5)->(3,5), (1,5)->(2,5)
        for row_idx in (1, 5):
            m23 = jnp.logical_and(grid_items[row_idx, 2] != ITEM_NONE, grid_items[row_idx, 3] == ITEM_NONE)
            grid_items = grid_items.at[row_idx, 3].set(jnp.where(m23, grid_items[row_idx, 2], grid_items[row_idx, 3]))
            grid_items = grid_items.at[row_idx, 2].set(jnp.where(m23, ITEM_NONE, grid_items[row_idx, 2]))

            m12 = jnp.logical_and(grid_items[row_idx, 1] != ITEM_NONE, grid_items[row_idx, 2] == ITEM_NONE)
            grid_items = grid_items.at[row_idx, 2].set(jnp.where(m12, grid_items[row_idx, 1], grid_items[row_idx, 2]))
            grid_items = grid_items.at[row_idx, 1].set(jnp.where(m12, ITEM_NONE, grid_items[row_idx, 1]))

        # 5. Extractor Spawns every 4 ticks (75% matching ore, 25% cross-ore to test routing!)
        next_step = state.step_count + 1
        spawn_due = (next_step % 4) == 0
        top_ore = jnp.where(jax.random.uniform(k_spawn_top) < 0.78, ITEM_RAW_COBALT, ITEM_RAW_RUBY)
        bot_ore = jnp.where(jax.random.uniform(k_spawn_bot) < 0.78, ITEM_RAW_RUBY, ITEM_RAW_COBALT)
        can_sp_top = jnp.logical_and(spawn_due, grid_items[1, 1] == ITEM_NONE)
        can_sp_bot = jnp.logical_and(spawn_due, grid_items[5, 1] == ITEM_NONE)
        grid_items = grid_items.at[1, 1].set(jnp.where(can_sp_top, top_ore, grid_items[1, 1]))
        grid_items = grid_items.at[5, 1].set(jnp.where(can_sp_bot, bot_ore, grid_items[5, 1]))

        # 6. Timers & Order Expiration
        overdrive_ticks = jnp.maximum(overdrive_ticks - 1, 0)
        overdrive_cd = jnp.maximum(overdrive_cd - 1, 0)
        order_timers = order_timers - 1
        expired = order_timers <= 0
        any_expired = jnp.any(expired)
        combo = jnp.where(any_expired, jnp.int32(0), combo)
        order_timers = jnp.where(expired, jnp.int32(48), order_timers)

        done = next_step >= self.max_steps
        next_state = WorkshopState(
            step_count=next_step,
            agent_pos=agent_pos,
            agent_dir=new_dir,
            agent_inv=agent_inv,
            grid_items=grid_items,
            diverters=diverters,
            cutter_input=cutter_input,
            cutter_prog=cutter_prog,
            cutter_jammed=cutter_jammed,
            infuser_slots=infuser_slots,
            infuser_prog=infuser_prog,
            infuser_out=infuser_out,
            orders=orders,
            order_timers=order_timers,
            overdrive_ticks=overdrive_ticks,
            overdrive_cd=overdrive_cd,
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

    def _get_obs(self, state: WorkshopState) -> dict[str, jax.Array]:
        grid_norm = state.grid_items.reshape(-1).astype(jnp.float32) / 7.0
        shared_tail = jnp.concatenate(
            [
                state.diverters.astype(jnp.float32),
                state.cutter_input.astype(jnp.float32) / 7.0,
                state.cutter_prog.astype(jnp.float32) / 3.0,
                state.cutter_jammed.astype(jnp.float32),
                state.infuser_slots.astype(jnp.float32),
                jnp.array([state.infuser_prog / 3.0, state.infuser_out / 7.0], dtype=jnp.float32),
                jax.nn.one_hot(state.orders[0] - 5, 3),
                jax.nn.one_hot(state.orders[1] - 5, 3),
                state.order_timers.astype(jnp.float32) / 50.0,
                jnp.array(
                    [
                        state.overdrive_ticks / 14.0,
                        state.overdrive_cd / 35.0,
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
                            state.agent_pos[idx, 0] / float(GRID_W - 1),
                            state.agent_pos[idx, 1] / float(GRID_H - 1),
                            state.agent_dir[idx] / 4.0,
                        ],
                        dtype=jnp.float32,
                    ),
                    jax.nn.one_hot(state.agent_inv[idx], 8),
                    jnp.array(
                        [
                            state.agent_pos[other, 0] / float(GRID_W - 1),
                            state.agent_pos[other, 1] / float(GRID_H - 1),
                            state.agent_inv[other] / 7.0,
                        ],
                        dtype=jnp.float32,
                    ),
                ]
            )
            # 70 + 14 + 24 = 108 floats
            obs_dict[name] = jnp.concatenate([grid_norm, ego, shared_tail])
        return obs_dict
