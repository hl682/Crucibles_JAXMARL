"""Smart cooperative heuristic partner policies for Crucibles_JAXMARL v2.

Used for Python baseline evaluation, trajectory sanity checks, and parity with
the Web Arcade's built-in 1P + Smart AI Partner mode.
"""

from __future__ import annotations

from collections import deque
import numpy as np

from crucibles_jaxmarl.core import (
    ACTION_DOWN,
    ACTION_INTERACT,
    ACTION_LEFT,
    ACTION_NOOP,
    ACTION_RIGHT,
    ACTION_UP,
)
from crucibles_jaxmarl.envs.conveyor_workshop import (
    GRID_H,
    GRID_W,
    ITEM_CUT_COBALT,
    ITEM_CUT_RUBY,
    ITEM_FUSION_CORE,
    ITEM_NONE,
    ITEM_PRISM_COBALT,
    ITEM_PRISM_RUBY,
    ITEM_RAW_COBALT,
    ITEM_RAW_RUBY,
    SOLID_MASK,
    WorkshopState,
)
from crucibles_jaxmarl.envs.crossbar_couriers import (
    ARENA_H,
    ARENA_SOLID,
    ARENA_W,
    C_ITEM_CRYO,
    C_ITEM_HOLO,
    C_ITEM_NONE,
    C_ITEM_PARCEL_AMBER,
    C_ITEM_PARCEL_CYAN,
    C_ITEM_PARCEL_VIOLET,
    C_ITEM_VOLT,
    CouriersState,
)

_WORKSHOP_SOLID_NP = np.asarray(SOLID_MASK, dtype=bool)
_COURIERS_SOLID_NP = np.asarray(ARENA_SOLID, dtype=bool)

_PARCEL_RECIPES = {
    C_ITEM_PARCEL_CYAN: (C_ITEM_VOLT, C_ITEM_CRYO),
    C_ITEM_PARCEL_VIOLET: (C_ITEM_CRYO, C_ITEM_HOLO),
    C_ITEM_PARCEL_AMBER: (C_ITEM_VOLT, C_ITEM_HOLO),
}


def _bfs_next_step(
    solid: np.ndarray,
    start: tuple[int, int],
    goals: list[tuple[int, int]],
    blocked: set[tuple[int, int]] | None = None,
) -> int:
    if not goals:
        return ACTION_NOOP
    goal_set = set(goals)
    if start in goal_set:
        return ACTION_NOOP
    h, w = solid.shape
    blocked = blocked or set()
    q: deque[tuple[int, int, int]] = deque()
    visited = {start}
    moves = [
        (ACTION_UP, 0, -1),
        (ACTION_DOWN, 0, 1),
        (ACTION_LEFT, -1, 0),
        (ACTION_RIGHT, 1, 0),
    ]
    for act, dx, dy in moves:
        nx, ny = start[0] + dx, start[1] + dy
        if 0 <= nx < w and 0 <= ny < h and not solid[ny, nx] and (nx, ny) not in blocked:
            if (nx, ny) in goal_set:
                return act
            visited.add((nx, ny))
            q.append((nx, ny, act))

    while q:
        cx, cy, first_act = q.popleft()
        for _, dx, dy in moves:
            nx, ny = cx + dx, cy + dy
            if 0 <= nx < w and 0 <= ny < h and not solid[ny, nx] and (nx, ny) not in visited and (nx, ny) not in blocked:
                if (nx, ny) in goal_set:
                    return first_act
                visited.add((nx, ny))
                q.append((nx, ny, first_act))
    return ACTION_NOOP


def _neighbors(solid: np.ndarray, tx: int, ty: int) -> list[tuple[int, int]]:
    h, w = solid.shape
    out: list[tuple[int, int]] = []
    for dx, dy in ((0, -1), (0, 1), (-1, 0), (1, 0)):
        nx, ny = tx + dx, ty + dy
        if 0 <= nx < w and 0 <= ny < h and not solid[ny, nx]:
            out.append((nx, ny))
    return out


def workshop_heuristic_action(state: WorkshopState, agent_idx: int) -> int:
    """Cooperative engineer policy for Conveyor Workshop."""
    pos = np.asarray(state.agent_pos, dtype=int)
    ax, ay = int(pos[agent_idx, 0]), int(pos[agent_idx, 1])
    ox, oy = int(pos[1 - agent_idx, 0]), int(pos[1 - agent_idx, 1])
    held = int(state.agent_inv[agent_idx])
    grid = np.asarray(state.grid_items, dtype=int)
    orders = [int(state.orders[0]), int(state.orders[1])]
    diverters = [bool(state.diverters[0]), bool(state.diverters[1])]
    jammed = [bool(state.cutter_jammed[0]), bool(state.cutter_jammed[1])]
    inf_slots = [bool(state.infuser_slots[0]), bool(state.infuser_slots[1])]
    inf_out = int(state.infuser_out)
    inf_prog = int(state.infuser_prog)

    blocked = {(ox, oy)}

    def move_or_interact(tx: int, ty: int, stand_directly: bool = False) -> int:
        if stand_directly:
            if (ax, ay) == (tx, ty):
                return ACTION_INTERACT
            return _bfs_next_step(_WORKSHOP_SOLID_NP, (ax, ay), [(tx, ty)], blocked)
        if abs(ax - tx) + abs(ay - ty) <= 1:
            return ACTION_INTERACT
        return _bfs_next_step(_WORKSHOP_SOLID_NP, (ax, ay), _neighbors(_WORKSHOP_SOLID_NP, tx, ty), blocked)

    # 1. If holding an item that directly fulfills a Dispatch Pod order, deliver immediately!
    if held in orders:
        if held == orders[0]:
            return move_or_interact(9, 1)
        return move_or_interact(9, 5)

    # 2. If holding a cut gem (CUT_COBALT or CUT_RUBY), load it into Prism Infuser (7, 3)
    if held in (ITEM_CUT_COBALT, ITEM_CUT_RUBY):
        slot_idx = 0 if held == ITEM_CUT_COBALT else 1
        if inf_out == ITEM_NONE and inf_prog == 0 and not inf_slots[slot_idx]:
            return move_or_interact(7, 3)
        if inf_out != ITEM_NONE:
            return move_or_interact(7, 0)  # dispose excess so we can clear infuser

    # 3. If holding raw ore, feed matching Cutter ONLY if cutter is empty & ready; otherwise dispose!
    if held == ITEM_RAW_COBALT:
        if not jammed[0] and int(state.cutter_input[0]) == ITEM_NONE and grid[1, 6] == ITEM_NONE:
            return move_or_interact(5, 1)
        return move_or_interact(7, 0)
    if held == ITEM_RAW_RUBY:
        if not jammed[1] and int(state.cutter_input[1]) == ITEM_NONE and grid[5, 6] == ITEM_NONE:
            return move_or_interact(5, 5)
        return move_or_interact(7, 0)

    # 4. If holding non-matching prism crystal, dispose at Incinerator (7, 0)
    if held != ITEM_NONE:
        return move_or_interact(7, 0)

    # --- Hands are empty (held == ITEM_NONE) ---
    # 5. Unjam cutters first!
    if jammed[0] and (agent_idx == 0 or not jammed[1]):
        return move_or_interact(5, 1)
    if jammed[1]:
        return move_or_interact(5, 5)

    # 6. Pick up finished product from Prism Infuser (7, 3), or trigger solo prism if an active order wants it!
    if inf_out != ITEM_NONE:
        return move_or_interact(7, 3)
    if inf_prog == 0 and inf_slots[0] and not inf_slots[1] and (ITEM_PRISM_COBALT in orders) and (ITEM_FUSION_CORE not in orders):
        return move_or_interact(7, 3)
    if inf_prog == 0 and inf_slots[1] and not inf_slots[0] and (ITEM_PRISM_RUBY in orders) and (ITEM_FUSION_CORE not in orders):
        return move_or_interact(7, 3)

    # 7. Grab cut gems from Output Trays (6, 1) or (6, 5) whenever Infuser is ready for them (priority over belt routing!)
    if grid[1, 6] == ITEM_CUT_COBALT and not inf_slots[0] and inf_out == ITEM_NONE and inf_prog == 0 and (agent_idx == 0 or grid[5, 6] != ITEM_CUT_RUBY or inf_slots[1]):
        return move_or_interact(6, 1, stand_directly=True)
    if grid[5, 6] == ITEM_CUT_RUBY and not inf_slots[1] and inf_out == ITEM_NONE and inf_prog == 0 and (agent_idx == 1 or grid[1, 6] != ITEM_CUT_COBALT or inf_slots[0]):
        return move_or_interact(6, 5, stand_directly=True)

    # 8. Flip diverters when stray ore approaches on row 1 or row 5!
    top_stray = grid[1, 2] == ITEM_RAW_RUBY or grid[1, 3] == ITEM_RAW_RUBY
    if agent_idx == 0 and top_stray != diverters[0]:
        return move_or_interact(3, 1)
    bot_stray = grid[5, 2] == ITEM_RAW_COBALT or grid[5, 3] == ITEM_RAW_COBALT
    if agent_idx == 1 and bot_stray != diverters[1]:
        return move_or_interact(3, 5)

    # 9. Clear diverted raw ore from center tray (4, 3)
    if grid[3, 4] != ITEM_NONE:
        return move_or_interact(4, 3, stand_directly=True)

    # 10. Trigger Overdrive Pad (7, 6) if inactive and Infuser is charging
    if int(state.overdrive_cd) == 0 and inf_prog > 0 and agent_idx == 1:
        return move_or_interact(7, 6)

    home = (4, 2) if agent_idx == 0 else (6, 4)
    return _bfs_next_step(_WORKSHOP_SOLID_NP, (ax, ay), [home], blocked)


def couriers_heuristic_action(state: CouriersState, agent_idx: int) -> int:
    """Dynamic role-splitting cooperative policy for Crossbar Couriers.

    - Whichever courier is on the Left (x < 5) packs needed parcels and places them
      on the Center Relay Counter (5, 3).
    - Whichever courier is on the Right (x > 5) picks sealed parcels off the Relay
      Counter (5, 3) and delivers them to the matching Express Chute!
    """
    pos = np.asarray(state.agent_pos, dtype=int)
    ax, ay = int(pos[agent_idx, 0]), int(pos[agent_idx, 1])
    ox, oy = int(pos[1 - agent_idx, 0]), int(pos[1 - agent_idx, 1])
    held = int(state.agent_inv[agent_idx])
    floor = np.asarray(state.floor_items, dtype=int)
    bench_slot = [int(state.bench_slot[0]), int(state.bench_slot[1])]
    bench_out = [int(state.bench_out[0]), int(state.bench_out[1])]
    orders = [int(state.orders[0]), int(state.orders[1]), int(state.orders[2])]
    timers = [int(state.order_timers[0]), int(state.order_timers[1]), int(state.order_timers[2])]
    drone_y = [int(state.drone_y[0]), int(state.drone_y[1])]
    emp_timer = int(state.emp_timer)

    # Avoid partner + active patrol drones
    blocked = {(ox, oy)}
    if emp_timer == 0:
        blocked.add((4, drone_y[0]))
        blocked.add((6, drone_y[1]))
        if int(state.laser_phase) < 3:
            blocked.add((5, 1))
            blocked.add((5, 5))

    def move_adj_or_interact(tx: int, ty: int, side_filter: str | None = None) -> int:
        if abs(ax - tx) + abs(ay - ty) <= 1:
            return ACTION_INTERACT
        nbrs = _neighbors(_COURIERS_SOLID_NP, tx, ty)
        if side_filter == "left":
            nbrs = [p for p in nbrs if p[0] < 5]
        elif side_filter == "right":
            nbrs = [p for p in nbrs if p[0] > 5]
        act = _bfs_next_step(_COURIERS_SOLID_NP, (ax, ay), nbrs, blocked)
        if act == ACTION_NOOP and len(blocked) > 1:
            # Wait safely if drone temporarily blocks the corridor
            return ACTION_NOOP
        return act

    # Most urgent order index
    urgent_order_idxs = sorted(range(3), key=lambda i: timers[i])
    target_parcel = orders[urgent_order_idxs[0]]

    on_right = ax > 5 or (ax == 5 and ox < 5)

    if on_right:
        # RIGHT-ZONE RUNNER: pick up parcels from Relay Counter (5, 3) and deliver to Chutes (10, 1/3/5)
        chute_coords = [(10, 1), (10, 3), (10, 5)]
        if held >= C_ITEM_PARCEL_CYAN:
            for i in urgent_order_idxs:
                if orders[i] == held:
                    cx, cy = chute_coords[i]
                    return move_adj_or_interact(cx, cy, side_filter="right")
            # Drop non-matching parcel on safe corner (8, 1)
            if (ax, ay) != (8, 1):
                return _bfs_next_step(_COURIERS_SOLID_NP, (ax, ay), [(8, 1)], blocked)
            return ACTION_INTERACT

        # Check if Relay Counter (row=3, col=5) has a parcel ready!
        if floor[3, 5] >= C_ITEM_PARCEL_CYAN and held == C_ITEM_NONE:
            return move_adj_or_interact(5, 3, side_filter="right")

        # Check if a dropped parcel on the right matches an active order
        for i in urgent_order_idxs:
            req = orders[i]
            ys, xs = np.where(floor == req)
            for ry, rx in zip(ys, xs):
                if rx > 5:
                    if (ax, ay) == (int(rx), int(ry)):
                        return ACTION_INTERACT
                    return _bfs_next_step(_COURIERS_SOLID_NP, (ax, ay), [(int(rx), int(ry))], blocked)

        # If partner is crossing crossbar on Left and EMP is off, step on Right EMP Pad (7, 5)!
        if ox >= 4 and oy in (1, 5) and emp_timer <= 1:
            return _bfs_next_step(_COURIERS_SOLID_NP, (ax, ay), [(7, 5)], blocked)

        # Standby near Relay Counter at (7, 3) safe from column-6 drone
        return _bfs_next_step(_COURIERS_SOLID_NP, (ax, ay), [(7, 3)], blocked)

    # LEFT-ZONE PACKER: craft urgent parcels on Bench 0 (2, 2) / Bench 1 (2, 4) and pass to Relay (5, 3)
    if held >= C_ITEM_PARCEL_CYAN:
        if floor[3, 5] == C_ITEM_NONE:
            return move_adj_or_interact(5, 3, side_filter="left")
        # If Relay Counter is occupied and partner is ALSO on the left, cross via safe gate to deliver!
        if ox < 5:
            if emp_timer == 0 and int(state.laser_phase) < 3:
                return _bfs_next_step(_COURIERS_SOLID_NP, (ax, ay), [(3, 1)], blocked)
            return _bfs_next_step(_COURIERS_SOLID_NP, (ax, ay), [(6, 3)], blocked)
        return _bfs_next_step(_COURIERS_SOLID_NP, (ax, ay), [(3, 3)], blocked)

    # Pick up finished parcel from either Packing Bench
    if held == C_ITEM_NONE:
        if bench_out[0] != C_ITEM_NONE:
            return move_adj_or_interact(2, 2, side_filter="left")
        if bench_out[1] != C_ITEM_NONE:
            return move_adj_or_interact(2, 4, side_filter="left")

    ing_a, ing_b = _PARCEL_RECIPES[target_parcel]
    disp_coords = {
        C_ITEM_VOLT: (0, 1),
        C_ITEM_CRYO: (0, 3),
        C_ITEM_HOLO: (0, 5),
    }

    # Use Top Bench (2, 2) primarily
    slot0 = bench_slot[0]
    if slot0 == C_ITEM_NONE:
        if held in (ing_a, ing_b):
            return move_adj_or_interact(2, 2, side_filter="left")
        if held == C_ITEM_NONE:
            dx, dy = disp_coords[ing_a]
            return move_adj_or_interact(dx, dy, side_filter="left")
        # Put other raw ingredient into Bottom Bench (2, 4)
        return move_adj_or_interact(2, 4, side_filter="left")
    else:
        needed_second = ing_b if slot0 == ing_a else (ing_a if slot0 == ing_b else (C_ITEM_CRYO if slot0 == C_ITEM_VOLT else C_ITEM_VOLT))
        if held == needed_second:
            return move_adj_or_interact(2, 2, side_filter="left")
        if held == C_ITEM_NONE:
            dx, dy = disp_coords[needed_second]
            return move_adj_or_interact(dx, dy, side_filter="left")
        return move_adj_or_interact(2, 4, side_filter="left")
