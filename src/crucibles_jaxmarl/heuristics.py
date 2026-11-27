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
from crucibles_jaxmarl.envs.fog_tactics import (
    ACTION_ATTACK,
    ACTION_DASH,
    ACTION_HARVEST,
    ACTION_SHIELD,
    ARENA_SOLID as FOG_SOLID,
    FogTacticsState,
    MAX_CARGO,
)

_WORKSHOP_SOLID_NP = np.asarray(SOLID_MASK, dtype=bool)
_COURIERS_SOLID_NP = np.asarray(ARENA_SOLID, dtype=bool)
_FOG_SOLID_NP = np.asarray(FOG_SOLID, dtype=bool)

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


def fog_tactics_heuristic_action(state: FogTacticsState, agent_idx: int) -> int:
    """Smart tactical policy for Fog Tactics agents.

    Prioritizes:
    1. Shield defense if low health under pressure.
    2. Attack visible enemies in attack range (dist_sq <= 9).
    3. Deposit minerals at friendly base depot when full or nodes exhausted.
    4. Harvest from closest active mineral node.
    5. Hunt / engage enemy units when minerals depleted.
    """
    alive = np.asarray(state.unit_alive, dtype=bool)
    if not alive[agent_idx]:
        return ACTION_NOOP

    positions = np.asarray(state.unit_pos, dtype=int)
    teams = np.asarray(state.unit_team, dtype=int)
    cargo = np.asarray(state.unit_cargo, dtype=int)
    cooldowns = np.asarray(state.unit_cooldowns, dtype=int)
    hp = np.asarray(state.unit_hp, dtype=int)
    node_pos = np.asarray(state.node_pos, dtype=int)
    node_cap = np.asarray(state.node_capacity, dtype=int)
    node_active = np.asarray(state.node_active, dtype=bool)
    base_pos = np.asarray(state.base_pos, dtype=int)

    my_pos = tuple(positions[agent_idx])
    my_team = teams[agent_idx]
    my_cargo = cargo[agent_idx]
    dash_cd, shield_cd, attack_cd = cooldowns[agent_idx]
    my_hp = hp[agent_idx]

    # Block other unit positions in pathfinding
    blocked = {tuple(positions[i]) for i in range(len(alive)) if alive[i] and i != agent_idx}

    # 1. Check enemy proximity and combat engagement
    enemy_indices = [i for i in range(len(alive)) if alive[i] and teams[i] != my_team]
    in_range_enemies = []
    for e_idx in enemy_indices:
        ex, ey = positions[e_idx]
        d2 = (my_pos[0] - ex) ** 2 + (my_pos[1] - ey) ** 2
        if d2 <= 9:  # R_ATTACK_SQ = 9
            in_range_enemies.append((d2, e_idx))

    if in_range_enemies:
        in_range_enemies.sort()
        # Shield if wounded and shield ready
        if my_hp < 70 and shield_cd == 0:
            return ACTION_SHIELD
        # Attack closest in-range enemy
        if attack_cd == 0:
            return ACTION_ATTACK

    # 2. Base Depot Banking
    active_nodes = [i for i in range(len(node_cap)) if node_active[i] and node_cap[i] > 0]
    need_deposit = (my_cargo >= MAX_CARGO) or (len(active_nodes) == 0 and my_cargo > 0)

    if need_deposit:
        fb_x, fb_y = base_pos[my_team]
        # Check if adjacent to base depot (|dx| + |dy| <= 1)
        if abs(my_pos[0] - fb_x) + abs(my_pos[1] - fb_y) <= 1:
            return ACTION_HARVEST  # Deposit
        # Move adjacent to friendly base
        base_goals = _neighbors(_FOG_SOLID_NP, fb_x, fb_y)
        return _bfs_next_step(_FOG_SOLID_NP, my_pos, base_goals, blocked)

    # 3. Mineral Node Harvesting
    if active_nodes:
        # Sort nodes by Manhattan distance to unit
        dists = [
            (abs(my_pos[0] - node_pos[n][0]) + abs(my_pos[1] - node_pos[n][1]), n)
            for n in active_nodes
        ]
        dists.sort()
        best_node = dists[0][1]
        nx, ny = node_pos[best_node]

        # If adjacent, harvest!
        if abs(my_pos[0] - nx) + abs(my_pos[1] - ny) <= 1:
            return ACTION_HARVEST

        node_goals = _neighbors(_FOG_SOLID_NP, nx, ny)
        return _bfs_next_step(_FOG_SOLID_NP, my_pos, node_goals, blocked)

    # 4. If all minerals exhausted, hunt enemy
    if enemy_indices:
        closest_enemy = min(
            enemy_indices,
            key=lambda e: abs(my_pos[0] - positions[e][0]) + abs(my_pos[1] - positions[e][1]),
        )
        ex, ey = positions[closest_enemy]
        enemy_goals = _neighbors(_FOG_SOLID_NP, ex, ey)
        return _bfs_next_step(_FOG_SOLID_NP, my_pos, enemy_goals, blocked)

    return ACTION_NOOP


# ------------------------------------------------------------------------------
# Paradigm 1: Blast Arena Heuristic Bot
# ------------------------------------------------------------------------------
from crucibles_jaxmarl.envs.blast_arena import (
    BlastArenaState,
    GRID_H as BLAST_H,
    GRID_W as BLAST_W,
    MAX_BOMBS as BLAST_MAX_BOMBS,
    STATIC_WALLS as BLAST_STATIC_WALLS,
    TILE_CRATE as BLAST_CRATE,
    TILE_EMPTY as BLAST_EMPTY,
    TILE_POWER_BOMB as BLAST_POWER_BOMB,
    TILE_POWER_RANGE as BLAST_POWER_RANGE,
    TILE_POWER_SPEED as BLAST_POWER_SPEED,
    TILE_WALL as BLAST_WALL,
)

_BLAST_STATIC_WALLS_NP = np.asarray(BLAST_STATIC_WALLS, dtype=bool)


def _blast_danger_map(
    grid: np.ndarray,
    blast_grid: np.ndarray,
    bomb_pos: np.ndarray,
    bomb_range: np.ndarray,
    bomb_active: np.ndarray,
) -> np.ndarray:
    """Computes full hazard coverage: active blast fire + projected bomb detonations."""
    danger = blast_grid > 0
    dirs = ((0, -1), (0, 1), (-1, 0), (1, 0))
    for b_idx in range(len(bomb_active)):
        if bomb_active[b_idx]:
            bx, by = int(bomb_pos[b_idx, 0]), int(bomb_pos[b_idx, 1])
            b_rng = int(bomb_range[b_idx])
            danger[by, bx] = True
            for dx, dy in dirs:
                for step in range(1, b_rng + 1):
                    nx, ny = bx + dx * step, by + dy * step
                    if 0 <= nx < BLAST_W and 0 <= ny < BLAST_H:
                        tile = grid[ny, nx]
                        if tile == BLAST_WALL:
                            break
                        danger[ny, nx] = True
                        if tile == BLAST_CRATE:
                            break
                    else:
                        break
    return danger


def blast_arena_heuristic_action(state: BlastArenaState, agent_idx: int) -> int:
    """Tactical Bomberman bot: BFS safe-haven evasion, lookahead suicide prevention,

    crate hunting, and opponent elimination.
    """
    alive = np.asarray(state.agent_alive, dtype=bool)
    if not alive[agent_idx]:
        return ACTION_NOOP

    pos = np.asarray(state.agent_pos, dtype=int)
    ax, ay = int(pos[agent_idx, 0]), int(pos[agent_idx, 1])
    ox, oy = int(pos[1 - agent_idx, 0]), int(pos[1 - agent_idx, 1])
    opp_alive = bool(alive[1 - agent_idx])

    grid = np.asarray(state.grid, dtype=int)
    blast_grid = np.asarray(state.blast_grid, dtype=int)
    bomb_pos = np.asarray(state.bomb_pos, dtype=int)
    bomb_range = np.asarray(state.bomb_range, dtype=int)
    bomb_active = np.asarray(state.bomb_active, dtype=bool)
    bombs_avail = int(state.agent_bombs_avail[agent_idx])
    my_range = int(state.agent_range[agent_idx])

    danger = _blast_danger_map(grid, blast_grid, bomb_pos, bomb_range, bomb_active)

    # Passable map: walls, crates, and active bombs (unless standing on it) are impassable
    is_solid = (grid == BLAST_WALL) | (grid == BLAST_CRATE)
    for b_idx in range(len(bomb_active)):
        if bomb_active[b_idx]:
            bx, by = int(bomb_pos[b_idx, 0]), int(bomb_pos[b_idx, 1])
            if (bx, by) != (ax, ay):
                is_solid[by, bx] = True

    moves = [
        (ACTION_UP, 0, -1),
        (ACTION_DOWN, 0, 1),
        (ACTION_LEFT, -1, 0),
        (ACTION_RIGHT, 1, 0),
    ]

    # 1. EVASION: If currently in danger, flee to nearest safe haven via BFS!
    if danger[ay, ax]:
        safe_goals = [
            (x, y)
            for y in range(BLAST_H)
            for x in range(BLAST_W)
            if not danger[y, x] and not is_solid[y, x]
        ]
        if safe_goals:
            act = _bfs_next_step(is_solid, (ax, ay), safe_goals)
            if act != ACTION_NOOP:
                return act

        # Fallback: step to any valid neighbor with lowest immediate hazard
        for act, dx, dy in moves:
            nx, ny = ax + dx, ay + dy
            if 0 <= nx < BLAST_W and 0 <= ny < BLAST_H and not is_solid[ny, nx]:
                if blast_grid[ny, nx] == 0:
                    return act
        return ACTION_NOOP

    # 2. BOMB PLACEMENT: Check if planting a bomb is advantageous and SAFE
    if bombs_avail > 0:
        # Check targets: adjacent crate or opponent in direct line of fire
        has_adj_crate = False
        for _, dx, dy in moves:
            nx, ny = ax + dx, ay + dy
            if 0 <= nx < BLAST_W and 0 <= ny < BLAST_H and grid[ny, nx] == BLAST_CRATE:
                has_adj_crate = True
                break

        opp_in_crosshair = False
        if opp_alive:
            for _, dx, dy in moves:
                for step in range(1, my_range + 1):
                    nx, ny = ax + dx * step, ay + dy * step
                    if 0 <= nx < BLAST_W and 0 <= ny < BLAST_H:
                        if grid[ny, nx] == BLAST_WALL or grid[ny, nx] == BLAST_CRATE:
                            break
                        if (nx, ny) == (ox, oy):
                            opp_in_crosshair = True
                            break
                    else:
                        break

        if has_adj_crate or opp_in_crosshair:
            # Lookahead suicide prevention: simulate bomb drop at (ax, ay)
            sim_danger = danger.copy()
            sim_danger[ay, ax] = True
            for _, dx, dy in moves:
                for step in range(1, my_range + 1):
                    nx, ny = ax + dx * step, ay + dy * step
                    if 0 <= nx < BLAST_W and 0 <= ny < BLAST_H:
                        if grid[ny, nx] == BLAST_WALL:
                            break
                        sim_danger[ny, nx] = True
                        if grid[ny, nx] == BLAST_CRATE:
                            break
                    else:
                        break

            # Check if there is an accessible safe haven from (ax, ay)
            sim_solid = is_solid.copy()
            sim_solid[ay, ax] = True
            sim_safe_goals = [
                (x, y)
                for y in range(BLAST_H)
                for x in range(BLAST_W)
                if not sim_danger[y, x] and not sim_solid[y, x]
            ]
            if sim_safe_goals:
                escape_act = _bfs_next_step(sim_solid, (ax, ay), sim_safe_goals)
                if escape_act != ACTION_NOOP:
                    return ACTION_INTERACT

    # 3. POWERUP COLLECTION: Navigate toward dropped powerups
    powerup_goals = [
        (x, y)
        for y in range(BLAST_H)
        for x in range(BLAST_W)
        if grid[y, x] in (BLAST_POWER_BOMB, BLAST_POWER_RANGE, BLAST_POWER_SPEED)
        and not danger[y, x]
        and not is_solid[y, x]
    ]
    if powerup_goals:
        act = _bfs_next_step(is_solid | danger, (ax, ay), powerup_goals)
        if act != ACTION_NOOP:
            return act

    # 4. CRATE / OPPONENT HUNTING: Move adjacent to nearest crate or opponent
    hunt_goals = []
    for y in range(BLAST_H):
        for x in range(BLAST_W):
            if grid[y, x] == BLAST_CRATE or (opp_alive and (x, y) == (ox, oy)):
                for nbr in _neighbors(is_solid | danger, x, y):
                    hunt_goals.append(nbr)

    if hunt_goals:
        act = _bfs_next_step(is_solid | danger, (ax, ay), hunt_goals)
        if act != ACTION_NOOP:
            return act

    return ACTION_NOOP


# ------------------------------------------------------------------------------
# Paradigm 2: Raycast Rovers Heuristic Bot
# ------------------------------------------------------------------------------
from crucibles_jaxmarl.envs.raycast_rovers import (
    ARENA_H as ROVERS_H,
    ARENA_W as ROVERS_W,
    LASER_RANGE as ROVERS_LASER_RANGE,
    PILLAR_CENTERS as ROVERS_PILLARS,
    PILLAR_RADII as ROVERS_RADII,
    RaycastRoversState,
)

_ROVERS_PILLARS_NP = np.asarray(ROVERS_PILLARS, dtype=float)
_ROVERS_RADII_NP = np.asarray(ROVERS_RADII, dtype=float)


def _line_intersects_pillars(p1: np.ndarray, p2: np.ndarray) -> bool:
    """Checks whether the segment [p1, p2] intersects any arena pillar."""
    d = p2 - p1
    d_len_sq = float(np.sum(d * d))
    if d_len_sq < 1e-6:
        return False
    d_unit = d / np.sqrt(d_len_sq)
    for center, radius in zip(_ROVERS_PILLARS_NP, _ROVERS_RADII_NP):
        m = p1 - center
        b = float(np.dot(m, d_unit))
        c = float(np.sum(m * m)) - float(radius * radius)
        disc = b * b - c
        if disc >= 0.0:
            t = -b - np.sqrt(disc)
            if 0.0 < t < np.sqrt(d_len_sq):
                return True
    return False


def raycast_rovers_heuristic_action(state: RaycastRoversState, agent_idx: int) -> int:
    """Artificial Potential Field (APF) dogfight bot with laser weapon engagement."""
    pos = np.asarray(state.agent_pos, dtype=float)
    my_pos = pos[agent_idx]
    opp_pos = pos[1 - agent_idx]
    theta = float(state.agent_theta[agent_idx])
    cooldown = int(state.agent_cooldown[agent_idx])

    rel_opp = opp_pos - my_pos
    dist_opp = float(np.linalg.norm(rel_opp))
    opp_angle = float(np.arctan2(rel_opp[1], rel_opp[0]))
    angle_diff = (opp_angle - theta + np.pi) % (2.0 * np.pi) - np.pi

    # 1. WEAPON ENGAGEMENT: Fire laser if facing opponent with clear line of sight
    if cooldown == 0 and dist_opp <= ROVERS_LASER_RANGE and abs(angle_diff) < 0.20:
        if not _line_intersects_pillars(my_pos, opp_pos):
            return ACTION_INTERACT

    # 2. ARTIFICIAL POTENTIAL FIELD (APF)
    # (a) Attractive force toward opponent
    k_att = 3.0
    f_att = k_att * (rel_opp / max(dist_opp, 1.0))

    # (b) Repulsive force from arena walls
    f_rep = np.zeros(2, dtype=float)
    margin_w = 3.0
    k_wall = 12.0
    if my_pos[0] < margin_w:
        f_rep[0] += k_wall * (1.0 / max(my_pos[0] - 0.5, 0.1) - 1.0 / margin_w)
    elif my_pos[0] > ROVERS_W - margin_w:
        f_rep[0] -= k_wall * (1.0 / max(ROVERS_W - 0.5 - my_pos[0], 0.1) - 1.0 / margin_w)

    if my_pos[1] < margin_w:
        f_rep[1] += k_wall * (1.0 / max(my_pos[1] - 0.5, 0.1) - 1.0 / margin_w)
    elif my_pos[1] > ROVERS_H - margin_w:
        f_rep[1] -= k_wall * (1.0 / max(ROVERS_H - 0.5 - my_pos[1], 0.1) - 1.0 / margin_w)

    # (c) Repulsive force from circular pillars
    k_pil = 10.0
    for center, radius in zip(_ROVERS_PILLARS_NP, _ROVERS_RADII_NP):
        dp = my_pos - center
        d = float(np.linalg.norm(dp))
        dist_surf = d - (radius + 0.5)
        if dist_surf < 2.5:
            f_rep += k_pil * (1.0 / max(dist_surf, 0.1) - 1.0 / 2.5) * (dp / max(d, 0.1))

    # 3. STEERING & THRUST RESOLUTION
    f_des = f_att + f_rep
    des_angle = float(np.arctan2(f_des[1], f_des[0]))
    steer_err = (des_angle - theta + np.pi) % (2.0 * np.pi) - np.pi

    if steer_err > 0.22:
        return 4  # TURN_RIGHT (increases heading theta)
    elif steer_err < -0.22:
        return 3  # TURN_LEFT (decreases heading theta)
    return 1      # FORWARD (thrust along heading)


# ------------------------------------------------------------------------------
# Paradigm 3: Orbital Tug Heuristic Bot
# ------------------------------------------------------------------------------
from crucibles_jaxmarl.envs.orbital_tug import (
    DOCK_MAX_SPEED as TUG_DOCK_MAX_SPEED,
    DOCK_RADIUS as TUG_DOCK_RADIUS,
    OrbitalTugState,
)


def orbital_tug_heuristic_action(state: OrbitalTugState, agent_idx: int) -> int:
    """Coordinated dual-tug flanking alignment and cooperative push controller."""
    cargo_pos = np.asarray(state.body_pos[2], dtype=float)
    cargo_vel = np.asarray(state.body_vel[2], dtype=float)
    cargo_speed = float(np.linalg.norm(cargo_vel))
    dock_pos = np.asarray(state.target_dock_pos, dtype=float)

    # 1. Dock vector & push direction
    dock_vec = dock_pos - cargo_pos
    dock_dist = float(np.linalg.norm(dock_vec))
    if dock_dist > 1e-4:
        dock_dir = dock_vec / dock_dist
    else:
        dock_dir = np.array([1.0, 0.0])
    push_angle = float(np.arctan2(dock_dir[1], dock_dir[0]))

    my_pos = np.asarray(state.body_pos[agent_idx], dtype=float)
    my_angle = float(state.body_angle[agent_idx])

    # 2. Symmetrical flanking perimeter targets behind cargo
    perp = np.array([-dock_dir[1], dock_dir[0]])
    lateral_sign = -1.0 if agent_idx == 0 else 1.0
    target_pos = cargo_pos - dock_dir * 1.8 + perp * (lateral_sign * 0.9)

    # 3. Flanking contact status check
    dist_to_cargo = float(np.linalg.norm(cargo_pos - my_pos))
    proj_behind = float(np.dot(my_pos - cargo_pos, dock_dir))
    in_push_position = (dist_to_cargo < 2.4) and (proj_behind < -0.5)

    if in_push_position:
        # Align heading with dock direction and push forward!
        heading_err = (push_angle - my_angle + np.pi) % (2.0 * np.pi) - np.pi
        if heading_err > 0.18:
            return ACTION_LEFT
        elif heading_err < -0.18:
            return ACTION_RIGHT

        # Coast in dock zone if approaching velocity limit
        if dock_dist <= TUG_DOCK_RADIUS and cargo_speed > 0.8:
            return ACTION_NOOP
        if dock_dist > 8.0:
            return ACTION_INTERACT  # Boost thrust
        return ACTION_UP            # Main thruster

    # 4. Maneuver toward assigned flank
    to_tgt = target_pos - my_pos
    des_angle = float(np.arctan2(to_tgt[1], to_tgt[0]))
    steer_err = (des_angle - my_angle + np.pi) % (2.0 * np.pi) - np.pi

    if steer_err > 0.20:
        return ACTION_LEFT
    elif steer_err < -0.20:
        return ACTION_RIGHT
    return ACTION_UP


# Compatibility Aliases
conveyor_workshop_heuristic_action = workshop_heuristic_action
crossbar_couriers_heuristic_action = couriers_heuristic_action


def _load_pack_heuristics() -> dict[str, object]:
    from crucibles_jaxmarl.envs.remaster_pack import PACK_HEURISTICS as H1
    from crucibles_jaxmarl.envs.platformer_pack import PACK_HEURISTICS as H2
    from crucibles_jaxmarl.envs.twinstick_pack import PACK_HEURISTICS as H3
    from crucibles_jaxmarl.envs.physics_pack import PACK_HEURISTICS as H4
    from crucibles_jaxmarl.envs.raycast_pack import PACK_HEURISTICS as H5
    from crucibles_jaxmarl.envs.three3d_pack import PACK_HEURISTICS as H6
    from crucibles_jaxmarl.envs.strategy_pack import PACK_HEURISTICS as H7

    return {**H1, **H2, **H3, **H4, **H5, **H6, **H7}


_FLAGSHIP_HEURISTICS = {
    "conveyor_workshop_v2": workshop_heuristic_action,
    "crossbar_couriers_v2": couriers_heuristic_action,
    "blast_arena_v2": blast_arena_heuristic_action,
    "raycast_rovers_v2": raycast_rovers_heuristic_action,
    "orbital_tug_v2": orbital_tug_heuristic_action,
    "fog_tactics_v2": fog_tactics_heuristic_action,
}


def select_heuristic_action(env_id: str, state, agent_idx: int, key=None):
    """Unified heuristic action dispatcher covering all 32 Crucibles environments."""
    if env_id in _FLAGSHIP_HEURISTICS:
        return _FLAGSHIP_HEURISTICS[env_id](state, agent_idx)
    pack_map = _load_pack_heuristics()
    if env_id in pack_map:
        import jax

        k = jax.random.PRNGKey(0) if key is None else key
        return pack_map[env_id](state, agent_idx, k)  # type: ignore[operator]
    raise ValueError(f"No heuristic registered for '{env_id}'")



