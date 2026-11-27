"""Crucibles v2 / Batch 5 - raycasting pack (4 two-player pure-JAX games).

Environments
============
* ``corridor_lasertag_3d``  - 1v1 PvP first-person laser tag in a symmetric maze (zero-sum).
* ``vault_heist_3d``        - co-op: Hacker opens laser gates, Carrier steals the core past sentries.
* ``echo_bats_3d``          - co-op: pitch-dark cavern, echolocation pulses, reunite on the exit pad.
* ``prism_heist_25d``       - co-op top-down optics: laser emitter + 45-degree mirrors/splitters.

Shared action encoding (all four games) -- ``Discrete(60)``::

    a = move + 5 * turn + 15 * primary + 30 * secondary
    move    : 0 none, 1 forward, 2 back, 3 strafe-left, 4 strafe-right
    turn    : 0 none, 1 turn-left (theta -= TURN_RATE), 2 turn-right (theta += TURN_RATE)
    primary : 0/1  (shoot / interact-hold / pulse / pick-or-place)
    secondary: 0/1 (sprint / -- / chirp / coarse-rotate)

Coordinates: tile units, x right, y DOWN, heading ``theta`` points to ``(cos, sin)``; increasing theta turns
clockwise on screen. "left" strafe vector = ``(sin theta, -cos theta)``.

``prism_heist_25d`` re-interprets the same integer per role (documented in the class docstring).

Raycasting core: fixed-iteration grid DDA (``jax.lax.fori_loop``) over a 16x16 tile map, 64 rays per agent in a
60-degree field of view, returning wall distance + wall type per ray. Observations contain the ray distances,
wall-type codes and an "entity-on-ray" channel (the first-person view the RL agent sees).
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

# --------------------------------------------------------------------------------------
# Shared constants
# --------------------------------------------------------------------------------------
MAP_N = 16
N_RAYS = 64
FOV = float(np.pi / 3.0)
MAX_DIST = 16.0
DDA_ITERS = 24
NUM_ACTIONS = 60

MOVE_FWD = 0.085
MOVE_BACK = 0.06
MOVE_STRAFE = 0.07
TURN_RATE = 0.07
RADIUS = 0.22
MAX_STEPS = 1500

RAY_OFFSETS = jnp.asarray(np.linspace(-FOV / 2.0, FOV / 2.0, N_RAYS), dtype=jnp.float32)
RING_ANGLES = jnp.asarray(np.linspace(0.0, 2.0 * np.pi, N_RAYS, endpoint=False), dtype=jnp.float32)
TURN_TAB = jnp.asarray([0.0, -TURN_RATE, TURN_RATE], dtype=jnp.float32)
_NB_X = jnp.asarray([1, -1, 0, 0], dtype=jnp.int32)
_NB_Y = jnp.asarray([0, 0, 1, -1], dtype=jnp.int32)


def _register(cls):
    """Freeze + register a state dataclass as a JAX pytree (same pattern as orbital_tug)."""
    cls = dataclass(frozen=True)(cls)
    names = [f.name for f in dataclasses.fields(cls)]

    def tree_flatten(self):
        return tuple(getattr(self, n) for n in names), None

    @classmethod
    def tree_unflatten(klass, aux, children):
        return klass(*children)

    cls.tree_flatten = tree_flatten
    cls.tree_unflatten = tree_unflatten
    return jax.tree_util.register_pytree_node_class(cls)


# --------------------------------------------------------------------------------------
# Map utilities (numpy, import-time)
# --------------------------------------------------------------------------------------
def _parse_map(rows: list[str]):
    assert len(rows) == MAP_N, "map must have 16 rows"
    grid = np.zeros((MAP_N, MAP_N), np.int32)
    markers: dict[str, list[tuple[int, int]]] = {}
    for y, row in enumerate(rows):
        assert len(row) == MAP_N, f"row {y} has length {len(row)}"
        for x, ch in enumerate(row):
            if ch == "#":
                grid[y, x] = 1
            elif ch == "+":
                grid[y, x] = 2
            elif ch in "12":
                grid[y, x] = 3
                markers.setdefault(ch, []).append((x, y))
            elif ch != ".":
                markers.setdefault(ch, []).append((x, y))
    return grid, markers


def _all_pairs(grid: np.ndarray) -> np.ndarray:
    """(256, 256) BFS step-distance table; gates (code 3) are treated as passable."""
    n = MAP_N
    passable = (grid == 0) | (grid == 3)
    table = np.full((n * n, n * n), 999.0, np.float32)
    for g in range(n * n):
        gy, gx = divmod(g, n)
        if not passable[gy, gx]:
            continue
        table[g, g] = 0.0
        frontier = [(gx, gy)]
        d = 0
        while frontier:
            d += 1
            nxt = []
            for x, y in frontier:
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    nx, ny = x + dx, y + dy
                    if 0 <= nx < n and 0 <= ny < n and passable[ny, nx] and table[g, ny * n + nx] > d:
                        table[g, ny * n + nx] = d
                        nxt.append((nx, ny))
            frontier = nxt
    return table


def _centers(cells: list[tuple[int, int]]) -> np.ndarray:
    return np.asarray([[x + 0.5, y + 0.5] for x, y in cells], np.float32)


# --------------------------------------------------------------------------------------
# Raycasting core (pure jnp)
# --------------------------------------------------------------------------------------
def _wrap(a):
    return jnp.arctan2(jnp.sin(a), jnp.cos(a))


def _dir(theta):
    return jnp.stack([jnp.cos(theta), jnp.sin(theta)], axis=-1)


def _cast_dir(grid: jax.Array, origin: jax.Array, d: jax.Array):
    """Grid DDA from ``origin`` along unit vector ``d``.

    Returns ``(dist, code, side, cell)``: Euclidean wall distance (clipped to MAX_DIST), wall type code
    (0 none, 1 wall, 2 accent wall, 3 laser gate), hit side (0 = x face, 1 = y face), flattened cell index.
    """
    dx = jnp.where(jnp.abs(d[0]) < 1e-6, 1e-6, d[0])
    dy = jnp.where(jnp.abs(d[1]) < 1e-6, 1e-6, d[1])
    ddx = jnp.abs(1.0 / dx)
    ddy = jnp.abs(1.0 / dy)
    mx0 = jnp.floor(origin[0]).astype(jnp.int32)
    my0 = jnp.floor(origin[1]).astype(jnp.int32)
    sx = jnp.where(dx < 0, -1, 1).astype(jnp.int32)
    sy = jnp.where(dy < 0, -1, 1).astype(jnp.int32)
    sdx0 = jnp.where(dx < 0, (origin[0] - mx0) * ddx, (mx0 + 1.0 - origin[0]) * ddx)
    sdy0 = jnp.where(dy < 0, (origin[1] - my0) * ddy, (my0 + 1.0 - origin[1]) * ddy)

    def body(_, c):
        mx, my, sdx, sdy, hit, dist, code, side, cell = c
        take_x = sdx < sdy
        t = jnp.where(take_x, sdx, sdy)
        mx = mx + jnp.where(take_x, sx, 0)
        my = my + jnp.where(take_x, 0, sy)
        sdx = sdx + jnp.where(take_x, ddx, 0.0)
        sdy = sdy + jnp.where(take_x, 0.0, ddy)
        inb = (mx >= 0) & (mx < MAP_N) & (my >= 0) & (my < MAP_N)
        cx = jnp.clip(mx, 0, MAP_N - 1)
        cy = jnp.clip(my, 0, MAP_N - 1)
        cd = jnp.where(inb, grid[cy, cx], 1)
        now = (cd > 0) & (~hit)
        dist = jnp.where(now, t, dist)
        code = jnp.where(now, cd, code)
        side = jnp.where(now, jnp.where(take_x, 0, 1), side)
        cell = jnp.where(now, cy * MAP_N + cx, cell)
        return mx, my, sdx, sdy, hit | now, dist, code, side, cell

    init = (
        mx0,
        my0,
        sdx0.astype(jnp.float32),
        sdy0.astype(jnp.float32),
        jnp.bool_(False),
        jnp.float32(MAX_DIST),
        jnp.int32(0),
        jnp.int32(0),
        jnp.int32(0),
    )
    out = jax.lax.fori_loop(0, DDA_ITERS, body, init)
    hit, dist, code, side, cell = out[4], out[5], out[6], out[7], out[8]
    dist = jnp.minimum(dist, MAX_DIST)
    code = jnp.where(hit & (dist < MAX_DIST - 1e-3), code, 0)
    return dist, code, side, cell


def _cast_fov(grid, pos, theta):
    dirs = _dir(theta + RAY_OFFSETS)
    return jax.vmap(_cast_dir, in_axes=(None, None, 0))(grid, pos, dirs)


def _cast_ring(grid, pos):
    dirs = _dir(RING_ANGLES)
    return jax.vmap(_cast_dir, in_axes=(None, None, 0))(grid, pos, dirs)


def _visible(grid, a, b):
    """True when segment a->b is not blocked by a wall."""
    rel = b - a
    d = jnp.sqrt(jnp.sum(rel * rel)) + 1e-6
    wd = _cast_dir(grid, a, rel / d)[0]
    return wd >= jnp.minimum(d, MAX_DIST) - 0.08


def _entity_rays(pos, theta, epos, radius, wall_dist):
    """(64,) float: 1 where the entity (circle) is on a FOV ray in front of the wall."""
    rel = epos - pos
    dist = jnp.sqrt(jnp.sum(rel * rel)) + 1e-6
    bearing = jnp.arctan2(rel[1], rel[0]) - theta
    dphi = bearing - RAY_OFFSETS
    along = dist * jnp.cos(dphi)
    perp = dist * jnp.abs(jnp.sin(dphi))
    return ((along > 0.0) & (perp < radius) & (along < wall_dist + 0.1)).astype(jnp.float32)


def _free(grid, p):
    xs = jnp.asarray([-RADIUS, RADIUS, -RADIUS, RADIUS], jnp.float32)
    ys = jnp.asarray([-RADIUS, -RADIUS, RADIUS, RADIUS], jnp.float32)
    cx = jnp.clip(jnp.floor(p[0] + xs).astype(jnp.int32), 0, MAP_N - 1)
    cy = jnp.clip(jnp.floor(p[1] + ys).astype(jnp.int32), 0, MAP_N - 1)
    return ~jnp.any(grid[cy, cx] > 0)


def _try_move(grid, pos, delta):
    stuck = ~_free(grid, pos)
    nx = pos.at[0].add(delta[0])
    pos = jnp.where(_free(grid, nx) | stuck, nx, pos)
    ny = pos.at[1].add(delta[1])
    pos = jnp.where(_free(grid, ny) | stuck, ny, pos)
    return pos


def _decode(a):
    a = jnp.asarray(a, jnp.int32)
    return a % 5, (a // 5) % 3, (a // 15) % 2, (a // 30) % 2


def _encode(move, turn, pri, sec):
    return (
        jnp.asarray(move, jnp.int32)
        + 5 * jnp.asarray(turn, jnp.int32)
        + 15 * jnp.asarray(pri, jnp.int32)
        + 30 * jnp.asarray(sec, jnp.int32)
    )


def _move_delta(theta, move):
    f = jnp.stack([jnp.cos(theta), jnp.sin(theta)])
    l = jnp.stack([jnp.sin(theta), -jnp.cos(theta)])
    tab = jnp.stack([f * 0.0, f * MOVE_FWD, -f * MOVE_BACK, l * MOVE_STRAFE, -l * MOVE_STRAFE])
    return tab[move]


def _rel_feats(pos, theta, target):
    rel = target - pos
    d = jnp.sqrt(jnp.sum(rel * rel)) + 1e-6
    b = jnp.arctan2(rel[1], rel[0]) - theta
    return jnp.stack([jnp.cos(b), jnp.sin(b), jnp.minimum(d / MAX_DIST, 1.0)])


def _fov_channels(grid, pos, theta):
    d, code, side, cell = _cast_fov(grid, pos, theta)
    return d, code, side, cell


def _waypoint(table, pos, goal_pos):
    """Next cell centre on the shortest path from ``pos`` to ``goal_pos`` (4-neighbour BFS table)."""
    cx = jnp.clip(jnp.floor(pos[0]).astype(jnp.int32), 0, MAP_N - 1)
    cy = jnp.clip(jnp.floor(pos[1]).astype(jnp.int32), 0, MAP_N - 1)
    gx = jnp.clip(jnp.floor(goal_pos[0]).astype(jnp.int32), 0, MAP_N - 1)
    gy = jnp.clip(jnp.floor(goal_pos[1]).astype(jnp.int32), 0, MAP_N - 1)
    field = table[gy * MAP_N + gx]
    ncx = jnp.clip(cx + _NB_X, 0, MAP_N - 1)
    ncy = jnp.clip(cy + _NB_Y, 0, MAP_N - 1)
    vals = field[ncy * MAP_N + ncx]
    here = field[cy * MAP_N + cx]
    best = jnp.argmin(vals)
    better = vals[best] < here
    wp = jnp.where(better, jnp.stack([ncx[best] + 0.5, ncy[best] + 0.5]).astype(jnp.float32), goal_pos)
    return wp


def _fpv_drive(pos, theta, wp, fwd_if_aligned=True):
    """Return (move, turn, err) steering an FPV agent toward waypoint ``wp``."""
    rel = wp - pos
    err = _wrap(jnp.arctan2(rel[1], rel[0]) - theta)
    th = TURN_RATE * 0.5 + 0.004
    turn = jnp.where(err > th, 2, jnp.where(err < -th, 1, 0)).astype(jnp.int32)
    dist = jnp.sqrt(jnp.sum(rel * rel))
    move = jnp.where((jnp.abs(err) < 0.55) & (dist > 0.05), 1, 0).astype(jnp.int32)
    return move, turn, err


def _f32(x):
    return jnp.asarray(x, jnp.float32)


def _dones(done):
    return {"agent_0": done, "agent_1": done, "__all__": done}


# ======================================================================================
# 1. corridor_lasertag_3d
# ======================================================================================
_LT_HALF = [
    "################",
    "#......##......#",
    "#.####.##.####.#",
    "#.#..........#.#",
    "#.#.+++..+++.#.#",
    "#...#......#...#",
    "###.#.#..#.#.###",
    "#.....#..#.....#",
]
LT_ROWS = _LT_HALF + _LT_HALF[::-1]
_lt_grid_np, _ = _parse_map(LT_ROWS)
LT_GRID = jnp.asarray(_lt_grid_np)
LT_TABLE = jnp.asarray(_all_pairs(_lt_grid_np))
LT_SPAWN = jnp.asarray([[1.5, 7.5], [14.5, 8.5]], jnp.float32)
LT_SPAWN_TH = jnp.asarray([0.0, np.pi], jnp.float32)
LT_PICK_POS = jnp.asarray([[7.5, 3.5], [8.5, 12.5], [3.5, 5.5], [12.5, 10.5]], jnp.float32)
LT_PICK_TYPE = jnp.asarray([0, 0, 1, 1], jnp.int32)  # 0 heal, 1 rapid
LT_HP = 5
LT_CD = 14
LT_CD_RAPID = 7
LT_RAPID_T = 250
LT_PROT = 40
LT_PICK_T = 300
LT_RANGE = 14.0
LT_HIT_R = 0.4
LT_SPRINT = 1.5


@_register
class LaserTagState:
    step_count: jax.Array
    pos: jax.Array  # (2,2)
    theta: jax.Array  # (2,)
    hp: jax.Array  # (2,) i32
    cooldown: jax.Array  # (2,) i32
    rapid: jax.Array  # (2,) i32
    prot: jax.Array  # (2,) i32 spawn protection
    pickup_t: jax.Array  # (4,) i32 respawn timers
    hits: jax.Array  # (2,) i32
    kills: jax.Array  # (2,) i32
    score: jax.Array  # (2,) i32  = hits + 2 * kills
    shot: jax.Array  # (2,) bool  fired this tick
    shot_hit: jax.Array  # (2,) bool
    shot_len: jax.Array  # (2,) f32


class CorridorLaserTagEnv(MultiAgentEnv[LaserTagState]):
    """First-person 1v1 laser tag (zero-sum). 60 s = 1500 steps at 40 ms.

    Action ``Discrete(60)``: ``move + 5*turn + 15*primary + 30*secondary`` (see module docstring).
    primary = fire hitscan pulse rifle (cooldown 14, rapid-fire pickup 7); secondary = sprint (x1.5 speed, no firing).
    5 HP each; a kill respawns the victim at its spawn with 40 steps of protection. score = hits + 2*kills.
    Reward agent_0 = d(score_0) - d(score_1); agent_1 = -agent_0.
    Obs (222): 64 ray dist, 64 wall code, 64 enemy-on-ray, self(6), pos(2), enemy(5), pickups(16), time(1).
    """

    OBS_DIM = 222

    def __init__(self, max_steps: int = MAX_STEPS):
        self.name = "corridor_lasertag_3d"
        self.max_steps = max_steps
        self.num_agents = 2
        self.agents = ["agent_0", "agent_1"]
        self.obs_dim = self.OBS_DIM
        self.observation_spaces = {a: Box(-1.0, 1.0, (self.obs_dim,), jnp.float32) for a in self.agents}
        self.action_spaces = {a: Discrete(NUM_ACTIONS) for a in self.agents}

    def _obs(self, s: LaserTagState):
        out = []
        for a in range(2):
            o = 1 - a
            d, code, _, _ = _cast_fov(LT_GRID, s.pos[a], s.theta[a])
            ent = _entity_rays(s.pos[a], s.theta[a], s.pos[o], 0.3, d)
            selff = jnp.stack(
                [
                    jnp.cos(s.theta[a]),
                    jnp.sin(s.theta[a]),
                    s.hp[a] / float(LT_HP),
                    s.cooldown[a] / float(LT_CD),
                    s.rapid[a] / float(LT_RAPID_T),
                    s.prot[a] / float(LT_PROT),
                ]
            )
            en = jnp.concatenate(
                [
                    _rel_feats(s.pos[a], s.theta[a], s.pos[o]),
                    jnp.stack([s.hp[o] / float(LT_HP), _visible(LT_GRID, s.pos[a], s.pos[o]).astype(jnp.float32)]),
                ]
            )
            pk = []
            for p in range(4):
                f = _rel_feats(s.pos[a], s.theta[a], LT_PICK_POS[p])
                pk.append(jnp.concatenate([(s.pickup_t[p] == 0).astype(jnp.float32)[None], f]))
            ob = jnp.concatenate(
                [
                    d / MAX_DIST,
                    code.astype(jnp.float32) / 3.0,
                    ent,
                    selff,
                    s.pos[a] / MAP_N,
                    en,
                    jnp.concatenate(pk),
                    (s.step_count / float(self.max_steps))[None],
                ]
            )
            out.append(jnp.clip(ob, -1.0, 1.0).astype(jnp.float32))
        return {"agent_0": out[0], "agent_1": out[1]}

    @partial(jax.jit, static_argnums=(0,))
    def reset(self, key):
        k1, k2 = jax.random.split(key)
        jit = jax.random.uniform(k1, (2, 2), minval=-0.15, maxval=0.15)
        thj = jax.random.uniform(k2, (2,), minval=-0.1, maxval=0.1)
        s = LaserTagState(
            step_count=jnp.int32(0),
            pos=LT_SPAWN + jit,
            theta=_wrap(LT_SPAWN_TH + thj),
            hp=jnp.full((2,), LT_HP, jnp.int32),
            cooldown=jnp.zeros((2,), jnp.int32),
            rapid=jnp.zeros((2,), jnp.int32),
            prot=jnp.zeros((2,), jnp.int32),
            pickup_t=jnp.zeros((4,), jnp.int32),
            hits=jnp.zeros((2,), jnp.int32),
            kills=jnp.zeros((2,), jnp.int32),
            score=jnp.zeros((2,), jnp.int32),
            shot=jnp.zeros((2,), jnp.bool_),
            shot_hit=jnp.zeros((2,), jnp.bool_),
            shot_len=jnp.zeros((2,), jnp.float32),
        )
        return self._obs(s), s

    @partial(jax.jit, static_argnums=(0,))
    def step_env(self, key, state: LaserTagState, actions):
        acts = jnp.stack([jnp.asarray(actions["agent_0"], jnp.int32), jnp.asarray(actions["agent_1"], jnp.int32)])
        move, turn, pri, sec = _decode(acts)
        theta = _wrap(state.theta + TURN_TAB[turn])
        sprint = sec == 1
        delta = jax.vmap(_move_delta)(theta, move) * jnp.where(sprint, LT_SPRINT, 1.0)[:, None]
        pos = jax.vmap(_try_move, in_axes=(None, 0, 0))(LT_GRID, state.pos, delta)
        # soft body collision
        rel = pos[1] - pos[0]
        dd = jnp.sqrt(jnp.sum(rel * rel)) + 1e-6
        push = rel / dd * jnp.maximum(0.0, 0.5 - dd) * 0.5
        pos = jnp.stack([_try_move(LT_GRID, pos[0], -push), _try_move(LT_GRID, pos[1], push)])

        # hitscan
        fire = (pri == 1) & (state.cooldown == 0) & (~sprint)
        dirs = _dir(theta)
        wd = jax.vmap(lambda p, d: _cast_dir(LT_GRID, p, d)[0])(pos, dirs)
        rel_e = pos[::-1] - pos
        along = jnp.sum(rel_e * dirs, axis=-1)
        perp = jnp.abs(rel_e[:, 0] * dirs[:, 1] - rel_e[:, 1] * dirs[:, 0])
        reach = jnp.minimum(wd, LT_RANGE)
        hit = fire & (along > 0.0) & (perp < LT_HIT_R) & (along < reach) & (state.prot[::-1] == 0)
        shot_len = jnp.where(fire, jnp.where(hit, along, reach), 0.0)

        hp = state.hp - hit[::-1].astype(jnp.int32)
        killed = hp <= 0
        kills = state.kills + killed[::-1].astype(jnp.int32)
        pos = jnp.where(killed[:, None], LT_SPAWN, pos)
        theta = jnp.where(killed, LT_SPAWN_TH, theta)
        hp = jnp.where(killed, LT_HP, hp)
        prot = jnp.where(killed, LT_PROT, jnp.maximum(state.prot - 1, 0))
        cooldown = jnp.where(
            fire, jnp.where(state.rapid > 0, LT_CD_RAPID, LT_CD), jnp.maximum(state.cooldown - 1, 0)
        ).astype(jnp.int32)
        rapid = jnp.maximum(state.rapid - 1, 0)

        # pickups
        avail = state.pickup_t == 0
        dist_p = jnp.sqrt(jnp.sum((pos[:, None, :] - LT_PICK_POS[None, :, :]) ** 2, axis=-1))  # (2,4)
        can = (dist_p < 0.55) & avail[None, :] & jnp.where(LT_PICK_TYPE[None, :] == 0, (hp < LT_HP)[:, None], True)
        take0 = can[0]
        take1 = can[1] & (~take0)
        take = jnp.stack([take0, take1])  # (2,4)
        heal = jnp.sum(take & (LT_PICK_TYPE[None, :] == 0), axis=-1) * 2
        hp = jnp.minimum(LT_HP, hp + heal).astype(jnp.int32)
        got_rapid = jnp.any(take & (LT_PICK_TYPE[None, :] == 1), axis=-1)
        rapid = jnp.where(got_rapid, LT_RAPID_T, rapid).astype(jnp.int32)
        pickup_t = jnp.where(take0 | take1, LT_PICK_T, jnp.maximum(state.pickup_t - 1, 0)).astype(jnp.int32)

        hits = state.hits + hit.astype(jnp.int32)
        score = hits + 2 * kills
        r0 = _f32((score[0] - state.score[0]) - (score[1] - state.score[1]))
        nxt = state.step_count + 1
        done = nxt >= self.max_steps
        ns = LaserTagState(
            step_count=nxt, pos=pos, theta=theta, hp=hp, cooldown=cooldown, rapid=rapid, prot=prot,
            pickup_t=pickup_t, hits=hits, kills=kills, score=score.astype(jnp.int32), shot=fire, shot_hit=hit,
            shot_len=shot_len.astype(jnp.float32),
        )
        info = {"score_0": score[0], "score_1": score[1], "hits_0": hits[0], "hits_1": hits[1], "hp_0": hp[0], "hp_1": hp[1]}
        return self._obs(ns), ns, {"agent_0": r0, "agent_1": -r0}, _dones(done), info


def _lt_heuristic(state: LaserTagState, idx: int, key) -> jax.Array:
    me = state.pos[idx]
    en = state.pos[1 - idx]
    th = state.theta[idx]
    rel = en - me
    dist = jnp.sqrt(jnp.sum(rel * rel)) + 1e-6
    los = _visible(LT_GRID, me, en)
    wp = _waypoint(LT_TABLE, me, en)
    # heal pickup detour when hurt
    want_heal = (state.hp[idx] <= 2) & (state.pickup_t[0] == 0) & (~los)
    wp = jnp.where(want_heal, _waypoint(LT_TABLE, me, LT_PICK_POS[0]), wp)
    target = jnp.where(los, en, wp)
    move_n, turn, err = _fpv_drive(me, th, target)
    aim_tol = jnp.arctan(0.3 / dist)
    aligned = los & (jnp.abs(err) < aim_tol) & (dist < LT_RANGE - 1.0)
    fire = aligned & (state.cooldown[idx] == 0)
    phase = ((state.step_count // 22) + idx) % 2
    strafe = jnp.where(phase == 0, 3, 4)
    move_los = jnp.where(dist > 7.0, 1, jnp.where(dist < 3.0, 2, strafe))
    move_los = jnp.where(jnp.abs(err) > 0.6, 0, move_los)
    move = jnp.where(los, move_los, move_n)
    return _encode(move, turn, fire, 0)


# ======================================================================================
# 2. vault_heist_3d
# ======================================================================================
VAULT_ROWS = [
    "################",
    "#.....#........#",
    "#.A...#..+.....#",
    "#.....#........#",
    "#.....1...C....#",
    "#.....#........#",
    "#.....#..+..B..#",
    "#############2##",
    "#############.##",
    "######.........#",
    "######..+......#",
    "######.........#",
    "######....+....#",
    "######.........#",
    "######......X..#",
    "################",
]
# fix row 7 length (13 '#' + '2' + 2 '#')
VAULT_ROWS[7] = "#############2##"
_vt_grid_np, _vt_marks = _parse_map(VAULT_ROWS)
VT_GRID = jnp.asarray(_vt_grid_np)  # gates = 3
VT_TABLE = jnp.asarray(_all_pairs(_vt_grid_np))
VT_GATES = np.asarray([_vt_marks["1"][0], _vt_marks["2"][0]], np.int32)  # (2,2) [x,y]
VT_TERM = jnp.asarray(_centers([_vt_marks["A"][0], _vt_marks["B"][0]]))
VT_CORE_HOME = jnp.asarray(_centers([_vt_marks["C"][0]])[0])
VT_EXIT = jnp.asarray(_centers([_vt_marks["X"][0]])[0])
VT_SPAWN = jnp.asarray([[2.5, 4.5], [3.5, 3.5]], jnp.float32)
VT_SPAWN_TH = jnp.asarray([0.0, 0.0], jnp.float32)
VT_HOLD_NEED = 25
VT_GATE_OPEN_T = 220
VT_TERM_R = 0.9
VT_SPOT_NEED = 12
VT_ALARM_CD = 60
VT_RANGE = 4.5
VT_HALF = 0.45
VT_SENT_A = jnp.asarray([[8.5, 1.5], [7.5, 11.5]], jnp.float32)
VT_SENT_B = jnp.asarray([[8.5, 6.5], [12.5, 11.5]], jnp.float32)
VT_SENT_BASE = jnp.asarray([0.0, np.pi / 2], jnp.float32)
VT_SENT_AMP = jnp.asarray([0.9, 0.9], jnp.float32)
VT_SENT_LEG = jnp.asarray([150.0, 130.0], jnp.float32)
VT_SENT_SWEEP = jnp.asarray([110.0, 100.0], jnp.float32)
VT_SENT_OFF = jnp.asarray([0.0, 40.0], jnp.float32)


def _vt_sentry_pose(t):
    t = jnp.asarray(t, jnp.float32)
    tt = jnp.mod(t + VT_SENT_OFF, 2.0 * VT_SENT_LEG)
    ph = tt / VT_SENT_LEG
    tri = jnp.where(ph < 1.0, ph, 2.0 - ph)
    pos = VT_SENT_A + (VT_SENT_B - VT_SENT_A) * tri[:, None]
    th = VT_SENT_BASE + VT_SENT_AMP * jnp.sin(2.0 * jnp.pi * (t + VT_SENT_OFF) / VT_SENT_SWEEP)
    return pos, th


def _vt_grid(gate_t):
    g = VT_GRID
    for k in range(2):
        g = g.at[int(VT_GATES[k][1]), int(VT_GATES[k][0])].set(jnp.where(gate_t[k] > 0, 0, 3))
    return g


def _vt_seen(grid, p, spos, sth):
    """(2,) bool: each sentry sees point p."""
    rel = p[None, :] - spos
    d = jnp.sqrt(jnp.sum(rel * rel, axis=-1)) + 1e-6
    ang = _wrap(jnp.arctan2(rel[:, 1], rel[:, 0]) - sth)
    infov = (d < VT_RANGE) & (jnp.abs(ang) < VT_HALF)
    los = jax.vmap(lambda o, r, dd: _cast_dir(grid, o, r / dd)[0] >= dd - 0.1)(spos, rel, d)
    return infov & los


@_register
class VaultState:
    step_count: jax.Array
    pos: jax.Array  # (2,2)
    theta: jax.Array  # (2,)
    gate_t: jax.Array  # (2,) i32 remaining open time
    hold: jax.Array  # (2,) i32 terminal hack progress
    has_core: jax.Array  # () bool
    core_pos: jax.Array  # (2,)
    delivered: jax.Array  # () bool
    alarms: jax.Array  # () i32
    alarm_cd: jax.Array  # () i32
    spot: jax.Array  # (2,) i32 spotted meters
    sent_pos: jax.Array  # (2,2)
    sent_th: jax.Array  # (2,)
    score: jax.Array  # () f32 team score
    hacking: jax.Array  # (2,) bool terminals being hacked right now (render)


class VaultHeistEnv(MultiAgentEnv[VaultState]):
    """Co-op first-person heist. agent_0 = Hacker, agent_1 = Carrier. 60 s = 1500 steps at 40 ms.

    Action ``Discrete(60)``: ``move + 5*turn + 15*primary + 30*secondary`` (secondary unused).
    primary (Hacker only): hold within 0.9 of a terminal for 25 steps -> its laser gate opens for 220 steps.
    Carrier auto-picks up the vault core within 0.7; being seen by a sentry (view cone 0.45 rad half-angle, range 4.5,
    line of sight, 12 accumulated steps) raises the alarm: core returns to its pedestal (60-step alarm cooldown).
    Deliver the core to the exit lift for the shared reward (10 + 5 * time left fraction); pickup +0.5, gate +0.4, alarm -0.5.
    Obs (229): 64 ray dist, 64 wall code, 64 partner/sentry-on-ray, features.
    """

    OBS_DIM = 229

    def __init__(self, max_steps: int = MAX_STEPS):
        self.name = "vault_heist_3d"
        self.max_steps = max_steps
        self.num_agents = 2
        self.agents = ["agent_0", "agent_1"]
        self.obs_dim = self.OBS_DIM
        self.observation_spaces = {a: Box(-1.0, 1.0, (self.obs_dim,), jnp.float32) for a in self.agents}
        self.action_spaces = {a: Discrete(NUM_ACTIONS) for a in self.agents}

    def _obs(self, s: VaultState):
        grid = _vt_grid(s.gate_t)
        out = []
        for a in range(2):
            o = 1 - a
            d, code, _, _ = _cast_fov(grid, s.pos[a], s.theta[a])
            ent = _entity_rays(s.pos[a], s.theta[a], s.pos[o], 0.3, d)
            for k in range(2):
                ent = jnp.maximum(ent, 0.5 * _entity_rays(s.pos[a], s.theta[a], s.sent_pos[k], 0.35, d))
            selff = jnp.concatenate(
                [jnp.stack([jnp.cos(s.theta[a]), jnp.sin(s.theta[a]), jnp.float32(1.0 - a)]), s.pos[a] / MAP_N]
            )
            partner = jnp.concatenate(
                [_rel_feats(s.pos[a], s.theta[a], s.pos[o]), _visible(grid, s.pos[a], s.pos[o]).astype(jnp.float32)[None]]
            )
            terms = []
            for k in range(2):
                terms.append(
                    jnp.concatenate(
                        [
                            jnp.stack([s.hold[k] / float(VT_HOLD_NEED), s.gate_t[k] / float(VT_GATE_OPEN_T)]),
                            _rel_feats(s.pos[a], s.theta[a], VT_TERM[k]),
                        ]
                    )
                )
            core = jnp.concatenate(
                [_rel_feats(s.pos[a], s.theta[a], s.core_pos), s.has_core.astype(jnp.float32)[None]]
            )
            ex = _rel_feats(s.pos[a], s.theta[a], VT_EXIT)
            sents = []
            for k in range(2):
                relk = s.pos[a] - s.sent_pos[k]
                face = jnp.cos(jnp.arctan2(relk[1], relk[0]) - s.sent_th[k])
                sents.append(jnp.concatenate([_rel_feats(s.pos[a], s.theta[a], s.sent_pos[k]), face[None]]))
            misc = jnp.stack(
                [
                    s.spot[a] / float(VT_SPOT_NEED),
                    s.alarm_cd / float(VT_ALARM_CD),
                    s.step_count / float(self.max_steps),
                ]
            )
            ob = jnp.concatenate(
                [d / MAX_DIST, code.astype(jnp.float32) / 3.0, ent, selff, partner, *terms, core, ex, *sents, misc]
            )
            out.append(jnp.clip(ob, -1.0, 1.0).astype(jnp.float32))
        return {"agent_0": out[0], "agent_1": out[1]}

    @partial(jax.jit, static_argnums=(0,))
    def reset(self, key):
        jit = jax.random.uniform(key, (2, 2), minval=-0.2, maxval=0.2)
        sp, st = _vt_sentry_pose(0)
        s = VaultState(
            step_count=jnp.int32(0),
            pos=VT_SPAWN + jit,
            theta=VT_SPAWN_TH,
            gate_t=jnp.zeros((2,), jnp.int32),
            hold=jnp.zeros((2,), jnp.int32),
            has_core=jnp.bool_(False),
            core_pos=VT_CORE_HOME,
            delivered=jnp.bool_(False),
            alarms=jnp.int32(0),
            alarm_cd=jnp.int32(0),
            spot=jnp.zeros((2,), jnp.int32),
            sent_pos=sp,
            sent_th=st,
            score=jnp.float32(0.0),
            hacking=jnp.zeros((2,), jnp.bool_),
        )
        return self._obs(s), s

    @partial(jax.jit, static_argnums=(0,))
    def step_env(self, key, state: VaultState, actions):
        acts = jnp.stack([jnp.asarray(actions["agent_0"], jnp.int32), jnp.asarray(actions["agent_1"], jnp.int32)])
        move, turn, pri, sec = _decode(acts)
        grid = _vt_grid(state.gate_t)
        theta = _wrap(state.theta + TURN_TAB[turn])
        delta = jax.vmap(_move_delta)(theta, move)
        pos = jax.vmap(_try_move, in_axes=(None, 0, 0))(grid, state.pos, delta)
        rel = pos[1] - pos[0]
        dd = jnp.sqrt(jnp.sum(rel * rel)) + 1e-6
        push = rel / dd * jnp.maximum(0.0, 0.5 - dd) * 0.5
        pos = jnp.stack([_try_move(grid, pos[0], -push), _try_move(grid, pos[1], push)])

        # terminals (Hacker only)
        near = jnp.sqrt(jnp.sum((pos[0][None, :] - VT_TERM) ** 2, axis=-1)) < VT_TERM_R
        holding = (pri[0] == 1) & near
        hold = jnp.where(holding, state.hold + 1, jnp.maximum(state.hold - 2, 0))
        opened = hold >= VT_HOLD_NEED
        newly = opened & (state.gate_t == 0)
        gate_t = jnp.where(opened, VT_GATE_OPEN_T, jnp.maximum(state.gate_t - 1, 0)).astype(jnp.int32)
        hold = jnp.where(opened, 0, hold).astype(jnp.int32)

        # core pickup (Carrier)
        dcore = jnp.sqrt(jnp.sum((pos[1] - VT_CORE_HOME) ** 2))
        pick = (~state.has_core) & (~state.delivered) & (dcore < 0.7)
        has_core = state.has_core | pick

        # sentries / alarm
        nxt = state.step_count + 1
        sp, st = _vt_sentry_pose(nxt)
        grid2 = _vt_grid(gate_t)
        seen = jnp.stack([jnp.any(_vt_seen(grid2, pos[a], sp, st)) for a in range(2)])
        spot = jnp.where(seen, state.spot + 1, jnp.maximum(state.spot - 1, 0))
        alarm = jnp.any(spot >= VT_SPOT_NEED) & (state.alarm_cd == 0)
        has_core = jnp.where(alarm, False, has_core)
        spot = jnp.where(alarm, 0, spot).astype(jnp.int32)
        alarm_cd = jnp.where(alarm, VT_ALARM_CD, jnp.maximum(state.alarm_cd - 1, 0)).astype(jnp.int32)
        alarms = state.alarms + alarm.astype(jnp.int32)
        core_pos = jnp.where(has_core, pos[1], VT_CORE_HOME)

        delivered = state.delivered | (has_core & (jnp.sqrt(jnp.sum((pos[1] - VT_EXIT) ** 2)) < 0.8))
        newly_delivered = delivered & (~state.delivered)

        # shaping on Carrier distance to current objective (previous objective for both distances)
        tgt = jnp.where(state.has_core, VT_EXIT, VT_CORE_HOME)

        def dist_to(p):
            c = jnp.clip(jnp.floor(p).astype(jnp.int32), 0, MAP_N - 1)
            g = jnp.clip(jnp.floor(tgt).astype(jnp.int32), 0, MAP_N - 1)
            return jnp.minimum(VT_TABLE[g[1] * MAP_N + g[0], c[1] * MAP_N + c[0]], 60.0)

        shaping = 0.04 * (dist_to(state.pos[1]) - dist_to(pos[1]))
        remaining = 1.0 - nxt / float(self.max_steps)
        reward = (
            jnp.where(newly_delivered, 10.0 + 5.0 * remaining, 0.0)
            + jnp.where(pick, 0.5, 0.0)
            + 0.4 * jnp.sum(newly.astype(jnp.float32))
            - jnp.where(alarm, 0.5, 0.0)
            + shaping
        )
        reward = _f32(reward)
        done = delivered | (nxt >= self.max_steps)
        team = state.score + reward
        ns = VaultState(
            step_count=nxt, pos=pos, theta=theta, gate_t=gate_t, hold=hold, has_core=has_core, core_pos=core_pos,
            delivered=delivered, alarms=alarms, alarm_cd=alarm_cd, spot=spot, sent_pos=sp, sent_th=st,
            score=team.astype(jnp.float32), hacking=holding,
        )
        info = {"delivered": delivered, "alarms": alarms, "team_score": team}
        return self._obs(ns), ns, {"agent_0": reward, "agent_1": reward}, _dones(done), info


def _vt_heuristic(state: VaultState, idx: int, key) -> jax.Array:
    t = state.step_count
    me = state.pos[idx]
    th = state.theta[idx]
    grid = _vt_grid(state.gate_t)

    def safe_at(p, dt):
        sp, st = _vt_sentry_pose(t + dt)
        return ~jnp.any(_vt_seen(grid, p, sp, st))

    if idx == 1:
        # Carrier: core -> exit; waits for gates / sentry windows
        goal = jnp.where(state.has_core, VT_EXIT, VT_CORE_HOME)
        wp = _waypoint(VT_TABLE, me, goal)
        move, turn, _ = _fpv_drive(me, th, wp)
        # near unopened gate: wait (the nav walks into the gate cell otherwise)
        here_safe = safe_at(me, 2)
        next_safe = safe_at(wp, 8) & safe_at(wp, 16) & safe_at(me, 8)
        wait = (~next_safe) & here_safe
        # keep the carrier from running ahead of the Hacker through gate 1 closed
        move = jnp.where(wait, 0, move)
        return _encode(move, turn, 0, 0)

    # Hacker: stay at terminal A until Carrier has crossed gate 1 (x > 6.5), then proceed to terminal B
    carrier_in = state.pos[1][0] > 6.5
    in_start = me[0] < 6.5
    need_a = (~carrier_in) | (in_start & (state.gate_t[0] == 0))
    goal = jnp.where(need_a, VT_TERM[0], VT_TERM[1])
    wp = _waypoint(VT_TABLE, me, goal)
    move, turn, _ = _fpv_drive(me, th, wp)
    at_term = jnp.sqrt(jnp.sum((me - goal) ** 2)) < 0.6
    here_safe = safe_at(me, 2)
    next_safe = safe_at(wp, 8) & safe_at(wp, 16)
    move = jnp.where(at_term | ((~next_safe) & here_safe), 0, move)
    hold = at_term & jnp.where(need_a, state.gate_t[0] < 90, state.gate_t[1] < 90)
    return _encode(move, turn, hold, 0)

# ======================================================================================
# 3. echo_bats_3d
# ======================================================================================
BATS_ROWS = [
    "################",
    "#..a#....#.....#",
    "#...#.##.#.###.#",
    "#.#.v.#..#...#.#",
    "#.#.#...v...#..#",
    "#...##.####.#.##",
    "###.#..#..#...v#",
    "#v..#.##P.#.####",
    "#...#..#..#....#",
    "#.###v.##.####.#",
    "#...#..........#",
    "#.#.####.###.#.#",
    "#.#......#.v.#.#",
    "#.######.#.###.#",
    "#......b.#.....#",
    "################",
]
_bt_grid_np, _bt_marks = _parse_map(BATS_ROWS)
BT_GRID = jnp.asarray(_bt_grid_np)
BT_TABLE = jnp.asarray(_all_pairs(_bt_grid_np))
BT_SPAWN = jnp.asarray(_centers([_bt_marks["a"][0], _bt_marks["b"][0]]))
BT_SPAWN_TH = jnp.asarray([0.0, np.pi], jnp.float32)
BT_PAD = jnp.asarray(_centers([_bt_marks["P"][0]])[0])
BT_HZ = jnp.asarray(_centers(_bt_marks["v"]))
BT_HZ_N = int(BT_HZ.shape[0])
BT_HZ_OFF = jnp.asarray([(i * 120) // BT_HZ_N for i in range(BT_HZ_N)], jnp.int32)
BT_HZ_PERIOD = 120
BT_FADE = 28.0
BT_PULSE_SPD = 0.45
BT_PULSE_CD = 15
BT_CHARGE_MAX = 3.0
BT_CHARGE_RATE = 1.0 / 80.0
BT_CHIRP_CD = 40
BT_STUN = 40
BT_PAD_R = 0.9
BT_PAD_NEED = 25
BT_WHISKER = 1.0


@_register
class BatsState:
    step_count: jax.Array
    pos: jax.Array  # (2,2)
    theta: jax.Array  # (2,)
    charge: jax.Array  # (2,) f32
    pcd: jax.Array  # (2,) i32 pulse cooldown
    page: jax.Array  # (2,) i32 steps since last pulse
    ppos: jax.Array  # (2,2) origin of last pulse
    reveal: jax.Array  # (2,256) f32 per-agent wall reveal timers
    pvis: jax.Array  # (2,) i32 partner-visible timers
    ccd: jax.Array  # (2,) i32 chirp cooldown
    stun: jax.Array  # (2,) i32
    pad_t: jax.Array  # () i32
    hz_hits: jax.Array  # () i32
    success: jax.Array  # () bool
    score: jax.Array  # () f32


def _bt_phase(t):
    return jnp.mod(jnp.asarray(t, jnp.int32) + BT_HZ_OFF, BT_HZ_PERIOD)


def _bt_hz_fall(t):
    ph = _bt_phase(t)
    return (ph >= 100) & (ph < 115)


class EchoBatsEnv(MultiAgentEnv[BatsState]):
    """Co-op pitch-dark cavern. Both agents are bats; walls are only visible ~1 s after an echo pulse.

    Action ``Discrete(60)``: ``move + 5*turn + 15*primary + 30*secondary``.
    primary = echolocation pulse (cost 1 of 3 charges, recharge 1 per 80 steps, cooldown 15): an expanding wave
    (0.45 tiles/step) lights wall cells for 28 steps after it arrives and reveals the partner for ~1 s (and the
    pulsing bat is "heard" by the partner). secondary = chirp (free, cooldown 40): partner sees you.
    Stalactites (6) drip (visible) then fall on a 120-step cycle; hit => stun 40 steps, reward -1.
    Both bats on the exit pad for 25 steps wins (shared reward 15 + 5*time-left, progress shaping, -0.002/step).
    Obs (234): 64 masked ray dist, 64 echo brightness, 64 partner-on-ray, features.
    """

    OBS_DIM = 234

    def __init__(self, max_steps: int = MAX_STEPS):
        self.name = "echo_bats_3d"
        self.max_steps = max_steps
        self.num_agents = 2
        self.agents = ["agent_0", "agent_1"]
        self.obs_dim = self.OBS_DIM
        self.observation_spaces = {a: Box(-1.0, 1.0, (self.obs_dim,), jnp.float32) for a in self.agents}
        self.action_spaces = {a: Discrete(NUM_ACTIONS) for a in self.agents}

    def _obs(self, s: BatsState):
        out = []
        t = s.step_count
        ph = _bt_phase(t)
        fall_soon = ((ph >= 70) & (ph < 116)).astype(jnp.float32)
        for a in range(2):
            o = 1 - a
            d, code, _, cell = _cast_fov(BT_GRID, s.pos[a], s.theta[a])
            timer = s.reveal[a][cell]
            arrived = (timer <= BT_FADE) & (timer > 0.0)
            bright = jnp.where(arrived, timer / BT_FADE, 0.0)
            bright = jnp.where(d < BT_WHISKER, jnp.maximum(bright, 0.3), bright)
            vis = bright > 0.0
            dm = jnp.where(vis, d / MAX_DIST, 1.0)
            pvis = (s.pvis[a] > 0).astype(jnp.float32)
            ent = _entity_rays(s.pos[a], s.theta[a], s.pos[o], 0.3, d) * pvis
            selff = jnp.stack(
                [
                    jnp.cos(s.theta[a]),
                    jnp.sin(s.theta[a]),
                    s.charge[a] / BT_CHARGE_MAX,
                    s.pcd[a] / float(BT_PULSE_CD),
                    jnp.minimum(s.page[a], 60) / 60.0,
                    s.stun[a] / float(BT_STUN),
                    s.ccd[a] / float(BT_CHIRP_CD),
                ]
            )
            pad = _rel_feats(s.pos[a], s.theta[a], BT_PAD)
            part = jnp.concatenate([_rel_feats(s.pos[a], s.theta[a], s.pos[o]) * pvis, pvis[None]])
            hz = []
            for k in range(BT_HZ_N):
                f = _rel_feats(s.pos[a], s.theta[a], BT_HZ[k])
                seen = (f[2] * MAX_DIST < 3.5) | (fall_soon[k] > 0)
                hz.append(jnp.concatenate([jnp.where(seen, f, 0.0), (fall_soon[k] * seen)[None]]))
            misc = jnp.stack([s.pad_t / float(BT_PAD_NEED), t / float(self.max_steps)])
            ob = jnp.concatenate([dm, bright, ent, selff, s.pos[a] / MAP_N, pad, part, *hz, misc])
            out.append(jnp.clip(ob, -1.0, 1.0).astype(jnp.float32))
        return {"agent_0": out[0], "agent_1": out[1]}

    @partial(jax.jit, static_argnums=(0,))
    def reset(self, key):
        jit = jax.random.uniform(key, (2, 2), minval=-0.15, maxval=0.15)
        s = BatsState(
            step_count=jnp.int32(0),
            pos=BT_SPAWN + jit,
            theta=BT_SPAWN_TH,
            charge=jnp.full((2,), BT_CHARGE_MAX, jnp.float32),
            pcd=jnp.zeros((2,), jnp.int32),
            page=jnp.full((2,), 999, jnp.int32),
            ppos=BT_SPAWN + jit,
            reveal=jnp.zeros((2, MAP_N * MAP_N), jnp.float32),
            pvis=jnp.zeros((2,), jnp.int32),
            ccd=jnp.zeros((2,), jnp.int32),
            stun=jnp.zeros((2,), jnp.int32),
            pad_t=jnp.int32(0),
            hz_hits=jnp.int32(0),
            success=jnp.bool_(False),
            score=jnp.float32(0.0),
        )
        return self._obs(s), s

    @partial(jax.jit, static_argnums=(0,))
    def step_env(self, key, state: BatsState, actions):
        acts = jnp.stack([jnp.asarray(actions["agent_0"], jnp.int32), jnp.asarray(actions["agent_1"], jnp.int32)])
        move, turn, pri, sec = _decode(acts)
        stunned = state.stun > 0
        move = jnp.where(stunned, 0, move)
        turn = jnp.where(stunned, 0, turn)
        theta = _wrap(state.theta + TURN_TAB[turn])
        delta = jax.vmap(_move_delta)(theta, move)
        pos = jax.vmap(_try_move, in_axes=(None, 0, 0))(BT_GRID, state.pos, delta)

        # pulses
        fire = (pri == 1) & (state.charge >= 1.0) & (state.pcd == 0) & (~stunned)
        charge = jnp.minimum(BT_CHARGE_MAX, state.charge - fire.astype(jnp.float32) + BT_CHARGE_RATE)
        pcd = jnp.where(fire, BT_PULSE_CD, jnp.maximum(state.pcd - 1, 0)).astype(jnp.int32)
        page = jnp.where(fire, 0, jnp.minimum(state.page + 1, 999)).astype(jnp.int32)
        ppos = jnp.where(fire[:, None], pos, state.ppos)

        def reveal_one(rv, p, f):
            dists, _, _, cells = _cast_ring(BT_GRID, p)
            vals = (BT_FADE + dists / BT_PULSE_SPD) * f
            rv = jnp.maximum(rv - 1.0, 0.0)
            return rv.at[cells].max(vals)

        reveal = jax.vmap(reveal_one)(state.reveal, pos, fire.astype(jnp.float32))

        # chirp
        chirp = (sec == 1) & (state.ccd == 0) & (~stunned)
        ccd = jnp.where(chirp, BT_CHIRP_CD, jnp.maximum(state.ccd - 1, 0)).astype(jnp.int32)
        emit = fire | chirp  # agent a emits -> partner sees a
        vis_los = _visible(BT_GRID, pos[0], pos[1])
        pvis = jnp.maximum(state.pvis - 1, 0)
        # viewer a sees partner when partner emitted, or when viewer pulsed and has LoS
        see0 = emit[1] | (fire[0] & vis_los)
        see1 = emit[0] | (fire[1] & vis_los)
        pvis = jnp.where(jnp.stack([see0, see1]), int(BT_FADE), pvis).astype(jnp.int32)

        # stalactites
        nxt = state.step_count + 1
        fall = _bt_hz_fall(nxt)
        dz = jnp.sqrt(jnp.sum((pos[:, None, :] - BT_HZ[None, :, :]) ** 2, axis=-1))  # (2,K)
        hit_a = jnp.any((dz < 0.8) & fall[None, :], axis=-1) & (~stunned)
        stun = jnp.where(hit_a, BT_STUN, jnp.maximum(state.stun - 1, 0)).astype(jnp.int32)
        hz_hits = state.hz_hits + jnp.sum(hit_a.astype(jnp.int32))

        # pad
        on_pad = jnp.sqrt(jnp.sum((pos - BT_PAD) ** 2, axis=-1)) < BT_PAD_R
        both = jnp.all(on_pad)
        pad_t = jnp.where(both, state.pad_t + 1, jnp.maximum(state.pad_t - 2, 0)).astype(jnp.int32)
        success = pad_t >= BT_PAD_NEED

        def phi(p):
            c = jnp.clip(jnp.floor(p).astype(jnp.int32), 0, MAP_N - 1)
            g = jnp.clip(jnp.floor(BT_PAD).astype(jnp.int32), 0, MAP_N - 1)
            return jnp.minimum(BT_TABLE[g[1] * MAP_N + g[0], c[1] * MAP_N + c[0]], 60.0)

        shaping = 0.02 * jnp.sum(jnp.stack([phi(state.pos[a]) - phi(pos[a]) for a in range(2)]))
        remaining = 1.0 - nxt / float(self.max_steps)
        reward = _f32(
            shaping
            - 1.0 * jnp.sum(hit_a.astype(jnp.float32))
            - 0.002
            + jnp.where(success, 15.0 + 5.0 * remaining, 0.0)
        )
        done = success | (nxt >= self.max_steps)
        ns = BatsState(
            step_count=nxt, pos=pos, theta=theta, charge=charge.astype(jnp.float32), pcd=pcd, page=page, ppos=ppos,
            reveal=reveal.astype(jnp.float32), pvis=pvis, ccd=ccd, stun=stun, pad_t=pad_t, hz_hits=hz_hits.astype(jnp.int32),
            success=success, score=(state.score + reward).astype(jnp.float32),
        )
        info = {"success": success, "hz_hits": hz_hits, "team_score": ns.score}
        return self._obs(ns), ns, {"agent_0": reward, "agent_1": reward}, _dones(done), info


def _bt_heuristic(state: BatsState, idx: int, key) -> jax.Array:
    t = state.step_count
    me = state.pos[idx]
    th = state.theta[idx]
    near_pad = jnp.sqrt(jnp.sum((me - BT_PAD) ** 2)) < 0.35
    wp = _waypoint(BT_TABLE, me, BT_PAD)
    move, turn, _ = _fpv_drive(me, th, wp)

    def hz_danger(p, dt):
        ph = _bt_phase(t + dt)
        dz = jnp.sqrt(jnp.sum((p[None, :] - BT_HZ) ** 2, axis=-1))
        return jnp.any((dz < 1.05) & (ph >= 92) & (ph < 118))

    here_bad = hz_danger(me, 1)
    next_bad = hz_danger(wp, 6) | hz_danger(wp, 12) | hz_danger(wp, 18)
    wait = next_bad & (~here_bad)
    move = jnp.where(near_pad | wait, 0, move)
    turn = jnp.where(near_pad, 0, turn)
    pulse = (state.charge[idx] >= 1.0) & (state.pcd[idx] == 0) & (jnp.mod(t, 40) == (idx * 20))
    return _encode(move, turn, pulse, 0)


# ======================================================================================
# 4. prism_heist_25d
# ======================================================================================
PRISM_ROWS = [
    "################",
    "#..............#",
    "#..............#",
    "#........##....#",
    "#..............#",
    "#..............#",
    "#####..........#",
    "#..............#",
    "#..............#",
    "#..............#",
    "#...#......##..#",
    "#...#..........#",
    "#..............#",
    "#..............#",
    "#..............#",
    "################",
]
_pr_grid_np, _ = _parse_map(PRISM_ROWS)
PR_GRID = jnp.asarray(_pr_grid_np)
PR_TABLE = jnp.asarray(_all_pairs(_pr_grid_np))
PR_EMIT = jnp.asarray([1.5, 8.5], jnp.float32)
PR_CRYSTAL = jnp.asarray([[2.5, 4.5], [12.5, 1.5]], jnp.float32)
PR_CRYSTAL_R = 0.5
PR_CHARGE_NEED = 38  # 1.5 s at 25 Hz
PR_OPT_TYPE = jnp.asarray([0, 1, 0], jnp.int32)  # 0 mirror, 1 splitter
PR_OPT_TARGET = jnp.asarray([[7.5, 8.5], [7.5, 4.5], [7.5, 1.5]], jnp.float32)
PR_OPT_TK = jnp.asarray([3, 1, 3], jnp.int32)  # target orientation index (mod 4): 3 = '/', 1 = '\'
PR_CRATES = jnp.asarray([[12.5, 13.5], [3.5, 13.5], [13.5, 6.5]], jnp.float32)
PR_P1_SPAWN = jnp.asarray([6.5, 11.5], jnp.float32)
PR_MIRROR_HL = 0.5
PR_MAX_REFL = 3
PR_SEGS = 8
PR_P1_SPEED = 0.11
PR_EMIT_FINE = 0.03
PR_EMIT_COARSE = 0.09
PR_ROT_CD = 8
PR_PICK_R = 0.9


@_register
class PrismState:
    step_count: jax.Array
    emit_th: jax.Array  # () f32 emitter angle
    p1_pos: jax.Array  # (2,)
    p1_th: jax.Array  # () last facing (render)
    opt_pos: jax.Array  # (3,2)
    opt_k: jax.Array  # (3,) i32 orientation in 45-degree steps (0..7)
    opt_carried: jax.Array  # (3,) bool
    rot_cd: jax.Array  # () i32
    prev_pri: jax.Array  # (2,) bool
    seg_org: jax.Array  # (8,2)
    seg_end: jax.Array  # (8,2)
    seg_on: jax.Array  # (8,) bool
    crystal_hit: jax.Array  # (2,) bool
    crystal_charge: jax.Array  # (2,) i32
    both_t: jax.Array  # () i32
    exit_open: jax.Array  # () bool
    score: jax.Array  # () f32


def _pr_trace(opt_pos, opt_k, opt_carried, phi):
    org = jnp.zeros((PR_SEGS, 2), jnp.float32).at[0].set(PR_EMIT)
    dr = jnp.zeros((PR_SEGS, 2), jnp.float32).at[0].set(jnp.stack([jnp.cos(phi), jnp.sin(phi)]))
    dep = jnp.zeros((PR_SEGS,), jnp.int32)
    act = jnp.zeros((PR_SEGS,), jnp.bool_).at[0].set(True)
    ends = jnp.zeros((PR_SEGS, 2), jnp.float32)
    n = jnp.int32(1)
    ang = opt_k.astype(jnp.float32) * (jnp.pi / 4.0)
    u = jnp.stack([jnp.cos(ang), jnp.sin(ang)], axis=-1)  # (3,2) mirror line direction
    nrm = jnp.stack([-jnp.sin(ang), jnp.cos(ang)], axis=-1)
    placed = ~opt_carried
    for i in range(PR_SEGS):
        o = org[i]
        d = dr[i]
        a = act[i]
        tw = _cast_dir(PR_GRID, o, d)[0]
        c = opt_pos - o[None, :]
        den = d[0] * u[:, 1] - d[1] * u[:, 0]
        safe = jnp.where(jnp.abs(den) > 1e-6, den, 1.0)
        t = (c[:, 0] * u[:, 1] - c[:, 1] * u[:, 0]) / safe
        s = (c[:, 0] * d[1] - c[:, 1] * d[0]) / safe
        valid = placed & (jnp.abs(den) > 1e-6) & (t > 0.02) & (jnp.abs(s) <= PR_MIRROR_HL) & (t < tw)
        tm = jnp.where(valid, t, 99.0)
        j = jnp.argmin(tm)
        hitm = jnp.any(valid)
        tend = jnp.where(hitm, tm[j], tw)
        e = o + d * tend
        ends = ends.at[i].set(jnp.where(a, e, o))
        nv = nrm[j]
        dref = d - 2.0 * jnp.sum(d * nv) * nv
        can = a & hitm & (dep[i] < PR_MAX_REFL)
        # reflected child
        idx = jnp.minimum(n, PR_SEGS - 1)
        ok1 = can & (n < PR_SEGS)
        org = org.at[idx].set(jnp.where(ok1, e + dref * 0.03, org[idx]))
        dr = dr.at[idx].set(jnp.where(ok1, dref, dr[idx]))
        dep = dep.at[idx].set(jnp.where(ok1, dep[i] + 1, dep[idx]))
        act = act.at[idx].set(act[idx] | ok1)
        n = n + ok1.astype(jnp.int32)
        # transmitted child (splitters)
        idx2 = jnp.minimum(n, PR_SEGS - 1)
        ok2 = can & (PR_OPT_TYPE[j] == 1) & (n < PR_SEGS)
        org = org.at[idx2].set(jnp.where(ok2, e + d * 0.03, org[idx2]))
        dr = dr.at[idx2].set(jnp.where(ok2, d, dr[idx2]))
        dep = dep.at[idx2].set(jnp.where(ok2, dep[i] + 1, dep[idx2]))
        act = act.at[idx2].set(act[idx2] | ok2)
        n = n + ok2.astype(jnp.int32)
    return org, ends, act


def _pr_crystal_hits(org, ends, act):
    v = ends - org  # (8,2)
    w = PR_CRYSTAL[None, :, :] - org[:, None, :]  # (8,2,2)
    vv = jnp.sum(v * v, axis=-1)[:, None]
    tp = jnp.clip(jnp.sum(w * v[:, None, :], axis=-1) / jnp.maximum(vv, 1e-9), 0.0, 1.0)
    closest = org[:, None, :] + tp[..., None] * v[:, None, :]
    d2 = jnp.sum((PR_CRYSTAL[None, :, :] - closest) ** 2, axis=-1)
    return jnp.any((d2 < PR_CRYSTAL_R**2) & act[:, None], axis=0)


class PrismHeistEnv(MultiAgentEnv[PrismState]):
    """Top-down (2.5D) co-op optics puzzle. agent_0 = Emitter operator, agent_1 = Carrier.

    Action ``Discrete(60)`` (same integer, role-specific meaning)::

        agent_0 (Emitter, stationary): turn 1/2 = rotate emitter ccw/cw (0.03 rad/step, 0.09 with secondary=1);
                                       move and primary unused.
        agent_1 (Carrier):             move 0 none, 1 north, 2 south, 3 west, 4 east (0.11 tiles/step);
                                       primary (rising edge) = pick up nearest optic within 0.9 / place the carried
                                       optic in the current cell; turn 1/2 = rotate carried (else nearest placed)
                                       optic -45/+45 degrees (cooldown 8); secondary unused.

    Optics (3 slots: mirror, splitter, mirror) are segments of half-length 0.5; the beam traces up to 8 segments with
    <= 3 reflections (splitter = reflect + transmit). Both crystals must be hit simultaneously for 38 steps (1.5 s) to
    open the exit => success. Reward (shared): +0.02 per crystal hit per step, +20 + 8*time-left on success.
    Obs (77).
    """

    OBS_DIM = 77

    def __init__(self, max_steps: int = MAX_STEPS):
        self.name = "prism_heist_25d"
        self.max_steps = max_steps
        self.num_agents = 2
        self.agents = ["agent_0", "agent_1"]
        self.obs_dim = self.OBS_DIM
        self.observation_spaces = {a: Box(-1.0, 1.0, (self.obs_dim,), jnp.float32) for a in self.agents}
        self.action_spaces = {a: Discrete(NUM_ACTIONS) for a in self.agents}

    def _obs(self, s: PrismState):
        optics = jnp.concatenate(
            [
                jnp.concatenate(
                    [
                        s.opt_pos[i] / MAP_N,
                        jnp.stack(
                            [
                                jnp.cos(s.opt_k[i] * jnp.pi / 4.0),
                                jnp.sin(s.opt_k[i] * jnp.pi / 4.0),
                                s.opt_carried[i].astype(jnp.float32),
                                PR_OPT_TYPE[i].astype(jnp.float32),
                            ]
                        ),
                    ]
                )
                for i in range(3)
            ]
        )
        crystals = jnp.concatenate(
            [
                jnp.concatenate(
                    [
                        PR_CRYSTAL[k] / MAP_N,
                        jnp.stack([s.crystal_charge[k] / float(PR_CHARGE_NEED), s.crystal_hit[k].astype(jnp.float32)]),
                    ]
                )
                for k in range(2)
            ]
        )
        segs = jnp.concatenate([s.seg_org / MAP_N, s.seg_end / MAP_N, s.seg_on[:, None].astype(jnp.float32)], axis=-1).reshape(-1)
        common = jnp.concatenate(
            [
                jnp.stack([jnp.cos(s.emit_th), jnp.sin(s.emit_th)]),
                s.p1_pos / MAP_N,
                jnp.stack([jnp.any(s.opt_carried).astype(jnp.float32), s.rot_cd / float(PR_ROT_CD)]),
                optics,
                crystals,
                segs,
                jnp.stack(
                    [
                        s.both_t / float(PR_CHARGE_NEED),
                        s.exit_open.astype(jnp.float32),
                        s.step_count / float(self.max_steps),
                    ]
                ),
            ]
        )
        out = {}
        for a in range(2):
            ident = jnp.asarray([1.0 - a, float(a)], jnp.float32)
            out[f"agent_{a}"] = jnp.clip(jnp.concatenate([ident, common]), -1.0, 1.0).astype(jnp.float32)
        return out

    def _beam(self, emit_th, opt_pos, opt_k, opt_carried):
        org, ends, act = _pr_trace(opt_pos, opt_k, opt_carried, emit_th)
        hit = _pr_crystal_hits(org, ends, act)
        return org, ends, act, hit

    @partial(jax.jit, static_argnums=(0,))
    def reset(self, key):
        k1, k2, k3 = jax.random.split(key, 3)
        ks = jax.random.randint(k1, (3,), 0, 8)
        crate = jax.random.randint(k2, (), 0, 3)
        phi = jax.random.uniform(k3, (), minval=-1.2, maxval=1.2)
        opt_pos = PR_OPT_TARGET.at[2].set(PR_CRATES[crate])
        org, ends, act, hit = self._beam(phi, opt_pos, ks.astype(jnp.int32), jnp.zeros((3,), jnp.bool_))
        s = PrismState(
            step_count=jnp.int32(0),
            emit_th=phi.astype(jnp.float32),
            p1_pos=PR_P1_SPAWN,
            p1_th=jnp.float32(0.0),
            opt_pos=opt_pos,
            opt_k=ks.astype(jnp.int32),
            opt_carried=jnp.zeros((3,), jnp.bool_),
            rot_cd=jnp.int32(0),
            prev_pri=jnp.zeros((2,), jnp.bool_),
            seg_org=org,
            seg_end=ends,
            seg_on=act,
            crystal_hit=hit,
            crystal_charge=jnp.zeros((2,), jnp.int32),
            both_t=jnp.int32(0),
            exit_open=jnp.bool_(False),
            score=jnp.float32(0.0),
        )
        return self._obs(s), s

    @partial(jax.jit, static_argnums=(0,))
    def step_env(self, key, state: PrismState, actions):
        acts = jnp.stack([jnp.asarray(actions["agent_0"], jnp.int32), jnp.asarray(actions["agent_1"], jnp.int32)])
        move, turn, pri, sec = _decode(acts)
        # emitter
        rate = jnp.where(sec[0] == 1, PR_EMIT_COARSE, PR_EMIT_FINE)
        emit_th = _wrap(state.emit_th + jnp.asarray([0.0, -1.0, 1.0])[turn[0]] * rate)
        # carrier movement (absolute directions)
        dirs = jnp.asarray([[0.0, 0.0], [0.0, -1.0], [0.0, 1.0], [-1.0, 0.0], [1.0, 0.0]], jnp.float32)
        dv = dirs[move[1]] * PR_P1_SPEED
        p1 = _try_move(PR_GRID, state.p1_pos, dv)
        p1_th = jnp.where(move[1] > 0, jnp.arctan2(dv[1], dv[0]), state.p1_th)

        carried = state.opt_carried
        opt_pos = state.opt_pos
        any_car = jnp.any(carried)
        press = (pri[1] == 1) & (~state.prev_pri[1])
        # place
        cell_c = jnp.floor(p1) + 0.5
        dist_other = jnp.sqrt(jnp.sum((opt_pos - cell_c[None, :]) ** 2, axis=-1))
        free_cell = jnp.all(jnp.where(carried, 9.0, dist_other) > 0.8) & (PR_GRID[jnp.floor(cell_c[1]).astype(jnp.int32), jnp.floor(cell_c[0]).astype(jnp.int32)] == 0)
        do_place = press & any_car & free_cell
        # pick
        dpick = jnp.sqrt(jnp.sum((opt_pos - p1[None, :]) ** 2, axis=-1))
        dpick_m = jnp.where(carried, 99.0, dpick)
        jn = jnp.argmin(dpick_m)
        do_pick = press & (~any_car) & (dpick_m[jn] < PR_PICK_R)
        onehot_n = jnp.arange(3) == jn
        carried = jnp.where(do_place, False, jnp.where(do_pick, onehot_n, carried))
        opt_pos = jnp.where(do_place & state.opt_carried[:, None], cell_c[None, :], opt_pos)
        opt_pos = jnp.where(carried[:, None], p1[None, :], opt_pos)

        # rotate
        dpick2 = jnp.sqrt(jnp.sum((opt_pos - p1[None, :]) ** 2, axis=-1))
        tgt_score = jnp.where(carried, -1.0, dpick2)
        jr = jnp.where(jnp.any(carried), jnp.argmax(carried), jnp.argmin(dpick2))
        can_rot = (turn[1] > 0) & (state.rot_cd == 0) & (jnp.any(carried) | (dpick2[jr] < 1.2))
        del tgt_score
        dk = jnp.where(turn[1] == 2, 1, -1)
        opt_k = state.opt_k.at[jr].add(jnp.where(can_rot, dk, 0))
        opt_k = jnp.mod(opt_k, 8).astype(jnp.int32)
        rot_cd = jnp.where(can_rot, PR_ROT_CD, jnp.maximum(state.rot_cd - 1, 0)).astype(jnp.int32)

        org, ends, act, hit = self._beam(emit_th, opt_pos, opt_k, carried)
        charge = jnp.where(hit, state.crystal_charge + 1, jnp.maximum(state.crystal_charge - 2, 0))
        charge = jnp.minimum(charge, PR_CHARGE_NEED).astype(jnp.int32)
        both_t = jnp.where(jnp.all(hit), state.both_t + 1, 0).astype(jnp.int32)
        exit_open = state.exit_open | (both_t >= PR_CHARGE_NEED)
        newly = exit_open & (~state.exit_open)
        nxt = state.step_count + 1
        remaining = 1.0 - nxt / float(self.max_steps)
        reward = _f32(0.02 * jnp.sum(hit.astype(jnp.float32)) + jnp.where(newly, 20.0 + 8.0 * remaining, 0.0))
        done = exit_open | (nxt >= self.max_steps)
        ns = PrismState(
            step_count=nxt, emit_th=emit_th.astype(jnp.float32), p1_pos=p1, p1_th=p1_th.astype(jnp.float32),
            opt_pos=opt_pos, opt_k=opt_k, opt_carried=carried, rot_cd=rot_cd, prev_pri=(pri == 1),
            seg_org=org, seg_end=ends, seg_on=act, crystal_hit=hit, crystal_charge=charge, both_t=both_t,
            exit_open=exit_open, score=(state.score + reward).astype(jnp.float32),
        )
        info = {"exit_open": exit_open, "team_score": ns.score}
        return self._obs(ns), ns, {"agent_0": reward, "agent_1": reward}, _dones(done), info


def _pr_heuristic(state: PrismState, idx: int, key) -> jax.Array:
    if idx == 0:
        diff = _wrap(0.0 - state.emit_th)
        turn = jnp.where(diff > 0.016, 2, jnp.where(diff < -0.016, 1, 0))
        coarse = (jnp.abs(diff) > 0.2).astype(jnp.int32)
        return _encode(0, turn, 0, coarse)

    p1 = state.p1_pos
    carried = state.opt_carried
    at_target = jnp.sqrt(jnp.sum((state.opt_pos - PR_OPT_TARGET) ** 2, axis=-1)) < 0.3
    k_ok = jnp.mod(state.opt_k, 4) == PR_OPT_TK
    done_i = at_target & k_ok & (~carried)
    s = jnp.argmin(done_i.astype(jnp.int32) * 10 + jnp.arange(3))  # first not-done slot
    all_done = jnp.all(done_i)
    is_car = carried[s]
    tgt_c = PR_OPT_TARGET[s]
    opt_p = state.opt_pos[s]
    # destination: carried -> target cell; not at target -> pick up the optic; at target but wrong k -> go to it
    goal = jnp.where(is_car | at_target[s], tgt_c, opt_p)
    wp = _waypoint(PR_TABLE, p1, goal)
    dgoal = jnp.sqrt(jnp.sum((p1 - goal) ** 2))
    use_wp = dgoal > 1.0
    aim = jnp.where(use_wp, wp, goal)
    dv = aim - p1
    horiz = jnp.abs(dv[0]) > jnp.abs(dv[1])
    mv = jnp.where(horiz, jnp.where(dv[0] > 0, 4, 3), jnp.where(dv[1] > 0, 2, 1))
    stop_r = jnp.where(is_car, 0.12, jnp.where(at_target[s], 0.55, 0.5))
    move = jnp.where(dgoal > stop_r, mv, 0)
    near = dgoal <= jnp.where(is_car, 0.2, 0.7)
    need_rot = (~k_ok[s])
    # rotate only when close enough
    turn = jnp.where(near & need_rot, 2, 0)
    press_pick = near & (~is_car) & (~at_target[s]) & (~state.prev_pri[1])
    press_place = near & is_car & k_ok[s] & (~state.prev_pri[1])
    pri = press_pick | press_place
    move = jnp.where(all_done, 0, move)
    turn = jnp.where(all_done, 0, turn)
    pri = pri & (~all_done)
    return _encode(move, turn, pri, 0)


# --------------------------------------------------------------------------------------
# Public exports
# --------------------------------------------------------------------------------------
PACK_ENVS: dict[str, type[MultiAgentEnv]] = {
    "corridor_lasertag_3d": CorridorLaserTagEnv,
    "vault_heist_3d": VaultHeistEnv,
    "echo_bats_3d": EchoBatsEnv,
    "prism_heist_25d": PrismHeistEnv,
}

PACK_HEURISTICS: dict[str, Callable] = {
    "corridor_lasertag_3d": _lt_heuristic,
    "vault_heist_3d": _vt_heuristic,
    "echo_bats_3d": _bt_heuristic,
    "prism_heist_25d": _pr_heuristic,
}

