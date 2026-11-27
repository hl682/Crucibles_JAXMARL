"""Crucibles v2 Strategy Pack (batch 7): four 2-player pure-JAX spatial strategy / swarm games.

Every env keeps a fixed discrete action space because a human plays with mouse clicks; the web
module (`web/src/games/strategyPack.ts`) converts clicks / hotkeys into exactly the integers below.
One command is issued per env step.

Action encodings
----------------
frontline_hex_v2  (PvP, Discrete(1 + 61*6 = 367))
    0 = noop.  a = 1 + cell*6 + dir : "send half of the troops stationed in `cell` one hex towards
    direction `dir`" (dir 0..5 = E, NE, NW, W, SW, SE in axial coords). The web UI turns
    "click node, click adjacent node" into this command.
coop_bastion_td_v2 (CO-OP, Discrete(1 + 50*4 = 201))
    0 = noop.  a = 1 + slot*4 + cmd over the 50 buildable tiles (`slot`): cmd 0 = build the agent's
    first tower type, 1 = build its second type, 2 = upgrade own tower, 3 = sell own tower.
    P1 menu: Cryo (0), Vortex (1).  P2 menu: Artillery (2), Laser (3).  Gold is shared.
shepherd_pasture_v2 (CO-OP, Discrete(18))
    a = dir + 9 * whistle ; dir 0 = stand, 1..8 = E, NE, N, NW, W, SW, S, SE (screen: N is up).
drone_swarm_cmd_v2 (PvP, Discrete(69))
    0 = noop, 1..66 = move/attack-move the whole squad to the centre of cell (11 x 6 board grid,
    cell = a-1, col = cell % 11, row = cell // 11), 67 = toggle formation shield, 68 = focus-fire
    skill (lock the enemy drone nearest to the squad centroid).

Exports: ``PACK_ENVS`` (env_id -> class) and ``PACK_HEURISTICS`` (env_id -> f(state, agent_idx, key)).
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np

from crucibles_jaxmarl.core import MultiAgentEnv
from crucibles_jaxmarl.spaces import Box, Discrete

F32 = jnp.float32
I32 = jnp.int32


def _pytree(cls):
    """Register a frozen dataclass as a JAX pytree (tree_flatten / tree_unflatten)."""
    names = [f.name for f in dataclasses.fields(cls)]

    def tree_flatten(self):
        return tuple(getattr(self, n) for n in names), None

    def tree_unflatten(klass, aux, children):
        del aux
        return klass(*children)

    cls.tree_flatten = tree_flatten
    cls.tree_unflatten = classmethod(tree_unflatten)
    return jax.tree_util.register_pytree_node_class(cls)


def _done_dict(agents, all_done):
    d = {a: all_done for a in agents}
    d["__all__"] = all_done
    return d


# =====================================================================================
# 1. FRONTLINE HEX v2  (Generals.io / OpenFront inspired territory war, 1v1)
# =====================================================================================
HEX_R = 4
HEX_MAX_STEPS = 360
_HDIRS = [(1, 0), (1, -1), (0, -1), (-1, 0), (-1, 1), (0, 1)]
HEX_MOUNTAINS = [(1, -2), (-1, 2), (-2, -1), (2, 1)]
HEX_CITIES = {(0, 0): 20, (-1, -2): 11, (1, 2): 11}
HEX_CITADELS = [(-4, 0), (4, 0)]
HEX_CITADEL_TROOPS = 8
HEX_TROOP_CAP = 999
HEX_CITY_PERIOD = 2     # a held city adds +1 troop every 2 steps
HEX_LAND_PERIOD = 10    # every held plain tile adds +1 troop every 10 steps


def _build_hex():
    cells = [(q, r) for r in range(-HEX_R, HEX_R + 1) for q in range(-HEX_R, HEX_R + 1) if abs(q + r) <= HEX_R]
    index = {c: i for i, c in enumerate(cells)}
    n = len(cells)
    mount = np.zeros(n, bool)
    for c in HEX_MOUNTAINS:
        mount[index[c]] = True
    nbr = -np.ones((n, 6), np.int32)
    for (q, r), i in index.items():
        for d, (dq, dr) in enumerate(_HDIRS):
            j = index.get((q + dq, r + dr), -1)
            if j >= 0 and not mount[j] and not mount[i]:
                nbr[i, d] = j
    city = np.zeros(n, bool)
    garrison = np.zeros(n, np.int32)
    for c, g in HEX_CITIES.items():
        city[index[c]] = True
        garrison[index[c]] = g
    cit = np.array([index[c] for c in HEX_CITADELS], np.int32)
    dist = np.full((2, n), 99, np.int32)
    for k in range(2):
        dist[k, cit[k]] = 0
        frontier = [int(cit[k])]
        while frontier:
            nxt = []
            for u in frontier:
                for v in nbr[u]:
                    if v >= 0 and dist[k, v] == 99:
                        dist[k, v] = dist[k, u] + 1
                        nxt.append(int(v))
            frontier = nxt
    near2 = np.zeros((n, n), np.float32)
    for (q1, r1), i in index.items():
        for (q2, r2), j in index.items():
            dq, dr = q1 - q2, r1 - r2
            if (abs(dq) + abs(dr) + abs(dq + dr)) // 2 <= 2:
                near2[i, j] = 1.0
    return cells, nbr, mount, city, garrison, cit, dist, near2


HEX_CELLS, _NBR, _MOUNT, _CITY, _GARR, _CIT, _DIST, _NEAR2 = _build_hex()
HEX_N = len(HEX_CELLS)  # 61
NBR = jnp.asarray(_NBR)
MOUNT = jnp.asarray(_MOUNT)
IS_CITY = jnp.asarray(_CITY)
GARRISON = jnp.asarray(_GARR)
CIT = jnp.asarray(_CIT)
IS_CIT = jnp.zeros((HEX_N,), jnp.bool_).at[CIT].set(True)
DIST_CIT = jnp.asarray(_DIST)
NEAR2 = jnp.asarray(_NEAR2)
HEX_ACTIONS = 1 + HEX_N * 6


@_pytree
@dataclass(frozen=True)
class FrontlineState:
    step_count: jax.Array  # () int32
    owner: jax.Array       # (61,) int32: 0 neutral, 1 = agent_0, 2 = agent_1
    troops: jax.Array      # (61,) int32
    winner: jax.Array      # () int32: 0 none, 1 / 2 = citadel captured / timeout winner


def _hex_apply(owner, troops, player, act):
    """Apply one move command. Returns owner, troops, captured_enemy_citadel(bool)."""
    a = jnp.maximum(act - 1, 0)
    s = a // 6
    d = a % 6
    t = NBR[s, d]
    tc = jnp.maximum(t, 0)
    ok = (act > 0) & (t >= 0) & (owner[s] == player) & (troops[s] >= 2)
    send = troops[s] // 2
    t_owner = owner[tc]
    t_tr = troops[tc]
    same = t_owner == player
    cap = (~same) & (send > t_tr)
    new_owner_t = jnp.where(same | cap, player, t_owner)
    new_tr_t = jnp.where(same, t_tr + send, jnp.where(cap, send - t_tr, t_tr - send))
    new_tr_t = jnp.minimum(new_tr_t, HEX_TROOP_CAP)
    owner2 = owner.at[tc].set(jnp.where(ok, new_owner_t, t_owner))
    troops2 = troops.at[s].add(jnp.where(ok, -send, 0)).at[tc].set(jnp.where(ok, new_tr_t, t_tr))
    enemy_cit = CIT[player % 2]
    captured = ok & cap & (tc == enemy_cit)
    return owner2, troops2, captured


class FrontlineHexEnv(MultiAgentEnv[FrontlineState]):
    """1v1 hex-territory war on a 61-cell hexagon (see module docstring for encoding).

    Citadels make +1 troop/step, held cities +1/2 steps, held plains +1/10 steps. Capture the
    rival citadel to win instantly; at timeout the larger territory (then troop count) wins.
    ``fog=True`` hides enemy/neutral info outside vision radius 2 of your tiles (solo mode).
    """

    def __init__(self, fog: bool = False, max_steps: int = HEX_MAX_STEPS):
        super().__init__()
        self.name = "frontline_hex_v2"
        self.num_agents = 2
        self.agents = ["agent_0", "agent_1"]
        self.max_steps = max_steps
        self.fog = fog
        self.obs_dim = HEX_N * 9 + 3
        self.observation_spaces = {a: Box(low=0.0, high=20.0, shape=(self.obs_dim,), dtype=F32) for a in self.agents}
        self.action_spaces = {a: Discrete(n=HEX_ACTIONS, dtype=I32) for a in self.agents}

    def reset(self, key):
        del key
        owner = jnp.zeros((HEX_N,), I32).at[CIT[0]].set(1).at[CIT[1]].set(2)
        troops = GARRISON.at[CIT].set(HEX_CITADEL_TROOPS)
        st = FrontlineState(jnp.int32(0), owner, troops.astype(I32), jnp.int32(0))
        return self._obs(st), st

    def step_env(self, key, state, actions):
        del key
        t = state.step_count
        acts = jnp.stack([actions["agent_0"], actions["agent_1"]]).astype(I32)
        first = t % 2  # alternate who resolves first so simultaneous clashes are fair
        pa, pb = first + 1, 2 - first
        owner, troops, cap_a = _hex_apply(state.owner, state.troops, pa, acts[first])
        owner_b, troops_b, cap_b = _hex_apply(owner, troops, pb, acts[1 - first])
        a_won = cap_a
        owner = jnp.where(a_won, owner, owner_b)
        troops = jnp.where(a_won, troops, troops_b)
        cap_b = cap_b & (~a_won)
        captured_by = jnp.where(a_won, pa, jnp.where(cap_b, pb, 0)).astype(I32)

        # production
        held = owner > 0
        prod = held.astype(I32) * (
            IS_CIT.astype(I32)
            + (IS_CITY & ((t % HEX_CITY_PERIOD) == 0)).astype(I32)
            + ((~IS_CIT) & (~IS_CITY) & ((t % HEX_LAND_PERIOD) == 0)).astype(I32)
        )
        troops = jnp.minimum(troops + prod, HEX_TROOP_CAP)

        c0 = jnp.sum(owner == 1)
        c1 = jnp.sum(owner == 2)
        t0 = jnp.sum(jnp.where(owner == 1, troops, 0))
        t1 = jnp.sum(jnp.where(owner == 2, troops, 0))
        pc0 = jnp.sum(state.owner == 1)
        pc1 = jnp.sum(state.owner == 2)

        timeout = (t + 1) >= self.max_steps
        by_land = jnp.where(c0 > c1, 1, jnp.where(c1 > c0, 2, jnp.where(t0 > t1, 1, jnp.where(t1 > t0, 2, 0))))
        winner = jnp.where(captured_by > 0, captured_by, jnp.where(timeout, by_land, 0)).astype(I32)
        done = (captured_by > 0) | timeout

        shaping = 0.04 * ((c0 - c1) - (pc0 - pc1)).astype(F32)
        term = jnp.where(captured_by > 0, 3.0, 1.5) * jnp.where(winner == 1, 1.0, jnp.where(winner == 2, -1.0, 0.0))
        r0 = (shaping + jnp.where(done, term, 0.0)).astype(F32)

        ns = FrontlineState(t + 1, owner, troops, winner)
        rewards = {"agent_0": r0, "agent_1": -r0}
        info = {"cells0": c0, "cells1": c1, "troops0": t0, "troops1": t1, "winner": winner}
        return self._obs(ns), ns, rewards, _done_dict(self.agents, done), info

    def _obs(self, st: FrontlineState):
        out = {}
        for idx, agent in enumerate(self.agents):
            me = idx + 1
            foe = 2 - idx
            own = st.owner == me
            enemy = st.owner == foe
            neutral = st.owner == 0
            if self.fog:
                vis = (NEAR2 @ own.astype(F32)) > 0.0
            else:
                vis = jnp.ones((HEX_N,), jnp.bool_)
            tr = st.troops.astype(F32) / 50.0
            feats = jnp.stack(
                [
                    own.astype(F32),
                    (enemy & vis).astype(F32),
                    jnp.where(own, tr, 0.0),
                    jnp.where(enemy & vis, tr, 0.0),
                    jnp.where(neutral & vis, tr, 0.0),
                    MOUNT.astype(F32),
                    IS_CITY.astype(F32),
                    jnp.zeros((HEX_N,), F32).at[CIT[idx]].set(1.0),
                    jnp.zeros((HEX_N,), F32).at[CIT[1 - idx]].set(1.0),
                ],
                axis=1,
            )
            tail = jnp.stack(
                [
                    st.step_count.astype(F32) / self.max_steps,
                    jnp.sum(own).astype(F32) / HEX_N,
                    jnp.sum(enemy & vis).astype(F32) / HEX_N,
                ]
            )
            out[agent] = jnp.clip(jnp.concatenate([feats.reshape(-1), tail]), 0.0, 20.0).astype(F32)
        return out


def _hex_heuristic(state: FrontlineState, agent_idx, key):
    """Frontier expansion by troop gradient: grab cheap tiles, funnel troops down the distance
    gradient to the rival citadel, strike the citadel the moment a stack can take it."""
    idx = jnp.asarray(agent_idx, I32)
    me = idx + 1
    owner, troops = state.owner, state.troops
    own = owner == me
    src_ok = own & (troops >= 2)
    send = troops // 2
    tgt = NBR
    tc = jnp.maximum(tgt, 0)
    valid = src_ok[:, None] & (tgt >= 0)
    t_owner = owner[tc]
    t_tr = troops[tc]
    is_own_t = t_owner == me
    cap = (~is_own_t) & (send[:, None] > t_tr)
    dist_en = DIST_CIT[1 - idx].astype(F32)  # distance to the rival citadel
    grad = dist_en[:, None] - dist_en[tc]    # > 0 moves closer to the rival citadel
    enemy_cit_t = tc == CIT[1 - idx]
    capture_score = (
        50.0
        + 12.0 * (t_owner == (3 - me)).astype(F32)
        + 14.0 * IS_CITY[tc].astype(F32)
        + 4.0 * grad
        - 0.6 * t_tr.astype(F32)
        + 0.02 * send[:, None].astype(F32)
    )
    flow_score = 8.0 + 3.0 * grad + 0.05 * send[:, None].astype(F32)
    score = jnp.where(
        enemy_cit_t & cap,
        1000.0,
        jnp.where(cap, capture_score, jnp.where(is_own_t & (grad > 0), flow_score, -1.0)),
    )
    score = jnp.where(valid, score, -1e9)
    score = score + jax.random.uniform(key, score.shape) * 0.5
    flat = score.reshape(-1)
    best = jnp.argmax(flat)
    return jnp.where(flat[best] > 0.0, best + 1, 0).astype(I32)


# =====================================================================================
# 2. COOP BASTION TD v2  (Cryo+Vortex vs Artillery+Laser, shared gold, 6 waves)
# =====================================================================================
TD_W, TD_H = 12, 7
TD_MAX_STEPS = 450
TD_WAYPOINTS = [(0, 1), (10, 1), (10, 3), (1, 3), (1, 5), (11, 5)]
TD_BASE_HP = 20
TD_START_GOLD = 190
TD_INCOME_EVERY = 3
TD_INCOME = 2
TD_MAX_LEVEL = 3
TD_RANGE = [2.6, 2.3, 3.9, 2.5]
TD_CD = [3, 5, 8, 1]
TD_DMG = [3.0, 5.0, 30.0, 3.5]
TD_COST = [45, 75, 85, 95]
TD_SELL = 0.6
TD_SLOW_FACTOR = [1.0, 0.5, 0.38, 0.28]   # indexed by cryo level (0 = not slowed)
TD_SLOW_STEPS = 8
TD_WAVES = [6, 8, 10, 12, 12, 14]
TD_MON_HP = [36.0, 22.0, 150.0]       # grunt, fast, tank
TD_MON_SPEED = [0.27, 0.42, 0.20]
TD_MON_LEAK = [1, 1, 3]
TD_MON_BOUNTY = [4, 5, 14]


def _build_td():
    cells = []
    for (x0, y0), (x1, y1) in zip(TD_WAYPOINTS[:-1], TD_WAYPOINTS[1:]):
        dx = int(np.sign(x1 - x0))
        dy = int(np.sign(y1 - y0))
        x, y = x0, y0
        while True:
            if not cells or cells[-1] != (x, y):
                cells.append((x, y))
            if (x, y) == (x1, y1):
                break
            x += dx
            y += dy
    path_set = set(cells)
    path_xy = np.array([(x + 0.5, y + 0.5) for x, y in cells], np.float32)
    build = [(x, y) for y in range(TD_H) for x in range(TD_W) if (x, y) not in path_set]
    build_xy = np.array([(x + 0.5, y + 0.5) for x, y in build], np.float32)
    cov = np.array([np.sum(np.linalg.norm(path_xy - b, axis=1) <= 2.4) for b in build_xy], np.float32)
    order = np.argsort(-cov, kind="stable")
    rank = np.empty(len(build), np.int32)
    rank[order] = np.arange(len(build))
    # monster schedule
    types, spawns, hps = [], [], []
    for w, n in enumerate(TD_WAVES):
        for j in range(n):
            if w == 0:
                ty = 0
            elif w == 1:
                ty = 1 if j % 4 == 3 else 0
            elif w == 2:
                ty = 1 if j % 3 == 2 else 0
            elif w == 3:
                ty = 2 if j % 5 == 4 else (1 if j % 3 == 1 else 0)
            elif w == 4:
                ty = 2 if j % 4 == 0 else (1 if j % 2 == 1 else 0)
            else:
                ty = 2 if j % 3 == 0 else (1 if j % 3 == 1 else 0)
            types.append(ty)
            spawns.append(10 + w * 40 + j * 3)
            hps.append(TD_MON_HP[ty] * (1.0 + 0.15 * w))
    return path_xy, build, build_xy, cov, rank, np.array(types, np.int32), np.array(spawns, np.int32), np.array(hps, np.float32)


(_PATH_XY, TD_BUILD_CELLS, _BUILD_XY, _COV, _RANK, _MTYPE, _MSPAWN, _MHP) = _build_td()
PATH_XY = jnp.asarray(_PATH_XY)
TD_L = PATH_XY.shape[0]
TD_NB = len(TD_BUILD_CELLS)   # 50 buildable slots
TD_M = len(_MTYPE)            # 62 monsters
BUILD_XY = jnp.asarray(_BUILD_XY)
COV = jnp.asarray(_COV)
PAR = jnp.asarray(np.stack([_RANK % 2 == 0, _RANK % 2 == 1]))
MTYPE = jnp.asarray(_MTYPE)
MSPAWN = jnp.asarray(_MSPAWN)
MHP0 = jnp.asarray(_MHP)
MSPEED = jnp.asarray(TD_MON_SPEED, F32)[MTYPE]
MLEAK = jnp.asarray(TD_MON_LEAK, I32)[MTYPE]
MBOUNTY = jnp.asarray(TD_MON_BOUNTY, I32)[MTYPE]
T_RANGE = jnp.asarray(TD_RANGE, F32)
T_CD = jnp.asarray(TD_CD, I32)
T_DMG = jnp.asarray(TD_DMG, F32)
T_COST = jnp.asarray(TD_COST, I32)
SLOWF = jnp.asarray(TD_SLOW_FACTOR, F32)
TD_LAST_SPAWN = int(_MSPAWN.max())
TD_ACTIONS = 1 + TD_NB * 4
TD_K = 10  # monsters shown in obs


def _path_pos(prog):
    p = jnp.clip(prog, 0.0, TD_L - 1.0)
    i0 = jnp.floor(p).astype(I32)
    i1 = jnp.minimum(i0 + 1, TD_L - 1)
    f = (p - i0.astype(F32))[:, None]
    return PATH_XY[i0] * (1.0 - f) + PATH_XY[i1] * f


def _upg_cost(ttype, level):
    return (T_COST[jnp.maximum(ttype, 0)] * 4 * level) // 5


@_pytree
@dataclass(frozen=True)
class BastionState:
    step_count: jax.Array
    gold: jax.Array
    base_hp: jax.Array
    t_type: jax.Array      # (NB,) int32, -1 empty
    t_level: jax.Array     # (NB,) int32
    t_cd: jax.Array        # (NB,) int32
    t_inv: jax.Array       # (NB,) int32 gold invested
    m_prog: jax.Array      # (M,) float32 path progress
    m_hp: jax.Array        # (M,) float32
    m_alive: jax.Array     # (M,) bool
    m_slow_t: jax.Array    # (M,) float32 remaining slow steps
    m_slow_lv: jax.Array   # (M,) int32 cryo level of the slow
    kills: jax.Array       # () int32
    leaked: jax.Array      # () int32 base damage taken
    victory: jax.Array     # () int32


def _td_cmd(ttype, level, cd, inv, gold, agent, act):
    a = jnp.maximum(act - 1, 0)
    slot = a // 4
    cmd = a % 4
    live = act > 0
    cur_t = ttype[slot]
    cur_l = level[slot]
    empty = cur_t < 0
    own = (~empty) & ((cur_t // 2) == agent)
    new_type = 2 * agent + jnp.minimum(cmd, 1)
    cost = T_COST[new_type]
    do_build = live & (cmd <= 1) & empty & (gold >= cost)
    ucost = _upg_cost(cur_t, cur_l)
    do_up = live & (cmd == 2) & own & (cur_l < TD_MAX_LEVEL) & (gold >= ucost)
    do_sell = live & (cmd == 3) & own
    refund = (inv[slot].astype(F32) * TD_SELL).astype(I32)
    ttype = ttype.at[slot].set(jnp.where(do_build, new_type, jnp.where(do_sell, -1, cur_t)))
    level = level.at[slot].set(jnp.where(do_build, 1, jnp.where(do_sell, 0, jnp.where(do_up, cur_l + 1, cur_l))))
    cd = cd.at[slot].set(jnp.where(do_build | do_sell, 0, cd[slot]))
    inv = inv.at[slot].set(jnp.where(do_build, cost, jnp.where(do_sell, 0, jnp.where(do_up, inv[slot] + ucost, inv[slot]))))
    gold = gold + jnp.where(do_sell, refund, 0) - jnp.where(do_build, cost, 0) - jnp.where(do_up, ucost, 0)
    return ttype, level, cd, inv, gold


class CoopBastionTDEnv(MultiAgentEnv[BastionState]):
    """Co-op grid tower defense. Shared gold, shared reward, 6 waves, base HP 20.

    P1 menu = Cryo (slows) + Vortex (area pulse that pushes monsters back); P2 menu = Artillery
    (long-range splash) + Laser (rapid beam). See module docstring for the integer encoding.
    """

    def __init__(self, max_steps: int = TD_MAX_STEPS):
        super().__init__()
        self.name = "coop_bastion_td_v2"
        self.num_agents = 2
        self.agents = ["agent_0", "agent_1"]
        self.max_steps = max_steps
        self.obs_dim = TD_NB * 7 + TD_K * 5 + 8
        self.observation_spaces = {a: Box(low=-10.0, high=10.0, shape=(self.obs_dim,), dtype=F32) for a in self.agents}
        self.action_spaces = {a: Discrete(n=TD_ACTIONS, dtype=I32) for a in self.agents}

    def reset(self, key):
        del key
        st = BastionState(
            step_count=jnp.int32(0),
            gold=jnp.int32(TD_START_GOLD),
            base_hp=jnp.int32(TD_BASE_HP),
            t_type=-jnp.ones((TD_NB,), I32),
            t_level=jnp.zeros((TD_NB,), I32),
            t_cd=jnp.zeros((TD_NB,), I32),
            t_inv=jnp.zeros((TD_NB,), I32),
            m_prog=jnp.zeros((TD_M,), F32),
            m_hp=MHP0,
            m_alive=jnp.zeros((TD_M,), jnp.bool_),
            m_slow_t=jnp.zeros((TD_M,), F32),
            m_slow_lv=jnp.zeros((TD_M,), I32),
            kills=jnp.int32(0),
            leaked=jnp.int32(0),
            victory=jnp.int32(0),
        )
        return self._obs(st), st

    def step_env(self, key, state, actions):
        del key
        t = state.step_count
        gold = state.gold + jnp.where((t % TD_INCOME_EVERY) == 0, TD_INCOME, 0)
        spawn = MSPAWN == t
        alive = state.m_alive | spawn
        prog = jnp.where(spawn, 0.0, state.m_prog)
        hp = jnp.where(spawn, MHP0, state.m_hp)

        acts = jnp.stack([actions["agent_0"], actions["agent_1"]]).astype(I32)
        first = t % 2
        ttype, level, cd, inv = state.t_type, state.t_level, state.t_cd, state.t_inv
        cd = jnp.maximum(cd - 1, 0)
        ttype, level, cd, inv, gold = _td_cmd(ttype, level, cd, inv, gold, first, acts[first])
        ttype, level, cd, inv, gold = _td_cmd(ttype, level, cd, inv, gold, 1 - first, acts[1 - first])

        # ---- towers ----
        has = ttype >= 0
        tcl = jnp.maximum(ttype, 0)
        lvl_f = jnp.maximum(level - 1, 0).astype(F32)
        rng = T_RANGE[tcl] + 0.25 * lvl_f
        dmg = T_DMG[tcl] * (1.0 + 0.7 * lvl_f)
        mpos = _path_pos(prog)
        d2 = jnp.sum((BUILD_XY[:, None, :] - mpos[None, :, :]) ** 2, axis=-1)  # (NB, M)
        in_rng = (d2 <= rng[:, None] ** 2) & alive[None, :] & has[:, None]
        sc = jnp.where(in_rng, prog[None, :] + 1.0, -1.0)
        tgt = jnp.argmax(sc, axis=1)
        any_t = jnp.max(sc, axis=1) > 0.0
        fire = has & (cd <= 0) & any_t
        is_vortex = (ttype == 1)[:, None]
        is_art = (ttype == 2)[:, None]
        is_single = ((ttype == 0) | (ttype == 3))[:, None]
        mi = jnp.arange(TD_M)[None, :]
        is_tgt = mi == tgt[:, None]
        tgt_pos = mpos[tgt]
        d2t = jnp.sum((mpos[None, :, :] - tgt_pos[:, None, :]) ** 2, axis=-1)
        art_frac = jnp.where(is_tgt, 1.0, jnp.where((d2t <= 1.44) & alive[None, :], 0.5, 0.0))
        w = (
            is_vortex * in_rng.astype(F32)
            + is_single * is_tgt.astype(F32)
            + is_art * art_frac
        )
        damage = jnp.sum(w * (fire.astype(F32) * dmg)[:, None], axis=0)
        # cryo slow
        cryo_hit = (fire & (ttype == 0))[:, None] & is_tgt
        slow_lv_new = jnp.max(jnp.where(cryo_hit, level[:, None], 0), axis=0)
        slowed = slow_lv_new > 0
        slow_t = jnp.where(slowed, TD_SLOW_STEPS, jnp.maximum(state.m_slow_t - 1.0, 0.0))
        slow_lv = jnp.where(slowed, jnp.maximum(slow_lv_new, 0), state.m_slow_lv)
        slow_lv = jnp.where(slow_t > 0, slow_lv, 0)
        # vortex pushback
        vort_fire = (fire & (ttype == 1))[:, None] & in_rng
        push = jnp.max(jnp.where(vort_fire, (0.30 + 0.12 * lvl_f)[:, None], 0.0), axis=0)
        cd = jnp.where(fire, T_CD[tcl], cd)

        hp = hp - damage
        killed = alive & (hp <= 0.0)
        alive = alive & (~killed)
        n_kill = jnp.sum(killed).astype(I32)
        gold = gold + jnp.sum(jnp.where(killed, MBOUNTY, 0))

        # ---- monsters ----
        factor = jnp.where(slow_t > 0, SLOWF[slow_lv], 1.0)
        prog = jnp.where(alive, jnp.maximum(prog - push, 0.0) + MSPEED * factor, prog)
        reached = alive & (prog >= TD_L - 1.0)
        dmg_base = jnp.sum(jnp.where(reached, MLEAK, 0)).astype(I32)
        alive = alive & (~reached)
        base_hp = state.base_hp - dmg_base

        spawned_all = (t + 1) > TD_LAST_SPAWN
        cleared = spawned_all & (~jnp.any(alive))
        lost = base_hp <= 0
        timeout = (t + 1) >= self.max_steps
        win = cleared & (~lost)
        done = win | lost | timeout
        victory = jnp.where(win, 1, 0).astype(I32)

        reward = (
            0.2 * n_kill.astype(F32)
            - 0.7 * dmg_base.astype(F32)
            + jnp.where(win, 3.0 + 3.0 * jnp.maximum(base_hp, 0).astype(F32) / TD_BASE_HP, 0.0)
            - jnp.where(lost, 3.0, 0.0)
        ).astype(F32)

        ns = BastionState(
            step_count=t + 1,
            gold=gold.astype(I32),
            base_hp=base_hp.astype(I32),
            t_type=ttype,
            t_level=level,
            t_cd=cd,
            t_inv=inv,
            m_prog=prog,
            m_hp=hp,
            m_alive=alive,
            m_slow_t=slow_t,
            m_slow_lv=slow_lv.astype(I32),
            kills=state.kills + n_kill,
            leaked=state.leaked + dmg_base,
            victory=victory,
        )
        rewards = {"agent_0": reward, "agent_1": reward}
        score = ns.kills * 10 + jnp.maximum(base_hp, 0) * 20 + victory * 300
        info = {"score": score, "kills": ns.kills, "base_hp": ns.base_hp, "victory": victory}
        return self._obs(ns), ns, rewards, _done_dict(self.agents, done), info

    def _obs(self, st: BastionState):
        out = {}
        tile_xy = BUILD_XY / jnp.asarray([TD_W, TD_H], F32)
        onehot = jax.nn.one_hot(st.t_type, 4, dtype=F32)  # -1 -> zeros
        top_score = jnp.where(st.m_alive, st.m_prog, -1.0)
        vals, ids = jax.lax.top_k(top_score, TD_K)
        valid = vals >= 0.0
        mon = jnp.stack(
            [
                valid.astype(F32),
                jnp.where(valid, vals / TD_L, 0.0),
                jnp.where(valid, st.m_hp[ids] / MHP0[ids], 0.0),
                jnp.where(valid, (st.m_slow_t[ids] > 0).astype(F32), 0.0),
                jnp.where(valid, MTYPE[ids].astype(F32) / 2.0, 0.0),
            ],
            axis=1,
        )
        wave = jnp.sum(jnp.asarray([10 + w_ * 40 for w_ in range(6)]) <= st.step_count).astype(F32)
        for idx, agent in enumerate(self.agents):
            mine = ((st.t_type >= 0) & ((st.t_type // 2) == idx)).astype(F32)
            feats = jnp.concatenate(
                [onehot, (st.t_level.astype(F32) / TD_MAX_LEVEL)[:, None], mine[:, None], jnp.zeros((TD_NB, 1), F32)],
                axis=1,
            )
            feats = feats.at[:, 6].set(tile_xy[:, 0] + 0.0)
            glob = jnp.stack(
                [
                    st.gold.astype(F32) / 300.0,
                    st.base_hp.astype(F32) / TD_BASE_HP,
                    wave / 6.0,
                    st.step_count.astype(F32) / self.max_steps,
                    jnp.float32(idx),
                    jnp.float32(1 - idx),
                    st.kills.astype(F32) / TD_M,
                    jnp.sum(mine) / 20.0,
                ]
            )
            out[agent] = jnp.clip(jnp.concatenate([feats.reshape(-1), mon.reshape(-1), glob]), -10.0, 10.0).astype(F32)
        return out


# build-priority table (per agent): tiles with best path coverage, split by rank parity
_TD_ORDER = jnp.asarray([[1, 0, 1, 1, 0, 1], [3, 2, 3, 3, 2, 3]], I32)  # tower type build rotation
TD_MAX_OWN = 7


def _td_heuristic(state: BastionState, agent_idx, key):
    """Build-priority table: best-coverage tiles first (agents split tiles by rank parity), rotate
    tower types, then upgrade the weakest own tower once the budget of towers is reached."""
    idx = jnp.asarray(agent_idx, I32)
    own = (state.t_type >= 0) & ((state.t_type // 2) == idx)
    n_own = jnp.sum(own).astype(I32)
    free = state.t_type < 0
    cand = PAR[idx] & free
    cov = jnp.where(cand, COV + jax.random.uniform(key, COV.shape) * 0.1, -1.0)
    slot = jnp.argmax(cov)
    has_slot = jnp.max(cov) > 0.0
    ty = _TD_ORDER[idx, n_own % 6]
    cost = T_COST[ty]
    build_act = 1 + slot * 4 + (ty - 2 * idx)
    can_build = has_slot & (state.gold >= cost) & (n_own < TD_MAX_OWN)
    # upgrade weakest own tower
    ucost = _upg_cost(state.t_type, state.t_level)
    up_ok = own & (state.t_level < TD_MAX_LEVEL) & (state.gold >= ucost)
    up_key = jnp.where(up_ok, 10.0 - state.t_level.astype(F32) + COV / 100.0, -1.0)
    up_slot = jnp.argmax(up_key)
    can_up = (jnp.max(up_key) > 0.0) & (n_own >= TD_MAX_OWN)
    return jnp.where(can_build, build_act, jnp.where(can_up, 1 + up_slot * 4 + 2, 0)).astype(I32)


# =====================================================================================
# 3. SHEPHERD PASTURE v2  (boids flock herding, co-op)
# =====================================================================================
SH_W, SH_H = 22.0, 12.8
SH_NW, SH_NG = 12, 6
SH_S = SH_NW + SH_NG
SH_MAX_STEPS = 420
SH_DOG_SPEED = 0.46
SH_FLEE_R = 3.0
SH_WHISTLE_CD = 14
SH_WHISTLE_T = 4
SH_CORRAL_X0, SH_CORRAL_X1 = 8.0, 14.0
SH_MOUTH = 2.4
SH_PEN_Y = 2.0
IS_GOLD = jnp.asarray([False] * SH_NW + [True] * SH_NG)
DIR8 = jnp.asarray(
    [[0, 0], [1, 0], [0.70710678, -0.70710678], [0, -1], [-0.70710678, -0.70710678], [-1, 0],
     [-0.70710678, 0.70710678], [0, 1], [0.70710678, 0.70710678]],
    F32,
)
SH_GOAL_DEEP = jnp.asarray([[11.0, 0.9], [11.0, SH_H - 0.9]], F32)   # [north (white), south (gold)]
SH_GOAL_MOUTH = jnp.asarray([[11.0, 3.6], [11.0, SH_H - 3.6]], F32)
SH_ACTIONS = 18


@_pytree
@dataclass(frozen=True)
class ShepherdState:
    step_count: jax.Array
    sheep_pos: jax.Array   # (S,2)
    sheep_vel: jax.Array   # (S,2)
    sheep_pen: jax.Array   # (S,) int32: 0 free, 1 north corral, 2 south corral
    dog_pos: jax.Array     # (2,2)
    dog_dir: jax.Array     # (2,) int32 last dir 0..8
    whistle_cd: jax.Array  # (2,) int32
    whistle_t: jax.Array   # (2,) int32


def _sh_points(pen):
    correct = ((pen == 1) & (~IS_GOLD)) | ((pen == 2) & IS_GOLD)
    wrong = (pen > 0) & (~correct)
    pts = jnp.sum(jnp.where(correct, jnp.where(IS_GOLD, 2.0, 1.0), 0.0)) - 1.5 * jnp.sum(wrong)
    return pts, correct, wrong


def _sh_potential(pos, pen):
    goal = jnp.where(IS_GOLD[:, None], SH_GOAL_DEEP[1][None, :], SH_GOAL_DEEP[0][None, :])
    d = jnp.sqrt(jnp.sum((pos - goal) ** 2, axis=-1) + 1e-6)
    return -jnp.sum(jnp.where(pen == 0, d, 0.0)) / (SH_S * 8.0)


class ShepherdPastureEnv(MultiAgentEnv[ShepherdState]):
    """Co-op boids herding: 12 white + 6 gold sheep, two dogs (agents), two corrals.

    White sheep belong in the NORTH corral, gold sheep in the SOUTH corral; a sheep that enters the
    wrong corral is locked in (penalty). Action = dir + 9 * whistle (see module docstring).
    """

    def __init__(self, max_steps: int = SH_MAX_STEPS):
        super().__init__()
        self.name = "shepherd_pasture_v2"
        self.num_agents = 2
        self.agents = ["agent_0", "agent_1"]
        self.max_steps = max_steps
        self.obs_dim = 12 + SH_S * 6 + 3
        self.observation_spaces = {a: Box(low=-10.0, high=10.0, shape=(self.obs_dim,), dtype=F32) for a in self.agents}
        self.action_spaces = {a: Discrete(n=SH_ACTIONS, dtype=I32) for a in self.agents}

    def reset(self, key):
        u = jax.random.uniform(key, (SH_S, 2))
        pos = u * jnp.asarray([7.0, 3.6], F32) + jnp.asarray([7.5, 4.6], F32)
        st = ShepherdState(
            step_count=jnp.int32(0),
            sheep_pos=pos.astype(F32),
            sheep_vel=jnp.zeros((SH_S, 2), F32),
            sheep_pen=jnp.zeros((SH_S,), I32),
            dog_pos=jnp.asarray([[3.0, 6.4], [19.0, 6.4]], F32),
            dog_dir=jnp.zeros((2,), I32),
            whistle_cd=jnp.zeros((2,), I32),
            whistle_t=jnp.zeros((2,), I32),
        )
        return self._obs(st), st

    def step_env(self, key, state, actions):
        k_w, _ = jax.random.split(key)
        a = jnp.stack([actions["agent_0"], actions["agent_1"]]).astype(I32)
        dirk = a % 9
        want = a >= 9
        wt = jnp.maximum(state.whistle_t - 1, 0)
        wcd = jnp.maximum(state.whistle_cd - 1, 0)
        fire = want & (wcd == 0)
        wt = jnp.where(fire, SH_WHISTLE_T, wt)
        wcd = jnp.where(fire, SH_WHISTLE_CD, wcd)
        dog = jnp.clip(
            state.dog_pos + DIR8[dirk] * SH_DOG_SPEED,
            jnp.asarray([0.3, 0.3], F32),
            jnp.asarray([SH_W - 0.3, SH_H - 0.3], F32),
        )

        pos, vel, pen = state.sheep_pos, state.sheep_vel, state.sheep_pen
        free = pen == 0
        # boid forces among free sheep
        dp = pos[:, None, :] - pos[None, :, :]
        dd = jnp.sqrt(jnp.sum(dp ** 2, axis=-1) + 1e-6)
        nb = free[:, None] & free[None, :] & (~jnp.eye(SH_S, dtype=jnp.bool_))
        near = nb & (dd < 5.0)
        cnt = jnp.maximum(jnp.sum(near, axis=1, keepdims=True), 1)
        centroid = jnp.sum(jnp.where(near[:, :, None], pos[None, :, :], 0.0), axis=1) / cnt
        avgv = jnp.sum(jnp.where(near[:, :, None], vel[None, :, :], 0.0), axis=1) / cnt
        has_n = jnp.any(near, axis=1, keepdims=True)
        coh = jnp.where(has_n, (centroid - pos) * 0.018, 0.0)
        ali = jnp.where(has_n, (avgv - vel) * 0.05, 0.0)
        close = nb & (dd < 0.9)
        sep = jnp.sum(jnp.where(close[:, :, None], dp / (dd[:, :, None] ** 2 + 1e-3), 0.0), axis=1) * 0.04
        # flee from dogs
        dv = pos[:, None, :] - dog[None, :, :]
        dl = jnp.sqrt(jnp.sum(dv ** 2, axis=-1) + 1e-6)
        r = SH_FLEE_R * jnp.where(IS_GOLD, 1.2, 1.0)[:, None] * (1.0 + 0.7 * (wt > 0).astype(F32))[None, :]
        push = jnp.clip((r - dl) / r, 0.0, 1.0)
        gain = 0.55 * (1.0 + 0.5 * (wt > 0).astype(F32))[None, :]
        flee = jnp.sum(dv / dl[:, :, None] * (push * gain)[:, :, None], axis=1)
        flee_mag = jnp.sqrt(jnp.sum(flee ** 2, axis=-1, keepdims=True) + 1e-9)
        wander = jax.random.normal(k_w, (SH_S, 2)) * 0.03
        nv = 0.78 * vel + coh + ali + sep + flee + wander
        vmax = (0.20 + 0.26 * jnp.clip(flee_mag / 0.35, 0.0, 1.0)) * jnp.where(IS_GOLD, 1.1, 1.0)[:, None]
        sp = jnp.sqrt(jnp.sum(nv ** 2, axis=-1, keepdims=True) + 1e-9)
        nv = nv * jnp.minimum(1.0, vmax / sp)
        npos = pos + nv
        # corral side walls (vertical segments), only block free sheep
        vel_x = nv[:, 0]
        new_x = npos[:, 0]
        new_y = npos[:, 1]
        for wx in (SH_CORRAL_X0, SH_CORRAL_X1):
            for (y_lo, y_hi) in ((0.0, SH_MOUTH), (SH_H - SH_MOUTH, SH_H)):
                crossed = ((pos[:, 0] - wx) * (new_x - wx) < 0.0) & (new_y >= y_lo) & (new_y <= y_hi) & free
                new_x = jnp.where(crossed, pos[:, 0], new_x)
                vel_x = jnp.where(crossed, -0.3 * vel_x, vel_x)
        npos = jnp.stack([new_x, new_y], axis=1)
        nv = jnp.stack([vel_x, nv[:, 1]], axis=1)
        lo = jnp.asarray([0.3, 0.3], F32)
        hi = jnp.asarray([SH_W - 0.3, SH_H - 0.3], F32)
        clipped = jnp.clip(npos, lo, hi)
        nv = jnp.where(clipped != npos, 0.0, nv)
        npos = clipped
        # penned sheep wander slowly inside their corral
        pv = 0.6 * vel + jax.random.normal(k_w, (SH_S, 2)) * 0.03
        ppos = pos + pv
        lo_p = jnp.where((pen == 1)[:, None], jnp.asarray([8.3, 0.3], F32), jnp.asarray([8.3, SH_H - SH_PEN_Y + 0.1], F32))
        hi_p = jnp.where((pen == 1)[:, None], jnp.asarray([13.7, SH_PEN_Y - 0.1], F32), jnp.asarray([13.7, SH_H - 0.3], F32))
        ppos = jnp.clip(ppos, lo_p, hi_p)
        pos2 = jnp.where(free[:, None], npos, ppos)
        vel2 = jnp.where(free[:, None], nv, pv)
        in_x = (pos2[:, 0] > SH_CORRAL_X0 + 0.2) & (pos2[:, 0] < SH_CORRAL_X1 - 0.2)
        in_n = in_x & (pos2[:, 1] < SH_PEN_Y)
        in_s = in_x & (pos2[:, 1] > SH_H - SH_PEN_Y)
        pen2 = jnp.where(free & in_n, 1, jnp.where(free & in_s, 2, pen)).astype(I32)

        pts_new, correct, wrong = _sh_points(pen2)
        pts_old, _, _ = _sh_points(pen)
        pot = _sh_potential(pos2, pen2) - _sh_potential(pos, pen)
        all_pen = jnp.all(pen2 > 0)
        t = state.step_count
        done = all_pen | ((t + 1) >= self.max_steps)
        bonus = jnp.where(all_pen, 0.5 * (1.0 - (t + 1) / self.max_steps), 0.0)
        reward = (0.5 * (pts_new - pts_old) + 1.0 * pot + bonus).astype(F32)

        ns = ShepherdState(t + 1, pos2.astype(F32), vel2.astype(F32), pen2, dog, dirk.astype(I32), wcd.astype(I32), wt.astype(I32))
        n_w = jnp.sum(correct & (~IS_GOLD))
        n_g = jnp.sum(correct & IS_GOLD)
        score = 10.0 * n_w + 25.0 * n_g - 15.0 * jnp.sum(wrong) + jnp.where(all_pen, 100.0 * (1.0 - (t + 1) / self.max_steps), 0.0)
        info = {"score": score, "white_ok": n_w, "gold_ok": n_g, "wrong": jnp.sum(wrong)}
        rewards = {"agent_0": reward, "agent_1": reward}
        return self._obs(ns), ns, rewards, _done_dict(self.agents, done), info

    def _obs(self, st: ShepherdState):
        sc = jnp.asarray([SH_W, SH_H], F32)
        sheep = jnp.concatenate(
            [
                st.sheep_pos / sc,
                st.sheep_vel * 3.0,
                (st.sheep_pen > 0).astype(F32)[:, None],
                IS_GOLD.astype(F32)[:, None],
            ],
            axis=1,
        )
        pts, correct, wrong = _sh_points(st.sheep_pen)
        out = {}
        for idx, agent in enumerate(self.agents):
            me, ot = idx, 1 - idx
            own = jnp.concatenate(
                [
                    st.dog_pos[me] / sc,
                    st.dog_pos[ot] / sc,
                    jnp.stack(
                        [
                            st.whistle_cd[me] / float(SH_WHISTLE_CD),
                            st.whistle_t[me] / float(SH_WHISTLE_T),
                            st.whistle_cd[ot] / float(SH_WHISTLE_CD),
                            st.whistle_t[ot] / float(SH_WHISTLE_T),
                        ]
                    ).astype(F32),
                    jnp.asarray([float(idx), float(1 - idx)], F32),
                    jnp.asarray([0.0, 0.0], F32),
                ]
            )
            tail = jnp.stack(
                [
                    st.step_count.astype(F32) / self.max_steps,
                    jnp.sum(correct).astype(F32) / SH_S,
                    jnp.sum(wrong).astype(F32) / SH_S,
                ]
            )
            out[agent] = jnp.clip(jnp.concatenate([own, sheep.reshape(-1), tail]), -10.0, 10.0).astype(F32)
        return out


def _sh_heuristic(state: ShepherdState, agent_idx, key):
    """Flank-and-herd: dog 0 herds white sheep north, dog 1 herds gold south (helping once its own
    class is penned). The dog circles around to the far side of the farthest sheep, then pushes."""
    del key
    idx = jnp.asarray(agent_idx, I32)
    pen = state.sheep_pen
    free = pen == 0
    cls_of = IS_GOLD.astype(I32)
    mine_left = jnp.any(free & (cls_of == idx))
    cls = jnp.where(mine_left, idx, 1 - idx)
    sel = free & (cls_of == cls)
    pos = state.sheep_pos
    dog = state.dog_pos[idx]
    deep = SH_GOAL_DEEP[cls]
    mouth = SH_GOAL_MOUTH[cls]
    aligned = jnp.abs(pos[:, 0] - 11.0) < 2.6
    goal = jnp.where(aligned[:, None], deep[None, :], mouth[None, :])
    d_goal = jnp.sqrt(jnp.sum((pos - goal) ** 2, axis=-1))
    d_dog = jnp.sqrt(jnp.sum((pos - dog) ** 2, axis=-1))
    score = jnp.where(sel, d_goal - 0.25 * d_dog, -1e9)
    tgt = jnp.argmax(score)
    sp = pos[tgt]
    g = goal[tgt]
    u = (sp - g) / (jnp.sqrt(jnp.sum((sp - g) ** 2)) + 1e-6)     # away from the goal
    behind = sp + u * 2.2
    rel = dog - sp
    rel_len = jnp.sqrt(jnp.sum(rel ** 2))
    front = (-jnp.sum(rel * u)) > -0.3
    perp = jnp.stack([-u[1], u[0]])
    side = jnp.where(jnp.sum(rel * perp) >= 0.0, 1.0, -1.0)
    flank = sp + u * 1.4 + perp * side * 3.4
    desired = jnp.where(front & (rel_len < 5.0), flank, behind)
    vec = desired - dog
    dist = jnp.sqrt(jnp.sum(vec ** 2))
    ang = jnp.arctan2(-vec[1], vec[0])
    k = jnp.mod(jnp.round(ang / (jnp.pi / 4)).astype(I32), 8)
    dir_ = jnp.where(dist < 0.3, 0, 1 + k)
    whistle = (rel_len < 3.6) & (jnp.sum(rel * u) > 0.0) & (d_goal[tgt] > 3.0) & (state.whistle_cd[idx] == 0)
    any_sel = jnp.any(sel)
    return jnp.where(any_sel, dir_ + 9 * whistle.astype(I32), 0).astype(I32)


# =====================================================================================
# 4. DRONE SWARM CMD v2  (squad micro, 1v1)
# =====================================================================================
DR_W, DR_H = 22.0, 12.8
DR_COLS, DR_ROWS = 11, 6
DR_MAX_STEPS = 400
DR_HP = 100.0
DR_RANGE = 3.8
DR_DMG = 4.0
DR_CD = 3
DR_SPEED = 0.28
DR_SHIELD_TAKEN = 0.4
DR_SHIELD_DEALT = 0.7
DR_SHIELD_SPEED = 0.55
DR_FOCUS_T = 18
DR_FOCUS_CD = 45
DR_FOCUS_MULT = 1.35
DR_ACTIONS = 1 + DR_COLS * DR_ROWS + 2
TEAM = jnp.asarray([0, 0, 0, 0, 1, 1, 1, 1], I32)
FORM = jnp.asarray([[0.8, 0.0], [-0.8, 0.0], [0.0, 0.8], [0.0, -0.8]], F32)
FORM8 = jnp.concatenate([FORM, FORM], axis=0)


@_pytree
@dataclass(frozen=True)
class DroneState:
    step_count: jax.Array
    pos: jax.Array         # (8,2)
    hp: jax.Array          # (8,)
    alive: jax.Array       # (8,) bool
    cd: jax.Array          # (8,) int32 weapon cooldown
    squad_tgt: jax.Array   # (2,2)
    shield_on: jax.Array   # (2,) bool
    energy: jax.Array      # (2,) float32
    focus_t: jax.Array     # (2,) int32
    focus_id: jax.Array    # (2,) int32
    skill_cd: jax.Array    # (2,) int32


def _dr_cell_center(cell):
    cx = cell % DR_COLS
    cy = cell // DR_COLS
    return jnp.stack([(cx.astype(F32) + 0.5) * (DR_W / DR_COLS), (cy.astype(F32) + 0.5) * (DR_H / DR_ROWS)], axis=-1)


class DroneSwarmCmdEnv(MultiAgentEnv[DroneState]):
    """1v1 drone-squad micro. Each side commands 4 drones with one command per step
    (move / shield-toggle / focus-fire, see module docstring). Drones auto-shoot in range."""

    def __init__(self, max_steps: int = DR_MAX_STEPS):
        super().__init__()
        self.name = "drone_swarm_cmd_v2"
        self.num_agents = 2
        self.agents = ["agent_0", "agent_1"]
        self.max_steps = max_steps
        self.obs_dim = 52
        self.observation_spaces = {a: Box(low=-10.0, high=10.0, shape=(self.obs_dim,), dtype=F32) for a in self.agents}
        self.action_spaces = {a: Discrete(n=DR_ACTIONS, dtype=I32) for a in self.agents}

    def reset(self, key):
        del key
        base = jnp.asarray([[3.0, 6.4], [19.0, 6.4]], F32)
        pos = base[TEAM] + FORM8
        st = DroneState(
            step_count=jnp.int32(0),
            pos=pos.astype(F32),
            hp=jnp.full((8,), DR_HP, F32),
            alive=jnp.ones((8,), jnp.bool_),
            cd=jnp.zeros((8,), I32),
            squad_tgt=base,
            shield_on=jnp.zeros((2,), jnp.bool_),
            energy=jnp.full((2,), 100.0, F32),
            focus_t=jnp.zeros((2,), I32),
            focus_id=jnp.zeros((2,), I32),
            skill_cd=jnp.zeros((2,), I32),
        )
        return self._obs(st), st

    def step_env(self, key, state, actions):
        del key
        a = jnp.stack([actions["agent_0"], actions["agent_1"]]).astype(I32)
        alive = state.alive
        pos = state.pos
        # --- commands ---
        is_move = (a >= 1) & (a <= DR_COLS * DR_ROWS)
        tgt = jnp.where(is_move[:, None], _dr_cell_center(jnp.maximum(a - 1, 0)), state.squad_tgt)
        toggle = a == DR_COLS * DR_ROWS + 1
        can_on = state.energy >= 20.0
        shield = jnp.where(toggle, jnp.where(state.shield_on, False, can_on), state.shield_on)
        energy = jnp.where(shield, state.energy - 2.0, jnp.minimum(state.energy + 0.8, 100.0))
        shield = shield & (energy > 0.0)
        energy = jnp.maximum(energy, 0.0)
        # focus skill
        team_alive = jnp.stack([jnp.sum(alive & (TEAM == 0)), jnp.sum(alive & (TEAM == 1))])
        cen = jnp.stack(
            [
                jnp.sum(jnp.where((alive & (TEAM == t_))[:, None], pos, 0.0), axis=0) / jnp.maximum(team_alive[t_], 1)
                for t_ in (0, 1)
            ]
        )
        near_ids = []
        for t_ in (0, 1):
            d_c = jnp.sqrt(jnp.sum((pos - cen[t_][None, :]) ** 2, axis=-1) + 1e-9)
            near_ids.append(jnp.argmin(jnp.where(alive & (TEAM != t_), d_c, 1e9)))
        near_id = jnp.stack(near_ids).astype(I32)
        skill = (a == DR_COLS * DR_ROWS + 2) & (state.skill_cd <= 0) & (team_alive > 0) & (team_alive[::-1] > 0)
        focus_id = jnp.where(skill, near_id, state.focus_id)
        focus_t = jnp.where(skill, DR_FOCUS_T, jnp.maximum(state.focus_t - 1, 0))
        skill_cd = jnp.where(skill, DR_FOCUS_CD, jnp.maximum(state.skill_cd - 1, 0))
        # --- movement ---
        sh_d = shield[TEAM]
        dest = tgt[TEAM] + FORM8 * jnp.where(sh_d, 1.4, 1.0)[:, None]
        vec = dest - pos
        dist = jnp.sqrt(jnp.sum(vec ** 2, axis=-1) + 1e-9)
        spd = DR_SPEED * jnp.where(sh_d, DR_SHIELD_SPEED, 1.0)
        mv = vec / dist[:, None] * jnp.minimum(dist, spd)[:, None] * alive[:, None]
        npos = pos + mv
        dp = npos[:, None, :] - npos[None, :, :]
        dd = jnp.sqrt(jnp.sum(dp ** 2, axis=-1) + 1e-9)
        pair = alive[:, None] & alive[None, :] & (~jnp.eye(8, dtype=jnp.bool_)) & (dd < 0.7)
        sep = jnp.sum(jnp.where(pair[:, :, None], dp / dd[:, :, None] * (0.7 - dd)[:, :, None] * 0.25, 0.0), axis=1)
        npos = jnp.clip(npos + sep, jnp.asarray([0.4, 0.4], F32), jnp.asarray([DR_W - 0.4, DR_H - 0.4], F32))
        npos = jnp.where(alive[:, None], npos, pos)
        # --- combat ---
        d = jnp.sqrt(jnp.sum((npos[:, None, :] - npos[None, :, :]) ** 2, axis=-1) + 1e-9)
        enemy = (TEAM[:, None] != TEAM[None, :]) & alive[None, :]
        valid = enemy & (d <= DR_RANGE)
        nearest = jnp.argmin(jnp.where(valid, d, 1e9), axis=1)
        fid = focus_id[TEAM]
        f_on = (focus_t[TEAM] > 0) & alive[fid] & (TEAM[fid] != TEAM)
        f_ok = f_on & (d[jnp.arange(8), fid] <= DR_RANGE * 1.25)
        target = jnp.where(f_ok, fid, nearest)
        has_t = f_ok | jnp.any(valid, axis=1)
        cd = jnp.maximum(state.cd - 1, 0)
        fire = alive & (cd <= 0) & has_t
        raw = DR_DMG * jnp.where(f_ok, DR_FOCUS_MULT, 1.0) * jnp.where(sh_d, DR_SHIELD_DEALT, 1.0)
        eff = raw * jnp.where(shield[TEAM[target]], DR_SHIELD_TAKEN, 1.0) * fire.astype(F32)
        taken = jnp.zeros((8,), F32).at[target].add(eff)
        new_hp = jnp.maximum(state.hp - taken, 0.0)
        new_alive = alive & (new_hp > 0.0)
        cd = jnp.where(fire, DR_CD, cd)
        dealt = jnp.stack([jnp.sum(jnp.where(TEAM == 0, eff, 0.0)), jnp.sum(jnp.where(TEAM == 1, eff, 0.0))])
        died = alive & (~new_alive)
        kills = jnp.stack([jnp.sum(died & (TEAM == 1)), jnp.sum(died & (TEAM == 0))]).astype(F32)

        hp0 = jnp.sum(jnp.where(TEAM == 0, new_hp, 0.0))
        hp1 = jnp.sum(jnp.where(TEAM == 1, new_hp, 0.0))
        n0 = jnp.sum(new_alive & (TEAM == 0))
        n1 = jnp.sum(new_alive & (TEAM == 1))
        t = state.step_count
        wipe = (n0 == 0) | (n1 == 0)
        timeout = (t + 1) >= self.max_steps
        done = wipe | timeout
        winner = jnp.where(hp0 > hp1, 1, jnp.where(hp1 > hp0, 2, 0))
        term = jnp.where(wipe, 3.0, 1.5) * jnp.where(winner == 1, 1.0, jnp.where(winner == 2, -1.0, 0.0))
        r0 = (0.01 * (dealt[0] - dealt[1]) + 0.4 * (kills[0] - kills[1]) + jnp.where(done, term, 0.0)).astype(F32)

        ns = DroneState(t + 1, npos.astype(F32), new_hp.astype(F32), new_alive, cd.astype(I32), tgt.astype(F32), shield, energy.astype(F32),
                        focus_t.astype(I32), focus_id.astype(I32), skill_cd.astype(I32))
        info = {"hp0": hp0, "hp1": hp1, "winner": jnp.where(done, winner, 0)}
        return self._obs(ns), ns, {"agent_0": r0, "agent_1": -r0}, _done_dict(self.agents, done), info

    def _obs(self, st: DroneState):
        out = {}
        sc = jnp.asarray([DR_W, DR_H], F32)
        for idx, agent in enumerate(self.agents):
            order = (jnp.arange(8) + 4 * idx) % 8
            feats = jnp.concatenate(
                [
                    st.pos[order] / sc,
                    (st.hp[order] / DR_HP)[:, None],
                    st.alive[order].astype(F32)[:, None],
                    (st.cd[order].astype(F32) / DR_CD)[:, None],
                ],
                axis=1,
            )
            me, ot = idx, 1 - idx
            glob = jnp.concatenate(
                [
                    st.squad_tgt[me] / sc,
                    st.squad_tgt[ot] / sc,
                    jnp.stack(
                        [
                            st.shield_on[me].astype(F32),
                            st.shield_on[ot].astype(F32),
                            st.energy[me] / 100.0,
                            st.energy[ot] / 100.0,
                            st.focus_t[me].astype(F32) / DR_FOCUS_T,
                            st.focus_t[ot].astype(F32) / DR_FOCUS_T,
                            st.skill_cd[me].astype(F32) / DR_FOCUS_CD,
                            st.step_count.astype(F32) / self.max_steps,
                        ]
                    ),
                ]
            )
            out[agent] = jnp.clip(jnp.concatenate([feats.reshape(-1), glob]), -10.0, 10.0).astype(F32)
        return out


def _dr_heuristic(state: DroneState, agent_idx, key):
    """Focus fire + stand-off: skill when an enemy is near, shield when behind on HP, otherwise
    attack-move to a point at ~0.72 range from the nearest enemy drone."""
    del key
    idx = jnp.asarray(agent_idx, I32)
    mine = (TEAM == idx) & state.alive
    en = (TEAM != idx) & state.alive
    n_m = jnp.sum(mine)
    n_e = jnp.sum(en)
    pos = state.pos
    cen = jnp.sum(jnp.where(mine[:, None], pos, 0.0), axis=0) / jnp.maximum(n_m, 1)
    d_en = jnp.where(en, jnp.sqrt(jnp.sum((pos - cen[None, :]) ** 2, axis=-1)), 1e9)
    e_id = jnp.argmin(d_en)
    e_pos = pos[e_id]
    de = d_en[e_id]
    hp_m = jnp.sum(jnp.where(mine, state.hp, 0.0))
    hp_e = jnp.sum(jnp.where(en, state.hp, 0.0))
    shield = state.shield_on[idx]
    energy = state.energy[idx]
    do_focus = (state.skill_cd[idx] <= 0) & (de <= DR_RANGE * 1.4) & (n_e > 0) & (n_m > 0)
    want_on = jnp.where(
        shield,
        (energy > 6.0) & (de < DR_RANGE * 2.0),
        (hp_m < 0.85 * hp_e) & (de < DR_RANGE * 1.6) & (energy >= 40.0),
    )
    toggle = want_on != shield
    dirv = (cen - e_pos) / (jnp.sqrt(jnp.sum((cen - e_pos) ** 2)) + 1e-6)
    stand = e_pos + dirv * (0.72 * DR_RANGE)
    stand = jnp.clip(stand, jnp.asarray([0.1, 0.1], F32), jnp.asarray([DR_W - 0.1, DR_H - 0.1], F32))
    cx = jnp.clip((stand[0] / (DR_W / DR_COLS)).astype(I32), 0, DR_COLS - 1)
    cy = jnp.clip((stand[1] / (DR_H / DR_ROWS)).astype(I32), 0, DR_ROWS - 1)
    cell = cy * DR_COLS + cx
    t_tgt = state.squad_tgt[idx]
    ccx = jnp.clip((t_tgt[0] / (DR_W / DR_COLS)).astype(I32), 0, DR_COLS - 1)
    ccy = jnp.clip((t_tgt[1] / (DR_H / DR_ROWS)).astype(I32), 0, DR_ROWS - 1)
    need_move = (cell != (ccy * DR_COLS + ccx)) & (n_e > 0)
    act = jnp.where(do_focus, DR_COLS * DR_ROWS + 2, jnp.where(toggle, DR_COLS * DR_ROWS + 1, jnp.where(need_move, 1 + cell, 0)))
    return act.astype(I32)


PACK_ENVS: dict[str, type[MultiAgentEnv]] = {
    "frontline_hex_v2": FrontlineHexEnv,
    "coop_bastion_td_v2": CoopBastionTDEnv,
    "shepherd_pasture_v2": ShepherdPastureEnv,
    "drone_swarm_cmd_v2": DroneSwarmCmdEnv,
}

PACK_HEURISTICS: dict[str, Callable] = {
    "frontline_hex_v2": _hex_heuristic,
    "coop_bastion_td_v2": _td_heuristic,
    "shepherd_pasture_v2": _sh_heuristic,
    "drone_swarm_cmd_v2": _dr_heuristic,
}
