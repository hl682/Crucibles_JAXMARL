"""Blast Arena: Arcade Party Mechanics (v2 Flagship JAX MARL Environment).

Pure-JAX multiplayer grid bomb battle:
- Grid layout with indestructible outer walls and interior pillars, destructible crates.
- Fixed-capacity bomb buffer (MAX_BOMBS = num_agents * 4) with branchless prefix-sum blast propagation.
- Simultaneous motion conflict and head-on swap resolution via conflict matrix.
- Tactical crate destruction, powerup drops (Bomb Capacity, Blast Range, Speed Boost).
- Pure-JAX functional kernel, 100% jax.jit and jax.vmap compatible.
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

GRID_W = 11
GRID_H = 11
MAX_STEPS = 180
MAX_BOMBS = 8
BOMB_FUSE_TICKS = 8
BLAST_DURATION_TICKS = 2

# Tile IDs
TILE_EMPTY = 0
TILE_WALL = 1
TILE_CRATE = 2
TILE_POWER_BOMB = 3
TILE_POWER_RANGE = 4
TILE_POWER_SPEED = 5
NUM_TILE_TYPES = 6

DIRS = jnp.array([[0, -1], [0, 1], [-1, 0], [1, 0]], dtype=jnp.int32)
STEPS = jnp.arange(1, 6, dtype=jnp.int32)


def _build_static_walls() -> jax.Array:
    walls = jnp.zeros((GRID_H, GRID_W), dtype=jnp.bool_)
    # Outer boundaries
    walls = walls.at[0, :].set(True)
    walls = walls.at[GRID_H - 1, :].set(True)
    walls = walls.at[:, 0].set(True)
    walls = walls.at[:, GRID_W - 1].set(True)
    # Fixed interior indestructible pillars (even coordinates 2, 4, 6, 8)
    for r in range(2, GRID_H - 1, 2):
        for c in range(2, GRID_W - 1, 2):
            walls = walls.at[r, c].set(True)
    return walls


STATIC_WALLS = _build_static_walls()

# Designated initial spawn coordinates for 2 agents
INITIAL_SPAWN_POS = jnp.array([[1, 1], [GRID_W - 2, GRID_H - 2]], dtype=jnp.int32)


def _build_spawn_mask() -> jax.Array:
    mask = jnp.zeros((GRID_H, GRID_W), dtype=jnp.bool_)
    # Agent 0 spawn zone (top-left)
    mask = mask.at[1, 1].set(True)
    mask = mask.at[1, 2].set(True)
    mask = mask.at[2, 1].set(True)
    # Agent 1 spawn zone (bottom-right)
    mask = mask.at[GRID_H - 2, GRID_W - 2].set(True)
    mask = mask.at[GRID_H - 2, GRID_W - 3].set(True)
    mask = mask.at[GRID_H - 3, GRID_W - 2].set(True)
    return mask


SPAWN_ZONE_MASK = _build_spawn_mask()


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class BlastArenaState:
    step_count: jax.Array        # () int32
    grid: jax.Array              # (H, W) int32: 0=Empty, 1=Wall, 2=Crate, 3=PowerBomb, 4=PowerRange, 5=PowerSpeed
    agent_pos: jax.Array         # (num_agents, 2) int32 [x, y]
    agent_alive: jax.Array       # (num_agents,) bool
    agent_bombs_avail: jax.Array # (num_agents,) int32
    agent_max_bombs: jax.Array   # (num_agents,) int32
    agent_range: jax.Array       # (num_agents,) int32
    agent_speed: jax.Array       # (num_agents,) int32
    agent_score: jax.Array       # (num_agents,) int32
    bomb_pos: jax.Array          # (MAX_BOMBS, 2) int32
    bomb_timer: jax.Array        # (MAX_BOMBS,) int32
    bomb_range: jax.Array        # (MAX_BOMBS,) int32
    bomb_owner: jax.Array        # (MAX_BOMBS,) int32
    bomb_active: jax.Array       # (MAX_BOMBS,) bool
    blast_grid: jax.Array        # (H, W) int32

    def tree_flatten(self):
        children = (
            self.step_count,
            self.grid,
            self.agent_pos,
            self.agent_alive,
            self.agent_bombs_avail,
            self.agent_max_bombs,
            self.agent_range,
            self.agent_speed,
            self.agent_score,
            self.bomb_pos,
            self.bomb_timer,
            self.bomb_range,
            self.bomb_owner,
            self.bomb_active,
            self.blast_grid,
        )
        return children, None

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        return cls(*children)


def _compute_all_blasts(
    bomb_pos: jax.Array,    # (MAX_BOMBS, 2)
    bomb_range: jax.Array,  # (MAX_BOMBS,)
    det_flags: jax.Array,   # (MAX_BOMBS,)
    grid: jax.Array,        # (GRID_H, GRID_W)
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    rc = bomb_pos[:, None, None, :] + DIRS[None, :, None, :] * STEPS[None, None, :, None]
    rx = rc[:, :, :, 0]
    ry = rc[:, :, :, 1]
    in_bounds = (rx >= 0) & (rx < GRID_W) & (ry >= 0) & (ry < GRID_H)
    rx_s = jnp.clip(rx, 0, GRID_W - 1)
    ry_s = jnp.clip(ry, 0, GRID_H - 1)

    tiles = grid[ry_s, rx_s]
    is_wall = in_bounds & (tiles == TILE_WALL)
    is_crate = in_bounds & (tiles == TILE_CRATE)
    is_blocking = is_wall | is_crate

    cum = jnp.cumsum(is_blocking.astype(jnp.int32), axis=-1)
    prior_blocks = jnp.concatenate(
        [jnp.zeros((MAX_BOMBS, 4, 1), dtype=jnp.int32), cum[:, :, :-1]],
        axis=-1,
    )
    can_prop = (prior_blocks == 0) & (STEPS[None, None, :] <= bomb_range[:, None, None]) & in_bounds
    ray_blast = can_prop & (~is_wall) & det_flags[:, None, None]
    ray_crate = can_prop & is_crate & det_flags[:, None, None]

    # Combine centers and rays
    cy = bomb_pos[:, 1]
    cx = bomb_pos[:, 0]
    all_y = jnp.concatenate([cy, ry_s.reshape(-1)])
    all_x = jnp.concatenate([cx, rx_s.reshape(-1)])
    all_hit = jnp.concatenate([det_flags, ray_blast.reshape(-1)])

    blast_mask = jnp.zeros((GRID_H, GRID_W), dtype=jnp.bool_).at[all_y, all_x].max(all_hit)
    crate_mask = jnp.zeros((GRID_H, GRID_W), dtype=jnp.bool_).at[ry_s.reshape(-1), rx_s.reshape(-1)].max(ray_crate.reshape(-1))

    return blast_mask, crate_mask, ray_blast, ray_crate, ry_s, rx_s


class BlastArenaEnv(MultiAgentEnv[BlastArenaState]):
    """Pure-JAX 2-Agent Competitive Blast Arena environment (blast_arena_v2)."""

    name = "blast_arena_v2"

    def __init__(self, max_steps: int = MAX_STEPS):
        self.max_steps = max_steps
        self.num_agents = 2
        self.agents = ["agent_0", "agent_1"]
        # Flat observation vector:
        # grid: 121, blast_grid: 121, bombs: 40, ego: 8, opp: 6, step: 1 -> 297 floats
        self.obs_dim = GRID_H * GRID_W * 2 + MAX_BOMBS * 5 + 15
        self.observation_spaces = {
            a: Box(low=0.0, high=1.0, shape=(self.obs_dim,), dtype=jnp.float32)
            for a in self.agents
        }
        self.action_spaces = {
            a: Discrete(NUM_ARCADE_ACTIONS) for a in self.agents
        }

    @partial(jax.jit, static_argnums=(0,))
    def reset(self, key: jax.Array) -> tuple[dict[str, jax.Array], BlastArenaState]:
        k_crates, k_key = jax.random.split(key)

        # Destructible crates generated with 70% probability in non-wall, non-spawn tiles
        crate_roll = jax.random.uniform(k_crates, shape=(GRID_H, GRID_W)) < 0.70
        is_crate = crate_roll & (~STATIC_WALLS) & (~SPAWN_ZONE_MASK)

        grid = jnp.where(
            STATIC_WALLS,
            TILE_WALL,
            jnp.where(is_crate, TILE_CRATE, TILE_EMPTY),
        )

        state = BlastArenaState(
            step_count=jnp.int32(0),
            grid=grid,
            agent_pos=INITIAL_SPAWN_POS,
            agent_alive=jnp.array([True, True], dtype=jnp.bool_),
            agent_bombs_avail=jnp.array([1, 1], dtype=jnp.int32),
            agent_max_bombs=jnp.array([1, 1], dtype=jnp.int32),
            agent_range=jnp.array([2, 2], dtype=jnp.int32),
            agent_speed=jnp.array([1, 1], dtype=jnp.int32),
            agent_score=jnp.zeros((2,), dtype=jnp.int32),
            bomb_pos=jnp.zeros((MAX_BOMBS, 2), dtype=jnp.int32),
            bomb_timer=jnp.zeros((MAX_BOMBS,), dtype=jnp.int32),
            bomb_range=jnp.zeros((MAX_BOMBS,), dtype=jnp.int32),
            bomb_owner=jnp.zeros((MAX_BOMBS,), dtype=jnp.int32),
            bomb_active=jnp.zeros((MAX_BOMBS,), dtype=jnp.bool_),
            blast_grid=jnp.zeros((GRID_H, GRID_W), dtype=jnp.int32),
        )
        return self._get_obs(state), state

    @partial(jax.jit, static_argnums=(0,))
    def step_env(
        self,
        key: jax.Array,
        state: BlastArenaState,
        actions: dict[str, jax.Array],
    ) -> tuple[
        dict[str, jax.Array],
        BlastArenaState,
        dict[str, jax.Array],
        dict[str, jax.Array],
        dict[str, Any],
    ]:
        k_drop, key = jax.random.split(key)
        act_arr = jnp.stack([
            jnp.asarray(actions["agent_0"], jnp.int32),
            jnp.asarray(actions["agent_1"], jnp.int32),
        ])

        # -------------------------------------------------------------
        # 1. Agent Motion & Static Obstacle Check
        # -------------------------------------------------------------
        deltas = ACTION_DELTAS[jnp.clip(act_arr, 0, 5)]
        tentative_pos = state.agent_pos + deltas

        in_bounds = (
            (tentative_pos[:, 0] >= 0)
            & (tentative_pos[:, 0] < GRID_W)
            & (tentative_pos[:, 1] >= 0)
            & (tentative_pos[:, 1] < GRID_H)
        )
        tx = jnp.clip(tentative_pos[:, 0], 0, GRID_W - 1)
        ty = jnp.clip(tentative_pos[:, 1], 0, GRID_H - 1)
        tile_at_target = state.grid[ty, tx]

        tile_walkable = (tile_at_target != TILE_WALL) & (tile_at_target != TILE_CRATE)

        # Active bombs act as solid obstacles unless agent is already standing on that bomb
        has_bomb_0 = jnp.any(
            state.bomb_active & (state.bomb_pos[:, 0] == tx[0]) & (state.bomb_pos[:, 1] == ty[0])
        )
        has_bomb_1 = jnp.any(
            state.bomb_active & (state.bomb_pos[:, 0] == tx[1]) & (state.bomb_pos[:, 1] == ty[1])
        )
        is_cur_0 = (tx[0] == state.agent_pos[0, 0]) & (ty[0] == state.agent_pos[0, 1])
        is_cur_1 = (tx[1] == state.agent_pos[1, 0]) & (ty[1] == state.agent_pos[1, 1])
        bomb_walkable_0 = (~has_bomb_0) | is_cur_0
        bomb_walkable_1 = (~has_bomb_1) | is_cur_1
        bomb_walkable = jnp.stack([bomb_walkable_0, bomb_walkable_1])

        passable = in_bounds & tile_walkable & bomb_walkable & state.agent_alive
        cand_pos = jnp.where(passable[:, None], jnp.stack([tx, ty], axis=-1), state.agent_pos)

        # -------------------------------------------------------------
        # 2. Motion Conflict Resolution (Same Tile & Head-on Swap)
        # -------------------------------------------------------------
        same_target = jnp.all(cand_pos[0] == cand_pos[1])
        swap_conflict = (
            jnp.all(cand_pos[0] == state.agent_pos[1])
            & jnp.all(cand_pos[1] == state.agent_pos[0])
        )
        has_conflict = state.agent_alive[0] & state.agent_alive[1] & (same_target | swap_conflict)
        resolved_pos = jnp.where(has_conflict, state.agent_pos, cand_pos)

        # -------------------------------------------------------------
        # 3. Powerup Collection
        # -------------------------------------------------------------
        grid = state.grid
        agent_max_bombs = state.agent_max_bombs
        agent_bombs_avail = state.agent_bombs_avail
        agent_range = state.agent_range
        agent_speed = state.agent_speed
        powerup_collected = jnp.zeros((2,), dtype=jnp.bool_)

        for idx in range(2):
            arrived_tile = grid[resolved_pos[idx, 1], resolved_pos[idx, 0]]
            is_pup = state.agent_alive[idx] & (arrived_tile >= TILE_POWER_BOMB)
            powerup_collected = powerup_collected.at[idx].set(is_pup)

            got_bomb = is_pup & (arrived_tile == TILE_POWER_BOMB)
            got_range = is_pup & (arrived_tile == TILE_POWER_RANGE)
            got_speed = is_pup & (arrived_tile == TILE_POWER_SPEED)

            new_max = jnp.where(got_bomb, jnp.minimum(agent_max_bombs[idx] + 1, 4), agent_max_bombs[idx])
            new_avail = jnp.where(got_bomb, jnp.minimum(agent_bombs_avail[idx] + 1, 4), agent_bombs_avail[idx])
            new_range = jnp.where(got_range, jnp.minimum(agent_range[idx] + 1, 5), agent_range[idx])
            new_speed = jnp.where(got_speed, jnp.minimum(agent_speed[idx] + 1, 3), agent_speed[idx])

            agent_max_bombs = agent_max_bombs.at[idx].set(new_max)
            agent_bombs_avail = agent_bombs_avail.at[idx].set(new_avail)
            agent_range = agent_range.at[idx].set(new_range)
            agent_speed = agent_speed.at[idx].set(new_speed)

            grid = grid.at[resolved_pos[idx, 1], resolved_pos[idx, 0]].set(
                jnp.where(is_pup, TILE_EMPTY, arrived_tile)
            )

        # -------------------------------------------------------------
        # 4. Bomb Placement (Action 5)
        # -------------------------------------------------------------
        bomb_active = state.bomb_active
        bomb_pos = state.bomb_pos
        bomb_timer = state.bomb_timer
        bomb_range = state.bomb_range
        bomb_owner = state.bomb_owner

        for idx in range(2):
            wants_bomb = state.agent_alive[idx] & (act_arr[idx] == ACTION_INTERACT)
            has_avail = agent_bombs_avail[idx] > 0
            tile_has_bomb = jnp.any(
                bomb_active
                & (bomb_pos[:, 0] == resolved_pos[idx, 0])
                & (bomb_pos[:, 1] == resolved_pos[idx, 1])
            )
            free_slots = ~bomb_active[4 * idx : 4 * idx + 4]
            has_slot = jnp.any(free_slots)

            can_place = wants_bomb & has_avail & (~tile_has_bomb) & has_slot
            chosen_slot = 4 * idx + jnp.argmax(free_slots)

            bomb_active = bomb_active.at[chosen_slot].set(
                jnp.where(can_place, True, bomb_active[chosen_slot])
            )
            bomb_pos = bomb_pos.at[chosen_slot].set(
                jnp.where(can_place, resolved_pos[idx], bomb_pos[chosen_slot])
            )
            bomb_timer = bomb_timer.at[chosen_slot].set(
                jnp.where(can_place, BOMB_FUSE_TICKS, bomb_timer[chosen_slot])
            )
            bomb_range = bomb_range.at[chosen_slot].set(
                jnp.where(can_place, agent_range[idx], bomb_range[chosen_slot])
            )
            bomb_owner = bomb_owner.at[chosen_slot].set(
                jnp.where(can_place, idx, bomb_owner[chosen_slot])
            )
            agent_bombs_avail = agent_bombs_avail.at[idx].set(
                jnp.where(can_place, agent_bombs_avail[idx] - 1, agent_bombs_avail[idx])
            )

        # -------------------------------------------------------------
        # 5. Bomb Timer Decrement & Chain Detonation
        # -------------------------------------------------------------
        # Only bombs that were active prior to this step's placement count down
        old_active = state.bomb_active
        bomb_timer = jnp.where(old_active, state.bomb_timer - 1, bomb_timer)

        init_det = old_active & (bomb_timer <= 0)

        # Fully transitive chain reaction pass (up to MAX_BOMBS degrees)
        def _chain_step(i, det_mask):
            blast_step, _, _, _, _, _ = _compute_all_blasts(bomb_pos, bomb_range, det_mask, grid)
            new_hits = bomb_active & blast_step[bomb_pos[:, 1], bomb_pos[:, 0]]
            return det_mask | new_hits

        final_det = jax.lax.fori_loop(0, MAX_BOMBS, _chain_step, init_det)

        # Compute full blast propagation and tile hits
        (
            final_blast_mask,
            final_crate_mask,
            ray_blast,
            ray_crate,
            ry_s,
            rx_s,
        ) = _compute_all_blasts(bomb_pos, bomb_range, final_det, grid)

        # Refund detonated bombs to owners and deactivate slots
        for idx in range(2):
            det_for_idx = jnp.sum((final_det & (bomb_owner == idx)).astype(jnp.int32))
            agent_bombs_avail = agent_bombs_avail.at[idx].set(
                jnp.minimum(agent_bombs_avail[idx] + det_for_idx, agent_max_bombs[idx])
            )

        bomb_active = jnp.where(final_det, False, bomb_active)
        bomb_timer = jnp.where(final_det, 0, bomb_timer)

        # -------------------------------------------------------------
        # 6. Grid Updates (Blast Ticks, Powerup Vaporization, Crate Spawns)
        # -------------------------------------------------------------
        next_blast_grid = jnp.where(
            final_blast_mask,
            BLAST_DURATION_TICKS,
            jnp.maximum(0, state.blast_grid - 1),
        )

        # Blast vaporizes existing items on the ground
        powerup_vaporized = (grid >= TILE_POWER_BOMB) & final_blast_mask
        grid = jnp.where(powerup_vaporized, TILE_EMPTY, grid)

        # Destroyed crates roll for random powerup drops
        rand_drop = jax.random.uniform(k_drop, shape=(GRID_H, GRID_W))
        spawned_pup = jnp.where(
            rand_drop < 0.15,
            TILE_POWER_BOMB,
            jnp.where(
                rand_drop < 0.30,
                TILE_POWER_RANGE,
                jnp.where(rand_drop < 0.45, TILE_POWER_SPEED, TILE_EMPTY),
            ),
        )
        grid = jnp.where(final_crate_mask, spawned_pup, grid)

        # -------------------------------------------------------------
        # 7. Damage, Eliminations & Rewards
        # -------------------------------------------------------------
        next_alive = state.agent_alive
        for idx in range(2):
            px, py = resolved_pos[idx, 0], resolved_pos[idx, 1]
            hit = state.agent_alive[idx] & (
                final_blast_mask[py, px] | (state.blast_grid[py, px] > 0)
            )
            next_alive = next_alive.at[idx].set(jnp.where(hit, False, next_alive[idx]))

        rewards = {}
        next_score = state.agent_score

        cx = bomb_pos[:, 0]
        cy = bomb_pos[:, 1]
        all_x_0 = jnp.concatenate([cx[:4], rx_s[:4].reshape(-1)])
        all_y_0 = jnp.concatenate([cy[:4], ry_s[:4].reshape(-1)])
        all_hit_0 = jnp.concatenate([final_det[:4], ray_blast[:4].reshape(-1)])

        all_x_1 = jnp.concatenate([cx[4:], rx_s[4:].reshape(-1)])
        all_y_1 = jnp.concatenate([cy[4:], ry_s[4:].reshape(-1)])
        all_hit_1 = jnp.concatenate([final_det[4:], ray_blast[4:].reshape(-1)])

        # Crates destroyed per agent
        crate_mask_0 = jnp.zeros((GRID_H, GRID_W), dtype=jnp.bool_).at[ry_s[:4].reshape(-1), rx_s[:4].reshape(-1)].max(ray_crate[:4].reshape(-1))
        crate_mask_1 = jnp.zeros((GRID_H, GRID_W), dtype=jnp.bool_).at[ry_s[4:].reshape(-1), rx_s[4:].reshape(-1)].max(ray_crate[4:].reshape(-1))
        crates_dest_0 = jnp.sum((crate_mask_0 & (state.grid == TILE_CRATE)).astype(jnp.int32))
        crates_dest_1 = jnp.sum((crate_mask_1 & (state.grid == TILE_CRATE)).astype(jnp.int32))

        # Opponent kill / self-kill
        opp_hit_by_0 = state.agent_alive[1] & jnp.any(all_hit_0 & (all_x_0 == resolved_pos[1, 0]) & (all_y_0 == resolved_pos[1, 1]))
        self_hit_by_0 = state.agent_alive[0] & jnp.any(all_hit_0 & (all_x_0 == resolved_pos[0, 0]) & (all_y_0 == resolved_pos[0, 1]))

        opp_hit_by_1 = state.agent_alive[0] & jnp.any(all_hit_1 & (all_x_1 == resolved_pos[0, 0]) & (all_y_1 == resolved_pos[0, 1]))
        self_hit_by_1 = state.agent_alive[1] & jnp.any(all_hit_1 & (all_x_1 == resolved_pos[1, 0]) & (all_y_1 == resolved_pos[1, 1]))

        rew_0 = (
            crates_dest_0.astype(jnp.float32) * 1.0
            + powerup_collected[0].astype(jnp.float32) * 0.5
            + jnp.where(opp_hit_by_0, 10.0, 0.0)
            - jnp.where(self_hit_by_0, 5.0, 0.0)
        )
        rew_1 = (
            crates_dest_1.astype(jnp.float32) * 1.0
            + powerup_collected[1].astype(jnp.float32) * 0.5
            + jnp.where(opp_hit_by_1, 10.0, 0.0)
            - jnp.where(self_hit_by_1, 5.0, 0.0)
        )

        rewards["agent_0"] = rew_0
        rewards["agent_1"] = rew_1
        next_score = next_score.at[0].add(rew_0.astype(jnp.int32))
        next_score = next_score.at[1].add(rew_1.astype(jnp.int32))

        # -------------------------------------------------------------
        # 8. Termination & State Assembly
        # -------------------------------------------------------------
        next_step = state.step_count + 1
        num_alive = jnp.sum(next_alive.astype(jnp.int32))
        any_done = (next_step >= self.max_steps) | (num_alive <= 1)
        dones = {a: any_done for a in self.agents}
        dones["__all__"] = any_done

        next_state = BlastArenaState(
            step_count=next_step,
            grid=grid,
            agent_pos=resolved_pos,
            agent_alive=next_alive,
            agent_bombs_avail=agent_bombs_avail,
            agent_max_bombs=agent_max_bombs,
            agent_range=agent_range,
            agent_speed=agent_speed,
            agent_score=next_score,
            bomb_pos=bomb_pos,
            bomb_timer=bomb_timer,
            bomb_range=bomb_range,
            bomb_owner=bomb_owner,
            bomb_active=bomb_active,
            blast_grid=next_blast_grid,
        )

        obs = self._get_obs(next_state)
        info = {
            "score": next_score,
            "alive": next_alive,
            "step": next_step,
        }
        return obs, next_state, rewards, dones, info

    def _get_obs(self, state: BlastArenaState) -> dict[str, jax.Array]:
        grid_norm = state.grid.reshape(-1).astype(jnp.float32) / 5.0
        blast_norm = jnp.clip(
            state.blast_grid.reshape(-1).astype(jnp.float32) / float(BLAST_DURATION_TICKS),
            0.0,
            1.0,
        )
        bomb_feats = jnp.concatenate(
            [
                state.bomb_pos[:, 0].astype(jnp.float32) / float(GRID_W - 1),
                state.bomb_pos[:, 1].astype(jnp.float32) / float(GRID_H - 1),
                state.bomb_timer.astype(jnp.float32) / float(BOMB_FUSE_TICKS),
                state.bomb_range.astype(jnp.float32) / 5.0,
                state.bomb_active.astype(jnp.float32),
            ]
        )
        step_feat = jnp.array([state.step_count.astype(jnp.float32) / float(self.max_steps)])

        obs_dict: dict[str, jax.Array] = {}
        for idx, name in enumerate(self.agents):
            other = 1 - idx
            ego = jnp.array(
                [
                    state.agent_pos[idx, 0].astype(jnp.float32) / float(GRID_W - 1),
                    state.agent_pos[idx, 1].astype(jnp.float32) / float(GRID_H - 1),
                    state.agent_alive[idx].astype(jnp.float32),
                    state.agent_bombs_avail[idx].astype(jnp.float32) / 4.0,
                    state.agent_max_bombs[idx].astype(jnp.float32) / 4.0,
                    state.agent_range[idx].astype(jnp.float32) / 5.0,
                    state.agent_speed[idx].astype(jnp.float32) / 3.0,
                    jnp.clip(state.agent_score[idx].astype(jnp.float32) / 100.0, 0.0, 1.0),
                ],
                dtype=jnp.float32,
            )
            opp = jnp.array(
                [
                    state.agent_pos[other, 0].astype(jnp.float32) / float(GRID_W - 1),
                    state.agent_pos[other, 1].astype(jnp.float32) / float(GRID_H - 1),
                    state.agent_alive[other].astype(jnp.float32),
                    state.agent_max_bombs[other].astype(jnp.float32) / 4.0,
                    state.agent_range[other].astype(jnp.float32) / 5.0,
                    jnp.clip(state.agent_score[other].astype(jnp.float32) / 100.0, 0.0, 1.0),
                ],
                dtype=jnp.float32,
            )
            # Total size: 121 + 121 + 40 + 8 + 6 + 1 = 297
            obs_dict[name] = jnp.concatenate([grid_norm, blast_norm, bomb_feats, ego, opp, step_feat])
        return obs_dict
