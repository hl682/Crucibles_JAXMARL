"""Fog Tactics (v2 Flagship JAX MARL Environment).

Flagship Partial Observability and Micro-Control multi-agent environment:
- 2 adversarial teams (Team 0 vs Team 1) on a tactical grid arena.
- Vectorized broadcast Fog-of-War (FoW) masking: pairwise Euclidean distance coverage
  evaluated across spatial grid coordinates in pure JAX without loops.
- Dynamic observation zero-masking: unseen enemy units and unrevealed resource nodes
  outside friendly team vision are masked to invalid values (pos -1.0, hp 0.0).
- Finite-capacity mineral nodes with stepwise harvesting and base depot banking.
- Ability cooldown registers gating Dash, Shield, and Attack micro-actions.
- Pure-JAX functional transitions matching JaxMARL MultiAgentEnv contract.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Any
import jax
import jax.numpy as jnp

from crucibles_jaxmarl.core import (
    ACTION_DELTAS,
    ACTION_DOWN,
    ACTION_INTERACT,
    ACTION_LEFT,
    ACTION_NOOP,
    ACTION_RIGHT,
    ACTION_UP,
    MultiAgentEnv,
)
from crucibles_jaxmarl.spaces import Box, Discrete

# Arena configuration
ARENA_W = 16
ARENA_H = 16
MAX_STEPS = 180

# Vision & ability radii
R_VIS = 4.0
R_VIS_SQ = 16.0
R_BASE_VIS = 3.0
R_BASE_VIS_SQ = 9.0
R_ATTACK = 3.0
R_ATTACK_SQ = 9.0

# Action space definitions
# 0: NOOP, 1: UP, 2: DOWN, 3: LEFT, 4: RIGHT
# 5: HARVEST / INTERACT (mine mineral or deposit at base depot)
# 6: ATTACK (fire laser / weapon at nearest visible enemy in attack range)
# 7: DASH (burst-dash 2 tiles forward in facing direction)
# 8: SHIELD (activate plasma barrier shield)
ACTION_HARVEST = 5
ACTION_ATTACK = 6
ACTION_DASH = 7
ACTION_SHIELD = 8
NUM_TACTICS_ACTIONS = 9

# Unit & gameplay stats
MAX_CARGO = 3
MAX_HP = 100
MAX_SHIELD = 50
SHIELD_BOOST = 25
ATTACK_DAMAGE = 20

# Cooldown durations in steps
CD_DASH = 3
CD_SHIELD = 5
CD_ATTACK = 2

# Resource node stats
NUM_NODES = 4
INITIAL_NODE_CAPACITY = 10


def _build_static_arena() -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Constructs static arena walls, base depots, and mineral node coordinates."""
    solid = jnp.zeros((ARENA_H, ARENA_W), dtype=jnp.bool_)

    # Outer perimeter walls
    solid = solid.at[0, :].set(True)
    solid = solid.at[ARENA_H - 1, :].set(True)
    solid = solid.at[:, 0].set(True)
    solid = solid.at[:, ARENA_W - 1].set(True)

    # Tactical cover formations (symmetric obstacles)
    # Upper-left quadrant cover
    solid = solid.at[4, 4].set(True)
    solid = solid.at[4, 5].set(True)
    solid = solid.at[5, 4].set(True)

    # Lower-right quadrant cover
    solid = solid.at[11, 11].set(True)
    solid = solid.at[11, 10].set(True)
    solid = solid.at[10, 11].set(True)

    # Central tactical choke obstacles
    solid = solid.at[6, 9].set(True)
    solid = solid.at[9, 6].set(True)
    solid = solid.at[7, 8].set(True)
    solid = solid.at[8, 7].set(True)

    # Base depots: Team 0 at (2, 2), Team 1 at (13, 13)
    base_pos = jnp.array([[2, 2], [13, 13]], dtype=jnp.int32)

    # Mineral resource nodes: 4 nodes placed symmetrically
    node_pos = jnp.array(
        [
            [3, 8],    # Mid-left lane
            [12, 7],   # Mid-right lane
            [7, 3],    # Upper-mid lane
            [8, 12],   # Lower-mid lane
        ],
        dtype=jnp.int32,
    )

    # Spatial coordinates grid (H, W, 2)
    grid_y, grid_x = jnp.meshgrid(jnp.arange(ARENA_H), jnp.arange(ARENA_W), indexing="ij")
    grid_coords = jnp.stack([grid_x, grid_y], axis=-1)  # (H, W, 2)

    return solid, base_pos, node_pos, grid_coords


ARENA_SOLID, BASE_POS, NODE_POS, GRID_COORDS = _build_static_arena()


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class FogTacticsState:
    """Immutable state representation of the Fog Tactics skirmish environment."""

    step_count: jax.Array        # () int32
    unit_pos: jax.Array          # (U, 2) int32 [x, y]
    unit_dir: jax.Array          # (U,) int32 facing direction (1:UP, 2:DOWN, 3:LEFT, 4:RIGHT)
    unit_hp: jax.Array           # (U,) int32 (0..100)
    unit_team: jax.Array         # (U,) int32 (0 or 1)
    unit_cargo: jax.Array        # (U,) int32 carried minerals (0..MAX_CARGO)
    unit_cooldowns: jax.Array    # (U, 3) int32: [dash_cd, shield_cd, attack_cd]
    unit_shield: jax.Array       # (U,) int32 active barrier HP (0..MAX_SHIELD)
    unit_alive: jax.Array        # (U,) bool alive flag
    node_pos: jax.Array          # (M, 2) int32 mineral node positions
    node_capacity: jax.Array     # (M,) int32 remaining harvestable minerals
    node_active: jax.Array       # (M,) bool active flag
    base_pos: jax.Array          # (2, 2) int32 [team0_base, team1_base]
    base_resources: jax.Array    # (2,) int32 banked team resources
    score: jax.Array             # (2,) int32 cumulative team score
    kills: jax.Array             # (2,) int32 team kills

    def tree_flatten(self):
        children = (
            self.step_count,
            self.unit_pos,
            self.unit_dir,
            self.unit_hp,
            self.unit_team,
            self.unit_cargo,
            self.unit_cooldowns,
            self.unit_shield,
            self.unit_alive,
            self.node_pos,
            self.node_capacity,
            self.node_active,
            self.base_pos,
            self.base_resources,
            self.score,
            self.kills,
        )
        return children, None

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        del aux_data
        return cls(*children)


class FogTacticsEnv(MultiAgentEnv[FogTacticsState]):
    """Pure-JAX Fog of War and Micro-Control Multi-Agent Environment.

    Supports:
    - 2 agents (1v1: agent_0 controls Team 0, agent_1 controls Team 1).
    - 4 agents (2v2: agent_0, agent_1 in Team 0; agent_2, agent_3 in Team 1).
    """

    def __init__(self, num_agents: int = 2, max_steps: int = MAX_STEPS):
        super().__init__()
        if num_agents not in (2, 4):
            raise ValueError(f"FogTacticsEnv supports num_agents in (2, 4), got {num_agents}")

        self.name = "fog_tactics_v2"
        self.num_agents = num_agents
        self.max_steps = max_steps
        self.num_units = num_agents

        if self.num_agents == 2:
            self.agents = ["agent_0", "agent_1"]
            # Unit 0: Team 0; Unit 1: Team 1
            self.initial_teams = jnp.array([0, 1], dtype=jnp.int32)
            self.initial_positions = jnp.array([[2, 3], [13, 12]], dtype=jnp.int32)
            self.initial_dirs = jnp.array([2, 1], dtype=jnp.int32)  # Unit 0 facing down, Unit 1 facing up
        else:
            self.agents = ["agent_0", "agent_1", "agent_2", "agent_3"]
            # Units 0, 1: Team 0; Units 2, 3: Team 1
            self.initial_teams = jnp.array([0, 0, 1, 1], dtype=jnp.int32)
            self.initial_positions = jnp.array(
                [[2, 3], [3, 2], [13, 12], [12, 13]],
                dtype=jnp.int32,
            )
            self.initial_dirs = jnp.array([2, 4, 1, 3], dtype=jnp.int32)

        # Observation dimensions:
        # - Team vision map: 16 * 16 = 256 floats
        # - Bases (friendly & enemy): 2 * 4 = 8 floats
        # - Mineral nodes: 4 * 4 = 16 floats
        # - Friendly units: (num_units // 2) * 10 floats
        # - Enemy units: (num_units // 2) * 7 floats
        # - Global step fraction: 1 float
        units_per_team = self.num_units // 2
        self.obs_dim = (
            (ARENA_H * ARENA_W)
            + 8
            + (NUM_NODES * 4)
            + (units_per_team * 10)
            + (units_per_team * 7)
            + 1
        )

        self.observation_spaces = {
            agent: Box(low=-1.0, high=1.0, shape=(self.obs_dim,), dtype=jnp.float32)
            for agent in self.agents
        }
        self.action_spaces = {
            agent: Discrete(n=NUM_TACTICS_ACTIONS, dtype=jnp.int32)
            for agent in self.agents
        }

    def reset(self, key: jax.Array) -> tuple[dict[str, jax.Array], FogTacticsState]:
        del key
        init_state = FogTacticsState(
            step_count=jnp.int32(0),
            unit_pos=self.initial_positions,
            unit_dir=self.initial_dirs,
            unit_hp=jnp.full((self.num_units,), MAX_HP, dtype=jnp.int32),
            unit_team=self.initial_teams,
            unit_cargo=jnp.zeros((self.num_units,), dtype=jnp.int32),
            unit_cooldowns=jnp.zeros((self.num_units, 3), dtype=jnp.int32),
            unit_shield=jnp.zeros((self.num_units,), dtype=jnp.int32),
            unit_alive=jnp.ones((self.num_units,), dtype=jnp.bool_),
            node_pos=NODE_POS,
            node_capacity=jnp.full((NUM_NODES,), INITIAL_NODE_CAPACITY, dtype=jnp.int32),
            node_active=jnp.ones((NUM_NODES,), dtype=jnp.bool_),
            base_pos=BASE_POS,
            base_resources=jnp.zeros((2,), dtype=jnp.int32),
            score=jnp.zeros((2,), dtype=jnp.int32),
            kills=jnp.zeros((2,), dtype=jnp.int32),
        )
        obs = self._get_obs(init_state)
        return obs, init_state

    def step_env(
        self,
        key: jax.Array,
        state: FogTacticsState,
        actions: dict[str, jax.Array],
    ) -> tuple[
        dict[str, jax.Array],
        FogTacticsState,
        dict[str, jax.Array],
        dict[str, jax.Array],
        dict[str, Any],
    ]:
        del key

        # 1. Decrement ability cooldown registers (clamped at 0)
        cooldowns = jnp.maximum(0, state.unit_cooldowns - 1)

        # 2. Extract action vector for all units
        raw_acts = jnp.stack([actions[agent] for agent in self.agents], axis=0)  # (U,)

        # Only alive units take actions; dead units perform NOOP
        acts = jnp.where(state.unit_alive, raw_acts, jnp.int32(ACTION_NOOP))

        # 3. Update unit facing direction on cardinal movement
        is_cardinal = (acts >= ACTION_UP) & (acts <= ACTION_RIGHT)
        unit_dir = jnp.where(is_cardinal, acts, state.unit_dir)

        # 4. Movement & Dash Resolution
        # Dash ability: requires ACTION_DASH, unit alive, and cooldowns[u, 0] == 0
        can_dash = (acts == ACTION_DASH) & (cooldowns[:, 0] == 0)
        dash_deltas = 2 * ACTION_DELTAS[unit_dir]

        # Normal movement deltas
        cardinal_deltas = ACTION_DELTAS[acts]

        step_deltas = jnp.where(
            can_dash[:, None],
            dash_deltas,
            jnp.where(is_cardinal[:, None], cardinal_deltas, jnp.zeros_like(cardinal_deltas)),
        )

        # Reset dash cooldown register on execution
        cooldowns = cooldowns.at[:, 0].set(
            jnp.where(can_dash, jnp.int32(CD_DASH), cooldowns[:, 0])
        )

        tentative_pos = state.unit_pos + step_deltas

        # Wall & Boundary collision check
        in_bounds = (
            (tentative_pos[:, 0] >= 0)
            & (tentative_pos[:, 0] < ARENA_W)
            & (tentative_pos[:, 1] >= 0)
            & (tentative_pos[:, 1] < ARENA_H)
        )
        clamped_x = jnp.clip(tentative_pos[:, 0], 0, ARENA_W - 1)
        clamped_y = jnp.clip(tentative_pos[:, 1], 0, ARENA_H - 1)
        is_solid = ARENA_SOLID[clamped_y, clamped_x]
        valid_pos = in_bounds & (~is_solid)

        cand_pos = jnp.where(valid_pos[:, None], tentative_pos, state.unit_pos)

        # Pairwise inter-unit collision and swap conflict resolution
        # Compare all pairs (i, j): if cand_pos[i] == cand_pos[j] or head-on swap, bounce back
        pos_i = cand_pos[:, None, :]  # (U, 1, 2)
        pos_j = cand_pos[None, :, :]  # (1, U, 2)
        curr_i = state.unit_pos[:, None, :]
        curr_j = state.unit_pos[None, :, :]

        same_tile = jnp.all(pos_i == pos_j, axis=-1)  # (U, U)
        swap_conflict = jnp.all(pos_i == curr_j, axis=-1) & jnp.all(pos_j == curr_i, axis=-1)

        # Ignore diagonal (self-comparison) and dead units
        mask_pairs = (
            (~jnp.eye(self.num_units, dtype=jnp.bool_))
            & state.unit_alive[:, None]
            & state.unit_alive[None, :]
        )
        conflicts = (same_tile | swap_conflict) & mask_pairs
        unit_has_conflict = jnp.any(conflicts, axis=1)

        resolved_pos = jnp.where(unit_has_conflict[:, None], state.unit_pos, cand_pos)

        # 5. Shield Ability Execution
        can_shield = (acts == ACTION_SHIELD) & (cooldowns[:, 1] == 0)
        unit_shield = jnp.where(
            can_shield,
            jnp.minimum(MAX_SHIELD, state.unit_shield + SHIELD_BOOST),
            state.unit_shield,
        )
        cooldowns = cooldowns.at[:, 1].set(
            jnp.where(can_shield, jnp.int32(CD_SHIELD), cooldowns[:, 1])
        )

        # 6. Team Fog-of-War Coverage Evaluation
        team_vis = self._compute_team_vis(resolved_pos, state.unit_alive, state.unit_team, state.base_pos)

        # 7. Attack Ability Execution
        # Unit u attacks closest enemy within R_ATTACK if cooldowns[u, 2] == 0 and enemy is visible
        can_attack = (acts == ACTION_ATTACK) & (cooldowns[:, 2] == 0)
        cooldowns = cooldowns.at[:, 2].set(
            jnp.where(can_attack, jnp.int32(CD_ATTACK), cooldowns[:, 2])
        )

        unit_hp, unit_shield, unit_alive, dmg_dealt, kills_scored = self._resolve_attacks(
            resolved_pos,
            unit_hp=state.unit_hp,
            unit_shield=unit_shield,
            unit_alive=state.unit_alive,
            unit_team=state.unit_team,
            team_vis=team_vis,
            can_attack=can_attack,
        )

        # 8. Resource Harvesting & Base Depot Banking
        # HARVEST / INTERACT action (action 5):
        # - If adjacent to / on mineral node -> extract 1 mineral into unit cargo
        # - If adjacent to / on friendly base depot -> deposit all carried cargo
        is_interact = acts == ACTION_HARVEST

        node_cap, unit_cargo, harvest_count = self._resolve_harvesting(
            resolved_pos,
            unit_cargo=state.unit_cargo,
            unit_alive=unit_alive,
            is_interact=is_interact,
            node_pos=state.node_pos,
            node_cap=state.node_capacity,
        )
        node_active = node_cap > 0

        base_res, unit_cargo, bank_count = self._resolve_banking(
            resolved_pos,
            unit_cargo=unit_cargo,
            unit_alive=unit_alive,
            unit_team=state.unit_team,
            is_interact=is_interact,
            base_pos=state.base_pos,
            base_res=state.base_resources,
        )

        # 9. Update Scores and Kills
        # Team scores: 10 per mineral banked, 5 per enemy kill
        team_harvest_banks = jnp.array(
            [
                jnp.sum(bank_count * (state.unit_team == 0)),
                jnp.sum(bank_count * (state.unit_team == 1)),
            ],
            dtype=jnp.int32,
        )
        team_kills = jnp.array(
            [
                jnp.sum(kills_scored * (state.unit_team == 0)),
                jnp.sum(kills_scored * (state.unit_team == 1)),
            ],
            dtype=jnp.int32,
        )

        score = state.score + (team_harvest_banks * 10) + (team_kills * 5)
        total_kills = state.kills + team_kills

        # 10. Rewards Calculation
        # Shaping:
        # +0.5 per mineral harvested
        # +2.0 per mineral banked
        # +0.1 * damage dealt, -0.1 * damage taken
        # +5.0 per enemy kill, -5.0 for unit death
        agent_rewards: dict[str, jax.Array] = {}
        for idx, agent in enumerate(self.agents):
            u_team = state.unit_team[idx]
            rew = (
                (harvest_count[idx].astype(jnp.float32) * 0.5)
                + (bank_count[idx].astype(jnp.float32) * 2.0)
                + (dmg_dealt[idx].astype(jnp.float32) * 0.1)
                + (kills_scored[idx].astype(jnp.float32) * 5.0)
            )
            # Subtract death penalty if unit just died this step
            just_died = state.unit_alive[idx] & (~unit_alive[idx])
            rew = jnp.where(just_died, rew - 5.0, rew)
            agent_rewards[agent] = rew

        # 11. Termination Check
        next_step = state.step_count + 1
        done_steps = next_step >= self.max_steps
        team0_alive = jnp.any(unit_alive & (state.unit_team == 0))
        team1_alive = jnp.any(unit_alive & (state.unit_team == 1))
        done_elim = (~team0_alive) | (~team1_alive)
        all_done = done_steps | done_elim

        dones = {agent: all_done for agent in self.agents}
        dones["__all__"] = all_done

        next_state = FogTacticsState(
            step_count=next_step,
            unit_pos=resolved_pos,
            unit_dir=unit_dir,
            unit_hp=unit_hp,
            unit_team=state.unit_team,
            unit_cargo=unit_cargo,
            unit_cooldowns=cooldowns,
            unit_shield=unit_shield,
            unit_alive=unit_alive,
            node_pos=state.node_pos,
            node_capacity=node_cap,
            node_active=node_active,
            base_pos=state.base_pos,
            base_resources=base_res,
            score=score,
            kills=total_kills,
        )

        obs = self._get_obs(next_state)
        info = {
            "step": next_step,
            "team0_score": score[0],
            "team1_score": score[1],
            "team0_kills": total_kills[0],
            "team1_kills": total_kills[1],
            "team0_resources": base_res[0],
            "team1_resources": base_res[1],
        }

        return obs, next_state, agent_rewards, dones, info

    def _compute_team_vis(
        self,
        unit_pos: jax.Array,
        unit_alive: jax.Array,
        unit_team: jax.Array,
        base_pos: jax.Array,
    ) -> jax.Array:
        """Computes pairwise Euclidean broadcast Fog-of-War visibility for both teams.

        Returns:
            team_vis: (2, ARENA_H, ARENA_W) bool
        """
        # Distance squared from all units to every grid cell (U, H, W)
        diff = GRID_COORDS[None, :, :, :] - unit_pos[:, None, None, :]
        dist_sq = jnp.sum(diff ** 2, axis=-1)
        unit_vis = (dist_sq <= R_VIS_SQ) & unit_alive[:, None, None]

        # Base depot visibility (2, H, W)
        base_diff = GRID_COORDS[None, :, :, :] - base_pos[:, None, None, :]
        base_dist_sq = jnp.sum(base_diff ** 2, axis=-1)
        base_vis = base_dist_sq <= R_BASE_VIS_SQ

        # Team visibility: union of alive units on that team and team base depot
        vis_team0 = base_vis[0] | jnp.any(unit_vis & (unit_team[:, None, None] == 0), axis=0)
        vis_team1 = base_vis[1] | jnp.any(unit_vis & (unit_team[:, None, None] == 1), axis=0)

        return jnp.stack([vis_team0, vis_team1], axis=0)

    def _resolve_attacks(
        self,
        unit_pos: jax.Array,
        unit_hp: jax.Array,
        unit_shield: jax.Array,
        unit_alive: jax.Array,
        unit_team: jax.Array,
        team_vis: jax.Array,
        can_attack: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
        """Vectorized attack resolution with shield absorption and damage application."""
        # Pairwise distance squared between attacker i and target j
        diff = unit_pos[:, None, :] - unit_pos[None, :, :]  # (U, U, 2)
        dist_sq = jnp.sum(diff ** 2, axis=-1)  # (U, U)

        # Target j must be an enemy, alive, and visible to attacker's team
        target_team = unit_team[None, :]  # (1, U)
        attacker_team = unit_team[:, None]  # (U, 1)
        is_enemy = (target_team != attacker_team) & unit_alive[None, :]

        # Target visibility in attacker team's vision mask
        tgt_x = unit_pos[:, 0]
        tgt_y = unit_pos[:, 1]
        vis_to_t0 = team_vis[0, tgt_y, tgt_x]  # (U,)
        vis_to_t1 = team_vis[1, tgt_y, tgt_x]  # (U,)
        tgt_is_vis = jnp.where(attacker_team == 0, vis_to_t0[None, :], vis_to_t1[None, :])  # (U, U)

        in_attack_range = dist_sq <= R_ATTACK_SQ
        valid_target = is_enemy & tgt_is_vis & in_attack_range & can_attack[:, None]

        # Prioritize closest enemy target by masking invalid distances to infinity
        masked_dist = jnp.where(valid_target, dist_sq, 99999)
        min_dist = jnp.min(masked_dist, axis=1, keepdims=True)
        # Select first matching closest target
        is_best_target = valid_target & (masked_dist == min_dist)
        target_idx = jnp.argmax(is_best_target, axis=1)
        has_target = jnp.any(is_best_target, axis=1)

        # Tally incoming damage on each target j
        attack_hits = is_best_target & has_target[:, None]  # (U, U)
        incoming_dmg = jnp.sum(attack_hits.astype(jnp.int32) * ATTACK_DAMAGE, axis=0)  # (U,)

        # Shield absorbs damage first
        shield_absorb = jnp.minimum(unit_shield, incoming_dmg)
        new_shield = unit_shield - shield_absorb
        rem_dmg = incoming_dmg - shield_absorb

        new_hp = jnp.maximum(0, unit_hp - rem_dmg)
        new_alive = unit_alive & (new_hp > 0)

        # Attacker stats
        actual_dmg_applied = shield_absorb + jnp.minimum(unit_hp, rem_dmg)
        dmg_dealt = jnp.where(has_target, ATTACK_DAMAGE, 0)
        kills_scored = jnp.sum(attack_hits & (unit_alive[None, :] & (~new_alive[None, :])), axis=1)

        return new_hp, new_shield, new_alive, dmg_dealt, kills_scored

    def _resolve_harvesting(
        self,
        unit_pos: jax.Array,
        unit_cargo: jax.Array,
        unit_alive: jax.Array,
        is_interact: jax.Array,
        node_pos: jax.Array,
        node_cap: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Resolves mineral harvesting for units adjacent to active resource nodes."""
        # Manhattan adjacency between unit i and node m: |dx| + |dy| <= 1
        diff = jnp.abs(unit_pos[:, None, :] - node_pos[None, :, :])  # (U, M, 2)
        l1_dist = jnp.sum(diff, axis=-1)  # (U, M)
        adjacent = l1_dist <= 1

        can_gather = (
            unit_alive[:, None]
            & is_interact[:, None]
            & (unit_cargo[:, None] < MAX_CARGO)
            & (node_cap[None, :] > 0)
            & adjacent
        )

        # Pick best adjacent node for each unit
        unit_mines_node = jnp.zeros_like(can_gather)
        # Select first valid adjacent node per unit
        best_node = jnp.argmax(can_gather, axis=1)
        has_gather = jnp.any(can_gather, axis=1)
        unit_mines_node = unit_mines_node.at[jnp.arange(self.num_units), best_node].set(has_gather)

        # Decrement node capacity by number of units harvesting it (clamped at 0)
        mined_per_node = jnp.sum(unit_mines_node.astype(jnp.int32), axis=0)
        new_node_cap = jnp.maximum(0, node_cap - mined_per_node)

        # Increment unit cargo by 1 if harvested
        new_cargo = jnp.where(has_gather, unit_cargo + 1, unit_cargo)
        harvest_count = has_gather.astype(jnp.int32)

        return new_node_cap, new_cargo, harvest_count

    def _resolve_banking(
        self,
        unit_pos: jax.Array,
        unit_cargo: jax.Array,
        unit_alive: jax.Array,
        unit_team: jax.Array,
        is_interact: jax.Array,
        base_pos: jax.Array,
        base_res: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Deposits carried mineral cargo into friendly base depot."""
        # Friendly base position for each unit
        team_base_pos = base_pos[unit_team]  # (U, 2)
        diff = jnp.abs(unit_pos - team_base_pos)
        l1_dist = jnp.sum(diff, axis=-1)  # (U,)
        adjacent = l1_dist <= 1

        can_deposit = unit_alive & is_interact & adjacent & (unit_cargo > 0)

        deposited_cargo = jnp.where(can_deposit, unit_cargo, 0)
        new_cargo = jnp.where(can_deposit, 0, unit_cargo)

        # Accumulate deposited cargo per team
        dep_t0 = jnp.sum(deposited_cargo * (unit_team == 0))
        dep_t1 = jnp.sum(deposited_cargo * (unit_team == 1))

        new_base_res = base_res + jnp.array([dep_t0, dep_t1], dtype=jnp.int32)
        bank_count = deposited_cargo

        return new_base_res, new_cargo, bank_count

    def _get_obs(self, state: FogTacticsState) -> dict[str, jax.Array]:
        """Constructs dynamically masked observation tensors for each agent."""
        team_vis = self._compute_team_vis(state.unit_pos, state.unit_alive, state.unit_team, state.base_pos)

        step_frac = jnp.array([state.step_count / float(self.max_steps)], dtype=jnp.float32)

        obs_dict: dict[str, jax.Array] = {}
        for idx, agent in enumerate(self.agents):
            team_id = state.unit_team[idx]
            v_mask = team_vis[team_id]  # (H, W) bool

            # 1. Flattened Team Fog-of-War coverage grid: 256 floats
            grid_vis = v_mask.astype(jnp.float32).reshape(-1)

            # 2. Base Depots
            # Friendly base is always known and visible to its team
            friendly_base = jnp.array(
                [
                    state.base_pos[team_id, 0] / float(ARENA_W - 1),
                    state.base_pos[team_id, 1] / float(ARENA_H - 1),
                    state.base_resources[team_id] / 50.0,
                    1.0,
                ],
                dtype=jnp.float32,
            )

            # Enemy base: visible only if enemy base tile is currently in friendly FoW
            enemy_team = 1 - team_id
            enemy_bx = state.base_pos[enemy_team, 0]
            enemy_by = state.base_pos[enemy_team, 1]
            enemy_base_vis = v_mask[enemy_by, enemy_bx]

            enemy_base = jnp.where(
                enemy_base_vis,
                jnp.array(
                    [
                        enemy_bx / float(ARENA_W - 1),
                        enemy_by / float(ARENA_H - 1),
                        state.base_resources[enemy_team] / 50.0,
                        1.0,
                    ],
                    dtype=jnp.float32,
                ),
                jnp.array([-1.0, -1.0, 0.0, 0.0], dtype=jnp.float32),
            )

            # 3. Mineral Resource Nodes (4 nodes * 4 features = 16 floats)
            # Unseen nodes outside friendly FoW are masked to -1.0 position and 0.0 capacity
            node_feats_list = []
            for n_idx in range(NUM_NODES):
                nx = state.node_pos[n_idx, 0]
                ny = state.node_pos[n_idx, 1]
                node_vis = v_mask[ny, nx]
                feat = jnp.where(
                    node_vis,
                    jnp.array(
                        [
                            nx / float(ARENA_W - 1),
                            ny / float(ARENA_H - 1),
                            state.node_capacity[n_idx] / float(INITIAL_NODE_CAPACITY),
                            state.node_active[n_idx].astype(jnp.float32),
                        ],
                        dtype=jnp.float32,
                    ),
                    jnp.array([-1.0, -1.0, 0.0, 0.0], dtype=jnp.float32),
                )
                node_feats_list.append(feat)
            node_feats = jnp.concatenate(node_feats_list)

            # 4. Friendly Units: always visible to their team
            # Features per friendly unit: [x, y, hp, shield, cargo, cd_dash, cd_shield, cd_attack, alive, dir] (10 floats)
            friendly_indices = jnp.where(state.unit_team == team_id, size=self.num_units // 2)[0]
            friendly_feats_list = []
            for f_idx in range(self.num_units // 2):
                u_i = friendly_indices[f_idx]
                feat = jnp.array(
                    [
                        state.unit_pos[u_i, 0] / float(ARENA_W - 1),
                        state.unit_pos[u_i, 1] / float(ARENA_H - 1),
                        state.unit_hp[u_i] / float(MAX_HP),
                        state.unit_shield[u_i] / float(MAX_SHIELD),
                        state.unit_cargo[u_i] / float(MAX_CARGO),
                        state.unit_cooldowns[u_i, 0] / float(CD_DASH),
                        state.unit_cooldowns[u_i, 1] / float(CD_SHIELD),
                        state.unit_cooldowns[u_i, 2] / float(CD_ATTACK),
                        state.unit_alive[u_i].astype(jnp.float32),
                        state.unit_dir[u_i] / 4.0,
                    ],
                    dtype=jnp.float32,
                )
                friendly_feats_list.append(feat)
            friendly_feats = jnp.concatenate(friendly_feats_list)

            # 5. Enemy Units: dynamically masked based on friendly team FoW
            # If visible: [x, y, hp, shield, cargo, alive, is_visible] (7 floats)
            # If hidden: [-1.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
            enemy_indices = jnp.where(state.unit_team != team_id, size=self.num_units // 2)[0]
            enemy_feats_list = []
            for e_idx in range(self.num_units // 2):
                u_e = enemy_indices[e_idx]
                ex = state.unit_pos[u_e, 0]
                ey = state.unit_pos[u_e, 1]
                e_alive = state.unit_alive[u_e]
                is_vis = e_alive & v_mask[ey, ex]

                feat = jnp.where(
                    is_vis,
                    jnp.array(
                        [
                            ex / float(ARENA_W - 1),
                            ey / float(ARENA_H - 1),
                            state.unit_hp[u_e] / float(MAX_HP),
                            state.unit_shield[u_e] / float(MAX_SHIELD),
                            state.unit_cargo[u_e] / float(MAX_CARGO),
                            1.0,
                            1.0,
                        ],
                        dtype=jnp.float32,
                    ),
                    jnp.array([-1.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=jnp.float32),
                )
                enemy_feats_list.append(feat)
            enemy_feats = jnp.concatenate(enemy_feats_list)

            obs_dict[agent] = jnp.concatenate(
                [
                    grid_vis,
                    friendly_base,
                    enemy_base,
                    node_feats,
                    friendly_feats,
                    enemy_feats,
                    step_frac,
                ]
            )

        return obs_dict
