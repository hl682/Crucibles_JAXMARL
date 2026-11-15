"""Core JaxMARL-compatible pure functional multi-agent environment interface."""

from __future__ import annotations

from functools import partial
from typing import Any, Generic, TypeVar
import jax
import jax.numpy as jnp

from crucibles_jaxmarl.spaces import Space

EnvState = TypeVar("EnvState")

# Standard 6-action cardinal arcade control shared across flagship Crucibles games
ACTION_NOOP = 0
ACTION_UP = 1
ACTION_DOWN = 2
ACTION_LEFT = 3
ACTION_RIGHT = 4
ACTION_INTERACT = 5
NUM_ARCADE_ACTIONS = 6

ACTION_DELTAS = jnp.array(
    [
        [0, 0],   # 0: NOOP
        [0, -1],  # 1: UP    (row - 1, screen up)
        [0, 1],   # 2: DOWN  (row + 1, screen down)
        [-1, 0],  # 3: LEFT  (col - 1, screen left)
        [1, 0],   # 4: RIGHT (col + 1, screen right)
        [0, 0],   # 5: INTERACT / ACTION
    ],
    dtype=jnp.int32,
)


class MultiAgentEnv(Generic[EnvState]):
    """Pure-JAX Multi-Agent RL environment matching JaxMARL conventions.

    - `reset(key)` -> `(obs_dict, state)`
    - `step(key, state, actions_dict)` -> `(obs_dict, state, rewards_dict, dones_dict, infos)`
      Automatically resets on `dones["__all__"]` so vectorized rollouts (`jax.vmap`) run
      seamlessly inside `jax.lax.scan` without Python host callbacks.
    - `step_env(key, state, actions_dict)` performs the raw transition without auto-reset
      (useful for episode evaluation, replay inspection, and deterministic parity tests).
    """

    name: str
    num_agents: int
    agents: list[str]
    observation_spaces: dict[str, Space]
    action_spaces: dict[str, Space]

    def reset(self, key: jax.Array) -> tuple[dict[str, jax.Array], EnvState]:
        raise NotImplementedError

    def step_env(
        self,
        key: jax.Array,
        state: EnvState,
        actions: dict[str, jax.Array],
    ) -> tuple[
        dict[str, jax.Array],
        EnvState,
        dict[str, jax.Array],
        dict[str, jax.Array],
        dict[str, Any],
    ]:
        raise NotImplementedError

    @partial(jax.jit, static_argnums=(0,))
    def step(
        self,
        key: jax.Array,
        state: EnvState,
        actions: dict[str, jax.Array],
    ) -> tuple[
        dict[str, jax.Array],
        EnvState,
        dict[str, jax.Array],
        dict[str, jax.Array],
        dict[str, Any],
    ]:
        key_step, key_reset = jax.random.split(key)
        obs_st, state_st, rewards, dones, info = self.step_env(key_step, state, actions)
        obs_re, state_re = self.reset(key_reset)

        all_done = dones["__all__"]
        state_out = jax.tree.map(
            lambda x, y: jax.lax.select(all_done, x, y),
            state_re,
            state_st,
        )
        obs_out = jax.tree.map(
            lambda x, y: jax.lax.select(all_done, x, y),
            obs_re,
            obs_st,
        )
        return obs_out, state_out, rewards, dones, info

    def observation_space(self, agent: str) -> Space:
        return self.observation_spaces[agent]

    def action_space(self, agent: str) -> Space:
        return self.action_spaces[agent]

    def get_avail_actions(self, state: EnvState) -> dict[str, jax.Array]:
        return {
            agent: jnp.ones((self.action_spaces[agent].n,), dtype=jnp.int32)  # type: ignore[attr-defined]
            for agent in self.agents
        }
