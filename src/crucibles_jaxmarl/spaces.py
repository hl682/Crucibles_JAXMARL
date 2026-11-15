"""Lightweight JAX-native space definitions compatible with JaxMARL / Gymnax."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping
import jax
import jax.numpy as jnp


class Space:
    """Abstract base class for observation and action spaces."""

    shape: tuple[int, ...]
    dtype: jnp.dtype

    def sample(self, key: jax.Array) -> jax.Array:
        raise NotImplementedError

    def contains(self, x: jax.Array) -> jax.Array:
        raise NotImplementedError


@dataclass(frozen=True)
class Discrete(Space):
    """Discrete space {0, 1, ..., n - 1}."""

    n: int
    dtype: jnp.dtype = jnp.int32

    @property
    def shape(self) -> tuple[int, ...]:
        return ()

    def sample(self, key: jax.Array) -> jax.Array:
        return jax.random.randint(key, shape=(), minval=0, maxval=self.n, dtype=self.dtype)

    def contains(self, x: jax.Array) -> jax.Array:
        x_arr = jnp.asarray(x)
        return jnp.logical_and(x_arr >= 0, x_arr < self.n)


@dataclass(frozen=True)
class Box(Space):
    """Continuous or bounded tensor space [low, high] with fixed shape."""

    low: float
    high: float
    shape: tuple[int, ...]
    dtype: jnp.dtype = jnp.float32

    def sample(self, key: jax.Array) -> jax.Array:
        return jax.random.uniform(
            key,
            shape=self.shape,
            dtype=self.dtype,
            minval=self.low,
            maxval=self.high,
        )

    def contains(self, x: jax.Array) -> jax.Array:
        x_arr = jnp.asarray(x)
        if x_arr.shape != self.shape:
            return jnp.bool_(False)
        return jnp.all(jnp.logical_and(x_arr >= self.low, x_arr <= self.high))


@dataclass(frozen=True)
class Dict(Space):
    """Dictionary of named sub-spaces."""

    spaces: Mapping[str, Space]

    @property
    def shape(self) -> tuple[int, ...]:
        return ()

    @property
    def dtype(self) -> jnp.dtype:
        return jnp.float32

    def sample(self, key: jax.Array) -> dict[str, jax.Array]:
        keys = jax.random.split(key, len(self.spaces))
        return {k: space.sample(subkey) for (k, space), subkey in zip(self.spaces.items(), keys)}

    def contains(self, x: Mapping[str, jax.Array]) -> jax.Array:
        checks = [space.contains(x[k]) for k, space in self.spaces.items() if k in x]
        if len(checks) != len(self.spaces):
            return jnp.bool_(False)
        return jnp.all(jnp.stack(checks))
