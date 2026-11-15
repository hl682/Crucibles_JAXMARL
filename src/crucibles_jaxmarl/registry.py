"""Environment registry and factory matching JaxMARL `make(env_id, **kwargs)`."""

from __future__ import annotations

from typing import Any

from crucibles_jaxmarl.core import MultiAgentEnv
from crucibles_jaxmarl.envs.conveyor_workshop import ConveyorWorkshopEnv
from crucibles_jaxmarl.envs.crossbar_couriers import CrossbarCouriersEnv

ENV_REGISTRY: dict[str, type[MultiAgentEnv[Any]]] = {
    "conveyor_workshop_v2": ConveyorWorkshopEnv,
    "crossbar_couriers_v2": CrossbarCouriersEnv,
}


def registered_envs() -> list[str]:
    return sorted(ENV_REGISTRY.keys())


def make(env_id: str, **kwargs: Any) -> MultiAgentEnv[Any]:
    if env_id not in ENV_REGISTRY:
        valid = ", ".join(registered_envs())
        raise ValueError(f"Unknown Crucibles environment '{env_id}'. Available: [{valid}]")
    return ENV_REGISTRY[env_id](**kwargs)
