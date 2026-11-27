"""Environment registry and factory matching JaxMARL `make(env_id, **kwargs)` for all 32 games."""

from __future__ import annotations

from typing import Any

from crucibles_jaxmarl.core import MultiAgentEnv
from crucibles_jaxmarl.envs.blast_arena import BlastArenaEnv
from crucibles_jaxmarl.envs.conveyor_workshop import ConveyorWorkshopEnv
from crucibles_jaxmarl.envs.crossbar_couriers import CrossbarCouriersEnv
from crucibles_jaxmarl.envs.fog_tactics import FogTacticsEnv
from crucibles_jaxmarl.envs.orbital_tug import OrbitalTugEnv
from crucibles_jaxmarl.envs.raycast_rovers import RaycastRoversEnv

from crucibles_jaxmarl.envs.remaster_pack import PACK_ENVS as REMASTER_ENVS
from crucibles_jaxmarl.envs.platformer_pack import PACK_ENVS as PLATFORMER_ENVS
from crucibles_jaxmarl.envs.twinstick_pack import PACK_ENVS as TWINSTICK_ENVS
from crucibles_jaxmarl.envs.physics_pack import PACK_ENVS as PHYSICS_ENVS
from crucibles_jaxmarl.envs.raycast_pack import PACK_ENVS as RAYCAST_ENVS
from crucibles_jaxmarl.envs.three3d_pack import PACK_ENVS as THREE3D_ENVS
from crucibles_jaxmarl.envs.strategy_pack import PACK_ENVS as STRATEGY_ENVS

FLAGSHIP_ENVS: dict[str, type[MultiAgentEnv[Any]]] = {
    "blast_arena_v2": BlastArenaEnv,
    "conveyor_workshop_v2": ConveyorWorkshopEnv,
    "crossbar_couriers_v2": CrossbarCouriersEnv,
    "fog_tactics_v2": FogTacticsEnv,
    "orbital_tug_v2": OrbitalTugEnv,
    "raycast_rovers_v2": RaycastRoversEnv,
}

ENV_REGISTRY: dict[str, type[MultiAgentEnv[Any]]] = {
    **FLAGSHIP_ENVS,
    **REMASTER_ENVS,
    **PLATFORMER_ENVS,
    **TWINSTICK_ENVS,
    **PHYSICS_ENVS,
    **RAYCAST_ENVS,
    **THREE3D_ENVS,
    **STRATEGY_ENVS,
}


def registered_envs() -> list[str]:
    return sorted(ENV_REGISTRY.keys())


def make(env_id: str, **kwargs: Any) -> MultiAgentEnv[Any]:
    if env_id not in ENV_REGISTRY:
        valid = ", ".join(registered_envs())
        raise ValueError(f"Unknown Crucibles environment '{env_id}'. Available: [{valid}]")
    return ENV_REGISTRY[env_id](**kwargs)
