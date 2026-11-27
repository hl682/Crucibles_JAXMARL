"""Zero-dependency pure-Python RFC-6455 WebSocket bridge connecting Godot 4 to JAX envs.

Launch via:
  python -m crucibles_jaxmarl.cli godot-serve --env sky_sumo_3d --host 127.0.0.1 --port 8765

JSON Protocol (text frames):
  Client -> Server:
    {"cmd": "list"}
    {"cmd": "reset", "env_id": "sky_sumo_3d", "seed": 0}
    {"cmd": "step", "actions": [0, 0]}
  Server -> Client:
    {"ok": true, "type": "list", "envs": [...]}
    {"ok": true, "type": "state", "env_id": ..., "obs": {...}, "rewards": {...}, "dones": {...}, "state": {...}}
"""

from __future__ import annotations

import asyncio
import base64
import dataclasses
import hashlib
import json
import struct
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from crucibles_jaxmarl.registry import make, registered_envs

_WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"


def _to_jsonable(obj: Any) -> Any:
    if dataclasses.is_dataclass(obj):
        return {f.name: _to_jsonable(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
    if isinstance(obj, (jax.Array, np.ndarray)):
        arr = np.asarray(obj)
        return arr.item() if arr.ndim == 0 else arr.tolist()
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        return float(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


class GodotEnvSession:
    """Stateful single-client live JAX environment session for Godot 4."""

    def __init__(self, default_env: str = "sky_sumo_3d"):
        self.env_id = default_env
        self.env = make(default_env)
        self.key = jax.random.PRNGKey(0)
        self.obs, self.state = self.env.reset(self.key)

    def handle_payload(self, msg: dict[str, Any]) -> dict[str, Any]:
        cmd = str(msg.get("cmd", "")).lower()
        if cmd == "list":
            return {"ok": True, "type": "list", "envs": registered_envs()}

        if cmd == "reset":
            env_id = str(msg.get("env_id", self.env_id))
            seed = int(msg.get("seed", 0))
            if env_id != self.env_id:
                self.env = make(env_id)
                self.env_id = env_id
            self.key = jax.random.PRNGKey(seed)
            self.key, k_rst = jax.random.split(self.key)
            self.obs, self.state = self.env.reset(k_rst)
            return {
                "ok": True,
                "type": "state",
                "env_id": self.env_id,
                "num_actions": int(self.env.action_spaces["agent_0"].n),
                "obs": _to_jsonable(self.obs),
                "rewards": {"agent_0": 0.0, "agent_1": 0.0},
                "dones": {"agent_0": False, "agent_1": False, "__all__": False},
                "state": _to_jsonable(self.state),
            }

        if cmd == "step":
            acts_raw = msg.get("actions", [0, 0])
            a0 = int(acts_raw[0]) if len(acts_raw) > 0 else 0
            a1 = int(acts_raw[1]) if len(acts_raw) > 1 else 0
            self.key, k_st = jax.random.split(self.key)
            self.obs, self.state, rews, dones, info = self.env.step(
                k_st,
                self.state,
                {"agent_0": jnp.int32(a0), "agent_1": jnp.int32(a1)},
            )
            return {
                "ok": True,
                "type": "state",
                "env_id": self.env_id,
                "obs": _to_jsonable(self.obs),
                "rewards": _to_jsonable(rews),
                "dones": _to_jsonable(dones),
                "info": _to_jsonable(info),
                "state": _to_jsonable(self.state),
            }

        return {"ok": False, "error": f"Unknown command '{cmd}'"}


async def _ws_read_frame(reader: asyncio.StreamReader) -> tuple[int, bytes] | None:
    try:
        hdr = await reader.readexactly(2)
    except asyncio.IncompleteReadError:
        return None
    opcode = hdr[0] & 0x0F
    masked = (hdr[1] & 0x80) != 0
    length = hdr[1] & 0x7F
    if length == 126:
        length = struct.unpack("!H", await reader.readexactly(2))[0]
    elif length == 127:
        length = struct.unpack("!Q", await reader.readexactly(8))[0]
    mask = await reader.readexactly(4) if masked else b""
    data = bytearray(await reader.readexactly(length))
    if masked:
        for i in range(length):
            data[i] ^= mask[i & 3]
    return opcode, bytes(data)


def _ws_encode_frame(payload: bytes, opcode: int = 0x1) -> bytes:
    n = len(payload)
    header = bytearray([0x80 | opcode])
    if n < 126:
        header.append(n)
    elif n < 65536:
        header.append(126)
        header.extend(struct.pack("!H", n))
    else:
        header.append(127)
        header.extend(struct.pack("!Q", n))
    return bytes(header) + payload


async def _handle_ws_client(
    reader: asyncio.StreamReader,
    writer: asyncio.StreamWriter,
    default_env: str,
) -> None:
    try:
        raw_req = await reader.readuntil(b"\r\n\r\n")
        headers: dict[str, str] = {}
        for line in raw_req.decode("utf-8", errors="ignore").split("\r\n")[1:]:
            if ":" in line:
                k, v = line.split(":", 1)
                headers[k.strip().lower()] = v.strip()
        ws_key = headers.get("sec-websocket-key", "")
        if not ws_key:
            writer.write(b"HTTP/1.1 400 Bad Request\r\n\r\n")
            await writer.drain()
            return
        accept = base64.b64encode(hashlib.sha1((ws_key + _WS_GUID).encode("ascii")).digest()).decode("ascii")
        resp = (
            "HTTP/1.1 101 Switching Protocols\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Accept: {accept}\r\n\r\n"
        )
        writer.write(resp.encode("ascii"))
        await writer.drain()

        session = GodotEnvSession(default_env=default_env)
        while True:
            frame = await _ws_read_frame(reader)
            if frame is None:
                break
            opcode, data = frame
            if opcode == 0x8:  # Close
                writer.write(_ws_encode_frame(b"", opcode=0x8))
                await writer.drain()
                break
            if opcode == 0x9:  # Ping -> Pong
                writer.write(_ws_encode_frame(data, opcode=0xA))
                await writer.drain()
                continue
            if opcode == 0x1:  # Text JSON
                try:
                    req = json.loads(data.decode("utf-8"))
                    reply = session.handle_payload(req)
                except Exception as exc:
                    reply = {"ok": False, "error": str(exc)}
                writer.write(_ws_encode_frame(json.dumps(reply).encode("utf-8"), opcode=0x1))
                await writer.drain()
    except Exception:
        pass
    finally:
        writer.close()
        try:
            await writer.wait_closed()
        except Exception:
            pass


async def start_godot_server(
    env_id: str = "sky_sumo_3d",
    host: str = "127.0.0.1",
    port: int = 8765,
) -> asyncio.AbstractServer:
    return await asyncio.start_server(
        lambda r, w: _handle_ws_client(r, w, env_id),
        host=host,
        port=port,
    )


def run_godot_bridge(env_id: str = "sky_sumo_3d", host: str = "127.0.0.1", port: int = 8765) -> None:
    async def _main():
        srv = await start_godot_server(env_id=env_id, host=host, port=port)
        addr = srv.sockets[0].getsockname() if srv.sockets else (host, port)
        print(f"[Crucibles Godot Bridge] Listening on ws://{addr[0]}:{addr[1]} (default env={env_id})")
        async with srv:
            await srv.serve_forever()

    asyncio.run(_main())
