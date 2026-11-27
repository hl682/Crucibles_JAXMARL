"""End-to-end RFC-6455 WebSocket round-trip test for the Godot 4 JAX bridge."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import struct

from crucibles_jaxmarl.godot_bridge import _ws_read_frame, start_godot_server


def _client_mask_frame(payload: bytes) -> bytes:
    mask = b"\x12\x34\x56\x78"
    n = len(payload)
    hdr = bytearray([0x81])
    if n < 126:
        hdr.append(0x80 | n)
    else:
        hdr.append(0x80 | 126)
        hdr.extend(struct.pack("!H", n))
    hdr.extend(mask)
    masked = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
    return bytes(hdr) + masked


def test_godot_websocket_bridge_roundtrip():
    async def _run():
        srv = await start_godot_server(env_id="sky_sumo_3d", host="127.0.0.1", port=0)
        port = srv.sockets[0].getsockname()[1]
        try:
            reader, writer = await asyncio.open_connection("127.0.0.1", port)
            ws_key = base64.b64encode(os.urandom(16)).decode("ascii")
            req = (
                f"GET / HTTP/1.1\r\n"
                f"Host: 127.0.0.1:{port}\r\n"
                f"Upgrade: websocket\r\n"
                f"Connection: Upgrade\r\n"
                f"Sec-WebSocket-Key: {ws_key}\r\n"
                f"Sec-WebSocket-Version: 13\r\n\r\n"
            )
            writer.write(req.encode("ascii"))
            await writer.drain()
            resp = await reader.readuntil(b"\r\n\r\n")
            assert b"101 Switching Protocols" in resp

            async def rpc(obj):
                writer.write(_client_mask_frame(json.dumps(obj).encode("utf-8")))
                await writer.drain()
                op, data = await _ws_read_frame(reader)
                assert op == 0x1
                return json.loads(data.decode("utf-8"))

            r_list = await rpc({"cmd": "list"})
            assert r_list["ok"] is True and len(r_list["envs"]) == 32

            r_rst = await rpc({"cmd": "reset", "env_id": "sky_sumo_3d", "seed": 7})
            assert r_rst["ok"] is True and r_rst["env_id"] == "sky_sumo_3d"
            assert "agent_0" in r_rst["obs"] and "agent_1" in r_rst["obs"]

            r_stp = await rpc({"cmd": "step", "actions": [4, 3]})
            assert r_stp["ok"] is True and r_stp["state"]["step_count"] == 1

            writer.close()
            await writer.wait_closed()
        finally:
            srv.close()
            await srv.wait_closed()

    asyncio.run(_run())
