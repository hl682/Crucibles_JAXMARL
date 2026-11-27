"""Render Lightweight (<350KB) 30fps WebM Gameplay Previews from Real JAX Co-op Rollouts.

Composites actual Blender 4.2 3D-to-2D sprites + PixelLab 4-direction hero sprites
with 4x sub-step smooth interpolation per JAX step, then encodes via FFmpeg VP9.
Covers all 6 environments:
- 01: Conveyor Workshop (Flagship 01)
- 02: Crossbar Couriers (Flagship 02)
- 03: Blast Arena (Flagship Arcade Party)
- 04: Raycast Rovers (Flagship Continuous LiDAR)
- 05: Orbital Tug (Flagship Rigid-Body Physics)
- 06: Fog Tactics (Flagship Partial Observability)
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from PIL import Image, ImageDraw

from crucibles_jaxmarl import (
    blast_arena_heuristic_action,
    couriers_heuristic_action,
    fog_tactics_heuristic_action,
    make,
    orbital_tug_heuristic_action,
    raycast_rovers_heuristic_action,
    workshop_heuristic_action,
)
from crucibles_jaxmarl.envs.conveyor_workshop import (
    STATIC_LAYOUT,
    TILE_BELT_EAST,
    TILE_BELT_NORTH,
    TILE_BELT_SOUTH,
    TILE_CUTTER_COBALT,
    TILE_CUTTER_RUBY,
    TILE_DISPATCH_BOT,
    TILE_DISPATCH_TOP,
    TILE_DIVERTER_BOT,
    TILE_DIVERTER_TOP,
    TILE_EXTRACTOR_COBALT,
    TILE_EXTRACTOR_RUBY,
    TILE_INCINERATOR,
    TILE_INFUSER,
    TILE_OVERDRIVE_PAD,
    TILE_TRAY,
    TILE_WALL,
)
from crucibles_jaxmarl.envs.crossbar_couriers import (
    ARENA_LAYOUT,
    CTILE_CHUTE_0,
    CTILE_CHUTE_1,
    CTILE_CHUTE_2,
    CTILE_DISP_CRYO,
    CTILE_DISP_HOLO,
    CTILE_DISP_VOLT,
    CTILE_EMP_PAD,
    CTILE_PACK_BOT,
    CTILE_PACK_TOP,
    CTILE_RELAY_COUNTER,
    CTILE_WALL,
)
from crucibles_jaxmarl.envs.fog_tactics import ARENA_SOLID as FOG_SOLID

_FOG_SOLID_NP = np.asarray(FOG_SOLID, dtype=bool)

ROOT = Path(__file__).resolve().parent.parent
SPR_DIR = ROOT / "web" / "public" / "assets" / "sprites"
CHAR_DIR = ROOT / "web" / "public" / "assets" / "characters"
OUT_DIR = ROOT / "web" / "public" / "assets" / "previews"


class SpriteCache:
    def __init__(self) -> None:
        self._cache: dict[tuple[str, int, bool], Image.Image] = {}

    def get(self, folder: Path, name: str, size: int, nearest: bool = False) -> Image.Image:
        key = (f"{folder.name}/{name}", size, nearest)
        if key not in self._cache:
            file_path = folder / f"{name}.png"
            if file_path.exists():
                img = Image.open(file_path).convert("RGBA")
            else:
                # Procedural geometric fallback
                img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
                draw = ImageDraw.Draw(img)
                pad = 4
                draw.rounded_rectangle(
                    [pad, pad, size - pad, size - pad],
                    radius=6,
                    fill=(70, 85, 105, 220),
                    outline=(130, 150, 175, 255),
                    width=2,
                )
            resample = Image.Resampling.NEAREST if nearest else Image.Resampling.LANCZOS
            self._cache[key] = img.resize((size, size), resample)
        return self._cache[key]


def paste_center(canvas: Image.Image, spr: Image.Image, cx: float, cy: float) -> None:
    x = int(round(cx - spr.width * 0.5))
    y = int(round(cy - spr.height * 0.5))
    canvas.alpha_composite(spr, (x, y))


def dir_slug(d: int) -> str:
    return "north" if d == 1 else "west" if d == 3 else "east" if d == 4 else "south"


def slerp_angle(a0: float, a1: float, alpha: float) -> float:
    """Shortest angular delta interpolation in radians."""
    diff = (a1 - a0 + math.pi) % (2.0 * math.pi) - math.pi
    return a0 + diff * alpha


W_ITEM_MAP = {
    1: "item_raw_cobalt",
    2: "item_raw_ruby",
    3: "item_cut_cobalt",
    4: "item_cut_ruby",
    5: "item_prism_cobalt",
    6: "item_prism_ruby",
    7: "item_fusion_core",
}

C_ITEM_MAP = {
    1: "c_item_volt",
    2: "c_item_cryo",
    3: "c_item_holo",
    4: "c_parcel_cyan",
    5: "c_parcel_violet",
    6: "c_parcel_amber",
}


def encode_webm(frames_dir: Path, out_webm: Path) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("ffmpeg not found on PATH")
    cmd = [
        ffmpeg_bin,
        "-y",
        "-framerate",
        "30",
        "-i",
        str(frames_dir / "f_%04d.png"),
        "-c:v",
        "libvpx-vp9",
        "-pix_fmt",
        "yuv420p",
        "-b:v",
        "260k",
        "-crf",
        "34",
        "-an",
        str(out_webm),
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    kb = out_webm.stat().st_size / 1024.0
    print(f"[ENCODED] {out_webm.name}: {kb:.1f} KB")


def render_workshop_preview(sc: SpriteCache) -> None:
    env = make("conveyor_workshop_v2")
    key = jax.random.PRNGKey(42)
    _, st = env.reset(key)
    layout = np.asarray(STATIC_LAYOUT, dtype=int)

    cell = 56
    W, H = 10 * cell + 32, 7 * cell + 32
    ox, oy = 16, 16

    states = [st]
    for t in range(42):
        a0 = workshop_heuristic_action(st, 0)
        a1 = workshop_heuristic_action(st, 1)
        _, st, _, _, _ = env.step_env(
            jax.random.fold_in(key, t),
            st,
            {"agent_0": jnp.int32(a0), "agent_1": jnp.int32(a1)},
        )
        states.append(st)

    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        fidx = 0
        substeps = 4

        for s_i in range(len(states) - 1):
            s0 = states[s_i]
            s1 = states[s_i + 1]

            p0 = np.asarray(s0.agent_pos, dtype=float)
            p1 = np.asarray(s1.agent_pos, dtype=float)
            dirs = np.asarray(s1.agent_dir, dtype=int)
            invs = np.asarray(s1.agent_inv, dtype=int)
            grid = np.asarray(s1.grid_items, dtype=int)
            div = int(s1.diverter_mode)

            for sub in range(substeps):
                alpha = (sub + 1) / substeps
                phase = (s_i * substeps + sub) % 2

                img = Image.new("RGBA", (W, H), (14, 18, 26, 255))

                for y in range(7):
                    for x in range(10):
                        cx = ox + (x + 0.5) * cell
                        cy = oy + (y + 0.5) * cell
                        t = layout[y, x]

                        paste_center(img, sc.get(SPR_DIR, "tile_floor_foundry", cell), cx, cy)

                        k = ""
                        if t == TILE_WALL:
                            k = "tile_wall_foundry"
                        elif t == TILE_BELT_EAST:
                            k = f"belt_east_{phase}"
                        elif t == TILE_BELT_SOUTH:
                            k = f"belt_south_{phase}"
                        elif t == TILE_BELT_NORTH:
                            k = f"belt_north_{phase}"
                        elif t in (TILE_DIVERTER_TOP, TILE_DIVERTER_BOT):
                            k = f"diverter_gate_{div}"
                        elif t in (TILE_DISPATCH_TOP, TILE_DISPATCH_BOT):
                            k = "dispatch_pod"
                        elif t == TILE_EXTRACTOR_COBALT:
                            k = "extractor_cobalt"
                        elif t == TILE_EXTRACTOR_RUBY:
                            k = "extractor_ruby"
                        elif t == TILE_CUTTER_COBALT:
                            k = "cutter_cobalt"
                        elif t == TILE_CUTTER_RUBY:
                            k = "cutter_ruby"
                        elif t == TILE_TRAY:
                            k = "tray_buffer"
                        elif t == TILE_INFUSER:
                            k = "prism_infuser"
                        elif t == TILE_INCINERATOR:
                            k = "incinerator"
                        elif t == TILE_OVERDRIVE_PAD:
                            k = "overdrive_pad"

                        if k:
                            paste_center(img, sc.get(SPR_DIR, k, int(cell * 1.14)), cx, cy - 2)

                        it = int(grid[y, x])
                        if it in W_ITEM_MAP:
                            paste_center(img, sc.get(SPR_DIR, W_ITEM_MAP[it], int(cell * 0.65)), cx, cy - 6)

                for i, cid in enumerate(("engineer_p1", "engineer_p2")):
                    gx = p0[i, 0] + (p1[i, 0] - p0[i, 0]) * alpha
                    gy = p0[i, 1] + (p1[i, 1] - p0[i, 1]) * alpha
                    sx = ox + (gx + 0.5) * cell
                    sy = oy + (gy + 0.5) * cell
                    cspr = sc.get(CHAR_DIR, f"{cid}_{dir_slug(int(dirs[i]))}", int(cell * 0.90), nearest=True)
                    paste_center(img, cspr, sx, sy - 6)
                    if int(invs[i]) in W_ITEM_MAP:
                        paste_center(img, sc.get(SPR_DIR, W_ITEM_MAP[int(invs[i])], int(cell * 0.55)), sx, sy - 28)

                img.convert("RGB").save(tdir / f"f_{fidx:04d}.png")
                fidx += 1

        encode_webm(tdir, OUT_DIR / "conveyor_workshop.webm")


def render_couriers_preview(sc: SpriteCache) -> None:
    env = make("crossbar_couriers_v2")
    key = jax.random.PRNGKey(99)
    _, st = env.reset(key)
    layout = np.asarray(ARENA_LAYOUT, dtype=int)

    cell = 56
    W, H = 10 * cell + 44, 6 * cell + 60
    ox, oy = 22, 30

    states = [st]
    for t in range(42):
        a0 = couriers_heuristic_action(st, 0)
        a1 = couriers_heuristic_action(st, 1)
        _, st, _, _, _ = env.step_env(
            jax.random.fold_in(key, t),
            st,
            {"agent_0": jnp.int32(a0), "agent_1": jnp.int32(a1)},
        )
        states.append(st)

    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        fidx = 0
        substeps = 4

        for s_i in range(len(states) - 1):
            s0 = states[s_i]
            s1 = states[s_i + 1]

            p0 = np.asarray(s0.agent_pos, dtype=float)
            p1 = np.asarray(s1.agent_pos, dtype=float)
            dy0 = np.asarray(s0.drone_y, dtype=float)
            dy1 = np.asarray(s1.drone_y, dtype=float)
            dirs = np.asarray(s1.agent_dir, dtype=int)
            invs = np.asarray(s1.agent_inv, dtype=int)
            floor = np.asarray(s1.floor_items, dtype=int)
            laser_on = bool(s1.laser_barrier_active)

            for sub in range(substeps):
                alpha = (sub + 1) / substeps
                phase = (s_i * substeps + sub) % 2

                img = Image.new("RGBA", (W, H), (12, 16, 24, 255))

                for y in range(6):
                    for x in range(10):
                        cx = ox + (x + 0.5) * cell
                        cy = oy + (y + 0.5) * cell
                        t = layout[y, x]

                        paste_center(img, sc.get(SPR_DIR, "tile_floor_arena", cell), cx, cy)

                        k = ""
                        if t == CTILE_WALL:
                            k = "tile_wall_foundry"
                        elif t in (10, 11):
                            k = f"belt_east_{phase}"
                        elif t == CTILE_DISP_VOLT:
                            k = "dispenser_volt"
                        elif t == CTILE_DISP_CRYO:
                            k = "dispenser_cryo"
                        elif t == CTILE_DISP_HOLO:
                            k = "dispenser_holo"
                        elif t in (CTILE_PACK_TOP, CTILE_PACK_BOT):
                            k = "packing_bench"
                        elif t == CTILE_RELAY_COUNTER:
                            k = "relay_counter"
                        elif t == CTILE_EMP_PAD:
                            k = "emp_pad"
                        elif t in (CTILE_CHUTE_0, CTILE_CHUTE_1, CTILE_CHUTE_2):
                            k = "delivery_chute"
                        if k:
                            paste_center(img, sc.get(SPR_DIR, k, int(cell * 1.12)), cx, cy - 2)

                        it = int(floor[y, x])
                        if it in C_ITEM_MAP:
                            paste_center(img, sc.get(SPR_DIR, C_ITEM_MAP[it], int(cell * 0.62)), cx, cy - 6)

                if laser_on:
                    draw = ImageDraw.Draw(img)
                    lx = int(ox + 5.5 * cell)
                    for gy in (1, 5):
                        ly0 = int(oy + (gy + 0.12) * cell)
                        ly1 = int(oy + (gy + 0.88) * cell)
                        draw.line([(lx, ly0), (lx, ly1)], fill=(244, 63, 94, 235), width=5)

                for d_i, col_x in enumerate((4, 6)):
                    ddy = dy0[d_i] + (dy1[d_i] - dy0[d_i]) * alpha
                    paste_center(
                        img,
                        sc.get(SPR_DIR, "patrol_drone", int(cell * 0.82)),
                        ox + (col_x + 0.5) * cell,
                        oy + (ddy + 0.5) * cell - 4,
                    )

                for b_i, by in enumerate((2, 4)):
                    b_it = int(s1.bench_out[b_i]) or int(s1.bench_slot[b_i])
                    if b_it in C_ITEM_MAP:
                        paste_center(
                            img,
                            sc.get(SPR_DIR, C_ITEM_MAP[b_it], int(cell * 0.60)),
                            ox + 2.5 * cell,
                            oy + (by + 0.5) * cell - 10,
                        )

                for i, cid in enumerate(("courier_p1", "courier_p2")):
                    gx = p0[i, 0] + (p1[i, 0] - p0[i, 0]) * alpha
                    gy = p0[i, 1] + (p1[i, 1] - p0[i, 1]) * alpha
                    sx = ox + (gx + 0.5) * cell
                    sy = oy + (gy + 0.5) * cell
                    cspr = sc.get(CHAR_DIR, f"{cid}_{dir_slug(int(dirs[i]))}", int(cell * 0.88), nearest=True)
                    paste_center(img, cspr, sx, sy - 6)
                    if int(invs[i]) in C_ITEM_MAP:
                        paste_center(img, sc.get(SPR_DIR, C_ITEM_MAP[int(invs[i])], int(cell * 0.54)), sx, sy - 27)

                img.convert("RGB").save(tdir / f"f_{fidx:04d}.png")
                fidx += 1

        encode_webm(tdir, OUT_DIR / "crossbar_couriers.webm")


def render_blast_arena_preview(sc: SpriteCache, steps: int = 45, substeps: int = 4) -> None:
    """Renders Blast Arena gameplay preview driven by heuristic bot rollouts."""
    env = make("blast_arena_v2")
    key = jax.random.PRNGKey(42)
    _, st = env.reset(key)

    cell = 52
    W, H = 11 * cell + 32, 11 * cell + 32
    ox, oy = 16, 16

    states = [st]
    for t in range(steps):
        a0 = blast_arena_heuristic_action(st, 0)
        a1 = blast_arena_heuristic_action(st, 1)
        _, st, _, _, _ = env.step_env(
            jax.random.fold_in(key, t),
            st,
            {"agent_0": jnp.int32(a0), "agent_1": jnp.int32(a1)},
        )
        states.append(st)

    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        fidx = 0

        for s_i in range(len(states) - 1):
            s0 = states[s_i]
            s1 = states[s_i + 1]

            p0 = np.asarray(s0.agent_pos, dtype=float)
            p1 = np.asarray(s1.agent_pos, dtype=float)
            alive = np.asarray(s1.agent_alive, dtype=bool)
            grid = np.asarray(s1.grid, dtype=int)
            blast_grid = np.asarray(s1.blast_grid, dtype=int)
            bomb_pos = np.asarray(s1.bomb_pos, dtype=int)
            bomb_active = np.asarray(s1.bomb_active, dtype=bool)

            for sub in range(substeps):
                alpha = (sub + 1) / substeps
                img = Image.new("RGBA", (W, H), (15, 18, 25, 255))
                draw = ImageDraw.Draw(img)

                # 1. Floor tiles
                for y in range(11):
                    for x in range(11):
                        paste_center(img, sc.get(SPR_DIR, "tile_floor_blast", cell), ox + (x + 0.5) * cell, oy + (y + 0.5) * cell)

                # 2. Obstacles and items
                for y in range(11):
                    for x in range(11):
                        cx = ox + (x + 0.5) * cell
                        cy = oy + (y + 0.5) * cell
                        t = grid[y, x]
                        if t == 1:
                            paste_center(img, sc.get(SPR_DIR, "wall_indestructible", cell), cx, cy - 2)
                        elif t == 2:
                            paste_center(img, sc.get(SPR_DIR, "block_destructible", cell), cx, cy - 2)
                        elif t == 3:
                            paste_center(img, sc.get(SPR_DIR, "powerup_bomb", int(cell * 0.72)), cx, cy)
                        elif t == 4:
                            paste_center(img, sc.get(SPR_DIR, "powerup_range", int(cell * 0.72)), cx, cy)
                        elif t == 5:
                            paste_center(img, sc.get(SPR_DIR, "powerup_speed", int(cell * 0.72)), cx, cy)

                # 3. Bombs
                for b in range(len(bomb_active)):
                    if bomb_active[b]:
                        bx, by = bomb_pos[b, 0], bomb_pos[b, 1]
                        bcx = ox + (bx + 0.5) * cell
                        bcy = oy + (by + 0.5) * cell
                        scale = 1.0 + 0.08 * math.sin(fidx * 0.5)
                        paste_center(img, sc.get(SPR_DIR, "bomb_ticking", int(cell * 0.85 * scale)), bcx, bcy - 2)

                # 4. Active blasts
                for y in range(11):
                    for x in range(11):
                        if blast_grid[y, x] > 0:
                            bx0 = ox + x * cell + 4
                            by0 = oy + y * cell + 4
                            bx1 = ox + (x + 1) * cell - 4
                            by1 = oy + (y + 1) * cell - 4
                            draw.rounded_rectangle([bx0, by0, bx1, by1], radius=4, fill=(251, 146, 60, 180), outline=(254, 240, 138, 240), width=2)
                            draw.ellipse([bx0 + 8, by0 + 8, bx1 - 8, by1 - 8], fill=(254, 240, 138, 220))

                # 5. Agents
                for i, cid in enumerate(("engineer_p1", "engineer_p2")):
                    if alive[i]:
                        gx = p0[i, 0] + (p1[i, 0] - p0[i, 0]) * alpha
                        gy = p0[i, 1] + (p1[i, 1] - p0[i, 1]) * alpha
                        sx = ox + (gx + 0.5) * cell
                        sy = oy + (gy + 0.5) * cell
                        draw.ellipse([sx - 14, sy + 10, sx + 14, sy + 18], fill=(0, 0, 0, 90))
                        cspr = sc.get(CHAR_DIR, f"{cid}_south", int(cell * 0.90), nearest=True)
                        paste_center(img, cspr, sx, sy - 8)

                img.convert("RGB").save(tdir / f"f_{fidx:04d}.png")
                fidx += 1

        encode_webm(tdir, OUT_DIR / "blast_arena.webm")


def render_raycast_rovers_preview(sc: SpriteCache, steps: int = 45, substeps: int = 4) -> None:
    """Renders Raycast Rovers gameplay preview driven by APF dogfight bot."""
    env = make("raycast_rovers_v2")
    key = jax.random.PRNGKey(123)
    _, st = env.reset(key)

    scale = 36.0
    ox, oy = 20, 20
    W, H = int(16 * scale + 40), int(16 * scale + 40)

    states = [st]
    for t in range(steps):
        a0 = raycast_rovers_heuristic_action(st, 0)
        a1 = raycast_rovers_heuristic_action(st, 1)
        _, st, _, _, _ = env.step_env(
            jax.random.fold_in(key, t),
            st,
            {"agent_0": jnp.int32(a0), "agent_1": jnp.int32(a1)},
        )
        states.append(st)

    pillars = [
        ((4.0, 4.0), 1.0),
        ((12.0, 4.0), 1.0),
        ((4.0, 12.0), 1.0),
        ((12.0, 12.0), 1.0),
        ((8.0, 8.0), 1.4),
    ]

    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        fidx = 0

        for s_i in range(len(states) - 1):
            s0 = states[s_i]
            s1 = states[s_i + 1]

            p0 = np.asarray(s0.agent_pos, dtype=float)
            p1 = np.asarray(s1.agent_pos, dtype=float)
            th0 = np.asarray(s0.agent_theta, dtype=float)
            th1 = np.asarray(s1.agent_theta, dtype=float)
            hp1 = np.asarray(s1.agent_health, dtype=int)
            laser_act = np.asarray(s1.laser_active, dtype=bool)

            for sub in range(substeps):
                alpha = (sub + 1) / substeps
                img = Image.new("RGBA", (W, H), (10, 14, 23, 255))
                draw = ImageDraw.Draw(img)

                # 1. Background grid lines
                for g in range(0, 17, 2):
                    gx = ox + g * scale
                    gy = oy + g * scale
                    draw.line([(gx, oy), (gx, oy + 16 * scale)], fill=(20, 28, 42, 255), width=1)
                    draw.line([(ox, gy), (ox + 16 * scale, gy)], fill=(20, 28, 42, 255), width=1)

                # 2. Arena boundary box & corner nodes
                draw.rectangle([ox, oy, ox + 16 * scale, oy + 16 * scale], outline=(70, 90, 115, 255), width=3)
                for cx in (ox, ox + 16 * scale):
                    for cy in (oy, oy + 16 * scale):
                        paste_center(img, sc.get(SPR_DIR, "arena_boundary_node", 34), cx, cy)

                # 3. Circular pillars
                for (cx_m, cy_m), r_m in pillars:
                    px = ox + cx_m * scale
                    py = oy + cy_m * scale
                    r_px = r_m * scale
                    draw.ellipse([px - r_px, py - r_px, px + r_px, py + r_px], fill=(30, 38, 52, 255), outline=(90, 115, 145, 255), width=2)
                    paste_center(img, sc.get(SPR_DIR, "turret_obstacle", int(r_px * 1.8)), px, py)

                # 4. Rovers & LiDAR rays
                for i in range(2):
                    gx = p0[i, 0] + (p1[i, 0] - p0[i, 0]) * alpha
                    gy = p0[i, 1] + (p1[i, 1] - p0[i, 1]) * alpha
                    rx = ox + gx * scale
                    ry = oy + gy * scale
                    theta = slerp_angle(float(th0[i]), float(th1[i]), alpha)

                    # 16 LiDAR raycast visual lines
                    ray_col = (45, 212, 191, 55) if i == 0 else (244, 114, 182, 55)
                    for k in range(16):
                        rk = theta - math.pi + (2.0 * math.pi * k / 16.0)
                        rlen = 4.5 * scale
                        draw.line([(rx, ry), (rx + math.cos(rk) * rlen, ry + math.sin(rk) * rlen)], fill=ray_col, width=1)

                    # Exhaust plume
                    ex_len = 16
                    plume_col = (56, 189, 248, 200) if i == 0 else (251, 146, 60, 200)
                    draw.line([(rx, ry), (rx + math.cos(theta + math.pi) * ex_len, ry + math.sin(theta + math.pi) * ex_len)], fill=plume_col, width=4)

                    # Laser weapon firing
                    if laser_act[i]:
                        lx1 = rx + math.cos(theta) * 12.0 * scale
                        ly1 = ry + math.sin(theta) * 12.0 * scale
                        draw.line([(rx, ry), (lx1, ly1)], fill=(244, 63, 94, 240), width=3)

                    # Drone sprite
                    spr = sc.get(SPR_DIR, f"kinetic_drone_p{i+1}", 48)
                    rot_spr = spr.rotate(math.degrees(-theta + math.pi / 2), resample=Image.Resampling.BILINEAR, expand=False)
                    paste_center(img, rot_spr, rx, ry)

                    # Floating health bar
                    draw.rectangle([rx - 16, ry - 28, rx + 16, ry - 24], fill=(30, 35, 45, 200))
                    fill_w = int(32 * (max(0, hp1[i]) / 10.0))
                    if fill_w > 0:
                        draw.rectangle([rx - 16, ry - 28, rx - 16 + fill_w, ry - 24], fill=(34, 197, 94, 255))

                img.convert("RGB").save(tdir / f"f_{fidx:04d}.png")
                fidx += 1

        encode_webm(tdir, OUT_DIR / "raycast_rovers.webm")


def render_orbital_tug_preview(sc: SpriteCache, steps: int = 45, substeps: int = 4) -> None:
    """Renders Orbital Tug gameplay preview with dual-tug flanking cargo docking."""
    env = make("orbital_tug_v2")
    key = jax.random.PRNGKey(777)
    _, st = env.reset(key)

    scale = 29.0
    ox, oy = 18, 18
    W, H = int(20 * scale + 36), int(20 * scale + 36)

    states = [st]
    for t in range(steps):
        a0 = orbital_tug_heuristic_action(st, 0)
        a1 = orbital_tug_heuristic_action(st, 1)
        _, st, _, _, _ = env.step_env(
            jax.random.fold_in(key, t),
            st,
            {"agent_0": jnp.int32(a0), "agent_1": jnp.int32(a1)},
        )
        states.append(st)

    # Fixed twinkling star points
    np_rng = np.random.RandomState(42)
    stars = [(int(np_rng.uniform(10, W - 10)), int(np_rng.uniform(10, H - 10)), int(np_rng.uniform(120, 240))) for _ in range(50)]

    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        fidx = 0

        for s_i in range(len(states) - 1):
            s0 = states[s_i]
            s1 = states[s_i + 1]

            p0 = np.asarray(s0.body_pos, dtype=float)
            p1 = np.asarray(s1.body_pos, dtype=float)
            th0 = np.asarray(s0.body_angle, dtype=float)
            th1 = np.asarray(s1.body_angle, dtype=float)
            dock_pos = np.asarray(s1.target_dock_pos, dtype=float)

            for sub in range(substeps):
                alpha = (sub + 1) / substeps
                img = Image.new("RGBA", (W, H), (6, 9, 18, 255))
                draw = ImageDraw.Draw(img)

                # 1. Starfield background
                for sx, sy, sb in stars:
                    twinkle = int(sb * (0.8 + 0.2 * math.sin(fidx * 0.1 + sx)))
                    draw.point((sx, sy), fill=(twinkle, twinkle, twinkle, 255))

                # 2. Docking bay field & warp gate
                dx = ox + dock_pos[0] * scale
                dy = oy + dock_pos[1] * scale
                dr = 2.5 * scale
                draw.ellipse([dx - dr, dy - dr, dx + dr, dy + dr], fill=(16, 185, 129, 35), outline=(52, 211, 153, 160), width=2)
                paste_center(img, sc.get(SPR_DIR, "warp_gate", 64), dx, dy)

                # 3. Cargo asteroid
                cx = ox + (p0[2, 0] + (p1[2, 0] - p0[2, 0]) * alpha) * scale
                cy = oy + (p0[2, 1] + (p1[2, 1] - p0[2, 1]) * alpha) * scale
                th_c = slerp_angle(float(th0[2]), float(th1[2]), alpha)
                c_spr = sc.get(SPR_DIR, "heavy_asteroid", 72)
                rot_c = c_spr.rotate(math.degrees(-th_c), resample=Image.Resampling.BILINEAR, expand=False)
                paste_center(img, rot_c, cx, cy)

                # 4. Dual thruster tugs
                for i in (0, 1):
                    tx = ox + (p0[i, 0] + (p1[i, 0] - p0[i, 0]) * alpha) * scale
                    ty = oy + (p0[i, 1] + (p1[i, 1] - p0[i, 1]) * alpha) * scale
                    th_t = slerp_angle(float(th0[i]), float(th1[i]), alpha)

                    # Thruster plume
                    fx = tx + math.cos(th_t + math.pi) * 18
                    fy = ty + math.sin(th_t + math.pi) * 18
                    plume_col = (56, 189, 248, 220) if i == 0 else (251, 146, 60, 220)
                    draw.line([(tx, ty), (fx, fy)], fill=plume_col, width=5)

                    # Tug sprite
                    t_spr = sc.get(SPR_DIR, f"space_tug_p{i+1}", 42)
                    rot_t = t_spr.rotate(math.degrees(-th_t + math.pi / 2), resample=Image.Resampling.BILINEAR, expand=False)
                    paste_center(img, rot_t, tx, ty)

                img.convert("RGB").save(tdir / f"f_{fidx:04d}.png")
                fidx += 1

        encode_webm(tdir, OUT_DIR / "orbital_tug.webm")


def render_fog_tactics_preview(sc: SpriteCache, steps: int = 45, substeps: int = 4) -> None:
    """Renders Fog Tactics gameplay preview with mineral harvesting and fog-of-war."""
    env = make("fog_tactics_v2")
    key = jax.random.PRNGKey(999)
    _, st = env.reset(key)

    cell = 37
    ox, oy = 12, 12
    W, H = 16 * cell + 24, 16 * cell + 24

    states = [st]
    for t in range(steps):
        a0 = fog_tactics_heuristic_action(st, 0)
        a1 = fog_tactics_heuristic_action(st, 1)
        _, st, _, _, _ = env.step_env(
            jax.random.fold_in(key, t),
            st,
            {"agent_0": jnp.int32(a0), "agent_1": jnp.int32(a1)},
        )
        states.append(st)

    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        fidx = 0

        for s_i in range(len(states) - 1):
            s0 = states[s_i]
            s1 = states[s_i + 1]

            p0 = np.asarray(s0.unit_pos, dtype=float)
            p1 = np.asarray(s1.unit_pos, dtype=float)
            alive = np.asarray(s1.unit_alive, dtype=bool)
            hp = np.asarray(s1.unit_hp, dtype=int)
            shield = np.asarray(s1.unit_shield, dtype=int)
            node_pos = np.asarray(s1.node_pos, dtype=int)
            node_act = np.asarray(s1.node_active, dtype=bool)
            base_pos = np.asarray(s1.base_pos, dtype=int)

            for sub in range(substeps):
                alpha = (sub + 1) / substeps
                img = Image.new("RGBA", (W, H), (10, 13, 20, 255))
                draw = ImageDraw.Draw(img)

                # 1. Subtle tactical grid
                for g in range(17):
                    draw.line([(ox + g * cell, oy), (ox + g * cell, oy + 16 * cell)], fill=(18, 24, 36, 255), width=1)
                    draw.line([(ox, oy + g * cell), (ox + 16 * cell, oy + g * cell)], fill=(18, 24, 36, 255), width=1)

                # 2. Obstacle barriers
                for y in range(16):
                    for x in range(16):
                        if _FOG_SOLID_NP[y, x]:
                            paste_center(img, sc.get(SPR_DIR, "wall_indestructible", cell), ox + (x + 0.5) * cell, oy + (y + 0.5) * cell - 2)

                # 3. Base depots
                for b_idx in range(len(base_pos)):
                    bx, by = base_pos[b_idx]
                    paste_center(img, sc.get(SPR_DIR, "base_depot", int(cell * 1.35)), ox + (bx + 0.5) * cell, oy + (by + 0.5) * cell - 4)

                # 4. Mineral resource nodes
                for n_idx in range(len(node_pos)):
                    if node_act[n_idx]:
                        nx, ny = node_pos[n_idx]
                        spr_k = "mineral_node_gold" if n_idx % 2 == 1 else "mineral_node_cyan"
                        paste_center(img, sc.get(SPR_DIR, spr_k, int(cell * 1.10)), ox + (nx + 0.5) * cell, oy + (ny + 0.5) * cell - 3)

                # 5. Units & shields
                for u in range(len(alive)):
                    if alive[u]:
                        ux = ox + (p0[u, 0] + (p1[u, 0] - p0[u, 0]) * alpha + 0.5) * cell
                        uy = oy + (p0[u, 1] + (p1[u, 1] - p0[u, 1]) * alpha + 0.5) * cell

                        # Shield bubble
                        if shield[u] > 0:
                            draw.ellipse([ux - 22, uy - 22, ux + 22, uy + 22], fill=(56, 189, 248, 50), outline=(56, 189, 248, 200), width=2)

                        cid = "engineer_p1" if u == 0 else "engineer_p2"
                        cspr = sc.get(CHAR_DIR, f"{cid}_south", int(cell * 0.95), nearest=True)
                        paste_center(img, cspr, ux, uy - 6)

                        # Mini health bar
                        draw.rectangle([ux - 12, uy - 24, ux + 12, uy - 21], fill=(30, 35, 45, 200))
                        hw = int(24 * max(0.0, min(1.0, hp[u] / 100.0)))
                        if hw > 0:
                            draw.rectangle([ux - 12, uy - 24, ux - 12 + hw, uy - 21], fill=(34, 197, 94, 255))

                img.convert("RGB").save(tdir / f"f_{fidx:04d}.png")
                fidx += 1

        encode_webm(tdir, OUT_DIR / "fog_tactics.webm")


def main() -> None:
    parser = argparse.ArgumentParser(description="Render WebM preview videos for Crucibles MARL environments.")
    parser.add_argument(
        "--env",
        choices=["all", "conveyor_workshop", "crossbar_couriers", "blast_arena", "raycast_rovers", "orbital_tug", "fog_tactics"],
        default="all",
        help="Environment to render (default: all)",
    )
    parser.add_argument("--steps", type=int, default=45, help="Number of rollout steps (default: 45)")
    parser.add_argument("--substeps", type=int, default=4, help="Sub-steps per transition (default: 4)")
    args = parser.parse_args()

    sc = SpriteCache()

    render_map = {
        "conveyor_workshop": lambda: render_workshop_preview(sc),
        "crossbar_couriers": lambda: render_couriers_preview(sc),
        "blast_arena": lambda: render_blast_arena_preview(sc, steps=args.steps, substeps=args.substeps),
        "raycast_rovers": lambda: render_raycast_rovers_preview(sc, steps=args.steps, substeps=args.substeps),
        "orbital_tug": lambda: render_orbital_tug_preview(sc, steps=args.steps, substeps=args.substeps),
        "fog_tactics": lambda: render_fog_tactics_preview(sc, steps=args.steps, substeps=args.substeps),
    }

    if args.env == "all":
        for name, fn in render_map.items():
            print(f"--- Rendering preview for {name} ---")
            fn()
    else:
        render_map[args.env]()


if __name__ == "__main__":
    main()
