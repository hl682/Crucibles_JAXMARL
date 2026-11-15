"""Render Lightweight (<350KB) 30fps WebM Gameplay Previews from Real JAX Co-op Rollouts.

Composites actual Blender 4.2 3D-to-2D sprites + PixelLab 4-direction hero sprites
with 4x sub-step smooth interpolation per JAX step, then encodes via FFmpeg VP9.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path
import jax
import jax.numpy as jnp
import numpy as np
from PIL import Image, ImageDraw

from crucibles_jaxmarl import (
    couriers_heuristic_action,
    make,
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
            img = Image.open(folder / f"{name}.png").convert("RGBA")
            resample = Image.Resampling.NEAREST if nearest else Image.Resampling.LANCZOS
            self._cache[key] = img.resize((size, size), resample)
        return self._cache[key]


def paste_center(canvas: Image.Image, spr: Image.Image, cx: float, cy: float) -> None:
    x = int(round(cx - spr.width * 0.5))
    y = int(round(cy - spr.height * 0.5))
    canvas.alpha_composite(spr, (x, y))


def dir_slug(d: int) -> str:
    return "north" if d == 1 else "west" if d == 3 else "east" if d == 4 else "south"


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

    with tempfile.TemporaryDirectory() as tmp:
        tdir = Path(tmp)
        fidx = 0
        substeps = 4
        for s_i in range(len(states) - 1):
            s0, s1 = states[s_i], states[s_i + 1]
            p0 = np.asarray(s0.agent_pos, dtype=float)
            p1 = np.asarray(s1.agent_pos, dtype=float)
            grid = np.asarray(s1.grid_items, dtype=int)
            dirs = np.asarray(s1.agent_dir, dtype=int)
            invs = np.asarray(s1.agent_inv, dtype=int)
            divs = np.asarray(s1.diverters, dtype=int)

            for sub in range(substeps):
                alpha = (sub + 1) / substeps
                img = Image.new("RGBA", (W, H), (8, 13, 25, 255))
                belt_f = (fidx // 4) % 2

                for y in range(7):
                    for x in range(10):
                        cx = ox + x * cell + cell * 0.5
                        cy = oy + y * cell + cell * 0.5
                        paste_center(img, sc.get(SPR_DIR, "tile_floor_foundry", int(cell * 1.08)), cx, cy)
                        t = layout[y, x]
                        k = None
                        if t == TILE_WALL:
                            k = "tile_wall_foundry"
                        elif t == TILE_BELT_EAST:
                            k = f"belt_east_{belt_f}"
                        elif t == TILE_BELT_SOUTH:
                            k = f"belt_south_{belt_f}"
                        elif t == TILE_BELT_NORTH:
                            k = f"belt_north_{belt_f}"
                        elif t == TILE_DIVERTER_TOP:
                            k = f"diverter_gate_{divs[0]}"
                        elif t == TILE_DIVERTER_BOT:
                            k = f"diverter_gate_{divs[1]}"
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
                        elif t in (TILE_DISPATCH_TOP, TILE_DISPATCH_BOT):
                            k = "dispatch_pod"
                        elif t == TILE_INCINERATOR:
                            k = "incinerator"
                        elif t == TILE_OVERDRIVE_PAD:
                            k = "overdrive_pad"
                        if k:
                            paste_center(img, sc.get(SPR_DIR, k, int(cell * 1.12)), cx, cy - 2)

                        it = int(grid[y, x])
                        if it in W_ITEM_MAP:
                            paste_center(img, sc.get(SPR_DIR, W_ITEM_MAP[it], int(cell * 0.64)), cx, cy - 3)

                inf_out = int(s1.infuser_out)
                if inf_out in W_ITEM_MAP:
                    paste_center(
                        img,
                        sc.get(SPR_DIR, W_ITEM_MAP[inf_out], int(cell * 0.72)),
                        ox + 7.5 * cell,
                        oy + 3.5 * cell - 14,
                    )

                for i, cid in enumerate(("engineer_p1", "engineer_p2")):
                    gx = p0[i, 0] + (p1[i, 0] - p0[i, 0]) * alpha
                    gy = p0[i, 1] + (p1[i, 1] - p0[i, 1]) * alpha
                    sx = ox + (gx + 0.5) * cell
                    sy = oy + (gy + 0.5) * cell
                    cspr = sc.get(CHAR_DIR, f"{cid}_{dir_slug(int(dirs[i]))}", int(cell * 0.88), nearest=True)
                    paste_center(img, cspr, sx, sy - 6)
                    if int(invs[i]) in W_ITEM_MAP:
                        paste_center(img, sc.get(SPR_DIR, W_ITEM_MAP[int(invs[i])], int(cell * 0.54)), sx, sy - 28)

                img.convert("RGB").save(tdir / f"f_{fidx:04d}.png")
                fidx += 1

        encode_webm(tdir, OUT_DIR / "conveyor_workshop.webm")


def render_couriers_preview(sc: SpriteCache) -> None:
    env = make("crossbar_couriers_v2")
    key = jax.random.PRNGKey(77)
    _, st = env.reset(key)
    layout = np.asarray(ARENA_LAYOUT, dtype=int)

    cell = 52
    W, H = 11 * cell + 32, 7 * cell + 32
    ox, oy = 16, 16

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

    with tempfile.TemporaryDirectory() as tmp:
        tdir = Path(tmp)
        fidx = 0
        substeps = 4
        for s_i in range(len(states) - 1):
            s0, s1 = states[s_i], states[s_i + 1]
            p0 = np.asarray(s0.agent_pos, dtype=float)
            p1 = np.asarray(s1.agent_pos, dtype=float)
            dy0 = np.asarray(s0.drone_y, dtype=float)
            dy1 = np.asarray(s1.drone_y, dtype=float)
            floor = np.asarray(s1.floor_items, dtype=int)
            dirs = np.asarray(s1.agent_dir, dtype=int)
            invs = np.asarray(s1.agent_inv, dtype=int)
            laser_on = int(s1.laser_phase) < 3 and int(s1.emp_timer) == 0

            for sub in range(substeps):
                alpha = (sub + 1) / substeps
                img = Image.new("RGBA", (W, H), (8, 11, 24, 255))

                for y in range(7):
                    for x in range(11):
                        cx = ox + x * cell + cell * 0.5
                        cy = oy + y * cell + cell * 0.5
                        paste_center(img, sc.get(SPR_DIR, "tile_floor_arena", int(cell * 1.08)), cx, cy)
                        t = layout[y, x]
                        k = None
                        if t == CTILE_WALL:
                            k = "tile_wall_foundry"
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


def main() -> None:
    sc = SpriteCache()
    render_workshop_preview(sc)
    render_couriers_preview(sc)


if __name__ == "__main__":
    main()
