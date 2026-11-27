"""Headless Blender 4.2 LTS 45-Degree Orthographic 3D-to-2D Sprite Studio.

Run via:
  "F:\program files\blender\blender.exe" --background --python art_pipeline/render_blender_assets.py

Locks camera angle (45 deg elevation orthographic), studio 3-point lighting, and
materials so every tile, conveyor, machine, crystal, and parcel shares a unified,
high-craft 2.5D industrial/arcade aesthetic with zero debug text.
Conserves PixelLab quota by consuming exactly 0 external API calls.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import sys
import bpy


OUT_DIR = Path(__file__).resolve().parent.parent / "web" / "public" / "assets" / "sprites"


def reset_studio(res: int = 128) -> bpy.types.Collection:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene

    # Deterministic, crisp headless raytracing with OpenImageDenoise
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 48
    scene.cycles.use_denoising = True
    scene.render.resolution_x = res
    scene.render.resolution_y = res
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - High Contrast"

    # World ambient fill
    world = bpy.data.worlds.new("StudioWorld")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    bg.inputs[0].default_value = (0.10, 0.13, 0.20, 1.0)
    bg.inputs[1].default_value = 0.50

    # 45-degree elevation orthographic camera (cardinal-aligned 2.5D oblique!)
    cam_data = bpy.data.cameras.new("StudioCam")
    cam_data.type = "ORTHO"
    cam_data.ortho_scale = 1.34
    cam_obj = bpy.data.objects.new("StudioCam", cam_data)
    scene.collection.objects.link(cam_obj)
    cam_obj.location = (0.0, -3.2, 3.34)
    cam_obj.rotation_euler = (math.radians(45.0), 0.0, 0.0)
    scene.camera = cam_obj

    # 3-Point Studio Lighting
    def add_sun(name: str, energy: float, color: tuple[float, float, float], rot_deg: tuple[float, float, float]):
        ldata = bpy.data.lights.new(name=name, type="SUN")
        ldata.energy = energy
        ldata.color = color
        ldata.angle = math.radians(12.0)
        lobj = bpy.data.objects.new(name=name, object_data=ldata)
        scene.collection.objects.link(lobj)
        lobj.rotation_euler = tuple(math.radians(a) for a in rot_deg)

    add_sun("KeySun", 2.1, (1.0, 0.96, 0.90), (42.0, -28.0, 22.0))
    add_sun("FillSun", 0.95, (0.72, 0.86, 1.0), (55.0, 35.0, -140.0))
    add_sun("RimSun", 1.35, (0.65, 0.95, 1.0), (-30.0, 15.0, 175.0))

    subject_col = bpy.data.collections.new("Subject")
    scene.collection.children.link(subject_col)
    return subject_col


def clear_subject(col: bpy.types.Collection) -> None:
    for obj in list(col.objects):
        bpy.data.objects.remove(obj, do_unlink=True)


def make_mat(
    name: str,
    color: tuple[float, float, float],
    metallic: float = 0.35,
    roughness: float = 0.35,
    emission: tuple[float, float, float] | None = None,
    emission_strength: float = 0.0,
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    if emission is not None and emission_strength > 0:
        bsdf.inputs["Emission Color"].default_value = (*emission, 1.0)
        bsdf.inputs["Emission Strength"].default_value = emission_strength
    return mat


def link_only(col: bpy.types.Collection, obj: bpy.types.Object) -> bpy.types.Object:
    for c in list(obj.users_collection):
        c.objects.unlink(obj)
    col.objects.link(obj)
    return obj


def add_box(
    col: bpy.types.Collection,
    size: tuple[float, float, float],
    loc: tuple[float, float, float],
    mat: bpy.types.Material,
    bevel: float = 0.03,
    rot_z_deg: float = 0.0,
) -> bpy.types.Object:
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc)
    obj = bpy.context.active_object
    obj.scale = size
    obj.rotation_euler = (0.0, 0.0, math.radians(rot_z_deg))
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    if bevel > 0:
        mod = obj.modifiers.new("Bevel", "BEVEL")
        mod.width = bevel
        mod.segments = 2
    obj.data.materials.append(mat)
    return link_only(col, obj)


def add_cyl(
    col: bpy.types.Collection,
    radius: float,
    depth: float,
    loc: tuple[float, float, float],
    mat: bpy.types.Material,
    vertices: int = 24,
    rot_deg: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> bpy.types.Object:
    bpy.ops.mesh.primitive_cylinder_add(vertices=vertices, radius=radius, depth=depth, location=loc)
    obj = bpy.context.active_object
    obj.rotation_euler = tuple(math.radians(a) for a in rot_deg)
    obj.data.materials.append(mat)
    return link_only(col, obj)


def add_ico(
    col: bpy.types.Collection,
    radius: float,
    loc: tuple[float, float, float],
    mat: bpy.types.Material,
    subdivisions: int = 1,
    scale: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> bpy.types.Object:
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=subdivisions, radius=radius, location=loc)
    obj = bpy.context.active_object
    obj.scale = scale
    obj.data.materials.append(mat)
    return link_only(col, obj)


def render_to(name: str) -> str:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / f"{name}.png"
    bpy.context.scene.render.filepath = str(out_path)
    bpy.ops.render.render(write_still=True)
    return f"assets/sprites/{name}.png"


def create_materials() -> dict[str, bpy.types.Material]:
    mats: dict[str, bpy.types.Material] = {}
    mats["steel_dark"] = make_mat("SteelDark", (0.13, 0.16, 0.21), metallic=0.75, roughness=0.38)
    mats["steel_mid"] = make_mat("SteelMid", (0.24, 0.29, 0.36), metallic=0.80, roughness=0.30)
    mats["steel_light"] = make_mat("SteelLight", (0.48, 0.55, 0.64), metallic=0.85, roughness=0.24)
    mats["arena_deck"] = make_mat("ArenaDeck", (0.10, 0.12, 0.20), metallic=0.60, roughness=0.42)
    mats["wall_top"] = make_mat("WallTop", (0.20, 0.24, 0.31), metallic=0.7, roughness=0.32)
    mats["brass"] = make_mat("Brass", (0.85, 0.62, 0.20), metallic=0.88, roughness=0.22)

    mats["cyan_glow"] = make_mat("CyanGlow", (0.04, 0.78, 0.98), metallic=0.1, roughness=0.20, emission=(0.05, 0.82, 1.0), emission_strength=1.8)
    mats["cobalt"] = make_mat("Cobalt", (0.08, 0.42, 0.98), metallic=0.25, roughness=0.18, emission=(0.08, 0.40, 0.98), emission_strength=1.4)
    mats["ruby"] = make_mat("Ruby", (0.96, 0.12, 0.26), metallic=0.25, roughness=0.18, emission=(0.96, 0.12, 0.26), emission_strength=1.5)
    mats["amber_glow"] = make_mat("AmberGlow", (1.0, 0.58, 0.05), metallic=0.2, roughness=0.20, emission=(1.0, 0.55, 0.05), emission_strength=1.8)
    mats["violet_glow"] = make_mat("VioletGlow", (0.68, 0.20, 0.98), metallic=0.2, roughness=0.20, emission=(0.68, 0.20, 0.98), emission_strength=1.8)
    mats["emerald_glow"] = make_mat("EmeraldGlow", (0.10, 0.90, 0.48), metallic=0.2, roughness=0.20, emission=(0.10, 0.90, 0.48), emission_strength=1.8)
    mats["gold_core"] = make_mat("GoldCore", (1.0, 0.78, 0.16), metallic=0.45, roughness=0.14, emission=(1.0, 0.72, 0.12), emission_strength=2.2)
    mats["cardboard"] = make_mat("ParcelBox", (0.62, 0.41, 0.21), metallic=0.05, roughness=0.65)

    # New Materials for Blast, LiDAR, Tug, and Stealth environments
    mats["hazard_stripe"] = make_mat("HazardStripe", (0.95, 0.72, 0.08), metallic=0.15, roughness=0.35)
    mats["bomb_casing"] = make_mat("BombCasing", (0.07, 0.08, 0.10), metallic=0.85, roughness=0.25)
    mats["fuse_spark"] = make_mat("FuseSpark", (1.0, 0.95, 0.60), metallic=0.0, roughness=0.1, emission=(1.0, 0.90, 0.50), emission_strength=4.0)
    mats["crate_wood"] = make_mat("CrateComposite", (0.28, 0.22, 0.16), metallic=0.20, roughness=0.60)
    mats["asteroid_rock"] = make_mat("AsteroidRock", (0.16, 0.15, 0.16), metallic=0.05, roughness=0.88)
    mats["asteroid_ore"] = make_mat("AsteroidOre", (0.95, 0.76, 0.18), metallic=0.92, roughness=0.18, emission=(0.95, 0.70, 0.15), emission_strength=1.5)
    mats["debris_metal"] = make_mat("DebrisAlloy", (0.35, 0.38, 0.44), metallic=0.75, roughness=0.45)
    mats["radar_dish"] = make_mat("RadarDish", (0.42, 0.48, 0.55), metallic=0.82, roughness=0.28)
    mats["depot_roof"] = make_mat("DepotRoof", (0.16, 0.20, 0.26), metallic=0.70, roughness=0.32)
    mats["plasma_thrust"] = make_mat("PlasmaThrust", (0.10, 0.85, 1.00), metallic=0.0, roughness=0.1, emission=(0.10, 0.85, 1.00), emission_strength=3.5)
    mats["plasma_orange"] = make_mat("PlasmaOrange", (1.00, 0.50, 0.05), metallic=0.0, roughness=0.1, emission=(1.00, 0.50, 0.05), emission_strength=3.5)
    return mats


def render_workshop_and_couriers(col: bpy.types.Collection, mats: dict[str, bpy.types.Material], manifest: dict[str, str]) -> None:
    """Renders legacy 41 sprites for Conveyor Workshop and Crossbar Couriers."""
    m_steel_dark = mats["steel_dark"]
    m_steel_mid = mats["steel_mid"]
    m_steel_light = mats["steel_light"]
    m_arena_deck = mats["arena_deck"]
    m_wall_top = mats["wall_top"]
    m_brass = mats["brass"]
    m_cyan_glow = mats["cyan_glow"]
    m_cobalt = mats["cobalt"]
    m_ruby = mats["ruby"]
    m_amber_glow = mats["amber_glow"]
    m_violet_glow = mats["violet_glow"]
    m_emerald_glow = mats["emerald_glow"]
    m_gold_core = mats["gold_core"]
    m_cardboard = mats["cardboard"]

    # 1. Foundry Floor Tile
    clear_subject(col)
    add_box(col, (0.98, 0.98, 0.10), (0, 0, -0.05), m_steel_dark, bevel=0.02)
    add_box(col, (0.86, 0.86, 0.02), (0, 0, 0.01), m_steel_mid, bevel=0.01)
    for rx in (-0.36, 0.36):
        for ry in (-0.36, 0.36):
            add_cyl(col, 0.035, 0.04, (rx, ry, 0.02), m_steel_light, vertices=12)
    manifest["tile_floor_foundry"] = render_to("tile_floor_foundry")

    # 2. Arena Deck Floor Tile
    clear_subject(col)
    add_box(col, (0.98, 0.98, 0.10), (0, 0, -0.05), m_arena_deck, bevel=0.02)
    add_box(col, (0.90, 0.90, 0.015), (0, 0, 0.008), m_steel_dark, bevel=0.01)
    manifest["tile_floor_arena"] = render_to("tile_floor_arena")

    # 3. Industrial Bulkhead Wall
    clear_subject(col)
    add_box(col, (0.98, 0.98, 0.52), (0, 0, 0.21), m_wall_top, bevel=0.04)
    add_box(col, (0.82, 0.82, 0.08), (0, 0, 0.48), m_steel_mid, bevel=0.02)
    add_box(col, (0.88, 0.10, 0.06), (0, -0.44, 0.20), m_brass, bevel=0.01)
    manifest["tile_wall_foundry"] = render_to("tile_wall_foundry")

    # 4. Conveyor Belts (East 2 frames, South, North)
    def build_belt(rot_deg: float, phase: float, key_name: str):
        clear_subject(col)
        root = bpy.data.objects.new("BeltRoot", None)
        col.objects.link(root)
        p_base = add_box(col, (0.98, 0.76, 0.14), (0, 0, 0.02), m_steel_dark, bevel=0.02)
        r1 = add_box(col, (0.98, 0.07, 0.20), (0, 0.35, 0.07), m_steel_light, bevel=0.015)
        r2 = add_box(col, (0.98, 0.07, 0.20), (0, -0.35, 0.07), m_steel_light, bevel=0.015)
        g1 = add_box(col, (0.96, 0.025, 0.03), (0, 0.31, 0.16), m_cyan_glow, bevel=0.005)
        g2 = add_box(col, (0.96, 0.025, 0.03), (0, -0.31, 0.16), m_cyan_glow, bevel=0.005)
        parts = [p_base, r1, r2, g1, g2]
        for i in range(-2, 3):
            cx = i * 0.22 + phase * 0.11
            if -0.42 <= cx <= 0.42:
                roller = add_cyl(col, 0.045, 0.60, (cx, 0, 0.09), m_steel_mid, rot_deg=(90, 0, 0))
                chev_a = add_box(col, (0.06, 0.24, 0.03), (cx + 0.03, 0.10, 0.13), m_cyan_glow, bevel=0.005, rot_z_deg=35)
                chev_b = add_box(col, (0.06, 0.24, 0.03), (cx + 0.03, -0.10, 0.13), m_cyan_glow, bevel=0.005, rot_z_deg=-35)
                parts.extend([roller, chev_a, chev_b])
        for p in parts:
            p.parent = root
        root.rotation_euler = (0.0, 0.0, math.radians(rot_deg))
        manifest[key_name] = render_to(key_name)

    build_belt(0.0, 0.0, "belt_east_0")
    build_belt(0.0, 1.0, "belt_east_1")
    build_belt(-90.0, 0.0, "belt_south_0")
    build_belt(-90.0, 1.0, "belt_south_1")
    build_belt(90.0, 0.0, "belt_north_0")
    build_belt(90.0, 1.0, "belt_north_1")

    # 5. Diverter Gate (0 = Straight Cyan, 1 = Divert Amber)
    for mode, mat_sig, angle, kname in (
        (0, m_cyan_glow, 0.0, "diverter_gate_0"),
        (1, m_amber_glow, -42.0, "diverter_gate_1"),
    ):
        clear_subject(col)
        add_box(col, (0.94, 0.94, 0.16), (0, 0, 0.03), m_steel_mid, bevel=0.03)
        add_cyl(col, 0.22, 0.24, (0, 0, 0.14), m_steel_dark, vertices=16)
        add_cyl(col, 0.13, 0.28, (0, 0, 0.17), mat_sig, vertices=16)
        add_box(col, (0.58, 0.12, 0.14), (0.10, 0.0, 0.22), m_brass, bevel=0.02, rot_z_deg=angle)
        manifest[kname] = render_to(kname)

    # 6. Ore Extractors (Cobalt & Ruby)
    for ore_mat, kname in ((m_cobalt, "extractor_cobalt"), (m_ruby, "extractor_ruby")):
        clear_subject(col)
        add_box(col, (0.94, 0.94, 0.44), (0, 0, 0.18), m_steel_dark, bevel=0.04)
        add_cyl(col, 0.30, 0.32, (-0.06, 0, 0.42), m_steel_mid, vertices=8)
        add_ico(col, 0.22, (-0.06, 0, 0.56), ore_mat, subdivisions=1)
        add_box(col, (0.36, 0.44, 0.22), (0.34, 0, 0.14), m_brass, bevel=0.02)
        manifest[kname] = render_to(kname)

    # 7. Cutter Presses (Cobalt & Ruby)
    for gem_mat, kname in ((m_cobalt, "cutter_cobalt"), (m_ruby, "cutter_ruby")):
        clear_subject(col)
        add_box(col, (0.92, 0.92, 0.34), (0, 0, 0.14), m_steel_mid, bevel=0.04)
        add_box(col, (0.76, 0.20, 0.48), (0, 0.22, 0.34), m_steel_dark, bevel=0.03)
        add_cyl(col, 0.26, 0.06, (0, 0.0, 0.36), m_steel_light, rot_deg=(0, 90, 0), vertices=20)
        add_box(col, (0.64, 0.08, 0.06), (0, -0.34, 0.32), gem_mat, bevel=0.01)
        manifest[kname] = render_to(kname)

    # 8. Buffer Tray
    clear_subject(col)
    add_box(col, (0.84, 0.84, 0.14), (0, 0, 0.04), m_steel_mid, bevel=0.03)
    add_box(col, (0.66, 0.66, 0.06), (0, 0, 0.11), m_steel_dark, bevel=0.02)
    add_cyl(col, 0.26, 0.03, (0, 0, 0.13), m_cyan_glow, vertices=20)
    manifest["tray_buffer"] = render_to("tray_buffer")

    # 9. Prism Infuser (Central Reactor)
    clear_subject(col)
    add_cyl(col, 0.46, 0.22, (0, 0, 0.08), m_steel_dark, vertices=6)
    add_cyl(col, 0.36, 0.34, (0, 0, 0.22), m_steel_mid, vertices=6)
    add_cyl(col, 0.26, 0.06, (0, 0, 0.40), m_gold_core, vertices=18)
    for ang in (0, 120, 240):
        rad = math.radians(ang)
        add_box(col, (0.12, 0.12, 0.44), (math.cos(rad) * 0.34, math.sin(rad) * 0.34, 0.28), m_cyan_glow, bevel=0.02, rot_z_deg=ang)
    manifest["prism_infuser"] = render_to("prism_infuser")

    # 10. Dispatch Pod & Delivery Chute
    for glow_m, kname in ((m_gold_core, "dispatch_pod"), (m_emerald_glow, "delivery_chute")):
        clear_subject(col)
        add_box(col, (0.92, 0.92, 0.36), (0, 0, 0.15), m_steel_dark, bevel=0.04)
        add_cyl(col, 0.34, 0.18, (0, 0, 0.34), m_brass, vertices=16)
        add_cyl(col, 0.24, 0.06, (0, 0, 0.43), glow_m, vertices=16)
        manifest[kname] = render_to(kname)

    # 11. Scrap Incinerator & Overdrive Pad
    clear_subject(col)
    add_box(col, (0.90, 0.90, 0.34), (0, 0, 0.14), m_steel_dark, bevel=0.03)
    add_box(col, (0.64, 0.64, 0.06), (0, 0, 0.31), m_ruby, bevel=0.01)
    manifest["incinerator"] = render_to("incinerator")

    clear_subject(col)
    add_box(col, (0.88, 0.88, 0.10), (0, 0, 0.02), m_brass, bevel=0.02)
    add_cyl(col, 0.30, 0.06, (0, 0, 0.08), m_gold_core, vertices=16)
    manifest["overdrive_pad"] = render_to("overdrive_pad")

    # 12. Workshop Crystals & Cores (Items 1..7)
    clear_subject(col)
    add_ico(col, 0.28, (-0.05, 0.02, 0.22), m_cobalt, subdivisions=1, scale=(1.1, 0.85, 0.95))
    add_ico(col, 0.18, (0.14, -0.08, 0.16), m_cobalt, subdivisions=1)
    manifest["item_raw_cobalt"] = render_to("item_raw_cobalt")

    clear_subject(col)
    add_ico(col, 0.28, (0.04, 0.02, 0.22), m_ruby, subdivisions=1, scale=(0.95, 1.1, 0.95))
    add_ico(col, 0.18, (-0.14, -0.08, 0.16), m_ruby, subdivisions=1)
    manifest["item_raw_ruby"] = render_to("item_raw_ruby")

    clear_subject(col)
    add_cyl(col, 0.26, 0.26, (0, 0, 0.22), m_cobalt, vertices=6)
    manifest["item_cut_cobalt"] = render_to("item_cut_cobalt")

    clear_subject(col)
    add_cyl(col, 0.26, 0.26, (0, 0, 0.22), m_ruby, vertices=6)
    manifest["item_cut_ruby"] = render_to("item_cut_ruby")

    clear_subject(col)
    add_ico(col, 0.28, (0, 0, 0.28), m_cyan_glow, subdivisions=1, scale=(0.75, 0.75, 1.35))
    add_cyl(col, 0.32, 0.04, (0, 0, 0.18), m_brass, vertices=16)
    manifest["item_prism_cobalt"] = render_to("item_prism_cobalt")

    clear_subject(col)
    add_ico(col, 0.28, (0, 0, 0.28), m_ruby, subdivisions=1, scale=(0.75, 0.75, 1.35))
    add_cyl(col, 0.32, 0.04, (0, 0, 0.18), m_brass, vertices=16)
    manifest["item_prism_ruby"] = render_to("item_prism_ruby")

    clear_subject(col)
    add_ico(col, 0.26, (0, 0, 0.28), m_gold_core, subdivisions=2)
    add_cyl(col, 0.36, 0.05, (0, 0, 0.28), m_cyan_glow, vertices=24, rot_deg=(28, 0, 0))
    add_cyl(col, 0.36, 0.05, (0, 0, 0.28), m_brass, vertices=24, rot_deg=(-28, 35, 0))
    manifest["item_fusion_core"] = render_to("item_fusion_core")

    # 13. Crossbar Couriers Stations & Props
    for gmat, kname in (
        (m_amber_glow, "dispenser_volt"),
        (m_cyan_glow, "dispenser_cryo"),
        (m_violet_glow, "dispenser_holo"),
    ):
        clear_subject(col)
        add_box(col, (0.90, 0.90, 0.42), (0, 0, 0.18), m_steel_mid, bevel=0.04)
        add_box(col, (0.62, 0.62, 0.10), (0, 0, 0.41), gmat, bevel=0.02)
        manifest[kname] = render_to(kname)

    clear_subject(col)
    add_box(col, (0.90, 0.90, 0.30), (0, 0, 0.12), m_brass, bevel=0.04)
    add_box(col, (0.70, 0.70, 0.06), (0, 0, 0.29), m_steel_light, bevel=0.02)
    manifest["packing_bench"] = render_to("packing_bench")

    clear_subject(col)
    add_box(col, (0.94, 0.94, 0.32), (0, 0, 0.13), m_steel_mid, bevel=0.03)
    add_box(col, (0.80, 0.24, 0.05), (0, 0, 0.30), m_emerald_glow, bevel=0.01)
    manifest["relay_counter"] = render_to("relay_counter")

    clear_subject(col)
    add_box(col, (0.86, 0.86, 0.08), (0, 0, 0.02), m_steel_mid, bevel=0.02)
    add_cyl(col, 0.32, 0.05, (0, 0, 0.07), m_emerald_glow, vertices=20)
    manifest["emp_pad"] = render_to("emp_pad")

    clear_subject(col)
    add_cyl(col, 0.34, 0.16, (0, 0, 0.20), m_steel_dark, vertices=18)
    add_ico(col, 0.20, (0, 0, 0.30), m_ruby, subdivisions=2)
    add_cyl(col, 0.40, 0.04, (0, 0, 0.16), m_amber_glow, vertices=20)
    manifest["patrol_drone"] = render_to("patrol_drone")

    # Courier Ingredients & Sealed Parcels
    clear_subject(col)
    add_cyl(col, 0.20, 0.36, (0, 0, 0.22), m_amber_glow, vertices=14)
    add_cyl(col, 0.12, 0.08, (0, 0, 0.42), m_steel_light, vertices=12)
    manifest["c_item_volt"] = render_to("c_item_volt")

    clear_subject(col)
    add_cyl(col, 0.20, 0.36, (0, 0, 0.22), m_cyan_glow, vertices=14)
    manifest["c_item_cryo"] = render_to("c_item_cryo")

    clear_subject(col)
    add_box(col, (0.40, 0.40, 0.10), (0, 0, 0.18), m_violet_glow, bevel=0.02, rot_z_deg=45)
    manifest["c_item_holo"] = render_to("c_item_holo")

    for strap_mat, kname in (
        (m_cyan_glow, "c_parcel_cyan"),
        (m_violet_glow, "c_parcel_violet"),
        (m_amber_glow, "c_parcel_amber"),
    ):
        clear_subject(col)
        add_box(col, (0.54, 0.54, 0.44), (0, 0, 0.22), m_cardboard, bevel=0.03)
        add_box(col, (0.57, 0.12, 0.46), (0, 0, 0.22), strap_mat, bevel=0.01)
        add_box(col, (0.12, 0.57, 0.46), (0, 0, 0.22), strap_mat, bevel=0.01)
        manifest[kname] = render_to(kname)


def render_blast_arena(col: bpy.types.Collection, mats: dict[str, bpy.types.Material], manifest: dict[str, str]) -> None:
    """Renders 7 procedural sprites for Blast Arena."""
    m_steel_dark = mats["steel_dark"]
    m_steel_mid = mats["steel_mid"]
    m_steel_light = mats["steel_light"]
    m_arena_deck = mats["arena_deck"]
    m_wall_top = mats["wall_top"]
    m_brass = mats["brass"]
    m_cyan_glow = mats["cyan_glow"]
    m_cobalt = mats["cobalt"]
    m_ruby = mats["ruby"]
    m_amber_glow = mats["amber_glow"]
    m_emerald_glow = mats["emerald_glow"]
    m_gold_core = mats["gold_core"]
    m_hazard_stripe = mats["hazard_stripe"]
    m_bomb_casing = mats["bomb_casing"]
    m_fuse_spark = mats["fuse_spark"]
    m_crate_wood = mats["crate_wood"]

    # 1. Blast Floor Tile (tile_floor_blast)
    clear_subject(col)
    add_box(col, (0.98, 0.98, 0.08), (0, 0, -0.04), m_steel_dark, bevel=0.02)
    add_box(col, (0.88, 0.88, 0.015), (0, 0, 0.005), m_arena_deck, bevel=0.01)
    add_box(col, (0.84, 0.04, 0.01), (0, 0, 0.015), m_amber_glow, bevel=0.002)
    add_box(col, (0.04, 0.84, 0.01), (0, 0, 0.015), m_amber_glow, bevel=0.002)
    for rx in (-0.36, 0.36):
        for ry in (-0.36, 0.36):
            add_cyl(col, 0.035, 0.03, (rx, ry, 0.015), m_brass, vertices=12)
    manifest["tile_floor_blast"] = render_to("tile_floor_blast")

    # 2. Indestructible Wall (wall_indestructible)
    clear_subject(col)
    add_box(col, (0.98, 0.98, 0.30), (0, 0, 0.12), m_steel_dark, bevel=0.04)
    add_box(col, (0.84, 0.84, 0.34), (0, 0, 0.36), m_wall_top, bevel=0.03)
    add_box(col, (0.70, 0.70, 0.08), (0, 0, 0.55), m_steel_mid, bevel=0.02)
    add_box(col, (0.76, 0.12, 0.42), (0, -0.42, 0.26), m_brass, bevel=0.015)
    add_box(col, (0.50, 0.04, 0.10), (0, -0.44, 0.32), m_hazard_stripe, bevel=0.005)
    add_cyl(col, 0.12, 0.05, (0, 0, 0.60), m_steel_light, vertices=16)
    manifest["wall_indestructible"] = render_to("wall_indestructible")

    # 3. Destructible Block / Crate (block_destructible)
    clear_subject(col)
    add_box(col, (0.88, 0.88, 0.52), (0, 0, 0.24), m_crate_wood, bevel=0.03)
    for cx in (-0.38, 0.38):
        for cy in (-0.38, 0.38):
            add_box(col, (0.12, 0.12, 0.54), (cx, cy, 0.24), m_steel_dark, bevel=0.015)
    add_box(col, (0.90, 0.90, 0.08), (0, 0, 0.24), m_steel_mid, bevel=0.01)
    add_ico(col, 0.22, (0, 0, 0.25), m_amber_glow, subdivisions=1)
    add_box(col, (0.36, 0.06, 0.22), (0, -0.42, 0.25), m_gold_core, bevel=0.005)
    manifest["block_destructible"] = render_to("block_destructible")

    # 4. Ticking Cyber Bomb (bomb_ticking)
    clear_subject(col)
    add_cyl(col, 0.24, 0.04, (0, 0, 0.02), m_steel_dark, vertices=16)
    add_ico(col, 0.35, (0, 0, 0.36), m_bomb_casing, subdivisions=3)
    add_cyl(col, 0.36, 0.07, (0, 0, 0.36), m_ruby, vertices=24)
    add_cyl(col, 0.36, 0.07, (0, 0, 0.36), m_ruby, vertices=24, rot_deg=(90, 0, 0))
    add_cyl(col, 0.14, 0.12, (0, 0, 0.72), m_brass, vertices=16)
    add_cyl(col, 0.03, 0.08, (0, 0, 0.78), m_steel_light, vertices=8)
    add_ico(col, 0.08, (0, 0, 0.84), m_fuse_spark, subdivisions=1)
    manifest["bomb_ticking"] = render_to("bomb_ticking")

    # 5. Blast Range Powerup (powerup_range)
    clear_subject(col)
    add_cyl(col, 0.38, 0.06, (0, 0, 0.03), m_steel_dark, vertices=24)
    add_cyl(col, 0.32, 0.03, (0, 0, 0.06), m_ruby, vertices=24)
    add_box(col, (0.64, 0.14, 0.14), (0, 0, 0.34), m_ruby, bevel=0.03)
    add_box(col, (0.14, 0.64, 0.14), (0, 0, 0.34), m_ruby, bevel=0.03)
    add_ico(col, 0.16, (0, 0, 0.34), m_gold_core, subdivisions=1, scale=(1.2, 1.2, 1.2))
    manifest["powerup_range"] = render_to("powerup_range")

    # 6. Bomb Capacity Powerup (powerup_bomb)
    clear_subject(col)
    add_cyl(col, 0.38, 0.06, (0, 0, 0.03), m_steel_dark, vertices=24)
    add_cyl(col, 0.32, 0.03, (0, 0, 0.06), m_cyan_glow, vertices=24)
    add_ico(col, 0.22, (0, 0, 0.34), m_cobalt, subdivisions=2)
    add_cyl(col, 0.30, 0.04, (0, 0, 0.34), m_cyan_glow, vertices=20, rot_deg=(30, 20, 0))
    add_cyl(col, 0.08, 0.08, (0, 0, 0.56), m_brass, vertices=12)
    add_ico(col, 0.06, (0, 0, 0.64), m_cyan_glow, subdivisions=1)
    manifest["powerup_bomb"] = render_to("powerup_bomb")

    # 7. Speed Booster Powerup (powerup_speed)
    clear_subject(col)
    add_cyl(col, 0.38, 0.06, (0, 0, 0.03), m_steel_dark, vertices=24)
    add_cyl(col, 0.32, 0.03, (0, 0, 0.06), m_emerald_glow, vertices=24)
    add_box(col, (0.42, 0.10, 0.12), (0, 0.12, 0.36), m_emerald_glow, bevel=0.02, rot_z_deg=35)
    add_box(col, (0.42, 0.10, 0.12), (0, -0.12, 0.36), m_emerald_glow, bevel=0.02, rot_z_deg=-35)
    add_ico(col, 0.14, (0, 0, 0.34), m_gold_core, subdivisions=1)
    manifest["powerup_speed"] = render_to("powerup_speed")


def render_lidar_arena(col: bpy.types.Collection, mats: dict[str, bpy.types.Material], manifest: dict[str, str]) -> None:
    """Renders 5 procedural sprites for LiDAR Arena."""
    m_steel_dark = mats["steel_dark"]
    m_steel_mid = mats["steel_mid"]
    m_steel_light = mats["steel_light"]
    m_wall_top = mats["wall_top"]
    m_brass = mats["brass"]
    m_cyan_glow = mats["cyan_glow"]
    m_cobalt = mats["cobalt"]
    m_ruby = mats["ruby"]
    m_emerald_glow = mats["emerald_glow"]
    m_gold_core = mats["gold_core"]
    m_plasma_thrust = mats["plasma_thrust"]
    m_plasma_orange = mats["plasma_orange"]

    # 8. Boundary Perimeter Node (arena_boundary_node)
    clear_subject(col)
    add_cyl(col, 0.44, 0.16, (0, 0, 0.08), m_steel_dark, vertices=6)
    add_cyl(col, 0.34, 0.14, (0, 0, 0.21), m_steel_mid, vertices=6)
    add_cyl(col, 0.18, 0.36, (0, 0, 0.44), m_steel_light, vertices=12)
    add_cyl(col, 0.28, 0.08, (0, 0, 0.62), m_cyan_glow, vertices=18)
    add_ico(col, 0.14, (0, 0, 0.66), m_emerald_glow, subdivisions=1)
    add_cyl(col, 0.22, 0.06, (0, 0, 0.72), m_steel_dark, vertices=6)
    manifest["arena_boundary_node"] = render_to("arena_boundary_node")

    # 9. Kinetic Drone P1 (kinetic_drone_p1)
    clear_subject(col)
    add_box(col, (0.64, 0.76, 0.18), (0, 0, 0.18), m_cobalt, bevel=0.04)
    add_cyl(col, 0.28, 0.18, (0, 0.30, 0.18), m_steel_light, vertices=3, rot_deg=(0, 0, 90))
    add_box(col, (0.36, 0.28, 0.10), (0, 0.06, 0.28), m_cyan_glow, bevel=0.02)
    add_cyl(col, 0.16, 0.10, (0, -0.06, 0.34), m_steel_dark, vertices=16)
    add_ico(col, 0.10, (0, -0.06, 0.40), m_emerald_glow, subdivisions=1)
    add_cyl(col, 0.05, 0.28, (0, 0.46, 0.16), m_steel_dark, vertices=12, rot_deg=(90, 0, 0))
    add_cyl(col, 0.10, 0.18, (-0.24, -0.38, 0.18), m_steel_mid, rot_deg=(90, 0, 0))
    add_cyl(col, 0.07, 0.06, (-0.24, -0.46, 0.18), m_plasma_thrust, rot_deg=(90, 0, 0))
    add_cyl(col, 0.10, 0.18, (0.24, -0.38, 0.18), m_steel_mid, rot_deg=(90, 0, 0))
    add_cyl(col, 0.07, 0.06, (0.24, -0.46, 0.18), m_plasma_thrust, rot_deg=(90, 0, 0))
    manifest["kinetic_drone_p1"] = render_to("kinetic_drone_p1")

    # 10. Kinetic Drone P2 (kinetic_drone_p2)
    clear_subject(col)
    add_box(col, (0.64, 0.76, 0.18), (0, 0, 0.18), m_ruby, bevel=0.04)
    add_cyl(col, 0.28, 0.18, (0, 0.30, 0.18), m_steel_light, vertices=3, rot_deg=(0, 0, 90))
    add_box(col, (0.36, 0.28, 0.10), (0, 0.06, 0.28), m_gold_core, bevel=0.02)
    add_cyl(col, 0.16, 0.10, (0, -0.06, 0.34), m_steel_dark, vertices=16)
    add_ico(col, 0.10, (0, -0.06, 0.40), m_ruby, subdivisions=1)
    add_cyl(col, 0.05, 0.28, (0, 0.46, 0.16), m_steel_dark, vertices=12, rot_deg=(90, 0, 0))
    add_cyl(col, 0.10, 0.18, (-0.24, -0.38, 0.18), m_steel_mid, rot_deg=(90, 0, 0))
    add_cyl(col, 0.07, 0.06, (-0.24, -0.46, 0.18), m_plasma_orange, rot_deg=(90, 0, 0))
    add_cyl(col, 0.10, 0.18, (0.24, -0.38, 0.18), m_steel_mid, rot_deg=(90, 0, 0))
    add_cyl(col, 0.07, 0.06, (0.24, -0.46, 0.18), m_plasma_orange, rot_deg=(90, 0, 0))
    manifest["kinetic_drone_p2"] = render_to("kinetic_drone_p2")

    # 11. Levitating Energy Core (energy_core)
    clear_subject(col)
    add_cyl(col, 0.30, 0.03, (0, 0, 0.02), m_steel_dark, vertices=16)
    add_ico(col, 0.28, (0, 0, 0.32), m_emerald_glow, subdivisions=2)
    add_ico(col, 0.14, (0, 0, 0.32), m_gold_core, subdivisions=1)
    add_cyl(col, 0.40, 0.04, (0, 0, 0.32), m_steel_light, vertices=24, rot_deg=(15, 25, 0))
    add_cyl(col, 0.38, 0.04, (0, 0, 0.32), m_cyan_glow, vertices=24, rot_deg=(-45, 10, 30))
    manifest["energy_core"] = render_to("energy_core")

    # 12. Turret Obstacle (turret_obstacle)
    clear_subject(col)
    add_cyl(col, 0.46, 0.22, (0, 0, 0.11), m_steel_dark, vertices=18)
    add_cyl(col, 0.40, 0.16, (0, 0, 0.28), m_steel_mid, vertices=18)
    add_cyl(col, 0.30, 0.22, (0, 0, 0.44), m_wall_top, vertices=16)
    add_cyl(col, 0.12, 0.08, (0, -0.28, 0.44), m_ruby, vertices=16, rot_deg=(90, 0, 0))
    add_cyl(col, 0.16, 0.04, (0, -0.26, 0.44), m_brass, vertices=16, rot_deg=(90, 0, 0))
    add_box(col, (0.08, 0.22, 0.12), (-0.32, -0.05, 0.44), m_steel_light, bevel=0.01)
    add_box(col, (0.08, 0.22, 0.12), (0.32, -0.05, 0.44), m_steel_light, bevel=0.01)
    manifest["turret_obstacle"] = render_to("turret_obstacle")


def render_space_tug(col: bpy.types.Collection, mats: dict[str, bpy.types.Material], manifest: dict[str, str]) -> None:
    """Renders 5 procedural sprites for Space Tug."""
    m_steel_dark = mats["steel_dark"]
    m_steel_mid = mats["steel_mid"]
    m_steel_light = mats["steel_light"]
    m_brass = mats["brass"]
    m_cyan_glow = mats["cyan_glow"]
    m_cobalt = mats["cobalt"]
    m_ruby = mats["ruby"]
    m_amber_glow = mats["amber_glow"]
    m_emerald_glow = mats["emerald_glow"]
    m_gold_core = mats["gold_core"]
    m_asteroid_rock = mats["asteroid_rock"]
    m_asteroid_ore = mats["asteroid_ore"]
    m_debris_metal = mats["debris_metal"]
    m_plasma_thrust = mats["plasma_thrust"]
    m_plasma_orange = mats["plasma_orange"]

    # 13. Space Tug P1 (space_tug_p1)
    clear_subject(col)
    add_box(col, (0.68, 0.82, 0.24), (0, 0, 0.20), m_steel_dark, bevel=0.04)
    add_box(col, (0.50, 0.54, 0.14), (0, -0.06, 0.36), m_cobalt, bevel=0.03)
    add_box(col, (0.32, 0.24, 0.08), (0, 0.12, 0.44), m_cyan_glow, bevel=0.02)
    add_box(col, (0.12, 0.30, 0.18), (-0.26, 0.42, 0.20), m_brass, bevel=0.02)
    add_box(col, (0.12, 0.30, 0.18), (0.26, 0.42, 0.20), m_brass, bevel=0.02)
    add_cyl(col, 0.10, 0.08, (0, 0.36, 0.20), m_cyan_glow, vertices=12, rot_deg=(90, 0, 0))
    add_cyl(col, 0.18, 0.20, (0, -0.46, 0.20), m_steel_light, vertices=16, rot_deg=(90, 0, 0))
    add_cyl(col, 0.12, 0.12, (0, -0.58, 0.20), m_plasma_thrust, vertices=12, rot_deg=(90, 0, 0))
    add_box(col, (0.10, 0.14, 0.12), (-0.40, 0.04, 0.20), m_steel_mid, bevel=0.01)
    add_box(col, (0.10, 0.14, 0.12), (0.40, 0.04, 0.20), m_steel_mid, bevel=0.01)
    manifest["space_tug_p1"] = render_to("space_tug_p1")

    # 14. Space Tug P2 (space_tug_p2)
    clear_subject(col)
    add_box(col, (0.68, 0.82, 0.24), (0, 0, 0.20), m_steel_dark, bevel=0.04)
    add_box(col, (0.50, 0.54, 0.14), (0, -0.06, 0.36), m_ruby, bevel=0.03)
    add_box(col, (0.32, 0.24, 0.08), (0, 0.12, 0.44), m_gold_core, bevel=0.02)
    add_box(col, (0.12, 0.30, 0.18), (-0.26, 0.42, 0.20), m_brass, bevel=0.02)
    add_box(col, (0.12, 0.30, 0.18), (0.26, 0.42, 0.20), m_brass, bevel=0.02)
    add_cyl(col, 0.10, 0.08, (0, 0.36, 0.20), m_amber_glow, vertices=12, rot_deg=(90, 0, 0))
    add_cyl(col, 0.18, 0.20, (0, -0.46, 0.20), m_steel_light, vertices=16, rot_deg=(90, 0, 0))
    add_cyl(col, 0.12, 0.12, (0, -0.58, 0.20), m_plasma_orange, vertices=12, rot_deg=(90, 0, 0))
    add_box(col, (0.10, 0.14, 0.12), (-0.40, 0.04, 0.20), m_steel_mid, bevel=0.01)
    add_box(col, (0.10, 0.14, 0.12), (0.40, 0.04, 0.20), m_steel_mid, bevel=0.01)
    manifest["space_tug_p2"] = render_to("space_tug_p2")

    # 15. Heavy Mineral Asteroid (heavy_asteroid)
    clear_subject(col)
    add_ico(col, 0.46, (0, 0, 0.42), m_asteroid_rock, subdivisions=2, scale=(1.05, 0.95, 0.90))
    add_ico(col, 0.28, (0.22, 0.16, 0.48), m_asteroid_rock, subdivisions=1, scale=(0.85, 1.1, 0.9))
    add_ico(col, 0.24, (-0.20, -0.18, 0.38), m_asteroid_rock, subdivisions=1, scale=(1.1, 0.8, 1.0))
    add_ico(col, 0.20, (-0.14, 0.24, 0.34), m_asteroid_rock, subdivisions=1)
    add_ico(col, 0.16, (0.12, -0.22, 0.52), m_asteroid_ore, subdivisions=1)
    add_ico(col, 0.14, (-0.26, 0.10, 0.50), m_gold_core, subdivisions=1)
    add_ico(col, 0.12, (0.24, 0.20, 0.32), m_cyan_glow, subdivisions=1)
    manifest["heavy_asteroid"] = render_to("heavy_asteroid")

    # 16. Orbital Space Debris (space_debris)
    clear_subject(col)
    add_box(col, (0.72, 0.18, 0.14), (0.02, 0, 0.24), m_debris_metal, bevel=0.02, rot_z_deg=32)
    add_box(col, (0.34, 0.48, 0.04), (-0.12, 0.08, 0.30), m_cobalt, bevel=0.01, rot_z_deg=-20)
    add_cyl(col, 0.12, 0.32, (0.16, -0.10, 0.26), m_brass, vertices=12, rot_deg=(40, 20, 50))
    add_ico(col, 0.08, (0.26, -0.18, 0.42), m_ruby, subdivisions=1)
    manifest["space_debris"] = render_to("space_debris")

    # 17. Orbital Warp Gate / Docking Bay (warp_gate)
    clear_subject(col)
    add_cyl(col, 0.48, 0.14, (0, 0, 0.10), m_steel_dark, vertices=8)
    add_cyl(col, 0.40, 0.16, (0, 0, 0.12), m_brass, vertices=16)
    add_cyl(col, 0.28, 0.08, (0, 0, 0.14), m_emerald_glow, vertices=24)
    add_ico(col, 0.16, (0, 0, 0.18), m_cyan_glow, subdivisions=2)
    for ang in (0, 90, 180, 270):
        rad = math.radians(ang)
        add_box(col, (0.10, 0.18, 0.22), (math.cos(rad) * 0.46, math.sin(rad) * 0.46, 0.18), m_steel_light, bevel=0.02, rot_z_deg=ang)
    manifest["warp_gate"] = render_to("warp_gate")


def render_stealth_command(col: bpy.types.Collection, mats: dict[str, bpy.types.Material], manifest: dict[str, str]) -> None:
    """Renders 5 procedural sprites for Stealth Command / Fog Tactics."""
    m_steel_dark = mats["steel_dark"]
    m_steel_mid = mats["steel_mid"]
    m_steel_light = mats["steel_light"]
    m_brass = mats["brass"]
    m_cyan_glow = mats["cyan_glow"]
    m_cobalt = mats["cobalt"]
    m_ruby = mats["ruby"]
    m_emerald_glow = mats["emerald_glow"]
    m_gold_core = mats["gold_core"]
    m_radar_dish = mats["radar_dish"]
    m_depot_roof = mats["depot_roof"]

    # 18. Cyan Mineral Resource Node (mineral_node_cyan)
    clear_subject(col)
    add_ico(col, 0.42, (0, 0, 0.12), m_steel_dark, subdivisions=1, scale=(1.1, 1.0, 0.4))
    add_cyl(col, 0.16, 0.52, (-0.08, -0.04, 0.34), m_cyan_glow, vertices=6, rot_deg=(8, -12, 25))
    add_cyl(col, 0.13, 0.42, (0.14, 0.10, 0.28), m_cobalt, vertices=5, rot_deg=(-10, 14, 50))
    add_cyl(col, 0.11, 0.32, (0.06, -0.18, 0.22), m_cyan_glow, vertices=6, rot_deg=(15, 6, -15))
    add_cyl(col, 0.09, 0.24, (-0.22, 0.12, 0.18), m_cobalt, vertices=5, rot_deg=(-5, -18, 80))
    manifest["mineral_node_cyan"] = render_to("mineral_node_cyan")

    # 19. Gold Mineral Resource Node (mineral_node_gold)
    clear_subject(col)
    add_ico(col, 0.42, (0, 0, 0.12), m_steel_dark, subdivisions=1, scale=(1.1, 1.0, 0.4))
    add_cyl(col, 0.17, 0.54, (0.06, -0.02, 0.35), m_gold_core, vertices=6, rot_deg=(-6, 10, -30))
    add_cyl(col, 0.14, 0.44, (-0.14, 0.12, 0.30), m_brass, vertices=5, rot_deg=(12, -8, 40))
    add_cyl(col, 0.12, 0.34, (-0.04, -0.16, 0.24), m_gold_core, vertices=6, rot_deg=(-12, -6, 15))
    add_cyl(col, 0.10, 0.26, (0.24, 0.08, 0.20), m_brass, vertices=5, rot_deg=(8, 14, 75))
    manifest["mineral_node_gold"] = render_to("mineral_node_gold")

    # 20. Radar Beacon / Recon Mast (radar_beacon)
    clear_subject(col)
    add_cyl(col, 0.40, 0.14, (0, 0, 0.07), m_steel_dark, vertices=6)
    add_cyl(col, 0.12, 0.48, (0, 0, 0.36), m_steel_mid, vertices=12)
    add_box(col, (0.28, 0.28, 0.16), (0, 0, 0.36), m_steel_light, bevel=0.02)
    add_cyl(col, 0.28, 0.06, (0, 0.04, 0.64), m_radar_dish, vertices=16, rot_deg=(35, 0, 0))
    add_cyl(col, 0.04, 0.18, (0, -0.06, 0.70), m_brass, vertices=8, rot_deg=(35, 0, 0))
    add_ico(col, 0.07, (0, -0.12, 0.76), m_cyan_glow, subdivisions=1)
    add_ico(col, 0.06, (0.16, 0, 0.46), m_emerald_glow, subdivisions=1)
    manifest["radar_beacon"] = render_to("radar_beacon")

    # 21. Sentry Patrol Walker (sentry_patrol)
    clear_subject(col)
    add_box(col, (0.54, 0.54, 0.22), (0, 0, 0.26), m_steel_dark, bevel=0.03)
    add_box(col, (0.42, 0.46, 0.14), (0, 0.02, 0.42), m_steel_mid, bevel=0.02)
    add_box(col, (0.34, 0.08, 0.10), (0, -0.22, 0.42), m_ruby, bevel=0.01)
    add_cyl(col, 0.02, 0.28, (0.16, 0.16, 0.60), m_steel_light, vertices=6)
    for sx in (-0.30, 0.30):
        for sy in (-0.30, 0.30):
            add_box(col, (0.12, 0.12, 0.22), (sx, sy, 0.11), m_steel_light, bevel=0.015)
    manifest["sentry_patrol"] = render_to("sentry_patrol")

    # 22. Planetary Base Depot / Command Fortress (base_depot)
    clear_subject(col)
    add_box(col, (0.94, 0.94, 0.28), (0, 0, 0.12), m_steel_dark, bevel=0.04)
    add_box(col, (0.74, 0.74, 0.20), (0, 0, 0.32), m_depot_roof, bevel=0.03)
    add_box(col, (0.46, 0.24, 0.14), (0, -0.36, 0.28), m_brass, bevel=0.02)
    add_box(col, (0.38, 0.16, 0.06), (0, -0.36, 0.33), m_gold_core, bevel=0.01)
    add_box(col, (0.28, 0.28, 0.22), (0.18, 0.18, 0.48), m_steel_mid, bevel=0.02)
    add_ico(col, 0.16, (0.18, 0.18, 0.65), m_cyan_glow, subdivisions=2)
    add_cyl(col, 0.18, 0.02, (-0.18, 0.16, 0.43), m_emerald_glow, vertices=16)
    manifest["base_depot"] = render_to("base_depot")


def build_all() -> dict[str, str]:
    col = reset_studio(res=128)
    manifest: dict[str, str] = {}
    mats = create_materials()

    render_existing_flag = ("--all" in sys.argv) or ("--existing-only" in sys.argv)
    if not render_existing_flag:
        for ex_k in ("tile_floor_foundry", "tile_floor_arena", "tile_wall_foundry", "patrol_drone", "c_parcel_amber"):
            if not (OUT_DIR / f"{ex_k}.png").exists():
                render_existing_flag = True
                break

    if render_existing_flag:
        print("Rendering Workshop and Couriers legacy sprites...")
        render_workshop_and_couriers(col, mats, manifest)

    render_new = ("--all" in sys.argv) or ("--new-only" in sys.argv) or not ("--existing-only" in sys.argv)
    if render_new:
        print("Rendering Blast Arena sprites (7)...")
        render_blast_arena(col, mats, manifest)
        print("Rendering LiDAR Arena sprites (5)...")
        render_lidar_arena(col, mats, manifest)
        print("Rendering Space Tug sprites (5)...")
        render_space_tug(col, mats, manifest)
        print("Rendering Stealth Command sprites (5)...")
        render_stealth_command(col, mats, manifest)

    manifest_file = OUT_DIR / "manifest.json"
    existing_manifest: dict[str, str] = {}
    if manifest_file.exists():
        try:
            existing_manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        except Exception:
            existing_manifest = {}

    existing_manifest.update(manifest)
    manifest_file.write_text(json.dumps(existing_manifest, indent=2), encoding="utf-8")
    print(f"UPDATED MANIFEST WITH {len(existing_manifest)} TOTAL SPRITES ({len(manifest)} NEW/RENDERED) TO {manifest_file}")
    return existing_manifest


if __name__ == "__main__":
    build_all()
