"""Headless Blender 4.2 LTS Studio-Craft PBR 3D .glb Asset Exporter for Crucibles v2.2.

Run via:
  "F:\\program files\\blender\\blender.exe" --background --python art_pipeline/export_blender_glb.py

Exports 12 stylized, multi-part, smooth-beveled PBR .glb models into
``web/public/assets/models/`` for Three.js GLTFLoader AND Godot 4 Forward+ clients:
  1. sumo_mech_p1.glb       (Cyan Samurai-Sumo Heavy Mech)
  2. sumo_mech_p2.glb       (Crimson Samurai-Sumo Heavy Mech)
  3. rocket_car_p1.glb      (Cyan Nitro Battle-Car with rims, canopy, spoiler, headlights)
  4. rocket_car_p2.glb      (Crimson Nitro Battle-Car)
  5. energy_sphere.glb      (Armored Golden-Seam Plasma Soccer Sphere)
  6. rescue_drone.glb       (Ducted-Fan Co-op Heavy-Lift Quadrotor)
  7. reactor_core.glb       (Glass-Caged Swirling Amber Plasma Core)
  8. voxel_builder_p1.glb   (Sky-Island Architect Bot with hard-hat & holo-wrench)
  9. voxel_knight_p2.glb    (Sky-Island Guardian Knight with energy shield & sword)
 10. gold_payload_cart.glb  (Riveted Brass Hover-Cart loaded with Gold Crystals)
 11. sky_slime.glb          (Glossy Amethyst Crystal Sky-Slime)
 12. crystal_beacon.glb     (Floating Obelisk & Concentric Halo Beacon)
"""

from __future__ import annotations

import math
from pathlib import Path
import bmesh
import bpy

OUT_DIR = Path(__file__).resolve().parent.parent / "web" / "public" / "assets" / "models"
GODOT_MODELS_DIR = Path(__file__).resolve().parent.parent / "godot_project" / "assets" / "models"


def clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def make_mat(
    name: str,
    color: tuple[float, float, float],
    metallic: float = 0.45,
    roughness: float = 0.28,
    emission: tuple[float, float, float] | None = None,
    emission_strength: float = 0.0,
    coat: float = 0.0,
    alpha: float = 1.0,
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    if "Coat Weight" in bsdf.inputs and coat > 0.0:
        bsdf.inputs["Coat Weight"].default_value = coat
        bsdf.inputs["Coat Roughness"].default_value = 0.08
    if alpha < 0.999 and "Alpha" in bsdf.inputs:
        bsdf.inputs["Alpha"].default_value = alpha
        mat.blend_method = "BLEND" if hasattr(mat, "blend_method") else "OPAQUE"
    if emission is not None and emission_strength > 0.0:
        bsdf.inputs["Emission Color"].default_value = (*emission, 1.0)
        bsdf.inputs["Emission Strength"].default_value = emission_strength
    return mat


def shade_smooth_clean(obj: bpy.types.Object) -> bpy.types.Object:
    for poly in obj.data.polygons:
        poly.use_smooth = True
    return obj


def add_bevel(obj: bpy.types.Object, width: float = 0.03, segments: int = 2) -> bpy.types.Object:
    if width <= 0:
        return obj
    mod = obj.modifiers.new("Bevel", "BEVEL")
    mod.width = width
    mod.segments = segments
    mod.limit_method = "ANGLE"
    mod.angle_limit = math.radians(32.0)
    return obj


def box(
    size: tuple[float, float, float],
    loc: tuple[float, float, float],
    mat: bpy.types.Material,
    rot: tuple[float, float, float] = (0.0, 0.0, 0.0),
    bevel: float = 0.035,
) -> bpy.types.Object:
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc)
    o = bpy.context.active_object
    o.scale = size
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    o.rotation_euler = tuple(math.radians(a) for a in rot)
    add_bevel(o, bevel, 2)
    o.data.materials.append(mat)
    return shade_smooth_clean(o)


def cyl(
    r: float,
    d: float,
    loc: tuple[float, float, float],
    mat: bpy.types.Material,
    v: int = 24,
    rot: tuple[float, float, float] = (0.0, 0.0, 0.0),
    bevel: float = 0.02,
) -> bpy.types.Object:
    bpy.ops.mesh.primitive_cylinder_add(vertices=v, radius=r, depth=d, location=loc)
    o = bpy.context.active_object
    o.rotation_euler = tuple(math.radians(a) for a in rot)
    add_bevel(o, bevel, 2)
    o.data.materials.append(mat)
    return shade_smooth_clean(o)


def cone(
    r1: float,
    r2: float,
    d: float,
    loc: tuple[float, float, float],
    mat: bpy.types.Material,
    v: int = 20,
    rot: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> bpy.types.Object:
    bpy.ops.mesh.primitive_cone_add(vertices=v, radius1=r1, radius2=r2, depth=d, location=loc)
    o = bpy.context.active_object
    o.rotation_euler = tuple(math.radians(a) for a in rot)
    o.data.materials.append(mat)
    return shade_smooth_clean(o)


def sph(
    r: float,
    loc: tuple[float, float, float],
    mat: bpy.types.Material,
    sub: int = 3,
    scale: tuple[float, float, float] = (1.0, 1.0, 1.0),
    rot: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> bpy.types.Object:
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=sub, radius=r, location=loc)
    o = bpy.context.active_object
    o.scale = scale
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    o.rotation_euler = tuple(math.radians(a) for a in rot)
    o.data.materials.append(mat)
    return shade_smooth_clean(o)


def torus(
    maj_r: float,
    min_r: float,
    loc: tuple[float, float, float],
    mat: bpy.types.Material,
    rot: tuple[float, float, float] = (0.0, 0.0, 0.0),
    maj_seg: int = 28,
    min_seg: int = 12,
) -> bpy.types.Object:
    bpy.ops.mesh.primitive_torus_add(
        major_radius=maj_r,
        minor_radius=min_r,
        major_segments=maj_seg,
        minor_segments=min_seg,
        location=loc,
    )
    o = bpy.context.active_object
    o.rotation_euler = tuple(math.radians(a) for a in rot)
    o.data.materials.append(mat)
    return shade_smooth_clean(o)


def export_glb(name: str, also_godot: bool = True) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"{name}.glb"
    bpy.ops.export_scene.gltf(
        filepath=str(out),
        export_format="GLB",
        export_yup=True,
        export_apply=True,
        export_materials="EXPORT",
    )
    size = out.stat().st_size
    print(f"[Studio GLB] Exported {out.name} ({size:,} bytes)")
    if also_godot:
        GODOT_MODELS_DIR.mkdir(parents=True, exist_ok=True)
        (GODOT_MODELS_DIR / f"{name}.glb").write_bytes(out.read_bytes())


# =============================================================================
# 1 & 2. Articulated Samurai-Sumo Heavy Mech
# =============================================================================
def build_sumo_mech(primary_col, accent_col, glow_col) -> None:
    m_armor = make_mat("MechArmor", primary_col, metallic=0.72, roughness=0.22, coat=0.6)
    m_trim = make_mat("MechTrim", accent_col, metallic=0.88, roughness=0.20, coat=0.4)
    m_dark = make_mat("MechFrame", (0.14, 0.18, 0.25), metallic=0.78, roughness=0.34)
    m_steel = make_mat("MechSteel", (0.58, 0.66, 0.76), metallic=0.90, roughness=0.22)
    m_glow = make_mat("MechGlow", glow_col, metallic=0.15, roughness=0.12, emission=glow_col, emission_strength=3.4)

    # Wide armored stomp feet + ankle pistons + knee pauldrons
    for side in (-1, 1):
        x = side * 0.30
        box((0.34, 0.48, 0.14), (x, 0.05, 0.07), m_dark, bevel=0.04)
        box((0.28, 0.18, 0.10), (x, 0.24, 0.08), m_trim, bevel=0.025)
        cyl(0.11, 0.34, (x, -0.02, 0.28), m_steel, v=16, bevel=0.015)
        box((0.30, 0.34, 0.28), (x, 0.02, 0.34), m_armor, bevel=0.045)
        box((0.22, 0.10, 0.16), (x, 0.19, 0.38), m_trim, bevel=0.02)

    # Pelvis & Sumo Mawashi gold belt
    box((0.86, 0.64, 0.24), (0, 0, 0.54), m_dark, bevel=0.05)
    torus(0.46, 0.07, (0, 0, 0.56), m_trim, maj_seg=24, min_seg=10)
    box((0.26, 0.14, 0.20), (0, 0.36, 0.56), m_trim, bevel=0.03)
    cyl(0.08, 0.06, (0, 0.42, 0.56), m_glow, v=16, rot=(90, 0, 0), bevel=0.01)

    # Heavy beveled sumo chest carapace + shoulder yoke
    cone(0.56, 0.66, 0.56, (0, 0, 0.88), m_armor, v=8)
    box((0.92, 0.68, 0.42), (0, 0.02, 0.90), m_armor, bevel=0.07)
    box((0.62, 0.14, 0.30), (0, 0.36, 0.92), m_dark, bevel=0.03)
    # Glowing Arc Reactor chest core
    torus(0.16, 0.035, (0, 0.41, 0.92), m_trim, rot=(90, 0, 0))
    sph(0.12, (0, 0.41, 0.92), m_glow, sub=2)

    # Massive curved shoulder pauldrons + heavy gauntlets
    for side in (-1, 1):
        sx = side * 0.64
        sph(0.32, (sx, 0, 1.02), m_armor, sub=3, scale=(1.05, 0.95, 0.88))
        torus(0.28, 0.04, (sx, 0, 0.96), m_trim, rot=(0, side * 24, 0))
        box((0.18, 0.08, 0.08), (sx, 0.27, 1.02), m_glow, bevel=0.015)
        # Upper & lower arms
        cyl(0.13, 0.32, (side * 0.72, 0.04, 0.74), m_dark, v=16, rot=(0, side * -12, 0))
        box((0.30, 0.34, 0.32), (side * 0.74, 0.16, 0.54), m_armor, bevel=0.055)
        box((0.26, 0.10, 0.16), (side * 0.74, 0.32, 0.54), m_steel, bevel=0.02)

    # Kabuto Helmet + Panoramic Glowing Visor + V-Crest Horns
    sph(0.29, (0, 0.02, 1.32), m_dark, sub=3, scale=(1.05, 1.0, 0.85))
    cone(0.36, 0.18, 0.22, (0, 0.0, 1.44), m_armor, v=8)
    box((0.38, 0.14, 0.12), (0, 0.24, 1.32), m_glow, bevel=0.025)
    # Samurai gold V-crest
    box((0.32, 0.05, 0.07), (-0.16, 0.26, 1.52), m_trim, rot=(0, -32, 12), bevel=0.015)
    box((0.32, 0.05, 0.07), (0.16, 0.26, 1.52), m_trim, rot=(0, 32, -12), bevel=0.015)

    # Twin Back Jet-Thruster Pods
    for side in (-1, 1):
        cyl(0.17, 0.42, (side * 0.24, -0.44, 0.94), m_dark, v=20, rot=(78, 0, 0))
        torus(0.16, 0.03, (side * 0.24, -0.62, 0.88), m_steel, rot=(78, 0, 0))
        cone(0.13, 0.04, 0.16, (side * 0.24, -0.68, 0.86), m_glow, v=16, rot=(-102, 0, 0))


# =============================================================================
# 3 & 4. Sleek Nitro Rocket Battle-Car (front along +X)
# =============================================================================
def build_rocket_car(primary_col, accent_col, glow_col) -> None:
    m_body = make_mat("CarBody", primary_col, metallic=0.78, roughness=0.16, coat=0.85)
    m_trim = make_mat("CarTrim", accent_col, metallic=0.85, roughness=0.22)
    m_carbon = make_mat("CarCarbon", (0.11, 0.13, 0.18), metallic=0.55, roughness=0.36)
    m_glass = make_mat("CarGlass", (0.10, 0.18, 0.30), metallic=0.35, roughness=0.06, coat=1.0)
    m_tire = make_mat("Tire", (0.07, 0.08, 0.10), metallic=0.05, roughness=0.78)
    m_rim = make_mat("Rim", (0.78, 0.84, 0.92), metallic=0.95, roughness=0.18)
    m_glow = make_mat("BoostGlow", glow_col, metallic=0.10, roughness=0.10, emission=glow_col, emission_strength=3.6)
    m_head = make_mat("Headlight", (1.0, 0.96, 0.84), metallic=0.10, roughness=0.10, emission=(1.0, 0.95, 0.80), emission_strength=3.5)

    # Lower carbon chassis skirt + underglow bar
    box((1.72, 0.92, 0.14), (0.02, 0, 0.19), m_carbon, bevel=0.03)
    box((1.50, 0.96, 0.04), (0.02, 0, 0.13), m_glow, bevel=0.01)

    # Sculpted wedge main hull + sloped nose cone
    box((1.36, 0.84, 0.28), (-0.10, 0, 0.36), m_body, bevel=0.06)
    box((0.58, 0.72, 0.22), (0.64, 0, 0.30), m_body, rot=(0, 14, 0), bevel=0.055)
    # Racing stripe down hood
    box((0.95, 0.16, 0.04), (0.36, 0, 0.49), m_trim, rot=(0, 7, 0), bevel=0.01)
    # Front splitter + glowing LED headlights
    box((0.20, 0.88, 0.08), (0.90, 0, 0.18), m_carbon, bevel=0.02)
    for sy in (-0.28, 0.28):
        box((0.12, 0.20, 0.09), (0.86, sy, 0.31), m_head, bevel=0.02)
        # Sculpted side air intakes
        box((0.68, 0.14, 0.22), (-0.08, sy * 1.65, 0.34), m_body, bevel=0.04)
        box((0.10, 0.10, 0.14), (0.24, sy * 1.68, 0.34), m_carbon, bevel=0.015)

    # Smoked glass teardrop cockpit canopy + rollbar
    sph(0.42, (-0.10, 0, 0.56), m_glass, sub=3, scale=(1.35, 0.82, 0.62))
    torus(0.32, 0.035, (-0.30, 0, 0.60), m_trim, rot=(0, 78, 0))

    # High twin-strut rear racing wing
    for sy in (-0.34, 0.34):
        box((0.14, 0.05, 0.36), (-0.68, sy, 0.62), m_carbon, rot=(0, -18, 0), bevel=0.01)
        box((0.28, 0.04, 0.20), (-0.76, sy * 1.48, 0.78), m_trim, bevel=0.01)
    box((0.26, 1.04, 0.07), (-0.76, 0, 0.79), m_body, rot=(0, -12, 0), bevel=0.02)

    # 4 Detailed Alloy Wheels (rubber torus + metallic hub + glow rim ring)
    for wx in (-0.54, 0.54):
        for sy in (-1, 1):
            wy = sy * 0.52
            torus(0.18, 0.095, (wx, wy, 0.25), m_tire, rot=(90, 0, 0), maj_seg=24, min_seg=12)
            cyl(0.16, 0.14, (wx, wy, 0.25), m_rim, v=16, rot=(90, 0, 0), bevel=0.015)
            torus(0.15, 0.022, (wx, wy + sy * 0.075, 0.25), m_glow, rot=(90, 0, 0))

    # Twin Rear Rocket Exhaust Turbines
    for sy in (-0.22, 0.22):
        cyl(0.13, 0.30, (-0.84, sy, 0.34), m_carbon, v=20, rot=(0, 90, 0), bevel=0.02)
        torus(0.13, 0.025, (-0.98, sy, 0.34), m_rim, rot=(0, 90, 0))
        cone(0.10, 0.02, 0.20, (-1.04, sy, 0.34), m_glow, v=16, rot=(0, -90, 0))


# =============================================================================
# 5. Armored Cyber-Soccer Energy Sphere
# =============================================================================
def build_energy_sphere() -> None:
    m_shell = make_mat("BallShell", (0.86, 0.92, 0.98), metallic=0.82, roughness=0.16, coat=0.7)
    m_dark = make_mat("BallFrame", (0.14, 0.18, 0.26), metallic=0.78, roughness=0.32)
    m_gold = make_mat("BallGold", (1.0, 0.78, 0.18), metallic=0.25, roughness=0.12, emission=(1.0, 0.72, 0.12), emission_strength=3.2)
    m_cyan = make_mat("BallCyan", (0.18, 0.92, 1.0), metallic=0.15, roughness=0.12, emission=(0.18, 0.92, 1.0), emission_strength=2.8)

    sph(0.76, (0, 0, 0), m_shell, sub=3)
    sph(0.68, (0, 0, 0), m_gold, sub=2)
    # Three interlocking armored gyro bands + glowing energy seams
    for rot in ((0, 0, 0), (90, 0, 0), (0, 90, 0)):
        torus(0.77, 0.065, (0, 0, 0), m_dark, rot=rot, maj_seg=32, min_seg=10)
        torus(0.80, 0.028, (0, 0, 0), m_gold, rot=rot, maj_seg=32, min_seg=8)
    # 6 Pole cyan pulse nodes
    for p in ((0.79, 0, 0), (-0.79, 0, 0), (0, 0.79, 0), (0, -0.79, 0), (0, 0, 0.79), (0, 0, -0.79)):
        sph(0.11, p, m_cyan, sub=2)


# =============================================================================
# 6. Ducted-Fan Heavy-Lift Rescue Drone
# =============================================================================
def build_rescue_drone() -> None:
    m_hull = make_mat("DroneHull", (0.16, 0.82, 0.96), metallic=0.68, roughness=0.20, coat=0.7)
    m_frame = make_mat("DroneFrame", (0.14, 0.18, 0.24), metallic=0.80, roughness=0.30)
    m_gold = make_mat("DroneGold", (0.96, 0.74, 0.18), metallic=0.85, roughness=0.22)
    m_glass = make_mat("DroneEye", (0.06, 0.14, 0.24), metallic=0.40, roughness=0.05, coat=1.0)
    m_rotor = make_mat("RotorGlow", (0.28, 1.0, 0.76), metallic=0.10, roughness=0.15, emission=(0.24, 1.0, 0.72), emission_strength=2.8)
    m_winch = make_mat("WinchGlow", (1.0, 0.82, 0.22), metallic=0.20, roughness=0.15, emission=(1.0, 0.78, 0.18), emission_strength=3.0)

    # Central sculpted fuselage + optical sensor dome + underbelly winch ring
    sph(0.42, (0, 0, 0.08), m_hull, sub=3, scale=(1.15, 0.95, 0.62))
    box((0.60, 0.44, 0.16), (0, 0, 0.02), m_frame, bevel=0.04)
    sph(0.18, (0, 0.34, 0.08), m_glass, sub=2)
    torus(0.24, 0.045, (0, 0, -0.14), m_gold)
    cyl(0.14, 0.08, (0, 0, -0.18), m_winch, v=16, bevel=0.01)

    # 4 Outrigger arms + circular ducted fan shrouds + glowing rotor discs
    for sx in (-1, 1):
        for sy in (-1, 1):
            rx, ry = sx * 0.62, sy * 0.62
            ang = 45 if sx * sy > 0 else -45
            box((0.72, 0.11, 0.09), (rx * 0.48, ry * 0.48, 0.06), m_frame, rot=(0, 0, ang), bevel=0.02)
            torus(0.32, 0.055, (rx, ry, 0.10), m_hull, maj_seg=24, min_seg=10)
            torus(0.32, 0.022, (rx, ry, 0.15), m_gold, maj_seg=24, min_seg=8)
            cyl(0.27, 0.03, (rx, ry, 0.10), m_rotor, v=20, bevel=0.005)
            cyl(0.08, 0.12, (rx, ry, 0.12), m_frame, v=12, bevel=0.01)


# =============================================================================
# 7. Containment Reactor Core Pod
# =============================================================================
def build_reactor_core() -> None:
    m_cage = make_mat("ReactorCage", (0.28, 0.34, 0.44), metallic=0.86, roughness=0.24)
    m_gold = make_mat("ReactorHazard", (0.95, 0.72, 0.14), metallic=0.75, roughness=0.25)
    m_core = make_mat("PlasmaCore", (1.0, 0.62, 0.10), metallic=0.10, roughness=0.08, emission=(1.0, 0.56, 0.08), emission_strength=4.2)
    m_ring = make_mat("PlasmaRing", (0.22, 0.92, 1.0), metallic=0.20, roughness=0.12, emission=(0.20, 0.90, 1.0), emission_strength=3.0)

    # Top & bottom octagonal titanium endcaps
    cyl(0.56, 0.18, (0, 0, 0.09), m_cage, v=8, bevel=0.025)
    cyl(0.56, 0.18, (0, 0, 0.85), m_cage, v=8, bevel=0.025)
    torus(0.54, 0.04, (0, 0, 0.19), m_gold, maj_seg=24, min_seg=10)
    torus(0.54, 0.04, (0, 0, 0.75), m_gold, maj_seg=24, min_seg=10)
    # Floating inner energy crystal & containment coils
    sph(0.32, (0, 0, 0.47), m_core, sub=2, scale=(0.88, 0.88, 1.25))
    torus(0.40, 0.03, (0, 0, 0.47), m_ring, rot=(22, 18, 0))
    torus(0.40, 0.03, (0, 0, 0.47), m_ring, rot=(-22, -18, 0))
    # 4 vertical armored struts + top lifting hook
    for ang in (45, 135, 225, 315):
        rad = math.radians(ang)
        cyl(0.065, 0.78, (0.48 * math.cos(rad), 0.48 * math.sin(rad), 0.47), m_cage, v=12, bevel=0.01)
    torus(0.18, 0.045, (0, 0, 1.02), m_gold, rot=(90, 0, 0))


# =============================================================================
# 8. Voxel Architect Bot (P1 for voxel_bridge_3d)
# =============================================================================
def build_voxel_builder() -> None:
    m_suit = make_mat("BuilderSuit", (0.12, 0.76, 0.95), metallic=0.55, roughness=0.24, coat=0.6)
    m_hat = make_mat("HardHat", (0.98, 0.76, 0.12), metallic=0.30, roughness=0.22, coat=0.7)
    m_dark = make_mat("Boots", (0.14, 0.18, 0.25), metallic=0.65, roughness=0.35)
    m_glow = make_mat("HoloGlow", (0.25, 0.98, 1.0), metallic=0.10, roughness=0.10, emission=(0.22, 0.96, 1.0), emission_strength=3.5)

    for sx in (-0.18, 0.18):
        box((0.20, 0.24, 0.26), (sx, 0, 0.13), m_dark, bevel=0.03)
    box((0.54, 0.40, 0.48), (0, 0, 0.50), m_suit, bevel=0.055)
    box((0.36, 0.22, 0.36), (0, -0.26, 0.52), m_dark, bevel=0.03)  # blueprint backpack
    box((0.42, 0.40, 0.36), (0, 0, 0.92), m_dark, bevel=0.05)
    box((0.32, 0.08, 0.12), (0, 0.19, 0.92), m_glow, bevel=0.015)  # visor
    # Yellow hard-hat + headlamp
    sph(0.28, (0, 0, 1.08), m_hat, sub=3, scale=(1.05, 1.1, 0.72))
    box((0.46, 0.18, 0.05), (0, 0.22, 1.05), m_hat, bevel=0.01)
    cyl(0.06, 0.06, (0, 0.26, 1.14), m_glow, v=14, rot=(90, 0, 0))
    # Glowing hologram hammer/wrench in right hand
    cyl(0.045, 0.55, (0.38, 0.14, 0.56), m_dark, v=12, rot=(65, 0, 0))
    box((0.22, 0.12, 0.12), (0.38, 0.38, 0.68), m_glow, bevel=0.02)


# =============================================================================
# 9. Voxel Sky-Guardian Knight (P2 for voxel_bridge_3d)
# =============================================================================
def build_voxel_knight() -> None:
    m_armor = make_mat("KnightArmor", (0.94, 0.24, 0.42), metallic=0.72, roughness=0.20, coat=0.6)
    m_gold = make_mat("KnightGold", (0.98, 0.78, 0.20), metallic=0.88, roughness=0.20)
    m_dark = make_mat("KnightDark", (0.16, 0.18, 0.24), metallic=0.70, roughness=0.35)
    m_glow = make_mat("ShieldGlow", (0.28, 0.96, 1.0), metallic=0.15, roughness=0.12, emission=(0.25, 0.95, 1.0), emission_strength=3.2)

    for sx in (-0.18, 0.18):
        box((0.20, 0.24, 0.26), (sx, 0, 0.13), m_dark, bevel=0.03)
    box((0.56, 0.42, 0.50), (0, 0, 0.51), m_armor, bevel=0.06)
    box((0.44, 0.42, 0.38), (0, 0, 0.94), m_armor, bevel=0.05)
    box((0.30, 0.08, 0.08), (0, 0.20, 0.95), m_gold, bevel=0.01)
    # Plume crest
    box((0.10, 0.46, 0.20), (0, -0.02, 1.22), m_gold, bevel=0.03)
    # Energy Kite Shield (left) & Golden Broadsword (right)
    box((0.10, 0.46, 0.56), (-0.40, 0.14, 0.56), m_glow, rot=(0, 0, -16), bevel=0.025)
    box((0.12, 0.52, 0.10), (0.38, 0.34, 0.54), m_gold, rot=(0, 0, 12), bevel=0.02)
    box((0.06, 0.68, 0.14), (0.38, 0.62, 0.66), m_gold, rot=(25, 0, 0), bevel=0.015)


# =============================================================================
# 10. Gold Crystal Payload Hover-Cart
# =============================================================================
def build_gold_payload_cart() -> None:
    m_iron = make_mat("CartIron", (0.22, 0.26, 0.34), metallic=0.82, roughness=0.30)
    m_brass = make_mat("CartBrass", (0.90, 0.68, 0.22), metallic=0.88, roughness=0.22)
    m_gem = make_mat("CartGem", (1.0, 0.80, 0.14), metallic=0.30, roughness=0.10, emission=(1.0, 0.72, 0.10), emission_strength=3.4)
    m_hover = make_mat("HoverGlow", (0.18, 0.92, 1.0), metallic=0.10, roughness=0.10, emission=(0.18, 0.92, 1.0), emission_strength=3.2)

    box((1.24, 0.92, 0.46), (0, 0, 0.46), m_iron, bevel=0.05)
    box((1.30, 0.98, 0.10), (0, 0, 0.68), m_brass, bevel=0.02)
    box((1.10, 0.78, 0.10), (0, 0, 0.20), m_brass, bevel=0.02)
    # 4 hover emitter pads
    for sx in (-0.42, 0.42):
        for sy in (-0.34, 0.34):
            cyl(0.14, 0.08, (sx, sy, 0.12), m_hover, v=16, bevel=0.01)
    # Glowing gold crystal mound inside cart
    for loc, sc, rot in [
        ((0.0, 0.0, 0.82), (0.26, 0.26, 0.42), (10, -12, 15)),
        ((-0.26, 0.12, 0.76), (0.20, 0.20, 0.34), (-14, 18, 40)),
        ((0.26, -0.10, 0.78), (0.22, 0.22, 0.36), (16, 14, -30)),
        ((0.06, 0.20, 0.72), (0.16, 0.16, 0.26), (-18, -10, 65)),
    ]:
        sph(1.0, loc, m_gem, sub=1, scale=sc, rot=rot)


# =============================================================================
# 11. Amethyst Crystal Sky-Slime
# =============================================================================
def build_sky_slime() -> None:
    m_slime = make_mat("SlimeBody", (0.68, 0.24, 0.98), metallic=0.15, roughness=0.12, coat=0.95, emission=(0.45, 0.12, 0.80), emission_strength=0.9)
    m_eye = make_mat("SlimeEye", (0.04, 0.05, 0.08), metallic=0.2, roughness=0.08)
    m_glint = make_mat("SlimeGlint", (1.0, 0.96, 0.55), metallic=0.1, roughness=0.1, emission=(1.0, 0.92, 0.40), emission_strength=3.6)

    sph(0.56, (0, 0, 0.42), m_slime, sub=3, scale=(1.12, 1.12, 0.82))
    for sx in (-0.20, 0.20):
        sph(0.09, (sx, 0.52, 0.48), m_eye, sub=2)
        sph(0.035, (sx + 0.03, 0.59, 0.52), m_glint, sub=1)
    # Dorsal glowing crystal horns
    for loc, rot in [((0, -0.08, 0.88), (-15, 0, 0)), ((-0.22, -0.18, 0.78), (-22, -25, 0)), ((0.22, -0.18, 0.78), (-22, 25, 0))]:
        cone(0.11, 0.01, 0.28, loc, m_glint, v=6, rot=rot)


# =============================================================================
# 12. Floating Sky-Island Crystal Beacon
# =============================================================================
def build_crystal_beacon() -> None:
    m_stone = make_mat("BeaconStone", (0.30, 0.36, 0.46), metallic=0.45, roughness=0.45)
    m_gold = make_mat("BeaconGold", (0.98, 0.78, 0.20), metallic=0.88, roughness=0.18)
    m_prism = make_mat("BeaconPrism", (1.0, 0.82, 0.22), metallic=0.20, roughness=0.08, emission=(1.0, 0.76, 0.16), emission_strength=3.8)
    m_halo = make_mat("BeaconHalo", (0.20, 0.96, 0.82), metallic=0.15, roughness=0.10, emission=(0.18, 0.95, 0.78), emission_strength=3.0)

    cyl(0.86, 0.26, (0, 0, 0.13), m_stone, v=6, bevel=0.03)
    cyl(0.62, 0.22, (0, 0, 0.36), m_gold, v=6, bevel=0.02)
    # Levitating crystal obelisk
    cone(0.36, 0.02, 0.88, (0, 0, 1.56), m_prism, v=6)
    cone(0.36, 0.02, 0.52, (0, 0, 0.86), m_prism, v=6, rot=(180, 0, 0))
    torus(0.64, 0.045, (0, 0, 1.25), m_halo, rot=(20, 0, 0))
    torus(0.52, 0.035, (0, 0, 1.25), m_gold, rot=(-25, 35, 0))


def main() -> None:
    models = [
        ("sumo_mech_p1", lambda: build_sumo_mech((0.08, 0.76, 0.95), (0.96, 0.76, 0.20), (0.20, 0.96, 1.0))),
        ("sumo_mech_p2", lambda: build_sumo_mech((0.95, 0.20, 0.38), (0.96, 0.76, 0.20), (1.0, 0.34, 0.52))),
        ("rocket_car_p1", lambda: build_rocket_car((0.08, 0.76, 0.98), (0.96, 0.82, 0.24), (0.18, 0.96, 1.0))),
        ("rocket_car_p2", lambda: build_rocket_car((0.96, 0.20, 0.36), (0.98, 0.78, 0.22), (1.0, 0.44, 0.18))),
        ("energy_sphere", build_energy_sphere),
        ("rescue_drone", build_rescue_drone),
        ("reactor_core", build_reactor_core),
        ("voxel_builder_p1", build_voxel_builder),
        ("voxel_knight_p2", build_voxel_knight),
        ("gold_payload_cart", build_gold_payload_cart),
        ("sky_slime", build_sky_slime),
        ("crystal_beacon", build_crystal_beacon),
    ]
    for name, builder in models:
        clear_scene()
        builder()
        export_glb(name, also_godot=True)
    print(f"[Studio GLB] All {len(models)} studio PBR models exported to web & godot!")


if __name__ == "__main__":
    main()
