"""Headless Blender 4.2 LTS 3D PBR .glb Asset Exporter for Crucibles True-3D Games.

Run via:
  "F:\program files\blender\blender.exe" --background --python art_pipeline/export_blender_glb.py

Exports 7 stylized low-poly PBR .glb models into ``web/public/assets/models/`` for
Three.js GLTFLoader (`sky_sumo_3d`, `robo_soccer_3d`, `hover_rescue_3d`, `voxel_bridge_3d`).
"""

from __future__ import annotations

import math
from pathlib import Path
import bpy

OUT_DIR = Path(__file__).resolve().parent.parent / "web" / "public" / "assets" / "models"


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def make_mat(name, color, metallic=0.45, roughness=0.28, emission=None, emission_strength=0.0):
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


def box(size, loc, mat, rot=(0.0, 0.0, 0.0)):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc)
    o = bpy.context.active_object
    o.scale = size
    o.rotation_euler = tuple(math.radians(a) for a in rot)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    o.data.materials.append(mat)
    return o


def cyl(r, d, loc, mat, v=20, rot=(0.0, 0.0, 0.0)):
    bpy.ops.mesh.primitive_cylinder_add(vertices=v, radius=r, depth=d, location=loc)
    o = bpy.context.active_object
    o.rotation_euler = tuple(math.radians(a) for a in rot)
    o.data.materials.append(mat)
    return o


def sph(r, loc, mat, sub=2):
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=sub, radius=r, location=loc)
    o = bpy.context.active_object
    o.data.materials.append(mat)
    return o


def export_glb(name: str):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"{name}.glb"
    bpy.ops.export_scene.gltf(
        filepath=str(out),
        export_format="GLB",
        export_yup=True,
        export_materials="EXPORT",
    )
    print(f"[Blender GLB] Exported {out.name} ({out.stat().st_size} bytes)")


def build_sumo_mech(primary_col, glow_col):
    m_main = make_mat("MechMain", primary_col, 0.65, 0.25)
    m_dark = make_mat("MechDark", (0.14, 0.17, 0.24), 0.70, 0.35)
    m_glow = make_mat("MechGlow", glow_col, 0.20, 0.15, glow_col, 2.2)
    # Legs
    box((0.28, 0.34, 0.42), (-0.28, 0, 0.21), m_dark)
    box((0.28, 0.34, 0.42), (0.28, 0, 0.21), m_dark)
    # Heavy sumo torso + shoulder pauldrons
    box((0.88, 0.72, 0.66), (0, 0, 0.72), m_main)
    sph(0.28, (-0.54, 0, 0.86), m_main, 2)
    sph(0.28, (0.54, 0, 0.86), m_main, 2)
    # Head & glowing visor
    box((0.42, 0.38, 0.28), (0, 0, 1.18), m_dark)
    box((0.36, 0.10, 0.12), (0, 0.19, 1.18), m_glow)
    # Back thruster ring
    cyl(0.22, 0.18, (0, -0.40, 0.72), m_glow, 16, (90, 0, 0))


def build_rocket_car(primary_col, glow_col):
    m_body = make_mat("CarBody", primary_col, 0.72, 0.20)
    m_glass = make_mat("CarGlass", (0.12, 0.20, 0.32), 0.25, 0.10)
    m_tire = make_mat("Tire", (0.08, 0.09, 0.12), 0.10, 0.75)
    m_glow = make_mat("BoostGlow", glow_col, 0.20, 0.15, glow_col, 2.4)
    # Sleek wedge chassis (front along +X)
    box((1.55, 0.86, 0.34), (0, 0, 0.32), m_body)
    box((0.76, 0.66, 0.28), (-0.12, 0, 0.58), m_glass)
    box((0.18, 0.92, 0.12), (-0.72, 0, 0.74), m_body)  # spoiler wing
    # 4 wheels
    for wx in (-0.48, 0.48):
        for wy in (-0.48, 0.48):
            cyl(0.22, 0.18, (wx, wy, 0.22), m_tire, 16, (90, 0, 0))
    # Rear rocket exhaust
    cyl(0.16, 0.26, (-0.84, 0, 0.34), m_glow, 14, (0, 90, 0))


def main():
    # 1 & 2: Sumo Mechs
    clear_scene()
    build_sumo_mech((0.10, 0.78, 0.92), (0.20, 0.96, 1.0))
    export_glb("sumo_mech_p1")

    clear_scene()
    build_sumo_mech((0.94, 0.22, 0.42), (1.0, 0.36, 0.52))
    export_glb("sumo_mech_p2")

    # 3 & 4: Rocket Cars
    clear_scene()
    build_rocket_car((0.10, 0.78, 0.96), (0.18, 0.96, 1.0))
    export_glb("rocket_car_p1")

    clear_scene()
    build_rocket_car((0.96, 0.24, 0.38), (1.0, 0.50, 0.20))
    export_glb("rocket_car_p2")

    # 5: Energy Sphere (3D soccer ball)
    clear_scene()
    m_ball = make_mat("Ball", (0.92, 0.96, 1.0), 0.75, 0.15)
    m_ring = make_mat("BallGlow", (1.0, 0.78, 0.15), 0.3, 0.15, (1.0, 0.75, 0.12), 2.0)
    sph(0.82, (0, 0, 0), m_ball, 2)
    cyl(0.85, 0.10, (0, 0, 0), m_ring, 24)
    cyl(0.85, 0.10, (0, 0, 0), m_ring, 24, (90, 0, 0))
    export_glb("energy_sphere")

    # 6: Rescue Drone
    clear_scene()
    m_dr = make_mat("DroneBody", (0.14, 0.80, 0.92), 0.65, 0.25)
    m_dk = make_mat("DroneFrame", (0.16, 0.20, 0.26), 0.75, 0.32)
    m_gl = make_mat("DroneGlow", (0.30, 1.0, 0.70), 0.20, 0.15, (0.30, 1.0, 0.70), 2.0)
    sph(0.36, (0, 0, 0), m_dr, 2)
    for rx, ry in ((-0.55, -0.55), (0.55, -0.55), (-0.55, 0.55), (0.55, 0.55)):
        box((0.60, 0.08, 0.08), (rx * 0.5, ry * 0.5, 0.05), m_dk, (0, 0, 45 if rx * ry > 0 else -45))
        cyl(0.28, 0.05, (rx, ry, 0.10), m_gl, 16)
    export_glb("rescue_drone")

    # 7: Reactor Core
    clear_scene()
    m_fr = make_mat("Cage", (0.28, 0.32, 0.40), 0.85, 0.25)
    m_co = make_mat("Core", (1.0, 0.68, 0.10), 0.20, 0.10, (1.0, 0.65, 0.08), 2.6)
    cyl(0.42, 0.78, (0, 0, 0.40), m_co, 16)
    cyl(0.50, 0.14, (0, 0, 0.08), m_fr, 16)
    cyl(0.50, 0.14, (0, 0, 0.72), m_fr, 16)
    for ang in (0, 90, 180, 270):
        rad = math.radians(ang)
        cyl(0.06, 0.72, (0.44 * math.cos(rad), 0.44 * math.sin(rad), 0.40), m_fr, 10)
    export_glb("reactor_core")


if __name__ == "__main__":
    main()
