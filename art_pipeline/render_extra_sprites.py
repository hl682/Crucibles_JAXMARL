"""Headless Blender 4.2 LTS extra 20 sprites for Crucibles v2 32-Game Suite.

Run via:
  "F:\program files\blender\blender.exe" --background --python art_pipeline/render_extra_sprites.py

Generates 20 crisp 128x128 RGBA 45-degree orthographic PBR sprites in
``web/public/assets/sprites/`` and updates ``manifest.json``. Consumes 0 API credits.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import bpy

OUT_DIR = Path(__file__).resolve().parent.parent / "web" / "public" / "assets" / "sprites"


def reset_studio(res: int = 128) -> bpy.types.Collection:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 28
    scene.cycles.use_denoising = True
    scene.render.resolution_x = res
    scene.render.resolution_y = res
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - High Contrast"

    world = bpy.data.worlds.new("StudioWorld")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    bg.inputs[0].default_value = (0.10, 0.13, 0.20, 1.0)
    bg.inputs[1].default_value = 0.55

    cam_data = bpy.data.cameras.new("StudioCam")
    cam_data.type = "ORTHO"
    cam_data.ortho_scale = 1.38
    cam_obj = bpy.data.objects.new("StudioCam", cam_data)
    scene.collection.objects.link(cam_obj)
    cam_obj.location = (0.0, -3.2, 3.34)
    cam_obj.rotation_euler = (math.radians(45.0), 0.0, 0.0)
    scene.camera = cam_obj

    for name, energy, color, rot in [
        ("KeySun", 2.2, (1.0, 0.96, 0.90), (42.0, -28.0, 22.0)),
        ("FillSun", 0.95, (0.72, 0.86, 1.0), (55.0, 35.0, -140.0)),
        ("RimSun", 1.35, (0.65, 0.95, 1.0), (-30.0, 15.0, 175.0)),
    ]:
        ldata = bpy.data.lights.new(name=name, type="SUN")
        ldata.energy = energy
        ldata.color = color
        ldata.angle = math.radians(12.0)
        lobj = bpy.data.objects.new(name=name, object_data=ldata)
        scene.collection.objects.link(lobj)
        lobj.rotation_euler = tuple(math.radians(a) for a in rot)

    col = bpy.data.collections.new("Subject")
    scene.collection.children.link(col)
    return col


def clear_subject(col):
    for obj in list(col.objects):
        bpy.data.objects.remove(obj, do_unlink=True)


def make_mat(name, color, metallic=0.35, roughness=0.35, emission=None, emission_strength=0.0):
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


def link_only(col, obj):
    for c in list(obj.users_collection):
        c.objects.unlink(obj)
    col.objects.link(obj)
    return obj


def add_box(col, size, loc, mat, bevel=0.03, rot_deg=(0.0, 0.0, 0.0)):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc)
    obj = bpy.context.active_object
    obj.scale = size
    obj.rotation_euler = tuple(math.radians(a) for a in rot_deg)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    if bevel > 0:
        mod = obj.modifiers.new("Bevel", "BEVEL")
        mod.width = bevel
        mod.segments = 2
    obj.data.materials.append(mat)
    return link_only(col, obj)


def add_cyl(col, radius, depth, loc, mat, vertices=24, rot_deg=(0.0, 0.0, 0.0)):
    bpy.ops.mesh.primitive_cylinder_add(vertices=vertices, radius=radius, depth=depth, location=loc)
    obj = bpy.context.active_object
    obj.rotation_euler = tuple(math.radians(a) for a in rot_deg)
    obj.data.materials.append(mat)
    return link_only(col, obj)


def add_ico(col, radius, loc, mat, subdivisions=2, scale=(1.0, 1.0, 1.0)):
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=subdivisions, radius=radius, location=loc)
    obj = bpy.context.active_object
    obj.scale = scale
    obj.data.materials.append(mat)
    return link_only(col, obj)


def render_to(name: str):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"{name}.png"
    bpy.context.scene.render.filepath = str(out)
    bpy.ops.render.render(write_still=True)
    print(f"[Blender Extra Sprite] {out.name}")


def main():
    col = reset_studio(128)
    m_steel = make_mat("Steel", (0.55, 0.60, 0.68), 0.85, 0.25)
    m_dark = make_mat("Dark", (0.14, 0.17, 0.22), 0.55, 0.40)
    m_wood = make_mat("Wood", (0.56, 0.36, 0.19), 0.05, 0.62)
    m_wood_lt = make_mat("WoodLt", (0.76, 0.56, 0.34), 0.05, 0.55)
    m_cyan = make_mat("Cyan", (0.10, 0.84, 0.96), 0.25, 0.22, (0.10, 0.84, 0.96), 1.6)
    m_rose = make_mat("Rose", (0.96, 0.22, 0.42), 0.25, 0.22, (0.96, 0.22, 0.42), 1.6)
    m_gold = make_mat("Gold", (0.98, 0.78, 0.18), 0.70, 0.20, (0.98, 0.72, 0.12), 1.2)
    m_amber = make_mat("Amber", (0.98, 0.48, 0.10), 0.20, 0.25, (0.98, 0.45, 0.08), 1.5)
    m_ice = make_mat("Ice", (0.45, 0.88, 1.0), 0.10, 0.12, (0.35, 0.85, 1.0), 1.4)
    m_wool = make_mat("Wool", (0.94, 0.94, 0.92), 0.0, 0.82)
    m_green = make_mat("Green", (0.15, 0.85, 0.48), 0.20, 0.28, (0.12, 0.85, 0.45), 1.2)
    m_soup = make_mat("Soup", (0.96, 0.55, 0.12), 0.05, 0.18, (0.96, 0.45, 0.08), 0.9)

    sprites = []

    def build(name, fn):
        clear_subject(col)
        fn()
        render_to(name)
        sprites.append(name)

    # 1. pot_stove
    build("pot_stove", lambda: (
        add_box(col, (0.92, 0.92, 0.38), (0, 0, 0.19), m_dark),
        add_cyl(col, 0.34, 0.38, (0, 0, 0.55), m_steel),
        add_cyl(col, 0.28, 0.06, (0, 0, 0.73), m_soup),
    ))
    # 2. chop_board
    build("chop_board", lambda: (
        add_box(col, (0.94, 0.94, 0.32), (0, 0, 0.16), m_dark),
        add_box(col, (0.72, 0.56, 0.08), (0, 0, 0.36), m_wood_lt, 0.02),
        add_box(col, (0.36, 0.09, 0.04), (0.12, 0.05, 0.43), m_steel, 0.01, (0, 0, 32)),
        add_ico(col, 0.11, (-0.16, -0.06, 0.46), m_green, 1),
    ))
    # 3. canal_boat
    build("canal_boat", lambda: (
        add_box(col, (0.92, 0.46, 0.22), (0, 0, 0.14), m_wood, 0.05),
        add_box(col, (0.44, 0.32, 0.22), (-0.12, 0, 0.32), m_gold, 0.03),
        add_box(col, (0.20, 0.24, 0.26), (0.24, 0, 0.34), m_cyan, 0.02),
    ))
    # 4. lock_gate
    build("lock_gate", lambda: (
        add_box(col, (0.24, 0.96, 0.68), (0, 0, 0.34), m_steel, 0.02),
        add_box(col, (0.28, 0.88, 0.12), (0, 0, 0.56), m_gold, 0.01),
        add_box(col, (0.28, 0.88, 0.12), (0, 0, 0.22), m_dark, 0.01),
    ))
    # 5. iron_nail
    build("iron_nail", lambda: (
        add_cyl(col, 0.08, 0.88, (0, 0, 0.36), m_steel, 16, (0, 90, 0)),
        add_cyl(col, 0.20, 0.09, (-0.42, 0, 0.36), m_cyan, 16, (0, 90, 0)),
    ))
    # 6. war_hammer
    build("war_hammer", lambda: (
        add_cyl(col, 0.06, 0.86, (0, 0, 0.32), m_wood, 12, (0, 45, 0)),
        add_box(col, (0.34, 0.24, 0.46), (0.24, 0, 0.56), m_rose, 0.04, (0, 45, 0)),
        add_box(col, (0.38, 0.20, 0.12), (0.24, 0, 0.56), m_gold, 0.02, (0, 45, 0)),
    ))
    # 7. magnet_red
    build("magnet_red", lambda: (
        add_box(col, (0.68, 0.22, 0.20), (0, -0.22, 0.30), m_rose, 0.03),
        add_box(col, (0.20, 0.56, 0.20), (-0.24, 0.04, 0.30), m_rose, 0.03),
        add_box(col, (0.20, 0.56, 0.20), (0.24, 0.04, 0.30), m_rose, 0.03),
        add_box(col, (0.22, 0.16, 0.22), (-0.24, 0.30, 0.30), m_steel, 0.02),
        add_box(col, (0.22, 0.16, 0.22), (0.24, 0.30, 0.30), m_steel, 0.02),
    ))
    # 8. magnet_blue
    build("magnet_blue", lambda: (
        add_box(col, (0.68, 0.22, 0.20), (0, -0.22, 0.30), m_cyan, 0.03),
        add_box(col, (0.20, 0.56, 0.20), (-0.24, 0.04, 0.30), m_cyan, 0.03),
        add_box(col, (0.20, 0.56, 0.20), (0.24, 0.04, 0.30), m_cyan, 0.03),
        add_box(col, (0.22, 0.16, 0.22), (-0.24, 0.30, 0.30), m_steel, 0.02),
        add_box(col, (0.22, 0.16, 0.22), (0.24, 0.30, 0.30), m_steel, 0.02),
    ))
    # 9. sheep_white
    build("sheep_white", lambda: (
        add_ico(col, 0.34, (-0.04, 0, 0.38), m_wool, 2, (1.15, 0.9, 0.9)),
        add_ico(col, 0.17, (0.34, 0, 0.46), m_dark, 2),
        add_cyl(col, 0.05, 0.24, (-0.18, -0.14, 0.12), m_dark, 10),
        add_cyl(col, 0.05, 0.24, (0.14, -0.14, 0.12), m_dark, 10),
        add_cyl(col, 0.05, 0.24, (-0.18, 0.14, 0.12), m_dark, 10),
        add_cyl(col, 0.05, 0.24, (0.14, 0.14, 0.12), m_dark, 10),
    ))
    # 10. sheep_gold
    build("sheep_gold", lambda: (
        add_ico(col, 0.36, (-0.04, 0, 0.38), m_gold, 2, (1.15, 0.9, 0.9)),
        add_ico(col, 0.17, (0.34, 0, 0.46), m_dark, 2),
        add_cyl(col, 0.05, 0.24, (-0.18, -0.14, 0.12), m_dark, 10),
        add_cyl(col, 0.05, 0.24, (0.14, -0.14, 0.12), m_dark, 10),
    ))
    # 11. mirror_prism
    build("mirror_prism", lambda: (
        add_cyl(col, 0.38, 0.10, (0, 0, 0.06), m_dark, 6),
        add_box(col, (0.72, 0.12, 0.56), (0, 0, 0.38), m_ice, 0.02, (0, 0, 45)),
        add_box(col, (0.76, 0.06, 0.60), (0, -0.05, 0.38), m_steel, 0.01, (0, 0, 45)),
    ))
    # 12. battle_tank_p1
    build("battle_tank_p1", lambda: (
        add_box(col, (0.78, 0.60, 0.24), (0, 0, 0.18), m_cyan, 0.04),
        add_box(col, (0.84, 0.14, 0.22), (0, -0.32, 0.14), m_dark, 0.02),
        add_box(col, (0.84, 0.14, 0.22), (0, 0.32, 0.14), m_dark, 0.02),
        add_cyl(col, 0.24, 0.22, (-0.04, 0, 0.38), m_steel, 16),
        add_cyl(col, 0.06, 0.58, (0.32, 0, 0.40), m_cyan, 12, (0, 90, 0)),
    ))
    # 13. battle_tank_p2
    build("battle_tank_p2", lambda: (
        add_box(col, (0.78, 0.60, 0.24), (0, 0, 0.18), m_rose, 0.04),
        add_box(col, (0.84, 0.14, 0.22), (0, -0.32, 0.14), m_dark, 0.02),
        add_box(col, (0.84, 0.14, 0.22), (0, 0.32, 0.14), m_dark, 0.02),
        add_cyl(col, 0.24, 0.22, (-0.04, 0, 0.38), m_steel, 16),
        add_cyl(col, 0.06, 0.58, (0.32, 0, 0.40), m_rose, 12, (0, 90, 0)),
    ))
    # 14. flag_cyan
    build("flag_cyan", lambda: (
        add_cyl(col, 0.22, 0.08, (0, 0, 0.05), m_dark, 16),
        add_cyl(col, 0.04, 0.88, (-0.18, 0, 0.48), m_steel, 12),
        add_box(col, (0.50, 0.06, 0.34), (0.09, 0, 0.72), m_cyan, 0.01),
    ))
    # 15. flag_rose
    build("flag_rose", lambda: (
        add_cyl(col, 0.22, 0.08, (0, 0, 0.05), m_dark, 16),
        add_cyl(col, 0.04, 0.88, (-0.18, 0, 0.48), m_steel, 12),
        add_box(col, (0.50, 0.06, 0.34), (0.09, 0, 0.72), m_rose, 0.01),
    ))
    # 16. o2_canister
    build("o2_canister", lambda: (
        add_cyl(col, 0.22, 0.68, (0, 0, 0.38), m_cyan, 20),
        add_cyl(col, 0.10, 0.16, (0, 0, 0.78), m_gold, 14),
        add_cyl(col, 0.24, 0.12, (0, 0, 0.38), m_steel, 20),
    ))
    # 17. tower_ice
    build("tower_ice", lambda: (
        add_cyl(col, 0.38, 0.22, (0, 0, 0.11), m_dark, 8),
        add_cyl(col, 0.22, 0.48, (0, 0, 0.44), m_steel, 8),
        add_ico(col, 0.26, (0, 0, 0.76), m_ice, 1),
    ))
    # 18. tower_fire
    build("tower_fire", lambda: (
        add_cyl(col, 0.38, 0.22, (0, 0, 0.11), m_dark, 8),
        add_cyl(col, 0.22, 0.48, (0, 0, 0.44), m_steel, 8),
        add_ico(col, 0.26, (0, 0, 0.76), m_amber, 1),
    ))
    # 19. pinball_bumper
    build("pinball_bumper", lambda: (
        add_cyl(col, 0.44, 0.18, (0, 0, 0.12), m_rose, 24),
        add_cyl(col, 0.34, 0.24, (0, 0, 0.28), m_gold, 24),
        add_cyl(col, 0.18, 0.10, (0, 0, 0.44), m_cyan, 24),
    ))
    # 20. loot_crate
    build("loot_crate", lambda: (
        add_box(col, (0.76, 0.76, 0.68), (0, 0, 0.34), m_wood, 0.04),
        add_box(col, (0.80, 0.14, 0.72), (0, 0, 0.34), m_gold, 0.02),
        add_box(col, (0.14, 0.80, 0.72), (0, 0, 0.34), m_gold, 0.02),
    ))

    # Update manifest.json
    manifest_path = OUT_DIR / "manifest.json"
    existing = []
    if manifest_path.exists():
        try:
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("sprites"), list):
                existing = data["sprites"]
            elif isinstance(data, list):
                existing = data
        except Exception:
            existing = []
    merged = sorted(set(existing) | set(sprites))
    manifest_path.write_text(json.dumps({"sprites": merged}, indent=2), encoding="utf-8")
    print(f"[Blender Extra Sprites] Generated {len(sprites)} sprites; manifest total = {len(merged)}")


if __name__ == "__main__":
    main()
