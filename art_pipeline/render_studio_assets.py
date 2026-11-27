"""RTX 5090 Blender 4.2 LTS Studio-Grade Asset Pipeline for Crucibles_JAXMARL v2.2.

Directly drives local Blender 4.2 LTS on NVIDIA GeForce RTX 5090 (OptiX GPU
raytracing with OptiX denoiser + AgX High Contrast cinema color management) to
render:
  A) 18 bespoke 960x540 scenic 3D-lit arena backdrops -> web/public/assets/backdrops/
  B) 30 studio 256x256 RGBA hero & prop sprites       -> web/public/assets/sprites/
  C) 6 seamless 256x256 FPV raycast wall textures     -> web/public/assets/textures/
  D) 4 seamless 512x512 3D PBR arena floor textures   -> web/public/assets/textures/

Run via:
  "F:\\program files\\blender\\blender.exe" --background --python art_pipeline/render_studio_assets.py
"""

from __future__ import annotations

import json
import math
import random
import sys
import time
from pathlib import Path
import bpy

REPO_ROOT = Path(__file__).resolve().parent.parent
SPRITES_DIR = REPO_ROOT / "web" / "public" / "assets" / "sprites"
BACKDROPS_DIR = REPO_ROOT / "web" / "public" / "assets" / "backdrops"
TEXTURES_DIR = REPO_ROOT / "web" / "public" / "assets" / "textures"
GODOT_TEX_DIR = REPO_ROOT / "godot_project" / "assets" / "textures"


def configure_cycles_gpu(scene: bpy.types.Scene, samples: int = 40) -> str:
    scene.render.engine = "CYCLES"
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.025
    scene.cycles.max_bounces = 6
    scene.cycles.diffuse_bounces = 3
    scene.cycles.glossy_bounces = 3
    scene.cycles.transmission_bounces = 4
    scene.cycles.use_denoising = True
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Punchy"
    scene.view_settings.exposure = 0.15

    backend = "CPU"
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        for dev_type in ("OPTIX", "CUDA"):
            prefs.compute_device_type = dev_type
            prefs.get_devices()
            gpus = [d for d in prefs.devices if d.type == dev_type]
            if gpus:
                for d in prefs.devices:
                    d.use = d.type == dev_type
                scene.cycles.device = "GPU"
                scene.cycles.denoiser = "OPTIX" if dev_type == "OPTIX" else "OPENIMAGEDENOISE"
                backend = f"{dev_type}:{gpus[0].name}"
                break
    except Exception as exc:
        print(f"[Studio] GPU fallback to CPU: {exc}")
        scene.cycles.device = "CPU"
    return backend


def fresh_scene(w: int, h: int, transparent: bool, samples: int = 40, jpeg: bool = False) -> tuple[bpy.types.Scene, bpy.types.Collection]:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    configure_cycles_gpu(scene, samples=samples)
    scene.render.resolution_x = w
    scene.render.resolution_y = h
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = transparent
    if jpeg:
        scene.render.image_settings.file_format = "JPEG"
        scene.render.image_settings.color_mode = "RGB"
        scene.render.image_settings.quality = 89
    else:
        scene.render.image_settings.file_format = "PNG"
        scene.render.image_settings.color_mode = "RGBA" if transparent else "RGB"
        scene.render.image_settings.compression = 45

    world = bpy.data.worlds.new("StudioWorld")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    bg.inputs[0].default_value = (0.08, 0.11, 0.17, 1.0)
    bg.inputs[1].default_value = 0.65

    col = bpy.data.collections.new("Subject")
    scene.collection.children.link(col)
    return scene, col


def clear_col(col: bpy.types.Collection) -> None:
    for obj in list(col.objects):
        bpy.data.objects.remove(obj, do_unlink=True)


def link_only(col: bpy.types.Collection, obj: bpy.types.Object) -> bpy.types.Object:
    for c in list(obj.users_collection):
        c.objects.unlink(obj)
    col.objects.link(obj)
    return obj


def smooth(obj: bpy.types.Object) -> bpy.types.Object:
    for p in obj.data.polygons:
        p.use_smooth = True
    return obj


def make_pbr_mat(
    name: str,
    col1: tuple[float, float, float],
    col2: tuple[float, float, float] | None = None,
    metallic: float = 0.25,
    roughness: float = 0.35,
    noise_scale: float = 8.0,
    bump_strength: float = 0.08,
    coat: float = 0.0,
    emission: tuple[float, float, float] | None = None,
    emission_strength: float = 0.0,
    pattern: str = "noise",
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nodes = nt.nodes
    links = nt.links
    bsdf = nodes.get("Principled BSDF")
    bsdf.inputs["Metallic"].default_value = metallic
    if "Coat Weight" in bsdf.inputs and coat > 0:
        bsdf.inputs["Coat Weight"].default_value = coat
        bsdf.inputs["Coat Roughness"].default_value = 0.08

    if col2 is not None or bump_strength > 0:
        tc = nodes.new("ShaderNodeTexCoord")
        if pattern == "voronoi":
            tex = nodes.new("ShaderNodeTexVoronoi")
            tex.inputs["Scale"].default_value = noise_scale
            links.new(tc.outputs["Object"], tex.inputs["Vector"])
            fac_out = tex.outputs["Distance"]
        elif pattern == "wave":
            tex = nodes.new("ShaderNodeTexWave")
            tex.wave_type = "BANDS"
            tex.inputs["Scale"].default_value = noise_scale
            tex.inputs["Distortion"].default_value = 4.2
            tex.inputs["Detail"].default_value = 3.0
            links.new(tc.outputs["Object"], tex.inputs["Vector"])
            fac_out = tex.outputs["Fac"]
        elif pattern == "brick":
            tex = nodes.new("ShaderNodeTexBrick")
            tex.inputs["Scale"].default_value = noise_scale
            tex.inputs["Mortar Size"].default_value = 0.025
            tex.inputs["Color1"].default_value = (*col1, 1.0)
            tex.inputs["Color2"].default_value = (*(col2 or col1), 1.0)
            tex.inputs["Mortar"].default_value = (col1[0] * 0.45, col1[1] * 0.45, col1[2] * 0.45, 1.0)
            links.new(tc.outputs["Object"], tex.inputs["Vector"])
            links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
            fac_out = tex.outputs["Fac"]
        else:
            tex = nodes.new("ShaderNodeTexNoise")
            tex.inputs["Scale"].default_value = noise_scale
            tex.inputs["Detail"].default_value = 6.0
            tex.inputs["Roughness"].default_value = 0.58
            links.new(tc.outputs["Object"], tex.inputs["Vector"])
            fac_out = tex.outputs["Fac"]

        if pattern != "brick":
            if col2 is not None:
                mix = nodes.new("ShaderNodeMix")
                mix.data_type = "RGBA"
                mix.inputs["A"].default_value = (*col1, 1.0)
                mix.inputs["B"].default_value = (*col2, 1.0)
                links.new(fac_out, mix.inputs["Factor"])
                links.new(mix.outputs["Result"], bsdf.inputs["Base Color"])
            else:
                bsdf.inputs["Base Color"].default_value = (*col1, 1.0)

        # Micro roughness modulation
        mr = nodes.new("ShaderNodeMapRange")
        mr.inputs["To Min"].default_value = max(0.05, roughness - 0.10)
        mr.inputs["To Max"].default_value = min(0.95, roughness + 0.10)
        links.new(fac_out, mr.inputs["Value"])
        links.new(mr.outputs["Result"], bsdf.inputs["Roughness"])

        if bump_strength > 0:
            bump = nodes.new("ShaderNodeBump")
            bump.inputs["Strength"].default_value = bump_strength
            bump.inputs["Distance"].default_value = 0.03
            links.new(fac_out, bump.inputs["Height"])
            links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    else:
        bsdf.inputs["Base Color"].default_value = (*col1, 1.0)
        bsdf.inputs["Roughness"].default_value = roughness

    if emission is not None and emission_strength > 0:
        bsdf.inputs["Emission Color"].default_value = (*emission, 1.0)
        bsdf.inputs["Emission Strength"].default_value = emission_strength
    return mat


def add_box(col, size, loc, mat, bevel=0.03, rot=(0.0, 0.0, 0.0)):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc)
    o = bpy.context.active_object
    o.scale = size
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    o.rotation_euler = tuple(math.radians(a) for a in rot)
    if bevel > 0:
        m = o.modifiers.new("Bevel", "BEVEL")
        m.width = bevel
        m.segments = 2
        m.limit_method = "ANGLE"
    o.data.materials.append(mat)
    return link_only(col, smooth(o))


def add_cyl(col, r, d, loc, mat, v=24, rot=(0.0, 0.0, 0.0), bevel=0.015):
    bpy.ops.mesh.primitive_cylinder_add(vertices=v, radius=r, depth=d, location=loc)
    o = bpy.context.active_object
    o.rotation_euler = tuple(math.radians(a) for a in rot)
    if bevel > 0:
        m = o.modifiers.new("Bevel", "BEVEL")
        m.width = bevel
        m.segments = 2
        m.limit_method = "ANGLE"
    o.data.materials.append(mat)
    return link_only(col, smooth(o))


def add_cone(col, r1, r2, d, loc, mat, v=20, rot=(0.0, 0.0, 0.0)):
    bpy.ops.mesh.primitive_cone_add(vertices=v, radius1=r1, radius2=r2, depth=d, location=loc)
    o = bpy.context.active_object
    o.rotation_euler = tuple(math.radians(a) for a in rot)
    o.data.materials.append(mat)
    return link_only(col, smooth(o))


def add_sph(col, r, loc, mat, sub=3, scale=(1.0, 1.0, 1.0), rot=(0.0, 0.0, 0.0)):
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=sub, radius=r, location=loc)
    o = bpy.context.active_object
    o.scale = scale
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    o.rotation_euler = tuple(math.radians(a) for a in rot)
    o.data.materials.append(mat)
    return link_only(col, smooth(o))


def add_torus(col, maj, mn, loc, mat, rot=(0.0, 0.0, 0.0), seg=28):
    bpy.ops.mesh.primitive_torus_add(major_radius=maj, minor_radius=mn, major_segments=seg, minor_segments=12, location=loc)
    o = bpy.context.active_object
    o.rotation_euler = tuple(math.radians(a) for a in rot)
    o.data.materials.append(mat)
    return link_only(col, smooth(o))


def add_light(col, kind, loc, energy, color, rot=(0, 0, 0), size=2.0):
    ld = bpy.data.lights.new(name=f"L_{kind}", type=kind)
    ld.energy = energy
    ld.color = color
    if kind == "AREA":
        ld.size = size
    elif kind == "POINT":
        ld.shadow_soft_size = size * 0.25
    elif kind == "SUN":
        ld.angle = math.radians(10.0)
    lo = bpy.data.objects.new(name=f"L_{kind}", object_data=ld)
    lo.location = loc
    lo.rotation_euler = tuple(math.radians(a) for a in rot)
    col.objects.link(lo)
    return lo


def render_file(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    bpy.context.scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)


# =============================================================================
# PART A: 30 Studio 256x256 RGBA Hero & Prop Sprites
# =============================================================================
def render_all_studio_sprites() -> list[str]:
    scene, col = fresh_scene(256, 256, transparent=True, samples=40, jpeg=False)
    cam_d = bpy.data.cameras.new("SpriteCam")
    cam_d.type = "ORTHO"
    cam_d.ortho_scale = 1.48
    cam = bpy.data.objects.new("SpriteCam", cam_d)
    scene.collection.objects.link(cam)
    cam.location = (0.0, -3.2, 3.35)
    cam.rotation_euler = (math.radians(45.0), 0.0, 0.0)
    scene.camera = cam

    # Warm-Key / Cool-Fill / Crisp-Rim 3-point studio lighting
    for name, energy, color, rot in [
        ("KeySun", 2.5, (1.0, 0.95, 0.88), (44.0, -28.0, 22.0)),
        ("FillSun", 1.15, (0.68, 0.86, 1.0), (54.0, 35.0, -142.0)),
        ("RimSun", 1.85, (0.62, 0.94, 1.0), (-26.0, 14.0, 174.0)),
    ]:
        ld = bpy.data.lights.new(name=name, type="SUN")
        ld.energy = energy
        ld.color = color
        ld.angle = math.radians(11.0)
        lo = bpy.data.objects.new(name=name, object_data=ld)
        scene.collection.objects.link(lo)
        lo.rotation_euler = tuple(math.radians(a) for a in rot)

    # Rich procedural material bank
    m_cyan = make_pbr_mat("CyanSuit", (0.08, 0.78, 0.96), (0.04, 0.56, 0.84), metallic=0.45, roughness=0.22, coat=0.6)
    m_rose = make_pbr_mat("RoseSuit", (0.96, 0.22, 0.42), (0.76, 0.10, 0.28), metallic=0.45, roughness=0.22, coat=0.6)
    m_emerald = make_pbr_mat("EmSuit", (0.12, 0.84, 0.52), (0.06, 0.60, 0.36), metallic=0.35, roughness=0.26, coat=0.5)
    m_amber = make_pbr_mat("AmbSuit", (0.98, 0.58, 0.12), (0.82, 0.36, 0.05), metallic=0.30, roughness=0.24, coat=0.6)
    m_gold = make_pbr_mat("GoldMat", (0.98, 0.78, 0.20), (0.86, 0.62, 0.10), metallic=0.90, roughness=0.18, coat=0.4)
    m_steel = make_pbr_mat("SteelMat", (0.68, 0.74, 0.82), (0.48, 0.54, 0.62), metallic=0.92, roughness=0.20)
    m_dark = make_pbr_mat("DarkMat", (0.14, 0.17, 0.24), (0.09, 0.11, 0.16), metallic=0.65, roughness=0.36)
    m_white = make_pbr_mat("WhiteCloth", (0.95, 0.96, 0.98), (0.86, 0.89, 0.94), metallic=0.05, roughness=0.62, bump_strength=0.04)
    m_skin = make_pbr_mat("Skin", (0.96, 0.78, 0.64), (0.90, 0.68, 0.54), metallic=0.0, roughness=0.50, bump_strength=0.02)
    m_wood = make_pbr_mat("WoodMat", (0.58, 0.36, 0.18), (0.40, 0.22, 0.10), metallic=0.04, roughness=0.58, pattern="wave", noise_scale=6.0)
    m_stone = make_pbr_mat("StoneMat", (0.42, 0.46, 0.52), (0.26, 0.30, 0.36), metallic=0.08, roughness=0.76, noise_scale=7.0, bump_strength=0.22)
    m_moss = make_pbr_mat("MossMat", (0.22, 0.56, 0.28), (0.14, 0.38, 0.18), metallic=0.02, roughness=0.82, noise_scale=12.0, bump_strength=0.16)
    m_purple = make_pbr_mat("PurpMob", (0.66, 0.22, 0.94), (0.44, 0.10, 0.72), metallic=0.20, roughness=0.24, coat=0.7)
    m_fur_b = make_pbr_mat("FurDark", (0.16, 0.14, 0.13), (0.26, 0.22, 0.19), metallic=0.0, roughness=0.84, noise_scale=18.0, bump_strength=0.14)
    m_fur_w = make_pbr_mat("FurWhite", (0.95, 0.92, 0.86), (0.84, 0.80, 0.72), metallic=0.0, roughness=0.80, noise_scale=18.0, bump_strength=0.12)
    m_gl_cyan = make_pbr_mat("GlCyan", (0.18, 0.94, 1.0), metallic=0.1, roughness=0.10, emission=(0.15, 0.92, 1.0), emission_strength=3.0, bump_strength=0)
    m_gl_rose = make_pbr_mat("GlRose", (1.0, 0.28, 0.48), metallic=0.1, roughness=0.10, emission=(1.0, 0.24, 0.44), emission_strength=3.0, bump_strength=0)
    m_gl_gold = make_pbr_mat("GlGold", (1.0, 0.82, 0.18), metallic=0.2, roughness=0.10, emission=(1.0, 0.76, 0.14), emission_strength=3.2, bump_strength=0)
    m_gl_fire = make_pbr_mat("GlFire", (1.0, 0.44, 0.08), metallic=0.05, roughness=0.12, emission=(1.0, 0.38, 0.06), emission_strength=3.4, bump_strength=0)
    m_gl_ice = make_pbr_mat("GlIce", (0.48, 0.92, 1.0), metallic=0.15, roughness=0.08, coat=0.9, emission=(0.35, 0.86, 1.0), emission_strength=2.6, bump_strength=0)
    m_chrome = make_pbr_mat("Chrome", (0.92, 0.95, 0.99), (0.82, 0.88, 0.96), metallic=0.98, roughness=0.06, coat=0.9, bump_strength=0.01)

    rendered: list[str] = []

    def build(name: str, fn) -> None:
        clear_col(col)
        fn()
        render_file(SPRITES_DIR / f"{name}.png")
        rendered.append(name)

    def chibi_base(suit_mat, accent_mat, visor_mat=None):
        # Cute stylized figurine silhouette (crisp legs, beveled tunic, round head, glossy eyes)
        add_box(col, (0.18, 0.22, 0.24), (-0.14, 0, 0.12), m_dark, 0.04)
        add_box(col, (0.18, 0.22, 0.24), (0.14, 0, 0.12), m_dark, 0.04)
        add_cyl(col, 0.28, 0.36, (0, 0, 0.40), suit_mat, v=24, bevel=0.05)
        add_torus(col, 0.27, 0.045, (0, 0, 0.34), accent_mat)
        add_sph(col, 0.11, (-0.32, 0.04, 0.42), suit_mat, sub=2)
        add_sph(col, 0.11, (0.32, 0.04, 0.42), suit_mat, sub=2)
        add_sph(col, 0.25, (0, 0, 0.74), m_skin if visor_mat is None else m_dark, sub=3)
        if visor_mat is not None:
            add_box(col, (0.34, 0.12, 0.12), (0, -0.21, 0.74), visor_mat, 0.03)
        else:
            add_sph(col, 0.045, (-0.09, -0.22, 0.75), m_dark, sub=2)
            add_sph(col, 0.045, (0.09, -0.22, 0.75), m_dark, sub=2)

    # 1-2. Bistro Chefs
    for nm, sm in (("hero_chef_p1", m_cyan), ("hero_chef_p2", m_rose)):
        def _chef(s=sm):
            chibi_base(m_white, s)
            add_box(col, (0.34, 0.12, 0.32), (0, -0.22, 0.38), s, 0.03)  # apron
            add_cyl(col, 0.24, 0.14, (0, 0, 0.96), m_white, v=24, bevel=0.02)
            add_sph(col, 0.27, (0, 0, 1.08), m_white, sub=3, scale=(1.08, 1.08, 0.72))  # puffy toque
        build(nm, _chef)

    # 3-4. Cavern Rescue Divers
    for nm, sm, gl in (("hero_diver_p1", m_cyan, m_gl_cyan), ("hero_diver_p2", m_rose, m_gl_gold)):
        def _diver(s=sm, g=gl):
            chibi_base(s, m_gold, g)
            add_cyl(col, 0.10, 0.36, (-0.12, 0.24, 0.44), m_steel, v=16)  # O2 twin tanks
            add_cyl(col, 0.10, 0.36, (0.12, 0.24, 0.44), m_steel, v=16)
            add_sph(col, 0.28, (0, 0, 0.84), m_gold, sub=3, scale=(1.05, 1.05, 0.72))
            add_cyl(col, 0.07, 0.08, (0, -0.26, 0.90), g, v=16, rot=(90, 0, 0))
        build(nm, _diver)

    # 5-6. Nail-Smith & Hammer-Hero
    def _nail_hero():
        chibi_base(m_cyan, m_gold)
        add_sph(col, 0.26, (0, 0.02, 0.85), m_amber, sub=3, scale=(1.06, 1.06, 0.72))
        add_cyl(col, 0.05, 0.56, (0.36, -0.06, 0.48), m_steel, v=14, rot=(25, 0, 0))
        add_cyl(col, 0.12, 0.06, (0.36, -0.18, 0.74), m_gl_cyan, v=14, rot=(25, 0, 0))
    build("hero_nail_p1", _nail_hero)

    def _hammer_hero():
        chibi_base(m_rose, m_gold)
        add_sph(col, 0.26, (0, 0.02, 0.85), m_dark, sub=3, scale=(1.06, 1.06, 0.72))
        add_cyl(col, 0.045, 0.58, (0.36, -0.05, 0.48), m_wood, v=12, rot=(20, 0, 0))
        add_box(col, (0.28, 0.20, 0.24), (0.36, -0.14, 0.78), m_gold, 0.04, (20, 0, 0))
    build("hero_hammer_p2", _hammer_hero)

    # 7-8. Sap Alchemist & Match Pyro
    def _sap():
        chibi_base(m_amber, m_emerald)
        add_sph(col, 0.22, (0, 0.24, 0.48), m_gl_gold, sub=2)  # glowing amber sap tank
        add_cone(col, 0.30, 0.03, 0.34, (0, 0, 1.02), m_emerald, v=18)
    build("hero_sap_p1", _sap)

    def _match():
        chibi_base(m_rose, m_gold)
        add_cyl(col, 0.07, 0.34, (0, 0.24, 0.48), m_wood, v=14)
        add_sph(col, 0.14, (0, 0, 1.02), m_gl_fire, sub=2, scale=(0.85, 0.85, 1.35))  # flame tuft
    build("hero_match_p2", _match)

    # 9-10. Ember Knight & Frost Mage
    def _ember():
        chibi_base(m_rose, m_gl_fire, m_gl_gold)
        add_cone(col, 0.24, 0.02, 0.44, (0, 0, 1.04), m_gl_fire, v=8)
        add_torus(col, 0.36, 0.035, (0, 0, 0.42), m_gl_fire, rot=(18, 0, 0))
    build("hero_ember_p1", _ember)

    def _frost():
        chibi_base(m_cyan, m_gl_ice, m_gl_ice)
        add_cone(col, 0.24, 0.02, 0.44, (0, 0, 1.04), m_gl_ice, v=6)
        add_torus(col, 0.36, 0.035, (0, 0, 0.42), m_gl_ice, rot=(-18, 0, 0))
    build("hero_frost_p2", _frost)

    # 11-12. Tactical Operatives (suroi_duel / mist_ctf)
    for nm, sm, gl in (("hero_operative_p1", m_cyan, m_gl_cyan), ("hero_operative_p2", m_rose, m_gl_rose)):
        def _op(s=sm, g=gl):
            chibi_base(s, m_dark, g)
            add_sph(col, 0.27, (0, 0, 0.82), m_dark, sub=3, scale=(1.08, 1.08, 0.82))
            add_box(col, (0.34, 0.14, 0.12), (0, -0.22, 0.76), g, 0.03)
            add_box(col, (0.12, 0.46, 0.10), (0.30, -0.22, 0.44), m_steel, 0.02)
        build(nm, _op)

    # 13-14. Vanguard Knight & Arcane Archer
    def _knight():
        chibi_base(m_steel, m_cyan, m_gl_cyan)
        add_box(col, (0.08, 0.38, 0.20), (0, 0.04, 1.02), m_cyan, 0.02)  # plume
        add_box(col, (0.10, 0.36, 0.46), (-0.38, -0.14, 0.44), m_gl_cyan, 0.03, (0, 0, 22))
        add_box(col, (0.08, 0.56, 0.10), (0.36, -0.26, 0.46), m_gold, 0.015)
    build("hero_knight_p1", _knight)

    def _archer():
        chibi_base(m_emerald, m_gold)
        add_cone(col, 0.30, 0.06, 0.34, (0, 0.04, 0.96), m_emerald, v=16, rot=(-12, 0, 0))
        add_torus(col, 0.32, 0.03, (0.36, -0.14, 0.48), m_gold, rot=(0, 90, 0))
        add_cyl(col, 0.025, 0.56, (0.36, -0.20, 0.48), m_gl_cyan, v=8, rot=(90, 0, 0))
    build("hero_archer_p2", _archer)

    # 15-16. Rock Climbers
    for nm, sm in (("hero_climber_p1", m_cyan), ("hero_climber_p2", m_rose)):
        def _cl(s=sm):
            chibi_base(s, m_gold)
            add_sph(col, 0.27, (0, 0, 0.85), m_white, sub=3, scale=(1.05, 1.05, 0.70))
            add_box(col, (0.28, 0.18, 0.30), (0, 0.24, 0.46), m_amber, 0.04)  # climbing pack
            add_torus(col, 0.14, 0.03, (0.18, 0.28, 0.38), m_gold, rot=(90, 0, 0))  # rope coil
        build(nm, _cl)

    # 17-18. Border Collie Sheepdogs
    for nm, band in (("hero_dog_p1", m_cyan), ("hero_dog_p2", m_rose)):
        def _dog(b=band):
            add_sph(col, 0.30, (-0.06, 0, 0.34), m_fur_b, sub=3, scale=(1.25, 0.88, 0.85))
            add_sph(col, 0.22, (0.22, 0, 0.42), m_fur_w, sub=3, scale=(0.85, 0.92, 0.90))  # fluffy chest
            add_torus(col, 0.19, 0.055, (0.22, 0, 0.48), b, rot=(0, 28, 0))  # colorful bandana
            add_sph(col, 0.20, (0.32, 0, 0.58), m_fur_b, sub=3)
            add_sph(col, 0.10, (0.48, 0, 0.54), m_fur_w, sub=2, scale=(1.1, 0.85, 0.75))  # snout
            add_sph(col, 0.04, (0.56, 0, 0.57), m_dark, sub=2)  # nose
            for ey in (-0.12, 0.12):
                add_cone(col, 0.07, 0.01, 0.18, (0.26, ey, 0.78), m_fur_b, v=10, rot=(ey * 120, -10, 0))
            for lx in (-0.22, 0.18):
                for ly in (-0.14, 0.14):
                    add_cyl(col, 0.06, 0.24, (lx, ly, 0.12), m_fur_w, v=12)
            add_cone(col, 0.07, 0.02, 0.28, (-0.42, 0, 0.46), m_fur_w, v=10, rot=(0, -52, 0))
        build(nm, _dog)

    # 19-20. Monsters (Normal & Stunned)
    def _mob(stunned: bool):
        add_sph(col, 0.34, (0, 0, 0.38), m_amber if stunned else m_purple, sub=3, scale=(1.1, 1.0, 0.9))
        for sx in (-0.16, 0.16):
            add_cone(col, 0.08, 0.01, 0.26, (sx, 0, 0.74), m_gold if stunned else m_white, v=10, rot=(0, sx * 80, 0))
            add_sph(col, 0.065, (sx * 0.75, -0.30, 0.44), m_gl_gold if stunned else m_gl_rose, sub=2)
        if stunned:
            add_torus(col, 0.34, 0.035, (0, 0, 0.88), m_gl_gold, rot=(14, 0, 0))
    build("monster_goblin", lambda: _mob(False))
    build("monster_stunned", lambda: _mob(True))

    # 21-23. Mossy Boulder, Rubble Pile, Stranded Miner
    def _boulder():
        add_sph(col, 0.44, (0, 0, 0.32), m_stone, sub=2, scale=(1.15, 1.02, 0.76), rot=(12, -18, 22))
        add_sph(col, 0.26, (0.24, -0.14, 0.24), m_stone, sub=2, scale=(1.0, 0.9, 0.8))
        add_sph(col, 0.24, (-0.10, 0.08, 0.56), m_moss, sub=2, scale=(1.3, 1.1, 0.35))
    build("rock_boulder", _boulder)

    def _rubble():
        for loc, r, rot in [((0, 0, 0.22), 0.28, (20, 12, 10)), ((-0.26, -0.12, 0.16), 0.20, (-15, 30, 40)), ((0.24, 0.14, 0.18), 0.22, (35, -20, 15)), ((0.08, -0.22, 0.26), 0.16, (10, 45, 5))]:
            add_sph(col, r, loc, m_amber if r < 0.18 else m_stone, sub=1, scale=(1.1, 0.9, 0.85), rot=rot)
    build("rubble_pile", _rubble)

    def _miner():
        chibi_base(m_amber, m_dark)
        add_sph(col, 0.26, (0, 0, 0.86), m_gold, sub=3, scale=(1.08, 1.08, 0.72))
        add_cyl(col, 0.06, 0.06, (0, -0.26, 0.90), m_gl_gold, v=14, rot=(90, 0, 0))
    build("stranded_miner", _miner)

    # 24-26. Air Hockey Mallets & Plasma Puck
    for nm, sm, gl in (("mallet_cyan", m_cyan, m_gl_cyan), ("mallet_rose", m_rose, m_gl_rose)):
        def _mal(s=sm, g=gl):
            add_cyl(col, 0.46, 0.14, (0, 0, 0.08), s, v=32, bevel=0.03)
            add_torus(col, 0.44, 0.04, (0, 0, 0.15), g, seg=32)
            add_cyl(col, 0.22, 0.18, (0, 0, 0.24), m_dark, v=24, bevel=0.03)
            add_sph(col, 0.18, (0, 0, 0.36), s, sub=3, scale=(1.0, 1.0, 0.65))
        build(nm, _mal)

    def _puck():
        add_cyl(col, 0.40, 0.16, (0, 0, 0.09), m_dark, v=32, bevel=0.025)
        add_torus(col, 0.36, 0.05, (0, 0, 0.16), m_gl_gold, seg=32)
        add_cyl(col, 0.22, 0.04, (0, 0, 0.18), m_gl_gold, v=24)
    build("hockey_puck", _puck)

    # 27-28. RTS Swarm Micro-Drones
    for nm, sm, gl in (("swarm_drone_p1", m_cyan, m_gl_cyan), ("swarm_drone_p2", m_rose, m_gl_rose)):
        def _sd(s=sm, g=gl):
            add_sph(col, 0.26, (0, 0, 0.28), s, sub=3, scale=(1.2, 0.95, 0.65))
            add_box(col, (0.86, 0.18, 0.06), (0, 0.04, 0.28), m_dark, 0.015)
            add_box(col, (0.20, 0.42, 0.08), (-0.38, 0.02, 0.28), s, 0.02)
            add_box(col, (0.20, 0.42, 0.08), (0.38, 0.02, 0.28), s, 0.02)
            add_sph(col, 0.12, (0, -0.22, 0.30), g, sub=2)
        build(nm, _sd)

    # 29-30. Guardian Gold Crystal & Chrome Pinball
    def _gcryst():
        add_cyl(col, 0.38, 0.10, (0, 0, 0.05), m_stone, v=8)
        add_cone(col, 0.28, 0.02, 0.56, (0, 0, 0.66), m_gl_gold, v=6)
        add_cone(col, 0.28, 0.02, 0.36, (0, 0, 0.22), m_gl_gold, v=6, rot=(180, 0, 0))
        add_torus(col, 0.42, 0.03, (0, 0, 0.44), m_gl_cyan, rot=(25, 18, 0))
    build("crystal_core_gold", _gcryst)

    def _pball():
        add_sph(col, 0.38, (0, 0, 0.38), m_chrome, sub=4)
        add_torus(col, 0.39, 0.022, (0, 0, 0.38), m_gl_cyan, rot=(45, 30, 0))
    build("pinball_chrome_ball", _pball)

    # Update manifest.json cleanly
    mpath = SPRITES_DIR / "manifest.json"
    existing = {}
    if mpath.exists():
        try:
            raw = json.loads(mpath.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and "sprites" in raw and isinstance(raw["sprites"], list):
                existing = {k: f"assets/sprites/{k}.png" for k in raw["sprites"]}
            elif isinstance(raw, dict):
                existing = raw
        except Exception:
            existing = {}
    for k in rendered:
        existing[k] = f"assets/sprites/{k}.png"
    mpath.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    print(f"[Studio Sprites] Rendered {len(rendered)} 256x256 Cycles GPU sprites.")
    return rendered


# =============================================================================
# PART B: 18 Bespoke 960x540 Scenic Arena Backdrops
# =============================================================================
def render_all_backdrops() -> list[str]:
    scene, col = fresh_scene(960, 540, transparent=False, samples=32, jpeg=True)
    cam_d = bpy.data.cameras.new("BgCam")
    cam_d.type = "ORTHO"
    cam_d.ortho_scale = 16.0  # spans 16.0 x 9.0 world units
    cam = bpy.data.objects.new("BgCam", cam_d)
    scene.collection.objects.link(cam)
    cam.location = (0.0, 0.0, 12.0)
    cam.rotation_euler = (0.0, 0.0, 0.0)
    scene.camera = cam

    names: list[str] = []

    def bg_stage(name: str, setup_fn) -> None:
        clear_col(col)
        setup_fn()
        render_file(BACKDROPS_DIR / f"{name}.jpg")
        names.append(name)

    def base_plane(mat, z=0.0):
        add_box(col, (17.2, 10.2, 0.2), (0, 0, z - 0.1), mat, bevel=0.0)

    def frame_border(mat, glow_mat=None):
        add_box(col, (16.4, 0.35, 0.35), (0, 4.42, 0.15), mat, 0.05)
        add_box(col, (16.4, 0.35, 0.35), (0, -4.42, 0.15), mat, 0.05)
        add_box(col, (0.35, 9.2, 0.35), (-7.92, 0, 0.15), mat, 0.05)
        add_box(col, (0.35, 9.2, 0.35), (7.92, 0, 0.15), mat, 0.05)
        if glow_mat:
            add_box(col, (15.6, 0.08, 0.08), (0, 4.20, 0.12), glow_mat, 0.01)
            add_box(col, (15.6, 0.08, 0.08), (0, -4.20, 0.12), glow_mat, 0.01)

    # 1. Warm Bistro Timber & Terracotta Floor
    def _bg_bistro():
        m_tile = make_pbr_mat("BistroTile", (0.24, 0.17, 0.13), (0.16, 0.11, 0.09), 0.08, 0.42, noise_scale=6.5, bump_strength=0.14, pattern="brick")
        m_wood = make_pbr_mat("BistroTrim", (0.42, 0.24, 0.12), (0.30, 0.16, 0.08), 0.10, 0.46, pattern="wave", noise_scale=5.0)
        m_brass = make_pbr_mat("BistroBrass", (0.88, 0.66, 0.22), metallic=0.88, roughness=0.22)
        base_plane(m_tile)
        frame_border(m_wood, m_brass)
        add_light(col, "AREA", (-3.5, 1.5, 6.0), 420, (1.0, 0.84, 0.62), size=5.5)
        add_light(col, "AREA", (3.5, -1.5, 6.0), 360, (1.0, 0.88, 0.72), size=5.5)
        add_light(col, "POINT", (0, 0, 4.5), 220, (0.98, 0.72, 0.36), size=2.0)
    bg_stage("bg_bistro", _bg_bistro)

    # 2. Twilight Stone Canal Dockyard
    def _bg_canal():
        m_stone = make_pbr_mat("CanalStone", (0.14, 0.18, 0.24), (0.09, 0.12, 0.17), 0.15, 0.62, noise_scale=7.0, bump_strength=0.22, pattern="brick")
        m_brass = make_pbr_mat("CanalBrass", (0.85, 0.62, 0.18), metallic=0.85, roughness=0.24)
        base_plane(m_stone)
        frame_border(m_stone, m_brass)
        for sx in (-6.5, 0, 6.5):
            for sy in (-3.8, 3.8):
                add_light(col, "POINT", (sx, sy, 2.2), 160, (1.0, 0.76, 0.38), size=1.2)
        add_light(col, "AREA", (0, 0, 7.5), 320, (0.55, 0.82, 1.0), size=9.0)
    bg_stage("bg_canal", _bg_canal)

    # 3. Moonlit Ancient Ruins (mist_ctf)
    def _bg_mist():
        m_ruin = make_pbr_mat("RuinStone", (0.11, 0.15, 0.22), (0.07, 0.10, 0.16), 0.12, 0.68, noise_scale=5.5, bump_strength=0.24, pattern="voronoi")
        m_cyan = make_pbr_mat("RuinCy", (0.12, 0.82, 0.96), emission=(0.10, 0.78, 0.96), emission_strength=1.5, bump_strength=0)
        m_rose = make_pbr_mat("RuinRo", (0.96, 0.20, 0.40), emission=(0.94, 0.18, 0.38), emission_strength=1.5, bump_strength=0)
        base_plane(m_ruin)
        add_torus(col, 2.1, 0.05, (0, 0, 0.05), m_ruin)
        add_torus(col, 1.25, 0.05, (-5.8, 0, 0.06), m_cyan)
        add_torus(col, 1.25, 0.05, (5.8, 0, 0.06), m_rose)
        add_light(col, "AREA", (0, 0, 7.0), 280, (0.62, 0.76, 1.0), size=9.0)
        add_light(col, "POINT", (-6.0, 0, 2.5), 240, (0.16, 0.85, 1.0), size=2.0)
        add_light(col, "POINT", (6.0, 0, 2.5), 240, (1.0, 0.25, 0.45), size=2.0)
    bg_stage("bg_mist_ruins", _bg_mist)

    # 4. Crystalline Subterranean Cavern (cavern_rescue)
    def _bg_cavern():
        m_rock = make_pbr_mat("CavRock", (0.13, 0.12, 0.15), (0.08, 0.07, 0.10), 0.12, 0.76, noise_scale=6.0, bump_strength=0.30, pattern="voronoi")
        m_ore = make_pbr_mat("CavOre", (0.98, 0.62, 0.14), emission=(0.96, 0.56, 0.10), emission_strength=2.2, bump_strength=0)
        m_em = make_pbr_mat("CavEm", (0.14, 0.90, 0.56), emission=(0.12, 0.88, 0.52), emission_strength=2.0, bump_strength=0)
        base_plane(m_rock)
        for lx, ly in ((-6.8, -3.5), (-6.8, 3.5), (6.8, -3.5), (6.8, 3.5), (2.0, 3.8), (-1.5, -3.8)):
            add_sph(col, 0.45, (lx, ly, 0.18), m_em if lx < -4 else m_ore, sub=1, scale=(1.2, 0.8, 0.6))
        add_light(col, "POINT", (-6.2, 0, 3.0), 320, (0.20, 0.96, 0.62), size=2.2)
        add_light(col, "POINT", (4.5, 1.8, 3.5), 280, (1.0, 0.62, 0.20), size=2.2)
        add_light(col, "POINT", (4.5, -2.2, 3.5), 260, (1.0, 0.52, 0.18), size=2.2)
    bg_stage("bg_cavern", _bg_cavern)

    # 5. Sunset Artisan Workshop Tower (nail_and_hammer)
    def _bg_tower():
        m_wall = make_pbr_mat("TowerWall", (0.16, 0.13, 0.19), (0.28, 0.17, 0.18), 0.08, 0.62, noise_scale=3.5, bump_strength=0.12)
        m_beam = make_pbr_mat("TowerBeam", (0.34, 0.20, 0.11), (0.22, 0.12, 0.06), 0.08, 0.58, pattern="wave", noise_scale=5.0)
        m_gold = make_pbr_mat("TowerSun", (1.0, 0.72, 0.30), emission=(1.0, 0.66, 0.24), emission_strength=2.2, bump_strength=0)
        base_plane(m_wall)
        for bx in (-6.0, -2.8, 2.8, 6.0):
            add_box(col, (0.45, 9.2, 0.35), (bx, 0, 0.10), m_beam, 0.04)
        for by in (-2.5, 1.5):
            add_box(col, (16.0, 0.32, 0.22), (0, by, 0.06), m_beam, 0.03)
        add_torus(col, 2.2, 0.08, (0, 2.6, 0.08), m_gold)
        add_light(col, "AREA", (0, 3.8, 5.5), 520, (1.0, 0.72, 0.36), size=6.0)
        add_light(col, "AREA", (-5.0, -2.5, 6.0), 220, (0.35, 0.62, 0.98), size=6.0)
    bg_stage("bg_tower_climb", _bg_tower)

    # 6. Enchanted Botanical Grove (sap_and_match)
    def _bg_botanical():
        m_leaf = make_pbr_mat("BotWall", (0.07, 0.18, 0.13), (0.12, 0.28, 0.17), 0.04, 0.70, noise_scale=4.8, bump_strength=0.18)
        m_bark = make_pbr_mat("BotBark", (0.24, 0.16, 0.10), (0.14, 0.09, 0.06), 0.05, 0.76, pattern="wave", noise_scale=7.0)
        m_sun = make_pbr_mat("BotSun", (0.98, 0.84, 0.32), emission=(0.98, 0.78, 0.24), emission_strength=2.4, bump_strength=0)
        base_plane(m_leaf)
        for bx in (-6.8, -3.6, 3.6, 6.8):
            add_cyl(col, 0.52, 9.5, (bx, 0, 0.12), m_bark, v=14, rot=(90, 0, 0))
        for fx, fy in ((-4.8, 2.4), (4.8, 2.8), (0.0, 3.2), (-2.2, -1.8), (2.4, -2.0)):
            add_sph(col, 0.22, (fx, fy, 0.22), m_sun, sub=2)
        add_light(col, "AREA", (0, 4.0, 6.0), 460, (0.96, 0.94, 0.60), size=7.0)
        add_light(col, "AREA", (0, -3.0, 6.0), 220, (0.24, 0.85, 0.56), size=7.0)
    bg_stage("bg_botanical", _bg_botanical)

    # 7. Cosmic Magnetic Observatory (polarity_twins)
    def _bg_astral():
        m_sky = make_pbr_mat("AstSky", (0.06, 0.08, 0.18), (0.12, 0.09, 0.26), 0.18, 0.42, noise_scale=3.5, bump_strength=0.06)
        m_brass = make_pbr_mat("AstBrass", (0.86, 0.68, 0.24), metallic=0.92, roughness=0.20)
        m_glow = make_pbr_mat("AstGl", (0.48, 0.56, 1.0), emission=(0.45, 0.54, 1.0), emission_strength=2.0, bump_strength=0)
        base_plane(m_sky)
        for rad in (1.8, 3.2, 4.8):
            add_torus(col, rad, 0.055, (0, 0.2, 0.08), m_brass, seg=48)
        add_torus(col, 3.9, 0.03, (0, 0.2, 0.10), m_glow, seg=48)
        add_light(col, "POINT", (-4.5, 1.0, 3.5), 260, (0.98, 0.30, 0.52), size=2.0)
        add_light(col, "POINT", (4.5, 1.0, 3.5), 260, (0.18, 0.82, 1.0), size=2.0)
        add_light(col, "AREA", (0, 0, 7.5), 240, (0.68, 0.62, 1.0), size=7.0)
    bg_stage("bg_astral", _bg_astral)

    # 8. Split Fire & Frost Sanctuary (fire_frost_temple)
    def _bg_temple():
        m_fire = make_pbr_mat("TmpFire", (0.24, 0.10, 0.09), (0.14, 0.06, 0.06), 0.10, 0.64, pattern="brick", noise_scale=5.0, bump_strength=0.18)
        m_ice = make_pbr_mat("TmpIce", (0.09, 0.18, 0.26), (0.14, 0.28, 0.38), 0.18, 0.24, coat=0.7, pattern="voronoi", noise_scale=5.0, bump_strength=0.14)
        add_box(col, (8.6, 10.2, 0.2), (-4.2, 0, -0.1), m_fire, 0.0)
        add_box(col, (8.6, 10.2, 0.2), (4.2, 0, -0.1), m_ice, 0.0)
        add_light(col, "AREA", (-4.5, 1.5, 5.5), 420, (1.0, 0.45, 0.18), size=5.5)
        add_light(col, "AREA", (4.5, 1.5, 5.5), 420, (0.35, 0.88, 1.0), size=5.5)
    bg_stage("bg_temple", _bg_temple)

    # 9. Sunlit Battle-Royale Forest Clearing (suroi_duel)
    def _bg_meadow():
        m_grass = make_pbr_mat("MdwGrass", (0.15, 0.34, 0.16), (0.22, 0.44, 0.18), 0.02, 0.82, noise_scale=6.5, bump_strength=0.22)
        m_dirt = make_pbr_mat("MdwDirt", (0.36, 0.26, 0.16), (0.28, 0.20, 0.12), 0.02, 0.86, noise_scale=8.0, bump_strength=0.20)
        base_plane(m_grass)
        add_box(col, (16.0, 1.4, 0.03), (0, 0, 0.01), m_dirt, 0.01)
        add_box(col, (1.4, 9.2, 0.03), (0, 0, 0.01), m_dirt, 0.01)
        add_light(col, "SUN", (0, 0, 10), 2.6, (1.0, 0.94, 0.78), rot=(32, -24, 18))
        add_light(col, "AREA", (-4, 2, 7), 220, (0.65, 0.90, 0.72), size=8.0)
    bg_stage("bg_meadow_br", _bg_meadow)

    # 10. Miniature Oak & Cork Tabletop (ricochet_tanks)
    def _bg_tank_table():
        m_oak = make_pbr_mat("TnkOak", (0.36, 0.25, 0.15), (0.26, 0.17, 0.10), 0.06, 0.54, pattern="wave", noise_scale=4.5, bump_strength=0.14)
        m_rim = make_pbr_mat("TnkRim", (0.22, 0.14, 0.08), (0.15, 0.09, 0.05), 0.12, 0.48)
        m_brass = make_pbr_mat("TnkBrass", (0.90, 0.70, 0.24), metallic=0.90, roughness=0.20)
        base_plane(m_oak)
        frame_border(m_rim, m_brass)
        add_light(col, "AREA", (-2.5, 2.5, 7.5), 480, (1.0, 0.92, 0.78), size=7.0)
        add_light(col, "AREA", (4.5, -2.5, 7.0), 260, (0.72, 0.84, 1.0), size=6.0)
    bg_stage("bg_tank_table", _bg_tank_table)

    # 11. Moonlit Arcane Courtyard (knights_archers)
    def _bg_court():
        m_fl = make_pbr_mat("CrtStone", (0.12, 0.16, 0.22), (0.08, 0.11, 0.16), 0.10, 0.65, pattern="brick", noise_scale=5.5, bump_strength=0.20)
        m_gold = make_pbr_mat("CrtRune", (0.98, 0.76, 0.22), metallic=0.6, roughness=0.2, emission=(0.98, 0.72, 0.18), emission_strength=1.4, bump_strength=0)
        base_plane(m_fl)
        for rad in (1.4, 2.6, 3.8):
            add_torus(col, rad, 0.035, (0, 0, 0.04), m_gold, seg=48)
        add_light(col, "POINT", (0, 0, 3.5), 340, (1.0, 0.84, 0.42), size=2.0)
        add_light(col, "AREA", (0, 0, 8.0), 260, (0.50, 0.72, 1.0), size=9.0)
    bg_stage("bg_crystal_court", _bg_court)

    # 12. Cyber Neon Air Hockey Table (neon_air_hockey)
    def _bg_hockey():
        m_glass = make_pbr_mat("HckDeck", (0.05, 0.09, 0.16), (0.08, 0.14, 0.24), 0.45, 0.16, coat=0.95, noise_scale=12.0, bump_strength=0.03)
        m_metal = make_pbr_mat("HckRail", (0.20, 0.25, 0.34), metallic=0.88, roughness=0.22)
        m_cy = make_pbr_mat("HckCy", (0.14, 0.88, 1.0), emission=(0.14, 0.88, 1.0), emission_strength=2.6, bump_strength=0)
        m_ro = make_pbr_mat("HckRo", (1.0, 0.24, 0.44), emission=(1.0, 0.24, 0.44), emission_strength=2.6, bump_strength=0)
        base_plane(m_glass)
        frame_border(m_metal)
        add_box(col, (7.6, 0.09, 0.08), (-3.9, 4.18, 0.10), m_cy, 0.01)
        add_box(col, (7.6, 0.09, 0.08), (-3.9, -4.18, 0.10), m_cy, 0.01)
        add_box(col, (7.6, 0.09, 0.08), (3.9, 4.18, 0.10), m_ro, 0.01)
        add_box(col, (7.6, 0.09, 0.08), (3.9, -4.18, 0.10), m_ro, 0.01)
        add_torus(col, 1.8, 0.04, (0, 0, 0.04), m_cy, seg=48)
        add_light(col, "AREA", (-4.5, 0, 6.0), 320, (0.25, 0.86, 1.0), size=5.0)
        add_light(col, "AREA", (4.5, 0, 6.0), 320, (1.0, 0.32, 0.52), size=5.0)
    bg_stage("bg_air_hockey", _bg_hockey)

    # 13. Alpine Sunset Cliffside (tether_climbers)
    def _bg_alpine():
        m_cliff = make_pbr_mat("AlpRock", (0.20, 0.22, 0.30), (0.34, 0.24, 0.28), 0.05, 0.82, pattern="voronoi", noise_scale=4.2, bump_strength=0.35)
        base_plane(m_cliff)
        for rx, ry, sc in ((-6.6, 2.2, (1.8, 3.0, 0.4)), (6.6, -1.8, (1.8, 3.2, 0.4)), (-5.8, -3.2, (1.5, 2.2, 0.3)), (6.0, 3.0, (1.5, 2.4, 0.3))):
            add_sph(col, 1.0, (rx, ry, 0.1), m_cliff, sub=2, scale=sc)
        add_light(col, "AREA", (4.0, 4.2, 5.5), 480, (1.0, 0.64, 0.38), size=7.0)
        add_light(col, "AREA", (-5.0, -3.5, 6.0), 260, (0.38, 0.58, 0.98), size=7.0)
    bg_stage("bg_alpine_cliff", _bg_alpine)

    # 14. Retro-Futuristic Chrome Pinball Cabinet (pinball_coop)
    def _bg_pinball():
        m_deck = make_pbr_mat("PinDeck", (0.08, 0.09, 0.20), (0.16, 0.10, 0.28), 0.40, 0.18, coat=0.90, noise_scale=5.0, bump_strength=0.04)
        m_cy = make_pbr_mat("PinCy", (0.16, 0.92, 1.0), emission=(0.16, 0.92, 1.0), emission_strength=2.5, bump_strength=0)
        m_gold = make_pbr_mat("PinGd", (1.0, 0.78, 0.20), emission=(1.0, 0.74, 0.16), emission_strength=2.2, bump_strength=0)
        base_plane(m_deck)
        for rad in (1.4, 2.8, 4.2):
            add_torus(col, rad, 0.03, (0, 0.6, 0.04), m_gold if rad == 2.8 else m_cy, seg=48)
        add_light(col, "AREA", (0, 2.5, 6.0), 380, (0.42, 0.78, 1.0), size=6.0)
        add_light(col, "AREA", (0, -2.5, 6.0), 340, (1.0, 0.36, 0.68), size=6.0)
    bg_stage("bg_pinball", _bg_pinball)

    # 15. Obsidian Optics Lab (prism_heist_25d)
    def _bg_prism():
        m_obs = make_pbr_mat("PrsObs", (0.07, 0.09, 0.14), (0.11, 0.14, 0.21), 0.55, 0.20, coat=0.85, pattern="brick", noise_scale=6.0, bump_strength=0.06)
        m_brass = make_pbr_mat("PrsBr", (0.88, 0.68, 0.24), metallic=0.92, roughness=0.20)
        base_plane(m_obs)
        frame_border(m_obs, m_brass)
        add_torus(col, 2.5, 0.04, (0, 0, 0.04), m_brass, seg=48)
        add_light(col, "AREA", (-4.0, 0, 6.5), 340, (0.28, 0.88, 1.0), size=6.0)
        add_light(col, "AREA", (4.0, 0, 6.5), 320, (1.0, 0.82, 0.42), size=6.0)
    bg_stage("bg_prism_lab", _bg_prism)

    # 16. Golden-Hour Shepherd Pasture (shepherd_pasture)
    def _bg_pasture():
        m_turf = make_pbr_mat("PasGrass", (0.18, 0.42, 0.16), (0.28, 0.52, 0.18), 0.02, 0.80, noise_scale=5.5, bump_strength=0.20)
        m_wood = make_pbr_mat("PasFence", (0.48, 0.32, 0.16), (0.34, 0.22, 0.10), 0.04, 0.64, pattern="wave")
        base_plane(m_turf)
        frame_border(m_wood)
        add_light(col, "SUN", (0, 0, 10), 3.0, (1.0, 0.90, 0.68), rot=(36, -28, 24))
        add_light(col, "AREA", (0, 0, 8.0), 240, (0.72, 0.94, 0.72), size=9.0)
    bg_stage("bg_pasture", _bg_pasture)

    # 17. Highland Fortress Valley (coop_bastion_td)
    def _bg_bastion():
        m_val = make_pbr_mat("BstVal", (0.11, 0.24, 0.18), (0.16, 0.30, 0.22), 0.04, 0.76, noise_scale=5.0, bump_strength=0.22)
        m_cliff = make_pbr_mat("BstClf", (0.22, 0.25, 0.30), (0.14, 0.16, 0.20), 0.10, 0.72, pattern="voronoi", noise_scale=6.0)
        base_plane(m_val)
        frame_border(m_cliff)
        add_light(col, "SUN", (0, 0, 10), 2.4, (1.0, 0.90, 0.76), rot=(38, -22, 15))
        add_light(col, "POINT", (6.2, 0, 3.0), 280, (1.0, 0.78, 0.32), size=2.0)
    bg_stage("bg_bastion_td", _bg_bastion)

    # 18. Holographic Tactical War-Room (frontline_hex & drone_swarm_cmd)
    def _bg_war_room():
        m_obs = make_pbr_mat("WarObs", (0.05, 0.08, 0.14), (0.09, 0.13, 0.21), 0.50, 0.26, coat=0.7, noise_scale=8.0, bump_strength=0.05)
        m_ring = make_pbr_mat("WarRing", (0.18, 0.78, 0.96), emission=(0.14, 0.72, 0.92), emission_strength=1.4, bump_strength=0)
        m_brass = make_pbr_mat("WarBr", (0.86, 0.66, 0.24), metallic=0.90, roughness=0.22)
        base_plane(m_obs)
        frame_border(m_obs, m_brass)
        for rad in (2.2, 4.0):
            add_torus(col, rad, 0.025, (0, 0, 0.04), m_ring, seg=48)
        add_light(col, "AREA", (-4.5, 0, 7.0), 280, (0.24, 0.82, 1.0), size=6.0)
        add_light(col, "AREA", (4.5, 0, 7.0), 260, (1.0, 0.34, 0.50), size=6.0)
    bg_stage("bg_war_room", _bg_war_room)

    print(f"[Studio Backdrops] Rendered {len(names)} 960x540 Cycles GPU backdrops.")
    return names


# =============================================================================
# PART C: 6 Seamless 256x256 FPV Raycast Wall Textures + 4 512x512 3D Arena Textures
# =============================================================================
def render_all_textures() -> list[str]:
    names: list[str] = []

    # C1: 256x256 Raycast Wall Textures (PNG)
    scene, col = fresh_scene(256, 256, transparent=False, samples=32, jpeg=False)
    cam_d = bpy.data.cameras.new("TexCam")
    cam_d.type = "ORTHO"
    cam_d.ortho_scale = 2.0
    cam = bpy.data.objects.new("TexCam", cam_d)
    scene.collection.objects.link(cam)
    cam.location = (0.0, 0.0, 4.0)
    cam.rotation_euler = (0.0, 0.0, 0.0)
    scene.camera = cam

    def make_tex(name: str, out_dir: Path, ext: str, fn) -> None:
        clear_col(col)
        add_light(col, "AREA", (0.5, 0.8, 3.0), 140, (1.0, 0.96, 0.90), size=2.4)
        add_light(col, "AREA", (-0.8, -0.6, 2.8), 90, (0.65, 0.85, 1.0), size=2.4)
        fn()
        out = out_dir / f"{name}.{ext}"
        render_file(out)
        names.append(out.name)

    m_sl = make_pbr_mat("WSl", (0.20, 0.26, 0.36), (0.14, 0.18, 0.26), 0.78, 0.28, noise_scale=9.0, bump_strength=0.14)
    m_dk = make_pbr_mat("WDk", (0.10, 0.13, 0.20), (0.07, 0.09, 0.14), 0.72, 0.36, noise_scale=12.0, bump_strength=0.10)
    m_cy = make_pbr_mat("WCy", (0.16, 0.92, 1.0), emission=(0.14, 0.90, 1.0), emission_strength=3.6, bump_strength=0)
    m_ro = make_pbr_mat("WRo", (1.0, 0.20, 0.36), emission=(1.0, 0.18, 0.34), emission_strength=4.0, bump_strength=0)
    m_gd = make_pbr_mat("WGd", (0.96, 0.76, 0.20), metallic=0.88, roughness=0.20, emission=(0.96, 0.70, 0.16), emission_strength=1.4, bump_strength=0.04)
    m_rk = make_pbr_mat("WRk", (0.14, 0.18, 0.24), (0.09, 0.11, 0.16), 0.08, 0.78, pattern="voronoi", noise_scale=7.0, bump_strength=0.35)
    m_am = make_pbr_mat("WAm", (0.68, 0.26, 0.98), emission=(0.56, 0.20, 0.92), emission_strength=2.4, bump_strength=0.08)

    # 1. tex_wall_scifi
    def _w_scifi():
        add_box(col, (2.2, 2.2, 0.1), (0, 0, -0.05), m_dk, 0.0)
        for px in (-0.52, 0.52):
            for py in (-0.52, 0.52):
                add_box(col, (0.88, 0.88, 0.08), (px, py, 0.04), m_sl, 0.03)
        add_box(col, (2.0, 0.10, 0.06), (0, 0, 0.08), m_cy, 0.01)
        for rx in (-0.85, 0.85):
            for ry in (-0.85, 0.85):
                add_cyl(col, 0.05, 0.08, (rx, ry, 0.08), m_gd, v=12)
    make_tex("tex_wall_scifi", TEXTURES_DIR, "png", _w_scifi)

    # 2. tex_wall_neon
    def _w_neon():
        add_box(col, (2.2, 2.2, 0.1), (0, 0, -0.05), m_dk, 0.0)
        for px in (-0.65, 0.0, 0.65):
            add_cyl(col, 0.10, 2.0, (px, 0, 0.08), m_cy if px == 0 else m_gd, v=16, rot=(90, 0, 0))
        for py in (-0.6, 0.6):
            add_box(col, (2.0, 0.18, 0.14), (0, py, 0.08), m_sl, 0.02)
    make_tex("tex_wall_neon", TEXTURES_DIR, "png", _w_neon)

    # 3. tex_wall_gate (laser barrier)
    def _w_gate():
        add_box(col, (2.2, 2.2, 0.1), (0, 0, -0.05), m_dk, 0.0)
        add_box(col, (0.28, 2.0, 0.14), (-0.86, 0, 0.08), m_sl, 0.02)
        add_box(col, (0.28, 2.0, 0.14), (0.86, 0, 0.08), m_sl, 0.02)
        for py in (-0.68, -0.34, 0.0, 0.34, 0.68):
            add_cyl(col, 0.045, 1.6, (0, py, 0.09), m_ro, v=12, rot=(0, 90, 0))
    make_tex("tex_wall_gate", TEXTURES_DIR, "png", _w_gate)

    # 4. tex_wall_vault
    def _w_vault():
        add_box(col, (2.2, 2.2, 0.1), (0, 0, -0.05), m_sl, 0.0)
        add_torus(col, 0.68, 0.08, (0, 0, 0.08), m_gd, seg=32)
        add_cyl(col, 0.56, 0.08, (0, 0, 0.05), m_dk, v=24)
        for ang in (0, 60, 120):
            add_box(col, (1.1, 0.08, 0.06), (0, 0, 0.11), m_gd, 0.01, (0, 0, ang))
    make_tex("tex_wall_vault", TEXTURES_DIR, "png", _w_vault)

    # 5. tex_wall_cave
    def _w_cave():
        add_box(col, (2.2, 2.2, 0.1), (0, 0, -0.05), m_rk, 0.0)
        rng = random.Random(42)
        for _ in range(14):
            add_sph(col, rng.uniform(0.18, 0.36), (rng.uniform(-0.85, 0.85), rng.uniform(-0.85, 0.85), 0.02), m_rk, sub=1, scale=(1.2, 0.85, 0.45))
        for cx, cy in ((-0.4, 0.3), (0.35, -0.25), (0.05, 0.65)):
            add_sph(col, 0.12, (cx, cy, 0.12), m_cy, sub=1, scale=(1.8, 0.4, 0.4), rot=(0, 0, 35))
    make_tex("tex_wall_cave", TEXTURES_DIR, "png", _w_cave)

    # 6. tex_wall_crystal
    def _w_crystal():
        add_box(col, (2.2, 2.2, 0.1), (0, 0, -0.05), m_rk, 0.0)
        for cx, cy, mat in ((-0.45, -0.35, m_am), (0.42, 0.25, m_cy), (0.0, 0.0, m_am), (-0.3, 0.5, m_cy), (0.45, -0.45, m_cy)):
            add_cone(col, 0.22, 0.02, 0.52, (cx, cy, 0.12), mat, v=6, rot=(25, -20, cx * 90))
    make_tex("tex_wall_crystal", TEXTURES_DIR, "png", _w_crystal)

    # C2: 512x512 3D Arena Floor PBR Textures (JPEG)
    scene, col = fresh_scene(512, 512, transparent=False, samples=32, jpeg=True)
    cam_d = bpy.data.cameras.new("Tex3DCam")
    cam_d.type = "ORTHO"
    cam_d.ortho_scale = 4.0
    cam = bpy.data.objects.new("Tex3DCam", cam_d)
    scene.collection.objects.link(cam)
    cam.location = (0.0, 0.0, 6.0)
    cam.rotation_euler = (0.0, 0.0, 0.0)
    scene.camera = cam

    def make_3d_tex(name: str, fn) -> None:
        clear_col(col)
        add_light(col, "AREA", (0.8, 1.2, 5.0), 320, (1.0, 0.96, 0.90), size=4.5)
        add_light(col, "AREA", (-1.2, -0.8, 4.5), 200, (0.72, 0.88, 1.0), size=4.5)
        fn()
        out = TEXTURES_DIR / f"{name}.jpg"
        render_file(out)
        GODOT_TEX_DIR.mkdir(parents=True, exist_ok=True)
        (GODOT_TEX_DIR / f"{name}.jpg").write_bytes(out.read_bytes())
        names.append(out.name)

    # 1. tex_sumo_deck (Sky Sumo brushed titanium hex deck + glowing gold/cyan Dohyo rings)
    def _t_sumo():
        m_ti = make_pbr_mat("SumoTi", (0.20, 0.25, 0.34), (0.14, 0.18, 0.26), 0.78, 0.28, pattern="voronoi", noise_scale=7.0, bump_strength=0.10)
        m_gd = make_pbr_mat("SumoGd", (0.98, 0.78, 0.20), metallic=0.85, roughness=0.18, emission=(0.98, 0.74, 0.16), emission_strength=2.2, bump_strength=0)
        m_cy = make_pbr_mat("SumoCy", (0.18, 0.92, 1.0), emission=(0.16, 0.90, 1.0), emission_strength=2.6, bump_strength=0)
        add_box(col, (4.4, 4.4, 0.1), (0, 0, -0.05), m_ti, 0.0)
        add_torus(col, 1.55, 0.045, (0, 0, 0.04), m_cy, seg=48)
        add_torus(col, 0.95, 0.035, (0, 0, 0.04), m_gd, seg=48)
        add_torus(col, 0.28, 0.03, (0, 0, 0.04), m_cy, seg=32)
        for ang in (0, 60, 120):
            add_box(col, (3.6, 0.03, 0.02), (0, 0, 0.02), m_gd, 0.0, (0, 0, ang))
    make_3d_tex("tex_sumo_deck", _t_sumo)

    # 2. tex_soccer_turf (Vibrant mowed emerald stadium pitch + crisp glowing field lines)
    def _t_turf():
        m_g1 = make_pbr_mat("Turf1", (0.09, 0.42, 0.20), (0.07, 0.34, 0.16), 0.02, 0.78, noise_scale=18.0, bump_strength=0.16)
        m_g2 = make_pbr_mat("Turf2", (0.13, 0.49, 0.24), (0.10, 0.40, 0.19), 0.02, 0.78, noise_scale=18.0, bump_strength=0.16)
        m_ln = make_pbr_mat("TurfLine", (0.92, 0.98, 1.0), emission=(0.82, 0.96, 1.0), emission_strength=1.4, bump_strength=0)
        for i in range(8):
            add_box(col, (0.52, 4.4, 0.08), (-1.75 + i * 0.50, 0, -0.04), m_g1 if i % 2 == 0 else m_g2, 0.0)
        add_box(col, (0.05, 4.0, 0.02), (0, 0, 0.015), m_ln, 0.0)
        add_torus(col, 0.62, 0.028, (0, 0, 0.02), m_ln, seg=48)
        add_box(col, (3.85, 0.04, 0.02), (0, 1.88, 0.015), m_ln, 0.0)
        add_box(col, (3.85, 0.04, 0.02), (0, -1.88, 0.015), m_ln, 0.0)
    make_3d_tex("tex_soccer_turf", _t_turf)

    # 3. tex_canyon_deck (Warm sandstone desert canyon + industrial deck plates)
    def _t_canyon():
        m_sand = make_pbr_mat("CanSand", (0.48, 0.26, 0.15), (0.34, 0.17, 0.10), 0.04, 0.84, pattern="voronoi", noise_scale=6.0, bump_strength=0.28)
        m_grate = make_pbr_mat("CanGrate", (0.24, 0.28, 0.34), (0.16, 0.20, 0.26), 0.82, 0.34, pattern="brick", noise_scale=10.0)
        add_box(col, (4.4, 4.4, 0.1), (0, 0, -0.05), m_sand, 0.0)
        add_box(col, (1.1, 3.6, 0.04), (-1.2, 0, 0.02), m_grate, 0.02)
        add_box(col, (1.1, 3.6, 0.04), (1.2, 0, 0.02), m_grate, 0.02)
    make_3d_tex("tex_canyon_deck", _t_canyon)

    # 4. tex_voxel_grass (Stylized lush sunlit emerald island grass with clover & pebbles)
    def _t_vgrass():
        m_vg = make_pbr_mat("VoxGr", (0.18, 0.56, 0.22), (0.28, 0.66, 0.24), 0.02, 0.76, noise_scale=8.0, bump_strength=0.22)
        m_fl = make_pbr_mat("VoxFl", (0.98, 0.88, 0.34), emission=(0.98, 0.84, 0.26), emission_strength=0.8, bump_strength=0)
        m_st = make_pbr_mat("VoxSt", (0.58, 0.60, 0.62), (0.42, 0.44, 0.48), 0.05, 0.75)
        add_box(col, (4.4, 4.4, 0.1), (0, 0, -0.05), m_vg, 0.0)
        rng = random.Random(7)
        for _ in range(24):
            add_sph(col, rng.uniform(0.05, 0.12), (rng.uniform(-1.8, 1.8), rng.uniform(-1.8, 1.8), 0.02), m_st if rng.random() > 0.4 else m_fl, sub=1, scale=(1.2, 1.0, 0.35))
    make_3d_tex("tex_voxel_grass", _t_vgrass)

    print(f"[Studio Textures] Rendered {len(names)} PBR textures.")
    return names


def main() -> None:
    t0 = time.time()
    raw_argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    only = set(raw_argv)
    if not only or "--sprites" in only:
        render_all_studio_sprites()
    if not only or "--backdrops" in only:
        render_all_backdrops()
    if not only or "--textures" in only:
        render_all_textures()
    print(f"[Studio Pipeline] ALL DONE in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
