/**
 * PixiJS v8 Asset Preloader for Blender 45-deg 3D-to-2D Sprites & PixelLab 4-Dir Characters.
 * Strictly follows pixijs-skills: Assets.load() completes before any Sprite creation.
 */

import { Assets, Graphics, Renderer, Texture } from "pixi.js";

export const BLENDER_SPRITE_KEYS = [
  "tile_floor_foundry",
  "tile_floor_arena",
  "tile_wall_foundry",
  "belt_east_0",
  "belt_east_1",
  "belt_south_0",
  "belt_south_1",
  "belt_north_0",
  "belt_north_1",
  "diverter_gate_0",
  "diverter_gate_1",
  "extractor_cobalt",
  "extractor_ruby",
  "cutter_cobalt",
  "cutter_ruby",
  "tray_buffer",
  "prism_infuser",
  "dispatch_pod",
  "delivery_chute",
  "incinerator",
  "overdrive_pad",
  "item_raw_cobalt",
  "item_raw_ruby",
  "item_cut_cobalt",
  "item_cut_ruby",
  "item_prism_cobalt",
  "item_prism_ruby",
  "item_fusion_core",
  "dispenser_volt",
  "dispenser_cryo",
  "dispenser_holo",
  "packing_bench",
  "relay_counter",
  "emp_pad",
  "patrol_drone",
  "c_item_volt",
  "c_item_cryo",
  "c_item_holo",
  "c_parcel_cyan",
  "c_parcel_violet",
  "c_parcel_amber",

  // Blast Arena (7 sprites)
  "tile_floor_blast",
  "wall_indestructible",
  "block_destructible",
  "bomb_ticking",
  "powerup_range",
  "powerup_bomb",
  "powerup_speed",

  // LiDAR Arena (5 sprites)
  "arena_boundary_node",
  "kinetic_drone_p1",
  "kinetic_drone_p2",
  "energy_core",
  "turret_obstacle",

  // Space Tug (5 sprites)
  "space_tug_p1",
  "space_tug_p2",
  "heavy_asteroid",
  "space_debris",
  "warp_gate",

  // Stealth Command (5 sprites)
  "mineral_node_cyan",
  "mineral_node_gold",
  "radar_beacon",
  "sentry_patrol",
  "base_depot",

  // 32-Game Suite Extra Blender Sprites (20 sprites)
  "pot_stove",
  "chop_board",
  "canal_boat",
  "lock_gate",
  "iron_nail",
  "war_hammer",
  "magnet_red",
  "magnet_blue",
  "sheep_white",
  "sheep_gold",
  "mirror_prism",
  "battle_tank_p1",
  "battle_tank_p2",
  "flag_cyan",
  "flag_rose",
  "o2_canister",
  "tower_ice",
  "tower_fire",
  "pinball_bumper",
  "loot_crate",
] as const;

export const CHARACTER_IDS = [
  "engineer_p1",
  "engineer_p2",
  "courier_p1",
  "courier_p2",
] as const;

export const CARDINAL_DIRS = ["south", "north", "east", "west"] as const;

export class AtlasBank {
  private map = new Map<string, Texture>();
  private fallbackTex: Texture = Texture.WHITE;

  public async loadAll(renderer: Renderer): Promise<void> {
    // Generate a clean procedural fallback badge texture in case an optional file is absent
    const g = new Graphics().roundRect(0, 0, 64, 64, 16).fill(0x2ce8f5).stroke({ color: 0x0b1220, width: 4 });
    this.fallbackTex = renderer.generateTexture(g);
    g.destroy();

    const loadPromises: Array<Promise<void>> = [];

    for (const key of BLENDER_SPRITE_KEYS) {
      const url = `./assets/sprites/${key}.png`;
      loadPromises.push(
        Assets.load<Texture>(url)
          .then((tex) => {
            tex.source.scaleMode = "linear";
            this.map.set(key, tex);
          })
          .catch(() => {
            this.map.set(key, this.makeProceduralBadge(renderer, key));
          }),
      );
    }

    for (const cid of CHARACTER_IDS) {
      for (const dir of CARDINAL_DIRS) {
        const key = `${cid}_${dir}`;
        const url = `./assets/characters/${key}.png`;
        loadPromises.push(
          Assets.load<Texture>(url)
            .then((tex) => {
              // Crisp pixel art scaling on PixelLab character sprites!
              tex.source.scaleMode = "nearest";
              this.map.set(key, tex);
            })
            .catch(() => {
              this.map.set(key, this.makeProceduralHero(renderer, cid, dir));
            }),
        );
      }
    }

    await Promise.all(loadPromises);
  }

  public makeProceduralBadge(renderer: Renderer, key: string): Texture {
    const g = new Graphics();
    const w = 64;
    const h = 64;

    if (key === "bomb_ticking") {
      g.circle(32, 36, 22).fill(0x18181b).stroke({ color: 0x3f3f46, width: 2 });
      g.rect(29, 10, 6, 8).fill(0x71717a);
      g.circle(32, 8, 4).fill(0xf97316); // fuse flame
    } else if (key === "block_destructible") {
      g.roundRect(4, 4, 56, 56, 6).fill(0x78350f).stroke({ color: 0xb45309, width: 3 });
      g.poly([4, 4, 60, 60]).stroke({ color: 0x92400e, width: 2 });
      g.poly([60, 4, 4, 60]).stroke({ color: 0x92400e, width: 2 });
    } else if (key === "wall_indestructible") {
      g.roundRect(4, 4, 56, 56, 6).fill(0x334155).stroke({ color: 0x64748b, width: 3 });
      g.rect(10, 10, 20, 20).fill(0x1e293b);
      g.rect(34, 34, 20, 20).fill(0x1e293b);
    } else if (key === "tile_floor_blast") {
      g.rect(0, 0, w, h).fill(0x0f172a).stroke({ color: 0x1e293b, width: 1 });
    } else if (key === "powerup_bomb") {
      g.circle(32, 32, 26).fill(0x0284c7).stroke({ color: 0x38bdf8, width: 3 });
      g.circle(32, 34, 12).fill(0xfacc15);
    } else if (key === "powerup_range") {
      g.circle(32, 32, 26).fill(0xe11d48).stroke({ color: 0xfb7185, width: 3 });
      g.star(32, 32, 5, 14, 7).fill(0xfef08a);
    } else if (key === "powerup_speed") {
      g.circle(32, 32, 26).fill(0x059669).stroke({ color: 0x34d399, width: 3 });
      g.poly([34, 16, 22, 34, 32, 34, 30, 48, 42, 30, 32, 30]).fill(0xfef08a);
    } else if (key === "kinetic_drone_p1") {
      g.poly([54, 32, 14, 16, 22, 32, 14, 48]).fill(0x06b6d4).stroke({ color: 0x22d3ee, width: 2 });
      g.circle(28, 32, 6).fill(0xffffff);
    } else if (key === "kinetic_drone_p2") {
      g.poly([54, 32, 14, 16, 22, 32, 14, 48]).fill(0xf43f5e).stroke({ color: 0xfb7185, width: 2 });
      g.circle(28, 32, 6).fill(0xffffff);
    } else if (key === "energy_core") {
      g.circle(32, 32, 20).fill({ color: 0xfacc15, alpha: 0.3 }).stroke({ color: 0xfef08a, width: 4 });
      g.circle(32, 32, 10).fill(0xf59e0b);
    } else if (key === "turret_obstacle") {
      g.circle(32, 32, 26).fill(0x475569).stroke({ color: 0x94a3b8, width: 4 });
      g.circle(32, 32, 14).fill(0x0f172a);
    } else if (key === "space_tug_p1") {
      g.roundRect(14, 14, 36, 36, 8).fill(0x0284c7).stroke({ color: 0x38bdf8, width: 3 });
      g.circle(42, 32, 6).fill(0x67e8f9); // cockpit
      g.rect(8, 26, 8, 12).fill(0xf97316); // thruster nozzle
    } else if (key === "space_tug_p2") {
      g.roundRect(14, 14, 36, 36, 8).fill(0xd97706).stroke({ color: 0xfbbf24, width: 3 });
      g.circle(42, 32, 6).fill(0xfef08a);
      g.rect(8, 26, 8, 12).fill(0x38bdf8);
    } else if (key === "heavy_asteroid") {
      g.circle(32, 32, 28).fill(0x57534e).stroke({ color: 0xa8a29e, width: 4 });
      g.circle(24, 24, 7).fill(0x44403c);
      g.circle(40, 36, 9).fill(0x292524);
    } else if (key === "warp_gate") {
      g.circle(32, 32, 28).fill({ color: 0x06b6d4, alpha: 0.25 }).stroke({ color: 0x22d3ee, width: 4 });
      g.circle(32, 32, 18).stroke({ color: 0xa855f7, width: 3 });
      g.circle(32, 32, 8).fill(0xec4899);
    } else if (key === "mineral_node_cyan") {
      g.poly([32, 8, 48, 24, 44, 52, 20, 52, 16, 24]).fill(0x06b6d4).stroke({ color: 0x67e8f9, width: 2 });
    } else if (key === "mineral_node_gold") {
      g.poly([32, 8, 48, 24, 44, 52, 20, 52, 16, 24]).fill(0xeab308).stroke({ color: 0xfef08a, width: 2 });
    } else if (key === "base_depot") {
      g.roundRect(6, 6, 52, 52, 10).fill(0x1e293b).stroke({ color: 0x38bdf8, width: 3 });
      g.circle(32, 32, 14).stroke({ color: 0x22d3ee, width: 2 });
    } else {
      g.roundRect(0, 0, w, h, 14).fill(0x2ce8f5).stroke({ color: 0x0b1220, width: 4 });
    }

    const tex = renderer.generateTexture(g);
    g.destroy();
    return tex;
  }

  private makeProceduralHero(renderer: Renderer, cid: string, dir: string): Texture {
    const primary = cid.includes("p1") ? 0x22d3ee : 0xfb7185;
    const accent = cid.includes("courier") ? 0xfacc15 : 0xfbbf24;
    const g = new Graphics();
    g.circle(32, 36, 20).fill(primary).stroke({ color: 0x090d16, width: 4 });
    const vx = dir === "east" ? 38 : dir === "west" ? 26 : 32;
    const vy = dir === "north" ? 26 : 34;
    if (dir !== "north") {
      g.roundRect(vx - 10, vy - 5, 20, 9, 4).fill(accent).stroke({ color: 0x090d16, width: 2 });
    }
    const tex = renderer.generateTexture(g);
    g.destroy();
    return tex;
  }

  public tex(key: string): Texture {
    return this.map.get(key) ?? this.fallbackTex;
  }

  public charTex(cid: (typeof CHARACTER_IDS)[number], actionDir: number): Texture {
    // ACTION_UP=1 -> north, ACTION_DOWN=2 -> south, ACTION_LEFT=3 -> west, ACTION_RIGHT=4 -> east
    const dir =
      actionDir === 1 ? "north" : actionDir === 3 ? "west" : actionDir === 4 ? "east" : "south";
    return this.tex(`${cid}_${dir}`);
  }
}
