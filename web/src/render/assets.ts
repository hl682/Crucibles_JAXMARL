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
            this.map.set(key, this.fallbackTex);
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
