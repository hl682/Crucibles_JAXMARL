/**
 * PixiJS v8 Studio Asset Preloader for Crucibles_JAXMARL v2.2:
 * - 112 Blender 4.2 LTS Cycles 45-deg / studio sprites (PNG RGBA)
 * - 18 RTX 5090 Cycles 960x540 scenic arena backdrops (JPG)
 * - 6 seamless 256x256 FPV raycast wall textures (HTMLImageElement for UV column slicing)
 * - 4x4 PixelLab 4-dir flagship characters
 */

import { Assets, Graphics, Renderer, Sprite, Texture } from "pixi.js";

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

  // Studio Edition v2.2 — 30 RTX 5090 256x256 Hero & Prop Sprites
  "hero_chef_p1",
  "hero_chef_p2",
  "hero_diver_p1",
  "hero_diver_p2",
  "hero_nail_p1",
  "hero_hammer_p2",
  "hero_sap_p1",
  "hero_match_p2",
  "hero_ember_p1",
  "hero_frost_p2",
  "hero_operative_p1",
  "hero_operative_p2",
  "hero_knight_p1",
  "hero_archer_p2",
  "hero_climber_p1",
  "hero_climber_p2",
  "hero_dog_p1",
  "hero_dog_p2",
  "monster_goblin",
  "monster_stunned",
  "rock_boulder",
  "rubble_pile",
  "stranded_miner",
  "mallet_cyan",
  "mallet_rose",
  "hockey_puck",
  "swarm_drone_p1",
  "swarm_drone_p2",
  "crystal_core_gold",
  "pinball_chrome_ball",
] as const;

export const BACKDROP_KEYS = [
  "bg_bistro",
  "bg_canal",
  "bg_mist_ruins",
  "bg_cavern",
  "bg_tower_climb",
  "bg_botanical",
  "bg_astral",
  "bg_temple",
  "bg_meadow_br",
  "bg_tank_table",
  "bg_crystal_court",
  "bg_air_hockey",
  "bg_alpine_cliff",
  "bg_pinball",
  "bg_prism_lab",
  "bg_pasture",
  "bg_bastion_td",
  "bg_war_room",
] as const;

export const WALL_TEXTURE_KEYS = [
  "tex_wall_scifi",
  "tex_wall_neon",
  "tex_wall_gate",
  "tex_wall_vault",
  "tex_wall_cave",
  "tex_wall_crystal",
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
  private bgMap = new Map<string, Texture>();
  private wallImgMap = new Map<string, HTMLImageElement>();
  private spriteImgMap = new Map<string, HTMLImageElement>();
  private fallbackTex: Texture = Texture.WHITE;

  public async loadAll(renderer: Renderer): Promise<void> {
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

    for (const key of BACKDROP_KEYS) {
      const url = `./assets/backdrops/${key}.jpg`;
      loadPromises.push(
        Assets.load<Texture>(url)
          .then((tex) => {
            tex.source.scaleMode = "linear";
            this.bgMap.set(key, tex);
          })
          .catch(() => {
            // Optional backdrop fallback stays unset; scenes still render gracefully
          }),
      );
    }

    for (const key of WALL_TEXTURE_KEYS) {
      loadPromises.push(this.loadHtmlImage(`./assets/textures/${key}.png`, key, this.wallImgMap));
    }
    // Preload billboard sprite images for the 2D Canvas FPV raycaster
    for (const key of ["hero_operative_p1", "hero_operative_p2", "crystal_core_gold", "radar_beacon", "warp_gate"]) {
      loadPromises.push(this.loadHtmlImage(`./assets/sprites/${key}.png`, key, this.spriteImgMap));
    }

    for (const cid of CHARACTER_IDS) {
      for (const dir of CARDINAL_DIRS) {
        const key = `${cid}_${dir}`;
        const url = `./assets/characters/${key}.png`;
        loadPromises.push(
          Assets.load<Texture>(url)
            .then((tex) => {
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

  private loadHtmlImage(url: string, key: string, target: Map<string, HTMLImageElement>): Promise<void> {
    return new Promise((resolve) => {
      const img = new Image();
      img.crossOrigin = "anonymous";
      img.onload = () => {
        target.set(key, img);
        resolve();
      };
      img.onerror = () => resolve();
      img.src = url;
    });
  }

  public makeProceduralBadge(renderer: Renderer, key: string): Texture {
    const g = new Graphics();
    const w = 64;
    const h = 64;
    if (key.includes("p2") || key.includes("rose") || key.includes("hammer") || key.includes("match") || key.includes("ember")) {
      g.circle(32, 32, 24).fill(0xfb7185).stroke({ color: 0xffffff, width: 3 });
    } else if (key.includes("gold") || key.includes("crystal") || key.includes("puck") || key.includes("miner")) {
      g.circle(32, 32, 24).fill(0xfacc15).stroke({ color: 0xffffff, width: 3 });
    } else if (key.includes("archer") || key.includes("sap")) {
      g.circle(32, 32, 24).fill(0x34d399).stroke({ color: 0xffffff, width: 3 });
    } else {
      g.roundRect(4, 4, w - 8, h - 8, 14).fill(0x22d3ee).stroke({ color: 0x0b1220, width: 4 });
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

  public bgTex(key: string): Texture | null {
    return this.bgMap.get(key) ?? null;
  }

  /** Helper: build a full-bleed scenic backdrop Sprite scaled cleanly to (w, h). */
  public makeBackdrop(key: string, w: number, h: number, alpha = 0.94): Sprite | null {
    const t = this.bgMap.get(key);
    if (!t) return null;
    const sp = new Sprite(t);
    sp.width = w;
    sp.height = h;
    sp.alpha = alpha;
    return sp;
  }

  public wallImg(key: string): HTMLImageElement | null {
    return this.wallImgMap.get(key) ?? null;
  }

  public spriteImg(key: string): HTMLImageElement | null {
    return this.spriteImgMap.get(key) ?? null;
  }

  public charTex(cid: (typeof CHARACTER_IDS)[number], actionDir: number): Texture {
    const dir =
      actionDir === 1 ? "north" : actionDir === 3 ? "west" : actionDir === 4 ? "east" : "south";
    return this.tex(`${cid}_${dir}`);
  }
}
