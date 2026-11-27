/**
 * PixiJS v8 Scene View for Blast Arena (blast_arena_v2).
 * 11x11 1v1 Bomberman duel with clear player vs rival callout badges,
 * live bomb/flame stat tags, fuse countdown rings, and cross-fire blast rays.
 */

import { Container, Graphics, Sprite } from "pixi.js";
import { sfx } from "../audio/sfx";
import {
  BLAST_H,
  BLAST_W,
  BOMB_FUSE_TICKS,
  BlastArenaState,
  SimEvent,
  TILE_CRATE,
  TILE_POWER_BOMB,
  TILE_POWER_RANGE,
  TILE_POWER_SPEED,
} from "../sim/blastArena";
import { AtlasBank } from "./assets";
import { Lang } from "./arcadeCanvas";
import { CalloutBadge, VfxManager } from "./vfx";
import { SceneRenderContext } from "./workshopScene";

export const BLAST_CELL = 64;

export class BlastArenaSceneView {
  public readonly root = new Container();
  public readonly boardWidth = BLAST_W * BLAST_CELL;
  public readonly boardHeight = BLAST_H * BLAST_CELL;

  private readonly world = new Container();
  private readonly floorLayer = new Container();
  private readonly blockLayer = new Container();
  private readonly blastLayer = new Container();
  private readonly itemLayer = new Container();
  private readonly actorLayer = new Container();
  private readonly uiLayer = new Container();
  private readonly vfx = new VfxManager();

  private crateSprites: Sprite[][] = [];
  private bombSprites: Sprite[] = [];
  private bombFuseGfx = new Graphics();
  private powerupSprites: Map<string, Sprite> = new Map();
  private blastGfx = new Graphics();

  private pShadows: [Graphics, Graphics];
  private pRings: [Graphics, Graphics];
  private pSprites: [Sprite, Sprite];
  private pBadges: [CalloutBadge, CalloutBadge];

  private elapsedSec = 0;

  constructor(private readonly atlas: AtlasBank) {
    this.root.addChild(this.world);

    const frame = new Graphics()
      .roundRect(-14, -14, this.boardWidth + 28, this.boardHeight + 28, 20)
      .fill({ color: 0x090f1c, alpha: 0.95 })
      .stroke({ color: 0x3b1d36, width: 3 });
    this.world.addChild(frame);

    this.world.addChild(
      this.floorLayer,
      this.blockLayer,
      this.blastLayer,
      this.itemLayer,
      this.actorLayer,
      this.uiLayer,
      this.vfx.container,
    );

    this.blastLayer.addChild(this.blastGfx);
    this.itemLayer.addChild(this.bombFuseGfx);
    this.buildStaticBoard();

    for (let i = 0; i < 8; i++) {
      const spr = new Sprite(this.atlas.tex("bomb_ticking"));
      spr.anchor.set(0.5);
      spr.width = BLAST_CELL * 0.78;
      spr.height = BLAST_CELL * 0.78;
      spr.visible = false;
      this.itemLayer.addChild(spr);
      this.bombSprites.push(spr);
    }

    this.pShadows = [
      new Graphics().ellipse(0, 0, 16, 7).fill({ color: 0x000000, alpha: 0.45 }),
      new Graphics().ellipse(0, 0, 16, 7).fill({ color: 0x000000, alpha: 0.45 }),
    ];
    this.pRings = [
      new Graphics().circle(0, 0, 22).stroke({ color: 0x22d3ee, width: 3 }),
      new Graphics().circle(0, 0, 22).stroke({ color: 0xfb7185, width: 3 }),
    ];
    this.pSprites = [
      new Sprite(this.atlas.charTex("engineer_p1", 2)),
      new Sprite(this.atlas.charTex("engineer_p2", 2)),
    ];
    for (let i = 0; i < 2; i++) {
      this.pSprites[i].anchor.set(0.5, 0.65);
      this.pSprites[i].width = BLAST_CELL * 0.88;
      this.pSprites[i].height = BLAST_CELL * 0.88;
      this.actorLayer.addChild(this.pShadows[i], this.pRings[i], this.pSprites[i]);
    }

    this.pBadges = [
      new CalloutBadge("1P 你", 0x22d3ee, 0xecfeff, 11, true),
      new CalloutBadge("AI 对手", 0xfb7185, 0xffe4e6, 11, true),
    ];
    this.uiLayer.addChild(this.pBadges[0].view, this.pBadges[1].view);
  }

  private buildStaticBoard(): void {
    for (let r = 0; r < BLAST_H; r++) {
      const rowCrates: Sprite[] = [];
      for (let c = 0; c < BLAST_W; c++) {
        const x = c * BLAST_CELL;
        const y = r * BLAST_CELL;

        const floor = new Sprite(this.atlas.tex("tile_floor_blast"));
        floor.position.set(x, y);
        floor.width = BLAST_CELL;
        floor.height = BLAST_CELL;
        this.floorLayer.addChild(floor);

        const isWall =
          r === 0 ||
          r === BLAST_H - 1 ||
          c === 0 ||
          c === BLAST_W - 1 ||
          (r % 2 === 0 && c % 2 === 0);
        if (isWall) {
          const wall = new Sprite(this.atlas.tex("wall_indestructible"));
          wall.position.set(x, y);
          wall.width = BLAST_CELL;
          wall.height = BLAST_CELL;
          this.blockLayer.addChild(wall);
        }

        const crate = new Sprite(this.atlas.tex("block_destructible"));
        crate.position.set(x, y);
        crate.width = BLAST_CELL;
        crate.height = BLAST_CELL;
        crate.visible = false;
        this.blockLayer.addChild(crate);
        rowCrates.push(crate);
      }
      this.crateSprites.push(rowCrates);
    }
  }

  public resetVfx(): void {
    this.vfx.clear();
    this.world.position.set(0, 0);
  }

  public onEvents(events: SimEvent[], lang: Lang): void {
    const zh = lang === "zh";
    for (const ev of events) {
      const px = ev.x * BLAST_CELL + BLAST_CELL * 0.5;
      const py = ev.y * BLAST_CELL + BLAST_CELL * 0.5;

      if (ev.kind === "detonation") {
        this.vfx.burst(px, py, 0xf97316, 18, 160);
        this.vfx.burst(px, py, 0xfacc15, 10, 100);
        this.vfx.addShake(4.5);
        sfx.craft();
      } else if (ev.kind === "crate_destroyed") {
        this.vfx.burst(px, py, 0xb45309, 8, 90);
        sfx.unjam();
      } else if (ev.kind === "powerup_collected") {
        this.vfx.burst(px, py, 0x38bdf8, 12, 120);
        const pName =
          ev.value === TILE_POWER_BOMB
            ? zh ? "💣 炸弹+1!" : "💣 BOMB +1!"
            : ev.value === TILE_POWER_RANGE
              ? zh ? "🔥 威力+1!" : "🔥 FLAME +1!"
              : zh ? "⚡ 加速+1!" : "⚡ SPEED +1!";
        this.vfx.popup(px, py - 12, pName, 0x38bdf8, 15);
        sfx.pickup();
      } else if (ev.kind === "player_hit") {
        this.vfx.burst(px, py, 0xef4444, 26, 220);
        this.vfx.addShake(8);
        this.vfx.popup(px, py - 18, zh ? "💥 淘汰出局!" : "💥 KNOCKED OUT!", 0xf43f5e, 18);
        sfx.zap();
      } else if (ev.kind === "bomb_placed") {
        sfx.place();
      }
    }
  }

  public renderFrame(
    state: BlastArenaState,
    alpha: number,
    dtSec: number,
    ctx?: SceneRenderContext,
  ): void {
    this.elapsedSec += dtSec;
    const zh = (ctx?.lang ?? "zh") === "zh";
    const mode = ctx?.mode ?? "solo_ai";
    const { shakeX, shakeY } = this.vfx.update(dtSec);
    this.world.position.set(shakeX, shakeY);

    for (let r = 0; r < BLAST_H; r++) {
      for (let c = 0; c < BLAST_W; c++) {
        const tile = state.grid[r][c];
        this.crateSprites[r][c].visible = tile === TILE_CRATE;

        const key = `${c},${r}`;
        let pSpr = this.powerupSprites.get(key);
        if (tile >= TILE_POWER_BOMB && tile <= TILE_POWER_SPEED) {
          const texKey =
            tile === TILE_POWER_BOMB
              ? "powerup_bomb"
              : tile === TILE_POWER_RANGE
                ? "powerup_range"
                : "powerup_speed";
          if (!pSpr) {
            pSpr = new Sprite(this.atlas.tex(texKey));
            pSpr.anchor.set(0.5);
            pSpr.width = BLAST_CELL * 0.68;
            pSpr.height = BLAST_CELL * 0.68;
            this.itemLayer.addChild(pSpr);
            this.powerupSprites.set(key, pSpr);
          }
          pSpr.texture = this.atlas.tex(texKey);
          pSpr.visible = true;
          pSpr.position.set(
            c * BLAST_CELL + BLAST_CELL * 0.5,
            r * BLAST_CELL + BLAST_CELL * 0.5 + Math.sin(this.elapsedSec * 6 + c) * 3,
          );
        } else if (pSpr) {
          pSpr.visible = false;
        }
      }
    }

    // Active Bombs + Fuse Warning Ring + Danger Cross Telegraph when fuse <= 3
    this.bombFuseGfx.clear();
    for (let b = 0; b < this.bombSprites.length; b++) {
      const bomb = state.bombs[b];
      const spr = this.bombSprites[b];
      if (bomb && bomb.active) {
        spr.visible = true;
        const bx = bomb.pos[0] * BLAST_CELL + BLAST_CELL * 0.5;
        const by = bomb.pos[1] * BLAST_CELL + BLAST_CELL * 0.5;
        const pulse = 1.0 + Math.sin(this.elapsedSec * 18) * 0.1;
        spr.position.set(bx, by);
        spr.scale.set(pulse);

        const frac = Math.max(0, Math.min(1, bomb.timer / BOMB_FUSE_TICKS));
        const ringCol = bomb.timer <= 2 ? 0xf43f5e : 0xfbbf24;
        const startAng = -Math.PI / 2;
        this.bombFuseGfx
          .moveTo(bx + Math.cos(startAng) * 24, by + Math.sin(startAng) * 24)
          .arc(bx, by, 24, startAng, startAng + Math.PI * 2 * frac)
          .stroke({ color: ringCol, width: 3.5, alpha: 0.92 });
      } else {
        spr.visible = false;
      }
    }

    // Expanding Blast Flames
    this.blastGfx.clear();
    for (let r = 0; r < BLAST_H; r++) {
      for (let c = 0; c < BLAST_W; c++) {
        if (state.blastGrid[r][c] > 0) {
          const bx = c * BLAST_CELL;
          const by = r * BLAST_CELL;
          this.blastGfx
            .roundRect(bx + 4, by + 4, BLAST_CELL - 8, BLAST_CELL - 8, 8)
            .fill({ color: 0xf97316, alpha: 0.82 });
          this.blastGfx
            .roundRect(bx + 12, by + 12, BLAST_CELL - 24, BLAST_CELL - 24, 6)
            .fill({ color: 0xfef08a, alpha: 0.95 });
        }
      }
    }

    // Players + Overhead PvP Role & Powerup Tags
    for (let i = 0; i < 2; i++) {
      const alive = state.agentAlive[i];
      this.pSprites[i].visible = alive;
      this.pShadows[i].visible = alive;
      this.pRings[i].visible = alive;
      this.pBadges[i].view.visible = alive;
      if (!alive) continue;

      const [px, py] = state.prevAgentPos[i];
      const [nx, ny] = state.agentPos[i];
      const curX = (px + (nx - px) * alpha) * BLAST_CELL + BLAST_CELL * 0.5;
      const curY = (py + (ny - py) * alpha) * BLAST_CELL + BLAST_CELL * 0.5;

      this.pShadows[i].position.set(curX, curY + 16);
      this.pRings[i].position.set(curX, curY + 4);
      this.pSprites[i].position.set(curX, curY + 4);

      const dx = nx - px;
      const dy = ny - py;
      const actDir = dy < 0 ? 1 : dy > 0 ? 2 : dx < 0 ? 3 : dx > 0 ? 4 : 2;
      const cid = i === 0 ? "engineer_p1" : "engineer_p2";
      this.pSprites[i].texture = this.atlas.charTex(cid, actDir);

      const who =
        i === 0
          ? mode === "ai_duo"
            ? "AI-蓝"
            : zh
              ? "1P 你"
              : "1P YOU"
          : mode === "coop_2p"
            ? zh
              ? "2P 对手"
              : "2P RIVAL"
            : mode === "ai_duo"
              ? "AI-红"
              : zh
                ? "AI 对手"
                : "AI RIVAL";
      const stats = `💣${state.agentMaxBombs[i]} 🔥${state.agentRange[i]}`;
      this.pBadges[i].setStyle(
        `${who} · ${stats}`,
        i === 0 ? 0x22d3ee : 0xfb7185,
        i === 0 ? 0xecfeff : 0xffe4e6,
      );
      this.pBadges[i].view.position.set(curX, curY - 40);
    }
  }
}
