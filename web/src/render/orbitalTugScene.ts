/**
 * PixiJS v8 Scene View for Orbital Tug (orbital_tug_v2).
 * Continuous 2D rigid-body deep-space co-op physics with guidance vector arrow,
 * clear cargo & warp-gate callout badges, smooth angular interpolation, and mouse steering reticle.
 */

import { Container, Graphics, Sprite } from "pixi.js";
import { sfx } from "../audio/sfx";
import {
  ARENA_HEIGHT,
  ARENA_WIDTH,
  DOCK_RADIUS,
  TugSimState,
} from "../sim/orbitalTug";
import { SimEvent } from "../sim/blastArena";
import { AtlasBank } from "./assets";
import { Lang } from "./arcadeCanvas";
import { CalloutBadge, VfxManager } from "./vfx";
import { SceneRenderContext } from "./workshopScene";

export const TUG_SCALE = 35; // 20m * 35px/m = 700px

function lerpAngle(a0: number, a1: number, t: number): number {
  let diff = a1 - a0;
  while (diff > Math.PI) diff -= 2 * Math.PI;
  while (diff < -Math.PI) diff += 2 * Math.PI;
  return a0 + diff * t;
}

export class OrbitalTugSceneView {
  public readonly root = new Container();
  public readonly boardWidth = ARENA_WIDTH * TUG_SCALE;
  public readonly boardHeight = ARENA_HEIGHT * TUG_SCALE;

  private readonly world = new Container();
  private readonly bgLayer = new Container();
  private readonly dockGfx = new Graphics();
  private readonly dockLayer = new Container();
  private readonly uiLayer = new Container();
  private readonly hudGfx = new Graphics();
  private readonly cargoSpr: Sprite;
  private readonly tugSprites: [Sprite, Sprite];
  private readonly thrusterGfx: [Graphics, Graphics];
  private readonly vfx = new VfxManager();

  private dockSpr: Sprite;
  private pBadges: [CalloutBadge, CalloutBadge];
  private cargoBadge: CalloutBadge;
  private gateBadge: CalloutBadge;
  private elapsedSec = 0;

  constructor(private readonly atlas: AtlasBank) {
    this.root.addChild(this.world);

    const frame = new Graphics()
      .roundRect(-14, -14, this.boardWidth + 28, this.boardHeight + 28, 20)
      .fill({ color: 0x050811, alpha: 0.98 })
      .stroke({ color: 0x1e3a5f, width: 3 });
    this.world.addChild(frame);

    this.world.addChild(
      this.bgLayer,
      this.dockGfx,
      this.dockLayer,
      this.hudGfx,
      this.uiLayer,
      this.vfx.container,
    );

    this.buildStarfield();

    this.dockSpr = new Sprite(this.atlas.tex("warp_gate"));
    this.dockSpr.anchor.set(0.5);
    this.dockSpr.width = DOCK_RADIUS * 2 * TUG_SCALE;
    this.dockSpr.height = DOCK_RADIUS * 2 * TUG_SCALE;
    this.dockLayer.addChild(this.dockSpr);

    this.cargoSpr = new Sprite(this.atlas.tex("heavy_asteroid"));
    this.cargoSpr.anchor.set(0.5);
    this.cargoSpr.width = 1.2 * 2 * TUG_SCALE;
    this.cargoSpr.height = 1.2 * 2 * TUG_SCALE;
    this.dockLayer.addChild(this.cargoSpr);

    this.thrusterGfx = [new Graphics(), new Graphics()];
    this.tugSprites = [
      new Sprite(this.atlas.tex("space_tug_p1")),
      new Sprite(this.atlas.tex("space_tug_p2")),
    ];

    for (let i = 0; i < 2; i++) {
      this.tugSprites[i].anchor.set(0.5);
      this.tugSprites[i].width = 0.5 * 2 * TUG_SCALE * 1.65;
      this.tugSprites[i].height = 0.5 * 2 * TUG_SCALE * 1.65;
      this.dockLayer.addChild(this.thrusterGfx[i], this.tugSprites[i]);
    }

    this.pBadges = [
      new CalloutBadge("1P 你", 0x22d3ee, 0xecfeff, 11, true),
      new CalloutBadge("AI 队友", 0xfbbf24, 0xfef3c7, 11, true),
    ];
    this.cargoBadge = new CalloutBadge("合力推这颗陨石 ➜", 0x38bdf8, 0xe0f2fe, 11, true);
    this.gateBadge = new CalloutBadge("🏁 跃迁门 (停稳对接)", 0x34d399, 0xd1fae5, 11);

    this.uiLayer.addChild(
      this.cargoBadge.view,
      this.gateBadge.view,
      this.pBadges[0].view,
      this.pBadges[1].view,
    );
  }

  private buildStarfield(): void {
    const bg = new Graphics();
    bg.rect(0, 0, this.boardWidth, this.boardHeight).fill(0x040916);
    for (let x = 0; x <= this.boardWidth; x += TUG_SCALE * 2.5) {
      bg.moveTo(x, 0).lineTo(x, this.boardHeight).stroke({ color: 0x0f1d35, width: 1 });
    }
    for (let y = 0; y <= this.boardHeight; y += TUG_SCALE * 2.5) {
      bg.moveTo(0, y).lineTo(this.boardWidth, y).stroke({ color: 0x0f1d35, width: 1 });
    }
    for (let i = 0; i < 55; i++) {
      const sx = ((i * 137) % 680) + 10;
      const sy = ((i * 251) % 680) + 10;
      bg.circle(sx, sy, (i % 2) + 1).fill({ color: 0x94a3b8, alpha: 0.32 });
    }
    bg.rect(0, 0, this.boardWidth, this.boardHeight).stroke({ color: 0x34d399, width: 2.5, alpha: 0.55 });
    this.bgLayer.addChild(bg);
  }

  public resetVfx(): void {
    this.vfx.clear();
    this.world.position.set(0, 0);
  }

  public onEvents(events: SimEvent[], lang: Lang): void {
    const zh = lang === "zh";
    for (const ev of events) {
      const px = ev.x * TUG_SCALE;
      const py = ev.y * TUG_SCALE;

      if (ev.kind === "dock_complete") {
        this.vfx.burst(px, py, 0x10b981, 28, 220);
        this.vfx.burst(px, py, 0xfacc15, 16, 160);
        this.vfx.addShake(6);
        this.vfx.popup(px, py - 24, zh ? "跃迁交付成功! +100" : "DOCKED! +100", 0x34d399, 18);
        sfx.deliver(2);
      } else if (ev.kind === "dock_progress" && (ev.value ?? 0) % 25 === 0) {
        this.vfx.burst(px, py, 0x38bdf8, 4, 60);
      }
    }
  }

  public renderFrame(
    state: TugSimState,
    alpha: number,
    dtSec: number,
    ctx?: SceneRenderContext,
  ): void {
    this.elapsedSec += dtSec;
    const zh = (ctx?.lang ?? "zh") === "zh";
    const mode = ctx?.mode ?? "solo_ai";
    const { shakeX, shakeY } = this.vfx.update(dtSec);
    this.world.position.set(shakeX, shakeY);

    const [dx, dy] = state.targetDockPos;
    const cx = dx * TUG_SCALE;
    const cy = dy * TUG_SCALE;
    const rPx = DOCK_RADIUS * TUG_SCALE;

    this.dockSpr.position.set(cx, cy);
    this.dockSpr.rotation += dtSec * 0.7;

    const curCargo = state.bodies[2];
    const prevCargo = state.prevBodies[2];
    const cargoX = (prevCargo.pos[0] + (curCargo.pos[0] - prevCargo.pos[0]) * alpha) * TUG_SCALE;
    const cargoY = (prevCargo.pos[1] + (curCargo.pos[1] - prevCargo.pos[1]) * alpha) * TUG_SCALE;
    this.cargoSpr.position.set(cargoX, cargoY);
    this.cargoSpr.rotation = lerpAngle(prevCargo.angle, curCargo.angle, alpha);

    // Guidance Vector Arrow from Cargo -> Warp Gate + Dock Ring (with explicit moveTo!)
    this.dockGfx.clear();
    this.hudGfx.clear();

    const gvx = cx - cargoX;
    const gvy = cy - cargoY;
    const gDist = Math.sqrt(gvx * gvx + gvy * gvy);
    if (gDist > rPx * 0.75) {
      const ux = gvx / gDist;
      const uy = gvy / gDist;
      const startX = cargoX + ux * 48;
      const startY = cargoY + uy * 48;
      const endX = cx - ux * (rPx * 0.7);
      const endY = cy - uy * (rPx * 0.7);
      const pulse = 0.45 + 0.35 * Math.sin(this.elapsedSec * 6);
      this.dockGfx.moveTo(startX, startY).lineTo(endX, endY).stroke({
        color: 0x34d399,
        width: 3,
        alpha: pulse,
      });
      // Arrowhead pointing into Warp Gate
      const px = -uy;
      const py = ux;
      this.dockGfx
        .moveTo(endX, endY)
        .lineTo(endX - ux * 14 + px * 8, endY - uy * 14 + py * 8)
        .lineTo(endX - ux * 14 - px * 8, endY - uy * 14 - py * 8)
        .closePath()
        .fill({ color: 0x34d399, alpha: pulse + 0.15 });
    }

    this.dockGfx.circle(cx, cy, rPx).stroke({ color: 0x34d399, alpha: 0.5, width: 2.5 });
    if (state.dockedProgress > 0) {
      const startAngle = -Math.PI / 2;
      const endAngle = startAngle + state.dockedProgress * Math.PI * 2;
      this.dockGfx
        .moveTo(cx + Math.cos(startAngle) * rPx, cy + Math.sin(startAngle) * rPx)
        .arc(cx, cy, rPx, startAngle, endAngle)
        .stroke({ color: 0xfacc15, width: 6 });
    }

    const pct = Math.round(state.dockedProgress * 100);
    this.gateBadge.setStyle(
      pct > 0
        ? zh ? `🏁 保持停稳 ${pct}%` : `🏁 HOLD ${pct}%`
        : zh ? "🏁 跃迁门 (推入此处)" : "🏁 WARP GATE GOAL",
      0x34d399,
      0xd1fae5,
    );
    this.gateBadge.view.position.set(cx, cy > 350 ? cy - rPx - 16 : cy + rPx + 16);

    this.cargoBadge.setStyle(
      zh ? "🪨 推这颗大陨石 ➜" : "🪨 PUSH CARGO ➜",
      0x38bdf8,
      0xe0f2fe,
    );
    this.cargoBadge.view.position.set(cargoX, cargoY - 52);

    const tugCoords: Array<[number, number]> = [];
    for (let i = 0; i < 2; i++) {
      const cur = state.bodies[i];
      const prev = state.prevBodies[i];
      const tx = (prev.pos[0] + (cur.pos[0] - prev.pos[0]) * alpha) * TUG_SCALE;
      const ty = (prev.pos[1] + (cur.pos[1] - prev.pos[1]) * alpha) * TUG_SCALE;
      const ang = lerpAngle(prev.angle, cur.angle, alpha);
      tugCoords.push([tx, ty]);

      this.tugSprites[i].position.set(tx, ty);
      this.tugSprites[i].rotation = ang;

      const teamCol = i === 0 ? 0x22d3ee : 0xfbbf24;
      this.hudGfx.circle(tx, ty, 24).stroke({ color: teamCol, width: 2.2, alpha: 0.78 });

      const tg = this.thrusterGfx[i];
      tg.clear();
      const speed = Math.sqrt(cur.vel[0] * cur.vel[0] + cur.vel[1] * cur.vel[1]);
      if (speed > 0.3) {
        const flameLen = 12 + Math.min(20, speed * 3.5) + Math.random() * 8;
        const bX = tx - Math.cos(ang) * (0.5 * TUG_SCALE + 3);
        const bY = ty - Math.sin(ang) * (0.5 * TUG_SCALE + 3);
        const fX = bX - Math.cos(ang) * flameLen;
        const fY = bY - Math.sin(ang) * flameLen;
        tg.moveTo(bX, bY).lineTo(fX, fY).stroke({ color: teamCol, width: 4.5 });
      }

      const who =
        i === 0
          ? mode === "ai_duo"
            ? "AI-1"
            : zh
              ? "1P 你"
              : "1P YOU"
          : mode === "coop_2p"
            ? "2P"
            : mode === "ai_duo"
              ? "AI-2"
              : zh
                ? "AI 队友"
                : "AI PARTNER";
      this.pBadges[i].setStyle(who, teamCol, i === 0 ? 0xecfeff : 0xfef3c7);
      this.pBadges[i].view.position.set(tx, ty - 38);
    }

    // Mouse Cursor Steering Reticle for 1P!
    if (mode === "solo_ai" && ctx?.mouseBoardPos) {
      const [mx, my] = ctx.mouseBoardPos;
      if (mx >= 0 && mx <= this.boardWidth && my >= 0 && my <= this.boardHeight) {
        const [p1x, p1y] = tugCoords[0];
        this.hudGfx.moveTo(p1x, p1y).lineTo(mx, my).stroke({ color: 0x22d3ee, width: 1.2, alpha: 0.25 });
        this.hudGfx.circle(mx, my, 10).stroke({ color: 0x22d3ee, width: 2, alpha: 0.85 });
      }
    }
  }
}
