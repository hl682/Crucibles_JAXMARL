/**
 * PixiJS v8 Scene View for Raycast Rovers (raycast_rovers_v2).
 * 60fps interpolated space dogfight with mouse targeting reticle,
 * smooth angular interpolation, 16-beam LiDAR scan fan, and clear 1v1 HP badges.
 */

import { Container, Graphics, Sprite } from "pixi.js";
import { sfx } from "../audio/sfx";
import {
  ARENA_H,
  ARENA_W,
  LASER_RANGE,
  LIDAR_MAX_DIST,
  NUM_LIDAR_RAYS,
  PILLAR_CENTERS,
  PILLAR_RADII,
  ROVER_RADIUS,
  RoversSimState,
} from "../sim/raycastRovers";
import { SimEvent } from "../sim/blastArena";
import { AtlasBank } from "./assets";
import { Lang } from "./arcadeCanvas";
import { CalloutBadge, VfxManager } from "./vfx";
import { SceneRenderContext } from "./workshopScene";

export const ROVERS_SCALE = 44; // 16m * 44px/m = 704px

function lerpAngle(a0: number, a1: number, t: number): number {
  let diff = a1 - a0;
  while (diff > Math.PI) diff -= 2 * Math.PI;
  while (diff < -Math.PI) diff += 2 * Math.PI;
  return a0 + diff * t;
}

export class RaycastRoversSceneView {
  public readonly root = new Container();
  public readonly boardWidth = ARENA_W * ROVERS_SCALE;
  public readonly boardHeight = ARENA_H * ROVERS_SCALE;

  private readonly world = new Container();
  private readonly bgLayer = new Container();
  private readonly pillarLayer = new Container();
  private readonly lidarGfx = new Graphics();
  private readonly laserGfx = new Graphics();
  private readonly actorLayer = new Container();
  private readonly hudLayer = new Container();
  private readonly vfx = new VfxManager();

  private droneSprites: [Sprite, Sprite];
  private thrusterGfx: [Graphics, Graphics];
  private hudGfx = new Graphics();
  private pBadges: [CalloutBadge, CalloutBadge];

  private laserFlashPositions: Array<{ x1: number; y1: number; x2: number; y2: number; col: number; life: number }> = [];
  private elapsedSec = 0;

  constructor(private readonly atlas: AtlasBank) {
    this.root.addChild(this.world);

    const frame = new Graphics()
      .roundRect(-14, -14, this.boardWidth + 28, this.boardHeight + 28, 20)
      .fill({ color: 0x070b14, alpha: 0.96 })
      .stroke({ color: 0x1e3a5f, width: 3 });
    this.world.addChild(frame);

    this.world.addChild(
      this.bgLayer,
      this.pillarLayer,
      this.lidarGfx,
      this.laserGfx,
      this.actorLayer,
      this.hudLayer,
      this.vfx.container,
    );

    this.hudLayer.addChild(this.hudGfx);
    this.buildArenaBackground();
    this.buildPillars();

    this.thrusterGfx = [new Graphics(), new Graphics()];
    this.droneSprites = [
      new Sprite(this.atlas.tex("kinetic_drone_p1")),
      new Sprite(this.atlas.tex("kinetic_drone_p2")),
    ];

    for (let i = 0; i < 2; i++) {
      this.droneSprites[i].anchor.set(0.5);
      this.droneSprites[i].width = ROVER_RADIUS * 2 * ROVERS_SCALE * 1.45;
      this.droneSprites[i].height = ROVER_RADIUS * 2 * ROVERS_SCALE * 1.45;
      this.actorLayer.addChild(this.thrusterGfx[i], this.droneSprites[i]);
    }

    this.pBadges = [
      new CalloutBadge("1P 你 · HP 10", 0x22d3ee, 0xecfeff, 11, true),
      new CalloutBadge("AI对手 · HP 10", 0xfb7185, 0xffe4e6, 11, true),
    ];
    this.hudLayer.addChild(this.pBadges[0].view, this.pBadges[1].view);
  }

  private buildArenaBackground(): void {
    const bg = new Graphics();
    bg.rect(0, 0, this.boardWidth, this.boardHeight).fill(0x0a101f);
    for (let x = 0; x <= this.boardWidth; x += ROVERS_SCALE * 2) {
      bg.moveTo(x, 0).lineTo(x, this.boardHeight).stroke({ color: 0x142038, width: 1 });
    }
    for (let y = 0; y <= this.boardHeight; y += ROVERS_SCALE * 2) {
      bg.moveTo(0, y).lineTo(this.boardWidth, y).stroke({ color: 0x142038, width: 1 });
    }
    bg.rect(0, 0, this.boardWidth, this.boardHeight).stroke({ color: 0x38bdf8, width: 3 });
    this.bgLayer.addChild(bg);
  }

  private buildPillars(): void {
    for (let p = 0; p < PILLAR_CENTERS.length; p++) {
      const [cx, cy] = PILLAR_CENTERS[p];
      const r = PILLAR_RADII[p];
      const spr = new Sprite(this.atlas.tex("turret_obstacle"));
      spr.anchor.set(0.5);
      spr.position.set(cx * ROVERS_SCALE, cy * ROVERS_SCALE);
      spr.width = r * 2 * ROVERS_SCALE;
      spr.height = r * 2 * ROVERS_SCALE;
      this.pillarLayer.addChild(spr);
    }
  }

  public resetVfx(): void {
    this.vfx.clear();
    this.laserGfx.clear();
    this.laserFlashPositions = [];
    this.world.position.set(0, 0);
  }

  public onEvents(events: SimEvent[], lang: Lang): void {
    const zh = lang === "zh";
    for (const ev of events) {
      const px = ev.x * ROVERS_SCALE;
      const py = ev.y * ROVERS_SCALE;

      if (ev.kind === "laser_fire") {
        sfx.zap();
      } else if (ev.kind === "laser_hit") {
        this.vfx.burst(px, py, 0xf43f5e, 18, 175);
        this.vfx.burst(px, py, 0xfef08a, 10, 115);
        this.vfx.addShake(4.5);
        this.vfx.popup(px, py - 18, zh ? "命中! -2 HP" : "HIT! -2 HP", 0xfef08a, 16);
        sfx.craft();
      }
    }
  }

  public renderFrame(
    state: RoversSimState,
    alpha: number,
    dtSec: number,
    ctx?: SceneRenderContext,
  ): void {
    this.elapsedSec += dtSec;
    const zh = (ctx?.lang ?? "zh") === "zh";
    const mode = ctx?.mode ?? "solo_ai";
    const { shakeX, shakeY } = this.vfx.update(dtSec);
    this.world.position.set(shakeX, shakeY);

    this.lidarGfx.clear();
    this.laserGfx.clear();
    this.hudGfx.clear();

    const interpCoords: Array<[number, number, number]> = [];

    for (let i = 0; i < 2; i++) {
      const cur = state.rovers[i];
      const prev = state.prevRovers[i];

      const x = (prev.pos[0] + (cur.pos[0] - prev.pos[0]) * alpha) * ROVERS_SCALE;
      const y = (prev.pos[1] + (cur.pos[1] - prev.pos[1]) * alpha) * ROVERS_SCALE;
      const theta = lerpAngle(prev.theta, cur.theta, alpha);
      interpCoords.push([x, y, theta]);

      this.droneSprites[i].position.set(x, y);
      this.droneSprites[i].rotation = theta;

      // Subtle team ring + forward nose sightline
      const teamCol = i === 0 ? 0x22d3ee : 0xfb7185;
      this.hudGfx.circle(x, y, 27).stroke({ color: teamCol, width: 2, alpha: 0.7 });
      const sightLen = i === 0 ? LASER_RANGE * ROVERS_SCALE * 0.42 : 45;
      this.hudGfx
        .moveTo(x + Math.cos(theta) * 26, y + Math.sin(theta) * 26)
        .lineTo(x + Math.cos(theta) * sightLen, y + Math.sin(theta) * sightLen)
        .stroke({ color: teamCol, width: 1.8, alpha: cur.cooldown === 0 ? 0.55 : 0.18 });

      // Thruster Exhaust Plume
      const tg = this.thrusterGfx[i];
      tg.clear();
      const speed = Math.sqrt(cur.vel[0] * cur.vel[0] + cur.vel[1] * cur.vel[1]);
      if (speed > 0.35) {
        const flameLen = 10 + Math.min(18, speed * 3.2) + Math.random() * 8;
        const bx = x - Math.cos(theta) * (ROVER_RADIUS * ROVERS_SCALE + 4);
        const by = y - Math.sin(theta) * (ROVER_RADIUS * ROVERS_SCALE + 4);
        const fx = bx - Math.cos(theta) * flameLen;
        const fy = by - Math.sin(theta) * flameLen;
        tg.moveTo(bx, by).lineTo(fx, fy).stroke({ color: teamCol, width: 4.5, alpha: 0.9 });
      }

      // 16-beam LiDAR Scan Fan
      const beamColor = i === 0 ? 0x06b6d4 : 0xe11d48;
      for (let k = 0; k < NUM_LIDAR_RAYS; k++) {
        const angle = theta + (2.0 * Math.PI * k) / NUM_LIDAR_RAYS;
        const normDist = cur.lidarDists[k] ?? 1.0;
        const distPx = normDist * LIDAR_MAX_DIST * ROVERS_SCALE;
        const ex = x + Math.cos(angle) * distPx;
        const ey = y + Math.sin(angle) * distPx;

        this.lidarGfx.moveTo(x, y).lineTo(ex, ey).stroke({ color: beamColor, alpha: 0.12, width: 1 });
        if (normDist < 0.98) {
          this.lidarGfx.circle(ex, ey, 2.2).fill({ color: beamColor, alpha: 0.55 });
        }
      }

      if (cur.laserFired) {
        this.laserFlashPositions.push({
          x1: x,
          y1: y,
          x2: x + Math.cos(theta) * LASER_RANGE * ROVERS_SCALE,
          y2: y + Math.sin(theta) * LASER_RANGE * ROVERS_SCALE,
          col: teamCol,
          life: 0.14,
        });
      }

      // Floating Health Bar
      const barW = 40;
      const barH = 6;
      const hx = x - barW * 0.5;
      const hy = y - ROVER_RADIUS * ROVERS_SCALE - 14;
      this.hudGfx.roundRect(hx - 1, hy - 1, barW + 2, barH + 2, 3).fill(0x020617);
      const hpRatio = Math.max(0, cur.health / 10.0);
      const hpColor = hpRatio > 0.5 ? 0x10b981 : hpRatio > 0.25 ? 0xf59e0b : 0xef4444;
      this.hudGfx.roundRect(hx, hy, barW * hpRatio, barH, 3).fill(hpColor);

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
      this.pBadges[i].setStyle(`${who} · HP ${cur.health}`, teamCol, i === 0 ? 0xecfeff : 0xffe4e6);
      this.pBadges[i].view.position.set(x, hy - 16);
    }

    // Persist laser beams for 140ms so rapid 25Hz ticks stay vividly visible!
    for (let b = this.laserFlashPositions.length - 1; b >= 0; b--) {
      const bm = this.laserFlashPositions[b];
      bm.life -= dtSec;
      if (bm.life <= 0) {
        this.laserFlashPositions.splice(b, 1);
        continue;
      }
      const a = Math.min(1, bm.life / 0.14);
      this.laserGfx.moveTo(bm.x1, bm.y1).lineTo(bm.x2, bm.y2).stroke({ color: bm.col, width: 9, alpha: 0.45 * a });
      this.laserGfx.moveTo(bm.x1, bm.y1).lineTo(bm.x2, bm.y2).stroke({ color: 0xfef9c3, width: 3.5, alpha: a });
    }

    // Mouse Cursor Targeting Reticle for 1P!
    if (mode === "solo_ai" && ctx?.mouseBoardPos) {
      const [mx, my] = ctx.mouseBoardPos;
      if (mx >= 0 && mx <= this.boardWidth && my >= 0 && my <= this.boardHeight) {
        const [p1x, p1y] = interpCoords[0];
        this.hudGfx.moveTo(p1x, p1y).lineTo(mx, my).stroke({ color: 0x22d3ee, width: 1.2, alpha: 0.28 });
        this.hudGfx.circle(mx, my, 12).stroke({ color: 0x22d3ee, width: 2, alpha: 0.9 });
        this.hudGfx.moveTo(mx - 17, my).lineTo(mx - 7, my).stroke({ color: 0x22d3ee, width: 2 });
        this.hudGfx.moveTo(mx + 7, my).lineTo(mx + 17, my).stroke({ color: 0x22d3ee, width: 2 });
        this.hudGfx.moveTo(mx, my - 17).lineTo(mx, my - 7).stroke({ color: 0x22d3ee, width: 2 });
        this.hudGfx.moveTo(mx, my + 7).lineTo(mx, my + 17).stroke({ color: 0x22d3ee, width: 2 });
      }
    }
  }
}
