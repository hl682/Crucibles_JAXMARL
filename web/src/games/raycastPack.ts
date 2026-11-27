/**
 * Batch 5 Web Pack — 3 Studio Texture-Mapped FPV 3D DDA Raycasters + 1 2.5D Laser Optics Lab (v2.2):
 * - corridor_lasertag_3d (1v1 PvP Split-Screen Textured FPV Raycast Laser Tag + Weapon Viewmodel)
 * - vault_heist_3d       (Co-op FPV Textured Hacker & Carrier Vault Stealth Heist)
 * - echo_bats_3d         (Co-op Bioluminescent Sonar Echolocation Cave FPV)
 * - prism_heist_25d      (Co-op 2.5D Obsidian Optics Lab Laser Refraction)
 *
 * Uses a fast 2D offscreen Canvas uploaded to a single PixiJS Texture so wall columns
 * render real RTX 5090 Blender Cycles PBR wall textures with UV slicing, distance fog,
 * depth-buffered Blender hero/object sprites, and sci-fi HUD weapon viewmodels!
 */

import { Container, Graphics, Sprite, Text, Texture } from "pixi.js";
import { sfx } from "../audio/sfx";
import type { AtlasBank } from "../render/assets";
import { CalloutBadge, VfxManager } from "../render/vfx";
import {
  ArcadeGameModule,
  emptyInput,
  GameHud,
  GameInitContext,
  Lang,
  PlayerInput,
  RenderContext,
} from "./types";

const CYAN = 0x22d3ee;
const ROSE = 0xfb7185;
const GOLD = 0xfacc15;
const EMERALD = 0x34d399;
const FOV = Math.PI / 3;

function wrapAng(a: number): number {
  return Math.atan2(Math.sin(a), Math.cos(a));
}

function parseMap(rows: string[]): number[][] {
  return rows.map((r) =>
    Array.from(r).map((ch) => (ch === "#" ? 1 : ch === "+" ? 2 : ch === "1" || ch === "2" ? 3 : 0)),
  );
}

interface RayHit {
  dist: number;
  code: number;
  side: number;
  wallU: number;
}

function castRay(grid: number[][], ox: number, oy: number, ang: number): RayHit {
  const cosA = Math.cos(ang);
  const sinA = Math.sin(ang);
  const dx = Math.abs(cosA) < 1e-6 ? 1e-6 : cosA;
  const dy = Math.abs(sinA) < 1e-6 ? 1e-6 : sinA;
  const ddx = Math.abs(1 / dx);
  const ddy = Math.abs(1 / dy);
  let mx = Math.floor(ox), my = Math.floor(oy);
  const sx = dx < 0 ? -1 : 1, sy = dy < 0 ? -1 : 1;
  let sdx = dx < 0 ? (ox - mx) * ddx : (mx + 1 - ox) * ddx;
  let sdy = dy < 0 ? (oy - my) * ddy : (my + 1 - oy) * ddy;
  for (let i = 0; i < 28; i++) {
    const takeX = sdx < sdy;
    const t = takeX ? sdx : sdy;
    if (takeX) { mx += sx; sdx += ddx; } else { my += sy; sdy += ddy; }
    if (mx < 0 || mx >= 16 || my < 0 || my >= 16) return { dist: t, code: 1, side: takeX ? 0 : 1, wallU: 0.5 };
    const code = grid[my][mx];
    if (code > 0) {
      const dist = Math.max(0.05, t);
      const hitCoord = takeX ? oy + dist * dy : ox + dist * dx;
      const wallU = hitCoord - Math.floor(hitCoord);
      return { dist, code, side: takeX ? 0 : 1, wallU };
    }
  }
  return { dist: 16, code: 0, side: 0, wallU: 0 };
}

function moveSlide(grid: number[][], p: number[], dx: number, dy: number, r = 0.22): [number, number] {
  const ok = (x: number, y: number) => {
    for (const [ox, oy] of [[r, r], [-r, r], [r, -r], [-r, -r]]) {
      const gx = Math.floor(x + ox), gy = Math.floor(y + oy);
      if (gx < 0 || gx >= 16 || gy < 0 || gy >= 16 || grid[gy][gx] > 0) return false;
    }
    return true;
  };
  let nx = p[0], ny = p[1];
  if (ok(nx + dx, ny)) nx += dx;
  if (ok(nx, ny + dy)) ny += dy;
  return [nx, ny];
}

interface TexturedRayConfig {
  ceilTop: string;
  ceilHorizon: string;
  floorHorizon: string;
  floorBottom: string;
  fogRgb: [number, number, number];
  wallTex1: string;
  wallTex2: string;
  gateTex: string;
  accentHex: string;
  viewmodelKind: "laser" | "hacker" | "sonar";
}

interface RayEntity {
  x: number;
  y: number;
  color: string;
  size: number;
  spriteKey?: string;
}

class TexturedRaycastStage {
  public readonly canvas: HTMLCanvasElement;
  public readonly ctx: CanvasRenderingContext2D;
  public readonly texture: Texture;
  public readonly sprite: Sprite;

  constructor(public readonly w: number, public readonly h: number) {
    this.canvas = document.createElement("canvas");
    this.canvas.width = w;
    this.canvas.height = h;
    this.ctx = this.canvas.getContext("2d")!;
    this.texture = Texture.from(this.canvas);
    this.sprite = new Sprite(this.texture);
  }

  clear(): void {
    this.ctx.fillStyle = "#060b16";
    this.ctx.fillRect(0, 0, this.w, this.h);
  }

  renderViewport(
    atlas: AtlasBank,
    grid: number[][],
    vx: number,
    vy: number,
    vw: number,
    vh: number,
    camPos: number[],
    camTh: number,
    entities: RayEntity[],
    cfg: TexturedRayConfig,
    darkFactor = 1.0,
    shotFlash = 0,
    sonarRing = 0,
    playerAccent = "#22d3ee",
  ): void {
    const c = this.ctx;
    c.save();
    c.beginPath();
    c.rect(vx, vy, vw, vh);
    c.clip();

    // Rich ceiling & floor perspective gradients
    const ceilGrad = c.createLinearGradient(0, vy, 0, vy + vh * 0.52);
    ceilGrad.addColorStop(0, cfg.ceilTop);
    ceilGrad.addColorStop(1, cfg.ceilHorizon);
    c.fillStyle = ceilGrad;
    c.fillRect(vx, vy, vw, vh * 0.52);

    const floorGrad = c.createLinearGradient(0, vy + vh * 0.48, 0, vy + vh);
    floorGrad.addColorStop(0, cfg.floorHorizon);
    floorGrad.addColorStop(1, cfg.floorBottom);
    c.fillStyle = floorGrad;
    c.fillRect(vx, vy + vh * 0.48, vw, vh * 0.52);

    // Subtle perspective floor grid scanlines for crisp speed/motion feel
    c.strokeStyle = `rgba(56, 189, 248, ${0.09 * darkFactor})`;
    c.lineWidth = 1;
    for (let i = 1; i <= 7; i++) {
      const fy = vy + vh * 0.5 + (i * i) * (vh * 0.0095);
      c.beginPath();
      c.moveTo(vx, fy);
      c.lineTo(vx + vw, fy);
      c.stroke();
    }

    const img1 = atlas.wallImg(cfg.wallTex1);
    const img2 = atlas.wallImg(cfg.wallTex2);
    const imgG = atlas.wallImg(cfg.gateTex);

    const cols = 180;
    const colW = vw / cols;
    const zbuf = new Float32Array(cols);
    const [fr, fg, fb] = cfg.fogRgb;

    for (let col = 0; col < cols; col++) {
      const relA = ((col + 0.5) / cols - 0.5) * FOV;
      const hit = castRay(grid, camPos[0], camPos[1], camTh + relA);
      const perpD = Math.max(0.14, hit.dist * Math.cos(relA));
      zbuf[col] = perpD;
      const h = Math.min(vh * 1.15, (vh * 0.88) / perpD);
      const y0 = vy + (vh - h) * 0.5;
      const x0 = vx + col * colW;

      const tex = hit.code === 3 ? imgG : hit.code === 2 ? img2 : img1;
      if (tex && tex.width > 0) {
        const sx = Math.min(tex.width - 2, Math.max(0, Math.floor(hit.wallU * tex.width)));
        c.drawImage(tex, sx, 0, 2, tex.height, x0, y0, colW + 0.75, h);
      } else {
        c.fillStyle = hit.code === 3 ? "#f43f5e" : hit.code === 2 ? "#06b6d4" : "#3b82f6";
        c.fillRect(x0, y0, colW + 0.75, h);
      }

      // Atmospheric distance fog + N/S directional shading + sonar brightness
      const fogAlpha = 1 - Math.max(0.05, Math.min(1, (1.12 - perpD / 11.5) * (hit.side === 1 ? 0.78 : 1.0) * darkFactor));
      if (fogAlpha > 0.02) {
        c.fillStyle = `rgba(${fr},${fg},${fb},${fogAlpha.toFixed(3)})`;
        c.fillRect(x0, y0, colW + 0.75, h);
      }
    }

    // Sonar pulse wave overlay for echo_bats_3d
    if (sonarRing > 0) {
      const rad = (1 - sonarRing) * vw * 0.65;
      c.strokeStyle = `rgba(34, 211, 238, ${(sonarRing * 0.75).toFixed(2)})`;
      c.lineWidth = 3;
      c.beginPath();
      c.arc(vx + vw * 0.5, vy + vh * 0.5, rad, 0, Math.PI * 2);
      c.stroke();
    }

    // Depth-sorted Blender Sprite Billboards
    const sorted = [...entities]
      .map((e) => ({ ...e, d: Math.hypot(e.x - camPos[0], e.y - camPos[1]) }))
      .sort((a, b) => b.d - a.d);

    for (const e of sorted) {
      if (e.d < 0.25) continue;
      const ang = wrapAng(Math.atan2(e.y - camPos[1], e.x - camPos[0]) - camTh);
      if (Math.abs(ang) > FOV * 0.64) continue;
      const u = 0.5 + ang / FOV;
      const ci = Math.max(0, Math.min(cols - 1, Math.floor(u * cols)));
      if (e.d > zbuf[ci] + 0.25) continue;
      const sx = vx + u * vw;
      const sh = Math.min(vh * 0.92, (vh * e.size) / e.d);
      const sw = sh * 0.85;
      const sy = vy + vh * 0.5 - sh * 0.44;
      const spImg = e.spriteKey ? atlas.spriteImg(e.spriteKey) : null;
      c.globalAlpha = Math.max(0.28, Math.min(1, darkFactor * 1.15));
      if (spImg && spImg.width > 0) {
        // Soft ground glow disc beneath sprite
        const rg = c.createRadialGradient(sx, sy + sh * 0.88, 2, sx, sy + sh * 0.88, sw * 0.45);
        rg.addColorStop(0, e.color);
        rg.addColorStop(1, "rgba(0,0,0,0)");
        c.fillStyle = rg;
        c.beginPath();
        c.ellipse(sx, sy + sh * 0.9, sw * 0.42, sh * 0.12, 0, 0, Math.PI * 2);
        c.fill();
        c.drawImage(spImg, sx - sw * 0.5, sy, sw, sh);
      } else {
        c.fillStyle = e.color;
        c.fillRect(sx - sw * 0.3, sy, sw * 0.6, sh);
      }
      c.globalAlpha = 1;
    }

    // Glowing Laser Beam / Muzzle Flash
    if (shotFlash > 0) {
      const mx = vx + vw * 0.5;
      const my = vy + vh * 0.5;
      c.save();
      c.strokeStyle = playerAccent;
      c.shadowColor = playerAccent;
      c.shadowBlur = 18;
      c.lineWidth = 8;
      c.beginPath();
      c.moveTo(vx + vw * 0.66, vy + vh - 32);
      c.lineTo(mx, my);
      c.stroke();
      c.strokeStyle = "#ffffff";
      c.lineWidth = 3;
      c.stroke();
      c.restore();
    }

    // Sleek Sci-Fi First-Person Weapon / Scanner Viewmodel at bottom-right
    const recoil = shotFlash > 0 ? shotFlash * 4.5 : 0;
    const gx = vx + vw * 0.66;
    const gy = vy + vh - 58 + recoil;
    c.fillStyle = "#111827";
    c.strokeStyle = playerAccent;
    c.lineWidth = 2;
    c.beginPath();
    c.moveTo(gx - 22, gy + 64);
    c.lineTo(gx - 6, gy);
    c.lineTo(gx + 26, gy + 4);
    c.lineTo(gx + 46, gy + 64);
    c.closePath();
    c.fill();
    c.stroke();
    // Glowing energy rail on barrel
    c.fillStyle = playerAccent;
    c.fillRect(gx + 2, gy + 8, 12, 34);

    // Tactical Reticle Crosshair
    const cx = vx + vw * 0.5;
    const cy = vy + vh * 0.5;
    c.strokeStyle = "rgba(255,255,255,0.88)";
    c.lineWidth = 2;
    c.beginPath();
    c.arc(cx, cy, 10, 0, Math.PI * 2);
    c.moveTo(cx - 16, cy); c.lineTo(cx - 6, cy);
    c.moveTo(cx + 6, cy); c.lineTo(cx + 16, cy);
    c.moveTo(cx, cy - 16); c.lineTo(cx, cy - 6);
    c.moveTo(cx, cy + 6); c.lineTo(cx, cy + 16);
    c.stroke();

    // Subtle viewport vignette + glowing frame border
    c.strokeStyle = cfg.accentHex;
    c.lineWidth = 3;
    c.strokeRect(vx + 1, vy + 1, vw - 2, vh - 2);
    c.restore();
  }

  flush(): void {
    this.texture.source.update();
  }
}

function drawMinimap(
  g: Graphics,
  grid: number[][],
  mx: number,
  my: number,
  cell: number,
  agents: Array<{ pos: number[]; th: number; col: number }>,
  marks: Array<{ x: number; y: number; col: number }> = [],
): void {
  g.roundRect(mx - 6, my - 6, 16 * cell + 12, 16 * cell + 12, 10)
    .fill({ color: 0x050b18, alpha: 0.92 })
    .stroke({ color: 0x38bdf8, width: 2 });
  for (let y = 0; y < 16; y++) {
    for (let x = 0; x < 16; x++) {
      const c = grid[y][x];
      if (c > 0) {
        g.rect(mx + x * cell, my + y * cell, cell, cell).fill(c === 3 ? ROSE : c === 2 ? CYAN : 0x334155);
      }
    }
  }
  for (const m of marks) {
    g.circle(mx + m.x * cell, my + m.y * cell, cell * 0.48).fill(m.col);
  }
  for (const a of agents) {
    const ax = mx + a.pos[0] * cell, ay = my + a.pos[1] * cell;
    g.circle(ax, ay, cell * 0.48).fill(a.col);
    g.moveTo(ax, ay).lineTo(ax + Math.cos(a.th) * cell * 1.4, ay + Math.sin(a.th) * cell * 1.4).stroke({ color: 0xffffff, width: 2 });
  }
}

// ============================================================================
// 1. corridor_lasertag_3d (1v1 PvP Textured Split-Screen FPV Laser Tag)
// ============================================================================
const LT_HALF = [
  "################",
  "#......##......#",
  "#.####.##.####.#",
  "#.#..........#.#",
  "#.#.+++..+++.#.#",
  "#...#......#...#",
  "###.#.#..#.#.###",
  "#.....#..#.....#",
];
const LT_GRID = parseMap([...LT_HALF, ...[...LT_HALF].reverse()]);

class CorridorLaserTagGame implements ArcadeGameModule {
  id = "corridor_lasertag_3d";
  family = "raycast" as const;
  dimension = "FPV" as const;
  isPvp = true;
  stepMs = 40;
  boardWidth = 920;
  boardHeight = 520;

  titleZh = "回廊镭射 3D · 第一人称 Raycast";
  titleEn = "Corridor LaserTag 3D · FPV Raycast";
  descZh = "真·纹理映射第一人称 3D DDA 光线投射双人分屏对战！RTX 5090 科幻舱壁贴图 + 激光枪手模 + 实时雷达！";
  descEn = "Textured First-Person 3D DDA Raycasting split-screen 1v1! PBR sci-fi corridors, weapon viewmodels, and hitscan lasers!";
  missionZh = "玩法：左侧是你(1P)的第一人称 3D 视角，右侧是对手视角，中央为雷达小地图！W/S前后移动、A/D转向，按【左键/空格】发射镭射激光命中红方！";
  missionEn = "Left viewport is YOUR textured First-Person 3D view; bottom-center is radar! W/S forward/back, A/D turn, [Click/Space] fires hitscan laser!";
  controlsZh = '<span><kbd>W/S</kbd> 前进/后退</span><span><kbd>A/D</kbd>/<kbd>🎮右摇杆</kbd> 左右转向</span><span><kbd>左键</kbd>/<kbd>Space</kbd>/<kbd>🎮RT</kbd> 发射激光</span><span><kbd>Shift</kbd> 冲刺</span>';
  controlsEn = '<span><kbd>W/S</kbd> Forward/Back</span><span><kbd>A/D</kbd>/<kbd>🎮R-Stick</kbd> Turn</span><span><kbd>Click</kbd>/<kbd>Space</kbd> Fire Laser</span><span><kbd>Shift</kbd> Sprint</span>';

  private root!: Container;
  private atlas!: AtlasBank;
  private stage!: TexturedRaycastStage;
  private gfx = new Graphics();
  private vfx = new VfxManager();
  private lbl1!: Text;
  private lbl2!: Text;

  private pos = [[1.5, 7.5], [14.5, 8.5]];
  private th = [0, Math.PI];
  private hp = [5, 5];
  private cd = [0, 0];
  private shotFlash = [0, 0];
  private kills = [0, 0];
  private hits = [0, 0];
  private score = [0, 0];
  private stepCount = 0;
  private maxSteps = 1200;
  private rumble: [number, number] = [0, 0];

  init(ctx: GameInitContext): void {
    this.root = ctx.root;
    this.atlas = ctx.atlas;
    this.stage = new TexturedRaycastStage(this.boardWidth, this.boardHeight);
    this.root.addChild(this.stage.sprite, this.gfx, this.vfx.container);
    this.lbl1 = new Text({ text: "🟦 1P FPV TEXTURED RAYCAST", style: { fontFamily: "'JetBrains Mono'", fontSize: 12, fontWeight: "800", fill: CYAN } });
    this.lbl1.position.set(16, 10);
    this.lbl2 = new Text({ text: "🟥 2P / AI FPV VIEW", style: { fontFamily: "'JetBrains Mono'", fontSize: 12, fontWeight: "800", fill: ROSE } });
    this.lbl2.position.set(474, 10);
    this.root.addChild(this.lbl1, this.lbl2);
    this.restart();
  }

  restart(): void {
    this.pos = [[1.5, 7.5], [14.5, 8.5]];
    this.th = [0, Math.PI];
    this.hp = [5, 5];
    this.cd = [0, 0];
    this.shotFlash = [0, 0];
    this.kills = [0, 0];
    this.hits = [0, 0];
    this.score = [0, 0];
    this.stepCount = 0;
    this.vfx.clear();
  }

  step(p0: PlayerInput, p1: PlayerInput): void {
    if (this.isDone()) return;
    const inputs = [p0, p1];
    for (let i = 0; i < 2; i++) {
      const turn = inputs[i].stickAimX !== 0 ? inputs[i].stickAimX : inputs[i].moveX;
      this.th[i] = wrapAng(this.th[i] + turn * 0.075);
      const fwd = -inputs[i].moveY * (inputs[i].dash ? 0.125 : 0.085);
      this.pos[i] = moveSlide(LT_GRID, this.pos[i], Math.cos(this.th[i]) * fwd, Math.sin(this.th[i]) * fwd);
      this.cd[i] = Math.max(0, this.cd[i] - 1);
      this.shotFlash[i] = Math.max(0, this.shotFlash[i] - 1);

      if ((inputs[i].primary || inputs[i].primaryPressed) && this.cd[i] === 0) {
        this.cd[i] = 14; this.shotFlash[i] = 5; sfx.laser();
        const foe = 1 - i;
        const wallD = castRay(LT_GRID, this.pos[i][0], this.pos[i][1], this.th[i]).dist;
        const rx = this.pos[foe][0] - this.pos[i][0], ry = this.pos[foe][1] - this.pos[i][1];
        const cx = Math.cos(this.th[i]), cy = Math.sin(this.th[i]);
        const along = rx * cx + ry * cy;
        const perp = Math.abs(rx * cy - ry * cx);
        if (along > 0 && along < Math.min(wallD, 14) && perp < 0.45) {
          this.hp[foe] -= 1; this.hits[i] += 1; this.score[i] += 1;
          this.rumble[foe] = 0.5;
          if (this.hp[foe] <= 0) {
            this.kills[i] += 1; this.score[i] += 2;
            this.hp[foe] = 5;
            this.pos[foe] = foe === 0 ? [1.5, 7.5] : [14.5, 8.5];
            this.th[foe] = foe === 0 ? 0 : Math.PI;
            sfx.explosion();
            this.vfx.popup(i === 0 ? 230 : 690, 120, "⚡ FRAG +3!", i === 0 ? CYAN : ROSE, 20);
          }
        }
      }
    }
    this.stepCount += 1;
  }

  aiInput(idx: 0 | 1): PlayerInput {
    const inp = emptyInput();
    const me = this.pos[idx], en = this.pos[1 - idx];
    const relA = wrapAng(Math.atan2(en[1] - me[1], en[0] - me[0]) - this.th[idx]);
    const dist = Math.hypot(en[0] - me[0], en[1] - me[1]);
    const wallAhead = castRay(LT_GRID, me[0], me[1], this.th[idx]).dist;
    const los = castRay(LT_GRID, me[0], me[1], Math.atan2(en[1] - me[1], en[0] - me[0])).dist >= dist - 0.3;
    if (los) {
      inp.moveX = Math.abs(relA) > 0.06 ? Math.sign(relA) : 0;
      if (dist > 5) inp.moveY = -1;
      if (Math.abs(relA) < 0.14 && this.cd[idx] === 0) inp.primary = true;
    } else {
      inp.moveY = wallAhead > 1.2 ? -1 : 0;
      inp.moveX = wallAhead <= 1.2 ? (idx === 0 ? 1 : -1) : Math.sign(relA) * 0.6;
    }
    return inp;
  }

  render(_alpha: number, dtSec: number): void {
    this.vfx.update(dtSec);
    this.stage.clear();
    const cfg: TexturedRayConfig = {
      ceilTop: "#050b18", ceilHorizon: "#13294b", floorHorizon: "#182942", floorBottom: "#09111f",
      fogRgb: [9, 17, 32], wallTex1: "tex_wall_scifi", wallTex2: "tex_wall_neon", gateTex: "tex_wall_gate",
      accentHex: "#38bdf8", viewmodelKind: "laser",
    };
    this.stage.renderViewport(
      this.atlas, LT_GRID, 8, 32, 444, 342, this.pos[0], this.th[0],
      [{ x: this.pos[1][0], y: this.pos[1][1], color: "rgba(251,113,133,0.65)", size: 0.78, spriteKey: "hero_operative_p2" }],
      cfg, 1.0, this.shotFlash[0], 0, "#22d3ee",
    );
    this.stage.renderViewport(
      this.atlas, LT_GRID, 468, 32, 444, 342, this.pos[1], this.th[1],
      [{ x: this.pos[0][0], y: this.pos[0][1], color: "rgba(34,211,238,0.65)", size: 0.78, spriteKey: "hero_operative_p1" }],
      { ...cfg, accentHex: "#fb7185" }, 1.0, this.shotFlash[1], 0, "#fb7185",
    );
    this.stage.flush();

    this.gfx.clear();
    drawMinimap(this.gfx, LT_GRID, 396, 384, 8, [
      { pos: this.pos[0], th: this.th[0], col: CYAN },
      { pos: this.pos[1], th: this.th[1], col: ROSE },
    ]);
  }

  hud(lang: Lang): GameHud {
    const zh = lang === "zh";
    const done = this.isDone();
    const win = this.score[0] > this.score[1];
    return {
      m1Label: zh ? "1P 得分 (HP)" : "YOU (HP)",
      m1Value: `${this.score[0]} (♥${this.hp[0]})`,
      m1Color: "cyan",
      m2Label: zh ? "对手得分 (HP)" : "RIVAL (HP)",
      m2Value: `${this.score[1]} (♥${this.hp[1]})`,
      m2Color: "rose",
      m3Label: zh ? "击杀数" : "KILLS",
      m3Value: `${this.kills[0]} : ${this.kills[1]}`,
      m3Color: "gold",
      secondsLeft: Math.max(0, Math.ceil(((this.maxSteps - this.stepCount) * this.stepMs) / 1000)),
      statusTag: zh ? "DDA 第一人称 3D PBR 贴图双分屏" : "Textured FPV 3D Raycast Split-Screen",
      done,
      rank: !done ? "" : win ? "WIN" : this.score[0] === this.score[1] ? "TIE" : "GG",
      verdictText: win ? (zh ? "第一人称镭射冠军！" : "FPV Laser Champion!") : (zh ? "对手赢得迷宫枪战" : "Rival won the match."),
      finalLeftLabel: zh ? "你的得分" : "Your Score",
      finalLeftValue: `${this.score[0]}`,
      finalRightLabel: zh ? "对手得分" : "Rival Score",
      finalRightValue: `${this.score[1]}`,
      baselineScore: this.score[0] - this.score[1],
    };
  }

  isDone(): boolean { return this.stepCount >= this.maxSteps; }
  consumeRumble(): [number, number] { const r = this.rumble; this.rumble = [0, 0]; return r; }
  setVisible(v: boolean): void { this.root.visible = v; }
  destroy(): void { this.vfx.clear(); this.stage.texture.destroy(true); this.root.removeChildren(); }
}

// ============================================================================
// 2. vault_heist_3d (Co-op Textured FPV Hacker & Carrier Stealth Heist)
// ============================================================================
const VAULT_ROWS = [
  "################",
  "#.....#........#",
  "#.....#..+.....#",
  "#.....#........#",
  "#.....1........#",
  "#.....#........#",
  "#.....#..+.....#",
  "#############2##",
  "#############.##",
  "######.........#",
  "######..+......#",
  "######.........#",
  "######....+....#",
  "######.........#",
  "######.........#",
  "################",
];

class VaultHeistGame implements ArcadeGameModule {
  id = "vault_heist_3d";
  family = "raycast" as const;
  dimension = "FPV" as const;
  isPvp = false;
  stepMs = 40;
  boardWidth = 920;
  boardHeight = 520;

  titleZh = "金库潜行 3D · 骇客破门";
  titleEn = "Vault Heist 3D · FPV Stealth";
  descZh = "纹理映射第一人称 3D 双人特工潜行！1P黑客破解终端关闭激光门，2P潜入钛合金金库盗走核心撤离！";
  descEn = "Textured First-Person 3D Stealth Co-op! P1 Hacker cracks terminals to disable laser gates; P2 Carrier extracts the Vault Core!";
  missionZh = "玩法：1P(黑客)走到青色终端按住【空格】骇入开启红色激光门，让AI搬运员潜入中区偷走金色【金库核心】并送至右下撤离电梯(+15)！";
  missionEn = "P1 Hacker holds [Space] at Cyan Terminals to open Red Laser Gates so P2 Carrier steals the Gold Vault Core and extracts at bottom-right (+15)!";
  controlsZh = '<span><kbd>W/S</kbd> 前后</span><span><kbd>A/D</kbd> 转向</span><span><kbd>Space</kbd>/<kbd>左键</kbd>/<kbd>🎮A</kbd> 骇入终端</span>';
  controlsEn = '<span><kbd>W/S</kbd> Move</span><span><kbd>A/D</kbd> Turn</span><span><kbd>Space</kbd>/<kbd>Click</kbd> Hack Terminal</span>';

  private readonly baseGrid = parseMap(VAULT_ROWS);
  private readonly terms = [[2.5, 2.5], [12.5, 6.5]];
  private readonly coreHome = [10.5, 4.5];
  private readonly exitPos = [12.5, 14.5];
  private root!: Container;
  private atlas!: AtlasBank;
  private stage!: TexturedRaycastStage;
  private gfx = new Graphics();
  private vfx = new VfxManager();

  private pos = [[2.5, 4.5], [3.5, 3.5]];
  private th = [0, 0];
  private gateT = [0, 0];
  private hold = [0, 0];
  private hasCore = false;
  private delivered = false;
  private score = 0;
  private stepCount = 0;
  private maxSteps = 1200;
  private rumble: [number, number] = [0, 0];

  init(ctx: GameInitContext): void {
    this.root = ctx.root;
    this.atlas = ctx.atlas;
    this.stage = new TexturedRaycastStage(this.boardWidth, this.boardHeight);
    this.root.addChild(this.stage.sprite, this.gfx, this.vfx.container);
    this.restart();
  }

  restart(): void {
    this.pos = [[2.5, 4.5], [3.5, 3.5]];
    this.th = [0, 0];
    this.gateT = [0, 0];
    this.hold = [0, 0];
    this.hasCore = false;
    this.delivered = false;
    this.score = 0;
    this.stepCount = 0;
    this.vfx.clear();
  }

  private curGrid(): number[][] {
    const g = this.baseGrid.map((r) => [...r]);
    if (this.gateT[0] > 0) g[4][6] = 0;
    if (this.gateT[1] > 0) g[7][13] = 0;
    return g;
  }

  step(p0: PlayerInput, p1: PlayerInput): void {
    if (this.isDone()) return;
    const grid = this.curGrid();
    const inputs = [p0, p1];
    for (let i = 0; i < 2; i++) {
      this.th[i] = wrapAng(this.th[i] + inputs[i].moveX * 0.075);
      const fwd = -inputs[i].moveY * 0.085;
      this.pos[i] = moveSlide(grid, this.pos[i], Math.cos(this.th[i]) * fwd, Math.sin(this.th[i]) * fwd);
    }
    for (let t = 0; t < 2; t++) {
      this.gateT[t] = Math.max(0, this.gateT[t] - 1);
      if (p0.primary && Math.hypot(this.pos[0][0] - this.terms[t][0], this.pos[0][1] - this.terms[t][1]) < 1.1) {
        this.hold[t] += 1;
        if (this.hold[t] >= 20) {
          this.gateT[t] = 240; this.hold[t] = 0; this.score += 5; sfx.switchFlip();
          this.vfx.popup(230, 120, "🔓 激光门已开启!", CYAN, 18);
        }
      } else {
        this.hold[t] = Math.max(0, this.hold[t] - 1);
      }
    }
    if (!this.hasCore && Math.hypot(this.pos[1][0] - this.coreHome[0], this.pos[1][1] - this.coreHome[1]) < 0.9) {
      this.hasCore = true; this.score += 10; sfx.pickup();
      this.vfx.popup(690, 120, "🟡 已窃取金库核心!", GOLD, 18);
    }
    if (this.hasCore && Math.hypot(this.pos[1][0] - this.exitPos[0], this.pos[1][1] - this.exitPos[1]) < 1.0) {
      this.delivered = true; this.score += 40; this.rumble = [0.8, 0.8]; sfx.deliver(3);
    }
    this.stepCount += 1;
  }

  aiInput(idx: 0 | 1): PlayerInput {
    const inp = emptyInput();
    const me = this.pos[idx];
    let tgt = this.terms[0];
    if (idx === 0) {
      const carrierIn = this.pos[1][0] > 6.5;
      tgt = !carrierIn ? this.terms[0] : this.terms[1];
      if (Math.hypot(me[0] - tgt[0], me[1] - tgt[1]) < 0.9) { inp.primary = true; return inp; }
    } else {
      tgt = !this.hasCore ? (this.gateT[0] > 0 || me[0] > 6.5 ? this.coreHome : [5.3, 4.5])
        : (this.gateT[1] > 0 || me[1] > 7.5 ? this.exitPos : [13.5, 6.5]);
    }
    const ang = wrapAng(Math.atan2(tgt[1] - me[1], tgt[0] - me[0]) - this.th[idx]);
    inp.moveX = Math.abs(ang) > 0.08 ? Math.sign(ang) : 0;
    if (Math.abs(ang) < 0.6) inp.moveY = -1;
    return inp;
  }

  render(_alpha: number, dtSec: number): void {
    this.vfx.update(dtSec);
    this.stage.clear();
    const grid = this.curGrid();
    const cfg: TexturedRayConfig = {
      ceilTop: "#090c14", ceilHorizon: "#1c2438", floorHorizon: "#241d17", floorBottom: "#0e0b09",
      fogRgb: [14, 15, 22], wallTex1: "tex_wall_vault", wallTex2: "tex_wall_neon", gateTex: "tex_wall_gate",
      accentHex: "#facc15", viewmodelKind: "hacker",
    };
    const ents0: RayEntity[] = [
      { x: this.pos[1][0], y: this.pos[1][1], color: "rgba(52,211,153,0.6)", size: 0.78, spriteKey: "hero_operative_p2" },
      { x: this.terms[0][0], y: this.terms[0][1], color: "rgba(34,211,238,0.7)", size: 0.56, spriteKey: "radar_beacon" },
      { x: this.terms[1][0], y: this.terms[1][1], color: "rgba(34,211,238,0.7)", size: 0.56, spriteKey: "radar_beacon" },
    ];
    const ents1: RayEntity[] = [
      { x: this.pos[0][0], y: this.pos[0][1], color: "rgba(34,211,238,0.6)", size: 0.78, spriteKey: "hero_operative_p1" },
      ...(!this.hasCore ? [{ x: this.coreHome[0], y: this.coreHome[1], color: "rgba(250,204,21,0.8)", size: 0.66, spriteKey: "crystal_core_gold" }] : []),
      { x: this.exitPos[0], y: this.exitPos[1], color: "rgba(52,211,153,0.8)", size: 0.68, spriteKey: "warp_gate" },
    ];
    this.stage.renderViewport(this.atlas, grid, 8, 22, 444, 346, this.pos[0], this.th[0], ents0, cfg, 1.0, 0, 0, "#22d3ee");
    this.stage.renderViewport(this.atlas, grid, 468, 22, 444, 346, this.pos[1], this.th[1], ents1, { ...cfg, accentHex: "#34d399" }, 1.0, 0, 0, "#34d399");
    this.stage.flush();

    this.gfx.clear();
    drawMinimap(this.gfx, grid, 396, 378, 8, [
      { pos: this.pos[0], th: this.th[0], col: CYAN },
      { pos: this.pos[1], th: this.th[1], col: EMERALD },
    ], [
      { x: this.terms[0][0], y: this.terms[0][1], col: CYAN },
      { x: this.terms[1][0], y: this.terms[1][1], col: CYAN },
      { x: this.hasCore ? this.pos[1][0] : this.coreHome[0], y: this.hasCore ? this.pos[1][1] : this.coreHome[1], col: GOLD },
      { x: this.exitPos[0], y: this.exitPos[1], col: EMERALD },
    ]);
  }

  hud(lang: Lang): GameHud {
    const zh = lang === "zh";
    const done = this.isDone();
    return {
      m1Label: zh ? "潜行得分" : "HEIST SCORE",
      m1Value: `${this.score}`,
      m1Color: "gold",
      m2Label: zh ? "激光门1/2" : "GATES 1/2",
      m2Value: `${this.gateT[0] > 0 ? "开" : "锁"} / ${this.gateT[1] > 0 ? "开" : "锁"}`,
      m2Color: "cyan",
      m3Label: zh ? "金库核心" : "VAULT CORE",
      m3Value: this.delivered ? (zh ? "✅ 已撤离" : "✅ EXTRACTED") : this.hasCore ? (zh ? "🟡 携带中" : "🟡 CARRIED") : (zh ? "🔒 金库内" : "🔒 IN VAULT"),
      m3Color: "emerald",
      secondsLeft: Math.max(0, Math.ceil(((this.maxSteps - this.stepCount) * this.stepMs) / 1000)),
      statusTag: zh ? "1P 骇终端开门 · 2P 盗核心撤离" : "Hacker Opens Gates · Carrier Extracts",
      done,
      rank: this.delivered ? "S" : this.hasCore ? "A" : this.score > 0 ? "B" : "C",
      verdictText: this.delivered ? (zh ? "完美劫案！核心安全撤离！" : "Flawless Heist!") : (zh ? "时间到，差一点就撤离成功" : "Time up before extraction."),
      finalLeftLabel: zh ? "得分" : "Score",
      finalLeftValue: `${this.score}`,
      finalRightLabel: zh ? "任务状态" : "Status",
      finalRightValue: this.delivered ? "CLEAR" : "RETRY",
      baselineScore: this.score,
    };
  }

  isDone(): boolean { return this.delivered || this.stepCount >= this.maxSteps; }
  consumeRumble(): [number, number] { const r = this.rumble; this.rumble = [0, 0]; return r; }
  setVisible(v: boolean): void { this.root.visible = v; }
  destroy(): void { this.vfx.clear(); this.stage.texture.destroy(true); this.root.removeChildren(); }
}

// ============================================================================
// 3. echo_bats_3d (Co-op Bioluminescent Sonar Echolocation Cave FPV)
// ============================================================================
const BATS_ROWS = [
  "################",
  "#...#....#.....#",
  "#...#.##.#.###.#",
  "#.#...#..#...#.#",
  "#.#.#.......#..#",
  "#...##.####.#.##",
  "###.#..#..#....#",
  "#...#.##..#.####",
  "#...#..#..#....#",
  "#.###..##.####.#",
  "#...#..........#",
  "#.#.####.###.#.#",
  "#.#......#...#.#",
  "#.######.#.###.#",
  "#........#.....#",
  "################",
];
const BATS_GRID = parseMap(BATS_ROWS);

class EchoBatsGame implements ArcadeGameModule {
  id = "echo_bats_3d";
  family = "raycast" as const;
  dimension = "FPV" as const;
  isPvp = false;
  stepMs = 40;
  boardWidth = 920;
  boardHeight = 520;

  titleZh = "回声洞窟 3D · 声呐探路";
  titleEn = "Echo Bats 3D · Sonar Reunion";
  descZh = "荧光水晶地底洞窟 3D 第一人称！按空格发出【声呐回波】点亮光追晶洞岩壁，与队友会合中央金色传送门！";
  descEn = "Bioluminescent crystal cave FPV! Emit Sonar Pulses to illuminate PBR cave walls and reunite at the glowing center crystal!";
  missionZh = "玩法：洞窟漆黑一片！按【空格/左键】释放声呐脉冲瞬间点亮 3D 晶洞视野与小地图，沿着走廊向中央金色发光出口与队友会合(+50)！";
  missionEn = "Cave is pitch-black! Press [Space/Click] to fire Sonar Pulses that illuminate your 3D view & minimap, then reunite at the center Gold Pad (+50)!";
  controlsZh = '<span><kbd>W/S</kbd> 前进/后退</span><span><kbd>A/D</kbd> 转向</span><span><kbd>Space</kbd>/<kbd>左键</kbd>/<kbd>🎮A</kbd> 发射声呐脉冲</span>';
  controlsEn = '<span><kbd>W/S</kbd> Move</span><span><kbd>A/D</kbd> Turn</span><span><kbd>Space</kbd>/<kbd>Click</kbd> Sonar Pulse</span>';

  private readonly pad = [8.5, 7.5];
  private root!: Container;
  private atlas!: AtlasBank;
  private stage!: TexturedRaycastStage;
  private gfx = new Graphics();
  private vfx = new VfxManager();
  private pos = [[2.5, 1.5], [7.5, 14.5]];
  private th = [0, -Math.PI * 0.5];
  private pulse = [55, 55];
  private reunited = false;
  private score = 0;
  private stepCount = 0;
  private maxSteps = 1200;
  private rumble: [number, number] = [0, 0];

  init(ctx: GameInitContext): void {
    this.root = ctx.root;
    this.atlas = ctx.atlas;
    this.stage = new TexturedRaycastStage(this.boardWidth, this.boardHeight);
    this.root.addChild(this.stage.sprite, this.gfx, this.vfx.container);
    this.restart();
  }

  restart(): void {
    this.pos = [[2.5, 1.5], [7.5, 14.5]];
    this.th = [0, -Math.PI * 0.5];
    this.pulse = [60, 60];
    this.reunited = false;
    this.score = 0;
    this.stepCount = 0;
    this.vfx.clear();
  }

  step(p0: PlayerInput, p1: PlayerInput): void {
    if (this.isDone()) return;
    const inputs = [p0, p1];
    for (let i = 0; i < 2; i++) {
      this.th[i] = wrapAng(this.th[i] + inputs[i].moveX * 0.075);
      const fwd = -inputs[i].moveY * 0.085;
      this.pos[i] = moveSlide(BATS_GRID, this.pos[i], Math.cos(this.th[i]) * fwd, Math.sin(this.th[i]) * fwd);
      this.pulse[i] = Math.max(0, this.pulse[i] - 1);
      if (inputs[i].primaryPressed || (inputs[i].primary && this.pulse[i] < 10)) {
        this.pulse[i] = 65; sfx.switchFlip();
      }
    }
    const d0 = Math.hypot(this.pos[0][0] - this.pad[0], this.pos[0][1] - this.pad[1]);
    const d1 = Math.hypot(this.pos[1][0] - this.pad[0], this.pos[1][1] - this.pad[1]);
    this.score = Math.max(this.score, Math.round(Math.max(0, 24 - d0 - d1) * 3));
    if (d0 < 1.3 && d1 < 1.3) {
      this.reunited = true; this.score += 50; this.rumble = [0.8, 0.8]; sfx.deliver(3);
    }
    this.stepCount += 1;
  }

  aiInput(idx: 0 | 1): PlayerInput {
    const inp = emptyInput();
    const me = this.pos[idx];
    const ang = wrapAng(Math.atan2(this.pad[1] - me[1], this.pad[0] - me[0]) - this.th[idx]);
    const wall = castRay(BATS_GRID, me[0], me[1], this.th[idx]).dist;
    inp.moveX = wall < 1.1 ? (idx === 0 ? 1 : -1) : Math.abs(ang) > 0.1 ? Math.sign(ang) : 0;
    if (wall >= 0.9) inp.moveY = -1;
    if (this.pulse[idx] < 12) { inp.primary = true; inp.primaryPressed = true; }
    return inp;
  }

  render(_alpha: number, dtSec: number): void {
    this.vfx.update(dtSec);
    this.stage.clear();
    const cfg: TexturedRayConfig = {
      ceilTop: "#02050c", ceilHorizon: "#081c2e", floorHorizon: "#0b1a2a", floorBottom: "#030710",
      fogRgb: [2, 6, 14], wallTex1: "tex_wall_cave", wallTex2: "tex_wall_crystal", gateTex: "tex_wall_crystal",
      accentHex: "#22d3ee", viewmodelKind: "sonar",
    };
    const bright0 = Math.max(0.18, this.pulse[0] / 65);
    const bright1 = Math.max(0.18, this.pulse[1] / 65);
    const ring0 = this.pulse[0] > 42 ? (this.pulse[0] - 42) / 23 : 0;
    const ring1 = this.pulse[1] > 42 ? (this.pulse[1] - 42) / 23 : 0;

    this.stage.renderViewport(
      this.atlas, BATS_GRID, 8, 22, 444, 346, this.pos[0], this.th[0],
      [{ x: this.pad[0], y: this.pad[1], color: "rgba(250,204,21,0.8)", size: 0.72, spriteKey: "crystal_core_gold" }],
      cfg, bright0, 0, ring0, "#22d3ee",
    );
    this.stage.renderViewport(
      this.atlas, BATS_GRID, 468, 22, 444, 346, this.pos[1], this.th[1],
      [{ x: this.pad[0], y: this.pad[1], color: "rgba(250,204,21,0.8)", size: 0.72, spriteKey: "crystal_core_gold" }],
      { ...cfg, accentHex: "#c084fc" }, bright1, 0, ring1, "#c084fc",
    );
    this.stage.flush();

    this.gfx.clear();
    drawMinimap(this.gfx, BATS_GRID, 396, 378, 8, [
      { pos: this.pos[0], th: this.th[0], col: CYAN },
      { pos: this.pos[1], th: this.th[1], col: ROSE },
    ], [{ x: this.pad[0], y: this.pad[1], col: GOLD }]);
  }

  hud(lang: Lang): GameHud {
    const zh = lang === "zh";
    const done = this.isDone();
    return {
      m1Label: zh ? "探路得分" : "SONAR SCORE",
      m1Value: `${this.score}`,
      m1Color: "gold",
      m2Label: zh ? "声呐亮度" : "SONAR GLOW",
      m2Value: `${Math.round((this.pulse[0] / 65) * 100)}%`,
      m2Color: "cyan",
      m3Label: zh ? "距出口距离" : "TO EXIT",
      m3Value: `${Math.hypot(this.pos[0][0] - this.pad[0], this.pos[0][1] - this.pad[1]).toFixed(1)}m`,
      m3Color: "emerald",
      secondsLeft: Math.max(0, Math.ceil(((this.maxSteps - this.stepCount) * this.stepMs) / 1000)),
      statusTag: zh ? "按空格发声呐 · 中央出口会合" : "Pulse Sonar → Reunite at Center",
      done,
      rank: this.reunited ? "S" : this.score >= 45 ? "A" : this.score >= 25 ? "B" : "C",
      verdictText: this.reunited ? (zh ? "声呐指引，双人成功会合！" : "Reunited in the dark!") : (zh ? "继续向中央出口靠近" : "Keep pulsing toward the exit."),
      finalLeftLabel: zh ? "得分" : "Score",
      finalLeftValue: `${this.score}`,
      finalRightLabel: zh ? "状态" : "Status",
      finalRightValue: this.reunited ? "REUNITED" : "TIME UP",
      baselineScore: this.score,
    };
  }

  isDone(): boolean { return this.reunited || this.stepCount >= this.maxSteps; }
  consumeRumble(): [number, number] { const r = this.rumble; this.rumble = [0, 0]; return r; }
  setVisible(v: boolean): void { this.root.visible = v; }
  destroy(): void { this.vfx.clear(); this.stage.texture.destroy(true); this.root.removeChildren(); }
}

// ============================================================================
// 4. prism_heist_25d (Co-op 2.5D Obsidian Optics Lab Laser Refraction)
// ============================================================================
class PrismHeistGame implements ArcadeGameModule {
  id = "prism_heist_25d";
  family = "raycast" as const;
  dimension = "2.5D" as const;
  isPvp = false;
  stepMs = 40;
  boardWidth = 800;
  boardHeight = 560;

  titleZh = "棱镜光路 · 45°激光折射";
  titleEn = "Prism Heist · 2.5D Laser Optics";
  descZh = "2.5D 黑曜石光学实验室！1P旋转发射器瞄准棱镜，2P调整三面 45° 水晶镜片，将激光折进金色受体充能！";
  descEn = "2.5D Obsidian Laser Optics Co-op! P1 aims the emitter beam; P2 rotates 45° crystal mirror prisms into the Gold Receiver!";
  missionZh = "玩法：1P按【A/D 或鼠标】微调左侧激光发射器角度；走到棱镜旁按【空格/左键】旋转镜面 45°，让青色激光经两次折射击中右下金色受体蓄满 100% 过关！";
  missionEn = "Aim the left Laser Emitter with Mouse or A/D; stand near Mirror Prisms and press [Space/Click] to rotate 45° until the beam charges the Gold Receiver to 100%!";
  controlsZh = '<span><kbd>WASD</kbd>/<kbd>🎮左摇杆</kbd> 走动</span><span><kbd>鼠标</kbd> 瞄准发射器</span><span><kbd>Space</kbd>/<kbd>左键</kbd>/<kbd>🎮A</kbd> 旋转棱镜45°</span>';
  controlsEn = '<span><kbd>WASD</kbd> Move</span><span><kbd>Mouse</kbd> Aim Emitter</span><span><kbd>Space</kbd>/<kbd>Click</kbd> Rotate Mirror</span>';

  private root!: Container;
  private gfx = new Graphics();
  private vfx = new VfxManager();
  private mirrorSpr: Sprite[] = [];
  private heroSpr: Sprite[] = [];
  private recvSpr!: Sprite;
  private badges: CalloutBadge[] = [];

  private emitterPos = [80, 280];
  private emitterAng = -0.35;
  private mirrors = [
    { x: 320, y: 150, ang: Math.PI * 0.25 },
    { x: 580, y: 150, ang: -Math.PI * 0.25 },
    { x: 360, y: 420, ang: Math.PI * 0.75 },
  ];
  private receiver = [670, 420];
  private pos = [[160, 280], [450, 260]];
  private charge = 0;
  private solved = 0;
  private score = 0;
  private stepCount = 0;
  private maxSteps = 1200;
  private rumble: [number, number] = [0, 0];

  init(ctx: GameInitContext): void {
    this.root = ctx.root;
    const bg = ctx.atlas.makeBackdrop("bg_prism_lab", this.boardWidth, this.boardHeight, 0.96);
    if (bg) this.root.addChild(bg);
    this.root.addChild(this.gfx, this.vfx.container);

    for (const m of this.mirrors) {
      const sp = new Sprite(ctx.atlas.tex("mirror_prism"));
      sp.anchor.set(0.5); sp.width = 56; sp.height = 56;
      sp.position.set(m.x, m.y);
      this.root.addChild(sp);
      this.mirrorSpr.push(sp);
    }
    this.recvSpr = new Sprite(ctx.atlas.tex("crystal_core_gold"));
    this.recvSpr.anchor.set(0.5); this.recvSpr.width = 58; this.recvSpr.height = 58;
    this.recvSpr.position.set(this.receiver[0], this.receiver[1]);
    this.root.addChild(this.recvSpr);

    this.heroSpr = [
      new Sprite(ctx.atlas.tex("hero_operative_p1")),
      new Sprite(ctx.atlas.tex("hero_operative_p2")),
    ];
    for (const h of this.heroSpr) {
      h.anchor.set(0.5, 0.6); h.width = 58; h.height = 58;
      this.root.addChild(h);
    }

    this.badges = [
      new CalloutBadge("1P 激光师", CYAN, 0xecfeff, 11, true),
      new CalloutBadge("AI 棱镜师", ROSE, 0xffe4e6, 11, true),
    ];
    for (const b of this.badges) this.root.addChild(b.view);
    const br = new CalloutBadge("⚡ 金色受体", GOLD, 0xfef9c3, 10.5, false);
    br.view.position.set(this.receiver[0], this.receiver[1] - 42);
    this.root.addChild(br.view);
    this.restart();
  }

  restart(): void {
    this.emitterAng = -0.25;
    this.mirrors = [
      { x: 320, y: 150, ang: Math.PI * 0.1 },
      { x: 580, y: 150, ang: -Math.PI * 0.1 },
      { x: 360, y: 420, ang: Math.PI * 0.5 },
    ];
    this.pos = [[160, 280], [450, 260]];
    this.charge = 0;
    this.solved = 0;
    this.score = 0;
    this.stepCount = 0;
    this.vfx.clear();
  }

  private traceBeam(): { pts: Array<[number, number]>; hitReceiver: boolean } {
    const pts: Array<[number, number]> = [[this.emitterPos[0], this.emitterPos[1]]];
    let ox = this.emitterPos[0], oy = this.emitterPos[1];
    let dx = Math.cos(this.emitterAng), dy = Math.sin(this.emitterAng);
    let hitReceiver = false;

    for (let bounce = 0; bounce < 4; bounce++) {
      let bestT = 950;
      let hitKind: "wall" | "mirror" | "recv" = "wall";
      let hitM = -1;

      const rx = this.receiver[0] - ox, ry = this.receiver[1] - oy;
      const projR = rx * dx + ry * dy;
      if (projR > 10) {
        const perp = Math.abs(rx * dy - ry * dx);
        if (perp < 30 && projR < bestT) { bestT = projR; hitKind = "recv"; }
      }
      for (let i = 0; i < this.mirrors.length; i++) {
        const m = this.mirrors[i];
        const mx = m.x - ox, my = m.y - oy;
        const proj = mx * dx + my * dy;
        if (proj > 25 && proj < bestT && Math.abs(mx * dy - my * dx) < 32) {
          bestT = proj; hitKind = "mirror"; hitM = i;
        }
      }
      const ex = ox + dx * bestT, ey = oy + dy * bestT;
      pts.push([ex, ey]);
      if (hitKind === "recv") { hitReceiver = true; break; }
      if (hitKind === "mirror" && hitM >= 0) {
        const m = this.mirrors[hitM];
        const nx = Math.cos(m.ang), ny = Math.sin(m.ang);
        const dot = dx * nx + dy * ny;
        dx = dx - 2 * dot * nx;
        dy = dy - 2 * dot * ny;
        ox = m.x; oy = m.y;
      } else break;
    }
    return { pts, hitReceiver };
  }

  step(p0: PlayerInput, p1: PlayerInput): void {
    if (this.isDone()) return;
    const inputs = [p0, p1];
    for (let i = 0; i < 2; i++) {
      this.pos[i][0] = Math.max(40, Math.min(this.boardWidth - 40, this.pos[i][0] + inputs[i].moveX * 5.2));
      this.pos[i][1] = Math.max(40, Math.min(this.boardHeight - 40, this.pos[i][1] + inputs[i].moveY * 5.2));
      if (inputs[i].primaryPressed) {
        for (const m of this.mirrors) {
          if (Math.hypot(this.pos[i][0] - m.x, this.pos[i][1] - m.y) < 92) {
            m.ang = wrapAng(m.ang + Math.PI * 0.125);
            sfx.switchFlip();
            this.vfx.burst(m.x, m.y, CYAN, 8, 95);
            break;
          }
        }
      }
    }
    if (p0.aimBoardX !== null && p0.aimBoardY !== null) {
      this.emitterAng = Math.max(-1.1, Math.min(1.1, Math.atan2(p0.aimBoardY - this.emitterPos[1], p0.aimBoardX - this.emitterPos[0])));
    } else if (Math.abs(p0.moveY) > 0.25) {
      this.emitterAng = Math.max(-1.1, Math.min(1.1, this.emitterAng + p0.moveY * 0.035));
    }

    const { hitReceiver } = this.traceBeam();
    if (hitReceiver) {
      this.charge = Math.min(100, this.charge + 2.5);
      this.score += 0.35;
      if (this.charge >= 100) {
        this.solved += 1; this.score += 50; this.charge = 0;
        this.rumble = [0.7, 0.7]; sfx.deliver(3);
        this.vfx.burst(this.receiver[0], this.receiver[1], GOLD, 24, 210);
        this.vfx.popup(this.receiver[0] - 40, this.receiver[1] - 32, "+50 折射充能满!", GOLD, 18);
        this.mirrors.forEach((m) => { m.ang = wrapAng(m.ang + 0.55); });
      }
    } else {
      this.charge = Math.max(0, this.charge - 0.5);
    }
    this.stepCount += 1;
  }

  aiInput(idx: 0 | 1): PlayerInput {
    const inp = emptyInput();
    if (idx === 0) {
      const wantAng = Math.atan2(this.mirrors[0].y - this.emitterPos[1], this.mirrors[0].x - this.emitterPos[0]);
      inp.aimBoardX = this.emitterPos[0] + Math.cos(wantAng) * 200;
      inp.aimBoardY = this.emitterPos[1] + Math.sin(wantAng) * 200;
      return inp;
    }
    const { hitReceiver } = this.traceBeam();
    if (hitReceiver) return inp;
    const targetM = this.mirrors[Math.floor(this.stepCount / 28) % 2];
    const dx = targetM.x - this.pos[1][0], dy = targetM.y - this.pos[1][1], d = Math.hypot(dx, dy) || 1;
    if (d > 48) { inp.moveX = dx / d; inp.moveY = dy / d; }
    else if (this.stepCount % 10 === 0) { inp.primary = true; inp.primaryPressed = true; }
    return inp;
  }

  render(_alpha: number, dtSec: number, rctx: RenderContext): void {
    const g = this.gfx;
    g.clear();
    this.vfx.update(dtSec);

    const { pts, hitReceiver } = this.traceBeam();
    // Glowing layered optical beam (outer bloom halo + core)
    if (pts.length >= 2) {
      g.moveTo(pts[0][0], pts[0][1]);
      for (let i = 1; i < pts.length; i++) g.lineTo(pts[i][0], pts[i][1]);
      g.stroke({ color: hitReceiver ? GOLD : CYAN, width: 12, alpha: 0.28, cap: "round", join: "round" });
      g.moveTo(pts[0][0], pts[0][1]);
      for (let i = 1; i < pts.length; i++) g.lineTo(pts[i][0], pts[i][1]);
      g.stroke({ color: hitReceiver ? 0xfef08a : 0xe0f2fe, width: 3.5, alpha: 0.98, cap: "round", join: "round" });
    }

    // Emitter turret
    g.circle(this.emitterPos[0], this.emitterPos[1], 24).fill(0x1e293b).stroke({ color: CYAN, width: 3 });
    g.moveTo(this.emitterPos[0], this.emitterPos[1])
      .lineTo(this.emitterPos[0] + Math.cos(this.emitterAng) * 34, this.emitterPos[1] + Math.sin(this.emitterAng) * 34)
      .stroke({ color: CYAN, width: 8, cap: "round" });

    // Receiver charge halo
    g.circle(this.receiver[0], this.receiver[1], 32).fill({ color: GOLD, alpha: 0.14 + (this.charge / 100) * 0.35 }).stroke({ color: GOLD, width: 3 });

    for (let i = 0; i < this.mirrors.length; i++) {
      this.mirrorSpr[i].rotation = this.mirrors[i].ang;
    }

    for (let i = 0; i < 2; i++) {
      const px = this.pos[i][0], py = this.pos[i][1];
      const col = i === 0 ? CYAN : ROSE;
      g.ellipse(px, py + 20, 20, 8).fill({ color: 0x020617, alpha: 0.55 });
      this.heroSpr[i].position.set(px, py);
      this.badges[i].setStyle(i === 0 ? (rctx.lang === "zh" ? "1P 激光师" : "1P AIM") : (rctx.lang === "zh" ? "AI 棱镜师" : "AI PRISM"), col, 0xf8fafc);
      this.badges[i].view.position.set(px, py - 38);
    }
  }

  hud(lang: Lang): GameHud {
    const zh = lang === "zh";
    const done = this.isDone();
    return {
      m1Label: zh ? "光学得分" : "OPTICS SCORE",
      m1Value: `${Math.round(this.score)}`,
      m1Color: "gold",
      m2Label: zh ? "受体充能" : "CHARGE",
      m2Value: `${Math.round(this.charge)}%`,
      m2Color: "cyan",
      m3Label: zh ? "过关次数" : "SOLVED",
      m3Value: `${this.solved}`,
      m3Color: "emerald",
      secondsLeft: Math.max(0, Math.ceil(((this.maxSteps - this.stepCount) * this.stepMs) / 1000)),
      statusTag: zh ? "旋转棱镜 45° · 折射激光充能" : "Rotate Prisms 45° → Charge Receiver",
      done,
      rank: this.solved >= 3 ? "S" : this.solved >= 2 ? "A" : this.solved >= 1 ? "B" : "C",
      verdictText: zh ? `成功破解 ${this.solved} 组激光折射！` : `Solved ${this.solved} optics puzzles!`,
      finalLeftLabel: zh ? "得分" : "Score",
      finalLeftValue: `${Math.round(this.score)}`,
      finalRightLabel: zh ? "破解关数" : "Solved",
      finalRightValue: `${this.solved}`,
      baselineScore: this.score,
    };
  }

  isDone(): boolean { return this.stepCount >= this.maxSteps; }
  consumeRumble(): [number, number] { const r = this.rumble; this.rumble = [0, 0]; return r; }
  setVisible(v: boolean): void { this.root.visible = v; }
  destroy(): void { this.vfx.clear(); this.root.removeChildren(); }
}

export const GAMES: ArcadeGameModule[] = [
  new CorridorLaserTagGame(),
  new VaultHeistGame(),
  new EchoBatsGame(),
  new PrismHeistGame(),
];
