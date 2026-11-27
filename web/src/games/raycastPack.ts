/**
 * Batch 5 Web Pack — 3 First-Person 3D DDA Raycasters + 1 Top-Down 2.5D Laser Optics Puzzle:
 * - corridor_lasertag_3d (1v1 PvP Split-Screen / FPV DDA Raycast Laser Tag)
 * - vault_heist_3d (Co-op FPV Hacker & Carrier Stealth Heist with Patrol Sentries)
 * - echo_bats_3d (Co-op Pitch-Black Sonar Echolocation Maze Reunion)
 * - prism_heist_25d (Co-op 2.5D Laser Beam + 45° Rotatable Mirrors)
 */

import { Container, Graphics, Sprite, Text } from "pixi.js";
import { sfx } from "../audio/sfx";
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

function castRay(grid: number[][], ox: number, oy: number, ang: number): { dist: number; code: number; side: number } {
  const dx = Math.abs(Math.cos(ang)) < 1e-6 ? 1e-6 : Math.cos(ang);
  const dy = Math.abs(Math.sin(ang)) < 1e-6 ? 1e-6 : Math.sin(ang);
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
    if (mx < 0 || mx >= 16 || my < 0 || my >= 16) return { dist: t, code: 1, side: takeX ? 0 : 1 };
    const code = grid[my][mx];
    if (code > 0) return { dist: Math.max(0.05, t), code, side: takeX ? 0 : 1 };
  }
  return { dist: 16, code: 0, side: 0 };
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

function renderRaycastViewport(
  g: Graphics,
  grid: number[][],
  vx: number,
  vy: number,
  vw: number,
  vh: number,
  camPos: number[],
  camTh: number,
  entities: Array<{ x: number; y: number; color: number; size: number }>,
  palette: { ceil: number; floor: number; wall1: number; wall2: number; gate: number },
  darkFactor = 1.0,
): void {
  // Ceiling & Floor gradients
  g.rect(vx, vy, vw, vh * 0.5).fill(palette.ceil);
  g.rect(vx, vy + vh * 0.5, vw, vh * 0.5).fill(palette.floor);

  const cols = 72;
  const colW = vw / cols;
  const zbuf: number[] = [];

  for (let c = 0; c < cols; c++) {
    const relA = ((c + 0.5) / cols - 0.5) * FOV;
    const hit = castRay(grid, camPos[0], camPos[1], camTh + relA);
    const perpD = Math.max(0.15, hit.dist * Math.cos(relA));
    zbuf.push(perpD);
    const h = Math.min(vh, (vh * 0.85) / perpD);
    const y0 = vy + (vh - h) * 0.5;
    const baseCol = hit.code === 3 ? palette.gate : hit.code === 2 ? palette.wall2 : palette.wall1;
    const shade = Math.max(0.08, Math.min(1, (1.15 - perpD / 13) * (hit.side === 1 ? 0.78 : 1.0) * darkFactor));
    const r = Math.round(((baseCol >> 16) & 255) * shade);
    const gr = Math.round(((baseCol >> 8) & 255) * shade);
    const b = Math.round((baseCol & 255) * shade);
    const shaded = (r << 16) | (gr << 8) | b;
    g.rect(vx + c * colW, y0, colW + 0.8, h).fill(shaded);
  }

  // Billboard sprites depth-tested against zbuf
  const sorted = [...entities]
    .map((e) => ({ ...e, d: Math.hypot(e.x - camPos[0], e.y - camPos[1]) }))
    .sort((a, b) => b.d - a.d);

  for (const e of sorted) {
    if (e.d < 0.25) continue;
    const ang = wrapAng(Math.atan2(e.y - camPos[1], e.x - camPos[0]) - camTh);
    if (Math.abs(ang) > FOV * 0.62) continue;
    const u = 0.5 + ang / FOV;
    const ci = Math.max(0, Math.min(cols - 1, Math.floor(u * cols)));
    if (e.d > zbuf[ci] + 0.2) continue;
    const sx = vx + u * vw;
    const sh = Math.min(vh * 0.85, (vh * e.size) / e.d);
    const sw = sh * 0.55;
    g.roundRect(sx - sw * 0.5, vy + vh * 0.5 - sh * 0.45, sw, sh, 6)
      .fill({ color: e.color, alpha: Math.max(0.25, darkFactor) })
      .stroke({ color: 0xffffff, width: 1.5, alpha: 0.7 });
  }

  // Crosshair & border
  g.moveTo(vx + vw * 0.5 - 8, vy + vh * 0.5).lineTo(vx + vw * 0.5 + 8, vy + vh * 0.5).stroke({ color: 0xffffff, width: 2, alpha: 0.8 });
  g.moveTo(vx + vw * 0.5, vy + vh * 0.5 - 8).lineTo(vx + vw * 0.5, vy + vh * 0.5 + 8).stroke({ color: 0xffffff, width: 2, alpha: 0.8 });
  g.rect(vx, vy, vw, vh).stroke({ color: 0x38bdf8, width: 2.5 });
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
  g.roundRect(mx - 4, my - 4, 16 * cell + 8, 16 * cell + 8, 8).fill({ color: 0x050b18, alpha: 0.85 }).stroke({ color: 0x334155, width: 2 });
  for (let y = 0; y < 16; y++) {
    for (let x = 0; x < 16; x++) {
      const c = grid[y][x];
      if (c > 0) {
        g.rect(mx + x * cell, my + y * cell, cell, cell).fill(c === 3 ? ROSE : c === 2 ? CYAN : 0x334155);
      }
    }
  }
  for (const m of marks) {
    g.circle(mx + m.x * cell, my + m.y * cell, cell * 0.45).fill(m.col);
  }
  for (const a of agents) {
    const ax = mx + a.pos[0] * cell, ay = my + a.pos[1] * cell;
    g.circle(ax, ay, cell * 0.45).fill(a.col);
    g.moveTo(ax, ay).lineTo(ax + Math.cos(a.th) * cell * 1.3, ay + Math.sin(a.th) * cell * 1.3).stroke({ color: 0xffffff, width: 2 });
  }
}

// ============================================================================
// 1. corridor_lasertag_3d (1v1 PvP Split-Screen FPV Raycast Laser Tag)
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
  descZh = "真·第一人称 3D DDA 光线投射双人分屏对战！在霓虹迷宫里走位转向、准星锁敌、连发脉冲镭射！";
  descEn = "True First-Person 3D DDA Raycasting split-screen 1v1! Navigate neon corridors, track the minimap, and hitscan-snipe your rival!";
  missionZh = "玩法：左侧是你(1P)的第一人称 3D 视角，右侧是对手视角，中央为雷达小地图！W/S前后移动、A/D（或鼠标左右）转向，按【左键/空格】发射镭射激光命中红方！";
  missionEn = "Left viewport is YOUR First-Person 3D view; center is the tactical minimap! W/S forward/back, A/D turn, [Click/Space] fires hitscan laser!";
  controlsZh = '<span><kbd>W/S</kbd> 前进/后退</span><span><kbd>A/D</kbd>/<kbd>🎮右摇杆</kbd> 左右转向</span><span><kbd>左键</kbd>/<kbd>Space</kbd>/<kbd>🎮RT</kbd> 发射激光</span><span><kbd>Shift</kbd> 冲刺</span>';
  controlsEn = '<span><kbd>W/S</kbd> Forward/Back</span><span><kbd>A/D</kbd>/<kbd>🎮R-Stick</kbd> Turn</span><span><kbd>Click</kbd>/<kbd>Space</kbd> Fire Laser</span><span><kbd>Shift</kbd> Sprint</span>';

  private root!: Container;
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
    this.root.addChild(this.gfx, this.vfx.container);
    this.lbl1 = new Text({ text: "1P FPV VIEW", style: { fontFamily: "'JetBrains Mono'", fontSize: 12, fontWeight: "800", fill: CYAN } });
    this.lbl1.position.set(16, 12);
    this.lbl2 = new Text({ text: "2P / AI VIEW", style: { fontFamily: "'JetBrains Mono'", fontSize: 12, fontWeight: "800", fill: ROSE } });
    this.lbl2.position.set(474, 12);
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
        this.cd[i] = 14; this.shotFlash[i] = 4; sfx.laser();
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
    const g = this.gfx;
    g.clear();
    this.vfx.update(dtSec);

    const pal = { ceil: 0x091021, floor: 0x162033, wall1: 0x3b82f6, wall2: 0x06b6d4, gate: 0xf43f5e };
    renderRaycastViewport(g, LT_GRID, 8, 34, 444, 340, this.pos[0], this.th[0], [{ x: this.pos[1][0], y: this.pos[1][1], color: ROSE, size: 0.72 }], pal);
    renderRaycastViewport(g, LT_GRID, 468, 34, 444, 340, this.pos[1], this.th[1], [{ x: this.pos[0][0], y: this.pos[0][1], color: CYAN, size: 0.72 }], pal);

    if (this.shotFlash[0] > 0) g.moveTo(230, 370).lineTo(230, 204).stroke({ color: CYAN, width: 6 });
    if (this.shotFlash[1] > 0) g.moveTo(690, 370).lineTo(690, 204).stroke({ color: ROSE, width: 6 });

    // Bottom center radar minimap
    drawMinimap(g, LT_GRID, 396, 384, 8, [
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
      statusTag: zh ? "DDA 第一人称 3D 双分屏" : "FPV 3D Raycast Split-Screen",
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
  destroy(): void { this.vfx.clear(); this.root.removeChildren(); }
}

// ============================================================================
// 2. vault_heist_3d (Co-op FPV Hacker & Carrier Stealth Heist)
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
  descZh = "第一人称 3D 双人特工潜行！1P黑客破解终端关闭激光门，2P搬运员避开巡逻哨兵偷走金库核心撤离！";
  descEn = "First-Person 3D Stealth Co-op! P1 Hacker cracks terminals to disable laser gates; P2 Carrier sneaks past sentries to extract the Vault Core!";
  missionZh = "玩法：1P(黑客)走到青色终端按住【空格】骇入开启红色激光门，让AI搬运员潜入中区偷走金色【金库核心】并送至右下撤离电梯(+15)！";
  missionEn = "P1 Hacker holds [Space] at Cyan Terminals to open Red Laser Gates so P2 Carrier steals the Gold Vault Core and extracts at bottom-right (+15)!";
  controlsZh = '<span><kbd>W/S</kbd> 前后</span><span><kbd>A/D</kbd> 转向</span><span><kbd>Space</kbd>/<kbd>左键</kbd>/<kbd>🎮A</kbd> 骇入终端</span>';
  controlsEn = '<span><kbd>W/S</kbd> Move</span><span><kbd>A/D</kbd> Turn</span><span><kbd>Space</kbd>/<kbd>Click</kbd> Hack Terminal</span>';

  private readonly baseGrid = parseMap(VAULT_ROWS);
  private readonly terms = [[2.5, 2.5], [12.5, 6.5]];
  private readonly coreHome = [10.5, 4.5];
  private readonly exitPos = [12.5, 14.5];
  private root!: Container;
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
    this.root.addChild(this.gfx, this.vfx.container);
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
        }
      } else {
        this.hold[t] = Math.max(0, this.hold[t] - 1);
      }
    }
    if (!this.hasCore && Math.hypot(this.pos[1][0] - this.coreHome[0], this.pos[1][1] - this.coreHome[1]) < 0.9) {
      this.hasCore = true; this.score += 10; sfx.pickup();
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
    const g = this.gfx;
    g.clear();
    this.vfx.update(dtSec);
    const grid = this.curGrid();
    const pal = { ceil: 0x090d16, floor: 0x1c1917, wall1: 0x475569, wall2: 0x0ea5e9, gate: 0xf43f5e };
    const ents0 = [
      { x: this.pos[1][0], y: this.pos[1][1], color: EMERALD, size: 0.7 },
      { x: this.terms[0][0], y: this.terms[0][1], color: CYAN, size: 0.45 },
      { x: this.terms[1][0], y: this.terms[1][1], color: CYAN, size: 0.45 },
    ];
    const ents1 = [
      { x: this.pos[0][0], y: this.pos[0][1], color: CYAN, size: 0.7 },
      ...(!this.hasCore ? [{ x: this.coreHome[0], y: this.coreHome[1], color: GOLD, size: 0.55 }] : []),
      { x: this.exitPos[0], y: this.exitPos[1], color: EMERALD, size: 0.6 },
    ];
    renderRaycastViewport(g, grid, 8, 22, 444, 346, this.pos[0], this.th[0], ents0, pal);
    renderRaycastViewport(g, grid, 468, 22, 444, 346, this.pos[1], this.th[1], ents1, pal);
    drawMinimap(g, grid, 396, 378, 8, [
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
  destroy(): void { this.vfx.clear(); this.root.removeChildren(); }
}

// ============================================================================
// 3. echo_bats_3d (Co-op Pitch-Black Sonar Echolocation FPV)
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
  descZh = "漆黑无光的 3D 第一人称地下洞窟！按空格发出【超声波脉冲】照亮岩壁 2 秒，与队友会合抵达中央绿色出口！";
  descEn = "Pitch-dark FPV 3D cave! Emit Sonar Pulses with Space to illuminate cave walls briefly and reunite with your partner on the center pad!";
  missionZh = "玩法：洞窟漆黑一片！按【空格/左键】释放声呐脉冲瞬间点亮 3D 视野与底部小地图，沿着走廊向中央金色发光出口与队友会合(+50)！";
  missionEn = "Cave is pitch-black! Press [Space/Click] to fire Sonar Pulses that illuminate your 3D view & minimap, then reunite at the center Gold Pad (+50)!";
  controlsZh = '<span><kbd>W/S</kbd> 前进/后退</span><span><kbd>A/D</kbd> 转向</span><span><kbd>Space</kbd>/<kbd>左键</kbd>/<kbd>🎮A</kbd> 发射声呐脉冲</span>';
  controlsEn = '<span><kbd>W/S</kbd> Move</span><span><kbd>A/D</kbd> Turn</span><span><kbd>Space</kbd>/<kbd>Click</kbd> Sonar Pulse</span>';

  private readonly pad = [8.5, 7.5];
  private root!: Container;
  private gfx = new Graphics();
  private vfx = new VfxManager();
  private pos = [[2.5, 1.5], [7.5, 14.5]];
  private th = [0, -Math.PI * 0.5];
  private pulse = [45, 45];
  private reunited = false;
  private score = 0;
  private stepCount = 0;
  private maxSteps = 1200;
  private rumble: [number, number] = [0, 0];

  init(ctx: GameInitContext): void {
    this.root = ctx.root;
    this.root.addChild(this.gfx, this.vfx.container);
    this.restart();
  }

  restart(): void {
    this.pos = [[2.5, 1.5], [7.5, 14.5]];
    this.th = [0, -Math.PI * 0.5];
    this.pulse = [55, 55];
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
    const g = this.gfx;
    g.clear();
    this.vfx.update(dtSec);
    const pal = { ceil: 0x02040a, floor: 0x080f1d, wall1: 0x22d3ee, wall2: 0x38bdf8, gate: 0xfacc15 };
    const bright0 = Math.max(0.12, this.pulse[0] / 65);
    const bright1 = Math.max(0.12, this.pulse[1] / 65);
    renderRaycastViewport(g, BATS_GRID, 8, 22, 444, 346, this.pos[0], this.th[0], [{ x: this.pad[0], y: this.pad[1], color: GOLD, size: 0.65 }], pal, bright0);
    renderRaycastViewport(g, BATS_GRID, 468, 22, 444, 346, this.pos[1], this.th[1], [{ x: this.pad[0], y: this.pad[1], color: GOLD, size: 0.65 }], pal, bright1);
    drawMinimap(g, BATS_GRID, 396, 378, 8, [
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
  destroy(): void { this.vfx.clear(); this.root.removeChildren(); }
}

// ============================================================================
// 4. prism_heist_25d (Co-op 2.5D Laser Optics Mirror Puzzle)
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
  descZh = "2.5D 光学解谜！1P旋转发射器瞄准棱镜，2P走近并旋转三面 45° 光学镜片，将激光折进金色受体充能！";
  descEn = "2.5D Laser Optics Co-op! P1 aims the emitter beam; P2 positions and rotates 45° mirror prisms to bounce the beam into the Gold Receiver!";
  missionZh = "玩法：1P按【A/D 或鼠标】微调左侧激光发射器角度；走到棱镜旁按【空格/左键】旋转镜面 45°，让青色激光经两次折射击中右下金色受体蓄满 100% 过关！";
  missionEn = "Aim the left Laser Emitter with Mouse or A/D; stand near Mirror Prisms and press [Space/Click] to rotate 45° until the beam charges the Gold Receiver to 100%!";
  controlsZh = '<span><kbd>WASD</kbd>/<kbd>🎮左摇杆</kbd> 走动</span><span><kbd>鼠标</kbd> 瞄准发射器</span><span><kbd>Space</kbd>/<kbd>左键</kbd>/<kbd>🎮A</kbd> 旋转棱镜45°</span>';
  controlsEn = '<span><kbd>WASD</kbd> Move</span><span><kbd>Mouse</kbd> Aim Emitter</span><span><kbd>Space</kbd>/<kbd>Click</kbd> Rotate Mirror</span>';

  private root!: Container;
  private gfx = new Graphics();
  private vfx = new VfxManager();
  private mirrorSpr: Sprite[] = [];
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
    this.root.addChild(this.gfx, this.vfx.container);
    for (const m of this.mirrors) {
      const sp = new Sprite(ctx.atlas.tex("mirror_prism"));
      sp.anchor.set(0.5); sp.width = 48; sp.height = 48;
      sp.position.set(m.x, m.y);
      this.root.addChild(sp);
      this.mirrorSpr.push(sp);
    }
    this.badges = [
      new CalloutBadge("1P 激光师", CYAN, 0xecfeff, 11, true),
      new CalloutBadge("AI 棱镜师", ROSE, 0xffe4e6, 11, true),
    ];
    for (const b of this.badges) this.root.addChild(b.view);
    const br = new CalloutBadge("⚡ 金色受体", GOLD, 0xfef9c3, 10.5, false);
    br.view.position.set(this.receiver[0], this.receiver[1] - 36);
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

      // Receiver sphere intersection (radius 30)
      const rx = this.receiver[0] - ox, ry = this.receiver[1] - oy;
      const projR = rx * dx + ry * dy;
      if (projR > 10) {
        const perp = Math.abs(rx * dy - ry * dx);
        if (perp < 30 && projR < bestT) { bestT = projR; hitKind = "recv"; }
      }
      // Mirror intersections (radius 32)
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
      this.pos[i][0] = Math.max(40, Math.min(760, this.pos[i][0] + inputs[i].moveX * 5.2));
      this.pos[i][1] = Math.max(40, Math.min(520, this.pos[i][1] + inputs[i].moveY * 5.2));
      if (inputs[i].primaryPressed) {
        for (const m of this.mirrors) {
          if (Math.hypot(this.pos[i][0] - m.x, this.pos[i][1] - m.y) < 75) {
            m.ang = wrapAng(m.ang + Math.PI / 8);
            sfx.switchFlip();
          }
        }
      }
    }
    if (p0.aimBoardX !== null && p0.aimBoardY !== null) {
      this.emitterAng = Math.atan2(p0.aimBoardY - this.emitterPos[1], p0.aimBoardX - this.emitterPos[0]);
    } else if (Math.abs(p0.stickAimY) > 0.2) {
      this.emitterAng += p0.stickAimY * 0.04;
    }

    const { hitReceiver } = this.traceBeam();
    if (hitReceiver) {
      this.charge += 2.2; this.score += 1.2;
      if (this.charge >= 100) {
        this.solved += 1; this.score += 50; this.charge = 0;
        this.rumble = [0.7, 0.7]; sfx.deliver(3);
        this.vfx.burst(this.receiver[0], this.receiver[1], GOLD, 24, 200);
        this.vfx.popup(this.receiver[0] - 40, this.receiver[1] - 30, "+50 光路接通!", GOLD, 18);
        this.mirrors[0].ang += 0.6; this.mirrors[1].ang -= 0.5;
      }
    } else {
      this.charge = Math.max(0, this.charge - 0.3);
    }
    this.stepCount += 1;
  }

  aiInput(idx: 0 | 1): PlayerInput {
    const inp = emptyInput();
    if (idx === 0) {
      inp.aimBoardX = this.mirrors[0].x; inp.aimBoardY = this.mirrors[0].y;
      return inp;
    }
    // AI tunes mirror 0 -> mirror 1 -> receiver
    const targetAngs = [Math.atan2(0.45, 0.89), Math.atan2(-0.85, 0.52)];
    for (let m = 0; m < 2; m++) {
      if (Math.abs(wrapAng(this.mirrors[m].ang - targetAngs[m])) > 0.22) {
        const dx = this.mirrors[m].x - this.pos[1][0], dy = this.mirrors[m].y - this.pos[1][1];
        const d = Math.hypot(dx, dy) || 1;
        if (d > 50) { inp.moveX = dx / d; inp.moveY = dy / d; }
        else if (this.stepCount % 8 === 0) { inp.primary = true; inp.primaryPressed = true; }
        return inp;
      }
    }
    return inp;
  }

  render(_alpha: number, dtSec: number, rctx: RenderContext): void {
    const g = this.gfx;
    g.clear();
    this.vfx.update(dtSec);

    g.roundRect(0, 0, this.boardWidth, this.boardHeight, 12).fill(0x090f1d).stroke({ color: 0x334155, width: 3 });
    const { pts, hitReceiver } = this.traceBeam();
    for (let i = 0; i < pts.length - 1; i++) {
      g.moveTo(pts[i][0], pts[i][1]).lineTo(pts[i + 1][0], pts[i + 1][1]).stroke({ color: hitReceiver ? GOLD : CYAN, width: hitReceiver ? 6 : 4, alpha: 0.9 });
    }
    // Emitter & Receiver
    g.circle(this.emitterPos[0], this.emitterPos[1], 22).fill(CYAN).stroke({ color: 0xffffff, width: 3 });
    g.circle(this.receiver[0], this.receiver[1], 28).fill(hitReceiver ? GOLD : 0x334155).stroke({ color: GOLD, width: 3 });
    // Charge bar
    g.rect(this.receiver[0] - 32, this.receiver[1] + 34, 64, 8).fill(0x1e293b);
    g.rect(this.receiver[0] - 32, this.receiver[1] + 34, 64 * (this.charge / 100), 8).fill(EMERALD);

    // Mirrors
    for (let i = 0; i < this.mirrors.length; i++) {
      const m = this.mirrors[i];
      this.mirrorSpr[i].position.set(m.x, m.y);
      this.mirrorSpr[i].rotation = m.ang;
      const tx = -Math.sin(m.ang) * 28, ty = Math.cos(m.ang) * 28;
      g.moveTo(m.x - tx, m.y - ty).lineTo(m.x + tx, m.y + ty).stroke({ color: 0xe0f2fe, width: 5 });
    }
    for (let i = 0; i < 2; i++) {
      const col = i === 0 ? CYAN : ROSE;
      g.circle(this.pos[i][0], this.pos[i][1], 16).fill(col).stroke({ color: 0xffffff, width: 2.5 });
      this.badges[i].setStyle(i === 0 ? (rctx.lang === "zh" ? "1P 发射师" : "1P EMITTER") : (rctx.lang === "zh" ? "AI 棱镜师" : "AI PRISM"), col, 0xf8fafc);
      this.badges[i].view.position.set(this.pos[i][0], this.pos[i][1] - 28);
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
      m3Label: zh ? "接通次数" : "SOLVED",
      m3Value: `${this.solved}`,
      m3Color: "emerald",
      secondsLeft: Math.max(0, Math.ceil(((this.maxSteps - this.stepCount) * this.stepMs) / 1000)),
      statusTag: zh ? "鼠标瞄发射器 · 空格转棱镜" : "Aim Emitter · Rotate Prisms",
      done,
      rank: this.solved >= 3 ? "S" : this.solved >= 2 ? "A" : this.solved >= 1 ? "B" : "C",
      verdictText: zh ? `成功接通 ${this.solved} 次激光折射谜题！` : `Solved ${this.solved} optics circuits!`,
      finalLeftLabel: zh ? "得分" : "Score",
      finalLeftValue: `${Math.round(this.score)}`,
      finalRightLabel: zh ? "通关数" : "Solved",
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
