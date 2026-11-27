/**
 * Batch 3 Web Pack — 3 Twin-Stick / 360° Mouse-Aim Games (25Hz, PixiJS v8 + Blender Sprites):
 * - suroi_duel_v2 (1v1 PvP Battle-Royale with Loot Crates, Cover Rocks & Shrinking Storm)
 * - ricochet_tanks_v2 (1v1 PvP Wall-Bouncing Bank-Shot Tanks)
 * - knights_archers_v2 (Co-op Asymmetric Vanguard Knight + Arcane Ranger Wave Defense)
 */

import { Container, Graphics, Sprite } from "pixi.js";
import { sfx } from "../audio/sfx";
import { CalloutBadge, VfxManager } from "../render/vfx";
import {
  ArcadeGameModule,
  emptyInput,
  GameHud,
  GameInitContext,
  Lang,
  PlayerInput,
  PlayMode,
  RenderContext,
} from "./types";

const CYAN = 0x22d3ee;
const ROSE = 0xfb7185;
const GOLD = 0xfacc15;
const EMERALD = 0x34d399;
const AMBER = 0xf59e0b;
const DT = 0.04;

function resolveAim(inp: PlayerInput, px: number, py: number, fallbackAng: number): number {
  if (inp.aimBoardX !== null && inp.aimBoardY !== null) {
    return Math.atan2(inp.aimBoardY - py, inp.aimBoardX - px);
  }
  if (Math.hypot(inp.stickAimX, inp.stickAimY) > 0.25) {
    return Math.atan2(inp.stickAimY, inp.stickAimX);
  }
  if (Math.hypot(inp.moveX, inp.moveY) > 0.25) {
    return Math.atan2(inp.moveY, inp.moveX);
  }
  return fallbackAng;
}

function who(idx: 0 | 1, mode: PlayMode, pvp: boolean, lang: Lang): string {
  const zh = lang === "zh";
  if (mode === "ai_duo") return idx === 0 ? "AI-1" : "AI-2";
  if (idx === 0) return zh ? "1P 你" : "1P YOU";
  if (mode === "coop_2p") return "2P";
  return pvp ? (zh ? "AI 对手" : "AI RIVAL") : (zh ? "AI 队友" : "AI PARTNER");
}

// ============================================================================
// 1. suroi_duel_v2 (1v1 PvP Battle-Royale)
// ============================================================================
class SuroiDuelGame implements ArcadeGameModule {
  id = "suroi_duel_v2";
  family = "twinstick" as const;
  dimension = "2D" as const;
  isPvp = true;
  stepMs = 40;
  boardWidth = 828;
  boardHeight = 644;

  titleZh = "荒野缩圈 · 键鼠大逃杀";
  titleEn = "Suroi Duel · 2D Battle Royale";
  descZh = "2D 大逃杀 1v1！鼠标 360° 瞄准打爆木箱升级冲锋枪/狙击枪与护盾，利用巨石掩体在缩圈中淘汰对手！";
  descEn = "1v1 2D Battle Royale! Aim 360° with mouse/right-stick, smash loot crates for SMG/Rifle & shields, and survive the shrinking storm!";
  missionZh = "玩法：WASD走位 + 鼠标360°瞄准 + 左键/空格开火！先打碎木箱升级强力武器和护盾，躲避红色缩圈，先拿下 5 杀或得分领先获胜！";
  missionEn = "Move WASD + 360° Mouse Aim + Left-Click/Space to Fire! Break loot crates for SMG/Rifle + shields, stay inside the shrinking zone, and outscore your rival!";
  controlsZh = '<span><kbd>WASD</kbd>/<kbd>🎮左摇杆</kbd> 走位</span><span><kbd>鼠标</kbd>/<kbd>🎮右摇杆</kbd> 360°瞄准</span><span><kbd>左键</kbd>/<kbd>Space</kbd>/<kbd>🎮RT</kbd> 开火</span>';
  controlsEn = '<span><kbd>WASD</kbd>/<kbd>🎮L-Stick</kbd> Move</span><span><kbd>Mouse</kbd>/<kbd>🎮R-Stick</kbd> 360° Aim</span><span><kbd>Click</kbd>/<kbd>Space</kbd>/<kbd>🎮RT</kbd> Shoot</span>';

  private readonly S = 46;
  private readonly W = 18;
  private readonly H = 14;
  private readonly rocks = [[5.5, 4.5], [12.5, 4.5], [5.5, 9.5], [12.5, 9.5]];
  private readonly crates = [[9, 3], [9, 11], [3.5, 7], [14.5, 7], [7.5, 7], [10.5, 7]];

  private root!: Container;
  private gfx = new Graphics();
  private vfx = new VfxManager();
  private crateSpr: Sprite[] = [];
  private heroSpr: Sprite[] = [];
  private badges: CalloutBadge[] = [];

  private pos = [[2.2, 7], [15.8, 7]];
  private ang = [0, Math.PI];
  private hp = [100, 100];
  private shield = [15, 15];
  private weapon = [0, 0];
  private cd = [0, 0];
  private crateHp = [30, 30, 30, 30, 30, 30];
  private bullets: Array<{ x: number; y: number; vx: number; vy: number; own: number; dmg: number }> = [];
  private kills = [0, 0];
  private score = [0, 0];
  private stepCount = 0;
  private maxSteps = 1200;
  private rumble: [number, number] = [0, 0];

  init(ctx: GameInitContext): void {
    this.root = ctx.root;
    const bg = ctx.atlas.makeBackdrop("bg_meadow_br", this.boardWidth, this.boardHeight, 0.96);
    if (bg) this.root.addChild(bg);
    this.root.addChild(this.gfx, this.vfx.container);
    for (const [rx, ry] of this.rocks) {
      const sp = new Sprite(ctx.atlas.tex("rock_boulder"));
      sp.anchor.set(0.5); sp.width = 104; sp.height = 104;
      sp.position.set(rx * this.S, ry * this.S);
      this.root.addChild(sp);
    }
    for (const [cx, cy] of this.crates) {
      const sp = new Sprite(ctx.atlas.tex("loot_crate"));
      sp.anchor.set(0.5); sp.width = 50; sp.height = 50;
      sp.position.set(cx * this.S, cy * this.S);
      this.root.addChild(sp);
      this.crateSpr.push(sp);
    }
    this.heroSpr = [new Sprite(ctx.atlas.tex("hero_operative_p1")), new Sprite(ctx.atlas.tex("hero_operative_p2"))];
    for (const h of this.heroSpr) { h.anchor.set(0.5, 0.6); h.width = 56; h.height = 56; this.root.addChild(h); }
    this.badges = [
      new CalloutBadge("1P 你", CYAN, 0xecfeff, 11, true),
      new CalloutBadge("AI 对手", ROSE, 0xffe4e6, 11, true),
    ];
    for (const b of this.badges) this.root.addChild(b.view);
    this.restart();
  }

  restart(): void {
    this.pos = [[2.2, 7], [15.8, 7]];
    this.ang = [0, Math.PI];
    this.hp = [100, 100];
    this.shield = [15, 15];
    this.weapon = [0, 0];
    this.cd = [0, 0];
    this.crateHp = [30, 30, 30, 30, 30, 30];
    this.bullets = [];
    this.kills = [0, 0];
    this.score = [0, 0];
    this.stepCount = 0;
    this.vfx.clear();
  }

  private stormR(): number { return Math.max(3.5, 10.5 - 7.0 * (this.stepCount / this.maxSteps)); }

  step(p0: PlayerInput, p1: PlayerInput): void {
    if (this.isDone()) return;
    const inputs = [p0, p1];
    const wCd = [10, 6, 13], wDmg = [18, 14, 32], wSpd = [16, 18, 23];

    for (let i = 0; i < 2; i++) {
      const len = Math.hypot(inputs[i].moveX, inputs[i].moveY);
      const nx = Math.max(0.7, Math.min(this.W - 0.7, this.pos[i][0] + (len > 0.15 ? (inputs[i].moveX / Math.max(1, len)) * 5.2 * DT : 0)));
      const ny = Math.max(0.7, Math.min(this.H - 0.7, this.pos[i][1] + (len > 0.15 ? (inputs[i].moveY / Math.max(1, len)) * 5.2 * DT : 0)));
      let px = nx, py = ny;
      for (const [rx, ry] of this.rocks) {
        const dx = px - rx, dy = py - ry, d = Math.hypot(dx, dy) || 0.01;
        if (d < 1.6) { px += (dx / d) * (1.6 - d); py += (dy / d) * (1.6 - d); }
      }
      this.pos[i] = [Math.max(0.7, Math.min(this.W - 0.7, px)), Math.max(0.7, Math.min(this.H - 0.7, py))];
      this.ang[i] = resolveAim(inputs[i], this.pos[i][0] * this.S, this.pos[i][1] * this.S, this.ang[i]);
      this.cd[i] = Math.max(0, this.cd[i] - 1);
      if ((inputs[i].primary || inputs[i].primaryPressed) && this.cd[i] === 0) {
        const w = this.weapon[i];
        const ca = Math.cos(this.ang[i]), sa = Math.sin(this.ang[i]);
        this.bullets.push({
          x: this.pos[i][0] + ca * 0.7, y: this.pos[i][1] + sa * 0.7,
          vx: ca * wSpd[w], vy: sa * wSpd[w], own: i, dmg: wDmg[w],
        });
        this.cd[i] = wCd[w];
        sfx.laser();
      }
    }

    const nextB: typeof this.bullets = [];
    for (const b of this.bullets) {
      b.x += b.vx * DT; b.y += b.vy * DT;
      if (b.x < 0.2 || b.x > this.W - 0.2 || b.y < 0.2 || b.y > this.H - 0.2) continue;
      if (this.rocks.some(([rx, ry]) => Math.hypot(b.x - rx, b.y - ry) < 1.05)) continue;

      let consumed = false;
      for (let c = 0; c < this.crates.length; c++) {
        if (this.crateHp[c] > 0 && Math.hypot(b.x - this.crates[c][0], b.y - this.crates[c][1]) < 0.95) {
          this.crateHp[c] -= b.dmg;
          consumed = true;
          if (this.crateHp[c] <= 0) {
            this.weapon[b.own] = Math.min(2, this.weapon[b.own] + 1);
            this.shield[b.own] = Math.min(50, this.shield[b.own] + 20);
            this.score[b.own] += 3;
            sfx.pickup();
            this.vfx.burst(this.crates[c][0] * this.S, this.crates[c][1] * this.S, AMBER, 14, 140);
            this.vfx.popup(this.crates[c][0] * this.S, this.crates[c][1] * this.S - 18, "🔫 UPGRADE!", GOLD, 14);
          }
          break;
        }
      }
      if (consumed) continue;

      const foe = 1 - b.own;
      if (Math.hypot(b.x - this.pos[foe][0], b.y - this.pos[foe][1]) < 0.72) {
        const abs = Math.min(this.shield[foe], b.dmg);
        this.shield[foe] -= abs; this.hp[foe] -= (b.dmg - abs);
        this.score[b.own] += b.dmg * 0.2;
        this.rumble[foe] = 0.4;
        this.vfx.burst(b.x * this.S, b.y * this.S, foe === 0 ? CYAN : ROSE, 8, 120);
        if (this.hp[foe] <= 0) {
          this.kills[b.own] += 1; this.score[b.own] += 25;
          this.hp[foe] = 100; this.shield[foe] = 15;
          this.pos[foe] = foe === 0 ? [2.2, 7] : [15.8, 7];
          this.rumble = [0.7, 0.7]; sfx.explosion();
          this.vfx.popup(b.x * this.S, b.y * this.S - 20, "ELIMINATED! +25", GOLD, 18);
        }
        continue;
      }
      nextB.push(b);
    }
    this.bullets = nextB;

    const sr = this.stormR();
    for (let i = 0; i < 2; i++) {
      if (Math.hypot(this.pos[i][0] - 9, this.pos[i][1] - 7) > sr) {
        this.hp[i] = Math.max(1, this.hp[i] - 0.35);
      }
    }
    this.stepCount += 1;
  }

  aiInput(idx: 0 | 1): PlayerInput {
    const inp = emptyInput();
    const me = this.pos[idx], en = this.pos[1 - idx];
    const farStorm = Math.hypot(me[0] - 9, me[1] - 7) > this.stormR() - 1.2;
    let aimTgt = en;
    if (this.weapon[idx] === 0) {
      let best = 5.0;
      for (let c = 0; c < this.crates.length; c++) {
        if (this.crateHp[c] > 0) {
          const d = Math.hypot(this.crates[c][0] - me[0], this.crates[c][1] - me[1]);
          if (d < best) { best = d; aimTgt = this.crates[c]; }
        }
      }
    }
    const dx = en[0] - me[0], dy = en[1] - me[1], dist = Math.hypot(dx, dy) || 1;
    const mx = farStorm ? (9 - me[0]) : dist > 4.5 ? dx : -dy;
    const my = farStorm ? (7 - me[1]) : dist > 4.5 ? dy : dx;
    const ml = Math.hypot(mx, my) || 1;
    inp.moveX = mx / ml; inp.moveY = my / ml;
    inp.aimBoardX = aimTgt[0] * this.S; inp.aimBoardY = aimTgt[1] * this.S;
    inp.primary = true;
    return inp;
  }

  render(_alpha: number, dtSec: number, rctx: RenderContext): void {
    const g = this.gfx;
    g.clear();
    const sh = this.vfx.update(dtSec);
    this.root.position.set(sh.shakeX, sh.shakeY);

    // Subtle border over sunlit RTX 5090 meadow backdrop
    g.roundRect(0, 0, this.boardWidth, this.boardHeight, 12).stroke({ color: 0x22c55e, width: 3, alpha: 0.35 });
    // Storm circle
    const sr = this.stormR() * this.S;
    g.circle(9 * this.S, 7 * this.S, sr).stroke({ color: ROSE, width: 4.5, alpha: 0.88 });

    // Soft shadows under mossy boulders
    for (const [rx, ry] of this.rocks) {
      g.ellipse(rx * this.S, ry * this.S + 26, 46, 18).fill({ color: 0x020617, alpha: 0.45 });
    }
    // Crates
    for (let c = 0; c < this.crates.length; c++) {
      this.crateSpr[c].visible = this.crateHp[c] > 0;
    }
    // Bullets with glowing outer trail
    for (const b of this.bullets) {
      g.circle(b.x * this.S, b.y * this.S, 7).fill({ color: b.own === 0 ? CYAN : GOLD, alpha: 0.32 });
      g.circle(b.x * this.S, b.y * this.S, 4).fill(0xffffff);
    }
    // Studio Tactical Operatives + laser aim line + HP/Shield bars
    const wNames = ["手枪", "冲锋枪", "狙击枪"];
    for (let i = 0; i < 2; i++) {
      const px = this.pos[i][0] * this.S, py = this.pos[i][1] * this.S;
      const col = i === 0 ? CYAN : ROSE;
      const gx = px + Math.cos(this.ang[i]) * 34, gy = py + Math.sin(this.ang[i]) * 34;
      g.ellipse(px, py + 17, 18, 8).fill({ color: 0x020617, alpha: 0.5 });
      g.ellipse(px, py + 17, 21, 9).stroke({ color: col, width: 2.2 });
      g.moveTo(px, py).lineTo(gx, gy).stroke({ color: col, width: 4, alpha: 0.8 });
      this.heroSpr[i].position.set(px, py);
      g.rect(px - 22, py + 24, 44, 5).fill(0x0f172a);
      g.rect(px - 22, py + 24, 44 * (this.hp[i] / 100), 5).fill(EMERALD);
      g.rect(px - 22, py + 30, 44 * (this.shield[i] / 50), 3).fill(CYAN);
      this.badges[i].setStyle(`${who(i as 0 | 1, rctx.mode, true, rctx.lang)} [${wNames[this.weapon[i]]}]`, col, 0xf8fafc);
      this.badges[i].view.position.set(px, py - 36);
    }
  }

  hud(lang: Lang): GameHud {
    const zh = lang === "zh";
    const done = this.isDone();
    const win = this.score[0] > this.score[1];
    return {
      m1Label: zh ? "1P 得分 (击杀)" : "YOU (KILLS)",
      m1Value: `${Math.round(this.score[0])} (${this.kills[0]})`,
      m1Color: "cyan",
      m2Label: zh ? "对手得分 (击杀)" : "RIVAL (KILLS)",
      m2Value: `${Math.round(this.score[1])} (${this.kills[1]})`,
      m2Color: "rose",
      m3Label: zh ? "1P 血量/护盾" : "1P HP / SHD",
      m3Value: `${Math.round(this.hp[0])}/${Math.round(this.shield[0])}`,
      m3Color: "emerald",
      secondsLeft: Math.max(0, Math.ceil(((this.maxSteps - this.stepCount) * this.stepMs) / 1000)),
      statusTag: zh ? `安全圈半径 ${this.stormR().toFixed(1)}m` : `Safe Zone ${this.stormR().toFixed(1)}m`,
      done,
      rank: !done ? "" : win ? "WIN" : this.score[0] === this.score[1] ? "TIE" : "GG",
      verdictText: win ? (zh ? "大吉大利，荒野吃鸡！" : "Winner Winner!") : (zh ? "对手赢得本局枪战" : "Rival won the duel."),
      finalLeftLabel: zh ? "你的得分" : "Your Score",
      finalLeftValue: `${Math.round(this.score[0])}`,
      finalRightLabel: zh ? "对手得分" : "Rival Score",
      finalRightValue: `${Math.round(this.score[1])}`,
      baselineScore: this.score[0] - this.score[1],
    };
  }

  isDone(): boolean { return this.stepCount >= this.maxSteps || Math.max(this.kills[0], this.kills[1]) >= 5; }
  consumeRumble(): [number, number] { const r = this.rumble; this.rumble = [0, 0]; return r; }
  setVisible(v: boolean): void { this.root.visible = v; }
  destroy(): void { this.vfx.clear(); this.root.removeChildren(); }
}

// ============================================================================
// 2. ricochet_tanks_v2 (1v1 PvP Bank-Shot Tanks)
// ============================================================================
class RicochetTanksGame implements ArcadeGameModule {
  id = "ricochet_tanks_v2";
  family = "twinstick" as const;
  dimension = "2.5D" as const;
  isPvp = true;
  stepMs = 40;
  boardWidth = 800;
  boardHeight = 600;

  titleZh = "跳弹坦克 · 折射狙击战";
  titleEn = "Ricochet Tanks · Bank-Shot Duel";
  descZh = "经典 Wii 坦克跳弹 1v1！炮弹撞墙可折射反弹一次，反弹命中额外加分，绕过隔墙打弧线神炮！";
  descEn = "Wii-Tanks style 1v1! Shells bounce off walls and center baffles — bank shots around corners earn bonus points!";
  missionZh = "玩法：WASD开坦克，鼠标指哪炮管转哪，左键/空格发射跳弹！利用上下墙壁和中间挡板打出反弹穿墙炮(+14)，打爆红方坦克获胜！";
  missionEn = "Drive with WASD, aim turret 360° with Mouse, Left-Click/Space to fire bouncing shells! Land corner bank-shots for bonus points!";
  controlsZh = '<span><kbd>WASD</kbd>/<kbd>🎮左摇杆</kbd> 驾驶</span><span><kbd>鼠标</kbd>/<kbd>🎮右摇杆</kbd> 炮塔瞄准</span><span><kbd>左键</kbd>/<kbd>Space</kbd>/<kbd>🎮RT</kbd> 发射跳弹</span>';
  controlsEn = '<span><kbd>WASD</kbd>/<kbd>🎮L-Stick</kbd> Drive</span><span><kbd>Mouse</kbd>/<kbd>🎮R-Stick</kbd> Aim Turret</span><span><kbd>Click</kbd>/<kbd>Space</kbd> Fire</span>';

  private readonly S = 50;
  private readonly walls = [[5.4, 6.2, 2.2, 6.4], [9.8, 10.6, 5.6, 9.8]];
  private root!: Container;
  private gfx = new Graphics();
  private vfx = new VfxManager();
  private tankSpr: Sprite[] = [];
  private badges: CalloutBadge[] = [];

  private pos = [[2, 6], [14, 6]];
  private ang = [0, Math.PI];
  private hp = [5, 5];
  private cd = [0, 0];
  private shells: Array<{ x: number; y: number; vx: number; vy: number; own: number; bnc: number }> = [];
  private kills = [0, 0];
  private score = [0, 0];
  private stepCount = 0;
  private maxSteps = 1200;
  private rumble: [number, number] = [0, 0];

  init(ctx: GameInitContext): void {
    this.root = ctx.root;
    const bg = ctx.atlas.makeBackdrop("bg_tank_table", this.boardWidth, this.boardHeight, 0.96);
    if (bg) this.root.addChild(bg);
    this.root.addChild(this.gfx, this.vfx.container);
    this.tankSpr = [new Sprite(ctx.atlas.tex("battle_tank_p1")), new Sprite(ctx.atlas.tex("battle_tank_p2"))];
    for (const t of this.tankSpr) { t.anchor.set(0.5); t.width = 62; t.height = 62; this.root.addChild(t); }
    this.badges = [
      new CalloutBadge("1P 蓝坦克", CYAN, 0xecfeff, 11, true),
      new CalloutBadge("AI 红坦克", ROSE, 0xffe4e6, 11, true),
    ];
    for (const b of this.badges) this.root.addChild(b.view);
    this.restart();
  }

  restart(): void {
    this.pos = [[2, 6], [14, 6]];
    this.ang = [0, Math.PI];
    this.hp = [5, 5];
    this.cd = [0, 0];
    this.shells = [];
    this.kills = [0, 0];
    this.score = [0, 0];
    this.stepCount = 0;
    this.vfx.clear();
  }

  step(p0: PlayerInput, p1: PlayerInput): void {
    if (this.isDone()) return;
    const inputs = [p0, p1];
    for (let i = 0; i < 2; i++) {
      const len = Math.hypot(inputs[i].moveX, inputs[i].moveY);
      const nx = Math.max(0.8, Math.min(15.2, this.pos[i][0] + (len > 0.15 ? (inputs[i].moveX / Math.max(1, len)) * 4.4 * DT : 0)));
      const ny = Math.max(0.8, Math.min(11.2, this.pos[i][1] + (len > 0.15 ? (inputs[i].moveY / Math.max(1, len)) * 4.4 * DT : 0)));
      const blocked = this.walls.some(([x0, x1, y0, y1]) => nx > x0 - 0.55 && nx < x1 + 0.55 && ny > y0 - 0.55 && ny < y1 + 0.55);
      if (!blocked) this.pos[i] = [nx, ny];
      this.ang[i] = resolveAim(inputs[i], this.pos[i][0] * this.S, this.pos[i][1] * this.S, this.ang[i]);
      this.cd[i] = Math.max(0, this.cd[i] - 1);
      if ((inputs[i].primary || inputs[i].primaryPressed) && this.cd[i] === 0) {
        const ca = Math.cos(this.ang[i]), sa = Math.sin(this.ang[i]);
        this.shells.push({ x: this.pos[i][0] + ca * 0.75, y: this.pos[i][1] + sa * 0.75, vx: ca * 13.5, vy: sa * 13.5, own: i, bnc: 1 });
        this.cd[i] = 14;
        sfx.laser();
      }
    }

    const nextS: typeof this.shells = [];
    for (const s of this.shells) {
      const ox = s.x, oy = s.y;
      let nx = ox + s.vx * DT, ny = oy + s.vy * DT;
      let hx = nx < 0.3 || nx > 15.7;
      let hy = ny < 0.3 || ny > 11.7;
      for (const [x0, x1, y0, y1] of this.walls) {
        if (nx >= x0 && nx <= x1 && ny >= y0 && ny <= y1) {
          if (ox < x0 || ox > x1) hx = true;
          else hy = true;
        }
      }
      if (hx || hy) {
        if (s.bnc <= 0) { this.vfx.burst(nx * this.S, ny * this.S, AMBER, 5, 80); continue; }
        if (hx) s.vx = -s.vx;
        if (hy) s.vy = -s.vy;
        s.bnc -= 1;
        nx = ox + s.vx * DT; ny = oy + s.vy * DT;
        sfx.switchFlip();
        this.vfx.burst(nx * this.S, ny * this.S, GOLD, 6, 90);
      }
      s.x = nx; s.y = ny;

      const foe = 1 - s.own;
      if (Math.hypot(s.x - this.pos[foe][0], s.y - this.pos[foe][1]) < 0.8) {
        this.hp[foe] -= 1;
        const pts = s.bnc === 0 ? 14 : 8;
        this.score[s.own] += pts;
        this.rumble[foe] = 0.5;
        sfx.explosion();
        this.vfx.burst(s.x * this.S, s.y * this.S, GOLD, 14, 150);
        this.vfx.popup(s.x * this.S, s.y * this.S - 18, s.bnc === 0 ? `🎯 跳弹 +${pts}` : `+${pts}`, GOLD, 15);
        if (this.hp[foe] <= 0) {
          this.kills[s.own] += 1; this.score[s.own] += 25;
          this.hp[foe] = 5;
          this.pos[foe] = foe === 0 ? [2, 6] : [14, 6];
        }
        continue;
      }
      nextS.push(s);
    }
    this.shells = nextS;
    this.stepCount += 1;
  }

  aiInput(idx: 0 | 1): PlayerInput {
    const inp = emptyInput();
    const me = this.pos[idx], en = this.pos[1 - idx];
    const dx = en[0] - me[0], dy = en[1] - me[1], dist = Math.hypot(dx, dy) || 1;
    if (dist > 6.5) { inp.moveX = dx / dist; inp.moveY = dy / dist; }
    else { inp.moveY = me[1] > 6 ? -1 : 1; }
    inp.aimBoardX = en[0] * this.S; inp.aimBoardY = en[1] * this.S;
    inp.primary = true;
    return inp;
  }

  render(_alpha: number, dtSec: number, rctx: RenderContext): void {
    const g = this.gfx;
    g.clear();
    const sh = this.vfx.update(dtSec);
    this.root.position.set(sh.shakeX, sh.shakeY);

    g.roundRect(0, 0, this.boardWidth, this.boardHeight, 12).stroke({ color: 0xd6b08c, width: 6, alpha: 0.65 });
    for (const [x0, x1, y0, y1] of this.walls) {
      g.roundRect(x0 * this.S + 5, y0 * this.S + 7, (x1 - x0) * this.S, (y1 - y0) * this.S, 6).fill({ color: 0x090604, alpha: 0.48 });
      g.roundRect(x0 * this.S, y0 * this.S, (x1 - x0) * this.S, (y1 - y0) * this.S, 6).fill(0x78593c).stroke({ color: 0xfde68a, width: 2.5 });
    }
    // Aim dotted preview line for 1P
    const p0x = this.pos[0][0] * this.S, p0y = this.pos[0][1] * this.S;
    g.moveTo(p0x, p0y).lineTo(p0x + Math.cos(this.ang[0]) * 120, p0y + Math.sin(this.ang[0]) * 120).stroke({ color: CYAN, width: 2, alpha: 0.4 });

    for (const s of this.shells) {
      g.circle(s.x * this.S, s.y * this.S, 6).fill(s.bnc === 0 ? GOLD : 0xf8fafc).stroke({ color: s.own === 0 ? CYAN : ROSE, width: 2 });
    }
    for (let i = 0; i < 2; i++) {
      const px = this.pos[i][0] * this.S, py = this.pos[i][1] * this.S;
      const col = i === 0 ? CYAN : ROSE;
      this.tankSpr[i].position.set(px, py);
      this.tankSpr[i].rotation = this.ang[i];
      this.badges[i].setStyle(`${who(i as 0 | 1, rctx.mode, true, rctx.lang)} ♥${this.hp[i]}`, col, 0xf8fafc);
      this.badges[i].view.position.set(px, py - 36);
    }
  }

  hud(lang: Lang): GameHud {
    const zh = lang === "zh";
    const done = this.isDone();
    const win = this.score[0] > this.score[1];
    return {
      m1Label: zh ? "蓝坦克得分" : "YOUR SCORE",
      m1Value: `${Math.round(this.score[0])}`,
      m1Color: "cyan",
      m2Label: zh ? "红坦克得分" : "RIVAL SCORE",
      m2Value: `${Math.round(this.score[1])}`,
      m2Color: "rose",
      m3Label: zh ? "击毁比" : "KILLS",
      m3Value: `${this.kills[0]} : ${this.kills[1]}`,
      m3Color: "gold",
      secondsLeft: Math.max(0, Math.ceil(((this.maxSteps - this.stepCount) * this.stepMs) / 1000)),
      statusTag: zh ? "跳弹击中 +14 · 直击 +8" : "Bank Shot +14 · Direct +8",
      done,
      rank: !done ? "" : win ? "WIN" : this.score[0] === this.score[1] ? "TIE" : "GG",
      verdictText: win ? (zh ? "神级跳弹炮手！" : "Tank Ace!") : (zh ? "红方坦克占优" : "Rival tank won."),
      finalLeftLabel: zh ? "你的得分" : "Your Score",
      finalLeftValue: `${Math.round(this.score[0])}`,
      finalRightLabel: zh ? "对手得分" : "Rival Score",
      finalRightValue: `${Math.round(this.score[1])}`,
      baselineScore: this.score[0] - this.score[1],
    };
  }

  isDone(): boolean { return this.stepCount >= this.maxSteps || Math.max(this.kills[0], this.kills[1]) >= 5; }
  consumeRumble(): [number, number] { const r = this.rumble; this.rumble = [0, 0]; return r; }
  setVisible(v: boolean): void { this.root.visible = v; }
  destroy(): void { this.vfx.clear(); this.root.removeChildren(); }
}

// ============================================================================
// 3. knights_archers_v2 (Co-op Asymmetric Knight + Archer)
// ============================================================================
class KnightsArchersGame implements ArcadeGameModule {
  id = "knights_archers_v2";
  family = "twinstick" as const;
  dimension = "2D" as const;
  isPvp = false;
  stepMs = 40;
  boardWidth = 800;
  boardHeight = 600;

  titleZh = "骑士与弓手 · 水晶守卫战";
  titleEn = "Knights & Archers · Crystal Guard";
  descZh = "双人职业配合！1P圣骑士挥舞扇形盾击震晕怪物，2P游侠拉弓狙杀晕眩目标造成双倍暴击，死守中央水晶！";
  descEn = "Asymmetric co-op wave defense! P1 Knight shield-cleaves & staggers foes; P2 Archer deals 2x crit damage to staggered monsters!";
  missionZh = "玩法：保护中央发光水晶！你是🛡️圣骑士(1P)：鼠标指明挥剑方向，按【左键/空格】释放扇形盾斩击退并眩晕怪物，AI 弓箭手会秒杀被你打晕的敌人！";
  missionEn = "Defend the center Crystal! You are 🛡️ Vanguard Knight (1P): aim cleave cone with Mouse & press [Click/Space] to knockback & stagger foes so your Ranger partner deals 2x crits!";
  controlsZh = '<span><kbd>WASD</kbd>/<kbd>🎮左摇杆</kbd> 走位</span><span><kbd>鼠标</kbd>/<kbd>🎮右摇杆</kbd> 挥斩方向</span><span><kbd>左键</kbd>/<kbd>Space</kbd>/<kbd>🎮A</kbd> 扇形盾斩/穿云箭</span>';
  controlsEn = '<span><kbd>WASD</kbd>/<kbd>🎮L-Stick</kbd> Move</span><span><kbd>Mouse</kbd>/<kbd>🎮R-Stick</kbd> Aim Cone</span><span><kbd>Click</kbd>/<kbd>Space</kbd> Cleave / Shoot</span>';

  private readonly S = 50;
  private readonly spawns = [[1, 1.5], [15, 1.5], [1, 10.5], [15, 10.5], [8, 0.8], [8, 11.2]];
  private root!: Container;
  private gfx = new Graphics();
  private vfx = new VfxManager();
  private heroSpr: Sprite[] = [];
  private foeSpr: Sprite[] = [];
  private crystalSpr!: Sprite;
  private ctx!: GameInitContext;
  private badges: CalloutBadge[] = [];

  private pos = [[6.2, 6], [9.8, 6]];
  private ang = [Math.PI, 0];
  private cd = [0, 0];
  private cleaveFlash = 0;
  private foes: Array<{ x: number; y: number; hp: number; stag: number }> = [];
  private arrows: Array<{ x: number; y: number; vx: number; vy: number }> = [];
  private crystalHp = 100;
  private kills = 0;
  private score = 0;
  private stepCount = 0;
  private maxSteps = 1200;
  private rumble: [number, number] = [0, 0];

  init(ctx: GameInitContext): void {
    this.ctx = ctx;
    this.root = ctx.root;
    const bg = ctx.atlas.makeBackdrop("bg_crystal_court", this.boardWidth, this.boardHeight, 0.96);
    if (bg) this.root.addChild(bg);
    this.root.addChild(this.gfx, this.vfx.container);
    this.crystalSpr = new Sprite(ctx.atlas.tex("crystal_core_gold"));
    this.crystalSpr.anchor.set(0.5); this.crystalSpr.width = 66; this.crystalSpr.height = 66;
    this.crystalSpr.position.set(8 * this.S, 6 * this.S);
    this.root.addChild(this.crystalSpr);
    this.foeSpr = this.spawns.map(() => {
      const sp = new Sprite(ctx.atlas.tex("monster_goblin"));
      sp.anchor.set(0.5); sp.width = 48; sp.height = 48;
      this.root.addChild(sp);
      return sp;
    });
    this.heroSpr = [new Sprite(ctx.atlas.tex("hero_knight_p1")), new Sprite(ctx.atlas.tex("hero_archer_p2"))];
    for (const h of this.heroSpr) { h.anchor.set(0.5, 0.6); h.width = 58; h.height = 58; this.root.addChild(h); }
    this.badges = [
      new CalloutBadge("1P 🛡️骑士", CYAN, 0xecfeff, 11, true),
      new CalloutBadge("AI 🏹弓手", EMERALD, 0xd1fae5, 11, true),
    ];
    for (const b of this.badges) this.root.addChild(b.view);
    const bc = new CalloutBadge("💎 守护水晶", GOLD, 0xfef9c3, 10.5, false);
    bc.view.position.set(8 * this.S, 6 * this.S - 36);
    this.root.addChild(bc.view);
    this.restart();
  }

  restart(): void {
    this.pos = [[6.2, 6], [9.8, 6]];
    this.ang = [Math.PI, 0];
    this.cd = [0, 0];
    this.cleaveFlash = 0;
    this.foes = this.spawns.map(([x, y]) => ({ x, y, hp: 36, stag: 0 }));
    this.arrows = [];
    this.crystalHp = 100;
    this.kills = 0;
    this.score = 0;
    this.stepCount = 0;
    this.vfx.clear();
  }

  step(p0: PlayerInput, p1: PlayerInput): void {
    if (this.isDone()) return;
    const inputs = [p0, p1];
    for (let i = 0; i < 2; i++) {
      const len = Math.hypot(inputs[i].moveX, inputs[i].moveY);
      this.pos[i][0] = Math.max(0.7, Math.min(15.3, this.pos[i][0] + (len > 0.15 ? (inputs[i].moveX / Math.max(1, len)) * 5.2 * DT : 0)));
      this.pos[i][1] = Math.max(0.7, Math.min(11.3, this.pos[i][1] + (len > 0.15 ? (inputs[i].moveY / Math.max(1, len)) * 5.2 * DT : 0)));
      this.ang[i] = resolveAim(inputs[i], this.pos[i][0] * this.S, this.pos[i][1] * this.S, this.ang[i]);
      this.cd[i] = Math.max(0, this.cd[i] - 1);
    }
    this.cleaveFlash = Math.max(0, this.cleaveFlash - 1);

    // P0 Knight Cleave
    if ((p0.primary || p0.primaryPressed) && this.cd[0] === 0) {
      this.cd[0] = 10; this.cleaveFlash = 5; sfx.switchFlip();
      const ca = Math.cos(this.ang[0]), sa = Math.sin(this.ang[0]);
      for (const f of this.foes) {
        const dx = f.x - this.pos[0][0], dy = f.y - this.pos[0][1], d = Math.hypot(dx, dy) || 0.01;
        if (d < 2.65 && (dx / d) * ca + (dy / d) * sa > 0.1) {
          f.x += (dx / d) * 1.5; f.y += (dy / d) * 1.5;
          f.hp -= 20; f.stag = 35; this.score += 2;
          this.vfx.burst(f.x * this.S, f.y * this.S, CYAN, 8, 120);
        }
      }
    }
    // P1 Archer Arrow
    if ((p1.primary || p1.primaryPressed) && this.cd[1] === 0) {
      this.cd[1] = 9; sfx.laser();
      const ca = Math.cos(this.ang[1]), sa = Math.sin(this.ang[1]);
      this.arrows.push({ x: this.pos[1][0] + ca * 0.6, y: this.pos[1][1] + sa * 0.6, vx: ca * 18, vy: sa * 18 });
    }
    const nextA: typeof this.arrows = [];
    for (const a of this.arrows) {
      a.x += a.vx * DT; a.y += a.vy * DT;
      if (a.x < 0 || a.x > 16 || a.y < 0 || a.y > 12) continue;
      let hit = false;
      for (const f of this.foes) {
        if (Math.hypot(a.x - f.x, a.y - f.y) < 0.95) {
          const crit = f.stag > 0;
          f.hp -= crit ? 40 : 22;
          if (crit) { this.score += 4; this.vfx.popup(f.x * this.S, f.y * this.S - 16, "⚡ 2x暴击!", GOLD, 14); }
          hit = true; break;
        }
      }
      if (!hit) nextA.push(a);
    }
    this.arrows = nextA;

    for (let i = 0; i < this.foes.length; i++) {
      const f = this.foes[i];
      f.stag = Math.max(0, f.stag - 1);
      const dx = 8 - f.x, dy = 6 - f.y, d = Math.hypot(dx, dy) || 0.01;
      const spd = f.stag > 0 ? 0.7 : 1.85;
      f.x += (dx / d) * spd * DT; f.y += (dy / d) * spd * DT;
      if (f.hp <= 0) {
        this.kills += 1; this.score += 14; sfx.pickup();
        this.vfx.burst(f.x * this.S, f.y * this.S, EMERALD, 12, 130);
        f.x = this.spawns[i][0]; f.y = this.spawns[i][1]; f.hp = 36; f.stag = 0;
      } else if (d < 1.15) {
        this.crystalHp = Math.max(0, this.crystalHp - 8); this.score -= 4;
        this.rumble = [0.5, 0.5]; this.vfx.addShake(5);
        f.x = this.spawns[i][0]; f.y = this.spawns[i][1]; f.hp = 36; f.stag = 0;
      }
    }
    this.stepCount += 1;
  }

  aiInput(idx: 0 | 1): PlayerInput {
    const inp = emptyInput();
    const me = this.pos[idx];
    let best = this.foes[0], bestD = 999;
    for (const f of this.foes) {
      const d = Math.hypot(f.x - 8, f.y - 6);
      if (d < bestD) { bestD = d; best = f; }
    }
    const dx = best.x - me[0], dy = best.y - me[1], dist = Math.hypot(dx, dy) || 1;
    if (idx === 0) {
      inp.moveX = dx / dist; inp.moveY = dy / dist;
      inp.primary = dist < 2.5;
    } else {
      const kx = 8 - (best.x - 8) * 0.35 - me[0], ky = 6 - (best.y - 6) * 0.35 - me[1];
      const kl = Math.hypot(kx, ky) || 1;
      inp.moveX = kx / kl; inp.moveY = ky / kl;
      inp.primary = true;
    }
    inp.aimBoardX = best.x * this.S; inp.aimBoardY = best.y * this.S;
    return inp;
  }

  render(_alpha: number, dtSec: number, rctx: RenderContext): void {
    const g = this.gfx;
    g.clear();
    const sh = this.vfx.update(dtSec);
    this.root.position.set(sh.shakeX, sh.shakeY);

    g.roundRect(0, 0, this.boardWidth, this.boardHeight, 12).stroke({ color: 0xfacc15, width: 2.5, alpha: 0.35 });
    // Center crystal glow halo
    g.circle(8 * this.S, 6 * this.S, 36).fill({ color: GOLD, alpha: 0.18 }).stroke({ color: GOLD, width: 2.5, alpha: 0.7 });

    // Cleave arc VFX
    if (this.cleaveFlash > 0) {
      const px = this.pos[0][0] * this.S, py = this.pos[0][1] * this.S;
      const a0 = this.ang[0] - 0.85, a1 = this.ang[0] + 0.85;
      g.moveTo(px, py).lineTo(px + Math.cos(a0) * 120, py + Math.sin(a0) * 120)
        .arc(px, py, 120, a0, a1).lineTo(px, py).fill({ color: CYAN, alpha: 0.34 }).stroke({ color: 0xffffff, width: 2 });
    }
    // Glowing Arrows
    for (const a of this.arrows) {
      g.moveTo(a.x * this.S, a.y * this.S).lineTo(a.x * this.S - a.vx * 1.5, a.y * this.S - a.vy * 1.5).stroke({ color: EMERALD, width: 6, alpha: 0.35 });
      g.moveTo(a.x * this.S, a.y * this.S).lineTo(a.x * this.S - a.vx * 1.5, a.y * this.S - a.vy * 1.5).stroke({ color: 0xffffff, width: 2.5 });
    }
    // Studio Monster Sprites (swaps to dizzy gold halo when staggered!)
    for (let i = 0; i < this.foes.length; i++) {
      const f = this.foes[i];
      const sp = this.foeSpr[i];
      sp.position.set(f.x * this.S, f.y * this.S);
      sp.texture = this.ctx.atlas.tex(f.stag > 0 ? "monster_stunned" : "monster_goblin");
      g.ellipse(f.x * this.S, f.y * this.S + 16, 16, 7).fill({ color: 0x020617, alpha: 0.5 });
    }
    // Studio Knight & Archer Sprites
    for (let i = 0; i < 2; i++) {
      const px = this.pos[i][0] * this.S, py = this.pos[i][1] * this.S;
      const col = i === 0 ? CYAN : EMERALD;
      g.ellipse(px, py + 18, 20, 8).fill({ color: 0x020617, alpha: 0.55 });
      g.ellipse(px, py + 18, 23, 10).stroke({ color: col, width: 2.2 });
      this.heroSpr[i].position.set(px, py);
      this.badges[i].setStyle(`${who(i as 0 | 1, rctx.mode, false, rctx.lang)} ${i === 0 ? "🛡️" : "🏹"}`, col, 0xf8fafc);
      this.badges[i].view.position.set(px, py - 36);
    }
  }

  hud(lang: Lang): GameHud {
    const zh = lang === "zh";
    const done = this.isDone();
    const rank = this.score >= 380 ? "S" : this.score >= 240 ? "A" : this.score >= 120 ? "B" : "C";
    return {
      m1Label: zh ? "团队得分" : "TEAM SCORE",
      m1Value: `${Math.round(this.score)}`,
      m1Color: "gold",
      m2Label: zh ? "击杀怪物" : "KILLS",
      m2Value: `${this.kills}`,
      m2Color: "emerald",
      m3Label: zh ? "水晶耐久" : "CRYSTAL HP",
      m3Value: `${Math.round(this.crystalHp)}%`,
      m3Color: this.crystalHp < 40 ? "rose" : "cyan",
      secondsLeft: Math.max(0, Math.ceil(((this.maxSteps - this.stepCount) * this.stepMs) / 1000)),
      statusTag: zh ? "盾斩打晕 → 弓箭2倍暴击!" : "Stagger → 2x Arrow Crit!",
      done,
      rank,
      verdictText: zh ? `合力斩杀 ${this.kills} 只怪物！` : `Defeated ${this.kills} monsters!`,
      finalLeftLabel: zh ? "总得分" : "Score",
      finalLeftValue: `${Math.round(this.score)}`,
      finalRightLabel: zh ? "击杀 / 水晶血量" : "Kills / Crystal",
      finalRightValue: `${this.kills} / ${Math.round(this.crystalHp)}%`,
      baselineScore: this.score,
    };
  }

  isDone(): boolean { return this.crystalHp <= 0 || this.stepCount >= this.maxSteps; }
  consumeRumble(): [number, number] { const r = this.rumble; this.rumble = [0, 0]; return r; }
  setVisible(v: boolean): void { this.root.visible = v; }
  destroy(): void { this.vfx.clear(); this.root.removeChildren(); }
}

export const GAMES: ArcadeGameModule[] = [
  new SuroiDuelGame(),
  new RicochetTanksGame(),
  new KnightsArchersGame(),
];
