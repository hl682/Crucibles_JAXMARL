/**
 * Batch 2 Web Pack — 4 Asymmetric 2D Side-Scrolling Gravity Platformers (25Hz, PixiJS v8):
 * - nail_and_hammer_v2 (P0 throws iron nail perches; P1 hammer-vaults & smashes crystal switches)
 * - sap_and_match_v2 (P0 sprays bouncy sap pads & coats brambles; P1 ignites brambles & collects cores)
 * - polarity_twins_v2 (Red/Blue magnetic Attract/Repel super-flings to catch high stars)
 * - fire_frost_temple_v2 (Frost freezes water bridges; Ember melts ice walls)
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

const PL_W = 20;
const PL_H = 11;
const DT = 0.04;
const G = -26;
const VX = 6.2;
const JUMP = 11.8;
const PR = 0.42;

const CYAN = 0x22d3ee;
const ROSE = 0xfb7185;
const GOLD = 0xfacc15;
const EMERALD = 0x34d399;
const AMBER = 0xf59e0b;

const SCALE = 42; // 840 x 462
const BW = PL_W * SCALE;
const BH = PL_H * SCALE;
const toPxX = (x: number) => x * SCALE;
const toPxY = (y: number) => BH - y * SCALE;

function stepPlatformerBodies(
  pos: number[][],
  vel: number[][],
  mx: number[],
  jump: boolean[],
  plats: Array<[number, number, number]>,
  jumpSpeeds: number[] = [JUMP, JUMP],
): boolean[] {
  const grounded = [false, false];
  for (let i = 0; i < 2; i++) {
    const [x, y] = pos[i];
    let onGround = y <= PR + 0.05;
    if (!onGround && vel[i][1] <= 0.25) {
      for (const [x0, x1, py] of plats) {
        if (x >= x0 - 0.15 && x <= x1 + 0.15 && Math.abs(y - PR - py) < 0.2) {
          onGround = true;
          break;
        }
      }
    }
    const vx = mx[i] * VX;
    let vy = jump[i] && onGround ? jumpSpeeds[i] : vel[i][1];
    vy += G * DT;
    const nx = Math.max(PR, Math.min(PL_W - PR, x + vx * DT));
    let ny = y + vy * DT;
    let landed = false;
    if (vy <= 0) {
      for (const [x0, x1, py] of plats) {
        if (nx >= x0 - 0.15 && nx <= x1 + 0.15 && y - PR >= py - 0.2 && ny - PR <= py + 0.06) {
          ny = py + PR;
          vy = 0;
          landed = true;
          break;
        }
      }
    }
    if (ny <= PR) {
      ny = PR;
      vy = Math.max(0, vy);
      landed = true;
    }
    ny = Math.min(PL_H - PR, ny);
    pos[i] = [nx, ny];
    vel[i] = [vx, vy];
    grounded[i] = landed || onGround;
  }
  return grounded;
}

function coopRank(score: number, s: number, a: number, b: number): string {
  return score >= s ? "S" : score >= a ? "A" : score >= b ? "B" : "C";
}

function who(idx: 0 | 1, mode: PlayMode, lang: Lang): string {
  if (mode === "ai_duo") return idx === 0 ? "AI-1" : "AI-2";
  if (idx === 0) return lang === "zh" ? "1P 你" : "1P YOU";
  return mode === "coop_2p" ? "2P" : (lang === "zh" ? "AI 队友" : "AI PARTNER");
}

// ============================================================================
// 1. nail_and_hammer_v2
// ============================================================================
class NailHammerGame implements ArcadeGameModule {
  id = "nail_and_hammer_v2";
  family = "platformer" as const;
  dimension = "2D" as const;
  isPvp = false;
  stepMs = 40;
  boardWidth = BW;
  boardHeight = BH;

  titleZh = "钉锤搭桥 · 横版双人攀登";
  titleEn = "Nail & Hammer · Tower Climb";
  descZh = "灵感源自双人横版配合！1P向中央木柱钉入铁钉搭落脚台，2P踩钉弹跳并用大锤砸碎3颗水晶开关！";
  descEn = "Asymmetric 2D side-scrolling co-op! P1 throws iron nails into the wood pillar as perches; P2 vaults off nails and smashes crystal switches!";
  missionZh = "玩法：A/D左右移动，W跳跃！1P按【空格/左键】向中央木柱发射【铁钉落脚台】帮队友登高，按【右键/Q】回收铁钉；2P挥锤砸碎全部3颗水晶开关后登上顶层传送门(+45)！";
  missionEn = "Move A/D, Jump W! P1 presses [Space/Click] to embed Iron Nail perches in the center wood pillar; P2 smashes all 3 Crystal Switches & reaches the Summit Gate (+45)!";
  controlsZh = '<span><kbd>A/D</kbd> 走</span><span><kbd>W</kbd>/<kbd>🎮A</kbd> 跳</span><span><kbd>Space</kbd>/<kbd>左键</kbd>/<kbd>🎮X</kbd> 扔铁钉/大锤</span><span><kbd>右键</kbd> 回收钉</span>';
  controlsEn = '<span><kbd>A/D</kbd> Run</span><span><kbd>W</kbd>/<kbd>🎮A</kbd> Jump</span><span><kbd>Space</kbd>/<kbd>Click</kbd> Nail/Hammer</span><span><kbd>R-Click</kbd> Recall</span>';

  private readonly plats: Array<[number, number, number]> = [
    [0, 6, 2.2], [14, 20, 2.2], [4, 9.5, 4.4], [11, 16.5, 6.2], [7, 13, 8.4],
  ];
  private readonly swPos = [[6.5, 5.2], [13.5, 7.0], [10.0, 9.1]];
  private readonly gate = [10.0, 9.2];

  private root!: Container;
  private gfx = new Graphics();
  private vfx = new VfxManager();
  private badges: CalloutBadge[] = [];
  private nailSpr: Sprite[] = [];
  private heroSpr: Sprite[] = [];
  private hammerSpr!: Sprite;

  private pos = [[3, PR], [16.5, PR]];
  private vel = [[0, 0], [0, 0]];
  private grounded = [true, true];
  private nails = [[9.8, 3.3], [10.2, 5.4]];
  private nailOn = [false, false];
  private nailSlot = 0;
  private switches = [false, false, false];
  private stages = 0;
  private score = 0;
  private stepCount = 0;
  private maxSteps = 1200;
  private rumble: [number, number] = [0, 0];

  init(ctx: GameInitContext): void {
    this.root = ctx.root;
    const bg = ctx.atlas.makeBackdrop("bg_tower_climb", BW, BH, 0.96);
    if (bg) this.root.addChild(bg);
    this.root.addChild(this.gfx, this.vfx.container);
    for (let i = 0; i < 2; i++) {
      const sp = new Sprite(ctx.atlas.tex("iron_nail"));
      sp.anchor.set(0.5); sp.width = 96; sp.height = 36;
      this.root.addChild(sp);
      this.nailSpr.push(sp);
    }
    this.heroSpr = [
      new Sprite(ctx.atlas.tex("hero_nail_p1")),
      new Sprite(ctx.atlas.tex("hero_hammer_p2")),
    ];
    for (const h of this.heroSpr) { h.anchor.set(0.5, 0.58); h.width = 56; h.height = 56; this.root.addChild(h); }
    this.hammerSpr = new Sprite(ctx.atlas.tex("war_hammer"));
    this.hammerSpr.anchor.set(0.5); this.hammerSpr.width = 34; this.hammerSpr.height = 34;
    this.root.addChild(this.hammerSpr);
    this.badges = [
      new CalloutBadge("1P 钉子手", CYAN, 0xecfeff, 11, true),
      new CalloutBadge("AI 锤子手", ROSE, 0xffe4e6, 11, true),
    ];
    for (const b of this.badges) this.root.addChild(b.view);
    const gateBadge = new CalloutBadge("🌀 顶层传送门", GOLD, 0xfef9c3, 10.5, false);
    gateBadge.view.position.set(toPxX(10), toPxY(10.1));
    this.root.addChild(gateBadge.view);
    this.restart();
  }

  restart(): void {
    this.pos = [[3, PR], [16.5, PR]];
    this.vel = [[0, 0], [0, 0]];
    this.grounded = [true, true];
    this.nailOn = [false, false];
    this.nailSlot = 0;
    this.switches = [false, false, false];
    this.stages = 0;
    this.score = 0;
    this.stepCount = 0;
    this.vfx.clear();
  }

  step(p0: PlayerInput, p1: PlayerInput): void {
    if (this.isDone()) return;
    if (p0.primaryPressed) {
      const ny = Math.max(2.5, Math.min(7.6, this.pos[0][1] + 0.8));
      const nx = this.pos[0][0] < 10 ? 9.8 : 10.2;
      if (!this.nailOn[this.nailSlot]) this.score += 2;
      this.nails[this.nailSlot] = [nx, ny];
      this.nailOn[this.nailSlot] = true;
      this.nailSlot = (this.nailSlot + 1) % 2;
      sfx.switchFlip();
      this.vfx.burst(toPxX(nx), toPxY(ny), CYAN, 10, 120);
    } else if (p0.secondaryPressed || p0.skillPressed) {
      this.nailOn = [false, false];
    }

    const activePlats: Array<[number, number, number]> = [...this.plats];
    for (let i = 0; i < 2; i++) {
      if (this.nailOn[i]) activePlats.push([this.nails[i][0] - 1.35, this.nails[i][0] + 1.35, this.nails[i][1]]);
    }
    const nearNail = this.nailOn.some((on, idx) => on && Math.hypot(this.pos[1][0] - this.nails[idx][0], this.pos[1][1] - this.nails[idx][1]) < 2.2);
    const p1Vault = p1.primary && nearNail;
    this.grounded = stepPlatformerBodies(
      this.pos,
      this.vel,
      [p0.moveX, p1.moveX],
      [p0.moveY < -0.3 || p0.dash, p1.moveY < -0.3 || p1.dash || p1Vault],
      activePlats,
      [JUMP, p1Vault ? 13.4 : JUMP],
    );

    if (p1.primary || p1.primaryPressed) {
      for (let s = 0; s < 3; s++) {
        if (!this.switches[s] && Math.hypot(this.pos[1][0] - this.swPos[s][0], this.pos[1][1] - this.swPos[s][1]) < 2.0) {
          this.switches[s] = true;
          this.score += 18;
          this.rumble[1] = 0.6;
          sfx.deliver(2);
          this.vfx.burst(toPxX(this.swPos[s][0]), toPxY(this.swPos[s][1]), GOLD, 18, 160);
          this.vfx.popup(toPxX(this.swPos[s][0]), toPxY(this.swPos[s][1]) - 18, "+18 🔨", GOLD, 16);
        }
      }
    }
    if (this.switches.every(Boolean) && this.pos.some(([x, y]) => Math.hypot(x - this.gate[0], y - this.gate[1]) < 2.0)) {
      this.stages += 1;
      this.score += 45;
      this.rumble = [0.8, 0.8];
      sfx.deliver(3);
      this.vfx.burst(toPxX(10), toPxY(9.2), EMERALD, 28, 220);
      this.vfx.popup(toPxX(10), toPxY(9.2) - 20, "+45 登顶通关!", EMERALD, 18);
      this.pos = [[3, PR], [16.5, PR]];
      this.vel = [[0, 0], [0, 0]];
      this.switches = [false, false, false];
      this.nailOn = [false, false];
    }
    this.stepCount += 1;
  }

  aiInput(idx: 0 | 1): PlayerInput {
    const inp = emptyInput();
    const me = this.pos[idx];
    let tgt = [7.5, 5.0];
    if (idx === 0) {
      tgt = me[1] < 2 ? [4.0, 2.5] : [7.5, 5.0];
      if ((!this.nailOn[0] || !this.nailOn[1]) && this.stepCount % 20 === 0) {
        inp.primary = true; inp.primaryPressed = true;
      }
    } else {
      const sw = this.switches.findIndex((s) => !s);
      tgt = sw >= 0 ? this.swPos[sw] : this.gate;
      if (sw >= 0 && Math.hypot(me[0] - tgt[0], me[1] - tgt[1]) < 2.0) {
        inp.primary = true; inp.primaryPressed = true;
      }
    }
    if (tgt[0] - me[0] > 0.35) inp.moveX = 1;
    else if (tgt[0] - me[0] < -0.35) inp.moveX = -1;
    if (tgt[1] > me[1] + 0.55 && this.grounded[idx]) inp.moveY = -1;
    return inp;
  }

  render(_alpha: number, dtSec: number, rctx: RenderContext): void {
    const g = this.gfx;
    g.clear();
    const sh = this.vfx.update(dtSec);
    this.root.position.set(sh.shakeX, sh.shakeY);

    // Subtle border frame over sunset workshop tower backdrop
    g.roundRect(0, 0, BW, BH, 12).stroke({ color: 0xf59e0b, width: 3, alpha: 0.45 });
    // Central soft-wood pillar (x=10)
    g.roundRect(toPxX(9.55), toPxY(9.0), 38, toPxY(0) - toPxY(9.0), 6).fill(0x78350f).stroke({ color: 0xf59e0b, width: 2.5 });
    // Floor + platforms
    g.rect(0, BH - 14, BW, 14).fill(0x334155);
    for (const [x0, x1, py] of this.plats) {
      g.roundRect(toPxX(x0), toPxY(py), (x1 - x0) * SCALE, 15, 5).fill(0x475569).stroke({ color: 0xfde68a, width: 1.8, alpha: 0.75 });
    }
    // Summit gate
    const allSw = this.switches.every(Boolean);
    g.circle(toPxX(10), toPxY(9.2), 26).fill({ color: allSw ? EMERALD : 0x475569, alpha: 0.35 }).stroke({ color: allSw ? EMERALD : 0x94a3b8, width: 4 });
    // Crystal switches
    for (let s = 0; s < 3; s++) {
      const [sx, sy] = this.swPos[s];
      g.poly([toPxX(sx), toPxY(sy) - 18, toPxX(sx) + 14, toPxY(sy), toPxX(sx), toPxY(sy) + 18, toPxX(sx) - 14, toPxY(sy)])
        .fill(this.switches[s] ? 0x334155 : GOLD)
        .stroke({ color: this.switches[s] ? 0x475569 : 0xffffff, width: 2 });
    }
    // Nails
    for (let i = 0; i < 2; i++) {
      this.nailSpr[i].visible = this.nailOn[i];
      if (this.nailOn[i]) {
        this.nailSpr[i].position.set(toPxX(this.nails[i][0]), toPxY(this.nails[i][1]) + 4);
      }
    }
    // Studio Blender Heroes
    for (let i = 0; i < 2; i++) {
      const px = toPxX(this.pos[i][0]), py = toPxY(this.pos[i][1]);
      const col = i === 0 ? CYAN : ROSE;
      g.ellipse(px, py + 17, 16, 6).fill({ color: 0x020617, alpha: 0.5 });
      this.heroSpr[i].position.set(px, py);
      if (Math.abs(this.vel[i][0]) > 0.3) this.heroSpr[i].scale.x = Math.sign(this.vel[i][0]) * Math.abs(this.heroSpr[i].scale.x);
      this.badges[i].setStyle(`${who(i as 0 | 1, rctx.mode, rctx.lang)} ${i === 0 ? "🔩" : "🔨"}`, col, 0xf8fafc);
      this.badges[i].view.position.set(px, py - 36);
    }
    this.hammerSpr.position.set(toPxX(this.pos[1][0]) + 18, toPxY(this.pos[1][1]) - 8);
  }

  hud(lang: Lang): GameHud {
    const zh = lang === "zh";
    const done = this.isDone();
    const rank = coopRank(this.score, 260, 160, 80);
    return {
      m1Label: zh ? "攀登得分" : "CLIMB SCORE",
      m1Value: `${Math.round(this.score)}`,
      m1Color: "gold",
      m2Label: zh ? "水晶开关" : "SWITCHES",
      m2Value: `${this.switches.filter(Boolean).length}/3`,
      m2Color: "cyan",
      m3Label: zh ? "登顶轮数" : "SUMMITS",
      m3Value: `${this.stages}`,
      m3Color: "emerald",
      secondsLeft: Math.max(0, Math.ceil(((this.maxSteps - this.stepCount) * this.stepMs) / 1000)),
      statusTag: zh ? "1P 钉铁钉搭台 · 2P 挥锤破晶" : "P1 Nails · P2 Hammer",
      done,
      rank,
      verdictText: zh ? `合作登顶 ${this.stages} 次！` : `Reached ${this.stages} summits!`,
      finalLeftLabel: zh ? "团队得分" : "Team Score",
      finalLeftValue: `${Math.round(this.score)}`,
      finalRightLabel: zh ? "登顶次数" : "Summits",
      finalRightValue: `${this.stages}`,
      baselineScore: this.score,
    };
  }

  isDone(): boolean { return this.stepCount >= this.maxSteps; }
  consumeRumble(): [number, number] { const r = this.rumble; this.rumble = [0, 0]; return r; }
  setVisible(v: boolean): void { this.root.visible = v; }
  destroy(): void { this.vfx.clear(); this.root.removeChildren(); }
}

// ============================================================================
// 2. sap_and_match_v2
// ============================================================================
class SapMatchGame implements ArcadeGameModule {
  id = "sap_and_match_v2";
  family = "platformer" as const;
  dimension = "2D" as const;
  isPvp = false;
  stepMs = 40;
  boardWidth = BW;
  boardHeight = BH;

  titleZh = "树脂火种 · 弹跳爆破";
  titleEn = "Sap & Match · Bramble Combo";
  descZh = "1P 喷射琥珀树脂包裹荆棘或造高弹跳垫，2P 发射火星点燃树脂炸开荆棘抢救3颗树苗核！";
  descEn = "P1 sprays amber sap to coat brambles or create bouncy trampolines; P2 fires sparks to ignite coated brambles and rescue sprout cores!";
  missionZh = "玩法：1P走到紫色荆棘旁按【空格/左键】喷树脂（按【右键】在脚下造超级弹跳垫）；2P按【空格】点燃沾满树脂的荆棘炸开通路，一起收集3颗绿色树苗核(+22)！";
  missionEn = "P1 sprays amber sap onto purple brambles with [Space/Click] (or [R-Click] bouncy pad); P2 ignites coated brambles & collects 3 green Sprout Cores (+22)!";
  controlsZh = '<span><kbd>A/D</kbd> 移动</span><span><kbd>W</kbd>/<kbd>🎮A</kbd> 跳跃</span><span><kbd>Space</kbd>/<kbd>左键</kbd> 喷树脂/点火</span><span><kbd>右键</kbd> 树脂跳垫</span>';
  controlsEn = '<span><kbd>A/D</kbd> Run</span><span><kbd>W</kbd>/<kbd>🎮A</kbd> Jump</span><span><kbd>Space</kbd>/<kbd>Click</kbd> Sap/Spark</span><span><kbd>R-Click</kbd> Bounce Pad</span>';

  private readonly plats: Array<[number, number, number]> = [[0, 8, 2.4], [12, 20, 2.4], [4, 16, 5.4], [7, 13, 8.2]];
  private readonly brambles = [[6.5, 3.1], [13.5, 3.1], [10.0, 6.1]];
  private readonly cores = [[6.5, 4.0], [13.5, 4.0], [10.0, 8.9]];

  private root!: Container;
  private gfx = new Graphics();
  private vfx = new VfxManager();
  private heroSpr: Sprite[] = [];
  private badges: CalloutBadge[] = [];
  private pos = [[2.5, PR], [17.5, PR]];
  private vel = [[0, 0], [0, 0]];
  private grounded = [true, true];
  private coated = [false, false, false];
  private brambleUp = [true, true, true];
  private coreTaken = [false, false, false];
  private pad = [10, PR];
  private padOn = false;
  private clears = 0;
  private score = 0;
  private stepCount = 0;
  private maxSteps = 1200;
  private rumble: [number, number] = [0, 0];

  init(ctx: GameInitContext): void {
    this.root = ctx.root;
    const bg = ctx.atlas.makeBackdrop("bg_botanical", BW, BH, 0.96);
    if (bg) this.root.addChild(bg);
    this.root.addChild(this.gfx, this.vfx.container);
    this.heroSpr = [new Sprite(ctx.atlas.tex("hero_sap_p1")), new Sprite(ctx.atlas.tex("hero_match_p2"))];
    for (const h of this.heroSpr) { h.anchor.set(0.5, 0.58); h.width = 56; h.height = 56; this.root.addChild(h); }
    this.badges = [
      new CalloutBadge("1P 树脂枪", AMBER, 0xfef3c7, 11, true),
      new CalloutBadge("AI 火柴枪", ROSE, 0xffe4e6, 11, true),
    ];
    for (const b of this.badges) this.root.addChild(b.view);
    this.restart();
  }

  restart(): void {
    this.pos = [[2.5, PR], [17.5, PR]];
    this.vel = [[0, 0], [0, 0]];
    this.grounded = [true, true];
    this.coated = [false, false, false];
    this.brambleUp = [true, true, true];
    this.coreTaken = [false, false, false];
    this.pad = [10, PR];
    this.padOn = false;
    this.clears = 0;
    this.score = 0;
    this.stepCount = 0;
    this.vfx.clear();
  }

  step(p0: PlayerInput, p1: PlayerInput): void {
    if (this.isDone()) return;
    this.grounded = stepPlatformerBodies(
      this.pos, this.vel, [p0.moveX, p1.moveX],
      [p0.moveY < -0.3 || p0.dash, p1.moveY < -0.3 || p1.dash], this.plats,
    );
    if (p0.primary || p0.primaryPressed) {
      for (let b = 0; b < 3; b++) {
        if (this.brambleUp[b] && !this.coated[b] && Math.hypot(this.pos[0][0] - this.brambles[b][0], this.pos[0][1] - this.brambles[b][1]) < 3.0) {
          this.coated[b] = true; this.score += 4; sfx.pickup();
          this.vfx.burst(toPxX(this.brambles[b][0]), toPxY(this.brambles[b][1]), AMBER, 12, 110);
        }
      }
    }
    if (p0.secondaryPressed || p0.skillPressed) {
      this.pad = [...this.pos[0]]; this.padOn = true; sfx.switchFlip();
    }
    if (this.padOn) {
      for (let i = 0; i < 2; i++) {
        if (Math.hypot(this.pos[i][0] - this.pad[0], this.pos[i][1] - this.pad[1]) < 1.3) {
          this.vel[i][1] = 14.2;
        }
      }
    }
    if (p1.primary || p1.primaryPressed) {
      for (let b = 0; b < 3; b++) {
        if (this.brambleUp[b] && this.coated[b] && Math.hypot(this.pos[1][0] - this.brambles[b][0], this.pos[1][1] - this.brambles[b][1]) < 4.0) {
          this.brambleUp[b] = false; this.score += 15; this.rumble[1] = 0.6; sfx.explosion();
          this.vfx.burst(toPxX(this.brambles[b][0]), toPxY(this.brambles[b][1]), ROSE, 20, 180);
          this.vfx.popup(toPxX(this.brambles[b][0]), toPxY(this.brambles[b][1]) - 18, "+15 🔥 爆燃!", GOLD, 16);
        }
      }
    }
    for (let c = 0; c < 3; c++) {
      if (!this.coreTaken[c] && !this.brambleUp[c] && this.pos.some(([x, y]) => Math.hypot(x - this.cores[c][0], y - this.cores[c][1]) < 1.35)) {
        this.coreTaken[c] = true; this.score += 22; sfx.deliver(2);
        this.vfx.burst(toPxX(this.cores[c][0]), toPxY(this.cores[c][1]), EMERALD, 16, 150);
        this.vfx.popup(toPxX(this.cores[c][0]), toPxY(this.cores[c][1]) - 16, "+22 🌱", EMERALD, 16);
      }
    }
    if (this.coreTaken.every(Boolean)) {
      this.clears += 1; this.score += 30;
      this.coated = [false, false, false];
      this.brambleUp = [true, true, true];
      this.coreTaken = [false, false, false];
      this.vfx.popup(BW * 0.5, 90, "+30 新一波树苗!", GOLD, 19);
    }
    this.stepCount += 1;
  }

  aiInput(idx: 0 | 1): PlayerInput {
    const inp = emptyInput();
    const me = this.pos[idx];
    let tgt = this.cores[0];
    if (idx === 0) {
      const b = this.brambleUp.findIndex((up, k) => up && !this.coated[k]);
      const c = this.coreTaken.findIndex((t) => !t);
      tgt = b >= 0 ? this.brambles[b] : this.cores[Math.max(0, c)];
      if (b >= 0 && Math.hypot(me[0] - tgt[0], me[1] - tgt[1]) < 2.9) { inp.primary = true; inp.primaryPressed = true; }
    } else {
      const b = this.brambleUp.findIndex((up, k) => up && this.coated[k]);
      const c = this.coreTaken.findIndex((t) => !t);
      tgt = b >= 0 ? this.brambles[b] : this.cores[Math.max(0, c)];
      if (b >= 0 && Math.hypot(me[0] - tgt[0], me[1] - tgt[1]) < 3.8) { inp.primary = true; inp.primaryPressed = true; }
    }
    if (tgt[0] - me[0] > 0.35) inp.moveX = 1;
    else if (tgt[0] - me[0] < -0.35) inp.moveX = -1;
    if (tgt[1] > me[1] + 0.5 && this.grounded[idx]) inp.moveY = -1;
    return inp;
  }

  render(_alpha: number, dtSec: number, rctx: RenderContext): void {
    const g = this.gfx;
    g.clear();
    const sh = this.vfx.update(dtSec);
    this.root.position.set(sh.shakeX, sh.shakeY);

    g.roundRect(0, 0, BW, BH, 12).stroke({ color: 0x34d399, width: 3, alpha: 0.45 });
    g.rect(0, BH - 14, BW, 14).fill(0x1f3a2e);
    for (const [x0, x1, py] of this.plats) {
      g.roundRect(toPxX(x0), toPxY(py), (x1 - x0) * SCALE, 14, 6).fill(0x284e3d).stroke({ color: 0x34d399, width: 1.8 });
    }
    if (this.padOn) {
      g.ellipse(toPxX(this.pad[0]), toPxY(this.pad[1]) + 8, 38, 12).fill(AMBER).stroke({ color: GOLD, width: 2.5 });
    }
    for (let b = 0; b < 3; b++) {
      if (this.brambleUp[b]) {
        const [bx, by] = this.brambles[b];
        g.circle(toPxX(bx), toPxY(by), 26)
          .fill(this.coated[b] ? AMBER : 0x581c87)
          .stroke({ color: this.coated[b] ? GOLD : 0xc084fc, width: 3 });
      }
      if (!this.coreTaken[b]) {
        const [cx, cy] = this.cores[b];
        g.circle(toPxX(cx), toPxY(cy), 15).fill(this.brambleUp[b] ? 0x1e293b : EMERALD).stroke({ color: 0xffffff, width: 2 });
      }
    }
    for (let i = 0; i < 2; i++) {
      const px = toPxX(this.pos[i][0]), py = toPxY(this.pos[i][1]);
      const col = i === 0 ? AMBER : ROSE;
      g.ellipse(px, py + 17, 16, 6).fill({ color: 0x020617, alpha: 0.5 });
      this.heroSpr[i].position.set(px, py);
      if (Math.abs(this.vel[i][0]) > 0.3) this.heroSpr[i].scale.x = Math.sign(this.vel[i][0]) * Math.abs(this.heroSpr[i].scale.x);
      this.badges[i].setStyle(`${who(i as 0 | 1, rctx.mode, rctx.lang)} ${i === 0 ? "🍯" : "🔥"}`, col, 0xf8fafc);
      this.badges[i].view.position.set(px, py - 36);
    }
  }

  hud(lang: Lang): GameHud {
    const zh = lang === "zh";
    const done = this.isDone();
    const rank = coopRank(this.score, 320, 200, 100);
    return {
      m1Label: zh ? "组合得分" : "COMBO SCORE",
      m1Value: `${Math.round(this.score)}`,
      m1Color: "gold",
      m2Label: zh ? "清空波次" : "WAVES",
      m2Value: `${this.clears}`,
      m2Color: "emerald",
      m3Label: zh ? "剩余树苗" : "CORES LEFT",
      m3Value: `${this.coreTaken.filter((x) => !x).length}/3`,
      m3Color: "cyan",
      secondsLeft: Math.max(0, Math.ceil(((this.maxSteps - this.stepCount) * this.stepMs) / 1000)),
      statusTag: zh ? "先喷琥珀树脂 · 再点火爆燃" : "Coat Sap → Ignite Spark",
      done,
      rank,
      verdictText: zh ? `完成 ${this.clears} 轮树脂爆破！` : `Cleared ${this.clears} botanical waves!`,
      finalLeftLabel: zh ? "团队得分" : "Team Score",
      finalLeftValue: `${Math.round(this.score)}`,
      finalRightLabel: zh ? "完成轮数" : "Waves",
      finalRightValue: `${this.clears}`,
      baselineScore: this.score,
    };
  }

  isDone(): boolean { return this.stepCount >= this.maxSteps; }
  consumeRumble(): [number, number] { const r = this.rumble; this.rumble = [0, 0]; return r; }
  setVisible(v: boolean): void { this.root.visible = v; }
  destroy(): void { this.vfx.clear(); this.root.removeChildren(); }
}

// ============================================================================
// 3. polarity_twins_v2
// ============================================================================
class PolarityTwinsGame implements ArcadeGameModule {
  id = "polarity_twins_v2";
  family = "platformer" as const;
  dimension = "2D" as const;
  isPvp = false;
  stepMs = 40;
  boardWidth = BW;
  boardHeight = BH;

  titleZh = "磁极双子 · 同斥异吸弹射";
  titleEn = "Polarity Twins · Magnet Fling";
  descZh = "红蓝磁极双人闯关！切换【同极相斥】把彼此弹射上高空抢星，【异极相吸】凌空拉回队友！";
  descEn = "Toggle North/South magnetic polarity! Same polarity REPELS for huge vertical super-flings; opposite polarity ATTRACTS!";
  missionZh = "玩法：A/D移动，W跳跃！按住【空格/左键】切换磁极：当双人同色靠近时触发【磁暴弹射】冲上最高平台吃金星(+20)！";
  missionEn = "Move A/D, Jump W! Hold [Space/Click] to flip polarity: matching colors near each other trigger a Magnetic Super-Fling to grab high Golden Stars (+20)!";
  controlsZh = '<span><kbd>A/D</kbd> 移动</span><span><kbd>W</kbd>/<kbd>🎮A</kbd> 跳跃</span><span><kbd>Space</kbd>/<kbd>左键</kbd>/<kbd>🎮X</kbd> 切换红/蓝磁极</span>';
  controlsEn = '<span><kbd>A/D</kbd> Move</span><span><kbd>W</kbd>/<kbd>🎮A</kbd> Jump</span><span><kbd>Space</kbd>/<kbd>Click</kbd> Flip Polarity</span>';

  private readonly plats: Array<[number, number, number]> = [[0, 6.5, 2.5], [13.5, 20, 2.5], [6.5, 13.5, 5.2], [2, 7, 7.6], [13, 18, 7.6]];
  private readonly starSpawns = [[4, 3.5], [16, 3.5], [10, 6.2], [4.5, 8.6], [15.5, 8.6]];

  private root!: Container;
  private gfx = new Graphics();
  private vfx = new VfxManager();
  private badges: CalloutBadge[] = [];
  private magSpr: Sprite[] = [];
  private pos = [[8.5, PR], [11.5, PR]];
  private vel = [[0, 0], [0, 0]];
  private grounded = [true, true];
  private pol = [0, 1];
  private flingCd = 0;
  private starIdx = 2;
  private stars = 0;
  private score = 0;
  private stepCount = 0;
  private maxSteps = 1200;
  private rumble: [number, number] = [0, 0];

  init(ctx: GameInitContext): void {
    this.root = ctx.root;
    const bg = ctx.atlas.makeBackdrop("bg_astral", BW, BH, 0.96);
    if (bg) this.root.addChild(bg);
    this.root.addChild(this.gfx, this.vfx.container);
    this.magSpr = [new Sprite(ctx.atlas.tex("magnet_red")), new Sprite(ctx.atlas.tex("magnet_blue"))];
    for (const m of this.magSpr) { m.anchor.set(0.5); m.width = 48; m.height = 48; this.root.addChild(m); }
    this.badges = [
      new CalloutBadge("1P 磁极", ROSE, 0xffe4e6, 11, true),
      new CalloutBadge("AI 磁极", CYAN, 0xecfeff, 11, true),
    ];
    for (const b of this.badges) this.root.addChild(b.view);
    this.restart();
  }

  restart(): void {
    this.pos = [[8.5, PR], [11.5, PR]];
    this.vel = [[0, 0], [0, 0]];
    this.grounded = [true, true];
    this.pol = [0, 1];
    this.flingCd = 0;
    this.starIdx = 2;
    this.stars = 0;
    this.score = 0;
    this.stepCount = 0;
    this.vfx.clear();
  }

  step(p0: PlayerInput, p1: PlayerInput): void {
    if (this.isDone()) return;
    this.pol[0] = p0.primary ? 1 : 0;
    this.pol[1] = p1.primary ? 0 : 1;
    const dx = this.pos[1][0] - this.pos[0][0], dy = this.pos[1][1] - this.pos[0][1];
    const dist = Math.hypot(dx, dy) || 0.01;
    const ux = dx / dist, uy = dy / dist;
    const same = this.pol[0] === this.pol[1];
    if (same && dist < 2.9 && this.flingCd === 0) {
      this.vel[0][0] -= 3 * ux; this.vel[0][1] += 12.2;
      this.vel[1][0] += 3 * ux; this.vel[1][1] += 12.2;
      this.flingCd = 18; this.score += 1; this.rumble = [0.5, 0.5]; sfx.laser();
      this.vfx.burst(toPxX((this.pos[0][0] + this.pos[1][0]) * 0.5), toPxY((this.pos[0][1] + this.pos[1][1]) * 0.5), GOLD, 16, 160);
    } else if (!same && dist < 6.5 && dist > 1.0) {
      this.vel[0][0] += 0.45 * ux; this.vel[0][1] += 0.45 * uy;
      this.vel[1][0] -= 0.45 * ux; this.vel[1][1] -= 0.45 * uy;
    }
    this.flingCd = Math.max(0, this.flingCd - 1);

    this.grounded = stepPlatformerBodies(
      this.pos, this.vel, [p0.moveX, p1.moveX],
      [p0.moveY < -0.3 || p0.dash, p1.moveY < -0.3 || p1.dash], this.plats,
    );
    const sp = this.starSpawns[this.starIdx];
    if (this.pos.some(([x, y]) => Math.hypot(x - sp[0], y - sp[1]) < 1.35)) {
      this.stars += 1; this.score += 20; sfx.deliver(2);
      this.vfx.burst(toPxX(sp[0]), toPxY(sp[1]), GOLD, 18, 170);
      this.vfx.popup(toPxX(sp[0]), toPxY(sp[1]) - 18, "+20 ⭐", GOLD, 16);
      this.starIdx = (this.starIdx + 1) % this.starSpawns.length;
    }
    this.stepCount += 1;
  }

  aiInput(idx: 0 | 1): PlayerInput {
    const inp = emptyInput();
    const me = this.pos[idx], pa = this.pos[1 - idx];
    const tgt = this.starSpawns[this.starIdx];
    if (tgt[0] - me[0] > 0.35) inp.moveX = 1;
    else if (tgt[0] - me[0] < -0.35) inp.moveX = -1;
    if (tgt[1] > me[1] + 0.5 && this.grounded[idx]) inp.moveY = -1;
    const wantRepel = tgt[1] > me[1] + 1.8 && Math.hypot(pa[0] - me[0], pa[1] - me[1]) < 2.7;
    inp.primary = idx === 0 ? false : wantRepel;
    return inp;
  }

  render(_alpha: number, dtSec: number, rctx: RenderContext): void {
    const g = this.gfx;
    g.clear();
    const sh = this.vfx.update(dtSec);
    this.root.position.set(sh.shakeX, sh.shakeY);

    g.roundRect(0, 0, BW, BH, 12).stroke({ color: 0x818cf8, width: 3, alpha: 0.5 });
    g.rect(0, BH - 14, BW, 14).fill(0x1e293b);
    for (const [x0, x1, py] of this.plats) {
      g.roundRect(toPxX(x0), toPxY(py), (x1 - x0) * SCALE, 14, 6).fill({ color: 0x312e81, alpha: 0.9 }).stroke({ color: 0x818cf8, width: 2 });
    }
    // Magnetic field beam between twins
    const p0x = toPxX(this.pos[0][0]), p0y = toPxY(this.pos[0][1]);
    const p1x = toPxX(this.pos[1][0]), p1y = toPxY(this.pos[1][1]);
    const same = this.pol[0] === this.pol[1];
    g.moveTo(p0x, p0y).lineTo(p1x, p1y).stroke({ color: same ? GOLD : 0xa78bfa, width: same ? 4 : 2, alpha: 0.7 });

    // Golden star target
    const [sx, sy] = this.starSpawns[this.starIdx];
    g.circle(toPxX(sx), toPxY(sy), 18).fill(GOLD).stroke({ color: 0xffffff, width: 3 });

    for (let i = 0; i < 2; i++) {
      const px = toPxX(this.pos[i][0]), py = toPxY(this.pos[i][1]);
      const col = this.pol[i] === 0 ? ROSE : CYAN;
      this.magSpr[i].position.set(px, py);
      g.circle(px, py, 22).stroke({ color: col, width: 3.5 });
      this.badges[i].setStyle(`${who(i as 0 | 1, rctx.mode, rctx.lang)} ${this.pol[i] === 0 ? "N红" : "S蓝"}`, col, 0xf8fafc);
      this.badges[i].view.position.set(px, py - 34);
    }
  }

  hud(lang: Lang): GameHud {
    const zh = lang === "zh";
    const done = this.isDone();
    const rank = coopRank(this.score, 260, 160, 80);
    return {
      m1Label: zh ? "磁力得分" : "SCORE",
      m1Value: `${Math.round(this.score)}`,
      m1Color: "gold",
      m2Label: zh ? "收集金星" : "STARS",
      m2Value: `${this.stars}`,
      m2Color: "emerald",
      m3Label: zh ? "当前磁场" : "FIELD",
      m3Value: this.pol[0] === this.pol[1] ? (zh ? "💥 同极相斥" : "💥 REPEL") : (zh ? "🧲 异极相吸" : "🧲 ATTRACT"),
      m3Color: this.pol[0] === this.pol[1] ? "rose" : "cyan",
      secondsLeft: Math.max(0, Math.ceil(((this.maxSteps - this.stepCount) * this.stepMs) / 1000)),
      statusTag: zh ? "同色靠近触发磁暴弹射！" : "Match colors nearby to Super-Fling!",
      done,
      rank,
      verdictText: zh ? `收集 ${this.stars} 颗高空磁星！` : `Collected ${this.stars} magnetic stars!`,
      finalLeftLabel: zh ? "团队得分" : "Score",
      finalLeftValue: `${Math.round(this.score)}`,
      finalRightLabel: zh ? "金星数" : "Stars",
      finalRightValue: `${this.stars}`,
      baselineScore: this.score,
    };
  }

  isDone(): boolean { return this.stepCount >= this.maxSteps; }
  consumeRumble(): [number, number] { const r = this.rumble; this.rumble = [0, 0]; return r; }
  setVisible(v: boolean): void { this.root.visible = v; }
  destroy(): void { this.vfx.clear(); this.root.removeChildren(); }
}

// ============================================================================
// 4. fire_frost_temple_v2
// ============================================================================
class FireFrostTempleGame implements ArcadeGameModule {
  id = "fire_frost_temple_v2";
  family = "platformer" as const;
  dimension = "2D" as const;
  isPvp = false;
  stepMs = 40;
  boardWidth = BW;
  boardHeight = BH;

  titleZh = "冰火神殿 · 融冰结桥";
  titleEn = "Fire & Frost Temple · Element Co-op";
  descZh = "火焰与冰霜横版搭档！冰侠冻住中层水面搭桥给火侠过，火侠融化高台冰墙让冰侠吃宝石！";
  descEn = "Elemental 2D platformer! Frost freezes water pools into ice bridges for Ember; Ember melts ice walls blocking Frost!";
  missionZh = "玩法：你是🔥火侠（1P），靠近中上【巨冰墙】按【空格/左键】融化它帮冰侠通关，同时收集2颗红色火宝石(+18)；冰侠会帮你冻住中层水面！";
  missionEn = "You are 🔥 Ember (1P): melt the upper Ice Wall with [Space/Click] for Frost and collect 2 Red Gems (+18); Frost freezes the water bridge for you!";
  controlsZh = '<span><kbd>A/D</kbd> 移动</span><span><kbd>W</kbd>/<kbd>🎮A</kbd> 跳跃</span><span><kbd>Space</kbd>/<kbd>左键</kbd>/<kbd>🎮X</kbd> 喷火融冰 / 寒冰结桥</span>';
  controlsEn = '<span><kbd>A/D</kbd> Move</span><span><kbd>W</kbd>/<kbd>🎮A</kbd> Jump</span><span><kbd>Space</kbd>/<kbd>Click</kbd> Flame / Freeze</span>';

  private readonly plats: Array<[number, number, number]> = [[0, 7, 2.5], [13, 20, 2.5], [5.5, 14.5, 5.2], [1.5, 6.5, 7.6], [13.5, 18.5, 7.6]];
  private readonly pool: [number, number, number] = [7, 13, 2.5];
  private readonly iceWall = [10, 5.9];
  private readonly redGems = [[15.5, 3.3], [16.0, 8.4]];
  private readonly blueGems = [[4.0, 3.3], [4.0, 8.4]];

  private root!: Container;
  private gfx = new Graphics();
  private vfx = new VfxManager();
  private heroSpr: Sprite[] = [];
  private badges: CalloutBadge[] = [];
  private pos = [[3, PR], [17, PR]];
  private vel = [[0, 0], [0, 0]];
  private grounded = [true, true];
  private bridgeFrozen = false;
  private wallMelted = false;
  private redTaken = [false, false];
  private blueTaken = [false, false];
  private clears = 0;
  private score = 0;
  private stepCount = 0;
  private maxSteps = 1200;
  private rumble: [number, number] = [0, 0];

  init(ctx: GameInitContext): void {
    this.root = ctx.root;
    const bg = ctx.atlas.makeBackdrop("bg_temple", BW, BH, 0.96);
    if (bg) this.root.addChild(bg);
    this.root.addChild(this.gfx, this.vfx.container);
    this.heroSpr = [new Sprite(ctx.atlas.tex("hero_ember_p1")), new Sprite(ctx.atlas.tex("hero_frost_p2"))];
    for (const h of this.heroSpr) { h.anchor.set(0.5, 0.58); h.width = 56; h.height = 56; this.root.addChild(h); }
    this.badges = [
      new CalloutBadge("1P 🔥火侠", ROSE, 0xffe4e6, 11, true),
      new CalloutBadge("AI ❄️冰侠", CYAN, 0xecfeff, 11, true),
    ];
    for (const b of this.badges) this.root.addChild(b.view);
    this.restart();
  }

  restart(): void {
    this.pos = [[3, PR], [17, PR]];
    this.vel = [[0, 0], [0, 0]];
    this.grounded = [true, true];
    this.bridgeFrozen = false;
    this.wallMelted = false;
    this.redTaken = [false, false];
    this.blueTaken = [false, false];
    this.clears = 0;
    this.score = 0;
    this.stepCount = 0;
    this.vfx.clear();
  }

  step(p0: PlayerInput, p1: PlayerInput): void {
    if (this.isDone()) return;
    if (p1.primary && !this.bridgeFrozen && Math.abs(this.pos[1][0] - 10) < 5) {
      this.bridgeFrozen = true; this.score += 10; sfx.switchFlip();
      this.vfx.burst(toPxX(10), toPxY(2.5), CYAN, 16, 130);
      this.vfx.popup(toPxX(10), toPxY(2.5) - 18, "❄️ 冰桥已结!", CYAN, 15);
    }
    if (p0.primary && !this.wallMelted && Math.hypot(this.pos[0][0] - this.iceWall[0], this.pos[0][1] - this.iceWall[1]) < 4.5) {
      this.wallMelted = true; this.score += 10; sfx.explosion();
      this.vfx.burst(toPxX(10), toPxY(5.9), AMBER, 16, 140);
      this.vfx.popup(toPxX(10), toPxY(5.9) - 18, "🔥 冰墙融化!", AMBER, 15);
    }
    const prevP1X = this.pos[1][0];
    const plats = this.bridgeFrozen ? [...this.plats, this.pool] : this.plats;
    this.grounded = stepPlatformerBodies(
      this.pos, this.vel, [p0.moveX, p1.moveX],
      [p0.moveY < -0.3 || p0.dash, p1.moveY < -0.3 || p1.dash], plats,
    );
    if (!this.wallMelted && Math.abs(this.pos[1][0] - 10) < 0.8 && Math.abs(this.pos[1][1] - 5.9) < 1.2) {
      this.pos[1][0] = prevP1X;
    }
    for (let i = 0; i < 2; i++) {
      if (!this.redTaken[i] && Math.hypot(this.pos[0][0] - this.redGems[i][0], this.pos[0][1] - this.redGems[i][1]) < 1.35) {
        this.redTaken[i] = true; this.score += 18; sfx.pickup();
        this.vfx.burst(toPxX(this.redGems[i][0]), toPxY(this.redGems[i][1]), ROSE, 14, 140);
      }
      if (!this.blueTaken[i] && Math.hypot(this.pos[1][0] - this.blueGems[i][0], this.pos[1][1] - this.blueGems[i][1]) < 1.35) {
        this.blueTaken[i] = true; this.score += 18; sfx.pickup();
        this.vfx.burst(toPxX(this.blueGems[i][0]), toPxY(this.blueGems[i][1]), CYAN, 14, 140);
      }
    }
    if (this.redTaken.every(Boolean) && this.blueTaken.every(Boolean)) {
      this.clears += 1; this.score += 35; this.rumble = [0.7, 0.7]; sfx.deliver(3);
      this.vfx.popup(BW * 0.5, 90, "+35 神殿通关!", GOLD, 19);
      this.bridgeFrozen = false; this.wallMelted = false;
      this.redTaken = [false, false]; this.blueTaken = [false, false];
      this.pos = [[3, PR], [17, PR]];
    }
    this.stepCount += 1;
  }

  aiInput(idx: 0 | 1): PlayerInput {
    const inp = emptyInput();
    const me = this.pos[idx];
    let tgt = [10, 5.9];
    if (idx === 0) {
      const r = this.redTaken.findIndex((t) => !t);
      tgt = !this.wallMelted ? this.iceWall : this.redGems[Math.max(0, r)];
      if (!this.wallMelted && Math.hypot(me[0] - 10, me[1] - 5.9) < 4.2) inp.primary = true;
    } else {
      const b = this.blueTaken.findIndex((t) => !t);
      tgt = !this.bridgeFrozen ? [11.5, 2.9] : this.blueGems[Math.max(0, b)];
      if (!this.bridgeFrozen && Math.abs(me[0] - 10) < 4.8) inp.primary = true;
    }
    if (tgt[0] - me[0] > 0.35) inp.moveX = 1;
    else if (tgt[0] - me[0] < -0.35) inp.moveX = -1;
    if (tgt[1] > me[1] + 0.5 && this.grounded[idx]) inp.moveY = -1;
    return inp;
  }

  render(_alpha: number, dtSec: number, rctx: RenderContext): void {
    const g = this.gfx;
    g.clear();
    const sh = this.vfx.update(dtSec);
    this.root.position.set(sh.shakeX, sh.shakeY);

    g.roundRect(0, 0, BW, BH, 12).stroke({ color: 0x94a3b8, width: 3, alpha: 0.4 });
    g.rect(0, BH - 14, BW, 14).fill(0x2e2942);
    for (const [x0, x1, py] of this.plats) {
      g.roundRect(toPxX(x0), toPxY(py), (x1 - x0) * SCALE, 14, 5).fill(0x3f3756).stroke({ color: 0xcbd5e1, width: 1.6 });
    }
    // Water / Frozen Ice Bridge
    g.roundRect(toPxX(7), toPxY(2.5), 6 * SCALE, 14, 5)
      .fill(this.bridgeFrozen ? 0x67e8f9 : { color: 0x0284c7, alpha: 0.4 })
      .stroke({ color: CYAN, width: this.bridgeFrozen ? 3 : 1.5 });
    // Ice wall
    if (!this.wallMelted) {
      g.roundRect(toPxX(9.7), toPxY(6.9), 26, 72, 6).fill(0x67e8f9).stroke({ color: 0xffffff, width: 2 });
    }
    // Gems
    for (let i = 0; i < 2; i++) {
      if (!this.redTaken[i]) {
        const [x, y] = this.redGems[i];
        g.poly([toPxX(x), toPxY(y) - 15, toPxX(x) + 12, toPxY(y), toPxX(x), toPxY(y) + 15, toPxX(x) - 12, toPxY(y)]).fill(ROSE).stroke({ color: 0xffffff, width: 2 });
      }
      if (!this.blueTaken[i]) {
        const [x, y] = this.blueGems[i];
        g.poly([toPxX(x), toPxY(y) - 15, toPxX(x) + 12, toPxY(y), toPxX(x), toPxY(y) + 15, toPxX(x) - 12, toPxY(y)]).fill(CYAN).stroke({ color: 0xffffff, width: 2 });
      }
    }
    for (let i = 0; i < 2; i++) {
      const px = toPxX(this.pos[i][0]), py = toPxY(this.pos[i][1]);
      const col = i === 0 ? ROSE : CYAN;
      g.ellipse(px, py + 17, 16, 6).fill({ color: 0x020617, alpha: 0.5 });
      this.heroSpr[i].position.set(px, py);
      if (Math.abs(this.vel[i][0]) > 0.3) this.heroSpr[i].scale.x = Math.sign(this.vel[i][0]) * Math.abs(this.heroSpr[i].scale.x);
      this.badges[i].setStyle(`${who(i as 0 | 1, rctx.mode, rctx.lang)} ${i === 0 ? "🔥" : "❄️"}`, col, 0xf8fafc);
      this.badges[i].view.position.set(px, py - 36);
    }
  }

  hud(lang: Lang): GameHud {
    const zh = lang === "zh";
    const done = this.isDone();
    const rank = coopRank(this.score, 260, 160, 80);
    return {
      m1Label: zh ? "神殿得分" : "TEMPLE SCORE",
      m1Value: `${Math.round(this.score)}`,
      m1Color: "gold",
      m2Label: zh ? "宝石收集" : "GEMS",
      m2Value: `${this.redTaken.filter(Boolean).length + this.blueTaken.filter(Boolean).length}/4`,
      m2Color: "cyan",
      m3Label: zh ? "通关轮数" : "CLEARS",
      m3Value: `${this.clears}`,
      m3Color: "emerald",
      secondsLeft: Math.max(0, Math.ceil(((this.maxSteps - this.stepCount) * this.stepMs) / 1000)),
      statusTag: zh ? "冰侠结桥 · 火侠融墙" : "Frost Freezes · Ember Melts",
      done,
      rank,
      verdictText: zh ? `冰火合力通关 ${this.clears} 座神殿！` : `Cleared ${this.clears} elemental temples!`,
      finalLeftLabel: zh ? "总得分" : "Score",
      finalLeftValue: `${Math.round(this.score)}`,
      finalRightLabel: zh ? "通关数" : "Clears",
      finalRightValue: `${this.clears}`,
      baselineScore: this.score,
    };
  }

  isDone(): boolean { return this.stepCount >= this.maxSteps; }
  consumeRumble(): [number, number] { const r = this.rumble; this.rumble = [0, 0]; return r; }
  setVisible(v: boolean): void { this.root.visible = v; }
  destroy(): void { this.vfx.clear(); this.root.removeChildren(); }
}

export const GAMES: ArcadeGameModule[] = [
  new NailHammerGame(),
  new SapMatchGame(),
  new PolarityTwinsGame(),
  new FireFrostTempleGame(),
];
