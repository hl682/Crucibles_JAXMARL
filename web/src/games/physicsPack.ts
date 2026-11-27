/**
 * Batch 4 Web Pack — 3 Rigid-Body & Constraint Physics Games (25Hz, PixiJS v8):
 * - neon_air_hockey_v2 (1v1 PvP Continuous Mallet & Puck + Gravity Well Skill)
 * - tether_climbers_v2 (Co-op Elastic Rope Wall Climbing)
 * - pinball_coop_v2 (Co-op Dual-Flipper Arcade Pinball Table)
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

function who(idx: 0 | 1, mode: PlayMode, pvp: boolean, lang: Lang): string {
  const zh = lang === "zh";
  if (mode === "ai_duo") return idx === 0 ? "AI-1" : "AI-2";
  if (idx === 0) return zh ? "1P 你" : "1P YOU";
  if (mode === "coop_2p") return "2P";
  return pvp ? (zh ? "AI 对手" : "AI RIVAL") : (zh ? "AI 队友" : "AI PARTNER");
}

// ============================================================================
// 1. neon_air_hockey_v2
// ============================================================================
class NeonAirHockeyGame implements ArcadeGameModule {
  id = "neon_air_hockey_v2";
  family = "physics" as const;
  dimension = "2D" as const;
  isPvp = true;
  stepMs = 40;
  boardWidth = 900;
  boardHeight = 520;

  titleZh = "霓虹气垫球 · 重力涡流对决";
  titleEn = "Neon Air Hockey · Gravity Well";
  descZh = "25Hz 丝滑气垫球 1v1！鼠标直控推杆暴扣高速冰球，按空格/左键开启中圈【重力涡流】折射绝杀！";
  descEn = "1v1 Neon Air Hockey! Follow your mouse or stick with your mallet and trigger the Center Gravity Well to curve shots!";
  missionZh = "玩法：移动【鼠标】（或 WASD/左摇杆）直接控制左侧青色推杆，将冰球撞进右侧红方球门！按【左键/空格】激活中圈重力井扭曲球路，先拿 7 球获胜！";
  missionEn = "Move your Mouse (or WASD/Stick) to smash the glowing puck into the right Red goal! Press [Click/Space] to pulse the Center Gravity Well! First to 7 wins!";
  controlsZh = '<span><kbd>鼠标</kbd>/<kbd>WASD</kbd>/<kbd>🎮左摇杆</kbd> 控推杆</span><span><kbd>左键</kbd>/<kbd>Space</kbd>/<kbd>🎮A</kbd> 重力涡流</span><span>2P: <kbd>↑↓←→</kbd></span>';
  controlsEn = '<span><kbd>Mouse</kbd>/<kbd>WASD</kbd>/<kbd>🎮L-Stick</kbd> Mallet</span><span><kbd>Click</kbd>/<kbd>Space</kbd> Gravity Well</span><span>2P: <kbd>Arrows</kbd></span>';

  private readonly W = 900;
  private readonly H = 520;
  private readonly MR = 30;
  private readonly PR = 19;
  private readonly GOAL_HALF = 110;

  private root!: Container;
  private gfx = new Graphics();
  private vfx = new VfxManager();
  private malletSpr: Sprite[] = [];
  private puckSpr!: Sprite;
  private badges: CalloutBadge[] = [];

  private mPos = [[150, 260], [750, 260]];
  private mVel = [[0, 0], [0, 0]];
  private pPos = [450, 260];
  private pVel = [260, 120];
  private wellT = 0;
  private skillCd = [0, 0];
  private goals = [0, 0];
  private stepCount = 0;
  private maxSteps = 1200;
  private rumble: [number, number] = [0, 0];

  init(ctx: GameInitContext): void {
    this.root = ctx.root;
    const bg = ctx.atlas.makeBackdrop("bg_air_hockey", this.W, this.H, 0.98);
    if (bg) this.root.addChild(bg);
    this.root.addChild(this.gfx, this.vfx.container);
    this.puckSpr = new Sprite(ctx.atlas.tex("hockey_puck"));
    this.puckSpr.anchor.set(0.5); this.puckSpr.width = 48; this.puckSpr.height = 48;
    this.root.addChild(this.puckSpr);
    this.malletSpr = [new Sprite(ctx.atlas.tex("mallet_cyan")), new Sprite(ctx.atlas.tex("mallet_rose"))];
    for (const m of this.malletSpr) { m.anchor.set(0.5); m.width = 74; m.height = 74; this.root.addChild(m); }
    this.badges = [
      new CalloutBadge("1P 推杆", CYAN, 0xecfeff, 11, true),
      new CalloutBadge("AI 推杆", ROSE, 0xffe4e6, 11, true),
    ];
    for (const b of this.badges) this.root.addChild(b.view);
    this.restart();
  }

  restart(): void {
    this.mPos = [[150, 260], [750, 260]];
    this.mVel = [[0, 0], [0, 0]];
    this.pPos = [450, 260];
    this.pVel = [260, (Math.random() - 0.5) * 240];
    this.wellT = 0;
    this.skillCd = [0, 0];
    this.goals = [0, 0];
    this.stepCount = 0;
    this.vfx.clear();
  }

  step(p0: PlayerInput, p1: PlayerInput): void {
    if (this.isDone()) return;
    const inputs = [p0, p1];
    const bounds = [[this.MR + 10, this.W * 0.5 - this.MR], [this.W * 0.5 + this.MR, this.W - this.MR - 10]];

    for (let i = 0; i < 2; i++) {
      this.skillCd[i] = Math.max(0, this.skillCd[i] - 1);
      if ((inputs[i].primary || inputs[i].primaryPressed) && this.skillCd[i] === 0 && this.wellT === 0) {
        this.wellT = 40; this.skillCd[i] = 140; sfx.laser();
        this.vfx.burst(this.W * 0.5, this.H * 0.5, GOLD, 16, 170);
      }
      const ox = this.mPos[i][0], oy = this.mPos[i][1];
      let tx = ox, ty = oy;
      const aimX = inputs[i].aimBoardX;
      const aimY = inputs[i].aimBoardY;
      if (aimX !== null && aimY !== null && i === 0 && Math.hypot(inputs[i].moveX, inputs[i].moveY) < 0.2) {
        tx = aimX; ty = aimY;
      } else {
        tx = ox + inputs[i].moveX * 560 * DT;
        ty = oy + inputs[i].moveY * 560 * DT;
      }
      const dx = tx - ox, dy = ty - oy, d = Math.hypot(dx, dy);
      const maxStep = 640 * DT;
      const nx = Math.max(bounds[i][0], Math.min(bounds[i][1], d > maxStep ? ox + (dx / d) * maxStep : tx));
      const ny = Math.max(this.MR + 10, Math.min(this.H - this.MR - 10, d > maxStep ? oy + (dy / d) * maxStep : ty));
      this.mVel[i] = [(nx - ox) / DT, (ny - oy) / DT];
      this.mPos[i] = [nx, ny];
    }

    this.wellT = Math.max(0, this.wellT - 1);
    const sub = 4, sdt = DT / sub;
    for (let s = 0; s < sub; s++) {
      if (this.wellT > 0) {
        const dx = this.W * 0.5 - this.pPos[0], dy = this.H * 0.5 - this.pPos[1];
        const d = Math.hypot(dx, dy) || 1;
        if (d < 170) {
          this.pVel[0] += ((dx / d) * 650 - (dy / d) * 320) * sdt;
          this.pVel[1] += ((dy / d) * 650 + (dx / d) * 320) * sdt;
        }
      }
      this.pVel[0] *= 1 - 0.14 * sdt;
      this.pVel[1] *= 1 - 0.14 * sdt;
      const spd = Math.hypot(this.pVel[0], this.pVel[1]);
      if (spd > 920) { this.pVel[0] *= 920 / spd; this.pVel[1] *= 920 / spd; }
      this.pPos[0] += this.pVel[0] * sdt;
      this.pPos[1] += this.pVel[1] * sdt;

      if (this.pPos[1] < this.PR + 8) { this.pPos[1] = this.PR + 8; this.pVel[1] = Math.abs(this.pVel[1]) * 0.92; }
      if (this.pPos[1] > this.H - this.PR - 8) { this.pPos[1] = this.H - this.PR - 8; this.pVel[1] = -Math.abs(this.pVel[1]) * 0.92; }

      const inMouth = Math.abs(this.pPos[1] - this.H * 0.5) < this.GOAL_HALF;
      if (!inMouth) {
        if (this.pPos[0] < this.PR + 8) { this.pPos[0] = this.PR + 8; this.pVel[0] = Math.abs(this.pVel[0]) * 0.92; }
        if (this.pPos[0] > this.W - this.PR - 8) { this.pPos[0] = this.W - this.PR - 8; this.pVel[0] = -Math.abs(this.pVel[0]) * 0.92; }
      }

      for (let i = 0; i < 2; i++) {
        const dx = this.pPos[0] - this.mPos[i][0], dy = this.pPos[1] - this.mPos[i][1];
        const d = Math.hypot(dx, dy) || 0.01;
        const minD = this.MR + this.PR;
        if (d < minD) {
          const nx = dx / d, ny = dy / d;
          this.pPos[0] = this.mPos[i][0] + nx * (minD + 1);
          this.pPos[1] = this.mPos[i][1] + ny * (minD + 1);
          const rvx = this.pVel[0] - this.mVel[i][0], rvy = this.pVel[1] - this.mVel[i][1];
          const vn = rvx * nx + rvy * ny;
          if (vn < 0) {
            this.pVel[0] -= 1.85 * vn * nx;
            this.pVel[1] -= 1.85 * vn * ny;
            this.rumble[i] = 0.35;
            sfx.switchFlip();
            this.vfx.burst(this.pPos[0], this.pPos[1], i === 0 ? CYAN : ROSE, 8, 120);
          }
        }
      }

      if (this.pPos[0] > this.W + 6) {
        this.goals[0] += 1; this.pPos = [450, 260]; this.pVel = [-220, (Math.random() - 0.5) * 180];
        this.rumble = [0.7, 0.7]; sfx.deliver(3);
        this.vfx.burst(this.W - 20, this.H * 0.5, CYAN, 26, 240);
        this.vfx.popup(this.W * 0.5, 110, "GOAL! 1P 进球!", CYAN, 24);
        break;
      } else if (this.pPos[0] < -6) {
        this.goals[1] += 1; this.pPos = [450, 260]; this.pVel = [220, (Math.random() - 0.5) * 180];
        this.rumble = [0.7, 0.7]; sfx.explosion();
        this.vfx.burst(20, this.H * 0.5, ROSE, 26, 240);
        this.vfx.popup(this.W * 0.5, 110, "RIVAL GOAL!", ROSE, 24);
        break;
      }
    }
    this.stepCount += 1;
  }

  aiInput(idx: 0 | 1): PlayerInput {
    const inp = emptyInput();
    const me = this.mPos[idx];
    const onMySide = idx === 0 ? this.pPos[0] < this.W * 0.52 : this.pPos[0] > this.W * 0.48;
    const tx = onMySide ? this.pPos[0] + (idx === 0 ? -24 : 24) : idx === 0 ? 115 : this.W - 115;
    const ty = onMySide ? this.pPos[1] : this.H * 0.5 + (this.pPos[1] - this.H * 0.5) * 0.55;
    const dx = tx - me[0], dy = ty - me[1], d = Math.hypot(dx, dy) || 1;
    if (d > 8) { inp.moveX = dx / d; inp.moveY = dy / d; }
    if (Math.hypot(this.pPos[0] - this.W * 0.5, this.pPos[1] - this.H * 0.5) < 130 && this.skillCd[idx] === 0) {
      inp.primary = true;
    }
    return inp;
  }

  render(_alpha: number, dtSec: number, rctx: RenderContext): void {
    const g = this.gfx;
    g.clear();
    const sh = this.vfx.update(dtSec);
    this.root.position.set(sh.shakeX, sh.shakeY);

    g.moveTo(this.W * 0.5, 10).lineTo(this.W * 0.5, this.H - 10).stroke({ color: 0x38bdf8, width: 2.5, alpha: 0.35 });
    g.circle(this.W * 0.5, this.H * 0.5, 86).stroke({ color: this.wellT > 0 ? GOLD : 0x38bdf8, width: this.wellT > 0 ? 5 : 2.5, alpha: this.wellT > 0 ? 0.95 : 0.45 });
    if (this.wellT > 0) {
      g.circle(this.W * 0.5, this.H * 0.5, 140).fill({ color: GOLD, alpha: 0.16 }).stroke({ color: AMBER, width: 2.5 });
    }
    // Goal mouths
    g.rect(0, this.H * 0.5 - this.GOAL_HALF, 10, this.GOAL_HALF * 2).fill(CYAN);
    g.rect(this.W - 10, this.H * 0.5 - this.GOAL_HALF, 10, this.GOAL_HALF * 2).fill(ROSE);

    // Glowing Puck velocity tail + Studio Blender Puck
    g.moveTo(this.pPos[0], this.pPos[1]).lineTo(this.pPos[0] - this.pVel[0] * 0.045, this.pPos[1] - this.pVel[1] * 0.045).stroke({ color: GOLD, width: 14, alpha: 0.35, cap: "round" });
    this.puckSpr.position.set(this.pPos[0], this.pPos[1]);
    // Studio Blender Mallets
    for (let i = 0; i < 2; i++) {
      const col = i === 0 ? CYAN : ROSE;
      this.malletSpr[i].position.set(this.mPos[i][0], this.mPos[i][1]);
      this.badges[i].setStyle(who(i as 0 | 1, rctx.mode, true, rctx.lang), col, 0xf8fafc);
      this.badges[i].view.position.set(this.mPos[i][0], this.mPos[i][1] - 44);
    }
  }

  hud(lang: Lang): GameHud {
    const zh = lang === "zh";
    const done = this.isDone();
    const win = this.goals[0] > this.goals[1];
    return {
      m1Label: zh ? "1P 进球" : "1P GOALS",
      m1Value: `${this.goals[0]}`,
      m1Color: "cyan",
      m2Label: zh ? "对手进球" : "RIVAL GOALS",
      m2Value: `${this.goals[1]}`,
      m2Color: "rose",
      m3Label: zh ? "重力涡流" : "GRAV WELL",
      m3Value: this.wellT > 0 ? (zh ? "🌀 激活!" : "🌀 LIVE!") : this.skillCd[0] > 0 ? `${Math.ceil(this.skillCd[0] / 25)}s` : (zh ? "就绪" : "RDY"),
      m3Color: "gold",
      secondsLeft: Math.max(0, Math.ceil(((this.maxSteps - this.stepCount) * this.stepMs) / 1000)),
      statusTag: zh ? "先得 7 球获胜 · 鼠标直控" : "First to 7 Goals",
      done,
      rank: !done ? "" : win ? "WIN" : this.goals[0] === this.goals[1] ? "TIE" : "GG",
      verdictText: win ? (zh ? "冰球大师完胜！" : "Air Hockey Champion!") : (zh ? "红方赢得气垫球对决" : "Rival won the match."),
      finalLeftLabel: zh ? "你的进球" : "Your Goals",
      finalLeftValue: `${this.goals[0]}`,
      finalRightLabel: zh ? "对手进球" : "Rival Goals",
      finalRightValue: `${this.goals[1]}`,
      baselineScore: (this.goals[0] - this.goals[1]) * 10,
    };
  }

  isDone(): boolean { return this.stepCount >= this.maxSteps || Math.max(this.goals[0], this.goals[1]) >= 7; }
  consumeRumble(): [number, number] { const r = this.rumble; this.rumble = [0, 0]; return r; }
  setVisible(v: boolean): void { this.root.visible = v; }
  destroy(): void { this.vfx.clear(); this.root.removeChildren(); }
}

// ============================================================================
// 2. tether_climbers_v2 (Co-op Spring-Rope Wall Climbers)
// ============================================================================
class TetherClimbersGame implements ArcadeGameModule {
  id = "tether_climbers_v2";
  family = "physics" as const;
  dimension = "2D" as const;
  isPvp = false;
  stepMs = 40;
  boardWidth = 720;
  boardHeight = 580;

  titleZh = "绳索攀岩 · 弹性双人登顶";
  titleEn = "Tether Climbers · Rope Ascent";
  descZh = "两名攀岩者被一根弹性安全绳拴在一起！轮流抓稳岩点、摆荡甩飞队友，协作冲上 45 米绝壁峰顶！";
  descEn = "Linked by an elastic safety rope! Anchor on holds, swing and boost your partner upward to reach the summit!";
  missionZh = "玩法：A/D左右摆荡，按住【W】向上伸手并拉近岩点，按住【空格/左键】抓稳岩点，按【Shift/右键】蹬壁起跳！一人抓稳时另一人可安全向上冲刺！";
  missionEn = "Hold [Space/Click] to grip rock holds, hold [W] to pull up & reach higher, press [Shift/R-Click] to jump off holds! Climb together to the summit!";
  controlsZh = '<span><kbd>A/D</kbd> 左右摆荡</span><span><kbd>W</kbd> 拉升/上探</span><span><kbd>Space</kbd>/<kbd>🎮A</kbd> 抓岩点</span><span><kbd>Shift</kbd>/<kbd>右键</kbd>/<kbd>🎮RB</kbd> 蹬跳</span>';
  controlsEn = '<span><kbd>A/D</kbd> Swing</span><span><kbd>W</kbd> Pull/Reach</span><span><kbd>Space</kbd>/<kbd>🎮A</kbd> Grip</span><span><kbd>Shift</kbd>/<kbd>R-Click</kbd> Leap</span>';

  private readonly CL_W = 20;
  private readonly SUMMIT = 47;
  private root!: Container;
  private gfx = new Graphics();
  private vfx = new VfxManager();
  private climberSpr: Sprite[] = [];
  private badges: CalloutBadge[] = [];

  private holds: Array<[number, number]> = [];
  private pos = [[7.5, 0.4], [10.5, 0.4]];
  private vel = [[0, 0], [0, 0]];
  private grip = [-1, -1];
  private gcd = [0, 0];
  private bestH = 0;
  private summit = false;
  private score = 0;
  private stepCount = 0;
  private maxSteps = 1200;
  private rumble: [number, number] = [0, 0];

  init(ctx: GameInitContext): void {
    this.root = ctx.root;
    const bg = ctx.atlas.makeBackdrop("bg_alpine_cliff", this.boardWidth, this.boardHeight, 0.96);
    if (bg) this.root.addChild(bg);
    this.root.addChild(this.gfx, this.vfx.container);
    this.climberSpr = [new Sprite(ctx.atlas.tex("hero_climber_p1")), new Sprite(ctx.atlas.tex("hero_climber_p2"))];
    for (const c of this.climberSpr) { c.anchor.set(0.5); c.width = 52; c.height = 52; this.root.addChild(c); }
    this.badges = [
      new CalloutBadge("1P 攀岩手", CYAN, 0xecfeff, 11, true),
      new CalloutBadge("AI 队友", ROSE, 0xffe4e6, 11, true),
    ];
    for (const b of this.badges) this.root.addChild(b.view);
    this.restart();
  }

  restart(): void {
    this.holds = [];
    let x0 = 6.0, x1 = 14.0;
    for (let lv = 0; lv < 15; lv++) {
      x0 = Math.max(2.5, Math.min(10.5, x0 + (Math.random() - 0.5) * 4.2));
      x1 = Math.max(9.5, Math.min(17.5, x1 + (Math.random() - 0.5) * 4.2));
      const y = 2.6 + lv * 3.0;
      this.holds.push([x0, y], [x1, y]);
    }
    this.pos = [[7.5, 0.4], [10.5, 0.4]];
    this.vel = [[0, 0], [0, 0]];
    this.grip = [-1, -1];
    this.gcd = [0, 0];
    this.bestH = 0;
    this.summit = false;
    this.score = 0;
    this.stepCount = 0;
    this.vfx.clear();
  }

  step(p0: PlayerInput, p1: PlayerInput): void {
    if (this.isDone()) return;
    const inputs = [p0, p1];
    for (let i = 0; i < 2; i++) {
      const inp = inputs[i];
      const up = inp.moveY < -0.3;
      const gripBtn = inp.primary || inp.moveY < -0.5;
      const jumpBtn = inp.dashPressed || inp.secondaryPressed || (inp.dash && this.grip[i] >= 0);
      this.gcd[i] = Math.max(0, this.gcd[i] - 1);
      const onG = this.pos[i][1] <= 0.45;

      if (this.grip[i] >= 0) {
        if (!gripBtn) { this.grip[i] = -1; this.gcd[i] = 3; }
        else if (jumpBtn) {
          this.grip[i] = -1; this.gcd[i] = 8;
          this.vel[i][1] = Math.max(this.vel[i][1], 0) + 9.8;
          this.vel[i][0] += inp.moveX * 3.5;
          sfx.switchFlip();
        }
      } else {
        if (jumpBtn && onG) { this.vel[i][1] = 9.5; sfx.switchFlip(); }
        if (gripBtn && this.gcd[i] === 0) {
          const reach = up ? 2.8 : 2.0;
          let bestIdx = -1, bestScore = 1e9;
          for (let h = 0; h < this.holds.length; h++) {
            const d = Math.hypot(this.holds[h][0] - this.pos[i][0], this.holds[h][1] - this.pos[i][1]);
            if (d <= reach) {
              const sc = up ? -this.holds[h][1] : d;
              if (sc < bestScore) { bestScore = sc; bestIdx = h; }
            }
          }
          if (bestIdx >= 0) {
            this.grip[i] = bestIdx;
            this.vel[i][0] *= 0.5; this.vel[i][1] *= 0.5;
            this.rumble[i] = 0.25; sfx.pickup();
          }
        }
      }
    }

    // Physics substeps with elastic safety rope (L0=3.0, Lmax=5.5)
    const sdt = DT * 0.5;
    for (let s = 0; s < 2; s++) {
      const dx = this.pos[1][0] - this.pos[0][0], dy = this.pos[1][1] - this.pos[0][1];
      const L = Math.hypot(dx, dy) || 0.01;
      const nx = dx / L, ny = dy / L;
      const fs = L > 3.0 ? Math.max(0, 55 * (L - 3.0)) : 0;
      for (let i = 0; i < 2; i++) {
        const inp = inputs[i];
        const gr = this.grip[i] >= 0;
        const onG = this.pos[i][1] <= 0.45;
        let ax = (gr ? 16 : onG ? 32 : 12) * inp.moveX + (i === 0 ? fs * nx : -fs * nx);
        let ay = -22 + (i === 0 ? fs * ny : -fs * ny);
        if (gr) {
          const hp = this.holds[this.grip[i]];
          const rx = this.pos[i][0] - hp[0], ry = this.pos[i][1] - hp[1];
          const d = Math.hypot(rx, ry) || 0.01;
          const des = inp.moveY < -0.3 ? 0.5 : 1.25;
          ax += -40 * (d - des) * (rx / d) - 5 * this.vel[i][0];
          ay += -40 * (d - des) * (ry / d) - 5 * this.vel[i][1];
        }
        this.vel[i][0] = Math.max(-16, Math.min(16, this.vel[i][0] * (1 - (gr ? 0.7 : 0.15) * sdt) + ax * sdt));
        this.vel[i][1] = Math.max(-16, Math.min(16, this.vel[i][1] * (1 - (gr ? 0.7 : 0.15) * sdt) + ay * sdt));
        this.pos[i][0] = Math.max(0.4, Math.min(this.CL_W - 0.4, this.pos[i][0] + this.vel[i][0] * sdt));
        this.pos[i][1] = Math.max(0.4, this.pos[i][1] + this.vel[i][1] * sdt);
        if (this.pos[i][1] <= 0.4 && this.vel[i][1] < 0) this.vel[i][1] = 0;
      }
      // Hard rope cap
      const dx2 = this.pos[1][0] - this.pos[0][0], dy2 = this.pos[1][1] - this.pos[0][1];
      const L2 = Math.hypot(dx2, dy2) || 0.01;
      if (L2 > 5.5) {
        const corr = (L2 - 5.5) * 0.5;
        this.pos[0][0] += (dx2 / L2) * corr; this.pos[0][1] += (dy2 / L2) * corr;
        this.pos[1][0] -= (dx2 / L2) * corr; this.pos[1][1] -= (dy2 / L2) * corr;
      }
    }

    const meanH = (this.pos[0][1] + this.pos[1][1]) * 0.5 - 0.4;
    if (meanH > this.bestH) this.bestH = meanH;
    if (Math.max(this.pos[0][1], this.pos[1][1]) >= this.SUMMIT && !this.summit) {
      this.summit = true;
      this.score = Math.round(this.bestH * 10) + 250;
      this.rumble = [0.8, 0.8]; sfx.deliver(3);
    } else {
      this.score = Math.max(this.score, Math.round(this.bestH * 10));
    }
    this.stepCount += 1;
  }

  aiInput(idx: 0 | 1): PlayerInput {
    const inp = emptyInput();
    const me = this.pos[idx], pa = this.pos[1 - idx];
    const gh = this.grip[idx];
    const refY = gh >= 0 ? this.holds[gh][1] : me[1];
    let bestH = [10, this.SUMMIT], bestC = 1e9;
    for (const h of this.holds) {
      const dy = h[1] - refY;
      if (dy > 0.8 && dy < 5.5 && Math.abs(h[0] - pa[0]) < 5.2) {
        const c = dy + 0.85 * Math.abs(h[0] - me[0]);
        if (c < bestC) { bestC = c; bestH = h; }
      }
    }
    const dx = bestH[0] - me[0];
    inp.primary = true;
    if (gh >= 0) {
      const pulled = me[1] > this.holds[gh][1] - 1.35;
      const wait = me[1] - pa[1] > 3.2 && Math.hypot(pa[0] - me[0], pa[1] - me[1]) > 4.0;
      if (!wait && pulled) {
        inp.dash = true; inp.dashPressed = true;
        inp.moveX = Math.abs(dx) > 1.0 ? Math.sign(dx) : 0;
        inp.moveY = -1;
      } else if (!wait) {
        inp.moveY = -1;
      }
    } else {
      inp.moveX = Math.abs(dx) > 0.35 ? Math.sign(dx) : 0;
      inp.moveY = -1;
      if (me[1] <= 0.45 && this.gcd[idx] === 0) { inp.dash = true; inp.dashPressed = true; }
    }
    return inp;
  }

  render(_alpha: number, dtSec: number, rctx: RenderContext): void {
    const g = this.gfx;
    g.clear();
    const sh = this.vfx.update(dtSec);
    this.root.position.set(sh.shakeX, sh.shakeY);

    const camY = Math.max(7.5, Math.min(this.SUMMIT - 3, (this.pos[0][1] + this.pos[1][1]) * 0.5 + 2.5));
    const S = 34;
    const tx = (x: number) => 20 + x * S;
    const ty = (y: number) => this.boardHeight * 0.5 - (y - camY) * S;

    g.roundRect(0, 0, this.boardWidth, this.boardHeight, 12).stroke({ color: 0xf59e0b, width: 3, alpha: 0.4 });
    // Summit banner line
    const sy = ty(this.SUMMIT);
    if (sy > -40 && sy < this.boardHeight + 40) {
      g.rect(0, sy - 6, this.boardWidth, 12).fill(GOLD);
    }
    // Ground floor
    const gy = ty(0);
    if (gy < this.boardHeight + 40) g.rect(0, gy, this.boardWidth, 80).fill(0x334155);

    // Rock holds
    for (const [hx, hy] of this.holds) {
      const py = ty(hy);
      if (py < -20 || py > this.boardHeight + 20) continue;
      g.roundRect(tx(hx) - 16, py - 8, 32, 16, 6).fill(0x64748b).stroke({ color: 0xfde68a, width: 2 });
    }
    // Elastic rope curve
    const p0x = tx(this.pos[0][0]), p0y = ty(this.pos[0][1]);
    const p1x = tx(this.pos[1][0]), p1y = ty(this.pos[1][1]);
    const taut = Math.hypot(this.pos[1][0] - this.pos[0][0], this.pos[1][1] - this.pos[0][1]) > 4.2;
    g.moveTo(p0x, p0y).lineTo(p1x, p1y).stroke({ color: taut ? GOLD : 0xe2e8f0, width: 5, cap: "round" });

    for (let i = 0; i < 2; i++) {
      const px = tx(this.pos[i][0]), py = ty(this.pos[i][1]);
      const col = i === 0 ? CYAN : ROSE;
      if (this.grip[i] >= 0) {
        const hp = this.holds[this.grip[i]];
        g.moveTo(px, py).lineTo(tx(hp[0]), ty(hp[1])).stroke({ color: col, width: 4 });
      }
      this.climberSpr[i].position.set(px, py);
      this.badges[i].setStyle(who(i as 0 | 1, rctx.mode, false, rctx.lang), col, 0xf8fafc);
      this.badges[i].view.position.set(px, py - 34);
    }
  }

  hud(lang: Lang): GameHud {
    const zh = lang === "zh";
    const done = this.isDone();
    const rank = this.summit ? "S" : this.bestH >= 28 ? "A" : this.bestH >= 14 ? "B" : "C";
    return {
      m1Label: zh ? "攀登得分" : "CLIMB SCORE",
      m1Value: `${this.score}`,
      m1Color: "gold",
      m2Label: zh ? "最高海拔" : "HEIGHT",
      m2Value: `${this.bestH.toFixed(1)}m / ${this.SUMMIT}m`,
      m2Color: "emerald",
      m3Label: zh ? "抓点状态" : "GRIP",
      m3Value: `${this.grip[0] >= 0 ? "✊" : "💨"} / ${this.grip[1] >= 0 ? "✊" : "💨"}`,
      m3Color: "cyan",
      secondsLeft: Math.max(0, Math.ceil(((this.maxSteps - this.stepCount) * this.stepMs) / 1000)),
      statusTag: this.summit ? (zh ? "🏔️ 成功登顶！" : "🏔️ SUMMIT REACHED!") : (zh ? "轮流锚定 · 绳索摆荡" : "Anchor & Swing Up"),
      done,
      rank,
      verdictText: this.summit ? (zh ? "成功登顶 47 米绝壁！" : "Summit conquered!") : (zh ? `最高攀升 ${this.bestH.toFixed(1)} 米！` : `Climbed to ${this.bestH.toFixed(1)}m!`),
      finalLeftLabel: zh ? "总得分" : "Score",
      finalLeftValue: `${this.score}`,
      finalRightLabel: zh ? "最高海拔" : "Max Height",
      finalRightValue: `${this.bestH.toFixed(1)}m`,
      baselineScore: this.bestH,
    };
  }

  isDone(): boolean { return this.summit || this.stepCount >= this.maxSteps; }
  consumeRumble(): [number, number] { const r = this.rumble; this.rumble = [0, 0]; return r; }
  setVisible(v: boolean): void { this.root.visible = v; }
  destroy(): void { this.vfx.clear(); this.root.removeChildren(); }
}

// ============================================================================
// 3. pinball_coop_v2 (Co-op Dual-Flipper Pinball Table)
// ============================================================================
class PinballCoopGame implements ArcadeGameModule {
  id = "pinball_coop_v2";
  family = "physics" as const;
  dimension = "2D" as const;
  isPvp = false;
  stepMs = 40;
  boardWidth = 520;
  boardHeight = 760;

  titleZh = "合作弹珠台 · 左右挡板连击";
  titleEn = "Pinball Co-op · Dual Flippers";
  descZh = "经典霓虹街机弹珠台！1P控左挡板+磁力救球器，2P控右挡板+发球拉杆，合力狂撞碰珠打满连击倍率！";
  descEn = "2P Co-op Pinball! P1 operates Left Flippers + Magnet Saver; P2 operates Right Flippers + Plunger! Rack up bumper combos!";
  missionZh = "玩法：1P按住【空格/左键/A】弹起左侧双挡板击球，危急时刻按【Q/右键】开启底部磁力救球器！与掌控右挡板的 AI 队友接力保球刷高分！";
  missionEn = "Hold [Space/Click/A] to fire Left Flippers, press [Q/R-Click] to trigger the bottom Magnet Ball Saver! Partner handles Right Flippers!";
  controlsZh = '<span><kbd>Space</kbd>/<kbd>左键</kbd>/<kbd>A</kbd>/<kbd>🎮LT</kbd> 左挡板</span><span><kbd>Q</kbd>/<kbd>右键</kbd>/<kbd>🎮X</kbd> 磁力救球</span><span>2P: <kbd>→</kbd>/<kbd>Enter</kbd>/<kbd>🎮RT</kbd> 右挡板</span>';
  controlsEn = '<span><kbd>Space</kbd>/<kbd>Click</kbd>/<kbd>🎮LT</kbd> Left Flippers</span><span><kbd>Q</kbd>/<kbd>R-Click</kbd> Magnet Saver</span><span>2P: <kbd>Right</kbd>/<kbd>Enter</kbd> Right Flippers</span>';

  private readonly bumpers = [[150, 290], [330, 290], [240, 385]];
  private readonly targets = [[130, 190], [200, 190], [270, 190], [340, 190]];
  private readonly flips: Array<[number, number, number, number, number, number]> = [
    [150, 690, 82, 0.50, -0.42, 0],
    [330, 690, 82, Math.PI - 0.50, Math.PI + 0.42, 1],
    [22, 440, 60, 0.45, -0.50, 0],
    [458, 440, 60, Math.PI - 0.45, Math.PI + 0.50, 1],
  ];

  private root!: Container;
  private gfx = new Graphics();
  private vfx = new VfxManager();
  private bumpSpr: Sprite[] = [];
  private ballSpr!: Sprite;
  private ballPos = [490, 725];
  private ballVel = [0, 0];
  private waiting = true;
  private waitT = 0;
  private flipAng = [0.5, Math.PI - 0.5, 0.45, Math.PI - 0.45];
  private targetsUp = [true, true, true, true];
  private combo = 0;
  private comboT = 0;
  private score = 0;
  private ballsLeft = 3;
  private magnetT = 0;
  private magnetCd = 0;
  private stepCount = 0;
  private maxSteps = 1500;
  private rumble: [number, number] = [0, 0];

  init(ctx: GameInitContext): void {
    this.root = ctx.root;
    const bg = ctx.atlas.makeBackdrop("bg_pinball", this.boardWidth, this.boardHeight, 0.96);
    if (bg) this.root.addChild(bg);
    this.root.addChild(this.gfx, this.vfx.container);
    for (const [bx, by] of this.bumpers) {
      const sp = new Sprite(ctx.atlas.tex("pinball_bumper"));
      sp.anchor.set(0.5); sp.width = 62; sp.height = 62;
      sp.position.set(bx, by);
      this.root.addChild(sp);
      this.bumpSpr.push(sp);
    }
    this.ballSpr = new Sprite(ctx.atlas.tex("pinball_chrome_ball"));
    this.ballSpr.anchor.set(0.5); this.ballSpr.width = 28; this.ballSpr.height = 28;
    this.root.addChild(this.ballSpr);
    const bL = new CalloutBadge("1P 左挡板", CYAN, 0xecfeff, 11, false);
    bL.view.position.set(110, 738);
    const bR = new CalloutBadge("2P/AI 右挡板", ROSE, 0xffe4e6, 11, false);
    bR.view.position.set(370, 738);
    this.root.addChild(bL.view, bR.view);
    this.restart();
  }

  restart(): void {
    this.ballPos = [490, 725];
    this.ballVel = [0, 0];
    this.waiting = true;
    this.waitT = 0;
    this.flipAng = this.flips.map((f) => f[3]);
    this.targetsUp = [true, true, true, true];
    this.combo = 0;
    this.comboT = 0;
    this.score = 0;
    this.ballsLeft = 3;
    this.magnetT = 0;
    this.magnetCd = 0;
    this.stepCount = 0;
    this.vfx.clear();
  }

  step(p0: PlayerInput, p1: PlayerInput): void {
    if (this.isDone()) return;
    const cmd = [p0.primary || p0.moveX < -0.3, p1.primary || p1.moveX > 0.3];
    this.magnetCd = Math.max(0, this.magnetCd - 1);
    this.magnetT = Math.max(0, this.magnetT - 1);
    if ((p0.secondary || p0.skill) && this.magnetCd === 0 && this.magnetT === 0) {
      this.magnetT = 35; this.magnetCd = 180; sfx.laser();
    }
    if (this.waiting) {
      this.waitT += 1;
      if (p1.secondary || p0.primaryPressed || this.waitT >= 22) {
        this.waiting = false;
        this.ballVel = [(Math.random() - 0.5) * 40 - 40, -1180];
        sfx.switchFlip();
      }
    }

    const sub = 5, sdt = DT / sub;
    for (let s = 0; s < sub; s++) {
      const omegas = [0, 0, 0, 0];
      for (let f = 0; f < 4; f++) {
        const fl = this.flips[f];
        const tgt = cmd[fl[5]] ? fl[4] : fl[3];
        const diff = Math.max(-15 * sdt, Math.min(15 * sdt, tgt - this.flipAng[f]));
        this.flipAng[f] += diff;
        omegas[f] = diff / sdt;
      }
      if (this.waiting) continue;

      this.ballVel[1] += 900 * sdt;
      this.ballVel[0] *= 1 - 0.05 * sdt;
      this.ballVel[1] *= 1 - 0.05 * sdt;
      const spd = Math.hypot(this.ballVel[0], this.ballVel[1]);
      if (spd > 1200) { this.ballVel[0] *= 1200 / spd; this.ballVel[1] *= 1200 / spd; }
      this.ballPos[0] += this.ballVel[0] * sdt;
      this.ballPos[1] += this.ballVel[1] * sdt;

      // Magnet rescue
      if (this.magnetT > 0 && this.ballPos[1] > 730 && this.ballPos[0] < 470) {
        this.ballPos[1] = 720; this.ballVel = [(240 - this.ballPos[0]) * 0.4, -950];
        this.magnetT = 0; sfx.pickup();
        this.vfx.popup(240, 690, "🧲 MAGNET SAVE!", CYAN, 17);
      }

      // Outer walls & top chamfers & guides
      if (this.ballPos[0] < 20) { this.ballPos[0] = 20; this.ballVel[0] = Math.abs(this.ballVel[0]) * 0.7; }
      if (this.ballPos[0] > 500) { this.ballPos[0] = 500; this.ballVel[0] = -Math.abs(this.ballVel[0]) * 0.7; }
      if (this.ballPos[1] < 20) { this.ballPos[1] = 20; this.ballVel[1] = Math.abs(this.ballVel[1]) * 0.7; }
      // Top-right curve pushes launched ball into playfield
      if (this.ballPos[0] + this.ballPos[1] < 160) {
        const inv = 1 / Math.SQRT2;
        const vn = this.ballVel[0] * inv + this.ballVel[1] * inv;
        if (vn < 0) { this.ballVel[0] -= 1.6 * vn * inv; this.ballVel[1] -= 1.6 * vn * inv; }
      }
      if ((520 - this.ballPos[0]) + this.ballPos[1] < 160) {
        const nx = -1 / Math.SQRT2, ny = 1 / Math.SQRT2;
        const vn = this.ballVel[0] * nx + this.ballVel[1] * ny;
        if (vn < 0) { this.ballVel[0] -= 1.6 * vn * nx; this.ballVel[1] -= 1.6 * vn * ny; }
      }

      // Bumpers
      for (const [bx, by] of this.bumpers) {
        const dx = this.ballPos[0] - bx, dy = this.ballPos[1] - by, d = Math.hypot(dx, dy) || 0.01;
        if (d < 36) {
          const nx = dx / d, ny = dy / d;
          this.ballPos[0] = bx + nx * 37; this.ballPos[1] = by + ny * 37;
          this.ballVel[0] = nx * 560; this.ballVel[1] = ny * 560;
          this.combo += 1; this.comboT = 60;
          const pts = (1 + Math.min(4, Math.floor(this.combo / 2))) * 100;
          this.score += pts; this.rumble = [0.35, 0.35]; sfx.pickup();
          this.vfx.burst(bx, by, GOLD, 10, 140);
          this.vfx.popup(bx, by - 24, `+${pts}`, GOLD, 14);
        }
      }
      // Drop targets
      for (let t = 0; t < 4; t++) {
        if (!this.targetsUp[t]) continue;
        const [tx, ty] = this.targets[t];
        const dx = this.ballPos[0] - tx, dy = this.ballPos[1] - ty, d = Math.hypot(dx, dy) || 0.01;
        if (d < 22) {
          this.targetsUp[t] = false;
          this.ballVel[1] = Math.abs(this.ballVel[1]) + 220;
          this.score += 250; sfx.deliver(1);
          this.vfx.burst(tx, ty, CYAN, 12, 140);
          if (this.targetsUp.every((u) => !u)) {
            this.targetsUp = [true, true, true, true];
            this.score += 1000;
            this.vfx.popup(240, 160, "+1000 BANK CLEAR!", GOLD, 18);
          }
        }
      }
      // Flippers capsule collisions
      for (let f = 0; f < 4; f++) {
        const fl = this.flips[f];
        const ax = fl[0], ay = fl[1];
        const bx = ax + fl[2] * Math.cos(this.flipAng[f]), by = ay + fl[2] * Math.sin(this.flipAng[f]);
        const abx = bx - ax, aby = by - ay, denom = abx * abx + aby * aby;
        const t = Math.max(0, Math.min(1, ((this.ballPos[0] - ax) * abx + (this.ballPos[1] - ay) * aby) / denom));
        const qx = ax + t * abx, qy = ay + t * aby;
        const dx = this.ballPos[0] - qx, dy = this.ballPos[1] - qy, d = Math.hypot(dx, dy) || 0.01;
        if (d < 17) {
          const nx = dx / d, ny = dy / d;
          this.ballPos[0] = qx + nx * 18; this.ballPos[1] = qy + ny * 18;
          const vsx = -omegas[f] * (qy - ay), vsy = omegas[f] * (qx - ax);
          const rvx = this.ballVel[0] - vsx, rvy = this.ballVel[1] - vsy;
          const vn = rvx * nx + rvy * ny;
          if (vn < 0) {
            this.ballVel[0] -= 1.45 * vn * nx;
            this.ballVel[1] -= 1.45 * vn * ny;
            if (Math.abs(omegas[f]) > 1) {
              this.ballVel[1] -= 260;
              this.rumble[fl[5]] = 0.45;
              sfx.switchFlip();
            }
          }
        }
      }
    }

    this.comboT = Math.max(0, this.comboT - 1);
    if (this.comboT === 0) this.combo = 0;

    if (!this.waiting && this.ballPos[1] > 790) {
      this.ballsLeft -= 1;
      this.ballPos = [490, 725]; this.ballVel = [0, 0]; this.waiting = true; this.waitT = 0;
      this.combo = 0;
      sfx.explosion();
    }
    this.stepCount += 1;
  }

  aiInput(idx: 0 | 1): PlayerInput {
    const inp = emptyInput();
    if (this.waiting && idx === 1) { inp.secondary = true; return inp; }
    for (let f = 0; f < 4; f++) {
      const fl = this.flips[f];
      if (fl[5] !== idx) continue;
      const ax = fl[0], ay = fl[1];
      const bx = ax + fl[2] * Math.cos(fl[3]), by = ay + fl[2] * Math.sin(fl[3]);
      const d = Math.hypot(this.ballPos[0] - (ax + bx) * 0.5, this.ballPos[1] - (ay + by) * 0.5);
      if (d < 64 && this.ballVel[1] > -120 && this.stepCount % 3 !== 0) {
        inp.primary = true;
      }
    }
    if (idx === 0 && this.ballPos[1] > 690 && this.ballVel[1] > 0 && this.ballPos[0] < 470 && this.magnetCd === 0) {
      inp.secondary = true;
    }
    return inp;
  }

  render(_alpha: number, dtSec: number): void {
    const g = this.gfx;
    g.clear();
    const sh = this.vfx.update(dtSec);
    this.root.position.set(sh.shakeX, sh.shakeY);

    g.roundRect(4, 4, 512, 752, 22).stroke({ color: 0x38bdf8, width: 4.5 });
    // Plunger lane divider & guide walls
    g.moveTo(470, 170).lineTo(470, 735).lineTo(510, 735).stroke({ color: 0x64748b, width: 5 });
    g.moveTo(40, 600).lineTo(150, 690).stroke({ color: CYAN, width: 6 });
    g.moveTo(440, 600).lineTo(330, 690).stroke({ color: ROSE, width: 6 });
    // Magnet saver barrier
    if (this.magnetT > 0) {
      g.moveTo(150, 735).lineTo(330, 735).stroke({ color: CYAN, width: 8, alpha: 0.92 });
    }
    // Targets
    for (let t = 0; t < 4; t++) {
      const [tx, ty] = this.targets[t];
      g.roundRect(tx - 16, ty - 8, 32, 16, 4).fill(this.targetsUp[t] ? EMERALD : 0x1e293b).stroke({ color: 0xffffff, width: 1.5 });
    }
    // Flippers with outer neon halo
    for (let f = 0; f < 4; f++) {
      const fl = this.flips[f];
      const ex = fl[0] + fl[2] * Math.cos(this.flipAng[f]);
      const ey = fl[1] + fl[2] * Math.sin(this.flipAng[f]);
      g.moveTo(fl[0], fl[1]).lineTo(ex, ey).stroke({ color: fl[5] === 0 ? CYAN : ROSE, width: 18, alpha: 0.28, cap: "round" });
      g.moveTo(fl[0], fl[1]).lineTo(ex, ey).stroke({ color: fl[5] === 0 ? CYAN : ROSE, width: 13, cap: "round" });
      g.circle(fl[0], fl[1], 8).fill(0xffffff);
    }
    // Studio Chrome Pinball
    this.ballSpr.position.set(this.ballPos[0], this.ballPos[1]);
  }

  hud(lang: Lang): GameHud {
    const zh = lang === "zh";
    const done = this.isDone();
    const rank = this.score >= 8000 ? "S" : this.score >= 4500 ? "A" : this.score >= 2000 ? "B" : "C";
    return {
      m1Label: zh ? "弹珠总分" : "PINBALL SCORE",
      m1Value: `${this.score}`,
      m1Color: "gold",
      m2Label: zh ? "连击倍率" : "COMBO",
      m2Value: `x${1 + Math.min(4, Math.floor(this.combo / 2))}`,
      m2Color: "cyan",
      m3Label: zh ? "剩余弹珠" : "BALLS",
      m3Value: `${"⚪".repeat(Math.max(0, this.ballsLeft)) || "0"}`,
      m3Color: "emerald",
      secondsLeft: Math.max(0, Math.ceil(((this.maxSteps - this.stepCount) * this.stepMs) / 1000)),
      statusTag: this.magnetT > 0 ? (zh ? "🧲 磁力救球器已启动!" : "🧲 MAGNET ACTIVE!") : (zh ? "左右配合 · 撞满连击" : "Dual Flipper Co-op"),
      done,
      rank,
      verdictText: zh ? `弹珠台总得分 ${this.score}！` : `Final Pinball Score: ${this.score}!`,
      finalLeftLabel: zh ? "总得分" : "Score",
      finalLeftValue: `${this.score}`,
      finalRightLabel: zh ? "最高连击" : "Multiplier",
      finalRightValue: `x${1 + Math.min(4, Math.floor(this.combo / 2))}`,
      baselineScore: this.score * 0.01,
    };
  }

  isDone(): boolean { return this.ballsLeft <= 0 || this.stepCount >= this.maxSteps; }
  consumeRumble(): [number, number] { const r = this.rumble; this.rumble = [0, 0]; return r; }
  setVisible(v: boolean): void { this.root.visible = v; }
  destroy(): void { this.vfx.clear(); this.root.removeChildren(); }
}

export const GAMES: ArcadeGameModule[] = [
  new NeonAirHockeyGame(),
  new TetherClimbersGame(),
  new PinballCoopGame(),
];
