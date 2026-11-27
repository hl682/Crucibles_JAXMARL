/**
 * Batch 1 Web Pack — 4 Remastered 2.5D Arcade Games (PixiJS v8 + Blender Sprites):
 * - washwater_bistro_v2 (Co-op Kitchen + Dishwashing)
 * - twin_lockway_v2 (Co-op Canal Locks)
 * - mist_ctf_v2 (1v1 PvP Fog-of-War CTF)
 * - cavern_rescue_v2 (Co-op O2 Cavern Rescue)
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
  PlayMode,
  RenderContext,
} from "./types";

const CYAN = 0x22d3ee;
const ROSE = 0xfb7185;
const GOLD = 0xfacc15;
const EMERALD = 0x34d399;
const AMBER = 0xf59e0b;

function axisMove(inp: PlayerInput): [number, number] {
  if (Math.abs(inp.moveX) < 0.25 && Math.abs(inp.moveY) < 0.25) return [0, 0];
  return Math.abs(inp.moveX) >= Math.abs(inp.moveY)
    ? [inp.moveX > 0 ? 1 : -1, 0]
    : [0, inp.moveY > 0 ? 1 : -1];
}

function coopRank(score: number, s: number, a: number, b: number): string {
  return score >= s ? "S" : score >= a ? "A" : score >= b ? "B" : "C";
}

function whoTag(idx: 0 | 1, mode: PlayMode, isPvp: boolean, lang: Lang): string {
  const zh = lang === "zh";
  if (mode === "ai_duo") return idx === 0 ? "AI-1" : "AI-2";
  if (idx === 0) return zh ? "1P 你" : "1P YOU";
  if (mode === "coop_2p") return "2P";
  return isPvp ? (zh ? "AI 对手" : "AI RIVAL") : (zh ? "AI 队友" : "AI PARTNER");
}

// ============================================================================
// 1. washwater_bistro_v2
// ============================================================================
class WashwaterBistroGame implements ArcadeGameModule {
  id = "washwater_bistro_v2";
  family = "remaster" as const;
  dimension = "2.5D" as const;
  isPvp = false;
  stepMs = 155;
  boardWidth = 760;
  boardHeight = 560;

  titleZh = "活水餐馆 · 备菜洗盘";
  titleEn = "Washwater Bistro · Cook & Wash";
  descZh = "切菜→煮汤→拿净盘盛汤→出餐！脏盘子堆在水槽，不洗盘就会断档！";
  descEn = "Chop veggies, simmer soup, scoop onto clean plates, serve, and wash dirty plates at the sink!";
  missionZh = "玩法：1) 左上拿菜→左下切菜→中上入锅煮汤；2) 右上拿净盘→去锅盛汤→右下出餐(+20)；3) 脏盘堆在中下【水槽】，按【空格】洗回净盘！";
  missionEn = "1) Grab veg top-left → Chop bottom-left → Boil top-center pot; 2) Grab clean plate top-right → Scoop → Serve bottom-right (+20); 3) Wash dirty plates at bottom-center Sink!";
  controlsZh = '<span><kbd>WASD</kbd>/<kbd>🎮左摇杆</kbd> 移动</span><span><kbd>Space</kbd>/<kbd>E</kbd>/<kbd>🎮A</kbd> 切·煮·盛·洗</span><span>2P: <kbd>↑↓←→</kbd>+<kbd>Enter</kbd></span>';
  controlsEn = '<span><kbd>WASD</kbd>/<kbd>🎮L-Stick</kbd> Move</span><span><kbd>Space</kbd>/<kbd>🎮A</kbd> Interact</span><span>2P: <kbd>Arrows</kbd>+<kbd>Enter</kbd></span>';

  private root!: Container;
  private gfx = new Graphics();
  private spriteLayer = new Container();
  private heroSpr: Sprite[] = [];
  private vfx = new VfxManager();
  private badges: CalloutBadge[] = [];
  private stationBadges: CalloutBadge[] = [];
  private countTxt!: Text;

  private pos = [[2, 3], [6, 3]];
  private prevPos = [[2, 3], [6, 3]];
  private held = [0, 0]; // 0 none, 1 raw, 2 chop, 3 cleanPlate, 4 soupDish
  private potState = 0; // 0 empty, 1 cooking, 2 ready
  private potTimer = 0;
  private cleanPlates = 3;
  private dirtyPlates = 1;
  private served = 0;
  private washed = 0;
  private score = 0;
  private stepCount = 0;
  private maxSteps = 360;
  private rumble: [number, number] = [0, 0];

  private readonly S = {
    crate: [1, 1],
    chop: [1, 5],
    pot: [4, 1],
    rack: [7, 1],
    serve: [7, 5],
    sink: [4, 5],
  };

  init(ctx: GameInitContext): void {
    this.root = ctx.root;
    const bg = ctx.atlas.makeBackdrop("bg_bistro", this.boardWidth, this.boardHeight, 0.96);
    if (bg) this.root.addChild(bg);
    this.root.addChild(this.gfx, this.spriteLayer, this.vfx.container);
    this.heroSpr = [
      new Sprite(ctx.atlas.tex("hero_chef_p1")),
      new Sprite(ctx.atlas.tex("hero_chef_p2")),
    ];
    for (const h of this.heroSpr) {
      h.anchor.set(0.5, 0.62);
      h.width = 62;
      h.height = 62;
      this.spriteLayer.addChild(h);
    }
    this.badges = [
      new CalloutBadge("1P 你", CYAN, 0xecfeff, 11, true),
      new CalloutBadge("AI 队友", ROSE, 0xffe4e6, 11, true),
    ];
    for (const b of this.badges) this.root.addChild(b.view);

    const stSpecs: Array<[number, number, string, number, string]> = [
      [1, 1, "🥬 菜箱", EMERALD, "loot_crate"],
      [1, 5, "🔪 切菜板", AMBER, "chop_board"],
      [4, 1, "🍲 汤锅", GOLD, "pot_stove"],
      [7, 1, "🍽️ 净盘架", CYAN, "tray_buffer"],
      [7, 5, "🛎️ 出餐口", EMERALD, "delivery_chute"],
      [4, 5, "🧼 洗碗池", 0x38bdf8, "emp_pad"],
    ];
    this.stationBadges = [];
    for (const [gx, gy, lbl, col, sprKey] of stSpecs) {
      const sp = new Sprite(ctx.atlas.tex(sprKey));
      sp.anchor.set(0.5);
      sp.width = 56;
      sp.height = 56;
      sp.position.set(this.cx(gx), this.cy(gy));
      this.spriteLayer.addChild(sp);
      const b = new CalloutBadge(lbl, col, 0xf8fafc, 10.5, false);
      b.view.position.set(this.cx(gx), this.cy(gy) - 34);
      this.root.addChild(b.view);
      this.stationBadges.push(b);
    }
    this.countTxt = new Text({
      text: "",
      style: { fontFamily: "'JetBrains Mono', sans-serif", fontSize: 13, fontWeight: "800", fill: 0xf8fafc },
    });
    this.countTxt.anchor.set(0.5);
    this.countTxt.position.set(this.boardWidth * 0.5, 22);
    this.root.addChild(this.countTxt);
    this.restart();
  }

  private cx(gx: number): number { return 64 + gx * 78; }
  private cy(gy: number): number { return 76 + gy * 74; }

  restart(): void {
    this.pos = [[2, 3], [6, 3]];
    this.prevPos = [[2, 3], [6, 3]];
    this.held = [0, 0];
    this.potState = 0;
    this.potTimer = 0;
    this.cleanPlates = 3;
    this.dirtyPlates = 1;
    this.served = 0;
    this.washed = 0;
    this.score = 0;
    this.stepCount = 0;
    this.vfx.clear();
  }

  private near(p: number[], st: number[]): boolean {
    return Math.abs(p[0] - st[0]) + Math.abs(p[1] - st[1]) <= 1;
  }

  step(p0: PlayerInput, p1: PlayerInput): void {
    if (this.isDone()) return;
    this.prevPos = [[...this.pos[0]], [...this.pos[1]]];
    const inputs = [p0, p1];
    const cand = [0, 1].map((i) => {
      const [dx, dy] = axisMove(inputs[i]);
      let nx = Math.max(1, Math.min(7, this.pos[i][0] + dx));
      let ny = Math.max(1, Math.min(5, this.pos[i][1] + dy));
      if (nx === 4 && ny === 3) { nx = this.pos[i][0]; ny = this.pos[i][1]; }
      return [nx, ny];
    });
    if (!(cand[0][0] === cand[1][0] && cand[0][1] === cand[1][1])) {
      this.pos = cand;
    }

    if (this.potState === 1) {
      this.potTimer = Math.max(0, this.potTimer - 1);
      if (this.potTimer === 0) {
        this.potState = 2;
        this.vfx.burst(this.cx(4), this.cy(1), GOLD, 10, 90);
      }
    }

    for (let i = 0; i < 2; i++) {
      if (!inputs[i].primary && !inputs[i].primaryPressed) continue;
      const p = this.pos[i];
      let h = this.held[i];
      if (h === 0 && this.near(p, this.S.crate)) {
        h = 1; sfx.pickup();
      } else if (h === 1 && this.near(p, this.S.chop)) {
        h = 2; this.score += 1.5; sfx.pickup();
        this.vfx.burst(this.cx(1), this.cy(5), EMERALD, 8, 90);
      } else if (h === 2 && this.near(p, this.S.pot) && this.potState === 0) {
        h = 0; this.potState = 1; this.potTimer = 6; this.score += 2.5; sfx.pickup();
      } else if (h === 0 && this.near(p, this.S.rack) && this.cleanPlates > 0) {
        h = 3; this.cleanPlates -= 1; sfx.pickup();
      } else if (h === 3 && this.near(p, this.S.pot) && this.potState === 2) {
        h = 4; this.potState = 0; this.score += 3; sfx.pickup();
        this.vfx.burst(this.cx(4), this.cy(1), AMBER, 12, 110);
      } else if (h === 4 && this.near(p, this.S.serve)) {
        h = 0; this.served += 1; this.dirtyPlates = Math.min(4, this.dirtyPlates + 1);
        this.score += 20; this.rumble[i] = 0.6; sfx.deliver(2);
        this.vfx.burst(this.cx(7), this.cy(5), GOLD, 18, 160);
        this.vfx.popup(this.cx(7), this.cy(5) - 20, "+20 🍲", GOLD, 17);
      } else if (h === 0 && this.near(p, this.S.sink) && this.dirtyPlates > 0 && this.cleanPlates < 4) {
        this.dirtyPlates -= 1; this.cleanPlates += 1; this.washed += 1;
        this.score += 3.5; this.rumble[i] = 0.3; sfx.switchFlip();
        this.vfx.burst(this.cx(4), this.cy(5), CYAN, 10, 110);
        this.vfx.popup(this.cx(4), this.cy(5) - 16, "+3.5 🧼", CYAN, 14);
      }
      this.held[i] = h;
    }
    this.stepCount += 1;
  }

  aiInput(idx: 0 | 1): PlayerInput {
    const inp = emptyInput();
    const me = this.pos[idx];
    const h = this.held[idx];
    let tgt = this.S.crate;
    if (h === 4) tgt = this.S.serve;
    else if (h === 3 || h === 2) tgt = this.S.pot;
    else if (h === 1) tgt = this.S.chop;
    else if (idx === 1 && this.dirtyPlates > 0 && this.cleanPlates < 3) tgt = this.S.sink;
    else if (this.potState >= 1 && this.cleanPlates > 0 && (idx === 1 || this.potState === 2)) tgt = this.S.rack;

    const d = Math.abs(me[0] - tgt[0]) + Math.abs(me[1] - tgt[1]);
    if (d <= 1) {
      if (!(h === 3 && this.potState === 1)) { inp.primary = true; inp.primaryPressed = true; }
      return inp;
    }
    const dx = tgt[0] - me[0], dy = tgt[1] - me[1];
    if (Math.abs(dx) >= Math.abs(dy)) inp.moveX = Math.sign(dx);
    else inp.moveY = Math.sign(dy);
    if (me[0] + inp.moveX === 4 && me[1] + inp.moveY === 3) {
      inp.moveX = 0; inp.moveY = me[1] <= 3 ? -1 : 1;
    }
    return inp;
  }

  render(alpha: number, dtSec: number, rctx: RenderContext): void {
    const g = this.gfx;
    g.clear();
    const sh = this.vfx.update(dtSec);
    this.root.position.set(sh.shakeX, sh.shakeY);

    // Subtle translucent kitchen floor tiles over the RTX 5090 bistro backdrop
    for (let y = 0; y < 7; y++) {
      for (let x = 0; x < 9; x++) {
        const edge = x === 0 || x === 8 || y === 0 || y === 6;
        const island = x === 4 && y === 3;
        const col = edge ? 0x1e293b : island ? 0x451a03 : (x + y) % 2 === 0 ? 0xfef3c7 : 0x0f172a;
        const alpha = edge ? 0.55 : island ? 0.78 : (x + y) % 2 === 0 ? 0.08 : 0.14;
        g.roundRect(this.cx(x) - 36, this.cy(y) - 34, 72, 68, 8).fill({ color: col, alpha }).stroke({ color: island ? AMBER : 0xfef3c7, width: island ? 2 : 1, alpha: 0.22 });
      }
    }
    // Pot status ring
    if (this.potState > 0) {
      const col = this.potState === 2 ? GOLD : AMBER;
      g.circle(this.cx(4), this.cy(1), 32).stroke({ color: col, width: 4, alpha: 0.9 });
    }
    // Clean / dirty plate stacks visual pips
    for (let k = 0; k < this.cleanPlates; k++) {
      g.circle(this.cx(7) - 18 + k * 12, this.cy(1) + 26, 5).fill(0xe2e8f0).stroke({ color: CYAN, width: 1.5 });
    }
    for (let k = 0; k < this.dirtyPlates; k++) {
      g.circle(this.cx(4) - 18 + k * 12, this.cy(5) + 26, 5).fill(0x92400e).stroke({ color: AMBER, width: 1.5 });
    }

    // Studio Blender Chefs + team rings + held item
    const itemCols = [0, 0x4ade80, 0x22c55e, 0xf8fafc, GOLD];
    const itemLabels = ["", "🥬", "🥗", "🍽️", "🍲"];
    for (let i = 0; i < 2; i++) {
      const ix = this.prevPos[i][0] + (this.pos[i][0] - this.prevPos[i][0]) * alpha;
      const iy = this.prevPos[i][1] + (this.pos[i][1] - this.prevPos[i][1]) * alpha;
      const px = this.cx(ix), py = this.cy(iy);
      const col = i === 0 ? CYAN : ROSE;
      g.ellipse(px, py + 20, 22, 9).fill({ color: 0x020617, alpha: 0.55 });
      g.ellipse(px, py + 20, 25, 11).stroke({ color: col, width: 2.5, alpha: 0.9 });
      this.heroSpr[i].position.set(px, py);
      if (this.held[i] > 0) {
        g.circle(px + 20, py - 14, 11).fill(itemCols[this.held[i]]).stroke({ color: 0x090d16, width: 2 });
      }
      const tag = `${whoTag(i as 0 | 1, rctx.mode, false, rctx.lang)} ${itemLabels[this.held[i]]}`.trim();
      this.badges[i].setStyle(tag, col, 0xf8fafc);
      this.badges[i].view.position.set(px, py - 38);
    }

    const zh = rctx.lang === "zh";
    const potTxt = this.potState === 2 ? (zh ? "🍲 汤已熟!" : "🍲 SOUP READY!") : this.potState === 1 ? (zh ? `🔥 熬汤 ${this.potTimer}` : `🔥 BOIL ${this.potTimer}`) : (zh ? "锅空" : "POT EMPTY");
    this.countTxt.text = zh
      ? `净盘: ${this.cleanPlates}/4  |  脏盘待洗: ${this.dirtyPlates}  |  ${potTxt}`
      : `Clean Plates: ${this.cleanPlates}/4  |  Dirty: ${this.dirtyPlates}  |  ${potTxt}`;
  }

  hud(lang: Lang): GameHud {
    const zh = lang === "zh";
    const done = this.isDone();
    const rank = coopRank(this.score, 200, 120, 60);
    return {
      m1Label: zh ? "团队得分" : "TEAM SCORE",
      m1Value: `${Math.round(this.score)}`,
      m1Color: "gold",
      m2Label: zh ? "已上菜" : "SERVED",
      m2Value: `${this.served}`,
      m2Color: "emerald",
      m3Label: zh ? "洗净盘数" : "WASHED",
      m3Value: `${this.washed}`,
      m3Color: "cyan",
      secondsLeft: Math.max(0, Math.ceil(((this.maxSteps - this.stepCount) * this.stepMs) / 1000)),
      statusTag: zh ? `净盘 ${this.cleanPlates} · 脏盘 ${this.dirtyPlates}` : `Clean ${this.cleanPlates} · Dirty ${this.dirtyPlates}`,
      done,
      rank,
      verdictText: zh ? (rank === "S" ? "米其林流水线！" : "配合不错，别忘了洗盘！") : "Great kitchen rhythm!",
      finalLeftLabel: zh ? "最终得分" : "Team Score",
      finalLeftValue: `${Math.round(this.score)}`,
      finalRightLabel: zh ? "出餐 / 洗盘" : "Served / Washed",
      finalRightValue: `${this.served} / ${this.washed}`,
      baselineScore: this.score,
    };
  }

  isDone(): boolean { return this.stepCount >= this.maxSteps; }
  consumeRumble(): [number, number] { const r = this.rumble; this.rumble = [0, 0]; return r; }
  setVisible(v: boolean): void { this.root.visible = v; }
  destroy(): void { this.vfx.clear(); this.root.removeChildren(); }
}

// ============================================================================
// 2. twin_lockway_v2
// ============================================================================
class TwinLockwayGame implements ArcadeGameModule {
  id = "twin_lockway_v2";
  family = "remaster" as const;
  dimension = "2.5D" as const;
  isPvp = false;
  stepMs = 155;
  boardWidth = 820;
  boardHeight = 520;

  titleZh = "双闸船坞 · 运河升降";
  titleEn = "Twin Lockway · Canal Sluice";
  descZh = "西低东高两条运河！一人管北航道、一人管南航道，先调平水位再开闸放货船通关！";
  descEn = "West is low water, East is high! Equalize chamber water levels with the middle Sluice Valve before opening gates for barges!";
  missionZh = "玩法：站在【西闸 x=2】【水位阀 x=5】【东闸 x=8】按【空格】操作！北船从西往东：低水位开西闸→进坞后按水位阀升水→开东闸放行(+25)！";
  missionEn = "Stand on [West Gate], [Sluice Valve], or [East Gate] and press [Space]! Match water height to open gates and pass barges (+25 each)!";
  controlsZh = '<span><kbd>WASD</kbd>/<kbd>🎮左摇杆</kbd> 走猫道</span><span><kbd>Space</kbd>/<kbd>🎮A</kbd> 扳动闸门/水位阀</span><span>2P: <kbd>↑↓←→</kbd>+<kbd>Enter</kbd></span>';
  controlsEn = '<span><kbd>WASD</kbd>/<kbd>🎮L-Stick</kbd> Walk</span><span><kbd>Space</kbd>/<kbd>🎮A</kbd> Toggle Gate/Sluice</span><span>2P: <kbd>Arrows</kbd>+<kbd>Enter</kbd></span>';

  private root!: Container;
  private gfx = new Graphics();
  private vfx = new VfxManager();
  private badges: CalloutBadge[] = [];
  private boatSprites: Sprite[] = [];
  private heroSpr: Sprite[] = [];
  private pos = [[2, 2], [8, 4]];
  private prevPos = [[2, 2], [8, 4]];
  private boatX = [0.8, 9.2];
  private westOpen = [false, false];
  private eastOpen = [false, false];
  private waterHi = [false, true];
  private entered = [false, false];
  private passed = 0;
  private score = 0;
  private stepCount = 0;
  private maxSteps = 360;
  private rumble: [number, number] = [0, 0];

  private cx(x: number): number { return 55 + x * 71; }
  private cy(y: number): number { return 64 + y * 76; }

  init(ctx: GameInitContext): void {
    this.root = ctx.root;
    const bg = ctx.atlas.makeBackdrop("bg_canal", this.boardWidth, this.boardHeight, 0.96);
    if (bg) this.root.addChild(bg);
    this.root.addChild(this.gfx, this.vfx.container);
    for (let i = 0; i < 2; i++) {
      const sp = new Sprite(ctx.atlas.tex("canal_boat"));
      sp.anchor.set(0.5);
      sp.width = 76;
      sp.height = 54;
      this.root.addChild(sp);
      this.boatSprites.push(sp);
    }
    this.heroSpr = [
      new Sprite(ctx.atlas.tex("hero_diver_p1")),
      new Sprite(ctx.atlas.tex("hero_diver_p2")),
    ];
    for (const h of this.heroSpr) {
      h.anchor.set(0.5, 0.62); h.width = 56; h.height = 56;
      this.root.addChild(h);
    }
    this.badges = [
      new CalloutBadge("1P 北闸长", CYAN, 0xecfeff, 11, true),
      new CalloutBadge("AI 南闸长", ROSE, 0xffe4e6, 11, true),
    ];
    for (const b of this.badges) this.root.addChild(b.view);
    for (const [x, lbl] of [[2, "西闸(低水开)"], [5, "🌊 水位阀"], [8, "东闸(高水开)"]] as const) {
      const b = new CalloutBadge(lbl, GOLD, 0xfef9c3, 10, false);
      b.view.position.set(this.cx(x), this.cy(3));
      this.root.addChild(b.view);
    }
    this.restart();
  }

  restart(): void {
    this.pos = [[2, 2], [8, 4]];
    this.prevPos = [[2, 2], [8, 4]];
    this.boatX = [0.8, 9.2];
    this.westOpen = [false, false];
    this.eastOpen = [false, false];
    this.waterHi = [false, true];
    this.entered = [false, false];
    this.passed = 0;
    this.score = 0;
    this.stepCount = 0;
    this.vfx.clear();
  }

  step(p0: PlayerInput, p1: PlayerInput): void {
    if (this.isDone()) return;
    this.prevPos = [[...this.pos[0]], [...this.pos[1]]];
    const inputs = [p0, p1];
    for (let i = 0; i < 2; i++) {
      const [dx, dy] = axisMove(inputs[i]);
      const nx = Math.max(1, Math.min(9, this.pos[i][0] + dx));
      const ny = Math.max(2, Math.min(4, this.pos[i][1] + dy));
      if (!(ny === 3 && nx !== 1 && nx !== 5 && nx !== 9)) {
        this.pos[i] = [nx, ny];
      }
      if (inputs[i].primary || inputs[i].primaryPressed) {
        const [px, py] = this.pos[i];
        const lane = py === 2 ? 0 : py === 4 ? 1 : -1;
        if (lane >= 0) {
          if (Math.abs(px - 2) <= 1) {
            if (this.westOpen[lane]) this.westOpen[lane] = false;
            else if (!this.waterHi[lane]) { this.westOpen[lane] = true; sfx.switchFlip(); }
          } else if (Math.abs(px - 5) <= 1) {
            this.westOpen[lane] = false;
            this.eastOpen[lane] = false;
            this.waterHi[lane] = !this.waterHi[lane];
            sfx.switchFlip();
            this.vfx.burst(this.cx(5), this.cy(lane === 0 ? 1 : 5), CYAN, 10, 90);
          } else if (Math.abs(px - 8) <= 1) {
            if (this.eastOpen[lane]) this.eastOpen[lane] = false;
            else if (this.waterHi[lane]) { this.eastOpen[lane] = true; sfx.switchFlip(); }
          }
        }
      }
    }

    // Boats advance
    let b0 = this.boatX[0] + 0.38;
    if (this.boatX[0] < 3 && b0 >= 2.8 && !this.westOpen[0]) b0 = Math.min(this.boatX[0], 2.7);
    if (this.boatX[0] < 7 && b0 >= 6.8 && !this.eastOpen[0]) b0 = Math.min(this.boatX[0], 6.7);
    this.boatX[0] = b0;

    let b1 = this.boatX[1] - 0.38;
    if (this.boatX[1] > 7 && b1 <= 7.2 && !this.eastOpen[1]) b1 = Math.max(this.boatX[1], 7.3);
    if (this.boatX[1] > 3 && b1 <= 3.2 && !this.westOpen[1]) b1 = Math.max(this.boatX[1], 3.3);
    this.boatX[1] = b1;

    for (let lane = 0; lane < 2; lane++) {
      if (this.boatX[lane] >= 3.6 && this.boatX[lane] <= 6.4 && !this.entered[lane]) {
        this.entered[lane] = true;
        this.score += 5;
        this.vfx.popup(this.cx(5), this.cy(lane === 0 ? 1 : 5) - 18, "+5 进坞!", CYAN, 14);
      }
    }
    if (this.boatX[0] >= 9.8) {
      this.boatX[0] = 0.4; this.entered[0] = false; this.passed += 1; this.score += 25;
      this.rumble[0] = 0.6; sfx.deliver(2);
      this.vfx.burst(this.cx(9.5), this.cy(1), GOLD, 16, 150);
      this.vfx.popup(this.cx(9.2), this.cy(1) - 22, "+25 🚢 通关!", GOLD, 16);
    }
    if (this.boatX[1] <= 0.2) {
      this.boatX[1] = 9.6; this.entered[1] = false; this.passed += 1; this.score += 25;
      this.rumble[1] = 0.6; sfx.deliver(2);
      this.vfx.burst(this.cx(0.5), this.cy(5), GOLD, 16, 150);
      this.vfx.popup(this.cx(1.0), this.cy(5) - 22, "+25 🚢 通关!", GOLD, 16);
    }
    this.stepCount += 1;
  }

  aiInput(idx: 0 | 1): PlayerInput {
    const inp = emptyInput();
    const me = this.pos[idx];
    const row = idx === 0 ? 2 : 4;
    const bx = this.boatX[idx];
    let tx = 5;
    let need = false;
    if (idx === 0) {
      if (bx < 3.6) { tx = this.waterHi[0] ? 5 : 2; need = this.waterHi[0] || !this.westOpen[0]; }
      else if (bx < 7.0) { tx = !this.waterHi[0] ? 5 : 8; need = !this.waterHi[0] || !this.eastOpen[0]; }
    } else {
      if (bx > 6.4) { tx = !this.waterHi[1] ? 5 : 8; need = !this.waterHi[1] || !this.eastOpen[1]; }
      else if (bx > 3.0) { tx = this.waterHi[1] ? 5 : 2; need = this.waterHi[1] || !this.westOpen[1]; }
    }
    if (me[1] === row && me[0] === tx) {
      if (need) { inp.primary = true; inp.primaryPressed = true; }
      return inp;
    }
    if (me[1] !== row) inp.moveY = Math.sign(row - me[1]);
    else inp.moveX = Math.sign(tx - me[0]);
    return inp;
  }

  render(alpha: number, dtSec: number, rctx: RenderContext): void {
    const g = this.gfx;
    g.clear();
    const sh = this.vfx.update(dtSec);
    this.root.position.set(sh.shakeX, sh.shakeY);

    // Draw North (y=1) & South (y=5) canal lanes
    for (const [lane, row] of [[0, 1], [1, 5]] as const) {
      const cy = this.cy(row);
      // West low canal (dark blue)
      g.roundRect(this.cx(0) - 34, cy - 32, 240, 64, 8).fill(0x0c4a6e);
      // Center lock chamber (bright cyan when HIGH water, deep navy when LOW)
      g.roundRect(this.cx(3) - 6, cy - 32, 294, 64, 6)
        .fill(this.waterHi[lane] ? 0x0284c7 : 0x0f2942)
        .stroke({ color: this.waterHi[lane] ? CYAN : 0x475569, width: 3 });
      // East high canal (bright sky blue)
      g.roundRect(this.cx(7) + 4, cy - 32, 240, 64, 8).fill(0x0369a1);

      // West & East floodgates
      const drawGate = (gx: number, open: boolean) => {
        const x = this.cx(gx);
        if (open) {
          g.rect(x - 6, cy - 34, 12, 12).fill(EMERALD);
          g.rect(x - 6, cy + 22, 12, 12).fill(EMERALD);
        } else {
          g.rect(x - 6, cy - 34, 12, 68).fill(0xf59e0b).stroke({ color: 0x090d16, width: 2 });
        }
      };
      drawGate(3, this.westOpen[lane]);
      drawGate(7, this.eastOpen[lane]);

      this.boatSprites[lane].position.set(this.cx(this.boatX[lane]), cy);
      this.boatSprites[lane].scale.x = lane === 0 ? 1 : -1;
    }

    // Catwalks (y=2 & y=4) + bridges (x=1,5,9)
    for (const row of [2, 4]) {
      g.roundRect(this.cx(1) - 30, this.cy(row) - 24, 628, 48, 8).fill(0x1e293b).stroke({ color: 0x334155, width: 2 });
      for (const lx of [2, 5, 8]) {
        g.circle(this.cx(lx), this.cy(row), 14).fill(lx === 5 ? CYAN : GOLD).stroke({ color: 0x090d16, width: 2 });
      }
    }
    for (const bx of [1, 5, 9]) {
      g.rect(this.cx(bx) - 18, this.cy(2) + 22, 36, 108).fill(0x334155);
    }

    for (let i = 0; i < 2; i++) {
      const ix = this.prevPos[i][0] + (this.pos[i][0] - this.prevPos[i][0]) * alpha;
      const iy = this.prevPos[i][1] + (this.pos[i][1] - this.prevPos[i][1]) * alpha;
      const px = this.cx(ix), py = this.cy(iy);
      const col = i === 0 ? CYAN : ROSE;
      g.ellipse(px, py + 16, 18, 8).fill({ color: 0x020617, alpha: 0.55 });
      g.ellipse(px, py + 16, 21, 9).stroke({ color: col, width: 2.2 });
      this.heroSpr[i].position.set(px, py);
      this.badges[i].setStyle(whoTag(i as 0 | 1, rctx.mode, false, rctx.lang), col, 0xf8fafc);
      this.badges[i].view.position.set(px, py - 34);
    }
  }

  hud(lang: Lang): GameHud {
    const zh = lang === "zh";
    const done = this.isDone();
    const rank = coopRank(this.score, 260, 170, 90);
    return {
      m1Label: zh ? "团队得分" : "TEAM SCORE",
      m1Value: `${Math.round(this.score)}`,
      m1Color: "gold",
      m2Label: zh ? "通关货船" : "BARGES PASSED",
      m2Value: `${this.passed}`,
      m2Color: "emerald",
      m3Label: zh ? "北/南水位" : "N/S WATER",
      m3Value: `${this.waterHi[0] ? "高" : "低"}/${this.waterHi[1] ? "高" : "低"}`,
      m3Color: "cyan",
      secondsLeft: Math.max(0, Math.ceil(((this.maxSteps - this.stepCount) * this.stepMs) / 1000)),
      statusTag: zh ? "西低东高 · 先调水再开闸" : "West=Low · East=High",
      done,
      rank,
      verdictText: zh ? `共护送 ${this.passed} 艘货船安全过闸！` : `Escorted ${this.passed} barges safely!`,
      finalLeftLabel: zh ? "总得分" : "Score",
      finalLeftValue: `${Math.round(this.score)}`,
      finalRightLabel: zh ? "通关船数" : "Barges",
      finalRightValue: `${this.passed}`,
      baselineScore: this.score,
    };
  }

  isDone(): boolean { return this.stepCount >= this.maxSteps; }
  consumeRumble(): [number, number] { const r = this.rumble; this.rumble = [0, 0]; return r; }
  setVisible(v: boolean): void { this.root.visible = v; }
  destroy(): void { this.vfx.clear(); this.root.removeChildren(); }
}

// ============================================================================
// 3. mist_ctf_v2 (1v1 PvP Fog-of-War CTF)
// ============================================================================
class MistCTFGame implements ArcadeGameModule {
  id = "mist_ctf_v2";
  family = "remaster" as const;
  dimension = "2.5D" as const;
  isPvp = true;
  stepMs = 55;
  boardWidth = 832;
  boardHeight = 576;

  titleZh = "迷雾夺旗 · 照明弹突袭";
  titleEn = "Mist CTF · Flare Capture Duel";
  descZh = "1v1 战争迷雾夺旗！潜入红方基地偷旗背回家(+25)，按空格放照明弹开全图视野或近身拍晕对手！";
  descEn = "1v1 Fog-of-War Capture the Flag! Steal the red flag home (+25); press Space to fire a reveal flare or tag your rival in melee!";
  missionZh = "玩法：右侧红旗是你的目标！偷旗背回左侧蓝基地即得 +25 分！在战争迷雾中按【空格/左键】发射全图照明弹，靠近对手按【空格】直接拍晕夺回旗帜！";
  missionEn = "Steal the right-side Red Flag and carry it back to your left Cyan base (+25)! Press [Space/Click] for a Reveal Flare or melee Tag!";
  controlsZh = '<span><kbd>WASD</kbd>/<kbd>🎮左摇杆</kbd> 移动</span><span><kbd>Space</kbd>/<kbd>左键</kbd>/<kbd>🎮A</kbd> 照明弹 / 近身拍晕</span><span>2P: <kbd>↑↓←→</kbd>+<kbd>Enter</kbd></span>';
  controlsEn = '<span><kbd>WASD</kbd>/<kbd>🎮L-Stick</kbd> Move</span><span><kbd>Space</kbd>/<kbd>Click</kbd>/<kbd>🎮A</kbd> Flare / Tag</span><span>2P: <kbd>Arrows</kbd>+<kbd>Enter</kbd></span>';

  private root!: Container;
  private gfx = new Graphics();
  private vfx = new VfxManager();
  private flagSpr: Sprite[] = [];
  private heroSpr: Sprite[] = [];
  private badges: CalloutBadge[] = [];
  private readonly home = [[1.5, 4.5], [11.5, 4.5]];
  private readonly pillars = [[4.5, 2.5], [4.5, 6.5], [8.5, 2.5], [8.5, 6.5], [6.5, 4.5]];
  private pos = [[1.5, 4.5], [11.5, 4.5]];
  private flagPos = [[1.5, 4.5], [11.5, 4.5]];
  private carrier = [-1, -1];
  private stun = [0, 0];
  private flareT = [0, 0];
  private flareCd = [0, 0];
  private captures = [0, 0];
  private score = [0, 0];
  private stepCount = 0;
  private maxSteps = 900;
  private rumble: [number, number] = [0, 0];

  private sx(x: number): number { return x * 64; }
  private sy(y: number): number { return y * 64; }

  init(ctx: GameInitContext): void {
    this.root = ctx.root;
    const bg = ctx.atlas.makeBackdrop("bg_mist_ruins", this.boardWidth, this.boardHeight, 0.96);
    if (bg) this.root.addChild(bg);
    this.root.addChild(this.gfx, this.vfx.container);
    for (const [px, py] of this.pillars) {
      const sp = new Sprite(ctx.atlas.tex("rock_boulder"));
      sp.anchor.set(0.5); sp.width = 74; sp.height = 74;
      sp.position.set(this.sx(px), this.sy(py));
      this.root.addChild(sp);
    }
    this.flagSpr = [new Sprite(ctx.atlas.tex("flag_cyan")), new Sprite(ctx.atlas.tex("flag_rose"))];
    for (const f of this.flagSpr) { f.anchor.set(0.5); f.width = 48; f.height = 48; this.root.addChild(f); }
    this.heroSpr = [new Sprite(ctx.atlas.tex("hero_operative_p1")), new Sprite(ctx.atlas.tex("hero_operative_p2"))];
    for (const h of this.heroSpr) { h.anchor.set(0.5, 0.6); h.width = 58; h.height = 58; this.root.addChild(h); }
    this.badges = [
      new CalloutBadge("1P 你", CYAN, 0xecfeff, 11, true),
      new CalloutBadge("AI 对手", ROSE, 0xffe4e6, 11, true),
    ];
    for (const b of this.badges) this.root.addChild(b.view);
    const bL = new CalloutBadge("🟦 我方基地", CYAN, 0xecfeff, 10, false);
    bL.view.position.set(this.sx(1.5), this.sy(1.2));
    const bR = new CalloutBadge("🚩 敌方旗点", ROSE, 0xffe4e6, 10, false);
    bR.view.position.set(this.sx(11.5), this.sy(1.2));
    this.root.addChild(bL.view, bR.view);
    this.restart();
  }

  restart(): void {
    this.pos = [[1.5, 4.5], [11.5, 4.5]];
    this.flagPos = [[1.5, 4.5], [11.5, 4.5]];
    this.carrier = [-1, -1];
    this.stun = [0, 0];
    this.flareT = [0, 0];
    this.flareCd = [0, 0];
    this.captures = [0, 0];
    this.score = [0, 0];
    this.stepCount = 0;
    this.vfx.clear();
  }

  step(p0: PlayerInput, p1: PlayerInput): void {
    if (this.isDone()) return;
    const inputs = [p0, p1];
    for (let i = 0; i < 2; i++) {
      if (this.stun[i] > 0) { this.stun[i]--; continue; }
      const carrying = this.carrier[1 - i] === i;
      const spd = carrying ? 0.16 : 0.21;
      const len = Math.hypot(inputs[i].moveX, inputs[i].moveY);
      const dx = len > 0.15 ? (inputs[i].moveX / Math.max(1, len)) * spd : 0;
      const dy = len > 0.15 ? (inputs[i].moveY / Math.max(1, len)) * spd : 0;
      const nx = Math.max(0.5, Math.min(12.5, this.pos[i][0] + dx));
      const ny = Math.max(0.5, Math.min(8.5, this.pos[i][1] + dy));
      if (!this.pillars.some(([px, py]) => Math.hypot(nx - px, ny - py) < 0.72)) {
        this.pos[i] = [nx, ny];
      }
    }

    const dist = Math.hypot(this.pos[0][0] - this.pos[1][0], this.pos[0][1] - this.pos[1][1]);
    for (let i = 0; i < 2; i++) {
      this.flareT[i] = Math.max(0, this.flareT[i] - 1);
      this.flareCd[i] = Math.max(0, this.flareCd[i] - 1);
      if ((inputs[i].primary || inputs[i].primaryPressed) && this.stun[i] === 0) {
        if (dist < 1.55) {
          this.stun[1 - i] = 20;
          this.score[i] += 4;
          if (this.carrier[i] === 1 - i) {
            this.carrier[i] = -1;
            this.flagPos[i] = [...this.home[i]];
          }
          this.rumble[i] = 0.5; sfx.explosion();
          this.vfx.burst(this.sx(this.pos[1 - i][0]), this.sy(this.pos[1 - i][1]), GOLD, 12, 130);
          this.vfx.popup(this.sx(this.pos[1 - i][0]), this.sy(this.pos[1 - i][1]) - 18, "TAG! +4", GOLD, 15);
        } else if (this.flareCd[i] === 0) {
          this.flareT[i] = 45;
          this.flareCd[i] = 95;
          sfx.laser();
          this.vfx.burst(this.sx(this.pos[i][0]), this.sy(this.pos[i][1]), GOLD, 16, 170);
        }
      }
    }

    // Steal & capture
    for (let i = 0; i < 2; i++) {
      const o = 1 - i;
      if (this.carrier[o] === -1 && this.stun[i] === 0 && Math.hypot(this.pos[i][0] - this.flagPos[o][0], this.pos[i][1] - this.flagPos[o][1]) < 0.95) {
        this.carrier[o] = i;
        this.score[i] += 3;
        sfx.pickup();
      }
      if (this.carrier[o] === i) {
        this.flagPos[o] = [...this.pos[i]];
        if (Math.hypot(this.pos[i][0] - this.home[i][0], this.pos[i][1] - this.home[i][1]) < 1.1) {
          this.carrier[o] = -1;
          this.flagPos[o] = [...this.home[o]];
          this.captures[i] += 1;
          this.score[i] += 25;
          this.rumble[i] = 0.8; sfx.deliver(3);
          this.vfx.burst(this.sx(this.home[i][0]), this.sy(this.home[i][1]), i === 0 ? CYAN : ROSE, 24, 200);
          this.vfx.popup(this.sx(this.home[i][0]), this.sy(this.home[i][1]) - 20, "+25 🚩", GOLD, 18);
        }
      }
    }
    this.stepCount += 1;
  }

  aiInput(idx: 0 | 1): PlayerInput {
    const inp = emptyInput();
    const o = 1 - idx;
    const me = this.pos[idx];
    const tgt = this.carrier[o] === idx ? this.home[idx] : this.carrier[idx] === o ? this.pos[o] : this.flagPos[o];
    const dx = tgt[0] - me[0], dy = tgt[1] - me[1];
    const d = Math.hypot(dx, dy) || 1;
    inp.moveX = dx / d; inp.moveY = dy / d;
    const dEn = Math.hypot(this.pos[o][0] - me[0], this.pos[o][1] - me[1]);
    if (dEn < 1.45 || (this.flareCd[idx] === 0 && dEn > 4.2)) { inp.primary = true; inp.primaryPressed = true; }
    return inp;
  }

  render(_alpha: number, dtSec: number, rctx: RenderContext): void {
    const g = this.gfx;
    g.clear();
    const sh = this.vfx.update(dtSec);
    this.root.position.set(sh.shakeX, sh.shakeY);

    g.roundRect(0, 0, this.boardWidth, this.boardHeight, 12).stroke({ color: 0x38bdf8, width: 3, alpha: 0.45 });
    // Center divide & bases
    g.moveTo(this.boardWidth * 0.5, 0).lineTo(this.boardWidth * 0.5, this.boardHeight).stroke({ color: 0x38bdf8, width: 2, alpha: 0.25 });
    g.circle(this.sx(1.5), this.sy(4.5), 48).fill({ color: CYAN, alpha: 0.16 }).stroke({ color: CYAN, width: 2.5 });
    g.circle(this.sx(11.5), this.sy(4.5), 48).fill({ color: ROSE, alpha: 0.16 }).stroke({ color: ROSE, width: 2.5 });

    // Fog-of-war ring for P1 in solo_ai mode
    const revealAll = rctx.mode !== "solo_ai" || this.flareT[0] > 0;
    const p1x = this.sx(this.pos[0][0]), p1y = this.sy(this.pos[0][1]);
    if (!revealAll) {
      g.circle(p1x, p1y, 4.2 * 64).fill({ color: 0x22d3ee, alpha: 0.10 }).stroke({ color: CYAN, width: 1.8, alpha: 0.45 });
    } else if (this.flareT[0] > 0) {
      g.roundRect(4, 4, this.boardWidth - 8, this.boardHeight - 8, 10).stroke({ color: GOLD, width: 3, alpha: 0.75 });
    }

    // Soft boulder shadows under Blender boulder sprites
    for (const [px, py] of this.pillars) {
      g.ellipse(this.sx(px), this.sy(py) + 18, 30, 12).fill({ color: 0x020617, alpha: 0.5 });
    }

    // Flags
    for (let i = 0; i < 2; i++) {
      this.flagSpr[i].position.set(this.sx(this.flagPos[i][0]), this.sy(this.flagPos[i][1]) - 8);
    }

    // Agents
    const dist = Math.hypot(this.pos[0][0] - this.pos[1][0], this.pos[0][1] - this.pos[1][1]);
    const rivalVis = revealAll || dist <= 4.2 || this.carrier[0] === 1;
    for (let i = 0; i < 2; i++) {
      const vis = i === 0 || rivalVis;
      this.badges[i].view.visible = vis;
      this.heroSpr[i].visible = vis;
      if (!vis) continue;
      const px = this.sx(this.pos[i][0]), py = this.sy(this.pos[i][1]);
      const col = i === 0 ? CYAN : ROSE;
      g.ellipse(px, py + 18, 20, 9).fill({ color: 0x020617, alpha: 0.55 });
      g.ellipse(px, py + 18, 23, 10).stroke({ color: this.stun[i] > 0 ? GOLD : col, width: 2.5 });
      this.heroSpr[i].position.set(px, py);
      this.heroSpr[i].alpha = this.stun[i] > 0 ? 0.55 : 1;
      this.badges[i].setStyle(whoTag(i as 0 | 1, rctx.mode, true, rctx.lang), col, 0xf8fafc);
      this.badges[i].view.position.set(px, py - 36);
    }
  }

  hud(lang: Lang): GameHud {
    const zh = lang === "zh";
    const done = this.isDone();
    const win = this.score[0] > this.score[1];
    const tie = this.score[0] === this.score[1];
    return {
      m1Label: zh ? "1P 你 (夺旗)" : "YOU (FLAGS)",
      m1Value: `${Math.round(this.score[0])} (${this.captures[0]})`,
      m1Color: "cyan",
      m2Label: zh ? "对手 (夺旗)" : "RIVAL (FLAGS)",
      m2Value: `${Math.round(this.score[1])} (${this.captures[1]})`,
      m2Color: "rose",
      m3Label: zh ? "照明弹冷却" : "FLARE CD",
      m3Value: this.flareCd[0] > 0 ? `${Math.ceil(this.flareCd[0] / 18)}s` : zh ? "就绪" : "RDY",
      m3Color: "gold",
      secondsLeft: Math.max(0, Math.ceil(((this.maxSteps - this.stepCount) * this.stepMs) / 1000)),
      statusTag: this.flareT[0] > 0 ? (zh ? "☀️ 照明弹全图显形！" : "☀️ FLARE REVEAL!") : (zh ? "🌫️ 战争迷雾潜行中" : "🌫️ FOG ACTIVE"),
      done,
      rank: !done ? "" : win ? "WIN" : tie ? "TIE" : "GG",
      verdictText: win ? (zh ? "夺旗胜利！" : "Victory!") : tie ? (zh ? "平局！" : "Draw!") : (zh ? "对手抢先夺旗获胜" : "Rival won the match."),
      finalLeftLabel: zh ? "你的得分" : "Your Score",
      finalLeftValue: `${Math.round(this.score[0])}`,
      finalRightLabel: zh ? "对手得分" : "Rival Score",
      finalRightValue: `${Math.round(this.score[1])}`,
      baselineScore: this.score[0] - this.score[1],
    };
  }

  isDone(): boolean { return this.stepCount >= this.maxSteps || Math.max(this.captures[0], this.captures[1]) >= 4; }
  consumeRumble(): [number, number] { const r = this.rumble; this.rumble = [0, 0]; return r; }
  setVisible(v: boolean): void { this.root.visible = v; }
  destroy(): void { this.vfx.clear(); this.root.removeChildren(); }
}

// ============================================================================
// 4. cavern_rescue_v2 (Co-op 2.5D Oxygen Sharing & Miner Extraction)
// ============================================================================
class CavernRescueGame implements ArcadeGameModule {
  id = "cavern_rescue_v2";
  family = "remaster" as const;
  dimension = "2.5D" as const;
  isPvp = false;
  stepMs = 150;
  boardWidth = 792;
  boardHeight = 576;

  titleZh = "矿洞救援 · 氧气接力";
  titleEn = "Cavern Rescue · O2 Relay";
  descZh = "深入缺氧矿洞，钻碎塌方碎石、与队友互传氧气，把受困矿工背回左侧安全电梯！";
  descEn = "Drill rubble walls, share portable O2 tanks with your partner, and carry stranded miners back to the left Elevator!";
  missionZh = "玩法：右侧有4名受困矿工！按【空格】钻碎橙色碎石并背起矿工→走回左侧绿色【安全电梯】自动救出(+25)并补满氧气！队友缺氧时靠近按【Q/右键】分享氧气！";
  missionEn = "Press [Space] to drill rubble & pick up stranded miners → return to the left Green Elevator (+25 & full O2)! Press [Q/R-Click] near partner to share O2!";
  controlsZh = '<span><kbd>WASD</kbd>/<kbd>🎮左摇杆</kbd> 移动</span><span><kbd>Space</kbd>/<kbd>🎮A</kbd> 钻碎石/背矿工</span><span><kbd>Q</kbd>/<kbd>右键</kbd>/<kbd>🎮X</kbd> 分享氧气</span>';
  controlsEn = '<span><kbd>WASD</kbd>/<kbd>🎮L-Stick</kbd> Move</span><span><kbd>Space</kbd>/<kbd>🎮A</kbd> Drill/Carry</span><span><kbd>Q</kbd>/<kbd>R-Click</kbd>/<kbd>🎮X</kbd> Share O2</span>';

  private root!: Container;
  private gfx = new Graphics();
  private vfx = new VfxManager();
  private badges: CalloutBadge[] = [];
  private o2Spr!: Sprite;
  private rubbleSpr: Sprite[] = [];
  private minerSpr: Sprite[] = [];
  private heroSpr: Sprite[] = [];

  private readonly elev = [1, 4];
  private readonly rubblePos = [[4, 2], [4, 6], [7, 4]];
  private readonly minerHome = [[6, 2], [9, 2], [6, 6], [9, 6]];
  private pos = [[1, 3], [1, 5]];
  private prevPos = [[1, 3], [1, 5]];
  private o2 = [100, 100];
  private carrying = [-1, -1];
  private minerPos = [[6, 2], [9, 2], [6, 6], [9, 6]];
  private minerSaved = [false, false, false, false];
  private rubbleHp = [2, 2, 2];
  private rescued = 0;
  private score = 0;
  private stepCount = 0;
  private maxSteps = 380;
  private rumble: [number, number] = [0, 0];

  private cx(x: number): number { return 36 + x * 72; }
  private cy(y: number): number { return 36 + y * 64; }

  init(ctx: GameInitContext): void {
    this.root = ctx.root;
    const bg = ctx.atlas.makeBackdrop("bg_cavern", this.boardWidth, this.boardHeight, 0.96);
    if (bg) this.root.addChild(bg);
    this.root.addChild(this.gfx, this.vfx.container);
    this.o2Spr = new Sprite(ctx.atlas.tex("o2_canister"));
    this.o2Spr.anchor.set(0.5);
    this.o2Spr.width = 48;
    this.o2Spr.height = 48;
    this.o2Spr.position.set(this.cx(1), this.cy(4));
    this.root.addChild(this.o2Spr);

    this.rubbleSpr = this.rubblePos.map(([rx, ry]) => {
      const sp = new Sprite(ctx.atlas.tex("rubble_pile"));
      sp.anchor.set(0.5); sp.width = 62; sp.height = 62; sp.position.set(this.cx(rx), this.cy(ry));
      this.root.addChild(sp);
      return sp;
    });
    this.minerSpr = this.minerHome.map(() => {
      const sp = new Sprite(ctx.atlas.tex("stranded_miner"));
      sp.anchor.set(0.5, 0.6); sp.width = 50; sp.height = 50;
      this.root.addChild(sp);
      return sp;
    });
    this.heroSpr = [new Sprite(ctx.atlas.tex("hero_diver_p1")), new Sprite(ctx.atlas.tex("hero_diver_p2"))];
    for (const h of this.heroSpr) { h.anchor.set(0.5, 0.62); h.width = 58; h.height = 58; this.root.addChild(h); }

    const bEl = new CalloutBadge("🟢 电梯+补氧区", EMERALD, 0xd1fae5, 10.5, false);
    bEl.view.position.set(this.cx(1.4), this.cy(1.5));
    this.root.addChild(bEl.view);

    this.badges = [
      new CalloutBadge("1P 救援员", CYAN, 0xecfeff, 11, true),
      new CalloutBadge("AI 队友", ROSE, 0xffe4e6, 11, true),
    ];
    for (const b of this.badges) this.root.addChild(b.view);
    this.restart();
  }

  restart(): void {
    this.pos = [[1, 3], [1, 5]];
    this.prevPos = [[1, 3], [1, 5]];
    this.o2 = [100, 100];
    this.carrying = [-1, -1];
    this.minerPos = this.minerHome.map((p) => [...p]);
    this.minerSaved = [false, false, false, false];
    this.rubbleHp = [2, 2, 2];
    this.rescued = 0;
    this.score = 0;
    this.stepCount = 0;
    this.vfx.clear();
  }

  step(p0: PlayerInput, p1: PlayerInput): void {
    if (this.isDone()) return;
    this.prevPos = [[...this.pos[0]], [...this.pos[1]]];
    const inputs = [p0, p1];
    for (let i = 0; i < 2; i++) {
      const [dx, dy] = axisMove(inputs[i]);
      const nx = Math.max(1, Math.min(9, this.pos[i][0] + dx));
      const ny = Math.max(1, Math.min(7, this.pos[i][1] + dy));
      const blocked = this.rubblePos.some(([rx, ry], idx) => this.rubbleHp[idx] > 0 && rx === nx && ry === ny);
      if (!blocked) this.pos[i] = [nx, ny];
    }

    // Share O2
    const pdist = Math.abs(this.pos[0][0] - this.pos[1][0]) + Math.abs(this.pos[0][1] - this.pos[1][1]);
    for (let i = 0; i < 2; i++) {
      const o = 1 - i;
      if ((inputs[i].skill || inputs[i].secondary) && pdist <= 2 && this.o2[i] > 35 && this.o2[o] < 85) {
        const xfer = Math.min(24, this.o2[i] - 20);
        this.o2[i] -= xfer; this.o2[o] = Math.min(100, this.o2[o] + xfer);
        this.score += 1; sfx.pickup();
        this.vfx.popup(this.cx(this.pos[o][0]), this.cy(this.pos[o][1]) - 18, "+O2 🫧", CYAN, 14);
      }
      if (inputs[i].primary || inputs[i].primaryPressed) {
        let drilled = false;
        for (let r = 0; r < 3; r++) {
          if (this.rubbleHp[r] > 0 && Math.abs(this.pos[i][0] - this.rubblePos[r][0]) + Math.abs(this.pos[i][1] - this.rubblePos[r][1]) <= 1) {
            this.rubbleHp[r] -= 1; this.score += 1.5; drilled = true; sfx.switchFlip();
            this.vfx.burst(this.cx(this.rubblePos[r][0]), this.cy(this.rubblePos[r][1]), AMBER, 10, 110);
            break;
          }
        }
        if (!drilled && this.carrying[i] < 0) {
          for (let m = 0; m < 4; m++) {
            if (!this.minerSaved[m] && this.carrying[1 - i] !== m && Math.abs(this.pos[i][0] - this.minerPos[m][0]) + Math.abs(this.pos[i][1] - this.minerPos[m][1]) <= 1) {
              this.carrying[i] = m; this.score += 3; sfx.pickup();
              break;
            }
          }
        }
      }
      if (this.carrying[i] >= 0) {
        const m = this.carrying[i];
        this.minerPos[m] = [...this.pos[i]];
        if (Math.abs(this.pos[i][0] - this.elev[0]) + Math.abs(this.pos[i][1] - this.elev[1]) <= 1) {
          this.minerSaved[m] = true; this.carrying[i] = -1; this.rescued += 1;
          this.score += 25; this.rumble[i] = 0.6; sfx.deliver(2);
          this.vfx.burst(this.cx(1), this.cy(4), EMERALD, 18, 160);
          this.vfx.popup(this.cx(1.5), this.cy(4) - 22, "+25 👷 获救!", EMERALD, 16);
        }
      }
      // O2 drain/recharge
      if (this.pos[i][0] <= 2 && Math.abs(this.pos[i][1] - 4) <= 2) {
        this.o2[i] = Math.min(100, this.o2[i] + 12);
      } else {
        this.o2[i] = Math.max(0, this.o2[i] - 1.15);
      }
      if (this.o2[i] <= 0) {
        this.pos[i] = [...this.elev]; this.o2[i] = 80; this.carrying[i] = -1; this.score -= 6;
        this.vfx.popup(this.cx(1.5), this.cy(4), "缺氧回撤 -6", ROSE, 14);
      }
    }

    if (this.minerSaved.every(Boolean)) {
      this.minerSaved = [false, false, false, false];
      this.minerPos = this.minerHome.map((p) => [...p]);
      this.rubbleHp = [2, 2, 2];
      this.score += 15;
    }
    this.stepCount += 1;
  }

  aiInput(idx: 0 | 1): PlayerInput {
    const inp = emptyInput();
    const me = this.pos[idx];
    const hasM = this.carrying[idx] >= 0;
    const lowO2 = this.o2[idx] < 34;
    let tgt = this.elev;
    let pickM = false;
    if (!hasM && !lowO2) {
      let bestD = 999;
      for (let m = 0; m < 4; m++) {
        if (this.minerSaved[m] || this.carrying[1 - idx] === m) continue;
        const d = Math.abs(me[0] - this.minerPos[m][0]) + Math.abs(me[1] - this.minerPos[m][1]) + ((idx === 0 ? m >= 2 : m < 2) ? 3 : 0);
        if (d < bestD) { bestD = d; tgt = this.minerPos[m]; pickM = d <= 1; }
      }
    }
    const adjR = this.rubblePos.some(([rx, ry], r) => this.rubbleHp[r] > 0 && Math.abs(me[0] - rx) + Math.abs(me[1] - ry) <= 1);
    if (adjR || pickM) { inp.primary = true; inp.primaryPressed = true; return inp; }
    const dx = tgt[0] - me[0], dy = tgt[1] - me[1];
    if (Math.abs(dx) >= Math.abs(dy)) inp.moveX = Math.sign(dx);
    else inp.moveY = Math.sign(dy);
    return inp;
  }

  render(alpha: number, dtSec: number, rctx: RenderContext): void {
    const g = this.gfx;
    g.clear();
    const sh = this.vfx.update(dtSec);
    this.root.position.set(sh.shakeX, sh.shakeY);

    for (let y = 0; y < 9; y++) {
      for (let x = 0; x < 11; x++) {
        const wall = x === 0 || x === 10 || y === 0 || y === 8;
        const safe = !wall && x <= 2 && Math.abs(y - 4) <= 2;
        const col = wall ? 0x0f172a : safe ? 0x059669 : 0x1e1b2e;
        const alpha = wall ? 0.62 : safe ? 0.28 : 0.14;
        g.roundRect(this.cx(x) - 34, this.cy(y) - 30, 68, 60, 6).fill({ color: col, alpha }).stroke({ color: safe ? EMERALD : 0x64748b, width: safe ? 1.8 : 1, alpha: safe ? 0.6 : 0.16 });
      }
    }
    // Rubble sprites
    for (let r = 0; r < 3; r++) {
      this.rubbleSpr[r].visible = this.rubbleHp[r] > 0;
    }
    // Stranded miner sprites
    for (let m = 0; m < 4; m++) {
      this.minerSpr[m].visible = !this.minerSaved[m];
      if (!this.minerSaved[m]) {
        const [mx, my] = this.minerPos[m];
        this.minerSpr[m].position.set(this.cx(mx), this.cy(my));
      }
    }
    // Rescuer sprites + O2 gauge bar
    for (let i = 0; i < 2; i++) {
      const ix = this.prevPos[i][0] + (this.pos[i][0] - this.prevPos[i][0]) * alpha;
      const iy = this.prevPos[i][1] + (this.pos[i][1] - this.prevPos[i][1]) * alpha;
      const px = this.cx(ix), py = this.cy(iy);
      const col = i === 0 ? CYAN : ROSE;
      g.ellipse(px, py + 18, 20, 8).fill({ color: 0x020617, alpha: 0.55 });
      g.ellipse(px, py + 18, 23, 10).stroke({ color: col, width: 2.2 });
      this.heroSpr[i].position.set(px, py);
      g.rect(px - 22, py + 24, 44, 6).fill(0x0f172a);
      g.rect(px - 22, py + 24, 44 * (this.o2[i] / 100), 6).fill(this.o2[i] < 35 ? ROSE : CYAN);
      this.badges[i].setStyle(`${whoTag(i as 0 | 1, rctx.mode, false, rctx.lang)} ${Math.round(this.o2[i])}%`, col, 0xf8fafc);
      this.badges[i].view.position.set(px, py - 36);
    }
  }

  hud(lang: Lang): GameHud {
    const zh = lang === "zh";
    const done = this.isDone();
    const rank = coopRank(this.score, 190, 115, 55);
    return {
      m1Label: zh ? "救援得分" : "RESCUE SCORE",
      m1Value: `${Math.round(this.score)}`,
      m1Color: "gold",
      m2Label: zh ? "救出矿工" : "RESCUED",
      m2Value: `${this.rescued}`,
      m2Color: "emerald",
      m3Label: zh ? "1P 剩余氧气" : "1P O2",
      m3Value: `${Math.round(this.o2[0])}%`,
      m3Color: this.o2[0] < 35 ? "rose" : "cyan",
      secondsLeft: Math.max(0, Math.ceil(((this.maxSteps - this.stepCount) * this.stepMs) / 1000)),
      statusTag: this.o2[0] < 35 ? (zh ? "⚠️ 氧气告急！快回电梯！" : "⚠️ LOW O2! RETURN TO LIFT!") : (zh ? "⛏️ 钻碎石 · 救矿工" : "⛏️ DRILL & RESCUE"),
      done,
      rank,
      verdictText: zh ? `成功救出 ${this.rescued} 名受困矿工！` : `Rescued ${this.rescued} miners!`,
      finalLeftLabel: zh ? "团队得分" : "Score",
      finalLeftValue: `${Math.round(this.score)}`,
      finalRightLabel: zh ? "救出人数" : "Rescued",
      finalRightValue: `${this.rescued}`,
      baselineScore: this.score,
    };
  }

  isDone(): boolean { return this.stepCount >= this.maxSteps; }
  consumeRumble(): [number, number] { const r = this.rumble; this.rumble = [0, 0]; return r; }
  setVisible(v: boolean): void { this.root.visible = v; }
  destroy(): void { this.vfx.clear(); this.root.removeChildren(); }
}

export const GAMES: ArcadeGameModule[] = [
  new WashwaterBistroGame(),
  new TwinLockwayGame(),
  new MistCTFGame(),
  new CavernRescueGame(),
];
