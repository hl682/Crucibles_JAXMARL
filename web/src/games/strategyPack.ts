/**
 * Strategy Pack (batch 7) - four 2-player spatial strategy / swarm games, mirrored 1:1 from
 * `src/crucibles_jaxmarl/envs/strategy_pack.py`:
 *   frontline_hex_v2, coop_bastion_td_v2, shepherd_pasture_v2, drone_swarm_cmd_v2.
 * Every module converts mouse clicks / hotkeys / keyboard cursor / AI into the same discrete
 * integer action space as the Python env (see the encodings in that file's docstring).
 */

import { Container, Graphics, Sprite, Text } from "pixi.js";
import { sfx } from "../audio/sfx";
import { CalloutBadge, VfxManager } from "../render/vfx";
import {
  decodeAi,
  drawCursor,
  hexPoly,
  mkHud,
  setTextCached,
  StrategyGame,
  styleText,
} from "./strategyShared";
import {
  emptyInput,
  type ArcadeGameModule,
  type GameHud,
  type GameInitContext,
  type Lang,
  type PlayMode,
  type PlayerInput,
  type RenderContext,
} from "./types";

const CYAN = 0x22d3ee;
const ROSE = 0xfb7185;
const GOLD = 0xfacc15;
const EMERALD = 0x34d399;

// =====================================================================================
// 1. FRONTLINE HEX v2
// =====================================================================================
const HEX_R = 4;
const HEX_MAX_STEPS = 360;
const HEX_DIRS: Array<[number, number]> = [
  [1, 0],
  [1, -1],
  [0, -1],
  [-1, 0],
  [-1, 1],
  [0, 1],
];
const HEX_MOUNTAINS: Array<[number, number]> = [
  [1, -2],
  [-1, 2],
  [-2, -1],
  [2, 1],
];
const HEX_CITIES: Array<[number, number, number]> = [
  [0, 0, 20],
  [-1, -2, 11],
  [1, 2, 11],
];
const HEX_CITADELS: Array<[number, number]> = [
  [-4, 0],
  [4, 0],
];
const HEX_CITADEL_TROOPS = 8;
const HEX_CITY_PERIOD = 2;
const HEX_LAND_PERIOD = 10;
const HEX_CAP = 999;

interface HexGeo {
  cells: Array<[number, number]>;
  nbr: number[][];
  mount: boolean[];
  city: boolean[];
  garr: number[];
  cit: [number, number];
  dist: [number[], number[]];
  near2: boolean[][];
}

function buildHexGeo(): HexGeo {
  const cells: Array<[number, number]> = [];
  for (let r = -HEX_R; r <= HEX_R; r++) {
    for (let q = -HEX_R; q <= HEX_R; q++) {
      if (Math.abs(q + r) <= HEX_R) cells.push([q, r]);
    }
  }
  const key = (q: number, r: number): string => `${q},${r}`;
  const index = new Map<string, number>();
  cells.forEach(([q, r], i) => index.set(key(q, r), i));
  const n = cells.length;
  const mount = new Array<boolean>(n).fill(false);
  for (const [q, r] of HEX_MOUNTAINS) mount[index.get(key(q, r))!] = true;
  const nbr: number[][] = cells.map(([q, r], i) =>
    HEX_DIRS.map(([dq, dr]) => {
      const j = index.get(key(q + dq, r + dr));
      return j !== undefined && !mount[j] && !mount[i] ? j : -1;
    }),
  );
  const city = new Array<boolean>(n).fill(false);
  const garr = new Array<number>(n).fill(0);
  for (const [q, r, g] of HEX_CITIES) {
    const i = index.get(key(q, r))!;
    city[i] = true;
    garr[i] = g;
  }
  const cit: [number, number] = [index.get(key(...HEX_CITADELS[0]))!, index.get(key(...HEX_CITADELS[1]))!];
  const dist: [number[], number[]] = [new Array(n).fill(99), new Array(n).fill(99)];
  for (let k = 0; k < 2; k++) {
    dist[k][cit[k]] = 0;
    let frontier = [cit[k]];
    while (frontier.length) {
      const nxt: number[] = [];
      for (const u of frontier) {
        for (const v of nbr[u]) {
          if (v >= 0 && dist[k][v] === 99) {
            dist[k][v] = dist[k][u] + 1;
            nxt.push(v);
          }
        }
      }
      frontier = nxt;
    }
  }
  const near2: boolean[][] = cells.map(([q1, r1]) =>
    cells.map(([q2, r2]) => {
      const dq = q1 - q2;
      const dr = r1 - r2;
      return (Math.abs(dq) + Math.abs(dr) + Math.abs(dq + dr)) / 2 <= 2;
    }),
  );
  return { cells, nbr, mount, city, garr, cit, dist, near2 };
}

const HEX = buildHexGeo();
const HEX_N = HEX.cells.length;

interface HexEv {
  kind: "cap" | "atk" | "move" | "citadel";
  cell: number;
  player: number;
  amount: number;
}

class HexSim {
  step = 0;
  owner: number[] = [];
  troops: number[] = [];
  winner = 0;
  events: HexEv[] = [];

  reset(): void {
    this.step = 0;
    this.owner = new Array(HEX_N).fill(0);
    this.owner[HEX.cit[0]] = 1;
    this.owner[HEX.cit[1]] = 2;
    this.troops = HEX.garr.slice();
    this.troops[HEX.cit[0]] = HEX_CITADEL_TROOPS;
    this.troops[HEX.cit[1]] = HEX_CITADEL_TROOPS;
    this.winner = 0;
    this.events = [];
  }

  private apply(player: number, act: number): boolean {
    if (act <= 0) return false;
    const a = act - 1;
    const s = Math.floor(a / 6);
    const d = a % 6;
    const t = HEX.nbr[s]?.[d] ?? -1;
    if (t < 0 || this.owner[s] !== player || this.troops[s] < 2) return false;
    const send = this.troops[s] >> 1;
    const tOwner = this.owner[t];
    const tTr = this.troops[t];
    this.troops[s] -= send;
    if (tOwner === player) {
      this.troops[t] = Math.min(HEX_CAP, tTr + send);
      this.events.push({ kind: "move", cell: t, player, amount: send });
      return false;
    }
    if (send > tTr) {
      this.owner[t] = player;
      this.troops[t] = Math.min(HEX_CAP, send - tTr);
      this.events.push({ kind: "cap", cell: t, player, amount: send - tTr });
      return t === HEX.cit[player % 2];
    }
    this.troops[t] = tTr - send;
    this.events.push({ kind: "atk", cell: t, player, amount: send });
    return false;
  }

  stepSim(a0: number, a1: number): void {
    if (this.winner) return;
    const first = this.step % 2;
    const acts = [a0, a1];
    const pa = first + 1;
    const pb = 2 - first;
    let captured = 0;
    if (this.apply(pa, acts[first])) captured = pa;
    else if (this.apply(pb, acts[1 - first])) captured = pb;
    // production
    for (let i = 0; i < HEX_N; i++) {
      if (this.owner[i] === 0) continue;
      let p = 0;
      if (i === HEX.cit[0] || i === HEX.cit[1]) p = 1;
      else if (HEX.city[i]) p = this.step % HEX_CITY_PERIOD === 0 ? 1 : 0;
      else p = this.step % HEX_LAND_PERIOD === 0 ? 1 : 0;
      this.troops[i] = Math.min(HEX_CAP, this.troops[i] + p);
    }
    this.step++;
    if (captured) {
      this.winner = captured;
      this.events.push({ kind: "citadel", cell: HEX.cit[captured % 2], player: captured, amount: 0 });
    } else if (this.step >= HEX_MAX_STEPS) {
      const c0 = this.count(1);
      const c1 = this.count(2);
      const t0 = this.total(1);
      const t1 = this.total(2);
      this.winner = c0 > c1 ? 1 : c1 > c0 ? 2 : t0 > t1 ? 1 : t1 > t0 ? 2 : 3; // 3 = draw
    }
  }

  count(p: number): number {
    let c = 0;
    for (let i = 0; i < HEX_N; i++) if (this.owner[i] === p) c++;
    return c;
  }

  total(p: number): number {
    let c = 0;
    for (let i = 0; i < HEX_N; i++) if (this.owner[i] === p) c += this.troops[i];
    return c;
  }
}

function hexHeuristic(sim: HexSim, idx: number): number {
  const me = idx + 1;
  const distEn = HEX.dist[1 - idx];
  const enemyCit = HEX.cit[1 - idx];
  let best = 0;
  let bestScore = 0;
  for (let s = 0; s < HEX_N; s++) {
    if (sim.owner[s] !== me || sim.troops[s] < 2) continue;
    const send = sim.troops[s] >> 1;
    for (let d = 0; d < 6; d++) {
      const t = HEX.nbr[s][d];
      if (t < 0) continue;
      const own = sim.owner[t] === me;
      const tr = sim.troops[t];
      const cap = !own && send > tr;
      const grad = distEn[s] - distEn[t];
      let sc = -1;
      if (t === enemyCit && cap) sc = 1000;
      else if (cap)
        sc =
          50 +
          12 * (sim.owner[t] === 3 - me ? 1 : 0) +
          14 * (HEX.city[t] ? 1 : 0) +
          4 * grad -
          0.6 * tr +
          0.02 * send;
      else if (own && grad > 0) sc = 8 + 3 * grad + 0.05 * send;
      sc += Math.random() * 0.5;
      if (sc > bestScore) {
        bestScore = sc;
        best = 1 + s * 6 + d;
      }
    }
  }
  return best;
}

const HEX_S = 41;
const HEX_CX = 550;
const HEX_CY = 330;
const hexXY = (cell: number): [number, number] => {
  const [q, r] = HEX.cells[cell];
  return [HEX_CX + HEX_S * Math.sqrt(3) * (q + r / 2), HEX_CY + HEX_S * 1.5 * r];
};

class FrontlineHexGame extends StrategyGame {
  private sim = new HexSim();
  private sel: [number, number] = [-1, -1];
  private pendingSel: [number, number] = [-1, -1];
  private pendingSrc: [number, number] = [-1, -1];
  private gfx = new Graphics();
  private overlay = new Graphics();
  private texts: Text[] = [];
  private badges: [CalloutBadge, CalloutBadge] | null = null;
  private objBadge: CalloutBadge | null = null;
  private hint: Text | null = null;
  private legend: Text | null = null;
  private seenOwner: number[] = [];
  private seenTroops: number[] = [];
  private flash: number[] = [];
  private lastSeenStep = -1;

  constructor() {
    super({
      id: "frontline_hex_v2",
      isPvp: true,
      stepMs: 170,
      titleZh: "前线扩土 · 鼠标派兵博弈",
      titleEn: "Frontline Hex · Click-to-March Conquest",
      descZh: "六边形战场上抢地盘：点自己的格子再点相邻格，就派一半兵出征。占领对方王城立刻获胜，时间到了地盘多的人赢。",
      descEn: "A hex-board land grab: click your tile, then a neighbour, to march half its troops. Capture the rival citadel to win instantly, or hold more land at the buzzer.",
      missionZh:
        "先点击你的青色格子（兵数≥2），再点相邻格子：派出一半兵占地或增援。按 Q 选中王城，按 Shift 选中最大兵堆，右键取消选择；点远处的敌格会朝它推进一步。",
      missionEn:
        "Click one of your cyan tiles (2+ troops), then a neighbouring tile to send half its troops. Q selects your citadel, Shift selects your biggest stack, right-click cancels; clicking a far enemy tile marches one step towards it.",
      controlsZh:
        "<span><kbd>🖱️ 左键</kbd> 选格 / 派兵</span><span><kbd>🖱️ 右键</kbd> 取消</span><span><kbd>Q</kbd> 选王城</span><span><kbd>Shift</kbd> 选最大兵堆</span><span><kbd>WASD</kbd> 移动光标 + <kbd>空格</kbd> 点击</span><span><kbd>🎮 左摇杆</kbd> 光标 · <kbd>A</kbd> 点击</span>",
      controlsEn:
        "<span><kbd>🖱️ Left</kbd> select / march</span><span><kbd>🖱️ Right</kbd> cancel</span><span><kbd>Q</kbd> citadel</span><span><kbd>Shift</kbd> biggest stack</span><span><kbd>WASD</kbd> cursor + <kbd>Space</kbd> click</span><span><kbd>🎮 L-stick</kbd> cursor · <kbd>A</kbd> click</span>",
      boardWidth: 1100,
      boardHeight: 640,
    });
  }

  protected build(): void {
    const bgSpr = this.atlas.makeBackdrop("bg_war_room", 1100, 640, 0.96);
    if (bgSpr) {
      this.world.addChild(bgSpr, this.gfx);
    } else {
      const bg = new Graphics();
      bg.roundRect(0, 0, 1100, 640, 22).fill(0x0a1220);
      this.world.addChild(bg, this.gfx);
    }
    for (let i = 0; i < HEX_N; i++) {
      const t = styleText(15, 0xffffff, true, 0x050b18, 3.5);
      const [x, y] = hexXY(i);
      t.position.set(x, y + 3);
      this.texts.push(t);
      this.world.addChild(t);
    }
    this.world.addChild(this.overlay);
    this.badges = [
      new CalloutBadge("1P 你 · 王城", CYAN, 0xecfeff, 11, true),
      new CalloutBadge("AI 对手 · 王城", ROSE, 0xffe4e6, 11, true),
    ];
    this.objBadge = new CalloutBadge("🎯 攻占敌方王城即获胜", GOLD, 0xfef9c3, 11, true);
    this.hint = styleText(15, 0xe2e8f0, true, 0x050b18, 4);
    this.hint.position.set(550, 624);
    this.legend = styleText(12, 0x94a3b8, false, 0x050b18, 3);
    this.legend.anchor.set(0, 0);
    this.legend.position.set(18, 560);
    this.world.addChild(this.badges[0].view, this.badges[1].view, this.objBadge.view, this.hint, this.legend);
  }

  protected simReset(): void {
    this.sim.reset();
    this.sel = [-1, -1];
    this.pendingSel = [-1, -1];
    this.pendingSrc = [-1, -1];
    this.seenOwner = new Array(HEX_N).fill(0);
    this.seenTroops = new Array(HEX_N).fill(0);
    this.flash = new Array(HEX_N).fill(0);
    this.lastSeenStep = -1;
  }

  private cellAt(x: number, y: number): number {
    let best = -1;
    let bd = (HEX_S * 0.98) ** 2;
    for (let i = 0; i < HEX_N; i++) {
      if (HEX.mount[i]) continue;
      const [cx, cy] = hexXY(i);
      const d = (cx - x) ** 2 + (cy - y) ** 2;
      if (d < bd) {
        bd = d;
        best = i;
      }
    }
    return best;
  }

  private hopDir(s: number, target: number): number {
    const dist = new Array<number>(HEX_N).fill(99);
    dist[target] = 0;
    let frontier = [target];
    while (frontier.length) {
      const nxt: number[] = [];
      for (const u of frontier) {
        for (const v of HEX.nbr[u]) {
          if (v >= 0 && dist[v] === 99) {
            dist[v] = dist[u] + 1;
            nxt.push(v);
          }
        }
      }
      frontier = nxt;
    }
    let bd = -1;
    let bv = dist[s];
    for (let d = 0; d < 6; d++) {
      const t = HEX.nbr[s][d];
      if (t >= 0 && dist[t] < bv) {
        bv = dist[t];
        bd = d;
      }
    }
    return bd;
  }

  protected decode(idx: 0 | 1, inp: PlayerInput, mode: PlayMode): number {
    const ai = decodeAi(inp);
    if (ai !== null) return ai;
    void mode;
    const me = idx + 1;
    const sim = this.sim;
    if (inp.secondaryPressed) this.sel[idx] = -1;
    if (inp.skillPressed) this.sel[idx] = HEX.cit[idx];
    if (inp.dashPressed) {
      let b = -1;
      for (let i = 0; i < HEX_N; i++) if (sim.owner[i] === me && (b < 0 || sim.troops[i] > sim.troops[b])) b = i;
      this.sel[idx] = b;
    }
    const click = this.ptr[idx].read(inp);
    if (!click) return 0;
    const c = this.cellAt(click.x, click.y);
    const s = this.sel[idx];
    if (c < 0) {
      this.sel[idx] = -1;
      return 0;
    }
    if (s < 0) {
      this.sel[idx] = sim.owner[c] === me ? c : -1;
      return 0;
    }
    if (c === s) {
      this.sel[idx] = -1;
      return 0;
    }
    let d = HEX.nbr[s].indexOf(c);
    const adjacent = d >= 0;
    if (!adjacent && sim.owner[c] === me) {
      this.sel[idx] = c;
      return 0;
    }
    if (!adjacent) d = this.hopDir(s, c);
    if (d < 0) return 0;
    this.pendingSel[idx] = HEX.nbr[s][d];
    this.pendingSrc[idx] = s;
    return 1 + s * 6 + d;
  }

  protected simStep(a0: number, a1: number): void {
    this.sim.stepSim(a0, a1);
    for (let i = 0; i < 2; i++) {
      const t = this.pendingSel[i];
      const s = this.pendingSrc[i];
      if (t >= 0) {
        if (this.sim.owner[t] === i + 1) this.sel[i] = t;
        else if (this.sim.owner[s] !== i + 1) this.sel[i] = -1;
        this.pendingSel[i] = -1;
      }
      if (this.sel[i] >= 0 && this.sim.owner[this.sel[i]] !== i + 1) this.sel[i] = -1;
    }
  }

  protected heuristic(idx: 0 | 1): number {
    return hexHeuristic(this.sim, idx);
  }

  isDone(): boolean {
    return this.sim.winner !== 0;
  }

  private visibleTo0(): boolean[] {
    const vis = new Array<boolean>(HEX_N).fill(false);
    for (let i = 0; i < HEX_N; i++) {
      if (this.sim.owner[i] !== 1) continue;
      for (let j = 0; j < HEX_N; j++) if (HEX.near2[i][j]) vis[j] = true;
    }
    return vis;
  }

  protected draw(alpha: number, dtSec: number, rctx: RenderContext): void {
    void alpha;
    const zh = rctx.lang === "zh";
    const mode = rctx.mode;
    const sim = this.sim;
    const fog = mode === "solo_ai";
    const vis = fog ? this.visibleTo0() : new Array<boolean>(HEX_N).fill(true);
    if (this.lastSeenStep !== sim.step) {
      for (let i = 0; i < HEX_N; i++) {
        if (vis[i]) {
          this.seenOwner[i] = sim.owner[i];
          this.seenTroops[i] = sim.troops[i];
        }
      }
      this.lastSeenStep = sim.step;
    }
    // ---- events ----
    for (const ev of sim.events) {
      const [x, y] = hexXY(ev.cell);
      if (fog && ev.player === 2 && !vis[ev.cell]) continue;
      const col = ev.player === 1 ? CYAN : ROSE;
      if (ev.kind === "cap") {
        this.vfx.burst(x, y, col, 14, 120);
        this.flash[ev.cell] = 0.5;
        if (ev.player === 1) sfx.pickup();
      } else if (ev.kind === "atk") {
        this.vfx.burst(x, y, 0xf97316, 8, 90);
        this.vfx.popup(x, y - 10, `-${ev.amount}`, 0xfda4af, 13);
        this.flash[ev.cell] = 0.25;
      } else if (ev.kind === "citadel") {
        this.vfx.burst(x, y, GOLD, 40, 260);
        this.vfx.addShake(8);
        this.vfx.popup(x, y - 24, zh ? "👑 王城陷落！" : "👑 CITADEL FALLS!", GOLD, 24);
        this.rumble = [0.8, 0.8];
        sfx.deliver(3);
      }
    }
    sim.events = [];

    // ---- board ----
    const g = this.gfx;
    g.clear();
    const hoverCell = this.ptr[0].hover ? this.cellAt(this.ptr[0].hover.x, this.ptr[0].hover.y) : -1;
    for (let i = 0; i < HEX_N; i++) {
      const [x, y] = hexXY(i);
      const mount = HEX.mount[i];
      const known = vis[i];
      const own = known ? sim.owner[i] : this.seenOwner[i];
      let fill = 0x172036;
      let a = 0.95;
      if (own === 1) fill = 0x0e7490;
      else if (own === 2) fill = 0xbe123c;
      if (!known) a = 0.55;
      // 2.5D extrusion
      g.poly(hexPoly(x, y + 7, HEX_S - 2)).fill({ color: 0x050b18, alpha: 0.9 });
      if (mount) {
        g.poly(hexPoly(x, y, HEX_S - 2)).fill({ color: 0x1e293b, alpha: 1 }).stroke({ color: 0x334155, width: 2 });
        g.poly([x - 20, y + 12, x - 4, y - 18, x + 6, y + 2, x + 14, y - 8, x + 24, y + 12]).fill(0x64748b).stroke({ color: 0x94a3b8, width: 1.5 });
        g.poly([x - 4, y - 18, x - 10, y - 8, x - 1, y - 8]).fill(0xe2e8f0);
        continue;
      }
      const flash = this.flash[i];
      g.poly(hexPoly(x, y, HEX_S - 2))
        .fill({ color: fill, alpha: a })
        .stroke({ color: own === 1 ? 0x67e8f9 : own === 2 ? 0xfda4af : 0x334155, width: own ? 2.4 : 1.6, alpha: known ? 0.95 : 0.5 });
      if (flash > 0) {
        g.poly(hexPoly(x, y, HEX_S - 2)).fill({ color: 0xffffff, alpha: Math.min(0.55, flash) });
        this.flash[i] = Math.max(0, flash - dtSec);
      }
      if (!known) g.poly(hexPoly(x, y, HEX_S - 2)).fill({ color: 0x020617, alpha: 0.45 });
      if (HEX.city[i]) {
        g.rect(x - 11, y - 6, 22, 15).fill(0xfacc15).stroke({ color: 0x713f12, width: 1.5 });
        g.poly([x - 14, y - 6, x, y - 17, x + 14, y - 6]).fill(0xf59e0b).stroke({ color: 0x713f12, width: 1.5 });
      }
      if (i === HEX.cit[0] || i === HEX.cit[1]) {
        const c = i === HEX.cit[0] ? CYAN : ROSE;
        g.rect(x - 15, y - 4, 30, 18).fill(0x0f172a).stroke({ color: c, width: 2.4 });
        g.rect(x - 15, y - 12, 8, 8).fill(c);
        g.rect(x - 4, y - 14, 8, 10).fill(c);
        g.rect(x + 7, y - 12, 8, 8).fill(c);
        g.poly(hexPoly(x, y, HEX_S - 1)).stroke({ color: GOLD, width: 3, alpha: 0.9 });
      }
    }
    // ---- numbers ----
    for (let i = 0; i < HEX_N; i++) {
      const t = this.texts[i];
      if (HEX.mount[i]) {
        t.visible = false;
        continue;
      }
      const known = vis[i];
      const own = known ? sim.owner[i] : this.seenOwner[i];
      const tr = known ? sim.troops[i] : this.seenTroops[i];
      const show = own > 0 || tr > 0;
      t.visible = show;
      if (show) {
        setTextCached(t, known || own === 1 ? `${tr}` : `${tr}?`);
        t.alpha = known ? 1 : 0.55;
        const [x, y] = hexXY(i);
        const cityShift = HEX.city[i] || i === HEX.cit[0] || i === HEX.cit[1] ? 12 : 3;
        t.position.set(x, y + cityShift + (HEX.city[i] ? 4 : 0));
      }
    }
    // ---- selection overlay ----
    const o = this.overlay;
    o.clear();
    const pulse = 0.6 + 0.4 * Math.sin(this.elapsed * 7);
    for (let p = 0; p < 2; p++) {
      if (p === 1 && mode === "solo_ai") continue;
      if (p === 0 && mode === "ai_duo") continue;
      if (p === 1 && mode === "ai_duo") continue;
      const s = this.sel[p];
      if (s < 0) continue;
      const col = p === 0 ? 0x67e8f9 : 0xfda4af;
      const [sx, sy] = hexXY(s);
      o.poly(hexPoly(sx, sy, HEX_S - 1)).stroke({ color: 0xffffff, width: 4, alpha: pulse });
      const send = sim.troops[s] >> 1;
      for (let d = 0; d < 6; d++) {
        const t = HEX.nbr[s][d];
        if (t < 0 || (fog && p === 0 && !vis[t])) {
          if (t >= 0) {
            const [tx, ty] = hexXY(t);
            o.poly(hexPoly(tx, ty, HEX_S - 5)).stroke({ color: col, width: 2, alpha: 0.5 });
          }
          continue;
        }
        const [tx, ty] = hexXY(t);
        const mine = sim.owner[t] === p + 1;
        const wins = !mine && send > sim.troops[t];
        const c2 = mine ? EMERALD : wins ? GOLD : 0xf87171;
        o.poly(hexPoly(tx, ty, HEX_S - 5)).stroke({ color: c2, width: 3, alpha: 0.95 });
        const ax = sx + (tx - sx) * 0.62;
        const ay = sy + (ty - sy) * 0.62;
        o.moveTo(sx + (tx - sx) * 0.3, sy + (ty - sy) * 0.3).lineTo(ax, ay).stroke({ color: c2, width: 3, alpha: 0.9 });
        o.circle(ax, ay, 4.5).fill({ color: c2, alpha: 0.95 });
      }
    }
    if (hoverCell >= 0 && !HEX.mount[hoverCell]) {
      const [hx, hy] = hexXY(hoverCell);
      o.poly(hexPoly(hx, hy, HEX_S - 3)).stroke({ color: 0xe2e8f0, width: 2, alpha: 0.65 });
    }
    for (let p = 0; p < 2; p++) {
      if ((p === 0 && mode === "ai_duo") || (p === 1 && mode !== "coop_2p")) continue;
      if (this.ptr[p].viaKeys) drawCursor(o, this.ptr[p].x, this.ptr[p].y, p === 0 ? CYAN : ROSE);
    }

    // ---- badges ----
    const [x0, y0] = hexXY(HEX.cit[0]);
    const [x1, y1] = hexXY(HEX.cit[1]);
    this.badges![0].setStyle(`${this.who(0, mode, false)} · ${zh ? "王城" : "CITADEL"}`, CYAN, 0xecfeff);
    this.badges![0].view.position.set(x0 + 4, y0 - 52);
    const rivalKnown = !fog || vis[HEX.cit[1]];
    this.badges![1].setStyle(
      `${this.who(1, mode, false)} · ${zh ? "王城" : "CITADEL"}${rivalKnown ? "" : "?"}`,
      ROSE,
      0xffe4e6,
    );
    this.badges![1].view.position.set(x1 - 4, y1 - 52);
    this.objBadge!.setStyle(zh ? "🎯 攻占敌方王城即获胜" : "🎯 CAPTURE RIVAL CITADEL = WIN", GOLD, 0xfef9c3);
    this.objBadge!.view.position.set(x1 - 4, y1 + 62);

    // ---- hint ----
    const s0 = this.sel[0];
    const humanActive = mode !== "ai_duo";
    let hint = "";
    if (sim.winner) hint = "";
    else if (!humanActive) hint = zh ? "AI 对战观战中" : "AI vs AI spectating";
    else if (s0 < 0) hint = zh ? "① 点击你的青色格子（兵数≥2）" : "① Click one of your cyan tiles (2+ troops)";
    else hint = zh ? "② 点击相邻格：派一半兵出击 · 右键取消" : "② Click a neighbour: send half · right-click cancels";
    setTextCached(this.hint!, hint);
    setTextCached(
      this.legend!,
      zh
        ? "🏰 王城 +1兵/步\n🏙 城市 +1兵/2步\n⛰ 山脉 不可通行\n" + (fog ? "🌫 迷雾：只看得到己方周围2格" : "")
        : "🏰 Citadel +1/step\n🏙 City +1/2 steps\n⛰ Mountain blocked\n" + (fog ? "🌫 Fog: only 2 tiles around you" : ""),
    );
  }

  hud(lang: Lang, mode: PlayMode): GameHud {
    const zh = lang === "zh";
    const sim = this.sim;
    const c0 = sim.count(1);
    const c1 = sim.count(2);
    const t0 = sim.total(1);
    const t1 = sim.total(2);
    const done = sim.winner !== 0;
    const w = sim.winner;
    const p1Win = w === 1;
    const rank = !done ? "" : p1Win ? "WIN" : w === 3 ? "TIE" : "GG";
    const byCapture = done && sim.owner[HEX.cit[0]] !== 1 ? true : done && sim.owner[HEX.cit[1]] !== 2;
    const rival = mode === "coop_2p" ? "2P" : zh ? "AI" : "AI";
    let verdict = "";
    if (done) {
      if (byCapture) verdict = p1Win ? (zh ? "你攻占了对方王城！" : "You stormed the rival citadel!") : zh ? `王城失守，${rival}获胜。` : `Your citadel fell. ${rival} wins.`;
      else verdict = p1Win ? (zh ? "时间到，你的地盘更大！" : "Time up — you hold more land!") : w === 3 ? (zh ? "势均力敌，平局。" : "Dead even — a draw.") : zh ? "时间到，对方地盘更大。" : "Time up — the rival holds more land.";
    }
    return mkHud({
      m1Label: zh ? "你的地盘" : "YOUR LAND",
      m1Value: `${c0}/${HEX_N - HEX.mount.filter(Boolean).length}`,
      m1Color: "cyan",
      m2Label: zh ? "对手地盘" : "RIVAL LAND",
      m2Value: `${c1}`,
      m2Color: "rose",
      m3Label: zh ? "总兵力 你:对手" : "TROOPS YOU:RIVAL",
      m3Value: `${t0}:${t1}`,
      m3Color: "gold",
      secondsLeft: ((HEX_MAX_STEPS - sim.step) * this.stepMs) / 1000,
      statusTag: done ? (zh ? "战斗结束" : "BATTLE OVER") : zh ? "前线交战中" : "FRONTLINE ACTIVE",
      done,
      rank,
      verdictText: verdict,
      finalLeftLabel: zh ? "你的地盘 / 兵力" : "Your land / troops",
      finalLeftValue: `${c0} / ${t0}`,
      finalRightLabel: zh ? "对手地盘 / 兵力" : "Rival land / troops",
      finalRightValue: `${c1} / ${t1}`,
      baselineScore: c0 * 10 + Math.floor(t0 / 10) + (p1Win ? 200 : 0),
    });
  }
}



// ============================================================================
// 2. coop_bastion_td_v2 (Co-op Mouse-Click Elemental Tower Defense)
// ============================================================================
class CoopBastionTdGame implements ArcadeGameModule {
  id = "coop_bastion_td_v2";
  family = "strategy" as const;
  dimension = "2.5D" as const;
  isPvp = false;
  stepMs = 100;
  boardWidth = 860;
  boardHeight = 520;

  titleZh = "双人冰火塔防 · 鼠标建塔";
  titleEn = "Co-op Bastion TD · Ice & Fire";
  descZh = "双人元素联防！1P点鼠标造【寒冰减速塔】，2P造【烈焰炮塔】对减速目标造成 2 倍元素暴击，守住右端堡垒！";
  descEn = "2P Elemental Tower Defense! P1 places Frost Slow Towers with Mouse Click; P2 builds Flame Cannons dealing 2x combo damage to chilled waves!";
  missionZh = "玩法：用【鼠标左键】直接点击路径旁的深蓝基座（或按 WASD 移光标 + 空格）建造【❄️寒冰塔】减速敌人！AI 队友会建【🔥烈焰塔】触发 2 倍冰火暴击！";
  missionEn = "Left-click empty pads next to the path to build ❄️ Frost Towers that slow waves; your partner builds 🔥 Flame Towers for 2x elemental crits!";
  controlsZh = '<span><kbd>鼠标左键</kbd>/<kbd>Space</kbd>/<kbd>🎮A</kbd> 建造元素塔</span><span><kbd>WASD</kbd>/<kbd>🎮左摇杆</kbd> 移光标</span>';
  controlsEn = '<span><kbd>Left-Click</kbd>/<kbd>Space</kbd> Build Tower</span><span><kbd>WASD</kbd>/<kbd>🎮L-Stick</kbd> Move Cursor</span>';

  private readonly path: Array<[number, number]> = [[40, 260], [220, 260], [220, 120], [460, 120], [460, 390], [680, 390], [680, 250], [820, 250]];
  private readonly pads: Array<[number, number]> = [
    [130, 180], [130, 340], [310, 195], [370, 60], [370, 260], [560, 220], [560, 455], [750, 320],
  ];

  private root!: Container;
  private gfx = new Graphics();
  private vfx = new VfxManager();
  private towerSpr: Sprite[] = [];
  private fortSpr!: Sprite;
  private padType = [0, 0, 0, 0, 0, 0, 0, 0]; // 0 empty, 1 ice, 2 fire
  private enemies: Array<{ seg: number; t: number; x: number; y: number; hp: number; chill: number }> = [];
  private gold = [70, 70];
  private baseHp = 20;
  private kills = 0;
  private score = 0;
  private stepCount = 0;
  private maxSteps = 520;
  private rumble: [number, number] = [0, 0];
  private ctx!: GameInitContext;

  init(ctx: GameInitContext): void {
    this.ctx = ctx;
    this.root = ctx.root;
    const bg = ctx.atlas.makeBackdrop("bg_bastion_td", this.boardWidth, this.boardHeight, 0.96);
    if (bg) this.root.addChild(bg);
    this.root.addChild(this.gfx, this.vfx.container);
    this.fortSpr = new Sprite(ctx.atlas.tex("base_depot"));
    this.fortSpr.anchor.set(0.5); this.fortSpr.width = 76; this.fortSpr.height = 76;
    this.fortSpr.position.set(814, 250);
    this.root.addChild(this.fortSpr);
    this.towerSpr = this.pads.map(([px, py]) => {
      const sp = new Sprite(ctx.atlas.tex("tower_ice"));
      sp.anchor.set(0.5); sp.width = 56; sp.height = 56; sp.position.set(px, py); sp.visible = false;
      this.root.addChild(sp);
      return sp;
    });
    const bb = new CalloutBadge("🏰 守护堡垒", GOLD, 0xfef9c3, 11, false);
    bb.view.position.set(790, 195);
    this.root.addChild(bb.view);
    this.restart();
  }

  restart(): void {
    this.padType = [0, 0, 0, 0, 0, 0, 0, 0];
    this.enemies = [];
    this.gold = [75, 75];
    this.baseHp = 20;
    this.kills = 0;
    this.score = 0;
    this.stepCount = 0;
    this.vfx.clear();
  }

  private tryBuild(player: 0 | 1, bx: number, by: number): void {
    if (this.gold[player] < 40) return;
    let best = -1, bestD = 72;
    for (let i = 0; i < this.pads.length; i++) {
      if (this.padType[i] !== 0) continue;
      const d = Math.hypot(this.pads[i][0] - bx, this.pads[i][1] - by);
      if (d < bestD) { bestD = d; best = i; }
    }
    if (best >= 0) {
      this.padType[best] = player === 0 ? 1 : 2;
      this.gold[player] -= 40;
      this.towerSpr[best].texture = this.ctx.atlas.tex(player === 0 ? "tower_ice" : "tower_fire");
      this.towerSpr[best].visible = true;
      sfx.pickup();
      this.vfx.burst(this.pads[best][0], this.pads[best][1], player === 0 ? CYAN : 0xf97316, 12, 130);
    }
  }

  step(p0: PlayerInput, p1: PlayerInput): void {
    if (this.isDone()) return;
    if (p0.clickBoardX !== null && p0.clickBoardY !== null) this.tryBuild(0, p0.clickBoardX, p0.clickBoardY);
    else if (p0.primaryPressed && p0.aimBoardX !== null && p0.aimBoardY !== null) this.tryBuild(0, p0.aimBoardX, p0.aimBoardY);
    if (p1.clickBoardX !== null && p1.clickBoardY !== null) this.tryBuild(1, p1.clickBoardX, p1.clickBoardY);

    if (this.stepCount % 16 === 0) {
      this.enemies.push({ seg: 0, t: 0, x: this.path[0][0], y: this.path[0][1], hp: 48 + Math.floor(this.stepCount * 0.14), chill: 0 });
    }
    this.gold[0] += 0.9; this.gold[1] += 0.9;

    // Towers shoot
    if (this.stepCount % 4 === 0) {
      for (let i = 0; i < this.pads.length; i++) {
        const typ = this.padType[i];
        if (typ === 0) continue;
        const [tx, ty] = this.pads[i];
        const target = this.enemies.find((e) => Math.hypot(e.x - tx, e.y - ty) < 165);
        if (!target) continue;
        if (typ === 1) {
          target.hp -= 10; target.chill = 25;
        } else {
          const crit = target.chill > 0;
          target.hp -= crit ? 34 : 18;
          if (crit) this.score += 1;
        }
      }
    }

    const alive: typeof this.enemies = [];
    for (const e of this.enemies) {
      if (e.hp <= 0) {
        this.kills += 1; this.score += 12; this.gold[0] += 8; this.gold[1] += 8;
        this.vfx.burst(e.x, e.y, GOLD, 8, 100);
        continue;
      }
      e.chill = Math.max(0, e.chill - 1);
      const a = this.path[e.seg], b = this.path[e.seg + 1];
      const segL = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1;
      e.t += (e.chill > 0 ? 5.5 : 10.5) / segL;
      while (e.t >= 1 && e.seg < this.path.length - 2) { e.t -= 1; e.seg += 1; }
      if (e.t >= 1 && e.seg >= this.path.length - 2) {
        this.baseHp = Math.max(0, this.baseHp - 1); this.score -= 5; this.rumble = [0.4, 0.4];
        continue;
      }
      const pA = this.path[e.seg], pB = this.path[e.seg + 1];
      e.x = pA[0] + (pB[0] - pA[0]) * e.t;
      e.y = pA[1] + (pB[1] - pA[1]) * e.t;
      alive.push(e);
    }
    this.enemies = alive;
    this.stepCount += 1;
  }

  aiInput(idx: 0 | 1): PlayerInput {
    const inp = emptyInput();
    if (this.gold[idx] >= 42) {
      const order = idx === 0 ? [0, 2, 4, 6] : [1, 3, 5, 7];
      const slot = order.find((k) => this.padType[k] === 0) ?? this.padType.findIndex((t) => t === 0);
      if (slot >= 0) { inp.clickBoardX = this.pads[slot][0]; inp.clickBoardY = this.pads[slot][1]; }
    }
    return inp;
  }

  render(_alpha: number, dtSec: number): void {
    const g = this.gfx;
    g.clear();
    this.vfx.update(dtSec);

    g.roundRect(0, 0, this.boardWidth, this.boardHeight, 12).stroke({ color: 0x38bdf8, width: 2.5, alpha: 0.35 });
    g.moveTo(this.path[0][0], this.path[0][1]);
    for (let i = 1; i < this.path.length; i++) g.lineTo(this.path[i][0], this.path[i][1]);
    g.stroke({ color: 0x0f172a, width: 46, alpha: 0.72, join: "round", cap: "round" });
    g.moveTo(this.path[0][0], this.path[0][1]);
    for (let i = 1; i < this.path.length; i++) g.lineTo(this.path[i][0], this.path[i][1]);
    g.stroke({ color: 0x38bdf8, width: 3, alpha: 0.45, join: "round" });

    for (let i = 0; i < this.pads.length; i++) {
      const [px, py] = this.pads[i];
      const typ = this.padType[i];
      g.circle(px, py, 25).fill({ color: typ === 0 ? 0x172554 : typ === 1 ? 0x0e7490 : 0x9a3412, alpha: 0.85 }).stroke({ color: typ === 0 ? 0x38bdf8 : GOLD, width: 2.5 });
      this.towerSpr[i].visible = typ > 0;
    }
    for (const e of this.enemies) {
      g.circle(e.x, e.y, 16).fill({ color: e.chill > 0 ? CYAN : ROSE, alpha: 0.25 });
      g.circle(e.x, e.y, 12).fill(e.chill > 0 ? CYAN : ROSE).stroke({ color: 0xffffff, width: 2 });
    }
  }

  hud(lang: Lang): GameHud {
    const zh = lang === "zh";
    const done = this.isDone();
    return {
      m1Label: zh ? "塔防得分" : "TD SCORE",
      m1Value: `${Math.round(this.score)}`,
      m1Color: "gold",
      m2Label: zh ? "1P 金币 / 击杀" : "GOLD / KILLS",
      m2Value: `${Math.floor(this.gold[0])}g / ${this.kills}`,
      m2Color: "cyan",
      m3Label: zh ? "堡垒生命" : "BASTION HP",
      m3Value: `${this.baseHp}/20`,
      m3Color: this.baseHp < 8 ? "rose" : "emerald",
      secondsLeft: Math.max(0, Math.ceil(((this.maxSteps - this.stepCount) * this.stepMs) / 1000)),
      statusTag: zh ? "点击蓝圈造冰塔(40g) · 冰火2倍暴击" : "Click Pad to Build Frost (40g)",
      done,
      rank: this.score >= 280 ? "S" : this.score >= 180 ? "A" : this.score >= 90 ? "B" : "C",
      verdictText: zh ? `成功拦截 ${this.kills} 名入侵者！` : `Defeated ${this.kills} invaders!`,
      finalLeftLabel: zh ? "总得分" : "Score",
      finalLeftValue: `${Math.round(this.score)}`,
      finalRightLabel: zh ? "堡垒剩余血量" : "Bastion HP",
      finalRightValue: `${this.baseHp}/20`,
      baselineScore: this.score,
    };
  }

  isDone(): boolean { return this.baseHp <= 0 || this.stepCount >= this.maxSteps; }
  consumeRumble(): [number, number] { const r = this.rumble; this.rumble = [0, 0]; return r; }
  setVisible(v: boolean): void { this.root.visible = v; }
  destroy(): void { this.vfx.clear(); this.root.removeChildren(); }
}

// ============================================================================
// 3. shepherd_pasture_v2 (Co-op Boids Flock Herding)
// ============================================================================
class ShepherdPastureGame implements ArcadeGameModule {
  id = "shepherd_pasture_v2";
  family = "strategy" as const;
  dimension = "2.5D" as const;
  isPvp = false;
  stepMs = 40;
  boardWidth = 840;
  boardHeight = 560;

  titleZh = "双犬牧羊 · Boids 羊群驱赶";
  titleEn = "Shepherd Pasture · Boids Herding";
  descZh = "两只牧羊犬配合包抄 10 只集群算法羊群！点击或移动包夹把白羊和金羊(+30)赶进右侧金色羊圈！";
  descEn = "Two sheepdogs flank a 10-sheep Boids flock! Herd white & Golden Sheep (+30) into the right-side Golden Corral!";
  missionZh = "玩法：WASD 或【鼠标左键点选】移动你的青色牧羊犬，绕到羊群左侧把它们赶入最右【金色羊圈】！按【空格】汪汪吠叫发出强力驱赶波！";
  missionEn = "Steer your Cyan Sheepdog with WASD or Mouse Click behind the flock to herd them into the Right Gold Corral! Press [Space] to Bark-push!";
  controlsZh = '<span><kbd>WASD</kbd>/<kbd>鼠标点击</kbd>/<kbd>🎮左摇杆</kbd> 牧羊走位</span><span><kbd>Space</kbd>/<kbd>🎮A</kbd> 强力吠叫驱赶</span>';
  controlsEn = '<span><kbd>WASD</kbd>/<kbd>Click</kbd> Move Dog</span><span><kbd>Space</kbd>/<kbd>🎮A</kbd> Bark Push</span>';

  private root!: Container;
  private gfx = new Graphics();
  private vfx = new VfxManager();
  private sheepSpr: Sprite[] = [];
  private dogSpr: Sprite[] = [];
  private badges: CalloutBadge[] = [];

  private dogs = [[160, 200], [160, 360]];
  private sheep: Array<{ x: number; y: number; vx: number; vy: number; gold: boolean; penned: boolean }> = [];
  private penned = 0;
  private score = 0;
  private stepCount = 0;
  private maxSteps = 1200;
  private rumble: [number, number] = [0, 0];

  init(ctx: GameInitContext): void {
    this.root = ctx.root;
    const bg = ctx.atlas.makeBackdrop("bg_pasture", this.boardWidth, this.boardHeight, 0.96);
    if (bg) this.root.addChild(bg);
    this.root.addChild(this.gfx, this.vfx.container);
    this.sheepSpr = Array.from({ length: 10 }, (_, i) => {
      const sp = new Sprite(ctx.atlas.tex(i < 2 ? "sheep_gold" : "sheep_white"));
      sp.anchor.set(0.5); sp.width = 44; sp.height = 44;
      this.root.addChild(sp);
      return sp;
    });
    this.dogSpr = [new Sprite(ctx.atlas.tex("hero_dog_p1")), new Sprite(ctx.atlas.tex("hero_dog_p2"))];
    for (const d of this.dogSpr) { d.anchor.set(0.5); d.width = 56; d.height = 56; this.root.addChild(d); }
    this.badges = [
      new CalloutBadge("1P 牧羊犬", CYAN, 0xecfeff, 11, true),
      new CalloutBadge("AI 牧羊犬", ROSE, 0xffe4e6, 11, true),
      new CalloutBadge("🏡 羊圈 (+15/金+30)", GOLD, 0xfef9c3, 11, false),
    ];
    for (const b of this.badges) this.root.addChild(b.view);
    this.badges[2].view.position.set(745, 76);
    this.restart();
  }

  restart(): void {
    this.dogs = [[150, 190], [150, 370]];
    this.sheep = Array.from({ length: 10 }, (_, i) => ({
      x: 240 + (i % 5) * 65,
      y: 160 + Math.floor(i / 5) * 210 + (Math.random() - 0.5) * 40,
      vx: 0, vy: 0, gold: i < 2, penned: false,
    }));
    this.penned = 0;
    this.score = 0;
    this.stepCount = 0;
    this.vfx.clear();
  }

  step(p0: PlayerInput, p1: PlayerInput): void {
    if (this.isDone()) return;
    const inputs = [p0, p1];
    const bark = [p0.primaryPressed || p0.primary, p1.primaryPressed || p1.primary];
    for (let i = 0; i < 2; i++) {
      let mx = inputs[i].moveX, my = inputs[i].moveY;
      const aimX = inputs[i].aimBoardX;
      const aimY = inputs[i].aimBoardY;
      if (Math.hypot(mx, my) < 0.15 && aimX !== null && aimY !== null && i === 0) {
        const dx = aimX - this.dogs[0][0], dy = aimY - this.dogs[0][1];
        const d = Math.hypot(dx, dy);
        if (d > 14) { mx = dx / d; my = dy / d; }
      }
      this.dogs[i][0] = Math.max(24, Math.min(816, this.dogs[i][0] + mx * 6.5));
      this.dogs[i][1] = Math.max(24, Math.min(536, this.dogs[i][1] + my * 6.5));
    }

    for (const s of this.sheep) {
      if (s.penned) continue;
      let fx = 0, fy = 0;
      for (let d = 0; d < 2; d++) {
        const dx = s.x - this.dogs[d][0], dy = s.y - this.dogs[d][1];
        const dist = Math.hypot(dx, dy) || 1;
        const rad = bark[d] ? 190 : 140;
        if (dist < rad) {
          const f = ((rad - dist) / rad) * (bark[d] ? 9.5 : 5.5);
          fx += (dx / dist) * f; fy += (dy / dist) * f;
        }
      }
      // Gentle cohesion with unpenned neighbors
      let cx = 0, cy = 0, cnt = 0;
      for (const o of this.sheep) {
        if (o === s || o.penned) continue;
        const d = Math.hypot(o.x - s.x, o.y - s.y);
        if (d < 90 && d > 1) {
          cx += o.x; cy += o.y; cnt++;
          if (d < 34) { fx -= ((o.x - s.x) / d) * 1.6; fy -= ((o.y - s.y) / d) * 1.6; }
        }
      }
      if (cnt > 0) { fx += (cx / cnt - s.x) * 0.012; fy += (cy / cnt - s.y) * 0.012; }
      s.vx = (s.vx + fx) * 0.86;
      s.vy = (s.vy + fy) * 0.86;
      s.x = Math.max(26, Math.min(810, s.x + s.vx));
      s.y = Math.max(26, Math.min(534, s.y + s.vy));

      if (s.x > 680 && s.y > 110 && s.y < 450) {
        s.penned = true; this.penned += 1;
        const pts = s.gold ? 30 : 15;
        this.score += pts; this.rumble = [0.4, 0.4]; sfx.deliver(s.gold ? 3 : 1);
        this.vfx.burst(s.x, s.y, s.gold ? GOLD : EMERALD, 14, 150);
        this.vfx.popup(s.x - 30, s.y - 16, `+${pts} 🐑`, s.gold ? GOLD : EMERALD, 16);
      }
    }
    this.stepCount += 1;
  }

  aiInput(idx: 0 | 1): PlayerInput {
    const inp = emptyInput();
    const target = this.sheep.find((s, i) => !s.penned && (idx === 0 ? i % 2 === 0 : i % 2 === 1))
      ?? this.sheep.find((s) => !s.penned);
    if (!target) return inp;
    // Position behind sheep along vector from pen (740, 280)
    const dx = target.x - 740, dy = target.y - 280, d = Math.hypot(dx, dy) || 1;
    const gx = target.x + (dx / d) * 65, gy = target.y + (dy / d) * 65;
    const mx = gx - this.dogs[idx][0], my = gy - this.dogs[idx][1], ml = Math.hypot(mx, my) || 1;
    inp.moveX = mx / ml; inp.moveY = my / ml;
    inp.primary = Math.hypot(target.x - this.dogs[idx][0], target.y - this.dogs[idx][1]) < 120;
    return inp;
  }

  render(_alpha: number, dtSec: number, rctx: RenderContext): void {
    const g = this.gfx;
    g.clear();
    this.vfx.update(dtSec);

    g.roundRect(0, 0, this.boardWidth, this.boardHeight, 12).stroke({ color: 0x84cc16, width: 4, alpha: 0.45 });
    // Right Golden Corral
    g.roundRect(680, 110, 144, 340, 12).fill({ color: GOLD, alpha: 0.20 }).stroke({ color: GOLD, width: 4 });

    for (let i = 0; i < this.sheep.length; i++) {
      const s = this.sheep[i];
      g.ellipse(s.x, s.y + 13, 15, 6).fill({ color: 0x052e16, alpha: 0.4 });
      this.sheepSpr[i].position.set(s.x, s.y);
      this.sheepSpr[i].alpha = s.penned ? 0.55 : 1;
    }
    for (let i = 0; i < 2; i++) {
      const col = i === 0 ? CYAN : ROSE;
      g.ellipse(this.dogs[i][0], this.dogs[i][1] + 15, 18, 7).fill({ color: 0x052e16, alpha: 0.45 });
      g.ellipse(this.dogs[i][0], this.dogs[i][1] + 15, 21, 9).stroke({ color: col, width: 2.2 });
      this.dogSpr[i].position.set(this.dogs[i][0], this.dogs[i][1]);
      this.badges[i].setStyle(i === 0 ? (rctx.lang === "zh" ? "1P 牧羊犬" : "1P DOG") : (rctx.lang === "zh" ? "AI 牧羊犬" : "AI DOG"), col, 0xf8fafc);
      this.badges[i].view.position.set(this.dogs[i][0], this.dogs[i][1] - 34);
    }
  }

  hud(lang: Lang): GameHud {
    const zh = lang === "zh";
    const done = this.isDone();
    return {
      m1Label: zh ? "牧羊得分" : "HERD SCORE",
      m1Value: `${this.score}`,
      m1Color: "gold",
      m2Label: zh ? "已入圈羊只" : "PENNED",
      m2Value: `${this.penned}/10`,
      m2Color: "emerald",
      m3Label: zh ? "剩余羊只" : "FREE SHEEP",
      m3Value: `${10 - this.penned}`,
      m3Color: "cyan",
      secondsLeft: Math.max(0, Math.ceil(((this.maxSteps - this.stepCount) * this.stepMs) / 1000)),
      statusTag: zh ? "包抄羊群赶入右侧金色羊圈" : "Flank & Herd to Right Corral",
      done,
      rank: this.penned === 10 ? "S" : this.penned >= 7 ? "A" : this.penned >= 4 ? "B" : "C",
      verdictText: zh ? `成功牧回 ${this.penned}/10 只羊！` : `Herded ${this.penned}/10 sheep!`,
      finalLeftLabel: zh ? "总得分" : "Score",
      finalLeftValue: `${this.score}`,
      finalRightLabel: zh ? "入圈数" : "Penned",
      finalRightValue: `${this.penned}/10`,
      baselineScore: this.score,
    };
  }

  isDone(): boolean { return this.penned >= 10 || this.stepCount >= this.maxSteps; }
  consumeRumble(): [number, number] { const r = this.rumble; this.rumble = [0, 0]; return r; }
  setVisible(v: boolean): void { this.root.visible = v; }
  destroy(): void { this.vfx.clear(); this.root.removeChildren(); }
}

// ============================================================================
// 4. drone_swarm_cmd_v2 (1v1 PvP RTS Drone Squad Micro)
// ============================================================================
class DroneSwarmCmdGame implements ArcadeGameModule {
  id = "drone_swarm_cmd_v2";
  family = "strategy" as const;
  dimension = "2.5D" as const;
  isPvp = true;
  stepMs = 40;
  boardWidth = 880;
  boardHeight = 512;

  titleZh = "蜂群微操 · 1v1 RTS 指挥官";
  titleEn = "Drone Swarm Cmd · 1v1 RTS Micro";
  descZh = "即时战略微操对决！鼠标左键点地指挥 4 架青色无人机编队拉扯，右键开【群体护盾】，Q 键【集火齐射】歼灭红方蜂群！";
  descEn = "1v1 RTS Squad Micro! Left-click to rally your 4 Cyan drones, Right-click for Squad Shield, Q for Focus-Fire volley!";
  missionZh = "玩法：用【鼠标左键】点击地图指挥你的 4 架青色无人机编队移动/风筝拉扯（射程内自动开火），按【右键】切换群体护盾，按【Q/空格】开启集火暴击秒杀红方！";
  missionEn = "Left-click anywhere to move/kite your 4 Cyan drones (auto-fire in range), [R-Click] toggles Energy Shield, [Space/Q] triggers Focus-Fire burst!";
  controlsZh = '<span><kbd>鼠标左键</kbd>/<kbd>WASD</kbd> 编队移动</span><span><kbd>右键</kbd>/<kbd>🎮B</kbd> 群体护盾</span><span><kbd>Space</kbd>/<kbd>Q</kbd>/<kbd>🎮A</kbd> 集火暴击</span>';
  controlsEn = '<span><kbd>Left-Click</kbd>/<kbd>WASD</kbd> Rally Squad</span><span><kbd>R-Click</kbd> Energy Shield</span><span><kbd>Space</kbd>/<kbd>Q</kbd> Focus Fire</span>';

  private root!: Container;
  private gfx = new Graphics();
  private vfx = new VfxManager();
  private droneSpr: Sprite[] = [];
  private drones: Array<{ x: number; y: number; hp: number; team: 0 | 1; cd: number }> = [];
  private tgt = [[150, 256], [730, 256]];
  private shield = [false, false];
  private energy = [100, 100];
  private focusT = [0, 0];
  private focusCd = [0, 0];
  private lasers: Array<{ x1: number; y1: number; x2: number; y2: number; col: number }> = [];
  private stepCount = 0;
  private maxSteps = 1200;
  private rumble: [number, number] = [0, 0];

  init(ctx: GameInitContext): void {
    this.root = ctx.root;
    const bg = ctx.atlas.makeBackdrop("bg_war_room", this.boardWidth, this.boardHeight, 0.96);
    if (bg) this.root.addChild(bg);
    this.root.addChild(this.gfx, this.vfx.container);
    this.droneSpr = Array.from({ length: 8 }, (_, idx) => {
      const sp = new Sprite(ctx.atlas.tex(idx < 4 ? "swarm_drone_p1" : "swarm_drone_p2"));
      sp.anchor.set(0.5); sp.width = 42; sp.height = 42;
      this.root.addChild(sp);
      return sp;
    });
    this.restart();
  }

  restart(): void {
    const offs = [[-28, -42], [28, -42], [-28, 42], [28, 42]];
    this.drones = [
      ...offs.map(([ox, oy]) => ({ x: 140 + ox, y: 256 + oy, hp: 100, team: 0 as const, cd: 0 })),
      ...offs.map(([ox, oy]) => ({ x: 740 + ox, y: 256 + oy, hp: 100, team: 1 as const, cd: 0 })),
    ];
    this.tgt = [[140, 256], [740, 256]];
    this.shield = [false, false];
    this.energy = [100, 100];
    this.focusT = [0, 0];
    this.focusCd = [0, 0];
    this.lasers = [];
    this.stepCount = 0;
    this.vfx.clear();
  }

  step(p0: PlayerInput, p1: PlayerInput): void {
    if (this.isDone()) return;
    const inputs = [p0, p1];
    this.lasers = [];
    for (let t = 0; t < 2; t++) {
      const clickX = inputs[t].clickBoardX;
      const clickY = inputs[t].clickBoardY;
      if (clickX !== null && clickY !== null) {
        this.tgt[t] = [clickX, clickY];
      } else if (Math.hypot(inputs[t].moveX, inputs[t].moveY) > 0.2) {
        this.tgt[t] = [
          Math.max(40, Math.min(840, this.tgt[t][0] + inputs[t].moveX * 14)),
          Math.max(40, Math.min(472, this.tgt[t][1] + inputs[t].moveY * 14)),
        ];
      }
      if (inputs[t].secondaryPressed && (this.shield[t] || this.energy[t] >= 25)) {
        this.shield[t] = !this.shield[t]; sfx.switchFlip();
      }
      if ((inputs[t].primaryPressed || inputs[t].skillPressed) && this.focusCd[t] === 0) {
        this.focusT[t] = 55; this.focusCd[t] = 150; sfx.laser();
      }
      this.energy[t] = this.shield[t] ? Math.max(0, this.energy[t] - 1.6) : Math.min(100, this.energy[t] + 0.7);
      if (this.energy[t] <= 0) this.shield[t] = false;
      this.focusT[t] = Math.max(0, this.focusT[t] - 1);
      this.focusCd[t] = Math.max(0, this.focusCd[t] - 1);
    }

    const offs = [[-26, -36], [26, -36], [-26, 36], [26, 36]];
    for (let i = 0; i < this.drones.length; i++) {
      const d = this.drones[i];
      if (d.hp <= 0) continue;
      const slot = i % 4;
      const gx = this.tgt[d.team][0] + offs[slot][0], gy = this.tgt[d.team][1] + offs[slot][1];
      const dx = gx - d.x, dy = gy - d.y, dist = Math.hypot(dx, dy);
      if (dist > 4) { d.x += (dx / dist) * 4.5; d.y += (dy / dist) * 4.5; }
      d.cd = Math.max(0, d.cd - 1);
      if (d.cd === 0) {
        let best = null as (typeof d) | null, bestD = 220;
        for (const e of this.drones) {
          if (e.team === d.team || e.hp <= 0) continue;
          const ed = Math.hypot(e.x - d.x, e.y - d.y);
          if (ed < bestD) { bestD = ed; best = e; }
        }
        if (best) {
          const base = this.focusT[d.team] > 0 ? 15 : 8;
          const dmg = this.shield[best.team] ? base * 0.45 : base;
          best.hp = Math.max(0, best.hp - dmg);
          d.cd = 12;
          this.lasers.push({ x1: d.x, y1: d.y, x2: best.x, y2: best.y, col: d.team === 0 ? CYAN : ROSE });
          if (best.hp <= 0) {
            this.rumble[best.team] = 0.5; sfx.explosion();
            this.vfx.burst(best.x, best.y, GOLD, 14, 150);
          }
        }
      }
    }
    this.stepCount += 1;
  }

  aiInput(idx: 0 | 1): PlayerInput {
    const inp = emptyInput();
    const mine = this.drones.filter((d) => d.team === idx && d.hp > 0);
    const foes = this.drones.filter((d) => d.team !== idx && d.hp > 0);
    if (mine.length === 0 || foes.length === 0) return inp;
    const mx = mine.reduce((a, d) => a + d.x, 0) / mine.length;
    const my = mine.reduce((a, d) => a + d.y, 0) / mine.length;
    const fx = foes[0].x, fy = foes[0].y;
    const dx = mx - fx, dy = my - fy, dist = Math.hypot(dx, dy) || 1;
    inp.clickBoardX = Math.max(50, Math.min(830, fx + (dx / dist) * 155));
    inp.clickBoardY = Math.max(50, Math.min(460, fy + (dy / dist) * 155));
    if (dist < 240 && this.focusCd[idx] === 0) { inp.primary = true; inp.primaryPressed = true; }
    if (dist < 220 && !this.shield[idx] && this.energy[idx] > 45) inp.secondaryPressed = true;
    return inp;
  }

  render(_alpha: number, dtSec: number): void {
    const g = this.gfx;
    g.clear();
    this.vfx.update(dtSec);

    g.roundRect(0, 0, this.boardWidth, this.boardHeight, 12).stroke({ color: 0x38bdf8, width: 2.5, alpha: 0.4 });
    // Rally points
    g.circle(this.tgt[0][0], this.tgt[0][1], 16).stroke({ color: CYAN, width: 2.5, alpha: 0.7 });
    g.circle(this.tgt[1][0], this.tgt[1][1], 16).stroke({ color: ROSE, width: 2, alpha: 0.4 });
    for (const l of this.lasers) {
      g.moveTo(l.x1, l.y1).lineTo(l.x2, l.y2).stroke({ color: l.col, width: 7, alpha: 0.3 });
      g.moveTo(l.x1, l.y1).lineTo(l.x2, l.y2).stroke({ color: 0xffffff, width: 2.5 });
    }
    for (let i = 0; i < this.drones.length; i++) {
      const d = this.drones[i];
      const sp = this.droneSpr[i];
      sp.visible = d.hp > 0;
      if (d.hp <= 0) continue;
      sp.position.set(d.x, d.y);
      if (this.shield[d.team]) g.circle(d.x, d.y, 23).fill({ color: GOLD, alpha: 0.14 }).stroke({ color: GOLD, width: 2.5, alpha: 0.88 });
      g.rect(d.x - 16, d.y - 25, 32, 4).fill(0x0f172a);
      g.rect(d.x - 16, d.y - 25, 32 * (d.hp / 100), 4).fill(EMERALD);
    }
  }

  private aliveCount(team: 0 | 1): number { return this.drones.filter((d) => d.team === team && d.hp > 0).length; }
  private teamHp(team: 0 | 1): number { return this.drones.filter((d) => d.team === team).reduce((a, d) => a + d.hp, 0); }

  hud(lang: Lang): GameHud {
    const zh = lang === "zh";
    const a0 = this.aliveCount(0), a1 = this.aliveCount(1);
    const h0 = Math.round(this.teamHp(0)), h1 = Math.round(this.teamHp(1));
    const done = this.isDone();
    const win = h0 > h1;
    return {
      m1Label: zh ? "我方蜂群" : "YOUR SQUAD",
      m1Value: `${a0}/4 (${h0}HP)`,
      m1Color: "cyan",
      m2Label: zh ? "敌方蜂群" : "RIVAL SQUAD",
      m2Value: `${a1}/4 (${h1}HP)`,
      m2Color: "rose",
      m3Label: zh ? "护盾能量" : "SHIELD EN",
      m3Value: `${Math.round(this.energy[0])}%`,
      m3Color: "gold",
      secondsLeft: Math.max(0, Math.ceil(((this.maxSteps - this.stepCount) * this.stepMs) / 1000)),
      statusTag: this.focusT[0] > 0 ? (zh ? "🔥 集火齐射激活!" : "🔥 FOCUS FIRE!") : (zh ? "左键调遣编队 · 右键护盾 · Q集火" : "Click Move · R-Click Shield · Q Focus"),
      done,
      rank: !done ? "" : win ? "WIN" : h0 === h1 ? "TIE" : "GG",
      verdictText: win ? (zh ? "蜂群微操大师完胜！" : "RTS Commander Victory!") : (zh ? "红方蜂群获胜" : "Rival swarm won."),
      finalLeftLabel: zh ? "我方剩余血量" : "Your HP",
      finalLeftValue: `${h0}`,
      finalRightLabel: zh ? "敌方剩余血量" : "Rival HP",
      finalRightValue: `${h1}`,
      baselineScore: h0 - h1,
    };
  }

  isDone(): boolean { return this.aliveCount(0) === 0 || this.aliveCount(1) === 0 || this.stepCount >= this.maxSteps; }
  consumeRumble(): [number, number] { const r = this.rumble; this.rumble = [0, 0]; return r; }
  setVisible(v: boolean): void { this.root.visible = v; }
  destroy(): void { this.vfx.clear(); this.root.removeChildren(); }
}

export const GAMES: ArcadeGameModule[] = [
  new FrontlineHexGame(),
  new CoopBastionTdGame(),
  new ShepherdPastureGame(),
  new DroneSwarmCmdGame(),
];
