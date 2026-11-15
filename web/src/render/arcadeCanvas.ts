/**
 * Unified PixiJS v8 Arcade Controller:
 * - Single persistent WebGL/WebGPU Application
 * - Instant switching between Conveyor Workshop & Crossbar Couriers
 * - 3 Play Modes: 1P + Smart AI Partner | 2P Couch Co-op | AI Duo Showcase
 * - Responsive input buffering + 60fps interpolated Ticker loop + S/A/B/C Rank Evaluation
 */

import { Application } from "pixi.js";
import { sfx } from "../audio/sfx";
import {
  ACTION_DOWN,
  ACTION_INTERACT,
  ACTION_LEFT,
  ACTION_NOOP,
  ACTION_RIGHT,
  ACTION_UP,
  chooseWorkshopPartnerAction,
  createWorkshopState,
  stepWorkshop,
  W_MAX_STEPS,
  WorkshopSimState,
} from "../sim/conveyorWorkshop";
import {
  C_MAX_STEPS,
  chooseCouriersPartnerAction,
  CouriersSimState,
  createCouriersState,
  stepCouriers,
} from "../sim/crossbarCouriers";
import { AtlasBank } from "./assets";
import { CouriersSceneView } from "./couriersScene";
import { WorkshopSceneView } from "./workshopScene";

export type GameId = "workshop" | "couriers";
export type PlayMode = "solo_ai" | "coop_2p" | "ai_duo";
export type Lang = "zh" | "en";

export interface HudSnapshot {
  gameId: GameId;
  mode: PlayMode;
  score: number;
  deliveries: number;
  combo: number;
  secondsLeft: number;
  stepCount: number;
  maxSteps: number;
  done: boolean;
  rank: "S" | "A" | "B" | "C";
  statusTag: string;
}

const STEP_MS = 333.333; // 3.0 simulation steps/sec -> 180 steps = exact 60.0s shift!
// Wait: for snappy arcade movement feel, 5.5 steps/sec (182ms per tile move!) feels MUCH crisper
// than 333ms! Let's check: at 5.0 steps/sec (200ms per step), 300 steps = exact 60.0s shift!
const ARCADE_STEP_MS = 200; // 5.0 steps/sec (snappy 0.2s movement & smooth 60fps lerp!)
const ARCADE_SHIFT_STEPS = 300; // Exact 60.0s arcade shift!

export function computeRank(gameId: GameId, score: number): "S" | "A" | "B" | "C" {
  if (gameId === "workshop") {
    if (score >= 160) return "S";
    if (score >= 105) return "A";
    if (score >= 55) return "B";
    return "C";
  }
  if (score >= 180) return "S";
  if (score >= 120) return "A";
  if (score >= 65) return "B";
  return "C";
}

export class ArcadeEngine {
  public readonly app = new Application();
  public readonly atlas = new AtlasBank();

  private workshopView!: WorkshopSceneView;
  private couriersView!: CouriersSceneView;

  private workshopState: WorkshopSimState = createWorkshopState();
  private couriersState: CouriersSimState = createCouriersState();

  public gameId: GameId = "workshop";
  public mode: PlayMode = "solo_ai";
  public lang: Lang = "zh";
  public paused = false;

  private tickAccumMs = 0;
  private heldKeys = new Set<string>();
  private queuedP1: number | null = null;
  private queuedP2: number | null = null;
  private lastUrgentSec = -1;

  constructor(
    private readonly hostEl: HTMLElement,
    private readonly onHudUpdate: (snap: HudSnapshot) => void,
  ) {
    void STEP_MS;
  }

  public async init(): Promise<void> {
    await this.app.init({
      resizeTo: this.hostEl,
      antialias: true,
      backgroundAlpha: 0,
      autoDensity: true,
      resolution: Math.min(window.devicePixelRatio || 1, 2),
      preference: "webgl",
    });

    this.hostEl.appendChild(this.app.canvas);
    await this.atlas.loadAll(this.app.renderer);

    this.workshopView = new WorkshopSceneView(this.atlas);
    this.couriersView = new CouriersSceneView(this.atlas);

    this.app.stage.addChild(this.workshopView.root, this.couriersView.root);
    this.bindInputs();
    this.selectGame("workshop", "solo_ai");

    window.addEventListener("resize", () => this.layoutActiveScene());
    this.app.ticker.add((ticker) => {
      this.onFrame(ticker.deltaMS);
    });
  }

  private bindInputs(): void {
    window.addEventListener("keydown", (e) => {
      // Ignore shortcuts if typing in an input
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement) return;

      const code = e.code;
      const navCodes = new Set([
        "ArrowUp",
        "ArrowDown",
        "ArrowLeft",
        "ArrowRight",
        "Space",
      ]);
      if (navCodes.has(code)) {
        e.preventDefault();
      }
      sfx.unlock();

      if (code === "KeyR") {
        this.restart();
        return;
      }

      this.heldKeys.add(code);

      // Queue instant tap actions so rapid presses between 200ms ticks never drop!
      if (this.mode === "solo_ai") {
        const a = this.codeToSoloAction(code);
        if (a !== null) this.queuedP1 = a;
      } else if (this.mode === "coop_2p") {
        const a1 = this.codeToP1Action(code);
        if (a1 !== null) this.queuedP1 = a1;
        const a2 = this.codeToP2Action(code);
        if (a2 !== null) this.queuedP2 = a2;
      }
    });

    window.addEventListener("keyup", (e) => {
      this.heldKeys.delete(e.code);
    });

    window.addEventListener("blur", () => {
      this.heldKeys.clear();
    });
  }

  private codeToP1Action(code: string): number | null {
    if (code === "KeyW") return ACTION_UP;
    if (code === "KeyS") return ACTION_DOWN;
    if (code === "KeyA") return ACTION_LEFT;
    if (code === "KeyD") return ACTION_RIGHT;
    if (code === "Space" || code === "KeyE" || code === "KeyF") return ACTION_INTERACT;
    return null;
  }

  private codeToP2Action(code: string): number | null {
    if (code === "ArrowUp") return ACTION_UP;
    if (code === "ArrowDown") return ACTION_DOWN;
    if (code === "ArrowLeft") return ACTION_LEFT;
    if (code === "ArrowRight") return ACTION_RIGHT;
    if (code === "Enter" || code === "NumpadEnter" || code === "ShiftRight" || code === "Slash") {
      return ACTION_INTERACT;
    }
    return null;
  }

  private codeToSoloAction(code: string): number | null {
    return this.codeToP1Action(code) ?? this.codeToP2Action(code);
  }

  private pollHeldP1(allowArrows: boolean): number {
    if (this.heldKeys.has("Space") || this.heldKeys.has("KeyE") || this.heldKeys.has("KeyF")) {
      return ACTION_INTERACT;
    }
    if (allowArrows && (this.heldKeys.has("Enter") || this.heldKeys.has("ShiftRight"))) {
      return ACTION_INTERACT;
    }
    if (this.heldKeys.has("KeyW") || (allowArrows && this.heldKeys.has("ArrowUp"))) return ACTION_UP;
    if (this.heldKeys.has("KeyS") || (allowArrows && this.heldKeys.has("ArrowDown"))) return ACTION_DOWN;
    if (this.heldKeys.has("KeyA") || (allowArrows && this.heldKeys.has("ArrowLeft"))) return ACTION_LEFT;
    if (this.heldKeys.has("KeyD") || (allowArrows && this.heldKeys.has("ArrowRight"))) return ACTION_RIGHT;
    return ACTION_NOOP;
  }

  private pollHeldP2(): number {
    if (
      this.heldKeys.has("Enter") ||
      this.heldKeys.has("NumpadEnter") ||
      this.heldKeys.has("ShiftRight") ||
      this.heldKeys.has("Slash")
    ) {
      return ACTION_INTERACT;
    }
    if (this.heldKeys.has("ArrowUp")) return ACTION_UP;
    if (this.heldKeys.has("ArrowDown")) return ACTION_DOWN;
    if (this.heldKeys.has("ArrowLeft")) return ACTION_LEFT;
    if (this.heldKeys.has("ArrowRight")) return ACTION_RIGHT;
    return ACTION_NOOP;
  }

  public selectGame(gameId: GameId, mode?: PlayMode): void {
    this.gameId = gameId;
    if (mode) this.mode = mode;
    this.workshopView.root.visible = gameId === "workshop";
    this.couriersView.root.visible = gameId === "couriers";
    this.restart();
    this.layoutActiveScene();
  }

  public setMode(mode: PlayMode): void {
    this.mode = mode;
    this.restart();
  }

  public setLang(lang: Lang): void {
    this.lang = lang;
    this.emitHud();
  }

  /** Allow external virtual D-pad buttons (touch / UI testing) to queue an action */
  public triggerVirtualAction(player: 0 | 1, action: number): void {
    sfx.unlock();
    if (player === 0) this.queuedP1 = action;
    else this.queuedP2 = action;
  }

  public restart(): void {
    this.tickAccumMs = 0;
    this.queuedP1 = null;
    this.queuedP2 = null;
    this.lastUrgentSec = -1;
    this.paused = false;
    if (this.gameId === "workshop") {
      this.workshopState = createWorkshopState();
      this.workshopView.resetVfx();
    } else {
      this.couriersState = createCouriersState();
      this.couriersView.resetVfx();
    }
    this.emitHud();
  }

  public layoutActiveScene(): void {
    const vw = this.app.screen.width || this.hostEl.clientWidth || 960;
    const vh = this.app.screen.height || this.hostEl.clientHeight || 600;
    const active = this.gameId === "workshop" ? this.workshopView : this.couriersView;
    const padX = 48;
    const padY = 48;
    const scale = Math.min((vw - padX) / active.boardWidth, (vh - padY) / active.boardHeight, 1.25);
    active.root.scale.set(scale);
    active.root.position.set(
      (vw - active.boardWidth * scale) * 0.5,
      (vh - active.boardHeight * scale) * 0.5 + 6,
    );
  }

  private stepSimulationOnce(): void {
    if (this.gameId === "workshop") {
      if (this.workshopState.stepCount >= ARCADE_SHIFT_STEPS) return;
      let a0 = ACTION_NOOP;
      let a1 = ACTION_NOOP;
      if (this.mode === "ai_duo") {
        a0 = chooseWorkshopPartnerAction(this.workshopState, 0);
        a1 = chooseWorkshopPartnerAction(this.workshopState, 1);
      } else if (this.mode === "solo_ai") {
        a0 = this.queuedP1 ?? this.pollHeldP1(true);
        a1 = chooseWorkshopPartnerAction(this.workshopState, 1);
      } else {
        a0 = this.queuedP1 ?? this.pollHeldP1(false);
        a1 = this.queuedP2 ?? this.pollHeldP2();
      }
      this.queuedP1 = null;
      this.queuedP2 = null;

      const { state: next, events } = stepWorkshop(this.workshopState, a0, a1);
      next.done = next.stepCount >= ARCADE_SHIFT_STEPS;
      this.workshopState = next;
      this.workshopView.onEvents(events, this.lang);
      if (next.done) sfx.finishRank();
    } else {
      if (this.couriersState.stepCount >= ARCADE_SHIFT_STEPS) return;
      let a0 = ACTION_NOOP;
      let a1 = ACTION_NOOP;
      if (this.mode === "ai_duo") {
        a0 = chooseCouriersPartnerAction(this.couriersState, 0);
        a1 = chooseCouriersPartnerAction(this.couriersState, 1);
      } else if (this.mode === "solo_ai") {
        a0 = this.queuedP1 ?? this.pollHeldP1(true);
        a1 = chooseCouriersPartnerAction(this.couriersState, 1);
      } else {
        a0 = this.queuedP1 ?? this.pollHeldP1(false);
        a1 = this.queuedP2 ?? this.pollHeldP2();
      }
      this.queuedP1 = null;
      this.queuedP2 = null;

      const { state: next, events } = stepCouriers(this.couriersState, a0, a1);
      next.done = next.stepCount >= ARCADE_SHIFT_STEPS;
      this.couriersState = next;
      this.couriersView.onEvents(events, this.lang);
      if (next.done) sfx.finishRank();
    }

    this.emitHud();
  }

  private emitHud(): void {
    const isW = this.gameId === "workshop";
    const stepCount = isW ? this.workshopState.stepCount : this.couriersState.stepCount;
    const score = isW ? this.workshopState.score : this.couriersState.score;
    const deliveries = isW ? this.workshopState.deliveries : this.couriersState.deliveries;
    const combo = isW ? this.workshopState.combo : this.couriersState.combo;
    const done = stepCount >= ARCADE_SHIFT_STEPS;
    const secondsLeft = Math.max(0, Math.ceil(((ARCADE_SHIFT_STEPS - stepCount) * ARCADE_STEP_MS) / 1000));

    if (secondsLeft > 0 && secondsLeft <= 5 && secondsLeft !== this.lastUrgentSec) {
      this.lastUrgentSec = secondsLeft;
      sfx.tickUrgent();
    }

    let statusTag = "";
    if (isW) {
      if (this.workshopState.cutterJammed[0] || this.workshopState.cutterJammed[1]) {
        statusTag = this.lang === "zh" ? "切割机卡料 — 按空格排障!" : "CUTTER JAM — PRESS SPACE!";
      } else if (this.workshopState.overdriveTicks > 0) {
        statusTag = this.lang === "zh" ? "超频加速运转中 (2X)" : "OVERDRIVE 2X ACTIVE";
      } else if (this.workshopState.infuserOut !== 0) {
        statusTag = this.lang === "zh" ? "棱镜熔炉成品已就绪!" : "PRISM CORE READY!";
      } else {
        statusTag = this.lang === "zh" ? "分流混色原矿 · 合成双色熔核" : "ROUTE ORES · FUSE DUAL GEMS";
      }
    } else {
      if (this.couriersState.empTimer > 0) {
        statusTag = this.lang === "zh" ? "EMP 安全窗开启 — 跨栏畅通!" : "EMP SHIELD ACTIVE — CROSS FREE!";
      } else if (this.couriersState.floorItems[3][5] !== 0) {
        statusTag = this.lang === "zh" ? "中继台包裹待取件!" : "PARCEL ON RELAY COUNTER!";
      } else {
        statusTag = this.lang === "zh" ? "左区配料封装 · 中台接力投递" : "PACK LEFT · RELAY · DELIVER RIGHT";
      }
    }

    void W_MAX_STEPS;
    void C_MAX_STEPS;

    this.onHudUpdate({
      gameId: this.gameId,
      mode: this.mode,
      score,
      deliveries,
      combo,
      secondsLeft,
      stepCount,
      maxSteps: ARCADE_SHIFT_STEPS,
      done,
      rank: computeRank(this.gameId, score),
      statusTag,
    });
  }

  private onFrame(deltaMS: number): void {
    const clampedMs = Math.min(deltaMS, 80);
    const dtSec = clampedMs / 1000;

    const isDone =
      this.gameId === "workshop"
        ? this.workshopState.stepCount >= ARCADE_SHIFT_STEPS
        : this.couriersState.stepCount >= ARCADE_SHIFT_STEPS;

    if (!this.paused && !isDone) {
      this.tickAccumMs += clampedMs;
      while (this.tickAccumMs >= ARCADE_STEP_MS) {
        this.tickAccumMs -= ARCADE_STEP_MS;
        this.stepSimulationOnce();
        const nowDone =
          this.gameId === "workshop"
            ? this.workshopState.stepCount >= ARCADE_SHIFT_STEPS
            : this.couriersState.stepCount >= ARCADE_SHIFT_STEPS;
        if (nowDone) {
          this.tickAccumMs = 0;
          break;
        }
      }
    }

    const alpha = isDone ? 1.0 : Math.min(1, this.tickAccumMs / ARCADE_STEP_MS);
    this.layoutActiveScene();

    if (this.gameId === "workshop") {
      this.workshopView.renderFrame(this.workshopState, alpha, dtSec);
    } else {
      this.couriersView.renderFrame(this.couriersState, alpha, dtSec);
    }
  }
}
