/**
 * Unified PixiJS v8 Arcade Controller:
 * - Instant switching between 6 Pure-JAX Environments (3 Co-op + 3 1v1 PvP)
 * - Dual-rate simulation loop:
 *   - 25Hz (40ms) real-time continuous vector physics for Raycast Rovers & Orbital Tug
 *   - 5.2Hz (190ms) crisp tactile grid steps with 60fps easing for Workshop, Couriers, Blast, Fog
 * - Multi-channel simultaneous inputs:
 *   - Mouse 360° cursor auto-steering + Left/Right click weapons/thrusters
 *   - Run-and-drop bomb concurrency in Blast Arena
 *   - Full 4-ability hotbar concurrency (Harvest, Laser Attack, Dash, Plasma Shield) in Fog Tactics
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
  WorkshopSimState,
} from "../sim/conveyorWorkshop";
import {
  chooseCouriersPartnerAction,
  CouriersSimState,
  createCouriersState,
  stepCouriers,
} from "../sim/crossbarCouriers";
import {
  BLAST_MAX_STEPS,
  BlastArenaState,
  chooseBlastPartnerAction,
  createBlastState,
  stepBlast,
} from "../sim/blastArena";
import {
  chooseRoversPartnerAction,
  createRoversState,
  RoverMultiControl,
  ROVERS_MAX_STEPS,
  RoversSimState,
  steerTowardAngle,
  stepRovers,
} from "../sim/raycastRovers";
import {
  chooseTugPartnerAction,
  createTugState,
  steerTugTowardAngle,
  stepTug,
  TUG_MAX_STEPS,
  TugMultiControl,
  TugSimState,
} from "../sim/orbitalTug";
import {
  ACTION_ATTACK,
  ACTION_DASH,
  ACTION_HARVEST,
  ACTION_SHIELD,
  chooseFogPartnerAction,
  createFogState,
  FOG_MAX_STEPS,
  FogSimState,
  stepFog,
} from "../sim/fogTactics";

import { AtlasBank } from "./assets";
import { CouriersSceneView } from "./couriersScene";
import { WorkshopSceneView, SceneRenderContext } from "./workshopScene";
import { BlastArenaSceneView } from "./blastArenaScene";
import { RaycastRoversSceneView, ROVERS_SCALE } from "./raycastRoversScene";
import { OrbitalTugSceneView, TUG_SCALE } from "./orbitalTugScene";
import { FogTacticsSceneView } from "./fogTacticsScene";

export type GameId = "workshop" | "couriers" | "blast" | "rovers" | "tug" | "fog";
export type PlayMode = "solo_ai" | "coop_2p" | "ai_duo";
export type Lang = "zh" | "en";
export type MetricColor = "gold" | "cyan" | "emerald" | "rose";

export function isPvpGame(gid: GameId): boolean {
  return gid === "blast" || gid === "rovers" || gid === "fog";
}

export interface HudSnapshot {
  gameId: GameId;
  isPvp: boolean;
  mode: PlayMode;
  m1Label: string;
  m1Value: string;
  m1Color: MetricColor;
  m2Label: string;
  m2Value: string;
  m2Color: MetricColor;
  m3Label: string;
  m3Value: string;
  m3Color: MetricColor;
  secondsLeft: number;
  done: boolean;
  rank: string;
  verdictText: string;
  finalLeftLabel: string;
  finalLeftValue: string;
  finalRightLabel: string;
  finalRightValue: string;
  statusTag: string;
  fogCooldowns?: {
    attackCd: number;
    dashCd: number;
    shieldCd: number;
  };
}

const GRID_STEP_MS = 190;
const GRID_SHIFT_STEPS = 300;
const PHYS_STEP_MS = 40; // 25Hz smooth real-time ship physics!

export function computeCoopRank(gameId: GameId, score: number): "S" | "A" | "B" | "C" {
  switch (gameId) {
    case "workshop":
      if (score >= 150) return "S";
      if (score >= 95) return "A";
      if (score >= 45) return "B";
      return "C";
    case "couriers":
      if (score >= 165) return "S";
      if (score >= 105) return "A";
      if (score >= 55) return "B";
      return "C";
    default:
      if (score >= 200) return "S";
      if (score >= 100) return "A";
      if (score >= 40) return "B";
      return "C";
  }
}

export class ArcadeEngine {
  public readonly app = new Application();
  public readonly atlas = new AtlasBank();

  private workshopView!: WorkshopSceneView;
  private couriersView!: CouriersSceneView;
  private blastView!: BlastArenaSceneView;
  private roversView!: RaycastRoversSceneView;
  private tugView!: OrbitalTugSceneView;
  private fogView!: FogTacticsSceneView;

  private workshopState: WorkshopSimState = createWorkshopState();
  private couriersState: CouriersSimState = createCouriersState();
  private blastState: BlastArenaState = createBlastState();
  private roversState: RoversSimState = createRoversState();
  private tugState: TugSimState = createTugState();
  private fogState: FogSimState = createFogState();

  public gameId: GameId = "workshop";
  public mode: PlayMode = "solo_ai";
  public lang: Lang = "zh";
  public paused = false;

  private tickAccumMs = 0;
  private heldKeys = new Set<string>();
  private queuedP1: number | null = null;
  private queuedP2: number | null = null;
  private queuedBombP1 = false;
  private queuedBombP2 = false;
  private queuedSkillP1 = 0;
  private queuedSkillP2 = 0;

  private mouseBoardPos: [number, number] | null = null;
  private mouseSteerActive = false;
  private mouseLeftDown = false;
  private mouseRightDown = false;
  private queuedMouseFire = false;
  private lastUrgentSec = -1;

  constructor(
    private readonly hostEl: HTMLElement,
    private readonly onHudUpdate: (snap: HudSnapshot) => void,
  ) {}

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
    this.blastView = new BlastArenaSceneView(this.atlas);
    this.roversView = new RaycastRoversSceneView(this.atlas);
    this.tugView = new OrbitalTugSceneView(this.atlas);
    this.fogView = new FogTacticsSceneView(this.atlas);

    this.app.stage.addChild(
      this.workshopView.root,
      this.couriersView.root,
      this.blastView.root,
      this.roversView.root,
      this.tugView.root,
      this.fogView.root,
    );

    this.bindInputs();
    this.selectGame("workshop", "solo_ai");

    window.addEventListener("resize", () => this.layoutActiveScene());

    this.app.ticker.add((ticker) => {
      this.onFrame(ticker.deltaMS);
    });
  }

  private getStepMs(): number {
    return this.gameId === "rovers" || this.gameId === "tug" ? PHYS_STEP_MS : GRID_STEP_MS;
  }

  private bindInputs(): void {
    window.addEventListener("keydown", (e) => {
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement) return;

      const code = e.code;
      if (
        code === "ArrowUp" ||
        code === "ArrowDown" ||
        code === "ArrowLeft" ||
        code === "ArrowRight" ||
        code === "Space"
      ) {
        e.preventDefault();
      }
      sfx.unlock();

      if (code === "KeyR") {
        this.restart();
        return;
      }

      this.heldKeys.add(code);

      if (code === "KeyA" || code === "KeyD" || code === "ArrowLeft" || code === "ArrowRight") {
        this.mouseSteerActive = false;
      }

      if (this.mode === "solo_ai") {
        // Blast Arena: Space drops bomb without blocking WASD step!
        if (this.gameId === "blast" && (code === "Space" || code === "KeyE" || code === "Enter")) {
          this.queuedBombP1 = true;
          return;
        }
        // Fog Tactics: Dedicated 4-skill hotkeys concurrent with WASD!
        if (this.gameId === "fog") {
          if (code === "Space" || code === "KeyE") {
            this.queuedSkillP1 = ACTION_HARVEST;
            return;
          }
          if (code === "KeyJ" || code === "KeyF") {
            this.queuedSkillP1 = ACTION_ATTACK;
            return;
          }
          if (code === "ShiftLeft" || code === "ShiftRight" || code === "KeyK") {
            this.queuedSkillP1 = ACTION_DASH;
            return;
          }
          if (code === "KeyQ" || code === "KeyL") {
            this.queuedSkillP1 = ACTION_SHIELD;
            return;
          }
        }

        const a = this.codeToSoloAction(code);
        if (a !== null) this.queuedP1 = a;
      } else if (this.mode === "coop_2p") {
        if (this.gameId === "blast") {
          if (code === "Space" || code === "KeyE") {
            this.queuedBombP1 = true;
            return;
          }
          if (code === "Enter" || code === "NumpadEnter" || code === "Slash") {
            this.queuedBombP2 = true;
            return;
          }
        }
        if (this.gameId === "fog") {
          if (code === "Space" || code === "KeyE") {
            this.queuedSkillP1 = ACTION_HARVEST;
            return;
          }
          if (code === "KeyJ" || code === "KeyF") {
            this.queuedSkillP1 = ACTION_ATTACK;
            return;
          }
          if (code === "ShiftLeft" || code === "KeyK") {
            this.queuedSkillP1 = ACTION_DASH;
            return;
          }
          if (code === "KeyQ" || code === "KeyL") {
            this.queuedSkillP1 = ACTION_SHIELD;
            return;
          }
          if (code === "Enter" || code === "NumpadEnter") {
            this.queuedSkillP2 = ACTION_HARVEST;
            return;
          }
          if (code === "Slash") {
            this.queuedSkillP2 = ACTION_ATTACK;
            return;
          }
          if (code === "ShiftRight") {
            this.queuedSkillP2 = ACTION_DASH;
            return;
          }
          if (code === "Period") {
            this.queuedSkillP2 = ACTION_SHIELD;
            return;
          }
        }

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
      this.mouseLeftDown = false;
      this.mouseRightDown = false;
    });

    // Mouse / Pointer Aiming & Firing on Pixi Canvas
    const canvas = this.app.canvas;
    canvas.addEventListener("contextmenu", (e) => e.preventDefault());

    canvas.addEventListener("pointermove", (e) => {
      const rect = canvas.getBoundingClientRect();
      const sx = e.clientX - rect.left;
      const sy = e.clientY - rect.top;
      const active = this.getActiveView();
      const sc = active.root.scale.x || 1;
      const bx = (sx - active.root.position.x) / sc;
      const by = (sy - active.root.position.y) / sc;
      this.mouseBoardPos = [bx, by];
      this.mouseSteerActive = true;
    });

    canvas.addEventListener("pointerleave", () => {
      this.mouseBoardPos = null;
      this.mouseLeftDown = false;
      this.mouseRightDown = false;
    });

    canvas.addEventListener("pointerdown", (e) => {
      sfx.unlock();
      if (this.mode !== "solo_ai") return;

      if (e.button === 0) {
        this.mouseLeftDown = true;
        this.queuedMouseFire = true;
        if (this.gameId === "fog") {
          this.queuedSkillP1 = ACTION_ATTACK;
        } else if (this.gameId === "blast") {
          this.queuedBombP1 = true;
        } else if (this.gameId === "workshop" || this.gameId === "couriers") {
          this.queuedP1 = ACTION_INTERACT;
        }
      } else if (e.button === 2) {
        this.mouseRightDown = true;
        if (this.gameId === "fog") {
          this.queuedSkillP1 = ACTION_SHIELD;
        }
      }
    });

    window.addEventListener("pointerup", (e) => {
      if (e.button === 0) this.mouseLeftDown = false;
      if (e.button === 2) this.mouseRightDown = false;
    });
  }

  public triggerFogSkill(skillAction: number): void {
    sfx.unlock();
    if (this.mode === "ai_duo") this.mode = "solo_ai";
    this.queuedSkillP1 = skillAction;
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

  private pollMoveOnlyP1(allowArrows: boolean): number {
    if (this.heldKeys.has("KeyW") || (allowArrows && this.heldKeys.has("ArrowUp"))) return ACTION_UP;
    if (this.heldKeys.has("KeyS") || (allowArrows && this.heldKeys.has("ArrowDown"))) return ACTION_DOWN;
    if (this.heldKeys.has("KeyA") || (allowArrows && this.heldKeys.has("ArrowLeft"))) return ACTION_LEFT;
    if (this.heldKeys.has("KeyD") || (allowArrows && this.heldKeys.has("ArrowRight"))) return ACTION_RIGHT;
    return ACTION_NOOP;
  }

  private pollMoveOnlyP2(): number {
    if (this.heldKeys.has("ArrowUp")) return ACTION_UP;
    if (this.heldKeys.has("ArrowDown")) return ACTION_DOWN;
    if (this.heldKeys.has("ArrowLeft")) return ACTION_LEFT;
    if (this.heldKeys.has("ArrowRight")) return ACTION_RIGHT;
    return ACTION_NOOP;
  }

  private pollHeldP1(allowArrows: boolean): number {
    if (this.heldKeys.has("Space") || this.heldKeys.has("KeyE") || this.heldKeys.has("KeyF")) {
      return ACTION_INTERACT;
    }
    if (allowArrows && (this.heldKeys.has("Enter") || this.heldKeys.has("ShiftRight"))) {
      return ACTION_INTERACT;
    }
    return this.pollMoveOnlyP1(allowArrows);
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
    return this.pollMoveOnlyP2();
  }

  private buildRoverControlP1(allowArrows: boolean): RoverMultiControl {
    const r0 = this.roversState.rovers[0];
    let thrust = 0;
    if (
      this.heldKeys.has("KeyW") ||
      (allowArrows && this.heldKeys.has("ArrowUp")) ||
      (allowArrows && this.mouseRightDown)
    ) {
      thrust = 1.0;
    } else if (this.heldKeys.has("KeyS") || (allowArrows && this.heldKeys.has("ArrowDown"))) {
      thrust = -0.65;
    }

    let steer = 0;
    const leftHeld = this.heldKeys.has("KeyA") || (allowArrows && this.heldKeys.has("ArrowLeft"));
    const rightHeld = this.heldKeys.has("KeyD") || (allowArrows && this.heldKeys.has("ArrowRight"));
    if (leftHeld) {
      steer = -1.0;
    } else if (rightHeld) {
      steer = 1.0;
    } else if (allowArrows && this.mouseSteerActive && this.mouseBoardPos) {
      const mx = this.mouseBoardPos[0] / ROVERS_SCALE;
      const my = this.mouseBoardPos[1] / ROVERS_SCALE;
      const dx = mx - r0.pos[0];
      const dy = my - r0.pos[1];
      if (dx * dx + dy * dy > 0.08) {
        steer = steerTowardAngle(r0.theta, r0.omega, Math.atan2(dy, dx));
      }
    }

    const fire =
      this.queuedMouseFire ||
      (allowArrows && this.mouseLeftDown) ||
      this.heldKeys.has("Space") ||
      this.heldKeys.has("KeyE") ||
      this.heldKeys.has("KeyF");
    this.queuedMouseFire = false;
    return { thrust, steer, fire };
  }

  private buildRoverControlP2(): RoverMultiControl {
    const thrust = this.heldKeys.has("ArrowUp") ? 1.0 : this.heldKeys.has("ArrowDown") ? -0.65 : 0.0;
    const steer = this.heldKeys.has("ArrowLeft") ? -1.0 : this.heldKeys.has("ArrowRight") ? 1.0 : 0.0;
    const fire =
      this.heldKeys.has("Enter") ||
      this.heldKeys.has("NumpadEnter") ||
      this.heldKeys.has("ShiftRight") ||
      this.heldKeys.has("Slash");
    return { thrust, steer, fire };
  }

  private buildTugControlP1(allowArrows: boolean): TugMultiControl {
    const b0 = this.tugState.bodies[0];
    let thrust = 0;
    if (
      this.heldKeys.has("KeyW") ||
      (allowArrows && this.heldKeys.has("ArrowUp")) ||
      (allowArrows && this.mouseRightDown)
    ) {
      thrust = 1.0;
    } else if (this.heldKeys.has("KeyS") || (allowArrows && this.heldKeys.has("ArrowDown"))) {
      thrust = -0.7;
    }

    let steer = 0;
    const leftHeld = this.heldKeys.has("KeyA") || (allowArrows && this.heldKeys.has("ArrowLeft"));
    const rightHeld = this.heldKeys.has("KeyD") || (allowArrows && this.heldKeys.has("ArrowRight"));
    if (leftHeld) {
      steer = -1.0;
    } else if (rightHeld) {
      steer = 1.0;
    } else if (allowArrows && this.mouseSteerActive && this.mouseBoardPos) {
      const mx = this.mouseBoardPos[0] / TUG_SCALE;
      const my = this.mouseBoardPos[1] / TUG_SCALE;
      const dx = mx - b0.pos[0];
      const dy = my - b0.pos[1];
      if (dx * dx + dy * dy > 0.08) {
        steer = steerTugTowardAngle(b0.angle, b0.angVel, Math.atan2(dy, dx));
      }
    }

    const boost =
      this.queuedMouseFire ||
      (allowArrows && this.mouseLeftDown) ||
      this.heldKeys.has("Space") ||
      this.heldKeys.has("KeyE");
    this.queuedMouseFire = false;
    return { thrust, steer, boost };
  }

  private buildTugControlP2(): TugMultiControl {
    const thrust = this.heldKeys.has("ArrowUp") ? 1.0 : this.heldKeys.has("ArrowDown") ? -0.7 : 0.0;
    const steer = this.heldKeys.has("ArrowLeft") ? -1.0 : this.heldKeys.has("ArrowRight") ? 1.0 : 0.0;
    const boost =
      this.heldKeys.has("Enter") ||
      this.heldKeys.has("NumpadEnter") ||
      this.heldKeys.has("ShiftRight") ||
      this.heldKeys.has("Slash");
    return { thrust, steer, boost };
  }

  public selectGame(gameId: GameId, mode?: PlayMode): void {
    this.gameId = gameId;
    if (mode) this.mode = mode;

    this.workshopView.root.visible = gameId === "workshop";
    this.couriersView.root.visible = gameId === "couriers";
    this.blastView.root.visible = gameId === "blast";
    this.roversView.root.visible = gameId === "rovers";
    this.tugView.root.visible = gameId === "tug";
    this.fogView.root.visible = gameId === "fog";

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

  public triggerVirtualAction(player: 0 | 1, action: number): void {
    sfx.unlock();
    if (player === 0) this.queuedP1 = action;
    else this.queuedP2 = action;
  }

  public restart(): void {
    this.tickAccumMs = 0;
    this.queuedP1 = null;
    this.queuedP2 = null;
    this.queuedBombP1 = false;
    this.queuedBombP2 = false;
    this.queuedSkillP1 = 0;
    this.queuedSkillP2 = 0;
    this.queuedMouseFire = false;
    this.lastUrgentSec = -1;
    this.paused = false;

    switch (this.gameId) {
      case "workshop":
        this.workshopState = createWorkshopState();
        this.workshopView.resetVfx();
        break;
      case "couriers":
        this.couriersState = createCouriersState();
        this.couriersView.resetVfx();
        break;
      case "blast":
        this.blastState = createBlastState();
        this.blastView.resetVfx();
        break;
      case "rovers":
        this.roversState = createRoversState();
        this.roversView.resetVfx();
        break;
      case "tug":
        this.tugState = createTugState();
        this.tugView.resetVfx();
        break;
      case "fog":
        this.fogState = createFogState();
        this.fogView.resetVfx();
        break;
    }
    this.emitHud();
  }

  private getActiveView() {
    switch (this.gameId) {
      case "workshop": return this.workshopView;
      case "couriers": return this.couriersView;
      case "blast": return this.blastView;
      case "rovers": return this.roversView;
      case "tug": return this.tugView;
      case "fog": return this.fogView;
    }
  }

  public layoutActiveScene(): void {
    const vw = this.app.screen.width || this.hostEl.clientWidth || 960;
    const vh = this.app.screen.height || this.hostEl.clientHeight || 600;
    const active = this.getActiveView();
    const padX = 48;
    const padY = 48;
    const scale = Math.min((vw - padX) / active.boardWidth, (vh - padY) / active.boardHeight, 1.25);
    active.root.scale.set(scale);
    active.root.position.set(
      (vw - active.boardWidth * scale) * 0.5,
      (vh - active.boardHeight * scale) * 0.5 + 6,
    );
  }

  private isSimulationDone(): boolean {
    switch (this.gameId) {
      case "workshop":
        return this.workshopState.stepCount >= GRID_SHIFT_STEPS;
      case "couriers":
        return this.couriersState.stepCount >= GRID_SHIFT_STEPS;
      case "blast":
        return this.blastState.done || this.blastState.stepCount >= BLAST_MAX_STEPS;
      case "rovers":
        return this.roversState.done || this.roversState.stepCount >= ROVERS_MAX_STEPS;
      case "tug":
        return this.tugState.done || this.tugState.stepCount >= TUG_MAX_STEPS;
      case "fog":
        return this.fogState.done || this.fogState.stepCount >= FOG_MAX_STEPS;
    }
  }

  private stepSimulationOnce(): void {
    if (this.isSimulationDone()) return;

    if (this.gameId === "workshop") {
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
      next.done = next.stepCount >= GRID_SHIFT_STEPS;
      this.workshopState = next;
      this.workshopView.onEvents(events, this.lang);
      if (next.done) sfx.finishRank();
    } else if (this.gameId === "couriers") {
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
      next.done = next.stepCount >= GRID_SHIFT_STEPS;
      this.couriersState = next;
      this.couriersView.onEvents(events, this.lang);
      if (next.done) sfx.finishRank();
    } else if (this.gameId === "blast") {
      let a0 = ACTION_NOOP;
      let a1 = ACTION_NOOP;
      let b0 = false;
      let b1 = false;
      if (this.mode === "ai_duo") {
        a0 = chooseBlastPartnerAction(this.blastState, 0);
        a1 = chooseBlastPartnerAction(this.blastState, 1);
      } else if (this.mode === "solo_ai") {
        a0 = this.queuedP1 ?? this.pollMoveOnlyP1(true);
        b0 = this.queuedBombP1 || this.heldKeys.has("Space") || this.heldKeys.has("KeyE");
        a1 = chooseBlastPartnerAction(this.blastState, 1);
      } else {
        a0 = this.queuedP1 ?? this.pollMoveOnlyP1(false);
        b0 = this.queuedBombP1 || this.heldKeys.has("Space") || this.heldKeys.has("KeyE");
        a1 = this.queuedP2 ?? this.pollMoveOnlyP2();
        b1 = this.queuedBombP2 || this.heldKeys.has("Enter") || this.heldKeys.has("NumpadEnter");
      }
      this.queuedP1 = null;
      this.queuedP2 = null;
      this.queuedBombP1 = false;
      this.queuedBombP2 = false;

      const { state: next, events } = stepBlast(this.blastState, a0, a1, [b0, b1]);
      this.blastState = next;
      this.blastView.onEvents(events, this.lang);
      if (next.done) sfx.finishRank();
    } else if (this.gameId === "rovers") {
      const c0 =
        this.mode === "ai_duo"
          ? chooseRoversPartnerAction(this.roversState, 0)
          : this.mode === "solo_ai"
            ? this.buildRoverControlP1(true)
            : this.buildRoverControlP1(false);
      const c1 =
        this.mode === "coop_2p"
          ? this.buildRoverControlP2()
          : chooseRoversPartnerAction(this.roversState, 1);

      const { state: next, events } = stepRovers(this.roversState, c0, c1);
      this.roversState = next;
      this.roversView.onEvents(events, this.lang);
      if (next.done) sfx.finishRank();
    } else if (this.gameId === "tug") {
      const c0 =
        this.mode === "ai_duo"
          ? chooseTugPartnerAction(this.tugState, 0)
          : this.mode === "solo_ai"
            ? this.buildTugControlP1(true)
            : this.buildTugControlP1(false);
      const c1 =
        this.mode === "coop_2p"
          ? this.buildTugControlP2()
          : chooseTugPartnerAction(this.tugState, 1);

      const { state: next, events } = stepTug(this.tugState, c0, c1);
      this.tugState = next;
      this.tugView.onEvents(events, this.lang);
      if (next.done) sfx.finishRank();
    } else if (this.gameId === "fog") {
      let a0 = ACTION_NOOP;
      let a1 = ACTION_NOOP;
      let sk0 = 0;
      let sk1 = 0;
      if (this.mode === "ai_duo") {
        a0 = chooseFogPartnerAction(this.fogState, 0);
        a1 = chooseFogPartnerAction(this.fogState, 1);
      } else if (this.mode === "solo_ai") {
        a0 = this.queuedP1 ?? this.pollMoveOnlyP1(true);
        sk0 =
          this.queuedSkillP1 ||
          (this.heldKeys.has("Space") || this.heldKeys.has("KeyE") ? ACTION_HARVEST : 0) ||
          (this.heldKeys.has("KeyJ") || this.mouseLeftDown ? ACTION_ATTACK : 0);
        a1 = chooseFogPartnerAction(this.fogState, 1);
      } else {
        a0 = this.queuedP1 ?? this.pollMoveOnlyP1(false);
        sk0 =
          this.queuedSkillP1 ||
          (this.heldKeys.has("Space") || this.heldKeys.has("KeyE") ? ACTION_HARVEST : 0);
        a1 = this.queuedP2 ?? this.pollMoveOnlyP2();
        sk1 =
          this.queuedSkillP2 ||
          (this.heldKeys.has("Enter") || this.heldKeys.has("NumpadEnter") ? ACTION_HARVEST : 0);
      }
      this.queuedP1 = null;
      this.queuedP2 = null;
      this.queuedSkillP1 = 0;
      this.queuedSkillP2 = 0;

      const { state: next, events } = stepFog(this.fogState, a0, a1, [sk0, sk1]);
      this.fogState = next;
      this.fogView.onEvents(events, this.lang);
      if (next.done) sfx.finishRank();
    }

    this.emitHud();
  }

  private emitHud(): void {
    const zh = this.lang === "zh";
    const stepMs = this.getStepMs();

    let secondsLeft = 60;
    let done = false;
    let statusTag = "";
    let m1Label = "";
    let m1Value = "0";
    let m1Color: MetricColor = "gold";
    let m2Label = "";
    let m2Value = "0";
    let m2Color: MetricColor = "cyan";
    let m3Label = "";
    let m3Value = "0";
    let m3Color: MetricColor = "emerald";
    let rank = "S";
    let verdictText = "";
    let finalLeftLabel = "";
    let finalLeftValue = "";
    let finalRightLabel = "";
    let finalRightValue = "";
    let fogCooldowns: HudSnapshot["fogCooldowns"] = undefined;

    switch (this.gameId) {
      case "workshop": {
        const s = this.workshopState;
        secondsLeft = Math.max(0, Math.ceil(((GRID_SHIFT_STEPS - s.stepCount) * stepMs) / 1000));
        done = s.stepCount >= GRID_SHIFT_STEPS;
        m1Label = zh ? "🤝 团队得分" : "TEAM SCORE";
        m1Value = String(s.score);
        m2Label = zh ? "连击倍率" : "COMBO";
        m2Value = `x${Math.max(1, s.combo + 1)}`;
        m3Label = zh ? "已交晶核" : "DELIVERED";
        m3Value = String(s.deliveries);
        rank = computeCoopRank("workshop", s.score);
        verdictText = zh ? "🤝 工坊合作班次完成！" : "🤝 CO-OP SHIFT COMPLETE!";
        finalLeftLabel = zh ? "团队总分" : "Team Score";
        finalLeftValue = String(s.score);
        finalRightLabel = zh ? "交付晶核" : "Cores Delivered";
        finalRightValue = String(s.deliveries);

        if (s.cutterJammed[0] || s.cutterJammed[1]) {
          statusTag = zh ? "⚠️ 切割机混入异色矿卡死 — 快靠近按空格修好!" : "⚠️ CUTTER JAMMED — PRESS SPACE!";
        } else if (s.overdriveTicks > 0) {
          statusTag = zh ? "⚡ 2X 全场超频加速中!" : "⚡ 2X OVERDRIVE ACTIVE!";
        } else if (s.infuserOut !== 0) {
          statusTag = zh ? "✨ 黄金聚变核已出炉 — 快拿去右侧交货舱!" : "✨ FUSION CORE READY — DELIVER RIGHT!";
        } else {
          statusTag = zh ? "上机切蓝 · 下机切红 · 塞入中央熔炉合黄金核" : "BLUE TOP · RED BOT · FUSE IN CENTER";
        }
        break;
      }
      case "couriers": {
        const s = this.couriersState;
        secondsLeft = Math.max(0, Math.ceil(((GRID_SHIFT_STEPS - s.stepCount) * stepMs) / 1000));
        done = s.stepCount >= GRID_SHIFT_STEPS;
        m1Label = zh ? "🤝 团队得分" : "TEAM SCORE";
        m1Value = String(s.score);
        m2Label = zh ? "连击倍率" : "COMBO";
        m2Value = `x${Math.max(1, s.combo + 1)}`;
        m3Label = zh ? "送达快递" : "DELIVERED";
        m3Value = String(s.deliveries);
        rank = computeCoopRank("couriers", s.score);
        verdictText = zh ? "🤝 快递接力班次完成！" : "🤝 RELAY SHIFT COMPLETE!";
        finalLeftLabel = zh ? "团队总分" : "Team Score";
        finalLeftValue = String(s.score);
        finalRightLabel = zh ? "送达包裹" : "Parcels Delivered";
        finalRightValue = String(s.deliveries);

        if (s.empTimer > 0) {
          statusTag = zh ? "🛡️ EMP 护盾生效中 — 激光已关，快冲刺送货!" : "🛡️ EMP ACTIVE — CROSS SAFELY!";
        } else if (s.floorItems[3][5] !== 0) {
          statusTag = zh ? "📦 中继窗口有包裹待取!" : "📦 PARCEL WAITING AT RELAY WINDOW!";
        } else {
          statusTag = zh ? "左屋抓2件零件打包 → 放中间窗口递给右屋队友" : "PACK 2 PARTS LEFT → PASS AT WINDOW";
        }
        break;
      }
      case "tug": {
        const s = this.tugState;
        secondsLeft = Math.max(0, Math.ceil(((TUG_MAX_STEPS - s.stepCount) * stepMs) / 1000));
        done = s.done || s.stepCount >= TUG_MAX_STEPS;
        const pct = Math.round(s.dockedProgress * 100);
        m1Label = zh ? "🤝 团队得分" : "TEAM SCORE";
        m1Value = String(s.score);
        m2Label = zh ? "跃迁门读条" : "DOCK HOLD";
        m2Value = `${pct}%`;
        m3Label = zh ? "成功对接" : "DOCKED";
        m3Value = String(s.deliveries);
        rank = computeCoopRank("tug", s.score);
        verdictText = zh ? "🤝 轨道拖船任务完成！" : "🤝 ORBITAL SALVAGE COMPLETE!";
        finalLeftLabel = zh ? "团队总分" : "Team Score";
        finalLeftValue = String(s.score);
        finalRightLabel = zh ? "成功运送陨石" : "Asteroids Docked";
        finalRightValue = String(s.deliveries);

        statusTag =
          pct > 0
            ? zh ? `🎯 陨石已进圈 (${pct}%) — 稳住别撞出界!` : `🎯 HOLDING IN GATE (${pct}%)!`
            : zh ? "🖱️ 鼠标或 AD 瞄准陨石 · W 推进 · 左键/空格氮气猛推" : "AIM AT ASTEROID · W THRUST · CLICK/SPACE BOOST";
        break;
      }
      case "blast": {
        const s = this.blastState;
        secondsLeft = Math.max(0, Math.ceil(((BLAST_MAX_STEPS - s.stepCount) * stepMs) / 1000));
        done = s.done || s.stepCount >= BLAST_MAX_STEPS;
        const p1 = s.agentScore[0];
        const p2 = s.agentScore[1];
        m1Label = zh ? "🟦 你 (1P) 得分" : "🟦 P1 SCORE";
        m1Value = s.agentAlive[0] ? String(p1) : `${p1} (阵亡)`;
        m1Color = "cyan";
        m2Label = zh ? "🟥 对手得分" : "🟥 RIVAL SCORE";
        m2Value = s.agentAlive[1] ? String(p2) : `${p2} (淘汰)`;
        m2Color = "rose";
        m3Label = zh ? "你的装备" : "YOUR GEAR";
        m3Value = `💣${s.agentMaxBombs[0]} 🔥${s.agentRange[0]}`;
        m3Color = "gold";

        const p1Won = (!s.agentAlive[1] && s.agentAlive[0]) || (s.agentAlive[0] === s.agentAlive[1] && p1 > p2);
        const tie = s.agentAlive[0] === s.agentAlive[1] && p1 === p2;
        rank = p1Won ? "WIN" : tie ? "TIE" : "GG";
        verdictText = p1Won
          ? zh ? "🏆 你赢了！成功压制红方对手！" : "🏆 VICTORY! YOU DEFEATED RIVAL!"
          : tie
            ? zh ? "🤝 势均力敌平局！" : "🤝 DRAW MATCH!"
            : zh ? "💥 被炸出局惜败！按 R 再战一局" : "💥 DEFEATED! PRESS R FOR REMATCH";
        finalLeftLabel = zh ? "🟦 你的得分" : "🟦 Your Score";
        finalLeftValue = String(p1);
        finalRightLabel = zh ? "🟥 对手得分" : "🟥 Rival Score";
        finalRightValue = String(p2);

        statusTag = zh
          ? "⚔️ 1v1 对决：边跑边按空格放炸弹 · 炸箱吃道具封杀红方!"
          : "⚔️ 1v1 DUEL: SPACE TO DROP BOMB · COLLECT POWERUPS!";
        break;
      }
      case "rovers": {
        const s = this.roversState;
        secondsLeft = Math.max(0, Math.ceil(((ROVERS_MAX_STEPS - s.stepCount) * stepMs) / 1000));
        done = s.done || s.stepCount >= ROVERS_MAX_STEPS;
        const r0 = s.rovers[0];
        const r1 = s.rovers[1];
        m1Label = zh ? "🟦 你的飞船 HP" : "🟦 YOUR HP";
        m1Value = `♥ ${r0.health}/10`;
        m1Color = "cyan";
        m2Label = zh ? "🟥 敌机剩余 HP" : "🟥 RIVAL HP";
        m2Value = `♥ ${r1.health}/10`;
        m2Color = "rose";
        m3Label = zh ? "命中比分" : "HITS (1P:2P)";
        m3Value = `${r0.hits} : ${r1.hits}`;
        m3Color = "gold";

        const p1Won = r0.health > r1.health || (r0.health === r1.health && r0.score > r1.score);
        const tie = r0.health === r1.health && r0.score === r1.score;
        rank = p1Won ? "WIN" : tie ? "TIE" : "GG";
        verdictText = p1Won
          ? zh ? "🏆 太空狗斗获胜！精准激光压制！" : "🏆 DOGFIGHT VICTORY!"
          : tie
            ? zh ? "🤝 战成平手！" : "🤝 DRAW!"
            : zh ? "💥 护甲耗尽惜败！按 R 再战" : "💥 HULL DEPLETED! PRESS R";
        finalLeftLabel = zh ? "🟦 你的命中 / HP" : "🟦 Your Hits / HP";
        finalLeftValue = `${r0.hits}中 (HP ${r0.health})`;
        finalRightLabel = zh ? "🟥 对手命中 / HP" : "🟥 Rival Hits / HP";
        finalRightValue = `${r1.hits}中 (HP ${r1.health})`;

        statusTag = zh
          ? "⚔️ 鼠标指哪飞船转哪 · W/右键推进 · 左键/空格发射激光!"
          : "⚔️ MOUSE AIM · W/R-CLICK THRUST · L-CLICK/SPACE FIRE!";
        break;
      }
      case "fog": {
        const s = this.fogState;
        secondsLeft = Math.max(0, Math.ceil(((FOG_MAX_STEPS - s.stepCount) * stepMs) / 1000));
        done = s.done || s.stepCount >= FOG_MAX_STEPS;
        const u0 = s.units[0];
        const u1 = s.units[1];
        m1Label = zh ? "🟦 我方入库晶矿" : "🟦 YOUR VAULT";
        m1Value = `${s.bankedResources[0]} 颗 (${u0.score}分)`;
        m1Color = "cyan";
        m2Label = zh ? "🟥 敌方入库晶矿" : "🟥 RIVAL VAULT";
        m2Value = `${s.bankedResources[1]} 颗 (${u1.score}分)`;
        m2Color = "rose";
        m3Label = zh ? "你的状态" : "YOUR UNIT";
        m3Value = `HP ${u0.hp}${u0.shield > 0 ? `+${u0.shield}` : ""} · 背包${u0.cargo}/3`;
        m3Color = "emerald";

        fogCooldowns = {
          attackCd: u0.attackCd,
          dashCd: u0.dashCd,
          shieldCd: u0.shieldCd,
        };

        const p1Won =
          (!u1.alive && u0.alive) ||
          (u0.alive === u1.alive && u0.score > u1.score);
        const tie = u0.alive === u1.alive && u0.score === u1.score;
        rank = p1Won ? "WIN" : tie ? "TIE" : "GG";
        verdictText = p1Won
          ? zh ? "🏆 迷雾突袭大捷！资源与战术双赢！" : "🏆 TACTICAL VICTORY!"
          : tie
            ? zh ? "🤝 双方平分秋色！" : "🤝 DRAW!"
            : zh ? "💥 对手抢先赢下本局！按 R 再战" : "💥 RIVAL WON! PRESS R";
        finalLeftLabel = zh ? "🟦 我方得分(入库)" : "🟦 Your Score";
        finalLeftValue = `${u0.score} (${s.bankedResources[0]}颗)`;
        finalRightLabel = zh ? "🟥 敌方得分(入库)" : "🟥 Rival Score";
        finalRightValue = `${u1.score} (${s.bankedResources[1]}颗)`;

        statusTag =
          u0.cargo >= 3
            ? zh ? "🎒 背包已满 3 颗 — 快走回左上角我方金库自动存矿!" : "🎒 FULL CARGO — RETURN TOP-LEFT TO BANK!"
            : zh ? "⚔️ 空格采矿 · 回左上自动入库 · J/左键激光 · Shift闪现 · Q护盾" : "⚔️ SPACE MINE · J LASER · SHIFT DASH · Q SHIELD";
        break;
      }
    }

    if (secondsLeft > 0 && secondsLeft <= 5 && secondsLeft !== this.lastUrgentSec) {
      this.lastUrgentSec = secondsLeft;
      sfx.tickUrgent();
    }

    this.onHudUpdate({
      gameId: this.gameId,
      isPvp: isPvpGame(this.gameId),
      mode: this.mode,
      m1Label,
      m1Value,
      m1Color,
      m2Label,
      m2Value,
      m2Color,
      m3Label,
      m3Value,
      m3Color,
      secondsLeft,
      done,
      rank,
      verdictText,
      finalLeftLabel,
      finalLeftValue,
      finalRightLabel,
      finalRightValue,
      statusTag,
      fogCooldowns,
    });
  }

  private onFrame(deltaMS: number): void {
    const clampedMs = Math.min(deltaMS, 80);
    const dtSec = clampedMs / 1000;
    const stepMs = this.getStepMs();
    const isDone = this.isSimulationDone();

    if (!this.paused && !isDone) {
      this.tickAccumMs += clampedMs;
      while (this.tickAccumMs >= stepMs) {
        this.tickAccumMs -= stepMs;
        this.stepSimulationOnce();
        if (this.isSimulationDone()) {
          this.tickAccumMs = 0;
          break;
        }
      }
    }

    const alpha = isDone ? 1.0 : Math.min(1, this.tickAccumMs / stepMs);
    this.layoutActiveScene();

    const ctx: SceneRenderContext = {
      lang: this.lang,
      mode: this.mode,
      mouseBoardPos: this.mouseBoardPos,
    };

    switch (this.gameId) {
      case "workshop":
        this.workshopView.renderFrame(this.workshopState, alpha, dtSec, ctx);
        break;
      case "couriers":
        this.couriersView.renderFrame(this.couriersState, alpha, dtSec, ctx);
        break;
      case "blast":
        this.blastView.renderFrame(this.blastState, alpha, dtSec, ctx);
        break;
      case "rovers":
        this.roversView.renderFrame(this.roversState, alpha, dtSec, ctx);
        break;
      case "tug":
        this.tugView.renderFrame(this.tugState, alpha, dtSec, ctx);
        break;
      case "fog":
        this.fogView.renderFrame(this.fogState, alpha, dtSec, ctx);
        break;
    }
  }
}
