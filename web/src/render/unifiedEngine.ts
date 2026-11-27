/**
 * Unified 32-Game Arcade Engine:
 * - Hosts 1 PixiJS v8 Application (2D / 2.5D / FPV Raycast + 3D overlay badges)
 * - Hosts 1 SharedThreeStage (Three.js WebGL + Blender .glb models, toggled on for 3D games)
 * - Polls Dual W3C Gamepads + Keyboard + Mouse seamlessly for all 32 games
 * - Runs all 6 flagship scenes + all 26 ArcadeGameModule scenes
 * - Emits live HUD snapshots + episode completion events for Human Baseline Calibration
 */

import { Application, Container } from "pixi.js";
import { sfx } from "../audio/sfx";
import { CatalogEntry, findCatalogEntry, FlagshipKey, GAME_CATALOG } from "../catalog/gameCatalog";
import {
  emptyInput,
  GameHud,
  Lang,
  MetricColor,
  PlayerInput,
  PlayMode,
} from "../games/types";
import { GamepadHub, GamepadSample } from "../input/gamepad";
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
import { BlastArenaSceneView } from "./blastArenaScene";
import { CouriersSceneView } from "./couriersScene";
import { FogTacticsSceneView } from "./fogTacticsScene";
import { OrbitalTugSceneView, TUG_SCALE } from "./orbitalTugScene";
import { RaycastRoversSceneView, ROVERS_SCALE } from "./raycastRoversScene";
import { SharedThreeStage } from "./threeStage";
import { SceneRenderContext, WorkshopSceneView } from "./workshopScene";

export interface UnifiedHudSnapshot extends GameHud {
  gameId: string;
  isPvp: boolean;
  mode: PlayMode;
  dimension: string;
  connectedGamepads: number;
  fogCooldowns?: { attackCd: number; dashCd: number; shieldCd: number };
}

const GRID_STEP_MS = 190;
const GRID_SHIFT_STEPS = 300;
const PHYS_STEP_MS = 40;

export class UnifiedArcadeEngine {
  public readonly app = new Application();
  public readonly atlas = new AtlasBank();
  public readonly three: SharedThreeStage;
  public readonly gamepads = new GamepadHub();

  // 6 Flagship Views + States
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

  // Lazily initialized containers for the 26 new modules
  private moduleContainers = new Map<string, Container>();
  private initializedModules = new Set<string>();

  public activeEntry: CatalogEntry = GAME_CATALOG[0];
  public mode: PlayMode = "solo_ai";
  public lang: Lang = "zh";
  public paused = false;
  public connectedGamepads = 0;
  public lastInputDevice = "Keyboard+Mouse";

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
  private pendingClick: [number, number] | null = null;

  // Edge latches for ArcadeGameModule PlayerInput
  private edgePrimary = [false, false];
  private edgeSecondary = [false, false];
  private edgeDash = [false, false];
  private edgeSkill = [false, false];
  private prevPadButtons = [
    { pri: false, sec: false, dsh: false, skl: false },
    { pri: false, sec: false, dsh: false, skl: false },
  ];

  private lastUrgentSec = -1;
  private episodeRecorded = false;

  constructor(
    private readonly hostEl: HTMLElement,
    private readonly onHudUpdate: (snap: UnifiedHudSnapshot) => void,
    private readonly onEpisodeFinish?: (envId: string, mode: PlayMode, score: number, device: string) => void,
    private readonly onGamepadCountChange?: (count: number) => void,
  ) {
    this.three = new SharedThreeStage(this.hostEl);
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

    this.app.canvas.style.position = "relative";
    this.app.canvas.style.zIndex = "1";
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
    this.selectGame("conveyor_workshop_v2", "solo_ai");

    window.addEventListener("resize", () => {
      this.three.resize();
      this.layoutActiveScene();
    });

    this.app.ticker.add((ticker) => {
      this.onFrame(ticker.deltaMS);
    });
  }

  private getStepMs(): number {
    if (this.activeEntry.module) return this.activeEntry.module.stepMs;
    const fk = this.activeEntry.flagshipKey;
    return fk === "rovers" || fk === "tug" ? PHYS_STEP_MS : GRID_STEP_MS;
  }

  private getActiveBoardSize(): { root: Container; bw: number; bh: number } {
    if (this.activeEntry.module) {
      const mod = this.activeEntry.module;
      return { root: this.moduleContainers.get(mod.id)!, bw: mod.boardWidth, bh: mod.boardHeight };
    }
    switch (this.activeEntry.flagshipKey) {
      case "workshop": return { root: this.workshopView.root, bw: this.workshopView.boardWidth, bh: this.workshopView.boardHeight };
      case "couriers": return { root: this.couriersView.root, bw: this.couriersView.boardWidth, bh: this.couriersView.boardHeight };
      case "blast": return { root: this.blastView.root, bw: this.blastView.boardWidth, bh: this.blastView.boardHeight };
      case "rovers": return { root: this.roversView.root, bw: this.roversView.boardWidth, bh: this.roversView.boardHeight };
      case "tug": return { root: this.tugView.root, bw: this.tugView.boardWidth, bh: this.tugView.boardHeight };
      default: return { root: this.fogView.root, bw: this.fogView.boardWidth, bh: this.fogView.boardHeight };
    }
  }

  private clientToBoard(clientX: number, clientY: number): [number, number] | null {
    const rect = this.app.canvas.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return null;
    const { root } = this.getActiveBoardSize();
    const sx = root.scale.x || 1;
    const sy = root.scale.y || 1;
    return [
      (clientX - rect.left - root.position.x) / sx,
      (clientY - rect.top - root.position.y) / sy,
    ];
  }

  private bindInputs(): void {
    window.addEventListener("keydown", (e) => {
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement) return;
      const code = e.code;
      if (["ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight", "Space"].includes(code)) e.preventDefault();
      sfx.unlock();
      this.lastInputDevice = "Keyboard+Mouse";
      if (code === "KeyR") { this.restart(); return; }

      const isNew = !this.heldKeys.has(code);
      this.heldKeys.add(code);

      if (code === "KeyA" || code === "KeyD") this.mouseSteerActive = false;
      if (isNew) {
        if (code === "Space" || code === "KeyE") this.edgePrimary[0] = true;
        if (code === "KeyQ") this.edgeSkill[0] = true;
        if (code === "ShiftLeft" || code === "KeyK") this.edgeDash[0] = true;
        if (code === "KeyJ") this.edgePrimary[0] = true;
        if (code === "Enter" || code === "NumpadEnter") this.edgePrimary[1] = true;
        if (code === "ShiftRight") this.edgeDash[1] = true;
        if (code === "Slash" || code === "Numpad0") this.edgeSkill[1] = true;
      }

      // Flagship queues
      const fk = this.activeEntry.flagshipKey;
      if (fk) {
        if (code === "KeyW") this.queuedP1 = ACTION_UP;
        else if (code === "KeyS") this.queuedP1 = ACTION_DOWN;
        else if (code === "KeyA") this.queuedP1 = ACTION_LEFT;
        else if (code === "KeyD") this.queuedP1 = ACTION_RIGHT;
        else if (code === "Space" || code === "KeyE") {
          if (fk === "blast") this.queuedBombP1 = true;
          else if (fk === "fog") this.queuedSkillP1 = ACTION_HARVEST;
          else this.queuedP1 = ACTION_INTERACT;
        } else if (fk === "fog" && code === "KeyJ") this.queuedSkillP1 = ACTION_ATTACK;
        else if (fk === "fog" && (code === "ShiftLeft" || code === "KeyK")) this.queuedSkillP1 = ACTION_DASH;
        else if (fk === "fog" && code === "KeyQ") this.queuedSkillP1 = ACTION_SHIELD;

        if (code === "ArrowUp") this.queuedP2 = ACTION_UP;
        else if (code === "ArrowDown") this.queuedP2 = ACTION_DOWN;
        else if (code === "ArrowLeft") this.queuedP2 = ACTION_LEFT;
        else if (code === "ArrowRight") this.queuedP2 = ACTION_RIGHT;
        else if (code === "Enter" || code === "NumpadEnter") {
          if (fk === "blast") this.queuedBombP2 = true;
          else if (fk === "fog") this.queuedSkillP2 = ACTION_HARVEST;
          else this.queuedP2 = ACTION_INTERACT;
        }
      }
    });

    window.addEventListener("keyup", (e) => this.heldKeys.delete(e.code));

    const canvas = this.app.canvas;
    canvas.addEventListener("pointermove", (e) => {
      const pt = this.clientToBoard(e.clientX, e.clientY);
      if (pt) {
        this.mouseBoardPos = pt;
        this.mouseSteerActive = true;
      }
    });
    canvas.addEventListener("pointerdown", (e) => {
      sfx.unlock();
      this.lastInputDevice = "Keyboard+Mouse";
      const pt = this.clientToBoard(e.clientX, e.clientY);
      if (pt) this.mouseBoardPos = pt;
      if (e.button === 0) {
        this.mouseLeftDown = true;
        this.queuedMouseFire = true;
        this.edgePrimary[0] = true;
        if (pt) this.pendingClick = pt;
        if (this.activeEntry.flagshipKey === "blast") this.queuedBombP1 = true;
        if (this.activeEntry.flagshipKey === "fog") this.queuedSkillP1 = ACTION_ATTACK;
      } else if (e.button === 2) {
        this.mouseRightDown = true;
        this.edgeSecondary[0] = true;
        if (this.activeEntry.flagshipKey === "fog") this.queuedSkillP1 = ACTION_SHIELD;
      }
    });
    window.addEventListener("pointerup", (e) => {
      if (e.button === 0) this.mouseLeftDown = false;
      if (e.button === 2) this.mouseRightDown = false;
    });
    canvas.addEventListener("contextmenu", (e) => e.preventDefault());
  }

  public triggerFogSkill(act: number): void {
    sfx.unlock();
    if (this.activeEntry.flagshipKey === "fog") this.queuedSkillP1 = act;
  }

  public selectGame(envId: string, mode?: PlayMode): void {
    const entry = findCatalogEntry(envId);
    // Hide previous active view
    this.hideAllViews();

    this.activeEntry = entry;
    if (mode) this.mode = mode;

    const is3D = entry.dimension === "3D";
    this.three.setActive(is3D);

    if (entry.module) {
      const mod = entry.module;
      if (!this.initializedModules.has(mod.id)) {
        const root = new Container();
        this.app.stage.addChild(root);
        this.moduleContainers.set(mod.id, root);
        mod.init({
          root,
          atlas: this.atlas,
          three: is3D ? this.three : null,
          lang: this.lang,
        });
        this.initializedModules.add(mod.id);
      }
      mod.setVisible(true);
    } else {
      const fk = entry.flagshipKey!;
      this.workshopView.root.visible = fk === "workshop";
      this.couriersView.root.visible = fk === "couriers";
      this.blastView.root.visible = fk === "blast";
      this.roversView.root.visible = fk === "rovers";
      this.tugView.root.visible = fk === "tug";
      this.fogView.root.visible = fk === "fog";
    }

    this.restart();
  }

  private hideAllViews(): void {
    this.workshopView.root.visible = false;
    this.couriersView.root.visible = false;
    this.blastView.root.visible = false;
    this.roversView.root.visible = false;
    this.tugView.root.visible = false;
    this.fogView.root.visible = false;
    for (const e of GAME_CATALOG) {
      if (e.module && this.initializedModules.has(e.id)) {
        e.module.setVisible(false);
      }
    }
  }

  public setMode(mode: PlayMode): void {
    this.mode = mode;
    this.restart();
  }

  public setLang(lang: Lang): void {
    this.lang = lang;
    this.emitHud();
  }

  public restart(): void {
    this.tickAccumMs = 0;
    this.lastUrgentSec = -1;
    this.episodeRecorded = false;
    this.queuedP1 = null;
    this.queuedP2 = null;
    this.queuedBombP1 = false;
    this.queuedBombP2 = false;
    this.queuedSkillP1 = 0;
    this.queuedSkillP2 = 0;
    this.pendingClick = null;

    if (this.activeEntry.module) {
      this.activeEntry.module.restart();
    } else {
      switch (this.activeEntry.flagshipKey) {
        case "workshop": this.workshopState = createWorkshopState(); this.workshopView.resetVfx(); break;
        case "couriers": this.couriersState = createCouriersState(); this.couriersView.resetVfx(); break;
        case "blast": this.blastState = createBlastState(); this.blastView.resetVfx(); break;
        case "rovers": this.roversState = createRoversState(); this.roversView.resetVfx(); break;
        case "tug": this.tugState = createTugState(); this.tugView.resetVfx(); break;
        case "fog": this.fogState = createFogState(); this.fogView.resetVfx(); break;
      }
    }
    this.layoutActiveScene();
    this.emitHud();
  }

  private layoutActiveScene(): void {
    const w = this.app.renderer.width;
    const h = this.app.renderer.height;
    const { root, bw, bh } = this.getActiveBoardSize();
    const pad = this.activeEntry.dimension === "3D" ? 0 : 12;
    const scale = Math.min((w - pad) / bw, (h - pad) / bh);
    root.scale.set(scale);
    root.position.set(Math.floor((w - bw * scale) * 0.5), Math.floor((h - bh * scale) * 0.5));
  }

  private buildPlayerInput(slot: 0 | 1, pad: GamepadSample): PlayerInput {
    const inp = emptyInput();
    if (slot === 0) {
      if (this.heldKeys.has("KeyA")) inp.moveX -= 1;
      if (this.heldKeys.has("KeyD")) inp.moveX += 1;
      if (this.heldKeys.has("KeyW")) inp.moveY -= 1;
      if (this.heldKeys.has("KeyS")) inp.moveY += 1;
      if (this.mode === "solo_ai") {
        if (this.heldKeys.has("ArrowLeft")) inp.moveX -= 1;
        if (this.heldKeys.has("ArrowRight")) inp.moveX += 1;
        if (this.heldKeys.has("ArrowUp")) inp.moveY -= 1;
        if (this.heldKeys.has("ArrowDown")) inp.moveY += 1;
      }
      inp.primary = this.heldKeys.has("Space") || this.heldKeys.has("KeyE") || this.heldKeys.has("KeyJ") || this.mouseLeftDown;
      inp.secondary = this.mouseRightDown;
      inp.dash = this.heldKeys.has("ShiftLeft") || this.heldKeys.has("KeyK");
      inp.skill = this.heldKeys.has("KeyQ");
      if (this.mouseBoardPos) {
        inp.aimBoardX = this.mouseBoardPos[0];
        inp.aimBoardY = this.mouseBoardPos[1];
      }
      if (this.pendingClick) {
        inp.clickBoardX = this.pendingClick[0];
        inp.clickBoardY = this.pendingClick[1];
        this.pendingClick = null;
      }
    } else {
      if (this.heldKeys.has("ArrowLeft")) inp.moveX -= 1;
      if (this.heldKeys.has("ArrowRight")) inp.moveX += 1;
      if (this.heldKeys.has("ArrowUp")) inp.moveY -= 1;
      if (this.heldKeys.has("ArrowDown")) inp.moveY += 1;
      inp.primary = this.heldKeys.has("Enter") || this.heldKeys.has("NumpadEnter");
      inp.dash = this.heldKeys.has("ShiftRight");
      inp.skill = this.heldKeys.has("Slash") || this.heldKeys.has("Numpad0");
    }

    // Merge Gamepad sample
    if (pad.connected) {
      if (Math.hypot(pad.moveX, pad.moveY) > 0.1) {
        inp.moveX = pad.moveX;
        inp.moveY = pad.moveY;
        this.lastInputDevice = "Gamepad";
      }
      inp.stickAimX = pad.stickAimX;
      inp.stickAimY = pad.stickAimY;
      if (pad.primary) { inp.primary = true; this.lastInputDevice = "Gamepad"; }
      if (pad.secondary) inp.secondary = true;
      if (pad.dash) inp.dash = true;
      if (pad.skill) inp.skill = true;
    }

    // Edge triggers (keyboard/mouse OR gamepad rising edge)
    const prev = this.prevPadButtons[slot];
    inp.primaryPressed = this.edgePrimary[slot] || (pad.primary && !prev.pri);
    inp.secondaryPressed = this.edgeSecondary[slot] || (pad.secondary && !prev.sec);
    inp.dashPressed = this.edgeDash[slot] || (pad.dash && !prev.dsh);
    inp.skillPressed = this.edgeSkill[slot] || (pad.skill && !prev.skl);
    prev.pri = pad.primary; prev.sec = pad.secondary; prev.dsh = pad.dash; prev.skl = pad.skill;
    this.edgePrimary[slot] = false;
    this.edgeSecondary[slot] = false;
    this.edgeDash[slot] = false;
    this.edgeSkill[slot] = false;

    inp.moveX = Math.max(-1, Math.min(1, inp.moveX));
    inp.moveY = Math.max(-1, Math.min(1, inp.moveY));
    return inp;
  }

  private pollCardinalFromInput(inp: PlayerInput): number {
    if (inp.primary) return ACTION_INTERACT;
    if (Math.abs(inp.moveX) < 0.25 && Math.abs(inp.moveY) < 0.25) return ACTION_NOOP;
    return Math.abs(inp.moveX) >= Math.abs(inp.moveY)
      ? inp.moveX > 0 ? ACTION_RIGHT : ACTION_LEFT
      : inp.moveY > 0 ? ACTION_DOWN : ACTION_UP;
  }

  private pollMoveOnlyFromInput(inp: PlayerInput): number {
    if (Math.abs(inp.moveX) < 0.25 && Math.abs(inp.moveY) < 0.25) return ACTION_NOOP;
    return Math.abs(inp.moveX) >= Math.abs(inp.moveY)
      ? inp.moveX > 0 ? ACTION_RIGHT : ACTION_LEFT
      : inp.moveY > 0 ? ACTION_DOWN : ACTION_UP;
  }

  private isSimulationDone(): boolean {
    if (this.activeEntry.module) return this.activeEntry.module.isDone();
    switch (this.activeEntry.flagshipKey) {
      case "workshop": return this.workshopState.stepCount >= GRID_SHIFT_STEPS;
      case "couriers": return this.couriersState.stepCount >= GRID_SHIFT_STEPS;
      case "blast": return this.blastState.done || this.blastState.stepCount >= BLAST_MAX_STEPS;
      case "rovers": return this.roversState.done || this.roversState.stepCount >= ROVERS_MAX_STEPS;
      case "tug": return this.tugState.done || this.tugState.stepCount >= TUG_MAX_STEPS;
      default: return this.fogState.done || this.fogState.stepCount >= FOG_MAX_STEPS;
    }
  }

  private stepOnce(pad0: GamepadSample, pad1: GamepadSample): void {
    const p0Human = this.buildPlayerInput(0, pad0);
    const p1Human = this.buildPlayerInput(1, pad1);

    if (this.activeEntry.module) {
      const mod = this.activeEntry.module;
      const in0 = this.mode === "ai_duo" ? mod.aiInput(0) : p0Human;
      const in1 = this.mode === "coop_2p" ? p1Human : mod.aiInput(1);
      mod.step(in0, in1, this.mode);
      const [r0, r1] = mod.consumeRumble();
      if (r0 > 0) this.gamepads.rumble(0, r0);
      if (r1 > 0) this.gamepads.rumble(1, r1);
      if (mod.isDone()) sfx.finishRank();
      this.emitHud();
      return;
    }

    // 6 Flagship simulations (now also Gamepad-enabled!)
    const fk: FlagshipKey = this.activeEntry.flagshipKey!;
    if (fk === "workshop") {
      const a0 = this.mode === "ai_duo" ? chooseWorkshopPartnerAction(this.workshopState, 0) : (this.queuedP1 ?? this.pollCardinalFromInput(p0Human));
      const a1 = this.mode === "coop_2p" ? (this.queuedP2 ?? this.pollCardinalFromInput(p1Human)) : chooseWorkshopPartnerAction(this.workshopState, 1);
      this.queuedP1 = null; this.queuedP2 = null;
      const { state, events } = stepWorkshop(this.workshopState, a0, a1);
      this.workshopState = state; this.workshopView.onEvents(events, this.lang);
      if (state.stepCount >= GRID_SHIFT_STEPS) sfx.finishRank();
    } else if (fk === "couriers") {
      const a0 = this.mode === "ai_duo" ? chooseCouriersPartnerAction(this.couriersState, 0) : (this.queuedP1 ?? this.pollCardinalFromInput(p0Human));
      const a1 = this.mode === "coop_2p" ? (this.queuedP2 ?? this.pollCardinalFromInput(p1Human)) : chooseCouriersPartnerAction(this.couriersState, 1);
      this.queuedP1 = null; this.queuedP2 = null;
      const { state, events } = stepCouriers(this.couriersState, a0, a1);
      this.couriersState = state; this.couriersView.onEvents(events, this.lang);
      if (state.stepCount >= GRID_SHIFT_STEPS) sfx.finishRank();
    } else if (fk === "blast") {
      const a0 = this.mode === "ai_duo" ? chooseBlastPartnerAction(this.blastState, 0) : (this.queuedP1 ?? this.pollMoveOnlyFromInput(p0Human));
      const a1 = this.mode === "coop_2p" ? (this.queuedP2 ?? this.pollMoveOnlyFromInput(p1Human)) : chooseBlastPartnerAction(this.blastState, 1);
      const b0 = this.mode === "ai_duo" ? a0 === ACTION_INTERACT : (this.queuedBombP1 || p0Human.primary);
      const b1 = this.mode === "coop_2p" ? (this.queuedBombP2 || p1Human.primary) : a1 === ACTION_INTERACT;
      this.queuedP1 = null; this.queuedP2 = null; this.queuedBombP1 = false; this.queuedBombP2 = false;
      const { state, events } = stepBlast(this.blastState, a0, a1, [b0, b1]);
      this.blastState = state; this.blastView.onEvents(events, this.lang);
      if (state.done) sfx.finishRank();
    } else if (fk === "rovers") {
      const mkCtrl = (idx: 0 | 1, inp: PlayerInput): RoverMultiControl => {
        const rv = this.roversState.rovers[idx];
        let steer = Math.abs(inp.moveX) > 0.2 ? Math.sign(inp.moveX) : 0;
        if (idx === 0 && this.mouseSteerActive && this.mouseBoardPos && Math.abs(inp.moveX) < 0.2) {
          const tAng = Math.atan2(this.mouseBoardPos[1] / ROVERS_SCALE - rv.pos[1], this.mouseBoardPos[0] / ROVERS_SCALE - rv.pos[0]);
          steer = steerTowardAngle(rv.theta, rv.omega, tAng);
        } else if (Math.hypot(inp.stickAimX, inp.stickAimY) > 0.3) {
          steer = steerTowardAngle(rv.theta, rv.omega, Math.atan2(inp.stickAimY, inp.stickAimX));
        }
        const thrust = inp.moveY < -0.25 || (idx === 0 && this.mouseRightDown) ? 1.0 : inp.moveY > 0.3 ? -0.65 : 0.0;
        return {
          steer,
          thrust,
          fire: inp.primary || (idx === 0 && this.queuedMouseFire),
        };
      };
      const c0 = this.mode === "ai_duo" ? chooseRoversPartnerAction(this.roversState, 0) : mkCtrl(0, p0Human);
      const c1 = this.mode === "coop_2p" ? mkCtrl(1, p1Human) : chooseRoversPartnerAction(this.roversState, 1);
      this.queuedMouseFire = false;
      const { state, events } = stepRovers(this.roversState, c0, c1);
      this.roversState = state; this.roversView.onEvents(events, this.lang);
      if (state.done) sfx.finishRank();
    } else if (fk === "tug") {
      const mkCtrl = (idx: 0 | 1, inp: PlayerInput): TugMultiControl => {
        const b = this.tugState.bodies[idx];
        let steer = Math.abs(inp.moveX) > 0.2 ? Math.sign(inp.moveX) : 0;
        if (idx === 0 && this.mouseSteerActive && this.mouseBoardPos && Math.abs(inp.moveX) < 0.2) {
          const tAng = Math.atan2(this.mouseBoardPos[1] / TUG_SCALE - b.pos[1], this.mouseBoardPos[0] / TUG_SCALE - b.pos[0]);
          steer = steerTugTowardAngle(b.angle, b.angVel, tAng);
        } else if (Math.hypot(inp.stickAimX, inp.stickAimY) > 0.3) {
          steer = steerTugTowardAngle(b.angle, b.angVel, Math.atan2(inp.stickAimY, inp.stickAimX));
        }
        const thrust = inp.moveY < -0.25 || (idx === 0 && this.mouseRightDown) ? 1.0 : inp.moveY > 0.3 ? -0.7 : 0.0;
        return {
          steer,
          thrust,
          boost: inp.primary || (idx === 0 && this.queuedMouseFire),
        };
      };
      const c0 = this.mode === "ai_duo" ? chooseTugPartnerAction(this.tugState, 0) : mkCtrl(0, p0Human);
      const c1 = this.mode === "coop_2p" ? mkCtrl(1, p1Human) : chooseTugPartnerAction(this.tugState, 1);
      this.queuedMouseFire = false;
      const { state, events } = stepTug(this.tugState, c0, c1);
      this.tugState = state; this.tugView.onEvents(events, this.lang);
      if (state.done) sfx.finishRank();
    } else if (fk === "fog") {
      const a0 = this.mode === "ai_duo" ? chooseFogPartnerAction(this.fogState, 0) : (this.queuedP1 ?? this.pollMoveOnlyFromInput(p0Human));
      const sk0 = this.mode === "ai_duo" ? (a0 >= 5 ? a0 : 0) : (this.queuedSkillP1 || (p0Human.primary ? ACTION_HARVEST : p0Human.dash ? ACTION_DASH : p0Human.skill ? ACTION_SHIELD : 0));
      const a1 = this.mode === "coop_2p" ? (this.queuedP2 ?? this.pollMoveOnlyFromInput(p1Human)) : chooseFogPartnerAction(this.fogState, 1);
      const sk1 = this.mode === "coop_2p" ? (this.queuedSkillP2 || (p1Human.primary ? ACTION_HARVEST : 0)) : (a1 >= 5 ? a1 : 0);
      this.queuedP1 = null; this.queuedP2 = null; this.queuedSkillP1 = 0; this.queuedSkillP2 = 0;
      const { state, events } = stepFog(this.fogState, a0, a1, [sk0, sk1]);
      this.fogState = state; this.fogView.onEvents(events, this.lang);
      if (state.done) sfx.finishRank();
    }

    this.emitHud();
  }

  private buildFlagshipHud(): { hud: GameHud; fogCooldowns?: UnifiedHudSnapshot["fogCooldowns"] } {
    const zh = this.lang === "zh";
    const stepMs = this.getStepMs();
    const fk = this.activeEntry.flagshipKey!;
    if (fk === "workshop") {
      const s = this.workshopState;
      const done = s.stepCount >= GRID_SHIFT_STEPS;
      const rank = s.score >= 150 ? "S" : s.score >= 95 ? "A" : s.score >= 45 ? "B" : "C";
      return {
        hud: {
          m1Label: zh ? "🤝 团队得分" : "TEAM SCORE", m1Value: String(s.score), m1Color: "gold",
          m2Label: zh ? "连击倍率" : "COMBO", m2Value: `x${Math.max(1, s.combo + 1)}`, m2Color: "cyan",
          m3Label: zh ? "已交晶核" : "DELIVERED", m3Value: String(s.deliveries), m3Color: "emerald",
          secondsLeft: Math.max(0, Math.ceil(((GRID_SHIFT_STEPS - s.stepCount) * stepMs) / 1000)),
          statusTag: s.cutterJammed[0] || s.cutterJammed[1] ? (zh ? "⚠️ 切割机卡死 — 按空格修好!" : "⚠️ CUTTER JAMMED!") : (zh ? "上机切蓝 · 下机切红 · 合黄金核" : "BLUE TOP · RED BOT · FUSE CENTER"),
          done, rank, verdictText: zh ? "🤝 工坊合作班次完成！" : "🤝 CO-OP SHIFT COMPLETE!",
          finalLeftLabel: zh ? "团队总分" : "Team Score", finalLeftValue: String(s.score),
          finalRightLabel: zh ? "交付晶核" : "Delivered", finalRightValue: String(s.deliveries),
          baselineScore: s.score,
        },
      };
    }
    if (fk === "couriers") {
      const s = this.couriersState;
      const done = s.stepCount >= GRID_SHIFT_STEPS;
      const rank = s.score >= 165 ? "S" : s.score >= 105 ? "A" : s.score >= 55 ? "B" : "C";
      return {
        hud: {
          m1Label: zh ? "🤝 团队得分" : "TEAM SCORE", m1Value: String(s.score), m1Color: "gold",
          m2Label: zh ? "连击倍率" : "COMBO", m2Value: `x${Math.max(1, s.combo + 1)}`, m2Color: "cyan",
          m3Label: zh ? "送达快递" : "DELIVERED", m3Value: String(s.deliveries), m3Color: "emerald",
          secondsLeft: Math.max(0, Math.ceil(((GRID_SHIFT_STEPS - s.stepCount) * stepMs) / 1000)),
          statusTag: s.empTimer > 0 ? (zh ? "🛡️ EMP 生效中 — 快冲刺送货!" : "🛡️ EMP ACTIVE!") : (zh ? "左屋打包 → 中继窗递给右屋队友" : "PACK LEFT → PASS AT WINDOW"),
          done, rank, verdictText: zh ? "🤝 快递接力班次完成！" : "🤝 RELAY SHIFT COMPLETE!",
          finalLeftLabel: zh ? "团队总分" : "Team Score", finalLeftValue: String(s.score),
          finalRightLabel: zh ? "送达包裹" : "Delivered", finalRightValue: String(s.deliveries),
          baselineScore: s.score,
        },
      };
    }
    if (fk === "tug") {
      const s = this.tugState;
      const done = s.done || s.stepCount >= TUG_MAX_STEPS;
      const pct = Math.round(s.dockedProgress * 100);
      const rank = s.score >= 200 ? "S" : s.score >= 100 ? "A" : s.score >= 40 ? "B" : "C";
      return {
        hud: {
          m1Label: zh ? "🤝 团队得分" : "TEAM SCORE", m1Value: String(s.score), m1Color: "gold",
          m2Label: zh ? "跃迁门读条" : "DOCK HOLD", m2Value: `${pct}%`, m2Color: "cyan",
          m3Label: zh ? "成功对接" : "DOCKED", m3Value: String(s.deliveries), m3Color: "emerald",
          secondsLeft: Math.max(0, Math.ceil(((TUG_MAX_STEPS - s.stepCount) * stepMs) / 1000)),
          statusTag: pct > 0 ? (zh ? `🎯 进圈读条 ${pct}%!` : `🎯 DOCKING ${pct}%!`) : (zh ? "鼠标/AD瞄准 · W推进 · 左键氮气" : "AIM · W THRUST · CLICK BOOST"),
          done, rank, verdictText: zh ? "🤝 轨道拖船任务完成！" : "🤝 ORBITAL SALVAGE COMPLETE!",
          finalLeftLabel: zh ? "团队总分" : "Team Score", finalLeftValue: String(s.score),
          finalRightLabel: zh ? "成功对接" : "Docked", finalRightValue: String(s.deliveries),
          baselineScore: s.score,
        },
      };
    }
    if (fk === "blast") {
      const s = this.blastState;
      const done = s.done || s.stepCount >= BLAST_MAX_STEPS;
      const p1 = s.agentScore[0], p2 = s.agentScore[1];
      const win = (!s.agentAlive[1] && s.agentAlive[0]) || (s.agentAlive[0] === s.agentAlive[1] && p1 > p2);
      const tie = s.agentAlive[0] === s.agentAlive[1] && p1 === p2;
      return {
        hud: {
          m1Label: zh ? "🟦 你 (1P) 得分" : "🟦 P1 SCORE", m1Value: String(p1), m1Color: "cyan",
          m2Label: zh ? "🟥 对手得分" : "🟥 RIVAL SCORE", m2Value: String(p2), m2Color: "rose",
          m3Label: zh ? "你的装备" : "YOUR GEAR", m3Value: `💣${s.agentMaxBombs[0]} 🔥${s.agentRange[0]}`, m3Color: "gold",
          secondsLeft: Math.max(0, Math.ceil(((BLAST_MAX_STEPS - s.stepCount) * stepMs) / 1000)),
          statusTag: zh ? "⚔️ 边跑边按空格放炸弹 · 吃道具封杀红方" : "⚔️ DROP BOMBS · COLLECT POWERUPS",
          done, rank: win ? "WIN" : tie ? "TIE" : "GG",
          verdictText: win ? (zh ? "🏆 你赢了！" : "🏆 VICTORY!") : tie ? (zh ? "🤝 平局！" : "🤝 DRAW!") : (zh ? "💥 惜败！按 R 再战" : "💥 DEFEATED!"),
          finalLeftLabel: zh ? "你的得分" : "Your Score", finalLeftValue: String(p1),
          finalRightLabel: zh ? "对手得分" : "Rival Score", finalRightValue: String(p2),
          baselineScore: p1 - p2,
        },
      };
    }
    if (fk === "rovers") {
      const s = this.roversState;
      const done = s.done || s.stepCount >= ROVERS_MAX_STEPS;
      const r0 = s.rovers[0], r1 = s.rovers[1];
      const win = r0.health > r1.health || (r0.health === r1.health && r0.score > r1.score);
      const tie = r0.health === r1.health && r0.score === r1.score;
      return {
        hud: {
          m1Label: zh ? "🟦 你的飞船 HP" : "🟦 YOUR HP", m1Value: `♥ ${r0.health}/10`, m1Color: "cyan",
          m2Label: zh ? "🟥 敌机 HP" : "🟥 RIVAL HP", m2Value: `♥ ${r1.health}/10`, m2Color: "rose",
          m3Label: zh ? "命中比分" : "HITS", m3Value: `${r0.hits} : ${r1.hits}`, m3Color: "gold",
          secondsLeft: Math.max(0, Math.ceil(((ROVERS_MAX_STEPS - s.stepCount) * stepMs) / 1000)),
          statusTag: zh ? "⚔️ 鼠标瞄准 · W推进 · 左键/空格发射激光" : "⚔️ MOUSE AIM · W THRUST · CLICK FIRE",
          done, rank: win ? "WIN" : tie ? "TIE" : "GG",
          verdictText: win ? (zh ? "🏆 太空狗斗获胜！" : "🏆 DOGFIGHT VICTORY!") : (zh ? "💥 护甲耗尽！按 R 再战" : "💥 HULL DEPLETED!"),
          finalLeftLabel: zh ? "你的命中 / HP" : "Your Hits", finalLeftValue: `${r0.hits} (HP ${r0.health})`,
          finalRightLabel: zh ? "对手命中 / HP" : "Rival Hits", finalRightValue: `${r1.hits} (HP ${r1.health})`,
          baselineScore: r0.score - r1.score,
        },
      };
    }
    const s = this.fogState;
    const done = s.done || s.stepCount >= FOG_MAX_STEPS;
    const u0 = s.units[0], u1 = s.units[1];
    const win = (!u1.alive && u0.alive) || (u0.alive === u1.alive && u0.score > u1.score);
    const tie = u0.alive === u1.alive && u0.score === u1.score;
    return {
      hud: {
        m1Label: zh ? "🟦 我方入库" : "🟦 YOUR VAULT", m1Value: `${s.bankedResources[0]}颗 (${u0.score})`, m1Color: "cyan",
        m2Label: zh ? "🟥 敌方入库" : "🟥 RIVAL VAULT", m2Value: `${s.bankedResources[1]}颗 (${u1.score})`, m2Color: "rose",
        m3Label: zh ? "状态/背包" : "STATUS", m3Value: `HP ${u0.hp} · 矿${u0.cargo}/3`, m3Color: "emerald",
        secondsLeft: Math.max(0, Math.ceil(((FOG_MAX_STEPS - s.stepCount) * stepMs) / 1000)),
        statusTag: zh ? "⚔️ 空格采矿 · J激光 · Shift闪现 · Q护盾" : "⚔️ SPACE MINE · J LASER · SHIFT DASH · Q SHIELD",
        done, rank: win ? "WIN" : tie ? "TIE" : "GG",
        verdictText: win ? (zh ? "🏆 迷雾突袭大捷！" : "🏆 TACTICAL VICTORY!") : (zh ? "💥 对手抢先获胜" : "💥 RIVAL WON!"),
        finalLeftLabel: zh ? "我方得分" : "Your Score", finalLeftValue: String(u0.score),
        finalRightLabel: zh ? "敌方得分" : "Rival Score", finalRightValue: String(u1.score),
        baselineScore: u0.score - u1.score,
      },
      fogCooldowns: { attackCd: u0.attackCd, dashCd: u0.dashCd, shieldCd: u0.shieldCd },
    };
  }

  private emitHud(): void {
    let hud: GameHud;
    let fogCooldowns: UnifiedHudSnapshot["fogCooldowns"];
    if (this.activeEntry.module) {
      hud = this.activeEntry.module.hud(this.lang, this.mode);
    } else {
      const res = this.buildFlagshipHud();
      hud = res.hud;
      fogCooldowns = res.fogCooldowns;
    }

    if (hud.secondsLeft > 0 && hud.secondsLeft <= 5 && hud.secondsLeft !== this.lastUrgentSec) {
      this.lastUrgentSec = hud.secondsLeft;
      sfx.tickUrgent();
    }

    if (hud.done && !this.episodeRecorded) {
      this.episodeRecorded = true;
      this.onEpisodeFinish?.(this.activeEntry.id, this.mode, hud.baselineScore, this.lastInputDevice);
    }

    this.onHudUpdate({
      ...hud,
      gameId: this.activeEntry.id,
      isPvp: this.activeEntry.isPvp,
      mode: this.mode,
      dimension: this.activeEntry.dimension,
      connectedGamepads: this.connectedGamepads,
      fogCooldowns,
    });
  }

  private onFrame(deltaMS: number): void {
    const [pad0, pad1, padCount] = this.gamepads.poll();
    if (padCount !== this.connectedGamepads) {
      this.connectedGamepads = padCount;
      this.onGamepadCountChange?.(padCount);
    }
    if (pad0.startPressed || pad1.startPressed) {
      this.restart();
      return;
    }

    const clampedMs = Math.min(deltaMS, 80);
    const dtSec = clampedMs / 1000;
    const stepMs = this.getStepMs();
    const isDone = this.isSimulationDone();

    if (!this.paused && !isDone) {
      this.tickAccumMs += clampedMs;
      while (this.tickAccumMs >= stepMs) {
        this.tickAccumMs -= stepMs;
        this.stepOnce(pad0, pad1);
        if (this.isSimulationDone()) {
          this.tickAccumMs = 0;
          break;
        }
      }
    }

    const alpha = isDone ? 1.0 : Math.min(1, this.tickAccumMs / stepMs);
    this.layoutActiveScene();

    if (this.activeEntry.module) {
      this.activeEntry.module.render(alpha, dtSec, {
        lang: this.lang,
        mode: this.mode,
        stageWidth: this.app.renderer.width,
        stageHeight: this.app.renderer.height,
      });
      if (this.three.isActive()) this.three.renderFrame();
    } else {
      const ctx: SceneRenderContext = { lang: this.lang, mode: this.mode, mouseBoardPos: this.mouseBoardPos };
      switch (this.activeEntry.flagshipKey) {
        case "workshop": this.workshopView.renderFrame(this.workshopState, alpha, dtSec, ctx); break;
        case "couriers": this.couriersView.renderFrame(this.couriersState, alpha, dtSec, ctx); break;
        case "blast": this.blastView.renderFrame(this.blastState, alpha, dtSec, ctx); break;
        case "rovers": this.roversView.renderFrame(this.roversState, alpha, dtSec, ctx); break;
        case "tug": this.tugView.renderFrame(this.tugState, alpha, dtSec, ctx); break;
        case "fog": this.fogView.renderFrame(this.fogState, alpha, dtSec, ctx); break;
      }
    }
  }
}

export type { MetricColor };
