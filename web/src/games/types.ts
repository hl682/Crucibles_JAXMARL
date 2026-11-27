/**
 * Shared plugin contract for all Crucibles Arcade game modules (games 7-32).
 * Each pack file (web/src/games/<pack>Pack.ts) exports `GAMES: ArcadeGameModule[]`.
 * The arcade engine owns the single PixiJS Application and the single Three.js renderer;
 * modules only add children to the containers they are handed and must never create canvases.
 */

import type { Container } from "pixi.js";
import type { AtlasBank } from "../render/assets";
import type * as THREE from "three";

export type Lang = "zh" | "en";
export type PlayMode = "solo_ai" | "coop_2p" | "ai_duo";

export type GameFamily =
  | "remaster"
  | "platformer"
  | "twinstick"
  | "physics"
  | "raycast"
  | "three3d"
  | "strategy";

export type GameDimension = "2D" | "2.5D" | "FPV" | "3D";

export type MetricColor = "gold" | "cyan" | "emerald" | "rose";

/** Normalized per-frame input for ONE player, produced from keyboard+mouse or a gamepad. */
export interface PlayerInput {
  /** Left stick / WASD / arrows, each in [-1, 1]. +x = right, +y = DOWN on screen. */
  moveX: number;
  moveY: number;
  /** Board-space aim point (same coordinate system as the module's board). null when no pointer. */
  aimBoardX: number | null;
  aimBoardY: number | null;
  /** Right-stick aim vector in [-1, 1] (gamepad only; 0,0 when idle). */
  stickAimX: number;
  stickAimY: number;
  /** Held buttons. */
  primary: boolean; // Space / Left-click / gamepad A or RT
  secondary: boolean; // Right-click / gamepad B or LT
  dash: boolean; // Shift / gamepad RB
  skill: boolean; // Q / gamepad X
  /** Edge-triggered (true only on the first tick after the press). */
  primaryPressed: boolean;
  secondaryPressed: boolean;
  dashPressed: boolean;
  skillPressed: boolean;
  /** Board-space point of the most recent left-click (strategy games); consumed after one step. */
  clickBoardX: number | null;
  clickBoardY: number | null;
}

export function emptyInput(): PlayerInput {
  return {
    moveX: 0,
    moveY: 0,
    aimBoardX: null,
    aimBoardY: null,
    stickAimX: 0,
    stickAimY: 0,
    primary: false,
    secondary: false,
    dash: false,
    skill: false,
    primaryPressed: false,
    secondaryPressed: false,
    dashPressed: false,
    skillPressed: false,
    clickBoardX: null,
    clickBoardY: null,
  };
}

/** Text shown in the three HUD boxes + status banner + end-of-match modal. */
export interface GameHud {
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
  statusTag: string;
  done: boolean;
  /** "S"|"A"|"B"|"C" for co-op, "WIN"|"TIE"|"GG" for PvP. */
  rank: string;
  verdictText: string;
  finalLeftLabel: string;
  finalLeftValue: string;
  finalRightLabel: string;
  finalRightValue: string;
  /** Scalar used by the Human Baseline tracker: P1 score for PvP, team score for co-op. */
  baselineScore: number;
}

/** Host handle for the single shared Three.js renderer (only non-null for dimension "3D"). */
export interface ThreeHost {
  readonly renderer: THREE.WebGLRenderer;
  readonly scene: THREE.Scene;
  camera: THREE.PerspectiveCamera;
  /** Pixel size of the stage canvas area. */
  readonly width: number;
  readonly height: number;
  /** Load a .glb from ./assets/models/<name>.glb. Resolves null if the file is missing. */
  loadGlb(name: string): Promise<THREE.Object3D | null>;
  /** Load a PBR texture from ./assets/textures/<file>. */
  loadTexture(file: string, repeatX?: number, repeatY?: number): THREE.Texture;
  /** Install a rich atmospheric sky dome + fog + studio IBL tint for the current 3D scene. */
  setSkyPreset(preset: "sky" | "stadium" | "canyon" | "islands"): void;
  /** Configure subtle UnrealBloom glow intensity. */
  setBloom(strength: number, threshold?: number): void;
  /** Trigger micro camera shake on heavy 3D impacts/goals. */
  addShake(amount: number): void;
  /** Remove every object this module added (called from destroy()). */
  clearScene(): void;
}

export interface GameInitContext {
  /** Container this module owns; add all Pixi display objects here. */
  root: Container;
  atlas: AtlasBank;
  three: ThreeHost | null;
  lang: Lang;
}

export interface RenderContext {
  lang: Lang;
  mode: PlayMode;
  /** Current stage pixel size so FPV / split-screen modules can lay out themselves. */
  stageWidth: number;
  stageHeight: number;
}

export interface ArcadeGameModule {
  /** Unique web id, equals the Python env id (e.g. "nail_and_hammer_v2"). */
  id: string;
  family: GameFamily;
  dimension: GameDimension;
  isPvp: boolean;
  /** Fixed-step simulation period in milliseconds (e.g. 40 for 25Hz, 190 for grid games). */
  stepMs: number;

  titleZh: string;
  titleEn: string;
  /** Short card description, 1-2 sentences, plain language, no jargon. */
  descZh: string;
  descEn: string;
  /** 2-3 sentence "how to play" banner with concrete key names. */
  missionZh: string;
  missionEn: string;
  /** HTML snippet of <span><kbd>..</kbd> ..</span> controls (keyboard + mouse + gamepad). */
  controlsZh: string;
  controlsEn: string;

  /** Logical board size in pixels (the engine scales the root container to fit). */
  boardWidth: number;
  boardHeight: number;

  init(ctx: GameInitContext): void;
  restart(): void;
  /** Advance exactly one fixed step. p1 is the second player's input (human or AI-supplied). */
  step(p0: PlayerInput, p1: PlayerInput, mode: PlayMode): void;
  /** Heuristic AI controller for player idx (0 or 1) – returns a full PlayerInput. */
  aiInput(playerIdx: 0 | 1): PlayerInput;
  /** alpha in [0,1] is sub-step interpolation. */
  render(alpha: number, dtSec: number, rctx: RenderContext): void;
  hud(lang: Lang, mode: PlayMode): GameHud;
  isDone(): boolean;
  /** Gamepad rumble hint polled by the engine after each step: [p0Strength, p1Strength] in [0,1]. */
  consumeRumble(): [number, number];
  setVisible(visible: boolean): void;
  destroy(): void;
}

export interface GameBaselineRefs {
  randomScore: number;
  heuristicScore: number;
}
