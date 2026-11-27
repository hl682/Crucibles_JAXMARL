/**
 * Shared scaffolding for the Strategy Pack (batch 7): click/cursor decoding, AI-action transport,
 * a base class implementing the boilerplate of ArcadeGameModule, and small Pixi helpers.
 *
 * AI transport: `aiInput(idx)` returns a PlayerInput whose `clickBoardX` is the sentinel AI_ACT_X and
 * whose `clickBoardY` carries the already-encoded discrete action (same integers as the Python env).
 * Humans never produce that sentinel, so `decodeAi()` cleanly separates the two.
 */

import { Container, Graphics, Text } from "pixi.js";
import type { AtlasBank } from "../render/assets";
import { VfxManager } from "../render/vfx";
import {
  emptyInput,
  type ArcadeGameModule,
  type GameDimension,
  type GameFamily,
  type GameHud,
  type GameInitContext,
  type Lang,
  type MetricColor,
  type PlayMode,
  type PlayerInput,
  type RenderContext,
} from "./types";

export const AI_ACT_X = -7777;

export function aiInputFor(action: number): PlayerInput {
  const inp = emptyInput();
  inp.clickBoardX = AI_ACT_X;
  inp.clickBoardY = action;
  return inp;
}

/** Returns the pre-encoded discrete action carried by an AI input, or null for human input. */
export function decodeAi(inp: PlayerInput): number | null {
  if (inp.clickBoardX === AI_ACT_X && inp.clickBoardY !== null) return inp.clickBoardY;
  return null;
}

export const clamp = (v: number, lo: number, hi: number): number => Math.max(lo, Math.min(hi, v));

/** Mouse / keyboard-cursor / gamepad pointer unified into board-space clicks. */
export class PointerState {
  x = 550;
  y = 320;
  viaKeys = false;
  /** Last pointer position known from a real mouse (aim). */
  hover: { x: number; y: number } | null = null;

  constructor(
    private readonly bw: number,
    private readonly bh: number,
    private readonly keySpeed = 64,
  ) {}

  reset(x = this.bw / 2, y = this.bh / 2): void {
    this.x = x;
    this.y = y;
    this.viaKeys = false;
    this.hover = null;
  }

  /** Update the cursor from this tick's input and return a board click (or null). */
  read(inp: PlayerInput): { x: number; y: number } | null {
    const moving = Math.abs(inp.moveX) > 0.3 || Math.abs(inp.moveY) > 0.3;
    const aimX = inp.aimBoardX !== null ? inp.aimBoardX : inp.stickAimX * 0 + 0;
    if (inp.aimBoardX !== null && inp.aimBoardY !== null && !moving) {
      this.x = aimX;
      this.y = inp.aimBoardY;
      this.viaKeys = false;
      this.hover = { x: this.x, y: this.y };
    } else if (moving) {
      this.x = clamp(this.x + Math.sign(inp.moveX) * (Math.abs(inp.moveX) > 0.3 ? this.keySpeed : 0), 0, this.bw);
      this.y = clamp(this.y + Math.sign(inp.moveY) * (Math.abs(inp.moveY) > 0.3 ? this.keySpeed : 0), 0, this.bh);
      this.viaKeys = true;
      this.hover = null;
    }
    if (inp.clickBoardX !== null && inp.clickBoardY !== null) {
      this.x = inp.clickBoardX;
      this.y = inp.clickBoardY;
      this.viaKeys = false;
      return { x: inp.clickBoardX, y: inp.clickBoardY };
    }
    if (inp.primaryPressed) return { x: this.x, y: this.y };
    return null;
  }
}

export function styleText(size: number, fill: number, bold = true, stroke = 0x050b18, strokeW = 3): Text {
  const t = new Text({
    text: "",
    style: {
      fontFamily: "'Outfit', 'Noto Sans SC', system-ui, sans-serif",
      fontSize: size,
      fontWeight: bold ? "800" : "500",
      fill,
      stroke: strokeW > 0 ? { color: stroke, width: strokeW } : undefined,
    },
  });
  t.anchor.set(0.5);
  return t;
}

export function setTextCached(t: Text, s: string): void {
  if (t.text !== s) t.text = s;
}

export function mkHud(p: Partial<GameHud>): GameHud {
  return {
    m1Label: "",
    m1Value: "",
    m1Color: "cyan",
    m2Label: "",
    m2Value: "",
    m2Color: "rose",
    m3Label: "",
    m3Value: "",
    m3Color: "gold",
    secondsLeft: 0,
    statusTag: "",
    done: false,
    rank: "",
    verdictText: "",
    finalLeftLabel: "",
    finalLeftValue: "",
    finalRightLabel: "",
    finalRightValue: "",
    baselineScore: 0,
    ...p,
  };
}

export type { MetricColor };

export interface StrategyMeta {
  id: string;
  isPvp: boolean;
  stepMs: number;
  titleZh: string;
  titleEn: string;
  descZh: string;
  descEn: string;
  missionZh: string;
  missionEn: string;
  controlsZh: string;
  controlsEn: string;
  boardWidth: number;
  boardHeight: number;
}

/** Base class that owns the Pixi world container, VFX, pointer states and the sim <-> input glue. */
export abstract class StrategyGame implements ArcadeGameModule {
  readonly family: GameFamily = "strategy";
  readonly dimension: GameDimension = "2.5D";

  readonly id: string;
  readonly isPvp: boolean;
  readonly stepMs: number;
  readonly titleZh: string;
  readonly titleEn: string;
  readonly descZh: string;
  readonly descEn: string;
  readonly missionZh: string;
  readonly missionEn: string;
  readonly controlsZh: string;
  readonly controlsEn: string;
  readonly boardWidth: number;
  readonly boardHeight: number;

  protected world = new Container();
  protected vfx = new VfxManager();
  protected atlas!: AtlasBank;
  protected lang: Lang = "zh";
  protected ptr: [PointerState, PointerState];
  protected elapsed = 0;
  protected lastMode: PlayMode = "solo_ai";
  protected rumble: [number, number] = [0, 0];
  protected initialized = false;

  constructor(meta: StrategyMeta) {
    this.id = meta.id;
    this.isPvp = meta.isPvp;
    this.stepMs = meta.stepMs;
    this.titleZh = meta.titleZh;
    this.titleEn = meta.titleEn;
    this.descZh = meta.descZh;
    this.descEn = meta.descEn;
    this.missionZh = meta.missionZh;
    this.missionEn = meta.missionEn;
    this.controlsZh = meta.controlsZh;
    this.controlsEn = meta.controlsEn;
    this.boardWidth = meta.boardWidth;
    this.boardHeight = meta.boardHeight;
    this.ptr = [new PointerState(meta.boardWidth, meta.boardHeight), new PointerState(meta.boardWidth, meta.boardHeight)];
  }

  // ---- hooks implemented by each game ----
  protected abstract build(): void;
  protected abstract simReset(): void;
  protected abstract simStep(a0: number, a1: number, mode: PlayMode): void;
  /** Convert one player's input (click / key / AI sentinel) into the discrete action. */
  protected abstract decode(idx: 0 | 1, inp: PlayerInput, mode: PlayMode): number;
  protected abstract heuristic(idx: 0 | 1): number;
  protected abstract draw(alpha: number, dtSec: number, rctx: RenderContext): void;
  abstract hud(lang: Lang, mode: PlayMode): GameHud;
  abstract isDone(): boolean;

  init(ctx: GameInitContext): void {
    this.atlas = ctx.atlas;
    this.lang = ctx.lang;
    ctx.root.addChild(this.world);
    this.build();
    this.world.addChild(this.vfx.container);
    this.initialized = true;
    this.restart();
  }

  restart(): void {
    this.vfx.clear();
    this.elapsed = 0;
    this.rumble = [0, 0];
    this.ptr[0].reset();
    this.ptr[1].reset();
    this.world.position.set(0, 0);
    this.simReset();
  }

  step(p0: PlayerInput, p1: PlayerInput, mode: PlayMode): void {
    if (this.isDone()) return;
    this.lastMode = mode;
    const a0 = this.decode(0, p0, mode);
    const a1 = this.decode(1, p1, mode);
    this.simStep(a0, a1, mode);
  }

  aiInput(playerIdx: 0 | 1): PlayerInput {
    return aiInputFor(this.heuristic(playerIdx));
  }

  render(alpha: number, dtSec: number, rctx: RenderContext): void {
    if (!this.initialized) return;
    this.lang = rctx.lang;
    this.lastMode = rctx.mode;
    this.elapsed += dtSec;
    const { shakeX, shakeY } = this.vfx.update(dtSec);
    this.world.position.set(shakeX, shakeY);
    this.draw(alpha, dtSec, rctx);
  }

  consumeRumble(): [number, number] {
    const r: [number, number] = [this.rumble[0], this.rumble[1]];
    this.rumble = [0, 0];
    return r;
  }

  setVisible(visible: boolean): void {
    this.world.visible = visible;
  }

  destroy(): void {
    this.vfx.clear();
    this.world.destroy({ children: true });
    this.initialized = false;
  }

  /** Who is who, for badges. */
  protected who(idx: 0 | 1, mode: PlayMode, coop: boolean): string {
    const zh = this.lang === "zh";
    if (idx === 0) {
      if (mode === "ai_duo") return zh ? "AI-蓝" : "AI-BLUE";
      return zh ? "1P 你" : "1P YOU";
    }
    if (mode === "coop_2p") return coop ? "2P" : zh ? "2P 对手" : "2P RIVAL";
    if (mode === "ai_duo") return zh ? "AI-红" : "AI-RED";
    return coop ? (zh ? "AI 队友" : "AI PARTNER") : zh ? "AI 对手" : "AI RIVAL";
  }
}

/** Draw a small reticle for keyboard / gamepad cursors. */
export function drawCursor(g: Graphics, x: number, y: number, color: number): void {
  g.circle(x, y, 9).stroke({ color, width: 2.4, alpha: 0.95 });
  g.moveTo(x - 15, y).lineTo(x - 5, y).stroke({ color, width: 2.4 });
  g.moveTo(x + 5, y).lineTo(x + 15, y).stroke({ color, width: 2.4 });
  g.moveTo(x, y - 15).lineTo(x, y - 5).stroke({ color, width: 2.4 });
  g.moveTo(x, y + 5).lineTo(x, y + 15).stroke({ color, width: 2.4 });
}

export function hexPoly(cx: number, cy: number, r: number): number[] {
  const pts: number[] = [];
  for (let k = 0; k < 6; k++) {
    const a = (Math.PI / 180) * (60 * k - 30);
    pts.push(cx + r * Math.cos(a), cy + r * Math.sin(a));
  }
  return pts;
}

export function fmtTime(sec: number): string {
  return `${Math.max(0, Math.ceil(sec))}s`;
}
