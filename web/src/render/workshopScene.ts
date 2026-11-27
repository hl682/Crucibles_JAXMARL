/**
 * PixiJS v8 Scene for Flagship Game 1: 《传送带工坊 Conveyor Workshop》
 * - Zero debug text inside grid cells
 * - 60fps smooth belt item sliding & character interpolation
 * - Visual recipe bubbles, gem-slot pips, radial progress arcs, and Overcooked-style player rings
 */

import { Container, Graphics, Sprite } from "pixi.js";
import { sfx } from "../audio/sfx";
import {
  ITEM_CUT_COBALT,
  ITEM_CUT_RUBY,
  ITEM_FUSION_CORE,
  ITEM_NONE,
  ITEM_PRISM_COBALT,
  ITEM_PRISM_RUBY,
  ITEM_RAW_COBALT,
  ITEM_RAW_RUBY,
  SimEvent,
  TILE_BELT_EAST,
  TILE_BELT_NORTH,
  TILE_BELT_SOUTH,
  TILE_CUTTER_COBALT,
  TILE_CUTTER_RUBY,
  TILE_DISPATCH_BOT,
  TILE_DISPATCH_TOP,
  TILE_DIVERTER_BOT,
  TILE_DIVERTER_TOP,
  TILE_EXTRACTOR_COBALT,
  TILE_EXTRACTOR_RUBY,
  TILE_INCINERATOR,
  TILE_INFUSER,
  TILE_OVERDRIVE_PAD,
  TILE_TRAY,
  TILE_WALL,
  W_GRID_H,
  W_GRID_W,
  WORKSHOP_MAP,
  WorkshopSimState,
} from "../sim/conveyorWorkshop";
import { AtlasBank } from "./assets";
import { CalloutBadge, VfxManager } from "./vfx";

export interface SceneRenderContext {
  lang: "zh" | "en";
  mode: "solo_ai" | "coop_2p" | "ai_duo";
  mouseBoardPos: [number, number] | null;
}

export const W_CELL = 80;

const ITEM_SPRITE_KEY: Record<number, string> = {
  [ITEM_RAW_COBALT]: "item_raw_cobalt",
  [ITEM_RAW_RUBY]: "item_raw_ruby",
  [ITEM_CUT_COBALT]: "item_cut_cobalt",
  [ITEM_CUT_RUBY]: "item_cut_ruby",
  [ITEM_PRISM_COBALT]: "item_prism_cobalt",
  [ITEM_PRISM_RUBY]: "item_prism_ruby",
  [ITEM_FUSION_CORE]: "item_fusion_core",
};

export class WorkshopSceneView {
  public readonly root = new Container();
  public readonly boardWidth = W_GRID_W * W_CELL;
  public readonly boardHeight = W_GRID_H * W_CELL;

  private readonly world = new Container();
  private readonly floorLayer = new Container();
  private readonly stationLayer = new Container();
  private readonly itemLayer = new Container();
  private readonly actorLayer = new Container();
  private readonly gaugeLayer = new Container();
  private readonly vfx = new VfxManager();

  private beltSprites: Array<{ spr: Sprite; kind: "east" | "south" | "north" }> = [];
  private diverterSprites: [Sprite, Sprite] | null = null;
  private itemPool: Sprite[] = [];
  private infuserOutSpr: Sprite;
  private podOrderIcons: [Sprite, Sprite];
  private dynamicGauges = new Graphics();

  private pShadows: [Graphics, Graphics];
  private pRings: [Graphics, Graphics];
  private pSprites: [Sprite, Sprite];
  private pHeldSprites: [Sprite, Sprite];
  private pBadges: [CalloutBadge, CalloutBadge];

  private stDiverterBadge: CalloutBadge;
  private stCutterTopBadge: CalloutBadge;
  private stCutterBotBadge: CalloutBadge;
  private stInfuserBadge: CalloutBadge;
  private stPodBadge: CalloutBadge;
  private stBoostBadge: CalloutBadge;

  private elapsedSec = 0;

  constructor(private readonly atlas: AtlasBank) {
    this.root.addChild(this.world);

    // Subtle dark alloy frame beneath board
    const frame = new Graphics()
      .roundRect(-14, -14, this.boardWidth + 28, this.boardHeight + 28, 22)
      .fill({ color: 0x090f1c, alpha: 0.92 })
      .stroke({ color: 0x26354d, width: 3 });
    this.world.addChild(frame);

    this.world.addChild(
      this.floorLayer,
      this.stationLayer,
      this.itemLayer,
      this.actorLayer,
      this.gaugeLayer,
      this.vfx.container,
    );

    this.buildStaticBoard();

    this.infuserOutSpr = new Sprite(this.atlas.tex("item_fusion_core"));
    this.infuserOutSpr.anchor.set(0.5);
    this.infuserOutSpr.width = 58;
    this.infuserOutSpr.height = 58;
    this.infuserOutSpr.visible = false;
    this.itemLayer.addChild(this.infuserOutSpr);

    this.gaugeLayer.addChild(this.dynamicGauges);

    this.podOrderIcons = [
      new Sprite(this.atlas.tex("item_fusion_core")),
      new Sprite(this.atlas.tex("item_prism_cobalt")),
    ];
    for (const ic of this.podOrderIcons) {
      ic.anchor.set(0.5);
      ic.width = 36;
      ic.height = 36;
      this.gaugeLayer.addChild(ic);
    }

    // Build Players
    this.pShadows = [new Graphics(), new Graphics()];
    this.pRings = [new Graphics(), new Graphics()];
    this.pSprites = [
      new Sprite(this.atlas.charTex("engineer_p1", 2)),
      new Sprite(this.atlas.charTex("engineer_p2", 2)),
    ];
    this.pHeldSprites = [
      new Sprite(this.atlas.tex("item_cut_cobalt")),
      new Sprite(this.atlas.tex("item_cut_ruby")),
    ];

    const ringColors = [0x22d3ee, 0xfb7185];
    for (let i = 0; i < 2; i++) {
      this.pShadows[i].ellipse(0, 22, 22, 9).fill({ color: 0x020617, alpha: 0.55 });
      this.pRings[i]
        .ellipse(0, 22, 25, 11)
        .stroke({ color: ringColors[i], width: 3, alpha: 0.92 });
      this.pSprites[i].anchor.set(0.5, 0.62);
      this.pSprites[i].width = 68;
      this.pSprites[i].height = 68;

      this.pHeldSprites[i].anchor.set(0.5);
      this.pHeldSprites[i].width = 44;
      this.pHeldSprites[i].height = 44;
      this.pHeldSprites[i].visible = false;

      this.actorLayer.addChild(this.pShadows[i], this.pRings[i], this.pSprites[i], this.pHeldSprites[i]);
    }

    this.pBadges = [
      new CalloutBadge("1P 你", 0x22d3ee, 0xecfeff, 11.5, true),
      new CalloutBadge("AI 队友", 0xfb7185, 0xffe4e6, 11.5, true),
    ];
    this.gaugeLayer.addChild(this.pBadges[0].view, this.pBadges[1].view);

    this.stDiverterBadge = new CalloutBadge("分流闸[空格]", 0xfbbf24, 0xfef3c7, 10.5);
    this.stCutterTopBadge = new CalloutBadge("只切蓝矿", 0x38bdf8, 0xe0f2fe, 10.5);
    this.stCutterBotBadge = new CalloutBadge("只切红矿", 0xfb7185, 0xffe4e6, 10.5);
    this.stInfuserBadge = new CalloutBadge("蓝+红合成炉", 0xfacc15, 0xfef9c3, 10.5);
    this.stPodBadge = new CalloutBadge("交货舱 ➜", 0x34d399, 0xd1fae5, 10.5);
    this.stBoostBadge = new CalloutBadge("⚡2X超频板", 0xfde047, 0xfef9c3, 10);

    const [dx, dy] = this.cellCenter(3, 1);
    this.stDiverterBadge.view.position.set(dx, dy - 38);
    const [ctx0, cty0] = this.cellCenter(5, 1);
    this.stCutterTopBadge.view.position.set(ctx0, cty0 + 34);
    const [ctx1, cty1] = this.cellCenter(5, 5);
    this.stCutterBotBadge.view.position.set(ctx1, cty1 + 34);
    const [ix, iy] = this.cellCenter(7, 3);
    this.stInfuserBadge.view.position.set(ix, iy - 42);
    const [px, py] = this.cellCenter(9, 1);
    this.stPodBadge.view.position.set(px - 6, py + 34);
    const [ox, oy] = this.cellCenter(7, 6);
    this.stBoostBadge.view.position.set(ox, oy + 32);

    this.gaugeLayer.addChild(
      this.stDiverterBadge.view,
      this.stCutterTopBadge.view,
      this.stCutterBotBadge.view,
      this.stInfuserBadge.view,
      this.stPodBadge.view,
      this.stBoostBadge.view,
    );
  }

  private cellCenter(gx: number, gy: number): [number, number] {
    return [gx * W_CELL + W_CELL * 0.5, gy * W_CELL + W_CELL * 0.5];
  }

  private buildStaticBoard(): void {
    let divTop: Sprite | null = null;
    let divBot: Sprite | null = null;

    for (let y = 0; y < W_GRID_H; y++) {
      for (let x = 0; x < W_GRID_W; x++) {
        const [cx, cy] = this.cellCenter(x, y);

        const fl = new Sprite(this.atlas.tex("tile_floor_foundry"));
        fl.anchor.set(0.5);
        fl.width = W_CELL * 1.08;
        fl.height = W_CELL * 1.08;
        fl.position.set(cx, cy);
        this.floorLayer.addChild(fl);

        const t = WORKSHOP_MAP.layout[y][x];
        if (t === 0) continue;

        let key = "";
        let scale = 1.08;
        let yOff = 0;

        if (t === TILE_WALL) {
          key = "tile_wall_foundry";
          scale = 1.12;
          yOff = -6;
        } else if (t === TILE_BELT_EAST) {
          key = "belt_east_0";
        } else if (t === TILE_BELT_SOUTH) {
          key = "belt_south_0";
        } else if (t === TILE_BELT_NORTH) {
          key = "belt_north_0";
        } else if (t === TILE_DIVERTER_TOP || t === TILE_DIVERTER_BOT) {
          key = "diverter_gate_0";
        } else if (t === TILE_EXTRACTOR_COBALT) {
          key = "extractor_cobalt";
          scale = 1.16;
          yOff = -6;
        } else if (t === TILE_EXTRACTOR_RUBY) {
          key = "extractor_ruby";
          scale = 1.16;
          yOff = -6;
        } else if (t === TILE_CUTTER_COBALT) {
          key = "cutter_cobalt";
          scale = 1.15;
          yOff = -5;
        } else if (t === TILE_CUTTER_RUBY) {
          key = "cutter_ruby";
          scale = 1.15;
          yOff = -5;
        } else if (t === TILE_TRAY) {
          key = "tray_buffer";
          scale = 1.06;
        } else if (t === TILE_INFUSER) {
          key = "prism_infuser";
          scale = 1.22;
          yOff = -6;
        } else if (t === TILE_DISPATCH_TOP || t === TILE_DISPATCH_BOT) {
          key = "dispatch_pod";
          scale = 1.16;
          yOff = -5;
        } else if (t === TILE_INCINERATOR) {
          key = "incinerator";
          scale = 1.12;
          yOff = -4;
        } else if (t === TILE_OVERDRIVE_PAD) {
          key = "overdrive_pad";
          scale = 1.08;
        }

        if (key) {
          const stSpr = new Sprite(this.atlas.tex(key));
          stSpr.anchor.set(0.5);
          stSpr.width = W_CELL * scale;
          stSpr.height = W_CELL * scale;
          stSpr.position.set(cx, cy + yOff);
          this.stationLayer.addChild(stSpr);

          if (t === TILE_BELT_EAST) this.beltSprites.push({ spr: stSpr, kind: "east" });
          if (t === TILE_BELT_SOUTH) this.beltSprites.push({ spr: stSpr, kind: "south" });
          if (t === TILE_BELT_NORTH) this.beltSprites.push({ spr: stSpr, kind: "north" });
          if (t === TILE_DIVERTER_TOP) divTop = stSpr;
          if (t === TILE_DIVERTER_BOT) divBot = stSpr;
        }
      }
    }

    if (divTop && divBot) {
      this.diverterSprites = [divTop, divBot];
    }
  }

  public onEvents(events: SimEvent[], lang: "zh" | "en"): void {
    for (const ev of events) {
      const [px, py] = this.cellCenter(ev.x, ev.y);
      if (ev.kind === "pickup") {
        sfx.pickup();
        this.vfx.burst(px, py - 8, 0x38bdf8, 5, 70);
      } else if (ev.kind === "place") {
        sfx.place();
        this.vfx.burst(px, py - 6, 0x94a3b8, 5, 65);
      } else if (ev.kind === "divert") {
        sfx.switchGate();
        this.vfx.burst(px, py, 0xfbbf24, 8, 95);
      } else if (ev.kind === "unjam") {
        sfx.unjam();
        this.vfx.burst(px, py - 10, 0x34d399, 12, 120);
        this.vfx.popup(px, py - 24, lang === "zh" ? "排障恢复!" : "FIXED!", 0x6ee7b7, 15);
      } else if (ev.kind === "jam") {
        sfx.zap();
        this.vfx.addShake(4.5);
        this.vfx.burst(px, py - 10, 0xf43f5e, 14, 130);
        this.vfx.popup(px, py - 24, lang === "zh" ? "混料卡死!" : "JAMMED!", 0xfda4af, 15);
      } else if (ev.kind === "craft") {
        sfx.craft();
        this.vfx.burst(px, py - 10, 0xfde047, 12, 115);
      } else if (ev.kind === "overdrive") {
        sfx.overdrive();
        this.vfx.addShake(4.0);
        this.vfx.burst(px, py, 0xfacc15, 18, 165);
        this.vfx.popup(px, py - 24, lang === "zh" ? "超频加速 2X!" : "OVERDRIVE 2X!", 0xfef08a, 16);
      } else if (ev.kind === "deliver") {
        const c = ev.combo ?? 1;
        sfx.deliver(c);
        this.vfx.addShake(5.5);
        this.vfx.burst(px - 10, py, 0xfde047, 22, 180);
        this.vfx.burst(px - 10, py, 0x34d399, 14, 150);
        const tag =
          c >= 2
            ? `+${ev.value ?? 20}  ${lang === "zh" ? `连击 x${c}` : `COMBO x${c}`}!`
            : `+${ev.value ?? 20}`;
        this.vfx.popup(px - 24, py - 22, tag, 0xfef08a, 18);
      } else if (ev.kind === "expire") {
        sfx.tickUrgent();
      }
    }
  }

  public resetVfx(): void {
    this.vfx.clear();
  }

  public renderFrame(
    st: WorkshopSimState,
    alpha: number,
    dtSec: number,
    ctx?: SceneRenderContext,
  ): void {
    this.elapsedSec += dtSec;
    const zh = (ctx?.lang ?? "zh") === "zh";
    const mode = ctx?.mode ?? "solo_ai";

    // 1. Animate Conveyor Belts smoothly
    const beltRate = st.overdriveTicks > 0 ? 12 : 6;
    const beltFrame = Math.floor(this.elapsedSec * beltRate) % 2;
    for (const b of this.beltSprites) {
      b.spr.texture = this.atlas.tex(`belt_${b.kind}_${beltFrame}`);
    }

    // 2. Diverter state textures
    if (this.diverterSprites) {
      this.diverterSprites[0].texture = this.atlas.tex(`diverter_gate_${st.diverters[0]}`);
      this.diverterSprites[1].texture = this.atlas.tex(`diverter_gate_${st.diverters[1]}`);
    }

    // 3. Render belt & tray items with 60fps smooth sliding interpolation
    let usedItems = 0;
    const easeAlpha = 1 - Math.pow(1 - Math.min(1, Math.max(0, alpha)), 2);

    for (let y = 0; y < W_GRID_H; y++) {
      for (let x = 0; x < W_GRID_W; x++) {
        const item = st.gridItems[y][x];
        if (item === ITEM_NONE) continue;
        const texKey = ITEM_SPRITE_KEY[item];
        if (!texKey) continue;

        let spr = this.itemPool[usedItems];
        if (!spr) {
          spr = new Sprite(this.atlas.tex(texKey));
          spr.anchor.set(0.5);
          this.itemPool.push(spr);
          this.itemLayer.addChild(spr);
        }
        spr.visible = true;
        spr.texture = this.atlas.tex(texKey);
        spr.width = 50;
        spr.height = 50;

        const from = st.beltSlideFrom[y][x];
        const gx = from ? from[0] + (x - from[0]) * easeAlpha : x;
        const gy = from ? from[1] + (y - from[1]) * easeAlpha : y;
        const [px, py] = this.cellCenter(gx, gy);
        spr.position.set(px, py - 4);
        usedItems++;
      }
    }
    for (let i = usedItems; i < this.itemPool.length; i++) {
      this.itemPool[i].visible = false;
    }

    // Finished Infuser crystal floating over (7, 3)
    if (st.infuserOut !== ITEM_NONE) {
      const [ix, iy] = this.cellCenter(7, 3);
      this.infuserOutSpr.visible = true;
      this.infuserOutSpr.texture = this.atlas.tex(ITEM_SPRITE_KEY[st.infuserOut] ?? "item_fusion_core");
      this.infuserOutSpr.position.set(ix, iy - 22 + Math.sin(this.elapsedSec * 5.5) * 4);
    } else {
      this.infuserOutSpr.visible = false;
    }

    // 4. Interpolate Both Exo-Engineers at 60fps
    const charIds: ["engineer_p1", "engineer_p2"] = ["engineer_p1", "engineer_p2"];
    for (let i = 0; i < 2; i++) {
      const [px0, py0] = st.prevAgentPos[i];
      const [px1, py1] = st.agentPos[i];
      const moving = px0 !== px1 || py0 !== py1;
      const gx = px0 + (px1 - px0) * easeAlpha;
      const gy = py0 + (py1 - py0) * easeAlpha;
      const [sx, sy] = this.cellCenter(gx, gy);
      const bob = moving ? Math.abs(Math.sin(alpha * Math.PI)) * 6 : Math.sin(this.elapsedSec * 3.5 + i) * 1.5;

      this.pShadows[i].position.set(sx, sy);
      this.pRings[i].position.set(sx, sy);
      this.pSprites[i].texture = this.atlas.charTex(charIds[i], st.agentDir[i]);
      this.pSprites[i].position.set(sx, sy - bob);

      const held = st.agentInv[i];
      if (held !== ITEM_NONE && ITEM_SPRITE_KEY[held]) {
        this.pHeldSprites[i].visible = true;
        this.pHeldSprites[i].texture = this.atlas.tex(ITEM_SPRITE_KEY[held]);
        this.pHeldSprites[i].position.set(sx, sy - 42 - bob);
      } else {
        this.pHeldSprites[i].visible = false;
      }

      const pLabel =
        i === 0
          ? mode === "ai_duo"
            ? "AI-1"
            : zh
              ? "1P 你"
              : "1P YOU"
          : mode === "coop_2p"
            ? "2P"
            : mode === "ai_duo"
              ? "AI-2"
              : zh
                ? "AI 队友"
                : "AI PARTNER";
      this.pBadges[i].setStyle(pLabel, i === 0 ? 0x22d3ee : 0xfb7185, i === 0 ? 0xecfeff : 0xffe4e6);
      this.pBadges[i].view.position.set(sx, sy - (held !== ITEM_NONE ? 68 : 50) - bob);
    }

    this.stDiverterBadge.setStyle(zh ? "分流闸[空格]" : "SORT[SPACE]", 0xfbbf24, 0xfef3c7);
    this.stCutterTopBadge.setStyle(
      st.cutterJammed[0] ? (zh ? "卡死! 按空格修" : "JAM! SPACE") : zh ? "只切蓝矿" : "BLUE ONLY",
      st.cutterJammed[0] ? 0xf43f5e : 0x38bdf8,
      st.cutterJammed[0] ? 0xffe4e6 : 0xe0f2fe,
    );
    this.stCutterBotBadge.setStyle(
      st.cutterJammed[1] ? (zh ? "卡死! 按空格修" : "JAM! SPACE") : zh ? "只切红矿" : "RED ONLY",
      st.cutterJammed[1] ? 0xf43f5e : 0xfb7185,
      st.cutterJammed[1] ? 0xffe4e6 : 0xffe4e6,
    );
    this.stInfuserBadge.setStyle(
      st.infuserOut !== ITEM_NONE
        ? zh
          ? "金核就绪[空格取]"
          : "TAKE CORE!"
        : zh
          ? "蓝+红合成炉"
          : "FUSE GEM",
      0xfacc15,
      0xfef9c3,
    );
    this.stPodBadge.setStyle(zh ? "交货舱 ➜" : "DELIVER", 0x34d399, 0xd1fae5);
    this.stBoostBadge.setStyle(zh ? "⚡2X超频板" : "⚡2X BOOST", 0xfde047, 0xfef9c3);

    // 5. Visual Gauges, Recipe Callouts & Jam Indicators (Zero raw text!)
    const g = this.dynamicGauges;
    g.clear();

    // Overdrive global golden border pulse when active
    if (st.overdriveTicks > 0) {
      const pulse = 0.45 + 0.35 * Math.sin(this.elapsedSec * 10);
      g.roundRect(-8, -8, this.boardWidth + 16, this.boardHeight + 16, 18).stroke({
        color: 0xfacc15,
        width: 4,
        alpha: pulse,
      });
    }

    // Cutters at (5, 1) and (5, 5)
    const cutterCoords: Array<[number, number]> = [
      [5, 1],
      [5, 5],
    ];
    for (let c = 0; c < 2; c++) {
      const [cx, cy] = this.cellCenter(cutterCoords[c][0], cutterCoords[c][1]);
      if (st.cutterJammed[c]) {
        const pulse = 0.55 + 0.45 * Math.sin(this.elapsedSec * 12);
        g.circle(cx, cy - 22, 18)
          .fill({ color: 0xbe123c, alpha: 0.88 })
          .stroke({ color: 0xfecdd3, width: 3, alpha: pulse });
        // Crisp exclamation mark icon drawn geometrically
        g.roundRect(cx - 2.5, cy - 31, 5, 11, 2).fill(0xffffff);
        g.circle(cx, cy - 15, 2.8).fill(0xffffff);
      } else if (st.cutterProg[c] > 0) {
        const frac = Math.min(1, (st.cutterProg[c] - 1 + easeAlpha) / 3);
        const startAng = -Math.PI / 2;
        g.circle(cx, cy - 24, 15).fill({ color: 0x0f172a, alpha: 0.8 });
        g.moveTo(cx + Math.cos(startAng) * 12, cy - 24 + Math.sin(startAng) * 12)
          .arc(cx, cy - 24, 12, startAng, startAng + Math.PI * 2 * frac)
          .stroke({
            color: c === 0 ? 0x38bdf8 : 0xfb7185,
            width: 4,
          });
      }
    }

    // Diverter direction indicator glows at (3, 1) and (3, 5)
    const divCoords: Array<[number, number, number]> = [
      [3, 1, 1],
      [3, 5, -1],
    ];
    for (let d = 0; d < 2; d++) {
      const [dx, dy] = this.cellCenter(divCoords[d][0], divCoords[d][1]);
      const branch = st.diverters[d] === 1;
      const col = branch ? 0xfbbf24 : 0x22d3ee;
      if (branch) {
        const dirY = divCoords[d][2];
        g.circle(dx, dy + dirY * 26, 5).fill({ color: col, alpha: 0.9 });
      } else {
        g.circle(dx + 26, dy, 5).fill({ color: col, alpha: 0.9 });
      }
    }

    // Prism Infuser (7, 3) Dual Gem Pips + Radial Charge Ring
    {
      const [ix, iy] = this.cellCenter(7, 3);
      // Slot pip 0 (Cobalt) & Slot pip 1 (Ruby)
      g.circle(ix - 14, iy + 26, 7)
        .fill(st.infuserSlots[0] ? 0x3b82f6 : 0x1e293b)
        .stroke({ color: 0x93c5fd, width: 2 });
      g.circle(ix + 14, iy + 26, 7)
        .fill(st.infuserSlots[1] ? 0xf43f5e : 0x1e293b)
        .stroke({ color: 0xfda4af, width: 2 });

      if (st.infuserProg > 0 && st.infuserOut === ITEM_NONE) {
        const frac = Math.min(1, (st.infuserProg - 1 + easeAlpha) / 3);
        const startAng = -Math.PI / 2;
        g.moveTo(ix + Math.cos(startAng) * 28, iy - 6 + Math.sin(startAng) * 28)
          .arc(ix, iy - 6, 28, startAng, startAng + Math.PI * 2 * frac)
          .stroke({
            color: 0xfacc15,
            width: 4.5,
          });
      }
    }

    // Overdrive Pad (7, 6) Ready / Cooldown Ring
    {
      const [ox, oy] = this.cellCenter(7, 6);
      if (st.overdriveCd === 0 && st.overdriveTicks === 0) {
        const p = 0.4 + 0.4 * Math.sin(this.elapsedSec * 5);
        g.circle(ox, oy, 26).stroke({ color: 0xfde047, width: 3, alpha: p });
      }
    }

    // Dispatch Pod Order Bubbles over (9, 1) and (9, 5)
    const podYs = [1, 5];
    for (let p = 0; p < 2; p++) {
      const [px, py] = this.cellCenter(9, podYs[p]);
      const bx = px - 6;
      const by = py - 34;

      g.roundRect(bx - 24, by - 24, 48, 48, 12)
        .fill({ color: 0x0f172a, alpha: 0.92 })
        .stroke({ color: st.orders[p] === ITEM_FUSION_CORE ? 0xfacc15 : 0x38bdf8, width: 2.5 });

      // Urgency bar beneath bubble
      const tFrac = Math.max(0, Math.min(1, st.orderTimers[p] / 60));
      const barCol = tFrac > 0.45 ? 0x34d399 : tFrac > 0.22 ? 0xfbbf24 : 0xf43f5e;
      g.roundRect(bx - 20, by + 17, 40, 5, 2.5).fill(0x1e293b);
      g.roundRect(bx - 20, by + 17, Math.max(4, 40 * tFrac), 5, 2.5).fill(barCol);

      this.podOrderIcons[p].texture = this.atlas.tex(ITEM_SPRITE_KEY[st.orders[p]] ?? "item_fusion_core");
      this.podOrderIcons[p].position.set(bx, by - 2);
    }

    const { shakeX, shakeY } = this.vfx.update(dtSec);
    this.world.position.set(shakeX, shakeY);
  }
}
