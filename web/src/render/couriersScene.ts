/**
 * PixiJS v8 Scene for Flagship Game 2: 《跨栏快递派对 Crossbar Couriers》
 * - High-tempo Overcooked + Bomberman co-op relay party feel
 * - Rhythmic laser crossbars with pre-fire warning telegraph, sweeping patrol drones, EMP safe waves
 * - Visual ingredient slots on Packing Benches & parcel order callouts on Express Chutes (zero debug text!)
 */

import { Container, Graphics, Sprite } from "pixi.js";
import { sfx } from "../audio/sfx";
import { SimEvent } from "../sim/conveyorWorkshop";
import {
  ARENA_MAP,
  C_ARENA_H,
  C_ARENA_W,
  C_ITEM_CRYO,
  C_ITEM_HOLO,
  C_ITEM_NONE,
  C_ITEM_PARCEL_AMBER,
  C_ITEM_PARCEL_CYAN,
  C_ITEM_PARCEL_VIOLET,
  C_ITEM_VOLT,
  CTILE_CHUTE_0,
  CTILE_CHUTE_1,
  CTILE_CHUTE_2,
  CTILE_CROSSBAR_BOT,
  CTILE_CROSSBAR_TOP,
  CTILE_DISP_CRYO,
  CTILE_DISP_HOLO,
  CTILE_DISP_VOLT,
  CTILE_EMP_PAD,
  CTILE_PACK_BOT,
  CTILE_PACK_TOP,
  CTILE_RELAY_COUNTER,
  CTILE_WALL,
  CouriersSimState,
  PARCEL_RECIPES,
} from "../sim/crossbarCouriers";
import { AtlasBank } from "./assets";
import { CalloutBadge, VfxManager } from "./vfx";
import { SceneRenderContext } from "./workshopScene";

export const C_CELL = 76;

const C_ITEM_SPRITE: Record<number, string> = {
  [C_ITEM_VOLT]: "c_item_volt",
  [C_ITEM_CRYO]: "c_item_cryo",
  [C_ITEM_HOLO]: "c_item_holo",
  [C_ITEM_PARCEL_CYAN]: "c_parcel_cyan",
  [C_ITEM_PARCEL_VIOLET]: "c_parcel_violet",
  [C_ITEM_PARCEL_AMBER]: "c_parcel_amber",
};

export class CouriersSceneView {
  public readonly root = new Container();
  public readonly boardWidth = C_ARENA_W * C_CELL;
  public readonly boardHeight = C_ARENA_H * C_CELL;

  private readonly world = new Container();
  private readonly floorLayer = new Container();
  private readonly stationLayer = new Container();
  private readonly hazardLayer = new Container();
  private readonly itemLayer = new Container();
  private readonly actorLayer = new Container();
  private readonly gaugeLayer = new Container();
  private readonly vfx = new VfxManager();

  private laserGfx = new Graphics();
  private droneSprites: [Sprite, Sprite];
  private floorPool: Sprite[] = [];
  private benchIcons: [Sprite, Sprite];
  private chuteParcelIcons: [Sprite, Sprite, Sprite];
  private chuteIngIcons: Array<[Sprite, Sprite]> = [];
  private dynamicGauges = new Graphics();

  private pShadows: [Graphics, Graphics];
  private pRings: [Graphics, Graphics];
  private pSprites: [Sprite, Sprite];
  private pHeldSprites: [Sprite, Sprite];
  private pBadges: [CalloutBadge, CalloutBadge];

  private stDispBadge: CalloutBadge;
  private stBenchBadge: CalloutBadge;
  private stRelayBadge: CalloutBadge;
  private stEmpBadge: CalloutBadge;
  private stChuteBadge: CalloutBadge;

  private elapsedSec = 0;

  constructor(private readonly atlas: AtlasBank) {
    this.root.addChild(this.world);

    const frame = new Graphics()
      .roundRect(-14, -14, this.boardWidth + 28, this.boardHeight + 28, 22)
      .fill({ color: 0x090d1a, alpha: 0.94 })
      .stroke({ color: 0x312e81, width: 3 });
    this.world.addChild(frame);

    this.world.addChild(
      this.floorLayer,
      this.stationLayer,
      this.hazardLayer,
      this.itemLayer,
      this.actorLayer,
      this.gaugeLayer,
      this.vfx.container,
    );

    this.buildStaticArena();

    this.hazardLayer.addChild(this.laserGfx);
    this.droneSprites = [
      new Sprite(this.atlas.tex("patrol_drone")),
      new Sprite(this.atlas.tex("patrol_drone")),
    ];
    for (const ds of this.droneSprites) {
      ds.anchor.set(0.5);
      ds.width = 62;
      ds.height = 62;
      this.hazardLayer.addChild(ds);
    }

    this.benchIcons = [
      new Sprite(this.atlas.tex("c_parcel_cyan")),
      new Sprite(this.atlas.tex("c_parcel_violet")),
    ];
    for (const bi of this.benchIcons) {
      bi.anchor.set(0.5);
      bi.width = 46;
      bi.height = 46;
      bi.visible = false;
      this.itemLayer.addChild(bi);
    }

    this.gaugeLayer.addChild(this.dynamicGauges);

    this.chuteParcelIcons = [
      new Sprite(this.atlas.tex("c_parcel_cyan")),
      new Sprite(this.atlas.tex("c_parcel_violet")),
      new Sprite(this.atlas.tex("c_parcel_amber")),
    ];
    for (let i = 0; i < 3; i++) {
      const cp = this.chuteParcelIcons[i];
      cp.anchor.set(0.5);
      cp.width = 34;
      cp.height = 34;
      this.gaugeLayer.addChild(cp);

      const ia = new Sprite(this.atlas.tex("c_item_volt"));
      const ib = new Sprite(this.atlas.tex("c_item_cryo"));
      ia.anchor.set(0.5);
      ib.anchor.set(0.5);
      ia.width = 18;
      ia.height = 18;
      ib.width = 18;
      ib.height = 18;
      this.chuteIngIcons.push([ia, ib]);
      this.gaugeLayer.addChild(ia, ib);
    }

    this.pShadows = [new Graphics(), new Graphics()];
    this.pRings = [new Graphics(), new Graphics()];
    this.pSprites = [
      new Sprite(this.atlas.charTex("courier_p1", 2)),
      new Sprite(this.atlas.charTex("courier_p2", 2)),
    ];
    this.pHeldSprites = [
      new Sprite(this.atlas.tex("c_parcel_cyan")),
      new Sprite(this.atlas.tex("c_parcel_violet")),
    ];

    const ringCols = [0xfacc15, 0xe879f9];
    for (let i = 0; i < 2; i++) {
      this.pShadows[i].ellipse(0, 21, 21, 8.5).fill({ color: 0x020617, alpha: 0.55 });
      this.pRings[i].ellipse(0, 21, 24, 10.5).stroke({ color: ringCols[i], width: 3, alpha: 0.94 });

      this.pSprites[i].anchor.set(0.5, 0.62);
      this.pSprites[i].width = 66;
      this.pSprites[i].height = 66;

      this.pHeldSprites[i].anchor.set(0.5);
      this.pHeldSprites[i].width = 42;
      this.pHeldSprites[i].height = 42;
      this.pHeldSprites[i].visible = false;

      this.actorLayer.addChild(this.pShadows[i], this.pRings[i], this.pSprites[i], this.pHeldSprites[i]);
    }

    this.pBadges = [
      new CalloutBadge("1P 你(打包)", 0x22d3ee, 0xecfeff, 11.5, true),
      new CalloutBadge("AI队友(派送)", 0xe879f9, 0xfae8ff, 11.5, true),
    ];
    this.gaugeLayer.addChild(this.pBadges[0].view, this.pBadges[1].view);

    this.stDispBadge = new CalloutBadge("原料架[空格]", 0x38bdf8, 0xe0f2fe, 10.5);
    this.stBenchBadge = new CalloutBadge("打包台(塞2件)", 0xc084fc, 0xf3e8ff, 10.5);
    this.stRelayBadge = new CalloutBadge("中继窗[递/取]", 0x34d399, 0xd1fae5, 10.5);
    this.stEmpBadge = new CalloutBadge("⚡踩此关激光", 0x34d399, 0xd1fae5, 10.5);
    this.stChuteBadge = new CalloutBadge("收件口 ➜", 0xfacc15, 0xfef9c3, 10.5);

    const [dpx, dpy] = this.cellCenter(0, 1);
    this.stDispBadge.view.position.set(dpx + 18, dpy - 36);
    const [bpx, bpy] = this.cellCenter(2, 2);
    this.stBenchBadge.view.position.set(bpx, bpy - 34);
    const [rpx, rpy] = this.cellCenter(5, 3);
    this.stRelayBadge.view.position.set(rpx, rpy + 33);
    const [epx, epy] = this.cellCenter(3, 5);
    this.stEmpBadge.view.position.set(epx, epy + 31);
    const [cpx, cpy] = this.cellCenter(10, 1);
    this.stChuteBadge.view.position.set(cpx - 8, cpy + 33);

    this.gaugeLayer.addChild(
      this.stDispBadge.view,
      this.stBenchBadge.view,
      this.stRelayBadge.view,
      this.stEmpBadge.view,
      this.stChuteBadge.view,
    );
  }

  private cellCenter(gx: number, gy: number): [number, number] {
    return [gx * C_CELL + C_CELL * 0.5, gy * C_CELL + C_CELL * 0.5];
  }

  private buildStaticArena(): void {
    for (let y = 0; y < C_ARENA_H; y++) {
      for (let x = 0; x < C_ARENA_W; x++) {
        const [cx, cy] = this.cellCenter(x, y);

        const fl = new Sprite(this.atlas.tex("tile_floor_arena"));
        fl.anchor.set(0.5);
        fl.width = C_CELL * 1.08;
        fl.height = C_CELL * 1.08;
        fl.position.set(cx, cy);
        this.floorLayer.addChild(fl);

        const t = ARENA_MAP.layout[y][x];
        if (t === 0 || t === CTILE_CROSSBAR_TOP || t === CTILE_CROSSBAR_BOT) continue;

        let key = "";
        let scale = 1.08;
        let yOff = 0;

        if (t === CTILE_WALL) {
          key = "tile_wall_foundry";
          scale = 1.12;
          yOff = -5;
        } else if (t === CTILE_DISP_VOLT) {
          key = "dispenser_volt";
          scale = 1.14;
          yOff = -5;
        } else if (t === CTILE_DISP_CRYO) {
          key = "dispenser_cryo";
          scale = 1.14;
          yOff = -5;
        } else if (t === CTILE_DISP_HOLO) {
          key = "dispenser_holo";
          scale = 1.14;
          yOff = -5;
        } else if (t === CTILE_PACK_TOP || t === CTILE_PACK_BOT) {
          key = "packing_bench";
          scale = 1.12;
          yOff = -4;
        } else if (t === CTILE_RELAY_COUNTER) {
          key = "relay_counter";
          scale = 1.14;
          yOff = -4;
        } else if (t === CTILE_EMP_PAD) {
          key = "emp_pad";
          scale = 1.05;
        } else if (t === CTILE_CHUTE_0 || t === CTILE_CHUTE_1 || t === CTILE_CHUTE_2) {
          key = "delivery_chute";
          scale = 1.15;
          yOff = -5;
        }

        if (key) {
          const sp = new Sprite(this.atlas.tex(key));
          sp.anchor.set(0.5);
          sp.width = C_CELL * scale;
          sp.height = C_CELL * scale;
          sp.position.set(cx, cy + yOff);
          this.stationLayer.addChild(sp);

          // Show small visual ingredient emblem directly on Dispensers so recipe mapping is self-evident!
          if (t === CTILE_DISP_VOLT || t === CTILE_DISP_CRYO || t === CTILE_DISP_HOLO) {
            const embKey =
              t === CTILE_DISP_VOLT ? "c_item_volt" : t === CTILE_DISP_CRYO ? "c_item_cryo" : "c_item_holo";
            const emb = new Sprite(this.atlas.tex(embKey));
            emb.anchor.set(0.5);
            emb.width = 30;
            emb.height = 30;
            emb.position.set(cx + 4, cy - 12);
            this.stationLayer.addChild(emb);
          }
        }
      }
    }
  }

  public onEvents(events: SimEvent[], lang: "zh" | "en"): void {
    for (const ev of events) {
      const [px, py] = this.cellCenter(ev.x, ev.y);
      if (ev.kind === "pickup") {
        sfx.pickup();
        this.vfx.burst(px, py - 6, 0x38bdf8, 5, 65);
      } else if (ev.kind === "place") {
        sfx.place();
        this.vfx.burst(px, py - 6, 0xa78bfa, 5, 65);
      } else if (ev.kind === "craft") {
        sfx.craft();
        this.vfx.burst(px, py - 10, 0xfde047, 14, 125);
        this.vfx.popup(px, py - 24, lang === "zh" ? "封装完成!" : "PACKED!", 0xfef08a, 15);
      } else if (ev.kind === "overdrive") {
        sfx.overdrive();
        this.vfx.burst(px, py, 0x34d399, 16, 150);
        this.vfx.popup(px, py - 24, lang === "zh" ? "EMP 护盾开启!" : "EMP SAFE!", 0x6ee7b7, 15);
      } else if (ev.kind === "zap") {
        sfx.zap();
        this.vfx.addShake(6.0);
        this.vfx.burst(px, py - 8, 0xf43f5e, 16, 145);
        this.vfx.popup(px, py - 24, lang === "zh" ? "触电眩晕!" : "ZAPPED!", 0xfda4af, 15);
      } else if (ev.kind === "deliver") {
        const c = ev.combo ?? 1;
        sfx.deliver(c);
        this.vfx.addShake(5.5);
        this.vfx.burst(px - 10, py, 0x34d399, 20, 175);
        this.vfx.burst(px - 10, py, 0xfacc15, 14, 150);
        const tag =
          c >= 2
            ? `+${ev.value ?? 18}  ${lang === "zh" ? `连击 x${c}` : `COMBO x${c}`}!`
            : `+${ev.value ?? 18}`;
        this.vfx.popup(px - 28, py - 22, tag, 0xfef08a, 18);
      } else if (ev.kind === "expire") {
        sfx.tickUrgent();
      }
    }
  }

  public resetVfx(): void {
    this.vfx.clear();
  }

  public renderFrame(
    st: CouriersSimState,
    alpha: number,
    dtSec: number,
    ctx?: SceneRenderContext,
  ): void {
    this.elapsedSec += dtSec;
    const zh = (ctx?.lang ?? "zh") === "zh";
    const mode = ctx?.mode ?? "solo_ai";
    const easeAlpha = 1 - Math.pow(1 - Math.min(1, Math.max(0, alpha)), 2);

    // 1. Laser Crossbars at (5, 1) and (5, 5)
    const lg = this.laserGfx;
    lg.clear();
    const laserActive = st.laserPhase < 3 && st.empTimer === 0;
    const laserWarn = st.laserPhase === 7 && st.empTimer === 0;

    for (const gy of [1, 5]) {
      const [lx, ly] = this.cellCenter(5, gy);
      // Gate emitter posts
      lg.roundRect(lx - 6, ly - C_CELL * 0.46, 12, 8, 3).fill(0x334155);
      lg.roundRect(lx - 6, ly + C_CELL * 0.46 - 8, 12, 8, 3).fill(0x334155);

      if (laserActive) {
        const flick = 0.75 + 0.25 * Math.sin(this.elapsedSec * 35);
        lg.rect(lx - 5, ly - C_CELL * 0.4, 10, C_CELL * 0.8).fill({ color: 0xf43f5e, alpha: 0.35 * flick });
        lg.rect(lx - 2, ly - C_CELL * 0.4, 4, C_CELL * 0.8).fill({ color: 0xffedd5, alpha: 0.95 });
      } else if (laserWarn) {
        const blink = 0.3 + 0.4 * Math.abs(Math.sin(this.elapsedSec * 18));
        lg.rect(lx - 1.5, ly - C_CELL * 0.4, 3, C_CELL * 0.8).fill({ color: 0xfbbf24, alpha: blink });
      } else if (st.empTimer > 0) {
        lg.circle(lx, ly, 10).stroke({ color: 0x34d399, width: 2, alpha: 0.55 });
      }
    }

    // 2. Smoothly Interpolated Patrol Sweep Drones at col x=4 and col x=6
    const droneCols = [4, 6];
    for (let d = 0; d < 2; d++) {
      const dy = st.prevDroneY[d] + (st.droneY[d] - st.prevDroneY[d]) * easeAlpha;
      const [dx, dpy] = this.cellCenter(droneCols[d], dy);
      const hover = Math.sin(this.elapsedSec * 7 + d * 2) * 3;
      this.droneSprites[d].position.set(dx, dpy - 6 + hover);
      this.droneSprites[d].alpha = st.empTimer > 0 ? 0.48 : 1.0;
    }

    // 3. Floor & Relay Counter Items
    let usedFloor = 0;
    for (let y = 0; y < C_ARENA_H; y++) {
      for (let x = 0; x < C_ARENA_W; x++) {
        const item = st.floorItems[y][x];
        if (item === C_ITEM_NONE || !C_ITEM_SPRITE[item]) continue;
        let spr = this.floorPool[usedFloor];
        if (!spr) {
          spr = new Sprite(this.atlas.tex(C_ITEM_SPRITE[item]));
          spr.anchor.set(0.5);
          this.floorPool.push(spr);
          this.itemLayer.addChild(spr);
        }
        spr.visible = true;
        spr.texture = this.atlas.tex(C_ITEM_SPRITE[item]);
        spr.width = 46;
        spr.height = 46;
        const [fx, fy] = this.cellCenter(x, y);
        const yRaise = x === 5 && y === 3 ? -16 + Math.sin(this.elapsedSec * 5) * 2.5 : -4;
        spr.position.set(fx, fy + yRaise);
        usedFloor++;
      }
    }
    for (let i = usedFloor; i < this.floorPool.length; i++) {
      this.floorPool[i].visible = false;
    }

    // Packing Benches (2, 2) & (2, 4) items
    const benchCoords: Array<[number, number]> = [
      [2, 2],
      [2, 4],
    ];
    for (let b = 0; b < 2; b++) {
      const [bx, by] = this.cellCenter(benchCoords[b][0], benchCoords[b][1]);
      const showItem = st.benchOut[b] !== C_ITEM_NONE ? st.benchOut[b] : st.benchSlot[b];
      if (showItem !== C_ITEM_NONE && C_ITEM_SPRITE[showItem]) {
        this.benchIcons[b].visible = true;
        this.benchIcons[b].texture = this.atlas.tex(C_ITEM_SPRITE[showItem]);
        const bounce = st.benchOut[b] !== C_ITEM_NONE ? Math.sin(this.elapsedSec * 6) * 3 : 0;
        this.benchIcons[b].position.set(bx, by - 16 + bounce);
      } else {
        this.benchIcons[b].visible = false;
      }
    }

    // 4. Interpolate Both Couriers at 60fps
    const cIds: ["courier_p1", "courier_p2"] = ["courier_p1", "courier_p2"];
    for (let i = 0; i < 2; i++) {
      const [px0, py0] = st.prevAgentPos[i];
      const [px1, py1] = st.agentPos[i];
      const moving = px0 !== px1 || py0 !== py1;
      const gx = px0 + (px1 - px0) * easeAlpha;
      const gy = py0 + (py1 - py0) * easeAlpha;
      const [sx, sy] = this.cellCenter(gx, gy);
      const bob = moving ? Math.abs(Math.sin(alpha * Math.PI)) * 6.5 : Math.sin(this.elapsedSec * 4 + i) * 1.5;
      const stunJitter = st.agentStun[i] > 0 ? Math.sin(this.elapsedSec * 45) * 4 : 0;

      this.pShadows[i].position.set(sx, sy);
      this.pRings[i].position.set(sx, sy);
      this.pSprites[i].texture = this.atlas.charTex(cIds[i], st.agentDir[i]);
      this.pSprites[i].position.set(sx + stunJitter, sy - bob);
      this.pSprites[i].tint = st.agentStun[i] > 0 ? 0xfda4af : 0xffffff;

      const held = st.agentInv[i];
      if (held !== C_ITEM_NONE && C_ITEM_SPRITE[held]) {
        this.pHeldSprites[i].visible = true;
        this.pHeldSprites[i].texture = this.atlas.tex(C_ITEM_SPRITE[held]);
        this.pHeldSprites[i].position.set(sx + stunJitter, sy - 41 - bob);
      } else {
        this.pHeldSprites[i].visible = false;
      }

      const pLabel =
        i === 0
          ? mode === "ai_duo"
            ? "AI-1(左屋)"
            : zh
              ? "1P 你(左屋打包)"
              : "1P YOU (PACK)"
          : mode === "coop_2p"
            ? zh
              ? "2P (右屋派送)"
              : "2P (DELIVER)"
            : mode === "ai_duo"
              ? "AI-2(右屋)"
              : zh
                ? "AI队友(右屋派送)"
                : "AI PARTNER";
      this.pBadges[i].setStyle(pLabel, i === 0 ? 0xfacc15 : 0xe879f9, i === 0 ? 0xfef9c3 : 0xfae8ff);
      this.pBadges[i].view.position.set(sx + stunJitter, sy - (held !== C_ITEM_NONE ? 66 : 49) - bob);
    }

    this.stDispBadge.setStyle(zh ? "原料架[空格]" : "PARTS[SPACE]", 0x38bdf8, 0xe0f2fe);
    this.stBenchBadge.setStyle(zh ? "打包台(塞2件)" : "PACK 2x", 0xc084fc, 0xf3e8ff);
    this.stRelayBadge.setStyle(
      st.floorItems[3][5] !== C_ITEM_NONE
        ? zh
          ? "包裹待取!"
          : "TAKE PARCEL!"
        : zh
          ? "中继窗[递/取]"
          : "PASS WINDOW",
      0x34d399,
      0xd1fae5,
    );
    this.stEmpBadge.setStyle(
      st.empTimer > 0 ? (zh ? "激光已关闭!" : "LASER OFF!") : zh ? "⚡踩此关激光" : "⚡DISABLE LASER",
      0x34d399,
      0xd1fae5,
    );
    this.stChuteBadge.setStyle(zh ? "收件口 ➜" : "DROP OFF", 0xfacc15, 0xfef9c3);

    // 5. Visual Gauges, EMP Shield Border & Chute Recipe Bubbles (Zero debug text!)
    const g = this.dynamicGauges;
    g.clear();

    if (st.empTimer > 0) {
      g.roundRect(-8, -8, this.boardWidth + 16, this.boardHeight + 16, 18).stroke({
        color: 0x34d399,
        width: 3.5,
        alpha: 0.65,
      });
    }

    // Highlight Relay Counter when a parcel is waiting for pickup!
    if (st.floorItems[3][5] !== C_ITEM_NONE) {
      const [rx, ry] = this.cellCenter(5, 3);
      const p = 0.45 + 0.45 * Math.sin(this.elapsedSec * 8);
      g.circle(rx, ry - 14, 26).stroke({ color: 0x34d399, width: 3, alpha: p });
    }

    // Right Express Chutes at (10, 1), (10, 3), (10, 5): show Parcel + 2 recipe component icons + urgency bar!
    const chuteYs = [1, 3, 5];
    for (let c = 0; c < 3; c++) {
      const [cx, cy] = this.cellCenter(10, chuteYs[c]);
      const bx = cx - 8;
      const by = cy - 28;
      const ord = st.orders[c];
      const borderCol =
        ord === C_ITEM_PARCEL_CYAN ? 0x22d3ee : ord === C_ITEM_PARCEL_VIOLET ? 0xc084fc : 0xfbbf24;

      g.roundRect(bx - 30, by - 22, 60, 48, 11)
        .fill({ color: 0x0f172a, alpha: 0.92 })
        .stroke({ color: borderCol, width: 2.5 });

      const tFrac = Math.max(0, Math.min(1, st.orderTimers[c] / 60));
      const barCol = tFrac > 0.45 ? 0x34d399 : tFrac > 0.22 ? 0xfbbf24 : 0xf43f5e;
      g.roundRect(bx - 24, by + 19, 48, 4.5, 2).fill(0x1e293b);
      g.roundRect(bx - 24, by + 19, Math.max(4, 48 * tFrac), 4.5, 2).fill(barCol);

      this.chuteParcelIcons[c].texture = this.atlas.tex(C_ITEM_SPRITE[ord] ?? "c_parcel_cyan");
      this.chuteParcelIcons[c].position.set(bx - 11, by - 2);

      const [ingA, ingB] = PARCEL_RECIPES[ord] ?? [C_ITEM_VOLT, C_ITEM_CRYO];
      this.chuteIngIcons[c][0].texture = this.atlas.tex(C_ITEM_SPRITE[ingA]);
      this.chuteIngIcons[c][1].texture = this.atlas.tex(C_ITEM_SPRITE[ingB]);
      this.chuteIngIcons[c][0].position.set(bx + 15, by - 10);
      this.chuteIngIcons[c][1].position.set(bx + 15, by + 7);
    }

    const { shakeX, shakeY } = this.vfx.update(dtSec);
    this.world.position.set(shakeX, shakeY);
  }
}
