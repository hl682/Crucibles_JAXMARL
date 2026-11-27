/**
 * PixiJS v8 Scene View for Fog Tactics (fog_tactics_v2).
 * 14x10 1v1 RTS Fog-of-War assault with true unilateral fog stealth in 1P mode,
 * plasma laser beams, base & crystal landmark callouts, and 4-skill visual VFX.
 */

import { Container, Graphics, Sprite } from "pixi.js";
import { sfx } from "../audio/sfx";
import {
  FOG_H,
  FOG_W,
  FogSimState,
  MAX_CARGO,
} from "../sim/fogTactics";
import { SimEvent } from "../sim/blastArena";
import { AtlasBank } from "./assets";
import { Lang } from "./arcadeCanvas";
import { CalloutBadge, VfxManager } from "./vfx";
import { SceneRenderContext } from "./workshopScene";

export const FOG_CELL = 56;

export class FogTacticsSceneView {
  public readonly root = new Container();
  public readonly boardWidth = FOG_W * FOG_CELL;
  public readonly boardHeight = FOG_H * FOG_CELL;

  private readonly world = new Container();
  private readonly floorLayer = new Container();
  private readonly structureLayer = new Container();
  private readonly mineralLayer = new Container();
  private readonly actorLayer = new Container();
  private readonly fogGfx = new Graphics();
  private readonly attackGfx = new Graphics();
  private readonly hudGfx = new Graphics();
  private readonly uiLayer = new Container();
  private readonly vfx = new VfxManager();

  private mineralSprites: Sprite[] = [];
  private mineralBadges: CalloutBadge[] = [];
  private baseSprites: [Sprite, Sprite];
  private baseBadges: [CalloutBadge, CalloutBadge];
  private unitRings: [Graphics, Graphics];
  private unitSprites: [Sprite, Sprite];
  private unitShields: [Graphics, Graphics];
  private unitBadges: [CalloutBadge, CalloutBadge];

  private beamFlashes: Array<{ x1: number; y1: number; x2: number; y2: number; col: number; life: number }> = [];
  private lastMode: "solo_ai" | "coop_2p" | "ai_duo" = "solo_ai";
  private lastVis0: boolean[][] | null = null;
  private elapsedSec = 0;

  constructor(private readonly atlas: AtlasBank) {
    this.root.addChild(this.world);

    const frame = new Graphics()
      .roundRect(-14, -14, this.boardWidth + 28, this.boardHeight + 28, 20)
      .fill({ color: 0x080e18, alpha: 0.96 })
      .stroke({ color: 0x1e293b, width: 3 });
    this.world.addChild(frame);

    this.world.addChild(
      this.floorLayer,
      this.structureLayer,
      this.mineralLayer,
      this.actorLayer,
      this.fogGfx,
      this.attackGfx,
      this.hudGfx,
      this.uiLayer,
      this.vfx.container,
    );

    this.buildStaticMap();

    this.baseSprites = [
      new Sprite(this.atlas.tex("base_depot")),
      new Sprite(this.atlas.tex("base_depot")),
    ];
    for (let i = 0; i < 2; i++) {
      this.baseSprites[i].anchor.set(0.5);
      this.baseSprites[i].width = FOG_CELL * 1.45;
      this.baseSprites[i].height = FOG_CELL * 1.45;
      this.structureLayer.addChild(this.baseSprites[i]);
    }

    this.baseBadges = [
      new CalloutBadge("🟦 我方基地(回城存矿)", 0x22d3ee, 0xecfeff, 10.5),
      new CalloutBadge("🟥 敌方基地", 0xfb7185, 0xffe4e6, 10.5),
    ];
    this.uiLayer.addChild(this.baseBadges[0].view, this.baseBadges[1].view);

    for (let i = 0; i < 4; i++) {
      const texKey = i % 2 === 0 ? "mineral_node_cyan" : "mineral_node_gold";
      const spr = new Sprite(this.atlas.tex(texKey));
      spr.anchor.set(0.5);
      spr.width = FOG_CELL * 0.86;
      spr.height = FOG_CELL * 0.86;
      this.mineralLayer.addChild(spr);
      this.mineralSprites.push(spr);

      const mb = new CalloutBadge("💎 晶矿[空格]", 0xfacc15, 0xfef9c3, 10);
      this.uiLayer.addChild(mb.view);
      this.mineralBadges.push(mb);
    }

    this.unitRings = [
      new Graphics().circle(0, 12, 19).stroke({ color: 0x22d3ee, width: 2.8 }),
      new Graphics().circle(0, 12, 19).stroke({ color: 0xfb7185, width: 2.8 }),
    ];
    this.unitShields = [new Graphics(), new Graphics()];
    this.unitSprites = [
      new Sprite(this.atlas.charTex("courier_p1", 2)),
      new Sprite(this.atlas.charTex("courier_p2", 2)),
    ];

    for (let i = 0; i < 2; i++) {
      this.unitSprites[i].anchor.set(0.5, 0.65);
      this.unitSprites[i].width = FOG_CELL * 0.88;
      this.unitSprites[i].height = FOG_CELL * 0.88;
      this.actorLayer.addChild(this.unitRings[i], this.unitShields[i], this.unitSprites[i]);
    }

    this.unitBadges = [
      new CalloutBadge("1P 你 · 矿0/3", 0x22d3ee, 0xecfeff, 11, true),
      new CalloutBadge("AI对手 · 矿0/3", 0xfb7185, 0xffe4e6, 11, true),
    ];
    this.uiLayer.addChild(this.unitBadges[0].view, this.unitBadges[1].view);
  }

  private buildStaticMap(): void {
    const bg = new Graphics();
    bg.rect(0, 0, this.boardWidth, this.boardHeight).fill(0x0f172a);
    for (let x = 0; x <= this.boardWidth; x += FOG_CELL) {
      bg.moveTo(x, 0).lineTo(x, this.boardHeight).stroke({ color: 0x1e293b, width: 1 });
    }
    for (let y = 0; y <= this.boardHeight; y += FOG_CELL) {
      bg.moveTo(0, y).lineTo(this.boardWidth, y).stroke({ color: 0x1e293b, width: 1 });
    }
    this.floorLayer.addChild(bg);
  }

  public resetVfx(): void {
    this.vfx.clear();
    this.attackGfx.clear();
    this.beamFlashes = [];
    this.world.position.set(0, 0);
  }

  public onEvents(events: SimEvent[], lang: Lang): void {
    const zh = lang === "zh";
    for (const ev of events) {
      if (
        this.lastMode === "solo_ai" &&
        ev.agentIdx === 1 &&
        this.lastVis0 &&
        !this.lastVis0[ev.y]?.[ev.x]
      ) {
        continue; // Keep unseen rival actions stealthy inside Fog-of-War!
      }
      const px = ev.x * FOG_CELL + FOG_CELL * 0.5;
      const py = ev.y * FOG_CELL + FOG_CELL * 0.5;

      if (ev.kind === "harvest") {
        this.vfx.burst(px, py, 0x06b6d4, 10, 110);
        this.vfx.popup(px, py - 14, zh ? "💎 +1 晶矿" : "💎 +1 GEM", 0x38bdf8, 14);
        sfx.pickup();
      } else if (ev.kind === "deposit") {
        this.vfx.burst(px, py, 0xfacc15, 22, 185);
        this.vfx.popup(
          px,
          py - 18,
          `+${(ev.value ?? 1) * 25} ${zh ? "入库得分!" : "BANKED!"}`,
          0xfacc15,
          17,
        );
        sfx.deliver(ev.value ?? 1);
      } else if (ev.kind === "shield") {
        this.vfx.burst(px, py, 0x38bdf8, 14, 130);
        this.vfx.popup(px, py - 16, zh ? "🛡️ 护盾+25" : "🛡️ SHIELD +25", 0x7dd3fc, 14);
        sfx.overdrive();
      } else if (ev.kind === "dash") {
        this.vfx.burst(px, py, 0x22d3ee, 10, 110);
        this.vfx.popup(px, py - 16, zh ? "💨 闪现!" : "💨 DASH!", 0x67e8f9, 14);
        sfx.unjam();
      } else if (ev.kind === "attack") {
        this.vfx.burst(px, py, 0xf43f5e, 16, 155);
        this.vfx.popup(px, py - 16, "-20 HP!", 0xfda4af, 15);
        this.vfx.addShake(4);
        sfx.zap();
      }
    }
  }

  public renderFrame(
    state: FogSimState,
    alpha: number,
    dtSec: number,
    ctx?: SceneRenderContext,
  ): void {
    this.elapsedSec += dtSec;
    const zh = (ctx?.lang ?? "zh") === "zh";
    const mode = ctx?.mode ?? "solo_ai";
    this.lastMode = mode;
    this.lastVis0 = state.visMasks[0];
    const { shakeX, shakeY } = this.vfx.update(dtSec);
    this.world.position.set(shakeX, shakeY);

    this.attackGfx.clear();
    this.hudGfx.clear();

    // Capture new laser beams
    if (alpha < 0.25 && state.activeBeams.length > 0) {
      for (const bm of state.activeBeams) {
        const x1 = bm.from[0] * FOG_CELL + FOG_CELL * 0.5;
        const y1 = bm.from[1] * FOG_CELL + FOG_CELL * 0.5;
        const x2 = bm.to[0] * FOG_CELL + FOG_CELL * 0.5;
        const y2 = bm.to[1] * FOG_CELL + FOG_CELL * 0.5;
        if (!this.beamFlashes.some((f) => f.x1 === x1 && f.y1 === y1 && f.life > 0.16)) {
          this.beamFlashes.push({
            x1,
            y1,
            x2,
            y2,
            col: bm.team === 0 ? 0x22d3ee : 0xf43f5e,
            life: 0.22,
          });
        }
      }
    }

    // 1. Base Depots & Callouts
    for (let i = 0; i < 2; i++) {
      const [bx, by] = state.bases[i];
      const px = bx * FOG_CELL + FOG_CELL * 0.5;
      const py = by * FOG_CELL + FOG_CELL * 0.5;
      this.baseSprites[i].position.set(px, py);
      this.baseBadges[i].setStyle(
        i === 0
          ? zh ? `🟦 我方金库 (${state.bankedResources[0]}颗)` : `🟦 YOUR VAULT (${state.bankedResources[0]})`
          : zh ? `🟥 敌方金库 (${state.bankedResources[1]}颗)` : `🟥 RIVAL VAULT (${state.bankedResources[1]})`,
        i === 0 ? 0x22d3ee : 0xfb7185,
        i === 0 ? 0xecfeff : 0xffe4e6,
      );
      this.baseBadges[i].view.position.set(px + (i === 0 ? 32 : -28), py + (i === 0 ? -34 : 34));
    }

    // 2. Fog-of-War Shroud (Unilateral Team 0 in 1P mode; Union vision in 2P / AI Spectate)
    this.fogGfx.clear();
    const isTileVisible = (r: number, c: number) =>
      mode === "solo_ai"
        ? state.visMasks[0][r][c]
        : state.visMasks[0][r][c] || state.visMasks[1][r][c];

    for (let r = 0; r < FOG_H; r++) {
      for (let c = 0; c < FOG_W; c++) {
        if (state.solid[r][c]) {
          // Draw solid terrain beneath fog so walls remain legible silhouettes!
          this.fogGfx
            .roundRect(c * FOG_CELL + 2, r * FOG_CELL + 2, FOG_CELL - 4, FOG_CELL - 4, 6)
            .fill(0x273549)
            .stroke({ color: 0x475569, width: 1.5 });
        }
        if (!isTileVisible(r, c)) {
          this.fogGfx
            .rect(c * FOG_CELL, r * FOG_CELL, FOG_CELL, FOG_CELL)
            .fill({ color: 0x040812, alpha: 0.78 });
        }
      }
    }

    // 3. Mineral Nodes (locations known on tactical radar, capacity pips shown!)
    for (let n = 0; n < state.nodes.length; n++) {
      const node = state.nodes[n];
      const spr = this.mineralSprites[n];
      const mb = this.mineralBadges[n];
      if (node.active && node.capacity > 0) {
        spr.visible = true;
        const nx = node.pos[0] * FOG_CELL + FOG_CELL * 0.5;
        const ny = node.pos[1] * FOG_CELL + FOG_CELL * 0.5;
        spr.position.set(nx, ny + Math.sin(this.elapsedSec * 4 + n) * 2);

        const visHere = isTileVisible(node.pos[1], node.pos[0]);
        mb.view.visible = visHere && n === 0;
        mb.setStyle(zh ? "💎 晶矿[空格]" : "💎 MINE[SPACE]", 0xfacc15, 0xfef9c3);
        mb.view.position.set(nx, ny - 32);

        for (let p = 0; p < Math.min(node.capacity, 5); p++) {
          this.hudGfx
            .circle(nx - 14 + p * 7, ny + FOG_CELL * 0.36, 2.5)
            .fill({ color: 0xfacc15, alpha: visHere ? 0.95 : 0.4 });
        }
      } else {
        spr.visible = false;
        mb.view.visible = false;
      }
    }

    // 4. Units (Enemy strictly hidden when in Fog-of-War during 1P solo play!)
    for (let i = 0; i < 2; i++) {
      const u = state.units[i];
      const spr = this.unitSprites[i];
      const ring = this.unitRings[i];
      const sg = this.unitShields[i];
      const badge = this.unitBadges[i];
      sg.clear();

      const revealed = i === 0 || isTileVisible(u.pos[1], u.pos[0]);
      if (!u.alive || !revealed) {
        spr.visible = false;
        ring.visible = false;
        badge.view.visible = false;
        continue;
      }
      spr.visible = true;
      ring.visible = true;
      badge.view.visible = true;

      const px = (u.prevPos[0] + (u.pos[0] - u.prevPos[0]) * alpha) * FOG_CELL + FOG_CELL * 0.5;
      const py = (u.prevPos[1] + (u.pos[1] - u.prevPos[1]) * alpha) * FOG_CELL + FOG_CELL * 0.5;

      ring.position.set(px, py);
      spr.position.set(px, py);
      const cid = i === 0 ? "courier_p1" : "courier_p2";
      spr.texture = this.atlas.charTex(cid, u.facing);

      if (u.shield > 0) {
        const sRadius = FOG_CELL * 0.48 + Math.sin(this.elapsedSec * 10) * 2;
        sg.circle(px, py, sRadius).stroke({ color: 0x38bdf8, width: 3, alpha: 0.85 });
        sg.circle(px, py, sRadius - 2).fill({ color: 0x0284c7, alpha: 0.22 });
      }

      // Friendly Vision Ring preview around Player 1
      if (i === 0 && mode === "solo_ai") {
        this.hudGfx.circle(px, py, 4.0 * FOG_CELL).stroke({ color: 0x22d3ee, width: 1.2, alpha: 0.22 });
      }

      // HP Bar + Cargo Gems
      const barW = 32;
      const barH = 5;
      const hx = px - barW * 0.5;
      const hy = py - FOG_CELL * 0.56;
      this.hudGfx.roundRect(hx - 1, hy - 1, barW + 2, barH + 2, 2.5).fill(0x020617);
      const hpRatio = Math.max(0, u.hp / 100);
      const hpCol = hpRatio > 0.5 ? 0x10b981 : hpRatio > 0.25 ? 0xf59e0b : 0xef4444;
      this.hudGfx.roundRect(hx, hy, barW * hpRatio, barH, 2.5).fill(hpCol);

      for (let c = 0; c < MAX_CARGO; c++) {
        this.hudGfx
          .circle(px - 9 + c * 9, hy - 7, 3.5)
          .fill(c < u.cargo ? 0x22d3ee : 0x1e293b)
          .stroke({ color: 0x67e8f9, width: 1 });
      }

      const who =
        i === 0
          ? mode === "ai_duo"
            ? "AI-蓝"
            : zh
              ? "1P 你"
              : "1P YOU"
          : mode === "coop_2p"
            ? zh
              ? "2P 对手"
              : "2P RIVAL"
            : mode === "ai_duo"
              ? "AI-红"
              : zh
                ? "AI 对手"
                : "AI RIVAL";
      badge.setStyle(
        zh
          ? `${who} · 背矿${u.cargo}/${MAX_CARGO}`
          : `${who} · ${u.cargo}/${MAX_CARGO}`,
        i === 0 ? 0x22d3ee : 0xfb7185,
        i === 0 ? 0xecfeff : 0xffe4e6,
      );
      badge.view.position.set(px, hy - 22);
    }

    // 5. Render Plasma Combat Beams
    for (let b = this.beamFlashes.length - 1; b >= 0; b--) {
      const bm = this.beamFlashes[b];
      bm.life -= dtSec;
      if (bm.life <= 0) {
        this.beamFlashes.splice(b, 1);
        continue;
      }
      const a = Math.min(1, bm.life / 0.22);
      this.attackGfx.moveTo(bm.x1, bm.y1).lineTo(bm.x2, bm.y2).stroke({ color: bm.col, width: 8, alpha: 0.5 * a });
      this.attackGfx.moveTo(bm.x1, bm.y1).lineTo(bm.x2, bm.y2).stroke({ color: 0xffffff, width: 3, alpha: a });
    }
  }
}
