/**
 * High-Juice Arcade VFX System for PixiJS v8:
 * - Particle bursts (sparks, golden fusion dust, emerald confetti, overdrive rings)
 * - Floating arcade score & combo popups
 * - Damped camera trauma shake
 */

import { Container, Graphics, Text } from "pixi.js";
import { GlowFilter } from "pixi-filters";

interface Particle {
  gfx: Graphics;
  vx: number;
  vy: number;
  life: number;
  maxLife: number;
  scale0: number;
}

interface FloatingLabel {
  txt: Text;
  vy: number;
  life: number;
  maxLife: number;
}

export class CalloutBadge {
  public readonly view = new Container();
  private readonly bg = new Graphics();
  private readonly txt: Text;
  private lastKey = "";

  constructor(
    initialText: string,
    borderColor = 0x22d3ee,
    textColor = 0xf8fafc,
    fontSize = 11.5,
    private readonly withPointer = false,
  ) {
    this.txt = new Text({
      text: initialText,
      style: {
        fontFamily: "'Outfit', 'Noto Sans SC', system-ui, sans-serif",
        fontSize,
        fontWeight: "800",
        fill: textColor,
      },
    });
    this.txt.anchor.set(0.5);
    this.view.addChild(this.bg, this.txt);
    this.setStyle(initialText, borderColor, textColor);
  }

  public setStyle(text: string, borderColor = 0x22d3ee, textColor = 0xf8fafc): void {
    const key = `${text}|${borderColor}|${textColor}`;
    if (key === this.lastKey) return;
    this.lastKey = key;

    this.txt.text = text;
    this.txt.style.fill = textColor;

    const padX = 8;
    const padY = 3.5;
    const w = Math.max(36, this.txt.width + padX * 2);
    const h = Math.max(18, this.txt.height + padY * 2);

    this.bg.clear();
    this.bg
      .roundRect(-w * 0.5, -h * 0.5, w, h, 7)
      .fill({ color: 0x050b18, alpha: 0.88 })
      .stroke({ color: borderColor, width: 1.8, alpha: 0.95 });

    if (this.withPointer) {
      this.bg
        .moveTo(-4.5, h * 0.5)
        .lineTo(4.5, h * 0.5)
        .lineTo(0, h * 0.5 + 5)
        .closePath()
        .fill({ color: borderColor, alpha: 0.95 });
    }
  }
}

export class VfxManager {
  public readonly container = new Container();
  private readonly particleLayer = new Container();
  private readonly labelLayer = new Container();
  private particles: Particle[] = [];
  private labels: FloatingLabel[] = [];
  private shakeMag = 0;

  constructor() {
    this.particleLayer.filters = [
      new GlowFilter({ distance: 12, outerStrength: 1.8, innerStrength: 0.3, color: 0xffffff, quality: 0.25 }),
    ];
    this.container.addChild(this.particleLayer, this.labelLayer);
  }

  public clear(): void {
    for (const p of this.particles) p.gfx.destroy();
    for (const l of this.labels) l.txt.destroy();
    this.particles = [];
    this.labels = [];
    this.shakeMag = 0;
  }

  public addShake(amount: number): void {
    this.shakeMag = Math.min(10, Math.max(this.shakeMag, amount));
  }

  public burst(x: number, y: number, color: number, count = 12, speed = 135): void {
    for (let i = 0; i < count; i++) {
      const ang = (Math.PI * 2 * i) / count + (Math.random() - 0.5) * 0.45;
      const spd = speed * (0.45 + Math.random() * 0.75);
      const r = 3 + Math.random() * 3.5;
      const g = new Graphics().circle(0, 0, r).fill(color);
      g.position.set(x, y);
      this.particleLayer.addChild(g);
      const maxLife = 0.36 + Math.random() * 0.24;
      this.particles.push({
        gfx: g,
        vx: Math.cos(ang) * spd,
        vy: Math.sin(ang) * spd - 24,
        life: maxLife,
        maxLife,
        scale0: 1,
      });
    }
  }

  public popup(x: number, y: number, message: string, color = 0xfef08a, size = 16): void {
    const txt = new Text({
      text: message,
      style: {
        fontFamily: "'JetBrains Mono', 'Outfit', system-ui, sans-serif",
        fontSize: size,
        fontWeight: "800",
        fill: color,
        stroke: { color: 0x090d16, width: 4 },
        dropShadow: {
          color: 0x000000,
          alpha: 0.55,
          blur: 2,
          distance: 2,
          angle: Math.PI / 2,
        },
      },
    });
    txt.anchor.set(0.5);
    txt.position.set(x, y);
    this.labelLayer.addChild(txt);
    this.labels.push({
      txt,
      vy: -48,
      life: 0.85,
      maxLife: 0.85,
    });
  }

  public update(dtSec: number): { shakeX: number; shakeY: number } {
    for (let i = this.particles.length - 1; i >= 0; i--) {
      const p = this.particles[i];
      p.life -= dtSec;
      if (p.life <= 0) {
        p.gfx.destroy();
        this.particles.splice(i, 1);
        continue;
      }
      p.vy += 190 * dtSec;
      p.gfx.x += p.vx * dtSec;
      p.gfx.y += p.vy * dtSec;
      const ratio = Math.max(0, p.life / p.maxLife);
      p.gfx.alpha = ratio;
      p.gfx.scale.set(p.scale0 * (0.35 + 0.65 * ratio));
    }

    for (let i = this.labels.length - 1; i >= 0; i--) {
      const l = this.labels[i];
      l.life -= dtSec;
      if (l.life <= 0) {
        l.txt.destroy();
        this.labels.splice(i, 1);
        continue;
      }
      l.txt.y += l.vy * dtSec;
      l.vy *= Math.pow(0.25, dtSec);
      const ratio = Math.max(0, l.life / l.maxLife);
      l.txt.alpha = Math.min(1, ratio * 1.6);
    }

    let shakeX = 0;
    let shakeY = 0;
    if (this.shakeMag > 0.15) {
      shakeX = (Math.random() - 0.5) * 2 * this.shakeMag;
      shakeY = (Math.random() - 0.5) * 2 * this.shakeMag;
      this.shakeMag *= Math.pow(0.008, dtSec);
    } else {
      this.shakeMag = 0;
    }
    return { shakeX, shakeY };
  }
}
