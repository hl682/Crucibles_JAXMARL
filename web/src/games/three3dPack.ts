/**
 * Batch 6 Web Pack — 4 Studio True-3D Three.js + Blender PBR .glb Games (v2.2, 25Hz):
 * - sky_sumo_3d     (1v1 PvP Floating Golden-Twilight Hex Arena + Samurai Sumo Mechs)
 * - robo_soccer_3d  (1v1 PvP Cyberpunk Floodlit Stadium + Nitro Rocket Cars + Plasma Ball)
 * - hover_rescue_3d (Co-op Sunset Red-Rock Canyon + Ducted-Fan Drones + Reactor Core)
 * - voxel_bridge_3d (Co-op Sunlit Floating Sky-Islands + Architect Bot + Knight + Gold Cart + Slimes + Beacon)
 *
 * Powered by SharedThreeStage: RoomEnvironment IBL, UnrealBloomPass, Sky Domes,
 * RTX 5090 Cycles PBR floor textures, 12 Blender .glb models, and 3D particle VFX!
 */

import * as THREE from "three";
import { Container, Graphics } from "pixi.js";
import { sfx } from "../audio/sfx";
import { CalloutBadge, VfxManager } from "../render/vfx";
import {
  ArcadeGameModule,
  emptyInput,
  GameHud,
  GameInitContext,
  Lang,
  PlayerInput,
  PlayMode,
  RenderContext,
  ThreeHost,
} from "./types";

const CYAN = 0x22d3ee;
const ROSE = 0xfb7185;
const GOLD = 0xfacc15;
const EMERALD = 0x34d399;
const DT = 0.04;
const G3 = -22;

function addCinematicLights(
  scene: THREE.Scene,
  sunCol = 0xfff3d6,
  sunIntensity = 1.65,
  skyCol = 0x93c5fd,
  groundCol = 0x1e293b,
  rimCol = 0x38bdf8,
): void {
  const hemi = new THREE.HemisphereLight(skyCol, groundCol, 0.58);
  scene.add(hemi);

  const dir = new THREE.DirectionalLight(sunCol, sunIntensity);
  dir.position.set(12, 20, 14);
  dir.castShadow = true;
  dir.shadow.mapSize.set(2048, 2048);
  dir.shadow.bias = -0.0008;
  dir.shadow.camera.near = 2;
  dir.shadow.camera.far = 65;
  const d = 18;
  dir.shadow.camera.left = -d;
  dir.shadow.camera.right = d;
  dir.shadow.camera.top = d;
  dir.shadow.camera.bottom = -d;
  scene.add(dir);

  const rim = new THREE.DirectionalLight(rimCol, 0.55);
  rim.position.set(-14, 10, -12);
  scene.add(rim);
}

function projectToScreen(
  worldPos: THREE.Vector3,
  camera: THREE.PerspectiveCamera,
  bw: number,
  bh: number,
): [number, number] {
  const v = worldPos.clone().project(camera);
  return [(v.x * 0.5 + 0.5) * bw, (-v.y * 0.5 + 0.5) * bh];
}

function attachGlbOrFallback(
  three: ThreeHost,
  holder: THREE.Group,
  glbName: string,
  scale: number,
  fallback: THREE.Object3D,
): void {
  holder.add(fallback);
  three.loadGlb(glbName).then((obj) => {
    if (!obj || !holder.parent) return;
    holder.clear();
    obj.scale.setScalar(scale);
    holder.add(obj);
  });
}

function makeContactShadow(radius = 0.8): THREE.Mesh {
  const m = new THREE.Mesh(
    new THREE.CircleGeometry(radius, 24),
    new THREE.MeshBasicMaterial({ color: 0x020617, transparent: true, opacity: 0.42, depthWrite: false }),
  );
  m.rotation.x = -Math.PI / 2;
  m.position.y = 0.03;
  return m;
}

class SparkSystem3D {
  private items: Array<{ mesh: THREE.Mesh; vx: number; vy: number; vz: number; life: number; maxLife: number }> = [];
  private readonly geo = new THREE.IcosahedronGeometry(0.14, 0);

  burst(scene: THREE.Scene, x: number, y: number, z: number, color: number, count = 14, speed = 8): void {
    const mat = new THREE.MeshBasicMaterial({ color });
    for (let i = 0; i < count; i++) {
      const m = new THREE.Mesh(this.geo, mat);
      m.position.set(x, y, z);
      const ang = (i / count) * Math.PI * 2 + Math.random() * 0.5;
      const spd = speed * (0.4 + Math.random() * 0.8);
      scene.add(m);
      this.items.push({
        mesh: m,
        vx: Math.cos(ang) * spd,
        vy: 2.5 + Math.random() * speed * 0.65,
        vz: Math.sin(ang) * spd,
        life: 0.45 + Math.random() * 0.25,
        maxLife: 0.7,
      });
    }
  }

  update(scene: THREE.Scene, dt: number): void {
    for (let i = this.items.length - 1; i >= 0; i--) {
      const p = this.items[i];
      p.life -= dt;
      if (p.life <= 0) {
        scene.remove(p.mesh);
        this.items.splice(i, 1);
        continue;
      }
      p.vy -= 18 * dt;
      p.mesh.position.x += p.vx * dt;
      p.mesh.position.y += p.vy * dt;
      p.mesh.position.z += p.vz * dt;
      const s = Math.max(0.05, p.life / p.maxLife);
      p.mesh.scale.setScalar(s);
    }
  }

  clear(scene: THREE.Scene): void {
    for (const p of this.items) scene.remove(p.mesh);
    this.items = [];
  }
}

function who(idx: 0 | 1, mode: PlayMode, pvp: boolean, lang: Lang): string {
  const zh = lang === "zh";
  if (mode === "ai_duo") return idx === 0 ? "AI-1" : "AI-2";
  if (idx === 0) return zh ? "1P 你" : "1P YOU";
  if (mode === "coop_2p") return "2P";
  return pvp ? (zh ? "AI 对手" : "AI RIVAL") : (zh ? "AI 队友" : "AI PARTNER");
}

// ============================================================================
// 1. sky_sumo_3d (1v1 PvP Floating Twilight Sky-Ring Samurai Mech Brawler)
// ============================================================================
class SkySumo3DGame implements ArcadeGameModule {
  id = "sky_sumo_3d";
  family = "three3d" as const;
  dimension = "3D" as const;
  isPvp = true;
  stepMs = 40;
  boardWidth = 960;
  boardHeight = 540;

  titleZh = "云端相扑 3D · Three.js 机甲";
  titleEn = "Sky Sumo 3D · Three.js Mechs";
  descZh = "真 3D Three.js + Blender 武士机甲 + 光追倒角材质 + Bloom 泛光！在缩小的浮空云海擂台撞飞红方机甲！";
  descEn = "True-3D Three.js + Blender GLB Samurai Mechs + Bloom! Jump and dash-slam on a shrinking twilight cloud-sea hex arena!";
  missionZh = "玩法：WASD 3D 走位，按【空格/左键】释放冲刺撞击将红方机甲顶下擂台(+30)，按【Shift/右键】凌空跳跃躲避冲击！先打落 5 次或高分获胜！";
  missionEn = "Move in 3D with WASD, press [Space/Click] for a Charge Dash knockback (+30 Ring-Out), press [Shift/R-Click] to jump! First to 5 KOs wins!";
  controlsZh = '<span><kbd>WASD</kbd>/<kbd>🎮左摇杆</kbd> 3D移动</span><span><kbd>Space</kbd>/<kbd>左键</kbd>/<kbd>🎮A</kbd> 冲撞震荡</span><span><kbd>Shift</kbd>/<kbd>右键</kbd>/<kbd>🎮B</kbd> 跳跃</span>';
  controlsEn = '<span><kbd>WASD</kbd>/<kbd>🎮L-Stick</kbd> Move</span><span><kbd>Space</kbd>/<kbd>Click</kbd> Dash Slam</span><span><kbd>Shift</kbd>/<kbd>R-Click</kbd> Jump</span>';

  private root!: Container;
  private three!: ThreeHost;
  private vfx = new VfxManager();
  private sparks = new SparkSystem3D();
  private badges: CalloutBadge[] = [];
  private mechs: THREE.Group[] = [];
  private shadows: THREE.Mesh[] = [];
  private platformGrp!: THREE.Group;
  private clouds: THREE.Mesh[] = [];
  private shockwave!: THREE.Mesh;
  private shockLife = 0;

  private pos = [[-2.6, 0, 0], [2.6, 0, 0]];
  private vel = [[0, 0, 0], [0, 0, 0]];
  private dashCd = [0, 0];
  private ringOuts = [0, 0];
  private score = [0, 0];
  private stepCount = 0;
  private maxSteps = 1200;
  private rumble: [number, number] = [0, 0];
  private elapsed = 0;

  private ringR(): number { return Math.max(4.2, 7.6 - 3.4 * (this.stepCount / this.maxSteps)); }

  init(ctx: GameInitContext): void {
    this.root = ctx.root;
    this.three = ctx.three!;
    this.root.addChild(this.vfx.container);
    this.badges = [
      new CalloutBadge("1P 蓝机甲", CYAN, 0xecfeff, 11.5, true),
      new CalloutBadge("AI 红机甲", ROSE, 0xffe4e6, 11.5, true),
    ];
    for (const b of this.badges) this.root.addChild(b.view);
    this.build3D();
    this.restart();
  }

  private build3D(): void {
    this.three.clearScene();
    this.three.setSkyPreset("sky");
    this.three.setBloom(0.28, 1.08);
    addCinematicLights(this.three.scene, 0xffe4b8, 1.55, 0x7dd3fc, 0x1e1b4b, 0x38bdf8);
    this.three.camera.position.set(0, 11.5, 13.8);
    this.three.camera.lookAt(0, 0.3, 0);

    // Floating multi-tier hexagonal Dohyo platform with RTX 5090 Cycles titanium circuit deck texture
    this.platformGrp = new THREE.Group();
    const deckTex = this.three.loadTexture("tex_sumo_deck.jpg");
    const sideMat = new THREE.MeshStandardMaterial({ color: 0x263248, metalness: 0.72, roughness: 0.30 });
    const topMat = new THREE.MeshStandardMaterial({ map: deckTex, metalness: 0.42, roughness: 0.42 });
    const plat = new THREE.Mesh(new THREE.CylinderGeometry(7.6, 6.4, 1.1, 6), [sideMat, topMat, sideMat]);
    plat.position.y = -0.55;
    plat.receiveShadow = true;
    this.platformGrp.add(plat);

    // Glowing bottom anti-grav core + golden rim trim
    const rim = new THREE.Mesh(
      new THREE.TorusGeometry(7.65, 0.16, 12, 6),
      new THREE.MeshStandardMaterial({ color: 0x38bdf8, emissive: 0x0ea5e9, emissiveIntensity: 1.55, metalness: 0.5, roughness: 0.2 }),
    );
    rim.rotation.x = Math.PI / 2;
    rim.rotation.z = Math.PI / 6;
    rim.position.y = 0.04;
    this.platformGrp.add(rim);

    const underCore = new THREE.Mesh(
      new THREE.ConeGeometry(4.2, 2.6, 6),
      new THREE.MeshStandardMaterial({ color: 0x1e293b, emissive: 0x0284c7, emissiveIntensity: 0.9, metalness: 0.75, roughness: 0.3 }),
    );
    underCore.rotation.x = Math.PI;
    underCore.position.y = -2.3;
    this.platformGrp.add(underCore);
    this.three.scene.add(this.platformGrp);

    // Expanding 3D shockwave ring on mech slams
    this.shockwave = new THREE.Mesh(
      new THREE.RingGeometry(0.4, 0.85, 32),
      new THREE.MeshBasicMaterial({ color: 0xfef08a, side: THREE.DoubleSide, transparent: true, opacity: 0.0 }),
    );
    this.shockwave.rotation.x = -Math.PI / 2;
    this.shockwave.position.y = 0.12;
    this.three.scene.add(this.shockwave);

    // Soft twilight slate-mauve clouds & distant monoliths (never blown-out white)
    this.clouds = [];
    const cloudMat = new THREE.MeshStandardMaterial({ color: 0x3a496e, roughness: 0.95, metalness: 0.0, transparent: true, opacity: 0.52 });
    for (let i = 0; i < 16; i++) {
      const ang = (i / 16) * Math.PI * 2;
      const dist = 12 + (i % 3) * 4.5;
      const cl = new THREE.Mesh(new THREE.IcosahedronGeometry(2.2 + (i % 3) * 0.7, 2), cloudMat);
      cl.scale.set(1.8, 0.52, 1.3);
      cl.position.set(Math.cos(ang) * dist, -4.8 - (i % 3) * 1.1, Math.sin(ang) * dist);
      this.three.scene.add(cl);
      this.clouds.push(cl);
    }
    const pillarMat = new THREE.MeshStandardMaterial({ color: 0x3b4d71, metalness: 0.55, roughness: 0.42 });
    const capMat = new THREE.MeshStandardMaterial({ color: 0xfacc15, emissive: 0xd97706, emissiveIntensity: 1.5 });
    for (let i = 0; i < 6; i++) {
      const ang = (i / 6) * Math.PI * 2 + 0.3;
      const col = new THREE.Mesh(new THREE.CylinderGeometry(0.85, 0.55, 6.5, 6), pillarMat);
      col.position.set(Math.cos(ang) * 15.5, -3.5 + (i % 2) * 1.8, Math.sin(ang) * 15.5);
      const cap = new THREE.Mesh(new THREE.OctahedronGeometry(0.55, 0), capMat);
      cap.position.set(col.position.x, col.position.y + 4.1, col.position.z);
      this.three.scene.add(col, cap);
    }

    this.mechs = [];
    this.shadows = [];
    for (let i = 0; i < 2; i++) {
      const grp = new THREE.Group();
      const fb = new THREE.Mesh(
        new THREE.CapsuleGeometry(0.48, 0.75, 8, 12),
        new THREE.MeshStandardMaterial({ color: i === 0 ? CYAN : ROSE, metalness: 0.65, roughness: 0.25 }),
      );
      fb.position.y = 0.75;
      fb.castShadow = true;
      this.three.scene.add(grp);
      attachGlbOrFallback(this.three, grp, i === 0 ? "sumo_mech_p1" : "sumo_mech_p2", 1.25, fb);
      this.mechs.push(grp);

      const sh = makeContactShadow(0.95);
      this.three.scene.add(sh);
      this.shadows.push(sh);
    }
  }

  restart(): void {
    this.pos = [[-2.6, 0, 0], [2.6, 0, 0]];
    this.vel = [[0, 0, 0], [0, 0, 0]];
    this.dashCd = [0, 0];
    this.ringOuts = [0, 0];
    this.score = [0, 0];
    this.stepCount = 0;
    this.shockLife = 0;
    this.vfx.clear();
    this.sparks.clear(this.three.scene);
  }

  step(p0: PlayerInput, p1: PlayerInput): void {
    if (this.isDone()) return;
    const inputs = [p0, p1];
    const rr = this.ringR();
    const dashed = [false, false];

    for (let i = 0; i < 2; i++) {
      const rxy = Math.hypot(this.pos[i][0], this.pos[i][1]);
      const onPlat = rxy <= rr && this.pos[i][2] <= 0.08 && this.pos[i][2] >= -0.4;
      const len = Math.hypot(inputs[i].moveX, inputs[i].moveY);
      const ax = len > 0.15 ? (inputs[i].moveX / Math.max(1, len)) * 22 : 0;
      const ay = len > 0.15 ? (inputs[i].moveY / Math.max(1, len)) * 22 : 0;
      this.vel[i][0] = this.vel[i][0] * 0.90 + ax * DT;
      this.vel[i][1] = this.vel[i][1] * 0.90 + ay * DT;
      if ((inputs[i].dash || inputs[i].secondary) && onPlat) { this.vel[i][2] = 8.8; sfx.switchFlip(); }
      this.vel[i][2] += G3 * DT;

      this.dashCd[i] = Math.max(0, this.dashCd[i] - 1);
      if ((inputs[i].primary || inputs[i].primaryPressed) && this.dashCd[i] === 0) {
        dashed[i] = true;
        const foe = 1 - i;
        const dx = len > 0.15 ? inputs[i].moveX : this.pos[foe][0] - this.pos[i][0];
        const dy = len > 0.15 ? inputs[i].moveY : this.pos[foe][1] - this.pos[i][1];
        const d = Math.hypot(dx, dy) || 1;
        this.vel[i][0] += (dx / d) * 9.5;
        this.vel[i][1] += (dy / d) * 9.5;
        this.dashCd[i] = 22;
        sfx.laser();
        this.sparks.burst(this.three.scene, this.pos[i][0], this.pos[i][2] + 0.7, this.pos[i][1], i === 0 ? CYAN : ROSE, 10, 6);
      }

      this.pos[i][0] += this.vel[i][0] * DT;
      this.pos[i][1] += this.vel[i][1] * DT;
      this.pos[i][2] += this.vel[i][2] * DT;
      const r2 = Math.hypot(this.pos[i][0], this.pos[i][1]);
      if (r2 <= rr && this.pos[i][2] < 0 && this.pos[i][2] >= -0.6) {
        this.pos[i][2] = 0; this.vel[i][2] = Math.max(0, this.vel[i][2]);
      }
    }

    const dx = this.pos[1][0] - this.pos[0][0], dy = this.pos[1][1] - this.pos[0][1], dz = this.pos[1][2] - this.pos[0][2];
    const d3 = Math.hypot(dx, dy, dz) || 0.01;
    if (d3 < 1.35) {
      const nxy = Math.hypot(dx, dy) || 0.01;
      const nx = dx / nxy, ny = dy / nxy;
      this.vel[1][0] += nx * (dashed[0] ? 11.5 : 5.5);
      this.vel[1][1] += ny * (dashed[0] ? 11.5 : 5.5);
      this.vel[0][0] -= nx * (dashed[1] ? 11.5 : 5.5);
      this.vel[0][1] -= ny * (dashed[1] ? 11.5 : 5.5);
      this.vel[0][2] += 2.2; this.vel[1][2] += 2.2;
      this.pos[0][0] -= nx * 0.35; this.pos[0][1] -= ny * 0.35;
      this.pos[1][0] += nx * 0.35; this.pos[1][1] += ny * 0.35;
      this.rumble = [0.6, 0.6]; sfx.explosion();
      const mx = (this.pos[0][0] + this.pos[1][0]) * 0.5;
      const mz = (this.pos[0][1] + this.pos[1][1]) * 0.5;
      this.shockwave.position.set(mx, 0.14, mz);
      this.shockLife = 1.0;
      this.sparks.burst(this.three.scene, mx, 1.0, mz, GOLD, 18, 9);
      this.three.addShake(0.45);
    }

    for (let i = 0; i < 2; i++) {
      if (this.pos[i][2] < -2.4) {
        const win = 1 - i;
        this.ringOuts[win] += 1; this.score[win] += 30;
        this.pos[i] = [i === 0 ? -2.4 : 2.4, 0, 0.8];
        this.vel[i] = [0, 0, 0];
        this.rumble = [0.8, 0.8]; sfx.deliver(3);
        this.three.addShake(0.6);
        this.vfx.popup(this.boardWidth * 0.5, 110, win === 0 ? "⚡ RING OUT! +30" : "💥 RIVAL KO!", win === 0 ? CYAN : ROSE, 22);
      }
    }
    this.stepCount += 1;
  }

  aiInput(idx: 0 | 1): PlayerInput {
    const inp = emptyInput();
    const me = this.pos[idx], en = this.pos[1 - idx];
    const r = Math.hypot(me[0], me[1]);
    const nearEdge = r > this.ringR() * 0.72;
    const vx = nearEdge ? -me[0] : en[0] - me[0];
    const vy = nearEdge ? -me[1] : en[1] - me[1];
    const l = Math.hypot(vx, vy) || 1;
    inp.moveX = vx / l; inp.moveY = vy / l;
    if (!nearEdge && Math.hypot(en[0] - me[0], en[1] - me[1]) < 3.6 && this.dashCd[idx] === 0) {
      inp.primary = true; inp.primaryPressed = true;
    }
    return inp;
  }

  render(_alpha: number, dtSec: number, rctx: RenderContext): void {
    this.elapsed += dtSec;
    this.vfx.update(dtSec);
    this.sparks.update(this.three.scene, dtSec);
    const scale = this.ringR() / 7.6;
    this.platformGrp.scale.set(scale, 1, scale);

    for (let c = 0; c < this.clouds.length; c++) {
      this.clouds[c].position.y += Math.sin(this.elapsed * 0.7 + c) * 0.004;
    }
    if (this.shockLife > 0) {
      this.shockLife = Math.max(0, this.shockLife - dtSec * 2.8);
      const s = 1 + (1 - this.shockLife) * 4.5;
      this.shockwave.scale.setScalar(s);
      (this.shockwave.material as THREE.MeshBasicMaterial).opacity = this.shockLife * 0.85;
    }

    for (let i = 0; i < 2; i++) {
      const m = this.mechs[i];
      m.position.set(this.pos[i][0], this.pos[i][2], this.pos[i][1]);
      const spd = Math.hypot(this.vel[i][0], this.vel[i][1]);
      if (spd > 0.4) m.rotation.y = Math.atan2(this.vel[i][0], this.vel[i][1]);
      m.rotation.x = Math.min(0.24, spd * 0.025);

      const onRing = Math.hypot(this.pos[i][0], this.pos[i][1]) <= this.ringR();
      this.shadows[i].visible = onRing && this.pos[i][2] >= -0.2;
      this.shadows[i].position.set(this.pos[i][0], 0.04, this.pos[i][1]);
      this.shadows[i].scale.setScalar(Math.max(0.45, 1 - this.pos[i][2] * 0.14));

      const [sx, sy] = projectToScreen(new THREE.Vector3(this.pos[i][0], this.pos[i][2] + 2.15, this.pos[i][1]), this.three.camera, this.boardWidth, this.boardHeight);
      this.badges[i].setStyle(who(i as 0 | 1, rctx.mode, true, rctx.lang), i === 0 ? CYAN : ROSE, 0xf8fafc);
      this.badges[i].view.position.set(sx, sy);
    }
  }

  hud(lang: Lang): GameHud {
    const zh = lang === "zh";
    const done = this.isDone();
    const win = this.score[0] > this.score[1];
    return {
      m1Label: zh ? "1P 击落 (得分)" : "1P KOs",
      m1Value: `${this.ringOuts[0]} (${this.score[0]})`,
      m1Color: "cyan",
      m2Label: zh ? "对手击落" : "RIVAL KOs",
      m2Value: `${this.ringOuts[1]} (${this.score[1]})`,
      m2Color: "rose",
      m3Label: zh ? "擂台半径" : "RING RADIUS",
      m3Value: `${this.ringR().toFixed(1)}m`,
      m3Color: "gold",
      secondsLeft: Math.max(0, Math.ceil(((this.maxSteps - this.stepCount) * this.stepMs) / 1000)),
      statusTag: zh ? "Three.js 真 3D · 缩圈机甲相扑" : "Three.js 3D · Shrinking Sky Ring",
      done,
      rank: !done ? "" : win ? "WIN" : this.score[0] === this.score[1] ? "TIE" : "GG",
      verdictText: win ? (zh ? "云端相扑横纲！" : "Sky Sumo Champion!") : (zh ? "红方机甲赢得擂台" : "Rival mech won."),
      finalLeftLabel: zh ? "你的得分" : "Your Score",
      finalLeftValue: `${this.score[0]}`,
      finalRightLabel: zh ? "对手得分" : "Rival Score",
      finalRightValue: `${this.score[1]}`,
      baselineScore: this.score[0] - this.score[1],
    };
  }

  isDone(): boolean { return this.stepCount >= this.maxSteps || Math.max(this.ringOuts[0], this.ringOuts[1]) >= 5; }
  consumeRumble(): [number, number] { const r = this.rumble; this.rumble = [0, 0]; return r; }
  setVisible(v: boolean): void { this.root.visible = v; if (v) this.build3D(); }
  destroy(): void { this.vfx.clear(); this.three.clearScene(); this.root.removeChildren(); }
}

// ============================================================================
// 2. robo_soccer_3d (1v1 PvP Floodlit Cyber-Stadium Rocket-Car Soccer)
// ============================================================================
class RoboSoccer3DGame implements ArcadeGameModule {
  id = "robo_soccer_3d";
  family = "three3d" as const;
  dimension = "3D" as const;
  isPvp = true;
  stepMs = 40;
  boardWidth = 960;
  boardHeight = 540;

  titleZh = "火箭车足球 3D · Three.js 球场";
  titleEn = "Robo Soccer 3D · Rocket League";
  descZh = "Three.js 3D 霓虹灯光球场 + Blender 火箭战车！喷氮气加速、凌空暴扣发光能量球轰穿红方球门！";
  descEn = "True-3D Floodlit Cyber Stadium! Nitro boost and jump-volley the glowing energy sphere with Blender rocket battle-cars!";
  missionZh = "玩法：WASD 驾驶蓝色火箭车，按住【空格/左键】氮气加速，按【Shift/右键】凌空跃起头球暴射！把发光3D能量球撞进右侧红色球门(+30)！";
  missionEn = "Drive Blue Rocket Car with WASD, hold [Space/Click] for Nitro Boost, press [Shift/R-Click] to jump-volley the 3D Energy Sphere into the Right Goal!";
  controlsZh = '<span><kbd>WASD</kbd>/<kbd>🎮左摇杆</kbd> 驾驶</span><span><kbd>Space</kbd>/<kbd>左键</kbd>/<kbd>🎮RT</kbd> 氮气加速</span><span><kbd>Shift</kbd>/<kbd>右键</kbd>/<kbd>🎮A</kbd> 凌空跳跃</span>';
  controlsEn = '<span><kbd>WASD</kbd>/<kbd>🎮L-Stick</kbd> Drive</span><span><kbd>Space</kbd>/<kbd>Click</kbd> Boost</span><span><kbd>Shift</kbd>/<kbd>R-Click</kbd> Jump</span>';

  private root!: Container;
  private three!: ThreeHost;
  private vfx = new VfxManager();
  private sparks = new SparkSystem3D();
  private badges: CalloutBadge[] = [];
  private cars: THREE.Group[] = [];
  private ballGrp!: THREE.Group;
  private ballShadow!: THREE.Mesh;

  private pos = [[-6.5, 0, 0], [6.5, 0, 0]];
  private vel = [[0, 0, 0], [0, 0, 0]];
  private boost = [100, 100];
  private bPos = [0, 0, 1.2];
  private bVel = [0, 0, 0];
  private goals = [0, 0];
  private stepCount = 0;
  private maxSteps = 1200;
  private rumble: [number, number] = [0, 0];

  init(ctx: GameInitContext): void {
    this.root = ctx.root;
    this.three = ctx.three!;
    this.root.addChild(this.vfx.container);
    this.badges = [
      new CalloutBadge("1P 蓝战车", CYAN, 0xecfeff, 11, true),
      new CalloutBadge("AI 红战车", ROSE, 0xffe4e6, 11, true),
    ];
    for (const b of this.badges) this.root.addChild(b.view);
    this.build3D();
    this.restart();
  }

  private build3D(): void {
    this.three.clearScene();
    this.three.setSkyPreset("stadium");
    this.three.setBloom(0.30, 1.08);
    addCinematicLights(this.three.scene, 0xf8fafc, 1.55, 0x7dd3fc, 0x0f2922, 0xfb7185);
    this.three.camera.position.set(0, 14.8, 16.2);
    this.three.camera.lookAt(0, 0.4, 0);

    // Mowed Cycles PBR stadium turf floor
    const turfTex = this.three.loadTexture("tex_soccer_turf.jpg");
    const pitch = new THREE.Mesh(
      new THREE.BoxGeometry(22.4, 0.6, 14.4),
      [
        new THREE.MeshStandardMaterial({ color: 0x1e293b, metalness: 0.7, roughness: 0.3 }),
        new THREE.MeshStandardMaterial({ color: 0x1e293b, metalness: 0.7, roughness: 0.3 }),
        new THREE.MeshStandardMaterial({ map: turfTex, roughness: 0.72, metalness: 0.08 }),
        new THREE.MeshStandardMaterial({ color: 0x0f172a }),
        new THREE.MeshStandardMaterial({ color: 0x1e293b, metalness: 0.7, roughness: 0.3 }),
        new THREE.MeshStandardMaterial({ color: 0x1e293b, metalness: 0.7, roughness: 0.3 }),
      ],
    );
    pitch.position.y = -0.3;
    pitch.receiveShadow = true;
    this.three.scene.add(pitch);

    // Translucent neon arena side glass barriers + corner floodlight towers
    const glassMat = new THREE.MeshPhysicalMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.16, roughness: 0.1, metalness: 0.2 });
    const railMat = new THREE.MeshStandardMaterial({ color: 0x38bdf8, emissive: 0x0ea5e9, emissiveIntensity: 1.6 });
    for (const sz of [-7.1, 7.1]) {
      const wall = new THREE.Mesh(new THREE.BoxGeometry(22.2, 1.3, 0.12), glassMat);
      wall.position.set(0, 0.65, sz);
      const rail = new THREE.Mesh(new THREE.BoxGeometry(22.2, 0.12, 0.16), railMat);
      rail.position.set(0, 1.3, sz);
      this.three.scene.add(wall, rail);
    }
    const towerMat = new THREE.MeshStandardMaterial({ color: 0x334155, metalness: 0.85, roughness: 0.25 });
    const lampMat = new THREE.MeshStandardMaterial({ color: 0xffffff, emissive: 0xe0f2fe, emissiveIntensity: 2.8 });
    for (const sx of [-11.6, 11.6]) {
      for (const sz of [-7.6, 7.6]) {
        const pole = new THREE.Mesh(new THREE.CylinderGeometry(0.18, 0.28, 7.5, 8), towerMat);
        pole.position.set(sx, 3.75, sz);
        const lamp = new THREE.Mesh(new THREE.BoxGeometry(1.1, 0.5, 0.6), lampMat);
        lamp.position.set(sx * 0.96, 7.5, sz * 0.96);
        lamp.lookAt(0, 0, 0);
        this.three.scene.add(pole, lamp);
      }
    }

    const makeGoal = (x: number, col: number) => {
      const m = new THREE.MeshStandardMaterial({ color: col, emissive: col, emissiveIntensity: 2.0, metalness: 0.5, roughness: 0.2 });
      const top = new THREE.Mesh(new THREE.BoxGeometry(0.45, 0.28, 5.5), m);
      top.position.set(x, 3.6, 0);
      const p1 = new THREE.Mesh(new THREE.BoxGeometry(0.45, 3.6, 0.28), m);
      p1.position.set(x, 1.8, -2.6);
      const p2 = p1.clone(); p2.position.z = 2.6;
      const net = new THREE.Mesh(
        new THREE.BoxGeometry(1.4, 3.5, 5.2),
        new THREE.MeshBasicMaterial({ color: col, wireframe: true, transparent: true, opacity: 0.35 }),
      );
      net.position.set(x + Math.sign(x) * 0.7, 1.75, 0);
      this.three.scene.add(top, p1, p2, net);
    };
    makeGoal(-11.1, CYAN);
    makeGoal(11.1, ROSE);

    this.cars = [];
    for (let i = 0; i < 2; i++) {
      const grp = new THREE.Group();
      const fb = new THREE.Mesh(
        new THREE.BoxGeometry(1.5, 0.55, 0.9),
        new THREE.MeshStandardMaterial({ color: i === 0 ? CYAN : ROSE, metalness: 0.72, roughness: 0.2 }),
      );
      fb.position.y = 0.35; fb.castShadow = true;
      this.three.scene.add(grp);
      attachGlbOrFallback(this.three, grp, i === 0 ? "rocket_car_p1" : "rocket_car_p2", 1.18, fb);
      this.cars.push(grp);
    }

    this.ballGrp = new THREE.Group();
    const bFb = new THREE.Mesh(
      new THREE.IcosahedronGeometry(0.85, 2),
      new THREE.MeshStandardMaterial({ color: 0xfef08a, emissive: 0xf59e0b, emissiveIntensity: 1.2, metalness: 0.5, roughness: 0.2 }),
    );
    bFb.castShadow = true;
    this.three.scene.add(this.ballGrp);
    attachGlbOrFallback(this.three, this.ballGrp, "energy_sphere", 1.05, bFb);
    this.ballShadow = makeContactShadow(0.9);
    this.three.scene.add(this.ballShadow);
  }

  restart(): void {
    this.pos = [[-6.5, 0, 0], [6.5, 0, 0]];
    this.vel = [[0, 0, 0], [0, 0, 0]];
    this.boost = [100, 100];
    this.bPos = [0, 0, 1.2];
    this.bVel = [0, 0, 0];
    this.goals = [0, 0];
    this.stepCount = 0;
    this.vfx.clear();
    this.sparks.clear(this.three.scene);
  }

  step(p0: PlayerInput, p1: PlayerInput): void {
    if (this.isDone()) return;
    const inputs = [p0, p1];
    const bst = [false, false];
    for (let i = 0; i < 2; i++) {
      bst[i] = inputs[i].primary && this.boost[i] > 5;
      const len = Math.hypot(inputs[i].moveX, inputs[i].moveY);
      const acc = bst[i] ? 42 : 25;
      this.vel[i][0] = this.vel[i][0] * 0.9 + (len > 0.15 ? (inputs[i].moveX / Math.max(1, len)) * acc * DT : 0);
      this.vel[i][1] = this.vel[i][1] * 0.9 + (len > 0.15 ? (inputs[i].moveY / Math.max(1, len)) * acc * DT : 0);
      if ((inputs[i].dash || inputs[i].secondary) && this.pos[i][2] <= 0.05) { this.vel[i][2] = 8.5; sfx.switchFlip(); }
      this.vel[i][2] += G3 * DT;
      this.boost[i] = bst[i] ? Math.max(0, this.boost[i] - 2.2) : Math.min(100, this.boost[i] + 0.9);
      this.pos[i][0] = Math.max(-10.2, Math.min(10.2, this.pos[i][0] + this.vel[i][0] * DT));
      this.pos[i][1] = Math.max(-6.2, Math.min(6.2, this.pos[i][1] + this.vel[i][1] * DT));
      this.pos[i][2] = Math.max(0, this.pos[i][2] + this.vel[i][2] * DT);
      if (this.pos[i][2] <= 0) this.vel[i][2] = Math.max(0, this.vel[i][2]);
      if (bst[i] && this.stepCount % 2 === 0) {
        this.sparks.burst(this.three.scene, this.pos[i][0], this.pos[i][2] + 0.4, this.pos[i][1], i === 0 ? CYAN : 0xf97316, 2, 3);
      }
    }

    this.bVel[0] *= 0.992; this.bVel[1] *= 0.992; this.bVel[2] = this.bVel[2] * 0.992 + G3 * 0.65 * DT;
    this.bPos[0] += this.bVel[0] * DT; this.bPos[1] += this.bVel[1] * DT; this.bPos[2] += this.bVel[2] * DT;
    if (this.bPos[2] < 0.85) { this.bPos[2] = 0.85; this.bVel[2] = Math.abs(this.bVel[2]) * 0.72; }
    if (Math.abs(this.bPos[1]) > 6.15) { this.bPos[1] = Math.sign(this.bPos[1]) * 6.15; this.bVel[1] *= -0.85; }

    for (let i = 0; i < 2; i++) {
      const dx = this.bPos[0] - this.pos[i][0], dy = this.bPos[1] - this.pos[i][1], dz = this.bPos[2] - (this.pos[i][2] + 0.55);
      const d = Math.hypot(dx, dy, dz) || 0.01;
      if (d < 1.65) {
        const kick = bst[i] ? 13 : 8.8;
        this.bVel[0] = (dx / d) * kick + this.vel[i][0] * 0.65;
        this.bVel[1] = (dy / d) * kick + this.vel[i][1] * 0.65;
        this.bVel[2] = (dz / d) * kick + 2.6;
        this.rumble[i] = 0.4; sfx.switchFlip();
        this.sparks.burst(this.three.scene, this.bPos[0], this.bPos[2], this.bPos[1], GOLD, 10, 7);
      }
    }

    const inMouth = Math.abs(this.bPos[1]) < 2.6 && this.bPos[2] < 3.6;
    if (this.bPos[0] > 10.15 && inMouth) {
      this.goals[0] += 1;
      this.sparks.burst(this.three.scene, 10.5, 1.8, 0, CYAN, 28, 12);
      this.three.addShake(0.65);
      this.vfx.popup(this.boardWidth * 0.5, 110, "⚽ GOAL! 蓝队破门!", CYAN, 24);
      this.resetKickoff(); this.rumble = [0.8, 0.8]; sfx.deliver(3);
    } else if (this.bPos[0] < -10.15 && inMouth) {
      this.goals[1] += 1;
      this.sparks.burst(this.three.scene, -10.5, 1.8, 0, ROSE, 28, 12);
      this.three.addShake(0.65);
      this.vfx.popup(this.boardWidth * 0.5, 110, "⚽ RED GOAL!", ROSE, 24);
      this.resetKickoff(); this.rumble = [0.8, 0.8]; sfx.explosion();
    } else if (Math.abs(this.bPos[0]) > 10.15) {
      this.bPos[0] = Math.sign(this.bPos[0]) * 10.15; this.bVel[0] *= -0.85;
    }
    this.stepCount += 1;
  }

  private resetKickoff(): void {
    this.bPos = [0, 0, 1.4]; this.bVel = [0, 0, 0];
    this.pos = [[-6.5, 0, 0], [6.5, 0, 0]]; this.vel = [[0, 0, 0], [0, 0, 0]];
  }

  aiInput(idx: 0 | 1): PlayerInput {
    const inp = emptyInput();
    const me = this.pos[idx], bp = this.bPos;
    const gx = idx === 0 ? 11 : -11;
    const tx = gx - bp[0], ty = -bp[1], tl = Math.hypot(tx, ty) || 1;
    const behindX = bp[0] - (tx / tl) * 1.8, behindY = bp[1] - (ty / tl) * 1.8;
    const dx = bp[0] - me[0], dy = bp[1] - me[1], d = Math.hypot(dx, dy) || 1;
    const align = (dx / d) * (tx / tl) + (dy / d) * (ty / tl);
    const tgtX = align > 0.72 && d < 4.5 ? bp[0] + (tx / tl) * 1.2 : behindX;
    const tgtY = align > 0.72 && d < 4.5 ? bp[1] + (ty / tl) * 1.2 : behindY;
    const mx = tgtX - me[0], my = tgtY - me[1], ml = Math.hypot(mx, my) || 1;
    inp.moveX = mx / ml; inp.moveY = my / ml;
    inp.primary = align > 0.72 && this.boost[idx] > 12;
    inp.dash = align > 0.72 && bp[2] > 1.6 && d < 2.2;
    return inp;
  }

  render(_alpha: number, dtSec: number, rctx: RenderContext): void {
    this.vfx.update(dtSec);
    this.sparks.update(this.three.scene, dtSec);
    this.ballGrp.position.set(this.bPos[0], this.bPos[2], this.bPos[1]);
    this.ballGrp.rotation.x += this.bVel[1] * dtSec * 0.5;
    this.ballGrp.rotation.z -= this.bVel[0] * dtSec * 0.5;
    this.ballShadow.position.set(this.bPos[0], 0.04, this.bPos[1]);
    this.ballShadow.scale.setScalar(Math.max(0.4, 1.15 - this.bPos[2] * 0.1));

    for (let i = 0; i < 2; i++) {
      this.cars[i].position.set(this.pos[i][0], this.pos[i][2], this.pos[i][1]);
      if (Math.hypot(this.vel[i][0], this.vel[i][1]) > 0.5) {
        this.cars[i].rotation.y = Math.atan2(-this.vel[i][1], this.vel[i][0]);
      }
      const [sx, sy] = projectToScreen(new THREE.Vector3(this.pos[i][0], this.pos[i][2] + 1.65, this.pos[i][1]), this.three.camera, this.boardWidth, this.boardHeight);
      this.badges[i].setStyle(who(i as 0 | 1, rctx.mode, true, rctx.lang), i === 0 ? CYAN : ROSE, 0xf8fafc);
      this.badges[i].view.position.set(sx, sy);
    }
  }

  hud(lang: Lang): GameHud {
    const zh = lang === "zh";
    const done = this.isDone();
    const win = this.goals[0] > this.goals[1];
    return {
      m1Label: zh ? "蓝队进球" : "BLUE GOALS",
      m1Value: `${this.goals[0]}`,
      m1Color: "cyan",
      m2Label: zh ? "红队进球" : "RED GOALS",
      m2Value: `${this.goals[1]}`,
      m2Color: "rose",
      m3Label: zh ? "1P 氮气槽" : "1P NITRO",
      m3Value: `${Math.round(this.boost[0])}%`,
      m3Color: "gold",
      secondsLeft: Math.max(0, Math.ceil(((this.maxSteps - this.stepCount) * this.stepMs) / 1000)),
      statusTag: zh ? "Three.js 真 3D · 火箭车足球" : "Three.js 3D Rocket Soccer",
      done,
      rank: !done ? "" : win ? "WIN" : this.goals[0] === this.goals[1] ? "TIE" : "GG",
      verdictText: win ? (zh ? "3D 绿茵之王！" : "Rocket Soccer Champion!") : (zh ? "红队赢得本场比赛" : "Red team won."),
      finalLeftLabel: zh ? "你的进球" : "Your Goals",
      finalLeftValue: `${this.goals[0]}`,
      finalRightLabel: zh ? "对手进球" : "Rival Goals",
      finalRightValue: `${this.goals[1]}`,
      baselineScore: (this.goals[0] - this.goals[1]) * 30,
    };
  }

  isDone(): boolean { return this.stepCount >= this.maxSteps || Math.max(this.goals[0], this.goals[1]) >= 5; }
  consumeRumble(): [number, number] { const r = this.rumble; this.rumble = [0, 0]; return r; }
  setVisible(v: boolean): void { this.root.visible = v; if (v) this.build3D(); }
  destroy(): void { this.vfx.clear(); this.three.clearScene(); this.root.removeChildren(); }
}

// ============================================================================
// 3. hover_rescue_3d (Co-op Sunset Canyon Twin-Drone Reactor Lift)
// ============================================================================
class HoverRescue3DGame implements ArcadeGameModule {
  id = "hover_rescue_3d";
  family = "three3d" as const;
  dimension = "3D" as const;
  isPvp = false;
  stepMs = 40;
  boardWidth = 960;
  boardHeight = 540;

  titleZh = "悬浮吊运 3D · 双机越峡谷";
  titleEn = "Hover Rescue 3D · Twin Drone Lift";
  descZh = "Three.js 真 3D 落日红岩峡谷双机协作吊运！同步爬升并开启 3D 磁力光束，把发光反应堆吊越绝壁！";
  descEn = "True-3D Sunset Canyon Co-op! Sync altitude and lock twin 3D winch beams to lift glowing reactor pods over the cliff!";
  missionZh = "玩法：WASD水平飞行，【Shift/Q】上升、【E/右键】下降，靠近橙色反应堆按住【空格/左键】挂钩！必须双机同时挂钩才能吊越中央高墙送至右侧绿色停机坪(+45)！";
  missionEn = "WASD fly XY, [Shift/Q] rise, [R-Click] descend, hold [Space/Click] near the glowing Reactor Core to tether! Both drones lift it over the wall onto the green pad (+45)!";
  controlsZh = '<span><kbd>WASD</kbd>/<kbd>🎮左摇杆</kbd> 水平飞</span><span><kbd>Shift</kbd>/<kbd>Q</kbd> 爬升</span><span><kbd>右键</kbd> 下降</span><span><kbd>Space</kbd>/<kbd>左键</kbd>/<kbd>🎮A</kbd> 磁力绞盘</span>';
  controlsEn = '<span><kbd>WASD</kbd> Fly XY</span><span><kbd>Shift</kbd>/<kbd>Q</kbd> Rise</span><span><kbd>R-Click</kbd> Descend</span><span><kbd>Space</kbd>/<kbd>Click</kbd> Winch Beam</span>';

  private root!: Container;
  private three!: ThreeHost;
  private gfx = new Graphics();
  private vfx = new VfxManager();
  private sparks = new SparkSystem3D();
  private badges: CalloutBadge[] = [];
  private drones: THREE.Group[] = [];
  private beams: THREE.Mesh[] = [];
  private podGrp!: THREE.Group;

  private pos = [[2.2, 3.2, 3.2], [3.4, 6.8, 3.2]];
  private podPos = [2.8, 5, 0.8];
  private podVel = [0, 0, 0];
  private tethered = [false, false];
  private deliveries = 0;
  private score = 0;
  private stepCount = 0;
  private maxSteps = 1200;
  private rumble: [number, number] = [0, 0];

  init(ctx: GameInitContext): void {
    this.root = ctx.root;
    this.three = ctx.three!;
    this.root.addChild(this.gfx, this.vfx.container);
    this.badges = [
      new CalloutBadge("1P 吊机A", CYAN, 0xecfeff, 11, true),
      new CalloutBadge("AI 吊机B", EMERALD, 0xd1fae5, 11, true),
      new CalloutBadge("🟢 右侧停机坪", GOLD, 0xfef9c3, 10.5, false),
    ];
    for (const b of this.badges) this.root.addChild(b.view);
    this.build3D();
    this.restart();
  }

  private build3D(): void {
    this.three.clearScene();
    this.three.setSkyPreset("canyon");
    this.three.setBloom(0.28, 1.08);
    addCinematicLights(this.three.scene, 0xffd7a8, 1.60, 0xfde68a, 0x451a03, 0x38bdf8);
    this.three.camera.position.set(8, 12.2, 16.4);
    this.three.camera.lookAt(8, 2.2, 5);

    const floorTex = this.three.loadTexture("tex_canyon_deck.jpg");
    const floor = new THREE.Mesh(
      new THREE.BoxGeometry(18.5, 0.6, 12.5),
      new THREE.MeshStandardMaterial({ map: floorTex, roughness: 0.78, metalness: 0.15 }),
    );
    floor.position.set(8, -0.3, 5); floor.receiveShadow = true;
    this.three.scene.add(floor);

    // Sculpted layered sandstone canyon wall + caution beacon strip
    const wallMat = new THREE.MeshStandardMaterial({ color: 0x9a3412, roughness: 0.82, metalness: 0.08 });
    const wall = new THREE.Mesh(new THREE.BoxGeometry(1.7, 3.4, 10.2), wallMat);
    wall.position.set(8, 1.7, 5); wall.castShadow = true; wall.receiveShadow = true;
    const wallCap = new THREE.Mesh(
      new THREE.BoxGeometry(1.85, 0.24, 10.3),
      new THREE.MeshStandardMaterial({ color: 0xf59e0b, emissive: 0xd97706, emissiveIntensity: 0.9 }),
    );
    wallCap.position.set(8, 3.42, 5);
    this.three.scene.add(wall, wallCap);

    // Distant desert mesa silhouettes
    for (const [mx, mz, h] of [[-4, -5, 7], [19, -4, 8.5], [8, -8, 6.5], [1, -7, 5.5]] as const) {
      const mesa = new THREE.Mesh(new THREE.CylinderGeometry(1.6, 3.2, h, 7), wallMat);
      mesa.position.set(mx, h * 0.5 - 0.5, mz);
      this.three.scene.add(mesa);
    }

    // Glowing emerald landing pad
    const pad = new THREE.Mesh(
      new THREE.CylinderGeometry(1.85, 2.1, 0.26, 24),
      new THREE.MeshStandardMaterial({ color: 0x1e293b, metalness: 0.75, roughness: 0.3 }),
    );
    pad.position.set(13.2, 0.13, 5);
    const padRing = new THREE.Mesh(
      new THREE.TorusGeometry(1.72, 0.10, 10, 32),
      new THREE.MeshStandardMaterial({ color: EMERALD, emissive: EMERALD, emissiveIntensity: 2.2 }),
    );
    padRing.rotation.x = Math.PI / 2;
    padRing.position.set(13.2, 0.28, 5);
    this.three.scene.add(pad, padRing);

    this.drones = [];
    this.beams = [];
    for (let i = 0; i < 2; i++) {
      const grp = new THREE.Group();
      const fb = new THREE.Mesh(new THREE.BoxGeometry(1.0, 0.3, 1.0), new THREE.MeshStandardMaterial({ color: i === 0 ? CYAN : EMERALD }));
      this.three.scene.add(grp);
      attachGlbOrFallback(this.three, grp, "rescue_drone", 1.2, fb);
      this.drones.push(grp);

      const beam = new THREE.Mesh(
        new THREE.CylinderGeometry(0.06, 0.06, 1, 10),
        new THREE.MeshBasicMaterial({ color: i === 0 ? CYAN : EMERALD, transparent: true, opacity: 0.85 }),
      );
      beam.visible = false;
      this.three.scene.add(beam);
      this.beams.push(beam);
    }

    this.podGrp = new THREE.Group();
    const pFb = new THREE.Mesh(new THREE.CylinderGeometry(0.5, 0.5, 0.9, 12), new THREE.MeshStandardMaterial({ color: GOLD, emissive: 0xd97706, emissiveIntensity: 1.4 }));
    this.three.scene.add(this.podGrp);
    attachGlbOrFallback(this.three, this.podGrp, "reactor_core", 1.2, pFb);
  }

  restart(): void {
    this.pos = [[2.2, 3.2, 3.2], [3.4, 6.8, 3.2]];
    this.podPos = [2.8, 5, 0.8];
    this.podVel = [0, 0, 0];
    this.tethered = [false, false];
    this.deliveries = 0;
    this.score = 0;
    this.stepCount = 0;
    this.vfx.clear();
    this.sparks.clear(this.three.scene);
  }

  step(p0: PlayerInput, p1: PlayerInput): void {
    if (this.isDone()) return;
    const inputs = [p0, p1];
    for (let i = 0; i < 2; i++) {
      const vz = (inputs[i].dash || inputs[i].skill) ? 4.8 : inputs[i].secondary ? -4.8 : 0;
      this.pos[i][0] = Math.max(0.8, Math.min(15.2, this.pos[i][0] + inputs[i].moveX * 5.2 * DT));
      this.pos[i][1] = Math.max(0.8, Math.min(9.2, this.pos[i][1] + inputs[i].moveY * 5.2 * DT));
      this.pos[i][2] = Math.max(1.0, Math.min(7.4, this.pos[i][2] + vz * DT));
      const d = Math.hypot(this.pos[i][0] - this.podPos[0], this.pos[i][1] - this.podPos[1], this.pos[i][2] - this.podPos[2]);
      this.tethered[i] = inputs[i].primary && d < 4.6;
    }
    const nT = (this.tethered[0] ? 1 : 0) + (this.tethered[1] ? 1 : 0);
    let pull = [0, 0, 0];
    if (nT > 0) {
      const mx = ((this.tethered[0] ? this.pos[0][0] : 0) + (this.tethered[1] ? this.pos[1][0] : 0)) / nT;
      const my = ((this.tethered[0] ? this.pos[0][1] : 0) + (this.tethered[1] ? this.pos[1][1] : 0)) / nT;
      const mz = ((this.tethered[0] ? this.pos[0][2] : 0) + (this.tethered[1] ? this.pos[1][2] : 0)) / nT - 1.5;
      const k = nT >= 2 ? 5.5 : 1.6;
      pull = [(mx - this.podPos[0]) * k, (my - this.podPos[1]) * k, (mz - this.podPos[2]) * k];
    }
    const ox = this.podPos[0];
    this.podVel[0] = this.podVel[0] * 0.85 + pull[0] * DT;
    this.podVel[1] = this.podVel[1] * 0.85 + pull[1] * DT;
    this.podVel[2] = this.podVel[2] * 0.85 + (pull[2] - 5.5) * DT;
    this.podPos[0] = Math.max(0.8, Math.min(15.2, this.podPos[0] + this.podVel[0] * DT));
    this.podPos[1] = Math.max(0.8, Math.min(9.2, this.podPos[1] + this.podVel[1] * DT));
    this.podPos[2] = Math.max(0.8, Math.min(7.0, this.podPos[2] + this.podVel[2] * DT));
    if (this.podPos[0] > 7.2 && this.podPos[0] < 8.8 && this.podPos[2] < 3.4) this.podPos[0] = ox;
    if (this.podPos[2] <= 0.81) this.podVel[2] = Math.max(0, this.podVel[2]);

    if (Math.hypot(this.podPos[0] - 13.2, this.podPos[1] - 5) < 1.8 && this.podPos[2] < 2.2) {
      this.deliveries += 1; this.score += 45; this.rumble = [0.7, 0.7]; sfx.deliver(3);
      this.sparks.burst(this.three.scene, 13.2, 1.2, 5, EMERALD, 24, 10);
      this.three.addShake(0.45);
      this.vfx.popup(this.boardWidth * 0.5, 110, "+45 反应堆安全空投!", EMERALD, 20);
      this.podPos = [2.8, 3.5 + Math.random() * 3.0, 0.8]; this.podVel = [0, 0, 0];
    }
    this.stepCount += 1;
  }

  aiInput(idx: 0 | 1): PlayerInput {
    const inp = emptyInput();
    const me = this.pos[idx], pod = this.podPos;
    const both = this.tethered[0] && this.tethered[1];
    const yOff = idx === 0 ? -1.0 : 1.0;
    const overWall = pod[0] < 9.5 && pod[2] < 4.2;
    const nearPad = Math.abs(pod[0] - 13.2) < 1.6;
    const dx = (both ? (overWall ? pod[0] + 0.5 : 13.2) : pod[0]) - me[0];
    const dy = (both ? 5 + yOff : pod[1] + yOff) - me[1];
    const dz = (both ? (nearPad ? 2.2 : 6.2) : pod[2] + 1.5) - me[2];
    if (Math.abs(dx) > 0.25) inp.moveX = Math.sign(dx);
    if (Math.abs(dy) > 0.25) inp.moveY = Math.sign(dy);
    if (dz > 0.3) inp.dash = true;
    else if (dz < -0.3) inp.secondary = true;
    inp.primary = Math.hypot(me[0] - pod[0], me[1] - pod[1], me[2] - pod[2]) < 4.2;
    return inp;
  }

  render(_alpha: number, dtSec: number, rctx: RenderContext): void {
    this.vfx.update(dtSec);
    this.sparks.update(this.three.scene, dtSec);
    this.gfx.clear();
    const podV = new THREE.Vector3(this.podPos[0], this.podPos[2] + 0.55, this.podPos[1]);
    this.podGrp.position.set(this.podPos[0], this.podPos[2] - 0.3, this.podPos[1]);
    this.podGrp.rotation.y += dtSec * 1.1;

    const up = new THREE.Vector3(0, 1, 0);
    for (let i = 0; i < 2; i++) {
      const drV = new THREE.Vector3(this.pos[i][0], this.pos[i][2], this.pos[i][1]);
      this.drones[i].position.copy(drV);
      this.drones[i].rotation.y += dtSec * 3.2;

      const beam = this.beams[i];
      beam.visible = this.tethered[i];
      if (this.tethered[i]) {
        const diff = podV.clone().sub(drV);
        const len = diff.length();
        beam.position.copy(drV).addScaledVector(diff, 0.5);
        beam.scale.set(1, len, 1);
        beam.quaternion.setFromUnitVectors(up, diff.normalize());
      }

      const [sx, sy] = projectToScreen(new THREE.Vector3(this.pos[i][0], this.pos[i][2] + 0.9, this.pos[i][1]), this.three.camera, this.boardWidth, this.boardHeight);
      this.badges[i].setStyle(`${who(i as 0 | 1, rctx.mode, false, rctx.lang)} Z=${this.pos[i][2].toFixed(1)}`, i === 0 ? CYAN : EMERALD, 0xf8fafc);
      this.badges[i].view.position.set(sx, sy - 20);
    }
    const [padX, padY] = projectToScreen(new THREE.Vector3(13.2, 1.5, 5), this.three.camera, this.boardWidth, this.boardHeight);
    this.badges[2].view.position.set(padX, padY);
  }

  hud(lang: Lang): GameHud {
    const zh = lang === "zh";
    const done = this.isDone();
    return {
      m1Label: zh ? "吊运得分" : "RESCUE SCORE",
      m1Value: `${this.score}`,
      m1Color: "gold",
      m2Label: zh ? "交付核心" : "DELIVERED",
      m2Value: `${this.deliveries}`,
      m2Color: "emerald",
      m3Label: zh ? "双机挂钩" : "WINCH LOCK",
      m3Value: `${(this.tethered[0] ? 1 : 0) + (this.tethered[1] ? 1 : 0)}/2`,
      m3Color: "cyan",
      secondsLeft: Math.max(0, Math.ceil(((this.maxSteps - this.stepCount) * this.stepMs) / 1000)),
      statusTag: zh ? "双机挂钩同步拉升越过峡谷墙！" : "Dual Winch → Lift Over Wall!",
      done,
      rank: this.deliveries >= 4 ? "S" : this.deliveries >= 2 ? "A" : this.deliveries >= 1 ? "B" : "C",
      verdictText: zh ? `成功空投 ${this.deliveries} 枚反应堆核心！` : `Air-lifted ${this.deliveries} reactor cores!`,
      finalLeftLabel: zh ? "总得分" : "Score",
      finalLeftValue: `${this.score}`,
      finalRightLabel: zh ? "交付数" : "Deliveries",
      finalRightValue: `${this.deliveries}`,
      baselineScore: this.score,
    };
  }

  isDone(): boolean { return this.stepCount >= this.maxSteps; }
  consumeRumble(): [number, number] { const r = this.rumble; this.rumble = [0, 0]; return r; }
  setVisible(v: boolean): void { this.root.visible = v; if (v) this.build3D(); }
  destroy(): void { this.vfx.clear(); this.three.clearScene(); this.root.removeChildren(); }
}

// ============================================================================
// 4. voxel_bridge_3d (Co-op Sunlit Sky-Islands + 5 Brand-New Blender GLB Models!)
// ============================================================================
class VoxelBridge3DGame implements ArcadeGameModule {
  id = "voxel_bridge_3d";
  family = "three3d" as const;
  dimension = "3D" as const;
  isPvp = false;
  stepMs = 40;
  boardWidth = 960;
  boardHeight = 540;

  titleZh = "体素天桥 3D · 搭桥护送";
  titleEn = "Voxel Bridge 3D · Sky Escort";
  descZh = "Three.js 3D 晴空浮岛 + 全套 5 款 Blender PBR 模型！1P 建筑机器人铺全息桥，2P 护卫骑士护送黄金水晶车！";
  descEn = "True-3D Sunlit Sky-Islands with 5 Blender PBR GLB models! Architect lays holo-bridges while Knight escorts the Gold Crystal Cart!";
  missionZh = "玩法：1P(建筑师)走到两个断崖边缘按【空格/左键】铺设共 4 块青色体素桥(+12/块)；AI 护卫会推着黄金矿车一路护送抵达最右浮岛信标(+45)！";
  missionEn = "P1 Architect walks to chasm edges and presses [Space/Click] to lay 4 Voxel Bridge blocks (+12); P2 Guardian escorts the Gold Payload Cart to the right beacon (+45)!";
  controlsZh = '<span><kbd>WASD</kbd>/<kbd>🎮左摇杆</kbd> 移动</span><span><kbd>Space</kbd>/<kbd>左键</kbd>/<kbd>🎮A</kbd> 铺体素桥/击飞史莱姆</span><span><kbd>Shift</kbd> 跳跃</span>';
  controlsEn = '<span><kbd>WASD</kbd> Move</span><span><kbd>Space</kbd>/<kbd>Click</kbd> Place Voxel / Smash</span><span><kbd>Shift</kbd> Jump</span>';

  private readonly slots = [[5.5, 4], [6.5, 4], [11.5, 4], [12.5, 4]];
  private root!: Container;
  private three!: ThreeHost;
  private vfx = new VfxManager();
  private sparks = new SparkSystem3D();
  private badges: CalloutBadge[] = [];
  private heroGroups: THREE.Group[] = [];
  private bridgeMeshes: THREE.Mesh[] = [];
  private bridgeGuides: THREE.Mesh[] = [];
  private cartGrp!: THREE.Group;
  private slimeGroups: THREE.Group[] = [];
  private beaconGrp!: THREE.Group;

  private pos = [[3.5, 4, 0], [2.2, 4, 0]];
  private bridges = [false, false, false, false];
  private cartX = 2.5;
  private slimes = [[9, 2], [14, 6]];
  private slimeHp = [2, 2];
  private deliveries = 0;
  private score = 0;
  private stepCount = 0;
  private maxSteps = 1200;
  private rumble: [number, number] = [0, 0];

  init(ctx: GameInitContext): void {
    this.root = ctx.root;
    this.three = ctx.three!;
    this.root.addChild(this.vfx.container);
    this.badges = [
      new CalloutBadge("1P 🧱建筑师", CYAN, 0xecfeff, 11, true),
      new CalloutBadge("AI 🛡️护卫", ROSE, 0xffe4e6, 11, true),
      new CalloutBadge("🏁 浮岛信标", GOLD, 0xfef9c3, 10.5, false),
    ];
    for (const b of this.badges) this.root.addChild(b.view);
    this.build3D();
    this.restart();
  }

  private build3D(): void {
    this.three.clearScene();
    this.three.setSkyPreset("islands");
    this.three.setBloom(0.24, 1.12);
    addCinematicLights(this.three.scene, 0xfff8e1, 1.55, 0xbae6fd, 0x1e3a8a, 0xfde047);
    this.three.camera.position.set(9, 11.8, 14.8);
    this.three.camera.lookAt(9, 0.6, 4);

    // 3 lush floating grass-and-earth sky islands with hanging rock undersides!
    const grassTex = this.three.loadTexture("tex_voxel_grass.jpg", 2, 2);
    const dirtMat = new THREE.MeshStandardMaterial({ color: 0x7c5334, roughness: 0.88 });
    const rockMat = new THREE.MeshStandardMaterial({ color: 0x52525b, roughness: 0.85 });
    const topMat = new THREE.MeshStandardMaterial({ map: grassTex, roughness: 0.78 });

    const mkIsl = (x0: number, x1: number) => {
      const w = x1 - x0;
      const cx = (x0 + x1) * 0.5;
      const top = new THREE.Mesh(new THREE.BoxGeometry(w, 0.55, 8.2), [dirtMat, dirtMat, topMat, dirtMat, dirtMat, dirtMat]);
      top.position.set(cx, -0.28, 4); top.receiveShadow = true;
      const base = new THREE.Mesh(new THREE.BoxGeometry(w * 0.92, 1.4, 7.2), dirtMat);
      base.position.set(cx, -1.25, 4);
      const spire = new THREE.Mesh(new THREE.ConeGeometry(Math.min(w, 6) * 0.45, 2.8, 6), rockMat);
      spire.rotation.x = Math.PI;
      spire.position.set(cx, -3.2, 4);
      this.three.scene.add(top, base, spire);
    };
    mkIsl(0, 5);
    mkIsl(7, 11);
    mkIsl(13, 18);

    // Soft floating sunlit clouds below islands
    const clMat = new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.95, transparent: true, opacity: 0.85 });
    for (const [cx, cy, cz, sc] of [[2, -5, -1, 1.4], [9, -6, 8, 1.8], [16, -4.5, -2, 1.5], [13, -5.5, 10, 1.3], [-3, -4, 6, 1.6]] as const) {
      const cl = new THREE.Mesh(new THREE.IcosahedronGeometry(1.5, 2), clMat);
      cl.scale.set(sc * 1.6, 0.55, sc);
      cl.position.set(cx, cy, cz);
      this.three.scene.add(cl);
    }

    // Crystal Beacon GLB
    this.beaconGrp = new THREE.Group();
    this.beaconGrp.position.set(15.8, 0.0, 4);
    this.three.scene.add(this.beaconGrp);
    attachGlbOrFallback(
      this.three,
      this.beaconGrp,
      "crystal_beacon",
      1.15,
      new THREE.Mesh(new THREE.CylinderGeometry(0.4, 0.7, 2.2, 8), new THREE.MeshStandardMaterial({ color: GOLD, emissive: 0xd97706, emissiveIntensity: 1.5 })),
    );

    // Holographic glowing bridge slots (translucent blueprint guide + solid placed cyan crystal tile)
    this.bridgeGuides = [];
    this.bridgeMeshes = this.slots.map(([sx, sy]) => {
      const guide = new THREE.Mesh(
        new THREE.BoxGeometry(0.94, 0.28, 3.0),
        new THREE.MeshBasicMaterial({ color: CYAN, wireframe: true, transparent: true, opacity: 0.45 }),
      );
      guide.position.set(sx, -0.14, sy);
      this.three.scene.add(guide);
      this.bridgeGuides.push(guide);

      const m = new THREE.Mesh(
        new THREE.BoxGeometry(0.96, 0.36, 3.0),
        new THREE.MeshStandardMaterial({ color: CYAN, emissive: 0x0284c7, emissiveIntensity: 1.3, metalness: 0.4, roughness: 0.18 }),
      );
      m.position.set(sx, -0.14, sy);
      m.visible = false;
      this.three.scene.add(m);
      return m;
    });

    // Gold Crystal Hover-Cart GLB
    this.cartGrp = new THREE.Group();
    this.three.scene.add(this.cartGrp);
    attachGlbOrFallback(
      this.three,
      this.cartGrp,
      "gold_payload_cart",
      1.05,
      new THREE.Mesh(new THREE.BoxGeometry(1.1, 0.85, 1.0), new THREE.MeshStandardMaterial({ color: GOLD, metalness: 0.65, roughness: 0.25 })),
    );

    // Architect Bot & Sky-Guardian Knight GLBs
    this.heroGroups = [0, 1].map((i) => {
      const grp = new THREE.Group();
      this.three.scene.add(grp);
      attachGlbOrFallback(
        this.three,
        grp,
        i === 0 ? "voxel_builder_p1" : "voxel_knight_p2",
        1.15,
        new THREE.Mesh(new THREE.BoxGeometry(0.75, 1.1, 0.75), new THREE.MeshStandardMaterial({ color: i === 0 ? CYAN : ROSE })),
      );
      return grp;
    });

    // Glossy Amethyst Sky-Slimes GLBs
    this.slimeGroups = [0, 1].map(() => {
      const grp = new THREE.Group();
      this.three.scene.add(grp);
      attachGlbOrFallback(
        this.three,
        grp,
        "sky_slime",
        1.05,
        new THREE.Mesh(new THREE.SphereGeometry(0.55, 12, 10), new THREE.MeshStandardMaterial({ color: 0xa855f7, emissive: 0x7e22ce, emissiveIntensity: 0.8 })),
      );
      return grp;
    });
  }

  restart(): void {
    this.pos = [[3.5, 4, 0], [2.2, 4, 0]];
    this.bridges = [false, false, false, false];
    this.cartX = 2.5;
    this.slimes = [[9, 2], [14, 6]];
    this.slimeHp = [2, 2];
    this.deliveries = 0;
    this.score = 0;
    this.stepCount = 0;
    this.vfx.clear();
    this.sparks.clear(this.three.scene);
  }

  step(p0: PlayerInput, p1: PlayerInput): void {
    if (this.isDone()) return;
    const inputs = [p0, p1];
    const g1 = this.bridges[0] && this.bridges[1];
    const g2 = this.bridges[2] && this.bridges[3];
    for (let i = 0; i < 2; i++) {
      const nx = Math.max(0.6, Math.min(17.4, this.pos[i][0] + inputs[i].moveX * 5.6 * DT));
      const ny = Math.max(0.8, Math.min(7.2, this.pos[i][1] + inputs[i].moveY * 5.6 * DT));
      const bad1 = nx > 5 && nx < 7 && !(g1 && Math.abs(ny - 4) < 1.6);
      const bad2 = nx > 11 && nx < 13 && !(g2 && Math.abs(ny - 4) < 1.6);
      if (!bad1 && !bad2) this.pos[i][0] = nx;
      this.pos[i][1] = ny;
    }

    if (p0.primary || p0.primaryPressed) {
      for (let b = 0; b < 4; b++) {
        if (!this.bridges[b] && Math.hypot(this.pos[0][0] - this.slots[b][0], this.pos[0][1] - this.slots[b][1]) < 2.8) {
          this.bridges[b] = true; this.score += 12; sfx.pickup();
          this.sparks.burst(this.three.scene, this.slots[b][0], 0.3, this.slots[b][1], CYAN, 14, 7);
          break;
        }
      }
    }
    for (let s = 0; s < 2; s++) {
      const dx = this.cartX - this.slimes[s][0], dy = 4 - this.slimes[s][1], d = Math.hypot(dx, dy) || 1;
      this.slimes[s][0] += (dx / d) * 1.2 * DT;
      this.slimes[s][1] += (dy / d) * 1.2 * DT;
      if (p1.primary && Math.hypot(this.pos[1][0] - this.slimes[s][0], this.pos[1][1] - this.slimes[s][1]) < 2.5) {
        this.slimeHp[s] -= 1;
        if (this.slimeHp[s] <= 0) {
          this.score += 8; sfx.explosion();
          this.sparks.burst(this.three.scene, this.slimes[s][0], 0.6, this.slimes[s][1], 0xc084fc, 14, 8);
          this.slimes[s] = s === 0 ? [9, 1.5] : [14.5, 6.5];
          this.slimeHp[s] = 2;
        }
      }
    }

    const dCart = Math.min(Math.hypot(this.pos[0][0] - this.cartX, this.pos[0][1] - 4), Math.hypot(this.pos[1][0] - this.cartX, this.pos[1][1] - 4));
    const nxCart = this.cartX + (dCart < 2.2 ? 2.4 : 0.3) * DT;
    const blk1 = nxCart > 4.9 && nxCart < 7 && !(this.bridges[0] && this.bridges[1]);
    const blk2 = nxCart > 10.9 && nxCart < 13 && !(this.bridges[2] && this.bridges[3]);
    if (!blk1 && !blk2) {
      this.score += (nxCart - this.cartX) * 2;
      this.cartX = nxCart;
    }
    if (this.cartX >= 15.8) {
      this.deliveries += 1; this.score += 45; this.rumble = [0.7, 0.7]; sfx.deliver(3);
      this.sparks.burst(this.three.scene, 15.8, 1.5, 4, GOLD, 26, 11);
      this.three.addShake(0.45);
      this.vfx.popup(this.boardWidth * 0.5, 110, "+45 黄金水晶车抵达信标!", GOLD, 20);
      this.cartX = 2.5; this.bridges = [false, false, false, false];
      this.pos = [[3.5, 4, 0], [2.2, 4, 0]];
    }
    this.stepCount += 1;
  }

  aiInput(idx: 0 | 1): PlayerInput {
    const inp = emptyInput();
    const me = this.pos[idx];
    if (idx === 0) {
      const b = this.bridges.findIndex((x) => !x);
      const tgt = b >= 0 ? [this.slots[b][0] - 1.2, 4] : [this.cartX, 4];
      const dx = tgt[0] - me[0], dy = tgt[1] - me[1], d = Math.hypot(dx, dy) || 1;
      if (d > 0.25) { inp.moveX = dx / d; inp.moveY = dy / d; }
      if (b >= 0 && Math.hypot(me[0] - this.slots[b][0], me[1] - 4) < 2.7) inp.primary = true;
    } else {
      const dx = this.cartX + 0.5 - me[0], dy = 4 - me[1], d = Math.hypot(dx, dy) || 1;
      if (d > 0.25) { inp.moveX = dx / d; inp.moveY = dy / d; }
      inp.primary = true;
    }
    return inp;
  }

  render(_alpha: number, dtSec: number, rctx: RenderContext): void {
    this.vfx.update(dtSec);
    this.sparks.update(this.three.scene, dtSec);
    for (let b = 0; b < 4; b++) {
      this.bridgeMeshes[b].visible = this.bridges[b];
      this.bridgeGuides[b].visible = !this.bridges[b];
    }
    this.beaconGrp.rotation.y += dtSec * 0.9;
    this.cartGrp.position.set(this.cartX, 0.08 + Math.sin(this.stepCount * 0.14) * 0.08, 4);
    for (let s = 0; s < 2; s++) {
      const bounce = Math.abs(Math.sin(this.stepCount * 0.16 + s)) * 0.42;
      this.slimeGroups[s].position.set(this.slimes[s][0], bounce, this.slimes[s][1]);
      this.slimeGroups[s].rotation.y = Math.atan2(this.cartX - this.slimes[s][0], 4 - this.slimes[s][1]);
    }
    for (let i = 0; i < 2; i++) {
      this.heroGroups[i].position.set(this.pos[i][0], 0.02, this.pos[i][1]);
      this.heroGroups[i].rotation.y = Math.PI * 0.5;
      const [sx, sy] = projectToScreen(new THREE.Vector3(this.pos[i][0], 1.85, this.pos[i][1]), this.three.camera, this.boardWidth, this.boardHeight);
      this.badges[i].setStyle(who(i as 0 | 1, rctx.mode, false, rctx.lang), i === 0 ? CYAN : ROSE, 0xf8fafc);
      this.badges[i].view.position.set(sx, sy);
    }
    const [bx, by] = projectToScreen(new THREE.Vector3(15.8, 2.7, 4), this.three.camera, this.boardWidth, this.boardHeight);
    this.badges[2].view.position.set(bx, by);
  }

  hud(lang: Lang): GameHud {
    const zh = lang === "zh";
    const done = this.isDone();
    return {
      m1Label: zh ? "护送得分" : "ESCORT SCORE",
      m1Value: `${Math.round(this.score)}`,
      m1Color: "gold",
      m2Label: zh ? "体素天桥" : "BRIDGES",
      m2Value: `${this.bridges.filter(Boolean).length}/4`,
      m2Color: "cyan",
      m3Label: zh ? "抵达车次" : "DELIVERIES",
      m3Value: `${this.deliveries}`,
      m3Color: "emerald",
      secondsLeft: Math.max(0, Math.ceil(((this.maxSteps - this.stepCount) * this.stepMs) / 1000)),
      statusTag: zh ? "1P 搭体素桥 · 2P 护送黄金车" : "P1 Builds · P2 Escorts Payload",
      done,
      rank: this.deliveries >= 3 ? "S" : this.deliveries >= 2 ? "A" : this.deliveries >= 1 ? "B" : "C",
      verdictText: zh ? `成功护送 ${this.deliveries} 辆黄金矿车过桥！` : `Escorted ${this.deliveries} payload carts!`,
      finalLeftLabel: zh ? "总得分" : "Score",
      finalLeftValue: `${Math.round(this.score)}`,
      finalRightLabel: zh ? "抵达车次" : "Deliveries",
      finalRightValue: `${this.deliveries}`,
      baselineScore: this.score,
    };
  }

  isDone(): boolean { return this.stepCount >= this.maxSteps; }
  consumeRumble(): [number, number] { const r = this.rumble; this.rumble = [0, 0]; return r; }
  setVisible(v: boolean): void { this.root.visible = v; if (v) this.build3D(); }
  destroy(): void { this.vfx.clear(); this.three.clearScene(); this.root.removeChildren(); }
}

export const GAMES: ArcadeGameModule[] = [
  new SkySumo3DGame(),
  new RoboSoccer3DGame(),
  new HoverRescue3DGame(),
  new VoxelBridge3DGame(),
];
