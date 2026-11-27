/**
 * Batch 6 Web Pack — 4 True-3D Three.js + Blender .glb Games (25Hz):
 * - sky_sumo_3d (1v1 PvP Shrinking Hex Sky-Platform Mech Brawler — sumo_mech_p1/p2.glb)
 * - robo_soccer_3d (1v1 PvP 3D Rocket-Car Soccer — rocket_car_p1/p2.glb + energy_sphere.glb)
 * - hover_rescue_3d (Co-op 3D Twin-Drone Canyon Reactor Lift — rescue_drone.glb + reactor_core.glb)
 * - voxel_bridge_3d (Co-op 3D Sky-Island Voxel Builder & Payload Escort)
 *
 * Uses the single shared ThreeHost (ctx.three) plus transparent PixiJS overlay callout badges.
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

function addStudioLights(scene: THREE.Scene, bgHex = 0x070d1a): void {
  scene.background = new THREE.Color(bgHex);
  scene.fog = new THREE.FogExp2(bgHex, 0.015);
  const hemi = new THREE.HemisphereLight(0xdbeafe, 0x0f172a, 1.1);
  scene.add(hemi);
  const dir = new THREE.DirectionalLight(0xfffbeb, 1.8);
  dir.position.set(10, 18, 12);
  dir.castShadow = true;
  dir.shadow.mapSize.set(1024, 1024);
  dir.shadow.camera.near = 2;
  dir.shadow.camera.far = 55;
  const d = 16;
  dir.shadow.camera.left = -d;
  dir.shadow.camera.right = d;
  dir.shadow.camera.top = d;
  dir.shadow.camera.bottom = -d;
  scene.add(dir);
  const rim = new THREE.DirectionalLight(0x38bdf8, 0.7);
  rim.position.set(-12, 8, -10);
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

function who(idx: 0 | 1, mode: PlayMode, pvp: boolean, lang: Lang): string {
  const zh = lang === "zh";
  if (mode === "ai_duo") return idx === 0 ? "AI-1" : "AI-2";
  if (idx === 0) return zh ? "1P 你" : "1P YOU";
  if (mode === "coop_2p") return "2P";
  return pvp ? (zh ? "AI 对手" : "AI RIVAL") : (zh ? "AI 队友" : "AI PARTNER");
}

// ============================================================================
// 1. sky_sumo_3d (1v1 PvP 3D Shrinking Sky-Ring Mech Brawler)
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
  descZh = "真 3D Three.js + Blender 机甲模型！在不断缩小的浮空六角擂台上冲撞、跳跃震荡，把红方机甲轰下云海！";
  descEn = "True-3D Three.js + Blender GLB Mech Brawler! Jump and charge-dash on a shrinking floating sky hex-ring to knock your rival off!";
  missionZh = "玩法：WASD 3D 走位，按【空格/左键】释放冲刺撞击将红方机甲顶下擂台(+30)，按【Shift/右键】凌空跳跃躲避冲击！先打落 5 次或高分获胜！";
  missionEn = "Move in 3D with WASD, press [Space/Click] for a Charge Dash knockback (+30 Ring-Out), press [Shift/R-Click] to jump! First to 5 KOs wins!";
  controlsZh = '<span><kbd>WASD</kbd>/<kbd>🎮左摇杆</kbd> 3D移动</span><span><kbd>Space</kbd>/<kbd>左键</kbd>/<kbd>🎮A</kbd> 冲撞震荡</span><span><kbd>Shift</kbd>/<kbd>右键</kbd>/<kbd>🎮B</kbd> 跳跃</span>';
  controlsEn = '<span><kbd>WASD</kbd>/<kbd>🎮L-Stick</kbd> Move</span><span><kbd>Space</kbd>/<kbd>Click</kbd> Dash Slam</span><span><kbd>Shift</kbd>/<kbd>R-Click</kbd> Jump</span>';

  private root!: Container;
  private three!: ThreeHost;
  private vfx = new VfxManager();
  private badges: CalloutBadge[] = [];
  private mechs: THREE.Group[] = [];
  private platform!: THREE.Mesh;
  private ringRim!: THREE.Mesh;

  private pos = [[-2.6, 0, 0], [2.6, 0, 0]]; // [x, y_plane, z_up]
  private vel = [[0, 0, 0], [0, 0, 0]];
  private dashCd = [0, 0];
  private ringOuts = [0, 0];
  private score = [0, 0];
  private stepCount = 0;
  private maxSteps = 1200;
  private rumble: [number, number] = [0, 0];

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
    addStudioLights(this.three.scene, 0x071226);
    this.three.camera.position.set(0, 12.5, 13.5);
    this.three.camera.lookAt(0, 0, 0);

    // Floating hexagonal sky platform
    const geo = new THREE.CylinderGeometry(7.6, 6.8, 0.9, 6);
    const mat = new THREE.MeshStandardMaterial({ color: 0x1e293b, metalness: 0.45, roughness: 0.4 });
    this.platform = new THREE.Mesh(geo, mat);
    this.platform.position.set(0, -0.45, 0);
    this.platform.receiveShadow = true;
    this.three.scene.add(this.platform);

    const rimGeo = new THREE.TorusGeometry(7.6, 0.16, 10, 6);
    const rimMat = new THREE.MeshStandardMaterial({ color: 0x38bdf8, emissive: 0x0ea5e9, emissiveIntensity: 0.8 });
    this.ringRim = new THREE.Mesh(rimGeo, rimMat);
    this.ringRim.rotation.x = Math.PI / 2;
    this.ringRim.rotation.z = Math.PI / 6;
    this.ringRim.position.y = 0.05;
    this.three.scene.add(this.ringRim);

    // Distant floating cloud pillars for depth parallax
    for (let i = 0; i < 10; i++) {
      const ang = (i / 10) * Math.PI * 2;
      const col = new THREE.Mesh(
        new THREE.CylinderGeometry(1.1, 0.6, 5, 6),
        new THREE.MeshStandardMaterial({ color: 0x0f172a, roughness: 0.8 }),
      );
      col.position.set(Math.cos(ang) * 16, -6 + (i % 3) * 1.4, Math.sin(ang) * 16);
      this.three.scene.add(col);
    }

    this.mechs = [];
    for (let i = 0; i < 2; i++) {
      const grp = new THREE.Group();
      const fb = new THREE.Mesh(
        new THREE.CapsuleGeometry(0.48, 0.75, 8, 12),
        new THREE.MeshStandardMaterial({ color: i === 0 ? CYAN : ROSE, metalness: 0.5, roughness: 0.3 }),
      );
      fb.position.y = 0.75;
      fb.castShadow = true;
      this.three.scene.add(grp);
      attachGlbOrFallback(this.three, grp, i === 0 ? "sumo_mech_p1" : "sumo_mech_p2", 1.15, fb);
      this.mechs.push(grp);
    }
  }

  restart(): void {
    this.pos = [[-2.6, 0, 0], [2.6, 0, 0]];
    this.vel = [[0, 0, 0], [0, 0, 0]];
    this.dashCd = [0, 0];
    this.ringOuts = [0, 0];
    this.score = [0, 0];
    this.stepCount = 0;
    this.vfx.clear();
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
        let dx = len > 0.15 ? inputs[i].moveX : this.pos[foe][0] - this.pos[i][0];
        let dy = len > 0.15 ? inputs[i].moveY : this.pos[foe][1] - this.pos[i][1];
        const d = Math.hypot(dx, dy) || 1;
        this.vel[i][0] += (dx / d) * 9.5;
        this.vel[i][1] += (dy / d) * 9.5;
        this.dashCd[i] = 22;
        sfx.laser();
      }

      this.pos[i][0] += this.vel[i][0] * DT;
      this.pos[i][1] += this.vel[i][1] * DT;
      this.pos[i][2] += this.vel[i][2] * DT;
      const r2 = Math.hypot(this.pos[i][0], this.pos[i][1]);
      if (r2 <= rr && this.pos[i][2] < 0 && this.pos[i][2] >= -0.6) {
        this.pos[i][2] = 0; this.vel[i][2] = Math.max(0, this.vel[i][2]);
      }
    }

    // 3D Mech collision + sumo knockback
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
    }

    for (let i = 0; i < 2; i++) {
      if (this.pos[i][2] < -2.4) {
        const win = 1 - i;
        this.ringOuts[win] += 1; this.score[win] += 30;
        this.pos[i] = [i === 0 ? -2.4 : 2.4, 0, 0.8];
        this.vel[i] = [0, 0, 0];
        this.rumble = [0.8, 0.8]; sfx.deliver(3);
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
    this.vfx.update(dtSec);
    const scale = this.ringR() / 7.6;
    this.platform.scale.set(scale, 1, scale);
    this.ringRim.scale.set(scale, scale, 1);

    for (let i = 0; i < 2; i++) {
      const m = this.mechs[i];
      m.position.set(this.pos[i][0], this.pos[i][2], this.pos[i][1]);
      if (Math.hypot(this.vel[i][0], this.vel[i][1]) > 0.4) {
        m.rotation.y = Math.atan2(this.vel[i][0], this.vel[i][1]);
      }
      const [sx, sy] = projectToScreen(new THREE.Vector3(this.pos[i][0], this.pos[i][2] + 1.8, this.pos[i][1]), this.three.camera, this.boardWidth, this.boardHeight);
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
// 2. robo_soccer_3d (1v1 PvP 3D Rocket-Car Soccer)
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
  descZh = "Three.js 3D 火箭车足球！喷氮气加速、凌空头球暴扣 3D 弹跳能量球，轰穿红方球门！";
  descEn = "True-3D Rocket-Car Soccer! Nitro boost and jump-header the 3D bouncing energy sphere into your rival's goal!";
  missionZh = "玩法：WASD 驾驶蓝色火箭车，按住【空格/左键】氮气加速，按【Shift/右键】凌空跃起头球暴射！把发光3D能量球撞进右侧红色球门(+30)！";
  missionEn = "Drive Blue Rocket Car with WASD, hold [Space/Click] for Nitro Boost, press [Shift/R-Click] to jump-volley the 3D Energy Sphere into the Right Goal!";
  controlsZh = '<span><kbd>WASD</kbd>/<kbd>🎮左摇杆</kbd> 驾驶</span><span><kbd>Space</kbd>/<kbd>左键</kbd>/<kbd>🎮RT</kbd> 氮气加速</span><span><kbd>Shift</kbd>/<kbd>右键</kbd>/<kbd>🎮A</kbd> 凌空跳跃</span>';
  controlsEn = '<span><kbd>WASD</kbd>/<kbd>🎮L-Stick</kbd> Drive</span><span><kbd>Space</kbd>/<kbd>Click</kbd> Boost</span><span><kbd>Shift</kbd>/<kbd>R-Click</kbd> Jump</span>';

  private root!: Container;
  private three!: ThreeHost;
  private vfx = new VfxManager();
  private badges: CalloutBadge[] = [];
  private cars: THREE.Group[] = [];
  private ballGrp!: THREE.Group;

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
    addStudioLights(this.three.scene, 0x061322);
    this.three.camera.position.set(0, 15.5, 16.5);
    this.three.camera.lookAt(0, 0, 0);

    // Pitch floor
    const pitch = new THREE.Mesh(
      new THREE.BoxGeometry(22, 0.5, 14),
      new THREE.MeshStandardMaterial({ color: 0x0f3b2e, roughness: 0.75 }),
    );
    pitch.position.y = -0.25;
    pitch.receiveShadow = true;
    this.three.scene.add(pitch);

    // Center line & glowing goal frames
    const line = new THREE.Mesh(new THREE.BoxGeometry(0.16, 0.04, 13.8), new THREE.MeshBasicMaterial({ color: 0x38bdf8 }));
    line.position.y = 0.02;
    this.three.scene.add(line);

    const makeGoal = (x: number, col: number) => {
      const m = new THREE.MeshStandardMaterial({ color: col, emissive: col, emissiveIntensity: 0.8 });
      const top = new THREE.Mesh(new THREE.BoxGeometry(0.4, 0.25, 5.4), m);
      top.position.set(x, 3.6, 0);
      const p1 = new THREE.Mesh(new THREE.BoxGeometry(0.4, 3.6, 0.25), m);
      p1.position.set(x, 1.8, -2.6);
      const p2 = p1.clone(); p2.position.z = 2.6;
      this.three.scene.add(top, p1, p2);
    };
    makeGoal(-11, CYAN);
    makeGoal(11, ROSE);

    // Cars + 3D Energy Sphere
    this.cars = [];
    for (let i = 0; i < 2; i++) {
      const grp = new THREE.Group();
      const fb = new THREE.Mesh(
        new THREE.BoxGeometry(1.5, 0.55, 0.9),
        new THREE.MeshStandardMaterial({ color: i === 0 ? CYAN : ROSE, metalness: 0.65, roughness: 0.25 }),
      );
      fb.position.y = 0.35; fb.castShadow = true;
      this.three.scene.add(grp);
      attachGlbOrFallback(this.three, grp, i === 0 ? "rocket_car_p1" : "rocket_car_p2", 1.1, fb);
      this.cars.push(grp);
    }
    this.ballGrp = new THREE.Group();
    const bFb = new THREE.Mesh(
      new THREE.IcosahedronGeometry(0.85, 2),
      new THREE.MeshStandardMaterial({ color: 0xfef08a, emissive: 0xf59e0b, emissiveIntensity: 0.5, metalness: 0.4, roughness: 0.2 }),
    );
    bFb.castShadow = true;
    this.three.scene.add(this.ballGrp);
    attachGlbOrFallback(this.three, this.ballGrp, "energy_sphere", 1.0, bFb);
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
      }
    }

    const inMouth = Math.abs(this.bPos[1]) < 2.6 && this.bPos[2] < 3.6;
    if (this.bPos[0] > 10.15 && inMouth) {
      this.goals[0] += 1; this.resetKickoff(); this.rumble = [0.8, 0.8]; sfx.deliver(3);
    } else if (this.bPos[0] < -10.15 && inMouth) {
      this.goals[1] += 1; this.resetKickoff(); this.rumble = [0.8, 0.8]; sfx.explosion();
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
    this.ballGrp.position.set(this.bPos[0], this.bPos[2], this.bPos[1]);
    this.ballGrp.rotation.x += this.bVel[1] * dtSec * 0.5;
    this.ballGrp.rotation.z -= this.bVel[0] * dtSec * 0.5;
    for (let i = 0; i < 2; i++) {
      this.cars[i].position.set(this.pos[i][0], this.pos[i][2], this.pos[i][1]);
      if (Math.hypot(this.vel[i][0], this.vel[i][1]) > 0.5) {
        this.cars[i].rotation.y = Math.atan2(-this.vel[i][1], this.vel[i][0]);
      }
      const [sx, sy] = projectToScreen(new THREE.Vector3(this.pos[i][0], this.pos[i][2] + 1.5, this.pos[i][1]), this.three.camera, this.boardWidth, this.boardHeight);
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
// 3. hover_rescue_3d (Co-op 3D Twin-Drone Canyon Reactor Lift)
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
  descZh = "Three.js 真 3D 双无人机协作吊运！同步拉升高度(Z轴)并开启绞盘光束，把重型反应堆吊越中央峡谷绝壁！";
  descEn = "True-3D Co-op Twin-Drone Crane! Sync altitude (Z) and fire dual winch beams to lift heavy reactor pods over the 3D canyon wall!";
  missionZh = "玩法：WASD水平飞行，【Shift/Q】上升、【E/右键】下降，靠近橙色反应堆按住【空格/左键】挂钩！必须双机同时挂钩才能吊越中央高墙送至右侧绿色停机坪(+45)！";
  missionEn = "WASD fly XY, [Shift/Q] rise, [R-Click] descend, hold [Space/Click] near the glowing Reactor Core to tether! Both drones lift it over the wall onto the green pad (+45)!";
  controlsZh = '<span><kbd>WASD</kbd>/<kbd>🎮左摇杆</kbd> 水平飞</span><span><kbd>Shift</kbd>/<kbd>Q</kbd> 爬升</span><span><kbd>右键</kbd> 下降</span><span><kbd>Space</kbd>/<kbd>左键</kbd>/<kbd>🎮A</kbd> 磁力绞盘</span>';
  controlsEn = '<span><kbd>WASD</kbd> Fly XY</span><span><kbd>Shift</kbd>/<kbd>Q</kbd> Rise</span><span><kbd>R-Click</kbd> Descend</span><span><kbd>Space</kbd>/<kbd>Click</kbd> Winch Beam</span>';

  private root!: Container;
  private three!: ThreeHost;
  private gfx = new Graphics();
  private vfx = new VfxManager();
  private badges: CalloutBadge[] = [];
  private drones: THREE.Group[] = [];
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
    addStudioLights(this.three.scene, 0x0b1224);
    this.three.camera.position.set(8, 12, 16);
    this.three.camera.lookAt(8, 2.2, 5);

    const floor = new THREE.Mesh(new THREE.BoxGeometry(18, 0.5, 12), new THREE.MeshStandardMaterial({ color: 0x1e293b, roughness: 0.8 }));
    floor.position.set(8, -0.25, 5); floor.receiveShadow = true;
    this.three.scene.add(floor);
    // Central canyon wall at x=8, height=3.4
    const wall = new THREE.Mesh(new THREE.BoxGeometry(1.6, 3.4, 10), new THREE.MeshStandardMaterial({ color: 0x7c2d12, roughness: 0.7 }));
    wall.position.set(8, 1.7, 5); wall.castShadow = true; wall.receiveShadow = true;
    this.three.scene.add(wall);
    // Landing pad
    const pad = new THREE.Mesh(new THREE.CylinderGeometry(1.8, 2.0, 0.25, 24), new THREE.MeshStandardMaterial({ color: EMERALD, emissive: 0x059669, emissiveIntensity: 0.7 }));
    pad.position.set(13.2, 0.13, 5);
    this.three.scene.add(pad);

    this.drones = [];
    for (let i = 0; i < 2; i++) {
      const grp = new THREE.Group();
      const fb = new THREE.Mesh(new THREE.BoxGeometry(1.0, 0.3, 1.0), new THREE.MeshStandardMaterial({ color: i === 0 ? CYAN : EMERALD }));
      this.three.scene.add(grp);
      attachGlbOrFallback(this.three, grp, "rescue_drone", 1.1, fb);
      this.drones.push(grp);
    }
    this.podGrp = new THREE.Group();
    const pFb = new THREE.Mesh(new THREE.CylinderGeometry(0.5, 0.5, 0.9, 12), new THREE.MeshStandardMaterial({ color: GOLD, emissive: 0xd97706, emissiveIntensity: 0.8 }));
    this.three.scene.add(this.podGrp);
    attachGlbOrFallback(this.three, this.podGrp, "reactor_core", 1.15, pFb);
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
    this.gfx.clear();
    this.podGrp.position.set(this.podPos[0], this.podPos[2], this.podPos[1]);
    const [pSx, pSy] = projectToScreen(new THREE.Vector3(this.podPos[0], this.podPos[2], this.podPos[1]), this.three.camera, this.boardWidth, this.boardHeight);

    for (let i = 0; i < 2; i++) {
      this.drones[i].position.set(this.pos[i][0], this.pos[i][2], this.pos[i][1]);
      this.drones[i].rotation.y += dtSec * 3.0;
      const [sx, sy] = projectToScreen(new THREE.Vector3(this.pos[i][0], this.pos[i][2], this.pos[i][1]), this.three.camera, this.boardWidth, this.boardHeight);
      if (this.tethered[i]) {
        this.gfx.moveTo(sx, sy).lineTo(pSx, pSy).stroke({ color: i === 0 ? CYAN : EMERALD, width: 4, alpha: 0.85 });
      }
      this.badges[i].setStyle(`${who(i as 0 | 1, rctx.mode, false, rctx.lang)} Z=${this.pos[i][2].toFixed(1)}`, i === 0 ? CYAN : EMERALD, 0xf8fafc);
      this.badges[i].view.position.set(sx, sy - 26);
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
// 4. voxel_bridge_3d (Co-op 3D Sky-Island Voxel Builder & Escort)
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
  descZh = "Three.js 3D 浮空岛体素建造！1P 在断崖铺设发光体素天桥，2P 护送黄金矿车过桥并击飞天史莱姆！";
  descEn = "True-3D Voxel Sky-Island Co-op! P1 builds glowing voxel bridges across chasms; P2 escorts the payload cart and smashes sky-slimes!";
  missionZh = "玩法：1P(建筑师)走到两个断崖边缘按【空格/左键】铺设共 4 块青色体素桥(+12/块)；AI 护卫会推着黄金矿车一路护送抵达最右浮岛信标(+45)！";
  missionEn = "P1 Architect walks to chasm edges and presses [Space/Click] to lay 4 Voxel Bridge blocks (+12); P2 Guardian escorts the Gold Payload Cart to the right beacon (+45)!";
  controlsZh = '<span><kbd>WASD</kbd>/<kbd>🎮左摇杆</kbd> 移动</span><span><kbd>Space</kbd>/<kbd>左键</kbd>/<kbd>🎮A</kbd> 铺体素桥/击飞史莱姆</span><span><kbd>Shift</kbd> 跳跃</span>';
  controlsEn = '<span><kbd>WASD</kbd> Move</span><span><kbd>Space</kbd>/<kbd>Click</kbd> Place Voxel / Smash</span><span><kbd>Shift</kbd> Jump</span>';

  private readonly slots = [[5.5, 4], [6.5, 4], [11.5, 4], [12.5, 4]];
  private root!: Container;
  private three!: ThreeHost;
  private vfx = new VfxManager();
  private badges: CalloutBadge[] = [];
  private heroMeshes: THREE.Mesh[] = [];
  private bridgeMeshes: THREE.Mesh[] = [];
  private cartMesh!: THREE.Mesh;
  private slimeMeshes: THREE.Mesh[] = [];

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
    addStudioLights(this.three.scene, 0x09162b);
    this.three.camera.position.set(9, 12, 14.5);
    this.three.camera.lookAt(9, 0.5, 4);

    // 3 floating sky islands
    const mkIsl = (x0: number, x1: number, col: number) => {
      const m = new THREE.Mesh(
        new THREE.BoxGeometry(x1 - x0, 1.4, 8),
        new THREE.MeshStandardMaterial({ color: col, roughness: 0.7 }),
      );
      m.position.set((x0 + x1) * 0.5, -0.7, 4); m.receiveShadow = true;
      this.three.scene.add(m);
    };
    mkIsl(0, 5, 0x166534);
    mkIsl(7, 11, 0x15803d);
    mkIsl(13, 18, 0x0f766e);

    // Beacon
    const bcn = new THREE.Mesh(new THREE.CylinderGeometry(0.4, 0.7, 2.2, 8), new THREE.MeshStandardMaterial({ color: GOLD, emissive: 0xd97706, emissiveIntensity: 0.9 }));
    bcn.position.set(15.8, 1.1, 4);
    this.three.scene.add(bcn);

    // 4 bridge voxel placeholders
    this.bridgeMeshes = this.slots.map(([sx, sy]) => {
      const m = new THREE.Mesh(new THREE.BoxGeometry(0.96, 0.35, 3.0), new THREE.MeshStandardMaterial({ color: CYAN, emissive: 0x0284c7, emissiveIntensity: 0.6 }));
      m.position.set(sx, -0.15, sy);
      m.visible = false;
      this.three.scene.add(m);
      return m;
    });

    this.cartMesh = new THREE.Mesh(new THREE.BoxGeometry(1.1, 0.85, 1.0), new THREE.MeshStandardMaterial({ color: GOLD, metalness: 0.6, roughness: 0.25 }));
    this.cartMesh.castShadow = true;
    this.three.scene.add(this.cartMesh);

    this.heroMeshes = [0, 1].map((i) => {
      const m = new THREE.Mesh(new THREE.BoxGeometry(0.75, 1.1, 0.75), new THREE.MeshStandardMaterial({ color: i === 0 ? CYAN : ROSE }));
      m.castShadow = true;
      this.three.scene.add(m);
      return m;
    });
    this.slimeMeshes = [0, 1].map(() => {
      const m = new THREE.Mesh(new THREE.SphereGeometry(0.55, 12, 10), new THREE.MeshStandardMaterial({ color: 0xa855f7, emissive: 0x7e22ce, emissiveIntensity: 0.5 }));
      this.three.scene.add(m);
      return m;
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
          this.bridges[b] = true; this.score += 12; sfx.pickup(); break;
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
    for (let b = 0; b < 4; b++) this.bridgeMeshes[b].visible = this.bridges[b];
    this.cartMesh.position.set(this.cartX, 0.45, 4);
    for (let s = 0; s < 2; s++) this.slimeMeshes[s].position.set(this.slimes[s][0], 0.55 + Math.abs(Math.sin(this.stepCount * 0.15 + s)) * 0.35, this.slimes[s][1]);
    for (let i = 0; i < 2; i++) {
      this.heroMeshes[i].position.set(this.pos[i][0], 0.55, this.pos[i][1]);
      const [sx, sy] = projectToScreen(new THREE.Vector3(this.pos[i][0], 1.6, this.pos[i][1]), this.three.camera, this.boardWidth, this.boardHeight);
      this.badges[i].setStyle(who(i as 0 | 1, rctx.mode, false, rctx.lang), i === 0 ? CYAN : ROSE, 0xf8fafc);
      this.badges[i].view.position.set(sx, sy);
    }
    const [bx, by] = projectToScreen(new THREE.Vector3(15.8, 2.5, 4), this.three.camera, this.boardWidth, this.boardHeight);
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
