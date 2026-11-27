/**
 * Single Shared Three.js Studio WebGL Stage Host for Crucibles True-3D Games (v2.2).
 * Mounted behind the transparent PixiJS overlay canvas so total WebGL contexts <= 2.
 *
 * Studio Rendering Upgrades:
 *  - PMREMGenerator + RoomEnvironment IBL so metallic Blender .glb bevels gleam realistically
 *  - EffectComposer + RenderPass + UnrealBloomPass + OutputPass for crisp neon/plasma glow
 *  - Procedural panoramic Sky Dome presets (sky / stadium / canyon / islands) + soft atmospheric fog
 *  - Cached anisotropic TextureLoader for RTX 5090 Cycles-rendered 512x512 PBR arena floors
 *  - Damped impact camera shake
 */

import * as THREE from "three";
import { RoomEnvironment } from "three/examples/jsm/environments/RoomEnvironment.js";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { EffectComposer } from "three/examples/jsm/postprocessing/EffectComposer.js";
import { OutputPass } from "three/examples/jsm/postprocessing/OutputPass.js";
import { RenderPass } from "three/examples/jsm/postprocessing/RenderPass.js";
import { UnrealBloomPass } from "three/examples/jsm/postprocessing/UnrealBloomPass.js";
import type { ThreeHost } from "../games/types";

type SkyPreset = "sky" | "stadium" | "canyon" | "islands";

export class SharedThreeStage implements ThreeHost {
  public readonly renderer: THREE.WebGLRenderer;
  public readonly scene: THREE.Scene;
  public camera: THREE.PerspectiveCamera;

  private readonly composer: EffectComposer;
  private readonly bloomPass: UnrealBloomPass;
  private readonly loader = new GLTFLoader();
  private readonly texLoader = new THREE.TextureLoader();
  private readonly glbCache = new Map<string, Promise<THREE.Object3D | null>>();
  private readonly texCache = new Map<string, THREE.Texture>();
  private readonly skyTexCache = new Map<SkyPreset, THREE.CanvasTexture>();
  private readonly envRT: THREE.WebGLRenderTarget;

  private _width = 960;
  private _height = 540;
  private _active = false;
  private shakeMag = 0;

  constructor(private readonly hostEl: HTMLElement) {
    this.renderer = new THREE.WebGLRenderer({
      antialias: true,
      alpha: false,
      powerPreference: "high-performance",
    });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 0.96;
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;

    const canvas = this.renderer.domElement;
    canvas.className = "three-canvas";
    canvas.style.position = "absolute";
    canvas.style.inset = "0";
    canvas.style.width = "100%";
    canvas.style.height = "100%";
    canvas.style.display = "none";
    canvas.style.pointerEvents = "none";
    canvas.style.zIndex = "0";
    this.hostEl.insertBefore(canvas, this.hostEl.firstChild);

    this.scene = new THREE.Scene();
    // Studio IBL reflections via RoomEnvironment so all metallic Blender .glb parts gleam!
    const pmrem = new THREE.PMREMGenerator(this.renderer);
    this.envRT = pmrem.fromScene(new RoomEnvironment(), 0.04);
    this.scene.environment = this.envRT.texture;
    if ("environmentIntensity" in this.scene) {
      (this.scene as THREE.Scene & { environmentIntensity: number }).environmentIntensity = 0.52;
    }
    pmrem.dispose();

    this.camera = new THREE.PerspectiveCamera(48, 16 / 9, 0.1, 280);
    this.camera.position.set(0, 14, 15);
    this.camera.lookAt(0, 0, 0);

    // Post-processing pipeline: RenderPass -> HDR UnrealBloomPass (only emissives > 1.08 bloom!) -> OutputPass
    this.composer = new EffectComposer(this.renderer);
    this.composer.addPass(new RenderPass(this.scene, this.camera));
    this.bloomPass = new UnrealBloomPass(new THREE.Vector2(960, 540), 0.26, 0.35, 1.08);
    this.composer.addPass(this.bloomPass);
    this.composer.addPass(new OutputPass());

    this.setSkyPreset("sky");
    this.resize();
  }

  public get width(): number {
    return this._width;
  }

  public get height(): number {
    return this._height;
  }

  public setActive(active: boolean): void {
    this._active = active;
    this.renderer.domElement.style.display = active ? "block" : "none";
    if (active) this.resize();
  }

  public isActive(): boolean {
    return this._active;
  }

  public resize(): void {
    const w = Math.max(320, this.hostEl.clientWidth || 960);
    const h = Math.max(240, this.hostEl.clientHeight || 540);
    this._width = w;
    this._height = h;
    this.renderer.setSize(w, h, false);
    this.composer.setSize(w, h);
    this.bloomPass.setSize(w, h);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
  }

  public setBloom(strength: number, threshold = 1.08): void {
    this.bloomPass.strength = strength;
    this.bloomPass.threshold = threshold;
  }

  public addShake(amount: number): void {
    this.shakeMag = Math.min(0.75, Math.max(this.shakeMag, amount));
  }

  private getSkyTexture(preset: SkyPreset): THREE.CanvasTexture {
    const cached = this.skyTexCache.get(preset);
    if (cached) return cached;

    const c = document.createElement("canvas");
    c.width = 512;
    c.height = 256;
    const ctx = c.getContext("2d")!;

    const grad = ctx.createLinearGradient(0, 0, 0, 256);
    if (preset === "sky") {
      // Deep twilight indigo to warm sunset amber horizon
      grad.addColorStop(0.0, "#071128");
      grad.addColorStop(0.45, "#112247");
      grad.addColorStop(0.72, "#2c3c6b");
      grad.addColorStop(0.88, "#9c5c4b");
      grad.addColorStop(1.0, "#0f172a");
    } else if (preset === "stadium") {
      // Cyberpunk night stadium dome with cyan/magenta horizon glow
      grad.addColorStop(0.0, "#060e20");
      grad.addColorStop(0.48, "#0f2547");
      grad.addColorStop(0.75, "#15405f");
      grad.addColorStop(1.0, "#081224");
    } else if (preset === "canyon") {
      // Dramatic warm red-rock sunset canyon
      grad.addColorStop(0.0, "#1b1d3c");
      grad.addColorStop(0.38, "#5c3450");
      grad.addColorStop(0.68, "#d46f44");
      grad.addColorStop(0.86, "#f7b267");
      grad.addColorStop(1.0, "#3d2219");
    } else {
      // Sunlit azure floating sky-islands
      grad.addColorStop(0.0, "#0e4d8a");
      grad.addColorStop(0.45, "#2b88c9");
      grad.addColorStop(0.76, "#88d4f5");
      grad.addColorStop(0.92, "#dff4ff");
      grad.addColorStop(1.0, "#5ea4d4");
    }
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, 512, 256);

    // Subtle soft atmospheric clouds & warm sun glow
    const drawGlow = (x: number, y: number, r: number, col: string) => {
      const rg = ctx.createRadialGradient(x, y, 2, x, y, r);
      rg.addColorStop(0, col);
      rg.addColorStop(1, "rgba(0,0,0,0)");
      ctx.fillStyle = rg;
      ctx.beginPath();
      ctx.arc(x, y, r, 0, Math.PI * 2);
      ctx.fill();
    };

    if (preset === "sky" || preset === "canyon") {
      drawGlow(370, 158, 95, "rgba(255, 224, 165, 0.55)");
      for (let i = 0; i < 16; i++) {
        drawGlow((i * 41) % 512, 140 + (i % 4) * 18, 48 + (i % 3) * 20, "rgba(255, 210, 175, 0.14)");
      }
    } else if (preset === "stadium") {
      drawGlow(90, 120, 80, "rgba(34, 211, 238, 0.28)");
      drawGlow(420, 120, 80, "rgba(251, 113, 133, 0.25)");
      ctx.fillStyle = "rgba(255,255,255,0.55)";
      for (let i = 0; i < 45; i++) {
        ctx.fillRect((i * 73) % 512, (i * 29) % 110, 1.5, 1.5);
      }
    } else {
      drawGlow(390, 82, 85, "rgba(255, 250, 215, 0.65)");
      for (let i = 0; i < 18; i++) {
        drawGlow((i * 53) % 512, 155 + (i % 3) * 16, 56, "rgba(255, 255, 255, 0.30)");
      }
    }

    const tex = new THREE.CanvasTexture(c);
    tex.colorSpace = THREE.SRGBColorSpace;
    tex.mapping = THREE.EquirectangularReflectionMapping;
    this.skyTexCache.set(preset, tex);
    return tex;
  }

  public setSkyPreset(preset: SkyPreset): void {
    this.scene.background = this.getSkyTexture(preset);
    const fogColors: Record<SkyPreset, number> = {
      sky: 0x13203d,
      stadium: 0x081326,
      canyon: 0x3b221e,
      islands: 0x3a82b5,
    };
    this.scene.fog = new THREE.FogExp2(fogColors[preset], preset === "islands" ? 0.008 : 0.011);
  }

  public loadTexture(file: string, repeatX = 1, repeatY = 1): THREE.Texture {
    const key = `${file}|${repeatX}|${repeatY}`;
    const hit = this.texCache.get(key);
    if (hit) return hit;

    const tex = this.texLoader.load(`./assets/textures/${file}`);
    tex.colorSpace = THREE.SRGBColorSpace;
    tex.wrapS = THREE.RepeatWrapping;
    tex.wrapT = THREE.RepeatWrapping;
    tex.repeat.set(repeatX, repeatY);
    tex.anisotropy = Math.min(8, this.renderer.capabilities.getMaxAnisotropy());
    this.texCache.set(key, tex);
    return tex;
  }

  public async loadGlb(name: string): Promise<THREE.Object3D | null> {
    if (!this.glbCache.has(name)) {
      const p = new Promise<THREE.Object3D | null>((resolve) => {
        this.loader.load(
          `./assets/models/${name}.glb`,
          (gltf) => {
            gltf.scene.traverse((obj) => {
              if ((obj as THREE.Mesh).isMesh) {
                obj.castShadow = true;
                obj.receiveShadow = true;
              }
            });
            resolve(gltf.scene);
          },
          undefined,
          () => resolve(null),
        );
      });
      this.glbCache.set(name, p);
    }
    const base = await this.glbCache.get(name)!;
    return base ? base.clone(true) : null;
  }

  public clearScene(): void {
    while (this.scene.children.length > 0) {
      const ch = this.scene.children[0];
      this.scene.remove(ch);
    }
    this.shakeMag = 0;
  }

  public renderFrame(): void {
    if (!this._active) return;
    const ox = this.camera.position.x;
    const oy = this.camera.position.y;
    const oz = this.camera.position.z;
    if (this.shakeMag > 0.008) {
      this.camera.position.set(
        ox + (Math.random() - 0.5) * this.shakeMag,
        oy + (Math.random() - 0.5) * this.shakeMag * 0.7,
        oz + (Math.random() - 0.5) * this.shakeMag,
      );
      this.shakeMag *= 0.86;
    } else {
      this.shakeMag = 0;
    }
    this.composer.render();
    this.camera.position.set(ox, oy, oz);
  }
}
