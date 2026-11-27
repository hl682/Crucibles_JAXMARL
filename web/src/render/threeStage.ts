/**
 * Single Shared Three.js WebGL Stage Host for Crucibles True-3D Games.
 * Mounted behind the transparent PixiJS overlay canvas so total WebGL contexts <= 2.
 */

import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import type { ThreeHost } from "../games/types";

export class SharedThreeStage implements ThreeHost {
  public readonly renderer: THREE.WebGLRenderer;
  public readonly scene: THREE.Scene;
  public camera: THREE.PerspectiveCamera;

  private readonly loader = new GLTFLoader();
  private readonly glbCache = new Map<string, Promise<THREE.Object3D | null>>();
  private _width = 960;
  private _height = 540;
  private _active = false;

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
    this.renderer.toneMappingExposure = 1.15;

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
    this.scene.background = new THREE.Color(0x070d1a);
    this.camera = new THREE.PerspectiveCamera(48, 16 / 9, 0.1, 250);
    this.camera.position.set(0, 14, 15);
    this.camera.lookAt(0, 0, 0);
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
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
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
  }

  public renderFrame(): void {
    if (!this._active) return;
    this.renderer.render(this.scene, this.camera);
  }
}
