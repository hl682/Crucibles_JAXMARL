/**
 * Human Baseline Calibration Store & JSON Exporter for all 32 Crucibles Games.
 * - Loads JAX-measured Random & Heuristic AI scores from `./assets/baselines.json`
 * - Persists verified Human 1P (`solo_ai`) and Human 2P (`coop_2p`) episodes in localStorage
 * - Computes Human-Normalized Score: HNS = (AI - Random) / max(1, HumanBest - Random)
 * - Exports `crucibles_human_baselines.json` for MARL paper benchmarks
 */

import type { Lang, PlayMode } from "../games/types";

export interface EnvBaselineRef {
  family: string;
  dimension: string;
  isPvp: boolean;
  randomScore: number;
  heuristicScore: number;
  stepsPerSec: number;
}

export interface HumanRecord {
  episodes1P: number;
  best1P: number | null;
  sum1P: number;
  episodes2P: number;
  best2P: number | null;
  sum2P: number;
  lastScore: number | null;
  lastDevice: string;
  updatedAt: string;
}

const STORAGE_KEY = "crucibles_human_baselines_v2";

function emptyRecord(): HumanRecord {
  return {
    episodes1P: 0,
    best1P: null,
    sum1P: 0,
    episodes2P: 0,
    best2P: null,
    sum2P: 0,
    lastScore: null,
    lastDevice: "Keyboard+Mouse",
    updatedAt: "",
  };
}

export class HumanBaselineStore {
  public refs: Record<string, EnvBaselineRef> = {};
  public records: Record<string, HumanRecord> = {};

  constructor() {
    this.loadLocal();
  }

  public async loadServerBaselines(): Promise<void> {
    try {
      const res = await fetch("./assets/baselines.json");
      if (!res.ok) return;
      const data = await res.json();
      if (data && data.envs && typeof data.envs === "object") {
        this.refs = data.envs as Record<string, EnvBaselineRef>;
      }
    } catch {
      // Fallback to empty refs when offline without baselines.json
    }
  }

  private loadLocal(): void {
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      if (raw) {
        const parsed = JSON.parse(raw);
        if (parsed && typeof parsed === "object") this.records = parsed;
      }
    } catch {
      this.records = {};
    }
  }

  private saveLocal(): void {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(this.records));
    } catch {
      // Ignore storage quota errors
    }
  }

  public recordHumanEpisode(envId: string, mode: PlayMode, score: number, device: string): void {
    if (mode === "ai_duo" || !Number.isFinite(score)) return;
    const rec = this.records[envId] ? { ...this.records[envId] } : emptyRecord();
    const rounded = Math.round(score * 10) / 10;
    if (mode === "solo_ai") {
      rec.episodes1P += 1;
      rec.sum1P += rounded;
      rec.best1P = rec.best1P === null ? rounded : Math.max(rec.best1P, rounded);
    } else if (mode === "coop_2p") {
      rec.episodes2P += 1;
      rec.sum2P += rounded;
      rec.best2P = rec.best2P === null ? rounded : Math.max(rec.best2P, rounded);
    }
    rec.lastScore = rounded;
    rec.lastDevice = device;
    rec.updatedAt = new Date().toISOString();
    this.records[envId] = rec;
    this.saveLocal();
  }

  public getHumanBest(envId: string): number | null {
    const r = this.records[envId];
    if (!r) return null;
    if (r.best1P !== null && r.best2P !== null) return Math.max(r.best1P, r.best2P);
    return r.best1P ?? r.best2P;
  }

  public computeHns(envId: string): string {
    const ref = this.refs[envId];
    const hb = this.getHumanBest(envId);
    if (!ref || hb === null) return "—";
    const denom = Math.max(1, hb - ref.randomScore);
    const hns = ((ref.heuristicScore - ref.randomScore) / denom) * 100;
    return `${Math.round(hns)}%`;
  }

  public totalHumanEpisodes(): number {
    return Object.values(this.records).reduce((acc, r) => acc + r.episodes1P + r.episodes2P, 0);
  }

  public buildExportPayload(catalogOrder: Array<{ id: string; titleEn: string; titleZh: string }>): string {
    const games = catalogOrder.map((g) => {
      const ref = this.refs[g.id];
      const rec = this.records[g.id] ?? emptyRecord();
      const hb = this.getHumanBest(g.id);
      const mean1P = rec.episodes1P > 0 ? Math.round((rec.sum1P / rec.episodes1P) * 100) / 100 : null;
      const mean2P = rec.episodes2P > 0 ? Math.round((rec.sum2P / rec.episodes2P) * 100) / 100 : null;
      return {
        env_id: g.id,
        title_en: g.titleEn,
        title_zh: g.titleZh,
        jax_random_mean: ref?.randomScore ?? null,
        jax_heuristic_mean: ref?.heuristicScore ?? null,
        jax_steps_per_sec: ref?.stepsPerSec ?? null,
        human_1p_episodes: rec.episodes1P,
        human_1p_best: rec.best1P,
        human_1p_mean: mean1P,
        human_2p_episodes: rec.episodes2P,
        human_2p_best: rec.best2P,
        human_2p_mean: mean2P,
        human_best_overall: hb,
        heuristic_hns_pct: this.computeHns(g.id),
        last_input_device: rec.lastDevice,
        updated_at: rec.updatedAt || null,
      };
    });
    return JSON.stringify(
      {
        schema: "crucibles_human_baselines.v2",
        exported_at: new Date().toISOString(),
        total_games: games.length,
        total_human_episodes: this.totalHumanEpisodes(),
        games,
      },
      null,
      2,
    );
  }

  public triggerDownload(catalogOrder: Array<{ id: string; titleEn: string; titleZh: string }>): void {
    const json = this.buildExportPayload(catalogOrder);
    const blob = new Blob([json], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "crucibles_human_baselines.json";
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  public resetAll(): void {
    this.records = {};
    this.saveLocal();
  }

  public renderRowsHtml(
    catalog: Array<{ id: string; titleZh: string; titleEn: string; dimension: string; isPvp: boolean }>,
    lang: Lang,
  ): string {
    return catalog
      .map((g, i) => {
        const ref = this.refs[g.id];
        const rec = this.records[g.id];
        const hb = this.getHumanBest(g.id);
        const ep = rec ? rec.episodes1P + rec.episodes2P : 0;
        const sps = ref ? `${(ref.stepsPerSec / 1000).toFixed(0)}K/s` : "—";
        return `<tr>
          <td>${i + 1}</td>
          <td><strong>${lang === "zh" ? g.titleZh : g.titleEn}</strong><div class="mono-sub">${g.id}</div></td>
          <td><span class="dim-tag">${g.dimension}</span> <span class="mode-tag ${g.isPvp ? "pvp" : "coop"}">${g.isPvp ? "PvP" : "Co-op"}</span></td>
          <td class="num">${ref ? ref.randomScore.toFixed(1) : "—"}</td>
          <td class="num cyan">${ref ? ref.heuristicScore.toFixed(1) : "—"}</td>
          <td class="num gold">${hb !== null ? hb.toFixed(1) : (lang === "zh" ? "待人类挑战" : "Play to set")}</td>
          <td class="num">${ep}</td>
          <td class="num emerald">${this.computeHns(g.id)}</td>
          <td class="num muted">${sps}</td>
        </tr>`;
      })
      .join("");
  }
}
