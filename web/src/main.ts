import "./style.css";
import { sfx } from "./audio/sfx";
import { HumanBaselineStore } from "./baseline/humanBaseline";
import { CatalogEntry, FilterCategory, GAME_CATALOG } from "./catalog/gameCatalog";
import type { Lang, PlayMode } from "./games/types";
import { UnifiedArcadeEngine, UnifiedHudSnapshot } from "./render/unifiedEngine";

declare global {
  interface Window {
    __CRUCIBLES_ARCADE__?: UnifiedArcadeEngine;
    __CRUCIBLES_BASELINES__?: HumanBaselineStore;
  }
}

const DIM_LABELS: Record<string, { zh: string; en: string }> = {
  "2D": { zh: "2D PixiJS", en: "2D PixiJS" },
  "2.5D": { zh: "2.5D Blender+PixiJS", en: "2.5D Blender+PixiJS" },
  FPV: { zh: "第一人称 3D Raycast", en: "FPV 3D Raycast" },
  "3D": { zh: "真 3D Three.js + GLB", en: "True-3D Three.js + GLB" },
};

async function bootstrap(): Promise<void> {
  const host = document.getElementById("pixi-host")!;
  const gameGrid = document.getElementById("game-grid")!;
  const filterTabs = Array.from(document.querySelectorAll<HTMLButtonElement>(".tab-btn"));
  const searchInput = document.getElementById("search-games") as HTMLInputElement;

  const boxM1 = document.getElementById("box-m1")!;
  const boxM2 = document.getElementById("box-m2")!;
  const lblM1 = document.getElementById("lbl-hud-score")!;
  const lblM2 = document.getElementById("lbl-hud-combo")!;
  const lblM3 = document.getElementById("lbl-hud-deliv")!;
  const valScore = document.getElementById("val-score")!;
  const valCombo = document.getElementById("val-combo")!;
  const valDeliv = document.getElementById("val-deliv")!;
  const valTime = document.getElementById("val-time")!;
  const boxTimer = document.getElementById("box-timer")!;
  const valStatus = document.getElementById("val-status")!;

  const lblRolePill = document.getElementById("lbl-role-pill")!;
  const lblDimPill = document.getElementById("lbl-dim-pill")!;
  const lblMissionText = document.getElementById("lbl-mission-text")!;
  const lblControls = document.getElementById("lbl-controls")!;
  const guideFog = document.getElementById("guide-fog")!;

  const skAttack = document.getElementById("sk-attack")!;
  const skDash = document.getElementById("sk-dash")!;
  const skShield = document.getElementById("sk-shield")!;
  const cdAttack = document.getElementById("cd-attack")!;
  const cdDash = document.getElementById("cd-dash")!;
  const cdShield = document.getElementById("cd-shield")!;

  const rankModal = document.getElementById("rank-modal")!;
  const lblRankEyebrow = document.getElementById("lbl-rank-eyebrow")!;
  const valRankLetter = document.getElementById("val-rank-letter")!;
  const valRankVerdict = document.getElementById("val-rank-verdict")!;
  const lblFinalScore = document.getElementById("lbl-final-score")!;
  const valFinalScore = document.getElementById("val-final-score")!;
  const lblFinalDeliv = document.getElementById("lbl-final-deliv")!;
  const valFinalDeliv = document.getElementById("val-final-deliv")!;
  const lblBaselineNote = document.getElementById("lbl-baseline-note")!;

  const lblGamepad = document.getElementById("lbl-gamepad-pill")!;
  const btnSfx = document.getElementById("btn-sfx")!;
  const btnLang = document.getElementById("btn-lang")!;
  const btnRestart = document.getElementById("btn-restart")!;
  const btnPlayAgain = document.getElementById("btn-play-again")!;
  const modeBtns = Array.from(document.querySelectorAll<HTMLButtonElement>(".seg-btn"));

  const btnBaselines = document.getElementById("btn-baselines")!;
  const blModal = document.getElementById("baseline-modal")!;
  const btnBlClose = document.getElementById("btn-bl-close")!;
  const btnBlExport = document.getElementById("btn-bl-export")!;
  const btnBlReset = document.getElementById("btn-bl-reset")!;
  const blTbody = document.getElementById("baseline-tbody")!;
  const lblBlSummary = document.getElementById("lbl-bl-summary")!;

  let lang: Lang = "zh";
  let activeCategory: FilterCategory = "all";
  let searchQuery = "";

  const baselines = new HumanBaselineStore();
  await baselines.loadServerBaselines();
  window.__CRUCIBLES_BASELINES__ = baselines;

  const refreshGamepadPill = (count: number) => {
    lblGamepad.classList.toggle("connected", count > 0);
    lblGamepad.textContent =
      lang === "zh"
        ? count > 0 ? `🎮 手柄已连 (${count})` : "🎮 手柄: 即插即用"
        : count > 0 ? `🎮 Pads: ${count}` : "🎮 Gamepad Ready";
  };

  const refreshBaselineTable = () => {
    blTbody.innerHTML = baselines.renderRowsHtml(GAME_CATALOG, lang);
    const total = baselines.totalHumanEpisodes();
    lblBlSummary.textContent =
      lang === "zh"
        ? `已记录 ${total} 局真人实测（覆盖 32 款双人 Pure-JAX 环境）`
        : `${total} human episodes logged across 32 Pure-JAX environments`;
  };

  const refreshContextualCopy = (entry: CatalogEntry) => {
    const zh = lang === "zh";
    const pvp = entry.isPvp;
    document.getElementById("btn-mode-solo")!.textContent = pvp
      ? zh ? "1P 挑战 AI 对手" : "1P vs AI Rival"
      : zh ? "1P + 聪明AI队友" : "1P + Smart AI";
    document.getElementById("btn-mode-2p")!.textContent = pvp
      ? zh ? "2P 同屏对战" : "2P Versus"
      : zh ? "2P 双人合作" : "2P Co-op";
    document.getElementById("btn-mode-ai")!.textContent = pvp
      ? zh ? "AI 巅峰对决" : "AI Duel Watch"
      : zh ? "AI 合作演示" : "AI Co-op Watch";

    lblRolePill.textContent = pvp
      ? zh ? "⚔️ 1v1 对战 · 🟦青方是你 vs 🟥红方对手" : "⚔️ 1v1 DUEL · 🟦 Cyan YOU vs 🟥 Red RIVAL"
      : zh ? "🤝 双人合作 · 🟦青方是你 + 队友协作" : "🤝 2P CO-OP · 🟦 Cyan YOU + Partner";
    lblRolePill.className = `role-pill ${pvp ? "pvp" : "coop"}`;

    const dimInfo = DIM_LABELS[entry.dimension] ?? { zh: entry.dimension, en: entry.dimension };
    lblDimPill.textContent = zh ? dimInfo.zh : dimInfo.en;
    lblDimPill.className = `dim-pill dim-${entry.dimension.toLowerCase().replace(".", "")}`;

    lblMissionText.textContent = zh ? entry.missionZh : entry.missionEn;
    lblControls.innerHTML = zh ? entry.controlsZh : entry.controlsEn;
    guideFog.classList.toggle("hidden", entry.flagshipKey !== "fog");
  };

  const renderCatalogGrid = (activeId: string) => {
    const q = searchQuery.trim().toLowerCase();
    const list = GAME_CATALOG.filter((e) => {
      if (activeCategory === "coop" && e.isPvp) return false;
      if (activeCategory === "pvp" && !e.isPvp) return false;
      if (
        activeCategory !== "all" &&
        activeCategory !== "coop" &&
        activeCategory !== "pvp" &&
        e.category !== activeCategory
      ) {
        return false;
      }
      if (!q) return true;
      return (
        e.id.toLowerCase().includes(q) ||
        e.titleZh.toLowerCase().includes(q) ||
        e.titleEn.toLowerCase().includes(q) ||
        e.dimension.toLowerCase().includes(q) ||
        e.descZh.toLowerCase().includes(q)
      );
    });

    const zh = lang === "zh";
    gameGrid.innerHTML = list
      .map((e) => {
        const ref = baselines.refs[e.id];
        const sps = ref ? `${(ref.stepsPerSec / 1000).toFixed(0)}K/s` : e.defaultSps;
        const hb = baselines.getHumanBest(e.id);
        return `<article class="mini-card ${e.id === activeId ? "active" : ""}" data-game="${e.id}" tabindex="0">
          <div class="mini-icon-wrap">
            <img src="${e.iconSprite}" alt="" loading="lazy" />
            <span class="mini-dim dim-${e.dimension.toLowerCase().replace(".", "")}">${e.dimension}</span>
          </div>
          <div class="mini-body">
            <div class="mini-head">
              <h3>${zh ? e.titleZh : e.titleEn}</h3>
              <span class="mini-mode ${e.isPvp ? "pvp" : "coop"}">${e.isPvp ? "1v1" : zh ? "合作" : "Co-op"}</span>
            </div>
            <p>${zh ? e.descZh : e.descEn}</p>
            <div class="mini-foot">
              <span class="mini-sps">⚡ ${sps}</span>
              ${hb !== null ? `<span class="mini-hb">🏆 ${hb.toFixed(0)}</span>` : ""}
            </div>
          </div>
        </article>`;
      })
      .join("");

    gameGrid.querySelectorAll<HTMLElement>(".mini-card").forEach((card) => {
      card.addEventListener("click", () => {
        const id = card.dataset.game!;
        activateGame(id);
      });
    });
  };

  const onHud = (snap: UnifiedHudSnapshot) => {
    const zh = lang === "zh";
    lblM1.textContent = snap.m1Label;
    valScore.textContent = snap.m1Value;
    valScore.className = `metric-val ${snap.m1Color}`;

    lblM2.textContent = snap.m2Label;
    valCombo.textContent = snap.m2Value;
    valCombo.className = `metric-val ${snap.m2Color}`;

    lblM3.textContent = snap.m3Label;
    valDeliv.textContent = snap.m3Value;
    valDeliv.className = `metric-val ${snap.m3Color}`;

    boxM1.classList.toggle("p1-box", snap.isPvp);
    boxM2.classList.toggle("p2-box", snap.isPvp);
    valTime.textContent = `${snap.secondsLeft}s`;
    valStatus.textContent = snap.statusTag;
    boxTimer.classList.toggle("urgent", snap.secondsLeft <= 10 && !snap.done);

    if (snap.fogCooldowns) {
      const { attackCd, dashCd, shieldCd } = snap.fogCooldowns;
      skAttack.classList.toggle("on-cd", attackCd > 0);
      cdAttack.textContent = attackCd > 0 ? `${attackCd}` : zh ? "就绪" : "RDY";
      skDash.classList.toggle("on-cd", dashCd > 0);
      cdDash.textContent = dashCd > 0 ? `${dashCd}` : zh ? "就绪" : "RDY";
      skShield.classList.toggle("on-cd", shieldCd > 0);
      cdShield.textContent = shieldCd > 0 ? `${shieldCd}` : zh ? "就绪" : "RDY";
    }

    if (snap.done) {
      rankModal.classList.remove("hidden");
      lblRankEyebrow.textContent = snap.isPvp
        ? zh ? "MATCH FINISHED · 对战结算" : "MATCH OVER · DUEL RESULT"
        : zh ? "CO-OP COMPLETE · 合作结算" : "SHIFT COMPLETE · CO-OP RANK";
      valRankLetter.textContent = snap.rank;
      valRankLetter.style.fontSize = snap.rank.length > 1 ? "2.15rem" : "3.6rem";
      valRankVerdict.textContent = snap.verdictText;
      lblFinalScore.textContent = snap.finalLeftLabel;
      valFinalScore.textContent = snap.finalLeftValue;
      lblFinalDeliv.textContent = snap.finalRightLabel;
      valFinalDeliv.textContent = snap.finalRightValue;
      lblBaselineNote.textContent =
        snap.mode === "ai_duo"
          ? zh ? "AI 演示局不计入人类基线" : "AI Demo (not logged to Human Baseline)"
          : zh ? "✅ 已自动写入人类基线记录 (可点击顶部 📊 导出 JSON)" : "✅ Logged to Human Baseline (Export via 📊)";
    } else {
      rankModal.classList.add("hidden");
    }
  };

  const engine = new UnifiedArcadeEngine(
    host,
    onHud,
    (envId, mode, score, device) => {
      baselines.recordHumanEpisode(envId, mode, score, device);
      renderCatalogGrid(engine.activeEntry.id);
    },
    (count) => refreshGamepadPill(count),
  );
  await engine.init();
  window.__CRUCIBLES_ARCADE__ = engine;

  const activateGame = (envId: string, mode?: PlayMode) => {
    engine.selectGame(envId, mode);
    refreshContextualCopy(engine.activeEntry);
    renderCatalogGrid(engine.activeEntry.id);
    if (mode) {
      for (const b of modeBtns) b.classList.toggle("active", b.dataset.mode === mode);
    }
  };

  // Category filter tabs & search
  for (const tab of filterTabs) {
    tab.addEventListener("click", () => {
      activeCategory = (tab.dataset.cat as FilterCategory) || "all";
      for (const t of filterTabs) t.classList.toggle("active", t === tab);
      renderCatalogGrid(engine.activeEntry.id);
    });
  }
  searchInput.addEventListener("input", () => {
    searchQuery = searchInput.value;
    renderCatalogGrid(engine.activeEntry.id);
  });

  // Fog skill deck buttons
  document.querySelectorAll<HTMLButtonElement>(".skill-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const act = Number(btn.dataset.fogAct || "0");
      if (act > 0) engine.triggerFogSkill(act);
    });
  });

  // Play mode buttons
  for (const btn of modeBtns) {
    btn.addEventListener("click", () => {
      const m = btn.dataset.mode as PlayMode;
      for (const b of modeBtns) b.classList.toggle("active", b === btn);
      engine.setMode(m);
    });
  }

  btnRestart.addEventListener("click", () => { sfx.unlock(); engine.restart(); });
  btnPlayAgain.addEventListener("click", () => { sfx.unlock(); engine.restart(); });

  btnSfx.addEventListener("click", () => {
    sfx.enabled = !sfx.enabled;
    btnSfx.textContent = sfx.enabled
      ? lang === "zh" ? "🔊 音效开启" : "🔊 SFX ON"
      : lang === "zh" ? "🔇 音效静音" : "🔇 MUTED";
  });

  btnLang.addEventListener("click", () => {
    lang = lang === "zh" ? "en" : "zh";
    engine.setLang(lang);
    document.getElementById("lbl-brand-sub")!.textContent =
      lang === "zh"
        ? "32款双人 Pure-JAX 环境 · 2D / 2.5D / 第一人称 Raycast / Three.js 3D · 键鼠 + 双手柄可玩 + 人类基线标定"
        : "32 Two-Player Pure-JAX Envs · 2D / 2.5D / FPV Raycast / Three.js 3D · Keyboard+Mouse+Dual Gamepad + Human Baselines";
    btnBaselines.textContent = lang === "zh" ? "📊 人类基线 (32)" : "📊 Human Baselines (32)";
    btnRestart.textContent = lang === "zh" ? "↻ 重开 (R)" : "↻ Restart (R)";
    refreshGamepadPill(engine.connectedGamepads);
    refreshContextualCopy(engine.activeEntry);
    renderCatalogGrid(engine.activeEntry.id);
  });

  // Human Baseline Modal controls
  btnBaselines.addEventListener("click", () => {
    refreshBaselineTable();
    blModal.classList.remove("hidden");
  });
  btnBlClose.addEventListener("click", () => blModal.classList.add("hidden"));
  blModal.addEventListener("click", (e) => {
    if (e.target === blModal) blModal.classList.add("hidden");
  });
  btnBlExport.addEventListener("click", () => baselines.triggerDownload(GAME_CATALOG));
  btnBlReset.addEventListener("click", () => {
    baselines.resetAll();
    refreshBaselineTable();
    renderCatalogGrid(engine.activeEntry.id);
  });

  // Initial render
  refreshGamepadPill(0);
  refreshContextualCopy(engine.activeEntry);
  renderCatalogGrid(engine.activeEntry.id);
}

bootstrap().catch((err) => console.error("[Crucibles Arcade] Failed to start:", err));
