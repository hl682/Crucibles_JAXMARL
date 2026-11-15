import "./style.css";
import { sfx } from "./audio/sfx";
import { ArcadeEngine, GameId, HudSnapshot, Lang, PlayMode } from "./render/arcadeCanvas";

declare global {
  interface Window {
    __CRUCIBLES_ARCADE__?: ArcadeEngine;
  }
}

const I18N: Record<Lang, Record<string, string>> = {
  zh: {
    brandSub: "Pure-JAX 多智能体内核 × PixiJS v8 街机实机大厅 · 点开即玩",
    sfxOn: "🔊 音效开启",
    sfxOff: "🔇 音效静音",
    wTitle: "传送带工坊 · 晶核熔炉",
    wDesc:
      "对标 shapez.io 立体物流合作：扳动分流闸剔除异色原矿、排障切割机，双人向中央棱镜炉投入蓝红切面宝石合成黄金聚变核！",
    cTitle: "跨栏快递派对 · 极速接力",
    cDesc:
      "对标胡闹厨房爽快分工：左区抓取双原料封装彩带快递箱，经中继台递给右区拍档，踩下 EMP 护盾闪避巡逻无人机冲刺投递！",
    hudScore: "SCORE 得分",
    hudCombo: "COMBO 连击",
    hudDeliv: "DELIVERED 交付",
    hudTime: "SHIFT 倒计时",
    modeSolo: "1P + 聪明AI拍档",
    mode2p: "2P 双人同屏",
    modeAi: "AI 双核观战",
    restart: "↻ 重开 (R)",
    rankEyebrow: "SHIFT COMPLETE · 本局结算",
    finalScore: "总得分",
    finalDeliv: "完成订单",
    playAgain: "再来一局 · PLAY AGAIN (R)",
    fusionTag: "黄金聚变核 (+25)",
    relayTag: "中台接力 · EMP 护盾跨栏",
    controls:
      '<span><kbd>WASD</kbd> 移动</span><span><kbd>Space</kbd>/<kbd>E</kbd> 拿放·交互·扳道</span><span class="p2-hint">2P: <kbd>↑↓←→</kbd> + <kbd>Enter</kbd></span>',
  },
  en: {
    brandSub: "Pure-JAX MARL Kernel × PixiJS v8 Instant Co-op Arcade · Zero Backend",
    sfxOn: "🔊 SFX ON",
    sfxOff: "🔇 MUTED",
    wTitle: "Conveyor Workshop · Crystal Foundry",
    wDesc:
      "shapez.io-style co-op logistics: flip diverter gates to sort mixed ore, clear cutter jams, and fuse Cobalt + Ruby gems into Golden Fusion Cores!",
    cTitle: "Crossbar Couriers · Turbo Relay",
    cDesc:
      "Overcooked-style party relay: pack component pairs on the left, pass parcels across the Relay Counter, trigger EMP pads, and dodge sweep drones!",
    hudScore: "SCORE",
    hudCombo: "COMBO",
    hudDeliv: "DELIVERED",
    hudTime: "SHIFT TIMER",
    modeSolo: "1P + Smart AI",
    mode2p: "2P Couch Co-op",
    modeAi: "AI Duo Watch",
    restart: "↻ Restart (R)",
    rankEyebrow: "SHIFT COMPLETE · FINAL RANK",
    finalScore: "Total Score",
    finalDeliv: "Deliveries",
    playAgain: "PLAY AGAIN (R)",
    fusionTag: "Fusion Core (+25)",
    relayTag: "Relay Counter · EMP Safe Gate",
    controls:
      '<span><kbd>WASD</kbd> Move</span><span><kbd>Space</kbd>/<kbd>E</kbd> Grab / Interact / Flip</span><span class="p2-hint">2P: <kbd>Arrows</kbd> + <kbd>Enter</kbd></span>',
  },
};

async function bootstrap(): Promise<void> {
  const host = document.getElementById("pixi-host")!;
  const cardWorkshop = document.getElementById("card-workshop")!;
  const cardCouriers = document.getElementById("card-couriers")!;
  const guideWorkshop = document.getElementById("guide-workshop")!;
  const guideCouriers = document.getElementById("guide-couriers")!;

  const valScore = document.getElementById("val-score")!;
  const valCombo = document.getElementById("val-combo")!;
  const valDeliv = document.getElementById("val-deliv")!;
  const valTime = document.getElementById("val-time")!;
  const boxTimer = document.getElementById("box-timer")!;
  const valStatus = document.getElementById("val-status")!;

  const rankModal = document.getElementById("rank-modal")!;
  const valRankLetter = document.getElementById("val-rank-letter")!;
  const valFinalScore = document.getElementById("val-final-score")!;
  const valFinalDeliv = document.getElementById("val-final-deliv")!;

  const btnSfx = document.getElementById("btn-sfx")!;
  const btnLang = document.getElementById("btn-lang")!;
  const btnRestart = document.getElementById("btn-restart")!;
  const btnPlayAgain = document.getElementById("btn-play-again")!;
  const modeBtns = Array.from(document.querySelectorAll<HTMLButtonElement>(".seg-btn"));

  let lang: Lang = "zh";

  const onHud = (snap: HudSnapshot) => {
    valScore.textContent = String(snap.score);
    valCombo.textContent = `x${Math.max(1, snap.combo + 1)}`;
    valDeliv.textContent = String(snap.deliveries);
    valTime.textContent = `${snap.secondsLeft}s`;
    valStatus.textContent = snap.statusTag;

    boxTimer.classList.toggle("urgent", snap.secondsLeft <= 10 && !snap.done);

    if (snap.done) {
      rankModal.classList.remove("hidden");
      valRankLetter.textContent = snap.rank;
      valFinalScore.textContent = String(snap.score);
      valFinalDeliv.textContent = String(snap.deliveries);
    } else {
      rankModal.classList.add("hidden");
    }
  };

  const engine = new ArcadeEngine(host, onHud);
  await engine.init();
  window.__CRUCIBLES_ARCADE__ = engine;

  // Check URL query params (useful for direct deep-linking or automated video capture!)
  const params = new URLSearchParams(window.location.search);
  const qGame = params.get("game");
  const qMode = params.get("mode");

  const activateGameUI = (gid: GameId, mode?: PlayMode) => {
    cardWorkshop.classList.toggle("active", gid === "workshop");
    cardCouriers.classList.toggle("active", gid === "couriers");
    guideWorkshop.classList.toggle("hidden", gid !== "workshop");
    guideCouriers.classList.toggle("hidden", gid !== "couriers");
    engine.selectGame(gid, mode);
    if (mode) {
      for (const b of modeBtns) {
        b.classList.toggle("active", b.dataset.mode === mode);
      }
    }
  };

  if (qGame === "couriers" || qGame === "workshop") {
    const initMode: PlayMode =
      qMode === "ai_duo" || qMode === "coop_2p" || qMode === "solo_ai" ? qMode : "solo_ai";
    activateGameUI(qGame, initMode);
  }

  cardWorkshop.addEventListener("click", () => activateGameUI("workshop"));
  cardCouriers.addEventListener("click", () => activateGameUI("couriers"));

  for (const btn of modeBtns) {
    btn.addEventListener("click", () => {
      const m = btn.dataset.mode as PlayMode;
      for (const b of modeBtns) b.classList.toggle("active", b === btn);
      engine.setMode(m);
    });
  }

  btnRestart.addEventListener("click", () => engine.restart());
  btnPlayAgain.addEventListener("click", () => engine.restart());

  const applyLang = () => {
    const t = I18N[lang];
    document.getElementById("lbl-brand-sub")!.textContent = t.brandSub;
    btnSfx.textContent = sfx.muted ? t.sfxOff : t.sfxOn;
    document.getElementById("lbl-w-title")!.textContent = t.wTitle;
    document.getElementById("lbl-w-desc")!.textContent = t.wDesc;
    document.getElementById("lbl-c-title")!.textContent = t.cTitle;
    document.getElementById("lbl-c-desc")!.textContent = t.cDesc;
    document.getElementById("lbl-hud-score")!.textContent = t.hudScore;
    document.getElementById("lbl-hud-combo")!.textContent = t.hudCombo;
    document.getElementById("lbl-hud-deliv")!.textContent = t.hudDeliv;
    document.getElementById("lbl-hud-time")!.textContent = t.hudTime;
    document.getElementById("btn-mode-solo")!.textContent = t.modeSolo;
    document.getElementById("btn-mode-2p")!.textContent = t.mode2p;
    document.getElementById("btn-mode-ai")!.textContent = t.modeAi;
    btnRestart.textContent = t.restart;
    document.getElementById("lbl-rank-eyebrow")!.textContent = t.rankEyebrow;
    document.getElementById("lbl-final-score")!.textContent = t.finalScore;
    document.getElementById("lbl-final-deliv")!.textContent = t.finalDeliv;
    btnPlayAgain.textContent = t.playAgain;
    document.getElementById("lbl-fusion-tag")!.textContent = t.fusionTag;
    document.getElementById("lbl-relay-tag")!.textContent = t.relayTag;
    document.getElementById("lbl-controls")!.innerHTML = t.controls;
    engine.setLang(lang);
  };

  btnSfx.addEventListener("click", () => {
    const muted = sfx.toggleMute();
    btnSfx.textContent = muted ? I18N[lang].sfxOff : I18N[lang].sfxOn;
  });

  btnLang.addEventListener("click", () => {
    lang = lang === "zh" ? "en" : "zh";
    applyLang();
  });

  applyLang();
}

void bootstrap();
