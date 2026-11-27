import "./style.css";
import { sfx } from "./audio/sfx";
import { ArcadeEngine, GameId, HudSnapshot, isPvpGame, Lang, PlayMode } from "./render/arcadeCanvas";

declare global {
  interface Window {
    __CRUCIBLES_ARCADE__?: ArcadeEngine;
  }
}

interface MissionInfo {
  roleCoop: string;
  rolePvp: string;
  mission: Record<GameId, string>;
  controls: Record<GameId, string>;
}

const I18N: Record<Lang, Record<string, string>> = {
  zh: {
    brandSub: "Pure-JAX 多智能体内核 × PixiJS v8 街机实机大厅 · 3秒看懂点开即玩",
    sfxOn: "🔊 音效开启",
    sfxOff: "🔇 音效静音",
    bdgCoop: "🤝 双人合作",
    bdgPvp: "⚔️ 1v1 对战",
    wTitle: "传送带工坊 · 分拣熔炼",
    wDesc: "蓝矿进上机、红矿进下机！按空格拨开关防卡机，把切好的蓝红宝石塞进中央大炉合成金球，送入右侧舱口！",
    cTitle: "跨栏快递派对 · 隔墙传箱",
    cDesc: "你在左屋抓两种零件塞进打包台，把包裹放中间窗口递给右屋队友，踩下EMP踏板帮他关掉激光送到终点！",
    bTitle: "爆破竞技场 · 泡泡堂对决",
    bDesc: "红方是你的对手！边跑边按空格放定时炸弹，炸开木箱抢【多雷/加长火焰/加速】道具，用十字火封杀对手！",
    rTitle: "激光巡航 · 键鼠太空狗斗",
    rDesc: "鼠标指哪飞船转哪（或AD转向）+ W推进漂移，左键或空格发射激光炮，绕开5根掩体柱打空红方飞船血条！",
    tTitle: "轨道拖船 · 合力推陨石",
    tDesc: "鼠标或AD对准中央大陨石，W喷火推进、左键/空格氮气猛推，与AI队友左右合力把陨石顶进绿色跃迁门停稳！",
    fTitle: "迷雾战术 · 摸黑抢矿战",
    fDesc: "摸黑找晶矿按空格采集，背回左上基地自动入库得分！遇敌可按 J/左键激光、Shift/K闪现、Q/右键开护盾！",
    hudTime: "剩余时间",
    modeSoloCoop: "1P + 聪明AI队友",
    mode2pCoop: "2P 双人合作",
    modeAiCoop: "AI 合作演示",
    modeSoloPvp: "1P 挑战 AI 对手",
    mode2pPvp: "2P 同屏对战",
    modeAiPvp: "AI 巅峰对决",
    restart: "↻ 重开 (R)",
    rankCoop: "CO-OP COMPLETE · 合作班次结算",
    rankPvp: "MATCH FINISHED · 对战结算",
    playAgain: "再来一局 · PLAY AGAIN (R)",
    fusionTag: "黄金聚变核 (+25分)",
    relayTag: "放中间窗口递给队友 · 踩EMP关激光",
    blastTag: "炸箱 +5 · 捡道具 +15 · 炸翻对手直接获胜 (+50)",
    roversTag: "左键 / 空格 发射激光命中对手 (-2 HP, +25分)",
    tugTag: "将大陨石推入绿圈停稳读满进度条 (+100分)",
    fogTag: "背矿回左上基地自动入库 (+25/颗)",
  },
  en: {
    brandSub: "Pure-JAX MARL Kernel × PixiJS v8 Instant Arcade · Co-op & 1v1 PvP",
    sfxOn: "🔊 SFX ON",
    sfxOff: "🔇 MUTED",
    bdgCoop: "🤝 2P CO-OP",
    bdgPvp: "⚔️ 1v1 DUEL",
    wTitle: "Conveyor Workshop · Crystal Foundry",
    wDesc: "Blue ore top, Red ore bottom! Flip diverter switches with Space, fuse Blue+Red gems in the center furnace, deliver right!",
    cTitle: "Crossbar Couriers · Parcel Relay",
    cDesc: "Grab 2 parts on the left, pack at benches, pass across the center window, and step on EMP pad so your partner crosses safely!",
    bTitle: "Blast Arena · Bomberman Duel",
    bDesc: "1v1 vs Red! Drop bombs on the run with Space, smash crates for Bomb/Flame/Speed powerups, and trap your rival!",
    rTitle: "Raycast Rovers · Mouse-Aim Dogfight",
    rDesc: "Steer smoothly toward your mouse cursor (or A/D), thrust with W/Right-Click, and fire lasers with Left-Click/Space!",
    tTitle: "Orbital Tug · Zero-G Asteroid Push",
    tDesc: "Aim with mouse or A/D, thrust with W, boost with Click/Space—push the heavy asteroid together into the green Warp Gate!",
    fTitle: "Fog Tactics · Stealth Crystal Raid",
    fDesc: "Mine crystals in Fog-of-War (Space) and walk back to top-left base to auto-bank! Cast J/Click Laser, Shift Dash, Q Shield!",
    hudTime: "TIME LEFT",
    modeSoloCoop: "1P + Smart AI Partner",
    mode2pCoop: "2P Couch Co-op",
    modeAiCoop: "AI Co-op Watch",
    modeSoloPvp: "1P vs AI Rival",
    mode2pPvp: "2P Versus",
    modeAiPvp: "AI Duel Watch",
    restart: "↻ Restart (R)",
    rankCoop: "SHIFT COMPLETE · CO-OP RANK",
    rankPvp: "MATCH OVER · DUEL RESULT",
    playAgain: "PLAY AGAIN (R)",
    fusionTag: "Golden Fusion Core (+25)",
    relayTag: "Pass at Window · Step EMP to Disable Laser",
    blastTag: "Crate +5 · Powerup +15 · KO Rival (+50)",
    roversTag: "Click / Space Laser Hit (-2 HP, +25)",
    tugTag: "Hold Cargo Inside Green Warp Gate (+100)",
    fogTag: "Walk Back to Base to Auto-Bank (+25/gem)",
  },
};

const MISSIONS: Record<Lang, MissionInfo> = {
  zh: {
    roleCoop: "🤝 双人合作 · 🟦青圈是你 (红方是队友)",
    rolePvp: "⚔️ 1v1 对战 · 🟦青圈是你 vs 🟥红方对手",
    mission: {
      workshop:
        "玩法：走到【分流闸】旁按空格把错色矿石拨走（若切割机冒红叹号，靠近按空格修好）→ 拿切好的蓝宝石+红宝石塞进中央大圆炉 → 取出金球送进最右交货舱！",
      couriers:
        "玩法：你在左屋从货架拿 2 种不同零件塞进【打包台】→ 拿起包裹放到中间墙上的【中继窗】递给右屋队友 → 去踩左下【EMP踏板】帮队友关掉激光！",
      blast:
        "玩法：边走边按【空格】在脚下放定时炸弹（不会卡住脚步！）→ 立刻躲开十字火焰 → 炸碎木箱吃【多雷/加长火】道具，把红方对手炸出局即直接获胜！",
      rovers:
        "玩法：移动【鼠标】飞船自动朝准星丝滑转向（也可用 A/D）→ 按住【W 或右键】推进漂移 → 船头对准红方飞船按【左键或空格】发射激光打空他 10 点血！",
      tug:
        "玩法：你和黄色 AI 队友一起推中央的大陨石！用【鼠标或 A/D】对准陨石，按住【W】推进、【左键或空格】氮气加速，把陨石推进绿圈停稳读满 100%！",
      fog:
        "玩法：摸黑走到发光晶矿旁按【空格】挖矿（最多背3颗），走回左上角我方金库自动得分！遭遇红方敌人可按【J/左键】激光、【Shift/K】闪现2格、【Q/右键】开护盾！",
    },
    controls: {
      workshop: '<span><kbd>WASD</kbd> 移动</span><span><kbd>Space</kbd>/<kbd>E</kbd> 拿放·拨开关·修机器</span>',
      couriers: '<span><kbd>WASD</kbd> 移动</span><span><kbd>Space</kbd>/<kbd>E</kbd> 拿原料·打包·放中继窗</span>',
      blast: '<span><kbd>WASD</kbd> 走位</span><span><kbd>Space</kbd>/<kbd>左键</kbd> 边跑边放炸弹</span>',
      rovers: '<span><kbd>鼠标</kbd>/<kbd>AD</kbd> 瞄准</span><span><kbd>W</kbd>/<kbd>右键</kbd> 推进</span><span><kbd>左键</kbd>/<kbd>Space</kbd> 激光炮</span>',
      tug: '<span><kbd>鼠标</kbd>/<kbd>AD</kbd> 转向</span><span><kbd>W</kbd>/<kbd>右键</kbd> 推进</span><span><kbd>左键</kbd>/<kbd>Space</kbd> 氮气强推</span>',
      fog: '<span><kbd>WASD</kbd> 移动</span><span><kbd>Space</kbd> 采矿</span><span><kbd>J</kbd>/<kbd>左键</kbd> 激光</span><span><kbd>Shift</kbd> 闪现</span><span><kbd>Q</kbd>/<kbd>右键</kbd> 护盾</span>',
    },
  },
  en: {
    roleCoop: "🤝 CO-OP TEAM · 🟦 Cyan is YOU (Partner is AI)",
    rolePvp: "⚔️ 1v1 VERSUS · 🟦 Cyan YOU vs 🟥 Red RIVAL",
    mission: {
      workshop:
        "How to Play: Press [Space] at Diverter Gates so wrong-color ore doesn't jam Cutters → Put 1 Blue + 1 Red cut gem into center Infuser → Deliver Golden Core right!",
      couriers:
        "How to Play: Grab 2 parts from left shelves → Pack at Bench → Place parcel on center Window for your right-side partner → Step on EMP Pad to disable lasers!",
      blast:
        "How to Play: Press [Space] while moving to drop ticking bombs → Dodge cross flames → Smash crates for Bomb/Flame upgrades and KO your Red rival!",
      rovers:
        "How to Play: Move [Mouse] to aim ship nose (or A/D) → Hold [W / Right-Click] to thrust → Press [Left-Click / Space] to fire lasers and deplete Rival HP!",
      tug:
        "How to Play: Steer with [Mouse or A/D], thrust with [W], boost with [Click/Space] → Push the heavy asteroid with your partner into the green Warp Gate!",
      fog:
        "How to Play: Press [Space] next to crystals to mine (max 3), walk back to top-left Vault to auto-bank! Fight Rival with [J/Click] Laser, [Shift] Dash, [Q/R-Click] Shield!",
    },
    controls: {
      workshop: '<span><kbd>WASD</kbd> Move</span><span><kbd>Space</kbd> Pick/Drop/Switch/Fix</span>',
      couriers: '<span><kbd>WASD</kbd> Move</span><span><kbd>Space</kbd> Grab/Pack/Relay</span>',
      blast: '<span><kbd>WASD</kbd> Move</span><span><kbd>Space</kbd>/<kbd>Click</kbd> Drop Bomb</span>',
      rovers: '<span><kbd>Mouse</kbd>/<kbd>AD</kbd> Aim</span><span><kbd>W</kbd>/<kbd>R-Click</kbd> Thrust</span><span><kbd>Click</kbd>/<kbd>Space</kbd> Fire</span>',
      tug: '<span><kbd>Mouse</kbd>/<kbd>AD</kbd> Steer</span><span><kbd>W</kbd>/<kbd>R-Click</kbd> Thrust</span><span><kbd>Click</kbd>/<kbd>Space</kbd> Boost</span>',
      fog: '<span><kbd>WASD</kbd> Move</span><span><kbd>Space</kbd> Mine</span><span><kbd>J</kbd>/<kbd>Click</kbd> Laser</span><span><kbd>Shift</kbd> Dash</span><span><kbd>Q</kbd> Shield</span>',
    },
  },
};

async function bootstrap(): Promise<void> {
  const host = document.getElementById("pixi-host")!;

  const gameCards: Record<GameId, HTMLElement> = {
    workshop: document.getElementById("card-workshop")!,
    couriers: document.getElementById("card-couriers")!,
    blast: document.getElementById("card-blast")!,
    rovers: document.getElementById("card-rovers")!,
    tug: document.getElementById("card-tug")!,
    fog: document.getElementById("card-fog")!,
  };

  const gameGuides: Record<GameId, HTMLElement> = {
    workshop: document.getElementById("guide-workshop")!,
    couriers: document.getElementById("guide-couriers")!,
    blast: document.getElementById("guide-blast")!,
    rovers: document.getElementById("guide-rovers")!,
    tug: document.getElementById("guide-tug")!,
    fog: document.getElementById("guide-fog")!,
  };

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
  const lblMissionText = document.getElementById("lbl-mission-text")!;
  const lblControls = document.getElementById("lbl-controls")!;

  const rankModal = document.getElementById("rank-modal")!;
  const lblRankEyebrow = document.getElementById("lbl-rank-eyebrow")!;
  const valRankLetter = document.getElementById("val-rank-letter")!;
  const valRankVerdict = document.getElementById("val-rank-verdict")!;
  const lblFinalScore = document.getElementById("lbl-final-score")!;
  const valFinalScore = document.getElementById("val-final-score")!;
  const lblFinalDeliv = document.getElementById("lbl-final-deliv")!;
  const valFinalDeliv = document.getElementById("val-final-deliv")!;

  const skAttack = document.getElementById("sk-attack")!;
  const skDash = document.getElementById("sk-dash")!;
  const skShield = document.getElementById("sk-shield")!;
  const cdAttack = document.getElementById("cd-attack")!;
  const cdDash = document.getElementById("cd-dash")!;
  const cdShield = document.getElementById("cd-shield")!;

  const btnSfx = document.getElementById("btn-sfx")!;
  const btnLang = document.getElementById("btn-lang")!;
  const btnRestart = document.getElementById("btn-restart")!;
  const btnPlayAgain = document.getElementById("btn-play-again")!;
  const modeBtns = Array.from(document.querySelectorAll<HTMLButtonElement>(".seg-btn"));

  let lang: Lang = "zh";

  const refreshContextualCopy = (gid: GameId) => {
    const t = I18N[lang];
    const m = MISSIONS[lang];
    const pvp = isPvpGame(gid);

    document.getElementById("btn-mode-solo")!.textContent = pvp ? t.modeSoloPvp : t.modeSoloCoop;
    document.getElementById("btn-mode-2p")!.textContent = pvp ? t.mode2pPvp : t.mode2pCoop;
    document.getElementById("btn-mode-ai")!.textContent = pvp ? t.modeAiPvp : t.modeAiCoop;

    lblRolePill.textContent = pvp ? m.rolePvp : m.roleCoop;
    lblRolePill.className = `role-pill ${pvp ? "pvp" : "coop"}`;
    lblMissionText.textContent = m.mission[gid];
    lblControls.innerHTML = m.controls[gid];
  };

  const onHud = (snap: HudSnapshot) => {
    const t = I18N[lang];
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

    // Update Fog Tactics live cooldown pills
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
      lblRankEyebrow.textContent = snap.isPvp ? t.rankPvp : t.rankCoop;
      valRankLetter.textContent = snap.rank;
      valRankLetter.style.fontSize = snap.rank.length > 1 ? "2.15rem" : "3.6rem";
      valRankVerdict.textContent = snap.verdictText;
      lblFinalScore.textContent = snap.finalLeftLabel;
      valFinalScore.textContent = snap.finalLeftValue;
      lblFinalDeliv.textContent = snap.finalRightLabel;
      valFinalDeliv.textContent = snap.finalRightValue;
    } else {
      rankModal.classList.add("hidden");
    }
  };

  const engine = new ArcadeEngine(host, onHud);
  await engine.init();
  window.__CRUCIBLES_ARCADE__ = engine;

  const activateGameUI = (gid: GameId, mode?: PlayMode) => {
    const allGames: GameId[] = ["workshop", "couriers", "blast", "rovers", "tug", "fog"];
    for (const g of allGames) {
      gameCards[g]?.classList.toggle("active", g === gid);
      gameGuides[g]?.classList.toggle("hidden", g !== gid);
    }
    refreshContextualCopy(gid);
    engine.selectGame(gid, mode);
    if (mode) {
      for (const b of modeBtns) {
        b.classList.toggle("active", b.dataset.mode === mode);
      }
    }
  };

  // Interactive Fog Skill Buttons
  document.querySelectorAll<HTMLButtonElement>(".skill-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const act = Number(btn.dataset.fogAct || "0");
      if (act > 0) engine.triggerFogSkill(act);
    });
  });

  const params = new URLSearchParams(window.location.search);
  const qGame = params.get("game") as GameId | null;
  const qMode = params.get("mode") as PlayMode | null;

  const validGames: GameId[] = ["workshop", "couriers", "blast", "rovers", "tug", "fog"];
  if (qGame && validGames.includes(qGame)) {
    const initMode: PlayMode =
      qMode === "ai_duo" || qMode === "coop_2p" || qMode === "solo_ai" ? qMode : "solo_ai";
    activateGameUI(qGame, initMode);
  } else {
    refreshContextualCopy("workshop");
  }

  for (const gid of validGames) {
    gameCards[gid]?.addEventListener("click", () => activateGameUI(gid));
  }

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

    for (const id of ["bdg-workshop", "bdg-couriers", "bdg-tug"]) {
      document.getElementById(id)!.textContent = t.bdgCoop;
    }
    for (const id of ["bdg-blast", "bdg-rovers", "bdg-fog"]) {
      document.getElementById(id)!.textContent = t.bdgPvp;
    }

    document.getElementById("lbl-w-title")!.textContent = t.wTitle;
    document.getElementById("lbl-w-desc")!.textContent = t.wDesc;
    document.getElementById("lbl-c-title")!.textContent = t.cTitle;
    document.getElementById("lbl-c-desc")!.textContent = t.cDesc;
    document.getElementById("lbl-b-title")!.textContent = t.bTitle;
    document.getElementById("lbl-b-desc")!.textContent = t.bDesc;
    document.getElementById("lbl-r-title")!.textContent = t.rTitle;
    document.getElementById("lbl-r-desc")!.textContent = t.rDesc;
    document.getElementById("lbl-t-title")!.textContent = t.tTitle;
    document.getElementById("lbl-t-desc")!.textContent = t.tDesc;
    document.getElementById("lbl-f-title")!.textContent = t.fTitle;
    document.getElementById("lbl-f-desc")!.textContent = t.fDesc;

    document.getElementById("lbl-hud-time")!.textContent = t.hudTime;
    btnRestart.textContent = t.restart;
    btnPlayAgain.textContent = t.playAgain;

    document.getElementById("lbl-fusion-tag")!.textContent = t.fusionTag;
    document.getElementById("lbl-relay-tag")!.textContent = t.relayTag;
    document.getElementById("lbl-blast-tag")!.textContent = t.blastTag;
    document.getElementById("lbl-rovers-tag")!.textContent = t.roversTag;
    document.getElementById("lbl-t-tag") && (document.getElementById("lbl-t-tag")!.textContent = t.tugTag);
    document.getElementById("lbl-tug-tag")!.textContent = t.tugTag;
    document.getElementById("lbl-fog-tag")!.textContent = t.fogTag;

    refreshContextualCopy(engine.gameId);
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
