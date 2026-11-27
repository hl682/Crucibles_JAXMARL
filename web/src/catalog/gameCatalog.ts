/**
 * Unified 32-Game Catalog for Crucibles_JAXMARL v2 Arcade:
 * 6 Flagship Games + 26 Multi-Paradigm Pack Games = 32 2-Player Pure-JAX Games.
 */

import { GAMES as REMASTER_GAMES } from "../games/remasterPack";
import { GAMES as PLATFORMER_GAMES } from "../games/platformerPack";
import { GAMES as TWINSTICK_GAMES } from "../games/twinstickPack";
import { GAMES as PHYSICS_GAMES } from "../games/physicsPack";
import { GAMES as RAYCAST_GAMES } from "../games/raycastPack";
import { GAMES as THREE3D_GAMES } from "../games/three3dPack";
import { GAMES as STRATEGY_GAMES } from "../games/strategyPack";
import type { ArcadeGameModule, GameDimension } from "../games/types";

export type FlagshipKey = "workshop" | "couriers" | "blast" | "rovers" | "tug" | "fog";

export type FilterCategory =
  | "all"
  | "coop"
  | "pvp"
  | "workshop"
  | "platformer"
  | "twinstick"
  | "physics"
  | "raycast"
  | "three3d"
  | "strategy";

export interface CatalogEntry {
  id: string;
  flagshipKey: FlagshipKey | null;
  module: ArcadeGameModule | null;
  category: Exclude<FilterCategory, "all" | "coop" | "pvp">;
  dimension: GameDimension;
  isPvp: boolean;
  iconSprite: string;
  previewVideo?: string;
  defaultSps: string;
  titleZh: string;
  titleEn: string;
  descZh: string;
  descEn: string;
  missionZh: string;
  missionEn: string;
  controlsZh: string;
  controlsEn: string;
}

const FLAGSHIP_ENTRIES: CatalogEntry[] = [
  {
    id: "conveyor_workshop_v2",
    flagshipKey: "workshop",
    module: null,
    category: "workshop",
    dimension: "2.5D",
    isPvp: false,
    iconSprite: "./assets/sprites/prism_infuser.png",
    previewVideo: "./assets/previews/conveyor_workshop.webm",
    defaultSps: "1.22M/s",
    titleZh: "传送带工坊 · 分拣熔炼",
    titleEn: "Conveyor Workshop · Foundry",
    descZh: "蓝矿进上机、红矿进下机！按空格拨开关防卡机，把切好的蓝红宝石塞进中央大炉合成金球，送入右侧舱口！",
    descEn: "Blue ore top, Red ore bottom! Flip diverter switches with Space, fuse Blue+Red gems in the center furnace, deliver right!",
    missionZh: "玩法：走到【分流闸】旁按空格把错色矿石拨走（若切割机冒红叹号，靠近按空格修好）→ 拿切好的蓝宝石+红宝石塞进中央大圆炉 → 取出金球送进最右交货舱！",
    missionEn: "Press [Space] at Diverter Gates so wrong-color ore doesn't jam Cutters → Put 1 Blue + 1 Red cut gem into center Infuser → Deliver Golden Core right!",
    controlsZh: '<span><kbd>WASD</kbd>/<kbd>🎮左摇杆</kbd> 移动</span><span><kbd>Space</kbd>/<kbd>E</kbd>/<kbd>🎮A</kbd> 拿放·拨开关·修机器</span><span>2P: <kbd>↑↓←→</kbd>+<kbd>Enter</kbd></span>',
    controlsEn: '<span><kbd>WASD</kbd>/<kbd>🎮L-Stick</kbd> Move</span><span><kbd>Space</kbd>/<kbd>🎮A</kbd> Pick/Drop/Switch</span><span>2P: <kbd>Arrows</kbd>+<kbd>Enter</kbd></span>',
  },
  {
    id: "crossbar_couriers_v2",
    flagshipKey: "couriers",
    module: null,
    category: "workshop",
    dimension: "2.5D",
    isPvp: false,
    iconSprite: "./assets/sprites/c_parcel_cyan.png",
    previewVideo: "./assets/previews/crossbar_couriers.webm",
    defaultSps: "1.68M/s",
    titleZh: "跨栏快递派对 · 隔墙传箱",
    titleEn: "Crossbar Couriers · Relay",
    descZh: "你在左屋抓两种零件塞进打包台，把包裹放中间窗口递给右屋队友，踩下EMP踏板帮他关掉激光送到终点！",
    descEn: "Grab 2 parts on the left, pack at benches, pass across the center window, and step on EMP pad so your partner crosses safely!",
    missionZh: "玩法：你在左屋从货架拿 2 种不同零件塞进【打包台】→ 拿起包裹放到中间墙上的【中继窗】递给右屋队友 → 去踩左下【EMP踏板】帮队友关掉激光！",
    missionEn: "Grab 2 parts from left shelves → Pack at Bench → Place parcel on center Window for your right-side partner → Step on EMP Pad to disable lasers!",
    controlsZh: '<span><kbd>WASD</kbd>/<kbd>🎮左摇杆</kbd> 移动</span><span><kbd>Space</kbd>/<kbd>E</kbd>/<kbd>🎮A</kbd> 拿原料·打包·传窗</span><span>2P: <kbd>↑↓←→</kbd>+<kbd>Enter</kbd></span>',
    controlsEn: '<span><kbd>WASD</kbd>/<kbd>🎮L-Stick</kbd> Move</span><span><kbd>Space</kbd>/<kbd>🎮A</kbd> Grab/Pack/Relay</span><span>2P: <kbd>Arrows</kbd>+<kbd>Enter</kbd></span>',
  },
  {
    id: "blast_arena_v2",
    flagshipKey: "blast",
    module: null,
    category: "strategy",
    dimension: "2.5D",
    isPvp: true,
    iconSprite: "./assets/sprites/bomb_ticking.png",
    previewVideo: "./assets/previews/blast_arena.webm",
    defaultSps: "117K/s",
    titleZh: "爆破竞技场 · 泡泡堂对决",
    titleEn: "Blast Arena · Bomberman 1v1",
    descZh: "红方是你的对手！边跑边按空格放定时炸弹，炸开木箱抢【多雷/加长火焰/加速】道具，用十字火封杀对手！",
    descEn: "1v1 vs Red! Drop bombs on the run with Space, smash crates for Bomb/Flame/Speed powerups, and trap your rival!",
    missionZh: "玩法：边走边按【空格】在脚下放定时炸弹（不会卡住脚步！）→ 立刻躲开十字火焰 → 炸碎木箱吃【多雷/加长火】道具，把红方对手炸出局即直接获胜！",
    missionEn: "Press [Space] while moving to drop ticking bombs → Dodge cross flames → Smash crates for Bomb/Flame upgrades and KO your Red rival!",
    controlsZh: '<span><kbd>WASD</kbd>/<kbd>🎮左摇杆</kbd> 走位</span><span><kbd>Space</kbd>/<kbd>左键</kbd>/<kbd>🎮A</kbd> 边跑边放炸弹</span><span>2P: <kbd>↑↓←→</kbd>+<kbd>Enter</kbd></span>',
    controlsEn: '<span><kbd>WASD</kbd>/<kbd>🎮L-Stick</kbd> Move</span><span><kbd>Space</kbd>/<kbd>Click</kbd>/<kbd>🎮A</kbd> Drop Bomb</span><span>2P: <kbd>Arrows</kbd>+<kbd>Enter</kbd></span>',
  },
  {
    id: "raycast_rovers_v2",
    flagshipKey: "rovers",
    module: null,
    category: "twinstick",
    dimension: "2D",
    isPvp: true,
    iconSprite: "./assets/sprites/kinetic_drone_p1.png",
    previewVideo: "./assets/previews/raycast_rovers.webm",
    defaultSps: "479K/s",
    titleZh: "激光巡航 · 键鼠太空狗斗",
    titleEn: "Raycast Rovers · Dogfight",
    descZh: "鼠标指哪飞船转哪（或AD转向）+ W推进漂移，左键或空格发射激光炮，绕开5根掩体柱打空红方飞船血条！",
    descEn: "Steer smoothly toward your mouse cursor (or A/D), thrust with W/Right-Click, and fire lasers with Left-Click/Space!",
    missionZh: "玩法：移动【鼠标】飞船自动朝准星丝滑转向（也可用 A/D）→ 按住【W 或右键】推进漂移 → 船头对准红方飞船按【左键或空格】发射激光打空他 10 点血！",
    missionEn: "Move [Mouse] to aim ship nose (or A/D) → Hold [W / Right-Click] to thrust → Press [Left-Click / Space] to fire lasers and deplete Rival HP!",
    controlsZh: '<span><kbd>鼠标</kbd>/<kbd>🎮右摇杆</kbd> 360°瞄准</span><span><kbd>W</kbd>/<kbd>右键</kbd>/<kbd>🎮LT</kbd> 推进</span><span><kbd>左键</kbd>/<kbd>Space</kbd>/<kbd>🎮RT</kbd> 激光炮</span>',
    controlsEn: '<span><kbd>Mouse</kbd>/<kbd>🎮R-Stick</kbd> Aim</span><span><kbd>W</kbd>/<kbd>R-Click</kbd> Thrust</span><span><kbd>Click</kbd>/<kbd>Space</kbd> Fire</span>',
  },
  {
    id: "orbital_tug_v2",
    flagshipKey: "tug",
    module: null,
    category: "physics",
    dimension: "2D",
    isPvp: false,
    iconSprite: "./assets/sprites/space_tug_p1.png",
    previewVideo: "./assets/previews/orbital_tug.webm",
    defaultSps: "864K/s",
    titleZh: "轨道拖船 · 合力推陨石",
    titleEn: "Orbital Tug · Zero-G Push",
    descZh: "鼠标或AD对准中央大陨石，W喷火推进、左键/空格氮气猛推，与AI队友左右合力把陨石顶进绿色跃迁门停稳！",
    descEn: "Aim with mouse or A/D, thrust with W, boost with Click/Space—push the heavy asteroid together into the green Warp Gate!",
    missionZh: "玩法：你和黄色 AI 队友一起推中央的大陨石！用【鼠标或 A/D】对准陨石，按住【W】推进、【左键或空格】氮气加速，把陨石推进绿圈停稳读满 100%！",
    missionEn: "Steer with [Mouse or A/D], thrust with [W], boost with [Click/Space] → Push the heavy asteroid with your partner into the green Warp Gate!",
    controlsZh: '<span><kbd>鼠标</kbd>/<kbd>AD</kbd>/<kbd>🎮摇杆</kbd> 转向</span><span><kbd>W</kbd>/<kbd>右键</kbd> 推进</span><span><kbd>左键</kbd>/<kbd>Space</kbd>/<kbd>🎮RT</kbd> 氮气强推</span>',
    controlsEn: '<span><kbd>Mouse</kbd>/<kbd>AD</kbd> Steer</span><span><kbd>W</kbd>/<kbd>R-Click</kbd> Thrust</span><span><kbd>Click</kbd>/<kbd>Space</kbd> Boost</span>',
  },
  {
    id: "fog_tactics_v2",
    flagshipKey: "fog",
    module: null,
    category: "strategy",
    dimension: "2.5D",
    isPvp: true,
    iconSprite: "./assets/sprites/mineral_node_cyan.png",
    previewVideo: "./assets/previews/fog_tactics.webm",
    defaultSps: "2.30M/s",
    titleZh: "迷雾战术 · 摸黑抢矿战",
    titleEn: "Fog Tactics · Stealth Raid",
    descZh: "摸黑找晶矿按空格采集，背回左上基地自动入库得分！遇敌可按 J/左键激光、Shift/K闪现、Q/右键开护盾！",
    descEn: "Mine crystals in Fog-of-War (Space) and walk back to top-left base to auto-bank! Cast J/Click Laser, Shift Dash, Q Shield!",
    missionZh: "玩法：摸黑走到发光晶矿旁按【空格】挖矿（最多背3颗），走回左上角我方金库自动得分！遭遇红方敌人可按【J/左键】激光、【Shift/K】闪现2格、【Q/右键】开护盾！",
    missionEn: "Press [Space] next to crystals to mine (max 3), walk back to top-left Vault to auto-bank! Fight Rival with [J/Click] Laser, [Shift] Dash, [Q/R-Click] Shield!",
    controlsZh: '<span><kbd>WASD</kbd>/<kbd>🎮左摇杆</kbd> 移动</span><span><kbd>Space</kbd>/<kbd>🎮A</kbd> 采矿</span><span><kbd>J</kbd>/<kbd>左键</kbd> 激光</span><span><kbd>Shift</kbd> 闪现</span><span><kbd>Q</kbd>/<kbd>右键</kbd> 护盾</span>',
    controlsEn: '<span><kbd>WASD</kbd> Move</span><span><kbd>Space</kbd> Mine</span><span><kbd>J</kbd>/<kbd>Click</kbd> Laser</span><span><kbd>Shift</kbd> Dash</span><span><kbd>Q</kbd> Shield</span>',
  },
];

const ICON_BY_ID: Record<string, string> = {
  washwater_bistro_v2: "./assets/sprites/pot_stove.png",
  twin_lockway_v2: "./assets/sprites/canal_boat.png",
  mist_ctf_v2: "./assets/sprites/flag_cyan.png",
  cavern_rescue_v2: "./assets/sprites/o2_canister.png",
  nail_and_hammer_v2: "./assets/sprites/war_hammer.png",
  sap_and_match_v2: "./assets/sprites/item_fusion_core.png",
  polarity_twins_v2: "./assets/sprites/magnet_red.png",
  fire_frost_temple_v2: "./assets/sprites/item_cut_cobalt.png",
  suroi_duel_v2: "./assets/sprites/loot_crate.png",
  ricochet_tanks_v2: "./assets/sprites/battle_tank_p1.png",
  knights_archers_v2: "./assets/sprites/energy_core.png",
  neon_air_hockey_v2: "./assets/sprites/arena_boundary_node.png",
  tether_climbers_v2: "./assets/sprites/emp_pad.png",
  pinball_coop_v2: "./assets/sprites/pinball_bumper.png",
  corridor_lasertag_3d: "./assets/sprites/kinetic_drone_p2.png",
  vault_heist_3d: "./assets/sprites/radar_beacon.png",
  echo_bats_3d: "./assets/sprites/sentry_patrol.png",
  prism_heist_25d: "./assets/sprites/mirror_prism.png",
  sky_sumo_3d: "./assets/sprites/heavy_asteroid.png",
  robo_soccer_3d: "./assets/sprites/space_tug_p2.png",
  hover_rescue_3d: "./assets/sprites/patrol_drone.png",
  voxel_bridge_3d: "./assets/sprites/block_destructible.png",
  frontline_hex_v2: "./assets/sprites/base_depot.png",
  coop_bastion_td_v2: "./assets/sprites/tower_ice.png",
  shepherd_pasture_v2: "./assets/sprites/sheep_gold.png",
  drone_swarm_cmd_v2: "./assets/sprites/kinetic_drone_p1.png",
};

function mapCategory(fam: ArcadeGameModule["family"]): CatalogEntry["category"] {
  if (fam === "remaster") return "workshop";
  return fam;
}

const ALL_PACK_MODULES: ArcadeGameModule[] = [
  ...REMASTER_GAMES,
  ...PLATFORMER_GAMES,
  ...TWINSTICK_GAMES,
  ...PHYSICS_GAMES,
  ...RAYCAST_GAMES,
  ...THREE3D_GAMES,
  ...STRATEGY_GAMES,
];

const PACK_ENTRIES: CatalogEntry[] = ALL_PACK_MODULES.map((m) => ({
  id: m.id,
  flagshipKey: null,
  module: m,
  category: mapCategory(m.family),
  dimension: m.dimension,
  isPvp: m.isPvp,
  iconSprite: ICON_BY_ID[m.id] || "./assets/sprites/item_fusion_core.png",
  defaultSps: "200K+/s",
  titleZh: m.titleZh,
  titleEn: m.titleEn,
  descZh: m.descZh,
  descEn: m.descEn,
  missionZh: m.missionZh,
  missionEn: m.missionEn,
  controlsZh: m.controlsZh,
  controlsEn: m.controlsEn,
}));

export const GAME_CATALOG: CatalogEntry[] = [...FLAGSHIP_ENTRIES, ...PACK_ENTRIES];

export function findCatalogEntry(id: string): CatalogEntry {
  return GAME_CATALOG.find((e) => e.id === id) ?? GAME_CATALOG[0];
}
