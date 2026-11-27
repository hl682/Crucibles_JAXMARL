# Crucibles_JAXMARL v2.2 Studio Edition — 32款双人 Pure-JAX 多范式环境与光追美术大厅

**简体中文** | [English](./README.md) | [GitHub Pages 在线试玩](https://hl682.github.io/Crucibles_JAXMARL/)

`Crucibles_JAXMARL` v2.2 将 **32 款双人（`num_agents = 2`）纯 JAX 函数式 MARL 训练环境**与多引擎工作室级光追美术渲染深度结合，专为多智能体强化学习、涌现协作与人类基线标定打造：
- **纯 JAX 后端 (`src/crucibles_jaxmarl/`)**：全部 32 款环境均实现标准 `JaxMARL` 接口（`reset` / `step` / `step_env` / `observation_spaces` / `action_spaces`），支持 `jax.jit(jax.vmap(...))` 与无 Python 循环的 `lax.scan` 批量 rollout，涵盖随机策略与启发式 AI 参考分。
- **RTX 5090 Blender 4.2 LTS 光追管线 + 多引擎实机大厅 (`web/` + `art_pipeline/` + `godot_project/`)**：
  - **Blender 4.2 LTS (Cycles OptiX GPU)**：零 API 消耗渲染 **113 张工作室 256×256/45° 精灵图**、**18 张 960×540 3D 光追舞台背景**、**10 张无缝 PBR 贴图**，以及 **12 个高精细倒角 PBR `.glb` 3D 模型**。
  - **Three.js 电影级真 3D 管线**：`RoomEnvironment` IBL 金属反射 + `UnrealBloomPass` 泛光 + `ACESFilmic` 色调映射 + 程序化天空穹顶 + 3D 粒子爆裂 + 动态震屏。
  - **纹理映射第一人称 3D Raycast**：180 列 UV 贴图光线投射走廊 + 距离雾效 + 深度遮挡精灵牌 + 科幻第一人称激光枪/声呐手模。
  - **PixiJS v8 + `pixi-filters`**：全 2D/2.5D 环境接入光追舞台背景、角色道具精灵与 GPU 粒子发光滤镜。
  - **Godot 4.7 Forward+ 实时客户端 (`godot_project/`)**：实时加载全部 12 个 Blender `.glb` 与 PBR 贴图，开启 ACES Filmic / SSAO / Glow Bloom / 程序化天空盒，直连零依赖 Python RFC-6455 WebSocket 桥接服务 (`crucibles godot-serve`)。
- **全外设与人类基线标定**：支持 **键盘 + 鼠标 + 双手柄（W3C Gamepad API + 双马达震动）**，内置 **📊 人类基线 (32)** 面板自动记录真人 1P/2P 分数、对照实测 JAX Random/Heuristic 计算 `HNS%`，并一键导出 `crucibles_human_baselines.json`。

## 32 款双人 Pure-JAX 环境一览

1. **🏭 2.5D 工坊与重制 (6 款)**：`conveyor_workshop_v2`（传送带工坊）、`crossbar_couriers_v2`（跨栏快递）、`washwater_bistro_v2`（活水餐馆洗盘）、`twin_lockway_v2`（双闸船坞）、`mist_ctf_v2`（迷雾夺旗 1v1）、`cavern_rescue_v2`（矿洞氧气救援）。
2. **🧗 横版双人重力闯关 (4 款)**：`nail_and_hammer_v2`（钉锤搭桥）、`sap_and_match_v2`（树脂火种）、`polarity_twins_v2`（磁极双子弹射）、`fire_frost_temple_v2`（冰火神殿）。
3. **🎯 360° 键鼠 / 双摇杆射击 (4 款)**：`raycast_rovers_v2`（激光巡航）、`suroi_duel_v2`（荒野缩圈大逃杀）、`ricochet_tanks_v2`（跳弹坦克 1v1）、`knights_archers_v2`（骑士与弓手协作）。
4. **⚙️ 刚体与绳索物理 (4 款)**：`orbital_tug_v2`（轨道拖船）、`neon_air_hockey_v2`（霓虹气垫球）、`tether_climbers_v2`（弹性绳索攀岩）、`pinball_coop_v2`（合作弹珠台）。
5. **👁️ 第一人称 3D Raycast 与光学 (4 款)**：`corridor_lasertag_3d`（回廊镭射 3D）、`vault_heist_3d`（金库潜行 3D）、`echo_bats_3d`（回声洞窟 3D 声呐）、`prism_heist_25d`（棱镜激光折射）。
6. **🧊 真 3D Three.js + Blender GLB (4 款)**：`sky_sumo_3d`（云端机甲相扑 3D）、`robo_soccer_3d`（火箭车足球 3D）、`hover_rescue_3d`（双机悬浮吊运 3D）、`voxel_bridge_3d`（体素天桥 3D）。
7. **♟️ 战术与鼠标策略 (6 款)**：`blast_arena_v2`（爆破泡泡堂）、`fog_tactics_v2`（迷雾抢矿 4 技能）、`frontline_hex_v2`（六边形前线争霸）、`coop_bastion_td_v2`（冰火双人塔防）、`shepherd_pasture_v2`（双犬 Boids 牧羊）、`drone_swarm_cmd_v2`（蜂群 RTS 微操）。

## 快速启动

```powershell
# 1. 验证全部 32 款 Pure-JAX 环境与 Godot 桥接测试
$env:OPENBLAS_NUM_THREADS = "4"
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m crucibles_jaxmarl.cli list

# 2. 启动本地 Web 32游戏街机大厅
cd web; npm install; npm run dev

# 3. 启动 Godot 4.3 实时 JAX WebSocket 桥接
.\.venv\Scripts\python.exe -m crucibles_jaxmarl.cli godot-serve --env sky_sumo_3d --port 8765
```
