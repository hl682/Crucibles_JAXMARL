# Crucibles_JAXMARL v2 — 高品质纯 JAX 多智能体街机与协同环境库

**简体中文** | [English](./README.md)

`Crucibles_JAXMARL` v2 采用 **双端同构新架构**：
- **Python 训练后端 (`src/crucibles_jaxmarl/`)**：100% 纯 `jax.numpy` 函数式状态机，严格对齐 `JaxMARL` 标准接口（`reset` / `step` / `step_env` / `observation_spaces` / `action_spaces`），单机 CPU `vmap(1024)` 实测吞吐突破 **120万 ~ 168万 steps/s**。
- **Web 街机实机大厅 (`web/`)**：基于 `Vite + TypeScript + PixiJS v8` 与程序化 `ZzFX` 合成音效，纯静态秒开（`<0.5s`），彻底移除本地 `127.0.0.1:8765` 服务依赖与邀请码门槛，内置聪明启发式协同 AI 拍档与双人同屏模式。
- **离线工业化美术产线 (`art_pipeline/`)**：固定 45° 正交摄影棚的 Blender 4.2 LTS 无头三渲二管线（零成本批量渲染立体履带、分流闸、切割机、棱镜炉、无人机与快递箱）+ PixelLab 4 方向角色精灵（严格本地缓存与 `.env` 密钥隔离）。

## 第一期旗舰样板游戏

1. **《传送带工坊 · 晶核熔炉》(Conveyor Workshop, `conveyor_workshop_v2`)**
   - 对标 *shapez.io* 立体工厂物流：双工程师协同扳动分流闸剔除异色原矿、排障卡死切割机、激活 2X 超频踏板，向中央棱镜反应炉同时装填蓝/红切面宝石合成高分**黄金聚变核**，全画面零格内英文调试码。
2. **《跨栏快递派对 · 极速接力》(Crossbar Couriers, `crossbar_couriers_v2`)**
   - 对标 *Overcooked（胡闹厨房）* 与 *炸弹人* 派对节奏：左区抓取原料双拼封装彩带快递箱，经中央隔断中继台接力传递给右区队友，配合踩下 EMP 护盾踏板关闭激光横栏、闪避巡逻无人机完成限时连击投递，支持 60 秒倒计时与 **S / A / B / C** 结算评级。

## 快速上手

### 1. 本地验证 JAX 环境与吞吐
```powershell
$env:OPENBLAS_NUM_THREADS = "4"
.\.venv\Scripts\pytest.exe -v
.\.venv\Scripts\python.exe -m crucibles_jaxmarl.cli benchmark --num-envs 1024 --steps 200
```

### 2. 启动本地 Web 街机大厅
```powershell
cd web
npm run dev
```
