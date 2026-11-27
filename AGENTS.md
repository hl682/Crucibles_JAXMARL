# Crucibles_JAXMARL 项目指令

## 权威目录与技术栈
- 唯一活跃仓库根目录：`F:\正在进行项目\RL环境\Crucibles_JAXMARL`（详见 `README.md` / `README.zh-CN.md`）。
- 核心架构：**Pure-JAX functional MARL 后端**（`src/`，对齐 JaxMARL `reset`/`step`/`vmap`/`jit`）+ **PixiJS v8 Web Arcade 前端**（`web/`）+ **Blender 3D-to-2D 精灵资产管线**（`art_pipeline/`）。

## 工具与测试约束
- Web 前端开发优先激活本项目 `.agents/skills/pixijs` 技能；3D 精灵渲染按需调用 `.agents/plugins.json` 挂载的 `game-3d`（`blender` MCP）。
- 修改 JAX 环境或步进逻辑后，运行 `tests/` 下的单元与 `jit`/`vmap` 兼容性测试；严禁破坏纯函数无副作用约束。
- 不向 `.env` 之外的跟踪文件写入密钥；保持 `CHANGELOG.md` 与 `README.md` 同步。
