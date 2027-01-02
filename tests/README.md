# ViewStage 测试套件

覆盖前端纯逻辑模块与 Rust 后端的自动化测试。**零新增依赖**：使用 Node 内置 `node:test` 运行器 + `cargo test`，无需 `package.json` / npm install。

## 运行

```bash
# 前端逻辑（Node ≥ 18；Node ≥ 26 也支持 node --test tests/）
node --test "tests/**/*.test.js"

# 单个文件
node --test tests/gesture/pinch-zoom.test.js

# Rust 纯函数（含 image_processing 与 lib.rs 内联测试）
cargo test --lib --manifest-path src-tauri/Cargo.toml
```

环境要求：Node ≥ 18（开发环境 v26）、Rust 1.99+（Windows）。

## 目录结构

```
tests/
├── helpers/
│   ├── env.js               # window/TouchEvent/rAF 队列/假时钟/localStorage/Tauri桩/Canvas记录器
│   └── browser-prelude.js   # import 期安装 window/document（供主题、tile/batch/pen 模块顶层代码）
├── gesture/                 # 输入抽象层：types/tolerance/drag-tap/pinch V1+V2/wall-damper/input-source
├── eraser/                  # 擦除原语 + 速度自适应半径
├── canvas/                  # context-state / pen_tessellator / tile-renderer 几何与DPR / batch-draw 帧率与笔宽
├── blackboard/              # 多页管理器
├── palm-eraser.test.js      # 手掌识别与擦除会话
├── history.test.js          # 撤销/重做命令引擎（Draw/Clear/Snapshot 命令 + 压缩 + 重入队列）
├── i18n.test.js             # 翻译查找/插值/回退/持久化（经典脚本经 new Function 注入受控环境）
├── locales.test.js          # 9 语言文件结构对齐（含已知缺口清单）
├── settings-cache.test.js   # 设置缓存（in-flight 去重/失效/Tauri缺失）
├── theme.test.js            # 内置主题模块 + ThemeManager + 主题清单
├── update.test.js           # 平台匹配/大小格式化/命令封装
├── auto-update.test.js      # 自动更新控制器状态机（全注入，无网络）
├── render-markdown.test.js  # 经典脚本源码隔离求值 + XSS 转义锁定
└── telemetry*.test.js       # 上报载荷/身份/geo缓存翻译
```

## 测试方法说明

| 模式 | 适用 | 做法 |
|---|---|---|
| 直接 import | 纯 ESM 且顶层无浏览器依赖（history/gesture/update/telemetry 多数） | `import` 后直接调用 |
| 副作用 import + window 读取 | 无 export 仅挂 window（pen_tessellator/tile-renderer/batch-draw） | `browser-prelude` 先装全局，再 `import`，从 `window.x` 取单例 |
| 源码隔离求值 | 经典脚本无 module 语义（i18n.js / settings_cache.js / renderMarkdown.js） | `new Function('window','document',...)` 注入受控依赖后取回函数 |
| 全依赖注入状态机 | auto-update 控制器 | fake check/download/install/timers/storage/clock |
| 记录型替身 | Canvas 2D / InputSource | 记录调用序列与调用时状态快照 |

## 约定

- 每个 `node --test` 文件独立进程，全局桩互不污染。
- 断言「已知行为/记录现状」的用例锁定当前实现语义（含缺陷）；修复后需同步更新测试与 `docs/TEST_SUITE.md` 附录 B。
- 新模块测试先确认顶层是否触碰 `window/document`；若触碰，把 `browser-prelude` 放在第一条 import。

## 手工/集成测试集

`docs/TEST_SUITE.md`（150 例手工/集成测试集）未入库且全历史无记录，故此处不再保留失效链接。