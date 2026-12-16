# tools/ui-sweep — 无头浏览器端到端巡检

在 **headless Edge（真实 WebGPU / 真实 GPU）** 里加载 **真实前端页面**，注入 Tauri IPC 桩，
用 CDP 驱动真实 DOM 与指针事件，逐步断言功能，并捕获控制台异常与**主线程卡死**。

与单元测试的分工：单测（`node --test tests\`）验证模块契约；本巡检验证整页可启动、
按钮可点、笔画可画、GPU 表面可出帧、无异常无卡死。真机 GPU 基准见 `tools/gpu-bench`。

## 运行

```powershell
node tools/ui-sweep/sweep.mjs --page index      # 主窗口：启动/滚轮缩放/批注/橡皮/撤销/黑板/对照/设置按钮/GPU 状态
node tools/ui-sweep/sweep.mjs --page settings   # 设置窗口：控件存在性、WebGPU 开关、主题选择、监听器诊断
node tools/ui-sweep/sweep.mjs --page oobe       # 首次启动向导：启动无异常
node tools/ui-sweep/sweep.mjs --page index --json out.json --headed   # 可选：有头观察 / 落盘
```

退出码 0 = 全部步骤通过且无未捕获异常；1 = 有失败（含卡死）。

## 结构

| 文件 | 职责 |
| --- | --- |
| `sweep.mjs` | 驱动：静态伺服 `src/` → 启动 headless Edge → CDP 注入桩 → 导航 → 逐步断言 → 汇总 |
| `tauri-stub.js` | Tauri IPC 桩（invoke 命令表、event、dialog、fs、window…），记录全部调用；安装 error/unhandledrejection 监听 |

## 「卡死」判定

每步 `Runtime.evaluate` 带超时（默认 20s，`--timeout` 可调）：主线程被占死时求值不会返回，
该步记为 `[hang]`。这是本巡检最重要的失败模式（对应「点击批注卡死」这类报障）。

## 当前覆盖与已知限制

- 页面：`index.html`、`settings.html`、`oobe.html`（`splashscreen.html` 未覆盖）。
- 主窗口步骤：启动、滚轮缩放、进入批注、画一笔、橡皮一笔、撤销、黑板开/关、对照按钮、设置按钮、GPU 状态、未捕获异常汇总。
- 设置窗口步骤：关键控件存在、WebGPU 开关保存、主题选择、元素监听器诊断（`DOMDebugger.getEventListeners`）。
- 已查明的两个疑点：
  - 设置页 `webgpuAnnotationToggle`：并非应用缺陷，而是巡检驱动过早——`settings.js` 的
    `DOMContentLoaded` 处理器先 `await i18n.init_start()` 才绑定 change。巡检现在先等待
    真实监听就绪（`DOMDebugger.getEventListeners`），并在未发生保存时**判失败**而非静默通过。
  - 黑板关闭按钮：应用缺陷——黑板模块惰性加载后工具栏事件从未绑定。已修复（`init()` 显式
    绑定 + 幂等守卫），回归测试见 `tests/blackboard/blackboard-toolbar-events.test.js`。
- 摄像头用 Edge 的 fake device（`--use-fake-device-for-media-stream`），不是真实相机。
- Tauri 命令由桩返回固定值，不代表真实后端行为。
