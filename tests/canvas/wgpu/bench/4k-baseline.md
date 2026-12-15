# 4K 预览探针基线（真机 GPU）

真机 GPU 上 `preview` 探针的 4K 基线。用途：给后续优化（目标：4K 总开销至少
-40%）提供**同口径、可复跑**的验收基准。所有数字来自本机实测，未做任何换算
以外的修饰。

## 环境

| 项 | 值 |
| --- | --- |
| GPU | Intel(R) UHD Graphics 630（`intel / gen-9`，device `0x9bc8`） |
| 浏览器 | Microsoft Edge 159.0.4402.55，headless（`--headless=new`） |
| WebGPU 后端 | Dawn / D3D12 |
| 时间戳特性 | `timestamp-query` + `chromium-experimental-timestamp-query-inside-passes` |
| 帧预算约定 | 60Hz：16.667ms（`gpuUtilPct = gpuMs / 16.667 × 100`） |
| 测量时点 | 2026-12-15 22:22–22:23（本地，最终矩阵）。工作树 = `1d6c09d` + 预览 stage 子矩形呈现 + 本轮探针改动；此后其他代理仍在改 `wgpu-renderer.js`，正式验收前必须复测 |

## 探针口径

`tests/canvas/wgpu/bench/gpu-workload.mjs` 的 `run_preview_probe` 在真实
`create_preview_stage` 上跑**一条笔画的完整生命周期**，三个阶段分别用
`probe_reset()` 圈定，互不污染：

| 字段 | 定义 |
| --- | --- |
| `begin` | `stage.begin(history)`：重建/复位核心、`resize(4K, dpr)`、`render_document(history)` 一次铺底。此时呈现子矩形尚未收缩 → **整幅画布**合成 |
| `frames` | 每次 `stage.submit_segments([1 段])` 一帧，共 20 次；包络盒随笔画增长，呈现交换链收缩到子矩形 |
| `end` | `stage.end(tail)`：与真实调用一致（`main.js` / `compare-pane.js` 都传末段），提交 1 段收尾后复位表面 |
| `strokeTotal` | `begin + Σframes + end`（GPU 与墙钟同口径） |
| `gpuMs` | 探针 timestamp-query 读到的 pass 时间之和（accumulate + present），毫秒 |
| `passes` / `passesSum` | 同一读数按 pass 拆开：`accumulate`（画笔画）/ `present`（合成到交换链） |
| `frames.gpuSumExMax` | 20 帧之和减去一个最大帧（对单帧陈旧值/调度尖峰稳健） |
| `frames.gpuP50` / `gpuMax` | 20 帧的中位数 / 最大值 |
| `wallMs` | `performance.now()` 墙钟。**包含探针回收开销**（每阶段 `onSubmittedWorkDone` + `mapAsync` 同步）与冷启动，不是纯 GPU 时间 |
| `allOk` | begin、20 次增量、end 全部返回 true |
| `presentShrunk` | 最后一帧画布 CSS 尺寸 < 整幅画布（子矩形呈现生效） |
| `surface` / `fullBacking` | 子矩形 CSS 尺寸 / backing 尺寸；整幅 backing 期望值 |

`history` 是 12 段/笔的合成笔画，按画布面积均匀铺满；增量段位于画布中心，
每段 14px 递进。DPR 通过 `cfg.baseDpr` 注入（`scale = 1`）。

## 命令

单格：

```powershell
node tools/gpu-bench/run-edge.mjs --workload preview `
  --query w=3840 --query h=2160 --query dpr=1 `
  --query history=200 --query segments=20 --query kind=draw `
  --timeout 900000 --out out\A1-r1.json
```

矩阵（PowerShell 循环，每格 2 次）：

```powershell
$out='C:\Users\GBZ\AppData\Local\Temp\opencode\4k-baseline'
foreach ($cell in @(
  @{id='A1';w=3840;h=2160;dpr=1;hist=200;kind='draw'},
  @{id='A2';w=3840;h=2160;dpr=2;hist=200;kind='draw'},
  @{id='A3';w=3840;h=2160;dpr=1;hist=200;kind='erase'},
  @{id='A4';w=3840;h=2160;dpr=1;hist=50;kind='draw'},
  @{id='A5';w=3840;h=2160;dpr=1;hist=800;kind='draw'},
  @{id='A6';w=1280;h=720;dpr=1;hist=200;kind='draw'}
)) {
  foreach ($r in 1..2) {
    node tools/gpu-bench/run-edge.mjs --workload preview `
      --query "w=$($cell.w)" --query "h=$($cell.h)" --query "dpr=$($cell.dpr)" `
      --query "history=$($cell.hist)" --query segments=20 --query "kind=$($cell.kind)" `
      --timeout 900000 --out "$out\$($cell.id)-r$r.json"
  }
}
```

原始 JSON 在临时目录（`C:\Users\GBZ\AppData\Local\Temp\opencode\4k-baseline`），
不随仓库提交；按上面的命令可逐位复跑。

## 矩阵

| 格 | 画布 | dpr | 历史 | 增量类型 |
| --- | --- | --- | --- | --- |
| A1 | 3840×2160 | 1 | 200 | draw |
| A2 | 3840×2160 | 2 | 200 | draw |
| A3 | 3840×2160 | 1 | 200 | erase |
| A4 | 3840×2160 | 1 | 50 | draw |
| A5 | 3840×2160 | 1 | 800 | draw |
| A6 | 1280×720 | 1 | 200 | draw（对照） |

每格 20 次增量 + 1 段 end 收尾，每格跑 2 次（不同 Edge 进程）。

## GPU 读数（ms）

`begin` 列括号内为 `accumulate + present`。

| 格 | 次 | begin.gpu (acc+pres) | frames.gpuSum | exMax | p50 | max | end.gpu | total.gpu |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A1 | 1 | 7.985 (2.313+5.672) | 2.706 | 2.378 | 0.120 | 0.328 | 0.284 | 10.975 |
| A1 | 2 | 10.413 (4.840+5.572) | 2.725 | 2.386 | 0.114 | 0.339 | 0.321 | 13.459 |
| A2 | 1 | 31.202 (5.120+26.082) | 7.458 | 6.111 | 0.258 | 1.346 | 1.372 | 40.032 |
| A2 | 2 | 28.834 (1.985+26.849) | 6.697 | 5.358 | 0.251 | 1.339 | 1.265 | 36.796 |
| A3 | 1 | 8.484 (2.255+6.229) | 5.424 | 2.926 | 0.140 | 2.497 | 0.334 | 14.242 |
| A3 | 2 | 8.557 (2.289+6.268) | 3.301 | 2.874 | 0.146 | 0.427 | 0.371 | 12.228 |
| A4 | 1 | 6.563 (0.552+6.011) | 2.637 | 2.300 | 0.109 | 0.337 | 0.300 | 9.501 |
| A4 | 2 | 5.773 (0.463+5.311) | 2.737 | 2.380 | 0.105 | 0.357 | 0.315 | 8.825 |
| A5 | 1 | 14.958 (8.778+6.180) | 2.523 | 2.213 | 0.103 | 0.310 | 0.317 | 17.799 |
| A5 | 2 | 14.440 (8.444+5.996) | 2.500 | 2.184 | 0.106 | 0.316 | 0.342 | 17.282 |
| A6 | 1 | 2.044 (1.761+0.283) | 5.436 | 2.685 | 0.110 | 2.752 | 0.327 | 7.808 |
| A6 | 2 | 2.038 (1.748+0.290) | 2.738 | 2.382 | 0.114 | 0.356 | 0.338 | 5.115 |

全部 12 次运行：`allOk = true`、`presentShrunk = true`，264 个 GPU 读数
（begin + 20 帧 + end）× 12 中**没有 0 或 null**。

## 墙钟与表面

墙钟含探针同步与冷启动，只用于同口径前后对比。

| 格 | 次 | begin.wall | frames.wall | end.wall | total.wall | surface CSS / backing | allOk | presentShrunk |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A1 | 1 | 1261.0 | 232.8 | 9.9 | 1503.7 | 708×486 / 708×486 | true | true |
| A1 | 2 | 762.9 | 234.3 | 12.7 | 1009.9 | 708×486 / 708×486 | true | true |
| A2 | 1 | 1147.3 | 277.0 | 13.8 | 1438.1 | 708×486 / 1416×972 | true | true |
| A2 | 2 | 1052.2 | 252.3 | 11.2 | 1315.7 | 708×486 / 1416×972 | true | true |
| A3 | 1 | 987.3 | 253.5 | 14.1 | 1254.9 | 751×550 / 751×550 | true | true |
| A3 | 2 | 1017.4 | 262.5 | 11.2 | 1291.1 | 751×550 / 751×550 | true | true |
| A4 | 1 | 695.0 | 234.6 | 12.2 | 941.8 | 708×486 / 708×486 | true | true |
| A4 | 2 | 597.0 | 225.7 | 10.7 | 833.4 | 708×486 / 708×486 | true | true |
| A5 | 1 | 1326.1 | 244.4 | 11.7 | 1582.2 | 708×486 / 708×486 | true | true |
| A5 | 2 | 1196.4 | 232.7 | 12.8 | 1441.9 | 708×486 / 708×486 | true | true |
| A6 | 1 | 698.8 | 223.6 | 11.3 | 933.7 | 708×486 / 708×486 | true | true |
| A6 | 2 | 626.5 | 225.1 | 14.7 | 866.3 | 708×486 / 708×486 | true | true |

dpr 2 时 backing 精确等于 CSS × 2（1416×972 = 2 × 708×486），子矩形呈现
在两种 DPR 下都生效。

## 成本拆分

占总 GPU 成本的百分比（`begin / frames / end`），以及 present pass 的占比。

| 格 | 次 | begin | frames | end | begin 内 present 占比 | present 占总成本 |
| --- | --- | --- | --- | --- | --- | --- |
| A1 | 1 | 72.7% | 24.7% | 2.6% | 71.0% | 71.9% |
| A1 | 2 | 77.4% | 20.2% | 2.4% | 53.5% | 58.3% |
| A2 | 1 | 77.9% | 18.6% | 3.4% | 83.6% | 85.3% |
| A2 | 2 | 78.4% | 18.2% | 3.4% | 93.1% | 92.7% |
| A3 | 1 | 59.6% | 38.1% | 2.3% | 73.4% | 77.8% |
| A3 | 2 | 70.0% | 27.0% | 3.0% | 73.3% | 73.6% |
| A4 | 1 | 69.1% | 27.8% | 3.2% | 91.6% | 86.3% |
| A4 | 2 | 65.4% | 31.0% | 3.6% | 92.0% | 86.1% |
| A5 | 1 | 84.0% | 14.2% | 1.8% | 41.3% | 46.9% |
| A5 | 2 | 83.6% | 14.5% | 2.0% | 41.5% | 47.2% |
| A6 | 1 | 26.2% | 69.6% | 4.2% | 13.8% | 33.4% |
| A6 | 2 | 39.8% | 53.6% | 6.6% | 14.2% | 50.9% |

要点：

- **4K 下 begin 是绝对大头（60–84%）**，且 begin 里主要是 present：
  整幅 4K 合成在 dpr1 约 5.3–6.3ms、dpr2 约 26ms（占总成本 85–93%）。
  子矩形呈现已经把增量帧压到每帧 p50 0.10–0.26ms，增量不再是瓶颈。
- **present pass 与画布物理像素成正比**：A6（720p）整幅 present 仅 0.28ms，
  4K dpr1 ≈ 5.6ms，4K dpr2 ≈ 26ms。每像素约 0.66–0.7ns，与
  `present-cost` workload 在 1280×720 dpr2 的 2.45ms 完全吻合（独立交叉验证）。
- **accumulate pass 与笔画数成正比、与画布尺寸基本无关**：h50 ≈ 0.5ms、
  h200 ≈ 1.7–5.1ms、h800 ≈ 8.5ms（begin 内）；720p 与 4K dpr1 的 h200
  读数同一量级。历史 800 笔时 accumulate（≈8.5ms）与整幅 present（≈6ms）相当。
- erase 与 draw 同量级（A3 begin 8.5ms，与 A1 的 8–10.4ms 重叠）；erase 的
  增量 accumulate 略高（0.87–0.90ms / 20 帧 vs draw 0.74ms）。

## 重复性

同一格两次运行（不同进程）的相对偏差（`|r1−r2| / 均值`）：

| 格 | begin.gpu | frames.gpuSum | end.gpu | 说明 |
| --- | --- | --- | --- | --- |
| A1 | 26.4% | 0.7% | 12.2% | begin 的差全在 accumulate（2.31 vs 4.84），present 稳定（5.67 vs 5.57） |
| A2 | 7.9% | 10.8% | 8.1% | present 稳定（26.1 vs 26.8） |
| A3 | 0.9% | 48.7% | 10.5% | 第二帧有一次 2.497ms 尖峰；exMax 2.93 vs 2.87 一致 |
| A4 | 12.8% | 3.7% | 4.9% | |
| A5 | 3.5% | 0.9% | 7.6% | |
| A6 | 0.3% | 66.0% | 3.3% | 一次 2.752ms 尖峰；exMax 2.69 vs 2.38 |

## 可靠性判断

**可靠：**

- present pass 读数：跨重复偏差约 ±5–10%，且与独立 workload 的每像素成本吻合。
- 结构量：`allOk`、`presentShrunk`、surface/backing 尺寸（dpr2 精确 2×）。
- 稳定格（A2/A5/A6 的 begin）：重复偏差 ≤ 8%。

**不可靠 / 需谨慎：**

- **单帧尖峰**：每个 gpuSum 里偶发一帧 2.5–2.8ms（约正常值的 25 倍），
  拉高 gpuSum 达 2 倍。疑似时间戳陈旧值或调度抖动，无法从读数本身区分。
  比较请用 `gpuP50` / `gpuSumExMax`，或多次运行取中位数。
- **accumulate pass 读数的重复性最差**（A1 2.31 vs 4.84、A2 5.12 vs 1.99），
  单次读数误差可达 ±50%。present 读数没有这个问题。
- **墙钟**：begin.wall 跨重复偏差可达 65%（A1 1261 vs 763），且包含每阶段
  `onSubmittedWorkDone + mapAsync` 同步与冷启动，不能当 GPU 时间用。
- 时间戳只覆盖 pass 执行，不含队列等待、交换链呈现（DWM）与 CPU 几何构建。

**已知机制**：本机交换链目标的时间戳曾出现 0/陈旧值（见
`tools/gpu-bench/README.md`）。本轮 preview 矩阵没有出现 0，但 accumulate
的偶发离群与陈旧值假说一致；无法用现有读数证伪。

## 验收基准

为对 -40% 目标做稳健判定，主指标取：

```
robustTotal = begin.gpuMs + frames.gpuSumExMax + end.gpuMs
```

两次运行的中位数：

| 格 | robustTotal 中位数 | 60Hz 占比 |
| --- | --- | --- |
| A1 4K dpr1 h200 draw | **11.88ms** | 71.3% |
| A2 4K dpr2 h200 draw | 37.07ms | 222.4% |
| A3 4K dpr1 h200 erase | 11.77ms | 70.6% |
| A4 4K dpr1 h50 draw | 8.82ms | 52.9% |
| A5 4K dpr1 h800 draw | 17.23ms | 103.4% |
| A6 720p dpr1 h200 draw | 4.91ms | 29.5% |

验收规则建议：

- 主判定格 A1：`robustTotal` 的 ≥3 次运行中位数 ≤ 11.88 × 0.6 ≈ **7.1ms**。
- 同口径检查 A2（dpr2）与 A5（h800）不得回退（各自 ≤ 基线中位数）。
- 每次判定至少 3 次运行；单帧尖峰用 `gpuSumExMax` 剔除。
- 优化方向由拆分直接给出：4K 的整幅 present 占 58–93%，是唯一能吃到 -40%
  的单一环节；其次是 h800 时 begin 的 accumulate。
