# 4K 高分辨率性能优化验收报告

独立验收：不采信前序代理的自述，全部指标由本轮重新实测；基线也在本轮用
`HEAD`（`1d6c09d`，优化前源码）+ 同一套探针在独立 worktree 中重跑对照。

## 结论

**通过。** 主判定格 A1 的 `robustTotal` 中位数 2.65ms（基线 11.88ms，-77.7%），
远低于 7.1ms 的 -40% 门槛；A2 / A3 / A5 均未回退。全量测试 1263 pass / 0 fail；
108 例语料的确定性指标与上一轮记录逐位一致；diff 审计未发现正确性缺陷，
仅有若干非阻塞疑点（见第 6 节）。

## 环境与方法

| 项 | 值 |
| --- | --- |
| 仓库 / 提交 | `E:\ViewStage` @ `1d6c09d` + 未提交工作树（本轮优化） |
| 机器 | Windows，Intel(R) UHD Graphics 630（gen-9），Dawn/D3D12 |
| 浏览器 | Microsoft Edge（headless `--headless=new`），WebGPU 时间戳查询可用 |
| 日期 | 2026-12-15（本轮验收） |
| 复测命令 | 见 `4k-baseline.md`；每格 3 次独立进程运行，取 `robustTotal` 中位数 |
| 原始数据 | 临时目录（未提交）：`%TEMP%\opencode\4k-acceptance`（优化后）、`%TEMP%\opencode\vs-baseline-4k-out`（基线） |

`robustTotal = begin.gpuMs + frames.gpuSumExMax + end.gpuMs`，与基线文档同口径。
本机交换链时间戳有已知陈旧值现象，故每格至少 3 次重复，不依赖单次读数。

## 1. 全量测试

```
node --test tests\
→ tests 1263 / suites 292 / pass 1263 / fail 0 / cancelled 0 / skipped 0 / todo 0
```

**0 fail。** 含本轮新增的复位复用、显式 scissor、区间池化/暂存复用、预览懒化与
erase 重放测试。

## 2. 4K 真机复测（主指标）

每格 3 次（不同 Edge 进程），`begin.gpuMs` 在优化后为 `null`（begin 不再做任何
GPU 工作，按 0 计入；其被推迟的工作落在 frames 内，见下方说明）。

| 格 | 次 | begin | frames.exMax | end | **robustTotal** | p50 | max |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A1 4K@dpr1 h200 draw | 1 | null | 2.225 | 0.283 | **2.508** | 0.107 | 0.312 |
| A1 | 2 | null | 2.324 | 0.321 | **2.645** | 0.110 | 0.333 |
| A1 | 3 | null | 2.509 | 0.346 | **2.855** | 0.123 | 0.345 |
| A2 4K@dpr2 h200 draw | 1 | null | 5.842 | 1.242 | **7.084** | 0.260 | 1.361 |
| A2 | 2 | null | 6.263 | 1.528 | **7.791** | 0.272 | 1.476 |
| A2 | 3 | null | 5.806 | 1.324 | **7.130** | 0.241 | 1.481 |
| A3 4K@dpr1 h200 erase | 1 | null | 4.588 | 0.332 | **4.920** | 0.166 | 1.923 |
| A3 | 2 | null | 7.858 | 0.330 | **8.188** | 0.187 | 2.538 |
| A3 | 3 | null | 5.466 | 1.201 | **6.667** | 0.206 | 4.996 |
| A5 4K@dpr1 h800 draw | 1 | null | 2.536 | 0.326 | **2.862** | 0.115 | 2.358 |
| A5 | 2 | null | 2.375 | 0.303 | **2.678** | 0.114 | 0.321 |
| A5 | 3 | null | 2.432 | 0.333 | **2.765** | 0.119 | 0.345 |

12 次运行全部 `allOk = true`、`presentShrunk = true`。表面尺寸与基线一致：
A1/A2/A5 呈现 708×486（A2 backing 1416×972 = CSS×2，dpr2 正确），A3 751×550。

### 判定（中位数）

基线取两列：文档记录值（`4k-baseline.md`）与我本轮在 `HEAD` worktree 中独立复跑的
2 次中位数。两列互证，结论一致。

| 格 | 文档基线 | 我复跑基线 | 优化后（3 次中位） | 对文档 | 对我复跑 | 判定 |
| --- | --- | --- | --- | --- | --- | --- |
| A1 | 11.88 | 11.68 | **2.65** | -77.7% | -77.4% | **达标**（门槛 7.1 = 基线×0.6） |
| A2 | 37.07 | 33.46 | **7.13** | -80.8% | -78.7% | 不回退 ✓ |
| A3 | 11.77 | 11.35 | **6.67** | -43.4% | -41.3% | 不回退 ✓ |
| A5 | 17.23 | 15.78 | **2.77** | -84.0% | -82.5% | 不回退 ✓ |

- 我复跑的基线（A1 11.68 / A2 33.46 / A3 11.35 / A5 15.78）与文档值偏差
  -1.7% / -9.7% / -3.6% / -8.4%，在时间戳陈旧值噪声范围内，文档基线可信。
- **保守口径交叉核对**（不剔除最大帧，`begin + gpuSum + end` 中位数，对我复跑基线）：
  A1 -75.4%、A2 -75.2%、A3 -8.5%、A5 -80.7%。四格全部仍不回退；A3 余量最小。
- **begin 为 null 的说明**：这是「begin 懒化」的真实施工结果（begin.wall 0.2–0.4ms，
  基线约 0.6–1.3s），不是丢数。对 draw，被推迟的首帧成本在 frames 内：优化后
  A1/A5 的 `frames.exMax`（2.38–2.51 / 2.38–2.54）与基线（2.38 / 2.18–2.21）同量级，
  说明并没有把 begin 的成本藏进被 exMax 剔除的那一帧（首帧实测仅 0.06ms 量级）。
  对 erase，历史铺底与重放成本如实落在 frames 里（A3 的 exMax 4.59–7.86 高于基线
  2.87–2.93），A3 的判定没有依赖「把成本移出计量窗口」。

## 3. 108 例语料不回归

```
node tests/canvas/wgpu/bench/bench-node.mjs --repeat 1 --json %TEMP%\opencode\4k-acceptance\corpus-after.json
```

与上一轮的记录 `%TEMP%\opencode\bench-after.json`（2026-12-15 19:10，驻留管线轮，
同一架构）逐用例对比**确定性指标**（不看耗时）：

| 指标 | 上一轮 | 本轮 |
| --- | --- | --- |
| 用例数 | 108 | 108 |
| `redundant_upload_ratio` p50 / max | 1.0053× / 96.56× | 1.0053× / 96.56× |
| `bytes_uploaded` p50 / total | 42808 / 17667664 | 42808 / 17667664 |

`triangles`、`bytes_uploaded`、`buffer_writes`、`draw_calls`、`render_passes`、
`buffers_created`、`textures_created`、`runs`、`strokes` 逐用例比较 **0 处差异**。
（更早的 `bench-before.json` 属于驻留管线之前的架构，不可比。）

## 4. diff 审计

改动文件（`git status`）：`wgpu-renderer.js`、`wgpu-annotation-layer.js`、
`live-preview-wgpu.test.js`、`view-convention.test.js`、`wgpu-resident-document.test.js`、
`gpu-workload.mjs`、`bench-page.mjs`，以及未跟踪的 `4k-baseline.md`。

### 4.1 文件所有权

`src/` 只改了声明所有的两个 wgpu 文件；其余为对应测试与 bench 工具/文档。
无越界改动。

### 4.2 draw 预览跳过历史铺底（等价性）

论证成立。预览画布与主批注表面物理隔离、以 source-over 叠在其上，主表面已含历史
H。预乘 source-over 可结合：`(S over ∅) over H = S over H`，对任意半透明、多次
覆盖都成立；同一笔内多段累积也由结合律保证。历史中的 erase 已烘焙进主表面，
预览无需重放。唯一前提是主表面在预览期间显示的就是 H（视图整笔冻结、提交在主
路径同步完成），旧实现同样依赖这一点。未发现遗漏。

### 4.3 erase 分支（铺底 / 增长 / 重放）

- 首次铺底：`render_document(history, scissor = 呈现子矩形)`，之后逐段增量重绘。
- 增长：只有新呈现矩形越出「已铺历史矩形」才整表重放；重放把历史 + 已提交段
  合并为一次 `render_document`（同一 pass、同一顺序），再把当前段单独提交。
  已提交段只出现一次，顺序不变 → 无双绘。
- 重放后历史矩形按 `ERASE_HISTORY_PAD_*` 外扩并夹取到表面；后续增长落在其中时
  不再重放。任何被新呈现的区域都在最近一次重放的 scissor 内 → 不会留下未铺历史。
- 关键依赖：重放的正确性依赖 `submit_now`（`render_strokes`）把驻留表置为
  `diverged`，使下一次 `render_document` 走整表 clear 重建。当前 `render_strokes`
  无条件置位，且每次重放前必然有一次段提交（已逐路径核对），所以成立；若将来
  改动该不变量，重放会退化为「只补画尾段 + 更大的 scissor」，建议在
  `_replay_erase` 旁注明这一依赖。
- 未找到反例（增长后旧区域、段表重放、scissor 之外）。

### 4.4 共享可变状态

- `rangePool` 被 `rangesPrimary` / `rangesFallback` 共用：fallback 只在 primary
  不被返回时重填，且 `r.ranges` 仅在当帧绘制循环与 `document_stats().ranges`
  （只读 length）中使用，无跨帧引用。`wgpu-integration.js` 只保存 stats 数字，
  不保存数组。
- `syncScratch` 仅在 `_resident_sync` 内使用，`_resident_rebuild` 读取它时清空的是
  另一个数组 `r.strokes`；reset 时清空以释放引用。无别名问题。
- `r.uploaded` / `r.used` 原地改写；`_upload_resident` 之外没有持有旧对象引用的
  调用方。

### 4.5 探针

`git diff` 中没有任何被删除的 `probe_*` 调用；预览 stage 的既有 stats 计数
（begins/submits/strokes/segments/failures/submitsOk/presentsShrunk）全部保留，
只新增 `replays`。`clearOffscreen` 也补了 encoder/pass/submit 计数。

### 4.6 死代码 / 未使用导出

新增符号（`clamp_scissor`、`clearOffscreen`、`_present_geometry`、`_surface_px`、
`_full_rect`、`_contains`、`_pad_rect`、`_ensure_surface`、`_replay_erase`、
`_submit_batch`、`passesOf`、各常量）均有调用点。唯一观察：`stats.replays` 目前
只增不读（诊断计数，未在测试中断言），不算有害死代码。

## 5. 与基线文档的差异

- 基线文档用每格 2 次；本报告用 3 次（验收要求），并额外独立复跑了基线。
- 我复跑的基线 A2/A5 比文档低 8–10%，其余一致；A2 文档值偏高可能与单帧尖峰有关。
- 文档中 `begin.gpu` 有值；优化后为 null（懒化）。`robustTotal` 按 0 计入已说明。
- 文档记录的表面尺寸、`presentShrunk`、`allOk` 在本轮全部复现。

## 6. 疑点与置信度

| # | 疑点 | 影响 | 置信度 |
| --- | --- | --- | --- |
| 1 | A3 方差大（4.92–8.19），重放帧 2–5ms；保守口径余量仅 -8.5% | 不回退结论成立，但 A3 余量最小 | 高（3 次 + 独立基线一致） |
| 2 | `_replay_erase` 依赖 `diverged` 置位这一隐式不变量 | 当前正确；未来改动易踩坑 | 高 |
| 3 | erase 预览叠在主表面之上：擦除出的透明孔会透出下层未擦除历史（旧实现同样如此，属既有架构） | 本轮无回归，非本轮引入 | 中（未做视觉验证） |
| 4 | 时间戳陈旧值现象仍在（A5 一次 2.36ms 尖峰被 exMax 剔除） | 已用多次重复与 p50/exMax 缓解 | 高 |

## 7. 判定汇总

| 验收项 | 结果 |
| --- | --- |
| 全量测试 0 fail | ✅ 1263 pass / 0 fail |
| A1 ≤ 7.1ms | ✅ 2.65ms（-77.7% / 对我复跑基线 -77.4%） |
| A2 不回退 | ✅ 7.13ms vs 37.07 / 33.46 |
| A3 不回退 | ✅ 6.67ms vs 11.77 / 11.35 |
| A5 不回退 | ✅ 2.77ms vs 17.23 / 15.78 |
| 108 例语料不回归 | ✅ 确定性指标逐位一致 |
| diff 审计 | ✅ 无阻塞发现（4 条非阻塞疑点） |
