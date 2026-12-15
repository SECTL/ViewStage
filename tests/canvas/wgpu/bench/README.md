# WebGPU 批注渲染基准（真实内容语料）

用一份**确定性的真实内容语料**（108 个批注场景）驱动当前 WebGPU 批注管线，
在 Node 里以 fake GPU 运行，并开启内置性能探针（`wgpu-perf-probe.js`）采集
每个用例的 CPU 耗时、上传字节、draw / pass / buffer / texture 计数。
用途：给优化建立**每用例基线**，证明「每事件成本不随历史长度增长」。

零依赖：Node ≥ 18 原生 ESM，无 package.json，不需要构建。

```
tests/canvas/wgpu/bench/
├── real-content-corpus.mjs   # 语料（纯数据，LCG 确定性生成）
├── bench-node.mjs            # 基准脚本
└── README.md
```

## 运行

在仓库根目录：

```bash
# 全部 108 个用例，每用例重复 3 次取中位数（默认）
node tests/canvas/wgpu/bench/bench-node.mjs

# 只跑某一类（id 或 category 子串），快速迭代
node tests/canvas/wgpu/bench/bench-node.mjs --filter dense-notes --repeat 1

# 输出全部原始数字（每用例、每次重复、聚合）
node tests/canvas/wgpu/bench/bench-node.mjs --json bench-out.json
```

选项：

| 选项 | 说明 |
| --- | --- |
| `--json <path>` | 写 JSON：runtime / args / 语料元数据 / 聚合 / 每用例指标 / 每次重复的原始数据 |
| `--filter <str>` | 只跑 `id` 或 `category` 包含该子串的用例 |
| `--repeat <N>` | 每用例重复 N 次取中位数（默认 3）。每次重复前都重新 warmup，互不影响 |
| `-h, --help` | 帮助 |

整轮默认参数约 10 秒内完成（fake GPU 很便宜，成本主要在当前管线的 CPU 路径）。

## 语料模型（`real-content-corpus.mjs`）

12 个类别 × 9 个用例 = **108** 个用例。每类覆盖不同画布尺寸
（800×600 / 1280×720 / 1920×1080 / 2560×1440 / 3840×2160）、缩放
（0.5 .. 3）和颜色 / 笔宽，模拟真实批注内容：

| category | 模拟内容 | 历史规模 |
| --- | --- | --- |
| `signature` | 签名：长草书多段 + 花体 + 顿笔点 | 1–7 笔 |
| `underline-markup` | 下划线 / 波浪重点线 / 双划线 | 2–9 笔 |
| `circle-annotation` | 绕文字块的闭合圈注（可双圈）+ 旁注线 | 1–7 笔 |
| `notes-page` | 整页手写笔记（逐行逐词、含标点） | **恰好 300 笔** |
| `dense-notes` | 密集小字笔记（更小字号、更密行距） | **恰好 800 笔** |
| `highlight` | 荧光笔：半透明宽笔扫过文本行 + 少量钢笔批注 | 2–6 笔 |
| `eraser-mix` | 橡皮混用：手写与擦除交错排列 | 36–55 笔 |
| `variable-width` | 变宽笔迹：`storedWidths` / `variableWidths`（pen effect full / limited） | 4–12 笔 |
| `dots-ticks` | 点阵顿笔 + 勾选短划 | 71–126 笔 |
| `huge-4k` | 3840×2160 画布上的多块笔记 + 圈注 + 荧光笔 | 约 400 笔 |
| `arrows-zigzag` | 带尖角的折线箭头（折线 + 两翼） | 2–10 笔 |
| `marathon` | 单笔 2000 个点段的连续马拉松书写 | 1 笔 |

用例结构：

```js
{
  id: 'notes-page-01',
  category: 'notes-page',
  canvas: { w, h },
  scale: 1.25,
  strokes: [ /* 事件前的完整历史 */ ],
  action: { kind: 'append' | 'undo' | 'erase' | 'view', stroke? },
  config?: { penEffectMode: 'full' },   // 可选：覆盖 DRAW_CONFIG
}
```

笔画格式与 `stroke-renderer` 同构：
`{ type:'draw'|'erase', color, lineWidth|eraserSize, points:[{fromX,fromY,toX,toY}], storedWidths?, variableWidths? }`。

**确定性**：LCG（与 `wgpu-geometry-perf.test.js` 同款数值），每个
（类别, 用例）独立 seed → 同一 seed 在任何机器 / 引擎上产出逐位相同的数据。
`buildCorpus()` 返回缓存的数组；`CATEGORIES` 导出类别元数据。

## 事件模型（每用例测量什么）

真实交互里每次落笔 / 抬笔 / 撤销 / 缩放都会把**完整历史**交给
`render_all(strokes, view)`。基准对每个用例：

1. 新建 fake GPU / 画布 / 接入层；
2. **warmup**：把「事件前」历史渲染到表面（冷启动指标单独记为 `cold`）；
3. `probe_reset()` 后渲染「事件后」状态并测量：

| action | 事件前 → 事件后 |
| --- | --- |
| `append` | 历史 → 历史 + 一笔新手写 |
| `erase` | 历史 → 历史 + 一笔橡皮 |
| `undo` | 历史 → 历史去掉最后一笔 |
| `view` | 历史不变，DPR 改变（表面失效 → 全量重绘） |

每次重复都重新建环境，因此重复之间没有状态残留，数字可复现。

## 指标定义

每用例报告 N 次重复的**中位数**（`per_repeat` 里保留每次的原始值）：

| 指标 | 定义 |
| --- | --- |
| `geometry_build_ms` | 探针 phase `geometry_build`：笔画镶嵌成顶点数据的耗时。append/erase = 只算新笔画；undo/view = 0（驻留管线直接复用/截断） |
| `resident_sync_ms` | 探针 phase `resident_sync`：快照 LCP 对比 + 追加笔画的镶嵌 + 区间/剔除决策 |
| `cpu_ms` | `await render_all(...)` 的墙钟耗时（JS 编码 + 提交；不含 GPU 执行） |
| `bytes_uploaded` | `queue.writeBuffer` 字节数（几何 + uniform），由探针计数 |
| `buffer_writes` | `queue.writeBuffer` 调用次数 |
| `draw_calls` | 本次事件的 `drawIndexed` 次数（= 绘制区间数） |
| `render_passes` | 本次事件的 render pass 数（提交一次 = accumulate + present = 2） |
| `buffers_created` | 本次事件新建的 GPU buffer 数（稳态应为 0；> 0 = 驻留容量增长导致整表重传） |
| `textures_created` | 本次事件新建的离屏纹理数（DPR 变化时为 1） |
| `runs` | 完整历史按 draw/erase 连续段切出的 run 数 |
| `strokes` | 完整历史的笔画数 |
| `triangles` | 本次事件实际提交的三角形数（append/erase = 只算新增笔画；undo/view = 整表重绘的可见区间） |
| `redundant_upload_ratio` | `bytes_uploaded ÷ 新笔画单独几何的字节数`（append/erase 可算；undo/view 为 null）。理想值 ≈ 1.0（只传新笔画，另加每帧 32B uniform） |
| `cold.*` | warmup（事件前历史）的同类指标：建表面 / 驻留 buffer / 纹理 / 管线 + 全量镶嵌的真实冷启动成本 |

## 验收约定

**核心约定：每事件的 GPU / CPU 成本不得随历史长度增长。**

- 本基准的检查方式（append 类用例）：历史从 300（`notes-page`）到 800
  （`dense-notes`）再到约 400（`huge-4k`）时，
  `geometry_build_ms` / `bytes_uploaded` / `buffers_created` 应保持平坦，
  `redundant_upload_ratio` 应 ≈ 1.0。任何随历史线性增长的指标都是优化目标。
- **GPU 利用率目标：< 7% 的 60Hz 帧预算**，即每事件 < 16.67ms × 7% ≈ **1.17ms**。
  fake GPU 不做光栅化，无法测真实 GPU 时间：本基准用确定性的
  `triangles` / `draw_calls` / `bytes_uploaded` 作为 GPU 工作量代理，`cpu_ms`
  作为 CPU 预算代理；真机上用探针的 `gpuMs`（timestamp-query 可用时）对 7% 目标做最终判定。
- `undo` / `view` 目前是「整表重建 / 全量重绘」语义，其成本天然随历史增长
  （`triangles` ≈ 全历史）；它们与 append 一样是基线的一部分，用于衡量后续优化。
- 注意 fake GPU 不模拟光栅化成本：宽荧光笔、4K 表面与真实 GPU 的像素成本
  不会体现在这里，只体现在三角形数与上传字节上。

## 读数提示

- 耗时随机器 / 负载浮动；**字节与计数类是确定性的**（相同代码 + Node 版本下逐次一致），
  适合做回归对比。对比两次运行请用 `--json` 的输出而不是肉眼比表格。
- `geometry_build_ms` 与 `resident_sync_ms` 是探针内部计时；`cpu_ms` 是外部墙钟，
  包含 await / 事件循环开销，二者不要混用。
- `runs` / `strokes` 描述的是完整历史（接入层计数），不是本次增量。
