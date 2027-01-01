/**
 * 预览提交合并（K 点/批）—— sink 路径性能优化（2026-12-15）。
 *
 * 测绘结论（tests/canvas/batch-draw/bench-live-preview.mjs，120 点/笔、每点一
 * flush、fake GPU）：笔效 off 时每笔 7.2ms 中 93% 耗在异步 sink 提交（L4 预览桥
 * + L5 预览 stage 的 build_stroke/lastSubmit/render），而提交的**段数**并未减少
 * ——纯属「每输入事件一次提交」的固定开销。把 K 个增量段攒成一条 stroke 一次提交：
 *   K=1 4.113ms / 120 次；K=2 2.426ms / 60 次（-41%）；K=3 1.768ms / 40 次（-57%）；
 *   K=4 2.579ms / 30 次（反升：分摊收益饱和）。
 * 故取 K=3，并把启动开关交给 sink 能力协商（见 set_preview_sink）。
 *
 * 语义不变式：合并只改「提交节奏」，不改段表内容 —— 笔效宽度逐字按原节奏算、
 * 每批只交本批新增段（不再补前导节点：预览 stage 按整笔累积重建完整几何，
 * 重复前导段会在整笔中产生重复节点并把批边界画成毛刺）；
 * 落笔收尾（handle_end）与运行期回退都把残留未提交段补齐，不丢段不乱序。
 */

// PERF-PROBE（P3，wgpu-perf-probe.js，默认关闭）：输入热路径**只计数不计时**。
// 探针模块零依赖、体积极小、Node 安全（静态 import 不破坏 headless 测试）；
// 计数点全部是 probe_enabled() 一行守卫——禁用态零开销、Canvas2D/WGPU 路径
// 零行为变化。揭示：双闸门命中率（K 满批 vs 10ms 时间闸门）与每 flush 提交
// 次数，验证 K=3 收益在真实输入节奏下不衰减。
import { probe_count, probe_enabled } from './wgpu/wgpu-perf-probe.js';

/** 默认合并上限（sink 以 batching:true 声明时的兜底） */
const SINK_BATCH_DEFAULT = 3;
/** 时间闸门：距上次提交 ≥10ms 也放行 —— 稀疏输入时预览延迟不受 K 约束 */
const SINK_BATCH_GATE_MS = 10;

class RealtimeBatchDrawManager {
    constructor() {
        this.pendingCommands = [];
        this.pendingCount = 0;
        this.drawRafId = null;
        this.drawInterval = 1000 / 60;
        this.lastDrawTime = 0;
        this.lastType = null;
        this.lastColor = null;
        this.lastLineWidth = null;

        this.currentFps = 60;
        this.minFps = 15;
        this.maxFps = 60;
        this.fpsStep = 5;

        this.drawTimes = [];
        this.drawTimesMax = 10;

        this.commandCounts = [];
        this.commandCountsMax = 5;

        this.frameRateMode = 'adaptive';
        this.lastAdjustTime = 0;
        this.adjustCooldown = 100;

        this.LOW_LOAD_FPS = 60;
        this.MEDIUM_LOAD_FPS = 45;
        this.HIGH_LOAD_FPS = 30;
        this.CRITICAL_LOAD_FPS = 20;

        this.LOW_LOAD_THRESHOLD = 10;
        this.MEDIUM_LOAD_THRESHOLD = 30;
        this.HIGH_LOAD_THRESHOLD = 50;

        this.lastBatchMoveTime = 0;

        this._strokeStart = true;
        this._totalSegments = 0;
        this._lastMidX = null;
        this._lastMidY = null;
        this._lastToX = null;
        this._lastToY = null;
        this._speedBuffer = [];
        this._storedWidths = [];
        this._segmentTimes = [];
        this._penEffectMode = 'off';
        // 真实笔感（settings.penRealFeelEnabled）：独立状态，与 _penEffectMode 不共享。
        this._realFeelState = null;
        this._realFeelAllDraw = true;
        this._realFeelWarned = false;
        this._last_point_time = 0;
        this._dirtyBoundsCanvas = null;
        this._limitedTailWidth = null;
        this._strokeGroupId = 0;

        this._overlayCanvas = null;
        this._overlayCtx = null;
        this._overlayTransformScale = 0;
        this._overlayTransformX = 0;
        this._overlayTransformY = 0;
        this._overlayDpr = 1;
        this._overlayDprSettleTimerId = null;
        this._overlayDprSettleMs = 300;
        // 笔画进行中标记：overlay resize 会清空内容（进行中的笔迹闪断），
        // 期间的 DPR 调整请求顺延到笔画结束（batch_draw_handle_end）
        this._strokeActive = false;
        this._deferredOverlayDpr = null;
        // 最近绘制耗时滚动样本与外部性能回调（如摄像头预览自适应帧率）
        this._drawTimes = [];
        this._perfHook = null;
        this._perfLastEmit = 0;

        this._tileRenderer = null;
        this.eraserShape = 'square';
        this.ellipseMode = false;

        // ---- WebGPU 实时预览接管（sink 协议，见 set_preview_sink） ----
        // 未安装 sink 时全部绘制路径与改造前逐字一致（Canvas2D overlay 现状）。
        this._previewSink = null;
        // ---- 预览提交合并（K 点/批）状态 ----
        this._sinkBatchLimit = 0;        // 合并上限 K；0 = 不合并（sink 未声明 batching 能力）
        this._sinkBatchGateMs = SINK_BATCH_GATE_MS;
        this._sinkLastSubmitMs = 0;      // 上次提交时刻（本笔未提交过时 = 笔画起点）：时间闸门基准
        this._sinkQueue = [];            // 已生成未提交的增量段（保序；收尾/回退必须补齐）
        // ---- 瞬态中间对象池（仅在下游确认不保留引用处复用，逐项论证见 _sink_submit_batch 注释）----
        this._boundsBoxPool = [];        // dirty bounds 盒（每笔 1 次分配，跨笔复用）
        this._erasePathPool = [];        // 擦除瓦片路径 {fromX,fromY,toX,toY}（flush 内瞬态）
        this._eraseEntryPool = [];       // 擦除瓦片分组 {paths,lineWidths}（flush 内瞬态）
    }

    /**
     * 计算覆盖层 DPR。
     * 覆盖层是屏幕空间画布（position: fixed 覆盖视口），DPR 超过 devicePixelRatio
     * 对显示无增益，仅浪费显存。因此以 display_dpr 作为硬上限。
     * @param {number} scale - 当前画布缩放比例
     * @returns {number} 覆盖层 DPR
     */
    _calc_overlay_dpr(scale) {
        const cfg = window.DRAW_CONFIG ?? {};
        if (cfg.overlayDpr != null && cfg.overlayDpr > 0) return cfg.overlayDpr;
        if (cfg.dynamicDprEnabled === false) return Math.min(cfg.dpr ?? 1, 2);
        return 1;
    }

    update_overlay_dpr(scale, force) {
        if (this._strokeActive) {
            // 笔画进行中：resize overlay 会清空已绘制内容导致笔迹闪断，
            // 暂存请求，待 batch_draw_handle_end 时补执行
            this._deferredOverlayDpr = { scale, force };
            if (this._overlayDprSettleTimerId != null) {
                clearTimeout(this._overlayDprSettleTimerId);
                this._overlayDprSettleTimerId = null;
            }
            return;
        }
        if (this._overlayDprSettleTimerId != null) {
            clearTimeout(this._overlayDprSettleTimerId);
            this._overlayDprSettleTimerId = null;
        }
        this._overlayDprSettleTimerId = setTimeout(() => {
            this._overlayDprSettleTimerId = null;
            const targetDpr = this._calc_overlay_dpr(scale);
            if (targetDpr !== this._overlayDpr || force) {
                this._apply_overlay_dpr(targetDpr);
            }
        }, this._overlayDprSettleMs);
    }

    /** 注册绘制性能采样回调（参数为最近 20 次 flush 的平均耗时 ms），节流 500ms */
    set_perf_hook(fn) {
        this._perfHook = typeof fn === 'function' ? fn : null;
    }

    _apply_overlay_dpr(newDpr) {
        if (!this._overlayCanvas) return;
        const screenW = window.DRAW_CONFIG?.screenW || 1;
        const screenH = window.DRAW_CONFIG?.screenH || 1;
        this._overlayDpr = newDpr;
        this._overlayCanvas.width = Math.ceil(Math.max(1, screenW * newDpr));
        this._overlayCanvas.height = Math.ceil(Math.max(1, screenH * newDpr));
        this._overlayTransformScale = 0;
        this._overlayTransformX = 0;
        this._overlayTransformY = 0;
    }

    init_overlay(container, screenW, screenH, dpr) {
        this._overlayCanvas = document.createElement('canvas');
        this._overlayCanvas.className = 'canvas-tile draw-overlay';
        this._overlayDpr = this._calc_overlay_dpr(window.state.scale || 1);
        this._overlayCanvas.width = Math.ceil(screenW * this._overlayDpr);
        this._overlayCanvas.height = Math.ceil(screenH * this._overlayDpr);
        this._overlayCanvas.style.width = screenW + 'px';
        this._overlayCanvas.style.height = screenH + 'px';
        container.appendChild(this._overlayCanvas);
        this._overlayCtx = this._overlayCanvas.getContext('2d', { willReadFrequently: false });
        if (!this._overlayCtx) {
            console.error('batch-draw: 无法获取 overlay canvas 上下文');
            return;
        }
        this._overlayCtx.imageSmoothingEnabled = false;
        this._overlayTransformScale = 0;
        this._overlayTransformX = 0;
        this._overlayTransformY = 0;
    }

    resize_overlay(screenW, screenH, dpr) {
        if (this._overlayCanvas) {
        this._overlayDpr = this._calc_overlay_dpr(window.state.scale || 1);
            this._overlayCanvas.width = Math.ceil(screenW * this._overlayDpr);
            this._overlayCanvas.height = Math.ceil(screenH * this._overlayDpr);
            this._overlayCanvas.style.width = screenW + 'px';
            this._overlayCanvas.style.height = screenH + 'px';
        }
        this._overlayTransformScale = 0;
        this._overlayTransformX = 0;
        this._overlayTransformY = 0;
    }

    destroy_overlay() {
        if (this._overlayCanvas && this._overlayCanvas.parentNode) {
            this._overlayCanvas.parentNode.removeChild(this._overlayCanvas);
        }
        this._overlayCanvas = null;
        this._overlayCtx = null;
    }

    /**
     * 安装实时预览接管 sink（WebGPU 接管批注层时，进行中的一笔改画在 GPU 预览
     * 表面上，不再画 Canvas2D overlay）。sink 协议：
     *   submit_segments(items) —— 一次 flush 的增量段（已含笔效宽度）；
     *   end(tailItems)        —— 笔画结束：末段收尾 + 预览表面销毁；
     *   batching?: number|true —— 可选：声明支持「K 点合并提交」（见文件头说明）。
     * 传入 null/不满足协议的对象即卸载（回退 Canvas2D overlay）。
     *
     * 合并能力协商：sink 以 batching:K（K≥2，或 true = 缺省 3）声明支持后，本类
     * 才把多次 flush 的增量段攒成一条 stroke 一次提交；未声明的 sink 保持
     * 「一 flush 一提交」的原始节奏（既有调用方与测试替身行为逐字不变）。
     * @param {{submit_segments:Function,end?:Function,batching?:number|boolean}|null} sink
     * @returns {Object|null} 实际安装的 sink
     */
    set_preview_sink(sink) {
        this._previewSink = (sink && typeof sink.submit_segments === 'function') ? sink : null;
        // 合并上限随 sink 重新协商（卸载 = 0）
        this._sinkBatchLimit = this._parse_sink_batching(this._previewSink);
        if (!this._previewSink) {
            this._sinkLastSubmitMs = 0;
            // 注意：此处不清 _sinkQueue —— 卸载瞬间可能还有未提交残留段，
            // 由 take_sink_pending() 或下一次 flush 的安全网接管（绝不丢段）
        }
        return this._previewSink;
    }

    /**
     * 解析 sink 声明的合并上限（batching:数字 | true）。
     * @param {Object|null} sink
     * @returns {number} K（≥2）或 0（不合并）
     */
    _parse_sink_batching(sink) {
        if (!sink) return 0;
        const b = sink.batching;
        const k = (b === true) ? SINK_BATCH_DEFAULT
            : (typeof b === 'number') ? b
                : (b && typeof b === 'object') ? b.limit : 0;
        return (Number.isFinite(k) && k >= 2) ? Math.floor(k) : 0;
    }

    /** 缩放期间隐藏 overlay，释放 GPU 合成层 */
    hide_overlay() {
        if (this._overlayCanvas) this._overlayCanvas.style.visibility = 'hidden';
    }

    /** 缩放结束后恢复 overlay */
    show_overlay() {
        if (this._overlayCanvas) this._overlayCanvas.style.visibility = '';
    }

    _sync_overlay_transform() {
        if (!this._overlayCtx) return;
        const dpr = this._overlayDpr;
        const scale = window.state.scale || 1;
        const canvasX = window.state.canvasX || 0;
        const canvasY = window.state.canvasY || 0;
        if (this._overlayTransformScale === scale &&
            this._overlayTransformX === canvasX &&
            this._overlayTransformY === canvasY) {
            return;
        }
        this._overlayTransformScale = scale;
        this._overlayTransformX = canvasX;
        this._overlayTransformY = canvasY;
        this._overlayCtx.setTransform(scale * dpr, 0, 0, scale * dpr, canvasX * dpr, canvasY * dpr);
    }

    clear_overlay() {
        if (!this._overlayCtx) return;
        this._overlayCtx.setTransform(1, 0, 0, 1, 0, 0);

        if (this._dirtyBoundsCanvas) {
            const s = window.state.scale || 1;
            const dpr = this._overlayDpr;
            const ox = (window.state.canvasX || 0) * dpr;
            const oy = (window.state.canvasY || 0) * dpr;
            const x = Math.floor(this._dirtyBoundsCanvas.x * s * dpr + ox - 1);
            const y = Math.floor(this._dirtyBoundsCanvas.y * s * dpr + oy - 1);
            const w = Math.ceil((this._dirtyBoundsCanvas.x2 - this._dirtyBoundsCanvas.x) * s * dpr + 2);
            const h = Math.ceil((this._dirtyBoundsCanvas.y2 - this._dirtyBoundsCanvas.y) * s * dpr + 2);
            const cw = this._overlayCanvas.width;
            const ch = this._overlayCanvas.height;
            const clampX = Math.max(0, Math.min(x, cw));
            const clampY = Math.max(0, Math.min(y, ch));
            const clampW = Math.max(0, Math.min(w, cw - clampX));
            const clampH = Math.max(0, Math.min(h, ch - clampY));
            if (clampW > 0 && clampH > 0) {
                this._overlayCtx.clearRect(clampX, clampY, clampW, clampH);
            }
        } else {
            this._overlayCtx.clearRect(0, 0, this._overlayCanvas.width, this._overlayCanvas.height);
        }
        this._release_bounds_box();
        this._overlayTransformScale = 0;
        this._overlayTransformX = 0;
        this._overlayTransformY = 0;
    }

    _each_visible_tile(fn) {
        const tr = this._tileRenderer || window.tileRenderer;
        if (!tr) return;
        const keys = tr.get_visible_keys();
        for (const info of tr.tileInfos) {
            if (keys.has(info.key)) {
                const ctx = info.ctx;
                // 瓦片表面未初始化（WebGPU 批注模式：init.js 跳过 init_tiles，
                // tileInfos 条目存在但 ctx 为空）→ 无可配置的 2D 上下文，跳过。
                // 旧实现直接 ctx.save() → 首个 pointerdown 抛异常、该笔丢失。
                if (!ctx) continue;
                const dpr = info.dpr;
                ctx.save();
                ctx.setTransform(dpr, 0, 0, dpr,
                    -info.rect.x * dpr, -info.rect.y * dpr);
                ctx.imageSmoothingEnabled = false;
                ctx.lineCap = 'round';
                ctx.lineJoin = 'round';
                fn(ctx, info);
                ctx.restore();
            }
        }
    }

    _each_tile(x1, y1, x2, y2, fn, padding = 0) {
        const tr = this._tileRenderer || window.tileRenderer;
        if (!tr) return;
        const infos = tr.infos_for_segment(x1, y1, x2, y2, padding);
        for (const info of infos) {
            const ctx = info.ctx;
            const dpr = info.dpr;
            ctx.save();
            ctx.setTransform(dpr, 0, 0, dpr,
                -info.rect.x * dpr, -info.rect.y * dpr);
            ctx.lineCap = 'round';
            ctx.lineJoin = 'round';
            fn(ctx);
            ctx.restore();
        }
    }

    batch_draw_update_frame_rate(mode) {
        this.frameRateMode = mode;

        if (mode === 'low') {
            this.currentFps = 30;
            this.drawInterval = 1000 / 30;
        } else if (mode === 'high') {
            this.currentFps = 60;
            this.drawInterval = 1000 / 60;
        } else {
            this.currentFps = 60;
            this.drawInterval = 1000 / 60;
        }
    }

    get is_adaptive() {
        return this.frameRateMode === 'adaptive';
    }

    batch_draw_calc_target_fps(commandCount) {
        if (commandCount < this.LOW_LOAD_THRESHOLD) {
            return this.LOW_LOAD_FPS;
        } else if (commandCount < this.MEDIUM_LOAD_THRESHOLD) {
            return this.MEDIUM_LOAD_FPS;
        } else if (commandCount < this.HIGH_LOAD_THRESHOLD) {
            return this.HIGH_LOAD_FPS;
        } else {
            return this.CRITICAL_LOAD_FPS;
        }
    }

    batch_draw_calc_adjust_fps(drawTime, commandCount) {
        const now = performance.now();
        if (now - this.lastAdjustTime < this.adjustCooldown) {
            return;
        }
        this.lastAdjustTime = now;

        this.drawTimes.push(drawTime);
        if (this.drawTimes.length > this.drawTimesMax) {
            this.drawTimes.shift();
        }

        this.commandCounts.push(commandCount);
        if (this.commandCounts.length > this.commandCountsMax) {
            this.commandCounts.shift();
        }

        const avgDrawTime = this.drawTimes.reduce((a, b) => a + b, 0) / this.drawTimes.length;
        const avgCommandCount = this.commandCounts.reduce((a, b) => a + b, 0) / this.commandCounts.length;

        const targetFps = this.batch_draw_calc_target_fps(avgCommandCount);
        const currentFrameTime = 1000 / this.currentFps;

        if (avgDrawTime > currentFrameTime * 1.5) {
            const newFps = Math.max(this.minFps, this.currentFps - this.fpsStep);
            if (newFps !== this.currentFps) {
                this.currentFps = newFps;
                this.drawInterval = 1000 / this.currentFps;
            }
        } else if (this.currentFps < targetFps && avgDrawTime < currentFrameTime * 0.7) {
            const newFps = Math.min(targetFps, this.currentFps + this.fpsStep);
            if (newFps !== this.currentFps) {
                this.currentFps = newFps;
                this.drawInterval = 1000 / this.currentFps;
            }
        }
    }

    batch_draw_fetch_stats() {
        return {
            currentFps: this.currentFps,
            targetFps: this.batch_draw_calc_target_fps(this.pendingCount),
            pendingCount: this.pendingCount,
            avgDrawTime: this.drawTimes.length > 0
                ? this.drawTimes.reduce((a, b) => a + b, 0) / this.drawTimes.length
                : 0,
            frameRateMode: this.frameRateMode
        };
    }

    batch_draw_create_command(type, fromX, fromY, toX, toY, color, lineWidth, pressure) {
        // PERF-PROBE(P3): 输入点计数（热路径；禁用态零开销）
        if (probe_enabled()) probe_count('input_points');
        const idx = this.pendingCount++;
        if (idx >= this.pendingCommands.length) {
            this.pendingCommands.push({ type, fromX, fromY, toX, toY, color, lineWidth, pressure,
                originalLineWidth: lineWidth, rawWidth: false });
        } else {
            const cmd = this.pendingCommands[idx];
            cmd.type = type;
            cmd.fromX = fromX;
            cmd.fromY = fromY;
            cmd.toX = toX;
            cmd.toY = toY;
            cmd.color = color;
            cmd.lineWidth = lineWidth;
            // 池化对象必须逐字段覆盖：上一笔的压力残留会让新笔画被误判
            cmd.pressure = pressure;
            cmd.originalLineWidth = lineWidth;
            cmd.rawWidth = false;
        }

        // 最后一次移动的时刻：收笔时据此判断尾部是否已经停顿。
        this._last_point_time = performance.now();

        if (this.is_adaptive && this.pendingCount === 1) {
            const targetFps = this.batch_draw_calc_target_fps(1);
            if (this.currentFps > targetFps) {
                this.currentFps = targetFps;
                this.drawInterval = 1000 / this.currentFps;
            } else if (this.currentFps < targetFps) {
                /* 负载已降为单笔，快速恢复帧率降低感知延迟 */
                this.currentFps = Math.min(targetFps, this.currentFps + this.fpsStep * 2);
                this.drawInterval = 1000 / this.currentFps;
            }
        }

        this.batch_draw_setup_schedule();
    }

    /**
     * 把预先算好宽度的段命令直接灌入待绘队列（rawWidth=true：flush 不做笔效
     * 宽度重算）。用途：WGPU 预览运行期失败后，把已提交给预览表面的段原样
     * 回放到 Canvas2D overlay，保证预览连续（宽度与实时预览逐字一致）。
     * @param {Array<{type:string,fromX:number,fromY:number,toX:number,toY:number,color:string,lineWidth:number}>} list
     * @returns {number} 入队段数
     */
    batch_draw_submit_raw_commands(list) {
        const n = this._enqueue_raw_commands(list);
        if (n > 0) this.batch_draw_setup_schedule();
        return n;
    }

    /**
     * 把预先算好宽度的段命令原样灌入待绘队列（rawWidth=true：flush 不做笔效
     * 宽度重算）。**不触发 RAF 调度** —— 调用方自行决定 flush 时机：
     * 运行期回退回放走 batch_draw_submit_raw_commands（公有），合并残留补齐走这里。
     * @param {Array<{type:string,fromX:number,fromY:number,toX:number,toY:number,color:string,lineWidth:number}>} list
     * @returns {number} 入队段数
     */
    _enqueue_raw_commands(list) {
        if (!Array.isArray(list) || list.length === 0) return 0;
        let idx = this.pendingCount;
        for (const c of list) {
            const cmd = (idx < this.pendingCommands.length)
                ? this.pendingCommands[idx]
                : (this.pendingCommands[idx] = {
                    type: null, fromX: 0, fromY: 0, toX: 0, toY: 0,
                    color: null, lineWidth: 0, originalLineWidth: 0, rawWidth: false
                });
            cmd.type = c.type;
            cmd.fromX = c.fromX;
            cmd.fromY = c.fromY;
            cmd.toX = c.toX;
            cmd.toY = c.toY;
            cmd.color = c.color;
            cmd.lineWidth = c.lineWidth;
            cmd.originalLineWidth = c.lineWidth;
            cmd.rawWidth = true;
            idx++;
        }
        this.pendingCount = idx;
        return list.length;
    }

    /**
     * 取出合并缓冲里尚未提交的残留段（供 sink 运行期失败后的原样回放：调用方先
     * 回放已提交段，再回放本方法返回的残留段，拼接即全量且保序）。
     * 取出后缓冲清空；无残留返回空数组。
     * @returns {Array<Object>} 残留段表（保序）
     */
    take_sink_pending() {
        const q = this._sinkQueue;
        if (q.length === 0) return [];
        this._sinkQueue = [];
        return q;
    }

    /**
     * sink 已卸载但缓冲仍有残留段：并入待绘队列（rawWidth 回放，绝不因卸载丢段）。
     * **前插**：残留段的生成时刻早于任何当前待绘命令，必须排在它们之前，否则
     * 回退到 overlay 的笔迹会乱序。
     */
    _sink_adopt_pending() {
        const left = this.take_sink_pending();
        const n = left.length;
        if (n === 0) return 0;
        const cmds = this.pendingCommands;
        const base = this.pendingCount;
        // 后移现有待绘命令 n 个槽位（从高到低拷贝，原地安全）
        for (let i = base - 1; i >= 0; i--) {
            const src = cmds[i];
            let dst = cmds[i + n];
            if (!dst) {
                dst = {
                    type: null, fromX: 0, fromY: 0, toX: 0, toY: 0,
                    color: null, lineWidth: 0, originalLineWidth: 0, rawWidth: false
                };
                cmds[i + n] = dst;
            }
            dst.type = src.type;
            dst.fromX = src.fromX;
            dst.fromY = src.fromY;
            dst.toX = src.toX;
            dst.toY = src.toY;
            dst.color = src.color;
            dst.lineWidth = src.lineWidth;
            dst.originalLineWidth = src.originalLineWidth;
            dst.rawWidth = src.rawWidth;
        }
        // 残留段写进前 n 槽（rawWidth：宽度即实时预览真值，不做笔效重算）
        for (let j = 0; j < n; j++) {
            const c = left[j];
            let cmd = cmds[j];
            if (!cmd) {
                cmd = {
                    type: null, fromX: 0, fromY: 0, toX: 0, toY: 0,
                    color: null, lineWidth: 0, originalLineWidth: 0, rawWidth: false
                };
                cmds[j] = cmd;
            }
            cmd.type = c.type;
            cmd.fromX = c.fromX;
            cmd.fromY = c.fromY;
            cmd.toX = c.toX;
            cmd.toY = c.toY;
            cmd.color = c.color;
            cmd.lineWidth = c.lineWidth;
            cmd.originalLineWidth = c.lineWidth;
            cmd.rawWidth = true;
        }
        this.pendingCount = base + n;
        return n;
    }

    /**
     * 提交合并缓冲中的一批新增段（每段只提交一次，不补前导节点）。
     *
     * 生命周期（对象池安全边界）：交出的 items 数组中，**段对象不由本类池化复用**
     * —— 预览桥 recorded 会把它们留到整笔结束（失败回放真值），预览 stage 的
     * last_submit 也浅拷贝保留同一批对象（诊断/测试快照）；数组本身每批新建后
     * 不再改写（预览 stage 的 Promise 链异步消费），因此可以直接交出。
     * @param {Object} sink
     * @returns {boolean} 是否发生了提交
     */
    _sink_submit_batch(sink) {
        // PERF-PROBE(P3): 提交调用总数（入口计数：含双闸门路径与 handle_end 残留
        // 补齐；与 sink_submits 之差 = 非闸门路径调用。禁用态零开销）
        if (probe_enabled()) probe_count('sink_batches');
        const q = this._sinkQueue;
        const n = q.length;
        if (n === 0) return false;
        const items = q;
        this._sinkQueue = [];
        this._sinkLastSubmitMs = performance.now();
        try {
            const p = sink.submit_segments(items);
            // 只在边界挂一次 catch（不再 Promise.resolve 包一层再 catch）：
            // P3 实测 Promise.resolve(p).catch(cb) 557ns vs 直接对 p 挂 catch ~6ns 量级
            if (p && typeof p.catch === 'function') p.catch(() => { /* sink 内部已回退 */ });
        } catch (err) {
            console.warn('batch-draw: 预览表面提交失败：', err);
        }
        return true;
    }

    batch_draw_setup_schedule() {
        if (this.drawRafId !== null) return;

        const now = performance.now();
        const timeSinceLastDraw = now - this.lastDrawTime;

        if (timeSinceLastDraw >= this.drawInterval) {
            this.batch_draw_handle_flush();
        } else {
            this.drawRafId = requestAnimationFrame(() => {
                this.drawRafId = null;
                this.batch_draw_handle_flush();
            });
        }
    }

    _calc_pen_line_width(speed, baseWidth, lastLineWidth, dist) {
        const minRatio = window.DRAW_CONFIG?.penMinWidthRatio ?? 0.4;
        const speedScale = Math.max(0.4, Math.min(2.5, baseWidth / 4));
        const maxSpeed = 2.5 * speedScale;
        const minSpeed = 0.2 * speedScale;

        let lineWidth;
        if (speed >= maxSpeed) {
            lineWidth = baseWidth * minRatio;
        } else if (speed <= minSpeed) {
            lineWidth = baseWidth;
        } else {
            const ratio = (speed - minSpeed) / (maxSpeed - minSpeed);
            const eased = ratio * ratio * (3 - 2 * ratio);
            lineWidth = baseWidth - eased * (baseWidth * minRatio);
        }

        const blend = Math.max(0.3, Math.min(0.85, 1 - dist / (baseWidth * 3)));
        lineWidth = lineWidth * (1 - blend) + lastLineWidth * blend;

        const maxDelta = baseWidth * 0.12;
        lineWidth = Math.min(lastLineWidth + maxDelta, Math.max(lastLineWidth - maxDelta, lineWidth));

        return Math.max(0.5, lineWidth);
    }

    _apply_start_taper(lineWidth, baseWidth, segmentIndex, totalInBatch) {
        const globalIndex = this._totalSegments + segmentIndex;
        if (globalIndex < 4) {
            const taperT = (globalIndex + 1) / 4;
            const eased = taperT * taperT * (3 - 2 * taperT);
            const minStart = baseWidth * 0.2;
            return minStart + (lineWidth - minStart) * eased;
        }
        return lineWidth;
    }


    /* FuzzyContains：两矩形间交面积 ≥ min(面积)×percent% 时认为重叠 */
    _fuzzy_contains(r1, r2, percent) {
        const ix = Math.max(r1.x, r2.x);
        const iy = Math.max(r1.y, r2.y);
        const ix2 = Math.min(r1.x + r1.w, r2.x + r2.w);
        const iy2 = Math.min(r1.y + r1.h, r2.y + r2.h);
        const iw = Math.max(0, ix2 - ix);
        const ih = Math.max(0, iy2 - iy);
        if (iw === 0 || ih === 0) return null;
        const a1 = r1.w * r1.h;
        const a2 = r2.w * r2.h;
        const minA = Math.min(a1, a2);
        if ((iw * ih) / minA * 100 < percent) return null;
        return a1 >= a2 ? 'r1cr2' : 'r2cr1';
    }

    /* WPF StylusTip.Ellipse 连续轮廓算法 */
    _build_ellipse_outline(ctx, segments) {
        /* FuzzyContains 节点消除 */
        const filtered = [];
        let prevRect = null;
        for (let i = 0; i < segments.length; i++) {
            const s = segments[i];
            const hw = Math.max(0.5, s.lineWidth) / 2;
            const rect = { x: Math.min(s.fromX, s.toX) - hw, y: Math.min(s.fromY, s.toY) - hw,
                w: Math.abs(s.toX - s.fromX) + hw * 2, h: Math.abs(s.toY - s.fromY) + hw * 2 };
            const fc = prevRect ? this._fuzzy_contains(prevRect, rect, 95) : null;
            if (fc === 'r1cr2') continue;
            if (fc === 'r2cr1') filtered.pop();
            filtered.push(s);
            prevRect = rect;
        }

        const n_seg = filtered.length;
        if (n_seg === 0) return;

        let nodes;
        if (n_seg < 3) {
            nodes = [];
            for (let i = 0; i < n_seg; i++) {
                if (i === 0) nodes.push({ x: filtered[i].fromX, y: filtered[i].fromY, w: filtered[i].lineWidth });
                nodes.push({ x: filtered[i].toX, y: filtered[i].toY, w: filtered[i].lineWidth });
            }
        } else {
            const raw = filtered.map(s => ({
                x: (s.fromX + s.toX) / 2, y: (s.fromY + s.toY) / 2, w: s.lineWidth
            }));
            raw[0] = { x: filtered[0].fromX, y: filtered[0].fromY, w: filtered[0].lineWidth };
            raw[raw.length - 1] = {
                x: filtered[filtered.length - 1].toX,
                y: filtered[filtered.length - 1].toY,
                w: filtered[filtered.length - 1].lineWidth
            };
            const smoothPts = [];
            for (let i = 0; i < raw.length - 1; i++) {
                const p0 = raw[Math.max(0, i - 1)];
                const p1 = raw[i];
                const p2 = raw[i + 1];
                const p3 = raw[Math.min(raw.length - 1, i + 2)];
                const c1 = { x: p1.x + (p2.x - p0.x) / 6, y: p1.y + (p2.y - p0.y) / 6 };
                const c2 = { x: p2.x - (p3.x - p1.x) / 6, y: p2.y - (p3.y - p1.y) / 6 };
                const mx = (p1.x + 3 * c1.x + 3 * c2.x + p2.x) / 8;
                const my = (p1.y + 3 * c1.y + 3 * c2.y + p2.y) / 8;
                const mw = p1.w * 0.75 + p2.w * 0.25;
                if (i === 0) {
                    smoothPts.push({ x: p1.x, y: p1.y, w: p1.w });
                    smoothPts.push({ x: mx, y: my, w: mw });
                } else {
                    smoothPts.push({ x: mx, y: my, w: mw });
                }
            }
            smoothPts.push({ x: raw[raw.length - 1].x, y: raw[raw.length - 1].y, w: raw[raw.length - 1].w });
            nodes = smoothPts;
        }

        const m = nodes.length;
        if (m < 2) {
            if (m === 1) {
                const r = Math.max(0.5, nodes[0].w) / 2;
                ctx.beginPath();
                ctx.arc(nodes[0].x, nodes[0].y, r, 0, Math.PI * 2);
                ctx.fill();
            }
            return;
        }

        /* Outer Tangent 外切线法构建 quads */
        const segs = [];
        for (let i = 0; i < m - 1; i++) {
            const n0 = nodes[i], n1 = nodes[i + 1];
            const dx = n1.x - n0.x, dy = n1.y - n0.y;
            const len = Math.hypot(dx, dy);
            if (len < 0.5) continue;
            const r0 = Math.max(0.5, n0.w) / 2;
            const r1 = Math.max(0.5, n1.w) / 2;
            const a = Math.atan2(dy, dx);

            const Vx = dx / len, Vy = dy / len;
            const Px = -Vy, Py = Vx;

            const dr = r1 - r0;
            const drSqOverL = (dr * dr) / (len * len);
            let t1x, t1y, t2x, t2y;
            if (drSqOverL < 1) {
                const k = Math.sqrt(1 - drSqOverL);
                const pComp = -(dr / len);
                t1x = Vx * pComp + Px * k;
                t1y = Vy * pComp + Py * k;
                t2x = Vx * pComp - Px * k;
                t2y = Vy * pComp - Py * k;
            } else {
                t1x = Px; t1y = Py;
                t2x = -Px; t2y = -Py;
            }

            segs.push({
                fx: n0.x, fy: n0.y, tx: n1.x, ty: n1.y,
                hw0: r0, hw1: r1, angle: a,
                A: { x: n0.x + t1x * r0, y: n0.y + t1y * r0 },
                B: { x: n1.x + t1x * r1, y: n1.y + t1y * r1 },
                C: { x: n1.x + t2x * r1, y: n1.y + t2y * r1 },
                D: { x: n0.x + t2x * r0, y: n0.y + t2y * r0 }
            });
        }

        const k = segs.length;
        if (k === 0) return;

        /* Polyline 轮廓（平端 cap + 节点填充圆补圆） */
        ctx.beginPath();
        ctx.moveTo(segs[0].D.x, segs[0].D.y);
        for (let i = 0; i < k; i++) {
            ctx.lineTo(segs[i].A.x, segs[i].A.y);
            ctx.lineTo(segs[i].B.x, segs[i].B.y);
        }
        for (let i = k - 1; i >= 0; i--) {
            ctx.lineTo(segs[i].C.x, segs[i].C.y);
            ctx.lineTo(segs[i].D.x, segs[i].D.y);
        }
        ctx.closePath();
        ctx.fill();

        /* 节点填充圆（所有节点都补圆消除缺口，防止锯齿） */
        for (let i = 0; i < m; i++) {
            const n = nodes[i];
            const r = Math.max(0.5, n.w) / 2;
            ctx.beginPath();
            ctx.arc(n.x, n.y, r, 0, Math.PI * 2);
            ctx.fill();
        }
    }

    _draw_capsule(ctx, fromX, fromY, toX, toY, lineWidth, color) {
        ctx.fillStyle = color;
        this._build_ellipse_outline(ctx, [{ fromX, fromY, toX, toY, lineWidth }]);
    }

    _draw_tapered_tip(ctx, fromX, fromY, toX, toY, startWidth, color) {
        const steps = 4;
        const endRatio = 0.05;
        ctx.fillStyle = color;
        for (let i = 0; i < steps; i++) {
            const t0 = i / steps;
            const t1 = (i + 1) / steps;
            const w = startWidth * (1 - (1 - endRatio) * t1);
            if (w < 0.3) break;
            const segFromX = fromX + (toX - fromX) * t0;
            const segFromY = fromY + (toY - fromY) * t0;
            const segToX = fromX + (toX - fromX) * t1;
            const segToY = fromY + (toY - fromY) * t1;
            this._build_ellipse_outline(ctx, [{ fromX: segFromX, fromY: segFromY, toX: segToX, toY: segToY, lineWidth: w }]);
        }
    }

    batch_draw_handle_flush() {
        // sink 已卸载（运行期失败回退 overlay）而合并缓冲还有残留段：并入本批待绘
        // 队列，绝不因卸载丢段（调用方已显式回放的场景下这里必然为空）
        if (!this._previewSink && this._sinkQueue.length > 0) this._sink_adopt_pending();

        const count = this.pendingCount;
        if (count === 0) return;
        this.pendingCount = 0;

        const drawStart = performance.now();

        // WebGPU 接管：本批增量段提交进 GPU 预览表面（sink），overlay/瓦片一律不触碰。
        // 合并模式（sink 声明 batching:K）：先入 _sinkQueue，攒够 K 段 / 超过时间
        // 闸门才整批提交；非合并模式逐 flush 提交（sinkItems 即提交内容）。
        const sink = this._previewSink;
        const batchK = sink ? this._sinkBatchLimit : 0;
        const batched = batchK >= 2;
        const sinkItems = (sink && !batched) ? [] : null;
        const sinkQueue = (sink && batched) ? this._sinkQueue : null;

        if (!sink) this._sync_overlay_transform();

        const commands = this.pendingCommands;
        let currentType = this.lastType;
        let currentColor = this.lastColor;
        let currentLineWidth = this.lastLineWidth;

        const getPenEffect = window.get_pen_effect_mode;
        this._penEffectMode = getPenEffect ? getPenEffect() : 'off';

        let lastLineWidth = currentLineWidth || 5;
        let lastMoveTime = this.lastBatchMoveTime || performance.now() - 16;

        const curTime = performance.now();
        const batchTimeSpan = Math.max(1, curTime - lastMoveTime);
        const perSegTime = Math.min(batchTimeSpan / count, 8);
        lastMoveTime = curTime;

        if (this._overlayCtx && !sink) {
            this._overlayCtx.globalCompositeOperation = 'source-over';
            this._overlayCtx.lineCap = 'round';
            this._overlayCtx.lineJoin = 'round';
        }

        let eraseByTile = null;
        let batchFirst = true;
        let batchWidth = 0;
        let batchColor = null;
        const ellipseGroups = this.ellipseMode ? [] : null;

        if (this._penEffectMode === 'limited') {
            const prev = this._segmentTimes.length > 0 ? this._segmentTimes[this._segmentTimes.length - 1] : 0;
            for (let i = 0; i < count; i++) {
                this._segmentTimes.push(prev + perSegTime * (i + 1));
            }
        }

        for (let i = 0; i < count; i++) {
            const cmd = commands[i];

            const fromX = cmd.fromX, fromY = cmd.fromY;
            const toX = cmd.toX, toY = cmd.toY;

            let lineWidth = cmd.lineWidth;
            if (this._realFeelState && cmd.type === 'draw') {
                // 真实笔感：独立模型（压力 0.6–1.4、速度曲线、首尾包络），
                // 不经过旧模式的任何参数。
                const dx = toX - fromX;
                const dy = toY - fromY;
                const dist = Math.sqrt(dx * dx + dy * dy);
                lineWidth = window.PenFeel.segment_width(this._realFeelState, {
                    base: cmd.lineWidth,
                    pressure: cmd.pressure != null ? cmd.pressure : 0.5,
                    dist,
                    dt: perSegTime,
                });
            } else if (this._penEffectMode === 'full' && cmd.type === 'draw' && !cmd.rawWidth) {
                const dx = toX - fromX;
                const dy = toY - fromY;
                const dist = Math.sqrt(dx * dx + dy * dy);
                const rawSpeed = dist / perSegTime;
                this._speedBuffer.push(rawSpeed);
                if (this._speedBuffer.length > 3) {
                    this._speedBuffer.shift();
                }
                const speed = this._speedBuffer.reduce((a, b) => a + b, 0) / this._speedBuffer.length;
                lineWidth = this._calc_pen_line_width(speed, cmd.lineWidth, lastLineWidth, dist);

                if (this._strokeStart) {
                    lineWidth = this._apply_start_taper(lineWidth, cmd.lineWidth, i, count);
                }
            }

            lastLineWidth = lineWidth;
            // 真实笔感只给「画」笔画做收笔包络：橡皮的宽度是命中半径，不能收。
            if (this._realFeelState && cmd.type !== 'draw') this._realFeelAllDraw = false;

            // 记录每段实际渲染宽度：收笔时作为 stroke.storedWidths 精确回放，
            // 保证烘焙结果与实时预览一致（Canvas2D / WGPU 共用此真值）。
            if (cmd.type === 'draw') {
                this._storedWidths.push(lineWidth);
            } else if (cmd.type === 'erase') {
                this._storedWidths.push(lineWidth);
            }

            if (cmd.type !== currentType || cmd.color !== currentColor) {
                currentType = cmd.type;
                currentColor = cmd.color;
            }

            // sink 接管：收集本批增量段（含笔效宽度）。合并模式下先入缓冲队列，
            // 每段只交一次（预览 stage 负责整笔累积重建几何）。
            if (sinkItems || sinkQueue) {
                const item = {
                    type: cmd.type,
                    fromX: cmd.fromX, fromY: cmd.fromY,
                    toX: cmd.toX, toY: cmd.toY,
                    color: cmd.color || currentColor,
                    lineWidth: lineWidth
                };
                if (sinkItems) {
                    sinkItems.push(item);
                } else {
                    sinkQueue.push(item);
                }
            }

            if (cmd.type === 'erase') {
                /* 刷出上一个绘制批处理 */
                if (this._overlayCtx && !batchFirst) {
                    this._overlayCtx.stroke();
                    batchFirst = true;
                }
                /* sink 接管：擦除预览由 WGPU 预览表面承接（destination-out 对
                   其历史副本生效），不再写瓦片——GPU 接管期本就不存在瓦片 */
                const tr = (!sink) ? (this._tileRenderer || window.tileRenderer) : null;
                if (tr) {
                    if (!eraseByTile) eraseByTile = new Map();
                    const halfWidth = (lineWidth || 20) / 2;
                    const infos = tr.infos_for_segment(fromX, fromY, toX, toY, halfWidth);
                    for (const info of infos) {
                        let entry = eraseByTile.get(info.key);
                        if (!entry) {
                            // 瞬态对象池复用：entry/路径对象都在本 flush 内被
                            // renderEraseSegment 同步消费完（不保留引用，见下方回收）
                            entry = this._eraseEntryPool.pop() || { paths: [], lineWidths: [] };
                            eraseByTile.set(info.key, entry);
                        }
                        const path = this._erasePathPool.pop() || { fromX: 0, fromY: 0, toX: 0, toY: 0 };
                        path.fromX = fromX; path.fromY = fromY; path.toX = toX; path.toY = toY;
                        entry.paths.push(path);
                        entry.lineWidths.push(lineWidth);
                    }
                }
            } else if (!sink && this._overlayCtx) {
                const ctx = this._overlayCtx;

                if (this.ellipseMode) {
                    const col = cmd.color || currentColor;
                    const w = Math.max(0.5, lineWidth || cmd.lineWidth || 5);
                    const gid = this._strokeGroupId;
                    let g = ellipseGroups.find(g => g.color === col && g.gid === gid);
                    if (!g) { g = { color: col, gid, segs: [] }; ellipseGroups.push(g); }
                    g.segs.push({ fromX, fromY, toX, toY, lineWidth: w });
                } else {
                    const needsBreak = batchFirst ||
                        (cmd.color && cmd.color !== batchColor) ||
                        Math.abs(lineWidth - batchWidth) >= 0.5;

                    if (needsBreak) {
                        if (!batchFirst) ctx.stroke();
                        if (cmd.color) ctx.strokeStyle = cmd.color;
                        ctx.lineWidth = Math.max(0.5, lineWidth);
                        batchColor = cmd.color;
                        batchWidth = lineWidth;
                        ctx.beginPath();

                        const midX = (fromX + toX) / 2;
                        const midY = (fromY + toY) / 2;
                        const isFirstSeg = (i === 0 && (this._strokeStart || this._lastMidX === null));
                        if (isFirstSeg) {
                            ctx.moveTo(fromX, fromY);
                            ctx.lineTo(midX, midY);
                        } else if (batchFirst) {
                            const prevMx = (i === 0 ? this._lastMidX : ((commands[i - 1].fromX + commands[i - 1].toX) / 2));
                            const prevMy = (i === 0 ? this._lastMidY : ((commands[i - 1].fromY + commands[i - 1].toY) / 2));
                            ctx.moveTo(prevMx, prevMy);
                            ctx.quadraticCurveTo(fromX, fromY, midX, midY);
                        } else {
                            ctx.quadraticCurveTo(fromX, fromY, midX, midY);
                        }
                        batchFirst = false;
                    } else {
                        const midX = (fromX + toX) / 2;
                        const midY = (fromY + toY) / 2;
                        ctx.quadraticCurveTo(fromX, fromY, midX, midY);
                    }
                }
            }

            const halfW = (lineWidth || 5) / 2;
            const minX = Math.min(fromX, toX) - halfW;
            const maxX = Math.max(fromX, toX) + halfW;
            const minY = Math.min(fromY, toY) - halfW;
            const maxY = Math.max(fromY, toY) + halfW;
            if (!this._dirtyBoundsCanvas) {
                // 对象池复用：盒只在 flush/clear_overlay 内被读，无外部保留引用
                const box = this._boundsBoxPool.pop();
                if (box) { box.x = minX; box.y = minY; box.x2 = maxX; box.y2 = maxY; this._dirtyBoundsCanvas = box; }
                else this._dirtyBoundsCanvas = { x: minX, y: minY, x2: maxX, y2: maxY };
            } else {
                if (minX < this._dirtyBoundsCanvas.x) this._dirtyBoundsCanvas.x = minX;
                if (minY < this._dirtyBoundsCanvas.y) this._dirtyBoundsCanvas.y = minY;
                if (maxX > this._dirtyBoundsCanvas.x2) this._dirtyBoundsCanvas.x2 = maxX;
                if (maxY > this._dirtyBoundsCanvas.y2) this._dirtyBoundsCanvas.y2 = maxY;
            }

            if (i === count - 1) {
                this._lastMidX = (fromX + toX) / 2;
                this._lastMidY = (fromY + toY) / 2;
                this._lastToX = toX;
                this._lastToY = toY;
            }
        }

        /* 椭圆模式：对每组颜色画一条连续轮廓 */
        if (!sink && this.ellipseMode && this._overlayCtx && ellipseGroups) {
            const ctx = this._overlayCtx;
            for (const g of ellipseGroups) {
                if (g.segs.length === 0) continue;
                ctx.fillStyle = g.color;
                this._build_ellipse_outline(ctx, g.segs);
            }
        }

        /* 提交最后一个批处理路径 */
        if (!sink && !this.ellipseMode && this._overlayCtx && !batchFirst) {
            this._overlayCtx.stroke();
        }

        if (eraseByTile && eraseByTile.size > 0) {
            const tr = this._tileRenderer || window.tileRenderer;
            if (tr) {
                for (const info of tr.tileInfos) {
                    const entry = eraseByTile.get(info.key);
                    if (!entry) continue;
                    const ctx = info.ctx;
                    const dpr = info.dpr;
                    ctx.save();
                    ctx.setTransform(dpr, 0, 0, dpr, -info.rect.x * dpr, -info.rect.y * dpr);
                    ctx.globalCompositeOperation = 'destination-out';
                    ctx.strokeStyle = 'rgba(0,0,0,1)';

                    const eraser = window.__eraser;
                    if (eraser) {
                        for (let j = 0; j < entry.paths.length; j++) {
                            const w = entry.lineWidths && entry.lineWidths.length > 0
                                ? entry.lineWidths[j] || 20
                                : entry.lineWidth || 20;
                            const p = entry.paths[j];
                            eraser.renderEraseSegment(ctx, p.fromX, p.fromY, p.toX, p.toY, w);
                        }
                    }
                    ctx.restore();
                    // 回收：renderEraseSegment 同步消费且不保留引用（eraser.js 只写 ctx），
                    // 故路径/分组对象可安全复用；数组长度复位后一起入池
                    while (entry.paths.length > 0) this._erasePathPool.push(entry.paths.pop());
                    entry.lineWidths.length = 0;
                    this._eraseEntryPool.push(entry);
                }
            }
        }

        this._totalSegments += count;
        this._strokeStart = false;

        this.lastBatchMoveTime = curTime;

        const drawEnd = performance.now();
        const drawTime = drawEnd - drawStart;
        this.lastDrawTime = drawEnd;

        this.lastType = currentType;
        this.lastColor = currentColor;
        this.lastLineWidth = lastLineWidth;

        // 滚动记录最近绘制耗时，节流上报给外部自适应策略
        this._drawTimes.push(drawTime);
        if (this._drawTimes.length > 20) {
            this._drawTimes.shift();
        }
        if (this._perfHook && drawEnd - this._perfLastEmit >= 500) {
            this._perfLastEmit = drawEnd;
            let sum = 0;
            for (let k = 0; k < this._drawTimes.length; k++) sum += this._drawTimes[k];
            this._perfHook(sum / this._drawTimes.length);
        }

        if (this.is_adaptive) {
            this.batch_draw_calc_adjust_fps(drawTime, count);
        }

        // WebGPU 接管：把本批增量段提交进预览表面。
        // sink 内部串行化提交；失败时的回退由 sink 自行处理（卸载 + overlay 回放）。
        if (sink) {
            if (batched) {
                // 合并提交双闸门：攒够 K 段，或距上次提交已超时间闸门
                // （稀疏输入时不等 K，预览延迟不被合并放大）
                if (this._sinkQueue.length >= batchK ||
                    (curTime - this._sinkLastSubmitMs) >= this._sinkBatchGateMs) {
                    // PERF-PROBE(P3): 闸门命中计数——sink_batch_k 的分布揭示
                    // 「K 满批 vs 10ms 时间闸门」命中率（< K 即时间闸门放行）
                    if (probe_enabled()) {
                        probe_count('sink_submits');
                        probe_count('sink_batch_k', this._sinkQueue.length);
                    }
                    this._sink_submit_batch(sink);
                }
            } else {
                try {
                    const p = sink.submit_segments(sinkItems);
                    // 只在边界挂一次 catch（不再 Promise.resolve 包一层再 catch）：
                    // P3 实测 Promise.resolve(p).catch(cb) 557ns vs 直接对 p 挂 catch ~6ns 量级
                    if (p && typeof p.catch === 'function') p.catch(() => { /* sink 内部已回退 */ });
                } catch (err) {
                    console.warn('batch-draw: 预览表面提交失败：', err);
                }
            }
        }
    }

    _apply_speed_taper(widths, points, baseWidth) {
        if (!points || points.length < 2 || widths.length !== points.length) return;
        const tailDuration = window.DRAW_CONFIG?.penTailDuration ?? 30;
        const totalDuration = this._segmentTimes.length > 0 ? this._segmentTimes[this._segmentTimes.length - 1] : 0;
        if (totalDuration <= 0) return;
        const tailStartTime = Math.max(0, totalDuration - tailDuration);
        let tailStart = -1;
        for (let i = 0; i < this._segmentTimes.length; i++) {
            if (this._segmentTimes[i] >= tailStartTime) { tailStart = i; break; }
        }
        if (tailStart < 0 || tailStart >= widths.length) return;
        let lastWidth = tailStart > 0 ? widths[tailStart - 1] : baseWidth;
        for (let i = tailStart; i < widths.length; i++) {
            const pt = points[i];
            const dx = pt.toX - pt.fromX;
            const dy = pt.toY - pt.fromY;
            const dist = Math.sqrt(dx * dx + dy * dy);
            const prevTime = i > 0 ? this._segmentTimes[i - 1] : 0;
            const segTime = Math.max(1, this._segmentTimes[i] - prevTime);
            const speed = dist / segTime;
            widths[i] = this._calc_pen_line_width(speed, baseWidth, lastWidth, dist);
            lastWidth = widths[i];
        }
    }

    reset_state() {
        this.pendingCount = 0;
        this.pendingCommands.length = 0;
        if (this.drawRafId !== null) {
            cancelAnimationFrame(this.drawRafId);
            this.drawRafId = null;
        }
        this.lastType = null;
        this.lastColor = null;
        this.lastLineWidth = null;
        this.lastBatchMoveTime = 0;
        this._penEffectMode = 'off';
        this._strokeStart = true;
        this._totalSegments = 0;
        this._lastMidX = null;
        this._lastMidY = null;
        this._lastToX = null;
        this._lastToY = null;
        this._speedBuffer = [];
        this._storedWidths = [];
        this._segmentTimes = [];
        this._release_bounds_box();
        this._limitedTailWidth = null;
        this.ellipseMode = false;
        this._strokeActive = false;
        this._deferredOverlayDpr = null;
        // 笔画级预览接管状态一并复位（delete_all 的完整语义：回到无笔画的初始态）
        this._previewSink = null;
        // 合并提交状态复位：本笔已无 sink，残留段整笔作废（delete_all 语义）
        this._sinkQueue.length = 0;
        this._sinkBatchLimit = 0;
        this._sinkLastSubmitMs = 0;
        this.clear_overlay();
    }

    /**
     * 归还 dirty bounds 盒到对象池（盒只在 flush/clear_overlay 内被读，
     * batch-draw 之外无任何引用——全仓 grep 仅本类使用，故跨笔复用安全）
     */
    _release_bounds_box() {
        if (this._dirtyBoundsCanvas) {
            if (this._boundsBoxPool.length < 4) this._boundsBoxPool.push(this._dirtyBoundsCanvas);
            this._dirtyBoundsCanvas = null;
        }
    }

    batch_draw_init_start() {
        this.pendingCount = 0;
        this.pendingCommands.length = 0;
        this.lastDrawTime = performance.now();
        this._penEffectMode = 'off';
        this._strokeStart = true;
        this._strokeActive = true;
        // 真实笔感优先于「钢笔效果」：开关开启时由新模型接管宽度，
        // 旧模式的选择保留但不再生效（见 flush 的分支顺序）。
        this._realFeelState = null;
        this._realFeelAllDraw = true;
        this._last_point_time = 0;
        if (window.DRAW_CONFIG?.penRealFeelEnabled === true) {
            if (window.PenFeel) {
                this._realFeelState = window.PenFeel.create_state();
            } else if (!this._realFeelWarned) {
                this._realFeelWarned = true;
                console.error('[batch-draw] PenFeel 未就绪（加载顺序被破坏），真实笔感回退旧路径');
            }
        }
        this.ellipseMode = false;
        this._strokeGroupId = (this._strokeGroupId || 0) + 1;
        this._totalSegments = 0;
        this._lastMidX = null;
        this._lastMidY = null;
        this._lastToX = null;
        this._lastToY = null;
        this._speedBuffer = [];
        this._storedWidths = [];
        this._segmentTimes = [];
        this._release_bounds_box();
        this.eraserShape = 'square';
        // 预览提交合并状态按笔画复位：合并缓冲不跨笔画
        // （_sinkBatchLimit 不动：sink 在 init_start 之前已由 set_preview_sink 协商好）
        this._sinkQueue.length = 0;
        this._sinkLastSubmitMs = performance.now();   // 首批的时间闸门基准（首点即时上屏）

        if (this.is_adaptive) {
            this.currentFps = this.LOW_LOAD_FPS;
            this.drawInterval = 1000 / this.currentFps;
        }

        // 仅 overlay 路径需要预置瓦片 2D 上下文状态；WGPU 预览接管时不触碰瓦片
        // （overlay 已隐藏，且 WGPU 模式下瓦片可能从未初始化）。
        if (!this._previewSink) {
            this._each_visible_tile((ctx, info) => {
                ctx.imageSmoothingEnabled = false;
                ctx.lineCap = 'round';
                ctx.lineJoin = 'round';
            });
        }

        if (this._previewSink) {
            // WGPU 接管：本笔预览改画 GPU 预览表面，overlay 保持隐藏（不外露旧像素）
            this.hide_overlay();
        } else {
            this.show_overlay();
        }
    }

    /**
     * 末段收尾宽度计算（limited 模式的渐窄）。overlay 尾笔与 WGPU 预览末段
     * 共用同一套真值。依赖 _lastMid* / _lastTo* / _segmentTimes（flush 后有效）。
     * @returns {number}
     */
    _calc_tail_width() {
        this._limitedTailWidth = this.lastLineWidth || 5;
        if (this._penEffectMode === 'limited') {
            const cfg = window.DRAW_CONFIG || {};
            const baseW = this.lastLineWidth || cfg.penWidth || 5;
            const minRatio = cfg.penMinWidthRatio ?? 0.4;
            const fromX = 2 * this._lastMidX - this._lastToX;
            const fromY = 2 * this._lastMidY - this._lastToY;
            const dx = this._lastToX - fromX;
            const dy = this._lastToY - fromY;
            const dist = Math.sqrt(dx * dx + dy * dy);
            if (dist > 0 && this._segmentTimes.length >= 2) {
                const prevTime = this._segmentTimes.length > 1
                    ? this._segmentTimes[this._segmentTimes.length - 2] : 0;
                const segTime = Math.max(1, this._segmentTimes[this._segmentTimes.length - 1] - prevTime);
                const speed = dist / segTime;
                this._limitedTailWidth = this._calc_pen_line_width(speed, baseW, this.lastLineWidth || baseW, dist);
            } else {
                this._limitedTailWidth = Math.max(this._limitedTailWidth, baseW * minRatio);
            }
        }
        return this._limitedTailWidth;
    }

    /**
     * 末段收尾段表（sink 协议 / 回退回放用）：与 overlay 尾笔同一起止点。
     * 正常 WGPU 预览按整笔累积重建，几何层已含终点收尾，stage 会忽略该表。
     * 三段节点 [mid,mid]→[mid,to]→[to,to]：几何层首段线性到中点、末段二次
     * 到终点，合计覆盖 [lastMid, lastTo] 全程（单段 stroke 只到 midpoint 会留缺口）。
     * @returns {Array<Object>} 收尾段表（无末段时为空）
     */
    _build_sink_tail() {
        if (this._lastMidX == null || this._lastToX == null) return [];
        const mx = this._lastMidX, my = this._lastMidY;
        const tx = this._lastToX, ty = this._lastToY;
        const type = this.lastType || 'draw';
        const color = this.lastColor || (window.DRAW_CONFIG?.penColor) || '#3498db';
        const baseWidth = (Number.isFinite(this.lastLineWidth) && this.lastLineWidth > 0)
            ? this.lastLineWidth : 5;
        const lineWidth = Math.max(0.5, this._calc_tail_width());
        // ellipse 模式：与 Canvas2D _draw_tapered_tip 一致的 4 段锥形尾
        if (this.ellipseMode && type !== 'erase') {
            const steps = 4;
            let px = mx, py = my;
            const out = [];
            for (let j = 1; j <= steps; j++) {
                const tt = j / steps;
                const width = Math.max(baseWidth * 0.05, baseWidth * (1 - tt * tt));
                const nx = mx + (tx - mx) * tt;
                const ny = my + (ty - my) * tt;
                out.push({ type, fromX: px, fromY: py, toX: nx, toY: ny, color, lineWidth: width });
                px = nx; py = ny;
            }
            return out;
        }
        return [
            { type, fromX: mx, fromY: my, toX: mx, toY: my, color, lineWidth },
            { type, fromX: mx, fromY: my, toX: tx, toY: ty, color, lineWidth },
            { type, fromX: tx, fromY: ty, toX: tx, toY: ty, color, lineWidth },
        ];
    }

    /** 收笔：真实笔感开启时对最终宽度数组应用尾部包络（原地修改）。
     *  必须在读取 _storedWidths 之前调用（提交路径是「先 flush 再接管数组」）；
     *  橡皮笔画不参与。开关关闭时 _realFeelState 为 null，整段不执行。 */
    batch_draw_apply_real_feel_tail(pause_ms) {
        if (!this._realFeelState || !this._realFeelAllDraw || !window.PenFeel) return;
        // 尾部停顿（抬笔前最后一次移动已过去 > TAIL_PAUSE_MS）不做强制收尾：
        // 那是「停住再抬起」，不是「笔尖离纸」，强行变细既失真又与预览不符。
        // pause_ms 由调用方在 flush 之前量好传入：flush 本身在 8K 尾批上可能
        // 超过 20ms，用这里的 now 会把「抬笔很快」误判成「停住再抬」。
        const pause = Number.isFinite(pause_ms)
            ? pause_ms : (performance.now() - (this._last_point_time || 0));
        const paused = pause > (window.PenFeel.PEN_FEEL?.TAIL_PAUSE_MS ?? 20);
        window.PenFeel.apply_exit(this._storedWidths, { paused });
    }

    batch_draw_handle_end() {
        if (this.drawRafId !== null) {
            cancelAnimationFrame(this.drawRafId);
            this.drawRafId = null;
        }

        this.batch_draw_handle_flush();

        const sink = this._previewSink;
        if (sink) {
            // ==== WGPU 接管：结束预览会话并复位预览表面（tail 交 sink 记录） ====
            // 本笔自此只由主路径全量渲染；预览表面与主批注表面物理隔离，
            // 同一笔迹从不同时存在于两条管线 —— 提交不双绘（提交前也不双绘）。
            // 合并提交收尾：handle_flush 可能只攒了 <K 段，先把残留一次提交
            // （不丢段、不乱序），次序即「增量全提交 → tail → end」
            if (this._sinkQueue.length > 0) this._sink_submit_batch(sink);
            const tail = this._build_sink_tail();
            this.set_preview_sink(null);
            this.show_overlay();
            this._strokeActive = false;
            if (this._deferredOverlayDpr) {
                const d = this._deferredOverlayDpr;
                this._deferredOverlayDpr = null;
                this.update_overlay_dpr(d.scale, d.force);
            }
            if (this.is_adaptive) {
                this.drawTimes = [];
                this.commandCounts = [];
            }
            const ending = sink.end(tail);
            return (ending && typeof ending.catch === 'function')
                ? ending.catch((err) => {
                    console.warn('batch-draw: 预览表面收尾失败：', err);
                    return false;
                })
                : ending;
        }

        if (this._lastMidX !== null && this._lastToX !== null) {
            if (this._overlayCtx) {
                const ctx = this._overlayCtx;
                const cfg = window.DRAW_CONFIG || {};
                ctx.globalCompositeOperation = 'source-over';
                const tailWidth = this._calc_tail_width();
                if (this.ellipseMode) {
                    this._draw_tapered_tip(ctx, this._lastMidX, this._lastMidY, this._lastToX, this._lastToY,
                        tailWidth, cfg.penColor || '#3498db');
                } else {
                    ctx.strokeStyle = cfg.penColor || '#3498db';
                    ctx.lineWidth = Math.max(0.5, tailWidth);
                    ctx.lineCap = 'round';
                    ctx.lineJoin = 'round';
                    ctx.beginPath();
                    ctx.moveTo(this._lastMidX, this._lastMidY);
                    const endCpx = 2 * this._lastMidX - this._lastToX;
                    const endCpy = 2 * this._lastMidY - this._lastToY;
                    ctx.quadraticCurveTo(endCpx, endCpy, this._lastToX, this._lastToY);
                    ctx.stroke();
                }
            }
        }

        const tailW = this._limitedTailWidth || this.lastLineWidth || 5;
        const tailHalf = tailW / 2;
        if (this._lastMidX !== null && this._lastToX !== null) {
            const tMinX = Math.min(this._lastMidX, this._lastToX) - tailHalf;
            const tMaxX = Math.max(this._lastMidX, this._lastToX) + tailHalf;
            const tMinY = Math.min(this._lastMidY, this._lastToY) - tailHalf;
            const tMaxY = Math.max(this._lastMidY, this._lastToY) + tailHalf;
            if (!this._dirtyBoundsCanvas) {
                this._dirtyBoundsCanvas = { x: tMinX, y: tMinY, x2: tMaxX, y2: tMaxY };
            } else {
                if (tMinX < this._dirtyBoundsCanvas.x) this._dirtyBoundsCanvas.x = tMinX;
                if (tMinY < this._dirtyBoundsCanvas.y) this._dirtyBoundsCanvas.y = tMinY;
                if (tMaxX > this._dirtyBoundsCanvas.x2) this._dirtyBoundsCanvas.x2 = tMaxX;
                if (tMaxY > this._dirtyBoundsCanvas.y2) this._dirtyBoundsCanvas.y2 = tMaxY;
            }
        }

        this.clear_overlay();

        // 笔画结束：补执行绘制期间被顺延的 overlay DPR 调整
        this._strokeActive = false;
        if (this._deferredOverlayDpr) {
            const d = this._deferredOverlayDpr;
            this._deferredOverlayDpr = null;
            this.update_overlay_dpr(d.scale, d.force);
        }

        if (this.is_adaptive) {
            this.drawTimes = [];
            this.commandCounts = [];
        }
    }

    batch_draw_delete_all() {
        this.reset_state();
    }
}

window.RealtimeBatchDrawManager = RealtimeBatchDrawManager;
window.batchDrawManager = new RealtimeBatchDrawManager();
