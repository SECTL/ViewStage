/**
 * ViewStage 小黑板模块
 * 从顶部弹出的独立绘制面板，支持多页绘制
 * 使用 DrawingEngine 管理绘制管线
 *
 * ====== overlay 边界（2026-12-14 批注渲染 WebGPU 全量迁移）======
 * overlay（blackboard-overlay，Canvas2D）承载**当前进行中笔画**的实时预览：
 *   - 预览期：仅当前一笔，绘制在 overlay（Screen 空间，随 CSS transform 跟随）；
 *   - 提交后：overlay 内容被清空（batch_draw_handle_end / delete_all），
 *     该笔改由 GPU 画布（WebGPU 接管）或瓦片（Canvas2D）全量绘制。
 * 因此 overlay 与 WGPU 表面**不重叠绘制同一内容**：overlay 只见未提交笔，
 * WGPU 表面只见已提交笔。本轮 overlay 暂不迁移（属下一波），接管后仍保持
 * 上述边界不变（overlay 在上层，指针事件穿透由 batch-draw 负责）。
 */

import { InputSource, PinchZoomSourceV2, ZoomWallDamper, VirtualDeviceType } from '../gesture/index.js';
import { MOMENTUM_MAX_SPEED, momentum_friction_base, momentum_clamp_factor } from '../gesture/momentum.js';
import { BlackboardPageManager } from './blackboard-page.js';
import { DrawingEngine } from './drawing-engine.js';
import { history_state, history_validate_undo, history_reset_executing } from '../history.js';
// 渲染后端调度（WebGPU / Canvas2D 隔离层）：与主窗口 main.js 复用同一调度器实现，
// 不新建并行实现；WebGPU 不可用/失败时整体回退既有 Canvas2D 瓦片管线（旧算法零改动）
import { create_render_backend_scheduler } from '../canvas/render-backend/index.js';
import { create_preview_sink } from '../canvas/preview-sink.js';
import { create_webgpu_backend } from '../canvas/render-backend/webgpu-backend.js';

class BlackboardManager {
    constructor() {
        this.is_open = false;
        this.canvas = null;
        this.ctx = null;
        this.overlay_canvas = null;
        this.overlay_ctx = null;
        this.page_manager = new BlackboardPageManager();

        this.tile_renderer = null;
        this.bb_wrapper = null;

        // 渲染后端调度器（lazy 创建，见 _get_render_backend）
        this._render_backend = null;
        // 调度器工厂注入点（默认 create_render_backend_scheduler；测试注入替身，零生产影响）
        this._scheduler_factory = null;

        // 实时预览 sink（黑板 scoped，不复用 main 全局 preview sink）
        this._bb_preview_sink = null;
        this._bb_preview_sink_batching = 3;

        // WGPU 预热（idle/去重/非阻塞）
        this._bbWgpuPrewarmPromise = null;
        this._bbWgpuPrewarmDone = false;

        // _wgpu_render_all 合并：重叠调用排队一次，合并 bounds
        this._wgpuRenderAllPromise = null;
        this._wgpuRenderAllQueued = false;
        this._wgpuRenderAllQueuedBounds = undefined;

        // 可选导出/readback 钩子（由宿主注入；无注入时保持原行为）
        this._readback_png = null;
        this._export_image = null;
        this._create_webgpu_backend = null;

        this.bb_state = {
            canvas_x: 0,
            canvas_y: 0,
            scale: 1,
            move_bound: { min_x: 0, max_x: 0, min_y: 0, max_y: 0 },
            is_dragging: false,
            last_transform: { x: null, y: null, scale: null },
            start_drag_x: 0,
            start_drag_y: 0,
            start_scale: 1,
            start_finger0_cx: 0,
            start_finger0_cy: 0,
            start_canvas_x: 0,
            start_canvas_y: 0,
            is_scaling: false,
            is_zooming: false,
            start_distance_sq: 0,
            cached_inv_scale: 1,
            isPalmErasing: false,
            savedDrawMode: null,
            palmEraserSize: 60
        };
        this._cached_move_bound_scale = null;
        this._cached_visible_rect = null;
        this._cached_visible_rect_scale = null;
        this._cached_visible_rect_x = null;
        this._cached_visible_rect_y = null;
        this._animate_timer_id = null;

        // 触摸手势优化
        this._touch_raf_id = null;               // 捏合缩放 rAF 节流 ID
        this._touch_pending_data = null;          // 待处理的触摸数据 { t0, t1 }

        // transform rAF 节流（拖拽/捏合共用）
        this._pending_bb_transform = null;
        this._bb_transform_raf_id = null;
        this._bb_last_transform = { x: 0, y: 0, scale: 1 };

        this._smooth_transform_timeout_id = null; // will-change 延迟移除定时器
        this._zoom_complete_timer_id = null;       // 缩放完成延迟重绘定时器

        // 惯性（动量）
        this._momentum_raf = null;
        this._momentum_last_ts = null;
        this._gesture_vx = 0;
        this._gesture_vy = 0;
        this._last_canvas_x = 0;
        this._last_canvas_y = 0;
        this._last_move_time = null;
        this._multi_touch_active = false;

        this.draw_mode = 'comment';

        this.screen_w = 0;
        this.screen_h = 0;
        this._last_loaded_index = -1;

        // gesture 模块实例
        this._input_source = null;
        this._pinch_source = null;

        /** @type {DrawingEngine|null} */
        this.drawing_engine = null;
    }

    _fetch_safe_scale() {
        return Math.max(0.001, this.bb_state.scale || 1);
    }


    _update_move_bound() {
        if (this._cached_move_bound_scale === this.bb_state.scale) return;
        this._cached_move_bound_scale = this.bb_state.scale;

        const screen_w = this.screen_w;
        const screen_h = this.screen_h;
        const canvas_w = window.DRAW_CONFIG.canvasW;
        const canvas_h = window.DRAW_CONFIG.canvasH;
        const scaled_w = canvas_w * this.bb_state.scale;
        const scaled_h = canvas_h * this.bb_state.scale;
        const mb = this.bb_state.move_bound;

        if (scaled_w >= screen_w) {
            mb.min_x = -(scaled_w - screen_w);
            mb.max_x = 0;
        } else {
            mb.min_x = (screen_w - scaled_w) / 2;
            mb.max_x = (screen_w - scaled_w) / 2;
        }

        if (scaled_h >= screen_h) {
            mb.min_y = -(scaled_h - screen_h);
            mb.max_y = 0;
        } else {
            mb.min_y = (screen_h - scaled_h) / 2;
            mb.max_y = (screen_h - scaled_h) / 2;
        }
    }

    _update_canvas_position() {
        const eps = 0.001;
        const mb = this.bb_state.move_bound;
        this.bb_state.canvas_x = Math.max(mb.min_x - eps, Math.min(mb.max_x + eps, this.bb_state.canvas_x));
        this.bb_state.canvas_y = Math.max(mb.min_y - eps, Math.min(mb.max_y + eps, this.bb_state.canvas_y));
    }

    _sync_bb_transform() {
        const s = this.bb_state;
        const lt = s.last_transform;
        if (lt.x === s.canvas_x && lt.y === s.canvas_y && lt.scale === s.scale) return;

        lt.x = s.canvas_x;
        lt.y = s.canvas_y;
        lt.scale = s.scale;

        this.bb_wrapper.style.transform = 'translate3d(' + s.canvas_x + 'px, ' + s.canvas_y + 'px, 0) scale(' + s.scale + ')';

        // 缩放进行中跳过 tile 更新，由缩放结束后批量刷新
        if (s.is_zooming) return;

        this._sync_annotation_dpr();
    }

    /** rAF 节流版 sync_transform：合并多帧调用，每帧最多一次 DOM 写入 */
    _sync_bb_transform_schedule(x, y, scale) {
        this._pending_bb_transform = { x, y, scale };
        if (this._bb_transform_raf_id === null) {
            this._bb_transform_raf_id = requestAnimationFrame(() => {
                const pt = this._pending_bb_transform;
                this._pending_bb_transform = null;
                this._bb_transform_raf_id = null;
                if (pt) {
                    const s = this.bb_state;
                    const saved_x = s.canvas_x;
                    const saved_y = s.canvas_y;
                    s.canvas_x = pt.x;
                    s.canvas_y = pt.y;
                    this._sync_bb_transform();
                    s.canvas_x = saved_x;
                    s.canvas_y = saved_y;
                }
            });
        }
    }

    /** 立即取消 rAF 节流并 flush 最终位置（手势结束时调用） */
    _flush_bb_transform(x, y, scale) {
        if (this._bb_transform_raf_id !== null) {
            cancelAnimationFrame(this._bb_transform_raf_id);
            this._bb_transform_raf_id = null;
        }
        this._pending_bb_transform = null;
        const s = this.bb_state;
        const saved_x = s.canvas_x;
        const saved_y = s.canvas_y;
        s.canvas_x = x;
        s.canvas_y = y;
        this._sync_bb_transform();
        s.canvas_x = saved_x;
        s.canvas_y = saved_y;
    }

    /** 标记缩放进行中，延迟 300ms 后触发批量重绘 */
    _set_zooming() {
        const s = this.bb_state;
        if (!s.is_zooming) s.is_zooming = true;
        if (this._zoom_complete_timer_id !== null) clearTimeout(this._zoom_complete_timer_id);
        this._zoom_complete_timer_id = setTimeout(() => {
            this._zoom_complete_timer_id = null;
            s.is_zooming = false;
            this._sync_annotation_dpr();
        }, 300);
    }

    /** 取消缩放延迟更新（缩放结束时立即更新） */
    _cancel_zoom_debounce() {
        const s = this.bb_state;
        if (this._zoom_complete_timer_id !== null) {
            clearTimeout(this._zoom_complete_timer_id);
            this._zoom_complete_timer_id = null;
        }
        s.is_zooming = false;
    }

    _sync_bb_transform_smooth(target_x, target_y, target_scale, duration = 200) {
        if (this._animate_timer_id !== null) {
            clearTimeout(this._animate_timer_id);
            this._animate_timer_id = null;
        }

        const s = this.bb_state;
        s.canvas_x = target_x;
        s.canvas_y = target_y;
        s.scale = target_scale;

        this._update_move_bound();
        this._update_canvas_position();

        const lt = s.last_transform;
        lt.x = s.canvas_x;
        lt.y = s.canvas_y;
        lt.scale = s.scale;

        this.bb_wrapper.style.transitionDuration = duration + 'ms';
        this.bb_wrapper.classList.add('smooth-transform');
        this.bb_wrapper.style.transform = `translate3d(${s.canvas_x}px, ${s.canvas_y}px, 0) scale(${s.scale})`;

        this._sync_annotation_dpr();

        this._animate_timer_id = setTimeout(() => {
            this._animate_timer_id = null;
            this.bb_wrapper.classList.remove('smooth-transform');
            this.bb_wrapper.style.transitionDuration = '';
        }, duration);
    }

    // ====== 渲染后端调度（WebGPU / Canvas2D 隔离层，2026-12-14 架构决策） ======
    //
    // 黑板与主窗口复用**同一个**调度器实现（src/modules/canvas/render-backend/index.js），
    // 不新建并行实现：
    //   - 容器：bb_wrapper（黑板自身的 CSS transform 目标，瓦片与 GPU 画布的共同父节点）；
    //   - getStrokes：始终指向**当前页** stroke_history（多页切换后自动跟随新页）；
    //   - 钩子：回退时把既有瓦片/overlay 管线原样交还黑板（旧算法零改动）。
    //
    // 隔离承诺（与主窗口同语义）：
    //   - WebGPU 接管时，黑板自身 tile_renderer 不再向同一表面绘制（见下方 bypass 判据与
    //     各调用点的旁路：_render_all_strokes / _rebuild_from_history / resize /
    //     on_stroke_finalized / _load_page_strokes 的快照恢复 / _sync_annotation_dpr）；
    //   - 回退时调度器**先销毁 GPU 表面**，再经 onFallback 钩子补齐瓦片表面、随后由
    //     Canvas2D 管线补绘一次——两条管线不会同时绘制同一表面；
    //   - 本调度器不持有任何绘制状态（绘制仍归 tile_renderer / DrawingEngine）。

    /**
     * 黑板渲染后端调度器（lazy 创建；零副作用：不初始化 GPU、不触达任何绘制）。
     * @returns {Object} 调度器句柄（统一接口 init/render_strokes/sync_view/export_image/destroy）
     */
    _get_render_backend() {
        if (!this._render_backend) {
            const factory = this._scheduler_factory || create_render_backend_scheduler;
            const opts = {
                // 容器传值：bb_wrapper 在 init() 早于画布/引擎（见模块顶部开场注释），
                // 调度层在 init() 才会触碰 DOM；传 getter 可避免构造期拿空。
                container: () => this.bb_wrapper,
                getConfig: () => window.DRAW_CONFIG || {},
                // 统一传递黑板同构状态视图状态（canvasX/canvasY/scale 供 sync/render 使用）
                getState: () => this._bb_render_state(),
                getStrokes: () => this._current_stroke_history(),
                hooks: {
                    // 回退后委回既有瓦片全量/局部重绘（bounds 原样透传，旧算法零改动）
                    renderAllStrokes: (bounds) => this._render_all_strokes_tiles(bounds),
                    // 瓦片 DPR 更新：维持黑板入场时沿用的 update_visible_tile_dpr(scale, false, true)
                    updateTileDpr: (scale) => {
                        if (this.tile_renderer) {
                            this.tile_renderer.update_visible_tile_dpr(scale, false, true);
                        }
                    },
                    // overlay DPR 更新：实时预览层；底座独立 Canvas2D overlay（见 _lazy_init_canvas 注释）
                    updateOverlayDpr: (scale) => {
                        const bd = this.drawing_engine?.batch_draw;
                        if (bd && typeof bd.update_overlay_dpr === 'function') bd.update_overlay_dpr(scale);
                    },
                    onFallback: (reason) => this._repair_tiles_after_fallback(reason),
                },
            };
            // 可选导出/readback wiring：与主窗口/compare pane 保持一致的调度器接口形状。
            if (typeof this._export_image === 'function') opts.exportImage = this._export_image;
            if (typeof this._readback_png === 'function') opts.readbackPng = this._readback_png;
            if (typeof this._create_webgpu_backend === 'function') {
                opts.createWebgpuBackend = this._create_webgpu_backend;
            } else if (typeof this._readback_png === 'function') {
                // 提供 readback 时默认注入 webgpu backend 包装（与 main/compare 一致）
                opts.createWebgpuBackend = (wgpuOpts) => create_webgpu_backend({
                    ...wgpuOpts,
                    readbackPng: (rbOpts) => this._readback_png(rbOpts),
                });
            }
            this._render_backend = factory(opts);
        }
        return this._render_backend;
    }
    /** 当前页笔画历史（getStrokes 指向：多页切换后自动跟随新页） */
    _current_stroke_history() {
        const page = this.page_manager.get_current_page();
        return page ? page.stroke_history : [];
    }

    /** 归一为主窗口同形状的视图状态（供调度器 / WebGPU 接入层读取） */
    _bb_render_state() {
        const s = this.bb_state;
        return {
            scale: s.scale,
            canvasX: s.canvas_x,
            canvasY: s.canvas_y,
        };
    }

    /**
     * WebGPU 是否接管黑板批注渲染（后端已决策为 webgpu）。
     * 语义与主窗口 main_wgpu_bypasses_tiles 一致：未决策 / 已整体回退均为 false。
     * 零副作用：不会创建 GPU 画布、不会初始化 GPU。
     * @returns {boolean}
     */
    _wgpu_bypasses_tiles() {
        return this._get_render_backend().active_backend === 'webgpu';
    }

    /**
     * 回退到 Canvas2D 后补齐被跳过的瓦片表面（由调度器 onFallback 钩子调用）。
     * 只补表面、不绘制：绘制交由调度器随后统一委派一次，避免同一帧双绘。
     * @param {string} [reason]
     * @returns {boolean} 是否新建了瓦片表面
     */
    _repair_tiles_after_fallback(reason) {
        const tr = this.tile_renderer;
        if (!tr || !this.bb_wrapper) return false;
        if (tr.tileInfos[0]?.canvas) return false;
        tr.init_tiles(this.bb_wrapper, 1);
        return true;
    }

    _merge_wgpu_render_bounds(a, b) {
        if (a === undefined || b === undefined) return undefined; // undefined = full render
        if (!a) return b;
        if (!b) return a;
        return {
            minX: Math.min(a.minX, b.minX),
            minY: Math.min(a.minY, b.minY),
            maxX: Math.max(a.maxX, b.maxX),
            maxY: Math.max(a.maxY, b.maxY),
        };
    }

    _bb_wgpu_can_prewarm() {
        try {
            if (typeof navigator === 'undefined' || !navigator.gpu) return false;
            const cfg = window.DRAW_CONFIG || {};
            if (cfg.annotationBackend !== 'webgpu') return false;
            return true;
        } catch {
            return false;
        }
    }

    _bb_wgpu_schedule_idle(task) {
        try {
            if (typeof requestIdleCallback === 'function') {
                requestIdleCallback(() => { void task(); }, { timeout: 1000 });
                return;
            }
        } catch { /* fall through */ }
        setTimeout(() => { void task(); }, 0);
    }

    async _bb_wgpu_prewarm_now() {
        let ok = false;
        try {
            const backend = this._get_render_backend();
            if (backend && typeof backend.init === 'function') {
                await backend.init();
            }
            if (backend && typeof backend.prewarm === 'function') {
                ok = !!(await backend.prewarm()) || ok;
            } else if (backend && backend.core && typeof backend.core.prewarm === 'function') {
                ok = !!(await backend.core.prewarm()) || ok;
            }
        } catch (e) {
            console.warn('[bb-wgpu-prewarm] backend prewarm failed:', e);
        }
        try {
            const sink = this._get_bb_preview_sink();
            if (sink && !sink.unavailable && typeof sink.prewarm === 'function') {
                ok = !!(await sink.prewarm()) || ok;
            }
        } catch (e) {
            console.warn('[bb-wgpu-prewarm] preview stage prewarm failed:', e);
        }
        return ok;
    }

    _bb_wgpu_prewarm() {
        try {
            if (this._bbWgpuPrewarmDone) return true;
            if (this._bbWgpuPrewarmPromise) return true;
            if (!this._bb_wgpu_can_prewarm()) return false;
            const work = (async () => {
                const ok = await this._bb_wgpu_prewarm_now();
                this._bbWgpuPrewarmDone = !!ok || this._bbWgpuPrewarmDone;
                return !!ok;
            })().catch((e) => {
                console.warn('[bb-wgpu-prewarm] unexpected failure:', e);
                return false;
            }).finally(() => {
                this._bbWgpuPrewarmPromise = null;
            });
            this._bbWgpuPrewarmPromise = work;
            this._bb_wgpu_schedule_idle(async () => {
                try { await work; } catch { /* safe */ }
            });
            return true;
        } catch (e) {
            console.warn('[bb-wgpu-prewarm] schedule failed:', e);
            return false;
        }
    }

    /**
     * 全量渲染入口（供 _render_all_strokes / 切页重建 / resize 调用）。
     * WebGPU 接管时由 GPU 画布全量绘制，跳过瓦片重建（避免双绘）；Canvas2D 时由
     * 调度器经注入钩子委派既有瓦片管线（bounds 局部重绘优化原样透传）。
     *
     * 视图约定（哪一层负责偏移，与主窗口 main_wgpu_render_all 一致）：GPU 画布挂在
     * 带 CSS transform 的 bb_wrapper 内，平移/缩放由容器 CSS transform 独家承担
     * （瓦片与 GPU 画布的共同父节点，见 _get_render_backend 的 container 注入），
     * 故 space = 'canvas'（VIEW_SPACE_CANVAS，常量见 wgpu-integration.js）——
     * 着色器按画布坐标系输出（offset/scale 恒等）。权威说明见 wgpu-integration.js
     * 文件头「视图约定」。
     * @param {{minX:number,minY:number,maxX:number,maxY:number}} [bounds]
     * @returns {Promise<boolean>} true=已由调度器渲染；false=未渲染（调用方自行走 Canvas2D）
     */
    async _wgpu_render_all(bounds) {
        if (this._wgpuRenderAllPromise) {
            this._wgpuRenderAllQueuedBounds = this._wgpuRenderAllQueued
                ? this._merge_wgpu_render_bounds(this._wgpuRenderAllQueuedBounds, bounds)
                : bounds;
            this._wgpuRenderAllQueued = true;
            return this._wgpuRenderAllPromise;
        }

        const run = async () => {
            let nextBounds = bounds;
            let lastOk = false;
            try {
                while (true) {
                    this._wgpuRenderAllQueued = false;
                    this._wgpuRenderAllQueuedBounds = undefined;
                    const backend = this._get_render_backend();
                    await backend.init();
                    void this._bb_wgpu_prewarm();
                    const vr = (typeof this._fetch_visible_rect === 'function') ? this._fetch_visible_rect() : null;
                    lastOk = !!(await backend.render_strokes(this._current_stroke_history(), {
                        canvasX: this.bb_state.canvas_x,
                        canvasY: this.bb_state.canvas_y,
                        scale: this.bb_state.scale,
                        bounds: nextBounds,
                        visibleRect: vr ? { x: vr.x, y: vr.y, width: vr.width, height: vr.height, padding: 0 } : undefined,
                        // 视图约定：'canvas' = 画布坐标系（平移/缩放已由 bb_wrapper 的 CSS
                        // transform 承担，着色器 offset/scale 必须恒等，见 wgpu-integration.js）
                        space: 'canvas',
                        // 不传 dpr：由 WebGPU 接入层按 calc_annotation_dpr(scale) 动态推导，
                        // 与瓦片路径 update_visible_tile_dpr 同语义，并保证 sync_view 判定一致
                    }));
                    if (!this._wgpuRenderAllQueued) break;
                    nextBounds = this._wgpuRenderAllQueuedBounds;
                }
            } finally {
                this._wgpuRenderAllPromise = null;
                this._wgpuRenderAllQueued = false;
                this._wgpuRenderAllQueuedBounds = undefined;
            }
            return lastOk;
        };

        this._wgpuRenderAllPromise = run();
        return this._wgpuRenderAllPromise;
    }

    _calc_bb_annotation_dpr(scale) {
        const cfg = window.DRAW_CONFIG || {};
        const baseDpr = cfg.baseDpr || window.devicePixelRatio || 1;
        const minDpr = cfg.dprMin || 1;
        const maxDpr = cfg.dprMax || 4;
        const step = cfg.dprStep || 0.25;
        let dpr = (Number.isFinite(scale) ? scale : 1) * baseDpr;
        dpr = Math.ceil(dpr / step) * step;
        return Math.max(minDpr, Math.min(maxDpr, dpr));
    }

    _cancel_bb_wgpu_dpr_settle() {
        if (this._bbWgpuDprSettleTimerId) {
            clearTimeout(this._bbWgpuDprSettleTimerId);
            this._bbWgpuDprSettleTimerId = null;
        }
    }

    _schedule_bb_wgpu_dpr_sync(scale, force = false) {
        this._cancel_bb_wgpu_dpr_settle();
        const run = () => {
            this._bbWgpuDprSettleTimerId = null;
            if (this.bb_state.is_zooming && !force) return;
            const dpr = this._calc_bb_annotation_dpr(scale);
            const w = this.bb_width || 0;
            const h = this.bb_height || 0;
            const surface = this._get_render_backend().stats && this._get_render_backend().stats.surface;
            const same = surface && surface.w === w && surface.h === h && surface.dpr === dpr;
            if (same) return;
            this._bbLastWgpuDprSyncScale = scale;
            const vr = (typeof this._fetch_visible_rect === 'function') ? this._fetch_visible_rect() : null;
            this._get_render_backend().sync_view({
                canvasX: this.bb_state.canvas_x,
                canvasY: this.bb_state.canvas_y,
                scale,
                visibleRect: vr ? { x: vr.x, y: vr.y, width: vr.width, height: vr.height, padding: 0 } : undefined,
                space: 'canvas',
            });
        };
        if (force) { run(); return true; }
        const prev = this._bbLastWgpuDprSyncScale || 0;
        const cfg = window.DRAW_CONFIG || {};
        const hysteresis = Math.max(0.15, (cfg.dprStep || 0.25) / Math.max(0.5, cfg.baseDpr || window.devicePixelRatio || 1));
        this._bbWgpuDprSettleTimerId = setTimeout(run, (prev > 0 && Math.abs(scale - prev) < hysteresis) ? 300 : 300);
        return true;
    }

    /**
     * 缩放/平移收尾时同步批注层视图（DPR/尺寸变化才重绘，未变化零开销）。
     * Canvas2D 路径（开关关闭 / 已整体回退）为空路径。
     *
     * 视图约定：space = 'canvas'（VIEW_SPACE_CANVAS）—— GPU 画布在 bb_wrapper 的
     * CSS transform 内，平移/缩放由容器 CSS transform 独家承担，详见
     * _wgpu_render_all 的同名注释与 wgpu-integration.js 文件头「视图约定」。
     * @returns {boolean} 是否由 WebGPU 后端处理
     */
    _wgpu_sync_view() {
        if (!this._wgpu_bypasses_tiles()) return false;
        const view = {
            canvasX: this.bb_state.canvas_x,
            canvasY: this.bb_state.canvas_y,
            scale: this.bb_state.scale,
            space: 'canvas',
        };
        if (this.bb_state.is_zooming) {
            return this._schedule_bb_wgpu_dpr_sync(view.scale, false);
        }
        return this._schedule_bb_wgpu_dpr_sync(view.scale, true);
    }

    /**
     * 笔画提交后的增量落地（DrawingEngine 的 on_stroke_finalized 回调）。
     * - WebGPU 接管：新笔画同样走全量保序提交（draw/erase run 顺序），
     *   不再向瓦片表面增量绘制（tile_renderer.add_stroke 会写同一表面）；
     * - Canvas2D：维持既有瓦片增量 add_stroke 行为（旧算法零改动）。
     * @param {Object} stroke - 已提交笔画
     */

    // ====== WGPU 实时预览 sink（黑板 scoped） ======
    // 与 main_install_preview_sink 同构，但只作用于黑板自己的 batch_draw / wrapper / strokes。
    // 仅在 WebGPU 后端接管时启用；否则保持 Canvas2D overlay 原路径不变。

    _wgpu_preview_takes_over() {
        const backend = this._get_render_backend();
        if (backend.destroyed) return false;
        if (backend.initialized) return backend.active_backend === 'webgpu';
        return backend.preferred_backend === 'webgpu';
    }

    _get_bb_preview_sink() {
        if (!this._bb_preview_sink) {
            this._bb_preview_sink = create_preview_sink({
                batching: this._bb_preview_sink_batching,
                get_strokes: () => this._current_stroke_history(),
                get_batch_manager: () => this.drawing_engine?.batch_draw || null,
                load_stage: async () => {
                    const mod = await import('../canvas/wgpu/wgpu-annotation-layer.js');
                    return mod.create_preview_stage({
                        container: () => this.bb_wrapper,
                        getConfig: () => window.DRAW_CONFIG || {},
                        getState: () => this._bb_render_state(),
                        getStrokes: () => this._current_stroke_history(),
                        // 与黑板 committed render 同约束：'canvas' 空间，平移/缩放由
                        // bb_wrapper 的 CSS transform 承担，预览/历史笔迹同一坐标系。
                        space: 'canvas',
                        // 预览表面只覆盖黑板当前可见画布区域（高缩放下保持屏幕级清晰度）
                        getViewportRect: () => this._fetch_visible_rect(),
                        hooks: { onInactive: (reason) => this._bb_preview_sink?._deactivate(reason) },
                    });
                },
            });
        }
        return this._bb_preview_sink;
    }

    _install_bb_preview_sink() {
        const bdm = this.drawing_engine?.batch_draw;
        if (!bdm) return;
        const sink = this._get_bb_preview_sink();
        if (this._wgpu_preview_takes_over() && !sink.unavailable) {
            bdm.set_preview_sink(sink);
            sink.begin();
            void this._bb_wgpu_prewarm();
        } else {
            bdm.set_preview_sink(null);
        }
    }

    async _on_stroke_finalized(stroke) {
        if (this._wgpu_bypasses_tiles()) {
            await this._wgpu_render_all();
            return;
        }
        if (this.tile_renderer) {
            const page = this.page_manager.get_current_page();
            if (page) {
                this.tile_renderer._strokeHistoryRef = page.stroke_history;
                this.tile_renderer.add_stroke?.(stroke);
            }
        }
    }

    /**
     * 批注层 DPR 同步收尾（黑板缩放/平移收尾点统一入口）。
     * - WebGPU 接管：经调度器 sync_view（仅 DPR/尺寸变化才全量重绘），黑板自身
     *   tile_renderer 不再向同一表面绘制（隔离：任一时刻单一绘制者）；
     * - Canvas2D：维持既有 update_visible_tile_dpr(scale, false, true) 行为逐字不变。
     */
    _sync_annotation_dpr() {
        if (this._wgpu_bypasses_tiles()) {
            this._wgpu_sync_view();
            return;
        }
        if (this.tile_renderer) {
            this.tile_renderer.update_visible_tile_dpr(this.bb_state.scale, false, true);
        }
    }

    // ====== 惯性系统 ======

    _cancel_momentum() {
        if (this._momentum_raf !== null) {
            cancelAnimationFrame(this._momentum_raf);
            this._momentum_raf = null;
        }
    }

    _start_momentum() {
        if (window.DRAW_CONFIG && !window.DRAW_CONFIG.momentumEnabled) return;
        // 双指（缩放/平移）手势松手不触发惯性，仅单指拖拽允许惯性滑行
        if (this._multi_touch_active) return;
        // 手指松开前已停顿（>120ms 无位移）：旧速度不再代表手势意图，不触发惯性
        if (this._last_move_time !== null && performance.now() - this._last_move_time > 120) {
            this._gesture_vx = 0;
            this._gesture_vy = 0;
            return;
        }
        this._cancel_momentum();
        if (this._momentum_raf !== null) return;
        // 矢量钳制：等比缩放保持方向，只压速度
        const k = momentum_clamp_factor(this._gesture_vx, this._gesture_vy, MOMENTUM_MAX_SPEED);
        this._gesture_vx *= k;
        this._gesture_vy *= k;
        this._momentum_last_ts = null;   // 首帧用参考帧长
        this._momentum_raf = requestAnimationFrame(() => this._momentum_tick());
    }

    _momentum_tick() {
        const now = performance.now();
        const dt = this._momentum_last_ts === null
            ? 16.7
            : Math.min(64, Math.max(1, now - this._momentum_last_ts));
        this._momentum_last_ts = now;

        // 指数衰减、帧率无关：每 16.7ms 保留 base（由 momentumLevel 选档）
        const base = momentum_friction_base(window.DRAW_CONFIG?.momentumLevel);
        const friction = Math.pow(base, dt / 16.7);
        let vx = this._gesture_vx * friction;
        let vy = this._gesture_vy * friction;
        // 每帧再钳一次：边界反弹或外部直接写速度都可能把速度叠加放大
        const k = momentum_clamp_factor(vx, vy, MOMENTUM_MAX_SPEED);
        vx *= k;
        vy *= k;
        this._gesture_vx = vx;
        this._gesture_vy = vy;

        // 位移同样按 dt 缩放（速度单位是「每 16.7ms 的像素」）
        const step = dt / 16.7;
        const s = this.bb_state;
        const prevX = s.canvas_x;
        const prevY = s.canvas_y;
        s.canvas_x += vx * step;
        s.canvas_y += vy * step;

        this._update_move_bound();
        this._update_canvas_position();

        // 边界碰撞处理：速度归零（防止贴边滑行）
        if (s.canvas_x === prevX && vx !== 0) {
            this._gesture_vx = 0;
            vx = 0;
        }
        if (s.canvas_y === prevY && vy !== 0) {
            this._gesture_vy = 0;
            vy = 0;
        }

        // 惯性逐帧只做合成层位移；脏块重活交给收尾的 _sync_bb_transform_smooth
        this._sync_bb_transform();

        if (Math.abs(vx) > 0.5 || Math.abs(vy) > 0.5) {
            this._momentum_raf = requestAnimationFrame(() => this._momentum_tick());
        } else {
            this._momentum_raf = null;
            this._sync_bb_transform_smooth(s.canvas_x, s.canvas_y, s.scale, 150);
        }
    }

    _update_bb_gesture_velocity() {
        const s = this.bb_state;
        const now = performance.now();
        const dt = now - this._last_move_time;
        this._last_move_time = now;
        const dx = s.canvas_x - this._last_canvas_x;
        const dy = s.canvas_y - this._last_canvas_y;
        this._last_canvas_x = s.canvas_x;
        this._last_canvas_y = s.canvas_y;
        // 停顿 >200ms（拖住不动再继续）：旧速度作废，从零重新估计
        if (!(dt > 0) || dt > 200) {
            this._gesture_vx = 0;
            this._gesture_vy = 0;
            return;
        }
        // 事件频率归一化：折算成「每 16.7ms 的位移」，鼠标/触屏/手写笔事件率不同但手感一致
        const k = 16.7 / dt;
        const alpha = 0.5;
        this._gesture_vx = this._gesture_vx * (1 - alpha) + dx * k * alpha;
        this._gesture_vy = this._gesture_vy * (1 - alpha) + dy * k * alpha;
    }

    /** 触控交互时启用 GPU 合成层（will-change: transform 内联样式，不使用带 transition 的 class） */
    _touch_enable_gpu() {
        if (this._smooth_transform_timeout_id !== null) {
            clearTimeout(this._smooth_transform_timeout_id);
            this._smooth_transform_timeout_id = null;
        }
        if (this.bb_wrapper) {
            this.bb_wrapper.style.willChange = 'transform';
        }
    }

    /** 触控交互结束后延迟释放 GPU 合成层 */
    _touch_schedule_disable_gpu() {
        if (this._smooth_transform_timeout_id !== null) {
            clearTimeout(this._smooth_transform_timeout_id);
        }
        this._smooth_transform_timeout_id = setTimeout(() => {
            this._smooth_transform_timeout_id = null;
            if (this.bb_wrapper) {
                this.bb_wrapper.style.willChange = '';
            }
        }, 150);
    }

    _fetch_visible_rect() {
        const s = this.bb_state;
        if (this._cached_visible_rect_scale === s.scale &&
            this._cached_visible_rect_x === s.canvas_x &&
            this._cached_visible_rect_y === s.canvas_y &&
            this._cached_visible_rect) {
            return this._cached_visible_rect;
        }

        this._cached_visible_rect_scale = s.scale;
        this._cached_visible_rect_x = s.canvas_x;
        this._cached_visible_rect_y = s.canvas_y;

        const scale = s.scale || 1;
        const canvas_w = window.DRAW_CONFIG.canvasW;
        const canvas_h = window.DRAW_CONFIG.canvasH;

        let visible_x = Math.max(0, -s.canvas_x / scale);
        let visible_y = Math.max(0, -s.canvas_y / scale);
        let visible_w = Math.min(canvas_w - visible_x, this.screen_w / scale);
        let visible_h = Math.min(canvas_h - visible_y, this.screen_h / scale);

        const padding = 10;
        visible_x = Math.max(0, visible_x - padding);
        visible_y = Math.max(0, visible_y - padding);
        visible_w = Math.min(canvas_w - visible_x, visible_w + padding * 2);
        visible_h = Math.min(canvas_h - visible_y, visible_h + padding * 2);

        this._cached_visible_rect = {
            x: visible_x,
            y: visible_y,
            width: visible_w,
            height: visible_h
        };
        return this._cached_visible_rect;
    }

    init(container) {
        if (this.bb_wrapper) return; // 防止重复初始化
        const dom = window.dom;
        const panel = dom.blackboardPanel;
        if (!panel) return;

        this.screen_w = Math.max(1, container.clientWidth);
        this.screen_h = Math.max(1, container.clientHeight);

        const canvas_wrap = dom.blackboardCanvasWrap;

        // 创建分块包装器（CSS transform 目标）
        this.bb_wrapper = document.createElement('div');
        this.bb_wrapper.className = 'bb-canvas-wrapper';
        this.bb_wrapper.style.width = window.DRAW_CONFIG.canvasW + 'px';
        this.bb_wrapper.style.height = window.DRAW_CONFIG.canvasH + 'px';
        canvas_wrap.appendChild(this.bb_wrapper);

        // tile_renderer / overlay_canvas / DrawingEngine 子模块
        // 延迟到首次 open() 中初始化，减少应用启动时不必要的 canvas 创建
        this.tile_renderer = null;
        this.overlay_canvas = null;
        this.overlay_ctx = null;

        // 初始化状态位置：居中画布
        const init_x = -(window.DRAW_CONFIG.canvasW - this.screen_w) / 2;
        const init_y = -(window.DRAW_CONFIG.canvasH - this.screen_h) / 2;
        this.bb_state.canvas_x = init_x;
        this.bb_state.canvas_y = init_y;
        this.bb_state.scale = 1;
        this._update_move_bound();
        this._update_canvas_position();
        this._sync_bb_transform();

        // 初始化 DrawingEngine（仅构造函数，子模块延迟初始化）
        this.drawing_engine = new DrawingEngine({
            get_rect: () => this.bb_wrapper?.getBoundingClientRect() || null,
            get_scale: () => this.bb_state.scale,
            get_origin: () => ({ x: this.bb_state.canvas_x, y: this.bb_state.canvas_y }),
            set_origin: (x, y) => {
                this.bb_state.canvas_x = x;
                this.bb_state.canvas_y = y;
                this._update_canvas_position();
                this._sync_bb_transform();
            },
            get_stroke_history: () => this.page_manager.get_current_page()?.stroke_history || null,
            get_eraser_hint_rect: () => this.bb_wrapper?.parentElement?.getBoundingClientRect() || null,
            render_all_strokes: (bounds) => this._render_all_strokes(bounds),
            on_stroke_finalized: (stroke, bounds) => this._on_stroke_finalized(stroke, bounds),
            // 预览 sink 安装钩子：DrawingEngine 在笔划开始前调用（WGPU 实时预览接管）
            install_preview_sink: () => this._install_bb_preview_sink()
        });

        this.page_manager.init();

        // 不再使用 #blackboardCanvas，隐藏之
        if (dom.blackboardCanvas) {
            dom.blackboardCanvas.style.display = 'none';
        }

        // 缓存主工具栏 DOM 引用，黑板打开时整体隐藏/恢复，不再单独控制各区域
        this._cached_main_toolbar = document.querySelector('.toolbar');
        this._cached_toolbar_display = null;

        // resize 时失效 container rect 缓存，避免下一次 _handle_wheel 读到过期 rect
        this._resize_handler = () => this._invalidate_cached_container_rect();
        window.addEventListener('resize', this._resize_handler, { passive: true });

        this._setup_events();
        this._setup_keyboard_events();
        // 工具栏事件必须在此绑定：黑板模块是惰性加载的（首次点击 #btnBlackboard 才
        // import + init），启动时 main_setup_all_events() 里的
        // `if (window.blackboardManager)` 守卫不成立，不会代为绑定。
        this.setup_toolbar_events();
        this._sync_page_buttons();
        this._update_page_indicator();
        this._sync_hide_text();
    }

    /**
     * 延迟初始化 Canvas 层：tile_renderer、overlay、DrawingEngine 子模块。
     *
     * 关于「WebGPU 接管时是否还要创建瓦片」——与主窗口（init.js / main.js）保持同语义：
     * 瓦片表面照常创建（黑板的实时擦除预览由 batch-draw.js 直接写在瓦片上，见
     * src/modules/canvas/batch-draw.js 的 _each_visible_tile / eraseByTile 路径），
     * 但**绘制权**由调度结果决定：WebGPU 接管后黑板自身所有提交路径
     * （全量重绘 / 切页重建 / resize / 增量 add_stroke / DPR 收尾 / 快照写回）
     * 一律旁路瓦片，改由 GPU 画布绘制；Canvas2D 路径逐字沿用旧算法。
     * 因此瓦片表面存在 ≠ 双绘：接管期间只有 GPU 画布向可见表面绘制。
     *
     * overlay（实时预览）本轮仍归 Canvas2D overlay（DrawingEngine 的 batch_draw），
     * 边界见文件顶部「overlay 边界」注释。
     */
    _lazy_init_canvas() {
        if (this.tile_renderer) return; // 已初始化

        const canvas_wrap = window.dom.blackboardCanvasWrap;

        // 分块渲染器
        this.tile_renderer = new window.TileRenderer({
            strokeHistoryRef: null,
            getVisibleRect: () => this._fetch_visible_rect(),
            canvasW: window.DRAW_CONFIG.canvasW,
            canvasH: window.DRAW_CONFIG.canvasH,
            skipBaseCache: true
        });
        this.tile_renderer.init_tiles(this.bb_wrapper, 1);

        // 覆盖层（实时预览，独立于分块包装器之外）
        this.overlay_canvas = document.createElement('canvas');
        this.overlay_canvas.className = 'blackboard-overlay';
        this.overlay_canvas.style.width = this.screen_w + 'px';
        this.overlay_canvas.style.height = this.screen_h + 'px';
        canvas_wrap.appendChild(this.overlay_canvas);
        this.overlay_ctx = this.overlay_canvas.getContext('2d');
        this.overlay_ctx.imageSmoothingEnabled = false;

        // batch_draw 使用覆盖层
        this.drawing_engine.init_batch_draw(this.overlay_canvas, this.overlay_ctx);
        this.drawing_engine.batch_draw._tileRenderer = this.tile_renderer;
        // 按 DPR 调整 overlay canvas 实际像素尺寸
        const init_dpr = this.drawing_engine.batch_draw._overlayDpr || 1;
        this.overlay_canvas.width = Math.ceil(this.screen_w * init_dpr);
        this.overlay_canvas.height = Math.ceil(this.screen_h * init_dpr);

        // 橡皮擦提示
        this.drawing_engine.init_eraser_hint(canvas_wrap);

        // 历史管理器由 open() 中 push_history_isolate 负责初始化，此处不重复调用
    }

    _setup_keyboard_events() {
        document.addEventListener('keydown', (e) => {
            if (!this.is_open) return;

            if (e.key === 'Escape') {
                e.preventDefault();
                this.close();
            }
        });
    }

    _update_button_status() {
        const can_undo = history_validate_undo();
        // 黑板自己的撤销按钮
        const bb_undo = document.getElementById('bbUndo');
        if (bb_undo) bb_undo.disabled = !can_undo;
        // 主工具栏撤销按钮（黑板开着时被隐藏，但保留状态同步）
        const dom = window.dom;
        if (dom.btnUndo) dom.btnUndo.disabled = !can_undo;
    }

    /** 从主工具栏同步文字显隐状态到黑板工具栏 */
    _sync_hide_text() {
        // 通过 span display 状态同步，而非 CSS 类
        const mainSpan = document.querySelector('.toolbar .toolbar-btn span:not(img)');
        const isHidden = mainSpan && mainSpan.style.display === 'none';
        document.querySelectorAll('.bb-toolbar .toolbar-btn span:not(img)').forEach(span => {
            span.style.display = isHidden ? 'none' : '';
        });
        // 同步按钮尺寸类
        const main = document.querySelector('.toolbar');
        const bb = document.getElementById('bbToolbar');
        if (main && bb) {
            bb.classList.toggle('hide-text', main.classList.contains('hide-text'));
        }
    }

    /** 同步黑板模式按钮激活态（复用主题 .active 类） */
    _update_mode_buttons(mode) {
        const btns = document.querySelectorAll('#bbToolbar .function-btn');
        for (const btn of btns) {
            btn.classList.toggle('active', btn.dataset.bbMode === mode);
        }
    }

    async open() {
        if (this.is_open) return;

        // 首次打开时延迟初始化 tile_renderer / overlay / DrawingEngine 子模块
        this._lazy_init_canvas();

        if (window.main_update_camera_state && window.state.isCameraOpen) {
            this._was_camera_open_before = true;
            await window.main_update_camera_state(false);
        } else {
            this._was_camera_open_before = false;
        }

        if (window.main_submit_stroke) {
            await window.main_submit_stroke();
        }
        if (window.batchDrawManager) {
            window.batchDrawManager.batch_draw_delete_all();
        }
        if (window.main_update_mode) {
            window.main_update_mode('move');
        }
        this._update_mode_buttons('move');

        // 使用 DrawingEngine 隔离历史
        this.drawing_engine.push_history_isolate(() => {
            this._update_button_status();
        });

        // 面板弹出过渡期间禁止绘制（修复 getBoundingClientRect 过渡中偏移 bug）
        this.drawing_engine.set_painting_allowed(false);

        this.is_open = true;

        const dom = window.dom;
        dom.blackboardPanel.classList.add('active');

        // 监听 CSS transition 实际结束，替代固定 400ms 等待
        const transition_promise = new Promise(resolve => {
            const panel = dom.blackboardPanel;
            let resolved = false;
            const on_end = (e) => {
                if (e.propertyName === 'transform') {
                    panel.removeEventListener('transitionend', on_end);
                    resolved = true;
                    resolve();
                }
            };
            panel.addEventListener('transitionend', on_end);
            // 安全兜底：防止 transitionend 因故未触发
            setTimeout(() => {
                if (!resolved) {
                    panel.removeEventListener('transitionend', on_end);
                    resolve();
                }
            }, 600);
        });

        this._switch_toolbar(true);
        this._sync_hide_text();

        if (window.main_update_mode) {
            await window.main_update_mode('comment');
        }
        this._update_mode_buttons('comment');

        // 等待面板过渡完成后再允许绘制
        await transition_promise;
        this.drawing_engine.set_painting_allowed(true);

        this._last_loaded_index = -1;
        await this._load_page_strokes(this.page_manager.current_index);
        this._update_page_indicator();
        this._update_button_status();
    }

    async close() {
        if (!this.is_open) return;
        this.is_open = false;

        if (this._animate_timer_id !== null) {
            clearTimeout(this._animate_timer_id);
            this._animate_timer_id = null;
        }
        if (this.bb_wrapper) {
            this.bb_wrapper.classList.remove('smooth-transform');
            this.bb_wrapper.style.willChange = '';
        }
        // 清理 gesture 模块 — 仅重置状态，不销毁 InputSource/PinchZoomSource。
        // 两者保持附着但不会收到事件（面板关闭时 transform 移出屏幕）。
        // 防止下次 open() 时手势事件丢失导致无法批注/缩放。
        if (this._input_source) {
            // 重置活跃指针状态（防止残留状态污染下次 open）
            this._input_source._emitAllUp(VirtualDeviceType.LostCapture);
            // 重新 attach 确保状态干净
            this._input_source.detach();
            this._input_source.attach();
        }
        // 重置 PinchZoomSource 内部状态（不移除监听）
        if (this._pinch_source) {
            this._pinch_source._isPinching = false;
        }
        this.bb_state.is_scaling = false;
        this.bb_state.is_dragging = false;

        // 通过 DrawingEngine 提交未完成的笔画
        if (this.drawing_engine.is_drawing || this.drawing_engine.current_stroke) {
            await this.drawing_engine._submit_stroke();
        }
        this.drawing_engine._hide_eraser_hint();
        this.drawing_engine._hide_palm_eraser_hint();

        // 关闭前保存当前页的 undo/redo 和 tile 快照
        const cur_page = this.page_manager.get_current_page();
        if (cur_page) {
            cur_page.undo_list = [...history_state.undo_list];
            cur_page.redo_list = [...history_state.redo_list];
            if (this.tile_renderer) this._save_page_tile_snapshots(cur_page);
        }

        // DrawingEngine 恢复全局历史
        this.drawing_engine.pop_history_isolate();

        const dom = window.dom;
        dom.blackboardPanel.classList.remove('active');

        this._switch_toolbar(false);

        if (this._was_camera_open_before && window.main_update_camera_state) {
            this._was_camera_open_before = false;
            await window.main_update_camera_state(true);
        }
    }

    _switch_toolbar(bb_active) {
        // 隐藏/恢复主工具栏整体，不与各区域或阅读器工具栏耦合
        if (this._cached_main_toolbar) {
            if (bb_active) {
                this._cached_toolbar_display = this._cached_main_toolbar.style.display;
                this._cached_main_toolbar.style.display = 'none';
            } else {
                if (this._cached_toolbar_display !== undefined) {
                    this._cached_main_toolbar.style.display = this._cached_toolbar_display || '';
                }
                this._cached_toolbar_display = null;

                if (window.main_update_mode) {
                    window.main_update_mode('move');
                }
            }
        }
    }

    _setup_events() {
        const wrap = window.dom.blackboardCanvasWrap;
        if (!wrap) return;

        const input = new InputSource(wrap);
        this._input_source = input;
        input.attach();

        // ====== 输入事件（绘制、手掌擦除、拖拽平移） ======
        input.on('inputDown', async (ev) => {
            if (!this.is_open) return;
            this._cancel_momentum();
            this.bb_state.cached_inv_scale = 1 / this._fetch_safe_scale();

            if (this.drawing_engine.isPalmErasing) return;

            // 缩放中不处理任何状态切换，直到手势结束重置
            if (this.bb_state.is_zooming) return;

            // 4+ 触点手掌检测（所有设备路径统一处理）
            if ((window.DRAW_CONFIG?.palmEraserEnabled !== false) && input.activeCount >= 4) {
                const palmEraser = window.__palmEraser;
                if (palmEraser) {
                    let isPalm = false;
                    let centerX = 0, centerY = 0;

                    if (ev.originEvent?.touches) {
                        // TouchEvent 路径
                        isPalm = palmEraser.is_palm_by_touch_count(ev.originEvent.touches);
                        if (isPalm) {
                            const c = palmEraser.get_palm_center(ev.originEvent.touches);
                            centerX = c.x;
                            centerY = c.y;
                        }
                    } else {
                        // PointerEvent 路径
                        const positions = input.getActivePositions();
                        isPalm = palmEraser.is_palm_by_positions(positions);
                        if (isPalm) {
                            const c = palmEraser.get_palm_center_from_positions(positions);
                            centerX = c.x;
                            centerY = c.y;
                        }
                    }

                    if (isPalm) {
                        if (this.drawing_engine.is_drawing || this.drawing_engine.current_stroke) {
                            this.drawing_engine.is_drawing = false;
                            await this.drawing_engine._submit_stroke();
                        }
                        const sourceIds = input.activeEvents.map(e => e.id);
                        this.drawing_engine._start_palm_erase(centerX, centerY, window.DRAW_CONFIG?.palmEraserSize || 60, sourceIds);
                        return;
                    }
                }
            }

            // 多指触摸时跳过首指以外的输入（留给 PinchZoomSource 处理）
            if (input.activeCount > 1) return;

            // 拖拽平移（move 模式）
            if (this.draw_mode === 'move') {
                this._multi_touch_active = false;  // 全新单指拖拽：允许惯性
                this._last_move_time = performance.now();
                this.bb_state.is_dragging = true;
                this.bb_state.start_drag_x = ev.position.x - this.bb_state.canvas_x;
                this.bb_state.start_drag_y = ev.position.y - this.bb_state.canvas_y;
                this._last_canvas_x = this.bb_state.canvas_x;
                this._last_canvas_y = this.bb_state.canvas_y;
                this._gesture_vx = 0;
                this._gesture_vy = 0;
                this._touch_enable_gpu();
                return;
            }

            // PointerEvent / MouseEvent 路径 → 委托 DrawingEngine
            if (window.PointerEvent || ev.originEvent?.type === 'mousedown') {
                this.drawing_engine.handle_pointer_down(ev.originEvent);
                return;
            }

            // TouchEvent 路径（非 PointerEvent）：单指绘制
            if (!window.PointerEvent && ev.originEvent?.touches?.length === 1) {
                this.drawing_engine.draw_canvas_rect = this._get_canvas_rect();
                if (!this.drawing_engine.draw_canvas_rect) return;
                this.drawing_engine.is_drawing = true;
                const inv = this.bb_state.cached_inv_scale;
                const touch = ev.originEvent.touches[0];
                this.drawing_engine.last_x = (touch.clientX - this.drawing_engine.draw_canvas_rect.left) * inv;
                this.drawing_engine.last_y = (touch.clientY - this.drawing_engine.draw_canvas_rect.top) * inv;
                this.drawing_engine._start_stroke(this.draw_mode === 'comment' ? 'draw' : 'erase');
            }
        });

        input.on('inputMove', (ev) => {
            if (!this.is_open) return;

            if (this.drawing_engine.isPalmErasing) {
                this.drawing_engine._update_palm_erase_from_input(input);
                return;
            }

            const s = this.bb_state;

            // 拖拽平移
            if (s.is_dragging) {
                s.canvas_x = ev.position.x - s.start_drag_x;
                s.canvas_y = ev.position.y - s.start_drag_y;
                this._update_canvas_position();
                this._update_bb_gesture_velocity();
                // 脏检查 + rAF 节流
                if (this._bb_last_transform.x !== s.canvas_x ||
                    this._bb_last_transform.y !== s.canvas_y ||
                    this._bb_last_transform.scale !== s.scale) {
                    this._sync_bb_transform_schedule(s.canvas_x, s.canvas_y, s.scale);
                }
                return;
            }

            if (this.draw_mode === 'eraser') {
                this.drawing_engine._update_eraser_hint_position(ev.position.x, ev.position.y);
            }

            // PointerEvent / MouseEvent 路径
            if (window.PointerEvent || ev.originEvent?.type === 'mousemove') {
                this.drawing_engine.handle_pointer_move(ev.originEvent);
                return;
            }

            // TouchEvent 路径
            if (!window.PointerEvent && ev.originEvent?.touches?.length === 1 && this.drawing_engine.is_drawing) {
                this.drawing_engine._handle_single_touch_draw(ev.originEvent.touches[0]);
            }
        });

        input.on('inputUp', async (ev) => {
            if (!this.is_open) return;

            if (this.drawing_engine.isPalmErasing) {
                if (!this.drawing_engine._has_active_palm_source(input)) {
                    await this.drawing_engine._end_palm_erase();
                }
                return;
            }

            const s = this.bb_state;

            // 拖拽结束
            if (s.is_dragging) {
                s.is_dragging = false;
                // 立即 flush 最终位置（取消 rAF 节流）
                this._flush_bb_transform(s.canvas_x, s.canvas_y, s.scale);
                this._touch_schedule_disable_gpu();
                if (this.draw_mode === 'move' && (Math.abs(this._gesture_vx) > 2 || Math.abs(this._gesture_vy) > 2)) {
                    this._update_move_bound();
                    this._update_canvas_position();
                    this._start_momentum();
                }
                return;
            }

            // PointerEvent / MouseEvent 路径
            if (window.PointerEvent || ev.originEvent?.type === 'mouseup') {
                await this.drawing_engine.handle_pointer_up(ev.originEvent);
                return;
            }

            // TouchEvent 路径
            if (!window.PointerEvent) {
                if (this.drawing_engine.is_drawing || this.drawing_engine.current_stroke) {
                    this.drawing_engine.is_drawing = false;
                    this.drawing_engine.draw_canvas_rect = null;
                    await this.drawing_engine._submit_stroke();
                }
            }
        });

        // ====== 两指捏合缩放 ======
        const pinch = new PinchZoomSourceV2(input);
        this._pinch_source = pinch;

        pinch.onPinchStarted = (ev) => {
            if (!this.is_open) return;
            this._multi_touch_active = true;  // 双指手势：松手不触发惯性
            this._cancel_momentum();
            // 取消任何 pending 的 transform rAF，避免残留覆盖新位置
            if (this._bb_transform_raf_id !== null) {
                cancelAnimationFrame(this._bb_transform_raf_id);
                this._bb_transform_raf_id = null;
            }
            this._pending_bb_transform = null;

            const s = this.bb_state;
            s.cached_inv_scale = 1 / this._fetch_safe_scale();

            // 取消当前笔画
            if (this.drawing_engine.is_drawing || this.drawing_engine.current_stroke) {
                this.drawing_engine.is_drawing = false;
                if (this.drawing_engine.current_stroke) {
                    this.drawing_engine._submit_stroke();
                }
                if (this.drawing_engine.batch_draw) {
                    this.drawing_engine.batch_draw.batch_draw_delete_all();
                }
            }

            s.is_dragging = false;
            s.is_scaling = true;
            s.start_scale = s.scale;

            // 缩放边界阻尼器：消除贴墙时的触控噪声"呼吸"抖动
            this._bb_zoom_damper ??= new ZoomWallDamper();
            this._bb_zoom_damper.reset(
                s.scale,
                window.DRAW_CONFIG?.minScale || 0.5,
                window.DRAW_CONFIG ? window.DRAW_CONFIG.maxScaleImage : 3
            );

            // V2: midpoint anchor
            s.start_mid_cx = (ev.centerX - s.canvas_x) / s.scale;
            s.start_mid_cy = (ev.centerY - s.canvas_y) / s.scale;
            s.start_canvas_x = s.canvas_x;
            s.start_canvas_y = s.canvas_y;
            this._last_canvas_x = s.canvas_x;
            this._last_canvas_y = s.canvas_y;
            this._gesture_vx = 0;
            this._gesture_vy = 0;
            this._touch_enable_gpu();
        };

        pinch.onPinchDelta = (ev) => {
            if (!this.is_open) return;
            const s = this.bb_state;
            if (!s.is_scaling) return;

            const max_scale = window.DRAW_CONFIG ? window.DRAW_CONFIG.maxScaleImage : 3;
            const min_scale = window.DRAW_CONFIG?.minScale || 0.5;

            // V2: incremental scale + midpoint anchor + wall damper
            s.scale = this._bb_zoom_damper.update(ev.scale);
            s.canvas_x = ev.centerX - s.start_mid_cx * s.scale;
            s.canvas_y = ev.centerY - s.start_mid_cy * s.scale;

            this._update_move_bound();
            this._update_canvas_position();

            this._set_zooming();
            this._update_bb_gesture_velocity();

            // rAF 节流更新 transform
            this._sync_bb_transform_schedule(s.canvas_x, s.canvas_y, s.scale);
        };

        pinch.onPinchCompleted = () => {
            if (!this.is_open) return;
            const s = this.bb_state;
            s.is_scaling = false;
            // 取消 rAF 节流，避免回调覆盖后续 smooth transition
            if (this._bb_transform_raf_id !== null) {
                cancelAnimationFrame(this._bb_transform_raf_id);
                this._bb_transform_raf_id = null;
            }
            this._pending_bb_transform = null;
            this._cancel_zoom_debounce();

            if (this.draw_mode === 'move') this._multi_touch_active = false;
            if (input.activeCount === 1 && this.draw_mode === 'move') {
                const ev = input.activeEvents[0];
                if (ev) {
                    s.is_dragging = true;
                    this._last_move_time = performance.now();
                    s.start_drag_x = ev.position.x - s.canvas_x;
                    s.start_drag_y = ev.position.y - s.canvas_y;
                }
            } else if (input.activeCount === 0) {
                this._update_move_bound();
                this._update_canvas_position();
                this._sync_bb_transform();
                if (this.draw_mode === 'move' && (Math.abs(this._gesture_vx) > 2 || Math.abs(this._gesture_vy) > 2)) {
                    this._start_momentum();
                }
                this._touch_schedule_disable_gpu();
            }
        };

        // ====== 滚轮缩放（独立于 gesture 模块） ======
        wrap.addEventListener('wheel', (e) => this._handle_wheel(e), { passive: false });
    }

    _teardown_gesture() {
        if (this._pinch_source) {
            this._pinch_source.destroy();
            this._pinch_source = null;
        }
        if (this._input_source) {
            this._input_source.detach();
            this._input_source = null;
        }
    }

    /** 窗口 resize 时失效 container rect 缓存 */
    _invalidate_cached_container_rect() {
        this._cached_container_rect = null;
    }

    _handle_wheel(e) {
        if (!this.is_open) return;
        if (this.drawing_engine?.is_drawing) return;
        if (this.tile_renderer) this.tile_renderer.cancel_idle_shrink();
        e.preventDefault();

        const s = this.bb_state;
        const max_scale = window.DRAW_CONFIG ? window.DRAW_CONFIG.maxScaleImage : 3;
        const min_scale = window.DRAW_CONFIG ? window.DRAW_CONFIG.minScale : 0.5;
        const delta = e.deltaY > 0 ? -0.1 : 0.1;
        const new_scale = Math.max(min_scale, Math.min(max_scale, s.scale + delta));

        if (new_scale !== s.scale) {
            // 缓存 container rect 避免每次滚轮触发 layout 回流
            if (!this._cached_container_rect) {
                this._cached_container_rect = window.dom.canvasContainer.getBoundingClientRect();
            }
            const container_rect = this._cached_container_rect;
            const mouse_x = e.clientX - container_rect.left;
            const mouse_y = e.clientY - container_rect.top;

            const old_scale = s.scale;
            const scale_ratio = new_scale / old_scale;
            const target_x = mouse_x - (mouse_x - s.canvas_x) * scale_ratio;
            const target_y = mouse_y - (mouse_y - s.canvas_y) * scale_ratio;

            s.scale = new_scale;
            s.canvas_x = target_x;
            s.canvas_y = target_y;

            this._update_move_bound();
            this._update_canvas_position();
            this._sync_bb_transform_smooth(s.canvas_x, s.canvas_y, s.scale, 200);

            // mark_all 与 update_visible_tile_dpr 在缩放时重复，移除冗余的全标记
            // _sync_bb_transform_smooth → update_visible_tile_dpr 已处理 DPR 变化
        }
    }

    setup_toolbar_events() {
        // 幂等：init() 与 main_setup_all_events() 都可能调用（惰性加载后两者先后发生），
        // 重复绑定会让一次点击触发多次 close()/模式切换。
        if (this._toolbar_events_bound) return;
        this._toolbar_events_bound = true;

        const dom = window.dom;

        // 关闭
        if (dom.bbClose) {
            dom.bbClose.addEventListener('click', () => this.close());
        }

        // 模式按钮 — 直接调用 main_show_pen_control_panel / main_update_mode，按钮取自黑板自身
        const handle_mode_click = (btn) => {
            const mode = btn.dataset.bbMode;
            if (this.draw_mode === mode) {
                // 已激活的按钮再次点击 → 唤出笔控制面板（move 无面板）
                if (mode === 'move') {
                    window.main_update_mode?.('move');
                    this._update_mode_buttons('move');
                    return;
                }
                if (mode === 'eraser' && window.DRAW_CONFIG?.eraserSpeedEnabled) return;
                window.main_show_pen_control_panel?.(btn, mode);
            } else {
                // 切换到新模式
                window.main_update_mode?.(mode);
                this._update_mode_buttons(mode);
            }
        };
        const mode_btns = document.querySelectorAll('#bbToolbar .function-btn');
        for (const btn of mode_btns) {
            btn.addEventListener('click', () => handle_mode_click(btn));
        }

        // 撤销
        const bb_undo = document.getElementById('bbUndo');
        if (bb_undo) {
            bb_undo.addEventListener('click', () => this.handle_undo());
        }
        
        // 翻页
        const prev_btn = document.getElementById('bbPagePrev');
        const next_btn = document.getElementById('bbPageNext');
        const add_btn = document.getElementById('bbPageAdd');

        if (prev_btn) {
            prev_btn.addEventListener('click', () => this.handle_page_nav_prev());
        }
        if (next_btn) {
            next_btn.addEventListener('click', () => this.handle_page_nav_next());
        }
        if (add_btn) {
            add_btn.addEventListener('click', () => this.handle_page_add());
        }
    }

    _get_canvas_rect() {
        return this.bb_wrapper ? this.bb_wrapper.getBoundingClientRect() : null;
    }

    /** 清理触摸手势的 rAF 节流和 GPU 合成层 */
    _cleanup_touch_gesture() {
        if (this._touch_raf_id !== null) {
            cancelAnimationFrame(this._touch_raf_id);
            this._touch_raf_id = null;
        }
        this._touch_pending_data = null;
        // 标记缩放结束，让后续 _sync_bb_transform 可以更新 tile
        // 注意：不取消 debounce 定时器，由定时器完成最终 tile 刷新
        this.bb_state.is_zooming = false;
        this._touch_schedule_disable_gpu();
    }

    // ====== 快照 ======

    _save_tile_snapshots() {
        const tr = this.tile_renderer;
        if (!tr) return null;
        // WebGPU 接管：权威表面是 GPU 画布，瓦片像素无效，不缓存快照
        // （保持 snapshot_dirty，回退后由历史全量重建）
        if (this._wgpu_bypasses_tiles()) return null;
        return tr.tileInfos.map(info => {
            const w = info.canvas.width;
            const h = info.canvas.height;
            return info.ctx.getImageData(0, 0, w, h);
        });
    }

    _restore_tile_snapshots(snapshots) {
        const tr = this.tile_renderer;
        if (!tr || !snapshots) return false;
        // WebGPU 接管：不得向瓦片表面写回像素（隔离：单一绘制者），交由 GPU 全量重绘
        if (this._wgpu_bypasses_tiles()) return false;
        for (let i = 0; i < tr.tileInfos.length; i++) {
            const info = tr.tileInfos[i];
            const snap = snapshots[i];
            if (snap && info.canvas && snap.width === info.canvas.width && snap.height === info.canvas.height) {
                info.ctx.putImageData(snap, 0, 0);
            }
        }
        return true;
    }

    // ====== 渲染 — 使用主渲染管线 ======

    async _render_all_strokes(bounds) {
        // 渲染后端调度：WebGPU 接管时整屏批注由 GPU 画布绘制，跳过瓦片重建（避免双绘）；
        // Canvas2D 时由调度器委派既有瓦片管线（bounds 局部重绘优化原样透传）。
        if (await this._wgpu_render_all(bounds)) return;
        return this._render_all_strokes_tiles(bounds);
    }

    /** 既有瓦片全量/局部重绘（原 _render_all_strokes 主体，逐字保留） */
    async _render_all_strokes_tiles(bounds) {
        const page = this.page_manager.get_current_page();
        if (!page) return;

        if (this.tile_renderer) {
            const orig_scale = window.state.scale;
            window.state.scale = this.bb_state.scale;

            window.main_reset_context_state();
            this.tile_renderer._strokeHistoryRef = page.stroke_history;
            this.tile_renderer.mark_strokes_changed();

            if (bounds && isFinite(bounds.minX) && isFinite(bounds.minY) &&
                          isFinite(bounds.maxX) && isFinite(bounds.maxY)) {
                const infos = this.tile_renderer.infos_for_segment(
                    bounds.minX, bounds.minY,
                    bounds.maxX, bounds.maxY
                );
                for (const info of infos) {
                    this.tile_renderer.dirty.add(info.key);
                }
            } else {
                this.tile_renderer.mark_all();
            }

            try {
                this.tile_renderer.rebuild_all();
            } finally {
                window.state.scale = orig_scale;
            }
        }
        page.snapshot_dirty = true;
    }

    _save_page_tile_snapshots(page) {
        const snapshots = this._save_tile_snapshots();
        if (snapshots) {
            page.tile_snapshots = snapshots;
            page.snapshot_dirty = false;
        }
    }

    _restore_page_tile_snapshots(page) {
        return this._restore_tile_snapshots(page.tile_snapshots);
    }

    async _rebuild_from_history(page) {
        if (this._wgpu_bypasses_tiles()) {
            // WebGPU 接管：切页/尺寸变化后由 GPU 画布按当前页 stroke_history 全量重绘，
            // 不再向瓦片表面绘制；快照标记为脏（回退后由历史全量重建）
            await this._wgpu_render_all();
            page.snapshot_dirty = true;
            return;
        }
        if (!this.tile_renderer) return;

        const orig_scale = window.state.scale;
        window.state.scale = this.bb_state.scale;

        window.main_reset_context_state();
        this.tile_renderer._strokeHistoryRef = page.stroke_history;
        this.tile_renderer.mark_strokes_changed();
        this.tile_renderer.mark_all();

        try {
            this.tile_renderer.rebuild_all();
        } finally {
            window.state.scale = orig_scale;
        }
    }

    async _load_page_strokes(index) {
        // 保存当前页的 undo/redo 和历史和 tile 快照
        if (this._last_loaded_index >= 0 && this._last_loaded_index < this.page_manager.pages_list.length) {
            const prev_page = this.page_manager.pages_list[this._last_loaded_index];
            prev_page.undo_list = history_state.undo_list;
            prev_page.redo_list = history_state.redo_list;
            this._save_page_tile_snapshots(prev_page);
        }
        this._last_loaded_index = index;

        const page = this.page_manager.pages_list[index];
        if (!page) return;

        // 恢复目标页的 undo/redo 历史
        history_state.undo_list = page.undo_list || [];
        history_state.redo_list = page.redo_list || [];
        history_reset_executing();

        // 优先从 tile 快照恢复（像素级精确，保留 batch draw 的擦除效果）
        // 没有快照或标记脏时从 stroke_history 重建
        // WebGPU 接管时一律走 GPU 全量重绘（瓦片快照不写回表面，见 _restore_tile_snapshots）
        if (page.snapshot_dirty || !page.tile_snapshots || this._wgpu_bypasses_tiles()) {
            await this._rebuild_from_history(page);
            this._save_page_tile_snapshots(page);
        } else {
            this._restore_page_tile_snapshots(page);
        }
        this._update_button_status();
    }

    // ====== 撤销与清空 — 委托 DrawingEngine ======

    async handle_undo() {
        await this.drawing_engine.handle_undo();
        this._update_button_status();
    }

    async handle_clear() {
        const page = this.page_manager.get_current_page();
        await this.drawing_engine.handle_clear(page?.stroke_history);
        this._update_button_status();
    }

    // ====== 多页导航 ======

    async handle_page_nav_prev() {
        if (this.drawing_engine.is_drawing) return;
        if (this.drawing_engine.current_stroke) {
            await this.drawing_engine._submit_stroke();
        }
        const moved = this.page_manager.nav_prev();
        if (moved) {
            await this._load_page_strokes(this.page_manager.current_index);
            this._update_page_indicator();
            this._sync_page_buttons();
            this._update_button_status();
        }
    }

    async handle_page_nav_next() {
        if (this.drawing_engine.is_drawing) return;
        if (this.drawing_engine.current_stroke) {
            await this.drawing_engine._submit_stroke();
        }
        const moved = this.page_manager.nav_next();
        if (moved) {
            await this._load_page_strokes(this.page_manager.current_index);
            this._update_page_indicator();
            this._sync_page_buttons();
            this._update_button_status();
        }
    }

    async handle_page_add() {
        if (this.drawing_engine.is_drawing) return;
        if (this.drawing_engine.current_stroke) {
            await this.drawing_engine._submit_stroke();
        }
        this.page_manager.add_page();
        const new_idx = this.page_manager.current_index;
        await this._load_page_strokes(new_idx);
        this._update_page_indicator();
        this._sync_page_buttons();
        this._update_page_indicator();
        this._update_button_status();
    }


    _update_page_indicator() {
        const el = document.getElementById('bbPageIndicator');
        if (el) {
            el.textContent = `${this.page_manager.current_index + 1} / ${this.page_manager.get_page_count()}`;
        }
    }

    _sync_page_buttons() {
        const prev_btn = document.getElementById('bbPagePrev');
        const next_btn = document.getElementById('bbPageNext');
        if (prev_btn) prev_btn.disabled = this.page_manager.current_index <= 0;
        if (next_btn) next_btn.disabled = this.page_manager.current_index >= this.page_manager.get_page_count() - 1;

        const add_btn = document.getElementById('bbPageAdd');
        if (add_btn) add_btn.disabled = false;
    }

    async resize(screen_w, screen_h) {
        this.screen_w = screen_w;
        this.screen_h = screen_h;

        // overlay 在首次 open() 前为 null，首次 open 时才会创建
        if (this.overlay_canvas) {
            const dpr = this.drawing_engine?.batch_draw?._overlayDpr || 1;
            this.overlay_canvas.width = Math.ceil(screen_w * dpr);
            this.overlay_canvas.height = Math.ceil(screen_h * dpr);
            this.overlay_canvas.style.width = screen_w + 'px';
            this.overlay_canvas.style.height = screen_h + 'px';
            this.overlay_ctx.imageSmoothingEnabled = false;
        }

        // 重新居中画布
        const init_x = -(window.DRAW_CONFIG.canvasW - screen_w) / 2;
        const init_y = -(window.DRAW_CONFIG.canvasH - screen_h) / 2;
        this.bb_state.canvas_x = init_x;
        this.bb_state.canvas_y = init_y;
        this._cached_move_bound_scale = null;
        this._cached_visible_rect = null;
        this._cached_visible_rect_scale = null;
        this._cached_visible_rect_x = null;
        this._cached_visible_rect_y = null;
        this._update_move_bound();
        this._update_canvas_position();
        this._sync_bb_transform();

        if (this._wgpu_bypasses_tiles()) {
            // WebGPU 接管：GPU 画布表面按新 canvasW/canvasH 全量重绘，不再绘制瓦片
            await this._wgpu_render_all();
        } else if (this.tile_renderer) {
            const page = this.page_manager.get_current_page();
            const orig_scale = window.state.scale;
            window.state.scale = this.bb_state.scale;

            window.main_reset_context_state();
            if (page) this.tile_renderer._strokeHistoryRef = page.stroke_history;
            this.tile_renderer.mark_all();

            try {
                this.tile_renderer.rebuild_all();
            } finally {
                window.state.scale = orig_scale;
            }
        }
    }

    async destroy() {
        if (this._resize_handler) {
            window.removeEventListener('resize', this._resize_handler);
            this._resize_handler = null;
        }
        this._cached_container_rect = null;
        this._cached_main_toolbar = null;

        // 清理手势资源
        this._teardown_gesture();

        if (this.drawing_engine) {
            if (this.drawing_engine.is_drawing || this.drawing_engine.current_stroke) {
                await this.drawing_engine._submit_stroke();
            }
            this.drawing_engine.destroy();
        }
        window.__HISTORY_ISOLATED = false;
        this._last_loaded_index = -1;
        this.page_manager.destroy();

        // 先销毁渲染后端调度器（GPU 表面随调度器 destroy 一并移除，幂等），
        // 再拆除瓦片/DOM——保证回退与销毁两条路径都不会残留 GPU 表面。
        // 注意：销毁后**保留**（而非清空）调度器句柄，使 _get_render_backend() 之后
        // 仍返回同一个已销毁实例（其 init/render/sync/export 均为空路径），
        // 避免惰性重建把 GPU 表面重新拉起来。
        if (this._render_backend) {
            this._render_backend.destroy();
        }

        if (this.tile_renderer) {
            this.tile_renderer.destroy();
            this.tile_renderer = null;
        }

        if (this.bb_wrapper && this.bb_wrapper.parentNode) {
            this.bb_wrapper.parentNode.removeChild(this.bb_wrapper);
            this.bb_wrapper = null;
        }

        if (this.overlay_canvas && this.overlay_canvas.parentNode) {
            this.overlay_canvas.parentNode.removeChild(this.overlay_canvas);
        }

        this.overlay_canvas = null;
        this.overlay_ctx = null;
        this.drawing_engine = null;
        this.is_open = false;
    }
}

const blackboardManager = new BlackboardManager();
window.blackboardManager = blackboardManager;
export default blackboardManager;
