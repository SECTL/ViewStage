/**
 * ViewStage 主逻辑 —— 摄像头及展台应用核心
 * 架构: 图像层(img) + 批注层(canvas)，批注系统含笔画记录/压缩/撤销，图像处理由Rust后端并行
 * 性能: RAF批量绘制减少重绘；Blob URL替代Data URL节省内存
 */

import './modules/canvas/batch-draw.js';
import ThemeManager from './modules/theme.js';
import {
    history_execute_command,
    DrawCommand,
    ClearCommand,
    SnapshotCommand,
    CheckpointCommand,
    history_validate_undo,
    history_handle_undo,
    history_delete_all,
    history_validate_compact,
    history_fetch_undo_stack,
    history_fetch_commands_to_compact,
    history_format_compact
    // 注：MAX_HISTORY_STEPS 为死导入（仅 history.js 与测试使用），已移除
} from './modules/history.js';
import { InputSource, DragTapSource, PinchZoomSourceV2, ZoomWallDamper, TOLERANCE, PINCH_IGNORE_NEW_FINGER_AFTER_MS, PINCH_ANNOTATE_SCALE_ARM_PX } from './modules/gesture/index.js';
import { MOMENTUM_MAX_SPEED, momentum_friction_base, momentum_clamp_factor } from './modules/gesture/momentum.js';
import { CameraManager } from './modules/camera/camera.js'; // camera_format_blob_to_data_url 为死导入，已移除
import { stream_track_info, stream_resolution } from './modules/camera/camera-stream.js';
import { create_trapezoid_calibration } from './modules/camera/trapezoid-calibration.js';
import { sanitize_trapezoid_profiles, set_trapezoid_profile, get_trapezoid_profile, is_trapezoid_active } from './modules/camera/trapezoid-config.js';
import { CAMERA_USB_VID, needs_trapezoid_calibration, match_camera_model } from './modules/camera/trapezoid-params.js';
import { resetContextState } from './modules/canvas/context-state.js'; // updateContextState 包装器已死，随其移除导入
import { renderStrokesToContext, getPenEffectMode } from './modules/canvas/stroke-renderer.js';
import { create_render_backend_scheduler } from './modules/canvas/render-backend/index.js'; // 渲染后端调度（Canvas2D / WebGPU 隔离层）
import { create_preview_sink } from './modules/canvas/preview-sink.js'; // 实时预览 sink 会话状态机（P1-4 竞态收口）
import { create_webgpu_backend } from './modules/canvas/render-backend/webgpu-backend.js'; // 导出 GPU 读回注入（包一层工厂加 readbackPng）
import { createHistoryCompactor } from './modules/canvas/history-compactor.js';
import { create_compare_manager, compose_pane_photo } from './modules/compare/index.js'; // 双图对照（Compare）：模式进入/退出 + 窗格隔离 + 窗格拍照合成
import { resolve_pane_image_entry, merge_pane_strokes_record } from './modules/compare/compare-persist.js'; // 退出回存：窗格快照 → imageList 条目 / sourceDataStore 记录（纯函数）
import { create_sidebar_image_drag } from './modules/compare/compare-drag.js'; // 侧边栏图片 → 对照窗格拖拽（进入对照时惰性接线）
import { create_auto_update_controller } from './modules/update/auto-update.js';

// === 全局变量 ===
let last_canvas_transform = { x: null, y: null, scale: null };
let currentAnimationId = null;
let pending_transform = null;
let transform_raf_id = null;
let wheel_smooth_timer_id = null;
let zoom_complete_timer_id = null;   // 双指缩放结束后延迟批量更新 tile 的定时器

// ===== 渲染后端调度（Canvas2D / WebGPU 隔离层，2026-12-14 架构决策） =====
// 开关：DRAW_CONFIG.annotationBackend === 'webgpu'（settings.annotationBackend 驱动）。
// 默认 canvas2d：本区块全部为无副作用的空路径，与改造前逐字一致。
//
// 后端选择 / 初始化失败 / 运行期失败后的 sticky 整体回退，策略全部收敛在
// render-backend/index.js；本文件只负责把既有瓦片/overlay 管线经注入钩子交给它
// （旧算法零改动、原地复用），并据调度结果决定是否旁路瓦片。
let renderBackend = null;           // 渲染后端调度器（lazy 创建）

/**
 * 惰性创建/复用渲染后端调度器。
 * 注入的钩子保持旧算法所有权：瓦片表面与绘制仍由 main.js / tile-renderer 负责，
 * 调度器只做后端层的策略与调用编排，不持有任何绘制状态。
 * 导出 GPU 读回注入点（全量迁移·导出项）：调度器本身没有 readbackPng 选项，这里
 * 包一层 WebGPU 后端工厂把它加进去——readbackPng（GPU 一次性读回）优先于调度器
 * 装配的 Canvas2D 旧算法助手，读回失败自动回落且不置后端 failed（不影响渲染路径）。
 * @returns {Object} 调度器句柄
 */
function main_get_render_backend() {
    if (!renderBackend) {
        renderBackend = create_render_backend_scheduler({
            container: () => dom.canvasWrapper,
            getConfig: () => DRAW_CONFIG,
            getState: () => state,
            getStrokes: () => state.strokeHistory,
            hooks: {
                renderAllStrokes: (bounds) => main_render_tiles(bounds),
                updateTileDpr: (scale) => {
                    if (window.tileRenderer) window.tileRenderer.update_visible_tile_dpr(scale);
                },
                updateOverlayDpr: (scale) => {
                    if (window.batchDrawManager) window.batchDrawManager.update_overlay_dpr(scale);
                },
                onFallback: () => main_repair_tiles_after_fallback(),
            },
            createWebgpuBackend: (opts) => create_webgpu_backend({
                ...opts,
                readbackPng: (rbOpts) => main_readback_annotation_png(rbOpts),
            }),
        });
        // Early prewarm when webgpu backend is selected (deduped/non-blocking).
        if (DRAW_CONFIG.annotationBackend === 'webgpu') {
            void main_wgpu_prewarm();
        }
    }
    return renderBackend;
}

/**
 * 回退到 Canvas2D 后补齐被跳过的瓦片表面（由调度器的 onFallback 钩子调用）。
 * 只补表面、不绘制：绘制交由调度器随后统一委派一次，避免同一帧双绘。
 * @returns {boolean} 是否新建了瓦片表面
 */
function main_repair_tiles_after_fallback() {
    const tr = window.tileRenderer;
    if (!tr || !dom.canvasWrapper || tr.tileInfos[0]?.canvas) return false;
    tr.init_tiles(dom.canvasWrapper);
    return true;
}

/**
 * WebGPU 是否接管批注渲染（后端已决策为 webgpu）。
 * 语义对齐改造前的瓦片旁路判定：未决策 / 已整体回退均为 false → 照常创建瓦片。
 * 零副作用：不会创建后端、不会初始化 GPU。
 * @returns {boolean}
 */
function main_wgpu_bypasses_tiles() {
    return main_get_render_backend().active_backend === 'webgpu';
}

/**
 * 惰性创建并初始化渲染后端调度器（幂等、并发去重）。
 * 默认 canvas2d 路径零副作用：不创建 GPU 画布、不加载任何 wgpu 模块。
 * @returns {Promise<boolean>} true=WebGPU 接管；false=Canvas2D（默认或整体回退）
 */
async function main_wgpu_init() {
    const ok = await main_get_render_backend().init();
    if (ok) {
        // Background prewarm (deduped, non-blocking) so first stroke doesn't pay cold-start.
        void main_wgpu_prewarm();
    }
    return ok;
}

let _wgpuPrewarmPromise = null;
let _wgpuPrewarmDone = false;

function _main_wgpu_can_prewarm() {
    try {
        if (typeof navigator === 'undefined' || !navigator.gpu) return false;
        const cfg = (typeof DRAW_CONFIG !== 'undefined' && DRAW_CONFIG) ? DRAW_CONFIG : {};
        if (cfg.annotationBackend !== 'webgpu') return false;
        return true;
    } catch {
        return false;
    }
}

function _main_wgpu_schedule_idle(task) {
    try {
        if (typeof requestIdleCallback === 'function') {
            requestIdleCallback(() => { void task(); }, { timeout: 1000 });
            return;
        }
    } catch { /* fall through */ }
    setTimeout(() => { void task(); }, 0);
}

async function _main_wgpu_prewarm_now() {
    let ok = false;

    // 1) Prewarm integration/backend (device/pipelines).
    try {
        const backend = main_get_render_backend();
        if (backend && typeof backend.init === 'function') {
            await backend.init();
        }
        if (backend && typeof backend.prewarm === 'function') {
            ok = !!(await backend.prewarm()) || ok;
        } else if (backend && backend.core && typeof backend.core.prewarm === 'function') {
            ok = !!(await backend.core.prewarm()) || ok;
        }
    } catch (e) {
        console.warn('[wgpu-prewarm] backend prewarm failed:', e);
    }

    // 2) Prewarm preview stage (first-stroke preview pipelines/textures).
    try {
        const sink = main_get_preview_sink();
        if (sink && !sink.unavailable && typeof sink.prewarm === 'function') {
            ok = !!(await sink.prewarm()) || ok;
        }
    } catch (e) {
        console.warn('[wgpu-prewarm] preview stage prewarm failed:', e);
    }

    return ok;
}

/**
 * 后台预热：WebGPU 选中/激活时，提前创建 GPU 设备/管线与预览 stage。
 * - safe：不抛错
 * - deduped：并发/重复调用不会重复执行
 * - non-blocking：调度到 idle/background，立即返回（不阻塞 UI/启动流程）
 * @returns {Promise<boolean>} 是否已调度/已完成（已完成时返回 true）
 */
async function main_wgpu_prewarm() {
    try {
        if (_wgpuPrewarmDone) return true;
        if (_wgpuPrewarmPromise) return true; // already scheduled/running
        if (!_main_wgpu_can_prewarm()) return false;

        const work = (async () => {
            const ok = await _main_wgpu_prewarm_now();
            _wgpuPrewarmDone = !!ok || _wgpuPrewarmDone;
            return !!ok;
        })().catch((e) => {
            console.warn('[wgpu-prewarm] unexpected failure:', e);
            return false;
        }).finally(() => {
            _wgpuPrewarmPromise = null;
        });

        _wgpuPrewarmPromise = work;
        // Schedule actual work in background/idle; do not await it here.
        _main_wgpu_schedule_idle(async () => {
            try { await work; } catch { /* safe */ }
        });

        return true;
    } catch (e) {
        console.warn('[wgpu-prewarm] schedule failed:', e);
        return false;
    }
}

/**
 * 强制整体回退 Canvas2D（策略由调度器内部实现：销毁 WebGPU 表面、本会话不再重试）。
 * @param {string} [reason]
 * @returns {boolean} 是否首次进入回退态
 */function main_wgpu_fallback_to_canvas2d(reason) {
    return main_get_render_backend().fallback_to_canvas2d(reason);
}

/**
 * 全量渲染入口（供 main_render_all_strokes / tile 触发处调用）。
 *
 * 视图约定（哪一层负责偏移）：GPU 画布挂在带 CSS transform 的 canvasWrapper 内，
 * 平移/缩放由容器 CSS transform 独家承担（与 imageElement / 瓦片同一套），故
 * space = VIEW_SPACE_CANVAS（'canvas'，常量见 wgpu-integration.js）—— 着色器按
 * 画布坐标系输出（offset/scale 恒等），不再把 canvasX/canvasY/scale 写进 uniform，
 * 否则会与 CSS transform 叠加两次导致笔迹与图片错位。
 * 权威说明见 wgpu-integration.js 文件头「视图约定」。
 * @param {{minX:number,minY:number,maxX:number,maxY:number}} [bounds] - 局部脏矩形（透传瓦片管线）
 * @returns {Promise<boolean>} true=已由调度器渲染；false=未渲染（调用方自行走 Canvas2D）
 */
let _wgpuRenderAllInFlight = null;
let _wgpuRenderAllQueued = false;
let _wgpuRenderAllQueuedBounds = undefined; // undefined = no queued request; null = full; object = bounds

function _main_wgpu_merge_render_bounds(a, b) {
    if (a === null || b === null) return null;
    if (a == null) return b ?? null;
    if (b == null) return a ?? null;
    return {
        minX: Math.min(Number(a.minX), Number(b.minX)),
        minY: Math.min(Number(a.minY), Number(b.minY)),
        maxX: Math.max(Number(a.maxX), Number(b.maxX)),
        maxY: Math.max(Number(a.maxY), Number(b.maxY)),
    };
}

async function main_wgpu_render_all(bounds) {
    if (_wgpuRenderAllInFlight) {
        // Coalesce overlapping renders: merge bounds (null means full render).
        const nextBounds = (bounds === undefined) ? null : (bounds ?? null);
        if (_wgpuRenderAllQueued) {
            _wgpuRenderAllQueuedBounds = _main_wgpu_merge_render_bounds(_wgpuRenderAllQueuedBounds, nextBounds);
        } else {
            _wgpuRenderAllQueued = true;
            _wgpuRenderAllQueuedBounds = nextBounds;
        }
        try {
            return await _wgpuRenderAllInFlight;
        } catch {
            return false;
        }
    }

    const run = (async () => {
        let currentBounds = bounds;
        let lastResult = false;
        try {
            while (true) {
                const backend = main_get_render_backend();
                await backend.init();
                const vr = typeof main_fetch_visible_rect === 'function' ? main_fetch_visible_rect() : null;
                lastResult = await backend.render_strokes(state.strokeHistory, {
                    canvasX: state.canvasX,
                    canvasY: state.canvasY,
                    scale: state.scale,
                    bounds: currentBounds,
                    visibleRect: vr ? { x: vr.x, y: vr.y, width: vr.width, height: vr.height, padding: 0 } : undefined,
        // 视图约定：'canvas' = 画布坐标系（平移/缩放已由 canvasWrapper 的 CSS
        // transform 承担，着色器 offset/scale 必须恒等，见 wgpu-integration.js）
        space: 'canvas',
        // 不传 dpr：由 WebGPU 接入层按 calc_annotation_dpr(scale) 动态推导，
        // 与瓦片路径 update_visible_tile_dpr 同语义，并保证 sync_view 判定一致
    });

                if (!_wgpuRenderAllQueued) break;
                currentBounds = (_wgpuRenderAllQueuedBounds === null) ? undefined : _wgpuRenderAllQueuedBounds;
                _wgpuRenderAllQueued = false;
                _wgpuRenderAllQueuedBounds = undefined;
            }
        } catch (e) {
            // Drop stale queued work on failure; next caller can trigger a fresh render.
            _wgpuRenderAllQueued = false;
            _wgpuRenderAllQueuedBounds = undefined;
            throw e;
        }
        return !!lastResult;
    })();

    _wgpuRenderAllInFlight = run;
    try {
        return await run;
    } finally {
        if (_wgpuRenderAllInFlight === run) {
            _wgpuRenderAllInFlight = null;
        }
    }
}
let _wgpuDprSettleTimerId = null;
let _lastWgpuDprSyncScale = 0;
const _WGPU_DPR_SETTLE_MS = 300;

function _calc_main_annotation_dpr(scale) {
    const baseDpr = DRAW_CONFIG.baseDpr || window.devicePixelRatio || 1;
    const minDpr = DRAW_CONFIG.dprMin || 1;
    const maxDpr = (DRAW_CONFIG.wgpuDprMax != null) ? Math.min((DRAW_CONFIG.dprMax || 4), DRAW_CONFIG.wgpuDprMax) : (DRAW_CONFIG.dprMax || 4);
    const step = DRAW_CONFIG.dprStep || 0.25;
    let dpr = (Number.isFinite(scale) ? scale : 1) * baseDpr;
    dpr = Math.ceil(dpr / step) * step;
    return Math.max(minDpr, Math.min(maxDpr, dpr));
}

function _cancel_wgpu_dpr_settle() {
    if (_wgpuDprSettleTimerId !== null) {
        clearTimeout(_wgpuDprSettleTimerId);
        _wgpuDprSettleTimerId = null;
    }
}

let _lastWgpuSyncViewKey = '';

function _schedule_wgpu_dpr_sync(scale, force = false) {
    _cancel_wgpu_dpr_settle();
    const run = () => {
        _wgpuDprSettleTimerId = null;
        if (state.isZooming && !force) return;
        const dpr = _calc_main_annotation_dpr(scale);
        const w = Math.max(1, Number(DRAW_CONFIG.canvasW) || 1);
        const h = Math.max(1, Number(DRAW_CONFIG.canvasH) || 1);
        const surface = main_get_render_backend().stats && main_get_render_backend().stats.surface;
        const same = surface && surface.w === w && surface.h === h && surface.dpr === dpr;
        const viewKey = w + 'x' + h + '@' + dpr + ':' + scale + ':' + state.canvasX + ':' + state.canvasY;
        // Avoid redundant sync/render when DPR/size and view are unchanged.
        if (same && viewKey === _lastWgpuSyncViewKey) return;
        _lastWgpuDprSyncScale = scale;
        _lastWgpuSyncViewKey = viewKey;
        const vr = typeof main_fetch_visible_rect === 'function' ? main_fetch_visible_rect() : null;
        main_get_render_backend().sync_view({
            canvasX: state.canvasX,
            canvasY: state.canvasY,
            scale: scale,
            visibleRect: vr ? { x: vr.x, y: vr.y, width: vr.width, height: vr.height, padding: 0 } : undefined,
            space: 'canvas',
        });
    };

    if (force) {
        run();
        return true;
    }

    const prevScale = _lastWgpuDprSyncScale || 0;
    const hysteresis = Math.max(0.15, (DRAW_CONFIG.dprStep || 0.25) / Math.max(0.5, DRAW_CONFIG.baseDpr || window.devicePixelRatio || 1));
    // If DPR/size and view are unchanged, skip scheduling redundant settle work.
    const dpr = _calc_main_annotation_dpr(scale);
    const w = Math.max(1, Number(DRAW_CONFIG.canvasW) || 1);
    const h = Math.max(1, Number(DRAW_CONFIG.canvasH) || 1);
    const surface = main_get_render_backend().stats && main_get_render_backend().stats.surface;
    const same = surface && surface.w === w && surface.h === h && surface.dpr === dpr;
    const viewKey = w + 'x' + h + '@' + dpr + ':' + scale + ':' + state.canvasX + ':' + state.canvasY;
    if (same && viewKey === _lastWgpuSyncViewKey) return true;
    _wgpuDprSettleTimerId = setTimeout(run, _WGPU_DPR_SETTLE_MS);
    if (prevScale > 0 && Math.abs(scale - prevScale) < hysteresis) return true;
    return true;
}

/**
 * 缩放/平移收尾时同步批注层视图。
 * 语义与 update_visible_tile_dpr(scale) 对齐：仅当推导出的 DPR/尺寸变化才
 * 触发全量重绘，未变化时零开销（平移由 canvasWrapper 的 CSS transform 整体
 * 搬动表面，笔迹与 imageElement/瓦片始終对齐；缩放才改 DPR → 重绘提清晰度）。
 * Canvas2D 路径（开关关闭 / 已整体回退）为空路径。
 *
 * 视图约定：space = VIEW_SPACE_CANVAS（'canvas'）—— GPU 画布在 CSS transform
 * 容器内，偏移由 CSS transform 独家承担，详见 wgpu-integration.js 文件头
 * 「视图约定」与 main_wgpu_render_all 的同名注释。
 * @returns {boolean} 是否由 WebGPU 后端处理
 */
function main_wgpu_sync_view() {
    if (!main_wgpu_bypasses_tiles()) return false;
    const vr = typeof main_fetch_visible_rect === 'function' ? main_fetch_visible_rect() : null;
    const view = {
        canvasX: state.canvasX,
        canvasY: state.canvasY,
        scale: state.scale,
        visibleRect: vr ? { x: vr.x, y: vr.y, width: vr.width, height: vr.height, padding: 0 } : undefined,
        space: 'canvas',
    };
    if (state.isZooming) {
        _schedule_wgpu_dpr_sync(view.scale, false);
        return true;
    }
    return _schedule_wgpu_dpr_sync(view.scale, true);
}

/**
 * 缩放/平移进行中即时补齐 WebGPU 可见瓦片。
 * CSS transform 变小会让原先视口外的瓦片进入视野；若等收尾 300ms 再建，
 * 新露出区域会先空白一帧再突然出现。这里在写 transform 前同步触发
 * sync_view({ deferDpr: true })：只补建新进入视口的瓦片、把已有瓦片的
 * presentRect 按 64px 量化放宽到新可见交集（离屏驻留表面已含整块笔画，
 * 零重绘），已有瓦片沿用旧 DPR；内部按 need 去重，稳态零开销。
 */
function main_wgpu_expand_visible() {
    if (!main_wgpu_bypasses_tiles()) return false;
    const backend = main_get_render_backend();
    if (!backend || typeof backend.sync_view !== 'function') return false;
    const vr = typeof main_fetch_visible_rect === 'function' ? main_fetch_visible_rect() : null;
    return backend.sync_view({
        canvasX: state.canvasX,
        canvasY: state.canvasY,
        scale: state.scale,
        visibleRect: vr ? { x: vr.x, y: vr.y, width: vr.width, height: vr.height, padding: 0 } : undefined,
        space: 'canvas',
    }, { deferDpr: true });
}

// ===== 实时预览接管（Live preview → WGPU 表面，2026-12-14 overlay 迁移） =====
// WebGPU 接管批注层时，「进行中的一笔」不再画 Canvas2D overlay，而是由
// wgpu-annotation-layer 的预览 stage 在自建 GPU 表面上增量绘制（历史笔迹 +
// 预览笔同帧合成，擦除预览对历史副本生效）；提交（up）后预览表面即毁，该笔
// 转入历史由既有主路径全量渲染——预览像素与提交像素从不在同一表面相遇，
// 结构上不双绘。
// Canvas2D 路径（开关关闭 / 已整体回退）：不安装 sink，batch-draw 的 overlay
// 行为与改造前逐字一致。
// stage 工厂按需动态 import：Canvas2D 路径因此零 wgpu 模块加载（与调度器同策略）。
let renderPreviewSink = null;   // 实时预览桥（跨笔画复用；stage 表面按笔画重建）

/**
 * 预览提交合并上限（K 点/批）。
 * 测绘（tests/canvas/batch-draw/bench-live-preview.mjs，120 点/笔、每点一 flush）：
 * 笔效 off 时每笔 7.2ms 里 93% 耗在异步 sink 提交；把 K 个增量段攒成一条 stroke
 * 一次提交后 K=3 达 -57%（K=4 分摊收益饱和反升）。代价 = 预览最多晚 K-1=2 个
 * 输入事件（约 30ms@60Hz 输入采样）；batch-draw 侧另有 10ms 时间闸门兜底，
 * 稀疏输入时不等 K，延迟不被放大。
 */
const PREVIEW_SINK_BATCH = 3;

/**
 * WebGPU 是否应接管实时预览。
 * 已决策 webgpu → 接管；已决策 canvas2d / 已整体回退 → 不接管；
 * 未决策（首笔）→ 按首选后端乐观接管（预览 surface 自建、与调度器决策解耦：
 * 提交时若调度器整体回退，仍由瓦片钩子正确补绘，不丢不重）。
 * 零副作用：不创建后端、不触达 GPU。
 * @returns {boolean}
 */
function main_wgpu_preview_takes_over() {
    const backend = main_get_render_backend();
    if (backend.destroyed) return false;
    if (backend.initialized) return backend.active_backend === 'webgpu';
    // preferred_backend 是单一事实源的只读 getter（render-backend/index.js），
    // 不可直接赋值。基于实际模块动态判断（mock 下也可靠），做首笔初始化决策。
    return backend.preferred_backend === 'webgpu';
}

/**
 * 惰性创建实时预览桥（同步对象；WGPU stage 与其工厂在 begin() 内动态加载）。
 * sink 协议面向 batch-draw：submit_segments(items) / end(tail)。
 * @returns {Object} 预览桥
 */
function main_get_preview_sink() {
    if (!renderPreviewSink) {
        let _previewStage = null;
        let _previewStagePromise = null;
        const _load_preview_stage = async () => {
            if (_previewStage) return _previewStage;
            if (_previewStagePromise) return _previewStagePromise;
            _previewStagePromise = (async () => {
                const mod = await import('./modules/canvas/wgpu/wgpu-annotation-layer.js');
                const stage = mod.create_preview_stage({
                    container: () => dom.canvasWrapper,
                    getConfig: () => DRAW_CONFIG,
                    getState: () => state,
                    getStrokes: () => state.strokeHistory,
                    // 视图约定：'canvas' = 预览画布与主批注画布一样挂在带 CSS
                    // transform 的 canvasWrapper 内，平移/缩放由容器 CSS
                    // transform 独家承担，着色器按画布坐标系输出（scale 恒等、
                    // offset = -表面原点）——否则叠加两次，预览笔与历史
                    // 笔迹/图片错位。常量见 wgpu-annotation-layer.js
                    space: 'canvas',
                    // 预览表面只覆盖可见画布区域（视口子矩形）：物理像素 ≈ 屏幕
                    // 物理像素，高缩放下不再被整幅画布 × 高 DPR 的预算压糊
                    getViewportRect: () => main_fetch_visible_rect(),
                    hooks: { onInactive: (reason) => renderPreviewSink?._deactivate(reason) },
                    // Reuse tile-integration WebGPU device/pipelines to avoid a second WGPU stack (cold start + memory).
                    getSharedGpuResources: () => {
                        try {
                            const backend = main_get_render_backend();
                            const wgpu = backend && backend.backends && backend.backends.webgpu;
                            const fn = (wgpu && typeof wgpu.get_shared_gpu_resources === 'function')
                                ? wgpu.get_shared_gpu_resources.bind(wgpu)
                                : (wgpu && wgpu.core && typeof wgpu.core.get_shared_gpu_resources === 'function'
                                    ? wgpu.core.get_shared_gpu_resources.bind(wgpu.core)
                                    : null);
                            if (fn) return fn();
                        } catch (_) { /* noop */ }
                        return null;
                    },
                });
                _previewStage = stage;
                return stage;
            })().finally(() => { _previewStagePromise = null; });
            return _previewStagePromise;
        };

        renderPreviewSink = create_preview_sink({
            batching: PREVIEW_SINK_BATCH,
            get_strokes: () => state.strokeHistory,
            get_batch_manager: () => window.batchDrawManager,
            // stage 工厂按需动态 import：Canvas2D 路径零 wgpu 模块加载（与调度器同策略）。
            // 会话状态机（begin/end 不交错、失败回放）在 preview-sink.js 内实现并单测。
            load_stage: _load_preview_stage,
        });
        // Expose stage for cross-surface WebGPU device sharing (no behavior change).
        renderPreviewSink.get_stage = () => _previewStage;
        // Prewarm the same stage instance the sink will use (no throw, deduped by caller).
        renderPreviewSink.prewarm = async () => {
            try {
                if (renderPreviewSink.unavailable) return false;
                const stage = await _load_preview_stage();
                if (!stage || typeof stage.prewarm !== 'function') return false;
                return !!(await stage.prewarm());
            } catch (e) {
                console.warn('[wgpu-prewarm] preview stage prewarm failed:', e);
                return false;
            }
        };
    }
    return renderPreviewSink;
}

/** 安装/卸载实时预览接管（每条笔画开始时调用；WebGPU 接管 → sink，否则 overlay 原路径） */
function main_install_preview_sink() {
    const bdm = window.batchDrawManager;
    if (!bdm) return;
    const sink = main_get_preview_sink();
    // stage 已 sticky 不可用（本会话早前失败）：不再安装，剩余笔画走 Canvas2D overlay
    // （overlay 只承载当前一笔，提交后清空——不会与 GPU 画布上的历史双绘）
    if (main_wgpu_preview_takes_over() && !sink.unavailable) {
        // Early prewarm when webgpu backend is selected (deduped/non-blocking).
        void main_wgpu_prewarm();
        bdm.set_preview_sink(sink);
        sink.begin();
    } else {
        bdm.set_preview_sink(null);
    }
}


/** 标记缩放进行中，重置延迟批量更新定时器（缩放期间跳过 tile/overlay 逐帧更新） */
function main_set_zooming() {
    if (!state.isZooming) {
        state.isZooming = true;
        // 缩放开始，隐藏 overlay 释放 GPU 合成层
        if (window.batchDrawManager) window.batchDrawManager.hide_overlay();
    }
    if (zoom_complete_timer_id !== null) clearTimeout(zoom_complete_timer_id);
    zoom_complete_timer_id = setTimeout(() => {
        zoom_complete_timer_id = null;
        state.isZooming = false;
        // 缩放结束，恢复 overlay
        if (window.batchDrawManager) window.batchDrawManager.show_overlay();
        // 延迟 tile 重建到浏览器空闲时，避免最后一帧 jank
        const doTileUpdate = () => {
            if (window.tileRenderer) {
                window.tileRenderer.update_visible_tile_dpr(state.scale, false, true);
            }
            if (window.batchDrawManager) {
                window.batchDrawManager.update_overlay_dpr(state.scale);
            }
            // WebGPU 接管批注层时同步视图（DPR 变化才重绘，未变化零开销）
            main_wgpu_sync_view();
        };
        if (window.requestIdleCallback) {
            window.requestIdleCallback(doTileUpdate, { timeout: 500 });
        } else {
            doTileUpdate();
        }
    }, 300);
}

/** 取消缩放延迟更新（缩放结束时立即更新） */
function main_cancel_zoom_debounce() {
    if (zoom_complete_timer_id !== null) {
        clearTimeout(zoom_complete_timer_id);
        zoom_complete_timer_id = null;
    }
    state.isZooming = false;
    // 立即恢复 overlay
    if (window.batchDrawManager) window.batchDrawManager.show_overlay();
    // 缩放收尾同步批注层视图：取消路径不再走 300ms 延迟分支（doTileUpdate 内含
    // sync_view），此处补齐，防 WebGPU 接管时 DPR 滞留（仅 DPR 变化才重绘，零开销）
    main_wgpu_sync_view();
}

/** 取消缓动动画，移除 CSS transition，防止与新手势冲突 */
function main_cancel_smooth_transform() {
    if (currentAnimationId !== null) {
        clearTimeout(currentAnimationId);
        currentAnimationId = null;
    }
    dom.canvasWrapper.classList.remove('smooth-transform');
    dom.canvasWrapper.style.transitionDuration = '';
    main_cancel_momentum();
}

/** 取消等待中的 transform rAF，防止缩放结束后旧值覆盖新位置 */
function main_cancel_pending_transform() {
    if (transform_raf_id !== null) {
        cancelAnimationFrame(transform_raf_id);
        transform_raf_id = null;
    }
    pending_transform = null;
}

function main_update_transform_schedule(x, y, scale) {
    if (!pending_transform) {
        pending_transform = { x: 0, y: 0, scale: 1 };
    }
    pending_transform.x = x;
    pending_transform.y = y;
    pending_transform.scale = scale;
    
    if (transform_raf_id === null) {
        transform_raf_id = requestAnimationFrame(() => {
            if (pending_transform) {
                const pt = pending_transform;
                // 新进入视口的 GPU 瓦片在 transform 生效前补齐，避免闪空白
                main_wgpu_expand_visible();
                dom.canvasWrapper.style.transform = `translate3d(${pt.x}px, ${pt.y}px, 0) scale(${pt.scale})`;
                last_canvas_transform.x = pt.x;
                last_canvas_transform.y = pt.y;
                last_canvas_transform.scale = pt.scale;
                // 缩放进行中时跳过 tile/overlay 更新，由缩放结束定时器统一处理
                if (!state.isZooming) {
                    if (window.tileRenderer) {
                        window.tileRenderer.cancel_idle_shrink();
                        window.tileRenderer.update_visible_tile_dpr(pt.scale);
                    }
                    if (window.batchDrawManager) {
                        window.batchDrawManager.update_overlay_dpr(pt.scale);
                    }
                }
            }
            transform_raf_id = null;
        });
    }
}

// ===== 惯性系统（1:1 移植自 ViewPDF motion.js）=====

/** 取消惯性动画 */
function main_cancel_momentum() {
    if (state._momentumRaf !== null) {
        cancelAnimationFrame(state._momentumRaf);
        state._momentumRaf = null;
    }
}

const MOMENTUM_STOP_THRESHOLD = 0.5; // 速度低于此值停止

function main_start_momentum(mode = 'xy') {
    if (window.DRAW_CONFIG && !window.DRAW_CONFIG.momentumEnabled) return false;
    // 双指手势默认不触发惯性；仅「批注模式 + 用户显式开启
    // pinchMomentumEnabled」时例外。移动模式在 onPinchCompleted 里
    // 结束双指标记后按两指平均速度滑行（纯缩放平均速度为 0，不甩）。
    if (state._multiTouchActive) {
        const pinchOk = state.drawMode !== 'move' &&
            window.DRAW_CONFIG?.pinchMomentumEnabled === true;
        if (!pinchOk) return false;
    }
    // 手指松开前已停顿（>120ms 无位移）：旧速度不再代表手势意图，不触发惯性
    if (state._lastMoveTime !== null && performance.now() - state._lastMoveTime > 120) {
        state._gestureVx = 0;
        state._gestureVy = 0;
        main_cancel_smooth_transform();
        return false;
    }
    main_cancel_momentum();
    if (state._momentumRaf !== null) return false;
    // 矢量钳制：等比缩放保持方向，只压速度（依据见 MOMENTUM_MAX_SPEED）
    const k = momentum_clamp_factor(state._gestureVx, state._gestureVy, MOMENTUM_MAX_SPEED);
    state._gestureVx *= k;
    state._gestureVy *= k;
    state._momentumLastTs = null;   // 首帧用参考帧长
    main_cancel_smooth_transform();
    state._momentumRaf = requestAnimationFrame(() => main_momentum_tick(mode));
    return true;
}

function main_momentum_tick(mode) {
    const now = performance.now();
    const dt = state._momentumLastTs === null
        ? 16.7
        : Math.min(64, Math.max(1, now - state._momentumLastTs));
    state._momentumLastTs = now;

    // 指数衰减、帧率无关：每 16.7ms 保留 base（由 momentumLevel 选档）
    const base = momentum_friction_base(window.DRAW_CONFIG?.momentumLevel);
    const friction = Math.pow(base, dt / 16.7);
    let vx = state._gestureVx * friction;
    let vy = state._gestureVy * friction;
    // 每帧再钳一次：边界反弹、重复启动或外部直接写速度都可能把速度叠加放大
    const k = momentum_clamp_factor(vx, vy, MOMENTUM_MAX_SPEED);
    vx *= k;
    vy *= k;
    state._gestureVx = vx;
    state._gestureVy = vy;

    // 位移同样按 dt 缩放（速度单位是「每 16.7ms 的像素」）
    const step = dt / 16.7;
    const prevX = state.canvasX;
    const prevY = state.canvasY;
    state.canvasX += vx * step;
    state.canvasY += vy * step;

    main_update_move_bound();
    main_update_canvas_position();

    // 边界碰撞处理：速度归零（防止贴边滑行）
    if (state.canvasX === prevX && vx !== 0) {
        state._gestureVx = 0;
        vx = 0;
    }
    if (state.canvasY === prevY && vy !== 0) {
        state._gestureVy = 0;
        vy = 0;
    }

    main_update_canvas_transform();
    // 惯性收尾同步批注层视图（pinch→惯性→停止后 DPR 滞留修复）：sync_view 内部
    // 按 DPR/尺寸去重，平移期间 scale 不变 → 近零开销
    main_wgpu_sync_view();

    if (Math.abs(vx) > MOMENTUM_STOP_THRESHOLD || Math.abs(vy) > MOMENTUM_STOP_THRESHOLD) {
        state._momentumRaf = requestAnimationFrame(() => main_momentum_tick(mode));
    } else {
        state._momentumRaf = null;
        main_update_canvas_transform_smooth(state.canvasX, state.canvasY, state.scale, 150);
    }
}

/** 单指速度采样：事件频率归一化 + EMA（1:1 ViewPDF _dr_update_gesture_velocity） */
function main_update_gesture_velocity() {
    const now = performance.now();
    const dt = now - state._lastMoveTime;
    state._lastMoveTime = now;
    const dx = state.canvasX - state._lastCanvasX;
    const dy = state.canvasY - state._lastCanvasY;
    state._lastCanvasX = state.canvasX;
    state._lastCanvasY = state.canvasY;
    // 停顿 >200ms（拖住不动再继续）：旧速度作废，从零重新估计
    if (!(dt > 0) || dt > 200) {
        state._gestureVx = 0;
        state._gestureVy = 0;
        return;
    }
    // 事件频率归一化：折算成「每 16.7ms 的位移」，鼠标/触屏/手写笔事件率不同但手感一致
    const k = 16.7 / dt;
    const alpha = 0.5;
    state._gestureVx = state._gestureVx * (1 - alpha) + dx * k * alpha;
    state._gestureVy = state._gestureVy * (1 - alpha) + dy * k * alpha;
}

/**
 * 双指惯性速度：两根手指分别取样、各自平滑，再取平均。
 *
 * 不用画布位置：缩放时画布会因锚点变化而移动，纯缩放松手后也会被甩出去。
 * 分别取样保留了每根手指自己的速度：两指同向平移时平均就是平移速度；
 * 两指反向张开时互相抵消；一指静止时平均值恰好是中点速度。
 */
function main_update_pinch_velocity(f0, f1) {
    const now = performance.now();
    const dt = now - state._lastMoveTime;
    state._lastMoveTime = now;

    const last0 = state._pinchLast0 || (state._pinchLast0 = { x: f0.x, y: f0.y });
    const last1 = state._pinchLast1 || (state._pinchLast1 = { x: f1.x, y: f1.y });
    const dx0 = f0.x - last0.x, dy0 = f0.y - last0.y;
    const dx1 = f1.x - last1.x, dy1 = f1.y - last1.y;
    last0.x = f0.x; last0.y = f0.y;
    last1.x = f1.x; last1.y = f1.y;

    // 停顿 >200ms（拖住不动再继续）：旧速度作废，从零重新估计
    if (!(dt > 0) || dt > 200) {
        state._pinchV0x = 0; state._pinchV0y = 0;
        state._pinchV1x = 0; state._pinchV1y = 0;
        state._gestureVx = 0;
        state._gestureVy = 0;
        return;
    }

    // 与单指同一套归一化：折算成「每 16.7ms 的位移」再做指数平滑
    const k = 16.7 / dt;
    const alpha = 0.5;
    state._pinchV0x = state._pinchV0x * (1 - alpha) + dx0 * k * alpha;
    state._pinchV0y = state._pinchV0y * (1 - alpha) + dy0 * k * alpha;
    state._pinchV1x = state._pinchV1x * (1 - alpha) + dx1 * k * alpha;
    state._pinchV1y = state._pinchV1y * (1 - alpha) + dy1 * k * alpha;

    // 两指速度取平均作为惯性速度
    state._gestureVx = (state._pinchV0x + state._pinchV1x) / 2;
    state._gestureVy = (state._pinchV0y + state._pinchV1y) / 2;
}

// === 全局配置 ===

const DRAW_CONFIG = {
    penColor: null,
    penWidth: 5,
    penSizePresets: [2, 5, 10, 15, 21],
    eraserSize: 15,
    eraserSizePresets: [5, 15, 25, 38, 50],
    palmEraserEnabled: false,
    palmEraserSize: 60,
    momentumEnabled: true,
    pinchMomentumEnabled: false,
    momentumLevel: 'normal',
    annotationBackend: 'webgpu',  // 批注渲染后端：webgpu（默认） | canvas2d（一键回退）；无键/旧值由解析层归一为 webgpu，Canvas2D 算法全量保留作回退
    minScale: 0.5,
    maxScale: 3,
    maxScaleImage: 4,
    canvasW: 1000,
    canvasH: 600,
    screenW: 0,
    screenH: 0,
    dprLimit: 2,
    dpr: 1,
    dprMin: 1,
    dprMax: 4,
    dprStep: 0.25,
    imageSmoothingQuality: 'high',
    baseDpr: window.devicePixelRatio || 1,
    canvasBgColor: ThemeManager.theme_fetch_canvas_bg_color(),
    penColors: [
        '#ef4444', '#f97316', '#eab308', '#22c55e', '#06b6d4',
        '#3b82f6', '#6366f1', '#a855f7', '#ec4899', '#f43f5e',
        '#14b8a6', '#64748b', '#1e293b', '#000000', '#ffffff'
    ],
    penSmoothness: 0.8,
    penEffectMode: 'limited',
    // 真实笔感：独立宽度模型（压力 0.6–1.4 + 速度 + 首尾包络），
    // 开启时接管 penEffectMode，旧链路保持不变。
    penRealFeelEnabled: false,
    penMinWidthRatio: 0.4,
    gestureFrameDelta: 60
};

// 选中第一号颜色作为默认笔色
if (DRAW_CONFIG.penColor === null && DRAW_CONFIG.penColors.length > 0) {
    DRAW_CONFIG.penColor = DRAW_CONFIG.penColors[0];
}

// 将配置暴露到全局，供 batch-draw.js 使用
window.DRAW_CONFIG = DRAW_CONFIG;

// 应用 DPR 限制（0=自动无限制）
function main_calc_capped_dpr(rawDpr, limit) {
    return limit > 0 ? Math.min(rawDpr, limit) : rawDpr;
}
window.main_calc_capped_dpr = main_calc_capped_dpr;

function main_fetch_safe_scale() {
    return Math.max(0.001, state.scale || 1);
}
// 注：window.main_fetch_safe_scale 导出无外部消费者（调用方均为模块内），已移除

// === 钢笔笔锋效果管理器 ===
// 使用曲面细分算法，根据速度和压感动态调整线宽
// 效果分级: full(完整) | limited(限制) | off(关闭)

class RealPenManager {
    constructor() {
        this.tessellator = null;
        this.cached_tessellated = new WeakMap();
    }

    init_tessellator() {
        if (!this.tessellator && window.penTessellator) {
            this.tessellator = window.penTessellator;
        }
    }

    // 注：原 reset() / update_position() 无任何调用方（后者为 return 0 占位桩），已移除

    build_tessellated_stroke(stroke, mode = null) {
        this.init_tessellator();
        if (!this.tessellator) return null;
        
        const effect_mode = mode || DRAW_CONFIG.penEffectMode || 'off';
        if (effect_mode === 'off') return null;
        
        if (this.cached_tessellated.has(stroke)) {
            return this.cached_tessellated.get(stroke);
        }
        
        const points = stroke.points;
        const base_width = stroke.lineWidth || DRAW_CONFIG.penWidth;
        const color = stroke.color || DRAW_CONFIG.penColor;
        const storedWidths = stroke.storedWidths;
        
        if (!points || points.length < 1) return null;

        // 有存储宽度时：直接构建 segments，绕过 tessellator 的速度重算
        // 存储宽度来自 batch-draw 的实时计算（含真实指针时序），确保与预览完全一致
        if (storedWidths && storedWidths.length === points.length) {
            const raw = [{ x: points[0].fromX, y: points[0].fromY }];
            for (let i = 0; i < points.length; i++) {
                raw.push({ x: points[i].toX, y: points[i].toY });
            }
            if (raw.length < 2) return null;

            const segments = [];
            for (let i = 0; i < storedWidths.length; i++) {
                segments.push({
                    x1: raw[i].x, y1: raw[i].y,
                    x2: raw[i + 1].x, y2: raw[i + 1].y,
                    line_width: storedWidths[i]
                });
            }

            const result = { segments, color };
            if (result) {
                this.cached_tessellated.set(stroke, result);
            }
            return result;
        }

        // 无存储宽度：走标准 tessellator 速度重算路径
        const raw = [{ x: points[0].fromX, y: points[0].fromY }];
        for (let i = 0; i < points.length; i++) {
            raw.push({ x: points[i].toX, y: points[i].toY });
        }
        if (raw.length < 2) return null;

        const filtered = [raw[0]];
        for (let i = 1; i < raw.length; i++) {
            const prev = filtered[filtered.length - 1];
            const curr = raw[i];
            const dx = curr.x - prev.x;
            const dy = curr.y - prev.y;
            if (dx * dx + dy * dy >= 1) {
                filtered.push(curr);
            }
        }
        if (filtered.length < 2) return null;

        const input_points = filtered;
        if (input_points.length < 2) return null;

        // limited 模式回退：使用常量宽度，不经过速度重算
        if (effect_mode === 'limited') {
            const segments = [];
            for (let i = 0; i < input_points.length - 1; i++) {
                segments.push({
                    x1: input_points[i].x, y1: input_points[i].y,
                    x2: input_points[i + 1].x, y2: input_points[i + 1].y,
                    line_width: base_width
                });
            }
            if (segments.length > 0) {
                const result = { segments, color };
                this.cached_tessellated.set(stroke, result);
                return result;
            }
            return null;
        }

        const stroke_data = [];
        for (let i = 0; i < input_points.length; i++) {
            if (i === 0) {
                stroke_data.push({ fromX: input_points[i].x, fromY: input_points[i].y, toX: input_points[i].x, toY: input_points[i].y });
            } else {
                const prev = input_points[i - 1];
                stroke_data.push({ fromX: prev.x, fromY: prev.y, toX: input_points[i].x, toY: input_points[i].y });
            }
        }

        const result = this.tessellator.tessellator_build_stroke_from_stroke_data(
            { points: stroke_data, lineWidth: base_width, color },
            { noStartTaper: stroke.noStartTaper }
        );
        
        if (result) {
            this.cached_tessellated.set(stroke, result);
        }
        return result;
    }

    render_tessellated_stroke(ctx, tessellated_stroke, scaleRatio = 1) {
        this.init_tessellator();
        if (!this.tessellator || !tessellated_stroke) return false;
        
        this.tessellator.tessellator_render_stroke(ctx, tessellated_stroke, scaleRatio);
        return true;
    }
    
    invalidate_cache() {
        this.cached_tessellated = new WeakMap();
    }
}

const realPenManager = new RealPenManager();
// 暴露给设置面板，使笔迹效果模式切换后能失效曲面细分缓存（settings.js 依赖此引用）
window.realPenManager = realPenManager;

function main_stroke_clone(strokes, deep = false) {
    if (!strokes || strokes.length === 0) return [];
    if (deep) {
        return strokes.map(stroke => ({
            type: stroke.type,
            points: stroke.points ? stroke.points.map(p => ({ ...p })) : [],
            color: stroke.color,
            lineWidth: stroke.lineWidth,
            eraserSize: stroke.eraserSize,
            eraserSizeRaw: stroke.eraserSizeRaw,
            scale: stroke.scale,
            bounds: stroke.bounds ? { ...stroke.bounds } : undefined,
            variableWidths: stroke.variableWidths ? [...stroke.variableWidths] : null,
            storedWidths: stroke.storedWidths ? [...stroke.storedWidths] : undefined,
            noStartTaper: stroke.noStartTaper,
            savedStrokeHistory: stroke.savedStrokeHistory ? main_stroke_clone(stroke.savedStrokeHistory, true) : undefined,
            savedBaseImageURL: stroke.savedBaseImageURL
        }));
    }
    return strokes.map(stroke => ({
        type: stroke.type,
        points: stroke.points,
        color: stroke.color,
        lineWidth: stroke.lineWidth,
        eraserSize: stroke.eraserSize,
        eraserSizeRaw: stroke.eraserSizeRaw,
        scale: stroke.scale,
        bounds: stroke.bounds,
        variableWidths: stroke.variableWidths,
        storedWidths: stroke.storedWidths,
        noStartTaper: stroke.noStartTaper,
        savedStrokeHistory: stroke.savedStrokeHistory,
        savedBaseImageURL: stroke.savedBaseImageURL
    }));
}

function main_main_stroke_clone_deep(strokes) {
    return main_stroke_clone(strokes, true);
}

// StrokeQuadTree —— 四叉树空间索引，用于快速查找与脏区域相交的笔画
class StrokeQuadTree {
    constructor(boundary, capacity = 8, maxDepth = 6, depth = 0) {
        this.boundary = boundary;
        this.capacity = capacity;
        this.maxDepth = maxDepth;
        this.depth = depth;
        this.strokes = [];
        this.children = null;
    }
    
    insert(stroke) {
        if (!stroke.bounds) return false;
        
        if (!this.intersects(stroke.bounds)) return false;
        
        if (this.children) {
            return this.insert_to_children(stroke);
        }
        
        this.strokes.push(stroke);
        
        if (this.strokes.length > this.capacity && this.depth < this.maxDepth) {
            this.subdivide();
        }
        
        return true;
    }
    
    insert_to_children(stroke) {
        let inserted = false;
        for (const child of this.children) {
            if (child.insert(stroke)) {
                inserted = true;
            }
        }
        return inserted;
    }
    
    subdivide() {
        const { x, y, width, height } = this.boundary;
        const hw = width / 2;
        const hh = height / 2;
        
        this.children = [
            new StrokeQuadTree({ x, y, width: hw, height: hh }, this.capacity, this.maxDepth, this.depth + 1),
            new StrokeQuadTree({ x: x + hw, y, width: hw, height: hh }, this.capacity, this.maxDepth, this.depth + 1),
            new StrokeQuadTree({ x, y: y + hh, width: hw, height: hh }, this.capacity, this.maxDepth, this.depth + 1),
            new StrokeQuadTree({ x: x + hw, y: y + hh, width: hw, height: hh }, this.capacity, this.maxDepth, this.depth + 1)
        ];
        
        for (const stroke of this.strokes) {
            this.insert_to_children(stroke);
        }
        this.strokes = [];
    }
    
    query(range, found = new Set()) {
        if (!this.intersects(range)) return found;
        
        for (const stroke of this.strokes) {
            if (this.stroke_intersects(stroke, range)) {
                found.add(stroke);
            }
        }
        
        if (this.children) {
            for (const child of this.children) {
                child.query(range, found);
            }
        }
        
        return found;
    }
    
    intersects(bounds) {
        const padding = 5;
        const bMinX = bounds.minX != null ? bounds.minX : bounds.x;
        const bMaxX = bounds.maxX != null ? bounds.maxX : bounds.x + bounds.width;
        const bMinY = bounds.minY != null ? bounds.minY : bounds.y;
        const bMaxY = bounds.maxY != null ? bounds.maxY : bounds.y + bounds.height;
        return !(bMaxX + padding < this.boundary.x ||
                 bMinX - padding > this.boundary.x + this.boundary.width ||
                 bMaxY + padding < this.boundary.y ||
                 bMinY - padding > this.boundary.y + this.boundary.height);
    }
    
    stroke_intersects(stroke, range) {
        if (!stroke.bounds) return true;
        const padding = Math.max(stroke.lineWidth || 5, stroke.eraserSize || 5);
        return !(stroke.bounds.maxX + padding < range.x ||
                 stroke.bounds.minX - padding > range.x + range.width ||
                 stroke.bounds.maxY + padding < range.y ||
                 stroke.bounds.minY - padding > range.y + range.height);
    }
    
    clear() {
        this.strokes = [];
        this.children = null;
    }
    
    build(strokes) {
        this.clear();
        for (const stroke of strokes) {
            this.insert(stroke);
        }
    }
}

// 注：原模块级 strokeQuadTree 绑定为死代码（实际四叉树由 tile-renderer 实例持有），已移除

// === 全局状态 ===

let state = {
    drawMode: 'move',
    isDrawing: false,
    // 当前笔画所属指针 ID：多点触控下只允许该指针续写/收笔，
    // 避免第二根手指或手掌落地时把坐标混入同一笔（#15）
    strokePointerId: null,
    isDragging: false,
    isScaling: false,
    isZooming: false,         // 双指缩放进行中，用于延迟 tile/overlay 更新
    canvasX: 0,
    canvasY: 0,
    scale: 1,
    lastX: 0,
    lastY: 0,
    cameraViewState: {
        scale: 1,
        canvasX: 0,
        canvasY: 0,
        strokeHistory: [],
        baseImageURL: null
    },
    startDragX: 0,
    startDragY: 0,
    _pinchResidualDrag: false,
    _pinchResidualDragFingerId: null,
    startScale: 1,
    startDistanceSq: 0,
    startScaleX: 0,
    startScaleY: 0,
    startCanvasX: 0,
    startCanvasY: 0,
    startFinger0CX: 0,
    startFinger0CY: 0,

    // 惯性（动量）系统
    _gestureVx: 0,
    _gestureVy: 0,
    _lastCanvasX: 0,
    _lastCanvasY: 0,
    _multiTouchActive: false,
    _lastMoveTime: null,
    _momentumLastTs: null,
    _momentumRaf: null,
    _pinchLast0: null,
    _pinchLast1: null,
    _pinchV0x: 0,
    _pinchV0y: 0,
    _pinchV1x: 0,
    _pinchV1y: 0,

    // 缩放边界阻尼器（pinch 开始时创建/重置，见 ZoomWallDamper）
    _zoomDamper: null,

    strokeHistory: [],
    baseImageURL: null,
    baseImageObj: null,
    baseImageLoadId: 0,
    currentStroke: null,
    moveBound: {
        minX: 0, maxX: 0,
        minY: 0, maxY: 0
    },
    cameraStream: null,
    isCameraOpen: false,
    isCameraReady: false,
    cameraAvailable: true,
    isMirrored: false,
    cameraRotation: 0,
    camera_brightness: 10,
    camera_contrast: 1.4,
    useFrontCamera: false,
    defaultCameraId: null,
    cameraWidth: null,
    cameraHeight: null,
    cameraResolutionAuto: true,
    cameraActualWidth: null,
    cameraActualHeight: null,
    trapezoidProfiles: null,
    trapezoidWebGL: false,
    wasCameraOpenBeforeMinimize: false,
    currentImage: null,
    imageList: [],
    currentImageIndex: -1,
    currentPressure: 0.5,
    currentVelocity: 0,
    isPalmErasing: false,
    savedDrawMode: null,
    palmEraserSize: 60
};

// === 源ID管理系统 ===
// 统一管理所有源（摄像头、图片）的缩放和批注数据

let sourceIdCounters = {
    pic: 0
};

let currentSourceId = null;

let sourceDataStore = {};

// ===== 摄像头批注镜像（直连存储，v2 重写）=====
// 舊方案借道 sourceDataStore['cam'] + currentSourceId 生命週期（切源/開關攝像頭
// 時才保存），任何一環漏調即丟批注——已廢棄。新方案：主路徑每條歷史命令完成
// （init.js on_state_change → main_sync_camera_stroke_mirror）即時同步鏡像與
// store['cam']，攝像頭批注在任何時刻都有最新快照，讀取方（分屏播種/重開恢復/
// 窗格回存）只認鏡像，不再依賴保存時機。
let cameraStrokeMirror = [];

/** 攝像頭模式即時同步：每條歷史命令完成後調用（非攝像頭源 no-op） */
function main_sync_camera_stroke_mirror() {
    if (currentSourceId !== 'cam' || !state.isCameraOpen) {
        if (state.isCameraOpen && currentSourceId !== 'cam') {
            console.warn(`[鏡像] 異常：攝像頭開著但 currentSourceId=${currentSourceId}，鏡像未同步`);
        }
        return;
    }
    main_save_current_source_data();   // 深拷貝 live → store['cam']（含視圖字段）
    cameraStrokeMirror = sourceDataStore['cam'].strokeHistory;  // 復用剛拷貝的數組
    console.log(`[鏡像] cam 批注同步 ${cameraStrokeMirror.length} 筆`);
}

/** 攝像頭批注鏡像讀取（始終返回有效數組） */
function main_camera_strokes() {
    return Array.isArray(cameraStrokeMirror) ? cameraStrokeMirror : [];
}
window.main_sync_camera_stroke_mirror = main_sync_camera_stroke_mirror;

const MAX_SOURCE_CACHE = 50;

// 生成源ID
function main_create_source_id(type) {
    if (type === 'cam') {
        return 'cam';
    } else if (type === 'pic') {
        sourceIdCounters.pic++;
        return `pic-${sourceIdCounters.pic}`;
    }

    console.error(`[错误] main_create_source_id: 未知的类型参数: ${type}`);
    return `unknown-${Date.now()}`;
}

// 保存当前源数据
function main_save_current_source_data() {
    if (!currentSourceId) return;
    
    const keys = Object.keys(sourceDataStore);
    if (keys.length >= MAX_SOURCE_CACHE && !sourceDataStore[currentSourceId]) {
        let oldestKey = null;
        let oldestTime = Infinity;
        
        for (const key of keys) {
            if (sourceDataStore[key].timestamp < oldestTime) {
                oldestTime = sourceDataStore[key].timestamp;
                oldestKey = key;
            }
        }
        
        if (oldestKey) {
            delete sourceDataStore[oldestKey];
            console.log(`[源管理] 缓存已满,移除最旧的源: ${oldestKey}`);
        }
    }
    
    sourceDataStore[currentSourceId] = {
        scale: state.scale,
        canvasX: state.canvasX,
        canvasY: state.canvasY,
        strokeHistory: main_main_stroke_clone_deep(state.strokeHistory),
        baseImageURL: state.baseImageURL,
        timestamp: Date.now()
    };
    
    console.log(`[源管理] 保存数据: ${currentSourceId}, 缩放: ${state.scale.toFixed(2)}, 笔画: ${state.strokeHistory.length}`);
}

// 加载指定源数据
function main_load_source_data(sourceId) {
    if (!sourceId) {
        console.warn('[源管理] main_load_source_data: sourceId为空,跳过加载');
        return;
    }
    
    const data = sourceDataStore[sourceId];
    if (data) {
        // 每张图记住各自的缩放/位置（按 sourceId 隔离）：还原时必须用 Number.isFinite
        // 判断——旧写法用 || 做回退会把**恰好为 0 的合法坐标**当 falsy 丢掉，
        // 导致切回图片时视图跳回默认偏移（缩放/位置「还原不了」的根因之一）。
        const savedScale = Number(data.scale);
        state.scale = (Number.isFinite(savedScale) && savedScale > 0)
            ? savedScale : main_default_scale();
        state.canvasX = Number.isFinite(Number(data.canvasX))
            ? Number(data.canvasX) : -(DRAW_CONFIG.canvasW - DRAW_CONFIG.screenW) / 2;
        state.canvasY = Number.isFinite(Number(data.canvasY))
            ? Number(data.canvasY) : -(DRAW_CONFIG.canvasH - DRAW_CONFIG.screenH) / 2;
        state.strokeHistory = main_main_stroke_clone_deep(data.strokeHistory || []);
        state.baseImageURL = data.baseImageURL || null;
        state.baseImageObj = null;
        history_delete_all();
        
        data.timestamp = Date.now();
        
        console.log(`[源管理] 加载数据: ${sourceId}, 缩放: ${state.scale.toFixed(2)}, 笔画: ${state.strokeHistory.length}`);
    } else {
        // 新源，使用默认值
        state.scale = main_default_scale();
        state.canvasX = -(DRAW_CONFIG.canvasW - DRAW_CONFIG.screenW) / 2;
        state.canvasY = -(DRAW_CONFIG.canvasH - DRAW_CONFIG.screenH) / 2;
        state.strokeHistory = [];
        state.baseImageURL = null;
        state.baseImageObj = null;
        history_delete_all();
        
        console.log(`[源管理] 新源初始化: ${sourceId}`);
    }
    
    currentSourceId = sourceId;
}

// 切换到新源：保存当前源 → 加载目标源 → 重绘 → 刷新UI
async function main_update_source(newSourceId) {
    if (!currentSourceId) {
        // 启动期首个源接管：摄像头连接是异步的（启动屏不等它），用户在它就绪前
        // 可能已经开始批注。此时若走「保存旧源 → 加载新源」的切换路径，新源分支会把
        // strokeHistory 清空（首笔丢失的直接原因）。首个源直接登记 id，保留现有
        // 笔画与画布（随后的提交/渲染照常）。
        currentSourceId = newSourceId;
        // 首源接管後接回 store 記錄的既有批注：攝像頭 close 的無圖恢復分支會清空
        // live strokeHistory 並 resetSourceId，重開攝像頭（updateSource('cam')）落入
        // 本分支時 live 恒為空——不接回的話筆跡「消失」，且下次 close 保存會把
        // store 記錄覆蓋成空（永久丟失）。啟動期場景 sourceDataStore 為空（僅内存、
        // 冷啟動無記錄）不受影響；live 已有筆跡時不動（防重複接回）。
        let firstRestored = false;
        const firstRecord = sourceDataStore[newSourceId];
        if (firstRecord && Array.isArray(firstRecord.strokeHistory) && firstRecord.strokeHistory.length
            && state.strokeHistory.length === 0) {
            state.strokeHistory = main_main_stroke_clone_deep(firstRecord.strokeHistory);
            const frScale = Number(firstRecord.scale);
            if (Number.isFinite(frScale) && frScale > 0) state.scale = frScale;
            if (Number.isFinite(Number(firstRecord.canvasX))) state.canvasX = Number(firstRecord.canvasX);
            if (Number.isFinite(Number(firstRecord.canvasY))) state.canvasY = Number(firstRecord.canvasY);
            firstRestored = true;
        }
        main_update_move_bound();
        main_update_canvas_position();
        main_update_canvas_transform();
        main_update_history_button_status();
        // 纵深防御：若某路径漏绑 sourceId 落入本分支，常驻 GPU 表面可能与当前历史不一致
        // —— WGPU 下重渲染对齐（空历史 + 无表面 → render_all([]) 隐藏 no-op）。
        // 接回記錄筆跡後必須無條件全量重繪：camera.close 無圖分支已 deleteDrawCanvas
        // 銷毀瓦片，Canvas2D 不重繪 = 筆跡接回了但不顯示（用戶視角「批注丟失」）。
        if (firstRestored || main_wgpu_bypasses_tiles()) {
            await main_render_all_strokes();
        }
        return;
    }
    main_save_current_source_data();
    main_load_source_data(newSourceId);
    main_delete_draw_canvas();
    // 无条件全量重绘：WGPU 下 main_delete_draw_canvas 对常驻 GPU 画布无效，
    // 空历史 → render_all([]) 隐藏表面（保留设备/管线热态；无表面时零开销 no-op）；Canvas2D 走
    // main_render_tiles 空历史分支清瓦片，与 delete_draw_canvas 结果等效。
    // （旧守卫 strokeHistory.length > 0 会跳过清空 → 上一源的笔画残留到新源。）
    await main_render_all_strokes();
    main_update_move_bound();
    main_update_canvas_position();
    main_update_canvas_transform();
    main_update_history_button_status();
}

let dom = {};  // DOM 元素引用缓存

// 将 dom 暴露到全局，供 batch-draw.js 使用
window.dom = dom;
window.state = state;

// 梯形校正向导：复用当前摄像头流，不重复 getUserMedia；设置窗通过事件唤起
const trapezoidCalibration = create_trapezoid_calibration({
    dom: {
        get overlay() { return dom.trapezoidOverlay; },
        get stage() { return dom.trapezoidStage; },
        get video() { return dom.trapezoidVideo; },
        get guides() { return dom.trapezoidGuides; },
        get polygon() { return dom.trapezoidPolygon; },
        get gridH() { return dom.trapezoidGridH; },
        get gridV() { return dom.trapezoidGridV; },
        get handles() { return dom.trapezoidHandles; },
        get applyBtn() { return dom.trapezoidApply; },
        get cancelBtn() { return dom.trapezoidCancel; },
        get resetBtn() { return dom.trapezoidReset; },
        get autoBtn() { return dom.trapezoidAuto; },
        get statusEl() { return dom.trapezoidStatus; },
    },
    getModel: () => cachedCameraModel,
    onStatus: (key) => {
        const el = dom.trapezoidStatus;
        if (!el) return;
        const map = {
            detecting: 'trapezoid.autoDetecting',
            success: 'trapezoid.autoSuccess',
            failed: 'trapezoid.autoFailed',
        };
        const i18nKey = map[key];
        const text = i18nKey ? window.i18n?.format_translate?.(i18nKey) : '';
        el.textContent = text && text !== i18nKey ? text : '';
    },
    getStream: () => state.cameraStream,
    getInitialCorners: () => {
        const track = state.cameraStream?.getVideoTracks?.()?.[0];
        const deviceId = track?.getSettings?.()?.deviceId || state.defaultCameraId;
        return get_trapezoid_profile(state.trapezoidProfiles, deviceId)?.corners || null;
    },
    invoke: (cmd, args) => window.__TAURI__?.core?.invoke(cmd, args),
    onApply: async ({ corners }) => {
        const track = state.cameraStream?.getVideoTracks?.()?.[0];
        const deviceId = track?.getSettings?.()?.deviceId || state.defaultCameraId;
        const profiles = set_trapezoid_profile(state.trapezoidProfiles, deviceId, { corners, enabled: true });
        state.trapezoidProfiles = profiles;
        cameraManager.applyTrapezoid();
        if (window.__TAURI__) {
            await window.__TAURI__.core.invoke('settings_save_all', { settings: { trapezoidProfiles: profiles } });
            await window.__TAURI__.event.emit('settings-changed', { trapezoidProfiles: profiles });
        }
        console.log('梯形校正已保存:', deviceId || 'default');
    },
});

/**
 * 展台首次未标定提示：
 * 通过 HID PID 精确命中需校正机型，且当前设备尚无有效校正配置时询问一次。
 */
let trapezoidPromptShown = false;
let cachedCameraModel = null;
async function main_ensure_camera_model() {
    if (cachedCameraModel) return cachedCameraModel;
    try {
        const pid = await window.__TAURI__?.core?.invoke('camera_light_pid');
        cachedCameraModel = match_camera_model({ vid: CAMERA_USB_VID, pid });
    } catch (_) {}
    return cachedCameraModel;
}
async function main_prompt_trapezoid_calibration() {
    if (trapezoidPromptShown || !state.isCameraOpen || !window.__TAURI__) return;
    const ask = window.__TAURI__?.dialog?.ask;
    if (!ask) return;
    let pid = null;
    try { pid = await window.__TAURI__.core.invoke('camera_light_pid'); } catch (_) {}
    if (!needs_trapezoid_calibration({ vid: CAMERA_USB_VID, pid })) return;
    trapezoidPromptShown = true;
    const track = state.cameraStream?.getVideoTracks?.()?.[0];
    const deviceId = track?.getSettings?.()?.deviceId || state.defaultCameraId;
    if (is_trapezoid_active(state.trapezoidProfiles, deviceId)) return;
    const translate = (key, fallback) => {
        const value = window.i18n?.format_translate(key);
        return (value && value !== key) ? value : fallback;
    };
    try {
        const confirmed = await ask(
            translate('trapezoid.firstRunPrompt', '检测到展台设备，是否现在标定梯形校正？'),
            { title: translate('trapezoid.firstRunTitle', '梯形校正'), kind: 'info' }
        );
        if (confirmed) void (async () => {
            await main_ensure_camera_model();
            await trapezoidCalibration.autoCalibrate();
        })();
    } catch (_) {}
}

// 自动更新控制器：启动后延迟检查、后台静默下载。定时器只活在主窗口，
// 安装必须经用户确认（on_ready 里弹确认框），绝不自动安装。
const autoUpdate = create_auto_update_controller({
    on_ready: () => { main_prompt_install_update(); },
});
window.autoUpdate = autoUpdate;

const cameraManager = new CameraManager({
    state, dom, DRAW_CONFIG, ThemeManager,
    saveCurrentSourceData: () => main_save_current_source_data(),
    updateSource: (id) => main_update_source(id),
    updateSettingsControlsState: () => main_update_settings_controls_state(),
    deleteSidebarSelection: () => main_delete_sidebar_selection(),
    updateSidebarSelection: () => main_update_sidebar_selection(),
    renderImageCentered: (img) => main_render_image_centered(img),
    deleteImageLayer: () => main_delete_image_layer(),
    deleteDrawCanvas: () => main_delete_draw_canvas(),
    historyDeleteAll: () => history_delete_all(),
    resetSourceId: () => { currentSourceId = null; },
    // 摄像头关闭（无图片）清空画布后同步常驻 GPU 表面：deleteDrawCanvas 对
    // GPU 画布无效，空历史走全量渲染入口隐藏表面（见 camera.js close()）
    renderAllStrokes: () => main_render_all_strokes(),
    // 自动协商出实际生效分辨率后静默落盘，避免下次启动再用偏低的默认档
    saveCameraResolution: async (w, h) => {
        if (!window.__TAURI__) return;
        try {
            await window.__TAURI__.core.invoke('settings_save_all', { settings: { cameraWidth: w, cameraHeight: h } });
            await window.__TAURI__.event.emit('settings-changed', { cameraWidth: w, cameraHeight: h });
        } catch (e) {
            console.warn('[camera] 保存实际分辨率失败:', e);
        }
    },
    showErrorDialog: (t, d) => main_show_error_dialog(t, d),
    closeTrapezoidCalibration: () => trapezoidCalibration?.close(),
    promptTrapezoidCalibration: () => main_prompt_trapezoid_calibration(),
    showSidebarIfHidden: () => main_show_sidebar_if_hidden(),
    saveImageToList: (img, name, filter) => main_save_image_to_list_no_highlight(img, name, filter),
    updateSidebarContent: () => main_update_sidebar_content(),
    updateCanvasBgColor: (c) => main_update_canvas_bg_color(c),
    updateCanvasTransform: () => main_update_canvas_transform(),
    updateMoveBound: () => main_update_move_bound(),
    updateCanvasPosition: () => main_update_canvas_position(),
    updatePhotoButtonState: () => cameraManager.updatePhotoButtonState(),
});
window.cameraManager = cameraManager;

const historyCompactor = createHistoryCompactor({
    state,
    // 积压 25 笔才烘一次，避免每笔触发整张画布编码 / 检查点重建
    compactBatchMin: 25,
    CheckpointCommand,
    cloneStrokeDeep: (strokes) => main_main_stroke_clone_deep(strokes),
    fetchOffscreenCanvas: () => main_fetch_offscreen_canvas(),
    releaseOffscreenCanvas: (c) => main_release_offscreen_canvas(c),
    // 压缩子集位图导出：走渲染后端调度器（WebGPU 接管 = GPU 一次性读回；其余 /
    // draw-only 之外的子集由压缩器自行回落旧算法，见 history-compactor.js 头部注释）
    exportCompactImage: (opts) => main_get_render_backend().export_image(opts),
    // 活体批注层是否在 WebGPU 上（导出与活体表层同后端，语义才一致）
    wgpuBypassesTiles: () => main_wgpu_bypasses_tiles(),
    renderAllStrokes: (bounds) => main_render_all_strokes(bounds),
    loadBaseImage: (url) => main_load_base_image(url),
    safeScaleFn: main_fetch_safe_scale,
    penManager: () => realPenManager,
    historyValidateCompact: history_validate_compact,
    historyFetchUndoStack: history_fetch_undo_stack,
    historyFetchCommandsToCompact: history_fetch_commands_to_compact,
    historyFormatCompact: history_format_compact,
    SnapshotCommand,
});

let cachedCanvasRect = null;
let cachedVisibleRect = null;
let cachedVisibleRectScale = null;
let cachedVisibleRectX = null;
let cachedVisibleRectY = null;

const OFFSCREEN_MAX_PHYSICAL = 3840;
const OFFSCREEN_POOL_MAX = 1;
const OFFSCREEN_POOL_IDLE_MS = 15000;
const _offscreenPool = [];
let _offscreenPoolTimer = null;

function main_clear_offscreen_pool() {
    for (const entry of _offscreenPool) {
        entry.canvas = null;
        entry.ctx = null;
    }
    _offscreenPool.length = 0;
}

function main_schedule_offscreen_pool_evict() {
    clearTimeout(_offscreenPoolTimer);
    _offscreenPoolTimer = setTimeout(() => {
        _offscreenPoolTimer = null;
        main_clear_offscreen_pool();
    }, OFFSCREEN_POOL_IDLE_MS);
}

function main_fetch_offscreen_canvas() {
    clearTimeout(_offscreenPoolTimer);
    let w = DRAW_CONFIG.canvasW * DRAW_CONFIG.dpr;
    let h = DRAW_CONFIG.canvasH * DRAW_CONFIG.dpr;
    if (w > OFFSCREEN_MAX_PHYSICAL || h > OFFSCREEN_MAX_PHYSICAL) {
        const s = OFFSCREEN_MAX_PHYSICAL / Math.max(w, h);
        w = Math.round(w * s);
        h = Math.round(h * s);
    }
    let entry;
    for (let i = _offscreenPool.length - 1; i >= 0; i--) {
        if (_offscreenPool[i].canvas.width >= w && _offscreenPool[i].canvas.height >= h) {
            entry = _offscreenPool.splice(i, 1)[0];
            break;
        }
    }
    if (!entry) {
        const canvas = document.createElement('canvas');
        canvas.width = w;
        canvas.height = h;
        const ctx = canvas.getContext('2d', { alpha: true });
        entry = { canvas, ctx };
    }
    entry.canvas.width = w;
    entry.canvas.height = h;
    entry.ctx.setTransform(1, 0, 0, 1, 0, 0);
    entry.ctx.scale(w / DRAW_CONFIG.canvasW, h / DRAW_CONFIG.canvasH);
    return entry;
}

function main_release_offscreen_canvas(offscreen) {
    if (_offscreenPool.length < OFFSCREEN_POOL_MAX) {
        _offscreenPool.push(offscreen);
    }
    main_schedule_offscreen_pool_evict();
}

function main_delete_cached_rect() {
    cachedCanvasRect = null;
}

function main_fetch_cached_canvas_rect() {
    if (!cachedCanvasRect) {
        cachedCanvasRect = dom.canvasContainer.getBoundingClientRect();
    }
    return cachedCanvasRect;
}

// 监听应用级事件（设置变更、摄像头、镜像等）
function main_setup_app_events() {
    if (!window.__TAURI__) {
        console.log('非 Tauri 环境，跳过事件监听');
        return;
    }
    
    console.log('开始注册应用事件监听...');
    
    const { listen } = window.__TAURI__.event;
    
    listen('rotate-image', (event) => {
        const direction = event.payload;
        main_update_image_rotation(direction);
    }).catch(err => {
        console.error('rotate-image 事件监听失败:', err);
    });
    
    listen('mirror-changed', (event) => {
        state.isMirrored = event.payload;
        if (state.isCameraOpen) {
            main_update_camera_video_style();
        }
        console.log('镜像状态已更改:', state.isMirrored);
    }).catch(err => {
        console.error('mirror-changed 事件监听失败:', err);
    });
    
    listen('switch-camera', () => {
        main_update_camera();
        console.log('切换摄像头');
    }).catch(err => {
        console.error('switch-camera 事件监听失败:', err);
    });

    listen('trapezoid-calibrate-request', () => {
        if (!state.isCameraOpen) return;
        void (async () => {
            await main_ensure_camera_model();
            await trapezoidCalibration.open();
        })();
    }).catch(err => {
        console.error('trapezoid-calibrate-request 事件监听失败:', err);
    });

    listen('trapezoid-auto-calibrate-request', () => {
        if (!state.isCameraOpen) return;
        void (async () => {
            await main_ensure_camera_model();
            await trapezoidCalibration.autoCalibrate();
        })();
    }).catch(err => {
        console.error('trapezoid-auto-calibrate-request 事件监听失败:', err);
    });
    
    listen('settings-changed', (event) => {
        const settings = event.payload;
        console.log('收到设置更改通知:', settings);

        // 自动更新开关变化：关闭后停止周期检查与自动下载，手动更新 UI 不受影响。
        window.autoUpdate?.on_settings_changed(settings);

        let needRestartCamera = false;
        
        if (settings.defaultCamera !== undefined) {
            const curId = stream_track_info(state.cameraStream).deviceId;
            const sameCamera = Boolean(settings.defaultCamera)
                && Boolean(curId) && settings.defaultCamera === curId;
            state.defaultCameraId = settings.defaultCamera;
            console.log('默认摄像头已更改:', settings.defaultCamera);
            // 目标设备就是当前正在使用的摄像头：直接复用流，不 stop / 不重新 getUserMedia
            if (!sameCamera) needRestartCamera = true;
        }
        
        if (settings.cameraResolutionAuto !== undefined) {
            state.cameraResolutionAuto = settings.cameraResolutionAuto !== false;
        }
        if (settings.trapezoidProfiles !== undefined) {
            state.trapezoidProfiles = sanitize_trapezoid_profiles(settings.trapezoidProfiles);
            cameraManager.applyTrapezoid();
        }
        if (settings.trapezoidWebGL !== undefined) {
            state.trapezoidWebGL = settings.trapezoidWebGL === true;
            cameraManager.applyTrapezoid();
        }
        if (settings.cameraWidth !== undefined && settings.cameraHeight !== undefined) {
            const changed = settings.cameraWidth !== state.cameraWidth
                || settings.cameraHeight !== state.cameraHeight;
            state.cameraWidth = settings.cameraWidth;
            state.cameraHeight = settings.cameraHeight;
            // 同值不重启；当前流已处于目标分辨率时也直接复用（含自动协商写回）
            if (changed) {
                const actualRes = stream_resolution(state.cameraStream);
                const alreadyApplied = actualRes
                    && actualRes.w === settings.cameraWidth && actualRes.h === settings.cameraHeight;
                console.log('摄像头分辨率已更改:', settings.cameraWidth, 'x', settings.cameraHeight);
                if (!alreadyApplied) needRestartCamera = true;
            }
        }
        
        if (settings.dprMin !== undefined) {
            DRAW_CONFIG.dprMin = settings.dprMin;
        }
        if (settings.dprMax !== undefined) {
            DRAW_CONFIG.dprMax = settings.dprMax;
        }
        if (settings.dprStep !== undefined) {
            DRAW_CONFIG.dprStep = settings.dprStep;
        }
        if (settings.overlayDpr !== undefined) {
            DRAW_CONFIG.overlayDpr = settings.overlayDpr;
        }
        if (settings.dprMin !== undefined ||
            settings.dprMax !== undefined || settings.dprStep !== undefined ||
            settings.overlayDpr !== undefined) {
            if (window.tileRenderer) {
                window.tileRenderer.update_visible_tile_dpr(state.scale, true, true);
            }
            if (window.batchDrawManager) {
                window.batchDrawManager.update_overlay_dpr(state.scale, true);
            }
            // 同步阅读器和黑板
            window.sync_all_overlay_dpr?.();
            // 黑板批注层：WebGPU 接管时同步视图（DPR/尺寸变化才重绘；Canvas2D 为空路径），
            // 语义与上方瓦片 DPR 更新同点触发（黑板的瓦片 DPR 由自身收尾点维护，此处只补 GPU 表面）
            window.blackboardManager?._wgpu_sync_view?.();
        }

        if (settings.penColors && Array.isArray(settings.penColors)) {
            DRAW_CONFIG.penColors = settings.penColors.map(color => {
                if (typeof color === 'object' && color.r !== undefined) {
                    return main_calc_rgb_to_hex(color.r, color.g, color.b);
                }
                return color;
            });
            main_update_color_buttons();
            console.log('画笔颜色已更改:', DRAW_CONFIG.penColors);
        }
        
        if (settings.penWidth !== undefined) {
            DRAW_CONFIG.penWidth = settings.penWidth;
            main_build_pen_presets(DRAW_CONFIG.penSizePresets);
        }
        if (settings.eraserSize !== undefined) {
            DRAW_CONFIG.eraserSize = settings.eraserSize;
            main_update_eraser_hint_size();
            if (window.blackboardManager?.drawing_engine) {
                window.blackboardManager.drawing_engine.refresh_eraser_hint_size();
            }
            main_build_eraser_presets(DRAW_CONFIG.eraserSizePresets);
        }
        
        if (settings.penSizePresets && Array.isArray(settings.penSizePresets)) {
            DRAW_CONFIG.penSizePresets = settings.penSizePresets;
            main_build_pen_presets(settings.penSizePresets);
            console.log('画笔预设已更改:', settings.penSizePresets);
        }
        
        if (settings.eraserSizePresets && Array.isArray(settings.eraserSizePresets)) {
            DRAW_CONFIG.eraserSizePresets = settings.eraserSizePresets;
            main_build_eraser_presets(settings.eraserSizePresets);
            if (window.blackboardManager?.drawing_engine) {
                window.blackboardManager.drawing_engine.refresh_eraser_hint_size();
            }
            console.log('橡皮擦预设已更改:', settings.eraserSizePresets);
        }
        
        // 外观相关键：只有这些键变化才走主题分支（全量 payload 的其它键不进入）。
        if (settings.themeMode !== undefined || settings.themeAccent !== undefined ||
            settings.themeAccentCustom !== undefined || settings.showToolbarText !== undefined) {
            ThemeManager.theme_apply_settings(settings);
            const canvasBgColor = ThemeManager.theme_fetch_canvas_bg_color();
            DRAW_CONFIG.canvasBgColor = canvasBgColor;
            main_update_canvas_bg_color(canvasBgColor);

            const noCameraMsg = document.getElementById('noCameraMessage');
            if (noCameraMsg && noCameraMsg.style.display !== 'none') {
                const style = ThemeManager.theme_fetch_no_camera_style();
                noCameraMsg.innerHTML = `
                    <div style="font-size: 2.5vw; color: ${style.textColor}; margin-bottom: 2vh; text-shadow: ${style.textShadow};">( $ _ $ )</div>
                    <div style="font-size: 1.2vw; color: ${style.secondaryTextColor}; margin-bottom: 1vh; text-shadow: ${style.textShadow};">${window.i18n?.format_translate('camera.deviceNotFound') || '找不到展台设备'}</div>
                    <div style="font-size: 0.9vw; color: ${style.tertiaryTextColor}; text-shadow: ${style.textShadow};">${noCameraMsg.dataset.message || ''}</div>
                `;
            }

            console.log('主题已更改:', ThemeManager.theme_fetch_resolved_mode(), ThemeManager.theme_fetch_accent());
        }

        if (settings.blurEnabled !== undefined) {
            document.body.classList.toggle('blur-enabled', settings.blurEnabled === true);
        }

        if (settings.penRealFeelEnabled !== undefined) {
            DRAW_CONFIG.penRealFeelEnabled = settings.penRealFeelEnabled === true;
        }

        if (settings.penMinWidthRatio !== undefined && DRAW_CONFIG.developerMode) {
            DRAW_CONFIG.penMinWidthRatio = settings.penMinWidthRatio;
        }
        if (settings.maxScaleImage !== undefined && DRAW_CONFIG.developerMode) {
            DRAW_CONFIG.maxScaleImage = settings.maxScaleImage;
        }
        if (settings.gestureFrameDelta !== undefined && DRAW_CONFIG.developerMode) {
            DRAW_CONFIG.gestureFrameDelta = settings.gestureFrameDelta;
        }

        // 性能监视器动态开关（仅在开发者模式下生效）
        if (settings.perfMonitorEnabled !== undefined && DRAW_CONFIG.developerMode) {
            DRAW_CONFIG.perfMonitorEnabled = settings.perfMonitorEnabled;
            const interval = settings.perfMonitorInterval || 200;
            if (settings.perfMonitorEnabled) {
                if (!window.perfMonitor) {
                    import('./modules/developer/perf-monitor.js').then(mod => {
                        window.perfMonitor = mod;
                        mod.perf_monitor_init(interval);
                    }).catch(e => {
                        console.error('动态加载 perf monitor 失败:', e);
                    });
                } else {
                    window.perfMonitor.perf_monitor_set_enabled(true, interval);
                }
            } else {
                if (window.perfMonitor) {
                    window.perfMonitor.perf_monitor_set_enabled(false);
                }
            }
        } else if (settings.perfMonitorInterval !== undefined && DRAW_CONFIG.developerMode && window.perfMonitor) {
            // 仅更新频率（不改变开关状态）
            window.perfMonitor.perf_monitor_set_interval(settings.perfMonitorInterval);
        }

        // Early prewarm when webgpu backend is selected (deduped/non-blocking).
        if ((settings.annotationBackend === 'webgpu') || (DRAW_CONFIG.annotationBackend === 'webgpu')) {
            void main_wgpu_prewarm();
        }

        if (needRestartCamera && state.isCameraOpen) {
            console.log('摄像头设置已更改，重新初始化摄像头...');
            main_update_camera_state(false).then(() => {
                setTimeout(() => {
                    main_update_camera_state(true);
                }, 300);
            });
        }
    }).catch(err => {
        console.error('settings-changed 事件监听失败:', err);
    });
    
}

// 处理窗口大小变化（防抖 150ms）
let resizeTimeout = null;

function main_handle_resize() {
    main_delete_cached_rect();
    if (resizeTimeout) clearTimeout(resizeTimeout);
    resizeTimeout = setTimeout(() => {
        resizeTimeout = null;
        const container = dom.canvasContainer;
        if (!container) return;
        const newScreenW = container.clientWidth;
        const newScreenH = container.clientHeight;

        // 窗口最小化 / 隐藏时容器会退化为 0×0（或被钳到 1），此处若照常重建，
        // 画布会被压成 2×2 并丢失比例；恢复时又不一定有新的 resize 事件，
        // 于是后续拍照/清屏/滑动都按错误比例布局（#15-3）。
        if (newScreenW <= 1 || newScreenH <= 1) return;

        if (newScreenW !== DRAW_CONFIG.screenW || newScreenH !== DRAW_CONFIG.screenH) {
            main_update_canvas_size(newScreenW, newScreenH);
        }
    }, 150);
}

/**
 * 窗口从最小化/隐藏恢复后主动补一次布局。
 * WebView2 在恢复时并不保证再派发 resize，若最小化期间画布尺寸被改坏，
 * 这里按当前容器真实尺寸重建，避免比例错乱、拍不到画面边缘（#15-3）。
 */
async function main_force_relayout_if_needed() {
    if (!dom.canvasContainer) return;
    main_delete_cached_rect();
    const w = dom.canvasContainer.clientWidth;
    const h = dom.canvasContainer.clientHeight;
    if (w <= 1 || h <= 1) return;
    if (w === DRAW_CONFIG.screenW && h === DRAW_CONFIG.screenH) return;
    await main_update_canvas_size(w, h);
}

// 调整画布大小
async function main_update_canvas_size(newScreenW, newScreenH) {
    // 防御：最小化时容器尺寸为 0，按此重建会把画布压成 2×2（#15-3）
    if (!(newScreenW > 1) || !(newScreenH > 1)) return;
    const oldScale = state.scale;
    const oldCanvasX = state.canvasX;
    const oldCanvasY = state.canvasY;
    
    if (window.tileRenderer) {
        window.tileRenderer.destroy_all();
    }
    
    DRAW_CONFIG.screenW = Math.max(1, newScreenW);
    DRAW_CONFIG.screenH = Math.max(1, newScreenH);
    
    DRAW_CONFIG.canvasW = Math.max(1, Math.floor(newScreenW * 2));
    DRAW_CONFIG.canvasH = Math.max(1, Math.floor(newScreenH * 2));
    
    DRAW_CONFIG.dpr = window.main_calc_capped_dpr(DRAW_CONFIG.baseDpr, DRAW_CONFIG.dprLimit);
    
    main_update_move_bound();
    
    dom.imageElement.style.width = DRAW_CONFIG.canvasW + 'px';
    dom.imageElement.style.height = DRAW_CONFIG.canvasH + 'px';
    dom.canvasWrapper.style.width = DRAW_CONFIG.canvasW + 'px';
    dom.canvasWrapper.style.height = DRAW_CONFIG.canvasH + 'px';
    
    // WebGPU 接管批注层时不再创建瓦片（批注由 GPU 画布绘制）
    if (!main_wgpu_bypasses_tiles()) {
        window.tileRenderer.init_tiles(dom.canvasWrapper);
    }

    if (window.batchDrawManager) {
        window.batchDrawManager.resize_overlay(newScreenW, newScreenH, DRAW_CONFIG.dpr);
    }
    
    if (state.currentImage) {
        main_render_image_centered(state.currentImage);
    }

    // 修复：窗口缩放时摄像头未重排
    if (state.isCameraOpen) main_update_camera_video_style();

    if (state.strokeHistory.length > 0 || state.baseImageObj) {
        await main_render_all_strokes();
    }
    
    state.scale = oldScale;
    state.canvasX = oldCanvasX;
    state.canvasY = oldCanvasY;
    
    main_update_move_bound();
    main_update_canvas_position();
    main_update_canvas_transform();
    
    console.log(`窗口调整: 屏幕 ${newScreenW}x${newScreenH}, 画布 ${DRAW_CONFIG.canvasW}x${DRAW_CONFIG.canvasH}, DPR ${DRAW_CONFIG.dpr.toFixed(2)}`);
}

// 更新画布背景颜色
function main_update_canvas_bg_color(color) {
    if (dom.canvasContainer) {
        dom.canvasContainer.style.backgroundColor = color;
    }
    if (dom.canvasWrapper) {
        dom.canvasWrapper.style.backgroundColor = color;
    }
}

let cachedMoveBoundScale = null;
let cachedMoveBoundScreenW = -1;
let cachedMoveBoundScreenH = -1;

function main_update_move_bound() {
    // 缓存键必须包含屏幕尺寸：resize 只改 screenW/H 而不动 scale，
    // 若仅按 scale 缓存，resize 后边界过期 → 画布可被拖出屏幕外。
    // 用数值分量比较而非字符串拼接，避免 pinch/惯性每帧分配字符串
    if (cachedMoveBoundScale === state.scale &&
        cachedMoveBoundScreenW === DRAW_CONFIG.screenW &&
        cachedMoveBoundScreenH === DRAW_CONFIG.screenH) {
        return;
    }
    cachedMoveBoundScale = state.scale;
    cachedMoveBoundScreenW = DRAW_CONFIG.screenW;
    cachedMoveBoundScreenH = DRAW_CONFIG.screenH;
    
    const screenW = DRAW_CONFIG.screenW;
    const screenH = DRAW_CONFIG.screenH;
    const scaledW = DRAW_CONFIG.canvasW * state.scale;
    const scaledH = DRAW_CONFIG.canvasH * state.scale;
    
    if (scaledW >= screenW) {
        state.moveBound.minX = -(scaledW - screenW);
        state.moveBound.maxX = 0;
    } else {
        state.moveBound.minX = (screenW - scaledW) / 2;
        state.moveBound.maxX = (screenW - scaledW) / 2;
    }
    
    if (scaledH >= screenH) {
        state.moveBound.minY = -(scaledH - screenH);
        state.moveBound.maxY = 0;
    } else {
        state.moveBound.minY = (screenH - scaledH) / 2;
        state.moveBound.maxY = (screenH - scaledH) / 2;
    }
}

function main_update_canvas_position() {
    const eps = 0.001;
    state.canvasX = Math.max(state.moveBound.minX - eps, Math.min(state.moveBound.maxX + eps, state.canvasX));
    state.canvasY = Math.max(state.moveBound.minY - eps, Math.min(state.moveBound.maxY + eps, state.canvasY));
}

function main_fetch_visible_rect() {
    if (cachedVisibleRectScale === state.scale && 
        cachedVisibleRectX === state.canvasX && 
        cachedVisibleRectY === state.canvasY && 
        cachedVisibleRect) {
        return cachedVisibleRect;
    }
    
    cachedVisibleRectScale = state.scale;
    cachedVisibleRectX = state.canvasX;
    cachedVisibleRectY = state.canvasY;
    
    // 确保缩放系数 > 0，防止除以零
    const scale = Math.max(0.01, state.scale || 1);
    const screenW = DRAW_CONFIG.screenW || 1;
    const screenH = DRAW_CONFIG.screenH || 1;
    
    let visibleX = Math.max(0, -state.canvasX / scale);
    let visibleY = Math.max(0, -state.canvasY / scale);
    let visibleW = Math.min(DRAW_CONFIG.canvasW - visibleX, screenW / scale);
    let visibleH = Math.min(DRAW_CONFIG.canvasH - visibleY, screenH / scale);
    
    const padding = 10;
    visibleX = Math.max(0, visibleX - padding);
    visibleY = Math.max(0, visibleY - padding);
    visibleW = Math.min(DRAW_CONFIG.canvasW - visibleX, visibleW + padding * 2);
    visibleH = Math.min(DRAW_CONFIG.canvasH - visibleY, visibleH + padding * 2);
    
    cachedVisibleRect = {
        x: visibleX,
        y: visibleY,
        width: visibleW,
        height: visibleH
    };
    
    return cachedVisibleRect;
}

// 绑定所有事件
function main_setup_all_events() {
    main_setup_mode_events();
    main_setup_tool_events();
    main_setup_compare_events();
    main_setup_pen_control_events();
    main_setup_gesture_system();
    main_setup_settings_events();
    main_setup_click_outside();
    // 摄像头预览自适应帧率：订阅批注绘制耗时采样
    window.batchDrawManager?.set_perf_hook(main_handle_draw_perf_sample);
    if (window.blackboardManager) {
        window.blackboardManager.setup_toolbar_events();
    }
}

// ===== 基于手势模块的统一输入系统 =====

// 批注模式 pinch 抑制参数（对齐 ViewPDF pdf/reader/constants.js）：
// 批注（comment/eraser）模式下放大容差/死区、要求两指间距先张开一定距离
// 才启动缩放，防止扶屏/误触的手指轻微移动打断书写或改变页面缩放。
const PINCH_ANNOTATE_TOLERANCE = { mouse: 1, touch: 16, stylus: 4 }; // 默认 PINCH.touch = 8
const PINCH_ANNOTATE_DEAD_BAND_RATIO = 0.004;  // 默认 0.001（距离比偏离 0.1% 后仍算噪声）
const PINCH_ANNOTATE_DEAD_BAND_MID_PX = 2.5;   // 默认 0.75px（中点噪声判定放宽）
const PINCH_START_DELAY_ANNOTATE_MS = 200;     // 批注模式双指启动延迟，移动模式 0（与原 startDelayMs 赋值一致）

/**
 * 按当前工具模式配置两指缩放（对齐 ViewPDF motion.js _apply_pinch_mode）：
 * - 批注模式：启动延迟 200ms、两指间距变化不足 PINCH_ANNOTATE_SCALE_ARM_PX 前
 *   只平移不缩放、容差/死区放大；
 * - 移动模式：恢复即时缩放与默认死区。
 * V1（pinchZoomV2 关闭）只保留原有的 startDelayMs 语义，不触碰其内部参数。
 */
function main_apply_pinch_mode() {
    const pinch = window._gesturePinch;
    if (!pinch) return;
    const annotate = state.drawMode !== 'move';
    pinch.startDelayMs = annotate ? PINCH_START_DELAY_ANNOTATE_MS : 0;
    if (typeof pinch.setToleranceSet === 'function') {
        pinch.scaleArmDistance = annotate ? PINCH_ANNOTATE_SCALE_ARM_PX : 0;
        if (annotate) {
            pinch.setToleranceSet(PINCH_ANNOTATE_TOLERANCE);
            pinch.setDeadBand(PINCH_ANNOTATE_DEAD_BAND_RATIO, PINCH_ANNOTATE_DEAD_BAND_MID_PX);
        } else {
            pinch.setToleranceSet(null);
            pinch.resetDeadBand();
        }
    }
}

/** 基于 InputSource/DragTapSource/PinchZoomSource 的手势处理 */
function main_setup_gesture_system() {
    const input = new InputSource(dom.canvasWrapper);
    input.attach();
    window._gestureInput = input;

    // 误触手指登记簿（对齐 ViewPDF 的 _ignoredFingerIds）：起笔超过
    // PINCH_IGNORE_NEW_FINGER_AFTER_MS 后落下的手指视为掌托，本轮手势内
    // 既不参与 pinch 配对（pointerFilter），也不递延为第二笔。
    const ignoredFingerIds = new Set();
    // 当前笔画起始时刻：blockStart 用它判断新落下的手指是否落在误触窗口外
    let strokeStartedAt = 0;

    // ------- 输入事件（用于绘制/手掌擦除） -------
    input.on('inputDown', async (ev) => {
        if (window.tileRenderer) window.tileRenderer.cancel_idle_shrink();
        main_cancel_smooth_transform();

        if (state.isPalmErasing) return;

        // 缩放中不处理任何状态切换（手掌检测/绘制），直到手势结束重置
        if (state.isScaling) return;

        // 起笔已超过误触窗口才登记：本 handler 先于 PinchZoomSourceV2 的
        // inputDown 注册，这里标记后 pinch 的 pointerFilter 才来得及把这根
        // 新落下的手指（掌托）排除出配对与后续起笔
        if (input.activeCount > 1 && state.isDrawing &&
            performance.now() - strokeStartedAt > PINCH_IGNORE_NEW_FINGER_AFTER_MS) {
            ignoredFingerIds.add(ev.id);
        }

        state.drawCanvasRect = dom.canvasWrapper.getBoundingClientRect();
        state.currentPressure = ev.originEvent?.pressure || 0.5;

        // PointerEvent 路径：通过触点宽高检测手掌（单个触点面积大 → 手掌）
        if (window.PointerEvent && DRAW_CONFIG.palmEraserEnabled && ev.originEvent?.pointerType) {
            const palmResult = main_is_palm_pointer(ev.originEvent);
            if (palmResult.isPalm) {
                // 手掌落地时若还有未提交的笔画，先落笔提交再进入手掌擦除，
                // 否则当前笔画会被直接丢弃（#15-1）
                await main_finish_active_stroke();
                const size = window.__palmEraser.compute_palm_eraser_size_from_pointer(palmResult.width, palmResult.height);
                main_start_palm_erase(ev.position.x, ev.position.y, size, [ev.id]);
                return;
            }
        }

        // 4+ 触点手掌检测（所有设备路径统一处理）
        // 在 PointerEvent 设备上，4 指同时触摸也可能误触；需要与宽度/高度检测互补
        if (DRAW_CONFIG.palmEraserEnabled && input.activeCount >= 4) {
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
                    // PointerEvent 路径：使用已注册的活跃触点位置
                    const positions = input.getActivePositions();
                    isPalm = palmEraser.is_palm_by_positions(positions);
                    if (isPalm) {
                        const c = palmEraser.get_palm_center_from_positions(positions);
                        centerX = c.x;
                        centerY = c.y;
                    }
                }

                if (isPalm) {
                    await main_finish_active_stroke();
                    const sourceIds = input.activeEvents.map(e => e.id);
                    main_start_palm_erase(centerX, centerY, DRAW_CONFIG.palmEraserSize, sourceIds);
                    return;
                }
            }
        }

        // 绘制模式（comment / eraser）
        if (state.drawMode !== 'move' && !state.isScaling) {
            // 一笔未结束时不接受新的触点：第二根手指/手掌落地会把
            // currentStroke 覆盖掉，或在同一笔里穿插另一个触点的坐标，
            // 表现为“莫名其妙出现的笔迹”（#15-1、#15-4）
            if (state.isDrawing) return;
            main_hide_pen_control_panel();
            state.isDrawing = true;
            state.strokePointerId = ev.id;
            strokeStartedAt = performance.now();
            main_start_drawing_mode();
            state.cachedInvScale = 1 / main_fetch_safe_scale();
            state.lastX = (ev.position.x - state.drawCanvasRect.left) * state.cachedInvScale;
            state.lastY = (ev.position.y - state.drawCanvasRect.top) * state.cachedInvScale;
            main_start_stroke(state.drawMode === 'eraser' ? 'erase' : 'draw');
            if (state.drawMode === 'eraser') {
                main_show_eraser_hint();
                main_update_eraser_hint_position(ev.position.x, ev.position.y);
            }
        }
    });

    input.on('inputMove', (ev) => {
        if (state._pinchResidualDrag) {
            if (state._pinchResidualDragFingerId !== null && state._pinchResidualDragFingerId !== ev.id) return;
            state.canvasX = ev.position.x - state.startDragX;
            state.canvasY = ev.position.y - state.startDragY;
            main_update_canvas_position();
            main_update_gesture_velocity();
            main_update_transform_schedule(state.canvasX, state.canvasY, state.scale);
            return;
        }
        if (state.isPalmErasing) {
            const session = main_get_palm_session();
            const center = session?.getStableCenter(input.activeEvents);
            if (center) {
                main_update_palm_erase(center.x, center.y);
            } else if (!session?.sourceIds) {
                main_update_palm_erase(ev.position.x, ev.position.y);
            }
            return;
        }

        state.currentPressure = ev.originEvent?.pressure || 0.5;

        if (state.drawMode === 'eraser' && state.isDrawing) {
            main_update_eraser_hint_position(ev.position.x, ev.position.y);
        }

        if (state.isDrawing && state.drawMode !== 'move') {
            // 只接受起始该笔画的指针的坐标，其它触点（第二根手指/手掌）的
            // 移动一律丢弃，否则笔迹会在两个触点之间来回跳跃
            if (state.strokePointerId !== null && ev.id !== state.strokePointerId) return;
            const rect = state.drawCanvasRect;
            if (!rect) return;
            const invScale = state.cachedInvScale;
            const x = (ev.position.x - rect.left) * invScale;
            const y = (ev.position.y - rect.top) * invScale;

            const dx = x - state.lastX;
            const dy = y - state.lastY;
            if (dx * dx + dy * dy > 1) {
                main_save_stroke_point(state.lastX, state.lastY, x, y);
                window.batchDrawManager.batch_draw_create_command(
                    state.cachedDrawType,
                    state.lastX, state.lastY,
                    x, y,
                    state.cachedDrawColor,
                    state.cachedDrawLineWidth,
                    state.currentPressure
                );
                state.lastX = x;
                state.lastY = y;
            }
        }
    });

    input.on('inputUp', async (ev) => {
        // 误触手指离场：后续手势不再需要忽略它
        ignoredFingerIds.delete(ev.id);

        if (state._pinchResidualDrag) {
            if (state._pinchResidualDragFingerId !== null && state._pinchResidualDragFingerId !== ev.id) return;
            state._pinchResidualDrag = false;
            state._pinchResidualDragFingerId = null;
            dom.canvasWrapper.classList.remove('dragging');
            if (state.drawMode === 'move' && (Math.abs(state._gestureVx) > 2 || Math.abs(state._gestureVy) > 2)) {
                main_update_move_bound();
                main_update_canvas_position();
                main_start_momentum('xy');
            } else {
                main_update_canvas_transform_smooth(state.canvasX, state.canvasY, state.scale, 200);
            }
            return;
        }
        if (state.isPalmErasing) {
            const session = main_get_palm_session();
            const activeIds = input.activeEvents.map(e => e.id);
            if (!session?.sourceIds || !session.hasActiveSource(activeIds)) {
                await main_end_palm_erase();
            }
            return;
        }
        if (state.isDrawing) {
            // 非起始指针抬起不结束当前笔画（还有其它触点在屏幕上时），
            // 否则笔迹会被提前截断并遗留在中途
            if (state.strokePointerId !== null && ev.id !== state.strokePointerId && input.activeCount > 0) return;
            main_flush_last_segment(ev.position.x, ev.position.y);
            main_hide_drawing_mode();
            // 收笔即结束本笔（与 main_finish_active_stroke 同一状态收口）：
            // 不清理的话 isDrawing 永远为真，下一次 inputDown 被早退挡掉，
            // 用户观感即「画一笔后整个程序卡死」。
            // 清理放在提交之后：提交期间 isDrawing 保持为真，新的 pointerdown
            // 仍被早退挡住，不会与尚未收尾的提交交错（batch_draw_delete_all
            // 会清掉新一笔的 sink 状态）。
            try {
                await main_submit_stroke();
            } finally {
                state.isDrawing = false;
                state.strokePointerId = null;
            }
            if (state.drawMode === 'eraser') main_hide_eraser_hint();
        }
        if (!state.isScaling) {
            dom.canvasWrapper.classList.remove('dragging');
        }
    });

    // ------- 拖拽手势（用于 move 模式平移） -------
    const drag = new DragTapSource(input, { toleranceSet: TOLERANCE.DRAG });
    window._gestureDrag = drag;

    drag.onDragStarted = () => {
        if (state.isPalmErasing || state.isDrawing || state.isScaling) return;
        // 两指及以上交给 pinch 处理，单指拖拽不介入（防止与缩放锚点冲突）
        if (input.activeCount >= 2) return;
        state.isDragging = true;
        const lastEv = input.activeEvents[0];
        state.startDragX = (lastEv?.position.x || 0) - state.canvasX;
        state.startDragY = (lastEv?.position.y || 0) - state.canvasY;
        state._multiTouchActive = false;  // 全新单指拖拽：允许惯性
        state._lastCanvasX = state.canvasX;
        state._lastCanvasY = state.canvasY;
        state._gestureVx = 0;
        state._gestureVy = 0;
        state._lastMoveTime = performance.now();
        dom.canvasWrapper.classList.add('dragging');
    };

    drag.onDragDelta = (ev) => {
        if (!state.isDragging || state.isPalmErasing || state.isScaling) return;
        // 两指手势期间 pinch 全权负责位置，拖拽增量一律忽略
        if (input.activeCount >= 2) return;

        state.canvasX = ev.position.x - state.startDragX;
        state.canvasY = ev.position.y - state.startDragY;
        main_update_canvas_position();
        main_update_gesture_velocity();
        main_update_transform_schedule(state.canvasX, state.canvasY, state.scale);
    };

    drag.onDragCompleted = () => {
        if (!state.isDragging) return;
        state.isDragging = false;
        dom.canvasWrapper.classList.remove('dragging');

        if (state.drawMode === 'move' && (Math.abs(state._gestureVx) > 2 || Math.abs(state._gestureVy) > 2)) {
            main_update_move_bound();
            main_update_canvas_position();
            main_start_momentum('xy');
        } else {
            main_update_canvas_transform_smooth(state.canvasX, state.canvasY, state.scale, 200);
        }
    };

    // ------- 两指捏合（缩放 + 平移） -------
    const useV2 = true;
    const pinch = new PinchZoomSourceV2(input);
    window._gesturePinch = pinch;
    main_apply_pinch_mode();

    // 误触防护（与 ViewPDF reader/input.js 同款两条闸门，仅 V2 提供此注入面）：
    // - blockStart：起笔超过 100ms 后落下的手指不启动 pinch，笔画继续；
    // - pointerFilter：被忽略的手指不参与 pinch 配对，也不挡住后续起笔。
    if (typeof pinch.setPointerFilter === 'function') {
        pinch.blockStart = () => state.isDrawing &&
            performance.now() - strokeStartedAt > PINCH_IGNORE_NEW_FINGER_AFTER_MS;
        pinch.setPointerFilter((id) => !ignoredFingerIds.has(id));
    }

    pinch.onPinchStarted = (ev) => {
        main_cancel_smooth_transform();
        main_cancel_pending_transform();

        // 清除上一轮缩放/拖拽残留状态，防止与新 pinch 冲突
        state._pinchResidualDrag = false;
        state._pinchResidualDragFingerId = null;
        // 终止单指拖拽跟踪：若 pinch 前首指正在拖拽，其过期的抓取偏移
        // 会在 pinch 结束（isScaling=false）后覆写画布位置导致跳变
        state.isDragging = false;
        drag.cancelDrag();

        if (state.isDrawing) {
            state.isDrawing = false;
            state.strokePointerId = null;
            main_hide_drawing_mode();
            // flush 最后一段并提交到历史，保留已有批注内容不丢失
            if (ev.finger0) {
                main_flush_last_segment(ev.finger0.x, ev.finger0.y);
            }
            main_submit_stroke();
        }

        state._multiTouchActive = true;  // 双指手势：松手不触发惯性（除非显式开启）
        main_cancel_momentum();
        state.isScaling = true;
        state.startScale = state.scale;

        // 缩放边界阻尼器：消除贴墙时的触控噪声"呼吸"抖动
        state._zoomDamper ??= new ZoomWallDamper();
        state._zoomDamper.reset(state.scale, DRAW_CONFIG.minScale, DRAW_CONFIG.maxScaleImage);

        if (useV2) {
            // V2: 以两指中点为缩放锚点
            state.startMidCX = (ev.centerX - state.canvasX) / state.scale;
            state.startMidCY = (ev.centerY - state.canvasY) / state.scale;
        } else {
            // V1: 使用 PinchZoomSource 传入的 finger0，而非 getActivePositions()[0]，
            // 确保锚点计算与追踪手指完全一致
            if (ev.finger0) {
                state.startFinger0CX = (ev.finger0.x - state.canvasX) / state.scale;
                state.startFinger0CY = (ev.finger0.y - state.canvasY) / state.scale;
            }
        }
        state.startCanvasX = state.canvasX;
        state.startCanvasY = state.canvasY;
        dom.canvasWrapper.classList.add('dragging');
        dom.canvasWrapper.style.willChange = 'transform';
        state._lastCanvasX = state.canvasX;
        state._lastCanvasY = state.canvasY;
        state._gestureVx = 0;
        state._gestureVy = 0;
        state._lastMoveTime = performance.now();
        // 双指惯性按每根手指分别取样：记下两指当前位置与各自的速度估计
        state._pinchLast0 = { x: ev.finger0?.x ?? 0, y: ev.finger0?.y ?? 0 };
        state._pinchLast1 = { x: ev.finger1?.x ?? 0, y: ev.finger1?.y ?? 0 };
        state._pinchV0x = 0; state._pinchV0y = 0;
        state._pinchV1x = 0; state._pinchV1y = 0;
    };

    pinch.onPinchDelta = (ev) => {
        if (!state.isScaling) return;
        const maxScale = DRAW_CONFIG.maxScaleImage;

        if (useV2) {
            // V2: 增量式缩放 + 中点锚点 + 边界阻尼（贴墙吸收噪声，累计越界 2% 才脱离）
            state.scale = state._zoomDamper.update(ev.scale);
            // 中点锚点：保持画布上初始中点位置跟随当前中点
            state.canvasX = ev.centerX - state.startMidCX * state.scale;
            state.canvasY = ev.centerY - state.startMidCY * state.scale;
        } else {
            // V1: 累积式缩放 + finger0 锚点
            const unclampedScale = state.startScale * ev.scale;
            state.scale = Math.max(DRAW_CONFIG.minScale, Math.min(maxScale, unclampedScale));

            if (state.scale !== unclampedScale) {
                // 缩放到达边界时同步重置 PinchZoomSource 内部参考距离，
                // 使后续 ev.scale 相对于当前手指距离而非 pinch 起始距离，
                // 消除边界处缩放死区（缩放回退时立即响应）
                const fdx = ev.finger0.x - ev.finger1.x;
                const fdy = ev.finger0.y - ev.finger1.y;
                pinch.resetScaleReference(Math.sqrt(fdx * fdx + fdy * fdy));
                state.startFinger0CX = (ev.finger0.x - state.canvasX) / state.scale;
                state.startFinger0CY = (ev.finger0.y - state.canvasY) / state.scale;
                state.startScale = state.scale;
            }

            state.canvasX = ev.finger0.x - state.startFinger0CX * state.scale;
            state.canvasY = ev.finger0.y - state.startFinger0CY * state.scale;
        }

        main_update_move_bound();
        main_update_canvas_position();

        main_update_pinch_velocity(ev.finger0, ev.finger1);

        // 脏检查 + rAF 节流（与拖拽路径对齐，避免每帧直接写 DOM）
        if (last_canvas_transform.x !== state.canvasX ||
            last_canvas_transform.y !== state.canvasY ||
            last_canvas_transform.scale !== state.scale) {
            main_update_transform_schedule(state.canvasX, state.canvasY, state.scale);
        }

        main_set_zooming();
    };

    pinch.onPinchCompleted = () => {
        state.isScaling = false;
        // 双指手势到此结束。移动模式下紧接着的只剩单指拖拽或松手，
        // 都属于新手势：不清掉这个标记，_start_momentum 的双指守卫
        // 会把移动模式捏合后的惯性永远挡掉。批注模式刻意保留。
        if (state.drawMode === 'move') state._multiTouchActive = false;
        dom.canvasWrapper.style.willChange = '';
        dom.canvasWrapper.classList.remove('dragging');
        main_cancel_zoom_debounce();

        // 缩放结束后：仍有手指在屏幕上的，进入残余拖拽模式，
        // 记录当前手指 ID，后续只接受该手指的 inputMove/inputUp
        if (input.activeCount >= 1 && state.drawMode === 'move') {
            const ev = input.activeEvents[0];
            if (ev) {
                state.isDragging = false;
                drag.cancelDrag();
                // 残余拖拽开始前清掉 CSS transition，避免后续逐帧直写 transform 变成补间
                main_cancel_smooth_transform();
                state._pinchResidualDrag = true;
                state._pinchResidualDragFingerId = ev.id;
                state.startDragX = ev.position.x - state.canvasX;
                state.startDragY = ev.position.y - state.canvasY;
                state._multiTouchActive = false;  // 残指单指拖拽：允许惯性
                state._lastCanvasX = state.canvasX;
                state._lastCanvasY = state.canvasY;
                state._gestureVx = 0;
                state._gestureVy = 0;
                state._lastMoveTime = performance.now();
                dom.canvasWrapper.classList.add('dragging');
            }
        } else if (input.activeCount === 0) {
            main_update_move_bound();
            main_update_canvas_position();

            if (Math.abs(state._gestureVx) > 2 || Math.abs(state._gestureVy) > 2) {
                main_start_momentum('xy');
            } else {
                main_update_canvas_transform_smooth(state.canvasX, state.canvasY, state.scale, 200);
            }
        }
    };

    // ------- 鼠标滚轮缩放 -------
    dom.canvasWrapper.addEventListener('wheel', main_handle_wheel, { passive: true });
}

// 设置面板事件
function main_setup_settings_events() {
    document.getElementById('btnRotateLeft')?.addEventListener('click', () => {
        main_update_image_rotation('left');
    });
    
    document.getElementById('btnRotateRight')?.addEventListener('click', () => {
        main_update_image_rotation('right');
    });

    // 亮度 / 对比度 / 黑白 控件
    const brightnessEl = document.getElementById('cameraBrightness');
    const brightnessVal = document.getElementById('cameraBrightnessValue');
    const contrastEl = document.getElementById('cameraContrast');
    const contrastVal = document.getElementById('cameraContrastValue');
    const grayscaleGroup = document.getElementById('cameraGrayscaleGroup');

    // brightness / contrast / grayscale input: only apply to current session (do not persist)
    brightnessEl?.addEventListener('input', (e) => {
        const v = parseInt(e.target.value, 10);
        state.camera_brightness = v;
        if (brightnessVal) brightnessVal.textContent = String(v);
        main_apply_camera_filters();
    });

    contrastEl?.addEventListener('input', (e) => {
        const v = parseInt(e.target.value, 10) / 100.0;
        state.camera_contrast = v;
        if (contrastVal) contrastVal.textContent = v.toFixed(2);
        main_apply_camera_filters();
    });

    grayscaleGroup?.addEventListener('click', (e) => {
        const btn = e.target.closest('.option-btn');
        if (!btn) return;
        const value = btn.dataset.value;
        grayscaleGroup.querySelectorAll('.option-btn').forEach(b => b.classList.remove('active'));
        btn.classList.add('active');
        grayscaleGroup.dataset.active = value;
        state.camera_grayscale = value === 'on' ? 1 : 0;
        main_apply_camera_filters();
    });

    // reset sliders
    document.getElementById('btnResetSliders')?.addEventListener('click', () => {
        const brightnessInput = document.getElementById('cameraBrightness');
        const brightnessVal = document.getElementById('cameraBrightnessValue');
        const contrastInput = document.getElementById('cameraContrast');
        const contrastVal = document.getElementById('cameraContrastValue');
        const grayscaleGroup = document.getElementById('cameraGrayscaleGroup');

        if (brightnessInput) {
            brightnessInput.value = '10';
            state.camera_brightness = 10;
            if (brightnessVal) brightnessVal.textContent = '10';
        }
        if (contrastInput) {
            contrastInput.value = '140';
            state.camera_contrast = 1.4;
            if (contrastVal) contrastVal.textContent = '1.40';
        }
        if (grayscaleGroup) {
            grayscaleGroup.querySelectorAll('.option-btn').forEach(b => b.classList.remove('active'));
            const offBtn = grayscaleGroup.querySelector('.option-btn[data-value="off"]');
            if (offBtn) {
                offBtn.classList.add('active');
                grayscaleGroup.dataset.active = 'off';
            }
            state.camera_grayscale = 0;
        }
        main_apply_camera_filters();
    });
}

// 点击外部关闭面板
function main_setup_click_outside() {
    document.addEventListener('click', (e) => {
        const panel = dom.penControlPanel;
        const isClickInsidePanel = panel.contains(e.target);
        const isClickOnBtnComment = dom.btnComment.contains(e.target);
        const isClickOnBtnEraser = dom.btnEraser.contains(e.target);
        // 小黑板自己的笔/橡皮按钮
        const bbCommentBtn = document.getElementById('bbBtnComment');
        const bbEraserBtn = document.getElementById('bbBtnEraser');
        const isClickOnBbBtnComment = bbCommentBtn?.contains(e.target);
        const isClickOnBbBtnEraser = bbEraserBtn?.contains(e.target);
        
        if (!isClickInsidePanel && !isClickOnBtnComment && !isClickOnBtnEraser
            && !isClickOnBbBtnComment && !isClickOnBbBtnEraser) {
            main_hide_pen_control_panel();
        }
        
        const settingsPanel = dom.settingsPanel;
        const isClickInsideSettings = settingsPanel.contains(e.target);
        const isClickOnBtnSettings = dom.btnSettings.contains(e.target);
        
        if (!isClickInsideSettings && !isClickOnBtnSettings) {
            main_hide_settings_panel();
        }
    });
}

// 模式切换事件
function main_setup_mode_events() {
    dom.btnMove.addEventListener('click', () => {
        main_update_mode('move');
    });
    dom.btnComment.addEventListener('click', () => {
        if (state.drawMode === 'comment') {
            main_show_pen_control_panel(dom.btnComment, 'comment');
        } else {
            main_update_mode('comment');
        }
    });
    dom.btnEraser.addEventListener('click', () => {
        if (state.drawMode === 'eraser') {
            main_show_pen_control_panel(dom.btnEraser, 'eraser');
        } else {
            main_update_mode('eraser');
        }
    });
}

// 切换模式
async function main_update_mode(mode) {
    const bb = window.blackboardManager;
    if (bb?.is_open) {
        // 通过 DrawingEngine 提交未完成笔画
        if (bb.drawing_engine?.is_drawing) {
            bb.drawing_engine.is_drawing = false;
            if (bb.drawing_engine.current_stroke) {
                await bb.drawing_engine._submit_stroke();
            }
        }
        bb.draw_mode = mode;
        bb.drawing_engine?.set_draw_mode(mode);

        [dom.btnMove, dom.btnComment, dom.btnEraser].forEach(btn => {
            btn.classList.remove('primary-btn');
        });

        switch (mode) {
            case 'move':
                if (dom.btnMove) dom.btnMove.classList.add('primary-btn');
                if (bb.bb_wrapper) bb.bb_wrapper.style.cursor = 'grab';
                bb.drawing_engine?._hide_eraser_hint();
                main_update_camera_frame_rate(null);
                break;
            case 'comment':
                if (dom.btnComment) dom.btnComment.classList.add('primary-btn');
                if (bb.bb_wrapper) bb.bb_wrapper.style.cursor = 'crosshair';
                bb.drawing_engine?._hide_eraser_hint();
                main_update_pen_style();
                main_enter_annotate_camera_fps();
                break;
            case 'eraser':
                if (dom.btnEraser) dom.btnEraser.classList.add('primary-btn');
                bb.drawing_engine?.set_draw_mode(mode);
                main_update_eraser_style();
                main_enter_annotate_camera_fps();
                break;
        }

        console.log(`[黑板] 切换到 ${mode} 模式`);
        return;
    }

    // 切换模式前提交当前未完成的笔画并重置绘制状态
    if (state.isDrawing) {
        state.isDrawing = false;
        state.strokePointerId = null;
        main_hide_drawing_mode();
        await main_submit_stroke();
        batchDrawManager.batch_draw_delete_all();
    }
    state.isDragging = false;
    state.isScaling = false;
    main_cancel_zoom_debounce();
    
    main_hide_pen_control_panel();
    
    [dom.btnMove, dom.btnComment, dom.btnEraser].forEach(btn => {
        btn.classList.remove('primary-btn');
    });
    
    dom.canvasWrapper.classList.remove('drawing', 'dragging');
    
    state.drawMode = mode;
    
    // 按新模式重配两指缩放（启动延迟/启动距离/死区/容差，见 main_apply_pinch_mode）
    main_apply_pinch_mode();
    
    switch (mode) {
        case 'move':
            dom.btnMove.classList.add('primary-btn');
            dom.canvasWrapper.style.cursor = 'grab';
            main_hide_eraser_hint();
            main_update_camera_frame_rate(null);
            break;
        case 'comment':
            dom.btnComment.classList.add('primary-btn');
            dom.canvasWrapper.classList.add('drawing');
            dom.canvasWrapper.style.cursor = 'crosshair';
            main_hide_eraser_hint();
            main_update_pen_style();
            main_enter_annotate_camera_fps();
            break;
        case 'eraser':
            dom.btnEraser.classList.add('primary-btn');
            main_update_eraser_style();
            main_enter_annotate_camera_fps();
            break;
    }
    
    console.log(`切换到 ${mode} 模式`);
}

// 工具按钮事件
function main_setup_tool_events() {
    dom.btnUndo.addEventListener('click', () => {
        if (window.blackboardManager?.is_open) {
            window.blackboardManager.handle_undo();
        } else {
            main_handle_undo();
        }
    });
    dom.btnPhoto.addEventListener('click', main_save_photo);
    dom.btnLight.addEventListener('click', main_handle_light_toggle);
    // 展台灯状态同步（来自设置页、设备物理按键或其它窗口的开关操作）
    if (window.__TAURI__) {
        try {
            window.__TAURI__.event.listen('camera-light-changed', (event) => {
                const isOn = event.payload?.isOn;
                if (typeof isOn === 'boolean') window.main_light_apply_state(isOn);
            });
        } catch (_) {}
    }
    dom.btnSettings.addEventListener('click', main_show_settings);
    dom.btnMinimize.addEventListener('click', main_hide_window);
    dom.btnMenu.addEventListener('click', main_handle_menu_toggle);
    dom.btnExpand.addEventListener('click', main_handle_sidebar_toggle);
    dom.btnBlackboard.addEventListener('click', async () => {
        // 黑板按需加载：设置中关闭时按钮已隐藏，此处兜底防御
        if (window.__blackboardEnabled === false) return;
        const bb = await window.blackboard_ensure_loaded(dom.canvasContainer);
        if (bb) {
            if (bb.is_open) {
                bb.close();
            } else {
                bb.open();
            }
        }
    });
}

// 菜单弹出
function main_handle_menu_toggle() {
    const existingMenu = document.getElementById('menuPopup');
    if (existingMenu) {
        main_hide_menu();
    } else {
        main_show_menu();
    }
}

function main_show_menu() {
    const menuPopup = document.createElement('div');
    menuPopup.id = 'menuPopup';
    menuPopup.className = 'menu-popup';
    menuPopup.innerHTML = `
        <button class="menu-item" id="menuSettings">
            ${ThemeManager.theme_fetch_icon('settings', { alt: window.i18n?.format_translate('toolbar.settings') || '设置' })}
            ${window.i18n?.format_translate('toolbar.settings') || '设置'}
        </button>
        <button class="menu-item" id="menuClose">
            ${ThemeManager.theme_fetch_icon('close', { alt: window.i18n?.format_translate('common.close') || '关闭' })}
            ${window.i18n?.format_translate('common.close') || '关闭'}
        </button>
    `;
    
    dom.canvasContainer.appendChild(menuPopup);
    
    document.getElementById('menuSettings').addEventListener('click', () => {
        main_hide_menu();
        main_show_settings_window();
    });
    
    document.getElementById('menuClose').addEventListener('click', () => {
        main_hide_menu();
        main_submit_close_window();
    });
    
    setTimeout(() => {
        document.addEventListener('click', main_handle_menu_outside_click);
    }, 0);
}

function main_hide_menu() {
    const menuPopup = document.getElementById('menuPopup');
    if (menuPopup) {
        menuPopup.remove();
    }
    document.removeEventListener('click', main_handle_menu_outside_click);
}

function main_handle_menu_outside_click(e) {
    const menuPopup = document.getElementById('menuPopup');
    const btnMenu = dom.btnMenu;
    
    if (menuPopup && !menuPopup.contains(e.target) && !btnMenu.contains(e.target)) {
        main_hide_menu();
    }
}

// 展台灯开关
// 状态统一存放在 window 上：camera.js 通过
// window.__savedLightState / window.__lightOn 读写同一份状态，
// 模块级变量会与之割裂导致重开摄像头后灯状态无法恢复
window.__lightOn = window.__lightOn === true;
window.__savedLightState = window.__savedLightState === true;
let __lightToggleBusy = false;

// 以设备确认后的真实状态同步主窗口灯按钮；syncSaved=false 时保留切图前缓存的恢复状态
window.main_light_apply_state = function (isOn, syncSaved = true) {
    const on = isOn === true;
    window.__lightOn = on;
    if (syncSaved) window.__savedLightState = on;
    const btn = window.dom?.btnLight || document.getElementById('btnLight');
    btn?.classList.toggle('active', on);
    const img = btn?.querySelector('img');
    if (img) img.src = ThemeManager.theme_fetch_icon_path(on ? 'light' : 'light-off');
};

async function main_handle_light_toggle() {
    if (!window.__TAURI__ || !window.__lightAvailable) return;
    // in-flight 防抖：上次 HID 写入未完成前忽略重复点击，防止并发 invoke 状态翻转
    if (__lightToggleBusy) return;
    __lightToggleBusy = true;
    try {
        const { invoke } = window.__TAURI__.core;
        // 用设备确认后的真实状态刷新 UI，防止设备端已关闭但界面仍显示打开
        const [isOn] = await invoke(window.__lightOn ? 'camera_light_off' : 'camera_light_on');
        window.main_light_apply_state(isOn);
    } catch (e) {
        console.error('展台灯控制失败:', e);
    } finally {
        __lightToggleBusy = false;
    }
}

async function main_light_off() {
    if (!window.__TAURI__ || !window.__lightAvailable || !window.__lightOn) return;
    try {
        const [isOn] = await window.__TAURI__.core.invoke('camera_light_off');
        window.main_light_apply_state(isOn, false);
    } catch (e) {
        console.error('展台灯关闭失败:', e);
    }
}

// 最小化窗口
async function main_hide_window() {
    if (window.__TAURI__?.window?.getCurrentWindow) {
        const appWindow = window.__TAURI__.window.getCurrentWindow();
        
        // 如果摄像头开启，先关闭摄像头
        if (state.isCameraOpen) {
            // 分屏窗格攝像頭模式先記錄：關攝像頭會清掉窗格模式（sync_camera_panes），
            // 恢復重開攝像頭後按記錄重新進入窗格模式，否則分屏恢復後畫面是空窗格
            if (main_compare_active()) {
                main_compareMinimizeCameraPanes = Object.keys(compareCameraPaneMode)
                    .filter((id) => compareCameraPaneMode[id]);
            }
            await main_update_camera_state(false);
            state.wasCameraOpenBeforeMinimize = true;
            console.log('摄像头已关闭（最小化）');
        }
        
        await appWindow.minimize();
        console.log('窗口已最小化');
    } else {
        console.log('Tauri API 不可用');
    }
}

// 监听窗口最小化和恢复事件
function main_setup_minimize_listeners() {
    if (window.__TAURI__) {
        const { getCurrentWindow } = window.__TAURI__.window;
        
        let isRestoring = false;
        
        const main_handle_restore = async () => {
            if (isRestoring) return;
            isRestoring = true;
            try {
                await main_force_relayout_if_needed();
                await main_init_camera_if_needed();
            } finally {
                setTimeout(() => {
                    isRestoring = false;
                }, 300);
            }
        };
        
        getCurrentWindow().listen('tauri://restore', main_handle_restore);
        getCurrentWindow().listen('tauri://show', main_handle_restore);
        getCurrentWindow().listen('tauri://focus', main_handle_restore);
    }
}

// 恢复摄像头（如果需要）
async function main_init_camera_if_needed() {
    // 如果之前摄像头是开启的，重新开启摄像头
    if (state.wasCameraOpenBeforeMinimize && !state.isCameraOpen) {
        // 加載遮罩：開攝像頭+分屏窗格恢復耗時可感知，無反饋會被當成卡死
        const restoreMsg = window.i18n?.format_translate('loading.restoreCamera') || '正在恢复摄像头...';
        main_show_loading_overlay(restoreMsg);
        try {
            await main_update_camera_state(true);
            console.log('摄像头已重新开启');
            // 只有在成功开启后才重置状态
            state.wasCameraOpenBeforeMinimize = false;
            // 分屏窗格攝像頭模式恢復：最小化時記錄過 → 逐窗格重新進入
            // （攝像頭已開，open_camera_pane 直接掛鏡像 video + 播種 cam 批注）
            if (main_compare_active() && main_compareMinimizeCameraPanes.length) {
                main_update_loading_progress(restoreMsg.replace('恢复摄像头', '恢复分屏画面'));
                for (const paneId of main_compareMinimizeCameraPanes) {
                    try {
                        await main_compare_open_camera_pane(paneId);
                        console.log(`分屏窗格 ${paneId} 攝像頭模式已恢復（最小化前）`);
                    } catch (err) {
                        console.error(`恢復分屏窗格 ${paneId} 攝像頭模式失敗:`, err);
                    }
                }
                main_compareMinimizeCameraPanes = [];
            }
        } catch (error) {
            console.error('重新开启摄像头失败:', error);
            // 开启失败时保持状态，以便下次尝试
        } finally {
            // 成功/失败都收起遮罩（恢复完成或本轮放弃）
            main_hide_loading_overlay();
        }
    }
}

// 关闭窗口
async function main_submit_close_window() {
    if (window.__TAURI__?.window?.getCurrentWindow) {
        const appWindow = window.__TAURI__.window.getCurrentWindow();
        await appWindow.close();
        console.log('窗口已关闭');
    } else {
        console.log('Tauri API 不可用');
    }
}

// 动态构建画笔预设按钮
function main_build_pen_presets(presets) {
    const container = dom.penSizePresets;
    container.querySelectorAll('.size-preset-btn').forEach(b => b.remove());
    const valueSpan = container.querySelector('.pen-size-label');
    presets.forEach(value => {
        const btn = document.createElement('button');
        btn.className = 'size-preset-btn';
        btn.dataset.value = value;
        btn.style.setProperty('--dot-size', Math.round(value + 4) + 'px');
        btn.addEventListener('click', () => {
            DRAW_CONFIG.penWidth = value;
            container.querySelectorAll('.size-preset-btn').forEach(b => b.classList.remove('active'));
            btn.classList.add('active');
            dom.penSizeValue.textContent = `${value}px`;
            if (state.drawMode === 'comment') {
                main_update_pen_style();
            }
        });
        container.insertBefore(btn, valueSpan);
    });
    const active = container.querySelector(`[data-value="${DRAW_CONFIG.penWidth}"]`);
    if (active) active.classList.add('active');
    main_update_pen_preset_dot_color();
    dom.penSizeValue.textContent = `${DRAW_CONFIG.penWidth}px`;
}

// 动态构建橡皮擦预设按钮
function main_build_eraser_presets(presets) {
    const container = dom.eraserSizePresets;
    container.querySelectorAll('.size-preset-btn').forEach(b => b.remove());
    const valueSpan = container.querySelector('.pen-size-label');
    presets.forEach(value => {
        const btn = document.createElement('button');
        btn.className = 'size-preset-btn';
        btn.dataset.value = value;
        const maxVal = Math.max(...presets);
        const minVal = Math.min(...presets);
        const range = maxVal - minVal || 1;
        const dot = 4 + (value - minVal) / range * 24;
        btn.style.setProperty('--dot-size', Math.round(dot) + 'px');
        btn.addEventListener('click', () => {
            DRAW_CONFIG.eraserSize = value;
            container.querySelectorAll('.size-preset-btn').forEach(b => b.classList.remove('active'));
            btn.classList.add('active');
            dom.eraserSizeValue.textContent = `${value}px`;
            main_update_eraser_hint_size();
            if (window.blackboardManager?.drawing_engine) {
                window.blackboardManager.drawing_engine.refresh_eraser_hint_size();
            }
            if (state.drawMode === 'eraser') {
                main_update_eraser_style();
            }
        });
        container.insertBefore(btn, valueSpan);
    });
    const active = container.querySelector(`[data-value="${DRAW_CONFIG.eraserSize}"]`);
    if (active) active.classList.add('active');
    dom.eraserSizeValue.textContent = `${DRAW_CONFIG.eraserSize}px`;
}

// 笔触控制事件
function main_setup_pen_control_events() {
    main_build_pen_presets(DRAW_CONFIG.penSizePresets);
    main_build_eraser_presets(DRAW_CONFIG.eraserSizePresets);
    
    // 颜色按钮点击事件
    const colorButtons = document.querySelectorAll('.pen-color-btn');
    colorButtons.forEach(btn => {
        btn.addEventListener('click', () => {
            const index = parseInt(btn.dataset.index);
            const color = DRAW_CONFIG.penColors[index];
            if (color) {
                DRAW_CONFIG.penColor = color;
                main_update_pen_preset_dot_color();
                
                // 更新选中状态
                colorButtons.forEach(b => b.classList.remove('active'));
                btn.classList.add('active');
                
                if (state.drawMode === 'comment') {
                    main_update_pen_style();
                }
            }
        });
    });
    
    // 橡皮清空滑块 — 滑到最右触发清空
    const clearSlider = document.getElementById('eraserClearSlider');
    const hintText = document.getElementById('eraserHintText');
    if (clearSlider) {
        const onInput = () => {
            const pct = clearSlider.value;
            clearSlider.style.setProperty('--fill', pct + '%');
            if (hintText) hintText.classList.toggle('hidden', pct !== '0');
            if (pct === '100') {
                if (main_compare_active()) {
                    // 双图对照模式：清空路由到活动窗格——绝不能落到
                    // main_delete_all_drawings()（会清掉旁路中的单图历史并保存空状态，
                    // 退出对照回存时污染/丢失底层图片的批注）
                    compareManager.handle_clear();
                } else if (window.blackboardManager?.is_open) {
                    window.blackboardManager.handle_clear();
                } else {
                    main_delete_all_drawings();
                }
                clearSlider.value = '0';
                clearSlider.style.setProperty('--fill', '0%');
            }
        };
        clearSlider.addEventListener('input', onInput);
        // 离手后自动退回
        clearSlider.addEventListener('pointerup', () => {
            if (clearSlider.value === '100') return;
            clearSlider.value = '0';
            clearSlider.style.setProperty('--fill', '0%');
            if (hintText) hintText.classList.remove('hidden');
        });
        // 初始化
        clearSlider.style.setProperty('--fill', '0%');
    }

    // 初始化颜色按钮
    main_update_color_buttons();
}

// RGB转十六进制颜色
function main_calc_rgb_to_hex(r, g, b) {
    return '#' + [r, g, b].map(x => {
        const hex = x.toString(16);
        return hex.length === 1 ? '0' + hex : hex;
    }).join('');
}

function main_update_color_buttons() {
    const colorButtons = document.querySelectorAll('.pen-color-btn');
    colorButtons.forEach((btn, index) => {
        if (DRAW_CONFIG.penColors[index]) {
            btn.dataset.color = DRAW_CONFIG.penColors[index];
            btn.style.backgroundColor = DRAW_CONFIG.penColors[index];
            btn.title = window.i18n?.format_translate('settings.colorN', { n: index + 1 }) || `颜色${index + 1}`;
            
            if (DRAW_CONFIG.penColors[index].toLowerCase() === '#000000') {
                btn.classList.add('dark-color');
            } else {
                btn.classList.remove('dark-color');
            }
            
            if (DRAW_CONFIG.penColors[index].toLowerCase() === '#ffffff') {
                btn.classList.add('light-color');
            } else {
                btn.classList.remove('light-color');
            }
        }
    });
    main_update_color_button_active();
}

function main_update_color_button_active() {
    const colorButtons = document.querySelectorAll('.pen-color-btn');
    colorButtons.forEach(btn => {
        btn.classList.remove('active');
        if (btn.dataset.color === DRAW_CONFIG.penColor) {
            btn.classList.add('active');
        }
    });
    main_update_pen_preset_dot_color();
}

function main_update_pen_preset_dot_color() {
    dom.penSizePresets.querySelectorAll('.size-preset-btn').forEach(btn => {
        btn.style.setProperty('--dot-color', DRAW_CONFIG.penColor);
    });
}

// 设置笔触样式
function main_update_pen_style() {
    main_reset_context_state();
}

function main_update_eraser_style() {
    main_reset_context_state();
}

function main_start_drawing_mode() {
    dom.canvasWrapper.classList.add('drawing');
}

function main_hide_drawing_mode() {
    dom.canvasWrapper.classList.remove('drawing');
}

// 橡皮提示框 — 固定屏幕像素尺寸，不随缩放变化
function main_update_eraser_hint_size() {
    dom.eraserHint.style.width = `${DRAW_CONFIG.eraserSize}px`;
    dom.eraserHint.style.height = `${DRAW_CONFIG.eraserSize}px`;
}

function main_show_eraser_hint() {
    dom.eraserHint.classList.add('active');
}

function main_hide_eraser_hint() {
    dom.eraserHint.classList.remove('active');
    if (eraserHintRafId !== null) {
        cancelAnimationFrame(eraserHintRafId);
        eraserHintRafId = null;
    }
    eraserHintPendingPos = null;
}

function main_show_pen_control_panel(targetBtn, mode) {
    const panel = dom.penControlPanel;
    if (!panel) return;
    
    const btnRect = targetBtn.getBoundingClientRect();
    const containerRect = document.querySelector('.main-function').getBoundingClientRect();
    
    const penSizeControl = panel.querySelector('.pen-size-presets:nth-child(1)');
    const colorButtons = panel.querySelector('.pen-color-buttons');
    const eraserSizeControl = panel.querySelector('.pen-size-presets:nth-child(3)');
    
    if (mode === 'comment') {
        if (penSizeControl) penSizeControl.style.display = 'flex';
        if (colorButtons) colorButtons.style.display = 'grid';
        if (eraserSizeControl) eraserSizeControl.style.display = 'none';
    } else if (mode === 'eraser') {
        if (penSizeControl) penSizeControl.style.display = 'none';
        if (colorButtons) colorButtons.style.display = 'none';
        if (eraserSizeControl) eraserSizeControl.style.display = 'flex';
    }
    
    // 重置面板布局 → 强制重排获取准确尺寸 → 计算并约束位置
    panel.style.position = 'absolute';
    panel.style.bottom = 'auto';
    panel.style.top = 'auto';
    panel.style.right = 'auto';
    panel.style.left = 'auto';
    panel.style.visibility = 'hidden';
    panel.style.opacity = '0';
    panel.classList.remove('visible');
    
    panel.offsetHeight;
    
    const panelWidth = panel.offsetWidth || (mode === 'comment' ? 380 : 240);
    const panelHeight = panel.offsetHeight || 120;
    
    let left = btnRect.left - containerRect.left + (btnRect.width / 2) - (panelWidth / 2);
    let top = btnRect.top - containerRect.top - panelHeight - 15;
    
    const containerPadding = 10;
    left = Math.max(containerPadding, Math.min(left, containerRect.width - panelWidth - containerPadding));
    
    // 面板顶部超出容器时改显示在按钮下方
    if (top < containerPadding) {
        top = btnRect.bottom - containerRect.top + 15;
    }
    
    // 设置最终位置并显示面板
    panel.style.left = `${left}px`;
    panel.style.top = `${top}px`;
    panel.style.visibility = 'visible';
    panel.style.opacity = '1';
    panel.classList.add('visible');
}

function main_hide_pen_control_panel() {
    const panel = dom.penControlPanel;
    if (!panel.classList.contains('visible')) return;
    panel.classList.remove('visible');
    panel.style.opacity = '0';
    panel.style.visibility = 'hidden';
}

let eraserHintRafId = null;
let eraserHintPendingPos = null;

function main_update_eraser_hint_position(clientX, clientY) {
    eraserHintPendingPos = { clientX, clientY };

    if (eraserHintRafId !== null) return;

    eraserHintRafId = requestAnimationFrame(() => {
        eraserHintRafId = null;
        if (!eraserHintPendingPos) return;

        const { clientX, clientY } = eraserHintPendingPos;
        eraserHintPendingPos = null;

        const rect = main_fetch_cached_canvas_rect();
        const x = clientX - rect.left;
        const y = clientY - rect.top;
        dom.eraserHint.style.left = `${x}px`;
        dom.eraserHint.style.top = `${y}px`;
        dom.eraserHint.style.transform = 'translate(-50%, -50%)';

        if (state.drawMode === 'eraser' && state.isDrawing) {
            const scale = state.scale || 1;
            const hintSize = (state.cachedDrawLineWidth || DRAW_CONFIG.eraserSize) * scale;
            dom.eraserHint.style.width = `${hintSize}px`;
            dom.eraserHint.style.height = `${hintSize}px`;
        }
    });
}

// ====== 手掌擦除 ======

function main_is_palm_pointer(e) {
    const mod = window.__palmEraser;
    if (!mod) return { isPalm: false, width: 0, height: 0 };
    return mod.is_palm_by_pointer(e);
}

/**
 * 结束（提交）当前进行中的笔画。
 * 用于手掌落地、多点触控接管等“状态被抢占”的场景：先把已画内容提交进历史，
 * 而不是直接丢弃 currentStroke（#15-1）。
 */
async function main_finish_active_stroke() {
    if (!state.isDrawing) return;
    state.isDrawing = false;
    state.strokePointerId = null;
    main_hide_drawing_mode();
    await main_submit_stroke();
}

function main_show_palm_eraser_hint() {
    if (!dom.palmEraserHint) return;
    dom.palmEraserHint.classList.add('active');
}

function main_hide_palm_eraser_hint() {
    if (!dom.palmEraserHint) return;
    dom.palmEraserHint.classList.remove('active');
}

function main_update_palm_eraser_hint(clientX, clientY, size) {
    if (!dom.palmEraserHint) return;
    const rect = main_fetch_cached_canvas_rect();
    const x = clientX - rect.left;
    const y = clientY - rect.top;
    const visualSize = size * main_fetch_safe_scale();
    dom.palmEraserHint.style.width = `${visualSize}px`;
    dom.palmEraserHint.style.height = `${visualSize}px`;
    dom.palmEraserHint.style.left = `${x}px`;
    dom.palmEraserHint.style.top = `${y}px`;
    dom.palmEraserHint.style.transform = 'translate(-50%, -50%)';
}

let _palmSession = null;
function main_get_palm_session() {
    if (!_palmSession && window.__palmEraser) {
        _palmSession = new window.__palmEraser.PalmEraserSession({
            defaultEraserSize: DRAW_CONFIG.palmEraserSize,
            getCanvasRect: () => dom.canvasWrapper.getBoundingClientRect(),
            getScale: main_fetch_safe_scale,
            showHint: main_show_palm_eraser_hint,
            updateHint: main_update_palm_eraser_hint,
            hideHint: main_hide_palm_eraser_hint,
            saveStrokePoint: (fromX, fromY, toX, toY) => main_save_stroke_point(fromX, fromY, toX, toY),
            submitStroke: () => main_submit_stroke(),
            onSessionStart(stroke, session) {
                state.isPalmErasing = true;
                state.savedDrawMode = state.drawMode;
                state.drawMode = 'eraser';
                state.palmEraserSize = session.palmEraserSize;
                state.currentStroke = stroke;
                state.isDrawing = true;
                main_start_drawing_mode();
                state.cachedDrawType = 'erase';
                state.cachedDrawColor = '#000000';
                state.cachedDrawLineWidth = session.palmEraserSize / main_fetch_safe_scale();
                batchDrawManager.eraserShape = 'square';
                // 手掌擦除同样接入 WGPU 实时预览接管（draw/erase 同一 sink 协议）
                main_install_preview_sink();
                batchDrawManager.batch_draw_init_start();
            },
            createCommand: (fromX, fromY, toX, toY) => {
                batchDrawManager.batch_draw_create_command(
                    state.cachedDrawType, fromX, fromY, toX, toY,
                    state.cachedDrawColor, state.cachedDrawLineWidth, null
                );
            },
            onSessionEnd() {
                state.isPalmErasing = false;
                state.isDrawing = false;
                state.strokePointerId = null;
                main_hide_drawing_mode();
                state.drawMode = state.savedDrawMode || 'move';
                state.savedDrawMode = null;
                state.currentStroke = null;
            }
        });
    }
    return _palmSession;
}

function main_start_palm_erase(clientX, clientY, eraserWidth, sourceIds) {
    const session = main_get_palm_session();
    if (session) session.start(clientX, clientY, eraserWidth, sourceIds);
}

function main_update_palm_erase(clientX, clientY) {
    if (_palmSession) _palmSession.update(clientX, clientY);
}

async function main_end_palm_erase() {
    if (_palmSession) await _palmSession.end();
}

function main_flush_last_segment(clientX, clientY) {
    if (!state.drawCanvasRect) return;
    const invScale = state.cachedInvScale;
    const x = (clientX - state.drawCanvasRect.left) * invScale;
    const y = (clientY - state.drawCanvasRect.top) * invScale;
    const dx = x - state.lastX;
    const dy = y - state.lastY;
    if (dx !== 0 || dy !== 0) {
        main_save_stroke_point(state.lastX, state.lastY, x, y);
        batchDrawManager.batch_draw_create_command(
            state.cachedDrawType,
            state.lastX,
            state.lastY,
            x,
            y,
            state.cachedDrawColor,
            state.cachedDrawLineWidth,
            state.currentPressure
        );
        state.lastX = x;
        state.lastY = y;
    }
}

function main_handle_wheel(e) {
    if (window.tileRenderer) window.tileRenderer.cancel_idle_shrink();
    // 步长随滚动增量自适应：鼠标滚轮每格 ≈0.1（与原固定步长一致），
    // 触控板的高频小增量事件获得细腻的渐进缩放而非跳变
    const step = Math.min(0.1, Math.max(0.01, Math.abs(e.deltaY) * 0.001));
    const delta = e.deltaY > 0 ? -step : step;
    const maxScale = DRAW_CONFIG.maxScaleImage;
    const newScale = Math.max(DRAW_CONFIG.minScale, Math.min(maxScale, state.scale + delta));
    
    if (newScale !== state.scale) {
        const containerRect = main_fetch_cached_canvas_rect();
        const mouseX = e.clientX - containerRect.left;
        const mouseY = e.clientY - containerRect.top;
        
        const scaleRatio = newScale / state.scale;
        const targetX = mouseX - (mouseX - state.canvasX) * scaleRatio;
        const targetY = mouseY - (mouseY - state.canvasY) * scaleRatio;
        
        state.scale = newScale;
        state.canvasX = targetX;
        state.canvasY = targetY;
        
        // 标记缩放进行中，抑制 main_update_transform_schedule 中逐帧 DPR 更新
        state.isZooming = true;
        if (zoom_complete_timer_id !== null) {
            clearTimeout(zoom_complete_timer_id);
        }
        
        // wheel 缩放期间启用 GPU 合成层
        dom.canvasWrapper.style.willChange = 'transform';
        
        main_update_move_bound();
        main_update_canvas_position();
        // 连续缩放用 RAF 直写 transform，避免 CSS transition 每 tick 重算
        main_update_transform_schedule(state.canvasX, state.canvasY, state.scale);
        
        main_update_eraser_hint_size();
        if (window.tileRenderer) window.tileRenderer.mark_visible();
        
        // wheel 滚动停稳后缓动归位，防抖 150ms
        if (wheel_smooth_timer_id !== null) clearTimeout(wheel_smooth_timer_id);
        wheel_smooth_timer_id = setTimeout(() => {
            wheel_smooth_timer_id = null;
            state.isZooming = false;
            main_update_canvas_transform_smooth(state.canvasX, state.canvasY, state.scale, 150);
        }, 150);
    }
}

function main_update_canvas_transform() {
    if (last_canvas_transform.x === state.canvasX && 
        last_canvas_transform.y === state.canvasY && 
        last_canvas_transform.scale === state.scale) {
        return;
    }
    
    const scaleChanged = last_canvas_transform.scale !== state.scale;
    last_canvas_transform.x = state.canvasX;
    last_canvas_transform.y = state.canvasY;
    last_canvas_transform.scale = state.scale;
    
    main_wgpu_expand_visible();
    dom.canvasWrapper.style.transform = 'translate3d(' + state.canvasX + 'px, ' + state.canvasY + 'px, 0) scale(' + state.scale + ')';

    // 仅 scale 变化时更新 tile DPR（平移/惯性期间跳过冗余调用）
    if (scaleChanged && window.tileRenderer) {
        window.tileRenderer.update_visible_tile_dpr(state.scale, false, true);
    }
    if (window.batchDrawManager) {
        window.batchDrawManager.update_overlay_dpr(state.scale);
    }
}

function main_update_canvas_transform_smooth(targetX, targetY, targetScale, duration = 200) {
    if (currentAnimationId !== null) {
        clearTimeout(currentAnimationId);
        currentAnimationId = null;
    }
    
    state.canvasX = targetX;
    state.canvasY = targetY;
    state.scale = targetScale;
    
    main_update_move_bound();
    main_update_canvas_position();
    
    last_canvas_transform.x = state.canvasX;
    last_canvas_transform.y = state.canvasY;
    last_canvas_transform.scale = state.scale;
    
    main_wgpu_expand_visible();
    dom.canvasWrapper.style.transitionDuration = duration + 'ms';
    dom.canvasWrapper.classList.add('smooth-transform');
    dom.canvasWrapper.style.transform = 'translate3d(' + state.canvasX + 'px, ' + state.canvasY + 'px, 0) scale(' + state.scale + ')';

    // 更新瓦片与覆盖层（内部有 hysteresis 保护，不会冗余重建）
    if (window.tileRenderer) {
        window.tileRenderer.mark_visible();
        window.tileRenderer.update_visible_tile_dpr(state.scale, false, true);
    }
    if (window.batchDrawManager) {
        window.batchDrawManager.update_overlay_dpr(state.scale);
    }
    // WebGPU 接管批注层时同步视图（与瓦片 DPR 更新同点触发）
    main_wgpu_sync_view();

    currentAnimationId = setTimeout(() => {
        currentAnimationId = null;
        dom.canvasWrapper.classList.remove('smooth-transform');
        dom.canvasWrapper.style.transitionDuration = '';
        dom.canvasWrapper.style.willChange = '';
    }, duration);
}

// 撤销功能 - 混合方案：路径记录 + ImageData 压缩
function main_start_stroke(type, eraserShape) {
    const invScale = 1 / main_fetch_safe_scale();
    const baseEraserSize = DRAW_CONFIG.eraserSize * invScale;
    state.currentStroke = {
        type: type,
        points: [],
        color: type === 'draw' ? DRAW_CONFIG.penColor : '#000000',
        lineWidth: (type === 'draw' ? DRAW_CONFIG.penWidth : DRAW_CONFIG.eraserSize) * invScale,
        eraserSize: baseEraserSize,
        eraserSizeRaw: DRAW_CONFIG.eraserSize,
        eraserShape: eraserShape || 'square',
        scale: state.scale,
        bounds: {
            minX: Infinity,
            minY: Infinity,
            maxX: -Infinity,
            maxY: -Infinity
        },
        variableWidths: []
    };
    
    state.currentPressure = 0.5;

    state.cachedDrawType = type;
    state.cachedDrawColor = type === 'draw' ? DRAW_CONFIG.penColor : '#000000';
    const startScale = main_fetch_safe_scale();
    state.cachedDrawLineWidth = type === 'draw' ? DRAW_CONFIG.penWidth / startScale : DRAW_CONFIG.eraserSize / startScale;
    
    batchDrawManager.eraserShape = state.currentStroke.eraserShape;
    // WebGPU 接管批注层时，本笔实时预览改走 GPU 预览表面（sink）；
    // 需先于 init_start 安装——init_start 据此隐藏/显示 Canvas2D overlay
    main_install_preview_sink();
    batchDrawManager.batch_draw_init_start();
}

function main_save_stroke_point(fromX, fromY, toX, toY) {
    const stroke = state.currentStroke;
    if (!stroke) return;
    
    const bounds = stroke.bounds;
    if (fromX < bounds.minX) bounds.minX = fromX;
    if (toX < bounds.minX) bounds.minX = toX;
    if (fromY < bounds.minY) bounds.minY = fromY;
    if (toY < bounds.minY) bounds.minY = toY;
    if (fromX > bounds.maxX) bounds.maxX = fromX;
    if (toX > bounds.maxX) bounds.maxX = toX;
    if (fromY > bounds.maxY) bounds.maxY = fromY;
    if (toY > bounds.maxY) bounds.maxY = toY;
    
    let currentWidth = stroke.lineWidth;
    const currentScale = main_fetch_safe_scale();
    
    if (stroke.type === 'draw') {
        state.cachedDrawLineWidth = DRAW_CONFIG.penWidth / currentScale;
    } else if (stroke.type === 'erase') {
        state.cachedDrawLineWidth = DRAW_CONFIG.eraserSize / currentScale;
    }
    
    stroke.variableWidths.push(currentWidth);
    
    const points = stroke.points;
    points.push({ fromX, fromY, toX, toY });
}

async function main_submit_stroke() {
    if (state.currentStroke && state.currentStroke.points.length > 0) {
        // 停顿必须在 flush 之前量（见 batch_draw_apply_real_feel_tail）
        const tail_pause = performance.now() - (batchDrawManager._last_point_time || 0);
        // 强制刷新待处理命令，确保 _storedWidths 包含所有段的线宽
        batchDrawManager.batch_draw_handle_flush();
        // 真实笔感：收笔包络必须赶在下面接管 _storedWidths 之前
        batchDrawManager.batch_draw_apply_real_feel_tail?.(tail_pause);
        // 真实笔感开启时不再叠 limited 模式的尾部重算：两者都改尾宽会双重收缩
        const penMode = window.get_pen_effect_mode ? window.get_pen_effect_mode() : 'off';
        if (penMode === 'limited' && !batchDrawManager._realFeelState
            && batchDrawManager._storedWidths.length > 0) {
            const baseW = state.currentStroke.lineWidth || DRAW_CONFIG.penWidth || 5;
            batchDrawManager._apply_speed_taper(batchDrawManager._storedWidths, state.currentStroke.points, baseW);
        }
        // 捕获实时绘制的逐段宽度，确保 Canvas2D / WGPU 离线渲染与实时预览一致
        const storedWidths = batchDrawManager._storedWidths;
        if (storedWidths && storedWidths.length === state.currentStroke.points.length) {
            state.currentStroke.storedWidths = [...storedWidths];
        } else if (DRAW_CONFIG.penRealFeelEnabled && storedWidths?.length) {
            console.warn('[真实笔感] storedWidths 与 points 长度不一致，成品回退压力宽度',
                storedWidths.length, state.currentStroke.points.length);
        }
        
        const halfWidth = Math.max(state.currentStroke.lineWidth || 5, state.currentStroke.eraserSize || 5) / 2;
        const strokeBounds = state.currentStroke && state.currentStroke.bounds
            ? {
                minX: state.currentStroke.bounds.minX - halfWidth,
                minY: state.currentStroke.bounds.minY - halfWidth,
                maxX: state.currentStroke.bounds.maxX + halfWidth,
                maxY: state.currentStroke.bounds.maxY + halfWidth
            } : null;
        
        const cmd = new DrawCommand({
            stroke: state.currentStroke,
            strokeHistoryRef: state.strokeHistory,
            redrawFn: () => main_render_all_strokes(strokeBounds)
        });
        await history_execute_command(cmd, false);

        if (state.currentStroke.type === 'erase') {
            // WebGPU 接管时走后端渲染（不依赖 tileRenderer 是否已初始化）
            if (main_wgpu_bypasses_tiles() || (DRAW_CONFIG.annotationBackend === 'webgpu' && typeof navigator !== 'undefined' && !!navigator.gpu)) {
                const backend = main_get_render_backend();
                await backend.init();
                const core = backend && backend.core;
                let ok = false;
                if (core && typeof core.add_stroke === 'function') {
                    const vr = typeof main_fetch_visible_rect === 'function' ? main_fetch_visible_rect() : null;
                    ok = await core.add_stroke(state.currentStroke, {
                        canvasX: state.canvasX,
                        canvasY: state.canvasY,
                        scale: state.scale,
                        visibleRect: vr ? { x: vr.x, y: vr.y, width: vr.width, height: vr.height, padding: 0 } : undefined,
                        space: 'canvas',
                    });
                } else {
                    ok = await main_wgpu_render_all(strokeBounds);
                }
                if (!ok && window.tileRenderer) {
                    await main_render_all_strokes(strokeBounds);
                }
            } else if (window.tileRenderer) {
                await main_render_all_strokes(strokeBounds);
            }
        } else {
            // WGPU 配置下先让调度器决策/初始化：未决策时 main_wgpu_bypasses_tiles()
            // 为 false，旧代码会误走瓦片路径；而 WGPU 模式下 init.js 跳过 init_tiles，
            // tileRenderer.add_stroke 读到未初始化的 info.rect → 抛异常（首个批注笔
            // 画在提交后丢渲染，输入状态被污染，用户观感即「卡死」）。
            const wantsWebgpu = DRAW_CONFIG.annotationBackend === 'webgpu'
                && typeof navigator !== 'undefined' && !!navigator.gpu;
            if (wantsWebgpu || main_wgpu_bypasses_tiles()) {
                // WebGPU 接管：增量绘制（与 Canvas2D add_stroke 一致），仅追加新笔画到受影响瓦片
                const backend = main_get_render_backend();
                await backend.init();
                const core = backend && backend.core;
                let ok = false;
                if (core && typeof core.add_stroke === 'function') {
                    const vr = typeof main_fetch_visible_rect === 'function' ? main_fetch_visible_rect() : null;
                    ok = await core.add_stroke(state.currentStroke, {
                        canvasX: state.canvasX,
                        canvasY: state.canvasY,
                        scale: state.scale,
                        visibleRect: vr ? { x: vr.x, y: vr.y, width: vr.width, height: vr.height, padding: 0 } : undefined,
                        space: 'canvas',
                    });
                } else {
                    ok = await main_wgpu_render_all(strokeBounds);
                }
                if (!ok && window.tileRenderer) {
                    await window.tileRenderer.add_stroke(state.currentStroke);
                }
            } else if (window.tileRenderer) {
                await window.tileRenderer.add_stroke(state.currentStroke);
            }
        }

        if (history_validate_compact()) {
            main_init_compact();
        }
    }
    state.currentStroke = null;
    state.strokePointerId = null;

    await batchDrawManager.batch_draw_handle_end();

    batchDrawManager.batch_draw_delete_all();
}

async function main_render_all_strokes(bounds) {
    // 渲染后端调度：WebGPU 接管时整屏批注由 GPU 画布绘制，跳过瓦片重建（避免双绘）；
    // Canvas2D 时由调度器委派既有瓦片管线（bounds 局部重绘优化原样透传）。
    if (await main_wgpu_render_all(bounds)) return;
    return main_render_tiles(bounds);
}

/** 既有瓦片全量/局部重绘（原 main_render_all_strokes 主体，逐字保留） */
async function main_render_tiles(bounds) {
    main_reset_context_state();
    const tr = window.tileRenderer;
    if (!tr) return;

    if (state.strokeHistory.length === 0 && !state.baseImageObj) {
        tr.mark_strokes_changed();
        tr.for_each((info) => {
            const ctx = info.ctx;
            const dpr = info.dpr;
            ctx.save();
            ctx.setTransform(dpr, 0, 0, dpr, -info.rect.x * dpr, -info.rect.y * dpr);
            ctx.clearRect(info.rect.x, info.rect.y, info.rect.width, info.rect.height);
            ctx.restore();
        });
        tr.dirty.clear();
        return;
    }

    tr.mark_strokes_changed();

    if (bounds && isFinite(bounds.minX) && isFinite(bounds.minY) &&
                  isFinite(bounds.maxX) && isFinite(bounds.maxY)) {
        const infos = tr.infos_for_segment(
            bounds.minX, bounds.minY,
            bounds.maxX, bounds.maxY
        );
        for (const info of infos) {
            tr.dirty.add(info.key);
        }
    } else {
        tr.mark_all();
    }

    tr.rebuild_all();
}

function get_pen_effect_mode() { return getPenEffectMode(); }
window.get_pen_effect_mode = get_pen_effect_mode;

function main_reset_context_state() { resetContextState(); }
window.main_reset_context_state = main_reset_context_state;

// 注：原 main_update_context_state / window 导出无任何调用方，已移除

/**
 * 按原始顺序逐个绘制笔画：draw/comment 用 source-over，erase 用 destination-out
 * @param {CanvasRenderingContext2D} ctx
 * @param {Array} strokes - 笔画数组
 */
async function main_render_strokes_to_context(ctx, strokes) {
    // WebGPU 接管批注层时：入口改为 no-op，保证 tile 路径不被再次触发（不双绘）
    if (main_wgpu_bypasses_tiles()) return false;
    return renderStrokesToContext(ctx, strokes, {
        renderScale: main_fetch_safe_scale(),
        penManager: realPenManager
    });
}
window.main_render_strokes_to_context = main_render_strokes_to_context;

function main_init_compact() { historyCompactor.initCompaction(); }

async function main_handle_undo() {
    // 双图对照模式：撤销**完全**由对照管理器吸收（单图历史零影响）。
    // 注意不能用 handle_undo() 的返回值做穿透判断：活动窗格无可撤销笔画时它返回
    // false，若据此落到单图 history_handle_undo，会把底层图片的笔画撤掉——而
    // sourceDataStore 仍保留旧记录，切换图片再切回时笔画又「回流」出现（回流异常根因）。
    if (main_compare_active()) {
        compareManager.handle_undo();
        return;
    }
    historyCompactor.cancelCompaction();
    state.baseImageLoadId++;
    state.compactSnapshotId = (state.compactSnapshotId || 0) + 1;
    realPenManager.invalidate_cache();
    await history_handle_undo();
    console.log('撤销操作');
}

function main_update_history_button_status() {
    dom.btnUndo.disabled = !history_validate_undo();
}

// 清空画布
function main_delete_draw_canvas() {
    if (window.tileRenderer) {
        window.tileRenderer.destroy_all();
        // WebGPU 接管批注层时不重建瓦片（由 GPU 画布接管清空后的绘制）
        if (!main_wgpu_bypasses_tiles()) {
            window.tileRenderer.init_tiles(dom.canvasWrapper);
        }
    }
    if (window.batchDrawManager) {
        window.batchDrawManager.clear_overlay();
    }
    main_reset_context_state();
}

async function main_delete_all_drawings() {
    if (state.strokeHistory.length === 0 && !state.baseImageObj) return;
    
    const cmd = new ClearCommand({
        savedStrokeHistory: [...state.strokeHistory],
        savedBaseImageURL: state.baseImageURL,
        strokeHistoryRef: state.strokeHistory,
        baseImageURLRef: { get value() { return state.baseImageURL; }, set value(v) { state.baseImageURL = v; } },
        baseImageObjRef: { get value() { return state.baseImageObj; }, set value(v) { state.baseImageObj = v; } },
        redrawFn: () => main_render_all_strokes(),
        loadBaseImageFn: (url) => main_load_base_image(url)
    });
    await history_execute_command(cmd);
    
    main_delete_draw_canvas();
    
    if (currentSourceId) {
        main_save_current_source_data();
    }
    
    if (state.drawMode === 'eraser') {
        main_update_mode('comment');
    }
    
    console.log('清空所有批注');
}

function main_load_base_image(url) {
    const loadId = ++state.baseImageLoadId;
    const img = new Image();
    img.onload = () => {
        if (loadId === state.baseImageLoadId) {
            state.baseImageObj = img;
            if (window.tileRenderer) window.tileRenderer.mark_all();
            main_render_all_strokes();
        }
    };
    img.onerror = () => {
        console.error('base image 加载失败:', url ? url.substring(0, 50) + '...' : 'null');
        if (loadId === state.baseImageLoadId) {
            state.baseImageObj = null;
            if (window.tileRenderer) window.tileRenderer.mark_all();
            main_render_all_strokes();
        }
    };
    img.src = url;
}

// ===== 导出 GPU 读回（拍照合成 / 历史压缩，2026-12-14 全量迁移·导出项） =====
// WebGPU 接管批注层时瓦片被 bypass（无内容）：导出改由 wgpu-renderer 的 GPU 读回
// 产出批注位图。读回渲染器与交互表面**完全隔离**：
//  - headless：只用一根画布桩满足 create_wgpu_renderer 的 getContext 契约——一次性
//    读回路径只碰 device 自建的纹理 / buffer，绝不 configure 任何真实画布上下文
//    （与活体表面零共享，不可能出现「双 renderer 配置同一 canvas context」的冲突）；
//  - 懒创建 + 会话复用：首次导出才动态 import wgpu-renderer.js（Canvas2D 回退路径
//    因此零 wgpu 模块加载，与调度器接入层同策略）；
//  - 一次性路径（opts.strokes 为数组）自行离屏渲染：透明底、任意目标尺寸；累积纹理
//    读回（无 strokes）在本渲染器上恒为空，直接返回 null 交调度器回落旧算法助手。
// ---------- 拍照合成/历史压缩导出 GPU 读回 ---------- 开始
/** wgpu-renderer 模块的动态 import（Canvas2D 路径零加载；抽取测试可直接求值本块） */
const importWgpuRenderer = () => import('./modules/canvas/wgpu/wgpu-renderer.js');

let exportReadbackRenderer = null;   // 读回渲染器（headless，懒创建，会话复用）

/** 读回渲染器的画布桩：只满足 create_wgpu_renderer 的 getContext 契约 */
function main_create_export_canvas_stub() {
    return {
        width: 0,
        height: 0,
        getContext: () => ({ configure() {}, unconfigure() {} }),
    };
}

/**
 * 导出用的几何 / 视图选项。几何项与 wgpu-integration.geometry_options 同源（同一份
 * DRAW_CONFIG）；视图缩放 / 偏移恒为 0 —— 与 Canvas2D 拍照 / 压缩「画布坐标 →
 * 离屏物理像素」的语义一致（瓦片与 imageElement 都在画布坐标上合成，不含
 * canvasWrapper 的 CSS transform）。
 * @returns {Object} renderOptions（lineCap/lineJoin 由渲染器默认圆头补全）
 */
function main_fetch_export_render_options() {
    const cfg = DRAW_CONFIG;
    return {
        penEffectMode: cfg.penEffectMode,
        penMinWidthRatio: cfg.penMinWidthRatio,
        penWidth: cfg.penWidth,
        eraserSize: cfg.eraserSize,
        penColor: cfg.penColor,
        scale: 1,
        offsetX: 0,
        offsetY: 0,
    };
}

/** 懒创建读回渲染器（navigator.gpu 缺失 → null，由调用方回落旧算法） */
async function main_get_export_readback_renderer() {
    if (exportReadbackRenderer && !exportReadbackRenderer.destroyed) return exportReadbackRenderer;
    const { create_wgpu_renderer } = await importWgpuRenderer();
    const renderer = create_wgpu_renderer(main_create_export_canvas_stub());
    if (!renderer || renderer.available === false) return null;
    exportReadbackRenderer = renderer;
    return renderer;
}

/**
 * 注入给 WebGPU 后端的 GPU 读回助手（调度器创建处注入，优先于旧算法助手）。
 * 一次性离屏渲染 opts.strokes → PNG data URL；读回渲染器的 dpr 按目标物理尺寸
 * （width / canvasW）重算，笔画粗细与 Canvas2D 离屏栅格化同比例。
 * @param {Object} [opts] - { strokes, width, height, renderOptions }
 * @returns {Promise<string|null>} PNG data URL；无 strokes / 设备不可用 → null
 *          （由 webgpu-backend.export_image 回落旧算法栅格化助手）
 */
async function main_readback_annotation_png(opts = {}) {
    if (!Array.isArray(opts.strokes)) return null;   // 累积纹理读回：headless 渲染器无内容
    const cfg = DRAW_CONFIG;
    const canvasW = Math.max(1, Number(cfg.canvasW) || 1);
    const canvasH = Math.max(1, Number(cfg.canvasH) || 1);
    const width = (Number.isFinite(opts.width) && opts.width >= 1)
        ? Math.floor(opts.width) : canvasW * (Number(cfg.dpr) || 1);
    const height = (Number.isFinite(opts.height) && opts.height >= 1)
        ? Math.floor(opts.height) : canvasH * (Number(cfg.dpr) || 1);
    const renderer = await main_get_export_readback_renderer();
    if (!renderer) return null;
    renderer.resize(canvasW, canvasH, width / canvasW);   // uniform.dpr_scale.x = 目标 dpr
    const renderOptions = Object.assign(
        main_fetch_export_render_options(), opts.renderOptions || {});
    return renderer.readback_png({ strokes: opts.strokes, width, height, renderOptions });
}

/**
 * 把笔画历史按「连续同类型」切分为 run（与 wgpu-integration.split_stroke_runs 同语义；
 * 本地副本避免 main.js 静态引入 wgpu 模块，保住 Canvas2D 路径零加载）。
 * @param {Array<Object>} strokes
 * @returns {Array<{kind:'draw'|'erase', strokes:Array<Object>}>}
 */
function main_split_export_runs(strokes) {
    const runs = [];
    if (!Array.isArray(strokes)) return runs;
    let current = null;
    for (const stroke of strokes) {
        if (!stroke || typeof stroke !== 'object') continue;
        const kind = stroke.type === 'erase' ? 'erase' : 'draw';
        if (!current || current.kind !== kind) {
            current = { kind, strokes: [] };
            runs.push(current);
        }
        current.strokes.push(stroke);
    }
    return runs;
}

/** data URL → HTMLImageElement（导出 PNG 叠放用）；解码失败 resolve(null) 交调用方回落 */
function main_load_image_for_export(src) {
    return new Promise((resolve) => {
        const img = new Image();
        img.onload = () => resolve(img);
        img.onerror = () => resolve(null);
        img.src = src;
    });
}

/**
 * 把批注层合成进拍照离屏画布（mergedCtx 里已有底色 / 图片）。
 * 批注层单独合成在一张**透明**离屏画布上——与瓦片语义一致：erase 段 destination-out
 * 只擦笔迹、不擦底图（瓦片本身就是透明层，叠在图片之上），完成后整张 source-over
 * 叠进 mergedCtx。逐 run 合成，draw 段与 erase 段的语义分派：
 *  - draw 段：走调度器 export_image（WebGPU 接管 = GPU 一次性读回；Canvas2D 后端 /
 *    读回失败 = 旧算法栅格化助手），PNG 以 source-over 叠放；
 *  - erase 段：旧算法栅格化直接落透明层（destination-out 擦掉已叠上的笔迹）——GPU
 *    一次性路径是透明底、erase 无对象可擦，两者语义不等价；逐 run 保序也顺带修复了
 *    「一次性路径先画全部 draw 再统一擦」在交错历史下的错序。
 * 收尾恢复 source-over（ctx 来自离屏画布池，不得把 destination-out 泄漏给下一位）。
 * @param {CanvasRenderingContext2D} mergedCtx - 拍照离屏上下文（已有底色 / 图片）
 * @param {Array<Object>} strokes - 笔画历史
 * @returns {Promise<boolean>} 是否合成了任何内容
 */
async function main_compose_annotation_strokes(mergedCtx, strokes) {
    const runs = main_split_export_runs(strokes);
    if (runs.length === 0) return false;
    const W = DRAW_CONFIG.canvasW;
    const H = DRAW_CONFIG.canvasH;
    const layer = main_fetch_offscreen_canvas();
    const ctx = layer.ctx;
    ctx.clearRect(0, 0, W, H);   // 重复使用时可能带有影子画布的 alpha 残留（例如被擦除区域）
    let composed = false;

    // WGPU/后端优先：整表一次性导出（保留 draw/erase 交错顺序与 destination-out 语义），
    // 在透明离屏上渲染后再叠到照片上，避免擦除穿透到底图。
    try {
        const url = await main_get_render_backend().export_image({
            strokes,
            width: layer.canvas.width,
            height: layer.canvas.height,
            renderOptions: main_fetch_export_render_options(),
        });
        const img = url ? await main_load_image_for_export(url) : null;
        if (img) {
            ctx.globalCompositeOperation = 'source-over';
            ctx.drawImage(img, 0, 0, W, H);
            composed = true;
        }
    } catch (err) { /* 回退到逐 run 旧路径 */ }

    if (!composed) {
        for (const run of runs) {
            if (run.kind === 'erase') {
                // erase 段：destination-out 只擦掉已经积的笔迹层历史，不动背景照片
                await renderStrokesToContext(ctx, run.strokes, { penManager: realPenManager });
                composed = true;
                continue;
            }
            let url = null;
            try {
                url = await main_get_render_backend().export_image({
                    strokes: run.strokes,
                    width: layer.canvas.width,
                    height: layer.canvas.height,
                    renderOptions: main_fetch_export_render_options(),
                });
            } catch (err) { url = null; }
            const img = url ? await main_load_image_for_export(url) : null;
            if (img) {
                ctx.globalCompositeOperation = 'source-over';   // 上一轮可能是 erase
                ctx.drawImage(img, 0, 0, W, H);
            } else {
                await renderStrokesToContext(ctx, run.strokes, { penManager: realPenManager });
            }
            composed = true;
        }
    }

    ctx.globalCompositeOperation = 'source-over';   // 防止残留状态被复用，还原合成模式
    if (composed) {
        mergedCtx.globalCompositeOperation = 'source-over';
        mergedCtx.drawImage(layer.canvas, 0, 0, W, H);
    }
    main_release_offscreen_canvas(layer);
    return composed;
}

/** 瓦片合成（拍照 Canvas2D 路径；循环体逐字保留自原 main_save_merged_canvas） */
function main_compose_tiles_to_context(ctx) {
    const tr = window.tileRenderer;
    if (!tr) return;
    for (const info of tr.tileInfos) {
        if (info.canvas) {
            ctx.drawImage(
                info.canvas,
                0, 0,
                info.canvas.width, info.canvas.height,
                info.rect.x, info.rect.y,
                info.rect.width, info.rect.height
            );
        }
    }
}
// ---------- 拍照合成/历史压缩导出 GPU 读回 ---------- 结束

// 拍照/切换回摄像头/保存画布截图
function main_save_photo() {
    // 双图对照模式：拍照对活动窗格单独保存（复用离屏池 + 窗格调度器读取）
    if (main_compare_active()) {
        main_compare_handle_photo();
        return;
    }
    if (state.isCameraOpen) {
        main_save_camera_image();
        return;
    }

    // 从图片源切换回摄像头：优先打开摄像头（利用用户手势瞬态激活），再切换源
    if (state.currentImageIndex >= 0) {
        (async () => {
            try {
                // 1. 先尝试打开摄像头（此时用户手势激活尚未过期）
                if (!state.isCameraOpen) {
                    await main_update_camera_state(true);
                }
                // 2. 摄像头已打开，清理旧源状态
                // 注意：main_update_camera_state 已通过 main_save_current_source_data + main_update_source('cam')
                // 完成源保存和切换，此处只需清理额外 UI 状态
                state.currentImageIndex = -1;
                state.currentImage = null;
                main_delete_image_layer();
                main_delete_draw_canvas();
                // 補全量重繪：open() → updateSource('cam') 已把 cam 記錄筆跡載入 live
                // 並渲染，但本流程在其後 delete_draw_canvas 銷毀了瓦片（Canvas2D），
                // 不補繪 = 返回攝像頭後既有批注不顯示（用戶視角「打開攝像頭批注丟失」）。
                await main_render_all_strokes();
                main_update_sidebar_selection();
                main_update_photo_button_state();
            } catch (error) {
                console.error('返回摄像头失败:', error?.name, error?.message);
                if (error.name === 'NotFoundError' || error.name === 'DevicesNotFoundError') {
                    main_show_no_camera_message(window.i18n?.format_translate('camera.notDetected') || '未检测到摄像头');
                } else if (error.name === 'NotAllowedError' || error.name === 'PermissionDeniedError') {
                    main_show_no_camera_message(window.i18n?.format_translate('camera.noPermission') || '无摄像头权限');
                } else if (error.name !== 'AbortError') {
                    main_show_no_camera_message(window.i18n?.format_translate('camera.initFailed') || '摄像头初始化失败');
                }
            }
        })();
        return;
    }

    // 无摄像头/图片/文档源时：保存画布截图
    main_save_merged_canvas().catch((err) => console.error('保存画布截图失败:', err));
}

async function main_save_merged_canvas() {
    console.log('执行拍照功能');
    const offscreen = main_fetch_offscreen_canvas();
    const mergedCtx = offscreen.ctx;

    mergedCtx.fillStyle = DRAW_CONFIG.canvasBgColor;
    mergedCtx.fillRect(0, 0, DRAW_CONFIG.canvasW, DRAW_CONFIG.canvasH);

    if (dom.imageElement.src) {
        mergedCtx.drawImage(dom.imageElement,
            parseFloat(dom.imageElement.style.left) || 0,
            parseFloat(dom.imageElement.style.top) || 0,
            parseFloat(dom.imageElement.style.width) || DRAW_CONFIG.canvasW,
            parseFloat(dom.imageElement.style.height) || DRAW_CONFIG.canvasH
        );
    }
    if (main_wgpu_bypasses_tiles()) {
        // WebGPU 接管：瓦片无内容（bypass），批注层改走 GPU 读回合成
        // （draw 段 GPU 一次性读回 / erase 段旧算法 destination-out，见上方区块注释）
        await main_compose_annotation_strokes(mergedCtx, state.strokeHistory);
    } else {
        // Canvas2D 路径：瓦片合成，与改造前逐字一致
        main_compose_tiles_to_context(mergedCtx);
    }

    const link = document.createElement('a');
    link.download = `photo_${Date.now()}.png`;
    link.href = offscreen.canvas.toDataURL('image/png');
    link.click();

    main_release_offscreen_canvas(offscreen);
}

function main_update_photo_button_state() {
    cameraManager.updatePhotoButtonState();
}

// 设置功能
function main_show_settings() {
    const existingPanel = dom.settingsPanel.classList.contains('visible');
    if (existingPanel) {
        main_hide_settings_panel();
    } else {
        main_show_settings_panel();
    }
}

function main_show_settings_panel() {
    main_hide_pen_control_panel();
    
    const panel = dom.settingsPanel;
    const btnRect = dom.btnSettings.getBoundingClientRect();
    const containerRect = document.querySelector('.main-function').getBoundingClientRect();
    
    const panelWidth = 130;
    const panelHeight = panel.offsetHeight || 50;
    
    let left = btnRect.left - containerRect.left + (btnRect.width / 2) - (panelWidth / 2);
    let top = btnRect.top - containerRect.top - panelHeight - 10;
    
    if (left < 10) left = 10;
    if (left + panelWidth > containerRect.width - 10) {
        left = containerRect.width - panelWidth - 10;
    }
    
    if (top < 10) {
        top = btnRect.bottom - containerRect.top + 10;
    }
    
    panel.style.left = `${left}px`;
    panel.style.top = `${top}px`;
    panel.classList.add('visible');

    main_update_settings_controls_state();
}

function main_hide_settings_panel() {
    dom.settingsPanel.classList.remove('visible');
}

function main_update_settings_controls_state() {
    const brightnessRow = dom.settingsPanel?.querySelector('.settings-slider-row:has(#cameraBrightness)');
    const contrastRow = dom.settingsPanel?.querySelector('.settings-slider-row:has(#cameraContrast)');
    const brightnessInput = document.getElementById('cameraBrightness');
    const contrastInput = document.getElementById('cameraContrast');

    const disabled = !state.isCameraOpen;

    if (brightnessRow) {
        brightnessRow.classList.toggle('settings-controls-disabled', disabled);
    }
    if (contrastRow) {
        contrastRow.classList.toggle('settings-controls-disabled', disabled);
    }
    if (brightnessInput) {
        brightnessInput.disabled = disabled;
    }
    if (contrastInput) {
        contrastInput.disabled = disabled;
    }
}

function main_show_settings_window() {
    if (window.__TAURI__) {
        const { invoke } = window.__TAURI__.core;
        invoke('window_show_settings').catch(error => {
            console.error('打开设置窗口失败:', error);
        });
    }
}

// 设置窗口打开时写入的时间戳（settings.js 维护）。自动更新下载完成后，
// 设置窗口开着就让更新页自己显示「立即安装」；否则在主窗口弹确认框。
const SETTINGS_WINDOW_OPENED_KEY = 'viewstage.settingsWindowOpenedAt';
const SETTINGS_WINDOW_TRUST_MS = 30 * 60 * 1000;

function main_settings_window_likely_open() {
    try {
        const opened_at = Number(localStorage.getItem(SETTINGS_WINDOW_OPENED_KEY)) || 0;
        return opened_at > 0 && (Date.now() - opened_at) < SETTINGS_WINDOW_TRUST_MS;
    } catch (_) {
        return false;
    }
}

async function main_prompt_install_update() {
    if (main_settings_window_likely_open()) return;
    const ask = window.__TAURI__?.dialog?.ask;
    if (!ask) return;

    const translate = (key, fallback) => {
        const value = window.i18n?.format_translate(key);
        return (value && value !== key) ? value : fallback;
    };

    try {
        const confirmed = await ask(
            translate('settings.updateReadyPrompt', '新版本已下载完成，是否立即安装？应用将重新启动。'),
            {
                title: translate('settings.updateReadyTitle', '更新已就绪'),
                kind: 'info',
            }
        );
        if (confirmed) await window.autoUpdate?.install();
    } catch (e) {
        console.warn('[auto-update] 安装确认失败:', e);
    }
}

async function main_update_image_rotation(direction) {
    if (state.isCameraOpen) {
        if (direction === 'left') {
            state.cameraRotation = (state.cameraRotation - 90 + 360) % 360;
        } else {
            state.cameraRotation = (state.cameraRotation + 90) % 360;
        }
        main_update_camera_video_style();
        console.log(`摄像头画面已旋转到 ${state.cameraRotation}°`);
        return;
    }
    
    if (!state.currentImage) {
        console.log('没有图片可旋转');
        return;
    }
    
    let rotatedDataUrl;
    
    if (window.__TAURI__) {
        try {
            const { invoke } = window.__TAURI__.core;
            rotatedDataUrl = await invoke('image_update_rotation', { 
                imageData: state.currentImage.src, 
                direction: direction 
            });
            console.log('Rust 图片旋转完成');
        } catch (error) {
            console.error('Rust 图片旋转失败，使用前端降级方案:', error);
            rotatedDataUrl = main_update_image_rotation_fallback(state.currentImage, direction);
        }
    } else {
        rotatedDataUrl = main_update_image_rotation_fallback(state.currentImage, direction);
    }
    
    const rotatedImg = new Image();
    rotatedImg.onload = async () => {
        state.currentImage = rotatedImg;
        
        if (state.currentImageIndex >= 0 && state.currentImageIndex < state.imageList.length) {
            state.imageList[state.currentImageIndex].full = rotatedImg.src;
            state.imageList[state.currentImageIndex].thumbnail = rotatedImg.src;
            state.imageList[state.currentImageIndex].width = rotatedImg.width;
            state.imageList[state.currentImageIndex].height = rotatedImg.height;
            
            main_update_sidebar_content();
        }
        
        main_render_image_centered(rotatedImg);
        console.log(`图片已向${direction === 'left' ? '左' : '右'}旋转`);
    };
    rotatedImg.src = rotatedDataUrl;
}

function main_update_image_rotation_fallback(img, direction) {
    const canvas = document.createElement('canvas');
    const ctx = canvas.getContext('2d');
    
    if (direction === 'left') {
        canvas.width = img.height;
        canvas.height = img.width;
        ctx.translate(canvas.width / 2, canvas.height / 2);
        ctx.rotate(-Math.PI / 2);
        ctx.drawImage(img, -img.width / 2, -img.height / 2);
    } else {
        canvas.width = img.height;
        canvas.height = img.width;
        ctx.translate(canvas.width / 2, canvas.height / 2);
        ctx.rotate(Math.PI / 2);
        ctx.drawImage(img, -img.width / 2, -img.height / 2);
    }
    
    return canvas.toDataURL('image/png');
}

const SIDEBAR_PLACEHOLDER = 'data:image/svg+xml,' + encodeURIComponent('<svg xmlns="http://www.w3.org/2000/svg" width="200" height="113"><rect fill="#2a2a2e" width="200" height="113"/></svg>');

let sidebarObserver = null;

function main_destroy_sidebar_lazy_loader() {
    if (sidebarObserver) {
        sidebarObserver.disconnect();
        sidebarObserver = null;
    }
}

function main_setup_sidebar_lazy_loader(sidebarContent) {
    main_destroy_sidebar_lazy_loader();

    sidebarObserver = new IntersectionObserver((entries) => {
        for (const entry of entries) {
            const item = entry.target;
            const img = item.querySelector('.sidebar-thumbnail');
            if (!img) continue;

            if (entry.isIntersecting) {
                if (img.src === SIDEBAR_PLACEHOLDER) {
                    const index = parseInt(item.dataset.index);
                    const imgData = state.imageList[index];
                    if (imgData && imgData.thumbnail) {
                        img.src = imgData.thumbnail;
                    }
                }
            }
        }
    }, {
        root: sidebarContent,
        rootMargin: '300px 0px'
    });

    sidebarContent.querySelectorAll('.sidebar-image-item').forEach(item => {
        sidebarObserver.observe(item);
    });
}

function main_handle_sidebar_toggle() {
    const existingSidebar = document.querySelector('.sidebar');
    if (existingSidebar) {
        main_hide_sidebar();
    } else {
        main_show_sidebar();
    }
}

/**
 * 幂等绑定侧边栏「导入图片」按钮点击。
 * 按钮由 main_show_sidebar 模板生成；dataset 标记防重复绑定，可安全重入——
 * main_update_sidebar_content 内容更新后也会调用兜底，防任何侧边栏重建
 * 路径遗漏绑定（按钮「点击无反应」的一类成因）。
 */
function main_bind_sidebar_import_button() {
    const btn = document.getElementById('btnImportImageSidebar');
    if (!btn || btn.dataset.importBound === '1') return;
    btn.dataset.importBound = '1';
    btn.addEventListener('click', main_load_image);
}

function main_show_sidebar() {
    const sidebarElement = document.createElement('div');
    sidebarElement.classList.add('sidebar');
    
    const noImagesText = window.i18n?.format_translate('common.noImages') || '暂无图片';
    const imageListText = window.i18n?.format_translate('sidebar.imageList') || '图片列表';
    const importImageText = window.i18n?.format_translate('sidebar.importImage') || '导入图片';
    const deleteText = window.i18n?.format_translate('common.delete') || '删除';
    const collapseText = window.i18n?.format_translate('common.collapse') || '收起';
    
    let imageListHTML = '';
    if (state.imageList.length === 0) {
        imageListHTML = `<div class="sidebar-empty">${noImagesText}</div>`;
    } else {
        state.imageList.forEach((imgData, index) => {
            const isActive = (state.currentImageIndex >= 0 && index === state.currentImageIndex) ? 'active' : '';
            const imageAlt = window.i18n?.format_translate('sidebar.imageAlt', { n: index + 1 }) || `图片${index + 1}`;
            const filterStyle = imgData.captureFilter ? ` style="filter: ${imgData.captureFilter.replace(/"/g, '&quot;')}"` : '';
            imageListHTML += `
                <div class="sidebar-image-item ${isActive}" data-index="${index}">
                    <img src="${imgData.thumbnail}" class="sidebar-thumbnail" alt="${imageAlt}" loading="lazy" width="160" height="120" draggable="false"${filterStyle}>
                    <div class="sidebar-image-actions">
                        <button class="sidebar-btn-delete" title="${deleteText}">✕</button>
                    </div>
                </div>
            `;
        });
    }
    
    sidebarElement.innerHTML = `
        <div class="sidebar-header"><span class="sidebar-header-text">${imageListText}</span></div>
        <div class="sidebar-content">
            ${imageListHTML}
        </div>
        <button class="sidebar-import-btn" id="btnImportImageSidebar">
            ${ThemeManager.theme_fetch_icon('image', { alt: importImageText })}
            ${importImageText}
        </button>
    `;
    dom.canvasContainer.appendChild(sidebarElement);
    
    main_bind_sidebar_import_button();
    
    document.querySelectorAll('.sidebar-image-item').forEach(item => {
        const index = parseInt(item.dataset.index);
        
        item.querySelector('.sidebar-btn-delete')?.addEventListener('click', (e) => {
            e.stopPropagation();
            main_delete_image(index);
        });
        
        item.addEventListener('click', () => main_update_image_selection(index));
    });
    
    const sidebarContent = sidebarElement.querySelector('.sidebar-content');
    if (sidebarContent && state.imageList.length > 0) {
        main_setup_sidebar_lazy_loader(sidebarContent);
    }
    
    const showText = ThemeManager.theme_fetch_toolbar_text();
    dom.btnExpand.innerHTML = `
        ${ThemeManager.theme_fetch_icon('collapse', { alt: collapseText })}
        ${showText ? collapseText : ''}
    `;
    console.log('展开侧边栏');
}

async function main_update_image_selection(index) {
    // 侧边栏图片拖拽收尾后的伴随 click 由拖拽控制器抑制（恰好消费一次，防误触切换）
    if (sidebarImageDrag && sidebarImageDrag.consumeSuppressedClick()) return;
    if (index < 0 || index >= state.imageList.length) return;
    
    if (index === state.currentImageIndex && state.currentImage) {
        (async () => {
            try {
                main_save_current_source_data();
                
                state.currentImageIndex = -1;
                state.currentImage = null;
                // 注意：**不得**把 currentSourceId 置 null——置 null 会让下面的
                // main_update_source('cam') 落入「首源接管」分支（保留现有笔画），
                // 图片的批注会泄漏进摄像头源并被写进 record['cam']（切回摄像头时
                // 图片笔画「回流」重现，且污染摄像头源）。保持 sourceId 绑定走正常
                // 切换分支：保存图片源 → 加载摄像头源记录（无记录则干净默认），
                // 按 sourceId 严格隔离。
                main_delete_image_layer();
                main_delete_draw_canvas();
                
                if (state.isCameraOpen) {
                    await main_update_camera_state(false);
                }
                
                await main_update_source('cam');
                
                if (!state.isCameraOpen) {
                    await main_update_camera_state(true);
                }
                
                main_update_sidebar_selection();
                main_update_photo_button_state();
                console.log('返回摄像头');
            } catch (error) {
                console.error('返回摄像头失败:', error);
            }
        })();
        return;
    }
    
    state.currentImageIndex = index;
    
    // 使用源ID切换源（自动保存当前并加载目标源的数据）
    const imgData = state.imageList[index];
    
    if (!imgData.sourceId) {
        imgData.sourceId = main_create_source_id('pic');
    }
    
    await main_update_source(imgData.sourceId);
    
    const img = new Image();
    img.onload = async () => {
        state.currentImage = img;
        
        if (state.isCameraOpen) {
            await main_update_camera_state(false);
        }
        if (window.__lightAvailable) {
            window.__savedLightState = window.__lightOn;
            main_light_off();
            dom.btnLight.style.display = 'none';
        }
        main_render_image_centered(img);
        
        // 恢复拍摄时的 CSS filter，保证与实际效果一致
        if (imgData.captureFilter) {
            dom.imageElement.style.filter = imgData.captureFilter;
        }
        
        await main_render_all_strokes();
        main_update_sidebar_selection();
        main_update_photo_button_state();
    };
    img.onerror = () => {
        console.error(`加载图片 ${index + 1} 失败`);
    };
    img.src = imgData.full;
    
    console.log(`切换到图片 ${index + 1}`);
}

function main_delete_image(index) {
    if (index < 0 || index >= state.imageList.length) return;
    
    const imgData = state.imageList[index];
    if (imgData.full && imgData.full.startsWith('blob:')) {
        URL.revokeObjectURL(imgData.full);
    }
    if (imgData.thumbnail && imgData.thumbnail.startsWith('blob:')) {
        URL.revokeObjectURL(imgData.thumbnail);
    }
    // 按编号（sourceId）严格隔离：删除图片同时删除其源记录（批注/缩放/位置缓存），
    // 孤儿数据不残留（否则缓存淘汰前一直占用，且与同编号新数据概念混淆）
    if (imgData.sourceId) {
        delete sourceDataStore[imgData.sourceId];
    }
    
    state.imageList.splice(index, 1);
    
    if (state.currentImageIndex === index) {
        if (state.imageList.length > 0) {
            const newIndex = Math.min(index, state.imageList.length - 1);
            state.currentImageIndex = -1;
            main_update_image_selection(newIndex);
        } else {
            state.currentImageIndex = -1;
            state.currentImage = null;
            main_delete_image_layer();
            main_delete_draw_canvas();
            main_update_photo_button_state();
            // 防已删图片的笔画存进孤儿槽 + 源绑定残留：重开摄像头前清空历史与绑定
            // （否则 main_init_camera → updateSource('cam') 落入首源接管分支，
            //  旧笔画被当作 cam 源的首笔保留下来）
            state.strokeHistory = [];
            history_delete_all();
            currentSourceId = null;
            main_init_camera();
        }
    } else if (state.currentImageIndex > index) {
        state.currentImageIndex--;
    }
    
    main_update_sidebar_content();
    console.log(`删除图片 ${index + 1}`);
}

let lastSidebarSelection = -2;

function main_update_sidebar_selection() {
    if (lastSidebarSelection === state.currentImageIndex) return;
    
    const sidebarContent = document.querySelector('.sidebar .sidebar-content');
    if (!sidebarContent) return;
    
    const items = sidebarContent.querySelectorAll('.sidebar-image-item');
    
    if (lastSidebarSelection >= 0 && lastSidebarSelection < items.length) {
        const prevItem = items[lastSidebarSelection];
        prevItem.classList.remove('active');
    }
    
    if (state.currentImageIndex >= 0 && state.currentImageIndex < items.length) {
        const curItem = items[state.currentImageIndex];
        curItem.classList.add('active');
        const curImg = curItem.querySelector('.sidebar-thumbnail');
        if (curImg && curImg.src === SIDEBAR_PLACEHOLDER) {
            const imgData = state.imageList[state.currentImageIndex];
            if (imgData && imgData.thumbnail) {
                curImg.src = imgData.thumbnail;
            }
        }
    }
    
    lastSidebarSelection = state.currentImageIndex;
}

function main_update_sidebar_content() {
    const sidebarContent = document.querySelector('.sidebar .sidebar-content');
    if (!sidebarContent) return;
    
    const noImagesText = window.i18n?.format_translate('common.noImages') || '暂无图片';
    const deleteText = window.i18n?.format_translate('common.delete') || '删除';
    
    let imageListHTML = '';
    if (state.imageList.length === 0) {
        imageListHTML = `<div class="sidebar-empty">${noImagesText}</div>`;
    } else {
        state.imageList.forEach((imgData, index) => {
            const isActive = (state.currentImageIndex >= 0 && index === state.currentImageIndex) ? 'active' : '';
            const imageAlt = window.i18n?.format_translate('sidebar.imageAlt', { n: index + 1 }) || `图片${index + 1}`;
            const filterStyle = imgData.captureFilter ? ` style="filter: ${imgData.captureFilter.replace(/"/g, '&quot;')}"` : '';
            imageListHTML += `
                <div class="sidebar-image-item ${isActive}" data-index="${index}">
                    <img src="${imgData.thumbnail}" class="sidebar-thumbnail" alt="${imageAlt}" loading="lazy" width="160" height="120" draggable="false"${filterStyle}>
                    <div class="sidebar-image-actions">
                        <button class="sidebar-btn-delete" title="${deleteText}">✕</button>
                    </div>
                </div>
            `;
        });
    }
    
    sidebarContent.innerHTML = imageListHTML;
    
    document.querySelectorAll('.sidebar-image-item').forEach(item => {
        const index = parseInt(item.dataset.index);
        
        item.querySelector('.sidebar-btn-delete')?.addEventListener('click', (e) => {
            e.stopPropagation();
            main_delete_image(index);
        });
        
        item.addEventListener('click', () => main_update_image_selection(index));
    });
    
    if (state.imageList.length > 0) {
        main_setup_sidebar_lazy_loader(sidebarContent);
        const activeItem = sidebarContent.querySelector('.sidebar-image-item.active');
        if (activeItem) {
            activeItem.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
        }
    }
    
    // 兜底：导入按钮在 .sidebar-content 之外、正常不受内容重建影响，
    // 但幂等重绑可覆盖任何未来把按钮纳入重建模板的改动（防绑定缺口）
    main_bind_sidebar_import_button();
}

function main_hide_sidebar() {
    const sidebar = document.querySelector('.sidebar');
    if (sidebar) {
        sidebar.classList.add('collapse');
        sidebar.addEventListener('animationend', function() {
            sidebar.remove();
        }, { once: true });
    }
    
    main_destroy_sidebar_lazy_loader();
    
    const imageText = window.i18n?.format_translate('toolbar.image') || '图片';
    const showText = ThemeManager.theme_fetch_toolbar_text();
    dom.btnExpand.innerHTML = `
        ${ThemeManager.theme_fetch_icon('image', { alt: imageText })}
        ${showText ? imageText : ''}
    `;
    console.log('收起侧边栏');
}

function main_show_loading_overlay(message) {
    const existing = document.getElementById('loadingOverlay');
    if (existing) existing.remove();

    const overlay = document.createElement('div');
    overlay.id = 'loadingOverlay';
    overlay.className = 'loading-overlay';
    overlay.innerHTML = `
        <div class="loading-content">
            <div class="loading-spinner"></div>
            <div class="loading-message" id="loadingMessage">${message}</div>
        </div>
    `;
    document.body.appendChild(overlay);
}

function main_update_loading_progress(message) {
    const el = document.getElementById('loadingMessage');
    if (el) el.textContent = message;
}

function main_hide_loading_overlay() {
    const overlay = document.getElementById('loadingOverlay');
    if (overlay) overlay.remove();
}

function main_show_error_dialog(title, message, retryCallback = null) {
    const existing = document.getElementById('errorDialog');
    if (existing) existing.remove();

    const retryText = window.i18n?.format_translate('common.retry') || '重试';
    const closeText = window.i18n?.format_translate('common.close') || '关闭';

    const dialog = document.createElement('div');
    dialog.id = 'errorDialog';
    dialog.className = 'error-dialog-overlay';
    dialog.innerHTML = `
        <div class="error-dialog">
            <div class="error-icon">⚠️</div>
            <div class="error-title">${title}</div>
            <div class="error-message">${message}</div>
            <div class="error-buttons">
                ${retryCallback ? `<button class="error-btn error-btn-retry" id="errorRetry">${retryText}</button>` : ''}
                <button class="error-btn error-btn-close" id="errorClose">${closeText}</button>
            </div>
        </div>
    `;
    document.body.appendChild(dialog);

    document.getElementById('errorClose')?.addEventListener('click', () => dialog.remove());
    document.getElementById('errorRetry')?.addEventListener('click', () => {
        dialog.remove();
        if (retryCallback) retryCallback();
    });
    dialog.addEventListener('click', (e) => {
        if (e.target === dialog) dialog.remove();
    });
}

// === 摄像头功能（委托给 cameraManager） ===

async function main_update_camera_state(open, options = {}) {
    if (open) {
        await cameraManager.open();
        // 開啟後鏡像對齊 live（open → updateSource('cam') 已把記錄載入 live）
        main_sync_camera_stroke_mirror();
    } else {
        await cameraManager.close();
    }
    // 分屏窗格摄像头模式跟随流状态（流关闭→窗格退回空窗格；镜像变化→刷新 transform）
    main_compare_sync_camera_panes();
}

async function main_init_camera() { await cameraManager.toggle(); }
function main_setup_deferred_camera() { cameraManager.setupDeferred(); }
async function main_init_without_camera(message) { await cameraManager.initWithoutCamera(message); }
function main_show_no_camera_message(message) { cameraManager.showNoCameraMessage(message); }
function main_hide_no_camera_message() { cameraManager.hideNoCameraMessage(); }
async function main_update_camera() { await cameraManager.switchCamera(); }
function main_update_camera_video_style() { cameraManager.updateVideoStyle(); }
function main_apply_camera_filters() { cameraManager.applyFilters(); }
async function main_save_camera_image() { await cameraManager.saveImage(); }
function main_update_camera_frame_rate(idealFps) { cameraManager.updateFrameRate(idealFps); }

// ===== 摄像头预览自适应帧率 =====
// 批注模式下预览以 30fps 起步；绘制 flush 平均耗时持续超预算时降回 15fps，
// 负载消失并保持一段时间后恢复（滞回 + 冷却防抖动）。
let _camPreviewFpsHigh = true;
let _camFpsRecoverAt = 0;

/** 进入批注模式：重置自适应状态并以 30fps 预览 */
function main_enter_annotate_camera_fps() {
    _camPreviewFpsHigh = true;
    _camFpsRecoverAt = 0;
    main_update_camera_frame_rate(30);
}

/** 批注绘制性能采样回调（最近 20 次 overlay flush 平均耗时，节流 500ms） */
function main_handle_draw_perf_sample(avgMs) {
    if (!state.isCameraOpen || state.drawMode === 'move') return;
    const now = performance.now();
    if (_camPreviewFpsHigh) {
        if (avgMs > 10) {
            _camPreviewFpsHigh = false;
            _camFpsRecoverAt = 0;
            main_update_camera_frame_rate(15);
        }
    } else if (avgMs <= 5) {
        if (_camFpsRecoverAt === 0) {
            _camFpsRecoverAt = now;
        } else if (now - _camFpsRecoverAt >= 1000) {
            _camPreviewFpsHigh = true;
            _camFpsRecoverAt = 0;
            main_update_camera_frame_rate(30);
        }
    } else {
        // 仍高负载：重置恢复计时
        _camFpsRecoverAt = 0;
    }
}

function main_delete_sidebar_selection() {
    document.querySelectorAll('.sidebar .sidebar-image-item').forEach(item => {
        item.classList.remove('active');
    });
    state.currentImageIndex = -1;
}

function main_show_sidebar_if_hidden() {
    const sidebar = document.querySelector('.sidebar');
    if (!sidebar) { main_show_sidebar(); }
}

// === 图像导入功能 ===
// 图片导入、拍照保存

/** 原生文件对话框的图片过滤器（与 input accept="image/*" 同语义） */
const IMAGE_DIALOG_FILTERS = [
    { name: '图片', extensions: ['jpg', 'jpeg', 'png', 'gif', 'bmp', 'webp'] },
];

/**
 * Tauri 原生文件对话框（tauri-plugin-dialog：rfd 渲染、绑定父窗口置顶）。
 * 完全绕开 WebView2 的 input[type=file]——部分 WebView2 版本对 input.click()
 * 静默抑制（前端日志正常但对话框不弹出，参见 chromium#330663542 同类问题）。
 * @param {Object} [opts] { multiple:boolean, title:string, filters:Array }
 * @returns {Promise<string|string[]|null>} 选中路径（单选 string / 多选数组）；取消 → null
 */
async function main_open_native_file_dialog(opts = {}) {
    const { invoke } = window.__TAURI__.core;
    const options = { multiple: opts.multiple === true };
    if (opts.title) options.title = opts.title;
    if (opts.filters) options.filters = opts.filters;
    const res = await invoke('plugin:dialog|open', { options });
    return (res === undefined) ? null : res;
}

/** Rust 侧读取图片文件 → data URL（原生对话框路径专用；命令见 image_processing.rs） */
async function main_read_image_data_url(path) {
    const { invoke } = window.__TAURI__.core;
    return invoke('image_read_data_url', { path });
}

/** 从路径取文件名（兼容 Windows \ 与 /） */
function main_path_basename(p) {
    const s = String(p == null ? '' : p);
    const i = Math.max(s.lastIndexOf('\\'), s.lastIndexOf('/'));
    return i >= 0 ? s.slice(i + 1) : s;
}

/**
 * 导入图片文件（支持多选）。
 * Tauri 环境优先走**原生文件对话框**：路径 → Rust 读成 data URL → 与 blob URL
 * 等价进入共享导入管线（main_import_images）。非 Tauri 环境（浏览器 dev）与
 * 原生对话框调用失败时回退 input 方式。
 */
async function main_load_image() {
    console.log('[导入] 按钮触发');
    if (window.__TAURI__) {
        try {
            const picked = await main_open_native_file_dialog({
                multiple: true,
                title: window.i18n?.format_translate('sidebar.importImage') || '导入图片',
                filters: IMAGE_DIALOG_FILTERS,
            });
            if (!picked || (Array.isArray(picked) && picked.length === 0)) {
                console.log('[导入] 用户取消');
                return;
            }
            const paths = Array.isArray(picked) ? picked : [picked];
            console.log(`[导入] 原生对话框已选择 ${paths.length} 个文件`);
            const items = [];
            for (let i = 0; i < paths.length; i++) {
                const p = paths[i];
                try {
                    const dataUrl = await main_read_image_data_url(p);
                    items.push({
                        url: dataUrl,
                        name: main_path_basename(p)
                            || window.i18n?.format_translate('sidebar.imageAlt', { n: state.imageList.length + items.length + 1 })
                            || `图片${state.imageList.length + items.length + 1}`,
                        // data URL 长度反推字节数（×3/4），仅用于加载遮罩阈值判断
                        size: Math.floor(String(dataUrl).length * 3 / 4),
                    });
                } catch (err) {
                    console.error(`[导入] 读取图片文件失败，跳过：${p}`, err);
                }
            }
            if (items.length === 0) {
                main_show_error_dialog(
                    window.i18n?.format_translate('common.error') || '错误',
                    '图片文件读取失败'
                );
                return;
            }
            await main_import_images(items);
            return;
        } catch (err) {
            console.error('[导入] 原生对话框失败，回退 input 方式:', err);
        }
    }
    main_load_image_via_input();
}

/**
 * input 方式：浏览器 dev 环境 / 原生对话框调用失败时的回退路径。
 */
function main_load_image_via_input() {
    console.log('[导入] input 方式：创建文件选择 input');
    const input = document.createElement('input');
    input.type = 'file';
    input.accept = 'image/*';
    input.multiple = true;
    // 挂载到文档（隐藏）后再 click：部分 WebView2/宿主环境对**脱离文档**的 input
    // 触发文件对话框存在兼容性问题（点击后对话框不弹出且无任何报错）；
    // 挂载体是最标准形态。取消/完成后移除，避免残留节点。
    input.style.display = 'none';
    document.body.appendChild(input);
    const removeInput = () => {
        try {
            window.removeEventListener('focus', onWindowFocus);
            if (input.parentNode) input.parentNode.removeChild(input);
        } catch (_) { /* 已移除 */ }
    };
    // 取消兜底：对话框关闭且未选中文件（focus 回来）→ 移除 input（无 Promise 需收口，
    // 本函数即发即弃；清理仅为防节点残留）
    const onWindowFocus = () => {
        if (!input.files || input.files.length === 0) removeInput();
    };
    window.addEventListener('focus', onWindowFocus);

    input.onchange = async (e) => {
        window.removeEventListener('focus', onWindowFocus);
        const files = Array.from(e.target.files);
        console.log(`[导入] 已选择 ${files.length} 个文件`);
        if (files.length === 0) { removeInput(); return; }
        try {
            // blob URL 与原生对话框路径的 data URL 在共享管线里完全等价
            const items = files.map((file, idx) => ({
                url: URL.createObjectURL(file),
                name: file.name
                    || window.i18n?.format_translate('sidebar.imageAlt', { n: state.imageList.length + idx + 1 })
                    || `图片${state.imageList.length + idx + 1}`,
                size: file.size,
            }));
            await main_import_images(items);
        } finally {
            removeInput();
        }
    };

    console.log('[导入] 调用 input.click() 打开文件选择框');
    input.click();
}

/**
 * 共享导入管线：把 { url, name, size } 条目（blob: 或 data: URL）逐个建成
 * imageList 条目并刷新视图。原生对话框路径与 input 回退路径共用。
 * 错误边界：任何一步抛错 → 错误对话框 + finally 收回加载遮罩（遮罩是 fixed
 * 全屏 z-index 9999，一旦卡在 DOM 会吞掉全应用后续所有点击——「导入失败一次
 * 之后按钮就死」的根因形态）。
 * @param {Array<{url:string, name:string, size:number}>} items
 */
async function main_import_images(items) {
    if (!Array.isArray(items) || items.length === 0) return;
    // 只入庫不自動打開：導入僅追加到 imageList + 刷新側邊欄，不改變當前視圖
    // （不切 currentImageIndex/currentSourceId、不關攝像頭、不清畫布/歷史）。
    // 用戶點側邊欄縮略圖才打開對應圖片。
    // 是否显示过加载遮罩：finally 保证任何一步抛错都收回。
    let overlayShown = false;
    try {
        const hasLargeImage = items.some((it) => Number(it.size) > 2.5 * 1024 * 1024);

        // 如果有大图片或者多个文件，显示加载动画（讀尺寸需解碼整圖）
        if (items.length > 1 || hasLargeImage) {
            overlayShown = true;
            main_show_loading_overlay(window.i18n?.format_translate('loading.readingImages') || '正在读取图片...');
        }

        for (let i = 0; i < items.length; i++) {
            const imgData = items[i];

            if (items.length > 1 || Number(imgData.size) > 2.5 * 1024 * 1024) {
                main_update_loading_progress(window.i18n?.format_translate('loading.readingImage', { current: i + 1, total: items.length }) || `正在读取图片 ${i + 1}/${items.length}...`);
            }

            // 僅讀尺寸：解碼取 width/height（列表/縮略圖佈局用），不渲染不上屏
            const img = new Image();
            await new Promise((resolve) => {
                img.onload = () => resolve();
                img.onerror = () => {
                    console.error(`加载图片失败: ${imgData.name}`);
                    resolve();
                };
                img.src = imgData.url;
            });

            state.imageList.push({
                full: imgData.url,
                thumbnail: imgData.url,
                name: imgData.name,
                width: img.width,
                height: img.height,
                strokeHistory: [],
                baseImageURL: null,
                viewState: {
                    scale: main_default_scale(),
                    canvasX: -(DRAW_CONFIG.canvasW - DRAW_CONFIG.screenW) / 2,
                    canvasY: -(DRAW_CONFIG.canvasH - DRAW_CONFIG.screenH) / 2
                },
                sourceId: main_create_source_id('pic')
            });
        }

        main_update_sidebar_content();
        console.log(`已导入 ${items.length} 张图片（未自动打开）`);
    } catch (err) {
        // 导入流程错误边界：不再以未处理 rejection 静默死亡。
        // 标题复用 common.error 键（专属「导入失败」i18n 键可后续补充）
        console.error('导入图片失败:', err);
        main_show_error_dialog(
            window.i18n?.format_translate('common.error') || '错误',
            `图片导入失败：${(err && err.message) || err}`
        );
    } finally {
        // 加载遮罩异常安全收回（仅当显示过时；hide 自身幂等）
        if (overlayShown) main_hide_loading_overlay();
    }
}

async function main_save_image_to_list_no_highlight(img, name, captureFilter) {
    const blob = await fetch(img.src).then(r => r.blob());
    const blobUrl = URL.createObjectURL(blob);
    
    const imgData = {
        full: blobUrl,
        thumbnail: blobUrl,
        name: name,
        width: img.width,
        height: img.height,
        sourceId: main_create_source_id('pic'),
        captureFilter: captureFilter || null
    };
    
    state.imageList.push(imgData);
    
    main_update_sidebar_content();
}

window.main_save_image_to_list_no_highlight = main_save_image_to_list_no_highlight;
window.main_update_sidebar_content = main_update_sidebar_content;
// 调试导出：devtools 控制台可直接调用（导入链路排查用）
window.main_load_image = main_load_image;
window.main_light_off = main_light_off;
window.main_delete_all_drawings = main_delete_all_drawings;

// 默认缩放固定 1x
function main_default_scale() {
    return 1;
}
window.main_default_scale = main_default_scale;

function main_render_image_centered(img) {
    main_delete_image_layer();
    main_hide_no_camera_message();
    
    const baseW = DRAW_CONFIG.screenW;
    const baseH = DRAW_CONFIG.screenH;

    const imgRatio = img.width / img.height;
    const baseRatio = baseW / baseH;

    let drawW, drawH, drawX, drawY;

    if (imgRatio > baseRatio) {
        drawW = baseW;
        drawH = baseW / imgRatio;
    } else {
        drawH = baseH;
        drawW = baseH * imgRatio;
    }

    const canvasW = DRAW_CONFIG.canvasW;
    const canvasH = DRAW_CONFIG.canvasH;

    drawX = (canvasW - drawW) / 2;
    drawY = (canvasH - drawH) / 2;
    
    dom.imageElement.src = img.src;
    dom.imageElement.style.left = drawX + 'px';
    dom.imageElement.style.top = drawY + 'px';
    dom.imageElement.style.width = drawW + 'px';
    dom.imageElement.style.height = drawH + 'px';
}

function main_delete_image_layer() {
    dom.imageElement.src = '';
    dom.imageElement.style.left = '0';
    dom.imageElement.style.top = '0';
    dom.imageElement.style.width = DRAW_CONFIG.canvasW + 'px';
    dom.imageElement.style.height = DRAW_CONFIG.canvasH + 'px';
}

function main_delete_image_blob_urls() {
    state.imageList.forEach(imgData => {
        if (imgData.full && imgData.full.startsWith('blob:')) {
            URL.revokeObjectURL(imgData.full);
        }
        if (imgData.thumbnail && imgData.thumbnail.startsWith('blob:') && imgData.thumbnail !== imgData.full) {
            URL.revokeObjectURL(imgData.thumbnail);
        }
    });
}

window.main_setup_all_events = main_setup_all_events;
window.main_setup_app_events = main_setup_app_events;
window.main_init_camera = main_init_camera;
window.main_update_camera_state = main_update_camera_state;
window.main_init_without_camera = main_init_without_camera;
window.main_setup_deferred_camera = main_setup_deferred_camera;
window.main_show_error_dialog = main_show_error_dialog;
window.main_handle_resize = main_handle_resize;
window.main_submit_stroke = main_submit_stroke;
window.main_update_mode = main_update_mode;
window.main_update_canvas_bg_color = main_update_canvas_bg_color;
window.main_calc_rgb_to_hex = main_calc_rgb_to_hex;
window.main_update_color_buttons = main_update_color_buttons;
window.main_delete_image_blob_urls = main_delete_image_blob_urls;
window.main_setup_minimize_listeners = main_setup_minimize_listeners;
window.main_update_move_bound = main_update_move_bound;
window.main_update_pen_style = main_update_pen_style;
window.main_update_eraser_hint_size = main_update_eraser_hint_size;
window.main_update_canvas_transform = main_update_canvas_transform;
window.main_show_pen_control_panel = main_show_pen_control_panel;
window.main_hide_pen_control_panel = main_hide_pen_control_panel;
window.main_hide_settings_panel = main_hide_settings_panel;
window.main_render_image_centered = main_render_image_centered;
window.main_render_all_strokes = main_render_all_strokes;
// 渲染后端调度（默认 Canvas2D，零副作用）：供 init.js / settings 路径查询
window.main_wgpu_init = main_wgpu_init;
window.main_wgpu_prewarm = main_wgpu_prewarm;
window.main_wgpu_render_all = main_wgpu_render_all;
window.main_wgpu_bypasses_tiles = main_wgpu_bypasses_tiles;
window.main_get_render_backend = main_get_render_backend;
window.main_fetch_visible_rect = main_fetch_visible_rect;
window.main_update_camera_video_style = main_update_camera_video_style;
window.main_update_settings_controls_state = main_update_settings_controls_state;
window.StrokeQuadTree = StrokeQuadTree;

/** 同步所有 overlay DPR（主界面 + 黑板） */
window.sync_all_overlay_dpr = function () {
    const dpr = window.DRAW_CONFIG?.overlayDpr;
    if (dpr == null || dpr <= 0) return;
    // 主界面
    if (window.batchDrawManager) {
        window.batchDrawManager.resize_overlay(
            DRAW_CONFIG.screenW || 800,
            DRAW_CONFIG.screenH || 600
        );
    }
    // 黑板
    const bb = window.blackboardManager;
    if (bb?.overlay_canvas && bb.drawing_engine?.batch_draw) {
        bb.drawing_engine.batch_draw._overlayDpr = dpr;
        bb.overlay_canvas.width = Math.ceil(bb.screen_w * dpr);
        bb.overlay_canvas.height = Math.ceil(bb.screen_h * dpr);
        bb.overlay_canvas.style.width = bb.screen_w + 'px';
        bb.overlay_canvas.style.height = bb.screen_h + 'px';
    }
};

// ===== 雙圖對照（Compare） =====
// 入口：toolbar-right 的 btnCompare（與 btnExpand 並排）；視圖：index.html 的
// #compareView（初始隱藏）。進入後：
//   - 左窗格 = 當前單圖圖片；右窗格經文件選擇器打開第二張圖；
//   - 兩窗格各自調度器 / 預覽 stage / 2D 回退表面 / 筆跡歷史 / 輸入手勢；
//   - 畫筆參數（顏色/粗細）仍走全局面板（DRAW_CONFIG 共享，無需複製）；
//   - 活動窗格承擔畫筆/橡皮/撤銷/重做/拍照路由。
// 單圖路徑零影響：本區塊不觸達 dom.canvasWrapper / state / 瓦片 / overlay /
// 主手勢實例——對照視圖只是疊加遮蓋（旁路不拆除），退出時原樣恢復。

let compareManager = null;   // 對照管理器（惰性創建）
let main_compareMinimizeCameraPanes = [];  // 最小化前分屏窗格攝像頭模式記錄（恢復用）
let sidebarImageDrag = null; // 側邊欄圖片拖拽控制器（惰性創建，進入對照時 attach）
// ===== 分屏會話上下文（打開/退出邏輯的單一權威） =====
// 進入分屏時一次性採集（main_compare_session_begin），退出時消費後清空
// （main_compare_session_restore）。null = 無進行中的分屏會話。
//   origin：從哪來回哪去——{ type:'camera' }=攝像頭來源（退出重開攝像頭）；
//           { type:'image', index, sourceId }=從某張圖進入（退出重新激活該圖，
//           載入合併後記錄，分屏新增批注一併顯示）；null=無來源可回。
//           分屏內打開窗格攝像頭會把 origin 改寫為攝像頭（最近來源生效）。
//   view：進入時主視圖位置（sourceId+scale+偏移）。退出恢復會以源記錄視圖
//         字段重載主視圖，與進入時可能不一致；退出按 sourceId 守衛退回進入時位置。
let main_compareSession = null;

// ===== 分屏窗格攝像頭模式（分屏中直接看攝像頭畫面，不退出對照） =====
// 鏡像 <video> 復用主路徑 MediaStream（一個流可餵多個 video 元素）；
// 主路徑相機的梯形校正/濾鏡/旋轉/拍照管線不進窗格，窗格內是簡化的
// cover 鏡像預覽 + 可批注（拍照按視頻幀 + 筆跡合成）。
const compareCameraMirrors = { left: null, right: null };
const compareCameraPaneMode = { left: false, right: false };

function main_compare_pane_elements(paneId) {
    return {
        paneEl: document.getElementById(paneId === 'right' ? 'comparePaneRight' : 'comparePaneLeft'),
        wrapper: document.getElementById(paneId === 'right' ? 'comparePaneRightWrapper' : 'comparePaneLeftWrapper'),
    };
}

function main_compare_get_mirror_video(paneId) {
    let v = compareCameraMirrors[paneId];
    if (!v) {
        v = document.createElement('video');
        v.className = 'compare-pane-camera-video';
        v.autoplay = true;
        v.playsInline = true;
        v.muted = true;
        // 分辨率变化（自动降档/换档）时重排显示尺寸，与主路径 updateVideoStyle 行为一致
        const relayout = () => {
            if (compareCameraPaneMode[paneId]) main_compare_layout_mirror_video(paneId);
        };
        // 'resize' 覆蓋運行中降檔/換檔；'loadedmetadata' 覆蓋首次元數據就緒
        //（打開瞬間 videoWidth 仍為 0，不能只靠 open 時的一次佈局）
        v.addEventListener('resize', relayout);
        v.addEventListener('loadedmetadata', relayout);
        compareCameraMirrors[paneId] = v;
    }
    return v;
}

/**
 * 镜像视频按主路径 camera._video_box 同公式摆进画布坐标系：
 * 视频比例 contain 适配 screenW×screenH（回退 canvasW×canvasH），再居中放入
 * 逻辑画布 canvasW×canvasH——摄像头画面与图片一样占据画布内一块居中区域，
 * 画布外留白，与主界面摄像头视图视觉一致。wrapper transform 承担缩放平移。
 */
/** 摄像头窗格几何基准（与主路径 _video_box 同源配置）：逻辑画布 + 适配基准屏 */
function main_compare_camera_dims() {
    const cfg = (typeof DRAW_CONFIG !== 'undefined' && DRAW_CONFIG) ? DRAW_CONFIG : {};
    const canvasW = Math.max(1, Number(cfg.canvasW) || 1000);
    const canvasH = Math.max(1, Number(cfg.canvasH) || 600);
    const screenW = Number(cfg.screenW) > 0 ? Number(cfg.screenW) : canvasW;
    const screenH = Number(cfg.screenH) > 0 ? Number(cfg.screenH) : canvasH;
    return { canvasW, canvasH, screenW, screenH };
}

/**
 * 镜像视频在画布坐标系中的绘制矩形（contain 适配 screenW×screenH 后居中放入
 * 逻辑画布）——布局与拍照合成共用同一几何，保证导出与屏幕所见一致。
 */
function main_compare_camera_draw_box(v) {
    const dims = main_compare_camera_dims();
    const vw = v && v.videoWidth ? v.videoWidth : 1;
    const vh = v && v.videoHeight ? v.videoHeight : 1;
    const videoRatio = vw / vh;
    const baseRatio = dims.screenW / dims.screenH;
    let drawW;
    let drawH;
    if (videoRatio > baseRatio) {
        drawW = dims.screenW;
        drawH = dims.screenW / videoRatio;
    } else {
        drawH = dims.screenH;
        drawW = dims.screenH * videoRatio;
    }
    return {
        left: (dims.canvasW - drawW) / 2,
        top: (dims.canvasH - drawH) / 2,
        width: drawW,
        height: drawH,
    };
}

function main_compare_layout_mirror_video(paneId) {
    const v = compareCameraMirrors[paneId];
    if (!v || !v.videoWidth || !v.videoHeight) return;
    const box = main_compare_camera_draw_box(v);
    v.style.width = `${Math.round(box.width)}px`;
    v.style.height = `${Math.round(box.height)}px`;
    v.style.left = `${Math.round(box.left)}px`;
    v.style.top = `${Math.round(box.top)}px`;
}

/** 打開某窗格的攝像頭畫面（分屏內）：流未開先開（復用主路徑），鏡像 video 進 wrapper */
async function main_compare_open_camera_pane(paneId) {
    if (!main_compare_active()) return false;
    if (!state.isCameraOpen) {
        try {
            await main_update_camera_state(true);
            // 分屏內打開的攝像頭：來源改寫為攝像頭——退出對照後重開攝像頭
            // （回單圖攝像頭視圖），不再回到進入分屏時的圖片
            if (main_compareSession) main_compareSession.origin = { type: 'camera' };
        } catch (err) {
            console.error('對照窗格打開攝像頭失敗:', err);
            return false;
        }
    }
    if (!state.cameraStream) return false;
    const { paneEl, wrapper } = main_compare_pane_elements(paneId);
    if (!paneEl || !wrapper) return false;
    compareCameraPaneMode[paneId] = true;
    paneEl.classList.add('compare-pane-camera');
    const v = main_compare_get_mirror_video(paneId);
    v.srcObject = state.cameraStream;
    v.style.transform = state.isMirrored ? 'scaleX(-1)' : '';
    if (v.parentNode !== wrapper) wrapper.insertBefore(v, wrapper.firstChild);
    main_compare_layout_mirror_video(paneId);
    // 視圖重置為 0.5x 居中：空窗格的 wrapper 變換可能是陳舊值（上次會話殘留/
    // identity），與視頻的畫布座標擺位對不上會導致畫面不可見；重置 + 重繪筆跡
    const pane = compareManager.panes && compareManager.panes[paneId];
    if (pane && typeof pane.fit_view === 'function') pane.fit_view();
    // 播种主界面摄像头的既有批注（sourceDataStore['cam']）：分屏内还原分屏前笔迹。
    // 窗格已有图片批注 → 先按 imageMeta 回存图片源、清空窗格再播种：
    //  1) 图片批注滞留窗格会让 stroke_count>0 挡住 cam 播种（「打开摄像头批注不过来」）；
    //  2) 不清空的话退出回存（camera 模式标记）会把图片批注误写进 cam 源（污染）。
    // 图片批注已按 sourceId 落回图片源记录，重新拖入图片即还原。
    // 无法解析图片条目（遗留 baseImageURL 路径）→ 保留现有批注、不播种 cam。
    // 空窗格/纯 cam 会话窗格 → 原行为：仅无笔迹时播种（同会话摄像头窗格关闭后
    // 重开，保留已画内容不重复导入）。
    if (pane) {
        const snap = pane.snapshot();
        if (snap.imageSrc && snap.strokes.length > 0) {
            const resolved = resolve_pane_image_entry(state.imageList, snap);
            if (resolved && resolved.entry) {
                if (!resolved.entry.sourceId) resolved.entry.sourceId = main_create_source_id('pic');
                const record = merge_pane_strokes_record(
                    sourceDataStore[resolved.entry.sourceId] || null,
                    snap.strokes,
                    main_compare_default_source_record(),
                    snap.seededFromRecord === true
                );
                record.strokeHistory = main_main_stroke_clone_deep(record.strokeHistory);
                sourceDataStore[resolved.entry.sourceId] = record;
                pane.clear_strokes();
            } else {
                console.warn(`[對照] 窗格 ${paneId} 圖片批注無法回存：imageSrc=${String(snap.imageSrc).slice(0, 60)}…，imageList ${state.imageList.length} 條，meta=${JSON.stringify(snap.imageMeta)}——cam 播種被既有批注擋住`);
            }
        }
        if (pane.stroke_count === 0) {
            // 讀鏡像（每命令即時同步），store['cam'] 僅作兜底
            const hist = main_camera_strokes().length
                ? main_camera_strokes()
                : ((sourceDataStore['cam'] && Array.isArray(sourceDataStore['cam'].strokeHistory))
                    ? sourceDataStore['cam'].strokeHistory : null);
            if (hist && hist.length) {
                pane.import_strokes(main_main_stroke_clone_deep(hist));
                console.log(`[對照] 窗格 ${paneId} 播種 cam 批注 ${hist.length} 筆`);
            } else {
                console.warn(`[對照] 窗格 ${paneId} 未播種：鏡像 ${main_camera_strokes().length} 筆，store['cam'] 筆數 ${sourceDataStore['cam'] ? (sourceDataStore['cam'].strokeHistory || []).length : '無記錄'}`);
            }
        }
    }
    console.log(`對照窗格 ${paneId} 進入攝像頭模式（窗格筆跡 ${pane ? pane.stroke_count : '無窗格對象'}，imageSrc=${pane && pane.snapshot().imageSrc ? '有' : '無'}，鏡像 ${main_camera_strokes().length} 筆）`);
    return true;
}

/**
 * 摄像头窗格批注回存 cam 源记录（sourceDataStore['cam']）：
 * 摄像头窗格无 imageSrc，退出回存的图片匹配路径跳过它——批注统一在这里落盘。
 * 播种过的窗格（seededFromRecord）快照=播种+新增全量列表 → 替换语义；
 * 未播种（进入时 cam 无旧笔迹）→ 追加语义。保存后清除模式标记（幂等，
 * 防止退出回存与 close_camera_pane 双路径重复追加）。
 *
 * 两条调用路径的数据来源不同：
 *  - 退出回存（persist_pane_snapshots）：manager.exit 先 snapshot 再 destroy
 *    （destroy 会 history.clear()），live pane.history 已空——必须传入快照的
 *    strokes/seededFromRecord，否则批注全丢（本函数读到空列表直接 return）。
 *  - 窗格存活时关闭（close_camera_pane）：不传快照，读 live pane.history。
 */
function main_compare_save_camera_pane_strokes(paneId, snapStrokes = null, snapSeeded = null) {
    if (!compareCameraPaneMode[paneId]) return;
    compareCameraPaneMode[paneId] = false;
    const pane = compareManager.panes && compareManager.panes[paneId];
    const strokes = (Array.isArray(snapStrokes) && snapStrokes.length)
        ? snapStrokes
        : ((pane && Array.isArray(pane.history.strokes)) ? pane.history.strokes : []);
    if (!strokes.length) return;
    const seeded = (snapSeeded !== null && snapSeeded !== undefined)
        ? snapSeeded === true
        : !!(pane && pane.snapshot().seededFromRecord === true);
    const record = merge_pane_strokes_record(
        sourceDataStore['cam'] || null,
        strokes,
        main_compare_default_source_record(),
        seeded
    );
    record.strokeHistory = main_main_stroke_clone_deep(record.strokeHistory);
    sourceDataStore['cam'] = record;
    // 鏡像同步（v2）：窗格批注是 cam 源的最新事實，鏡像與 store 同步更新
    cameraStrokeMirror = record.strokeHistory;
    console.log(`[對照] 攝像頭窗格 ${paneId} 批注已回存 cam 源（${strokes.length} 筆）`);
}

/** 退出某窗格攝像頭模式：先回存批注到 cam 源，再摘除鏡像 video 與模式類
 * （DOM 操作冪等；保存路徑可能已在退出回存中消費過模式標記） */
function main_compare_close_camera_pane(paneId) {
    main_compare_save_camera_pane_strokes(paneId);
    compareCameraPaneMode[paneId] = false;
    const { paneEl } = main_compare_pane_elements(paneId);
    if (paneEl) paneEl.classList.remove('compare-pane-camera');
    const v = compareCameraMirrors[paneId];
    if (v && v.parentNode) {
        try { v.parentNode.removeChild(v); } catch (_) { /* 已移除 */ }
    }
}

function main_compare_close_all_camera_panes() {
    main_compare_close_camera_pane('left');
    main_compare_close_camera_pane('right');
}

/** 攝像頭開關/鏡像變化時同步窗格攝像頭模式（經 main_update_camera_state 調用） */
function main_compare_sync_camera_panes() {
    if (!state.isCameraOpen) main_compare_close_all_camera_panes();
    for (const paneId of ['left', 'right']) {
        const v = compareCameraMirrors[paneId];
        if (v && compareCameraPaneMode[paneId]) {
            v.style.transform = state.isMirrored ? 'scaleX(-1)' : '';
        }
    }
}
const compareBlobUrls = new Set(); // 對照會話登記的 blob URL（退出時統一收回防洩漏）

/**
 * 惰性創建對照管理器（主窗口全部依賴在此注入）。
 * @returns {Object} 管理器句柄
 */
function main_get_compare_manager() {
    if (!compareManager) {
        compareManager = create_compare_manager({
            container: dom.canvasContainer,
            getConfig: () => DRAW_CONFIG,
            getState: () => state,
            getDrawMode: () => state.drawMode,
            t: (key, params) => window.i18n?.format_translate(key, params) || key,
            // 每窗格各自一個調度器實例（webgpu 優先，不可用 sticky 回退 canvas2d）
            schedulerFactory: (opts) => create_render_backend_scheduler({
                ...opts,
                createWebgpuBackend: (wbOpts) => create_webgpu_backend({
                    ...wbOpts,
                    readbackPng: (rbOpts) => main_readback_annotation_png(rbOpts),
                }),
            }),
            // 實時預覽 stage：主窗口動態 import（canvas2d 路徑零 wgpu 模塊加載）
            previewStageFactory: (opts) => import('./modules/canvas/wgpu/wgpu-annotation-layer.js')
                .then((mod) => mod.create_preview_stage(opts)),
            // 每窗格各自一套輸入/手勢（只讀復用 gesture 模塊）
            inputSourceFactory: (element) => new InputSource(element),
            createDragSource: (input) => new DragTapSource(input, { toleranceSet: TOLERANCE.DRAG }),
            createPinchSource: (input) => new PinchZoomSourceV2(input),
            // Canvas2D 回退/拍照回退：舊算法全量復用
            rasterizeStrokes: (ctx, strokes, opts) => renderStrokesToContext(ctx, strokes, { penManager: realPenManager, ...(opts || {}) }),
            penManager: realPenManager,
            readbackPng: (rbOpts) => main_readback_annotation_png(rbOpts),
            // 拍照合成：離屏池與主路徑同一池（尺寸固定 canvasW×canvasH）
            fetchOffscreen: () => main_fetch_offscreen_canvas(),
            releaseOffscreen: (entry) => main_release_offscreen_canvas(entry),
            loadImage: (dataUrl) => new Promise((resolve, reject) => {
                const img = new Image();
                img.onload = () => resolve(img);
                img.onerror = () => reject(new Error('图片加载失败'));
                img.src = dataUrl;
            }),
            openImage: (paneId) => main_compare_open_image(paneId),
            downloadPhoto: (dataUrl, filename) => main_compare_download(dataUrl, filename),
            // 分屏窗格默認視圖縮放：主畫布默認縮放的 0.5 倍（居中）
            defaultViewScale: () => 0.5 * main_default_scale(),
            // 進分屏播種既有筆跡：按窗格 meta.sourceId 讀源記錄 strokeHistory
            // （深拷貝，窗格歷史持有獨立副本；無記錄/空記錄返回 null 不播種）
            loadStrokesFor: (meta) => {
                const sid = meta && meta.sourceId;
                if (!sid) return null;
                const record = sourceDataStore[sid];
                const hist = record && Array.isArray(record.strokeHistory) ? record.strokeHistory : null;
                if (!hist || !hist.length) return null;
                return main_main_stroke_clone_deep(hist);
            },
            // 撤销按钮状态跟随活动窗格（单图历史栈在对照模式不可用/切图即清空，
            // 不同步会导致对照中按钮恒禁用、窗格笔画无法撤销）
            onHistoryChange: () => main_compare_update_undo_button(),
            // 退出：主線程把兩窗格批注分別回存到對應圖片（sourceDataStore 合併），
            // 並把活動窗格圖片/批注接回單圖視圖（await 完成後 manager.exit 才 resolve）
            onExit: (snapshot, paneSnapshots) => main_compare_restore_single(snapshot, paneSnapshots),
            onActiveChange: () => main_compare_update_button_state(),
        });
    }
    return compareManager;
}

/** 對照模式是否進行中（單圖路徑守衛用） */
function main_compare_active() {
    return !!(compareManager && compareManager.is_active);
}

/** 單圖路徑守衛：撤銷/重做/拍照在對照模式下交給活動窗格 */
function main_compare_handle_undo() {
    return main_compare_active() ? compareManager.handle_undo() : false;
}

function main_compare_handle_redo() {
    return main_compare_active() ? compareManager.handle_redo() : false;
}

/**
 * 摄像头窗格拍照：视频帧 cover-fit 铺满 + 笔迹，复用离屏池与窗格导出
 * （compose_pane_photo 走 videoFrame 底图；主路径梯形校正/滤镜不参与）。
 */
async function main_compare_capture_camera_pane(paneId, pane) {
    const v = compareCameraMirrors[paneId];
    // box：与窗格内显示几何同一公式（main_compare_camera_draw_box），
    // 保证导出 PNG 中视频与批注相对位置和屏幕所见一致
    const videoFrame = (v && v.videoWidth && v.videoHeight)
        ? { video: v, mirrored: !!state.isMirrored, box: main_compare_camera_draw_box(v) }
        : null;
    const dataUrl = await compose_pane_photo(pane, {
        fetchOffscreen: () => main_fetch_offscreen_canvas(),
        releaseOffscreen: (entry) => main_release_offscreen_canvas(entry),
        loadImage: (url) => new Promise((resolve, reject) => {
            const img = new Image();
            img.onload = () => resolve(img);
            img.onerror = () => reject(new Error('图片加载失败'));
            img.src = url;
        }),
        rasterizeStrokes: (ctx, strokes, opts) => renderStrokesToContext(ctx, strokes, { penManager: realPenManager, ...(opts || {}) }),
        videoFrame,
    });
    if (dataUrl) main_compare_download(dataUrl, `compare_camera_${paneId}_${Date.now()}.png`);
    if (pane && typeof pane.mark_saved === 'function') pane.mark_saved();
    return dataUrl;
}

function main_compare_handle_photo() {
    if (!main_compare_active()) return false;
    // 摄像头窗格：拍照合成视频帧 + 笔迹（不退出对照）
    const paneId = compareManager.active_pane_id;
    const pane = paneId ? compareManager.panes[paneId] : null;
    if (paneId && pane && compareCameraPaneMode[paneId]) {
        main_compare_capture_camera_pane(paneId, pane)
            .catch((err) => console.error('對照攝像頭窗格拍照失敗:', err));
        return true;
    }
    compareManager.handle_photo().catch((err) => console.error('對照拍照失敗:', err));
    return true;
}

/**
 * 對照窗格打開圖片（空窗格點擊文件選擇器 / 左側重新打開）。
 * Tauri 環境優先走**原生文件对话框**（tauri-plugin-dialog）：部分 WebView2 版本
 * 對 input[type=file].click() 靜默抑制（日誌正常但对话框不彈出），原生对话框由
 * rfd 渲染、綁定父窗口，完全繞開該問題；路徑由 Rust 側讀成 data URL，後續流程
 * 與 blob URL 完全等價。原生对话框失敗時回退 input 方式。
 * 選中的圖片會**加入側邊欄圖片列表**（新建 imageList 條目 + sourceId）：
 * 退出對照時該窗格的批注才能回存到「相應圖片」（sourceDataStore[entry.sourceId]），
 * 之後在側邊欄打開仍可見。blob URL 所有權轉交 imageList（由 main_delete_image
 * 負責 revoke），因此加入列表後即移出 compareBlobUrls 會話登記（退出收回時跳過）。
 * @param {'left'|'right'} paneId
 * @returns {Promise<{src:string, meta:{imageIndex:number, sourceId:string}}|null>}；取消/失敗時 null
 */
function main_compare_open_image(paneId) {
    // Tauri 環境優先原生对话框；非 Tauri（瀏覽器 dev）走 input 方式
    if (window.__TAURI__) {
        return main_compare_open_image_native(paneId);
    }
    return main_compare_open_image_via_input(paneId);
}

/**
 * 共用：把選中的圖片登記進 imageList（探測寬高 → 建條目 → 刷新側邊欄）。
 * src 可為 blob: 或 data:；探測失敗返回 null（調用方負責清理自己的 URL）。
 * @param {string} src 圖片 URL（blob: 或 data:）
 * @param {string} [name] 文件名（可選，缺省按 i18n 默認名）
 * @returns {Promise<{imageIndex:number, sourceId:string}|null>}
 */
async function main_compare_register_picked_image(src, name) {
    // 讀取真實寬高（imageList 條目需要）；加載失敗 → null
    const img = await new Promise((res) => {
        const probe = new Image();
        probe.onload = () => res(probe);
        probe.onerror = () => res(null);
        probe.src = src;
    });
    if (!img || !img.naturalWidth || !img.naturalHeight) return null;
    const imageName = name
        || window.i18n?.format_translate('sidebar.imageAlt', { n: state.imageList.length + 1 })
        || `图片${state.imageList.length + 1}`;
    const imgData = {
        full: src,
        thumbnail: src,
        name: imageName,
        width: img.naturalWidth,
        height: img.naturalHeight,
        strokeHistory: [],
        baseImageURL: null,
        viewState: {
            scale: main_default_scale(),
            canvasX: -(DRAW_CONFIG.canvasW - DRAW_CONFIG.screenW) / 2,
            canvasY: -(DRAW_CONFIG.canvasH - DRAW_CONFIG.screenH) / 2,
        },
        sourceId: main_create_source_id('pic'),
    };
    state.imageList.push(imgData);
    const index = state.imageList.length - 1;
    main_update_sidebar_content();
    return { imageIndex: index, sourceId: imgData.sourceId };
}

/** 原生对话框路径：路徑 → data URL → 登記進 imageList（繞開 WebView2 input[file] 抑制） */
async function main_compare_open_image_native(paneId) {
    try {
        console.log(`[對照] 窗格 ${paneId} 打開圖片：原生对话框…`);
        const picked = await main_open_native_file_dialog({ filters: IMAGE_DIALOG_FILTERS });
        if (!picked || typeof picked !== 'string') {
            console.log('[對照] 用戶取消或未選擇');
            return null;
        }
        console.log(`[對照] 已選擇文件：${picked}`);
        const dataUrl = await main_read_image_data_url(picked);
        const meta = await main_compare_register_picked_image(dataUrl, main_path_basename(picked));
        if (!meta) {
            console.error('[對照] 圖片解碼失敗，視為取消');
            return null;
        }
        return { src: dataUrl, meta };
    } catch (err) {
        console.error('[對照] 原生对话框失敗，回退 input 方式:', err);
        return main_compare_open_image_via_input(paneId);
    }
}

/** input 方式：瀏覽器 dev 環境 / 原生对话框調用失敗時的回退路徑 */
function main_compare_open_image_via_input(paneId) {
    return new Promise((resolve) => {
        console.log(`[對照] 窗格 ${paneId} 打開圖片：創建文件選擇 input`);
        const input = document.createElement('input');
        input.type = 'file';
        input.accept = 'image/*';
        // 掛載到文檔（隱藏）后再 click：與 main_load_image 同理由——規避部分宿主
        // 環境對脫離文檔 input 彈对话框的兼容性問題；settle 時移除節點
        input.style.display = 'none';
        document.body.appendChild(input);
        // 單次收口：onchange / oncancel / 窗口 focus 兜底互斥，此處統一清理監聽
        let settled = false;
        const settle = (value) => {
            if (settled) return;
            settled = true;
            window.removeEventListener('focus', onWindowFocus);
            try {
                if (input.parentNode) input.parentNode.removeChild(input);
            } catch (_) { /* 已移除 */ }
            resolve(value);
        };
        // 舊運行時对话框關閉後不派發 cancel：focus 回來且未選中文件時視為取消，
        // 防 Promise 永掛（窗格點擊路徑會因此永久無反應）。
        // 注意：已選中文件時 files.length > 0，focus 兜底不會誤判取消（異步加圖期間安全）。
        const onWindowFocus = () => {
            if (!input.files || input.files.length === 0) settle(null);
        };
        input.onchange = async () => {
            const file = input.files && input.files[0];
            console.log(`[對照] 窗格 ${paneId} 已選擇文件：${file ? file.name : '(無)'}`);
            if (!file) { settle(null); return; }
            const url = URL.createObjectURL(file);
            compareBlobUrls.add(url);   // 先登記：任何失敗路徑統一收回；加入列表成功後轉交所有权
            try {
                const meta = await main_compare_register_picked_image(url, file.name);
                if (!meta) {
                    // 解碼失敗 → 收回 URL 並視為取消
                    compareBlobUrls.delete(url);
                    try { URL.revokeObjectURL(url); } catch (_) { /* 收回失敗忽略 */ }
                    settle(null);
                    return;
                }
                // 所有權轉交 imageList：不再是瞬態會話 URL（main_delete_image 負責 revoke）
                compareBlobUrls.delete(url);
                settle({ src: url, meta });
            } catch (err) {
                console.error('對照窗格圖片加入列表失敗:', err);
                compareBlobUrls.delete(url);
                try { URL.revokeObjectURL(url); } catch (_) { /* 收回失敗忽略 */ }
                settle(null);
            }
        };
        input.oncancel = () => settle(null);
        window.addEventListener('focus', onWindowFocus);
        console.log(`[對照] 窗格 ${paneId} 調用 input.click() 打開文件選擇框`);
        input.click();
    });
}

/** 對照退出收回：撤銷全部登記的 blob URL（被單圖路徑接管的 URL 已由 restore_single 移出登記） */
function main_compare_revoke_blob_urls() {
    for (const url of compareBlobUrls) {
        try { URL.revokeObjectURL(url); } catch (_) { /* 收回失敗忽略 */ }
    }
    compareBlobUrls.clear();
}

/** 對照退出公共封裝：manager.exit() → 成功退出時收回會話 blob URL（工具欄按鈕觸發） */
async function main_compare_exit_with_revoke() {
    try {
        const result = await compareManager.exit();
        if (result && result.exited) {
            main_compare_revoke_blob_urls();
        }
        return result;
    } finally {
        // 退出成功或中途失败都要刷新按钮高亮（manager.exit 置 active=false 但不回调
        // onActiveChange，不刷新会让 btnCompare 停留在高亮态无法恢复）
        main_compare_update_button_state();
    }
}

/** 下載窗格照片（與主路徑拍照導出一致的 a[download] 形態） */
function main_compare_download(dataUrl, filename) {
    const link = document.createElement('a');
    link.download = filename || `compare_${Date.now()}.png`;
    link.href = dataUrl;
    link.click();
}

/** 回存用的默認源記錄（與 main_load_source_data 新源分支默認一致；既有記錄缺失時兜底） */
function main_compare_default_source_record() {
    return {
        scale: main_default_scale(),
        canvasX: -(DRAW_CONFIG.canvasW - DRAW_CONFIG.screenW) / 2,
        canvasY: -(DRAW_CONFIG.canvasH - DRAW_CONFIG.screenH) / 2,
        strokeHistory: [],
        baseImageURL: null,
        timestamp: Date.now(),
    };
}

/**
 * 把窗格快照逐個回存到對應圖片的源記錄（sourceDataStore[entry.sourceId]）：
 * 以既有記錄為基底**追加合併**窗格筆跡（deep clone），視圖字段保留既有值，
 * 不覆蓋、不丢失該圖片原來的批注。imageSrc 匹配不到 imageList 條目的快照
 * （遗留 baseImageURL 路徑）跳過——由 restore 的 fallback 處理。
 * @param {Array<Object>} paneSnapshots 兩窗格快照（compare-pane snapshot() 形狀）
 */
function main_compare_persist_pane_snapshots(paneSnapshots) {
    const list = Array.isArray(paneSnapshots) ? paneSnapshots : [];
    for (const snap of list) {
        try {
            // 摄像头窗格：无 imageSrc，图片匹配路径不适用——批注走 cam 源回存
            if (snap && compareCameraPaneMode[snap.paneId]) {
                main_compare_save_camera_pane_strokes(snap.paneId, snap.strokes, snap.seededFromRecord);
                continue;
            }
            if (!snap) continue;
            // 無圖窗格（純攝像頭會話的左窗格，未開攝像頭模式）：批注歸 cam 源。
            // 之前直接 continue——左窗格批注退出即丢。播種自鏡像 → seeded=true →
            // 替換語義；鏡像與 store 同步更新（與攝像頭窗格回存同款）。
            if (!snap.imageSrc) {
                const camStrokes = Array.isArray(snap.strokes) ? snap.strokes : [];
                if (camStrokes.length) {
                    const camRecord = merge_pane_strokes_record(
                        sourceDataStore['cam'] || null,
                        camStrokes,
                        main_compare_default_source_record(),
                        snap.seededFromRecord === true
                    );
                    camRecord.strokeHistory = main_main_stroke_clone_deep(camRecord.strokeHistory);
                    sourceDataStore['cam'] = camRecord;
                    cameraStrokeMirror = camRecord.strokeHistory;
                    console.log(`[對照] 無圖窗格 ${snap.paneId} 批注已回存 cam 源（${camStrokes.length} 筆）`);
                }
                continue;
            }
            const resolved = resolve_pane_image_entry(state.imageList, snap);
            if (!resolved) {
                console.warn(`[對照] 退出回存：窗格 ${snap.paneId} 圖片未匹配 imageList（${state.imageList.length} 條），批注跳過 imageSrc=${String(snap.imageSrc).slice(0, 60)}…`);
                continue;
            }
            const entry = resolved.entry;
            if (!entry.sourceId) entry.sourceId = main_create_source_id('pic');
            const strokes = Array.isArray(snap.strokes) ? snap.strokes : [];
            const existing = sourceDataStore[entry.sourceId] || null;
            // seededFromRecord：窗格已播種既有筆跡 → 快照為全量列表，替換而非追加
            const record = merge_pane_strokes_record(existing, strokes, main_compare_default_source_record(), snap.seededFromRecord === true);
            record.strokeHistory = main_main_stroke_clone_deep(record.strokeHistory);
            sourceDataStore[entry.sourceId] = record;
        } catch (err) {
            console.error('[對照] 窗格快照回存失敗:', err);
        }
    }
}

/**
 * 退出對照後把活動窗格對應的 imageList 條目激活為單圖視圖
 * （鏡像 main_update_image_selection 的圖片分支：載入源 → 載入圖片元素 →
 *  重繪批注 → 刷新側邊欄/按鈕）。
 * 調用方已把合併後的記錄寫入 sourceDataStore；本函數**不得**調用
 * main_update_source / main_save_current_source_data（否則舊 live 狀態會
 * 覆蓋剛合併好的目標源記錄）。
 * @param {number} index state.imageList 索引
 * @param {Object} entry 圖片條目
 */
async function main_compare_activate_image_entry(index, entry) {
    if (!entry) return;
    // 攝像頭打開時先關閉（camera.close 會保存 cam 源並清屏/解綁 currentSourceId，
    // 之後再載入目標圖源，避免 close 的 restores 路徑覆蓋合併記錄）
    if (state.isCameraOpen) {
        await main_update_camera_state(false);
    }
    if (!entry.sourceId) entry.sourceId = main_create_source_id('pic');
    state.currentImageIndex = index;
    // 直接載入合併後的源記錄到 live 狀態（currentSourceId 隨之指向目標源）
    main_load_source_data(entry.sourceId);
    main_delete_draw_canvas();
    await main_render_all_strokes();
    main_update_move_bound();
    main_update_canvas_position();
    main_update_canvas_transform();
    main_update_history_button_status();
    const img = new Image();
    const loaded = await new Promise((res) => {
        img.onload = () => res(true);
        img.onerror = () => { console.error(`載入對照退出圖片失敗 (index ${index + 1})`); res(false); };
        img.src = entry.full;
    });
    if (loaded) {
        state.currentImage = img;
        if (window.__lightAvailable) {
            window.__savedLightState = window.__lightOn;
            main_light_off();
            if (dom.btnLight) dom.btnLight.style.display = 'none';
        }
        main_render_image_centered(img);
        // 恢復拍攝时的 CSS filter（無則清空，防上一張圖的 filter 殘留）
        dom.imageElement.style.filter = entry.captureFilter || '';
        main_update_sidebar_selection();
        main_update_photo_button_state();
        await main_render_all_strokes();
    }
}

/**
 * 退出對照時的回存 + 單圖恢復（manager.exit await 本函數）：
 *  1) 先把當前 live 單圖源狀態落盤（進入對照前當前源已有批注不丢失/不被覆蓋）；
 *  2) 把**兩窗格**快照分別回存到對應圖片的 sourceDataStore 記錄（追加合併）；
 *  3) 活動窗格恢復到單圖視圖：能匹配 imageList 條目 → 激活該條目（載入合併後
 *     源 + 圖片 + 批注 + 側邊欄高亮）；匹配不到（遺留 baseImageURL 兼容路徑）→
 *     保留舊行為（main_load_base_image + strokeHistory 追加）。
 * @param {Object} snapshot 活動窗格快照
 * @param {{left:?Object, right:?Object}} [paneSnapshots] 兩窗格快照（缺省只處理活動窗格）
 */
async function main_compare_restore_single(snapshot, paneSnapshots = null) {
    if (!snapshot) {
        // 無活動快照（理論不可達）：也要把撤銷按鈕恢復為單圖歷史狀態
        main_update_history_button_status();
        return;
    }
    try {
        // 1) live 單圖源先落盤（currentSourceId 可能是 'cam' 或進入對照前的圖片源）
        if (currentSourceId) main_save_current_source_data();
        // 2) 兩窗格批注分別回存到對應圖片（合併，不覆蓋既有批注）
        const snaps = (paneSnapshots && typeof paneSnapshots === 'object')
            ? [paneSnapshots.left, paneSnapshots.right].filter(Boolean)
            : [snapshot];
        main_compare_persist_pane_snapshots(snaps);
        // 3) 主視圖恢復不在本函數：唯一的恢復權威是 main_compare_session_restore
        //    （由 main_toggle_compare 退出分支調用），按 main_compareSession.origin
        //    （從哪來回哪去）統一決定——攝像頭來源重開攝像頭、圖片來源重新激活進入
        //    時的圖。此前本函數激活「活動窗格圖片」會覆蓋主視圖（攝像頭來源會話退出
        //    後變成導入的圖片即源於此），已移除。
    } catch (err) {
        console.error('對照退出後回存失敗:', err);
    } finally {
        // 撤銷按鈕恢復為單圖歷史狀態（對照模式期間由 main_compare_update_undo_button 接管；
        // onExit 被 manager.exit await 時 active 已為 false，守衛恆成立）
        if (!main_compare_active()) main_update_history_button_status();
    }
}

/**
 * 对照模式下撤销按钮状态跟随活动窗格 can_undo。
 * 单图撤销栈在切换图片时被 history_delete_all 清空——若不同步，对照模式中
 * btnUndo 会保持禁用（窗格笔画无法撤销）或错误可用。退出对照时由
 * main_compare_restore_single 的 finally 恢复为单图历史状态。
 */
function main_compare_update_undo_button() {
    if (!main_compare_active() || !compareManager) return;
    const pane = compareManager.get_active_pane();
    const canUndo = !!(pane && pane.can_undo);
    if (dom.btnUndo) dom.btnUndo.disabled = !canUndo;
}

/** 工具欄按鈕文案隨模式刷新（進入=高亮+退出語，退出=原語） */
function main_compare_update_button_state() {
    const btn = document.getElementById('btnCompare') || dom.btnCompare;
    if (!btn) return;
    const inCompare = main_compare_active();
    btn.classList.toggle('active', inCompare);
    const titleKey = inCompare ? 'compare.exitTitle' : 'compare.enterTitle';
    const title = window.i18n?.format_translate(titleKey) || (inCompare ? '退出對照' : '對照');
    btn.title = title;
    btn.setAttribute('data-i18n-title', titleKey);
}

/**
 * 綁定對照相關事件（btnCompare 開關 + 空窗格提示）。
 * 分隔線拖動由管理器內部的 split controller 自行掛載。
 */
function main_setup_compare_events() {
    // btnCompare 不经 init.js 的 dom 缓存（init.js 本次不改动），直接按 id 取用
    const btnCompare = document.getElementById('btnCompare') || dom.btnCompare;
    btnCompare?.addEventListener('click', () => {
        main_toggle_compare();
    });

    // 分屏窗格摄像头按钮（每个空窗格一个）：窗格内显示摄像头画面（不退出对照；
    // 流复用主路径 MediaStream，主路径梯形校正/滤镜/旋转等完整功能不进窗格）
    document.querySelectorAll('.compare-camera-btn').forEach((btn) => {
        btn.addEventListener('click', (ev) => {
            // 不冒泡到窗格根元素——窗格 click 会打开文件选择器
            ev.stopPropagation();
            if (!main_compare_active()) return;
            const paneId = btn.getAttribute('data-pane') === 'right' ? 'right' : 'left';
            main_compare_open_camera_pane(paneId)
                .catch((err) => console.error('對照窗格開啟攝像頭失敗:', err));
        });
    });

    // 空窗格點擊任意處打開選擇器（右側窗格主入口 / 左側重新打開）。
    // hint 是純裝飾（pointer-events:none，永遠收不到點擊），故綁窗格根元素；
    // 窗格已有圖片時不攔截——點擊讓位給窗格手勢/批注
    const bindPaneClick = (paneId, paneElementId) => {
        const paneEl = document.getElementById(paneElementId);
        paneEl?.addEventListener('click', () => {
            if (!main_compare_active()) return;
            // 摄像头模式窗格不是"空窗格"：批注/点击都不弹文件选择器
            // （窗格无 has_image 类，仅按 has_image 判定会被误当空窗格）
            if (paneEl.classList.contains('compare-pane-camera')) return;
            const pane = compareManager.panes[paneId];
            if (pane && pane.has_image) return;
            compareManager.load_pane_image(paneId, null)
                .then((ok) => { if (ok) main_compare_close_camera_pane(paneId); })
                .catch((err) => console.error(`打開${paneId}窗格圖片失敗:`, err));
        });
    };
    bindPaneClick('left', 'comparePaneLeft');
    bindPaneClick('right', 'comparePaneRight');

    main_compare_update_button_state();
}

/**
 * 側邊欄圖片 → 對照窗格拖拽控制器（惰性創建 + 幂等 attach）。
 * 消費 compare-drag.js（Pointer Events 自繪拖拽，選型理由見該模塊頭注）：
 * document 事件委托綁定，側邊欄內容重建無需逐項重綁；拖拽收尾的伴隨 click
 * 經 consumeSuppressedClick 在 main_update_image_selection 入口收口消費。
 * @returns {Object} 拖拽控制器句柄
 */
function main_get_sidebar_image_drag() {
    if (!sidebarImageDrag) {
        sidebarImageDrag = create_sidebar_image_drag({
            isEnabled: () => main_compare_active(),
            getItems: () => Array.from(document.querySelectorAll('.sidebar-image-item')),
            getPayload: (el) => {
                const index = parseInt(el && el.dataset ? el.dataset.index : '', 10);
                const d = state.imageList[index];
                // sourceId：退出回存時按快照匹配回對應圖片條目（compare-persist 消歧用）
                return (d && d.full) ? { src: d.full, index, sourceId: d.sourceId || null } : null;
            },
            getDropRects: () => {
                const m = compareManager;
                const r = (p) => (p && p.element && p.element.getBoundingClientRect) ? p.element.getBoundingClientRect() : null;
                return m ? { left: r(m.panes.left), right: r(m.panes.right) } : { left: null, right: null };
            },
            getExcludeRect: () => {
                const s = document.querySelector('.sidebar');
                return (s && s.getBoundingClientRect) ? s.getBoundingClientRect() : null;
            },
            // 落点窗格元素：拖拽悬停时加 .compare-pane-drop-target 遮罩高亮
            // （compare-drag.js 缺省不注入则跳过高亮——必须注入才有遮罩反馈）
            getPaneElement: (paneId) => document.getElementById(
                paneId === 'right' ? 'comparePaneRight' : 'comparePaneLeft'),
            onDrop: (paneId, payload) => {
                if (!payload || !payload.src || !compareManager) return;
                // meta：來源條目索引/sourceId，隨窗格快照帶出供退出回存
                compareManager.load_pane_image(paneId, payload.src, {
                    imageIndex: payload.index,
                    sourceId: payload.sourceId || null,
                })
                    .then((ok) => { if (ok) main_compare_close_camera_pane(paneId); })
                    .catch((err) => console.error(`对照窗格${paneId}加载图片失败:`, err));
            },
        });
        sidebarImageDrag.attach();
    }
    return sidebarImageDrag;
}

// ===== 分屏打開/退出（單一權威：上下文採集與恢復都收口在會話函數里） =====

/** 退出對照後按進入前快照退回主視圖位置（縮放+偏移）。
 * 僅當當前源與快照源一致時應用（來源恢復已按源記錄視圖字段重載主視圖，或
 * 對照期間換圖後退出恢復了另一張圖——此時快照不適用）。數值非法時跳過對應字段。 */
function main_compare_restore_view_snapshot(view) {
    if (!view || view.sourceId !== currentSourceId) return;
    const s = Number(view.scale);
    if (Number.isFinite(s) && s > 0) state.scale = s;
    const x = Number(view.canvasX);
    const y = Number(view.canvasY);
    if (Number.isFinite(x)) state.canvasX = x;
    if (Number.isFinite(y)) state.canvasY = y;
    main_update_move_bound();
    main_update_canvas_position();
    main_update_canvas_transform();
    console.log(`[對照] 退出後視圖已退回進入前位置（scale=${state.scale.toFixed(2)}, ${Math.round(state.canvasX)},${Math.round(state.canvasY)}）`);
}

/** 讀當前主視圖來源（採集 origin 用；必須在關攝像頭之前調用——close 會把
 * currentSourceId 變為 'cam' 並恢復最後一張圖，採集就錯了）。 */
function main_compare_capture_origin() {
    if (state.isCameraOpen) return { type: 'camera' };
    const index = state.currentImageIndex;
    const entry = (index >= 0 && index < state.imageList.length) ? state.imageList[index] : null;
    return entry ? { type: 'image', index, sourceId: entry.sourceId || null } : null;
}

/**
 * 打開分屏第一步：採集會話上下文 + 收斂單圖路徑，返回左窗格播種素材。
 * 順序硬約束（不可調換）：
 *   1) origin/view 必須在關攝像頭之前採集（見 main_compare_capture_origin）；
 *   2) 關攝像頭必須在讀 leftSrc 之前（close 會保存 cam 源並恢復最後一張圖片，
 *      之後 currentImageIndex 才有效）；
 *   3) 落盤 live 源必須在讀 leftMeta 之前（保存只在切源/切圖/拍照/導入時觸發，
 *      批注後未切源直接進分屏時 store 里還是舊快照，播種拿不到分屏前批注）。
 * @returns {Promise<{leftSrc:string|null, leftMeta:Object|null}>} enter 參數
 */
async function main_compare_session_begin() {
    main_compareSession = {
        origin: main_compare_capture_origin(),
        view: {
            sourceId: currentSourceId,
            scale: state.scale,
            canvasX: state.canvasX,
            canvasY: state.canvasY,
        },
    };
    if (state.isCameraOpen) await main_update_camera_state(false);
    if (currentSourceId) main_save_current_source_data();
    // 左窗格取當前圖片真實來源：imageList[].full 才是側邊欄圖片/拍照流程的實際
    // 源；baseImageURL 常规流程恒为 null（僅對照退出恢復後才可能有值），留作兜底。
    // camera 會話取 close 恢復的最後一張圖（僅作播種素材，恢復以 origin 為準）。
    const leftIndex = state.currentImageIndex;
    const leftEntry = (leftIndex >= 0 && leftIndex < state.imageList.length) ? state.imageList[leftIndex] : null;
    const leftSrc = state.imageList[state.currentImageIndex]?.full || state.baseImageURL || null;
    return {
        leftSrc,
        leftMeta: leftEntry ? { imageIndex: leftIndex, sourceId: leftEntry.sourceId || null } : null,
    };
}

/**
 * 退出分屏恢復主視圖（唯一權威，從哪來回哪去）：消費會話上下文（先清再恢復，
 * 恢復過程自身的狀態變更不再受會話影響）。
 *   - 攝像頭來源 → 重開攝像頭（分屏內開過窗格攝像頭也算，origin 已被改寫）；
 *   - 圖片來源 → 該圖仍在 imageList 且 sourceId 未變 → 無條件重新激活（主畫布
 *     停在進入前的舊狀態，必須載入合併後記錄，分屏新增批注才會顯示）；
 *     圖已被刪除/換源 → 跳過；
 *   - 最後按 view 快照退回進入時位置（sourceId 守衛，見 restore_view_snapshot）。
 */
async function main_compare_session_restore() {
    const session = main_compareSession;
    main_compareSession = null;
    if (!session) return;
    const origin = session.origin;
    if (origin && origin.type === 'camera') {
        try {
            await main_update_camera_state(true);
            console.log('退出對照，攝像頭已恢復開啟');
        } catch (err) {
            console.error('退出對照後恢復攝像頭失敗:', err);
        }
    } else if (origin && origin.type === 'image') {
        const entry = (origin.index >= 0 && origin.index < state.imageList.length)
            ? state.imageList[origin.index] : null;
        if (entry && (entry.sourceId || null) === origin.sourceId) {
            try {
                await main_compare_activate_image_entry(origin.index, entry);
                console.log('退出對照，已回到進入時的圖片');
            } catch (err) {
                console.error('退出對照後回到進入圖片失敗:', err);
            }
        }
    }
    main_compare_restore_view_snapshot(session.view);
}

/** 切換對照模式（toolbar btnCompare）。打開=採集上下文→enter→接線；
 * 退出=回存數據→清窗格攝像頭→按會話上下文恢復主視圖。 */
async function main_toggle_compare() {
    const manager = main_get_compare_manager();
    if (manager.is_active) {
        // 退出：onExit（回存兩窗格批注）由 manager.exit await 完成後才繼續
        const result = await main_compare_exit_with_revoke();
        if (!result.exited) return;
        console.log('退出雙圖對照，回到單圖模式（兩窗格批注已回存對應來源）');
        // 摘除窗格攝像頭鏡像與模式類（窗格 DOM 銷毀後視圖為靜態骨架，殘留要清）
        main_compare_close_all_camera_panes();
        // 唯一恢復權威：從哪來回哪去 + 視圖回位（會話上下文在此消費）
        await main_compare_session_restore();
        return;
    }
    // 打開：採集會話上下文 + 收斂單圖路徑（關攝像頭/落盤 live 源），再 enter
    const { leftSrc, leftMeta } = await main_compare_session_begin();
    const result = await manager.enter({ leftSrc, leftMeta });
    if (result.entered) {
        // 新會話：清掉上一次分屏可能殘留的窗格攝像頭模式
        main_compare_close_all_camera_panes();
        // 側邊欄圖片 → 窗格拖拽（幂等 attach；委托式綁定，無需逐項重綁）
        main_get_sidebar_image_drag();
        console.log('進入雙圖對照：左=當前圖片，右=待打開；左窗格為活動窗格');
    }
    main_compare_update_button_state();
}



window.main_toggle_compare = main_toggle_compare;
window.main_compare_active = main_compare_active;
window.main_get_compare_manager = main_get_compare_manager;