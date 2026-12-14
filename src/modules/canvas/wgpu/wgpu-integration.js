/**
 * WebGPU 批注渲染 — 接入层（实验特性，默认关闭）
 *
 * 职责：把第一阶段的 WebGPU 渲染核心接入主画布渲染路径。
 *  - 单一全幅 WebGPU 画布：lazy 创建并 append 到 container（canvasWrapper），
 *    CSS 绝对定位铺满 wrapper、pointer-events:none，叠在 image/video 与瓦片之上、
 *    实时预览 overlay 之下（瓦片 z-index=3，overlay=4，本画布=3 且后插入 → 同层更上）；
 *  - 启用条件：getConfig().annotationBackend === 'webgpu' 且 navigator.gpu 存在，
 *    任一不满足 → enabled=false 且零副作用（不创建 DOM、不请求 GPU）；
 *  - render_all：把笔画表按「连续同类型」切分为 run，按原始顺序逐 run 提交
 *    （draw run 走预乘 source-over 管线，erase run 走 destination-out 等价 blend），
 *    修复第一阶段「按类型分组会打乱 draw/erase 交错顺序」的已知限制；
 *  - 任何异常 → console.warn + 自动回退 Canvas2D（本层置 failed 并销毁画布，
 *    调用方 render_all 返回 false 后继续走原有瓦片路径），不中断用户操作。
 *
 * 依赖：wgpu-renderer.js（create_wgpu_renderer，内部经 wgpu-stroke-geometry.js 的
 * build_stroke_geometry 生成顶点数据）、wgpu-shaders.js（WGSL）。
 */

import { create_wgpu_renderer } from './wgpu-renderer.js';

/** 批注画布 className（style 由本模块内联设置，避免新增 CSS 规则影响现有样式表） */
const CANVAS_CLASS = 'wgpu-annotation-canvas';

/** 零统计（初始态 / 空历史 / 失败回退） */
function _zero_stats() {
    return {
        drawCalls: 0,
        eraseCalls: 0,
        compositeCalls: 0,
        triangles: 0,
        vertices: 0,
        runs: 0,
        strokes: 0,
        lastFrameMs: 0,
    };
}

/**
 * 把 stroke 表按「连续同类型」切分为 run，保持原始交错顺序。
 * draw/erase 的判定与 stroke-renderer 一致：type === 'erase' 为擦除，其余（含
 * draw/comment/undefined）一律按 draw 处理；非对象条目直接跳过。
 * @param {Array<Object>} strokes
 * @returns {Array<{kind:'draw'|'erase', strokes:Array<Object>}>}
 */
export function split_stroke_runs(strokes) {
    const runs = [];
    if (!Array.isArray(strokes)) return runs;
    let current = null;
    let currentKind = null;
    for (const stroke of strokes) {
        if (!stroke || typeof stroke !== 'object') continue;
        const kind = stroke.type === 'erase' ? 'erase' : 'draw';
        if (!current || kind !== currentKind) {
            currentKind = kind;
            current = { kind, strokes: [] };
            runs.push(current);
        }
        current.strokes.push(stroke);
    }
    return runs;
}

/**
 * 动态 DPR（与 tile-renderer._calc_target_dpr 同公式的本地副本）。
 * 独立复制而非引用瓦片实现：本模块不应依赖瓦片内部逻辑，且便于单独演进。
 * @param {number} scale - 当前画布缩放
 * @param {Object} cfg - DRAW_CONFIG（读 dynamicDprEnabled/baseDpr/dprMin/dprMax/dprStep）
 * @returns {number}
 */
export function calc_annotation_dpr(scale, cfg = {}) {
    if (cfg.dynamicDprEnabled === false) return cfg.dpr || 1;
    const baseDpr = cfg.baseDpr
        || (typeof window !== 'undefined' ? window.devicePixelRatio : 0)
        || 1;
    const minDpr = cfg.dprMin || 1;
    const maxDpr = cfg.dprMax || 4;
    const step = cfg.dprStep || 0.25;
    let dpr = (Number.isFinite(scale) ? scale : 1) * baseDpr;
    dpr = Math.ceil(dpr / step) * step;
    return Math.max(minDpr, Math.min(maxDpr, dpr));
}

/**
 * 创建 WebGPU 批注接入层。
 * @param {Object} [options]
 * @param {HTMLElement} [options.container] - 画布挂载容器（canvasWrapper）
 * @param {() => Object} [options.getConfig] - 读 DRAW_CONFIG
 * @param {() => Object} [options.getState] - 读全局 state（scale 等）
 * @param {() => Array<Object>} [options.getStrokes] - 读当前笔画历史（sync_view 用）
 * @returns {Object} 接入层句柄
 */
export function create_wgpu_integration(options = {}) {
    const {
        container = null,
        getConfig = () => ({}),
        getState = () => ({}),
        getStrokes = null,
    } = options;

    let canvas = null;      // 全幅 WebGPU 画布（lazy 创建）
    let renderer = null;    // 第一阶段渲染核心
    let destroyed = false;  // destroy() 幂等标记
    let failed = false;     // 运行期失败 → 已回退 Canvas2D（本次会话不再重试）
    let failReason = '';
    let applied = { w: 0, h: 0, dpr: 0 };  // 已写入渲染器的表面尺寸
    let lastStats = _zero_stats();

    /** 是否启用：开关为 webgpu 且 navigator.gpu 可用（任意一条不满足即零副作用） */
    function is_enabled() {
        if (destroyed) return false;
        const cfg = getConfig() || {};
        if (cfg.annotationBackend !== 'webgpu') return false;
        const gpu = (typeof navigator !== 'undefined' && navigator) ? navigator.gpu : undefined;
        return !!gpu;
    }

    /** 销毁画布表面（幂等）；不改变 failed/destroyed 语义 */
    function teardown() {
        if (renderer) {
            try { renderer.destroy(); } catch { /* 设备可能已失效 */ }
            renderer = null;
        }
        if (canvas && canvas.parentNode) {
            try { canvas.parentNode.removeChild(canvas); } catch { /* 节点可能已移除 */ }
        }
        canvas = null;
        applied = { w: 0, h: 0, dpr: 0 };
    }

    /** lazy 创建/复用单一全幅画布，并按需 resize（物理像素 = CSS 尺寸 × dpr） */
    function ensure_surface(w, h, dpr) {
        if (!canvas) {
            if (!container || typeof container.appendChild !== 'function') {
                throw new Error('批注容器不可用（container 缺失）');
            }
            if (typeof document === 'undefined' || typeof document.createElement !== 'function') {
                throw new Error('document 不可用');
            }
            const el = document.createElement('canvas');
            el.className = CANVAS_CLASS;
            el.style.position = 'absolute';
            el.style.left = '0px';
            el.style.top = '0px';
            el.style.pointerEvents = 'none';
            el.style.zIndex = '3';   // 与 .canvas-tile 同层，后插入 → 位于瓦片之上
            el.style.backgroundColor = 'transparent';
            container.appendChild(el);
            canvas = el;
            renderer = create_wgpu_renderer(canvas);
        }
        if (!renderer) throw new Error('WebGPU 渲染器创建失败');
        if (applied.w !== w || applied.h !== h || applied.dpr !== dpr) {
            renderer.resize(w, h, dpr);
            canvas.style.width = w + 'px';
            canvas.style.height = h + 'px';
            applied = { w, h, dpr };
        }
        return renderer;
    }

    /** 解析渲染选项（view 覆盖默认值；默认画布即 wrapper 全幅，故 scale=1/offset=0） */
    function resolve_view(view) {
        const cfg = getConfig() || {};
        const st = getState() || {};
        const w = Math.max(1, Number(cfg.canvasW) || 1);
        const h = Math.max(1, Number(cfg.canvasH) || 1);
        const dpr = (view && Number.isFinite(view.dpr) && view.dpr > 0)
            ? view.dpr
            : calc_annotation_dpr(st.scale || 1, cfg);
        const scale = (view && Number.isFinite(view.scale)) ? view.scale : 1;
        const offsetX = (view && Number.isFinite(view.canvasX)) ? view.canvasX : 0;
        const offsetY = (view && Number.isFinite(view.canvasY)) ? view.canvasY : 0;
        return { w, h, dpr, scale, offsetX, offsetY, cfg };
    }

    /** 几何层选项：与 main_render_strokes_to_context 读同一份 DRAW_CONFIG */
    function geometry_options(cfg) {
        return {
            penEffectMode: cfg.penEffectMode,
            penMinWidthRatio: cfg.penMinWidthRatio,
            penWidth: cfg.penWidth,
            eraserSize: cfg.eraserSize,
            penColor: cfg.penColor,
        };
    }

    /**
     * 全量渲染一批笔画（按 draw/erase run 保序提交）。
     * @param {Array<Object>} strokes - 笔画历史（与 renderStrokesToContext 同构）
     * @param {Object} [view] - { canvasX, canvasY, scale, dpr }（见 resolve_view）
     * @returns {Promise<boolean>} true=WebGPU 已渲染；false=未启用/失败（调用方回退 Canvas2D）
     */
    async function render_all(strokes, view = {}) {
        if (destroyed) return false;
        if (!is_enabled()) { teardown(); return false; }
        if (failed) return false;

        const v = resolve_view(view);
        const list = Array.isArray(strokes) ? strokes : [];
        const t0 = (typeof performance !== 'undefined' && performance.now)
            ? performance.now() : Date.now();

        const runs = split_stroke_runs(list);
        if (runs.length === 0) {
            // 空历史（清空 / 撤销到底）：销毁表面，下次渲染自动重建，不残留上一帧
            teardown();
            lastStats = Object.assign(_zero_stats(), { lastFrameMs: _elapsed(t0) });
            return true;
        }

        try {
            const r = ensure_surface(v.w, v.h, v.dpr);
            const opts = Object.assign(geometry_options(v.cfg), {
                scale: v.scale,
                offsetX: v.offsetX,
                offsetY: v.offsetY,
            });
            const stats = _zero_stats();
            stats.runs = runs.length;
            stats.strokes = list.length;
            for (const run of runs) {
                const ok = await r.render_strokes(run.strokes, opts);
                if (!ok) throw new Error(`${run.kind} run 渲染失败`);
                const frame = r.last_frame || {};
                stats.drawCalls += frame.drawCalls || 0;
                stats.eraseCalls += frame.eraseCalls || 0;
                stats.compositeCalls += frame.compositeCalls || 0;
                stats.triangles += frame.triangles || 0;
                stats.vertices += frame.vertices || 0;
            }
            stats.lastFrameMs = _elapsed(t0);
            lastStats = stats;
            return true;
        } catch (err) {
            console.warn('[wgpu-integration] WebGPU 批注渲染失败，回退 Canvas2D 渲染：', err);
            failed = true;
            failReason = err && err.message ? err.message : String(err);
            teardown();
            lastStats = Object.assign(_zero_stats(), { lastFrameMs: _elapsed(t0) });
            return false;
        }
    }

    /**
     * 视图同步（缩放/平移收尾时调用）：仅当推导出的 DPR/尺寸变化才全量重绘，
     * 未变化则直接返回 true（画布已由 CSS transform 跟随，内容无需重画）。
     */
    function sync_view(view = {}) {
        if (destroyed || failed || !is_enabled()) return false;
        if (!canvas) return false;
        const v = resolve_view(view);
        if (v.w === applied.w && v.h === applied.h && v.dpr === applied.dpr) return true;
        const strokes = getStrokes ? getStrokes() : [];
        // render_all 为 async；同步收尾路径不等待结果，异常已在内部回退
        render_all(strokes, view).catch(() => { /* 已在 render_all 内回退 */ });
        return true;
    }

    /** 销毁：幂等；销毁后 enabled=false、render_all/sync_view 恒 false */
    function destroy() {
        if (destroyed) return;
        destroyed = true;
        teardown();
    }

    const api = {
        get enabled() { return is_enabled(); },
        get available() { return is_enabled() && !failed; },
        get failed() { return failed; },
        get fail_reason() { return failReason; },
        get destroyed() { return destroyed; },
        get canvas() { return canvas; },
        get backend() { return 'webgpu'; },
        get stats() {
            return Object.assign({}, lastStats, {
                failed,
                surface: { w: applied.w, h: applied.h, dpr: applied.dpr },
            });
        },
        render_all,
        sync_view,
        destroy,
    };
    return api;
}

/** 经过时间（ms） */
function _elapsed(t0) {
    const now = (typeof performance !== 'undefined' && performance.now)
        ? performance.now() : Date.now();
    return Math.max(0, now - t0);
}