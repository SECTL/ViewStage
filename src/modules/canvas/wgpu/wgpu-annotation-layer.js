/**
 * WebGPU 批注渲染核心 — 对外门面
 *
 * 统一的批注层入口：按 backend 选择 Canvas2D（现状管线，逐字复用
 * stroke-renderer.renderStrokesToContext）或 WebGPU 实验核心。
 *
 * 默认 Canvas2D，行为与现状完全一致；仅当显式请求 webgpu（参数或
 * window.DRAW_CONFIG.annotationBackend === 'webgpu'）且 navigator.gpu 可用时
 * 才切换到实验核心；核心不可用时自动回退 Canvas2D 并 console.info 说明。
 *
 * 本模块只读全局配置，不修改任何现有文件；接入（feature flag UI、替换调用点）
 * 由后续阶段处理。
 *
 * 另附 create_preview_stage：实时预览（进行中的一笔）接入 WebGPU 的薄封装，
 * 见该函数的文档（2026-12-14 overlay 迁移序列）。
 */

import { renderStrokesToContext } from '../stroke-renderer.js';
import { create_wgpu_renderer } from './wgpu-renderer.js';

/** 可选后端清单 */
export const ANNOTATION_BACKENDS = ['canvas2d', 'webgpu'];

/**
 * 解析后端选择：显式参数优先，否则读 window.DRAW_CONFIG.annotationBackend，
 * 仅 'webgpu' 走实验核心，其余一律 'canvas2d'（默认与现状一致）。
 * @param {string} [requested]
 * @returns {'canvas2d'|'webgpu'}
 */
export function resolve_annotation_backend(requested) {
    if (requested === 'canvas2d' || requested === 'webgpu') return requested;
    const cfg = (typeof globalThis !== 'undefined' && globalThis.window && globalThis.window.DRAW_CONFIG) || {};
    return cfg.annotationBackend === 'webgpu' ? 'webgpu' : 'canvas2d';
}

/**
 * 创建批注层。
 * @param {Object} [options]
 * @param {HTMLCanvasElement|null} [options.canvas]
 * @param {string} [options.backend] - 'canvas2d' | 'webgpu'（默认读 DRAW_CONFIG，兜底 canvas2d）
 * @param {Object} [options.rendererOptions] - 传给 WebGPU 核心的选项（如 format）
 * @param {Object} [options.penManager] - RealPenManager 实例（笔锋渲染，默认取 window.realPenManager）
 * @returns {Object} 批注层句柄
 */
export function create_annotation_layer(options = {}) {
    const { canvas = null, rendererOptions = {}, penManager = null } = options;
    const requested = resolve_annotation_backend(options.backend);

    let active = 'canvas2d';
    let core = null;
    let destroyed = false;

    const fallbackToCanvas2d = (reason) => {
        if (active !== 'canvas2d') {
            console.info(`[annotation-layer] WebGPU 不可用（${reason}），回退 Canvas2D 渲染`);
        }
        active = 'canvas2d';
        core = null;
    };

    if (requested === 'webgpu') {
        const gpu = (typeof navigator !== 'undefined' && navigator) ? navigator.gpu : undefined;
        if (!gpu) {
            console.info('[annotation-layer] navigator.gpu 不可用，回退 Canvas2D 渲染');
            active = 'canvas2d';
        } else if (!canvas || typeof canvas.getContext !== 'function') {
            console.info('[annotation-layer] 未提供可用 canvas，回退 Canvas2D 渲染');
            active = 'canvas2d';
        } else {
            core = create_wgpu_renderer(canvas, rendererOptions);
            if (!core.available) {
                fallbackToCanvas2d(core.reason || 'WebGPU 核心创建失败');
            } else {
                active = 'webgpu';
            }
        }
    }

    /** Canvas2D 路径：与现状调用形状一致（stroke-renderer.renderStrokesToContext） */
    async function renderViaCanvas2d(strokes) {
        if (!canvas || typeof canvas.getContext !== 'function') return false;
        try {
            const ctx = canvas.getContext('2d');
            if (!ctx) {
                console.warn('[annotation-layer] canvas.getContext("2d") 失败');
                return false;
            }
            const manager = penManager
                || (typeof globalThis !== 'undefined' && globalThis.window && globalThis.window.realPenManager)
                || null;
            await renderStrokesToContext(ctx, strokes, { penManager: manager });
            return true;
        } catch (err) {
            console.warn('[annotation-layer] Canvas2D 渲染失败：', err);
            return false;
        }
    }

    const api = {
        backend: requested,
        get requested_backend() { return requested; },
        get active_backend() { return active; },
        get ready() { return destroyed ? false : (active === 'webgpu' ? core.ready : true); },
        get core_renderer() { return core; },
        get destroyed() { return destroyed; },

        /** 等待 WebGPU 核心就绪（canvas2d 恒 true）；初始化失败则已回退 */
        async when_ready() {
            if (destroyed) return false;
            if (active !== 'webgpu' || !core) return true;
            const ok = await core.init();
            if (!ok && !core.destroyed) fallbackToCanvas2d('render_strokes 初始化失败');
            return api.ready;
        },

        /**
         * 渲染笔画列表。
         * @param {Array<Object>} strokes
         * @param {Object} [renderOptions] - WebGPU：几何/变换选项；Canvas2D：透传 stroke-renderer
         * @returns {Promise<boolean>}
         */
        async render_strokes(strokes, renderOptions = {}) {
            if (destroyed) return false;
            // 归一化：null / 非数组一律按空列表处理（与 stroke-renderer 的 length===0 早退一致）
            const list = Array.isArray(strokes) ? strokes : [];
            if (active === 'webgpu' && core) {
                try {
                    const ok = await core.render_strokes(list, renderOptions);
                    if (ok) return true;
                    if (core.destroyed) return false;
                    fallbackToCanvas2d(core.init_error ? core.init_error.message : 'render_strokes 返回失败');
                } catch (err) {
                    fallbackToCanvas2d(err && err.message ? err.message : String(err));
                }
            }
            return renderViaCanvas2d(list);
        },

        /**
         * 文档级渲染（让表面显示恰好这份笔画表）：WebGPU 走驻留管线（一次 pass +
         * 一次合成）；Canvas2D 委派既有全量渲染。供预览 stage 用一次调用铺历史
         * （替代逐 run render_strokes 的多次全屏合成）。
         * @param {Array<Object>} strokes
         * @param {Object} [renderOptions]
         * @returns {Promise<boolean>}
         */
        async render_document(strokes, renderOptions = {}) {
            if (destroyed) return false;
            const list = Array.isArray(strokes) ? strokes : [];
            if (active === 'webgpu' && core && typeof core.render_document === 'function') {
                try {
                    const ok = await core.render_document(list, renderOptions);
                    if (ok) return true;
                    if (core.destroyed) return false;
                    fallbackToCanvas2d(core.init_error ? core.init_error.message : 'render_document 返回失败');
                } catch (err) {
                    fallbackToCanvas2d(err && err.message ? err.message : String(err));
                }
            }
            return renderViaCanvas2d(list);
        },

        /**
         * 呈现子矩形（物理像素，相对离屏表面）：交换链只覆盖该区域，合成 uv
         * 窗口随之收缩。null = 整屏。离屏表面与笔画坐标空间不变。
         * @param {{x:number,y:number,w:number,h:number}|null} rect
         * @returns {{x:number,y:number,w:number,h:number}|null} 归一化后的矩形
         */
        set_present_rect(rect) {
            if (destroyed || active !== 'webgpu' || !core || typeof core.set_present_rect !== 'function') return null;
            return core.set_present_rect(rect);
        },

        /**
         * 复位表面内容（保留 device / 管线 / 缓冲容量）：离屏累积纹理下次渲染
         * 首帧 clear 重建，驻留笔画表从头同步。供预览 stage 每笔复用核心。
         * @returns {boolean} 是否执行（Canvas2D / 已销毁返回 false）
         */
        reset() {
            if (destroyed) return false;
            if (active === 'webgpu' && core && typeof core.reset_surface === 'function') {
                core.reset_surface();
                return true;
            }
            return false;
        },

        /** 调整尺寸：WebGPU 由核心管理物理像素；Canvas2D 由调用方管理（与现状一致，空操作） */
        resize(w, h, dpr = 1) {
            if (destroyed || active !== 'webgpu' || !core) return false;
            core.resize(w, h, dpr);
            return true;
        },

        /** 销毁：幂等 */
        destroy() {
            if (destroyed) return;
            destroyed = true;
            if (core) core.destroy();
            core = null;
        },
    };

    return api;
}

// ==================== 实时预览 stage（Live preview → WGPU 表面） ====================

/**
 * 动态 DPR（与 wgpu-integration.calc_annotation_dpr 同公式的本地副本）。
 * 独立复制而非引用：本门面不应依赖接入层的内部实现演进（接入层归属另一
 * 所有权代理），且预览表面只需与主批注表面同基准（即便取值不同，两者仍随
 * wrapper CSS transform 对齐，仅锐度有别）。
 * @param {number} scale - 当前画布缩放
 * @param {Object} cfg - DRAW_CONFIG
 * @returns {number}
 */
function calc_preview_dpr(scale, cfg = {}) {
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

/** 预览画布 className（样式由本模块内联设置，避免新增 CSS 规则影响现有样式表） */
const PREVIEW_CANVAS_CLASS = 'wgpu-preview-canvas';

/**
 * 视图空间（view.space / options.space）取值 —— 与 wgpu-integration.js 的
 * VIEW_SPACE_* 常量**同源同义**（按本文件既有约定独立复制：本门面不引用接入层，
 * 避免依赖其内部实现演进）。权威说明见 wgpu-integration.js 文件头「视图约定」。
 *
 * VIEW_SPACE_CANVAS：预览表面挂在带 CSS transform 的容器（canvasWrapper）内，
 *   平移/缩放由容器 CSS transform 独家承担 → 着色器 offset/scale 恒等
 *   （scale=1、offset=（0,0）），DPR 仍按当前 scale 推导。主窗口的预览 stage
 *   即这一种（main.js 预览桥传 space=VIEW_SPACE_CANVAS）。
 * VIEW_SPACE_SCREEN：表面自带 transform，view.canvasX/canvasY/scale 原样进
 *   uniform（缺省值，保持既有低层契约不变）。
 */
export const VIEW_SPACE_CANVAS = 'canvas';
export const VIEW_SPACE_SCREEN = 'screen';

/** 预览画布 z-index：与 Canvas2D overlay（draw-overlay=4）同级，压过 GPU 批注画布（3） */
const PREVIEW_Z_INDEX = '4';

/**
 * 创建实时预览 stage（WebGPU 接管时「进行中的一笔」的增量预览表面）。
 *
 * 语义（与 Canvas2D overlay 预览一一对应）：
 *  - begin(strokes)：一条笔画开始时调用。自建画布并**重建批注层核心**——
 *    离屏累积纹理随之重置（首帧 clear），把当前历史全量合成进去；于是
 *    「历史 + 预览笔同帧合成」，擦除预览的 destination-out 也有历史像素可擦。
 *  - submit_segments(items)：一次 flush 的增量段（已含笔效宽度）作为一条
 *    普通 stroke 追加提交（draw/erase 分组与全量路径一致），离屏 load 保留
 *    既有内容——与 overlay 逐段累积同一模型，绝不重绘已画部分。
 *  - end(tail)：一条笔画结束。先补末段收尾（与 overlay tail 同构的 3 段
 *    节点），再销毁预览表面；该笔此后只由主路径全量渲染——**预览表面与
 *    主批注表面物理隔离，结构上不存在双绘**。
 *  - 核心创建/初始化/渲染失败：本会话 sticky 置为不可用并回调 onInactive
 *    （调用方回退 Canvas2D overlay 并回放已提交段），绝不与 overlay 同绘。
 *
 * 视图空间（options.space）：预览画布同样挂在带 CSS transform 的 canvasWrapper 内，
 * 平移/缩放由容器 CSS transform 独家承担，故主窗口预览桥传 VIEW_SPACE_CANVAS
 * ——着色器按画布坐标系输出（offset/scale 恒等），与主批注表面同一视图约定
 * （权威说明见 wgpu-integration.js 文件头「视图约定」）。缺省 VIEW_SPACE_SCREEN
 * 保持既有低层契约（view 的 canvasX/canvasY/scale 原样进 uniform）。
 *
 * 进程模型：begin / submit_segments / end 内部串行化（Promise 链），
 * 乱序调用不会颠倒「历史 → 增量」的提交次序。
 */
export function create_preview_stage(options = {}) {
    const {
        container = null,
        getConfig = () => ({}),
        getState = () => ({}),
        getStrokes = () => [],
        backend = 'webgpu',
        hooks = {},
        logger = null,
        // 视图空间：默认 VIEW_SPACE_SCREEN（既有低层契约）；主窗口预览桥传
        // VIEW_SPACE_CANVAS —— 预览画布与主批注画布一样挂在带 CSS transform 的
        // canvasWrapper 内，平移/缩放由容器 CSS transform 独家承担，着色器必须按
        // 画布坐标系输出，否则与 CSS transform 叠加两次（见「视图约定」注释）。
        space = VIEW_SPACE_SCREEN,
    } = options;
    const canvasSpace = space === VIEW_SPACE_CANVAS;

    let canvas = null;      // 预览画布（整条会话复用；核心按笔画重建）
    let layer = null;       // 当前批注层（每条笔画 begin 时重建 → 离屏表面重置）
    let chain = Promise.resolve();  // 串行化异步提交，保证次序
    let activeFlag = false; // 表面已就绪且正在承载预览
    let unavailable = false; // 本会话不再尝试（sticky：WebGPU 预览不可用）
    let destroyed = false;
    let view = null;        // begin 时解析的视图（整笔固定：与主表面同基准）
    let lastSubmit = null;  // 最近一次提交的段表（诊断/测试）
    // 本笔包络盒（画布坐标 CSS px，向 4px 网格外扩）：画布元素与交换链只覆盖它，
    // 合成面积随笔画而不是整屏增长（离屏表面仍是整幅画布）。
    let strokeRect = null;
    const stats = { begins: 0, submits: 0, strokes: 0, segments: 0, failures: 0, submitsOk: 0, presentsShrunk: 0 };

    function _log(level, message, extra) {
        const fn = logger && typeof logger[level] === 'function'
            ? logger[level]
            : (typeof console !== 'undefined' && console && typeof console[level] === 'function'
                ? console[level] : null);
        if (!fn) return;
        try { extra === undefined ? fn.call(console, message) : fn.call(console, message, extra); }
        catch { /* 日志不影响主流程 */ }
    }

    /**
     * 视图：尺寸=画布逻辑尺寸、dpr=动态推导；scale/offset 与主批注路径同一份 state，
     * 但**画布坐标系**（VIEW_SPACE_CANVAS）下强制恒等——平移/缩放由容器 CSS
     * transform 独家承担，与主批注表面同一视图约定（见 wgpu-integration.js
     * 文件头「视图约定」）。VIEW_SPACE_SCREEN（缺省）下按 state 原样输出。
     */
    function resolve_view() {
        const cfg = getConfig() || {};
        const st = getState() || {};
        const w = Math.max(1, Number(cfg.canvasW) || 1);
        const h = Math.max(1, Number(cfg.canvasH) || 1);
        const scale = Number.isFinite(st.scale) ? st.scale : 1;
        const dpr = calc_preview_dpr(scale, cfg);
        return {
            w, h, dpr,
            scale: canvasSpace ? 1 : scale,
            offsetX: canvasSpace ? 0 : (Number.isFinite(st.canvasX) ? st.canvasX : 0),
            offsetY: canvasSpace ? 0 : (Number.isFinite(st.canvasY) ? st.canvasY : 0),
            space: canvasSpace ? VIEW_SPACE_CANVAS : VIEW_SPACE_SCREEN,
        };
    }

    /** 渲染选项：几何配置与 view 变换（与 wgpu-integration.geometry_options 同源） */
    function render_options(v) {
        const cfg = getConfig() || {};
        return {
            penEffectMode: cfg.penEffectMode,
            penMinWidthRatio: cfg.penMinWidthRatio,
            penWidth: cfg.penWidth,
            eraserSize: cfg.eraserSize,
            penColor: cfg.penColor,
            scale: v.scale,
            offsetX: v.offsetX,
            offsetY: v.offsetY,
        };
    }

    function ensure_canvas() {
        if (canvas) return canvas;
        const parent = (typeof container === 'function') ? container() : container;
        if (!parent || typeof parent.appendChild !== 'function') {
            throw new Error('预览容器不可用（container 缺失）');
        }
        if (typeof document === 'undefined' || typeof document.createElement !== 'function') {
            throw new Error('document 不可用');
        }
        const el = document.createElement('canvas');
        el.className = PREVIEW_CANVAS_CLASS;
        el.style.position = 'absolute';
        el.style.left = '0px';
        el.style.top = '0px';
        el.style.pointerEvents = 'none';
        el.style.zIndex = PREVIEW_Z_INDEX;   // 压过 GPU 批注画布（z-index 3）
        el.style.backgroundColor = 'transparent';
        el.style.visibility = 'hidden';
        parent.appendChild(el);
        canvas = el;
        return el;
    }

    /**
     * 复位批注层核心（同一画布）：离屏累积纹理下次渲染首帧 clear 重建，历史从零合成。
     * 已有核心时走 layer.reset()（保留 device / 已编译管线 / 缓冲容量）——逐笔重建
     * device 会重复编译 WGSL 管线，是预览起笔延迟的大头；仅在首次或已销毁时新建。
     */
    function reset_layer() {
        if (layer && !layer.destroyed && layer.reset()) return layer;
        if (layer) {
            try { layer.destroy(); } catch { /* 设备可能已失效 */ }
            layer = null;
        }
        layer = create_annotation_layer({ canvas, backend });
        return layer;
    }

    function _hide() {
        if (canvas) canvas.style.visibility = 'hidden';
    }

    function _show() {
        if (canvas) canvas.style.visibility = '';
    }

    /** 置为不可用（sticky）：销毁表面并回调调用方回退 Canvas2D overlay */
    function deactivate(reason) {
        stats.failures += 1;
        unavailable = true;
        activeFlag = false;
        try { if (layer) layer.destroy(); } catch { /* 设备可能已失效 */ }
        layer = null;
        if (canvas && canvas.parentNode) {
            try { canvas.parentNode.removeChild(canvas); } catch { /* 节点可能已移除 */ }
        }
        canvas = null;
        _log('info', `[preview-stage] WebGPU 实时预览不可用（${reason}），回退 Canvas2D overlay`);
        const hook = hooks.onInactive;
        if (typeof hook === 'function') {
            try { hook(reason); } catch (err) { _log('warn', '[preview-stage] onInactive 钩子执行失败：', err); }
        }
    }

    /** 段表包络（画布坐标）：点集 min/max 外扩最大半宽 + 2px AA 余量；无有效点返回 null */
    function _segments_rect(items) {
        let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity, half = 0;
        for (const it of items) {
            for (let k = 0; k < 2; k++) {
                const x = k === 0 ? it.fromX : it.toX;
                const y = k === 0 ? it.fromY : it.toY;
                if (!Number.isFinite(x) || !Number.isFinite(y)) continue;
                if (x < minX) minX = x;
                if (x > maxX) maxX = x;
                if (y < minY) minY = y;
                if (y > maxY) maxY = y;
            }
            const hw = (Number(it.lineWidth) || 0) / 2;
            if (hw > half) half = hw;
        }
        if (!(minX <= maxX)) return null;
        const pad = half + 2;
        return { x: minX - pad, y: minY - pad, x2: maxX + pad, y2: maxY + pad };
    }

    /**
     * 合并包络盒并向外对齐到 4px 网格（dpr 是 0.25 的倍数 → 物理像素恒为整数，
     * 子矩形合成与整幅表面共用同一像素网格）。超出当前盒时额外留 25% 余量，
     * 减少同一笔内的反复扩盒（每次扩盒都会重建交换链）。
     */
    function _merge_rect(cur, add) {
        if (!add) return cur;
        const ax = Math.floor(add.x / 4) * 4;
        const ay = Math.floor(add.y / 4) * 4;
        const ax2 = Math.ceil(add.x2 / 4) * 4;
        const ay2 = Math.ceil(add.y2 / 4) * 4;
        if (!cur) return { x: ax, y: ay, x2: ax2, y2: ay2 };
        let { x, y, x2, y2 } = cur;
        if (ax < x || ay < y || ax2 > x2 || ay2 > y2) {
            const padX = Math.max(16, Math.round((x2 - x) * 0.25));
            const padY = Math.max(16, Math.round((y2 - y) * 0.25));
            x = Math.min(x, ax) - padX;
            y = Math.min(y, ay) - padY;
            x2 = Math.max(x2, ax2) + padX;
            y2 = Math.max(y2, ay2) + padY;
        }
        return { x, y, x2, y2 };
    }

    /** 把当前包络盒应用到画布元素定位与交换链子矩形（裁剪到画布范围） */
    function _apply_present_rect() {
        if (!strokeRect || !view || !layer) return;
        const w = view.w, h = view.h;
        const x = Math.max(0, Math.min(w - 1, strokeRect.x));
        const y = Math.max(0, Math.min(h - 1, strokeRect.y));
        const x2 = Math.max(x + 1, Math.min(w, strokeRect.x2));
        const y2 = Math.max(y + 1, Math.min(h, strokeRect.y2));
        const dpr = view.dpr;
        canvas.style.left = x + 'px';
        canvas.style.top = y + 'px';
        canvas.style.width = (x2 - x) + 'px';
        canvas.style.height = (y2 - y) + 'px';
        const applied = layer.set_present_rect({
            x: Math.round(x * dpr),
            y: Math.round(y * dpr),
            w: Math.round((x2 - x) * dpr),
            h: Math.round((y2 - y) * dpr),
        });
        if (applied) stats.presentsShrunk += 1;
    }

    /** 追加段后更新包络盒；变化时应用（无变化零开销） */
    function _track_rect(items) {
        const merged = _merge_rect(strokeRect, _segments_rect(items));
        if (!merged) return;
        if (strokeRect && merged.x === strokeRect.x && merged.y === strokeRect.y
            && merged.x2 === strokeRect.x2 && merged.y2 === strokeRect.y2) return;
        strokeRect = merged;
        _apply_present_rect();
    }

    /** 段表 → 一条普通 stroke（storedWidths 逐段宽度与实时预览一致，提交后复用同一份真值） */
    function build_stroke(items) {
        const first = items[0];
        const isErase = first.type === 'erase';
        const stroke = {
            type: isErase ? 'erase' : 'draw',
            color: first.color,
            lineWidth: first.lineWidth,
            points: items.map((c) => ({ fromX: c.fromX, fromY: c.fromY, toX: c.toX, toY: c.toY })),
            storedWidths: items.map((c) => c.lineWidth),
        };
        if (isErase) stroke.eraserSize = first.lineWidth;
        return stroke;
    }

    /** 立即提交一条 stroke（在链尾执行，不重复入链） */
    async function submit_now(items) {
        const stroke = build_stroke(items);
        lastSubmit = { items: items.slice(), stroke };
        const opts = render_options(view || resolve_view());
        const ok = await layer.render_strokes([stroke], opts);
        if (!ok) {
            deactivate('render_strokes 返回失败');
            return false;
        }
        stats.strokes += 1;
        return true;
    }

    /**
     * 一条笔画开始：自建表面（必要时）并重置核心，把当前历史全量合成进去。
     * @param {Array<Object>} [strokes] - 历史笔画（committed 提交序列）
     * @returns {Promise<boolean>} true=预览表面就绪
     */
    async function begin(strokes = []) {
        if (destroyed || unavailable) return false;
        stats.begins += 1;
        chain = chain.then(async () => {
            try {
                const el = ensure_canvas();
                // 新一笔从整幅表面开始（上一笔的子矩形作废；resize 会按它重设交换链）
                if (layer && typeof layer.set_present_rect === 'function') layer.set_present_rect(null);
                reset_layer();
                const v = resolve_view();
                view = v;
                strokeRect = null;
                layer.resize(v.w, v.h, v.dpr);
                el.style.left = '0px';
                el.style.top = '0px';
                el.style.width = v.w + 'px';
                el.style.height = v.h + 'px';
                const list = Array.isArray(strokes) ? strokes : [];
                const opts = render_options(v);
                // 文档级一次铺底：单 pass + 单次合成（旧路径逐 run 渲染 = 每 run 一次
                // 全屏合成，历史里 draw/erase 交错越多越贵）；顺序语义由驻留管线保持。
                // 空历史不提交：离屏留待增量首帧 clear（与旧行为一致）。
                if (list.length > 0) {
                    const ok = await layer.render_document(list, opts);
                    if (!ok) throw new Error('document 渲染失败');
                }
                activeFlag = true;
                _show();
                return true;
            } catch (err) {
                deactivate(err && err.message ? err.message : String(err));
                return false;
            }
        }).catch(() => false);
        return chain;
    }

    /**
     * 追加一次 flush 的增量段（一条普通 stroke；draw/erase 分组与全量路径一致）。
     * @param {Array<{type:string,fromX:number,fromY:number,toX:number,toY:number,color:string,lineWidth:number}>} items
     * @returns {Promise<boolean>} true=已提交；false=未激活/已失败（已触发回退）
     */
    async function submit_segments(items = []) {
        if (destroyed || unavailable || !activeFlag || !layer) return false;
        const list = Array.isArray(items) ? items : [];
        if (list.length === 0) return true;
        stats.submits += 1;
        stats.segments += list.length;
        chain = chain.then(async () => {
            if (destroyed || unavailable || !activeFlag || !layer) return false;
            try {
                _track_rect(list);   // 交换链收缩到本笔包络盒（合成面积 ∝ 笔画，不是整屏）
                const ok = await submit_now(list);
                if (ok) stats.submitsOk += 1;
                return ok;
            } catch (err) {
                deactivate(err && err.message ? err.message : String(err));
                return false;
            }
        }).catch(() => false);
        return chain;
    }

    /**
     * 一条笔画结束：补末段收尾（与 overlay tail 同构的 3 段节点），随后销毁
     * 预览表面。销毁后本会话不残留预览像素——提交后的全量渲染只在主表面进行。
     * @param {Array<Object>} [tail] - 末段收尾段表（空 = 无收尾）
     * @returns {Promise<boolean>}
     */
    async function end(tail = []) {
        if (destroyed) return false;
        const tailItems = Array.isArray(tail) ? tail : [];
        chain = chain.then(async () => {
            if (destroyed || unavailable || !activeFlag || !layer) return false;
            try {
                if (tailItems.length > 0) {
                    _track_rect(tailItems);
                    await submit_now(tailItems);
                }
            } catch (err) {
                _log('warn', '[preview-stage] 末段收尾失败：', err);
            }
            activeFlag = false;
            _hide();
            // 保留核心与 device（下一笔 begin 复用；离屏内容由 reset 清空后再合成历史），
            // 只复位表面：预览像素不残留，且不逐笔重复编译管线。
            try { if (layer) layer.reset(); } catch { /* 设备可能已失效 */ }
            return true;
        }).catch(() => false);
        return chain;
    }

    /** 销毁：幂等；移除画布、销毁批注层，之后 begin/submit/end 全为空路径 */
    function destroy() {
        if (destroyed) return;
        destroyed = true;
        activeFlag = false;
        unavailable = true;
        chain = chain.catch(() => {});
        try { if (layer) layer.destroy(); } catch { /* 设备可能已失效 */ }
        layer = null;
        if (canvas && canvas.parentNode) {
            try { canvas.parentNode.removeChild(canvas); } catch { /* 节点可能已移除 */ }
        }
        canvas = null;
    }

    /** 无副作用探测：开关为 webgpu 且 navigator.gpu 存在 */
    function is_available() {
        if (destroyed) return false;
        const cfg = getConfig() || {};
        if (cfg.annotationBackend !== 'webgpu') return false;
        const gpu = (typeof navigator !== 'undefined' && navigator) ? navigator.gpu : undefined;
        return !!gpu;
    }

    return {
        backend: 'preview-stage',
        /** 无副作用探测（不创建资源） */
        get available() { return is_available(); },
        /** 表面是否正在承载预览 */
        get active() { return activeFlag && !destroyed; },
        /** 是否已 sticky 不可用（本会话不再尝试） */
        get unavailable() { return unavailable; },
        get destroyed() { return destroyed; },
        /** 当前画布（诊断；预览进行中可见，空闲期隐藏） */
        get canvas() { return canvas; },
        /** 当前视图（begin 时解析；空闲期 null） */
        get view() { return view; },
        /** 最近一次提交的段表/笔画（诊断与测试） */
        get last_submit() { return lastSubmit; },
        get stats() {
            return Object.assign({}, stats, {
                active: activeFlag,
                unavailable,
                surface: view ? { w: view.w, h: view.h, dpr: view.dpr } : null,
            });
        },
        begin,
        submit_segments,
        end,
        destroy,
    };
}