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
// PERF-PROBE（P1/P8，wgpu-perf-probe.js，默认关闭）：采集点全部由
// probe_measure(_async) 直接包裹或 probe_enabled() 一行守卫——禁用态零开销
// （透传：不读时钟、不建对象、不改模块状态）。探针模块零依赖、Node 安全。
// 相位嵌套语义（消费方按名取值，不要跨层求和）：
//   stage:submit ⊇ layer:render_document ⊇ 核心帧（resident_sync ⊇ geometry_build）；
//   stage:end ⊇ stage:submit（末段收尾）；stage:ensure_surface ⊇ layer:render_document（铺史）。
import {
    probe_count,
    probe_enabled,
    probe_measure,
    probe_measure_async,
} from './wgpu-perf-probe.js';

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
    const { canvas = null, penManager = null } = options;
    const requested = resolve_annotation_backend(options.backend);
    const rendererOptions = { ...(options.rendererOptions || {}) };
    // Allow sharing device/pipelines with another WGPU surface (e.g. tile integration <-> preview stage).
    const sharedGpu = options.sharedGpu || null;
    if (sharedGpu) {
        if (sharedGpu.device && !rendererOptions.sharedDevice) rendererOptions.sharedDevice = sharedGpu.device;
        if (sharedGpu.pipelines && !rendererOptions.sharedPipelines) rendererOptions.sharedPipelines = sharedGpu.pipelines;
        if (sharedGpu.maxTexDim && !rendererOptions.sharedMaxTexDim) rendererOptions.sharedMaxTexDim = sharedGpu.maxTexDim;
    }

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

    /**
     * render_document 本体（WebGPU 核心调用 + Canvas2D 回退）。抽出为独立函数供
     * 门面方法用 probe_measure_async 直接包裹（P1）：禁用态零开销（透传调用，
     * 不新建闭包），区间同时覆盖两条路径（同名累加，一次调用一份计时）。
     */
    async function _render_document_body(list, renderOptions) {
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
    }

    const api = {
        backend: requested,
        get requested_backend() { return requested; },
        get active_backend() { return active; },
        get ready() { return destroyed ? false : (active === 'webgpu' ? core.ready : true); },
        get core_renderer() { return core; },
        get destroyed() { return destroyed; },
        get_shared_gpu_resources() {
            if (!core) return { device: null, pipelines: null, maxTexDim: 0 };
            return {
                device: typeof core._device === 'function' ? core._device() : null,
                pipelines: typeof core._pipelines === 'function' ? core._pipelines() : null,
                maxTexDim: typeof core._max_tex_dim === 'function' ? (core._max_tex_dim() || 0) : 0,
            };
        },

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
            // PERF-PROBE(P1): layer:render_document — 区间覆盖核心调用与 Canvas2D
            // 回退（_render_document_body 为闭包内独立函数：禁用态透传，零新增分配）
            return probe_measure_async('layer:render_document', _render_document_body, list, renderOptions);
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
    // Preview DPR: prefer explicit preview DPR; otherwise follow annotation DPR policy.
    if (cfg.wgpuPreviewDpr != null && cfg.wgpuPreviewDpr > 0) return cfg.wgpuPreviewDpr;
    if (cfg.dynamicDprEnabled === false) return cfg.dpr || 1;
    const baseDpr = cfg.baseDpr
        || (typeof window !== 'undefined' ? window.devicePixelRatio : 0)
        || 1;
    const minDpr = cfg.dprMin || 1;
    const maxDpr = (cfg.wgpuDprMax != null) ? Math.min((cfg.dprMax || 4), cfg.wgpuDprMax) : (cfg.dprMax || 4);
    const step = cfg.dprStep || 0.25;
    let dpr = (Number.isFinite(scale) ? scale : 1) * baseDpr;
    dpr = Math.ceil(dpr / step) * step;
    return Math.max(minDpr, Math.min(maxDpr, dpr));
}

/**
 * Cap DPR so the offscreen surface stays within a pixel budget.
 * Preserves aspect/coords (only lowers resolution) and never goes below 0.25.
 * @param {number} w logical width
 * @param {number} h logical height
 * @param {number} dpr
 * @param {number} [maxPixels]
 * @returns {number}
 */
function cap_dpr_for_budget(w, h, dpr, maxPixels = PREVIEW_MAX_SURFACE_PIXELS) {
    const ww = Math.max(1, Number(w) || 1);
    const hh = Math.max(1, Number(h) || 1);
    let out = (Number.isFinite(dpr) && dpr > 0) ? dpr : 1;
    const limit = (Number.isFinite(maxPixels) && maxPixels > 0) ? maxPixels : PREVIEW_MAX_SURFACE_PIXELS;
    const pixels = () => Math.ceil(ww * out) * Math.ceil(hh * out);
    if (pixels() <= limit) return out;
    // Scale DPR down to fit budget; keep it positive.
    const fit = Math.sqrt(limit / (ww * hh));
    out = Math.min(out, fit);
    // Guard against ceil() pushing us over budget.
    while (out > 0.25 && pixels() > limit) out = Math.max(0.25, +(out - 0.25).toFixed(4));
    if (pixels() > limit) {
        // Final fallback: derive a DPR that definitely fits.
        out = Math.max(0.25, Math.floor(fit * 1000) / 1000);
        while (out > 0.25 && pixels() > limit) out = Math.max(0.25, +(out - 0.25).toFixed(4));
    }
    return Math.max(0.25, out);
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
 * 包络盒外扩余量（px）。成本模型（4K 实测见 4k-baseline.md）：
 *  - present 成本 ∝ 呈现面积（≈0.7ns/px）→ 呈现盒保持紧凑，增长只是改交换链尺寸；
 *  - erase 的包络盒增长要整表重建历史（h200 累积 ≈2–5ms）→ 重放时把历史铺进一个
 *    更大的「历史矩形」（见 ERASE_HISTORY_PAD_*），后续增长落在其中就零重建。
 */
const DRAW_PAD_MIN = 16;
const DRAW_PAD_RATIO = 0.25;
/**
 * 包络盒增长量化步长（px）：盒只在跨越整格时变化。
 * 旧实现的余量按**当前盒** 25% 复利增长（1.5×/次），约 9 次越界就吃满整幅画布：
 * 之后每段增量都是整屏合成，且每次都重设交换链尺寸（D3D12 ResizeBuffers 需
 * 等在途 Present，是 UI 卡顿/阻塞的高风险点）。量化后增长按固定步长摊销。
 */
const DRAW_GROWTH_QUANTUM = 128;
/**
 * erase 重放时历史矩形的外扩：一次重建 ≈ 数百 px 见方的呈现成本，故一次铺大。
 * 呈现窗口仍只覆盖笔画包络盒（历史矩形只影响离屏绘制范围与重建判定）。
 */
const ERASE_HISTORY_PAD_MIN = 512;
const ERASE_HISTORY_PAD_RATIO = 0.5;
/**
 * Pixel budget for the preview offscreen surface (w*dpr * h*dpr).
 * When exceeded, preview DPR is capped (coords/aspect preserved) to limit GPU memory/bandwidth.
 */
const PREVIEW_MAX_SURFACE_PIXELS = 8_000_000;


/**
 * 创建实时预览 stage（WebGPU 接管时「进行中的一笔」的增量预览表面）。
 *
 * 语义（与 Canvas2D overlay 预览一一对应）：
 *  - begin(strokes)：一条笔画开始时调用。**只做状态记录**（历史、视图解析、
 *    复位标记）——不建画布、不建/复位核心、不渲染、不提交，画布保持隐藏。
 *    首段到达（或 end 的末段）才真正建立/使用表面：4K 下 begin 曾是整屏
 *    present（≈5.6ms）+ 历史累积的大头，懒化后这些成本只在需要时支付。
 *  - submit_segments(items)：一次 flush 的增量段（已含笔效宽度）作为一条
 *    普通 stroke 追加提交（draw/erase 分组与全量路径一致），离屏 load 保留
 *    既有内容——与 overlay 逐段累积同一模型，绝不重绘已画部分。
 *    首个增量段同时完成表面建立并把呈现子矩形收缩到笔画包络盒。
 *  - draw 笔画不铺历史：source-over 可结合，浏览器把「透明画布上的笔画」合成
 *    到主表面上与「先铺历史再画笔画」逐像素等价（预乘语义 S over H ==
 *    (S over ∅) over H）。预览表面只画自己，省掉一次历史累积。
 *  - erase 笔画需要历史像素做 destination-out：首个增量段先按包络盒铺历史
 *    （scissor = 呈现子矩形），再提交该段；包络盒后续增长时整表复位 →
 *    重建「历史 + 已提交段」→ 新包络盒（同一 pass，像素序列与原分段提交
 *    等价；EWG 无「只补画新露出的历史带」的接口，重建是唯一正确路径）。
 *  - end(tail)：一条笔画结束。先补末段收尾（与 overlay tail 同构的 3 段
 *    节点），再复位预览表面；该笔此后只由主路径全量渲染——**预览表面与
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
    const getSharedGpuResources = typeof options.getSharedGpuResources === 'function'
        ? options.getSharedGpuResources
        : null;

    let canvas = null;      // 预览画布（整条会话复用；核心跨笔复用）
    let layer = null;       // 当前批注层（首次真正渲染时创建；跨笔复用核心）
    let chain = Promise.resolve();  // 串行化异步提交，保证次序
    let activeFlag = false; // 本条笔画会话进行中（begin 置真、end 置假）
    let unavailable = false; // 本会话不再尝试（sticky：WebGPU 预览不可用）
    let destroyed = false;
    let view = null;        // begin 时解析的视图（整笔固定：与主表面同基准）
    let lastSubmit = null;  // 最近一次提交的段表（诊断/测试）
    // 当前预览 offscreen 的实际包络（逻辑画布坐标）= GPU 表面尺寸/原点。
    // 增长时重建表面并重放，避免为单笔预览保留整张高 DPR 画布。
    let activeSurfaceCss = null; // {x,y,w,h} 逻辑坐标，GPU 表面当前大小/原点
    // 本笔包络盒（画布坐标 CSS px，向 4px 网格外扩）：画布元素与交换链只覆盖它，
    // 合成面积随笔画而不是整屏增长（离屏表面仍是整幅画布）。
    let strokeRect = null;
    // ---- 延迟建立的表面状态（begin 只记录，首段/末段才触达 GPU） ----
    let surfaceReady = false;    // 本笔是否已建立/使用过表面（复位标记）
    let strokeKind = null;       // 本笔类型（'draw' | 'erase'），由首段决定
    // 本笔增量段累积表：预览每批都按「整笔全部段」重建同一条 stroke 再整表重绘，
    // 保证实时几何与提交后的完整笔画完全一致（按批切分会让曲线起点/法线/宽度在
    // 批边界错位，出现毛刺与台阶）。erase 的文档表 = begin 历史 + 当前预览笔画。
    let baseHistory = [];        // begin 记录的历史笔画（committed 快照）
    let previewItems = [];       // 本笔已收到的全部增量段
    let renderedPreviewStrokes = []; // 最近一次成功渲染的预览 stroke 表
    let historyPx = null;
    let eraseMergeBuf = []; // reusable merge buffer to avoid per-submit allocations on erase path        // erase：历史已铺过的物理矩形（增长落在其内 → 零重放）
    const stats = { begins: 0, submits: 0, strokes: 0, segments: 0, failures: 0, submitsOk: 0, presentsShrunk: 0, replays: 0 };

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
        const dpr = cap_dpr_for_budget(w, h, calc_preview_dpr(scale, cfg), cfg.wgpuPreviewMaxPixels);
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
        const origin = activeSurfaceCss;
        const ox = origin ? origin.x : 0;
        const oy = origin ? origin.y : 0;
        const scale = v.scale;
        return {
            penEffectMode: cfg.penEffectMode,
            penMinWidthRatio: cfg.penMinWidthRatio,
            penWidth: cfg.penWidth,
            eraserSize: cfg.eraserSize,
            penColor: cfg.penColor,
            ellipseStrokeEnabled: cfg.ellipseStrokeEnabled === true,
            scale,
            // Remap canvas-space stroke coords into the envelope-sized offscreen.
            offsetX: v.offsetX - ox * scale,
            offsetY: v.offsetY - oy * scale,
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
        const sharedGpu = getSharedGpuResources ? (getSharedGpuResources() || undefined) : (options.sharedGpu || undefined);
        // Only pass when it actually has a device (avoid locking in an empty stub).
        const effectiveShared = (sharedGpu && sharedGpu.device) ? sharedGpu : undefined;
        layer = create_annotation_layer({ canvas, backend, sharedGpu: effectiveShared });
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
     * 增长量化步长：小画布用细格（否则一段小笔画就吃满整个画布），大画布封顶
     * DRAW_GROWTH_QUANTUM。盒只在跨越整格时变化 → 交换链重设被摊销。
     * @returns {number}
     */
    function _growth_quantum() {
        const span = Math.max((view && view.w) || 0, (view && view.h) || 0);
        if (!(span > 0)) return DRAW_GROWTH_QUANTUM;
        return Math.max(16, Math.min(DRAW_GROWTH_QUANTUM, Math.round(span / 16)));
    }

    /**
     * 合并包络盒并向外对齐到 4px 网格（dpr 是 0.25 的倍数 → 物理像素恒为整数，
     * 子矩形合成与整幅表面共用同一像素网格）。超出当前盒时按**新增内容**尺寸
     * 外扩（不按当前盒复利），并把结果量化到增长步长。
     * @param {{x,y,x2,y2}|null} cur
     * @param {{x,y,x2,y2}|null} add
     * @param {number} [padMin] - 最小外扩（px）
     * @param {number} [padRatio] - 按新增内容尺寸的外扩比例
     */
    function _merge_rect(cur, add, padMin = DRAW_PAD_MIN, padRatio = DRAW_PAD_RATIO) {
        if (!add) return cur;
        const ax = Math.floor(add.x / 4) * 4;
        const ay = Math.floor(add.y / 4) * 4;
        const ax2 = Math.ceil(add.x2 / 4) * 4;
        const ay2 = Math.ceil(add.y2 / 4) * 4;
        // 余量按**新增内容**尺寸计算（固定下限），不按当前盒复利：
        // 盒大小收敛到「内容 + 余量」，不会因为反复小幅越界指数膨胀。
        const padX = Math.max(padMin, Math.round((ax2 - ax) * padRatio));
        const padY = Math.max(padMin, Math.round((ay2 - ay) * padRatio));
        let x = ax - padX;
        let y = ay - padY;
        let x2 = ax2 + padX;
        let y2 = ay2 + padY;
        if (cur) {
            x = Math.min(x, cur.x);
            y = Math.min(y, cur.y);
            x2 = Math.max(x2, cur.x2);
            y2 = Math.max(y2, cur.y2);
        }
        // 网格量化：跨越整格才扩盒（_track_rect 靠返回值相等判定「无变化」）。
        const Q = _growth_quantum();
        return {
            x: Math.floor(x / Q) * Q,
            y: Math.floor(y / Q) * Q,
            x2: Math.ceil(x2 / Q) * Q,
            y2: Math.ceil(y2 / Q) * Q,
        };
    }

    /**
     * 包络盒的归一化几何：CSS 盒（画布坐标，裁剪到画布范围）与交换链用的物理
     * 像素矩形（相对离屏表面）。首次铺底的 scissor 即此矩形；增长重放时历史
    /**
     * 当前笔画包络（逻辑画布坐标），用于 DOM 定位和 GPU 表面尺寸。
     */
    function _surface_css_rect() {
        if (!view) return null;
        // Erase preview renders full baseHistory; keep full-canvas surface so history outside preview envelope is not clipped.
        if (strokeKind === 'erase') return { x: 0, y: 0, w: view.w, h: view.h };
        if (!strokeRect) return null;
        const w = view.w, h = view.h;
        const x = Math.max(0, Math.min(w - 1, strokeRect.x));
        const y = Math.max(0, Math.min(h - 1, strokeRect.y));
        const x2 = Math.max(x + 1, Math.min(w, strokeRect.x2));
        const y2 = Math.max(y + 1, Math.min(h, strokeRect.y2));
        return { x, y, w: x2 - x, h: y2 - y };
    }

    function _same_rect(a, b) {
        return !!(a && b && a.x === b.x && a.y === b.y && a.w === b.w && a.h === b.h);
    }

    /** 把 DOM 画布定位到包络（逻辑坐标，canvas wrapper 的 CSS 坐标系内）。 */
    function _apply_surface_dom(css) {
        if (!canvas || !css) return;
        canvas.style.left = css.x + 'px';
        canvas.style.top = css.y + 'px';
        canvas.style.width = css.w + 'px';
        canvas.style.height = css.h + 'px';
    }

    /**
     * 追加点后更新包络。
     * @returns {boolean} 包络是否变化（变化时调用方可能需要扩表面/重放）
     */
    function _track_rect(items) {
        const merged = _merge_rect(strokeRect, _segments_rect(items), DRAW_PAD_MIN, DRAW_PAD_RATIO);
        if (!merged) return false;
        if (strokeRect && merged.x === strokeRect.x && merged.y === strokeRect.y
            && merged.x2 === strokeRect.x2 && merged.y2 === strokeRect.y2) return false;
        strokeRect = merged;
        return true;
    }

    /** 当前 GPU 表面（包络逻辑坐标）对应的像素尺寸。 */
    function _surface_px() {
        const dpr = (view && view.dpr) || 1;
        const css = activeSurfaceCss || _surface_css_rect() || { w: (view && view.w) || 1, h: (view && view.h) || 1 };
        return [
            Math.max(1, Math.ceil(css.w * dpr)),
            Math.max(1, Math.ceil(css.h * dpr)),
        ];
    }

    /** 整个当前表面的像素矩形。 */
    function _full_rect() {
        const [sw, sh] = _surface_px();
        return { x: 0, y: 0, w: sw, h: sh };
    }

    /** a 是否完全包含 b（像素坐标，均相对当前表面）。 */
    function _contains(a, b) {
        if (!a || !b) return false;
        return b.x >= a.x && b.y >= a.y
            && b.x + b.w <= a.x + a.w && b.y + b.h <= a.y + a.h;
    }

    /** 把画布逻辑坐标矩形映射到当前包络表面的像素矩形。 */
    function _canvas_to_surface_px(rect) {
        if (!rect) return null;
        const css = activeSurfaceCss || _surface_css_rect();
        const dpr = (view && view.dpr) || 1;
        const ox = (css && css.x) || 0;
        const oy = (css && css.y) || 0;
        const [sw, sh] = _surface_px();
        const x = Math.floor((rect.x - ox) * dpr);
        const y = Math.floor((rect.y - oy) * dpr);
        const x2 = Math.ceil((rect.x2 - ox) * dpr);
        const y2 = Math.ceil((rect.y2 - oy) * dpr);
        const cx = Math.max(0, Math.min(sw, x));
        const cy = Math.max(0, Math.min(sh, y));
        const cx2 = Math.max(cx, Math.min(sw, x2));
        const cy2 = Math.max(cy, Math.min(sh, y2));
        return { x: cx, y: cy, w: Math.max(1, cx2 - cx), h: Math.max(1, cy2 - cy) };
    }

    /** 在像素矩形上外扩 pad，裁剪到当前表面。 */
    function _pad_rect(rect, pad) {
        const [sw, sh] = _surface_px();
        const x = Math.max(0, rect.x - pad);
        const y = Math.max(0, rect.y - pad);
        const x2 = Math.min(sw, rect.x + rect.w + pad);
        const y2 = Math.min(sh, rect.y + rect.h + pad);
        return { x, y, w: x2 - x, h: y2 - y };
    }

    /** 段表中的连续同质段（同 type；draw 还要求同 color）→ 一条普通 stroke。 */
    function build_stroke(items) {
        const first = items[0];
        const isErase = first.type === 'erase';
        const stroke = {
            type: isErase ? 'erase' : 'draw',
            color: first.color,
            lineWidth: first.lineWidth,
            points: items.map((c) => ({ fromX: c.fromX, fromY: c.fromY, toX: c.toX, toY: c.toY })),
            storedWidths: items.map((c) => c.lineWidth),
            // 预览按整笔累积重建，几何层与提交后的完整笔画同一路径（含 tail 收尾），
            // 不再按批切分后禁止 tail（否则批边界与终点都会与最终结果不一致）。
        };
        if (isErase) stroke.eraserSize = first.lineWidth;
        return stroke;
    }

    /**
     * 段表 → 一组同质 stroke（按 type+color 连续分组，保持顺序）。
     * draw 按颜色拆分，避免多色批次塌缩为首色；erase 按类型保持擦除语义。
     */
    function build_strokes(items) {
        if (!items || items.length === 0) return [];
        const groups = [];
        let cur = null;
        for (let i = 0; i < items.length; i++) {
            const it = items[i];
            const type = it.type === 'erase' ? 'erase' : 'draw';
            const color = it.color;
            const same = cur && cur.type === type && (type === 'erase' || cur.color === color);
            if (!same) {
                cur = { type, color, items: [] };
                groups.push(cur);
            }
            cur.items.push(it);
        }
        return groups.map((g) => build_stroke(g.items));
    }

    /** 立即提交一批 stroke（在链尾执行，不重复入链） */
    async function submit_now(items, opts = {}) {
        const forceFullReplay = !!(opts && opts.forceFullReplay);
        // 累积全量段（尾段/统计/调试保持一致）。
        for (let i = 0; i < items.length; i++) previewItems.push(items[i]);
        const v = view || resolve_view();
        const ropts = render_options(v);
        let ok;
        if (strokeKind === 'erase') {
            // 橡皮擦：历史 + 当前预览橡皮擦，一次全量渲染。
            const strokes = probe_measure('stage:build_stroke', build_strokes, previewItems);
            lastSubmit = { items: previewItems.slice(), stroke: strokes[0] || null, strokes };
            const list = eraseMergeBuf;
            list.length = 0;
            for (let i = 0; i < baseHistory.length; i++) list.push(baseHistory[i]);
            for (let i = 0; i < strokes.length; i++) list.push(strokes[i]);
            const renderEraseDoc = async () => layer.render_document(list, {
                ...ropts,
                scissor: historyPx || _full_rect(),
            });
            ok = forceFullReplay
                ? await probe_measure_async('stage:replay', renderEraseDoc)
                : await renderEraseDoc();
            if (forceFullReplay) {
                stats.replays += 1;
                probe_count('erase_replays');
                const core = layer.core_renderer;
                if (core && typeof core.document_stats === 'function') {
                    probe_count('replay_sections', core.document_stats().sections);
                }
            }
            if (!ok) {
                deactivate('document 提交失败');
                return false;
            }
            renderedPreviewStrokes = strokes;
            stats.strokes += strokes.length;
            return true;
        } else {
            // draw：常规增量追加；表面重建后需要全量重放已累积的预览笔画。
            const fullReplay = forceFullReplay && previewItems.length > items.length;
            const deltaSource = fullReplay ? previewItems : items;
            const deltaStrokes = probe_measure('stage:build_stroke', build_strokes, deltaSource);
            lastSubmit = { items: previewItems.slice(), stroke: deltaStrokes[0] || null, strokes: deltaStrokes };
            if (deltaStrokes.length === 0) return true;

            if (fullReplay) {
                // 新 offscreen 是空的，必须全量渲染预览笔画。
                ok = await probe_measure_async('stage:replay', async () => layer.render_document(deltaStrokes, { ...ropts, scissor: _full_rect() }));
                if (!ok) {
                    deactivate('document �ύʧ��');
                    return false;
                }
                stats.replays += 1;
                probe_count('erase_replays');
                const core = layer.core_renderer;
                if (core && typeof core.document_stats === 'function') {
                    probe_count('replay_sections', core.document_stats().sections);
                }
                stats.strokes += deltaStrokes.length;
                return true;
            }

            // 增量追加：提供脏矩形 scissor（画布坐标 -> 包络表面像素坐标）。
            const dirty = _segments_rect(items);
            const dpr = (v && v.dpr) || 1;
            const scissor = dirty ? (() => {
                const [sw, sh] = _surface_px();
                const x1 = Math.floor((dirty.x * ropts.scale + ropts.offsetX) * dpr);
                const y1 = Math.floor((dirty.y * ropts.scale + ropts.offsetY) * dpr);
                const x2 = Math.ceil((dirty.x2 * ropts.scale + ropts.offsetX) * dpr);
                const y2 = Math.ceil((dirty.y2 * ropts.scale + ropts.offsetY) * dpr);
                const x = Math.max(0, Math.min(sw, x1));
                const y = Math.max(0, Math.min(sh, y1));
                const w = Math.max(0, Math.min(sw - x, x2 - x));
                const h = Math.max(0, Math.min(sh - y, y2 - y));
                return (w > 0 && h > 0) ? { x, y, w, h } : null;
            })() : null;
            ok = await layer.render_strokes(deltaStrokes, scissor ? { ...ropts, scissor } : ropts);
            if (!ok) {
                const full = build_strokes(previewItems);
                ok = await layer.render_document(full, ropts);
                if (!ok) {
                    deactivate('document 提交失败');
                    return false;
                }
                renderedPreviewStrokes = full;
                stats.strokes += full.length;
                return true;
            }
            stats.strokes += deltaStrokes.length;
            return true;
        }
    }

    /**
     * 首次真正渲染前建立表面（懒化：begin 不再支付这笔成本）：
     * 画布入容器 → 复用核心（复位离屏像素并保留驻留快照/device/管线/缓冲容量）→
     * 按冻结视图设尺寸 → **先**应用呈现子矩形（首帧即子矩形，不再整屏 present）。
     * erase 笔画在此把历史铺进「呈现盒 + 摊销余量」的历史矩形，draw 不铺历史。
     */
        async function _ensure_surface() {
        ensure_canvas();
        reset_layer();
        const css = _surface_css_rect();
        if (!css) throw new Error('preview surface rect missing');
        activeSurfaceCss = css;
        // 关键：GPU offscreen 按包络尺寸创建（不是整张画布），高 DPR 下显著降低显存/带宽。
        layer.resize(css.w, css.h, view.dpr);
        // 视口就是整个表面，不再使用子矩形 presentRect。
        if (typeof layer.set_present_rect === 'function') layer.set_present_rect(null);
        surfaceReady = true;
        probe_measure('stage:present_rect', _apply_surface_dom, css);
        if (strokeKind === 'erase' && baseHistory.length > 0) {
            // 只在包络表面内铺历史（renderer 会裁剪 scissor）。
            historyPx = _full_rect();
            const ok = await layer.render_document(baseHistory, {
                ...render_options(view),
                scissor: historyPx,
            });
            if (!ok) throw new Error('document 渲染失败');
        }
    }

    /**
     * erase 的包络盒增长：把「历史 + 已提交段」整体重画进新的历史矩形。
     * 同一次 render_document（一次 pass + 一次呈现），几何完全驻留：
     * forceFull 只清空离屏并全区间重绘，不重新镶嵌/上传历史。
     * 历史为空时无可见对象可擦，直接跳过（下一次提交在新盒内仍是空表面）。
     * @param {{x,y,w,h}} scissor - 历史矩形（物理像素，通常比呈现盒大一圈以摊销重画）
     */
    async function _replay_erase(scissor) {
        if (baseHistory.length === 0) return;
        // forceFull：驻留表不变（历史 + 已渲染预览笔画仍在），只清空离屏并按新 scissor
        // 全区间重画。旧路径靠 render_strokes 的 diverged 标记触发整表重建，
        // 会把整份历史重新镶嵌/上传（800 笔实测 ~0.5s/次，是卡顿的大头）。
        // Reuse merge buffer to avoid per-replay allocation.
        const replayList = eraseMergeBuf;
        replayList.length = 0;
        for (let i = 0; i < baseHistory.length; i++) replayList.push(baseHistory[i]);
        for (let i = 0; i < renderedPreviewStrokes.length; i++) replayList.push(renderedPreviewStrokes[i]);
        const ok = await layer.render_document(replayList, {
            ...render_options(view),
            scissor,
            forceFull: true,
        });
        if (!ok) throw new Error('document 重放失败');
        stats.replays += 1;
        // PERF-PROBE(P8): 重放成本镜像——erase_replays（stats.replays 的探针镜像，
        // KPI：稳态 erase 每笔 replays <= 1）+ replay_sections（重放涉及的驻留区段数，
        // 经核心 document_stats 读取；Canvas2D 回退无核心则只计次数）。
        if (probe_enabled()) {
            probe_count('erase_replays');
            const core = layer.core_renderer;
            if (core && typeof core.document_stats === 'function') {
                probe_count('replay_sections', core.document_stats().sections);
            }
        }
    }

    /**
     * 提交一批增量段（在链尾执行）：
     *  - 首批：建表面（首帧即子矩形）+ erase 铺历史，再提交；
     *  - 后续：包络盒增长时扩展呈现矩形。draw 到此为止；erase 若超出「历史已铺
     *    矩形」才整表重放（forceFull 重画，几何不重镶嵌；历史矩形按
     *    ERASE_HISTORY_PAD_* 外扩摊销后续增长，呈现窗口仍收回紧凑包络盒）。
     */
    async function _submit_batch(list) {
        let forceFullReplay = false;
        if (!surfaceReady) {
            strokeKind = list[0] && list[0].type === 'erase' ? 'erase' : 'draw';
            // PERF-PROBE(P1): stage:track_rect / stage:ensure_surface
            probe_measure('stage:track_rect', _track_rect, list);
            await probe_measure_async('stage:ensure_surface', _ensure_surface);
        } else if (probe_measure('stage:track_rect', _track_rect, list)) {
            const nextCss = _surface_css_rect();
            if (nextCss && !_same_rect(activeSurfaceCss, nextCss)) {
                // 包络增长：表面必须按新尺寸重建（真正的 viewport-sized offscreen）。
                // 重建会丢失旧 offscreen 内容，因此需要全量重放。
                activeSurfaceCss = nextCss;
                layer.resize(nextCss.w, nextCss.h, view.dpr);
                if (typeof layer.set_present_rect === 'function') layer.set_present_rect(null);
                _apply_surface_dom(nextCss);
                forceFullReplay = true;
                if (strokeKind === 'erase') {
                    // erase：新表面需要完整历史+预览笔画，submit_now 会全量渲染。
                    historyPx = _full_rect();
                }
            } else {
                // 包络未跨量化边界：仅保持 DOM（无 GPU 表面变化）。
                _apply_surface_dom(activeSurfaceCss || nextCss);
            }
        }
        const ok = await submit_now(list, { forceFullReplay });
        if (ok) _show();
        return ok;
    }

    /**
     * 一条笔画开始：**只记录状态**（历史 / 视图解析 / 复位标记）并置会话进行中。
     * 不建画布、不建/复位核心、不渲染、不提交；画布保持隐藏，首段或末段才
     * 真正建立/使用表面（4K 下 begin 的整屏 present 与历史累积由此消失）。
     * @param {Array<Object>} [strokes] - 历史笔画（committed 提交序列）
     * @returns {Promise<boolean>} true=已记录（表面尚未建立）
     */
    async function begin(strokes = []) {
        if (destroyed || unavailable) return false;
        stats.begins += 1;
        chain = chain.then(async () => {
            if (destroyed || unavailable) return false;
            // PERF-PROBE(P1): stage:begin（状态记录本体；禁用态零开销——
            // probe_measure_async 透传，语义与原代码一致）
            return probe_measure_async('stage:begin', async () => {
                baseHistory = Array.isArray(strokes) ? strokes.slice() : [];
                previewItems = [];
                renderedPreviewStrokes = [];
                view = resolve_view();
                strokeRect = null;
                activeSurfaceCss = null;
                strokeKind = null;
                surfaceReady = false;       // 延迟到首段提交时再创建 envelope-sized GPU 表面
                historyPx = null;
                lastSubmit = null;
                activeFlag = true;
                _hide();                    // 首次真正呈现之前画布保持隐藏
                return true;
            });
        }).catch(() => false);
        return chain;
    }

    /**
     * 追加一次 flush 的增量段（一条普通 stroke；draw/erase 分组与全量路径一致）。
     * 首个增量段才建立/使用表面并把呈现子矩形收缩到笔画包络盒。
     * @param {Array<{type:string,fromX:number,fromY:number,toX:number,toY:number,color:string,lineWidth:number}>} items
     * @returns {Promise<boolean>} true=已提交；false=未激活/已失败（已触发回退）
     */
    async function submit_segments(items = []) {
        if (destroyed || unavailable || !activeFlag) return false;
        const list = Array.isArray(items) ? items : [];
        if (list.length === 0) return true;
        stats.submits += 1;
        stats.segments += list.length;
        chain = chain.then(async () => {
            if (destroyed || unavailable || !activeFlag) return false;
            try {
                // PERF-PROBE(P1): stage:submit（整批提交墙钟：建表面/铺史/包络盒
                // 处理 + 本段提交；禁用态零开销——透传）
                const ok = await probe_measure_async('stage:submit', _submit_batch, list);
                if (ok) stats.submitsOk += 1;
                return ok;
            } catch (err) {
                if (!unavailable) deactivate(err && err.message ? err.message : String(err));
                return false;
            }
        }).catch(() => false);
        return chain;
    }

    /**
     * 一条笔画结束：补末段收尾（与 overlay tail 同构的 3 段节点），随后复位
     * 预览表面。销毁后本会话不残留预览像素——提交后的全量渲染只在主表面进行。
     * 若本笔从未有过增量段，末段是首次真正渲染（同样建表面、首帧即子矩形）。
     * @param {Array<Object>} [tail] - 末段收尾段表（空 = 无收尾）
     * @returns {Promise<boolean>}
     */
    async function end(tail = []) {
        if (destroyed) return false;
        const tailItems = Array.isArray(tail) ? tail : [];
        chain = chain.then(async () => {
            if (destroyed || unavailable || !activeFlag) return false;
            // PERF-PROBE(P1): stage:end（末段收尾 + 表面复位；禁用态零开销——透传。
            // 嵌套：末段收尾内部含 stage:submit，消费方按名取值勿跨层求和）
            return probe_measure_async('stage:end', async () => {
                try {
                    // 整笔预览几何已与提交后的完整笔画一致（含终点收尾），
                    // 旧「末段补 3 节点」只适用于按批切分模型，这里不再追加，
                    // 否则会在已完整的笔画末端多叠一段、且与最终提交形状不同。
                } catch (err) {
                    _log('warn', '[preview-stage] 末段收尾失败：', err);
                    if (!unavailable) deactivate(err && err.message ? err.message : String(err));
                }
                activeFlag = false;
                _hide();
                // 保留核心与 device（下一笔 begin 复用；离屏内容由 reset 清空后再铺底），
                // 只复位表面：预览像素不残留，且不逐笔重复编译管线。
                try { if (layer) layer.reset(); } catch { /* 设备可能已失效 */ }
                baseHistory = [];
                previewItems = [];
                renderedPreviewStrokes = [];
                eraseMergeBuf.length = 0;
                historyPx = null;
                activeSurfaceCss = null;
                strokeRect = null;
                return true;
            });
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

    /**
     * 预热：急切建立表面（画布入容器 + 创建批注层）并完成核心初始化
     * （requestAdapter/requestDevice/管线编译），再用一次隐藏的空文档渲染预热
     * 真实预览渲染路径（configure/离屏/合成绑定等），**不呈现可见像素、不开始
     * 笔画会话**（画布保持隐藏，渲染后 reset 清空表面）。
     * 目的：进入对照模式时把 GPU 冷启动成本从「第一笔」关键路径搬到进入对照的
     * 空档——窗格首笔实测 begin.wall 冷 600-1300ms vs 热 <50ms（见
     * wgpu-integration.prewarm 注释与 bench/4k-baseline.md），预览层与窗格调度器
     * 表面是两处独立的冷初始化，本预热消掉预览层这一处。
     * 预热好的 layer 由首笔 _ensure_surface → reset_layer() 复用（layer.reset()
     * 命中：保留 device / 已编译管线 / 缓冲容量）。
     * 失败：丢弃预热层并返回 false，**不置 unavailable**（瞬时失败不 sticky，
     * 首笔走既有惰性路径），不触发 onInactive 回退钩子。
     * @returns {Promise<boolean>} true=WebGPU 核心已就绪
     */
    async function prewarm() {
        if (destroyed || unavailable) return false;
        if (!is_available()) return false;   // 配置非 webgpu / 无 navigator.gpu：零副作用
        try {
            ensure_canvas();
            if (!layer) reset_layer();
            if (!layer) return false;
            const ok = await layer.when_ready();
            if (!ok || layer.active_backend !== 'webgpu') {
                // init 失败（layer 内部已回退 Canvas2D）：丢弃预热层，首笔按既有惰性
                // 路径重建——预热不留下半初始化状态
                try { layer.destroy(); } catch { /* 设备可能已失效 */ }
                layer = null;
                return false;
            }
            // 预热真实渲染路径（表面配置/离屏/合成），但不产生可见像素：
            // 画布仍 hidden，随后 reset() 清空离屏像素与表面状态，保留 device/管线/缓冲。
            // 只预热 device/管线，不做渲染/提交（避免提交命令，也避免分配大表面）。
            // 真正的表面在首段提交时按包络尺寸创建。
            return layer.active_backend === 'webgpu' && layer.ready;
        } catch {
            try { if (layer) layer.destroy(); } catch { /* 设备可能已失效 */ }
            layer = null;
            return false;
        }
    }

    return {
        backend: 'preview-stage',
        /** 无副作用探测（不创建资源） */
        get available() { return is_available(); },
        /** 本笔预览会话是否进行中（begin 置真、end 置假；表面可能尚未建立） */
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
                // 实际 GPU offscreen 表面尺寸（包络/viewport-sized）；未创建前回退到视图尺寸。
                surface: activeSurfaceCss
                    ? { w: activeSurfaceCss.w, h: activeSurfaceCss.h, dpr: (view && view.dpr) || 1 }
                    : (view ? { w: view.w, h: view.h, dpr: view.dpr } : null),
            });
        },
        begin,
        submit_segments,
        end,
        destroy,
        /** 预热（进入对照时调用；不渲染不呈现，失败不 sticky——见 prewarm 注释） */
        prewarm,
    };
}
