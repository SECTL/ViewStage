/**
 * 渲染后端调度器 —— WebGPU / Canvas2D 隔离层（2026-12-14 架构决策）
 *
 * 定位：
 *   批注渲染全量迁移 WebGPU，原 Canvas2D 算法全量保留在专用模块中用于回退。
 *   本模块是两者之间**唯一的决策点**，对调用方暴露统一接口：
 *
 *     { name, init(), prewarm(), render_strokes(strokes, view), sync_view(view),
 *       export_image(opts), destroy(), stats, available, active_backend }
 *
 * 策略（状态机，见下）：
 *   - annotationBackend === 'webgpu' 且 navigator.gpu 存在 → WebGPU 优先；
 *   - 开关关闭 / 无 navigator.gpu / 初始化失败 / 运行期失败
 *     → **整体回退 Canvas2D 且本次会话不再尝试 WebGPU（sticky fallback）**。
 *
 * 隔离承诺：
 *   - 两个后端零共享状态：本调度器只保存「谁在干活」的决策，不持有任何
 *     绘制状态；后端内部状态各管各（wgpu 表面归 WebGPU 后端，瓦片归 Canvas2D 后端）；
 *   - 任一时刻只有一个后端向表面绘制：回退时先销毁 WebGPU 表面，再交给 Canvas2D；
 *   - Canvas2D 路径不加载任何 wgpu/* 模块：WebGPU 后端内部对
 *     ../wgpu/wgpu-integration.js 是**惰性动态 import**，本调度器只在
 *     「已决策走 WebGPU」后才会触达它；开关关闭时连 WebGPU 后端都不创建。
 */

import { create_canvas2d_backend } from './canvas2d-backend.js';
import { create_webgpu_backend } from './webgpu-backend.js';

/** 后端名常量 */
export const BACKEND_WEBGPU = 'webgpu';
export const BACKEND_CANVAS2D = 'canvas2d';

/** 后端优先级清单（从高到低）：调度顺序，非并发清单 */
export const BACKEND_PRIORITY = [BACKEND_WEBGPU, BACKEND_CANVAS2D];

/**
 * 调度器状态机阶段：
 *   undecided —— 尚未初始化（零副作用，preferred_backend() 只读探测）
 *   webgpu    —— WebGPU 后端接管（唯一绘制者）
 *   canvas2d  —— Canvas2D 接管（终态：或为默认选择，或为 sticky 回退）
 *
 * 迁移：
 *   undecided ──init(): 开关关闭/无 GPU──────────────► canvas2d（非回退）
 *   undecided ──init(): WebGPU 初始化失败────────────► canvas2d（sticky 回退）
 *   undecided ──init(): WebGPU 就绪──────────────────► webgpu
 *   webgpu    ──render_strokes / sync_view 运行期失败► canvas2d（sticky 回退）
 *   canvas2d  ──►（无出边：本会话不再尝试 WebGPU）
 */
export const SCHEDULER_PHASES = Object.freeze({
    UNDECIDED: 'undecided',
    WEBGPU: 'webgpu',
    CANVAS2D: 'canvas2d',
});

/**
 * 创建渲染后端调度器。
 * @param {Object} [options]
 * @param {HTMLElement|(() => HTMLElement)} [options.container] - 批注画布容器（canvasWrapper）
 * @param {() => Object} [options.getConfig] - 读 DRAW_CONFIG
 * @param {() => Object} [options.getState] - 读全局 state（scale / canvasX / canvasY）
 * @param {() => Array<Object>} [options.getStrokes] - 读当前笔画历史
 * @param {Object} [options.hooks] - 既有管线委派钩子（Canvas2D 后端专用，main.js 注入）
 * @param {() => Promise<void>|void} [options.hooks.renderAllStrokes] - 瓦片全量重绘
 * @param {(scale: number) => void} [options.hooks.updateTileDpr] - 瓦片 DPR 更新
 * @param {(scale: number) => void} [options.hooks.updateOverlayDpr] - overlay DPR 更新
 * @param {(reason: string) => void} [options.hooks.onFallback] - sticky 回退时调用一次（补齐瓦片表面）
 * @param {Object} [options.rasterizer] - Canvas2D 导出栅格化注入（见 canvas2d-backend）
 * @param {Function} [options.exportImage] - 旧算法栅格化导出助手（注入给 WebGPU 后端；
 *        缺省时 WebGPU 的 export_image 委托 Canvas2D 后端的同一助手，见 webgpu-backend 注释）
 * @param {Function} [options.createCanvas2dBackend] - 注入 Canvas2D 后端工厂（测试隔离）
 * @param {Function} [options.createWebgpuBackend] - 注入 WebGPU 后端工厂（测试隔离；
 *        注入后绝不触发 wgpu 模块的动态 import）
 * @param {{info?: Function, warn?: Function}} [options.logger] - 日志注入（默认 console）
 * @returns {Object} 调度器句柄（统一接口）
 */
export function create_render_backend_scheduler(options = {}) {
    const {
        container = null,
        getConfig = () => ({}),
        getState = () => ({}),
        getStrokes = () => [],
        hooks = {},
        rasterizer = null,
        exportImage = null,
        createCanvas2dBackend = create_canvas2d_backend,
        createWebgpuBackend = create_webgpu_backend,
        logger = null,
    } = options;

    // ---- 调度状态（只含「谁在干活」的决策，不含任何绘制状态） ----
    let backendCanvas2d = null;
    let backendWebgpu = null;
    let phase = SCHEDULER_PHASES.UNDECIDED;
    let fellBack = false;          // sticky：一旦为 true，本会话不再尝试 WebGPU
    let fallbackReason = '';
    let webgpuAttempted = false;   // 是否曾尝试创建/初始化 WebGPU 后端
    let renderCount = 0;           // 调度器成功完成的渲染次数
    let fallbackCount = 0;         // 回退次数（同一次会话最多 1 次有效回退 + 幂等重入）
    let lastRenderMs = 0;
    let destroyed = false;
    let initPromise = null;        // init() 去重：并发调用共享同一个 Promise

    const _now = () => (typeof performance !== 'undefined' && performance.now)
        ? performance.now() : Date.now();
    const _elapsed = (t0) => Math.max(0, _now() - t0);

    /** 日志：默认 console，可注入静默 logger（测试） */
    function _log(level, message, extra) {
        const fn = logger && typeof logger[level] === 'function'
            ? logger[level]
            : (typeof console !== 'undefined' && console && typeof console[level] === 'function'
                ? console[level] : null);
        if (!fn) return;
        try { extra === undefined ? fn.call(console, message) : fn.call(console, message, extra); }
        catch { /* 日志不影响主流程 */ }
    }

    // ==================== 后端装配（惰性，零泄漏） ====================

    /** Canvas2D 回退后端：经注入钩子委托 main.js 既有瓦片/overlay 管线 */
    function ensure_canvas2d() {
        if (!backendCanvas2d) {
            backendCanvas2d = createCanvas2dBackend({
                getState, getConfig, getStrokes, hooks, rasterizer,
            });
        }
        return backendCanvas2d;
    }

    /** WebGPU 后端：容器懒求值（dom.canvasWrapper 在 main.js 后声明） */
    function ensure_webgpu() {
        if (!backendWebgpu) {
            const target = (typeof container === 'function') ? container() : container;
            // 导出委托：未显式注入助手时，WebGPU 复用 Canvas2D 后端的旧算法栅格化
            // （webgpu-backend.js 顶部注释所记录的过渡方案）
            const exportHelper = (typeof exportImage === 'function')
                ? exportImage
                : ((opts) => ensure_canvas2d().export_image(opts));
            backendWebgpu = createWebgpuBackend({
                container: target,
                getConfig, getState, getStrokes,
                exportImage: exportHelper,
                // 运行期失败 → 立即 sticky 回退 + Canvas2D 全量补绘（不等下一次
                // 渲染入口；sync_view fire-and-forget 的异步失败也经此汇聚）
                onFailure: (reason) => handle_webgpu_runtime_failure(reason),
            });
        }
        return backendWebgpu;
    }

    // ==================== 策略判定（纯函数，零副作用） ====================

    /**
     * 无副作用探测首选后端：只读开关与 navigator.gpu。
     * 不创建后端实例、不初始化、不 import 任何 wgpu 模块。
     * @returns {'webgpu'|'canvas2d'}
     */
    function preferred_backend() {
        if (destroyed) return BACKEND_CANVAS2D;
        const cfg = getConfig() || {};
        if (cfg.annotationBackend !== 'webgpu') return BACKEND_CANVAS2D;
        const gpu = (typeof navigator !== 'undefined' && navigator) ? navigator.gpu : undefined;
        return gpu ? BACKEND_WEBGPU : BACKEND_CANVAS2D;
    }

    /** 配置请求的后端名（不含 navigator.gpu 判定） */
    function requested_backend() {
        const cfg = getConfig() || {};
        return cfg.annotationBackend === 'webgpu' ? BACKEND_WEBGPU : BACKEND_CANVAS2D;
    }

    // ==================== 状态机 ====================

    /**
     * sticky 整体回退：Canvas2D 成为唯一后端，本次会话不再尝试 WebGPU。
     * 幂等——重复调用只有第一次触发 onFallback 钩子。
     * @param {string} [reason]
     * @returns {boolean} 本次调用是否首次进入回退态
     */
    function fallback_to_canvas2d(reason = '') {
        const first = !fellBack;
        fellBack = true;
        if (phase !== SCHEDULER_PHASES.CANVAS2D) phase = SCHEDULER_PHASES.CANVAS2D;
        if (reason) fallbackReason = reason;
        // 先彻底断开 WebGPU 表面，再让 Canvas2D 接手：杜绝同一表面双绘制者
        if (backendWebgpu) {
            try { backendWebgpu.destroy(); } catch { /* 设备可能已失效 */ }
        }
        if (first) {
            fallbackCount += 1;
            _log('info', `[render-backend] WebGPU 不可用（${fallbackReason || '未知原因'}），批注渲染整体回退 Canvas2D（本会话不再重试）`);
            const hook = hooks.onFallback;
            if (typeof hook === 'function') {
                try { hook(fallbackReason); } catch (err) { _log('warn', '[render-backend] 回退钩子执行失败：', err); }
            }
        }
        return first;
    }

    /**
     * WebGPU 运行期失败通知（经 webgpu 后端的 onFailure 注入 → integration 的
     * onRuntimeFailure，失败唯一汇聚点）：render_strokes 同步失败与 sync_view
     * fire-and-forget 的异步失败（后者到不了 render_strokes 的返回值）都经此处
     * → 立即 sticky 回退，不等下一次渲染入口。回退后瓦片表面只补不绘：全量
     * 重绘恢复历史（读全局笔画，含最新一笔）。
     * @param {string} [reason]
     */
    function handle_webgpu_runtime_failure(reason) {
        if (destroyed || phase !== SCHEDULER_PHASES.WEBGPU) return;
        const first = fallback_to_canvas2d(reason || 'WebGPU 运行期失败');   // 幂等：onFallback 补瓦片只跑一次
        if (first) {
            // 回退后瓦片表面只补不绘：全量重绘恢复历史（读全局笔画，含最新一笔）
            Promise.resolve().then(() => delegate_canvas2d(null, {}))
                .catch((err) => _log('warn', '[render-backend] 回退补绘失败：', err));
        }
    }

    /**
     * 初始化（幂等 / 去重）：决策后端，必要时惰性加载 WebGPU 接入层。
     * @returns {Promise<boolean>} true=WebGPU 接管；false=Canvas2D（默认或回退）
     */
    async function init() {
        if (destroyed) return false;
        if (phase !== SCHEDULER_PHASES.UNDECIDED) return phase === SCHEDULER_PHASES.WEBGPU;
        if (initPromise) return initPromise;

        initPromise = (async () => {
            if (preferred_backend() !== BACKEND_WEBGPU) {
                // 默认（开关关闭）或本机无 navigator.gpu：静态选择 Canvas2D，零 GPU 触碰
                phase = SCHEDULER_PHASES.CANVAS2D;
                _log('info', requested_backend() === BACKEND_WEBGPU
                    ? '[render-backend] navigator.gpu 不可用，批注渲染保持 Canvas2D'
                    : '[render-backend] 批注渲染后端为 canvas2d（默认现状管线）');
                return false;
            }
            webgpuAttempted = true;
            let backend = null;
            let ok = false;
            let reason = '';
            try {
                backend = ensure_webgpu();
                ok = await backend.init();
            } catch (err) {
                ok = false;
                reason = err && err.message ? err.message : String(err);
            }
            if (ok && backend && !backend.failed && !backend.destroyed && backend.available) {
                phase = SCHEDULER_PHASES.WEBGPU;
                _log('info', '[render-backend] WebGPU 后端接管批注渲染');
                return true;
            }
            fallback_to_canvas2d(
                (backend && backend.fail_reason) || reason || 'WebGPU 后端初始化失败');
            return false;
        })().finally(() => { initPromise = null; });

        return initPromise;
    }

    /**
     * 启动预热：仅在 WebGPU 已接管（phase=webgpu）时生效；**不触发后端决策**
     * （undecided → false 零副作用——调用方应先 init()）。
     * @returns {Promise<boolean>}
     */
    async function prewarm() {
        if (destroyed) return false;
        if (phase === SCHEDULER_PHASES.WEBGPU && backendWebgpu) {
            try { return await backendWebgpu.prewarm(); } catch { return false; }
        }
        return false;
    }

    /** 委派 Canvas2D 后端渲染（既有瓦片/overlay 管线经注入钩子，旧算法零改动） */
    async function delegate_canvas2d(strokes, view = {}) {
        const backend = ensure_canvas2d();
        const t0 = _now();
        let ok = false;
        try {
            // strokes 仅作诊断传递：瓦片管线自行读取全局笔画历史（与改造前一致）
            ok = await backend.render_strokes(strokes, view || {});
        } catch (err) {
            _log('warn', '[render-backend] Canvas2D 渲染失败：', err);
            ok = false;
        }
        if (ok) { lastRenderMs = _elapsed(t0); renderCount += 1; }
        return ok;
    }

    /**
     * 渲染入口：按策略选后端；WebGPU 运行期失败即整体回退并由 Canvas2D 补绘一次。
     * @param {Array<Object>} strokes
     * @param {Object} [view] - { canvasX, canvasY, scale, dpr?, bounds? }
     *        bounds（可选）：局部脏矩形，透传既有瓦片管线的局部重绘优化
     * @returns {Promise<boolean>} true=本次已由某一后端渲染；false=未渲染（无钩子/已销毁）
     */
    async function render_strokes(strokes, view = {}) {
        if (destroyed) return false;
        if (phase === SCHEDULER_PHASES.UNDECIDED) await init();

        if (phase === SCHEDULER_PHASES.WEBGPU && backendWebgpu) {
            const t0 = _now();
            let ok = false;
            try { ok = await backendWebgpu.render_strokes(strokes, view); }
            catch (err) { ok = false; }
            if (ok) { lastRenderMs = _elapsed(t0); renderCount += 1; return true; }
            // 运行期失败：await 期间 onRuntimeFailure 钩子可能已回退 + 全量补绘
            // （fellBack 已置位）——先快照是否已处理，再幂等回退（重入安全，
            // onFallback 只跑一次）；钩子已补绘则不再重复委派（语义：本次渲染
            // 已由某后端完成）。
            const handled = fellBack;
            fallback_to_canvas2d(backendWebgpu.fail_reason || 'render_strokes 失败');
            if (handled) return true;
            return delegate_canvas2d(strokes, view);
        }

        // Canvas2D 全权路径：默认选择或 sticky 回退后
        return delegate_canvas2d(strokes, view);
    }

    /**
     * 视图同步（缩放/平移收尾）。
     * WebGPU 接管时转交 WebGPU 后端；Canvas2D 时返回 false——DPR/尺寸同步仍由
     * 调用点（tile-renderer / overlay）负责，本层不重复触发同一更新。
     * @returns {boolean} 是否由 WebGPU 后端处理
     */
    function sync_view(view = {}, opts = {}) {
        if (destroyed) return false;
        if (phase === SCHEDULER_PHASES.UNDECIDED) return false;   // 未决策：零副作用
        if (phase === SCHEDULER_PHASES.WEBGPU && backendWebgpu) {
            let ok = false;
            let threw = null;
            try { ok = backendWebgpu.sync_view(view, opts); }
            catch (err) { threw = err; ok = false; }
            if (ok) return true;
            // 「尚未渲染 → 无表面」不是失败（wgpu-integration.sync_view 在 !canvas 时返回 false），
            // 只有后端明确置 failed（或抛异常）才判定为运行期失败并整体回退
            if (!threw && !backendWebgpu.failed) return false;
            fallback_to_canvas2d(backendWebgpu.fail_reason
                || (threw && threw.message ? threw.message : 'sync_view 失败'));
            // 同步收尾路径不等待异步补绘（与 wgpu-integration.sync_view 同策略），
            // 由 Canvas2D 钩子补齐被跳过的瓦片表面并全量重绘一次
            Promise.resolve()
                .then(() => delegate_canvas2d(null, view))
                .catch((err) => _log('warn', '[render-backend] 回退补绘失败：', err));
            return false;
        }
        return false;
    }

    /**
     * 导出（拍照合成 / 历史压缩）：按当前策略选后端，均产出 PNG data URL。
     * 不触发 WebGPU 初始化（不因此加载 wgpu 模块）。
     * @returns {Promise<string|null>}
     */
    async function export_image(opts = {}) {
        if (destroyed) return null;
        let backend = null;
        if (phase === SCHEDULER_PHASES.WEBGPU && backendWebgpu
            && !backendWebgpu.destroyed && !backendWebgpu.failed) {
            backend = backendWebgpu;
        } else if (fellBack || preferred_backend() !== BACKEND_WEBGPU) {
            backend = ensure_canvas2d();
        } else {
            backend = ensure_webgpu();
        }
        if (!backend) return null;
        try { return await backend.export_image(opts); }
        catch (err) { _log('warn', '[render-backend] 导出失败：', err); return null; }
    }

    /** 销毁：幂等；销毁后 init/render/sync/export 全部为空路径 */
    function destroy() {
        if (destroyed) return;
        destroyed = true;
        try { if (backendWebgpu) backendWebgpu.destroy(); } catch { /* 设备可能已失效 */ }
        try { if (backendCanvas2d) backendCanvas2d.destroy(); } catch { /* 无资源可释放 */ }
    }

    // ==================== 统一接口 ====================

    const api = {
        name: 'render-backend',
        /** 当前阶段（状态机） */
        get phase() { return phase; },
        /** 是否已完成一次后端决策 */
        get initialized() { return !destroyed && phase !== SCHEDULER_PHASES.UNDECIDED; },
        /** 配置请求的后端（不含 navigator.gpu 判定） */
        get requested_backend() { return requested_backend(); },
        /** 无副作用探测的首选后端 */
        get preferred_backend() { return preferred_backend(); },
        /** 实际接管的后端：'webgpu' | 'canvas2d' */
        get active_backend() {
            return phase === SCHEDULER_PHASES.WEBGPU ? BACKEND_WEBGPU : BACKEND_CANVAS2D;
        },
        /** 当前后端是否可用（已销毁或 WebGPU failed 时为 false） */
        get available() {
            if (destroyed) return false;
            if (phase === SCHEDULER_PHASES.WEBGPU) {
                return !!(backendWebgpu && !backendWebgpu.failed && backendWebgpu.available);
            }
            return !(backendCanvas2d && backendCanvas2d.destroyed);
        },
        /** 是否发生过 sticky 回退 */
        get fell_back() { return fellBack; },
        get fallback_reason() { return fallbackReason; },
        /** 是否曾尝试（创建/初始化）WebGPU 后端——为 true 即代表可能已 import wgpu 模块 */
        get webgpu_attempted() { return webgpuAttempted; },
        /** 两个后端句柄（诊断/测试用；绘制仍只经调度器） */
        get backends() {
            return { webgpu: backendWebgpu, canvas2d: backendCanvas2d };
        },
        get destroyed() { return destroyed; },

        init,
        prewarm,
        render_strokes,
        sync_view,
        export_image,
        fallback_to_canvas2d,
        destroy,
        get stats() {
            return {
                backend: 'render-backend',
                phase,
                active_backend: api.active_backend,
                requested_backend: requested_backend(),
                destroyed,
                fell_back: fellBack,
                fallback_reason: fallbackReason,
                webgpu_attempted: webgpuAttempted,
                renders: renderCount,
                fallbacks: fallbackCount,
                lastRenderMs,
                strokes: (getStrokes() || []).length,
                backends: {
                    webgpu: backendWebgpu ? backendWebgpu.stats : null,
                    canvas2d: backendCanvas2d ? backendCanvas2d.stats : null,
                },
            };
        },
    };
    return api;
}