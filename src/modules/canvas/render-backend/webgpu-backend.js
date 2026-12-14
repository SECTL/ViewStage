/**
 * WebGPU 后端 —— 新渲染算法的唯一封装
 *
 * 定位（2026-12-14 架构决策）：
 *   批注渲染的新算法默认路径。与 Canvas2D 回退后端**完全隔离**：
 *   - 不 import 任何 Canvas2D 渲染模块（stroke-renderer / tile-renderer /
 *     batch-draw 一概不经由本后端触达交互渲染路径）；
 *   - 只依赖 wgpu-integration（WebGPU 接入层），其内部依赖第一阶段
 *     wgpu-stroke-geometry / wgpu-renderer / wgpu-shaders；
 *   - 失败即整体回退（销毁自身表面、置 failed），绝不与 Canvas2D 后端
 *     同时绘制同一表面。
 *
 * 导出（拍照 / 历史压缩）说明：WebGPU 纹理读回（copyTextureToBuffer →
 * base64）将在 wgpu-renderer 的所有权代理落地后经 options.readbackPng
 * 注入；在此之前 export_image 委托旧算法栅格化助手（导出不在交互渲染
 * 路径上，且两条路径产出同构的 PNG data URL）。
 */

/**
 * 创建 WebGPU 后端。
 * @param {Object} [options]
 * @param {HTMLElement} [options.container] - 批注画布挂载容器（canvasWrapper）
 * @param {() => Object} [options.getConfig]
 * @param {() => Object} [options.getState]
 * @param {() => Array<Object>} [options.getStrokes]
 * @param {Function} [options.createIntegration] - 注入 create_wgpu_integration（默认动态 import；测试隔离）
 * @param {Function} [options.exportImage] - 注入的栅格化导出（旧算法助手），缺省时 export_image 返回 null
 * @returns {Object} 后端句柄
 */
export function create_webgpu_backend(options = {}) {
    const {
        container = null,
        getConfig = () => ({}),
        getState = () => ({}),
        getStrokes = () => [],
        createIntegration = null,
        exportImage = null,
    } = options;

    let integration = null;     // wgpu-integration 实例（lazy）
    let initPromise = null;
    let destroyed = false;
    let failed = false;
    let failReason = '';

    /** 惰性加载接入层（动态 import 让 Canvas2D 回退路径完全不加载 wgpu 代码） */
    async function loadIntegration() {
        if (integration) return integration;
        if (!initPromise) {
            initPromise = (async () => {
                const factory = createIntegration
                    || (await import('../wgpu/wgpu-integration.js')).create_wgpu_integration;
                integration = factory({
                    container,
                    getConfig,
                    getState,
                    getStrokes,
                });
                return integration;
            })().catch((err) => {
                initPromise = null;
                throw err;
            });
        }
        return initPromise;
    }

    const api = {
        name: 'webgpu',
        /** 可用性：开关为 webgpu 且运行时存在 navigator.gpu（不创建任何资源） */
        get available() {
            if (destroyed) return false;
            const cfg = getConfig() || {};
            if (cfg.annotationBackend !== 'webgpu') return false;
            const gpu = (typeof navigator !== 'undefined' && navigator) ? navigator.gpu : undefined;
            return !!gpu;
        },
        get failed() { return failed; },
        get fail_reason() { return failReason; },
        get destroyed() { return destroyed; },
        get core() { return integration; },

        /** 初始化：仅在 available 为真时加载接入层；不可用返回 false 且零副作用 */
        async init() {
            if (destroyed || !api.available) return false;
            try {
                const layer = await loadIntegration();
                return !!(layer && layer.enabled);
            } catch (err) {
                failReason = err && err.message ? err.message : String(err);
                return false;
            }
        },

        /**
         * 渲染入口：全量提交（内部按 draw/erase run 保序）。
         * @returns {Promise<boolean>} true=已由 WebGPU 渲染；false=未启用/失败
         */
        async render_strokes(strokes, view = {}) {
            if (destroyed || !api.available) return false;
            try {
                const layer = await loadIntegration();
                const ok = await layer.render_all(strokes, view);
                if (!ok && layer.failed) {
                    failed = true;
                    failReason = layer.fail_reason || 'render_all 失败';
                    return false;
                }
                return ok;
            } catch (err) {
                failed = true;
                failReason = err && err.message ? err.message : String(err);
                return false;
            }
        },

        /** 视图同步（缩放/平移收尾） */
        sync_view(view = {}) {
            if (destroyed || failed || !api.available || !integration) return false;
            try {
                return integration.sync_view(view);
            } catch (err) {
                failed = true;
                failReason = err && err.message ? err.message : String(err);
                return false;
            }
        },

        /** 导出：委托注入的旧算法栅格化助手（读回能力落地前）；无助手返回 null */
        async export_image(opts = {}) {
            if (destroyed) return null;
            if (typeof exportImage !== 'function') return null;
            return exportImage(opts);
        },

        destroy() {
            if (destroyed) return;
            destroyed = true;
            try { integration?.destroy?.(); } catch { /* 设备可能已失效 */ }
            integration = null;
        },

        get stats() {
            return Object.assign(
                { backend: 'webgpu', destroyed, failed, failReason },
                integration && integration.stats ? integration.stats : {}
            );
        },
    };
    return api;
}