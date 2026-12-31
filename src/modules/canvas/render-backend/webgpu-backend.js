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
 * base64）能力已在 wgpu-renderer 落地（readback_pixels / readback_png），本后端
 * 经 options.readbackPng 注入该助手；export_image 优先走 GPU 读回，失败或缺注
 * 入时回落旧算法栅格化助手（导出不在交互渲染路径上，两条路径产出同构的
 * PNG data URL；读回失败不视为后端失败——不回退 Canvas2D 渲染，只换导出路径）。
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
 * @param {Function} [options.readbackPng] - 注入的 GPU 读回导出助手（可选，优先于
 *        exportImage）：(opts: {strokes?, width?, height?, renderOptions?}) =>
 *        Promise<string|null>，从 WebGPU 表面（缺省 strokes = 活体累积纹理）或一次性
 *        离屏渲染（传入 strokes = 该组笔画，透明底）读回并产出 PNG data URL；
 *        返回 null / 抛错时 export_image 自动回落 exportImage（Canvas2D 栅格化）。
 * @param {(reason: string) => void} [options.onFailure] - 运行期失败通知（注入接入层
 *        的 onRuntimeFailure）：render_all 运行期失败（含 sync_view fire-and-forget
 *        的异步失败）且 failed/fail_reason 置位后调用，供调度器立即 sticky 回退
 *        并补绘 Canvas2D（不等下一次渲染入口）。钩子异常不反噬。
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
        readbackPng = null,
        onFailure = null,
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
                    getSharedGpuResources: options.getSharedGpuResources,
                    getSharedGpuResources: options.getSharedGpuResources,
                    getSharedGpuResources: options.getSharedGpuResources,
                    getSharedGpuResources: options.getSharedGpuResources,
                    getSharedGpuResources: options.getSharedGpuResources,
                    getSharedGpuResources: options.getSharedGpuResources,
                    // 运行期失败唯一汇聚点（integration.render_all 的 catch，含
                    // sync_view fire-and-forget 的异步失败）：置 failed 后通知调度器
                    // （onFailure）触发 sticky 回退。钩子异常不反噬。
                    onRuntimeFailure: (reason) => {
                        if (!failed) {
                            failed = true;
                            failReason = reason || 'WebGPU 运行期失败';
                        }
                        if (typeof onFailure === 'function') {
                            try { onFailure(failReason); } catch { /* 钩子异常不反噬 */ }
                        }
                    },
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
        /** Expose shared GPU device/pipelines so preview stage can reuse them. */
        get_shared_gpu_resources() {
            if (integration && typeof integration.get_shared_gpu_resources === 'function') {
                return integration.get_shared_gpu_resources();
            }
            return { device: null, pipelines: null, maxTexDim: 0 };
        },
        /** Expose shared GPU device/pipelines so preview stage can reuse them. */
        get_shared_gpu_resources() {
            if (integration && typeof integration.get_shared_gpu_resources === 'function') {
                return integration.get_shared_gpu_resources();
            }
            return { device: null, pipelines: null, maxTexDim: 0 };
        },
        /** Expose shared GPU device/pipelines so preview stage can reuse them. */
        get_shared_gpu_resources() {
            if (integration && typeof integration.get_shared_gpu_resources === 'function') {
                return integration.get_shared_gpu_resources();
            }
            return { device: null, pipelines: null, maxTexDim: 0 };
        },
        /** Expose shared GPU device/pipelines so preview stage can reuse them. */
        get_shared_gpu_resources() {
            if (integration && typeof integration.get_shared_gpu_resources === 'function') {
                return integration.get_shared_gpu_resources();
            }
            return { device: null, pipelines: null, maxTexDim: 0 };
        },
        /** Expose shared GPU device/pipelines so preview stage can reuse them. */
        get_shared_gpu_resources() {
            if (integration && typeof integration.get_shared_gpu_resources === 'function') {
                return integration.get_shared_gpu_resources();
            }
            return { device: null, pipelines: null, maxTexDim: 0 };
        },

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

        /** 启动预热：急切加载接入层并完成 GPU 设备初始化（见 wgpu-integration.prewarm）。
         *  失败不置 failed（与 integration 同语义：瞬时失败不 sticky，首笔走正常路径）。 */
        async prewarm() {
            if (destroyed || !api.available) return false;
            try {
                const layer = await loadIntegration();
                return await layer.prewarm();
            } catch (err) {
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

        /**
         * 导出：优先注入的 GPU 读回助手（readbackPng），失败 / 未注入时回落旧算法
         * 栅格化助手（exportImage）；两者皆无 → null。读回失败只换导出路径，
         * 不置后端 failed（导出的可用性不应影响交互渲染的后端决策）。
         * @param {Object} [opts] - { strokes?, width?, height? }（旧算法助手只读
         *        strokes/width/height；GPU 读回另支持 renderOptions）
         * @returns {Promise<string|null>} PNG data URL
         */
        async export_image(opts = {}) {
            if (destroyed) return null;
            if (typeof readbackPng === 'function') {
                try {
                    const url = await readbackPng(opts);
                    if (typeof url === 'string' && url.length > 0) return url;
                } catch (err) { /* 读回失败：回落旧算法栅格化 */ }
            }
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