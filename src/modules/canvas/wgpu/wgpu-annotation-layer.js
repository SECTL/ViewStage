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