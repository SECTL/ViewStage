/**
 * Canvas2D 回退后端 —— 原渲染算法的全量封装（逐字复用，零改动）
 *
 * 定位（2026-12-14 架构决策）：
 *   批注渲染全量迁移 WebGPU，但**原算法全量保留**在本专用模块中，唯一职责是
 *   在 WebGPU 不可用（旧版 WebView2 无 navigator.gpu）或新管线显式失败时回退。
 *
 * 隔离承诺（与 WebGPU 后端互不干扰）：
 *   - 本后端只经「注入的钩子」调起既有 Canvas2D 管线（main.js 的瓦片/overlay
 *     渲染入口），不直接 import 任何 wgpu/* 模块，也不引入跨后端共享状态；
 *   - 旧算法文件（tile-renderer / batch-draw / stroke-renderer / pen_tessellator）
 *     原地保留、逐字复用，本模块不修改它们的行为；
 *   - 回退是**整体替换**而非混合：一旦回退，本次会话不再尝试 WebGPU，
 *     两条管线不会同时向同一表面绘制。
 *
 * 通道渲染路径（瓦片 + overlay）仍由 main.js / tile-renderer 负责，
 * 本模块只做后端层的封装与策略，不复制渲染逻辑。
 */

/** 导出栅格化助手：用旧算法（stroke-renderer）在离屏画布上重放笔画 → data URL */
import { renderStrokesToContext } from '../stroke-renderer.js';

/**
 * 创建 Canvas2D 回退后端。
 * @param {Object} [options]
 * @param {() => Object} [options.getState] - 读全局 state（缩放/偏移）
 * @param {() => Object} [options.getConfig] - 读 DRAW_CONFIG
 * @param {() => Array<Object>} [options.getStrokes] - 读当前笔画历史
 * @param {Object} [options.hooks] - 既有管线委派钩子（由 main.js 注入，保持旧算法所有权）
 * @param {() => Promise<void>|void} [options.hooks.renderAllStrokes] - 瓦片全量重绘（main_render_all_strokes）
 * @param {(scale: number) => void} [options.hooks.updateTileDpr] - 瓦片 DPR 更新（update_visible_tile_dpr）
 * @param {(scale: number) => void} [options.hooks.updateOverlayDpr] - overlay DPR 更新
 * @param {{createCanvas: Function, createContext2d?: Function}} [options.rasterizer] - 栅格化注入（测试用假件）
 * @returns {Object} 后端句柄
 */
export function create_canvas2d_backend(options = {}) {
    const {
        getState = () => ({}),
        getConfig = () => ({}),
        getStrokes = () => [],
        hooks = {},
        rasterizer = null,
    } = options;

    let destroyed = false;
    let lastRenderMs = 0;

    const _elapsed = (t0) => {
        const now = (typeof performance !== 'undefined' && performance.now) ? performance.now() : Date.now();
        return Math.max(0, now - t0);
    };

    /** 后台栅格化：旧算法重放 → data URL（拍照合成 / 历史压缩复用） */
    async function export_image({ strokes = null, width = 0, height = 0 } = {}) {
        if (destroyed) return null;   // 与 render_strokes / sync_view 一致：销毁后为空路径
        const list = Array.isArray(strokes) ? strokes : (getStrokes() || []);
        if (!rasterizer || typeof rasterizer.createCanvas !== 'function') {
            // 浏览器默认路径：离屏 canvas + 旧算法
            if (typeof document === 'undefined' || typeof document.createElement !== 'function') {
                return null;
            }
            const canvas = document.createElement('canvas');
            canvas.width = Math.max(1, Number(width) || Number(getConfig().canvasW) || 1);
            canvas.height = Math.max(1, Number(height) || Number(getConfig().canvasH) || 1);
            const ctx = canvas.getContext('2d');
            if (!ctx) return null;
            await renderStrokesToContext(ctx, list, {});
            return canvas.toDataURL('image/png');
        }
        // 注入路径（测试 / 非 DOM 环境）
        const canvas = rasterizer.createCanvas({
            width: Math.max(1, Number(width) || 1),
            height: Math.max(1, Number(height) || 1),
        });
        const ctx = rasterizer.createContext2d ? rasterizer.createContext2d(canvas) : null;
        if (!ctx) return null;
        await renderStrokesToContext(ctx, list, {});
        return rasterizer.toDataURL ? rasterizer.toDataURL(canvas) : null;
    }

    const api = {
        name: 'canvas2d',
        /** 回退后端永远可用（不依赖 GPU） */
        get available() { return !destroyed; },
        get destroyed() { return destroyed; },

        /** 初始化：瓦片表面由 main.js 既有流程创建，这里只做幂等标记 */
        init() { return true; },

        /**
         * 渲染入口：委派给既有瓦片管线（main_render_all_strokes）。
         * 旧算法零改动——本模块不做任何绘制，只负责后端层的调用编排。
         * @param {Array<Object>} [_strokes] - 忽略：瓦片管线自行读取全局笔画历史
         * @param {Object} [view] - { bounds?: {minX,minY,maxX,maxY} } 局部脏矩形，
         *        原样透传既有管线的局部重绘优化（无 bounds 即全量重绘）
         * @returns {Promise<boolean>} true=已由 Canvas2D 渲染
         */
        async render_strokes(_strokes, view = {}) {
            if (destroyed) return false;
            if (typeof hooks.renderAllStrokes !== 'function') return false;
            const t0 = (typeof performance !== 'undefined' && performance.now) ? performance.now() : Date.now();
            await hooks.renderAllStrokes(view && view.bounds ? view.bounds : undefined);
            lastRenderMs = _elapsed(t0);
            return true;
        },

        /** 视图同步：与瓦片 DPR 更新同一时机由调度器调用 */
        sync_view() {
            if (destroyed) return false;
            const scale = Number(getState().scale) || 1;
            if (typeof hooks.updateTileDpr === 'function') hooks.updateTileDpr(scale);
            if (typeof hooks.updateOverlayDpr === 'function') hooks.updateOverlayDpr(scale);
            return true;
        },

        export_image,
        destroy() { destroyed = true; },
        get stats() {
            return {
                backend: 'canvas2d',
                destroyed,
                lastRenderMs,
                strokes: (getStrokes() || []).length,
            };
        },
    };
    return api;
}