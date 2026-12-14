/**
 * WebGPU 批注渲染核心 — 运行时封装
 *
 * 职责：
 *  - navigator.gpu 特性检测：不可用时返回 ready:false 的零副作用对象（调用方回退 Canvas2D）；
 *  - 管线缓存按「是否擦除」分组（draw / erase 各一个 pipeline batch，合成一个全屏 pass）；
 *  - 顶点 / 索引 / uniform buffer 跨帧复用并按需增长（避免逐笔分配）；
 *  - 离屏累积纹理 + 合成呈现：笔迹像 Canvas2D overlay 一样跨帧保留，
 *    每帧只提交新增几何，再整屏合成到交换链。
 *
 * 依赖：wgpu-stroke-geometry.js（纯函数几何层）、wgpu-shaders.js（WGSL 源码）。
 *
 * 线帽 / 连接：默认向几何层下发 lineCap/lineJoin='round'（与 Canvas2D 管线
 * stroke-renderer / pen_tessellator / eraser 的现状一致：端帽为半圆、单点笔画
 * 为圆点、拐角外侧补圆角扇形）；renderOptions 传入 lineCap:'butt' /
 * lineJoin:'bevel' 可显式回退平直（几何层默认值亦为平直，保持 API 向后兼容）。
 */

import { build_stroke_geometry } from './wgpu-stroke-geometry.js';
import {
    WGSL_COMPOSITE_FRAG,
    WGSL_COMPOSITE_VERT,
    WGSL_ERASE_FRAG,
    WGSL_STROKE_FRAG,
    WGSL_STROKE_VERT,
} from './wgpu-shaders.js';

// WebGPU 常量在浏览器是全局对象；Node（测试桩）取字面量回退，数值与规范一致
const GPU_BUFFER_USAGE = globalThis.GPUBufferUsage || {
    MAP_READ: 0x0001, MAP_WRITE: 0x0002, COPY_SRC: 0x0004, COPY_DST: 0x0008,
    INDEX: 0x0010, VERTEX: 0x0020, UNIFORM: 0x0040, STORAGE: 0x0080,
    INDIRECT: 0x0100, QUERY_RESOLVE: 0x0200,
};
const GPU_TEXTURE_USAGE = globalThis.GPUTextureUsage || {
    COPY_SRC: 0x01, COPY_DST: 0x02, TEXTURE_BINDING: 0x04, STORAGE_BINDING: 0x08,
    RENDER_ATTACHMENT: 0x10,
};

/** 顶点属性布局：5 个 buffer，与 WGSL @location(0..4) 一一对应 */
const VERTEX_BUFFER_LAYOUTS = [
    { arrayStride: 8, attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x2' }] }, // position
    { arrayStride: 8, attributes: [{ shaderLocation: 1, offset: 0, format: 'float32x2' }] }, // normal
    { arrayStride: 4, attributes: [{ shaderLocation: 2, offset: 0, format: 'float32' }] },   // line_width
    { arrayStride: 4, attributes: [{ shaderLocation: 3, offset: 0, format: 'float32' }] },   // side
    { arrayStride: 4, attributes: [{ shaderLocation: 4, offset: 0, format: 'uint32' }] },    // color(packed RGBA8)
];

/** 几何选项默认线帽 / 连接：与 Canvas2D 现状（lineCap/lineJoin='round'）对齐 */
const DEFAULT_LINE_CAP = 'round';
const DEFAULT_LINE_JOIN = 'round';

/** 装配几何层选项：默认圆头，renderOptions 可显式覆盖（undefined 回落默认） */
function geometryOptions(renderOptions) {
    const opts = {
        lineCap: DEFAULT_LINE_CAP,
        lineJoin: DEFAULT_LINE_JOIN,
        ...(renderOptions || {}),
    };
    if (opts.lineCap === undefined) opts.lineCap = DEFAULT_LINE_CAP;
    if (opts.lineJoin === undefined) opts.lineJoin = DEFAULT_LINE_JOIN;
    return opts;
}

/** draw 管线混合：预乘 alpha + (one, one-minus-src-alpha) ≡ Canvas2D source-over */
const BLEND_PREMUL_OVER = {
    color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
    alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
};

/** erase 管线混合：(zero, one-minus-src-alpha) ≡ Canvas2D destination-out */
const BLEND_DESTINATION_OUT = {
    color: { srcFactor: 'zero', dstFactor: 'one-minus-src-alpha', operation: 'add' },
    alpha: { srcFactor: 'zero', dstFactor: 'one-minus-src-alpha', operation: 'add' },
};

/** 管线缓存：按 device 分组（draw / erase / composite 各一个） */
const PIPELINE_CACHE = new WeakMap();

function _create_pipelines(device, format) {
    const strokeVertModule = device.createShaderModule({ code: WGSL_STROKE_VERT, label: 'wgpu-annotation-stroke-vert' });
    const drawFragModule = device.createShaderModule({ code: WGSL_STROKE_FRAG, label: 'wgpu-annotation-stroke-frag' });
    const eraseFragModule = device.createShaderModule({ code: WGSL_ERASE_FRAG, label: 'wgpu-annotation-erase-frag' });
    const compVertModule = device.createShaderModule({ code: WGSL_COMPOSITE_VERT, label: 'wgpu-annotation-composite-vert' });
    const compFragModule = device.createShaderModule({ code: WGSL_COMPOSITE_FRAG, label: 'wgpu-annotation-composite-frag' });

    const makeStroke = (fragModule, blend, label) => device.createRenderPipeline({
        label,
        layout: 'auto',
        vertex: { module: strokeVertModule, entryPoint: 'vs_main', buffers: VERTEX_BUFFER_LAYOUTS },
        fragment: { module: fragModule, entryPoint: 'fs_main', targets: [{ format, blend }] },
        primitive: { topology: 'triangle-list', cullMode: 'none' },
    });

    const draw = makeStroke(drawFragModule, BLEND_PREMUL_OVER, 'wgpu-annotation-draw');
    const erase = makeStroke(eraseFragModule, BLEND_DESTINATION_OUT, 'wgpu-annotation-erase');
    const composite = device.createRenderPipeline({
        label: 'wgpu-annotation-composite',
        layout: 'auto',
        vertex: { module: compVertModule, entryPoint: 'vs_main' },
        fragment: { module: compFragModule, entryPoint: 'fs_main', targets: [{ format }] },
        primitive: { topology: 'triangle-list', cullMode: 'none' },
    });

    return { draw, erase, composite };
}

function _get_pipelines(device, format) {
    let entry = PIPELINE_CACHE.get(device);
    if (!entry) {
        entry = _create_pipelines(device, format);
        PIPELINE_CACHE.set(device, entry);
    }
    return entry;
}

/** navigator.gpu 不可用时的零副作用占位对象（调用方据此回退 Canvas2D） */
function _create_unavailable(reason) {
    return {
        backend: 'webgpu',
        available: false,
        ready: false,
        reason,
        render_strokes: async () => false,
        resize: () => {},
        destroy: () => {},
    };
}

/**
 * 创建 WebGPU 渲染核心。
 * @param {HTMLCanvasElement|null} canvas
 * @param {Object} [options]
 * @param {string} [options.format] - 画布格式（默认 navigator.gpu.getPreferredCanvasFormat()）
 * @returns {Object} { ready, render_strokes, resize, destroy, backend, available }
 */
export function create_wgpu_renderer(canvas, options = {}) {
    const gpu = (typeof navigator !== 'undefined' && navigator) ? navigator.gpu : undefined;
    if (!gpu) return _create_unavailable('navigator.gpu 不可用');
    if (!canvas || typeof canvas.getContext !== 'function') {
        return _create_unavailable('canvas 不可用');
    }

    const state = {
        canvas,
        gpu,
        options,
        device: null,
        context: null,
        format: options.format || (gpu.getPreferredCanvasFormat ? gpu.getPreferredCanvasFormat() : 'bgra8unorm'),
        pipelines: null,
        width: 0,
        height: 0,
        dpr: 1,
        uniform: null,
        uniformData: new Float32Array(8),
        uniformBinds: { draw: null, erase: null },
        buffers: new Map(),
        sampler: null,
        offscreen: null,
        offscreenView: null,
        offscreenW: 0,
        offscreenH: 0,
        offscreenFresh: false,
        compositeBind: null,
        destroyed: false,
        readyFlag: false,
        initPromise: null,
        initError: null,
        lastFrame: { drawCalls: 0, eraseCalls: 0, compositeCalls: 0, triangles: 0, vertices: 0 },
    };

    /** 惰性初始化（requestAdapter / requestDevice 均为异步，失败可重试） */
    async function init() {
        if (state.destroyed) return false;
        if (state.device) return true;
        if (state.initPromise) return state.initPromise;
        state.initPromise = (async () => {
            const adapter = await state.gpu.requestAdapter({ powerPreference: 'high-performance' });
            if (!adapter) throw new Error('requestAdapter 返回空（无 WebGPU 适配器）');
            const device = await adapter.requestDevice();
            if (state.destroyed) {
                device.destroy?.();
                throw new Error('渲染器已销毁');
            }
            const context = state.canvas.getContext('webgpu');
            if (!context) throw new Error('canvas.getContext("webgpu") 失败');
            context.configure({ device, format: state.format, alphaMode: 'premultiplied' });
            state.device = device;
            state.context = context;
            state.pipelines = _get_pipelines(device, state.format);
            state.uniform = device.createBuffer({
                size: 32,
                usage: GPU_BUFFER_USAGE.UNIFORM | GPU_BUFFER_USAGE.COPY_DST,
                label: 'wgpu-annotation-uniform',
            });
            state.readyFlag = true;
            return true;
        })();
        try {
            return await state.initPromise;
        } catch (err) {
            state.initError = err;
            state.initPromise = null;
            return false;
        }
    }

    /** buffer 复用：不足则按 1.5× + 4KB 对齐增长，销毁旧 buffer */
    function ensureBuffer(name, byteSize, usage) {
        const existing = state.buffers.get(name);
        if (existing && existing.size >= byteSize) return existing.buffer;
        const target = existing ? Math.max(byteSize, Math.ceil(existing.size * 1.5)) : byteSize;
        const size = Math.max(4096, Math.ceil(target / 4096) * 4096);
        const buffer = state.device.createBuffer({ size, usage, label: `wgpu-annotation-${name}` });
        if (existing) existing.buffer.destroy?.();
        state.buffers.set(name, { buffer, size });
        return buffer;
    }

    /** 上传一组几何，返回可绑定视图；buffer 名按组命名以复用 */
    function uploadGroup(group) {
        const device = state.device;
        const prefix = group.erase ? 'erase' : 'draw';
        const positions = ensureBuffer(`${prefix}-positions`, group.positions.byteLength,
            GPU_BUFFER_USAGE.VERTEX | GPU_BUFFER_USAGE.COPY_DST);
        const normals = ensureBuffer(`${prefix}-normals`, group.normals.byteLength,
            GPU_BUFFER_USAGE.VERTEX | GPU_BUFFER_USAGE.COPY_DST);
        const widths = ensureBuffer(`${prefix}-widths`, group.lineWidths.byteLength,
            GPU_BUFFER_USAGE.VERTEX | GPU_BUFFER_USAGE.COPY_DST);
        const sides = ensureBuffer(`${prefix}-sides`, group.sides.byteLength,
            GPU_BUFFER_USAGE.VERTEX | GPU_BUFFER_USAGE.COPY_DST);
        const colors = ensureBuffer(`${prefix}-colors`, group.colors.byteLength,
            GPU_BUFFER_USAGE.VERTEX | GPU_BUFFER_USAGE.COPY_DST);
        const indices = ensureBuffer(`${prefix}-indices`, group.indices.byteLength,
            GPU_BUFFER_USAGE.INDEX | GPU_BUFFER_USAGE.COPY_DST);
        device.queue.writeBuffer(positions, 0, group.positions);
        device.queue.writeBuffer(normals, 0, group.normals);
        device.queue.writeBuffer(widths, 0, group.lineWidths);
        device.queue.writeBuffer(sides, 0, group.sides);
        device.queue.writeBuffer(colors, 0, group.colors);
        device.queue.writeBuffer(indices, 0, group.indices);
        return { positions, normals, widths, sides, colors, indices, indexCount: group.indexCount };
    }

    function canvasPixelSize() {
        const cssW = state.canvas.width || 0;
        const cssH = state.canvas.height || 0;
        const w = Math.max(1, cssW || Math.ceil((state.width || 1) * state.dpr));
        const h = Math.max(1, cssH || Math.ceil((state.height || 1) * state.dpr));
        return [w, h];
    }

    function ensureOffscreenView() {
        const [w, h] = canvasPixelSize();
        if (state.offscreen && state.offscreenW === w && state.offscreenH === h) {
            return state.offscreenView;
        }
        state.offscreen?.destroy?.();
        state.offscreen = state.device.createTexture({
            size: [w, h],
            dimension: '2d',
            format: 'rgba8unorm',
            usage: GPU_TEXTURE_USAGE.RENDER_ATTACHMENT | GPU_TEXTURE_USAGE.TEXTURE_BINDING,
            label: 'wgpu-annotation-offscreen',
        });
        state.offscreenW = w;
        state.offscreenH = h;
        state.offscreenView = state.offscreen.createView();
        state.offscreenFresh = true;
        state.compositeBind = null;
        return state.offscreenView;
    }

    function ensureUniformBind(name) {
        if (state.uniformBinds[name]) return state.uniformBinds[name];
        const layout = state.pipelines[name].getBindGroupLayout(0);
        state.uniformBinds[name] = state.device.createBindGroup({
            layout,
            entries: [{ binding: 0, resource: { buffer: state.uniform } }],
        });
        return state.uniformBinds[name];
    }

    function ensureCompositeBind() {
        if (state.compositeBind) return state.compositeBind;
        if (!state.sampler) {
            state.sampler = state.device.createSampler({ magFilter: 'linear', minFilter: 'linear' });
        }
        const layout = state.pipelines.composite.getBindGroupLayout(0);
        state.compositeBind = state.device.createBindGroup({
            layout,
            entries: [
                { binding: 0, resource: state.offscreenView },
                { binding: 1, resource: state.sampler },
            ],
        });
        return state.compositeBind;
    }

    function writeUniforms(renderOptions) {
        const [pw, ph] = canvasPixelSize();
        const scale = Number.isFinite(renderOptions.scale) ? renderOptions.scale : 1;
        const offsetX = Number.isFinite(renderOptions.offsetX) ? renderOptions.offsetX
            : (renderOptions.offset && Number.isFinite(renderOptions.offset.x) ? renderOptions.offset.x : 0);
        const offsetY = Number.isFinite(renderOptions.offsetY) ? renderOptions.offsetY
            : (renderOptions.offset && Number.isFinite(renderOptions.offset.y) ? renderOptions.offset.y : 0);
        const d = state.uniformData;
        d[0] = pw; d[1] = ph;       // resolution（物理像素）
        d[2] = state.dpr; d[3] = scale;  // dpr_scale
        d[4] = offsetX; d[5] = offsetY; // offset
        d[6] = 0; d[7] = 0;         // padding
        state.device.queue.writeBuffer(state.uniform, 0, d);
    }

    /**
     * 渲染一组笔画（整帧提交：draw 批次 + erase 批次 + 一次合成）。
     * @param {Array<Object>} strokes
     * @param {Object} [renderOptions] - 透传几何层 options（默认 lineCap/lineJoin='round'，
     * 可用 'butt'/'bevel' 覆盖）+ { scale, offsetX/offsetY 或 offset:{x,y} }
     * @returns {Promise<boolean>} 是否成功（不可用 / 已销毁返回 false）
     */
    async function render_strokes(strokes, renderOptions = {}) {
        if (state.destroyed) return false;
        if (!(await init())) return false;

        const geometry = build_stroke_geometry(strokes, geometryOptions(renderOptions));
        // 空几何：不提交，交换链保留上一帧（与 Canvas2D 不重绘语义一致）
        if (!geometry) {
            state.lastFrame = { drawCalls: 0, eraseCalls: 0, compositeCalls: 0, triangles: 0, vertices: 0 };
            return true;
        }

        writeUniforms(renderOptions);

        const encoder = state.device.createCommandEncoder({ label: 'wgpu-annotation-frame' });

        // ---- pass 1：离屏累积（load 保留既有笔迹，新建纹理首帧 clear） ----
        const offscreenView = ensureOffscreenView();
        const accumulate = encoder.beginRenderPass({
            label: 'wgpu-annotation-accumulate',
            colorAttachments: [{
                view: offscreenView,
                loadOp: state.offscreenFresh ? 'clear' : 'load',
                storeOp: 'store',
                clearValue: { r: 0, g: 0, b: 0, a: 0 },
            }],
        });
        state.offscreenFresh = false;

        const frame = { drawCalls: 0, eraseCalls: 0, compositeCalls: 1, triangles: 0, vertices: 0 };
        const groups = [['draw', geometry.draw], ['erase', geometry.erase]];
        for (const [name, group] of groups) {
            if (!group) continue;
            const bufs = uploadGroup(group);
            accumulate.setPipeline(state.pipelines[name]);
            accumulate.setBindGroup(0, ensureUniformBind(name));
            accumulate.setVertexBuffer(0, bufs.positions);
            accumulate.setVertexBuffer(1, bufs.normals);
            accumulate.setVertexBuffer(2, bufs.widths);
            accumulate.setVertexBuffer(3, bufs.sides);
            accumulate.setVertexBuffer(4, bufs.colors);
            accumulate.setIndexBuffer(bufs.indices, 'uint32');
            accumulate.drawIndexed(bufs.indexCount);
            if (name === 'draw') frame.drawCalls++; else frame.eraseCalls++;
            frame.triangles += group.triangleCount;
            frame.vertices += group.vertexCount;
        }
        accumulate.end();

        // ---- pass 2：离屏 → 交换链合成 ----
        const currentTexture = state.context.getCurrentTexture();
        const present = encoder.beginRenderPass({
            label: 'wgpu-annotation-present',
            colorAttachments: [{
                view: currentTexture.createView(),
                loadOp: 'clear',
                storeOp: 'store',
                clearValue: { r: 0, g: 0, b: 0, a: 0 },
            }],
        });
        present.setPipeline(state.pipelines.composite);
        present.setBindGroup(0, ensureCompositeBind());
        present.draw(3);
        present.end();

        state.device.queue.submit([encoder.finish()]);
        state.lastFrame = frame;
        return true;
    }

    /** 调整画布尺寸（CSS 像素 × dpr → 物理像素） */
    function resize(w, h, dpr = 1) {
        const nw = Number.isFinite(w) ? w : 0;
        const nh = Number.isFinite(h) ? h : 0;
        const nd = Number.isFinite(dpr) && dpr > 0 ? dpr : 1;
        state.width = nw;
        state.height = nh;
        state.dpr = nd;
        if (state.canvas) {
            state.canvas.width = Math.max(1, Math.ceil(nw * nd));
            state.canvas.height = Math.max(1, Math.ceil(nh * nd));
        }
    }

    /** 销毁：幂等 */
    function destroy() {
        if (state.destroyed) return;
        state.destroyed = true;
        for (const entry of state.buffers.values()) entry.buffer.destroy?.();
        state.buffers.clear();
        state.offscreen?.destroy?.();
        state.offscreen = null;
        state.offscreenView = null;
        state.sampler?.destroy?.();
        state.sampler = null;
        state.compositeBind = null;
        state.uniformBinds = { draw: null, erase: null };
        state.uniform?.destroy?.();
        state.uniform = null;
        try { state.context?.unconfigure?.(); } catch { /* 上下文可能已失效 */ }
        try { state.device?.destroy?.(); } catch { /* 设备可能已失效 */ }
        state.device = null;
        state.context = null;
        state.pipelines = null;
        state.readyFlag = false;
    }

    return {
        backend: 'webgpu',
        available: true,
        get ready() { return state.readyFlag && !state.destroyed; },
        get destroyed() { return state.destroyed; },
        get last_frame() { return state.lastFrame; },
        get init_error() { return state.initError; },
        init,
        render_strokes,
        resize,
        destroy,
    };
}