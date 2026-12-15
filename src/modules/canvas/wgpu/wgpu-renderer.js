/**
 * WebGPU 批注渲染核心 — 运行时封装
 *
 * 职责：
 *  - navigator.gpu 特性检测：不可用时返回 ready:false 的零副作用对象（调用方回退 Canvas2D）；
 *  - 管线缓存按「是否擦除」分组（draw / erase 各一个 pipeline batch，合成一个全屏 pass）；
 *  - 顶点 / 索引 / uniform buffer 跨帧复用并按需增长（避免逐笔分配）；
 *  - 离屏累积纹理 + 合成呈现：笔迹像 Canvas2D overlay 一样跨帧保留，
 *    每帧只提交新增几何，再整屏合成到交换链；
 *  - GPU 读回导出（readback_pixels / readback_png）：copyTextureToBuffer →
 *    mapAsync → RGBA/BGRA 归一化，供拍照合成 / 历史压缩替代 Canvas2D 离屏
 *    toDataURL（不经过交换链，无需 present）。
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
// PERF-PROBE（wgpu-perf-probe.js，默认关闭）：以下采集点全部受 probe_enabled() 守卫，
// 禁用态零行为变化（守卫块为纯插入行）。
import {
    probe_count,
    probe_enabled,
    probe_frame_begin,
    probe_frame_end,
    probe_gpu_active,
    probe_gpu_bind,
    probe_gpu_collect,
    probe_gpu_pass_stamp,
    probe_mark,
    probe_measure,
} from './wgpu-perf-probe.js';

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

/**
 * PERF-PROBE（wgpu-perf-probe.js）：真机延展——timestamp-query 特性可用时给 render
 * pass descriptor 注入 timestampWrites；禁用态 / 特性不可用 / 槽位用尽时原样返回
 * desc（属性与顺序均不变，beginRenderPass 收到的参数逐字等价）。
 */
function with_pass_timestamps(desc, slot) {
    if (!probe_enabled()) return desc;
    const stamp = probe_gpu_pass_stamp(slot);
    return stamp ? { ...desc, timestampWrites: stamp } : desc;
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

// ---- GPU 读回（导出）常量 ----
// 规范（webgpu §11.2 GPUTexelCopyBufferInfo 验证）：copyTextureToBuffer 的
// bytesPerRow 必须是 256 的倍数；所需 buffer 大小 =
// bytesPerRow × (height − 1) + width × 4（2D、非压缩格式）。
const COPY_BYTES_PER_ROW_ALIGN = 256;
const READBACK_BYTES_PER_PIXEL = 4;
/** GPU_MAP_MODE.READ（Node 测试桩取字面量回退，数值与规范一致） */
const GPU_MAP_MODE_READ = (typeof GPUMapMode !== 'undefined' && GPUMapMode.READ) || 1;
/** 读回支持的纹理格式（均可作 render attachment；bgra8unorm 常见于画布首选格式） */
const READBACK_FORMATS = ['rgba8unorm', 'bgra8unorm'];

/** 管线缓存：device →（format → 管线组）。同 device 同格式命中缓存，不同格式各建一套 */
const PIPELINE_CACHE = new WeakMap();

/** uniform bind group 缓存：管线组 → { draw, erase }（不同格式的管线组 layout 不同） */
const UNIFORM_BIND_CACHE = new WeakMap();

// ---- 无依赖 PNG 编码（读回导出的 data URL 路径；stored deflate block，无压缩） ----

/** CRC32（IEEE 多项式 0xEDB88320，PNG 分块用）表 */
const PNG_CRC_TABLE = (() => {
    const table = new Uint32Array(256);
    for (let n = 0; n < 256; n++) {
        let c = n;
        for (let k = 0; k < 8; k++) c = (c & 1) ? (0xedb88320 ^ (c >>> 1)) : (c >>> 1);
        table[n] = c >>> 0;
    }
    return table;
})();

/** CRC32（覆盖 type + data，PNG 规范） */
function png_crc32(bytes) {
    let c = 0xffffffff;
    for (let i = 0; i < bytes.length; i++) c = PNG_CRC_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
    return (c ^ 0xffffffff) >>> 0;
}

/** Adler32（zlib  trailer） */
function png_adler32(bytes) {
    let s1 = 1, s2 = 0;
    for (let i = 0; i < bytes.length; i++) {
        s1 = (s1 + bytes[i]) % 65521;
        s2 = (s2 + s1) % 65521;
    }
    return ((s2 << 16) | s1) >>> 0;
}

/**
 * 直通 RGBA8 像素 → PNG 字节流（8bit RGBA、filter 0、无交错、zlib stored block）。
 * 有效性优先于体积：每行一个 filter 字节 + stored deflate（块头 5B，≤64KB/块）。
 * @param {number} width @param {number} height
 * @param {Uint8Array} rgba - width*height*4，直通（非预乘）RGBA8
 * @returns {Uint8Array}
 */
function encode_png(width, height, rgba) {
    const rowLen = width * 4;
    const raw = new Uint8Array((rowLen + 1) * height);
    for (let y = 0; y < height; y++) {
        raw[y * (rowLen + 1)] = 0; // filter type: None
        raw.set(rgba.subarray(y * rowLen, (y + 1) * rowLen), y * (rowLen + 1) + 1);
    }
    const blocks = Math.max(1, Math.ceil(raw.length / 65535));
    const idatLen = 2 + blocks * 5 + raw.length + 4;   // zlib 头 + stored 块头 ×N + 数据 + adler
    const total = 8 + 25 + (12 + idatLen) + 12;        // 签名 + IHDR + IDAT + IEND
    const out = new Uint8Array(total);
    let p = 0;
    const u8 = (v) => { out[p++] = v & 0xff; };
    const u32be = (v) => { out[p++] = (v >>> 24) & 0xff; out[p++] = (v >>> 16) & 0xff; out[p++] = (v >>> 8) & 0xff; out[p++] = v & 0xff; };
    // 签名
    out.set([137, 80, 78, 71, 13, 10, 26, 10], 0); p = 8;
    // IHDR
    const chunk = (type, data) => {
        u32be(data.length);
        const bodyStart = p;
        for (const ch of type) u8(ch.charCodeAt ? ch.charCodeAt(0) : ch);
        out.set(data, p); p += data.length;
        u32be(png_crc32(out.subarray(bodyStart, p)));
    };
    chunk('IHDR', new Uint8Array([
        (width >>> 24) & 0xff, (width >>> 16) & 0xff, (width >>> 8) & 0xff, width & 0xff,
        (height >>> 24) & 0xff, (height >>> 16) & 0xff, (height >>> 8) & 0xff, height & 0xff,
        8,  // bit depth
        6,  // color type: RGBA
        0, 0, 0,
    ]));
    // IDAT：zlib（CMF=0x78 / FLG=0x01，30721 % 31 == 0）+ stored blocks + adler32
    const idat = new Uint8Array(idatLen);
    let q = 0;
    idat[q++] = 0x78; idat[q++] = 0x01;
    let offset = 0;
    for (;;) {
        const len = Math.min(65535, raw.length - offset);
        const final = (offset + len >= raw.length) ? 1 : 0;
        idat[q++] = final;                       // BFINAL=1 + BTYPE=00（stored）
        idat[q++] = len & 0xff; idat[q++] = (len >>> 8) & 0xff;
        const nlen = (~len) & 0xffff;
        idat[q++] = nlen & 0xff; idat[q++] = (nlen >>> 8) & 0xff;
        idat.set(raw.subarray(offset, offset + len), q); q += len;
        offset += len;
        if (final) break;
    }
    const adler = png_adler32(raw);
    idat[q++] = (adler >>> 24) & 0xff; idat[q++] = (adler >>> 16) & 0xff;
    idat[q++] = (adler >>> 8) & 0xff; idat[q++] = adler & 0xff;
    chunk('IDAT', idat);
    chunk('IEND', new Uint8Array(0));
    return out;
}

/** base64 编码（Node Buffer → 浏览器 btoa → 手写回退，三分块防栈溢出） */
function base64_encode(bytes) {
    if (typeof Buffer !== 'undefined') return Buffer.from(bytes).toString('base64');
    if (typeof btoa === 'function') {
        let s = '';
        for (let i = 0; i < bytes.length; i += 0x8000) {
            s += btoa(String.fromCharCode.apply(null, bytes.subarray(i, i + 0x8000)));
        }
        return s;
    }
    const alphabet = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/';
    let out = '';
    for (let i = 0; i < bytes.length; i += 3) {
        const b0 = bytes[i], b1 = bytes[i + 1], b2 = bytes[i + 2];
        out += alphabet[b0 >> 2];
        out += alphabet[((b0 & 3) << 4) | ((b1 || 0) >> 4)];
        out += b1 === undefined ? '=' : alphabet[((b1 & 15) << 2) | ((b2 || 0) >> 6)];
        out += b2 === undefined ? '=' : alphabet[b2 & 63];
    }
    return out;
}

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

    // PERF-PROBE: 管线创建计数（draw/erase/composite 各一套，缓存未命中指标）
    if (probe_enabled()) probe_count('pipelines_created', 3);
    return { draw, erase, composite };
}

function _get_pipelines(device, format) {
    let byFormat = PIPELINE_CACHE.get(device);
    if (!byFormat) {
        byFormat = new Map();
        PIPELINE_CACHE.set(device, byFormat);
    }
    let entry = byFormat.get(format);
    if (!entry) {
        entry = _create_pipelines(device, format);
        byFormat.set(format, entry);
        // PERF-PROBE: 管线缓存未命中（真机上每 miss 一次 = 一次 WGSL 编译 + 管线创建）
        if (probe_enabled()) probe_count('pipeline_cache_misses');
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
        readback_pixels: async () => null,
        readback_png: async () => null,
    };
}

/**
 * 创建 WebGPU 渲染核心。
 * @param {HTMLCanvasElement|null} canvas
 * @param {Object} [options]
 * @param {string} [options.format] - 画布格式（默认 navigator.gpu.getPreferredCanvasFormat()）
 * @returns {Object} { ready, render_strokes, readback_pixels, readback_png,
 *          resize, destroy, backend, available }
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
            // PERF-PROBE: 初始化期 buffer 创建（每渲染器一次；落在调用方已开的帧或总量）
            if (probe_enabled()) probe_count('buffers_created');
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
        // PERF-PROBE: buffer 新建/增长次数（每帧应为 0——非 0 即存在反复重分配的洞）
        if (probe_enabled()) probe_count('buffers_created');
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
        // PERF-PROBE: 顶点/索引上传（6 次 writeBuffer 的字节与调用数）
        if (probe_enabled()) {
            probe_count('buffer_writes', 6);
            probe_count('bytes_uploaded',
                group.positions.byteLength + group.normals.byteLength + group.lineWidths.byteLength
                + group.sides.byteLength + group.colors.byteLength + group.indices.byteLength);
        }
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
            // 必须与 draw/erase/composite 管线的目标格式一致（state.format，通常为
            // bgra8unorm）：渲染管线 fragment 目标格式与 render pass 附件格式不同会在
            // 真机触发 WebGPU 校验错误（fake GPU 不校验格式，故此前未被测试暴露）。
            // COPY_SRC：GPU 读回导出（拍照合成 / 历史压缩）需要 copyTextureToBuffer。
            format: state.format,
            usage: GPU_TEXTURE_USAGE.RENDER_ATTACHMENT | GPU_TEXTURE_USAGE.TEXTURE_BINDING
                | GPU_TEXTURE_USAGE.COPY_SRC,
            label: 'wgpu-annotation-offscreen',
        });
        state.offscreenW = w;
        state.offscreenH = h;
        state.offscreenView = state.offscreen.createView();
        state.offscreenFresh = true;
        // PERF-PROBE: 离屏累积纹理创建次数（尺寸变化才应重建）
        if (probe_enabled()) probe_count('textures_created');
        state.compositeBind = null;
        return state.offscreenView;
    }

    /**
     * uniform bind group（按管线组缓存：读回可用不同格式的一套管线，
     * bind group layout 来自管线 getBindGroupLayout，故须按 pipelines 分别建）。
     */
    function ensureUniformBind(pipelines, name) {
        let entry = UNIFORM_BIND_CACHE.get(pipelines);
        if (!entry) {
            entry = { draw: null, erase: null };
            UNIFORM_BIND_CACHE.set(pipelines, entry);
        }
        if (!entry[name]) {
            const layout = pipelines[name].getBindGroupLayout(0);
            entry[name] = state.device.createBindGroup({
                layout,
                entries: [{ binding: 0, resource: { buffer: state.uniform } }],
            });
            // PERF-PROBE: uniform bind group 创建（按管线组缓存，稳态应为 0 增长）
            if (probe_enabled()) probe_count('bind_groups_created');
        }
        return entry[name];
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
        // PERF-PROBE: 合成 bind group 创建（离屏纹理重建后才会重新创建）
        if (probe_enabled()) probe_count('bind_groups_created');
        return state.compositeBind;
    }

    function writeUniforms(renderOptions, pwOverride, phOverride) {
        const [pw0, ph0] = canvasPixelSize();
        const pw = Number.isFinite(pwOverride) ? pwOverride : pw0;
        const ph = Number.isFinite(phOverride) ? phOverride : ph0;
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
        // PERF-PROBE: uniform 上传（每帧 1 次 32B；远大于此即存在冗余 uniform 写入）
        if (probe_enabled()) {
            probe_count('uniform_writes');
            probe_count('bytes_uploaded', state.uniformData.byteLength);
        }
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

        // ---- PERF-PROBE（wgpu-perf-probe.js）：帧圈定 + GPU 计时绑定（禁用态零开销） ----
        if (probe_enabled()) { probe_gpu_bind(state.device); probe_frame_begin(); }

        const geometry = probe_measure('geometry_build', build_stroke_geometry, strokes, geometryOptions(renderOptions));
        // 空几何：不提交，交换链保留上一帧（与 Canvas2D 不重绘语义一致）
        if (!geometry) {
            if (probe_enabled()) { probe_mark('accumulate'); probe_frame_end(); }
            state.lastFrame = { drawCalls: 0, eraseCalls: 0, compositeCalls: 0, triangles: 0, vertices: 0 };
            return true;
        }

        if (probe_enabled()) probe_mark('accumulate');
        writeUniforms(renderOptions);

        const encoder = state.device.createCommandEncoder({ label: 'wgpu-annotation-frame' });
        if (probe_enabled()) probe_count('encoder_creations');

        // ---- pass 1：离屏累积（load 保留既有笔迹，新建纹理首帧 clear） ----
        const offscreenView = ensureOffscreenView();
        const accumulate = encoder.beginRenderPass(with_pass_timestamps({
            label: 'wgpu-annotation-accumulate',
            colorAttachments: [{
                view: offscreenView,
                loadOp: state.offscreenFresh ? 'clear' : 'load',
                storeOp: 'store',
                clearValue: { r: 0, g: 0, b: 0, a: 0 },
            }],
        }, 'accumulate'));
        if (probe_enabled()) probe_count('render_passes');
        state.offscreenFresh = false;

        const frame = { drawCalls: 0, eraseCalls: 0, compositeCalls: 1, triangles: 0, vertices: 0 };
        const groups = [['draw', geometry.draw], ['erase', geometry.erase]];
        for (const [name, group] of groups) {
            if (!group) continue;
            const bufs = uploadGroup(group);
            accumulate.setPipeline(state.pipelines[name]);
            accumulate.setBindGroup(0, ensureUniformBind(state.pipelines, name));
            accumulate.setVertexBuffer(0, bufs.positions);
            accumulate.setVertexBuffer(1, bufs.normals);
            accumulate.setVertexBuffer(2, bufs.widths);
            accumulate.setVertexBuffer(3, bufs.sides);
            accumulate.setVertexBuffer(4, bufs.colors);
            accumulate.setIndexBuffer(bufs.indices, 'uint32');
            accumulate.drawIndexed(bufs.indexCount);
            // PERF-PROBE: 笔迹 draw 调用与几何量（每 run 期望 1 次）
            if (probe_enabled()) {
                probe_count(name === 'draw' ? 'draw_indexed_calls' : 'erase_draw_calls');
                probe_count('triangles', group.triangleCount);
                probe_count('vertices', group.vertexCount);
            }
            if (name === 'draw') frame.drawCalls++; else frame.eraseCalls++;
            frame.triangles += group.triangleCount;
            frame.vertices += group.vertexCount;
        }
        accumulate.end();
        // PERF-PROBE: accumulate phase = uniform 写入 + encoder + pass1 编码 + 上传
        if (probe_enabled()) probe_mark('composite');

        // ---- pass 2：离屏 → 交换链合成 ----
        const currentTexture = state.context.getCurrentTexture();
        const present = encoder.beginRenderPass(with_pass_timestamps({
            label: 'wgpu-annotation-present',
            colorAttachments: [{
                view: currentTexture.createView(),
                loadOp: 'clear',
                storeOp: 'store',
                clearValue: { r: 0, g: 0, b: 0, a: 0 },
            }],
        }, 'present'));
        if (probe_enabled()) probe_count('render_passes');
        present.setPipeline(state.pipelines.composite);
        present.setBindGroup(0, ensureCompositeBind());
        present.draw(3);
        if (probe_enabled()) probe_count('composite_draw_calls');
        present.end();
        // PERF-PROBE: composite phase = 合成 pass 编码；submit phase = queue.submit(+GPU 回收)
        if (probe_enabled()) probe_mark('submit');

        state.device.queue.submit([encoder.finish()]);
        if (probe_enabled()) probe_count('submits');
        // 真机延展：timestamp-query 可用时回收 GPU pass 时延（不可用则两个布尔短路）
        if (probe_enabled() && probe_gpu_active()) await probe_gpu_collect(state.device);
        if (probe_enabled()) probe_frame_end();
        state.lastFrame = frame;
        return true;
    }

    // ==================== GPU 读回（拍照合成 / 历史压缩导出） ====================

    /** 读回尺寸：opts.width/height（>0）优先，否则取当前画布物理像素 */
    function readbackSize(opts) {
        const w = Number(opts.width), h = Number(opts.height);
        if (Number.isFinite(w) && w >= 1 && Number.isFinite(h) && h >= 1) {
            return [Math.floor(w), Math.floor(h)];
        }
        return canvasPixelSize();
    }

    /** 读回纹理格式：opts.format（受支持）优先，否则当前画布格式 */
    function readbackFormat(opts) {
        const f = opts.format;
        if (typeof f === 'string' && READBACK_FORMATS.includes(f)) return f;
        return state.format;
    }

    /** copyTextureToBuffer 的行距（256 的倍数，规范要求）与 buffer 大小 */
    function readbackLayout(w, h) {
        const bytesPerRow = Math.max(COPY_BYTES_PER_ROW_ALIGN,
            Math.ceil((w * READBACK_BYTES_PER_PIXEL) / COPY_BYTES_PER_ROW_ALIGN) * COPY_BYTES_PER_ROW_ALIGN);
        // 规范：requiredBytes = bytesPerRow × (h − 1) + width × 4；buffer size 上取整到 4
        const size = Math.ceil((bytesPerRow * (h - 1) + w * READBACK_BYTES_PER_PIXEL) / 4) * 4;
        return { bytesPerRow, size };
    }

    /**
     * mapAsync 后从 mapped range 提取像素（逐行拷走、丢弃 stride padding）。
     * @param {Uint8Array} mapped - getMappedRange() 视图
     * @param {number} w,h
     * @param {number} bytesPerRow - 含 padding 的行距
     * @param {string} format - 源纹理格式（bgra8unorm 时交换 R/B）
     * @param {boolean} raw - true = 纹理原始字节序且保持预乘；false = 归一化为直通 RGBA
     * @returns {Uint8Array} w*h*4
     */
    function extractPixels(mapped, w, h, bytesPerRow, format, raw) {
        const rowBytes = w * READBACK_BYTES_PER_PIXEL;
        const out = new Uint8Array(rowBytes * h);
        const swapRB = format === 'bgra8unorm';
        for (let y = 0; y < h; y++) {
            const src = y * bytesPerRow;
            const dst = y * rowBytes;
            for (let x = 0; x < rowBytes; x += READBACK_BYTES_PER_PIXEL) {
                let r = mapped[src + x];
                let g = mapped[src + x + 1];
                let b = mapped[src + x + 2];
                const a = mapped[src + x + 3];
                if (!raw) {
                    // bgra8unorm 纹理的字节序为 B,G,R,A → 归一化时交换 R/B 得到 R 在低字节
                    if (swapRB) { const t = r; r = b; b = t; }
                    // 画布 / 离屏纹理为预乘 alpha → 反预乘为直通（Canvas2D 离屏栅格化的
                    // 字节语义一致）；a=0 时 RGB 清零，a=255 时原样
                    if (a === 0) { r = 0; g = 0; b = 0; }
                    else if (a !== 255) {
                        r = Math.min(255, Math.round((r * 255) / a));
                        g = Math.min(255, Math.round((g * 255) / a));
                        b = Math.min(255, Math.round((b * 255) / a));
                    }
                }
                out[dst + x] = r; out[dst + x + 1] = g; out[dst + x + 2] = b; out[dst + x + 3] = a;
            }
        }
        return out;
    }

    /**
     * 提交 copyTextureToBuffer 并 map 读回（mapAsync 失败 → null，buffer 已销毁）。
     * existingEncoder：一次性路径传入已编码好渲染 pass 的 encoder（渲染 + 复制一次
     * 提交，保证渲染命令在复制前执行）；缺省时新建纯复制 encoder。
     */
    async function copyTextureToPixels(texture, w, h, format, raw, label, existingEncoder) {
        const { bytesPerRow, size } = readbackLayout(w, h);
        const buffer = state.device.createBuffer({
            size,
            usage: GPU_BUFFER_USAGE.MAP_READ | GPU_BUFFER_USAGE.COPY_DST,
            label: `wgpu-annotation-readback-${label}`,
        });
        // PERF-PROBE: 读回 buffer 分配与搬运字节（拍照 / 历史压缩路径的重度指标）
        if (probe_enabled()) {
            probe_count('readback_buffers_created');
            probe_count('readback_bytes', size);
        }
        try {
            const encoder = existingEncoder
                || state.device.createCommandEncoder({ label: 'wgpu-annotation-readback-copy' });
            encoder.copyTextureToBuffer(
                { texture },
                { buffer, bytesPerRow, offset: 0 },
                [w, h, 1],
            );
            state.device.queue.submit([encoder.finish()]);
            if (probe_enabled()) probe_count('submits');
            await buffer.mapAsync(GPU_MAP_MODE_READ);
            const mapped = new Uint8Array(buffer.getMappedRange());
            const pixels = extractPixels(mapped, w, h, bytesPerRow, format, raw);
            buffer.unmap();
            return {
                width: w,
                height: h,
                format,
                bytesPerRow,
                rowBytes: w * READBACK_BYTES_PER_PIXEL,
                pixels,
                premultiplied: raw,   // raw=true 时保留纹理预乘字节；false 已反预乘为直通
            };
        } catch (err) {
            console.warn(`[wgpu-renderer] GPU 读回失败（${label}）：`, err);
            return null;
        } finally {
            buffer.destroy?.();
        }
    }

    /** 一次性离屏渲染一组笔画（不触碰累积纹理与交换链；透明底、erase 无对象可擦） */
    function renderOneShot(strokes, renderOptions, w, h, format) {
        const geometry = build_stroke_geometry(strokes, geometryOptions(renderOptions));
        const pipelines = _get_pipelines(state.device, format);
        const texture = state.device.createTexture({
            size: [w, h],
            dimension: '2d',
            format,
            usage: GPU_TEXTURE_USAGE.RENDER_ATTACHMENT | GPU_TEXTURE_USAGE.COPY_SRC,
            label: 'wgpu-annotation-readback-oneshot',
        });
        const view = texture.createView();
        const encoder = state.device.createCommandEncoder({ label: 'wgpu-annotation-readback-frame' });
        const pass = encoder.beginRenderPass({
            label: 'wgpu-annotation-readback-render',
            colorAttachments: [{ view, loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 0 } }],
        });
        writeUniforms(renderOptions, w, h);
        if (geometry) {
            for (const [name, group] of [['draw', geometry.draw], ['erase', geometry.erase]]) {
                if (!group) continue;
                const bufs = uploadGroup(group);
                pass.setPipeline(pipelines[name]);
                pass.setBindGroup(0, ensureUniformBind(pipelines, name));
                pass.setVertexBuffer(0, bufs.positions);
                pass.setVertexBuffer(1, bufs.normals);
                pass.setVertexBuffer(2, bufs.widths);
                pass.setVertexBuffer(3, bufs.sides);
                pass.setVertexBuffer(4, bufs.colors);
                pass.setIndexBuffer(bufs.indices, 'uint32');
                pass.drawIndexed(bufs.indexCount);
            }
        }
        pass.end();
        return { texture, encoder };
    }

    /**
     * GPU 读回：把渲染结果复制到 buffer 并 map 回 CPU（copyTextureToBuffer →
     * mapAsync → 逐行提取 → 归一化）。两条路径：
     *  - opts.strokes 为数组：一次性离屏渲染该组笔画（clear 透明底起画），
     *    尺寸取 opts.width/height（缺省画布物理尺寸）；erase 笔画在透明底上
     *    不擦除任何内容（与 Canvas2D 离屏栅格化助手同语义）；
     *  - opts.strokes 缺省：读回「离屏累积纹理」（当前活体表面的笔迹内容），
     *    尺寸恒为画布物理尺寸（width/height 选项对此路径无效）。
     * 输出（Uint8Array + buffer 元数据交还）：默认直通 RGBA8（R 在低字节、
     * 已反预乘、行序自上而下、无 stride padding）；raw:true 保留纹理原始
     * 字节序（bgra8unorm 为 B,G,R,A）与预乘。mapAsync 失败 / 渲染器不可用
     * 返回 null（不抛错）。
     * @param {Object} [opts]
     * @param {Array<Object>} [opts.strokes] - 笔画列表（缺省 = 读累积纹理）
     * @param {number} [opts.width] [opts.height] - 一次性路径的目标尺寸
     * @param {'rgba8unorm'|'bgra8unorm'} [opts.format] - 纹理格式（缺省画布格式）
     * @param {boolean} [opts.raw=false] - 保留纹理字节序 / 预乘
     * @param {Object} [opts.renderOptions] - 一次性路径的几何 / 变换选项
     *        （lineCap/lineJoin/penEffectMode/scale/offsetX/offsetY 等）
     * @returns {Promise<{width,height,format,bytesPerRow,rowBytes,pixels,premultiplied}|null>}
     */
    async function readback_pixels(opts = {}) {
        if (state.destroyed) return null;
        if (!(await init())) return null;
        // ---- PERF-PROBE：读回也是一「帧」（一次性离屏渲染 + 复制一次提交） ----
        if (probe_enabled()) { probe_gpu_bind(state.device); probe_frame_begin(); probe_mark('readback'); }
        const raw = opts.raw === true;
        const format = readbackFormat(opts);
        const renderOptions = opts.renderOptions || {};
        if (Array.isArray(opts.strokes)) {
            const [w, h] = readbackSize(opts);
            // renderOneShot 返回已编码好渲染 pass 的 encoder：渲染 + 复制同一次提交
            const { texture, encoder } = renderOneShot(opts.strokes, renderOptions, w, h, format);
            try {
                if (probe_enabled()) probe_mark('readback_copy');
                return await copyTextureToPixels(texture, w, h, format, raw, 'oneshot', encoder);
            } finally {
                texture.destroy?.();
                if (probe_enabled()) probe_frame_end();
            }
        }
        // 累积纹理读回：确保表面存在（从未渲染过 → 新建的空纹理 = 全透明）
        ensureOffscreenView();
        const [w, h] = canvasPixelSize();
        if (probe_enabled()) probe_mark('readback_copy');
        const readbackResult = await copyTextureToPixels(state.offscreen, w, h, state.format, raw, 'accumulate');
        if (probe_enabled()) probe_frame_end();
        return readbackResult;
    }

    /**
     * GPU 读回 + PNG data URL（base64）。像素归一化为直通 RGBA8 后由内置
     * 无依赖 PNG 编码器（zlib stored block + adler32 + CRC32，filter 0）
     * 编码——无压缩（比 Canvas2D toDataURL 大，但零依赖、可离线确定性生成）；
     * 追求体积时调用方可改用 readback_pixels + putImageData + canvas.toDataURL。
     * mapAsync 失败 / 渲染器不可用返回 null。
     * @param {Object} [opts] - 同 readback_pixels（raw 选项被忽略：PNG 恒为直通）
     * @returns {Promise<string|null>} 'data:image/png;base64,...'
     */
    async function readback_png(opts = {}) {
        const result = await readback_pixels({ ...opts, raw: false });
        if (!result) return null;
        return `data:image/png;base64,${base64_encode(encode_png(result.width, result.height, result.pixels))}`;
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
        readback_pixels,
        readback_png,
        resize,
        destroy,
    };
}