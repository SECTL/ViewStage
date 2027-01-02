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
    probe_measure_async,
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

// ---- 驻留式文档管线常量（1:1 移植自 Viewstage-Rust 的驻留缓冲 + 绘制期剔除） ----
/** 绘制区间数上限（对应 Rust `MAX_STATIC_DRAWS`）：超过则退回按类型合并的最小批（只丢剔除收益） */
const MAX_DRAW_RANGES = 64;
/** 驻留缓冲增长系数（与既有 ensureBuffer 的 1.5× 一致） */
const RESIDENT_GROWTH = 1.5;
/** 驻留缓冲初始容量（顶点 / 索引），按需 1.5× 增长 */
const RESIDENT_MIN_VERTICES = 1024;
const RESIDENT_MIN_INDICES = 4096;
/** 驻留写入批大小：每批先算总需求再一次性扩容，避免逐笔重分配（实测 grow 占新瓦片构建 60%+） */
const RESIDENT_BATCH = 64;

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

/** 跨瓦片共享的有界笔画几何缓存；总容量按 typed-array 字节数计（硬上限 8MB）。
 *  两层结构：
 *  - 共享层（可复用）：跨多块瓦片的笔画（bounds 落在 >1 瓦片）——相邻瓦片构建时会
 *    再次请求同一笔的几何，必须尽量留住；
 *  - 单瓦片层（可牺牲）：只属于一块瓦片的笔画——正常渲染只镶嵌一次，但在撤销/中段
 *    改写触发瓦片整表重建时可能复用，仅在共享层未占满的剩余空间里机会性缓存。
 *  插入共享层时优先淘汰单瓦片条目；插入单瓦片条目不会挤掉共享层（放不下就跳过）。
 *  旧实现单一 LRU 把 700+ 笔一次性几何和跨瓦片边界几何一起排，8MB 只能容纳 ~224 笔，
 *  跨瓦片边界笔画在邻块构建前就被冲掉（1000 笔 / 16 瓦片实测 120 次重复镶嵌）。
 */
const STROKE_GEOMETRY_SHARED_CACHE = new Map();
const STROKE_GEOMETRY_SINGLE_CACHE = new Map();
const STROKE_GEOMETRY_CACHE_MAX_BYTES = 8 * 1024 * 1024;
let strokeGeometrySharedBytes = 0;
let strokeGeometrySingleBytes = 0;
let strokeGeometryCacheBytes = 0;

function strokeGeometryCacheKey(opts) {
    return JSON.stringify([
        opts.lineCap, opts.lineJoin, opts.penEffectMode, opts.penMinWidthRatio,
        opts.penWidth, opts.eraserSize, opts.penColor, opts.capSegments,
    ]);
}

function strokeGeometryByteLength(geometry) {
    if (!geometry) return 0;
    let bytes = 0;
    for (const group of [geometry.draw, geometry.erase]) {
        if (!group) continue;
        for (const key of ['positions', 'normals', 'lineWidths', 'sides', 'colors', 'indices']) {
            bytes += group[key]?.byteLength || 0;
        }
    }
    return bytes;
}

function _strokeGeometryCacheDrop(stroke) {
    const shared = STROKE_GEOMETRY_SHARED_CACHE.get(stroke);
    if (shared) {
        STROKE_GEOMETRY_SHARED_CACHE.delete(stroke);
        strokeGeometrySharedBytes -= shared.cost;
        strokeGeometryCacheBytes -= shared.cost;
        return true;
    }
    const single = STROKE_GEOMETRY_SINGLE_CACHE.get(stroke);
    if (single) {
        STROKE_GEOMETRY_SINGLE_CACHE.delete(stroke);
        strokeGeometrySingleBytes -= single.cost;
        strokeGeometryCacheBytes -= single.cost;
        return true;
    }
    return false;
}

function _strokeGeometryCacheEvictOldestSingle() {
    const oldest = STROKE_GEOMETRY_SINGLE_CACHE.entries().next().value;
    if (!oldest) return false;
    STROKE_GEOMETRY_SINGLE_CACHE.delete(oldest[0]);
    strokeGeometrySingleBytes -= oldest[1].cost;
    strokeGeometryCacheBytes -= oldest[1].cost;
    return true;
}

function _strokeGeometryCacheEvictOldestShared() {
    const oldest = STROKE_GEOMETRY_SHARED_CACHE.entries().next().value;
    if (!oldest) return false;
    STROKE_GEOMETRY_SHARED_CACHE.delete(oldest[0]);
    strokeGeometrySharedBytes -= oldest[1].cost;
    strokeGeometryCacheBytes -= oldest[1].cost;
    return true;
}

function _strokeGeometryCacheInsert(stroke, entry, reusable) {
    const cost = entry.cost;
    if (cost > STROKE_GEOMETRY_CACHE_MAX_BYTES) return;
    _strokeGeometryCacheDrop(stroke);
    if (reusable) {
        // 共享层优先：先清单瓦片条目，仍不够再按 LRU 淘汰共享条目
        while (strokeGeometryCacheBytes + cost > STROKE_GEOMETRY_CACHE_MAX_BYTES) {
            if (_strokeGeometryCacheEvictOldestSingle()) continue;
            if (_strokeGeometryCacheEvictOldestShared()) continue;
            break;
        }
        STROKE_GEOMETRY_SHARED_CACHE.set(stroke, entry);
        strokeGeometrySharedBytes += cost;
        strokeGeometryCacheBytes += cost;
        return;
    }
    // 单瓦片条目：不动共享层；剩余空间不足就放弃缓存（下次仍可重建）
    const sharedBudget = STROKE_GEOMETRY_CACHE_MAX_BYTES - strokeGeometrySharedBytes;
    if (cost > sharedBudget) return;
    while (strokeGeometrySingleBytes + cost > sharedBudget) {
        if (!_strokeGeometryCacheEvictOldestSingle()) return;
    }
    STROKE_GEOMETRY_SINGLE_CACHE.set(stroke, entry);
    strokeGeometrySingleBytes += cost;
    strokeGeometryCacheBytes += cost;
}

function buildCachedStrokeGeometry(stroke, opts, signature, optionsKey, reusable = false) {
    const sharedEntry = STROKE_GEOMETRY_SHARED_CACHE.get(stroke);
    const singleEntry = sharedEntry ? undefined : STROKE_GEOMETRY_SINGLE_CACHE.get(stroke);
    const cached = sharedEntry || singleEntry;
    if (cached && cached.signature === signature && cached.optionsKey === optionsKey) {
        if (sharedEntry) {
            STROKE_GEOMETRY_SHARED_CACHE.delete(stroke);
            STROKE_GEOMETRY_SHARED_CACHE.set(stroke, cached);
        } else if (reusable) {
            // 单瓦片层命中但本次是复用请求：升级到共享层，避免之后被淘汰
            _strokeGeometryCacheDrop(stroke);
            _strokeGeometryCacheInsert(stroke, cached, true);
        } else {
            STROKE_GEOMETRY_SINGLE_CACHE.delete(stroke);
            STROKE_GEOMETRY_SINGLE_CACHE.set(stroke, cached);
        }
        if (probe_enabled()) probe_count('geometry_cache_hits');
        return cached.geometry;
    }
    if (cached) _strokeGeometryCacheDrop(stroke);

    const geometry = probe_measure('geometry_build', build_stroke_geometry, [stroke], opts);
    const cost = Math.max(256, strokeGeometryByteLength(geometry));
    _strokeGeometryCacheInsert(stroke, { signature, optionsKey, geometry, cost }, reusable);
    if (probe_enabled()) probe_count('geometry_cache_misses');
    return geometry;
}

// uniform bind group 缓存必须按渲染器实例隔离（键 = 管线组）：分块模式下多个瓦片
// 渲染器共享同一 device/管线组，但各自持有独立的 uniform buffer（tile-local offset）。
// 若按管线组全局缓存，所有瓦片会复用首个瓦片的 bind group → uniform 全是 tile0 的
// offset(0,0) → 每块都画同一片区域（重复内容）。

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
 * deflate 固定 Huffman + 距离 1 游程（RFC 1951 BTYPE=01）。
 * 批注读回图绝大多数是透明底（连续 0）和纯色笔画，RLE 压缩率极高；
 * 逐位编码无需 Huffman 树构建，确定性且零依赖。
 * @param {Uint8Array} raw - PNG 扫描行字节（含每行 filter 字节）
 * @returns {Uint8Array} zlib 流（CMF/FLG + 固定 Huffman deflate + adler32）
 */
const DEFLATE_LEN_BASE = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
const DEFLATE_LEN_EXTRA = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];

function deflate_fixed_rle(raw) {
    const cap = 2 + raw.length + (raw.length >>> 3) + 64;
    const out = new Uint8Array(cap);
    let p = 0;
    let bitBuf = 0, bitCount = 0;
    // zlib 头：CMF=0x78 / FLG=0x01（30721 % 31 == 0）
    out[p++] = 0x78; out[p++] = 0x01;
    // deflate 块头：BFINAL=1, BTYPE=01 → 0b011 = 3（LSB-first）
    bitBuf = 3; bitCount = 3;
    const push = (code, nbits) => {
        for (let i = nbits - 1; i >= 0; i--) {
            bitBuf |= ((code >>> i) & 1) << bitCount;
            bitCount++;
            if (bitCount === 8) { out[p++] = bitBuf; bitBuf = 0; bitCount = 0; }
        }
    };
    const literal = (b) => {
        if (b < 144) push(0x30 + b, 8);
        else push(0x190 + (b - 144), 9);
    };
    // 距离 1（距离码 0 = 5bit 零）的长度匹配，len ∈ [3,258]
    const match = (len) => {
        let idx = 28;
        for (let k = 0; k < 28; k++) {
            if (len < DEFLATE_LEN_BASE[k + 1]) { idx = k; break; }
        }
        const sym = 257 + idx;
        if (sym <= 279) push(sym - 256, 7);
        else push(0xc0 + (sym - 280), 8);
        const extra = DEFLATE_LEN_EXTRA[idx];
        if (extra) push(len - DEFLATE_LEN_BASE[idx], extra);
        push(0, 5); // distance code 0 → distance 1
    };
    let i = 0;
    while (i < raw.length) {
        const b = raw[i];
        if (i > 0 && b === raw[i - 1]) {
            let run = 1;
            while (run < 258 && i + run < raw.length && raw[i + run] === b) run++;
            if (run >= 3) { match(run); i += run; continue; }
        }
        literal(b);
        i++;
    }
    push(0, 7); // EOB (256) = 0000000
    if (bitCount) { out[p++] = bitBuf; bitBuf = 0; bitCount = 0; }
    const adler = png_adler32(raw);
    out[p++] = (adler >>> 24) & 0xff;
    out[p++] = (adler >>> 16) & 0xff;
    out[p++] = (adler >>> 8) & 0xff;
    out[p++] = adler & 0xff;
    return out.subarray(0, p);
}

/** zlib stored block（无压缩兜底：数据不可压缩时不膨胀） */
function zlib_stored(raw) {
    const blocks = Math.max(1, Math.ceil(raw.length / 65535));
    const idatLen = 2 + blocks * 5 + raw.length + 4;
    const out = new Uint8Array(idatLen);
    let q = 0;
    out[q++] = 0x78; out[q++] = 0x01;
    let offset = 0;
    for (;;) {
        const len = Math.min(65535, raw.length - offset);
        const final = (offset + len >= raw.length) ? 1 : 0;
        out[q++] = final;
        out[q++] = len & 0xff; out[q++] = (len >>> 8) & 0xff;
        const nlen = (~len) & 0xffff;
        out[q++] = nlen & 0xff; out[q++] = (nlen >>> 8) & 0xff;
        out.set(raw.subarray(offset, offset + len), q); q += len;
        offset += len;
        if (final) break;
    }
    const adler = png_adler32(raw);
    out[q++] = (adler >>> 24) & 0xff; out[q++] = (adler >>> 16) & 0xff;
    out[q++] = (adler >>> 8) & 0xff; out[q++] = adler & 0xff;
    return out;
}

/**
 * 直通 RGBA8 像素 → PNG 字节流（8bit RGBA、filter 0、无交错、zlib 压缩）。
 * 优先固定 Huffman RLE（透明批注图可从 33MB 压到 ~100KB），不可压缩数据回落
 * stored block；CRC32 / adler32 / 无第三方依赖，离线确定性生成。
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
    const compressed = deflate_fixed_rle(raw);
    const idat = compressed.length <= raw.length + 11 ? compressed : zlib_stored(raw);
    const total = 8 + 25 + (12 + idat.length) + 12;   // 签名 + IHDR + IDAT + IEND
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
 * @returns {Object} { ready, render_strokes, render_document, present_surface,
 *          readback_pixels, readback_png, resize, destroy, backend, available }
 */
export function create_wgpu_renderer(canvas, options = {}) {
    const gpu = (typeof navigator !== 'undefined' && navigator) ? navigator.gpu : undefined;
    if (!gpu) return _create_unavailable('navigator.gpu 不可用');
    if (!canvas || typeof canvas.getContext !== 'function') {
        return _create_unavailable('canvas 不可用');
    }

    const sharedDevice = options.sharedDevice || null;
    const sharedMaxTexDim = Number(options.sharedMaxTexDim) || 0;
    // 每个渲染器实例独立的 uniform bind group 缓存：管线组 → { draw, erase }
    // （同一渲染器读回可能用不同格式的管线组，故按管线组分开；但不能跨渲染器共享）
    const uniformBindCache = new WeakMap();
    const state = {
        canvas,
        gpu,
        options,
        device: null,
        ownsDevice: !sharedDevice,
        context: null,
        format: options.format || (gpu.getPreferredCanvasFormat ? gpu.getPreferredCanvasFormat() : 'bgra8unorm'),
        pipelines: options.sharedPipelines || null,
        width: 0,
        height: 0,
        dpr: 1,
        // 纹理尺寸上限（maxTextureDimension2D，init 从 device/adapter 学到）：
        // 0 = 未知 → 不钳制（行为与旧版逐字一致）。表面物理尺寸 = 逻辑尺寸 × dpr，
        // 超过上限会触发 WebGPU 校验错误（异步上报、不抛 JS 异常 → 静默失败）。
        maxTexDim: 0,
        uniform: null,
        uniformData: new Float32Array(8),
        buffers: new Map(),
        sampler: null,
        offscreen: null,
        offscreenView: null,
        offscreenW: 0,
        offscreenH: 0,
        offscreenFresh: false,
        // 复位（reset_surface）复用了旧纹理但尚未重绘：纹理内容在语义上已作废，
        // 读回前必须先用 clear 清空（旧行为是 destroy 后新建的零初始化纹理）。
        offscreenStale: false,
        compositeBind: null,
        // 呈现子矩形（物理像素，相对离屏表面）：交换链只覆盖这一块，
        // 合成 uv 窗口随之上移。null = 整屏（默认，行为与旧路径逐字一致）。
        presentRect: null,
        presentW: 0,
        presentH: 0,
        compositeUniform: null,   // 合成 uv 窗口（vec4：offset.xy + scale.zw）
        compositeUvData: null,
        compositeUvWritten: null,
        destroyed: false,
        readyFlag: false,
        initPromise: null,
        initError: null,
        lastFrame: { drawCalls: 0, eraseCalls: 0, compositeCalls: 0, triangles: 0, vertices: 0 },
        // 驻留式文档管线：笔画快照 + 逐笔区段 + CPU/GPU 驻留缓冲 + 绘制区间
        // （1:1 移植自 Viewstage-Rust 的 stroke-incremental-upload / cull）
        resident: {
            strokes: [],       // 快照（对象引用，用于 LCP 前缀比较）
            signatures: [],    // 每笔的廉价签名（长度/宽度/颜色等，原地改写可被发现）
            sections: [],      // { stroke, kind, vertexStart, vertexCount, indexStart, indexCount, bounds }
            cpu: null,         // { position, normal, width, side, color, index } 定长 typed array
            cap: { vertices: 0, indices: 0 },
            used: { vertices: 0, indices: 0 },
            gpu: null,         // { position:{buffer,size}, ..., index:{buffer,size}, capV, capI }
            uploaded: { vertices: 0, indices: 0 },  // GPU 已同步水位
            ranges: [],        // 最近一次计算的绘制区间（指向 rangesPrimary / rangesFallback）
            rangesPrimary: [], // 复用数组：剔除后的区间（每帧原地重填，不分配）
            rangesFallback: [],// 复用数组：区间数超限时退回的最小批
            rangePool: [],     // 区间对象池（只增不减：稳态零分配）
            syncScratch: [],   // 快照 LCP 的过滤暂存（复用，避免每事件一条 O(N) 数组分配）
            visibleSections: 0,
            culledSections: 0,
            lastUploadBytes: 0,
            lastDelta: 'none', // 'none' | 'append' | 'rebuild'
            diverged: false,   // render_strokes 叠加过像素 -> 下一次 render_document 必须清空重绘
            forceClear: false, // 下一帧必须清空离屏重画（diverged 的收口；不做整表重建）
        },
    };

    /** 有限正数 → 原样；否则 → 0（0 = 上限未知） */
    function _finite_positive(v) {
        return (Number.isFinite(v) && v > 0) ? v : 0;
    }

    /**
     * 纹理上限对生效 dpr 的单点钳制（原地改写 state.dpr）：
     * 表面物理尺寸 = 逻辑尺寸 × dpr，按较长边钳制使两边都不超过 maxTexDim。
     * maxTexDim = 0（未知）或逻辑尺寸尚未设置 → 不钳制（行为与旧版逐字一致）。
     * 幂等：clamp(clamp(x)) = clamp(x)，调用方可无条件重复调用。
     * @returns {boolean} dpr 是否被修改（调用方据此同步交换链尺寸）
     */
    function _clamp_dpr() {
        if (!(state.maxTexDim > 0)) return false;
        const longest = Math.max(state.width || 0, state.height || 0);
        if (!(longest > 0)) return false;
        const eff = Math.min(state.dpr, state.maxTexDim / longest);
        if (eff === state.dpr) return false;
        state.dpr = eff;
        return true;
    }

    /** 惰性初始化（requestAdapter / requestDevice 均为异步，失败可重试） */
    async function init() {
        if (state.destroyed) return false;
        if (state.device) return true;
        if (state.initPromise) return state.initPromise;
        state.initPromise = (async () => {
            let adapter = null;
            let device = sharedDevice;
            if (!device) {
                // PERF-PROBE(P4): prewarm:adapter — 适配器请求。预热与惰性初始化共用
                // （同一成本、两处受益）：设备初始化第一段，真机 ~1-10ms 量级
                // （tests/canvas/wgpu/bench/4k-baseline.md）。禁用态透传（零开销）。
                adapter = await probe_measure_async('prewarm:adapter',
                    () => state.gpu.requestAdapter({ powerPreference: 'high-performance' }));
                if (!adapter) throw new Error('requestAdapter 返回空（无 WebGPU 适配器）');
                // 纹理上限：适配器可能支持高于设备默认值（maxTextureDimension2D 默认 8192，
                // 许多桌面 GPU 为 16384）。不显式传 requiredLimits 时设备只拿默认值，
                // 超限表面（逻辑尺寸 × dpr）即触发 WebGPU 校验错误——该类错误异步上报、
                // 不抛 JS 异常，submit 仅报 Invalid CommandBuffer（静默失败，笔画全丢）。
                const adapterMaxTex = _finite_positive(adapter.limits && adapter.limits.maxTextureDimension2D);
                // PERF-PROBE(P4): prewarm:device — 设备请求。区间含上方 requiredLimits
                // 决策（maxTextureDimension2D 学习逻辑在内）；预热与惰性初始化共用。
                device = await probe_measure_async('prewarm:device', () => (adapterMaxTex > 0
                    ? adapter.requestDevice({ requiredLimits: { maxTextureDimension2D: adapterMaxTex } })
                    : adapter.requestDevice()));
                if (state.destroyed) {
                    device.destroy?.();
                    throw new Error('渲染器已销毁');
                }
                // 学到的上限：device 优先（实际授予值），adapter 兜底；0 = 未知 → 不钳制
                state.maxTexDim = _finite_positive(device.limits && device.limits.maxTextureDimension2D)
                    || adapterMaxTex;
            } else {
                state.maxTexDim = _finite_positive(sharedMaxTexDim)
                    || _finite_positive(device.limits && device.limits.maxTextureDimension2D);
            }
            // resize 可能先于 init 执行（当时上限未知、未钳制）：学到上限后无条件
            // 再钳一次（幂等）。必须在 getContext/configure 之前完成——交换链尺寸由
            // 表面尺寸推导（set_present_rect → canvas.width/height），钳制后自然在限内。
            if (_clamp_dpr()) set_present_rect(state.presentRect);
            // 诊断：未捕获 GPU 错误（校验错误等）由浏览器异步上报、不抛 JS 异常——
            // 不监听则此类失败完全静默（纹理超限事故的直接成因）。fake device 无
            // addEventListener，须守卫。
            if (typeof device.addEventListener === 'function') {
                device.addEventListener('uncapturederror', (e) => {
                    console.warn('[wgpu-renderer] GPU uncapturederror:', e?.error?.message || e);
                });
            }
            const context = state.canvas.getContext('webgpu');
            if (!context) throw new Error('canvas.getContext("webgpu") 失败');
            context.configure({ device, format: state.format, alphaMode: 'premultiplied' });
            state.device = device;
            state.context = context;
            // PERF-PROBE(P4): prewarm:pipelines — 管线组获取。缓存未命中 = WGSL 编译 ×3
            // （真机大头之一；PIPELINE_CACHE 按 device 键控，新设备必然 miss）。
            // 预热与惰性初始化共用。禁用态透传（probe_measure_async 直接返回调用结果）。
            state.pipelines = await probe_measure_async('prewarm:pipelines', _get_pipelines, device, state.format);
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

    // ==================== 驻留式文档管线（resident document pipeline） ====================
    // 1:1 语义移植自 Viewstage-Rust：
    //  - crates/viewgfx 静态上传（docs/stroke-incremental-upload.md）：驻留缓冲只由
    //    笔画集合决定；追加走前缀偏移增量写，橡皮擦/撤销整表重建；
    //  - crates/viewink-core/src/cull.rs：快照最长公共前缀 + 可见区间合并（上限
    //    MAX_STATIC_DRAWS，超限退回单批/最小批）。
    // 与旧实现的关键差异：render_document 的语义是「让表面显示恰好这份笔画表」，
    // 而非「把这些笔画叠加到表面」。因此：
    //   * 纯追加（历史只增长）→ 只镶嵌/上传新增笔画，离屏累积纹理保留既有像素；
    //   * 非追加变化（撤销/橡皮擦以外的中段改写/尺寸变化）→ 清空离屏后全量重绘；
    //   * 完全无变化 → 零提交（交换链保留上一帧）。
    // 这同时修掉旧路径的二次累积缺陷：旧实现每次 render_all 都把整段历史再叠加
    // 一遍（O(N²) 上载与 GPU 光栅化，AA 边缘二次衰减）。

    /**
     * 笔画签名：覆盖所有影响几何的廉价字段（长度 + 首尾坐标/宽度），O(1)。
     * 任何原地改写（追加点、改末点、换宽）都会改变签名 -> 整表重建；
     * 中段单点改写在真实使用中不存在（历史笔画一经提交即不可变，
     * 进行中的笔画只会增长尾部）。
     */
    function _stroke_signature(stroke) {
        // 廉价数值指纹：LCP 逐笔比较；只遍历短颜色串，不扫描历史点集。
        const pts = Array.isArray(stroke.points) ? stroke.points : null;
        const sw = Array.isArray(stroke.storedWidths) ? stroke.storedWidths : null;
        const vw = Array.isArray(stroke.variableWidths) ? stroke.variableWidths : null;
        const p0 = pts && pts.length ? pts[0] : null;
        const pN = pts && pts.length ? pts[pts.length - 1] : null;
        const color = typeof stroke.color === 'string' ? stroke.color : '';
        let h = 2166136261;
        h = Math.imul(h ^ (pts ? pts.length : -1), 16777619);
        h = Math.imul(h ^ (sw ? sw.length : -1), 16777619);
        h = Math.imul(h ^ (vw ? vw.length : -1), 16777619);
        h = Math.imul(h ^ ((stroke.lineWidth || 0) * 100), 16777619);
        h = Math.imul(h ^ ((stroke.eraserSize || 0) * 100), 16777619);
        h = Math.imul(h ^ (stroke.type === 'erase' ? 1 : 0), 16777619);
        h = Math.imul(h ^ (stroke.noTail === true ? 1 : 0), 16777619);
        h = Math.imul(h ^ (stroke.noStartTaper === true ? 1 : 0), 16777619);
        if (sw?.length) {
            h = Math.imul(h ^ ((sw[0] * 100) | 0), 16777619);
            h = Math.imul(h ^ ((sw[sw.length - 1] * 100) | 0), 16777619);
        }
        if (p0) h = Math.imul(h ^ ((p0.fromX * 100) | 0), 16777619) ^ ((p0.fromY * 100) | 0);
        if (pN) h = Math.imul(h ^ ((pN.toX * 100) | 0), 16777619) ^ ((pN.toY * 100) | 0);
        for (let i = 0; i < color.length; i++) h = Math.imul(h ^ color.charCodeAt(i), 16777619);
        return h >>> 0;
    }

    /**
     * 笔画包络盒（画布坐标）：点集 min/max 外扩「最大半宽 + AA 余量」。
     * 半宽取 lineWidth / stored|variable widths 最大值 / 配置笔宽的最大值，
     * 宁可偏大不可偏小。
     */
    function _stroke_bounds(stroke, opts) {
        const pts = (stroke && Array.isArray(stroke.points)) ? stroke.points : [];
        let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
        for (let i = 0; i < pts.length; i++) {
            const p = pts[i];
            if (!p) continue;
            for (let k = 0; k < 2; k++) {   // 0 = from 端，1 = to 端（零分配）
                const x = k === 0 ? p.fromX : p.toX;
                const y = k === 0 ? p.fromY : p.toY;
                if (!Number.isFinite(x) || !Number.isFinite(y)) continue;
                if (x < minX) minX = x;
                if (x > maxX) maxX = x;
                if (y < minY) minY = y;
                if (y > maxY) maxY = y;
            }
        }
        if (!(minX <= maxX)) return null;   // 空 / 全非有限：永不可见
        let half = Math.max(Number(stroke && stroke.lineWidth) || 0, Number(stroke && stroke.eraserSize) || 0,
            Number(opts && opts.penWidth) || 0, Number(opts && opts.eraserSize) || 0) / 2;
        const widths = (stroke && Array.isArray(stroke.storedWidths)) ? stroke.storedWidths
            : (stroke && Array.isArray(stroke.variableWidths) ? stroke.variableWidths : null);
        if (widths) {
            for (let i = 0; i < widths.length; i++) {
                const w = widths[i];
                if (Number.isFinite(w) && w / 2 > half) half = w / 2;
            }
        }
        const pad = half + 2;   // 圆帽/圆角外扩最大为半径 + 1px AA 过渡带
        return { minX: minX - pad, minY: minY - pad, maxX: maxX + pad, maxY: maxY + pad };
    }

    /** AABB 与矩形是否相交（未知边界一律视为可见：不剔除） */
    function _bounds_overlap(b, rect) {
        if (!b || !rect) return true;
        return b.minX <= rect.maxX && b.maxX >= rect.minX && b.minY <= rect.maxY && b.maxY >= rect.minY;
    }

    /** 可见矩形（画布坐标）：离屏纹理覆盖整个画布，CSS transform 负责平移缩放 → 画布外永远不可见 */
    function _canvas_rect() {
        const w = state.width || (state.canvas && state.canvas.width) || 0;
        const h = state.height || (state.canvas && state.canvas.height) || 0;
        if (!(w > 0) || !(h > 0)) return null;
        return { minX: 0, minY: 0, maxX: w, maxY: h };
    }

    /** 可见矩形（画布坐标）优先；未提供时回退到整画布。 */
    function _resolve_cull_rect(renderOptions) {
        const full = _canvas_rect();
        const vr = renderOptions && renderOptions.visibleRect;
        if (!vr || renderOptions.cullToViewport !== true) return full;
        const x = Number(vr.x);
        const y = Number(vr.y);
        const w = Number(vr.width);
        const h = Number(vr.height);
        if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(w) || !Number.isFinite(h)) return full;
        const pad = Math.max(0, Number(vr.padding) || 0);
        // world-space cull rect: used by tiled renderers where world coords are global
        // but the local surface is a tile (full would be local 0..tileW and wrongly clamp).
        if (renderOptions.cullSpace === 'world') {
            const minX = x - pad;
            const minY = y - pad;
            const maxX = x + w + pad;
            const maxY = y + h + pad;
            if (!(maxX > minX) || !(maxY > minY)) return full;
            return { minX, minY, maxX, maxY };
        }
        if (!full) return full;
        const minX = Math.max(full.minX, x - pad);
        const minY = Math.max(full.minY, y - pad);
        const maxX = Math.min(full.maxX, x + w + pad);
        const maxY = Math.min(full.maxY, y + h + pad);
        if (!(maxX > minX) || !(maxY > minY)) return full;
        return { minX, minY, maxX, maxY };
    }

    /**
     * CPU 驻留缓冲容量（按需增长）：直接跳到 need×RESIDENT_GROWTH，
     * 不再逐笔 1.5× 累乘——批量写入时由调用方先汇总本批需求后一次性分配，
     * 避免每笔追加都重新分配并拷贝整份 CPU 缓冲（O(N²) 拷贝）。
     */
    function _ensure_resident_cpu(extraV, extraI) {
        const r = state.resident;
        const needV = r.used.vertices + extraV;
        const needI = r.used.indices + extraI;
        if (r.cpu && r.cap.vertices >= needV && r.cap.indices >= needI) return;
        let capV = r.cap.vertices || RESIDENT_MIN_VERTICES;
        if (capV < needV) capV = Math.max(needV, Math.ceil(needV * RESIDENT_GROWTH));
        let capI = r.cap.indices || RESIDENT_MIN_INDICES;
        if (capI < needI) capI = Math.max(needI, Math.ceil(needI * RESIDENT_GROWTH));
        const grow = (Ctor, old, n) => {
            const a = new Ctor(n);
            if (old) a.set(old);
            return a;
        };
        const old = r.cpu || {};
        r.cpu = {
            position: grow(Float32Array, old.position, capV * 2),
            normal: grow(Float32Array, old.normal, capV * 2),
            width: grow(Float32Array, old.width, capV),
            side: grow(Float32Array, old.side, capV),
            color: grow(Uint32Array, old.color, capV),
            index: grow(Uint32Array, old.index, capI),
        };
        r.cap = { vertices: capV, indices: capI };
    }

    /** GPU 驻留缓冲与 CPU 容量对齐（重建即整表重传：uploaded 归零） */
    function _ensure_resident_gpu() {
        const r = state.resident;
        const dev = state.device;
        if (r.gpu && r.gpu.capV >= r.cap.vertices && r.gpu.capI >= r.cap.indices) return;
        const capV = r.cap.vertices;
        const capI = r.cap.indices;
        if (r.gpu) {
            for (const key of ['position', 'normal', 'width', 'side', 'color', 'index']) {
                r.gpu[key].buffer.destroy?.();
            }
            // PERF-PROBE(P7)：驻留 GPU 缓冲容量不足 → 销毁重建（整表重传）。
            // 稳态书写（append 流）应为 0 增长；非 0 即缓冲容量仍在爬升。
            if (probe_enabled()) probe_count('resident_gpu_recreates');
        }
        const mk = (name, size, usage) => ({
            buffer: dev.createBuffer({ size, usage, label: `wgpu-annotation-resident-${name}` }),
            size,
        });
        r.gpu = {
            position: mk('position', capV * 8, GPU_BUFFER_USAGE.VERTEX | GPU_BUFFER_USAGE.COPY_DST),
            normal: mk('normal', capV * 8, GPU_BUFFER_USAGE.VERTEX | GPU_BUFFER_USAGE.COPY_DST),
            width: mk('width', capV * 4, GPU_BUFFER_USAGE.VERTEX | GPU_BUFFER_USAGE.COPY_DST),
            side: mk('side', capV * 4, GPU_BUFFER_USAGE.VERTEX | GPU_BUFFER_USAGE.COPY_DST),
            color: mk('color', capV * 4, GPU_BUFFER_USAGE.VERTEX | GPU_BUFFER_USAGE.COPY_DST),
            index: mk('index', capI * 4, GPU_BUFFER_USAGE.INDEX | GPU_BUFFER_USAGE.COPY_DST),
            capV,
            capI,
        };
        r.uploaded = { vertices: 0, indices: 0 };
        if (probe_enabled()) probe_count('buffers_created', 6);
    }

    /** 把 CPU 驻留数据从已上传水位增量写进 GPU（forceAll=整表重传） */
    function _upload_resident(forceAll) {
        const r = state.resident;
        if (!state.device || r.used.vertices === 0) {
            r.lastUploadBytes = 0;
            return;
        }
        _ensure_resident_gpu();
        const fromV = forceAll ? 0 : Math.min(r.uploaded.vertices, r.used.vertices);
        const fromI = forceAll ? 0 : Math.min(r.uploaded.indices, r.used.indices);
        const q = state.device.queue;
        if (r.used.vertices > fromV) {
            const v0 = fromV, v1 = r.used.vertices;
            q.writeBuffer(r.gpu.position.buffer, v0 * 8, r.cpu.position.subarray(v0 * 2, v1 * 2));
            q.writeBuffer(r.gpu.normal.buffer, v0 * 8, r.cpu.normal.subarray(v0 * 2, v1 * 2));
            q.writeBuffer(r.gpu.width.buffer, v0 * 4, r.cpu.width.subarray(v0, v1));
            q.writeBuffer(r.gpu.side.buffer, v0 * 4, r.cpu.side.subarray(v0, v1));
            q.writeBuffer(r.gpu.color.buffer, v0 * 4, r.cpu.color.subarray(v0, v1));
            if (probe_enabled()) {
                probe_count('buffer_writes', 5);
                probe_count('bytes_uploaded', (v1 - v0) * 28);
            }
        }
        if (r.used.indices > fromI) {
            const i0 = fromI, i1 = r.used.indices;
            q.writeBuffer(r.gpu.index.buffer, i0 * 4, r.cpu.index.subarray(i0, i1));
            if (probe_enabled()) {
                probe_count('buffer_writes', 1);
                probe_count('bytes_uploaded', (i1 - i0) * 4);
            }
        }
        r.lastUploadBytes = (r.used.vertices - fromV) * 28 + (r.used.indices - fromI) * 4;
        // 原地写水位（每上传帧一个 {vertices,indices} 小对象也是分配，改为复用）
        r.uploaded.vertices = r.used.vertices;
        r.uploaded.indices = r.used.indices;
    }

    /** 追加一笔：镶嵌 → 写入 CPU 驻留缓冲 → 记账区段（不碰 GPU） */
    function _append_stroke_resident(stroke, opts, geometryCacheKey, reusable = false) {
        const signature = _stroke_signature(stroke);
        const geometry = buildCachedStrokeGeometry(stroke, opts, signature, geometryCacheKey, reusable);
        _append_built_resident(stroke, signature, geometry, opts);
    }

    /** 写入已镶嵌好的笔画（容量由调用方预先确保） */
    function _append_built_resident(stroke, signature, geometry, opts) {
        const r = state.resident;
        const v0 = r.used.vertices;
        const i0 = r.used.indices;
        if (!geometry) {
            // 空几何：仍需入快照（否则 LCP 永不一致），区段零长且不断开合并
            r.sections.push({ stroke, kind: 'draw', vertexStart: v0, vertexCount: 0, indexStart: i0, indexCount: 0, bounds: null });
        } else {
            const group = geometry.draw || geometry.erase;
            const kind = geometry.draw ? 'draw' : 'erase';
            const vCount = group.vertexCount;
            const iCount = group.indexCount;
            r.cpu.position.set(group.positions, v0 * 2);
            r.cpu.normal.set(group.normals, v0 * 2);
            r.cpu.width.set(group.lineWidths, v0);
            r.cpu.side.set(group.sides, v0);
            r.cpu.color.set(group.colors, v0);
            const dst = r.cpu.index;
            const src = group.indices;
            if (v0 === 0) dst.set(src, i0);
            else for (let k = 0; k < iCount; k++) dst[i0 + k] = src[k] + v0;
            r.sections.push({
                stroke, kind, vertexStart: v0, vertexCount: vCount,
                indexStart: i0, indexCount: iCount,
                bounds: _stroke_bounds(stroke, opts),
            });
            r.used.vertices = v0 + vCount;
            r.used.indices = i0 + iCount;
        }
        r.strokes.push(stroke);
        r.signatures.push(signature);
    }

    /**
     * 批量追加 [from, to) 区间的笔画：按 RESIDENT_BATCH 分块，
     * 每块先镶嵌并汇总顶点/索引需求 → 一次性扩容 → 再写入。
     *
     * 旧实现逐笔调用 _ensure_resident_cpu：新瓦片从 1024 容量起步，逐笔 1.5×
     * 重分配并整份拷贝 6 个 typed array（1000 笔 / 16 瓦片实测 grow 占 244ms）。
     * 分块后单块只扩容一次；后续块沿用已留出的 1.5× 余量，稳态零重分配。
     * 分块同时限制整表重建时的几何暂存峰值（不一次性持有整篇文档的镶嵌结果）。
     */
    function _append_resident_batch(list, from, to, opts, reusableStrokes = null) {
        let geometryCacheKey;
        for (let start = from; start < to; start += RESIDENT_BATCH) {
            const end = Math.min(to, start + RESIDENT_BATCH);
            const built = [];
            let addV = 0;
            let addI = 0;
            for (let i = start; i < end; i++) {
                if (geometryCacheKey === undefined) {
                    geometryCacheKey = strokeGeometryCacheKey(opts);
                    if (probe_enabled()) probe_count('geometry_cache_key_builds');
                }
                const stroke = list[i];
                const signature = _stroke_signature(stroke);
                const reusable = !!(reusableStrokes && reusableStrokes.has(stroke));
                const geometry = buildCachedStrokeGeometry(stroke, opts, signature, geometryCacheKey, reusable);
                const group = geometry ? (geometry.draw || geometry.erase) : null;
                if (group) {
                    addV += group.vertexCount;
                    addI += group.indexCount;
                }
                built.push({ stroke, signature, geometry });
            }
            if (addV > 0 || addI > 0) _ensure_resident_cpu(addV, addI);
            for (let i = 0; i < built.length; i++) {
                const b = built[i];
                _append_built_resident(b.stroke, b.signature, b.geometry, opts);
            }
        }
    }

    /** 收缩到前 n 笔：区段/快照截断、水位回退、上传水位收紧（GPU 旧字节不再被读） */
    function _resident_truncate_to(n) {
        const r = state.resident;
        r.sections.length = n;
        r.strokes.length = n;
        r.signatures.length = n;
        const last = r.sections[r.sections.length - 1];
        r.used.vertices = last ? last.vertexStart + last.vertexCount : 0;
        r.used.indices = last ? last.indexStart + last.indexCount : 0;
        r.uploaded.vertices = Math.min(r.uploaded.vertices, r.used.vertices);
        r.uploaded.indices = Math.min(r.uploaded.indices, r.used.indices);
    }

    /**
     * 驻留缓冲滞回收缩：撤销大量笔画 / 清空后，CPU/GPU 容量仍停在历史峰值。
     * 使用量低于容量 25% 时收缩到 used×1.5（滞回：收缩后需再降 83% 才会二次收缩，
     * 不会在连续撤销中抖动）；销毁旧 GPU 缓冲并归零上传水位，下一帧随 rebuild 整表重传。
     */
    function _resident_shrink_if_sparse() {
        const r = state.resident;
        if (r.cap.vertices <= RESIDENT_MIN_VERTICES * 2) return;
        if (r.used.vertices > r.cap.vertices * 0.25) return;
        const capV = Math.max(RESIDENT_MIN_VERTICES, Math.ceil(r.used.vertices * 1.5));
        const capI = Math.max(RESIDENT_MIN_INDICES, Math.ceil(r.used.indices * 1.5));
        if (capV >= r.cap.vertices && capI >= r.cap.indices) return;
        const old = r.cpu || {};
        r.cpu = {
            position: old.position.slice(0, capV * 2),
            normal: old.normal.slice(0, capV * 2),
            width: old.width.slice(0, capV),
            side: old.side.slice(0, capV),
            color: old.color.slice(0, capV),
            index: old.index.slice(0, capI),
        };
        r.cap = { vertices: capV, indices: capI };
        if (r.gpu) {
            for (const key of ['position', 'normal', 'width', 'side', 'color', 'index']) {
                r.gpu[key].buffer.destroy?.();
            }
            r.gpu = null;
        }
        r.uploaded.vertices = 0;
        r.uploaded.indices = 0;
    }

    /**
     * 驻留缓冲按实际占用收缩（缩放收尾 / 空闲时由接入层调度）：
     * 批量追加后容量 = need×1.5，稳定文档会长期带着这部分余量（16 瓦片合计 ~15MB）。
     * 收缩到 used×1.1（保留少量追加余量），GPU 缓冲同步重建并整表重传，
     * 避免「缩容后首笔再触发扩容整表重传」的延迟落到书写路径上。
     * @returns {boolean} 是否发生收缩
     */
    function compact_resident() {
        if (state.destroyed) return false;
        const r = state.resident;
        if (!r.cpu || r.used.vertices === 0) return false;
        const capV = Math.max(RESIDENT_MIN_VERTICES, Math.ceil(r.used.vertices * 1.1));
        const capI = Math.max(RESIDENT_MIN_INDICES, Math.ceil(r.used.indices * 1.1));
        if (capV >= r.cap.vertices && capI >= r.cap.indices) return false;
        const old = r.cpu;
        r.cpu = {
            position: old.position.slice(0, capV * 2),
            normal: old.normal.slice(0, capV * 2),
            width: old.width.slice(0, capV),
            side: old.side.slice(0, capV),
            color: old.color.slice(0, capV),
            index: old.index.slice(0, capI),
        };
        r.cap = { vertices: capV, indices: capI };
        if (r.gpu) {
            for (const key of ['position', 'normal', 'width', 'side', 'color', 'index']) {
                r.gpu[key].buffer.destroy?.();
            }
            r.gpu = null;
        }
        r.uploaded.vertices = 0;
        r.uploaded.indices = 0;
        if (state.device) _upload_resident(true);
        return true;
    }

    /** 整表重建（中段改写）：CPU 原地从零重写，GPU 水位归零等待整表重传 */
    function _resident_rebuild(strokes, opts, reusableStrokes = null) {
        const r = state.resident;
        // 原地清空（保留容量）：整表重建在撤销/橡皮擦/预览每笔都会发生，换新数组
        // 等于每事件重新增长一遍 O(N) 的底层存储。外部不持有这三个数组的引用。
        r.strokes.length = 0;
        r.signatures.length = 0;
        r.sections.length = 0;
        // 水位原地归零（对象复用；r.uploaded 被 _upload_resident 原地写）
        r.used.vertices = 0;
        r.used.indices = 0;
        r.uploaded.vertices = 0;
        r.uploaded.indices = 0;
        _append_resident_batch(strokes, 0, strokes.length, opts, reusableStrokes);
    }

    /**
     * 快照 LCP 同步：返回值语义
     *  - 'none'    ：笔画表未变（视图无变化时零提交）
     *  - 'append'  ：纯追加（前缀未动、只在尾部增长）→ 增量镶嵌/上传，保留离屏像素
     *  - 'rebuild' ：截断/中段改写 → 离屏像素必须清空重绘（已画内容无法撤销）
     */
    function _resident_sync(strokes, opts, syncHints = {}) {
        const r = state.resident;
        // 跨瓦片复用提示：只有落在 >1 瓦片的笔画几何值得占共享缓存层
        const reusableStrokes = syncHints.reusableStrokes || null;
        // 复用暂存：大文档下每事件一条 O(N) 数组分配（800 笔 ≈ 6.4KB）被摊掉；
        // 语义不变（只按顺序收有效笔画），reset 时清空以释放旧笔画引用。
        const next = r.syncScratch;
        const hintedPrefix = Array.isArray(strokes) && Number.isInteger(syncHints.stablePrefixCount)
            ? Math.max(0, Math.min(r.strokes.length, strokes.length, syncHints.stablePrefixCount))
            : 0;
        if (hintedPrefix > 0) {
            next.length = hintedPrefix;
            if (probe_enabled()) probe_count('resident_sync_prefix_reuses', hintedPrefix);
            for (let i = hintedPrefix; i < strokes.length; i++) {
                const stroke = strokes[i];
                if (stroke && typeof stroke === 'object') next.push(stroke);
                if (probe_enabled()) probe_count('resident_sync_suffix_scans');
            }
        } else {
            next.length = 0;
        }
        if (hintedPrefix === 0 && Array.isArray(strokes)) {
            for (const s of strokes) if (s && typeof s === 'object') next.push(s);
        }
        if (r.diverged) {
            // 表面被 render_strokes 叠加过：离屏像素不能再复用，但**驻留快照本身
            // 仍然有效**（render_strokes 从不改写快照）→ 照常做 LCP 同步（可命中
            // 追加/截断分支，不重新镶嵌），只把本帧标记为必须清空重绘。
            // 旧实现直接整表重建：每次 draw 预览之后的首次文档渲染都要 O(N) 重镶嵌。
            r.diverged = false;
            r.forceClear = true;
        }
        const prev = r.strokes;
        const max = Math.min(prev.length, next.length);
        const verifiedPrefix = Math.min(max, hintedPrefix);
        let lcp = verifiedPrefix;
        while (lcp < max && prev[lcp] === next[lcp]) {
            if (probe_enabled()) probe_count('resident_signature_checks');
            if (r.signatures[lcp] !== _stroke_signature(next[lcp])) break;
            lcp++;
        }
        if (lcp === next.length && next.length === prev.length) return 'none';
        if (lcp === prev.length) {
            _append_resident_batch(next, prev.length, next.length, opts, reusableStrokes);
            return 'append';
        }
        if (lcp === next.length) {
            // 纯截断（undo）：丢弃尾部区段；GPU 旧字节保留（水位收紧后不会再被绘制/读取）
            _resident_truncate_to(lcp);
            _resident_shrink_if_sparse();
            return 'rebuild';
        }
        if (lcp === next.length - 1) {
            // 尾笔改写 /「尾部包含」（O1 后缀重建）：
            //  - 尾笔改写：进行中的一笔（例如对照窗格的 preview 笔）原地增长——等长、仅尾笔不同；
            //  - 尾部包含（O1 新增覆盖）：erase 预览稳态下 prev 尾部多出 N 条预览段
            //    （首笔期间每段都作为独立 stroke 追加进快照），next 的尾笔是把这些预览段
            //    合并成的 committed 完整笔画——前缀逐元素一致、prev 尾段被 next 尾笔「包含」。
            // 两种情形都只丢旧尾、重镶嵌新尾；前缀几何全部复用（旧尾像素无法撤销 ->
            // 仍需清空重绘）。truncate 后快照与 next 逐元素一致，后续 sync 必为 none/append。
            // 安全性：执行到本分支必有 lcp < prev.length（否则已在 append 分支返回）且
            // lcp === next.length - 1，故 prev.length >= next.length 恒成立——放宽只是把
            // 「等长尾笔改写」推广到「prev 尾部多出 N 条预览段」；真「中段改写」
            // （lcp <= next.length-2）不满足条件，仍走 _resident_rebuild，语义不变。
            // 语义边界：两次 render_document 之间几何 opts 变化（penWidth/eraserSize/
            // penEffectMode）时，前缀不随新 opts 重镶嵌——append/尾笔改写分支同样不追踪
            // opts（_stroke_signature 不含 opts，驻留管线既有契约）；预览场景 opts 整笔
            // 冻结、主路径 geometry_options 每调用同源，实际无差异。
            // PERF-PROBE(P7)：后缀复用命中（O1 后 erase 稳态每笔 +1、rebuilds 不再增长）
            if (probe_enabled()) probe_count('resident_suffix_reuses');
            _resident_truncate_to(lcp);
            // 容量必須先確保再寫入：新尾筆幾何可能大於被截斷的舊尾（進行中筆原地
            // 增長 / erase 預覽段合併成 committed 完整筆），而 compact（used×1.1）/
            // shrink（×1.5）後餘量極小——直接 set 越界即 RangeError
            // （Float32Array.set offset out of bounds）。批量追加/整表重建路徑
            // 均經 _ensure_resident_cpu，唯獨本分支缺保護（真機 erase 提交已觸發）。
            const tailKey = strokeGeometryCacheKey(opts);
            if (probe_enabled()) probe_count('geometry_cache_key_builds');
            const tailSignature = _stroke_signature(next[lcp]);
            const tailGeometry = buildCachedStrokeGeometry(next[lcp], opts, tailSignature, tailKey,
                !!(reusableStrokes && reusableStrokes.has(next[lcp])));
            const tailGroup = tailGeometry ? (tailGeometry.draw || tailGeometry.erase) : null;
            if (tailGroup) _ensure_resident_cpu(tailGroup.vertexCount, tailGroup.indexCount);
            _append_built_resident(next[lcp], tailSignature, tailGeometry, opts);
            return 'rebuild';
        }
        // 兜底：真「中段改写」（前缀只匹配到中间）→ 整表重建（重镶嵌 + 上传水位归零）。
        // PERF-PROBE(P7)：整表重建次数（稳态书写 append 流应为 0 增长；corpus
        // redundant_upload_ratio p95 放大即来自此路径的整表重传）
        if (probe_enabled()) probe_count('resident_rebuilds');
        _resident_rebuild(next, opts, reusableStrokes);
        _resident_shrink_if_sparse();
        return 'rebuild';
    }

    /**
     * 合并区间（原地填充 out）：相邻同类型且索引连续 → 合并；空区段跳过且不断开
     * 合并（Rust 同名不变量）。viewRect 非空时不可见区段断开合并
     * （Rust cull_visible 的「相邻可见笔画合并」）。
     *
     * 区间对象取自复用池 r.rangePool（只增不减）：稳态（文档规模稳定后）零分配。
     * 池被 primary / fallback 两个数组共用——同一时刻只有一个数组会被返回并读取。
     * @returns {number} 参与合并的可见区段数
     */
    function _merge_ranges(out, viewRect, fromSection) {
        const r = state.resident;
        const sections = r.sections;
        const pool = r.rangePool;
        out.length = 0;
        let poolIndex = 0;
        let visible = 0;
        let cur = null;
        for (let i = fromSection; i < sections.length; i++) {
            const s = sections[i];
            if (s.indexCount === 0) continue;
            if (viewRect && !_bounds_overlap(s.bounds, viewRect)) { cur = null; continue; }
            visible++;
            if (cur && cur.kind === s.kind && cur.indexStart + cur.indexCount === s.indexStart) {
                cur.indexCount += s.indexCount;
            } else {
                let o = pool[poolIndex];
                if (!o) o = pool[poolIndex] = { kind: '', indexStart: 0, indexCount: 0 };
                poolIndex++;
                o.kind = s.kind;
                o.indexStart = s.indexStart;
                o.indexCount = s.indexCount;
                out.push(o);
                cur = o;
            }
        }
        return visible;
    }

    /**
     * 绘制区间：基线 = 按 draw/erase 类型合并全部区段的最小批；有可见矩形时，
     * 不可见区段断开合并。剔除只会减少或拆分区段；拆分后区间数超过上限则退回
     * 基线（只丢剔除收益，不改变正确性）。
     *
     * 返回的数组是驻留复用的（rangesPrimary / rangesFallback）：调用方只在本次
     * 绘制中读取（r.ranges 仅 document_stats 读 length），不得跨帧保留引用。
     */
    function _compute_draw_ranges(viewRect, fromSection = 0) {
        const r = state.resident;
        const total = r.sections.length - fromSection;
        const primary = r.rangesPrimary;
        const visible = _merge_ranges(primary, viewRect || null, fromSection);
        if (!viewRect) {
            // 无可见矩形：基线即结果（可见区段数沿用原语义：含空区段）
            r.visibleSections = total;
            r.culledSections = 0;
            return primary;
        }
        r.visibleSections = visible;
        r.culledSections = total - visible;
        if (primary.length === 0) return primary;
        if (primary.length > MAX_DRAW_RANGES) {
            // 超限：退回最小批。primary 不再被返回，池从头覆盖是安全的。
            _merge_ranges(r.rangesFallback, null, fromSection);
            return r.rangesFallback;
        }
        return primary;
    }

    /** 脏矩形：本次追加区段包络盒的并集（画布坐标）；整表重建时返回 null（=整屏） */
    function _dirty_rect(fromSection, delta) {
        if (delta !== 'append') return null;
        const r = state.resident;
        let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
        for (let i = fromSection; i < r.sections.length; i++) {
            const b = r.sections[i].bounds;
            if (!b) continue;
            if (b.minX < minX) minX = b.minX;
            if (b.minY < minY) minY = b.minY;
            if (b.maxX > maxX) maxX = b.maxX;
            if (b.maxY > maxY) maxY = b.maxY;
        }
        if (!(minX <= maxX)) return { empty: true };
        return { minX, minY, maxX, maxY };
    }

    /**
     * 物理像素裁剪矩形归一化（相对离屏表面）：
     *  - 缺失 / 非对象 / 任一字段非有限 → null（忽略）；
     *  - 夹取到表面范围 [0,w]×[0,h]（向外取整到整像素）；
     *  - 夹取后退化（宽或高 ≤ 0）→ null（忽略，不设置零面积 scissor）。
     * @param {{x:number,y:number,w:number,h:number}|null|undefined} rect
     * @param {number} w @param {number} h - 表面物理尺寸
     * @returns {{x:number,y:number,w:number,h:number}|null}
     */
    function clamp_scissor(rect, w, h) {
        if (!rect || typeof rect !== 'object') return null;
        const { x, y, w: rw, h: rh } = rect;
        if (![x, y, rw, rh].every(Number.isFinite)) return null;
        const x0 = Math.max(0, Math.floor(x));
        const y0 = Math.max(0, Math.floor(y));
        const x1 = Math.min(w, Math.ceil(x + rw));
        const y1 = Math.min(h, Math.ceil(y + rh));
        if (!(x1 > x0) || !(y1 > y0)) return null;
        return { x: x0, y: y0, w: x1 - x0, h: y1 - y0 };
    }

    /**
     * 「表面」物理尺寸 = 逻辑画布尺寸 × dpr：离屏累积纹理 / 笔画坐标空间的大小。
     * 注意与交换链尺寸（canvas.width/height）区分：呈现子矩形（presentRect）只
     * 缩小交换链与合成面积，不改变离屏表面与坐标空间。
     */
    function surfacePixelSize() {
        const w = Math.max(1, Math.ceil((state.width || 1) * state.dpr));
        const h = Math.max(1, Math.ceil((state.height || 1) * state.dpr));
        return [w, h];
    }

    /** 交换链物理尺寸（= canvas.width/height；呈现子矩形时小于表面尺寸） */
    function canvasPixelSize() {
        const cssW = state.canvas.width || 0;
        const cssH = state.canvas.height || 0;
        if (cssW > 0 && cssH > 0) return [cssW, cssH];
        return surfacePixelSize();
    }

    function _create_offscreen_view(w, h) {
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
        state.offscreenStale = false;   // 新纹理按规范零初始化：内容即「空白」
        if (probe_enabled()) {
            probe_count('textures_created');
            probe_count('offscreen_recreates');
        }
        state.compositeBind = null;
        return state.offscreenView;
    }

    function ensureOffscreenView() {
        const [w, h] = surfacePixelSize();
        if (state.offscreen && state.offscreenW === w && state.offscreenH === h) {
            return state.offscreenView;
        }
        return probe_measure('offscreen_texture_create', _create_offscreen_view, w, h);
    }

    /**
     * uniform bind group（按管线组缓存：读回可用不同格式的一套管线，
     * bind group layout 来自管线 getBindGroupLayout，故须按 pipelines 分别建）。
     */
    function ensureUniformBind(pipelines, name) {
        let entry = uniformBindCache.get(pipelines);
        if (!entry) {
            entry = { draw: null, erase: null };
            uniformBindCache.set(pipelines, entry);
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
        if (!state.compositeUniform) {
            state.compositeUniform = state.device.createBuffer({
                size: 16,
                usage: GPU_BUFFER_USAGE.UNIFORM | GPU_BUFFER_USAGE.COPY_DST,
                label: 'wgpu-annotation-composite-uv',
            });
            state.compositeUvData = new Float32Array([0, 0, 1, 1]);
            state.compositeUvWritten = null;
        }
        const layout = state.pipelines.composite.getBindGroupLayout(0);
        state.compositeBind = state.device.createBindGroup({
            layout,
            entries: [
                { binding: 0, resource: state.offscreenView },
                { binding: 1, resource: state.sampler },
                { binding: 2, resource: { buffer: state.compositeUniform } },
            ],
        });
        // PERF-PROBE: 合成 bind group 创建（离屏纹理重建后才会重新创建）
        if (probe_enabled()) probe_count('bind_groups_created');
        return state.compositeBind;
    }

    /**
     * 设置呈现子矩形（物理像素，相对离屏表面）：交换链只保留这一块，
     * 合成时把 0..1 的屏幕 uv 映射回离屏纹理的对应子区间。
     *
     * 语义：null / 非法 / 覆盖整屏 → 整屏呈现（旧行为）。交换链尺寸随之调整，
     * 离屏表面与笔画坐标空间**不变**（surfacePixelSize 由逻辑尺寸 × dpr 决定）。
     * 调用方负责设置画布元素的 CSS 尺寸/定位（画布显示多大由调用方决定）。
     * @param {{x:number,y:number,w:number,h:number}|null} rect
     * @returns {{x:number,y:number,w:number,h:number}|null} 归一化后的矩形
     */
    function set_present_rect(rect) {
        const [sw, sh] = surfacePixelSize();
        let next = null;
        if (rect && [rect.x, rect.y, rect.w, rect.h].every((v) => Number.isFinite(v))
            && rect.w > 0 && rect.h > 0) {
            const x = Math.max(0, Math.min(sw - 1, Math.round(rect.x)));
            const y = Math.max(0, Math.min(sh - 1, Math.round(rect.y)));
            const w = Math.max(1, Math.min(sw - x, Math.round(rect.w)));
            const h = Math.max(1, Math.min(sh - y, Math.round(rect.h)));
            next = (x === 0 && y === 0 && w === sw && h === sh) ? null : { x, y, w, h };
        }
        state.presentRect = next;
        const pw = next ? next.w : sw;
        const ph = next ? next.h : sh;
        if (state.canvas) {
            const w0 = state.canvas.width, h0 = state.canvas.height;
            if (w0 !== pw) state.canvas.width = pw;
            if (h0 !== ph) state.canvas.height = ph;
            // PERF-PROBE(P5)：交换链尺寸实际变更（ResizeBuffers 频率）。D3D12 的
            // ResizeBuffers 需等在途 Present，是 UI 卡顿/阻塞高风险点（见预览 stage
            // DRAW_GROWTH_QUANTUM 注释）。KPI：稳态一笔 resize 次数 <= 包络盒跨越的
            // 量化格数；begin 不得引入 resize。
            if ((w0 !== pw || h0 !== ph) && probe_enabled()) probe_count('swapchain_resizes');
        }
        state.presentW = pw;
        state.presentH = ph;
        state.compositeUvWritten = null;   // 强制下一次呈现重写 uv uniform
        return next;
    }

    /** 仅把驻留离屏表面重新合成到交换链，不重绘或重镶嵌笔画。 */
    async function present_surface() {
        if (state.destroyed || !(await init())) return false;
        if (probe_enabled()) {
            probe_gpu_bind(state.device);
            probe_frame_begin();
            probe_mark('composite');
        }
        ensureOffscreenView();
        if (state.offscreenFresh || state.offscreenStale) clearOffscreen();
        const encoder = state.device.createCommandEncoder({ label: 'wgpu-annotation-present-only' });
        if (probe_enabled()) probe_count('encoder_creations');
        const currentTexture = state.context.getCurrentTexture();
        const compositeBind = ensureCompositeBind();
        writeCompositeUv();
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
        present.setBindGroup(0, compositeBind);
        present.draw(3);
        if (probe_enabled()) {
            probe_count('composite_draw_calls');
            probe_mark('submit');
        }
        present.end();
        state.device.queue.submit([encoder.finish()]);
        if (probe_enabled()) {
            probe_count('submits');
            if (probe_gpu_active()) await probe_gpu_collect(state.device);
            probe_frame_end();
        }
        state.lastFrame = { drawCalls: 0, eraseCalls: 0, compositeCalls: 1, triangles: 0, vertices: 0 };
        return true;
    }

    /** 写合成 uv 窗口（有变化才写；整屏时为 (0,0,1,1)） */
    function writeCompositeUv() {
        if (!state.compositeUniform) return;
        const [sw, sh] = surfacePixelSize();
        const rect = state.presentRect;
        const uv = state.compositeUvData;
        const nx = rect ? rect.x / sw : 0;
        const ny = rect ? rect.y / sh : 0;
        const nw = rect ? rect.w / sw : 1;
        const nh = rect ? rect.h / sh : 1;
        const last = state.compositeUvWritten;
        if (last && last[0] === nx && last[1] === ny && last[2] === nw && last[3] === nh) return;
        uv[0] = nx; uv[1] = ny; uv[2] = nw; uv[3] = nh;
        state.device.queue.writeBuffer(state.compositeUniform, 0, uv);
        state.compositeUvWritten = [nx, ny, nw, nh];
        if (probe_enabled()) probe_count('uniform_writes');
    }

    function writeUniforms(renderOptions, pwOverride, phOverride) {
        const [pw0, ph0] = surfacePixelSize();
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
        // 累积语义与驻留文档语义不可混用：叠加过像素后，下一次 render_document
        // 必须以整表重建收口（否则会误以为表面 == 快照而漏画/重画）。
        state.resident.diverged = true;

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

        // 脏区 scissor：增量笔画只触碰自身 bounds，避免整 tile 全量光栅化
        const [pw, ph] = surfacePixelSize();
        let scissor = clamp_scissor(renderOptions.scissor, pw, ph);
        if (!scissor) {
            let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
            for (let si = 0; si < strokes.length; si++) {
                const b = _stroke_bounds(strokes[si], renderOptions);
                if (!b) continue;
                if (b.minX < minX) minX = b.minX;
                if (b.minY < minY) minY = b.minY;
                if (b.maxX > maxX) maxX = b.maxX;
                if (b.maxY > maxY) maxY = b.maxY;
            }
            if (minX <= maxX) {
                const dpr = state.dpr || 1;
                const scale = Number.isFinite(renderOptions.scale) ? renderOptions.scale : 1;
                const offX = Number.isFinite(renderOptions.offsetX) ? renderOptions.offsetX
                    : (renderOptions.offset && Number.isFinite(renderOptions.offset.x) ? renderOptions.offset.x : 0);
                const offY = Number.isFinite(renderOptions.offsetY) ? renderOptions.offsetY
                    : (renderOptions.offset && Number.isFinite(renderOptions.offset.y) ? renderOptions.offset.y : 0);
                const lxA = minX * scale + offX;
                const lxB = maxX * scale + offX;
                const lyA = minY * scale + offY;
                const lyB = maxY * scale + offY;
                const x0 = Math.max(0, Math.floor(Math.min(lxA, lxB) * dpr) - 1);
                const y0 = Math.max(0, Math.floor(Math.min(lyA, lyB) * dpr) - 1);
                const x1 = Math.min(pw, Math.ceil(Math.max(lxA, lxB) * dpr) + 1);
                const y1 = Math.min(ph, Math.ceil(Math.max(lyA, lyB) * dpr) + 1);
                if (x1 > x0 && y1 > y0) {
                    const area = (x1 - x0) * (y1 - y0);
                    if (area < pw * ph * 0.6) scissor = { x: x0, y: y0, w: x1 - x0, h: y1 - y0 };
                }
            }
        }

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
        state.offscreenStale = false;   // clear 后内容已定义（整幅清空）
        if (scissor) accumulate.setScissorRect(scissor.x, scissor.y, scissor.w, scissor.h);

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

        // ---- pass 2：离屏 → 交换链合成（可只呈现子矩形） ----
        const currentTexture = state.context.getCurrentTexture();
        // 先建 bind 再写 uv（首帧 uniform 由 ensureCompositeBind 创建，见 render_document 同处注释）
        const compositeBind = ensureCompositeBind();
        writeCompositeUv();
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
        present.setBindGroup(0, compositeBind);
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

    /**
     * 文档级渲染：让表面显示**恰好**这份笔画表（驻留缓冲 + 快照 LCP + 绘制期剔除）。
     *
     * 与 render_strokes（累积语义：把给定笔画叠加到表面）的分工：
     *  - 主批注路径每次提交的都是完整历史 → render_document（本函数）；
     *  - 实时预览是「先铺历史、再逐段追加」→ render_strokes。
     *
     * 幂等：同一笔画表重复调用零提交（交换链保留上一帧）；纯追加只镶嵌/上传新增
     * 笔画；截断/中段改写清空离屏后全量重绘。
     * @param {Array<Object>} strokes - 完整笔画历史
     * @param {Object} [renderOptions] - 同 render_strokes（几何 + 变换）
     * @param {{stablePrefixCount?:number}} [syncHints] - 内部调用方确认未变的前缀长度
     * @returns {Promise<boolean>}
     */
    async function render_document(strokes, renderOptions = {}, syncHints = {}) {
        if (state.destroyed) return false;
        if (!(await init())) return false;
        if (probe_enabled()) { probe_gpu_bind(state.device); probe_frame_begin(); }

        const r = state.resident;
        const opts = geometryOptions(renderOptions);
        const prevCount = r.sections.length;
        const delta = probe_measure('resident_sync', _resident_sync, strokes, opts, syncHints);
        r.lastDelta = delta;
        const dirty = _dirty_rect(prevCount, delta);
        // 「表面失效」三态：从未创建 / 尺寸（DPR）变化 / 上一帧已标记待清空
        const [pw, ph] = surfacePixelSize();
        const surfaceStale = !state.offscreen || state.offscreenW !== pw || state.offscreenH !== ph;
        // forceFull：调用方要求「保持驻留表不变，但把整份文档重画进目标」。
        // 与 rebuild 的区别是**不重新镶嵌/上传**（resident 快照仍然有效）：
        // 典型用途 = 预览层 erase 的包络盒增长（scissor 变了，已画像素不能复用，
        // 但历史几何完全驻留）。只做一次 clear + 全区间 GPU 重绘。
        // forceClear：上一帧 render_strokes 叠加过离屏像素（diverged）→ 像素作废，
        // 但快照仍有效，同样只清空重画、不重镶嵌。
        const forceFull = renderOptions.forceFull === true;
        const forceClear = r.forceClear === true;
        r.forceClear = false;
        const needsFull = forceFull || forceClear || delta === 'rebuild' || state.offscreenFresh || surfaceStale;

        // 幂等：笔画表未变且表面有效 → 不提交、不重绘
        if (delta === 'none' && !needsFull) {
            if (probe_enabled()) { probe_count('document_noop'); probe_frame_end(); }
            state.lastFrame = { drawCalls: 0, eraseCalls: 0, compositeCalls: 0, triangles: 0, vertices: 0 };
            return true;
        }

        if (probe_enabled()) probe_mark('accumulate');
        writeUniforms(renderOptions);
        _upload_resident(false);
        // 增量帧只绘制本次追加的区段（离屏累积纹理已含历史，重画全部历史
        // 既是 O(N) 顶点开销，也是半透明/擦除笔画的二次累积缺陷）；
        // 整表帧（清空重绘）从 0 开始绘制全部可见区段。
        const rangeFrom = (!needsFull && delta === 'append') ? prevCount : 0;
        const ranges = _compute_draw_ranges(_resolve_cull_rect(renderOptions), rangeFrom);
        r.ranges = ranges;

        // 全部被剔除且无需整屏重绘：没有任何可见变化 → 零提交
        if (ranges.length === 0 && !needsFull) {
            if (probe_enabled()) { probe_count('document_fully_culled'); probe_frame_end(); }
            state.lastFrame = { drawCalls: 0, eraseCalls: 0, compositeCalls: 0, triangles: 0, vertices: 0 };
            return true;
        }

        const encoder = state.device.createCommandEncoder({ label: 'wgpu-annotation-document' });
        if (probe_enabled()) probe_count('encoder_creations');

        // 脏矩形 → 物理像素裁剪（仅增量帧；整表重绘或面积过大不裁剪）。
        // 注意：脏矩形是画布（离屏表面）坐标 → 物理像素，夹取必须用**表面**尺寸
        // （上方 pw/ph = surfacePixelSize），不得用交换链尺寸（canvas.width/height）：
        // 预览 stage 的交换链 = 笔画包络盒（set_present_rect 缩小），用它会把增量
        // 裁剪错夹到包络盒 → 超出盒的新增像素画不进离屏表面（盒扩展呈现后露白）。
        // 主窗口两值恒等，行为逐字不变。
        let scissor = null;
        if (!needsFull && dirty && !dirty.empty) {
            const dpr = state.dpr || 1;
            // 脏矩形来自 resident.sections 的 bounds（世界/画布坐标），而离屏表面是
            // 局部坐标：世界 → 表面局部 = world * scale + offset（着色器同一变换；
            // 分块瓦片 offset = -tileOrigin）。不换算会把世界坐标直接当局部像素裁剪，
            // 增量笔画在 tile 内只画到 [worldMinX, worldMaxX] 区间 → 跨瓦片笔画被截断。
            const scale = Number.isFinite(renderOptions.scale) ? renderOptions.scale : 1;
            const offX = Number.isFinite(renderOptions.offsetX) ? renderOptions.offsetX
                : (renderOptions.offset && Number.isFinite(renderOptions.offset.x) ? renderOptions.offset.x : 0);
            const offY = Number.isFinite(renderOptions.offsetY) ? renderOptions.offsetY
                : (renderOptions.offset && Number.isFinite(renderOptions.offset.y) ? renderOptions.offset.y : 0);
            const lxA = dirty.minX * scale + offX;
            const lxB = dirty.maxX * scale + offX;
            const lyA = dirty.minY * scale + offY;
            const lyB = dirty.maxY * scale + offY;
            const x0 = Math.max(0, Math.floor(Math.min(lxA, lxB) * dpr) - 1);
            const y0 = Math.max(0, Math.floor(Math.min(lyA, lyB) * dpr) - 1);
            const x1 = Math.min(pw, Math.ceil(Math.max(lxA, lxB) * dpr) + 1);
            const y1 = Math.min(ph, Math.ceil(Math.max(lyA, lyB) * dpr) + 1);
            if (x1 > x0 && y1 > y0) {
                const area = (x1 - x0) * (y1 - y0);
                if (area < pw * ph * 0.6) scissor = { x: x0, y: y0, w: x1 - x0, h: y1 - y0 };
            }
        }

        // 显式裁剪（renderOptions.scissor，物理像素，相对离屏表面）：整表帧也生效
        // （预览层「历史只铺到笔画包络盒」）。越界夹取到表面范围（pw/ph，同上）；
        // 退化则忽略。显式约束优先于上面的脏矩形优化：两者作用于同一 pass 的同一个 scissor。
        const explicitScissor = clamp_scissor(renderOptions.scissor, pw, ph);
        if (explicitScissor) scissor = explicitScissor;

        // ---- pass 1：离屏累积（追加帧 load 保留；整表帧 clear 后重绘） ----
        const offscreenView = ensureOffscreenView();
        const accumulate = encoder.beginRenderPass(with_pass_timestamps({
            label: 'wgpu-annotation-accumulate',
            colorAttachments: [{
                view: offscreenView,
                loadOp: needsFull ? 'clear' : 'load',
                storeOp: 'store',
                clearValue: { r: 0, g: 0, b: 0, a: 0 },
            }],
        }, 'accumulate'));
        if (probe_enabled()) probe_count('render_passes');
        if (needsFull) {
            state.offscreenFresh = false;
            state.offscreenStale = false;   // clear 不受 scissor 影响：整幅内容已定义
        }
        if (scissor) accumulate.setScissorRect(scissor.x, scissor.y, scissor.w, scissor.h);

        const frame = { drawCalls: 0, eraseCalls: 0, compositeCalls: 1, triangles: 0, vertices: 0 };
        if (r.gpu && ranges.length > 0) {
            accumulate.setVertexBuffer(0, r.gpu.position.buffer);
            accumulate.setVertexBuffer(1, r.gpu.normal.buffer);
            accumulate.setVertexBuffer(2, r.gpu.width.buffer);
            accumulate.setVertexBuffer(3, r.gpu.side.buffer);
            accumulate.setVertexBuffer(4, r.gpu.color.buffer);
            accumulate.setIndexBuffer(r.gpu.index.buffer, 'uint32');
            let lastKind = null;
            for (const range of ranges) {
                if (range.kind !== lastKind) {
                    accumulate.setPipeline(state.pipelines[range.kind]);
                    accumulate.setBindGroup(0, ensureUniformBind(state.pipelines, range.kind));
                    lastKind = range.kind;
                    if (range.kind === 'draw') frame.drawCalls++; else frame.eraseCalls++;
                }
                accumulate.drawIndexed(range.indexCount, 1, range.indexStart, 0, 0);
                frame.triangles += range.indexCount / 3;
                frame.vertices += range.indexCount / 2;
            }
            if (probe_enabled()) {
                probe_count('draw_ranges', ranges.length);
                probe_count('draw_indexed_calls', ranges.length);
                probe_count('triangles', frame.triangles);
                probe_count('vertices', frame.vertices);
            }
        }
        accumulate.end();
        if (probe_enabled()) probe_mark('composite');

        // ---- pass 2：离屏 → 交换链合成 ----
        // 注意：交换链图像每帧全新，必须在交换链覆盖的范围内完整重画（不能只画
        // 脏矩形，否则区域外内容丢失）。呈现子矩形（presentRect）把交换链本身
        // 缩小到脏区，因此这里仍是「整个交换链」的完整合成，只是面积更小。
        const currentTexture = state.context.getCurrentTexture();
        // 先建 bind（首帧会在此创建 compositeUniform），再写 uv：旧顺序在首帧
        // uniform 尚不存在时静默跳过写入，合成按全零 uv 采样（整屏压进小交换链）。
        const compositeBind = ensureCompositeBind();
        writeCompositeUv();
        // loadOp 'clear' 保留（不是正确性需要：合成三角形覆盖整个交换链且无混合）。
        // clear 在 TBDR 上通常比 load 便宜（load 要把旧内容读进 tile 内存）；
        // 本机 present-cost 实测（5120×2880 ≈ 3.36ms/pass）只覆盖 clear 变体，
        // 无 A/B 数据证明 load 更快 → 不盲改。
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
        present.setBindGroup(0, compositeBind);
        present.draw(3);
        if (probe_enabled()) probe_count('composite_draw_calls');
        present.end();
        if (probe_enabled()) probe_mark('submit');

        probe_measure('encoder_finish', () => {
            state.device.queue.submit([encoder.finish()]);
        });
        const isFirstDocumentFrame = !state._firstDocumentFrameSeen;
        if (probe_enabled()) {
            probe_count('submits');
            if (isFirstDocumentFrame) {
                state._firstDocumentFrameSeen = true;
                probe_count('first_document_frame');
            }
        }
        if (probe_enabled() && probe_gpu_active()) await probe_gpu_collect(state.device);
        if (probe_enabled()) probe_frame_end();
        if (isFirstDocumentFrame) {
            try {
                const snap = (typeof window !== 'undefined' && window.__VIEWSTAGE_PERF__?.snapshot)
                    ? window.__VIEWSTAGE_PERF__.snapshot()
                    : null;
                if (snap) {
                    const payload = { summary: snap.summary, counts: snap.counts, recent: snap.ring.slice(-5) };
                    console.info('[wgpu-perf] first document frame snapshot', payload);
                    const tauri = typeof window !== 'undefined' ? window.__TAURI__ : null;
                    if (tauri?.fs?.writeTextFile) {
                        (async () => {
                            const dir = (typeof window !== 'undefined' && window.cacheDir)
                                ? window.cacheDir
                                : (tauri.path?.appCacheDir ? await tauri.path.appCacheDir() : (tauri.path?.tempDir ? await tauri.path.tempDir() : ''));
                            if (!dir) return;
                            const sep = dir.endsWith('\\') || dir.endsWith('/') ? '' : '\\';
                            const p = `${dir}${sep}viewstage-wgpu-first-frame.json`;
                            await tauri.fs.writeTextFile(p, JSON.stringify({ at: Date.now(), payload }, null, 2));
                            console.info('[wgpu-perf] first frame snapshot written:', p);
                        })().catch(() => {});
                    }
                }
            } catch { /* ignore */ }
        }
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
        return surfacePixelSize();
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
    /** 读回 MAP_READ buffer 池：最多 1 块 + 空闲回收，避免 4K 级 buffer 长期常驻 */
    const readbackPool = [];
    const READBACK_POOL_MAX = 1;
    const READBACK_POOL_IDLE_MS = 30000;
    let readbackPoolTimer = null;
    function _clear_readback_pool() {
        if (readbackPoolTimer !== null) {
            clearTimeout(readbackPoolTimer);
            readbackPoolTimer = null;
        }
        for (const entry of readbackPool) entry.buffer.destroy?.();
        readbackPool.length = 0;
    }
    function _schedule_readback_pool_evict() {
        if (readbackPoolTimer !== null) clearTimeout(readbackPoolTimer);
        readbackPoolTimer = setTimeout(() => {
            readbackPoolTimer = null;
            _clear_readback_pool();
        }, READBACK_POOL_IDLE_MS);
        // 浏览器无 unref；Node 测试桩下不阻塞进程退出
        if (readbackPoolTimer && typeof readbackPoolTimer.unref === 'function') {
            readbackPoolTimer.unref();
        }
    }
    function _acquire_readback_buffer(size, label) {
        if (readbackPoolTimer !== null) {
            clearTimeout(readbackPoolTimer);
            readbackPoolTimer = null;
        }
        for (let i = readbackPool.length - 1; i >= 0; i--) {
            if (readbackPool[i].size === size) return readbackPool.splice(i, 1)[0].buffer;
        }
        const buffer = state.device.createBuffer({
            size,
            usage: GPU_BUFFER_USAGE.MAP_READ | GPU_BUFFER_USAGE.COPY_DST,
            label: `wgpu-annotation-readback-${label}`,
        });
        if (probe_enabled()) probe_count('readback_buffers_created');
        return buffer;
    }
    function _release_readback_buffer(buffer, size) {
        if (readbackPool.length < READBACK_POOL_MAX) {
            readbackPool.push({ buffer, size });
            _schedule_readback_pool_evict();
        } else buffer.destroy?.();
    }

    async function copyTextureToPixels(texture, w, h, format, raw, label, existingEncoder) {
        const { bytesPerRow, size } = readbackLayout(w, h);
        const buffer = _acquire_readback_buffer(size, label);
        // PERF-PROBE: 读回搬运字节（拍照 / 历史压缩路径的重度指标）
        if (probe_enabled()) probe_count('readback_bytes', size);
        let reusable = false;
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
            reusable = true;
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
            if (reusable) _release_readback_buffer(buffer, size);
            else buffer.destroy?.();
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
     * 清空离屏累积纹理：reset_surface 复用旧纹理后、再次渲染前的读回前置。
     * 旧行为是复位即 destroy → 读回时新建零初始化纹理；复用后必须显式 clear
     * 才能保持读回结果一致（全透明）。
     */
    function clearOffscreen() {
        const encoder = state.device.createCommandEncoder({ label: 'wgpu-annotation-offscreen-clear' });
        const pass = encoder.beginRenderPass({
            label: 'wgpu-annotation-offscreen-clear',
            colorAttachments: [{
                view: state.offscreenView,
                loadOp: 'clear',
                storeOp: 'store',
                clearValue: { r: 0, g: 0, b: 0, a: 0 },
            }],
        });
        pass.end();
        state.device.queue.submit([encoder.finish()]);
        state.offscreenFresh = false;
        state.offscreenStale = false;
        if (probe_enabled()) {
            probe_count('encoder_creations');
            probe_count('render_passes');
            probe_count('submits');
        }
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
        // 复位复用后尚未渲染：语义上表面为空，但纹理里仍是旧像素 → 先清空
        if (state.offscreenStale) clearOffscreen();
        const [w, h] = surfacePixelSize();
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

    /**
     * 调整画布尺寸（CSS 像素 × dpr → 物理像素）。
     *
     * 可选第 4 参数 presentRect（物理像素，相对新表面）：在同一次调用里直接
     * 应用呈现子矩形，避免「先按整表面设一次交换链、随后再收缩」的二次
     * ResizeBuffers（D3D12 需等在途 Present，是新建/降档瓦片卡顿的高风险点）。
     * 不传时维持旧语义（沿用 state.presentRect，尺寸未变则不动交换链）。
     * @returns {{width:number, height:number, dpr:number,
     *            presentRect:({x:number,y:number,w:number,h:number}|null)}}
     *          新表面物理尺寸、实际生效 dpr（可能被纹理上限钳制）、归一化呈现矩形
     */
    function resize(w, h, dpr = 1, presentRect) {
        const nw = Number.isFinite(w) ? w : 0;
        const nh = Number.isFinite(h) ? h : 0;
        const nd = Number.isFinite(dpr) && dpr > 0 ? dpr : 1;
        const prevW = state.width;
        const prevH = state.height;
        const prevDpr = state.dpr;
        state.width = nw;
        state.height = nh;
        state.dpr = nd;
        // 纹理上限的单点钳制（唯一入口）：writeUniforms 的 dpr / scissor /
        // set_present_rect / surfacePixelSize 全读 state.dpr → 全链一致。
        // maxTexDim = 0（未知）时不钳制——行为与旧版逐字一致。
        _clamp_dpr();
        const changed = prevW !== nw || prevH !== nh || state.dpr !== prevDpr;
        // 交换链尺寸 = 呈现子矩形（按新表面尺寸重新夹取）或整屏；
        // 离屏表面始终是逻辑尺寸 × dpr（surfacePixelSize）。
        // 尺寸未变时**不动交换链**：预览每笔 begin 都会 resize，旧实现按上一笔的
        // 呈现矩形重设一次交换链（随后又被本笔的矩形覆盖）= 每笔多一次
        // ResizeBuffers（D3D12 需等在途 Present，是卡顿的高风险点）。
        if (changed) {
            // 物理尺寸不变但映射（dpr / 逻辑尺寸）变了（窗口表面跨 DPR 档位复用同一
            // 物理纹理）：旧像素对应的世界区域已变 → 下一帧必须清空重画（不重建纹理）。
            const [pw0, ph0] = surfacePixelSize();
            if (state.offscreen && state.offscreenW === pw0 && state.offscreenH === ph0) {
                state.offscreenFresh = true;
            }
        }
        if (changed || presentRect !== undefined) {
            set_present_rect(presentRect !== undefined ? presentRect : state.presentRect);
        }
        const [pw, ph] = surfacePixelSize();
        return { width: pw, height: ph, dpr: state.dpr, presentRect: state.presentRect };
    }

    /**
     * 复位表面内容但保留 device / 管线 / 顶点缓冲容量 / 驻留快照：
     * 离屏累积纹理下次渲染以首帧 clear 复用，笔画表由下一次 render_document
     * 的 LCP 同步（追加/截断免重镶嵌）。
     * 语义 = 「同一设备上换一张空白纸」，用于预览 stage 每条笔画复用核心
     * （避免逐笔新建 device / 重新编译管线）。
     *
     * 4K 关键点：离屏纹理 = 表面物理像素（3840×2160 @dpr2 = 7680×4320 ≈ 132MB）。
     * 尺寸不变时不销毁纹理、也不丢弃合成 bind group（它引用该纹理视图）：
     * 只置 offscreenFresh，下次渲染 loadOp 'clear'。此前每笔一次 destroy +
     * createTexture + createBindGroup 是 4K 下每笔一次的固定开销。
     * 尺寸已变化时丢弃旧表面，由 ensureOffscreenView 按新尺寸重建。
     */
    function reset_surface() {
        if (state.destroyed) return;
        const [pw, ph] = surfacePixelSize();
        if (state.offscreen && state.offscreenW === pw && state.offscreenH === ph) {
            // 同尺寸：保留纹理与 compositeBind；内容由下一次渲染的 clear 清空。
            // 在渲染前读回则先走 clear（见 readback_pixels 的 offscreenStale 分支）。
            state.offscreenFresh = true;
            state.offscreenStale = true;
        } else {
            // 尺寸已变化（或从未创建）：丢弃旧表面，交给 ensureOffscreenView 重建。
            state.offscreen?.destroy?.();
            state.offscreen = null;
            state.offscreenView = null;
            state.offscreenW = 0;
            state.offscreenH = 0;
            state.offscreenFresh = true;
            state.offscreenStale = false;
            state.compositeBind = null;
        }
        const r = state.resident;
        // 保留驻留快照与上传水位：复位只作废**离屏像素**（下次渲染首帧 clear），
        // 快照仍代表「已镶嵌的笔画表」。下一次 render_document 用 LCP 同步：
        // 纯追加/纯截断都无需重新镶嵌（旧实现清空快照 → 每笔首次文档渲染 O(N)
        // 重镶嵌，800 笔实测 ~0.4s；这是 erase 预览起笔长任务的来源）。
        r.ranges = r.rangesPrimary;
        r.rangesPrimary.length = 0;
        r.rangesFallback.length = 0;
        r.syncScratch.length = 0;   // 暂存只释放引用（容量由引擎保留）
        r.lastUploadBytes = 0;
        r.lastDelta = 'none';
        // 表面语义上已空白：diverged 不再成立；forceClear 无意义（首帧必 clear）
        r.diverged = false;
        r.forceClear = false;
    }

    /** 驻留管线统计（探针 / 开发者面板 / 测试）：容量、水位、剔除与上传字节 */
    function document_stats() {
        const r = state.resident;
        return {
            strokes: r.strokes.length,
            sections: r.sections.length,
            visibleSections: r.visibleSections,
            culledSections: r.culledSections,
            ranges: r.ranges.length,
            rangePool: r.rangePool.length,     // 区间对象池（稳态不随帧增长 = 无每帧分配）
            syncScratch: r.syncScratch.length,  // 快照过滤暂存（= 最近同步的笔画数，不累积）
            vertices: r.used.vertices,
            indices: r.used.indices,
            capacityVertices: r.cap.vertices,
            capacityIndices: r.cap.indices,
            uploadedVertices: r.uploaded.vertices,
            uploadedIndices: r.uploaded.indices,
            lastUploadBytes: r.lastUploadBytes,
            lastDelta: r.lastDelta,
            residentBytes: r.cap.vertices * 28 + r.cap.indices * 4,
            readbackPoolBytes: readbackPool.reduce((sum, entry) => sum + entry.size, 0),
            geometryCacheBytes: strokeGeometryCacheBytes,
        };
    }

    /** 销毁：幂等 */
    function destroy() {
        if (state.destroyed) return;
        state.destroyed = true;
        for (const entry of state.buffers.values()) entry.buffer.destroy?.();
        state.buffers.clear();
        _clear_readback_pool();
        if (state.resident.gpu) {
            for (const key of ['position', 'normal', 'width', 'side', 'color', 'index']) {
                state.resident.gpu[key].buffer.destroy?.();
            }
            state.resident.gpu = null;
        }
        state.offscreen?.destroy?.();
        state.offscreen = null;
        state.offscreenView = null;
        state.sampler?.destroy?.();
        state.sampler = null;
        state.compositeBind = null;
        state.compositeUniform?.destroy?.();
        state.compositeUniform = null;
        state.uniform?.destroy?.();
        state.uniform = null;
        try { state.context?.unconfigure?.(); } catch { /* 上下文可能已失效 */ }
        if (state.ownsDevice) {
            try { state.device?.destroy?.(); } catch { /* 设备可能已失效 */ }
        }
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
        _device() { return state.device; },
        _pipelines() { return state.pipelines; },
        _max_tex_dim() { return state.maxTexDim; },
        init,
        render_strokes,
        render_document,
        reset_surface,
        set_present_rect,
        present_surface,
        compact_resident,
        document_stats,
        readback_pixels,
        readback_png,
        resize,
        destroy,
    };
}