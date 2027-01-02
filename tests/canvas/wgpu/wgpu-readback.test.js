/**
 * canvas/wgpu — GPU 读回导出（wgpu-renderer.readback_pixels / readback_png）
 *
 * 验收：拍照合成 / 历史压缩的渲染器侧能力——copyTextureToBuffer → mapAsync →
 * 逐行提取（stride padding 剔除）→ RGBA/BGRA 归一化（交换 R/B、反预乘）→
 * PNG data URL（内置无依赖编码器）。覆盖：
 *   1. 一次性路径（strokes）：离屏纹理创建 / pass 形状 / 几何上传 == 几何层；
 *   2. 累积路径（无 strokes）：读离屏累积纹理（活体表面内容）；
 *   3. 格式处理：bgra8unorm ↔ rgba8unorm 归一化一致、raw 保留纹理字节序；
 *   4. 对齐 / stride：bytesPerRow 256 倍数、buffer 大小公式、padding 剔除；
 *   5. 异步失败：mapAsync 拒绝 → null（不抛错、buffer 已销毁）；
 *   6. 边界：空 strokes 全透明、erase 透明底无对象可擦、destroy 后 null；
 *   7. PNG：data URL 前缀 / 签名 / IHDR / IDAT（固定 Huffman RLE + stored 兜底）解码往返；
 *   8. 不可用渲染器（无 navigator.gpu）读回 null。
 *
 * fake-gpu 基建（tests/helpers/fake-gpu.js）+ 本文件局部读回增强：
 * createCommandEncoder.copyTextureToBuffer / MAP_READ buffer 的
 * mapAsync / getMappedRange / unmap（可控填充与可控失败）。
 */
import { test, describe, beforeEach } from 'node:test';
import assert from 'node:assert/strict';
import { inflateSync } from 'node:zlib';
import { installBrowserEnv, installNavigator } from '../../helpers/env.js';
import { createFakeAnnotationCanvas, createFakeGpu } from '../../helpers/fake-gpu.js';
import { create_wgpu_renderer } from '../../../src/modules/canvas/wgpu/wgpu-renderer.js';
import { build_stroke_geometry } from '../../../src/modules/canvas/wgpu/wgpu-stroke-geometry.js';

installBrowserEnv();

const HLINE = (n, step = 10) => Array.from({ length: n }, (_, i) => ({
    fromX: i * step, fromY: 0, toX: (i + 1) * step, toY: 0,
}));
const drawStroke = (points, extra = {}) => ({ type: 'draw', color: '#3498db', points, lineWidth: 10, ...extra });
const eraseStroke = (points, extra = {}) => ({ type: 'erase', eraserSize: 20, points, ...extra });

/**
 * fake 读回增强：copyTextureToBuffer 记录 + MAP_READ buffer 的 map 三件套。
 * @param {Object} fake - createFakeGpu() 产物
 * @param {{fill?: Function, fail?: boolean}} [hooks]
 *   fill(buffer, latestCopy) —— mapAsync 解析前同步填充 mapped 数据；
 *   fail —— mapAsync 拒绝（异步失败路径）。
 * @returns {{copies: Array, uploads: Array}} copyTextureToBuffer 记录 / writeBuffer 数据
 */
function installReadbackSupport(fake, hooks = {}) {
    const copies = [];
    const uploads = [];
    const originalCreateBuffer = fake.device.createBuffer.bind(fake.device);
    fake.device.createBuffer = (desc) => {
        const buf = originalCreateBuffer(desc);
        if (desc.usage & 1) { // GPUBufferUsage.MAP_READ
            const data = new Uint8Array(desc.size);
            buf.__readbackData = data;
            buf.mapAsync = async () => {
                if (hooks.fail) throw new Error('fake: mapAsync 拒绝');
                hooks.fill?.(buf, copies.length ? copies[copies.length - 1] : null);
            };
            buf.getMappedRange = () => buf.__readbackData.buffer;
            // 与真实 WebGPU 一致：unmap 后 buffer 可再次 map（读回池复用同一 buffer）
            buf.unmap = () => {};
        }
        return buf;
    };
    const originalEncoder = fake.device.createCommandEncoder.bind(fake.device);
    fake.device.createCommandEncoder = (desc) => {
        const enc = originalEncoder(desc);
        enc.copyTextureToBuffer = (source, destination, copySize) => {
            copies.push({ source, destination, copySize });
            fake.log.push(['copyTextureToBuffer',
                (source.texture && source.texture.label) || '',
                (destination.buffer && destination.buffer.label) || '']);
        };
        return enc;
    };
    const originalWrite = fake.device.queue.writeBuffer.bind(fake.device.queue);
    fake.device.queue.writeBuffer = (buffer, offset, data) => {
        uploads.push({ label: buffer.label, offset, data });
        return originalWrite(buffer, offset, data);
    };
    return { copies, uploads };
}

/** 装配一套可读回环境（fresh fake GPU + navigator + webgpu canvas） */
function setup(options = {}) {
    const fake = createFakeGpu(options);
    const nav = installNavigator({ gpu: fake.gpu, devicePixelRatio: 1 });
    const canvas = createFakeAnnotationCanvas('webgpu', fake.log);
    const renderer = create_wgpu_renderer(canvas);
    renderer.resize(40, 24, 1); // 物理像素 40×24
    return { fake, canvas, renderer, restore: () => nav.restore() };
}

/** 按行写入合成图像（RGBA 逻辑像素），返回 fill 回调（供 mapAsync 前调用） */
function fillImage(w, h, bytesPerRow, pixelFn) {
    return (buf) => {
        const data = new Uint8Array(buf.__readbackData.buffer, 0, buf.__readbackData.length);
        data.fill(0xEE); // padding 与未写区域填垃圾值——证明 padding 被剔除
        for (let y = 0; y < h; y++) {
            for (let x = 0; x < w; x++) {
                const [r, g, b, a] = pixelFn(x, y);
                data[y * bytesPerRow + x * 4 + 0] = r;
                data[y * bytesPerRow + x * 4 + 1] = g;
                data[y * bytesPerRow + x * 4 + 2] = b;
                data[y * bytesPerRow + x * 4 + 3] = a;
            }
        }
    };
}

/** 取某一组上传的 buffer 数据（同名多次上传取最后一次） */
function readGroup(uploads, prefix) {
    const last = (name) => {
        for (let i = uploads.length - 1; i >= 0; i--) {
            if (uploads[i].label === `wgpu-annotation-${prefix}-${name}`) return uploads[i].data;
        }
        return null;
    };
    return {
        positions: last('positions'), normals: last('normals'),
        lineWidths: last('widths'), sides: last('sides'),
        colors: last('colors'), indices: last('indices'),
    };
}

beforeEach(() => {
    globalThis.window.DRAW_CONFIG = { penColor: '#3498db', penWidth: 5, eraserSize: 20, penEffectMode: 'off' };
});

describe('GPU 读回 — 一次性路径（strokes → 离屏纹理 → copyTextureToBuffer）', () => {
    test('rgba8unorm：纹理/pass/copy 形状 + 元数据（bytesPerRow=256、rowBytes、尺寸）', async () => {
        const { fake, renderer, restore } = setup();
        try {
            const hooks = { fill: fillImage(40, 24, 256, (x, y) => [x * 6 & 0xff, y * 10 & 0xff, 128, 255]) };
            const { copies, uploads } = installReadbackSupport(fake, hooks);
            const strokes = [drawStroke(HLINE(3))];
            const r = await renderer.readback_pixels({ strokes, width: 40, height: 24, format: 'rgba8unorm' });
            assert.ok(r, '读回应成功');
            // 元数据
            assert.equal(r.width, 40);
            assert.equal(r.height, 24);
            assert.equal(r.format, 'rgba8unorm');
            assert.equal(r.bytesPerRow, 256, '40×4=160B → 上取整到 256');
            assert.equal(r.rowBytes, 160);
            assert.equal(r.pixels.length, 160 * 24);
            // copy 记录：目标 buffer 大小 = 256×(24−1)+160 = 6128（4 的倍数）
            assert.equal(copies.length, 1, '恰好一次 copyTextureToBuffer');
            const copy = copies[0];
            assert.deepEqual(copy.copySize, [40, 24, 1]);
            assert.equal(copy.destination.bytesPerRow, 256);
            assert.equal(copy.destination.buffer.size, 256 * 23 + 160);
            assert.equal(copy.destination.offset, 0);
            assert.equal(copy.source.texture.label, 'wgpu-annotation-readback-oneshot');
            assert.equal(copy.source.texture.format, 'rgba8unorm');
            // 渲染 pass 与 copy 同一次提交（真机保证渲染先于复制执行；不是一个
            // 只编码未提交的空 encoder）
            const submits = fake.log.filter(e => e[0] === 'submit');
            const finishes = fake.log.filter(e => e[0] === 'finish');
            assert.equal(submits.length, 1, '渲染 + 复制恰好一次 submit');
            assert.equal(submits[0][1], 1, '单命令缓冲');
            assert.equal(finishes.length, 1);
            assert.equal(finishes[0][1], 1, '命令缓冲含 1 个 render pass');
            const copyIdx = fake.log.findIndex(e => e[0] === 'copyTextureToBuffer');
            const passIdx = fake.log.findIndex(e => e[0] === 'beginRenderPass');
            const endIdx = fake.log.findIndex(e => e[0] === 'endPass');
            assert.ok(passIdx >= 0 && endIdx >= 0 && copyIdx > endIdx,
                '顺序：beginRenderPass → endPass → copyTextureToBuffer');
            assert.ok(fake.log.findIndex(e => e[0] === 'drawIndexed') > passIdx, '渲染 pass 内有 drawIndexed');
            // 离屏纹理 usage 含 COPY_SRC（真机 copyTextureToBuffer 前置条件）
            // GPUTextureUsage: COPY_SRC=0x01 TEXTURE_BINDING=0x04 RENDER_ATTACHMENT=0x10
            assert.ok(copy.source.texture.usage & 0x10, 'RENDER_ATTACHMENT');
            assert.ok(copy.source.texture.usage & 0x01, 'COPY_SRC');
            // 几何上传与几何层逐字节一致（提交层忠实直通）
            const expected = build_stroke_geometry(strokes, { lineCap: 'round', lineJoin: 'round' }).draw;
            const up = readGroup(uploads, 'draw');
            assert.ok(up.positions, '应上传 draw 几何');
            assert.deepEqual(Array.from(up.positions), Array.from(expected.positions));
            assert.deepEqual(Array.from(up.indices), Array.from(expected.indices));
            // 像素：合成图像逐行提取正确（padding 0xEE 未混入）
            for (let y = 0; y < 24; y++) {
                for (let x = 0; x < 40; x++) {
                    const i = (y * 40 + x) * 4;
                    const [r0, g0] = [x * 6 & 0xff, y * 10 & 0xff];
                    assert.deepEqual([r.pixels[i], r.pixels[i + 1], r.pixels[i + 2], r.pixels[i + 3]],
                        [r0, g0, 128, 255], `pixel(${x},${y})`);
                }
            }
        } finally { restore(); }
    });

    test('像素归一化：预乘 → 直通 RGBA（a=0 清零、a<255 反预乘）', async () => {
        const { fake, renderer, restore } = setup();
        try {
            // 逻辑像素：左上 (51,102,153,128) 预乘 / 右上 (10,20,30,0) / 左下 (200,200,200,255) / 右下 (0,0,0,1)
            const hooks = { fill: fillImage(2, 2, 256, (x, y) => [
                y === 0 ? (x === 0 ? 51 : 10) : (x === 0 ? 200 : 0),
                y === 0 ? (x === 0 ? 102 : 20) : (x === 0 ? 200 : 0),
                y === 0 ? (x === 0 ? 153 : 30) : (x === 0 ? 200 : 0),
                y === 0 ? (x === 0 ? 128 : 0) : (x === 0 ? 255 : 1),
            ]) };
            installReadbackSupport(fake, hooks);
            const r = await renderer.readback_pixels({
                strokes: [drawStroke(HLINE(2))], width: 2, height: 2, format: 'rgba8unorm',
            });
            const p = r.pixels;
            // (51,102,153,128) → 反预乘（round）
            assert.deepEqual([p[0], p[1], p[2], p[3]], [102, 203, Math.min(255, Math.round(153 * 255 / 128)), 128],
                'a=128 预乘 → 直通');
            // (10,20,30,0) → a=0 清零
            assert.deepEqual([p[4], p[5], p[6], p[7]], [0, 0, 0, 0], 'a=0 → RGB 清零');
            // (200,200,200,255) → 原样
            assert.deepEqual([p[8], p[9], p[10], p[11]], [200, 200, 200, 255], 'a=255 原样');
            // (0,0,0,1) → 反预乘后仍 0
            assert.deepEqual([p[12], p[13], p[14], p[15]], [0, 0, 0, 1], 'a=1 黑预乘 → 直通黑');
        } finally { restore(); }
    });

    test('bgra8unorm ↔ rgba8unorm：同一逻辑图像归一化输出逐字节一致（R/B 交换正确）', async () => {
        // 同源逻辑像素，两个格式的纹理字节序不同 → 归一化后必须相同
        const logical = [
            [52, 101, 152, 255], [200, 100, 50, 128], [0, 0, 0, 0], [255, 255, 255, 64],
        ];
        const run = async (format, swapped) => {
            const { fake, renderer, restore } = setup();
            try {
                const hooks = { fill: fillImage(2, 2, 256, (x, y) => {
                    const [r, g, b, a] = logical[y * 2 + x];
                    return swapped ? [b, g, r, a] : [r, g, b, a];
                }) };
                installReadbackSupport(fake, hooks);
                return renderer.readback_pixels({
                    strokes: [drawStroke(HLINE(2))], width: 2, height: 2, format,
                });
            } finally { restore(); }
        };
        const rgba = await run('rgba8unorm', false);
        const bgra = await run('bgra8unorm', true);
        assert.equal(rgba.format, 'rgba8unorm');
        assert.equal(bgra.format, 'bgra8unorm');
        assert.deepEqual(Array.from(bgra.pixels), Array.from(rgba.pixels), 'BGR→RGB 交换后两格式输出一致');
        // 交叉验证：输出确为直通 RGBA（与逻辑像素的直通值一致——四通道全部反预乘）
        const straight = (r, g, b, a) => a === 0 ? [0, 0, 0, 0]
            : [Math.min(255, Math.round(r * 255 / a)), Math.min(255, Math.round(g * 255 / a)),
            Math.min(255, Math.round(b * 255 / a)), a];
        const expect = [];
        for (const [r, g, b, a] of logical) expect.push(...straight(r, g, b, a));
        assert.deepEqual(Array.from(rgba.pixels), expect, 'rgba8unorm 输出 = 直通 RGBA');
        assert.deepEqual(Array.from(bgra.pixels), expect, 'bgra8unorm 输出 = 同一组直通 RGBA');
    });

    test('raw:true：保留纹理原始字节序（bgra8unorm → B,G,R,A）与预乘，仅剔除 stride padding', async () => {
        const { fake, renderer, restore } = setup();
        try {
            const hooks = { fill: fillImage(3, 2, 256, (x, y) => [x + 1, 200 - y, 100, y === 0 ? 255 : 128]) };
            installReadbackSupport(fake, hooks);
            const r = await renderer.readback_pixels({
                strokes: [drawStroke(HLINE(2))], width: 3, height: 2, format: 'bgra8unorm', raw: true,
            });
            // 原样字节序 + 预乘：第 0 行第 0 像素的纹理字节 (B,G,R,A) = (1,200,100,255) 原封不动
            assert.deepEqual([r.pixels[0], r.pixels[1], r.pixels[2], r.pixels[3]], [1, 200, 100, 255]);
            // 第 1 行（y=1）：fillImage 写的是 [1,199,100,128]（raw = 预乘原值，不反预乘、不交换 R/B）
            assert.deepEqual([r.pixels[12], r.pixels[13], r.pixels[14], r.pixels[15]], [1, 199, 100, 128]);
            // padding 剔除：第 0 行有效 12 字节（第 13 字节起是下一行）
            assert.deepEqual([r.pixels[8], r.pixels[9], r.pixels[10], r.pixels[11]], [3, 200, 100, 255]);
            assert.equal(r.premultiplied, true, 'raw 保留纹理预乘原始字节（元数据标注）');
        } finally { restore(); }
    });

    test('stride/对齐：width=100 → bytesPerRow=512、buffer=512×(h−1)+400、padding 不入像素', async () => {
        const { fake, renderer, restore } = setup();
        try {
            const hooks = { fill: fillImage(100, 3, 512, (x, y) => [255, 255, 255, 255]) };
            const { copies } = installReadbackSupport(fake, hooks);
            const r = await renderer.readback_pixels({
                strokes: [drawStroke(HLINE(2))], width: 100, height: 3, format: 'rgba8unorm',
            });
            assert.equal(r.bytesPerRow, 512, '100×4=400 → 上取整到 512');
            assert.equal(r.rowBytes, 400);
            assert.equal(copies[0].destination.buffer.size, 512 * 2 + 400, '3 行：512×2 + 400');
            // 第 0 行有效 400 字节之后是 padding（0xEE），第 1 行必须从 512 起且不含 0xEE
            assert.equal(r.pixels.length, 400 * 3);
            let hasPadding = false;
            for (let i = 0; i < r.pixels.length; i++) if (r.pixels[i] === 0xEE) hasPadding = true;
            assert.equal(hasPadding, false, 'padding 字节不得混入输出');
        } finally { restore(); }
    });

    test('空 strokes：一次性路径 → 全透明零数组（非 null、无几何上传）', async () => {
        const { fake, renderer, restore } = setup();
        try {
            const hooks = { fill: (buf) => new Uint8Array(buf.__readbackData.buffer).fill(0) };
            const { uploads } = installReadbackSupport(fake, hooks);
            const r = await renderer.readback_pixels({ strokes: [], width: 8, height: 8 });
            assert.ok(r, '空笔画列表 = 合法读回（全透明画布）');
            assert.equal(r.pixels.length, 8 * 8 * 4);
            let nonzero = 0;
            for (let i = 0; i < r.pixels.length; i++) if (r.pixels[i] !== 0) nonzero++;
            assert.equal(nonzero, 0, '空画布应全透明');
            assert.equal(uploads.filter(u => u.label.startsWith('wgpu-annotation-draw-')).length, 0, '无几何上传');
        } finally { restore(); }
    });

    test('erase strokes 在透明底上一次一 shoot：erase 几何已提交但 destination-out 无对象可擦（全透明）', async () => {
        const { fake, renderer, restore } = setup();
        try {
            const hooks = { fill: (buf) => new Uint8Array(buf.__readbackData.buffer).fill(0) };
            const { uploads } = installReadbackSupport(fake, hooks);
            const r = await renderer.readback_pixels({ strokes: [eraseStroke(HLINE(2))], width: 16, height: 8 });
            assert.ok(r);
            assert.ok(readGroup(uploads, 'erase').positions, 'erase 几何应提交');
            assert.ok(!readGroup(uploads, 'draw').positions, '无 draw 几何');
            let nonzero = 0;
            for (let i = 0; i < r.pixels.length; i++) if (r.pixels[i] !== 0) nonzero++;
            assert.equal(nonzero, 0, '透明底上 erase 不擦除任何内容（与 Canvas2D 离屏栅格化同语义）');
        } finally { restore(); }
    });

    test('renderOptions 透传：scale/offset 写入 uniform，几何选项控制圆形/斜角', async () => {
        const { fake, renderer, restore } = setup();
        try {
            const hooks = { fill: (buf) => new Uint8Array(buf.__readbackData.buffer).fill(0) };
            const { uploads } = installReadbackSupport(fake, hooks);
            await renderer.readback_pixels({
                strokes: [drawStroke(HLINE(3))], width: 40, height: 24,
                renderOptions: { scale: 2, offsetX: 7, offsetY: 9, lineJoin: 'bevel' },
            });
            const uni = uploads.filter(u => u.label === 'wgpu-annotation-uniform').pop();
            assert.deepEqual(Array.from(uni.data), [40, 24, 1, 2, 7, 9, 0, 0], 'resolution=读回尺寸 + scale/offset 透传');
            const bevel = build_stroke_geometry([drawStroke(HLINE(3))], { lineCap: 'round', lineJoin: 'bevel' }).draw;
            assert.deepEqual(Array.from(readGroup(uploads, 'draw').positions), Array.from(bevel.positions),
                'lineJoin=bevel 显式覆盖默认 round');
        } finally { restore(); }
    });
});

describe('GPU 读回 — 累积纹理路径（活体表面内容）', () => {
    test('render_strokes 后 readback_pixels()（无 strokes）读离屏累积纹理', async () => {
        const { fake, renderer, restore } = setup();
        try {
            let capturedCopy = null;
            const hooks = { fill: (buf, latestCopy) => {
                capturedCopy = latestCopy;
                fillImage(40, 24, 256, (x, y) => [x * 6 & 0xff, y * 10 & 0xff, 128, 255])(buf);
            } };
            const { copies } = installReadbackSupport(fake, hooks);
            const strokes = [drawStroke(HLINE(2))];
            assert.equal(await renderer.render_strokes(strokes), true);

            const r = await renderer.readback_pixels();
            assert.ok(r, '累积读回应成功');
            assert.equal(copies.length, 1);
            // 源 = 离屏累积纹理（label 固定），尺寸 = 画布物理尺寸
            assert.equal(copies[0].source.texture.label, 'wgpu-annotation-offscreen');
            assert.equal(copies[0].source.texture.format, 'bgra8unorm', '累积纹理格式 = 画布格式（管线同格式）');
            assert.deepEqual(copies[0].copySize, [40, 24, 1]);
            assert.equal(r.width, 40);
            assert.equal(r.height, 24);
            assert.equal(r.format, 'bgra8unorm');
            // 归一化（BGRA→RGBA）：纹理字节 (B,G,R,A)=(0,0,128,255) → 输出 (R,G,B,A)=(128,0,0,255)
            assert.deepEqual([r.pixels[0], r.pixels[1], r.pixels[2], r.pixels[3]], [128, 0, 0, 255]);
            // 二次读回一致（map/unmap/destroy 循环无泄漏、无状态错乱）
            const r2 = await renderer.readback_pixels();
            assert.ok(r2);
            assert.deepEqual(Array.from(r2.pixels), Array.from(r.pixels));
            assert.equal(copies.length, 2);
        } finally { restore(); }
    });

    test('累积纹理 usage 含 COPY_SRC（真机读回前置条件）且格式与 draw/erase 管线目标一致', async () => {
        const { fake, renderer, restore } = setup();
        try {
            installReadbackSupport(fake, { fill: () => {} });
            await renderer.render_strokes([drawStroke(HLINE(2))]);
            const off = fake.device.textures.filter(t => t.label === 'wgpu-annotation-offscreen').at(-1);
            // GPUTextureUsage: COPY_SRC=0x01 TEXTURE_BINDING=0x04 RENDER_ATTACHMENT=0x10
            assert.ok(off.usage & 0x10, 'RENDER_ATTACHMENT');
            assert.ok(off.usage & 0x04, 'TEXTURE_BINDING');
            assert.ok(off.usage & 0x01, 'COPY_SRC');
            assert.equal(off.format, 'bgra8unorm', '与 createRenderPipeline fragment target 同格式');
            const pipelineFormats = fake.log
                .filter(e => e[0] === 'createRenderPipeline')
                .length;
            assert.ok(pipelineFormats >= 3, 'draw/erase/composite 三条管线');
        } finally { restore(); }
    });
});

describe('GPU 读回 — 异步失败与生命周期', () => {
    test('mapAsync 拒绝 → 返回 null（不抛错、buffer 已销毁）', async () => {
        const { fake, renderer, restore } = setup();
        try {
            const hooks = { fail: true };
            const { copies } = installReadbackSupport(fake, hooks);
            const r = await renderer.readback_pixels({ strokes: [drawStroke(HLINE(2))], width: 8, height: 8 });
            assert.equal(r, null, 'mapAsync 失败 → null（调用方回落 Canvas2D 导出）');
            assert.equal(copies.length, 1, 'copy 已提交后才 map');
            // 读回 buffer 已销毁（finally 清理，无泄漏）
            const destroyed = fake.log.filter(e => e[0] === 'destroyBuffer'
                && e[1] === 'wgpu-annotation-readback-oneshot');
            assert.ok(destroyed.length >= 1, '读回 buffer 应被销毁');
        } finally { restore(); }
    });

    test('destroy 后读回 → null', async () => {
        const { fake, renderer, restore } = setup();
        try {
            installReadbackSupport(fake, { fill: () => {} });
            renderer.destroy();
            assert.equal(await renderer.readback_pixels({ strokes: [drawStroke(HLINE(2))], width: 8, height: 8 }), null);
            assert.equal(await renderer.readback_pixels(), null);
            assert.equal(await renderer.readback_png({ strokes: [] }), null);
        } finally { restore(); }
    });

    test('navigator.gpu 不可用：读回方法存在于占位对象且恒 null', async () => {
        installNavigator(); // 无 gpu 的桩
        const canvas = createFakeAnnotationCanvas('webgpu', []);
        const renderer = create_wgpu_renderer(canvas);
        assert.equal(renderer.available, false);
        assert.equal(typeof renderer.readback_pixels, 'function');
        assert.equal(typeof renderer.readback_png, 'function');
        assert.equal(await renderer.readback_pixels({ strokes: [drawStroke(HLINE(2))] }), null);
        assert.equal(await renderer.readback_png({ strokes: [drawStroke(HLINE(2))] }), null);
    });

    test('format 缺省 = 画布格式（fake 首选 bgra8unorm）；非法 format 回落默认', async () => {
        const { fake, renderer, restore } = setup();
        try {
            const hooks = { fill: (buf) => new Uint8Array(buf.__readbackData.buffer).fill(0) };
            installReadbackSupport(fake, hooks);
            const r1 = await renderer.readback_pixels({ strokes: [drawStroke(HLINE(2))], width: 8, height: 8 });
            assert.equal(r1.format, 'bgra8unorm', '缺省取画布首选格式');
            const r2 = await renderer.readback_pixels({ strokes: [drawStroke(HLINE(2))], width: 8, height: 8, format: 'rgb10a2unorm' });
            assert.equal(r2.format, 'bgra8unorm', '不支持的 format 静默回落默认');
        } finally { restore(); }
    });
});

describe('GPU 读回 — PNG data URL', () => {
    test('readback_png：data URL 前缀 + base64 可解码 + PNG 结构（签名/IHDR/IDAT 解码往返）', async () => {
        const { fake, renderer, restore } = setup();
        try {
            // 2×2 逻辑像素（预乘源）→ 归一化后编码进 PNG
            const logical = [
                [10, 20, 30, 255], [200, 100, 50, 128],
                [0, 0, 0, 0], [255, 255, 255, 255],
            ];
            const hooks = { fill: fillImage(2, 2, 256, (x, y) => logical[y * 2 + x]) };
            installReadbackSupport(fake, hooks);
            const url = await renderer.readback_png({ strokes: [drawStroke(HLINE(2))], width: 2, height: 2 });
            assert.equal(typeof url, 'string');
            assert.ok(url.startsWith('data:image/png;base64,'), 'data URL 前缀');
            const bytes = new Uint8Array(Buffer.from(url.slice(url.indexOf(',') + 1), 'base64'));
            // 签名
            assert.deepEqual(Array.from(bytes.subarray(0, 8)), [137, 80, 78, 71, 13, 10, 26, 10]);
            // IHDR：2×2、8bit、colorType 6
            assert.equal(bytes[12], 0x49); // 'I'
            const be32 = (o) => (bytes[o] << 24) | (bytes[o + 1] << 16) | (bytes[o + 2] << 8) | bytes[o + 3];
            assert.equal(be32(16), 2, 'IHDR width');
            assert.equal(be32(20), 2, 'IHDR height');
            assert.equal(bytes[24], 8, 'bit depth');
            assert.equal(bytes[25], 6, 'color type RGBA');
            assert.equal(bytes[26], 0, 'compression deflate');
            assert.equal(bytes[27], 0, 'filter method');
            assert.equal(bytes[28], 0, 'interlace none');
            // CRC32 校验（type+data）
            const crc32 = (buf) => {
                const table = [];
                for (let n = 0; n < 256; n++) {
                    let c = n;
                    for (let k = 0; k < 8; k++) c = (c & 1) ? (0xedb88320 ^ (c >>> 1)) : (c >>> 1);
                    table[n] = c >>> 0;
                }
                let c = 0xffffffff;
                for (let i = 0; i < buf.length; i++) c = table[(c ^ buf[i]) & 0xff] ^ (c >>> 8);
                return (c ^ 0xffffffff) >>> 0;
            };
            const ihdrLen = be32(8);
            assert.equal(ihdrLen, 13);
            assert.equal(be32(8 + 4 + 4 + ihdrLen), crc32(bytes.subarray(12, 12 + 4 + ihdrLen)), 'IHDR CRC');
            // IDAT：zlib 解压（固定 Huffman RLE 或 stored 兜底）→ 扫描行（filter 0 + RGBA）
            let p = 8 + 8 + 4 + ihdrLen + 4; // 跳过 IHDR 块
            assert.equal(bytes[p], 0x49); // 'I'（IDAT）
            const idatLen = be32(p - 4);
            assert.equal(bytes[p + 1], 0x44); // 'D'
            const zlib = bytes.subarray(p + 4, p + 4 + idatLen);
            assert.equal(zlib[0], 0x78, 'zlib CMF');
            assert.equal(zlib[1], 0x01, 'zlib FLG');
            const raw = inflateSync(zlib);
            // 扫描行还原
            const rowLen = 2 * 4 + 1;
            assert.equal(raw.length, rowLen * 2, '2 行 × (1 filter + 8B)');
            const pixels = await renderer.readback_pixels({
                strokes: [drawStroke(HLINE(2))], width: 2, height: 2,
            });
            for (let y = 0; y < 2; y++) {
                assert.equal(raw[y * rowLen], 0, `第 ${y} 行 filter = None`);
                for (let i = 0; i < 8; i++) {
                    assert.equal(raw[y * rowLen + 1 + i], pixels.pixels[y * 8 + i], `行 ${y} 像素字节 ${i}`);
                }
            }
        } finally { restore(); }
    });

    test('PNG 反预乘语义：a<255 的像素在 IDAT 中为直通值（非预乘）', async () => {
        const { fake, renderer, restore } = setup();
        try {
            // 预乘源 (100,50,25,128) → 直通 ≈ (199,100,50)；指定 rgba8unorm 使字节序直观
            const hooks = { fill: fillImage(1, 1, 256, () => [100, 50, 25, 128]) };
            installReadbackSupport(fake, hooks);
            const url = await renderer.readback_png({
                strokes: [drawStroke(HLINE(2))], width: 1, height: 1, format: 'rgba8unorm',
            });
            const bytes = new Uint8Array(Buffer.from(url.slice(url.indexOf(',') + 1), 'base64'));
            // IDAT：zlib 解压后为 1 行（filter 0 + 直通 RGBA）
            const be32 = (o) => (bytes[o] << 24) | (bytes[o + 1] << 16) | (bytes[o + 2] << 8) | bytes[o + 3];
            const idatLen = be32(8 + 25);
            const raw = inflateSync(bytes.subarray(8 + 25 + 8, 8 + 25 + 8 + idatLen));
            assert.equal(raw[0], 0, 'filter = None');
            const off = 1;
            assert.deepEqual([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]],
                [Math.min(255, Math.round(100 * 255 / 128)), Math.min(255, Math.round(50 * 255 / 128)),
                Math.min(255, Math.round(25 * 255 / 128)), 128],
                'PNG 数据为直通 RGBA（与 Canvas2D toDataURL 一致）');
        } finally { restore(); }
    });

    test('大图多 stored block：raw > 65535B 时正确分块（块头/BFINAL/NLEN）且往返一致', async () => {
        const { fake, renderer, restore } = setup();
        try {
            const W = 200, H = 90; // raw = (800+1)×90 = 72090 > 65535 → 2 个 stored block
            const hooks = { fill: fillImage(W, H, 1024, (x, y) => [x * 3 & 0xff, y * 5 & 0xff, (x ^ y) & 0xff, 255]) };
            installReadbackSupport(fake, hooks);
            const pixels = await renderer.readback_pixels({
                strokes: [drawStroke(HLINE(2))], width: W, height: H,
            });
            const url = await renderer.readback_png({ strokes: [drawStroke(HLINE(2))], width: W, height: H });
            const bytes = new Uint8Array(Buffer.from(url.slice(url.indexOf(',') + 1), 'base64'));
            assert.equal(bytes[12], 0x49);
            const be32 = (o) => (bytes[o] << 24) | (bytes[o + 1] << 16) | (bytes[o + 2] << 8) | bytes[o + 3];
            assert.equal(be32(16), W);
            assert.equal(be32(20), H);
            assert.ok(bytes.length > 72000, 'stored PNG ≈ 原始大小（未压缩，语义文档化）');
            // IDAT：定位并逐个解出 stored block（含多块边界）
            let p = 8 + 25 + 4; // 跳过签名 + IHDR 块 + IDAT 长度字段 → type 'IDAT'
            assert.equal(bytes[p], 0x49);
            const idatLen = be32(p - 4);
            assert.equal(be32(p) & 0xffffffff, 0x49444154, "'IDAT'");
            const zlib = bytes.subarray(p + 4, p + 4 + idatLen);
            assert.equal(zlib[0], 0x78);
            assert.equal(zlib[1], 0x01);
            let q = 2;
            const raw = [];
            let blockCount = 0;
            for (;;) {
                const header = zlib[q++];
                const len = zlib[q] | (zlib[q + 1] << 8); q += 2;
                const nlen = zlib[q] | (zlib[q + 1] << 8); q += 2;
                assert.equal(nlen, (~len) & 0xffff, `块 ${blockCount} NLEN = ~LEN`);
                assert.ok(len <= 65535, `块 ${blockCount} LEN ≤ 65535（stored block 上限）`);
                for (let i = 0; i < len; i++) raw.push(zlib[q + i]);
                q += len;
                blockCount++;
                if (header & 1) { assert.equal(blockCount, 2, '72090B raw → 2 块（BFINAL 收尾）'); break; }
                assert.equal(header, 0, '非末块 BFINAL=0');
            }
            assert.equal(raw.length, (W * 4 + 1) * H, 'raw = 每行 filter + RGBA');
            // 逐行与 readback_pixels 对比（filter 0 + 直通 RGBA）
            const rowLen = W * 4 + 1;
            let mismatches = 0;
            for (let y = 0; y < H; y++) {
                if (raw[y * rowLen] !== 0) mismatches++;
                for (let i = 0; i < W * 4; i++) {
                    if (raw[y * rowLen + 1 + i] !== pixels.pixels[y * W * 4 + i]) mismatches++;
                }
            }
            assert.equal(mismatches, 0, 'PNG 数据与读回像素逐字节一致');
        } finally { restore(); }
    });

    test('透明大图 PNG 真实压缩：IDAT 远小于 raw，且 inflateSync 往返逐字节一致', async () => {
        const W = 512, H = 512;
        const rawLen = (W * 4 + 1) * H;
        const { fake, renderer, restore } = setup();
        try {
            // 全透明（批注读回的典型形态）
            const hooksTransparent = { fill: fillImage(W, H, 2048, () => [0, 0, 0, 0]) };
            installReadbackSupport(fake, hooksTransparent);
            const url = await renderer.readback_png({ strokes: [drawStroke(HLINE(2))], width: W, height: H });
            const bytes = new Uint8Array(Buffer.from(url.slice(url.indexOf(',') + 1), 'base64'));
            const be32 = (o) => (bytes[o] << 24) | (bytes[o + 1] << 16) | (bytes[o + 2] << 8) | bytes[o + 3];
            const idatLen = be32(8 + 25);
            const raw = inflateSync(bytes.subarray(8 + 25 + 8, 8 + 25 + 8 + idatLen));
            assert.equal(raw.length, rawLen, '解压后扫描行长度一致');
            assert.ok(idatLen < rawLen / 50, `透明大图 IDAT 应压缩 50× 以上（${idatLen} vs ${rawLen}）`);
            let bad = 0;
            for (let y = 0; y < H; y++) {
                const rowOff = y * (W * 4 + 1);
                if (raw[rowOff] !== 0) bad++;
                for (let i = 1; i < W * 4 + 1; i++) if (raw[rowOff + i] !== 0) bad++;
            }
            assert.equal(bad, 0, '解压像素全透明');
        } finally { restore(); }
    });
});