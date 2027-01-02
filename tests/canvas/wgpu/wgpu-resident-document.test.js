/**
 * canvas/wgpu — 驻留式文档管线（resident document pipeline）
 *
 * 锁定 1:1 移植自 Viewstage-Rust 的三组不变量：
 *  1) 增量上传（stroke-incremental-upload）：纯追加只镶嵌/上传新增笔画；缓冲驻留
 *     不重建；快照未变时零提交；
 *  2) 快照 LCP（cull.rs）：纯截断只收缩水位；中段改写整表重建；
 *  3) 绘制期剔除（cull_visible）：画布外笔画不产生绘制区间；相邻可见区间合并；
 *     draw/erase 交错顺序由区间类型切换保持。
 *
 * 全部基于 fake GPU（提交形状可断言），不依赖真机。
 */
import { test, describe } from 'node:test';
import assert from 'node:assert/strict';
import { installBrowserEnv, installNavigator } from '../../helpers/env.js';
import { createFakeAnnotationCanvas, createFakeGpu } from '../../helpers/fake-gpu.js';
import { create_wgpu_renderer } from '../../../src/modules/canvas/wgpu/wgpu-renderer.js';
import { probe_reset, probe_set_enabled, probe_snapshot } from '../../../src/modules/canvas/wgpu/wgpu-perf-probe.js';

installBrowserEnv(); // window = globalThis

// ---- fixture ----

/** 水平笔画（n 段，链式 from/to） */
const line = (n, x0 = 0, y0 = 0, step = 4, extra = {}) => ({
    type: 'draw', color: '#3498db', lineWidth: 6,
    points: Array.from({ length: n }, (_, i) => ({
        fromX: x0 + i * step, fromY: y0, toX: x0 + (i + 1) * step, toY: y0,
    })),
    ...extra,
});

const erase = (n, x0 = 0, y0 = 20, step = 4) => ({
    type: 'erase', eraserSize: 20,
    points: Array.from({ length: n }, (_, i) => ({
        fromX: x0 + i * step, fromY: y0, toX: x0 + (i + 1) * step, toY: y0,
    })),
});

/** fake GPU + navigator + canvas */
function setup() {
    const fake = createFakeGpu();
    installNavigator({ gpu: fake.gpu, devicePixelRatio: 1 });
    const canvas = createFakeAnnotationCanvas('webgpu');
    const renderer = create_wgpu_renderer(canvas);
    renderer.resize(200, 100, 1);
    return { fake, canvas, renderer };
}

/** 捕获合成 uv uniform 的写入值（vec4） */
function captureCompositeUv(fake) {
    const writes = [];
    const q = fake.device.queue;
    const orig = q.writeBuffer.bind(q);
    q.writeBuffer = (buffer, offset, data) => {
        if (buffer.label === 'wgpu-annotation-composite-uv') writes.push(Array.from(data));
        return orig(buffer, offset, data);
    };
    return writes;
}

/** 捕获驻留缓冲的 queue.writeBuffer 调用（label + 字节数；忽略 uniform） */
function captureWrites(fake) {
    const writes = [];
    const q = fake.device.queue;
    const orig = q.writeBuffer.bind(q);
    q.writeBuffer = (buffer, offset, data) => {
        if (String(buffer.label || '').includes('resident')) {
            writes.push({ label: buffer.label, offset, bytes: data ? data.byteLength : 0 });
        }
        return orig(buffer, offset, data);
    };
    return writes;
}

/** fake 提交的 pass 记录（encoder.finish 暴露 __fakeCommands） */
function capturePasses(fake) {
    const records = [];
    const orig = fake.device.createCommandEncoder.bind(fake.device);
    fake.device.createCommandEncoder = (desc) => {
        const enc = orig(desc);
        const fin = enc.finish.bind(enc);
        enc.finish = () => {
            const cmds = fin();
            if (cmds && Array.isArray(cmds.__fakeCommands)) records.push(...cmds.__fakeCommands);
            return cmds;
        };
        return enc;
    };
    return records;
}

/** fake 日志中某类事件的次数（可选按 label 过滤，例如 createTexture 的纹理名） */
function countLog(fake, kind, label) {
    return fake.log.filter((e) => e[0] === kind && (label === undefined || e[1] === label)).length;
}

/** 离屏纹理的当前实例（按 label 过滤） */
function offscreenTextures(fake) {
    return fake.device.textures.filter((t) => t.label === 'wgpu-annotation-offscreen');
}

/** fake 读回增强：copyTextureToBuffer + MAP_READ buffer 的 map 三件套 */
function installReadbackSupport(fake) {
    const originalCreateBuffer = fake.device.createBuffer.bind(fake.device);
    fake.device.createBuffer = (desc) => {
        const buf = originalCreateBuffer(desc);
        if (desc.usage & 1) { // GPUBufferUsage.MAP_READ
            buf.__readbackData = new Uint8Array(desc.size);
            buf.mapAsync = async () => {};
            buf.getMappedRange = () => buf.__readbackData.buffer;
            buf.unmap = () => { buf.__readbackData = null; };
        }
        return buf;
    };
    const originalEncoder = fake.device.createCommandEncoder.bind(fake.device);
    fake.device.createCommandEncoder = (desc) => {
        const enc = originalEncoder(desc);
        enc.copyTextureToBuffer = () => {};
        return enc;
    };
}

const view = { canvasX: 0, canvasY: 0, scale: 1 };

describe('驻留式文档管线 — 增量上传与快照 LCP', () => {
    test('首次渲染：clear + 全量上传 + 合成；再次相同快照：零提交（幂等）', async () => {
        const { fake, renderer } = setup();
        const passes = capturePasses(fake);
        const writes = captureWrites(fake);
        const list = [line(10), line(10, 0, 10)];

        assert.equal(await renderer.render_document(list, view), true);
        assert.equal(passes.length, 2, '累积 + 合成两个 pass');
        assert.equal(passes[0].loadOp, 'clear', '首帧清空');
        assert.equal(writes.length, 6, '5 个顶点属性 + 索引各一次');
        const firstBytes = writes.reduce((a, w) => a + w.bytes, 0);
        assert.ok(firstBytes > 0);
        assert.equal(renderer.document_stats().lastDelta, 'append');

        // 同一份笔画表再渲染：零提交、零上传
        const submitsBefore = fake.log.filter((e) => e[0] === 'submit').length;
        writes.length = 0;
        assert.equal(await renderer.render_document(list, view), true);
        assert.equal(fake.log.filter((e) => e[0] === 'submit').length, submitsBefore, '快照未变不得提交');
        assert.equal(writes.length, 0, '快照未变不得上传');
        assert.equal(renderer.document_stats().lastDelta, 'none');
    });

    test('纯追加：保留离屏（load）、只上传新增笔画、不重建缓冲', async () => {
        const { fake, renderer } = setup();
        const passes = capturePasses(fake);
        const writes = captureWrites(fake);
        const a = line(10), b = line(4, 0, 10);
        await renderer.render_document([a], view);
        const buffersAfterFirst = fake.device.buffers.length;
        const bytesAfterFirst = writes.reduce((s, w) => s + w.bytes, 0);
        passes.length = 0;
        writes.length = 0;

        await renderer.render_document([a, b], view);
        assert.equal(passes[0].loadOp, 'load', '追加帧必须保留既有像素（不得重画整段历史）');
        assert.equal(fake.device.buffers.length, buffersAfterFirst, '容量足够时不得新建 buffer');
        const appendBytes = writes.reduce((s, w) => s + w.bytes, 0);
        assert.ok(appendBytes > 0 && appendBytes < bytesAfterFirst,
            `追加只应上传新笔画（${appendBytes}B < 首帧 ${bytesAfterFirst}B）`);
        assert.equal(renderer.document_stats().lastUploadBytes, appendBytes);
        assert.equal(renderer.document_stats().lastDelta, 'append');
    });

    test('纯追加只绘制新增区段：indexStart 指向新笔起点，不重画历史', async () => {
        const { fake, renderer } = setup();
        const passes = capturePasses(fake);
        const a = line(10), b = line(10, 0, 10);
        await renderer.render_document([a], view);
        const firstDraws = passes[0].draws.filter((d) => d.type === 'drawIndexed');
        assert.equal(firstDraws.length, 1);
        const aIndices = firstDraws[0].count;
        passes.length = 0;

        await renderer.render_document([a, b], view);
        const draws = passes[0].draws.filter((d) => d.type === 'drawIndexed');
        assert.equal(draws.length, 1, '追加帧只画新笔（历史已在离屏纹理里）');
        assert.equal(draws[0].firstIndex, aIndices, '新笔索引紧接历史之后');
        assert.ok(draws[0].count > 0);
    });

    test('纯截断（undo）：清空重绘剩余笔画、不重传已驻留数据', async () => {
        const { fake, renderer } = setup();
        const passes = capturePasses(fake);
        const writes = captureWrites(fake);
        const a = line(10), b = line(10, 0, 10);
        await renderer.render_document([a, b], view);
        passes.length = 0;
        writes.length = 0;

        await renderer.render_document([a], view);
        assert.equal(passes[0].loadOp, 'clear', '已绘像素无法撤销 → 必须清空重绘');
        assert.equal(writes.length, 0, '截断不产生新上传');
        const draws = passes[0].draws.filter((d) => d.type === 'drawIndexed');
        assert.ok(draws.length >= 1);
        assert.equal(renderer.document_stats().sections, 1);
    });

    test('中段改写：整表重建（clear + 全量重传）', async () => {
        const { fake, renderer } = setup();
        const passes = capturePasses(fake);
        const writes = captureWrites(fake);
        const a = line(10), b = line(10, 0, 10), c = line(10, 0, 30);
        await renderer.render_document([a, b], view);
        passes.length = 0;
        writes.length = 0;

        await renderer.render_document([a, c], view);   // 第 2 笔被替换
        assert.equal(passes[0].loadOp, 'clear');
        assert.equal(writes.length, 6, '整表重传 = 5 属性 + 索引各一次');
        assert.ok(writes.reduce((s, w) => s + w.bytes, 0) > 0);
        assert.equal(renderer.document_stats().lastDelta, 'rebuild');
    });

    test('尾笔原地改写：只重镶嵌/上传尾笔，前缀复用（仍清空重绘）', async () => {
        const { fake, renderer } = setup();
        const passes = capturePasses(fake);
        const writes = captureWrites(fake);
        const a = line(10), tail = line(6, 0, 10);
        await renderer.render_document([a, tail], view);
        passes.length = 0;
        writes.length = 0;

        tail.points = line(8, 0, 10).points;   // 同一对象、点列增长
        await renderer.render_document([a, tail], view);
        assert.equal(passes[0].loadOp, 'clear', '旧尾像素无法撤销 → 必须清空重绘');
        const tailBytes = writes.reduce((s, w) => s + w.bytes, 0);
        assert.ok(tailBytes > 0);
        assert.equal(renderer.document_stats().lastDelta, 'rebuild');

        // 对照：同样两份内容一次性全量渲染的上传字节（远大于尾笔增量）
        const { fake: fake2, renderer: renderer2 } = setup();
        const writes2 = captureWrites(fake2);
        await renderer2.render_document([a, tail], view);
        const fullBytes = writes2.reduce((s, w) => s + w.bytes, 0);
        assert.ok(tailBytes < fullBytes, `尾笔增量 ${tailBytes}B 应小于全量 ${fullBytes}B`);
    });

    test('尾部包含（预览稳态，O1）：丢弃预览段尾 + 重镶嵌 committed 笔，前缀全部复用', async () => {
        const { fake, renderer } = setup();
        const passes = capturePasses(fake);
        const writes = captureWrites(fake);
        // 预览稳态快照形状：长前缀 a + 首笔期间的预览段 b1..b3（每段独立入快照）。
        // b1..b3 在 x 方向首尾相接（4 段×4px = 16px/段），B 是它们的 committed
        // 完整笔（12 段×4px = 同一 48px 跨度、链式点）——与生产 committedStroke 同构。
        const a = line(100);
        const b1 = line(4, 0, 10), b2 = line(4, 16, 10), b3 = line(4, 32, 10);
        const B = line(12, 0, 10);
        await renderer.render_document([a, b1, b2, b3], view);
        // 第 1 笔 end → reset_surface 保留驻留快照与上传水位（只作废离屏像素）
        renderer.reset_surface();
        passes.length = 0;
        writes.length = 0;

        // 第 2 笔首次提交：表 = a + committed 完整笔 B（LCP 停在 a 之后 →
        // lcp === next.length-1 命中 O1 分支：truncate 丢弃预览段尾 + 只镶嵌 B）
        assert.equal(await renderer.render_document([a, B], view), true);
        assert.equal(renderer.document_stats().lastDelta, 'rebuild', '尾部包含走 suffix rebuild 分支');
        assert.equal(passes[0].loadOp, 'clear', '旧尾像素无法撤销 → 必须清空重绘');
        const st = renderer.document_stats();
        assert.equal(st.strokes, 2, '终态快照 = a + B（预览段尾被丢弃）');
        assert.equal(st.sections, 2);

        // 上传 = 仅新尾笔 B（前缀 a 的水位复用）：远小于全量重传对照
        const tailBytes = writes.reduce((s, w) => s + w.bytes, 0);
        assert.ok(tailBytes > 0);
        const { fake: fake2, renderer: renderer2 } = setup();
        const writes2 = captureWrites(fake2);
        await renderer2.render_document([a, B], view);
        const fullBytes = writes2.reduce((s, w) => s + w.bytes, 0);
        assert.ok(tailBytes < fullBytes / 5,
            `O1 只传尾笔（${tailBytes}B « 全量 ${fullBytes}B）`);

        // drawIndexed 覆盖全部区段：清空后 a + B 两区段连续 → 合并 1 区间、
        // 索引数 = 驻留总索引数（前缀几何未重镶嵌但被完整重绘）
        const draws = passes[0].draws.filter((d) => d.type === 'drawIndexed');
        assert.equal(st.ranges, 1, '两区段同类型连续 → 合并 1 区间');
        assert.equal(draws.length, 1);
        assert.equal(draws[0].count, st.indices, 'clear 后重绘覆盖全部区段索引');

        // 反向断言：真「中段改写」（lcp <= next.length-2）不命中 O1 分支，
        // 仍走整表重建（前缀被重新镶嵌 → 上传全量）
        const { fake: fake3, renderer: renderer3 } = setup();
        const writes3 = captureWrites(fake3);
        const mid = line(6, 0, 50);
        await renderer3.render_document([a, mid, b3], view);
        writes3.length = 0;
        await renderer3.render_document([a, line(6, 0, 50), b3], view);   // 中段被替换（新对象）
        const midBytes = writes3.reduce((s, w) => s + w.bytes, 0);
        const { fake: fake4, renderer: renderer4 } = setup();
        const writes4 = captureWrites(fake4);
        await renderer4.render_document([a, line(6, 0, 50), b3], view);
        const midFull = writes4.reduce((s, w) => s + w.bytes, 0);
        assert.equal(midBytes, midFull, '真中段改写仍整表重建（全量重传，O1 不适用）');
    });

    test('O1 分支容量保障：截断后新尾笔大于剩余容量 → 先扩容再写入（不 RangeError）', async () => {
        const { fake, renderer } = setup();
        // 预览稳态快照形状：小前缀 a + 三条小预览段（容量停在 MIN 基线 1024 顶点）
        const a = line(4, 0, 0);
        const b1 = line(4, 16, 0), b2 = line(4, 32, 0), b3 = line(4, 48, 0);
        await renderer.render_document([a, b1, b2, b3], view);
        // O1 尾部包含：committed 大尾笔（几何远超剩余容量）。修复前该分支
        // truncate 后不做 _ensure_resident_cpu 直接写驻留缓冲 →
        // RangeError: offset is out of bounds（真机 erase 提交路径已触发）。
        const B = line(1200, 0, 0);
        assert.equal(await renderer.render_document([a, B], view), true);
        assert.equal(renderer.document_stats().lastDelta, 'rebuild', '尾部包含走 suffix rebuild 分支');
        assert.equal(renderer.document_stats().strokes, 2, '终态快照 = a + B');
        assert.equal(renderer.document_stats().sections, 2);
    });

    test('forceFull：快照不变也清空重绘全部可见区段，且不重新镶嵌/上传', async () => {
        const { fake, renderer } = setup();
        const passes = capturePasses(fake);
        const writes = captureWrites(fake);
        const list = [line(10), line(10, 0, 10)];
        await renderer.render_document(list, view);
        passes.length = 0;
        writes.length = 0;

        assert.equal(await renderer.render_document(list, { ...view, forceFull: true }), true);
        assert.equal(writes.length, 0, '驻留表未变：不得重新镶嵌/上传');
        assert.equal(passes[0].loadOp, 'clear', 'forceFull 仍需清空后重绘（目标内容不可复用）');
        const draws = passes[0].draws.filter((d) => d.type === 'drawIndexed');
        assert.ok(draws.length >= 1, '全部可见区段重画');
        assert.equal(renderer.document_stats().lastDelta, 'none');
    });

    test('原地改写被签名发现：同对象 points 变长 → 整表重建', async () => {
        const { fake, renderer } = setup();
        const passes = capturePasses(fake);
        const a = line(10);
        await renderer.render_document([a], view);
        passes.length = 0;
        a.points = line(12).points;   // 原地改写
        await renderer.render_document([a], view);
        assert.equal(passes[0].loadOp, 'clear', '签名不一致必须重建');
    });
});

describe('呈现子矩形（present rect）', () => {
    test('交换链收缩到子矩形、uv 窗口按表面尺寸归一化；离屏表面尺寸不变', async () => {
        const { fake, canvas, renderer } = setup();
        const uvWrites = captureCompositeUv(fake);
        await renderer.render_document([line(10)], view);

        const applied = renderer.set_present_rect({ x: 50, y: 20, w: 100, h: 40 });
        assert.deepEqual(applied, { x: 50, y: 20, w: 100, h: 40 });
        assert.equal(canvas.width, 100, '交换链 = 子矩形宽');
        assert.equal(canvas.height, 40);

        // 呈现时写入 uv 窗口：offset = rect/origin，scale = rect/surface
        await renderer.render_document([line(10), line(4, 0, 10)], view);
        const uv = uvWrites[uvWrites.length - 1];
        const expected = [50 / 200, 20 / 100, 100 / 200, 40 / 100];
        for (let i = 0; i < 4; i++) assert.ok(Math.abs(uv[i] - expected[i]) < 1e-6, `uv[${i}]`);

        // 离屏表面仍为整幅：纹理尺寸不随呈现子矩形变化（只影响交换链与合成面积）
        const offscreens = fake.device.textures.filter((t) => t.label === 'wgpu-annotation-offscreen');
        assert.equal(offscreens.length, 1);
        assert.deepEqual(Array.from(offscreens[0].size), [200, 100]);
    });

    test('set_present_rect(null) 恢复正常整屏：画布回到表面尺寸、uv 回到 (0,0,1,1)', async () => {
        const { fake, canvas, renderer } = setup();
        const uvWrites = captureCompositeUv(fake);
        await renderer.render_document([line(10)], view);
        renderer.set_present_rect({ x: 10, y: 10, w: 50, h: 50 });
        assert.equal(canvas.width, 50);
        renderer.set_present_rect(null);
        assert.equal(canvas.width, 200, '恢复整屏');
        assert.equal(canvas.height, 100);
        await renderer.render_document([line(10), line(4, 0, 10)], view);
        const uv = uvWrites[uvWrites.length - 1];
        assert.deepEqual(uv, [0, 0, 1, 1]);
    });

    test('首帧即写 uv 窗口：composite uniform 由本次渲染创建时也不得跳过', async () => {
        const { fake, renderer } = setup();
        const uvWrites = captureCompositeUv(fake);
        // 先设呈现子矩形，再首次渲染：compositeUniform 此时尚不存在
        renderer.set_present_rect({ x: 50, y: 20, w: 100, h: 40 });
        await renderer.render_document([line(10)], view);
        assert.equal(uvWrites.length, 1, '首帧必须写入 uv（旧顺序会静默跳过 → 全零采样）');
        const expected = [50 / 200, 20 / 100, 100 / 200, 40 / 100];
        for (let i = 0; i < 4; i++) assert.ok(Math.abs(uvWrites[0][i] - expected[i]) < 1e-6, `uv[${i}]`);
    });

    test('子矩形越界自动夹取；整屏矩形归一化为 null', async () => {
        const { canvas, renderer } = setup();
        const applied = renderer.set_present_rect({ x: 150, y: 80, w: 500, h: 500 });
        assert.deepEqual(applied, { x: 150, y: 80, w: 50, h: 20 });
        assert.equal(canvas.width, 50);
        assert.equal(canvas.height, 20);
        assert.equal(renderer.set_present_rect({ x: 0, y: 0, w: 200, h: 100 }), null, '整屏 = null（旧行为）');
    });

    test('present_surface 只合成已驻留纹理，不重复累积笔画', async () => {
        const { fake, renderer } = setup();
        await renderer.render_document([line(10)], view);
        const passCount = countLog(fake, 'beginRenderPass');
        renderer.set_present_rect({ x: 40, y: 20, w: 80, h: 40 });
        assert.equal(await renderer.present_surface(), true);
        assert.equal(countLog(fake, 'beginRenderPass'), passCount + 1);
        assert.deepEqual(renderer.last_frame, {
            drawCalls: 0, eraseCalls: 0, compositeCalls: 1, triangles: 0, vertices: 0,
        });
    });
});

describe('跨渲染器笔画几何缓存', () => {
    test('同一笔画跨瓦片复用几何，选项变化时重新构建', async () => {
        probe_set_enabled(true);
        probe_reset();
        try {
            const stroke = line(12);
            const first = setup();
            const second = setup();
            await first.renderer.render_document([stroke], view);
            await second.renderer.render_document([stroke], view);
            let counts = probe_snapshot().counts;
            assert.equal(counts.geometry_cache_hits.total, 1);

            stroke.color = '#12ab34';
            const third = setup();
            await third.renderer.render_document([stroke], view);
            const fourth = setup();
            await fourth.renderer.render_document([stroke], view);
            const fifth = setup();
            await fifth.renderer.render_document([stroke], { ...view, penWidth: 42 });
            counts = probe_snapshot().counts;
            assert.equal(counts.geometry_cache_hits.total, 2);
            assert.equal(counts.geometry_cache_misses.total, 3,
                '笔画颜色及几何选项改变后缓存失效');
            first.renderer.destroy();
            second.renderer.destroy();
            third.renderer.destroy();
            fourth.renderer.destroy();
            fifth.renderer.destroy();
        } finally {
            probe_set_enabled(false);
        }
    });

    test('共享层缓存保护跨瓦片笔画不被单瓦片笔画洪泛淘汰', async () => {
        probe_set_enabled(true);
        probe_reset();
        const zig = (i, n = 12) => {
            const points = [];
            let x = 0;
            const y0 = (i % 5) * 8;
            let y = y0;
            for (let k = 0; k < n; k++) {
                const nx = x + 9;
                const ny = y0 + Math.sin((k + i) * 0.6) * 7;
                points.push({ fromX: x, fromY: y, toX: nx, toY: ny });
                x = nx;
                y = ny;
            }
            return { type: 'draw', color: '#3498db', lineWidth: 4 + (i % 4), points };
        };
        const crossing = zig(3);
        const reusable = new Set([crossing]);
        const renderers = [];
        try {
            const first = setup();
            renderers.push(first.renderer);
            await first.renderer.render_document([crossing], view, { reusableStrokes: reusable });
            assert.equal(probe_snapshot().counts.geometry_cache_misses.total, 1, '跨瓦片笔画首次镶嵌');

            // 240 笔单瓦片笔画合计 >8MB（无复用提示）：不得把共享层条目挤出去
            const second = setup();
            renderers.push(second.renderer);
            const churn = Array.from({ length: 240 }, (_, i) => zig(i));
            await second.renderer.render_document(churn, view);
            assert.equal(probe_snapshot().counts.geometry_cache_misses.total, 241);
            assert.ok(second.renderer.document_stats().geometryCacheBytes <= 8 * 1024 * 1024,
                '两层合计仍受 8MB 上限约束');

            const third = setup();
            renderers.push(third.renderer);
            await third.renderer.render_document([crossing], view, { reusableStrokes: reusable });
            const counts = probe_snapshot().counts;
            assert.equal(counts.geometry_cache_misses.total, 241,
                '共享几何未被单瓦片笔画淘汰（重复请求零重建）');
            assert.equal(counts.geometry_cache_hits.total, 1);
        } finally {
            for (const r of renderers) r.destroy();
            probe_set_enabled(false);
        }
    });
});

describe('驻留式文档管线 — 绘制期剔除与区间合并', () => {
    test('画布外笔画被剔除；可见笔画合并为连续区间', async () => {
        const { fake, renderer } = setup();
        const passes = capturePasses(fake);
        const inside1 = line(10, 0, 0);
        const outside = line(10, 5000, 5000);
        const inside2 = line(10, 0, 10);
        await renderer.render_document([inside1, outside, inside2], view);
        const drawCalls = passes[0].draws.filter((d) => d.type === 'drawIndexed');
        assert.equal(drawCalls.length, 2, '不可见笔画断开合并：两个可见 run → 2 次 draw');
        const st = renderer.document_stats();
        assert.equal(st.culledSections, 1);
        assert.equal(st.visibleSections, 2);
        assert.equal(st.lastUploadBytes > 0, true, '不可见笔画仍驻留（剔除只影响绘制，不影响上传）');
    });

    test('全部在画布外：不产生绘制区间（首帧仍需 clear + 合成）', async () => {
        const { fake, renderer } = setup();
        const passes = capturePasses(fake);
        await renderer.render_document([line(10, 9000, 9000)], view);
        assert.equal(passes.length, 2, '首帧：清空离屏 + 合成');
        assert.equal(passes[0].draws.length, 0, '无可见区间不绘制');
        const st = renderer.document_stats();
        assert.equal(st.visibleSections, 0);
        assert.equal(st.culledSections, 1);
    });

    test('draw/erase 交错：同一 pass 内按区间顺序切换管线', async () => {
        const { fake, renderer } = setup();
        const passes = capturePasses(fake);
        await renderer.render_document([line(10), erase(10), line(10, 0, 30)], view);
        const pipelines = passes[0].pipelines.map((p) => p && p.label);
        assert.deepEqual(pipelines, ['wgpu-annotation-draw', 'wgpu-annotation-erase', 'wgpu-annotation-draw'],
            '交错顺序必须保留（同 pass 内切换）');
        assert.equal(passes.length, 2, '整份历史只有一个累积 pass + 一个合成 pass');
    });

    test('相邻可见同类型笔画合并为一次 draw（不是每笔一次）', async () => {
        const { fake, renderer } = setup();
        const passes = capturePasses(fake);
        const list = Array.from({ length: 20 }, (_, k) => line(6, 0, k * 3));
        await renderer.render_document(list, view);
        const drawCalls = passes[0].draws.filter((d) => d.type === 'drawIndexed');
        assert.equal(drawCalls.length, 1, '20 笔连续可见 → 1 次 draw');
        assert.equal(renderer.document_stats().ranges, 1);
    });

    test('区间数超过上限：退回按类型合并的最小批（只丢剔除收益）', async () => {
        const { fake, renderer } = setup();
        const passes = capturePasses(fake);
        // 80 组「可见 + 不可见」交错 → 剔除后 > MAX_DRAW_RANGES(64)
        const list = [];
        for (let k = 0; k < 80; k++) {
            list.push(line(2, 0, 1));
            list.push(line(2, 9000, 1));
        }
        await renderer.render_document(list, view);
        const st = renderer.document_stats();
        assert.equal(st.ranges, 1, '退化后按类型合并为单区间');
        const drawCalls = passes[0].draws.filter((d) => d.type === 'drawIndexed');
        assert.equal(drawCalls.length, 1);
    });
});

describe('表面复位（reset_surface）— 跨复位复用离屏纹理与合成 bind group', () => {
    test('同尺寸复位：不销毁/不重建纹理与 bind group，再次渲染首帧 clear', async () => {
        const { fake, renderer } = setup();
        const passes = capturePasses(fake);
        await renderer.render_document([line(10)], view);
        const textures = countLog(fake, 'createTexture', 'wgpu-annotation-offscreen');
        const binds = countLog(fake, 'createBindGroup');
        const destroys = countLog(fake, 'destroyTexture');
        assert.equal(textures, 1);

        renderer.reset_surface();
        assert.equal(countLog(fake, 'destroyTexture'), destroys, '复位不得销毁离屏纹理');
        assert.equal(offscreenTextures(fake).length, 1);

        passes.length = 0;
        await renderer.render_document([line(10)], view);
        assert.equal(countLog(fake, 'createTexture', 'wgpu-annotation-offscreen'), textures,
            '同尺寸复位后不得重新分配离屏纹理');
        assert.equal(countLog(fake, 'createBindGroup'), binds, '合成 bind group 不得重建');
        assert.equal(passes[0].loadOp, 'clear', '复用纹理的首帧必须 clear 清空');
    });

    test('尺寸变化才重建：resize 后下一次渲染新建离屏纹理（旧纹理销毁）', async () => {
        const { fake, renderer } = setup();
        const passes = capturePasses(fake);
        await renderer.render_document([line(10)], view);
        const destroys = countLog(fake, 'destroyTexture');

        renderer.resize(400, 200, 1);
        passes.length = 0;
        await renderer.render_document([line(10)], view);
        assert.equal(countLog(fake, 'createTexture', 'wgpu-annotation-offscreen'), 2, '按新尺寸重建');
        assert.equal(countLog(fake, 'destroyTexture'), destroys + 1, '旧纹理被销毁');
        const offscreens = offscreenTextures(fake);
        assert.deepEqual(Array.from(offscreens[1].size), [400, 200]);
        assert.equal(passes[0].loadOp, 'clear');
    });

    test('复位保留驻留快照：下一份文档按 LCP 追加，不重新镶嵌历史', async () => {
        const { fake, renderer } = setup();
        const writes = captureWrites(fake);
        const passes = capturePasses(fake);
        const a = line(100);
        const b = line(2, 0, 20);
        await renderer.render_document([a], view);
        renderer.reset_surface();
        writes.length = 0;
        passes.length = 0;
        await renderer.render_document([a, b], view);
        assert.equal(passes[0].loadOp, 'clear', '复位后首帧必须清空（像素已作废）');
        const bytes = writes.reduce((s, w) => s + w.bytes, 0);
        // 对照：同一文档在全新渲染器上一次性全量渲染的上传字节
        const { fake: fake2, renderer: renderer2 } = setup();
        const writes2 = captureWrites(fake2);
        await renderer2.render_document([a, b], view);
        const full = writes2.reduce((s, w) => s + w.bytes, 0);
        assert.ok(bytes > 0 && bytes < full / 5, `只传新增笔画（${bytes}B « 全量 ${full}B）`);
    });

    test('render_strokes 后的首个文档帧：清空重画但复用快照（不做整表重建）', async () => {
        const { fake, renderer } = setup();
        const writes = captureWrites(fake);
        const passes = capturePasses(fake);
        const a = line(100);
        const b = line(2, 0, 20);
        await renderer.render_document([a], view);
        await renderer.render_strokes([line(4, 5, 5)], view);   // 叠加一笔 → diverged
        writes.length = 0;
        passes.length = 0;
        await renderer.render_document([a, b], view);
        assert.equal(passes[0].loadOp, 'clear', '叠加过的表面不得 load（旧像素不可复用）');
        const bytes = writes.reduce((s, w) => s + w.bytes, 0);
        const { fake: fake2, renderer: renderer2 } = setup();
        const writes2 = captureWrites(fake2);
        await renderer2.render_document([a, b], view);
        const full = writes2.reduce((s, w) => s + w.bytes, 0);
        assert.ok(bytes > 0 && bytes < full / 5, `只镶嵌新增笔画（${bytes}B « 全量 ${full}B）`);
    });

    test('尺寸已变化时复位：立即丢弃旧表面，下次渲染按新尺寸重建', async () => {
        const { fake, renderer } = setup();
        await renderer.render_document([line(10)], view);
        renderer.resize(400, 200, 1);
        const destroys = countLog(fake, 'destroyTexture');
        renderer.reset_surface();
        assert.equal(countLog(fake, 'destroyTexture'), destroys + 1, '尺寸不匹配 → 复位丢弃旧纹理');
        await renderer.render_document([line(10)], view);
        const offscreens = offscreenTextures(fake);
        assert.equal(offscreens.length, 2);
        assert.deepEqual(Array.from(offscreens[1].size), [400, 200]);
    });

    test('复位后未渲染即读回：先 clear 复用纹理（不得读回上一笔的像素）', async () => {
        const { fake, renderer } = setup();
        installReadbackSupport(fake);
        await renderer.render_document([line(10)], view);
        renderer.reset_surface();
        const passes = capturePasses(fake);
        const result = await renderer.readback_pixels();
        assert.ok(result, '读回成功');
        assert.equal(passes[0].loadOp, 'clear', '先清空');
        assert.equal(passes[0].draws.length, 0, '清空 pass 不画任何内容');
    });
});

describe('整表帧显式裁剪（renderOptions.scissor，物理像素）', () => {
    test('首帧与整表重建帧都应用 scissor；合成 pass 不裁剪', async () => {
        const { fake, renderer } = setup();
        const passes = capturePasses(fake);
        const scissor = { x: 10, y: 5, w: 50, h: 40 };

        await renderer.render_document([line(10)], { ...view, scissor });
        assert.deepEqual(passes[0].scissors, [scissor], '首帧（整表）应用');
        assert.deepEqual(passes[1].scissors, [], '只裁剪累积 pass');

        passes.length = 0;
        await renderer.render_document([line(12)], { ...view, scissor });   // 整表重建
        assert.equal(passes[0].loadOp, 'clear');
        assert.deepEqual(passes[0].scissors, [scissor], '整表重建帧同样应用');
    });

    test('越界矩形夹取到表面范围（200×100）', async () => {
        const { fake, renderer } = setup();
        const passes = capturePasses(fake);
        await renderer.render_document([line(10)], { ...view, scissor: { x: 150, y: 80, w: 500, h: 500 } });
        assert.deepEqual(passes[0].scissors, [{ x: 150, y: 80, w: 50, h: 20 }]);
    });

    test('负坐标夹取到 0、小数向外取整到整像素', async () => {
        const { fake, renderer } = setup();
        const passes = capturePasses(fake);
        await renderer.render_document([line(10)], { ...view, scissor: { x: -10.5, y: -3, w: 40.2, h: 20.7 } });
        // x0=0, y0=0；x1=ceil(-10.5+40.2)=ceil(29.7)=30；y1=ceil(-3+20.7)=ceil(17.7)=18
        assert.deepEqual(passes[0].scissors, [{ x: 0, y: 0, w: 30, h: 18 }]);
    });

    test('退化矩形不生效：越界 / 零面积 / 非有限 / 缺失', async () => {
        const cases = [
            { x: 300, y: 300, w: 10, h: 10 },   // 完全在表面外
            { x: 10, y: 10, w: 0, h: 10 },      // 零宽
            { x: 10, y: 10, w: 10, h: -5 },     // 负高
            { x: NaN, y: 10, w: 10, h: 10 },    // 非有限
            null,
            undefined,
        ];
        for (const scissor of cases) {
            const { fake, renderer } = setup();
            const passes = capturePasses(fake);
            await renderer.render_document([line(10)], { ...view, scissor });
            assert.deepEqual(passes[0].scissors, [], `不应设置 scissor: ${JSON.stringify(scissor)}`);
        }
    });
});

describe('区间 / 暂存复用 — 不随历史增长的每帧分配', () => {
    /** draw/erase 交错（y 控制在画布内）→ 区间不合并（池峰值 = 文档规模） */
    const mixed = (n) => Array.from({ length: n }, (_, k) => (k % 2 ? erase(4, 0, k * 2) : line(6, 0, k * 2)));

    test('反复整表重建：区间对象池只增到峰值，不随帧数增长', async () => {
        const { renderer } = setup();
        await renderer.render_document(mixed(8), view);
        const pool = renderer.document_stats().rangePool;
        assert.equal(pool, 8, '8 个交错区间 → 8 个池对象');
        for (let i = 0; i < 5; i++) {
            await renderer.render_document(mixed(8), view);   // 同规模整表重建
            assert.equal(renderer.document_stats().rangePool, pool, `第 ${i + 1} 帧不得新增池对象`);
        }
        await renderer.render_document(mixed(40), view);
        const big = renderer.document_stats().rangePool;
        assert.equal(big, 40, '更大文档 → 池增长到新峰值');
        await renderer.render_document(mixed(40), view);
        assert.equal(renderer.document_stats().rangePool, big, '峰值之后不再增长');
    });

    test('快照暂存不累积：长度 = 最近一次同步的笔画数', async () => {
        const { renderer } = setup();
        const build = (n) => Array.from({ length: n }, (_, k) => line(4, 0, k));
        await renderer.render_document(build(12), view);
        assert.equal(renderer.document_stats().syncScratch, 12);
        await renderer.render_document(build(12), view);   // 幂等帧：先清空再填
        assert.equal(renderer.document_stats().syncScratch, 12, '不得累积为 24');
        await renderer.render_document(build(5), view);    // 截断
        assert.equal(renderer.document_stats().syncScratch, 5, '缩回最新长度');
    });
});
