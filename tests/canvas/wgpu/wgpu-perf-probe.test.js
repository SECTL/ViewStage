/**
 * canvas/wgpu/wgpu-perf-probe.js — 性能探针基础设施测试
 * ---------------------------------------------------------------------------
 * 覆盖（验收「为后续深度优化提供可测数据」的前提：探针本身可信、禁用态零开销）：
 *   1. 禁用态零开销：默认关闭；mark/measure/count/frame_begin/frame_end 在禁用态
 *      不读时钟（performance.now 零调用）、不建数据、不增环形缓存；measure 透传
 *      返回值（含异常透传）与同一性；
 *   2. 启用态语义：mark 起点标记 + frame_end 收口、measure 同步/异步区间累加、
 *      count 总量 + 帧明细 + 非法参数忽略、dangling 帧自动封存；
 *   3. 环与统计：N=120 回绕边界、min/avg/p50/p95/max 手工对拍（线性插值百分位）、
 *      reset、snapshot JSON 序列化往返；
 *   4. 真机延展：timestamp-query 不可用 → 静默跳过（gpuMs 恒 null、零附加提交）；
 *      增强 fake 提供特性 → querySet/resolve/map 全链路采集 gpuMs 并挂帧；
 *   5. renderer 接線採样：enabled → 计数 > 0 且帧 CPU ms > 0、phase 拆解齐全；
 *      禁用态同一批 → snapshot 全零，且 fake GPU 日志与禁用基准逐条一致
 *      （证明「采集零 GPU 行为变化」）；读回路径接線；
 *   6. integration 接線採样：render_all / sync_view 决策帧 + runs/strokes 计数 +
 *      去重判断；禁用态 snapshot 全零且 stats 语义不变；
 *   7. overlay：无 DOM 安全；有 DOM 注入/移除幂等、p50/p95 文本、禁用态拒装；
 *   8. window.__VIEWSTAGE_PERF__ 幂等暴露（同名不覆盖）；
 *   9. src/dev-perf.html 的 module script 可被解析（抽取 + node --check）。
 */
import { test, describe, beforeEach } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, writeFileSync, rmSync } from 'node:fs';
import { execFileSync } from 'node:child_process';
import { tmpdir } from 'node:os';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';
import { installBrowserEnv, installNavigator } from '../../helpers/env.js';
import { createFakeAnnotationCanvas, createFakeGpu } from '../../helpers/fake-gpu.js';
import {
    PROBE_RING_CAPACITY,
    probe_count,
    probe_enabled,
    probe_frame_begin,
    probe_frame_end,
    probe_gpu_active,
    probe_gpu_bind,
    probe_gpu_collect,
    probe_gpu_pass_stamp,
    probe_install_overlay,
    probe_mark,
    probe_measure,
    probe_measure_async,
    probe_remove_overlay,
    probe_reset,
    probe_set_enabled,
    probe_snapshot,
} from '../../../src/modules/canvas/wgpu/wgpu-perf-probe.js';
import { create_wgpu_renderer } from '../../../src/modules/canvas/wgpu/wgpu-renderer.js';
import { create_wgpu_integration } from '../../../src/modules/canvas/wgpu/wgpu-integration.js';
import { create_preview_stage } from '../../../src/modules/canvas/wgpu/wgpu-annotation-layer.js';

installBrowserEnv(); // window = globalThis（__VIEWSTAGE_PERF__ 暴露 + DRAW_CONFIG 读写）

const here = dirname(fileURLToPath(import.meta.url));
const repoRoot = join(here, '..', '..', '..');

// ==================== 测试替身 ====================

const drawStroke = (extra = {}) => ({
    type: 'draw',
    color: '#3498db',
    points: [
        { fromX: 20, fromY: 15, toX: 120, toY: 40 },
        { fromX: 120, fromY: 40, toX: 160, toY: 70 },
    ],
    lineWidth: 8,
    ...extra,
});

const eraseStroke = (extra = {}) => ({
    type: 'erase',
    eraserSize: 20,
    points: drawStroke().points,
    ...extra,
});

/** 容器替身：记录 appendChild / removeChild */
function makeContainer() {
    const children = [];
    return {
        children,
        get childCount() { return children.length; },
        appendChild(el) { children.push(el); el.parentNode = this; return el; },
        removeChild(el) {
            const i = children.indexOf(el);
            if (i >= 0) children.splice(i, 1);
            el.parentNode = null;
            return el;
        },
    };
}

/** document.createElement('canvas') 替身（接入层 ensure_surface 用） */
function installDocumentStub(log) {
    const created = [];
    globalThis.document = {
        createElement(tag) {
            const canvas = createFakeAnnotationCanvas('webgpu', log);
            canvas.tag = tag;
            canvas.className = '';
            canvas.parentNode = null;
            created.push(canvas);
            return canvas;
        },
    };
    return { created };
}

/** 装配一套可渲染环境：fresh fake GPU + navigator + webgpu 画布 + 渲染器 */
function setupRenderer() {
    const fake = createFakeGpu();
    installNavigator({ gpu: fake.gpu });
    const canvas = createFakeAnnotationCanvas('webgpu', fake.log);
    const renderer = create_wgpu_renderer(canvas);
    return { fake, canvas, renderer };
}

/** fake 读回增强：copyTextureToBuffer + MAP_READ buffer 的 map 三件套（可控填充） */
function installReadbackSupport(fake, hooks = {}) {
    const originalCreateBuffer = fake.device.createBuffer.bind(fake.device);
    fake.device.createBuffer = (desc) => {
        const buf = originalCreateBuffer(desc);
        if (desc.usage & 1) { // GPUBufferUsage.MAP_READ
            const data = new Uint8Array(desc.size);
            buf.__readbackData = data;
            buf.mapAsync = async () => { hooks.fill?.(buf); };
            buf.getMappedRange = () => buf.__readbackData.buffer;
            buf.unmap = () => { buf.__readbackData = null; };
        }
        return buf;
    };
    const originalEncoder = fake.device.createCommandEncoder.bind(fake.device);
    fake.device.createCommandEncoder = (desc) => {
        const enc = originalEncoder(desc);
        enc.copyTextureToBuffer = (source, destination, copySize) => {
            fake.log.push(['copyTextureToBuffer', destination.buffer.label || '', copySize[0], copySize[1]]);
        };
        return enc;
    };
}

/**
 * 增强 fake：timestamp-query 特性 + createQuerySet / resolveQuerySet /
 * copyBufferToBuffer + MAP_READ buffer 的 BigInt64 时间戳合成。
 * passNs[k] = 第 k 个 pass 的模拟时长（ns），map 时按 (begin, end) 成对写入。
 */
function createFakeGpuTimestamps(passNs = [1_000_000, 2_000_000]) {
    const fake = createFakeGpu();
    fake.device.features = new Set(['timestamp-query']);
    fake.device.createQuerySet = (desc) => {
        fake.log.push(['createQuerySet', desc.type, desc.count]);
        return { type: desc.type, count: desc.count };
    };
    const originalEncoder = fake.device.createCommandEncoder.bind(fake.device);
    fake.device.createCommandEncoder = (desc) => {
        const enc = originalEncoder(desc);
        enc.resolveQuerySet = (qs, first, count) => fake.log.push(['resolveQuerySet', first, count]);
        enc.copyBufferToBuffer = (src, so, dst, doff, size) => fake.log.push(['copyBufferToBuffer', size]);
        return enc;
    };
    const originalCreateBuffer = fake.device.createBuffer.bind(fake.device);
    fake.device.createBuffer = (desc) => {
        const buf = originalCreateBuffer(desc);
        if (desc.usage & 1) { // MAP_READ：时间戳回收 buffer
            const view = new BigInt64Array(8);
            let t = 0n;
            for (let k = 0; k < 4; k++) {
                view[2 * k] = t;
                view[2 * k + 1] = t + BigInt(passNs[k] ?? 0);
                t += BigInt(passNs[k] ?? 0);
            }
            buf.mapAsync = async () => { fake.log.push(['mapAsync']); };
            buf.getMappedRange = () => view.buffer;
            buf.unmap = () => {};
        }
        return buf;
    };
    return fake;
}

/**
 * 增强 fake（P6 变体）：timestamp-query 特性 + **逐帧可控**时间戳。
 * framesNs[k] = 第 k 次 collect 的各 pass 时长（ns）；用尽后重复最后一帧
 * （模拟真机「每帧读到相同读数」的 stale 情形）。与 createFakeGpuTimestamps
 * 的固定读数不同：mapAsync 时按当前帧序号重填 (begin, end) 对。
 */
function createFakeGpuTimestampsVaried(framesNs) {
    const fake = createFakeGpu();
    fake.device.features = new Set(['timestamp-query']);
    fake.device.createQuerySet = (desc) => {
        fake.log.push(['createQuerySet', desc.type, desc.count]);
        return { type: desc.type, count: desc.count };
    };
    const originalEncoder = fake.device.createCommandEncoder.bind(fake.device);
    fake.device.createCommandEncoder = (desc) => {
        const enc = originalEncoder(desc);
        enc.resolveQuerySet = (qs, first, count) => fake.log.push(['resolveQuerySet', first, count]);
        enc.copyBufferToBuffer = (src, so, dst, doff, size) => fake.log.push(['copyBufferToBuffer', size]);
        return enc;
    };
    const originalCreateBuffer = fake.device.createBuffer.bind(fake.device);
    let collectIndex = 0;
    fake.device.createBuffer = (desc) => {
        const buf = originalCreateBuffer(desc);
        if (desc.usage & 1) { // MAP_READ：时间戳回收 buffer
            const view = new BigInt64Array(8);
            buf.mapAsync = async () => {
                fake.log.push(['mapAsync']);
                const ns = framesNs[Math.min(collectIndex, framesNs.length - 1)] || [];
                collectIndex++;
                let t = 0n;
                for (let k = 0; k < 4; k++) {
                    const d = BigInt(ns[k] ?? 0);
                    view[2 * k] = t;
                    view[2 * k + 1] = t + d;
                    t += d;
                }
            };
            buf.getMappedRange = () => view.buffer;
            buf.unmap = () => {};
        }
        return buf;
    };
    return fake;
}

/** performance.now 计数器（禁用态「計時器不創建」的可觀測證據） */
function spyPerfNow() {
    let calls = 0;
    const real = performance.now.bind(performance);
    performance.now = () => { calls++; return real(); };
    return { get calls() { return calls; }, restore: () => { performance.now = real; } };
}

/**
 * 可控时钟（手工对拍 ms）。与 helpers 的 installFakeClock 不同：restore 还原
 * **原始** performance.now（微秒精度），避免毫秒分辨率 Date.now 存根污染
 * 本文件后续的接线採樣用测（那些用测断言 cpuMs > 0）。
 */
function useFakeClock(startMs = 0) {
    const real = performance.now.bind(performance);
    let now = startMs;
    performance.now = () => now;
    return {
        advance(ms) { now += ms; },
        restore() { performance.now = real; },
    };
}

/** 冲洗衣 sync_view 内部不等候的 render_all 异步行 */
function flush() {
    return new Promise(resolve => setTimeout(resolve, 0)).then(() => new Promise(resolve => setTimeout(resolve, 0)));
}

beforeEach(() => {
    probe_set_enabled(false);
    probe_remove_overlay();
    delete globalThis.window.DRAW_CONFIG;
    installNavigator();
});

// ==================== 1. 禁用态零开销 ====================

describe('零开销 — 禁用态（默认关闭）', () => {
    test('默认禁用：probe_enabled() === false，默认 snapshot 全零形状', () => {
        assert.equal(probe_enabled(), false);
        const snap = probe_snapshot();
        assert.equal(snap.enabled, false);
        assert.equal(snap.schema, 'viewstage-perf-probe/1');
        assert.equal(snap.frames.total, 0);
        assert.equal(snap.frames.open, false);
        assert.deepEqual(snap.ring, []);
        assert.deepEqual(snap.counts, {});
        assert.equal(snap.summary.cpuMs, null);
        assert.equal(snap.summary.gpuMs, null);
        assert.equal(snap.summary.allTime, null);
        assert.equal(snap.capacity, PROBE_RING_CAPACITY);
    });

    test('浏览器模块加载默认禁用，localStorage 显式开启仍生效', async () => {
        const previous = Object.getOwnPropertyDescriptor(globalThis, 'localStorage');
        const url = new URL('../../../src/modules/canvas/wgpu/wgpu-perf-probe.js', import.meta.url);
        const oldInfo = console.info;
        console.info = () => {};
        try {
            globalThis.localStorage = { getItem: () => null };
            const defaultProbe = await import(`${url.href}?browser-default=1`);
            assert.equal(defaultProbe.probe_enabled(), false);

            globalThis.localStorage = { getItem: () => '1' };
            const optedInProbe = await import(`${url.href}?browser-opt-in=1`);
            assert.equal(optedInProbe.probe_enabled(), true);
            optedInProbe.probe_set_enabled(false);
        } finally {
            console.info = oldInfo;
            if (previous) Object.defineProperty(globalThis, 'localStorage', previous);
            else delete globalThis.localStorage;
        }
    });

    test('禁用态采集 N 次：performance.now 零调用（无计时器）、无数据、环零增长', () => {
        const spy = spyPerfNow();
        try {
            for (let i = 0; i < 300; i++) {
                probe_frame_begin();
                probe_mark('phase');
                probe_count('bytes_uploaded', 1024);
                probe_measure('geometry_build', () => [1, 2, 3]);
                probe_frame_end();
            }
            assert.equal(spy.calls, 0, '禁用态不得读取时钟');
        } finally {
            spy.restore();
        }
        const snap = probe_snapshot();
        assert.equal(snap.frames.total, 0, '禁用态不产生帧记录');
        assert.equal(snap.ring.length, 0, '环形缓存零增长（300 次 ≫ N=120）');
        assert.deepEqual(snap.counts, {}, '计数器不变');
        assert.equal(probe_frame_end(), null, '禁用态 frame_end 返回 null');
    });

    test('禁用态 probe_measure 透传：返回值同一性 + 异常原样抛出 + 不计时', () => {
        const sentinel = { tag: 'same-object' };
        const spy = spyPerfNow();
        try {
            assert.equal(probe_measure('t', (a, b) => a + b, 2, 3), 5);
            assert.equal(probe_measure('t', (a, b, c) => a + b + c, 1, 2, 3), 6);
            assert.equal(probe_measure('t', (o) => o, sentinel), sentinel, '不得包装返回值');
            assert.throws(() => probe_measure('t', () => { throw new Error('boom'); }), /boom/, '异常透传');
            assert.equal(spy.calls, 0);
        } finally {
            spy.restore();
        }
        assert.equal(probe_snapshot().frames.total, 0);
    });

    test('禁用态 probe_measure_async 透传：同步 fn 直接返回值（不包额外 Promise）', async () => {
        const sentinel = { tag: 'same-object' };
        const spy = spyPerfNow();
        try {
            // 同步 fn：禁用态返回的就是 fn 的返回值本身（async 包装会变成 Promise）
            assert.equal(probe_measure_async('t', (o) => o, sentinel), sentinel);
            assert.equal(await probe_measure_async('t', async () => 'async-value'), 'async-value');
            assert.equal(spy.calls, 0);
        } finally {
            spy.restore();
        }
        assert.equal(probe_snapshot().frames.total, 0);
    });

    test('禁用态 GPU 记账 API：bind/stamp/collect 全部短路，不抛错', () => {
        const fake = createFakeGpu();
        assert.equal(probe_gpu_bind(fake.device), false);
        assert.equal(probe_gpu_active(), false);
        assert.equal(probe_gpu_pass_stamp('accumulate'), undefined);
        assert.equal(probe_gpu_collect(fake.device), null);
        assert.equal(fake.log.length, 0, '禁用态不得发起任何 GPU 探针调用');
    });
});

// ==================== 2. 启用态语义 ====================

describe('启用态 — mark / count / 帧语义（假时钟手工对拍）', () => {
    test('mark 起点标记 + frame_end 收口 + cpuMs（a=10 / b=5 / 总 15）', () => {
        const clock = useFakeClock(0);
        try {
            probe_set_enabled(true);
            probe_frame_begin();
            probe_mark('a');
            clock.advance(10);
            probe_mark('b');
            clock.advance(5);
            const rec = probe_frame_end();
            assert.equal(rec.index, 1, '首帧序号为 1');
            assert.equal(rec.phases.a, 10);
            assert.equal(rec.phases.b, 5, 'frame_end 把尾段计入最后一个 mark');
            assert.equal(rec.cpuMs, 15);
            assert.equal(rec.gpuMs, null);
            assert.equal(probe_frame_end(), null, '无打开帧时返回 null');
        } finally {
            clock.restore();
        }
    });

    test('probe_measure 同步/异步区间累加；跑飞也收口 phase', async () => {
        const clock = useFakeClock(100);
        try {
            probe_set_enabled(true);
            probe_frame_begin();
            assert.equal(probe_measure('x', () => { clock.advance(7); return 'r1'; }), 'r1');
            assert.equal(await probe_measure_async('y', async () => { clock.advance(3); return 'r2'; }), 'r2');
            assert.throws(() => probe_measure('boom', () => { clock.advance(2); throw new Error('e'); }), /e/);
            const rec = probe_frame_end();
            assert.equal(rec.phases.x, 7);
            assert.equal(rec.phases.y, 3);
            assert.ok(rec.phases.boom >= 2, '异常路径也记录 phase（try/finally）');
            assert.equal(rec.cpuMs, 12);
        } finally {
            clock.restore();
        }
    });

    test('probe_count：全时段总量 + 帧明细 + perFrame；非法参数忽略', () => {
        probe_set_enabled(true);
        probe_frame_begin();
        probe_count('c1', 2);
        probe_count('c1');                       // 默认 +1
        probe_count('c2', 5);
        probe_count('bad', NaN);
        probe_count('', 1);
        probe_count(undefined, 1);
        probe_frame_end();
        probe_count('ok');                        // 无打开帧也应进总量（仅 totals）
        const snap = probe_snapshot();
        assert.equal(snap.counts.c1.total, 3);
        assert.equal(snap.counts.c1.perFrame, 3, '3 次 / 1 帧');
        assert.equal(snap.counts.c2.total, 5);
        assert.equal(snap.counts.ok.total, 1, '无帧打开时 count 仍进全时段总量');
        assert.ok(!('bad' in snap.counts) && !('' in snap.counts));
        assert.equal(snap.ring[0].counts.c1, 3);
        assert.ok(!('ok' in snap.ring[0].counts), '该 count 发生在帧关闭后');
    });

    test('mark/measure 无打开帧时自动开帧；frame_begin 先封存 dangling 帧', () => {
        probe_set_enabled(true);
        probe_mark('solo');                 // 自动开帧
        probe_frame_begin();                // 封存 dangling 帧并开新帧
        let snap = probe_snapshot();
        assert.equal(snap.frames.total, 1);
        assert.ok('solo' in snap.ring[0].phases);
        assert.equal(snap.frames.open, true, '新帧打开中');
        probe_frame_end();
        snap = probe_snapshot();
        assert.equal(snap.frames.open, false);
        assert.equal(snap.frames.total, 2);
    });
});

// ==================== 3. 环与统计 ====================

describe('环形缓存与快照统计', () => {
    test('N=120 回繞边界：125 帧后保留 index 6..125', () => {
        probe_set_enabled(true);
        assert.equal(PROBE_RING_CAPACITY, 120);
        for (let i = 1; i <= 125; i++) { probe_frame_begin(); probe_frame_end(); }
        const snap = probe_snapshot();
        assert.equal(snap.frames.total, 125);
        assert.equal(snap.ring.length, 120, '环容量 120');
        assert.equal(snap.ring[0].index, 6, '最旧 = 第 6 帧');
        assert.equal(snap.ring[119].index, 125, '最新 = 第 125 帧');
        assert.equal(snap.frames.window, 120);
        assert.equal(snap.summary.cpuMs.samples, 120);
    });

    test('snapshot 统计 min/avg/p50/p95/max 手工对拍（线性插值百分位）', () => {
        const clock = useFakeClock(0);
        try {
            probe_set_enabled(true);
            for (const d of [10, 20, 30, 40]) {
                probe_frame_begin();
                clock.advance(d);
                probe_frame_end();
            }
            const s = probe_snapshot().summary;
            assert.equal(s.cpuMs.samples, 4);
            assert.equal(s.cpuMs.min, 10);
            assert.equal(s.cpuMs.max, 40);
            assert.equal(s.cpuMs.avg, 25);
            assert.equal(s.cpuMs.p50, 25, 'p50 = 20 + 0.5×10');
            assert.equal(s.cpuMs.p95, 38.5, 'p95 = 30 + 0.85×10');
            assert.deepEqual(s.allTime, {
                frames: 4, cpuMsSum: 100, cpuMsAvg: 25, cpuMsMin: 10, cpuMsMax: 40,
            });
        } finally {
            clock.restore();
        }
    });

    test('probe_reset 清空数据但保留开关', () => {
        probe_set_enabled(true);
        probe_frame_begin();
        probe_mark('p');
        probe_count('c', 2);
        probe_frame_end();
        assert.ok(probe_snapshot().frames.total > 0);
        probe_reset();
        assert.equal(probe_enabled(), true, 'reset 不改变开关');
        const snap = probe_snapshot();
        assert.equal(snap.frames.total, 0);
        assert.equal(snap.ring.length, 0);
        assert.deepEqual(snap.counts, {});
        assert.equal(snap.summary.allTime, null);
        assert.equal(snap.summary.cpuMs, null);
    });

    test('snapshot JSON 序列化往返 + 帧记录字段形状', () => {
        probe_set_enabled(true);
        probe_frame_begin();
        probe_mark('p1');
        probe_count('c', 2);
        probe_frame_end();
        const snap = probe_snapshot();
        const round = JSON.parse(JSON.stringify(snap));
        assert.deepEqual(round, snap, 'JSON 往返一致（无 undefined / 函数 / BigInt 泄漏）');
        for (const k of ['index', 'atMs', 'cpuMs', 'gpuMs', 'phases', 'counts']) {
            assert.ok(k in snap.ring[0], `帧记录缺少 ${k}`);
        }
        assert.equal(typeof snap.frames.open, 'boolean');
        assert.equal(typeof snap.summary.phases.p1.p95, 'number');
    });

    test('禁用即清空：probe_set_enabled(false) 后 snapshot 全零（语义 = 停止并清空）', () => {
        probe_set_enabled(true);
        probe_frame_begin();
        probe_frame_end();
        assert.equal(probe_snapshot().frames.total, 1);
        probe_set_enabled(false);
        const snap = probe_snapshot();
        assert.equal(snap.enabled, false);
        assert.equal(snap.frames.total, 0);
        assert.deepEqual(snap.ring, []);
        assert.deepEqual(snap.counts, {});
    });
});

// ==================== 4. 真机延展：timestamp-query ====================

describe('真机延展 — GPU timestamp-query（graceful）', () => {
    test('特性不可用（fake features 空集）：静默跳过，零附加 GPU 调用', () => {
        const fake = createFakeGpu();
        probe_set_enabled(true);
        assert.equal(probe_gpu_bind(fake.device), false);
        assert.equal(probe_gpu_active(), false);
        assert.equal(probe_gpu_pass_stamp('accumulate'), undefined, '不得分配槽位');
        assert.equal(probe_gpu_collect(fake.device), null);
        assert.equal(fake.log.length, 0, '不创建 querySet / 不发附加提交');
    });

    test('特性可用（增强 fake）：querySet → resolve → map 全链路，gpuMs 挂帧', async () => {
        const fake = createFakeGpuTimestamps();
        installNavigator({ gpu: fake.gpu });
        const canvas = createFakeAnnotationCanvas('webgpu', fake.log);
        const renderer = create_wgpu_renderer(canvas);
        assert.equal(await renderer.init(), true);
        renderer.resize(200, 100, 1);
        probe_set_enabled(true);
        assert.equal(probe_gpu_active(), false, '渲染前尚未绑定');
        assert.equal(await renderer.render_strokes([drawStroke()], { scale: 1 }), true);

        assert.ok(probe_gpu_active(), 'timestamp-query 可用 → 自动绑定');
        const snap = probe_snapshot();
        const frame = snap.ring[snap.ring.length - 1];
        assert.ok(frame.gpuMs, '帧记录带 gpuMs');
        assert.equal(frame.gpuMs.passes.accumulate, 1, 'pass 0 模拟 1ms');
        assert.equal(frame.gpuMs.passes.present, 2, 'pass 1 模拟 2ms');
        assert.equal(frame.gpuMs.total, 3);
        assert.ok(snap.summary.gpuMs && snap.summary.gpuMs.samples === 1);
        assert.ok(fake.log.some(e => e[0] === 'createQuerySet'));
        assert.ok(fake.log.some(e => e[0] === 'resolveQuerySet'));
        assert.ok(fake.log.some(e => e[0] === 'copyBufferToBuffer'));
        assert.ok(fake.log.some(e => e[0] === 'mapAsync'));
    });

    test('特性可用但无打开帧：collect 静默丢弃（不抛错、不挂帧）', () => {
        const fake = createFakeGpuTimestamps();
        probe_set_enabled(true);
        assert.equal(probe_gpu_bind(fake.device), true);
        probe_gpu_pass_stamp('p');           // 槽位已分配但没有帧上下文
        assert.equal(probe_gpu_collect(fake.device), null, '同步短路（无帧不返回 Promise）');
        const snap = probe_snapshot();
        assert.equal(snap.frames.total, 0);
    });
});

// ==================== 4b. P6 GPU 读数质量标记 ====================

describe('P6 — GPU timestamp 读数质量标记（gpuTsQuality / gpu_ts_zero）', () => {
    /** 一帧：开帧 → 两个 pass 槽位 → collect → 封帧；返回 collect 结果 */
    async function collectFrame(fake) {
        probe_frame_begin();
        probe_gpu_pass_stamp('accumulate');
        probe_gpu_pass_stamp('present');
        const r = await probe_gpu_collect(fake.device);
        probe_frame_end();
        return r;
    }

    test('ok / stale-suspect / zero 三态 + gpu_ts_zero 计数 + cloneRecord 带出', async () => {
        // f1 {1,2} → ok；f2 {1,2} 与上一帧完全相同的非零读数 → stale-suspect；
        // f3 {1.5,2.5} 不同 → ok；f4 {0,2.5} 含零读数 → zero（计 1 次 gpu_ts_zero）
        const fake = createFakeGpuTimestampsVaried([
            [1_000_000, 2_000_000],
            [1_000_000, 2_000_000],
            [1_500_000, 2_500_000],
            [0, 2_500_000],
        ]);
        probe_set_enabled(true);
        assert.equal(probe_gpu_bind(fake.device), true);

        const r1 = await collectFrame(fake);
        const r2 = await collectFrame(fake);
        const r3 = await collectFrame(fake);
        const r4 = await collectFrame(fake);
        assert.deepEqual([r1.quality, r2.quality, r3.quality, r4.quality],
            ['ok', 'stale-suspect', 'ok', 'zero']);

        const snap = probe_snapshot();
        assert.equal(snap.counts.gpu_ts_zero.total, 1, '零读数计数（f4 的 accumulate pass）');
        assert.deepEqual(snap.ring.map((f) => f.gpuTsQuality),
            ['ok', 'stale-suspect', 'ok', 'zero'], 'cloneRecord 带出帧级质量标记');
        // zero 帧的 gpuMs 仍如实记录（消费方按质量标记剔除后自行决定是否采信）
        assert.equal(snap.ring[3].gpuMs.passes.accumulate, 0);
        assert.equal(snap.ring[3].gpuMs.passes.present, 2.5);
        assert.equal(snap.ring[3].gpuMs.total, 2.5);
    });

    test('probe_reset 清空上一帧读数：复位后相同读数不再 stale-suspect', async () => {
        const fake = createFakeGpuTimestampsVaried([[1_000_000, 2_000_000]]);   // 每帧读数相同
        probe_set_enabled(true);
        probe_gpu_bind(fake.device);
        const onePass = async () => {
            probe_frame_begin();
            probe_gpu_pass_stamp('accumulate');
            const r = await probe_gpu_collect(fake.device);
            probe_frame_end();
            return r.quality;
        };
        assert.equal(await onePass(), 'ok');
        assert.equal(await onePass(), 'stale-suspect', '相同非零读数 = stale 疑似');
        probe_reset();
        assert.equal(probe_gpu_bind(fake.device), true, 'reset 解绑 GPU 计时后需重绑');
        assert.equal(await onePass(), 'ok', '复位后相同读数不再 stale（lastGpuPasses 已清空）');
    });

    test('无 GPU 数据的帧：gpuTsQuality = null（记录形状兼容）', () => {
        probe_set_enabled(true);
        probe_frame_begin();
        probe_mark('x');
        const rec = probe_frame_end();
        assert.equal(rec.gpuMs, null);
        assert.equal(rec.gpuTsQuality, null);
        const snap = probe_snapshot();
        assert.equal(snap.ring[0].gpuTsQuality, null, 'cloneRecord 字段存在（无 GPU 数据为 null）');
    });
});

// ==================== 5. renderer 接線採样 ====================

describe('renderer 接線採样（fake GPU）', () => {
    test('enabled：一批笔迹 → 计数 > 0 且帧 CPU ms > 0、phase 拆解齐全', async () => {
        // 先开探针再 init：初始化期的 buffer / 管线创建同样入账
        probe_set_enabled(true);
        const { renderer } = setupRenderer();
        assert.equal(await renderer.init(), true);
        renderer.resize(200, 100, 1);
        const list = [drawStroke(), eraseStroke()];
        for (let i = 0; i < 3; i++) {
            assert.equal(await renderer.render_strokes(list, { scale: 1, offsetX: 0, offsetY: 0 }), true);
        }
        const snap = probe_snapshot();
        // 第 2 批 P4：init 相位的 probe_measure_async 会自动开一帧（探针模块文档行为：
        // mark/measure 无打开帧时自动开帧）→ 总帧数 = 1 init 帧 + 3 render 帧；
        // prewarm:adapter/device/pipelines 相位与 init 期计数同落在该帧
        assert.equal(snap.frames.total, 4, '每次 render_strokes 一帧 + init 一帧（P4 相位计时）');
        assert.ok(snap.summary.cpuMs.p50 > 0 && snap.summary.cpuMs.p95 >= snap.summary.cpuMs.p50);
        assert.ok(snap.counts.bytes_uploaded.total > 0);
        assert.ok(snap.counts.buffers_created.total >= 13, 'uniform + draw/erase 两组顶点/索引 buffer');
        assert.ok(snap.counts.pipelines_created.total >= 3, 'draw/erase/composite 各一');
        assert.ok(snap.counts.pipeline_cache_misses.total === 1, '首帧 miss，后续命中');
        // 每帧 1 次笔画 uniform（32B）+ 合成 uv 窗口（16B，整屏时值不变 → 只在首帧写一次）
        assert.equal(snap.counts.uniform_writes.total, 4);
        assert.ok(snap.counts.draw_indexed_calls.total >= 3);
        assert.equal(snap.counts.composite_draw_calls.total, 3, '每帧一次全屏合成');
        assert.equal(snap.counts.submits.total, 3);
        assert.equal(snap.counts.triangles.total, snap.ring.reduce((n, f) => n + (f.counts.triangles || 0), 0));
        for (const phase of ['geometry_build', 'accumulate', 'composite', 'submit']) {
            assert.ok(phase in snap.summary.phases, `缺少 phase: ${phase}`);
            assert.ok(snap.summary.phases[phase].samples === 3);
        }
        // ring[0] = init 帧（P4），ring[1..3] = 三次 render_strokes 帧 → 最后一帧 = ring[3]
        const last = snap.ring[3];
        assert.equal(last.counts.render_passes, 2, '累积 + 合成两个 pass');
    });

    test('禁用态：同一批渲染 snapshot 全零，且 fake GPU 日志与禁用基准逐条一致', async () => {
        const list = [drawStroke(), eraseStroke()];
        const runBatch = async () => {
            const env = setupRenderer();
            assert.equal(await env.renderer.init(), true);
            env.renderer.resize(200, 100, 1);
            for (let i = 0; i < 3; i++) {
                await env.renderer.render_strokes(list, { scale: 1 });
            }
            return env.fake.log.map((e) => [...e]);
        };

        // 基准 A：探针禁用（beforeEach 已保证默认关闭）
        const logDisabled = await runBatch();
        assert.equal(probe_snapshot().frames.total, 0);

        // 对照 B：探针启用（无 timestamp-query → 零 GPU 附加提交）
        probe_set_enabled(true);
        const logEnabled = await runBatch();
        assert.deepEqual(logEnabled, logDisabled, '采集点不得产生任何 GPU 调用差异');
        assert.ok(probe_snapshot().counts.bytes_uploaded.total > 0, '同一批在启用态有数据');

        // 禁用态再跑一批：snapshot 全零（关闭即清空 + 零采集）
        probe_set_enabled(false);
        await runBatch();
        const snap = probe_snapshot();
        assert.equal(snap.enabled, false);
        assert.equal(snap.frames.total, 0);
        assert.deepEqual(snap.ring, []);
        assert.deepEqual(snap.counts, {});
        assert.equal(snap.summary.cpuMs, null);
    });

    test('读回接線：readback_pixels → readback 帧 + 字节/buffer 计数', async () => {
        const fake = createFakeGpu();
        installNavigator({ gpu: fake.gpu });
        const canvas = createFakeAnnotationCanvas('webgpu', fake.log);
        const renderer = create_wgpu_renderer(canvas);
        assert.equal(await renderer.init(), true);
        renderer.resize(64, 32, 1);
        installReadbackSupport(fake, { fill: (buf) => { buf.__readbackData.fill(200); } });
        probe_set_enabled(true);

        const result = await renderer.readback_pixels({ strokes: [drawStroke()], width: 64, height: 32 });
        assert.ok(result && result.pixels && result.pixels.length === 64 * 32 * 4);

        const snap = probe_snapshot();
        assert.equal(snap.frames.total, 1, '读回自成一帧');
        const frame = snap.ring[0];
        assert.ok('readback' in frame.phases && 'readback_copy' in frame.phases);
        assert.ok(frame.counts.readback_bytes > 0, '256 对齐的读回 buffer 大小');
        assert.equal(frame.counts.readback_buffers_created, 1);
        assert.equal(frame.counts.submits, 1, '渲染 + 复制一次提交');
        assert.ok(snap.summary.cpuMs.p50 > 0);
    });
});

// ==================== 6. integration 接線採样 ====================

describe('integration 接線採样（fake GPU）', () => {
    /** 装配接入层（fake GPU + document 桩 + webgpu 开关） */
    function setupIntegration(list) {
        const fake = createFakeGpu();
        installNavigator({ gpu: fake.gpu });
        installDocumentStub(fake.log);
        globalThis.window.DRAW_CONFIG = {
            annotationBackend: 'webgpu',
            canvasW: 200,
            canvasH: 100,
            penColor: '#3498db',
            penWidth: 5,
            eraserSize: 20,
            penEffectMode: 'off',
        };
        const container = makeContainer();
        const integration = create_wgpu_integration({
            container,
            getConfig: () => globalThis.window.DRAW_CONFIG,
            getState: () => ({ scale: 1 }),
            getStrokes: () => list,
        });
        return { fake, container, integration };
    }

    test('enabled：render_all → runs/strokes 计数 + 接入层决策帧 + renderer 帧', async () => {
        const list = [drawStroke(), drawStroke(), eraseStroke(), drawStroke()];
        const { integration } = setupIntegration(list);
        probe_set_enabled(true);

        assert.equal(await integration.render_all(list), true);
        const snap = probe_snapshot();

        assert.equal(snap.counts.render_all_calls.total, 1);
        assert.equal(snap.counts.runs.total, 3, 'draw(2) / erase / draw 三个连续同类型 run');
        assert.ok((snap.counts.strokes.total) >= 4);
        // 分块瓦片：每个渲染瓦片一次 render_document（>=1）；单表面时为 1
        assert.ok((snap.counts.render_calls.total) >= 1, '至少一次 render_document');
        assert.ok(snap.frames.total >= 2, '至少包含接入层决策帧 + renderer 帧');
        const decision = snap.ring[0];
        assert.ok('integration:resolve_view' in decision.phases);
        assert.ok('integration:split_runs' in decision.phases);
        assert.ok(snap.ring.slice(1).some(f => 'geometry_build' in f.phases), '存在 renderer 几何帧');
        assert.ok(snap.summary.cpuMs.p50 > 0);
    });

    test('禁用态：render_all → snapshot 全零，integration.stats 语义不变', async () => {
        const list = [drawStroke(), eraseStroke()];
        const { integration } = setupIntegration(list);
        assert.equal(probe_enabled(), false);

        assert.equal(await integration.render_all(list), true);
        const snap = probe_snapshot();
        assert.equal(snap.enabled, false);
        assert.equal(snap.frames.total, 0);
        assert.deepEqual(snap.counts, {});

        const s = integration.stats;
        assert.equal(s.runs, 2);
        assert.equal(s.strokes, 2);
        assert.ok((s.drawCalls) >= 1);
        // 分块瓦片：每个渲染瓦片各自产生 erase/composite 计数
        assert.ok((s.eraseCalls) >= 1);
        assert.ok((s.compositeCalls) >= 1);
        assert.ok(s.triangles > 0 && s.vertices > 0);
        assert.equal(s.failed, false);
    });

    test('sync_view：去重/D⎯PR 判断各记决策帧（dedup / redraw）', async () => {
        const list = [drawStroke(), drawStroke(), eraseStroke(), drawStroke()];
        const { fake, integration } = setupIntegration(list);
        probe_set_enabled(true);
        const view = { canvasX: 0, canvasY: 0, scale: 1, dpr: 1 };
        await integration.render_all(list, view);
        const before = probe_snapshot().frames.total;

        // 视图未变化 → 去重跳过：sync 决策帧 +1，无重绘
        const submitsBefore = fake.log.filter(e => e[0] === 'submit').length;
        assert.equal(integration.sync_view(view), true);
        let snap = probe_snapshot();
        assert.equal(snap.frames.total, before + 1, '去重也记一帧（决策开销可测）');
        assert.ok((snap.counts.sync_view_calls.total) >= 1);
        assert.equal(snap.counts.sync_view_dedup.total, 1);
        assert.equal(fake.log.filter(e => e[0] === 'submit').length, submitsBefore, '去重零提交');

        // DPR 变化 → 全量重绘：sync 帧 + 接入层帧 + 3 个 renderer 帧
        assert.equal(integration.sync_view({ ...view, dpr: 2 }), true);
        await flush();
        snap = probe_snapshot();
        assert.ok(snap.frames.total > before + 1, 'DPR 变化触发重绘链路');
        assert.equal(snap.counts.sync_view_calls.total, 2);
        assert.ok(integration.canvas.width > 0, '物理像素随新 DPR 更新');
    });
});

// ==================== 6b. preview stage 接線採样（P1/P8） ====================

describe('preview stage 接線採样（P1/P8，fake GPU）', () => {
    /** 装配预览 stage（fake GPU + document 桩 + webgpu 开关；大画布可触发重放） */
    function setupStage(canvasW = 200) {
        const fake = createFakeGpu();
        installNavigator({ gpu: fake.gpu });
        installDocumentStub(fake.log);
        globalThis.window.DRAW_CONFIG = {
            annotationBackend: 'webgpu',
            canvasW, canvasH: 100,
            baseDpr: 1, dprMin: 1, dprMax: 4, dprStep: 0.25, dynamicDprEnabled: false,
            penColor: '#3498db', penWidth: 5, eraserSize: 20, penEffectMode: 'off',
        };
        globalThis.window.state = { scale: 1, canvasX: 0, canvasY: 0 };
        const stage = create_preview_stage({
            container: makeContainer(),
            getConfig: () => globalThis.window.DRAW_CONFIG,
            getState: () => globalThis.window.state,
            getStrokes: () => [],
            space: 'canvas',
        });
        return { fake, stage };
    }

    /** 增量段（与生产 items 同构） */
    const segItem = (x, kind = 'erase') => ({
        type: kind, color: kind === 'erase' ? '#000000' : '#3498db',
        lineWidth: kind === 'erase' ? 20 : 5,
        fromX: x, fromY: 50, toX: x + 14, toY: 52,
    });

    test('enabled：erase 一笔生命周期 → stage 侧与核心帧相位采集点齐全', async () => {
        const { stage } = setupStage();
        probe_set_enabled(true);
        probe_reset();
        assert.equal(await stage.begin([drawStroke()]), true);
        assert.equal(await stage.submit_segments([segItem(40), segItem(56)]), true);
        assert.equal(await stage.submit_segments([segItem(72), segItem(88)]), true);
        assert.equal(await stage.end([segItem(104)]), true);
        probe_frame_end();   // 收口可能的 dangling 帧（末段渲染帧已自封，此为保险）
        const snap = probe_snapshot();
        const phases = snap.summary.phases;
        // P1：stage 侧八采集点（本流程必经者）
        for (const name of ['stage:begin', 'stage:submit', 'stage:build_stroke', 'stage:track_rect',
            'stage:present_rect', 'stage:ensure_surface', 'layer:render_document']) {
            assert.ok(name in phases, `缺少 phase: ${name}`);
        }
        // 核心帧相位（嵌套语义：stage:submit ⊇ layer:render_document ⊇ 核心帧）
        for (const name of ['geometry_build', 'resident_sync', 'accumulate', 'composite', 'submit']) {
            assert.ok(name in phases, `缺少核心帧 phase: ${name}`);
        }
        assert.ok(phases['stage:submit'].samples >= 2, '每次 submit_segments 一份计时');
        assert.ok(phases['layer:render_document'].samples >= 3, '铺史 + 每笔提交 + 末段收尾');
        assert.ok(phases['stage:ensure_surface'].samples === 1, '表面建立仅首批一次');
        stage.destroy();
    });

    test('禁用态：同一生命周期 → snapshot 全零（零开销透传）', async () => {
        const { stage } = setupStage();
        assert.equal(probe_enabled(), false);
        assert.equal(await stage.begin([drawStroke()]), true);
        assert.equal(await stage.submit_segments([segItem(40)]), true);
        assert.equal(await stage.end([segItem(56)]), true);
        const snap = probe_snapshot();
        assert.equal(snap.enabled, false);
        assert.equal(snap.frames.total, 0);
        assert.deepEqual(snap.counts, {});
        assert.equal(snap.summary.cpuMs, null);
        stage.destroy();
    });

    test('P8：包络盒增长重放 → erase_replays/replay_sections 计数 + stage:replay 相位', async () => {
        // 大画布（4000px）：历史矩形摊销外扩（≥512px）盖不住远跳增长 → 强制一次重放
        const { stage } = setupStage(4000);
        probe_set_enabled(true);
        probe_reset();
        assert.equal(await stage.begin([drawStroke()]), true);
        assert.equal(await stage.submit_segments([segItem(40)]), true);     // 铺史 + 首段
        assert.equal(await stage.submit_segments([segItem(2000)]), true);   // 远跳 → 超出历史矩形 → 重放
        assert.equal(await stage.submit_segments([segItem(2050)]), true);   // 落在新历史矩形内 → 零重放
        assert.equal(await stage.end([segItem(2060)]), true);
        probe_frame_end();
        const snap = probe_snapshot();
        assert.ok('stage:replay' in snap.summary.phases, '缺少 phase: stage:replay');
        assert.equal(snap.counts.erase_replays.total, 1, 'stats.replays 的探针镜像（恰一次重放）');
        assert.ok(snap.counts.replay_sections.total >= 1, '重放区段数 > 0（历史 + 已提交段）');
        assert.equal(stage.stats.replays, 1, 'stage 自身统计与探针镜像一致');
        stage.destroy();
    });
});

// ==================== 7. overlay ====================

describe('overlay — DOM / 无 DOM', () => {
    /** 最小 document 替身：createElement 返回可挂载元素 */
    function installOverlayDom() {
        const children = [];
        const container = {
            children,
            appendChild(el) { children.push(el); el.parentNode = this; return el; },
            removeChild(el) {
                const i = children.indexOf(el);
                if (i >= 0) children.splice(i, 1);
                el.parentNode = null;
                return el;
            },
        };
        globalThis.document = {
            createElement(tag) {
                return {
                    tag, className: '', style: {}, attrs: {}, textContent: '', parentNode: null,
                    setAttribute(k, v) { this.attrs[k] = v; },
                };
            },
        };
        return container;
    }

    test('无 DOM 环境：install 安全返回 null（不抛错）', () => {
        const saved = globalThis.document;
        globalThis.document = undefined;
        try {
            probe_set_enabled(true);
            assert.equal(probe_install_overlay({ appendChild() {} }), null);
            assert.equal(probe_install_overlay(null), null);
            assert.equal(probe_remove_overlay(), false);
        } finally {
            globalThis.document = saved;
        }
    });

    test('有 DOM 环境：注入/移除幂等 + p50/p95 文本 + 禁用态拒装', () => {
        const saved = globalThis.document;
        const container = installOverlayDom();
        try {
            probe_set_enabled(true);
            probe_frame_begin();
            probe_mark('accumulate');
            probe_count('bytes_uploaded', 4096);
            probe_frame_end();

            const el = probe_install_overlay(container);
            assert.ok(el, '返回浮层元素');
            assert.equal(container.children.length, 1);
            assert.equal(probe_install_overlay(container), el, '重复安装幂等（同一元素）');
            assert.equal(container.children.length, 1, '不得产生第二个浮层');

            const text = el.textContent;
            assert.ok(text.includes('__VIEWSTAGE_PERF__'));
            assert.ok(text.includes('CPU ms') && text.includes('p50') && text.includes('p95'));
            assert.ok(text.includes('accumulate'), 'phase 拆解可见');
            assert.ok(text.includes('bytes_uploaded'), '计数可见');

            assert.equal(probe_remove_overlay(), true);
            assert.equal(container.children.length, 0, '移除后容器清空');
            assert.equal(probe_remove_overlay(), false, '重复移除幂等');

            probe_set_enabled(false);
            assert.equal(probe_install_overlay(container), null, '禁用态拒装');
            assert.equal(container.children.length, 0);
        } finally {
            globalThis.document = saved;
            probe_remove_overlay();
        }
    });
});

// ==================== 8. devtools 暴露 ====================

describe('window.__VIEWSTAGE_PERF__ 暴露', () => {
    test('形状完整 + 幂等赋值（同名不覆盖）', async () => {
        const api = globalThis.__VIEWSTAGE_PERF__;
        assert.ok(api, '模块加载即暴露');
        for (const k of ['enabled', 'set_enabled', 'mark', 'measure', 'measure_async', 'count',
            'frame_begin', 'frame_end', 'snapshot', 'reset', 'install_overlay', 'remove_overlay']) {
            assert.equal(typeof api[k], 'function', `__VIEWSTAGE_PERF__.${k} 应为函数`);
        }
        assert.equal(typeof api.gpu.active, 'function');
        assert.equal(typeof api.gpu.bind, 'function');
        assert.equal(api.enabled(), probe_enabled(), '暴露的是同一模块实例的状态');

        // 新实例（?idempotent=1）二次加载 top-level 不得覆盖已有同名对象
        globalThis.__VIEWSTAGE_PERF__ = { sentinel: true };
        try {
            const url = new URL('../../../src/modules/canvas/wgpu/wgpu-perf-probe.js?idempotent=1', import.meta.url).href;
            await import(url);
            assert.deepEqual(globalThis.__VIEWSTAGE_PERF__, { sentinel: true }, '不得覆盖同名');
        } finally {
            delete globalThis.__VIEWSTAGE_PERF__;
        }
    });
});

// ==================== 9. dev 頁面可解析 ====================

describe('src/dev-perf.html — 开发工具頁面', () => {
    test('module script 可被 node --check 解析（抽取 <script type="module">）', () => {
        const html = readFileSync(join(repoRoot, 'src', 'dev-perf.html'), 'utf8');
        const m = html.match(/<script type="module">([\s\S]*?)<\/script>/);
        assert.ok(m, 'dev-perf.html 应包含 module script');
        const tmp = join(tmpdir(), 'viewstage-dev-perf-script-check.mjs');
        writeFileSync(tmp, m[1], 'utf8');
        try {
            execFileSync(process.execPath, ['--check', tmp], { stdio: 'pipe' });
        } finally {
            rmSync(tmp, { force: true });
        }
        assert.ok(html.includes('wgpu-perf-probe.js'), '页面应导入探针模块');
        assert.ok(html.includes('fake-gpu.js'), '页面应导入与测试同款的 fake GPU');
    });

    test('页面输出「場景 × 指標」表所需的列（几何构建 ms / 上传字节 / draw / 缓冲区 / CPU p50/p95）', () => {
        const html = readFileSync(join(repoRoot, 'src', 'dev-perf.html'), 'utf8');
        for (const marker of ['几何构建', '上传字节', 'draw', '缓冲', 'p50', 'p95']) {
            assert.ok(html.includes(marker), `页面缺少指标列：${marker}`);
        }
    });
});
