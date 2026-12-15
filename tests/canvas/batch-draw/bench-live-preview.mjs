/**
 * tests/canvas/batch-draw/bench-live-preview.mjs
 *
 * 落笔（实时预览）热路径微基准 —— **非测试文件**（node --test 只拾取 *.test.js，
 * 本文件按需手动运行，不进 CI）。
 *
 * 运行：
 *   node --expose-gc tests/canvas/batch-draw/bench-live-preview.mjs
 *
 * 测绘对象（一次落笔 = 120 个 polyline 点，每点一次 flush，对齐真实输入采样：
 * main.js inputMove → main_save_stroke_point + batch_draw_create_command →
 * RAF → batch_draw_handle_flush → 预览桥 sink.submit_segments → WGPU 预览 stage：
 *
 *   L1 输入点   : main.js inputMove 热循环的逐字转写（main.js 无法在 Node import，
 *                转写正确性由 live-preview-wgpu.test.js 的源码契约测试守护）
 *   L2 入队     : batch_draw_create_command（命令池复用 + setup_schedule）
 *   L3 flush    : batch_draw_handle_flush 同步段（笔效宽度 / 段表构建 / dirty bounds）
 *   L4 预览桥   : main.js 预览桥 submit_segments 的逐字转写（recorded/forwarding/pending）
 *   L5 预览 stage: 真实 create_preview_stage + wgpu-renderer（fake GPU，几何构建是真 JS）
 *
 * 边界说明：L5 之后是 GPU 提交（本环境用 fake device，JS 侧只测到 renderer 的
 * 几何构建与 pass 编排；真实 GPU/驱动耗时不可测，交由探针代理的统计面）。
 *
 * 每一点的临时对象/数组数（解析式记账，运行时用计数器交叉验证）：
 *   L1 stroke.points.push({...})............ 1 对象/点
 *   L3 sinkItems = [前导].................... 1 数组/提交
 *   L3 item = {type,fromX,...,lineWidth}..... 1 对象/段
 *   L3 Promise.resolve(...) ................. 1 Promise/提交（L4 已内建 .catch 时）
 *   L5 build_stroke: points[]/storedWidths[]/stroke{} ... 3/段
 *   L5 lastSubmit = { items: slice(), stroke } .. 1 数组+1 对象+1 slice 数组/提交
 */

import { installBrowserEnv, installRafQueue, installNavigator } from '../../helpers/env.js';
import { createFakeAnnotationCanvas, createFakeGpu } from '../../helpers/fake-gpu.js';
import '../../helpers/browser-prelude.js';
import { create_preview_stage } from '../../../src/modules/canvas/wgpu/wgpu-annotation-layer.js';
import '../../../src/modules/canvas/batch-draw.js';

installBrowserEnv();

// ==================== 配置 ====================

const POINTS = 120;         // 一次落笔的采样点数
const STROKES = 20;         // 重复笔画数（计时稳定）
const WARMUP = 3;

// 预览提交合并上限：与 src/main.js 的 PREVIEW_SINK_BATCH 同值（K=3，测绘最优点）。
// 2026-12-15 起 batch-draw 只在 sink 声明 batching:K 时才走合并路径，故这里的
// 替身 sink 与真实预览桥（main.js main_get_preview_sink）保持同一份能力声明，
// 下方「实测（真合并路径）」行因此测的就是生产路径本身。
const BATCH_K = 3;

const now = () => performance.now();
const fmt = (ms) => (ms >= 1 ? ms.toFixed(3) + 'ms' : (ms * 1000).toFixed(1) + 'µs');

function baseConfig(extra = {}) {
    globalThis.window.DRAW_CONFIG = {
        annotationBackend: 'webgpu',
        canvasW: 1920, canvasH: 1080,
        baseDpr: 2, dprMin: 1, dprMax: 4, dprStep: 0.25, dynamicDprEnabled: true,
        penColor: '#3498db', penWidth: 5, eraserSize: 20, eraserShape: 'square',
        penEffectMode: 'off', penMinWidthRatio: 0.4,
        ellipseStrokeEnabled: false,
        screenW: 1920, screenH: 1080,
        ...extra,
    };
    globalThis.window.state = { scale: 1, canvasX: 0, canvasY: 0 };
    globalThis.window.strokeHistory = [];
}

let fake = null;
function installGpu() {
    fake = createFakeGpu();
    installNavigator({ gpu: fake.gpu });
    const log = fake.log;
    globalThis.document = {
        createElement(tag) {
            const c = createFakeAnnotationCanvas('webgpu', log);
            c.tag = tag; c.className = ''; c.parentNode = null;
            return c;
        },
    };
    const container = {
        children: [],
        appendChild(el) { this.children.push(el); el.parentNode = this; return el; return el; },
        removeChild(el) { const i = this.children.indexOf(el); if (i >= 0) this.children.splice(i, 1); el.parentNode = null; return el; },
    };
    return container;
}

// ==================== 被测骨架 ====================

/** 2d 上下文计数替身：只跑 JS 逻辑（不做真实光栅），用于隔离 Canvas2D overlay 的 JS 开销 */
function makeFastCtx(counter) {
    const ctx = {
        strokeStyle: '#000', fillStyle: '#000', lineWidth: 1,
        lineCap: 'butt', lineJoin: 'miter', globalCompositeOperation: 'source-over',
        globalAlpha: 1, imageSmoothingEnabled: false,
    };
    for (const n of ['beginPath', 'closePath', 'moveTo', 'lineTo', 'stroke', 'fill', 'arc',
        'clearRect', 'save', 'restore', 'setTransform', 'quadraticCurveTo']) {
        ctx[n] = () => { counter.calls++; };
    }
    return ctx;
}

function makeHarness({ withSink, penEffect, withTiles, container }) {
    baseConfig({ penEffectMode: penEffect });
    const m = globalThis.window.batchDrawManager;
    m.frameRateMode = 'adaptive';
    m.currentFps = 60;
    m.drawInterval = 1000 / 60;
    m.drawTimes.length = 0;
    m.commandCounts.length = 0;
    m.lastAdjustTime = -1e9;

    const counter = { calls: 0, sinkCalls: 0, segments: 0, arr: 0, stageSubmits: 0 };
    const ctx = makeFastCtx(counter);
    m._overlayCanvas = { width: 1920, height: 1080, style: { visibility: '' } };
    m._overlayCtx = ctx;
    m._overlayDpr = 1;
    m._overlayTransformScale = 0; m._overlayTransformX = 0; m._overlayTransformY = 0;
    m._tileRenderer = null;
    globalThis.window.get_pen_effect_mode = () => globalThis.window.DRAW_CONFIG.penEffectMode;

    globalThis.window.tileRenderer = withTiles ? {
        get_visible_keys: () => new Set(['t0', 't1', 't2', 't3']),
        tileInfos: [0, 1, 2, 3].map((i) => ({
            key: 't' + i, ctx: makeFastCtx(counter), dpr: 1,
            rect: { x: i * 480, y: 0, width: 480, height: 1080 },
        })),
        infos_for_segment: (x1, y1, x2, y2) => [{
            key: 't0', ctx: makeFastCtx(counter), dpr: 1,
            rect: { x: 0, y: 0, width: 480, height: 1080 },
        }],
    } : null;
    globalThis.window.__eraser = { renderEraseSegment: () => { counter.calls++; } };

    let sink = null;
    let bridge = null;
    if (withSink) {
        // main.js 预览桥的逐字转写（main.js:205-315）；stage 用真实实现（L5）
        const stage = create_preview_stage({
            container,
            getConfig: () => globalThis.window.DRAW_CONFIG,
            getState: () => globalThis.window.state,
            getStrokes: () => globalThis.window.strokeHistory || [],
            space: 'canvas',
        });
        bridge = {
            stage, recorded: [], pending: [], forwarding: false, beginning: false,
            get ready() { return this.forwarding && !!this.stage; },
            async begin() {
                const ok = await this.stage.begin([]);
                if (!ok) { this.forwarding = false; return false; }
                while (this.pending.length > 0) {
                    const items = this.pending.shift();
                    if (!(await this.stage.submit_segments(items))) return false;
                }
                this.forwarding = true;
                return true;
            },
            submit_segments(segments) {
                const items = Array.isArray(segments) ? segments : [];
                if (items.length === 0) return null;
                this.recorded.push(...items);
                if (this.forwarding && this.stage) {
                    // 与 main.js 预览桥同形：直接对 stage 的 Promise 挂一次 catch
                    const p = this.stage.submit_segments(items);
                    return (p && typeof p.catch === 'function') ? p.catch(() => false) : p;
                }
                this.pending.push(items);
                return null;
            },
            end(tail) {
                const tailItems = Array.isArray(tail) ? tail : [];
                this.forwarding = false;
                return Promise.resolve(this.stage.end(tailItems))
                    .catch(() => {})
                    .finally(() => { this.recorded.length = 0; this.pending.length = 0; });
            },
        };
        sink = {
            submits: [],
            unavailable: false,
            // 与真实预览桥（main.js）同一份能力声明 → batch-draw 走合并提交路径
            batching: BATCH_K,
            begin() { return bridge.begin(); },
            submit_segments(items) {
                counter.sinkCalls++; counter.arr++; counter.segments += items.length;
                this.submits.push(items);
                return bridge.submit_segments(items);
            },
            end(tail) { return bridge.end(tail); },
            bridge,
        };
    }
    return { m, sink, counter, ctx, bridge };
}

/**
 * 一次落笔。phase 计时：
 *   start  = set_preview_sink + 预览桥 begin（每笔一次：stage 表面重建 + 历史合成）
 *   L1     = 输入点（main.js inputMove 热循环逐字转写）
 *   L2     = create_command
 *   L3     = RAF → handle_flush（同步段）
 *   end    = handle_end（末段收尾 + sink 卸载）
 */
async function runStroke(h, opts = {}) {
    const { m, sink } = h;
    const raf = installRafQueue();
    const t = { start: 0, input: 0, enqueue: 0, flush: 0, end: 0 };
    const counts = { sinkCalls: 0, stageSubmits: 0, arr: 0, segments: 0 };

    const ts0 = now();
    if (sink) {
        m.set_preview_sink(sink);
        await sink.begin();                 // main_install_preview_sink → sink.begin()
    } else {
        m.set_preview_sink(null);
    }
    m.batch_draw_init_start();
    t.start = now() - ts0;

    const sinkCalls0 = h.counter.sinkCalls;
    const sinkSubmits0 = sink ? sink.submits.length : 0;
    const stageSubmits0 = sink ? sink.bridge.stage.stats.submits : 0;

    // main.js 的 state.currentStroke（L1 逐字转写所需最小字段）
    const stroke = {
        type: opts.type || 'draw',
        points: [], color: '#3498db', lineWidth: 5, eraserSize: 20,
        bounds: { minX: Infinity, minY: Infinity, maxX: -Infinity, maxY: -Infinity },
        variableWidths: [],
    };
    const state = globalThis.window.state;
    const cached = {
        type: stroke.type, color: '#3498db', lineWidth: 5,
        invScale: 1 / Math.max(0.001, state.scale || 1),
    };

    let lx = 40, ly = 200;
    for (let i = 0; i < POINTS; i++) {
        const x = lx + 7 + (i % 5);
        const y = ly + 3 + (i % 3) * 1.5;

        // ---- L1: main.js:1709-1733 inputMove 热循环（逐字转写）----
        const a = now();
        const bounds = stroke.bounds;                 // main_save_stroke_point 主体
        if (x < bounds.minX) bounds.minX = x;
        if (y < bounds.minY) bounds.minY = y;
        if (x > bounds.maxX) bounds.maxX = x;
        if (y > bounds.maxY) bounds.maxY = y;
        let currentWidth = stroke.lineWidth;
        const currentScale = Math.max(0.001, state.scale || 1);   // main_fetch_safe_scale
        if (stroke.type === 'draw') currentWidth = globalThis.window.DRAW_CONFIG.penWidth / currentScale;
        stroke.variableWidths.push(currentWidth);
        stroke.points.push({ fromX: lx, fromY: ly, toX: x, toY: y });
        t.input += now() - a;

        // ---- L2: main.js:1723-1729 ----
        const b = now();
        m.lastDrawTime = performance.now();
        m.batch_draw_create_command(cached.type, lx, ly, x, y, cached.color, cached.lineWidth);
        t.enqueue += now() - b;

        // ---- L3: RAF → handle_flush ----
        const c = now();
        raf.flush();
        t.flush += now() - c;

        lx = x; ly = y;
    }

    // ---- 落笔收尾（main_submit_stroke → handle_end）----
    const d = now();
    m.batch_draw_handle_flush();
    const endRet = m.batch_draw_handle_end();
    t.end = now() - d;
    m.batch_draw_delete_all();

    counts.sinkCalls = h.counter.sinkCalls - sinkCalls0;
    counts.stageSubmits = sink ? sink.bridge.stage.stats.submits - stageSubmits0 : 0;
    counts.submitsThisStroke = sink ? sink.submits.length - sinkSubmits0 : 0;
    // 段数：本笔 sink 提交的 items 总数（前导节点计入）
    counts.segments = sink ? sink.submits.reduce((a, b) => a + b.length, 0) - (sinkSubmits0 ? 0 : 0) : 0;
    counts.segments = sink ? sink.submits.slice(sinkSubmits0).reduce((a, b) => a + b.length, 0) : 0;
    return { t, counts, endRet };
}

async function measure(name, opts) {
    const container = installGpu();
    for (let i = 0; i < WARMUP; i++) {
        const h = makeHarness({ ...opts, container });
        const r = await runStroke(h, opts);
        if (r.endRet && typeof r.endRet.then === 'function') await r.endRet;
    }
    const h = makeHarness({ ...opts, container });
    const perFlush = [], perStroke = [];
    let agg = null;
    for (let s = 0; s < STROKES; s++) {
        const t0 = now();
        const r = await runStroke(h, opts);
        if (r.endRet && typeof r.endRet.then === 'function') await r.endRet;
        perStroke.push(now() - t0);
        perFlush.push(r.t.flush);
        agg = r;
    }
    const total = perStroke.reduce((a, b) => a + b, 0) / perStroke.length;
    const flushes = agg.counts.sinkCalls || POINTS;
    const segments = agg.counts.segments;
    const sinkCalls = agg.counts.sinkCalls;
    console.log(
        name.padEnd(30),
        '笔画/' + fmt(total).padStart(10),
        ' flush/' + fmt(agg.t.flush).padStart(10),
        ' 提交/' + String(sinkCalls).padStart(4),
        ' stage提交/' + String(agg.counts.stageSubmits).padStart(4),
        ' 段/提交/' + (sinkCalls ? (segments / sinkCalls).toFixed(2) : '0.00')
    );
    return { name, total, flush: agg.t.flush, sinkCalls: agg.counts.sinkCalls, stageSubmits: agg.counts.stageSubmits };
}

// ==================== 场景 ====================

console.log('\n===== 落笔热路径测绘（%d 点/笔 × %d 笔，每点一次 flush）=====\n', POINTS, STROKES);

const results = [];
results.push(await measure('sink(WGPU预览)·笔效 off', { withSink: true, penEffect: 'off', withTiles: false }));
results.push(await measure('sink(WGPU预览)·笔效 full', { withSink: true, penEffect: 'full', withTiles: false }));
results.push(await measure('sink(WGPU预览)·笔效 limited', { withSink: true, penEffect: 'limited', withTiles: false }));
results.push(await measure('sink·擦除(4 瓦片替身)', { withSink: true, penEffect: 'off', withTiles: true, type: 'erase' }));
results.push(await measure('无 sink(Canvas2D overlay)', { withSink: false, penEffect: 'off', withTiles: false }));
results.push(await measure('无 sink·擦除(4 瓦片替身)', { withSink: false, penEffect: 'off', withTiles: true, type: 'erase' }));

console.log('\n注1：`flush` = RAF→handle_flush 同步段（笔效/段表/dirty bounds + sink.submit_segments 调用）；');
console.log('     L1（输入点）/L4（预览桥）/L5（预览 stage）另计，见下方分解。');
console.log('注2：`提交`= batch-draw→预览桥 次数；`stage提交`= 预览桥→预览 surface 次数（含 begin 补放）。');

// ==================== 阶段分解 ====================

async function phaseBreakdown(opts, label) {
    const container = installGpu();
    const h = makeHarness({ ...opts, container });
    const m = h.m;
    const orig = m.batch_draw_handle_flush.bind(m);
    let acc = 0, n = 0, maxMs = 0;
    m.batch_draw_handle_flush = function () {
        const t0 = now();
        orig();
        const dt = now() - t0;
        acc += dt; n++; if (dt > maxMs) maxMs = dt;
    };
    for (let i = 0; i < WARMUP; i++) {
        const r = await runStroke(h, opts);
        if (r.endRet && typeof r.endRet.then === 'function') await r.endRet;
    }
    acc = 0; n = 0; maxMs = 0;
    const t0 = now();
    const r = await runStroke(h, opts);
    if (r.endRet && typeof r.endRet.then === 'function') await r.endRet;
    const total = now() - t0;
    console.log('\n----- 阶段分解（%s）-----', label);
    console.log('  笔画起点(安装 sink+begin+init_start)', fmt(r.t.start));
    console.log('  L1 输入点×%d'.replace('%d', String(POINTS)).padEnd(34), fmt(r.t.input), '(', fmt(r.t.input / POINTS), '/点 )');
    console.log('  L2 create_command×%d'.replace('%d', String(POINTS)).padEnd(34), fmt(r.t.enqueue), '(', fmt(r.t.enqueue / POINTS), '/点 )');
    console.log('  L3 RAF→flush×%d'.replace('%d', String(POINTS)).padEnd(34), fmt(acc), '(', fmt(acc / n), '/flush, 峰值', fmt(maxMs), ')');
    console.log('  落笔收尾 handle_end'.padEnd(34), fmt(r.t.end));
    console.log('  笔画总计（含异步 L4/L5）'.padEnd(34), fmt(total),
        '= 同步', fmt(r.t.input + r.t.enqueue + acc + r.t.end),
        '+ 异步', fmt(total - r.t.input - r.t.enqueue - acc - r.t.end));
    return { input: r.t.input, enqueue: r.t.enqueue, flush: acc, end: r.t.end, total, n };
}

const K_ROW = {};
K_ROW.before = await phaseBreakdown({ withSink: true, penEffect: 'off', withTiles: false }, 'sink(WGPU预览)·笔效 off');

// ==================== K 点合并提交 ====================

console.log('\n----- K 点合并一次提交（对比每点一提交）-----');
{
    const container = installGpu();
    const h = makeHarness({ withSink: true, penEffect: 'off', withTiles: false, container });
    const m = h.m;
    const raf = installRafQueue();
    const rows = [];
    // A. 模拟口径（P3 原表）：关闭合并（batching=0），由手动 flush 节奏决定提交次数
    h.sink.batching = 0;
    for (const K of [1, 2, 3, 4]) {
        const runOne = async () => {
            m.set_preview_sink(h.sink);
            m._previewSink = h.sink;
            if (!h.sink.bridge.forwarding) await h.sink.begin();
            m.batch_draw_init_start();
            for (let p = 0; p < POINTS; p++) {
                m.lastDrawTime = performance.now();
                m.batch_draw_create_command('draw', p * 7, 200, p * 7 + 7, 203, '#3498db', 5);
                if ((p + 1) % K === 0 || p === POINTS - 1) raf.flush();
            }
            m.batch_draw_handle_flush();
            const ret = m.batch_draw_handle_end();
            if (ret && ret.then) await ret;
            m.batch_draw_delete_all();
        };
        for (let i = 0; i < WARMUP; i++) await runOne();
        h.sink.submits.length = 0;
        const t0 = now();
        await runOne();
        const total = now() - t0;
        rows.push({ K, total, submits: h.sink.submits.length, mode: '模拟' });
    }

    // B. 实测口径：sink 声明 batching:K，走 batch-draw 真合并路径；输入节奏保持
    //    「每点一次 flush」（= 真实 inputMove → RAF），提交次数由合并逻辑自行决定。
    //    这才是生产路径（main.js 预览桥 batching = PREVIEW_SINK_BATCH = 3）
    const hReal = makeHarness({ withSink: true, penEffect: 'off', withTiles: false, container });
    const mReal = hReal.m;
    const rafReal = installRafQueue();
    for (const K of [1, 2, 3, 4]) {
        const runOne = async () => {
            hReal.sink.batching = K;                       // 能力协商（重新入链）
            mReal.set_preview_sink(hReal.sink);
            if (!hReal.sink.bridge.forwarding) await hReal.sink.begin();
            mReal.batch_draw_init_start();
            for (let p = 0; p < POINTS; p++) {
                mReal.lastDrawTime = performance.now();
                mReal.batch_draw_create_command('draw', p * 7, 200, p * 7 + 7, 203, '#3498db', 5);
                rafReal.flush();                           // 每点一次 flush
            }
            mReal.batch_draw_handle_flush();
            const ret = mReal.batch_draw_handle_end();
            if (ret && ret.then) await ret;
            mReal.batch_draw_delete_all();
        };
        for (let i = 0; i < WARMUP; i++) await runOne();
        hReal.sink.submits.length = 0;
        const t0 = now();
        await runOne();
        const total = now() - t0;
        rows.push({ K, total, submits: hReal.sink.submits.length, mode: '实测' });
    }

    for (const r of rows) {
        console.log(
            ('  K=' + r.K + ' ' + r.mode).padEnd(14),
            '笔画/' + fmt(r.total).padStart(10),
            '  sink提交/' + String(r.submits).padStart(4),
            '  额外预览Latency/' + (r.K > 1 ? (r.K - 1) + '点' : '0')
        );
    }
    const k1 = rows.find((r) => r.mode === '实测' && r.K === 1);
    const k3 = rows.find((r) => r.mode === '实测' && r.K === 3);
    if (k1 && k3) {
        console.log(
            ('  实测 K=3 vs K=1').padEnd(14),
            '提交 ' + k1.submits + '→' + k3.submits + '（' + ((1 - k3.submits / k1.submits) * 100).toFixed(0) + '%↓）',
            ' 每笔 ' + ((1 - k3.total / k1.total) * 100).toFixed(0) + '%↓'
        );
    }
}
console.log('');

// ==================== 单操作微基准（flush 内部归因） ====================

console.log('----- 单操作 ns/op（V8 微基准，用于归因每 flush 的 1-2µs）-----');
{
    const N = 2_000_000;
    const p = Promise.resolve(true);
    const arr = [];
    const obj = {};
    const box = { x: 0, y: 0, x2: 0, y2: 0 };
    const m = globalThis.window.batchDrawManager;
    globalThis.window.get_pen_effect_mode = () => globalThis.window.DRAW_CONFIG.penEffectMode;

    const bench = (name, fn, n = N) => {
        for (let i = 0; i < 100000; i++) fn(i);          // 预热（JIT）
        const t0 = now();
        for (let i = 0; i < n; i++) fn(i);
        const dt = (now() - t0) / n;
        console.log('  ' + name.padEnd(46) + (dt * 1e6).toFixed(1).padStart(8) + ' ns');
        return dt;
    };

    const ops = [];
    ops.push(['performance.now()', () => performance.now()]);
    ops.push(['window.get_pen_effect_mode() 读+调', () => globalThis.window.get_pen_effect_mode()]);
    ops.push(['数组分配 [x]', () => [obj]]);
    ops.push(['对象分配 {type,fromX,...,lineWidth}', () => ({ type: 'draw', fromX: 1, fromY: 2, toX: 3, toY: 4, color: '#3498db', lineWidth: 5 })]);
    ops.push(['arr.push(v)（池化 pendingCommands）', () => { arr.push(1); if (arr.length > 32) arr.length = 0; }]);
    ops.push(['arr.push(v)（_storedWidths 增长）', () => { arr.push(1); if (arr.length > 4096) arr.length = 0; }]);
    ops.push(['Promise.resolve(p).catch(cb)', () => { Promise.resolve(p).catch(() => {}); }]);
    ops.push(['p.catch(cb)（直接挂，省 Promise.resolve）', () => { p.catch(() => {}); }]);
    ops.push(['p（直接返回，不挂 catch）', () => p]);
    ops.push(['getter this.is_adaptive', () => m.is_adaptive]);
    ops.push(['batch_draw_calc_adjust_fps 冷却早退', () => m.batch_draw_calc_adjust_fps(1, 1)]);
    ops.push(['dirty bounds 更新（已有 box）', () => {
        const hw = 2.5;
        const minX = 1 - hw, maxX = 1 + hw, minY = 2 - hw, maxY = 2 + hw;
        if (minX < box.x) box.x = minX;
        if (minY < box.y) box.y = minY;
        if (maxX > box.x2) box.x2 = maxX;
        if (maxY > box.y2) box.y2 = maxY;
    }]);
    ops.push(['dirty bounds 首段（新建对象）', () => ({ x: 1, y: 2, x2: 3, y2: 4 })]);
    ops.push(['对象池复用写 8 字段', () => {
        obj.type = 'draw'; obj.fromX = 1; obj.fromY = 2; obj.toX = 3;
        obj.toY = 4; obj.color = '#3498db'; obj.lineWidth = 5; obj.rawWidth = false;
    }]);
    const total = ops.reduce((a, [nm, fn]) => a + bench(nm, fn), 0);
    console.log('  ' + '—'.repeat(46));
    console.log('  ' + '合计（每条路径各一次）'.padEnd(46) + (total * 1e6).toFixed(1).padStart(8) + ' ns');
}