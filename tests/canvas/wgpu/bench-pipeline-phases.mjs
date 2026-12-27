#!/usr/bin/env node
/**
 * tests/canvas/wgpu/bench-pipeline-phases.mjs
 *
 * WGPU 批注管线「分环节 CPU 基线」基准（fake GPU；**非测试文件**，node --test
 * 只拾取 *.test.js，本文件按需手动运行，不进 CI）。
 *
 * 与 bench/bench-node.mjs（108 例语料 × 事件模型）互补：本脚本按**管线环节**
 * 拆分成本，回答「每个环节各花多少 ms、随历史规模怎么缩放」：
 *
 *   A. 几何层微基准（纯函数）：build_stroke_geometry 各 fixture × cap/join/笔效
 *      变体；expand_triangle_strip（仅发射趟）与整函数的差值 ≈ 采样+规划+两趟开销。
 *   B. 驻留文档管线（fake GPU renderer）：append / noop / undo / midedit（整表
 *      重镶嵌）/ view-dpr（表面失效全量重绘）/ cull（画布外剔除）× N∈{100,300,800}。
 *      每次重复都新建渲染器 + warmup（事件前历史落表面），测「事件后」单次提交。
 *   C. 预览 stage 生命周期（fake GPU）：begin / 20×submit_segments / end，
 *      draw（不铺历史）vs erase（铺历史 + 增长重放）× 历史规模。
 *   D. 接入层决策开销：render_all（含 split_stroke_runs + resolve + stats）vs
 *      直接 render_document（同 opts）——每重复新建环境，保证测的是 append 而非 noop。
 *   E. 探针开销量化：同一事件 probe on/off 的墙钟差 + 提交形状逐位一致校验。
 *
 * 时序纪律：每环节内层重复取中位数；整脚本外层重复 --reps 次（默认 3），
 * 报告「中位数的中位数」+ 跨轮离散（min..max of medians）。机器可能有并行负载，
 * 单轮数字不可信，以跨轮中位数为准。
 *
 * 运行：
 *   node tests/canvas/wgpu/bench-pipeline-phases.mjs [--reps 3] [--filter A|B|C|D|E] [--json out.json]
 *
 * 注意：fake GPU 不做光栅化/上传/纹理分配的真实成本；本脚本只测 **CPU 侧 JS 路径**
 * （几何构建、LCP 同步、区间/剔除、编码编排、接入层决策）。真实 GPU 成本
 * （draw/composite/present、writeBuffer 搬运、纹理创建、WGSL 编译、ResizeBuffers、
 * timestamp-query）需在 dev-perf.html / gpu-workload.mjs 真机跑（见报告）。
 */
import { writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { installBrowserEnv, installNavigator } from '../../helpers/env.js';
import { createFakeAnnotationCanvas, createFakeGpu } from '../../helpers/fake-gpu.js';
import { build_stroke_geometry, expand_triangle_strip } from '../../../src/modules/canvas/wgpu/wgpu-stroke-geometry.js';
import { create_wgpu_renderer } from '../../../src/modules/canvas/wgpu/wgpu-renderer.js';
import { create_wgpu_integration } from '../../../src/modules/canvas/wgpu/wgpu-integration.js';
import { create_preview_stage } from '../../../src/modules/canvas/wgpu/wgpu-annotation-layer.js';
import {
    probe_reset, probe_set_enabled, probe_snapshot,
} from '../../../src/modules/canvas/wgpu/wgpu-perf-probe.js';

// ==================== CLI ====================

function parseArgs(argv) {
    const args = { reps: 3, filter: null, json: null, help: false };
    for (let i = 0; i < argv.length; i++) {
        const a = argv[i];
        if (a === '--reps') args.reps = Math.max(1, parseInt(argv[++i] || '3', 10) || 3);
        else if (a === '--filter') args.filter = argv[++i] || null;
        else if (a === '--json') args.json = argv[++i] || null;
        else if (a === '--help' || a === '-h') args.help = true;
        else { console.error(`未知参数：${a}`); args.help = true; }
    }
    return args;
}

const ARGS = parseArgs(process.argv.slice(2));
if (ARGS.help) {
    console.log('用法：node tests/canvas/wgpu/bench-pipeline-phases.mjs [--reps 3] [--filter A|B|C|D|E] [--json out.json]');
    process.exit(0);
}

installBrowserEnv();

// ==================== 计时 / 统计 ====================

const hr = () => process.hrtime.bigint();
const ms = (t0) => Number(hr() - t0) / 1e6;

function median(values) {
    if (!values.length) return 0;
    const s = [...values].sort((a, b) => a - b);
    const mid = Math.floor(s.length / 2);
    return s.length % 2 ? s[mid] : (s[mid - 1] + s[mid]) / 2;
}
function pctl(sorted, p) {
    const n = sorted.length;
    if (!n) return 0;
    const idx = p * (n - 1);
    const lo = Math.floor(idx), hi = Math.ceil(idx);
    return sorted[lo] + (sorted[hi] - sorted[lo]) * (idx - lo);
}
function summarize(values) {
    const s = [...values].sort((a, b) => a - b);
    return { med: median(s), min: s[0], p95: pctl(s, 0.95), max: s[s.length - 1], n: s.length };
}

const fmt = (v) => (typeof v === 'number' && Number.isFinite(v)
    ? (v >= 1 ? `${v.toFixed(2)}ms` : `${(v * 1000).toFixed(1)}µs`) : '-');
const pad = (s, n) => (String(s).length >= n ? String(s) : String(s) + ' '.repeat(n - String(s).length));
const padL = (s, n) => (String(s).length >= n ? String(s) : ' '.repeat(n - String(s).length) + String(s));

const RESULTS = [];   // { section, scenario, samples, medians, note }

function record(section, scenario, samples, note = '') {
    RESULTS.push({ section, scenario, samples, medians: null, note });
}

// ==================== 确定性 fixture（LCG，与 perf 测试同款） ====================

function lcg(seed) {
    let s = seed >>> 0;
    return () => { s = (Math.imul(s, 1664525) + 1013904223) >>> 0; return s / 4294967296; };
}

const straightStroke = (n, step = 8, w = 6) => ({
    type: 'draw', color: '#3498db', lineWidth: w,
    points: Array.from({ length: n }, (_, i) => ({ fromX: i * step, fromY: 0, toX: (i + 1) * step, toY: 0 })),
});
const smoothStroke = (n, step = 4, amp = 30, w = 5) => ({
    type: 'draw', color: '#e67e22', lineWidth: w,
    points: Array.from({ length: n }, (_, i) => {
        const a = i * 0.05;
        return { fromX: i * step, fromY: amp * Math.sin(a), toX: (i + 1) * step, toY: amp * Math.sin(a + 0.05) };
    }),
});
const hairpinStroke = (n, len = 9, w = 8) => {
    const pts = [];
    let x = 0, y = 0;
    for (let i = 0; i < n; i++) {
        const nx = i % 2 === 0 ? x + len : x;
        const ny = i % 2 === 0 ? y : y + len;
        pts.push({ fromX: x, fromY: y, toX: nx, toY: ny });
        x = nx; y = ny;
    }
    return { type: 'draw', color: '#2ecc71', lineWidth: w, points: pts };
};
const typicalPageStrokes = (strokes = 300, pts = 30) => {
    const r = lcg(0x5EED);
    return Array.from({ length: strokes }, (_, k) => {
        const ox = (k % 20) * 40 + r() * 5;
        const oy = Math.floor(k / 20) * 40 + r() * 5;
        const w = 4 + (k % 5);
        const color = ['#3498db', '#e74c3c', '#2ecc71', '#f39c12', '#9b59b6'][k % 5];
        return {
            type: 'draw', color, lineWidth: w,
            points: Array.from({ length: pts }, (_, i) => {
                let px = ox + i * 3 + 6 * Math.sin(i * 0.4 + k);
                let py = oy + i * 3 + 6 * Math.cos(i * 0.35 + k);
                if (i % 9 === 7) { px += 12; py -= 12; }
                return { fromX: px, fromY: py, toX: px + 3, toY: py + 3 };
            }),
        };
    });
};
const singlePointStrokes = (n) => Array.from({ length: n }, (_, k) => ({
    type: 'draw', color: '#3498db', lineWidth: 5,
    points: [{ fromX: (k % 40) * 10, fromY: Math.floor(k / 40) * 10, toX: (k % 40) * 10, toY: Math.floor(k / 40) * 10 }],
}));
const eraseStrokes = (n, pts = 30) => Array.from({ length: n }, (_, k) => ({
    type: 'erase', eraserSize: 20,
    points: Array.from({ length: pts }, (_, i) => ({
        fromX: (k % 15) * 60 + i * 3, fromY: Math.floor(k / 15) * 60 + 4 * Math.sin(i * 0.5),
        toX: (k % 15) * 60 + (i + 1) * 3, toY: Math.floor(k / 15) * 60 + 4 * Math.sin((i + 1) * 0.5),
    })),
}));
const variableWidthStrokes = (n = 20, pts = 30) => Array.from({ length: n }, (_, k) => ({
    type: 'draw', color: '#1abc9c', lineWidth: 8,
    storedWidths: Array.from({ length: pts }, (_, i) => 2 + 12 * Math.abs(Math.sin(i * 0.3 + k * 0.7))),
    points: smoothStroke(pts, 4, 24, 8).points.map((p) => ({ ...p })),
}));
/** 马拉松单笔（2000 点） */
const marathonStroke = (n = 2000) => ({
    type: 'draw', color: '#3498db', lineWidth: 5,
    points: Array.from({ length: n }, (_, i) => ({
        fromX: (i % 500) * 3.5, fromY: Math.floor(i / 500) * 120 + 20 * Math.sin(i * 0.05),
        toX: ((i + 1) % 500) * 3.5, toY: Math.floor((i + 1) / 500) * 120 + 20 * Math.sin((i + 1) * 0.05),
    })),
});

const ROUND = { lineCap: 'round', lineJoin: 'round' };
const FLAT = { lineCap: 'butt', lineJoin: 'bevel' };

/** 画布尺寸（B/C/D 共用） */
const CW = 1920, CH = 1080;

/**
 * 历史笔画（N 笔 × 30 点）：网格布局**全部落在画布内**（48 列 × 40px 行距，
 * N=800 时 y ≤ 645 < 1080）；cullOut=true 时偶数索引笔平移到画布外（x+5000）。
 */
function history(n, cullOut = false) {
    const r = lcg(0xC0FFEE);
    return Array.from({ length: n }, (_, k) => {
        const ox = (k % 48) * 40 + r() * 5;
        const oy = Math.floor(k / 48) * 40 + r() * 5;
        const w = 4 + (k % 5);
        const color = ['#3498db', '#e74c3c', '#2ecc71', '#f39c12', '#9b59b6'][k % 5];
        const shift = (cullOut && k % 2 === 0) ? 5000 : 0;
        return {
            type: 'draw', color, lineWidth: w,
            points: Array.from({ length: 30 }, (_, i) => {
                let px = ox + i * 3 + 6 * Math.sin(i * 0.4 + k) + shift;
                let py = oy + i * 3 + 6 * Math.cos(i * 0.35 + k);
                if (i % 9 === 7) { px += 12; py -= 12; }
                return { fromX: px, fromY: py, toX: px + 3, toY: py + 3 };
            }),
        };
    });
}

// ==================== document / navigator 替身 ====================

globalThis.document = {
    createElement(tag) {
        const canvas = createFakeAnnotationCanvas('webgpu', []);
        canvas.tag = tag;
        canvas.className = '';
        canvas.parentNode = null;
        return canvas;
    },
};

/** 新 fake GPU + navigator 注入（每次调用都换设备） */
function freshGpu() {
    const fake = createFakeGpu();
    installNavigator({ gpu: fake.gpu, devicePixelRatio: 1 });
    return fake;
}

/** 新渲染器（1920×1080 @dpr1） */
async function freshRenderer() {
    const fake = freshGpu();
    const canvas = createFakeAnnotationCanvas('webgpu', fake.log);
    const renderer = create_wgpu_renderer(canvas);
    if (!(await renderer.init())) throw new Error('renderer.init() 失败');
    renderer.resize(CW, CH, 1);
    return { fake, canvas, renderer };
}

/** 与 wgpu-integration.geometry_options 同形的渲染选项 */
function renderOpts() {
    return {
        penEffectMode: 'off', penMinWidthRatio: 0.4, penWidth: 5, eraserSize: 20,
        penColor: '#3498db', scale: 1, offsetX: 0, offsetY: 0,
    };
}

function drawConfig() {
    return {
        annotationBackend: 'webgpu', canvasW: CW, canvasH: CH,
        baseDpr: 1, dprMin: 1, dprMax: 4, dprStep: 0.25, dynamicDprEnabled: true,
        penColor: '#3498db', penWidth: 5, eraserSize: 20,
        penEffectMode: 'off', penMinWidthRatio: 0.4,
    };
}

function makeContainer() {
    return {
        children: [],
        appendChild(el) { this.children.push(el); el.parentNode = this; return el; },
        removeChild(el) { const i = this.children.indexOf(el); if (i >= 0) this.children.splice(i, 1); el.parentNode = null; },
    };
}

/** 探针 ring 内 phase 总和 */
function phaseSum(snapshot, name) {
    let sum = 0;
    for (const frame of snapshot.ring || []) sum += (frame.phases && frame.phases[name]) || 0;
    return sum;
}
function countOf(snapshot, name) {
    const e = snapshot.counts && snapshot.counts[name];
    return e ? e.total : 0;
}

/** fake log 的「提交形状」签名（用于探针 on/off 行为一致性校验） */
function submitShape(fake) {
    return fake.log.map((e) => e.join('|')).join('\n');
}

// ==================== A. 几何层微基准 ====================

const GEOM_FIXTURES = {
    'straight-200': () => [straightStroke(200)],
    'smooth-240': () => [smoothStroke(240)],
    'hairpin-120': () => [hairpinStroke(120)],
    'page-300x30': () => typicalPageStrokes(),
    'dot-1000': () => singlePointStrokes(1000),
    'erase-200': () => eraseStrokes(200),
    'variable-width': () => variableWidthStrokes(),
    'marathon-2000': () => [marathonStroke(2000)],
};

function benchGeom(name, build, opts, rounds = 15) {
    const strokes = build();
    const samples = [];
    for (let i = 0; i < rounds; i++) {
        const t0 = hr();
        build_stroke_geometry(strokes, opts);
        samples.push(ms(t0));
    }
    const g = build_stroke_geometry(strokes, opts);
    const grp = g.draw || g.erase;
    const pen = opts.penEffectMode && opts.penEffectMode !== 'off' ? ` pen=${opts.penEffectMode}` : '';
    record('A', `${name} [${opts.lineCap}/${opts.lineJoin}${pen}]`, samples,
        `samples=${grp.sampleCount} verts=${grp.vertexCount} tris=${grp.triangleCount}`);
}

async function runSectionA() {
    console.log('\n===== A. 几何层微基准（build_stroke_geometry，纯 CPU；内层 15 轮取中位）=====');
    for (const [name, build] of Object.entries(GEOM_FIXTURES)) {
        benchGeom(name, build, ROUND);
    }
    // cap/join 变体：量化 round 帽/扇形的放大代价
    benchGeom('smooth-240', () => [smoothStroke(240)], FLAT);
    benchGeom('page-300x30', () => typicalPageStrokes(), FLAT);
    benchGeom('dot-1000', () => singlePointStrokes(1000), FLAT);
    // 笔效路径
    benchGeom('page-300x30', () => typicalPageStrokes(), { ...ROUND, penEffectMode: 'full' });
    benchGeom('smooth-240', () => [smoothStroke(240)], { ...ROUND, penEffectMode: 'full' });

    // 发射趟单独 vs 整函数：**逐笔**展开（与 wgpu-geometry-perf.test.js 同约定，
    // 但拼接成单条带会在 299 个笔间边界产生伪拐角扇形，不可比——实测 376862 ≠
    // 367802）。逐笔 expand（原始条带 + ROUND）≈ build 的发射趟 + 单次规划；
    // 差值（整函数 − 本项）≈ 计数趟规划 + 宽度/采样 + 合并分配。
    {
        const strokes = typicalPageStrokes();
        const strips = strokes.map((s) => {
            const g = build_stroke_geometry([s], { penEffectMode: 'off', lineCap: 'butt', lineJoin: 'bevel' }).draw;
            const strip = [];
            for (let i = 0; i < g.sampleCount; i++) {
                strip.push({ x: g.positions[i * 4], y: g.positions[i * 4 + 1], w: g.lineWidths[i * 2] });
            }
            return strip;
        });
        let expandedTotal = 0;
        const samples = [];
        for (let i = 0; i < 15; i++) {
            const t0 = hr();
            expandedTotal = 0;
            for (let k = 0; k < strips.length; k++) {
                expandedTotal += expand_triangle_strip(strips[k], 0xff3498db, ROUND).sampleCount;
            }
            samples.push(ms(t0));
        }
        record('A', 'page-300x30 per-stroke expand（发射+单次规划）', samples,
            `expanded=${expandedTotal}（应与整函数 samples=367802 一致）`);
    }
}

// ==================== B. 驻留文档管线（fake GPU） ====================

/**
 * 一个 B 场景：新建渲染器 → warmup（渲染事件前历史）→ 测事件。
 */
async function scenarioB(kind, n, cullOut = false, dprAfter = 1) {
    const { fake, renderer } = await freshRenderer();
    const hist = history(n, cullOut);
    const opts = renderOpts();
    // warmup：事件前历史落到表面（稳态）
    probe_reset();
    await renderer.render_document(hist, opts);

    // 事件构造
    let after = hist;
    let resizeToDpr = 1;
    if (kind === 'append') {
        after = [...hist, smoothStroke(30, 4, 20, 5)];
    } else if (kind === 'undo') {
        after = hist.slice(0, -1);
    } else if (kind === 'midedit') {
        after = hist.map((s, i) => {
            if (i !== Math.floor(n / 2)) return s;
            const pts = s.points.map((p) => ({ ...p }));
            pts[pts.length - 1].toX += 7;   // 末点改写 → 签名变化 → 整表重建
            return { ...s, points: pts };
        });
    } else if (kind === 'view') {
        after = hist;
        resizeToDpr = dprAfter;
    }
    // noop：after === hist（同一数组，真实调用形态）

    probe_reset();
    const t0 = hr();
    if (resizeToDpr !== 1) renderer.resize(CW, CH, resizeToDpr);
    const ok = await renderer.render_document(after, opts);
    const wall = ms(t0);
    const snap = probe_snapshot();
    const statsAfter = renderer.document_stats();
    const shape = submitShape(fake);
    renderer.destroy();
    if (!ok) throw new Error(`render_document 失败（${kind}）`);
    return {
        wall, shape,
        geometry: phaseSum(snap, 'geometry_build'),
        sync: phaseSum(snap, 'resident_sync'),
        accumulate: phaseSum(snap, 'accumulate'),
        composite: phaseSum(snap, 'composite'),
        submit: phaseSum(snap, 'submit'),
        delta: statsAfter.lastDelta,
        uploadBytes: statsAfter.lastUploadBytes,
        ranges: statsAfter.ranges,
        culled: statsAfter.culledSections,
        visible: statsAfter.visibleSections,
        draws: countOf(snap, 'draw_indexed_calls'),
        submits: countOf(snap, 'submits'),
        buffers: countOf(snap, 'buffers_created'),
        passes: countOf(snap, 'render_passes'),
    };
}

async function runScenarioBOnce(kind, n, cullOut, dprAfter, reps) {
    const walls = [];
    let last = null;
    for (let i = 0; i < reps; i++) {
        last = await scenarioB(kind, n, cullOut, dprAfter);
        walls.push(last.wall);
    }
    record('B', `${kind}-N${n}${cullOut ? '-cull50' : ''}${dprAfter !== 1 ? `-dpr${dprAfter}` : ''}`, walls,
        `delta=${last.delta} up=${last.uploadBytes}B ranges=${last.ranges} culled=${last.culled} draws=${last.draws} `
        + `geo=${fmt(last.geometry)} sync=${fmt(last.sync)} acc=${fmt(last.accumulate)} comp=${fmt(last.composite)} sub=${fmt(last.submit)} buf=${last.buffers} pass=${last.passes}`);
    return last;
}

async function runSectionB() {
    console.log('\n===== B. 驻留文档管线（fake GPU；warmup 后测单事件；每重复新建环境；内层 3 轮取中位）=====');
    const inner = 3;
    for (const n of [100, 300, 800]) {
        await runScenarioBOnce('append', n, false, 1, inner);
        await runScenarioBOnce('noop', n, false, 1, inner);
        await runScenarioBOnce('undo', n, false, 1, inner);
    }
    // 整表重镶嵌（已知 ~0.4s/800 笔路径）：只测 300/800
    for (const n of [300, 800]) {
        await runScenarioBOnce('midedit', n, false, 1, 3);
    }
    // 表面失效全量重绘（DPR 变化，不重镶嵌；含 resize）
    for (const n of [300, 800]) {
        await runScenarioBOnce('view', n, false, 2, inner);
    }
    // 剔除对照：undo（全量重绘）在 50% 画布外 vs 全可见
    await runScenarioBOnce('undo', 800, true, 1, inner);
}

// ==================== C. 预览 stage 生命周期（fake GPU） ====================

function previewItems(count, x0, y0, kind) {
    // 一段 = count 个 polyline 点，向 +x 递进 14px（与 4k-baseline 的增量段同构）
    const items = [];
    for (let i = 0; i < count; i++) {
        const x = x0 + i * 14;
        const y = y0 + 8 * Math.sin(i * 0.3);
        items.push({
            type: kind, fromX: x, fromY: y, toX: x + 14, toY: y + 2,
            color: kind === 'erase' ? '#000000' : '#3498db', lineWidth: kind === 'erase' ? 20 : 5,
        });
    }
    return items;
}

/** 预览段的「整笔提交」形态（与生产 committed stroke 同构：链式点 + 逐段宽度） */
function committedStroke(kind, itemsAll) {
    const points = itemsAll.map((it) => ({ fromX: it.fromX, fromY: it.fromY, toX: it.toX, toY: it.toY }));
    const stroke = {
        type: kind, color: kind === 'erase' ? '#000000' : '#3498db',
        lineWidth: kind === 'erase' ? 20 : 5,
        points, storedWidths: itemsAll.map((it) => it.lineWidth),
    };
    if (kind === 'erase') stroke.eraserSize = 20;
    return stroke;
}

/**
 * 预览 stage 一笔生命周期（begin + segCount×submit + end）。
 * @param {number} strokeCount 连续笔数（>1 时第 2 笔起复用上笔提交的整笔进历史
 *        —— 复现生产稳态：erase 第 2 笔的首次提交会因快照尾部不匹配整表重建）
 */
async function scenarioC(kind, histN, segCount = 20, strokeCount = 1) {
    freshGpu();
    globalThis.window.DRAW_CONFIG = drawConfig();
    globalThis.window.state = { scale: 1, canvasX: 0, canvasY: 0 };
    let hist = history(histN);
    const stage = create_preview_stage({
        container: makeContainer(),
        getConfig: () => globalThis.window.DRAW_CONFIG,
        getState: () => globalThis.window.state,
        getStrokes: () => hist,
        space: 'canvas',
    });

    const perStroke = [];
    for (let s = 0; s < strokeCount; s++) {
        probe_reset();
        const tBegin0 = hr();
        await stage.begin(hist);
        const beginMs = ms(tBegin0);

        const submitSamples = [];
        const allItems = [];
        for (let i = 0; i < segCount; i++) {
            const items = previewItems(4, 400 + i * 56, 500, kind);
            allItems.push(...items);
            const t0 = hr();
            const ok = await stage.submit_segments(items);
            submitSamples.push(ms(t0));
            if (!ok) throw new Error(`submit_segments 失败（${kind}）`);
        }
        const tail = previewItems(3, 400 + segCount * 56, 500, kind);
        allItems.push(...tail);
        const tEnd0 = hr();
        await stage.end(tail);
        const endMs = ms(tEnd0);
        const snap = probe_snapshot();
        perStroke.push({
            beginMs, submitSamples, endMs,
            total: beginMs + submitSamples.reduce((a, b) => a + b, 0) + endMs,
            replays: stage.stats.replays, presents: stage.stats.presentsShrunk,
            geo: phaseSum(snap, 'geometry_build'),
            sync: phaseSum(snap, 'resident_sync'),
        });
        hist = [...hist, committedStroke(kind, allItems)];
    }
    stage.destroy();
    return perStroke;
}

async function runSectionC() {
    console.log('\n===== C. 预览 stage 生命周期（fake GPU；begin + 20×submit + end；#N=连续第 N 笔；内层 3 轮取中位）=====');
    const inner = 3;
    const cases = [
        ['draw-h0', 'draw', 0, 1],
        ['draw-h200', 'draw', 200, 2],
        ['erase-h200', 'erase', 200, 2],
        ['erase-h800', 'erase', 800, 2],
    ];
    for (const [label, kind, histN, strokeCount] of cases) {
        // 每笔一组行：#1（首笔=铺底/冷启动）、#2（稳态：erase 应见整表重建代价）
        const perStrokeAgg = Array.from({ length: strokeCount }, () => ({ begins: [], ends: [], totals: [], submitMeds: [], firsts: [], notes: [] }));
        for (let r = 0; r < inner; r++) {
            const perStroke = await scenarioC(kind, histN, 20, strokeCount);
            for (let s = 0; s < perStroke.length; s++) {
                const ps = perStroke[s];
                const agg = perStrokeAgg[s];
                agg.begins.push(ps.beginMs);
                agg.ends.push(ps.endMs);
                agg.totals.push(ps.total);
                agg.submitMeds.push(median(ps.submitSamples));
                agg.firsts.push(ps.submitSamples[0]);
                agg.notes.push(ps);
            }
        }
        for (let s = 0; s < strokeCount; s++) {
            const agg = perStrokeAgg[s];
            const last = agg.notes[agg.notes.length - 1];
            record('C', `preview-${label}#${s + 1}`, agg.totals,
                `begin=${fmt(median(agg.begins))} firstSubmit=${fmt(median(agg.firsts))} submitP50=${fmt(median(agg.submitMeds))} `
                + `end=${fmt(median(agg.ends))} replays=${last.replays} geo=${fmt(last.geo)} sync=${fmt(last.sync)}`);
        }
    }
}

// ==================== D. 接入层决策开销 ====================

/**
 * 每重复新建环境（fake GPU + integration / renderer），warmup 历史后测一次
 * append 事件——保证测的是 append 而非重复调用的 noop。
 */
async function scenarioD(n, reps) {
    const opts = renderOpts();
    const hist = history(n);
    const after = [...hist, smoothStroke(30, 4, 20, 5)];
    const view = { canvasX: 12, canvasY: 8, scale: 1, dpr: 1, space: 'canvas' };
    const wallsAll = [];
    const wallsDoc = [];

    for (let i = 0; i < reps; i++) {
        // 路径 1：integration.render_all（含 split_stroke_runs + resolve_view + stats）
        {
            freshGpu();
            globalThis.window.DRAW_CONFIG = drawConfig();
            globalThis.window.state = { scale: 1, canvasX: 0, canvasY: 0 };
            const integration = create_wgpu_integration({
                container: makeContainer(),
                getConfig: () => globalThis.window.DRAW_CONFIG,
                getState: () => globalThis.window.state,
                getStrokes: () => after,
            });
            probe_reset();
            await integration.render_all(hist, view);   // warmup
            probe_reset();
            const t0 = hr();
            await integration.render_all(after, view);
            wallsAll.push(ms(t0));
            integration.destroy();
        }
        // 路径 2：直接 renderer.render_document（同 opts）
        {
            const { renderer } = await freshRenderer();
            probe_reset();
            await renderer.render_document(hist, opts);   // warmup
            probe_reset();
            const t0 = hr();
            await renderer.render_document(after, opts);
            wallsDoc.push(ms(t0));
            renderer.destroy();
        }
    }
    record('D', `render_all-N${n}（接入层全路径）`, wallsAll);
    record('D', `render_document-N${n}（渲染核心直连）`, wallsDoc);
}

async function runSectionD() {
    console.log('\n===== D. 接入层决策开销（render_all vs render_document；每重复新建环境；内层 3 轮取中位）=====');
    for (const n of [100, 300, 800]) {
        await scenarioD(n, 3);
    }
}

// ==================== E. 探针开销量化 ====================

async function scenarioE(n, reps) {
    const opts = renderOpts();
    const hist = history(n);
    const after = [...hist, smoothStroke(30, 4, 20, 5)];

    const run = async (probeOn) => {
        const { fake, renderer } = await freshRenderer();
        probe_set_enabled(probeOn);
        probe_reset();
        await renderer.render_document(hist, opts);   // warmup
        probe_reset();
        const walls = [];
        for (let i = 0; i < reps; i++) {
            const t0 = hr();
            await renderer.render_document(after, opts);
            walls.push(ms(t0));
        }
        const shape = submitShape(fake);
        renderer.destroy();
        return { walls, shape };
    };

    const off = await run(false);
    const on = await run(true);
    probe_set_enabled(false);
    record('E', `probe-OFF append-N${n}`, off.walls);
    record('E', `probe-ON  append-N${n}`, on.walls,
        '提交形状与 OFF 逐位一致=' + (off.shape === on.shape));
}

async function runSectionE() {
    console.log('\n===== E. 探针开销量化（probe on/off 同一事件；每重复新建环境；内层 3 轮取中位）=====');
    for (const n of [300, 800]) {
        await scenarioE(n, 3);
    }
    probe_set_enabled(false);
}

// ==================== 输出 ====================

function printResults() {
    // 跨外层重复汇总：同 scenario 的多个内层中位数 → med(med) + 离散
    const grouped = new Map();
    for (const r of RESULTS) {
        const g = grouped.get(r.scenario) || { meds: [], note: r.note, section: r.section, entries: [] };
        g.meds.push(median(r.samples));
        g.entries.push(r);
        grouped.set(r.scenario, g);
    }
    console.log('\n===== 汇总（跨外层重复：中位数的中位数 + 离散 min..max）=====');
    console.log(`  ${pad('环节', 46)} ${padL('med(med)', 10)} ${padL('跨轮离散', 20)} ${padL('内层p95', 10)}  备注`);
    const bySection = {};
    for (const [scenario, g] of grouped) (bySection[g.section] || (bySection[g.section] = [])).push({ scenario, ...g });
    for (const section of Object.keys(bySection).sort()) {
        console.log(`  -- ${section} --`);
        for (const { scenario, meds, note, entries } of bySection[section]) {
            const allSamples = entries.flatMap((e) => e.samples);
            console.log(`  ${pad(scenario, 46)} ${padL(fmt(median(meds)), 10)} `
                + `${padL(`${fmt(Math.min(...meds))}..${fmt(Math.max(...meds))}`, 20)} ${padL(fmt(summarize(allSamples).p95), 10)}  ${note}`);
        }
    }
    return grouped;
}

// ==================== main ====================

async function main() {
    console.log(`ViewStage WGPU 管线分环节基线 — node ${process.version} @ ${new Date().toISOString()}`);
    console.log(`外层重复 reps=${ARGS.reps}；内层轮数见各环节说明。fake GPU：只测 CPU 侧 JS 路径。`);

    const t00 = hr();
    for (let rep = 1; rep <= ARGS.reps; rep++) {
        probe_set_enabled(true);   // 每轮重新开启（E 节会临时关闭）
        console.log(`\n########## 外层重复 ${rep}/${ARGS.reps} ##########`);
        const f = ARGS.filter ? ARGS.filter.toUpperCase() : null;
        if (!f || f.includes('A')) await runSectionA();
        if (!f || f.includes('B')) await runSectionB();
        if (!f || f.includes('C')) await runSectionC();
        if (!f || f.includes('D')) await runSectionD();
        if (!f || f.includes('E')) await runSectionE();
    }
    const grouped = printResults();
    console.log(`\n总耗时 ${fmt(ms(t00))}`);

    if (ARGS.json) {
        const out = {
            schema: 'viewstage-wgpu-phase-bench/1',
            runtime: { node: process.version, platform: process.platform, arch: process.arch, at: new Date().toISOString() },
            args: { reps: ARGS.reps, filter: ARGS.filter },
            results: [...grouped.entries()].map(([scenario, g]) => ({
                section: g.section, scenario, note: g.note,
                crossRepMedians: g.meds,
                medOfMedians: median(g.meds),
                inner: summarize(g.entries.flatMap((e) => e.samples)),
            })),
        };
        writeFileSync(resolve(ARGS.json), JSON.stringify(out, null, 2));
        console.log(`JSON 已写入：${resolve(ARGS.json)}`);
    }
}

main().catch((err) => {
    console.error(err && err.stack ? err.stack : err);
    process.exitCode = 1;
});
