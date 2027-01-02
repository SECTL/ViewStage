#!/usr/bin/env node
/**
 * tests/canvas/wgpu/bench/zoom-buffer-probe.mjs
 *
 * 缩放中途降 DPR 缓冲 + 显存/重建开销探针（Node + fake GPU，零依赖）。
 *
 * 目的：回答「缩放过程里时间/显存花在哪、还能优化什么」：
 *  - 逐帧输出 sync_view 决策耗时、渲染等待耗时、探针 phase 分解；
 *  - 逐帧输出瓦片离屏纹理 / 交换链 / 驻留缓冲 / 几何缓存的内存估算；
 *  - 输出降档瓦片数、释放离屏瓦片数、新建瓦片数、纹理/交换链重建次数、
 *    上传字节、几何缓存 miss、resident rebuild 等确定性的「重建成本」指标；
 *  - A/B 对比开启/关闭降 DPR 缓冲（cfg.wgpuZoomDprBuffer=false）：
 *    显存峰值下降多少 vs 额外付出的 CPU / 纹理重建 / 重绘成本多少。
 *
 * 用法：
 *   node tests/canvas/wgpu/bench/zoom-buffer-probe.mjs
 *   node tests/canvas/wgpu/bench/zoom-buffer-probe.mjs --strokes 1000 --frames 20
 *   node tests/canvas/wgpu/bench/zoom-buffer-probe.mjs --mode on
 *   node tests/canvas/wgpu/bench/zoom-buffer-probe.mjs --json zoom-probe.json
 *
 * 注意：
 *  - fake GPU 不做真实光栅化，GPU 侧只以创建/销毁次数与上传字节代理；
 *    真实 GPU pass 耗时请用 tools/gpu-bench 的真机工作负载。
 *  - 耗时受 JIT/GC 波动（脚本先跑一轮预热）；字节/计数类指标是确定性的。
 *  - phase 是跨层嵌套累加（integration 帧包含 renderer 帧），绝对值会重复计入，
 *    只用于同层内相对排序；总耗时以 wallMs 为准。
 */
import { writeFileSync } from 'node:fs';
import { installBrowserEnv, installNavigator } from '../../../helpers/env.js';
import { createFakeAnnotationCanvas, createFakeGpu } from '../../../helpers/fake-gpu.js';
import {
    VIEW_SPACE_CANVAS,
    calc_annotation_dpr,
    create_wgpu_integration,
} from '../../../../src/modules/canvas/wgpu/wgpu-integration.js';
import {
    probe_reset,
    probe_set_enabled,
    probe_snapshot,
} from '../../../../src/modules/canvas/wgpu/wgpu-perf-probe.js';

installBrowserEnv();
probe_set_enabled(true);

// ==================== 参数 ====================

function parseArgs(argv) {
    const args = {
        strokes: 1000, frames: 20, canvasW: 3840, canvasH: 2160,
        screenW: 1280, screenH: 800, tileCols: 4, tileRows: 4,
        scaleFrom: 4, scaleTo: 0.5, mode: 'both', json: null, help: false,
    };
    for (let i = 0; i < argv.length; i++) {
        const a = argv[i];
        const next = () => argv[++i];
        if (a === '--strokes') args.strokes = Math.max(1, parseInt(next(), 10) || args.strokes);
        else if (a === '--frames') args.frames = Math.max(2, parseInt(next(), 10) || args.frames);
        else if (a === '--canvas') {
            const [w, h] = String(next() || '').split('x').map((v) => parseInt(v, 10));
            if (w > 0 && h > 0) { args.canvasW = w; args.canvasH = h; }
        } else if (a === '--screen') {
            const [w, h] = String(next() || '').split('x').map((v) => parseInt(v, 10));
            if (w > 0 && h > 0) { args.screenW = w; args.screenH = h; }
        } else if (a === '--scale-from') args.scaleFrom = Number(next()) || args.scaleFrom;
        else if (a === '--scale-to') args.scaleTo = Number(next()) || args.scaleTo;
        else if (a === '--mode') args.mode = next() || 'both';
        else if (a === '--json') args.json = next() || null;
        else if (a === '--help' || a === '-h') args.help = true;
        else { console.error(`未知参数：${a}`); args.help = true; }
    }
    return args;
}

function printHelp() {
    console.log(`用法：node tests/canvas/wgpu/bench/zoom-buffer-probe.mjs [选项]

  --strokes <n>       笔画数（默认 1000）
  --frames <n>        缩放采样帧数（默认 20）
  --canvas <WxH>      画布逻辑尺寸（默认 3840x2160）
  --screen <WxH>      窗口/视口像素（默认 1280x800）
  --scale-from <n>    起始缩放（默认 4）
  --scale-to <n>      结束缩放（默认 0.5）
  --mode <on|off|both> 是否开启缩放降 DPR 缓冲（默认 both = A/B 对比）
  --json <path>       写全部逐帧与汇总 JSON
  -h, --help          帮助`);
}

// ==================== 环境 ====================

function makeContainer() {
    const children = [];
    return {
        children,
        appendChild(el) { children.push(el); el.parentNode = this; return el; },
        removeChild(el) {
            const i = children.indexOf(el);
            if (i >= 0) children.splice(i, 1);
            el.parentNode = null;
            return el;
        },
    };
}

/** 合成笔画：密集但均匀铺满整张画布，短链式笔迹（贴近整页手写笔记） */
function buildStrokes(count, canvasW, canvasH) {
    const strokes = [];
    const colors = ['#3498db', '#e74c3c', '#2ecc71', '#9b59b6', '#e67e22', '#111111'];
    for (let i = 0; i < count; i++) {
        const cols = Math.max(1, Math.round(Math.sqrt(count * canvasW / canvasH)));
        const rows = Math.ceil(count / cols);
        const x0 = 30 + (i % cols) * ((canvasW - 60) / cols);
        const y0 = 30 + Math.floor(i / cols) * ((canvasH - 60) / rows);
        const points = [];
        let x = x0, y = y0;
        for (let k = 0; k < 12; k++) {
            const nx = x + 9;
            const ny = y0 + Math.sin((k + i) * 0.6) * 7;
            points.push({ fromX: x, fromY: y, toX: nx, toY: ny });
            x = nx; y = ny;
        }
        strokes.push({ type: 'draw', color: colors[i % colors.length], lineWidth: 4 + (i % 4), points });
    }
    return strokes;
}

// ==================== 探针读数 ====================

function countOf(snap, name) {
    const entry = snap.counts && snap.counts[name];
    return entry ? entry.total : 0;
}

function phasesOf(snap) {
    const out = {};
    for (const frame of snap.ring || []) {
        for (const [name, ms] of Object.entries(frame.phases || {})) {
            out[name] = (out[name] || 0) + ms;
        }
    }
    return out;
}

const MB = 1024 * 1024;

// ==================== 单次缩放场景 ====================

function makeView(scale, state, cfg) {
    const s = Math.max(0.01, scale);
    return {
        canvasX: state.canvasX,
        canvasY: state.canvasY,
        scale,
        visibleRect: {
            x: Math.max(0, -state.canvasX / s),
            y: Math.max(0, -state.canvasY / s),
            width: Math.min(cfg.canvasW, cfg.screenW / s),
            height: Math.min(cfg.canvasH, cfg.screenH / s),
            padding: 0,
        },
        space: VIEW_SPACE_CANVAS,
    };
}

async function runScenario(args, bufferEnabled) {
    const fake = createFakeGpu();
    installNavigator({ gpu: fake.gpu, devicePixelRatio: 1 });
    const container = makeContainer();
    globalThis.document = {
        createElement() {
            const c = createFakeAnnotationCanvas('webgpu', fake.log);
            c.tag = 'canvas';
            c.className = '';
            c.parentNode = null;
            c.style = c.style || {};
            return c;
        },
    };
    const cfg = {
        annotationBackend: 'webgpu',
        canvasW: args.canvasW, canvasH: args.canvasH,
        tileCols: args.tileCols, tileRows: args.tileRows,
        screenW: args.screenW, screenH: args.screenH,
        baseDpr: 1, dprMin: 1, dprMax: 4, wgpuDprMax: 4, dprStep: 0.25,
        wgpuZoomDprBuffer: bufferEnabled,
        penColor: '#111111', penWidth: 5, eraserSize: 20, penEffectMode: 'off',
    };
    globalThis.window.DRAW_CONFIG = cfg;
    const state = { scale: args.scaleFrom, canvasX: 0, canvasY: 0 };
    globalThis.window.state = state;
    const strokes = buildStrokes(args.strokes, args.canvasW, args.canvasH);
    const focusX = args.canvasW / 2;
    const focusY = args.canvasH / 2;
    const integ = create_wgpu_integration({
        container,
        getConfig: () => globalThis.window.DRAW_CONFIG,
        getState: () => state,
        getStrokes: () => strokes,
    });

    const place = (scale) => {
        state.scale = scale;
        state.canvasX = args.screenW / 2 - focusX * scale;
        state.canvasY = args.screenH / 2 - focusY * scale;
    };

    const rows = [];
    let summary = null;
    // 集成层 _perf_log 在耗时 >16ms 时会 console.info 整帧对象，探针输出期间静音
    const origInfo = console.info;
    console.info = () => {};

    try {
    // ---- 冷启动：scaleFrom 基准渲染 ----
    place(args.scaleFrom);
    probe_reset();
    let t0 = performance.now();
    await integ.render_all(strokes, makeView(args.scaleFrom, state, cfg));
    let wall = performance.now() - t0;
    let mem = integ.memory_stats();
    rows.push({
        step: 'cold', scale: args.scaleFrom, targetDpr: calc_annotation_dpr(args.scaleFrom, cfg),
        wallMs: wall, syncMs: 0, renderMs: wall,
        mem, counters: {}, phases: phasesOf(probe_snapshot()),
        visibleTiles: container.children.length,
    });

    // ---- 缩放帧 ----
    const total = args.frames;
    const logRatio = Math.log(args.scaleTo / args.scaleFrom);
    for (let k = 1; k <= total; k++) {
        const scale = args.scaleFrom * Math.exp(logRatio * (k / total));
        place(scale);
        probe_reset();
        t0 = performance.now();
        integ.sync_view(makeView(scale, state, cfg), { deferDpr: true });
        const tAfterSync = performance.now();
        await integ.when_idle();
        const tAfterIdle = performance.now();
        const snap = probe_snapshot();
        mem = integ.memory_stats();
        rows.push({
            step: `defer#${k}`, scale, targetDpr: calc_annotation_dpr(scale, cfg),
            wallMs: tAfterIdle - t0,
            syncMs: tAfterSync - t0,
            renderMs: tAfterIdle - tAfterSync,
            mem, phases: phasesOf(snap),
            counters: {
                downgrades: countOf(snap, 'zoom_dpr_downgrades'),
                offscreenEvicted: countOf(snap, 'zoom_offscreen_evicted'),
                newTiles: countOf(snap, 'sync_new_tiles'),
                presentChanges: countOf(snap, 'sync_present_changes'),
                deferredCalls: countOf(snap, 'deferred_render_calls'),
                tilesRendered: countOf(snap, 'tiles_rendered'),
                texturesCreated: countOf(snap, 'textures_created'),
                swapchainResizes: countOf(snap, 'swapchain_resizes'),
                buffersCreated: countOf(snap, 'buffers_created'),
                bytesUploaded: countOf(snap, 'bytes_uploaded'),
                geometryCacheMisses: countOf(snap, 'geometry_cache_misses'),
                geometryCacheHits: countOf(snap, 'geometry_cache_hits'),
                residentRebuilds: countOf(snap, 'resident_rebuilds'),
                renderPasses: countOf(snap, 'render_passes'),
                drawCalls: countOf(snap, 'draw_indexed_calls'),
                dedup: countOf(snap, 'sync_view_dedup'),
            },
            visibleTiles: container.children.length,
        });
    }

    // ---- 收尾：非 defer 同步 ----
    const endScale = args.scaleTo;
    place(endScale);
    probe_reset();
    t0 = performance.now();
    integ.sync_view(makeView(endScale, state, cfg));
    const tAfterSync = performance.now();
    await integ.when_idle();
    const tAfterIdle = performance.now();
    const settleSnap = probe_snapshot();
    mem = integ.memory_stats();
    rows.push({
        step: 'settle', scale: endScale, targetDpr: calc_annotation_dpr(endScale, cfg),
        wallMs: tAfterIdle - t0, syncMs: tAfterSync - t0, renderMs: tAfterIdle - tAfterSync,
        mem, phases: phasesOf(settleSnap),
        counters: {
            settleEvicted: countOf(settleSnap, 'settle_offscreen_evicted'),
            tilesRendered: countOf(settleSnap, 'tiles_rendered'),
            texturesCreated: countOf(settleSnap, 'textures_created'),
            swapchainResizes: countOf(settleSnap, 'swapchain_resizes'),
            buffersCreated: countOf(settleSnap, 'buffers_created'),
            bytesUploaded: countOf(settleSnap, 'bytes_uploaded'),
            geometryCacheMisses: countOf(settleSnap, 'geometry_cache_misses'),
            residentRebuilds: countOf(settleSnap, 'resident_rebuilds'),
            renderPasses: countOf(settleSnap, 'render_passes'),
            drawCalls: countOf(settleSnap, 'draw_indexed_calls'),
        },
        visibleTiles: container.children.length,
    });

    summary = summarize(rows);
    } finally {
        console.info = origInfo;
    }
    integ.destroy();
    delete globalThis.navigator.gpu;
    delete globalThis.document;
    delete globalThis.window.DRAW_CONFIG;
    delete globalThis.window.state;
    return { bufferEnabled, rows, summary };
}

function summarize(rows) {
    const sum = (field) => rows.reduce((acc, r) => acc + (Number(r.counters?.[field]) || 0), 0);
    const peak = (field) => rows.reduce((acc, r) => Math.max(acc, r.mem?.[field] || 0), 0);
    const totalWallMs = rows.reduce((acc, r) => acc + r.wallMs, 0);
    const totalSyncMs = rows.reduce((acc, r) => acc + r.syncMs, 0);
    const phaseTotals = {};
    for (const r of rows) {
        for (const [k, v] of Object.entries(r.phases || {})) {
            phaseTotals[k] = (phaseTotals[k] || 0) + v;
        }
    }
    const zoomRows = rows.filter((r) => r.step.startsWith('defer#'));
    return {
        steps: rows.length,
        totalWallMs,
        totalSyncMs,
        zoomWallMs: zoomRows.reduce((acc, r) => acc + r.wallMs, 0),
        zoomSyncMs: zoomRows.reduce((acc, r) => acc + r.syncMs, 0),
        settleWallMs: rows.find((r) => r.step === 'settle')?.wallMs || 0,
        peakTileMB: peak('tileBytes') / MB,
        peakSwapchainMB: peak('swapchainBytes') / MB,
        peakResidentMB: peak('residentBytes') / MB,
        peakTotalMB: peak('totalBytes') / MB,
        finalTileMB: rows[rows.length - 1].mem.tileBytes / MB,
        totalDowngrades: sum('downgrades'),
        totalOffscreenEvicted: sum('offscreenEvicted') + sum('settleEvicted'),
        totalTexturesCreated: sum('texturesCreated'),
        totalSwapchainResizes: sum('swapchainResizes'),
        totalBytesUploaded: sum('bytesUploaded'),
        totalGeometryCacheMisses: sum('geometryCacheMisses'),
        totalResidentRebuilds: sum('residentRebuilds'),
        totalTilesRendered: sum('tilesRendered'),
        totalDrawCalls: sum('drawCalls'),
        phaseTotals,
    };
}

// ==================== 输出 ====================

function f(v, digits = 1) {
    return typeof v === 'number' && Number.isFinite(v) ? v.toFixed(digits) : '-';
}

function renderDetail(result) {
    const cfg = { annotationBackend: 'webgpu' };
    const lines = [];
    lines.push(`=== 缩放降 DPR 缓冲探针（${result.bufferEnabled ? '开启' : '关闭'}） ===`);
    lines.push('step       scale  tgtDpr vis  down evict new  tex  resize  renderMs  syncMs  tileMB  swapMB  resMB  geoMB  uploadKB  geoMiss  rebuild');
    for (const r of result.rows) {
        const c = r.counters || {};
        const m = r.mem;
        lines.push([
            r.step.padEnd(10),
            f(r.scale, 2).padStart(5),
            f(r.targetDpr, 2).padStart(6),
            String(r.visibleTiles).padStart(3),
            String(c.downgrades || 0).padStart(4),
            String((c.offscreenEvicted || 0) + (c.settleEvicted || 0)).padStart(5),
            String(c.newTiles || 0).padStart(3),
            String(c.texturesCreated || 0).padStart(4),
            String(c.swapchainResizes || 0).padStart(6),
            f(r.renderMs, 1).padStart(8),
            f(r.syncMs, 2).padStart(6),
            f(m.tileBytes / MB, 1).padStart(7),
            f(m.swapchainBytes / MB, 1).padStart(6),
            f(m.residentBytes / MB, 1).padStart(5),
            f(m.geometryCacheBytes / MB, 1).padStart(5),
            f((c.bytesUploaded || 0) / 1024, 0).padStart(8),
            String(c.geometryCacheMisses || 0).padStart(7),
            String(c.residentRebuilds || 0).padStart(8),
        ].join(' '));
    }
    const s = result.summary;
    lines.push('');
    lines.push(`peak tile=${f(s.peakTileMB)}MB swap=${f(s.peakSwapchainMB)}MB resident=${f(s.peakResidentMB)}MB total≈${f(s.peakTotalMB)}MB | `
        + `zoom wall=${f(s.zoomWallMs)}ms sync=${f(s.zoomSyncMs)}ms settle=${f(s.settleWallMs)}ms`);
    lines.push(`downgrades=${s.totalDowngrades} offscreenEvicted=${s.totalOffscreenEvicted} textures=${s.totalTexturesCreated} `
        + `swapResizes=${s.totalSwapchainResizes} upload=${f(s.totalBytesUploaded / 1024, 0)}KB `
        + `geoMiss=${s.totalGeometryCacheMisses} residentRebuilds=${s.totalResidentRebuilds}`);
    const phaseEntries = Object.entries(s.phaseTotals)
        .filter(([, ms]) => ms >= 0.01)
        .sort((a, b) => b[1] - a[1])
        .slice(0, 14);
    lines.push('phase 总耗时：' + (phaseEntries.length
        ? phaseEntries.map(([k, ms]) => `${k}=${f(ms, 1)}ms`).join('  ')
        : '（无）'));
    return lines.join('\n');
}

function renderCompare(on, off) {
    const rows = [
        ['显存峰值-离屏纹理 MB', off.summary.peakTileMB, on.summary.peakTileMB],
        ['显存峰值-总估算 MB', off.summary.peakTotalMB, on.summary.peakTotalMB],
        ['缩放总耗时 ms', off.summary.zoomWallMs, on.summary.zoomWallMs],
        ['缩放 sync_view 决策 ms', off.summary.zoomSyncMs, on.summary.zoomSyncMs],
        ['收尾耗时 ms', off.summary.settleWallMs, on.summary.settleWallMs],
        ['纹理创建次数', off.summary.totalTexturesCreated, on.summary.totalTexturesCreated],
        ['交换链 Resize 次数', off.summary.totalSwapchainResizes, on.summary.totalSwapchainResizes],
        ['降档瓦片数', off.summary.totalDowngrades, on.summary.totalDowngrades],
        ['离屏瓦片释放数', off.summary.totalOffscreenEvicted, on.summary.totalOffscreenEvicted],
        ['上传字节 KB', off.summary.totalBytesUploaded / 1024, on.summary.totalBytesUploaded / 1024],
        ['几何缓存 miss', off.summary.totalGeometryCacheMisses, on.summary.totalGeometryCacheMisses],
        ['驻留重建次数', off.summary.totalResidentRebuilds, on.summary.totalResidentRebuilds],
        ['重绘瓦片数', off.summary.totalTilesRendered, on.summary.totalTilesRendered],
    ];
    const lines = ['', '=== A/B 对比（关闭 vs 开启） ==='];
    lines.push('指标'.padEnd(26) + '关闭'.padStart(12) + '开启'.padStart(12) + '变化'.padStart(14));
    for (const [name, o, n] of rows) {
        const delta = n - o;
        const pct = o !== 0 ? ` (${(delta / o * 100 >= 0 ? '+' : '')}${(delta / o * 100).toFixed(1)}%)` : '';
        lines.push(name.padEnd(26) + f(o, 2).padStart(12) + f(n, 2).padStart(12) + `${f(delta, 2)}${pct}`.padStart(14));
    }
    return lines.join('\n');
}

// ==================== 主流程 ====================

const args = parseArgs(process.argv.slice(2));
if (args.help) { printHelp(); process.exit(0); }

const modes = args.mode === 'both' ? [false, true] : [args.mode !== 'off'];

// 预热：先跑一轮缩小版，避免首次场景承担模块加载 / JIT 冷启动偏差
const warmArgs = { ...args, strokes: Math.min(80, args.strokes), frames: 4, scaleFrom: 2, scaleTo: 1 };
for (const enabled of [false, true]) await runScenario(warmArgs, enabled);

const results = [];
for (const enabled of modes) {
    results.push(await runScenario(args, enabled));
}

let output = '';
for (const r of results) output += renderDetail(r) + '\n\n';
if (results.length === 2) output += renderCompare(results[1], results[0]) + '\n';

console.log(output);

if (args.json) {
    writeFileSync(args.json, JSON.stringify({ args, results }, null, 2));
    console.log(`JSON 已写入 ${args.json}`);
}
