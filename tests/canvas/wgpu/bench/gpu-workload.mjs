/**
 * tests/canvas/wgpu/bench/gpu-workload.mjs
 *
 * 真机 GPU 工作负载：把 108 例真实内容语料跑在**真实 WebGPU 设备**上，
 * 用内置探针的 timestamp-query（可用时）采集每个事件的 GPU 毫秒数，
 * 并按 60Hz 帧预算换算 GPU 占用率（gpuMs / 16.667ms）。
 *
 * 只在浏览器（Edge headless / 应用 WebView2）里使用；Node 基准见 bench-node.mjs。
 * 由 tools/gpu-bench 的页面驱动（http 伺服仓库根，故用绝对路径 import）。
 *
 * 判定口径：
 *  - gpuMs 来自探针帧的 GPU pass 时间戳（accumulate + present 两个 pass 之和）；
 *  - gpuUtilPct = gpuMs / 16.667 * 100（60Hz 一帧的占比）；
 *  - 目标：每事件 < 7%（< 1.17ms）。
 */

import { calc_annotation_dpr, create_wgpu_integration } from '/src/modules/canvas/wgpu/wgpu-integration.js';
import { create_preview_stage } from '/src/modules/canvas/wgpu/wgpu-annotation-layer.js';
import {
    probe_enabled,
    probe_reset,
    probe_set_enabled,
    probe_snapshot,
} from '/src/modules/canvas/wgpu/wgpu-perf-probe.js';
import { buildCorpus } from './real-content-corpus.mjs';

/** 60Hz 帧预算（ms）：GPU 占用率的分母 */
export const FRAME_BUDGET_MS = 1000 / 60;

/**
 * 让 WebGPU 设备启用 timestamp-query（探针 GPU 计时的前提）。
 * 只在页面上下文里包裹 navigator.gpu.requestAdapter/requestDevice，
 * 不改 src/ 任何代码；特性不可用时静默跳过（gpuMs 将为 null）。
 * @returns {Promise<boolean>} 是否已启用
 */
export async function install_timestamp_query() {
    const gpu = typeof navigator !== 'undefined' ? navigator.gpu : null;
    if (!gpu || gpu.__viewstageTsPatched) return !!(gpu && gpu.__viewstageTsPatched);
    const origRequestAdapter = gpu.requestAdapter.bind(gpu);
    gpu.requestAdapter = async (opts) => {
        const adapter = await origRequestAdapter(opts);
        if (!adapter) return adapter;
        const canTs = adapter.features && adapter.features.has('timestamp-query');
        const origRequestDevice = adapter.requestDevice.bind(adapter);
        adapter.requestDevice = async (desc = {}) => {
            const requiredFeatures = [...(desc.requiredFeatures || [])];
            if (canTs && !requiredFeatures.includes('timestamp-query')) requiredFeatures.push('timestamp-query');
            return origRequestDevice({ ...desc, requiredFeatures });
        };
        return adapter;
    };
    gpu.__viewstageTsPatched = true;
    return true;
}

/** 用例配置（与 bench-node.mjs 同形） */
function configFor(c) {
    return {
        annotationBackend: 'webgpu',
        canvasW: c.canvas.w,
        canvasH: c.canvas.h,
        penColor: '#3498db',
        penWidth: 5,
        eraserSize: 20,
        penEffectMode: 'off',
        baseDpr: 1,
        dprMin: 1,
        dprMax: 4,
        dprStep: 0.25,
        ...(c.config || {}),
    };
}

/** 事件前后状态（与 bench-node.mjs 的 eventFor 逐字同义） */
function eventFor(c, cfg) {
    const dpr = calc_annotation_dpr(c.scale, cfg);
    const base = { canvasX: 12, canvasY: 8, scale: c.scale, dpr, space: 'canvas' };
    const a = c.action;
    if (a.kind === 'undo') {
        return { before: c.strokes, after: c.strokes.slice(0, -1), viewBefore: base, viewAfter: base };
    }
    if ((a.kind === 'append' || a.kind === 'erase') && a.stroke) {
        return { before: c.strokes, after: [...c.strokes, a.stroke], viewBefore: base, viewAfter: base };
    }
    const altDpr = dpr > 1 ? Math.max(1, dpr / 2) : 2;
    return { before: c.strokes, after: c.strokes, viewBefore: { ...base, dpr: altDpr }, viewAfter: base };
}

/** 探针快照 → 本事件 GPU 毫秒（ring 内所有帧的 gpuMs.total 之和） */
function gpuMsOf(snapshot) {
    let total = 0;
    let seen = false;
    for (const frame of snapshot.ring || []) {
        if (frame.gpuMs && Number.isFinite(frame.gpuMs.total)) {
            total += frame.gpuMs.total;
            seen = true;
        }
    }
    return seen ? total : null;
}

/** 探针快照 → 某 phase 的时长之和 */
function phaseSum(snapshot, name) {
    let sum = 0;
    for (const frame of snapshot.ring || []) sum += (frame.phases && frame.phases[name]) || 0;
    return sum;
}

/** 探针快照 → 各 GPU pass 名下的时长之和（{accumulate, present}；无读数返回 null） */
function passesOf(snapshot) {
    const out = {};
    let seen = false;
    for (const frame of snapshot.ring || []) {
        if (!frame.gpuMs || !frame.gpuMs.passes) continue;
        for (const [name, ms] of Object.entries(frame.gpuMs.passes)) {
            out[name] = (out[name] || 0) + ms;
            seen = true;
        }
    }
    return seen ? out : null;
}

/** 一条合成手写笔画（链式点段） */
function synthetic_stroke(x0, y0, n, phase, color = '#3498db', width = 5) {
    const points = [];
    let x = x0, y = y0;
    for (let i = 0; i < n; i++) {
        const nx = x + 12;
        const ny = y + Math.sin((i + phase) * 0.6) * 9;
        points.push({ fromX: x, fromY: y, toX: nx, toY: ny });
        x = nx; y = ny;
    }
    return { type: 'draw', color, lineWidth: width, points };
}

/**
 * 实时预览 stage 的真机探针：历史铺底（begin）+ N 次增量提交 + 收尾（end）。
 * 三个阶段分别测量（GPU 读数来自探针 timestamp-query）。本机时间戳偶有陈旧值，
 * 读数重复性与可靠性判断见 tests/canvas/wgpu/bench/4k-baseline.md；同口径的
 * **前后对比**用于证明优化收益。
 *
 * @param {Object} [options]
 * @param {number} [options.canvasW] @param {number} [options.canvasH]
 * @param {number} [options.dpr] - 通过 cfg.baseDpr 注入（scale=1）
 * @param {number} [options.historyCount] - 历史笔画数
 * @param {number} [options.segments] - 增量提交次数
 * @param {'draw'|'erase'} [options.segmentType]
 */
export async function run_preview_probe(options = {}) {
    const {
        canvasW = 1280, canvasH = 720, dpr = 1, historyCount = 50,
        segments = 20, segmentType = 'draw',
    } = options;
    await install_timestamp_query();
    probe_set_enabled(true);
    const cfg = {
        annotationBackend: 'webgpu', canvasW, canvasH,
        penColor: '#3498db', penWidth: 5, eraserSize: 20, penEffectMode: 'off',
        baseDpr: dpr, dprMin: 1, dprMax: 4, dprStep: 0.25,
    };
    const state = { scale: 1, canvasX: 0, canvasY: 0 };
    // 历史铺满整个画布（4K 下 ~均匀分布），避免「全部落在角落」失真
    const cols = Math.max(1, Math.round(Math.sqrt(historyCount * canvasW / canvasH)));
    const rows = Math.max(1, Math.ceil(historyCount / cols));
    const history = Array.from({ length: historyCount }, (_, k) => synthetic_stroke(
        60 + (k % cols) * ((canvasW - 120) / cols),
        60 + Math.floor(k / cols) * ((canvasH - 120) / rows),
        12, k,
    ));
    const host = document.createElement('div');
    host.style.cssText = `position:fixed;left:0;top:0;width:${canvasW}px;height:${canvasH}px;overflow:hidden;opacity:0;pointer-events:none;`;
    document.body.appendChild(host);
    const stage = create_preview_stage({
        container: host, getConfig: () => cfg, getState: () => state,
        getStrokes: () => history, space: 'canvas',
    });

    // ---- begin ----
    probe_reset();
    let t0 = performance.now();
    const beginOk = await stage.begin(history);
    const beginWall = performance.now() - t0;
    const beginSnap = probe_snapshot();
    const beginGpu = gpuMsOf(beginSnap);

    // ---- 增量提交 ----
    const frames = [];
    const framePassSums = {};
    const cx = canvasW / 2 - segments * 7;
    const cy = canvasH / 2;
    for (let i = 0; i < segments; i++) {
        const isErase = segmentType === 'erase';
        const items = [{
            type: isErase ? 'erase' : 'draw',
            color: isErase ? '#000000' : '#ff0000',
            lineWidth: isErase ? 20 : 6,
            fromX: cx + i * 14, fromY: cy, toX: cx + 14 + i * 14, toY: cy + (i % 2 ? 8 : -8),
        }];
        probe_reset();
        t0 = performance.now();
        const ok = await stage.submit_segments(items);
        const cpuMs = performance.now() - t0;
        const snap = probe_snapshot();
        const passes = passesOf(snap);
        for (const [name, ms] of Object.entries(passes || {})) framePassSums[name] = (framePassSums[name] || 0) + ms;
        frames.push({
            ok, cpuMs, gpuMs: gpuMsOf(snap),
            canvas: stage.canvas ? {
                w: parseFloat(stage.canvas.style.width),
                h: parseFloat(stage.canvas.style.height),
                backingW: stage.canvas.width,
                backingH: stage.canvas.height,
            } : null,
        });
    }

    // ---- end ----
    // 与真实调用一致（main.js / compare-pane.js 都向 end 传末段收尾），否则 end
    // 不提交任何 GPU 工作，gpuMs 永远为 null。segments=0 时无末段可收，保持空表。
    const isErase = segmentType === 'erase';
    const tail = segments > 0 ? [{
        type: isErase ? 'erase' : 'draw',
        color: isErase ? '#000000' : '#ff0000',
        lineWidth: isErase ? 20 : 6,
        fromX: cx + segments * 14, fromY: cy,
        toX: cx + 14 + segments * 14, toY: cy + (segments % 2 ? 8 : -8),
    }] : [];
    probe_reset();
    t0 = performance.now();
    const endOk = await stage.end(tail);
    const endWall = performance.now() - t0;
    const endSnap = probe_snapshot();
    const endGpu = gpuMsOf(endSnap);

    stage.destroy();
    host.remove();
    const last = frames[frames.length - 1];
    const sum = (arr) => arr.reduce((a, b) => a + (Number.isFinite(b) ? b : 0), 0);
    const frameGpu = frames.map((f) => f.gpuMs);
    // 稳健统计：单帧偶发陈旧值/调度尖峰会把 gpuSum 拉高一倍，p50 与
    // 「去掉一个最大值后的和」用于对照（不改原始数组）。
    const sortedFrameGpu = frameGpu.filter((v) => Number.isFinite(v)).sort((a, b) => a - b);
    const frameMax = sortedFrameGpu.length ? sortedFrameGpu[sortedFrameGpu.length - 1] : null;
    return {
        params: { canvasW, canvasH, dpr, historyCount, segments, segmentType },
        begin: { ok: beginOk, wallMs: beginWall, gpuMs: beginGpu, passes: passesOf(beginSnap) },
        frames: {
            count: frames.length,
            gpuMs: frameGpu,
            gpuSum: sum(frameGpu),
            gpuSumExMax: sum(frameGpu) - (frameMax || 0),
            gpuP50: sortedFrameGpu.length ? sortedFrameGpu[Math.floor(sortedFrameGpu.length / 2)] : null,
            gpuMax: frameMax,
            wallSum: sum(frames.map((f) => f.cpuMs)),
            passesSum: Object.keys(framePassSums).length ? framePassSums : null,
        },
        end: { ok: endOk, wallMs: endWall, gpuMs: endGpu, tailSegments: tail.length, passes: passesOf(endSnap) },
        // 一「笔」的总成本（begin + 全部增量 + end）：
        strokeTotal: {
            gpuMs: sum([beginGpu, ...frameGpu, endGpu]),
            wallMs: beginWall + sum(frames.map((f) => f.cpuMs)) + endWall,
        },
        allOk: beginOk && frames.every((f) => f.ok) && endOk,
        surface: last ? last.canvas : null,
        fullSurface: { w: canvasW, h: canvasH },
        fullBacking: { w: Math.round(canvasW * dpr), h: Math.round(canvasH * dpr) },
        presentShrunk: !!last && !!last.canvas && last.canvas.w < canvasW && last.canvas.h < canvasH,
    };
}

/**
 * 在真实 GPU 上跑语料。
 * @param {Object} [options]
 * @param {string} [options.filter] - id / category 子串
 * @param {number} [options.repeat] - 每用例重复次数（取中位数）
 * @param {(msg:string, frac:number)=>void} [options.onProgress]
 * @returns {Promise<{cases:Array, summary:Object, adapter:Object}>}
 */
export async function run_gpu_corpus(options = {}) {
    const { filter = null, repeat = 3, onProgress = null } = options;
    await install_timestamp_query();
    probe_set_enabled(true);

    const corpus = buildCorpus();
    const selected = filter
        ? corpus.filter((c) => c.id.includes(filter) || c.category.includes(filter))
        : corpus;

    const cases = [];
    for (let ci = 0; ci < selected.length; ci++) {
        const c = selected[ci];
        if (onProgress) onProgress(`${c.id} (${ci + 1}/${selected.length})`, (ci + 1) / selected.length);
        const cfg = configFor(c);
        const { before, after, viewBefore, viewAfter } = eventFor(c, cfg);
        const perRepeat = [];
        for (let r = 0; r < repeat; r++) {
            // 每个用例一个独立宿主（画布挂在其中，尺寸 = 用例画布逻辑尺寸）
            const host = document.createElement('div');
            host.style.cssText = `position:fixed;left:0;top:0;width:${c.canvas.w}px;height:${c.canvas.h}px;overflow:hidden;opacity:0;pointer-events:none;`;
            document.body.appendChild(host);
            const integration = create_wgpu_integration({
                container: host,
                getConfig: () => cfg,
                getState: () => ({ scale: c.scale }),
                getStrokes: () => after,
            });
            try {
                // warmup：事件前历史（冷启动成本不进测量窗口）
                const warmOk = await integration.render_all(before, viewBefore);
                probe_reset();
                const t0 = performance.now();
                const ok = await integration.render_all(after, viewAfter);
                const cpuMs = performance.now() - t0;
                const snap = probe_snapshot();
                const gpuMs = gpuMsOf(snap);
                perRepeat.push({
                    ok: ok && warmOk,
                    cpuMs,
                    gpuMs,
                    geometryMs: phaseSum(snap, 'geometry_build'),
                    syncMs: phaseSum(snap, 'resident_sync'),
                    bytesUploaded: snap.counts.bytes_uploaded ? snap.counts.bytes_uploaded.total : 0,
                    draws: (snap.counts.draw_indexed_calls ? snap.counts.draw_indexed_calls.total : 0)
                        + (snap.counts.erase_draw_calls ? snap.counts.erase_draw_calls.total : 0),
                    passes: snap.counts.render_passes ? snap.counts.render_passes.total : 0,
                    triangles: snap.counts.triangles ? snap.counts.triangles.total : 0,
                });
            } finally {
                integration.destroy();
                host.remove();
            }
        }
        const med = (key) => {
            const vals = perRepeat.map((m) => m[key]).filter((v) => Number.isFinite(v)).sort((a, b) => a - b);
            if (!vals.length) return null;
            const mid = Math.floor(vals.length / 2);
            return vals.length % 2 ? vals[mid] : (vals[mid - 1] + vals[mid]) / 2;
        };
        const gpuMs = med('gpuMs');
        cases.push({
            id: c.id,
            category: c.category,
            action: c.action.kind,
            canvas: c.canvas,
            scale: c.scale,
            history: after.length,
            ok: perRepeat.every((m) => m.ok),
            gpuMs,
            gpuUtilPct: gpuMs === null ? null : (gpuMs / FRAME_BUDGET_MS) * 100,
            cpuMs: med('cpuMs'),
            geometryMs: med('geometryMs'),
            syncMs: med('syncMs'),
            bytesUploaded: med('bytesUploaded'),
            draws: med('draws'),
            passes: med('passes'),
            triangles: med('triangles'),
        });
    }

    // 汇总：只看可测的 GPU 用例
    const gpuCases = cases.filter((x) => x.gpuUtilPct !== null);
    const sorted = gpuCases.map((x) => x.gpuUtilPct).sort((a, b) => a - b);
    const pick = (p) => (sorted.length ? sorted[Math.min(sorted.length - 1, Math.floor(p * (sorted.length - 1)))] : null);
    const adapter = await (async () => {
        try {
            const ad = await navigator.gpu.requestAdapter();
            const info = ad && ad.info ? ad.info : {};
            return { vendor: info.vendor || '', architecture: info.architecture || '', description: info.description || '' };
        } catch { return null; }
    })();
    const summary = {
        cases: cases.length,
        gpuCases: gpuCases.length,
        allOk: cases.every((x) => x.ok),
        gpuUtilPct: {
            mean: sorted.length ? sorted.reduce((a, b) => a + b, 0) / sorted.length : null,
            p50: pick(0.5), p95: pick(0.95), max: sorted.length ? sorted[sorted.length - 1] : null,
        },
        cpuMs: {
            mean: cases.length ? cases.reduce((a, b) => a + (b.cpuMs || 0), 0) / cases.length : null,
            max: cases.reduce((a, b) => Math.max(a, b.cpuMs || 0), 0),
        },
    };
    return { cases, summary, adapter, probeEnabled: probe_enabled() };
}


/**
 * 真机 GPU「缩放中途降 DPR 缓冲」探针。
 *
 * 与 Node 版 tests/canvas/wgpu/bench/zoom-buffer-probe.mjs 同场景：
 * 4K 画布、N 笔、从 scaleFrom 连续缩放到 scaleTo，最后收尾。
 * 区别：这里跑在真实 WebGPU 设备上，wall/CPU 时间包含真实纹理创建/销毁、
 * 交换链 ResizeBuffers 与真实像素渲染；GPU pass 读数来自探针 timestamp-query
 * （本机 Intel/D3D12 可能为 0 或陈旧值，读数为 null/0 时以 wallMs 为准）。
 *
 * @param {Object} [options]
 * @param {number} [options.canvasW] @param {number} [options.canvasH]
 * @param {number} [options.strokes] 笔画数
 * @param {number} [options.frames] 缩放采样帧数
 * @param {number} [options.scaleFrom] @param {number} [options.scaleTo]
 * @param {boolean} [options.buffer] 是否开启缩放降 DPR 缓冲
 */
export async function run_zoom_buffer_probe(options = {}) {
    const {
        canvasW = 3840, canvasH = 2160, strokes: strokeCount = 1000, frames = 20,
        scaleFrom = 4, scaleTo = 0.5, buffer = true,
        tileCols = 4, tileRows = 4, screenW = 1280, screenH = 800,
    } = options;
    await install_timestamp_query();
    probe_set_enabled(true);
    const cfg = {
        annotationBackend: 'webgpu', canvasW, canvasH,
        tileCols, tileRows, screenW, screenH,
        baseDpr: 1, dprMin: 1, dprMax: 4, wgpuDprMax: 4, dprStep: 0.25,
        wgpuZoomDprBuffer: !!buffer,
        penColor: '#3498db', penWidth: 5, eraserSize: 20, penEffectMode: 'off',
    };
    const palette = ['#3498db', '#e74c3c', '#2ecc71', '#9b59b6', '#e67e22', '#111111'];
    const strokes = [];
    const cols = Math.max(1, Math.round(Math.sqrt(strokeCount * canvasW / canvasH)));
    const rowsN = Math.ceil(strokeCount / cols);
    for (let i = 0; i < strokeCount; i++) {
        const x0 = 30 + (i % cols) * ((canvasW - 60) / cols);
        const y0 = 30 + Math.floor(i / cols) * ((canvasH - 60) / rowsN);
        const points = [];
        let x = x0;
        for (let k = 0; k < 12; k++) {
            const nx = x + 9;
            const ny = y0 + Math.sin((k + i) * 0.6) * 7;
            points.push({ fromX: x, fromY: y0, toX: nx, toY: ny });
            x = nx;
        }
        strokes.push({ type: 'draw', color: palette[i % palette.length], lineWidth: 4 + (i % 4), points });
    }
    const state = { scale: scaleFrom, canvasX: 0, canvasY: 0 };
    const focusX = canvasW / 2, focusY = canvasH / 2;
    const place = (scale) => {
        state.scale = scale;
        state.canvasX = screenW / 2 - focusX * scale;
        state.canvasY = screenH / 2 - focusY * scale;
    };
    const viewOf = (scale) => {
        const s = Math.max(0.01, scale);
        return {
            canvasX: state.canvasX, canvasY: state.canvasY, scale,
            visibleRect: {
                x: Math.max(0, -state.canvasX / s),
                y: Math.max(0, -state.canvasY / s),
                width: Math.min(canvasW, screenW / s),
                height: Math.min(canvasH, screenH / s),
                padding: 0,
            },
            space: 'canvas',
        };
    };
    const countOf = (snap, name) => {
        const entry = snap.counts && snap.counts[name];
        return entry ? entry.total : 0;
    };
    const snapshotRow = (step, scale, wallMs, syncMs, snap, mem) => ({
        step, scale,
        targetDpr: calc_annotation_dpr(scale, cfg),
        wallMs, syncMs, renderMs: wallMs - syncMs,
        gpuMs: gpuMsOf(snap),
        mem: { tileBytes: mem.tileBytes, swapchainBytes: mem.swapchainBytes, residentBytes: mem.residentBytes, geometryCacheBytes: mem.geometryCacheBytes, totalBytes: mem.totalBytes, readyTiles: mem.readyTiles },
        visibleTiles: mem.readyTiles,
        counters: {
            downgrades: countOf(snap, 'zoom_dpr_downgrades'),
            offscreenEvicted: countOf(snap, 'zoom_offscreen_evicted'),
            settleEvicted: countOf(snap, 'settle_offscreen_evicted'),
            newTiles: countOf(snap, 'sync_new_tiles'),
            texturesCreated: countOf(snap, 'textures_created'),
            swapchainResizes: countOf(snap, 'swapchain_resizes'),
            buffersCreated: countOf(snap, 'buffers_created'),
            bytesUploaded: countOf(snap, 'bytes_uploaded'),
            geometryCacheMisses: countOf(snap, 'geometry_cache_misses'),
            residentRebuilds: countOf(snap, 'resident_rebuilds'),
            tilesRendered: countOf(snap, 'tiles_rendered'),
            renderPasses: countOf(snap, 'render_passes'),
            drawCalls: countOf(snap, 'draw_indexed_calls'),
        },
    });

    const host = document.createElement('div');
    host.style.cssText = 'position:fixed;left:0;top:0;width:100vw;height:100vh;overflow:hidden;opacity:0;pointer-events:none;';
    document.body.appendChild(host);
    const integ = create_wgpu_integration({
        container: host,
        getConfig: () => cfg,
        getState: () => state,
        getStrokes: () => strokes,
    });
    const rows = [];
    try {
        place(scaleFrom);
        probe_reset();
        let t0 = performance.now();
        await integ.render_all(strokes, viewOf(scaleFrom));
        let wall = performance.now() - t0;
        rows.push(snapshotRow('cold', scaleFrom, wall, 0, probe_snapshot(), integ.memory_stats()));

        const logRatio = Math.log(scaleTo / scaleFrom);
        for (let k = 1; k <= frames; k++) {
            const scale = scaleFrom * Math.exp(logRatio * (k / frames));
            place(scale);
            probe_reset();
            t0 = performance.now();
            integ.sync_view(viewOf(scale), { deferDpr: true });
            const tAfterSync = performance.now();
            await integ.when_idle();
            wall = performance.now() - t0;
            rows.push(snapshotRow(`defer#${k}`, scale, wall, tAfterSync - t0,
                probe_snapshot(), integ.memory_stats()));
        }

        place(scaleTo);
        probe_reset();
        t0 = performance.now();
        integ.sync_view(viewOf(scaleTo));
        const tAfterSync = performance.now();
        await integ.when_idle();
        wall = performance.now() - t0;
        rows.push(snapshotRow('settle', scaleTo, wall, tAfterSync - t0,
            probe_snapshot(), integ.memory_stats()));
    } finally {
        integ.destroy();
        try { host.remove(); } catch { /* noop */ }
    }
    const sum = (field) => rows.reduce((acc, r) => acc + (Number(r.counters[field]) || 0), 0);
    const peak = (field) => rows.reduce((acc, r) => Math.max(acc, r.mem[field] || 0), 0);
    const zoomRows = rows.filter((r) => r.step.startsWith('defer#'));
    return {
        ok: true,
        config: { canvasW, canvasH, strokes: strokeCount, frames, scaleFrom, scaleTo, buffer: !!buffer },
        rows,
        summary: {
            zoomWallMs: zoomRows.reduce((acc, r) => acc + r.wallMs, 0),
            zoomSyncMs: zoomRows.reduce((acc, r) => acc + r.syncMs, 0),
            settleWallMs: rows.find((r) => r.step === 'settle')?.wallMs || 0,
            peakTileMB: peak('tileBytes') / 1048576,
            peakSwapchainMB: peak('swapchainBytes') / 1048576,
            peakResidentMB: peak('residentBytes') / 1048576,
            peakTotalMB: peak('totalBytes') / 1048576,
            totalDowngrades: sum('downgrades'),
            totalOffscreenEvicted: sum('offscreenEvicted') + sum('settleEvicted'),
            totalTexturesCreated: sum('texturesCreated'),
            totalSwapchainResizes: sum('swapchainResizes'),
            totalBytesUploaded: sum('bytesUploaded'),
            totalGeometryCacheMisses: sum('geometryCacheMisses'),
            totalResidentRebuilds: sum('residentRebuilds'),
            totalTilesRendered: sum('tilesRendered'),
        },
    };
}
