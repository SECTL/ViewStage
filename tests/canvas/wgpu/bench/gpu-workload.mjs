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
 * 实时预览 stage 的真机探针：50 笔历史铺底 + 20 次增量提交 + 收尾。
 * 重点验证子矩形呈现（画布收缩到笔画包络盒）在真机无校验错误、尺寸正确，
 * 并给出每次提交的 GPU 近似读数（timestamp 可能不可靠，见文件头说明）。
 */
export async function run_preview_probe() {
    await install_timestamp_query();
    probe_set_enabled(true);
    const cfg = {
        annotationBackend: 'webgpu', canvasW: 1280, canvasH: 720,
        penColor: '#3498db', penWidth: 5, eraserSize: 20, penEffectMode: 'off',
        baseDpr: 1, dprMin: 1, dprMax: 4, dprStep: 0.25,
    };
    const state = { scale: 1, canvasX: 0, canvasY: 0 };
    const history = Array.from({ length: 50 }, (_, k) => synthetic_stroke(80 + (k % 5) * 200, 80 + Math.floor(k / 5) * 60, 12, k));
    const host = document.createElement('div');
    host.style.cssText = 'position:fixed;left:0;top:0;width:1280px;height:720px;overflow:hidden;opacity:0;pointer-events:none;';
    document.body.appendChild(host);
    const stage = create_preview_stage({
        container: host, getConfig: () => cfg, getState: () => state,
        getStrokes: () => history, space: 'canvas',
    });
    const frames = [];
    let ok = await stage.begin(history);
    const beginOk = ok;
    for (let i = 0; i < 20; i++) {
        const items = [{
            type: 'draw', color: '#ff0000', lineWidth: 6,
            fromX: 200 + i * 14, fromY: 300, toX: 214 + i * 14, toY: 300 + (i % 2 ? 8 : -8),
        }];
        probe_reset();
        const t0 = performance.now();
        ok = await stage.submit_segments(items);
        const cpuMs = performance.now() - t0;
        const snap = probe_snapshot();
        frames.push({
            ok, cpuMs, gpuMs: gpuMsOf(snap),
            canvas: stage.canvas ? {
                w: parseFloat(stage.canvas.style.width),
                h: parseFloat(stage.canvas.style.height),
                left: parseFloat(stage.canvas.style.left),
                top: parseFloat(stage.canvas.style.top),
                backingW: stage.canvas.width,
                backingH: stage.canvas.height,
            } : null,
        });
    }
    await stage.end([]);
    stage.destroy();
    host.remove();
    const last = frames[frames.length - 1];
    return {
        beginOk,
        allOk: frames.every((f) => f.ok),
        frames,
        surface: last ? last.canvas : null,
        fullSurface: { w: cfg.canvasW, h: cfg.canvasH },
        presentShrunk: !!last && last.canvas.w < cfg.canvasW && last.canvas.h < cfg.canvasH,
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
