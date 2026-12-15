#!/usr/bin/env node
/**
 * tests/canvas/wgpu/bench/bench-node.mjs
 *
 * 真实内容语料的 Node 基准：用 fake GPU（tests/helpers/fake-gpu.js）驱动
 * **当前** WebGPU 批注管线（wgpu-integration → wgpu-renderer → 几何层），
 * 开启内置性能探针（wgpu-perf-probe.js）采集每用例的 CPU / 上传 / 提交指标。
 *
 * 每用例的「事件」模型（与真实交互一致）：先把事件前的历史渲染到表面
 * （warmup，冷启动指标单独记录），再渲染事件后的状态并测量：
 *   append / erase → 历史 + 事件笔画（驻留管线应只镶嵌/上传新增笔画）
 *   undo           → 历史去掉最后一笔（驻留管线整表重建）
 *   view           → 历史不变、DPR 改变（表面失效 → 全量重绘）
 * 每次重复都新建 fake GPU / 接入层，保证重复之间互不影响、数字可复现。
 *
 * 用法：
 *   node tests/canvas/wgpu/bench/bench-node.mjs
 *   node tests/canvas/wgpu/bench/bench-node.mjs --repeat 1 --filter dense
 *   node tests/canvas/wgpu/bench/bench-node.mjs --json bench-out.json
 *
 * 选项：
 *   --json <path>    把全部原始数字写成 JSON（每用例 + 每次重复 + 聚合）
 *   --filter <str>   只跑 id 或 category 包含该子串的用例
 *   --repeat <N>     每用例重复 N 次取中位数（默认 3；每次含一次 warmup）
 *
 * 确定性：语料由 LCG 生成；除耗时外，所有计数（字节 / draw / pass /
 * buffer / texture / run / stroke / triangle）在相同代码与 Node 版本上逐次一致。
 */
import { writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { installBrowserEnv, installNavigator } from '../../../helpers/env.js';
import { createFakeAnnotationCanvas, createFakeGpu } from '../../../helpers/fake-gpu.js';
import { calc_annotation_dpr, create_wgpu_integration } from '../../../../src/modules/canvas/wgpu/wgpu-integration.js';
import { build_stroke_geometry } from '../../../../src/modules/canvas/wgpu/wgpu-stroke-geometry.js';
import { probe_reset, probe_set_enabled, probe_snapshot } from '../../../../src/modules/canvas/wgpu/wgpu-perf-probe.js';
import { buildCorpus, CATEGORIES } from './real-content-corpus.mjs';

// ==================== CLI ====================

function parseArgs(argv) {
    const args = { json: null, filter: null, repeat: 3, help: false };
    for (let i = 0; i < argv.length; i++) {
        const a = argv[i];
        if (a === '--json') args.json = argv[++i] || null;
        else if (a === '--filter') args.filter = argv[++i] || null;
        else if (a === '--repeat') args.repeat = Math.max(1, parseInt(argv[++i] || '1', 10) || 1);
        else if (a === '--help' || a === '-h') args.help = true;
        else { console.error(`未知参数：${a}`); args.help = true; }
    }
    return args;
}

function printHelp() {
    console.log(`用法：node tests/canvas/wgpu/bench/bench-node.mjs [选项]

  --json <path>    写 JSON 原始结果
  --filter <str>   只跑 id / category 含子串的用例
  --repeat <N>     每用例重复次数（默认 3）
  -h, --help       显示帮助`);
}

// ==================== 环境替身（复用 tests/helpers） ====================

installBrowserEnv();

/** 容器替身：记录 appendChild / removeChild（同 wgpu-integration.test.js） */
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

/** document.createElement('canvas') 替身：返回 fake-gpu 的画布 */
function installDocumentStub(log) {
    globalThis.document = {
        createElement(tag) {
            const canvas = createFakeAnnotationCanvas('webgpu', log);
            canvas.tag = tag;
            canvas.className = '';
            canvas.parentNode = null;
            return canvas;
        },
    };
}

// ==================== 指标收集 ====================

function countOf(snapshot, name) {
    const entry = snapshot.counts && snapshot.counts[name];
    return entry ? entry.total : 0;
}

/** 探针 ring 内某 phase 的总和（一次 render_all 的所有帧相加） */
function phaseSum(snapshot, name) {
    let sum = 0;
    for (const frame of snapshot.ring || []) {
        sum += (frame.phases && frame.phases[name]) || 0;
    }
    return sum;
}

/** 全部 phase 名 → ring 内总和（原始数字，未来新增 phase 也自动收录） */
function collectPhases(snapshot) {
    const out = {};
    for (const frame of snapshot.ring || []) {
        for (const [name, ms] of Object.entries(frame.phases || {})) {
            out[name] = (out[name] || 0) + ms;
        }
    }
    return out;
}

/**
 * 从一次探针快照提取本用例指标。
 * @param {Object} snapshot - probe_snapshot()
 * @param {number} elapsedMs - 本次 render_all 的墙钟毫秒
 */
function extractMetrics(snapshot, elapsedMs) {
    return {
        geometry_build_ms: phaseSum(snapshot, 'geometry_build'),
        resident_sync_ms: phaseSum(snapshot, 'resident_sync'),
        cpu_ms: elapsedMs,
        probe_cpu_ms: snapshot.summary && snapshot.summary.allTime
            ? snapshot.summary.allTime.cpuMsSum : 0,
        bytes_uploaded: countOf(snapshot, 'bytes_uploaded'),
        buffer_writes: countOf(snapshot, 'buffer_writes'),
        draw_calls: countOf(snapshot, 'draw_indexed_calls') + countOf(snapshot, 'erase_draw_calls'),
        render_passes: countOf(snapshot, 'render_passes'),
        buffers_created: countOf(snapshot, 'buffers_created'),
        textures_created: countOf(snapshot, 'textures_created'),
        runs: countOf(snapshot, 'runs'),
        strokes: countOf(snapshot, 'strokes'),
        triangles: countOf(snapshot, 'triangles'),
        noop: countOf(snapshot, 'document_noop'),
        phases: collectPhases(snapshot),
    };
}

/** 中位数（偶数个取平均；空数组返回 0） */
function median(values) {
    if (!values.length) return 0;
    const s = [...values].sort((a, b) => a - b);
    const mid = Math.floor(s.length / 2);
    return s.length % 2 ? s[mid] : (s[mid - 1] + s[mid]) / 2;
}

/** 线性插值百分位（与探针 / numpy 'linear' 一致） */
function percentile(sorted, p) {
    const n = sorted.length;
    if (n === 0) return 0;
    if (n === 1) return sorted[0];
    const idx = p * (n - 1);
    const lo = Math.floor(idx);
    const hi = Math.ceil(idx);
    return sorted[lo] + (sorted[hi] - sorted[lo]) * (idx - lo);
}

/** 聚合：total / mean / p50 / p95 / max */
function aggregate(values) {
    if (!values.length) return { samples: 0, total: 0, mean: 0, p50: 0, p95: 0, max: 0 };
    const sorted = [...values].sort((a, b) => a - b);
    const total = values.reduce((a, b) => a + b, 0);
    return {
        samples: values.length,
        total,
        mean: total / values.length,
        p50: percentile(sorted, 0.5),
        p95: percentile(sorted, 0.95),
        max: sorted[sorted.length - 1],
    };
}

// ==================== 用例执行 ====================

/** 接入层下发的几何选项（与 wgpu-integration.geometry_options 一致 + renderer 默认圆头） */
function geometryOptions(cfg) {
    return {
        penEffectMode: cfg.penEffectMode,
        penMinWidthRatio: cfg.penMinWidthRatio,
        penWidth: cfg.penWidth,
        eraserSize: cfg.eraserSize,
        penColor: cfg.penColor,
        lineCap: 'round',
        lineJoin: 'round',
    };
}

/** 单笔几何的字节数（6 个顶点/索引 buffer 之和） */
function geometryBytes(stroke, cfg) {
    const g = build_stroke_geometry([stroke], geometryOptions(cfg));
    if (!g) return 0;
    let bytes = 0;
    for (const group of [g.draw, g.erase]) {
        if (!group) continue;
        bytes += group.positions.byteLength + group.normals.byteLength
            + group.lineWidths.byteLength + group.sides.byteLength
            + group.colors.byteLength + group.indices.byteLength;
    }
    return bytes;
}

/** 用例的配置（DRAW_CONFIG 形状；用例可选覆盖） */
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

/**
 * 事件前后状态：before 已渲染在表面上，after 是本次要测量的事件结果。
 * @returns {{before:Array, after:Array, viewBefore:Object, viewAfter:Object}}
 */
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
    // view：历史不变，DPR 改变（表面失效 → 全量重绘）
    const altDpr = dpr > 1 ? Math.max(1, dpr / 2) : 2;
    return {
        before: c.strokes,
        after: c.strokes,
        viewBefore: { ...base, dpr: altDpr },
        viewAfter: base,
    };
}

/**
 * 跑一个用例：每次重复都新建 fake GPU / 接入层；warmup 渲染事件前状态，
 * 再测量事件后状态。
 * @param {Object} c - 语料用例
 * @param {number} repeat
 */
async function runCase(c, repeat) {
    const cfg = configFor(c);
    const { before, after, viewBefore, viewAfter } = eventFor(c, cfg);
    // 新笔画的独立几何字节（redundant_upload_ratio 的分母；undo/view 不可算）
    const newStrokeBytes = c.action.stroke ? geometryBytes(c.action.stroke, cfg) : 0;

    let cold = null;
    const perRepeat = [];
    for (let r = 0; r < repeat; r++) {
        const fake = createFakeGpu();
        globalThis.navigator.gpu = fake.gpu;   // navigator 由 installNavigator 注入一次
        const container = makeContainer();
        const integration = create_wgpu_integration({
            container,
            getConfig: () => cfg,
            getState: () => ({ scale: c.scale }),
            getStrokes: () => after,
        });
        try {
            // ---- warmup：把事件前状态渲染到表面（冷启动指标单独保留） ----
            probe_reset();
            const tCold = process.hrtime.bigint();
            const warmOk = await integration.render_all(before, viewBefore);
            const coldMs = Number(process.hrtime.bigint() - tCold) / 1e6;
            if (r === 0) {
                cold = { ...extractMetrics(probe_snapshot(), coldMs), ok: warmOk };
            }

            // ---- 测量：事件渲染 ----
            probe_reset();
            const t0 = process.hrtime.bigint();
            const ok = await integration.render_all(after, viewAfter);
            const elapsedMs = Number(process.hrtime.bigint() - t0) / 1e6;
            const metrics = extractMetrics(probe_snapshot(), elapsedMs);
            metrics.ok = ok;
            perRepeat.push(metrics);
        } finally {
            integration.destroy();
        }
    }

    const steady = {};
    for (const key of Object.keys(perRepeat[0])) {
        if (key === 'ok' || key === 'phases') continue;
        steady[key] = median(perRepeat.map((m) => m[key]));
    }
    steady.ok = perRepeat.every((m) => m.ok);
    steady.redundant_upload_ratio = newStrokeBytes > 0
        ? steady.bytes_uploaded / newStrokeBytes
        : null;
    // 每 phase 的中位数
    const phaseNames = new Set();
    for (const m of perRepeat) for (const k of Object.keys(m.phases)) phaseNames.add(k);
    steady.phases = {};
    for (const name of phaseNames) steady.phases[name] = median(perRepeat.map((m) => m.phases[name] || 0));

    return {
        id: c.id,
        category: c.category,
        action: c.action.kind,
        canvas: c.canvas,
        scale: c.scale,
        history_before: before.length,
        history_after: after.length,
        new_stroke_bytes: newStrokeBytes,
        repeats: repeat,
        ...steady,
        cold: cold && {
            cpu_ms: cold.cpu_ms,
            geometry_build_ms: cold.geometry_build_ms,
            resident_sync_ms: cold.resident_sync_ms,
            bytes_uploaded: cold.bytes_uploaded,
            draw_calls: cold.draw_calls,
            render_passes: cold.render_passes,
            buffers_created: cold.buffers_created,
            textures_created: cold.textures_created,
            runs: cold.runs,
            strokes: cold.strokes,
            triangles: cold.triangles,
            ok: cold.ok,
        },
        per_repeat: perRepeat,
    };
}

// ==================== 输出 ====================

const fmtMs = (v) => `${v.toFixed(2)}ms`;
const fmtBytes = (v) => {
    if (v >= 1024 * 1024) return `${(v / 1024 / 1024).toFixed(1)}MiB`;
    if (v >= 1024) return `${(v / 1024).toFixed(1)}KiB`;
    return `${v}B`;
};
const pad = (s, n) => (String(s).length >= n ? String(s) : String(s) + ' '.repeat(n - String(s).length));
const padL = (s, n) => (String(s).length >= n ? String(s) : ' '.repeat(n - String(s).length) + String(s));

function printCaseRow(row) {
    const ratio = row.redundant_upload_ratio === null ? '-' : `${row.redundant_upload_ratio.toFixed(2)}x`;
    console.log(
        `  ${pad(row.id, 22)} ${pad(`${row.canvas.w}x${row.canvas.h}`, 10)} s${row.scale.toFixed(2)}`
        + ` hist=${padL(row.history_after, 4)} ${pad(row.action, 6)}`
        + ` geo=${pad(fmtMs(row.geometry_build_ms), 9)} sync=${pad(fmtMs(row.resident_sync_ms), 9)}`
        + ` cpu=${pad(fmtMs(row.cpu_ms), 9)}`
        + ` up=${pad(fmtBytes(row.bytes_uploaded), 9)} ratio=${pad(ratio, 7)}`
        + ` draws=${padL(row.draw_calls, 3)} passes=${padL(row.render_passes, 3)}`
        + ` buf=${row.buffers_created} tex=${row.textures_created}`
        + ` tris=${padL(Math.round(row.triangles), 8)}`,
    );
}

function printAggregates(rows) {
    const metrics = [
        ['geometry_build_ms', rows.map((r) => r.geometry_build_ms), (v) => v.toFixed(3)],
        ['resident_sync_ms', rows.map((r) => r.resident_sync_ms), (v) => v.toFixed(3)],
        ['cpu_ms', rows.map((r) => r.cpu_ms), (v) => v.toFixed(3)],
        ['bytes_uploaded', rows.map((r) => r.bytes_uploaded), (v) => String(Math.round(v))],
        ['redundant_upload_ratio', rows.map((r) => r.redundant_upload_ratio).filter((v) => v !== null), (v) => `${v.toFixed(2)}x`],
    ];
    console.log('\n== 聚合（所有已跑用例） ==');
    console.log(`  ${pad('metric', 24)} ${padL('total', 14)} ${padL('mean', 12)} ${padL('p50', 12)} ${padL('p95', 12)} ${padL('max', 12)}`);
    for (const [name, values, fmt] of metrics) {
        const a = aggregate(values);
        console.log(`  ${pad(name, 24)} ${padL(fmt(a.total), 14)} ${padL(fmt(a.mean), 12)} ${padL(fmt(a.p50), 12)} ${padL(fmt(a.p95), 12)} ${padL(fmt(a.max), 12)}`);
    }
    console.log('  （耗时随机器浮动；字节 / 计数类应逐次一致。目标：每事件成本不随历史长度增长。）');
}

// ==================== main ====================

async function main() {
    const args = parseArgs(process.argv.slice(2));
    if (args.help) { printHelp(); return; }

    installNavigator();
    installDocumentStub([]);
    probe_set_enabled(true);

    const corpus = buildCorpus();
    const selected = args.filter
        ? corpus.filter((c) => c.id.includes(args.filter) || c.category.includes(args.filter))
        : corpus;
    if (selected.length === 0) {
        console.error(`--filter "${args.filter}" 没有匹配的用例`);
        process.exitCode = 1;
        return;
    }

    console.log(`ViewStage WebGPU bench — ${selected.length}/${corpus.length} cases, repeat=${args.repeat}, fake GPU`);
    console.log('每用例：warmup 渲染事件前历史 → 测量事件（append/erase/undo/view）；12 类真实批注场景\n');

    const rows = [];
    let lastCategory = null;
    for (const c of selected) {
        if (c.category !== lastCategory) {
            const meta = CATEGORIES.find((m) => m.id === c.category);
            console.log(`[${c.category}] ${meta ? meta.label : ''}`);
            lastCategory = c.category;
        }
        const row = await runCase(c, args.repeat);
        rows.push(row);
        printCaseRow(row);
    }

    printAggregates(rows);

    if (args.json) {
        const out = {
            schema: 'viewstage-wgpu-bench/1',
            runtime: { node: process.version, platform: process.platform, arch: process.arch },
            args: { repeat: args.repeat, filter: args.filter },
            corpus: { cases: corpus.length, categories: CATEGORIES },
            aggregates: {
                geometry_build_ms: aggregate(rows.map((r) => r.geometry_build_ms)),
                resident_sync_ms: aggregate(rows.map((r) => r.resident_sync_ms)),
                cpu_ms: aggregate(rows.map((r) => r.cpu_ms)),
                bytes_uploaded: aggregate(rows.map((r) => r.bytes_uploaded)),
                redundant_upload_ratio: aggregate(rows.map((r) => r.redundant_upload_ratio).filter((v) => v !== null)),
            },
            cases: rows,
        };
        const path = resolve(args.json);
        writeFileSync(path, JSON.stringify(out, null, 2));
        console.log(`\nJSON 已写入：${path}`);
    }
}

main().catch((err) => {
    console.error(err && err.stack ? err.stack : err);
    process.exitCode = 1;
});
