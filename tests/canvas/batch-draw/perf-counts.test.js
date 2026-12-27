/**
 * canvas/batch-draw/perf-counts.test.js — PERF-PROBE(P3) 输入热路径计数守护
 *
 * 覆盖 batch-draw.js 的 P3 计数点（input_points / sink_submits / sink_batch_k /
 * sink_batches，2026-12 性能第 1 批）：
 *  - 计数正确性：输入点逐次计数；双闸门命中逐次计数（sink_batch_k = 提交时
 *    队列长度）；_sink_submit_batch 入口逐次计数（含 handle_end 残留补齐——
 *    sink_batches 与 sink_submits 之差即非闸门路径）；
 *  - 双闸门行为画像：K 满批（batch_k >= K）vs 10ms 时间闸门（稀疏输入不等 K，
 *    batch_k < K）——验证 K=3 收益在真实输入节奏下不衰减的数据来源；
 *  - 禁用态零开销：探针关闭时计数全零，且 sink 提交行为（次数/内容）与启用态
 *    逐项一致（计数是纯插入，不改变提交节奏）。
 *
 * 进程模型假设：node --test 每文件独立进程；全局桩互不影响。
 */
import { test, describe, beforeEach, afterEach } from 'node:test';
import assert from 'node:assert/strict';
import {
    installBrowserEnv,
    installRafQueue,
    installFakeClock,
    createRecordingCtx,
} from '../../helpers/env.js';
import '../../helpers/browser-prelude.js'; // 必须早于 batch-draw 安装 window/document
import '../../../src/modules/canvas/batch-draw.js';
import {
    probe_set_enabled, probe_snapshot, probe_reset,
} from '../../../src/modules/canvas/wgpu/wgpu-perf-probe.js';

installBrowserEnv(); // window = globalThis

const seg = (fromX, fromY, toX, toY, extra = {}) => ({
    type: 'draw', color: '#ff0000', lineWidth: 6,
    fromX, fromY, toX, toY, ...extra,
});

/** 记录型 sink（与 preview-batch.test.js 同款） */
function makeSink(batching) {
    return {
        submits: [],
        tails: [],
        batching,
        submit_segments(items) { this.submits.push(items); return Promise.resolve(true); },
        end(tail) { this.tails.push(tail); return Promise.resolve(true); },
    };
}

// ==================== 环境 ====================

let m;
let raf;
let clock;

function setupManager() {
    m = globalThis.window.batchDrawManager;
    m.set_preview_sink(null);
    m.drawTimes.length = 0;
    m.commandCounts.length = 0;
    m.currentFps = 60;
    m.drawInterval = 1000 / 60;
    m.lastAdjustTime = -1e9;
    m._totalSegments = 0;
    const rec = createRecordingCtx();
    m._overlayCanvas = { width: 800, height: 600, style: { visibility: '' } };
    m._overlayCtx = rec.ctx;
    m._overlayDpr = 1;
    m._overlayTransformScale = 0;
    m._overlayTransformX = 0;
    m._overlayTransformY = 0;
    m._boundsBoxPool.length = 0;
    m._erasePathPool.length = 0;
    m._eraseEntryPool.length = 0;
    raf = installRafQueue();
    globalThis.window.state = { scale: 1, canvasX: 0, canvasY: 0 };
    globalThis.window.get_pen_effect_mode = () => globalThis.window.DRAW_CONFIG.penEffectMode || 'off';
    return m;
}

beforeEach(() => {
    globalThis.window.DRAW_CONFIG = {
        penMinWidthRatio: 0.4, canvasW: 1920, canvasH: 1080,
        penColor: '#3498db', penWidth: 5, eraserSize: 20,
        ellipseStrokeEnabled: false, penEffectMode: 'off',
    };
    setupManager();
    probe_set_enabled(false);   // 默认禁用（用例内显式开启）
});

afterEach(() => {
    if (clock) { clock.restore(); clock = null; }
    m.batch_draw_delete_all();
});

/**
 * 一次落笔：每点一个命令 + 一次 RAF flush（= 真实 inputMove → RAF 节奏）。
 * @param {number} stepMs 每点之间的时钟步进（>10 触发时间闸门，<10 只走 K 满批）
 */
function runStroke(sink, list, stepMs) {
    clock = installFakeClock(1000);
    m.set_preview_sink(sink);
    m.batch_draw_init_start();
    for (const c of list) {
        clock.advance(stepMs);
        m.lastDrawTime = performance.now();
        m.batch_draw_create_command(c.type, c.fromX, c.fromY, c.toX, c.toY, c.color, c.lineWidth);
        raf.flush();
    }
    m.batch_draw_handle_flush();
    m.batch_draw_handle_end();
}

const points = (n) => Array.from({ length: n }, (_, i) => seg(i * 10, 0, i * 10 + 10, 0));

/** 快照计数取值（缺失 = 0） */
const cnt = (snap, name) => (snap.counts[name] ? snap.counts[name].total : 0);

// ==================== A. K 满批节奏 ====================

describe('P3 计数 — K 满批（步进 1ms：时间闸门不触发）', () => {
    test('6 点 / K=3：input_points=6，闸门命中 2 次（batch_k 均 =3），sink_batches=2', () => {
        probe_set_enabled(true);
        probe_reset();
        const sink = makeSink(3);
        runStroke(sink, points(6), 1);

        assert.equal(sink.submits.length, 2, '6 段 / K=3 = 2 次提交（行为基准）');
        const snap = probe_snapshot();
        assert.equal(cnt(snap, 'input_points'), 6, '输入点逐次计数');
        assert.equal(cnt(snap, 'sink_submits'), 2, '双闸门命中 2 次');
        assert.equal(cnt(snap, 'sink_batches'), 2, '提交调用 2 次（无残留补齐）');
        // sink_batch_k 总量 = 2 批 × 3 段（分布全部为 K 满批 → 无时间闸门放行）
        assert.equal(cnt(snap, 'sink_batch_k'), 6);
        // 计数语义：batch-draw 计数不依赖帧圈定（sink 替身无渲染器帧）——
        // 全时段总量始终入账，帧明细为 0 帧
        assert.equal(snap.frames.total, 0, '无渲染器帧（计数走全时段总量）');
    });

    test('7 点 / K=3：handle_end 残留补齐 → sink_batches=3 > sink_submits=2', () => {
        probe_set_enabled(true);
        probe_reset();
        const sink = makeSink(3);
        runStroke(sink, points(7), 1);

        // 闸门：第 3、6 点各满批一次（6 段）；残留 1 段由 handle_end 补齐
        assert.equal(sink.submits.length, 3, '2 次闸门提交 + 1 次收尾补齐（行为基准）');
        const snap = probe_snapshot();
        assert.equal(cnt(snap, 'input_points'), 7);
        assert.equal(cnt(snap, 'sink_submits'), 2, '闸门命中仅 2 次');
        assert.equal(cnt(snap, 'sink_batches'), 3, '入口计数含收尾路径（差值 = 非闸门调用）');
        assert.equal(cnt(snap, 'sink_batch_k'), 6, 'batch_k 只记闸门路径的队列长度');
    });
});

// ==================== B. 时间闸门节奏 ====================

describe('P3 计数 — 时间闸门（步进 15ms > 10ms：稀疏输入不等 K）', () => {
    test('5 点 / K=3：每 flush 即提交（batch_k 均 =1 < K），5 次命中', () => {
        probe_set_enabled(true);
        probe_reset();
        const sink = makeSink(3);
        runStroke(sink, points(5), 15);

        assert.equal(sink.submits.length, 5, '时间闸门逐 flush 放行（行为基准）');
        const snap = probe_snapshot();
        assert.equal(cnt(snap, 'input_points'), 5);
        assert.equal(cnt(snap, 'sink_submits'), 5, '时间闸门命中 5 次');
        assert.equal(cnt(snap, 'sink_batches'), 5);
        assert.equal(cnt(snap, 'sink_batch_k'), 5, '5 次 × 队列 1 段');
        // 揭示「双闸门命中率」：batch_k 均值 < K → 时间闸门主导（稀疏输入画像）
        assert.ok(cnt(snap, 'sink_batch_k') / cnt(snap, 'sink_submits') < 3,
            '平均批大小 < K：时间闸门放行的稀疏输入');
    });
});

// ==================== C. 禁用态零开销 ====================

describe('P3 计数 — 禁用态（零开销 + 行为零变化）', () => {
    test('探针关闭：计数全零，且提交节奏/内容与启用态逐项一致', () => {
        // 启用态基准
        probe_set_enabled(true);
        probe_reset();
        const sinkOn = makeSink(3);
        runStroke(sinkOn, points(7), 1);
        const snapOn = probe_snapshot();
        assert.ok(cnt(snapOn, 'input_points') > 0, '启用态有数据');

        // 禁用态同一流程
        probe_set_enabled(false);
        const sinkOff = makeSink(3);
        runStroke(sinkOff, points(7), 1);
        const snapOff = probe_snapshot();
        assert.equal(snapOff.frames.total, 0, '禁用态零帧');
        assert.deepEqual(snapOff.counts, {}, '禁用态零计数');

        // 行为零变化：提交次数与每批段数逐项一致
        assert.equal(sinkOff.submits.length, sinkOn.submits.length, '提交次数一致');
        assert.deepEqual(
            sinkOff.submits.map((b) => b.length),
            sinkOn.submits.map((b) => b.length),
            '每批段数一致（计数不改变提交节奏）',
        );
    });

    test('非合并 sink（逐 flush 提交）：sink_submits/sink_batch_k 恒零，sink_batches 只记入口', () => {
        probe_set_enabled(true);
        probe_reset();
        const sink = makeSink(undefined);   // 未声明 batching → 不合并
        runStroke(sink, points(4), 1);

        assert.equal(sink.submits.length, 4, '逐 flush 一提交（行为基准）');
        const snap = probe_snapshot();
        assert.equal(cnt(snap, 'input_points'), 4);
        assert.equal(cnt(snap, 'sink_submits'), 0, '双闸门计数只在合并模式');
        assert.equal(cnt(snap, 'sink_batch_k'), 0);
        assert.equal(cnt(snap, 'sink_batches'), 0, '非合并路径不经 _sink_submit_batch');
    });
});
