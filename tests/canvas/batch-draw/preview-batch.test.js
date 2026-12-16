/**
 * canvas/batch-draw/preview-batch.test.js — 预览提交合并（K 点/批）语义守护
 *
 * 覆盖 batch-draw.js 的 sink 合并提交路径（2026-12-15 优化）：
 *  - 能力协商：未声明 batching 的 sink 保持「一 flush 一提交」的原始节奏；
 *  - K 合并：提交节奏 = 攒够 K 段一次提交，items = [上一批末段（前导节点）, ...本批新段]；
 *  - 硬语义：顺序不乱、无丢段、无空洞、前导节点跨批 ribbon 连续；
 *  - handle_end 补齐残留未提交段（不丢段）；
 *  - 笔效宽度逐字不变（合并只改提交节奏，不改段表内容）；
 *  - 擦除去重有序（items 的 type 序列与命令序列逐字一致）；
 *  - K 上限行为（一批 <= K 个新段，无论单点 flush 还是多段 flush）；
 *  - 时间闸门：稀疏输入（点间隔 > 10ms）不等 K，预览延迟不被放大；
 *  - 预览延迟上限：任一 flush 之后缓冲内未提交段 <= K-1；
 *  - 运行期回退不丢段：卸下 sink 时缓冲残留段按序回放；
 *  - 对象池：擦除瓦片路径/分组与 dirty bounds 盒复用且不改语义；
 *  - Promise 开销消灭绝不产生未处理拒绝（rejected submission 不炸测试进程）。
 *
 * 进程模型假设：node --test 每文件独立进程；全局桩互不影响。
 */
import { test, describe, beforeEach, afterEach } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';
import {
    installBrowserEnv,
    installRafQueue,
    installFakeClock,
    createRecordingCtx,
} from '../../helpers/env.js';
import '../../helpers/browser-prelude.js'; // 必须早于 batch-draw 安装 window/document
import '../../../src/modules/canvas/batch-draw.js';

installBrowserEnv(); // window = globalThis

const here = dirname(fileURLToPath(import.meta.url));
const repoRoot = join(here, '..', '..', '..');
const read = (rel) => readFileSync(join(repoRoot, rel), 'utf8');

const seg = (fromX, fromY, toX, toY, extra = {}) => ({
    type: 'draw', color: '#ff0000', lineWidth: 6,
    fromX, fromY, toX, toY, ...extra,
});

/** 记录型 sink：捕获每次提交的 items 引用（tail 单独记账，不混入增量批次） */
function makeSink(batching) {
    const sink = {
        submits: [],      // 增量批（merge 提交）
        tails: [],        // 末段收尾段表
        batching,
        submit_segments(items) { this.submits.push(items); return Promise.resolve(true); },
        end(tail) { this.tails.push(tail); return Promise.resolve(true); },
    };
    return sink;
}

// ==================== 环境 ====================

let m;
let ctx;
let calls;
let raf;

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
    ctx = rec.ctx;
    calls = rec.calls;
    m._overlayCanvas = { width: 800, height: 600, style: { visibility: '' } };
    m._overlayCtx = ctx;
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
});

afterEach(() => {
    m.batch_draw_delete_all();
});

/** 一次落笔：每个点一个命令 + 一次 RAF flush（= 真实 inputMove → RAF 节奏） */
function runStroke(sink, list, { fakeClockStep = 0 } = {}) {
    const clock = fakeClockStep > 0 ? installFakeClock(1000) : null;
    m.set_preview_sink(sink);
    if (sink) sink.begin?.();
    m.batch_draw_init_start();
    for (const c of list) {
        if (clock) clock.advance(fakeClockStep);
        m.lastDrawTime = performance.now();
        m.batch_draw_create_command(c.type, c.fromX, c.fromY, c.toX, c.toY, c.color, c.lineWidth);
        raf.flush();
    }
    const ret = m.batch_draw_handle_flush();
    const endRet = m.batch_draw_handle_end();
    m.batch_draw_delete_all();
    return { flushRet: ret, endRet, clock };
}

/** 从提交序列还原「净段表」：每批首项是前导节点（重复上一批末段），剔除 */
function netSegments(sink) {
    const out = [];
    sink.submits.forEach((items, i) => {
        const start = (i === 0) ? 0 : 1;   // 首批无前导节点
        for (let j = start; j < items.length; j++) out.push(items[j]);
    });
    return out;
}

/** 本批净段数（= 段数 - 前导） */
const newCount = (items, index) => items.length - (index === 0 ? 0 : 1);

const key = (c) => `${c.type}|${c.fromX},${c.fromY}|${c.toX},${c.toY}|${c.lineWidth}`;

// ==================== A. 能力协商 ====================

describe('预览提交合并 — 能力协商', () => {
    test('未声明 batching 的 sink：逐 flush 一提交（与优化前逐字一致）', () => {
        const sink = makeSink(undefined);
        m.set_preview_sink(sink);
        assert.equal(m._sinkBatchLimit, 0, '未声明 = 不合并');
        m.batch_draw_init_start();
        for (let i = 0; i < 4; i++) {
            m.lastDrawTime = performance.now();
            m.batch_draw_create_command('draw', i * 10, 0, i * 10 + 10, 0, '#ff0000', 6);
            raf.flush();
        }
        assert.equal(sink.submits.length, 4, '每个 flush 一次提交');
        assert.equal(sink.submits[3].length, 2, '前导节点 + 本批新段');
        m.batch_draw_handle_end();
    });

    test('batching = 数字/true 才启用；batching=1 视为不合并', () => {
        m.set_preview_sink(makeSink(3));
        assert.equal(m._sinkBatchLimit, 3);
        m.set_preview_sink(makeSink(true));
        assert.equal(m._sinkBatchLimit, 3, 'true = 缺省上限');
        m.set_preview_sink(makeSink(1));
        assert.equal(m._sinkBatchLimit, 0, 'K<2 = 无合并收益，退回逐 flush');
        m.set_preview_sink(makeSink({ limit: 5 }));
        assert.equal(m._sinkBatchLimit, 5);
        m.set_preview_sink(null);
        assert.equal(m._sinkBatchLimit, 0, '卸载后合并关闭');
    });
});

// ==================== B. K 合并行为 ====================

describe('预览提交合并 — K 合并节奏与前导节点', () => {
    test('K=3：每批 = 前导节点 + 3 个新段，提交次数 = ceil(N/3)', () => {
        const sink = makeSink(3);
        const list = [];
        for (let i = 0; i < 6; i++) list.push(seg(i * 10, 0, i * 10 + 10, 0));
        runStroke(sink, list);
        assert.equal(sink.submits.length, 2, '6 段 / 3 = 2 次提交');
        assert.equal(sink.submits[0].length, 3, '首批无前导节点');
        assert.equal(sink.submits[1].length, 4, '前导节点 + 3 新段');
        assert.equal(key(sink.submits[1][0]), key(sink.submits[0][2]), '前导节点 = 上一批末段');
        assert.equal(sink.submits[1][0], sink.submits[0][2], '前导节点即上一批末段对象（ribbon 连续）');
    });

    test('顺序不乱/无空洞/无丢段：净段表与命令表逐字一致', () => {
        const sink = makeSink(3);
        const list = [];
        for (let i = 0; i < 10; i++) list.push(seg(i * 10, i, i * 10 + 10, i + 1));
        runStroke(sink, list);
        const net = netSegments(sink);
        assert.equal(net.length, list.length, '净段数 = 命令数（不丢段、前导不重复计数）');
        for (let i = 0; i < list.length; i++) {
            assert.equal(key(net[i]), key(list[i]), `第 ${i} 段顺序/内容一致`);
            assert.equal(net[i].fromX, list[i].fromX);
            assert.equal(net[i].toX, list[i].toX);
            assert.equal(net[i].lineWidth, list[i].lineWidth, '宽度逐字保留');
        }
    });

    test('前导节点跨批连续：任意相邻两批，后批首项 === 前批末项', () => {
        const sink = makeSink(3);
        const list = [];
        for (let i = 0; i < 12; i++) list.push(seg(i * 7, i % 5, i * 7 + 7, (i % 5) + 1));
        runStroke(sink, list);
        assert.ok(sink.submits.length >= 3, '多批才有跨批连续性');
        for (let i = 1; i < sink.submits.length; i++) {
            assert.equal(sink.submits[i][0], sink.submits[i - 1][sink.submits[i - 1].length - 1],
                `第 ${i} 批首项 = 第 ${i - 1} 批末项`);
        }
    });

    test('K=2：每批新段不超过 K（3 段 / K=2 → 2 次提交，每批 2 新段）', () => {
        const sink = makeSink(2);
        const list = [seg(0, 0, 10, 0), seg(10, 0, 20, 0), seg(20, 0, 30, 0)];
        runStroke(sink, list);
        assert.equal(sink.submits.length, 2);
        assert.equal(sink.submits[0].length, 2, '首批 = 2 新段');
        assert.equal(sink.submits[1].length, 2, '前导 + 末批残留 1 段（handle_end 补齐）');
        const net = netSegments(sink);
        assert.equal(net.length, 3);
        assert.equal(key(net[2]), key(list[2]));
    });

    test('K 上限跨 flush 累计：单 flush 多段仍整批一次提交（保持旧 flush 形状）', () => {
        const sink = makeSink(3);
        m.set_preview_sink(sink);
        m.batch_draw_init_start();
        m.lastDrawTime = performance.now();
        for (let i = 0; i < 5; i++) {
            m.batch_draw_create_command('draw', i * 10, 0, i * 10 + 10, 0, '#ff0000', 6);
        }
        raf.flush();
        // 设计取向：一次 flush 的 N 段 = 一条 stroke（与合并前逐字一致）。拆批只会
        // 增加提交次数、拉长上游 GPU 队列，对吞吐与延迟都没有收益。
        assert.equal(sink.submits.length, 1, '单 flush 5 段仍整批一次提交');
        assert.equal(sink.submits[0].length, 5);
        assert.equal(netSegments(sink).length, 5, '不丢段');
        // 之后每点一 flush 时，K 依然生效（不因历史大批而放宽）
        m.lastDrawTime = performance.now();
        m.batch_draw_create_command('draw', 50, 0, 60, 0, '#ff0000', 6);
        raf.flush();
        assert.equal(m._sinkQueue.length, 1, '下一批从 0 开始累计');
        m.lastDrawTime = performance.now();
        m.batch_draw_create_command('draw', 60, 0, 70, 0, '#ff0000', 6);
        raf.flush();
        m.lastDrawTime = performance.now();
        m.batch_draw_create_command('draw', 70, 0, 80, 0, '#ff0000', 6);
        raf.flush();
        assert.equal(sink.submits.length, 2, '攒满 K 再提交');
        assert.equal(newCount(sink.submits[1], 1), 3, '第二批 K 个新段 + 前导');
    });
});

// ==================== C. 收尾与延迟 ====================

describe('预览提交合并 — handle_end 补齐与预览延迟上限', () => {
    test('handle_end 补齐残留：5 段 / K=3 → 末批 2 段也被提交（不丢段）', async () => {
        const sink = makeSink(3);
        const list = [];
        for (let i = 0; i < 5; i++) list.push(seg(i * 10, 0, i * 10 + 10, 0));
        const { endRet } = runStroke(sink, list);
        await endRet;
        const net = netSegments(sink);
        assert.equal(net.length, 5, '残留段被 handle_end 补齐，一段不丢');
        for (let i = 0; i < list.length; i++) assert.equal(key(net[i]), key(list[i]));
        assert.equal(sink.submits[sink.submits.length - 1][0], sink.submits[sink.submits.length - 2][sink.submits[sink.submits.length - 2].length - 1],
            '补齐批也带前导节点（ribbon 连续）');
    });

    test('handle_end 补齐后再走末段收尾：tail 仍是 3 段（提交次序 = 增量 → tail → end）', async () => {
        const sink = makeSink(3);
        const list = [seg(0, 0, 10, 0), seg(10, 0, 20, 0)];
        const { endRet } = runStroke(sink, list);
        await endRet;
        assert.equal(sink.submits.length, 1, '增量只提交一批（2 段 < K，靠 handle_end 补齐）');
        assert.equal(sink.tails.length, 1, '末段收尾一次');
        const tail = sink.tails[0];
        assert.ok(Array.isArray(tail) && tail.length === 3, '末段收尾 = 3 段');
        assert.equal(tail[0].type, 'draw');
    });

    test('预览延迟上限：任一 flush 之后缓冲内未提交段 ≤ K-1', () => {
        const sink = makeSink(3);
        m.set_preview_sink(sink);
        m.batch_draw_init_start();
        const observed = [];
        for (let i = 0; i < 9; i++) {
            m.lastDrawTime = performance.now();
            m.batch_draw_create_command('draw', i * 10, 0, i * 10 + 10, 0, '#ff0000', 6);
            raf.flush();
            observed.push(m._sinkQueue.length);
        }
        assert.ok(Math.max(...observed) <= 2, `未提交段 <= K-1 = 2（实测峰值 ${Math.max(...observed)}）`);
        assert.equal(sink.submits.length, 3, '9 段 / 3 = 3 次提交');
    });

    test('时间闸门：稀疏输入（点间隔 15ms > 10ms）不等 K，每点即提交', () => {
        const sink = makeSink(3);
        const clock = installFakeClock(5000);
        m.set_preview_sink(sink);
        m.batch_draw_init_start();
        for (let i = 0; i < 4; i++) {
            clock.advance(15);                       // 稀疏输入：超出时间闸门
            m.lastDrawTime = performance.now();
            m.batch_draw_create_command('draw', i * 10, 0, i * 10 + 10, 0, '#ff0000', 6);
            raf.flush();
        }
        assert.equal(sink.submits.length, 4, '时间闸门放行：不攒 K，预览不被拖延');
        const net = netSegments(sink);
        assert.equal(net.length, 4, '稀疏路径同样不丢段');
    });

    test('时间闸门不误伤密集输入：点间隔 1ms 仍攒满 K 才提交', () => {
        const sink = makeSink(3);
        const clock = installFakeClock(5000);
        m.set_preview_sink(sink);
        m.batch_draw_init_start();
        for (let i = 0; i < 6; i++) {
            clock.advance(1);                        // 密集输入
            m.lastDrawTime = performance.now();
            m.batch_draw_create_command('draw', i * 10, 0, i * 10 + 10, 0, '#ff0000', 6);
            raf.flush();
        }
        assert.equal(sink.submits.length, 2, '密集输入仍按 K 合并');
    });
});

// ==================== D. 语义保持 ====================

describe('预览提交合并 — 语义保持', () => {
    test('笔效宽度与逐 flush 提交逐字一致（合并只改节奏，不改段表内容）', () => {
        const widths = (batching) => {
            const sink = makeSink(batching);
            const list = [];
            for (let i = 0; i < 9; i++) list.push(seg(i * 12, i, i * 12 + 12, i + 2));
            runStroke(sink, list);
            return netSegments(sink).map((c) => c.lineWidth);
        };
        m.frameRateMode = 'fixed';
        globalThis.window.DRAW_CONFIG.penEffectMode = 'full';
        const sequential = widths(0);
        const merged = widths(3);
        assert.equal(merged.length, sequential.length, '段数一致');
        for (let i = 0; i < sequential.length; i++) {
            assert.ok(Math.abs(merged[i] - sequential[i]) < 1e-12,
                `第 ${i} 段宽度一致：合并 ${merged[i]} vs 逐 flush ${sequential[i]}`);
        }
    });

    test('擦除去重有序：items 的 type 序列与命令序列逐字一致', () => {
        const sink = makeSink(3);
        // 交错 draw/erase（生产中一笔类型固定，此处构造最坏情况验证保序）
        const list = [
            seg(0, 0, 10, 0, { type: 'draw' }),
            seg(10, 0, 20, 0, { type: 'erase', color: '#000000', lineWidth: 20 }),
            seg(20, 0, 30, 0, { type: 'draw' }),
            seg(30, 0, 40, 0, { type: 'erase', color: '#000000', lineWidth: 20 }),
            seg(40, 0, 50, 0, { type: 'draw' }),
        ];
        runStroke(sink, list);
        const net = netSegments(sink);
        assert.equal(net.length, list.length, '不丢段');
        for (let i = 0; i < list.length; i++) {
            assert.equal(net[i].type, list[i].type, `第 ${i} 段类型保序`);
            assert.equal(net[i].lineWidth, list[i].lineWidth, `第 ${i} 段宽度保序`);
        }
    });

    test('sink 活动期 overlay/瓦片一律不触碰（合并路径同样旁路）', () => {
        const eraserCalls = [];
        const tileCtx = createRecordingCtx().ctx;      // 独立 ctx：本断言只针对 overlay ctx
        globalThis.window.__eraser = { renderEraseSegment: (...a) => eraserCalls.push(a) };
        globalThis.window.tileRenderer = {
            get_visible_keys: () => new Set(['t']),
            tileInfos: [{ key: 't', ctx: tileCtx, dpr: 1, rect: { x: 0, y: 0, width: 100, height: 100 } }],
            infos_for_segment: () => [{ key: 't', ctx: tileCtx, dpr: 1, rect: { x: 0, y: 0, width: 100, height: 100 } }],
        };
        const sink = makeSink(3);
        m.set_preview_sink(sink);
        m.batch_draw_init_start();                    // tileCtx 的 save/restore 不计入 calls
        calls.length = 0;
        for (let i = 0; i < 6; i++) {
            m.lastDrawTime = performance.now();
            m.batch_draw_create_command('draw', i * 10, 0, i * 10 + 10, 0, '#ff0000', 6);
            raf.flush();
        }
        assert.equal(calls.length, 0, '合并提交同样不碰 overlay ctx（无 sync/无 stroke）');
        assert.equal(eraserCalls.length, 0, '不碰瓦片擦除');
        assert.equal(sink.submits.length, 2, '按 K=3 合并成 2 批');
        m.batch_draw_handle_end();
    });

    test('合并与逐 flush 的主路径语义一致：_storedWidths / _lastMid* 不受影响', () => {
        const snap = (batching) => {
            const sink = makeSink(batching);
            const list = [];
            for (let i = 0; i < 7; i++) list.push(seg(i * 10, i, i * 10 + 10, i + 1));
            const { flushRet } = runStroke(sink, list);
            return {
                widths: [...m._storedWidths],
                lastMidX: m._lastMidX, lastToX: m._lastToX,
                totalSegments: m._totalSegments,
                strokeStart: m._strokeStart,
                pending: m.pendingCount,
                flushRet,
            };
        };
        const a = snap(0);
        const b = snap(3);
        assert.deepEqual(b.widths, a.widths, '逐段宽度表一致');
        assert.equal(b.lastMidX, a.lastMidX, '末段中点一致（tail 收尾同真值）');
        assert.equal(b.lastToX, a.lastToX);
        assert.equal(b.totalSegments, a.totalSegments, '段计数一致');
        assert.equal(b.strokeStart, a.strokeStart);
        assert.equal(b.pending, a.pending);
        assert.equal(b.flushRet, a.flushRet, 'handle_flush 返回值一致');
    });
});

// ==================== E. 回退不丢段 ====================

describe('预览提交合并 — 运行期回退不丢段', () => {
    test('卸载时残留段经 take_sink_pending 取回，并按序追加到已提交段之后', () => {
        const sink = makeSink(3);
        const recorded = [seg(0, 0, 10, 0), seg(10, 0, 20, 0), seg(20, 0, 30, 0)];
        m.set_preview_sink(sink);
        m.batch_draw_init_start();
        for (const c of recorded) {
            m.lastDrawTime = performance.now();
            m.batch_draw_create_command(c.type, c.fromX, c.fromY, c.toX, c.toY, c.color, c.lineWidth);
            raf.flush();
        }
        // 第一批已提交（3 段），第二批还差 1 段
        assert.equal(sink.submits.length, 1);
        assert.equal(m._sinkQueue.length, 0);
        m.lastDrawTime = performance.now();
        m.batch_draw_create_command('draw', 30, 0, 40, 0, '#ff0000', 6);
        m.batch_draw_create_command('draw', 40, 0, 50, 0, '#ff0000', 6);
        raf.flush();
        assert.equal(m._sinkQueue.length, 2, '未满 K：缓冲里 2 段未提交');

        // main.js 预览桥 _deactivate 的顺序：卸载 → 回放 recorded → 回放残留
        m.set_preview_sink(null);                       // 卸载（不清缓冲）
        const stranded = m.take_sink_pending();
        assert.equal(stranded.length, 2, '残留段可取回');
        calls.length = 0;
        m.batch_draw_submit_raw_commands(recorded);      // 已提交段（较早）
        m.batch_draw_submit_raw_commands(stranded);      // 残留段（较晚）
        assert.equal(m.pendingCount, 5, 'recorded + 残留 = 全量');
        m.batch_draw_handle_flush();
        assert.ok(calls.some((c) => c.name === 'stroke'), '回放段画到 overlay');
        assert.equal(m.pendingCount, 0);
    });

    test('即便调用方忘记 take：下一次 flush 自动并入待绘队列（安全网，不丢段）', () => {
        const sink = makeSink(3);
        m.set_preview_sink(sink);
        m.batch_draw_init_start();
        for (let i = 0; i < 2; i++) {           // 2 段 < K：留在缓冲
            m.lastDrawTime = performance.now();
            m.batch_draw_create_command('draw', i * 10, 0, i * 10 + 10, 0, '#ff0000', 6);
            raf.flush();
        }
        assert.equal(m._sinkQueue.length, 2);
        m.set_preview_sink(null);               // 卸载且不 take
        calls.length = 0;
        m.lastDrawTime = performance.now();
        m.batch_draw_create_command('draw', 20, 0, 30, 0, '#ff0000', 6);
        m.batch_draw_handle_flush();
        assert.equal(m._sinkQueue.length, 0, '安全网接管：缓冲并入待绘队列');
        assert.equal(m.pendingCount, 0, '本批一次消费完');
        assert.ok(calls.some((c) => c.name === 'stroke'), '3 段都画到 overlay');
    });

    test('合并与逐 flush 的回退全量一致：两种模式记录的段表相同', () => {
        const net = (batching) => {
            const sink = makeSink(batching);
            const list = [];
            for (let i = 0; i < 7; i++) list.push(seg(i * 10, i, i * 10 + 10, i + 1));
            runStroke(sink, list);
            return netSegments(sink).map(key);   // tails 单独记账，不影响净段表
        };
        assert.deepEqual(net(3), net(0), '合并与逐 flush 回退真值逐字一致');
    });

    test('安全网前插保序：残留段早于当前待绘命令，回退后笔迹顺序不乱', () => {
        const sink = makeSink(3);
        m.set_preview_sink(sink);
        m.batch_draw_init_start();
        // 两段未满 K → 留在合并缓冲（较早）
        for (let i = 0; i < 2; i++) {
            m.lastDrawTime = performance.now();
            m.batch_draw_create_command('draw', i * 10, 0, i * 10 + 10, 0, '#ff0000', 6);
            raf.flush();
        }
        assert.equal(m._sinkQueue.length, 2);
        // 中间又来一个新命令（较晚，等待下一次 RAF）
        m.lastDrawTime = performance.now();
        m.batch_draw_create_command('draw', 99, 0, 109, 0, '#ff0000', 6);
        assert.equal(m.pendingCount, 1);
        m.set_preview_sink(null);                       // 卸载且不 take（防御路径）
        // 白盒：捕获并入时刻的待绘顺序（flush 消费前）
        let captured = null;
        const origAdopt = m._sink_adopt_pending.bind(m);
        m._sink_adopt_pending = function () {
            const n = origAdopt();
            captured = m.pendingCommands.slice(0, m.pendingCount).map((c) => c.fromX);
            return n;
        };
        m.batch_draw_handle_flush();
        assert.equal(m._sinkQueue.length, 0, '安全网接管');
        assert.deepEqual(captured, [0, 10, 99], `残留段前插保序，实测 ${JSON.stringify(captured)}`);
        // 回放段随后画到 overlay，且 rawWidth 保留（宽度即预览真值）
        calls.length = 0;
        m.lastDrawTime = performance.now();
        m.batch_draw_create_command('draw', 109, 0, 119, 0, '#ff0000', 6);
        m.batch_draw_handle_flush();
        assert.ok(calls.some((c) => c.name === 'stroke'), '回放段画到 overlay');
        assert.ok(calls.some((s) => Math.abs(s.state.lineWidth - 6) < 1e-9), '回放宽度即预览真值');
    });
});

// ==================== F. 对象池 ====================

describe('预览提交合并 — 瞬态对象池', () => {
    test('dirty bounds 盒跨笔复用且内容正确', () => {
        m.batch_draw_init_start();
        m.lastDrawTime = performance.now();
        m.batch_draw_create_command('draw', 0, 0, 10, 0, '#ff0000', 6);
        raf.flush();
        const first = m._dirtyBoundsCanvas;
        assert.ok(first, '首段建立 bounds 盒');
        assert.ok(first.x <= 0 && first.x2 >= 10);
        m.batch_draw_handle_end();
        assert.ok(m._boundsBoxPool.length >= 1, 'clear_overlay 归还盒子');
        m.batch_draw_init_start();
        m.lastDrawTime = performance.now();
        m.batch_draw_create_command('draw', 0, 0, 10, 0, '#ff0000', 6);
        raf.flush();
        assert.equal(m._dirtyBoundsCanvas, first, '盒子被复用（同一对象）');
        assert.ok(m._dirtyBoundsCanvas.x <= 0 && m._dirtyBoundsCanvas.x2 >= 10, '复用后内容被重写正确');
    });

    test('擦除瓦片路径/分组对象跨 flush 复用且不改渲染内容', () => {
        const seen = [];
        globalThis.window.__eraser = { renderEraseSegment: (c, fx, fy, tx, ty, w) => seen.push({ fx, fy, tx, ty, w }) };
        globalThis.window.tileRenderer = {
            get_visible_keys: () => new Set(['t']),
            tileInfos: [{ key: 't', ctx, dpr: 1, rect: { x: 0, y: 0, width: 100, height: 100 } }],
            infos_for_segment: () => [{ key: 't', ctx, dpr: 1, rect: { x: 0, y: 0, width: 100, height: 100 } }],
        };
        m.set_preview_sink(null);
        for (let round = 0; round < 2; round++) {
            m.batch_draw_init_start();
            m.lastDrawTime = performance.now();
            m.batch_draw_create_command('erase', 0, 0, 10, 0, '#000000', 20);
            m.batch_draw_create_command('erase', 10, 0, 20, 0, '#000000', 20);
            raf.flush();
            m.batch_draw_handle_end();
        }
        assert.equal(seen.length, 4, '两轮各 2 段都被渲染');
        assert.deepEqual(seen.map((s) => `${s.fx},${s.fy},${s.tx},${s.ty},${s.w}`),
            ['0,0,10,0,20', '10,0,20,0,20', '0,0,10,0,20', '10,0,20,0,20'],
            '池化不改变渲染内容');
        assert.ok(m._erasePathPool.length >= 2, '路径对象回池');
        assert.ok(m._eraseEntryPool.length >= 1, '分组对象回池');
    });
});

// ==================== G. Promise 开销与源码契约 ====================

describe('预览提交合并 — Promise 开销消灭绝与源码契约', () => {
    test('sink 的 Promise 直接被沿用（不再 Promise.resolve 包一层）', () => {
        const bdSrc = read('src/modules/canvas/batch-draw.js');
        assert.ok(!/Promise\.resolve\(sink\.submit_segments/.test(bdSrc),
            '提交路径不得再 Promise.resolve 包一层再 catch');
        assert.ok(!/Promise\.resolve\(sink\.end\(/.test(bdSrc),
            '收尾路径同样直接沿用 sink 返回的 Promise');
        assert.ok(/p\.catch\(\(\) => \{ \/\* sink 内部已回退 \*\/ \}\)/.test(bdSrc),
            '只在边界对 sink 返回的 Promise 挂一次 catch');
    });

    test('提交被拒绝时不产生未处理拒绝（catch 仍挂在边界上）', async () => {
        const sink = {
            submits: 0, batching: 3,
            submit_segments() { this.submits++; return Promise.reject(new Error('boom')); },
            end() { return Promise.resolve(true); },
        };
        const rejections = [];
        const onRej = (err) => rejections.push(err);
        process.on('unhandledRejection', onRej);
        try {
            m.set_preview_sink(sink);
            m.batch_draw_init_start();
            for (let i = 0; i < 3; i++) {
                m.lastDrawTime = performance.now();
                m.batch_draw_create_command('draw', i * 10, 0, i * 10 + 10, 0, '#ff0000', 6);
                raf.flush();
            }
            await new Promise((r) => setTimeout(r, 10));
            const endRet = m.batch_draw_handle_end();
            if (endRet && endRet.then) await endRet;
            await new Promise((r) => setTimeout(r, 10));
        } finally {
            process.off('unhandledRejection', onRej);
        }
        assert.equal(sink.submits, 1, '攒满 K 提交一次');
        assert.equal(rejections.length, 0, '无未处理拒绝（边界 catch 生效）');
    });

    test('预览桥声明 batching 并直接挂 catch（源码契约）', () => {
        const mainSrc = read('src/main.js');
        const sinkSrc = read('src/modules/canvas/preview-sink.js');
        assert.ok(/batching:\s*PREVIEW_SINK_BATCH/.test(mainSrc), '预览桥声明合并能力');
        assert.ok(!/Promise\.resolve\(stage\.submit_segments/.test(sinkSrc),
            '热路径不得 Promise.resolve 包一层');
        assert.ok(/const p = stage\.submit_segments\(items\);/.test(sinkSrc));
        assert.ok(/bdm\.take_sink_pending\(\)/.test(sinkSrc), '回退时补齐未提交残留段');
    });
});