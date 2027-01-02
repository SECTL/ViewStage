/**
 * tests/export/history-compact-export.test.js — 历史压缩快照的导出接線（真实模块）
 *
 * 覆盖（本文件，真实 createHistoryCompactor + 注入依赖）：
 *  - draw-only 子集 + 活体层在 WebGPU：走 deps.exportCompactImage（调度器 export_image），
 *    尺寸 = 离屏画布物理像素，读回 PNG 叠到底图画布之上 → toDataURL；
 *  - 含 erase 子集：继续走旧算法 renderStrokesToContext（destination-out 擦到底图），
 *    不触达 GPU 读回（语义决策：快照必须把「已擦掉的底图」烘进去）；
 *  - Canvas2D 回退后端（未 bypass / 调度器未决策）：逐字旧算法，零导出调用；
 *  - 读回失败（null / 图片解码失败）→ 回落旧算法；
 *  - 守卫：loadId / compactSnapshotId 在导出期间变化 → 取消且归还离屏画布；
 *  - 快照簿记：SnapshotCommand 字段 / historyFormatCompact / strokeHistory 重写 /
 *    baseImageURL·baseImageObj 更新 / 瓦片 mark_all / 离屏画布归还；
 *  - 早退：不可压缩命令 / 空命令集 / __HISTORY_ISOLATED。
 */
import { test, describe, beforeEach, afterEach } from 'node:test';
import assert from 'node:assert/strict';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';
import { installBrowserEnv, createRecordingCtx } from '../helpers/env.js';
import { createHistoryCompactor } from '../../src/modules/canvas/history-compactor.js';
import { renderStrokesToContext } from '../../src/modules/canvas/stroke-renderer.js';
import { renderEraseStroke } from '../../src/modules/eraser/eraser.js';

installBrowserEnv();

const here = dirname(fileURLToPath(import.meta.url));

class Path2DStub {
    constructor() { this.ops = []; }
    moveTo(x, y) { this.ops.push(['moveTo', x, y]); }
    lineTo(x, y) { this.ops.push(['lineTo', x, y]); }
    closePath() { this.ops.push(['closePath']); }
}

/** Image 替身：可控 onload/onerror，记录 src */
class FakeImage {
    constructor() { this._src = ''; this.width = 0; this.height = 0; }
    set src(value) {
        this._src = value;
        FakeImage.created.push(this);
        Promise.resolve().then(() => {
            if (FakeImage.failUrls.includes(value)) this.onerror?.();
            else this.onload?.();
        });
    }
    get src() { return this._src; }
}
FakeImage.created = [];
FakeImage.failUrls = [];

const drawStroke = (extra = {}) => ({
    type: 'draw',
    color: '#3498db',
    points: [
        { fromX: 10, fromY: 10, toX: 60, fromY2: 0, toY: 40 },
        { fromX: 60, fromY: 40, toX: 120, toY: 90 },
    ],
    lineWidth: 8,
    ...extra,
});

const eraseStroke = (extra = {}) => ({
    ...drawStroke(),
    type: 'erase',
    eraserSize: 30,
    ...extra,
});

const OFFSCREEN_W = 640;
const OFFSCREEN_H = 480;

/** 装配压缩器环境 */
function build(options = {}) {
    const {
        bypass = true,
        strokes = [drawStroke(), drawStroke({ color: '#ef4444' })],
        exportResult = 'data:image/png;base64,GPU-SUBSET',
        canCompact = () => true,
    } = options;

    const state = {
        strokeHistory: [...strokes],
        baseImageURL: 'data:image/png;base64,BEFORE',
        baseImageObj: { __baseImage: true },
        baseImageLoadId: 0,
        compactSnapshotId: 0,
    };
    const { ctx, calls } = createRecordingCtx();
    const offscreen = {
        canvas: {
            width: OFFSCREEN_W,
            height: OFFSCREEN_H,
            toDataURL: () => 'data:image/png;base64,AFTER',
        },
        ctx,
    };
    const fetched = [];
    const released = [];
    const exportCalls = [];
    const bypassCalls = [];
    const redraws = [];
    const loadedBaseImages = [];
    const formatted = [];
    const snapshots = [];

    const baseImageObj = state.baseImageObj;
    const deps = {
        state,
        cloneStrokeDeep: (list) => list.slice(),
        fetchOffscreenCanvas: () => { fetched.push(offscreen); return offscreen; },
        releaseOffscreenCanvas: (c) => released.push(c),
        exportCompactImage: async (opts) => { exportCalls.push(opts); return exportResult; },
        wgpuBypassesTiles: () => { bypassCalls.push(true); return bypass; },
        renderAllStrokes: () => redraws.push(true),
        loadBaseImage: (url) => loadedBaseImages.push(url),
        safeScaleFn: () => 1,
        penManager: () => null,
        historyValidateCompact: () => true,
        historyFetchUndoStack: () => [{ can_compact: canCompact, stroke: state.strokeHistory[0] }],
        historyFetchCommandsToCompact: () => state.strokeHistory
            .map((s) => ({ stroke: s, type: 'draw', can_compact: canCompact }))
            .slice(0, options.commandCount ?? state.strokeHistory.length),
        historyFormatCompact: (cmd, count) => formatted.push({ cmd, count }),
        SnapshotCommand: class SnapshotCommand {
            constructor(config) { this.config = config; snapshots.push(this); }
        },
    };

    const compactor = createHistoryCompactor(deps);
    return {
        compactor, deps, state, offscreen, ctx, calls,
        fetched, released, exportCalls, bypassCalls, redraws,
        loadedBaseImages, formatted, snapshots, baseImageObj,
        beforeStrokes: [...strokes],
    };
}

beforeEach(() => {
    FakeImage.created = [];
    FakeImage.failUrls = [];
    globalThis.Image = FakeImage;
    globalThis.window.DRAW_CONFIG = {
        canvasW: 320, canvasH: 240, dpr: 2,
        penColor: '#3498db', penWidth: 5, eraserSize: 20, penEffectMode: 'off',
    };
    globalThis.window.__eraser = { renderEraseStroke };
    globalThis.window.tileRenderer = { mark_all: () => {} };
    globalThis.Path2D = Path2DStub;
});
afterEach(() => {
    delete globalThis.Image;
    delete globalThis.window.DRAW_CONFIG;
    delete globalThis.window.__eraser;
    delete globalThis.window.tileRenderer;
    delete globalThis.window.__HISTORY_ISOLATED;
    delete globalThis.Path2D;
});

// ==================== 路径决策 ====================

describe('历史压缩 — 子集位图路径决策', () => {
    test('draw-only 子集 + WebGPU 接管：走 exportCompactImage，PNG 叠到底图之上', async () => {
        const env = build({ bypass: true });
        await env.compactor.handleCompactStrokes();

        assert.equal(env.bypassCalls.length, 1, '应查询活体层后端');
        assert.equal(env.exportCalls.length, 1);
        assert.deepEqual(env.exportCalls[0].strokes, env.beforeStrokes);
        assert.deepEqual([env.exportCalls[0].width, env.exportCalls[0].height],
            [OFFSCREEN_W, OFFSCREEN_H]);
        // 读回 PNG 以 drawImage 叠上（底图先画）
        const ops = env.calls.map((c) => c.name);
        assert.deepEqual(ops, ['drawImage', 'drawImage']);
        assert.equal(env.calls[0].args[0], env.baseImageObj, '先画底图');
        assert.deepEqual(env.calls[0].args.slice(1), [0, 0, 320, 240]);
        assert.equal(env.calls[1].args[0], FakeImage.created[0], '再叠 GPU 读回层');
        assert.equal(FakeImage.created[0].src, 'data:image/png;base64,GPU-SUBSET');
        assert.deepEqual(env.calls[1].args.slice(1), [0, 0, 320, 240]);
        // 旧算法栅格化未被使用（无 stroke 调用）
        assert.ok(!env.calls.some((c) => c.name === 'stroke'), '不得回落旧算法栅格化');
        assert.equal(env.formatted.length, 1);
    });

    test('draw-only 子集 + Canvas2D 后端：逐字旧算法，零导出调用', async () => {
        const env = build({ bypass: false });
        await env.compactor.handleCompactStrokes();

        assert.equal(env.exportCalls.length, 0, 'Canvas2D 回退后端不得走 GPU 读回');
        assert.equal(env.bypassCalls.length, 1);
        assert.ok(env.calls.some((c) => c.name === 'stroke'), '必须走旧算法栅格化');
        // draw 子集全部 source-over（updateContextState 会对未提供的属性置 undefined，
        // 真实画布忽略非法赋值保持原值，故 undefined 视作 source-over）
        const strokes = env.calls.filter((c) => c.name === 'stroke');
        assert.ok(strokes.length > 0);
        assert.ok(strokes.every((c) => (c.state.globalCompositeOperation || 'source-over') === 'source-over'
            && c.state.globalCompositeOperation !== 'destination-out'),
            'draw 子集必须 source-over（不得出现 destination-out）');
        assert.equal(env.calls[0].args[0], env.baseImageObj, '底图仍在最下层');
    });

    test('含 erase 子集 + WebGPU 接管：继续走旧算法（destination-out 擦到底图）', async () => {
        const strokes = [drawStroke(), eraseStroke(), drawStroke({ color: '#22c55e' })];
        const env = build({ bypass: true, strokes });
        await env.compactor.handleCompactStrokes();

        // 短路：!hasEraseStroke 为假时不必再问后端（决策本身已在子集判定里）
        assert.equal(env.bypassCalls.length, 0, 'erase 子集短路，无需查询后端');
        assert.equal(env.exportCalls.length, 0, 'erase 子集不得走 GPU 读回（透明底无对象可擦）');
        const eraseOps = env.calls.filter((c) => c.name === 'stroke'
            && c.state.globalCompositeOperation === 'destination-out');
        assert.ok(eraseOps.length > 0, 'erase 段必须 destination-out（擦到底图）');
        const drawOps = env.calls.filter((c) => c.name === 'stroke'
            && (c.state.globalCompositeOperation || 'source-over') === 'source-over'
            && c.state.globalCompositeOperation !== 'destination-out');
        assert.ok(drawOps.length > 0, 'draw 段必须 source-over');
        // 保序：destination-out 出现在 draw 之后（子集内交错顺序）
        const firstErase = env.calls.findIndex((c) => c.name === 'stroke'
            && c.state.globalCompositeOperation === 'destination-out');
        const firstDraw = env.calls.findIndex((c) => c.name === 'stroke'
            && (c.state.globalCompositeOperation || 'source-over') === 'source-over');
        assert.ok(firstErase > firstDraw, '必须先画后擦（保序）');
    });

    test('含 erase 子集 + Canvas2D 后端：同样走旧算法', async () => {
        const strokes = [drawStroke(), eraseStroke()];
        const env = build({ bypass: false, strokes });
        await env.compactor.handleCompactStrokes();
        assert.equal(env.exportCalls.length, 0);
        assert.ok(env.calls.some((c) => c.name === 'stroke'
            && c.state.globalCompositeOperation === 'destination-out'));
    });

    test('调度器未初始化（main_wgpu_bypasses_tiles 恒 false）：走旧算法', async () => {
        const env = build({ bypass: false });
        await env.compactor.handleCompactStrokes();
        assert.equal(env.exportCalls.length, 0, '未决策时不得走 GPU 读回');
        assert.ok(env.calls.some((c) => c.name === 'stroke'));
    });

    test('读回返回 null → 回落旧算法栅格化', async () => {
        const env = build({ bypass: true, exportResult: null });
        await env.compactor.handleCompactStrokes();
        assert.equal(env.exportCalls.length, 1);
        assert.ok(env.calls.some((c) => c.name === 'stroke'), 'null → 旧算法栅格化');
        assert.ok(!env.calls.some((c) => c.name === 'drawImage' && c.args[0] instanceof FakeImage),
            '不得叠放读回层');
    });

    test('读回 PNG 解码失败 → 回落旧算法栅格化', async () => {
        FakeImage.failUrls = ['data:image/png;base64,GPU-SUBSET'];
        const env = build({ bypass: true });
        await env.compactor.handleCompactStrokes();
        assert.equal(env.exportCalls.length, 1);
        assert.ok(env.calls.some((c) => c.name === 'stroke'), '解码失败 → 旧算法');
        assert.ok(!env.calls.some((c) => c.name === 'drawImage' && c.args[0] instanceof FakeImage));
    });

    test('strokeHistory 中的 erase 类型（type:"erase"）判定，其余类型视作 draw', async () => {
        const strokes = [drawStroke(), drawStroke({ type: undefined }), eraseStroke()];
        const env = build({ bypass: true, strokes });
        await env.compactor.handleCompactStrokes();
        assert.equal(env.exportCalls.length, 0, '含 erase → 旧算法');
    });
});

// ==================== 取消守卫 ====================

describe('历史压缩 — 导出期间的状态守卫', () => {
    test('loadId 变化（导出期间换了底图）→ 取消并归还离屏画布', async () => {
        const env = build({ bypass: true });
        env.deps.exportCompactImage = async (opts) => {
            env.state.baseImageLoadId += 1;   // 导出窗口内换底图
            return 'data:image/png;base64,GPU-SUBSET';
        };
        await env.compactor.handleCompactStrokes();
        assert.deepEqual(env.released, [env.offscreen]);
        assert.equal(env.formatted.length, 0, '不得写入快照命令');
        assert.equal(env.state.strokeHistory.length, 2, '笔画历史保持原样');
    });

    test('compactSnapshotId 过期（并发的更新压缩）→ 取消并归还离屏画布', async () => {
        const env = build({ bypass: true });
        env.deps.exportCompactImage = async () => {
            env.state.compactSnapshotId += 1;
            return 'data:image/png;base64,GPU-SUBSET';
        };
        await env.compactor.handleCompactStrokes();
        assert.deepEqual(env.released, [env.offscreen]);
        assert.equal(env.formatted.length, 0);
    });
});

// ==================== 快照簿记 ====================

describe('历史压缩 — 快照簿记（GPU 读回成功路径）', () => {
    test('SnapshotCommand 字段 / 格式化 / 历史重写 / 底图换新 / 瓦片 mark_all', async () => {
        const env = build({ bypass: true });
        await env.compactor.handleCompactStrokes();
        await Promise.resolve();
        await Promise.resolve();

        assert.equal(env.formatted.length, 1);
        assert.equal(env.formatted[0].count, 2, '压缩目标数 = 命令数');
        const snap = env.snapshots[0];
        assert.ok(snap, '应构造 SnapshotCommand');
        assert.equal(snap.config.beforeImageURL, 'data:image/png;base64,BEFORE');
        assert.equal(snap.config.afterImageURL, 'data:image/png;base64,AFTER');
        assert.equal(snap.config.beforeStrokes.length, 2, 'beforeStrokes = 压缩前历史');
        assert.equal(snap.config.afterStrokes.length, 0, 'afterStrokes = 剩余历史');
        assert.equal(snap.config.strokeHistoryRef, env.state.strokeHistory);

        // 被压缩的笔画移出历史
        assert.equal(env.state.strokeHistory.length, 0);
        // 新底图
        assert.equal(env.state.baseImageURL, 'data:image/png;base64,AFTER');
        assert.equal(env.formatted[0].cmd, snap);

        // afterImageURL 也要加载回 baseImageObj（onload → mark_all → 归还画布）
        const afterImg = FakeImage.created[1];
        assert.equal(afterImg.src, 'data:image/png;base64,AFTER');
        await Promise.resolve();
        assert.equal(env.state.baseImageObj, afterImg);
        assert.deepEqual(env.released, [env.offscreen], '离屏画布最终归还池');
    });

    test('部分压缩：remaining 笔画保留在历史中', async () => {
        const strokes = [drawStroke(), drawStroke({ color: '#ef4444' }), drawStroke({ color: '#22c55e' })];
        const env = build({ bypass: true, strokes, commandCount: 2 });
        await env.compactor.handleCompactStrokes();
        assert.equal(env.state.strokeHistory.length, 1);
        assert.equal(env.state.strokeHistory[0].color, '#22c55e');
        assert.equal(env.snapshots[0].config.afterStrokes.length, 1);
        assert.equal(env.formatted[0].count, 2);
    });
});

// ==================== 早退 ====================

describe('历史压缩 — 早退路径', () => {
    test('撤销栈含不可压缩命令 → 直接返回（不取离屏画布、不导出）', async () => {
        const env = build({ bypass: true, canCompact: () => false });
        await env.compactor.handleCompactStrokes();
        assert.equal(env.fetched.length, 0);
        assert.equal(env.exportCalls.length, 0);
        assert.equal(env.formatted.length, 0);
    });

    test('空命令集 → 直接返回', async () => {
        const env = build({ bypass: true, commandCount: 0 });
        await env.compactor.handleCompactStrokes();
        assert.equal(env.fetched.length, 0);
        assert.equal(env.exportCalls.length, 0);
    });

    test('__HISTORY_ISOLATED → 直接返回', async () => {
        globalThis.window.__HISTORY_ISOLATED = true;
        const env = build({ bypass: true });
        await env.compactor.handleCompactStrokes();
        assert.equal(env.fetched.length, 0);
        assert.equal(env.exportCalls.length, 0);
    });

    test('initCompaction 排空转后调用 handleCompactStrokes（GPU 读回路径）', async () => {
        const env = build({ bypass: true });
        globalThis.cancelIdleCallback = () => {};
        env.compactor.cancelCompaction();
        let scheduled = null;
        globalThis.requestIdleCallback = (cb) => { scheduled = cb; return 7; };
        env.compactor.initCompaction();
        assert.equal(typeof scheduled, 'function');
        scheduled();
        assert.deepEqual(env.exportCalls.map((o) => o.strokes.length), [2]);
        env.compactor.cancelCompaction();
        globalThis.requestIdleCallback = undefined;
        globalThis.cancelIdleCallback = undefined;
    });
});

// ==================== 1000 笔压缩自锁与检查点回归 ====================

describe('历史压缩 — 防自锁与 WGPU 检查点', () => {
    test('栈首 SnapshotCommand（can_compact=false）不再阻断后续压缩', async () => {
        const env = build({ bypass: true });
        env.deps.historyFetchUndoStack = () => [
            { type: 'snapshot', can_compact: () => false },
            { type: 'draw', can_compact: () => true },
        ];
        await env.compactor.handleCompactStrokes();
        assert.equal(env.exportCalls.length, 1, '旧快照不应阻断新压缩');
        assert.equal(env.formatted.length, 1);
        assert.equal(env.formatted[0].count, 2);
    });

    test('待压缩子集含 ClearCommand（不可压缩）→ 仍跳过压缩', async () => {
        const env = build({ bypass: true });
        env.deps.historyFetchUndoStack = () => [
            { type: 'clear', can_compact: () => false },
        ];
        env.deps.historyFetchCommandsToCompact = () => [
            { type: 'clear', can_compact: () => false },
        ];
        await env.compactor.handleCompactStrokes();
        assert.equal(env.fetched.length, 0);
        assert.equal(env.exportCalls.length, 0);
    });

    test('compactBatchMin 未达阈值不排 idle，达阈值才触发', () => {
        const env = build({ bypass: true, commandCount: 2 });
        env.deps.compactBatchMin = 3;
        globalThis.cancelIdleCallback = () => {};
        env.compactor.cancelCompaction();
        let scheduled = 0;
        globalThis.requestIdleCallback = () => { scheduled++; return 1; };
        env.compactor.initCompaction();
        assert.equal(scheduled, 0);
        env.deps.historyFetchCommandsToCompact = () => [
            { type: 'draw', can_compact: () => true },
            { type: 'draw', can_compact: () => true },
            { type: 'draw', can_compact: () => true },
        ];
        env.compactor.initCompaction();
        assert.equal(scheduled, 1);
        env.compactor.cancelCompaction();
        globalThis.requestIdleCallback = undefined;
        globalThis.cancelIdleCallback = undefined;
    });

    test('WGPU 检查点合并：零 PNG 导出、strokeHistory 保留、undo/redo 等价', async () => {
        const strokes = [drawStroke(), drawStroke({ color: '#ef4444' })];
        class FakeCheckpoint {
            constructor(opts) { Object.assign(this, opts); this.type = 'checkpoint'; }
            undo() {
                for (const cmd of this.commands) {
                    const i = this.strokeHistoryRef.indexOf(cmd.stroke);
                    if (i > -1) this.strokeHistoryRef.splice(i, 1);
                }
                return this.redrawFn && this.redrawFn();
            }
            redo() {
                for (const cmd of this.commands) {
                    if (!this.strokeHistoryRef.includes(cmd.stroke)) this.strokeHistoryRef.push(cmd.stroke);
                }
                return this.redrawFn && this.redrawFn();
            }
        }
        const env = build({ bypass: true, strokes, commandCount: 2 });
        env.deps.CheckpointCommand = FakeCheckpoint;
        await env.compactor.handleCompactStrokes();

        assert.equal(env.exportCalls.length, 0, 'WGPU 下不得做 PNG 读回编码');
        assert.equal(env.fetched.length, 0, 'WGPU 下不得取离屏画布');
        assert.equal(env.formatted.length, 1);
        assert.deepEqual(env.state.strokeHistory, strokes, '检查点不裁剪 strokeHistory');
        const cp = env.formatted[0].cmd;
        assert.equal(cp.commands.length, 2);
        await cp.undo();
        assert.deepEqual(env.state.strokeHistory, []);
        await cp.redo();
        assert.deepEqual(env.state.strokeHistory, strokes);
        assert.equal(env.redraws.length, 2);
    });

    test('待压缩子集含旧检查点 → 按原序展开合并，不回退底图压缩', async () => {
        const strokes = [drawStroke(), drawStroke({ color: '#ef4444' }), drawStroke({ color: '#22c55e' })];
        class FakeCheckpoint {
            constructor(opts) { Object.assign(this, opts); this.type = 'checkpoint'; }
            undo() {
                for (const cmd of this.commands) {
                    const i = this.strokeHistoryRef.indexOf(cmd.stroke);
                    if (i > -1) this.strokeHistoryRef.splice(i, 1);
                }
                return this.redrawFn && this.redrawFn();
            }
            redo() {
                for (const cmd of this.commands) {
                    if (!this.strokeHistoryRef.includes(cmd.stroke)) this.strokeHistoryRef.push(cmd.stroke);
                }
                return this.redrawFn && this.redrawFn();
            }
        }
        const env = build({ bypass: true, strokes, commandCount: 3 });
        env.deps.CheckpointCommand = FakeCheckpoint;
        const oldCmds = [
            { type: 'draw', stroke: strokes[0] },
            { type: 'draw', stroke: strokes[1] },
        ];
        const oldCheckpoint = new FakeCheckpoint({
            commands: oldCmds, strokeHistoryRef: env.state.strokeHistory, redrawFn: () => {},
        });
        env.deps.historyFetchCommandsToCompact = () => [
            oldCheckpoint,
            { type: 'draw', stroke: strokes[2], can_compact: () => true },
        ];
        await env.compactor.handleCompactStrokes();

        assert.equal(env.exportCalls.length, 0, '含旧检查点也不得回退 PNG');
        assert.equal(env.formatted.length, 1);
        const cp = env.formatted[0].cmd;
        assert.equal(env.formatted[0].count, 2, '替换 2 条原命令（旧检查点 + 新笔画）');
        assert.deepEqual(cp.commands.map(c => c.stroke), strokes, '按原序展开');
        await cp.undo();
        assert.deepEqual(env.state.strokeHistory, []);
        await cp.redo();
        assert.deepEqual(env.state.strokeHistory, strokes);
    });
});