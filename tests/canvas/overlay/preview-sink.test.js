/**
 * canvas/overlay/preview-sink.test.js — 实时预览 sink 会话状态机（审计 P1-4）
 *
 * 锁定不变量：
 *  1. end 排在 in-flight begin（含缓存补放）之后，增量提交次序不乱；
 *  2. begin 的收尾不得在 end 之后把 forwarding 覆盖回 true；
 *  3. 上一笔 begin 未收口时再次 begin 开启新会话，不共享旧 Promise；
 *  4. 失败 sticky + 本笔已提交段原样回放 overlay（不丢段）。
 *
 * 纯状态机测试：stage / batch manager 均为可控替身，不触达 GPU。
 */
import { test, describe } from 'node:test';
import assert from 'node:assert/strict';
import { create_preview_sink } from '../../../src/modules/canvas/preview-sink.js';

const seg = (i) => ({ type: 'draw', fromX: i, fromY: 0, toX: i + 1, toY: 0, color: '#f00', lineWidth: 4 });

/** 可控 stage：记录调用次序，begin 的成败可手动兑现 */
function makeStage() {
    const calls = [];
    const begins = [];
    return {
        calls,
        begin(strokes) {
            calls.push(['begin', strokes.length]);
            let resolve;
            const promise = new Promise((r) => { resolve = r; });
            begins.push({ resolve, promise });
            return promise;
        },
        submit_segments(items) {
            calls.push(['submit', items.length]);
            return Promise.resolve(true);
        },
        end(tail) {
            calls.push(['end', tail.length]);
            return Promise.resolve(true);
        },
        resolve_begin(value = true, index = 0) {
            begins[index].resolve(value);
        },
    };
}

/** 可控 batch manager：记录 overlay 回放 */
function makeBatchManager() {
    return {
        sink: undefined,
        overlayShown: 0,
        replayed: [],
        takePending: [],
        set_preview_sink(s) { this.sink = s; },
        show_overlay() { this.overlayShown++; },
        batch_draw_submit_raw_commands(items) { this.replayed.push(...items); },
        take_sink_pending() { return this.takePending.splice(0); },
    };
}

function makeSink({ stage = makeStage(), bdm = makeBatchManager(), strokes = [] } = {}) {
    const sink = create_preview_sink({
        batching: 3,
        load_stage: async () => stage,
        get_strokes: () => strokes,
        get_batch_manager: () => bdm,
    });
    return { sink, stage, bdm };
}

const tick = () => new Promise((r) => setTimeout(r, 0));

describe('preview-sink — 基本协议', () => {
    test('begin 记录历史，就绪后增量段按序转发，end 收尾', async () => {
        const { sink, stage } = makeSink({ strokes: [{}, {}] });
        const p = sink.begin();
        await tick();
        assert.deepEqual(stage.calls[0], ['begin', 2]);
        stage.resolve_begin(true);
        assert.equal(await p, true);
        assert.equal(sink.ready, true);

        sink.submit_segments([seg(1)]);
        sink.submit_segments([seg(2), seg(3)]);
        await sink.end([seg(4)]);
        assert.deepEqual(stage.calls.slice(1), [
            ['submit', 1], ['submit', 2], ['end', 1],
        ]);
        assert.equal(sink.ready, false);
        assert.equal(sink.forwarding, false);
    });

    test('end 先于 begin 收口：等 begin（含缓存补放）完成后才 end，次序不乱', async () => {
        const { sink, stage } = makeSink();
        const p = sink.begin();
        await tick();                       // begin 已发出，尚未兑现
        sink.submit_segments([seg(1)]);      // 缓存
        sink.submit_segments([seg(2)]);      // 缓存
        const e = sink.end([seg(3)]);        // end 早到
        stage.resolve_begin(true);
        assert.equal(await p, false, 'begin 不得在 end 之后置 forwarding');
        await e;
        assert.deepEqual(stage.calls, [
            ['begin', 0],
            ['submit', 1], ['submit', 1],   // 缓存在 end 之前按序补放
            ['end', 1],
        ]);
        assert.equal(sink.forwarding, false, 'end 之后 forwarding 不得被 begin 覆盖回 true');
    });

    test('上一笔 begin 未收口时再次 begin：新会话，旧会话补放作废', async () => {
        const { sink, stage } = makeSink();
        const p1 = sink.begin();
        await tick();
        sink.submit_segments([seg(1)]);      // 旧会话缓存
        const p2 = sink.begin();             // 新会话（第二笔）
        await tick();
        stage.resolve_begin(true, 0);        // 旧 begin 兑现
        stage.resolve_begin(true, 1);        // 新 begin 兑现
        assert.equal(await p1, false, '旧会话被作废');
        assert.equal(await p2, true);
        // 旧会话缓存的段不得在新会话里补放（新会话自己的缓存为空）
        assert.deepEqual(stage.calls.filter((c) => c[0] === 'submit'), []);
        assert.equal(sink.ready, true);
    });
});

describe('preview-sink — 失败回退（sticky + 回放）', () => {
    test('stage.begin 返回失败：sticky 不可用、卸载 sink、回放已记录段', async () => {
        const { sink, stage, bdm } = makeSink();
        bdm.set_preview_sink(sink);
        const p = sink.begin();
        await tick();
        sink.submit_segments([seg(1)]);
        stage.resolve_begin(false);
        assert.equal(await p, false);
        assert.equal(sink.unavailable, true);
        assert.equal(bdm.sink, null, '失败后必须卸载 sink');
        assert.equal(bdm.overlayShown, 1, '恢复 overlay');
        assert.deepEqual(bdm.replayed, [seg(1)], '已记录段原样回放，不丢段');
        assert.equal(await sink.begin(), false, 'sticky：后续 begin 短路');
    });

    test('batch-draw 残留段也按序追加回放', async () => {
        const { sink, stage, bdm } = makeSink();
        const p = sink.begin();
        await tick();
        sink.submit_segments([seg(1)]);
        bdm.takePending.push(seg(9));
        stage.resolve_begin(false);
        await p;
        assert.deepEqual(bdm.replayed, [seg(1), seg(9)]);
    });

    test('load_stage 抛错：sticky 不可用且不崩溃', async () => {
        const bdm = makeBatchManager();
        const sink = create_preview_sink({
            load_stage: async () => { throw new Error('import 失败'); },
            get_batch_manager: () => bdm,
        });
        assert.equal(await sink.begin(), false);
        assert.equal(sink.unavailable, true);
    });

    test('destroy 幂等：之后 begin/submit 全为空路径', async () => {
        const { sink } = makeSink();
        sink.destroy();
        sink.destroy();
        assert.equal(await sink.begin(), false);
        assert.equal(sink.submit_segments([seg(1)]), null);
    });
});
