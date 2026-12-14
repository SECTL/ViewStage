/**
 * canvas/context-state.js — Canvas 状态变更最小化写入单元测试
 */
import { test, describe, beforeEach } from 'node:test';
import assert from 'node:assert/strict';
import { resetContextState, updateContextState } from '../../src/modules/canvas/context-state.js';

/** 记录属性写入的可变对象 */
function makeCtx() {
    const writes = [];
    const props = ['strokeStyle', 'fillStyle', 'lineWidth', 'lineCap', 'lineJoin', 'globalCompositeOperation'];
    const ctx = {};
    for (const p of props) {
        Object.defineProperty(ctx, p, {
            get() { return this[`_${p}`]; },
            set(v) { writes.push({ prop: p, value: v }); this[`_${p}`] = v; },
            configurable: true,
        });
    }
    return { ctx, writes };
}

const FULL = {
    strokeStyle: '#3498db',
    fillStyle: '#000000',
    lineWidth: 5,
    lineCap: 'round',
    lineJoin: 'round',
    globalCompositeOperation: 'source-over',
};

beforeEach(() => resetContextState());

describe('resetContextState', () => {
    test('reset 后相同 props 会被完整重写（渲染通道切换的安全语义）', () => {
        const { ctx, writes } = makeCtx();
        updateContextState(ctx, FULL);
        const first = writes.length;
        resetContextState();
        updateContextState(ctx, FULL);
        assert.equal(writes.length, first * 2, 'reset 后必须重写全部 6 个状态');
        assert.equal(writes.length - first, 6);
    });
});

describe('updateContextState — 脏检查', () => {
    test('相同值不重复写入 ctx', () => {
        const { ctx, writes } = makeCtx();
        updateContextState(ctx, FULL);
        assert.equal(writes.length, 6);
        updateContextState(ctx, FULL);
        assert.equal(writes.length, 6, '无变化时 0 次写入');
    });

    test('仅变化的字段触发写入', () => {
        const { ctx, writes } = makeCtx();
        updateContextState(ctx, FULL);
        writes.length = 0;
        updateContextState(ctx, { ...FULL, lineWidth: 9, strokeStyle: '#ff0000' });
        assert.equal(writes.length, 2);
        assert.deepEqual(writes.map(w => w.prop).sort(), ['lineWidth', 'strokeStyle']);
    });

    test('写入顺序固定为对象字面量顺序', () => {
        const { ctx, writes } = makeCtx();
        resetContextState();
        updateContextState(ctx, FULL);
        assert.deepEqual(writes.map(w => w.prop), [
            'strokeStyle', 'fillStyle', 'lineWidth', 'lineCap', 'lineJoin', 'globalCompositeOperation',
        ]);
    });

    test('橡皮擦通道：destination-out 切换被写入一次', () => {
        const { ctx, writes } = makeCtx();
        updateContextState(ctx, FULL);
        writes.length = 0;
        updateContextState(ctx, { ...FULL, globalCompositeOperation: 'destination-out' });
        assert.equal(writes.length, 1);
        assert.equal(writes[0].value, 'destination-out');
        updateContextState(ctx, { ...FULL, globalCompositeOperation: 'destination-out' });
        assert.equal(writes.length, 1, '重复相同通道不再写入');
    });

    test('已知行为：props 缺省键会写入 undefined（null !== undefined）', () => {
        const { ctx, writes } = makeCtx();
        resetContextState();
        updateContextState(ctx, { lineWidth: 5 });
        // 其余 5 个键为 undefined 且 _state 中为 null → 视为变化并写入 undefined
        assert.equal(writes.length, 6);
        assert.ok(writes.some(w => w.value === undefined), '缺省键写入 undefined（浏览器忽略无效赋值）');
    });

    test('状态跨调用保持（模块级单例）', () => {
        const { ctx, writes } = makeCtx();
        updateContextState(ctx, FULL);
        const w1 = writes.length;
        const { ctx: ctx2, writes: writes2 } = makeCtx();
        updateContextState(ctx2, FULL);
        assert.equal(writes2.length, 0, '第二个 ctx 承接已缓存状态，零写入');
        assert.equal(w1, 6);
    });
});