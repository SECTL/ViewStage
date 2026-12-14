/**
 * eraser/eraser.js — 橡皮擦 Canvas 绘制原语单元测试
 */
import { test, describe } from 'node:test';
import assert from 'node:assert/strict';
import { createRecordingCtx } from '../helpers/env.js';
import { renderEraseSegment, renderEraseStroke } from '../../src/modules/eraser/eraser.js';

describe('renderEraseSegment', () => {
    test('设置圆头线宽并绘制单段', () => {
        const { ctx, calls } = createRecordingCtx();
        renderEraseSegment(ctx, 10, 20, 30, 40, 7.5);
        assert.equal(ctx.lineWidth, 7.5);
        assert.equal(ctx.lineCap, 'round');
        assert.equal(ctx.lineJoin, 'round');
        const names = calls.map(c => c.name);
        assert.deepEqual(names, ['beginPath', 'moveTo', 'lineTo', 'stroke']);
        assert.deepEqual(calls[1].args, [10, 20]);
        assert.deepEqual(calls[2].args, [30, 40]);
    });

    test('零长度线段也照常绘制（点击落点）', () => {
        const { ctx, calls } = createRecordingCtx();
        renderEraseSegment(ctx, 5, 5, 5, 5, 3);
        assert.equal(calls.length, 4);
        assert.deepEqual(calls[1].args, [5, 5]);
        assert.deepEqual(calls[2].args, [5, 5]);
    });

    test('不同线宽逐段覆盖 ctx.lineWidth', () => {
        const { ctx } = createRecordingCtx();
        renderEraseSegment(ctx, 0, 0, 1, 1, 1);
        assert.equal(ctx.lineWidth, 1);
        renderEraseSegment(ctx, 0, 0, 1, 1, 100);
        assert.equal(ctx.lineWidth, 100);
    });
});

describe('renderEraseStroke', () => {
    const stroke = (points, extra = {}) => ({
        type: 'erase',
        color: '#000000',
        points,
        ...extra,
    });

    test('无 storedWidths/variableWidths 时统一使用 baseLineWidth', () => {
        const { ctx, calls } = createRecordingCtx();
        renderEraseStroke(ctx, stroke([
            { fromX: 0, fromY: 0, toX: 10, toY: 0 },
            { fromX: 10, fromY: 0, toX: 20, toY: 5 },
        ]), 8);
        assert.equal(ctx.lineCap, 'round');
        assert.equal(ctx.lineJoin, 'round');
        assert.equal(ctx.lineWidth, 8);
        const strokes = calls.filter(c => c.name === 'stroke');
        assert.equal(strokes.length, 2, '每点一段');
        const paths = calls.filter(c => c.name === 'moveTo');
        assert.deepEqual(paths.map(p => p.args), [[0, 0], [10, 0]]);
    });

    test('storedWidths 优先于 variableWidths 与 baseLineWidth', () => {
        const { ctx, calls } = createRecordingCtx();
        renderEraseStroke(ctx, stroke(
            [
                { fromX: 0, fromY: 0, toX: 1, toY: 0 },
                { fromX: 1, fromY: 0, toX: 2, toY: 0 },
                { fromX: 2, fromY: 0, toX: 3, toY: 0 },
            ],
            { storedWidths: [10, 20, 30], variableWidths: [100, 200, 300] }
        ), 8);
        const strokes = calls.filter(c => c.name === 'stroke');
        assert.deepEqual(strokes.map(s => s.state.lineWidth), [10, 20, 30]);
    });

    test('variableWidths 在无 storedWidths 时生效', () => {
        const { ctx, calls } = createRecordingCtx();
        renderEraseStroke(ctx, stroke(
            [
                { fromX: 0, fromY: 0, toX: 1, toY: 0 },
                { fromX: 1, fromY: 0, toX: 2, toY: 0 },
            ],
            { variableWidths: [4, 9] }
        ), 50);
        const strokes = calls.filter(c => c.name === 'stroke');
        assert.deepEqual(strokes.map(s => s.state.lineWidth), [4, 9]);
    });

    test('宽度数组成员为 undefined 时回退下一优先级', () => {
        const { ctx, calls } = createRecordingCtx();
        renderEraseStroke(ctx, stroke(
            [
                { fromX: 0, fromY: 0, toX: 1, toY: 0 },
                { fromX: 1, fromY: 0, toX: 2, toY: 0 },
            ],
            { storedWidths: [12, undefined], variableWidths: [undefined, 7] }
        ), 3);
        const strokes = calls.filter(c => c.name === 'stroke');
        assert.deepEqual(strokes.map(s => s.state.lineWidth), [12, 7]);
    });

    test('宽度数组短于点数时，缺失索引回退 baseLineWidth', () => {
        const { ctx, calls } = createRecordingCtx();
        renderEraseStroke(ctx, stroke(
            [
                { fromX: 0, fromY: 0, toX: 1, toY: 0 },
                { fromX: 1, fromY: 0, toX: 2, toY: 0 },
                { fromX: 2, fromY: 0, toX: 3, toY: 0 },
            ],
            { storedWidths: [5] }
        ), 11);
        const strokes = calls.filter(c => c.name === 'stroke');
        assert.deepEqual(strokes.map(s => s.state.lineWidth), [5, 11, 11]);
    });

    test('空点数组只设置线帽不绘制', () => {
        const { ctx, calls } = createRecordingCtx();
        renderEraseStroke(ctx, stroke([]), 8);
        assert.equal(ctx.lineCap, 'round');
        assert.equal(ctx.lineJoin, 'round');
        assert.equal(calls.filter(c => c.name === 'stroke').length, 0);
        assert.equal(calls.filter(c => c.name === 'beginPath').length, 0);
    });

    test('缺少 points 字段时抛出 TypeError（调用方保证契约）', () => {
        const { ctx } = createRecordingCtx();
        assert.throws(() => renderEraseStroke(ctx, { type: 'erase' }, 8), TypeError);
    });

    test('混合宽度逐段切换 lineWidth（以 stroke 时状态断言）', () => {
        const { ctx, calls } = createRecordingCtx();
        renderEraseStroke(ctx, stroke(
            [
                { fromX: 0, fromY: 0, toX: 1, toY: 0 },
                { fromX: 1, fromY: 0, toX: 2, toY: 0 },
            ],
            { storedWidths: [2, 40] }
        ), 8);
        const strokes = calls.filter(c => c.name === 'stroke');
        assert.equal(strokes.length, 2);
        assert.equal(strokes[0].state.lineWidth, 2, '第一段使用 storedWidths[0]');
        assert.equal(strokes[1].state.lineWidth, 40, '第二段使用 storedWidths[1]');
    });
});