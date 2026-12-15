/**
 * 对照窗格笔迹历史隔离测试 —— 两窗格的 strokeHistory / 撤销 / 重做互不影响
 */
import { test, describe } from 'node:test';
import assert from 'node:assert/strict';
import { create_pane_history } from '../../src/modules/compare/compare-history.js';
import { makeStroke } from './helpers.js';

describe('窗格笔迹历史', () => {
    test('两个实例零共享：一侧 push 不进入另一侧', () => {
        const left = create_pane_history();
        const right = create_pane_history();
        left.push(makeStroke({ color: '#111111' }));
        assert.equal(left.size, 1);
        assert.equal(right.size, 0);
        assert.equal(left.strokes === right.strokes, false);
    });

    test('undo 只弹本窗格栈，且进入本窗格 redo 栈', () => {
        const left = create_pane_history();
        const right = create_pane_history();
        const s = makeStroke();
        left.push(s);
        right.push(makeStroke({ color: '#222222' }));
        const undone = left.undo();
        assert.equal(undone, s);
        assert.equal(left.size, 0);
        assert.equal(right.size, 1, '右窗格不受左窗格撤销影响');
        assert.equal(left.can_redo, true);
        assert.equal(right.can_redo, false);
    });

    test('redo 从本窗格栈取回，且另一侧不可达', () => {
        const left = create_pane_history();
        const right = create_pane_history();
        const s = makeStroke();
        left.push(s);
        left.undo();
        const redone = left.redo();
        assert.equal(redone, s);
        assert.equal(left.size, 1);
        assert.equal(left.can_redo, false);
        assert.equal(right.size, 0);
    });

    test('新 push 清空本窗格 redo 栈（与主路徑語義一致）', () => {
        const h = create_pane_history();
        h.push(makeStroke());
        h.undo();
        assert.equal(h.can_redo, true);
        h.push(makeStroke());
        assert.equal(h.can_redo, false);
    });

    test('空历史 undo/redo 返回 null 不抛错', () => {
        const h = create_pane_history();
        assert.equal(h.undo(), null);
        assert.equal(h.redo(), null);
    });

    test('clear 同时清空笔迹与 redo 栈', () => {
        const h = create_pane_history();
        h.push(makeStroke());
        h.push(makeStroke());
        h.undo();
        h.clear();
        assert.equal(h.size, 0);
        assert.equal(h.can_undo, false);
        assert.equal(h.can_redo, false);
    });

    test('笔迹形状与主路徑 strokeHistory 同形（可直接交 stroke-renderer）', () => {
        const h = create_pane_history();
        h.push(makeStroke({ type: 'erase', eraserSize: 20 }));
        const s = h.strokes[0];
        assert.equal(s.type, 'erase');
        assert.equal(s.eraserSize, 20);
        assert.ok(Array.isArray(s.points));
        assert.equal(typeof s.points[0].fromX, 'number');
    });
});