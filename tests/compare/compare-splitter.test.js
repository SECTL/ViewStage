/**
 * 对照分隔线测试 —— 比例夹紧（15%~85%）、指针推导、双击复位、控制器事件
 */
import { test, describe } from 'node:test';
import assert from 'node:assert/strict';
import {
    clamp_split_ratio,
    ratio_from_pointer,
    compute_pane_widths,
    reset_split_ratio,
    nudge_split_ratio,
    create_split_controller,
    SPLIT_MIN_RATIO,
    SPLIT_MAX_RATIO,
    SPLIT_DEFAULT_RATIO,
} from '../../src/modules/compare/compare-splitter.js';
import { makeElement } from './helpers.js';

describe('分隔线比例纯函数', () => {
    test('默认边界为 15% / 85% / 50%', () => {
        assert.equal(SPLIT_MIN_RATIO, 0.15);
        assert.equal(SPLIT_MAX_RATIO, 0.85);
        assert.equal(SPLIT_DEFAULT_RATIO, 0.5);
        assert.equal(reset_split_ratio(), 0.5);
    });

    test('夹紧：低于 15% 抬到 15%，高于 85% 压到 85%', () => {
        assert.equal(clamp_split_ratio(0.01), 0.15);
        assert.equal(clamp_split_ratio(0.99), 0.85);
        assert.equal(clamp_split_ratio(0.5), 0.5);
        assert.equal(clamp_split_ratio(0.1499), 0.15);
        assert.equal(clamp_split_ratio(0.8501), 0.85);
    });

    test('非有限值一律回落默认 50%', () => {
        assert.equal(clamp_split_ratio(NaN), 0.5);
        assert.equal(clamp_split_ratio(Infinity), 0.5, '非有限值不夹紧，直接回落默认');
        assert.equal(clamp_split_ratio(undefined), 0.5);
    });

    test('指针推导：容器左缘=15%，右缘=85%，中点=50%', () => {
        const rect = { left: 100, width: 800 };
        assert.equal(ratio_from_pointer(100, rect), 0.15);
        assert.equal(ratio_from_pointer(500, rect), 0.5);
        assert.equal(ratio_from_pointer(900, rect), 0.85);
        assert.equal(ratio_from_pointer(50, rect), 0.15, '越左也夹紧到 15%');
        assert.equal(ratio_from_pointer(2000, rect), 0.85, '越右也夹紧到 85%');
    });

    test('容器宽度非正时回落默认值', () => {
        assert.equal(ratio_from_pointer(10, { left: 0, width: 0 }), 0.5);
        assert.equal(compute_pane_widths(0, 0.3).left, 0);
    });

    test('窗格宽度：扣除分隔线占位后按比例分配', () => {
        const w = compute_pane_widths(1000, 0.5, 12);
        assert.ok(Math.abs(w.left - 494) < 1e-9);
        assert.ok(Math.abs(w.right - 494) < 1e-9);
        const clamped = compute_pane_widths(1000, 5, 12);
        assert.ok(Math.abs(clamped.left - (1000 - 12) * 0.85) < 1e-9);
        assert.ok(Math.abs(clamped.right - (1000 - 12) * 0.15) < 1e-9);
    });

    test('键盘微调步长且夹紧', () => {
        assert.equal(nudge_split_ratio(0.5, 0.02), 0.52);
        assert.equal(nudge_split_ratio(0.5, -10), 0.15);
        assert.equal(nudge_split_ratio(0.5, 10), 0.85);
    });
});

describe('分隔线控制器', () => {
    test('拖动 pointermove 按指针位置吐出已夹紧比例', () => {
        const divider = makeElement('div');
        const root = makeElement('div', { left: 0, width: 1000 });
        const ratios = [];
        create_split_controller({
            dividerSurface: divider,
            getRect: () => root.getBoundingClientRect(),
            onRatio: (r, source) => ratios.push([r, source]),
        });
        divider.emit('pointerdown', { button: 0, clientX: 100, pointerId: 1 });
        divider.emit('pointermove', { clientX: 300, pointerId: 1 });
        assert.deepEqual(ratios, [[0.15, 'drag'], [0.3, 'drag']]);
        // 越界仍夹紧
        divider.emit('pointermove', { clientX: 5000, pointerId: 1 });
        assert.equal(ratios[ratios.length - 1][0], 0.85);
    });

    test('pointermove 合并到每帧最后位置，拖动期间只量测一次容器', () => {
        const originalRaf = globalThis.requestAnimationFrame;
        const originalCancelRaf = globalThis.cancelAnimationFrame;
        const frames = [];
        globalThis.requestAnimationFrame = (cb) => {
            frames.push(cb);
            return frames.length;
        };
        globalThis.cancelAnimationFrame = () => {};
        try {
            const divider = makeElement('div');
            let rectReads = 0;
            const ratios = [];
            create_split_controller({
                dividerSurface: divider,
                getRect: () => { rectReads += 1; return { left: 100, width: 1000 }; },
                onRatio: (r) => ratios.push(r),
            });
            divider.emit('pointerdown', { button: 0, clientX: 100 });
            divider.emit('pointermove', { clientX: 300 });
            divider.emit('pointermove', { clientX: 500 });
            divider.emit('pointermove', { clientX: 700 });
            assert.equal(frames.length, 1, '同一帧只排一个更新');
            assert.equal(rectReads, 1, '容器矩形在拖动开始时只读取一次');
            frames.shift()();
            assert.deepEqual(ratios, [0.15, 0.6], '应用该帧最后一个指针位置');
            divider.emit('pointerup');
        } finally {
            if (originalRaf === undefined) delete globalThis.requestAnimationFrame;
            else globalThis.requestAnimationFrame = originalRaf;
            if (originalCancelRaf === undefined) delete globalThis.cancelAnimationFrame;
            else globalThis.cancelAnimationFrame = originalCancelRaf;
        }
    });

    test('双击复位 50/50', () => {
        const divider = makeElement('div');
        let last = null;
        const ctl = create_split_controller({
            dividerSurface: divider,
            getRect: () => ({ left: 0, width: 1000 }),
            onRatio: (r) => { last = r; },
        });
        divider.emit('pointerdown', { button: 0, clientX: 900 });
        assert.equal(last, 0.85);
        divider.emit('dblclick');
        assert.equal(last, 0.5);
        assert.equal(ctl.ratio, 0.5);
    });

    test('方向键微调、Home 复位', () => {
        const divider = makeElement('div');
        const seen = [];
        create_split_controller({
            dividerSurface: divider,
            getRect: () => ({ left: 0, width: 1000 }),
            onRatio: (r) => seen.push(r),
        });
        divider.emit('keydown', { key: 'ArrowRight' });
        divider.emit('keydown', { key: 'ArrowRight' });
        divider.emit('keydown', { key: 'ArrowLeft' });
        divider.emit('keydown', { key: 'Home' });
        assert.deepEqual(seen.map((r) => Number(r.toFixed(2))), [0.52, 0.54, 0.52, 0.5]);
    });

    test('只接受主键：右键/中键不触发拖拽', () => {
        const divider = makeElement('div');
        let dragged = false;
        create_split_controller({
            dividerSurface: divider,
            getRect: () => ({ left: 0, width: 1000 }),
            onDragState: (d) => { dragged = d; },
        });
        divider.emit('pointerdown', { button: 2, clientX: 400 });
        assert.equal(dragged, false);
    });

    test('拖动态回调与 detach 幂等', () => {
        const divider = makeElement('div');
        const states = [];
        const ctl = create_split_controller({
            dividerSurface: divider,
            getRect: () => ({ left: 0, width: 1000 }),
            onDragState: (d) => states.push(d),
        });
        divider.emit('pointerdown', { button: 0, clientX: 300 });
        assert.deepEqual(states, [true]);
        divider.emit('pointerup', { pointerId: 1 });
        assert.deepEqual(states, [true, false]);
        ctl.detach();
        ctl.detach(); // 幂等
        divider.emit('pointerdown', { button: 0, clientX: 100 });
        assert.deepEqual(states, [true, false], 'detach 后不再响应');
    });

    test('set_ratio / reset API 亦走夹紧', () => {
        const divider = makeElement('div');
        const ctl = create_split_controller({ dividerSurface: divider, getRect: () => ({ left: 0, width: 1 }) });
        ctl.set_ratio(9);
        assert.equal(ctl.ratio, 0.85);
        ctl.reset();
        assert.equal(ctl.ratio, 0.5);
    });
});