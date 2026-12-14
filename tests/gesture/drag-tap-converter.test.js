/**
 * gesture/drag-tap-converter.js — 拖拽/轻触状态机单元测试
 */
import { test, describe, beforeEach } from 'node:test';
import assert from 'node:assert/strict';
import { DragTapConverter } from '../../src/modules/gesture/drag-tap-converter.js';

/** 记录所有回调的探针 */
function makeProbe() {
    const events = [];
    const c = new DragTapConverter();
    c.onTap = (ox, oy, cx, cy) => events.push({ type: 'tap', ox, oy, cx, cy });
    c.onDragStarted = (ox, oy, cx, cy) => events.push({ type: 'dragStarted', ox, oy, cx, cy });
    c.onDragDelta = (ox, oy, cx, cy, dxo, dyo, dxl, dyl) =>
        events.push({ type: 'dragDelta', ox, oy, cx, cy, dxo, dyo, dxl, dyl });
    c.onDragCompleted = (ox, oy, cx, cy, dxo, dyo, dxl, dyl) =>
        events.push({ type: 'dragCompleted', ox, oy, cx, cy, dxo, dyo, dxl, dyl });
    return { converter: c, events };
}

describe('DragTapConverter — 初始状态', () => {
    test('未按下时不处于拖拽', () => {
        const { converter } = makeProbe();
        assert.equal(converter.isDragging, false);
    });

    test('未调用 down() 而直接 move/up 不会崩溃（回调全为空时安全）', () => {
        const c = new DragTapConverter();
        assert.doesNotThrow(() => {
            c.move(100, 100);
            c.up(100, 100);
        });
    });

    test('已知行为：未 down() 时 move 以 (0,0) 原点、容差 0 判定，会立即锁定拖拽', () => {
        // down() 是必须的前置；本测试锁定当前语义，防止未来无意识改变
        const { converter, events } = makeProbe();
        converter.move(100, 100);
        assert.equal(converter.isDragging, true);
        assert.equal(events[0].type, 'dragStarted');
        assert.equal(events[0].ox, 0);
        assert.equal(events[0].oy, 0);
    });
});

describe('DragTapConverter — tap 识别', () => {
    test('位移小于容差时 up 触发 onTap，参数为按下点与抬起点', () => {
        const { converter, events } = makeProbe();
        converter.down(100, 100, 16);
        converter.move(105, 103); // 位移 ~5.83 < 16
        converter.up(106, 104);
        assert.equal(events.length, 1);
        assert.equal(events[0].type, 'tap');
        assert.equal(events[0].ox, 100);
        assert.equal(events[0].oy, 100);
        assert.equal(events[0].cx, 106);
        assert.equal(events[0].cy, 104);
    });

    test('完全静止（无 move）直接 up 也是 tap', () => {
        const { converter, events } = makeProbe();
        converter.down(50, 50, 16);
        converter.up(50, 50);
        assert.deepEqual(events.map(e => e.type), ['tap']);
    });

    test('位移恰好等于容差（>= 语义）时不触发 tap', () => {
        const { converter, events } = makeProbe();
        converter.down(0, 0, 16);
        converter.move(16, 0); // 距离 = 16，>= 容差 → 拖拽
        converter.up(16, 0);
        assert.deepEqual(events.map(e => e.type), ['dragStarted', 'dragDelta', 'dragCompleted']);
    });

    test('位移为容差减一微小量时仍判定 tap', () => {
        const { converter, events } = makeProbe();
        converter.down(0, 0, 16);
        converter.move(15.99, 0);
        converter.up(15.99, 0);
        assert.deepEqual(events.map(e => e.type), ['tap']);
    });
});

describe('DragTapConverter — drag 生命周期', () => {
    test('超过容差时先 onDragStarted 再立即 onDragDelta', () => {
        const { converter, events } = makeProbe();
        converter.down(0, 0, 4);
        converter.move(10, 0);
        assert.equal(events.length, 2);
        assert.equal(events[0].type, 'dragStarted');
        assert.equal(events[0].cx, 10);
        assert.equal(events[0].ox, 0);
        assert.equal(events[1].type, 'dragDelta');
        assert.deepEqual(
            [events[1].dxo, events[1].dyo, events[1].dxl, events[1].dyl],
            [10, 0, 10, 0]
        );
    });

    test('拖拽期间每次 move 仅触发 onDragDelta，且 offsetToLast 反映增量', () => {
        const { converter, events } = makeProbe();
        converter.down(0, 0, 4);
        converter.move(10, 0);   // started + delta
        converter.move(15, 5);   // delta
        converter.move(20, 10);  // delta
        assert.deepEqual(events.map(e => e.type), [
            'dragStarted', 'dragDelta', 'dragDelta', 'dragDelta'
        ]);
        const last = events[events.length - 1];
        assert.deepEqual([last.dxo, last.dyo], [20, 10]);   // 相对按下点
        assert.deepEqual([last.dxl, last.dyl], [5, 5]);     // 相对上一点
    });

    test('up 在拖拽中触发 onDragCompleted，此后 isDragging 复位', () => {
        const { converter, events } = makeProbe();
        converter.down(0, 0, 4);
        converter.move(30, 40);
        converter.up(30, 40);
        assert.equal(events[events.length - 1].type, 'dragCompleted');
        assert.equal(converter.isDragging, false);
    });

    test('拖拽一旦锁定，后续即使移回原点也不会触发 tap（粘滞语义）', () => {
        const { converter, events } = makeProbe();
        converter.down(0, 0, 4);
        converter.move(20, 0); // 锁定拖拽
        converter.move(0, 0);  // 回到原点
        converter.up(0, 0);
        assert.ok(!events.some(e => e.type === 'tap'), '不得出现 tap');
        assert.equal(events[events.length - 1].type, 'dragCompleted');
    });

    test('未超过容差的连续 move 不触发任何回调', () => {
        const { converter, events } = makeProbe();
        converter.down(0, 0, 16);
        converter.move(3, 3);
        converter.move(6, 1);
        converter.move(2, 8);
        assert.deepEqual(events, []);
        assert.equal(converter.isDragging, false);
    });
});

describe('DragTapConverter — reset 与状态隔离', () => {
    test('reset() 清除拖拽态且不触发任何回调', () => {
        const { converter, events } = makeProbe();
        converter.down(0, 0, 4);
        converter.move(20, 0);
        assert.equal(converter.isDragging, true);
        converter.reset();
        assert.equal(converter.isDragging, false);
        // reset 本身不产生回调：事件数停在 2（started + delta）
        assert.equal(events.length, 2);
    });

    test('已知行为：reset() 后 move 以陈旧原点重新锁定拖拽（宿主应在接管输入时配合取消）', () => {
        // DragTapSource.cancelDrag() 的语义依赖宿主停止向 converter 投递 move；
        // 本测试锁定"仅 reset 不足以阻止后续 move 重新触发拖拽"这一现状。
        const { converter, events } = makeProbe();
        converter.down(0, 0, 4);
        converter.move(20, 0);
        converter.reset();
        converter.move(30, 0);
        assert.equal(converter.isDragging, true, 'move 会以陈旧原点重新锁定拖拽');
        assert.equal(events.length, 4);
        assert.equal(events[2].type, 'dragStarted');
        assert.equal(events[2].ox, 0, '重新锁定时使用的仍是陈旧原点');
    });

    test('reset() 后 up 触发 tap 而非 dragCompleted（拖拽闩已清除）', () => {
        const { converter, events } = makeProbe();
        converter.down(0, 0, 4);
        converter.move(20, 0);
        converter.reset();
        converter.up(20, 0);
        assert.deepEqual(events.map(e => e.type), ['dragStarted', 'dragDelta', 'tap']);
    });

    test('未赋值回调时全流程不抛异常', () => {
        const c = new DragTapConverter();
        assert.doesNotThrow(() => {
            c.down(0, 0, 4);
            c.move(10, 10);
            c.up(10, 10);
        });
    });

    test('二次 down 覆盖容差与原点', () => {
        const { converter, events } = makeProbe();
        converter.down(0, 0, 1);
        converter.move(2, 0); // 超过 mouse 容差 → 拖拽
        converter.up(2, 0);
        converter.down(100, 100, 16); // 新手势，容差改为 touch
        converter.move(110, 100); // 位移 10 < 16
        converter.up(110, 100);
        assert.equal(events[events.length - 1].type, 'tap');
        assert.equal(events[events.length - 1].ox, 100);
    });
});