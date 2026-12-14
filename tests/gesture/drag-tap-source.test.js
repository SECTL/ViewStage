/**
 * gesture/drag-tap-source.js — 高阶拖拽/轻触事件源单元测试
 */
import { test, describe } from 'node:test';
import assert from 'node:assert/strict';
import { installBrowserEnv, createFakeInput } from '../helpers/env.js';
import { DragTapSource } from '../../src/modules/gesture/drag-tap-source.js';
import { VirtualDeviceType, DeviceType } from '../../src/modules/gesture/types.js';
import { TOLERANCE } from '../../src/modules/gesture/tolerance.js';

installBrowserEnv();

function setup(options = {}) {
    const input = createFakeInput();
    const events = [];
    const source = new DragTapSource(input, options);
    source.onTap = (ev) => events.push({ kind: 'tap', ...ev });
    source.onDragStarted = (ev) => events.push({ kind: 'dragStarted', ...ev });
    source.onDragDelta = (ev) => events.push({ kind: 'dragDelta', ...ev });
    source.onDragCompleted = (ev) => events.push({ kind: 'dragCompleted', ...ev });
    return { input, source, events };
}

describe('DragTapSource — tap', () => {
    test('轻触输出 DeviceInputDragEvent：position=抬起点，originPosition=按下点，偏移为 0', () => {
        const { input, events } = setup();
        input.down(1, 100, 100, { type: 'touch' });
        input.move(1, 105, 103); // 位移 < touch 容差 16
        input.up(1, 105, 103);
        assert.equal(events.length, 1);
        assert.equal(events[0].kind, 'tap');
        assert.deepEqual(events[0].position, { x: 105, y: 103 });
        assert.deepEqual(events[0].originPosition, { x: 100, y: 100 });
        assert.deepEqual(events[0].offsetToOrigin, { x: 0, y: 0 });
        assert.deepEqual(events[0].offsetToLast, { x: 0, y: 0 });
        assert.equal(events[0].type, DeviceType.Touch);
        assert.equal(events[0].id, 1);
    });

    test('事件携带起始/按下阶段记录的设备类型与按钮', () => {
        const { input, events } = setup();
        input.down(1, 0, 0, { type: 'stylus', button: 'context' });
        input.up(1, 0, 0);
        assert.equal(events[0].type, 'stylus');
        assert.equal(events[0].button, 'context');
    });
});

describe('DragTapSource — drag 生命周期', () => {
    test('拖拽输出 started/delta/completed 三段，offsetToOrigin 累计、offsetToLast 增量', () => {
        const { input, events } = setup();
        input.down(1, 0, 0, { type: 'mouse' });
        input.move(1, 10, 0); // mouse 容差 1 → 启动
        input.move(1, 25, 10);
        input.up(1, 25, 10);
        assert.deepEqual(events.map(e => e.kind), ['dragStarted', 'dragDelta', 'dragDelta', 'dragCompleted']);
        assert.deepEqual(events[0].offsetToOrigin, { x: 0, y: 0 });
        assert.deepEqual(events[1].offsetToOrigin, { x: 10, y: 0 });
        assert.deepEqual(events[1].offsetToLast, { x: 10, y: 0 });
        assert.deepEqual(events[2].offsetToOrigin, { x: 25, y: 10 });
        assert.deepEqual(events[2].offsetToLast, { x: 15, y: 10 });
        assert.deepEqual(events[3].offsetToOrigin, { x: 25, y: 10 });
        assert.equal(events[3].virtualType, VirtualDeviceType.Device);
    });

    test('正常结束的 completed.virtualType = device', () => {
        const { input, events } = setup();
        input.down(1, 0, 0);
        input.move(1, 50, 0);
        input.up(1, 50, 0);
        assert.equal(events.at(-1).virtualType, VirtualDeviceType.Device);
    });
});

describe('DragTapSource — 输入捕获丢失', () => {
    test('lost-capture 抬起 → completed.virtualType = lost-capture', () => {
        const { input, events } = setup();
        input.down(1, 0, 0);
        input.move(1, 50, 0);
        input.up(1, { lostCapture: true });
        const completed = events.at(-1);
        assert.equal(completed.kind, 'dragCompleted');
        assert.equal(completed.virtualType, VirtualDeviceType.LostCapture);
    });

    test('防御路径：拖拽中收到 inputCompleted(lost-capture) 时以最后已知位置强制结束', () => {
        // 直接驱动内部处理器：模拟 inputUp 丢失但 completed 到达的场景
        const { input, source, events } = setup();
        input.down(1, 0, 0);
        input.move(1, 50, 0);
        assert.equal(source.isDragging, true);
        source._onInputCompleted({ virtualType: VirtualDeviceType.LostCapture });
        const completed = events.at(-1);
        assert.equal(completed.kind, 'dragCompleted');
        assert.equal(completed.virtualType, VirtualDeviceType.LostCapture);
        assert.deepEqual(completed.position, { x: 50, y: 0 });
    });

    test('正常 device 完成事件不会强制结束拖拽（仅 lost-capture 触发）', () => {
        const { input, source, events } = setup();
        input.down(1, 0, 0);
        input.move(1, 50, 0);
        source._onInputCompleted({ virtualType: VirtualDeviceType.Device });
        assert.equal(source.isDragging, true, 'device 类型的 completed 不得强制结束');
    });
});

describe('DragTapSource — 多指针隔离', () => {
    test('已追踪一个指针后，其它指针的 down/move/up 被忽略', () => {
        const { input, events } = setup();
        input.down(1, 0, 0);
        input.down(2, 500, 500);
        input.move(2, 600, 600);
        input.up(2, 600, 600);
        assert.deepEqual(events, []);
        // 原指针仍可正常完成 tap
        input.up(1, 0, 0);
        assert.equal(events.length, 1);
        assert.equal(events[0].kind, 'tap');
    });

    test('指针全部抬起后新指针可以接管（deviceId 复位）', () => {
        const { input, events } = setup();
        input.down(1, 0, 0);
        input.up(1, 0, 0);
        input.down(2, 0, 0);
        input.move(2, 60, 0);
        input.up(2, 60, 0);
        assert.deepEqual(events.map(e => e.kind), ['tap', 'dragStarted', 'dragDelta', 'dragCompleted']);
    });
});

describe('DragTapSource — cancelDrag 与容差配置', () => {
    test('cancelDrag 清除拖拽闩且不触发回调', () => {
        const { input, source, events } = setup();
        input.down(1, 0, 0);
        input.move(1, 50, 0);
        assert.equal(source.isDragging, true);
        source.cancelDrag();
        assert.equal(source.isDragging, false);
        assert.equal(events.length, 2); // started + delta，无新回调
    });

    test('默认使用 TOLERANCE.DRAG，可注入自定义容差表', () => {
        const { input, events } = setup({ toleranceSet: TOLERANCE.DRAG_LIGHT });
        input.down(1, 0, 0, { type: 'touch' });
        input.move(1, 3, 0); // < DRAG.touch(16) 且 < DRAG_LIGHT.touch(4)
        assert.deepEqual(events, []);
        input.move(1, 5, 0); // 距原点 5 ≥ DRAG_LIGHT.touch(4) → 启动
        assert.equal(events[0].kind, 'dragStarted');
    });

    test('destroy 后不再响应输入', () => {
        const { input, source, events } = setup();
        input.down(1, 0, 0);
        source.destroy();
        input.move(1, 50, 0);
        input.up(1, 50, 0);
        assert.deepEqual(events, []);
    });
});