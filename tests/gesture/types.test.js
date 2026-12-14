/**
 * gesture/types.js — 输入事件模型单元测试
 */
import { test, describe } from 'node:test';
import assert from 'node:assert/strict';
import {
    DeviceType,
    VirtualDeviceType,
    DeviceButton,
    DeviceInputEvent,
    DeviceInputDragEvent,
    DeviceInputStartingEvent,
    DeviceInputStartedEvent,
    DeviceInputCompletedEvent,
} from '../../src/modules/gesture/types.js';

describe('DeviceType 枚举', () => {
    test('包含鼠标/触控笔/触摸三类，且被冻结', () => {
        assert.equal(DeviceType.Mouse, 'mouse');
        assert.equal(DeviceType.Stylus, 'stylus');
        assert.equal(DeviceType.Touch, 'touch');
        assert.ok(Object.isFrozen(DeviceType));
        assert.throws(() => { DeviceType.Mouse = 'x'; }, TypeError);
    });
});

describe('VirtualDeviceType 枚举', () => {
    test('device / lost-capture / manual 三种来源', () => {
        assert.equal(VirtualDeviceType.Device, 'device');
        assert.equal(VirtualDeviceType.LostCapture, 'lost-capture');
        assert.equal(VirtualDeviceType.Manual, 'manual');
        assert.ok(Object.isFrozen(VirtualDeviceType));
    });
});

describe('DeviceButton 枚举', () => {
    test('包含 none/left/right/middle/context/eraser/barrel', () => {
        assert.deepEqual(
            Object.values(DeviceButton),
            ['none', 'left', 'right', 'middle', 'context', 'eraser', 'barrel']
        );
        assert.ok(Object.isFrozen(DeviceButton));
    });
});

describe('DeviceInputEvent', () => {
    test('默认 virtualType 为 device，originEvent 可为空', () => {
        const ev = new DeviceInputEvent(7, { x: 1, y: 2 }, DeviceType.Touch, DeviceButton.Left);
        assert.equal(ev.id, 7);
        assert.deepEqual(ev.position, { x: 1, y: 2 });
        assert.equal(ev.type, 'touch');
        assert.equal(ev.button, 'left');
        assert.equal(ev.virtualType, VirtualDeviceType.Device);
        assert.equal(ev.originEvent, null);
    });

    test('originEvent 透传', () => {
        const origin = { fake: true };
        const ev = new DeviceInputEvent(1, { x: 0, y: 0 }, DeviceType.Mouse, DeviceButton.Right, origin);
        assert.equal(ev.originEvent, origin);
    });
});

describe('DeviceInputDragEvent', () => {
    test('继承 DeviceInputEvent 并携带三段偏移量', () => {
        const ev = new DeviceInputDragEvent(
            3, { x: 30, y: 40 }, DeviceType.Mouse, DeviceButton.Left,
            { x: 10, y: 10 }, { x: 20, y: 30 }, { x: 2, y: 3 }
        );
        assert.ok(ev instanceof DeviceInputEvent);
        assert.deepEqual(ev.originPosition, { x: 10, y: 10 });
        assert.deepEqual(ev.offsetToOrigin, { x: 20, y: 30 });
        assert.deepEqual(ev.offsetToLast, { x: 2, y: 3 });
        assert.equal(ev.virtualType, VirtualDeviceType.Device);
    });
});

describe('DeviceInputStartingEvent / DeviceInputStartedEvent', () => {
    test('位置固定为原点 (0,0)', () => {
        const s = new DeviceInputStartingEvent(1, DeviceType.Touch, DeviceButton.Left);
        const d = new DeviceInputStartedEvent(2, DeviceType.Stylus, DeviceButton.None);
        assert.deepEqual(s.position, { x: 0, y: 0 });
        assert.deepEqual(d.position, { x: 0, y: 0 });
        assert.equal(d.id, 2);
        assert.equal(d.type, 'stylus');
    });
});

describe('DeviceInputCompletedEvent', () => {
    test('id 固定为 -1，virtualType 可指定', () => {
        const ev = new DeviceInputCompletedEvent(DeviceType.Touch, DeviceButton.Left);
        assert.equal(ev.id, -1);
        assert.deepEqual(ev.position, { x: 0, y: 0 });
        assert.equal(ev.virtualType, VirtualDeviceType.Device);

        const lost = new DeviceInputCompletedEvent(
            DeviceType.Touch, DeviceButton.Left, VirtualDeviceType.LostCapture
        );
        assert.equal(lost.virtualType, VirtualDeviceType.LostCapture);
    });
});