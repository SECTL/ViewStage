/**
 * gesture/tolerance.js — 设备感知容差与指针分类单元测试
 */
import { test, describe, beforeEach } from 'node:test';
import assert from 'node:assert/strict';
import { installBrowserEnv } from '../helpers/env.js';
import {
    TOLERANCE,
    PINCH_MIN_DISTANCE,
    PINCH_FRAME_RATIO_MAX,
    PINCH_FRAME_RATIO_MIN,
    PINCH_ANNOTATE_SCALE_ARM_PX,
    PINCH_IGNORE_NEW_FINGER_AFTER_MS,
    getTolerance,
    detectDeviceType,
} from '../../src/modules/gesture/tolerance.js';
import { DeviceType } from '../../src/modules/gesture/types.js';

installBrowserEnv();

describe('TOLERANCE 常量表', () => {
    test('各类阈值与实现一致（DRAG 1/16/4, DRAG_LIGHT 1/4/2, HIT_TEST 3/10/5, PINCH 1/8/4）', () => {
        assert.deepEqual(TOLERANCE.DRAG, { mouse: 1, touch: 16, stylus: 4 });
        assert.deepEqual(TOLERANCE.DRAG_LIGHT, { mouse: 1, touch: 4, stylus: 2 });
        assert.deepEqual(TOLERANCE.HIT_TEST, { mouse: 3, touch: 10, stylus: 5 });
        assert.deepEqual(TOLERANCE.PINCH, { mouse: 1, touch: 8, stylus: 4 });
    });

    test('TOLERANCE 顶层被冻结，防止整体替换阈值表', () => {
        assert.ok(Object.isFrozen(TOLERANCE));
        assert.throws(() => { TOLERANCE.DRAG = { mouse: 0, touch: 0, stylus: 0 }; }, TypeError);
    });

    test('已知行为：内层阈值表未冻结（浅冻结），键值仍可被就地修改', () => {
        // 记录现状：若未来需要防篡改，应对每个子表单独 Object.freeze
        assert.equal(Object.isFrozen(TOLERANCE.DRAG), false);
        const original = TOLERANCE.DRAG.touch;
        TOLERANCE.DRAG.touch = 99; // 不抛错（非严格对象语义下的静默成功）
        assert.equal(TOLERANCE.DRAG.touch, 99);
        TOLERANCE.DRAG.touch = original; // 还原，避免污染其它用例
    });
});

describe('捏合常量', () => {
    test('PINCH_MIN_DISTANCE = 20，帧比值限制 1/3..3', () => {
        assert.equal(PINCH_MIN_DISTANCE, 20);
        assert.equal(PINCH_FRAME_RATIO_MAX, 3);
        assert.equal(PINCH_FRAME_RATIO_MIN, 1 / 3);
    });

    test('批注模式常量（对齐 ViewPDF）：启动距离 40px / 误触窗口 100ms', () => {
        assert.equal(PINCH_ANNOTATE_SCALE_ARM_PX, 40);
        assert.equal(PINCH_IGNORE_NEW_FINGER_AFTER_MS, 100);
        // 误触窗口必须短于一帧手势的合理判定：大于 0 且远小于 startDelayMs(200)
        assert.ok(PINCH_IGNORE_NEW_FINGER_AFTER_MS > 0 && PINCH_IGNORE_NEW_FINGER_AFTER_MS < 200);
    });
});

describe('getTolerance', () => {
    test('按设备类型取对应列', () => {
        assert.equal(getTolerance(TOLERANCE.DRAG, DeviceType.Touch), 16);
        assert.equal(getTolerance(TOLERANCE.DRAG, DeviceType.Stylus), 4);
        assert.equal(getTolerance(TOLERANCE.DRAG, DeviceType.Mouse), 1);
    });

    test('未知设备类型回退为 mouse 列', () => {
        assert.equal(getTolerance(TOLERANCE.HIT_TEST, 'joystick'), 3);
        assert.equal(getTolerance(TOLERANCE.HIT_TEST, undefined), 3);
    });

    test('传入自定义容差表原样返回对应值', () => {
        const custom = { mouse: 7, touch: 8, stylus: 9 };
        assert.equal(getTolerance(custom, 'touch'), 8);
        assert.equal(getTolerance(custom, 'stylus'), 9);
        assert.equal(getTolerance(custom, 'mouse'), 7);
    });
});

describe('detectDeviceType', () => {
    test('pointerType 优先：touch/pen/其它', () => {
        assert.equal(detectDeviceType({ pointerType: 'touch' }), DeviceType.Touch);
        assert.equal(detectDeviceType({ pointerType: 'pen' }), DeviceType.Stylus);
        assert.equal(detectDeviceType({ pointerType: 'mouse' }), DeviceType.Mouse);
        // 任意非空未知 pointerType 归为鼠标
        assert.equal(detectDeviceType({ pointerType: 'finger' }), DeviceType.Mouse);
    });

    test('无 pointerType 且为 TouchEvent 实例 → touch', () => {
        const ev = new globalThis.TouchEvent();
        assert.equal(detectDeviceType(ev), DeviceType.Touch);
    });

    test('无 pointerType 且非 TouchEvent → mouse', () => {
        assert.equal(detectDeviceType({}), DeviceType.Mouse);
    });

    test('真实 PointerEvent 实例（存在 pointerType）按 pointerType 分类', () => {
        assert.equal(detectDeviceType(new globalThis.PointerEvent('pointerdown', { pointerType: 'pen' })), DeviceType.Stylus);
        assert.equal(detectDeviceType(new globalThis.PointerEvent('pointerdown', { pointerType: 'touch' })), DeviceType.Touch);
    });
});

// 注：isRealMouse 判定函数无调用方，已从 tolerance.js 移除（原测试随之删除）