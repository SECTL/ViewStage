/**
 * gesture/pinch-zoom.js — V1 两指捏合识别器单元测试
 *
 * V1 语义：累积缩放（currentDist / max(startDistance, 20)），硬钳制 [min,max]，
 * 两指需在同一 batch 内都移动才发射 delta，含批注模式待定(startDelay)机制。
 */
import { test, describe, beforeEach } from 'node:test';
import assert from 'node:assert/strict';
import { installBrowserEnv, createFakeInput } from '../helpers/env.js';
import { PinchZoomSource } from '../../src/modules/gesture/pinch-zoom.js';
import { VirtualDeviceType } from '../../src/modules/gesture/types.js';
import { TOLERANCE, PINCH_MIN_DISTANCE } from '../../src/modules/gesture/tolerance.js';

installBrowserEnv();

/** 搭建：input + pinch + 回调探针（深拷贝快照，payload 对象会被复用） */
function setup(options = {}) {
    const input = createFakeInput();
    const events = [];
    const pinch = new PinchZoomSource(input, options);
    pinch.onPinchStarted = (p) => events.push({ stage: 'started', ...p, finger0: { ...p.finger0 }, finger1: { ...p.finger1 } });
    pinch.onPinchDelta = (p) => events.push({ stage: 'delta', ...p, finger0: { ...p.finger0 }, finger1: { ...p.finger1 } });
    pinch.onPinchCompleted = (p) => events.push({ stage: 'completed', ...p });
    return { input, pinch, events };
}

/** 双指就绪（距离 100px）并推动到超出容差，返回首次 delta 事件 */
function startAndMoveBeyondTolerance(input, events) {
    input.down(1, 0, 0);
    input.down(2, 100, 0);
    assert.equal(events.length, 1);
    assert.equal(events[0].stage, 'started');
    input.move(1, -50, 0);  // dist 150（本 batch 仅一指移动 → 不发射）
    input.move(2, 150, 0);  // dist 200（两指齐备 → 发射）
    return events.filter(e => e.stage === 'delta').at(-1);
}

describe('PinchZoomSource V1 — 手势启动', () => {
    test('首指落下只记录时间，不启动缩放', () => {
        const { input, pinch, events } = setup();
        input.down(1, 0, 0);
        assert.equal(pinch.isPinching, false);
        assert.deepEqual(events, []);
    });

    test('双指就绪立即触发 onPinchStarted，scale=1、center 为初始中点', () => {
        const { input, events } = setup();
        input.down(1, 0, 0);
        input.down(2, 100, 0);
        assert.equal(events.length, 1);
        assert.equal(events[0].stage, 'started');
        assert.equal(events[0].scale, 1);
        assert.equal(events[0].centerX, 50);
        assert.equal(events[0].centerY, 0);
        assert.equal(events[0].originScale, 1);
        assert.equal(events[0].deltaScale, 0);
    });

    test('缩放激活前微小移动（容差内）不发射 delta', () => {
        const { input, events } = setup();
        input.down(1, 0, 0);
        input.down(2, 100, 0);
        input.move(1, 0, 2);   // dist ≈100.02 → 距初始距离 0.02 < 8
        input.move(2, 100, 2); // dist ≈100.02
        assert.deepEqual(events.map(e => e.stage), ['started']);
    });

    test('同一 batch 仅一指移动超过容差时不发射（防偏斜）', () => {
        const { input, events } = setup();
        input.down(1, 0, 0);
        input.down(2, 100, 0);
        input.move(1, -50, 0); // dist 150，超过容差，但仅一指移动
        assert.deepEqual(events.map(e => e.stage), ['started']);
    });

    test('两指都超过容差后发射累积缩放', () => {
        const { input, events } = setup();
        const delta = startAndMoveBeyondTolerance(input, events);
        assert.ok(delta);
        // startDistance=100，currentDist=200 → scale = 2
        assert.ok(Math.abs(delta.scale - 2) < 1e-9);
        assert.ok(Math.abs(delta.originScale - 2) < 1e-9);
        assert.ok(Math.abs(delta.deltaScale - 0.5) < 1e-9); // 2 - 1.5（中途曾计算 1.5）
        assert.equal(delta.centerX, 50); // 中点 (-50+150)/2
    });
});

describe('PinchZoomSource V1 — 缩放计算', () => {
    test('累积缩放在整个手势期间相对起始距离', () => {
        const { input, events } = setup();
        startAndMoveBeyondTolerance(input, events);
        input.move(1, -60, 0);
        input.move(2, 120, 0); // dist 180 → scale 1.8（相对起始 100）
        const last = events.filter(e => e.stage === 'delta').at(-1);
        assert.ok(Math.abs(last.scale - 1.8) < 1e-9);
    });

    test('超过 maxScale 被硬钳制', () => {
        const { input, events } = setup({ minScale: 0.5, maxScale: 4 });
        startAndMoveBeyondTolerance(input, events);
        input.move(1, 0, 0);
        input.move(2, 5000, 0); // dist 5000 → ratio 50 → 钳到 4
        const last = events.filter(e => e.stage === 'delta').at(-1);
        assert.equal(last.scale, 4);
    });

    test('低于 minScale 被硬钳制', () => {
        const { input, events } = setup({ minScale: 0.5, maxScale: 4 });
        startAndMoveBeyondTolerance(input, events);
        input.move(1, 0, 0);
        input.move(2, 30, 0); // dist 30 → ratio 0.3 → 钳到 0.5
        const last = events.filter(e => e.stage === 'delta').at(-1);
        assert.equal(last.scale, 0.5);
    });

    test('默认边界为 0.1..10', () => {
        const { input, events } = setup();
        startAndMoveBeyondTolerance(input, events);
        input.move(1, 0, 0);
        input.move(2, 500, 0); // ratio 5
        const d1 = events.filter(e => e.stage === 'delta').at(-1);
        assert.ok(Math.abs(d1.scale - 5) < 1e-9);
        input.move(1, 0, 0);
        input.move(2, 1200, 0); // ratio 12 → 钳到 10
        const d2 = events.filter(e => e.stage === 'delta').at(-1);
        assert.equal(d2.scale, 10);
    });

    test('两指距离小于 PINCH_MIN_DISTANCE(20) 时冻结：不发射且不更新缩放', () => {
        const { input, pinch, events } = setup();
        startAndMoveBeyondTolerance(input, events); // 位置 (-50,0)/(150,0)，dist 200, scale 2
        const deltaCount = () => events.filter(e => e.stage === 'delta').length;
        const before = deltaCount();
        // 一指单独靠近：dist 90 → scale 更新为 0.9，但 batch 不齐 → 不发射
        input.move(1, 60, 0);
        assert.equal(deltaCount(), before);
        assert.ok(Math.abs(pinch.currentScale - 0.9) < 1e-9);
        // 两指并拢到 10px < 20 → 冻结：不发射、不更新 scale
        const scaleBefore = pinch.currentScale;
        input.move(2, 70, 0);
        assert.equal(pinch.currentScale, scaleBefore, '冻结期间 currentScale 不得变化');
        assert.equal(deltaCount(), before);
        // 跨过冻结区后自动恢复发射：dist 200 → scale 2
        input.move(1, 0, 0);
        input.move(2, 200, 0);
        assert.equal(deltaCount(), before + 1);
        assert.ok(Math.abs(pinch.currentScale - 2) < 1e-9);
    });

    test('resetScaleReference 后缩放相对于新参考距离', () => {
        const { input, pinch, events } = setup();
        startAndMoveBeyondTolerance(input, events); // dist 200, scale 2
        pinch.resetScaleReference(200);
        assert.equal(pinch.currentScale, 1);
        input.move(1, -100, 0);
        input.move(2, 300, 0); // dist 400，base 200 → scale 2
        const last = events.filter(e => e.stage === 'delta').at(-1);
        assert.ok(Math.abs(last.scale - 2) < 1e-9);
    });

    test('resetScaleReference 对非法参数安全忽略', () => {
        const { pinch } = setup();
        assert.doesNotThrow(() => {
            pinch.resetScaleReference(0);
            pinch.resetScaleReference(-5);
            pinch.resetScaleReference(NaN);
            pinch.resetScaleReference('100');
        });
    });

    test('currentScale getter 暴露当前累积缩放', () => {
        const { input, pinch, events } = setup();
        assert.equal(pinch.currentScale, 1);
        startAndMoveBeyondTolerance(input, events);
        assert.ok(Math.abs(pinch.currentScale - 2) < 1e-9);
    });
});

describe('PinchZoomSource V1 — 第三指与结束', () => {
    test('第三指落下不打断当前缩放', () => {
        const { input, pinch, events } = setup();
        startAndMoveBeyondTolerance(input, events);
        assert.equal(pinch.isPinching, true);
        input.down(3, 300, 300);
        assert.equal(pinch.isPinching, true, '第三指不得中断捏合');
        // 第三指的移动不影响由 _pinchIds 锁定的两指追踪
        input.move(3, 400, 400);
        input.move(1, -100, 0);
        input.move(2, 200, 0); // dist 300 → scale 3（仍由 id1/id2 决定）
        const last = events.filter(e => e.stage === 'delta').at(-1);
        assert.ok(Math.abs(last.scale - 3) < 1e-9);
    });

    test('被追踪手指抬起 → onPinchCompleted(Device)，其余指保留', () => {
        const { input, events } = setup();
        startAndMoveBeyondTolerance(input, events);
        input.up(1);
        const completed = events.find(e => e.stage === 'completed');
        assert.ok(completed);
        assert.equal(completed.virtualType, VirtualDeviceType.Device);
        assert.ok(Math.abs(completed.scale - 2) < 1e-9, 'completed.scale 为最后累积值');
        assert.equal(completed.originScale, 1);
    });

    test('仍有 ≥2 指时剩余手指立即重新开始捏合', () => {
        const { input, events } = setup();
        startAndMoveBeyondTolerance(input, events);
        input.down(3, -400, 0); // 第三指
        input.up(1);            // 抬起被追踪指 → 结束 + 用 id2/id3 重开
        const starts = events.filter(e => e.stage === 'started');
        assert.equal(starts.length, 2, '应以剩余两指重新触发 onPinchStarted');
        assert.equal(events.at(-1).stage, 'started');
    });

    test('cancelPinch 以 lost-capture 结束', () => {
        const { input, pinch, events } = setup();
        startAndMoveBeyondTolerance(input, events);
        pinch.cancelPinch();
        assert.equal(pinch.isPinching, false);
        const completed = events.find(e => e.stage === 'completed');
        assert.equal(completed.virtualType, VirtualDeviceType.LostCapture);
    });

    test('未捏合时 cancelPinch 无副作用', () => {
        const { pinch, events } = setup();
        assert.doesNotThrow(() => pinch.cancelPinch());
        assert.deepEqual(events, []);
    });

    test('destroy 后输入不再触发任何回调', () => {
        const { input, pinch, events } = setup();
        startAndMoveBeyondTolerance(input, events);
        pinch.destroy();
        const before = events.length;
        input.move(1, 0, 0);
        input.move(2, 1000, 0);
        input.up(1);
        assert.equal(events.length, before);
        assert.equal(pinch.isPinching, false);
    });
});

describe('PinchZoomSource V1 — startDelayMs 待定机制（批注模式）', () => {
    test('间隔小于阈值：双指正常立即启动', () => {
        const input = createFakeInput();
        const pinch = new PinchZoomSource(input);
        const events = [];
        pinch.onPinchStarted = () => events.push('started');
        pinch.startDelayMs = 200;
        input.down(1, 0, 0);
        input.down(2, 100, 0); // 同一同步批次内 elapsed≈0
        assert.deepEqual(events, ['started']);
    });

    test('间隔大于阈值：进入待定，一指移动不足以激活（两指都必须超过容差）', () => {
        const input = createFakeInput();
        const pinch = new PinchZoomSource(input);
        const events = [];
        pinch.onPinchStarted = () => events.push('started');
        pinch.onPinchDelta = () => events.push('delta');
        pinch.startDelayMs = 1;
        // 用微小 sleep 无法保证，改为直接操作内部时间戳
        input.down(1, 0, 0);
        pinch._firstFingerTime -= 1000; // 模拟首指早落 1 秒
        input.down(2, 100, 0);          // elapsed 1000 > 1 → 待定
        assert.deepEqual(events, []);
        input.move(1, -50, 0);          // 一指超过容差
        assert.deepEqual(events, [], '仅一指移动不得激活');
        input.move(2, 150, 0);          // 两指都超过 → 激活（仅触发 started）
        assert.deepEqual(events, ['started']);
        // 激活后的下一批移动才产生 delta（batch 语义不变）
        input.move(1, -100, 0);
        input.move(2, 200, 0);
        assert.deepEqual(events, ['started', 'delta']);
    });

    test('待定状态下被追踪指抬起 → 取消待定', () => {
        const input = createFakeInput();
        const pinch = new PinchZoomSource(input);
        const events = [];
        pinch.onPinchStarted = () => events.push('started');
        pinch.startDelayMs = 1;
        input.down(1, 0, 0);
        pinch._firstFingerTime -= 1000;
        input.down(2, 100, 0);
        input.up(1); // 待定取消
        assert.equal(pinch._isPending, false);
        assert.deepEqual(events, []);
    });

    test('startDelayMs setter 钳制负数到 0', () => {
        const { pinch } = setup();
        pinch.startDelayMs = -100;
        assert.equal(pinch.startDelayMs, 0);
    });
});

describe('PinchZoomSource V1 — 配置', () => {
    test('默认使用 TOLERANCE.PINCH，可注入自定义容差表', () => {
        const input = createFakeInput();
        const pinch = new PinchZoomSource(input, { toleranceSet: { mouse: 1, touch: 100, stylus: 4 } });
        const events = [];
        pinch.onPinchDelta = () => events.push('delta');
        input.down(1, 0, 0);
        input.down(2, 100, 0);
        input.move(1, -30, 0);  // dist 130，仅超默认 8 但未超 100
        input.move(2, 130, 0);  // dist 160，仍未超 100 容差
        assert.deepEqual(events, [], '自定义 100px 容差下不应发射');
        input.move(1, -100, 0);
        input.move(2, 200, 0);  // dist 300，Δdist=200 ≥ 100 → 发射
        assert.deepEqual(events, ['delta']);
    });

    test('PINCH_MIN_DISTANCE 与容差常量取自共享模块', () => {
        assert.equal(PINCH_MIN_DISTANCE, 20);
        assert.equal(TOLERANCE.PINCH.touch, 8);
    });
});