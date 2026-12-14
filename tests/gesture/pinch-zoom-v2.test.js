/**
 * gesture/pinch-zoom-v2.js — V2 增量式捏合识别器单元测试
 *
 * V2 语义：每帧增量比（currentDist / max(prevDistance, 20)），帧对齐发射（rAF 合并），
 * 中点锚点，微动死区，单帧比值夹取 [1/3, 3]，边界行为完全外置给 ZoomWallDamper。
 */
import { test, describe, beforeEach } from 'node:test';
import assert from 'node:assert/strict';
import { installBrowserEnv, installRafQueue, createFakeInput } from '../helpers/env.js';
import { PinchZoomSourceV2 } from '../../src/modules/gesture/pinch-zoom-v2.js';
import { VirtualDeviceType } from '../../src/modules/gesture/types.js';
import { PINCH_MIN_DISTANCE, PINCH_FRAME_RATIO_MAX, PINCH_FRAME_RATIO_MIN } from '../../src/modules/gesture/tolerance.js';

installBrowserEnv();

const raf = installRafQueue();

function setup(options = {}) {
    const input = createFakeInput();
    const events = [];
    const pinch = new PinchZoomSourceV2(input, options);
    pinch.onPinchStarted = (p) => events.push({ stage: 'started', ...p, finger0: { ...p.finger0 }, finger1: { ...p.finger1 } });
    pinch.onPinchDelta = (p) => events.push({ stage: 'delta', ...p, finger0: { ...p.finger0 }, finger1: { ...p.finger1 } });
    pinch.onPinchCompleted = (p) => events.push({ stage: 'completed', ...p });
    return { input, pinch, events };
}

const deltas = (events) => events.filter(e => e.stage === 'delta');

describe('PinchZoomSourceV2 — 帧对齐发射模型', () => {
    test('inputMove 只做调度，flush 一帧后才计算并发射', () => {
        const { input, pinch, events } = setup();
        input.down(1, 0, 0);
        input.down(2, 100, 0);
        assert.equal(events.length, 1); // started
        input.move(1, -50, 0);
        input.move(2, 150, 0);
        assert.equal(deltas(events).length, 0, '未 flush 前不得发射');
        assert.equal(raf.pending, 1);
        raf.flush();
        // 激活帧：dist 200（vs initial 100），prev=200 → ratio=1；
        // 中点未动（对称张开）→ 命中死区，不发射
        assert.equal(deltas(events).length, 0);
        assert.equal(raf.pending, 0);
    });

    test('同一帧内多个 move 合并为一次 delta', () => {
        const { input, events } = setup();
        input.down(1, 0, 0);
        input.down(2, 100, 0);
        // 第一帧：对称张开至 200（激活但不发射）
        input.move(1, -50, 0);
        input.move(2, 150, 0);
        raf.flush();
        // 第二帧：一指多次 move + 另一指一次 move
        input.move(1, -60, 0);
        input.move(1, -70, 0);
        input.move(1, -80, 0);
        input.move(2, 160, 0);
        assert.equal(raf.pending, 1);
        raf.flush();
        assert.equal(deltas(events).length, 1, '同帧多次 move 必须合并');
        // 该帧最终位置 (-80,0)/(160,0)：dist 240，prev 200 → ratio 1.2
        assert.ok(Math.abs(deltas(events)[0].scale - 1.2) < 1e-9);
    });

    test('增量比值相对于上一发射帧（链式复合）', () => {
        const { input, events } = setup();
        input.down(1, 0, 0);
        input.down(2, 100, 0);
        input.move(1, -50, 0); input.move(2, 150, 0); raf.flush(); // prev=200
        input.move(1, 0, 0); input.move(2, 200, 0); raf.flush();   // dist 200, ratio 1 → 中点移动(50→100)越过死区 → 发射
        assert.equal(deltas(events).length, 1);
        assert.ok(Math.abs(deltas(events)[0].scale - 1) < 1e-9);
        input.move(1, 0, 0); input.move(2, 300, 0); raf.flush();   // dist 300, prev 200 → 1.5
        assert.ok(Math.abs(deltas(events).at(-1).scale - 1.5) < 1e-9);
        assert.ok(Math.abs(deltas(events).at(-1).deltaScale - 0.5) < 1e-9);
    });

    test('中点位移越过死区(0.75px)时即使比值不变也发射', () => {
        const { input, events } = setup();
        input.down(1, 0, 0);
        input.down(2, 100, 0);
        input.move(1, -50, 0); input.move(2, 150, 0); raf.flush(); // prev=200, 未发射
        // 整体平移 5px：dist 不变（ratio 1），中点移动 5px > 0.75 → 发射
        input.move(1, -45, 0); input.move(2, 155, 0); raf.flush();
        assert.equal(deltas(events).length, 1);
        assert.ok(Math.abs(deltas(events)[0].scale - 1) < 1e-9);
        assert.equal(deltas(events)[0].centerX, 55);
    });
});

describe('PinchZoomSourceV2 — 死区与保护', () => {
    test('微动（比值变化 <0.1% 且中点 <0.75px）被跳过且不更新参考距离', () => {
        const { input, events } = setup();
        input.down(1, 0, 0);
        input.down(2, 100, 0);
        input.move(1, -50, 0); input.move(2, 150, 0); raf.flush(); // prev=200
        // 微动 0.05px：dist 200.05 → ratio 1.00025 < 0.001? 1.00025-1=0.00025 < 0.001 ✓ 中点 0.05² < 0.5625 ✓ → 死区
        input.move(1, -50.025, 0); input.move(2, 150.025, 0); raf.flush();
        assert.equal(deltas(events).length, 0);
        // 参考距离未变：下一步较大移动仍从 200 起算
        input.move(1, 50, 0); input.move(2, 250, 0); raf.flush();  // dist 200 → ratio 1，中点 (50→150) 移动 → 发射
        assert.equal(deltas(events).length, 1);
        assert.ok(Math.abs(deltas(events)[0].scale - 1) < 1e-9);
    });

    test('单帧比值被夹取到 [1/3, 3]', () => {
        const { input, events } = setup();
        input.down(1, 0, 0);
        input.down(2, 100, 0);
        input.move(1, -50, 0); input.move(2, 150, 0); raf.flush(); // prev=200
        // 突伸到 2000：ratio 10 → 夹到 3
        input.move(1, 0, 0); input.move(2, 2000, 0); raf.flush();
        assert.ok(Math.abs(deltas(events).at(-1).scale - PINCH_FRAME_RATIO_MAX) < 1e-9);
        // 突缩到 30：ratio 0.015 → 夹到 1/3
        input.move(1, 0, 0); input.move(2, 30, 0); raf.flush();
        assert.ok(Math.abs(deltas(events).at(-1).scale - PINCH_FRAME_RATIO_MIN) < 1e-9);
        assert.equal(PINCH_FRAME_RATIO_MAX, 3);
        assert.equal(PINCH_FRAME_RATIO_MIN, 1 / 3);
    });

    test('两指并拢到 < PINCH_MIN_DISTANCE(20) 时冻结且不更新参考距离', () => {
        const { input, pinch, events } = setup();
        input.down(1, 0, 0);
        input.down(2, 100, 0);
        input.move(1, -50, 0); input.move(2, 150, 0); raf.flush(); // prev=200
        input.move(1, 100, 0); input.move(2, 110, 0); raf.flush(); // dist 10 < 20 → 冻结
        assert.equal(deltas(events).length, 0);
        // 冻结期间 prev 保持 200：下一帧从 200 起算
        input.move(1, 0, 0); input.move(2, 200, 0); raf.flush();   // dist 200 → ratio 1
        assert.equal(deltas(events).length, 1);
        assert.ok(Math.abs(deltas(events)[0].scale - 1) < 1e-9);
        assert.equal(pinch.isPinching, true);
    });

    test('容差内移动不激活（首帧死区）', () => {
        const { input, pinch, events } = setup();
        input.down(1, 0, 0);
        input.down(2, 100, 0);
        input.move(1, 0, 2); input.move(2, 100, 2); raf.flush();
        assert.equal(deltas(events).length, 0);
        assert.equal(pinch.isPinching, true);
    });
});

describe('PinchZoomSourceV2 — 与外置边界的关系', () => {
    test('内部不钳制 min/max（边界交给 ZoomWallDamper；构造参数不再存储）', () => {
        const { input, pinch, events } = setup({ minScale: 2, maxScale: 4 });
        // 死字段已移除：模块不再保存 min/max
        assert.equal(pinch._minScale, undefined);
        assert.equal(pinch._maxScale, undefined);
        input.down(1, 0, 0);
        input.down(2, 100, 0);
        input.move(1, -50, 0); input.move(2, 150, 0); raf.flush();
        // 缩到极小：ratio 1/3 远超 min=2，但模块不钳制
        input.move(1, 40, 0); input.move(2, 80, 0); raf.flush();   // dist 40, prev 200 → 0.2 → 夹到 1/3
        assert.ok(Math.abs(deltas(events).at(-1).scale - 1 / 3) < 1e-9);
    });
});

describe('PinchZoomSourceV2 — 结束与生命周期', () => {
    test('被追踪指抬起 → completed（scale/originScale 恒为 1）', () => {
        const { input, pinch, events } = setup();
        input.down(1, 0, 0);
        input.down(2, 100, 0);
        input.move(1, -50, 0); input.move(2, 150, 0); raf.flush();
        input.up(1);
        const completed = events.find(e => e.stage === 'completed');
        assert.ok(completed);
        assert.equal(completed.scale, 1);
        assert.equal(completed.originScale, 1);
        assert.equal(completed.virtualType, VirtualDeviceType.Device);
        assert.equal(pinch.isPinching, false);
    });

    test('剩余 ≥2 指时立即用剩余手指重开捏合', () => {
        const { input, events } = setup();
        input.down(1, 0, 0);
        input.down(2, 100, 0);
        input.down(3, 200, 0);
        input.up(1);
        const starts = events.filter(e => e.stage === 'started');
        assert.equal(starts.length, 2);
        assert.equal(events.at(-1).stage, 'started');
    });

    test('cancelPinch 以 lost-capture 结束', () => {
        const { input, pinch, events } = setup();
        input.down(1, 0, 0);
        input.down(2, 100, 0);
        input.move(1, -50, 0); input.move(2, 150, 0);
        raf.flush();
        pinch.cancelPinch();
        assert.equal(pinch.isPinching, false);
        assert.equal(events.find(e => e.stage === 'completed').virtualType, VirtualDeviceType.LostCapture);
        // 取消后 flush 待处理帧不应再发射
        raf.flush();
        assert.equal(deltas(events).length, 0);
    });

    test('destroy 取消待处理 rAF 且不再发射', () => {
        const { input, pinch, events } = setup();
        input.down(1, 0, 0);
        input.down(2, 100, 0);
        input.move(1, -50, 0); input.move(2, 150, 0);
        assert.equal(raf.pending, 1);
        pinch.destroy();
        raf.flush();
        assert.equal(deltas(events).length, 0);
        input.up(1);
        assert.ok(!events.some(e => e.stage === 'completed'), 'destroy 后不得再结束回调');
    });

    test('startDelayMs 待定机制与 V1 一致（两指都超容差才激活）', () => {
        const input = createFakeInput();
        const pinch = new PinchZoomSourceV2(input);
        const stages = [];
        pinch.onPinchStarted = () => stages.push('started');
        pinch.onPinchDelta = () => stages.push('delta');
        pinch.startDelayMs = 1;
        input.down(1, 0, 0);
        pinch._firstFingerTime -= 1000;
        input.down(2, 100, 0); // 待定
        input.move(1, -50, 0); // 一指超容差 → 仍待定
        assert.deepEqual(stages, []);
        input.move(2, 150, 0); // 两指齐备 → 激活
        assert.deepEqual(stages, ['started']);
        raf.flush(); // 激活帧 dist 200 对称张开 → 死区，无 delta
        assert.deepEqual(stages, ['started']);
        input.move(1, 0, 0); input.move(2, 200, 0); raf.flush();
        assert.deepEqual(stages, ['started', 'delta']);
    });
});