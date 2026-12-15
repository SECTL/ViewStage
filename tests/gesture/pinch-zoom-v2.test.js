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
import { PINCH_MIN_DISTANCE, PINCH_FRAME_RATIO_MAX, PINCH_FRAME_RATIO_MIN, TOLERANCE } from '../../src/modules/gesture/tolerance.js';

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

describe('PinchZoomSourceV2 — 补射：抬起时 rAF 未跑的那一帧不被吞（ViewPDF §6）', () => {
    test('最后一帧 move 只调度了 rAF，inputUp 时补射该增量', () => {
        const { input, pinch, events } = setup();
        input.down(1, 0, 0);
        input.down(2, 100, 0);
        input.move(1, -15, 0); input.move(2, 115, 0); raf.flush(); // 建参考 130，不发射
        assert.equal(deltas(events).length, 0);
        assert.equal(pinch._prevDistance, 130);
        // 最后一次 move 把距离拉到 200：只调度 rAF，尚未 flush
        input.move(1, 0, 0); input.move(2, 200, 0);
        assert.equal(raf.pending, 1);
        input.up(2); // inputUp 先把指针删掉再派发 → 补射只能靠存下的手指位置
        assert.equal(deltas(events).length, 1, '抬起时必须补射最后一帧增量');
        assert.ok(Math.abs(deltas(events)[0].scale - 200 / 130) < 1e-9);
        assert.equal(events.filter(e => e.stage === 'completed').length, 1, '补射不重复收尾');
        assert.equal(pinch._emitRafId, null, 'rAF 句柄已清');
        raf.flush();
        assert.equal(deltas(events).length, 1, '取消/补射后不得再发射');
    });

    test('cancelPinch 有待发射帧时也先补射再结束', () => {
        const { input, pinch, events } = setup();
        input.down(1, 0, 0);
        input.down(2, 100, 0);
        input.move(1, -15, 0); input.move(2, 115, 0); raf.flush(); // prev=130
        input.move(1, 0, 0); input.move(2, 200, 0);               // 待发射 200/130
        pinch.cancelPinch();
        assert.equal(deltas(events).length, 1);
        assert.ok(Math.abs(deltas(events)[0].scale - 200 / 130) < 1e-9);
        assert.equal(events.at(-1).stage, 'completed');
        assert.equal(events.at(-1).virtualType, VirtualDeviceType.LostCapture);
    });
});

describe('PinchZoomSourceV2 — blockStart 起手拦截（ViewPDF §7）', () => {
    test('blockStart 为真：第二指不启动 pinch、不进 pending', () => {
        const { input, pinch, events } = setup();
        pinch.blockStart = () => true;
        input.down(1, 0, 0);
        input.down(2, 100, 0);
        assert.equal(pinch.isPinching, false);
        assert.equal(pinch._isPending, false);
        assert.equal(events.filter(e => e.stage === 'started').length, 0);
    });

    test('blockStart 转为假后恢复启动', () => {
        const { input, pinch, events } = setup();
        let blocked = true;
        pinch.blockStart = () => blocked;
        input.down(1, 0, 0);
        input.down(2, 100, 0);
        assert.equal(pinch.isPinching, false);
        blocked = false;
        input.up(1); input.up(2); // 清场后重新双指
        input.down(1, 0, 0);
        input.down(2, 100, 0);
        assert.equal(pinch.isPinching, true);
        assert.equal(events.filter(e => e.stage === 'started').length, 1);
    });

    test('pending 等待期间 blockStart 为真：误触手指不再升级成 pinch', () => {
        const { input, pinch, events } = setup();
        let blocked = false;
        pinch.blockStart = () => blocked;
        pinch.startDelayMs = 1;
        input.down(1, 0, 0);
        pinch._firstFingerTime -= 1000;
        input.down(2, 100, 0); // 进入待定
        assert.equal(pinch._isPending, true);
        blocked = true; // 笔画已超过 100ms：新落下的手指是误触
        input.move(1, -50, 0); // 两指都超容差，但 blockStart 拦下
        input.move(2, 150, 0);
        assert.equal(pinch._isPending, false, 'pending 被清除');
        assert.equal(pinch.isPinching, false, '不得激活缩放');
        assert.equal(events.filter(e => e.stage === 'started').length, 0);
    });
});

describe('PinchZoomSourceV2 — setPointerFilter 误触指针过滤（ViewPDF §8）', () => {
    test('过滤后只剩一个有效指针：不启动；恢复两个有效指针才启动', () => {
        const { input, pinch, events } = setup();
        pinch.setPointerFilter((id) => id !== 2);
        input.down(1, 0, 0);
        input.down(2, 100, 0);
        assert.equal(pinch.isPinching, false, '有效指针不足两个');
        input.down(3, 200, 0);
        assert.equal(pinch.isPinching, true, '两个有效指针后启动');
        assert.deepEqual(pinch._pinchIds, [1, 3], '配对取有效指针');
        assert.equal(events.filter(e => e.stage === 'started').length, 1);
    });

    test('传 null 恢复全部参与', () => {
        const { input, pinch } = setup();
        pinch.setPointerFilter((id) => id !== 2);
        pinch.setPointerFilter(null);
        input.down(1, 0, 0);
        input.down(2, 100, 0);
        assert.equal(pinch.isPinching, true);
        assert.equal(pinch._pointerFilter, null);
    });

    test('过滤同样作用于帧发射：误触手指不参与配对、不扰动中点', () => {
        const { input, pinch, events } = setup();
        pinch.setPointerFilter((id) => id !== 2);
        input.down(1, 0, 0);
        input.down(2, 400, 0);   // 掌托落在远处：有效指针不足两个 → 不启动
        assert.equal(pinch.isPinching, false);
        input.down(3, 100, 0);   // 有效指针 [1,3] → 启动
        assert.deepEqual(pinch._pinchIds, [1, 3]);
        input.move(1, -15, 0); input.move(3, 115, 0); raf.flush(); // 配对 [1,3]：dist 130
        assert.equal(deltas(events).length, 0);                     // 对称张开 → 死区
        input.move(2, 900, 0);  // 掌托大幅移动：不进入配对、不写入参考
        input.move(1, 0, 0); input.move(3, 200, 0); raf.flush();    // dist 200（配对间距）
        assert.equal(deltas(events).length, 1);
        assert.ok(Math.abs(deltas(events)[0].scale - 200 / 130) < 1e-9);
        assert.equal(deltas(events)[0].centerX, 100, '中点只由有效配对决定');
    });
});

describe('PinchZoomSourceV2 — scaleArmDistance 批注模式启动距离（ViewPDF §9）', () => {
    test('未达启动距离不缩放，但参考距离持续跟随；过阈值从当前间距平滑开始', () => {
        const { input, pinch, events } = setup();
        input.down(1, 0, 0);   // 初始 dist 100、中点 50
        input.down(2, 100, 0);
        pinch.scaleArmDistance = 40;
        input.move(1, -10, 0); input.move(2, 110, 0); raf.flush(); // 间距 120（变化 20 < 40）
        assert.equal(deltas(events).length, 0);
        assert.equal(pinch._scaleArmed, false, '尚未启动');
        input.move(1, -19, 0); input.move(2, 119, 0); raf.flush(); // 间距 138（变化 38 < 40）
        assert.equal(deltas(events).length, 0);
        assert.equal(pinch._prevDistance, 138, '未启动期间参考距离持续跟随');
        input.move(1, -30, 0); input.move(2, 130, 0); raf.flush(); // 间距 160 → 启动
        assert.equal(pinch._scaleArmed, true, '达到启动距离');
        assert.equal(deltas(events).length, 1);
        assert.ok(Math.abs(deltas(events)[0].scale - 160 / 138) < 1e-9, '从当前间距起算而非 160/100');
    });

    test('未启动期间只平移：缩放比恒 1、中点跟随', () => {
        const { input, pinch, events } = setup();
        input.down(1, 0, 0);
        input.down(2, 100, 0);
        pinch.scaleArmDistance = 40;
        input.move(1, -5, 0); input.move(2, 125, 0); raf.flush(); // 间距 130（变化 30<40），中点 60
        assert.equal(deltas(events).length, 1);
        assert.equal(deltas(events)[0].scale, 1);
        assert.equal(deltas(events)[0].centerX, 60);
        input.move(1, -4, 0); input.move(2, 132, 0); raf.flush(); // 间距 136，中点 64
        assert.equal(deltas(events).length, 2);
        assert.equal(deltas(events)[1].scale, 1);
        assert.equal(deltas(events)[1].centerX, 64);
    });

    test('置 0（移动模式）：不做启动距离等待，立即缩放', () => {
        const { input, pinch, events } = setup();
        input.down(1, 0, 0);
        input.down(2, 100, 0);
        input.move(1, -10, 0); input.move(2, 110, 0); raf.flush(); // 建参考 120
        input.move(1, -30, 0); input.move(2, 130, 0); raf.flush(); // 间距 160
        assert.equal(deltas(events).length, 1);
        assert.ok(Math.abs(deltas(events)[0].scale - 160 / 120) < 1e-9);
    });

    test('新一轮 pinch 重新等待启动（标志在 _startPinch 复位）', () => {
        const { input, pinch, events } = setup();
        input.down(1, 0, 0);
        input.down(2, 100, 0);
        pinch.scaleArmDistance = 40;
        input.move(1, -30, 0); input.move(2, 130, 0); raf.flush(); // 过阈值 → armed
        assert.equal(pinch._scaleArmed, true);
        input.up(1); // 结束本轮，剩一指 → 不自动重开
        input.down(3, 200, 0); // 新手势
        assert.equal(pinch.isPinching, true);
        assert.equal(pinch._scaleArmed, false, '新一轮重新等待启动');
        assert.equal(events.filter(e => e.stage === 'started').length, 2);
    });
});

describe('PinchZoomSourceV2 — 容差集与死区切换（ViewPDF motion.js _apply_pinch_mode 等价物）', () => {
    test('setToleranceSet(null) 恢复默认 PINCH，自定义集影响激活判定', () => {
        const { input, pinch, events } = setup();
        // 默认 PINCH.touch=8：distFromInitial 50 远超容差 → 越过激活阈值
        input.down(1, 0, 0);
        input.down(2, 100, 0);
        input.move(1, -50, 0); input.move(2, 150, 0); raf.flush();
        assert.equal(pinch._beyondTolerance, true);
        assert.equal(deltas(events).length, 0); // 对称张开 → 中点未动 → 死区

        // 新 pinch + 自定义大容差：同样位移仍在容差内 → 未激活
        const b = setup();
        b.pinch.setToleranceSet({ mouse: 1, touch: 200, stylus: 4 });
        b.input.down(1, 0, 0);
        b.input.down(2, 100, 0);
        b.input.move(1, -50, 0); b.input.move(2, 150, 0); raf.flush();
        assert.equal(b.pinch._beyondTolerance, false, '大容差下未越过激活阈值');
        assert.equal(deltas(b.events).length, 0);

        b.pinch.setToleranceSet(null);
        assert.equal(b.pinch._toleranceSet, TOLERANCE.PINCH, 'null 恢复默认集');
        b.input.move(1, -80, 0); b.input.move(2, 180, 0); raf.flush();
        assert.equal(b.pinch._beyondTolerance, true, '恢复默认后越过阈值');
    });

    test('setDeadBand 放大死区吞掉微动，resetDeadBand 恢复默认灵敏度', () => {
        const { input, pinch, events } = setup();
        input.down(1, 0, 0);
        input.down(2, 100, 0);
        input.move(1, -15, 0); input.move(2, 115, 0); raf.flush(); // prev=130
        // 默认死区（0.001 / 0.75px）：比值偏离 0.23%（>0.001）→ 发射
        input.move(1, -15.15, 0); input.move(2, 115.15, 0); raf.flush();
        assert.equal(deltas(events).length, 1);
        assert.ok(Math.abs(pinch._prevDistance - 130.3) < 1e-9);

        // 批注死区（0.004 / 2.5px）：同样量级的微动被吞掉，参考距离不更新
        pinch.setDeadBand(0.004, 2.5);
        input.move(1, -15.3, 0); input.move(2, 115.3, 0); raf.flush();
        assert.equal(deltas(events).length, 1, '微动被放大死区吞掉');
        assert.ok(Math.abs(pinch._prevDistance - 130.3) < 1e-9, '死区不更新参考距离');

        // 恢复默认：同等量级微动重新发射
        pinch.resetDeadBand();
        input.move(1, -15.45, 0); input.move(2, 115.45, 0); raf.flush(); // 间距 130.9，比值 130.9/130.3
        assert.equal(deltas(events).length, 2);
        assert.ok(Math.abs(pinch._prevDistance - 130.9) < 1e-9);
    });
});

describe('PinchZoomSourceV2 — rAF 单绑定与指针过滤缓存', () => {
    test('帧回调复用同一绑定函数（不每帧新建箭头函数）', () => {
        const queueRaf = globalThis.requestAnimationFrame;
        const cbs = [];
        globalThis.requestAnimationFrame = (cb) => { cbs.push(cb); return queueRaf(cb); };
        try {
            const { input, pinch } = setup();
            input.down(1, 0, 0);
            input.down(2, 100, 0);
            input.move(1, -50, 0); input.move(2, 150, 0); raf.flush();
            input.move(1, 0, 0); input.move(2, 200, 0); raf.flush();
            assert.ok(cbs.length >= 2, '至少调度两帧');
            assert.equal(cbs[0], cbs[1], '两帧必须是同一个回调引用');
            assert.equal(cbs[0], pinch._boundEmitPinchFrame, '回调即构造时绑定的一次性引用');
        } finally {
            globalThis.requestAnimationFrame = queueRaf;
        }
    });

    test('参与指针缓存按 InputSource.activeVersion 失效', () => {
        // 本地替身：createFakeInput 不提供 activeVersion，这里补一个带版本号的
        const base = createFakeInput();
        let version = 0;
        const positions = new Map();
        const versioned = Object.create(base, {
            activeVersion: { get: () => version },
        });
        const origDown = base.down.bind(base);
        const origUp = base.up.bind(base);
        versioned.down = (id, x, y, opts) => { version++; origDown(id, x, y, opts); positions.set(id, { x, y }); };
        versioned.up = (id, opts) => { version++; origUp(id, opts); positions.delete(id); };

        let filterCalls = 0;
        const pinch = new PinchZoomSourceV2(versioned);
        pinch.setPointerFilter((id) => { filterCalls++; return id !== 2; });
        versioned.down(1, 0, 0);
        versioned.down(2, 100, 0);
        assert.equal(pinch._eligibleEvents().length, 1);

        // 版本不变：复用缓存（过滤器不重跑、返回同一数组引用）
        const a = pinch._eligibleEvents();
        const callsAfterFirst = filterCalls;
        const b = pinch._eligibleEvents();
        assert.equal(a, b, '版本不变时复用同一缓存数组');
        assert.equal(filterCalls, callsAfterFirst, '版本不变时过滤器不重跑');

        // 指针集合增删（版本变化）：缓存失效并重算
        versioned.down(3, 200, 0);
        assert.equal(pinch._eligibleEvents().length, 2);
        versioned.up(3);
        assert.equal(pinch._eligibleEvents().length, 1);

        // 换过滤器：缓存立即作废
        pinch.setPointerFilter(null);
        assert.equal(pinch._eligibleEvents().length, versioned.activeEvents.length);
    });
});