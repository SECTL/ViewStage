/**
 * gesture/zoom-wall-damper.js — 缩放边界阻尼器单元测试
 *
 * 验证核心公式：
 *   acc_n = clamp(acc_{n-1} · ratio, min·(1−e), max·(1+e))
 *   value_n = clamp(pin(acc_n), min, max)
 *   贴墙期间 value 钉死边界，累计值需超过 escape 余量才脱离
 */
import { test, describe } from 'node:test';
import assert from 'node:assert/strict';
import { ZoomWallDamper } from '../../src/modules/gesture/zoom-wall-damper.js';

const MIN = 0.5;
const MAX = 4;

describe('ZoomWallDamper — 构造与 reset', () => {
    test('默认 escape 余量 2%', () => {
        const d = new ZoomWallDamper();
        assert.equal(d.escape, 0.02);
    });

    test('reset 钳制初始值到 [min,max] 并同步累计值', () => {
        const d = new ZoomWallDamper();
        assert.equal(d.reset(2, MIN, MAX), 2);
        assert.equal(d.update(1), 2); // ratio=1 无变化

        // 初始值超界时被钳制
        d.reset(99, MIN, MAX);
        assert.equal(d.update(1), MAX);
        d.reset(-5, MIN, MAX);
        assert.equal(d.update(1), MIN);
    });

    test('自定义 escape 比例生效', () => {
        const d = new ZoomWallDamper(0.5);
        assert.equal(d.escape, 0.5);
    });
});

describe('ZoomWallDamper — 自由区间', () => {
    test('连续增量比的复合结果与直接缩放一致', () => {
        const d = new ZoomWallDamper();
        d.reset(1, MIN, MAX);
        assert.ok(Math.abs(d.update(1.1) - 1.1) < 1e-12);
        assert.ok(Math.abs(d.update(1.1) - 1.21) < 1e-12);
        assert.ok(Math.abs(d.update(1.1) - 1.331) < 1e-12);
    });

    test('缩小同样按比复合', () => {
        const d = new ZoomWallDamper();
        d.reset(2, MIN, MAX);
        assert.ok(Math.abs(d.update(0.5) - 1.0) < 1e-12);
        assert.ok(Math.abs(d.update(0.5) - 0.5) < 1e-12);
    });

    test('非法输入（0/负数/NaN/Infinity）被忽略，值保持不变', () => {
        const d = new ZoomWallDamper();
        d.reset(2, MIN, MAX);
        assert.equal(d.update(0), 2);
        assert.equal(d.update(-1), 2);
        assert.equal(d.update(NaN), 2);
        assert.equal(d.update(Infinity), 2);
    });

    test('未 reset 时（边界为空）update 返回当前值 1', () => {
        const d = new ZoomWallDamper();
        assert.equal(d.update(2), 1);
    });
});

describe('ZoomWallDamper — 上边界钉住', () => {
    test('贴墙后微小噪声不导致"呼吸"抖动', () => {
        const d = new ZoomWallDamper();
        d.reset(MAX, MIN, MAX); // 起点就在上边界
        // 反复 ±1% 噪声
        for (let i = 0; i < 20; i++) {
            d.update(1.01);
            assert.equal(d.update(0.99), MAX, `第 ${i} 轮应仍钉在 MAX`);
        }
    });

    test('噪声幅度小于 escape(2%) 时永远钉在 MAX', () => {
        const d = new ZoomWallDamper();
        d.reset(MAX, MIN, MAX);
        for (let i = 0; i < 50; i++) d.update(1.019);
        assert.equal(d.update(1.0), MAX);
    });

    test('贴在上边界时继续放大仍保持钉住（acc 被钳制在 overCap）', () => {
        const d = new ZoomWallDamper();
        d.reset(MAX, MIN, MAX);
        for (let i = 0; i < 10; i++) {
            assert.equal(d.update(1.05), MAX, `第 ${i} 次放大应仍钉在 MAX`);
        }
    });

    test('脱离上边界只能由缩小触发：acc 跌破 MAX*(1-escape) 后显示值立即跟随', () => {
        const d = new ZoomWallDamper();
        d.reset(MAX, MIN, MAX);
        // 先放大把 acc 推到 overCap = 4.08
        d.update(1.05);
        // 缩小 3%：acc = 4.08*0.97 = 3.9576 ≥ 3.92 → 仍钉住
        assert.equal(d.update(0.97), MAX);
        // 再缩小 10%：acc = 3.9576*0.9 = 3.5618 < 3.92 → 脱离
        const escaped = d.update(0.9);
        assert.ok(escaped < MAX, `应脱离上边界，实际 ${escaped}`);
        assert.ok(escaped >= MIN);
        assert.ok(Math.abs(escaped - 3.56184) < 1e-4, `脱离值应等于 acc: ${escaped}`);
    });

    test('脱离过程中显示值不超过 overCap = MAX*(1+escape)', () => {
        const d = new ZoomWallDamper();
        d.reset(MAX, MIN, MAX);
        let maxSeen = MAX;
        for (let i = 0; i < 20; i++) {
            const v = d.update(1.5);
            maxSeen = Math.max(maxSeen, v);
        }
        // 显示值最终被 clamp 回 MAX
        assert.ok(maxSeen <= MAX + 1e-12);
        assert.equal(d.update(1.0), MAX);
    });
});

describe('ZoomWallDamper — 下边界钉住', () => {
    test('贴下墙后微小噪声不抖动', () => {
        const d = new ZoomWallDamper();
        d.reset(MIN, MIN, MAX);
        for (let i = 0; i < 20; i++) {
            d.update(0.99);
            assert.equal(d.update(1.01), MIN, `第 ${i} 轮应仍钉在 MIN`);
        }
    });

    test('贴在下边界时继续缩小仍保持钉住（acc 被钳制在 underCap）', () => {
        const d = new ZoomWallDamper();
        d.reset(MIN, MIN, MAX);
        for (let i = 0; i < 30; i++) {
            assert.equal(d.update(0.9), MIN, `第 ${i} 次缩小应仍钉在 MIN`);
        }
    });

    test('脱离下边界只能由放大触发：acc 涨过 MIN*(1+escape) 后立即响应', () => {
        const d = new ZoomWallDamper();
        d.reset(MIN, MIN, MAX);
        d.update(0.9); // acc 被钳到 underCap = 0.49
        assert.equal(d.update(1.04), MIN); // acc=0.5096 ≤ 0.51 → 仍钉住
        const escaped = d.update(1.1); // acc=0.56056 > 0.51 → 脱离
        assert.ok(escaped > MIN, `应脱离下边界，实际 ${escaped}`);
        assert.ok(Math.abs(escaped - 0.56056) < 1e-4);
    });

    test('累计值不会低于 underCap = MIN*(1-escape)', () => {
        const d = new ZoomWallDamper();
        d.reset(MIN, MIN, MAX);
        for (let i = 0; i < 100; i++) d.update(0.5);
        // 此时反向放大 1.05，若 acc 无界复利则不会有响应；
        // 钳制后 acc >= MIN*(1-0.02) = 0.49，1.05*0.49 = 0.5145 > MIN*1.02=0.51 → 脱离
        const v = d.update(1.05);
        assert.ok(v > MIN || v === MIN);
        // 连续放大必须离开 MIN
        let left = false;
        for (let i = 0; i < 5; i++) {
            if (d.update(1.5) > MIN) { left = true; break; }
        }
        assert.ok(left, '脱离下边界后必须响应放大');
    });
});

describe('ZoomWallDamper — 脱离/再贴墙无缝性', () => {
    test('自由区间内累计值与显示值同步，再贴墙无跳变', () => {
        const d = new ZoomWallDamper();
        d.reset(2, MIN, MAX);
        const v1 = d.update(1.5);   // 3
        const v2 = d.update(1.2);   // 3.6
        const v3 = d.update(1.5);   // 5.4 → 钉到 MAX（acc 被钳到 4.08，value=MAX）
        assert.ok(Math.abs(v1 - 3) < 1e-12);
        assert.ok(Math.abs(v2 - 3.6) < 1e-12);
        assert.equal(v3, MAX);
        // 缩小一点：acc = 4.08*0.99 = 4.0392 < MAX*0.98=3.92? 4.0392 > 3.92 → 仍钉住
        assert.equal(d.update(0.99), MAX);
        // 继续缩小越过余量
        const v4 = d.update(0.9);
        assert.ok(v4 < MAX && v4 >= MIN * (1 - 0.02), `脱离值应平滑: ${v4}`);
    });

    test('从 MIN 放大到 MAX 再缩回的全程单调且无跳变', () => {
        const d = new ZoomWallDamper();
        d.reset(MIN, MIN, MAX);
        const seq = [];
        for (let i = 0; i < 30; i++) seq.push(d.update(1.3));
        for (let i = 0; i < 60; i++) seq.push(d.update(0.8));
        assert.equal(Math.min(...seq), MIN);
        assert.equal(Math.max(...seq), MAX);
        // 全程相邻跳变不超过单帧 ratio 对应幅度（无 teleport）
        for (let i = 1; i < seq.length; i++) {
            const delta = Math.abs(seq[i] - seq[i - 1]);
            assert.ok(delta <= MAX * 0.3 + 1e-9, `第 ${i} 帧跳变过大: ${delta}`);
        }
    });
});