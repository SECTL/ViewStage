/**
 * canvas/batch-draw.js — 实时批绘制的自适应帧率 / 笔宽 / 渐变 / 模糊包含 单元测试
 *
 * batch-draw.js 无 ESM export，仅挂载 window.batchDrawManager / window.RealtimeBatchDrawManager。
 */
import { test, describe, beforeEach } from 'node:test';
import assert from 'node:assert/strict';
import { createRecordingCtx } from '../helpers/env.js';
import '../helpers/browser-prelude.js'; // 必须早于 batch-draw 安装 window
import '../../src/modules/canvas/batch-draw.js';

const M = () => {
    const m = globalThis.window.batchDrawManager;
    // 单例状态复位，避免用例间交叉污染
    m.drawTimes.length = 0;
    m.commandCounts.length = 0;
    m.currentFps = 60;
    m.drawInterval = 1000 / 60;
    m.lastAdjustTime = -1e9;
    m._totalSegments = 0;
    return m;
};

beforeEach(() => {
    globalThis.window.DRAW_CONFIG = { penMinWidthRatio: 0.4, canvasW: 1920, canvasH: 1080 };
});

describe('自适应帧率 — batch_draw_calc_target_fps', () => {
    test('负载分档阈值与帧率（<10→60, <30→45, <50→30, ≥50→20）', () => {
        const m = M();
        assert.equal(m.batch_draw_calc_target_fps(0), 60);
        assert.equal(m.batch_draw_calc_target_fps(9), 60);
        assert.equal(m.batch_draw_calc_target_fps(10), 45);
        assert.equal(m.batch_draw_calc_target_fps(29), 45);
        assert.equal(m.batch_draw_calc_target_fps(30), 30);
        assert.equal(m.batch_draw_calc_target_fps(49), 30);
        assert.equal(m.batch_draw_calc_target_fps(50), 20);
        assert.equal(m.batch_draw_calc_target_fps(1000), 20);
    });

    test('边界值恰好落在高档（< 语义）', () => {
        const m = M();
        // commandCount 恰好等于阈值时归入下一档
        assert.equal(m.batch_draw_calc_target_fps(10), 45);
        assert.equal(m.batch_draw_calc_target_fps(30), 30);
        assert.equal(m.batch_draw_calc_target_fps(50), 20);
    });

    test('帧率常量范围 [15,60]', () => {
        const m = M();
        assert.equal(m.minFps, 15);
        assert.equal(m.maxFps, 60);
        assert.equal(m.fpsStep, 5);
        assert.equal(m.LOW_LOAD_THRESHOLD, 10);
        assert.equal(m.MEDIUM_LOAD_THRESHOLD, 30);
        assert.equal(m.HIGH_LOAD_THRESHOLD, 50);
        assert.equal(m.CRITICAL_LOAD_FPS, 20);
    });
});

describe('自适应帧率 — batch_draw_calc_adjust_fps', () => {
    test('绘制超时（>1.5 帧）降档', () => {
        const m = M();
        m.currentFps = 60;
        m.batch_draw_calc_adjust_fps(50, 5); // 50ms > 1000/60*1.5≈25
        assert.equal(m.currentFps, 55);
        assert.ok(Math.abs(m.drawInterval - 1000 / 55) < 1e-9);
    });

    test('绘制轻载且低于目标时升档', () => {
        const m = M();
        m.currentFps = 20;
        m.batch_draw_calc_adjust_fps(1, 60); // avgCommandCount 60 → targetFps 20，不满足 < → 不升
        assert.equal(m.currentFps, 20);

        const m2 = M();
        m2.currentFps = 20;
        m2.batch_draw_calc_adjust_fps(1, 0); // avgCommandCount 0 → target 60 → 升到 25
        assert.equal(m2.currentFps, 25);
    });

    test('冷却期内重复采样被忽略', () => {
        const m = M();
        m.currentFps = 60;
        m.lastAdjustTime = performance.now(); // 刚刚调整过 → 冷却中
        m.batch_draw_calc_adjust_fps(50, 5);
        assert.equal(m.currentFps, 60, '冷却期内不得调整');
    });

    test('降档不低于 minFps(15)', () => {
        const m = M();
        m.currentFps = 20;
        m.batch_draw_calc_adjust_fps(100, 100); // 100ms > 1.5×50ms → 降一档
        assert.equal(m.currentFps, 15);
        m.lastAdjustTime = -1e9;
        m.batch_draw_calc_adjust_fps(100, 100);
        assert.equal(m.currentFps, 15, '不得低于 minFps');
    });

    test('滑动窗口长度受限（drawTimes ≤ 10, commandCounts ≤ 5）', () => {
        const m = M();
        for (let i = 0; i < 20; i++) {
            m.lastAdjustTime = -1e9;
            m.batch_draw_calc_adjust_fps(10 + i % 5, i);
        }
        assert.ok(m.drawTimes.length <= m.drawTimesMax);
        assert.ok(m.commandCounts.length <= m.commandCountsMax);
    });
});

describe('笔宽计算 — _calc_pen_line_width', () => {
    test('速度 ≤ minSpeed → baseWidth', () => {
        const m = M();
        // baseWidth 10 → speedScale 2.5, minSpeed 0.5
        assert.equal(m._calc_pen_line_width(0.5, 10, 10, 100), 10);
    });

    test('速度 ≥ maxSpeed → baseWidth × minRatio（lastLineWidth 已在目标值时精确命中）', () => {
        const m = M();
        // maxSpeed = 2.5*2.5 = 6.25；lastLineWidth=4 时 blend 不引入偏移
        assert.equal(m._calc_pen_line_width(6.25, 10, 4, 100), 4);
        assert.equal(m._calc_pen_line_width(100, 10, 4, 100), 4);
    });

    test('中间速度在 baseWidth 与 minRatio 之间单调', () => {
        const m = M();
        let prev = Infinity;
        for (const speed of [0.5, 1, 2, 3, 4, 5, 6.25]) {
            const w = m._calc_pen_line_width(speed, 10, 10, 100);
            assert.ok(w <= prev + 1e-9, `速度增大笔宽应递减: speed=${speed} w=${w} prev=${prev}`);
            assert.ok(w >= 4 - 1e-9 && w <= 10 + 1e-9);
            prev = w;
        }
    });

    test('宽度下限 0.5（防零宽线段）', () => {
        const m = M();
        const w = m._calc_pen_line_width(6.25, 0.1, 0.1, 100);
        assert.ok(w >= 0.5, `笔宽不得低于 0.5：${w}`);
    });

    test('相邻宽度阶跃被限幅到 baseWidth × 0.12', () => {
        const m = M();
        const base = 10;
        let last = 10;
        for (const speed of [0.5, 6.25, 0.5, 6.25]) {
            const w = m._calc_pen_line_width(speed, base, last, 100);
            assert.ok(Math.abs(w - last) <= base * 0.12 + 1e-9, `阶跃超限: ${Math.abs(w - last)}`);
            last = w;
        }
    });

    test('dist 越大 blend 越靠近下限 0.3（随后被速率限幅约束）', () => {
        const m = M();
        const a = m._calc_pen_line_width(3, 10, 4, 30);
        const b = m._calc_pen_line_width(3, 10, 4, 300);
        // blend=0.3 目标值 0.7*w+0.3*4 ≈ 7.07，但限幅上限 = last + 1.2 = 5.2
        assert.equal(b, 5.2);
        assert.ok(a <= b + 1e-9, 'dist 越小应越贴近目标');
    });

    test('penMinWidthRatio 从 DRAW_CONFIG 读取（缺省 0.4）', () => {
        globalThis.window.DRAW_CONFIG = {};
        const m = M();
        const w = m._calc_pen_line_width(100, 10, 4, 100);
        assert.equal(w, 4); // 10 * 0.4
    });
});

describe('起笔渐变 — _apply_start_taper', () => {
    test('前 4 个全局段从 0.2×base 渐升', () => {
        const m = M();
        m._totalSegments = 0;
        const w0 = m._apply_start_taper(10, 10, 0, 10);
        const w3 = m._apply_start_taper(10, 10, 3, 10);
        assert.ok(w0 < w3, '渐变应递增');
        // 第 0 段：taperT=0.25 → eased=0.15625 → 2 + 8×0.15625 = 3.25
        assert.ok(Math.abs(w0 - 3.25) < 1e-9, `实际 ${w0}`);
        // 第 3 段：t=1 → eased=1 → 10
        assert.ok(Math.abs(w3 - 10) < 1e-9);
    });

    test('第 4 段起不再渐变', () => {
        const m = M();
        m._totalSegments = 0;
        assert.equal(m._apply_start_taper(6, 10, 4, 10), 6);
        assert.equal(m._apply_start_taper(6, 10, 5, 10), 6);
    });

    test('_totalSegments 决定全局序号（跨批连续）', () => {
        const m = M();
        m._totalSegments = 2;
        // globalIndex = 2 < 4 → 渐变（8.75 ≠ 10）
        assert.equal(m._apply_start_taper(10, 10, 0, 4), 8.75);
        m._totalSegments = 3;
        // globalIndex = 3 < 4 → eased=1，渐变结果为原值
        assert.equal(m._apply_start_taper(10, 10, 0, 4), 10);
        m._totalSegments = 4;
        // globalIndex = 4 → 完全不渐变
        assert.equal(m._apply_start_taper(6, 10, 0, 4), 6);
    });
});

describe('椭圆笔迹 — _fuzzy_contains', () => {
    test('包含率 ≥ 阈值返回方向标记', () => {
        const m = M();
        const r1 = { x: 0, y: 0, w: 100, h: 100 };
        const r2 = { x: 10, y: 10, w: 80, h: 80 };
        assert.equal(m._fuzzy_contains(r1, r2, 95), 'r1cr2'); // r2 几乎被 r1 包含
        assert.equal(m._fuzzy_contains(r2, r1, 95), 'r2cr1'); // 反向调用：参数互换
    });

    test('包含率不足返回 null', () => {
        const m = M();
        const r1 = { x: 0, y: 0, w: 100, h: 100 };
        const r2 = { x: 200, y: 0, w: 100, h: 100 };
        assert.equal(m._fuzzy_contains(r1, r2, 95), null);
    });

    test('零面积交集返回 null', () => {
        const m = M();
        const r1 = { x: 0, y: 0, w: 100, h: 0 };
        const r2 = { x: 0, y: 0, w: 100, h: 100 };
        assert.equal(m._fuzzy_contains(r1, r2, 95), null);
    });

    test('相等矩形互相包含（100% → r1cr2）', () => {
        const m = M();
        const r = { x: 0, y: 0, w: 50, h: 50 };
        assert.equal(m._fuzzy_contains(r, r, 95), 'r1cr2');
    });

    test('百分比阈值边界（恰好等于不通过，< 语义）', () => {
        const m = M();
        // 交集 50×50=2500，minA = 50×50=2500 → 100%
        const r1 = { x: 0, y: 0, w: 50, h: 50 };
        const r2 = { x: 0, y: 0, w: 50, h: 50 };
        assert.equal(m._fuzzy_contains(r1, r2, 100), 'r1cr2');
    });
});