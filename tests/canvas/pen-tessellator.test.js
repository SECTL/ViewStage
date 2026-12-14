/**
 * canvas/pen_tessellator.js — 钢笔笔锋曲面细分单元测试
 *
 * pen_tessellator.js 无 ESM export，仅挂载 window.penTessellator：
 * 通过副作用 import 后从 window 读取单例。
 */
import { test, describe, beforeEach } from 'node:test';
import assert from 'node:assert/strict';
import { createRecordingCtx } from '../helpers/env.js';
import '../helpers/browser-prelude.js'; // 必须早于 pen_tessellator 安装 window
import '../../src/modules/canvas/pen_tessellator.js';

const tess = () => globalThis.window.penTessellator;

beforeEach(() => {
    globalThis.window.DRAW_CONFIG = { penMinWidthRatio: 0.4 };
});

/** 构造笔画点序列（from/to 段） */
function makeStroke(points, extra = {}) {
    return { type: 'draw', color: '#3498db', points, lineWidth: 10, ...extra };
}

const HORIZONTAL = (n, step = 10) => Array.from({ length: n }, (_, i) => ({
    fromX: i * step, fromY: 0, toX: (i + 1) * step, toY: 0,
}));

describe('tessellator_build_stroke_from_stroke_data — 输入校验', () => {
    test('空 strokes / null / 无 points 返回 null', () => {
        assert.equal(tess().tessellator_build_stroke_from_stroke_data(null), null);
        assert.equal(tess().tessellator_build_stroke_from_stroke_data(undefined), null);
        assert.equal(tess().tessellator_build_stroke_from_stroke_data({ lineWidth: 5 }), null);
        assert.equal(tess().tessellator_build_stroke_from_stroke_data({ points: [] }), null);
    });

    test('单点笔画也可构建（raw 2 节点 1 段）', () => {
        const out = tess().tessellator_build_stroke_from_stroke_data(
            makeStroke([{ fromX: 5, fromY: 5, toX: 5, toY: 5 }])
        );
        assert.ok(out);
        assert.equal(out.segments.length, 1);
        assert.deepEqual(
            [out.segments[0].x1, out.segments[0].y1, out.segments[0].x2, out.segments[0].y2],
            [5, 5, 5, 5]
        );
    });

    test('默认 color #3498db，默认 lineWidth 5', () => {
        const out = tess().tessellator_build_stroke_from_stroke_data({ points: HORIZONTAL(2) });
        assert.equal(out.color, '#3498db');
        const w = out.segments[0].line_width;
        assert.ok(w <= 5 + 1e-9);
    });

    test('自定义 color 透传', () => {
        const out = tess().tessellator_build_stroke_from_stroke_data(makeStroke(HORIZONTAL(2), { color: '#ff0000' }));
        assert.equal(out.color, '#ff0000');
    });

    test('返回 segments + color 结构', () => {
        const out = tess().tessellator_build_stroke_from_stroke_data(makeStroke(HORIZONTAL(4)));
        assert.deepEqual(Object.keys(out).sort(), ['color', 'segments']);
        for (const s of out.segments) {
            assert.deepEqual(Object.keys(s).sort(), ['line_width', 'x1', 'x2', 'y1', 'y2']);
        }
    });
});

describe('_tessellator_build_segments — 段数与坐标', () => {
    test('N 个点序列产生 N 段（N+1 节点）', () => {
        const segs = tess()._tessellator_build_segments(HORIZONTAL(5), 10, false, null);
        assert.equal(segs.length, 5);
        // raw: [p0.from, p0.to, ..., p4.to]
        assert.deepEqual([segs[0].x1, segs[0].x2], [0, 10]);
        assert.deepEqual([segs[4].x1, segs[4].x2], [40, 50]);
    });

    test('首段从 from 开始，后续段首尾相接', () => {
        const pts = HORIZONTAL(3, 7);
        const segs = tess()._tessellator_build_segments(pts, 8, false, null);
        assert.equal(segs[0].x1, pts[0].fromX);
        for (let i = 1; i < segs.length; i++) {
            assert.equal(segs[i].x1, segs[i - 1].x2, '段首须与上一段尾相接');
        }
        assert.equal(segs.at(-1).x2, pts.at(-1).toX);
    });

    test('points.length < 1 返回 null', () => {
        assert.equal(tess()._tessellator_build_segments([], 10, false, null), null);
    });

    test('对角线坐标完整保留', () => {
        const pts = [{ fromX: 0, fromY: 0, toX: 3, toY: 4 }, { fromX: 3, fromY: 4, toX: 6, toY: 8 }];
        const segs = tess()._tessellator_build_segments(pts, 10, false, null);
        assert.equal(segs.length, 2);
        assert.deepEqual([segs[1].x1, segs[1].y1, segs[1].x2, segs[1].y2], [3, 4, 6, 8]);
    });
});

describe('storedWidths 模式', () => {
    test('长度匹配时逐段采用存储宽度（跳过速度重算）', () => {
        const stored = [7, 3, 9, 2];
        const segs = tess()._tessellator_build_segments(HORIZONTAL(4), 10, false, stored);
        assert.deepEqual(segs.map(s => s.line_width), stored);
    });

    test('长度不匹配时静默回退速度重算（且 storedWidths 真值会连带抑制起笔渐变）', () => {
        const stored = [7, 3];
        const segs = tess()._tessellator_build_segments(HORIZONTAL(4), 10, false, stored);
        assert.notDeepEqual(segs.map(s => s.line_width), stored, '不得直接使用不匹配的存储宽度');
        // 记录现状：taper 判断用 !storedWidths（真值即抑制），因此回退结果与 null 路径
        // 在几何上不同（无渐变）——但宽度重算本身一致
        const fallback2 = tess()._tessellator_build_segments(HORIZONTAL(4), 10, false, [99, 98]);
        assert.deepEqual(segs.map(s => s.line_width), fallback2.map(s => s.line_width),
            '任何不匹配的 storedWidths 都应得到相同的重算结果');
        const noTaperPlain = tess()._tessellator_build_segments(HORIZONTAL(4), 10, true, null);
        assert.deepEqual(segs.map(s => s.line_width), noTaperPlain.map(s => s.line_width),
            '回退路径等价于 noStartTaper 的无存储路径');
    });

    test('storedWidths 存在时不再叠加起笔渐变', () => {
        const stored = [10, 8, 6, 4];
        const segs = tess()._tessellator_build_segments(HORIZONTAL(4), 10, false, stored);
        assert.deepEqual(segs.map(s => s.line_width), stored, '首段不应被渐变压低');
    });

    test('storedWidths 为空数组（length 0）不匹配 → 回退重算', () => {
        const segs = tess()._tessellator_build_segments(HORIZONTAL(3), 10, false, []);
        const fallback2 = tess()._tessellator_build_segments(HORIZONTAL(3), 10, false, [1, 2]);
        assert.deepEqual(segs.map(s => s.line_width), fallback2.map(s => s.line_width));
        // 空数组同样真值 → 抑制渐变
        const noTaperPlain = tess()._tessellator_build_segments(HORIZONTAL(3), 10, true, null);
        assert.deepEqual(segs.map(s => s.line_width), noTaperPlain.map(s => s.line_width));
    });
});

describe('速度重算模式', () => {
    test('笔宽被 minRatio 与 base_width 界定（渐变频段外）', () => {
        // 起笔渐变可低于 minRatio（minStart = 0.2×base），故边界测试关闭渐变
        const segs = tess()._tessellator_build_segments(HORIZONTAL(10, 100), 10, true, null);
        for (const s of segs) {
            assert.ok(s.line_width >= 10 * 0.4 - 1e-9, `宽度不得低于 minRatio：${s.line_width}`);
            assert.ok(s.line_width <= 10 + 1e-9, `宽度不得高于 base_width：${s.line_width}`);
        }
    });

    test('起笔渐变段可低于 minRatio（minStart = 0.2×base）—— 记录现状', () => {
        const segs = tess()._tessellator_build_segments(HORIZONTAL(10, 100), 10, false, null);
        assert.ok(segs[0].line_width < 10 * 0.4, `首段渐变应低于 minRatio：${segs[0].line_width}`);
        assert.ok(segs[0].line_width >= 10 * 0.2 - 1e-9, `但不得低于 0.2×base：${segs[0].line_width}`);
    });

    test('慢速段（dist 极小）趋向 base_width', () => {
        const segs = tess()._tessellator_build_segments(HORIZONTAL(6, 0.01), 10, false, null);
        // 速度极低 → clamped<=0 → line_width=base_width（受 mix/rate-limit 影响）
        assert.ok(segs[5].line_width > 5);
    });

    test('快速段（dist 极大）趋向 base_width × minRatio', () => {
        const segs = tess()._tessellator_build_segments(HORIZONTAL(6, 1000), 10, false, null);
        assert.ok(segs[5].line_width <= 5, `末段应接近 minRatio：${segs[5].line_width}`);
    });

    test('相邻宽度变化不超过 base_width × 0.12（速率限制，渐变关闭）', () => {
        const pts = [
            { fromX: 0, fromY: 0, toX: 1, toY: 0 },
            { fromX: 1, fromY: 0, toX: 500, toY: 0 },
            { fromX: 500, fromY: 0, toX: 501, toY: 0 },
            { fromX: 501, fromY: 0, toX: 502, toY: 0 },
            { fromX: 502, fromY: 0, toX: 503, toY: 0 },
        ];
        const segs = tess()._tessellator_build_segments(pts, 20, true, null);
        for (let i = 1; i < segs.length; i++) {
            const delta = Math.abs(segs[i].line_width - segs[i - 1].line_width);
            assert.ok(delta <= 20 * 0.12 + 1e-9, `第 ${i} 段跳变 ${delta} 超过限幅`);
        }
    });

    test('重复点（dist=0）不产生 NaN', () => {
        const pts = [
            { fromX: 5, fromY: 5, toX: 5, toY: 5 },
            { fromX: 5, fromY: 5, toX: 5, toY: 5 },
            { fromX: 5, fromY: 5, toX: 5, toY: 5 },
        ];
        const segs = tess()._tessellator_build_segments(pts, 10, false, null);
        for (const s of segs) {
            assert.ok(Number.isFinite(s.line_width), `宽度必须有限: ${s.line_width}`);
        }
    });
});

describe('起笔渐变（start taper）', () => {
    test('前 4 段宽度从 0.2×base 渐升到目标', () => {
        const segs = tess()._tessellator_build_segments(HORIZONTAL(8, 50), 10, false, null);
        const first = segs[0].line_width;
        assert.ok(first >= 10 * 0.2 - 1e-9, `首段不得低于 0.2×base：${first}`);
        // 渐变段宽度总体递增（允许速率限制下的非严格单调）
        const taper = segs.slice(0, 4).map(s => s.line_width);
        assert.ok(taper[0] < taper[3] || Math.abs(taper[0] - taper[3]) < 1e-9 || taper[0] <= taper[3] + 1.2);
    });

    test('noStartTaper 抑制渐变（无 storedWidths 时）', () => {
        const withTaper = tess()._tessellator_build_segments(HORIZONTAL(8, 50), 10, false, null);
        const noTaper = tess()._tessellator_build_segments(HORIZONTAL(8, 50), 10, true, null);
        assert.ok(Math.abs(withTaper[0].line_width - noTaper[0].line_width) > 1e-9,
            'noStartTaper 应改变首段宽度');
    });

    test('第 4 段起不再受渐变影响', () => {
        const withTaper = tess()._tessellator_build_segments(HORIZONTAL(8, 50), 10, false, null);
        const noTaper = tess()._tessellator_build_segments(HORIZONTAL(8, 50), 10, true, null);
        // 第 5 段起（index >= 4）两者应一致
        for (let i = 4; i < withTaper.length; i++) {
            assert.ok(Math.abs(withTaper[i].line_width - noTaper[i].line_width) < 1e-9,
                `第 ${i} 段不应受渐变影响`);
        }
    });
});

describe('tessellator_render_stroke', () => {
    test('空输入安全返回（不调用 ctx）', () => {
        const { ctx, calls } = createRecordingCtx();
        tess().tessellator_render_stroke(ctx, null);
        tess().tessellator_render_stroke(ctx, undefined);
        tess().tessellator_render_stroke(ctx, {});
        assert.equal(calls.length, 0);
    });

    test('设置 strokeStyle / 圆头线帽 / source-over', () => {
        const { ctx, calls } = createRecordingCtx();
        tess().tessellator_render_stroke(ctx, {
            segments: [{ x1: 0, y1: 0, x2: 10, y2: 0, line_width: 5 }],
            color: '#abcdef',
        });
        assert.equal(calls[0].name, 'beginPath');
        const strokes = calls.filter(c => c.name === 'stroke');
        assert.equal(strokes[0].state.strokeStyle, '#abcdef');
        assert.equal(strokes[0].state.lineCap, 'round');
        assert.equal(strokes[0].state.lineJoin, 'round');
        assert.equal(strokes[0].state.globalCompositeOperation, 'source-over');
    });

    test('单段渲染：moveTo + 8 次细分 lineTo + 4 步收尾 + stroke', () => {
        const { ctx, calls } = createRecordingCtx();
        tess().tessellator_render_stroke(ctx, {
            segments: [{ x1: 0, y1: 0, x2: 20, y2: 0, line_width: 5 }],
            color: '#000',
        });
        assert.equal(calls.filter(c => c.name === 'moveTo').length, 1);
        assert.equal(calls.filter(c => c.name === 'lineTo').length, 8 + 4, '8 个细分 + 4 步直线收尾');
        assert.equal(calls.filter(c => c.name === 'stroke').length, 1);
        // 收尾末端到达 segment 终点
        const lastLineTo = calls.filter(c => c.name === 'lineTo').at(-1);
        assert.ok(Math.abs(lastLineTo.args[0] - 20) < 1e-9);
    });

    test('多段渲染：二次贝塞尔采样点数量', () => {
        const { ctx, calls } = createRecordingCtx();
        const segments = Array.from({ length: 3 }, (_, i) => ({
            x1: i * 10, y1: 0, x2: (i + 1) * 10, y2: 0, line_width: 5,
        }));
        tess().tessellator_render_stroke(ctx, { segments, color: '#000' });
        // 3 段 × 8 细分 + 末段 4 步直线收尾 = 28 个 lineTo（起点走 moveTo）
        assert.equal(calls.filter(c => c.name === 'lineTo').length, 3 * 8 + 4);
    });

    test('宽度变化超过 0.5 时分组 stroke（多批）', () => {
        const { ctx, calls } = createRecordingCtx();
        const segments = Array.from({ length: 3 }, (_, i) => ({
            x1: i * 10, y1: 0, x2: (i + 1) * 10, y2: 0,
            line_width: i === 0 ? 5 : i === 1 ? 12 : 5,
        }));
        tess().tessellator_render_stroke(ctx, { segments, color: '#000' });
        const strokes = calls.filter(c => c.name === 'stroke');
        assert.ok(strokes.length >= 2, `宽度阶跃应触发多次 stroke，实际 ${strokes.length}`);
        assert.ok(strokes.some(s => s.state.lineWidth === 12));
    });

    test('scaleRatio 缩放所有线宽', () => {
        const { ctx, calls } = createRecordingCtx();
        tess().tessellator_render_stroke(ctx, {
            segments: [{ x1: 0, y1: 0, x2: 10, y2: 0, line_width: 4 }],
            color: '#000',
        }, 2);
        const strokes = calls.filter(c => c.name === 'stroke');
        assert.equal(strokes[0].state.lineWidth, 8, 'scaleRatio=2 时线宽翻倍');
    });

    test('空 segments 数组安全返回', () => {
        const { ctx, calls } = createRecordingCtx();
        tess().tessellator_render_stroke(ctx, { segments: [], color: '#000' });
        assert.equal(calls.length, 0);
    });

    test('nan 坐标不抛异常（记录现状：无防御）', () => {
        const { ctx } = createRecordingCtx();
        assert.doesNotThrow(() => {
            tess().tessellator_render_stroke(ctx, {
                segments: [{ x1: NaN, y1: 0, x2: 10, y2: 0, line_width: 5 }],
                color: '#000',
            });
        });
    });
});