/**
 * canvas/wgpu/wgpu-stroke-geometry.js — WebGPU 批注几何层单元测试
 *
 * 几何层为零依赖纯函数：可在 Node 直接调用；与现有实现的对拍通过
 * browser-prelude + pen_tessellator 副作用 import 完成。
 */
import { test, describe, beforeEach } from 'node:test';
import assert from 'node:assert/strict';
import { createRecordingCtx } from '../../helpers/env.js';
import '../../helpers/browser-prelude.js'; // 必须早于 pen_tessellator 安装 window
import {
    WGPU_GEOMETRY_DEFAULTS,
    build_stroke_geometry,
    compute_line_widths,
    expand_triangle_strip,
    parse_color,
    sample_ribbon_points,
    unpack_rgba8,
    widths_from_nodes,
} from '../../../src/modules/canvas/wgpu/wgpu-stroke-geometry.js';
import '../../../src/modules/canvas/pen_tessellator.js';

const tess = () => globalThis.window.penTessellator;

beforeEach(() => {
    globalThis.window.DRAW_CONFIG = { penMinWidthRatio: 0.4 };
});

/** 水平笔画点序列（from/to 段） */
const HORIZONTAL = (n, step = 10) => Array.from({ length: n }, (_, i) => ({
    fromX: i * step, fromY: 0, toX: (i + 1) * step, toY: 0,
}));

const makeStroke = (points, extra = {}) => ({ type: 'draw', color: '#3498db', points, lineWidth: 10, ...extra });

const MAX_DELTA = (base) => base * 0.12 + 1e-9;

/** 断言 typed array 全有限 */
function assertAllFinite(arr, label) {
    for (let i = 0; i < arr.length; i++) {
        assert.ok(Number.isFinite(arr[i]), `${label}[${i}] 必须有限，实际 ${arr[i]}`);
    }
}

/** 校验顶点 / 索引 buffer 的长度一致性（merged 模式容忍跨笔边界缺少的三角带） */
function assertBufferShape(group, { merged = false } = {}) {
    const n = group.sampleCount;
    assert.equal(group.positions.length, n * 4, 'positions = 采样点 × 2 顶点 × 2 分量');
    assert.equal(group.normals.length, n * 4);
    assert.equal(group.lineWidths.length, n * 2);
    assert.equal(group.sides.length, n * 2);
    assert.equal(group.colors.length, n * 2);
    assert.equal(group.vertexCount, n * 2);
    assert.equal(group.indices.length, group.indexCount);
    assert.equal(group.indexCount % 6, 0, '索引数须为 6 的倍数');
    assert.equal(group.triangleCount, group.indexCount / 3);
    if (!merged) {
        assert.equal(group.indexCount, (n - 1) * 6, '单笔：三角带跨全部采样点');
    } else {
        assert.ok(group.indexCount <= (n - 1) * 6, '合并组：每笔边界少 6 个索引');
    }
    for (let i = 0; i < group.indices.length; i++) {
        assert.ok(group.indices[i] < group.vertexCount, `索引 ${group.indices[i]} 越界`);
    }
}

describe('build_stroke_geometry — 输入校验', () => {
    test('null / undefined / 空数组返回 null', () => {
        assert.equal(build_stroke_geometry(null), null);
        assert.equal(build_stroke_geometry(undefined), null);
        assert.equal(build_stroke_geometry([]), null);
        assert.equal(build_stroke_geometry('strokes'), null);
    });

    test('无有效笔画（null 项 / 空 points）返回 null', () => {
        assert.equal(build_stroke_geometry([null, undefined]), null);
        assert.equal(build_stroke_geometry([{ type: 'draw', points: [] }, { points: null }]), null);
    });

    test('混合无效与有效笔画：仅统计有效笔画', () => {
        const out = build_stroke_geometry([null, makeStroke(HORIZONTAL(3)), { points: [] }]);
        assert.ok(out && out.draw);
        assert.equal(out.total.strokes, 1);
        assert.equal(out.draw.strokeCount, 1);
    });

    test('返回结构与 erase / draw 分组', () => {
        const out = build_stroke_geometry([makeStroke(HORIZONTAL(3))]);
        assert.deepEqual(Object.keys(out).sort(), ['draw', 'erase', 'total']);
        assert.equal(out.erase, null);
        assert.equal(out.draw.erase, false);
    });
});

describe('单笔画几何 — 采样点数量与 buffer 形状', () => {
    // 注：pen-off 的常量 / 逐点宽度路径忠实于 stroke-renderer（止于末段中点，无收尾）
    // → 采样点 = 1 + 8N；pen effect 路径（tessellator）才有末段 4 步收尾 → 8N + 5。

    test('单点笔画：1 + 8 细分 = 9 采样点（常量路径无收尾）', () => {
        const out = build_stroke_geometry([makeStroke([{ fromX: 5, fromY: 5, toX: 5, toY: 5 }])]);
        assert.equal(out.draw.sampleCount, 9);
        assert.equal(out.draw.vertexCount, 18);
        assert.equal(out.draw.indexCount, 48);
        assertBufferShape(out.draw);
    });

    test('两点笔画：2 段 → 1 + 16 = 17 采样点', () => {
        const out = build_stroke_geometry([makeStroke(HORIZONTAL(2))]);
        assert.equal(out.draw.sampleCount, 17);
        assert.equal(out.draw.vertexCount, 34);
        assert.equal(out.draw.triangleCount, 32);
        assertBufferShape(out.draw);
    });

    test('多点笔画：N 段 → 8N+1 采样点', () => {
        for (const n of [1, 3, 7]) {
            const out = build_stroke_geometry([makeStroke(HORIZONTAL(n))]);
            assert.equal(out.draw.sampleCount, 8 * n + 1, `N=${n}`);
            assertBufferShape(out.draw);
        }
    });

    test('多 stroke 合并：顶点数逐笔累加，索引重排后无越界', () => {
        const out = build_stroke_geometry([makeStroke(HORIZONTAL(3)), makeStroke(HORIZONTAL(2, 100))]);
        assert.equal(out.draw.strokeCount, 2);
        assert.equal(out.draw.sampleCount, (8 * 3 + 1) + (8 * 2 + 1));
        // 两笔边界各少 6 个索引 → 24×6 + 16×6 = 240
        assert.equal(out.draw.indexCount, 240);
        assertBufferShape(out.draw, { merged: true });
    });
});

describe('异常输入防御', () => {
    test('重复点（dist=0）：宽度有限、顶点坐标有限', () => {
        const pts = [
            { fromX: 5, fromY: 5, toX: 5, toY: 5 },
            { fromX: 5, fromY: 5, toX: 5, toY: 5 },
            { fromX: 5, fromY: 5, toX: 5, toY: 5 },
        ];
        const out = build_stroke_geometry([makeStroke(pts)]);
        assertAllFinite(out.draw.positions, 'positions');
        assertAllFinite(out.draw.lineWidths, 'lineWidths');
        assertBufferShape(out.draw);
    });

    test('NaN 坐标被替换为最近有限坐标（不进入 GPU buffer）', () => {
        const pts = [
            { fromX: NaN, fromY: 0, toX: 10, toY: 0 },
            { fromX: 10, fromY: 0, toX: NaN, toY: 0 },
            { fromX: 20, fromY: 0, toX: 30, toY: 0 },
        ];
        const out = build_stroke_geometry([makeStroke(pts)]);
        assertAllFinite(out.draw.positions, 'positions');
        assertAllFinite(out.draw.normals, 'normals');
        assertBufferShape(out.draw);
    });

    test('storedWidths 含 NaN：宽度回退为前一个有限值', () => {
        const out = build_stroke_geometry([makeStroke(HORIZONTAL(3), { storedWidths: [NaN, 6, 8] })]);
        const w = out.draw.lineWidths;
        assertAllFinite(w, 'lineWidths');
        // 每采样点两顶点同宽：2i 与 2i+1 相等
        for (let i = 0; i < out.draw.sampleCount; i++) {
            assert.equal(w[i * 2], w[i * 2 + 1]);
        }
    });

    test('法线退化（全重复点）：法线均为单位向量', () => {
        const pts = Array.from({ length: 4 }, () => ({ fromX: 7, fromY: 7, toX: 7, toY: 7 }));
        const out = build_stroke_geometry([makeStroke(pts)]);
        const nrm = out.draw.normals;
        for (let i = 0; i < out.draw.vertexCount; i++) {
            const len = Math.hypot(nrm[i * 2], nrm[i * 2 + 1]);
            assert.ok(Math.abs(len - 1) < 1e-6, `法线必须为单位向量，实际 ${len}`);
        }
        // side 取值恒为 -1/+1
        for (let i = 0; i < out.draw.vertexCount; i++) {
            assert.ok(out.draw.sides[i] === -1 || out.draw.sides[i] === 1);
        }
    });

    test('expand_triangle_strip(<2 采样点) 返回 null', () => {
        assert.equal(expand_triangle_strip([], 0), null);
        assert.equal(expand_triangle_strip([{ x: 1, y: 1, w: 5 }], 0), null);
    });
});

describe('笔宽算法对拍 pen_tessellator（逐字一致）', () => {
    const FIXTURES = [
        { label: '水平密集', pts: HORIZONTAL(8, 10), base: 10 },
        { label: '水平稀疏', pts: HORIZONTAL(6, 100), base: 10 },
        { label: '斜向', pts: [{ fromX: 0, fromY: 0, toX: 3, toY: 4 }, { fromX: 3, fromY: 4, toX: 9, toY: 2 }], base: 12 },
        { label: '混合步长', pts: [{ fromX: 0, fromY: 0, toX: 1, toY: 0 }, { fromX: 1, fromY: 0, toX: 500, toY: 0 }, { fromX: 500, fromY: 0, toX: 501, toY: 0 }], base: 20 },
    ];

    test('速度重算（无 storedWidths / 无 taper 关闭差异）与 tessellator 一致', () => {
        for (const f of FIXTURES) {
            const mine = compute_line_widths(f.pts, f.base, { noStartTaper: true });
            const theirs = tess()._tessellator_build_segments(f.pts, f.base, true, null);
            assert.deepEqual(mine.widths, theirs.map(s => s.line_width), `${f.label} 宽度序列应一致`);
        }
    });

    test('带起笔 taper 的重算与 tessellator 一致', () => {
        for (const f of FIXTURES) {
            const mine = compute_line_widths(f.pts, f.base, {});
            const theirs = tess()._tessellator_build_segments(f.pts, f.base, false, null);
            assert.deepEqual(mine.widths, theirs.map(s => s.line_width), `${f.label}`);
        }
    });

    test('storedWidths 长度匹配：与原实现一致且不叠加 taper', () => {
        const stored = [7, 3, 9, 2];
        const mine = compute_line_widths(HORIZONTAL(4), 10, { storedWidths: stored });
        const theirs = tess()._tessellator_build_segments(HORIZONTAL(4), 10, false, stored);
        assert.deepEqual(mine.widths, theirs.map(s => s.line_width));
        assert.deepEqual(mine.widths, stored);
    });

    test('storedWidths 长度失配：静默回退重算（且真值抑制 taper，记录现状）', () => {
        const mine = compute_line_widths(HORIZONTAL(4), 10, { storedWidths: [7, 3] });
        const theirs = tess()._tessellator_build_segments(HORIZONTAL(4), 10, false, [7, 3]);
        assert.deepEqual(mine.widths, theirs.map(s => s.line_width));
        const noTaperPlain = tess()._tessellator_build_segments(HORIZONTAL(4), 10, true, null);
        assert.deepEqual(mine.widths, noTaperPlain.map(s => s.line_width),
            '失配的 storedWidths 等价于 noStartTaper 无存储路径');
    });

    test('widths_from_nodes 与 compute_line_widths 等价（节点入口）', () => {
        const nodes = [{ x: 0, y: 0 }, { x: 10, y: 0 }, { x: 25, y: 8 }];
        const a = widths_from_nodes(nodes, 10, {});
        const b = compute_line_widths([{ fromX: 0, fromY: 0, toX: 10, toY: 0 }, { fromX: 10, fromY: 0, toX: 25, toY: 8 }], 10, {});
        assert.deepEqual(a.widths, b.widths);
        assert.equal(a.widths.length, 2);
    });
});

describe('笔宽公式边界（speedScale / minRatio / 限幅 / taper）', () => {
    test('speedScale 下限：base=1 → 0.4，maxSpeed=1.0（手算期望值 0.88）', () => {
        // dist=10 → speed=1.25 ≥ maxSpeed=1.0 → w=0.4；blend=0.3 → 0.4×0.7+1×0.3=0.58；
        // maxDelta=0.12 → 钳到 0.88
        const r = widths_from_nodes([{ x: 0, y: 0 }, { x: 10, y: 0 }], 1, { noStartTaper: true });
        assert.ok(Math.abs(r.widths[0] - 0.88) < 1e-9, `实际 ${r.widths[0]}`);
    });

    test('speedScale 上限：base=40 → 2.5，maxSpeed=6.25（手算期望值 ≈39.888156）', () => {
        // speed=1.25 → clamped≈0.130435 → eased≈0.046602 → w≈39.254374；
        // blend=0.85（dist/(base×3)=10/120）→ ≈39.888156；maxDelta=4.8 不触发
        const r = widths_from_nodes([{ x: 0, y: 0 }, { x: 10, y: 0 }], 40, { noStartTaper: true });
        assert.ok(Math.abs(r.widths[0] - 39.888156) < 1e-4, `实际 ${r.widths[0]}`);
    });

    test('快速段趋向 base × minRatio，慢速段趋向 base', () => {
        const fast = compute_line_widths(HORIZONTAL(6, 1000), 10, { noStartTaper: true });
        // 限幅收敛下界略高于 minRatio（与 pen-tessellator 测试同口径：<=5）
        assert.ok(fast.widths.at(-1) <= 5, `快速末段应接近 minRatio，实际 ${fast.widths.at(-1)}`);
        const slow = compute_line_widths(HORIZONTAL(6, 0.01), 10, { noStartTaper: true });
        assert.ok(slow.widths.at(-1) > 5, `慢速末段应接近 base，实际 ${slow.widths.at(-1)}`);
    });

    test('相邻宽度变化不超过 base × 0.12（速率限制）', () => {
        const pts = [
            { fromX: 0, fromY: 0, toX: 1, toY: 0 },
            { fromX: 1, fromY: 0, toX: 500, toY: 0 },
            { fromX: 500, fromY: 0, toX: 501, toY: 0 },
            { fromX: 501, fromY: 0, toX: 502, toY: 0 },
            { fromX: 502, fromY: 0, toX: 503, toY: 0 },
        ];
        const r = widths_from_nodes([{ x: 0, y: 0 }, { x: 1, y: 0 }, { x: 500, y: 0 }, { x: 501, y: 0 }, { x: 502, y: 0 }, { x: 503, y: 0 }], 20, { noStartTaper: true });
        for (let i = 1; i < r.widths.length; i++) {
            assert.ok(Math.abs(r.widths[i] - r.widths[i - 1]) <= MAX_DELTA(20), `第 ${i} 段跳变超限`);
        }
    });

    test('起笔 taper：前 4 段首段低于 minRatio 但不低于 0.2×base', () => {
        const r = compute_line_widths(HORIZONTAL(8, 100), 10, {});
        assert.ok(r.widths[0] < 10 * 0.4 - 1e-9);
        assert.ok(r.widths[0] >= 10 * 0.2 - 1e-9);
    });

    test('noStartTaper 抑制 taper：第 0 段不同、第 4 段起一致', () => {
        const withTaper = compute_line_widths(HORIZONTAL(8, 50), 10, {});
        const noTaper = compute_line_widths(HORIZONTAL(8, 50), 10, { noStartTaper: true });
        assert.ok(Math.abs(withTaper.widths[0] - noTaper.widths[0]) > 1e-9);
        for (let i = 4; i < withTaper.widths.length; i++) {
            assert.ok(Math.abs(withTaper.widths[i] - noTaper.widths[i]) < 1e-9, `第 ${i} 段`);
        }
    });

    test('penMinWidthRatio 配置透传（默认 0.4，可覆盖）', () => {
        assert.equal(WGPU_GEOMETRY_DEFAULTS.penMinWidthRatio, 0.4);
        const a = compute_line_widths(HORIZONTAL(6, 1000), 10, { noStartTaper: true, penMinWidthRatio: 0.4 });
        const b = compute_line_widths(HORIZONTAL(6, 1000), 10, { noStartTaper: true, penMinWidthRatio: 0.2 });
        assert.notDeepEqual(a.widths, b.widths);
        assert.ok(b.widths.at(-1) < a.widths.at(-1), 'minRatio 越小末段越窄');
        assert.ok(b.widths.at(-1) <= 3, `0.2 档末段应更低，实际 ${b.widths.at(-1)}`);
    });

    test('非法输入（null points / 空 points）返回 null', () => {
        assert.equal(compute_line_widths(null, 10), null);
        assert.equal(compute_line_widths([], 10), null);
        assert.equal(widths_from_nodes([{ x: 0, y: 0 }], 10), null);
    });
});

describe('采样点序列 — 与 tessellator_render_stroke 对拍', () => {
    test('等宽 fixture：sample_ribbon_points 与 tessellator 渲染的 moveTo/lineTo 逐点一致', () => {
        // 恒定宽度（段间 Δw=0）→ tessellator 单批 stroke，可从记录恢复全部采样点
        const pts = HORIZONTAL(5, 10);
        const nodes = [{ x: pts[0].fromX, y: pts[0].fromY }];
        for (const p of pts) nodes.push({ x: p.toX, y: p.toY });
        const widths = new Array(5).fill(5);
        const mine = sample_ribbon_points(nodes, widths, { tail: true });

        const { ctx, calls } = createRecordingCtx();
        tess().tessellator_render_stroke(ctx, {
            segments: [
                { x1: 0, y1: 0, x2: 10, y2: 0, line_width: 5 },
                { x1: 10, y1: 0, x2: 20, y2: 0, line_width: 5 },
                { x1: 20, y1: 0, x2: 30, y2: 0, line_width: 5 },
                { x1: 30, y1: 0, x2: 40, y2: 0, line_width: 5 },
                { x1: 40, y1: 0, x2: 50, y2: 0, line_width: 5 },
            ],
            color: '#000',
        });
        const path = calls.filter(c => c.name === 'moveTo' || c.name === 'lineTo');
        assert.equal(path.length, mine.length, '采样点数量应一致');
        for (let i = 0; i < mine.length; i++) {
            const c = path[i];
            assert.ok(Math.abs(c.args[0] - mine[i].x) < 1e-9, `第 ${i} 点 x：${c.args[0]} vs ${mine[i].x}`);
            assert.ok(Math.abs(c.args[1] - mine[i].y) < 1e-9, `第 ${i} 点 y`);
            assert.ok(Math.abs(c.state.lineWidth - mine[i].w) < 1e-9, `第 ${i} 点宽度`);
        }
    });

    test('末段收尾到达线段终点（tail=true）', () => {
        const nodes = [{ x: 0, y: 0 }, { x: 20, y: 6 }];
        const pts = sample_ribbon_points(nodes, [5], { tail: true });
        const last = pts.at(-1);
        assert.ok(Math.abs(last.x - 20) < 1e-9 && Math.abs(last.y - 6) < 1e-9);
    });

    test('tail=false 无收尾：1 段 → 9 个采样点', () => {
        const nodes = [{ x: 0, y: 0 }, { x: 10, y: 0 }];
        const pts = sample_ribbon_points(nodes, [5], { tail: false });
        assert.equal(pts.length, 9);
        assert.equal(pts[0].x, 0);
        assert.ok(Math.abs(pts.at(-1).x - 5) < 1e-9, '末点为本段中点');
    });

    test('scaleRatio 缩放所有采样宽度', () => {
        const nodes = [{ x: 0, y: 0 }, { x: 10, y: 0 }, { x: 20, y: 0 }];
        const pts = sample_ribbon_points(nodes, [4, 6], { scaleRatio: 2, tail: false });
        for (const p of pts) assert.ok(p.w >= 8 && p.w <= 12, `宽度应在 8..12，实际 ${p.w}`);
        assert.ok(Math.abs(pts[0].w - 8) < 1e-9);
    });

    test('宽度沿曲线线性插值（消除段间阶跃）', () => {
        const nodes = [{ x: 0, y: 0 }, { x: 10, y: 0 }, { x: 20, y: 0 }];
        const pts = sample_ribbon_points(nodes, [4, 6], { tail: false });
        // 第 0 点为段 0 起点宽度 4；第 2 段第 1 个细分应已向 6 过渡
        assert.ok(Math.abs(pts[0].w - 4) < 1e-9);
        assert.ok(pts[pts.length - 1].w > 5.9);
    });

    test('非法输入（空 widths / null nodes）返回空数组', () => {
        assert.deepEqual(sample_ribbon_points([{ x: 0, y: 0 }, { x: 1, y: 0 }], []), []);
        assert.deepEqual(sample_ribbon_points(null, [1]), []);
        assert.deepEqual(sample_ribbon_points([{ x: 0, y: 0 }], [1]), []);
    });
});

describe('擦除分组', () => {
    const eraseStroke = (extra = {}) => ({
        type: 'erase',
        color: '#000000',
        eraserSize: 30,
        points: HORIZONTAL(3),
        ...extra,
    });

    test('擦除 stroke 单独成组并标注 erase / eraserSize', () => {
        const out = build_stroke_geometry([eraseStroke()]);
        assert.equal(out.draw, null);
        assert.equal(out.erase.erase, true);
        assert.equal(out.erase.eraserSize, 30);
        assert.deepEqual(out.erase.eraserSizes, [30]);
        assertBufferShape(out.erase);
    });

    test('擦除无 storedWidths：线宽恒为 eraserSize', () => {
        const out = build_stroke_geometry([eraseStroke()]);
        for (let i = 0; i < out.erase.vertexCount; i++) {
            assert.equal(out.erase.lineWidths[i], 30);
        }
        // 颜色对 destination-out 无意义：固定不透写黑
        assert.equal(out.erase.colors[0], 0xff000000 >>> 0);
    });

    test('擦除 storedWidths 逐点宽度（renderEraseStroke 语义）', () => {
        const out = build_stroke_geometry([eraseStroke({ storedWidths: [10, 40, 20] })]);
        const w = out.erase.lineWidths;
        // 每采样点两顶点同宽；宽度集合覆盖 10/40/20
        const uniq = new Set();
        for (let i = 0; i < out.erase.vertexCount; i += 2) {
            assert.equal(w[i], w[i + 1]);
            uniq.add(Math.round(w[i]));
        }
        assert.ok(uniq.has(10) && uniq.has(40) && uniq.has(20), `应包含三段宽度：${[...uniq]}`);
    });

    test('擦除 base width 回退链：eraserSizeRaw / scale', () => {
        const out = build_stroke_geometry([eraseStroke({ eraserSize: undefined, eraserSizeRaw: 100, scale: 2 })]);
        assert.equal(out.erase.eraserSize, 50);
    });

    test('擦缺省（无 eraserSize/Raw）回退 options.eraserSize（默认 20）', () => {
        const out = build_stroke_geometry([{ type: 'erase', points: HORIZONTAL(2) }]);
        assert.equal(out.erase.eraserSize, 20);
        const out2 = build_stroke_geometry([{ type: 'erase', points: HORIZONTAL(2) }], { eraserSize: 64 });
        assert.equal(out2.erase.eraserSize, 64);
    });

    test('draw + erase 混合：两组并存，total 汇总', () => {
        const out = build_stroke_geometry([makeStroke(HORIZONTAL(3)), eraseStroke(), makeStroke(HORIZONTAL(2, 40))]);
        assert.ok(out.draw && out.erase);
        assert.equal(out.draw.strokeCount, 2);
        assert.equal(out.erase.strokeCount, 1);
        assert.equal(out.total.strokes, 3);
        assert.equal(out.total.vertices, out.draw.vertexCount + out.erase.vertexCount);
        assertBufferShape(out.erase);
    });

    test('交错 draw/erase：按组分组合并（已知限制：不保留原始顺序）', () => {
        const out = build_stroke_geometry([eraseStroke(), makeStroke(HORIZONTAL(2)), eraseStroke()]);
        assert.equal(out.erase.strokeCount, 2);
        assert.equal(out.draw.strokeCount, 1);
        assert.deepEqual(out.erase.eraserSizes, [30, 30]);
    });
});

describe('stroke-renderer 分支路径（pen effect / variable widths / 常量宽度）', () => {
    test('默认（pen off、无 stored）：常量宽度路径，所有段宽 = lineWidth', () => {
        const out = build_stroke_geometry([makeStroke(HORIZONTAL(4), { lineWidth: 12 })]);
        for (let i = 0; i < out.draw.vertexCount; i++) {
            assert.equal(out.draw.lineWidths[i], 12);
        }
        // 常量路径无收尾：1 + 8×N
        assert.equal(out.draw.sampleCount, 1 + 8 * 4);
    });

    test('默认 lineWidth 缺失回退 options.penWidth（默认 5）', () => {
        const out = build_stroke_geometry([{ type: 'draw', color: '#fff', points: HORIZONTAL(2), lineWidth: 0 }]);
        for (let i = 0; i < out.draw.vertexCount; i++) assert.equal(out.draw.lineWidths[i], 5);
    });

    test('variableWidths 逐点宽度 + undefined 回退 base', () => {
        const stroke = makeStroke(HORIZONTAL(4), {
            lineWidth: 10,
            storedWidths: undefined,
            variableWidths: [undefined, 8, undefined, 4],
        });
        const out = build_stroke_geometry([stroke]);
        const uniq = new Set();
        for (let i = 0; i < out.draw.vertexCount; i += 2) uniq.add(out.draw.lineWidths[i]);
        assert.ok(uniq.has(8) && uniq.has(4) && uniq.has(10), `宽度集合：${[...uniq]}`);
    });

    test('storedWidths 逐点宽度（变量宽度路径，无收尾）', () => {
        const out = build_stroke_geometry([makeStroke(HORIZONTAL(3), { storedWidths: [6, 12, 3] })]);
        assert.equal(out.draw.sampleCount, 1 + 8 * 3);
        const uniq = new Set();
        for (let i = 0; i < out.draw.vertexCount; i += 2) uniq.add(out.draw.lineWidths[i]);
        // 段起点/末点处取到精确的逐点宽度，其余为线性过渡值
        assert.ok(uniq.has(6) && uniq.has(12) && uniq.has(3), `宽度集合：${[...uniq]}`);
        assert.ok(uniq.size > 3, '应存在线性过渡宽度');
    });

    test('penEffectMode=full + storedWidths 长度匹配：宽度=stored（无 taper 叠加，带收尾）', () => {
        const out = build_stroke_geometry([makeStroke(HORIZONTAL(4), { storedWidths: [9, 9, 9, 9] })], { penEffectMode: 'full' });
        assert.equal(out.draw.sampleCount, 8 * 4 + 5, 'tessellator 路径带收尾');
        for (let i = 0; i < out.draw.vertexCount; i++) assert.equal(out.draw.lineWidths[i], 9);
    });

    test('penEffectMode=full + 无 stored：速度重算 + 起笔 taper（与 tessellator 一致）', () => {
        const pts = HORIZONTAL(8, 50);
        const out = build_stroke_geometry([makeStroke(pts, { lineWidth: 10 })], { penEffectMode: 'full' });
        const theirs = tess().tessellator_build_stroke_from_stroke_data({ points: pts, lineWidth: 10, color: '#3498db' }, {});
        // 采样第 0 点宽度 = 首段宽度（含 taper）；buffer 为 Float32，容差 1e-5
        assert.ok(Math.abs(out.draw.lineWidths[0] - theirs.segments[0].line_width) < 1e-5);
        // 末采样点为末段收尾（w = 末段宽度，taper 不影响 index>=4）
        // buffer 为 Float32，与 Float64 参考值比较用 1e-5 容差
        const lastSample = out.draw.sampleCount - 1;
        assert.ok(Math.abs(out.draw.lineWidths[2 * lastSample] - theirs.segments[7].line_width) < 1e-5,
            `${out.draw.lineWidths[2 * lastSample]} vs ${theirs.segments[7].line_width}`);
    });

    test('penEffectMode=full + noStartTaper：抑制 taper', () => {
        const pts = HORIZONTAL(8, 50);
        const out = build_stroke_geometry([makeStroke(pts, { lineWidth: 10, noStartTaper: true })], { penEffectMode: 'full' });
        const theirs = tess().tessellator_build_stroke_from_stroke_data({ points: pts, lineWidth: 10, color: '#3498db' }, { noStartTaper: true });
        assert.ok(Math.abs(out.draw.lineWidths[0] - theirs.segments[0].line_width) < 1e-5);
    });

    test('penEffectMode=limited：常量宽度（RealPenManager limited 分支）', () => {
        const out = build_stroke_geometry([makeStroke(HORIZONTAL(5), { lineWidth: 14 })], { penEffectMode: 'limited' });
        for (let i = 0; i < out.draw.vertexCount; i++) assert.equal(out.draw.lineWidths[i], 14);
        assert.equal(out.draw.sampleCount, 8 * 5 + 5);
    });

    test('penEffectMode=full：抖动点（dist²<1）被过滤（RealPenManager 过滤）', () => {
        const pts = [
            { fromX: 0, fromY: 0, toX: 0.4, toY: 0.3 },   // dist=0.5 <1
            { fromX: 0.4, fromY: 0.3, toX: 0.8, toY: 0.6 }, // dist=0.5 <1
            { fromX: 0.8, fromY: 0.6, toX: 60, toY: 0 },    // dist=59.2 ≥1
        ];
        const out = build_stroke_geometry([makeStroke(pts, { lineWidth: 10 })], { penEffectMode: 'full' });
        // raw 4 节点过滤后剩 3 节点（首点 + (0.8,0.6) + (60,0)）→ 2 段 → 21 采样点
        assert.equal(out.draw.sampleCount, 8 * 2 + 5);
    });

    test('penEffectMode=full 过滤后不足 2 节点：回落常量宽度分支', () => {
        const pts = [
            { fromX: 0, fromY: 0, toX: 0.1, toY: 0 },
            { fromX: 0.1, fromY: 0, toX: 0.2, toY: 0 },
        ];
        const out = build_stroke_geometry([makeStroke(pts, { lineWidth: 10 })], { penEffectMode: 'full' });
        assert.equal(out.draw.sampleCount, 1 + 8 * 2, '回落普通分支（无收尾）');
        for (let i = 0; i < out.draw.vertexCount; i++) assert.equal(out.draw.lineWidths[i], 10);
    });

    test('擦除 stroke 不受 penEffectMode 影响（恒走逐点宽度路径）', () => {
        const out = build_stroke_geometry([{ type: 'erase', eraserSize: 30, points: HORIZONTAL(4) }], { penEffectMode: 'full' });
        assert.equal(out.draw, null);
        assert.equal(out.erase.sampleCount, 1 + 8 * 4, '无收尾');
        for (let i = 0; i < out.erase.vertexCount; i++) assert.equal(out.erase.lineWidths[i], 30);
    });
});

describe('颜色打包', () => {
    /** 与实现同约定：R 在最低字节（WGSL unpack4x8unorm 的 .x = R） */
    const rgba8 = (r, g, b, a = 255) => ((r | (g << 8) | (b << 16) | (a << 24)) >>> 0);

    test('parse_color 六位 / 三位 / 八位 hex', () => {
        assert.equal(parse_color('#3498db'), rgba8(0x34, 0x98, 0xdb));
        assert.equal(parse_color('#abc'), rgba8(0xaa, 0xbb, 0xcc));
        assert.equal(parse_color('#aabbcc80'), rgba8(0xaa, 0xbb, 0xcc, 0x80));
        assert.equal(parse_color('#abcd'), rgba8(0xaa, 0xbb, 0xcc, 0xdd));
        assert.equal(parse_color('#AABBCC'), rgba8(0xaa, 0xbb, 0xcc), '大小写不敏感');
    });

    test('parse_color rgb / rgba / 百分比 / transparent / 名称', () => {
        assert.equal(parse_color('rgb(1,2,3)'), rgba8(1, 2, 3));
        assert.equal(parse_color('rgba(1,2,3,0.5)'), rgba8(1, 2, 3, 0x80));
        assert.equal(parse_color('rgb(255,255,255)'), 0xffffffff);
        assert.equal(parse_color('transparent'), 0x00000000);
        assert.equal(parse_color('white'), 0xffffffff);
        assert.equal(parse_color('rgb(255 0 0 / 50%)'), rgba8(255, 0, 0, 0x80));
    });

    test('parse_color 未知字符串回退 fallback，数字原样透传', () => {
        assert.equal(parse_color('not-a-color'), rgba8(0, 0, 0));
        assert.equal(parse_color('not-a-color', 0x11223344), 0x11223344);
        assert.equal(parse_color(null), rgba8(0, 0, 0));
        assert.equal(parse_color(undefined), rgba8(0, 0, 0));
        assert.equal(parse_color(0x12345678), 0x12345678);
    });

    test('unpack_rgba8 与 parse_color 往返一致', () => {
        assert.deepEqual(unpack_rgba8(parse_color('#3498db')), [0x34, 0x98, 0xdb, 0xff]);
        assert.deepEqual(unpack_rgba8(parse_color('rgba(1,2,3,0.5)')), [1, 2, 3, 0x80]);
        assert.deepEqual(unpack_rgba8(0x00000000), [0, 0, 0, 0]);
    });

    test('draw 组颜色来自 stroke.color，缺失回退 options.penColor / 默认', () => {
        const a = build_stroke_geometry([makeStroke(HORIZONTAL(2), { color: '#ff0000' })]);
        assert.equal(a.draw.colors[0], rgba8(255, 0, 0));
        const b = build_stroke_geometry([{ type: 'draw', points: HORIZONTAL(2), lineWidth: 5 }]);
        assert.equal(b.draw.colors[0], rgba8(0x34, 0x98, 0xdb));
        const c = build_stroke_geometry([{ type: 'draw', points: HORIZONTAL(2), lineWidth: 5 }], { penColor: '#00ff00' });
        assert.equal(c.draw.colors[0], rgba8(0, 255, 0));
        // 同组同色：所有顶点颜色一致
        for (let i = 0; i < a.draw.vertexCount; i++) assert.equal(a.draw.colors[i], rgba8(255, 0, 0));
    });
});