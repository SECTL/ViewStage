/**
 * canvas/wgpu/wgpu-stroke-geometry.js — WebGPU 批注几何层单元测试
 *
 * 几何层为零依赖纯函数：可在 Node 直接调用；与现有实现的对拍通过
 * browser-prelude + pen_tessellator 副作用 import 完成。
 *
 * R1（性能）：round join 扇形对近平直顶点按「外楔形扇区面积 sweep·r²/2 <
 * JOIN_MIN_GAP_AREA(0.01px²)」跳过（缺口深度 ≤ r·sin(sweep/2) ≪ 1px AA），
 * 见文件末尾「R1 — 近平直顶点跳过 join 扇形」一节。
 *
 * R2（性能，输出逐字节不变）对拍：本文件末尾的「R2 — 几何性能优化等价性」一节
 * 逐位证明 — 帽扇形 sin/cos 查表、边侧 / 索引模式表（set）、颜色 fill、两趟
 * 「计数 + 直接发射进合并 buffer」——与优化前的逐元素实现位模式完全一致。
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

// ==================== 圆头线帽 / 圆角连接（lineCap / lineJoin = 'round'） ====================

/** 顶点世界坐标（模拟顶点着色器展开，dpr = scale = 1） */
function stripWorld(group, vi) {
    const x = group.positions[vi * 2], y = group.positions[vi * 2 + 1];
    const nx = group.normals[vi * 2], ny = group.normals[vi * 2 + 1];
    const half = group.lineWidths[vi] * 0.5 * group.sides[vi];
    return { x: x + nx * half, y: y + ny * half };
}

/** 采样点 s 的法线（positions/normals 每采样点 2 顶点 × 2 分量 = 4 个 float） */
function normalAt(group, s) {
    return { x: group.normals[s * 4], y: group.normals[s * 4 + 1] };
}

/** 采样点 s 的法线角度 */
function normalAngle(group, s) {
    const n = normalAt(group, s);
    return Math.atan2(n.y, n.x);
}

/** typed array 中非有限元素计数 */
function nonFiniteCount(arr) {
    let c = 0;
    for (let i = 0; i < arr.length; i++) if (!Number.isFinite(arr[i])) c++;
    return c;
}

/** 点是否在三角形内（含边，避免相邻三角接缝漏判） */
function pointInTriangle(p, a, b, c) {
    const s = (px, py, ax, ay, bx, by) => (px - bx) * (ay - by) - (ax - bx) * (py - by);
    const d1 = s(p.x, p.y, a.x, a.y, b.x, b.y);
    const d2 = s(p.x, p.y, b.x, b.y, c.x, c.y);
    const d3 = s(p.x, p.y, c.x, c.y, a.x, a.y);
    return !((d1 < 0 || d2 < 0 || d3 < 0) && (d1 > 0 || d2 > 0 || d3 > 0));
}

/** 预计算三角带的世界坐标三角形列表 */
function worldTriangles(group) {
    const tris = [];
    for (let i = 0; i < group.indexCount; i += 3) {
        tris.push([
            stripWorld(group, group.indices[i]),
            stripWorld(group, group.indices[i + 1]),
            stripWorld(group, group.indices[i + 2]),
        ]);
    }
    return tris;
}

/** 几何覆盖判定（不含 AA：与扇形弦近似的欠覆盖区间对应） */
function isCovered(tris, p) {
    return tris.some(t => pointInTriangle(p, t[0], t[1], t[2]));
}

describe('圆头端帽 — 数量公式与几何构造', () => {
    const W = 10, R = W / 2;

    test('帽顶点 / 索引数量公式：仅端帽 → 采样数 = n + 2K', () => {
        const flat = expand_triangle_strip([{ x: 0, y: 0, w: W }, { x: 100, y: 0, w: W }], 0);
        const caps = expand_triangle_strip([{ x: 0, y: 0, w: W }, { x: 100, y: 0, w: W }], 0,
            { lineCap: 'round', lineJoin: 'bevel', capSegments: 4 });
        const K = 4;
        assert.equal(caps.sampleCount, flat.sampleCount + 2 * K, '两端各追加 K 个零长扇形采样');
        assert.equal(caps.vertexCount, caps.sampleCount * 2);
        assert.equal(caps.indexCount, (caps.sampleCount - 1) * 6, 'quad 数 = 采样数 - 1');
        assert.equal(caps.triangleCount, (caps.sampleCount - 1) * 2);
        assert.equal(caps.indexCount % 6, 0);
        for (let i = 0; i < caps.indexCount; i++) {
            assert.ok(caps.indices[i] < caps.vertexCount, `索引 ${i} 越界`);
        }
        assert.equal(caps.lineCap, 'round');
        assert.equal(caps.lineJoin, 'bevel');
    });

    test('build_stroke_geometry：常量路径 8N+1+2K；tessellator 路径 8N+5+2K', () => {
        const K = 12; // CAP_SEGMENTS 默认
        for (const N of [1, 3]) {
            const out = build_stroke_geometry([makeStroke(HORIZONTAL(N))], { lineCap: 'round' });
            assert.equal(out.draw.sampleCount, 8 * N + 1 + 2 * K, `pen-off N=${N}`);
            assert.equal(out.draw.vertexCount, out.draw.sampleCount * 2);
            assert.equal(out.draw.indexCount, (out.draw.sampleCount - 1) * 6);
            assertBufferShape(out.draw);
        }
        const tess = build_stroke_geometry([makeStroke(HORIZONTAL(4), { storedWidths: [9, 9, 9, 9] })],
            { penEffectMode: 'full', lineCap: 'round' });
        assert.equal(tess.draw.sampleCount, 8 * 4 + 5 + 2 * K, 'tessellator 路径（带收尾）');
    });

    test('帽半径 = 端点 line_width/2（变宽条带用端点宽度）', () => {
        const pts = [{ x: 0, y: 0, w: 6 }, { x: 100, y: 0, w: 30 }];
        const K = 6;
        const g = expand_triangle_strip(pts, 0, { lineCap: 'round', capSegments: K });
        // 起点帽：前 K 个采样，世界顶点距起点 = 3（w0/2）
        for (let s = 0; s < K; s++) {
            for (let v = 0; v < 2; v++) {
                const w = stripWorld(g, s * 2 + v);
                assert.ok(Math.abs(Math.hypot(w.x, w.y) - 3) < 1e-6, `起点帽顶点距起点应为 3，实际 ${Math.hypot(w.x, w.y)}`);
            }
        }
        // 终点帽：后 K 个采样，世界顶点距终点 = 15（wLast/2）
        const first = g.sampleCount - K;
        for (let s = first; s < g.sampleCount; s++) {
            for (let v = 0; v < 2; v++) {
                const w = stripWorld(g, s * 2 + v);
                assert.ok(Math.abs(Math.hypot(w.x - 100, w.y) - 15) < 1e-6, '终点帽顶点距终点应为 15');
            }
        }
        // 帽采样全部落在端点上（零长段）
        for (let s = 0; s < K; s++) {
            assert.equal(g.positions[s * 4], 0);
            assert.equal(g.positions[s * 4 + 1], 0);
        }
    });

    test('帽法线旋转单调连续：起点 +π/K·j，终点 -π/K·j，末法线 = -n_端点', () => {
        const pts = [{ x: 0, y: 0, w: W }, { x: 100, y: 0, w: 30 }];
        const K = 6, step = Math.PI / K;
        const g = expand_triangle_strip(pts, 0, { lineCap: 'round', capSegments: K });
        const ang = (s) => normalAngle(g, s);
        // 端点法线：水平笔画 → n = (0, 1)（角度 π/2）
        const n0 = ang(K); // 条带首采样（索引 K）
        assert.ok(Math.abs(n0 - Math.PI / 2) < 1e-6, `条带首法线应为 (0,1)，实际角度 ${n0}`);
        // 起点帽（索引 0..K-1）：角度 = π/2 + j·step（j = K..1），单调递减收敛到条带法线
        for (let j = K; j >= 1; j--) {
            let expect = Math.PI / 2 + j * step;
            while (expect <= -Math.PI) expect += 2 * Math.PI;
            while (expect > Math.PI) expect -= 2 * Math.PI;
            assert.ok(Math.abs(ang(K - j) - expect) < 1e-6,
                `起点帽采样 ${K - j} 角度 ${ang(K - j)} 应为 ${expect}`);
        }
        // 终点帽（索引 n+K .. n+2K-1）：角度 = π/2 - j·step，末采样 = -n_end
        const nEnd = ang(g.sampleCount - K - 1);
        assert.ok(Math.abs(nEnd - Math.PI / 2) < 1e-6, `条带末法线应为 (0,1)`);
        for (let j = 1; j <= K; j++) {
            const s = g.sampleCount - K - 1 + j;
            let expect = Math.PI / 2 - j * step;
            while (expect <= -Math.PI) expect += 2 * Math.PI;
            while (expect > Math.PI) expect -= 2 * Math.PI;
            assert.ok(Math.abs(ang(s) - expect) < 1e-6, `终点帽采样 ${s} 角度 ${ang(s)} 应为 ${expect}`);
        }
        const last = normalAt(g, g.sampleCount - 1);
        assert.ok(Math.abs(last.x - 0) < 1e-6 && Math.abs(last.y + 1) < 1e-6,
            `末帽法线应等于 -n_end = (0,-1)，实际 (${last.x},${last.y})`);
    });

    test('帽只增不改：条带部分与平头结果逐顶点一致', () => {
        const pts = [{ x: 3, y: 7, w: 12 }, { x: 90, y: 7, w: 12 }];
        const K = 4;
        const flat = expand_triangle_strip(pts, 0x11223344, {});
        const round = expand_triangle_strip(pts, 0x11223344, { lineCap: 'round', capSegments: K });
        // 采样点属性逐字节一致（position / normal 每采样点 4 float；width/side/color 每采样点 2）
        for (let i = 0; i < flat.positions.length; i++) {
            assert.equal(round.positions[i + 4 * K], flat.positions[i], `positions[${i}]`);
        }
        for (let i = 0; i < flat.normals.length; i++) {
            assert.equal(round.normals[i + 4 * K], flat.normals[i], `normals[${i}]`);
        }
        for (let i = 0; i < flat.lineWidths.length; i++) {
            assert.equal(round.lineWidths[i + 2 * K], flat.lineWidths[i], `lineWidths[${i}]`);
            assert.equal(round.sides[i + 2 * K], flat.sides[i]);
            assert.equal(round.colors[i + 2 * K], flat.colors[i]);
        }
        // 索引：圆头的条带 quad = 平头 quad 平移 2K 个顶点
        for (let q = 0; q < flat.indexCount / 6; q++) {
            for (let j = 0; j < 6; j++) {
                assert.equal(round.indices[(q + K) * 6 + j], flat.indices[q * 6 + j] + 2 * K);
            }
        }
        // 帽的首扇形与条带末端共享端点弦：最后一个帽采样与条带首采样的法线差恰为 π/K
        const a = normalAt(round, K - 1);
        const b = normalAt(round, K);
        const dot = Math.max(-1, Math.min(1, a.x * b.x + a.y * b.y));
        assert.ok(Math.abs(Math.acos(dot) - Math.PI / K) < 1e-6, '帽末扇形与条带弦法线差 = π/K');
    });

    test('单点笔画（from==to）→ 两端帽叠加成整圆', () => {
        const out = build_stroke_geometry([makeStroke([{ fromX: 5, fromY: 5, toX: 5, toY: 5 }])], { lineCap: 'round' });
        const g = out.draw;
        assert.equal(g.sampleCount, 9 + 2 * 12, '9 平直采样 + 两端帽');
        // 全部顶点落在以 (5,5) 为圆心、r = 5 的圆上（包围盒即圆外框）
        for (let v = 0; v < g.vertexCount; v++) {
            const w = stripWorld(g, v);
            assert.ok(Math.abs(Math.hypot(w.x - 5, w.y - 5) - 5) < 1e-6, `顶点应在半径 5 上，实际 ${Math.hypot(w.x - 5, w.y - 5)}`);
        }
        // 覆盖：内点全覆、外点全空（扇形弦近似 → 0.985r 内必覆，1.02r 外必空）
        const tris = worldTriangles(g);
        let inner = 0, outer = 0, innerMiss = 0, outerHit = 0;
        for (let x = 4.2; x <= 5.8; x += 0.05) {
            for (let y = 4.2; y <= 5.8; y += 0.05) {
                const d = Math.hypot(x - 5, y - 5);
                if (d <= 5 * 0.985) { inner++; if (!isCovered(tris, { x, y })) innerMiss++; }
                if (d >= 5 * 1.02) { outer++; if (isCovered(tris, { x, y })) outerHit++; }
            }
        }
        assert.ok(inner > 100, `内点样本应充足，实际 ${inner}`);
        assert.equal(innerMiss, 0, '整圆内部不得有空洞');
        assert.equal(outerHit, 0, '整圆外部不得有溢出');
    });

    test('弦扇形近似的精确理论界：内切多边形内径 = r·cos(π/2K) 内全覆、r 外必空', () => {
        // K 段外切弦扇形（相邻法线角步长 π/K = 15°，楔形半角 π/2K = 7.5°）：
        // 最大欠覆盖 = r·(1 - cos(π/2K)) ≈ 0.86%·r（K=12、r=15px → ≈0.13px，亚像素级）
        const W = 30, R = W / 2, K = 12;
        const g = expand_triangle_strip([{ x: 100, y: 100, w: W }, { x: 100, y: 100, w: W }], 0, { lineCap: 'round' });
        const tris = worldTriangles(g);
        const apothem = R * Math.cos(Math.PI / (2 * K)); // 内切多边形内径（保证全覆盖的半径）
        const sagitta = R * (1 - Math.cos(Math.PI / (2 * K))); // 单楔形最大欠覆盖（弧-弦矢高）
        assert.ok(Math.abs(sagitta - R * 0.0085561) < 1e-4, `K=12 矢高应 ≈ 0.86%·r，实际 ${sagitta}`);
        let inner = 0, innerMiss = 0, outer = 0, outerHit = 0;
        for (let a = 0; a < Math.PI * 2; a += Math.PI / 720) {
            const cx = 100 + apothem * 0.999 * Math.cos(a), cy = 100 + apothem * 0.999 * Math.sin(a);
            inner++; if (!isCovered(tris, { x: cx, y: cy })) innerMiss++;
            const ox = 100 + R * 1.001 * Math.cos(a), oy = 100 + R * 1.001 * Math.sin(a);
            outer++; if (isCovered(tris, { x: ox, y: oy })) outerHit++;
        }
        assert.equal(innerMiss, 0, `r·cos(π/2K)·0.999 内不得有空洞（欠覆盖上限 ${sagitta.toFixed(4)}px）`);
        assert.equal(outerHit, 0, 'r·1.001 外不得有溢出');
        // 欠覆盖带内（矢高区间）确实存在未被覆盖点 → 证明「近似」而非「等价」
        let bandMiss = 0, bandTotal = 0;
        for (let a = 0; a < Math.PI * 2; a += Math.PI / 360) {
            const bx = 100 + R * 0.9995 * Math.cos(a), by = 100 + R * 0.9995 * Math.sin(a);
            bandTotal++; if (!isCovered(tris, { x: bx, y: by })) bandMiss++;
        }
        assert.ok(bandMiss > 0 && bandMiss < bandTotal, `矢高带应部分未覆（${bandMiss}/${bandTotal}），印证弦近似`);
    });

    test('窄宽（w<1）/ 零宽 + 圆头不崩', () => {
        for (const w of [0.4, 0, 1e-9]) {
            const g = expand_triangle_strip([{ x: 0, y: 0, w }, { x: 20, y: 0, w }], 0,
                { lineCap: 'round', capSegments: 4 });
            assertAllFinite(g.positions, `w=${w} positions`);
            assertAllFinite(g.normals, `w=${w} normals`);
            assertAllFinite(g.lineWidths, `w=${w} lineWidths`);
            assert.equal(g.sampleCount, 2 + 2 * 4);
            for (let i = 0; i < g.indexCount; i++) assert.ok(g.indices[i] < g.vertexCount);
            // 极窄宽度下全部顶点仍应收敛到中心线附近（半宽 < 0.5px）
            for (let v = 0; v < g.vertexCount; v++) {
                const p = stripWorld(g, v);
                assert.ok(Math.abs(p.x) <= 20.5 && Math.abs(p.y) <= 0.5, `w=${w} 顶点应在线段附近`);
            }
        }
    });

    test('NaN 安全：端点非有限 → 该端不起帽，且不新增非有限数据', () => {
        const K = 4;
        // 约定：expand_triangle_strip 不做入参消毒（由 _stroke_to_group 的 _sanitize_nodes
        // 负责）→ 平头结果中条带本身的 NaN 原样保留；圆头只保证「帽不新增 NaN」。
        const nanStart = [{ x: NaN, y: 0, w: 5 }, { x: 10, y: 0, w: 5 }];
        const a = expand_triangle_strip(nanStart, 0, { lineCap: 'round', capSegments: K });
        assert.equal(a.sampleCount, 2 + K, '起点非有限 → 只补终点帽');
        assert.equal(nonFiniteCount(a.positions), nonFiniteCount(expand_triangle_strip(nanStart, 0, {}).positions),
            '帽顶点不得引入新的非有限坐标');
        assert.equal(nonFiniteCount(a.normals), 0, '法线（含帽）全部有限');
        // 终点帽（后 K 个采样）全部有限
        for (let s = a.sampleCount - K; s < a.sampleCount; s++) {
            assert.ok(Number.isFinite(a.positions[s * 4]) && Number.isFinite(a.positions[s * 4 + 1]));
        }
        // 中点 NaN（非端点）：两端均起帽（中间 NaN 只影响法线退化回退）
        const midNaN = [{ x: 0, y: 0, w: 5 }, { x: NaN, y: NaN, w: 5 }, { x: 30, y: 0, w: 5 }];
        const b = expand_triangle_strip(midNaN, 0, { lineCap: 'round', capSegments: K });
        assert.equal(b.sampleCount, 3 + 2 * K, '中点点位 NaN 不影响两端帽');
        assert.equal(nonFiniteCount(b.normals), 0, '中点点位 NaN → 法线退化回退，仍有限');
        // 两端均非有限：无帽（回退平直），且不抛错
        const bothNaN = [{ x: NaN, y: 0, w: 5 }, { x: 10, y: NaN, w: 5 }];
        const c = expand_triangle_strip(bothNaN, 0, { lineCap: 'round', capSegments: K });
        assert.equal(c.sampleCount, 2, '两端非有限 → 无帽');
        assert.equal(nonFiniteCount(c.positions), nonFiniteCount(expand_triangle_strip(bothNaN, 0, {}).positions));
        // 宽度 NaN：该端同样不起帽
        const wNaN = [{ x: 0, y: 0, w: NaN }, { x: 10, y: 0, w: 5 }];
        const d = expand_triangle_strip(wNaN, 0, { lineCap: 'round', capSegments: K });
        assert.equal(d.sampleCount, 2 + K, '起点宽度 NaN → 只补终点帽');
        assert.equal(nonFiniteCount(d.lineWidths), nonFiniteCount(expand_triangle_strip(wNaN, 0, {}).lineWidths),
            '帽顶点不得引入新的非有限线宽');
    });

    test('capSegments 非法值回退默认 / 钳制', () => {
        const pts = [{ x: 0, y: 0, w: 10 }, { x: 50, y: 0, w: 10 }];
        const base = expand_triangle_strip(pts, 0, { lineCap: 'round' });
        for (const bad of [undefined, NaN, Infinity, 0, -3, 'x']) {
            const g = expand_triangle_strip(pts, 0, { lineCap: 'round', capSegments: bad });
            assert.equal(g.sampleCount, base.sampleCount, `capSegments=${String(bad)} 应回退默认`);
        }
        const clamped = expand_triangle_strip(pts, 0, { lineCap: 'round', capSegments: 1e9 });
        assert.equal(clamped.sampleCount, 2 + 2 * 64, 'capSegments 上限 64');
        const one = expand_triangle_strip(pts, 0, { lineCap: 'round', capSegments: 1 });
        assert.equal(one.sampleCount, 2 + 2, 'capSegments=1 → 每端 1 个扇形采样');
    });

    test('erase 组同样获得圆头帽（半径 = eraserSize/2）', () => {
        const out = build_stroke_geometry(
            [{ type: 'erase', eraserSize: 30, points: HORIZONTAL(2) }],
            { lineCap: 'round' },
        );
        assert.ok(out.erase);
        const K = 12;
        assert.equal(out.erase.sampleCount, 17 + 2 * K, '擦除常量路径 1+8N + 两端帽');
        for (let s = 0; s < K; s++) {
            for (let v = 0; v < 2; v++) {
                const w = stripWorld(out.erase, s * 2 + v);
                assert.ok(Math.abs(Math.hypot(w.x, w.y) - 15) < 1e-6, '擦除帽半径 = eraserSize/2 = 15');
            }
        }
    });

    test('几何层默认保持平直（lineCap 缺省 = butt，显式 butt 亦然）', () => {
        const pts = [{ x: 0, y: 0, w: 10 }, { x: 50, y: 0, w: 10 }];
        const flat = expand_triangle_strip(pts, 0);
        const butt = expand_triangle_strip(pts, 0, { lineCap: 'butt', lineJoin: 'bevel' });
        assert.equal(butt.sampleCount, flat.sampleCount);
        assert.equal(butt.indexCount, flat.indexCount);
        assert.equal(butt.lineCap, 'butt');
        assert.equal(butt.lineJoin, 'bevel');
        // 与默认逐字节一致
        for (let i = 0; i < flat.positions.length; i++) assert.equal(butt.positions[i], flat.positions[i]);
    });
});

describe('圆角连接（lineJoin = round）', () => {
    // 拐角 fixture：(0,0) → (50,0) → (50,50)，w=20（r=10）
    const CORNER = [{ x: 0, y: 0, w: 20 }, { x: 50, y: 0, w: 20 }, { x: 50, y: 50, w: 20 }];

    test('join 采样数公式：1(A) + steps1 + steps2 + 1(条带副本)', () => {
        // n_0=(0,1)@90°，n_1=(-.707,.707)@135°，n_2=(-1,0)@180°；
        // A=-n_0@270°，M=-n_1@315°，B=-n_2@0° → a1=a2=π/4，steps=ceil(45°/15°)=3
        const g = expand_triangle_strip(CORNER, 0, { lineJoin: 'round', capSegments: 12 });
        assert.equal(g.sampleCount, 3 + 1 + 3 + 3 + 1, '3 条带 + 扇形(A+3+3) + 副本');
        assert.equal(g.vertexCount, g.sampleCount * 2);
        assert.equal(g.indexCount, (g.sampleCount - 1) * 6);
        for (let i = 0; i < g.indexCount; i++) assert.ok(g.indices[i] < g.vertexCount);
    });

    test('join 扇形半径 = 拐点 line_width/2 且位于拐点', () => {
        const g = expand_triangle_strip(CORNER, 0, { lineJoin: 'round' });
        // 插入区间 = 采样 1 之后、采样 2 之前（采样 1 为拐点）
        for (let s = 2; s < g.sampleCount - 1; s++) {
            assert.equal(g.positions[s * 4], 50, '扇形采样位于拐点 x');
            assert.equal(g.positions[s * 4 + 1], 0, '扇形采样位于拐点 y');
            for (let v = 0; v < 2; v++) {
                const w = stripWorld(g, s * 2 + v);
                assert.ok(Math.abs(Math.hypot(w.x - 50, w.y) - 10) < 1e-6, '扇形顶点距拐点 = r');
            }
        }
    });

    test('join 填充外侧楔形（无裂缝）：探测点由「未覆盖」翻转为「已覆盖」', () => {
        const flat = expand_triangle_strip(CORNER, 0, {});
        const round = expand_triangle_strip(CORNER, 0, { lineJoin: 'round' });
        const ft = worldTriangles(flat), rt = worldTriangles(round);
        // 外侧楔形探测点（拐角 (50,0) 的右下外侧，角度 ≈292°，半径 8 ≤ r=10）
        const probe = { x: 53.0, y: -7.42 };
        assert.equal(isCovered(ft, probe), false, '平头下该点应落在 bevel 缺口');
        assert.equal(isCovered(rt, probe), true, '圆角连接应填平该缺口');
    });

    test('join 覆盖单调：圆头 ⊇ 平头（grid 无一处回归）', () => {
        const flat = expand_triangle_strip(CORNER, 0, {});
        const round = expand_triangle_strip(CORNER, 0, { lineJoin: 'round' });
        const ft = worldTriangles(flat), rt = worldTriangles(round);
        let checked = 0, regress = 0;
        for (let x = -12; x <= 62; x += 0.5) {
            for (let y = -12; y <= 62; y += 0.5) {
                checked++;
                if (isCovered(ft, { x, y }) && !isCovered(rt, { x, y })) regress++;
            }
        }
        assert.ok(checked > 5000, `网格样本应充足，实际 ${checked}`);
        assert.equal(regress, 0, '圆头结果必须包含平头结果的全部覆盖');
    });

    test('join 首尾法线连续：扇形从 -n_(i-1) 精确起步、以 -n_(i+1) 收尾', () => {
        const g = expand_triangle_strip(CORNER, 0, { lineJoin: 'round' });
        const ang = (s) => normalAngle(g, s);
        // 链式顺序：[s0, s1, A, (a1×3), (a2×3)=B, 副本, s2] → A@2 … B@sampleCount-3, 副本@sampleCount-2
        // 扇形首采样（索引 2，紧跟拐点采样 1）：-n_0 = (0,-1) → -90°
        assert.ok(Math.abs(ang(2) + Math.PI / 2) < 1e-6, `扇形首法线应为 -n_0，实际 ${ang(2)}`);
        // 扇形末采样（索引 sampleCount-3）：-n_2 = (1,0) → 0°
        assert.ok(Math.abs(ang(g.sampleCount - 3) - 0) < 1e-6,
            `扇形末法线应为 -n_2，实际 ${ang(g.sampleCount - 3)}`);
        // 副本（索引 sampleCount-2）= 拐点条带法线 n_1 = (-0.707, 0.707) → 135°
        const dup = normalAt(g, g.sampleCount - 2);
        assert.ok(Math.abs(dup.x + Math.SQRT1_2) < 1e-6 && Math.abs(dup.y - Math.SQRT1_2) < 1e-6,
            `副本应复原拐点条带法线，实际 (${dup.x},${dup.y})`);
        // 末采样（索引 sampleCount-1）为条带自身末点，法线 n_2 = (-1,0)
        const tail = normalAt(g, g.sampleCount - 1);
        assert.ok(Math.abs(tail.x + 1) < 1e-6 && Math.abs(tail.y) < 1e-6,
            `末采样应为条带末点法线 n_2，实际 (${tail.x},${tail.y})`);
        // 扇形角度链（索引 2..sampleCount-3）每步恒为 π/12：-90° → -45° → 0°
        const chain = [];
        for (let s = 2; s <= g.sampleCount - 3; s++) chain.push(ang(s));
        assert.equal(chain.length, 7, '扇形采样数 = 1(A) + 3 + 3(B)');
        for (let i = 1; i < chain.length; i++) {
            const d = chain[i] - chain[i - 1];
            assert.ok(Math.abs(d - Math.PI / 12) < 1e-6, `扇形步进应恒为 π/12，实际 ${d}`);
        }
    });

    test('直线段 + join 无增量（与平头逐字节一致）', () => {
        const straight = [{ x: 0, y: 0, w: 10 }, { x: 30, y: 0, w: 10 }, { x: 60, y: 0, w: 10 }];
        const flat = expand_triangle_strip(straight, 0xdeadbeef, {});
        const round = expand_triangle_strip(straight, 0xdeadbeef, { lineJoin: 'round' });
        assert.equal(round.sampleCount, flat.sampleCount, '直线无扇形增量');
        for (let i = 0; i < flat.positions.length; i++) assert.equal(round.positions[i], flat.positions[i]);
        for (let i = 0; i < flat.normals.length; i++) assert.equal(round.normals[i], flat.normals[i]);
        assert.equal(round.indexCount, flat.indexCount);
    });

    test('帽 + 连接同时开启：数量可叠加且覆盖仍单调', () => {
        const K = 12;
        const g = expand_triangle_strip(CORNER, 0, { lineCap: 'round', lineJoin: 'round' });
        // 两端帽 2K + join(1+3+3+1) = 24 + 8
        assert.equal(g.sampleCount, 3 + 2 * K + 8);
        const flat = expand_triangle_strip(CORNER, 0, {});
        const ft = worldTriangles(flat), rt = worldTriangles(g);
        let regress = 0;
        for (let x = -15; x <= 65; x += 1) {
            for (let y = -15; y <= 55; y += 1) {
                if (isCovered(ft, { x, y }) && !isCovered(rt, { x, y })) regress++;
            }
        }
        assert.equal(regress, 0, '帽 + 连接的组合仍须只增不改');
    });

    test('退化输入 + 圆头：全重复点 / 折返不崩且有限', () => {
        const dups = Array.from({ length: 4 }, () => ({ x: 7, y: 7, w: 8 }));
        const g = expand_triangle_strip(dups, 0, { lineCap: 'round', lineJoin: 'round' });
        assertAllFinite(g.positions, 'dups positions');
        assertAllFinite(g.normals, 'dups normals');
        assertAllFinite(g.lineWidths, 'dups lineWidths');
        for (let i = 0; i < g.indexCount; i++) assert.ok(g.indices[i] < g.vertexCount);
        // 全重复点：两端帽叠加成整圆（半径 4），全覆盖内部
        const tris = worldTriangles(g);
        for (let x = 3.5; x <= 10.5; x += 0.5) {
            for (let y = 3.5; y <= 10.5; y += 0.5) {
                if (Math.hypot(x - 7, y - 7) <= 4 * 0.985) {
                    assert.ok(isCovered(tris, { x, y }), `(${x},${y}) 应在圆点内`);
                }
            }
        }
        // 急折返（拐角 > 150°）：法线退化路径 + join 守卫仍安全
        const hairpin = [{ x: 0, y: 0, w: 10 }, { x: 40, y: 0, w: 10 }, { x: 39.5, y: 0.2, w: 10 }, { x: 0, y: 0.4, w: 10 }];
        const h = expand_triangle_strip(hairpin, 0, { lineCap: 'round', lineJoin: 'round' });
        assertAllFinite(h.positions, 'hairpin positions');
        assertAllFinite(h.normals, 'hairpin normals');
        for (let i = 0; i < h.indexCount; i++) assert.ok(h.indices[i] < h.vertexCount);
    });

    test('build_stroke_geometry：lineCap=round 默认不带 join（lineJoin 需显式 round）', () => {
        // 带真实拐角的笔画（水平 → 右上斜），直线 fixture 不产生 join 增量
        const cornerPts = [
            { fromX: 0, fromY: 0, toX: 10, toY: 0 },
            { fromX: 10, fromY: 0, toX: 20, toY: 10 },
        ];
        const capsOnly = build_stroke_geometry([makeStroke(cornerPts)], { lineCap: 'round' });
        const both = build_stroke_geometry([makeStroke(cornerPts)], { lineCap: 'round', lineJoin: 'round' });
        assert.ok(both.draw.sampleCount > capsOnly.draw.sampleCount, 'join 应追加扇形采样');
        // caps-only：采样数 = 8N+1+2K（join 未启用）
        assert.equal(capsOnly.draw.sampleCount, 8 * 2 + 1 + 24);
        assert.equal(both.draw.lineJoin, 'round');
        assert.equal(capsOnly.draw.lineJoin, 'bevel');
        // 直线笔画两侧配置采样数一致（无拐角即无 join 增量）
        const flatLine = build_stroke_geometry([makeStroke(HORIZONTAL(3))], { lineCap: 'round', lineJoin: 'round' });
        const flatLine2 = build_stroke_geometry([makeStroke(HORIZONTAL(3))], { lineCap: 'round' });
        assert.equal(flatLine.draw.sampleCount, flatLine2.draw.sampleCount);
    });

    test('圆头 ⊇ 平头的顶点级证明：每个平头三角形原样存在于圆头结果中', () => {
        // 「替代 quad 可证明覆盖原 quad」的最强形式：扇形链路之后追加的条带副本
        // 使原 quad Q_i（副本 → 采样 i+1）逐顶点保留 → 平头三角形集合是圆头三角形
        // 集合的子集（不只是面积覆盖）。
        const flat = expand_triangle_strip(CORNER, 0, {});
        const round = expand_triangle_strip(CORNER, 0, { lineCap: 'round', lineJoin: 'round' });
        const key = (t) => t.map(p => `${p.x.toFixed(4)},${p.y.toFixed(4)}`).join('|');
        const roundSet = new Set(worldTriangles(round).map(key));
        const flatTris = worldTriangles(flat);
        assert.ok(flatTris.length > 0);
        for (const t of flatTris) {
            assert.ok(roundSet.has(key(t)), `平头三角形 ${key(t)} 未原样出现在圆头结果中`);
        }
        assert.ok(worldTriangles(round).length > flatTris.length, '圆头应严格新增扇形三角形');
    });
});

// ==================== 條帶對拍：圓頭開啟後條帶部分仍與 pen_tessellator 逐點一致 ====================

/** 直角拐角 fixture（供選項語義 / 對拍複用） */
const CORNER_PTS = [{ x: 0, y: 0, w: 20 }, { x: 50, y: 0, w: 20 }, { x: 50, y: 50, w: 20 }];

/**
 * 重建 tessellator 的录制：pathPts = 去重后的真实采样点序列（位置精确）；
 * batches = 每次 beginPath/moveTo 起批（含初始批）——Canvas2D 以 WIDTH_EPSILON=0.5
 * 换批，批内 lineWidth 为常数，故记录里的 lineWidth 是「批宽度」而非逐点宽度，
 * 逐点宽度基准由 batches 的錨點 + 換批結構間接給出（見 assertWidthsMatchRecording）。
 */
function tessellationRecording(points, lineWidth, options) {
    const ref = tess().tessellator_build_stroke_from_stroke_data({ points, lineWidth, color: '#000' }, options);
    assert.ok(ref && ref.segments.length >= 1, 'tessellator 参考应可构建');
    const { ctx, calls } = createRecordingCtx();
    tess().tessellator_render_stroke(ctx, ref);
    const pathPts = [], batches = [];
    for (const c of calls) {
        if (c.name !== 'moveTo' && c.name !== 'lineTo') continue;
        const [x, y] = c.args;
        const w = c.state.lineWidth;
        const last = pathPts[pathPts.length - 1];
        if (c.name === 'moveTo') {
            batches.push({ x, y, w });
            // 换批重描：新批 moveTo(pts[i-1]) 与上一条 lineTo 同点 → 不计入点序列
            if (last && Math.abs(last.x - x) < 1e-9 && Math.abs(last.y - y) < 1e-9) continue;
        }
        pathPts.push({ x, y, w });
    }
    return { pathPts, batches };
}

/** 复刻 tessellator_render_stroke 的换批步行进（WIDTH_EPSILON = 0.5） */
function batchWalk(widths) {
    const out = [{ i: 0, w: widths[0] }];
    let batch = widths[0];
    for (let i = 1; i < widths.length; i++) {
        if (Math.abs(widths[i] - batch) >= 0.5) { batch = widths[i]; out.push({ i, w: widths[i] }); }
    }
    return out;
}

/**
 * 逐点宽度差分（容差 1e-4）：GPU 条带逐点宽度驱动的换批步行进，必须与 Canvas2D
 * 录制到的批结构（批数 / 批起点 / 批宽度）完全一致——批起点即「真实逐点宽度」錨點。
 */
function assertWidthsMatchRecording(stripWidths, rec, label) {
    assert.equal(stripWidths.length, rec.pathPts.length, `${label} 条带采样数应等于参考点数`);
    const walk = batchWalk(stripWidths);
    assert.equal(walk.length, rec.batches.length,
        `${label} 换批次数应一致（GPU ${walk.length} vs Canvas2D ${rec.batches.length}）`);
    for (let b = 0; b < walk.length; b++) {
        const startIdx = b === 0 ? 0 : walk[b].i - 1; // 换批时 moveTo 重描于前一采样点
        assert.ok(Math.abs(rec.batches[b].x - rec.pathPts[startIdx].x) <= 1e-4
            && Math.abs(rec.batches[b].y - rec.pathPts[startIdx].y) <= 1e-4,
            `${label} 第 ${b} 批起点应为前一采样点`);
        assert.ok(Math.abs(stripWidths[walk[b].i] - rec.batches[b].w) <= 1e-4,
            `${label} 第 ${b} 批（錨點 ${walk[b].i}）宽度：${stripWidths[walk[b].i]} vs ${rec.batches[b].w}`);
    }
}

describe('條帶對拍 — 圓頭開啟後條帶部分與 pen_tessellator 逐點一致（Float32 容差 1e-4）', () => {
    const K = 12; // CAP_SEGMENTS 默认

    test('storedWidths 变宽 + round cap/join：条带逐点位置 / 宽度一致，帽零長於端點', () => {
        const pts = HORIZONTAL(5, 12);
        const sw = [11, 3, 9, 2, 13];
        const rec = tessellationRecording(pts, 10, { storedWidths: sw });
        assert.equal(rec.pathPts.length, 8 * 5 + 5, 'tessellator 带收尾采样');

        const g = build_stroke_geometry([makeStroke(pts, { storedWidths: sw })],
            { penEffectMode: 'full', lineCap: 'round', lineJoin: 'round' }).draw;
        assert.equal(g.sampleCount, rec.pathPts.length + 2 * K, '直线 fixture 无 join 增量：条带 + 两端帽');
        for (let i = 0; i < rec.pathPts.length; i++) {
            const s = K + i;
            assert.ok(Math.abs(g.positions[s * 4] - rec.pathPts[i].x) <= 1e-4,
                `第 ${i} 点 x：${g.positions[s * 4]} vs ${rec.pathPts[i].x}`);
            assert.ok(Math.abs(g.positions[s * 4 + 1] - rec.pathPts[i].y) <= 1e-4,
                `第 ${i} 点 y：${g.positions[s * 4 + 1]} vs ${rec.pathPts[i].y}`);
            assert.equal(g.lineWidths[s * 2 + 1], g.lineWidths[s * 2], '两侧顶点同宽');
        }
        // 起点帽全部零長于首节点 (0,0)，终点帽全部零長于末节点 (60,0)
        for (let s = 0; s < K; s++) {
            assert.ok(Math.abs(g.positions[s * 4]) <= 1e-4 && Math.abs(g.positions[s * 4 + 1]) <= 1e-4, `起点帽 ${s}`);
        }
        for (let s = g.sampleCount - K; s < g.sampleCount; s++) {
            assert.ok(Math.abs(g.positions[s * 4] - 60) <= 1e-4 && Math.abs(g.positions[s * 4 + 1]) <= 1e-4, `终点帽 ${s}`);
        }
        const stripWidths = [];
        for (let i = 0; i < rec.pathPts.length; i++) stripWidths.push(g.lineWidths[(K + i) * 2]);
        assertWidthsMatchRecording(stripWidths, rec, 'storedWidths 变宽');
        assertAllFinite(g.normals, 'normals');
    });

    test('penEffectMode=full 无 stored（速度重算 + 起笔 taper）：条带逐点一致', () => {
        const pts = HORIZONTAL(8, 40);
        const rec = tessellationRecording(pts, 10, {});
        assert.equal(rec.pathPts.length, 8 * 8 + 5);

        const g = build_stroke_geometry([makeStroke(pts, { lineWidth: 10 })],
            { penEffectMode: 'full', lineCap: 'round', lineJoin: 'round' }).draw;
        assert.equal(g.sampleCount, rec.pathPts.length + 2 * K);
        let maxPosErr = 0;
        const stripWidths = [];
        for (let i = 0; i < rec.pathPts.length; i++) {
            const s = K + i;
            maxPosErr = Math.max(maxPosErr,
                Math.abs(g.positions[s * 4] - rec.pathPts[i].x), Math.abs(g.positions[s * 4 + 1] - rec.pathPts[i].y));
            stripWidths.push(g.lineWidths[s * 2]);
        }
        assert.ok(maxPosErr <= 1e-4, `最大位置误差 ${maxPosErr} 应 ≤ 1e-4（Float32 舍入）`);
        assertWidthsMatchRecording(stripWidths, rec, '速度重算 + taper');
        assertAllFinite(g.positions, 'positions');
        assertAllFinite(g.normals, 'normals');
    });

    test('带真实拐角 + round join：条带按序全匹配，插入采样零長於既有条带采样点', () => {
        const pts = [
            { fromX: 0, fromY: 0, toX: 10, toY: 0 },
            { fromX: 10, fromY: 0, toX: 20, toY: 10 },
            { fromX: 20, fromY: 10, toX: 30, toY: 25 },
        ];
        const sw = [8, 12, 6];
        const rec = tessellationRecording(pts, 10, { storedWidths: sw });
        assert.equal(rec.pathPts.length, 8 * 3 + 5);

        const g = build_stroke_geometry([makeStroke(pts, { storedWidths: sw })],
            { penEffectMode: 'full', lineCap: 'round', lineJoin: 'round' }).draw;
        assert.ok(g.sampleCount > rec.pathPts.length + 2 * K, '应有帽 + 连接增量');

        // 贪心有序子序列匹配（位置命中即计为条带采样；Canvas2D 录制宽度为批宽度，
        // 逐点宽度基准另由 assertWidthsMatchRecording 的锚点结构驗證）
        const matched = new Set();
        const matchedWidths = [];
        let si = 0;
        for (const rp of rec.pathPts) {
            let found = -1;
            for (let s = si; s < g.sampleCount; s++) {
                if (Math.abs(g.positions[s * 4] - rp.x) <= 1e-4
                    && Math.abs(g.positions[s * 4 + 1] - rp.y) <= 1e-4) { found = s; break; }
            }
            assert.ok(found >= 0, `参考点 (${rp.x},${rp.y}) 未在 GPU 序列中按序命中`);
            matched.add(found);
            matchedWidths.push(g.lineWidths[found * 2]);
            si = found + 1;
        }
        assert.equal(matched.size, rec.pathPts.length, '每个参考点恰好命中一个采样');
        assertWidthsMatchRecording(matchedWidths, rec, '拐角 + join');
        // 未命中采样（帽 / 连接扇形）必须与某个已命中条带采样同位置同宽度（零長叠加）
        for (let s = 0; s < g.sampleCount; s++) {
            if (matched.has(s)) continue;
            const twin = [...matched].some(m =>
                Math.abs(g.positions[s * 4] - g.positions[m * 4]) <= 1e-4
                && Math.abs(g.positions[s * 4 + 1] - g.positions[m * 4 + 1]) <= 1e-4
                && Math.abs(g.lineWidths[s * 2] - g.lineWidths[m * 2]) <= 1e-4);
            assert.ok(twin, `插入采样 ${s} 应零長于某个条带采样点`);
        }
    });
});

// ==================== 選項貫通 — lineCap / lineJoin / capSegments 入参語義 ====================

describe('選項貫通 — 几何层入参語義（严格 === \'round\' 才触发圆头）', () => {
    test('lineCap：仅严格小写 \'round\' 触发端帽；square / 大寫 / null / 0 均按平头', () => {
        const pts = [{ x: 0, y: 0, w: 10 }, { x: 50, y: 0, w: 10 }];
        const flat = expand_triangle_strip(pts, 0);
        for (const v of ['square', 'ROUND', 'Round', null, undefined, 0, true, {}]) {
            const g = expand_triangle_strip(pts, 0, { lineCap: v });
            assert.equal(g.sampleCount, flat.sampleCount, `lineCap=${JSON.stringify(v)} 不应触发端帽`);
            assert.equal(g.lineCap, 'butt');
        }
        const r = expand_triangle_strip(pts, 0, { lineCap: 'round' });
        assert.equal(r.sampleCount, flat.sampleCount + 2 * 12);
        assert.equal(r.lineCap, 'round');
    });

    test('lineJoin：仅严格小写 \'round\' 触发连接扇形；bevel / miter / 大寫均无增量', () => {
        const flat = expand_triangle_strip(CORNER_PTS, 0, {});
        for (const v of ['bevel', 'miter', 'ROUND', null, undefined]) {
            const g = expand_triangle_strip(CORNER_PTS, 0, { lineJoin: v });
            assert.equal(g.sampleCount, flat.sampleCount, `lineJoin=${JSON.stringify(v)} 不应触发扇形`);
            assert.equal(g.lineJoin, 'bevel');
        }
        const r = expand_triangle_strip(CORNER_PTS, 0, { lineJoin: 'round' });
        assert.ok(r.sampleCount > flat.sampleCount, 'round 应触发扇形');
        assert.equal(r.lineJoin, 'round');
    });

    test('WGPU_GEOMETRY_DEFAULTS 线帽 / 连接默认平直（API 向后兼容）', () => {
        assert.equal(WGPU_GEOMETRY_DEFAULTS.lineCap, 'butt');
        assert.equal(WGPU_GEOMETRY_DEFAULTS.lineJoin, 'bevel');
        // 不传选项 == 显式 butt/bevel（逐字节一致）
        const a = build_stroke_geometry([makeStroke(HORIZONTAL(3))]).draw;
        const b = build_stroke_geometry([makeStroke(HORIZONTAL(3))], { lineCap: 'butt', lineJoin: 'bevel' }).draw;
        assert.equal(a.sampleCount, b.sampleCount);
        assert.equal(a.lineCap, 'butt');
        assert.equal(a.lineJoin, 'bevel');
        for (let i = 0; i < a.positions.length; i++) assert.equal(a.positions[i], b.positions[i]);
    });

    test('合并组保留 lineCap / lineJoin 語義（draw + erase 同源）', () => {
        const strokes = [
            makeStroke(HORIZONTAL(2)),
            { type: 'erase', eraserSize: 20, points: HORIZONTAL(2) },
        ];
        const out = build_stroke_geometry(strokes, { lineCap: 'round', lineJoin: 'round' });
        assert.equal(out.draw.lineCap, 'round');
        assert.equal(out.draw.lineJoin, 'round');
        assert.equal(out.erase.lineCap, 'round');
        assert.equal(out.erase.lineJoin, 'round');
        assert.ok(out.erase.sampleCount > 17, 'erase 组同样带帽');
    });

    test('capSegments 透传至 build_stroke_geometry（小数 floor / 字符串数字）', () => {
        const stroke = makeStroke(HORIZONTAL(2));
        const k4 = build_stroke_geometry([stroke], { lineCap: 'round', capSegments: 4 }).draw;
        assert.equal(k4.sampleCount, 17 + 2 * 4);
        const fl = build_stroke_geometry([stroke], { lineCap: 'round', capSegments: 4.9 }).draw;
        assert.equal(fl.sampleCount, k4.sampleCount, '小数 floor 到 4');
        const str = build_stroke_geometry([stroke], { lineCap: 'round', capSegments: '4' }).draw;
        assert.equal(str.sampleCount, k4.sampleCount, '字符串数字可用');
    });
});

// ==================== R1 — 近平直顶点跳过 join 扇形（JOIN_MIN_GAP_AREA） ====================

/** 切线（中心差分，与 _tangent_at 同算法）→ 单位法线（perp） */
const _joinTangent = (points, i) => {
    const n = points.length;
    let dx, dy;
    if (n < 2) return { x: 1, y: 0 };
    if (i === 0) { dx = points[1].x - points[0].x; dy = points[1].y - points[0].y; }
    else if (i === n - 1) { dx = points[i].x - points[i - 1].x; dy = points[i].y - points[i - 1].y; }
    else { dx = points[i + 1].x - points[i - 1].x; dy = points[i + 1].y - points[i - 1].y; }
    const l2 = dx * dx + dy * dy;
    if (!Number.isFinite(l2) || l2 < 1e-12) return { x: 1, y: 0 };
    const inv = 1 / Math.sqrt(l2);
    return { x: dx * inv, y: dy * inv };
};
/** 法线旋转有向角（(-π, π]） */
const _normalTurn = (a, b) => Math.atan2(a.x * b.y - a.y * b.x, a.x * b.x + a.y * b.y);

/**
 * 每个内部采样点的外侧扫掠角 sweep 与扇区面积（与实现同公式：sweep·r²/2）。
 * 测试用：证明某 fixture 的顶点全在阈值下/上，使采样数断言自证。
 */
function joinSweeps(points) {
    const n = points.length;
    const out = [];
    for (let i = 1; i < n - 1; i++) {
        const n0 = { x: -_joinTangent(points, i - 1).y, y: _joinTangent(points, i - 1).x };
        const n1 = { x: -_joinTangent(points, i).y, y: _joinTangent(points, i).x };
        const n2 = { x: -_joinTangent(points, i + 1).y, y: _joinTangent(points, i + 1).x };
        const sweep = Math.abs(_normalTurn(n0, n1)) + Math.abs(_normalTurn(n1, n2));
        const r = points[i].w * 0.5;
        out.push({ i, sweep, sector: sweep * r * r * 0.5 });
    }
    return out;
}

/** 「中点拐角」fixture：s0→s1 沿 +x，s1→s2 相对 +x 转 θ → 采样 1 的外侧扫掠恰为 θ */
function midCorner(theta, w = 10, arm = 10) {
    return [
        { x: 0, y: 0, w },
        { x: arm, y: 0, w },
        { x: arm + arm * Math.cos(theta), y: arm * Math.sin(theta), w },
    ];
}

describe('R1 — 近平直顶点跳过 join 扇形（扇区面积判据 0.01px²）', () => {
    const K = 12; // CAP_SEGMENTS 默认

    test('阈值边界：扇区面积 0.0095·r²/2 跳过、0.0105·r²/2 保留（r=5）', () => {
        // 阈值 sweep* = 2·0.01/25 = 8e-4 rad；构造略低 / 略高各一例
        const below = midCorner(2 * 0.0095 / 25);
        const above = midCorner(2 * 0.0105 / 25);
        const b = joinSweeps(below)[0], a = joinSweeps(above)[0];
        assert.ok(b.sector < 0.01 && a.sector > 0.01, 'fixture 自证分居阈值两侧');
        assert.ok(Math.abs(b.sweep - 2 * 0.0095 / 25) < 1e-12, '中点拐角 sweep 恰为 θ');

        const gSkip = expand_triangle_strip(below, 0, { lineJoin: 'round' });
        const gKeep = expand_triangle_strip(above, 0, { lineJoin: 'round' });
        assert.equal(gSkip.sampleCount, 3, '近平直顶点：不插扇形（与 bevel 等价）');
        // 保留：fan = 1(A) + 1(a1) + 1(a2) + 1(条带副本)（a1=a2=θ/2 < capStep → 各 1 步）
        assert.equal(gKeep.sampleCount, 3 + 4, '阈值以上：最小扇形 4 采样');
        assert.equal(gKeep.indexCount, (gKeep.sampleCount - 1) * 6);
        for (let i = 0; i < gKeep.indexCount; i++) assert.ok(gKeep.indices[i] < gKeep.vertexCount);
        // 跳过的结果与 bevel 逐字节一致（fan 只增不改，无 fan 即无增量）
        const bevel = expand_triangle_strip(below, 0, { lineJoin: 'bevel' });
        for (let i = 0; i < gSkip.positions.length; i++) {
            assert.equal(gSkip.positions[i], bevel.positions[i], `positions[${i}]`);
            assert.equal(gSkip.normals[i], bevel.normals[i], `normals[${i}]`);
        }
        assert.equal(gSkip.indexCount, bevel.indexCount);
    });

    test('判据随半径平方缩放：同 sweep 下细线跳过、粗线保留', () => {
        const theta = 2 * 0.0105 / 25; // r=5 时 ≥ 阈值（保留）
        for (const [w, expectSamples] of [[5, 3], [10, 7], [40, 7]]) {
            const pts = midCorner(theta, w);
            const g = expand_triangle_strip(pts, 0, { lineJoin: 'round' });
            assert.equal(g.sampleCount, expectSamples, `w=${w}：sector=${joinSweeps(pts)[0].sector.toFixed(4)}px²`);
        }
        // r=2.5 → sector = θ·6.25/2 ≈ 0.0026 < 0.01 → 跳过；r=20 → ≈0.17 ≥ 0.01 → 保留
        const thin = expand_triangle_strip(midCorner(theta, 5), 0, { lineJoin: 'round' });
        const thick = expand_triangle_strip(midCorner(theta, 40), 0, { lineJoin: 'round' });
        assert.equal(thin.sampleCount, 3);
        assert.equal(thick.sampleCount, 7);
    });

    test('build_stroke_geometry：近平直抖动笔画 round join 无扇形增量（= bevel + 两端帽）', () => {
        // 微抖直线：每采样 sweep ~3.5e-4 rad → sector ~4.4e-3px² < 0.01（fixture 自证）
        const jitter = (n, step = 5, amp = 0.01) => Array.from({ length: n }, (_, i) => ({
            fromX: i * step, fromY: amp * Math.sin(i * 0.7),
            toX: (i + 1) * step, toY: amp * Math.sin((i + 1) * 0.7),
        }));
        const pts = jitter(12);
        const nodes = [{ x: pts[0].fromX, y: pts[0].fromY }];
        for (const p of pts) nodes.push({ x: p.toX, y: p.toY });
        const widths = new Array(pts.length).fill(10);
        const strip = sample_ribbon_points(nodes, widths, { tail: false });
        const sweeps = joinSweeps(strip);
        assert.ok(sweeps.length > 0, '应有内部采样点');
        const maxSector = sweeps.reduce((a, s) => Math.max(a, s.sector), 0);
        assert.ok(maxSector < 0.01, `fixture 自证：最大扇区 ${maxSector.toExponential(2)}px² < 0.01`);

        const bevel = build_stroke_geometry([makeStroke(pts)], { lineCap: 'round', lineJoin: 'bevel' }).draw;
        const round = build_stroke_geometry([makeStroke(pts)], { lineCap: 'round', lineJoin: 'round' }).draw;
        assert.equal(round.sampleCount, bevel.sampleCount, '全跳过：圆头 = 平头（两端帽各自相同）');
        // 全跳过 → 与平头逐字节一致（帽 + 条带全部原样；fan 零增量）
        for (let i = 0; i < bevel.positions.length; i++) {
            assert.equal(round.positions[i], bevel.positions[i], `positions[${i}]`);
            assert.equal(round.normals[i], bevel.normals[i], `normals[${i}]`);
        }
        for (let i = 0; i < bevel.lineWidths.length; i++) {
            assert.equal(round.lineWidths[i], bevel.lineWidths[i], `lineWidths[${i}]`);
            assert.equal(round.sides[i], bevel.sides[i], `sides[${i}]`);
            assert.equal(round.colors[i], bevel.colors[i], `colors[${i}]`);
        }
        assert.equal(round.indexCount, bevel.indexCount);
        assert.equal(round.lineJoin, 'round');
        assertBufferShape(round);
    });

    test('可见拐角不受影响：同一笔画中加入 30° 折点后扇形只在该处插入', () => {
        const jog = (fromX, fromY, deg) => {
            const rad = (deg * Math.PI) / 180;
            const len = 6;
            return { fromX, fromY, toX: fromX + len * Math.cos(rad), toY: fromY + len * Math.sin(rad) };
        };
        const pts = [
            { fromX: 0, fromY: 0, toX: 5, toY: 0.004 },
            { fromX: 5, fromY: 0.004, toX: 10, toY: 0 },
            jog(10, 0, 30),                        // ← 可见折点（30°，扇区 ≈9.8px²）
            { fromX: 15.2, fromY: 3, toX: 20, toY: 3 },
            { fromX: 20, fromY: 3, toX: 25, toY: 3.004 },
            { fromX: 25, fromY: 3.004, toX: 30, toY: 3 },
        ];
        const bevel = build_stroke_geometry([makeStroke(pts)], { lineCap: 'round', lineJoin: 'bevel' }).draw;
        const round = build_stroke_geometry([makeStroke(pts)], { lineCap: 'round', lineJoin: 'round' }).draw;
        const strip = bevel.sampleCount - 2 * K;    // 平头条带采样数（去两端帽）
        assert.ok(round.sampleCount > bevel.sampleCount, '折点处应保留扇形');
        // 与「全插」对比证明跳过生效：全插 ≈ 每内部点 4 采样；此处仅折点邻域保留
        assert.ok(round.sampleCount < bevel.sampleCount + 4 * (strip - 2),
            '近平直顶点应已跳过（未退化回全插）');
        // 贪心有序子序列匹配：条带部分按序全保留（与既有条带对拍同口径）
        const matched = new Set();
        let si = K;
        for (let t = 0; t < strip; t++) {
            const bx = bevel.positions[(K + t) * 4], by = bevel.positions[(K + t) * 4 + 1];
            let found = -1;
            for (let s = si; s < round.sampleCount; s++) {
                if (Math.abs(round.positions[s * 4] - bx) <= 1e-4
                    && Math.abs(round.positions[s * 4 + 1] - by) <= 1e-4) { found = s; break; }
            }
            assert.ok(found >= 0, `条带采样 ${t} (${bx},${by}) 未在圆头结果中按序命中`);
            matched.add(found);
            si = found + 1;
        }
        assert.equal(matched.size, strip, '每个条带采样恰好命中一次');
        // 未命中采样（帽 / 扇形）必须零长于某个已命中的条带采样点（同位置同宽度）
        for (let s = 0; s < round.sampleCount; s++) {
            if (matched.has(s)) continue;
            const twin = [...matched].some(m =>
                Math.abs(round.positions[s * 4] - round.positions[m * 4]) <= 1e-4
                && Math.abs(round.positions[s * 4 + 1] - round.positions[m * 4 + 1]) <= 1e-4
                && Math.abs(round.lineWidths[s * 2] - round.lineWidths[m * 2]) <= 1e-4);
            assert.ok(twin, `插入采样 ${s} 应零长于某个条带采样点`);
        }
        assertBufferShape(round);
    });

    test('跳过不破坏覆盖单调性：round ⊆ 断言仍成立（圆头 ⊇ 平头，网格 0 回归）', () => {
        // 抖动 + 折点混合：部分顶点跳过、部分保留 → 覆盖仍单增不回归
        const pts = [
            { fromX: 0, fromY: 0, toX: 5, toY: 0.003 },
            { fromX: 5, fromY: 0.003, toX: 10, toY: 0 },
            { fromX: 10, fromY: 0, toX: 16, toY: 6 },   // 31° 折点（保留扇形）
            { fromX: 16, fromY: 6, toX: 21, toY: 6.003 },
            { fromX: 21, fromY: 6.003, toX: 26, toY: 6 },
        ];
        const bevel = build_stroke_geometry([makeStroke(pts)], { lineJoin: 'bevel', lineCap: 'round' }).draw;
        const round = build_stroke_geometry([makeStroke(pts)], { lineJoin: 'round', lineCap: 'round' }).draw;
        assert.ok(round.sampleCount > bevel.sampleCount, '折点处仍有扇形');
        assert.ok(round.sampleCount < bevel.sampleCount + 2 * K + 200, '近平直顶点已跳过（非全插）');
        const ft = worldTriangles(bevel), rt = worldTriangles(round);
        let regress = 0;
        for (let x = -6; x <= 32; x += 0.25) {
            for (let y = -8; y <= 12; y += 0.25) {
                if (isCovered(ft, { x, y }) && !isCovered(rt, { x, y })) regress++;
            }
        }
        assert.equal(regress, 0, '圆头结果必须仍包含平头全部覆盖');
    });

    test('AA 论证：跳过判据的缺口深度/面积上界远小于 1px AA 容差', () => {
        // 缺口 ⊆ 外楔形扇区；缺口内任意点到已覆盖几何（拐点→扇形顶点弦）的
        // 垂直距离 ≤ r·sin(sweep/2) ≤ r·sweep/2，面积 ≤ 扇区面积 sweep·r²/2。
        const T = 0.01; // JOIN_MIN_GAP_AREA
        let maxDepth = 0, maxSector = 0, maxDepthNormal = 0, maxSectorNormal = 0;
        for (const r of [0.057, 0.08, 0.1, 0.15, 0.2, 0.3, 0.5, 0.7, 1, 1.5, 2, 3, 5, 8, 12, 20, 32, 50, 64]) {
            const sweep = Math.min((2 * T) / (r * r), Math.PI * 2 - 1e-6);
            const depth = r * Math.sin(sweep / 2);       // 缺口深度上界（解析）
            const sector = sweep * r * r * 0.5;          // 缺口面积上界（= 判据值）
            maxDepth = Math.max(maxDepth, depth);
            maxSector = Math.max(maxSector, sector);
            if (r >= 0.5) {
                maxDepthNormal = Math.max(maxDepthNormal, depth);
                maxSectorNormal = Math.max(maxSectorNormal, sector);
            }
        }
        // 发丝线（w≈0.12px，整笔已亚像素）最坏：深度 ≈0.085px、面积 = 0.01px²
        assert.ok(maxDepth < 0.09, `缺口深度上界应 < 0.09px（1px AA 的 1/11），实测 ${maxDepth.toFixed(4)}`);
        assert.ok(maxSector <= 0.01 + 1e-12, '缺口面积上界即判据值 0.01px²');
        // 常规笔画（r≥0.5px 即 w≥1px）：深度 ≤0.02px、面积 ≤0.01px²
        assert.ok(maxDepthNormal < 0.021, `常规笔画深度上界应 < 0.021px，实测 ${maxDepthNormal.toFixed(4)}`);
        // 实测（报告同源 fixture）：真实微抖笔画（8 细分采样后）的缺口深度 ~1e-4px
        // 量级，比解析上界再紧两个量级——判据在真实数据上几乎不损失任何覆盖
        const jitterNodes = Array.from({ length: 12 }, (_, i) => ({
            x: i * 5, y: 0.01 * Math.sin(i * 0.7),
        }));
        const jitterStrip = sample_ribbon_points(jitterNodes, new Array(11).fill(10), { tail: false });
        let realDepth = 0, realSector = 0;
        for (const s of joinSweeps(jitterStrip)) {
            realDepth = Math.max(realDepth, 5 * Math.sin(s.sweep / 2));
            realSector = Math.max(realSector, s.sector);
        }
        assert.ok(realSector < 0.01, `fixture 自证：真实最大扇区 ${realSector.toExponential(2)}px² < 0.01`);
        assert.ok(realDepth < 2e-3, `真实微抖缺口深度应 < 2e-3px，实测 ${realDepth.toExponential(2)}`);
    });
});
// ==================== R2 — 几何性能优化等价性（逐位 / 逐字节） ====================

/**
 * R2 优化的等价性证明（「效果完全一致」的验收）：
 *  - 帽扇形 sin/cos 查表：表值必须与「同一表达式直接调用 Math.cos/Math.sin」
 *    逐位相同（差异 0，不是 ≤1ulp）——用 Float32 位模式断言；
 *  - 边侧 / 索引模式表（TypedArray.set）与颜色 fill：与「逐元素写」的参考实现
 *    逐字节一致；
 *  - 两趟「计数 + 直接发射进合并 buffer」：与「逐笔独立 build 后手动合并」的
 *    参考结果逐字节一致（含每笔边界少 1 个 quad 的索引恒等式）。
 * 基准 / 分配指标见 tests/canvas/wgpu/wgpu-geometry-perf.test.js。
 */
describe('R2 — 几何性能优化等价性（位模式级）', () => {
    /** Float32Array 的位模式（Uint32 视图），用于逐位比较 */
    const bitsOf = (arr) => new Uint32Array(arr.buffer, arr.byteOffset, arr.length);

    /** 参考实现：按优化前的写法逐元素生成一条 cap 的采样序列（位置 / 法线 / 宽度） */
    function referenceRoundCap(points, colorU32, K) {
        const n = points.length;
        // 法线（与实现同算法：中心差分，退化回退 (1,0)）
        const cnx = new Array(n), cny = new Array(n);
        for (let i = 0; i < n; i++) {
            let dx, dy;
            if (n < 2) { dx = 1; dy = 0; }
            else if (i === 0) { dx = points[1].x - points[0].x; dy = points[1].y - points[0].y; }
            else if (i === n - 1) { dx = points[i].x - points[i - 1].x; dy = points[i].y - points[i - 1].y; }
            else { dx = points[i + 1].x - points[i - 1].x; dy = points[i + 1].y - points[i - 1].y; }
            const l2 = dx * dx + dy * dy;
            let tx, ty;
            if (!Number.isFinite(l2) || l2 < 1e-12) { tx = 1; ty = 0; }
            else { const inv = 1 / Math.sqrt(l2); tx = dx * inv; ty = dy * inv; }
            cnx[i] = -ty; cny[i] = tx;
        }
        const step = Math.PI / K;
        const samples = [];
        for (let j = K; j >= 1; j--) {
            const c = Math.cos(j * step), s = Math.sin(j * step);
            samples.push({
                x: points[0].x, y: points[0].y, w: points[0].w,
                nx: cnx[0] * c - cny[0] * s, ny: cnx[0] * s + cny[0] * c,
            });
        }
        for (let i = 0; i < n; i++) {
            samples.push({ x: points[i].x, y: points[i].y, w: points[i].w, nx: cnx[i], ny: cny[i] });
        }
        for (let j = 1; j <= K; j++) {
            const c = Math.cos(-j * step), s = Math.sin(-j * step);
            samples.push({
                x: points[n - 1].x, y: points[n - 1].y, w: points[n - 1].w,
                nx: cnx[n - 1] * c - cny[n - 1] * s, ny: cnx[n - 1] * s + cny[n - 1] * c,
            });
        }
        // 顶点 / 索引发射（逐元素写法 = 优化前的实现）
        const total = samples.length;
        const positions = new Float32Array(total * 4), normals = new Float32Array(total * 4);
        const lineWidths = new Float32Array(total * 2), sides = new Float32Array(total * 2);
        const colors = new Uint32Array(total * 2), indices = new Uint32Array((total - 1) * 6);
        for (let i = 0; i < total; i++) {
            positions[i * 4] = samples[i].x; positions[i * 4 + 1] = samples[i].y;
            positions[i * 4 + 2] = samples[i].x; positions[i * 4 + 3] = samples[i].y;
            normals[i * 4] = samples[i].nx; normals[i * 4 + 1] = samples[i].ny;
            normals[i * 4 + 2] = samples[i].nx; normals[i * 4 + 3] = samples[i].ny;
            lineWidths[i * 2] = samples[i].w; lineWidths[i * 2 + 1] = samples[i].w;
            sides[i * 2] = -1; sides[i * 2 + 1] = 1;
            colors[i * 2] = colorU32; colors[i * 2 + 1] = colorU32;
        }
        let idx = 0;
        for (let i = 0; i < total - 1; i++) {
            const a = i * 2;
            indices[idx++] = a; indices[idx++] = a + 1; indices[idx++] = a + 2;
            indices[idx++] = a + 1; indices[idx++] = a + 3; indices[idx++] = a + 2;
        }
        return { positions, normals, lineWidths, sides, colors, indices, sampleCount: total };
    }

    test('帽扇形查表 + 模式表（set/fill）K=1..64 与逐元素参考实现逐位一致', () => {
        // 覆盖：水平笔画（法线常量）、斜笔画（法线含无理数分量）、退化笔画（重复点）
        const fixtures = [
            [{ x: 0, y: 0, w: 10 }, { x: 100, y: 0, w: 10 }],
            [{ x: 3, y: 7, w: 6.5 }, { x: 90, y: 21.25, w: 6.5 }],
            [{ x: -17.5, y: 4, w: 0.4 }, { x: 2.25, y: -30, w: 0.4 }],
        ];
        for (const pts of fixtures) {
            for (let K = 1; K <= 64; K++) {
                const mine = expand_triangle_strip(pts, 0xdeadbeef, { lineCap: 'round', lineJoin: 'bevel', capSegments: K });
                const ref = referenceRoundCap(pts, 0xdeadbeef, K);
                assert.equal(mine.sampleCount, ref.sampleCount, `K=${K} 采样数`);
                for (const [k, v] of [['positions', ref.positions], ['normals', ref.normals],
                    ['lineWidths', ref.lineWidths], ['sides', ref.sides], ['colors', ref.colors],
                    ['indices', ref.indices]]) {
                    assert.deepEqual(Array.from(mine[k]), Array.from(v), `${k} K=${K} 应逐字节一致`);
                }
            }
        }
    });

    test('端帽查表与直接 Math.cos/Math.sin 的 Float32 结果位模式相同（无 1ulp 妥协）', () => {
        // 直连断言「表 = 同一表达式」：位模式差必须为 0。端点法线按实现的同算法
        // （中心差分）算出，避免把测试自身的假设当成期望值。
        const pts = [{ x: 12.5, y: -3.25, w: 13 }, { x: 240, y: 77.5, w: 13 }];
        const dx = pts[1].x - pts[0].x, dy = pts[1].y - pts[0].y;
        const inv = 1 / Math.sqrt(dx * dx + dy * dy);
        const n0 = { x: -(dy * inv), y: dx * inv };   // 法线 = (-t.y, t.x)
        for (const K of [1, 2, 3, 12, 17, 64]) {
            const g = expand_triangle_strip(pts, 0, { lineCap: 'round', capSegments: K });
            const step = Math.PI / K;
            for (let j = K; j >= 1; j--) {
                const s = K - j;  // 采样索引：起点帽为 0..K-1，j 递减 → 索引 K-j
                const c = Math.cos(j * step), sn = Math.sin(j * step);
                const nx = n0.x * c - n0.y * sn, ny = n0.x * sn + n0.y * c;
                const ua = bitsOf(g.normals);
                assert.equal(ua[s * 4], bitsOf(new Float32Array([nx]))[0], `起点帽 K=${K} j=${j} 法线 x 位模式`);
                assert.equal(ua[s * 4 + 1], bitsOf(new Float32Array([ny]))[0], `起点帽 K=${K} j=${j} 法线 y 位模式`);
            }
        }
    });

    test('两趟计数+直接发射 ≡ 逐笔独立 build 后手动合并（合并组逐字节一致）', () => {
        const strokes = [
            makeStroke(HORIZONTAL(3)),
            { type: 'erase', eraserSize: 30, points: HORIZONTAL(4) },
            makeStroke(HORIZONTAL(5, 40), { color: '#e74c3c' }),
            { type: 'erase', eraserSize: 12, points: HORIZONTAL(2) },
            // 带真实拐角的笔画（0→+x→+y 阶梯），驱动 join 扇形与帽同时出现
            makeStroke(Array.from({ length: 6 }, (_, i) => ({
                fromX: i % 2 === 0 ? i * 7 : i * 7, fromY: i % 2 === 0 ? 0 : 7 * Math.floor(i / 2),
                toX: i % 2 === 0 ? i * 7 + 7 : i * 7, toY: i % 2 === 0 ? 7 * (Math.floor(i / 2) + 1) : 7 * Math.floor(i / 2),
            })), { color: '#9b59b6' }),
        ];
        const opts = { lineCap: 'round', lineJoin: 'round' };
        const merged = build_stroke_geometry(strokes, opts);

        // 参考：旧结构 —— 逐笔 build（单笔即一个 group）再按相同顺序合并
        const refDraw = [], refErase = [];
        for (const st of strokes) {
            const one = build_stroke_geometry([st], opts);
            if (!one) continue;
            if (one.draw) refDraw.push(one.draw); else refErase.push(one.erase);
        }
        const concat = (groups) => {
            if (groups.length === 0) return null;
            const samples = groups.reduce((a, g) => a + g.sampleCount, 0);
            const idxTotal = groups.reduce((a, g) => a + g.indexCount, 0);
            const positions = new Float32Array(samples * 4), normals = new Float32Array(samples * 4);
            const lineWidths = new Float32Array(samples * 2), sides = new Float32Array(samples * 2);
            const colors = new Uint32Array(samples * 2), indices = new Uint32Array(idxTotal);
            let vOff = 0, iOff = 0;
            for (const g of groups) {
                positions.set(g.positions, vOff * 2);
                normals.set(g.normals, vOff * 2);
                lineWidths.set(g.lineWidths, vOff);
                sides.set(g.sides, vOff);
                colors.set(g.colors, vOff);
                for (let i = 0; i < g.indexCount; i++) indices[iOff + i] = g.indices[i] + vOff;
                vOff += g.vertexCount;
                iOff += g.indexCount;
            }
            return {
                positions, normals, lineWidths, sides, colors, indices,
                sampleCount: samples, vertexCount: vOff, indexCount: iOff,
                eraserSizes: groups.map(g => g.eraserSize),
            };
        };
        const refD = concat(refDraw);
        const refE = concat(refErase);

        for (const [mine, ref, label] of [[merged.draw, refD, 'draw'], [merged.erase, refE, 'erase']]) {
            if (!ref) { assert.equal(mine, null, `${label}: 应同为 null`); continue; }
            assert.ok(mine, `${label}: 应有合并组`);
            assert.equal(mine.sampleCount, ref.sampleCount, `${label}: 采样数`);
            assert.equal(mine.vertexCount, ref.vertexCount, `${label}: 顶点数`);
            assert.equal(mine.indexCount, ref.indexCount, `${label}: 索引数（每笔边界少 1 个 quad）`);
            for (const k of ['positions', 'normals', 'lineWidths', 'sides', 'colors', 'indices']) {
                assert.equal(mine[k].length, ref[k].length, `${label}.${k} 长度`);
                assert.deepEqual(Array.from(mine[k]), Array.from(ref[k]), `${label}.${k} 应逐字节一致`);
            }
            if (label === 'erase') {
                assert.deepEqual(mine.eraserSizes, ref.eraserSizes, '擦除组 eraserSizes 逐笔一致');
                assert.equal(mine.eraserSize, Math.max(...ref.eraserSizes), 'eraserSize = 逐笔最大值');
            }
        }
        // 交叉验证：逐笔边界处确实少 1 个 quad（索引恒等式）
        assert.equal(merged.draw.indexCount,
            (merged.draw.sampleCount - merged.draw.strokeCount) * 6, 'draw 组索引 = (采样数 - 笔数) × 6');
        assert.equal(merged.erase.indexCount,
            (merged.erase.sampleCount - merged.erase.strokeCount) * 6, 'erase 组索引 = (采样数 - 笔数) × 6');
    });

    test('空 / 全无效笔画：分组与 total 汇总语义不变', () => {
        const none = build_stroke_geometry([null, { type: 'draw', points: [] }, { points: null }]);
        assert.equal(none, null);
        const onlyErase = build_stroke_geometry([{ type: 'erase', eraserSize: 20, points: HORIZONTAL(2) }], { lineCap: 'round' });
        assert.equal(onlyErase.draw, null);
        assert.equal(onlyErase.erase.strokeCount, 1);
        assert.equal(onlyErase.total.strokes, 1);
        assert.equal(onlyErase.total.triangles, onlyErase.erase.triangleCount);
        assertBufferShape(onlyErase.erase);
    });
});


describe('ellipseStrokeEnabled (Canvas2D parity)', () => {
    const ellipseStroke = (extra = {}) => makeStroke([
        { fromX: 0, fromY: 0, toX: 10, toY: 0 },
        { fromX: 10, fromY: 0, toX: 20, toY: 2 },
        { fromX: 20, fromY: 2, toX: 30, toY: 0 },
    ], { lineWidth: 8, color: '#ff0000', ...extra });

    test('ellipseMode draw stroke produces geometry (non-null draw)', () => {
        const out = build_stroke_geometry([ellipseStroke()], { ellipseStrokeEnabled: true });
        assert.ok(out, 'result should not be null');
        assert.ok(out.draw, 'draw group should exist');
        assert.equal(out.erase, null);
        assert.ok(out.draw.vertexCount > 0);
        assert.ok(out.draw.indexCount > 0);
        assert.ok(out.draw.triangleCount > 0);
        assert.equal(out.draw.indexCount % 3, 0);
        assert.equal(out.draw.indexCount, out.draw.triangleCount * 3);
        for (let i = 0; i < out.draw.vertexCount; i++) {
            assert.equal(out.draw.sides[i], 0, 'side should be 0 for filled triangle');
            assert.equal(out.draw.normals[i * 2], 0, 'normal.x should be 0');
            assert.equal(out.draw.normals[i * 2 + 1], 0, 'normal.y should be 0');
        }
        assertAllFinite(out.draw.positions, 'positions');
        assertAllFinite(out.draw.lineWidths, 'lineWidths');
    });

    test('erase stroke ignores ellipseMode', () => {
        const erase = {
            type: 'erase',
            eraserSize: 20,
            points: [
                { fromX: 0, fromY: 0, toX: 10, toY: 0 },
                { fromX: 10, fromY: 0, toX: 20, toY: 0 },
            ],
        };
        const out = build_stroke_geometry([erase], { ellipseStrokeEnabled: true });
        assert.ok(out, 'result should not be null');
        assert.ok(out.erase, 'erase group should exist');
        assert.equal(out.draw, null);
        let hasNonZeroSide = false;
        for (let i = 0; i < out.erase.sides.length; i++) {
            if (out.erase.sides[i] !== 0) { hasNonZeroSide = true; break; }
        }
        assert.ok(hasNonZeroSide, 'erase should use strip path (non-zero sides present)');
        assertBufferShape(out.erase);
    });

    test('single-node produces circle-like geometry', () => {
        // Single-point dot: zero-length segment with valid coords/width.
        const dot = makeStroke([{ fromX: 5, fromY: 7, toX: 5, toY: 7 }], { lineWidth: 6, color: '#00ff00' });
        const out = build_stroke_geometry([dot], { ellipseStrokeEnabled: true });
        assert.ok(out && out.draw, 'single-node dot should produce draw geometry');
        assert.ok(out.draw.triangleCount > 0);
        for (let i = 0; i < out.draw.vertexCount; i++) {
            assert.equal(out.draw.sides[i], 0);
            assert.equal(out.draw.normals[i * 2], 0);
            assert.equal(out.draw.normals[i * 2 + 1], 0);
        }
        // Circle-like: vertices should be within radius of center.
        let maxR = 0;
        for (let i = 0; i < out.draw.vertexCount; i++) {
            const dx = out.draw.positions[i * 2] - 5;
            const dy = out.draw.positions[i * 2 + 1] - 7;
            maxR = Math.max(maxR, Math.hypot(dx, dy));
        }
        assert.ok(maxR <= 3.5, 'circle radius should be within half lineWidth');
        assert.ok(maxR > 0, 'circle should have non-zero extent');
    });

    test('degenerate all-filtered/zero-length returns null/no crash', () => {
        // All invalid (NaN/Inf/undefined) segments are filtered out.
        const bad = makeStroke([
            { fromX: NaN, fromY: 0, toX: 10, toY: 0 },
            { fromX: Infinity, fromY: 0, toX: 10, toY: 0 },
            { fromX: 0, fromY: undefined, toX: 10, toY: 0 },
        ], { lineWidth: 6 });
        const outBad = build_stroke_geometry([bad], { ellipseStrokeEnabled: true });
        assert.equal(outBad, null);

        // Zero-length degenerate segments (distinct but no valid quads, not a single dot) => null, no crash.
        const zero = makeStroke([
            { fromX: 0, fromY: 0, toX: 0, toY: 0 },
            { fromX: 0.1, fromY: 0, toX: 0.1, toY: 0 },
        ], { lineWidth: 0.5 });
        const outZero = build_stroke_geometry([zero], { ellipseStrokeEnabled: true });
        assert.equal(outZero, null);
    });
});
