/**
 * canvas/wgpu/wgpu-renderer.js — 圆头线帽 / 圆角连接的渲染器默认选项闭环测试
 *
 * 验收标准 5（選項貫通閉環）：lineCap / lineJoin 从 expand_triangle_strip /
 * build_stroke_geometry 一路贯通到 wgpu-renderer 的默认定点 'round'，且
 * renderOptions 可显式用 'butt' / 'bevel' 回退平直。
 *
 * 方法：fake GPU（tests/helpers/fake-gpu.js）驱动真实 create_wgpu_renderer，
 * 包裹 device.queue.writeBuffer 捕获上传数据，与几何层 build_stroke_geometry
 * 的输出逐字节对比——既证明默认选项已下发，也证明上传未被渲染层改动。
 */
import { test, describe } from 'node:test';
import assert from 'node:assert/strict';
import { installBrowserEnv, installNavigator } from '../../helpers/env.js';
import '../../helpers/browser-prelude.js'; // 必须早于被测模块安装 window
import { createFakeAnnotationCanvas, createFakeGpu } from '../../helpers/fake-gpu.js';
import { build_stroke_geometry } from '../../../src/modules/canvas/wgpu/wgpu-stroke-geometry.js';
import { create_wgpu_renderer } from '../../../src/modules/canvas/wgpu/wgpu-renderer.js';

installBrowserEnv(); // window = globalThis

const HLINE = (n, step = 10) => Array.from({ length: n }, (_, i) => ({
    fromX: i * step, fromY: 0, toX: (i + 1) * step, toY: 0,
}));
const drawStroke = (points, extra = {}) => ({ type: 'draw', color: '#3498db', points, lineWidth: 10, ...extra });
const CORNER_STROKE = drawStroke([
    { fromX: 0, fromY: 0, toX: 10, toY: 0 },
    { fromX: 10, fromY: 0, toX: 20, toY: 10 },
]);

/** 装配 fake GPU + navigator.gpu + webgpu canvas，返回 renderer / 上传捕获 / 提交日志 */
function setupRenderer() {
    const fake = createFakeGpu();
    installNavigator({ gpu: fake.gpu });
    const canvas = createFakeAnnotationCanvas('webgpu', fake.log);
    const renderer = create_wgpu_renderer(canvas);
    renderer.resize(120, 60, 1);
    const uploads = [];
    const origWrite = fake.device.queue.writeBuffer.bind(fake.device.queue);
    fake.device.queue.writeBuffer = (buf, offset, data) => {
        uploads.push({ label: buf.label, offset, data });
        return origWrite(buf, offset, data);
    };
    return { fake, canvas, renderer, uploads };
}

/** 取某一组（draw / erase）上传的 buffer 数据（同名多次上传取最后一次） */
function readGroup(uploads, prefix) {
    const last = (name) => {
        for (let i = uploads.length - 1; i >= 0; i--) {
            if (uploads[i].label === `wgpu-annotation-${prefix}-${name}`) return uploads[i].data;
        }
        return null;
    };
    return {
        positions: last('positions'), normals: last('normals'),
        lineWidths: last('widths'), sides: last('sides'),   // buffer 名为 -widths（非 -lineWidths）
        colors: last('colors'), indices: last('indices'),
    };
}

/** 上传组与几何层 group 逐字节对比（单笔 / 合并均适用：合并即拼接，字节一致） */
function assertGroupEquals(uploaded, expected, label) {
    assert.ok(uploaded.positions, `${label}: 应有 positions 上传`);
    assert.deepEqual(Array.from(uploaded.positions), Array.from(expected.positions), `${label} positions`);
    assert.deepEqual(Array.from(uploaded.normals), Array.from(expected.normals), `${label} normals`);
    assert.deepEqual(Array.from(uploaded.lineWidths), Array.from(expected.lineWidths), `${label} lineWidths`);
    assert.deepEqual(Array.from(uploaded.sides), Array.from(expected.sides), `${label} sides`);
    assert.deepEqual(Array.from(uploaded.colors), Array.from(expected.colors), `${label} colors`);
    assert.deepEqual(Array.from(uploaded.indices), Array.from(expected.indices), `${label} indices`);
}

/** 顶点世界坐标（模拟顶点着色器展开，dpr = scale = 1） */
function stripWorld(positions, normals, lineWidths, sides, vi) {
    const x = positions[vi * 2], y = positions[vi * 2 + 1];
    const nx = normals[vi * 2], ny = normals[vi * 2 + 1];
    const half = lineWidths[vi] * 0.5 * sides[vi];
    return { x: x + nx * half, y: y + ny * half };
}

describe('renderer 默认定点 round — 選項貫通閉環', () => {
    test('render_strokes() 无几何选项 → 上传几何 == 几何层 round 结果（逐字节）', async () => {
        const { renderer, uploads } = setupRenderer();
        const strokes = [drawStroke(HLINE(3))];
        assert.equal(await renderer.render_strokes(strokes), true);

        const up = readGroup(uploads, 'draw');
        const round = build_stroke_geometry(strokes, { lineCap: 'round', lineJoin: 'round' }).draw;
        assertGroupEquals(up, round, '默认 round');

        // 与平直几何确实不同：两端各追加 K=12 个帽采样
        const flat = build_stroke_geometry(strokes, { lineCap: 'butt', lineJoin: 'bevel' }).draw;
        assert.equal(up.positions.length / 4, flat.sampleCount + 24, '两端各 12 段帽');
        assert.notDeepEqual(Array.from(up.positions), Array.from(flat.positions));

        // last_frame 统计与几何一致
        assert.equal(renderer.last_frame.triangles, round.triangleCount);
        assert.equal(renderer.last_frame.vertices, round.vertexCount);
        assert.equal(renderer.last_frame.drawCalls, 1);
    });

    test('render_strokes() 无几何选项 → 帽幾何在真实上传 buffer 中可见（半径 = 端点半宽）', async () => {
        const { renderer, uploads } = setupRenderer();
        // pen-off 常量路径：条带止于末段中点（既有行为，被 8N+1 采样数测试锁定）
        // → 终点帽圆心 = 末段中点 (15,0)；起点帽圆心 = 首节点 (0,0)
        await renderer.render_strokes([drawStroke(HLINE(2), { lineWidth: 10 })]);
        const up = readGroup(uploads, 'draw');
        const K = 12;
        const sampleCount = up.positions.length / 4;
        assert.equal(sampleCount, 17 + 2 * K, '常量路径 1+8N + 两端帽');
        for (let s = 0; s < K; s++) {
            for (let v = 0; v < 2; v++) {
                const w = stripWorld(up.positions, up.normals, up.lineWidths, up.sides, s * 2 + v);
                assert.ok(Math.abs(Math.hypot(w.x, w.y) - 5) <= 1e-4, `起点帽顶点距起点应为 5，实际 ${Math.hypot(w.x, w.y)}`);
            }
        }
        for (let s = sampleCount - K; s < sampleCount; s++) {
            for (let v = 0; v < 2; v++) {
                const w = stripWorld(up.positions, up.normals, up.lineWidths, up.sides, s * 2 + v);
                assert.ok(Math.abs(Math.hypot(w.x - 15, w.y) - 5) <= 1e-4, '常量路径终点帽圆心 = 末段中点 (15,0)，半径 5');
            }
        }
        // 索引不越界（与几何层索引集一致）
        for (let i = 0; i < up.indices.length; i++) {
            assert.ok(up.indices[i] < up.positions.length / 2, `索引 ${i} 越界`);
        }
    });

    test('tessellator 路径（penEffectMode=full）→ 终点帽落在末节点（与 Canvas2D 收尾一致）', async () => {
        const { renderer, uploads } = setupRenderer();
        const strokes = [drawStroke(HLINE(2), { lineWidth: 10, storedWidths: [10, 10] })];
        await renderer.render_strokes(strokes, { penEffectMode: 'full' });
        const up = readGroup(uploads, 'draw');
        const expected = build_stroke_geometry(strokes, { penEffectMode: 'full', lineCap: 'round', lineJoin: 'round' }).draw;
        assertGroupEquals(up, expected, 'tessellator round');
        const K = 12;
        const sampleCount = up.positions.length / 4;
        assert.equal(sampleCount, 8 * 2 + 5 + 2 * K, 'tessellator 路径带 4 步收尾 + 两端帽');
        // 终点帽圆心 = 末节点 (20,0)（条带收尾步抵达线段终点，帽随之落在节点上）
        for (let s = sampleCount - K; s < sampleCount; s++) {
            for (let v = 0; v < 2; v++) {
                const w = stripWorld(up.positions, up.normals, up.lineWidths, up.sides, s * 2 + v);
                assert.ok(Math.abs(Math.hypot(w.x - 20, w.y) - 5) <= 1e-4, 'tessellator 终点帽应落在末节点 (20,0)');
            }
        }
    });

    test('renderOptions lineJoin 默认定点 round：拐角笔画产生连接扇形', async () => {
        const { renderer, uploads } = setupRenderer();
        await renderer.render_strokes([CORNER_STROKE]);
        const up = readGroup(uploads, 'draw');
        const round = build_stroke_geometry([CORNER_STROKE], { lineCap: 'round', lineJoin: 'round' }).draw;
        const capsOnly = build_stroke_geometry([CORNER_STROKE], { lineCap: 'round', lineJoin: 'bevel' }).draw;
        assert.ok(round.sampleCount > capsOnly.sampleCount, 'round join 应有扇形增量');
        assert.equal(up.positions.length / 4, round.sampleCount);
        assertGroupEquals(up, round, '默认 round join');
    });

    test('renderOptions 显式 butt / bevel → 平直几何（可回退）', async () => {
        const { renderer, uploads } = setupRenderer();
        const strokes = [drawStroke(HLINE(3))];
        assert.equal(await renderer.render_strokes(strokes, { lineCap: 'butt', lineJoin: 'bevel' }), true);
        const up = readGroup(uploads, 'draw');
        const flat = build_stroke_geometry(strokes, { lineCap: 'butt', lineJoin: 'bevel' }).draw;
        assertGroupEquals(up, flat, 'butt/bevel 覆盖');
        assert.equal(up.positions.length / 4, 8 * 3 + 1, '无帽增量');
    });

    test('renderOptions 显式 undefined → 回落 round（展开不覆盖默认值）', async () => {
        const { renderer, uploads } = setupRenderer();
        const strokes = [drawStroke(HLINE(3))];
        await renderer.render_strokes(strokes, { lineCap: undefined, lineJoin: undefined });
        const up = readGroup(uploads, 'draw');
        const round = build_stroke_geometry(strokes, { lineCap: 'round', lineJoin: 'round' }).draw;
        assertGroupEquals(up, round, 'undefined 回落 round');
        assert.equal(up.positions.length / 4, 8 * 3 + 1 + 24);
    });

    test('renderOptions 显式 round / square 分别得到圆头 / 平直', async () => {
        const { renderer, uploads } = setupRenderer();
        const strokes = [drawStroke(HLINE(3))];
        await renderer.render_strokes(strokes, { lineCap: 'round', lineJoin: 'round' });
        const r1 = readGroup(uploads, 'draw').positions.length / 4;
        await renderer.render_strokes(strokes, { lineCap: 'square', lineJoin: 'miter' });
        const r2 = readGroup(uploads, 'draw').positions.length / 4;
        assert.equal(r1, 8 * 3 + 1 + 24, '显式 round → 两端帽');
        assert.equal(r2, 8 * 3 + 1, 'square / miter 非 round → 平直');
    });

    test('erase 组同样获得 round 帽（erase-* buffer，半径 = eraserSize/2）', async () => {
        const { renderer, uploads } = setupRenderer();
        const strokes = [{ type: 'erase', eraserSize: 30, points: HLINE(2) }];
        await renderer.render_strokes(strokes);
        const up = readGroup(uploads, 'erase');
        const expected = build_stroke_geometry(strokes, { lineCap: 'round', lineJoin: 'round' }).erase;
        assertGroupEquals(up, expected, 'erase round');
        const K = 12;
        for (let s = 0; s < K; s++) {
            for (let v = 0; v < 2; v++) {
                const w = stripWorld(up.positions, up.normals, up.lineWidths, up.sides, s * 2 + v);
                assert.ok(Math.abs(Math.hypot(w.x, w.y) - 15) <= 1e-4, '擦除帽半径 = eraserSize/2 = 15');
            }
        }
    });

    test('多 stroke 合并 + draw/erase 同帧：上传 == 几何层合并结果', async () => {
        const { renderer, uploads } = setupRenderer();
        const strokes = [
            drawStroke(HLINE(2)),
            { type: 'erase', eraserSize: 20, points: HLINE(3, 40) },
            drawStroke(HLINE(2, 80)),
        ];
        assert.equal(await renderer.render_strokes(strokes), true);
        const geo = build_stroke_geometry(strokes, { lineCap: 'round', lineJoin: 'round' });
        assertGroupEquals(readGroup(uploads, 'draw'), geo.draw, 'draw 合并');
        assertGroupEquals(readGroup(uploads, 'erase'), geo.erase, 'erase 合并');
        assert.equal(renderer.last_frame.drawCalls, 1);
        assert.equal(renderer.last_frame.eraseCalls, 1);
        assert.equal(renderer.last_frame.compositeCalls, 1);
    });

    test('顶点槽位 / 索引格式不随圆头改变（未新增顶点语义）', async () => {
        const { fake, renderer } = setupRenderer();
        const strokes = [drawStroke(HLINE(2))];
        await renderer.render_strokes(strokes);
        const expected = build_stroke_geometry(strokes, { lineCap: 'round', lineJoin: 'round' }).draw;

        // 5 个顶点 buffer 按固定槽位 0..4 绑定，索引格式仍为 uint32
        const vb = fake.log.filter(e => e[0] === 'setVertexBuffer').slice(0, 5).map(e => [e[1], e[2]]);
        assert.deepEqual(vb, [
            [0, 'wgpu-annotation-draw-positions'], [1, 'wgpu-annotation-draw-normals'],
            [2, 'wgpu-annotation-draw-widths'], [3, 'wgpu-annotation-draw-sides'],
            [4, 'wgpu-annotation-draw-colors'],
        ], '顶点布局须与既有 5 buffer 语义一致');
        const ib = fake.log.find(e => e[0] === 'setIndexBuffer');
        assert.deepEqual([ib[1], ib[2]], ['wgpu-annotation-draw-indices', 'uint32']);
        const di = fake.log.find(e => e[0] === 'drawIndexed');
        assert.equal(di[1], expected.indexCount, 'drawIndexed 数量 = 帽几何索引数');
        // 每采样点仍为 2 顶点（帽不改变顶点格式）
        assert.equal(expected.positions.length, expected.sampleCount * 4);
        assert.equal(expected.normals.length, expected.sampleCount * 4);
        assert.equal(expected.lineWidths.length, expected.sampleCount * 2);
    });

    test('uniform / scale / offset 透传不受几何选项影响', async () => {
        const { renderer, uploads } = setupRenderer();
        const strokes = [drawStroke(HLINE(2))];
        await renderer.render_strokes(strokes, { scale: 2, offsetX: 7, offsetY: 9 });
        const uni = uploads.filter(u => u.label === 'wgpu-annotation-uniform').pop();
        assert.deepEqual(Array.from(uni.data), [120, 60, 1, 2, 7, 9, 0, 0], 'resolution/dpr/scale/offset 透传');
        // 同时几何仍是圆头（几何选项与变换选项互不干扰）
        assert.equal(readGroup(uploads, 'draw').positions.length / 4, 17 + 24);
    });

    test('空 strokes：不上传任何 buffer 且返回 true', async () => {
        const { renderer, uploads } = setupRenderer();
        assert.equal(await renderer.render_strokes([]), true);
        assert.equal(await renderer.render_strokes(null), true);
        assert.equal(uploads.length, 0, '空历史不得上传');
        assert.equal(renderer.last_frame.triangles, 0);
        assert.equal(renderer.last_frame.drawCalls, 0);
    });

    test('跨帧复用：第二帧同输入得到同样的圆头上传（buffer 复用不错乱）', async () => {
        const { renderer, uploads } = setupRenderer();
        const strokes = [drawStroke(HLINE(3)), CORNER_STROKE];
        assert.equal(await renderer.render_strokes(strokes), true);
        const first = Array.from(readGroup(uploads, 'draw').positions);
        assert.equal(await renderer.render_strokes(strokes), true);
        const second = Array.from(readGroup(uploads, 'draw').positions);
        assert.deepEqual(second, first, '同输入第二帧上传应一致');
        assert.equal(second.length / 4, build_stroke_geometry(strokes, { lineCap: 'round', lineJoin: 'round' }).draw.sampleCount);
    });
});

describe('renderer 不可用路径（圆头改动不影响回退语义）', () => {
    test('navigator.gpu 缺失 → available=false 且 render_strokes 返回 false', async () => {
        installNavigator(); // 无 gpu 的桩
        const canvas = createFakeAnnotationCanvas('webgpu', []);
        const renderer = create_wgpu_renderer(canvas);
        assert.equal(renderer.available, false);
        assert.equal(renderer.ready, false);
        assert.ok(renderer.reason.includes('navigator.gpu'));
        assert.equal(await renderer.render_strokes([drawStroke(HLINE(2))], { lineCap: 'round' }), false);
    });

    test('canvas 不可用（无 getContext）→ available=false 不抛错', async () => {
        const fake = createFakeGpu();
        installNavigator({ gpu: fake.gpu });
        const renderer = create_wgpu_renderer(null);
        assert.equal(renderer.available, false);
        assert.equal(await renderer.render_strokes([drawStroke(HLINE(2))]), false);
    });
});