/**
 * canvas/wgpu — 圆头线帽 / 圆角连接的端到端提交层测试（fake GPU）
 *
 * 分工（避免与 wgpu-stroke-caps.test.js 重复）：该文件已用 fake GPU 证明
 * renderer 默认下发 round、上传与几何层逐字节一致、renderOptions 可回退平直。
 * 本文件只补它未覆盖的面：
 *
 *  1. 管线分组（pass 记录级）：draw / erase 各自的 setPipeline 顺序、
 *     每组的 drawIndexed 索引数、buffer 名按组前缀隔离、顶点槽位绑定；
 *  2. round join 扇形上传的内容级验证：与几何层逐元素一致、扇形是零长采样
 *     （不引入条带之外的新位置）、扇形后接拐角采样副本；
 *  3. 平滑曲线 + round join 的已知代价（审计发现）：tessellator 拍平后每个
 *     采样都是极小拐角 → 逐点补零长扇形，曲线笔画采样数放大于直线，覆盖仍单增；
 *  4. 离屏累积语义：重绘 loadOp=load 保留既有笔迹，同等规模几何不重建 buffer /
 *     离屏纹理（无重发式重建）；
 *  5. 异常笔画（NaN / 重复点 / 单点 / 零宽 / 混合无效项）经渲染入口不抛错、
 *     上传数据全有限；
 *  6. erase + 帽双绘 AA 衰减的 CPU 数值模型（模块头自述的已知代价）：
 *     双绘增量有界（≤0.5）、局限于 AA 过渡带、笔画主体恒零、量级可复现。
 */
import { test, describe, beforeEach } from 'node:test';
import assert from 'node:assert/strict';
import { installBrowserEnv, installNavigator } from '../../helpers/env.js';
import { createFakeAnnotationCanvas, createFakeGpu } from '../../helpers/fake-gpu.js';
import { create_wgpu_renderer } from '../../../src/modules/canvas/wgpu/wgpu-renderer.js';
import { build_stroke_geometry, expand_triangle_strip } from '../../../src/modules/canvas/wgpu/wgpu-stroke-geometry.js';

installBrowserEnv(); // window = globalThis；renderer / geometry 不依赖 DOM，但保持环境一致

const CAP_SEGMENTS = 12; // 几何层默认端帽细分数

// ==================== 测试替身与捕获 ====================

/** 水平笔画点序列（from/to 段） */
const HORIZONTAL = (n, step = 10, w = 20) => Array.from({ length: n }, (_, i) => ({
    fromX: i * step, fromY: 0, toX: (i + 1) * step, toY: 0, w,
}));

const drawStroke = (points, extra = {}) => ({ type: 'draw', color: '#e74c3c', lineWidth: 20, points, ...extra });
const eraseStroke = (points, extra = {}) => ({ type: 'erase', eraserSize: 20, points, ...extra });

/**
 * 捕获 queue.writeBuffer 的真实数据（fake 只记录 byteLength）
 * @returns {{uploads: Array<{label:string,offset:number,data:ArrayLike}>}}
 */
function captureUploads(fake) {
    const uploads = [];
    const original = fake.device.queue.writeBuffer.bind(fake.device.queue);
    fake.device.queue.writeBuffer = (buffer, offset, data) => {
        uploads.push({ label: buffer.label, offset, data });
        return original(buffer, offset, data);
    };
    return { uploads };
}

/**
 * 捕获 render pass 记录（管线 / 绑定 buffer / draw 计数）。
 * fake 的 beginRenderPass 返回的是关闭于内部 rec 的代理对象，rec 只在
 * encoder.finish() 的 __fakeCommands 里暴露 → 包住 finish 取真实记录。
 */
function capturePasses(fake) {
    const records = [];
    const original = fake.device.createCommandEncoder.bind(fake.device);
    fake.device.createCommandEncoder = (desc) => {
        const encoder = original(desc);
        const originalFinish = encoder.finish.bind(encoder);
        encoder.finish = () => {
            const commands = originalFinish();
            if (commands && Array.isArray(commands.__fakeCommands)) records.push(...commands.__fakeCommands);
            return commands;
        };
        return encoder;
    };
    return records;
}

/** 装配一套可渲染环境：fake GPU + navigator + webgpu canvas */
function setup(options = {}) {
    const fake = createFakeGpu(options);
    const nav = installNavigator({ gpu: fake.gpu, devicePixelRatio: 1 });
    const canvas = createFakeAnnotationCanvas('webgpu', fake.log);
    const renderer = create_wgpu_renderer(canvas);
    renderer.resize(400, 200, 1);
    return { fake, canvas, renderer, restore: () => nav.restore() };
}

/** 取某一组（draw/erase）本次上传的 buffer 数据（label 前缀 wgpu-annotation-<prefix>-*） */
function uploaded(uploads, prefix) {
    const byLabel = new Map();
    const head = `wgpu-annotation-${prefix}`;
    for (const u of uploads) {
        if (u.label === head || u.label.startsWith(`${head}-`)) byLabel.set(u.label, u.data);
    }
    const pick = (suffix) => byLabel.get(`${head}${suffix}`);
    return {
        positions: pick('-positions'),
        normals: pick('-normals'),
        widths: pick('-widths'),
        sides: pick('-sides'),
        colors: pick('-colors'),
        indices: pick('-indices'),
    };
}

/** 解码上传后的顶点世界坐标（模拟顶点着色器展开，dpr = scale = 1） */
function worldFromUpload(bufs, vi) {
    const x = bufs.positions[vi * 2], y = bufs.positions[vi * 2 + 1];
    const nx = bufs.normals[vi * 2], ny = bufs.normals[vi * 2 + 1];
    const half = bufs.widths[vi] * 0.5 * bufs.sides[vi];
    return { x: x + nx * half, y: y + ny * half };
}

beforeEach(() => {
    globalThis.window.DRAW_CONFIG = { penColor: '#3498db', penWidth: 5, eraserSize: 20, penEffectMode: 'off' };
});

// ==================== 1. 管线分组（pass 记录级） ====================

describe('端到端管线分组 — draw / erase / composite', () => {
    test('draw + erase：两条 stroke 管线顺序提交，各自索引数与几何层一致', async () => {
        const { fake, renderer, restore } = setup();
        try {
            const passes = capturePasses(fake);
            const { uploads } = captureUploads(fake);
            const strokes = [drawStroke(HORIZONTAL(3)), eraseStroke(HORIZONTAL(2, 60))];
            assert.equal(await renderer.render_strokes(strokes, { scale: 1 }), true);

            const geo = build_stroke_geometry(strokes, { lineCap: 'round', lineJoin: 'round' });
            // 累积 pass：draw 管线 → erase 管线；合成 pass：composite 管线
            assert.equal(passes.length, 2, '累积 pass + 合成 pass');
            assert.deepEqual(passes[0].pipelines.map(p => p.label),
                ['wgpu-annotation-draw', 'wgpu-annotation-erase'], 'draw 先于 erase（组内一次 batch）');
            assert.deepEqual(passes[1].pipelines.map(p => p.label), ['wgpu-annotation-composite']);
            const indexed = passes[0].draws.filter(d => d.type === 'drawIndexed');
            assert.deepEqual(indexed.map(d => d.count), [geo.draw.indexCount, geo.erase.indexCount],
                '每组的索引绘制数 = 该组几何层索引数');
            assert.equal(passes[1].draws.length, 1);
            assert.equal(passes[1].draws[0].type, 'draw');
            assert.equal(passes[1].draws[0].count, 3, '合成为 3 顶点全屏三角形');
            assert.equal(renderer.last_frame.drawCalls, 1);
            assert.equal(renderer.last_frame.eraseCalls, 1);
            assert.equal(renderer.last_frame.vertices, geo.total.vertices);
            assert.equal(renderer.last_frame.triangles, geo.total.triangles);

            // buffer 按组前缀隔离，互不复用；顶点槽位 0..4 齐全，索引格式 uint32
            const labels = fake.device.buffers.map(b => b.label);
            for (const p of ['draw', 'erase']) {
                for (const s of ['positions', 'normals', 'widths', 'sides', 'colors', 'indices']) {
                    assert.ok(labels.includes(`wgpu-annotation-${p}-${s}`), `缺少 ${p}-${s} buffer`);
                }
            }
            const acc = passes[0];
            assert.deepEqual(Object.keys(acc.vertexBuffers).map(Number).sort((a, b) => a - b), [0, 1, 2, 3, 4]);
            assert.equal(acc.indexFormat, 'uint32');
            // 每组各自绑定自己的索引 buffer（draw → erase → 各自一次）
            const idxBufs = fake.log.filter(e => e[0] === 'setIndexBuffer');
            assert.deepEqual(idxBufs.map(e => e[1]),
                ['wgpu-annotation-draw-indices', 'wgpu-annotation-erase-indices']);
            assert.deepEqual(idxBufs.map(e => e[2]), ['uint32', 'uint32']);
        } finally { restore(); }
    });

    test('圆角连接扇形采样真实上传（预算 = 几何层、逐元素一致、零长不引入新位置）', async () => {
        const corner = [
            { fromX: 0, fromY: 0, toX: 40, toY: 0, w: 20 },
            { fromX: 40, fromY: 0, toX: 40, toY: 40, w: 20 },
        ];
        const strokes = [drawStroke(corner, { storedWidths: [20, 20] })];
        const withJoin = build_stroke_geometry(strokes, { lineCap: 'round', lineJoin: 'round' });
        const noJoin = build_stroke_geometry(strokes, { lineCap: 'round', lineJoin: 'bevel' });
        assert.ok(withJoin.draw.sampleCount > noJoin.draw.sampleCount, 'join 应追加扇形采样');

        // 两次独立运行：一次 round join（默认），一次显式 bevel 作基线
        const roundRun = setup();
        try {
            const { uploads } = captureUploads(roundRun.fake);
            await roundRun.renderer.render_strokes(strokes, { scale: 1 });
            const roundUp = uploaded(uploads, 'draw');

            const bevelRun = setup();
            try {
                const flatUploads = captureUploads(bevelRun.fake);
                await bevelRun.renderer.render_strokes(strokes, { scale: 1, lineJoin: 'bevel' });
                const bevelUp = uploaded(flatUploads.uploads, 'draw');

                // 提交预算 = 几何层预算（round / bevel 各自一致）
                assert.equal(roundUp.positions.byteLength, withJoin.draw.positions.byteLength);
                assert.equal(bevelUp.positions.byteLength, noJoin.draw.positions.byteLength);

                // 上传内容与几何层逐元素一致（提交层是几何层的忠实直通，无篡改/截断）
                for (let i = 0; i < withJoin.draw.positions.length; i++) {
                    assert.equal(roundUp.positions[i], withJoin.draw.positions[i], `positions[${i}]`);
                }
                for (let i = 0; i < withJoin.draw.normals.length; i++) {
                    assert.equal(roundUp.normals[i], withJoin.draw.normals[i], `normals[${i}]`);
                }
                for (let i = 0; i < withJoin.draw.indices.length; i++) {
                    assert.equal(roundUp.indices[i], withJoin.draw.indices[i], `indices[${i}]`);
                }

                // join 扇形是零长采样：round 的位置集合 ⊆ bevel 的位置集合（不引入新位置）
                const bevelPos = new Set();
                for (let s = 0; s < bevelUp.positions.length / 4; s++) {
                    bevelPos.add(`${bevelUp.positions[s * 4]},${bevelUp.positions[s * 4 + 1]}`);
                }
                let newPos = 0;
                for (let s = 0; s < roundUp.positions.length / 4; s++) {
                    const key = `${roundUp.positions[s * 4]},${roundUp.positions[s * 4 + 1]}`;
                    if (!bevelPos.has(key)) newPos++;
                }
                assert.equal(newPos, 0, 'join 扇形不得引入条带之外的新位置');
                // 增量全部来自零长扇形（数量差 = 额外采样数）
                assert.equal(roundUp.positions.length - bevelUp.positions.length,
                    (withJoin.draw.sampleCount - noJoin.draw.sampleCount) * 4);
            } finally { bevelRun.restore(); }
        } finally { roundRun.restore(); }
    });

    test('平滑曲线上 round join 的已知代价：按采样级拐角补扇形（采样数放大于直线，仍只增不改）', async () => {
        // 审计发现（非缺陷）：tessellator 把二次贝塞尔按 8 细分拍平后，每个相邻采样的
        // 切线都在缓慢转向 → 每个采样都是一个「极小拐角」→ round join 逐点补零长扇形。
        // 直线（扫掠=0）不补，故直线笔画与既有用例一致；曲线笔画采样数放大于直线。
        // 本用例锁定该现状（数量级）并验证覆盖仍单增不回归。
        const circle = Array.from({ length: 24 }, (_, i) => {
            const a0 = (i / 24) * Math.PI * 2, a1 = ((i + 1) / 24) * Math.PI * 2;
            return { fromX: Math.cos(a0) * 40, fromY: Math.sin(a0) * 40, toX: Math.cos(a1) * 40, toY: Math.sin(a1) * 40, w: 8 };
        });
        const strokes = [{ type: 'draw', color: '#000', lineWidth: 8, points: circle }];
        const round = build_stroke_geometry(strokes, { lineCap: 'round', lineJoin: 'round' });
        const bevel = build_stroke_geometry(strokes, { lineCap: 'round', lineJoin: 'bevel' });
        assert.ok(round.draw.sampleCount > bevel.draw.sampleCount * 2,
            `曲线 join 采样应显著放大于 bevel，实际 ${round.draw.sampleCount} vs ${bevel.draw.sampleCount}`);

        // 覆盖单调：圆头 ⊇ 平头（曲线工况下逐点验证，无一处回归）
        const flat = bevel.draw, rr = round.draw;
        const world = (g, vi) => {
            const x = g.positions[vi * 2], y = g.positions[vi * 2 + 1];
            const half = g.lineWidths[vi] * 0.5 * g.sides[vi];
            return { x: x + g.normals[vi * 2] * half, y: y + g.normals[vi * 2 + 1] * half };
        };
        const tris = (g) => {
            const out = [];
            for (let i = 0; i < g.indexCount; i += 3) out.push([world(g, g.indices[i]), world(g, g.indices[i + 1]), world(g, g.indices[i + 2])]);
            return out;
        };
        const inTri = (p, a, b, c) => {
            const s = (px, py, ax, ay, bx, by) => (px - bx) * (ay - by) - (ax - bx) * (py - by);
            const d1 = s(p.x, p.y, a.x, a.y, b.x, b.y), d2 = s(p.x, p.y, b.x, b.y, c.x, c.y), d3 = s(p.x, p.y, c.x, c.y, a.x, a.y);
            return !((d1 < 0 || d2 < 0 || d3 < 0) && (d1 > 0 || d2 > 0 || d3 > 0));
        };
        const ft = tris(flat), rt = tris(rr);
        const covered = (list, p) => list.some(t => inTri(p, t[0], t[1], t[2]));
        let regress = 0, samples = 0;
        for (let x = -50; x <= 50; x += 0.5) {
            for (let y = -50; y <= 50; y += 0.5) {
                samples++;
                if (covered(ft, { x, y }) && !covered(rt, { x, y })) regress++;
            }
        }
        assert.ok(samples > 10000, `网格样本应充足，实际 ${samples}`);
        assert.equal(regress, 0, '曲线 + round join 仍须只增不改');
    });
});

// ==================== 2. 离屏累积 ====================

describe('离屏累积 — 重绘保留既有笔迹', () => {
    test('第二帧 loadOp=load 且不重建 buffer / 离屏纹理（无重发式重建）', async () => {
        const { fake, renderer, restore } = setup();
        try {
            const passes = capturePasses(fake);
            const strokes = [drawStroke(HORIZONTAL(3))];
            await renderer.render_strokes(strokes, { scale: 1 });
            const buffersAfterFirst = fake.device.buffers.length;
            const texturesAfterFirst = fake.device.textures.length;
            assert.equal(passes[0].loadOp, 'clear', '首帧离屏纹理新建 → clear');

            await renderer.render_strokes(strokes, { scale: 1 });
            assert.equal(passes.length, 4, '两帧 × 双 pass');
            assert.equal(passes[2].loadOp, 'load', '第二帧累积 pass 必须 load（既有笔迹保留）');
            // 优化：增量脏区渲染时 present 也使用 load + scissor，只重合成脏区（避免全屏 clear+composite）
            assert.equal(passes[3].loadOp, 'load', '增量脏区帧：合成 pass 使用 load+scissor（非全屏 clear）');
            assert.ok(passes[3].scissors.length >= 1, '增量脏区帧：合成 pass 应设置 scissor');
            assert.equal(fake.device.buffers.length, buffersAfterFirst, '同等规模几何不得重建 buffer');
            assert.equal(fake.device.textures.length, texturesAfterFirst, '不得重建离屏纹理');
            assert.equal(fake.log.filter(e => e[0] === 'destroyBuffer').length, 0, '无 buffer 销毁');
            assert.equal(fake.log.filter(e => e[0] === 'destroyTexture').length, 0, '无纹理销毁');
            // 每帧仍是一次提交
            assert.equal(fake.log.filter(e => e[0] === 'submit').length, 2);
        } finally { restore(); }
    });

    test('空 strokes：不提交、不清空累积（保留上一帧）', async () => {
        const { fake, renderer, restore } = setup();
        try {
            await renderer.render_strokes([drawStroke(HORIZONTAL(2))], { scale: 1 });
            const submits = fake.log.filter(e => e[0] === 'submit').length;
            assert.equal(await renderer.render_strokes([], { scale: 1 }), true);
            assert.equal(await renderer.render_strokes(null, { scale: 1 }), true);
            assert.equal(fake.log.filter(e => e[0] === 'submit').length, submits, '空输入不得提交');
            assert.deepEqual(renderer.last_frame,
                { drawCalls: 0, eraseCalls: 0, compositeCalls: 0, triangles: 0, vertices: 0 });
        } finally { restore(); }
    });
});

// ==================== 3. 异常笔画经渲染入口 ====================

describe('端到端异常输入 — 不抛错且上传数据全有限', () => {
    const zoo = [
        { name: 'NaN 坐标', strokes: [drawStroke([
            { fromX: NaN, fromY: 0, toX: 10, toY: 0, w: 20 },
            { fromX: 10, fromY: 0, toX: NaN, toY: 0, w: 20 },
            { fromX: 20, fromY: 0, toX: 40, toY: 0, w: 20 },
        ])] },
        { name: '全重复点', strokes: [drawStroke(Array.from({ length: 4 }, () => ({ fromX: 7, fromY: 7, toX: 7, toY: 7, w: 20 })))] },
        { name: '单点', strokes: [drawStroke([{ fromX: 5, fromY: 5, toX: 5, toY: 5, w: 20 }])] },
        { name: '零宽', strokes: [drawStroke(HORIZONTAL(3, 10, 0))] },
        { name: '宽度 NaN', strokes: [drawStroke(HORIZONTAL(3), { storedWidths: [NaN, 20, NaN] })] },
        { name: '混合 draw/erase + 无效项', strokes: [null, drawStroke(HORIZONTAL(2)), { points: [] }, eraseStroke(HORIZONTAL(2))] },
    ];

    for (const z of zoo) {
        test(`${z.name}：渲染成功且上传数组无 NaN/Inf`, async () => {
            const { fake, renderer, restore } = setup();
            try {
                const { uploads } = captureUploads(fake);
                assert.equal(await renderer.render_strokes(z.strokes, { scale: 1 }), true, '渲染应成功');
                for (const u of uploads) {
                    if (!u.data || typeof u.data.length !== 'number') continue;
                    for (let i = 0; i < u.data.length; i++) {
                        assert.ok(Number.isFinite(u.data[i]), `${u.label}[${i}] 必须有限，实际 ${u.data[i]}`);
                    }
                }
            } finally { restore(); }
        });
    }

    test('单点笔画 + round：上传顶点全部落在半径 = w/2 的圆上（两端帽叠加整圆）', async () => {
        const { fake, renderer, restore } = setup();
        try {
            const { uploads } = captureUploads(fake);
            const strokes = [drawStroke([{ fromX: 5, fromY: 5, toX: 5, toY: 5, w: 20 }])];
            await renderer.render_strokes(strokes, { scale: 1 });
            const up = uploaded(uploads, 'draw');
            const vertexCount = up.positions.byteLength / 8;
            assert.equal(vertexCount, (9 + 2 * CAP_SEGMENTS) * 2, '9 平直采样 + 两端帽 × 2 顶点');
            for (let v = 0; v < vertexCount; v++) {
                const p = worldFromUpload(up, v);
                assert.ok(Math.abs(Math.hypot(p.x - 5, p.y - 5) - 10) < 1e-5,
                    `顶点应在半径 10 上，实际 ${Math.hypot(p.x - 5, p.y - 5)}`);
            }
        } finally { restore(); }
    });
});

// ==================== 3.5 审计修复的回归契约 ====================

/**
 * 审计发现（已修）：端帽有 _cap_endpoint 守卫（非有限端点不起帽），但 join 扇形
 * 没有同类守卫 → 非有限拐点的位置/宽度会被扇形复制多份进 buffer（随机模糊 17/41
 * 例 NaN 入参命中）。生产路径由 _sanitize_nodes/_sanitize_widths 保证有限，故不可
 * 达，但与端帽契约不一致。修复：非有限拐点同样不插扇形。
 */
describe('审计修复 — join 扇形的非有限守卫（与端帽同一契约）', () => {
    test('非有限拐点不插扇形：round  join 的非有限计数不超过平头结果', () => {
        const K = 4;
        const midNaN = [{ x: 0, y: 0, w: 10 }, { x: NaN, y: NaN, w: 10 }, { x: 60, y: 10, w: 10 }];
        const flat = expand_triangle_strip(midNaN, 0, { lineJoin: 'bevel' });
        const round = expand_triangle_strip(midNaN, 0, { lineCap: 'round', lineJoin: 'round', capSegments: K });
        const count = (arr) => { let k = 0; for (let i = 0; i < arr.length; i++) if (!Number.isFinite(arr[i])) k++; return k; };
        assert.equal(count(round.positions), count(flat.positions), '扇形不得复制拐点的非有限坐标');
        assert.equal(count(round.lineWidths), count(flat.lineWidths), '扇形不得复制拐点的非有限宽度');
        assert.equal(count(round.normals), 0, '法线（含扇形）全部有限');
        // 有限拐点仍有扇形（守卫不影响正常路径）
        const finite = [{ x: 0, y: 0, w: 10 }, { x: 40, y: 0, w: 10 }, { x: 40, y: 40, w: 10 }];
        assert.ok(expand_triangle_strip(finite, 0, { lineJoin: 'round' }).sampleCount
            > expand_triangle_strip(finite, 0, { lineJoin: 'bevel' }).sampleCount, '有限拐点应正常插扇形');
        // 宽度 NaN 的拐点同样不插扇形
        const wNaN = [{ x: 0, y: 0, w: 10 }, { x: 40, y: 0, w: NaN }, { x: 40, y: 40, w: 10 }];
        assert.equal(count(expand_triangle_strip(wNaN, 0, { lineJoin: 'round' }).lineWidths),
            count(expand_triangle_strip(wNaN, 0, { lineJoin: 'bevel' }).lineWidths));
    });

    test('经 build_stroke_geometry：NaN 入参 + round join 仍全有限（消毒路径不受影响）', () => {
        const pts = [
            { fromX: 0, fromY: 0, toX: 40, toY: 0, w: 10 },
            { fromX: NaN, fromY: NaN, toX: 40, toY: 40, w: 10 },
            { fromX: 40, fromY: 40, toX: 80, toY: 80, w: 10 },
        ];
        const out = build_stroke_geometry([{ type: 'draw', color: '#000', lineWidth: 10, points: pts }],
            { lineCap: 'round', lineJoin: 'round' });
        const g = out.draw;
        for (const arr of [g.positions, g.normals, g.lineWidths]) {
            for (let i = 0; i < arr.length; i++) assert.ok(Number.isFinite(arr[i]), '消毒后必须全有限');
        }
        assert.equal(g.indexCount, (g.sampleCount - 1) * 6);
        for (let i = 0; i < g.indexCount; i++) assert.ok(g.indices[i] < g.vertexCount);
    });
});

// ==================== 3.6 审计发现的边界锁定（非缺陷） ====================

/**
 * 审计发现：capSegments=1 时端帽扇形面积恒为 0 —— 唯一样采样的法线相对条带法线
 * 旋转 180°，quad 的四顶点两两重合（零面积三角），端帽实际等效平头。K=2 是最小
 * 可用值（半圆由 2 个扇形 quad 近似）。capSegments 无 UI / 配置入口、renderer
 * 也从不设置，故生产不可达；此处仅锁定边界，防回归成「看似有帽实则没有」。
 * （不能改为最小钳位 2：既有用例已锁定 K=1 的采样数公式 2+2。）
 */
describe('审计边界 — capSegments=1 的端帽为零面积（等效平头）', () => {
    test('K=1：帽扇形面积 = 0 且不引入非有限/越界索引（等效平头，已有采样数公式不变）', () => {
        const pts = [{ x: 0, y: 0, w: 20 }, { x: 100, y: 0, w: 20 }];
        const K = 1;
        const g = expand_triangle_strip(pts, 0, { lineCap: 'round', capSegments: K });
        // 采样数公式（既有用例锁定）：n + 2K
        assert.equal(g.sampleCount, 2 + 2 * K);
        assert.equal(g.indexCount, (g.sampleCount - 1) * 6);
        for (let i = 0; i < g.indexCount; i++) assert.ok(g.indices[i] < g.vertexCount);
        // 帽扇形（前 K 个 quad）的三角形面积和 = 0
        let area = 0;
        for (let q = 0; q < K; q++) {
            for (const t of [[0, 1, 2], [1, 3, 2]]) {
                const vi = (k) => {
                    const x = g.positions[k * 2], y = g.positions[k * 2 + 1];
                    const half = g.lineWidths[k] * 0.5 * g.sides[k];
                    return { x: x + g.normals[k * 2] * half, y: y + g.normals[k * 2 + 1] * half };
                };
                const a = vi(q * 2 + t[0]), b = vi(q * 2 + t[1]), c = vi(q * 2 + t[2]);
                area += Math.abs((b.x - a.x) * (c.y - a.y) - (c.x - a.x) * (b.y - a.y)) / 2;
            }
        }
        assert.ok(area < 1e-9, `K=1 的端帽扇形面积必须为 0（180° 旋转 → 顶点重合），实际 ${area}`);
        // 对照：K=2 是最小可用值（面积 > 0）
        const g2 = expand_triangle_strip(pts, 0, { lineCap: 'round', capSegments: 2 });
        assert.ok(g2.sampleCount === 2 + 4);
        const v = (k) => {
            const x = g2.positions[k * 2], y = g2.positions[k * 2 + 1];
            const half = g2.lineWidths[k] * 0.5 * g2.sides[k];
            return { x: x + g2.normals[k * 2] * half, y: y + g2.normals[k * 2 + 1] * half };
        };
        let area2 = 0;
        for (let q = 0; q < 2; q++) {
            for (const t of [[0, 1, 2], [1, 3, 2]]) {
                const a = v(q * 2 + t[0]), b = v(q * 2 + t[1]), c = v(q * 2 + t[2]);
                area2 += Math.abs((b.x - a.x) * (c.y - a.y) - (c.x - a.x) * (b.y - a.y)) / 2;
            }
        }
        assert.ok(area2 > 0, 'K=2 的端帽应有非零面积');
    });
});

// ==================== 4. erase + 帽双绘 AA 衰减的 CPU 数值模型 ====================

/**
 * 模块头自述的已知代价：「erase 的 AA 过渡带存在极轻二次衰减，仅见于擦除笔画帽/条带
 * 交界约 1px 内」。本节用 CPU 数值模型约束其量级与范围：
 *
 *  - 模型：对 erase stroke（w=20，round 端帽 K=12）按 0.125px 网格扫描帽区；
 *    每个像素中心被哪些三角形覆盖（模拟 1x 采样的光栅化：被覆盖即 emit 一个片元），
 *    片元 alpha 用与 WGSL 片元完全一致的公式（smoothstep(|ribbon|)，fwidth 由
 *    ribbon 线性场解析梯度求得，aa = clamp(1.5·fwidth, 0.02, 0.9)）；
 *    destination-out 是乘法混合 → 实际擦除强度 = 1 - ∏(1 - a_i)。
 *  - 「双绘增量」= 实际擦除强度 - 单一最大片元强度（即多重覆盖带来的额外擦除）。
 *  - 「深入」判定：以像素中心为圆心、2.5px 半径圆上的 16 个探测点全部在形内 / 形外
 *    （与实现无关的几何判定，避开「理想形状」解析式的歧义）。
 *
 * 实测（本用例锁定的数字）：增量最大 ≈0.42、仅占扫描像素 1.1%、最大增量点落在帽弦
 * 切点 2.5px 内（即帽/条带交界）、深入内部/远离外部处恒为 0 → 不扩散到笔画主体。
 */
describe('erase + 圆帽双绘 AA 衰减 — CPU 数值模型约束', () => {
    /** 装配三角形列表（世界坐标 + side 属性 + bbox） */
    function buildTriangles(strokes, options) {
        const g = build_stroke_geometry(strokes, options).erase;
        const n = g.sampleCount;
        const world = (vi) => {
            const x = g.positions[vi * 2], y = g.positions[vi * 2 + 1];
            const half = g.lineWidths[vi] * 0.5 * g.sides[vi];
            return { x: x + g.normals[vi * 2] * half, y: y + g.normals[vi * 2 + 1] * half };
        };
        const tris = [];
        for (let q = 0; q < n - 1; q++) {
            for (const t of [[0, 1, 2], [1, 3, 2]]) {
                const idx = [q * 2 + t[0], q * 2 + t[1], q * 2 + t[2]];
                const P = idx.map(world);
                const S = idx.map(vi => g.sides[vi]);
                const minx = Math.min(P[0].x, P[1].x, P[2].x), maxx = Math.max(P[0].x, P[1].x, P[2].x);
                const miny = Math.min(P[0].y, P[1].y, P[2].y), maxy = Math.max(P[0].y, P[1].y, P[2].y);
                tris.push({ P, S, minx, maxx, miny, maxy });
            }
        }
        return { tris, n };
    }

    function bary(p, tri) {
        const [a, b, c] = tri.P;
        const d = (b.y - c.y) * (a.x - c.x) + (c.x - b.x) * (a.y - c.y);
        if (Math.abs(d) < 1e-12) return null;
        const u = ((b.y - c.y) * (p.x - c.x) + (c.x - b.x) * (p.y - c.y)) / d;
        const v = ((c.y - a.y) * (p.x - c.x) + (a.x - c.x) * (p.y - c.y)) / d;
        return { u, v, w: 1 - u - v };
    }
    const covered = (p, tri) => {
        if (p.x < tri.minx || p.x > tri.maxx || p.y < tri.miny || p.y > tri.maxy) return false;
        const b = bary(p, tri);
        return !!b && b.u > 0 && b.v > 0 && b.w > 0;
    };
    /** 与 WGSL_STROKE_FRAG / WGSL_ERASE_FRAG 一致的 alpha（fwidth 用解析梯度） */
    function fragAlpha(p, tri) {
        const b = bary(p, tri);
        if (!b) return null;
        const [a, c, d] = tri.P;
        const e1x = c.x - a.x, e1y = c.y - a.y, e2x = d.x - a.x, e2y = d.y - a.y;
        const dv1 = tri.S[1] - tri.S[0], dv2 = tri.S[2] - tri.S[0];
        const det = e1x * e2y - e2x * e1y;
        let gx = 0, gy = 0;
        if (Math.abs(det) > 1e-18) { gx = (dv1 * e2y - dv2 * e1y) / det; gy = (e1x * dv2 - e2x * dv1) / det; }
        const fw = Math.abs(gx) + Math.abs(gy);
        const aa = Math.max(0.02, Math.min(0.9, fw * 1.5));
        const rib = Math.max(-1, Math.min(1, b.u * tri.S[0] + b.v * tri.S[1] + b.w * tri.S[2]));
        const t = Math.max(0, Math.min(1, (Math.abs(rib) - (1 - aa)) / aa));
        return 1 - t * t * (3 - 2 * t);
    }

    test('直线擦除 + round 端帽：双绘增量有界、局限于 AA 带、笔画主体恒零', () => {
        const pts = Array.from({ length: 3 }, (_, i) => ({ fromX: i * 40, fromY: 0, toX: (i + 1) * 40, toY: 0 }));
        const { tris } = buildTriangles([{ type: 'erase', eraserSize: 20, points: pts }],
            { lineCap: 'round', lineJoin: 'bevel' });
        const R = 2.5;                       // 「深入」判据半径（≈ AA 带宽 aa·r = 0.3×10 = 3px 的量级）
        const PROBES = 16;
        const probePoints = Array.from({ length: PROBES }, (_, k) => {
            const a = (k / PROBES) * Math.PI * 2;
            return { dx: Math.cos(a) * R, dy: Math.sin(a) * R };
        });

        let maxExtra = 0, worst = null, extraCnt = 0, tot = 0;
        let deepExtra = 0, deepCnt = 0, nearTangency = 0;
        // 无理偏移：避免像素中心恰好落在三角剖分的共享边 / 对角线上
        for (let x = 86.0371; x <= 114; x += 0.125) {
            for (let y = -14.0611; y <= 14; y += 0.125) {
                const p = { x, y };
                tot++;
                let prod = 1, mx = 0, any = false;
                for (const tri of tris) {
                    if (!covered(p, tri)) continue;
                    const a = fragAlpha(p, tri);
                    if (a === null) continue;
                    any = true;
                    prod *= (1 - a);
                    if (a > mx) mx = a;
                }
                const extra = any ? (1 - prod) - mx : 0;
                if (extra > 1e-9) {
                    extraCnt++;
                    if (extra > maxExtra) { maxExtra = extra; worst = { x, y }; }
                    // 帽弦切点 = 端点 (100,0) 的法向 ±r 两点
                    if (Math.hypot(x - 100, y - 10) <= 2.5 || Math.hypot(x - 100, y + 10) <= 2.5) nearTangency++;
                }
                // 深入形内 / 形外（≥2.5px）：双绘增量必须为 0
                let insideAll = true, outsideAll = true;
                for (const pr of probePoints) {
                    const q = { x: p.x + pr.dx, y: p.y + pr.dy };
                    const inShape = tris.some(t => covered(q, t));
                    if (!inShape) insideAll = false;
                    if (inShape) outsideAll = false;
                }
                if (insideAll || outsideAll) {
                    deepCnt++;
                    if (extra > deepExtra) deepExtra = extra;
                }
            }
        }
        assert.ok(tot > 20000, `扫描像素应充足，实际 ${tot}`);
        assert.ok(deepCnt > tot * 0.3, `深入内部/外部样本应充足，实际 ${deepCnt}/${tot}`);
        // 1) 有界：最大增量 ≤ 0.5（实测 ≈0.417）
        assert.ok(maxExtra > 0.2, `双绘增量应可观测（证明现象存在），实测 ${maxExtra.toFixed(4)}`);
        assert.ok(maxExtra <= 0.5, `双绘增量必须有界，实测 ${maxExtra.toFixed(4)}`);
        // 2) 不扩散到笔画主体：深入形内/形外（≥2.5px）处增量恒为 0
        assert.equal(deepExtra, 0, `深入区域不得出现双绘增量，实测 ${deepExtra.toExponential(3)}`);
        // 3) 局限于帽/条带交界：非零增量像素稀少，且最大增量点落在帽弦切点 2.5px 内
        assert.ok(extraCnt > 0 && extraCnt < tot * 0.03, `非零增量像素应稀少，实测 ${extraCnt}/${tot}`);
        assert.ok(worst, '应找到最大增量点');
        const dTangency = Math.min(Math.hypot(worst.x - 100, worst.y - 10), Math.hypot(worst.x - 100, worst.y + 10));
        assert.ok(dTangency <= 2.5, `最大增量点应在帽弦切点 2.5px 内（交界处），实测 ${dTangency.toFixed(3)}px`);
        assert.ok(nearTangency > 0, '帽弦切点附近应存在双绘增量（边界用例）');
    });

    test('拐角擦除 + round 端帽/连接：同模型下增量仍有界且不扩散', () => {
        const corner = [
            { fromX: 0, fromY: 0, toX: 60, toY: 0, w: 20 },
            { fromX: 60, fromY: 0, toX: 60, toY: 60, w: 20 },
        ];
        const { tris } = buildTriangles([{ type: 'erase', eraserSize: 20, points: corner }],
            { lineCap: 'round', lineJoin: 'round' });
        const R = 2.5, PROBES = 16;
        const probePoints = Array.from({ length: PROBES }, (_, k) => {
            const a = (k / PROBES) * Math.PI * 2;
            return { dx: Math.cos(a) * R, dy: Math.sin(a) * R };
        });
        let maxExtra = 0, extraCnt = 0, tot = 0, deepExtra = 0;
        for (let x = -12.0371; x <= 82; x += 0.25) {
            for (let y = -12.0611; y <= 72; y += 0.25) {
                const p = { x, y };
                tot++;
                let prod = 1, mx = 0, any = false;
                for (const tri of tris) {
                    if (!covered(p, tri)) continue;
                    const a = fragAlpha(p, tri);
                    if (a === null) continue;
                    any = true;
                    prod *= (1 - a);
                    if (a > mx) mx = a;
                }
                const extra = any ? (1 - prod) - mx : 0;
                if (extra > 1e-9) extraCnt++;
                if (extra > maxExtra) maxExtra = extra;
                let insideAll = true, outsideAll = true;
                for (const pr of probePoints) {
                    const q = { x: p.x + pr.dx, y: p.y + pr.dy };
                    const inShape = tris.some(t => covered(q, t));
                    if (!inShape) insideAll = false;
                    if (inShape) outsideAll = false;
                }
                if ((insideAll || outsideAll) && extra > deepExtra) deepExtra = extra;
            }
        }
        assert.ok(tot > 20000, `扫描像素应充足，实际 ${tot}`);
        assert.ok(maxExtra <= 0.5, `拐角 + join 扇形双绘增量仍须有界，实测 ${maxExtra.toFixed(4)}`);
        assert.equal(deepExtra, 0, `深入区域不得出现双绘增量，实测 ${deepExtra.toExponential(3)}`);
        assert.ok(extraCnt < tot * 0.05, `非零增量像素应稀少，实测 ${extraCnt}/${tot}`);
    });
});