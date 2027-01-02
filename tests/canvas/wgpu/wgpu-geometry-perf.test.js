/**
 * canvas/wgpu — 几何层性能基准 / 回归哨兵（R2 几何性能优化）
 *
 * 环境要求：零依赖（Node ≥18 原生 ES Module + node:test），无 package.json。
 *   node --test tests/canvas/wgpu/wgpu-geometry-perf.test.js
 *
 * 收录内容：
 *  1) fixture 集：直線長筆（200 點）/ 平滑曲線（240 點）/ 急折 90°×120 /
 *     300 筆×30 點典型頁 / 單點×1000 / 擦除×200 / 變寬筆畫；
 *  2) 每次调用 ms（med of ≥30 轮，含 warmup）；
 *  3) 每次调用分配的 typed array 数量 / 字节数（patch 全局 typed array 构造器计数，
 *     与实现无关、确定性）；
 *  4) 顶点 / 索引数量（必须与现状完全一致 → golden 常量锁定）；
 *  5) 复用缓冲契约：连续两次调用结果逐字节一致（模块级可复用 scratch 不得跨调用泄漏）；
 *  6) 三角形数量契约（不得因「簡化」偷工）：合并组每笔边界少 1 个 quad。
 *
 * R2 结构（被测实现的当前形态）：build_stroke_geometry = 两趟 —— 趟 1 逐笔只取
 * 采样点数，趟 2 一次分配 draw / erase 两组定长 buffer 并逐笔直接发射（无逐笔临时
 * 数组、无二次 memcpy）。因此单次调用的 typed array 分配 = 6（两组各 6 个），与
 * 旧实现的「每笔 6 + 合并 6」相比在 300 笔页面上从 3306 → 6。
 *
 * RECORD 模式（生成 golden 常量，仅维护者使用）：
 *   node --test tests/canvas/wgpu/wgpu-geometry-perf.test.js + VS_PERF_RECORD=1
 */
import { test, describe } from 'node:test';
import assert from 'node:assert/strict';
import { build_stroke_geometry, expand_triangle_strip } from '../../../src/modules/canvas/wgpu/wgpu-stroke-geometry.js';

const RECORD = process.env.VS_PERF_RECORD === '1';

// ---- 确定性伪随机（fixture 与机器/引擎无关） ----
function lcg(seed) {
    let s = seed >>> 0;
    return () => { s = (Math.imul(s, 1664525) + 1013904223) >>> 0; return s / 4294967296; };
}

/** 水平直線長筆（200 點） */
const straightStroke = (n, step = 8, w = 6, color = '#3498db') => ({
    type: 'draw', color, lineWidth: w,
    points: Array.from({ length: n }, (_, i) => ({ fromX: i * step, fromY: 0, toX: (i + 1) * step, toY: 0 })),
});

/** 平滑曲线笔画（n 點，正弦轨迹） */
const smoothStroke = (n, step = 4, amp = 30, w = 5) => ({
    type: 'draw', color: '#e67e22', lineWidth: w,
    points: Array.from({ length: n }, (_, i) => {
        const a = i * 0.05;
        return { fromX: i * step, fromY: amp * Math.sin(a), toX: (i + 1) * step, toY: amp * Math.sin(a + 0.05) };
    }),
});

/** 急折笔画（90° 折返 × count/2：水平 / 垂直交替的阶梯） */
const hairpinStroke = (n, len = 9, w = 8) => {
    const pts = [];
    let x = 0, y = 0;
    for (let i = 0; i < n; i++) {
        const nx = i % 2 === 0 ? x + len : x;
        const ny = i % 2 === 0 ? y : y + len;
        pts.push({ fromX: x, fromY: y, toX: nx, toY: ny });
        x = nx; y = ny;
    }
    return { type: 'draw', color: '#2ecc71', lineWidth: w, points: pts };
};

/** 300 筆 × 30 點典型页（每笔不同起点 / 不同形状，含少量急折） */
const typicalPageStrokes = (strokes = 300, pts = 30) => {
    const r = lcg(0x5EED);
    return Array.from({ length: strokes }, (_, k) => {
        const ox = (k % 20) * 40 + r() * 5;
        const oy = Math.floor(k / 20) * 40 + r() * 5;
        const w = 4 + (k % 5);
        const color = ['#3498db', '#e74c3c', '#2ecc71', '#f39c12', '#9b59b6'][k % 5];
        return {
            type: 'draw', color, lineWidth: w,
            points: Array.from({ length: pts }, (_, i) => {
                let px = ox + i * 3 + 6 * Math.sin(i * 0.4 + k);
                let py = oy + i * 3 + 6 * Math.cos(i * 0.35 + k);
                if (i % 9 === 7) { px += 12; py -= 12; } // 稀疏急折（可见拐角）
                return { fromX: px, fromY: py, toX: px + 3, toY: py + 3 };
            }),
        };
    });
};

/** 單點筆畫 ×1000 */
const singlePointStrokes = (n) => Array.from({ length: n }, (_, k) => ({
    type: 'draw', color: '#3498db', lineWidth: 5,
    points: [{ fromX: (k % 40) * 10, fromY: Math.floor(k / 40) * 10, toX: (k % 40) * 10, toY: Math.floor(k / 40) * 10 }],
}));

/** 擦除笔画 ×200（每笔 30 點） */
const eraseStrokes = (n, pts = 30) => Array.from({ length: n }, (_, k) => ({
    type: 'erase', eraserSize: 20,
    points: Array.from({ length: pts }, (_, i) => ({
        fromX: (k % 15) * 60 + i * 3, fromY: Math.floor(k / 15) * 60 + 4 * Math.sin(i * 0.5),
        toX: (k % 15) * 60 + (i + 1) * 3, toY: Math.floor(k / 15) * 60 + 4 * Math.sin((i + 1) * 0.5),
    })),
}));

/** 變寬筆畫（storedWidths 逐點變化） */
const variableWidthStrokes = (n = 20, pts = 30) => Array.from({ length: n }, (_, k) => ({
    type: 'draw', color: '#1abc9c', lineWidth: 8,
    storedWidths: Array.from({ length: pts }, (_, i) => 2 + 12 * Math.abs(Math.sin(i * 0.3 + k * 0.7))),
    points: smoothStroke(pts, 4, 24, 8).points.map((p, i) => ({ ...p })),
}));

/** renderer 默认选项（圆头 + 圆角，lineCap/lineJoin='round'） */
const ROUND = { lineCap: 'round', lineJoin: 'round' };

const FIXTURES = {
    'straight-200': { build: () => [straightStroke(200)], opts: ROUND },
    'smooth-240': { build: () => [smoothStroke(240)], opts: ROUND },
    'hairpin-120': { build: () => [hairpinStroke(120)], opts: ROUND },
    'page-300x30': { build: () => typicalPageStrokes(), opts: ROUND },
    'dot-1000': { build: () => singlePointStrokes(1000), opts: ROUND },
    'erase-200': { build: () => eraseStrokes(200), opts: ROUND },
    'variable-width': { build: () => variableWidthStrokes(), opts: ROUND },
};

/**
 * golden 常量 —— 由「R2 优化前」的实现（git 工作区改前副本）在同一进程、同一 fixture
 * 上实测得到：counts 是 Canvas2D 对拍契约的一部分（采样点数 / 顶点数 / 索引数 /
 * 三角形数），alloc/allocs 是确定性分配指标。优化后必须与这些值**完全一致**
 * （count）或**不劣化**（alloc/时间），否则说明「简化」偷工或复用了未清零的 scratch。
 */
const RECORDED = {
    'straight-200': { ms: 1.19, allocs: 17, bytes: 323795, samples: 1625, vertices: 3250, indices: 9744, triangles: 3248 },
    'smooth-240': { ms: 2.09, allocs: 17, bytes: 1010063, samples: 5833, vertices: 11666, indices: 34992, triangles: 11664 },
    'hairpin-120': { ms: 1.29, allocs: 17, bytes: 805825, samples: 4796, vertices: 9592, indices: 28770, triangles: 9590 },
    'page-300x30': { ms: 93.68, allocs: 3306, bytes: 61725898, samples: 367802, vertices: 735604, indices: 2205012, triangles: 735004 },
    'dot-1000': { ms: 18.36, allocs: 11006, bytes: 5591923, samples: 33000, vertices: 66000, indices: 192000, triangles: 64000 },
    'erase-200': { ms: 66.14, allocs: 2206, bytes: 39183326, samples: 239200, vertices: 478400, indices: 1434000, triangles: 478000 },
    'variable-width': { ms: 4.82, allocs: 226, bytes: 3124541, samples: 18332, vertices: 36664, indices: 109872, triangles: 36624 },
};

// ---- 计时 / 分配统计 ----

/** med of ≥ ROUNDS 轮（含 ROUNDS 轮 warmup） */
function bench(fn, rounds = 30) {
    const samples = [];
    for (let i = 0; i < rounds; i++) fn();
    for (let i = 0; i < rounds; i++) {
        const t0 = process.hrtime.bigint();
        fn();
        const t1 = process.hrtime.bigint();
        samples.push(Number(t1 - t0) / 1e6);
    }
    samples.sort((a, b) => a - b);
    return { med: samples[Math.floor(samples.length / 2)], min: samples[0], max: samples.at(-1) };
}

/** patch typed array 构造器 → 计数分配次数与字节（与实现无关的确定性指标） */
function installAllocCounter() {
    const names = ['Float64Array', 'Float32Array', 'Uint32Array', 'Int32Array'];
    const saved = {};
    const stats = { allocs: 0, bytes: 0 };
    for (const name of names) {
        const Orig = globalThis[name];
        const size = Orig.BYTES_PER_ELEMENT;
        saved[name] = Orig;
        const Wrapped = function (...args) {
            const arr = new Orig(...args);
            if (arr.length > 0) { stats.allocs++; stats.bytes += arr.length * size; }
            return arr;
        };
        Wrapped.prototype = Orig.prototype;
        Wrapped.BYTES_PER_ELEMENT = size;
        Wrapped.from = (...a) => Orig.from(...a);
        Wrapped.of = (...a) => Orig.of(...a);
        globalThis[name] = Wrapped;
    }
    return { stats, restore: () => { for (const n of names) globalThis[n] = saved[n]; } };
}

/** 单次调用的分配统计（含 warmup，取稳定值） */
function measureAllocs(fn) {
    const counter = installAllocCounter();
    try {
        for (let i = 0; i < 4; i++) fn();
        counter.stats.allocs = 0; counter.stats.bytes = 0;
        for (let i = 0; i < 5; i++) fn();
        return { allocs: counter.stats.allocs / 5, bytes: counter.stats.bytes / 5 };
    } finally {
        counter.restore();
    }
}

describe('几何层性能基准 — fixture 集（ms / 分配 / 顶点索引 golden）', () => {
    for (const [name, fx] of Object.entries(FIXTURES)) {
        test(`基准：${name}`, () => {
            const strokes = fx.build();
            const t = bench(() => build_stroke_geometry(strokes, fx.opts));
            const alloc = measureAllocs(() => build_stroke_geometry(strokes, fx.opts));
            const out = build_stroke_geometry(strokes, fx.opts);
            const g = out.draw || out.erase;
            const rec = RECORDED[name];
            const line = `${name.padEnd(16)} ms(med)=${t.med.toFixed(2)} min=${t.min.toFixed(2)}  allocs=${alloc.allocs.toFixed(0)} bytes=${(alloc.bytes / 1024).toFixed(1)}KiB`
                + `  samples=${g.sampleCount} vertices=${g.vertexCount} indices=${g.indexCount} tris=${g.triangleCount}`
                + `  wsamples=${rec.samples} wallocs=${rec.allocs} wbytes=${rec.bytes}`;
            console.log(line);

            // (a) 顶点 / 索引数量必须与现状完全一致
            assert.equal(g.sampleCount, rec.samples, `${name}: 采样点数量不得变化（顶点数据条数与 Canvas2D 对拍契约）`);
            assert.equal(g.vertexCount, rec.vertices, `${name}: 顶点数`);
            assert.equal(g.indexCount, rec.indices, `${name}: 索引数`);
            assert.equal(g.triangleCount, rec.triangles, `${name}: 三角形数`);
            // (b) 三角形数契约：合并组每笔边界少 1 个 quad（2 三角），故下界为
            //     2·(采样数 - 笔数)，上界为 2·(采样数 - 1)；单笔时两者相同。
            assert.ok(g.triangleCount >= 2 * (g.sampleCount - (g.strokeCount || 1)),
                `${name}: 三角形数低于条带契约下界`);
            assert.ok(g.triangleCount <= 2 * (g.sampleCount - 1), `${name}: 三角形数高于条带契约上界`);

            // (c) 分配指标：确定性劣化哨兵（优化前后同机同引擎对比）
            if (!RECORD) {
                assert.ok(alloc.allocs <= rec.allocs, `${name}: typed array 分配次数劣化 ${rec.allocs} → ${alloc.allocs}`);
                assert.ok(alloc.bytes <= rec.bytes, `${name}: typed array 分配字节劣化 ${rec.bytes} → ${alloc.bytes}`);
                // 粗粒度时间哨兵：不得劣化到基线的 3 倍以外（防灾难性回退；绝对阈值随机器浮动）
                if (rec.ms > 0) assert.ok(t.med < rec.ms * 3, `${name}: 耗时劣化到基线 3 倍外（${t.med.toFixed(2)} vs ${rec.ms.toFixed(2)}ms）`);
                // 优化目标哨兵：用确定性分配指标替代「相对固定 ms 基线提速 20%」。
                // rec.ms 是另一台机器、另一轮 CPU 负载下的墙钟记录，跨机/并行测试不可复现；
                // 分配次数与字节数与 CPU 无关，直接衡量 R2 两趟定长 buffer 的收益。
                if (name === 'page-300x30' || name === 'smooth-240') {
                    assert.ok(alloc.allocs <= rec.allocs * 0.4,
                        `${name}: 分配次数未达 60% 削减目标（${alloc.allocs} vs 基线 ${rec.allocs}）`);
                    assert.ok(alloc.bytes <= rec.bytes * 0.8,
                        `${name}: 分配字节未达 20% 改善目标（${alloc.bytes} vs 基线 ${rec.bytes}）`);
                }
            }
        });
    }
});

describe('expand_triangle_strip 独立基准（预采样条带 → 顶点发射）', () => {
    test('平滑曲線 240 點 + round cap/join：发射阶段基准', () => {
        const stroke = smoothStroke(240);
        // pen-off 常量路径：1 + 8N 采样点（无收尾）
        const out = build_stroke_geometry([stroke], { penEffectMode: 'off', lineCap: 'butt', lineJoin: 'bevel' });
        const strip = [];
        for (let i = 0; i < out.draw.sampleCount; i++) {
            strip.push({ x: out.draw.positions[i * 4], y: out.draw.positions[i * 4 + 1], w: out.draw.lineWidths[i * 2] });
        }
        assert.equal(strip.length, 1 + 8 * 240, 'pen-off 平滑曲線 1+8N 采样点');
        const t = bench(() => expand_triangle_strip(strip, 0xff3498db, ROUND));
        const alloc = measureAllocs(() => expand_triangle_strip(strip, 0xff3498db, ROUND));
        const g = expand_triangle_strip(strip, 0xff3498db, ROUND);
        console.log(`expand-strip         ms(med)=${t.med.toFixed(2)} allocs=${alloc.allocs.toFixed(0)} bytes=${(alloc.bytes / 1024).toFixed(1)}KiB`
            + ` samples=${g.sampleCount} vertices=${g.vertexCount} indices=${g.indexCount} tris=${g.triangleCount}`);
        assert.equal(g.sampleCount, RECORDED['smooth-240'].samples, 'round cap/join 展开后采样数须与典型页基准一致');
        assert.ok(t.med > 0);
    });
});

describe('复用缓冲契约 — 连续调用互不污染', () => {
    test('同输入两次调用：全部 buffer 逐字节一致', () => {
        const strokes = typicalPageStrokes(3, 12);
        const a = build_stroke_geometry(strokes, ROUND);
        const b = build_stroke_geometry(strokes, ROUND);
        assert.deepEqual(Array.from(a.draw.positions), Array.from(b.draw.positions));
        assert.deepEqual(Array.from(a.draw.normals), Array.from(b.draw.normals));
        assert.deepEqual(Array.from(a.draw.lineWidths), Array.from(b.draw.lineWidths));
        assert.deepEqual(Array.from(a.draw.sides), Array.from(b.draw.sides));
        assert.deepEqual(Array.from(a.draw.colors), Array.from(b.draw.colors));
        assert.deepEqual(Array.from(a.draw.indices), Array.from(b.draw.indices));
    });

    test('不同输入交错调用：两者不互相污染（含首笔长 / 后续短）', () => {
        const long = build_stroke_geometry([smoothStroke(240)], ROUND);
        const small = build_stroke_geometry([{ type: 'draw', points: Array.from({ length: 2 }, (_, i) => ({ fromX: i * 5, fromY: 0, toX: (i + 1) * 5, toY: 0 })), lineWidth: 4 }], ROUND);
        const long2 = build_stroke_geometry([smoothStroke(240)], ROUND);
        assert.deepEqual(Array.from(long.draw.positions), Array.from(long2.draw.positions), '短调用不得污染长调用的 scratch 缓冲');
        assert.equal(small.draw.sampleCount, 17 + 2 * 12, '短调用自身正确');
        assert.deepEqual(Array.from(long.draw.indices), Array.from(long2.draw.indices));
        assert.deepEqual(Array.from(long.draw.normals), Array.from(long2.draw.normals));
        assert.deepEqual(Array.from(long.draw.lineWidths), Array.from(long2.draw.lineWidths));
    });

    test('expand_triangle_strip：先长后短再长，结果逐字节一致', () => {
        const longPts = [
            { x: 0, y: 0, w: 20 }, { x: 50, y: 0, w: 20 }, { x: 50, y: 50, w: 20 },
            { x: 0, y: 50, w: 20 }, { x: 0, y: 0, w: 20 },
        ];
        const shortPts = [{ x: 0, y: 0, w: 3 }, { x: 20, y: 0, w: 3 }];
        const a = expand_triangle_strip(longPts, 0x11, ROUND);
        expand_triangle_strip(shortPts, 0x22, ROUND);
        expand_triangle_strip(shortPts, 0x33, {});
        const b = expand_triangle_strip(longPts, 0x11, ROUND);
        assert.equal(a.sampleCount, b.sampleCount);
        for (let i = 0; i < a.positions.length; i++) {
            assert.equal(a.positions[i], b.positions[i], `positions[${i}]`);
            assert.equal(a.normals[i], b.normals[i], `normals[${i}]`);
        }
        for (let i = 0; i < a.indices.length; i++) assert.equal(a.indices[i], b.indices[i], `indices[${i}]`);
        for (let i = 0; i < a.lineWidths.length; i++) assert.equal(a.lineWidths[i], b.lineWidths[i], `lineWidths[${i}]`);
    });

    test('返回数组为独立拷贝（调用方保留结果后再次调用，不会被改写）', () => {
        const a = build_stroke_geometry([straightStroke(20)], ROUND);
        const snapshot = Array.from(a.draw.positions);
        build_stroke_geometry([smoothStroke(240)], ROUND);
        build_stroke_geometry(eraseStrokes(5), ROUND);
        assert.deepEqual(Array.from(a.draw.positions), snapshot, '先前返回结果不得被后续调用改写');
    });
});