/**
 * canvas/wgpu/wgpu-integration.js — WebGPU 批注接入层单元测试
 *
 * 覆盖：
 *  - split_stroke_runs：draw/erase 交错按「连续同类型」切分为 run 且顺序保持；
 *  - calc_annotation_dpr：动态 DPR 公式（step 上取整 / 钳制 / 固定范围 / 非有限值）；
 *  - create_wgpu_integration：开关关闭时 enabled=false 且零 DOM 副作用、
 *    navigator.gpu 缺失时回退不抛错、交错列表按 run 保序提交（fake-gpu 记录提交顺序）、
 *    render_all 参数透传（uniform / 画布物理尺寸）、空历史销毁表面、
 *    运行期失败自动回退（requestDevice 拒绝 / 容器缺失 / document 不可用）、
 *    sync_view 语义、destroy 幂等、stats 形状；
 *  - 设置开关读写：从 settings.js 源码按标记注释提取 load/change 片段做 DOM 级求值，
 *    外加 settings.html 与 9 个 locale 的静态检查。
 */
import { test, describe, beforeEach } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';
import { installBrowserEnv, installNavigator } from '../../helpers/env.js';
import { createFakeAnnotationCanvas, createFakeGpu } from '../../helpers/fake-gpu.js';
import {
    calc_annotation_dpr,
    create_wgpu_integration,
    split_stroke_runs,
} from '../../../src/modules/canvas/wgpu/wgpu-integration.js';
import { probe_reset, probe_set_enabled, probe_snapshot } from '../../../src/modules/canvas/wgpu/wgpu-perf-probe.js';

installBrowserEnv(); // window = globalThis，供 DRAW_CONFIG 读写

const here = dirname(fileURLToPath(import.meta.url));
const repoRoot = join(here, '..', '..', '..');
const EXPECTED_LOCALES = ['zh-CN', 'zh-TW', 'en-US', 'ja-JP', 'ko-KR', 'fr-FR', 'de-DE', 'es-ES', 'ru-RU'];

// ==================== 测试替身 ====================

/** 容器替身：记录 appendChild / removeChild */
function makeContainer() {
    const children = [];
    return {
        children,
        get childCount() { return children.length; },
        appendChild(el) { children.push(el); el.parentNode = this; return el; },
        removeChild(el) {
            const i = children.indexOf(el);
            if (i >= 0) children.splice(i, 1);
            el.parentNode = null;
            return el;
        },
    };
}

/** document.createElement('canvas') 替身：复用 fake-gpu 的画布（带 webgpu context 记录） */
function installDocumentStub(log) {
    const created = [];
    globalThis.document = {
        createElement(tag) {
            const canvas = createFakeAnnotationCanvas('webgpu', log);
            canvas.tag = tag;
            canvas.className = '';
            canvas.parentNode = null;
            created.push(canvas);
            return canvas;
        },
    };
    return { created };
}

/** 捕获 console.warn（回退路径断言） */
function captureConsole() {
    const warns = [];
    const oldWarn = console.warn;
    console.warn = (...a) => warns.push(a.join(' '));
    return { warns, restore() { console.warn = oldWarn; } };
}

const drawStroke = (extra = {}) => ({
    type: 'draw',
    color: '#ff0000',
    points: [
        { fromX: 0, fromY: 0, toX: 10, toY: 0 },
        { fromX: 10, fromY: 0, toX: 20, toY: 10 },
    ],
    lineWidth: 8,
    ...extra,
});

const eraseStroke = (extra = {}) => ({
    type: 'erase',
    eraserSize: 30,
    points: drawStroke().points,
    ...extra,
});

/** 冲洗 render_all 的异步链（sync_view 内部不等待结果，测试需让出事件循环） */
function flush() {
    return new Promise(resolve => setTimeout(resolve, 0)).then(() => new Promise(resolve => setTimeout(resolve, 0)));
}

// ==================== 环境 ====================

/** document.createElement 计数（零副作用断言用） */
let created = [];

/** 配置读取闭包（与 main.js 接线一致：读全局 DRAW_CONFIG） */
const cfg = () => globalThis.window.DRAW_CONFIG;

/**
 * 装配一套可渲染的 WebGPU 环境：fake GPU + navigator.gpu + document 桩 + webgpu 开关。
 * @param {Object} [options] - createFakeGpu 选项（failDevice / noAdapter）
 */
function setupGpu(options = {}) {
    const fake = createFakeGpu(options);
    installNavigator({ gpu: fake.gpu });
    const doc = installDocumentStub(fake.log);
    created = doc.created;
    globalThis.window.DRAW_CONFIG = {
        annotationBackend: 'webgpu',
        canvasW: 200,
        canvasH: 100,
        penColor: '#3498db',
        penWidth: 5,
        eraserSize: 20,
        penEffectMode: 'off',
    };
    return fake;
}

/** 包装 queue.writeBuffer 捕获 uniform 浮点内容（fake 只记录 byteLength） */
function captureUniform(fake) {
    const snapshots = [];
    const orig = fake.device.queue.writeBuffer.bind(fake.device.queue);
    fake.device.queue.writeBuffer = (buf, offset, data) => {
        if (buf.label === 'wgpu-annotation-uniform') snapshots.push(Array.from(data));
        return orig(buf, offset, data);
    };
    return snapshots;
}

const submitCount = (fake) => fake.log.filter(e => e[0] === 'submit').length;

beforeEach(() => {
    globalThis.window.DRAW_CONFIG = {
        annotationBackend: 'canvas2d',
        canvasW: 200,
        canvasH: 100,
    };
    installNavigator(); // 默认无 navigator.gpu
    created = installDocumentStub([]).created;
});

// ==================== split_stroke_runs ====================

describe('split_stroke_runs — 保序切分', () => {
    test('非数组 / 空数组 → 空 run 列表', () => {
        assert.deepEqual(split_stroke_runs(null), []);
        assert.deepEqual(split_stroke_runs(undefined), []);
        assert.deepEqual(split_stroke_runs('nope'), []);
        assert.deepEqual(split_stroke_runs([]), []);
    });

    test('连续同类型合并为单个 run', () => {
        const drawRuns = split_stroke_runs([drawStroke(), drawStroke(), drawStroke()]);
        assert.equal(drawRuns.length, 1);
        assert.equal(drawRuns[0].kind, 'draw');
        assert.equal(drawRuns[0].strokes.length, 3);

        const eraseRuns = split_stroke_runs([eraseStroke(), eraseStroke()]);
        assert.equal(eraseRuns.length, 1);
        assert.equal(eraseRuns[0].kind, 'erase');
        assert.equal(eraseRuns[0].strokes.length, 2);
    });

    test('draw/erase 交错 → 多 run 且原始顺序保持', () => {
        const list = [drawStroke(), drawStroke(), eraseStroke(), drawStroke(), eraseStroke(), eraseStroke()];
        const runs = split_stroke_runs(list);
        assert.deepEqual(runs.map(r => r.kind), ['draw', 'erase', 'draw', 'erase']);
        assert.deepEqual(runs.map(r => r.strokes.length), [2, 1, 1, 2]);
        // run 内笔画与原始列表逐一对齐（顺序不打乱）
        assert.equal(runs[0].strokes[0], list[0]);
        assert.equal(runs[0].strokes[1], list[1]);
        assert.equal(runs[1].strokes[0], list[2]);
        assert.equal(runs[2].strokes[0], list[3]);
        assert.equal(runs[3].strokes[0], list[4]);
        assert.equal(runs[3].strokes[1], list[5]);
    });

    test('非对象条目直接跳过，不产生 run', () => {
        const runs = split_stroke_runs([null, 'x', 42, undefined, drawStroke(), eraseStroke()]);
        assert.deepEqual(runs.map(r => r.kind), ['draw', 'erase']);
        assert.deepEqual(runs.map(r => r.strokes.length), [1, 1]);
    });

    test("type 判定与 stroke-renderer 一致：仅 'erase' 为擦除，comment/undefined 按 draw", () => {
        const runs = split_stroke_runs([
            drawStroke({ type: 'comment' }),
            { type: undefined, points: [] },
            { points: [] },
            eraseStroke(),
        ]);
        assert.deepEqual(runs.map(r => r.kind), ['draw', 'erase']);
        assert.equal(runs[0].strokes.length, 3, '三种非 erase 类型并入同一 draw run');
    });
});

// ==================== calc_annotation_dpr ====================

describe('calc_annotation_dpr — 动态分辨率', () => {
    test('dprMin=dprMax → 固定返回该 DPR', () => {
        assert.equal(calc_annotation_dpr(3, { dprMin: 2, dprMax: 2 }), 2);
        assert.equal(calc_annotation_dpr(3, { dprMin: 1, dprMax: 1 }), 1);
    });

        test('scale × baseDpr → step 上取整', () => {
        const c = { baseDpr: 2, dprStep: 0.25, dprMin: 1, dprMax: 4, wgpuDprMax: 4 };
        assert.equal(calc_annotation_dpr(1, c), 2);
        assert.equal(calc_annotation_dpr(1.1, c), 2.25, '2.2 → 0.25 向上取整为 2.25');
        assert.equal(calc_annotation_dpr(2, c), 4);
    });

    test('钳制 dprMin / dprMax', () => {
        assert.equal(calc_annotation_dpr(0.2, { baseDpr: 1, dprMin: 1, dprMax: 4 }), 1);
        assert.equal(calc_annotation_dpr(10, { baseDpr: 1, dprMin: 1, dprMax: 4, wgpuDprMax: 4 }), 4);
        assert.equal(calc_annotation_dpr(1, { baseDpr: 1, dprMin: 1.5, dprMax: 4 }), 1.5);
    });

    test('scale 非有限值按 1 处理', () => {
        assert.equal(calc_annotation_dpr(NaN, { baseDpr: 2, dprMin: 1, dprMax: 4 }), 2);
        assert.equal(calc_annotation_dpr(Infinity, { baseDpr: 2, dprMin: 1, dprMax: 4 }), 2, 'Infinity 非有限 → 按 1');
        assert.equal(calc_annotation_dpr(undefined, { baseDpr: 2, dprMin: 1, dprMax: 4 }), 2);
    });

    test('默认参数：无 baseDpr 时回落 1（Node 无 devicePixelRatio）', () => {
        assert.equal(calc_annotation_dpr(1, {}), 1);
    });
});

// ==================== 门控与零副作用 ====================

describe('门控：开关 / navigator.gpu / DOM 副作用', () => {
    test('flag 关闭（canvas2d）：enabled=false、render_all 返回 false、零 DOM 副作用', async () => {
        const fake = setupGpu(); // 即使 navigator.gpu 可用，开关关闭也不得创建画布
        globalThis.window.DRAW_CONFIG.annotationBackend = 'canvas2d';
        const container = makeContainer();
        const integration = create_wgpu_integration({ container, getConfig: cfg });

        assert.equal(integration.enabled, false);
        assert.equal(integration.available, false);
        assert.equal(await integration.render_all([drawStroke(), eraseStroke()]), false);
        assert.equal(integration.sync_view(), false);

        assert.equal(container.children.length, 0, '不得创建 WebGPU 画布');
        assert.equal(created.length, 0, '不得调用 document.createElement');
        assert.equal(fake.log.length, 0, '不得发起任何 GPU 调用');
        integration.destroy();
    });

    test('navigator.gpu 缺失：开关开启也回退，不抛错、无 DOM 副作用', async () => {
        globalThis.window.DRAW_CONFIG.annotationBackend = 'webgpu';
        installNavigator(); // 无 gpu 的桩
        const container = makeContainer();
        const integration = create_wgpu_integration({ container, getConfig: cfg });

        assert.equal(integration.enabled, false);
        assert.equal(integration.available, false);
        assert.equal(await integration.render_all([drawStroke()]), false, '回退不抛错');
        assert.equal(integration.failed, false, '不可用不等于运行期失败');
        assert.equal(container.children.length, 0);
        integration.destroy();
    });

    test('destroy 后 enabled=false 且 render_all / sync_view 恒 false', async () => {
        const fake = setupGpu();
        const container = makeContainer();
        const integration = create_wgpu_integration({
            container, getConfig: cfg, getState: () => ({}), getStrokes: () => [],
        });
        await integration.render_all([drawStroke()]);
        integration.destroy();
        integration.destroy(); // 幂等
        assert.equal(integration.destroyed, true);
        assert.equal(integration.enabled, false);
        assert.equal(await integration.render_all([drawStroke()]), false);
        assert.equal(integration.sync_view(), false);
        assert.equal(container.children.length, 0, 'destroy 应摘除画布');
    });

    test('初始 stats / 状态形状（零统计 + failed + surface）', () => {
        const integration = create_wgpu_integration({ container: makeContainer() });
        assert.equal(integration.backend, 'webgpu');
        assert.equal(integration.canvas, null);
        assert.equal(integration.failed, false);
        assert.equal(integration.fail_reason, '');
        assert.equal(integration.destroyed, false);
        const s = integration.stats;
        for (const k of ['drawCalls', 'eraseCalls', 'compositeCalls', 'triangles', 'vertices', 'runs', 'strokes', 'lastFrameMs']) {
            assert.ok(k in s, `stats 缺少 ${k}`);
            assert.equal(typeof s[k], 'number', `${k} 应为数字`);
        }
        assert.equal(s.failed, false);
        assert.deepEqual(s.surface, { w: 0, h: 0, dpr: 0 });
    });
});

// ==================== render_all ====================

describe('render_all — fake GPU 提交形状', () => {
    test('draw/erase 交错：按连续同类型 run 保序提交（顺序不打乱）', async () => {
        const fake = setupGpu();
        const container = makeContainer();
        const integration = create_wgpu_integration({
            container, getConfig: cfg, getState: () => ({ scale: 1 }), getStrokes: () => [],
        });
        const list = [drawStroke(), drawStroke(), eraseStroke(), drawStroke()];

        assert.equal(await integration.render_all(list), true);

        // 分块瓦片渲染：每个可见瓦片一次提交，但每个瓦片内 run 顺序保持不变。
        // 由于按 tile bounds 预过滤，某些瓦片可能没有笔画（仅 composite）；有笔画的瓦片应保持 run 顺序。
        const pipelines = fake.log.filter(e => e[0] === 'setPipeline').map(e => e[1]);
        const expectedOneTile = [
            'wgpu-annotation-draw',
            'wgpu-annotation-erase',
            'wgpu-annotation-draw',
            'wgpu-annotation-composite',
        ];
        assert.ok(pipelines.length >= expectedOneTile.length);
        // 检查：出现过完整 draw/erase/draw/composite 序列（至少一个有笔画的瓦片）
        const joined = pipelines.join(',');
        assert.ok(joined.includes(expectedOneTile.join(',')), '至少一个瓦片应保持 draw/erase/draw/composite 顺序');
        assert.equal(submitCount(fake), integration.stats.tilesRendered || 16, '每个渲染瓦片一次提交');
        assert.ok(fake.log.filter(e => e[0] === 'drawIndexed').length >= 3, '至少一个瓦片执行了各 run 绘制');

        const s = integration.stats;
        assert.equal(s.runs, 3);
        assert.equal(s.strokes, 4);
        assert.ok(s.drawCalls >= 2);
        assert.ok(s.eraseCalls >= 1);
        assert.ok(s.compositeCalls >= 1);
        assert.ok(s.triangles > 0 && s.vertices > 0);
        assert.equal(s.failed, false);
        assert.deepEqual(s.surface, { w: 200, h: 100, dpr: 1 });
    });

    test('render_all 参数透传：view.scale/offset/dpr → uniform 与画布物理尺寸', async () => {
        const fake = setupGpu();
        const uniforms = captureUniform(fake);
        const container = makeContainer();
        const integration = create_wgpu_integration({
            container, getConfig: cfg, getState: () => ({ scale: 1 }), getStrokes: () => [],
        });

        assert.equal(await integration.render_all([drawStroke()], {
            canvasX: 10, canvasY: 20, scale: 1.5, dpr: 2,
        }), true);

        assert.ok(uniforms.length >= 1, '每个渲染瓦片应写一次 uniform');
        // tiled + screen-space（默认）：scale 透传，offset 为 tile-local screen-space
        for (const u of uniforms) {
            assert.equal(u[2], 2, 'dpr 透传');
            assert.equal(u[3], 1.5, 'scale 透传');
            assert.equal(typeof u[4], 'number');
            assert.equal(typeof u[5], 'number');
        }

        // 分块瓦片：每个 tile 有自己的物理尺寸（tileW*dpr x tileH*dpr）
        assert.ok(integration.canvas.width > 0);
        assert.ok(integration.canvas.height > 0);
        assert.equal(integration.canvas.className, 'wgpu-annotation-canvas');
        assert.equal(integration.canvas.style.pointerEvents, 'none');
        assert.equal(integration.canvas.style.position, 'absolute');
    });

    test('render_all 缓存已提交笔画 bounds，活动尾笔仍每次重算', async () => {
        setupGpu();
        globalThis.window.DRAW_CONFIG.wgpuTileCols = 1;
        globalThis.window.DRAW_CONFIG.wgpuTileRows = 1;
        const integration = create_wgpu_integration({
            container: makeContainer(), getConfig: cfg, getState: () => ({ scale: 1 }), getStrokes: () => [],
        });
        const reads = [0, 0];
        const makeStroke = (index) => ({
            type: 'draw',
            color: '#ff0000',
            lineWidth: 4,
            points: [{
                get fromX() { reads[index]++; return 0; },
                get fromY() { reads[index]++; return 0; },
                get toX() { reads[index]++; return 10; },
                get toY() { reads[index]++; return 10; },
            }],
        });
        const list = [makeStroke(0), makeStroke(1)];
        assert.equal(await integration.render_all(list), true);
        reads[0] = 0;
        reads[1] = 0;

        assert.equal(await integration.render_all(list, { _tileDirtyOnly: true }), true);
        assert.equal(reads[0], 0, '已提交笔画复用缓存 bounds');
        assert.equal(reads[1], 4, '活动尾笔仍计算四个边界坐标');

        reads[0] = 0;
        reads[1] = 0;
        globalThis.window.DRAW_CONFIG.penWidth = 20;
        assert.equal(await integration.render_all(list, { _tileDirtyOnly: true }), true);
        assert.equal(reads[0], 4, '边界相关配置变化后使已提交笔画缓存失效');
        assert.equal(reads[1], 4, '活动尾笔继续重算');
        integration.destroy();
    });

    test('render_all 按可见瓦片索引候选笔画，避免每瓦片扫描完整历史', async () => {
        setupGpu();
        const rawStrokes = Array.from({ length: 100 }, () => ({
            type: 'draw',
            color: '#ff0000',
            lineWidth: 4,
            points: [{ fromX: 5, fromY: 5, toX: 10, toY: 10 }],
        }));
        let indexedReads = 0;
        const strokes = new Proxy(rawStrokes, {
            get(target, property, receiver) {
                if (typeof property === 'string' && /^\d+$/.test(property)) indexedReads++;
                return Reflect.get(target, property, receiver);
            },
        });
        const integration = create_wgpu_integration({
            container: makeContainer(), getConfig: cfg, getState: () => ({ scale: 1 }), getStrokes: () => strokes,
        });

        assert.equal(await integration.render_all(strokes, {
            visibleRect: { x: 10, y: 10, width: 10, height: 10 },
        }), true);
        assert.equal(integration.stats.tilesRendered, 2, '视口只覆盖两个瓦片');
        assert.equal(indexedReads, 100,
            '首次构建索引读取一次历史，瓦片渲染直接复用索引条目的笔画引用');

        indexedReads = 0;
        assert.equal(await integration.render_all(strokes, {
            visibleRect: { x: 10, y: 10, width: 10, height: 10 },
            _tileDirtyOnly: true,
        }), true);
        assert.equal(indexedReads, 1, '稳定历史只重算活动尾笔，不重新扫描或重建整段索引');
        integration.destroy();
    });

    test('全视口重绘也使用持久瓦片索引，而非每瓦片扫描完整历史', async () => {
        setupGpu();
        const rawStrokes = Array.from({ length: 100 }, () => ({
            type: 'draw',
            color: '#ff0000',
            lineWidth: 4,
            points: [{ fromX: 5, fromY: 5, toX: 10, toY: 10 }],
        }));
        let indexedReads = 0;
        const strokes = new Proxy(rawStrokes, {
            get(target, property, receiver) {
                if (typeof property === 'string' && /^\d+$/.test(property)) indexedReads++;
                return Reflect.get(target, property, receiver);
            },
        });
        const integration = create_wgpu_integration({
            container: makeContainer(), getConfig: cfg, getState: () => ({ scale: 1 }), getStrokes: () => strokes,
        });
        assert.equal(await integration.render_all(strokes), true);
        assert.equal(integration.stats.tilesRendered, 16);
        assert.equal(indexedReads, 100,
            '100 笔只在构建索引时读取一次，全部瓦片渲染直接复用桶条目');
        integration.destroy();
    });

    test('边缘瓦片只呈现视口交集，视口变化后恢复正确 CSS 几何', async () => {
        setupGpu();
        const list = [drawStroke()];
        const integration = create_wgpu_integration({
            container: makeContainer(), getConfig: cfg, getState: () => ({ scale: 1 }), getStrokes: () => list,
        });
        const partialView = { dpr: 1, visibleRect: { x: 10, y: 5, width: 20, height: 10 } };
        assert.equal(await integration.render_all(list, partialView), true);
        const canvas = created.find((item) => item.tileKey === '0_0');
        assert.equal(canvas.width, 20);
        assert.equal(canvas.height, 10);
        assert.equal(canvas.style.left, '10px');
        assert.equal(canvas.style.top, '5px');
        assert.equal(canvas.style.width, '20px');
        assert.equal(canvas.style.height, '10px');

        assert.equal(integration.sync_view({
            dpr: 1, visibleRect: { x: 0, y: 0, width: 50, height: 25 },
        }), true);
        await integration.when_idle();
        assert.equal(canvas.width, 50, '呈现交换链恢复为完整瓦片');
        assert.equal(canvas.height, 25);
        assert.equal(canvas.style.left, '0px');
        assert.equal(canvas.style.top, '0px');
        assert.equal(canvas.style.width, '50px');
        assert.equal(canvas.style.height, '25px');
        integration.destroy();
    });

    test('活动尾笔移到另一瓦片后，增量索引更新其候选瓦片', async () => {
        setupGpu();
        const stroke = drawStroke();
        const list = [stroke];
        const integration = create_wgpu_integration({
            container: makeContainer(), getConfig: cfg, getState: () => ({ scale: 1 }), getStrokes: () => list,
        });
        assert.equal(await integration.render_all(list, {
            dpr: 1, visibleRect: { x: 0, y: 0, width: 40, height: 10 },
        }), true);

        stroke.points = [{ fromX: 70, fromY: 5, toX: 80, toY: 15 }];
        assert.equal(await integration.render_all(list, {
            dpr: 1, visibleRect: { x: 60, y: 0, width: 30, height: 10 },
        }), true);
        assert.equal(integration.stats.tilesRendered, 1);
        assert.ok(integration.stats.drawCalls > 0, '新瓦片需收到活动尾笔几何');
        integration.destroy();
    });

    test('稳定瓦片历史复用候选数组并跳过已验证前缀的逐笔签名', async () => {
        setupGpu();
        globalThis.window.DRAW_CONFIG.wgpuTileCols = 1;
        globalThis.window.DRAW_CONFIG.wgpuTileRows = 1;
        let list = Array.from({ length: 100 }, (_, i) =>
            drawStroke({ points: [{ fromX: i, fromY: 20, toX: i + 10, toY: 30 }] }));
        const integration = create_wgpu_integration({
            container: makeContainer(), getConfig: cfg, getState: () => ({ scale: 1 }), getStrokes: () => list,
        });
        assert.equal(await integration.render_all(list), true);

        probe_set_enabled(true);
        probe_reset();
        try {
            assert.equal(await integration.render_all(list, {
                _tileDirtyOnly: true,
                bounds: { minX: 0, minY: 0, maxX: 100, maxY: 60 },
            }), true);
            assert.equal(probe_snapshot().counts.resident_signature_checks.total, 1,
                '稳定前缀跳过签名计算，只检查活动尾笔');
            assert.equal(probe_snapshot().counts.resident_sync_prefix_reuses.total, 99);
            assert.equal(probe_snapshot().counts.resident_sync_suffix_scans.total, 1,
                '暂存同步只扫描活动尾笔，不复制稳定历史');

            list = list.slice();
            list[50] = drawStroke({ points: [{ fromX: 60, fromY: 20, toX: 70, toY: 30 }] });
            assert.equal(await integration.render_all(list, {
                _tileDirtyOnly: true,
                bounds: { minX: 0, minY: 0, maxX: 100, maxY: 60 },
            }), true);
            assert.equal(probe_snapshot().counts.geometry_cache_key_builds.total, 1,
                '整表重建的 100 笔只生成一次几何选项缓存键');
        } finally {
            integration.destroy();
            probe_set_enabled(false);
        }
    });

    test('分块瓦片共享设备/管线时各自持有独立 uniform bind group（防止所有瓦片画同一区域）', async () => {
        const fake = setupGpu();
        const container = makeContainer();
        const integration = create_wgpu_integration({
            container, getConfig: cfg, getState: () => ({ scale: 1 }), getStrokes: () => [],
        });
        const spanningStroke = {
            type: 'draw',
            color: '#ff0000',
            points: [{ fromX: 5, fromY: 5, toX: 195, toY: 95 }],
            lineWidth: 6,
        };
        assert.equal(await integration.render_all([spanningStroke]), true);
        const drawBinds = fake.log.filter(e => e[0] === 'createBindGroup' && e[1] === 'wgpu-annotation-draw').length;
        assert.equal(drawBinds, integration.stats.tilesRendered,
            '每个瓦片渲染器必须创建自己的 uniform bind group（共享管线组时不能复用首个瓦片的）');
        assert.ok(drawBinds > 1, '跨瓦片笔画应至少渲染多个瓦片');
        integration.destroy();
    });

    test('空 strokes：隐藏表面并返回 true（保留设备/管线，不残留上一帧）', async () => {
        const fake = setupGpu();
        const container = makeContainer();
        const integration = create_wgpu_integration({
            container, getConfig: cfg, getState: () => ({ scale: 1 }), getStrokes: () => [],
        });
        await integration.render_all([drawStroke()]);
        assert.ok(container.children.length >= 1);
        const submitsBefore = submitCount(fake);

        assert.equal(await integration.render_all([]), true);
        assert.ok(container.children.length >= 1, '空历史应保留画布（隐藏而非销毁）');
        assert.equal(integration.canvas.style.visibility, 'hidden', '空历史应隐藏画布');
        assert.equal(integration.stats.runs, 0);
        assert.equal(integration.stats.strokes, 0);
        assert.equal(submitCount(fake), submitsBefore, '空历史不得提交');

        assert.equal(await integration.render_all(null), true, 'null 归一化为空列表');
        assert.equal(await integration.render_all(undefined), true);
        assert.ok(container.children.length >= 1);
        assert.equal(submitCount(fake), submitsBefore, '空列表归一化后仍不提交');

        // 非空渲染到来：恢复可见并重新提交
        assert.equal(await integration.render_all([drawStroke({ color: '#00ff00' })]), true);
        assert.equal(integration.canvas.style.visibility, '', '非空渲染应恢复可见');
        assert.ok(submitCount(fake) > submitsBefore, '清空后的首笔应重新提交');
    });

    test('运行期失败（requestDevice 拒绝）：warn + failed + 自动回退，后续直接 false', async () => {
        const fake = setupGpu({ failDevice: true });
        const cap = captureConsole();
        try {
            const container = makeContainer();
            const integration = create_wgpu_integration({
                container, getConfig: cfg, getState: () => ({}), getStrokes: () => [],
            });
            const ok = await integration.render_all([drawStroke()]);
            assert.equal(ok, false);
            assert.equal(integration.failed, true);
            assert.equal(integration.available, false);
            assert.ok(integration.fail_reason.includes('document 渲染失败'), `fail_reason=${integration.fail_reason}`);
            assert.ok(cap.warns.some(m => m.includes('wgpu-integration') && m.includes('回退')));
            assert.equal(container.children.length, 0, '失败后画布应被销毁');

            const warnCount = cap.warns.length;
            assert.equal(await integration.render_all([drawStroke()]), false, '失败后不再重试');
            assert.equal(cap.warns.length, warnCount, '已回退后不得重复 warn');
            assert.equal(integration.stats.failed, true);
        } finally {
            cap.restore();
        }
    });

    test('容器缺失：捕获异常并回退（不向上抛）', async () => {
        setupGpu();
        const cap = captureConsole();
        try {
            const integration = create_wgpu_integration({ container: null, getConfig: cfg });
            assert.equal(await integration.render_all([drawStroke()]), false);
            assert.equal(integration.failed, true);
            assert.ok(integration.fail_reason.includes('container'));
            assert.ok(cap.warns.some(m => m.includes('回退')));
        } finally {
            cap.restore();
        }
    });

    test('document 不可用：捕获异常并回退（不向上抛）', async () => {
        setupGpu();
        const savedDoc = globalThis.document;
        globalThis.document = undefined;
        const cap = captureConsole();
        try {
            const integration = create_wgpu_integration({ container: makeContainer(), getConfig: cfg });
            assert.equal(await integration.render_all([drawStroke()]), false);
            assert.equal(integration.failed, true);
            assert.ok(integration.fail_reason.includes('document'));
        } finally {
            globalThis.document = savedDoc;
            cap.restore();
        }
    });

    test('跨瓦片笔画几何走共享缓存层，单瓦片笔画洪泛后仍跨块复用', async () => {
        setupGpu();
        globalThis.window.DRAW_CONFIG.canvasW = 400;
        globalThis.window.DRAW_CONFIG.canvasH = 100;
        globalThis.window.DRAW_CONFIG.wgpuTileCols = 2;
        globalThis.window.DRAW_CONFIG.wgpuTileRows = 1;
        const zig = (i, x0, n = 12) => {
            const points = [];
            let x = x0;
            const y0 = (i % 5) * 8;
            let y = y0;
            for (let k = 0; k < n; k++) {
                const nx = x + 9;
                const ny = y0 + Math.sin((k + i) * 0.6) * 7;
                points.push({ fromX: x, fromY: y, toX: nx, toY: ny });
                x = nx;
                y = ny;
            }
            return { type: 'draw', color: '#3498db', lineWidth: 4 + (i % 4), points };
        };
        // 跨 x=200 瓦片边界的两笔（12 段 × 9px = 108px 宽）
        const crossingA = zig(3, 150);
        const crossingB = zig(7, 150);
        // 240 笔全部落在左瓦片 [0,200) 内，几何合计 >8MB
        const churn = Array.from({ length: 240 }, (_, i) => zig(i, 0));
        let list = [crossingA];
        const integration = create_wgpu_integration({
            container: makeContainer(), getConfig: cfg, getState: () => ({ scale: 1 }), getStrokes: () => list,
        });
        probe_set_enabled(true);
        probe_reset();
        try {
            assert.equal(await integration.render_all(list, { dpr: 1 }), true);
            let counts = probe_snapshot().counts;
            assert.equal(counts.geometry_cache_misses.total, 1, '跨瓦片笔画只镶嵌一次');
            assert.equal(counts.geometry_cache_hits.total, 1, '右瓦片命中共享层');

            // 追加：crossingB 先建，随后 240 笔单瓦片笔画洪泛，右瓦片之后才请求 crossingB
            probe_reset();
            list = [crossingA, crossingB, ...churn];
            assert.equal(await integration.render_all(list, { dpr: 1 }), true);
            counts = probe_snapshot().counts;
            assert.equal(counts.geometry_cache_misses.total, 1 + 240,
                '单瓦片洪泛不挤出共享层 crossingB');
            assert.equal(counts.geometry_cache_hits.total, 1, '右瓦片复用 crossingB 几何');
        } finally {
            integration.destroy();
            probe_set_enabled(false);
        }
    });
});

// ==================== sync_view ====================

describe('sync_view — 视图同步', () => {
    test('未启用返回 false', () => {
        const integration = create_wgpu_integration({ container: makeContainer(), getConfig: cfg });
        assert.equal(integration.sync_view({ dpr: 2 }), false);
    });

    test('已启用但从未渲染（无画布）返回 false', () => {
        setupGpu();
        const integration = create_wgpu_integration({ container: makeContainer(), getConfig: cfg });
        assert.equal(integration.sync_view({ dpr: 2 }), false);
    });

    test('DPR/尺寸未变化：返回 true 且不重新提交', async () => {
        const fake = setupGpu();
        const list = [drawStroke(), eraseStroke()];
        const integration = create_wgpu_integration({
            container: makeContainer(), getConfig: cfg, getState: () => ({ scale: 1 }), getStrokes: () => list,
        });
        const view = { canvasX: 0, canvasY: 0, scale: 1, dpr: 1 };
        await integration.render_all(list, view);
        const before = submitCount(fake);

        assert.equal(integration.sync_view(view), true);
        await integration.when_idle();
        assert.equal(submitCount(fake), before, '视图未变化不得重绘');
    });

    test('DPR 变化：触发全量重绘并更新物理尺寸', async () => {
        const fake = setupGpu();
        const list = [drawStroke()];
        const integration = create_wgpu_integration({
            container: makeContainer(), getConfig: cfg, getState: () => ({ scale: 1 }), getStrokes: () => list,
        });
        await integration.render_all(list, { canvasX: 0, canvasY: 0, scale: 1, dpr: 1 });
        const before = submitCount(fake);

        assert.equal(integration.sync_view({ canvasX: 0, canvasY: 0, scale: 1, dpr: 2 }), true);
        await integration.when_idle();
        assert.ok(submitCount(fake) > before, 'DPR 变化应重新提交');
        assert.ok(integration.canvas.width > 0, '物理像素随新 DPR 更新');
        assert.equal(integration.stats.surface.dpr, 2);
    });

    test('高缩放只升级可见瓦片，离屏瓦片进入视口时再升级', async () => {
        setupGpu();
        const list = [drawStroke()];
        const integration = create_wgpu_integration({
            container: makeContainer(), getConfig: cfg, getState: () => ({ scale: 1 }), getStrokes: () => list,
        });
        await integration.render_all(list, { canvasX: 0, canvasY: 0, scale: 1, dpr: 1 });
        const offscreen = created.filter((canvas) => canvas.tileKey !== '0_0');
        assert.equal(offscreen.length, 15);
        assert.ok(offscreen.every((canvas) => canvas.width === 50 && canvas.height === 25));

        assert.equal(integration.sync_view({
            canvasX: 0, canvasY: 0, scale: 2, dpr: 2,
            visibleRect: { x: 10, y: 5, width: 20, height: 10 },
        }), true);
        await integration.when_idle();
        const visibleCanvas = created.find((canvas) => canvas.tileKey === '0_0');
        assert.equal(visibleCanvas.width, 40, '可见子矩形而不是整块瓦片作为交换链');
        assert.equal(visibleCanvas.height, 20);
        assert.ok(offscreen.every((canvas) => canvas.width === 50 && canvas.height === 25),
            '离屏瓦片不应为当前缩放级别分配高分辨率表面');

        assert.equal(integration.sync_view({
            canvasX: 0, canvasY: 0, scale: 2, dpr: 2,
            visibleRect: { x: 60, y: 5, width: 20, height: 10 },
        }), true);
        await integration.when_idle();
        const newlyVisibleCanvas = created.find((canvas) => canvas.tileKey === '1_0');
        assert.equal(newlyVisibleCanvas.width, 40, '瓦片进入视口后以当前 DPR 呈现可见子矩形');
        assert.equal(newlyVisibleCanvas.height, 20);
        assert.ok(offscreen.filter((canvas) => canvas.tileKey !== '1_0')
            .every((canvas) => canvas.width === 50 && canvas.height === 25));
        integration.destroy();
    });
});

// ==================== 设置开关（settings.js 源码提取 + DOM 级） ====================

/** 从 settings.js 提取两个标记注释之间的源码片段（标记见 settings.js 内 WebGPU 开关两处） */
function extractMarked(src, startMarker, endMarker) {
    // 带 '// ' 前缀搜索：截取结果以注释行开头，可直接求值
    const i = src.indexOf(`// ${startMarker}`);
    assert.ok(i >= 0, `settings.js 缺少标记：${startMarker}`);
    const j = src.indexOf(`// ${endMarker}`, i);
    assert.ok(j >= 0, `settings.js 缺少标记：${endMarker}`);
    return src.slice(i, j + endMarker.length);
}

/** checkbox 替身：记录 checked 与 change 监听 */
function fakeToggle() {
    const listeners = {};
    return {
        checked: false,
        addEventListener(type, fn) { (listeners[type] ||= []).push(fn); },
        async dispatch(type) { for (const fn of listeners[type] || []) await fn(); },
    };
}

/** 最小 document 替身：仅 getElementById */
function fakeDoc(elements) {
    return { getElementById: (id) => elements[id] || null };
}

describe('设置开关读写 — settings.js load/change（源码提取求值）', () => {
    const settingsSrc = readFileSync(join(repoRoot, 'src', 'settings.js'), 'utf8');
    const loadBlock = extractMarked(settingsSrc, 'WebGPU 批注渲染（实验）开关回显 —— 开始', 'WebGPU 批注渲染（实验）开关回显 —— 结束');
    const changeBlock = extractMarked(settingsSrc, 'WebGPU 批注渲染（实验）开关保存 —— 开始', 'WebGPU 批注渲染（实验）开关保存 —— 结束');

    test('load 回显：annotationBackend === webgpu → 勾选并同步 DRAW_CONFIG', () => {
        const toggle = fakeToggle();
        const win = { DRAW_CONFIG: { annotationBackend: 'canvas2d' } };
        new Function('settings', 'document', 'window', loadBlock)(
            { annotationBackend: 'webgpu' }, fakeDoc({ webgpuAnnotationToggle: toggle }), win,
        );
        assert.equal(toggle.checked, true);
        assert.equal(win.DRAW_CONFIG.annotationBackend, 'webgpu');
    });

    test('load 回显：canvas2d / 未设置 → 不勾选', () => {
        for (const value of ['canvas2d', 'auto', undefined, null]) {
            const toggle = fakeToggle();
            new Function('settings', 'document', 'window', loadBlock)(
                { annotationBackend: value }, fakeDoc({ webgpuAnnotationToggle: toggle }), { DRAW_CONFIG: {} },
            );
            assert.equal(toggle.checked, false, `annotationBackend=${value} 不应勾选`);
        }
    });

    test('load 回显：DOM 中无该开关时不抛错', () => {
        assert.doesNotThrow(() => {
            new Function('settings', 'document', 'window', loadBlock)(
                { annotationBackend: 'webgpu' }, fakeDoc({}), { DRAW_CONFIG: {} },
            );
        });
    });

    test('change 保存：勾选 → webgpu，取消 → canvas2d', async () => {
        const saved = [];
        const toggle = fakeToggle();
        new Function('document', 'window', 'settings_save_all_local', changeBlock)(
            fakeDoc({ webgpuAnnotationToggle: toggle }),
            { i18n: null },
            async (obj) => { saved.push(obj); },
        );
        toggle.checked = true;
        await toggle.dispatch('change');
        toggle.checked = false;
        await toggle.dispatch('change');
        assert.deepEqual(saved, [
            { annotationBackend: 'webgpu' },
            { annotationBackend: 'canvas2d' },
        ]);
    });
});

describe('设置开关 — settings.html / locale 静态检查', () => {
    test('settings.html：pageRender 内含开关、两个 data-i18n 键与实验性徽章', () => {
        const html = readFileSync(join(repoRoot, 'src', 'settings.html'), 'utf8');
        const pageIdx = html.indexOf('id="pageRender"');
        const toggleIdx = html.indexOf('id="webgpuAnnotationToggle"');
        const nextPageIdx = html.indexOf('id="page', pageIdx + 1);
        assert.ok(pageIdx >= 0 && toggleIdx > pageIdx
            && (nextPageIdx < 0 || toggleIdx < nextPageIdx), '开关应位于 pageRender 页内');
        assert.ok(html.includes('data-i18n="settings.webgpuAnnotation"'));
        assert.ok(html.includes('data-i18n="settings.webgpuAnnotationHint"'));
        assert.ok(/<span class="setting-label">\s*<span data-i18n="settings\.webgpuAnnotation">[^<]*<\/span>\s*<span class="experimental-badge" data-i18n="settings\.experimentalBadge">[^<]*<\/span>\s*<\/span>/.test(html), '标签应用独立实验性徽章');
        assert.ok(html.includes('失败时自动回退 Canvas2D'), '提示文案应注明失败自动回退');
    });

    test('9 个 locale：两个新键齐全、非空字符串、无 {} 占位符', () => {
        for (const locale of EXPECTED_LOCALES) {
            const json = JSON.parse(readFileSync(join(repoRoot, 'src', 'locales', `${locale}.json`), 'utf8'));
            for (const key of ['webgpuAnnotation', 'webgpuAnnotationHint']) {
                const value = json.settings[key];
                assert.equal(typeof value, 'string', `${locale}:settings.${key} 不是字符串`);
                assert.ok(value.length > 0, `${locale}:settings.${key} 为空串`);
                assert.deepEqual(
                    [...value.matchAll(/\{(\w+)\}/g)].map(m => m[1]), [],
                    `${locale}:settings.${key} 不得含 {} 占位符`,
                );
            }
        }
    });
});