/**
 * canvas/wgpu/wgpu-annotation-layer.js — 批注层门面单元测试
 *
 * 覆盖：默认后端选择、DRAW_CONFIG 开关、无 navigator.gpu / 核心初始化失败时
 * 的回退（不抛错 + console.info）、render_strokes 委派（Canvas2D / WebGPU）、
 * resize / destroy 语义、WebGPU 提交形状（管线分组 / buffer 复用 / 离屏累积）。
 */
import { test, describe, beforeEach, afterEach } from 'node:test';
import assert from 'node:assert/strict';
import { createRecordingCtx, installBrowserEnv, installNavigator } from '../../helpers/env.js';
import { createFakeAnnotationCanvas, createFakeGpu } from '../../helpers/fake-gpu.js';
import {
    ANNOTATION_BACKENDS,
    create_annotation_layer,
    resolve_annotation_backend,
} from '../../../src/modules/canvas/wgpu/wgpu-annotation-layer.js';

installBrowserEnv(); // window = globalThis，供 stroke-renderer 读取 DRAW_CONFIG

/** Canvas2D 常量宽度路径需要 Path2D（Node 无内置） */
class Path2DStub {
    constructor() { this.ops = []; }
    moveTo(x, y) { this.ops.push(['moveTo', x, y]); }
    lineTo(x, y) { this.ops.push(['lineTo', x, y]); }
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

/** 带 recording 2d 上下文的 canvas 替身 */
function makeCanvas2d() {
    const { ctx, calls } = createRecordingCtx();
    const canvas = createFakeAnnotationCanvas('canvas2d', []);
    canvas._ctx2d = ctx;
    return { canvas, ctx, calls };
}

/** 捕获 console.info / console.warn */
function captureConsole() {
    const infos = [];
    const warns = [];
    const oldInfo = console.info;
    const oldWarn = console.warn;
    console.info = (...a) => infos.push(a.join(' '));
    console.warn = (...a) => warns.push(a.join(' '));
    return {
        infos,
        warns,
        restore() { console.info = oldInfo; console.warn = oldWarn; },
    };
}

beforeEach(() => {
    globalThis.window.DRAW_CONFIG = {
        penColor: '#3498db',
        penWidth: 5,
        eraserSize: 20,
        penEffectMode: 'off',
    };
    globalThis.Path2D = Path2DStub;
    // 默认无 navigator.gpu（Node 内置 navigator 被替换为无 gpu 的桩）
    installNavigator();
});

afterEach(() => {
    delete globalThis.window.DRAW_CONFIG;
});

describe('后端解析', () => {
    test('ANNOTATION_BACKENDS 清单', () => {
        assert.deepEqual(ANNOTATION_BACKENDS, ['canvas2d', 'webgpu']);
    });

    test('默认 canvas2d（无 DRAW_CONFIG）', () => {
        delete globalThis.window.DRAW_CONFIG;
        assert.equal(resolve_annotation_backend(undefined), 'canvas2d');
        assert.equal(resolve_annotation_backend(null), 'canvas2d');
        assert.equal(resolve_annotation_backend('auto'), 'canvas2d');
    });

    test('DRAW_CONFIG.annotationBackend 开关（仅 webgpu 生效）', () => {
        globalThis.window.DRAW_CONFIG.annotationBackend = 'webgpu';
        assert.equal(resolve_annotation_backend(), 'webgpu');
        globalThis.window.DRAW_CONFIG.annotationBackend = 'canvas2d';
        assert.equal(resolve_annotation_backend(), 'canvas2d');
        globalThis.window.DRAW_CONFIG.annotationBackend = 'auto';
        assert.equal(resolve_annotation_backend(), 'canvas2d');
    });

    test('显式 backend 参数优先于 DRAW_CONFIG', () => {
        globalThis.window.DRAW_CONFIG.annotationBackend = 'webgpu';
        assert.equal(resolve_annotation_backend('canvas2d'), 'canvas2d');
        assert.equal(resolve_annotation_backend('webgpu'), 'webgpu');
    });
});

describe('创建与后端选择', () => {
    test('默认创建：canvas2d 后端、ready 为 true、无 GPU 副作用', () => {
        const { canvas } = makeCanvas2d();
        const layer = create_annotation_layer({ canvas });
        assert.equal(layer.requested_backend, 'canvas2d');
        assert.equal(layer.active_backend, 'canvas2d');
        assert.equal(layer.ready, true);
        assert.equal(layer.core_renderer, null);
    });

    test('DRAW_CONFIG webgpu + navigator.gpu 可用：激活 webgpu 核心', () => {
        const fake = createFakeGpu();
        installNavigator({ gpu: fake.gpu });
        globalThis.window.DRAW_CONFIG.annotationBackend = 'webgpu';
        const canvas = createFakeAnnotationCanvas('webgpu', fake.log);
        const layer = create_annotation_layer({ canvas });
        assert.equal(layer.active_backend, 'webgpu');
        assert.equal(layer.requested_backend, 'webgpu');
        assert.ok(layer.core_renderer, '应创建 WebGPU 核心');
        assert.equal(layer.core_renderer.backend, 'webgpu');
        assert.equal(layer.ready, false, '未初始化前 ready 为 false');
    });

    test('backend 参数 canvas2d 覆盖 DRAW_CONFIG webgpu', () => {
        const fake = createFakeGpu();
        installNavigator({ gpu: fake.gpu });
        globalThis.window.DRAW_CONFIG.annotationBackend = 'webgpu';
        const canvas = createFakeAnnotationCanvas('webgpu', fake.log);
        const layer = create_annotation_layer({ canvas, backend: 'canvas2d' });
        assert.equal(layer.active_backend, 'canvas2d');
        assert.equal(layer.core_renderer, null);
    });

    test('请求 webgpu 但无 navigator.gpu：回退 canvas2d + console.info', () => {
        const cap = captureConsole();
        try {
            const { canvas } = makeCanvas2d();
            const layer = create_annotation_layer({ canvas, backend: 'webgpu' });
            assert.equal(layer.requested_backend, 'webgpu');
            assert.equal(layer.active_backend, 'canvas2d');
            assert.equal(layer.core_renderer, null);
            assert.ok(cap.infos.some(m => m.includes('navigator.gpu') && m.includes('Canvas2D')));
        } finally {
            cap.restore();
        }
    });

    test('请求 webgpu 但未提供 canvas：回退 canvas2d', () => {
        const fake = createFakeGpu();
        installNavigator({ gpu: fake.gpu });
        const cap = captureConsole();
        try {
            const layer = create_annotation_layer({ backend: 'webgpu' });
            assert.equal(layer.active_backend, 'canvas2d');
            assert.ok(cap.infos.some(m => m.includes('canvas') && m.includes('Canvas2D')));
        } finally {
            cap.restore();
        }
    });
});

describe('render_strokes 委派', () => {
    test('canvas2d：常量宽度路径委派 stroke-renderer（Path2D + stroke 调用）', async () => {
        const { canvas, calls } = makeCanvas2d();
        const layer = create_annotation_layer({ canvas });
        const ok = await layer.render_strokes([drawStroke()]);
        assert.equal(ok, true);
        const strokes = calls.filter(c => c.name === 'stroke');
        assert.equal(strokes.length, 1, '应产生一次 stroke');
        const path = strokes[0].args[0];
        assert.ok(path instanceof Path2DStub, '应使用 Path2D 路径');
        assert.ok(path.ops.length >= 3, 'Path2D 应记录 moveTo + lineTo');
        assert.equal(strokes[0].state.lineWidth, 8, 'lineWidth 应来自笔宽');
    });

    test('canvas2d：variableWidths 走二次贝塞尔中点路径', async () => {
        const { canvas, calls } = makeCanvas2d();
        const layer = create_annotation_layer({ canvas });
        const stroke = drawStroke({ variableWidths: [6, 10] });
        const ok = await layer.render_strokes([stroke]);
        assert.equal(ok, true);
        assert.ok(calls.some(c => c.name === 'quadraticCurveTo'), '应走 quadratic 路径');
        const strokes = calls.filter(c => c.name === 'stroke');
        assert.ok(strokes.length >= 1);
        assert.ok(strokes.some(s => Math.abs(s.state.lineWidth - 6) < 1e-9));
        assert.ok(strokes.some(s => Math.abs(s.state.lineWidth - 10) < 1e-9));
    });

    test('canvas2d：空 strokes 不触碰 ctx', async () => {
        const { canvas, calls } = makeCanvas2d();
        const layer = create_annotation_layer({ canvas });
        assert.equal(await layer.render_strokes([]), true);
        assert.equal(calls.length, 0);
        assert.equal(await layer.render_strokes(null), true, 'null 列表归一化为空，不抛错');
        assert.equal(await layer.render_strokes(undefined), true);
        assert.equal(calls.length, 0);
    });

    test('webgpu：完整提交形状（configure / 双 pass / 三管线 / submit 一次）', async () => {
        const fake = createFakeGpu();
        installNavigator({ gpu: fake.gpu });
        const canvas = createFakeAnnotationCanvas('webgpu', fake.log);
        const layer = create_annotation_layer({ canvas, backend: 'webgpu' });
        layer.resize(100, 50, 2);
        const ok = await layer.render_strokes([drawStroke(), { type: 'erase', eraserSize: 30, points: drawStroke().points }]);
        assert.equal(ok, true);
        assert.equal(layer.active_backend, 'webgpu');

        const log = fake.log;
        assert.ok(log.some(e => e[0] === 'configure' && e[1] === 'bgra8unorm' && e[2] === 'premultiplied'));
        const passes = log.filter(e => e[0] === 'beginRenderPass');
        assert.equal(passes.length, 2, '累积 pass + 合成 pass');
        assert.equal(passes[0][1], 'clear', '首帧离屏纹理新建 → clear');
        assert.equal(passes[1][1], 'clear', '合成 pass 用 clear');
        const pipelines = log.filter(e => e[0] === 'setPipeline').map(e => e[1]);
        assert.deepEqual(pipelines, ['wgpu-annotation-draw', 'wgpu-annotation-erase', 'wgpu-annotation-composite']);
        const indexed = log.filter(e => e[0] === 'drawIndexed');
        assert.equal(indexed.length, 2, 'draw / erase 各一次索引绘制');
        assert.ok(log.some(e => e[0] === 'draw' && e[1] === 3), '合成为 3 顶点全屏三角形');
        assert.equal(log.filter(e => e[0] === 'submit').length, 1, '每帧一次提交');

        const frame = layer.core_renderer.last_frame;
        assert.equal(frame.drawCalls, 1);
        assert.equal(frame.eraseCalls, 1);
        assert.equal(frame.compositeCalls, 1);
        assert.ok(frame.triangles > 0);
    });

    test('webgpu：重复渲染走累积（loadOp=load）且 buffer 复用不重建', async () => {
        const fake = createFakeGpu();
        installNavigator({ gpu: fake.gpu });
        const canvas = createFakeAnnotationCanvas('webgpu', fake.log);
        const layer = create_annotation_layer({ canvas, backend: 'webgpu' });
        layer.resize(80, 40, 1);
        const strokes = [drawStroke()];
        await layer.render_strokes(strokes);
        const buffersAfterFirst = fake.device.buffers.length;
        const logLen = fake.log.length;
        await layer.render_strokes(strokes);
        // log 顺序：帧1[clear, clear] + 帧2[load, clear]
        const passes = fake.log.filter(e => e[0] === 'beginRenderPass');
        assert.equal(passes[2][1], 'load', '第二帧离屏应保留既有内容（累积）');
        assert.equal(fake.log.filter(e => e[0] === 'submit').length, 2);
        assert.equal(fake.device.buffers.length, buffersAfterFirst, '同等大小几何不得重建 buffer');
        assert.ok(fake.log.length > logLen, '第二帧应继续走一遍管线命令');
    });

    test('webgpu：空 strokes 不提交（保留上一帧）', async () => {
        const fake = createFakeGpu();
        installNavigator({ gpu: fake.gpu });
        const canvas = createFakeAnnotationCanvas('webgpu', fake.log);
        const layer = create_annotation_layer({ canvas, backend: 'webgpu' });
        assert.equal(await layer.render_strokes([]), true);
        assert.equal(fake.log.filter(e => e[0] === 'submit').length, 0);
        assert.equal(await layer.render_strokes(null), true);
        assert.equal(fake.log.filter(e => e[0] === 'submit').length, 0);
    });

    test('webgpu 核心初始化失败：回退 canvas2d 且成功绘制', async () => {
        const fake = createFakeGpu({ failDevice: true });
        installNavigator({ gpu: fake.gpu });
        const cap = captureConsole();
        try {
            const { canvas, calls } = makeCanvas2d();
            const layer = create_annotation_layer({ canvas, backend: 'webgpu', rendererOptions: {} });
            assert.equal(layer.active_backend, 'webgpu');
            const ok = await layer.render_strokes([drawStroke()]);
            assert.equal(ok, true, '应经 Canvas2D 回退成功');
            assert.equal(layer.active_backend, 'canvas2d', '回退后激活 canvas2d');
            assert.ok(cap.infos.some(m => m.includes('WebGPU') && m.includes('Canvas2D')));
            assert.ok(calls.some(c => c.name === 'stroke'), 'Canvas2D 应实际绘制');
        } finally {
            cap.restore();
        }
    });

    test('webgpu render 选项透传（scale / offset 影响 uniform）', async () => {
        const fake = createFakeGpu();
        installNavigator({ gpu: fake.gpu });
        const canvas = createFakeAnnotationCanvas('webgpu', fake.log);
        const layer = create_annotation_layer({ canvas, backend: 'webgpu' });
        layer.resize(200, 100, 1);
        await layer.render_strokes([drawStroke()], { scale: 1.5, offsetX: 10, offsetY: 20 });
        const uniformWrites = fake.device.buffers.find(b => b.label === 'wgpu-annotation-uniform');
        assert.ok(uniformWrites && uniformWrites.writes.length === 1, 'uniform 应写入一次');
    });
});

describe('resize / destroy / ready', () => {
    test('webgpu：resize 换算物理像素并写入 canvas', () => {
        const fake = createFakeGpu();
        installNavigator({ gpu: fake.gpu });
        const canvas = createFakeAnnotationCanvas('webgpu', fake.log);
        const layer = create_annotation_layer({ canvas, backend: 'webgpu' });
        assert.equal(layer.resize(100, 50, 2), true);
        assert.equal(canvas.width, 200);
        assert.equal(canvas.height, 100);
        assert.equal(layer.resize(30, 30), true);
        assert.equal(canvas.width, 30, 'dpr 默认 1');
    });

    test('canvas2d：resize 为空操作（尺寸由调用方管理）', () => {
        const { canvas } = makeCanvas2d();
        const layer = create_annotation_layer({ canvas });
        assert.equal(layer.resize(100, 50, 2), false);
        assert.equal(canvas.width, 0, '不得改动 canvas 尺寸');
    });

    test('webgpu：when_ready 等待核心就绪', async () => {
        const fake = createFakeGpu();
        installNavigator({ gpu: fake.gpu });
        const canvas = createFakeAnnotationCanvas('webgpu', fake.log);
        const layer = create_annotation_layer({ canvas, backend: 'webgpu' });
        assert.equal(layer.ready, false);
        assert.equal(await layer.when_ready(), true);
        assert.equal(layer.ready, true);
        assert.equal(layer.core_renderer.ready, true);
    });

    test('canvas2d：when_ready 恒 true', async () => {
        const { canvas } = makeCanvas2d();
        const layer = create_annotation_layer({ canvas });
        assert.equal(await layer.when_ready(), true);
        assert.equal(layer.ready, true);
    });

    test('destroy 幂等：两次不抛错，销毁后 render 返回 false', async () => {
        const fake = createFakeGpu();
        installNavigator({ gpu: fake.gpu });
        const canvas = createFakeAnnotationCanvas('webgpu', fake.log);
        const layer = create_annotation_layer({ canvas, backend: 'webgpu' });
        await layer.render_strokes([drawStroke()]);
        const destroyCountBefore = fake.log.filter(e => e[0] === 'destroyDevice').length;
        layer.destroy();
        layer.destroy(); // 幂等
        assert.equal(fake.log.filter(e => e[0] === 'destroyDevice').length, destroyCountBefore + 1);
        assert.equal(layer.destroyed, true);
        assert.equal(layer.ready, false);
        assert.equal(await layer.render_strokes([drawStroke()]), false);
        assert.equal(await layer.when_ready(), false);
        assert.equal(layer.resize(10, 10), false);
    });

    test('canvas2d destroy 幂等', async () => {
        const { canvas } = makeCanvas2d();
        const layer = create_annotation_layer({ canvas });
        layer.destroy();
        layer.destroy();
        assert.equal(layer.destroyed, true);
        assert.equal(await layer.render_strokes([drawStroke()]), false);
    });

    test('DRAW_CONFIG 开关切换：新建层按新配置选择后端', async () => {
        const fake = createFakeGpu();
        installNavigator({ gpu: fake.gpu });
        const canvas1 = createFakeAnnotationCanvas('webgpu', fake.log);
        globalThis.window.DRAW_CONFIG.annotationBackend = 'webgpu';
        const l1 = create_annotation_layer({ canvas: canvas1 });
        assert.equal(l1.active_backend, 'webgpu');
        globalThis.window.DRAW_CONFIG.annotationBackend = 'canvas2d';
        const l2 = create_annotation_layer({ canvas: canvas1 });
        assert.equal(l2.active_backend, 'canvas2d');
        l1.destroy();
    });
});