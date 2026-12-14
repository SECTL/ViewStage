/**
 * canvas/render-backend/ —— export_image 委派路径 / destroy 幂等 / 統一接口形狀
 *
 * 覆盖（本文件，真实后端模块 + 真实调度器）：
 *  - Canvas2D 后端 export_image：注入栅格化路径 / DOM 离屏 canvas 路径 /
 *    无 document 兜底 / 未提供 strokes 回退 / 销毁后空路径；
 *  - WebGPU 后端 export_image：注入助手委托与 opts 透传、不加载接入层（不 import
 *    wgpu 模块）、无助手返回 null、销毁后空路径；
 *  - 调度器 export_image 路由：Canvas2D 各分支、WebGPU 可用/接管、未注入助手时
 *    委托 Canvas2D 旧算法助手、异常吞掉、销毁后空路径；
 *  - destroy 幂等：两个真实后端各只销毁一次，调度器二次 destroy 不重复；
 *  - 統一接口形狀：调度器 + 两个后端成员齐备且 active_backend 与后端 name 一致。
 */
import { test, describe, beforeEach, afterEach } from 'node:test';
import assert from 'node:assert/strict';
import { installBrowserEnv } from '../../helpers/env.js';
import { createFakeGpu } from '../../helpers/fake-gpu.js';
import { createRecordingCtx } from '../../helpers/env.js';
import {
    BACKEND_CANVAS2D,
    BACKEND_WEBGPU,
    create_render_backend_scheduler,
} from '../../../src/modules/canvas/render-backend/index.js';
import { create_canvas2d_backend } from '../../../src/modules/canvas/render-backend/canvas2d-backend.js';
import { create_webgpu_backend } from '../../../src/modules/canvas/render-backend/webgpu-backend.js';
import {
    drawStroke,
    eraseStroke,
    readRenderBackendSource,
} from './helpers.js';

installBrowserEnv();

/** Node 的 navigator 不可直接赋值：保存 / 还原，避免跨用例泄漏 */
const ORIGINAL_NAVIGATOR = globalThis.navigator;
const ORIGINAL_DOCUMENT = globalThis.document;
function setNavigator(props = {}) {
    Object.defineProperty(globalThis, 'navigator', {
        value: { platform: 'win32', mediaDevices: undefined, ...props },
        configurable: true,
        writable: true,
    });
}

/** Path2D 桩：stroke-renderer 的常量宽度路径在 Node 无内置 Path2D */
class Path2DStub {
    constructor() { this.ops = []; }
    moveTo(x, y) { this.ops.push(['moveTo', x, y]); }
    lineTo(x, y) { this.ops.push(['lineTo', x, y]); }
    closePath() { this.ops.push(['closePath']); }
}

/** 注入式栅格化助手（测试/非 DOM 环境） */
function createRasterizer() {
    const created = [];
    const { ctx, calls } = createRecordingCtx();
    return {
        created,
        calls,
        createCanvas({ width, height }) {
            const canvas = { width, height, __canvas: true };
            created.push(canvas);
            return canvas;
        },
        createContext2d: () => ctx,
        toDataURL: () => 'data:image/png;base64,LEGACY-RASTER',
    };
}

/** 装配「Canvas2D 后端 + WebGPU 后端（注入 createIntegration 间谍）」 */
function buildReal({
    annotationBackend = 'canvas2d',
    rasterizer = null,
    exportImage = null,
    failIntegration = false,
    schedulerWiresWebgpu = false,
} = {}) {
    const cfg = { annotationBackend, canvasW: 320, canvasH: 240, penColor: '#3498db', penWidth: 5, eraserSize: 20, penEffectMode: 'off' };
    const state = { scale: 1, canvasX: 0, canvasY: 0, strokeHistory: [drawStroke()] };
    const integrationCalls = [];
    const integration = {
        get enabled() { return true; },
        get failed() { return false; },
        async render_all() { integrationCalls.push(['render_all']); return true; },
        sync_view() { integrationCalls.push(['sync_view']); return true; },
        destroy() { integrationCalls.push(['destroy']); },
        stats: { drawCalls: 0 },
    };
    /** 间谍工厂：记录即代表 wgpu 接入层被加载过 */
    const createIntegration = (opts) => {
        integrationCalls.push(['create_wgpu_integration', opts]);
        if (failIntegration) throw new Error('fake: create_wgpu_integration 失败');
        return integration;
    };
    const canvasCalls = [];
    const hooks = {
        renderAllStrokes: async (bounds) => { canvasCalls.push(['renderAllStrokes', bounds]); },
        updateTileDpr: () => canvasCalls.push(['updateTileDpr']),
        updateOverlayDpr: () => canvasCalls.push(['updateOverlayDpr']),
        onFallback: (reason) => canvasCalls.push(['onFallback', reason]),
    };
    const canvas2d = create_canvas2d_backend({
        getConfig: () => cfg,
        getState: () => state,
        getStrokes: () => state.strokeHistory,
        hooks,
        rasterizer,
    });
    const webgpu = create_webgpu_backend({
        container: null,
        getConfig: () => cfg,
        getState: () => state,
        getStrokes: () => state.strokeHistory,
        createIntegration,
        exportImage,
    });
    const scheduler = create_render_backend_scheduler({
        container: null,
        getConfig: () => cfg,
        getState: () => state,
        getStrokes: () => state.strokeHistory,
        hooks,
        rasterizer,
        exportImage,
        createCanvas2dBackend: () => canvas2d,
        // schedulerWiresWebgpu：由调度器自行构造 WebGPU 后端（走它自己的导出助手装配），
        // 否则返回预建实例（便于直接断言后端接口）
        createWebgpuBackend: schedulerWiresWebgpu
            ? (o) => create_webgpu_backend({ ...o, createIntegration })
            : () => webgpu,
        logger: { info() {}, warn() {} },
    });
    return { cfg, state, canvasCalls, integrationCalls, integration, canvas2d, webgpu, scheduler };
}

beforeEach(() => {
    setNavigator();                                    // 默认无 navigator.gpu
    globalThis.window.DRAW_CONFIG = {
        penColor: '#3498db', penWidth: 5, eraserSize: 20, penEffectMode: 'off',
    };
    globalThis.Path2D = Path2DStub;
    delete globalThis.document;                        // 默认无 DOM（Node）
});
afterEach(() => {
    delete globalThis.window.DRAW_CONFIG;
    delete globalThis.Path2D;
    Object.defineProperty(globalThis, 'navigator', {
        value: ORIGINAL_NAVIGATOR, configurable: true, writable: true,
    });
    if (ORIGINAL_DOCUMENT === undefined) delete globalThis.document;
    else globalThis.document = ORIGINAL_DOCUMENT;
});

// ==================== Canvas2D 后端 export_image ====================

describe('Canvas2D 后端 export_image（真实模块）', () => {
    test('注入栅格化：旧算法重放到离屏画布 → toDataURL，尺寸取 opts', async () => {
        const rasterizer = createRasterizer();
        const env = buildReal({ rasterizer });
        const url = await env.canvas2d.export_image({
            strokes: [drawStroke(), eraseStroke()],
            width: 640,
            height: 480,
        });
        assert.equal(url, 'data:image/png;base64,LEGACY-RASTER');
        assert.equal(rasterizer.created.length, 1);
        assert.deepEqual(
            [rasterizer.created[0].width, rasterizer.created[0].height],
            [640, 480]
        );
        assert.ok(rasterizer.calls.some((c) => c.name === 'stroke'), '必须经旧算法 stroke-renderer 绘制');
    });

    test('未提供 strokes 时回退 getStrokes()', async () => {
        const rasterizer = createRasterizer();
        const env = buildReal({ rasterizer });
        const url = await env.canvas2d.export_image({ width: 10, height: 10 });
        assert.equal(url, 'data:image/png;base64,LEGACY-RASTER');
        assert.equal(rasterizer.created.length, 1, '仍有内容可导出');
    });

    test('空历史也能导出（旧算法早退，仍产出 data URL）', async () => {
        const rasterizer = createRasterizer();
        const env = buildReal({ rasterizer });
        const url = await env.canvas2d.export_image({ strokes: [], width: 8, height: 8 });
        assert.equal(url, 'data:image/png;base64,LEGACY-RASTER');
    });

    test('无注入但有 document：走离屏 canvas + getContext("2d") 路径', async () => {
        const created = [];
        const canvas = {
            width: 0,
            height: 0,
            getContext: (kind) => (kind === '2d' ? createRecordingCtx().ctx : null),
            toDataURL: () => 'data:image/png;base64,DOM-PATH',
        };
        globalThis.document = { createElement: (tag) => { canvas.tag = tag; created.push(canvas); return canvas; } };
        const env = buildReal({});
        const url = await env.canvas2d.export_image({ strokes: [drawStroke()], width: 100, height: 50 });
        assert.equal(url, 'data:image/png;base64,DOM-PATH');
        assert.equal(created.length, 1);
        assert.equal(created[0].tag, 'canvas');
        assert.deepEqual([canvas.width, canvas.height], [100, 50]);
    });

    test('无注入且无 document：返回 null（不抛错）', async () => {
        const env = buildReal({});
        assert.equal(await env.canvas2d.export_image({ strokes: [drawStroke()] }), null);
    });

    test('destroy 之后 export_image 返回 null', async () => {
        const rasterizer = createRasterizer();
        const env = buildReal({ rasterizer });
        env.canvas2d.destroy();
        assert.equal(await env.canvas2d.export_image({ strokes: [drawStroke()] }), null);
        assert.equal(rasterizer.created.length, 0, '销毁后不得再栅格化');
    });
});

// ==================== WebGPU 后端 export_image ====================

describe('WebGPU 后端 export_image（真实模块）', () => {
    test('注入助手：委托并透传 opts，且不加载接入层（不 import wgpu 模块）', async () => {
        const seen = [];
        const env = buildReal({
            annotationBackend: 'webgpu',
            exportImage: (opts) => { seen.push(opts); return 'data:image/png;base64,WEBGPU-EXPORT'; },
        });
        const opts = { strokes: [drawStroke()], width: 12, height: 34 };
        assert.equal(await env.webgpu.export_image(opts), 'data:image/png;base64,WEBGPU-EXPORT');
        assert.deepEqual(seen, [opts], 'opts 原样透传');
        assert.deepEqual(env.integrationCalls, [], '导出路径不得触发动态 import');
    });

    test('无注入助手：返回 null 且同样不加载接入层', async () => {
        const env = buildReal({ annotationBackend: 'webgpu' });
        assert.equal(await env.webgpu.export_image({ strokes: [] }), null);
        assert.deepEqual(env.integrationCalls, []);
    });

    test('开关关闭时导出仍可用（导出不在交互渲染路径上）', async () => {
        const env = buildReal({
            annotationBackend: 'canvas2d',
            exportImage: () => 'data:image/png;base64,ANY',
        });
        assert.equal(env.webgpu.available, false);
        assert.equal(await env.webgpu.export_image({}), 'data:image/png;base64,ANY');
        assert.deepEqual(env.integrationCalls, []);
    });

    test('助手抛错时不吞异常（由调用方处理）', async () => {
        const env = buildReal({
            annotationBackend: 'webgpu',
            exportImage: () => { throw new Error('fake: 导出失败'); },
        });
        await assert.rejects(() => env.webgpu.export_image({}), /fake: 导出失败/);
    });

    test('destroy 之后 export_image 返回 null', async () => {
        const env = buildReal({ annotationBackend: 'webgpu', exportImage: () => 'X' });
        env.webgpu.destroy();
        assert.equal(await env.webgpu.export_image({}), null);
    });
});

// ==================== 调度器 export_image 路由 ====================

describe('调度器 export_image 路由（真实后端）', () => {
    test('开关关闭 → Canvas2D 旧算法栅格化路径', async () => {
        const rasterizer = createRasterizer();
        const env = buildReal({ annotationBackend: 'canvas2d', rasterizer });
        setNavigator({ gpu: createFakeGpu().gpu });   // 即使有 GPU 也不走
        const url = await env.scheduler.export_image({ strokes: [drawStroke()], width: 20, height: 20 });
        assert.equal(url, 'data:image/png;base64,LEGACY-RASTER');
        assert.equal(rasterizer.created.length, 1);
        assert.equal(env.scheduler.active_backend, BACKEND_CANVAS2D);
        assert.deepEqual(env.integrationCalls, [], 'Canvas2D 路径不加载 wgpu 模块');
    });

    test('开关为 webgpu 但无 navigator.gpu → Canvas2D 路径', async () => {
        const rasterizer = createRasterizer();
        const env = buildReal({ annotationBackend: 'webgpu', rasterizer });
        setNavigator();
        assert.equal(await env.scheduler.export_image({ strokes: [drawStroke()] }),
            'data:image/png;base64,LEGACY-RASTER');
        assert.deepEqual(env.integrationCalls, []);
    });

    test('WebGPU 接管后 → WebGPU 导出助手路径', async () => {
        const rasterizer = createRasterizer();
        const env = buildReal({
            annotationBackend: 'webgpu',
            rasterizer,
            exportImage: (opts) => `data:image/png;base64,WEBGPU:${opts.width}`,
        });
        setNavigator({ gpu: createFakeGpu().gpu });
        assert.equal(await env.scheduler.init(), true);
        assert.equal(await env.scheduler.export_image({ width: 7 }), 'data:image/png;base64,WEBGPU:7');
        assert.equal(rasterizer.created.length, 0, 'WebGPU 接管时不再走 Canvas2D 栅格化');
    });

    test('WebGPU 可用但尚未初始化 → 仍路由到 WebGPU 助手，且不加载 wgpu 模块', async () => {
        const rasterizer = createRasterizer();
        const env = buildReal({
            annotationBackend: 'webgpu',
            rasterizer,
            exportImage: () => 'data:image/png;base64,WEBGPU-PRE-INIT',
        });
        setNavigator({ gpu: createFakeGpu().gpu });
        assert.equal(env.scheduler.phase, 'undecided');
        assert.equal(await env.scheduler.export_image({}), 'data:image/png;base64,WEBGPU-PRE-INIT');
        assert.equal(env.scheduler.phase, 'undecided', '导出不得触发后端决策');
        assert.deepEqual(env.integrationCalls, [], '导出不得触发动态 import');
        assert.equal(rasterizer.created.length, 0);
    });

    test('未注入助手时 WebGPU 导出委托 Canvas2D 旧算法助手', async () => {
        const rasterizer = createRasterizer();
        const env = buildReal({
            annotationBackend: 'webgpu',
            rasterizer,
            schedulerWiresWebgpu: true,
        });
        setNavigator({ gpu: createFakeGpu().gpu });
        assert.equal(await env.scheduler.export_image({ strokes: [drawStroke()], width: 4, height: 4 }),
            'data:image/png;base64,LEGACY-RASTER');
        assert.equal(rasterizer.created.length, 1, '回落到旧算法栅格化助手');
        assert.equal(env.scheduler.phase, 'undecided', '导出不触发后端决策');
        assert.deepEqual(env.integrationCalls, []);
    });

    test('回退后（初始化失败）导出走 Canvas2D 路径', async () => {
        const rasterizer = createRasterizer();
        const env = buildReal({ annotationBackend: 'webgpu', rasterizer, failIntegration: true });
        setNavigator({ gpu: createFakeGpu().gpu });
        assert.equal(await env.scheduler.init(), false, '接入层创建失败');
        assert.equal(await env.scheduler.export_image({ strokes: [drawStroke()] }),
            'data:image/png;base64,LEGACY-RASTER');
        assert.equal(env.scheduler.active_backend, BACKEND_CANVAS2D);
    });

    test('后端导出抛错 → 调度器返回 null 不向上抛', async () => {
        const rasterizer = createRasterizer();
        const env = buildReal({
            annotationBackend: 'webgpu',
            rasterizer,
            exportImage: () => { throw new Error('fake: 读回失败'); },
        });
        setNavigator({ gpu: createFakeGpu().gpu });
        assert.equal(await env.scheduler.export_image({}), null);
    });

    test('destroy 之后 export_image 返回 null', async () => {
        const rasterizer = createRasterizer();
        const env = buildReal({ annotationBackend: 'canvas2d', rasterizer });
        env.scheduler.destroy();
        assert.equal(await env.scheduler.export_image({ strokes: [drawStroke()] }), null);
        assert.equal(rasterizer.created.length, 0);
    });
});

// ==================== destroy 幂等 ====================

describe('destroy 幂等（真实后端）', () => {
    test('Canvas2D 后端：重复 destroy 幂等，之后 render/sync 为空路径', async () => {
        const env = buildReal({ annotationBackend: 'canvas2d' });
        assert.equal(await env.canvas2d.render_strokes([], {}), true);
        env.canvas2d.destroy();
        env.canvas2d.destroy();
        assert.equal(env.canvas2d.available, false);
        assert.equal(env.canvas2d.destroyed, true);
        assert.equal(env.canvas2d.stats.destroyed, true);
        assert.equal(await env.canvas2d.render_strokes([], {}), false);
        assert.equal(env.canvas2d.sync_view({}), false);
    });

    test('WebGPU 后端：重复 destroy 只销毁接入层一次', async () => {
        const env = buildReal({ annotationBackend: 'webgpu' });
        setNavigator({ gpu: createFakeGpu().gpu });
        assert.equal(await env.webgpu.init(), true);
        env.webgpu.destroy();
        env.webgpu.destroy();
        assert.equal(env.webgpu.destroyed, true);
        assert.equal(env.webgpu.available, false);
        assert.equal(env.integrationCalls.filter((c) => c[0] === 'destroy').length, 1);
        assert.equal(await env.webgpu.init(), false);
        assert.equal(await env.webgpu.render_strokes([], {}), false);
        assert.equal(env.webgpu.sync_view({}), false);
        assert.equal(env.webgpu.stats.destroyed, true);
    });

    test('调度器：二次 destroy 不重复销毁任一后端', async () => {
        const env = buildReal({ annotationBackend: 'webgpu' });
        setNavigator({ gpu: createFakeGpu().gpu });
        await env.scheduler.init();
        await env.scheduler.render_strokes([drawStroke()], {});
        assert.equal(env.scheduler.backends.canvas2d, null, '接管期间未装配 Canvas2D 后端');
        env.scheduler.destroy();
        env.scheduler.destroy();
        env.scheduler.destroy();
        assert.equal(env.scheduler.destroyed, true);
        assert.equal(env.integrationCalls.filter((c) => c[0] === 'destroy').length, 1, '接入层只销毁一次');
        assert.equal(await env.scheduler.render_strokes([], {}), false);
        assert.equal(env.scheduler.sync_view({}), false);
        assert.equal(await env.scheduler.export_image({}), null);
    });

    test('装配过 Canvas2D 后端后：调度器 destroy 只销毁它一次', async () => {
        const env = buildReal({ annotationBackend: 'webgpu' });
        setNavigator({ gpu: createFakeGpu().gpu });
        await env.scheduler.init();
        env.scheduler.fallback_to_canvas2d('测试：强制回退');
        await env.scheduler.render_strokes([drawStroke()], {});
        assert.equal(env.scheduler.backends.canvas2d.destroyed, false);
        env.scheduler.destroy();
        env.scheduler.destroy();
        assert.equal(env.scheduler.backends.canvas2d.destroyed, true, 'Canvas2D 后端只被销毁一次（幂等）');
        assert.equal(env.canvas2d.stats.destroyed, true);
    });

    test('destroy 后再 init 仍返回 false（不复活后端）', async () => {
        const env = buildReal({ annotationBackend: 'webgpu' });
        setNavigator({ gpu: createFakeGpu().gpu });
        await env.scheduler.init();
        env.scheduler.destroy();
        assert.equal(await env.scheduler.init(), false);
        assert.equal(env.scheduler.available, false);
        assert.equal(env.scheduler.initialized, false);
        assert.equal(env.integrationCalls.filter((c) => c[0] === 'create_wgpu_integration').length, 1,
            '不得重新创建接入层');
    });
});

// ==================== 統一接口形狀 ====================

describe('統一接口形狀（三层一致）', () => {
    test('调度器成员齐备', () => {
        const env = buildReal({});
        const s = env.scheduler;
        assert.equal(s.name, 'render-backend');
        for (const fn of ['init', 'render_strokes', 'sync_view', 'export_image', 'destroy']) {
            assert.equal(typeof s[fn], 'function', `scheduler.${fn}`);
        }
        assert.ok(s.stats && typeof s.stats === 'object');
        assert.equal(typeof s.available, 'boolean');
        assert.equal(s.active_backend, BACKEND_CANVAS2D);
        assert.equal(s.initialized, false);
    });

    test('Canvas2D 后端成员齐备', () => {
        const env = buildReal({});
        const b = env.canvas2d;
        assert.equal(b.name, 'canvas2d');
        for (const fn of ['init', 'render_strokes', 'sync_view', 'export_image', 'destroy']) {
            assert.equal(typeof b[fn], 'function', `canvas2d.${fn}`);
        }
        assert.ok(b.stats && typeof b.stats === 'object');
        assert.equal(b.available, true);
        assert.equal(b.stats.backend, 'canvas2d');
    });

    test('WebGPU 后端成员齐备', () => {
        const env = buildReal({ annotationBackend: 'webgpu' });
        setNavigator({ gpu: createFakeGpu().gpu });
        const b = env.webgpu;
        assert.equal(b.name, 'webgpu');
        for (const fn of ['init', 'render_strokes', 'sync_view', 'export_image', 'destroy']) {
            assert.equal(typeof b[fn], 'function', `webgpu.${fn}`);
        }
        assert.ok(b.stats && typeof b.stats === 'object');
        assert.equal(b.available, true);
        assert.equal(b.failed, false);
        assert.equal(b.stats.backend, 'webgpu');
    });

    test('接管时调度器 active_backend 与活动后端的 name 一致', async () => {
        const env = buildReal({ annotationBackend: 'webgpu' });
        setNavigator({ gpu: createFakeGpu().gpu });
        assert.equal(await env.scheduler.init(), true);
        assert.equal(env.scheduler.active_backend, BACKEND_WEBGPU);
        assert.equal(env.scheduler.backends.webgpu.name, 'webgpu');
        await env.scheduler.render_strokes([drawStroke()], { scale: 2 });
        assert.equal(env.scheduler.backends.canvas2d, null, '接管期间 Canvas2D 后端未装配');
    });

    test('回退时调度器 active_backend 与活动后端的 name 一致', async () => {
        const env = buildReal({ annotationBackend: 'webgpu' });
        setNavigator({ gpu: createFakeGpu().gpu });
        await env.scheduler.init();
        await env.scheduler.render_strokes([], {});   // render_all 返回 true → 仍接管
        assert.equal(env.scheduler.active_backend, BACKEND_WEBGPU);
        // 手工触发整体回退
        assert.equal(env.scheduler.fallback_to_canvas2d('测试：强制回退'), true);
        assert.equal(env.scheduler.active_backend, BACKEND_CANVAS2D);
        await env.scheduler.render_strokes([drawStroke()], {});
        assert.equal(env.scheduler.backends.canvas2d.name, 'canvas2d');
    });

    test('webgpu-backend.js 顶部注释所记录的导出委托过渡方案仍在调度器内生效', () => {
        const src = readRenderBackendSource('webgpu-backend.js');
        assert.ok(/export_image/.test(src), 'WebGPU 后端应保留 export_image 接口');
        assert.ok(/readbackPng|委托/.test(src), '应记录导出委托/读回的过渡说明');
    });
});