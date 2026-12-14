/**
 * canvas/render-backend/index.js — 渲染后端调度器：隔离性与加载契约
 *
 * 覆盖（本文件，隔离性）：
 *  - 回退时 Canvas2D 瓦片钩子被**精确调用一次**（不重复、不漏绘）；
 *  - Canvas2D 路径不加载 wgpu 模块（真实后端 + 注入 createIntegration 间谍验证
 *    「惰性动态 import 的唯一入口未被触达」，外加静态源码导入形态断言）；
 *  - WebGPU 接管时 Canvas2D 钩子零调用；
 *  - 两个后端零共享状态（独立句柄、独立生命周期、独立统计）；
 *  - 任一时刻只有一个绘制者：回退顺序 = 先销毁 WebGPU 表面，再委派 Canvas2D；
 *  - main.js 接線的源码契约（改走调度器、不再静态引入 wgpu 接入层）。
 */
import { test, describe, beforeEach, afterEach } from 'node:test';
import assert from 'node:assert/strict';
import { join } from 'node:path';
import { installBrowserEnv } from '../../helpers/env.js';
import { createFakeGpu } from '../../helpers/fake-gpu.js';
import {
    BACKEND_CANVAS2D,
    BACKEND_WEBGPU,
    SCHEDULER_PHASES,
    create_render_backend_scheduler,
} from '../../../src/modules/canvas/render-backend/index.js';
import { create_canvas2d_backend } from '../../../src/modules/canvas/render-backend/canvas2d-backend.js';
import { create_webgpu_backend } from '../../../src/modules/canvas/render-backend/webgpu-backend.js';
import {
    assertNoStaticWgpuImport,
    createConfigHarness,
    createFakeCanvas2dBackend,
    createFakeWebgpuBackend,
    createSchedulerHarness,
    createStateHarness,
    drawStroke,
    flushAsync,
    readRenderBackendSource,
    readSource,
} from './helpers.js';

installBrowserEnv();

const VIEW = { canvasX: 10, canvasY: 20, scale: 2 };

/** Node 的 navigator 不可直接赋值：保存 / 还原，避免跨用例泄漏 */
const ORIGINAL_NAVIGATOR = globalThis.navigator;
function setNavigator(props = {}) {
    Object.defineProperty(globalThis, 'navigator', {
        value: { platform: 'win32', mediaDevices: undefined, ...props },
        configurable: true,
        writable: true,
    });
}
beforeEach(() => { setNavigator(); });
afterEach(() => {
    Object.defineProperty(globalThis, 'navigator', {
        value: ORIGINAL_NAVIGATOR, configurable: true, writable: true,
    });
});

/**
 * 真实后端 + 注入 createIntegration 间谍的调度器环境。
 * createIntegration 是 wgpu-integration.js 动态 import 的**唯一替身入口**，
 * 因此它被调用即代表「wgpu 模块被加载过」，未被调用即证明 Canvas2D 路径
 * 完全没有触碰 wgpu 代码。
 */
function realBackendHarness({ annotationBackend = 'canvas2d', integrationOptions = {} } = {}) {
    const cfg = createConfigHarness({ annotationBackend });
    const st = createStateHarness([drawStroke()]);
    const log = [];
    const canvasCalls = [];
    const hooks = {
        renderAllStrokes: async (bounds) => {
            log.push(['renderAllStrokes', bounds]);
            canvasCalls.push(['renderAllStrokes', bounds]);
        },
        updateTileDpr: () => {},
        updateOverlayDpr: () => {},
        onFallback: (reason) => {
            log.push(['onFallback', reason]);
            canvasCalls.push(['onFallback', reason]);
        },
    };
    const integrationCalls = [];
    const integration = {
        label: 'fake-integration',
        stats: { drawCalls: 0 },
        get enabled() { return integrationOptions.enabled !== false; },
        get failed() { return !!integrationOptions.failed; },
        get fail_reason() { return integrationOptions.failReason || ''; },
        async render_all(...args) {
            integrationCalls.push(['render_all', ...args]);
            if (integrationOptions.renderAllThrows) throw new Error('fake: render_all 抛错');
            if (integrationOptions.renderAllResult === false) return false;
            return true;
        },
        sync_view(...args) { integrationCalls.push(['sync_view', ...args]); return true; },
        destroy() { integrationCalls.push(['destroy']); },
    };
    const createIntegration = (opts) => {
        integrationCalls.push(['create_wgpu_integration', opts]);
        if (integrationOptions.factoryThrows) throw new Error('fake: create_wgpu_integration 抛错');
        return integration;
    };
    const canvas2d = create_canvas2d_backend({
        getState: st.getState, getConfig: cfg.getConfig, getStrokes: st.getStrokes, hooks,
    });
    const webgpu = create_webgpu_backend({
        container: null,
        getConfig: cfg.getConfig,
        getState: st.getState,
        getStrokes: st.getStrokes,
        createIntegration,
        exportImage: () => 'data:image/png;base64,LEGACY',
    });
    const scheduler = create_render_backend_scheduler({
        container: null,
        getConfig: cfg.getConfig,
        getState: st.getState,
        getStrokes: st.getStrokes,
        hooks,
        createCanvas2dBackend: () => canvas2d,
        createWebgpuBackend: () => webgpu,
        logger: { info() {}, warn() {} },
    });
    return { scheduler, cfg: cfg.config, state: st.state, hooks, canvasCalls, log, integrationCalls, integration, canvas2d, webgpu };
}

/** 从合并事件日志里取某事件的下标 */
function logIndex(log, name) {
    return log.findIndex((e) => e[0] === name);
}

describe('回退时 Canvas2D 钩子被精确调用一次', () => {
    test('运行期失败：renderAllStrokes 恰被调用一次（无重复补绘）', async () => {
        const env = realBackendHarness({
            annotationBackend: 'webgpu',
            integrationOptions: { renderAllResult: false },
        });
        setNavigator({ gpu: createFakeGpu().gpu });
        assert.equal(await env.scheduler.init(), true);

        assert.equal(await env.scheduler.render_strokes([drawStroke()], VIEW), true);
        assert.equal(env.scheduler.active_backend, BACKEND_CANVAS2D);
        assert.equal(env.scheduler.fell_back, true);
        assert.equal(
            env.canvasCalls.filter((c) => c[0] === 'renderAllStrokes').length,
            1,
            '回退帧必须由 Canvas2D 精确补绘一次'
        );
        assert.equal(env.integrationCalls.filter((c) => c[0] === 'render_all').length, 1);
        assert.equal(env.integrationCalls.filter((c) => c[0] === 'destroy').length, 1);
    });

    test('运行期失败后再次渲染：钩子每帧一次、WebGPU 零重试', async () => {
        const env = realBackendHarness({ annotationBackend: 'webgpu', integrationOptions: { renderAllResult: false } });
        setNavigator({ gpu: createFakeGpu().gpu });
        await env.scheduler.render_strokes([drawStroke()], VIEW);   // 失败 → 回退
        await env.scheduler.render_strokes([drawStroke()], VIEW);   // Canvas2D
        await env.scheduler.render_strokes([drawStroke()], VIEW);   // Canvas2D
        assert.equal(env.integrationCalls.filter((c) => c[0] === 'render_all').length, 1,
            'sticky：WebGPU 只被尝试一次');
        assert.equal(env.canvasCalls.filter((c) => c[0] === 'renderAllStrokes').length, 3);
        assert.equal(env.canvasCalls.filter((c) => c[0] === 'onFallback').length, 1);
    });
});

describe('Canvas2D 路径不加载 wgpu 模块', () => {
    test('开关关闭：createIntegration 从未被调用（动态 import 未触发）', async () => {
        const env = realBackendHarness({ annotationBackend: 'canvas2d' });
        setNavigator({ gpu: createFakeGpu().gpu });   // 即使有 GPU 也不走
        assert.equal(await env.scheduler.init(), false);
        assert.equal(await env.scheduler.render_strokes([drawStroke()], VIEW), true);
        assert.equal(env.scheduler.sync_view(VIEW), false);
        assert.equal(env.scheduler.webgpu_attempted, false);
        assert.deepEqual(env.integrationCalls, [], 'canvas2d 路径不得加载 wgpu 接入层');
        assert.equal(env.scheduler.backends.webgpu, null, '连 WebGPU 后端都不创建');
    });

    test('无 navigator.gpu：开关为 webgpu 也不加载 wgpu 模块', async () => {
        const env = realBackendHarness({ annotationBackend: 'webgpu' });
        setNavigator();   // 无 gpu
        assert.equal(await env.scheduler.init(), false);
        assert.equal(await env.scheduler.render_strokes([drawStroke()], VIEW), true);
        assert.deepEqual(env.integrationCalls, [], 'navigator.gpu 缺失时零 GPU 触碰');
    });

    test('WebGPU 接管时才经动态 import 加载接入层（且只一次）', async () => {
        const env = realBackendHarness({ annotationBackend: 'webgpu' });
        setNavigator({ gpu: createFakeGpu().gpu });
        assert.equal(await env.scheduler.init(), true);
        assert.equal(env.integrationCalls.filter((c) => c[0] === 'create_wgpu_integration').length, 1);
        await env.scheduler.render_strokes([drawStroke()], VIEW);
        assert.equal(env.integrationCalls.filter((c) => c[0] === 'create_wgpu_integration').length, 1,
            '接入层只创建一次（复用）');
    });

    test('静态导入形态：canvas2d-backend.js / index.js 无 wgpu 导入语句', () => {
        assertNoStaticWgpuImport(assert, readRenderBackendSource('canvas2d-backend.js'));
        assertNoStaticWgpuImport(assert, readRenderBackendSource('index.js'));
        const c2d = readRenderBackendSource('canvas2d-backend.js');
        assert.ok(!/from\s+'\.\.\/wgpu\//.test(c2d), 'canvas2d-backend.js 不得 import wgpu 模块');
        assert.ok(!/import\s*\(/.test(c2d), 'canvas2d-backend.js 不得动态 import wgpu 模块');
        const idx = readRenderBackendSource('index.js');
        assert.ok(!/from\s+'\.\.\/wgpu\//.test(idx), 'index.js 不得 import wgpu 模块');
        assert.ok(!/import\s*\(/.test(idx), 'index.js 不得动态 import wgpu 模块（只做策略）');
    });

    test('webgpu-backend.js 对 wgpu 接入层只能是惰性动态 import', () => {
        const src = readRenderBackendSource('webgpu-backend.js');
        assert.ok(/import\('\.\.\/wgpu\/wgpu-integration\.js'\)/.test(src),
            'wgpu-integration 必须以动态 import 形式加载');
        // 该动态 import 必须位于惰性加载函数内，不得在模块顶层执行
        assert.ok(!/^\s*await\s+import\('\.\.\/wgpu/m.test(src), '顶层不得 await import wgpu 模块');
        assert.ok(!/^\s*const\s+\w+\s*=\s*import\('\.\.\/wgpu/m.test(src), '顶层不得预取 wgpu 模块');
    });

    test('main.js 不再静态引入 wgpu 接入层，改走调度器', () => {
        const src = readSource(join('src', 'main.js'));
        assert.ok(!/from\s+'\.\/modules\/canvas\/wgpu\/wgpu-integration\.js'/.test(src),
            'main.js 不得再静态 import create_wgpu_integration（否则 Canvas2D 路径也会加载 wgpu 代码）');
        assert.ok(/from\s+'\.\/modules\/canvas\/render-backend\/index\.js'/.test(src),
            'main.js 应 import 渲染后端调度器');
        assert.ok(/create_render_backend_scheduler/.test(src));
    });
});

describe('WebGPU 接管时 Canvas2D 零调用', () => {
    test('正常渲染期间瓦片钩子与 Canvas2D 后端都不被触达', async () => {
        const env = realBackendHarness({ annotationBackend: 'webgpu' });
        setNavigator({ gpu: createFakeGpu().gpu });
        assert.equal(await env.scheduler.render_strokes([drawStroke()], VIEW), true);
        assert.equal(env.scheduler.active_backend, BACKEND_WEBGPU);
        assert.deepEqual(env.canvasCalls, [], '接管期间不得触发既有瓦片管线');
        assert.equal(env.scheduler.backends.canvas2d, null, '未创建 Canvas2D 后端');
        assert.equal(env.scheduler.sync_view(VIEW), true);
        assert.deepEqual(env.canvasCalls, [], 'sync_view 也不得触发瓦片管线');
    });

    test('Canvas2D 路径下 WebGPU 后端零调用', async () => {
        const env = realBackendHarness({ annotationBackend: 'canvas2d' });
        await env.scheduler.render_strokes([drawStroke()], VIEW);
        assert.equal(env.scheduler.active_backend, BACKEND_CANVAS2D);
        assert.deepEqual(env.integrationCalls, []);
    });
});

describe('零共享状态', () => {
    test('两个后端是独立句柄，销毁其一不影响另一个', () => {
        const cfg = createConfigHarness({ annotationBackend: 'webgpu' });
        setNavigator({ gpu: createFakeGpu().gpu });
        const st = createStateHarness();
        const noop = () => {};
        const canvas2d = create_canvas2d_backend({
            getState: st.getState, getConfig: cfg.getConfig, getStrokes: st.getStrokes,
            hooks: { renderAllStrokes: noop, updateTileDpr: noop, updateOverlayDpr: noop },
        });
        const webgpu = create_webgpu_backend({
            container: null, getConfig: cfg.getConfig, getState: st.getState, getStrokes: st.getStrokes,
            createIntegration: () => ({ enabled: true, render_all: async () => true, sync_view: () => true, destroy: noop, stats: {} }),
        });
        assert.notEqual(canvas2d, webgpu);
        canvas2d.destroy();
        assert.equal(canvas2d.available, false);
        assert.equal(webgpu.available, true, 'Canvas2D 的销毁不传染 WebGPU 后端');
        webgpu.destroy();
        assert.equal(webgpu.available, false);
        assert.equal(canvas2d.available, false);
        // 统计各自独立
        assert.equal(canvas2d.stats.backend, 'canvas2d');
        assert.equal(webgpu.stats.backend, 'webgpu');
    });

    test('调度器为两个后端分别装配状态，互不注入', () => {
        const env = createSchedulerHarness({ config: { annotationBackend: 'webgpu' } });
        assert.equal(env.scheduler.backends.webgpu, null, '未初始化前两端均为空');
        assert.equal(env.scheduler.backends.canvas2d, null);
    });

    test('回退后 Canvas2D 存活而 WebGPU 已销毁（状态不互相覆盖）', async () => {
        const env = createSchedulerHarness({
            config: { annotationBackend: 'webgpu' },
            webgpuOptions: { initResult: false },
        });
        setNavigator({ gpu: createFakeGpu().gpu });
        await env.scheduler.init();
        assert.equal(env.scheduler.backends.webgpu.destroyed, true);
        assert.equal(env.scheduler.backends.canvas2d, null, '尚未渲染则 Canvas2D 后端也未装配');
        await env.scheduler.render_strokes([drawStroke()], VIEW);
        assert.equal(env.scheduler.backends.webgpu.destroyed, true);
        assert.equal(env.scheduler.backends.canvas2d.destroyed, false);
        assert.equal(env.scheduler.backends.canvas2d.available, true, 'Canvas2D 接管后可继续渲染');
        assert.equal(env.canvasCalls.filter((c) => c[0] === 'renderAllStrokes').length, 1);
    });
});

describe('同一表面不并存两个绘制者', () => {
    test('回退顺序：先销毁 WebGPU 表面，再委派 Canvas2D 渲染', async () => {
        setNavigator({ gpu: createFakeGpu().gpu });
        const merged = [];
        const hooks = {
            renderAllStrokes: async () => { merged.push('canvas2d:renderAllStrokes'); },
            updateTileDpr: () => {},
            updateOverlayDpr: () => {},
            onFallback: () => { merged.push('scheduler:onFallback'); },
        };
        const cfg = createConfigHarness({ annotationBackend: 'webgpu' });
        const st = createStateHarness();
        const canvas2d = createFakeCanvas2dBackend({ hooks });
        const webgpu = createFakeWebgpuBackend({ initResult: true, renderResult: false });
        // 在 WebGPU 替身上挂「销毁即记录」的钩子（保持替身其余语义不变）
        const originalDestroy = webgpu.destroy.bind(webgpu);
        webgpu.destroy = () => { merged.push('webgpu:destroy'); originalDestroy(); };
        const scheduler = create_render_backend_scheduler({
            container: null,
            getConfig: cfg.getConfig,
            getState: st.getState,
            getStrokes: st.getStrokes,
            hooks,
            createCanvas2dBackend: () => canvas2d,
            createWebgpuBackend: () => webgpu,
            logger: { info() {}, warn() {} },
        });

        await scheduler.render_strokes([drawStroke()], VIEW);
        assert.deepEqual(merged, [
            'webgpu:destroy',
            'scheduler:onFallback',
            'canvas2d:renderAllStrokes',
        ], '先销毁 GPU 表面、再进入回退态、最后交棒 Canvas2D');
        assert.equal(scheduler.active_backend, BACKEND_CANVAS2D);
    });

    test('sync_view 回退也是先销毁 GPU 表面再补绘', async () => {
        const env = createSchedulerHarness({
            config: { annotationBackend: 'webgpu' },
            webgpuOptions: { throwOnSync: true },
        });
        setNavigator({ gpu: createFakeGpu().gpu });
        await env.scheduler.init();
        const canvasCall = env.canvasCalls.filter((c) => c[0] === 'renderAllStrokes').length;
        assert.equal(env.scheduler.sync_view(VIEW), false);
        assert.ok(env.webgpu.destroyed, 'GPU 表面已销毁');
        await flushAsync();
        assert.equal(env.canvasCalls.filter((c) => c[0] === 'renderAllStrokes').length, canvasCall + 1);
    });
});

describe('main.js 接線契約（只读源码断言）', () => {
    test('main_wgpu_render_all / sync_view 改走调度器', () => {
        const src = readSource(join('src', 'main.js'));
        assert.ok(/main_get_render_backend\(\)\s*$/m.test(src) || /main_get_render_backend\(\)\./.test(src),
            'main.js 应经 main_get_render_backend() 取调度器');
        assert.ok(/backend\.render_strokes\(state\.strokeHistory/.test(src),
            'main_wgpu_render_all 应委托调度器的 render_strokes');
        assert.ok(/\.sync_view\(\{/.test(src), 'main_wgpu_sync_view 应委托调度器的 sync_view');
        assert.ok(/main_repair_tiles_after_fallback/.test(src),
            '回退后由 main.js 补齐瓦片表面');
        assert.ok(/function main_render_tiles\(/.test(src), '既有瓦片主体应保留为 main_render_tiles');
    });

    test('main.js 不再直接持有接入层实例与旁路标志', () => {
        const src = readSource(join('src', 'main.js'));
        assert.ok(!/wgpuBypassTiles/.test(src), '旁路标志应替换为调度器的 active_backend 决策');
        assert.ok(!/wgpuAnnotation/.test(src), '接入层实例应收敛到调度器内部');
    });

    test('main.js 通过 onFallback 钩子收敛回退语义', () => {
        const src = readSource(join('src', 'main.js'));
        assert.ok(/onFallback:/.test(src), 'main.js 应注入 onFallback 钩子');
        assert.ok(/main_wgpu_fallback_to_canvas2d/.test(src), '保留 fallback 入口');
    });
});