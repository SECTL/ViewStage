/**
 * canvas/render-backend — WebGPU 运行期失败通知链（调度器 sticky 回退）
 *
 * 背景（真机事故）：WebGPU 校验错误类失败不抛 JS 异常 / 或经 sync_view
 * fire-and-forget 异步发生——到不了 render_strokes 的返回值，调度器全认为健康，
 * 画布永久空白。修复契约：
 *  - integration.render_all 的 catch 是唯一汇聚点 → onRuntimeFailure(failReason)；
 *  - webgpu-backend 注入 onRuntimeFailure：置 failed/fail_reason 后调用 onFailure；
 *  - 调度器 ensure_webgpu 注入 onFailure → handle_webgpu_runtime_failure：
 *    phase 仍为 WEBGPU 时立即 sticky 回退（onFallback 只跑一次）+ 异步全量补绘
 *    delegate_canvas2d(null, {})（读全局笔画，含最新一笔）；
 *  - render_strokes 同步失败路径防重复委派：await 期间钩子已回退+补绘 →
 *    只委派一次（handled 去重）；钩子未触发（旧路径）→ 照旧委派 (strokes, view)。
 *
 * 本文件用**真实** create_webgpu_backend + 假 createIntegration（捕获注入的
 * onRuntimeFailure，按真实 integration 的 catch 行为触发）验证全链。
 */
import { test, describe, beforeEach, afterEach } from 'node:test';
import assert from 'node:assert/strict';
import { installBrowserEnv } from '../../helpers/env.js';
import { createFakeGpu } from '../../helpers/fake-gpu.js';
import {
    SCHEDULER_PHASES,
    create_render_backend_scheduler,
} from '../../../src/modules/canvas/render-backend/index.js';
import { create_webgpu_backend } from '../../../src/modules/canvas/render-backend/webgpu-backend.js';
import {
    createConfigHarness,
    createStateHarness,
    createFakeCanvas2dBackend,
    drawStroke,
    flushAsync,
    hookCount,
} from './helpers.js';

installBrowserEnv();

const VIEW = { canvasX: 10, canvasY: 20, scale: 2 };

/** Node 的 navigator 不可直接赋值：按原始值保存 / 还原 */
const ORIGINAL_NAVIGATOR = globalThis.navigator;
function setNavigator(props = {}) {
    Object.defineProperty(globalThis, 'navigator', {
        value: { platform: 'win32', mediaDevices: undefined, ...props },
        configurable: true,
        writable: true,
    });
}
beforeEach(() => { setNavigator({ gpu: createFakeGpu().gpu }); });
afterEach(() => {
    Object.defineProperty(globalThis, 'navigator', {
        value: ORIGINAL_NAVIGATOR, configurable: true, writable: true,
    });
});

/**
 * 装配「真实 webgpu-backend + 假 integration + 假 canvas2d」的调度器环境。
 * 假 integration 按真实 integration 的失败行为设计：
 *  - renderAllResult=false + notifyOnFailure=true：render_all 先调用注入的
 *    onRuntimeFailure（真实 integration 的 catch 行为），再返回 false 且 failed=true；
 *  - renderAllResult=false + notifyOnFailure=false：仅返回 false（旧路径，不通知）。
 * @returns {Object} 环境句柄
 */
function harness({ renderAllResult = true, notifyOnFailure = false, failReason = 'fake: 运行期失败' } = {}) {
    const cfg = createConfigHarness({ annotationBackend: 'webgpu', canvasW: 100, canvasH: 200 });
    const st = createStateHarness([drawStroke()]);
    const canvasCalls = [];
    const hooks = {
        renderAllStrokes: async (bounds) => { canvasCalls.push(['renderAllStrokes', bounds]); },
        updateTileDpr: (scale) => canvasCalls.push(['updateTileDpr', scale]),
        updateOverlayDpr: (scale) => canvasCalls.push(['updateOverlayDpr', scale]),
        onFallback: (reason) => { canvasCalls.push(['onFallback', reason]); },
    };
    const canvas2d = createFakeCanvas2dBackend({ hooks });

    let integrationOpts = null;   // createIntegration 收到的选项（含 onRuntimeFailure）
    let integrationFailed = false;
    const integration = {
        get enabled() { return true; },
        get failed() { return integrationFailed; },
        get fail_reason() { return failReason; },
        async render_all(strokes, view) {
            if (!renderAllResult && notifyOnFailure && typeof integrationOpts.onRuntimeFailure === 'function') {
                integrationFailed = true;
                integrationOpts.onRuntimeFailure(failReason);   // 真实 integration 的 catch 行为
            }
            return renderAllResult;
        },
        sync_view() { return true; },
        destroy() { canvasCalls.push(['integration:destroy']); },
        stats: {},
    };
    const createIntegration = (opts) => { integrationOpts = opts; return integration; };

    // 真实 webgpu-backend 在调度器工厂内创建——调度器注入的 onFailure 必须转发，
    // 否则运行期失败通知链（onRuntimeFailure → onFailure → handle_...）断裂
    let webgpuBackend = null;
    const scheduler = create_render_backend_scheduler({
        container: null,
        getConfig: cfg.getConfig,
        getState: st.getState,
        getStrokes: st.getStrokes,
        hooks,
        createCanvas2dBackend: () => canvas2d,
        createWebgpuBackend: (opts) => {
            webgpuBackend = create_webgpu_backend({
                container: opts.container,
                getConfig: opts.getConfig,
                getState: opts.getState,
                getStrokes: opts.getStrokes,
                createIntegration,
                onFailure: opts.onFailure,
            });
            return webgpuBackend;
        },
        logger: { info() {}, warn() {} },
    });
    return { scheduler, canvas2d, canvasCalls, integration,
        get webgpu() { return webgpuBackend; },
        get integrationOpts() { return integrationOpts; } };
}

const renderedOnce = (env) => env.canvas2d.calls.filter((c) => c[0] === 'render_strokes');

// ==================== 钩子触发：异步失败（到不了 render_strokes 返回值） ====================

describe('onRuntimeFailure 钩子触发 → 立即 sticky 回退 + 全量补绘', () => {
    test('WEBGPU 接管后钩子触发（模拟 sync_view fire-and-forget 失败）：回退 + 补绘各恰好一次', async () => {
        const env = harness();
        assert.equal(await env.scheduler.init(), true);
        assert.equal(env.scheduler.phase, SCHEDULER_PHASES.WEBGPU);

        // 模拟 integration 运行期失败（不经 render_strokes：sync_view 异步路径同此汇聚点）
        env.integrationOpts.onRuntimeFailure('fake: 纹理超限静默失败');

        assert.equal(env.scheduler.phase, SCHEDULER_PHASES.CANVAS2D);
        assert.equal(env.scheduler.fell_back, true);
        assert.equal(env.scheduler.fallback_reason, 'fake: 纹理超限静默失败');
        assert.equal(env.webgpu.failed, true, '后端 failed 同步置位');
        assert.equal(env.webgpu.fail_reason, 'fake: 纹理超限静默失败');
        assert.equal(env.webgpu.destroyed, true, 'WebGPU 表面已销毁');
        assert.equal(hookCount(env, 'onFallback'), 1, 'onFallback 恰好一次');
        assert.deepEqual(env.canvasCalls.find((c) => c[0] === 'onFallback')[1],
            'fake: 纹理超限静默失败');

        // 异步全量补绘：delegate_canvas2d(null, {}) 恰好一次（读全局笔画恢复历史）
        await flushAsync();
        assert.equal(hookCount(env, 'renderAllStrokes'), 1, 'Canvas2D 补绘恰好一次');
        assert.equal(renderedOnce(env).length, 1);
        assert.deepEqual(renderedOnce(env)[0][1], null, '补绘 strokes=null（瓦片管线读全局历史）');
        assert.deepEqual(renderedOnce(env)[0][2], {});

        // 重复触发（幂等）：不再回退、不再补绘
        env.integrationOpts.onRuntimeFailure('fake: 再次失败');
        await flushAsync();
        assert.equal(hookCount(env, 'onFallback'), 1, 'onFallback 仍只一次');
        assert.equal(hookCount(env, 'renderAllStrokes'), 1, '不重复补绘');
        assert.equal(env.scheduler.fallback_reason, 'fake: 纹理超限静默失败', 'reason 保留首次');
    });

    test('空 reason → 默认文案（回退原因与后端 fail_reason 一致）', async () => {
        const env = harness();
        await env.scheduler.init();
        env.integrationOpts.onRuntimeFailure('');
        assert.equal(env.scheduler.fell_back, true);
        assert.equal(env.scheduler.fallback_reason, 'WebGPU 运行期失败');
        assert.equal(env.webgpu.fail_reason, 'WebGPU 运行期失败', '空 reason 用默认文案');
    });
});

// ==================== render_strokes 同步失败：防重复委派 ====================

describe('render_strokes 同步失败 + 钩子已回退 → 只委派一次（handled 去重）', () => {
    test('钩子在 await 期间已回退+补绘 → render_strokes 返回 true 且 Canvas2D 只补绘一次', async () => {
        const env = harness({ renderAllResult: false, notifyOnFailure: true, failReason: 'fake: document 渲染失败' });
        assert.equal(await env.scheduler.init(), true);

        const ok = await env.scheduler.render_strokes([drawStroke()], VIEW);
        assert.equal(ok, true, '语义：本次渲染已由某后端完成（钩子补绘）');
        assert.equal(env.scheduler.phase, SCHEDULER_PHASES.CANVAS2D);
        assert.equal(env.scheduler.fell_back, true);
        assert.equal(env.scheduler.fallback_reason, 'fake: document 渲染失败');

        await flushAsync();
        assert.equal(hookCount(env, 'onFallback'), 1, 'onFallback 恰好一次（钩子 + 幂等重入）');
        assert.equal(hookCount(env, 'renderAllStrokes'), 1,
            'Canvas2D 恰好补绘一次（钩子已全量重绘，render_strokes 不得再委派）');
        assert.equal(renderedOnce(env).length, 1);
        // 钩子补绘读全局笔画（strokes=null）；若去重失效会出现第二次 (strokes, VIEW) 委派
        assert.equal(env.webgpu.failed, true, '后端 failed 置位');
        assert.equal(env.webgpu.fail_reason, 'fake: document 渲染失败');
    });

    test('钩子未触发（旧路径：后端仅返回 false）→ 照旧委派一次 (strokes, view)', async () => {
        const env = harness({ renderAllResult: false, notifyOnFailure: false });
        assert.equal(await env.scheduler.init(), true);

        const strokes = [drawStroke()];
        const ok = await env.scheduler.render_strokes(strokes, VIEW);
        assert.equal(ok, true, '回退后由 Canvas2D 渲染');
        assert.equal(env.scheduler.fell_back, true);
        assert.equal(env.scheduler.fallback_reason, 'render_strokes 失败',
            '无 fail_reason 时用调度器默认文案');
        await flushAsync();
        assert.equal(hookCount(env, 'onFallback'), 1);
        assert.equal(hookCount(env, 'renderAllStrokes'), 1, '照旧委派一次');
        const call = renderedOnce(env)[0];
        assert.equal(call[1], strokes, '旧行为：原 strokes 透传（仅诊断，瓦片管线读全局历史）');
        assert.deepEqual(call[2], VIEW);
    });
});

// ==================== webgpu-backend 的 onFailure 接线（真实后端） ====================

describe('webgpu-backend onFailure 接线', () => {
    test('onRuntimeFailure 置 failed/fail_reason 后调用 onFailure；异常 reason 有兜底', async () => {
        const cfg = createConfigHarness({ annotationBackend: 'webgpu' });
        const st = createStateHarness();
        const failCalls = [];
        let opts = null;
        const webgpu = create_webgpu_backend({
            container: null,
            getConfig: cfg.getConfig,
            getState: st.getState,
            getStrokes: st.getStrokes,
            createIntegration: (o) => { opts = o; return { enabled: true, render_all: async () => true, sync_view: () => true, destroy() {}, stats: {} }; },
            onFailure: (reason) => failCalls.push(reason),
        });
        assert.equal(await webgpu.init(), true);
        assert.equal(typeof opts.onRuntimeFailure, 'function', '工厂必须收到 onRuntimeFailure');

        opts.onRuntimeFailure('fake: 运行期失败 X');
        assert.equal(webgpu.failed, true);
        assert.equal(webgpu.fail_reason, 'fake: 运行期失败 X');
        assert.deepEqual(failCalls, ['fake: 运行期失败 X'], 'onFailure 收到 fail_reason');

        // 再次触发：failed 已置位 → fail_reason 保留首次；onFailure 仍通知（不反噬）
        opts.onRuntimeFailure('fake: 第二次');
        assert.equal(webgpu.fail_reason, 'fake: 运行期失败 X');
        assert.deepEqual(failCalls, ['fake: 运行期失败 X', 'fake: 运行期失败 X']);
    });

    test('onFailure 抛错不反噬 onRuntimeFailure；空 reason 用默认文案', async () => {
        const cfg = createConfigHarness({ annotationBackend: 'webgpu' });
        const st = createStateHarness();
        let opts = null;
        const webgpu = create_webgpu_backend({
            container: null,
            getConfig: cfg.getConfig,
            getState: st.getState,
            getStrokes: st.getStrokes,
            createIntegration: (o) => { opts = o; return { enabled: true, render_all: async () => true, sync_view: () => true, destroy() {}, stats: {} }; },
            onFailure: () => { throw new Error('fake: onFailure 自身抛错'); },
        });
        assert.equal(await webgpu.init(), true);
        assert.doesNotThrow(() => opts.onRuntimeFailure(''));
        assert.equal(webgpu.failed, true);
        assert.equal(webgpu.fail_reason, 'WebGPU 运行期失败', '空 reason → 默认文案');
    });

    test('未注入 onFailure：onRuntimeFailure 仍置 failed（不抛错）', async () => {
        const cfg = createConfigHarness({ annotationBackend: 'webgpu' });
        const st = createStateHarness();
        let opts = null;
        const webgpu = create_webgpu_backend({
            container: null,
            getConfig: cfg.getConfig,
            getState: st.getState,
            getStrokes: st.getStrokes,
            createIntegration: (o) => { opts = o; return { enabled: true, render_all: async () => true, sync_view: () => true, destroy() {}, stats: {} }; },
        });
        assert.equal(await webgpu.init(), true);
        assert.doesNotThrow(() => opts.onRuntimeFailure('fake: x'));
        assert.equal(webgpu.failed, true);
        assert.equal(webgpu.fail_reason, 'fake: x');
    });
});

// ==================== 调度器状态守卫 ====================

describe('handle_webgpu_runtime_failure 状态守卫', () => {
    test('回退后（phase=CANVAS2D）钩子再次触发：零新增调用', async () => {
        const env = harness();
        await env.scheduler.init();
        env.integrationOpts.onRuntimeFailure('fake: 首次失败');
        await flushAsync();
        assert.equal(env.scheduler.phase, SCHEDULER_PHASES.CANVAS2D);
        const before = env.canvasCalls.length;   // integration:destroy + onFallback + renderAllStrokes
        env.integrationOpts.onRuntimeFailure('fake: 迟到触发');
        await flushAsync();
        assert.equal(env.canvasCalls.length, before, '回退后守卫：零新增（不重复回退/补绘）');
        assert.equal(hookCount(env, 'onFallback'), 1);
        assert.equal(hookCount(env, 'renderAllStrokes'), 1);
    });

    test('调度器销毁后钩子触发：零副作用（destroyed 守卫）', async () => {
        const env = harness();
        await env.scheduler.init();
        assert.equal(env.scheduler.phase, SCHEDULER_PHASES.WEBGPU);
        env.scheduler.destroy();
        env.integrationOpts.onRuntimeFailure('fake: 销毁后失败');
        await flushAsync();
        assert.equal(hookCount(env, 'onFallback'), 0, 'destroyed 守卫：不回退');
        assert.equal(hookCount(env, 'renderAllStrokes'), 0, 'destroyed 守卫：不补绘');
    });
});
