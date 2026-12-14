/**
 * canvas/render-backend/index.js — 渲染后端调度器：选择策略与状态机
 *
 * 覆盖（本文件，选择策略）：
 *  - 统一接口形状（name / init / render_strokes / sync_view / export_image /
 *    destroy / stats / available / active_backend）；
 *  - annotationBackend 各取值（缺省 / canvas2d / 非法值 / webgpu）与 navigator.gpu
 *    存在与否的策略分支；
 *  - WebGPU 可用时优先接管；不可用 / 初始化失败 → 整体回退；
 *  - 懒决策：render_strokes 自动触发 init、init 幂等、并发去重；
 *  - sync_view 的零副作用（未决策）、接管、无表面（非失败）、抛错回退；
 *  - destroy 幂等与销毁后的空路径；
 *  - stats 结构。
 *
 * 隔离性 / export_image 委派见同目录 isolation 与 export 测试文件。
 */
import { test, describe, beforeEach, afterEach } from 'node:test';
import assert from 'node:assert/strict';
import { installBrowserEnv } from '../../helpers/env.js';
import { createFakeGpu } from '../../helpers/fake-gpu.js';
import {
    BACKEND_CANVAS2D,
    BACKEND_PRIORITY,
    BACKEND_WEBGPU,
    SCHEDULER_PHASES,
    create_render_backend_scheduler,
} from '../../../src/modules/canvas/render-backend/index.js';
import {
    SAMPLE_BOUNDS,
    createSchedulerHarness,
    drawStroke,
    flushAsync,
    hookCount,
} from './helpers.js';

installBrowserEnv();

const VIEW = { canvasX: 10, canvasY: 20, scale: 2 };

/** Node 的 navigator 不可直接赋值：按原始值保存 / 还原，避免跨用例泄漏 */
const ORIGINAL_NAVIGATOR = globalThis.navigator;
function setNavigator(props = {}) {
    Object.defineProperty(globalThis, 'navigator', {
        value: { platform: 'win32', mediaDevices: undefined, ...props },
        configurable: true,
        writable: true,
    });
}
/** 默认无 navigator.gpu（与生产环境旧版 WebView2 一致） */
beforeEach(() => { setNavigator(); });
afterEach(() => {
    Object.defineProperty(globalThis, 'navigator', {
        value: ORIGINAL_NAVIGATOR, configurable: true, writable: true,
    });
});

/** 装一套「开关=webgpu 且 navigator.gpu 存在」的环境 */
function harnessWebgpuEnabled(webgpuOptions = {}) {
    const env = createSchedulerHarness({
        config: { annotationBackend: 'webgpu', canvasW: 100, canvasH: 200 },
        strokes: [drawStroke()],
        webgpuOptions,
    });
    setNavigator({ gpu: createFakeGpu().gpu });
    return env;
}

describe('统一接口形状', () => {
    test('暴露规范要求的全部成员', () => {
        const { scheduler } = createSchedulerHarness();
        assert.equal(scheduler.name, 'render-backend');
        for (const fn of ['init', 'render_strokes', 'sync_view', 'export_image', 'destroy']) {
            assert.equal(typeof scheduler[fn], 'function', `${fn} 应为函数`);
        }
        assert.ok(scheduler.stats && typeof scheduler.stats === 'object');
        assert.equal(typeof scheduler.available, 'boolean');
        assert.equal(typeof scheduler.active_backend, 'string');
    });

    test('附加的诊断成员（phase / preferred / fell_back / backends）齐备', () => {
        const { scheduler } = createSchedulerHarness();
        assert.equal(scheduler.phase, SCHEDULER_PHASES.UNDECIDED);
        assert.equal(scheduler.initialized, false);
        assert.equal(scheduler.requested_backend, BACKEND_CANVAS2D);
        assert.equal(scheduler.preferred_backend, BACKEND_CANVAS2D);
        assert.equal(scheduler.fell_back, false);
        assert.equal(scheduler.fallback_reason, '');
        assert.equal(scheduler.webgpu_attempted, false);
        assert.equal(scheduler.backends.webgpu, null);
        assert.equal(scheduler.backends.canvas2d, null);
    });

    test('常量清单', () => {
        assert.equal(BACKEND_WEBGPU, 'webgpu');
        assert.equal(BACKEND_CANVAS2D, 'canvas2d');
        assert.deepEqual(BACKEND_PRIORITY, ['webgpu', 'canvas2d']);
        assert.deepEqual(Object.values(SCHEDULER_PHASES).sort(), ['canvas2d', 'undecided', 'webgpu']);
    });
});

describe('策略：默认 Canvas2D（开关关闭）', () => {
    test('annotationBackend=canvas2d → 静态选择 Canvas2D，不创建 WebGPU 后端', async () => {
        const env = createSchedulerHarness({ config: { annotationBackend: 'canvas2d' } });
        assert.equal(await env.scheduler.init(), false);
        assert.equal(env.scheduler.active_backend, BACKEND_CANVAS2D);
        assert.equal(env.scheduler.phase, SCHEDULER_PHASES.CANVAS2D);
        assert.equal(env.scheduler.fell_back, false, '关闭开关不是回退');
        assert.equal(env.scheduler.available, true);
        assert.equal(env.webgpuFactoryCalls.length, 0);
        assert.equal(env.scheduler.webgpu_attempted, false);
    });

    test('annotationBackend 缺省（旧配置迁移）→ 同样 Canvas2D', async () => {
        const env = createSchedulerHarness({ config: {} });
        env.cfg.annotationBackend = undefined;
        assert.equal(env.scheduler.requested_backend, BACKEND_CANVAS2D);
        assert.equal(await env.scheduler.init(), false);
        assert.equal(env.scheduler.active_backend, BACKEND_CANVAS2D);
        assert.equal(env.webgpuFactoryCalls.length, 0);
    });

    test('annotationBackend 为非法值（如 "gpu"）→ 一律 Canvas2D', async () => {
        const env = createSchedulerHarness({ config: { annotationBackend: 'gpu' } });
        setNavigator({ gpu: createFakeGpu().gpu });   // 即使有 GPU 也不走
        assert.equal(env.scheduler.requested_backend, BACKEND_CANVAS2D);
        assert.equal(env.scheduler.preferred_backend, BACKEND_CANVAS2D);
        assert.equal(await env.scheduler.init(), false);
        assert.equal(env.webgpuFactoryCalls.length, 0);
        assert.equal(env.scheduler.fell_back, false);
    });

    test('Canvas2D 静态选择后 render_strokes 委派瓦片钩子', async () => {
        const env = createSchedulerHarness({ config: { annotationBackend: 'canvas2d' } });
        assert.equal(await env.scheduler.render_strokes([drawStroke()], VIEW), true);
        assert.equal(hookCount(env, 'renderAllStrokes'), 1);
        assert.equal(hookCount(env, 'onFallback'), 0);
        assert.equal(env.webgpuFactoryCalls.length, 0, '不得创建 WebGPU 后端');
        assert.equal(env.scheduler.active_backend, BACKEND_CANVAS2D);
    });
});

describe('策略：WebGPU 优先', () => {
    test('flag=webgpu 且 navigator.gpu 存在 → 初始化后 WebGPU 接管', async () => {
        const env = harnessWebgpuEnabled();
        assert.equal(env.scheduler.preferred_backend, BACKEND_WEBGPU);
        assert.equal(env.scheduler.requested_backend, BACKEND_WEBGPU);
        assert.equal(await env.scheduler.init(), true);
        assert.equal(env.scheduler.active_backend, BACKEND_WEBGPU);
        assert.equal(env.scheduler.phase, SCHEDULER_PHASES.WEBGPU);
        assert.equal(env.scheduler.available, true);
        assert.equal(env.scheduler.fell_back, false);
        assert.equal(env.scheduler.webgpu_attempted, true);
        assert.equal(env.webgpuFactoryCalls.length, 1);
        assert.equal(hookCount(env, 'renderAllStrokes'), 0, 'WebGPU 接管时不得触发瓦片钩子');
    });

    test('navigator.gpu 缺失 → 保持 Canvas2D 且零副作用（不创建 WebGPU 后端）', async () => {
        const env = createSchedulerHarness({ config: { annotationBackend: 'webgpu' } });
        setNavigator();   // 无 gpu
        assert.equal(env.scheduler.preferred_backend, BACKEND_CANVAS2D);
        assert.equal(await env.scheduler.init(), false);
        assert.equal(env.scheduler.active_backend, BACKEND_CANVAS2D);
        assert.equal(env.scheduler.fell_back, false, '无 GPU 是默认分支而非回退');
        assert.equal(env.webgpuFactoryCalls.length, 0);
        assert.equal(hookCount(env, 'onFallback'), 0);
        assert.equal(await env.scheduler.render_strokes([], VIEW), true);
        assert.equal(hookCount(env, 'renderAllStrokes'), 1);
    });

    test('WebGPU 接管时 render_strokes 走 WebGPU 后端，且不触达 Canvas2D 钩子', async () => {
        const env = harnessWebgpuEnabled();
        assert.equal(await env.scheduler.render_strokes([drawStroke()], VIEW), true);
        assert.equal(env.scheduler.active_backend, BACKEND_WEBGPU);
        assert.equal(env.webgpuFactoryCalls.length, 1, 'render_strokes 懒决策只创建一次');
        assert.deepEqual(env.webgpu.calls[0], ['init']);
        assert.deepEqual(env.webgpu.calls[1][0], 'render_strokes');
        assert.deepEqual(env.webgpu.calls[1][2], VIEW, 'view 原样透传');
        assert.equal(hookCount(env, 'renderAllStrokes'), 0);
        assert.equal(env.canvas2d.calls.length, 0, 'Canvas2D 后端一次都不被触达');
    });

    test('连续两次渲染都走 WebGPU（不误回退）', async () => {
        const env = harnessWebgpuEnabled();
        const s = env.scheduler;
        assert.equal(await s.render_strokes([], VIEW), true);
        assert.equal(await s.render_strokes([], VIEW), true);
        assert.equal(env.webgpu.calls.filter((c) => c[0] === 'render_strokes').length, 2);
        assert.equal(s.active_backend, BACKEND_WEBGPU);
        assert.equal(s.fell_back, false);
        assert.equal(s.stats.renders, 2);
        assert.equal(hookCount(env, 'renderAllStrokes'), 0);
    });
});

describe('初始化失败 → 整体回退', () => {
    test('init 返回 false → sticky 回退 + onFallback 钩子一次 + 销毁 WebGPU 后端', async () => {
        const env = harnessWebgpuEnabled({ initResult: false, failReason: 'fake: requestDevice 失败' });
        assert.equal(await env.scheduler.init(), false);
        assert.equal(env.scheduler.active_backend, BACKEND_CANVAS2D);
        assert.equal(env.scheduler.fell_back, true);
        assert.equal(env.scheduler.fallback_reason, 'fake: requestDevice 失败');
        assert.equal(hookCount(env, 'onFallback'), 1);
        assert.deepEqual(env.canvasCalls.find((c) => c[0] === 'onFallback')[1], 'fake: requestDevice 失败');
        assert.ok(env.webgpu.destroyed, '回退即销毁 WebGPU 表面');
        assert.equal(env.webgpu.calls.filter((c) => c[0] === 'destroy').length, 1);
        assert.equal(hookCount(env, 'renderAllStrokes'), 0, '初始化回退不主动绘制');
        assert.equal(env.scheduler.stats.backends.webgpu.failed, true, '诊断信息保留');
    });

    test('available 为假（init 返回 true 但后端不可用）→ 仍回退', async () => {
        const env = harnessWebgpuEnabled({ available: false });
        assert.equal(await env.scheduler.init(), false);
        assert.equal(env.scheduler.active_backend, BACKEND_CANVAS2D);
        assert.equal(env.scheduler.fell_back, true);
        assert.equal(hookCount(env, 'onFallback'), 1);
    });

    test('回退后 render_strokes 改走 Canvas2D 瓦片钩子', async () => {
        const env = harnessWebgpuEnabled({ initResult: false, failReason: 'fake: 初始化失败' });
        await env.scheduler.init();
        assert.equal(await env.scheduler.render_strokes([drawStroke()], VIEW), true);
        assert.equal(hookCount(env, 'renderAllStrokes'), 1);
        assert.equal(env.scheduler.active_backend, BACKEND_CANVAS2D);
        assert.equal(env.webgpu.calls.filter((c) => c[0] === 'render_strokes').length, 0,
            '回退后不再尝试 WebGPU 渲染');
    });

    test('初始化抛错（工厂异常）→ 回退且不向上抛', async () => {
        const env = createSchedulerHarness({ config: { annotationBackend: 'webgpu' } });
        setNavigator({ gpu: createFakeGpu().gpu });
        const scheduler = create_render_backend_scheduler({
            container: null,
            getConfig: () => env.cfg,
            getState: () => env.state,
            getStrokes: () => [],
            hooks: env.hooks,
            createCanvas2dBackend: () => env.canvas2d,
            createWebgpuBackend: () => { throw new Error('fake: WebGPU 后端创建即抛错'); },
        });
        assert.equal(await scheduler.init(), false);
        assert.equal(scheduler.active_backend, BACKEND_CANVAS2D);
        assert.equal(scheduler.fell_back, true);
        assert.equal(hookCount(env, 'onFallback'), 1);
    });
});

describe('懒决策 / 幂等 / 并发去重', () => {
    test('render_strokes 不显式 init 也能完成决策', async () => {
        const env = harnessWebgpuEnabled();
        assert.equal(await env.scheduler.render_strokes([], VIEW), true);
        assert.equal(env.scheduler.initialized, true);
        assert.deepEqual(env.webgpu.calls.map((c) => c[0]), ['init', 'render_strokes']);
    });

    test('init 幂等：重复调用只创建/初始化一次', async () => {
        const env = harnessWebgpuEnabled();
        const s = env.scheduler;
        assert.equal(await s.init(), true);
        assert.equal(await s.init(), true);
        assert.equal(await s.init(), true);
        assert.equal(env.webgpuFactoryCalls.length, 1);
        assert.equal(env.webgpu.calls.filter((c) => c[0] === 'init').length, 1);
    });

    test('init 并发去重：Promise.all 只做一次后端创建', async () => {
        const env = harnessWebgpuEnabled();
        const results = await Promise.all([
            env.scheduler.init(),
            env.scheduler.init(),
            env.scheduler.init(),
        ]);
        assert.deepEqual(results, [true, true, true]);
        assert.equal(env.webgpuFactoryCalls.length, 1);
        assert.equal(env.webgpu.calls.filter((c) => c[0] === 'init').length, 1);
    });

    test('回退后 init() 仍为 false 且不再创建 WebGPU 后端', async () => {
        const env = harnessWebgpuEnabled({ initResult: false });
        assert.equal(await env.scheduler.init(), false);
        assert.equal(await env.scheduler.init(), false);
        assert.equal(env.webgpuFactoryCalls.length, 1, '回退后绝不第二次创建');
    });
});

describe('sync_view', () => {
    test('未决策时零副作用（不创建后端、不渲染）', () => {
        const env = createSchedulerHarness({ config: { annotationBackend: 'webgpu' } });
        assert.equal(env.scheduler.sync_view(VIEW), false);
        assert.equal(env.webgpuFactoryCalls.length, 0);
        assert.equal(env.canvas2dFactoryCalls.length, 0);
        assert.equal(env.canvasCalls.length, 0);
        assert.equal(env.scheduler.phase, SCHEDULER_PHASES.UNDECIDED);
    });

    test('WebGPU 接管时透传并返回 true', async () => {
        const env = harnessWebgpuEnabled();
        await env.scheduler.init();
        assert.equal(env.scheduler.sync_view(VIEW), true);
        const call = env.webgpu.calls.find((c) => c[0] === 'sync_view');
        assert.deepEqual(call[1], VIEW);
        assert.equal(hookCount(env, 'renderAllStrokes'), 0);
        assert.equal(env.scheduler.active_backend, BACKEND_WEBGPU);
    });

    test('WebGPU 尚未产生表面（sync_view 返回 false 且未 failed）→ 不触发回退', async () => {
        const env = harnessWebgpuEnabled({ syncResult: false });
        await env.scheduler.init();
        assert.equal(env.scheduler.sync_view(VIEW), false);
        assert.equal(env.scheduler.active_backend, BACKEND_WEBGPU, '无表面不是失败');
        assert.equal(env.scheduler.fell_back, false);
        assert.equal(hookCount(env, 'renderAllStrokes'), 0);
        await flushAsync();
        assert.equal(hookCount(env, 'renderAllStrokes'), 0, '未失败时不补绘');
    });

    test('sync_view 抛错 → 整体回退 + 异步补绘一次', async () => {
        const env = harnessWebgpuEnabled({ throwOnSync: true });
        await env.scheduler.init();
        assert.equal(env.scheduler.sync_view(VIEW), false);
        assert.equal(env.scheduler.active_backend, BACKEND_CANVAS2D);
        assert.equal(env.scheduler.fell_back, true);
        assert.ok(env.webgpu.destroyed);
        await flushAsync();
        assert.equal(hookCount(env, 'renderAllStrokes'), 1, '回退后补绘一次');
    });

    test('Canvas2D 接管时 sync_view 为空路径（不重复触发瓦片 DPR 更新）', async () => {
        const env = createSchedulerHarness({ config: { annotationBackend: 'canvas2d' } });
        await env.scheduler.init();
        assert.equal(env.scheduler.sync_view(VIEW), false);
        assert.equal(env.canvasCalls.length, 0);
        assert.equal(env.canvas2d.calls.filter((c) => c[0] === 'sync_view').length, 0);
    });
});

describe('运行期开关翻转', () => {
    test('开关在会话中被切回 canvas2d → 下一次渲染 sticky 回退', async () => {
        const env = harnessWebgpuEnabled({
            available: () => env.cfg.annotationBackend === 'webgpu',
        });
        assert.equal(await env.scheduler.init(), true);
        assert.equal(await env.scheduler.render_strokes([], VIEW), true);
        env.cfg.annotationBackend = 'canvas2d';
        assert.equal(await env.scheduler.render_strokes([], VIEW), true);
        assert.equal(env.scheduler.active_backend, BACKEND_CANVAS2D);
        assert.equal(env.scheduler.fell_back, true);
        assert.equal(hookCount(env, 'renderAllStrokes'), 1);
        assert.equal(hookCount(env, 'onFallback'), 1);
    });
});

describe('destroy', () => {
    test('销毁后所有入口为空路径', async () => {
        const env = harnessWebgpuEnabled();
        await env.scheduler.init();
        env.scheduler.destroy();
        assert.equal(env.scheduler.destroyed, true);
        assert.equal(env.scheduler.available, false);
        assert.equal(await env.scheduler.init(), false);
        assert.equal(await env.scheduler.render_strokes([], VIEW), false);
        assert.equal(env.scheduler.sync_view(VIEW), false);
        assert.equal(await env.scheduler.export_image(), null);
        assert.equal(hookCount(env, 'renderAllStrokes'), 0);
        assert.equal(env.scheduler.stats.destroyed, true);
    });

    test('未初始化即销毁也安全（不创建后端）', () => {
        const env = createSchedulerHarness();
        env.scheduler.destroy();
        env.scheduler.destroy();
        assert.equal(env.webgpuFactoryCalls.length, 0);
        assert.equal(env.canvas2dFactoryCalls.length, 0);
        assert.equal(env.scheduler.preferred_backend, BACKEND_CANVAS2D);
    });

    test('回退后 destroy 不再二次销毁 WebGPU 后端', async () => {
        const env = harnessWebgpuEnabled({ initResult: false });
        await env.scheduler.init();
        assert.equal(await env.scheduler.render_strokes([], VIEW), true, '回退后由 Canvas2D 渲染');
        env.scheduler.destroy();
        env.scheduler.destroy();
        assert.equal(env.webgpu.calls.filter((c) => c[0] === 'destroy').length, 1, '回退已销毁一次');
        assert.equal(env.canvas2d.calls.filter((c) => c[0] === 'destroy').length, 1);
    });
});

describe('stats', () => {
    test('结构字段齐备且随状态演化', async () => {
        const env = harnessWebgpuEnabled();
        const s = env.scheduler;
        const before = s.stats;
        for (const key of [
            'backend', 'phase', 'active_backend', 'requested_backend', 'destroyed',
            'fell_back', 'fallback_reason', 'webgpu_attempted', 'renders', 'fallbacks',
            'lastRenderMs', 'strokes', 'backends',
        ]) {
            assert.ok(key in before, `stats.${key} 应存在`);
        }
        assert.equal(before.backends.webgpu, null);

        await s.render_strokes([drawStroke()], VIEW);
        const after = s.stats;
        assert.equal(after.active_backend, BACKEND_WEBGPU);
        assert.equal(after.renders, 1);
        assert.equal(after.strokes, 1);
        assert.equal(after.webgpu_attempted, true);
        assert.equal(after.fell_back, false);
        assert.equal(after.backends.webgpu.backend, 'webgpu');
        assert.equal(after.backends.canvas2d, null, '未回退则不创建 Canvas2D 后端');
        assert.equal(typeof after.lastRenderMs, 'number');
    });

    test('回退后 stats 记录 sticky 状态与原因', async () => {
        const env = harnessWebgpuEnabled({ initResult: false, failReason: 'fake: 无适配器' });
        await env.scheduler.init();
        const st = env.scheduler.stats;
        assert.equal(st.active_backend, BACKEND_CANVAS2D);
        assert.equal(st.fell_back, true);
        assert.equal(st.fallbacks, 1);
        assert.equal(st.fallback_reason, 'fake: 无适配器');
        assert.equal(st.backends.webgpu.failed, true);
        assert.equal(st.backends.webgpu.destroyed, true);
    });
});

describe('bounds 透传（局部重绘优化）', () => {
    test('Canvas2D 路径把 view.bounds 原样交给瓦片钩子', async () => {
        const env = createSchedulerHarness({ config: { annotationBackend: 'canvas2d' } });
        const view = { ...VIEW, bounds: SAMPLE_BOUNDS };
        assert.equal(await env.scheduler.render_strokes([drawStroke()], view), true);
        const call = env.canvasCalls.find((c) => c[0] === 'renderAllStrokes');
        assert.deepEqual(call[1], SAMPLE_BOUNDS);
    });

    test('无 bounds 时钩子收到 undefined（全量重绘）', async () => {
        const env = createSchedulerHarness({ config: { annotationBackend: 'canvas2d' } });
        await env.scheduler.render_strokes([drawStroke()], VIEW);
        const call = env.canvasCalls.find((c) => c[0] === 'renderAllStrokes');
        assert.equal(call[1], undefined);
    });
});