/**
 * canvas/render-backend — 调度器启动预热（prewarm）
 *
 * 契约：
 *  - undecided → false 且**零副作用**：不触发后端决策（webgpu_attempted 保持
 *    false、不创建任何后端、不触达回退钩子）——调用方应先 init()；
 *  - 已决策 canvas2d → false（无 WebGPU 后端可预热）；
 *  - 已决策 webgpu → 透传 backend.prewarm() 返回值（含抛错 → false）；
 *  - destroyed → false。
 */
import { test, describe, beforeEach, afterEach } from 'node:test';
import assert from 'node:assert/strict';
import { installBrowserEnv } from '../../helpers/env.js';
import { createFakeGpu } from '../../helpers/fake-gpu.js';
import { SCHEDULER_PHASES } from '../../../src/modules/canvas/render-backend/index.js';
import { createSchedulerHarness } from './helpers.js';

installBrowserEnv();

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

describe('调度器 prewarm — 未决策（零副作用，不触发决策）', () => {
    test('undecided + webgpu 偏好 → false：不创建后端、webgpu_attempted 保持 false', async () => {
        setNavigator({ gpu: createFakeGpu().gpu });
        const env = createSchedulerHarness({
            config: { annotationBackend: 'webgpu', canvasW: 100, canvasH: 200 },
        });

        assert.equal(env.scheduler.phase, SCHEDULER_PHASES.UNDECIDED);
        assert.equal(await env.scheduler.prewarm(), false);

        // 零副作用：决策未发生（若误触决策，webgpu_attempted 会置 true 且后端被创建）
        assert.equal(env.scheduler.webgpu_attempted, false, 'prewarm 不得触发后端决策');
        assert.equal(env.scheduler.phase, SCHEDULER_PHASES.UNDECIDED);
        assert.equal(env.scheduler.backends.webgpu, null);
        assert.equal(env.scheduler.backends.canvas2d, null);
        assert.deepEqual(env.canvasCalls, [], '不得触达任何回退/瓦片钩子');
        assert.equal(env.webgpuFactoryCalls.length, 0);
    });

    test('undecided + canvas2d 配置 → false（同样零副作用）', async () => {
        const env = createSchedulerHarness({ config: { annotationBackend: 'canvas2d' } });
        assert.equal(await env.scheduler.prewarm(), false);
        assert.equal(env.scheduler.webgpu_attempted, false);
        assert.equal(env.scheduler.phase, SCHEDULER_PHASES.UNDECIDED);
    });
});

describe('调度器 prewarm — 已决策', () => {
    test('已决策 canvas2d → false', async () => {
        const env = createSchedulerHarness({ config: { annotationBackend: 'canvas2d' } });
        assert.equal(await env.scheduler.init(), false);
        assert.equal(env.scheduler.phase, SCHEDULER_PHASES.CANVAS2D);

        assert.equal(await env.scheduler.prewarm(), false);
        assert.equal(env.webgpuFactoryCalls.length, 0, 'canvas2d 路径不得创建 WebGPU 后端');
    });

    test('已决策 webgpu → 透传 backend.prewarm 返回值（true）', async () => {
        setNavigator({ gpu: createFakeGpu().gpu });
        const env = createSchedulerHarness({
            config: { annotationBackend: 'webgpu', canvasW: 100, canvasH: 200 },
            webgpuOptions: { prewarmResult: true },
        });
        assert.equal(await env.scheduler.init(), true);
        assert.equal(env.scheduler.phase, SCHEDULER_PHASES.WEBGPU);

        assert.equal(await env.scheduler.prewarm(), true);
        assert.equal(env.webgpu.calls.filter((c) => c[0] === 'prewarm').length, 1,
            '应且仅应调用一次后端 prewarm');
    });

    test('已决策 webgpu → 透传 false（后端预热失败不引发回退）', async () => {
        setNavigator({ gpu: createFakeGpu().gpu });
        const env = createSchedulerHarness({
            config: { annotationBackend: 'webgpu', canvasW: 100, canvasH: 200 },
            webgpuOptions: { prewarmResult: false },
        });
        assert.equal(await env.scheduler.init(), true);

        assert.equal(await env.scheduler.prewarm(), false);
        // 预热失败不是运行期失败：不回退、不置 fell_back（首笔走正常路径）
        assert.equal(env.scheduler.fell_back, false);
        assert.equal(env.scheduler.phase, SCHEDULER_PHASES.WEBGPU);
        assert.deepEqual(env.canvasCalls, [], '不得触达回退/瓦片钩子');
    });

    test('backend.prewarm 抛错 → false（不向上抛、不回退）', async () => {
        setNavigator({ gpu: createFakeGpu().gpu });
        const env = createSchedulerHarness({
            config: { annotationBackend: 'webgpu', canvasW: 100, canvasH: 200 },
            webgpuOptions: { throwOnPrewarm: true },
        });
        assert.equal(await env.scheduler.init(), true);

        assert.equal(await env.scheduler.prewarm(), false);
        assert.equal(env.scheduler.fell_back, false);
        assert.equal(env.scheduler.phase, SCHEDULER_PHASES.WEBGPU);
    });
});

describe('调度器 prewarm — 销毁后', () => {
    test('destroyed → false（零副作用）', async () => {
        setNavigator({ gpu: createFakeGpu().gpu });
        const env = createSchedulerHarness({
            config: { annotationBackend: 'webgpu', canvasW: 100, canvasH: 200 },
            webgpuOptions: { prewarmResult: true },
        });
        await env.scheduler.init();
        env.scheduler.destroy();

        assert.equal(await env.scheduler.prewarm(), false);
        assert.equal(env.webgpu.calls.filter((c) => c[0] === 'prewarm').length, 0,
            '销毁后不得再触达后端');
    });
});
