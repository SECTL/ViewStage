/**
 * canvas/render-backend — webgpu-backend 启动预热委托（prewarm）
 *
 * 契约：
 *  - available=false（开关 ≠ webgpu / 无 navigator.gpu / 已销毁）→ false 且
 *    **不加载接入层**（createIntegration 工厂零调用——Canvas2D 路径零 wgpu 模块加载）；
 *  - available → 委托 layer.prewarm() 并透传返回值；
 *  - 失败不置 failed（与 integration 同语义：瞬时失败不 sticky，首笔走正常路径）；
 *  - 接入层加载/预热抛错 → false（不向上抛，不置 failed）。
 */
import { test, describe, beforeEach, afterEach } from 'node:test';
import assert from 'node:assert/strict';
import { installBrowserEnv, installNavigator } from '../../helpers/env.js';
import { createFakeGpu } from '../../helpers/fake-gpu.js';
import { create_webgpu_backend } from '../../../src/modules/canvas/render-backend/webgpu-backend.js';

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

const cfg = (backend) => () => ({ annotationBackend: backend, canvasW: 100, canvasH: 100 });

/** 接入层替身工厂：记录调用次数与 prewarm 结果 */
function makeIntegrationFactory(prewarmResult = true) {
    const state = { factoryCalls: 0, prewarmCalls: 0 };
    state.factory = () => {
        state.factoryCalls += 1;
        return {
            enabled: true,
            async prewarm() { state.prewarmCalls += 1; return prewarmResult; },
        };
    };
    return state;
}

describe('webgpu-backend.prewarm — 不可用（零副作用）', () => {
    test('开关 = canvas2d → false 且不加载接入层', async () => {
        const layer = makeIntegrationFactory();
        const backend = create_webgpu_backend({
            getConfig: cfg('canvas2d'),
            createIntegration: layer.factory,
        });
        assert.equal(backend.available, false);
        assert.equal(await backend.prewarm(), false);
        assert.equal(layer.factoryCalls, 0, '不可用时不得加载接入层');
        assert.equal(layer.prewarmCalls, 0);
    });

    test('无 navigator.gpu → false 且不加载接入层', async () => {
        const layer = makeIntegrationFactory();
        const backend = create_webgpu_backend({
            getConfig: cfg('webgpu'),
            createIntegration: layer.factory,
        });
        assert.equal(await backend.prewarm(), false);
        assert.equal(layer.factoryCalls, 0);
    });

    test('destroyed → false 且不加载接入层', async () => {
        setNavigator({ gpu: createFakeGpu().gpu });
        const layer = makeIntegrationFactory();
        const backend = create_webgpu_backend({
            getConfig: cfg('webgpu'),
            createIntegration: layer.factory,
        });
        backend.destroy();
        assert.equal(await backend.prewarm(), false);
        assert.equal(layer.factoryCalls, 0);
    });
});

describe('webgpu-backend.prewarm — 可用（委托接入层）', () => {
    test('委托 layer.prewarm 并透传 true', async () => {
        setNavigator({ gpu: createFakeGpu().gpu });
        const layer = makeIntegrationFactory(true);
        const backend = create_webgpu_backend({
            getConfig: cfg('webgpu'),
            createIntegration: layer.factory,
        });

        assert.equal(await backend.prewarm(), true);
        assert.equal(layer.factoryCalls, 1, '接入层应被加载（且仅一次）');
        assert.equal(layer.prewarmCalls, 1, '应委托 layer.prewarm');
        assert.equal(backend.failed, false, '成功预热不置 failed');
    });

    test('layer.prewarm 返回 false → 透传 false 且不置 failed（瞬时失败不 sticky）', async () => {
        setNavigator({ gpu: createFakeGpu().gpu });
        const layer = makeIntegrationFactory(false);
        const backend = create_webgpu_backend({
            getConfig: cfg('webgpu'),
            createIntegration: layer.factory,
        });

        assert.equal(await backend.prewarm(), false);
        assert.equal(layer.prewarmCalls, 1);
        assert.equal(backend.failed, false, '预热失败不得置 failed');
        assert.equal(backend.available, true, 'available 不受预热失败影响（首笔走正常路径）');
    });

    test('重复预热：接入层只加载一次、prewarm 逐次委托', async () => {
        setNavigator({ gpu: createFakeGpu().gpu });
        const layer = makeIntegrationFactory(true);
        const backend = create_webgpu_backend({
            getConfig: cfg('webgpu'),
            createIntegration: layer.factory,
        });
        assert.equal(await backend.prewarm(), true);
        assert.equal(await backend.prewarm(), true);
        assert.equal(layer.factoryCalls, 1);
        assert.equal(layer.prewarmCalls, 2);
    });

    test('接入层加载抛错 → false（不向上抛、不置 failed）', async () => {
        setNavigator({ gpu: createFakeGpu().gpu });
        const backend = create_webgpu_backend({
            getConfig: cfg('webgpu'),
            createIntegration: () => { throw new Error('fake: 接入层加载失败'); },
        });
        assert.equal(await backend.prewarm(), false);
        assert.equal(backend.failed, false);
    });

    test('layer.prewarm 抛错 → false（不向上抛、不置 failed）', async () => {
        setNavigator({ gpu: createFakeGpu().gpu });
        const backend = create_webgpu_backend({
            getConfig: cfg('webgpu'),
            createIntegration: () => ({
                enabled: true,
                async prewarm() { throw new Error('fake: prewarm 抛错'); },
            }),
        });
        assert.equal(await backend.prewarm(), false);
        assert.equal(backend.failed, false);
    });
});
