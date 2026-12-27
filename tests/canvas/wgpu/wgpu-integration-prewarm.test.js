/**
 * canvas/wgpu — wgpu-integration 启动预热（prewarm）
 *
 * 预热契约（init.js 启动流程 → main.js main_wgpu_prewarm → 调度器 → 本层）：
 * 急切创建表面并完成 GPU 设备初始化（requestAdapter/requestDevice/管线编译），
 * 使首笔批注不再支付初始化开销。不渲染任何内容（表面全透明、pointer-events:none，
 * 对画面零副作用）。
 * 失败 → teardown + 返回 false，**不置 failed、不调 onRuntimeFailure**：瞬时失败
 * （适配器抖动等）不应触发 sticky 回退；若设备确实创建不出来，首笔 render_all
 * 会走正常失败路径（catch → onRuntimeFailure → 调度器回退）。
 *
 * 覆盖：
 *  - 未启用（开关 ≠ webgpu / 无 navigator.gpu）→ false 且零表面、零 GPU 调用；
 *  - 启用 + fake GPU → true：表面已建（canvas 挂载、尺寸写入渲染器）、
 *    设备初始化与管线编译在预热期完成（fake log 含 configure / createRenderPipeline）；
 *  - failDevice → false、表面已 teardown、failed 仍 false、onRuntimeFailure 未被触发；
 *    后续 render_all 正常走失败路径（onRuntimeFailure 恰好一次）；
 *  - 守卫：destroyed / failed 后 prewarm 恒 false；
 *  - 幂等：重复预热不重付 requestDevice；
 *  - 空历史边界：预热后空历史 render_all 只隐藏表面（reset_surface 标记离屏
 *    fresh），设备/管线保持热——首笔直接复用，不重付 requestDevice。
 */
import { test, describe, beforeEach } from 'node:test';
import assert from 'node:assert/strict';
import { installBrowserEnv, installNavigator } from '../../helpers/env.js';
import { createFakeAnnotationCanvas, createFakeGpu } from '../../helpers/fake-gpu.js';
import { create_wgpu_integration } from '../../../src/modules/canvas/wgpu/wgpu-integration.js';

installBrowserEnv(); // window = globalThis，供 DRAW_CONFIG 读写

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

/** 容器替身：记录 appendChild / removeChild */
function makeContainer() {
    const children = [];
    return {
        children,
        appendChild(el) { children.push(el); el.parentNode = this; return el; },
        removeChild(el) {
            const i = children.indexOf(el);
            if (i >= 0) children.splice(i, 1);
            el.parentNode = null;
            return el;
        },
    };
}

/** document.createElement('canvas') 替身 */
function installDocumentStub(log) {
    globalThis.document = {
        createElement(tag) {
            const canvas = createFakeAnnotationCanvas('webgpu', log);
            canvas.tag = tag;
            canvas.className = '';
            canvas.parentNode = null;
            return canvas;
        },
    };
}

/** 捕获 console.warn（预热失败路径必然 warn，测试输出保持安静） */
function captureConsole() {
    const warns = [];
    const oldWarn = console.warn;
    console.warn = (...a) => warns.push(a.join(' '));
    return { warns, restore() { console.warn = oldWarn; } };
}

const cfg = () => globalThis.window.DRAW_CONFIG;

/** 装配 fake GPU 环境（可选 createFakeGpu 选项），返回 fake（含 requestDevice 计数桩） */
function setupGpu(options = {}) {
    const fake = createFakeGpu(options);
    let deviceRequests = 0;
    const origRequestDevice = fake.adapter.requestDevice.bind(fake.adapter);
    fake.adapter.requestDevice = async (desc) => {
        deviceRequests += 1;
        return origRequestDevice(desc);
    };
    installNavigator({ gpu: fake.gpu });
    installDocumentStub(fake.log);
    fake.deviceRequests = () => deviceRequests;
    /** fake log 中某类调用是否存在 */
    fake.hasLog = (kind) => fake.log.some((e) => e[0] === kind);
    return fake;
}

beforeEach(() => {
    globalThis.window.DRAW_CONFIG = {
        annotationBackend: 'webgpu',
        canvasW: 200,
        canvasH: 100,
        penColor: '#3498db',
        penWidth: 5,
        eraserSize: 20,
        penEffectMode: 'off',
    };
});

// ==================== 未启用：零副作用 ====================

describe('prewarm — 未启用（零副作用）', () => {
    test('开关 ≠ webgpu → false 且零表面、零 GPU 调用', async () => {
        const fake = setupGpu();
        globalThis.window.DRAW_CONFIG.annotationBackend = 'canvas2d';
        const container = makeContainer();
        const integration = create_wgpu_integration({ container, getConfig: cfg });

        assert.equal(await integration.prewarm(), false);
        assert.equal(container.children.length, 0, '不得创建表面');
        assert.equal(integration.canvas, null);
        assert.equal(fake.log.length, 0, '不得触碰 GPU（连 requestAdapter 都不发起）');
        assert.equal(integration.failed, false);
    });

    test('无 navigator.gpu → false 且零表面', async () => {
        const fake = createFakeGpu();
        installNavigator({});                     // 有 navigator 但无 gpu
        installDocumentStub(fake.log);
        const container = makeContainer();
        const integration = create_wgpu_integration({ container, getConfig: cfg });

        assert.equal(await integration.prewarm(), false);
        assert.equal(container.children.length, 0);
        assert.equal(fake.log.length, 0);
    });
});

// ==================== 启用：预热成功 ====================

describe('prewarm — 启用 + fake GPU', () => {
    test('→ true：表面已建、设备初始化与管线编译在预热期完成', async () => {
        const fake = setupGpu();
        const container = makeContainer();
        const integration = create_wgpu_integration({ container, getConfig: cfg });

        assert.equal(await integration.prewarm(), true);

        // 表面已建：canvas 挂载到容器、样式与首笔渲染后一致（全透明、不吃指针事件）
        assert.equal(container.children.length, 1);
        const canvas = integration.canvas;
        assert.ok(canvas, 'integration.canvas 应非空');
        assert.equal(canvas.style.pointerEvents, 'none');
        assert.equal(canvas.style.position, 'absolute');
        // 尺寸已按 resolve_view（canvasW×canvasH + 动态 DPR）写入渲染器
        assert.deepEqual(integration.stats.surface, { w: 200, h: 100, dpr: 1 });

        // 设备初始化 + 管线编译确实在预热期发生（而非留到首笔）
        assert.equal(fake.hasLog('configure'), true, '交换链应已 configure');
        assert.equal(fake.hasLog('createRenderPipeline'), true, '管线应已编译');
        assert.equal(fake.deviceRequests(), 1, 'requestDevice 恰好一次');

        // 预热不改变健康状态
        assert.equal(integration.failed, false);
        assert.equal(integration.available, true);
    });

    test('幂等：重复预热不重付 requestDevice', async () => {
        const fake = setupGpu();
        const integration = create_wgpu_integration({ container: makeContainer(), getConfig: cfg });

        assert.equal(await integration.prewarm(), true);
        assert.equal(await integration.prewarm(), true, '第二次预热应直接就绪');
        assert.equal(fake.deviceRequests(), 1, '设备已就绪 → 不再请求');
    });
});

// ==================== 预热失败：不 sticky、首笔走正常路径 ====================

describe('prewarm — 失败（failDevice）', () => {
    test('→ false、表面已 teardown、failed 仍 false、不触发 onRuntimeFailure', async () => {
        const fake = setupGpu({ failDevice: true });
        const cap = captureConsole();
        try {
            const calls = [];
            const container = makeContainer();
            const integration = create_wgpu_integration({
                container,
                getConfig: cfg,
                onRuntimeFailure: (reason) => calls.push(reason),
            });

            assert.equal(await integration.prewarm(), false);
            // 失败语义与 render_all 不同：瞬时失败不置 failed、不通知（不触发 sticky 回退）
            assert.equal(integration.failed, false, '预热失败不得置 failed');
            assert.equal(calls.length, 0, '预热失败不得触发 onRuntimeFailure');
            // 表面已回收（teardown），不残留半初始化状态
            assert.equal(container.children.length, 0, '预热失败应 teardown 表面');
            assert.equal(integration.canvas, null);
            assert.ok(cap.warns.some((w) => w.includes('GPU 预热失败')), '应有预热失败日志');
        } finally { cap.restore(); }
    });

    test('预热失败后首笔 render_all 正常走失败路径（onRuntimeFailure 恰好一次）', async () => {
        setupGpu({ failDevice: true });
        const cap = captureConsole();
        try {
            const calls = [];
            const integration = create_wgpu_integration({
                container: makeContainer(),
                getConfig: cfg,
                onRuntimeFailure: (reason) => calls.push(reason),
            });

            assert.equal(await integration.prewarm(), false);
            // 首笔：ensure_surface 重建 → render_document 内 init 再失败 → 正常失败路径
            assert.equal(await integration.render_all([drawStroke()]), false);
            assert.equal(calls.length, 1, 'render_all 失败必须通知恰好一次');
            assert.equal(integration.failed, true);
            assert.equal(integration.available, false);
        } finally { cap.restore(); }
    });

    test('failed 置位后 prewarm 恒 false（守卫）', async () => {
        setupGpu({ failDevice: true });
        const cap = captureConsole();
        try {
            const integration = create_wgpu_integration({
                container: makeContainer(), getConfig: cfg,
            });
            assert.equal(await integration.prewarm(), false);
            assert.equal(await integration.render_all([drawStroke()]), false);
            assert.equal(integration.failed, true);
            assert.equal(await integration.prewarm(), false, 'failed 后不得再预热');
        } finally { cap.restore(); }
    });
});

// ==================== 守卫与已知边界 ====================

describe('prewarm — 守卫与已知边界', () => {
    test('destroyed 后 prewarm 恒 false（零副作用）', async () => {
        const fake = setupGpu();
        const container = makeContainer();
        const integration = create_wgpu_integration({ container, getConfig: cfg });
        integration.destroy();

        assert.equal(await integration.prewarm(), false);
        assert.equal(container.children.length, 0);
        assert.equal(fake.log.length, 0);
    });

    test('空历史只隐藏表面：设备/管线保持热，首笔复用不重付 requestDevice', async () => {
        const fake = setupGpu();
        const container = makeContainer();
        const integration = create_wgpu_integration({ container, getConfig: cfg });

        assert.equal(await integration.prewarm(), true);
        assert.ok(integration.canvas !== null);
        const devicesAfterPrewarm = fake.deviceRequests();
        assert.ok(devicesAfterPrewarm >= 1);

        // 清空 / 撤销到底：空历史 → 隐藏表面（保留渲染器，不 teardown）
        assert.equal(await integration.render_all([]), true);
        assert.ok(integration.canvas !== null, '空历史应保留表面（隐藏而非销毁）');
        assert.equal(integration.canvas.style.visibility, 'hidden');
        assert.equal(container.children.length, 1);

        // 首笔：同一表面直接复用——恢复可见、渲染成功、设备请求零重付
        assert.equal(await integration.render_all([drawStroke()]), true);
        assert.equal(integration.canvas.style.visibility, '', '首笔应恢复可见');
        assert.equal(integration.failed, false);
        assert.equal(fake.deviceRequests(), devicesAfterPrewarm, '空历史不得拆掉预热的设备');
    });
});
