/**
 * canvas/wgpu — wgpu-integration 运行期失败通知链（onRuntimeFailure）
 *
 * 背景（真机事故）：纹理超限类 WebGPU 校验错误**不抛 JS 异常**（异步上报），
 * render_document 照样返回 true → integration.render_all 无异常 → failed 不置位
 * → 上层全认为健康；sync_view 的 fire-and-forget 异步失败更是到不了任何返回值。
 * 修复契约：render_all 的 catch 是失败的唯一汇聚点——failed 置位后调用一次
 * onRuntimeFailure(failReason)（同步失败与 sync_view 异步失败都经此处），
 * 上层（webgpu-backend → 调度器）据此立即 sticky 回退。
 *
 * 本文件用 fake GPU 注入「抛异常类」失败（fake 不校验，由测试制造异常）验证：
 *  - 同步失败路径：onRuntimeFailure 恰好一次、reason 非空、failed/fail_reason 置位；
 *  - 异步失败路径：sync_view fire-and-forget 的失败同样触发（冲刷后断言）；
 *  - 恰好一次：失败后再次 render_all 直接 false，不重复通知；
 *  - 钩子抛错不反噬 render_all（回退流程优先）。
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

/** 捕获 console.warn（回退路径必然 warn，测试输出保持安静） */
function captureConsole() {
    const warns = [];
    const oldWarn = console.warn;
    console.warn = (...a) => warns.push(a.join(' '));
    return { warns, restore() { console.warn = oldWarn; } };
}

const cfg = () => globalThis.window.DRAW_CONFIG;

/** 冲洗 render_all / sync_view 的异步链 */
function flush() {
    return new Promise(resolve => setTimeout(resolve, 0)).then(() => new Promise(resolve => setTimeout(resolve, 0)));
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

/** 装配 fake GPU 环境（可选 createFakeGpu 选项） */
function setupGpu(options = {}) {
    const fake = createFakeGpu(options);
    installNavigator({ gpu: fake.gpu });
    installDocumentStub(fake.log);
    return fake;
}

// ==================== 同步失败路径 ====================

describe('onRuntimeFailure — 同步失败（render_all 内部抛错/返回失败）', () => {
    test('requestDevice 拒绝 → onRuntimeFailure 恰好一次、reason 非空、failed 置位', async () => {
        setupGpu({ failDevice: true });
        const cap = captureConsole();
        try {
            const calls = [];
            const integration = create_wgpu_integration({
                container: makeContainer(),
                getConfig: cfg,
                onRuntimeFailure: (reason) => calls.push(reason),
            });

            assert.equal(await integration.render_all([drawStroke()]), false);
            assert.equal(calls.length, 1, 'onRuntimeFailure 恰好一次');
            assert.equal(typeof calls[0], 'string');
            assert.ok(calls[0].length > 0, 'reason 非空');
            assert.equal(integration.failed, true);
            assert.equal(integration.fail_reason, calls[0], '通知的 reason 与 fail_reason 一致');
            assert.equal(integration.available, false);

            // 失败后不再重试、不重复通知
            assert.equal(await integration.render_all([drawStroke()]), false);
            assert.equal(calls.length, 1, '已回退后不得重复通知');
        } finally { cap.restore(); }
    });

    test('容器缺失（ensure_surface 抛错）→ 同样恰好一次通知', async () => {
        setupGpu();
        const cap = captureConsole();
        try {
            const calls = [];
            const integration = create_wgpu_integration({
                container: null,
                getConfig: cfg,
                onRuntimeFailure: (reason) => calls.push(reason),
            });
            assert.equal(await integration.render_all([drawStroke()]), false);
            assert.equal(calls.length, 1);
            assert.ok(calls[0].includes('container'), `reason 应含底层原因，实际：${calls[0]}`);
            assert.equal(integration.failed, true);
        } finally { cap.restore(); }
    });

    test('钩子抛错不反噬：render_all 仍正常返回 false 且 failed 置位', async () => {
        setupGpu({ failDevice: true });
        const cap = captureConsole();
        try {
            const integration = create_wgpu_integration({
                container: makeContainer(),
                getConfig: cfg,
                onRuntimeFailure: () => { throw new Error('fake: 钩子自身抛错'); },
            });
            assert.equal(await integration.render_all([drawStroke()]), false, '不得向上抛');
            assert.equal(integration.failed, true);
            assert.ok(integration.fail_reason.length > 0);
        } finally { cap.restore(); }
    });

    test('未注入 onRuntimeFailure：旧行为不变（不抛错、failed 置位）', async () => {
        setupGpu({ failDevice: true });
        const cap = captureConsole();
        try {
            const integration = create_wgpu_integration({
                container: makeContainer(), getConfig: cfg,
            });
            assert.equal(await integration.render_all([drawStroke()]), false);
            assert.equal(integration.failed, true);
        } finally { cap.restore(); }
    });
});

// ==================== 异步失败路径（sync_view fire-and-forget） ====================

describe('onRuntimeFailure — 异步失败（sync_view 不等待结果，真机静默卡死的来源）', () => {
    test('DPR 变化后表面重建抛错 → 冲刷后通知恰好一次，后续渲染不重复通知', async () => {
        const fake = setupGpu();
        const cap = captureConsole();
        try {
            const calls = [];
            const list = [drawStroke()];
            const integration = create_wgpu_integration({
                container: makeContainer(),
                getConfig: cfg,
                getState: () => ({ scale: 1 }),
                getStrokes: () => list,
                onRuntimeFailure: (reason) => calls.push(reason),
            });

            // 首次渲染成功（离屏纹理 #1 建立）
            assert.equal(await integration.render_all(list, { dpr: 1 }), true);
            assert.equal(integration.failed, false);

            // 注入运行期失败：此后任何离屏纹理创建（dpr 2 重建必走 createTexture）
            // 即抛错——模拟真机「超限 createTexture 校验错误」一类的运行期异常
            fake.device.createTexture = () => {
                throw new Error('fake: 离屏纹理创建失败（运行期）');
            };

            // sync_view 为 fire-and-forget：返回 true 但结果在异步链里
            assert.equal(integration.sync_view({ dpr: 2 }), true);
            await flush();
            assert.equal(calls.length, 1, '异步失败也必须通知（恰好一次）');
            assert.ok(calls[0].includes('fake: 离屏纹理创建失败'), `reason 应透传底层异常，实际：${calls[0]}`);
            assert.equal(integration.failed, true);
            assert.equal(integration.available, false);

            // 已回退：后续渲染直接 false，不再通知
            assert.equal(await integration.render_all(list, { dpr: 2 }), false);
            await flush();
            assert.equal(calls.length, 1, '不得重复通知');
        } finally { cap.restore(); }
    });
});
