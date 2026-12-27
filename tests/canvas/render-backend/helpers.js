/**
 * render-backend 调度器测试共享替身工厂（tests/canvas/render-backend/helpers.js，本目录私有）
 *
 * 不放在 tests/helpers/ 下：避免触碰既有共享基建（env.js / fake-gpu.js 等），
 * 调度器测试的替身只服务本目录三个测试文件。
 *
 * 提供：
 *  - createConfigHarness / createStateHarness —— main.js 同形状的 getConfig / getState / getStrokes
 *  - createFakeCanvas2dBackend —— Canvas2D 回退后端替身（记录钩子调用，不触达任何绘制）
 *  - createFakeWebgpuBackend —— WebGPU 后端替身（记录 render/sync/prewarm/destroy 调用，绝不加载 wgpu 模块）
 *  - createSchedulerHarness —— 一套「两个替身后端 + main.js 同形状钩子」的完整环境
 *  - captureConsole / flushAsync —— 控制台捕获 / 冲洗衣调度器内部补绘链
 *  - 只读源码读取助手（静态隔离断言用）
 */

import { readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { installNavigator } from '../../helpers/env.js';
import { create_render_backend_scheduler } from '../../../src/modules/canvas/render-backend/index.js';

const here = dirname(fileURLToPath(import.meta.url));
const repoRoot = join(here, '..', '..', '..');   // tests/canvas/render-backend → 仓库根

/** 读仓库源码（只读） */
export function readSource(relPath) {
    return readFileSync(join(repoRoot, relPath), 'utf8');
}

/** 读 src/modules/canvas/render-backend/ 目录源码（只读） */
export function readRenderBackendSource(file) {
    return readSource(join('src', 'modules', 'canvas', 'render-backend', file));
}

/** DRAW_CONFIG 替身（main.js 同形状：读开关与画布尺寸） */
export function createConfigHarness(config = {}) {
    // 注意：getConfig 以裸函数形式被调度器调用，故用闭包变量而非 this
    const cfg = {
        annotationBackend: 'canvas2d',
        canvasW: 0,
        canvasH: 0,
        ...config,
    };
    return {
        config: cfg,
        getConfig() { return cfg; },
    };
}

/** 全局 state 替身 + 笔画历史（main.js 同形状） */
export function createStateHarness(strokes = []) {
    const state = {
        scale: 1,
        canvasX: 0,
        canvasY: 0,
        strokeHistory: strokes,
    };
    return {
        state,
        getState() { return state; },
        getStrokes() { return state.strokeHistory; },
    };
}

/** 一条瓦片管线可识别的局部脏矩形 */
export const SAMPLE_BOUNDS = { minX: 1, minY: 2, maxX: 3, maxY: 4 };

/** 一条最简 draw 笔画 fixture（与 tests/canvas/wgpu 的 fixture 同构） */
export const drawStroke = (extra = {}) => ({
    type: 'draw',
    color: '#ff0000',
    points: [
        { fromX: 0, fromY: 0, toX: 10, toY: 0 },
        { fromX: 10, fromY: 0, toX: 20, toY: 10 },
    ],
    lineWidth: 8,
    ...extra,
});

export const eraseStroke = (extra = {}) => ({
    ...drawStroke(),
    type: 'erase',
    eraserSize: 30,
    ...extra,
});

/**
 * Canvas2D 回退后端替身。
 * 记录每一次钩子委派；render_strokes 委派 hooks.renderAllStrokes（含 bounds 透传）。
 */
export function createFakeCanvas2dBackend(options = {}) {
    const calls = [];
    const {
        available = true,
        renderResult = true,
        exportResult = 'data:image/png;base64,CANVAS2D',
        stats = {},
        hooks = {},
    } = options;
    let destroyed = false;

    const api = {
        name: 'canvas2d',
        calls,
        hooks,
        get available() { return available && !destroyed; },
        get destroyed() { return destroyed; },
        get fail_reason() { return ''; },
        get failed() { return false; },
        init() { calls.push(['init']); return true; },
        async render_strokes(strokes, view = {}) {
            calls.push(['render_strokes', strokes, view]);
            if (!renderResult) return false;
            if (typeof hooks.renderAllStrokes === 'function') {
                const bounds = view && view.bounds ? view.bounds : undefined;
                calls.push(['hook:renderAllStrokes', bounds]);
                await hooks.renderAllStrokes(bounds);
            }
            return true;
        },
        sync_view(view = {}) {
            calls.push(['sync_view', view]);
            return false;
        },
        async export_image(opts = {}) {
            calls.push(['export_image', opts]);
            return exportResult;
        },
        destroy() {
            if (destroyed) return;
            destroyed = true;
            calls.push(['destroy']);
        },
        get stats() {
            return Object.assign({ backend: 'canvas2d', destroyed, lastRenderMs: 0 }, stats);
        },
    };
    return api;
}

/**
 * WebGPU 后端替身。
 * render_strokes 返回 renderResult；为 false 时置 failed（与真实后端对
 * 「render_all 返回 false 且 layer.failed」的处理一致）。
 * prewarm 返回 prewarmResult（throwOnPrewarm 时抛错），仅供调度器
 * prewarm 透传断言；不影响其余语义。
 * options.hooks 允许注入 renderAllStrokes 以监视是否被触达（必须永不被调用）。
 */
export function createFakeWebgpuBackend(options = {}) {
    const calls = [];
    const {
        available = true,
        initResult = true,
        renderResult = true,
        syncResult = true,
        prewarmResult = true,
        failReason = 'fake: webgpu render_all 失败',
        exportResult = 'data:image/png;base64,WEBGPU',
        throwOnRender = false,
        throwOnSync = false,
        throwOnPrewarm = false,
        stats = {},
    } = options;
    let destroyed = false;
    let failed = false;
    let integration = null;
    const _available = (typeof available === 'function') ? available : () => available;

    const api = {
        name: 'webgpu',
        calls,
        get available() { return _available() && !destroyed && !failed; },
        get destroyed() { return destroyed; },
        get failed() { return failed; },
        get fail_reason() { return failReason; },
        /** 替身不加载 wgpu-integration；该字段仅供「是否被触达」断言 */
        get core() { return integration; },
        async init() {
            calls.push(['init']);
            if (!initResult) { failed = true; return false; }
            integration = { label: 'fake-integration' };
            return true;
        },
        async render_strokes(strokes, view = {}) {
            calls.push(['render_strokes', strokes, view]);
            if (!api.available) return false;               // 与真实后端一致：未可用 → false
            if (throwOnRender) throw new Error('fake: webgpu render_strokes 抛错');
            if (!renderResult) { failed = true; return false; }
            return true;
        },
        sync_view(view = {}) {
            calls.push(['sync_view', view]);
            if (destroyed || failed || !api.available || !integration) return false;
            if (throwOnSync) throw new Error('fake: webgpu sync_view 抛错');
            if (!syncResult) return false;
            return true;
        },
        async prewarm() {
            calls.push(['prewarm']);
            if (throwOnPrewarm) throw new Error('fake: webgpu prewarm 抛错');
            return prewarmResult;
        },
        async export_image(opts = {}) {
            calls.push(['export_image', opts]);
            return exportResult;
        },
        destroy() {
            if (destroyed) return;
            destroyed = true;
            integration = null;
            calls.push(['destroy']);
        },
        get stats() {
            return Object.assign(
                { backend: 'webgpu', destroyed, failed, failReason: failReason },
                stats
            );
        },
    };
    return api;
}

/**
 * 装配一套调度器测试环境：两个后端替身 + main.js 同形状的 hooks / 配置 / state。
 * @param {Object} [options]
 * @param {Object} [options.config] - DRAW_CONFIG 字段（annotationBackend / canvasW / canvasH）
 * @param {Array<Object>} [options.strokes]
 * @param {Object|false} [options.webgpuOptions] - 传给 WebGPU 替身的选项；false=不创建
 * @param {Object} [options.canvas2dOptions] - 传给 Canvas2D 替身的选项
 * @returns {Object} 环境句柄
 */
export function createSchedulerHarness(options = {}) {
    const {
        config = {},
        strokes = [],
        webgpuOptions = {},
        canvas2dOptions = {},
    } = options;

    const cfg = createConfigHarness(config);
    const st = createStateHarness(strokes);
    const canvasCalls = [];
    const logs = { info: [], warn: [] };

    const hooks = {
        renderAllStrokes: async (bounds) => { canvasCalls.push(['renderAllStrokes', bounds]); },
        updateTileDpr: (scale) => canvasCalls.push(['updateTileDpr', scale]),
        updateOverlayDpr: (scale) => canvasCalls.push(['updateOverlayDpr', scale]),
        onFallback: (reason) => { canvasCalls.push(['onFallback', reason]); return false; },
    };

    const canvas2d = createFakeCanvas2dBackend({ ...canvas2dOptions, hooks });
    const webgpu = webgpuOptions === false ? null : createFakeWebgpuBackend(webgpuOptions);
    const webgpuFactoryCalls = [];
    const canvas2dFactoryCalls = [];

    const scheduler = create_render_backend_scheduler({
        container: null,
        getConfig: cfg.getConfig,
        getState: st.getState,
        getStrokes: st.getStrokes,
        hooks,
        createCanvas2dBackend: (opts) => { canvas2dFactoryCalls.push(opts); return canvas2d; },
        createWebgpuBackend: (opts) => { webgpuFactoryCalls.push(opts); return webgpu; },
        logger: {
            info: (m) => logs.info.push(m),
            warn: (m) => logs.warn.push(m),
        },
    });

    return {
        scheduler,
        cfg: cfg.config,
        state: st.state,
        hooks,
        canvasCalls,
        canvas2d,
        webgpu,
        webgpuFactoryCalls,
        canvas2dFactoryCalls,
        logs,
    };
}

/** 从 hooks 调用记录里取某类调用的次数 */
export function hookCount(env, name) {
    return env.canvasCalls.filter((c) => c[0] === name).length;
}

/** 用 navigator.gpu 桩装一套「WebGPU 可用」环境 */
export function installGpuNavigator(fake) {
    return installNavigator({ gpu: fake.gpu });
}

/** 捕获 console.info / console.warn */
export function captureConsole() {
    const infos = [];
    const warns = [];
    const errors = [];
    const oldInfo = console.info;
    const oldWarn = console.warn;
    const oldError = console.error;
    console.info = (...a) => infos.push(a.join(' '));
    console.warn = (...a) => warns.push(a.join(' '));
    console.error = (...a) => errors.push(a.join(' '));
    return {
        infos, warns, errors,
        restore() {
            console.info = oldInfo;
            console.warn = oldWarn;
            console.error = oldError;
        },
    };
}

/** 冲洗衣调度器内部 schedule_repair 的 Promise.resolve().then(...) 链 */
export function flushAsync() {
    return new Promise(resolve => setTimeout(resolve, 0))
        .then(() => new Promise(resolve => setTimeout(resolve, 0)));
}

/** 取某个后端替身的调用名列表 */
export function callNames(backend) {
    return backend.calls.map((c) => c[0]);
}

/** 取某个后端替身某类调用的次数 */
export function countCalls(backend, name) {
    return backend.calls.filter((c) => c[0] === name).length;
}

/**
 * 静态隔离断言：Canvas2D 路径（canvas2d-backend.js）不得 import 任何 wgpu/* 模块；
 * index.js 只可静态 import 两个后端封装（绝不静态 import ../wgpu/）。
 */
export function assertNoStaticWgpuImport(assert, source) {
    const importRe = /^\s*import\s[^;]*;\s*$/gm;
    const statements = source.match(importRe) || [];
    for (const stmt of statements) {
        assert.ok(!/wgpu\//.test(stmt), `发现静态 wgpu 导入（破坏隔离）：${stmt.trim()}`);
    }
}