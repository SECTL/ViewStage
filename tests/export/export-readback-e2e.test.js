/**
 * tests/export/export-readback-e2e.test.js — 导出读回注入点 + 真实 GPU 读回路
 *
 * 覆盖（本文件，真实渲染后端调度器 / WebGPU 后端 / wgpu-renderer + fake GPU）：
 *  - 注入优先级：readbackPng 先于 exportImage（旧算法助手）；
 *  - 读回失败（null / 抛错）→ 回落旧算法栅格化，且**不置后端 failed、不触发 sticky
 *    回退**（交互渲染路径不受导出影响）；
 *  - 调度器路由：接管中 / 未决策（首选 webgpu）/ Canvas2D / 已销毁；
 *  - 端到端读回：从 main.js 抽取的 main_readback_annotation_png 驱动真实
 *    wgpu-renderer（fake GPU + mapAsync 增强）——一次性纹理尺寸 / copyTextureToBuffer
 *    / uniform 的 dpr 与 resolution / PNG data URL 签名与 IHDR；
 *  - 渲染器会话复用（只建一次 uniform buffer）；无 strokes / 无 navigator.gpu /
 *    mapAsync 失败 → null（不抛错）。
 */
import { test, describe, beforeEach, afterEach } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';
import { installBrowserEnv, installNavigator, createRecordingCtx } from '../helpers/env.js';
import { createFakeGpu } from '../helpers/fake-gpu.js';
import { create_render_backend_scheduler } from '../../src/modules/canvas/render-backend/index.js';
import { create_canvas2d_backend } from '../../src/modules/canvas/render-backend/canvas2d-backend.js';
import { create_webgpu_backend } from '../../src/modules/canvas/render-backend/webgpu-backend.js';

installBrowserEnv();

const here = dirname(fileURLToPath(import.meta.url));
const repoRoot = join(here, '..', '..');
const read = (rel) => readFileSync(join(repoRoot, rel), 'utf8');
const MAIN_SRC = read('src/main.js');

const BLOCK_START = '// ---------- 拍照合成/历史压缩导出 GPU 读回 ---------- 开始';
const BLOCK_END = '// ---------- 拍照合成/历史压缩导出 GPU 读回 ---------- 结束';

/** 抽取 main.js 的导出读回块（剥掉动态 import 声明，改由参数注入真实 import） */
function extractReadbackBlock() {
    const i = MAIN_SRC.indexOf(BLOCK_START);
    assert.ok(i >= 0, `main.js 缺少标记：${BLOCK_START}`);
    const j = MAIN_SRC.indexOf(BLOCK_END, i);
    assert.ok(j >= 0, `main.js 缺少标记：${BLOCK_END}`);
    return MAIN_SRC.slice(i, j + BLOCK_END.length)
        .replace(/^const importWgpuRenderer = .*$/m, '');
}

/** 求值 main.js 读回块（注入 DRAW_CONFIG 与动态 import 实现） */
function evalReadbackBlock(DRAW_CONFIG) {
    const body = `${extractReadbackBlock()}\n;return {
        main_readback_annotation_png,
        main_fetch_export_render_options,
        main_split_export_runs,
    };`;
    return new Function('DRAW_CONFIG', 'importWgpuRenderer', body)(
        DRAW_CONFIG,
        () => import('../../src/modules/canvas/wgpu/wgpu-renderer.js'),
    );
}

class Path2DStub {
    constructor() { this.ops = []; }
    moveTo(x, y) { this.ops.push(['moveTo', x, y]); }
    lineTo(x, y) { this.ops.push(['lineTo', x, y]); }
    closePath() { this.ops.push(['closePath']); }
}

const drawStroke = (extra = {}) => ({
    type: 'draw',
    color: '#3498db',
    points: [
        { fromX: 10, fromY: 10, toX: 60, toY: 40 },
        { fromX: 60, fromY: 40, toX: 120, toY: 90 },
    ],
    lineWidth: 8,
    ...extra,
});

/** 注入式栅格化助手（旧算法助手替身） */
function createRasterizer(tag = 'LEGACY-RASTER') {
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
        toDataURL: () => `data:image/png;base64,${tag}`,
    };
}

/**
 * fake 读回增强：copyTextureToBuffer 记录 + MAP_READ buffer 的 map 三件套。
 * @param {Object} fake
 * @param {{fill?: Function, fail?: boolean}} [hooks]
 */
function installReadbackSupport(fake, hooks = {}) {
    const copies = [];
    const uploads = [];
    const originalCreateBuffer = fake.device.createBuffer.bind(fake.device);
    fake.device.createBuffer = (desc) => {
        const buf = originalCreateBuffer(desc);
        if (desc.usage & 1) { // GPUBufferUsage.MAP_READ
            const data = new Uint8Array(desc.size);
            buf.__readbackData = data;
            buf.mapAsync = async () => {
                if (hooks.fail) throw new Error('fake: mapAsync 拒绝');
                hooks.fill?.(buf, copies.length ? copies[copies.length - 1] : null);
            };
            buf.getMappedRange = () => buf.__readbackData.buffer;
            buf.unmap = () => { buf.__readbackData = null; };
        }
        return buf;
    };
    const originalEncoder = fake.device.createCommandEncoder.bind(fake.device);
    fake.device.createCommandEncoder = (desc) => {
        const enc = originalEncoder(desc);
        enc.copyTextureToBuffer = (source, destination, copySize) => {
            copies.push({ source, destination, copySize });
            fake.log.push(['copyTextureToBuffer',
                (source.texture && source.texture.label) || '',
                (destination.buffer && destination.buffer.label) || '']);
        };
        return enc;
    };
    const originalWrite = fake.device.queue.writeBuffer.bind(fake.device.queue);
    fake.device.queue.writeBuffer = (buffer, offset, data) => {
        uploads.push({ label: buffer.label, offset, data });
        return originalWrite(buffer, offset, data);
    };
    return { copies, uploads };
}

/** base64 data URL → Uint8Array */
function dataUrlBytes(url) {
    const b64 = url.slice(url.indexOf(',') + 1);
    return Uint8Array.from(Buffer.from(b64, 'base64'));
}

/**
 * 按 main.js 同形状装配调度器（createWebgpuBackend 包装注入 readbackPng）。
 * @param {Object} [options]
 * @param {'canvas2d'|'webgpu'} [options.annotationBackend]
 * @param {Function|null} [options.readbackPng] - null = 不注入（测未注入优先级）
 * @param {Function|null} [options.exportImage] - 旧算法助手
 * @param {Object} [options.integration] - createIntegration 替身返回值
 */
function buildScheduler(options = {}) {
    const {
        annotationBackend = 'webgpu',
        readbackPng = null,
        exportImage = null,
        failIntegration = false,
    } = options;

    const cfg = {
        annotationBackend, canvasW: 320, canvasH: 240, dpr: 2,
        penColor: '#3498db', penWidth: 5, eraserSize: 20, penEffectMode: 'off',
    };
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
    const createIntegration = (opts) => {
        integrationCalls.push(['create_wgpu_integration', opts]);
        if (failIntegration) throw new Error('fake: create_wgpu_integration 失败');
        return integration;
    };
    const rasterizer = createRasterizer();
    const hooks = {
        renderAllStrokes: async () => {},
        updateTileDpr: () => {},
        updateOverlayDpr: () => {},
        onFallback: () => {},
    };
    const scheduler = create_render_backend_scheduler({
        container: null,
        getConfig: () => cfg,
        getState: () => state,
        getStrokes: () => state.strokeHistory,
        hooks,
        rasterizer,
        exportImage,
        createCanvas2dBackend: (o) => create_canvas2d_backend({ ...o, rasterizer }),
        // 与 main.js main_get_render_backend() 同形状：包一层工厂注入 readbackPng
        createWebgpuBackend: (o) => create_webgpu_backend({ ...o, createIntegration, readbackPng }),
        logger: { info() {}, warn() {} },
    });
    return { cfg, state, scheduler, integrationCalls, integration, rasterizer, hooks };
}

const ORIGINAL_NAVIGATOR = globalThis.navigator;
function setNavigator(props = {}) {
    Object.defineProperty(globalThis, 'navigator', {
        value: { platform: 'win32', mediaDevices: undefined, ...props },
        configurable: true, writable: true,
    });
}

beforeEach(() => {
    setNavigator({ gpu: createFakeGpu().gpu });
    globalThis.window.DRAW_CONFIG = {
        penColor: '#3498db', penWidth: 5, eraserSize: 20, penEffectMode: 'off',
    };
    globalThis.Path2D = Path2DStub;
});
afterEach(() => {
    Object.defineProperty(globalThis, 'navigator', {
        value: ORIGINAL_NAVIGATOR, configurable: true, writable: true,
    });
    delete globalThis.window.DRAW_CONFIG;
    delete globalThis.Path2D;
});

// ==================== 注入优先级与失败语义 ====================

describe('导出读回注入点（调度器 + WebGPU 后端，真实模块）', () => {
    test('readbackPng 优先于 exportImage，opts 透传 strokes/width/height/renderOptions', async () => {
        const seen = [];
        const legacy = [];
        const env = buildScheduler({
            readbackPng: async (opts) => { seen.push(opts); return 'data:image/png;base64,GPU-RB'; },
            exportImage: (opts) => { legacy.push(opts); return 'data:image/png;base64,LEGACY'; },
        });
        await env.scheduler.init();
        const opts = { strokes: [drawStroke()], width: 640, height: 480, renderOptions: { scale: 1 } };
        assert.equal(await env.scheduler.export_image(opts), 'data:image/png;base64,GPU-RB');
        assert.deepEqual(seen, [opts], 'readbackPng 应原样收到 opts');
        assert.deepEqual(legacy, [], '读回成功不得触达旧算法助手');
    });

    test('读回返回 null → 回落 exportImage，且不置 failed / 不进 sticky 回退', async () => {
        const env = buildScheduler({
            readbackPng: async () => null,
            exportImage: () => 'data:image/png;base64,LEGACY-FALLBACK',
        });
        assert.equal(await env.scheduler.init(), true);
        assert.equal(await env.scheduler.export_image({ strokes: [drawStroke()], width: 8, height: 8 }),
            'data:image/png;base64,LEGACY-FALLBACK');
        const webgpu = env.scheduler.backends.webgpu;
        assert.equal(webgpu.failed, false, '读回失败不得置后端 failed');
        assert.equal(env.scheduler.fell_back, false, '不得触发 sticky 回退');
        assert.equal(env.scheduler.phase, 'webgpu', '阶段保持不变');
        // 渲染路径完好：仍由 WebGPU 渲染，且未回退
        assert.equal(await env.scheduler.render_strokes([drawStroke()], {}), true);
        assert.equal(env.scheduler.active_backend, 'webgpu');
    });

    test('读回抛错 → 同样回落 exportImage，不置 failed', async () => {
        const env = buildScheduler({
            readbackPng: async () => { throw new Error('fake: mapAsync 失败'); },
            exportImage: () => 'data:image/png;base64,LEGACY-THROW',
        });
        await env.scheduler.init();
        assert.equal(await env.scheduler.export_image({}), 'data:image/png;base64,LEGACY-THROW');
        assert.equal(env.scheduler.backends.webgpu.failed, false);
        assert.equal(env.scheduler.fell_back, false);
    });

    test('未注入 readbackPng 时：直接走 exportImage（旧算法助手）', async () => {
        const legacy = [];
        const env = buildScheduler({
            readbackPng: null,
            exportImage: (opts) => { legacy.push(opts); return 'data:image/png;base64,LEGACY'; },
        });
        await env.scheduler.init();
        assert.equal(await env.scheduler.export_image({ strokes: [] }), 'data:image/png;base64,LEGACY');
        assert.equal(legacy.length, 1);
    });

    test('两者皆无 → 调度器委托 Canvas2D 旧算法助手（不加载接入层）', async () => {
        const env = buildScheduler({ readbackPng: null, exportImage: null });
        assert.equal(await env.scheduler.export_image({ strokes: [drawStroke()], width: 12, height: 12 }),
            'data:image/png;base64,LEGACY-RASTER');
        assert.equal(env.rasterizer.created.length, 1, '回落到旧算法栅格化助手');
        assert.deepEqual(env.integrationCalls, [], '导出不得触发动态 import');
        assert.equal(env.scheduler.phase, 'undecided', '导出不触发后端决策');
    });

    test('调度器未初始化（首选 webgpu）：导出仍路由到 WebGPU 后端，且不改变阶段', async () => {
        const seen = [];
        const env = buildScheduler({
            readbackPng: async (opts) => { seen.push(opts); return 'data:image/png;base64,PRE-INIT'; },
            exportImage: () => 'data:image/png;base64,LEGACY',
        });
        assert.equal(env.scheduler.phase, 'undecided');
        assert.equal(await env.scheduler.export_image({ strokes: [drawStroke()], width: 4, height: 4 }),
            'data:image/png;base64,PRE-INIT');
        assert.equal(seen.length, 1);
        assert.equal(env.scheduler.phase, 'undecided', '导出不触发后端决策');
        assert.deepEqual(env.integrationCalls, [], '导出不得加载接入层');
        assert.equal(env.rasterizer.created.length, 0, '未装配 Canvas2D 后端');
    });

    test('Canvas2D 接管（开关关闭）：导出走旧算法栅格化，readbackPng 零调用', async () => {
        const seen = [];
        const env = buildScheduler({
            annotationBackend: 'canvas2d',
            readbackPng: async (opts) => { seen.push(opts); return 'data:image/png;base64,GPU-RB'; },
        });
        assert.equal(await env.scheduler.export_image({ strokes: [drawStroke()], width: 20, height: 20 }),
            'data:image/png;base64,LEGACY-RASTER');
        assert.equal(seen.length, 0, 'Canvas2D 路径不得走 GPU 读回');
        assert.equal(env.rasterizer.created.length, 1);
    });

    test('已整体回退（初始化失败）：导出走 Canvas2D 旧算法', async () => {
        const seen = [];
        const env = buildScheduler({
            failIntegration: true,
            readbackPng: async (opts) => { seen.push(opts); return 'data:image/png;base64,GPU-RB'; },
        });
        assert.equal(await env.scheduler.init(), false);
        assert.equal(await env.scheduler.export_image({ strokes: [drawStroke()] }),
            'data:image/png;base64,LEGACY-RASTER');
        assert.equal(seen.length, 0);
        assert.equal(env.scheduler.active_backend, 'canvas2d');
    });

    test('destroy 之后 export_image 返回 null', async () => {
        const env = buildScheduler({ readbackPng: async () => 'data:image/png;base64,X' });
        await env.scheduler.init();
        env.scheduler.destroy();
        assert.equal(await env.scheduler.export_image({}), null);
    });
});

// ==================== 端到端：真实 wgpu-renderer 读回 ====================

describe('端到端 GPU 读回（main.js 读回块 + 真实 wgpu-renderer + fake GPU）', () => {
    const DRAW_CONFIG = {
        canvasW: 320, canvasH: 240, dpr: 2,
        penColor: '#3498db', penWidth: 5, eraserSize: 20, penEffectMode: 'off',
        penMinWidthRatio: 0.4,
    };

    test('一次性读回：纹理尺寸 / copyTextureToBuffer / uniform dpr·resolution / PNG 签名', async () => {
        const fake = createFakeGpu();
        const nav = installNavigator({ gpu: fake.gpu, devicePixelRatio: 1 });
        const { copies, uploads } = installReadbackSupport(fake);
        try {
            const api = evalReadbackBlock(DRAW_CONFIG);
            const url = await api.main_readback_annotation_png({
                strokes: [drawStroke()],
                width: 640,
                height: 480,
            });
            assert.ok(typeof url === 'string' && url.startsWith('data:image/png;base64,'), url);

            // 一次性离屏纹理按请求尺寸创建
            const tex = fake.device.textures.find((t) => t.label === 'wgpu-annotation-readback-oneshot');
            assert.ok(tex, '必须创建一次性离屏纹理');
            assert.deepEqual(tex.size, [640, 480]);
            // 复制目标尺寸 + 256 对齐行距
            assert.equal(copies.length, 1);
            assert.deepEqual(copies[0].copySize, [640, 480, 1]);
            assert.equal(copies[0].destination.bytesPerRow % 256, 0);
            assert.ok(fake.log.some((e) => e[0] === 'copyTextureToBuffer'
                && e[1] === 'wgpu-annotation-readback-oneshot'));
            // uniform：resolution = 物理尺寸、dpr_scale.x = 目标 dpr（640/320）、y = 1
            const uniform = uploads.filter((u) => u.label === 'wgpu-annotation-uniform').pop();
            assert.deepEqual(Array.from(uniform.data.slice(0, 8)),
                [640, 480, 2, 1, 0, 0, 0, 0]);
            // PNG 签名 + IHDR 尺寸
            const bytes = dataUrlBytes(url);
            assert.deepEqual(Array.from(bytes.slice(0, 8)), [137, 80, 78, 71, 13, 10, 26, 10]);
            assert.deepEqual(Array.from(bytes.slice(16, 24)), [0, 0, 2, 128, 0, 0, 1, 224]);
        } finally {
            nav.restore();
        }
    });

    test('渲染器会话复用：连续两次导出只初始化一次（uniform buffer 只建一个）', async () => {
        const fake = createFakeGpu();
        const nav = installNavigator({ gpu: fake.gpu, devicePixelRatio: 1 });
        installReadbackSupport(fake);
        try {
            const api = evalReadbackBlock(DRAW_CONFIG);
            await api.main_readback_annotation_png({ strokes: [drawStroke()], width: 100, height: 80 });
            await api.main_readback_annotation_png({ strokes: [drawStroke()], width: 200, height: 160 });
            const uniforms = fake.device.buffers.filter((b) => b.label === 'wgpu-annotation-uniform');
            assert.equal(uniforms.length, 1, '读回渲染器应跨导出复用');
            const oneshots = fake.device.textures.filter((t) => t.label === 'wgpu-annotation-readback-oneshot');
            assert.equal(oneshots.length, 2, '每次导出各自的一次性纹理');
        } finally {
            nav.restore();
        }
    });

    test('缺省尺寸：未传 width/height 时按 canvasW/H × dpr 读回', async () => {
        const fake = createFakeGpu();
        const nav = installNavigator({ gpu: fake.gpu, devicePixelRatio: 1 });
        const { copies, uploads } = installReadbackSupport(fake);
        try {
            // dpr=1 → 320×240（保持用例轻量；公式与 dpr=2 时一致）
            const api = evalReadbackBlock({ ...DRAW_CONFIG, dpr: 1 });
            const url = await api.main_readback_annotation_png({ strokes: [drawStroke()] });
            assert.ok(url.startsWith('data:image/png;base64,'));
            assert.deepEqual(copies[0].copySize, [320, 240, 1]);
            const uniform = uploads.filter((u) => u.label === 'wgpu-annotation-uniform').pop();
            assert.deepEqual(Array.from(uniform.data.slice(0, 8)), [320, 240, 1, 1, 0, 0, 0, 0]);
        } finally {
            nav.restore();
        }
    });

    test('renderOptions 透传：调用方的几何/视图选项覆盖默认值', async () => {
        const fake = createFakeGpu();
        const nav = installNavigator({ gpu: fake.gpu, devicePixelRatio: 1 });
        const { uploads } = installReadbackSupport(fake);
        try {
            const api = evalReadbackBlock({ ...DRAW_CONFIG, dpr: 1 });
            await api.main_readback_annotation_png({
                strokes: [drawStroke()],
                width: 320,
                height: 240,
                renderOptions: { scale: 3, offsetX: 12, offsetY: -4, penColor: '#ef4444' },
            });
            const uniform = uploads.filter((u) => u.label === 'wgpu-annotation-uniform').pop();
            assert.deepEqual(Array.from(uniform.data.slice(0, 8)), [320, 240, 1, 3, 12, -4, 0, 0]);
            const colors = uploads.filter((u) => u.label.endsWith('-colors')).pop();
            assert.ok(colors, '应上传颜色 buffer');
        } finally {
            nav.restore();
        }
    });

    test('无 strokes（累积纹理路径）→ 直接 null，不创建任何 GPU 资源', async () => {
        const fake = createFakeGpu();
        const nav = installNavigator({ gpu: fake.gpu, devicePixelRatio: 1 });
        installReadbackSupport(fake);
        try {
            const api = evalReadbackBlock(DRAW_CONFIG);
            assert.equal(await api.main_readback_annotation_png({ width: 10, height: 10 }), null);
            assert.equal(fake.device.buffers.length, 0, '不得创建设备资源');
        } finally {
            nav.restore();
        }
    });

    test('navigator.gpu 缺失 → null（由调度器回落旧算法）', async () => {
        setNavigator();
        const api = evalReadbackBlock(DRAW_CONFIG);
        assert.equal(await api.main_readback_annotation_png({ strokes: [drawStroke()], width: 8, height: 8 }), null);
    });

    test('mapAsync 失败 → null（不抛错）', async () => {
        const fake = createFakeGpu();
        const nav = installNavigator({ gpu: fake.gpu, devicePixelRatio: 1 });
        installReadbackSupport(fake, { fail: true });
        try {
            const api = evalReadbackBlock(DRAW_CONFIG);
            assert.equal(await api.main_readback_annotation_png({ strokes: [drawStroke()], width: 40, height: 24 }), null);
            assert.ok(fake.device.buffers.some((b) => b.label.startsWith('wgpu-annotation-readback-')
                && b.destroyed), '读回 buffer 必须销毁');
        } finally {
            nav.restore();
        }
    });

    test('读回块不触碰任何真实画布上下文（headless 画布桩）', async () => {
        const fake = createFakeGpu();
        const nav = installNavigator({ gpu: fake.gpu, devicePixelRatio: 1 });
        const { uploads } = installReadbackSupport(fake);
        try {
            const api = evalReadbackBlock(DRAW_CONFIG);
            await api.main_readback_annotation_png({ strokes: [drawStroke()], width: 64, height: 48 });
            // uniform + 几何 buffer 之外不得有其它绘制调用（无 present / getCurrentTexture）
            assert.ok(!fake.log.some((e) => e[0] === 'getCurrentTexture'), '读回不呈现交换链');
            assert.ok(uploads.every((u) => u.label.startsWith('wgpu-annotation-')), '只写 wgpu-annotation buffer');
        } finally {
            nav.restore();
        }
    });
});