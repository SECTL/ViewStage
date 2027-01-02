/**
 * canvas/wgpu — 内存预算回归（高缩放瓦片显存、读回池、驻留缓冲、几何缓存）
 *
 * 背景：1000 笔 + 4K 高缩放场景下，显存常驻量由四处决定：
 *  1. 离开视口的高 DPR 离屏纹理（单块 4K@4x ≈ 33MB）——缩放收尾必须释放；
 *  2. 读回 MAP_READ buffer 池——最多 1 块 + 空闲回收；
 *  3. 驻留 CPU/GPU 缓冲——大量撤销后按滞后阈值收缩，不长期停峰值；
 *  4. 跨瓦片共享几何缓存——上限 8MB，LRU 淘汰并释放 stroke 强引用。
 */
import { test, describe, beforeEach, afterEach } from 'node:test';
import assert from 'node:assert/strict';
import { installBrowserEnv, installNavigator } from '../../helpers/env.js';
import { createFakeAnnotationCanvas, createFakeGpu } from '../../helpers/fake-gpu.js';
import { create_wgpu_renderer } from '../../../src/modules/canvas/wgpu/wgpu-renderer.js';
import {
    VIEW_SPACE_CANVAS,
    create_wgpu_integration,
} from '../../../src/modules/canvas/wgpu/wgpu-integration.js';

installBrowserEnv();

const flush = () => new Promise((resolve) => setTimeout(resolve, 10));
const countLog = (fake, kind) => fake.log.filter((e) => e[0] === kind).length;
const line = (x0, y0, n = 8, step = 3) => ({
    type: 'draw', color: '#3498db', lineWidth: 6,
    points: Array.from({ length: n }, (_, i) => ({
        fromX: x0 + i * step, fromY: y0, toX: x0 + (i + 1) * step, toY: y0,
    })),
});

/** fake GPU 读回增强：copyTextureToBuffer + MAP_READ buffer 三件套 */
function installReadbackSupport() {
    const origCreateBuffer = fake.device.createBuffer.bind(fake.device);
    fake.device.createBuffer = (desc) => {
        const buf = origCreateBuffer(desc);
        if (desc.usage & 1) {
            buf.mapAsync = async () => {};
            buf.getMappedRange = () => new Uint8Array(desc.size).buffer;
            buf.unmap = () => {};
        }
        return buf;
    };
    const origEncoder = fake.device.createCommandEncoder.bind(fake.device);
    fake.device.createCommandEncoder = (desc) => {
        const enc = origEncoder(desc);
        enc.copyTextureToBuffer = (source, destination, copySize) => {
            fake.log.push(['copyTextureToBuffer',
                (source.texture && source.texture.label) || '',
                (destination.buffer && destination.buffer.label) || '']);
        };
        return enc;
    };
}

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

let fake = null;
let origSetTimeout = null;

beforeEach(() => {
    fake = createFakeGpu();
    installNavigator({ gpu: fake.gpu, devicePixelRatio: 1 });
    origSetTimeout = globalThis.setTimeout;
});

afterEach(() => {
    globalThis.setTimeout = origSetTimeout;
    delete globalThis.navigator.gpu;
    delete globalThis.document;
    delete globalThis.window.DRAW_CONFIG;
    delete globalThis.window.state;
});

describe('内存预算', () => {
    test('缩放收尾释放视口外残留高 DPR 瓦片，保留可见瓦片', async () => {
        const container = makeContainer();
        globalThis.document = {
            createElement() {
                const c = createFakeAnnotationCanvas('webgpu', fake.log);
                c.className = '';
                c.parentNode = null;
                c.style = c.style || {};
                return c;
            },
        };
        globalThis.window.DRAW_CONFIG = {
            annotationBackend: 'webgpu', canvasW: 200, canvasH: 100,
            tileCols: 4, tileRows: 4, screenW: 80, screenH: 40,
            baseDpr: 1, dprMax: 4, wgpuDprMax: 4, dprStep: 0.25,
            penEffectMode: 'off',
        };
        const state = { scale: 4, canvasX: 0, canvasY: 0 };
        globalThis.window.state = state;
        const strokes = [line(0, 0, 40, 4)];
        const integ = create_wgpu_integration({
            container,
            getConfig: () => globalThis.window.DRAW_CONFIG,
            getState: () => state,
            getStrokes: () => strokes,
        });
        const view = (scale, canvasX, canvasY) => ({
            canvasX, canvasY, scale,
            visibleRect: {
                x: Math.max(0, -canvasX / scale),
                y: Math.max(0, -canvasY / scale),
                width: 80 / scale,
                height: 40 / scale,
                padding: 0,
            },
            space: VIEW_SPACE_CANVAS,
        });
        try {
            await integ.render_all(strokes, view(4, 0, 0));
            assert.equal(container.children.length, 1, '高缩放仅建可见瓦片 0_0');
            const first = container.children[0];
            assert.ok(fake.log.some((e) => e[0] === 'createTexture'
                && e[1] === 'wgpu-annotation-offscreen' && e[2] === 200 && e[3] === 100),
                '0_0 离屏纹理为 tile(50×25) × DPR=4 = 200×100');

            // 平移到 1_0：0_0 变离屏但仍持有 DPR=4 表面
            state.canvasX = -240;
            await integ.render_all(strokes, view(4, -240, 0));
            assert.equal(container.children.length, 2);
            assert.equal(countLog(fake, 'destroyTexture'), 0);

            // 收尾缩放到 DPR=1：1_0 升级，0_0 的高 DPR 表面必须释放
            state.scale = 1;
            state.canvasX = -60;
            const destroysBefore = countLog(fake, 'destroyTexture');
            integ.sync_view(view(1, -60, 0));
            await flush();
            assert.ok(countLog(fake, 'destroyTexture') > destroysBefore,
                '视口外高 DPR 离屏纹理已销毁');
            assert.ok(!container.children.includes(first), '0_0 高 DPR 瓦片已从 DOM 移除');
            assert.ok(fake.log.some((e) => e[0] === 'createTexture'
                && e[1] === 'wgpu-annotation-offscreen' && e[2] === 50 && e[3] === 25),
                '可见瓦片按 DPR=1 重建离屏纹理');
        } finally {
            integ.destroy();
        }
    });

    test('读回 MAP_READ buffer 池上限 1，空闲与销毁时释放', async () => {
        const canvas = createFakeAnnotationCanvas('webgpu');
        const renderer = create_wgpu_renderer(canvas);
        await renderer.init();
        renderer.resize(64, 32, 1);
        installReadbackSupport();
        try {
            const r1 = await renderer.readback_pixels({ strokes: [line(0, 0)] });
            const r2 = await renderer.readback_pixels({ strokes: [line(0, 0)] });
            assert.ok(r1 && r2);
            assert.equal(renderer.document_stats().readbackPoolBytes > 0, true,
                '读回后池内保留 1 块 buffer');
            const allocated = fake.log.filter((e) => e[0] === 'createBuffer'
                && String(e[1]).includes('wgpu-annotation-readback-')).length;
            assert.equal(allocated, 1, '第二次读回复用同一 buffer，不重复分配');

            // 空闲回收：捕获 30s 定时器并手动触发
            let evict = null;
            globalThis.setTimeout = (cb) => { evict = cb; return { unref() {} }; };
            await renderer.readback_pixels({ strokes: [line(0, 0)] });
            assert.equal(typeof evict, 'function');
            const destroysBefore = countLog(fake, 'destroyBuffer');
            evict();
            assert.equal(renderer.document_stats().readbackPoolBytes, 0, '空闲回收清空池');
            assert.ok(countLog(fake, 'destroyBuffer') > destroysBefore, '空闲回收销毁 buffer');
        } finally {
            renderer.destroy();
        }
    });

    test('大量撤销后驻留 CPU/GPU 缓冲滞回收缩，几何缓存不超过 8MB', async () => {
        const canvas = createFakeAnnotationCanvas('webgpu');
        const renderer = create_wgpu_renderer(canvas);
        await renderer.init();
        renderer.resize(200, 100, 1);
        try {
            const strokes = Array.from({ length: 120 }, (_, i) => line(i * 2, (i % 10) * 8, 10, 3));
            await renderer.render_document(strokes, { scale: 1 });
            const peak = renderer.document_stats();
            assert.ok(peak.residentBytes > 0);
            assert.ok(peak.geometryCacheBytes <= 8 * 1024 * 1024, '几何缓存受 8MB 上限约束');

            const destroysBefore = countLog(fake, 'destroyBuffer');
            await renderer.render_document([strokes[0]], { scale: 1 });
            const shrunk = renderer.document_stats();
            assert.ok(shrunk.residentBytes < peak.residentBytes * 0.5,
                `驻留容量显著收缩：${peak.residentBytes} → ${shrunk.residentBytes}`);
            assert.ok(countLog(fake, 'destroyBuffer') > destroysBefore, '旧 GPU 驻留缓冲已销毁');

            // 收缩后继续追加仍正常渲染
            await renderer.render_document([strokes[0], line(99, 99)], { scale: 1 });
            assert.equal(renderer.document_stats().strokes, 2);
        } finally {
            renderer.destroy();
        }
    });

    test('高缩放整块瓦片离屏纹理按视口窗口分配（wgpuTileWindow=false 可回退整块）', async () => {
        const run = async (windowed) => {
            const f = createFakeGpu();
            installNavigator({ gpu: f.gpu, devicePixelRatio: 1 });
            const container = makeContainer();
            globalThis.document = {
                createElement() {
                    const c = createFakeAnnotationCanvas('webgpu', f.log);
                    c.className = '';
                    c.parentNode = null;
                    c.style = c.style || {};
                    return c;
                },
            };
            globalThis.window.DRAW_CONFIG = {
                annotationBackend: 'webgpu', canvasW: 4000, canvasH: 3000,
                tileCols: 4, tileRows: 4, screenW: 1000, screenH: 800,
                baseDpr: 1, dprMax: 4, wgpuDprMax: 4, dprStep: 0.25,
                penEffectMode: 'off', wgpuTileWindow: windowed,
            };
            const state = { scale: 4, canvasX: 0, canvasY: 0 };
            globalThis.window.state = state;
            const strokes = [line(500, 100, 100, 4)];
            const integ = create_wgpu_integration({
                container,
                getConfig: () => globalThis.window.DRAW_CONFIG,
                getState: () => state,
                getStrokes: () => strokes,
            });
            const view = {
                canvasX: 0, canvasY: 0, scale: 4,
                visibleRect: { x: 0, y: 0, width: 250, height: 200, padding: 0 },
                space: VIEW_SPACE_CANVAS,
            };
            try {
                await integ.render_all(strokes, view);
                const mem = integ.memory_stats();
                const tex = f.log.find((e) => e[0] === 'createTexture'
                    && e[1] === 'wgpu-annotation-offscreen');
                return { mem, tex };
            } finally {
                integ.destroy();
            }
        };

        try {
            const win = await run(true);
            assert.ok(win.tex, '创建了离屏纹理');
            const winPx = win.tex[2] * win.tex[3];
            const fullPx = 1000 * 4 * (750 * 4); // tile 1000×750 × DPR 4
            assert.ok(winPx < fullPx * 0.25,
                `窗口离屏纹理 ${win.tex[2]}×${win.tex[3]} 远小于整块 ${fullPx} px`);
            assert.equal(win.mem.windowedTiles, 1, '高缩放瓦片标记为窗口模式');
            assert.ok(win.mem.tileBytes < fullPx * 4 * 0.3, '离屏纹理字节按窗口计');

            const full = await run(false);
            assert.equal(full.tex[2], 4000, '关闭窗口回退整块瓦片纹理（4000×3000）');
            assert.equal(full.tex[3], 3000);
            assert.equal(full.mem.windowedTiles, 0);
        } finally {
            delete globalThis.navigator.gpu;
            delete globalThis.document;
            delete globalThis.window.DRAW_CONFIG;
            delete globalThis.window.state;
        }
    });

    test('compact_resident 按实际占用收缩驻留缓冲并整表重传，已紧致时不重复收缩', async () => {
        const canvas = createFakeAnnotationCanvas('webgpu');
        const renderer = create_wgpu_renderer(canvas);
        await renderer.init();
        renderer.resize(200, 100, 1);
        try {
            const strokes = Array.from({ length: 120 }, (_, i) => line(i * 2, (i % 10) * 8, 10, 3));
            await renderer.render_document(strokes, { scale: 1 });
            const peak = renderer.document_stats();
            assert.ok(peak.capacityVertices > peak.vertices * 1.2, '批量预分配保留 1.5× 余量');

            const compacted = renderer.compact_resident();
            const tight = renderer.document_stats();
            assert.equal(compacted, true, '确有余量时收缩生效');
            assert.ok(tight.residentBytes < peak.residentBytes * 0.85,
                `驻留容量收缩：${peak.residentBytes} → ${tight.residentBytes}`);
            assert.ok(tight.capacityVertices >= tight.vertices
                && tight.capacityVertices <= Math.ceil(tight.vertices * 1.1) + 1, '收缩到 used×1.1');
            assert.ok(tight.lastUploadBytes >= tight.vertices * 28, 'GPU 驻留缓冲整表重传');
            assert.equal(tight.sections, strokes.length, '快照/区段完整保留');

            await renderer.render_document(strokes, { scale: 1 });
            assert.equal(renderer.document_stats().lastDelta, 'none', '同一文档仍零重绘');
            assert.equal(renderer.compact_resident(), false, '已紧致时二次调用不重复收缩');

            await renderer.render_document([...strokes, line(300, 0, 10, 3)], { scale: 1 });
            assert.equal(renderer.document_stats().strokes, strokes.length + 1, '收缩后追加仍正常');
        } finally {
            renderer.destroy();
        }
    });
});
