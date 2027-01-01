/**
 * canvas/wgpu/view-convention.test.js — 共用視圖約定：「哪一層負責偏移」
 *
 * 背景（黑板代理上報的既有層面問題，2026-12-14 收口）：
 *   wgpu 批注表面一律挂在带 CSS transform 的容器（canvasWrapper / bb_wrapper）内，
 *   容器 transform = translate3d(canvasX, canvasY, 0) scale(scale)（transform-origin 0 0），
 *   与 imageElement / 瓦片共用同一套变换。若同时把 view.canvasX/canvasY/scale 写进
 *   着色器 uniform，平移/缩放就与 CSS transform **叠加两次** → 笔迹相对图片错位。
 *
 * 本文件用 fake GPU + uniform 斷言 + 幾何斷言鎖定約定：
 *   A. 主窗口/接入層（wgpu-integration.js）：
 *      - VIEW_SPACE_CANVAS：着色器 scale/offset 恒等、DPR 仍按 state.scale 推导；
 *      - 平移不改 DPR → 不重繪（CSS transform 整体搬动表面，落定态/动画中态零错位）；
 *      - 缩放改 DPR → 重繪只提光栅分辨率，缩放仍由 CSS transform 承担；
 *      - VIEW_SPACE_SCREEN（缺省）保持既有低层契约（原样进 uniform，不回歸）；
 *      - 合成映射（CSS transform × 着色器）≡ 图片/瓦片映射，px 级零偏移（含线宽）；
 *      - 反向量化「双叠加」的偏移量，证明修复必要（修前可観測、修后为 0）。
 *   B. 預覽 stage（wgpu-annotation-layer.js create_preview_stage）：同约定。
 *   C. 黑板路徑：视图像形状 + 同一 space → 同一 normalization；源码契约。
 *   D. 三路径一致 + 文档契约 + 落定态/动画中态。
 *
 * 進程模型假計：node --test 每文件獨立進程；全局桩互不影响。
 */
import { test, describe, beforeEach, afterEach } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';
import { installBrowserEnv, installNavigator } from '../../helpers/env.js';
import { createFakeAnnotationCanvas, createFakeGpu } from '../../helpers/fake-gpu.js';
import {
    VIEW_SPACE_CANVAS,
    VIEW_SPACE_SCREEN,
    create_wgpu_integration,
} from '../../../src/modules/canvas/wgpu/wgpu-integration.js';
import { create_preview_stage } from '../../../src/modules/canvas/wgpu/wgpu-annotation-layer.js';

installBrowserEnv(); // window = globalThis，供 DRAW_CONFIG / state 讀写

const here = dirname(fileURLToPath(import.meta.url));
const repoRoot = join(here, '..', '..', '..');
const read = (rel) => readFileSync(join(repoRoot, rel), 'utf8');

// ==================== 测试替身 ====================

/** 容器替身：記錄 appendChild / removeChild */
function makeContainer() {
    const children = [];
    return {
        children,
        get childCount() { return children.length; },
        appendChild(el) { children.push(el); el.parentNode = this; return el; },
        removeChild(el) {
            const i = children.indexOf(el);
            if (i >= 0) children.splice(i, 1);
            el.parentNode = null;
            return el;
        },
    };
}

/** document.createElement('canvas') 替身：复用 fake-gpu 画布（带 webgpu context 記錄） */
function installDocumentStub(log) {
    const created = [];
    globalThis.document = {
        createElement(tag) {
            const canvas = createFakeAnnotationCanvas('webgpu', log);
            canvas.tag = tag;
            canvas.className = '';
            canvas.parentNode = null;
            created.push(canvas);
            return canvas;
        },
    };
    return { created };
}

/** 包装 queue.writeBuffer 捕獲 uniform 浮点内容 */
function captureUniform(fake) {
    const snapshots = [];
    const dev = fake.device;
    const orig = dev.queue.writeBuffer;
    dev.queue.writeBuffer = function (buffer, offset, data) {
        orig.call(this, buffer, offset, data);
        if (buffer.label === 'wgpu-annotation-uniform' && data && data.length >= 8) {
            snapshots.push(Array.from(data.slice(0, 8)));
        }
    };
    return snapshots;
}

const drawStroke = () => ({
    type: 'draw',
    color: '#3498db',
    points: [
        { fromX: 20, fromY: 15, toX: 120, toY: 40 },
        { fromX: 120, fromY: 40, toX: 160, toY: 70 },
    ],
    lineWidth: 8,
});

/** 冲洗衣 sync_view 内部不等候的 render_all 异步行 */
function flush() {
    return new Promise(resolve => setTimeout(resolve, 0))
        .then(() => new Promise(resolve => setTimeout(resolve, 0)));
}

const submitCount = (fake) => fake.log.filter((e) => e[0] === 'submit').length;

// ==================== 合成映射模型（wgpu-shaders.js × CSS transform） ====================

/**
 * 着色器頂点映射（wgpu-shaders.js vs_main）：画布坐标 p → 画布元素**本地 CSS px**
 *   world = (p * scale + offset) * dpr ；元素 CSS px = world / dpr = p*scale + offset
 * uniform 布局：[resolution.x, resolution.y, dpr, scale, offsetX, offsetY, pad, pad]
 */
function shaderLocal(p, u) {
    return { x: p.x * u[3] + u[4], y: p.y * u[3] + u[5] };
}

/**
 * 容器 CSS transform（.canvas-wrapper / .bb-canvas-wrapper：transform-origin 0 0，
 * `translate3d(canvasX, canvasY, 0) scale(scale)`）：本地 → 屏幕
 */
function cssScreen(local, view) {
    return { x: view.canvasX + local.x * view.scale, y: view.canvasY + local.y * view.scale };
}

/** 正确的屏幕映射：imageElement / 瓦片 / overlay 共用 = canvasX + p*scale */
function imageScreen(p, view) {
    return cssScreen(p, view);
}

/** 屏幕上看到的线宽（画布单位 lineWidth → 屏幕 px）：画布 px → 屏幕 px = ×view.scale */
function screenLineWidth(lineWidth, u, view) {
    return lineWidth * u[3] * view.scale;
}

/** 合成映射：CSS transform × 着色器（uniform u 由 fake GPU 捕获） */
function composedScreen(p, u, view) {
    return cssScreen(shaderLocal(p, u), view);
}

/** 近似相等（px 级零偏移用精确比较；反向量化用容差） */
function assertNear(actual, expected, tol, msg) {
    assert.ok(Math.abs(actual.x - expected.x) <= tol && Math.abs(actual.y - expected.y) <= tol,
        `${msg}: 期望 (${expected.x}, ${expected.y})，實際 (${actual.x}, ${actual.y})`);
}

// ==================== 环境 ====================

let fake = null;
let uniforms = [];
let container = null;
let created = [];

function baseConfig(extra = {}) {
    globalThis.window.DRAW_CONFIG = {
        annotationBackend: 'webgpu',
        canvasW: 200,
        canvasH: 100,
        baseDpr: 2,
        dprMin: 1,
        dprMax: 4,
        wgpuDprMax: 4,
        dprStep: 0.25,
        dynamicDprEnabled: true,
        penColor: '#3498db',
        penWidth: 5,
        eraserSize: 20,
        penEffectMode: 'off',
        ...extra,
    };
    globalThis.window.state = { scale: 1, canvasX: 0, canvasY: 0 };
}

function setupGpu() {
    fake = createFakeGpu();
    installNavigator({ gpu: fake.gpu });
    const doc = installDocumentStub(fake.log);
    created = doc.created;
    uniforms = captureUniform(fake);
    container = makeContainer();
    return fake;
}

/** 主窗口同形状的接入層實例（container = canvasWrapper 替身） */
function makeIntegration(state, strokes = [drawStroke()]) {
    return create_wgpu_integration({
        container,
        getConfig: () => globalThis.window.DRAW_CONFIG,
        getState: () => state,
        getStrokes: () => strokes,
    });
}

beforeEach(() => {
    baseConfig();
    setupGpu();
});

afterEach(() => {
    delete globalThis.window.DRAW_CONFIG;
    delete globalThis.window.state;
    Object.defineProperty(globalThis, 'document', {
        value: undefined, configurable: true, writable: true,
    });
});

// ==================== A. 主窗口 / 接入層 ====================

describe('view 約定 — 接入層（主窗口路徑）：canvas 空間恆等 + DPR 推導保持', () => {
    test('VIEW_SPACE_CANVAS：uniform scale 恆等（1），offset 为 tile-local（不含 CSS pan），DPR 按 state.scale 推導', async () => {
        const state = { scale: 1.5, canvasX: -240, canvasY: 130 };
        const integration = makeIntegration(state);

        assert.equal(await integration.render_all([drawStroke()], {
            canvasX: -240, canvasY: 130, scale: 1.5, space: VIEW_SPACE_CANVAS,
        }), true);

        const u = uniforms[uniforms.length - 1];
        assert.equal(u[3], 1, 'canvas 空間：着色器 scale 恆等（缩放由 CSS transform 承担）');
        // tiled: offset = -tileOrigin (tile-local). Must NOT include canvasX/canvasY (CSS pan)
        assert.equal(u[4] % 1, 0);
        assert.equal(u[5] % 1, 0);
        assert.notEqual(u[4], -240, '不得把 CSS panX 写入 uniform（会双重平移）');
        assert.notEqual(u[5], 130, '不得把 CSS panY 写入 uniform（会双重平移）');
        assert.equal(u[2], 3, 'DPR 仍按 scale 推導（1.5×baseDpr2 = 3）——缩放着色不掉清晰度');
        // tiled canvas: first tile has tile-sized backing store
        assert.ok(integration.canvas.width > 0);
        assert.ok(integration.canvas.height > 0);
        assert.equal(integration.canvas.style.position, 'absolute');
    });

    test('VIEW_SPACE_CANVAS：非有限/畸形的 view 字段不影響恆等（scale 恆等、offset 不含 pan）', async () => {
        const state = { scale: 1.5, canvasX: -240, canvasY: 130 };
        const integration = makeIntegration(state);

        await integration.render_all([drawStroke()], {
            canvasX: NaN, canvasY: undefined, scale: 'x', space: VIEW_SPACE_CANVAS,
        });
        const u = uniforms[uniforms.length - 1];
        assert.equal(u[3], 1);
        assert.notEqual(u[4], -240);
        assert.notEqual(u[5], 130);
        assert.equal(u[2], 3, 'DPR 推導不受畸形字段影響（取 state.scale）');
    });

    test('VIEW_SPACE_CANVAS：顯式 view.dpr 仍優先（離屏表面的診斷通道不變）', async () => {
        const state = { scale: 1.5, canvasX: 0, canvasY: 0 };
        const integration = makeIntegration(state);
        await integration.render_all([drawStroke()], { dpr: 2, space: VIEW_SPACE_CANVAS });
        const u = uniforms[uniforms.length - 1];
        assert.equal(u[2], 2, '显式 dpr 優先');
        assert.equal(u[3], 1, '恒等不受显式 dpr 影響');
        assert.ok(integration.canvas.width > 0);
    });
});

describe('view 約定 — 接入層：平移不重繪、縮放才重繪（DPR 語義同瓦片）', () => {
    test('平移（canvasX/canvasY 變化、scale 不變）→ sync_view 不重繪且 uniform 保持恆等', async () => {
        const state = { scale: 1, canvasX: 0, canvasY: 0 };
        const integration = makeIntegration(state);
        await integration.render_all([drawStroke()], {
            canvasX: 0, canvasY: 0, scale: 1, space: VIEW_SPACE_CANVAS,
        });
        const before = submitCount(fake);
        const u0 = uniforms[uniforms.length - 1];

        // 平移收尾：DPR/尺寸未變 → 不重繪（表面由 CSS transform 整体搬动）
        state.canvasX = -80;
        state.canvasY = 40;
        assert.equal(integration.sync_view({
            canvasX: -80, canvasY: 40, scale: 1, space: VIEW_SPACE_CANVAS,
        }), true);
        await flush();
        assert.equal(submitCount(fake), before, '平移不改 DPR → 零重繪');
        assert.deepEqual(uniforms[uniforms.length - 1], u0, '既有 uniform 不被改写（画面内容原地不动）');
    });

    test('缩放（scale 變化）→ DPR 變化 → 全量重繪，且重繪後 uniform 仍恆等', async () => {
        const state = { scale: 1, canvasX: 0, canvasY: 0 };
        const integration = makeIntegration(state);
        await integration.render_all([drawStroke()], {
            canvasX: 0, canvasY: 0, scale: 1, space: VIEW_SPACE_CANVAS,
        });
        const before = submitCount(fake);

        state.scale = 1.5;
        assert.equal(integration.sync_view({
            canvasX: -10, canvasY: -20, scale: 1.5, space: VIEW_SPACE_CANVAS,
        }), true);
        await flush();
        assert.ok(submitCount(fake) > before, '缩放改 DPR → 全量重繪');
        const u = uniforms[uniforms.length - 1];
        assert.equal(u[3], 1, '重繪後仍恆等（缩放本身由 CSS transform 承担，重繪只提分辨率）');
        assert.notEqual(u[4], -10);
        assert.notEqual(u[5], -20);
        assert.equal(u[2], 3, 'DPR 随新 scale 推導');
        assert.ok(integration.canvas.width > 0);
    });
});

describe('view 約定 — 接入層：VIEW_SPACE_SCREEN（缺省）既有低層契約不回歸', () => {
    test('缺省 space：view.canvasX/canvasY/scale 原樣進 uniform（低層透傳契約保持）', async () => {
        const state = { scale: 1 };
        const integration = makeIntegration(state);
        await integration.render_all([drawStroke()], { canvasX: 10, canvasY: 20, scale: 1.5, dpr: 2 });
        const u = uniforms[uniforms.length - 1];
        assert.equal(u[2], 2, 'dpr 透传');
        assert.equal(u[3], 1.5, 'scale 透传');
        assert.equal(u[4], 10, 'offsetX 透传');
        assert.equal(u[5], 20, 'offsetY 透传');
    });

    test('VIEW_SPACE_SCREEN 常量值穩定（字面量被三處調用點共用）', () => {
        assert.equal(VIEW_SPACE_CANVAS, 'canvas');
        assert.equal(VIEW_SPACE_SCREEN, 'screen');
    });
});

describe('view 約定 — 幾何不変量：合成映射 ≡ 圖片/瓦片映射（px 級零偏移）', () => {
    const CASES = [
        { scale: 1, canvasX: -460, canvasY: -300 },   // 靜止態：默認 scale + 初始平移
        { scale: 1.5, canvasX: -240, canvasY: 130 },  // 放大落定態
        { scale: 0.5, canvasX: 0, canvasY: 0 },      // 縮小
        { scale: 2, canvasX: -700, canvasY: -420 },   // 2x 滿鋪 + 平移
    ];
    const POINT = { x: 133, y: 71 };
    const WIDTH = 8;

    test('每個 (scale, canvasX, canvasY) 落定態：筆跡像素与圖片映射完全重合（含線寬）', async () => {
        for (const view of CASES) {
            const state = { scale: view.scale, canvasX: view.canvasX, canvasY: view.canvasY };
            const integration = makeIntegration(state);
            await integration.render_all([drawStroke()], { ...view, space: VIEW_SPACE_CANVAS });
            const u = uniforms[uniforms.length - 1];

            assertNear(composedScreen(POINT, u, view), imageScreen(POINT, view), 1e-9,
                `scale=${view.scale} canvasX=${view.canvasX} 笔迹位置`);
            assert.equal(screenLineWidth(WIDTH, u, view), WIDTH * view.scale,
                `scale=${view.scale} 屏幕线宽应 = lineWidth×scale（与 Canvas2D overlay 同基準）`);
            integration.destroy();
        }
    });

    test('雙疊加量化（修前可観測）：screen 空間同一狀態的偏移 = scale·(p·(scale−1)+offset)', async () => {
        const view = { scale: 1.5, canvasX: -240, canvasY: 130 };
        const state = { scale: view.scale, canvasX: view.canvasX, canvasY: view.canvasY };
        const integration = makeIntegration(state);
        // 缺省 space（screen）= 修复前的实际行为：offset/scale 与 CSS transform 叠加两次
        await integration.render_all([drawStroke()], view);
        const u = uniforms[uniforms.length - 1];

        const composed = composedScreen(POINT, u, view);
        const expected = imageScreen(POINT, view);
        const predicted = {
            x: view.scale * (POINT.x * (view.scale - 1) + view.canvasX),
            y: view.scale * (POINT.y * (view.scale - 1) + view.canvasY),
        };
        assertNear(composed, {
            x: expected.x + predicted.x, y: expected.y + predicted.y,
        }, 1e-9, 'screen 空間合成 = 正确映射 + 双叠加偏移');
        assert.ok(Math.abs(predicted.x) > 100, '双叠加偏移達 px 級（本例 > 100px，肉眼可見錯位）');
        assert.equal(screenLineWidth(WIDTH, u, view), WIDTH * view.scale * view.scale,
            '双叠放下线宽按 scale² 变粗');
    });
});

// ==================== B. 預覽 stage ====================

describe('view 約定 — 預覽 stage（create_preview_stage）', () => {
    function makeStage(state, extra = {}) {
        globalThis.window.state = state;
        return create_preview_stage({
            container,
            getConfig: () => globalThis.window.DRAW_CONFIG,
            getState: () => globalThis.window.state,
            getStrokes: () => [],
            ...extra,
        });
    }

    test('VIEW_SPACE_CANVAS：begin 不建表面，首段提交的 uniform 恒等、DPR 跟 scale、呈现子矩形', async () => {
        const stage = makeStage({ scale: 1.5, canvasX: -240, canvasY: 130 }, { space: VIEW_SPACE_CANVAS });
        assert.equal(await stage.begin([drawStroke()]), true);
        assert.equal(stage.canvas, null, 'begin 不应建立表面（延迟到首段 GPU）');
        assert.equal(stage.view.dpr, 3, '视图在 begin 时解析并冻结');

        assert.equal(await stage.submit_segments([seg()]), true);
        const u = uniforms[uniforms.length - 1];
        assert.equal(u[3], 1, '预览同样画布坐标系：着色器 scale 恒等');
        assert.equal(u[4], 0);
        assert.equal(u[5], 0);
        assert.equal(u[2], 3, 'DPR 跟 scale 推导（与主批注同公式）');
        // 首段提交后建立为笔画包络（合成表面 = 笔画包络，非全画布 = CSS 大小 × DPR）
        const c = stage.canvas;
        assert.ok(parseFloat(c.style.width) > 0 && parseFloat(c.style.width) < 200, '应为子矩形');
        assert.ok(parseFloat(c.style.height) > 0 && parseFloat(c.style.height) < 100, '应为子矩形');
        assert.equal(c.width, Math.round(parseFloat(c.style.width) * 3));
        assert.equal(stage.view.scale, 1, 'stage.view 暴露归一化视图');
        assert.equal(stage.view.offsetX, 0);
        assert.equal(stage.view.space, VIEW_SPACE_CANVAS);
    });

    test('VIEW_SPACE_CANVAS：視圖整筆凍結——筆畫中途平移/缩放不改已畫像素的合成映射', async () => {
        const stage = makeStage({ scale: 1, canvasX: 0, canvasY: 0 }, { space: VIEW_SPACE_CANVAS });
        await stage.begin([drawStroke()]);
        assert.equal(await stage.submit_segments([seg()]), true);
        const u0 = uniforms[uniforms.length - 1];

        // 進行中的一筆：用户平移/缩放（表面尺寸与 uniform 都不该变）
        globalThis.window.state = { scale: 3, canvasX: -400, canvasY: 250 };
        assert.equal(await stage.submit_segments([seg(40, 25, 60, 35)]), true);
        const u1 = uniforms[uniforms.length - 1];
        assert.equal(stage.view.scale, 1, '視圖在 begin 時凍結');
        assert.deepEqual(u1.slice(2, 6), [u0[2], 1, 0, 0], '增量提交仍用 begin 時的正規化視圖');
        // 交换链尺寸 = 包絡盒 CSS 盒 × 凍結的 DPR，不随中途缩放變動
        assert.equal(stage.canvas.width, Math.round(parseFloat(stage.canvas.style.width) * stage.view.dpr));
        // 已畫像素的合成映射不随中途手势改變（冻结視圖 + 恒等着色器）
        const frozenView = { scale: 1, canvasX: 0, canvasY: 0 };
        assertNear(composedScreen({ x: 60, y: 30 }, u1, frozenView),
            imageScreen({ x: 60, y: 30 }, frozenView), 1e-9, '中途手势不改合成映射');
    });

    test('VIEW_SPACE_SCREEN（缺省）：既有低層契約不回歸（state 的 canvasX/canvasY/scale 原樣進 uniform）', async () => {
        const stage = makeStage({ scale: 1.5, canvasX: 7, canvasY: 9 });
        await stage.begin([drawStroke()]);
        assert.equal(await stage.submit_segments([seg()]), true);
        const u = uniforms[uniforms.length - 1];
        assert.equal(u[3], 1.5, 'scale 透传');
        assert.equal(u[4], 7, 'offsetX 透传');
        assert.equal(u[5], 9, 'offsetY 透传');
    });

    test('高缩放清晰度：预览表面收缩到视口子矩形，DPR 按 scale 推导且不被整幅画布预算压糊', async () => {
        // 4x 缩放 + 4000×3000 画布：旧实现离屏表面 = 整幅画布，8M 像素预算把 DPR 压到
        // ≈0.82（scale 4 时屏幕放大 5 倍 → 即时笔迹发虚）。新实现表面只覆盖可见区域，
        // 物理像素 ≈ 2000×1500 屏幕像素，DPR 可保持 4（与主批注瓦片同基准）。
        baseConfig({
            screenW: 2000, screenH: 1500,
            canvasW: 4000, canvasH: 3000,
            baseDpr: 1, dprMax: 4, wgpuDprMax: 4,
        });
        const stage = makeStage({ scale: 4, canvasX: -500, canvasY: -300 }, { space: VIEW_SPACE_CANVAS });
        await stage.begin([drawStroke()]);
        assert.equal(await stage.submit_segments([seg(150, 100, 160, 100)]), true);

        // 可见画布矩形 = [125, 625] × [75, 450]（2000/4 × 1500/4），表面尺寸/原点与之对齐
        assert.deepEqual(stage.stats.surface, { w: 500, h: 375, dpr: 4 });
        const u = uniforms[uniforms.length - 1];
        assert.equal(u[3], 1, '画布空间：着色器 scale 恒等');
        assert.equal(u[4], -125, 'offsetX = -表面原点（画布坐标 → 表面局部坐标）');
        assert.equal(u[5], -75, 'offsetY = -表面原点');
        assert.equal(u[2], 4, 'DPR 保持按 scale 推导（不被整幅画布像素预算压低）');
        const c = stage.canvas;
        assert.ok(parseFloat(c.style.left) >= 125 && parseFloat(c.style.width) <= 500,
            '交换链呈现盒位于视口子表面内（画布坐标）');
        assert.equal(c.width, Math.round(parseFloat(c.style.width) * 4),
            '物理像素 = CSS 盒 × DPR（高缩放屏幕 1:1）');
    });

    test('預覽與主批注表面同幾何（canvas 空間：邏輯尺寸/DPR 一致，呈現為子矩形）', async () => {
        const state = { scale: 1.5, canvasX: -240, canvasY: 130 };
        globalThis.window.state = { ...state };
        const integration = makeIntegration(state);
        await integration.render_all([drawStroke()], { ...state, space: VIEW_SPACE_CANVAS });
        const mainCanvas = integration.canvas;

        const stage = makeStage({ ...state }, { space: VIEW_SPACE_CANVAS });
        await stage.begin([drawStroke()]);
        assert.equal(await stage.submit_segments([seg()]), true);
        const previewCanvas = stage.canvas;

        assert.notEqual(previewCanvas, mainCanvas, '預覽與主畫布分離');
        // 離屏表面（無視口約束）= 主畫布邏輯尺寸 × 同一 DPR，與主畫布同源同公式
        assert.deepEqual(stage.stats.surface, { w: 200, h: 100, dpr: 3 });
        assert.ok(mainCanvas.width > 0);
        assert.equal(previewCanvas.width, Math.round(parseFloat(previewCanvas.style.width) * 3),
            '預覽畫布像素 = 子矩形 CSS × 同一 DPR');
        assert.equal(previewCanvas.height, Math.round(parseFloat(previewCanvas.style.height) * 3));
        assert.ok(parseFloat(previewCanvas.style.width) < 200, '呈現只覆蓋筆畫包絡（無全屏白框）');
    });;;
});

// ==================== C. 黑板路徑 ====================

describe('view 約定 — 黑板路徑（blackboard.js 的视图像形状）', () => {
    test('黑板视图像（canvas_x/canvas_y/scale）+ VIEW_SPACE_CANVAS → uniform 恆等、DPR 按 scale', async () => {
        // 与 blackboard.js _wgpu_render_all 傳出的 view 同形狀
        const view = { canvasX: -240, canvasY: 130, scale: 1.75, space: VIEW_SPACE_CANVAS };
        const state = { scale: view.scale, canvasX: view.canvasX, canvasY: view.canvasY };
        const integration = makeIntegration(state);

        assert.equal(await integration.render_all([drawStroke()], view), true);
        const u = uniforms[uniforms.length - 1];
        assert.equal(u[3], 1, '黑板 GPU 画布同样恒等（bb_wrapper 的 CSS transform 承担偏移）');
        assert.equal(u[4], 0);
        assert.equal(u[5], 0);
        assert.equal(u[2], 3.5, 'DPR 按 scale 推導（1.75×2 = 3.5，未 clamped）');
        assert.ok(integration.canvas.width > 0);
    });

    test('黑板平移/缩放收尾：sync_view 的 DPR 語義与主窗口一致（平移不重繪、缩放才重繪）', async () => {
        const view = { canvasX: -240, canvasY: 130, scale: 1.75, space: VIEW_SPACE_CANVAS };
        const state = { scale: view.scale, canvasX: view.canvasX, canvasY: view.canvasY };
        const integration = makeIntegration(state);
        await integration.render_all([drawStroke()], view);

        const before = submitCount(fake);
        // 平移收尾（scale 不變）
        assert.equal(integration.sync_view({
            canvasX: -300, canvasY: 90, scale: 1.75, space: VIEW_SPACE_CANVAS,
        }), true);
        await flush();
        assert.equal(submitCount(fake), before, '平移不重繪');
        // 缩放收尾
        state.scale = 2;
        assert.equal(integration.sync_view({
            canvasX: -300, canvasY: 90, scale: 2, space: VIEW_SPACE_CANVAS,
        }), true);
        await flush();
        assert.ok(submitCount(fake) > before, '缩放改 DPR → 重繪');
        assert.equal(uniforms[uniforms.length - 1][2], 4, 'DPR = 2×2');
    });
});

/** 取某函数体（按函数名切片，用于调用点源码契约断言） */
function functionBody(src, name) {
    const i = src.indexOf(`function ${name}(`);
    assert.ok(i >= 0, `${name} 未找到`);
    const j = src.indexOf('\n}', i);
    return src.slice(i, j);
}

/** 类方法体（blackboard.js 的 _wgpu_sync_view 等方法） */
function methodBody(src, signature) {
    const i = src.indexOf(signature);
    assert.ok(i >= 0, `${signature} 未找到`);
    const j = src.indexOf('\n    }', i);
    return src.slice(i, j);
}

/** options 对象字面量体（用于预览 stage 工厂） */
function createPreviewStageOptions(src) {
    const i = src.indexOf('create_preview_stage({');
    assert.ok(i >= 0, 'create_preview_stage 未找到');
    const j = src.indexOf('});', i);
    return src.slice(i, j);
}

describe('view 約定 — 三路徑調用點一致（源码契约）', () => {
    test('main.js：render_all / sync_view / 預覽 stage 工廠三處都帶 space: canvas', () => {
        const src = read('src/main.js');
        assert.ok(/space:\s*'canvas'/.test(functionBody(src, 'main_wgpu_render_all')),
            'main_wgpu_render_all 必須声明画布坐标系');
        assert.ok(/space:\s*'canvas'/.test(functionBody(src, 'main_wgpu_sync_view')),
            'main_wgpu_sync_view 必須声明画布坐标系');
        assert.ok(/space:\s*'canvas'/.test(createPreviewStageOptions(src)),
            '預覽 stage 工廠必須声明画布坐标系');
        // view 仍携带真实 canvasX/canvasY/scale（screen 空間可用 + 診斷）
        assert.ok(/canvasX:\s*state\.canvasX/.test(functionBody(src, 'main_wgpu_render_all')));
        assert.ok(/scale:\s*state\.scale/.test(functionBody(src, 'main_wgpu_sync_view')));
    });

    test('blackboard.js：_wgpu_render_all / _wgpu_sync_view 两处都帶 space: canvas', () => {
        const src = read('src/modules/blackboard/blackboard.js');
        const bodyR = methodBody(src, 'async _wgpu_render_all(bounds)');
        const bodyS = methodBody(src, '_wgpu_sync_view()');
        assert.ok(/space:\s*'canvas'/.test(bodyR), '黑板全量渲染必須声明画布坐标系');
        assert.ok(/space:\s*'canvas'/.test(bodyS), '黑板視圖同步必須声明画布坐标系');
        assert.ok(/canvasX:\s*this\.bb_state\.canvas_x/.test(bodyR)
            && /canvasX:\s*this\.bb_state\.canvas_x/.test(bodyS), '视图像形状保持');
    });

    test('wgpu-annotation-layer.js：預覽 stage 默認 screen、canvas 空間由選項開啟且正規化', () => {
        const src = read('src/modules/canvas/wgpu/wgpu-annotation-layer.js');
        assert.ok(/space\s*=\s*VIEW_SPACE_SCREEN/.test(src), '缺省保持 screen（低層契約）');
        assert.ok(/scale:\s*1\s*,/.test(src), 'canvas 空間下 scale 归一为 1');
        assert.ok(/offsetX:\s*x === 0 \? 0 : -x/.test(src), 'canvas 空間下 offset 归一为 -表面原點');
        assert.ok(/export const VIEW_SPACE_CANVAS/.test(src), '常量随模块导出');
    });
});

describe('view 約定 — 文檔約定（哪一層負責偏移）', () => {
    test('wgpu-integration.js 定義「視圖約定」並導出 VIEW_SPACE_* 常量', () => {
        const src = read('src/modules/canvas/wgpu/wgpu-integration.js');
        assert.ok(/视图约定/.test(src), '文件头必須有「视图约定」段');
        assert.ok(/叠加两次/.test(src), '必須说明「叠加两次」这一缺陷模式');
        assert.ok(/独家承担/.test(src), '必須说明 CSS transform 独家承担平移/缩放');
        assert.ok(/export const VIEW_SPACE_CANVAS = 'canvas';/.test(src));
        assert.ok(/export const VIEW_SPACE_SCREEN = 'screen';/.test(src));
    });

    test('预�festure stage 引用同一約定（不重复定义语义）', () => {
        const src = read('src/modules/canvas/wgpu/wgpu-annotation-layer.js');
        assert.ok(/同源同义/.test(src) && /wgpu-integration\.js/.test(src),
            '預覽 stage 必須引用接入层的权威约定');
    });
});

describe('view 約定 — 落定態 vs 動畫中態（平移序列）', () => {
    test('動畫中態：慣性平移的每一帧合成映射都精確等於 CSS transform 映射（零重繪、零錯位）', async () => {
        const state = { scale: 1, canvasX: 0, canvasY: 0 };
        const integration = makeIntegration(state);
        await integration.render_all([drawStroke()], {
            canvasX: 0, canvasY: 0, scale: 1, space: VIEW_SPACE_CANVAS,
        });
        const u = uniforms[uniforms.length - 1];
        const before = submitCount(fake);

        // 慣性/平滑動畫：每帧只改 canvasX/canvasY（真实代码里即 rAF 寫 wrapper transform）
        const frames = [0, -12, -37, -68, -104, -140, -168, -180];
        for (const x of frames) {
            state.canvasX = x;
            assert.equal(integration.sync_view({
                canvasX: x, canvasY: x / 2, scale: 1, space: VIEW_SPACE_CANVAS,
            }), true, `frame x=${x} 收尾應由 WebGPU 處理`);
            const view = { scale: 1, canvasX: x, canvasY: x / 2 };
            assertNear(composedScreen({ x: 133, y: 71 }, u, view),
                imageScreen({ x: 133, y: 71 }, view), 1e-9, `frame x=${x} 对齐`);
        }
        await flush();
        assert.equal(submitCount(fake), before, '整段平移動畫零重繪（表面由 CSS transform 跟手）');
    });

    test('落定態：動畫收尾後的缩放落定（DPR 提升）仍保持对齐', async () => {
        const state = { scale: 1, canvasX: -180, canvasY: -90 };
        const integration = makeIntegration(state);
        await integration.render_all([drawStroke()], {
            canvasX: -180, canvasY: -90, scale: 1, space: VIEW_SPACE_CANVAS,
        });

        // 縮放落定：DPR 變化 → 重繪；缩放本身由 CSS transform 承担 → 仍对齐
        state.scale = 2;
        assert.equal(integration.sync_view({
            canvasX: -180, canvasY: -90, scale: 2, space: VIEW_SPACE_CANVAS,
        }), true);
        await flush();
        const u = uniforms[uniforms.length - 1];
        const view = { scale: 2, canvasX: -180, canvasY: -90 };
        assertNear(composedScreen({ x: 133, y: 71 }, u, view),
            imageScreen({ x: 133, y: 71 }, view), 1e-9, '缩放落定後对齐');
        assert.equal(u[2], 4, 'DPR = 2×2（清晰度随缩放提升）');
        assert.equal(screenLineWidth(8, u, view), 16, '线宽 = lineWidth×scale（与 Canvas2D 一致）');
    });
});

/** 最简 draw 段（与 main.js 中 stroke 点结构同构） */
function seg(fromX = 20, fromY = 15, toX = 40, toY = 25) {
    return { type: 'draw', color: '#ff0000', lineWidth: 6, fromX, fromY, toX, toY };
}