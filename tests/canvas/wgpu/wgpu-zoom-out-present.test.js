/**
 * canvas/wgpu/wgpu-zoom-out-present.test.js — 高缩放 → 低缩放的瓦片呈现覆盖回归
 *
 * 缺陷：高缩放时 tile 的 presentRect / CSS 盒子被裁到当前视口交集，视口外的
 * tile 甚至尚未创建。缩小时 CSS transform 立即露出更大画布范围，但 GPU 侧仍
 * 等 300ms 收尾才把所有瓦片全量重建 → 新进入视口的笔画先空白一帧再突然出现。
 *
 * 修复契约：
 *  - 缩放进行中 sync_view(view, { deferDpr: true }) 立即补建新进入视口的瓦片，
 *    并把已有瓦片 presentRect 按 64px 量化放宽到新可见交集；只覆盖可见瓦片子集。
 *  - 缩放中途的降 DPR 缓冲：已有瓦片 DPR 相对当前目标过冲 ≥1.5x 时，一次只降到
 *    半程缓冲档（calc_zoom_buffer_dpr），视口外过冲瓦片直接释放；缓冲区间内零重建，
 *    新瓦片按目标 DPR 创建，绝不中途升级。
 *  - 缩放收尾 sync_view(view) 按最终 DPR 升级可见瓦片，重复调用去重。
 */
import { test, describe, beforeEach, afterEach } from 'node:test';
import assert from 'node:assert/strict';
import { installBrowserEnv, installNavigator } from '../../helpers/env.js';
import { createFakeAnnotationCanvas, createFakeGpu } from '../../helpers/fake-gpu.js';
import {
    VIEW_SPACE_CANVAS,
    calc_zoom_buffer_dpr,
    create_wgpu_integration,
} from '../../../src/modules/canvas/wgpu/wgpu-integration.js';

installBrowserEnv();

const flush = () => new Promise((resolve) => setTimeout(resolve, 10));
const submitCount = (fake) => fake.log.filter((e) => e[0] === 'submit').length;

const TW = 1000, TH = 750;
const HIGH_SCALE = 3, LOW_SCALE = 0.5;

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
let container = null;
let state = null;
let cfg = null;
let strokes = null;
let integ = null;

function visibleRect(scale) {
    return {
        x: Math.max(0, -state.canvasX / scale),
        y: Math.max(0, -state.canvasY / scale),
        width: cfg.screenW / scale,
        height: cfg.screenH / scale,
        padding: 0,
    };
}

function makeView(scale, explicitRect = true) {
    return {
        canvasX: state.canvasX,
        canvasY: state.canvasY,
        scale,
        visibleRect: explicitRect ? visibleRect(scale) : undefined,
        space: VIEW_SPACE_CANVAS,
    };
}

/** 瓦片 DOM 盒子（CSS 呈现矩形）是否完全覆盖给定画布矩形 */
function coversRect(rect) {
    const boxes = container.children.map((c) => ({
        x: parseFloat(c.style.left),
        y: parseFloat(c.style.top),
        w: parseFloat(c.style.width),
        h: parseFloat(c.style.height),
    }));
    const x1 = rect.x + rect.width, y1 = rect.y + rect.height;
    // 3×3 采样网格：每个采样点必须落在某个瓦片 CSS 盒子内
    for (let i = 0; i < 3; i++) {
        for (let j = 0; j < 3; j++) {
            const px = rect.x + (rect.width * i) / 2;
            const py = rect.y + (rect.height * j) / 2;
            const hit = boxes.some((b) => px >= b.x - 0.01 && px <= b.x + b.w + 0.01
                && py >= b.y - 0.01 && py <= b.y + b.h + 0.01);
            if (!hit) return false;
        }
    }
    return true;
}

beforeEach(() => {
    fake = createFakeGpu();
    installNavigator({ gpu: fake.gpu });
    container = makeContainer();
    globalThis.document = {
        createElement(tag) {
            const c = createFakeAnnotationCanvas('webgpu', fake.log);
            c.tag = tag;
            c.className = '';
            c.parentNode = null;
            c.style = c.style || {};
            return c;
        },
    };
    globalThis.window.DRAW_CONFIG = {
        annotationBackend: 'webgpu',
        canvasW: 4000,
        canvasH: 3000,
        tileCols: 4,
        tileRows: 4,
        screenW: 1000,
        screenH: 800,
        baseDpr: 1,
        dprMin: 1,
        dprMax: 4,
        wgpuDprMax: 4,
        dprStep: 0.25,
        penColor: '#111111',
        penWidth: 5,
        eraserSize: 20,
        penEffectMode: 'off',
    };
    cfg = globalThis.window.DRAW_CONFIG;
    state = { scale: HIGH_SCALE, canvasX: -100, canvasY: -100 };
    globalThis.window.state = state;
    strokes = [{
        type: 'draw',
        color: '#111111',
        lineWidth: 4,
        points: [
            { fromX: 100, fromY: 100, toX: 2500, toY: 2000 },
            { fromX: 2500, fromY: 2000, toX: 2800, toY: 2100 },
        ],
    }];
    integ = create_wgpu_integration({
        container,
        getConfig: () => globalThis.window.DRAW_CONFIG,
        getState: () => state,
        getStrokes: () => strokes,
    });
});

afterEach(() => {
    integ?.destroy?.();
    delete globalThis.window.DRAW_CONFIG;
    delete globalThis.window.state;
    delete globalThis.document;
    delete globalThis.navigator.gpu;
});

describe('高缩放 → 低缩放：瓦片呈现覆盖与即时补齐', () => {
    test('deferDpr 立即补建新进入视口的瓦片、放宽 presentRect，并把过冲 DPR 降到缓冲档', async () => {
        await integ.render_all(strokes, makeView(HIGH_SCALE));
        assert.equal(container.children.length, 1, '高缩放仅建可见瓦片');
        const first = container.children[0];
        const visHigh = visibleRect(HIGH_SCALE);
        const winW = parseFloat(first.style.width);
        const winH = parseFloat(first.style.height);
        assert.ok(winW >= visHigh.width && winH >= visHigh.height,
            '高缩放使用视口窗口表面：窗口覆盖当前可见交集');
        assert.ok(winW < TW && winH < TH,
            '窗口小于整块瓦片（不整块分配高 DPR 离屏表面）');
        const firstTex = fake.log.find((e) => e[0] === 'createTexture'
            && e[1] === 'wgpu-annotation-offscreen');
        assert.ok(firstTex && firstTex[2] < TW * HIGH_SCALE && firstTex[3] < TH * HIGH_SCALE,
            '离屏纹理按视口窗口分配，远小于整块瓦片 × DPR（3000×2250）');
        assert.ok(!coversRect(visibleRect(LOW_SCALE)), '缩小时新视口此前未被覆盖');

        state.scale = LOW_SCALE;
        assert.equal(integ.sync_view(makeView(LOW_SCALE), { deferDpr: true }), true);
        await integ.when_idle();

        assert.equal(container.children.length, 9, '仅补建新可见瓦片（非全部 16 块）');
        assert.equal(integ.stats.surface.dpr, 1.5,
            '过冲 3x/1x = 3 ≥1.5 触发缓冲降档：3 → 1.5（不直接落到目标 1x）');
        assert.ok(fake.log.some((e) => e[0] === 'createTexture'
            && e[1] === 'wgpu-annotation-offscreen' && e[2] === 1500 && e[3] === 1125),
            '旧瓦片按缓冲 DPR 1.5 重建离屏纹理（tile 1000×750 × 1.5）');
        for (const c of container.children) {
            assert.ok(parseFloat(c.style.width) <= TW, 'presentRect 不超过整块瓦片宽度');
            assert.ok(parseFloat(c.style.height) <= TH, 'presentRect 不超过整块瓦片高度');
        }
        assert.ok(coversRect(visibleRect(LOW_SCALE)), '新视口被 GPU 瓦片完全覆盖，无空白帧');
    });

    test('收尾 sync_view 只升级可见瓦片 DPR，视口外不建，重复调用去重', async () => {
        await integ.render_all(strokes, makeView(HIGH_SCALE));
        state.scale = LOW_SCALE;
        integ.sync_view(makeView(LOW_SCALE), { deferDpr: true });
        await integ.when_idle();
        const first = container.children[0];
        assert.equal(integ.stats.surface.dpr, 1.5, '缩放中先降到缓冲 DPR=1.5');

        integ.sync_view(makeView(LOW_SCALE));
        await integ.when_idle();
        assert.equal(container.children.length, 9, '收尾只处理可见瓦片');
        assert.equal(integ.stats.surface.dpr, 1, '收尾升级到最终 DPR=1');
        assert.equal(first.width, 800, '收尾按最终 DPR=1 与视口交集重建交换链');
        assert.equal(first.height, 550);

        const submits = submitCount(fake);
        assert.equal(integ.sync_view(makeView(LOW_SCALE)), true);
        await integ.when_idle();
        assert.equal(submitCount(fake), submits, '视图未变化时零重绘');
    });

    test('calc_zoom_buffer_dpr：过冲不足 1.5x 不降档，达标先降半程缓冲，绝不中途升级', () => {
        const cfg = { dprStep: 0.25, dprMin: 1 };
        assert.equal(calc_zoom_buffer_dpr(3, 4, cfg), 4, '4x 对 3x 过冲 1.33x，缓冲内不重建');
        assert.equal(calc_zoom_buffer_dpr(2.5, 4, cfg), 2.5, '过冲 1.6x 触发降档');
        assert.equal(calc_zoom_buffer_dpr(1, 4, cfg), 2, '一次只降到半程缓冲档 2x，不直接落到 1x');
        assert.equal(calc_zoom_buffer_dpr(1, 2, cfg), 1, '缓冲档 2x 继续过冲后落到目标 1x');
        assert.equal(calc_zoom_buffer_dpr(4, 1, cfg), 1, '目标高于已存 DPR 时中途永不升级');
        assert.equal(calc_zoom_buffer_dpr(1, 1, cfg), 1);
        assert.equal(calc_zoom_buffer_dpr(1, 3, { baseDpr: 1, dprMin: 1, dprStep: 0.25 }), 1.5);
    });

    test('缩放中途阶梯降 DPR：4x → 2.5x → 1.5x → 1x，缓冲区间内零纹理重建', async () => {
        state.scale = 4; state.canvasX = 0; state.canvasY = 0;
        await integ.render_all(strokes, makeView(4));
        assert.equal(integ.stats.surface.dpr, 4);
        const offscreenCount = () => fake.log.filter((e) => e[0] === 'createTexture'
            && e[1] === 'wgpu-annotation-offscreen').length;

        // 4x → 3x：过冲 1.33x < 1.5，缓冲区间内不降档、不重建纹理
        let before = offscreenCount();
        state.scale = 3; state.canvasX = -300; state.canvasY = -250;
        integ.sync_view(makeView(3), { deferDpr: true });
        await integ.when_idle();
        assert.equal(integ.stats.surface.dpr, 4, '3x 目标下仍保留 4x（缓冲区间）');
        assert.equal(offscreenCount(), before, '缓冲区间内零纹理重建');

        // 3x → 2.5x：过冲 1.6x 触发，4x → 2.5x
        state.scale = 2.5; state.canvasX = -250; state.canvasY = -200;
        integ.sync_view(makeView(2.5), { deferDpr: true });
        await integ.when_idle();
        assert.equal(integ.stats.surface.dpr, 2.5, '首个降档落到目标 2.5x');
        assert.ok(fake.log.some((e) => e[0] === 'createTexture'
            && e[1] === 'wgpu-annotation-offscreen'
            && e[2] <= 2500 && e[3] <= 1875 && (e[2] < 2500 || e[3] < 1875)),
            '降档后离屏纹理按视口窗口重新分配（小于整块瓦片 2500×1875）');

        // 2.5x → 1.5x
        state.scale = 1.5; state.canvasX = -150; state.canvasY = -120;
        integ.sync_view(makeView(1.5), { deferDpr: true });
        await integ.when_idle();
        assert.equal(integ.stats.surface.dpr, 1.5);
        assert.ok(fake.log.some((e) => e[0] === 'createTexture'
            && e[1] === 'wgpu-annotation-offscreen' && e[2] === 1500 && e[3] === 1125));

        // 1.5x → 0.5x（目标 DPR=1）：降档到 1x
        state.scale = 0.5; state.canvasX = -50; state.canvasY = -40;
        integ.sync_view(makeView(0.5), { deferDpr: true });
        await integ.when_idle();
        assert.equal(integ.stats.surface.dpr, 1, '最终缓冲档 1.5 → 1');
        assert.equal(container.children.length, 9);

        // 收尾保持 1x，不回升
        integ.sync_view(makeView(0.5));
        await integ.when_idle();
        assert.equal(integ.stats.surface.dpr, 1);
    });

    test('缩放中途释放视口外、DPR 过冲 ≥1.5x 的离屏瓦片', async () => {
        state.scale = 4; state.canvasX = 0; state.canvasY = 0;
        await integ.render_all(strokes, makeView(4));
        assert.equal(container.children.length, 1);
        const offscreen = container.children[0];
        assert.equal(offscreen.tileKey, '0_0');

        // 高缩放平移到 1_0：0_0 成为离屏 dpr=4 缓存
        state.canvasX = -4000;
        await integ.render_all(strokes, makeView(4));
        assert.equal(container.children.length, 2);

        // 缩放到 1x，视口落 1_0/1_1/2_0/2_1，0_0 仍在视口外
        state.scale = 1; state.canvasX = -1200; state.canvasY = -100;
        const destroysBefore = fake.log.filter((e) => e[0] === 'destroyTexture').length;
        integ.sync_view(makeView(1), { deferDpr: true });
        await integ.when_idle();
        assert.ok(!container.children.includes(offscreen), '视口外 4x 瓦片在缩放中途即被释放');
        assert.ok(fake.log.filter((e) => e[0] === 'destroyTexture').length > destroysBefore,
            '离屏过冲瓦片的离屏纹理已销毁');
        assert.equal(integ.stats.surface.dpr, 2, '可见的 4x 瓦片降到半程缓冲档 2x');
        assert.ok(coversRect(visibleRect(1)), '新视口仍被可见瓦片完全覆盖');
    });

    test('无显式 visibleRect 时从 state/config 推导可见瓦片，不退化成全瓦片重建', async () => {
        await integ.render_all(strokes, makeView(HIGH_SCALE));
        state.scale = LOW_SCALE;
        integ.sync_view(makeView(LOW_SCALE, false));
        await integ.when_idle();
        assert.equal(container.children.length, 9, '按推导视口补齐，而非全部 16 块');
        assert.ok(coversRect(visibleRect(LOW_SCALE)));
    });
});
