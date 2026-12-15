/**
 * 对照拍照合成测试 —— 活动窗格单独保存（draw 段调度器导出 / erase 段旧算法回退）
 */
import { test, describe } from 'node:test';
import assert from 'node:assert/strict';
import { compose_pane_photo, split_photo_runs } from '../../src/modules/compare/compare-photo.js';
import { createCompareFixture, makeStroke, makeCanvasElement, makeElement } from './helpers.js';

describe('拍照分段', () => {
    test('draw/erase 连续段分组（与主路 main_split_export_runs 同语义）', () => {
        const runs = split_photo_runs([
            makeStroke({ type: 'draw' }),
            makeStroke({ type: 'draw' }),
            makeStroke({ type: 'erase' }),
            makeStroke({ type: 'draw' }),
        ]);
        assert.equal(runs.length, 3);
        assert.deepEqual(runs.map((r) => r.kind), ['draw', 'erase', 'draw']);
        assert.equal(runs[0].strokes.length, 2);
        assert.equal(runs[2].strokes.length, 1);
    });

    test('空点笔迹被跳过', () => {
        assert.deepEqual(split_photo_runs([{ type: 'draw', points: [] }, null]), []);
    });
});

describe('单窗格合成', () => {
    function makeFakePane(strokes, { withImage = true, exportResult = 'data:image/png;base64,FAKESCHED' } = {}) {
        return {
            destroyed: false,
            view: { canvasW: 1000, canvasH: 600 },
            image: withImage ? Object.assign(makeElement('img'), { src: 'blob:img', naturalWidth: 500, naturalHeight: 250 }) : makeElement('img'),
            image_rect: () => ({ left: 250, top: 175, width: 500, height: 250 }),
            history: { strokes },
            export_image: async () => exportResult,
        };
    }

    test('背景 + 图片 + draw 段走调度器导出 → data URL', async () => {
        const fixture = createCompareFixture();
        const strokes = [makeStroke()];
        const pane = makeFakePane(strokes);
        const url = await compose_pane_photo(pane, {
            fetchOffscreen: fixture.offscreen.fetch,
            releaseOffscreen: fixture.offscreen.release,
            loadImage: async (u) => ({ src: u }),
            rasterizeStrokes: fixture.rasterizer.rasterize,
        });
        assert.equal(url, 'data:image/png;base64,PHOTO');
        const ctx = fixture.offscreen.created[0].entry.ctx;
        const names = ctx._draws.map((d) => d[0]);
        assert.ok(names.includes('fillRect'), '背景填充');
        assert.ok(names.includes('drawImage'), '窗格图片绘制');
        // draw 段经调度器导出（不在 rasterizer 调用里）
        assert.equal(fixture.rasterizer.calls.length, 0);
        assert.equal(fixture.offscreen.released.length, 1, '离屏画布归还');
    });

    test('erase 段走栅格化旧算法（destination-out 由 stroke-renderer 承担）', async () => {
        const fixture = createCompareFixture();
        const pane = makeFakePane([makeStroke({ type: 'erase' })]);
        await compose_pane_photo(pane, {
            fetchOffscreen: fixture.offscreen.fetch,
            loadImage: async (u) => ({ src: u }),
            rasterizeStrokes: fixture.rasterizer.rasterize,
        });
        assert.equal(fixture.rasterizer.calls.length, 1);
        assert.equal(fixture.rasterizer.calls[0].strokes[0].type, 'erase');
    });

    test('调度器导出失败回退栅格化（旧算法兜底）', async () => {
        const fixture = createCompareFixture();
        const pane = makeFakePane([makeStroke()], { exportResult: null });
        const url = await compose_pane_photo(pane, {
            fetchOffscreen: fixture.offscreen.fetch,
            loadImage: async (u) => ({ src: u }),
            rasterizeStrokes: fixture.rasterizer.rasterize,
        });
        assert.equal(url, 'data:image/png;base64,PHOTO');
        assert.equal(fixture.rasterizer.calls.length, 1, '导出为 null 时回退');
    });

    test('无图片窗格仅合成笔迹（drawImage 只来自笔迹层）', async () => {
        const fixture = createCompareFixture();
        const pane = makeFakePane([makeStroke()], { withImage: false });
        await compose_pane_photo(pane, {
            fetchOffscreen: fixture.offscreen.fetch,
            loadImage: async (u) => ({ src: u }),
            rasterizeStrokes: fixture.rasterizer.rasterize,
        });
        const names = fixture.offscreen.created[0].entry.ctx._draws.map((d) => d[0]);
        assert.ok(names.includes('fillRect'));
        // 唯一一次 drawImage 是调度器导出的笔迹层（图片层缺席）
        assert.equal(names.filter((n) => n === 'drawImage').length, 1);
    });

    test('离屏工厂缺失返回 null（不抛错）', async () => {
        const pane = makeFakePane([makeStroke()]);
        assert.equal(await compose_pane_photo(pane, {}), null);
    });

    test('已销毁窗格返回 null', async () => {
        const fixture = createCompareFixture();
        const pane = makeFakePane([makeStroke()]);
        pane.destroyed = true;
        assert.equal(await compose_pane_photo(pane, { fetchOffscreen: fixture.offscreen.fetch }), null);
    });

    test('离屏尺寸取自窗格视图（canvasW×canvasH）', async () => {
        const fixture = createCompareFixture();
        const pane = makeFakePane([]);
        await compose_pane_photo(pane, {
            fetchOffscreen: fixture.offscreen.fetch,
            loadImage: async (u) => ({ src: u }),
            rasterizeStrokes: fixture.rasterizer.rasterize,
        });
        assert.equal(fixture.offscreen.created[0].w, 1000);
        assert.equal(fixture.offscreen.created[0].h, 600);
        assert.equal(fixture.offscreen.created[0].entry.canvas.width, 1000);
    });

    test('makeCanvasElement 替身自身可用（回退表面断言基线）', () => {
        const canvas = makeCanvasElement();
        assert.equal(canvas.tag, 'canvas');
        assert.ok(canvas.getContext('2d'));
        assert.equal(canvas.getContext('webgpu'), null);
    });
});