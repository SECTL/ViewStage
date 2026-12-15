/**
 * 对照窗格测试 —— 每窗格独立调度器/预览 stage/输入手势/回退表面 + 销毁幂等
 */
import { test, describe } from 'node:test';
import assert from 'node:assert/strict';
import { create_compare_pane } from '../../src/modules/compare/compare-pane.js';
import {
    createCompareFixture,
    makeStroke,
    makeCanvasElement,
} from './helpers.js';

/** 造一个可直接驱动的窗格（fixture 的假件 + 左侧 id） */
function makePane(fixture, overrides = {}) {
    return create_compare_pane(Object.assign({
        id: 'left',
        element: fixture.domElements.comparePaneLeft,
        wrapper: fixture.domElements.comparePaneLeftWrapper,
        image: fixture.domElements.comparePaneLeftImage,
        hint: fixture.domElements.comparePaneLeftHint,
        getConfig: fixture.options.getConfig,
        getDrawMode: fixture.options.getDrawMode,
        schedulerFactory: fixture.scheduler.factory,
        previewStageFactory: fixture.preview.factory,
        inputSourceFactory: fixture.inputs.factory,
        rasterizeStrokes: fixture.rasterizer.rasterize,
        fallbackCanvasFactory: () => makeCanvasElement(),
        onActivateRequest: () => {},
    }, overrides));
}

describe('窗格创建与调度器隔离', () => {
    test('两个窗格各自创建一个调度器实例（工厂计数为 2）', async () => {
        const fixture = createCompareFixture();
        const left = makePane(fixture);
        const right = makePane(fixture, {
            id: 'right',
            element: fixture.domElements.comparePaneRight,
            wrapper: fixture.domElements.comparePaneRightWrapper,
            image: fixture.domElements.comparePaneRightImage,
            hint: fixture.domElements.comparePaneRightHint,
        });
        const l = await left.get_scheduler();
        const r = await right.get_scheduler();
        assert.equal(fixture.scheduler.instances.length, 2);
        assert.notEqual(l, r, '调度器实例互不相同');
        // 各调度器的注入指向各自窗格
        assert.equal(fixture.scheduler.instances[0].opts.getStrokes(), left.history.strokes);
        assert.equal(fixture.scheduler.instances[1].opts.getStrokes(), right.history.strokes);
        assert.equal(fixture.scheduler.instances[0].opts.getState(), left.view);
        assert.equal(fixture.scheduler.instances[1].opts.getState(), right.view);
    });

    test('调度器惰性创建：未触碰 GPU 路径前不建实例', async () => {
        const fixture = createCompareFixture();
        const pane = makePane(fixture);
        assert.equal(fixture.scheduler.instances.length, 0);
        await pane.get_scheduler();
        await pane.get_scheduler(); // 复用
        assert.equal(fixture.scheduler.instances.length, 1);
    });

    test('Canvas2D 钩子栅格化到本窗格自带 2D 画布（旧算法复用）', async () => {
        const fixture = createCompareFixture();
        const pane = makePane(fixture);
        await pane.get_scheduler();
        const hooks = fixture.scheduler.instances[0].opts.hooks;
        const stroke = makeStroke();
        // 空历史：只清空本窗格表面，不调用栅格化器
        await hooks.renderAllStrokes();
        assert.equal(fixture.rasterizer.calls.length, 0);
        pane.add_stroke(stroke);
        // 非空历史：窗格笔迹经注入的 rasterizer（真实实现即 renderStrokesToContext）
        await hooks.renderAllStrokes();
        assert.equal(fixture.rasterizer.calls.length, 1);
        assert.equal(fixture.rasterizer.calls[0].strokes.length, 1);
        assert.equal(fixture.rasterizer.calls[0].strokes[0], stroke);
        // 回退表面挂在本窗格 wrapper 内（窗格自带 2D 画布）
        assert.equal(fixture.domElements.comparePaneLeftWrapper.children.length, 1);
        assert.equal(fixture.domElements.comparePaneLeftWrapper.children[0].tag, 'canvas');
    });
});

describe('窗格笔迹与撤销隔离', () => {
    test('add_stroke 只进本窗格历史', () => {
        const fixture = createCompareFixture();
        const left = makePane(fixture);
        const right = makePane(fixture, { id: 'right' });
        left.add_stroke(makeStroke({ color: '#111111' }));
        assert.equal(left.stroke_count, 1);
        assert.equal(right.stroke_count, 0);
    });

    test('撤銷/重做只动本窗格栈', () => {
        const fixture = createCompareFixture();
        const left = makePane(fixture);
        const right = makePane(fixture, { id: 'right' });
        left.add_stroke(makeStroke());
        right.add_stroke(makeStroke({ color: '#222222' }));
        left.undo();
        assert.equal(left.stroke_count, 0);
        assert.equal(right.stroke_count, 1);
        left.redo();
        assert.equal(left.stroke_count, 1);
        assert.equal(right.stroke_count, 1);
    });

    test('render_strokes 以本窗格视图（space=canvas）调自身调度器', async () => {
        const fixture = createCompareFixture();
        const pane = makePane(fixture);
        pane.view.scale = 1.5;
        pane.view.canvasX = 30;
        pane.view.canvasY = -20;
        await pane.render_strokes();
        const call = fixture.scheduler.instances[0].renderCalls[0];
        assert.equal(call.view.scale, 1.5);
        assert.equal(call.view.canvasX, 30);
        assert.equal(call.view.canvasY, -20);
        assert.equal(call.view.space, 'canvas');
    });

    test('export_image 委托本窗格调度器', async () => {
        const fixture = createCompareFixture();
        const pane = makePane(fixture);
        const url = await pane.export_image({ strokes: [makeStroke()], width: 100, height: 60 });
        assert.equal(url, 'data:image/png;base64,FAKESCHED');
        assert.equal(fixture.scheduler.instances[0].exportCalls.length, 1);
    });

    test('mark_saved / needs_save 语义', () => {
        const fixture = createCompareFixture();
        const pane = makePane(fixture);
        assert.equal(pane.needs_save, false);
        pane.add_stroke(makeStroke());
        assert.equal(pane.needs_save, true, '新笔迹未保存');
        pane.mark_saved();
        assert.equal(pane.needs_save, false);
        pane.add_stroke(makeStroke());
        assert.equal(pane.needs_save, true, '保存后又画则重新置位');
    });

    test('clear_strokes 清空本窗格并触发渲染', async () => {
        const fixture = createCompareFixture();
        const pane = makePane(fixture);
        pane.add_stroke(makeStroke());
        pane.clear_strokes();
        assert.equal(pane.stroke_count, 0);
        await new Promise((r) => setTimeout(r, 0));
        assert.ok(fixture.scheduler.instances.length >= 1);
    });
});

describe('窗格输入手势（每窗格独立实例）', () => {
    test('attach_input 对本窗格 wrapper 挂 InputSource 并监听三类事件', () => {
        const fixture = createCompareFixture();
        const pane = makePane(fixture);
        pane.attach_input();
        assert.equal(fixture.inputs.instances.length, 1);
        assert.equal(fixture.inputs.instances[0].element, fixture.domElements.comparePaneLeftWrapper);
        assert.equal(fixture.inputs.instances[0].attached, true);
        assert.deepEqual(fixture.inputs.instances[0].handler_types.sort(), ['inputDown', 'inputMove', 'inputUp']);
    });

    test('落笔即请求成为活动窗格，并开始一笔', async () => {
        const fixture = createCompareFixture();
        let activated = 0;
        const pane = makePane(fixture, { onActivateRequest: () => { activated += 1; } });
        pane.attach_input();
        const input = fixture.inputs.instances[0];
        input.emit('inputDown', { id: 1, position: { x: 100, y: 100 } });
        assert.equal(activated, 1, '落笔切换到本窗格（活动窗格路由）');
        await new Promise((r) => setTimeout(r, 0));
        assert.equal(fixture.preview.instances.length, 1, '本窗格自建预览 stage');
        assert.equal(fixture.preview.instances[0].beginCalls.length, 1);
        input.emit('inputMove', { id: 1, position: { x: 130, y: 110 } });
        input.emit('inputUp', { id: 1, position: { x: 150, y: 120 } });
        assert.equal(pane.stroke_count, 1, '一笔落入本窗格历史');
        assert.equal(fixture.preview.instances[0].endCalls, 1, '预览表面收尾');
    });

    test('移动模式（move）不落笔，仅不进入绘制', () => {
        const fixture = createCompareFixture({ getDrawMode: () => 'move' });
        const pane = makePane(fixture);
        pane.attach_input();
        const input = fixture.inputs.instances[0];
        input.emit('inputDown', { id: 1, position: { x: 10, y: 10 } });
        input.emit('inputUp', { id: 1, position: { x: 20, y: 20 } });
        assert.equal(pane.stroke_count, 0);
    });

    test('非起始指针的移动不混入当前笔', async () => {
        const fixture = createCompareFixture();
        const pane = makePane(fixture);
        pane.attach_input();
        const input = fixture.inputs.instances[0];
        input.emit('inputDown', { id: 1, position: { x: 100, y: 100 } });
        input.emit('inputMove', { id: 2, position: { x: 200, y: 200 } });
        input.emit('inputUp', { id: 1, position: { x: 150, y: 150 } });
        assert.equal(pane.stroke_count, 1);
        const stroke = pane.history.strokes[0];
        assert.ok(stroke.points.length < 3, '第二指针坐标未混入');
    });

    test('落笔点坐标按 wrapper 矩形与 scale 换算为画布坐标', async () => {
        const fixture = createCompareFixture();
        const wrapper = fixture.domElements.comparePaneLeftWrapper;
        wrapper._rect = { left: 40, top: 60, width: 800, height: 600 };
        const pane = makePane(fixture);
        pane.view.scale = 2;
        pane.attach_input();
        const input = fixture.inputs.instances[0];
        input.emit('inputDown', { id: 1, position: { x: 140, y: 260 } });
        input.emit('inputUp', { id: 1, position: { x: 140, y: 260 } });
        const pts = pane.history.strokes[0].points;
        // (140-40)/2 = 50, (260-60)/2 = 100
        assert.equal(pts[0].fromX, 50);
        assert.equal(pts[0].fromY, 100);
    });

    test('detach_input 卸载监听并 detach 输入源', () => {
        const fixture = createCompareFixture();
        const pane = makePane(fixture);
        pane.attach_input();
        const input = fixture.inputs.instances[0];
        pane.detach_input();
        assert.equal(input.detached, true);
        assert.equal(pane.input, null);
    });
});

describe('窗格图片层与销毁', () => {
    test('load_image 设置 src 并 contain 居中佈局', () => {
        const fixture = createCompareFixture();
        const pane = makePane(fixture);
        pane.load_image('blob:left');
        assert.equal(fixture.domElements.comparePaneLeftImage.src, 'blob:left');
        // naturalWidth 为 0 时跳过佈局（加载完成后由 onload 佈局）
        assert.equal(pane.has_image, true);
    });

    test('image_rect 读取自身摆放入拍照合成', () => {
        const fixture = createCompareFixture();
        const pane = makePane(fixture);
        const img = fixture.domElements.comparePaneLeftImage;
        img.style.left = '10px';
        img.style.top = '20px';
        img.style.width = '100px';
        img.style.height = '50px';
        assert.deepEqual(pane.image_rect(), { left: 10, top: 20, width: 100, height: 50 });
    });

    test('destroy 销毁调度器/预览/输入并清空历史，幂等', async () => {
        const fixture = createCompareFixture();
        const pane = makePane(fixture);
        const scheduler = await pane.get_scheduler();
        pane.attach_input();
        const input = fixture.inputs.instances[0];
        pane.add_stroke(makeStroke());
        pane.destroy();
        pane.destroy(); // 幂等
        assert.equal(scheduler.destroyed, true);
        assert.equal(input.detached, true);
        assert.equal(pane.stroke_count, 0);
        assert.equal(pane.destroyed, true);
        // 销毁后渲染为空路径
        assert.equal(await pane.render_strokes(), false);
        assert.equal(await pane.export_image({}), null);
        assert.equal(pane.add_stroke(makeStroke()), null);
    });

    test('set_active 切换活动高亮类', () => {
        const fixture = createCompareFixture();
        const pane = makePane(fixture);
        const el = fixture.domElements.comparePaneLeft;
        pane.set_active(true);
        assert.equal(el.classList.contains('compare-pane-active'), true);
        assert.equal(pane.active, true);
        pane.set_active(false);
        assert.equal(el.classList.contains('compare-pane-active'), false);
    });
});