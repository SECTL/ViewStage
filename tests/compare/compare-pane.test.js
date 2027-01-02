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

/** 浮点近似断言（fit 变换数值） */
function approx(actual, expected, eps = 1e-9) {
    assert.ok(Math.abs(actual - expected) <= eps, `期望 ${expected}，实际 ${actual}`);
}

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

/** 默认 root + 左右窗格矩形（1600 宽根，左右各 800） */
const DEFAULT_ROOT = { left: 0, top: 0, width: 1600, height: 600 };
const DEFAULT_LEFT = { left: 0, top: 0, width: 800, height: 600 };
const DEFAULT_RIGHT = { left: 800, top: 0, width: 800, height: 600 };

/** 造一对带 root 的窗格（左右元素/wrapper 各自独立） */
function makePanePair(fixture, opts = {}) {
    fixture.domElements.compareView._rect = Object.assign({}, opts.root || DEFAULT_ROOT);
    fixture.domElements.comparePaneLeft._rect = Object.assign({}, opts.left || DEFAULT_LEFT);
    fixture.domElements.comparePaneRight._rect = Object.assign({}, opts.right || DEFAULT_RIGHT);
    fixture.domElements.comparePaneLeftWrapper._rect = Object.assign({}, opts.wrapperLeft || DEFAULT_LEFT);
    fixture.domElements.comparePaneRightWrapper._rect = Object.assign({}, opts.wrapperRight || DEFAULT_RIGHT);
    const left = makePane(fixture, Object.assign({
        id: 'left',
        root: fixture.domElements.compareView,
    }, opts.leftOverrides || {}));
    const right = makePane(fixture, Object.assign({
        id: 'right',
        root: fixture.domElements.compareView,
        element: fixture.domElements.comparePaneRight,
        wrapper: fixture.domElements.comparePaneRightWrapper,
        image: fixture.domElements.comparePaneRightImage,
        hint: fixture.domElements.comparePaneRightHint,
    }, opts.rightOverrides || {}));
    return { left, right };
}

/** 解析 wrapper 本地 transform 字符串中的 translate/scale（测试断言用） */
function parseTransform(str) {
    const m = /^translate3d\((-?[\d.]+)px, (-?[\d.]+)px, 0\) scale\((-?[\d.]+)\)$/.exec(str || '');
    if (!m) return null;
    return { x: Number(m[1]), y: Number(m[2]), scale: Number(m[3]) };
}

/** 轮子事件替身（记录 preventDefault / stopPropagation 调用次数） */
function makeWheelEv(overrides = {}) {
    const ev = {
        deltaY: -100,
        clientX: 0,
        clientY: 0,
        prevented: 0,
        stopped: 0,
        preventDefault() { ev.prevented += 1; },
        stopPropagation() { ev.stopped += 1; },
    };
    return Object.assign(ev, overrides);
}

/** 记录型 pinch 源工厂（V2 标记可按需附加） */
function createPinchRecorder(extra = {}) {
    const sources = [];
    const factory = () => {
        const src = Object.assign({
            onPinchStarted: null,
            onPinchDelta: null,
            onPinchCompleted: null,
        }, extra);
        sources.push(src);
        return src;
    };
    return { sources, factory };
}

/** 记录型 drag 源工厂（返回可编程 onDrag* 回调） */
function createDragRecorder() {
    const sources = [];
    const factory = () => {
        const src = {};
        sources.push(src);
        return src;
    };
    return { sources, factory };
}

/**
 * 追踪型画布：记录 width/height 重写次数（赋值即清空位图 → 全量重栅格化，
 * 回退表面「仅跨量化步才重写位图」断言用）。
 */
function makeTrackedCanvas() {
    const canvas = makeCanvasElement();
    let w = 0;
    let h = 0;
    const stats = { wWrites: 0, hWrites: 0 };
    Object.defineProperty(canvas, 'width', {
        get: () => w,
        set: (v) => { stats.wWrites += 1; w = v; },
        configurable: true,
    });
    Object.defineProperty(canvas, 'height', {
        get: () => h,
        set: (v) => { stats.hWrites += 1; h = v; },
        configurable: true,
    });
    return { canvas, stats };
}

/** 等待越过滚轮 settle 防抖窗口（compare-pane ZOOM_SETTLE_DEBOUNCE_MS = 150ms） */
function waitForZoomSettle() {
    return new Promise((r) => setTimeout(r, 220));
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
    test('attach_input 对本窗格根元素挂 InputSource 并监听三类事件', () => {
        const fixture = createCompareFixture();
        const pane = makePane(fixture);
        pane.attach_input();
        assert.equal(fixture.inputs.instances.length, 1);
        assert.equal(fixture.inputs.instances[0].element, fixture.domElements.comparePaneLeft,
            'InputSource 绑定窗格根元素（letterbox 空白区也可接收输入）');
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
        await new Promise((r) => setTimeout(r, 0));
        assert.equal(pane.stroke_count, 1, '一笔落入本窗格历史');
        assert.equal(fixture.preview.instances[0].endCalls, 1, '预览表面收尾');
    });

    test('同帧多次移动合并为一次 preview submit_segments', async () => {
        const queued = [];
        globalThis.requestAnimationFrame = (cb) => { queued.push(cb); return queued.length; };
        try {
            const fixture = createCompareFixture();
            const pane = makePane(fixture);
            pane.attach_input();
            const input = fixture.inputs.instances[0];
            input.emit('inputDown', { id: 1, position: { x: 100, y: 100 } });
            await new Promise((r) => setTimeout(r, 0));
            const queuedBeforeMoves = queued.length;
            input.emit('inputMove', { id: 1, position: { x: 130, y: 110 } });
            input.emit('inputMove', { id: 1, position: { x: 160, y: 140 } });
            input.emit('inputMove', { id: 1, position: { x: 190, y: 170 } });
            assert.equal(queued.length, queuedBeforeMoves + 1, '同帧只增加一次预览提交');
            for (let i = 0; i < queuedBeforeMoves; i++) queued.shift()();
            queued.shift()();
            await new Promise((r) => setTimeout(r, 0));
            const stage = fixture.preview.instances[0];
            assert.equal(stage.submitCalls.length, 1);
            assert.equal(stage.submitCalls[0].length, 3);
            input.emit('inputUp', { id: 1, position: { x: 200, y: 180 } });
            await new Promise((r) => setTimeout(r, 0));
            assert.equal(stage.endCalls, 1, '收笔时结束预览表面');
        } finally {
            delete globalThis.requestAnimationFrame;
        }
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

    test('1x 居中后整个窗格均可落笔（四角/边缘不拒绝）；wrapper 映射到画布外才被安全网忽略；move 模式拖拽仍可用', () => {
        const drag = createDragRecorder();
        // 默认窗格 800×600、画布 1000×600：scale = 1（主路径同款 1x 居中）
        // canvasX = (800 - 1000)/2 = -100，canvasY = 0 → 窗格内任意点映射到画布 [100,900]×[0,600]
        const fixture = createCompareFixture();
        const pane = makePane(fixture, { createDragSource: drag.factory });
        pane.load_image('blob:left');   // scale 1, canvasX -100, canvasY 0
        approx(pane.view.scale, 1);
        approx(pane.view.canvasX, -100);
        approx(pane.view.canvasY, 0);
        const wrapper = fixture.domElements.comparePaneLeftWrapper;
        // 真实 DOM wrapper rect 已含 transform：left = pane.left + localX = 0 + (-100)
        wrapper._rect = { left: -100, top: 0, width: 1000, height: 600 };
        pane.attach_input();
        const input = fixture.inputs.instances[0];
        const corners = [
            { cx: 0, cy: 0, ex: 100, ey: 0 },
            { cx: 799, cy: 0, ex: 899, ey: 0 },
            { cx: 0, cy: 599, ex: 100, ey: 599 },
            { cx: 799, cy: 599, ex: 899, ey: 599 },
            { cx: 400, cy: 10, ex: 500, ey: 10 },
        ];
        corners.forEach((c, i) => {
            input.emit('inputDown', { id: i + 1, position: { x: c.cx, y: c.cy } });
            input.emit('inputUp', { id: i + 1, position: { x: c.cx, y: c.cy } });
            approx(pane.history.strokes[i].points[0].fromX, c.ex, 1e-9, `点 ${i} 画布 x`);
            approx(pane.history.strokes[i].points[0].fromY, c.ey, 1e-9, `点 ${i} 画布 y`);
        });
        assert.equal(pane.stroke_count, corners.length, '窗格四角与边缘全部可批注（无不可落笔空白）');
        assert.equal(pane.needs_save, true, '正常笔迹产生未保存标记');
        // 安全网：若 wrapper 映射使落点落在逻辑画布之外（异常/过渡态），仍忽略且不污染状态
        const beforeCount = pane.stroke_count;
        wrapper._rect = { left: 500, top: 500, width: 1000, height: 600 };
        input.emit('inputDown', { id: 99, position: { x: 0, y: 0 } });
        input.emit('inputMove', { id: 99, position: { x: 10, y: 10 } });
        input.emit('inputUp', { id: 99, position: { x: 20, y: 20 } });
        assert.equal(pane.stroke_count, beforeCount, '映射到画布外（负坐标）的落笔被忽略');

        // 移动模式：拖拽平移仍可用（clamp 保持画布覆盖窗格）
        const moveFixture = createCompareFixture({ getDrawMode: () => 'move' });
        const moveDrag = createDragRecorder();
        const movePane = makePane(moveFixture, { createDragSource: moveDrag.factory });
        moveFixture.domElements.compareView._rect = DEFAULT_ROOT;
        moveFixture.domElements.comparePaneLeft._rect = DEFAULT_LEFT;
        movePane.load_image('blob:left');
        movePane.attach_input();
        const mInput = moveFixture.inputs.instances[0];
        const ds = moveDrag.sources[0];
        // 窗格边缘空白位置 pointerdown 不启动笔画，但 drag 回调独立工作
        mInput.emit('inputDown', { id: 1, position: { x: 100, y: 10 } });
        ds.onDragStarted();
        ds.onDragDelta({ position: { x: 100, y: 10 } });
        ds.onDragDelta({ position: { x: 120, y: 20 } });
        // 起点 canvasX=-100，右移 20 → -80；纵向 canvas 恰好与窗格同高被 clamp 在 0
        approx(movePane.view.canvasX, -80, 1e-9, '拖拽横向平移生效');
        approx(movePane.view.canvasY, 0, 1e-9, '纵向夹紧不露出空白');
        ds.onDragCompleted();
    });

    test('落笔后 wheel 改变视图：后续 move 按当前 wrapper rect/scale 实时换算', () => {
        const fixture = createCompareFixture();
        const pane = makePane(fixture, { root: fixture.domElements.compareView });
        fixture.domElements.compareView._rect = DEFAULT_ROOT;
        fixture.domElements.comparePaneLeft._rect = DEFAULT_LEFT;
        const wrapper = fixture.domElements.comparePaneLeftWrapper;
        wrapper._rect = { left: 0, top: 0, width: 1000, height: 600 };
        pane.load_image('blob:left');
        pane.view.scale = 1;
        pane.view.canvasX = 0;
        pane.view.canvasY = 0;
        pane.attach_input();
        const input = fixture.inputs.instances[0];
        input.emit('inputDown', { id: 1, position: { x: 100, y: 100 } });
        // wheel 放大到 1.1（锚点附近），模拟真实 DOM wrapper rect 随 transform 更新
        fixture.domElements.comparePaneLeft.emit('wheel', makeWheelEv({ deltaY: -100, clientX: 0, clientY: 0 }));
        approx(pane.view.scale, 1.1, 1e-9);
        const t = parseTransform(wrapper.style.transform);
        const sc = pane.view.scale;
        wrapper._rect = {
            left: DEFAULT_LEFT.left + t.x,
            top: DEFAULT_LEFT.top + t.y,
            width: pane.view.canvasW * sc,
            height: pane.view.canvasH * sc,
        };
        // 指针指向画布 (200, 150)
        const moveEv = { id: 1, position: { x: wrapper._rect.left + 200 * sc, y: wrapper._rect.top + 150 * sc } };
        input.emit('inputMove', moveEv);
        input.emit('inputUp', moveEv);
        const stroke = pane.history.strokes[0];
        const last = stroke.points[stroke.points.length - 1];
        approx(last.toX, 200, 1e-6);
        approx(last.toY, 150, 1e-6);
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

describe('多指与并发手势仲裁（每窗格独立）', () => {
    test('第二指落下不覆盖/不改写当前笔画；非笔画指抬起不误结束', async () => {
        const fixture = createCompareFixture();
        const pane = makePane(fixture);
        pane.attach_input();
        const input = fixture.inputs.instances[0];
        input.activeCount = 1;
        input.emit('inputDown', { id: 1, position: { x: 100, y: 100 } });
        // 第二指落下（activeCount=2）→ 不得覆盖 currentStroke / strokePointerId
        input.activeCount = 2;
        input.emit('inputDown', { id: 2, position: { x: 200, y: 200 } });
        input.emit('inputMove', { id: 2, position: { x: 250, y: 250 } });
        // 第二指抬起不得结束第一指的笔画
        input.emit('inputUp', { id: 2, position: { x: 250, y: 250 } });
        await new Promise((r) => setTimeout(r, 0));
        assert.equal(pane.stroke_count, 0, '第一指笔画仍进行中（未提交）');
        // 第一指继续并抬起
        input.activeCount = 1;
        input.emit('inputMove', { id: 1, position: { x: 130, y: 120 } });
        input.emit('inputUp', { id: 1, position: { x: 150, y: 130 } });
        await new Promise((r) => setTimeout(r, 0));
        assert.equal(pane.stroke_count, 1, '第一指抬起才提交一笔');
        const stroke = pane.history.strokes[0];
        for (const pt of stroke.points) {
            assert.ok(pt.fromX < 200 && pt.toX < 200, `第二指坐标未混入：${JSON.stringify(stroke.points)}`);
        }
    });

    test('pinch 开始先 flush 进行中笔画；拖拽被取消且与 pinch 不叠加', async () => {
        const drag = createDragRecorder();
        const pinch = createPinchRecorder();
        const fixture = createCompareFixture();
        const pane = makePane(fixture, {
            createDragSource: drag.factory,
            createPinchSource: pinch.factory,
        });
        fixture.domElements.compareView._rect = DEFAULT_ROOT;
        fixture.domElements.comparePaneLeft._rect = DEFAULT_LEFT;
        pane.load_image('blob:left');
        pane.attach_input();
        const input = fixture.inputs.instances[0];
        const dragSrc = drag.sources[0];
        const pinchSrc = pinch.sources[0];
        input.activeCount = 1;
        input.emit('inputDown', { id: 1, position: { x: 100, y: 100 } });
        // pinch 开始：以 finger0 位置 flush 当前笔画
        pinchSrc.onPinchStarted({
            centerX: 120, centerY: 120,
            finger0: { x: 130, y: 110 }, finger1: { x: 110, y: 130 },
        });
        await new Promise((r) => setTimeout(r, 0));
        assert.equal(pane.stroke_count, 1, 'pinch 开始已 flush 当前笔画');
        const flushed = pane.history.strokes[0];
        // cover fit 后 scale=1，wrapper._rect 默认 (0,0)：画布坐标 = 100/1 = 100
        approx(flushed.points[0].fromX, 100, 1e-9);
        // 原指针抬起不影响 / 不重复提交
        input.emit('inputMove', { id: 1, position: { x: 140, y: 140 } });
        input.emit('inputUp', { id: 1, position: { x: 140, y: 140 } });
        await new Promise((r) => setTimeout(r, 0));
        assert.equal(pane.stroke_count, 1);
        // pinch 期间拖拽回调被忽略
        const before = JSON.stringify(pane.view);
        dragSrc.onDragStarted();
        dragSrc.onDragDelta({ position: { x: 400, y: 300 } });
        assert.equal(JSON.stringify(pane.view), before, 'pinch 期间 drag 不改 view');
        pinchSrc.onPinchDelta({ scale: 1.5, centerX: 120, centerY: 120 });
        approx(pane.view.scale, 1.5, 1e-9);
        pinchSrc.onPinchCompleted();
        // 多指（activeCount>=2）时也拒绝启动/更新拖拽
        const afterPinch = JSON.stringify(pane.view);
        input.activeCount = 2;
        dragSrc.onDragStarted();
        dragSrc.onDragDelta({ position: { x: 500, y: 400 } });
        assert.equal(JSON.stringify(pane.view), afterPinch, 'activeCount>=2 时 drag 被忽略');
    });

    test('move 模式拖拽进行中 pinch 开始：取消拖拽，后续 drag delta 不叠加', () => {
        const drag = createDragRecorder();
        const pinch = createPinchRecorder();
        const fixture = createCompareFixture({ getDrawMode: () => 'move' });
        const pane = makePane(fixture, {
            createDragSource: drag.factory,
            createPinchSource: pinch.factory,
        });
        fixture.domElements.compareView._rect = DEFAULT_ROOT;
        fixture.domElements.comparePaneLeft._rect = DEFAULT_LEFT;
        pane.load_image('blob:left');
        pane.attach_input();
        const dragSrc = drag.sources[0];
        const pinchSrc = pinch.sources[0];
        dragSrc.onDragStarted();
        dragSrc.onDragDelta({ position: { x: 100, y: 100 } });
        dragSrc.onDragDelta({ position: { x: 140, y: 120 } });
        approx(pane.view.canvasX, -60, 1e-9);
        approx(pane.view.canvasY, 0, 1e-9, '纵向被 clamp 保持覆盖');
        const viewBeforePinch = JSON.stringify(pane.view);
        pinchSrc.onPinchStarted({ centerX: 400, centerY: 300 });
        dragSrc.onDragDelta({ position: { x: 300, y: 300 } });
        dragSrc.onDragStarted();
        dragSrc.onDragDelta({ position: { x: 320, y: 320 } });
        assert.equal(JSON.stringify(pane.view), viewBeforePinch, 'pinch 启动取消拖拽且不叠加');
        assert.equal(dragSrc.cancelDrag, undefined, '替身无 cancelDrag 时安全容错');
    });
});

describe('回退画布位图尺寸（量化 DPR + 缩放 settle，仅跨步才重写）', () => {
    test('wheel 缩放：进行中位图/dpr 完全不动（延后），settle 后一次性更新为量化目标', async () => {
        const { canvas: tracked, stats } = makeTrackedCanvas();
        const fixture = createCompareFixture();
        const pane = makePane(fixture, {
            root: fixture.domElements.compareView,
            fallbackCanvasFactory: () => tracked,
        });
        fixture.domElements.compareView._rect = DEFAULT_ROOT;
        fixture.domElements.comparePaneLeft._rect = DEFAULT_LEFT;
        pane.load_image('blob:left');   // cover scale=1 → dpr=1
        await pane.rasterize_own_surface([makeStroke()]);
        assert.equal(tracked.width, 1000);
        assert.equal(tracked.height, 600);
        const w0 = stats.wWrites;
        const h0 = stats.hWrites;
        pane.attach_input();
        const el = fixture.domElements.comparePaneLeft;
        // 3 个 wheel 事件 1.0 → 1.3：缩放进行中仅 CSS transform 承担视觉，
        // 位图/dpr/调度器同步全部延后到 settle（旧实现每事件都清位图+全量重栅格化）
        el.emit('wheel', makeWheelEv({ deltaY: -100, clientX: 100, clientY: 100 }));
        el.emit('wheel', makeWheelEv({ deltaY: -100, clientX: 100, clientY: 100 }));
        el.emit('wheel', makeWheelEv({ deltaY: -100, clientX: 100, clientY: 100 }));
        approx(pane.view.scale, 1.3, 1e-9);
        assert.equal(pane.view.dpr, 1, '缩放进行中 view.dpr 不更新（延后到 settle）');
        assert.equal(stats.wWrites, w0, '缩放进行中不重写 width（位图不被清空）');
        assert.equal(stats.hWrites, h0, '缩放进行中不重写 height');
        assert.equal(tracked.width, 1000);
        // settle（150ms 防抖停稳）：dpr = ceil(1.3/0.25)*0.25 = 1.5 → 位图一次性重写
        await waitForZoomSettle();
        approx(pane.view.dpr, 1.5, 1e-9);
        assert.equal(tracked.width, 1500);
        assert.equal(tracked.height, 900);
        assert.equal(stats.wWrites, w0 + 1, 'settle 仅一次重写 width');
        assert.equal(stats.hWrites, h0 + 1, 'settle 仅一次重写 height');
    });

    test('回退表面 DPR 量化到 0.25 步（向上取整）：跨步才重写位图，dprLimit 封顶保留', async () => {
        const { canvas: tracked, stats } = makeTrackedCanvas();
        const fixture = createCompareFixture();
        const pane = makePane(fixture, {
            root: fixture.domElements.compareView,
            fallbackCanvasFactory: () => tracked,
        });
        fixture.domElements.compareView._rect = DEFAULT_ROOT;
        fixture.domElements.comparePaneLeft._rect = DEFAULT_LEFT;
        pane.load_image('blob:left');   // cover scale=1
        await pane.rasterize_own_surface([makeStroke()]);   // 建表面：dpr=1 → 1000×600
        assert.equal(tracked.width, 1000);
        assert.equal(tracked.height, 600);
        // 经 handle_resize 驱动 _size_fallback_canvas（无需等待 settle 防抖）
        const stepThrough = (scale, expectDpr, expectW, expectH, shouldChange) => {
            pane.view.scale = scale;
            const wBefore = stats.wWrites;
            pane.handle_resize();
            approx(pane.view.dpr, expectDpr, 1e-9, `scale=${scale} → dpr`);
            assert.equal(tracked.width, expectW, `scale=${scale} → width`);
            assert.equal(tracked.height, expectH, `scale=${scale} → height`);
            assert.equal(stats.wWrites > wBefore, shouldChange,
                `scale=${scale} 位图重写=${shouldChange}`);
        };
        // 1.1 跨步（1.0 → 1.25）：重写；同一步内 1.2 / 1.25：dpr 不变 → 不重写
        stepThrough(1.1, 1.25, 1250, 750, true);
        stepThrough(1.2, 1.25, 1250, 750, false);
        stepThrough(1.25, 1.25, 1250, 750, false);
        // 跨步：1.26 → 1.5
        stepThrough(1.26, 1.5, 1500, 900, true);
        // dprLimit=2 封顶：2.0 → 2.0 跨步重写；2.5 → 仍 2.0（既有上限约束保留）
        stepThrough(2.0, 2.0, 2000, 1200, true);
        stepThrough(2.5, 2.0, 2000, 1200, false);
        // 向上取整（非向下）：dpr 恒不低于理想值 scale×baseDpr，清晰度不回归
        //（2.0 → 1.25 为向下跨步、同样重写；关键是 dpr=1.25 ≥ 理想值 1.01）
        stepThrough(1.01, 1.25, 1250, 750, true);
    });

    test('连续 resize 延后回退画布重设，收尾只更新一次', async () => {
        const { canvas: tracked, stats } = makeTrackedCanvas();
        const fixture = createCompareFixture();
        const pane = makePane(fixture, {
            root: fixture.domElements.compareView,
            fallbackCanvasFactory: () => tracked,
        });
        fixture.domElements.compareView._rect = DEFAULT_ROOT;
        fixture.domElements.comparePaneLeft._rect = DEFAULT_LEFT;
        pane.load_image('blob:left');
        await pane.rasterize_own_surface([makeStroke()]);
        const initialWrites = stats.wWrites;

        pane.view.scale = 1.3;
        pane.handle_resize({ deferRender: true });
        pane.view.scale = 1.4;
        pane.handle_resize({ deferRender: true });
        assert.equal(pane.view.dpr, 1, '拖动期间保留当前 backing DPR');
        assert.equal(tracked.width, 1000, '拖动期间不重设 backing store');
        assert.equal(stats.wWrites, initialWrites);

        pane.finish_resize();
        assert.equal(pane.view.dpr, 1.5);
        assert.equal(tracked.width, 1500);
        assert.equal(stats.wWrites, initialWrites + 1, '收尾只重设一次 backing store');
        pane.finish_resize();
        assert.equal(stats.wWrites, initialWrites + 1, '重复收尾无额外重设');
        pane.destroy();
    });

    test('pinch 收尾同样走量化 DPR：手势中位图不动，onPinchCompleted 一次性更新', async () => {
        const { canvas: tracked, stats } = makeTrackedCanvas();
        const pinch = createPinchRecorder();
        const fixture = createCompareFixture();
        const pane = makePane(fixture, {
            root: fixture.domElements.compareView,
            fallbackCanvasFactory: () => tracked,
            createPinchSource: pinch.factory,
        });
        fixture.domElements.compareView._rect = DEFAULT_ROOT;
        fixture.domElements.comparePaneLeft._rect = DEFAULT_LEFT;
        pane.load_image('blob:left');
        // 建回退表面（dpr=1 → 1000×600）
        await pane.rasterize_own_surface([makeStroke()]);
        const w0 = stats.wWrites;
        pane.attach_input();
        const src = pinch.sources[0];
        src.onPinchStarted({ centerX: 400, centerY: 300 });
        src.onPinchDelta({ scale: 1.5, centerX: 400, centerY: 300 });
        approx(pane.view.scale, 1.5, 1e-9);
        assert.equal(pane.view.dpr, 1, 'pinch 进行中 dpr 不更新');
        assert.equal(stats.wWrites, w0, 'pinch 进行中不重写位图');
        assert.equal(tracked.width, 1000);
        src.onPinchCompleted();
        approx(pane.view.dpr, 1.5, 1e-9);
        assert.equal(tracked.width, 1500);
        assert.equal(tracked.height, 900);
        assert.equal(stats.wWrites, w0 + 1, '收尾仅一次重写 width');
    });

    test('wheel settle 防抖被 pinch 接管：pinch 开始即取消（手势中不清位图），收尾由 pinch 完成', async () => {
        const { canvas: tracked, stats } = makeTrackedCanvas();
        const pinch = createPinchRecorder();
        const fixture = createCompareFixture();
        const pane = makePane(fixture, {
            root: fixture.domElements.compareView,
            fallbackCanvasFactory: () => tracked,
            createPinchSource: pinch.factory,
        });
        fixture.domElements.compareView._rect = DEFAULT_ROOT;
        fixture.domElements.comparePaneLeft._rect = DEFAULT_LEFT;
        pane.load_image('blob:left');
        await pane.rasterize_own_surface([makeStroke()]);
        const w0 = stats.wWrites;
        pane.attach_input();
        const el = fixture.domElements.comparePaneLeft;
        // wheel 放大 1.0 → 1.1 → settle 防抖挂起；随即 pinch 接管 → 防抖取消
        el.emit('wheel', makeWheelEv({ deltaY: -100, clientX: 100, clientY: 100 }));
        const src = pinch.sources[0];
        src.onPinchStarted({ centerX: 400, centerY: 300 });
        // V1 累積語義：相對於 pinch 起點（wheel 後的 1.1）× 1.5 = 1.65
        src.onPinchDelta({ scale: 1.5, centerX: 400, centerY: 300 });
        // 越过原防抖窗口：被取消的 settle 不得在捏合中途执行（位图/dpr 不动）
        await waitForZoomSettle();
        approx(pane.view.scale, 1.65, 1e-9);
        assert.equal(pane.view.dpr, 1, '被接管的 wheel settle 不得执行');
        assert.equal(stats.wWrites, w0, '捏合中途位图不被清空');
        // pinch 收尾一次性更新：ceil(1.65/0.25)*0.25 = 1.75
        src.onPinchCompleted();
        approx(pane.view.dpr, 1.75, 1e-9);
        assert.equal(tracked.width, 1750);
        assert.equal(stats.wWrites, w0 + 1);
    });

    test('destroy 取消滚轮 settle 防抖：销毁后收尾不执行、不抛错', async () => {
        const { canvas: tracked, stats } = makeTrackedCanvas();
        const fixture = createCompareFixture();
        const pane = makePane(fixture, {
            root: fixture.domElements.compareView,
            fallbackCanvasFactory: () => tracked,
        });
        fixture.domElements.compareView._rect = DEFAULT_ROOT;
        fixture.domElements.comparePaneLeft._rect = DEFAULT_LEFT;
        pane.load_image('blob:left');
        await pane.rasterize_own_surface([makeStroke()]);
        pane.attach_input();
        fixture.domElements.comparePaneLeft.emit('wheel', makeWheelEv({ deltaY: -100, clientX: 100, clientY: 100 }));
        const w0 = stats.wWrites;
        pane.destroy();
        await waitForZoomSettle();   // 原防抖窗口已过
        assert.equal(pane.destroyed, true);
        assert.equal(pane.view.dpr, 1, '销毁后 settle 收尾不得执行（dpr 停留销毁前值）');
        assert.equal(stats.wWrites, w0, '销毁后不得再重写位图');
    });

    test('wheel 上限对齐主路径 maxScaleImage（优先于 maxScale 回退）', () => {
        const fixture = createCompareFixture({ getConfig: () => ({
            canvasW: 1000, canvasH: 600, dprLimit: 2, baseDpr: 1,
            penColor: '#ff0000', penWidth: 5, eraserSize: 15,
            minScale: 0.5, maxScale: 3, maxScaleImage: 4,
            annotationBackend: 'canvas2d',
        }) });
        const pane = makePane(fixture, { root: fixture.domElements.compareView });
        fixture.domElements.compareView._rect = { left: 0, top: 0, width: 300, height: 600 };
        fixture.domElements.comparePaneLeft._rect = { left: 0, top: 0, width: 300, height: 600 };
        pane.load_image('blob:left');   // cover fit=max(300/1000,600/600)=1
        pane.view.scale = 1;
        pane.attach_input();
        const el = fixture.domElements.comparePaneLeft;
        for (let i = 0; i < 60; i += 1) {
            el.emit('wheel', makeWheelEv({ deltaY: -100, clientX: 100, clientY: 100 }));
        }
        approx(pane.view.scale, 4, 1e-9, 'maxScaleImage=4 对齐主路径上限');
    });
});

describe('渲染调度（rAF 帧合并）', () => {
    test('schedule_render 同帧多次调用合并为一次渲染（一帧最多一次，最近视图赢）', async () => {
        const queued = [];
        globalThis.requestAnimationFrame = (cb) => { queued.push(cb); return queued.length; };
        try {
            const fixture = createCompareFixture();
            const pane = makePane(fixture);
            await pane.get_scheduler();   // 预建调度器，隔离工厂计数
            const sched = fixture.scheduler.instances[0];
            pane.add_stroke(makeStroke());
            pane.add_stroke(makeStroke({ color: '#111111' }));
            pane.add_stroke(makeStroke({ color: '#222222' }));
            assert.equal(queued.length, 1, '同帧 3 次 schedule_render 只排一帧 rAF');
            queued[0]();   // 帧回调触发
            await new Promise((r) => setTimeout(r, 0));
            assert.equal(sched.renderCalls.length, 1, '一帧只渲染一次');
            assert.equal(sched.renderCalls[0].strokes.length, 3, '渲染携带最新笔迹历史');
            // 帧后再次调度 → 新的 rAF（不被上一帧的 pending 标志卡死）
            pane.add_stroke(makeStroke({ color: '#333333' }));
            assert.equal(queued.length, 2);
            queued[1]();
            await new Promise((r) => setTimeout(r, 0));
            assert.equal(sched.renderCalls.length, 2);
            assert.equal(sched.renderCalls[1].strokes.length, 4);
        } finally {
            delete globalThis.requestAnimationFrame;
        }
    });

    test('无 rAF 环境（Node 测试默认）退化为微任务合并：连续调用仍只渲染一次', async () => {
        assert.equal(typeof globalThis.requestAnimationFrame, 'undefined',
            '本用例依赖无 rAF 环境（与浏览器帧合并路径互补）');
        const fixture = createCompareFixture();
        const pane = makePane(fixture);
        await pane.get_scheduler();
        const sched = fixture.scheduler.instances[0];
        pane.add_stroke(makeStroke());
        pane.add_stroke(makeStroke({ color: '#111111' }));
        await new Promise((r) => setTimeout(r, 0));
        assert.equal(sched.renderCalls.length, 1, '微任务合并：同 tick 两次调用只渲染一次');
        assert.equal(sched.renderCalls[0].strokes.length, 2);
    });

    test('destroy 取消待执行渲染帧：销毁后帧回调不再触达渲染', async () => {
        const queued = [];
        const cancelled = [];
        globalThis.requestAnimationFrame = (cb) => { queued.push(cb); return queued.length; };
        globalThis.cancelAnimationFrame = (id) => { cancelled.push(id); };
        try {
            const fixture = createCompareFixture();
            const pane = makePane(fixture);
            await pane.get_scheduler();
            const sched = fixture.scheduler.instances[0];
            pane.add_stroke(makeStroke());
            assert.equal(queued.length, 1);
            pane.destroy();
            assert.equal(cancelled.length, 1, 'destroy 取消待执行 rAF');
            // 即使帧回调仍被触发（替身未真正取消），destroyed 守卫也使渲染为空路径
            queued[0]();
            await new Promise((r) => setTimeout(r, 0));
            assert.equal(sched.renderCalls.length, 0, '销毁后不渲染');
        } finally {
            delete globalThis.requestAnimationFrame;
            delete globalThis.cancelAnimationFrame;
        }
    });
});

describe('窗格图片层与销毁', () => {
    test('load_image 设置 src 并居中佈局', () => {
        const fixture = createCompareFixture();
        const pane = makePane(fixture);
        pane.load_image('blob:left');
        assert.equal(fixture.domElements.comparePaneLeftImage.src, 'blob:left');
        // naturalWidth 为 0 时跳过佈局（加载完成后由 onload 佈局）
        assert.equal(pane.has_image, true);
    });

    test('load_image 保存图片元数据：snapshot 带出 imageMeta（退出回存匹配图片条目用）', () => {
        const fixture = createCompareFixture();
        const pane = makePane(fixture);
        pane.load_image('blob:left', { imageIndex: 2, sourceId: 'pic-2' });
        assert.deepEqual(pane.snapshot().imageMeta, { imageIndex: 2, sourceId: 'pic-2' });
        // 冪等分支：同 src 不重复清空，但 meta 仍刷新（来源信息可能后到）
        pane.add_stroke(makeStroke());
        pane.load_image('blob:left', { imageIndex: 2, sourceId: 'pic-2', extra: 1 });
        assert.equal(pane.stroke_count, 1, '冪等分支不清空笔迹');
        assert.deepEqual(pane.snapshot().imageMeta, { imageIndex: 2, sourceId: 'pic-2', extra: 1 });
        // 未带 meta 的加载：imageMeta 为 null（快照语义一致）
        pane.load_image('blob:other');
        assert.equal(pane.snapshot().imageMeta, null);
    });

    test('onHistoryChange 通知（撤销按钮同步用）：换图/加笔/撤销/重做/清空后触发，空栈撤销不触发', () => {
        const fixture = createCompareFixture();
        let changes = 0;
        const pane = makePane(fixture, { onHistoryChange: () => { changes += 1; } });
        pane.load_image('blob:a');                  // load_image 清空历史 → 通知
        assert.equal(changes, 1);
        pane.add_stroke(makeStroke());
        assert.equal(changes, 2);
        pane.undo();
        assert.equal(changes, 3);
        pane.redo();
        assert.equal(changes, 4);
        pane.clear_strokes();
        assert.equal(changes, 5);
        pane.undo();                                // 空栈：无变化不通知
        assert.equal(changes, 5);
        // 通知回调抛错不得影响窗格操作
        const bad = makePane(fixture, { onHistoryChange: () => { throw new Error('boom'); } });
        bad.add_stroke(makeStroke());
        assert.equal(bad.stroke_count, 1);
    });

    test('load_image 重新打开新图：清空旧笔迹 / 视图重置为 1x 居中 / 未保存基准重置', () => {
        const fixture = createCompareFixture();
        const pane = makePane(fixture);
        pane.load_image('blob:old');
        pane.add_stroke(makeStroke({ color: '#111111' }));
        pane.view.scale = 2.5;
        pane.view.canvasX = 120;
        pane.view.canvasY = -80;
        pane.load_image('blob:new');
        assert.equal(fixture.domElements.comparePaneLeftImage.src, 'blob:new');
        assert.equal(pane.stroke_count, 0, '旧笔迹清空（不残留盖新图）');
        assert.equal(pane.history.can_undo, false, '撤销栈一并清空');
        assert.equal(pane.history.can_redo, false);
        // 默认窗格 rect 800×600、画布 1000×600 → 1x 居中 scale=1
        // canvasX = (800-1000)/2 = -100, canvasY = 0（左右各溢出 100，铺满窗格）
        approx(pane.view.scale, 1);
        approx(pane.view.canvasX, -100);
        approx(pane.view.canvasY, 0);
        assert.equal(pane.needs_save, false, '未保存基准重置（退出确认不误报）');
        assert.equal(fixture.domElements.comparePaneLeftWrapper.style.transform,
            'translate3d(-100px, 0px, 0) scale(1)', '1x 居中视图已应用到 wrapper transform');
    });

    test('wrapper 创建与加载后 CSS 盒尺寸同步为逻辑画布尺寸', () => {
        const fixture = createCompareFixture();
        const wrapper = fixture.domElements.comparePaneLeftWrapper;
        const pane = makePane(fixture);
        assert.equal(wrapper.style.width, '1000px', '创建即设置 width（避免 shrink-to-fit 0×0）');
        assert.equal(wrapper.style.height, '600px', '创建即设置 height');
        pane.load_image('blob:left');
        assert.equal(wrapper.style.width, '1000px');
        assert.equal(wrapper.style.height, '600px');
    });

    test('load_image 窄高窗格 1x 居中（宽度溢出、高度留白，与主路径同款）', () => {
        const fixture = createCompareFixture();
        fixture.domElements.comparePaneLeft._rect = { left: 0, top: 0, width: 480, height: 1000 };
        const pane = makePane(fixture);
        const wrapper = fixture.domElements.comparePaneLeftWrapper;
        pane.load_image('blob:narrow');
        // scale=1（不随窗格比例缩放）：canvasX = (480-1000)/2 = -260，canvasY = (1000-600)/2 = 200
        approx(pane.view.scale, 1, 1e-9);
        approx(pane.view.canvasX, -260, 1e-9);
        approx(pane.view.canvasY, 200, 1e-9);
        const t = parseTransform(wrapper.style.transform);
        assert.ok(t, '窄窗格 1x 居中 transform 已应用');
        approx(t.scale, pane.view.scale, 1e-9);
        approx(t.x, pane.view.canvasX, 1e-9);
        approx(t.y, pane.view.canvasY, 1e-9);
    });

    test('load_image 宽窗格 1x 居中（宽度留白、高度贴合，与主路径同款）', () => {
        const fixture = createCompareFixture();
        fixture.domElements.comparePaneLeft._rect = { left: 0, top: 0, width: 1600, height: 600 };
        const pane = makePane(fixture);
        pane.load_image('blob:wide');
        // scale=1：canvasX = (1600-1000)/2 = 300，canvasY = (600-600)/2 = 0
        approx(pane.view.scale, 1);
        approx(pane.view.canvasX, 300);
        approx(pane.view.canvasY, 0);
        assert.equal(fixture.domElements.comparePaneLeftWrapper.style.transform,
            'translate3d(300px, 0px, 0) scale(1)');
    });

    test('缩放上下限与主路径同款：可缩到 minScale=0.5（允许留白），放大仍正常', () => {
        const fixture = createCompareFixture();
        fixture.domElements.comparePaneLeft._rect = { left: 0, top: 0, width: 300, height: 600 };
        let pinchSource = null;
        const pane = makePane(fixture, {
            createPinchSource: () => {
                pinchSource = { onPinchStarted: null, onPinchDelta: null, onPinchCompleted: null };
                return pinchSource;
            },
        });
        pane.load_image('blob:small');
        // 1x 居中：canvasX = (300-1000)/2 = -350
        approx(pane.view.scale, 1);
        pane.attach_input();
        assert.ok(pinchSource);
        pinchSource.onPinchStarted();
        pinchSource.onPinchDelta({ scale: 1, centerX: 0, centerY: 0 });
        approx(pane.view.scale, 1, 1e-9);
        pinchSource.onPinchDelta({ scale: 0.5, centerX: 0, centerY: 0 });
        approx(pane.view.scale, 0.5, 1e-9);   // 缩到 minScale=0.5（与主路径一致，允许画布外留白）
        pinchSource.onPinchDelta({ scale: 2, centerX: 0, centerY: 0 });
        approx(pane.view.scale, 2, 1e-9);     // 1*2 正常放大
    });

    test('cover fit 下输入落点经 wrapper rect 换算回正确画布坐标', () => {
        const fixture = createCompareFixture();
        fixture.domElements.comparePaneLeft._rect = { left: 12, top: 8, width: 800, height: 600 };
        const pane = makePane(fixture);
        const wrapper = fixture.domElements.comparePaneLeftWrapper;
        pane.load_image('blob:fit');
        // 画布 1000×600 在 800×600 窗格：scale=1（1x 居中）
        // root 坐标 canvasX = offset(12,8) + (800-1000)/2 = -88；canvasY = 8 + 0 = 8
        const fit = Math.max(800 / 1000, 600 / 600);
        const canvasX = 12 + (800 - 1000 * fit) / 2;
        const canvasY = 8 + (600 - 600 * fit) / 2;
        approx(pane.view.scale, fit, 1e-9);
        approx(pane.view.canvasX, canvasX, 1e-9);
        approx(pane.view.canvasY, canvasY, 1e-9);
        wrapper._rect = {
            left: 12 + (canvasX - 12),
            top: 8 + (canvasY - 8),
            width: 1000 * fit,
            height: 600 * fit,
        };
        pane.attach_input();
        const input = fixture.inputs.instances[0];
        const targetX = 250;
        const targetY = 180;
        const clientX = wrapper._rect.left + targetX * fit;
        const clientY = wrapper._rect.top + targetY * fit;
        input.emit('inputDown', { id: 1, position: { x: clientX, y: clientY } });
        input.emit('inputUp', { id: 1, position: { x: clientX, y: clientY } });
        const pts = pane.history.strokes[0].points;
        approx(pts[0].fromX, targetX, 1e-9);
        approx(pts[0].fromY, targetY, 1e-9);
    });

    test('load_image 同步清空本窗格回退画布像素', async () => {
        const fixture = createCompareFixture();
        const pane = makePane(fixture);
        await pane.rasterize_own_surface([makeStroke()]);   // 创建回退画布并栅格化
        const wrapper = fixture.domElements.comparePaneLeftWrapper;
        assert.equal(wrapper.children.length, 1);
        const ctx = wrapper.children[0].getContext('2d');
        const before = ctx._draws.length;
        pane.load_image('blob:new');
        assert.ok(ctx._draws.length > before, '回退画布被清空');
        assert.equal(ctx._draws[ctx._draws.length - 1][0], 'clearRect');
    });

    test('load_image 加载失败（onerror）：移除 has-image 类（hint 恢复）并告警，失败后可重试', () => {
        const warns = [];
        const fixture = createCompareFixture();
        const pane = makePane(fixture, { logger: { warn: (msg) => warns.push(msg) } });
        const el = fixture.domElements.comparePaneLeft;
        const img = fixture.domElements.comparePaneLeftImage;
        pane.load_image('blob:broken');
        assert.equal(el.classList.contains('compare-pane-has-image'), true, 'class 提前加（成功路径闪烁最小化）');
        assert.equal(typeof img.onerror, 'function', 'onerror 已挂接');
        img.onerror(new Error('blob expired'));
        assert.equal(el.classList.contains('compare-pane-has-image'), false,
            'onerror 移除 class → hint 恢复、窗格空白可重新拖入/点开');
        assert.equal(img.src, '', 'onerror 清空 src → 不残留破损图片图标（broken icon）');
        assert.equal(pane.has_image, false, '加载失败后 has_image 为 false（点击重开不被挡）');
        assert.equal(warns.length, 1);
        assert.ok(String(warns[0]).includes('blob:broken'), 'warn 含 src 摘要');
        // 失败后同 src 重试不被幂等跳过（重新尝试加载）
        pane.load_image('blob:broken');
        assert.equal(el.classList.contains('compare-pane-has-image'), true, '重试重新加 class');
        assert.equal(pane.has_image, true, '重试后 has_image 恢复');
    });

    test('load_image 同 src 幂等：不重复清空 / 不重复渲染', async () => {
        const fixture = createCompareFixture();
        const pane = makePane(fixture);
        pane.load_image('blob:a');
        await new Promise((r) => setTimeout(r, 0));
        const sched = fixture.scheduler.instances[0];
        pane.add_stroke(makeStroke());
        pane.view.scale = 2;
        await new Promise((r) => setTimeout(r, 0));
        const renders = sched.renderCalls.length;
        pane.load_image('blob:a');           // 同 src 且已有图 → 直接 return
        await new Promise((r) => setTimeout(r, 0));
        assert.equal(sched.renderCalls.length, renders, '不重复渲染');
        assert.equal(pane.stroke_count, 1, '笔迹未被重复清空');
        assert.equal(pane.view.scale, 2, '视图未被重复重置');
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

describe('root 坐标视图（右窗格偏移 / wrapper 本地补偿）', () => {
    test('右窗格 fit：canvasX/Y 为 root 坐标，本地 transform 补偿窗格偏移', () => {
        const fixture = createCompareFixture();
        const { right } = makePanePair(fixture);
        right.load_image('blob:right');
        // 右窗格 800×600 cover 1000×600 画布：scale=max(0.8,1)=1
        // 窗格内水平居中 canvasX 偏移 (800-1000)/2 = -100，纵向 y=0
        // root 坐标：窗格偏移 (800,0) + (-100,0) = (700,0)
        approx(right.view.scale, 1);
        approx(right.view.canvasX, 700);
        approx(right.view.canvasY, 0);
        // wrapper 位于右窗格内，本地 translate 需减窗格偏移 → (-100,0)
        assert.equal(fixture.domElements.comparePaneRightWrapper.style.transform,
            'translate3d(-100px, 0px, 0) scale(1)');
        // 屏幕坐标 = root.left + paneOffset.x + localX = 0 + 800 - 100 = 700 = canvasX
        const t = parseTransform(fixture.domElements.comparePaneRightWrapper.style.transform);
        const paneRect = fixture.domElements.comparePaneRight.getBoundingClientRect();
        const rootRect = fixture.domElements.compareView.getBoundingClientRect();
        assert.equal(rootRect.left + (paneRect.left - rootRect.left) + t.x, 700);
    });

    test('root 与窗格 left/top 非零：canvasX/Y 相对 root 原点，屏幕位置正确', () => {
        const fixture = createCompareFixture();
        const root = { left: 120, top: 40, width: 1600, height: 600 };
        const { right } = makePanePair(fixture, {
            root,
            right: { left: 920, top: 40, width: 800, height: 600 },
        });
        right.load_image('blob:right');
        // 窗格相对 root 偏移 = (800, 0)；cover scale=1，canvasX=800+(800-1000)/2=700
        approx(right.view.scale, 1);
        approx(right.view.canvasX, 700);
        approx(right.view.canvasY, 0);
        assert.equal(fixture.domElements.comparePaneRightWrapper.style.transform,
            'translate3d(-100px, 0px, 0) scale(1)');
        const t = parseTransform(fixture.domElements.comparePaneRightWrapper.style.transform);
        // 屏幕位置（scale 前）= 窗格屏幕 left + 本地 translate = 920 + (-100) = 820
        assert.equal(920 + t.x, 820);
        // 相对 root 的屏幕位置 = root.left + canvasX = 120 + 700 = 820
        assert.equal(root.left + right.view.canvasX, 820);
    });

    test('sync_layout 只改 wrapper 补偿 transform，不改 view / 图片摆位', () => {
        const fixture = createCompareFixture();
        const { right } = makePanePair(fixture);
        right.load_image('blob:right');
        const img = fixture.domElements.comparePaneRightImage;
        img.naturalWidth = 1000;
        img.naturalHeight = 600;
        // 触发一次图片摆位
        right.view.canvasW = 1000;
        right.view.canvasH = 600;
        right.load_image('blob:fresh');
        // 直接设定摆位（模拟已加载图片）
        img.style.left = '0px'; img.style.top = '0px';
        img.style.width = '1000px'; img.style.height = '600px';
        const viewBefore = { scale: right.view.scale, canvasX: right.view.canvasX, canvasY: right.view.canvasY };
        // 分隔线右移：右窗格左边界由 800 → 1000
        fixture.domElements.comparePaneRight._rect = { left: 1000, top: 0, width: 600, height: 600 };
        right.sync_layout();
        assert.deepEqual(
            { scale: right.view.scale, canvasX: right.view.canvasX, canvasY: right.view.canvasY },
            viewBefore, 'view 完全不变（不重新 fit / 不平移 / 不缩放）');
        assert.equal(img.style.left, '0px');
        assert.equal(img.style.top, '0px');
        assert.equal(img.style.width, '1000px');
        assert.equal(img.style.height, '600px');
        // 本地 translateX 变为 canvasX - 1000 = -300；屏幕位置 1000 + (-300) = 700 不变
        const t = parseTransform(fixture.domElements.comparePaneRightWrapper.style.transform);
        assert.equal(t.x, right.view.canvasX - 1000);
        assert.equal(t.y, right.view.canvasY);
        assert.equal(t.scale, viewBefore.scale);
        assert.equal(1000 + t.x, viewBefore.canvasX);
    });
});

describe('滚轮缩放（每窗格独立 + 指针锚点）', () => {
    test('右窗格 wheel 缩放只改右窗格 view / transform，左窗格完全不变', () => {
        const fixture = createCompareFixture();
        const { left, right } = makePanePair(fixture);
        left.load_image('blob:left');
        const leftWrap = fixture.domElements.comparePaneLeftWrapper;
        right.load_image('blob:right');
        left.attach_input();
        right.attach_input();
        const leftViewBefore = JSON.stringify(left.view);
        const leftTransformBefore = leftWrap.style.transform;

        // 指针在 root 坐标 (1200, 260)：右窗格内
        const ev = makeWheelEv({ deltaY: -100, clientX: 1200, clientY: 260 });
        fixture.domElements.comparePaneRight.emit('wheel', ev);

        assert.equal(ev.prevented, 1, '阻止 WebView 页面缩放/滚动');
        approx(right.view.scale, 1.1);
        // 锚点前后对应同一画布点（起始 scale=1, canvasX=700, canvasY=0）
        const beforeCx = (1200 - 700) / 1;
        const beforeCy = (260 - 0) / 1;
        const afterCx = (1200 - right.view.canvasX) / right.view.scale;
        const afterCy = (260 - right.view.canvasY) / right.view.scale;
        approx(afterCx, beforeCx, 1e-9);
        approx(afterCy, beforeCy, 1e-9);
        // 本地 transform 补偿窗格偏移 (800,0)
        const t = parseTransform(fixture.domElements.comparePaneRightWrapper.style.transform);
        approx(t.x, right.view.canvasX - 800);
        approx(t.y, right.view.canvasY);
        approx(t.scale, 1.1);
        // 左窗格零影响
        assert.equal(JSON.stringify(left.view), leftViewBefore, '左窗格 view 完全不变');
        assert.equal(leftWrap.style.transform, leftTransformBefore, '左窗格 transform 完全不变');
    });

    test('wheel 上下限夹紧（下限 config.minScale，max 回退 config.maxScale）', () => {
        const fixture = createCompareFixture();
        const pane = makePane(fixture, { root: fixture.domElements.compareView });
        fixture.domElements.compareView._rect = DEFAULT_ROOT;
        fixture.domElements.comparePaneLeft._rect = DEFAULT_LEFT;
        fixture.domElements.comparePaneLeftWrapper._rect = DEFAULT_LEFT;
        const el = fixture.domElements.comparePaneLeft;
        pane.load_image('blob:left');
        // 窗格 800×600、画布 1000×600 → 1x 居中
        approx(pane.view.scale, 1);
        pane.attach_input();
        // 向下滚多次 → 夹到 minScale 0.5（与主路径一致，允许画布外留白）
        for (let i = 0; i < 8; i += 1) {
            el.emit('wheel', makeWheelEv({ deltaY: 100, clientX: 100, clientY: 100 }));
        }
        approx(pane.view.scale, 0.5, 1e-9);
        // 向下再滚仍为 0.5，且锚点不变
        const cxBefore = pane.view.canvasX;
        el.emit('wheel', makeWheelEv({ deltaY: 100, clientX: 100, clientY: 100 }));
        approx(pane.view.scale, 0.5, 1e-9);
        approx(pane.view.canvasX, cxBefore, 1e-9);
        // 向上滚到 3 封顶
        for (let i = 0; i < 40; i += 1) {
            el.emit('wheel', makeWheelEv({ deltaY: -100, clientX: 100, clientY: 100 }));
        }
        approx(pane.view.scale, 3, 1e-9);
        el.emit('wheel', makeWheelEv({ deltaY: -100, clientX: 100, clientY: 100 }));
        approx(pane.view.scale, 3, 1e-9);
    });

    test('小窗格 wheel 缩小下限为 minScale=0.5（与主路径一致，允许留白）', () => {
        const fixture = createCompareFixture();
        const pane = makePane(fixture, { root: fixture.domElements.compareView });
        fixture.domElements.compareView._rect = { left: 0, top: 0, width: 300, height: 600 };
        fixture.domElements.comparePaneLeft._rect = { left: 0, top: 0, width: 300, height: 600 };
        pane.load_image('blob:small');
        // 1x 居中
        approx(pane.view.scale, 1);
        pane.attach_input();
        for (let i = 0; i < 8; i += 1) {
            fixture.domElements.comparePaneLeft.emit('wheel', makeWheelEv({ deltaY: 100, clientX: 0, clientY: 0 }));
        }
        approx(pane.view.scale, 0.5, 1e-9); // 下限 = config.minScale
        // 画布显示宽 500 仍覆盖窗格宽 300（纵向允许留白，同主路径）
        assert.ok(pane.view.canvasW * pane.view.scale >= 300 - 1e-9, '画布显示宽覆盖窗格宽');
    });

    test('detach_input 移除 wheel 监听', () => {
        const fixture = createCompareFixture();
        const pane = makePane(fixture, { root: fixture.domElements.compareView });
        fixture.domElements.compareView._rect = DEFAULT_ROOT;
        fixture.domElements.comparePaneLeft._rect = DEFAULT_LEFT;
        pane.load_image('blob:left');
        pane.attach_input();
        pane.detach_input();
        const before = JSON.stringify(pane.view);
        fixture.domElements.comparePaneLeft.emit('wheel', makeWheelEv({ deltaY: -100, clientX: 100, clientY: 100 }));
        assert.equal(JSON.stringify(pane.view), before, 'detach 后 wheel 不再生效');
    });
});

describe('两指捏合（V2 增量累积 / V1 兼容 / root 坐标锚点）', () => {
    test('V2 连续增量累积，右窗格锚点画布点不变，左窗格不受影响', () => {
        const pinch = createPinchRecorder({ setPointerFilter() {} });
        const fixture = createCompareFixture();
        const { left, right } = makePanePair(fixture, {
            leftOverrides: { createPinchSource: pinch.factory },
            rightOverrides: { createPinchSource: pinch.factory },
        });
        left.load_image('blob:left');
        right.load_image('blob:right');
        left.attach_input();
        right.attach_input();
        const [leftPinch, rightPinch] = pinch.sources;
        const leftViewBefore = JSON.stringify(left.view);
        const leftTransformBefore = fixture.domElements.comparePaneLeftWrapper.style.transform;

        assert.ok(Math.abs(right.view.scale - 1) < 1e-9, 'cover fit scale=1');
        rightPinch.onPinchStarted({ centerX: 1200, centerY: 260 });
        // 锚点 root 坐标 (1200,260) 对应画布点
        const cx0 = (1200 - right.view.canvasX) / right.view.scale;
        const cy0 = (260 - right.view.canvasY) / right.view.scale;
        rightPinch.onPinchDelta({ scale: 1.25, centerX: 1200, centerY: 260 });
        approx(right.view.scale, 1 * 1.25, 1e-9);
        rightPinch.onPinchDelta({ scale: 1.25, centerX: 1200, centerY: 260 });
        approx(right.view.scale, 1 * 1.25 * 1.25, 1e-9, '增量连续累积（非按起始比覆盖）');
        // 锚点画布点不变
        approx((1200 - right.view.canvasX) / right.view.scale, cx0, 1e-9);
        approx((260 - right.view.canvasY) / right.view.scale, cy0, 1e-9);
        // 本地 transform 补偿窗格偏移
        const t = parseTransform(fixture.domElements.comparePaneRightWrapper.style.transform);
        approx(t.x, right.view.canvasX - 800);
        approx(t.y, right.view.canvasY);
        approx(t.scale, right.view.scale);
        // 左窗格零影响
        assert.equal(JSON.stringify(left.view), leftViewBefore);
        assert.equal(fixture.domElements.comparePaneLeftWrapper.style.transform, leftTransformBefore);
        // V2 支持两指平移：当前中点下的画布点恒为起始中点对应画布点（500,250）
        const cxBeforeMove = (1200 - right.view.canvasX) / right.view.scale;
        approx(cxBeforeMove, cx0, 1e-9);
        rightPinch.onPinchDelta({ scale: 1, centerX: 1300, centerY: 300 });
        approx((1300 - right.view.canvasX) / right.view.scale, cx0, 1e-9, '中点平移后锚点画布点不变');
        approx((300 - right.view.canvasY) / right.view.scale, cy0, 1e-9);
    });

    test('V2 构造名 PinchZoomSourceV2 亦可识别为增量语义', () => {
        const fixture = createCompareFixture();
        const src = { onPinchStarted: null, onPinchDelta: null, onPinchCompleted: null };
        Object.defineProperty(src, 'constructor', { value: { name: 'PinchZoomSourceV2' } });
        const pane = makePane(fixture, {
            root: fixture.domElements.compareView,
            createPinchSource: () => src,
        });
        fixture.domElements.compareView._rect = DEFAULT_ROOT;
        fixture.domElements.comparePaneLeft._rect = DEFAULT_LEFT;
        pane.load_image('blob:left');
        pane.attach_input();
        src.onPinchStarted({ centerX: 400, centerY: 300 });
        src.onPinchDelta({ scale: 1.25, centerX: 400, centerY: 300 });
        approx(pane.view.scale, 1.25, 1e-9);
        src.onPinchDelta({ scale: 1.25, centerX: 400, centerY: 300 });
        approx(pane.view.scale, 1.5625, 1e-9, '增量连续累积');
    });

    test('V2 贴边界噪声不呼吸，反向足够行程可离墙', () => {
        // 说明：噪声帧会略微改变阻尼器内部累计值，离墙阈值按 escape 余量近似校验

        const pinch = createPinchRecorder({ setPointerFilter() {} });
        const fixture = createCompareFixture({ getConfig: () => ({
            canvasW: 1000, canvasH: 600, dprLimit: 2, baseDpr: 1,
            penColor: '#ff0000', penWidth: 5, eraserSize: 15,
            minScale: 0.5, maxScale: 3, maxScaleImage: 3,
            annotationBackend: 'canvas2d',
        }) });
        const pane = makePane(fixture, { createPinchSource: pinch.factory });
        pane.load_image('blob:left');   // cover scale=1
        pane.attach_input();
        const src = pinch.sources[0];
        src.onPinchStarted({ centerX: 400, centerY: 300 });
        // 大幅放大到上边界（3）
        src.onPinchDelta({ scale: 4, centerX: 400, centerY: 300 });
        approx(pane.view.scale, 3, 1e-9);
        // 边界处 ±0.5% 噪声不得脱离 / 呼吸
        for (const r of [0.995, 1.005, 0.99, 1.01, 0.995, 1.005]) {
            src.onPinchDelta({ scale: r, centerX: 400, centerY: 300 });
            approx(pane.view.scale, 3, 1e-9, `贴墙噪声 ${r} 不应呼吸`);
        }
        // 反向累计超过 escape 余量后离墙
        src.onPinchDelta({ scale: 0.9, centerX: 400, centerY: 300 });
        assert.ok(pane.view.scale < 3, `反向应离墙，实际 ${pane.view.scale}`);
        assert.ok(pane.view.scale > 2.7 && pane.view.scale < 2.8, `离墙幅度合理，实际 ${pane.view.scale}`);
    });

    test('两窗格各自独立 ZoomWallDamper 实例互不影响', () => {
        const pinch = createPinchRecorder({ setPointerFilter() {} });
        const fixture = createCompareFixture({ getConfig: () => ({
            canvasW: 1000, canvasH: 600, dprLimit: 2, baseDpr: 1,
            penColor: '#ff0000', penWidth: 5, eraserSize: 15,
            minScale: 0.5, maxScale: 3, maxScaleImage: 3,
            annotationBackend: 'canvas2d',
        }) });
        const { left, right } = makePanePair(fixture, {
            leftOverrides: { createPinchSource: pinch.factory },
            rightOverrides: { createPinchSource: pinch.factory },
        });
        left.load_image('blob:left');
        right.load_image('blob:right');
        left.attach_input();
        right.attach_input();
        const [leftPinch, rightPinch] = pinch.sources;
        rightPinch.onPinchStarted({ centerX: 1200, centerY: 260 });
        rightPinch.onPinchDelta({ scale: 4, centerX: 1200, centerY: 260 });
        approx(right.view.scale, 3, 1e-9);
        // 左窗格重新 reset/缩放，不得污染右侧阻尼器
        leftPinch.onPinchStarted({ centerX: 400, centerY: 300 });
        leftPinch.onPinchDelta({ scale: 1.25, centerX: 400, centerY: 300 });
        approx(left.view.scale, 1.25, 1e-9);
        approx(right.view.scale, 3, 1e-9);
        // 若共享阻尼器，左侧 reset 后右侧噪声会把 scale 拉离 3
        rightPinch.onPinchDelta({ scale: 0.995, centerX: 1200, centerY: 260 });
        approx(right.view.scale, 3, 1e-9, '右窗格仍贴墙保持 3（阻尼器未共享）');
    });

    test('V1 夹紧时调用 resetScaleReference 并更新起点，反向可立即离墙', () => {
        const calls = [];
        let src = null;
        const fixture = createCompareFixture();
        const pane = makePane(fixture, {
            createPinchSource: () => {
                src = {
                    onPinchStarted: null, onPinchDelta: null, onPinchCompleted: null,
                    resetScaleReference(dist) { calls.push(dist); },
                };
                return src;
            },
        });
        pane.load_image('blob:left');   // cover scale=1
        pane.attach_input();
        src.onPinchStarted({ centerX: 400, centerY: 300 });
        // scale 原始累积 1*10=10 → 夹到 max 3；两指距离 100 → 重置参考距离
        src.onPinchDelta({
            scale: 10, centerX: 400, centerY: 300,
            finger0: { x: 0, y: 0 }, finger1: { x: 100, y: 0 },
        });
        approx(pane.view.scale, 3, 1e-9);
        assert.deepEqual(calls, [100], '夹紧时以当前两指距离重置源参考');
        // 源已重置后输出相对新距离的 0.9：应立刻离开上限（无死区）
        src.onPinchDelta({
            scale: 0.9, centerX: 400, centerY: 300,
            finger0: { x: 0, y: 0 }, finger1: { x: 90, y: 0 },
        });
        approx(pane.view.scale, 2.7, 1e-9);
    });

    test('V1 夹紧且替身无 resetScaleReference / 无手指坐标时不抛错不产生 NaN', () => {
        const fixture = createCompareFixture();
        const pinch = createPinchRecorder();
        const pane = makePane(fixture, { createPinchSource: pinch.factory });
        pane.load_image('blob:left');
        pane.attach_input();
        const src = pinch.sources[0];
        src.onPinchStarted({ centerX: 400, centerY: 300 });
        src.onPinchDelta({ scale: 10, centerX: 400, centerY: 300 });
        approx(pane.view.scale, 3, 1e-9);
        assert.ok(Number.isFinite(pane.view.canvasX) && Number.isFinite(pane.view.canvasY));
    });

    test('V1 兼容：累积语义 + root 坐标锚点 + 独立', () => {
        const pinch = createPinchRecorder();
        const fixture = createCompareFixture();
        const { left, right } = makePanePair(fixture, {
            leftOverrides: { createPinchSource: pinch.factory },
            rightOverrides: { createPinchSource: pinch.factory },
        });
        left.load_image('blob:left');
        right.load_image('blob:right');
        left.attach_input();
        right.attach_input();
        const [, rightPinch] = pinch.sources;
        const leftViewBefore = JSON.stringify(left.view);
        rightPinch.onPinchStarted();
        rightPinch.onPinchDelta({ scale: 1.5, centerX: 1200, centerY: 260 });
        approx(right.view.scale, 1 * 1.5, 1e-9);
        // 起始画布点（scale 1, canvasX 700, canvasY 0）在锚点 root 坐标 (1200,260) 下
        approx((1200 - right.view.canvasX) / right.view.scale, (1200 - 700) / 1, 1e-9);
        approx((260 - right.view.canvasY) / right.view.scale, (260 - 0) / 1, 1e-9);
        assert.equal(JSON.stringify(left.view), leftViewBefore);
    });
});

describe('拖拽平移（root 坐标 / 无跳变 / 独立）', () => {
    test('右窗格拖拽平移按 root 坐标计算，首帧不跳变，左窗格不变', () => {
        const drag = createDragRecorder();
        const fixture = createCompareFixture({ getDrawMode: () => 'move' });
        const root = { left: 50, top: 20, width: 1600, height: 600 };
        const { left, right } = makePanePair(fixture, {
            root,
            left: { left: 50, top: 20, width: 800, height: 600 },
            right: { left: 850, top: 20, width: 800, height: 600 },
            leftOverrides: { createDragSource: drag.factory },
            rightOverrides: { createDragSource: drag.factory },
        });
        left.load_image('blob:left');
        right.load_image('blob:right');
        // cover fit 后两窗格 scale=1，纵向恰好铺满无法上下平移；
        // 放大到 2 并居中（仍在覆盖范围内），使拖拽可同时在 x/y 验证且不被 clamp 截断
        left.view.scale = 2;
        left.view.canvasX = -600;
        left.view.canvasY = -300;
        right.view.scale = 2;
        right.view.canvasX = 200;
        right.view.canvasY = -300;
        left.attach_input();
        right.attach_input();
        const [leftDrag, rightDrag] = drag.sources;
        const leftViewBefore = JSON.stringify(left.view);
        rightDrag.onDragStarted();
        // 第一次 delta：指针 client 坐标 (1000, 220) → root 坐标 (950, 200)
        rightDrag.onDragDelta({ position: { x: 1000, y: 220 } });
        approx(right.view.canvasX, 200, 1e-9, '首帧不跳变');
        approx(right.view.canvasY, -300, 1e-9);
        // 第二次 delta 向右下移动 (root +50, +30)
        rightDrag.onDragDelta({ position: { x: 1050, y: 250 } });
        approx(right.view.canvasX, 250, 1e-9);
        approx(right.view.canvasY, -270, 1e-9);
        // 本地 transform 补偿窗格偏移 (800,0)
        const t = parseTransform(fixture.domElements.comparePaneRightWrapper.style.transform);
        approx(t.x, right.view.canvasX - 800, 1e-9);
        approx(t.y, right.view.canvasY, 1e-9);
        // 左窗格零影响
        assert.equal(JSON.stringify(left.view), leftViewBefore);
        leftDrag.onDragStarted();
        // 左窗格 root 坐标原点在 (50,20)：client(60,30) → root(10,10)，首帧不跳变
        leftDrag.onDragDelta({ position: { x: 60, y: 30 } });
        approx(left.view.canvasX, -600, 1e-9, '左窗格首帧不跳变');
        approx(left.view.canvasY, -300, 1e-9);
        // 第二次 delta：client(110,80) → root(60,60)，相对首帧 (+50,+50)
        leftDrag.onDragDelta({ position: { x: 110, y: 80 } });
        approx(left.view.canvasX, -550, 1e-9);
        approx(left.view.canvasY, -250, 1e-9);
    });

    test('拖拽起点偏移恰为 0 时不被误判为未初始化', () => {
        const drag = createDragRecorder();
        const fixture = createCompareFixture({ getDrawMode: () => 'move' });
        const { right } = makePanePair(fixture, {
            rightOverrides: { createDragSource: drag.factory },
        });
        // root 顶部留 100 偏移，让后续指针 client 坐标保持正数（root 坐标可为负）
        const root = { left: 0, top: 100, width: 1600, height: 600 };
        fixture.domElements.compareView._rect = root;
        fixture.domElements.comparePaneRight._rect = { left: 800, top: 100, width: 800, height: 600 };
        right.load_image('blob:right');
        // 放大到 2，canvas 左上角置于右窗格左上角（clamp 合法边界）：root 坐标 (800, 0)
        right.view.scale = 2;
        right.view.canvasX = 800;
        right.view.canvasY = 0;
        right.attach_input();
        const rightDrag = drag.sources[0];
        rightDrag.onDragStarted();
        // 第一帧 root 坐标 (800,0)（client 800,100）→ 起点偏移 (0,0)（旧实现用 0 值哨兵会误判）
        rightDrag.onDragDelta({ position: { x: 800, y: 100 } });
        approx(right.view.canvasX, 800);
        approx(right.view.canvasY, 0);
        // 第二帧移到 root (760,-50)（client 760,50）→ 应真实平移 (-40,-50)，仍在覆盖范围内
        rightDrag.onDragDelta({ position: { x: 760, y: 50 } });
        approx(right.view.canvasX, 760);
        approx(right.view.canvasY, -50);
    });
});

/** 独立复刻单图主路径 main_render_image_centered 的图片摆位公式（不含取整），用于一致性对照 */
function mainImageLayout(naturalWidth, naturalHeight, cfg) {
    const canvasW = Number(cfg.canvasW);
    const canvasH = Number(cfg.canvasH);
    const baseW = Number(cfg.screenW);
    const baseH = Number(cfg.screenH);
    const imgRatio = naturalWidth / naturalHeight;
    const baseRatio = baseW / baseH;
    let drawW;
    let drawH;
    if (imgRatio > baseRatio) {
        drawW = baseW;
        drawH = baseW / imgRatio;
    } else {
        drawH = baseH;
        drawW = baseH * imgRatio;
    }
    return {
        left: Math.round((canvasW - Math.round(drawW)) / 2),
        top: Math.round((canvasH - Math.round(drawH)) / 2),
        width: Math.round(drawW),
        height: Math.round(drawH),
    };
}

describe('真实比例 1x 居中与全窗格可批注（1600×900 屏 / 3200×1800 画布 / 800×900 窗格）', () => {
    function makeRealConfig(over = {}) {
        return Object.assign({
            canvasW: 3200, canvasH: 1800,
            screenW: 1600, screenH: 900,
            dprLimit: 2, baseDpr: 1,
            penColor: '#ff0000', penWidth: 5, eraserSize: 15,
            minScale: 0.5, maxScale: 3, maxScaleImage: 4,
            annotationBackend: 'canvas2d',
        }, over);
    }

    function assertCoversPane(view, paneOffset, vw, vh, label = '') {
        const sw = view.canvasW * view.scale;
        const sh = view.canvasH * view.scale;
        assert.ok(view.canvasX <= paneOffset.x + 1e-9,
            `${label} 左不露白: canvasX=${view.canvasX}`);
        assert.ok(view.canvasX + sw >= paneOffset.x + vw - 1e-9,
            `${label} 右不露白: right=${view.canvasX + sw}`);
        assert.ok(view.canvasY <= paneOffset.y + 1e-9,
            `${label} 上不露白: canvasY=${view.canvasY}`);
        assert.ok(view.canvasY + sh >= paneOffset.y + vh - 1e-9,
            `${label} 下不露白: bottom=${view.canvasY + sh}`);
    }

    test('1x 居中：四角/上下区域识别为画布内并成功落笔', () => {
        const cfg = makeRealConfig();
        const fixture = createCompareFixture({ getConfig: () => cfg });
        const dom = fixture.domElements;
        dom.compareView._rect = { left: 0, top: 0, width: 1600, height: 900 };
        dom.comparePaneLeft._rect = { left: 0, top: 0, width: 800, height: 900 };
        const pane = makePane(fixture, { root: dom.compareView });
        pane.load_image('blob:left');
        // 1x 居中（主路径同款）：canvasX = (800-3200)/2 = -1200，canvasY = (900-1800)/2 = -450
        approx(pane.view.scale, 1, 1e-9);
        approx(pane.view.canvasX, -1200, 1e-9);
        approx(pane.view.canvasY, -450, 1e-9);
        // 真实浏览器 wrapper 随 transform 后的 rect：left = pane.left + localX
        const wrapper = dom.comparePaneLeftWrapper;
        const t = parseTransform(wrapper.style.transform);
        assert.ok(t, 'wrapper 1x 居中 transform 已应用');
        approx(t.x, -1200, 1e-9);
        approx(t.y, -450, 1e-9);
        approx(t.scale, 1, 1e-9);
        wrapper._rect = {
            left: t.x,
            top: t.y,
            width: pane.view.canvasW * pane.view.scale,
            height: pane.view.canvasH * pane.view.scale,
        };
        pane.attach_input();
        const input = fixture.inputs.instances[0];
        // 窗格四角 + 上下边缘：画布大于窗格，全部落在画布内
        const probes = [
            { cx: 799, cy: 0.5, ex: 799 + 1200, ey: 0.5 + 450 },
            { cx: 0.5, cy: 0.5, ex: 0.5 + 1200, ey: 0.5 + 450 },
            { cx: 799, cy: 899.5, ex: 799 + 1200, ey: 899.5 + 450 },
            { cx: 0.5, cy: 899.5, ex: 0.5 + 1200, ey: 899.5 + 450 },
            { cx: 400, cy: 20, ex: 400 + 1200, ey: 20 + 450 },
            { cx: 400, cy: 880, ex: 400 + 1200, ey: 880 + 450 },
        ];
        probes.forEach((p, i) => {
            input.emit('inputDown', { id: i + 1, position: { x: p.cx, y: p.cy } });
            input.emit('inputUp', { id: i + 1, position: { x: p.cx, y: p.cy } });
            const pt = pane.history.strokes[i].points[0];
            approx(pt.fromX, p.ex, 1e-6, `探针 ${i} x`);
            approx(pt.fromY, p.ey, 1e-6, `探针 ${i} y`);
            assert.ok(pt.fromX >= 0 && pt.fromX <= 3200, `探针 ${i} x 在画布内`);
            assert.ok(pt.fromY >= 0 && pt.fromY <= 1800, `探针 ${i} y 在画布内`);
        });
        assert.equal(pane.stroke_count, probes.length, '整个可见窗格（含四角与上下边缘）全部可批注');
    });

    test('图片布局与主路径 main_render_image_centered 一致（screen 基准与默认回退）', () => {
        // 16:9 图 + screen 1600×900 + canvas 3200×1800
        const cfgNormal = makeRealConfig();
        const fxNormal = createCompareFixture({ getConfig: () => cfgNormal });
        const imgN = fxNormal.domElements.comparePaneLeftImage;
        imgN.naturalWidth = 1600;
        imgN.naturalHeight = 900;
        imgN.complete = true;
        const paneN = makePane(fxNormal);
        paneN.load_image('blob:normal');
        const expectedN = mainImageLayout(1600, 900, cfgNormal);
        assert.deepEqual(paneN.image_rect(), expectedN);
        assert.deepEqual(paneN.image_rect(), { left: 800, top: 450, width: 1600, height: 900 },
            '主路径语义：图 1600×900 位于 3200×1800 画布中央');
        // 1x 居中后（窗格 800×600、画布 3200×1800）：canvasX=(800-3200)/2=-1200，
        // canvasY=(600-1800)/2=-600；图片中心（=画布中心）对准窗格中心，
        // 图片 1600×900 宽于窗格 800、高于窗格 600，四边溢出被裁剪（与主路径同语义）
        const scaleN = 1;
        const wrapperLeftN = -1200;
        const imgScreenLeft = wrapperLeftN + 800 * scaleN;   // -400
        const imgScreenTop = -600 + 450 * scaleN;            // -150
        assert.ok(Math.abs((imgScreenLeft + 1600 * scaleN / 2) - 400) < 1e-9,
            '图片横向中心对准窗格中心（与主路径 1x 居中语义一致）');
        assert.ok(Math.abs((imgScreenTop + 900 * scaleN / 2) - 300) < 1e-9,
            '图片纵向中心对准窗格中心');

        // 4:3 图（1200×900）：按高度铺满 base 1600×900，宽度 1200，居中
        const fxRatio = createCompareFixture({ getConfig: () => cfgNormal });
        const imgR = fxRatio.domElements.comparePaneLeftImage;
        imgR.naturalWidth = 1200;
        imgR.naturalHeight = 900;
        imgR.complete = true;
        const paneR = makePane(fxRatio);
        paneR.load_image('blob:4x3');
        assert.deepEqual(paneR.image_rect(), mainImageLayout(1200, 900, cfgNormal));
        assert.deepEqual(paneR.image_rect(), { left: 1000, top: 450, width: 1200, height: 900 });

        // 默认配置无 screenW/H：回退 canvasW/H（旧 fixture 兼容）
        const fxDefault = createCompareFixture();
        const imgD = fxDefault.domElements.comparePaneLeftImage;
        imgD.naturalWidth = 1000;
        imgD.naturalHeight = 600;
        imgD.complete = true;
        const paneD = makePane(fxDefault);
        paneD.load_image('blob:fallback');
        assert.deepEqual(paneD.image_rect(), { left: 0, top: 0, width: 1000, height: 600 });
    });

    test('wheel / pinch 缩放后 view 始终覆盖窗格（clamp 生效且不露空白）', () => {
        const cfg = makeRealConfig();
        const fixture = createCompareFixture({ getConfig: () => cfg });
        const dom = fixture.domElements;
        dom.compareView._rect = { left: 0, top: 0, width: 1600, height: 900 };
        dom.comparePaneLeft._rect = { left: 0, top: 0, width: 800, height: 900 };
        const pinch = createPinchRecorder({ setPointerFilter() {} });
        const pane = makePane(fixture, {
            root: dom.compareView,
            createPinchSource: pinch.factory,
        });
        pane.load_image('blob:left');
        pane.attach_input();
        const el = dom.comparePaneLeft;
        // 放大到上限附近再缩小回下限：每一步都必须覆盖窗格
        for (let i = 0; i < 35; i += 1) {
            el.emit('wheel', makeWheelEv({ deltaY: -100, clientX: 10, clientY: 10 }));
            assertCoversPane(pane.view, { x: 0, y: 0 }, 800, 900, `wheel 放大 ${i}`);
        }
        approx(pane.view.scale, 4, 1e-9);
        for (let i = 0; i < 50; i += 1) {
            el.emit('wheel', makeWheelEv({ deltaY: 100, clientX: 799, clientY: 899 }));
            assertCoversPane(pane.view, { x: 0, y: 0 }, 800, 900, `wheel 缩小 ${i}`);
        }
        approx(pane.view.scale, 0.5, 1e-9, 'wheel 缩小下限为 minScale 0.5');
        // V2 pinch 继续缩小不得低于 cover，且仍覆盖
        const src = pinch.sources[0];
        src.onPinchStarted({ centerX: 400, centerY: 450 });
        src.onPinchDelta({ scale: 0.5, centerX: 400, centerY: 450 });
        approx(pane.view.scale, 0.5, 1e-9, 'pinch 缩小下限同样为 minScale');
        assertCoversPane(pane.view, { x: 0, y: 0 }, 800, 900, 'pinch 缩小后');
        // 结束本次会话（贴墙时阻尼器累积反向余量），新会话从当前 cover 起点放大，
        // 同时把中点拖到角落（试图平移露白）→ clamp 仍覆盖
        src.onPinchCompleted();
        src.onPinchStarted({ centerX: 400, centerY: 450 });
        src.onPinchDelta({ scale: 2, centerX: 0, centerY: 0 });
        approx(pane.view.scale, 1, 1e-9);
        assertCoversPane(pane.view, { x: 0, y: 0 }, 800, 900, 'pinch 放大后');
        src.onPinchDelta({ scale: 1, centerX: 1000, centerY: 1200 });
        assertCoversPane(pane.view, { x: 0, y: 0 }, 800, 900, 'pinch 平移后');
    });

    test('V1 pinch 缩小被 minScale 下限夹紧；drag 平移被夹紧不露空白', () => {
        const cfg = makeRealConfig();
        const drag = createDragRecorder();
        const fixture = createCompareFixture({ getConfig: () => cfg, getDrawMode: () => 'move' });
        const dom = fixture.domElements;
        dom.compareView._rect = { left: 0, top: 0, width: 1600, height: 900 };
        dom.comparePaneLeft._rect = { left: 0, top: 0, width: 800, height: 900 };
        const pinch = createPinchRecorder();
        const pane = makePane(fixture, {
            root: dom.compareView,
            createDragSource: drag.factory,
            createPinchSource: pinch.factory,
        });
        pane.load_image('blob:left');
        pane.attach_input();
        const src = pinch.sources[0];
        src.onPinchStarted({ centerX: 400, centerY: 450 });
        src.onPinchDelta({ scale: 0.2, centerX: 400, centerY: 450 });
        approx(pane.view.scale, 0.5, 1e-9, 'V1 低于下限被夹紧');
        assertCoversPane(pane.view, { x: 0, y: 0 }, 800, 900, 'V1 夹紧后');
        src.onPinchDelta({ scale: 2, centerX: 400, centerY: 450 });
        approx(pane.view.scale, 1, 1e-9);
        assertCoversPane(pane.view, { x: 0, y: 0 }, 800, 900, 'V1 放大到 1');
        src.onPinchCompleted();

        // 拖拽：往右下推试图露白 → 夹在上/左边界；往左上推 → 夹在右下覆盖边界
        const dragSrc = drag.sources[0];
        dragSrc.onDragStarted();
        dragSrc.onDragDelta({ position: { x: 400, y: 450 } });
        dragSrc.onDragDelta({ position: { x: 2000, y: 1800 } });
        assertCoversPane(pane.view, { x: 0, y: 0 }, 800, 900, 'drag 推向右下');
        // scale=1：显示 3200×1800，覆盖范围 x∈[-2400,0], y∈[-900,0]
        approx(pane.view.canvasX, 0, 1e-9);
        approx(pane.view.canvasY, 0, 1e-9);
        dragSrc.onDragDelta({ position: { x: -3000, y: -2500 } });
        assertCoversPane(pane.view, { x: 0, y: 0 }, 800, 900, 'drag 推向左上');
        approx(pane.view.canvasX, -2400, 1e-9);
        approx(pane.view.canvasY, -900, 1e-9);
        dragSrc.onDragCompleted();
    });

    test('handle_resize：缩放不变仅夹紧平移；两窗格独立；配置画布变化同步 wrapper', () => {
        const cfg = makeRealConfig();
        const fixture = createCompareFixture({ getConfig: () => cfg });
        const dom = fixture.domElements;
        dom.compareView._rect = { left: 0, top: 0, width: 1600, height: 900 };
        dom.comparePaneLeft._rect = { left: 0, top: 0, width: 800, height: 900 };
        dom.comparePaneRight._rect = { left: 800, top: 0, width: 800, height: 900 };
        const { left, right } = makePanePair(fixture, {
            root: dom.compareView,
            left: dom.comparePaneLeft._rect,
            right: dom.comparePaneRight._rect,
        });
        left.load_image('blob:left');
        right.load_image('blob:right');
        // 1x 居中：左 canvasX=(800-3200)/2=-1200，右 canvasX=800+(800-3200)/2=-400
        approx(left.view.scale, 1, 1e-9);
        approx(right.view.scale, 1, 1e-9);
        approx(right.view.canvasX, -400, 1e-9);
        const rightViewBefore = JSON.stringify(right.view);

        // 左窗格变大到 1600×1350：scale 不变；画布显示 3200×1800 仍覆盖窗格 → view 不变
        dom.comparePaneLeft._rect = { left: 0, top: 0, width: 1600, height: 1350 };
        left.handle_resize();
        approx(left.view.scale, 1, 1e-9, 'scale 不随布局变化');
        approx(left.view.canvasX, -1200, 1e-9);
        approx(left.view.canvasY, -450, 1e-9);
        assertCoversPane(left.view, { x: 0, y: 0 }, 1600, 1350, 'handle_resize 左窗格');
        assert.equal(JSON.stringify(right.view), rightViewBefore, '右窗格完全独立不变');

        // 主路径 resize 后配置变化：画布 3840×2160、屏 1920×1080；左窗格改 1920×1080
        cfg.screenW = 1920;
        cfg.screenH = 1080;
        cfg.canvasW = 3840;
        cfg.canvasH = 2160;
        dom.compareView._rect = { left: 0, top: 0, width: 1920, height: 1080 };
        dom.comparePaneLeft._rect = { left: 0, top: 0, width: 1920, height: 1080 };
        left.handle_resize();
        assert.equal(left.view.canvasW, 3840);
        assert.equal(left.view.canvasH, 2160);
        assert.equal(dom.comparePaneLeftWrapper.style.width, '3840px');
        assert.equal(dom.comparePaneLeftWrapper.style.height, '2160px');
        assert.ok(left.view.scale >= Math.max(1920 / 3840, 1080 / 2160) - 1e-9);
        assertCoversPane(left.view, { x: 0, y: 0 }, 1920, 1080, '配置变化后左窗格');
        assert.equal(JSON.stringify(right.view), rightViewBefore, '配置变化只作用于被调用的窗格');
    });
});

describe('窗格笔迹播种与默认视图缩放（分屏前笔迹带入）', () => {
    test('import_strokes：既有笔迹进窗格历史，seededFromRecord 置位并随快照带出', () => {
        const fixture = createCompareFixture();
        const pane = makePane(fixture);
        fixture.domElements.comparePaneLeft._rect = DEFAULT_LEFT;
        pane.load_image('blob:seed');
        assert.equal(pane.snapshot().seededFromRecord, false, '未播种前为 false');
        const seeded = [{ type: 'draw', points: [[1, 2]] }, { type: 'draw', points: [[3, 4]] }];
        const n = pane.import_strokes(seeded);
        assert.equal(n, 2, '导入 2 笔');
        assert.equal(pane.snapshot().strokes.length, 2, '窗格历史含播种笔迹');
        assert.equal(pane.snapshot().seededFromRecord, true, '播种标记置位');
        assert.equal(pane.snapshot().strokes[0], seeded[0], '元素引用保持');
        // 重复 load_image（重新打开语义）重置播种标记
        pane.load_image('blob:seed2');
        assert.equal(pane.snapshot().strokes.length, 0, '换图清空');
        assert.equal(pane.snapshot().seededFromRecord, false, '标记重置');
    });

    test('import_strokes：空数组/非数组/销毁后为幂等 no-op', () => {
        const fixture = createCompareFixture();
        const pane = makePane(fixture);
        assert.equal(pane.import_strokes([]), 0);
        assert.equal(pane.import_strokes(null), 0);
        pane.load_image('blob:x');
        assert.equal(pane.import_strokes([{ type: 'draw' }, null]), 1, 'null 元素跳过');
        pane.destroy();
        assert.equal(pane.import_strokes([{ type: 'draw' }]), 0, '销毁后 no-op');
    });

    test('defaultViewScale：视图按注入倍数缩放并居中（0.5 = 主画布默认缩放的一半）', () => {
        const fixture = createCompareFixture();
        fixture.domElements.comparePaneLeft._rect = DEFAULT_LEFT;
        const pane = makePane(fixture, { defaultViewScale: 0.5 });
        pane.load_image('blob:v');
        // 窗格 800×600、画布 1000×600：0.5x 显示 500×300，居中
        approx(pane.view.scale, 0.5, 1e-9);
        approx(pane.view.canvasX, (800 - 1000 * 0.5) / 2, 1e-9);
        approx(pane.view.canvasY, (600 - 600 * 0.5) / 2, 1e-9);
    });

    test('defaultViewScale 缺省回退 1（旧行为兼容）', () => {
        const fixture = createCompareFixture();
        fixture.domElements.comparePaneLeft._rect = DEFAULT_LEFT;
        const pane = makePane(fixture);
        pane.load_image('blob:v');
        approx(pane.view.scale, 1, 1e-9);
    });
});
