import { test, describe } from 'node:test';
import assert from 'node:assert/strict';
import {
    DEFAULT_CORNERS,
    pointer_to_norm,
    corners_to_svg,
    create_trapezoid_calibration,
} from '../../src/modules/camera/trapezoid-calibration.js';

function makeEl(extra = {}) {
    const attrs = {};
    const listeners = {};
    return {
        style: {},
        dataset: {},
        hidden: false,
        classList: { add() {}, remove() {} },
        setAttribute(k, v) { attrs[k] = v; },
        getAttribute(k) { return attrs[k]; },
        addEventListener(t, fn) { (listeners[t] ||= []).push(fn); },
        removeEventListener(t, fn) { listeners[t] = (listeners[t] || []).filter(f => f !== fn); },
        dispatch(t, e = {}) { (listeners[t] || []).forEach(fn => fn(e)); },
        getBoundingClientRect() { return { left: 0, top: 0, width: 1000, height: 1000 }; },
        ...extra,
    };
}

describe('梯形校正向导', () => {
    test('屏幕坐标换算为归一化并钳制到画面内', () => {
        const rect = { left: 100, top: 50, width: 400, height: 200 };
        assert.deepEqual(pointer_to_norm(rect, 300, 150), [0.5, 0.5]);
        assert.deepEqual(pointer_to_norm(rect, 0, 0), [0, 0]);
        assert.deepEqual(pointer_to_norm(rect, 999, 999), [1, 1]);
        assert.equal(pointer_to_norm(null, 0, 0), null);
        assert.equal(pointer_to_norm({ left: 0, top: 0, width: 0, height: 0 }, 0, 0), null);
    });

    test('默认四角生成 SVG 多边形、手柄与网格中点', () => {
        const g = corners_to_svg(DEFAULT_CORNERS);
        assert.equal(g.points, '100.0,100.0 900.0,100.0 900.0,900.0 100.0,900.0');
        assert.equal(g.handles.length, 4);
        assert.deepEqual(g.handles[2], { cx: 900, cy: 900 });
        assert.equal(g.gridH, 500);
        assert.equal(g.gridV, 500);
    });

    test('打开→拖动→应用只发一次结束标定命令且不重复获取流', async () => {
        const dom = {
            overlay: makeEl({ hidden: true }),
            stage: makeEl(),
            video: makeEl({ videoWidth: 1920, videoHeight: 1080, play: async () => {} }),
            guides: makeEl(),
            polygon: makeEl(),
            gridH: makeEl(),
            gridV: makeEl(),
            handles: [0, 1, 2, 3].map(() => makeEl()),
            applyBtn: makeEl(),
            cancelBtn: makeEl(),
            resetBtn: makeEl(),
        };
        const invoked = [];
        let applied = null;
        const calibration = create_trapezoid_calibration({
            dom,
            getStream: () => ({ id: 'reused-stream' }),
            getInitialCorners: () => null,
            invoke: async (cmd) => { invoked.push(cmd); },
            onApply: async (payload) => { applied = payload; },
        });
        await calibration.open();
        assert.equal(dom.overlay.hidden, false);
        assert.equal(dom.video.srcObject.id, 'reused-stream');
        assert.deepEqual(invoked, ['camera_calibrate_prepare']);

        calibration.setCorner(0, 0.2, 0.15);
        assert.deepEqual(calibration.getCorners()[0], [0.2, 0.15]);
        assert.ok(dom.polygon.getAttribute('points').startsWith('200.0,150.0'));

        const ok = await calibration.apply();
        assert.equal(ok, true);
        assert.deepEqual(applied.corners[0], [0.2, 0.15]);
        assert.equal(dom.overlay.hidden, true);
        assert.equal(dom.video.srcObject, null);
        assert.deepEqual(invoked, ['camera_calibrate_prepare', 'camera_calibrate_finish']);
        assert.equal(calibration.isOpen(), false);
    });
});

describe('梯形校正向导自动识别', () => {
    const AUTO_CORNERS = [[0.18, 0.20], [0.82, 0.22], [0.80, 0.80], [0.17, 0.78]];

    function makeDeps(overrides = {}) {
        const dom = {
            overlay: makeEl({ hidden: true }),
            stage: makeEl(),
            video: makeEl({ videoWidth: 1920, videoHeight: 1440, play: async () => {} }),
            guides: makeEl(),
            polygon: makeEl(),
            gridH: makeEl(),
            gridV: makeEl(),
            handles: [0, 1, 2, 3].map(() => makeEl()),
            applyBtn: makeEl(),
            cancelBtn: makeEl(),
            resetBtn: makeEl(),
            autoBtn: makeEl(),
            statusEl: makeEl(),
        };
        const invoked = [];
        let applied = null;
        const deps = {
            dom,
            getStream: () => ({ id: 'reused-stream' }),
            getInitialCorners: () => null,
            invoke: async (cmd) => { invoked.push(cmd); },
            onApply: async (payload) => { applied = payload; },
            getModel: () => 'SC07E',
            loadTemplates: async () => ({ 'SC07E/res': {} }),
            captureFrame: () => ({ width: 960, height: 720, data: new Uint8Array(960 * 720) }),
            detectCorners: () => ({ corners: AUTO_CORNERS, confidence: 0.9, variant: 'SC07E/res' }),
            ...overrides,
        };
        return { dom, deps, invoked, getApplied: () => applied };
    }

    test('点击自动识别按钮回填四角并更新状态，只发一次 HID 标定命令', async () => {
        const { dom, deps, invoked } = makeDeps();
        let seenOpts = null;
        deps.detectCorners = (frame, templates, opts) => {
            seenOpts = opts;
            return { corners: AUTO_CORNERS, confidence: 0.9 };
        };
        const calibration = create_trapezoid_calibration(deps);
        await calibration.open();
        assert.deepEqual(invoked, ['camera_calibrate_prepare']);
        dom.autoBtn.dispatch('click');
        // 等待异步 autoDetect 完成
        for (let i = 0; i < 20 && dom.statusEl.textContent !== 'success'; i++) {
            await new Promise(r => setTimeout(r, 5));
        }
        assert.equal(dom.statusEl.textContent, 'success');
        assert.equal(dom.statusEl.className, 'trapezoid-status status-ok');
        assert.equal(seenOpts.model, 'SC07E');
        assert.deepEqual(calibration.getCorners(), AUTO_CORNERS);
        assert.ok(dom.polygon.getAttribute('points').startsWith('180.0,200.0'));
        assert.equal(dom.autoBtn.disabled, false);
        await calibration.close();
        assert.deepEqual(invoked, ['camera_calibrate_prepare', 'camera_calibrate_finish']);
    });

    test('一键自动校正成功时停留向导显示结果，不自动保存，由用户确认后应用', async () => {
        const { dom, deps, invoked, getApplied } = makeDeps();
        const calibration = create_trapezoid_calibration(deps);
        const ok = await calibration.autoCalibrate();
        assert.equal(ok, true);
        assert.equal(calibration.isOpen(), true, '识别成功后向导保持打开，显示校正结果');
        assert.equal(dom.overlay.hidden, false);
        assert.equal(dom.statusEl.textContent, 'success');
        assert.equal(dom.statusEl.className, 'trapezoid-status status-ok');
        assert.deepEqual(calibration.getCorners(), AUTO_CORNERS);
        assert.equal(getApplied(), null, '不得未经用户确认自动保存');
        assert.deepEqual(invoked, ['camera_calibrate_prepare'], '标定态保持，等待用户保存或取消');
        // 用户确认后保存并退出标定态
        dom.applyBtn.dispatch('click');
        for (let i = 0; i < 20 && calibration.isOpen(); i++) {
            await new Promise(r => setTimeout(r, 5));
        }
        assert.deepEqual(getApplied().corners, AUTO_CORNERS);
        assert.equal(calibration.isOpen(), false);
        assert.deepEqual(invoked, ['camera_calibrate_prepare', 'camera_calibrate_finish']);
    });

    test('识别失败时保留手动向导且不应用，状态提示 failed', async () => {
        const { dom, deps, getApplied } = makeDeps({ detectCorners: () => null });
        const calibration = create_trapezoid_calibration(deps);
        const ok = await calibration.autoCalibrate();
        assert.equal(ok, false);
        assert.equal(calibration.isOpen(), true);
        assert.equal(getApplied(), null);
        assert.equal(dom.statusEl.textContent, 'failed');
        assert.equal(dom.statusEl.className, 'trapezoid-status status-error');
        assert.equal(dom.autoBtn.disabled, false);
        await calibration.close();
    });

    test('识别过程中舞台与状态行带 detecting 动效类，结束后移除', async () => {
        // 模板加载是真实流程里最慢的一段（首次需 fetch + 解码 20 张 JPG），
        // 用它制造耗时窗口来观察 detecting 动效类
        const { dom, deps } = makeDeps({
            loadTemplates: async () => {
                await new Promise(r => setTimeout(r, 30));
                return { 'SC07E/res': {} };
            },
        });
        // makeEl 的 classList 为空实现，这里替换为记录型以断言动效类的增删
        const stageOps = [];
        dom.stage.classList = {
            add: (c) => stageOps.push(`+${c}`),
            remove: (c) => stageOps.push(`-${c}`),
        };
        const calibration = create_trapezoid_calibration(deps);
        const detecting = calibration.autoCalibrate();
        await new Promise(r => setTimeout(r, 5));
        assert.ok(stageOps.includes('+detecting'), '识别开始应给舞台加 detecting 类');
        assert.equal(dom.statusEl.className, 'trapezoid-status status-detecting');
        await detecting;
        assert.ok(stageOps.includes('-detecting'), '识别结束应移除 detecting 类');
        assert.equal(dom.statusEl.className, 'trapezoid-status status-ok');
        await calibration.close();
    });

    test('模板加载失败时静默降级为失败状态，不抛异常', async () => {
        const { dom, deps } = makeDeps({ loadTemplates: async () => { throw new Error('network'); } });
        const calibration = create_trapezoid_calibration(deps);
        await calibration.open();
        dom.autoBtn.dispatch('click');
        for (let i = 0; i < 20 && dom.statusEl.textContent !== 'failed'; i++) {
            await new Promise(r => setTimeout(r, 5));
        }
        assert.equal(dom.statusEl.textContent, 'failed');
        assert.equal(dom.autoBtn.disabled, false);
        await calibration.close();
    });
});
