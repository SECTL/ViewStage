/**
 * tests/blackboard/blackboard-toolbar-events.test.js
 *
 * 回归：黑板模块惰性加载时，工具栏事件（#bbClose 等）必须由 init() 绑定。
 *
 * 背景（本测试守护的 bug）：main.js 的 main_setup_all_events() 只在
 * `window.blackboardManager` 已存在时调用 setup_toolbar_events()；而黑板模块现在
 * 是首次点击 #btnBlackboard 时才 import + init()，启动时 manager 不存在，该守卫
 * 永远不成立。旧实现里 init() 不绑定工具栏事件 → #bbClose 上没有 click 监听，
 * 点击无法关闭黑板（ui-sweep blackboard-close 步骤 open 恒为 true）。
 *
 * 覆盖：
 *   1. init() 绑定工具栏事件（根因）；
 *   2. setup_toolbar_events() 幂等（init() 与 main.js 双路径不会重复绑定）；
 *   3. #bbClose 的 click 监听确实调用 close()。
 */

import { test, describe, beforeEach, afterEach } from 'node:test';
import assert from 'node:assert/strict';

import './blackboard-browser-stub.js'; // 必须先于业务模块求值
import { makeElement } from './blackboard-browser-stub.js';
import blackboardManager from '../../src/modules/blackboard/blackboard.js';

const bb = blackboardManager;

/** 可记录监听的元素替身（makeElement 的 addEventListener 默认是空实现） */
function makeRecordingElement(tag = 'button') {
    const el = makeElement(tag);
    el.listeners = new Map();
    el.addEventListener = (type, fn) => {
        if (!el.listeners.has(type)) el.listeners.set(type, []);
        el.listeners.get(type).push(fn);
    };
    el.removeEventListener = (type, fn) => {
        const list = el.listeners.get(type);
        if (!list) return;
        const i = list.indexOf(fn);
        if (i >= 0) list.splice(i, 1);
    };
    el.fire = (type) => {
        for (const fn of [...(el.listeners.get(type) || [])]) fn({ type, preventDefault() {} });
    };
    return el;
}

let elements;
let saved;

beforeEach(() => {
    elements = {
        bbClose: makeRecordingElement(),
        bbUndo: makeRecordingElement(),
        bbPagePrev: makeRecordingElement(),
        bbPageNext: makeRecordingElement(),
        bbPageAdd: makeRecordingElement(),
    };
    saved = {
        getElementById: document.getElementById,
        querySelectorAll: document.querySelectorAll,
        dom: window.dom,
        drawConfig: window.DRAW_CONFIG,
    };
    document.getElementById = (id) => elements[id] || null;
    document.querySelectorAll = () => [];
    window.dom = {
        blackboardPanel: makeElement('div'),
        blackboardCanvasWrap: makeElement('div'),
        blackboardCanvas: makeElement('canvas'),
        canvasContainer: makeElement('div'),
        btnUndo: null,
        ...elements,
    };
    window.DRAW_CONFIG = { canvasW: 800, canvasH: 600, dpr: 1, annotationBackend: 'canvas2d' };
    bb._toolbar_events_bound = false;
});

afterEach(() => {
    document.getElementById = saved.getElementById;
    document.querySelectorAll = saved.querySelectorAll;
    window.dom = saved.dom;
    window.DRAW_CONFIG = saved.drawConfig;
    bb._toolbar_events_bound = false;
    bb.is_open = false;
});

describe('工具栏事件绑定（惰性加载回归）', () => {
    test('init() 为 #bbClose 绑定 click 监听', () => {
        const savedAdd = window.addEventListener;
        const savedRemove = window.removeEventListener;
        window.addEventListener = () => {};
        window.removeEventListener = () => {};
        bb.bb_wrapper = null;
        bb.drawing_engine = null;
        try {
            bb.init(makeElement('div'));
        } finally {
            window.addEventListener = savedAdd;
            window.removeEventListener = savedRemove;
        }

        assert.equal(
            elements.bbClose.listeners.get('click')?.length, 1,
            'init() 必须绑定工具栏事件（惰性加载后没有别的绑定路径）'
        );

        // 清理 init() 产生的全局副作用
        bb._input_source?.detach();
        bb._input_source = null;
        bb._pinch_source?.destroy?.();
        bb._pinch_source = null;
        bb.page_manager.destroy();
        bb.bb_wrapper = null;
        bb.drawing_engine = null;
    });

    test('setup_toolbar_events() 幂等：init() 与 main.js 双路径只绑定一次', () => {
        bb.setup_toolbar_events();
        bb.setup_toolbar_events();
        bb.setup_toolbar_events();

        assert.equal(elements.bbClose.listeners.get('click')?.length, 1);
        assert.equal(elements.bbUndo.listeners.get('click')?.length, 1);
        assert.equal(elements.bbPagePrev.listeners.get('click')?.length, 1);
    });

    test('#bbClose 的 click 监听调用 close()', () => {
        bb.setup_toolbar_events();
        let calls = 0;
        const origClose = bb.close;
        bb.close = () => { calls += 1; };
        try {
            elements.bbClose.fire('click');
        } finally {
            bb.close = origClose;
        }
        assert.equal(calls, 1, '点击 #bbClose 必须触发一次 close()');
    });
});
