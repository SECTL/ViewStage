/**
 * gesture/input-source.js — 统一输入抽象层单元测试（PointerEvent 路径 + Touch 降级路径）
 */
import { test, describe, beforeEach } from 'node:test';
import assert from 'node:assert/strict';
import { installBrowserEnv } from '../helpers/env.js';
import { InputSource } from '../../src/modules/gesture/input-source.js';
import { DeviceType, DeviceButton, VirtualDeviceType } from '../../src/modules/gesture/types.js';

installBrowserEnv();

/** 可编程触发的假 DOM 元素 */
function createFakeElement() {
    const listeners = new Map();
    return {
        listeners,
        addEventListener(type, fn) {
            if (!listeners.has(type)) listeners.set(type, []);
            listeners.get(type).push(fn);
        },
        removeEventListener(type, fn) {
            const list = listeners.get(type) || [];
            const idx = list.indexOf(fn);
            if (idx !== -1) list.splice(idx, 1);
        },
        getBoundingClientRect: () => ({ left: 100, top: 50, width: 800, height: 600 }),
        fire(type, event) {
            for (const fn of listeners.get(type) || []) fn(event);
        },
        setPointerCapture() {},
    };
}

function pointerEvent(overrides = {}) {
    return {
        pointerId: 1,
        pointerType: 'touch',
        clientX: 0,
        clientY: 0,
        button: 0,
        buttons: 1,
        preventDefault() {},
        currentTarget: null,
        target: { setPointerCapture() {} },
        ...overrides,
    };
}

function setupRecorder(input) {
    const log = [];
    for (const name of ['inputStarting', 'inputStarted', 'inputDown', 'inputMove', 'inputUp', 'inputHover', 'inputCompleted']) {
        input.on(name, (ev) => log.push({ name, ev }));
    }
    return log;
}

describe('InputSource — attach/detach（PointerEvent 路径）', () => {
    test('attach 注册 5 类指针监听', () => {
        const el = createFakeElement();
        const input = new InputSource(el);
        input.attach();
        for (const type of ['pointerdown', 'pointermove', 'pointerup', 'pointercancel', 'lostpointercapture']) {
            assert.equal((el.listeners.get(type) || []).length, 1, `${type} 应注册 1 个监听`);
        }
        input.detach();
        for (const type of ['pointerdown', 'pointermove', 'pointerup', 'pointercancel', 'lostpointercapture']) {
            assert.equal((el.listeners.get(type) || []).length, 0, `${type} 应被移除`);
        }
    });

    test('未知 options 被忽略（原 usePreview 分支已移除：两个分支原本完全相同）', () => {
        const el1 = createFakeElement();
        const el2 = createFakeElement();
        new InputSource(el1).attach();
        new InputSource(el2, { usePreview: true }).attach();
        assert.deepEqual([...el1.listeners.keys()].sort(), [...el2.listeners.keys()].sort());
        assert.ok(el1.listeners.get('pointerdown'));
    });
});

describe('InputSource — 指针生命周期', () => {
    test('down 序列：inputStarting → inputStarted → inputDown', () => {
        const el = createFakeElement();
        const input = new InputSource(el);
        const log = setupRecorder(input);
        input.attach();
        el.fire('pointerdown', pointerEvent({ pointerId: 7, clientX: 10, clientY: 20 }));
        assert.deepEqual(log.map(l => l.name), ['inputStarting', 'inputStarted', 'inputDown']);
        assert.equal(log[0].ev.id, 7);
        assert.equal(log[0].ev.type, DeviceType.Touch);
        assert.equal(input.activeCount, 1);
        assert.equal(input.activeEvents[0].id, 7);
        assert.deepEqual(input.activeEvents[0].position, { x: 10, y: 20 });
        assert.equal(input.activeEvents[0].virtualType, VirtualDeviceType.Device);
    });

    test('move 就地更新位置并发出同一事件对象（缓存复用，消费者不得持有引用）', () => {
        const el = createFakeElement();
        const input = new InputSource(el);
        const log = setupRecorder(input);
        input.attach();
        el.fire('pointerdown', pointerEvent({ pointerId: 1, clientX: 0, clientY: 0 }));
        const downEv = log[2].ev;
        el.fire('pointermove', pointerEvent({ pointerId: 1, clientX: 30, clientY: 40 }));
        assert.equal(log.length, 4);
        assert.equal(log[3].name, 'inputMove');
        assert.equal(log[3].ev, downEv, 'move 复用的是 down 时创建的事件对象');
        assert.deepEqual(downEv.position, { x: 30, y: 40 });
        assert.equal(downEv.originEvent.pointerId, 1);
    });

    test('未按下的指针 move 被忽略', () => {
        const el = createFakeElement();
        const input = new InputSource(el);
        const log = setupRecorder(input);
        input.attach();
        el.fire('pointermove', pointerEvent({ pointerId: 9, clientX: 5, clientY: 5 }));
        assert.deepEqual(log, []);
    });

    test('多指针：第二指只发 inputDown，不重复 starting/started', () => {
        const el = createFakeElement();
        const input = new InputSource(el);
        const log = setupRecorder(input);
        input.attach();
        el.fire('pointerdown', pointerEvent({ pointerId: 1 }));
        el.fire('pointerdown', pointerEvent({ pointerId: 2 }));
        assert.deepEqual(log.map(l => l.name), ['inputStarting', 'inputStarted', 'inputDown', 'inputDown']);
        assert.equal(input.activeCount, 2);
        assert.deepEqual(input.activeEvents.map(e => e.id), [1, 2]);
    });

    test('抬起到剩一指：inputUp 但不 completed', () => {
        const el = createFakeElement();
        const input = new InputSource(el);
        const log = setupRecorder(input);
        input.attach();
        el.fire('pointerdown', pointerEvent({ pointerId: 1 }));
        el.fire('pointerdown', pointerEvent({ pointerId: 2 }));
        log.length = 0;
        el.fire('pointerup', pointerEvent({ pointerId: 1 }));
        assert.deepEqual(log.map(l => l.name), ['inputUp']);
        assert.equal(input.activeCount, 1);
    });

    test('最后一指抬起：inputUp + inputCompleted(device)', () => {
        const el = createFakeElement();
        const input = new InputSource(el);
        const log = setupRecorder(input);
        input.attach();
        el.fire('pointerdown', pointerEvent({ pointerId: 1 }));
        el.fire('pointerup', pointerEvent({ pointerId: 1, clientX: 9, clientY: 9 }));
        assert.deepEqual(log.map(l => l.name), ['inputStarting', 'inputStarted', 'inputDown', 'inputUp', 'inputCompleted']);
        const completed = log.at(-1).ev;
        assert.equal(completed.id, -1);
        assert.equal(completed.virtualType, VirtualDeviceType.Device);
        assert.deepEqual(completed.position, { x: 0, y: 0 });
        assert.equal(input.activeCount, 0);
    });

    test('pointercancel：inputUp(lost-capture) + inputCompleted(lost-capture)', () => {
        const el = createFakeElement();
        const input = new InputSource(el);
        const log = setupRecorder(input);
        input.attach();
        el.fire('pointerdown', pointerEvent({ pointerId: 1 }));
        el.fire('pointercancel', pointerEvent({ pointerId: 1 }));
        assert.deepEqual(log.map(l => l.name), ['inputStarting', 'inputStarted', 'inputDown', 'inputUp', 'inputCompleted']);
        assert.equal(log[3].ev.virtualType, VirtualDeviceType.LostCapture);
        assert.equal(log[4].ev.virtualType, VirtualDeviceType.LostCapture);
    });

    test('lostpointercapture 事件与 pointercancel 同等处理', () => {
        const el = createFakeElement();
        const input = new InputSource(el);
        const log = setupRecorder(input);
        input.attach();
        el.fire('pointerdown', pointerEvent({ pointerId: 1 }));
        el.fire('lostpointercapture', pointerEvent({ pointerId: 1 }));
        assert.equal(log.at(-1).name, 'inputCompleted');
        assert.equal(log.at(-1).ev.virtualType, VirtualDeviceType.LostCapture);
    });

    test('重复抬起同一指针安全忽略', () => {
        const el = createFakeElement();
        const input = new InputSource(el);
        const log = setupRecorder(input);
        input.attach();
        el.fire('pointerdown', pointerEvent({ pointerId: 1 }));
        el.fire('pointerup', pointerEvent({ pointerId: 1 }));
        el.fire('pointerup', pointerEvent({ pointerId: 1 }));
        assert.equal(log.filter(l => l.name === 'inputUp').length, 1);
    });
});

describe('InputSource — 位置 API', () => {
    test('getActivePositions 返回当前所有指针位置', () => {
        const el = createFakeElement();
        const input = new InputSource(el);
        input.attach();
        el.fire('pointerdown', pointerEvent({ pointerId: 1, clientX: 10, clientY: 20 }));
        el.fire('pointerdown', pointerEvent({ pointerId: 2, clientX: 30, clientY: 40 }));
        assert.deepEqual(input.getActivePositions(), [{ x: 10, y: 20 }, { x: 30, y: 40 }]);
    });

    test('getActivePositionsRelative 减去元素 boundingRect', () => {
        const el = createFakeElement();
        const input = new InputSource(el);
        input.attach();
        el.fire('pointerdown', pointerEvent({ pointerId: 1, clientX: 150, clientY: 100 }));
        assert.deepEqual(input.getActivePositionsRelative(el), [{ x: 50, y: 50 }]);
    });

    test('无活动指针时返回空数组', () => {
        const el = createFakeElement();
        const input = new InputSource(el);
        assert.deepEqual(input.getActivePositions(), []);
        assert.equal(input.activeCount, 0);
    });
});

describe('InputSource — activeVersion 指针集合版本号（供 pinch 指针过滤缓存失效）', () => {
    test('增删指针时版本号递增，位置更新不算', () => {
        const el = createFakeElement();
        const input = new InputSource(el);
        input.attach();
        assert.equal(input.activeVersion, 0);
        el.fire('pointerdown', pointerEvent({ pointerId: 1, clientX: 0, clientY: 0 }));
        const v1 = input.activeVersion;
        assert.ok(v1 > 0, 'down 后版本递增');
        el.fire('pointermove', pointerEvent({ pointerId: 1, clientX: 30, clientY: 40 }));
        assert.equal(input.activeVersion, v1, 'move（仅位置变化）不递增');
        el.fire('pointerdown', pointerEvent({ pointerId: 2, clientX: 100, clientY: 0 }));
        assert.equal(input.activeVersion, v1 + 1, '第二指 down 递增');
        el.fire('pointerup', pointerEvent({ pointerId: 1 }));
        assert.equal(input.activeVersion, v1 + 2, 'up 递增');
        el.fire('pointercancel', pointerEvent({ pointerId: 2 }));
        assert.equal(input.activeVersion, v1 + 3, 'cancel 递增');
    });

    test('activeEvents 版本不变时复用同一缓存数组', () => {
        const el = createFakeElement();
        const input = new InputSource(el);
        input.attach();
        el.fire('pointerdown', pointerEvent({ pointerId: 1, clientX: 10, clientY: 20 }));
        el.fire('pointerdown', pointerEvent({ pointerId: 2, clientX: 30, clientY: 40 }));
        const a = input.activeEvents;
        assert.equal(input.activeEvents, a, '版本不变：同一数组引用');
        assert.deepEqual(a.map(e => e.id), [1, 2]);
        // 位置更新后缓存内容仍是最新（事件对象被就地改写）
        el.fire('pointermove', pointerEvent({ pointerId: 1, clientX: 11, clientY: 21 }));
        assert.equal(input.activeEvents, a);
        assert.deepEqual(a[0].position, { x: 11, y: 21 });
        // 增删后才重建
        el.fire('pointerup', pointerEvent({ pointerId: 1 }));
        assert.deepEqual(input.activeEvents.map(e => e.id), [2]);
    });

    test('detach 清空后版本号递增且 activeEvents 为空', () => {
        const el = createFakeElement();
        const input = new InputSource(el);
        input.attach();
        el.fire('pointerdown', pointerEvent({ pointerId: 1 }));
        el.fire('pointerdown', pointerEvent({ pointerId: 2 }));
        const v = input.activeVersion;
        input.detach();
        assert.equal(input.activeVersion, v + 1);
        assert.deepEqual(input.activeEvents, []);
    });

    test('getActivePositionsRelative 复用预分配缓存数组', () => {
        const el = createFakeElement();
        const input = new InputSource(el);
        input.attach();
        el.fire('pointerdown', pointerEvent({ pointerId: 1, clientX: 150, clientY: 100 }));
        const a = input.getActivePositionsRelative(el);
        el.fire('pointerdown', pointerEvent({ pointerId: 2, clientX: 250, clientY: 150 }));
        const b = input.getActivePositionsRelative(el);
        assert.equal(a, b, '同一缓存数组实例');
        assert.deepEqual(b, [{ x: 50, y: 50 }, { x: 150, y: 100 }]);
        el.fire('pointerup', pointerEvent({ pointerId: 1 }));
        assert.deepEqual(input.getActivePositionsRelative(el), [{ x: 150, y: 100 }]);
    });
});

describe('InputSource — 按钮分类', () => {
    const cases = [
        [{ button: 0, buttons: 1 }, DeviceButton.Left],
        [{ button: 2, buttons: 2 }, DeviceButton.Right],
        [{ button: 1, buttons: 4 }, DeviceButton.Middle],
        [{ button: 0, buttons: 32 }, DeviceButton.Context],
    ];
    for (const [props, expected] of cases) {
        test(`button=${props.button} buttons=${props.buttons} → ${expected}`, () => {
            const el = createFakeElement();
            const input = new InputSource(el);
            const log = setupRecorder(input);
            input.attach();
            el.fire('pointerdown', pointerEvent({ pointerId: 1, ...props }));
            assert.equal(log[2].ev.button, expected);
        });
    }
});

describe('InputSource — 错误隔离', () => {
    test('单个处理器抛错不影响其它处理器（console.warn 记录）', () => {
        const el = createFakeElement();
        const input = new InputSource(el);
        const calls = [];
        input.on('inputDown', () => { throw new Error('boom'); });
        input.on('inputDown', () => calls.push('second'));
        const originalWarn = console.warn;
        console.warn = () => {};
        try {
            input.attach();
            el.fire('pointerdown', pointerEvent({ pointerId: 1 }));
        } finally {
            console.warn = originalWarn;
        }
        assert.deepEqual(calls, ['second'], '异常处理后其它回调仍应执行');
    });
});

describe('InputSource — Touch 降级路径（无 PointerEvent）', () => {
    test('无 PointerEvent 时注册 mouse + touch 监听，touch 事件正确归一化', () => {
        const saved = globalThis.PointerEvent;
        delete globalThis.PointerEvent;
        delete globalThis.window.PointerEvent;
        try {
            const el = createFakeElement();
            const input = new InputSource(el);
            const log = setupRecorder(input);
            input.attach();
            for (const type of ['mousedown', 'mousemove', 'mouseup', 'touchstart', 'touchmove', 'touchend', 'touchcancel']) {
                assert.equal((el.listeners.get(type) || []).length, 1, `${type} 应注册`);
            }

            const touch = (id, x, y) => ({ identifier: id, clientX: x, clientY: y });
            el.fire('touchstart', { changedTouches: [touch(1, 0, 0), touch(2, 100, 0)], preventDefault() {} });
            assert.deepEqual(log.map(l => l.name), ['inputStarting', 'inputStarted', 'inputDown', 'inputDown']);
            assert.equal(input.activeCount, 2);
            assert.equal(log[0].ev.type, DeviceType.Touch);

            el.fire('touchmove', { changedTouches: [touch(1, 10, 0)], preventDefault() {} });
            assert.equal(log.at(-1).name, 'inputMove');
            assert.deepEqual(log.at(-1).ev.position, { x: 10, y: 0 });

            el.fire('touchend', { changedTouches: [touch(1, 10, 0)], preventDefault() {} });
            assert.equal(log.at(-1).name, 'inputUp');
            assert.equal(input.activeCount, 1);

            el.fire('touchcancel', { changedTouches: [touch(2, 100, 0)], preventDefault() {} });
            assert.equal(log.at(-1).name, 'inputCompleted');
            assert.equal(log.at(-1).ev.virtualType, VirtualDeviceType.LostCapture);
        } finally {
            globalThis.PointerEvent = saved;
            globalThis.window.PointerEvent = saved;
        }
    });

    test('enableTouchFallback=false 时不注册 touch 监听', () => {
        const saved = globalThis.PointerEvent;
        delete globalThis.PointerEvent;
        try {
            const el = createFakeElement();
            new InputSource(el, { enableTouchFallback: false }).attach();
            assert.equal((el.listeners.get('mousedown') || []).length, 1);
            assert.equal((el.listeners.get('touchstart') || []).length, 0);
        } finally {
            globalThis.PointerEvent = saved;
        }
    });
});

describe('InputSource — detach 的强制收尾', () => {
    test('detach 对活动指针发出 lost-capture up 与 completed', () => {
        const el = createFakeElement();
        const input = new InputSource(el);
        const log = setupRecorder(input);
        input.attach();
        el.fire('pointerdown', pointerEvent({ pointerId: 1 }));
        el.fire('pointerdown', pointerEvent({ pointerId: 2 }));
        log.length = 0;
        input.detach();
        assert.deepEqual(log.map(l => l.name), ['inputUp', 'inputUp', 'inputCompleted']);
        assert.ok(log.slice(0, 2).every(l => l.ev.virtualType === VirtualDeviceType.LostCapture));
        assert.equal(log[2].ev.virtualType, VirtualDeviceType.LostCapture);
        assert.equal(input.activeCount, 0);
    });

    test('无活动指针时 detach 不产生回调', () => {
        const el = createFakeElement();
        const input = new InputSource(el);
        const log = setupRecorder(input);
        input.attach();
        input.detach();
        assert.deepEqual(log, []);
    });
});