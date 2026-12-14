/**
 * tests/helpers/env.js — 浏览器/Tauri 最小桩环境
 *
 * ViewStage 前端是原生 ES Module（无 bundler），本助手提供最小全局桩，
 * 使这些模块可以在 Node（>= 18，开发环境为 v26）中直接 import 与单测，
 * 无须引入 jsdom / package.json 等任何新依赖。
 *
 * 每个测试文件由 `node --test` 以独立进程运行，全局桩互不影响。
 */

/** 最小 window 桩：tolerance.js 在 pointerType 缺失时会读 window.TouchEvent */
export function installBrowserEnv() {
    if (typeof globalThis.window === 'undefined') {
        globalThis.window = globalThis;
    }
    if (typeof globalThis.TouchEvent === 'undefined') {
        globalThis.TouchEvent = class TouchEvent {
            constructor(type = 'touchstart', init = {}) {
                this.type = type;
                Object.assign(this, init);
            }
        };
    }
    if (typeof globalThis.PointerEvent === 'undefined') {
        globalThis.PointerEvent = class PointerEvent {
            constructor(type = 'pointerdown', init = {}) {
                this.type = type;
                Object.assign(this, init);
            }
        };
    }
    if (typeof globalThis.MouseEvent === 'undefined') {
        globalThis.MouseEvent = class MouseEvent {
            constructor(type = 'mousedown', init = {}) {
                this.type = type;
                Object.assign(this, init);
            }
        };
    }
}

/** 可控 requestAnimationFrame 队列：手动 flush 即可驱动帧对齐逻辑 */
export function installRafQueue() {
    const queue = [];
    let nextId = 1;
    const cancelled = new Set();
    globalThis.requestAnimationFrame = (cb) => {
        const id = nextId++;
        queue.push({ id, cb });
        return id;
    };
    globalThis.cancelAnimationFrame = (id) => {
        cancelled.add(id);
    };
    return {
        /** 执行队列中尚未取消的回调（可指定次数） */
        flush(count = Infinity) {
            let ran = 0;
            while (queue.length > 0 && ran < count) {
                const job = queue.shift();
                if (cancelled.has(job.id)) continue;
                job.cb();
                ran++;
            }
            return ran;
        },
        get pending() {
            return queue.filter((j) => !cancelled.has(j.id)).length;
        },
        reset() {
            queue.length = 0;
            cancelled.clear();
        },
    };
}

/** 可控 performance.now：手势时间阈值 / 擦除速度测试需要确定时钟 */
export function installFakeClock(startMs = 0) {
    const realNow = () => Date.now();
    const state = { now: startMs };
    globalThis.performance.now = () => state.now;
    return {
        advance(ms) { state.now += ms; },
        set(ms) { state.now = ms; },
        get now() { return state.now; },
        restore() { globalThis.performance.now = realNow; },
    };
}

/**
 * InputSource 的替身：只实现 pinch / drag-tap 识别器实际用到的接口
 * （on / off / activeCount / activeEvents），并模拟真实设备的
 * inputStarting → inputStarted → inputDown → inputMove → inputUp → inputCompleted 生命周期。
 */
export function createFakeInput() {
    const handlers = new Map();
    const pointers = new Map(); // id -> { id, position, type, button }

    const emit = (type, ev) => {
        const list = handlers.get(type);
        if (!list) return;
        for (const h of [...list]) h(ev);
    };

    const makeEvent = (id, position, type, button, virtualType) => ({
        id,
        position,
        type,
        button,
        virtualType,
    });

    return {
        // ---- InputSource 兼容接口 ----
        on(type, handler) {
            if (!handlers.has(type)) handlers.set(type, new Set());
            handlers.get(type).add(handler);
        },
        off(type, handler) {
            handlers.get(type)?.delete(handler);
        },
        get activeCount() { return pointers.size; },
        get activeEvents() { return [...pointers.values()]; },

        // ---- 测试驱动接口 ----
        down(id, x, y, { type = 'touch', button = 'left' } = {}) {
            const position = { x, y };
            // 与真实 InputSource 一致：仅首个指针发出 starting/started
            const isFirst = pointers.size === 0;
            pointers.set(id, { id, position, type, button });
            if (isFirst) {
                emit('inputStarting', { id, type, button });
                emit('inputStarted', { id, type, button });
            }
            emit('inputDown', makeEvent(id, position, type, button, 'device'));
        },
        move(id, x, y) {
            const p = pointers.get(id);
            if (!p) return;
            p.position.x = x;
            p.position.y = y;
            emit('inputMove', makeEvent(id, p.position, p.type, p.button, 'device'));
        },
        up(id, { lostCapture = false } = {}) {
            const p = pointers.get(id);
            if (!p) return;
            pointers.delete(id);
            emit('inputUp', makeEvent(id, p.position, p.type, p.button, lostCapture ? 'lost-capture' : 'device'));
            if (pointers.size === 0) {
                emit('inputCompleted', { id: -1, position: { x: 0, y: 0 }, type: p.type, button: p.button, virtualType: lostCapture ? 'lost-capture' : 'device' });
            }
        },
        /** 一次落指+移动的便捷方法 */
        moveAll(positions) {
            for (const [id, x, y] of positions) this.move(id, x, y);
        },
        reset() {
            pointers.clear();
        },
        get pointerIds() { return [...pointers.keys()]; },
    };
}

/** Canvas2D 上下文替身：记录绘制调用（含调用时的状态快照），供渲染类纯函数断言 */
export function createRecordingCtx() {
    const calls = [];
    const ctx = {};
    const STATE_KEYS = ['strokeStyle', 'fillStyle', 'lineWidth', 'lineCap', 'lineJoin', 'globalCompositeOperation', 'globalAlpha'];
    const snapshot = () => {
        const s = {};
        for (const k of STATE_KEYS) if (k in ctx) s[k] = ctx[k];
        return s;
    };
    // 初始状态
    ctx.strokeStyle = '#000';
    ctx.fillStyle = '#000';
    ctx.lineWidth = 1;
    ctx.lineCap = 'butt';
    ctx.lineJoin = 'miter';
    ctx.globalCompositeOperation = 'source-over';
    ctx.globalAlpha = 1;

    const rec = (name) => (...args) => { calls.push({ name, args, state: snapshot() }); };
    for (const name of [
        'beginPath', 'closePath', 'moveTo', 'lineTo', 'stroke', 'fill', 'arc', 'rect',
        'clearRect', 'save', 'restore', 'translate', 'rotate', 'scale', 'setTransform',
        'createLinearGradient', 'createRadialGradient', 'quadraticCurveTo', 'bezierCurveTo',
        'clip', 'drawImage', 'putImageData', 'ellipse', 'fillRect', 'strokeRect', 'arcTo',
    ]) {
        ctx[name] = rec(name);
    }
    return { ctx, calls };
}

/** localStorage 桩（Node 无内置 localStorage） */
export function installLocalStorage() {
    const map = new Map();
    const storage = {
        getItem: (k) => (map.has(k) ? map.get(k) : null),
        setItem: (k, v) => map.set(k, String(v)),
        removeItem: (k) => map.delete(k),
        clear: () => map.clear(),
        key: (i) => [...map.keys()][i] ?? null,
        get length() { return map.size; },
        _map: map,
    };
    Object.defineProperty(globalThis, 'localStorage', { value: storage, configurable: true, writable: true });
    return storage;
}

/**
 * window.__TAURI__ 桩：记录 invoke 调用并按 handler 表返回。
 * handler 为 async (cmd, args) => result；未登记的 cmd 返回 null 并记录。
 */
export function installTauri(handlers = {}) {
    const invokeCalls = [];
    const emitted = [];
    const invoke = async (cmd, args) => {
        invokeCalls.push({ cmd, args });
        const h = handlers[cmd];
        if (h) return await h(args);
        return null;
    };
    const tauri = {
        core: { invoke },
        event: {
            emit: async (name, payload) => { emitted.push({ name, payload }); },
            listen: async (name, cb) => { return () => {}; },
        },
    };
    Object.defineProperty(globalThis, '__TAURI__', { value: tauri, configurable: true, writable: true });
    globalThis.window = globalThis;
    return { tauri, invokeCalls, emitted };
}

/** navigator 桩（Node 的 navigator 不可赋值，用 defineProperty 覆盖） */
export function installNavigator(props = {}) {
    const saved = globalThis.navigator;
    Object.defineProperty(globalThis, 'navigator', {
        value: { platform: 'win32', mediaDevices: undefined, ...props },
        configurable: true,
        writable: true,
    });
    return { restore: () => Object.defineProperty(globalThis, 'navigator', { value: saved, configurable: true, writable: true }) };
}