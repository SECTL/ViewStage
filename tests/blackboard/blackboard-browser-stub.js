/**
 * tests/blackboard/blackboard-browser-stub.js — 黑板模块在 Node 中求值所需的最小浏览器全局
 *
 * 用法：在测试文件的第一条 import 引入本模块
 * （ESM 按 import 顺序求值，先于后续业务模块的顶层代码执行）。
 * 与 tests/helpers/browser-prelude.js 的区别：黑板链路需要可编程的 DOM 元素替身
 * （appendChild / classList / style / getBoundingClientRect / 事件监听占位）。
 */

/** 可编程元素替身（记录子节点，便于断言「GPU 画布挂在 bb_wrapper 上」） */
export function makeElement(tag = 'div') {
    const children = [];
    const classes = new Set();
    return {
        tag,
        style: {},
        className: '',
        children,
        _classes: classes,
        classList: {
            add: (...c) => c.forEach((x) => classes.add(x)),
            remove: (...c) => c.forEach((x) => classes.delete(x)),
            toggle: (c, force) => {
                const on = force === undefined ? !classes.has(c) : !!force;
                if (on) classes.add(c); else classes.delete(c);
                return on;
            },
            contains: (c) => classes.has(c),
        },
        appendChild(child) { children.push(child); return child; },
        removeChild(child) {
            const i = children.indexOf(child);
            if (i >= 0) children.splice(i, 1);
            return child;
        },
        addEventListener() {},
        removeEventListener() {},
        querySelectorAll() { return []; },
        getBoundingClientRect() { return { left: 0, top: 0, width: 800, height: 600 }; },
    };
}

const documentStub = {
    readyState: 'loading',
    createElement: (tag) => makeElement(tag),
    createElementNS: (_ns, tag) => makeElement(tag),
    querySelectorAll: () => [],
    querySelector: () => null,
    getElementById: () => null,
    addEventListener() {},
    removeEventListener() {},
    head: { appendChild: (el) => el },
    body: makeElement('body'),
    documentElement: { lang: '' },
};

Object.defineProperty(globalThis, 'document', {
    value: documentStub,
    configurable: true,
    writable: true,
});

// window 必须早于业务模块求值存在（blackboard.js 顶层写 window.blackboardManager）
if (typeof globalThis.window === 'undefined') {
    Object.defineProperty(globalThis, 'window', {
        value: globalThis,
        configurable: true,
        writable: true,
    });
}