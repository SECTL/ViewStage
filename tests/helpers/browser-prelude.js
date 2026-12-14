/**
 * tests/helpers/browser-prelude.js — 在被测模块 import 之前安装最小浏览器全局
 *
 * 用法：在测试文件第一条 import 语句中引入本模块
 * （ESM 按 import 顺序求值，先于后续业务模块的顶层代码执行）。
 */
function install() {
    const created = [];
    const appended = [];
    const documentStub = {
        readyState: 'loading',
        _handlers: {},
        addEventListener(type, fn) { (this._handlers[type] ||= []).push(fn); },
        removeEventListener() {},
        querySelectorAll() { return []; },
        createElement(tag) {
            const el = { tag, rel: '', href: '', src: '', style: {}, classList: { toggle() {} }, getAttribute: () => null, setAttribute() {} };
            created.push(el);
            return el;
        },
        head: { appendChild: (el) => appended.push(el) },
        documentElement: { lang: '' },
    };
    Object.defineProperty(globalThis, 'document', { value: documentStub, configurable: true, writable: true });
    const windowStub = { location: { pathname: '/index.html' }, __TAURI__: undefined };
    Object.defineProperty(globalThis, 'window', { value: windowStub, configurable: true, writable: true });
    Object.defineProperty(globalThis, 'location', { value: { pathname: '/index.html' }, configurable: true, writable: true });
    return { documentStub, windowStub, created, appended };
}

export const browser = install();
export default install;