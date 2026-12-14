/**
 * modules/i18n.js — 国际化模块单元测试
 *
 * i18n.js 是经典脚本（无 ESM export，仅挂载 window.i18n）：
 * 通过 new Function 注入受控的 window/document/localStorage/fetch 后求值取出实例。
 */
import { test, describe, beforeEach } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';

const here = dirname(fileURLToPath(import.meta.url));
const src = readFileSync(join(here, '..', 'src', 'modules', 'i18n.js'), 'utf8');

/** 构造可控执行环境并取出 i18n 实例 */
function makeI18n({ messages = null, saved = null, tauri = null } = {}) {
    const store = new Map();
    if (saved !== null) store.set('language', saved);
    const document = {
        documentElement: { lang: '' },
        _nodes: [],
        querySelectorAll(selector) {
            return this._nodes.filter(n => n.selector === selector);
        },
    };
    const fetchCalls = [];
    const fetchImpl = async (url) => {
        fetchCalls.push(url);
        if (messages && url === `locales/${Object.keys(messages)[0]}.json`) {
            return { ok: true, json: async () => messages[Object.keys(messages)[0]] };
        }
        return { ok: false, json: async () => ({}) };
    };
    const window = {
        __TAURI__: tauri ? { core: { invoke: async () => null }, event: {} } : undefined,
        getSettings: tauri ? async () => tauri : undefined,
        i18n: null,
    };
    const localStorage = {
        getItem: (k) => (store.has(k) ? store.get(k) : null),
        setItem: (k, v) => store.set(k, String(v)),
        removeItem: (k) => store.delete(k),
    };
    const i18n = new Function(
        'window', 'document', 'localStorage', 'fetch', 'console',
        `${src}\n;return window.i18n;`
    )(window, document, localStorage, fetchImpl, console);
    return { i18n, window, document, localStorage, store, fetchCalls };
}

const CN_MESSAGES = {
    'zh-CN': {
        common: { ok: '确定', cancel: '取消' },
        errors: { initFailed: '初始化失败' },
        nested: { deep: { value: '深层值' } },
        withParam: '共 {total} 项，第 {current} 项',
        numericOnly: '数量：{count}',
        nonString: { notForTranslate: true },
    },
};

beforeEach(() => {
    // 每个用例独立构造，无共享状态
});

describe('format_translate — 键查找', () => {
    test('点路径逐层解析', () => {
        const { i18n } = makeI18n();
        i18n.messages = CN_MESSAGES['zh-CN'];
        assert.equal(i18n.format_translate('common.ok'), '确定');
        assert.equal(i18n.format_translate('nested.deep.value'), '深层值');
    });

    test('缺失键返回 key 本身', () => {
        const { i18n } = makeI18n();
        i18n.messages = CN_MESSAGES['zh-CN'];
        assert.equal(i18n.format_translate('common.missing'), 'common.missing');
        assert.equal(i18n.format_translate('no.such.path.at.all'), 'no.such.path.at.all');
        assert.equal(i18n.format_translate(''), '');
    });

    test('解析到非字符串（对象/布尔等）返回 key', () => {
        const { i18n } = makeI18n();
        i18n.messages = CN_MESSAGES['zh-CN'];
        assert.equal(i18n.format_translate('nonString.notForTranslate'), 'nonString.notForTranslate');
        assert.equal(i18n.format_translate('common'), 'common');
        assert.equal(i18n.format_translate('nested'), 'nested');
    });

    test('中间层级为字符串时无法继续下钻 → 返回 key', () => {
        const { i18n } = makeI18n();
        i18n.messages = { a: 'string-value' };
        assert.equal(i18n.format_translate('a.b.c'), 'a.b.c');
    });

    test('空 messages 时所有键返回自身', () => {
        const { i18n } = makeI18n();
        i18n.messages = {};
        assert.equal(i18n.format_translate('common.ok'), 'common.ok');
    });
});

describe('format_translate — 参数插值', () => {
    test('{param} 替换', () => {
        const { i18n } = makeI18n();
        i18n.messages = CN_MESSAGES['zh-CN'];
        assert.equal(i18n.format_translate('withParam', { total: 10, current: 3 }), '共 10 项，第 3 项');
    });

    test('缺失参数保留字面 {name}', () => {
        const { i18n } = makeI18n();
        i18n.messages = CN_MESSAGES['zh-CN'];
        assert.equal(i18n.format_translate('withParam', { total: 10 }), '共 10 项，第 {current} 项');
    });

    test('数字参数被强制转换为字符串', () => {
        const { i18n } = makeI18n();
        i18n.messages = CN_MESSAGES['zh-CN'];
        assert.equal(i18n.format_translate('numericOnly', { count: 42 }), '数量：42');
    });

    test('仅匹配 \\w+ 参数名（带点/横线的名字不被替换）', () => {
        const { i18n } = makeI18n();
        i18n.messages = { t: '{a-b} {c.d} {ok}' };
        assert.equal(i18n.format_translate('t', { 'a-b': 1, 'c.d': 2, ok: 3 }), '{a-b} {c.d} 3');
    });

    test('无参调用安全（默认空对象）', () => {
        const { i18n } = makeI18n();
        i18n.messages = { t: '值 {x}' };
        assert.equal(i18n.format_translate('t'), '值 {x}');
    });

    test('插值复用内层花括号：{{double}} 中的 {double} 会被替换（记录现状）', () => {
        const { i18n } = makeI18n();
        i18n.messages = { t: '{{double}} {single}' };
        // /\{(\w+)\}/ 在 '{{double}}' 中匹配内层 '{double}'
        assert.equal(i18n.format_translate('t', { double: 'D', single: 'S' }), '{D} S');
    });
});

describe('load_messages', () => {
    test('成功加载：写入 messages 与 current_locale', async () => {
        const { i18n, fetchCalls } = makeI18n({ messages: CN_MESSAGES });
        await i18n.load_messages('zh-CN');
        assert.deepEqual(i18n.messages, CN_MESSAGES['zh-CN']);
        assert.equal(i18n.current_locale, 'zh-CN');
        assert.deepEqual(fetchCalls, ['locales/zh-CN.json']);
    });

    test('加载失败回退 zh-CN（防死循环保护）', async () => {
        const originalError = console.error;
        console.error = () => {};
        try {
            const { i18n } = makeI18n(); // fetch 一律 ok:false
            await i18n.load_messages('ja-JP');
            assert.equal(i18n.current_locale, 'zh-CN', '失败后应回退到 zh-CN');
        } finally {
            console.error = originalError;
        }
    });

    test('回退目标本身失败时不再递归（zh-CN 不会回退到自己）', async () => {
        const originalError = console.error;
        console.error = () => {};
        try {
            const { i18n, fetchCalls } = makeI18n();
            await i18n.load_messages('zh-CN');
            // zh-CN 失败：locale === 'zh-CN' 不再递归
            assert.deepEqual(fetchCalls, ['locales/zh-CN.json']);
            assert.equal(i18n.current_locale, 'zh-CN');
        } finally {
            console.error = originalError;
        }
    });

    test('目标语言成功后不再请求 zh-CN', async () => {
        const { i18n, fetchCalls } = makeI18n({ messages: CN_MESSAGES });
        await i18n.load_messages('zh-CN');
        assert.equal(fetchCalls.length, 1);
    });
});

describe('fetch_saved_locale', () => {
    test('Tauri 环境从配置读取', async () => {
        const { i18n } = makeI18n({ tauri: { settings: { language: 'ja-JP' } } });
        assert.equal(await i18n.fetch_saved_locale(), 'ja-JP');
    });

    test('Tauri 读取失败 → localStorage 回退', async () => {
        const { i18n } = makeI18n({ tauri: null, saved: 'ko-KR' });
        assert.equal(await i18n.fetch_saved_locale(), 'ko-KR');
    });

    test('无 Tauri 无 localStorage → null', async () => {
        const { i18n } = makeI18n();
        assert.equal(await i18n.fetch_saved_locale(), null);
    });

    test('配置中 language 为空串 → null', async () => {
        const { i18n } = makeI18n({ tauri: { settings: { language: '' } } });
        assert.equal(await i18n.fetch_saved_locale(), null);
    });

    test('window.getSettings 抛错 → localStorage 回退（异常被吞）', async () => {
        const store = new Map([['language', 'fr-FR']]);
        const document = { documentElement: { lang: '' }, querySelectorAll: () => [] };
        const window = {
            __TAURI__: { core: {} },
            getSettings: async () => { throw new Error('settings unavailable'); },
        };
        const localStorage = {
            getItem: (k) => (store.has(k) ? store.get(k) : null),
            setItem: (k, v) => store.set(k, String(v)),
        };
        const i18n = new Function(
            'window', 'document', 'localStorage', 'fetch', 'console',
            `${src}\n;return window.i18n;`
        )(window, document, localStorage, async () => ({ ok: false }), console);
        const originalError = console.error;
        console.error = () => {};
        try {
            assert.equal(await i18n.fetch_saved_locale(), 'fr-FR');
        } finally {
            console.error = originalError;
        }
    });
});

// 注：update_locale 已从 i18n.js 移除（无调用方：设置页与 OOBE 各自内联实现语言切换），
// 原 update_locale 持久化测试随之删除；load_messages / render_page_texts 仍由设置页直接调用。

describe('render_page_texts', () => {
    function fakeNode(selector, attrs) {
        return {
            selector,
            attrs: { ...attrs },
            textContent: '',
            _placeholder: '',
            _title: '',
            _aria: '',
            set placeholder(v) { this._placeholder = v; },
            get placeholder() { return this._placeholder; },
            set title(v) { this._title = v; },
            get title() { return this._title; },
            getAttribute(k) { return this.attrs[k] ?? null; },
            setAttribute(k, v) { this.attrs[k] = v; },
        };
    }

    test('替换 textContent / placeholder / title / aria-label', () => {
        const textNode = fakeNode('[data-i18n]', { 'data-i18n': 'common.ok' });
        const phNode = fakeNode('[data-i18n-placeholder]', { 'data-i18n-placeholder': 'common.cancel' });
        const titleNode = fakeNode('[data-i18n-title]', { 'data-i18n-title': 'errors.initFailed' });
        const ariaNode = fakeNode('[data-i18n-aria-label]', { 'data-i18n-aria-label': 'nested.deep.value' });
        const document = {
            documentElement: { lang: '' },
            querySelectorAll: (s) => [textNode, phNode, titleNode, ariaNode].filter(n => n.selector === s),
        };
        const window = { i18n: null };
        const i18n = new Function(
            'window', 'document', 'localStorage', 'fetch', 'console',
            `${src}\n;return window.i18n;`
        )(window, document, { getItem: () => null, setItem: () => {} }, async () => ({ ok: false }), console);
        i18n.messages = CN_MESSAGES['zh-CN'];
        i18n.render_page_texts();
        assert.equal(textNode.textContent, '确定');
        assert.equal(phNode.placeholder, '取消');
        assert.equal(titleNode.title, '初始化失败');
        assert.equal(ariaNode.attrs['aria-label'], '深层值');
    });

    test('缺失键在页面上显示 key 本身', () => {
        const node = fakeNode('[data-i18n]', { 'data-i18n': 'does.not.exist' });
        const document = {
            documentElement: { lang: '' },
            querySelectorAll: (s) => (node.selector === s ? [node] : []),
        };
        const i18n = new Function(
            'window', 'document', 'localStorage', 'fetch', 'console',
            `${src}\n;return window.i18n;`
        )({ i18n: null }, document, { getItem: () => null, setItem: () => {} }, async () => ({ ok: false }), console);
        i18n.messages = {};
        i18n.render_page_texts();
        assert.equal(node.textContent, 'does.not.exist');
    });
});

describe('init_start 编排', () => {
    test('读存档 → 加载 → 渲染 并返回 this', async () => {
        const document = {
            documentElement: { lang: '' },
            _nodes: [],
            querySelectorAll: () => [],
        };
        const window = { i18n: null };
        const i18n = new Function(
            'window', 'document', 'localStorage', 'fetch', 'console',
            `${src}\n;return window.i18n;`
        )(window, document, { getItem: () => 'zh-CN', setItem: () => {} }, async (url) => ({
            ok: url === 'locales/zh-CN.json', json: async () => CN_MESSAGES['zh-CN'],
        }), console);
        const self = await i18n.init_start();
        assert.equal(self, i18n);
        assert.equal(i18n.current_locale, 'zh-CN');
        assert.equal(i18n.messages.common.ok, '确定');
    });

    test('无存档语言时保持默认 zh-CN', async () => {
        const document = { documentElement: { lang: '' }, querySelectorAll: () => [] };
        const i18n = new Function(
            'window', 'document', 'localStorage', 'fetch', 'console',
            `${src}\n;return window.i18n;`
        )({ i18n: null }, document, { getItem: () => null, setItem: () => {} }, async () => ({ ok: false }), console);
        const originalError = console.error;
        console.error = () => {};
        try {
            await i18n.init_start();
        } finally {
            console.error = originalError;
        }
        assert.equal(i18n.current_locale, 'zh-CN');
    });
});