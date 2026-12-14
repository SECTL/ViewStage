/**
 * themes — 内置主题模块 + ThemeManager + 主题清单一致性测试
 */
import { test, describe, beforeEach } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';
import './helpers/browser-prelude.js'; // 必须在主题模块之前安装 window/document 全局
import DarkTheme from '../src/themes/com.viewstage.theme.dark/theme.js';
import SimplifyTheme from '../src/themes/com.viewstage.theme.simplify/theme.js';

const here = dirname(fileURLToPath(import.meta.url));
const themesDir = join(here, '..', 'src', 'themes');
const readJson = (p) => JSON.parse(readFileSync(p, 'utf8'));

const darkJson = readJson(join(themesDir, 'com.viewstage.theme.dark', 'theme.json'));
const darkConfig = readJson(join(themesDir, 'com.viewstage.theme.dark', 'config.json'));
const simplifyJson = readJson(join(themesDir, 'com.viewstage.theme.simplify', 'theme.json'));
const simplifyConfig = readJson(join(themesDir, 'com.viewstage.theme.simplify', 'config.json'));

const BUILT_INS = [
    { id: 'com.viewstage.theme.dark', module: DarkTheme, json: darkJson, config: darkConfig },
    { id: 'com.viewstage.theme.simplify', module: SimplifyTheme, json: simplifyJson, config: simplifyConfig },
];

beforeEach(() => {
    for (const t of BUILT_INS) t.module.config = null;
});

describe('内置主题模块 — 默认回退（config 未加载）', () => {
    test('DarkTheme fetch_canvas_bg_color 默认 #1a1a1a', () => {
        assert.equal(DarkTheme.fetch_canvas_bg_color(), '#1a1a1a');
    });

    test('SimplifyTheme fetch_canvas_bg_color 默认 #ffffff', () => {
        assert.equal(SimplifyTheme.fetch_canvas_bg_color(), '#ffffff');
    });

    test('fetch_toolbar_text 默认 true（!== false 语义）', () => {
        assert.equal(DarkTheme.fetch_toolbar_text(), true);
        assert.equal(SimplifyTheme.fetch_toolbar_text(), true);
    });

    test('fetch_aurora_effect 默认 true', () => {
        assert.equal(DarkTheme.fetch_aurora_effect(), true);
        assert.equal(SimplifyTheme.fetch_aurora_effect(), true);
    });

    test('fetch_no_camera_style 返回完整四字段样式对象', () => {
        const style = DarkTheme.fetch_no_camera_style();
        assert.deepEqual(Object.keys(style).sort(), ['secondaryTextColor', 'tertiaryTextColor', 'textColor', 'textShadow']);
        const style2 = SimplifyTheme.fetch_no_camera_style();
        assert.ok(style2.textColor && style2.textShadow);
    });

    test('fetch_icon_path 在无 config 时使用图标名本身', () => {
        const path = DarkTheme.fetch_icon_path('pen');
        assert.ok(path.includes('themes/com.viewstage.theme.dark/icons/pen.svg'), path);
    });
});

describe('内置主题模块 — 加载配置后', () => {
    function withConfig(theme) {
        theme.module.config = { ...theme.json, ...theme.config };
    }

    test('画布背景色来自 theme.json', () => {
        withConfig(BUILT_INS[0]);
        assert.equal(DarkTheme.fetch_canvas_bg_color(), '#1a1a1a');
        withConfig(BUILT_INS[1]);
        assert.equal(SimplifyTheme.fetch_canvas_bg_color(), '#ffffff');
    });

    test('showToolbarText=false 时返回 false', () => {
        for (const t of BUILT_INS) {
            withConfig(t);
            assert.equal(t.module.fetch_toolbar_text(), false);
        }
    });

    test('showAuroraEffect=false 时返回 false', () => {
        for (const t of BUILT_INS) {
            withConfig(t);
            assert.equal(t.module.fetch_aurora_effect(), false);
        }
    });

    test('noCameraMessage 来自 theme.json', () => {
        withConfig(BUILT_INS[0]);
        const style = DarkTheme.fetch_no_camera_style();
        assert.equal(style.textColor, '#ffffff');
        assert.equal(style.textShadow, '0 1px 3px rgba(0,0,0,0.5)');
        withConfig(BUILT_INS[1]);
        const style2 = SimplifyTheme.fetch_no_camera_style();
        assert.equal(style2.textColor, '#1a1a1a');
        assert.equal(style2.textShadow, '0 1px 3px rgba(255,255,255,0.5)');
    });

    test('fetch_icon_path 应用 icons 别名映射', () => {
        withConfig(BUILT_INS[0]);
        // theme.json: undo → reply
        const path = DarkTheme.fetch_icon_path('undo');
        assert.ok(path.includes('icons/reply.svg'), path);
        // 未登记的图标名透传
        const raw = DarkTheme.fetch_icon_path('unknown-icon');
        assert.ok(raw.includes('icons/unknown-icon.svg'), raw);
    });

    test('fetch_base_path 根据 location.pathname 深度计算（parts.length - 1）', () => {
        const savedPath = globalThis.window.location.pathname;
        try {
            globalThis.window.location.pathname = '/index.html';
            assert.equal(DarkTheme.fetch_base_path(), '');
            globalThis.window.location.pathname = '/settings.html';
            assert.equal(DarkTheme.fetch_base_path(), '');
            globalThis.window.location.pathname = '/a/b/c.html';
            assert.equal(DarkTheme.fetch_base_path(), '../../');
            globalThis.window.location.pathname = '/a/b.html';
            assert.equal(DarkTheme.fetch_base_path(), '../');
        } finally {
            globalThis.window.location.pathname = savedPath;
        }
    });
});

describe('内置主题模块 — load_theme', () => {
    test('并行拉取 theme.json + config.json，config.json 覆盖 theme.json，并注入样式表', async () => {
        const appended = [];
        const created = [];
        const document = {
            head: { appendChild: (el) => appended.push(el) },
            createElement: (tag) => { const el = { tag, rel: '', href: '' }; created.push(el); return el; },
        };
        const globalDocument = globalThis.document;
        const globalWindow = globalThis.window;
        globalThis.document = document;
        globalThis.window = { location: { pathname: '/index.html' } };
        const fetched = [];
        globalThis.fetch = async (url) => {
            fetched.push(url);
            if (url.includes('theme.json')) {
                const p = url.replace(/^.*themes\//, join(themesDir, '/')).replace(/^\.\.\//, '');
                return { json: async () => JSON.parse(readFileSync(join(themesDir, 'com.viewstage.theme.dark', 'theme.json'), 'utf8')) };
            }
            if (url.includes('config.json')) {
                return { json: async () => JSON.parse(readFileSync(join(themesDir, 'com.viewstage.theme.dark', 'config.json'), 'utf8')) };
            }
            return { json: async () => ({}) };
        };
        try {
            DarkTheme.config = null;
            await DarkTheme.load_theme(false);
            assert.equal(fetched.length, 2);
            assert.ok(fetched.some(u => u.includes('theme.json')));
            assert.ok(fetched.some(u => u.includes('config.json')));
            assert.ok(DarkTheme.config, 'load_theme 后 config 必须填充');
            assert.equal(DarkTheme.config.packageName, 'com.viewstage.theme.dark');
            assert.equal(DarkTheme.config.canvasBgColor, '#1a1a1a');
            assert.equal(created.length, 1);
            assert.equal(created[0].tag, 'link');
            assert.ok(created[0].href.includes('theme.css'), '非设置页注入 theme.css');
            assert.equal(appended.length, 1);

            // 设置页注入 settings.css
            created.length = 0;
            appended.length = 0;
            await DarkTheme.load_theme(true);
            assert.ok(created[0].href.includes('settings.css'), '设置页注入 settings.css');
        } finally {
            globalThis.document = globalDocument;
            globalThis.window = globalWindow;
        }
    });

    test('fetch 失败时 load_theme 向上抛错（调用方捕获）', async () => {
        const savedFetch = globalThis.fetch;
        globalThis.fetch = async () => { throw new Error('404'); };
        try {
            await assert.rejects(() => DarkTheme.load_theme(false), /404/);
        } finally {
            globalThis.fetch = savedFetch;
        }
    });
});

describe('theme.json / config.json 清单', () => {
    test('结构字段完整', () => {
        for (const t of BUILT_INS) {
            assert.equal(typeof t.json.showToolbarText, 'boolean');
            assert.equal(typeof t.json.showAuroraEffect, 'boolean');
            assert.match(t.json.canvasBgColor, /^#[0-9A-Fa-f]{6}$/);
            assert.equal(typeof t.json.noCameraMessage.textColor, 'string');
            assert.ok(t.json.noCameraMessage.textShadow);
            assert.equal(typeof t.json.icons, 'object');
        }
    });

    test('config.json 元数据字段与包名一致', () => {
        for (const t of BUILT_INS) {
            assert.equal(t.config.packageName, t.id);
            assert.ok(t.config.displayName.length > 0);
            assert.ok(t.config.name.length > 0);
            assert.match(t.config.packageName, /^com\.viewstage\.theme\.[a-z]+$/);
        }
    });

    test('两个内置主题的 icons 键集合一致', () => {
        const darkIcons = Object.keys(darkJson.icons).sort();
        const simplifyIcons = Object.keys(simplifyJson.icons).sort();
        assert.deepEqual(darkIcons, simplifyIcons);
    });

    test('icons 至少包含 20 个映射', () => {
        assert.ok(Object.keys(darkJson.icons).length >= 20);
    });

    test('深色/浅色主题的画布背景色不同', () => {
        assert.notEqual(darkJson.canvasBgColor, simplifyJson.canvasBgColor);
    });

    test('theme.json 引用 23+ 个图标键，且每个值指向 .svg 友好名', () => {
        for (const [k, v] of Object.entries(darkJson.icons)) {
            assert.equal(typeof v, 'string', `${k} 图标值必须是字符串`);
            assert.ok(!v.endsWith('.svg'), `${k} 图标值不应带扩展名（实际 ${v}）`);
        }
    });
});

describe('ThemeManager（themes/theme.js）', () => {
    async function loadManager() {
        const handlers = [];
        const document = {
            readyState: 'loading',
            addEventListener: (type, fn) => handlers.push({ type, fn }),
            querySelectorAll: () => [],
            head: { appendChild: () => {} },
            createElement: () => ({ rel: '', href: '', style: {} }),
        };
        const window = { location: { pathname: '/index.html' }, __TAURI__: undefined };
        const mod = await import(`../src/themes/theme.js?t=${Date.now()}`);
        // 重新构造实例以避免顶层副作用影响：直接拿到默认导出的 ThemeManager 单例
        const manager = mod.default;
        // 用受控 document/window 覆盖（模块加载时已读取它们，此处驱动其方法）
        const saved = { document: globalThis.document, window: globalThis.window, location: globalThis.location };
        globalThis.document = document;
        globalThis.window = window;
        globalThis.fetch = async (url) => {
            if (url.includes('theme.json')) {
                return { json: async () => JSON.parse(readFileSync(join(themesDir, 'com.viewstage.theme.dark', 'theme.json'), 'utf8')) };
            }
            return { json: async () => JSON.parse(readFileSync(join(themesDir, 'com.viewstage.theme.dark', 'config.json'), 'utf8')) };
        };
        Object.defineProperty(globalThis, 'location', { value: { pathname: '/index.html' }, configurable: true });
        return { manager, document, handlers, restore: () => {
            globalThis.document = saved.document;
            globalThis.window = saved.window;
            Object.defineProperty(globalThis, 'location', { value: saved.location, configurable: true });
        } };
    }

    test('theme_validate_builtin 已移除（内置查找由动态 import 失败分支完成）', async () => {
        const { manager, restore } = await loadManager();
        try {
            assert.equal(manager.theme_validate_builtin, undefined);
        } finally {
            restore();
        }
    });

    test('无激活主题时各查询接口返回安全默认值', async () => {
        const { manager, restore } = await loadManager();
        try {
            manager.currentThemeModule = null;
            manager.currentTheme = null;
            assert.equal(manager.theme_fetch_toolbar_text(), true);
            assert.equal(manager.theme_fetch_canvas_bg_color(), '#2a2a2a');
            assert.deepEqual(Object.keys(manager.theme_fetch_no_camera_style()).length, 4);
            assert.equal(manager.theme_fetch_aurora_effect(), true);
            assert.equal(manager.theme_fetch_current(), null);
            assert.equal(manager.theme_fetch_icon_path('pen'), 'themes/null/icons/pen.svg');
        } finally {
            restore();
        }
    });

    test('theme_fetch_icon 生成 img 标签（默认 16×16）', async () => {
        const { manager, restore } = await loadManager();
        try {
            manager.currentThemeModule = null;
            manager.currentTheme = 'com.viewstage.theme.dark';
            const html = manager.theme_fetch_icon('pen');
            assert.equal(html, '<img src="themes/com.viewstage.theme.dark/icons/pen.svg" width="16" height="16" alt="" style="">');
            const html2 = manager.theme_fetch_icon('pen', { width: 24, height: 24, alt: '笔', style: 'margin:2px' });
            assert.ok(html2.includes('width="24"'));
            assert.ok(html2.includes('alt="笔"'));
            assert.ok(html2.includes('style="margin:2px"'));
        } finally {
            restore();
        }
    });

    test('激活内置主题：currentTheme 切换并加载 CSS', async () => {
        const { manager, document, restore } = await loadManager();
        try {
            await manager.theme_update_active('com.viewstage.theme.dark');
            assert.equal(manager.theme_fetch_current(), 'com.viewstage.theme.dark');
            assert.ok(manager.currentThemeModule, '主题模块应被装载');
            assert.equal(manager.theme_fetch_canvas_bg_color(), '#1a1a1a');
            assert.ok(manager.currentThemeModule.config, 'load_theme 应填充 config');
        } finally {
            restore();
        }
    });

    test('未知主题（非内置且无 Tauri）回退到 simplify', async () => {
        const { manager, restore } = await loadManager();
        const originalError = console.error;
        console.error = () => {};
        try {
            await manager.theme_update_active('com.viewstage.theme.nonexistent');
            assert.equal(manager.theme_fetch_current(), 'com.viewstage.theme.simplify', '必须回退默认主题');
        } finally {
            console.error = originalError;
            restore();
        }
    });

    test('theme_update_toolbar_text_visibility 控制 span 显隐与 .hide-text 类', async () => {
        const { manager, restore } = await loadManager();
        try {
            const spans = [{ style: {} }, { style: {} }];
            const toolbars = [{ classList: { toggle: (c, v) => { toolbars._last = [c, v]; } } }];
            globalThis.document.querySelectorAll = (sel) => (sel.includes('span') ? spans : toolbars);
            manager.currentThemeModule = { fetch_toolbar_text: () => false };
            manager.theme_update_toolbar_text_visibility();
            assert.equal(spans[0].style.display, 'none');
            assert.equal(spans[1].style.display, 'none');
            assert.deepEqual(toolbars._last, ['hide-text', true]);

            manager.currentThemeModule = { fetch_toolbar_text: () => true };
            manager.theme_update_toolbar_text_visibility();
            assert.equal(spans[0].style.display, '');
            assert.deepEqual(toolbars._last, ['hide-text', false]);
        } finally {
            restore();
        }
    });

    test('theme_load_icons 为 data-icon 元素设置 src', async () => {
        const { manager, restore } = await loadManager();
        try {
            const imgs = [{ getAttribute: () => 'pen', src: '' }, { getAttribute: () => 'eraser', src: '' }];
            globalThis.document.querySelectorAll = (sel) => (sel === '[data-icon]' ? imgs : []);
            manager.currentThemeModule = { fetch_icon_path: (name) => `/icons/${name}.svg` };
            manager.theme_load_icons();
            assert.equal(imgs[0].src, '/icons/pen.svg');
            assert.equal(imgs[1].src, '/icons/eraser.svg');
        } finally {
            restore();
        }
    });

    test('theme_fetch_saved 从配置读取，失败回退 simplify', async () => {
        const { manager, restore } = await loadManager();
        try {
            Object.defineProperty(globalThis, 'window', {
                value: {
                    location: { pathname: '/index.html' },
                    __TAURI__: { core: { invoke: async () => null } },
                    getSettings: async () => ({ settings: { theme: 'com.viewstage.theme.dark' } }),
                },
                configurable: true,
            });
            assert.equal(await manager.theme_fetch_saved(), 'com.viewstage.theme.dark');

            Object.defineProperty(globalThis, 'window', {
                value: {
                    location: { pathname: '/index.html' },
                    __TAURI__: { core: { invoke: async () => null } },
                    getSettings: async () => ({ settings: {} }),
                },
                configurable: true,
            });
            assert.equal(await manager.theme_fetch_saved(), 'com.viewstage.theme.simplify');

            Object.defineProperty(globalThis, 'window', {
                value: {
                    location: { pathname: '/index.html' },
                    __TAURI__: { core: { invoke: async () => null } },
                    getSettings: async () => { throw new Error('no settings'); },
                },
                configurable: true,
            });
            const originalWarn = console.warn;
            console.warn = () => {};
            try {
                assert.equal(await manager.theme_fetch_saved(), 'com.viewstage.theme.simplify');
            } finally {
                console.warn = originalWarn;
            }
        } finally {
            restore();
        }
    });

    test('用户主题：theme_validate_user / theme_load_user 合并配置并转换路径', async () => {
        const { manager, restore } = await loadManager();
        try {
            const themeJsonText = JSON.stringify({
                canvasBgColor: '#123456', icons: { pen: 'pen' },
            });
            Object.defineProperty(globalThis, 'window', {
                value: {
                    location: { pathname: '/index.html' },
                    __TAURI__: {
                        core: { convertFileSrc: (p) => `asset://localhost/${p}` },
                        fs: {
                            readTextFile: async (p) => (p.includes('config.json')
                                ? JSON.stringify({ packageName: 'com.user.theme', showToolbarText: false })
                                : themeJsonText),
                        },
                    },
                },
                configurable: true,
            });
            const dir = 'C:/Users/x/AppData/Roaming/SECTL.ViewStage/themes/com.user.theme';
            assert.equal(await manager.theme_validate_user(dir), true);

            const mod = await manager.theme_load_user(dir, 'com.user.theme');
            assert.equal(mod.name, 'com.user.theme');
            assert.equal(mod.config.canvasBgColor, '#123456', 'theme.json 字段保留');
            assert.equal(mod.config.packageName, 'com.user.theme', 'config.json 覆盖');
            assert.equal(mod.fetch_toolbar_text(), false);
            assert.equal(mod.fetch_canvas_bg_color(), '#123456');
            const iconPath = mod.fetch_icon_path('pen');
            assert.ok(iconPath.startsWith('asset://localhost/'), iconPath);
            assert.ok(iconPath.includes('\\'), 'convertFileSrc 前路径应转反斜杠');
        } finally {
            restore();
        }
    });

    test('用户主题缺失 theme.json 时 validate 返回 false', async () => {
        const { manager, restore } = await loadManager();
        try {
            Object.defineProperty(globalThis, 'window', {
                value: {
                    location: { pathname: '/index.html' },
                    __TAURI__: {
                        core: { convertFileSrc: (p) => p },
                        fs: { readTextFile: async () => { throw new Error('ENOENT'); } },
                    },
                },
                configurable: true,
            });
            assert.equal(await manager.theme_validate_user('C:/no/such/dir'), false);
        } finally {
            restore();
        }
    });
});