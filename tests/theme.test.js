/**
 * themes — 主题核心（mode / accent / 图标 / 初始化 / 兼容 shim）
 *
 * 2026-12 重构后重写：旧主题包模型（DarkTheme / SimplifyTheme 的 load_theme、
 * theme.json/config.json 清单、用户主题合并）已退役，相关用例整体删除；
 * 对应的行为由 mode/accent 用例覆盖。主题包目录本身在后续阶段删除。
 */
import { test, describe, beforeEach, afterEach } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, readdirSync, existsSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';
import './helpers/browser-prelude.js'; // 必须在主题模块之前安装 window/document 全局
import ThemeManager, { THEME_MODES, ACCENT_PRESETS, ICON_ALIASES } from '../src/modules/theme.js';

const here = dirname(fileURLToPath(import.meta.url));
const srcDir = join(here, '..', 'src');
const iconsDir = join(srcDir, 'assets', 'icons');
const CSS_DIR = join(srcDir, 'css');
const TOKENS_CSS = join(CSS_DIR, 'tokens.css');
const MAIN_TOOLBAR_CSS = join(CSS_DIR, 'main', '08-toolbar.css');

// ==================== 测试环境辅助 ====================

/** 替换 document.documentElement 为可观察的 stub（dataset + inline style）。 */
function makeRoot() {
    const styleProps = new Map();
    const root = {
        dataset: {},
        style: {
            setProperty: (name, value) => styleProps.set(name, String(value)),
            removeProperty: (name) => styleProps.delete(name),
            getPropertyValue: (name) => styleProps.get(name) || '',
        },
        _styleProps: styleProps,
    };
    globalThis.document.documentElement = root;
    return root;
}

function installMediaQuery(matches) {
    const mq = {
        matches,
        _listeners: [],
        addEventListener(type, fn) { if (type === 'change') this._listeners.push(fn); },
        removeEventListener(type, fn) {
            if (type !== 'change') return;
            const i = this._listeners.indexOf(fn);
            if (i >= 0) this._listeners.splice(i, 1);
        },
        _set(next) {
            this.matches = next;
            this._listeners.slice().forEach(fn => fn({ matches: next }));
        },
    };
    globalThis.window.matchMedia = () => mq;
    return mq;
}

let importSeq = 0;

beforeEach(() => {
    makeRoot();
    ThemeManager._modeListeners.length = 0;
    ThemeManager._lastEmittedMode = null;
    ThemeManager._mediaQuery = null;
    ThemeManager._mediaListener = null;
    ThemeManager._warnedLegacyUpdate = false;
    globalThis.document.querySelectorAll = () => [];
    delete globalThis.window.matchMedia;
    ThemeManager.theme_apply_mode('light');
    ThemeManager.theme_apply_accent('blue', '');
    ThemeManager.theme_set_show_toolbar_text(false);
});

afterEach(() => {
    try { delete globalThis.localStorage; } catch (_) { /* ignore */ }
    globalThis.window.ThemeManager = ThemeManager;
    delete globalThis.window.matchMedia;
});

// ==================== 常量 ====================

describe('常量', () => {
    test('THEME_MODES 三值', () => {
        assert.deepEqual(THEME_MODES, ['light', 'dark', 'system']);
    });

    test('src/themes 目录已彻底移除（样式并入窗口 CSS、模块迁入 modules、图标迁入 assets）', () => {
        assert.equal(existsSync(join(srcDir, 'themes')), false, 'src/themes 不应再存在');
    });

    test('ACCENT_PRESETS 8 键，且与 css/tokens.css 的 [data-accent] 一一对应', () => {
        // 三个窗口共用同一份令牌（src/css/tokens.css），强调色只维护这一处
        const css = readFileSync(TOKENS_CSS, 'utf8');
        const cssPresets = {};
        for (const m of css.matchAll(/:root\[data-accent="([^"]+)"\]\s*\{([^}]*)\}/g)) {
            const [, key, body] = m;
            const read = (name) => {
                const hit = body.match(new RegExp(`${name}\\s*:\\s*([^;]+);`));
                return hit ? hit[1].trim() : null;
            };
            cssPresets[key] = {
                hex: read('--color-brand-accent'),
                rgb: read('--color-brand-accent-rgb'),
                light: read('--color-brand-accent-light'),
            };
        }
        assert.deepEqual(
            Object.keys(cssPresets).sort(),
            Object.keys(ACCENT_PRESETS).sort(),
            'tokens.css 与 JS 的 accent key 集合必须一致',
        );
        for (const [key, preset] of Object.entries(ACCENT_PRESETS)) {
            assert.deepEqual(cssPresets[key], preset, `tokens.css 中 ${key} 的三件套必须与 JS 一致`);
        }
    });

    test('旧顶层 CSS 已拆分为 src/css/ 模块且原文件不再保留', () => {
        for (const legacy of ['styles.css', 'settings.css', 'oobe.css', 'blackboard.css']) {
            assert.equal(existsSync(join(srcDir, legacy)), false, `src/${legacy} 应已移除`);
        }
        assert.equal(existsSync(CSS_DIR), true, 'src/css 模块目录存在');
        const dirs = readdirSync(CSS_DIR, { withFileTypes: true }).filter((d) => d.isDirectory()).map((d) => d.name);
        for (const sub of ['main', 'settings', 'oobe', 'shared']) {
            assert.ok(dirs.includes(sub), `src/css/${sub} 存在`);
        }
    });

    test('主界面工具栏表面和状态使用主题令牌', () => {
        const css = readFileSync(MAIN_TOOLBAR_CSS, 'utf8');
        assert.match(css, /html\[data-window="main"\] \.toolbar-left[\s\S]*?background:\s*var\(--color-surface-elevated\)/);
        assert.match(css, /html\[data-window="main"\] \.toolbar-btn\.active\s*\{[^}]*--color-brand-accent-rgb/);
        assert.match(css, /html\[data-window="main"\] \.toolbar-btn\.primary-btn\s*\{[^}]*--color-brand-accent-rgb/);
    });
});

// ==================== mode ====================

describe('mode', () => {
    test('theme_apply_mode 把解析后的实色写进 <html data-mode>', () => {
        const root = globalThis.document.documentElement;
        assert.equal(ThemeManager.theme_apply_mode('dark'), 'dark');
        assert.equal(root.dataset.mode, 'dark');
        assert.equal(ThemeManager.theme_apply_mode('light'), 'light');
        assert.equal(root.dataset.mode, 'light');
    });

    test('system 由 matchMedia 解析，并监听系统变化', () => {
        const mq = installMediaQuery(true);
        assert.equal(ThemeManager.theme_apply_mode('system'), 'dark');
        assert.equal(ThemeManager.theme_fetch_mode(), 'system', '原始偏好仍是 system');
        assert.equal(globalThis.document.documentElement.dataset.mode, 'dark');

        mq._set(false);
        assert.equal(globalThis.document.documentElement.dataset.mode, 'light');
        assert.equal(ThemeManager.theme_fetch_resolved_mode(), 'light');
    });

    test('无 matchMedia 时 system 回落 light', () => {
        delete globalThis.window.matchMedia;
        assert.equal(ThemeManager.theme_resolve_mode('system'), 'light');
        assert.equal(ThemeManager.theme_apply_mode('system'), 'light');
        assert.equal(globalThis.document.documentElement.dataset.mode, 'light');
    });

    test('非法 mode 回落 light', () => {
        ThemeManager.theme_apply_mode('dark');
        assert.equal(ThemeManager.theme_apply_mode('neon'), 'light');
        assert.equal(ThemeManager.theme_fetch_mode(), 'light');
        assert.equal(ThemeManager.theme_fetch_resolved_mode(), 'light');
        assert.equal(globalThis.document.documentElement.dataset.mode, 'light');
    });

    test('theme_on_mode_change 只在解析结果变化时回调', () => {
        const seen = [];
        ThemeManager.theme_on_mode_change(m => seen.push(m));
        ThemeManager.theme_apply_mode('dark');
        ThemeManager.theme_apply_mode('dark'); // 幂等：不重复回调
        ThemeManager.theme_apply_mode('light');
        assert.deepEqual(seen, ['dark', 'light']);
    });

    test('切回固定模式时摘掉 matchMedia 监听', () => {
        const mq = installMediaQuery(false);
        ThemeManager.theme_apply_mode('system');
        assert.equal(mq._listeners.length, 1);
        ThemeManager.theme_apply_mode('dark');
        assert.equal(mq._listeners.length, 0);
    });
});

// ==================== accent ====================

describe('accent', () => {
    test('预设只写 dataset，并清除 custom 的 inline 变量', () => {
        const root = globalThis.document.documentElement;
        ThemeManager.theme_apply_accent('custom', '#ff0000');
        assert.equal(root._styleProps.get('--color-brand-accent'), '#ff0000');

        assert.equal(ThemeManager.theme_apply_accent('green'), 'green');
        assert.equal(root.dataset.accent, 'green');
        assert.equal(root._styleProps.has('--color-brand-accent'), false);
        assert.equal(root._styleProps.has('--color-brand-accent-rgb'), false);
        assert.equal(root._styleProps.has('--color-brand-accent-light'), false);
    });

    test('custom 写三个 inline 变量', () => {
        const root = globalThis.document.documentElement;
        assert.equal(ThemeManager.theme_apply_accent('custom', 'ff8800'), 'custom');
        assert.equal(root.dataset.accent, 'custom');
        assert.equal(root._styleProps.get('--color-brand-accent'), '#ff8800');
        assert.equal(root._styleProps.get('--color-brand-accent-rgb'), '255 136 0');
        assert.equal(root._styleProps.get('--color-brand-accent-light'), 'color-mix(in srgb, #ff8800 65%, white)');
    });

    test('非法 custom hex 回落 blue', () => {
        const root = globalThis.document.documentElement;
        assert.equal(ThemeManager.theme_apply_accent('custom', 'not-a-color'), 'blue');
        assert.equal(root.dataset.accent, 'blue');
        assert.equal(root._styleProps.size, 0);
    });

    test('未知预设回落 blue', () => {
        assert.equal(ThemeManager.theme_apply_accent('magenta'), 'blue');
        assert.equal(ThemeManager.theme_fetch_accent(), 'blue');
    });

    test('theme_normalize_hex 合法/非法', () => {
        assert.equal(ThemeManager.theme_normalize_hex('#3B82F6'), '#3b82f6');
        assert.equal(ThemeManager.theme_normalize_hex('3b82f6'), '#3b82f6');
        assert.equal(ThemeManager.theme_normalize_hex('  #abcdef  '), '#abcdef');
        assert.equal(ThemeManager.theme_normalize_hex('#fff'), '');
        assert.equal(ThemeManager.theme_normalize_hex('nope'), '');
        assert.equal(ThemeManager.theme_normalize_hex(null), '');
    });

    test('theme_hex_to_rgb', () => {
        assert.equal(ThemeManager.theme_hex_to_rgb('#3b82f6'), '59 130 246');
        assert.equal(ThemeManager.theme_hex_to_rgb('10b981'), '16 185 129');
        assert.equal(ThemeManager.theme_hex_to_rgb('bad'), '');
    });

    test('theme_fetch_accent_hex 预设与 custom', () => {
        ThemeManager.theme_apply_accent('green');
        assert.equal(ThemeManager.theme_fetch_accent_hex(), '#10b981');
        ThemeManager.theme_apply_accent('custom', '#abcdef');
        assert.equal(ThemeManager.theme_fetch_accent_hex(), '#abcdef');
    });

    test('custom 缺省 Hex 时保留当前自定义色', () => {
        ThemeManager.theme_apply_accent('custom', '#123456');
        assert.equal(ThemeManager.theme_apply_accent('custom'), 'custom');
        assert.equal(ThemeManager.theme_fetch_accent_hex(), '#123456');
        assert.equal(globalThis.document.documentElement._styleProps.get('--color-brand-accent-light'),
            'color-mix(in srgb, #123456 65%, white)');
    });
});

// ==================== 工具栏文字 ====================

describe('工具栏文字', () => {
    test('默认 false（旧两个主题包都是 showToolbarText:false）', () => {
        assert.equal(ThemeManager.theme_fetch_toolbar_text(), false);
    });

    test('true/false 控制 span display 与 .hide-text', () => {
        const span = { style: { _display: 'none', get display() { return this._display; }, set display(v) { this._display = v; } } };
        const classes = new Set(['hide-text']);
        const bar = {
            querySelectorAll: () => [span],
            classList: {
                contains: c => classes.has(c),
                toggle: (c, force) => { if (force) classes.add(c); else classes.delete(c); },
            },
        };
        globalThis.document.querySelectorAll = () => [bar];

        ThemeManager.theme_set_show_toolbar_text(true);
        assert.equal(span.style.display, '');
        assert.equal(classes.has('hide-text'), false);

        ThemeManager.theme_set_show_toolbar_text(false);
        assert.equal(span.style.display, 'none');
        assert.equal(classes.has('hide-text'), true);
    });

    test('重复调用不重复写 DOM', () => {
        let spanWrites = 0;
        let classToggles = 0;
        const span = { style: { _display: 'none', get display() { return this._display; }, set display(v) { spanWrites++; this._display = v; } } };
        const classes = new Set(['hide-text']);
        const bar = {
            querySelectorAll: () => [span],
            classList: {
                contains: c => classes.has(c),
                toggle: (c, force) => { classToggles++; if (force) classes.add(c); else classes.delete(c); },
            },
        };
        globalThis.document.querySelectorAll = () => [bar];

        ThemeManager.theme_set_show_toolbar_text(true);
        const afterFirst = { spanWrites, classToggles };
        assert.equal(afterFirst.spanWrites, 1);
        assert.equal(afterFirst.classToggles, 1);

        ThemeManager.theme_set_show_toolbar_text(true);
        assert.equal(spanWrites, afterFirst.spanWrites);
        assert.equal(classToggles, afterFirst.classToggles);
    });
});

// ==================== 图标 ====================

describe('图标', () => {
    test('别名解析与未登记名透传', () => {
        assert.equal(ThemeManager.theme_fetch_icon_path('undo'), 'assets/icons/reply.svg');
        assert.equal(ThemeManager.theme_fetch_icon_path('settings'), 'assets/icons/gear.svg');
        assert.equal(ThemeManager.theme_fetch_icon_path('unknown-icon'), 'assets/icons/unknown-icon.svg');
    });

    test('theme_fetch_icon 生成 img 标签（默认 16×16）', () => {
        assert.equal(
            ThemeManager.theme_fetch_icon('pen'),
            '<img src="assets/icons/pen.svg" width="16" height="16" alt="" style="">',
        );
        const custom = ThemeManager.theme_fetch_icon('pen', { width: 24, height: 24, alt: '笔', style: 'margin:2px' });
        assert.ok(custom.includes('width="24"'));
        assert.ok(custom.includes('height="24"'));
        assert.ok(custom.includes('alt="笔"'));
        assert.ok(custom.includes('style="margin:2px"'));
    });

    test('theme_load_icons 只对 src 变化的元素赋值', () => {
        let writes = 0;
        const makeImg = (name, src) => ({
            _src: src,
            getAttribute(key) {
                if (key === 'data-icon') return name;
                if (key === 'src') return this._src;
                return null;
            },
            get src() { return this._src; },
            set src(value) { writes++; this._src = value; },
        });
        const imgs = [
            makeImg('undo', 'assets/icons/reply.svg'), // 已是最新：不写
            makeImg('pen', ''),                          // 需要写
        ];
        globalThis.document.querySelectorAll = sel => (sel === '[data-icon]' ? imgs : []);

        ThemeManager.theme_load_icons();
        assert.equal(writes, 1);
        assert.equal(imgs[1].src, 'assets/icons/pen.svg');

        ThemeManager.theme_load_icons();
        assert.equal(writes, 1, '第二次全部相同，不应再写');
    });

    test('ICON_ALIASES ≥ 26 条', () => {
        assert.ok(Object.keys(ICON_ALIASES).length >= 26);
    });

    test('图标引用解析：src/ 的三种引用写法经别名后都落到真实文件', () => {
        const walk = (dir) => readdirSync(dir, { withFileTypes: true }).flatMap(entry => {
            const full = join(dir, entry.name);
            return entry.isDirectory() ? walk(full) : [full];
        });
        const patterns = [
            /data-icon=["']([^"'<>${}]+)["']/g,                              // HTML 属性
            /setAttribute\(\s*['"]data-icon['"]\s*,\s*['"]([^'"]+)['"]\s*\)/g, // JS 动态设置
            /theme_fetch_icon(?:_path)?\(\s*['"]([^'"]+)['"]/g,               // JS 查询
        ];
        const refs = new Set();
        for (const file of walk(srcDir).filter(f => /\.(js|html)$/.test(f))) {
            const text = readFileSync(file, 'utf8');
            // 先用廉价子串判断，避免在 65 个大文件上跑带回溯的正则。
            const hasDataIcon = text.includes('data-icon');
            const hasFetchIcon = text.includes('theme_fetch_icon');
            if (!hasDataIcon && !hasFetchIcon) continue;
            const applicable = [];
            if (hasDataIcon) applicable.push(patterns[0], patterns[1]);
            if (hasFetchIcon) applicable.push(patterns[2]);
            for (const pattern of applicable) {
                pattern.lastIndex = 0;
                for (const m of text.matchAll(pattern)) refs.add(m[1]);
            }
        }
        assert.ok(refs.size > 20, `应扫到足够多的图标引用（实际 ${refs.size}）`);

        for (const name of refs) {
            const target = ICON_ALIASES[name] || name;
            assert.ok(existsSync(join(iconsDir, `${target}.svg`)), `引用 ${name} → ${target}.svg 不存在`);
        }
        // 死映射（如 scan）允许目标不存在，但必须没有调用方引用。
        for (const [alias, target] of Object.entries(ICON_ALIASES)) {
            if (!existsSync(join(iconsDir, `${target}.svg`))) {
                assert.ok(!refs.has(alias), `别名 ${alias} 的目标不存在，却被引用了`);
            }
        }
    });
});

// ==================== 画布 / 其它查询 ====================

describe('画布 / 其它查询', () => {
    test('theme_fetch_canvas_bg_color 按解析模式', () => {
        ThemeManager.theme_apply_mode('light');
        assert.equal(ThemeManager.theme_fetch_canvas_bg_color(), '#ffffff');
        ThemeManager.theme_apply_mode('dark');
        assert.equal(ThemeManager.theme_fetch_canvas_bg_color(), '#1a1a1a');
    });

    test('theme_fetch_no_camera_style 四字段且随模式', () => {
        ThemeManager.theme_apply_mode('dark');
        const dark = ThemeManager.theme_fetch_no_camera_style();
        assert.deepEqual(Object.keys(dark).sort(), ['secondaryTextColor', 'tertiaryTextColor', 'textColor', 'textShadow']);
        assert.equal(dark.textColor, '#ffffff');

        ThemeManager.theme_apply_mode('light');
        const light = ThemeManager.theme_fetch_no_camera_style();
        assert.equal(light.textColor, '#1a1a1a');
        assert.equal(light.textShadow, '0 1px 3px rgba(255,255,255,0.5)');
    });

    test('theme_fetch_aurora_effect 恒 false', () => {
        assert.equal(ThemeManager.theme_fetch_aurora_effect(), false);
        ThemeManager.theme_apply_mode('dark');
        assert.equal(ThemeManager.theme_fetch_aurora_effect(), false);
    });

    test('theme_fetch_current 返回 resolved mode（旧 API 兼容）', () => {
        ThemeManager.theme_apply_mode('dark');
        assert.equal(ThemeManager.theme_fetch_current(), 'dark');
    });
});

// ==================== theme_apply_settings ====================

describe('theme_apply_settings', () => {
    test('缺省键沿用上次值，不重置', () => {
        ThemeManager.theme_apply_settings({ themeMode: 'dark', themeAccent: 'green' });
        ThemeManager.theme_apply_settings({ showToolbarText: true });
        assert.equal(ThemeManager.theme_fetch_resolved_mode(), 'dark');
        assert.equal(ThemeManager.theme_fetch_accent(), 'green');
        assert.equal(ThemeManager.theme_fetch_toolbar_text(), true);
    });

    test('全量 payload 幂等：dataset 与 inline 变量不重复写', () => {
        const root = globalThis.document.documentElement;
        let modeWrites = 0;
        let modeValue = root.dataset.mode;
        Object.defineProperty(root.dataset, 'mode', {
            get: () => modeValue,
            set: v => { modeWrites++; modeValue = v; },
            configurable: true,
        });
        let accentWrites = 0;
        let accentValue = root.dataset.accent;
        Object.defineProperty(root.dataset, 'accent', {
            get: () => accentValue,
            set: v => { accentWrites++; accentValue = v; },
            configurable: true,
        });
        let styleWrites = 0;
        const rawSet = root.style.setProperty;
        root.style.setProperty = (name, value) => { styleWrites++; rawSet(name, value); };

        const full = {
            themeMode: 'dark',
            themeAccent: 'custom',
            themeAccentCustom: '#123456',
            showToolbarText: true,
            cameraWidth: 1920, // 不相关键：不得影响主题
            penWidth: 5,
        };
        ThemeManager.theme_apply_settings(full);
        const first = { modeWrites, accentWrites, styleWrites };
        assert.ok(first.modeWrites >= 1);
        assert.ok(first.accentWrites >= 1);
        assert.equal(first.styleWrites, 3);

        ThemeManager.theme_apply_settings(full);
        assert.equal(modeWrites, first.modeWrites, 'data-mode 不应重复写');
        assert.equal(accentWrites, first.accentWrites, 'data-accent 不应重复写');
        assert.equal(styleWrites, first.styleWrites, 'inline 变量不应重复写');
    });

    test('返回生效摘要', () => {
        const summary = ThemeManager.theme_apply_settings({ themeMode: 'system', themeAccent: 'red', showToolbarText: false });
        assert.deepEqual(summary, {
            mode: 'light',
            accent: 'red',
            toolbarText: false,
            canvasBgColor: '#ffffff',
        });
    });

    test('不相关键不进入主题分支', () => {
        ThemeManager.theme_apply_settings({ themeMode: 'dark', themeAccent: 'pink' });
        ThemeManager.theme_apply_settings({ cameraWidth: 640, penWidth: 9, blurEnabled: true });
        assert.equal(ThemeManager.theme_fetch_resolved_mode(), 'dark');
        assert.equal(ThemeManager.theme_fetch_accent(), 'pink');
    });

    test('解析结果写回 localStorage（只存 resolved mode）', () => {
        const store = new Map();
        Object.defineProperty(globalThis, 'localStorage', {
            value: { getItem: k => (store.has(k) ? store.get(k) : null), setItem: (k, v) => store.set(k, v) },
            configurable: true,
        });
        ThemeManager.theme_apply_settings({ themeMode: 'dark', themeAccent: 'violet' });
        assert.deepEqual(JSON.parse(store.get('viewstage.theme.last')), {
            mode: 'dark',
            accent: 'violet',
            custom: '',
        });
    });

    test('从不注入 <link>（旧主题包机制已退役）', () => {
        let appended = 0;
        const oldHead = globalThis.document.head;
        globalThis.document.head = { appendChild: () => { appended++; } };
        try {
            for (let i = 0; i < 10; i++) {
                ThemeManager.theme_apply_settings({ themeMode: 'dark', themeAccent: 'blue', showToolbarText: false });
            }
        } finally {
            globalThis.document.head = oldHead;
        }
        assert.equal(appended, 0);
    });
});

// ==================== 旧 API 兼容 shim ====================

describe('旧 API 兼容 shim（Phase 9 删除）', () => {
    test('theme_update_active 映射旧主题包名，且只警告一次', async () => {
        const originalWarn = console.warn;
        const warns = [];
        console.warn = (...args) => warns.push(args.join(' '));
        try {
            await ThemeManager.theme_update_active('com.viewstage.theme.dark');
            assert.equal(ThemeManager.theme_fetch_resolved_mode(), 'dark');
            assert.equal(globalThis.document.documentElement.dataset.mode, 'dark');

            await ThemeManager.theme_update_active('com.viewstage.theme.simplify');
            assert.equal(ThemeManager.theme_fetch_resolved_mode(), 'light');

            await ThemeManager.theme_update_active('com.viewstage.theme.unknown');
            assert.equal(ThemeManager.theme_fetch_resolved_mode(), 'light');

            assert.equal(warns.length, 1, '废弃警告只打一次');
        } finally {
            console.warn = originalWarn;
        }
    });

    test('theme_update_active 返回可 await 的 Promise', async () => {
        const result = ThemeManager.theme_update_active('dark');
        assert.ok(result && typeof result.then === 'function');
        assert.equal(await result, 'dark');
    });

    test('init() 读取设置并应用（OOBE 兼容）', async () => {
        globalThis.window.getSettings = async () => ({
            settings: { themeMode: 'dark', themeAccent: 'cyan' },
        });
        await ThemeManager.init();
        assert.equal(ThemeManager.theme_fetch_resolved_mode(), 'dark');
        assert.equal(ThemeManager.theme_fetch_accent(), 'cyan');
    });

    test('init(themeName) 等价于 theme_update_active', async () => {
        await ThemeManager.init('com.viewstage.theme.dark');
        assert.equal(ThemeManager.theme_fetch_resolved_mode(), 'dark');
    });

    test('theme_fetch_saved 读取 themeMode', async () => {
        globalThis.window.getSettings = async () => ({
            settings: { themeMode: 'system' },
        });
        assert.equal(await ThemeManager.theme_fetch_saved(), 'system');
    });

    test('旧查询方法仍全部存在', () => {
        const names = [
            'theme_fetch_toolbar_text',
            'theme_fetch_canvas_bg_color',
            'theme_fetch_no_camera_style',
            'theme_fetch_aurora_effect',
            'theme_fetch_icon_path',
            'theme_fetch_icon',
            'theme_load_icons',
            'theme_update_toolbar_text_visibility',
            'theme_fetch_current',
        ];
        for (const name of names) assert.equal(typeof ThemeManager[name], 'function', name);
    });
});

// ==================== 模块加载引导（防闪烁） ====================

describe('模块加载引导（防闪烁）', () => {
    const importFresh = () => import(`../src/modules/theme.js?bootstrap=${++importSeq}`);

    function withStorage(entries) {
        const store = new Map(Object.entries(entries));
        Object.defineProperty(globalThis, 'localStorage', {
            value: {
                getItem: k => (store.has(k) ? store.get(k) : null),
                setItem: (k, v) => store.set(k, v),
            },
            configurable: true,
        });
        return store;
    }

    test('dataset 缺失时用 localStorage 缓存立即上色', async () => {
        const root = makeRoot();
        withStorage({
            'viewstage.theme.last': JSON.stringify({ mode: 'dark', accent: 'custom', custom: '#ff0000' }),
        });
        const mod = await importFresh();
        assert.equal(root.dataset.mode, 'dark');
        assert.equal(root.dataset.accent, 'custom');
        assert.equal(root._styleProps.get('--color-brand-accent'), '#ff0000');
        assert.equal(root._styleProps.get('--color-brand-accent-rgb'), '255 0 0');
        assert.equal(mod.default.theme_fetch_resolved_mode(), 'dark');
        assert.equal(mod.default.theme_fetch_accent(), 'custom');
    });

    test('已有 dataset（内联脚本已写）时绝不重置', async () => {
        const root = makeRoot();
        root.dataset.mode = 'dark';
        root.dataset.accent = 'green';
        withStorage({
            'viewstage.theme.last': JSON.stringify({ mode: 'light', accent: 'pink' }),
        });
        const mod = await importFresh();
        assert.equal(root.dataset.mode, 'dark');
        assert.equal(root.dataset.accent, 'green');
        assert.equal(mod.default.theme_fetch_resolved_mode(), 'dark');
        assert.equal(mod.default.theme_fetch_accent(), 'green');
    });

    test('无缓存时默认 light + blue', async () => {
        const root = makeRoot();
        const mod = await importFresh();
        assert.equal(root.dataset.mode, 'light');
        assert.equal(root.dataset.accent, 'blue');
        assert.equal(mod.default.theme_fetch_mode(), 'light');
        assert.equal(mod.default.theme_fetch_accent(), 'blue');
    });
});
