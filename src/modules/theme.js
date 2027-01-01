/**
 * 主题管理器（2026-12 重构）
 *
 * 旧模型：一个「主题包」同时决定深浅色、背景色、图标集，切换 = 运行时 append <link>。
 * 新模型：正交维度全部写在 <html> 的属性上，CSS 用属性选择器响应：
 *
 *   <html data-mode="light|dark">       深浅色（system 由 matchMedia 解析后写成实色）
 *   <html data-accent="blue|…|custom">  强调色（custom 的 Hex 由 JS 写 inline 变量）
 *
 * 主题样式已按模块拆分到 src/css/（tokens.css + main/shared/settings/oobe 模块，
 * 由各 HTML 静态按序引入），因此这里不再 append/移除任何 <link>。工具栏文字（showToolbarText）与毛玻璃（blurEnabled）保持独立配置键，
 * 不塞进主题维度。
 *
 * 防闪烁：模块加载时只补齐缺失的 dataset，绝不无条件重置；缺失时优先用
 * localStorage['viewstage.theme.last']（HTML 内联引导脚本写过的同一份缓存）。
 * 配置是异步的，必须等 getSettings() 返回才应用——那之前页面已经按缓存上色。
 */

const THEME_MODES = ['light', 'dark', 'system'];

/** 预设强调色。hex/rgb/light 三件套必须与三份窗口 CSS 的 [data-accent] 一一对应。 */
const ACCENT_PRESETS = {
    blue: { hex: '#3b82f6', rgb: '59 130 246', light: '#6bb3ff' },
    green: { hex: '#10b981', rgb: '16 185 129', light: '#4ade80' },
    orange: { hex: '#f59e0b', rgb: '245 158 11', light: '#fbbf24' },
    red: { hex: '#ef4444', rgb: '239 68 68', light: '#f87171' },
    violet: { hex: '#8b5cf6', rgb: '139 92 246', light: '#a78bfa' },
    cyan: { hex: '#06b6d4', rgb: '6 182 212', light: '#22d3ee' },
    pink: { hex: '#ec4899', rgb: '236 72 153', light: '#f472b6' },
    slate: { hex: '#64748b', rgb: '100 116 139', light: '#94a3b8' },
};

/**
 * 图标别名表：代码用的名字 → 实际文件名。
 * 主题包删除后原 theme.json 的 icons 映射没有地方放了，但它不是可以顺手丢的
 * 「配置」：data-icon="about" / "undo" / "update" 等引用靠它才能落到真实文件
 * （info / reply / arrow-repeat）。少了它，按钮的 <img> 会 404，图标空白且无报错。
 * tests/theme.test.js 的「图标引用解析」用例守住这一条。
 *
 * scan → scan 是旧包遗留的死映射（图标目录没有 scan.svg，代码也不引用）；
 * 保留条目以维持 26 条别名表原样，测试允许「未被引用的别名目标可以不存在」。
 */
const ICON_ALIASES = {
    menu: 'justify',
    minimize: 'box-arrow-in-down-left',
    move: 'move',
    pen: 'pen',
    eraser: 'eraser',
    undo: 'reply',
    clear: 'file-earmark-break',
    camera: 'camera',
    'camera-fill': 'camera-fill',
    settings: 'gear',
    image: 'file-earmark-medical',
    file: 'File',
    folder: 'folder',
    close: 'arrow-bar-left',
    collapse: 'caret-down-fill',
    addFile: 'file-earmark',
    scan: 'scan',
    'app-settings': 'gear',
    'doc-scan': 'file-earmark',
    canvas: 'shapes',
    source: 'video',
    'theme-icon': 'color',
    'accent-custom': 'color-custom',
    about: 'info',
    github: 'github',
    'file-text': 'file-text',
    update: 'arrow-repeat',
};

/** 画布底色按解析后的模式给（旧 theme.json 的 canvasBgColor）。 */
const CANVAS_BG_BY_MODE = { light: '#ffffff', dark: '#1a1a1a' };

/** 无摄像头文案样式按模式派生（旧两个主题包的 noCameraMessage）。 */
const NO_CAMERA_STYLE_BY_MODE = {
    light: {
        textColor: '#1a1a1a',
        secondaryTextColor: 'rgba(0,0,0,0.6)',
        tertiaryTextColor: 'rgba(0,0,0,0.4)',
        textShadow: '0 1px 3px rgba(255,255,255,0.5)',
    },
    dark: {
        textColor: '#ffffff',
        secondaryTextColor: 'rgba(255,255,255,0.7)',
        tertiaryTextColor: 'rgba(255,255,255,0.5)',
        textShadow: '0 1px 3px rgba(0,0,0,0.5)',
    },
};

/**
 * 极光背景：两个旧主题包的 theme.json 都是 showAuroraEffect:false，即功能上线起
 * 就是关的。主题包删除后不能悄悄变成 true（那会让设置面板出现会动的背景）。
 */
const THEME_AURORA_EFFECT = false;

/** 防闪烁缓存：只保存解析后的实色 mode（system 已解析），供内联脚本与模块共用。 */
const THEME_STORAGE_KEY = 'viewstage.theme.last';

/** 旧主题包名 → mode（兼容 shim 用，Phase 9 删除）。 */
const LEGACY_THEME_TO_MODE = {
    'com.viewstage.theme.dark': 'dark',
    'com.viewstage.theme.simplify': 'light',
};

function _root() {
    return (typeof document !== 'undefined' && document.documentElement) ? document.documentElement : null;
}

function _storage() {
    try {
        return typeof localStorage !== 'undefined' ? localStorage : null;
    } catch (_) {
        return null; // 某些环境访问 localStorage 会抛 SecurityError
    }
}

function _read_last_appearance() {
    try {
        const storage = _storage();
        if (!storage) return {};
        const parsed = JSON.parse(storage.getItem(THEME_STORAGE_KEY) || 'null');
        return (parsed && typeof parsed === 'object') ? parsed : {};
    } catch (_) {
        return {};
    }
}

const ThemeManager = {
    _mode: 'light',
    _accent: 'blue',
    _accentCustom: '',
    _showToolbarText: false,
    _mediaQuery: null,
    _mediaListener: null,
    _modeListeners: [],
    _lastEmittedMode: null,
    _warnedLegacyUpdate: false,

    // ==================== 内部：幂等 DOM 写入 ====================

    /** dataset 相同不写（settings-changed 一次保存会应用多轮）。 */
    _set_dataset(root, key, value) {
        if (!root || !root.dataset) return;
        if (root.dataset[key] !== value) root.dataset[key] = value;
    },

    /** inline 变量相同不写。 */
    _set_style_prop(root, name, value) {
        if (!root || !root.style) return;
        const current = (typeof root.style.getPropertyValue === 'function')
            ? root.style.getPropertyValue(name) : '';
        if (current === value) return;
        if (typeof root.style.setProperty === 'function') root.style.setProperty(name, value);
    },

    /** inline 变量不存在时不写（removeProperty 对不存在的属性也是无害的，但避免无谓调用）。 */
    _remove_style_prop(root, name) {
        if (!root || !root.style) return;
        const current = (typeof root.style.getPropertyValue === 'function')
            ? root.style.getPropertyValue(name) : '';
        if (current === '') return;
        if (typeof root.style.removeProperty === 'function') root.style.removeProperty(name);
    },

    // ==================== 模式 ====================

    /**
     * light/dark 原样返回；system 用 matchMedia 解析；非法值与无 matchMedia 一律
     * 回落 light（与 Rust 默认值一致，不能悄悄变成 dark）。
     */
    theme_resolve_mode(mode) {
        if (mode === 'dark' || mode === 'light') return mode;
        if (mode !== 'system') return 'light';
        const mq = typeof window !== 'undefined' ? window.matchMedia : undefined;
        if (typeof mq === 'function') {
            try {
                if (mq('(prefers-color-scheme: dark)').matches) return 'dark';
            } catch (_) { /* 老 WebView 不支持该查询，回落 light */ }
        }
        return 'light';
    },

    /**
     * 应用模式偏好：data-mode 永远写解析后的实色（light/dark），system 只记录
     * 用户偏好并维护系统变化监听。
     */
    theme_apply_mode(mode) {
        const next = THEME_MODES.includes(mode) ? mode : 'light';
        this._mode = next;
        const resolved = this.theme_resolve_mode(next);
        const root = _root();
        if (root) {
            this._set_dataset(root, 'mode', resolved);
            this._sync_media_query();
        }
        this._emit_mode(resolved);
        return resolved;
    },

    /** system 模式下监听系统深浅色变化；非 system 时摘掉监听。 */
    _sync_media_query() {
        const canListen = this._mode === 'system'
            && typeof window !== 'undefined'
            && typeof window.matchMedia === 'function';
        if (!canListen) {
            if (this._mediaQuery && this._mediaListener) {
                try {
                    if (this._mediaQuery.removeEventListener) this._mediaQuery.removeEventListener('change', this._mediaListener);
                    else if (this._mediaQuery.removeListener) this._mediaQuery.removeListener(this._mediaListener);
                } catch (_) { /* ignore */ }
            }
            this._mediaQuery = null;
            this._mediaListener = null;
            return;
        }
        if (this._mediaQuery) return; // 已监听，不重复绑定
        try {
            this._mediaQuery = window.matchMedia('(prefers-color-scheme: dark)');
            this._mediaListener = () => {
                const next = this.theme_resolve_mode('system');
                const root = _root();
                if (root) this._set_dataset(root, 'mode', next);
                this._emit_mode(next);
            };
            if (this._mediaQuery.addEventListener) this._mediaQuery.addEventListener('change', this._mediaListener);
            else if (this._mediaQuery.addListener) this._mediaQuery.addListener(this._mediaListener);
        } catch (_) {
            this._mediaQuery = null;
            this._mediaListener = null;
        }
    },

    /** 模式解析结果变化时通知（画布底色等 JS inline 样式需要重刷）。返回取消函数。 */
    theme_on_mode_change(fn) {
        if (typeof fn !== 'function') return () => {};
        this._modeListeners.push(fn);
        return () => {
            const i = this._modeListeners.indexOf(fn);
            if (i >= 0) this._modeListeners.splice(i, 1);
        };
    },

    _emit_mode(resolved) {
        if (resolved === this._lastEmittedMode) return;
        this._lastEmittedMode = resolved;
        this._modeListeners.forEach(fn => {
            try { fn(resolved); } catch (_) { /* 单个监听器出错不影响其它 */ }
        });
    },

    /** 用户偏好原始值：light / dark / system。 */
    theme_fetch_mode() { return this._mode; },

    /** 当前实际生效的深浅色（system 已被解析）。 */
    theme_fetch_resolved_mode() {
        return this.theme_resolve_mode(this._mode);
    },

    // ==================== 强调色 ====================

    /** '#3b82f6' / '3b82f6' → '#3b82f6'；不合法返回 ''。 */
    theme_normalize_hex(value) {
        if (typeof value !== 'string') return '';
        const v = value.trim().replace(/^#/, '');
        if (!/^[0-9a-fA-F]{6}$/.test(v)) return '';
        return '#' + v.toLowerCase();
    },

    /** '#3b82f6' → '59 130 246'（供 rgb(var(--color-brand-accent-rgb) / alpha) 使用）。 */
    theme_hex_to_rgb(hex) {
        const norm = this.theme_normalize_hex(hex);
        if (!norm) return '';
        const n = norm.slice(1);
        return [0, 2, 4].map(i => parseInt(n.slice(i, i + 2), 16)).join(' ');
    },

    /**
     * 应用强调色：预设只写 data-accent（CSS 块给值）；custom 写三个 inline
     * 变量并设 data-accent="custom"。切回预设时撤掉 inline 变量。
     * 非法 custom hex 按 blue 处理。
     */
    theme_apply_accent(accent, customHex) {
        const root = _root();
        let custom = this.theme_normalize_hex(customHex);
        if (accent === 'custom' && !custom && this._accent === 'custom') {
            custom = this.theme_normalize_hex(this._accentCustom);
        }
        if (accent === 'custom' && custom) {
            this._accent = 'custom';
            this._accentCustom = custom;
            if (root) {
                this._set_dataset(root, 'accent', 'custom');
                this._set_style_prop(root, '--color-brand-accent', custom);
                this._set_style_prop(root, '--color-brand-accent-rgb', this.theme_hex_to_rgb(custom));
                this._set_style_prop(root, '--color-brand-accent-light',
                    `color-mix(in srgb, ${custom} 65%, white)`);
            }
            return 'custom';
        }
        const key = ACCENT_PRESETS[accent] ? accent : 'blue';
        this._accent = key;
        if (root) {
            this._set_dataset(root, 'accent', key);
            // custom 写的是 inline style，撤掉才能让 [data-accent] 生效。
            this._remove_style_prop(root, '--color-brand-accent');
            this._remove_style_prop(root, '--color-brand-accent-rgb');
            this._remove_style_prop(root, '--color-brand-accent-light');
        }
        return key;
    },

    theme_fetch_accent() { return this._accent; },

    theme_fetch_accent_hex() {
        if (this._accent === 'custom' && this._accentCustom) return this._accentCustom;
        return ACCENT_PRESETS[this._accent] ? ACCENT_PRESETS[this._accent].hex : ACCENT_PRESETS.blue.hex;
    },

    // ==================== 工具栏文字 ====================

    /** 用户级开关：立即反映到工具栏。 */
    theme_set_show_toolbar_text(show) {
        this._showToolbarText = show === true;
        this.theme_update_toolbar_text_visibility();
    },

    /** 是否显示工具栏文字；默认 false（两个旧主题包都是 showToolbarText:false）。 */
    theme_fetch_toolbar_text() { return this._showToolbarText === true; },

    /**
     * 切换工具栏文字标签显隐。JS 直接控制 span，CSS 的 .hide-text 只保留按钮尺寸调整。
     * 只写有变化的节点：一次设置保存会经过多轮应用。
     */
    theme_update_toolbar_text_visibility() {
        if (typeof document === 'undefined' || typeof document.querySelectorAll !== 'function') return;
        const show = this.theme_fetch_toolbar_text();
        document.querySelectorAll('.toolbar, .bb-toolbar').forEach(bar => {
            if (bar && typeof bar.querySelectorAll === 'function') {
                bar.querySelectorAll('.toolbar-btn span:not(img)').forEach(span => {
                    if (!span || !span.style) return;
                    const next = show ? '' : 'none';
                    if (span.style.display !== next) span.style.display = next;
                });
            }
            if (!bar || !bar.classList) return;
            if (typeof bar.classList.contains === 'function') {
                if (bar.classList.contains('hide-text') !== !show) bar.classList.toggle('hide-text', !show);
            } else {
                bar.classList.toggle('hide-text', !show);
            }
        });
    },

    // ==================== 图标 ====================

    /**
     * 图标解析唯一入口：别名表 → assets/icons/<name>.svg。
     * 所有 HTML 都在 src/ 根，路径相对页面根即可。
     */
    theme_fetch_icon_path(iconName) {
        const name = ICON_ALIASES[iconName] || iconName;
        return `assets/icons/${name}.svg`;
    },

    /** 生成图标的 img 标签 HTML 字符串。 */
    theme_fetch_icon(iconName, options = {}) {
        const { width = 16, height = 16, alt = '', style = '' } = options;
        const src = this.theme_fetch_icon_path(iconName);
        return `<img src="${src}" width="${width}" height="${height}" alt="${alt}" style="${style}">`;
    },

    /** 为所有 [data-icon] 元素同步 src；src 没变就不写（避免重复取图/解码）。 */
    theme_load_icons() {
        if (typeof document === 'undefined' || typeof document.querySelectorAll !== 'function') return;
        document.querySelectorAll('[data-icon]').forEach(img => {
            if (!img || typeof img.getAttribute !== 'function') return;
            const src = this.theme_fetch_icon_path(img.getAttribute('data-icon'));
            const current = img.getAttribute('src');
            if (current !== src) img.src = src;
        });
    },

    // ==================== 画布 / 其它查询 ====================

    theme_fetch_canvas_bg_color() {
        return CANVAS_BG_BY_MODE[this.theme_fetch_resolved_mode()] || CANVAS_BG_BY_MODE.light;
    },

    theme_fetch_no_camera_style() {
        return { ...(NO_CAMERA_STYLE_BY_MODE[this.theme_fetch_resolved_mode()] || NO_CAMERA_STYLE_BY_MODE.light) };
    },

    theme_fetch_aurora_effect() {
        return THEME_AURORA_EFFECT;
    },

    /** 兼容旧调用：旧实现返回主题包名，现在返回解析后的 mode。 */
    theme_fetch_current() {
        return this.theme_fetch_resolved_mode();
    },

    // ==================== 统一入口 ====================

    /**
     * 一次性应用外观设置。缺省键沿用上次值（settings-changed 的 payload 可能
     * 只是变更键的子集，也可能是全量）；其它键（摄像头、笔宽等）不进入主题分支。
     * 返回本次生效的摘要。
     */
    theme_apply_settings(settings) {
        const s = (settings && typeof settings === 'object') ? settings : {};
        if (s.themeMode !== undefined) this.theme_apply_mode(s.themeMode);
        if (s.themeAccent !== undefined || s.themeAccentCustom !== undefined) {
            const accent = s.themeAccent !== undefined ? s.themeAccent : this._accent;
            const custom = s.themeAccentCustom !== undefined ? s.themeAccentCustom : this._accentCustom;
            this.theme_apply_accent(accent, custom);
        }
        if (s.showToolbarText !== undefined) this.theme_set_show_toolbar_text(s.showToolbarText);
        this.theme_update_toolbar_text_visibility();
        this.theme_load_icons();
        this._persist_last_appearance();
        return {
            mode: this.theme_fetch_resolved_mode(),
            accent: this.theme_fetch_accent(),
            toolbarText: this.theme_fetch_toolbar_text(),
            canvasBgColor: this.theme_fetch_canvas_bg_color(),
        };
    },

    /** 防闪烁缓存：只写解析后的实色 mode。多窗口写同一份，值相同不写。 */
    _persist_last_appearance() {
        try {
            const storage = _storage();
            if (!storage) return;
            const value = JSON.stringify({
                mode: this.theme_fetch_resolved_mode(),
                accent: this._accent,
                custom: this._accent === 'custom' ? this._accentCustom : '',
            });
            if (storage.getItem(THEME_STORAGE_KEY) !== value) storage.setItem(THEME_STORAGE_KEY, value);
        } catch (_) { /* 隐私模式/配额满：缓存失败不影响外观 */ }
    },

    // ==================== 兼容 shim（Phase 9 删除） ====================

    /** 从 settings_cache 或 Tauri 读取设置对象；拿不到返回 null。 */
    async _fetch_settings() {
        if (typeof window === 'undefined') return null;
        if (typeof window.getSettings === 'function') {
            try {
                const result = await window.getSettings();
                if (result && typeof result === 'object' && result.settings) return result.settings;
                if (result && typeof result === 'object') return result;
            } catch (_) { /* 回落 invoke */ }
        }
        const invoke = window.__TAURI__ && window.__TAURI__.core && window.__TAURI__.core.invoke;
        if (typeof invoke === 'function') {
            try {
                const result = await invoke('settings_fetch_all');
                if (result && typeof result === 'object' && result.settings) return result.settings;
                return result || null;
            } catch (_) { /* ignore */ }
        }
        return null;
    },

    /**
     * 已废弃入口（OOBE 仍在调用）：不传主题名时读取设置并应用。
     * 传主题名时等价于 theme_update_active(themeName)。
     */
    async init(themeName = null) {
        if (themeName) return this.theme_update_active(themeName);
        const settings = await this._fetch_settings();
        return this.theme_apply_settings(settings || {});
    },

    /** 已废弃（兼容旧 init）：返回配置里的主题偏好键。 */
    async theme_fetch_saved() {
        const settings = await this._fetch_settings();
        if (!settings) return 'light';
        return settings.themeMode || settings.theme || 'light';
    },

    /**
     * 已废弃（main/init/settings/oobe 在 P4-P6 迁移）：
     * 旧主题包名 → mode，统一委托 theme_apply_settings。不注入 <link>。
     */
    async theme_update_active(themeName) {
        if (!this._warnedLegacyUpdate) {
            this._warnedLegacyUpdate = true;
            console.warn('[ThemeManager] theme_update_active 已废弃：请改用 theme_apply_settings({ themeMode, themeAccent, showToolbarText })');
        }
        let mode = LEGACY_THEME_TO_MODE[themeName];
        if (!mode) mode = THEME_MODES.includes(themeName) ? themeName : 'light';
        this.theme_apply_settings({ themeMode: mode });
        return this.theme_fetch_current();
    },
};

/** 只补齐缺失的 dataset；已有值（HTML 静态默认或内联引导脚本）一律不动。 */
function _bootstrap_theme() {
    if (typeof document === 'undefined' || !document.documentElement) return;
    const root = document.documentElement;
    const last = _read_last_appearance();
    const hasMode = !!(root.dataset && root.dataset.mode);
    const hasAccent = !!(root.dataset && root.dataset.accent);

    if (!hasMode) {
        ThemeManager.theme_apply_mode(last.mode === 'dark' ? 'dark' : 'light');
    } else {
        ThemeManager._mode = root.dataset.mode === 'dark' ? 'dark' : 'light';
        ThemeManager._lastEmittedMode = root.dataset.mode === 'dark' ? 'dark' : 'light';
    }

    if (!hasAccent) {
        ThemeManager.theme_apply_accent(
            typeof last.accent === 'string' ? last.accent : 'blue',
            last.custom || '',
        );
    } else if (root.dataset.accent === 'custom') {
        ThemeManager._accent = 'custom';
        const inline = (root.style && typeof root.style.getPropertyValue === 'function')
            ? root.style.getPropertyValue('--color-brand-accent') : '';
        ThemeManager._accentCustom = ThemeManager.theme_normalize_hex(inline)
            || ThemeManager.theme_normalize_hex(last.custom)
            || '';
        // 内联脚本写了 custom 但没有可用 hex：退回蓝色，避免三个变量为半套值。
        if (!ThemeManager._accentCustom) ThemeManager.theme_apply_accent('blue', '');
    } else {
        ThemeManager._accent = ACCENT_PRESETS[root.dataset.accent] ? root.dataset.accent : 'blue';
    }

    ThemeManager.theme_set_show_toolbar_text(false);
}

_bootstrap_theme();

if (typeof window !== 'undefined') window.ThemeManager = ThemeManager;
export default ThemeManager;
export { THEME_MODES, ACCENT_PRESETS, ICON_ALIASES };
