/**
 * tools/ui-sweep/tauri-stub.js
 *
 * 无头浏览器巡检用的 Tauri IPC 桩：在真实页面脚本之前注入
 * （CDP Page.addScriptToEvaluateOnNewDocument），只模拟前端会调用的接口，
 * 不模拟任何业务逻辑。所有调用记录在 window.__UI_SWEEP__ 里供断言。
 */
(() => {
    'use strict';

    const settings = {
        language: 'zh-CN',
        theme: 'com.viewstage.theme.dark',
        annotationBackend: 'webgpu',
        penWidth: 5,
        eraserSize: 15,
        penEffectMode: 'limited',
        penMinWidthRatio: 0.4,
        penTailDuration: 30,
        penColors: ['#ef4444', '#f97316', '#eab308', '#22c55e', '#06b6d4', '#3b82f6',
            '#6366f1', '#a855f7', '#ec4899', '#f43f5e', '#14b8a6', '#64748b',
            '#1e293b', '#000000', '#ffffff'],
        penSizePresets: [2, 5, 10, 15, 21],
        eraserSizePresets: [5, 15, 25, 38, 50],
        dprMin: 1,
        dprMax: 4,
        dprStep: 0.25,
        dprLimit: 2,
        baseDpr: 1,
        canvasBgColor: '#2a2a2a',
        palmEraserEnabled: false,
        momentumEnabled: true,
        pinchMomentumEnabled: false,
        momentumLevel: 'normal',
        pinchZoomV2: true,
        pinchZoomV2Migrated: true,
        eraserSpeedEnabled: false,
        blackboardEnabled: true,
        blurEnabled: false,
        developerMode: false,
        perfMonitorEnabled: false,
        telemetryEnabled: false,
        memreductCleanEnabled: false,
        autoCheckUpdate: false,
        frameRateMode: 'high',
        defaultRotation: 0,
        defaultCamera: '',
        cameraWidth: 1280,
        cameraHeight: 720,
        mirror: false,
        autoClearCacheDays: 15,
        overlayDpr: 0,
        maxScaleImage: 4,
        gestureFrameDelta: 60,
        restoreLastDoc: false,
        docReaderDefaultZoom: 1,
        docReaderMinimizeButton: true,
        docReaderFileAssociation: true,
        docReaderRestoreState: true,
        memclean: { mask: 231 },
    };

    const calls = [];
    const unknown = [];
    const events = [];

    const dirFor = (name) => `C:/Users/GBZ/AppData/Local/Temp/opencode/ui-sweep/${name}`;

    const table = {
        settings_fetch_all: () => ({ settings, recovered: [] }),
        config_fetch: () => settings,
        config_fetch_default: () => settings,
        dir_fetch_cache: () => dirFor('cache'),
        dir_fetch_config: () => dirFor('config'),
        dir_fetch_pictures_viewstage: () => dirFor('pics'),
        oobe_check_active: () => false,
        window_hide_splashscreen: () => true,
        cache_validate_auto_clear: () => null,
        camera_light_detect_and_save: () => false,
        camera_light_on: () => true,
        camera_light_off: () => true,
        theme_fetch_all: () => ({ themes: [], active: settings.theme }),
        theme_load: () => null,
        theme_apply: () => null,
        update_fetch_check: () => ({ available: false }),
        telemetry_get_enabled: () => false,
        main_signal_loaded: () => true,
        window_show_settings: () => true,
        window_minimize: () => true,
        window_close: () => true,
        window_toggle_fullscreen: () => true,
        app_get_version: () => '0.0.0-sweep',
        app_fetch_version: () => '0.0.0-sweep',
        cache_fetch_size: () => 0,
        mirror_fetch_state: () => false,
        theme_list_user: () => [],
        settings_save_all_local: (args) => { Object.assign(settings, (args && args.settings) || args || {}); return { ok: true }; },
        settings_save_all: (args) => { Object.assign(settings, (args && args.settings) || args || {}); return { ok: true }; },
        dev_get_info: () => ({}),
    };

    function invoke(command, args) {
        calls.push({ command, args: args || null });
        const fn = table[command];
        if (fn) {
            try { return Promise.resolve(fn(args)); } catch (err) { return Promise.reject(err); }
        }
        unknown.push(command);
        return Promise.resolve(null);
    }

    const noop = async () => {};
    const unlisten = async () => () => {};

    const windowHandle = {
        minimize: noop,
        hide: noop,
        show: noop,
        close: noop,
        destroy: noop,
        setFullscreen: noop,
        isFullscreen: async () => false,
        setAlwaysOnTop: noop,
        startDragging: noop,
        onCloseRequested: unlisten,
        onResized: unlisten,
        onMoved: unlisten,
        onFocusChanged: unlisten,
        listen: unlisten,
    };

    window.__UI_SWEEP__ = { settings, calls, unknown, events, errors: [] };
    window.addEventListener('error', (e) => {
        window.__UI_SWEEP__.errors.push(String((e.error && (e.error.stack || e.error.message)) || e.message || e));
    });
    window.addEventListener('unhandledrejection', (e) => {
        const r = e.reason;
        window.__UI_SWEEP__.errors.push(String((r && (r.stack || r.message)) || r));
    });

    // 未加载 settings_cache.js 的页面（如 oobe.html）也应有可用的 getSettings
    if (typeof window.getSettings !== 'function') {
        window.getSettings = async () => ({ settings: { ...settings }, recovered: [] });
    }

    window.__TAURI__ = {
        core: {
            invoke,
            convertFileSrc: (p) => p,
        },
        event: {
            listen: async (name, cb) => { events.push(name); return () => {}; },
            once: async (name, cb) => { events.push(name); return () => {}; },
            emit: async (name, payload) => { events.push(`emit:${name}`); },
        },
        dialog: {
            open: async () => null,
            save: async () => null,
            message: async () => {},
            ask: async () => false,
            confirm: async () => false,
        },
        fs: {
            readTextFile: async () => '',
            writeTextFile: async () => {},
            readFile: async () => new Uint8Array(),
            writeFile: async () => {},
            exists: async () => false,
            readDir: async () => [],
            remove: async () => {},
            mkdir: async () => {},
        },
        webview: {
            getCurrentWebview: () => ({
                onDragDropEvent: unlisten,
                listen: unlisten,
                setZoom: noop,
            }),
        },
        window: { getCurrentWindow: () => windowHandle },
        app: { getName: async () => 'ViewStage', getVersion: async () => '0.0.0-sweep' },
        path: {
            appConfigDir: async () => dirFor('config'),
            appDataDir: async () => dirFor('data'),
            tempDir: async () => dirFor('tmp'),
        },
        process: { relaunch: async () => {} },
    };
})();
