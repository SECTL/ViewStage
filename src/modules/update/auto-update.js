/**
 * auto-update.js -- 自动检查更新 + 后台静默下载（ViewStage 适配版）
 *
 * 参考 ViewPDF 的同名控制器，去掉本项目没有的通道 / updater 概念，只保留：
 *   - 启动后延迟约 10 秒检查一次，之后每 6 小时复查；
 *   - 上次检查时间写入 localStorage，频繁重启不会反复请求；
 *   - 有更新时复用 update.js 的 startDownload 在后台下载；
 *   - 下载完成只进入 ready 状态并提示用户，绝不自动安装；
 *   - 网络失败静默处理（console.warn），不影响设置页的手动更新流程。
 *
 * 状态通过订阅者与 Tauri 事件（auto-update-state）暴露给主窗口 / 设置窗口。
 */
import { checkForUpdate, startDownload, installDownload, onProgress, offProgress } from './update.js';

/** 周期复查间隔：6 小时。 */
export const AUTO_UPDATE_CHECK_INTERVAL_MS = 6 * 60 * 60 * 1000;
/** 启动后首次检查的延迟：10 秒，避开启动高峰。 */
export const AUTO_UPDATE_START_DELAY_MS = 10 * 1000;
/** 状态事件名，设置窗口监听它刷新更新页。 */
export const AUTO_UPDATE_STATE_EVENT = 'auto-update-state';

/** 上次检查时间戳（节流用）。 */
const LAST_CHECK_KEY = 'viewstage.autoUpdate.lastCheck';
/** 最近一次状态快照（设置窗口晚于主窗口打开时读取）。 */
const STATE_KEY = 'viewstage.autoUpdate.state';

function storage_get(key) {
    try { return window.localStorage.getItem(key); } catch (_) { return null; }
}

function storage_set(key, value) {
    try { window.localStorage.setItem(key, value); } catch (_) { /* 隐私模式等场景忽略 */ }
}

function default_emit_event(name, payload) {
    try {
        const ev = window.__TAURI__?.event;
        if (ev?.emit) ev.emit(name, payload).catch(() => {});
    } catch (_) { /* 非 Tauri 环境忽略 */ }
}

async function default_fetch_platform() {
    const invoke = window.__TAURI__?.core?.invoke;
    if (!invoke) return '';
    return await invoke('app_fetch_platform');
}

export function create_auto_update_controller(deps = {}) {
    let enabled = false;
    let downloadEnabled = true;
    let channel = 'stable';
    let phase = 'idle';
    let result = null;
    let progress = 0;
    let filePath = null;
    let error = '';
    let timer = null;
    let checkStarted = false;
    let checkedOnce = false;
    let readyNotified = false;

    const run_check = deps.check || checkForUpdate;
    const run_download = deps.download || startDownload;
    const run_install = deps.install || installDownload;
    const run_progress = deps.progress || onProgress;
    const run_stop_progress = deps.stop_progress || offProgress;
    const run_fetch_platform = deps.platform || default_fetch_platform;
    const emit_event = deps.emit_event || default_emit_event;
    const now = deps.now || (() => Date.now());
    const set_timer = deps.set_timer || ((fn, ms) => setTimeout(fn, ms));
    const clear_timer = deps.clear_timer || ((handle) => clearTimeout(handle));
    const get_item = deps.storage_get || storage_get;
    const set_item = deps.storage_set || storage_set;

    const listeners = [];

    function subscribe(fn) {
        if (typeof fn !== 'function') return () => {};
        listeners.push(fn);
        return () => {
            const index = listeners.indexOf(fn);
            if (index >= 0) listeners.splice(index, 1);
        };
    }

    function get_state() {
        return {
            enabled,
            downloadEnabled,
            phase,
            progress,
            error,
            checkedOnce,
            checkStarted,
            hasUpdate: !!(result && result.has_update),
            latestVersion: result?.latest_version || result?.release?.tag_name || '',
            filePath,
        };
    }

    function emit() {
        const state = get_state();
        set_item(STATE_KEY, JSON.stringify(state));
        listeners.forEach((fn) => {
            try { fn(state); } catch (_) { /* 单个订阅者出错不影响其它 */ }
        });
        try { emit_event(AUTO_UPDATE_STATE_EVENT, state); } catch (_) { /* 事件失败不影响主流程 */ }

        if (state.phase === 'ready') {
            if (!readyNotified) {
                readyNotified = true;
                try { deps.on_ready?.(state); } catch (e) { console.warn('[auto-update] on_ready failed:', e); }
            }
        } else {
            readyNotified = false;
        }
    }

    function schedule_next(delay_ms) {
        if (timer !== null) { clear_timer(timer); timer = null; }
        if (!enabled) return;
        timer = set_timer(() => {
            timer = null;
            check();
        }, delay_ms);
    }

    /**
     * 按上次检查时间安排下一次：距上次不足 6 小时就只等剩余时间，
     * 避免用户频繁重启应用时反复请求更新接口。
     */
    function schedule_from_last_check() {
        const last = Number(get_item(LAST_CHECK_KEY)) || 0;
        const elapsed = last ? Math.max(0, now() - last) : AUTO_UPDATE_CHECK_INTERVAL_MS;
        const delay = elapsed >= AUTO_UPDATE_CHECK_INTERVAL_MS
            ? AUTO_UPDATE_START_DELAY_MS
            : Math.max(AUTO_UPDATE_START_DELAY_MS, AUTO_UPDATE_CHECK_INTERVAL_MS - elapsed);
        schedule_next(delay);
    }

    function reset() {
        if (timer !== null) { clear_timer(timer); timer = null; }
        result = null;
        filePath = null;
        progress = 0;
        error = '';
        phase = 'idle';
        checkStarted = false;
        checkedOnce = false;
    }

    async function check() {
        if (!enabled || checkStarted) return;
        // 已有下载好的包在等用户安装：不必再查，免得把同一个包重下一遍。
        if (phase === 'ready' && filePath) {
            schedule_next(AUTO_UPDATE_CHECK_INTERVAL_MS);
            return;
        }
        checkStarted = true;
        phase = 'checking';
        error = '';
        emit();
        try {
            const checked = await run_check(channel);
            result = checked?.result || null;
            checkedOnce = true;
            if (result?.has_update) {
                if (downloadEnabled) {
                    await download();
                    return;
                }
                phase = 'available';
                progress = 0;
                emit();
                return;
            }
            phase = 'idle';
            progress = 0;
        } catch (e) {
            // 网络失败静默：不弹窗、不打扰用户，6 小时后再试。
            console.warn('[auto-update] check failed:', e);
            error = String(e || '');
            result = null;
            phase = 'idle';
            progress = 0;
        } finally {
            checkStarted = false;
            set_item(LAST_CHECK_KEY, String(now()));
            emit();
            if (enabled) schedule_next(AUTO_UPDATE_CHECK_INTERVAL_MS);
        }
    }

    /** 后台静默下载：只下载，不安装。 */
    async function download() {
        if (!result?.has_update || phase === 'downloading') return;
        if (phase === 'ready' && filePath) return;
        const release = result.release;
        if (!release) { phase = 'idle'; return; }

        phase = 'downloading';
        progress = 0;
        emit();
        try {
            const platform = await run_fetch_platform();
            try {
                await run_progress((p) => {
                    const next = Math.max(0, Math.min(100, Number(p) || 0));
                    if (Math.floor(next) === Math.floor(progress)) return;
                    progress = next;
                    emit();
                });
            } catch (e) {
                console.warn('[auto-update] progress subscribe failed:', e);
            }
            try {
                filePath = await run_download(release, platform, '');
            } finally {
                try { run_stop_progress(); } catch (_) { /* 忽略取消订阅失败 */ }
            }
            if (!filePath) throw new Error('下载未返回文件路径');
            if (!enabled) {
                // 下载途中用户关闭了开关：丢弃结果，不提示安装。
                filePath = null;
                phase = 'idle';
                progress = 0;
                return;
            }
            phase = 'ready';
            progress = 100;
            error = '';
        } catch (e) {
            console.warn('[auto-update] download failed:', e);
            error = String(e || '');
            filePath = null;
            phase = 'idle';
            progress = 0;
        }
        emit();
    }

    /** UI 调用：安装已下载的更新（必须由用户确认后调用）。 */
    async function install() {
        if (phase !== 'ready' || !filePath) {
            throw new Error('没有已下载的更新包');
        }
        await run_install(filePath);
    }

    return {
        subscribe,
        get_state,
        check,
        download,
        install,

        /** 启动时回放设置。 */
        start(settings) {
            const prevEnabled = enabled;
            enabled = settings?.autoCheckUpdate !== false;
            downloadEnabled = settings?.autoDownloadUpdate !== false;
            if (settings?.updateChannel === 'prerelease' || settings?.updateChannel === 'stable') channel = settings.updateChannel;
            if (!enabled) {
                reset();
                emit();
                return;
            }
            if (!prevEnabled || timer === null) {
                // 先写一份 idle 快照，覆盖上一次会话可能遗留的 ready 状态。
                emit();
                schedule_from_last_check();
            }
        },

        /** 设置变化：只关心 autoCheckUpdate，手动更新 UI 不受影响。 */
        on_settings_changed(settings) {
            if (typeof settings?.autoCheckUpdate !== 'boolean' && typeof settings?.autoDownloadUpdate !== 'boolean' && typeof settings?.updateChannel !== 'string') return;
            const prevEnabled = enabled;
            if (typeof settings?.autoCheckUpdate === 'boolean') enabled = settings.autoCheckUpdate !== false;
            if (typeof settings?.autoDownloadUpdate === 'boolean') downloadEnabled = settings.autoDownloadUpdate !== false;
            if (settings?.updateChannel === 'prerelease' || settings?.updateChannel === 'stable') channel = settings.updateChannel;
            if (!enabled) {
                reset();
                emit();
                return;
            }
            if (!prevEnabled) {
                emit();
                schedule_from_last_check();
                return;
            }
            // 已检查到更新但之前未自动下载：开启自动下载后补一次下载。
            if (downloadEnabled && result?.has_update && phase === 'available') {
                download();
            }
        },

        stop() {
            if (timer !== null) { clear_timer(timer); timer = null; }
        },
    };
}
