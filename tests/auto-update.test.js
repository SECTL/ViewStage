/**
 * update/auto-update.js — 自动更新控制器状态机单元测试
 *
 * 全部协作者（check/download/install/progress/定时器/存储/时钟）均以注入方式替代，
 * 不访问网络、DOM 与真实 localStorage。
 */
import { test, describe, beforeEach } from 'node:test';
import assert from 'node:assert/strict';
import {
    create_auto_update_controller,
    AUTO_UPDATE_CHECK_INTERVAL_MS,
    AUTO_UPDATE_START_DELAY_MS,
    AUTO_UPDATE_STATE_EVENT,
} from '../src/modules/update/auto-update.js';

const HOUR = 60 * 60 * 1000;

/** 可控定时器集合 */
function createTimerSpy() {
    const scheduled = [];
    return {
        scheduled,
        set_timer: (fn, ms) => { const h = { fn, ms }; scheduled.push(h); return h; },
        clear_timer: (h) => { h.cleared = true; },
        /** 触发并清空当前待触发定时器 */
        fire() {
            const due = scheduled.filter(h => !h.cleared && !h.fired);
            for (const h of due) { h.fired = true; }
            return due.map(h => h.fn());
        },
        get pending() { return this.scheduled.filter(h => !h.cleared && !h.fired); },
    };
}

function harness(overrides = {}) {
    const calls = [];
    const timers = createTimerSpy();
    const store = new Map();
    const emitted = [];
    let nowMs = 1_000_000;
    const deps = {
        check: async () => { calls.push('check'); return { currentVersion: '0.23.1', result: overrides.result ?? { has_update: false } }; },
        download: async () => { calls.push('download'); return overrides.downloadResult ?? 'C:\\updates\\setup.exe'; },
        install: async (filePath) => { calls.push({ name: 'install', filePath }); },
        progress: async (cb) => { calls.push('progress'); if (overrides.progressSteps) for (const p of overrides.progressSteps) cb(p); },
        stop_progress: async () => { calls.push('stop_progress'); },
        platform: async () => 'windows',
        emit_event: (name, payload) => emitted.push({ name, payload }),
        now: () => nowMs,
        set_timer: timers.set_timer,
        clear_timer: timers.clear_timer,
        storage_get: (k) => (store.has(k) ? store.get(k) : null),
        storage_set: (k, v) => store.set(k, v),
        on_ready: overrides.on_ready,
        ...overrides.deps,
    };
    const controller = create_auto_update_controller(deps);
    return { controller, timers, store, emitted, calls, setNow: (v) => { nowMs = v; }, deps };
}

const RESULT_WITH_UPDATE = {
    has_update: true,
    latest_version: '0.24.0',
    release: { tag_name: 'v0.24.0', assets: [] },
};

beforeEach(() => { /* 每个用例都新建 harness，无共享状态 */ });

describe('auto-update 常量', () => {
    test('6 小时复查 / 10 秒启动延迟 / 事件名', () => {
        assert.equal(AUTO_UPDATE_CHECK_INTERVAL_MS, 6 * HOUR);
        assert.equal(AUTO_UPDATE_START_DELAY_MS, 10 * 1000);
        assert.equal(AUTO_UPDATE_STATE_EVENT, 'auto-update-state');
    });
});

describe('start 与默认开关', () => {
    test('autoCheckUpdate 缺省 → 默认开启并调度', () => {
        const { controller, timers, store } = harness();
        controller.start({});
        assert.equal(controller.get_state().enabled, true);
        assert.equal(timers.pending.length, 1);
        assert.ok(store.has('viewstage.autoUpdate.state'), '应写入 idle 快照');
    });

    test('autoCheckUpdate=false → 关闭并重置', () => {
        const { controller, timers } = harness();
        controller.start({ autoCheckUpdate: false });
        assert.equal(controller.get_state().enabled, false);
        assert.equal(timers.pending.length, 0, '关闭时不得调度');
    });

    test('无 settings（undefined）同样默认开启', () => {
        const { controller, timers } = harness();
        controller.start();
        assert.equal(controller.get_state().enabled, true);
        assert.equal(timers.pending.length, 1);
    });

    test('已开启时重复 start 不重复调度', () => {
        const { controller, timers } = harness();
        controller.start({ autoCheckUpdate: true });
        controller.start({ autoCheckUpdate: true });
        assert.equal(timers.pending.length, 1);
    });
});

describe('检查节流（6 小时）', () => {
    test('无上次检查记录 → 10 秒后检查', () => {
        const { controller, timers } = harness();
        controller.start({});
        assert.equal(timers.pending[0].ms, AUTO_UPDATE_START_DELAY_MS);
    });

    test('上次检查在 3 小时前 → 等待剩余 3 小时', () => {
        const { controller, timers, store, setNow } = harness();
        setNow(10 * HOUR);
        store.set('viewstage.autoUpdate.lastCheck', String(10 * HOUR - 3 * HOUR));
        controller.start({});
        assert.equal(timers.pending[0].ms, 3 * HOUR);
    });

    test('上次检查超过 6 小时 → 立即（10 秒）检查', () => {
        const { controller, timers, store, setNow } = harness();
        setNow(10 * HOUR);
        store.set('viewstage.autoUpdate.lastCheck', String(1 * HOUR));
        controller.start({});
        assert.equal(timers.pending[0].ms, AUTO_UPDATE_START_DELAY_MS);
    });

    test('距上次 1 秒时按剩余时间排程（约 6 小时 - 1 秒）', () => {
        const { controller, timers, store, setNow } = harness();
        setNow(10 * HOUR);
        store.set('viewstage.autoUpdate.lastCheck', String(10 * HOUR - 1000));
        controller.start({});
        assert.equal(timers.pending[0].ms, AUTO_UPDATE_CHECK_INTERVAL_MS - 1000);
    });

    test('剩余时间不足 10 秒时兜底等待 10 秒（Math.max 下限）', () => {
        const { controller, timers, store, setNow } = harness();
        setNow(10 * HOUR);
        // 距 6 小时只剩 5 秒 → max(10s, 5s) = 10s
        store.set('viewstage.autoUpdate.lastCheck', String(10 * HOUR - AUTO_UPDATE_CHECK_INTERVAL_MS + 5000));
        controller.start({});
        assert.equal(timers.pending[0].ms, AUTO_UPDATE_START_DELAY_MS);
    });
});

describe('check 流程', () => {
    test('无更新 → idle、checkedOnce、写入 lastCheck、排下一轮', async () => {
        const h = harness();
        h.controller.start({});
        await h.controller.check();
        const state = h.controller.get_state();
        assert.equal(state.phase, 'idle');
        assert.equal(state.checkedOnce, true);
        assert.equal(state.hasUpdate, false);
        assert.ok(h.store.has('viewstage.autoUpdate.lastCheck'));
        assert.equal(h.timers.pending.length, 1, 'check 内部也排下一轮');
    });

    test('有更新 → 自动进入下载 → ready 并触发 on_ready 一次', async () => {
        const readyCalls = [];
        const h = harness({ result: RESULT_WITH_UPDATE, on_ready: (s) => readyCalls.push(s) });
        h.controller.start({});
        await h.controller.check();
        const state = h.controller.get_state();
        assert.equal(state.phase, 'ready');
        assert.equal(state.progress, 100);
        assert.equal(state.hasUpdate, true);
        assert.equal(state.latestVersion, '0.24.0');
        assert.equal(state.filePath, 'C:\\updates\\setup.exe');
        assert.equal(readyCalls.length, 1);
        assert.equal(readyCalls[0].phase, 'ready');
        assert.deepEqual(h.calls.filter(c => c === 'progress').length, 1);
        assert.ok(h.calls.some(c => c === 'download'));
        assert.ok(h.calls.some(c => c === 'stop_progress'));
    });

    test('ready 期间重复触发 on_ready 只通知一次', async () => {
        const readyCalls = [];
        const h = harness({ result: RESULT_WITH_UPDATE, on_ready: (s) => readyCalls.push(s) });
        h.controller.start({});
        await h.controller.check();
        h.controller.download(); // 再次进入下载逻辑
        await new Promise(r => setTimeout(r, 0));
        assert.equal(readyCalls.length, 1, '同一 ready 阶段只通知一次');
    });

    test('安装需用户确认：install 仅在 ready 时成功', async () => {
        const h = harness({ result: RESULT_WITH_UPDATE });
        await assert.rejects(() => h.controller.install(), /没有已下载的更新包/);
        h.controller.start({});
        await h.controller.check();
        await h.controller.install();
        assert.deepEqual(h.calls.find(c => typeof c === 'object' && c.name === 'install'), {
            name: 'install', filePath: 'C:\\updates\\setup.exe',
        });
    });

    test('检查进行中重复调用 check 被忽略（重入保护）', async () => {
        const h = harness();
        h.controller.start({});
        const p1 = h.controller.check();
        const p2 = h.controller.check();
        await Promise.all([p1, p2]);
        assert.equal(h.calls.filter(c => c === 'check').length, 1);
    });

    test('检查中关闭开关：reset 后仍能完成且不自动下载', async () => {
        const h = harness({ result: RESULT_WITH_UPDATE });
        h.controller.start({});
        const p = h.controller.check();
        h.controller.on_settings_changed({ autoCheckUpdate: false });
        await p;
        const state = h.controller.get_state();
        assert.equal(state.enabled, false);
        // 下载线程即使完成也丢弃结果
        assert.equal(state.phase, 'idle');
        assert.equal(state.filePath, null);
    });

    test('ready 且有包时 check 直接跳过并排下一轮', async () => {
        const h = harness({ result: RESULT_WITH_UPDATE });
        h.controller.start({});
        await h.controller.check();
        h.calls.length = 0;
        await h.controller.check();
        assert.ok(!h.calls.includes('check'), '不应再次请求网络');
        assert.equal(h.timers.pending.length, 1);
    });
});

describe('check 失败处理', () => {
    test('网络异常 → 静默降级为 idle 并记录 error，6 小时后重试', async () => {
        const originalWarn = console.warn;
        console.warn = () => {};
        try {
            const h = harness({ deps: { check: async () => { throw new Error('network down'); } } });
            h.controller.start({});
            await h.controller.check();
            const state = h.controller.get_state();
            assert.equal(state.phase, 'idle');
            assert.equal(state.error, 'Error: network down');
            assert.equal(state.filePath, null);
            assert.equal(h.timers.pending.at(-1).ms, AUTO_UPDATE_CHECK_INTERVAL_MS);
        } finally {
            console.warn = originalWarn;
        }
    });
});

describe('download 流程', () => {
    test('下载失败 → idle、清空 filePath、记录 error', async () => {
        const originalWarn = console.warn;
        console.warn = () => {};
        try {
            const h = harness({
                result: RESULT_WITH_UPDATE,
                deps: { download: async () => { throw new Error('404'); } },
            });
            h.controller.start({});
            await h.controller.check();
            const state = h.controller.get_state();
            assert.equal(state.phase, 'idle');
            assert.equal(state.filePath, null);
            assert.equal(state.error, 'Error: 404');
        } finally {
            console.warn = originalWarn;
        }
    });

    test('下载未返回路径 → 视为失败', async () => {
        const originalWarn = console.warn;
        console.warn = () => {};
        try {
            const h = harness({
                result: RESULT_WITH_UPDATE,
                deps: { download: async () => '' },
            });
            h.controller.start({});
            await h.controller.check();
            assert.equal(h.controller.get_state().phase, 'idle');
        } finally {
            console.warn = originalWarn;
        }
    });

    test('无 has_update 时 download 不执行', async () => {
        const h = harness();
        await h.controller.download();
        assert.ok(!h.calls.includes('download'));
    });

    test('progress 去重：整数百分比不变不推送（发射值为原始浮点）', async () => {
        const seen = [];
        const h = harness({
            result: RESULT_WITH_UPDATE,
            progressSteps: [10, 10.4, 10.9, 11, 55.5, 55.9, 100],
        });
        h.controller.subscribe((s) => seen.push(s.progress));
        h.controller.start({});
        await h.controller.check();
        // start/checking/downloading 三阶段都广播 progress=0（连续去重后保留一个 0）；
        // 去重门控用 Math.floor，但发射的是原始值（10.4/10.9/55.9 被吞，10 与 55.5 原样发射）
        const deduped = seen.filter((v, i) => i === 0 || v !== seen[i - 1]);
        assert.deepEqual(deduped, [0, 10, 11, 55.5, 100]);
    });

    test('progress 越界值被钳制到 [0,100]', async () => {
        const seen = [];
        const h = harness({
            result: RESULT_WITH_UPDATE,
            progressSteps: [-50, 999],
        });
        h.controller.subscribe((s) => seen.push(s.progress));
        h.controller.start({});
        await h.controller.check();
        assert.equal(seen.at(-1), 100);
    });
});

describe('on_settings_changed', () => {
    test('非布尔 autoCheckUpdate 被忽略', () => {
        const h = harness();
        h.controller.start({ autoCheckUpdate: true });
        h.controller.on_settings_changed({ autoCheckUpdate: undefined });
        assert.equal(h.controller.get_state().enabled, true);
        h.controller.on_settings_changed({});
        assert.equal(h.controller.get_state().enabled, true);
    });

    test('关闭 → reset 并清除定时器', () => {
        const h = harness({ result: RESULT_WITH_UPDATE });
        h.controller.start({ autoCheckUpdate: true });
        h.controller.on_settings_changed({ autoCheckUpdate: false });
        assert.equal(h.controller.get_state().enabled, false);
        assert.equal(h.timers.pending.length, 0);
    });

    test('从关闭到开启 → 重新调度', () => {
        const h = harness();
        h.controller.start({ autoCheckUpdate: false });
        h.controller.on_settings_changed({ autoCheckUpdate: true });
        assert.equal(h.controller.get_state().enabled, true);
        assert.equal(h.timers.pending.length, 1);
    });
});

describe('订阅与状态广播', () => {
    test('subscribe 可取消，单个订阅者异常不影响其它', async () => {
        const h = harness();
        const got1 = [];
        const off = h.controller.subscribe((s) => got1.push(s.phase));
        h.controller.subscribe(() => { throw new Error('bad subscriber'); });
        h.controller.start({});
        await h.controller.check();
        off();
        const before = got1.length;
        await h.controller.check();
        assert.equal(got1.length, before, '取消后不再推送');
        assert.ok(got1.length > 0);
    });

    test('每次 emit 写入状态快照并广播 Tauri 事件', async () => {
        const h = harness();
        h.controller.start({});
        await h.controller.check();
        const snapshot = JSON.parse(h.store.get('viewstage.autoUpdate.state'));
        assert.equal(snapshot.phase, 'idle');
        assert.equal(snapshot.enabled, true);
        assert.ok(h.emitted.length >= 2);
        assert.equal(h.emitted[0].name, AUTO_UPDATE_STATE_EVENT);
        assert.equal(h.emitted[0].payload.phase, 'idle');
    });

    test('emit_event 抛错不影响主流程', async () => {
        const h = harness({ deps: { emit_event: () => { throw new Error('emit failed'); } } });
        h.controller.start({});
        await h.controller.check();
        assert.equal(h.controller.get_state().phase, 'idle');
    });

    test('latestVersion 依次取 latest_version → release.tag_name → 空串', async () => {
        const h1 = harness({ result: { has_update: true, latest_version: '9.9.9', release: { tag_name: 'v1.0.0' } } });
        h1.controller.start({});
        await h1.controller.check();
        assert.equal(h1.controller.get_state().latestVersion, '9.9.9');

        const h2 = harness({ result: { has_update: true, release: { tag_name: 'v2.0.0' } } });
        h2.controller.start({});
        await h2.controller.check();
        assert.equal(h2.controller.get_state().latestVersion, 'v2.0.0');

        const h3 = harness({ result: { has_update: true } });
        h3.controller.start({});
        await h3.controller.check();
        assert.equal(h3.controller.get_state().latestVersion, '');
    });

    test('stop 清除定时器', () => {
        const h = harness();
        h.controller.start({});
        assert.equal(h.timers.pending.length, 1);
        h.controller.stop();
        assert.equal(h.timers.pending.length, 0);
    });
});