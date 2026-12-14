/**
 * telemetry/telemetry.js — 初始化入口与 opt-out 单元测试
 */
import { test, describe, beforeEach } from 'node:test';
import assert from 'node:assert/strict';
import { installBrowserEnv } from './helpers/env.js';
import { telemetryInit } from '../src/modules/telemetry/telemetry.js';

installBrowserEnv();

function setTauri(settingsResult) {
    Object.defineProperty(globalThis, '__TAURI__', {
        value: { core: { invoke: async () => null }, event: { emit: async () => {}, listen: async () => () => {} } },
        configurable: true, writable: true,
    });
    Object.defineProperty(globalThis, 'getSettings', {
        value: async () => (settingsResult === 'throw' ? Promise.reject(new Error('no settings')) : settingsResult),
        configurable: true, writable: true,
    });
}

beforeEach(() => {
    Object.defineProperty(globalThis, '__TAURI__', { value: undefined, configurable: true, writable: true });
    Object.defineProperty(globalThis, 'getSettings', { value: async () => ({}), configurable: true, writable: true });
});

describe('telemetryInit — 用户选择优先', () => {
    test('telemetryEnabled=false → 延时上报被取消（无定时器泄漏到网络）', async () => {
        setTauri({ settings: { telemetryEnabled: false } });
        let fired = false;
        const originalSetTimeout = globalThis.setTimeout;
        globalThis.setTimeout = (fn, ms) => { globalThis.__pendingTimer = { fn, ms }; return 1; };
        globalThis.__pendingTimer = null;
        try {
            await telemetryInit();
        } finally {
            globalThis.setTimeout = originalSetTimeout;
        }
        assert.equal(globalThis.__pendingTimer, null, '关闭遥测时不得注册 3 秒定时器');
    });

    test('默认（未设置）→ 注册 3 秒延时上报', async () => {
        setTauri({ settings: {} });
        const originalSetTimeout = globalThis.setTimeout;
        let captured = null;
        globalThis.setTimeout = (fn, ms) => { captured = { fn, ms }; return 1; };
        try {
            await telemetryInit();
        } finally {
            globalThis.setTimeout = originalSetTimeout;
        }
        assert.ok(captured);
        assert.equal(captured.ms, 3000);
    });

    test('读取设置失败 → 仍然继续上报（默认开启）—— 记录现状', async () => {
        setTauri('throw');
        const originalSetTimeout = globalThis.setTimeout;
        const originalWarn = console.warn;
        console.warn = () => {};
        let captured = null;
        globalThis.setTimeout = (fn, ms) => { captured = { fn, ms }; return 1; };
        try {
            await telemetryInit();
        } finally {
            globalThis.setTimeout = originalSetTimeout;
            console.warn = originalWarn;
        }
        assert.ok(captured, '设置读取失败不得阻止遥测');
        assert.equal(captured.ms, 3000);
    });

    test('telemetryEnabled=true → 正常调度', async () => {
        setTauri({ settings: { telemetryEnabled: true } });
        const originalSetTimeout = globalThis.setTimeout;
        let captured = null;
        globalThis.setTimeout = (fn, ms) => { captured = { fn, ms }; return 1; };
        try {
            await telemetryInit();
        } finally {
            globalThis.setTimeout = originalSetTimeout;
        }
        assert.equal(captured.ms, 3000);
    });
});