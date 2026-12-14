/**
 * modules/settings_cache.js — 设置缓存单例单元测试
 *
 * 经典脚本（IIFE 挂载 window）：通过 new Function 注入受控 window 后求值。
 */
import { test, describe } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';

const here = dirname(fileURLToPath(import.meta.url));
const src = readFileSync(join(here, '..', 'src', 'modules', 'settings_cache.js'), 'utf8');

/** 构造可控 window 并加载 IIFE，返回所有句柄 */
function loadCache({ tauri = true, invokeImpl = null, listenImpl = null } = {}) {
    const listeners = [];
    let invokeCount = 0;
    const invoke = async (cmd, args) => {
        invokeCount++;
        if (invokeImpl) return await invokeImpl(cmd, args);
        return { settings: { language: 'zh-CN', theme: 'com.viewstage.theme.simplify' }, recovered: [] };
    };
    const window = {
        __TAURI__: tauri
            ? {
                core: { invoke },
                event: {
                    listen: listenImpl || (async (name, cb) => { listeners.push({ name, cb }); return () => {}; }),
                },
            }
            : undefined,
    };
    new Function('window', `${src}`)(window);
    return { window, listeners, getInvokeCount: () => invokeCount };
}

describe('getSettings — 缓存语义', () => {
    test('首次调用透传到 settings_fetch_all 并缓存', async () => {
        const { window, getInvokeCount } = loadCache();
        const r1 = await window.getSettings();
        assert.deepEqual(r1.settings.language, 'zh-CN');
        assert.equal(getInvokeCount(), 1);
        const r2 = await window.getSettings();
        assert.equal(r2, r1, '第二次返回同一缓存对象');
        assert.equal(getInvokeCount(), 1, '缓存命中 0 次 IPC');
    });

    test('并发调用共享同一个 in-flight Promise（去重）', async () => {
        const { window, getInvokeCount } = loadCache({
            invokeImpl: (cmd) => new Promise((resolve) => setTimeout(() => resolve({ settings: {} }), 10)),
        });
        const [a, b, c] = await Promise.all([window.getSettings(), window.getSettings(), window.getSettings()]);
        assert.equal(a, b);
        assert.equal(b, c);
        assert.equal(getInvokeCount(), 1, '并发只发起一次 IPC');
    });

    test('force=true 强制重新拉取', async () => {
        const { window, getInvokeCount } = loadCache();
        await window.getSettings();
        const r2 = await window.getSettings(true);
        assert.equal(getInvokeCount(), 2);
        assert.ok(r2.settings);
    });

    test('IPC 失败时清除 in-flight 并向上抛出（下次可重试）', async () => {
        const { window, getInvokeCount } = loadCache({
            invokeImpl: async () => { throw new Error('config corrupt'); },
        });
        await assert.rejects(() => window.getSettings(), /config corrupt/);
        assert.equal(getInvokeCount(), 1);
        // 失败后调用可再次发起（in-flight 已清空）
        await assert.rejects(() => window.getSettings(), /config corrupt/);
        assert.equal(getInvokeCount(), 2);
    });

    test('无 Tauri 环境返回 null（不抛错）', async () => {
        const { window } = loadCache({ tauri: false });
        assert.equal(await window.getSettings(), null);
        assert.equal(await window.getSettings(true), null);
    });
});

describe('invalidateSettingsCache', () => {
    test('手动失效后下次重新拉取', async () => {
        const { window, getInvokeCount } = loadCache();
        await window.getSettings();
        window.invalidateSettingsCache();
        await window.getSettings();
        assert.equal(getInvokeCount(), 2);
    });

    test('settings-changed 事件触发自动失效', async () => {
        const { window, listeners, getInvokeCount } = loadCache();
        await window.getSettings();
        assert.equal(listeners.length, 1, '应注册 settings-changed 监听');
        assert.equal(listeners[0].name, 'settings-changed');
        listeners[0].cb({});
        await window.getSettings();
        assert.equal(getInvokeCount(), 2, '事件后缓存必须失效');
    });

    test('非 Tauri 环境不注册监听也不抛错', () => {
        assert.doesNotThrow(() => loadCache({ tauri: false }));
    });
});

describe('加载期副作用', () => {
    test('IIFE 挂载 window.getSettings / invalidateSettingsCache', () => {
        const { window } = loadCache();
        assert.equal(typeof window.getSettings, 'function');
        assert.equal(typeof window.invalidateSettingsCache, 'function');
    });
});