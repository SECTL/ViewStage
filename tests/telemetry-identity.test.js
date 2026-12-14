/**
 * telemetry/telemetry-identity.js — 设备身份与 device_type 单元测试
 */
import { test, describe, beforeEach, afterEach } from 'node:test';
import assert from 'node:assert/strict';
import { installBrowserEnv, installLocalStorage, installTauri, installNavigator } from './helpers/env.js';
import { getInstallUUID, getDeviceType } from '../src/modules/telemetry/telemetry-identity.js';

installBrowserEnv();
const storage = installLocalStorage();

beforeEach(() => storage.clear());
afterEach(() => { Object.defineProperty(globalThis, '__TAURI__', { value: undefined, configurable: true, writable: true }); });

describe('getDeviceType — 按 navigator.platform 分类', () => {
    const cases = [
        ['Win32', 'windows-desktop'],
        ['Windows', 'windows-desktop'],
        ['Linux x86_64', 'linux-desktop'],
        ['MacIntel', 'macos-desktop'],
        ['', 'unknown-desktop'],
        ['FreeBSD', 'unknown-desktop'],
    ];
    for (const [platform, expected] of cases) {
        test(`platform="${platform}" → ${expected}`, () => {
            const nav = installNavigator({ platform });
            try {
                assert.equal(getDeviceType(), expected);
            } finally {
                nav.restore();
            }
        });
    }

    test('navigator.platform 缺失（undefined）安全回退 unknown-desktop', () => {
        const nav = installNavigator({ platform: undefined });
        try {
            assert.equal(getDeviceType(), 'unknown-desktop');
        } finally {
            nav.restore();
        }
    });
});

describe('getInstallUUID — 三级回退链', () => {
    test('优先使用后端 get_device_uuid', async () => {
        const { invokeCalls } = installTauri({ 'get_device_uuid': async () => 'uuid-from-backend-1234' });
        const uuid = await getInstallUUID();
        assert.equal(uuid, 'uuid-from-backend-1234');
        assert.equal(invokeCalls[0].cmd, 'get_device_uuid');
        assert.equal(storage.getItem('viewstage_install_id'), null, '后端成功时不写 localStorage');
    });

    test('后端返回空 → 回退 localStorage（已存在则复用）', async () => {
        installTauri({ 'get_device_uuid': async () => '' });
        storage.setItem('viewstage_install_id', 'stored-id');
        assert.equal(await getInstallUUID(), 'stored-id');
    });

    test('后端不可用且无 localStorage 记录 → 生成并持久化 UUIDv4', async () => {
        installTauri({});
        Object.defineProperty(globalThis, '__TAURI__', { value: undefined, configurable: true, writable: true });
        const uuid = await getInstallUUID();
        assert.match(uuid, /^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i);
        assert.equal(storage.getItem('viewstage_install_id'), uuid, '生成的 UUID 必须落盘');
    });

    test('后端抛错 → 同样回退 localStorage 链', async () => {
        installTauri({ 'get_device_uuid': async () => { throw new Error('backend down'); } });
        const uuid = await getInstallUUID();
        assert.match(uuid, /^[0-9a-f-]{36}$/);
        assert.equal(storage.getItem('viewstage_install_id'), uuid);
    });

    test('两次调用返回相同持久化 UUID（身份稳定）', async () => {
        Object.defineProperty(globalThis, '__TAURI__', { value: undefined, configurable: true, writable: true });
        const a = await getInstallUUID();
        const b = await getInstallUUID();
        assert.equal(a, b);
    });
});