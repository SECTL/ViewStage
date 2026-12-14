/**
 * telemetry/telemetry-api.js — 上报载荷与去重逻辑单元测试
 */
import { test, describe, beforeEach, afterEach } from 'node:test';
import assert from 'node:assert/strict';
import { installBrowserEnv, installLocalStorage, installTauri, installNavigator } from './helpers/env.js';
import { reportFieldValue, reportOnline } from '../src/modules/telemetry/telemetry-api.js';
import { API_BASE, PLATFORM_ID } from '../src/modules/telemetry/telemetry-config.js';

installBrowserEnv();
const storage = installLocalStorage();

beforeEach(() => {
    storage.clear();
    Object.defineProperty(globalThis, '__TAURI__', { value: undefined, configurable: true, writable: true });
});
afterEach(() => {
    Object.defineProperty(globalThis, '__TAURI__', { value: undefined, configurable: true, writable: true });
});

const NAV = { platform: 'Win32' };
const OK_ONLINE = JSON.stringify({ online_count: 42 });
const POST_HANDLER = async () => OK_ONLINE;

describe('reportFieldValue', () => {
    test('载荷结构：platform_id/field_key/value/source/reported_by', async () => {
        const { invokeCalls } = installTauri({ 'telemetry_http_post': POST_HANDLER });
        const ok = await reportFieldValue('camera_device', 'Logitech C920');
        assert.equal(ok, true);
        assert.equal(invokeCalls.length, 1);
        const { cmd, args } = invokeCalls[0];
        assert.equal(cmd, 'telemetry_http_post');
        assert.equal(args.url, `${API_BASE}/api/fields/values`);
        assert.deepEqual(JSON.parse(args.body), {
            platform_id: PLATFORM_ID,
            field_key: 'camera_device',
            value: 'Logitech C920',
            source: 'api',
            reported_by: 'viewstage-client',
        });
    });

    test('自定义 reported_by 透传', async () => {
        const { invokeCalls } = installTauri({ 'telemetry_http_post': POST_HANDLER });
        await reportFieldValue('k', 'v', 'custom-source');
        assert.equal(JSON.parse(invokeCalls[0].args.body).reported_by, 'custom-source');
    });

    test('无 Tauri IPC → false', async () => {
        const originalWarn = console.warn;
        console.warn = () => {};
        try {
            assert.equal(await reportFieldValue('k', 'v'), false);
        } finally {
            console.warn = originalWarn;
        }
    });

    test('IPC 抛错 → false（不抛出）', async () => {
        installTauri({ 'telemetry_http_post': async () => { throw new Error('network'); } });
        const originalWarn = console.warn;
        console.warn = () => {};
        try {
            assert.equal(await reportFieldValue('k', 'v'), false);
        } finally {
            console.warn = originalWarn;
        }
    });

    test('HTTP 状态码不被检查（后端返回非 2xx 也返回 true）—— 记录现状', async () => {
        installTauri({ 'telemetry_http_post': async () => '{"success":false}' });
        assert.equal(await reportFieldValue('k', 'v'), true);
    });
});

describe('reportOnline — 在线上报', () => {
    test('完整载荷字段与"未知"兜底', async () => {
        const nav = installNavigator(NAV);
        try {
            const { invokeCalls } = installTauri({
                'get_device_uuid': async () => 'dev-uuid-1',
                'telemetry_http_post': POST_HANDLER,
                'telemetry_http_get': async () => JSON.stringify({ ip: '9.9.9.9' }),
            });
            // 预置地理缓存，避免走网络
            storage.setItem('viewstage_geo_cache', JSON.stringify({
                fetched_at: Date.now(), ip: '9.9.9.9', country_name: 'China', region: 'Guangdong', city: 'Shenzhen',
            }));
            const originalLog = console.log;
            console.log = () => {};
            try {
                await reportOnline();
            } finally {
                console.log = originalLog;
            }
            const post = invokeCalls.find(c => c.cmd === 'telemetry_http_post');
            assert.ok(post, '必须发起一次 POST');
            assert.equal(post.args.url, `${API_BASE}/api/stats/online`);
            const body = JSON.parse(post.args.body);
            assert.equal(body.platform_id, PLATFORM_ID);
            assert.equal(body.device_uuid, 'dev-uuid-1');
            assert.equal(body.device_type, 'windows-desktop');
            assert.equal(body.ip_address, '9.9.9.9');
            assert.equal(body.country, '中国');
            assert.equal(body.province, '广东');
            assert.equal(body.city, '深圳');
        } finally {
            nav.restore();
        }
    });

    test('geo 缺失时 country/province/city/district 兜底"未知"', async () => {
        const nav = installNavigator({ platform: 'MacIntel' });
        try {
            const { invokeCalls } = installTauri({
                'get_device_uuid': async () => 'dev-uuid-2',
                'telemetry_http_post': async () => '{}',
            });
            const originalLog = console.log;
            console.log = () => {};
            const originalWarn = console.warn;
            console.warn = () => {};
            try {
                await reportOnline();
            } finally {
                console.log = originalLog;
                console.warn = originalWarn;
            }
            const body = JSON.parse(invokeCalls.find(c => c.cmd === 'telemetry_http_post').args.body);
            assert.equal(body.device_type, 'macos-desktop');
            assert.equal(body.country, '未知');
            assert.equal(body.province, '未知');
            assert.equal(body.city, '未知');
            assert.equal(body.district, '未知');
            assert.equal(body.ip_address, '');
        } finally {
            nav.restore();
        }
    });

    test('camera_device 去重标记仅在成功后保存', async () => {
        const nav = installNavigator(NAV);
        try {
            installTauri({
                'get_device_uuid': async () => 'dev-uuid-3',
                'telemetry_fetch_cpu_gpu': async () => 'Intel i9',
                'telemetry_http_post': POST_HANDLER,
            });
            Object.defineProperty(globalThis, 'navigator', {
                value: { platform: 'Win32', mediaDevices: { enumerateDevices: async () => [{ kind: 'videoinput', label: 'Cam A' }, { kind: 'audioinput', label: 'Mic' }] } },
                configurable: true,
            });
            const originalLog = console.log;
            console.log = () => {};
            try {
                await reportOnline();
            } finally {
                console.log = originalLog;
            }
            assert.equal(storage.getItem('telemetry_camera_device'), 'Cam A');
            assert.equal(storage.getItem('telemetry_cpu_gpu'), 'Intel i9');
        } finally {
            nav.restore();
        }
    });

    test('上报失败（POST 抛错）时不写去重标记，下次启动重试', async () => {
        const nav = installNavigator({ platform: 'Win32', mediaDevices: { enumerateDevices: async () => [{ kind: 'videoinput', label: 'Cam B' }] } });
        try {
            installTauri({
                'get_device_uuid': async () => 'dev-uuid-4',
                'telemetry_http_post': async () => { throw new Error('offline'); },
            });
            const originalLog = console.log;
            console.log = () => {};
            const originalWarn = console.warn;
            console.warn = () => {};
            try {
                await reportOnline();
            } finally {
                console.log = originalLog;
                console.warn = originalWarn;
            }
            assert.equal(storage.getItem('telemetry_camera_device'), null);
        } finally {
            nav.restore();
        }
    });

    test('camera_device 与上次相同 → 不再上报', async () => {
        const nav = installNavigator({ platform: 'Win32', mediaDevices: { enumerateDevices: async () => [{ kind: 'videoinput', label: 'Cam C' }] } });
        try {
            storage.setItem('telemetry_camera_device', 'Cam C');
            let postCount = 0;
            installTauri({
                'get_device_uuid': async () => 'dev-uuid-5',
                'telemetry_http_post': async () => { postCount++; return OK_ONLINE; },
            });
            const originalLog = console.log;
            console.log = () => {};
            try {
                await reportOnline();
            } finally {
                console.log = originalLog;
            }
            // 仅 on-line 一次；camera_device 字段不重复上报
            assert.equal(postCount, 1);
        } finally {
            nav.restore();
        }
    });

    test('无摄像头时 camera_device 不上报', async () => {
        const nav = installNavigator({ platform: 'Win32', mediaDevices: { enumerateDevices: async () => [] } });
        try {
            let postCount = 0;
            installTauri({
                'get_device_uuid': async () => 'dev-uuid-6',
                'telemetry_http_post': async () => { postCount++; return OK_ONLINE; },
            });
            const originalLog = console.log;
            console.log = () => {};
            try {
                await reportOnline();
            } finally {
                console.log = originalLog;
            }
            assert.equal(postCount, 1, '仅 on-line 一次');
            assert.equal(storage.getItem('telemetry_camera_device'), null);
        } finally {
            nav.restore();
        }
    });

    test('媒体设备不可用时安全降级（不上报 camera）', async () => {
        const nav = installNavigator({ platform: 'Win32' });
        try {
            let postCount = 0;
            installTauri({
                'get_device_uuid': async () => 'dev-uuid-7',
                'telemetry_http_post': async () => { postCount++; return OK_ONLINE; },
            });
            const originalLog = console.log;
            console.log = () => {};
            const originalWarn = console.warn;
            console.warn = () => {};
            try {
                await reportOnline();
            } finally {
                console.log = originalLog;
                console.warn = originalWarn;
            }
            assert.equal(postCount, 1);
        } finally {
            nav.restore();
        }
    });

    test('无 Tauri IPC 时直接返回（不抛异常）', async () => {
        const originalLog = console.log;
        console.log = () => {};
        const originalWarn = console.warn;
        console.warn = () => {};
        try {
            await reportOnline();
        } finally {
            console.log = originalLog;
            console.warn = originalWarn;
        }
    });

    test('在线上报响应体非 JSON 时整体吞掉异常（含字段上报被跳过）—— 记录现状', async () => {
        const nav = installNavigator({ platform: 'Win32', mediaDevices: { enumerateDevices: async () => [{ kind: 'videoinput', label: 'Cam D' }] } });
        try {
            installTauri({
                'get_device_uuid': async () => 'dev-uuid-8',
                'telemetry_http_post': async () => 'this is not json',
            });
            const originalLog = console.log;
            console.log = () => {};
            const originalWarn = console.warn;
            console.warn = () => {};
            try {
                await reportOnline();
            } finally {
                console.log = originalLog;
                console.warn = originalWarn;
            }
            // JSON.parse 在外层 try 内失败 → camera 字段上报被跳过 → 标记不写
            assert.equal(storage.getItem('telemetry_camera_device'), null);
        } finally {
            nav.restore();
        }
    });
});