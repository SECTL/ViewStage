/**
 * telemetry/telemetry-geo.js — 地理缓存与拉取单元测试
 */
import { test, describe, beforeEach } from 'node:test';
import assert from 'node:assert/strict';
import { installBrowserEnv, installLocalStorage, installTauri } from './helpers/env.js';
import {
    getGeoCache,
    saveGeoCache,
    saveGeoFailCache,
    isGeoNegCacheFresh,
    fetchGeo,
    getGeo,
} from '../src/modules/telemetry/telemetry-geo.js';
import { STORAGE_KEY_GEO_CACHE, GEO_CACHE_TTL, GEO_NEG_CACHE_TTL } from '../src/modules/telemetry/telemetry-config.js';

installBrowserEnv();

const storage = installLocalStorage();

beforeEach(() => storage.clear());

/** 静默 warn/info：失败路径的降噪日志（仅首次 warn）不刷测试输出 */
async function muteGeoLogs(fn) {
    const w = console.warn;
    const i = console.info;
    console.warn = () => {};
    console.info = () => {};
    try {
        return await fn();
    } finally {
        console.warn = w;
        console.info = i;
    }
}

describe('遥测配置常量', () => {
    test('缓存键名与 30 天 TTL', () => {
        assert.equal(STORAGE_KEY_GEO_CACHE, 'viewstage_geo_cache');
        assert.equal(GEO_CACHE_TTL, 30 * 24 * 60 * 60 * 1000);
    });

    test('负缓存 TTL 为 1 小时（短于成功缓存）', () => {
        assert.equal(GEO_NEG_CACHE_TTL, 60 * 60 * 1000);
        assert.ok(GEO_NEG_CACHE_TTL < GEO_CACHE_TTL);
    });
});

describe('saveGeoCache / getGeoCache', () => {
    test('保存后写回 fetched_at 并可读回（翻译为中文）', () => {
        saveGeoCache({ ip: '1.2.3.4', country_name: 'China', region: 'Guangdong', city: 'Shenzhen' });
        const raw = JSON.parse(storage.getItem(STORAGE_KEY_GEO_CACHE));
        assert.ok(raw.fetched_at > 0);
        // getGeoCache 读回时重新翻译，但 fetched_at 不进入返回结构
        const cached = getGeoCache();
        assert.equal(cached.country_name, '中国');
        assert.equal(cached.city, '深圳');
        assert.equal(cached.ip, '1.2.3.4');
    });

    test('空 geo 删除缓存键', () => {
        saveGeoCache(null);
        assert.equal(storage.getItem(STORAGE_KEY_GEO_CACHE), null);
        saveGeoCache({ ip: 'x' });
        assert.ok(storage.getItem(STORAGE_KEY_GEO_CACHE));
        saveGeoCache(null);
        assert.equal(storage.getItem(STORAGE_KEY_GEO_CACHE), null);
    });

    test('未命中缓存返回 null', () => {
        assert.equal(getGeoCache(), null);
    });

    test('缺少 fetched_at 视为无效', () => {
        storage.setItem(STORAGE_KEY_GEO_CACHE, JSON.stringify({ ip: 'x', city: 'Shenzhen' }));
        assert.equal(getGeoCache(), null);
    });

    test('TTL 边界：刚好过期（age >= TTL）失效，未过期有效', () => {
        const now = Date.now();
        storage.setItem(STORAGE_KEY_GEO_CACHE, JSON.stringify({
            fetched_at: now - GEO_CACHE_TTL + 1000,
            ip: 'x', city: 'Shenzhen',
        }));
        assert.ok(getGeoCache(), '未过期应有效');

        storage.setItem(STORAGE_KEY_GEO_CACHE, JSON.stringify({
            fetched_at: now - GEO_CACHE_TTL - 1000,
            ip: 'x', city: 'Shenzhen',
        }));
        assert.equal(getGeoCache(), null, '过期应失效');
    });

    test('JSON 损坏时安全返回 null', () => {
        storage.setItem(STORAGE_KEY_GEO_CACHE, '{ broken json');
        const originalWarn = console.warn;
        console.warn = () => {};
        try {
            assert.equal(getGeoCache(), null);
        } finally {
            console.warn = originalWarn;
        }
    });

    test('缓存回读时每次重新翻译（换语言/表更新后生效）', () => {
        storage.setItem(STORAGE_KEY_GEO_CACHE, JSON.stringify({
            fetched_at: Date.now(), ip: 'x', country_name: 'China',
        }));
        assert.equal(getGeoCache().country_name, '中国');
    });

    test('负缓存标记（failed: true）不视为有效地理数据', () => {
        saveGeoFailCache();
        assert.equal(getGeoCache(), null);
        const raw = JSON.parse(storage.getItem(STORAGE_KEY_GEO_CACHE));
        assert.equal(raw.failed, true);
        assert.ok(raw.fetched_at > 0);
    });

    test('isGeoNegCacheFresh：标记在 TTL 内为真，过期/无标记/缺 fetched_at 为假', () => {
        assert.equal(isGeoNegCacheFresh(), false, '无缓存');
        const now = Date.now();
        storage.setItem(STORAGE_KEY_GEO_CACHE, JSON.stringify({
            failed: true, fetched_at: now - GEO_NEG_CACHE_TTL + 1000,
        }));
        assert.equal(isGeoNegCacheFresh(), true, 'TTL 内');
        storage.setItem(STORAGE_KEY_GEO_CACHE, JSON.stringify({
            failed: true, fetched_at: now - GEO_NEG_CACHE_TTL - 1000,
        }));
        assert.equal(isGeoNegCacheFresh(), false, '已过期');
        storage.setItem(STORAGE_KEY_GEO_CACHE, JSON.stringify({ ip: 'x', fetched_at: now }));
        assert.equal(isGeoNegCacheFresh(), false, '成功缓存不算负缓存');
        storage.setItem(STORAGE_KEY_GEO_CACHE, JSON.stringify({ failed: true }));
        assert.equal(isGeoNegCacheFresh(), false, '缺 fetched_at 视为无效');
    });

    test('成功获取后覆盖负缓存标记（getGeoCache 恢复有效）', () => {
        saveGeoFailCache();
        saveGeoCache({ ip: '5.5.5.5', city: 'Shenzhen' });
        assert.equal(isGeoNegCacheFresh(), false);
        assert.equal(getGeoCache().ip, '5.5.5.5');
    });
});

describe('fetchGeo', () => {
    test('无 Tauri IPC 时返回 null', async () => {
        Object.defineProperty(globalThis, '__TAURI__', { value: undefined, configurable: true, writable: true });
        const originalWarn = console.warn;
        console.warn = () => {};
        try {
            assert.equal(await fetchGeo(), null);
        } finally {
            console.warn = originalWarn;
        }
    });

    test('通过 telemetry_http_get 拉取 ipapi 并翻译', async () => {
        const { invokeCalls } = installTauri({
            'telemetry_http_get': async () => JSON.stringify({
                ip: '9.9.9.9', country_name: 'China', region: 'Guangdong', city: 'Shenzhen', district: 'Nanshan',
            }),
        });
        const geo = await fetchGeo();
        assert.equal(geo.ip, '9.9.9.9');
        assert.equal(geo.country_name, '中国');
        assert.equal(geo.region, '广东');
        assert.equal(geo.city, '深圳');
        assert.equal(invokeCalls.length, 1);
        assert.equal(invokeCalls[0].cmd, 'telemetry_http_get');
        assert.equal(invokeCalls[0].args.url, 'https://ipapi.co/json/');
    });

    test('响应体非 JSON 时返回 null', async () => {
        installTauri({ 'telemetry_http_get': async () => 'not json at all' });
        assert.equal(await muteGeoLogs(() => fetchGeo()), null);
    });

    test('IPC 抛错时返回 null', async () => {
        installTauri({ 'telemetry_http_get': async () => { throw new Error('timeout'); } });
        assert.equal(await muteGeoLogs(() => fetchGeo()), null);
    });

    test('缺失字段补 null', async () => {
        installTauri({ 'telemetry_http_get': async () => JSON.stringify({ ip: '9.9.9.9' }) });
        const geo = await fetchGeo();
        assert.equal(geo.ip, '9.9.9.9');
        assert.equal(geo.country_name, '未知');
        assert.equal(geo.region, '未知');
        assert.equal(geo.city, '未知');
    });
});

describe('getGeo', () => {
    test('缓存命中时不再发起网络请求', async () => {
        let fetchCount = 0;
        installTauri({ 'telemetry_http_get': async () => { fetchCount++; return JSON.stringify({ ip: '8.8.8.8' }); } });
        saveGeoCache({ ip: '7.7.7.7', city: 'Shenzhen' });
        const geo = await getGeo();
        assert.equal(geo.ip, '7.7.7.7');
        assert.equal(fetchCount, 0);
    });

    test('缓存未命中时拉取并写缓存', async () => {
        installTauri({ 'telemetry_http_get': async () => JSON.stringify({ ip: '6.6.6.6', country_name: 'China' }) });
        const geo = await getGeo();
        assert.equal(geo.ip, '6.6.6.6');
        assert.ok(storage.getItem(STORAGE_KEY_GEO_CACHE).includes('6.6.6.6'));
    });

    test('拉取失败时写负缓存标记，TTL 内不再发起请求', async () => {
        let fetchCount = 0;
        installTauri({ 'telemetry_http_get': async () => { fetchCount++; throw new Error('offline'); } });
        const geo = await muteGeoLogs(() => getGeo());
        assert.equal(geo, null);
        // 失败标记落盘（替代原先的 saveGeoCache(null) 删键 → 每次启动重试）
        const raw = JSON.parse(storage.getItem(STORAGE_KEY_GEO_CACHE));
        assert.equal(raw.failed, true);
        assert.ok(raw.fetched_at > 0);
        // 负缓存 TTL 内第二次 getGeo 直接返回 null，不发起网络请求
        const geo2 = await muteGeoLogs(() => getGeo());
        assert.equal(geo2, null);
        assert.equal(fetchCount, 1);
    });

    test('负缓存过期后恢复重试（成功则覆盖标记）', async () => {
        installTauri({ 'telemetry_http_get': async () => JSON.stringify({ ip: '4.4.4.4', country_name: 'China' }) });
        storage.setItem(STORAGE_KEY_GEO_CACHE, JSON.stringify({
            failed: true, fetched_at: Date.now() - GEO_NEG_CACHE_TTL - 1000,
        }));
        const geo = await getGeo();
        assert.equal(geo.ip, '4.4.4.4');
        assert.equal(storage.getItem(STORAGE_KEY_GEO_CACHE).includes('"failed"'), false, '成功缓存覆盖失败标记');
    });
});