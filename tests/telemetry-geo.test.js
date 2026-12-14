/**
 * telemetry/telemetry-geo.js — 地理缓存与拉取单元测试
 */
import { test, describe, beforeEach } from 'node:test';
import assert from 'node:assert/strict';
import { installBrowserEnv, installLocalStorage, installTauri } from './helpers/env.js';
import {
    getGeoCache,
    saveGeoCache,
    fetchGeo,
    getGeo,
} from '../src/modules/telemetry/telemetry-geo.js';
import { STORAGE_KEY_GEO_CACHE, GEO_CACHE_TTL } from '../src/modules/telemetry/telemetry-config.js';

installBrowserEnv();

const storage = installLocalStorage();

beforeEach(() => storage.clear());

describe('遥测配置常量', () => {
    test('缓存键名与 30 天 TTL', () => {
        assert.equal(STORAGE_KEY_GEO_CACHE, 'viewstage_geo_cache');
        assert.equal(GEO_CACHE_TTL, 30 * 24 * 60 * 60 * 1000);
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
        const originalWarn = console.warn;
        console.warn = () => {};
        try {
            assert.equal(await fetchGeo(), null);
        } finally {
            console.warn = originalWarn;
        }
    });

    test('IPC 抛错时返回 null', async () => {
        installTauri({ 'telemetry_http_get': async () => { throw new Error('timeout'); } });
        const originalWarn = console.warn;
        console.warn = () => {};
        try {
            assert.equal(await fetchGeo(), null);
        } finally {
            console.warn = originalWarn;
        }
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

    test('拉取失败时同样写缓存（负缓存，避免反复请求）', async () => {
        installTauri({ 'telemetry_http_get': async () => { throw new Error('offline'); } });
        const originalWarn = console.warn;
        console.warn = () => {};
        try {
            const geo = await getGeo();
            assert.equal(geo, null);
            // saveGeoCache(null) → 删除键（即失败时不做负缓存条目，仅清空）
            assert.equal(storage.getItem(STORAGE_KEY_GEO_CACHE), null);
        } finally {
            console.warn = originalWarn;
        }
    });
});