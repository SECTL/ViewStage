/**
 * 地理位置获取与缓存（localStorage 缓存，成功 30 天 / 失败负缓存 1 小时）
 */

import {
    STORAGE_KEY_GEO_CACHE,
    GEO_CACHE_TTL,
    GEO_NEG_CACHE_TTL
} from './telemetry-config.js';
import { translateGeo } from './telemetry-geo-translate.js';

// 获取失败日志降噪：ipapi.co 限流/封锁（403）是持续性故障，
// 仅首次 warn（之后静默——失败重试本身已由负缓存按小时节流）。
let geoFetchWarned = false;

/**
 * 从 localStorage 读取地理缓存，判定是否过期。
 * 负缓存标记（{ failed: true, fetched_at }）不视为有效地理数据，返回 null；
 * 旧缓存（无 failed 字段）按原逻辑处理。
 */
export function getGeoCache() {
    try {
        const raw = localStorage.getItem(STORAGE_KEY_GEO_CACHE);
        if (!raw) return null;
        const cached = JSON.parse(raw);
        if (!cached || !cached.fetched_at) return null;
        if (cached.failed) return null;
        const age = Date.now() - cached.fetched_at;
        if (age >= GEO_CACHE_TTL) return null;
        // 翻译缓存中的地区名称为中文
        return translateGeo(cached);
    } catch (e) {
        console.warn('[telemetry] geo cache read failed:', e);
        return null;
    }
}

/**
 * 负缓存标记是否在 TTL 内：是 → getGeo 不再发起网络请求（直接返回 null）
 */
export function isGeoNegCacheFresh() {
    try {
        const raw = localStorage.getItem(STORAGE_KEY_GEO_CACHE);
        if (!raw) return false;
        const cached = JSON.parse(raw);
        if (!cached || !cached.failed || !cached.fetched_at) return false;
        return Date.now() - cached.fetched_at < GEO_NEG_CACHE_TTL;
    } catch (e) {
        return false;
    }
}

/**
 * 写入地理缓存到 localStorage
 */
export function saveGeoCache(geo) {
    try {
        const toSave = geo ? { ...geo, fetched_at: Date.now() } : null;
        if (toSave) {
            localStorage.setItem(STORAGE_KEY_GEO_CACHE, JSON.stringify(toSave));
        } else {
            localStorage.removeItem(STORAGE_KEY_GEO_CACHE);
        }
    } catch (e) {
        console.warn('[telemetry] geo cache save failed:', e);
    }
}

/**
 * 写入失败标记（负缓存）：TTL 内 getGeo 不再重试，成功获取后会被正常覆盖
 */
export function saveGeoFailCache() {
    try {
        localStorage.setItem(STORAGE_KEY_GEO_CACHE, JSON.stringify({
            failed: true,
            fetched_at: Date.now()
        }));
    } catch (e) {
        console.warn('[telemetry] geo cache save failed:', e);
    }
}

/**
 * 调用 ipapi.co 获取地理信息（通过 Tauri IPC 绕过 CORS）
 */
export async function fetchGeo() {
    try {
        const invoke = window.__TAURI__?.core?.invoke;
        if (!invoke) {
            console.warn('[telemetry] Tauri IPC unavailable for geo fetch');
            return null;
        }

        const result = await invoke('telemetry_http_get', {
            url: 'https://ipapi.co/json/'
        });

        const data = JSON.parse(result);
        // 翻译地区名称为中文
        return translateGeo({
            ip: data.ip || null,
            country_name: data.country_name || null,
            region: data.region || null,
            city: data.city || null,
            district: data.district || null
        });
    } catch (e) {
        // 降噪：仅首次失败 warn，之后静默（重试频率已由负缓存兜底）
        if (!geoFetchWarned) {
            console.warn('[telemetry] geo fetch failed:', e);
            geoFetchWarned = true;
        }
        return null;
    }
}

/**
 * 统一入口：先读缓存 → 负缓存 TTL 内不重试 → 过期/未命中则拉取。
 * 成功写正常缓存；失败写负缓存标记（1 小时内不再重试）。
 */
export async function getGeo() {
    const cached = getGeoCache();
    if (cached) return cached;

    if (isGeoNegCacheFresh()) return null;

    const geo = await fetchGeo();
    if (geo) {
        saveGeoCache(geo);
    } else {
        saveGeoFailCache();
    }
    return geo;
}
