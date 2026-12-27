/**
 * 遥测模块常量配置
 */

export const API_BASE = 'https://appwrite.sectl.cn';
export const PLATFORM_ID = '69c8f0b6002cbd0b711b';

export const STORAGE_KEY_GEO_CACHE = 'viewstage_geo_cache';

export const GEO_CACHE_TTL = 30 * 24 * 60 * 60 * 1000; // 30 天
// 负缓存：获取失败后此窗口内不再重试（防止 ipapi.co 限流/封锁 403 时每次启动都重试+刷警告日志）
export const GEO_NEG_CACHE_TTL = 60 * 60 * 1000; // 1 小时
// 注：超时常量由 Rust 侧命令统一管理（telemetry_http_post 10s / telemetry_http_get 5s），
// 原 REQUEST_TIMEOUT / GEO_REQUEST_TIMEOUT 与 STORAGE_KEY_INSTALL_ID 均无引用，已移除

export const API_ENDPOINT_ONLINE = '/api/stats/online';
export const API_ENDPOINT_FIELD_VALUE = '/api/fields/values';