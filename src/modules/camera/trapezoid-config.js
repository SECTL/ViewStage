/**
 * 梯形校正配置（按摄像头设备持久化，主窗口 / 设置窗共用）
 *
 * 与按机型分目录存放逐像素畸变表（GEOMETRY_RECTIFY_TABLE.dat）不同，ViewStage 直接把标定
 * 得到的归一化四角写进 config.json 的 trapezoidProfiles，按 deviceId 索引：
 * 换分辨率时无需重新标定，换摄像头则各自独立生效。
 */

import { DEFAULT_TRAPEZOID_ASPECT, validate_corners, rectify_homography } from './trapezoid-math.js';

export const TRAPEZOID_CONFIG_KEY = 'trapezoidProfiles';
export const DEFAULT_TRAPEZOID_KEY = '__default__';

/** 设备 ID 为空时退回默认档 */
export function trapezoid_profile_key(deviceId) {
    return deviceId ? String(deviceId) : DEFAULT_TRAPEZOID_KEY;
}

/** 清洗配置对象，剔除损坏条目；无有效条目返回 null */
export function sanitize_trapezoid_profiles(raw) {
    if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return null;
    const out = {};
    for (const [key, value] of Object.entries(raw)) {
        if (!value || typeof value !== 'object' || Array.isArray(value)) continue;
        if (!validate_corners(value.corners)) continue;
        const aspect = Number.isFinite(value.aspect) && value.aspect >= 0.5 && value.aspect <= 4
            ? value.aspect : DEFAULT_TRAPEZOID_ASPECT;
        out[String(key)] = {
            enabled: value.enabled !== false,
            corners: value.corners.map(([x, y]) => [x, y]),
            aspect,
        };
    }
    return Object.keys(out).length ? out : null;
}

export function get_trapezoid_profile(profiles, deviceId) {
    const clean = sanitize_trapezoid_profiles(profiles);
    if (!clean) return null;
    return clean[trapezoid_profile_key(deviceId)] || null;
}

export function set_trapezoid_profile(profiles, deviceId, patch) {
    const clean = sanitize_trapezoid_profiles(profiles) || {};
    const key = trapezoid_profile_key(deviceId);
    const prev = clean[key] || { enabled: true, corners: null, aspect: DEFAULT_TRAPEZOID_ASPECT };
    const corners = patch.corners !== undefined ? patch.corners : prev.corners;
    if (!validate_corners(corners)) return clean;
    const aspect = patch.aspect !== undefined ? Number(patch.aspect) : prev.aspect;
    clean[key] = {
        enabled: patch.enabled !== undefined ? patch.enabled !== false : prev.enabled,
        corners: corners.map(([x, y]) => [x, y]),
        aspect: Number.isFinite(aspect) && aspect >= 0.5 && aspect <= 4 ? aspect : DEFAULT_TRAPEZOID_ASPECT,
    };
    return clean;
}

export function remove_trapezoid_profile(profiles, deviceId) {
    const clean = sanitize_trapezoid_profiles(profiles) || {};
    delete clean[trapezoid_profile_key(deviceId)];
    return Object.keys(clean).length ? clean : null;
}

export function is_trapezoid_active(profiles, deviceId) {
    const p = get_trapezoid_profile(profiles, deviceId);
    return Boolean(p && p.enabled && validate_corners(p.corners));
}

/** 取当前生效的「输出矩形 → 源归一化坐标」单应性矩阵 */
export function effective_trapezoid_homography(profiles, deviceId) {
    if (!is_trapezoid_active(profiles, deviceId)) return null;
    const p = get_trapezoid_profile(profiles, deviceId);
    return rectify_homography(p.corners, p.aspect);
}
