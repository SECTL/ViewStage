/**
 * 摄像头分辨率协商（主窗口 / 设置窗 / OOBE 共用）
 *
 * 旧实现的问题：
 *  - 默认配置写死 1280×720，且只用 width/height ideal 请求，从不核对实际生效值；
 *  - 能力探测把 width.max 与 height.max 各自独立拼成组合，产生设备根本不支持的档位；
 *  - OverconstrainedError 直接降级 getUserMedia({video:true})，静默落到 640×480；
 *  - 设置窗按独立 max 列出「最大分辨率」，默认选中一个无效组合，进一步放大问题。
 *
 * 本模块统一为：能力上限 → 候选档位（面积降序）→ applyConstraints 真实验证 → 读取
 * getSettings() 确认实际生效值。自动模式取设备真正支持的最高档；手动模式优先命中
 * 用户目标，失败再降级到最高有效档。所有失败路径都返回当前实际分辨率，不抛错。
 */

/** 常见档位，面积降序；仅作候选，是否可用一律由 applyConstraints 验证 */
export const COMMON_CAMERA_RESOLUTIONS = [
    { w: 3840, h: 2160, label: '3840 x 2160 (4K)', aspectRatio: '16:9' },
    { w: 2560, h: 1440, label: '2560 x 1440 (2K)', aspectRatio: '16:9' },
    { w: 1920, h: 1080, label: '1920 x 1080 (1080p)', aspectRatio: '16:9' },
    { w: 1600, h: 1200, label: '1600 x 1200', aspectRatio: '4:3' },
    { w: 1280, h: 960, label: '1280 x 960', aspectRatio: '4:3' },
    { w: 1280, h: 720, label: '1280 x 720 (720p)', aspectRatio: '16:9' },
    { w: 800, h: 600, label: '800 x 600 (SVGA)', aspectRatio: '4:3' },
    { w: 640, h: 480, label: '640 x 480 (VGA)', aspectRatio: '4:3' },
];

const FALLBACK_MAX = { width: 1920, height: 1080 };
const MAX_CANDIDATES = 8;

function _bound(spec, kind) {
    if (typeof spec === 'number' && Number.isFinite(spec)) return spec;
    if (spec && typeof spec === 'object') {
        const v = spec[kind];
        if (typeof v === 'number' && Number.isFinite(v)) return v;
        if (typeof spec.ideal === 'number' && Number.isFinite(spec.ideal)) return spec.ideal;
        if (typeof spec.exact === 'number' && Number.isFinite(spec.exact)) return spec.exact;
    }
    return null;
}

export function capabilities_bounds(capabilities) {
    return {
        maxW: _bound(capabilities?.width, 'max') ?? FALLBACK_MAX.width,
        maxH: _bound(capabilities?.height, 'max') ?? FALLBACK_MAX.height,
        minW: _bound(capabilities?.width, 'min') ?? 0,
        minH: _bound(capabilities?.height, 'min') ?? 0,
    };
}

export function resolution_key(w, h) {
    return `${w}x${h}`;
}

/** 生成面积降序的候选档位（能力上限 + 常见档 + 额外指定档），按上下限过滤并去重 */
export function build_resolution_candidates(capabilities, extraSizes = []) {
    const b = capabilities_bounds(capabilities);
    const seen = new Set();
    const out = [];
    const add = (w, h) => {
        if (!Number.isFinite(w) || !Number.isFinite(h) || w <= 0 || h <= 0) return;
        if (w > b.maxW || h > b.maxH || w < b.minW || h < b.minH) return;
        const key = resolution_key(w, h);
        if (seen.has(key)) return;
        seen.add(key);
        out.push({ w, h, key });
    };
    add(b.maxW, b.maxH);
    for (const r of COMMON_CAMERA_RESOLUTIONS) add(r.w, r.h);
    for (const s of extraSizes || []) {
        if (s && Number.isFinite(s.w) && Number.isFinite(s.h)) add(s.w, s.h);
    }
    out.sort((a, b) => (b.w * b.h) - (a.w * a.h));
    return out.slice(0, MAX_CANDIDATES);
}

export function read_track_resolution(track) {
    const s = track?.getSettings?.() || {};
    const w = Number(s.width);
    const h = Number(s.height);
    return (Number.isFinite(w) && w > 0 && Number.isFinite(h) && h > 0) ? { w, h } : null;
}

async function _apply_resolution(track, w, h, allowIdeal = true) {
    if (typeof track?.applyConstraints !== 'function') return { actual: null, mode: null };
    const apply = async (mode) => {
        await track.applyConstraints({ width: { [mode]: w }, height: { [mode]: h } });
        return read_track_resolution(track);
    };
    try {
        return { actual: await apply('exact'), mode: 'exact' };
    } catch (_) {
        if (!allowIdeal) return { actual: null, mode: null };
        try {
            return { actual: await apply('ideal'), mode: 'ideal' };
        } catch (__) {
            return { actual: null, mode: null };
        }
    }
}

/** 尝试 exact 命中档位；驱动不接受 exact 时用 ideal 重试，返回实际生效分辨率 */
export async function try_resolution(track, w, h) {
    return (await _apply_resolution(track, w, h)).actual;
}

function _target_close(actual, w, h) {
    if (!actual) return false;
    return actual.w * actual.h >= w * h * 0.9;
}

/** 用户目标是否真正生效（允许 ±5% 驱动取整），区别于「实际比目标更高」 */
function _target_met(actual, target) {
    if (!actual || !target) return !target;
    return Math.abs(actual.w - target.w) <= target.w * 0.05
        && Math.abs(actual.h - target.h) <= target.h * 0.05;
}

function _read_capabilities(track) {
    try { return track?.getCapabilities?.() || {}; } catch (_) { return {}; }
}

/**
 * 协商轨道实际可用分辨率。
 * @param {MediaStreamTrack} track
 * @param {Object} [options]
 * @param {number} [options.targetWidth] - 用户显式选择的目标宽度（auto=false 时优先）
 * @param {number} [options.targetHeight]
 * @param {boolean} [options.auto=true] - 自动取设备支持的最高档
 * @returns {Promise<{width:number,height:number,requested:Object|null,targetMet:boolean,attempts:number}>}
 */
export async function negotiate_camera_resolution(track, options = {}) {
    const { targetWidth, targetHeight, auto = true, maxAttempts = MAX_CANDIDATES } = options;
    const initial = read_track_resolution(track);
    const caps = _read_capabilities(track);
    const target = (Number.isFinite(targetWidth) && targetWidth > 0
        && Number.isFinite(targetHeight) && targetHeight > 0)
        ? { w: targetWidth, h: targetHeight } : null;
    const extra = [];
    if (target) extra.push(target);
    if (initial) extra.push(initial);
    const candidates = build_resolution_candidates(caps, extra);
    const limit = Math.max(1, Math.min(maxAttempts, MAX_CANDIDATES));

    const attempt_chain = async (chain) => {
        const ordered = chain.slice(0, limit);
        const first = ordered[0];
        if (first && initial && initial.w === first.w && initial.h === first.h) {
            return {
                width: initial.w, height: initial.h, requested: first,
                targetMet: _target_met(initial, target),
                attempts: 0,
            };
        }
        let attempts = 0;
        let best = null;
        let bestRequested = null;
        let idealUsed = false;
        for (const c of ordered) {
            attempts++;
            // 首个候选 ideal 回落后，后续只做 exact 快速扫描：避免每档都触发摄像头重配
            const { actual, mode } = await _apply_resolution(track, c.w, c.h, !idealUsed);
            if (mode === 'ideal') idealUsed = true;
            if (!actual) continue;
            if (_target_close(actual, c.w, c.h)) {
                return {
                    width: actual.w, height: actual.h, requested: c,
                    targetMet: _target_met(actual, target),
                    attempts,
                };
            }
            if (!best || actual.w * actual.h > best.w * best.h) {
                best = actual;
                bestRequested = c;
            }
        }
        // exact 命中更高档时把轨道恢复到已见过的最大实际档，保证返回值 = 轨道实际值
        const current = read_track_resolution(track);
        if (best && (!current || current.w * current.h < best.w * best.h)) {
            await _apply_resolution(track, bestRequested.w, bestRequested.h, false);
        }
        const final = read_track_resolution(track) || best || initial;
        return {
            width: final?.w || 0, height: final?.h || 0,
            requested: bestRequested,
            targetMet: _target_met(final, target),
            attempts,
        };
    };

    // 用户显式选档：先精确命中目标；失败再按最高有效档降级（不让用户卡在 640×480）
    if (!auto && target) {
        const targetKey = resolution_key(target.w, target.h);
        const manual = await attempt_chain([{ w: target.w, h: target.h, key: targetKey }]);
        if (manual.width > 0 && manual.targetMet) return manual;
        const fallback = await attempt_chain(candidates.filter(c => c.key !== targetKey));
        return fallback.width > 0 ? fallback : manual;
    }
    return attempt_chain(candidates);
}

/**
 * 列出摄像头实际支持设置的分辨率（面积降序，最高可用在前）。
 * 用真实 applyConstraints 验证，过滤掉仅由独立宽高 max 拼出的无效组合。
 */
export async function probe_supported_resolutions(track, capabilities, extraSizes = []) {
    const caps = capabilities || _read_capabilities(track);
    const candidates = build_resolution_candidates(caps, extraSizes);
    const initial = read_track_resolution(track);
    const supported = [];
    const seen = new Set();
    for (const c of candidates) {
        const actual = await try_resolution(track, c.w, c.h);
        if (!actual || !_target_close(actual, c.w, c.h)) continue;
        const key = resolution_key(actual.w, actual.h);
        if (seen.has(key)) continue;
        seen.add(key);
        const common = COMMON_CAMERA_RESOLUTIONS.find(r => r.w === actual.w && r.h === actual.h);
        supported.push({
            w: actual.w, h: actual.h, key,
            label: common ? common.label : `${actual.w} x ${actual.h}`,
            aspectRatio: common ? common.aspectRatio : undefined,
        });
    }
    if (supported.length === 0 && initial) {
        supported.push({
            w: initial.w, h: initial.h,
            key: resolution_key(initial.w, initial.h),
            label: `${initial.w} x ${initial.h}`,
        });
    }
    return supported.sort((a, b) => (b.w * b.h) - (a.w * a.h));
}
