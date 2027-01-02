/**
 * 展台丝印角标自动校正检测（纯软件，无私有 dll 依赖）
 *
 * 自动标定思路：
 *  1. 在标定态（HID PrepareCalibrateState、关闭硬件梯形校正）抓一帧原始画面；
 *  2. 用 resconfig.ini 对应的四张丝印角模板做多尺度亮像素模板匹配；
 *  3. 按模板关键点（left_up_point_x/y 等）把角标位置换算成 A4 展示区四角；
 *  4. 做凸四边形与展示区宽高比校验，输出归一化 [TL, TR, BR, BL] 四角。
 *
 * 与逐像素畸变表方案（GEOMETRY_RECTIFY_TABLE.dat）的差别：
 * ViewStage 输出归一化四角 + 单应性矩阵，预览/拍照共用，效果对 planar 梯形畸变等价。
 */

import { CORNER_TEMPLATES, TEMPLATE_ASSETS } from './trapezoid-params.js';
import { DEFAULT_TRAPEZOID_ASPECT, validate_corners } from './trapezoid-math.js';

export const AUTO_DETECT_DEFAULTS = {
    maxWorkWidth: 960,
    frameThreshold: 128,
    templateBrightRatio: 0.6,
    maxSamples: 160,
    coarseStep: 5,
    minScore: 0.18,
    maxAspectError: 0.28,
    minAreaRatio: 0.12,
    maxAreaRatio: 0.98,
};

const CORNER_SLOTS = [
    { key: 'leftUp', name: 'TL', rect: (w, h, tw, th) => [0, 0, Math.min(w - tw, 0.52 * w), Math.min(h - th, 0.52 * h)] },
    { key: 'rightUp', name: 'TR', rect: (w, h, tw, th) => [Math.max(0, 0.48 * w - tw), 0, w - tw, Math.min(h - th, 0.52 * h)] },
    { key: 'rightDown', name: 'BR', rect: (w, h, tw, th) => [Math.max(0, 0.48 * w - tw), Math.max(0, 0.48 * h - th), w - tw, h - th] },
    { key: 'leftDown', name: 'BL', rect: (w, h, tw, th) => [0, Math.max(0, 0.48 * h - th), Math.min(w - tw, 0.52 * w), h - th] },
];

function _gray_from_frame(frame) {
    const { width, height, data } = frame || {};
    if (!width || !height || !data || data.length < width * height) return null;
    const n = width * height;
    if (data.length === n) {
        return data instanceof Uint8Array ? data : Uint8Array.from(data);
    }
    if (data.length < n * 4) return null;
    const gray = new Uint8Array(n);
    for (let i = 0, p = 0; i < n; i++, p += 4) {
        gray[i] = (data[p] * 77 + data[p + 1] * 150 + data[p + 2] * 29) >> 8;
    }
    return gray;
}

function _downsample_gray(gray, w, h, scale) {
    const nw = Math.max(1, Math.round(w * scale));
    const nh = Math.max(1, Math.round(h * scale));
    const out = new Uint8Array(nw * nh);
    const inv = 1 / scale;
    for (let y = 0; y < nh; y++) {
        const y0 = Math.max(0, Math.floor(y * inv));
        const y1 = Math.min(h, Math.max(y0 + 1, Math.ceil((y + 1) * inv)));
        for (let x = 0; x < nw; x++) {
            const x0 = Math.max(0, Math.floor(x * inv));
            const x1 = Math.min(w, Math.max(x0 + 1, Math.ceil((x + 1) * inv)));
            let sum = 0;
            for (let yy = y0; yy < y1; yy++) {
                const row = yy * w;
                for (let xx = x0; xx < x1; xx++) sum += gray[row + xx];
            }
            out[y * nw + x] = Math.round(sum / ((x1 - x0) * (y1 - y0)));
        }
    }
    return { width: nw, height: nh, data: out };
}

/** 自适应生成二值亮像素图（角标相对背景更亮） */
function _build_binary(grayImage, threshold) {
    const { width, height, data } = grayImage;
    const bin = new Uint8Array(width * height);
    for (let i = 0; i < bin.length; i++) bin[i] = data[i] >= threshold ? 1 : 0;
    return { width, height, data: bin };
}

function _subsample(points, maxSamples) {
    const stride = Math.max(1, Math.ceil(points.length / maxSamples));
    const out = [];
    for (let i = 0; i < points.length; i += stride) out.push(points[i]);
    return out;
}

/** 判定丝印角标极性：SC07E/SC07F 白角标黑底，SC13 黑角标浅灰底 */
function _template_polarity(template) {
    let bright = 0;
    let dark = 0;
    const n = template.width * template.height;
    for (let i = 0; i < n; i++) {
        const v = template.data[i];
        if (v >= 180) bright++;
        else if (v <= 70) dark++;
    }
    return dark > bright ? 1 : -1; // 1 = 亮角标，-1 = 暗角标需反相
}

/** 提取模板亮/暗像素稀疏采样点，抑制 JPEG 噪点并控制匹配开销 */
export function prepare_template(template, opts = {}) {
    const { width, height, data } = template || {};
    if (!width || !height || !data || data.length < width * height) return null;
    const ratio = Number.isFinite(opts.templateBrightRatio) ? opts.templateBrightRatio : AUTO_DETECT_DEFAULTS.templateBrightRatio;
    const maxSamples = opts.maxSamples || AUTO_DETECT_DEFAULTS.maxSamples;
    let maxV = 0;
    for (let i = 0; i < width * height; i++) if (data[i] > maxV) maxV = data[i];
    const threshold = Math.max(64, maxV * ratio);
    const bright = [];
    const dark = [];
    for (let y = 0; y < height; y++) {
        for (let x = 0; x < width; x++) {
            (data[y * width + x] >= threshold ? bright : dark).push([x, y]);
        }
    }
    if (bright.length < 8 || dark.length < 8) return null;
    return {
        width, height, data, threshold,
        brightSamples: _subsample(bright, maxSamples),
        darkSamples: _subsample(dark, maxSamples),
    };
}

function _match_corner(bin, tpl, rect, scale, step) {
    const tw = Math.max(6, Math.round(tpl.width * scale));
    const th = Math.max(6, Math.round(tpl.height * scale));
    const scaled = pts => pts.map(([x, y]) => [Math.min(tw - 1, Math.round(x * scale)), Math.min(th - 1, Math.round(y * scale))]);
    const bPts = scaled(tpl.brightSamples);
    const dPts = scaled(tpl.darkSamples);
    const nBright = bPts.length;
    const nDark = dPts.length;
    const x0 = Math.max(0, Math.ceil(rect[0]));
    const y0 = Math.max(0, Math.ceil(rect[1]));
    const x1 = Math.min(bin.width - tw, Math.floor(rect[2]));
    const y1 = Math.min(bin.height - th, Math.floor(rect[3]));
    if (x1 < x0 || y1 < y0) return null;

    const binData = bin.data;
    const bw = bin.width;
    let best = { score: -Infinity, x: x0, y: y0 };
    const evalWindow = (x, y) => {
        let hit = 0;
        let leak = 0;
        for (let k = 0; k < nBright; k++) {
            hit += binData[(y + bPts[k][1]) * bw + x + bPts[k][0]];
        }
        for (let k = 0; k < nDark; k++) {
            leak += binData[(y + dPts[k][1]) * bw + x + dPts[k][0]];
        }
        const score = hit / nBright - leak / nDark;
        if (score > best.score) best = { score, x, y };
    };

    const s = Math.max(1, Math.floor(step));
    for (let y = y0; y <= y1; y += s) {
        for (let x = x0; x <= x1; x += s) evalWindow(x, y);
    }
    // 在最佳粗网格附近以 1px 步长精修
    const rx0 = Math.max(x0, best.x - s);
    const rx1 = Math.min(x1, best.x + s);
    const ry0 = Math.max(y0, best.y - s);
    const ry1 = Math.min(y1, best.y + s);
    for (let y = ry0; y <= ry1; y++) {
        for (let x = rx0; x <= rx1; x++) evalWindow(x, y);
    }
    return { ...best, tw, th, scale };
}

function _scales_for(meta, frameWidth, down) {
    const refW = meta?.refResolution?.[0] || frameWidth;
    const base = (frameWidth / refW) * down;
    const factors = [0.6, 0.8, 1.0, 1.25, 1.6];
    const seen = new Set();
    const out = [];
    for (const f of factors) {
        const v = Number(Math.max(0.12, Math.min(3, base * f)).toFixed(3));
        if (!seen.has(v)) { seen.add(v); out.push(v); }
    }
    return out.sort((a, b) => a - b);
}

function _quad_area(corners) {
    let a = 0;
    for (let i = 0; i < 4; i++) {
        const [x1, y1] = corners[i];
        const [x2, y2] = corners[(i + 1) % 4];
        a += x1 * y2 - x2 * y1;
    }
    return Math.abs(a) / 2;
}

function _edge_len(a, b) {
    return Math.hypot(b[0] - a[0], b[1] - a[1]);
}

/** 几何合理性校验：凸四边形、展示区面积占比与 A4 宽高比（按实际像素宽高还原） */
export function validate_detected_corners(corners, opts = {}) {
    if (!validate_corners(corners)) return { ok: false, reason: 'invalid-quad' };
    const maxAspectError = opts.maxAspectError ?? AUTO_DETECT_DEFAULTS.maxAspectError;
    const minAreaRatio = opts.minAreaRatio ?? AUTO_DETECT_DEFAULTS.minAreaRatio;
    const maxAreaRatio = opts.maxAreaRatio ?? AUTO_DETECT_DEFAULTS.maxAreaRatio;
    const aspect = opts.aspect || DEFAULT_TRAPEZOID_ASPECT;
    const sx = Number(opts.width) > 0 ? opts.width : 1;
    const sy = Number(opts.height) > 0 ? opts.height : 1;
    const px = corners.map(([x, y]) => [x * sx, y * sy]);
    const area = _quad_area(px) / (sx * sy);
    if (area < minAreaRatio || area > maxAreaRatio) return { ok: false, reason: 'invalid-area', area };
    const [tl, tr, br, bl] = px;
    const w = (_edge_len(tl, tr) + _edge_len(bl, br)) / 2;
    const h = (_edge_len(tl, bl) + _edge_len(tr, br)) / 2;
    if (w < 0.15 * sx || h < 0.1 * sy) return { ok: false, reason: 'too-small', width: w, height: h };
    const estAspect = w / h;
    if (Math.abs(estAspect / aspect - 1) > maxAspectError) {
        return { ok: false, reason: 'invalid-aspect', aspect: estAspect };
    }
    return { ok: true, area, aspect: estAspect };
}

/** 候选变体排序：机型一致优先，其次按参考分辨率接近度 */
export function rank_template_variants({ model = null, width = 0, height = 0, variant = null } = {}) {
    const keys = Object.keys(CORNER_TEMPLATES);
    const has = variant && keys.includes(variant);
    const list = has ? [variant] : keys;
    return list.slice().sort((a, b) => {
        const ma = TEMPLATE_ASSETS[a];
        const mb = TEMPLATE_ASSETS[b];
        if (!has && model) {
            const oa = ma?.model === model ? 0 : 1;
            const ob = mb?.model === model ? 0 : 1;
            if (oa !== ob) return oa - ob;
        }
        const da = Math.abs((ma?.refResolution?.[0] || 0) - width) + Math.abs((ma?.refResolution?.[1] || 0) - height);
        const db = Math.abs((mb?.refResolution?.[0] || 0) - width) + Math.abs((mb?.refResolution?.[1] || 0) - height);
        return da - db;
    });
}

/**
 * 对单个模板变体做四角自动检测。
 * @param {Object} frame - { width, height, data }，RGBA 或单通道灰度
 * @param {Object} variantTemplates - { leftUp, leftDown, rightUp, rightDown }，每项 { width, height, data }
 * @param {Object} opts
 * @returns {Object|null} { corners, variant, scores, confidence, matches, geometry }
 */
export function detect_corners_with_variant(frame, variantTemplates, opts = {}) {
    const gray = _gray_from_frame(frame);
    if (!gray) return null;
    const o = { ...AUTO_DETECT_DEFAULTS, ...opts };
    const down = Math.min(1, o.maxWorkWidth / frame.width);
    const work = _downsample_gray(gray, frame.width, frame.height, down);
    const meta = TEMPLATE_ASSETS[opts.variant];
    const scales = Array.isArray(opts.scales) && opts.scales.length ? opts.scales : _scales_for(meta, frame.width, down);

    // 多数模板极性决定帧与模板是否一起反相，统一成「亮角标 + 暗背景」
    let polarityVote = 0;
    for (const slot of CORNER_SLOTS) {
        const t = variantTemplates?.[slot.key];
        if (!t) return null;
        polarityVote += _template_polarity(t);
    }
    const invert = polarityVote < 0;
    if (invert) {
        for (let i = 0; i < work.data.length; i++) work.data[i] = 255 - work.data[i];
    }
    const bin = _build_binary(work, o.frameThreshold);

    const prepared = {};
    for (const slot of CORNER_SLOTS) {
        const t = variantTemplates[slot.key];
        prepared[slot.key] = prepare_template(
            invert ? { ...t, data: Uint8Array.from(t.data, v => 255 - v) } : t,
            o
        );
        if (!prepared[slot.key]) return null;
    }

    const pointsSpec = opts.points || CORNER_TEMPLATES[opts.variant] || {};
    const matches = [];
    for (const scale of scales) {
        const cornerMatches = [];
        for (const slot of CORNER_SLOTS) {
            const tpl = prepared[slot.key];
            const rect = slot.rect(work.width, work.height, Math.round(tpl.width * scale), Math.round(tpl.height * scale));
            const m = _match_corner(bin, tpl, rect, scale, o.coarseStep);
            cornerMatches.push({ slot: slot.key, ...m });
        }
        if (cornerMatches.some(m => !m || !Number.isFinite(m.score))) continue;
        const byKey = Object.fromEntries(cornerMatches.map(m => [m.slot, m]));
        const points = CORNER_SLOTS.map(slot => {
            const m = byKey[slot.key];
            const tpl = prepared[slot.key];
            const t = pointsSpec[slot.key];
            // resconfig.ini 条目为 [文件名, x, y]，注入的 points 允许 [x, y] 二元组
            const px = (t ? (t.length >= 3 ? t[1] : t[0]) : tpl.width * 0.5) * m.scale;
            const py = (t ? (t.length >= 3 ? t[2] : t[1]) : tpl.height * 0.5) * m.scale;
            return [(m.x + px) / work.width, (m.y + py) / work.height];
        });
        // CORNER_SLOTS 是 [LU, RU, RD, LD]，恰好对应 [TL, TR, BR, BL]
        const scores = cornerMatches.map(m => m.score);
        const geometry = validate_detected_corners(points, { ...o, width: frame.width, height: frame.height });
        if (!geometry.ok) continue;
        if (Math.min(...scores) < o.minScore) continue;
        matches.push({
            scale,
            corners: points,
            scores,
            confidence: Math.min(...scores) * 0.5 + (scores.reduce((a, b) => a + b, 0) / scores.length) * 0.5,
            geometry,
            matchDetails: cornerMatches,
        });
    }
    if (!matches.length) return null;
    matches.sort((a, b) => b.confidence - a.confidence);
    const best = matches[0];
    return {
        corners: best.corners,
        variant: opts.variant || null,
        scores: best.scores,
        confidence: best.confidence,
        geometry: best.geometry,
        matches: best.matchDetails,
    };
}

/**
 * 自动检测入口：按机型/分辨率排序尝试全部模板变体，返回置信度最高的有效结果。
 * @param {Object} frame - { width, height, data }
 * @param {Object} templatesByVariant - { 'SC07E/res': { leftUp, ... } }
 * @param {Object} opts - { variant, model, minScore, aspect, ... }
 */
export function detect_trapezoid_corners(frame, templatesByVariant, opts = {}) {
    if (!frame || !templatesByVariant) return null;
    const variants = rank_template_variants({
        model: opts.model,
        width: frame.width,
        height: frame.height,
        variant: opts.variant,
    });
    let best = null;
    for (const variant of variants) {
        const tpls = templatesByVariant[variant];
        if (!tpls) continue;
        const r = detect_corners_with_variant(frame, tpls, { ...opts, variant });
        if (r && (!best || r.confidence > best.confidence)) best = r;
        // 高置信度直接定案，避免遍历全部 5 套模板拖慢一次性标定
        if (best && best.confidence >= (opts.earlyExitScore ?? 0.65)) break;
    }
    return best;
}

/** 在浏览器中从 assets/trapezoid 解码丝印角模板 JPG */
export async function load_corner_templates(variantKeys = null, deps = {}) {
    const fetchImpl = deps.fetch || (typeof fetch === 'function' ? fetch : null);
    const decode = deps.decodeImage || _default_decode_image;
    if (!fetchImpl || !decode) return {};
    const keys = Array.isArray(variantKeys) && variantKeys.length
        ? variantKeys.filter(k => TEMPLATE_ASSETS[k])
        : Object.keys(TEMPLATE_ASSETS);
    const out = {};
    for (const key of keys) {
        const meta = TEMPLATE_ASSETS[key];
        const config = CORNER_TEMPLATES[key];
        const tpls = {};
        for (const slot of CORNER_SLOTS) {
            const filename = config?.[slot.key]?.[0];
            if (!filename) break;
            const url = `${meta.assetDir}/${filename}`;
            const img = await decode(fetchImpl, url);
            tpls[slot.key] = img;
        }
        if (Object.keys(tpls).length === 4) out[key] = tpls;
    }
    return out;
}

async function _default_decode_image(fetchImpl, url) {
    const resp = await fetchImpl(url);
    if (!resp || !resp.ok) return null;
    const blob = await resp.blob();
    if (typeof createImageBitmap === 'function') {
        const bmp = await createImageBitmap(blob);
        const canvas = document.createElement('canvas');
        canvas.width = bmp.width;
        canvas.height = bmp.height;
        const ctx = canvas.getContext('2d', { willReadFrequently: true });
        ctx.drawImage(bmp, 0, 0);
        bmp.close?.();
        const rgba = ctx.getImageData(0, 0, canvas.width, canvas.height).data;
        const gray = new Uint8Array(canvas.width * canvas.height);
        for (let i = 0, p = 0; i < gray.length; i++, p += 4) {
            gray[i] = (rgba[p] * 77 + rgba[p + 1] * 150 + rgba[p + 2] * 29) >> 8;
        }
        return { width: canvas.width, height: canvas.height, data: gray };
    }
    return null;
}

/** 从 <video> / <canvas> 抓一帧到 RGBA ImageData，供自动检测使用 */
export function capture_frame_from_element(video, opts = {}) {
    if (!video || !video.videoWidth || !video.videoHeight) return null;
    const scale = Math.min(1, (opts.maxWidth || 960) / video.videoWidth);
    const width = Math.max(1, Math.round(video.videoWidth * scale));
    const height = Math.max(1, Math.round(video.videoHeight * scale));
    const canvas = document.createElement('canvas');
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    ctx.drawImage(video, 0, 0, width, height);
    return { width, height, data: ctx.getImageData(0, 0, width, height).data };
}
