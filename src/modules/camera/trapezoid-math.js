/**
 * 梯形校正核心数学（纯函数，可单测）
 *
 * 标定思路：确定原始画面中目标矩形（A4 纸）的四个角点，
 * 求单应性矩阵把畸变四边形拉正为矩形；预览、拍照、坐标换算全部共用同一矩阵。
 *
 * 坐标约定：
 *  - 四角顺序固定为 [左上 TL, 右上 TR, 右下 BR, 左下 BL]；
 *  - 外部配置用归一化坐标 [0..1]，相对源画面宽高；
 *  - 矩阵 H 表示「输出矩形坐标 → 源画面坐标」，便于 GPU 逐像素反向采样；
 *  - 3×3 矩阵按行主序存储：[h11,h12,h13, h21,h22,h23, h31,h32,h33]。
 */

import { A4_DISPLAY_ASPECT, CAMERA_RESOLUTIONS } from './trapezoid-params.js';

/** caliconfig.ini [show]：A4 297×210mm 边缘各预留 5mm，展示区 287×200mm */
export const DEFAULT_TRAPEZOID_ASPECT = A4_DISPLAY_ASPECT;

const EPS = 1e-12;

function _normalize_points(pts) {
    let cx = 0;
    let cy = 0;
    for (const [x, y] of pts) { cx += x; cy += y; }
    cx /= pts.length;
    cy /= pts.length;
    const shifted = pts.map(([x, y]) => [x - cx, y - cy]);
    let mean = 0;
    for (const [x, y] of shifted) mean += Math.hypot(x, y);
    mean /= pts.length;
    const s = mean > EPS ? Math.SQRT2 / mean : 1;
    return {
        cx, cy, s,
        pts: shifted.map(([x, y]) => [x * s, y * s]),
    };
}

function _normalize_matrix(n) {
    return [n.s, 0, -n.s * n.cx, 0, n.s, -n.s * n.cy, 0, 0, 1];
}

function _inverse_normalize_matrix(n) {
    return [1 / n.s, 0, n.cx, 0, 1 / n.s, n.cy, 0, 0, 1];
}

function _mul3(a, b) {
    const out = new Array(9);
    for (let r = 0; r < 3; r++) {
        for (let c = 0; c < 3; c++) {
            out[r * 3 + c] = a[r * 3] * b[c]
                + a[r * 3 + 1] * b[3 + c]
                + a[r * 3 + 2] * b[6 + c];
        }
    }
    return out;
}

function _solve_linear(a, b) {
    const n = b.length;
    const m = a.map((row, i) => [...row, b[i]]);
    for (let col = 0; col < n; col++) {
        let pivot = col;
        for (let r = col + 1; r < n; r++) {
            if (Math.abs(m[r][col]) > Math.abs(m[pivot][col])) pivot = r;
        }
        if (Math.abs(m[pivot][col]) < EPS) return null;
        if (pivot !== col) {
            const tmp = m[col]; m[col] = m[pivot]; m[pivot] = tmp;
        }
        const d = m[col][col];
        for (let c = col; c <= n; c++) m[col][c] /= d;
        for (let r = 0; r < n; r++) {
            if (r === col) continue;
            const f = m[r][col];
            if (f === 0) continue;
            for (let c = col; c <= n; c++) m[r][c] -= f * m[col][c];
        }
    }
    return m.map(row => row[n]);
}

/**
 * 由 4 组对应点求单应性矩阵 H，使 dst → src。
 * 采用归一化 DLT + 部分主元高斯消元，避免大坐标下的数值病态。
 * @param {Array<[number,number]>} dst 输出矩形四角（如 [0,0],[W,0],[W,H],[0,H]）
 * @param {Array<[number,number]>} src 源画面四角（TL,TR,BR,BL）
 * @returns {number[]|null} 行主序 3×3 矩阵；退化时返回 null
 */
export function solve_homography(dst, src) {
    if (!Array.isArray(dst) || !Array.isArray(src) || dst.length !== 4 || src.length !== 4) return null;
    const nd = _normalize_points(dst);
    const ns = _normalize_points(src);
    const A = [];
    const b = [];
    for (let i = 0; i < 4; i++) {
        const [u, v] = nd.pts[i];
        const [x, y] = ns.pts[i];
        A.push([u, v, 1, 0, 0, 0, -x * u, -x * v]);
        b.push(x);
        A.push([0, 0, 0, u, v, 1, -y * u, -y * v]);
        b.push(y);
    }
    const h = _solve_linear(A, b);
    if (!h || h.some(v => !Number.isFinite(v))) return null;
    const Hn = [...h, 1];
    const H = _mul3(_inverse_normalize_matrix(ns), _mul3(Hn, _normalize_matrix(nd)));
    const norm = Math.hypot(H[0], H[1], H[3], H[4]) || 1;
    return H.map(v => v / norm);
}

/** 作用 3×3 单应性矩阵于点 (x,y)；返回 null 表示落在无穷远 */
export function apply_homography(H, x, y) {
    if (!H || H.length !== 9) return null;
    const w = H[6] * x + H[7] * y + H[8];
    if (Math.abs(w) < EPS) return null;
    return {
        x: (H[0] * x + H[1] * y + H[2]) / w,
        y: (H[3] * x + H[4] * y + H[5]) / w,
    };
}

/** 求 3×3 矩阵逆；不可逆返回 null */
export function invert_homography(H) {
    if (!H || H.length !== 9) return null;
    const [a, b, c, d, e, f, g, h, i] = H;
    const A = e * i - f * h;
    const B = c * h - b * i;
    const C = b * f - c * e;
    const det = a * A + d * B + g * C;
    if (Math.abs(det) < EPS) return null;
    return [
        A / det, B / det, C / det,
        (f * g - d * i) / det, (a * i - c * g) / det, (c * d - a * f) / det,
        (d * h - e * g) / det, (b * g - a * h) / det, (a * e - b * d) / det,
    ];
}

/** 由归一化源四角构造「输出矩形 → 源归一化坐标」的矩阵 */
export function rectify_homography(corners, aspect = DEFAULT_TRAPEZOID_ASPECT) {
    const valid = validate_corners(corners);
    if (!valid) return null;
    const w = aspect > 0 ? aspect : DEFAULT_TRAPEZOID_ASPECT;
    return solve_homography([[0, 0], [w, 0], [w, 1], [0, 1]], corners);
}

/** 判断 4 个归一化角点是否构成有效凸四边形（TL,TR,BR,BL 绕序） */
export function validate_corners(corners) {
    if (!Array.isArray(corners) || corners.length !== 4) return false;
    for (const p of corners) {
        if (!Array.isArray(p) || p.length !== 2) return false;
        const [x, y] = p;
        if (!Number.isFinite(x) || !Number.isFinite(y) || x < 0 || x > 1 || y < 0 || y > 1) return false;
    }
    let sign = 0;
    for (let i = 0; i < 4; i++) {
        const a = corners[i];
        const b = corners[(i + 1) % 4];
        const c = corners[(i + 2) % 4];
        const cross = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0]);
        if (Math.abs(cross) < 1e-6) return false;
        const s = cross > 0 ? 1 : -1;
        if (sign && s !== sign) return false;
        sign = s;
    }
    return true;
}

/** 把 4 组像素坐标转为归一化坐标 */
export function corners_from_pixels(points, width, height) {
    if (!width || !height) return null;
    const out = points.map(([x, y]) => [x / width, y / height]);
    return validate_corners(out) ? out : null;
}

/** 把 4 组归一化坐标转为像素坐标 */
export function corners_to_pixels(corners, width, height) {
    if (!validate_corners(corners)) return null;
    return corners.map(([x, y]) => [x * width, y * height]);
}

/** 展开为 WebGL uniform 所需的扁平数组 [x0,y0,x1,y1,x2,y2,x3,y3] */
export function corners_to_flat(corners) {
    return validate_corners(corners) ? corners.flat() : null;
}

/**
 * 根据源四角、源分辨率与输出宽高比估计校正画布尺寸。
 * 默认压缩上限：4000×2900（见 CAMERA_RESOLUTIONS.compressMaxWidth / compressMaxHeight）。
 */
export function rectified_output_size(corners, sourceWidth, sourceHeight, aspect = DEFAULT_TRAPEZOID_ASPECT, maxSide = null) {
    const px = corners_to_pixels(corners, sourceWidth, sourceHeight);
    if (!px) return null;
    const [tl, tr, br, bl] = px;
    const top = Math.hypot(tr[0] - tl[0], tr[1] - tl[1]);
    const bottom = Math.hypot(br[0] - bl[0], br[1] - bl[1]);
    const left = Math.hypot(bl[0] - tl[0], bl[1] - tl[1]);
    const right = Math.hypot(br[0] - tr[0], br[1] - tr[1]);
    const ratio = aspect > 0 ? aspect : DEFAULT_TRAPEZOID_ASPECT;
    // 水平/垂直两组边长取较大估计，确保校正后的矩形不裁掉源内容
    const widthEstimate = Math.max((top + bottom) / 2, ((left + right) / 2) * ratio);
    let w = Math.max(320, Math.round(widthEstimate));
    let h = Math.max(240, Math.round(w / ratio));
    const maxW = maxSide || CAMERA_RESOLUTIONS.compressMaxWidth;
    const maxH = maxSide || CAMERA_RESOLUTIONS.compressMaxHeight;
    const k = Math.min(1, maxW / w, maxH / h);
    if (k < 1) {
        w = Math.round(w * k);
        h = Math.round(h * k);
    }
    return { width: w, height: h };
}
