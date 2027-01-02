/**
 * 梯形校正零拷贝合成路径（CSS matrix3d）
 *
 * 任意 2D 单应性都可嵌入 4×4 矩阵，用 CSS transform: matrix3d 表达：
 * 浏览器合成器直接把硬件解码的 <video> 纹理做透视正确映射，不经过 WebGL
 * texImage2D/texSubImage2D 上传，也没有逐帧 JS 回调，与关闭校正走同一条
 * 原生视频合成路径。
 *
 * 只在拍照时按需回退 WebGL 渲染器抓一帧高分辨率图像，预览零拷贝。
 */

import { corners_to_pixels, rectified_output_size, solve_homography } from './trapezoid-math.js';
import { PADDING_RGB } from './trapezoid-params.js';

/** caliconfig.ini [padding] padding_R/G/B = 51/51/51 */
export const TRAPEZOID_COMPOSITOR_PADDING_RGB = PADDING_RGB;

/**
 * 行主序 3×3 单应性 → CSS matrix3d 的 16 个列主序参数。
 * F 把视频元素局部坐标映射到输出矩形坐标：
 *   (x', y') = (F0*x + F1*y + F2, F3*x + F4*y + F5) / (F6*x + F7*y + F8)
 * 嵌入 4×4 后第三行/列保持 z 解耦，合成器的透视除法与齐次除法完全等价。
 */
export function homography_to_css_matrix3d(F) {
    if (!F || F.length !== 9 || F.some(v => !Number.isFinite(v))) return null;
    const norm = Math.abs(F[8]) > 1e-12 ? Math.abs(F[8]) : (Math.hypot(...F) || 1);
    const k = (F[8] < 0 ? -1 : 1) / norm;
    const m = F.map(v => v * k);
    return [
        m[0], m[3], 0, m[6],
        m[1], m[4], 0, m[7],
        0,    0,    1, 0,
        m[2], m[5], 0, m[8],
    ];
}

export function css_matrix3d_string(m) {
    if (!m || m.length !== 16 || m.some(v => !Number.isFinite(v))) return '';
    // 12 位小数避免 1e-5 量级的透视系数被截断，与 WebGL float32 保持亚像素一致
    return `matrix3d(${m.map(v => Number(v.toFixed(12))).join(',')})`;
}

/**
 * 输出画面在画布中的等比显示框：与 _video_box() 使用同一适配约束
 * （screenW×screenH 内等比，居中于 canvasW×canvasH），宽高比严格等于输出 aspect。
 * CSS 合成与 WebGL 预览共用此框，保证两条路径显示尺寸、位置、比例完全一致。
 */
export function trapezoid_display_box(outputSize, config) {
    if (!outputSize || !outputSize.width || !outputSize.height) return null;
    const canvasW = Number(config?.canvasW) || 1000;
    const canvasH = Number(config?.canvasH) || 600;
    const baseW = Number(config?.screenW) > 0 ? config.screenW : canvasW;
    const baseH = Number(config?.screenH) > 0 ? config.screenH : canvasH;
    const ratio = outputSize.width / outputSize.height;
    let width, height;
    if (baseW / baseH > ratio) {
        height = baseH;
        width = baseH * ratio;
    } else {
        width = baseW;
        height = baseW / ratio;
    }
    return { width, height, left: (canvasW - width) / 2, top: (canvasH - height) / 2 };
}

/**
 * 计算零拷贝合成参数。
 * drawW/drawH 是视频元素在画布中的 CSS 尺寸；displaySize 是统一显示框（缺省用 outputSize）。
 * F 将视频局部四角映射到显示框四角；输出尺寸仍按 A4 展示区比例与
 * CompressImageMaxWidth/Height 上限计算。
 */
export function compute_zero_copy_trapezoid({ corners, aspect, sourceW, sourceH, drawW, drawH, displaySize = null }) {
    if (!corners || !drawW || !drawH || !sourceW || !sourceH) return null;
    const outputSize = rectified_output_size(corners, sourceW, sourceH, aspect);
    if (!outputSize) return null;
    const localCorners = corners_to_pixels(corners, drawW, drawH);
    if (!localCorners) return null;
    const target = displaySize && displaySize.width > 0 && displaySize.height > 0 ? displaySize : outputSize;
    const { width: outW, height: outH } = target;
    const F = solve_homography(localCorners, [[0, 0], [outW, 0], [outW, outH], [0, outH]]);
    if (!F) return null;
    const matrix3d = homography_to_css_matrix3d(F);
    if (!matrix3d) return null;
    return { outputSize, displaySize: target, matrix3d, localCorners, forward: F };
}
