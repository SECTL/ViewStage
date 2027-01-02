import { test, describe } from 'node:test';
import assert from 'node:assert/strict';
import {
    compute_zero_copy_trapezoid,
    css_matrix3d_string,
    homography_to_css_matrix3d,
    trapezoid_display_box,
    TRAPEZOID_COMPOSITOR_PADDING_RGB,
} from '../../src/modules/camera/trapezoid-compositor.js';
import { rectified_output_size, corners_to_pixels, rectify_homography, invert_homography } from '../../src/modules/camera/trapezoid-math.js';
import { PADDING_RGB } from '../../src/modules/camera/trapezoid-params.js';

const CORNERS = [[0.08, 0.1], [0.94, 0.12], [0.9, 0.92], [0.12, 0.88]];

/** CSS matrix3d 对局部点 (x,y,0,1) 的透视投影结果 */
function apply_css_matrix(m, x, y) {
    const w = m[3] * x + m[7] * y + m[15];
    return [
        (m[0] * x + m[4] * y + m[12]) / w,
        (m[1] * x + m[5] * y + m[13]) / w,
    ];
}

describe('梯形校正零拷贝合成数学', () => {
    test('padding 灰与参数真相源一致', () => {
        assert.deepEqual(TRAPEZOID_COMPOSITOR_PADDING_RGB, PADDING_RGB);
        assert.deepEqual(TRAPEZOID_COMPOSITOR_PADDING_RGB, [51, 51, 51]);
    });

    test('2D 单应性嵌入 matrix3d：四角精确映射到输出矩形', () => {
        const drawW = 1000;
        const drawH = 562.5;
        const plan = compute_zero_copy_trapezoid({
            corners: CORNERS,
            aspect: 287 / 200,
            sourceW: 1920,
            sourceH: 1080,
            drawW,
            drawH,
        });
        assert.ok(plan);
        assert.deepEqual(plan.outputSize, rectified_output_size(CORNERS, 1920, 1080, 287 / 200));
        assert.deepEqual(plan.localCorners, corners_to_pixels(CORNERS, drawW, drawH));

        const { width: outW, height: outH } = plan.outputSize;
        const expected = [[0, 0], [outW, 0], [outW, outH], [0, outH]];
        plan.localCorners.forEach((p, i) => {
            const got = apply_css_matrix(plan.matrix3d, p[0], p[1]);
            assert.ok(Math.abs(got[0] - expected[i][0]) < 1e-6, `corner ${i} x`);
            assert.ok(Math.abs(got[1] - expected[i][1]) < 1e-6, `corner ${i} y`);
        });
        assert.match(css_matrix3d_string(plan.matrix3d), /^matrix3d\([-\d.,e]+\)$/);
    });

    test('matrix3d 第三行/列解耦 z，且归一化后 m44 为正', () => {
        const plan = compute_zero_copy_trapezoid({
            corners: CORNERS,
            aspect: 287 / 200,
            sourceW: 1920,
            sourceH: 1080,
            drawW: 1000,
            drawH: 562.5,
        });
        const m = plan.matrix3d;
        assert.equal(m[2], 0);
        assert.equal(m[6], 0);
        assert.equal(m[8], 0);
        assert.equal(m[9], 0);
        assert.equal(m[10], 1);
        assert.equal(m[11], 0);
        assert.equal(m[14], 0);
        assert.ok(m[15] > 0);
    });

    test('负齐次缩放的矩阵与正缩放表示同一变换', () => {
        const F = [0.8, 0.05, 10, -0.02, 0.9, 20, 0.0001, -0.0002, 1.2];
        const a = homography_to_css_matrix3d(F);
        const b = homography_to_css_matrix3d(F.map(v => -v));
        for (const [x, y] of [[0, 0], [640, 360], [1920, 1080]]) {
            const pa = apply_css_matrix(a, x, y);
            const pb = apply_css_matrix(b, x, y);
            assert.ok(Math.abs(pa[0] - pb[0]) < 1e-9);
            assert.ok(Math.abs(pa[1] - pb[1]) < 1e-9);
        }
    });

    test('统一显示框按输出 aspect 等比适配并居中，不超出 screen 范围', () => {
        const config = { canvasW: 1000, canvasH: 600, screenW: 1000, screenH: 600 };
        const out = rectified_output_size(CORNERS, 1920, 1080, 287 / 200);
        const box = trapezoid_display_box(out, config);
        assert.ok(Math.abs(box.width / box.height - out.width / out.height) < 1e-9);
        assert.ok(box.width <= config.screenW + 1e-9 && box.height <= config.screenH + 1e-9);
        assert.ok(Math.abs(box.left - (config.canvasW - box.width) / 2) < 1e-9);
        assert.ok(Math.abs(box.top - (config.canvasH - box.height) / 2) < 1e-9);
        assert.equal(trapezoid_display_box(null, config), null);
    });

    test('displaySize 生效：四角精确映射到统一显示框，与 WebGL aspect 缩放单应性逐点等价', () => {
        const aspect = 287 / 200;
        const drawW = 1000, drawH = 562.5;
        const box = trapezoid_display_box({ width: 1575, height: 1098 }, { canvasW: 1000, canvasH: 600, screenW: 1000, screenH: 600 });
        const plan = compute_zero_copy_trapezoid({
            corners: CORNERS, aspect, sourceW: 1920, sourceH: 1080, drawW, drawH, displaySize: box,
        });
        assert.equal(plan.displaySize, box);
        const expected = [[0, 0], [box.width, 0], [box.width, box.height], [0, box.height]];
        plan.localCorners.forEach((p, i) => {
            const got = apply_css_matrix(plan.matrix3d, p[0], p[1]);
            assert.ok(Math.hypot(got[0] - expected[i][0], got[1] - expected[i][1]) < 1e-6);
        });
        // WebGL：H 输出域 [0,aspect]×[0,1]，左乘 diag(aspect,1,1) 后输入 [0,1]²
        const H = rectify_homography(CORNERS, aspect);
        const Hs = [H[0] * aspect, H[1], H[2], H[3] * aspect, H[4], H[5], H[6] * aspect, H[7], H[8]];
        const invCss = homography_to_css_matrix3d(invert_homography(plan.forward));
        for (const [x, y] of [[0, 0], [box.width, 0], [box.width, box.height], [0, box.height], [box.width * 0.37, box.height * 0.63]]) {
            const local = apply_css_matrix(invCss, x, y);
            const cssSrc = [local[0] / drawW, local[1] / drawH];
            const u = x / box.width, v = y / box.height;
            const w = Hs[6] * u + Hs[7] * v + Hs[8];
            const glSrc = [(Hs[0] * u + Hs[1] * v + Hs[2]) / w, (Hs[3] * u + Hs[4] * v + Hs[5]) / w];
            assert.ok(Math.hypot(cssSrc[0] - glSrc[0], cssSrc[1] - glSrc[1]) < 1e-9, `(${x},${y})`);
        }
        assert.match(css_matrix3d_string(plan.matrix3d), /^matrix3d\([-\d.,]+\)$/);
    });

    test('无效输入返回 null', () => {
        assert.equal(homography_to_css_matrix3d(null), null);
        assert.equal(homography_to_css_matrix3d([1, 2, 3]), null);
        assert.equal(css_matrix3d_string(null), '');
        assert.equal(compute_zero_copy_trapezoid({ corners: null, sourceW: 1920, sourceH: 1080, drawW: 1000, drawH: 562 }), null);
        assert.equal(compute_zero_copy_trapezoid({ corners: CORNERS, sourceW: 0, sourceH: 1080, drawW: 1000, drawH: 562 }), null);
    });
});
