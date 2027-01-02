import { test, describe } from 'node:test';
import assert from 'node:assert/strict';
import {
    DEFAULT_TRAPEZOID_ASPECT,
    solve_homography,
    apply_homography,
    invert_homography,
    rectify_homography,
    validate_corners,
    corners_from_pixels,
    corners_to_pixels,
    corners_to_flat,
    rectified_output_size,
} from '../../src/modules/camera/trapezoid-math.js';

function near(a, b, tol = 1e-6) {
    return Math.abs(a - b) <= tol;
}

describe('梯形校正单应性数学', () => {
    test('矩形角的单应性退化为等比缩放', () => {
        const src = [[0, 0], [1, 0], [1, 1], [0, 1]];
        const H = rectify_homography(src, 1);
        const p = apply_homography(H, 0.25, 0.75);
        assert.ok(near(p.x, 0.25) && near(p.y, 0.75));
    });

    test('梯形四角经输出→源映射精确命中源四角', () => {
        const src = [[0.12, 0.08], [0.88, 0.16], [0.82, 0.94], [0.18, 0.86]];
        const H = rectify_homography(src, DEFAULT_TRAPEZOID_ASPECT);
        assert.ok(H);
        const dst = [[0, 0], [DEFAULT_TRAPEZOID_ASPECT, 0], [DEFAULT_TRAPEZOID_ASPECT, 1], [0, 1]];
        for (let i = 0; i < 4; i++) {
            const p = apply_homography(H, dst[i][0], dst[i][1]);
            assert.ok(near(p.x, src[i][0], 1e-6), `corner ${i} x`);
            assert.ok(near(p.y, src[i][1], 1e-6), `corner ${i} y`);
        }
        const inv = invert_homography(H);
        for (let i = 0; i < 4; i++) {
            const p = apply_homography(inv, src[i][0], src[i][1]);
            assert.ok(near(p.x, dst[i][0], 1e-6), `inverse ${i} x`);
            assert.ok(near(p.y, dst[i][1], 1e-6), `inverse ${i} y`);
        }
    });

    test('solve_homography 支持任意 4 组对应点，退化输入返回 null', () => {
        const dst = [[0, 0], [100, 0], [100, 80], [0, 80]];
        const src = [[10, 12], [210, 30], [190, 220], [25, 190]];
        const H = solve_homography(dst, src);
        assert.ok(H);
        const p = apply_homography(H, 50, 40);
        assert.ok(p && Number.isFinite(p.x) && Number.isFinite(p.y));
        assert.equal(solve_homography(dst, src.slice(0, 3)), null);
        assert.equal(solve_homography([[0, 0], [0, 0], [0, 0], [0, 0]], src), null);
        assert.equal(invert_homography([0, 0, 0, 0, 0, 0, 0, 0, 0]), null);
        assert.equal(apply_homography([1, 0, 0, 0, 1, 0, 0, 0, 0], 1, 1), null);
    });

    test('角点校验拒绝越界、共线与绕序错乱', () => {
        assert.equal(validate_corners([[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]]), true);
        assert.equal(validate_corners([[0.1, 0.1], [0.9, 0.1], [0.1, 0.9], [0.9, 0.9]]), false);
        assert.equal(validate_corners([[0.1, 0.1], [0.2, 0.2], [0.3, 0.3], [0.4, 0.4]]), false);
        assert.equal(validate_corners([[-0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]]), false);
        assert.equal(validate_corners(null), false);
    });

    test('像素/归一化坐标互转与扁平化', () => {
        const corners = [[0.1, 0.2], [0.8, 0.2], [0.8, 0.9], [0.1, 0.9]];
        const px = corners_to_pixels(corners, 2000, 1000);
        assert.deepEqual(px, [[200, 200], [1600, 200], [1600, 900], [200, 900]]);
        const back = corners_from_pixels(px, 2000, 1000);
        for (let i = 0; i < 4; i++) {
            assert.ok(near(back[i][0], corners[i][0]) && near(back[i][1], corners[i][1]));
        }
        assert.deepEqual(corners_to_flat(corners), [0.1, 0.2, 0.8, 0.2, 0.8, 0.9, 0.1, 0.9]);
        assert.equal(corners_from_pixels(px, 0, 0), null);
    });

    test('输出尺寸遵循 A4 比例并限制最大边', () => {
        const corners = [[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]];
        const size = rectified_output_size(corners, 1920, 1080, DEFAULT_TRAPEZOID_ASPECT, 4000);
        assert.ok(size.width > 1000);
        assert.ok(near(size.width / size.height, DEFAULT_TRAPEZOID_ASPECT, 0.01));
        const capped = rectified_output_size(corners, 3840, 2160, DEFAULT_TRAPEZOID_ASPECT, 2000);
        assert.equal(Math.max(capped.width, capped.height), 2000);
        assert.equal(rectified_output_size(null, 1920, 1080), null);
    });
});
