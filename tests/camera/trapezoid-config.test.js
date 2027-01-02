import { test, describe } from 'node:test';
import assert from 'node:assert/strict';
import {
    DEFAULT_TRAPEZOID_KEY,
    sanitize_trapezoid_profiles,
    get_trapezoid_profile,
    set_trapezoid_profile,
    remove_trapezoid_profile,
    is_trapezoid_active,
    effective_trapezoid_homography,
} from '../../src/modules/camera/trapezoid-config.js';
import { DEFAULT_TRAPEZOID_ASPECT, apply_homography } from '../../src/modules/camera/trapezoid-math.js';

const CORNERS = [[0.12, 0.08], [0.88, 0.16], [0.82, 0.94], [0.18, 0.86]];

describe('梯形校正配置', () => {
    test('按设备隔离保存并读取校正档', () => {
        let profiles = set_trapezoid_profile(null, 'cam-1', { corners: CORNERS, enabled: true });
        profiles = set_trapezoid_profile(profiles, 'cam-2', {
            corners: [[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]],
            enabled: false,
        });
        assert.equal(is_trapezoid_active(profiles, 'cam-1'), true);
        assert.equal(is_trapezoid_active(profiles, 'cam-2'), false);
        assert.equal(get_trapezoid_profile(profiles, 'cam-unknown'), null);
        assert.equal(get_trapezoid_profile(profiles, null), null);
        assert.equal(get_trapezoid_profile(profiles, 'cam-1').aspect, DEFAULT_TRAPEZOID_ASPECT);
    });

    test('空设备 ID 落到默认档', () => {
        const profiles = set_trapezoid_profile(null, null, { corners: CORNERS });
        assert.equal(is_trapezoid_active(profiles, null), true);
        assert.equal(get_trapezoid_profile(profiles, 'cam-1'), null);
        assert.ok(get_trapezoid_profile(profiles, null));
        assert.equal(DEFAULT_TRAPEZOID_KEY, '__default__');
    });

    test('清洗损坏条目，关闭开关后不再产生校正矩阵', () => {
        assert.equal(sanitize_trapezoid_profiles(null), null);
        assert.equal(sanitize_trapezoid_profiles({ a: { corners: [[0, 0], [0, 0], [0, 0], [0, 0]] } }), null);
        const clean = sanitize_trapezoid_profiles({
            good: { corners: CORNERS, enabled: true, aspect: 3 },
            bad: { corners: [[1, 1], [2, 2], [3, 3], [4, 4]] },
            weirdAspect: { corners: CORNERS, aspect: -1 },
        });
        assert.equal(Object.keys(clean).length, 2);
        assert.equal(clean.good.aspect, 3);
        assert.equal(clean.weirdAspect.aspect, DEFAULT_TRAPEZOID_ASPECT);

        const off = set_trapezoid_profile(clean, 'good', { enabled: false });
        assert.equal(effective_trapezoid_homography(off, 'good'), null);
        const on = set_trapezoid_profile(off, 'good', { enabled: true });
        const H = effective_trapezoid_homography(on, 'good');
        assert.ok(H);
        const p = apply_homography(H, 0, 0);
        assert.ok(Math.abs(p.x - CORNERS[0][0]) < 1e-6 && Math.abs(p.y - CORNERS[0][1]) < 1e-6);
    });

    test('删除设备档后不影响其它设备', () => {
        let profiles = set_trapezoid_profile(null, 'cam-1', { corners: CORNERS });
        profiles = set_trapezoid_profile(profiles, 'cam-2', { corners: CORNERS });
        profiles = remove_trapezoid_profile(profiles, 'cam-1');
        assert.equal(get_trapezoid_profile(profiles, 'cam-1'), null);
        assert.ok(get_trapezoid_profile(profiles, 'cam-2'));
        assert.equal(remove_trapezoid_profile(profiles, 'cam-2'), null);
    });
});
