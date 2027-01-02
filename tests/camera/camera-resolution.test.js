import { test, describe } from 'node:test';
import assert from 'node:assert/strict';
import {
    capabilities_bounds,
    build_resolution_candidates,
    negotiate_camera_resolution,
    probe_supported_resolutions,
    read_track_resolution,
    try_resolution,
} from '../../src/modules/camera/camera-resolution.js';

/**
 * 模拟摄像头轨道：
 * - exact 只接受 supported 列表中的档位，否则抛 OverconstrainedError
 * - ideal 从 supported 中选面积最接近目标的档位（模拟驱动只给固定档）
 */
function makeTrack({ caps, initial, supported, rejectExact = false, rejectAll = false }) {
    let current = { width: initial.w, height: initial.h };
    const calls = [];
    return {
        calls,
        getCapabilities: () => caps,
        getSettings: () => ({ ...current, deviceId: 'cam-1', facingMode: 'user' }),
        async applyConstraints(c) {
            if (rejectAll) {
                const e = new Error('failed');
                e.name = 'NotReadableError';
                throw e;
            }
            const exactW = c.width?.exact;
            const mode = exactW != null ? 'exact' : 'ideal';
            const w = exactW ?? c.width?.ideal;
            const h = c.height?.exact ?? c.height?.ideal;
            calls.push({ mode, w, h });
            if (mode === 'exact') {
                if (rejectExact) {
                    const e = new Error('exact unsupported');
                    e.name = 'OverconstrainedError';
                    throw e;
                }
                const hit = supported.find(r => r.w === w && r.h === h);
                if (!hit) {
                    const e = new Error('Overconstrained');
                    e.name = 'OverconstrainedError';
                    throw e;
                }
                current = { width: hit.w, height: hit.h };
            } else {
                const sorted = supported.slice().sort((a, b) =>
                    Math.abs(a.w * a.h - w * h) - Math.abs(b.w * b.h - w * h));
                const hit = sorted[0] || { w: 640, h: 480 };
                current = { width: hit.w, height: hit.h };
            }
        },
    };
}

const CAPS_4K = { width: { min: 320, max: 3840 }, height: { min: 240, max: 2160 } };
const SUPPORTED_HIGH = [
    { w: 1920, h: 1080 },
    { w: 1280, h: 720 },
    { w: 800, h: 600 },
    { w: 640, h: 480 },
];

describe('摄像头分辨率协商', () => {
    test('能力上下限与候选按面积降序生成，独立 max 组合会被候选验证剔除', () => {
        assert.deepEqual(capabilities_bounds(CAPS_4K), {
            maxW: 3840, maxH: 2160, minW: 320, minH: 240,
        });
        const c = build_resolution_candidates(CAPS_4K, [{ w: 1000, h: 600 }]);
        assert.equal(c[0].key, '3840x2160', '能力上限居首');
        assert.ok(c.some(x => x.key === '1000x600'));
        for (let i = 1; i < c.length; i++) {
            assert.ok(c[i - 1].w * c[i - 1].h >= c[i].w * c[i].h, '面积降序');
        }
        assert.equal(new Set(c.map(x => x.key)).size, c.length, '去重');
        assert.ok(build_resolution_candidates(CAPS_4K, [{ w: 100, h: 100 }]).every(x => x.w >= 320));
    });

    test('自动模式忽略默认 1280x720，升级到设备真正支持的最高档 1920x1080', async () => {
        const track = makeTrack({ caps: CAPS_4K, initial: { w: 1280, h: 720 }, supported: SUPPORTED_HIGH });
        const res = await negotiate_camera_resolution(track, {
            targetWidth: 1280, targetHeight: 720, auto: true,
        });
        assert.equal(res.width, 1920);
        assert.equal(res.height, 1080);
        assert.equal(res.targetMet, false);
        assert.deepEqual(read_track_resolution(track), { w: 1920, h: 1080 });
        // 3840x2160 与 2560x1440 不支持，应被 exact 快速拒绝后才命中 1920x1080
        assert.deepEqual(track.calls, [
            { mode: 'exact', w: 3840, h: 2160 },
            { mode: 'ideal', w: 3840, h: 2160 },
            { mode: 'exact', w: 2560, h: 1440 },
            { mode: 'exact', w: 1920, h: 1080 },
        ]);
    });

    test('手动模式精确命中用户目标，不擅自升级', async () => {
        const track = makeTrack({ caps: CAPS_4K, initial: { w: 640, h: 480 }, supported: SUPPORTED_HIGH });
        const res = await negotiate_camera_resolution(track, {
            targetWidth: 1280, targetHeight: 720, auto: false,
        });
        assert.equal(res.width, 1280);
        assert.equal(res.height, 720);
        assert.equal(res.targetMet, true);
        assert.equal(res.attempts, 1);
        assert.deepEqual(track.calls, [{ mode: 'exact', w: 1280, h: 720 }]);
    });

    test('手动目标不被设备支持时降级到最高有效档，不落到 640x480', async () => {
        const track = makeTrack({ caps: CAPS_4K, initial: { w: 640, h: 480 }, supported: SUPPORTED_HIGH });
        const res = await negotiate_camera_resolution(track, {
            targetWidth: 1000, targetHeight: 600, auto: false,
        });
        assert.equal(res.width, 1920);
        assert.equal(res.height, 1080);
        assert.equal(res.targetMet, false);
    });

    test('驱动不支持 exact 时 ideal 回落到实际最高档，后续只做 exact 扫描', async () => {
        const track = makeTrack({
            caps: CAPS_4K, initial: { w: 640, h: 480 }, supported: SUPPORTED_HIGH, rejectExact: true,
        });
        const res = await negotiate_camera_resolution(track, { auto: true });
        assert.equal(res.width, 1920);
        assert.equal(res.height, 1080);
        assert.deepEqual(track.calls, [
            { mode: 'exact', w: 3840, h: 2160 },
            { mode: 'ideal', w: 3840, h: 2160 },
            { mode: 'exact', w: 2560, h: 1440 },
            { mode: 'exact', w: 1920, h: 1080 },
            { mode: 'exact', w: 1600, h: 1200 },
            { mode: 'exact', w: 1280, h: 960 },
            { mode: 'exact', w: 1280, h: 720 },
            { mode: 'exact', w: 800, h: 600 },
            { mode: 'exact', w: 640, h: 480 },
        ]);
    });

    test('applyConstraints 全部失败时返回当前实际分辨率且不抛错', async () => {
        const track = makeTrack({
            caps: CAPS_4K, initial: { w: 1280, h: 720 }, supported: SUPPORTED_HIGH, rejectAll: true,
        });
        const res = await negotiate_camera_resolution(track, { auto: true });
        assert.equal(res.width, 1280);
        assert.equal(res.height, 720);
        assert.equal(await try_resolution(track, 1920, 1080), null);
    });

    test('probe_supported_resolutions 只返回实际验证通过的档位，默认最高有效档在前', async () => {
        const track = makeTrack({ caps: CAPS_4K, initial: { w: 640, h: 480 }, supported: SUPPORTED_HIGH });
        const list = await probe_supported_resolutions(track, CAPS_4K);
        assert.deepEqual(list.map(r => r.key), ['1920x1080', '1280x720', '800x600', '640x480']);
        assert.equal(list[0].label, '1920 x 1080 (1080p)');
        assert.ok(!list.some(r => r.key === '3840x2160'), '独立 max 拼出的无效组合不得出现');
    });

    test('probe_supported_resolutions 全部验证失败时至少返回当前实际分辨率', async () => {
        const track = makeTrack({
            caps: CAPS_4K, initial: { w: 1280, h: 720 }, supported: SUPPORTED_HIGH, rejectAll: true,
        });
        const list = await probe_supported_resolutions(track, CAPS_4K);
        assert.equal(list.length, 1);
        assert.equal(list[0].key, '1280x720');
    });
});
