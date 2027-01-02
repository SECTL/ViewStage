import { test, describe } from 'node:test';
import assert from 'node:assert/strict';
import {
    AUTO_DETECT_DEFAULTS,
    prepare_template,
    validate_detected_corners,
    rank_template_variants,
    detect_corners_with_variant,
    detect_trapezoid_corners,
} from '../../src/modules/camera/trapezoid-auto-detect.js';
import { CORNER_TEMPLATES, TEMPLATE_ASSETS } from '../../src/modules/camera/trapezoid-params.js';
import { DEFAULT_TRAPEZOID_ASPECT } from '../../src/modules/camera/trapezoid-math.js';

/** 合成丝印角标：L 形臂，dark=true 模拟 SC13 黑角标浅灰底 */
function make_corner_template(w, h, arm, corner, dark = false) {
    const bg = dark ? 205 : 8;
    const mark = dark ? 18 : 248;
    const data = new Uint8Array(w * h).fill(bg);
    for (let y = 0; y < h; y++) {
        for (let x = 0; x < w; x++) {
            const left = x < arm;
            const right = x >= w - arm;
            const top = y < arm;
            const bottom = y >= h - arm;
            const on = corner === 'leftUp' ? (left || top)
                : corner === 'rightUp' ? (right || top)
                    : corner === 'rightDown' ? (right || bottom)
                        : (left || bottom);
            if (on) data[y * w + x] = mark;
        }
    }
    return { width: w, height: h, data };
}

const SLOTS = ['leftUp', 'rightUp', 'rightDown', 'leftDown'];

function make_synthetic_scene({ dark = false, width = 960, height = 720, arm = 12, noise = 0 } = {}) {
    const tw = 48, th = 48;
    const templates = {};
    const points = {};
    for (const slot of SLOTS) {
        templates[slot] = make_corner_template(tw, th, arm, slot, dark);
        points[slot] = [
            slot.includes('left') ? arm + 3 : tw - arm - 3,
            slot.includes('Up') ? arm + 3 : th - arm - 3,
        ];
    }
    // 与 A4 展示区 287/200 宽高比一致的梯形目标
    const targetPx = {
        leftUp: [180, 150],
        rightUp: [780, 160],
        rightDown: [770, 578],
        leftDown: [170, 568],
    };
    const bg = dark ? 205 : 8;
    const frame = new Uint8Array(width * height).fill(bg);
    for (const slot of SLOTS) {
        const [px, py] = points[slot];
        const x0 = Math.round(targetPx[slot][0] - px);
        const y0 = Math.round(targetPx[slot][1] - py);
        for (let y = 0; y < th; y++) {
            for (let x = 0; x < tw; x++) {
                const fx = x0 + x, fy = y0 + y;
                if (fx < 0 || fx >= width || fy < 0 || fy >= height) continue;
                let v = templates[slot].data[y * tw + x];
                if (noise) v = Math.max(0, Math.min(255, v + (((fx * 37 + fy * 91) % (noise * 2 + 1)) - noise)));
                frame[fy * width + fx] = v;
            }
        }
    }
    const corners = SLOTS.map(slot => [targetPx[slot][0] / width, targetPx[slot][1] / height]);
    return { frame, width, height, templates, points, corners };
}

describe('丝印角自动校正检测', () => {
    test('模板关键点与资源清单对齐 resconfig.ini 全部 5 套', () => {
        assert.equal(Object.keys(CORNER_TEMPLATES).length, 5);
        assert.deepEqual(Object.keys(CORNER_TEMPLATES).sort(), Object.keys(TEMPLATE_ASSETS).sort());
        for (const [key, cfg] of Object.entries(CORNER_TEMPLATES)) {
            const meta = TEMPLATE_ASSETS[key];
            assert.equal(meta.assetDir, `assets/trapezoid/${key}`);
            for (const slot of SLOTS) {
                assert.equal(cfg[slot].length, 3);
                assert.equal(meta.sizes[slot].length, 2);
            }
        }
    });

    test('几何校验按像素宽高还原 A4 展示区比例，拒绝退化与越界四边形', () => {
        const scene = make_synthetic_scene();
        const ok = validate_detected_corners(scene.corners, { width: scene.width, height: scene.height });
        assert.equal(ok.ok, true);
        assert.ok(Math.abs(ok.aspect / DEFAULT_TRAPEZOID_ASPECT - 1) < 0.05);

        // 归一化坐标看起来接近正方形，但实际像素比例 1.435 是合法的
        const squareInPixels = [[0.2, 0.2], [0.8, 0.2], [0.8, 0.7], [0.2, 0.7]];
        assert.equal(validate_detected_corners(squareInPixels, { width: 960, height: 720 }).ok, true);
        // 同样坐标在非 4:3 画面下比例失真，应被拒绝
        assert.equal(validate_detected_corners(squareInPixels, { width: 960, height: 1440 }).ok, false);
        assert.equal(validate_detected_corners([[0.1, 0.1], [0.2, 0.1], [0.15, 0.15], [0.1, 0.2]]).ok, false);
    });

    test('候选变体按机型优先、参考分辨率接近度排序', () => {
        const ranked = rank_template_variants({ model: 'SC13', width: 3264, height: 2448 });
        assert.equal(ranked[0], 'SC13/res');
        const f = rank_template_variants({ model: 'SC07F', width: 3840, height: 2160 });
        assert.equal(f[0], 'SC07F/res_3840_2160');
        assert.deepEqual(rank_template_variants({ variant: 'SC07E/res' }), ['SC07E/res']);
    });

    test('prepare_template 提取亮像素稀疏点，暗角标反相后同样可用', () => {
        const tpl = make_corner_template(48, 48, 12, 'leftUp', false);
        const p = prepare_template(tpl, AUTO_DETECT_DEFAULTS);
        assert.ok(p.brightSamples.length >= 8 && p.brightSamples.length <= AUTO_DETECT_DEFAULTS.maxSamples);
        assert.ok(p.brightSamples.every(([x, y]) => tpl.data[y * 48 + x] >= p.threshold));
        const dark = make_corner_template(48, 48, 12, 'leftUp', true);
        const inv = prepare_template({ ...dark, data: Uint8Array.from(dark.data, v => 255 - v) }, AUTO_DETECT_DEFAULTS);
        assert.ok(inv.brightSamples.length >= 8);
    });

    test('白角标黑底：自动识别四角误差小于 1% 并给出高置信度', () => {
        const scene = make_synthetic_scene();
        const r = detect_corners_with_variant(
            { width: scene.width, height: scene.height, data: scene.frame },
            scene.templates,
            { variant: 'TEST', points: scene.points, scales: [1.0] }
        );
        assert.ok(r, '应检测到四角');
        assert.ok(r.confidence > 0.7, `置信度偏低: ${r.confidence}`);
        const err = r.corners.map(([x, y], i) => Math.hypot(x - scene.corners[i][0], y - scene.corners[i][1]));
        assert.ok(Math.max(...err) < 0.01, `角点误差过大: ${err}`);
    });

    test('黑角标浅灰底（SC13 极性）：反相后仍精确识别四角', () => {
        const scene = make_synthetic_scene({ dark: true });
        const r = detect_corners_with_variant(
            { width: scene.width, height: scene.height, data: scene.frame },
            scene.templates,
            { variant: 'TEST', points: scene.points, scales: [1.0] }
        );
        assert.ok(r, '应检测到暗色角标');
        assert.ok(r.confidence > 0.7);
        const err = r.corners.map(([x, y], i) => Math.hypot(x - scene.corners[i][0], y - scene.corners[i][1]));
        assert.ok(Math.max(...err) < 0.01);
    });

    test('带噪点帧仍能识别，空帧返回 null', () => {
        const scene = make_synthetic_scene({ noise: 18 });
        const r = detect_corners_with_variant(
            { width: scene.width, height: scene.height, data: scene.frame },
            scene.templates,
            { variant: 'TEST', points: scene.points, scales: [1.0] }
        );
        assert.ok(r);
        const err = r.corners.map(([x, y], i) => Math.hypot(x - scene.corners[i][0], y - scene.corners[i][1]));
        assert.ok(Math.max(...err) < 0.015);

        const blank = detect_corners_with_variant(
            { width: 320, height: 240, data: new Uint8Array(320 * 240).fill(10) },
            scene.templates,
            { variant: 'TEST', points: scene.points, minScore: 0.4 }
        );
        assert.equal(blank, null);
    });

    test('全变体入口按置信度选择并在达标后早退', () => {
        const scene = make_synthetic_scene();
        const r = detect_trapezoid_corners(
            { width: scene.width, height: scene.height, data: scene.frame },
            { 'SC07E/res': scene.templates },
            { points: scene.points, scales: [1.0] }
        );
        assert.ok(r);
        assert.equal(r.variant, 'SC07E/res');
        assert.ok(r.confidence > 0.7);
    });

    test('RGBA 输入与灰度输入等价', () => {
        const scene = make_synthetic_scene();
        const rgba = new Uint8ClampedArray(scene.width * scene.height * 4);
        for (let i = 0; i < scene.frame.length; i++) {
            rgba[i * 4] = rgba[i * 4 + 1] = rgba[i * 4 + 2] = scene.frame[i];
            rgba[i * 4 + 3] = 255;
        }
        const r = detect_corners_with_variant(
            { width: scene.width, height: scene.height, data: rgba },
            scene.templates,
            { variant: 'TEST', points: scene.points, scales: [1.0] }
        );
        assert.ok(r);
        assert.ok(r.confidence > 0.7);
    });
});
