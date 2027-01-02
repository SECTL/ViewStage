import { test, describe, beforeEach, afterEach } from 'node:test';
import assert from 'node:assert/strict';
import { installBrowserEnv, installRafQueue } from '../helpers/env.js';
import { CameraManager } from '../../src/modules/camera/camera.js';
import { compute_zero_copy_trapezoid, css_matrix3d_string, homography_to_css_matrix3d } from '../../src/modules/camera/trapezoid-compositor.js';
import { rectified_output_size, invert_homography, corners_to_pixels } from '../../src/modules/camera/trapezoid-math.js';
import { effective_trapezoid_homography } from '../../src/modules/camera/trapezoid-config.js';
import { homography_to_gl_mat3 } from '../../src/modules/camera/trapezoid-renderer.js';

installBrowserEnv();

const CORNERS = [[0.08, 0.1], [0.94, 0.12], [0.9, 0.92], [0.12, 0.88]];
const ASPECT = 287 / 200;
const PROFILES = { 'cam-1': { enabled: true, corners: CORNERS, aspect: ASPECT } };
const DRAW_CONFIG = { screenW: 1000, screenH: 600, canvasW: 1000, canvasH: 600 };

function makeRenderer() {
    return {
        resizes: [],
        homographies: [],
        paddingAlphas: [],
        renderCalls: 0,
        captures: 0,
        releases: 0,
        isAvailable: () => true,
        resize(w, h) { this.resizes.push([w, h]); this.canvas.width = w; this.canvas.height = h; },
        setHomography(H, aspect) { this.homographies.push([H, aspect]); },
        setPaddingAlpha(a) { this.paddingAlphas.push(a); },
        render() { this.renderCalls++; return true; },
        capture() { this.captures++; return true; },
        releaseTexture() { this.releases++; },
        destroy() {},
    };
}

function makeEnv() {
    installRafQueue();
    const video = {
        style: {}, videoWidth: 1920, videoHeight: 1080, currentTime: 1,
        requestVideoFrameCallback: null, play() {}, addEventListener() {},
    };
    const canvas = { style: { display: 'none' }, width: 0, height: 0 };
    const classes = new Set();
    const view = {
        style: {},
        classList: { add: (v) => classes.add(v), remove: (v) => classes.delete(v), contains: (v) => classes.has(v) },
    };
    const state = {
        isCameraOpen: true, isCameraReady: true, cameraAvailable: true,
        cameraStream: { getVideoTracks: () => [{ getSettings: () => ({ deviceId: 'cam-1' }) }] },
        defaultCameraId: 'cam-1', cameraRotation: 0, isMirrored: false,
        camera_brightness: 10, camera_contrast: 1.4, camera_grayscale: 0,
        currentImageIndex: -1, imageList: [],
        trapezoidProfiles: PROFILES, trapezoidWebGL: false,
    };
    const manager = new CameraManager({
        state,
        dom: { cameraVideo: video, trapezoidView: view, trapezoidCanvas: canvas, btnLight: null },
        DRAW_CONFIG,
        ThemeManager: {},
        saveCurrentSourceData() {},
        updateSettingsControlsState() {},
        updatePhotoButtonState() {},
        showErrorDialog() {},
        saveImageToList() {},
    });
    const renderer = makeRenderer();
    renderer.canvas = canvas;
    manager._trapezoidRenderer = renderer;
    return { manager, state, dom: { cameraVideo: video, trapezoidView: view, trapezoidCanvas: canvas }, video, canvas, view, renderer };
}

describe('WebGL 与 CSS 梯形校正效果一致性', () => {
    let savedDocument, savedImage, savedRaf, savedCancelRaf, savedCancelVfc, savedTauri;

    beforeEach(() => {
        savedDocument = globalThis.document;
        savedImage = globalThis.Image;
        savedRaf = globalThis.requestAnimationFrame;
        savedCancelRaf = globalThis.cancelAnimationFrame;
        savedCancelVfc = globalThis.cancelVideoFrameCallback;
        savedTauri = globalThis.__TAURI__;
        globalThis.__TAURI__ = undefined;
        globalThis.Image = class { set src(_v) {} };
        globalThis.document = {
            getElementById: () => null,
            createElement: () => ({
                style: {}, width: 0, height: 0,
                getContext: () => ({ save() {}, restore() {}, translate() {}, rotate() {}, scale() {}, drawImage() {} }),
                toDataURL: () => 'data:image/png;base64,AA==',
            }),
        };
    });

    afterEach(() => {
        globalThis.document = savedDocument;
        globalThis.Image = savedImage;
        globalThis.requestAnimationFrame = savedRaf;
        globalThis.cancelAnimationFrame = savedCancelRaf;
        if (savedCancelVfc === undefined) delete globalThis.cancelVideoFrameCallback;
        else globalThis.cancelVideoFrameCallback = savedCancelVfc;
        globalThis.__TAURI__ = savedTauri;
    });

    test('切换 WebGL 开关后显示框、旋转变换、padding 灰与滤镜完全一致', () => {
        const env = makeEnv();
        env.state.cameraRotation = 90;
        env.state.isMirrored = true;

        assert.equal(env.manager.applyTrapezoid(), true);
        const css = {
            view: { ...env.view.style },
            videoFilter: env.video.style.filter,
            canvasFilter: env.canvas.style.filter,
            out: { ...env.manager._trapezoidOutputSize },
        };
        assert.equal(env.manager._trapezoidMode, 'compositor');
        assert.equal(env.canvas.style.display, 'none');

        env.state.trapezoidWebGL = true;
        assert.equal(env.manager.applyTrapezoid(), true);
        assert.equal(env.manager._trapezoidMode, 'webgl');
        assert.deepEqual(env.view.style, css.view, '外层容器显示框、居中位置、旋转镜像与 padding 灰完全一致');
        assert.equal(env.view.style.backgroundColor, 'rgb(51,51,51)');
        assert.equal(env.view.style.transform, 'rotate(90deg) scaleX(-1)');
        assert.equal(env.view.style.transformOrigin, 'center center');
        assert.equal(env.canvas.style.width, env.view.style.width, 'WebGL 画布与 CSS 显示框同宽');
        assert.equal(env.canvas.style.height, env.view.style.height, 'WebGL 画布与 CSS 显示框同高');
        assert.equal(env.canvas.style.filter, css.videoFilter, '滤镜一致');
        assert.equal(env.canvas.style.filter, env.video.style.filter);
        assert.deepEqual(env.manager._trapezoidOutputSize, css.out, '拍照输出尺寸一致');
        assert.equal(env.renderer.paddingAlphas.at(-1), 0, 'WebGL 预览超界透明，灰边由容器承载不被滤镜改写');
        assert.equal(env.renderer.homographies[0][1], ASPECT, 'WebGL 单应性按 aspect 缩放');
    });

    test('两条路径在同一输出像素采样的源坐标严格一致', () => {
        const env = makeEnv();
        assert.equal(env.manager.applyTrapezoid(), true);
        const box = env.manager._trapezoid_display_box(env.manager._trapezoidOutputSize);
        const videoW = env.video.videoWidth, videoH = env.video.videoHeight;
        const drawW = env.manager._video_box().drawW, drawH = env.manager._video_box().drawH;
        const plan = compute_zero_copy_trapezoid({
            corners: CORNERS, aspect: ASPECT, sourceW: videoW, sourceH: videoH,
            drawW, drawH, displaySize: box,
        });
        const invCss = homography_to_css_matrix3d(invert_homography(plan.forward));
        const H = effective_trapezoid_homography(PROFILES, 'cam-1');
        const glMat = homography_to_gl_mat3(H, ASPECT);
        const out = rectified_output_size(CORNERS, videoW, videoH, ASPECT);
        assert.equal(plan.outputSize.width, out.width);
        assert.equal(plan.outputSize.height, out.height);

        for (const [x, y] of [[0, 0], [box.width, 0], [box.width, box.height], [0, box.height], [box.width * 0.41, box.height * 0.77]]) {
            const wCss = invCss[3] * x + invCss[7] * y + invCss[15];
            const cssSrc = [
                (invCss[0] * x + invCss[4] * y + invCss[12]) / wCss / drawW,
                (invCss[1] * x + invCss[5] * y + invCss[13]) / wCss / drawH,
            ];
            const u = x / box.width, v = y / box.height;
            const wx = glMat[2] * u + glMat[5] * v + glMat[8];
            const glSrc = [
                (glMat[0] * u + glMat[3] * v + glMat[6]) / wx,
                (glMat[1] * u + glMat[4] * v + glMat[7]) / wx,
            ];
            assert.ok(Math.hypot(cssSrc[0] - glSrc[0], cssSrc[1] - glSrc[1]) < 1e-6, `(${x},${y})`);
        }
        // 视频四角在 CSS matrix3d 下正好落到显示框四角
        corners_to_pixels(CORNERS, drawW, drawH).forEach((p, i) => {
            const w = plan.matrix3d[3] * p[0] + plan.matrix3d[7] * p[1] + plan.matrix3d[15];
            const x = (plan.matrix3d[0] * p[0] + plan.matrix3d[4] * p[1] + plan.matrix3d[12]) / w;
            const y = (plan.matrix3d[1] * p[0] + plan.matrix3d[5] * p[1] + plan.matrix3d[13]) / w;
            const expected = [[0, 0], [box.width, 0], [box.width, box.height], [0, box.height]][i];
            assert.ok(Math.hypot(x - expected[0], y - expected[1]) < 1e-6);
        });
        assert.match(css_matrix3d_string(plan.matrix3d), /^matrix3d\(/);
    });

    test('拍照时两条路径都输出相同分辨率的校正画面', async () => {
        const env = makeEnv();
        assert.equal(env.manager.applyTrapezoid(), true);
        const outCss = { ...env.manager._trapezoidOutputSize };
        await env.manager.saveImage();
        assert.equal(env.renderer.resizes[0][0], outCss.width);
        assert.equal(env.renderer.resizes[0][1], outCss.height);
        assert.equal(env.renderer.captures, 1);

        const env2 = makeEnv();
        env2.state.trapezoidWebGL = true;
        assert.equal(env2.manager.applyTrapezoid(), true);
        assert.deepEqual(env2.manager._trapezoidOutputSize, outCss);
        await env2.manager.saveImage();
        assert.ok(env2.renderer.resizes.some(([w, h]) => w === outCss.width && h === outCss.height), '拍照临时切到输出分辨率');
        assert.deepEqual(env2.renderer.resizes.at(-1), [env2.manager._trapezoidPreviewSize.width, env2.manager._trapezoidPreviewSize.height], '随后恢复预览尺寸');
        assert.equal(env2.renderer.captures, 1);
    });
});
