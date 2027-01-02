import { test, describe, beforeEach, afterEach } from 'node:test';
import assert from 'node:assert/strict';
import { installBrowserEnv, installRafQueue } from '../helpers/env.js';
import { CameraManager } from '../../src/modules/camera/camera.js';

installBrowserEnv();

const CORNERS = [[0.08, 0.1], [0.94, 0.12], [0.9, 0.92], [0.12, 0.88]];
const PROFILES = { 'cam-1': { enabled: true, corners: CORNERS, aspect: 287 / 200 } };

function makeRenderer() {
    return {
        resizes: [],
        renderCalls: 0,
        captures: 0,
        releases: 0,
        homographies: [],
        paddingAlpha: 1,
        isAvailable: () => true,
        resize(w, h) { this.resizes.push([w, h]); this.canvas.width = w; this.canvas.height = h; },
        setHomography(H, aspect) { this.homographies.push([H, aspect]); },
        setPaddingAlpha(alpha) { this.paddingAlpha = alpha; },
        render() { this.renderCalls++; return true; },
        capture() { this.captures++; return true; },
        releaseTexture() { this.releases++; },
        destroy() {},
    };
}

function makeEnv() {
    const raf = installRafQueue();
    const video = {
        style: {},
        videoWidth: 1920,
        videoHeight: 1080,
        currentTime: 1,
        requestVideoFrameCallback: null,
        play() {},
        addEventListener() {},
    };
    let vfcCb = null;
    video.requestVideoFrameCallback = (cb) => { vfcCb = cb; return 1; };
    globalThis.cancelVideoFrameCallback = () => {};
    const canvas = { style: { display: 'none' }, width: 0, height: 0 };
    const activeClasses = new Set();
    const view = {
        style: {},
        classList: {
            add: (v) => activeClasses.add(v),
            remove: (v) => activeClasses.delete(v),
            contains: (v) => activeClasses.has(v),
        },
    };
    const state = {
        isCameraOpen: true,
        isCameraReady: true,
        cameraAvailable: true,
        cameraStream: { getVideoTracks: () => [{ getSettings: () => ({ deviceId: 'cam-1' }) }] },
        defaultCameraId: 'cam-1',
        cameraRotation: 0,
        isMirrored: false,
        camera_brightness: 10,
        camera_contrast: 1.4,
        camera_grayscale: 0,
        currentImageIndex: -1,
        imageList: [],
        trapezoidProfiles: PROFILES,
    };
    const dom = { cameraVideo: video, trapezoidView: view, trapezoidCanvas: canvas, btnLight: null };
    const manager = new CameraManager({
        state,
        dom,
        DRAW_CONFIG: { screenW: 1000, screenH: 800, canvasW: 4000, canvasH: 3000 },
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
    return { manager, state, dom, video, canvas, view, renderer, raf, triggerVfc: () => vfcCb?.() };
}

describe('梯形校正零拷贝合成路径', () => {
    let savedDocument;
    let savedImage;
    let savedRaf;
    let savedCancelRaf;
    let savedCancelVfc;
    let savedTauri;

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
                style: {},
                width: 0,
                height: 0,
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

    test('启用后零逐帧回调、零纹理上传，视频元素直接承载 matrix3d', () => {
        const env = makeEnv();
        assert.equal(env.manager.applyTrapezoid(), true);
        assert.equal(env.manager._trapezoidMode, 'compositor');
        assert.equal(env.raf.pending, 0, '不启动 RAF 循环');
        assert.equal(env.renderer.renderCalls, 0, '预览零 WebGL 绘制');
        assert.match(env.video.style.transform, /^matrix3d\(/, '视频直接做透视变换');
        assert.equal(env.video.style.transformOrigin, '0 0');
        assert.equal(env.video.style.visibility, '');
        assert.equal(env.view.style.backgroundColor, 'rgb(51,51,51)', '输出区外填充 padding 灰');
        assert.equal(env.view.classList.contains('trapezoid-active'), true);
        assert.ok(parseInt(env.view.style.width, 10) > 0 && parseInt(env.view.style.height, 10) > 0);
        assert.equal(env.canvas.style.display, 'none', 'WebGL 画布预览不参与显示');
        env.triggerVfc();
        assert.equal(env.renderer.renderCalls, 0, '残留 rVFC 回调也不触发上传');
    });

    test('关闭校正恢复原生视频布局并释放拍照纹理', () => {
        const env = makeEnv();
        env.manager.applyTrapezoid();
        env.state.trapezoidProfiles = null;
        assert.equal(env.manager.applyTrapezoid(), false);
        assert.equal(env.manager._trapezoidMode, null);
        assert.equal(env.view.classList.contains('trapezoid-active'), false);
        assert.equal(env.view.style.backgroundColor, '');
        assert.equal(env.video.style.transform, '');
        assert.equal(env.video.style.transformOrigin, 'center center');
        assert.equal(env.renderer.releases, 1);
        assert.equal(env.view.style.width, '1000px', '恢复等比视频绘制框');
    });

    test('重复启用同一配置零重算', () => {
        const env = makeEnv();
        assert.equal(env.manager.applyTrapezoid(), true);
        const key = env.manager._trapezoidActiveKey;
        const transform = env.video.style.transform;
        assert.equal(env.manager.applyTrapezoid(), true);
        assert.equal(env.manager._trapezoidActiveKey, key);
        assert.equal(env.video.style.transform, transform);
    });

    test('旋转、镜像与分辨率变化同步更新合成矩阵与外框变换', () => {
        const env = makeEnv();
        env.manager.applyTrapezoid();
        const firstMatrix = env.video.style.transform;
        const firstKey = env.manager._trapezoidActiveKey;
        env.state.cameraRotation = 90;
        env.state.isMirrored = true;
        env.manager.updateVideoStyle();
        assert.equal(env.view.style.transform, 'rotate(90deg) scaleX(-1)');
        assert.notEqual(env.manager._trapezoidActiveKey, firstKey);
        env.video.videoWidth = 3840;
        env.video.videoHeight = 2160;
        env.manager.applyTrapezoid();
        assert.notEqual(env.video.style.transform, firstMatrix);
        assert.ok(env.manager._trapezoidOutputSize.width > 1575, '高分辨率源保留拍照输出上限');
    });

    test('滤镜直接作用在视频元素，与关闭校正时完全一致', () => {
        const env = makeEnv();
        env.manager.applyTrapezoid();
        const activeFilter = env.video.style.filter;
        env.state.trapezoidProfiles = null;
        env.manager.applyTrapezoid();
        assert.equal(env.video.style.filter, activeFilter);
        assert.match(activeFilter, /brightness\(1\.1\)/);
    });

    test('拍照才按需抓一帧高分辨率 WebGL 图像，抓帧后立即释放纹理', async () => {
        const env = makeEnv();
        env.manager.applyTrapezoid();
        const out = env.manager._trapezoidOutputSize;
        const previewTransform = env.video.style.transform;
        await env.manager.saveImage();
        assert.equal(env.renderer.renderCalls, 1, '仅拍照时上传一帧');
        assert.equal(env.renderer.captures, 1);
        assert.deepEqual(env.renderer.resizes, [[out.width, out.height]]);
        assert.equal(env.renderer.releases, 1, '抓帧后立刻释放纹理显存');
        assert.equal(env.video.style.transform, previewTransform, '预览保持零拷贝合成');
        assert.equal(env.canvas.style.display, 'none');
        assert.equal(env.manager.applyTrapezoid(), true);
        assert.equal(env.renderer.renderCalls, 1, '拍照后重复启用仍不上传纹理');
    });
});
