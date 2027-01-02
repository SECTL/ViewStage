import { test, describe, beforeEach, afterEach } from 'node:test';
import assert from 'node:assert/strict';
import { installBrowserEnv, installNavigator } from '../helpers/env.js';
import { CameraManager } from '../../src/modules/camera/camera.js';

installBrowserEnv();

const CAPS_4K = { width: { min: 320, max: 3840 }, height: { min: 240, max: 2160 } };
const SUPPORTED_HIGH = [
    { w: 1920, h: 1080 },
    { w: 1280, h: 720 },
    { w: 800, h: 600 },
    { w: 640, h: 480 },
];

function makeTrack({ caps = CAPS_4K, initial = { w: 1280, h: 720 }, supported = SUPPORTED_HIGH, label = 'Seewo Camera' } = {}) {
    let current = { ...initial };
    let stopped = false;
    const calls = [];
    return {
        isStopped: () => stopped,
        label,
        calls,
        getCapabilities: () => caps,
        getSettings: () => ({ ...current, deviceId: 'cam-1', facingMode: 'user' }),
        async applyConstraints(c) {
            const mode = c.width?.exact != null ? 'exact' : 'ideal';
            const w = c.width?.exact ?? c.width?.ideal;
            const h = c.height?.exact ?? c.height?.ideal;
            calls.push({ mode, w, h });
            if (mode === 'exact') {
                const hit = supported.find(r => r.w === w && r.h === h);
                if (!hit) {
                    const e = new Error('Overconstrained');
                    e.name = 'OverconstrainedError';
                    throw e;
                }
                current = { width: hit.w, height: hit.h };
            }
        },
        stop() { stopped = true; },
    };
}

function makeVideo() {
    const listeners = new Map();
    return {
        style: {},
        videoWidth: 0,
        videoHeight: 0,
        play() {},
        addEventListener(type, fn) { listeners.set(type, fn); },
        dispatch(type) { listeners.get(type)?.(); },
        hasListener(type) { return listeners.has(type); },
    };
}

function makeEnv({ devices, devicesAfterPermission = devices, mediaResults, stateOverrides = {} }) {
    const getUserMediaCalls = [];
    let permissionRequested = false;
    const mediaDevices = {
        async enumerateDevices() {
            return permissionRequested ? devicesAfterPermission : devices;
        },
        async getUserMedia(constraints) {
            getUserMediaCalls.push(constraints);
            permissionRequested = true;
            const result = mediaResults[getUserMediaCalls.length - 1] || mediaResults[mediaResults.length - 1];
            if (result.error) throw result.error;
            const track = result.track || makeTrack(result);
            return {
                getVideoTracks: () => [track],
                getTracks: () => [track],
            };
        },
    };
    const nav = installNavigator({ mediaDevices });
    const video = makeVideo();
    const state = {
        isCameraOpen: false,
        isCameraReady: false,
        cameraAvailable: false,
        cameraStream: null,
        defaultCameraId: null,
        cameraWidth: 1280,
        cameraHeight: 720,
        cameraResolutionAuto: true,
        cameraRotation: 0,
        isMirrored: false,
        useFrontCamera: false,
        currentImageIndex: -1,
        ...stateOverrides,
    };
    const saved = [];
    const dom = { cameraVideo: video, trapezoidView: { style: {}, classList: { add() {}, remove() {} } }, btnLight: null };
    const manager = new CameraManager({
        state,
        dom,
        DRAW_CONFIG: { screenW: 1000, screenH: 800, canvasW: 4000, canvasH: 3000 },
        ThemeManager: {},
        saveCurrentSourceData() {},
        updateSettingsControlsState() {},
        updateSource: async () => {},
        updatePhotoButtonState() {},
        deleteSidebarSelection() {},
        saveCameraResolution: async (w, h) => { saved.push([w, h]); },
    });
    return { manager, state, dom, video, saved, getUserMediaCalls, nav };
}

const LABELLED_DEVICES = [{ kind: 'videoinput', deviceId: 'cam-1', label: 'Seewo Visualizer' }];

describe('CameraManager 分辨率识别', () => {
    let nav;
    let savedDocument;
    beforeEach(() => {
        savedDocument = globalThis.document;
        globalThis.document = {
            getElementById: () => null,
            createElement: () => ({ style: {}, appendChild() {} }),
        };
    });
    afterEach(() => {
        globalThis.document = savedDocument;
        nav?.restore(); nav = null;
    });

    test('默认 1280x720 时自动升级到设备真正支持的最高档并写回配置', async () => {
        const env = makeEnv({ devices: LABELLED_DEVICES, mediaResults: [{}] });
        nav = env.nav;
        await env.manager.open();
        assert.equal(env.state.cameraWidth, 1920);
        assert.equal(env.state.cameraHeight, 1080);
        assert.equal(env.state.cameraActualWidth, 1920);
        assert.equal(env.state.cameraActualHeight, 1080);
        assert.deepEqual(env.saved, [[1920, 1080]], '实际生效分辨率写回 config');
        assert.equal(env.getUserMediaCalls.length, 1);
        assert.ok(!('width' in env.getUserMediaCalls[0].video), '打开流不带分辨率约束，避免无效组合直接降级');
        assert.equal(env.state.isCameraOpen, true);
    });

    test('用户显式选档（cameraResolutionAuto=false）时精确命中目标且不写回', async () => {
        const env = makeEnv({
            devices: LABELLED_DEVICES,
            mediaResults: [{}],
            stateOverrides: { cameraResolutionAuto: false, cameraWidth: 1280, cameraHeight: 720 },
        });
        nav = env.nav;
        await env.manager.open();
        assert.equal(env.state.cameraWidth, 1280);
        assert.equal(env.state.cameraHeight, 720);
        assert.equal(env.state.cameraActualWidth, 1280);
        assert.deepEqual(env.saved, []);
    });

    test('首次权限枚举复用临时流，不二次打开摄像头', async () => {
        const env = makeEnv({
            devices: [{ kind: 'videoinput', deviceId: 'cam-1', label: '' }],
            devicesAfterPermission: LABELLED_DEVICES,
            mediaResults: [{ track: makeTrack({ initial: { w: 640, h: 480 } }) }],
        });
        nav = env.nav;
        await env.manager.open();
        assert.equal(env.getUserMediaCalls.length, 1, '权限流直接复用为预览流');
        assert.equal(env.state.cameraWidth, 1920);
        assert.equal(env.state.cameraHeight, 1080);
        assert.equal(env.state.defaultCameraId, 'cam-1');
    });

    test('指定设备失效回退默认设备时仍协商最高分辨率，不落到 640x480', async () => {
        const err = new Error('device gone');
        err.name = 'OverconstrainedError';
        const env = makeEnv({
            devices: LABELLED_DEVICES,
            mediaResults: [
                { error: err },
                { track: makeTrack({ initial: { w: 640, h: 480 } }) },
            ],
            stateOverrides: { defaultCameraId: 'cam-gone' },
        });
        nav = env.nav;
        await env.manager.open();
        assert.equal(env.getUserMediaCalls.length, 2);
        assert.deepEqual(env.getUserMediaCalls[1], { video: true, audio: false });
        assert.equal(env.state.cameraWidth, 1920);
        assert.equal(env.state.cameraHeight, 1080);
    });

    test('已有同一设备流时直接复用，不重复 getUserMedia', async () => {
        const track = makeTrack({ initial: { w: 1920, h: 1080 } });
        const stream = { getVideoTracks: () => [track], getTracks: () => [track] };
        const env = makeEnv({
            devices: LABELLED_DEVICES,
            mediaResults: [],
            stateOverrides: { cameraStream: stream, defaultCameraId: 'cam-1' },
        });
        nav = env.nav;
        await env.manager.open();
        assert.equal(env.getUserMediaCalls.length, 0, '同一摄像头直接复用已有流');
        assert.equal(env.state.cameraStream, stream);
        assert.equal(track.isStopped(), false);
        assert.equal(env.state.isCameraOpen, true);
    });

    test('切换前后摄像头时目标仍是同一设备则复用流，不 stop 也不重新获取', async () => {
        const env = makeEnv({
            devices: LABELLED_DEVICES,
            mediaResults: [{}],
            stateOverrides: { defaultCameraId: 'cam-1' },
        });
        nav = env.nav;
        await env.manager.open();
        const calls = env.getUserMediaCalls.length;
        const track = env.state.cameraStream.getVideoTracks()[0];
        await env.manager.switchCamera();
        assert.equal(env.state.useFrontCamera, true);
        assert.equal(env.getUserMediaCalls.length, calls, '未重复获取同一摄像头');
        assert.equal(track.isStopped(), false, '未停止正在使用的流');
        assert.equal(env.state.cameraStream.getVideoTracks()[0], track);
    });

    test('视频内在分辨率变化时重排显示尺寸', async () => {
        const env = makeEnv({ devices: LABELLED_DEVICES, mediaResults: [{}] });
        nav = env.nav;
        await env.manager.open();
        assert.equal(env.video.hasListener('resize'), true);
        env.video.videoWidth = 1920;
        env.video.videoHeight = 1080;
        env.video.onloadedmetadata();
        assert.equal(env.dom.trapezoidView.style.width, '1000px');
        assert.equal(env.dom.trapezoidView.style.height, '562.5px');
        env.video.videoWidth = 640;
        env.video.videoHeight = 480;
        env.video.dispatch('resize');
        assert.equal(env.dom.trapezoidView.style.width, '1000px');
        assert.equal(env.dom.trapezoidView.style.height, '750px');
    });
});
