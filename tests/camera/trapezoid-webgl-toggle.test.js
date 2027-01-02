import { test, describe, beforeEach, afterEach } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, readdirSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';
import { installBrowserEnv, installRafQueue } from '../helpers/env.js';
import { CameraManager } from '../../src/modules/camera/camera.js';

installBrowserEnv();

const here = dirname(fileURLToPath(import.meta.url));
const repoRoot = join(here, '..', '..');
const read = (rel) => readFileSync(join(repoRoot, rel), 'utf8');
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

function makeEnv({ webgl = false, available = true } = {}) {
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
    const cancelCalls = [];
    video.requestVideoFrameCallback = (cb) => { vfcCb = cb; return 1; };
    globalThis.cancelVideoFrameCallback = (id) => cancelCalls.push(id);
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
        trapezoidWebGL: webgl,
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
    if (!available) renderer.isAvailable = () => false;
    return { manager, state, dom, video, canvas, view, renderer, raf, cancelCalls, triggerVfc: () => vfcCb?.() };
}

describe('梯形校正 WebGL 开关（渲染设置）', () => {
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

    test('开关位于渲染页，使用标准 toggle-switch 与 i18n 键', () => {
        const html = read('src/settings.html');
        const renderStart = html.indexOf('id="pageRender"');
        const renderEnd = html.indexOf('id="pageRender"', renderStart + 1);
        const renderPage = html.slice(renderStart, renderEnd > 0 ? renderEnd : html.indexOf('id="pageSettings"', renderStart));
        const item = renderPage.indexOf('id="trapezoidWebGLItem"');
        assert.ok(item > renderPage.indexOf('id="webgpuAnnotationItem"'), '位于 WebGPU 批注开关之后');
        const toggle = renderPage.indexOf('id="trapezoidWebGLToggle"', item);
        assert.ok(toggle > item);
        assert.ok(renderPage.slice(item, toggle + 60).includes('class="toggle-switch"'));
        assert.ok(renderPage.includes('data-i18n="settings.trapezoidWebGL"'));
        assert.ok(renderPage.includes('data-i18n="settings.trapezoidWebGLHint"'));
    });

    test('9 个语言文件均含真实译文', () => {
        const locales = readdirSync(join(repoRoot, 'src/locales')).filter(f => f.endsWith('.json'));
        assert.equal(locales.length, 9);
        for (const file of locales) {
            const json = JSON.parse(read(`src/locales/${file}`));
            assert.ok(json.settings.trapezoidWebGL && json.settings.trapezoidWebGL !== 'settings.trapezoidWebGL', file);
            assert.ok(json.settings.trapezoidWebGLHint && json.settings.trapezoidWebGLHint !== 'settings.trapezoidWebGLHint', file);
        }
    });

    test('settings.js 回显开关状态并在 change 时即时保存', () => {
        const settingsJs = read('src/settings.js');
        assert.match(settingsJs, /trapezoidWebGLToggle\.checked\s*=\s*settings\.trapezoidWebGL\s*===\s*true/);
        assert.match(settingsJs, /trapezoidWebGLToggle\.addEventListener\('change'/);
        assert.match(settingsJs, /settings_save_all_local\(\{\s*trapezoidWebGL:\s*trapezoidWebGLToggle\.checked\s*\}\)/);
    });

    test('main.js / init.js 默认关闭并通过 settings-changed 即时切换', () => {
        const mainJs = read('src/main.js');
        const initJs = read('src/init.js');
        assert.match(mainJs, /trapezoidWebGL:\s*false/);
        assert.match(initJs, /state\.trapezoidWebGL\s*=\s*settings\.trapezoidWebGL\s*===\s*true/);
        assert.match(mainJs, /if \(settings\.trapezoidWebGL !== undefined\)[\s\S]{0,160}cameraManager\.applyTrapezoid\(\)/);
    });

    test('Rust 默认配置关闭且清洗规则只接受布尔值', () => {
        const lib = read('src-tauri/src/lib.rs');
        assert.match(lib, /"trapezoidWebGL":\s*false/);
        assert.match(lib, /"trapezoidWebGL"\s*=>\s*value\.as_bool\(\)\.is_some\(\)/);
    });

    test('默认关闭走零拷贝；开启走 WebGL 并驱动帧同步循环', () => {
        const env = makeEnv({ webgl: false });
        assert.equal(env.manager.applyTrapezoid(), true);
        assert.equal(env.manager._trapezoidMode, 'compositor');
        assert.equal(env.renderer.renderCalls, 0);
        assert.match(env.video.style.transform, /^matrix3d\(/);

        env.state.trapezoidWebGL = true;
        assert.equal(env.manager.applyTrapezoid(), true);
        assert.equal(env.manager._trapezoidMode, 'webgl');
        assert.equal(env.canvas.style.display, 'block');
        assert.equal(env.video.style.visibility, 'hidden');
        assert.equal(env.video.style.transform, '');
        assert.equal(env.renderer.renderCalls, 1);
        assert.equal(env.canvas.style.filter, env.video.style.filter);

        env.triggerVfc();
        assert.equal(env.renderer.renderCalls, 2, 'WebGL 模式由 rVFC 驱动渲染');
    });

    test('WebGL 切回零拷贝时停止循环并释放纹理', () => {
        const env = makeEnv({ webgl: true });
        assert.equal(env.manager.applyTrapezoid(), true);
        assert.equal(env.cancelCalls.length, 0);
        env.state.trapezoidWebGL = false;
        assert.equal(env.manager.applyTrapezoid(), true);
        assert.equal(env.manager._trapezoidMode, 'compositor');
        assert.equal(env.cancelCalls.length, 1, '取消 rVFC 注册');
        assert.equal(env.renderer.releases, 1, '释放 WebGL 纹理');
        assert.equal(env.canvas.style.display, 'none');
        assert.equal(env.video.style.visibility, '');
        assert.match(env.video.style.transform, /^matrix3d\(/);
        env.triggerVfc();
        assert.equal(env.renderer.renderCalls, 1, '残留回调不再渲染');
    });

    test('WebGL 模式拍照临时切输出分辨率后恢复预览尺寸，不释放预览纹理', async () => {
        const env = makeEnv({ webgl: true });
        env.manager.applyTrapezoid();
        const out = env.manager._trapezoidOutputSize;
        const preview = env.manager._trapezoidPreviewSize;
        env.renderer.resizes.length = 0;
        await env.manager.saveImage();
        assert.deepEqual(env.renderer.resizes, [
            [out.width, out.height],
            [preview.width, preview.height],
        ]);
        assert.equal(env.renderer.captures, 1);
        assert.equal(env.renderer.releases, 0, 'WebGL 预览纹理需继续保留');
        assert.equal(env.manager._trapezoidMode, 'webgl');
    });

    test('WebGL 不可用时自动回退零拷贝合成', () => {
        const env = makeEnv({ webgl: true, available: false });
        assert.equal(env.manager.applyTrapezoid(), true);
        assert.equal(env.manager._trapezoidMode, 'compositor');
        assert.equal(env.canvas.style.display, 'none');
        assert.match(env.video.style.transform, /^matrix3d\(/);
    });
});
