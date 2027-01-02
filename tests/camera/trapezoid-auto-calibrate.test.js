import { test, describe } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { CORNER_TEMPLATES, TEMPLATE_ASSETS } from '../../src/modules/camera/trapezoid-params.js';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
const read = (rel) => fs.readFileSync(path.join(ROOT, rel), 'utf-8');

/** 解析 JPEG SOF 段获取宽高，不依赖外部图像库 */
function jpeg_size(buf) {
    let i = 2;
    while (i < buf.length - 9) {
        if (buf[i] !== 0xFF) { i++; continue; }
        const marker = buf[i + 1];
        i += 2;
        if (marker === 0xD8 || marker === 0xD9 || (marker >= 0xD0 && marker <= 0xD7)) continue;
        const len = buf.readUInt16BE(i);
        if (marker === 0xC0 || marker === 0xC1 || marker === 0xC2) {
            return [buf.readUInt16BE(i + 5), buf.readUInt16BE(i + 3)];
        }
        i += len;
    }
    return null;
}

describe('自动校正前后端接线与资源', () => {
    test('主窗口向导包含自动识别按钮与状态栏，设置页标定按钮已改为自动校正', () => {
        const html = read('src/index.html');
        assert.match(html, /id="trapezoidAuto"/);
        assert.match(html, /id="trapezoidStatus"/);
        assert.match(html, /data-i18n="trapezoid\.auto"/);

        const init = read('src/init.js');
        assert.match(init, /dom\.trapezoidAuto = document\.getElementById\('trapezoidAuto'\)/);
        assert.match(init, /dom\.trapezoidStatus = document\.getElementById\('trapezoidStatus'\)/);

        const settingsHtml = read('src/settings.html');
        assert.match(settingsHtml, /id="btnTrapezoidCalibrate"[^>]*data-i18n="settings\.trapezoidCalibrate"/);
        const settingsJs = read('src/settings.js');
        assert.match(settingsJs, /emit\('trapezoid-auto-calibrate-request'\)/);
        // 重置校正：按当前摄像头清除 trapezoidProfiles 记录
        assert.match(settingsJs, /getElementById\('btnTrapezoidReset'\)/);
        assert.match(settingsJs, /remove_trapezoid_profile\(profiles, deviceId\)/);
    });

    test('自动识别有进行变动效：状态行转圈 + 舞台扫描线，防止误判界面卡死', () => {
        const calib = read('src/modules/camera/trapezoid-calibration.js');
        assert.match(calib, /dom\.stage\?\.classList\?\.add\('detecting'\)/);
        assert.match(calib, /dom\.stage\?\.classList\?\.remove\('detecting'\)/);
        assert.match(calib, /setStatus\('detecting', 'detecting'\)/);
        const css = read('src/css/main/12-trapezoid.css');
        assert.match(css, /\.trapezoid-status\.status-detecting::before/);
        assert.match(css, /animation: trapezoid-spin/);
        assert.match(css, /\.trapezoid-stage\.detecting::after/);
        assert.match(css, /@keyframes trapezoid-scan/);
        assert.match(css, /prefers-reduced-motion/);
    });

    test('梯形校正在独立设置页，摄像头设置页仅保留入口', () => {
        const html = read('src/settings.html');
        const sourceIdx = html.indexOf('id="pageSource"');
        const trapezoidIdx = html.indexOf('id="pageTrapezoid"');
        const themeIdx = html.indexOf('id="pageTheme"');
        assert.ok(sourceIdx >= 0 && trapezoidIdx > sourceIdx && themeIdx > trapezoidIdx,
            'pageTrapezoid 应独立于 pageSource 与 pageTheme');
        const sourceChunk = html.slice(sourceIdx, trapezoidIdx);
        const trapezoidChunk = html.slice(trapezoidIdx, themeIdx);
        assert.match(sourceChunk, /id="entryTrapezoid"/);
        assert.doesNotMatch(sourceChunk, /id="trapezoidItem"|id="btnTrapezoidCalibrate"/);
        assert.match(trapezoidChunk, /id="btnTrapezoidBack"/);
        assert.match(trapezoidChunk, /id="trapezoidItem"/);
        assert.match(trapezoidChunk, /id="btnTrapezoidCalibrate"/);
        assert.match(trapezoidChunk, /id="btnTrapezoidReset"/);
        // 支持自动校正的设备表格：标题 + 表头 + 行容器，数据由真相源渲染
        assert.match(trapezoidChunk, /data-i18n="settings\.trapezoidSupportedDevices"/);
        assert.match(trapezoidChunk, /class="trapezoid-device-table"/);
        assert.match(trapezoidChunk, /id="trapezoidDeviceRows"/);
        const afterToggleItem = trapezoidChunk.slice(trapezoidChunk.indexOf('id="trapezoidItem"'));
        assert.match(afterToggleItem,
            /<\/div>\s*<div class="setting-item[^"]*"[^>]*>\s*<div class="setting-action-group">\s*<button[^>]*id="btnTrapezoidReset"[^>]*>[\s\S]*?<button[^>]*id="btnTrapezoidCalibrate"/,
            '重置/自动校正按钮应位于独立于开关行的操作按钮组内，自动校正靠右');
        const js = read('src/settings.js');
        assert.match(js, /getElementById\('entryTrapezoid'\)/);
        assert.match(js, /settings_show_page\('pageTrapezoid'\)/);
        assert.match(js, /settings_show_page\('pageSource'\)/);
        // 设备表格接线：进入梯形校正页时从真相源渲染，并按 HID PID 高亮当前设备
        assert.match(js, /settings_refresh_trapezoid_devices/);
        assert.match(js, /list_trapezoid_supported_devices\(\)/);
        assert.match(js, /match_camera_model\(\{ vid: CAMERA_USB_VID, pid: hidPid \}\)/);
    });

    test('主窗口监听自动校正事件、按机型选择模板并走自动校正流程', () => {
        const main = read('src/main.js');
        assert.match(main, /listen\('trapezoid-auto-calibrate-request'/);
        assert.match(main, /trapezoidCalibration\.autoCalibrate\(\)/);
        assert.match(main, /getModel: \(\) => cachedCameraModel/);
        assert.match(main, /get autoBtn\(\) \{ return dom\.trapezoidAuto; \}/);
        assert.match(main, /get statusEl\(\) \{ return dom\.trapezoidStatus; \}/);
        assert.match(main, /match_camera_model/);
    });

    test('9 语言均补齐自动校正文案', () => {
        const localesDir = path.join(ROOT, 'src/locales');
        const files = fs.readdirSync(localesDir).filter(f => f.endsWith('.json'));
        assert.equal(files.length, 9);
        for (const f of files) {
            const d = JSON.parse(fs.readFileSync(path.join(localesDir, f), 'utf-8'));
            for (const key of ['auto', 'autoDetecting', 'autoSuccess', 'autoFailed']) {
                assert.ok(typeof d.trapezoid?.[key] === 'string' && d.trapezoid[key].length > 0, `${f}: trapezoid.${key}`);
            }
            assert.ok(d.settings?.trapezoidCalibrate, `${f}: settings.trapezoidCalibrate`);
            assert.ok(d.settings?.trapezoidReset, `${f}: settings.trapezoidReset`);
        }
    });

    test('5 套 resconfig.ini 的 20 张丝印角模板已在 assets 中且尺寸匹配', () => {
        for (const [variant, corners] of Object.entries(CORNER_TEMPLATES)) {
            const meta = TEMPLATE_ASSETS[variant];
            const dir = path.join(ROOT, 'src', meta.assetDir);
            assert.ok(fs.existsSync(path.join(dir, 'resconfig.ini')), `${variant}/resconfig.ini`);
            for (const slot of ['leftUp', 'leftDown', 'rightUp', 'rightDown']) {
                const filename = corners[slot][0];
                const file = path.join(dir, filename);
                assert.ok(fs.existsSync(file), file);
                assert.deepEqual(jpeg_size(fs.readFileSync(file)), meta.sizes[slot], `${variant}/${filename}`);
            }
        }
    });
});
