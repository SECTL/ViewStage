import test from 'node:test';
import assert from 'node:assert/strict';

import {
    A4_WIDTH_MM,
    A4_HEIGHT_MM,
    A4_BORDER_MM,
    A4_DISPLAY_ASPECT,
    PADDING_RGB,
    CALIBRATION_CONFIG,
    CORNER_TEMPLATES,
    HID_COMMANDS,
    CAMERA_RESOLUTIONS,
    CAMERA_USB_VID,
    CAMERA_MODELS,
    parse_usb_ids,
    needs_trapezoid_calibration,
    match_camera_model,
    list_trapezoid_supported_devices,
} from '../../src/modules/camera/trapezoid-params.js';
import { DEFAULT_TRAPEZOID_ASPECT, rectified_output_size } from '../../src/modules/camera/trapezoid-math.js';
import { TRAPEZOID_PADDING_RGB } from '../../src/modules/camera/trapezoid-renderer.js';

test('caliconfig.ini 的 A4 尺寸与 5mm 边缘预留', () => {
    assert.equal(A4_WIDTH_MM, 297);
    assert.equal(A4_HEIGHT_MM, 210);
    assert.equal(A4_BORDER_MM, 5);
    assert.equal(A4_DISPLAY_ASPECT, 287 / 200);
    assert.equal(DEFAULT_TRAPEZOID_ASPECT, 287 / 200);
});

test('padding 与按机型区分的填充区参数', () => {
    assert.deepEqual(PADDING_RGB, [51, 51, 51]);
    assert.deepEqual(TRAPEZOID_PADDING_RGB, [51, 51, 51]);
    assert.deepEqual(CALIBRATION_CONFIG.SC07E, { paddingBoarder: 880, paddingArea: 'right', resPath: './res/' });
    assert.deepEqual(CALIBRATION_CONFIG.SC07F, { paddingBoarder: 80, paddingArea: 'left', resPath: './res_2400_2100/' });
    assert.deepEqual(CALIBRATION_CONFIG.SC13, { paddingBoarder: 880, paddingArea: 'right', resPath: './res/' });
});

test('resconfig.ini 丝印角模板关键点', () => {
    assert.deepEqual(CORNER_TEMPLATES['SC07E/res'].leftUp, ['left_up.jpg', 37, 45]);
    assert.deepEqual(CORNER_TEMPLATES['SC07F/res_3264_2448'].rightDown, ['right_down.jpg', 181, 200]);
    assert.deepEqual(CORNER_TEMPLATES['SC13/res'].rightUp, ['right_up.jpg', 88, 39]);
    assert.equal(Object.keys(CORNER_TEMPLATES).length, 5);
});

test('HID 命令字节与超时', () => {
    assert.deepEqual(HID_COMMANDS.getLedLight, [0xAA, 0xBB, 0xCC, 0x02]);
    assert.deepEqual([...HID_COMMANDS.setLedLightOn, 50], [0xAA, 0xBB, 0xCC, 0x02, 0x02, 0x02, 0x00, 0x01, 0x32]);
    assert.deepEqual(HID_COMMANDS.setLedLightOff, [0xAA, 0xBB, 0xCC, 0x02, 0x02, 0x02, 0x00, 0x00, 0x00]);
    assert.deepEqual(HID_COMMANDS.prepareCalibrateState, [0xAA, 0xBB, 0xCC, 0x08, 0x00, 0x01, 0x00, 0x00]);
    assert.deepEqual(HID_COMMANDS.calibrateFinish, [0xAA, 0xBB, 0xCC, 0x08, 0x02]);
    assert.equal(HID_COMMANDS.mainCmdOffset, 2);
    assert.equal(HID_COMMANDS.calibrateResponseMainCmd, 8);
    assert.equal(HID_COMMANDS.calibrateResponseTimeoutMs, 5000);
    assert.equal(HID_COMMANDS.defaultLightLevel, 50);
    assert.equal(HID_COMMANDS.defaultFrameRate, 20);
});

test('分辨率表与压缩上限参数', () => {
    assert.deepEqual(CAMERA_RESOLUTIONS.init, [1920, 1080]);
    assert.deepEqual(CAMERA_RESOLUTIONS.fourK, [3840, 2160]);
    assert.equal(CAMERA_RESOLUTIONS.compressMaxWidth, 4000);
    assert.equal(CAMERA_RESOLUTIONS.compressMaxHeight, 2900);
    assert.deepEqual(CAMERA_MODELS.SC07F.preview, [2400, 2096]);
    assert.deepEqual(CAMERA_MODELS.SC07F.trapezoidOutput, [3648, 2448]);
    assert.deepEqual(CAMERA_MODELS.SC07E.captureRectify, [4224, 3120]);
    assert.deepEqual(CAMERA_MODELS.SC13.captureRectify, [4208, 3120]);
});

test('校正输出尺寸默认受 4000×2900 压缩上限约束', () => {
    const corners = [[0, 0], [1, 0], [1, 1], [0, 1]];
    const size = rectified_output_size(corners, 4208, 3120);
    assert.equal(size.width, 4000);
    assert.ok(Math.abs(size.height - 4000 / DEFAULT_TRAPEZOID_ASPECT) <= 1);
    assert.ok(size.height <= CAMERA_RESOLUTIONS.compressMaxHeight);
});

test('支持自动校正的设备清单：机型 / PID / 模板参考分辨率', () => {
    const devices = list_trapezoid_supported_devices();
    assert.deepEqual(devices.map(d => d.name), ['SC07E', 'SC07F', 'SC13']);
    const sc07e = devices.find(d => d.name === 'SC07E');
    assert.deepEqual(sc07e.pids, [3926]);
    assert.deepEqual(sc07e.resolutions, ['4224×3120']);
    const sc07f = devices.find(d => d.name === 'SC07F');
    assert.deepEqual(sc07f.pids, [3929, 3939]);
    assert.deepEqual(sc07f.resolutions, ['2400×2096', '3264×2448', '3840×2160']);
    const sc13 = devices.find(d => d.name === 'SC13');
    assert.deepEqual(sc13.pids, [3951, 3969]);
    assert.deepEqual(sc13.resolutions, ['3264×2448']);
    // SC31 不需校正且无丝印模板，不应出现在清单中
    assert.ok(!devices.some(d => d.name === 'SC31'));
});

test('按 USB VID/PID 判定需校正机型', () => {
    assert.equal(CAMERA_USB_VID, 0x1FF7);
    assert.deepEqual(parse_usb_ids('USB\\VID_1FF7&PID_0F56&MI_00'), { vid: 0x1FF7, pid: 3926 });
    assert.equal(match_camera_model(parse_usb_ids('vid_1ff7&pid_0f56')), 'SC07E');
    assert.equal(needs_trapezoid_calibration(parse_usb_ids('vid_1ff7&pid_0f56')), true);
    assert.equal(needs_trapezoid_calibration(parse_usb_ids('vid_1ff7&pid_0f59')), true);
    assert.equal(needs_trapezoid_calibration(parse_usb_ids('vid_1ff7&pid_0f6f')), true);
    assert.equal(needs_trapezoid_calibration(parse_usb_ids('vid_1ff7&pid_0f65')), false);
    assert.equal(needs_trapezoid_calibration(null), false);
});