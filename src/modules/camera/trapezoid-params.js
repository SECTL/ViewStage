/**
 * 梯形校正参数真相源（展台文档摄像头）
 *
 * 与展台摄像头配套软件的标定配置保持一致：
 *  - HID 命令字节（补光灯开关 / 标定态进入与结束）
 *  - 分辨率表 / USB VID-PID / 帧率 / 压缩上限
 *  - 按机型区分的标定填充参数
 *  - 需校正机型判定、标定流程与超时
 *  - 丝印角模板关键点与资源清单（assets/trapezoid/<机型>/）
 */

// === caliconfig.ini [show]：A4 展示区，边缘预留 5mm ===
export const A4_WIDTH_MM = 297;
export const A4_HEIGHT_MM = 210;
export const A4_BORDER_MM = 5;
/** 展示区 = (297 - 2*5) × (210 - 2*5) = 287 × 200 mm */
export const A4_DISPLAY_ASPECT = (A4_WIDTH_MM - 2 * A4_BORDER_MM)
    / (A4_HEIGHT_MM - 2 * A4_BORDER_MM);

// === caliconfig.ini [padding]：空白区填充色 RGB(51,51,51) ===
export const PADDING_RGB = [51, 51, 51];

// === caliconfig.ini [padding] / [printing]：按机型区分 ===
export const CALIBRATION_CONFIG = {
    SC07E: { paddingBoarder: 880, paddingArea: 'right', resPath: './res/' },
    SC07F: { paddingBoarder: 80, paddingArea: 'left', resPath: './res_2400_2100/' },
    SC13: { paddingBoarder: 880, paddingArea: 'right', resPath: './res/' },
};

// === resconfig.ini：丝印角模板与关键点（自动检测用，ViewStage 已纯软件复刻，无需私有 dll） ===
export const CORNER_TEMPLATES = {
    'SC07E/res': {
        leftUp: ['left_up.jpg', 37, 45],
        leftDown: ['left_down.jpg', 39, 178],
        rightUp: ['right_up.jpg', 94, 46],
        rightDown: ['right_down.jpg', 98, 124],
    },
    'SC07F/res_2400_2100': {
        leftUp: ['left_up.jpg', 25, 21],
        leftDown: ['left_down.jpg', 17, 122],
        rightUp: ['right_up.jpg', 163, 22],
        rightDown: ['right_down.jpg', 156, 176],
    },
    'SC07F/res_3264_2448': {
        leftUp: ['left_up.jpg', 16, 25],
        leftDown: ['left_down.jpg', 13, 140],
        rightUp: ['right_up.jpg', 190, 17],
        rightDown: ['right_down.jpg', 181, 200],
    },
    'SC07F/res_3840_2160': {
        leftUp: ['left_up.jpg', 37, 45],
        leftDown: ['left_down.jpg', 39, 178],
        rightUp: ['right_up.jpg', 94, 46],
        rightDown: ['right_down.jpg', 98, 124],
    },
    'SC13/res': {
        leftUp: ['left_up.jpg', 40, 34],
        leftDown: ['left_down.jpg', 55, 79],
        rightUp: ['right_up.jpg', 88, 39],
        rightDown: ['right_down.jpg', 98, 95],
    },
};

// === 模板资源清单（对应 resconfig.ini 全部 5 套丝印角 JPG）
export const TEMPLATE_ASSETS = {
    'SC07E/res': {
        model: 'SC07E',
        assetDir: 'assets/trapezoid/SC07E/res',
        refResolution: [4224, 3120],
        sizes: { leftUp: [216, 224], leftDown: [212, 220], rightUp: [120, 172], rightDown: [120, 164] },
    },
    'SC07F/res_2400_2100': {
        model: 'SC07F',
        assetDir: 'assets/trapezoid/SC07F/res_2400_2100',
        refResolution: [2400, 2096],
        sizes: { leftUp: [124, 136], leftDown: [110, 147], rightUp: [186, 184], rightDown: [171, 195] },
    },
    'SC07F/res_3264_2448': {
        model: 'SC07F',
        assetDir: 'assets/trapezoid/SC07F/res_3264_2448',
        refResolution: [3264, 2448],
        sizes: { leftUp: [134, 167], leftDown: [124, 169], rightUp: [215, 210], rightDown: [198, 217] },
    },
    'SC07F/res_3840_2160': {
        model: 'SC07F',
        assetDir: 'assets/trapezoid/SC07F/res_3840_2160',
        refResolution: [3840, 2160],
        sizes: { leftUp: [216, 224], leftDown: [212, 220], rightUp: [120, 172], rightDown: [120, 164] },
    },
    'SC13/res': {
        model: 'SC13',
        assetDir: 'assets/trapezoid/SC13/res',
        refResolution: [3264, 2448],
        sizes: { leftUp: [116, 109], leftDown: [143, 116], rightUp: [121, 124], rightDown: [132, 124] },
    },
};

// === HID 命令字节与标定/抓帧超时（补光灯 / 标定态） ===
export const HID_COMMANDS = {
    getLedLight: [0xAA, 0xBB, 0xCC, 0x02],
    setLedLightOn: [0xAA, 0xBB, 0xCC, 0x02, 0x02, 0x02, 0x00, 0x01], // 末位追加亮度，默认 50 (0x32)
    setLedLightOff: [0xAA, 0xBB, 0xCC, 0x02, 0x02, 0x02, 0x00, 0x00, 0x00],
    calibrateCenterFocus: [0xAA, 0xBB, 0xCC, 0x07, 0x00, 0x02, 0x00],
    prepareCalibrateState: [0xAA, 0xBB, 0xCC, 0x08, 0x00, 0x01, 0x00, 0x00],
    checkCalibrateStateResponse: [0xAA, 0xBB, 0xCC, 0x08, 0x01],
    calibrateFinish: [0xAA, 0xBB, 0xCC, 0x08, 0x02],
    calibrateFinishResponse: [0xAA, 0xBB, 0xCC, 0x08, 0x03],
    mainCmdOffset: 2,
    calibrateResponseMainCmd: 8,
    defaultLightLevel: 50,
    calibrateResponseTimeoutMs: 5000,
    firstFrameTimeoutMs: 18000,
    captureTimeoutMs: 10000,
    defaultFrameRate: 20,
};

// === 分辨率表、压缩上限与缩放参数 ===
export const CAMERA_RESOLUTIONS = {
    init: [1920, 1080],
    fourK: [3840, 2160],
    list: [
        [4208, 3120],
        [3840, 2160],
        [3264, 2448],
        [2592, 1944],
        [1920, 1080],
    ],
    compressMaxWidth: 4000,
    compressMaxHeight: 2900,
    zoomFactor: 0.14,
    elementMaxScaleRatio: 16.0,
    elementMinScaleRatio: 0.1,
};

// === 按 USB VID/PID 识别机型 ===
export const CAMERA_USB_VID = 0x1FF7;
export const CAMERA_MODELS = {
    SC07E: { vid: 0x1FF7, pids: [3926], needCalibrate: true, captureRectify: [4224, 3120] },
    SC07F: {
        vid: 0x1FF7, pids: [3929, 3939], needCalibrate: true,
        preview: [2400, 2096], trapezoidOutput: [3648, 2448], captureRectify: [4208, 3120],
    },
    SC13: {
        vid: 0x1FF7, pids: [3951, 3969], needCalibrate: true,
        init: [3264, 2448], captureRectify: [4208, 3120],
    },
    SC31: { vid: 0x1FF7, pids: [3941], needCalibrate: false, specific: [3120, 2340] },
};

/** 从 MediaDeviceInfo.deviceId / USB path 中解析 VID/PID（十六进制或十进制） */
export function parse_usb_ids(str) {
    if (!str) return null;
    const m = /vid_([0-9a-f]+)&pid_([0-9a-f]+)/i.exec(String(str));
    if (!m) return null;
    return { vid: parseInt(m[1], 16), pid: parseInt(m[2], 16) };
}

/** 命中需梯形校正的机型 */
export function needs_trapezoid_calibration(ids) {
    if (!ids || ids.vid !== CAMERA_USB_VID) return false;
    for (const model of Object.values(CAMERA_MODELS)) {
        if (model.needCalibrate && model.pids.includes(ids.pid)) return true;
    }
    return false;
}

/** 命中机型名（SC07E / SC07F / SC13 / SC31） */
export function match_camera_model(ids) {
    if (!ids || ids.vid !== CAMERA_USB_VID) return null;
    for (const [name, model] of Object.entries(CAMERA_MODELS)) {
        if (model.pids.includes(ids.pid)) return name;
    }
    return null;
}

/**
 * 支持自动校正的设备清单（设置页表格展示用）。
 * 判定：needCalibrate 且有丝印角模板（如 SC31 不需校正、无模板，不入列）。
 * 按模板声明顺序返回：机型名、全部 PID、各模板参考分辨率（宽×高）。
 */
export function list_trapezoid_supported_devices() {
    const out = [];
    const byName = new Map();
    for (const asset of Object.values(TEMPLATE_ASSETS)) {
        const model = CAMERA_MODELS[asset.model];
        if (!model || !model.needCalibrate) continue;
        let entry = byName.get(asset.model);
        if (!entry) {
            entry = { name: asset.model, pids: [], resolutions: [] };
            byName.set(asset.model, entry);
            out.push(entry);
        }
        for (const pid of model.pids) {
            if (!entry.pids.includes(pid)) entry.pids.push(pid);
        }
        const [w, h] = asset.refResolution;
        const res = `${w}×${h}`;
        if (!entry.resolutions.includes(res)) entry.resolutions.push(res);
    }
    return out;
}