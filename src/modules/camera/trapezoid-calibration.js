/**
 * 梯形校正向导（主窗口）
 *
 * 标定流程：进入标定态（HID PrepareCalibrateState）→
 * 复用当前摄像头流抓帧 → 自动识别丝印角标（或手动拖动四角）→ 结束标定态（CalibrateFinish）。
 * 不重复 getUserMedia，标定结果交给上层写入配置并即时生效。
 */

import { validate_corners } from './trapezoid-math.js';
import {
    detect_trapezoid_corners,
    load_corner_templates,
    capture_frame_from_element,
} from './trapezoid-auto-detect.js';

export const DEFAULT_CORNERS = [[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]];

function _clamp(v, lo, hi) {
    return Math.min(hi, Math.max(lo, v));
}

/** 屏幕坐标 → 预览画面归一化坐标 */
export function pointer_to_norm(rect, clientX, clientY) {
    if (!rect || !rect.width || !rect.height) return null;
    return [
        _clamp((clientX - rect.left) / rect.width, 0, 1),
        _clamp((clientY - rect.top) / rect.height, 0, 1),
    ];
}

/** 归一化四角 → SVG 覆盖层几何 */
export function corners_to_svg(corners) {
    const c = validate_corners(corners) ? corners : DEFAULT_CORNERS;
    const scaled = c.map(([x, y]) => [x * 1000, y * 1000]);
    return {
        points: scaled.map(([x, y]) => `${x.toFixed(1)},${y.toFixed(1)}`).join(' '),
        handles: scaled.map(([x, y]) => ({ cx: x, cy: y })),
        gridH: (scaled[0][1] + scaled[3][1]) / 2,
        gridV: (scaled[0][0] + scaled[1][0]) / 2,
    };
}

/**
 * @param {Object} deps
 * @param {Object} deps.dom - { overlay, stage, video, guides, polygon, gridH, gridV, handles, applyBtn, cancelBtn, resetBtn, autoBtn, statusEl }
 * @param {Function} deps.getStream - 返回当前摄像头 MediaStream
 * @param {Function} deps.getInitialCorners - 返回已有四角或 null
 * @param {Function} [deps.invoke] - Tauri invoke
 * @param {Function} deps.onApply - async ({ corners }) => void
 * @param {Function} [deps.onClose]
 * @param {Function} [deps.getModel] - 返回当前展台机型（SC07E / SC07F / SC13）
 * @param {Function} [deps.detectCorners] - 注入自动检测函数（默认丝印模板匹配）
 * @param {Function} [deps.loadTemplates] - 注入模板加载函数
 * @param {Function} [deps.captureFrame] - 注入抓帧函数
 * @param {Function} [deps.onStatus] - (key) => void，状态提示回调
 */
export function create_trapezoid_calibration(deps) {
    const {
        dom, getStream, getInitialCorners, invoke, onApply, onClose,
        getModel, detectCorners = detect_trapezoid_corners,
        loadTemplates = load_corner_templates,
        captureFrame = capture_frame_from_element,
        onStatus,
    } = deps;
    let opened = false;
    let activeCorner = -1;
    let calibrateFinished = false;
    let corners = DEFAULT_CORNERS.map(([x, y]) => [x, y]);
    let templatesCache = null;
    let templatesInflight = null;

    const setStatus = (text, kind = '') => {
        if (dom.statusEl) {
            dom.statusEl.textContent = text || '';
            dom.statusEl.className = `trapezoid-status${kind ? ` status-${kind}` : ''}`;
        }
        onStatus?.(text, kind);
    };

    const renderGuides = () => {
        const g = corners_to_svg(corners);
        if (dom.polygon) dom.polygon.setAttribute('points', g.points);
        if (dom.gridH) {
            dom.gridH.setAttribute('y1', String(g.gridH));
            dom.gridH.setAttribute('y2', String(g.gridH));
        }
        if (dom.gridV) {
            dom.gridV.setAttribute('x1', String(g.gridV));
            dom.gridV.setAttribute('x2', String(g.gridV));
        }
        if (Array.isArray(dom.handles)) {
            dom.handles.forEach((el, i) => {
                if (!el || !g.handles[i]) return;
                el.setAttribute('cx', String(g.handles[i].cx));
                el.setAttribute('cy', String(g.handles[i].cy));
            });
        }
    };

    const onPointerDown = (e) => {
        const handle = e.target?.closest?.('.trapezoid-handle');
        if (!handle) return;
        const idx = Number(handle.dataset.corner);
        if (!Number.isInteger(idx) || idx < 0 || idx > 3) return;
        activeCorner = idx;
        handle.classList.add('dragging');
        try { dom.guides?.setPointerCapture?.(e.pointerId); } catch (_) {}
        e.preventDefault();
    };

    const onPointerMove = (e) => {
        if (activeCorner < 0) return;
        const rect = dom.guides?.getBoundingClientRect?.();
        const p = pointer_to_norm(rect, e.clientX, e.clientY);
        if (p) {
            corners[activeCorner] = p;
            renderGuides();
        }
        e.preventDefault();
    };

    const onPointerUp = () => {
        if (activeCorner >= 0) {
            dom.handles?.[activeCorner]?.classList?.remove('dragging');
            activeCorner = -1;
        }
    };

    const finishCalibrateState = async () => {
        if (calibrateFinished || typeof invoke !== 'function') return;
        calibrateFinished = true;
        try { await invoke('camera_calibrate_finish'); } catch (_) {}
    };

    const close = async () => {
        if (!opened) return;
        opened = false;
        activeCorner = -1;
        dom.overlay.hidden = true;
        dom.stage?.classList?.remove('detecting');
        if (dom.video) dom.video.srcObject = null;
        dom.guides?.removeEventListener?.('pointerdown', onPointerDown);
        dom.guides?.removeEventListener?.('pointermove', onPointerMove);
        dom.guides?.removeEventListener?.('pointerup', onPointerUp);
        dom.guides?.removeEventListener?.('pointercancel', onPointerUp);
        dom.autoBtn?.removeEventListener?.('click', onAutoClick);
        setStatus('');
        await finishCalibrateState();
        onClose?.();
    };

    const apply = async () => {
        if (!opened || !validate_corners(corners)) return false;
        await finishCalibrateState();
        await onApply?.({ corners: corners.map(([x, y]) => [x, y]) });
        await close();
        return true;
    };

    const onApplyClick = () => { void apply(); };
    const onCancelClick = () => { void close(); };
    const onResetClick = () => {
        corners = DEFAULT_CORNERS.map(([x, y]) => [x, y]);
        renderGuides();
        setStatus('');
    };

    /** 等待向导视频出帧，再抓帧识别四角丝印 */
    const waitVideoReady = async () => {
        if (!dom.video) return false;
        for (let i = 0; i < 40; i++) {
            if (dom.video.videoWidth && dom.video.videoHeight) return true;
            await new Promise(r => setTimeout(r, 50));
        }
        return Boolean(dom.video.videoWidth && dom.video.videoHeight);
    };

    const autoDetect = async () => {
        if (!opened || !dom.video) return null;
        if (dom.autoBtn) dom.autoBtn.disabled = true;
        // 识别耗时（等出帧 + 首次加载解码模板）可达数秒：舞台扫描线 + 状态行转圈
        // 提供持续动效，避免用户误以为界面卡死（见 12-trapezoid.css .detecting）
        dom.stage?.classList?.add('detecting');
        setStatus('detecting', 'detecting');
        try {
            if (!await waitVideoReady()) {
                setStatus('failed', 'error');
                return null;
            }
            if (!templatesCache) {
                if (!templatesInflight) {
                    templatesInflight = Promise.resolve(loadTemplates()).finally(() => { templatesInflight = null; });
                }
                templatesCache = await templatesInflight;
            }
            const frame = captureFrame(dom.video, { maxWidth: 960 });
            const result = frame ? detectCorners(frame, templatesCache, { model: getModel?.() }) : null;
            if (!result || !validate_corners(result.corners)) {
                setStatus('failed', 'error');
                return null;
            }
            corners = result.corners.map(([x, y]) => [x, y]);
            renderGuides();
            setStatus('success', 'ok');
            return result;
        } catch (_) {
            setStatus('failed', 'error');
            return null;
        } finally {
            if (dom.autoBtn) dom.autoBtn.disabled = false;
            dom.stage?.classList?.remove('detecting');
        }
    };

    const onAutoClick = () => { void autoDetect(); };

    const openWizard = async () => {
        if (opened) return;
        opened = true;
        calibrateFinished = false;
        const init = getInitialCorners?.();
        corners = validate_corners(init) ? init.map(([x, y]) => [x, y]) : DEFAULT_CORNERS.map(([x, y]) => [x, y]);
        const stream = getStream?.();
        if (dom.video && stream) {
            dom.video.srcObject = stream;
            try { await dom.video.play?.(); } catch (_) {}
            const vw = dom.video.videoWidth;
            const vh = dom.video.videoHeight;
            if (vw && vh && dom.stage) dom.stage.style.aspectRatio = `${vw} / ${vh}`;
        }
        renderGuides();
        dom.overlay.hidden = false;
        // 非支持的展台设备 / 无 HID 设备时静默失败，仍可自动识别或手动拖动四角
        if (typeof invoke === 'function') {
            try { await invoke('camera_calibrate_prepare'); } catch (_) {}
        }
        dom.guides?.addEventListener?.('pointerdown', onPointerDown);
        dom.guides?.addEventListener?.('pointermove', onPointerMove);
        dom.guides?.addEventListener?.('pointerup', onPointerUp);
        dom.guides?.addEventListener?.('pointercancel', onPointerUp);
        dom.applyBtn?.addEventListener?.('click', onApplyClick);
        dom.cancelBtn?.addEventListener?.('click', onCancelClick);
        dom.resetBtn?.addEventListener?.('click', onResetClick);
        dom.autoBtn?.addEventListener?.('click', onAutoClick);
    };

    /** 一键自动校正：打开向导 → 自动识别 → 保留向导显示结果，由用户确认后保存 */
    const autoCalibrate = async () => {
        await openWizard();
        const result = await autoDetect();
        // 识别成功也不自动保存：展示四角结果与状态提示，用户可微调或点「应用校正」保存
        return Boolean(result);
    };

    return {
        isOpen: () => opened,
        getCorners: () => corners.map(([x, y]) => [x, y]),
        setCorner(index, x, y) {
            if (index < 0 || index > 3) return;
            corners[index] = [_clamp(x, 0, 1), _clamp(y, 0, 1)];
            renderGuides();
        },
        loadCorners(next) {
            corners = validate_corners(next) ? next.map(([x, y]) => [x, y]) : DEFAULT_CORNERS.map(([x, y]) => [x, y]);
            renderGuides();
        },
        open: openWizard,
        autoDetect,
        autoCalibrate,
        close,
        apply,
        destroy() {
            dom.applyBtn?.removeEventListener?.('click', onApplyClick);
            dom.cancelBtn?.removeEventListener?.('click', onCancelClick);
            dom.resetBtn?.removeEventListener?.('click', onResetClick);
            dom.autoBtn?.removeEventListener?.('click', onAutoClick);
        },
    };
}
