export const PALM_CONFIG = {
    palmSizeMultiplier: 1.2,
    eraserSizeK: 1.0,
    fallbackTouchCount: 4,
    fallbackSpread: 300,
    // 手掌判定的绝对下限（CSS px，取触点长边）。
    // 注意：触摸屏上手指的触点长边本身就有 30~50px，而 WebView2 上报的
    // width/height 与屏幕缩放相关，旧实现用固定的 37.5px 阈值会把手指判成手掌（#15-4）。
    minPalmWidth: 70,
    minPalmArea: 4200,
    // 只有低于该尺寸/面积的触点才参与“手指基准”学习，避免手掌把基准抬高；
    // 高 DPI 触屏上手指长边可达 70~80px，上限过低会让大屏手指始终学不到基准而误判成手掌
    fingerLearnMax: 85,
    fingerLearnAreaMax: 5000,
    // 相对于学到的“手指基准”的倍数
    palmRatio: 1.8,
    // 手指基准 EMA 系数（较 0.1 收敛更快，减少刚开启时的误判）
    fingerBaselineAlpha: 0.2,
};

// 触摸设备上“手指”接触面的经验基准（长边，单位 CSS px）。
// 不同面板/缩放下手指触点大小差异很大，用自适应基准替代固定阈值。
let _fingerBaselineDim = 0;

function _learn_finger_baseline(dim) {
    if (!(dim > 0)) return;
    const a = PALM_CONFIG.fingerBaselineAlpha;
    _fingerBaselineDim = _fingerBaselineDim > 0
        ? _fingerBaselineDim * (1 - a) + dim * a
        : dim;
}

/** 清空手指基准（切换设置/设备后调用） */
export function reset_finger_baseline() {
    _fingerBaselineDim = 0;
}

export function is_palm_by_pointer(e) {
    // 只有触摸才可能是手掌；笔/鼠标的触点宽高不代表接触面积（笔锋可能很宽）
    if (e && e.pointerType && e.pointerType !== 'touch') {
        return { isPalm: false, width: 0, height: 0 };
    }
    const w = Number(e?.width);
    const h = Number(e?.height);
    if (!(w > 0) || !(h > 0)) {
        return { isPalm: false, width: 0, height: 0 };
    }

    const dim = Math.max(w, h);
    const area = w * h;
    const base = _fingerBaselineDim;

    const bigEnough = dim >= PALM_CONFIG.minPalmWidth && area >= PALM_CONFIG.minPalmArea;
    // 无基准时保守：需明显超过绝对下限（minPalmWidth × palmRatio）才判手掌，
    // 避免高 DPI 触屏上首次落下的大手指被误判为手掌并擦掉笔迹
    const absPalm = base <= 0 && dim >= PALM_CONFIG.minPalmWidth * PALM_CONFIG.palmRatio;
    const relativelyBig = base > 0 && dim >= base * PALM_CONFIG.palmRatio;
    const isPalm = bigEnough && (absPalm || relativelyBig);

    // 非手掌且未接近手掌尺寸时学习手指基准，让大屏手指也能建立自适应基准
    if (!isPalm && dim < PALM_CONFIG.fingerLearnMax && area < PALM_CONFIG.fingerLearnAreaMax) {
        _learn_finger_baseline(dim);
    }

    return {
        isPalm,
        width: w,
        height: h
    };
}

/** 根据 PointerEvent 触点宽高计算手掌擦除大小（取 max 以覆盖手掌接触面），首次检测后固定 */
export function compute_palm_eraser_size_from_pointer(width, height) {
    const dim = Math.max(width, height);
    const size = dim * PALM_CONFIG.palmSizeMultiplier * PALM_CONFIG.eraserSizeK;
    return Math.max(40, Math.min(150, size));
}

export function is_palm_by_touch_count(touches) {
    if (touches.length < PALM_CONFIG.fallbackTouchCount) return false;
    return is_palm_by_positions(touches, 'clientX', 'clientY', PALM_CONFIG.fallbackSpread);
}

export function get_palm_center(touches) {
    let cx = 0, cy = 0;
    for (const t of touches) {
        cx += t.clientX;
        cy += t.clientY;
    }
    return { x: cx / touches.length, y: cy / touches.length };
}

export function is_palm_by_positions(positions, keyX = 'x', keyY = 'y', spreadThreshold = PALM_CONFIG.fallbackSpread) {
    if (positions.length < PALM_CONFIG.fallbackTouchCount) return false;
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    for (const p of positions) {
        const px = typeof p[keyX] === 'number' ? p[keyX] : p.x;
        const py = typeof p[keyY] === 'number' ? p[keyY] : p.y;
        if (px < minX) minX = px;
        if (px > maxX) maxX = px;
        if (py < minY) minY = py;
        if (py > maxY) maxY = py;
    }
    return Math.max(maxX - minX, maxY - minY) < spreadThreshold;
}

export function get_palm_center_from_positions(positions, keyX = 'x', keyY = 'y') {
    let cx = 0, cy = 0;
    for (const p of positions) {
        cx += typeof p[keyX] === 'number' ? p[keyX] : p.x;
        cy += typeof p[keyY] === 'number' ? p[keyY] : p.y;
    }
    return { x: cx / positions.length, y: cy / positions.length };
}

/**
 * PalmEraserSession — 手掌擦除会话。
 *
 * 职责：手掌检测触发 + 计算擦除大小，擦除逻辑完全由宿主的橡皮擦路径处理。
 *
 * host 接口：
 *   getCanvasRect()           → { left, top }
 *   getScale()                → number（canvas 坐标缩放）
 *   defaultEraserSize?        → number（默认手掌擦除大小）
 *   showHint?()
 *   updateHint?(clientX, clientY, size)
 *   hideHint?()
 *   saveStrokePoint(fromX, fromY, toX, toY, pressure?)  → 宿主橡皮擦逻辑（bounds / variableWidths / points / batch_draw）
 *   submitStroke()            → 提交笔画
 *   onSessionStart?(stroke, session)
 *   onSessionEnd?()
 */
export class PalmEraserSession {
    constructor(host) {
        this.host = host;
        this.isErasing = false;
        this.lastX = 0;
        this.lastY = 0;
        this.palmEraserSize = 60;
        this.sourceIds = null;
        this.anchorId = null;
        this._skipNextSegment = false;
        this._center = { x: 0, y: 0 };
    }

    start(clientX, clientY, eraserWidth, sourceIds = null) {
        if (this.isErasing) return null;
        const h = this.host;
        this.isErasing = true;
        this.palmEraserSize = eraserWidth || h.defaultEraserSize || 60;
        this.sourceIds = (Array.isArray(sourceIds) && sourceIds.length > 0)
            ? new Set(sourceIds)
            : null;
        this.anchorId = null;
        this._skipNextSegment = false;
        this._center.x = clientX;
        this._center.y = clientY;

        const rect = h.getCanvasRect();
        const scale = h.getScale();
        const inv = 1 / Math.max(0.001, scale);
        this.lastX = (clientX - rect.left) * inv;
        this.lastY = (clientY - rect.top) * inv;

        const baseSize = this.palmEraserSize * inv;
        const stroke = {
            type: 'erase',
            points: [],
            color: '#000000',
            lineWidth: baseSize,
            eraserSize: baseSize,
            eraserSizeRaw: this.palmEraserSize,
            eraserShape: 'square',
            eraserSpeedEnabled: false,
            scale: scale || 1,
            bounds: { minX: Infinity, minY: Infinity, maxX: -Infinity, maxY: -Infinity },
            variableWidths: []
        };

        h.showHint?.();
        h.updateHint?.(clientX, clientY, this.palmEraserSize);
        h.onSessionStart?.(stroke, this);

        return stroke;
    }

    /** 触发手掌的触点是否仍在屏幕上；未指定 sourceIds 时由宿主决定结束时机 */
    hasActiveSource(activeIds) {
        if (!this.sourceIds) return true;
        for (const id of activeIds) {
            if (this.sourceIds.has(id)) return true;
        }
        return false;
    }

    /** 触发手掌触点在客户端坐标下的中心（复用内部对象，避免每帧 GC） */
    getSourceCenter(activeEvents) {
        if (!this.sourceIds) return null;
        let cx = 0, cy = 0, n = 0;
        for (const ev of activeEvents) {
            if (this.sourceIds.has(ev.id)) {
                cx += ev.position.x;
                cy += ev.position.y;
                n++;
            }
        }
        if (n === 0) return null;
        this._center.x = cx / n;
        this._center.y = cy / n;
        return this._center;
    }

    /**
     * 稳定擦除中心：锁定单个锚点触点，避免部分手指脱离改变平均中心造成抖动。
     * 锚点离场时切换到离当前擦除位置最近的源触点，并跳过一次跨点连线。
     */
    getStableCenter(activeEvents) {
        if (!this.sourceIds) return null;
        let anchor = null;
        let nearest = null;
        let bestDist = Infinity;
        for (const ev of activeEvents) {
            if (!this.sourceIds.has(ev.id)) continue;
            if (this.anchorId !== null && ev.id === this.anchorId) {
                anchor = ev;
                break;
            }
            const dx = ev.position.x - this._center.x;
            const dy = ev.position.y - this._center.y;
            const dist = dx * dx + dy * dy;
            if (dist < bestDist) {
                bestDist = dist;
                nearest = ev;
            }
        }
        if (!anchor) {
            if (!nearest) return null;
            if (this.anchorId !== null) this._skipNextSegment = true;
            this.anchorId = nearest.id;
            anchor = nearest;
        }
        this._center.x = anchor.position.x;
        this._center.y = anchor.position.y;
        return this._center;
    }

    update(clientX, clientY) {
        if (!this.isErasing) return;
        const h = this.host;
        const rect = h.getCanvasRect();
        const inv = 1 / Math.max(0.001, h.getScale());
        const x = (clientX - rect.left) * inv;
        const y = (clientY - rect.top) * inv;

        h.updateHint?.(clientX, clientY, this.palmEraserSize);

        if (this._skipNextSegment) {
            this._skipNextSegment = false;
            this.lastX = x;
            this.lastY = y;
            return;
        }

        const dx = x - this.lastX;
        const dy = y - this.lastY;
        if (dx !== 0 || dy !== 0) {
            h.saveStrokePoint(this.lastX, this.lastY, x, y, 0.5);
            h.createCommand?.(this.lastX, this.lastY, x, y);
            this.lastX = x;
            this.lastY = y;
        }
    }

    async end() {
        if (!this.isErasing) return;
        this.isErasing = false;
        this.sourceIds = null;
        this.anchorId = null;
        this._skipNextSegment = false;
        const h = this.host;
        try {
            h.hideHint?.();
            await h.submitStroke();
        } catch (e) {
            console.error('[PalmEraser] submitStroke failed:', e);
        } finally {
            h.onSessionEnd?.();
        }
    }
}
