/**
 * 對照分隔線 —— 比例調整（夾緊 15%~85%）+ 雙擊復位 50/50
 *
 * 三層結構：
 *   1) 純函數（clamp_split_ratio / ratio_from_pointer / compute_pane_widths /
 *      reset_split_ratio）：無 DOM、無事件，零副作用，全部有單測；
 *   2) create_split_controller：把純函數綁到分隔線的 pointer / dblclick /
 *      keyboard 事件上（事件面經注入，測試用可編程替身驅動）；
 *   3) DOM（index.html 的 .compare-divider + .compare-divider-grip）與樣式
 *      （css/main/06-compare.css）由 index.html / 樣式模塊負責，本模塊不碰真實文檔。
 */

/** 左窗格最小占比 */
export const SPLIT_MIN_RATIO = 0.15;
/** 左窗格最大占比 */
export const SPLIT_MAX_RATIO = 0.85;
/** 復位占比（雙擊 / Home 鍵） */
export const SPLIT_DEFAULT_RATIO = 0.5;
/** 鍵盤微調步長 */
export const SPLIT_KEYBOARD_STEP = 0.02;

/**
 * 把比例夾緊到 [min, max]（規格硬性：15%~85%）。
 * 非有限值回落默認值 0.5。
 * @param {number} ratio
 * @param {number} [min]
 * @param {number} [max]
 * @returns {number}
 */
export function clamp_split_ratio(ratio, min = SPLIT_MIN_RATIO, max = SPLIT_MAX_RATIO) {
    let value = Number(ratio);
    if (!Number.isFinite(value)) value = SPLIT_DEFAULT_RATIO;
    if (value < min) value = min;
    if (value > max) value = max;
    return value;
}

/** 復位比例（純表達，便於測試與復用） */
export function reset_split_ratio() {
    return SPLIT_DEFAULT_RATIO;
}

/**
 * 由指針 clientX 與容器矩形推導左窗格占比（已夾緊）。
 * 容器寬度非正時返回默認值。
 * @param {number} clientX
 * @param {{left:number,width:number}} rect
 * @param {number} [min]
 * @param {number} [max]
 * @returns {number}
 */
export function ratio_from_pointer(clientX, rect, min = SPLIT_MIN_RATIO, max = SPLIT_MAX_RATIO) {
    const left = Number(rect && rect.left) || 0;
    const width = Number(rect && rect.width) || 0;
    if (width <= 0) return SPLIT_DEFAULT_RATIO;
    const x = Number(clientX) || 0;
    return clamp_split_ratio((x - left) / width, min, max);
}

/**
 * 由占比推算左右窗格寬度（邏輯像素；gap 為分隔線佔位）。
 * @param {number} containerWidth
 * @param {number} ratio
 * @param {number} [gap]
 * @returns {{left:number, right:number}}
 */
export function compute_pane_widths(containerWidth, ratio, gap = 0) {
    const total = Math.max(0, Number(containerWidth) || 0);
    const usable = Math.max(0, total - Math.max(0, Number(gap) || 0));
    const clamped = clamp_split_ratio(ratio);
    const left = usable * clamped;
    return { left, right: usable - left };
}

/**
 * 鍵盤微調後的占比（已夾緊）。
 * @param {number} ratio
 * @param {number} delta 正=左窗格變寬
 */
export function nudge_split_ratio(ratio, delta) {
    return clamp_split_ratio((Number(ratio) || SPLIT_DEFAULT_RATIO) + (Number(delta) || 0));
}

/**
 * 創建分隔線控制器：拖動調比例、雙擊/Home 復位、方向鍵微調。
 *
 * 事件面經注入（dividerSurface 只需 addEventListener/removeEventListener），
 * 容器矩形經 getRect 注入（真實 DOM 用 getBoundingClientRect，測試用樁）。
 * 指針事件統一經 onRatio 回調吐出**已夾緊**的比例；控制器自身不寫 DOM
 * （佈局應用由調用方負責，便於單測只斷言數值）。
 *
 * @param {Object} options
 * @param {{addEventListener:Function, removeEventListener?:Function, releasePointerCapture?:Function, setPointerCapture?:Function}} options.dividerSurface 分隔線（含把手熱區）
 * @param {() => {left:number,width:number}} options.getRect 容器矩形（對照視圖根）
 * @param {(ratio:number, source:string) => void} [options.onRatio] 比例變化回調（source: 'drag'|'dblclick'|'keyboard'|'reset'）
 * @param {(dragging:boolean) => void} [options.onDragState] 拖動狀態回調（可視熱區樣式）
 * @param {number} [options.min]
 * @param {number} [options.max]
 * @returns {Object} 控制器句柄
 */
export function create_split_controller(options = {}) {
    const {
        dividerSurface = null,
        getRect = () => ({ left: 0, width: 0 }),
        onRatio = null,
        onDragState = null,
        min = SPLIT_MIN_RATIO,
        max = SPLIT_MAX_RATIO,
    } = options;

    let ratio = SPLIT_DEFAULT_RATIO;
    let dragging = false;
    let detached = false;
    let cachedRect = null;
    let pendingClientX = null;
    let pendingFrame = null;

    function cancel_pending_frame() {
        if (pendingFrame === null || pendingFrame === undefined) return;
        if (typeof cancelAnimationFrame === 'function') {
            cancelAnimationFrame(pendingFrame);
        }
        pendingFrame = null;
    }

    function flush_pending_move() {
        if (pendingClientX === null) return false;
        cancel_pending_frame();
        const clientX = pendingClientX;
        pendingClientX = null;
        if (!cachedRect) {
            cachedRect = typeof getRect === 'function' ? getRect() : { left: 0, width: 0 };
        }
        const rect = cachedRect;
        emit(ratio_from_pointer(clientX, rect, min, max), 'drag');
        return true;
    }

    function emit(next, source) {
        ratio = clamp_split_ratio(next, min, max);
        if (typeof onRatio === 'function') onRatio(ratio, source);
    }

    function set_dragging(next) {
        if (dragging === next) return;
        dragging = next;
        if (typeof onDragState === 'function') onDragState(dragging);
    }

    function on_pointer_down(ev) {
        if (detached || dragging) return;
        // 只接主鍵 / 觸摸；右鍵菜單不觸發拖動
        if (ev && ev.button !== undefined && ev.button !== 0) return;
        cachedRect = typeof getRect === 'function'
            ? getRect()
            : { left: 0, width: 0 };
        set_dragging(true);
        if (dividerSurface && typeof dividerSurface.setPointerCapture === 'function' && ev && ev.pointerId !== undefined) {
            try { dividerSurface.setPointerCapture(ev.pointerId); } catch { /* 替身無此事實 */ }
        }
        if (ev && typeof ev.preventDefault === 'function') ev.preventDefault();
        emit(ratio_from_pointer(ev && ev.clientX, cachedRect, min, max), 'drag');
    }

    function on_pointer_move(ev) {
        if (detached || !dragging) return;
        if (!ev) return;
        pendingClientX = Number(ev.clientX) || 0;
        if (pendingFrame !== null) return;
        if (typeof requestAnimationFrame === 'function') {
            pendingFrame = requestAnimationFrame(() => {
                pendingFrame = null;
                flush_pending_move();
            });
        } else {
            flush_pending_move();
        }
    }

    function on_pointer_up(ev) {
        if (detached || !dragging) return;
        flush_pending_move();
        set_dragging(false);
        cachedRect = null;
        if (dividerSurface && typeof dividerSurface.releasePointerCapture === 'function' && ev && ev.pointerId !== undefined) {
            try { dividerSurface.releasePointerCapture(ev.pointerId); } catch { /* 替身無此事實 */ }
        }
    }

    function on_dbl_click() {
        if (detached) return;
        emit(SPLIT_DEFAULT_RATIO, 'dblclick');
    }

    function on_key_down(ev) {
        if (detached || !ev) return;
        switch (ev.key) {
            case 'ArrowLeft':
                emit(nudge_split_ratio(ratio, -SPLIT_KEYBOARD_STEP), 'keyboard');
                break;
            case 'ArrowRight':
                emit(nudge_split_ratio(ratio, SPLIT_KEYBOARD_STEP), 'keyboard');
                break;
            case 'Home':
                emit(SPLIT_DEFAULT_RATIO, 'keyboard');
                break;
            default:
                return;
        }
        if (typeof ev.preventDefault === 'function') ev.preventDefault();
    }

    if (dividerSurface && typeof dividerSurface.addEventListener === 'function') {
        dividerSurface.addEventListener('pointerdown', on_pointer_down);
        dividerSurface.addEventListener('pointermove', on_pointer_move);
        dividerSurface.addEventListener('pointerup', on_pointer_up);
        dividerSurface.addEventListener('pointercancel', on_pointer_up);
        dividerSurface.addEventListener('dblclick', on_dbl_click);
        dividerSurface.addEventListener('keydown', on_key_down);
    }

    return {
        get ratio() { return ratio; },
        get dragging() { return dragging; },
        get detached() { return detached; },

        /** 直接設置比例（已夾緊） */
        set_ratio(next, source = 'api') { emit(next, source); },
        /** 復位 50/50 */
        reset() { emit(SPLIT_DEFAULT_RATIO, 'reset'); },
        /** 窗口/佈局變化後失效拖動期間的容器矩形快取 */
        invalidate_rect() { cachedRect = null; },

        /** 卸載所有監聽（冪等） */
        detach() {
            if (detached) return;
            detached = true;
            cancel_pending_frame();
            pendingClientX = null;
            cachedRect = null;
            set_dragging(false);
            if (dividerSurface && typeof dividerSurface.removeEventListener === 'function') {
                dividerSurface.removeEventListener('pointerdown', on_pointer_down);
                dividerSurface.removeEventListener('pointermove', on_pointer_move);
                dividerSurface.removeEventListener('pointerup', on_pointer_up);
                dividerSurface.removeEventListener('pointercancel', on_pointer_up);
                dividerSurface.removeEventListener('dblclick', on_dbl_click);
                dividerSurface.removeEventListener('keydown', on_key_down);
            }
        },
    };
}