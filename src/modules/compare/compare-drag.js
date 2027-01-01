/**
 * 側邊欄圖片 → 對照窗格 的 Pointer Events 拖拽控制器
 *
 * 選型（見排查報告）：HTML5 DnD 在 Tauri Windows 被 dragDropEnabled 攔截、且觸屏
 * 不觸發 dragstart，棄用；改用 Pointer Events 自繪拖拽（觸摸/筆/鼠標一致），
 * 與 compare-splitter.js 同款的 pointerdown/move/up/cancel + setPointerCapture +
 * preventDefault 模式。本模塊零 main.js / state 依賴：所有外部事實（開關、項列表、
 * payload、窗格矩形、落點回調）經 options 注入，測試用可編程替身驅動。
 *
 * 命中判定只用矩形比較（hit_test_pane），禁用 elementFromPoint —— 側邊欄
 * z-index(100) 蓋在對視圖(z-index 8)之上，elementFromPoint 會命中錯誤元素。
 */

/**
 * 拖拽啟動位移閾值（px）。與 gesture 模塊 TOLERANCE.DRAG 同語義（touch=16），
 * 但不 import gesture 模塊——本控制器保持零依賴，容差用本地常量：
 *   - 觸摸/筆：16px（觸摸抖動大；縱向滾動已由 touch-action: pan-y 讓出，
 *     橫向手勢歸拖拽——窗格在側邊欄左側，拖拽天然橫向）；
 *   - 鼠標：4px（鼠標精度高，小閾值即達）。
 */
const DEFAULT_TOLERANCE_TOUCH = 16;
const DEFAULT_TOLERANCE_MOUSE = 4;

/** 拖拽中的側邊欄項（主题样式：半透明佔位） */
const DRAGGING_CLASS = 'sidebar-image-item-dragging';
/** 拖影容器（css/main/06-compare.css：fixed / pointer-events:none / z-index 高於側邊欄） */
const GHOST_CLASS = 'compare-drag-ghost';
/** 落點窗格高亮（css/main/06-compare.css：品牌色 outline + 底色 tint） */
const DROP_TARGET_CLASS = 'compare-pane-drop-target';
/** 拖影尺寸回落（縮略圖矩形取不到時；16:9 與側邊欄縮略圖同比例） */
const GHOST_FALLBACK_W = 160;
const GHOST_FALLBACK_H = 90;

/** 數值安全轉換（NaN/undefined → 0） */
function _num(v) {
    const n = Number(v);
    return Number.isFinite(n) ? n : 0;
}

/** 點是否在矩形內（閉區間；rect 為 DOMRect 或 {left,top,width,height} 同形 objects） */
function _in_rect(x, y, rect) {
    if (!rect) return false;
    const left = _num(rect.left);
    const top = _num(rect.top);
    const right = left + (Number(rect.width) || 0);
    const bottom = top + (Number(rect.height) || 0);
    return x >= left && x <= right && y >= top && y <= bottom;
}

/**
 * 純函數：指針命中測試。
 * @param {number} x clientX
 * @param {number} y clientY
 * @param {{left: Object|null, right: Object|null}} rects 窗格 DOMRect（或 null）
 * @param {Object|null} excludeRect 側邊欄自身矩形（排除區）。
 *   優先：指針在 excludeRect 內 → 一律 null（不落點）——側邊欄蓋在右窗格之上，
 *   指針仍在側邊欄時不得判定為命中右窗格。
 * @returns {'left'|'right'|null}
 */
export function hit_test_pane(x, y, rects, excludeRect) {
    const px = _num(x);
    const py = _num(y);
    if (_in_rect(px, py, excludeRect)) return null;
    if (!rects) return null;
    if (_in_rect(px, py, rects.left)) return 'left';
    if (_in_rect(px, py, rects.right)) return 'right';
    return null;
}

/**
 * 創建側邊欄圖片拖拽控制器。
 *
 * 事件面：doc 上事件委托（pointerdown 判 closest('.sidebar-image-item')——側邊欄
 * 內容會被重建，不依賴逐項重綁）；拖拽態期間另掛 keydown（Escape 取消）。
 *
 * @param {Object} options
 * @param {Document} [options.doc=document]
 * @param {() => boolean} options.isEnabled        // false → pointerdown 直接忽略（零副作用）
 * @param {() => HTMLElement[]} options.getItems   // 實時 .sidebar-image-item 列表（DOM 順序）
 * @param {(el: HTMLElement, index: number) => Object|null} options.getPayload  // → { src, index } | null
 * @param {() => {left: Object|null, right: Object|null}} options.getDropRects   // 窗格矩形
 * @param {() => Object|null} [options.getExcludeRect]                            // 側邊欄矩形（排除區）
 * @param {(paneId: 'left'|'right', payload: Object) => void} options.onDrop
 * @param {(paneId: 'left'|'right') => HTMLElement|null} [options.getPaneElement] // 高亮類切換用（命中判定仍只用矩形）
 * @param {number} [options.toleranceTouch=16]   // 觸摸/筆拖拽啟動位移閾值 px
 * @param {number} [options.toleranceMouse=4]
 * @param {Object} [options.logger=console]
 * @returns {Object} { attach, detach, destroy, consumeSuppressedClick, get dragging }
 */
export function create_sidebar_image_drag(options = {}) {
    const {
        doc = (typeof document !== 'undefined' ? document : null),
        isEnabled = () => false,
        getItems = () => [],
        getPayload = () => null,
        getDropRects = () => ({ left: null, right: null }),
        getExcludeRect = null,
        getPaneElement = null,
        onDrop = null,
        toleranceTouch = DEFAULT_TOLERANCE_TOUCH,
        toleranceMouse = DEFAULT_TOLERANCE_MOUSE,
        logger = console,
    } = options;

    let attached = false;
    let destroyed = false;
    let dragging = false;
    /** 手勢已消費（拖拽落點/取消）：調用方 click 入口經 consumeSuppressedClick 消費，防誤觸 */
    let suppressedClick = false;

    // ---------- 進行中的手勢狀態 ----------
    let activePointerId = null;
    let activeItem = null;
    let activePayload = null;
    let activePointerType = '';
    let startX = 0;
    let startY = 0;

    // ---------- 拖影 / 高亮 ----------
    let ghost = null;
    let highlightPaneId = null;
    let highlightEl = null;
    let keyAttached = false;

    // ---------- 內部工具 ----------

    /** 命中判定用窗格矩形（安全取值） */
    function _drop_rects() {
        const r = typeof getDropRects === 'function' ? getDropRects() : null;
        return (r && typeof r === 'object') ? r : { left: null, right: null };
    }

    /** 排除區矩形（可選回調；缺省不排除） */
    function _exclude_rect() {
        if (typeof getExcludeRect !== 'function') return null;
        const r = getExcludeRect();
        return (r && typeof r === 'object') ? r : null;
    }

    /** 事件目標 → 側邊欄圖片項（委托命中；closest 不可用時 null） */
    function _find_item(target) {
        if (!target || typeof target.closest !== 'function') return null;
        const item = target.closest('.sidebar-image-item');
        return item || null;
    }

    /** 項在實時列表中的索引（getPayload 第二參；找不到 → -1） */
    function _index_of(item) {
        if (typeof getItems !== 'function') return -1;
        const items = getItems();
        if (!Array.isArray(items)) return -1;
        return items.indexOf(item);
    }

    /** 指針 id 不屬於當前手勢 → 忽略（多指場景：第二指的 move/up 不混入） */
    function _pointer_mismatch(ev) {
        if (activePointerId === null || activePointerId === undefined) return false;
        if (!ev || ev.pointerId === undefined) return false;
        return ev.pointerId !== activePointerId;
    }

    // ---------- 拖影 ----------

    function _thumbnail(item) {
        if (!item || typeof item.querySelector !== 'function') return null;
        const thumb = item.querySelector('.sidebar-thumbnail');
        return thumb || null;
    }

    /** 創建拖影：克隆縮略圖 src，寬/高=縮略圖顯示尺寸，掛 doc.body（無 body 則 documentElement） */
    function _create_ghost(item) {
        if (ghost) return;
        const host = (doc && doc.body) || (doc && doc.documentElement) || null;
        if (!host || typeof doc.createElement !== 'function') {
            if (logger && typeof logger.warn === 'function') {
                logger.warn('[compare-drag] 無法創建拖影（缺少可掛載的 document）');
            }
            return;
        }
        const el = doc.createElement('div');
        if (el.classList) el.classList.add(GHOST_CLASS);
        const thumb = _thumbnail(item);
        const src = (thumb && thumb.src) ? String(thumb.src) : '';
        if (src) {
            const img = doc.createElement('img');
            img.src = src;
            img.alt = '';
            if (typeof el.appendChild === 'function') el.appendChild(img);
        }
        // 寬/高 = 縮略圖顯示尺寸（getBoundingClientRect）；取不到時回落 16:9 預設值
        const rect = (thumb && typeof thumb.getBoundingClientRect === 'function')
            ? thumb.getBoundingClientRect() : null;
        const w = rect ? Number(rect.width) || 0 : 0;
        const h = rect ? Number(rect.height) || 0 : 0;
        if (el.style) {
            el.style.width = `${w > 0 ? w : GHOST_FALLBACK_W}px`;
            el.style.height = `${h > 0 ? h : GHOST_FALLBACK_H}px`;
        }
        if (typeof host.appendChild === 'function') host.appendChild(el);
        ghost = el;
    }

    /** 拖影跟隨指針（CSS 負責 fixed/pointer-events/z-index；transform 由 JS 寫） */
    function _update_ghost(x, y) {
        if (!ghost || !ghost.style) return;
        ghost.style.transform = `translate3d(${x}px, ${y}px, 0)`;
    }

    function _remove_ghost() {
        if (ghost && ghost.parentNode && typeof ghost.parentNode.removeChild === 'function') {
            try { ghost.parentNode.removeChild(ghost); } catch { /* 節點可能已被移除 */ }
        }
        ghost = null;
    }

    // ---------- 落點高亮（類切換需要元素句柄；命中判定仍只用矩形） ----------

    function _clear_highlight() {
        if (highlightEl && highlightEl.classList) {
            highlightEl.classList.remove(DROP_TARGET_CLASS);
        }
        highlightEl = null;
        highlightPaneId = null;
    }

    function _update_highlight(x, y) {
        const paneId = hit_test_pane(x, y, _drop_rects(), _exclude_rect());
        if (paneId === highlightPaneId) return;
        _clear_highlight();
        if (!paneId) return;
        highlightPaneId = paneId;
        if (typeof getPaneElement === 'function') {
            const el = getPaneElement(paneId);
            if (el && el.classList) {
                el.classList.add(DROP_TARGET_CLASS);
                highlightEl = el;
            }
        }
    }

    // ---------- 手勢生命週期 ----------

    function _begin_drag(x, y) {
        dragging = true;
        if (activeItem && activeItem.classList) activeItem.classList.add(DRAGGING_CLASS);
        _create_ghost(activeItem);
        _update_ghost(x, y);
        _update_highlight(x, y);
        _attach_key();
    }

    /** 清理進行中的手勢：拖影 / dragging 類 / 高亮類 / 指針捕獲 / keydown 監聽 */
    function _cleanup_active() {
        _detach_key();
        if (activeItem && typeof activeItem.releasePointerCapture === 'function'
            && activePointerId !== null && activePointerId !== undefined) {
            try { activeItem.releasePointerCapture(activePointerId); } catch { /* 替身無此事實；瀏覽器會自動釋放 */ }
        }
        _remove_ghost();
        if (activeItem && activeItem.classList) activeItem.classList.remove(DRAGGING_CLASS);
        _clear_highlight();
        activeItem = null;
        activePayload = null;
        activePointerId = null;
        activePointerType = '';
        startX = 0;
        startY = 0;
        dragging = false;
    }

    /** 取消路徑（pointercancel / Escape）：手勢已消費，防誤觸 click */
    function _cancel_active() {
        suppressedClick = true;
        _cleanup_active();
    }

    // ---------- Escape（拖拽態期間掛 keydown） ----------

    function _on_key_down(ev) {
        if (!ev || ev.key !== 'Escape') return;
        if (!dragging) return;
        _cancel_active();
    }

    function _attach_key() {
        if (keyAttached || !doc || typeof doc.addEventListener !== 'function') return;
        keyAttached = true;
        doc.addEventListener('keydown', _on_key_down);
    }

    function _detach_key() {
        if (!keyAttached) return;
        keyAttached = false;
        if (doc && typeof doc.removeEventListener === 'function') {
            doc.removeEventListener('keydown', _on_key_down);
        }
    }

    // ---------- 事件處理（doc 委托） ----------

    function on_pointer_down(ev) {
        if (!attached || destroyed) return;
        // 新手勢開始：重置消費標誌（上一手勢的 click 要麼已消費、要麼不會再來）
        suppressedClick = false;
        // 手勢進行中忽略新落的指針（多指：只認第一指）
        if (activeItem) return;
        // 只接主鍵/觸摸；右鍵菜單不觸發拖拽（與 compare-splitter 同規則）
        if (ev && ev.button !== undefined && ev.button !== 0) return;
        const item = _find_item(ev && ev.target);
        if (!item) return;
        if (typeof isEnabled === 'function' && !isEnabled()) return;
        if (typeof getPayload !== 'function') return;
        const payload = getPayload(item, _index_of(item));
        if (!payload) return;
        activeItem = item;
        activePayload = payload;
        activePointerType = (ev && ev.pointerType) || '';
        activePointerId = (ev && ev.pointerId !== undefined) ? ev.pointerId : null;
        startX = _num(ev && ev.clientX);
        startY = _num(ev && ev.clientY);
        if (activePointerId !== null && typeof item.setPointerCapture === 'function') {
            try { item.setPointerCapture(activePointerId); } catch { /* 替身無此事實 */ }
        }
    }

    function on_pointer_move(ev) {
        if (!attached || destroyed || !activeItem) return;
        if (_pointer_mismatch(ev)) return;
        const x = _num(ev && ev.clientX);
        const y = _num(ev && ev.clientY);
        if (!dragging) {
            const dx = x - startX;
            const dy = y - startY;
            const tol = activePointerType === 'mouse' ? toleranceMouse : toleranceTouch;
            // 容差內 = 仍是 tap 意圖（不進拖拽態、不消費 click）
            if (dx * dx + dy * dy < tol * tol) return;
            _begin_drag(x, y);
        }
        if (dragging) {
            // 拖拽態下阻斷默認行為（防滾動/選區）
            if (ev && typeof ev.preventDefault === 'function') ev.preventDefault();
            _update_ghost(x, y);
            _update_highlight(x, y);
        }
    }

    function on_pointer_up(ev) {
        if (!attached || destroyed || !activeItem) return;
        if (_pointer_mismatch(ev)) return;
        const wasDragging = dragging;
        const payload = activePayload;
        const x = _num(ev && ev.clientX);
        const y = _num(ev && ev.clientY);
        if (wasDragging) {
            const paneId = hit_test_pane(x, y, _drop_rects(), _exclude_rect());
            if (paneId && typeof onDrop === 'function') {
                onDrop(paneId, payload);
            }
            // 拖拽態結束（無論是否命中窗格）：手勢已消費，suppress 隨後的 click
            suppressedClick = true;
        }
        _cleanup_active();
    }

    function on_pointer_cancel(ev) {
        if (!attached || destroyed || !activeItem) return;
        if (_pointer_mismatch(ev)) return;
        _cancel_active();
    }

    /**
     * 原生圖片拖拽干擾防範：側邊欄模板端已 draggable="false"（main.js 接線），
     * 此處委托 preventDefault 雙保險——dragstart 一旦發生即攔截（本應用無其它
     * HTML5 DnD 使用點，全局攔截零副作用）。
     */
    function on_drag_start(ev) {
        if (ev && typeof ev.preventDefault === 'function') ev.preventDefault();
    }

    // ---------- 掛載 / 卸載 ----------

    /** 掛載全部監聽（冪等） */
    function attach() {
        if (destroyed || attached) return;
        attached = true;
        if (!doc || typeof doc.addEventListener !== 'function') return;
        doc.addEventListener('pointerdown', on_pointer_down);
        doc.addEventListener('pointermove', on_pointer_move);
        doc.addEventListener('pointerup', on_pointer_up);
        doc.addEventListener('pointercancel', on_pointer_cancel);
        doc.addEventListener('dragstart', on_drag_start);
    }

    /** 卸載全部監聽 + 清理拖影/類（冪等；進行中的手勢一併收掉） */
    function detach() {
        if (!attached) return;
        attached = false;
        _detach_key();
        _cleanup_active();
        if (doc && typeof doc.removeEventListener === 'function') {
            doc.removeEventListener('pointerdown', on_pointer_down);
            doc.removeEventListener('pointermove', on_pointer_move);
            doc.removeEventListener('pointerup', on_pointer_up);
            doc.removeEventListener('pointercancel', on_pointer_cancel);
            doc.removeEventListener('dragstart', on_drag_start);
        }
    }

    /** 銷毀（冪等）：卸載 + 永久失效 */
    function destroy() {
        if (destroyed) return;
        detach();
        destroyed = true;
    }

    /** 消費「手勢已抑制 click」標誌：返回 true 恰好一次（調用方 click 入口消費） */
    function consumeSuppressedClick() {
        const value = suppressedClick;
        suppressedClick = false;
        return value;
    }

    return {
        get dragging() { return dragging; },
        attach,
        detach,
        destroy,
        consumeSuppressedClick,
    };
}
