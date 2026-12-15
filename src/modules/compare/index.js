/**
 * 雙圖對照（Compare）管理器 —— 模式進入 / 退出 / 銷燬 + 活動窗格路由
 *
 * 產品規格（硬性）回顧：
 *   1. 入口按鈕在主界面頂部 toolbar-right（btnCompare，與 btnExpand 並排）；
 *   2. 一頁兩圖、完全隔離：各自圖片 / 筆跡歷史 / 撤銷重做 / 橡皮擦 / 渲染表面；
 *      畫筆參數（顏色/粗細）走全局面板共用；
 *   3. 中間分隔線拖動調比例（夾緊 15%~85%），雙擊復位 50/50；
 *   4. 活動窗格：落筆/觸摸即切換，畫筆/橡皮/撤銷/拍照路由到活動窗格；
 *   5. 拍照/保存獨立：btnPhoto 對活動窗格單獨保存；
 *   6. 退出對照：回到單圖模式並保留活動窗格的圖片與批注；另一窗格銷燬丟棄；
 *      非活動窗格有未保存筆跡時先確認（confirmExit 注入，UX 建議見報告）。
 *
 * 與單圖路徑的關係（零影響論證）：
 *   - 本管理器不觸達主路徑 state / dom.canvasWrapper / 瓦片 / overlay / 手勢實例；
 *   - 單圖路徑在對照模式下只是被 compare-view 疊加遮蓋（旁路不拆除）；
 *   - 退出時調用注入的 onExit(activeSnapshot) 由主線程把活動窗格圖片/批注
 *     接回單圖路徑（main_load_base_image + state.strokeHistory 追加），主線程
 *     其餘代碼零改動。
 */

import { create_compare_pane } from './compare-pane.js';
import { create_split_controller, clamp_split_ratio, SPLIT_DEFAULT_RATIO } from './compare-splitter.js';
import { create_compare_view, find_compare_dom, COMPARE_DOM_IDS } from './compare-dom.js';
import { compose_pane_photo, split_photo_runs } from './compare-photo.js';

/** 窗格標識 */
export const COMPARE_PANE_LEFT = 'left';
export const COMPARE_PANE_RIGHT = 'right';
export const COMPARE_PANES = [COMPARE_PANE_LEFT, COMPARE_PANE_RIGHT];

export {
    create_compare_pane,
    create_split_controller,
    create_compare_view,
    find_compare_dom,
    COMPARE_DOM_IDS,
    compose_pane_photo,
    split_photo_runs,
};

/**
 * 創建對照管理器。
 * @param {Object} [options]
 * @param {HTMLElement} [options.container] 宿主（canvasContainer）
 * @param {Document} [options.doc]
 * @param {() => Object} [options.getConfig]
 * @param {() => Object} [options.getState] 單圖全局狀態（只讀參考）
 * @param {() => string} [options.getDrawMode]
 * @param {(key:string, params?:Object) => string} [options.t]
 * @param {(opts:Object) => Object|Promise<Object>} [options.schedulerFactory]
 * @param {(opts:Object) => Object|Promise<Object>} [options.previewStageFactory]
 * @param {(element:HTMLElement) => Object} [options.inputSourceFactory]
 * @param {(input:Object) => Object} [options.createDragSource]
 * @param {(input:Object) => Object} [options.createPinchSource]
 * @param {(ctx:Object, strokes:Array, opts?:Object) => Promise<void>} [options.rasterizeStrokes]
 * @param {(width:number, height:number) => Object} [options.fetchOffscreen]
 * @param {(entry:Object) => void} [options.releaseOffscreen]
 * @param {(dataUrl:string) => Promise<HTMLImageElement>} [options.loadImage]
 * @param {(paneId:'left'|'right') => Promise<string|null>} [options.openImage] 右側窗格文件選擇器
 * @param {(dataUrl:string, filename:string) => void} [options.downloadPhoto]
 * @param {() => Promise<boolean>|boolean} [options.confirmExit] 退出確認（非活動窗格有未保存筆跡時）
 * @param {(snapshot:Object) => void} [options.onExit] 單圖恢復（活動窗格圖片+批注接回）
 * @param {(paneId:'left'|'right') => void} [options.onActiveChange]
 * @param {Object} [options.logger]
 * @returns {Object} 管理器句柄
 */
export function create_compare_manager(options = {}) {
    const {
        container = null,
        doc = (typeof document !== 'undefined' ? document : null),
        getConfig = () => ({}),
        getState = () => ({}),
        getDrawMode = () => 'move',
        t = (k) => k,
        schedulerFactory = null,
        previewStageFactory = null,
        inputSourceFactory = null,
        createDragSource = null,
        createPinchSource = null,
        rasterizeStrokes = null,
        fetchOffscreen = null,
        releaseOffscreen = null,
        loadImage = null,
        openImage = null,
        downloadPhoto = null,
        confirmExit = null,
        onExit = null,
        onActiveChange = null,
        logger = console,
    } = options;

    /** @type {'left'|'right'|null} */
    let activePaneId = null;
    /** @type {Object<string, Object>} */
    let panes = {};
    let view = null;          // DOM 句柄
    let splitter = null;
    let active = false;
    let destroyed = false;
    let ratio = SPLIT_DEFAULT_RATIO;

    // ---------- DOM ----------

    function ensure_view() {
        if (view) return view;
        view = find_compare_dom(doc) || create_compare_view({ doc, container, t });
        return view;
    }

    // ---------- 窗格 ----------

    function create_pane(id) {
        const v = ensure_view();
        const side = id === COMPARE_PANE_RIGHT ? v.right : v.left;
        return create_compare_pane({
            id,
            element: side.pane,
            wrapper: side.wrapper,
            image: side.image,
            hint: side.hint,
            getConfig,
            getDrawMode,
            t,
            schedulerFactory,
            previewStageFactory,
            inputSourceFactory,
            createDragSource,
            createPinchSource,
            rasterizeStrokes,
            onActivateRequest: () => set_active(id),
            logger,
        });
    }

    function ensure_panes() {
        if (panes.left && panes.right) return panes;
        ensure_view();
        panes = {
            left: panes.left || create_pane(COMPARE_PANE_LEFT),
            right: panes.right || create_pane(COMPARE_PANE_RIGHT),
        };
        return panes;
    }

    function get_active_pane() {
        if (!activePaneId) return null;
        return panes[activePaneId] || null;
    }

    function set_active(id) {
        if (destroyed) return null;
        const p = ensure_panes()[id];
        if (!p) return null;
        if (activePaneId === id) return p;
        activePaneId = id;
        for (const paneId of COMPARE_PANES) {
            const pane = panes[paneId];
            if (pane) pane.set_active(paneId === id);
        }
        if (typeof onActiveChange === 'function') onActiveChange(id);
        return p;
    }

    // ---------- 佈局（分隔線） ----------

    function apply_ratio(next, source) {
        ratio = clamp_split_ratio(next);
        const v = ensure_view();
        // 樑式佈局：flex-basis 百分比（CSS 兜底亦為 50/50，此處保持與JS一致）
        const pct = (value) => `${(value * 100).toFixed(4)}%`;
        if (v.left && v.left.pane && v.left.pane.style) {
            v.left.pane.style.flexBasis = pct(ratio);
            v.left.pane.style.flexGrow = '0';
            v.left.pane.style.flexShrink = '0';
        }
        if (v.right && v.right.pane && v.right.pane.style) {
            v.right.pane.style.flexBasis = pct(1 - ratio);
            v.right.pane.style.flexGrow = '0';
            v.right.pane.style.flexShrink = '0';
        }
        void source;
        // 比例變化後兩窗格畫布上下文未變（canvasW/H 為邏輯畫布），僅觸發渲染刷新
        for (const paneId of COMPARE_PANES) {
            const pane = panes[paneId];
            if (pane) pane.schedule_render();
        }
    }

    function ensure_splitter() {
        if (splitter) return splitter;
        const v = ensure_view();
        splitter = create_split_controller({
            dividerSurface: v.divider,
            getRect: () => (v.root && v.root.getBoundingClientRect)
                ? v.root.getBoundingClientRect() : { left: 0, width: 0 },
            onRatio: (next, source) => apply_ratio(next, source),
            onDragState: (dragging) => {
                if (v.divider && v.divider.classList) {
                    v.divider.classList.toggle('compare-divider-dragging', dragging);
                }
            },
        });
        return splitter;
    }

    // ---------- 生命週期 ----------

    /**
     * 進入對照模式（幂等：已進入時僅刷新活動窗格/左圖）。
     * @param {Object} [params]
     * @param {string} [params.leftSrc] 左窗格圖片（缺省讀單圖當前圖片）
     * @param {'left'|'right'} [params.activePaneId]
     * @returns {Promise<Object>} { entered, activePaneId }
     */
    async function enter(params = {}) {
        if (destroyed) return { entered: false, activePaneId: null };
        const v = ensure_view();
        ensure_panes();
        if (!active) {
            active = true;
            v.set_visible(true);
            ensure_splitter();
            splitter.set_ratio(ratio, 'enter');
        }
        const leftSrc = params.leftSrc || (getState() || {}).baseImageURL || null;
        if (leftSrc && panes.left) panes.left.load_image(leftSrc);
        const wantActive = params.activePaneId === COMPARE_PANE_RIGHT ? COMPARE_PANE_RIGHT : COMPARE_PANE_LEFT;
        set_active(wantActive);
        // 兩窗格輸入/手勢就緒（各自實例）
        for (const paneId of COMPARE_PANES) {
            const pane = panes[paneId];
            if (pane && !pane.input) pane.attach_input();
        }
        return { entered: true, activePaneId };
    }

    /**
     * 退出對照：非活動窗格未保存筆跡先確認 → 銷燬兩窗格 → 單圖恢復 → 隱藏視圖。
     * 幂等：未進入時為無操作。
     * @returns {Promise<{exited:boolean, cancelled:boolean}>}
     */
    async function exit() {
        if (destroyed || !active) return { exited: false, cancelled: false };
        // 退出確認：僅在非活動窗格有未保存筆跡時彈出（UX 建議，規格認可）
        const risky = COMPARE_PANES.find((id) => id !== activePaneId && panes[id] && panes[id].needs_save);
        if (risky && typeof confirmExit === 'function') {
            let ok = true;
            try { ok = await confirmExit(risky); } catch { ok = true; }
            if (!ok) return { exited: false, cancelled: true };
        }
        const snapshot = get_active_pane() ? get_active_pane().snapshot() : null;
        // 兩窗格全數銷燬：非活動窗格狀態丟棄；活動窗格內容已進快照交單圖恢復
        for (const paneId of COMPARE_PANES) {
            const pane = panes[paneId];
            if (pane) pane.destroy();
        }
        if (splitter) { splitter.detach(); splitter = null; }
        const v = view;
        view = null;
        panes = {};
        activePaneId = null;
        active = false;
        if (v) v.set_visible(false);
        if (typeof onExit === 'function' && snapshot) onExit(snapshot);
        return { exited: true, cancelled: false };
    }

    async function toggle(params = {}) {
        if (active) return exit();
        return enter(params);
    }

    // ---------- 路由 ----------

    /** 一筆只進活動窗格（對側窗口不可達） */
    function route_stroke(stroke) {
        if (destroyed || !active) return null;
        const pane = get_active_pane();
        return pane ? pane.add_stroke(stroke) : null;
    }

    /** 撤銷路由到活動窗格 @returns {boolean} 是否已處理 */
    function handle_undo() {
        if (destroyed || !active) return false;
        const pane = get_active_pane();
        return pane ? !!pane.undo() : false;
    }

    /** 重做路由到活動窗格 */
    function handle_redo() {
        if (destroyed || !active) return false;
        const pane = get_active_pane();
        return pane ? !!pane.redo() : false;
    }

    /**
     * 拍照路由到活動窗格：合成 → 下載 → 標記已保存。
     * @returns {Promise<boolean>} 是否已處理（對照模式下恆 true，除非無活動窗格）
     */
    async function handle_photo() {
        if (destroyed || !active) return false;
        const pane = get_active_pane();
        if (!pane) return false;
        const dataUrl = await compose_pane_photo(pane, {
            fetchOffscreen,
            releaseOffscreen,
            loadImage,
            rasterizeStrokes,
            logger,
        });
        if (dataUrl && typeof downloadPhoto === 'function') {
            downloadPhoto(dataUrl, `compare_${pane.id}_${Date.now()}.png`);
        }
        pane.mark_saved();
        return true;
    }

    /**
     * 打開某窗格圖片（右側窗格文件選擇器 / 左側重新打開）。
     * @returns {Promise<boolean>} 是否載入成功
     */
    async function load_pane_image(id, src) {
        if (destroyed || !active || !panes[id]) return false;
        if (src) {
            panes[id].load_image(src);
            set_active(id);
            return true;
        }
        if (typeof openImage !== 'function') return false;
        const next = await openImage(id);
        if (!next) return false;
        panes[id].load_image(next);
        set_active(id);
        return true;
    }

    // ---------- 查詢 ----------

    function has_unsaved_changes(id) {
        const pane = panes[id];
        return !!(pane && pane.needs_save);
    }

    function stats() {
        return {
            active,
            activePaneId,
            ratio,
            destroyed,
            panes: Object.fromEntries(COMPARE_PANES.map((id) => [id, panes[id] ? panes[id].stats : null])),
        };
    }

    /** 銷燬：幂等；先退出（含確認），再丟棄全部狀態 */
    async function destroy() {
        if (destroyed) return;
        await exit().catch(() => ({ exited: false, cancelled: false }));
        destroyed = true;
    }

    return {
        get is_active() { return active && !destroyed; },
        get active_pane_id() { return activePaneId; },
        get panes() { return panes; },
        get pane_count() { return Object.keys(panes).length; },
        /** 存活中的窗格調度器數量（進入=2，退出=0） */
        get scheduler_count() {
            return COMPARE_PANES.filter((id) => panes[id] && !panes[id].destroyed).length;
        },
        get split_ratio() { return ratio; },
        get splitter() { return splitter; },
        get needs_exit_confirmation() {
            return COMPARE_PANES.some((id) => id !== activePaneId && has_unsaved_changes(id));
        },
        get destroyed() { return destroyed; },

        enter,
        exit,
        toggle,
        set_active,
        get_active_pane,
        route_stroke,
        handle_undo,
        handle_redo,
        handle_photo,
        load_pane_image,
        set_split_ratio(next) { apply_ratio(next, 'api'); },
        reset_split_ratio() { apply_ratio(SPLIT_DEFAULT_RATIO, 'reset'); },
        has_unsaved_changes,
        stats,
        destroy,
    };
}