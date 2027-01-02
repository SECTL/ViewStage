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
 *   6. 退出對照：兩窗格的批注**分別回存到各自對應的圖片**（onExit 第二參攜帶
 *      兩窗格快照，主線程合併進 sourceDataStore）；單圖視圖恢復活動窗格的
 *      圖片與批注；另一窗格不再丟棄——因此退出不再有「將丢失」確認。
 *
 * 與單圖路徑的關係（零影響論證）：
 *   - 本管理器不觸達主路徑 state / dom.canvasWrapper / 瓦片 / overlay / 手勢實例；
 *   - 單圖路徑在對照模式下只是被 compare-view 疊加遮蓋（旁路不拆除）；
 *   - 退出時調用注入的 onExit(activeSnapshot, allSnapshots)（allSnapshots =
 *     { left, right }）由主線程把**兩窗格**批注回存到對應圖片（sourceDataStore
 *     合併），並把活動窗格圖片/批注接回單圖路徑；主線程其餘代碼零改動。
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
 * @param {(paneId:'left'|'right') => Promise<(string|{src:string, meta:Object}|null)>} [options.openImage] 窗格文件選擇器（string=純 blob URL；{src, meta}=已建 imageList 條目）
 * @param {(dataUrl:string, filename:string) => void} [options.downloadPhoto]
 * @param {() => void} [options.onHistoryChange] 筆跡/活動窗格變化通知（主線程據此
 *        同步撤銷按鈕狀態：單圖歷史棧在對照模式不可用，按鈕需跟隨活動窗格 can_undo）
 * @param {(snapshot:Object, allSnapshots:{left:?Object, right:?Object}) => void|Promise<void>} [options.onExit] 退出回存+單圖恢復（活動窗格快照 + 兩窗格快照）
 * @param {number|() => number} [options.defaultViewScale] 窗格默認視圖縮放（主畫布默認縮放的倍數；函數型每次建窗格時求值）
 * @param {(meta:{imageIndex?:number, sourceId:?string}) => Array<Object>|null} [options.loadStrokesFor] 按來源元數據播種既有筆跡（返回深拷貝列表；null=無）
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
        penManager = null,
        readbackPng = null,
        exportImage = null,
        defaultViewScale = null,
        loadStrokesFor = null,
        createWebgpuBackend = null,
        onHistoryChange = null,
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
    let ratioApplied = false;
    let resizeTarget = null;
    let resizeHandler = null;
    let resizeTimer = null;
    let resizeFrameId = null;
    let lastResizeSignature = null;

    // ---------- DOM ----------

    function ensure_view() {
        if (view) return view;
        view = find_compare_dom(doc) || create_compare_view({ doc, container, t });
        return view;
    }

    // ---------- 窗格 ----------

    /**
     * 新會話窗格 DOM 權威重置：清 img src/onload/onerror 與窗格類。骨架靜態
     * 常駐（exit 只隱藏不刪節點），窗格復用同一 <img>；殘留會顯示為上次的圖
     * 或破損圖標（broken icon）。destroy 是第一道清理，這裡是進入時兜底。
     */
    function reset_pane_dom(v) {
        for (const side of [v.left, v.right]) {
            if (side.image) {
                side.image.onload = null;
                side.image.onerror = null;
                side.image.removeAttribute('src');
            }
            if (side.pane && side.pane.classList) {
                side.pane.classList.remove('compare-pane-has-image', 'compare-pane-camera');
            }
        }
    }

    function create_pane(id) {
        const v = ensure_view();
        const side = id === COMPARE_PANE_RIGHT ? v.right : v.left;
        return create_compare_pane({
            id,
            element: side.pane,
            root: v.root,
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
            penManager,
            readbackPng,
            exportImage,
            defaultViewScale: (typeof defaultViewScale === 'function')
                ? defaultViewScale()
                : (Number(defaultViewScale) || 1),
            createWebgpuBackend,
            onActivateRequest: () => set_active(id),
            onHistoryChange,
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

    /**
     * 播種窗格既有筆跡：meta.sourceId 匹配源記錄時，把該圖片在單圖模式的
     * strokeHistory（loadStrokesFor 已深拷貝）導入窗格，分屏內顯示分屏前筆跡。
     */
    function seed_pane_strokes(id, meta) {
        if (typeof loadStrokesFor !== 'function' || !panes[id]) return;
        const sid = meta && meta.sourceId;
        if (!sid) return;
        try {
            const strokes = loadStrokesFor(meta);
            if (Array.isArray(strokes) && strokes.length) panes[id].import_strokes(strokes);
        } catch (err) {
            (logger || console).warn(`[compare] 窗格 ${id} 播種既有筆跡失敗:`, err);
        }
    }

    function get_active_pane() {
        if (!activePaneId) return null;
        return panes[activePaneId] || null;
    }

    function prewarm_pane(pane) {
        if (!pane || pane.destroyed) return;
        if (typeof pane.get_scheduler === 'function') {
            Promise.resolve(pane.get_scheduler()).then(async (sched) => {
                if (!sched || pane.destroyed) return null;
                if (typeof sched.init === 'function') await sched.init().catch(() => false);
                if (typeof sched.prewarm === 'function') await sched.prewarm().catch(() => false);
                return sched;
            }).catch(() => null);
        }
        if (typeof pane.get_preview_stage === 'function') {
            Promise.resolve(pane.get_preview_stage()).then((stage) => {
                if (!stage || pane.destroyed) return false;
                if (typeof stage.prewarm !== 'function') return false;
                return stage.prewarm().catch(() => false);
            }).catch(() => false);
        }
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
        // 活动窗格切换 → 可撤销状态随新窗格变化，同步撤销按钮
        if (typeof onHistoryChange === 'function') {
            try { onHistoryChange(); } catch { /* 通知失敗忽略 */ }
        }
        prewarm_pane(p);
        return p;
    }

    // ---------- 佈局（分隔線） ----------

    function apply_ratio(next, source) {
        const nextRatio = clamp_split_ratio(next);
        const ratioChanged = nextRatio !== ratio;
        ratio = nextRatio;
        const v = ensure_view();
        // 樑式佈局：flex-basis 百分比（CSS 兜底亦為 50/50，此處保持與JS一致）。
        // 分隔線 flex:0 0 12px 額外佔位，兩窗格必須允許收縮（flexShrink=1）
        // 按 basis 比例吸收這 12px，否則總寬溢出右側被裁剪 12px。
        const pct = (value) => `${(value * 100).toFixed(4)}%`;
        let styleChanged = false;
        const setPaneStyle = (el, basis) => {
            if (!el || !el.style) return;
            if (el.style.flexBasis !== basis) { el.style.flexBasis = basis; styleChanged = true; }
            if (el.style.flexGrow !== '0') { el.style.flexGrow = '0'; styleChanged = true; }
            if (el.style.flexShrink !== '1') { el.style.flexShrink = '1'; styleChanged = true; }
        };
        setPaneStyle(v.left && v.left.pane, pct(ratio));
        setPaneStyle(v.right && v.right.pane, pct(1 - ratio));
        // 比例未變且樣式已應用（拖動 pointermove 每幀重複調用）：無布局變化，
        // 直接返回，避免無謂的 sync_layout
        if (ratioApplied && !ratioChanged && !styleChanged) return;
        ratioApplied = true;
        // 兩窗格視口都隨分隔線改變：各自在**同一幀、同步**重算覆蓋（畫布抵達
        // 分隔線時隨其平移；窗格超過畫布顯示尺寸時提升 scale）並刷新 wrapper
        // 補償變換。若延到下一幀 rAF 才補償，新佈局先上屏而補償仍是舊值，右側
        // 畫面會被整體偏移一幀再彈回，拖動時表現為抖動。拖動事件已由 splitter
        // 按 rAF 合幀，這裡再包一層 rAF 只會多引入一幀延遲。
        // 拖動中僅標記待更新，表面尺寸/DPR 與筆跡重繪留到拖動收尾 finish_resize()。
        const deferRender = source === 'drag';
        for (const paneId of COMPARE_PANES) {
            const pane = panes[paneId];
            if (!pane || typeof pane.sync_layout !== 'function') continue;
            pane.sync_layout(deferRender ? { deferRender: true } : undefined);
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
                // 拖動收尾：把拖動期間延後（deferRender）的表面尺寸/DPR 與筆跡
                // 重繪一次性提交（無待更新時 finish_resize 為空操作）。
                if (!dragging) {
                    for (const paneId of COMPARE_PANES) {
                        const pane = panes[paneId];
                        if (pane && typeof pane.finish_resize === 'function') pane.finish_resize();
                    }
                }
            },
        });
        return splitter;
    }

    // ---------- 窗口尺寸變化（縮放不變、夾緊平移對齊窗格，與主路徑一致） ----------

    function handle_window_resize(deferRender = false) {
        if (destroyed || !active) return;
        const cfg = getConfig() || {};
        const dimensions = [cfg.canvasW, cfg.canvasH];
        for (const paneId of COMPARE_PANES) {
            const element = panes[paneId] && panes[paneId].element;
            if (element && typeof element.getBoundingClientRect === 'function') {
                const rect = element.getBoundingClientRect();
                dimensions.push(rect.width, rect.height);
            } else {
                dimensions.push(0, 0);
            }
        }
        const signature = dimensions.join(':');
        if (signature === lastResizeSignature) {
            if (!deferRender) {
                for (const paneId of COMPARE_PANES) {
                    const pane = panes[paneId];
                    if (pane && typeof pane.finish_resize === 'function') pane.finish_resize();
                }
            }
            return;
        }
        lastResizeSignature = signature;
        for (const paneId of COMPARE_PANES) {
            const pane = panes[paneId];
            if (pane && typeof pane.handle_resize === 'function') {
                try { pane.handle_resize({ deferRender }); } catch { /* 单窗格失败不影响另一窗格 */ }
            }
        }
    }

    function attach_resize() {
        if (resizeHandler) return;
        const target = (doc && doc.defaultView)
            || (typeof window !== 'undefined' ? window : null);
        if (!target || typeof target.addEventListener !== 'function') return;
        resizeTarget = target;
        resizeHandler = () => {
            lastResizeSignature = null;
            if (splitter && typeof splitter.invalidate_rect === 'function') {
                splitter.invalidate_rect();
            }
            if (resizeFrameId === null) {
                if (typeof requestAnimationFrame === 'function') {
                    resizeFrameId = requestAnimationFrame(() => {
                        resizeFrameId = null;
                        handle_window_resize(true);
                    });
                } else {
                    handle_window_resize(true);
                }
            }
            // 主路径窗口 resize 防抖 150ms 后才更新 DRAW_CONFIG.screenW/H/canvasW/H，
            // 延迟补一次读取新配置（期间退出/销毁则忽略，定时器退出时清理）
            if (resizeTimer) clearTimeout(resizeTimer);
            resizeTimer = setTimeout(() => {
                resizeTimer = null;
                handle_window_resize();
            }, 200);
        };
        resizeTarget.addEventListener('resize', resizeHandler);
    }

    function detach_resize() {
        if (resizeTimer) {
            clearTimeout(resizeTimer);
            resizeTimer = null;
        }
        if (resizeFrameId !== null) {
            if (typeof cancelAnimationFrame === 'function') cancelAnimationFrame(resizeFrameId);
            resizeFrameId = null;
        }
        if (resizeTarget && resizeHandler && typeof resizeTarget.removeEventListener === 'function') {
            try { resizeTarget.removeEventListener('resize', resizeHandler); } catch { /* 替身容错 */ }
        }
        resizeTarget = null;
        resizeHandler = null;
        lastResizeSignature = null;
    }

    // ---------- 生命週期 ----------

    /**
     * 進入對照模式（幂等：已進入時僅刷新活動窗格/左圖）。
     * @param {Object} [params]
     * @param {string} [params.leftSrc] 左窗格圖片（缺省讀單圖當前圖片）
     * @param {Object|null} [params.leftMeta] 左圖來源元數據（{ imageIndex, sourceId }；退出回存用）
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
            // 新會話權威重置：兩窗格 img 清 src/error 狀態、has-image/camera 類摘除。
            // 上次退出 destroy 已清，但這裡不依賴上次退出——異常退出或任何路徑
            // 漏清都在此兜住，保證每次進入都與第一次打開一致（右窗格 enter 不
            // 加載圖片，殘留會直接顯示為上次的圖/破損圖標）。
            reset_pane_dom(v);
            (logger || console).log('[compare] 進入：窗格 DOM 已權威重置（殘留 img/類清空）');
            ensure_splitter();
            // 新會話不繼承上一次的分割位置：每次進入從默認比例開始
            ratio = SPLIT_DEFAULT_RATIO;
            splitter.set_ratio(ratio, 'enter');
            attach_resize();
        }
        const leftSrc = params.leftSrc || (getState() || {}).baseImageURL || null;
        if (leftSrc && panes.left) {
            panes.left.load_image(leftSrc, params.leftMeta || null);
            seed_pane_strokes(COMPARE_PANE_LEFT, params.leftMeta);
        }
        // 攝像頭批注不在此播種：批注屬於攝像頭畫面，窗格點「打開攝像頭」時
        // 由 open_camera_pane 從即時鏡像播種（未開攝像頭不顯示批注）。
        const wantActive = params.activePaneId === COMPARE_PANE_RIGHT ? COMPARE_PANE_RIGHT : COMPARE_PANE_LEFT;
        set_active(wantActive);
        // 兩窗格輸入/手勢就緒（各自實例）；GPU 預熱只分配給活動窗格，
        // 非活動窗格在首次繪製時按需初始化，避免空窗格提前建立預覽資源。
        for (const paneId of COMPARE_PANES) {
            const pane = panes[paneId];
            if (!pane) continue;
            if (!pane.input) pane.attach_input();
        }
        return { entered: true, activePaneId };
    }

    /**
     * 退出對照：收集兩窗格快照 → 銷燬兩窗格 → 隱藏視圖 → onExit(activeSnapshot,
     * { left, right })（await；主線程把兩窗格批注分別回存到對應圖片，並恢復活動
     * 窗格到單圖視圖）。两窗格批注都會回存、不再丢失，故無「將丢失」確認。
     * 幂等：未進入時為無操作。
     * @returns {Promise<{exited:boolean, cancelled:boolean}>}
     */
    async function exit() {
        if (destroyed || !active) return { exited: false, cancelled: false };
        detach_resize();
        // 銷燬前先收集兩窗格快照（快照內含 imageMeta，供主線程匹配 imageList 條目回存）
        const allSnapshots = {};
        for (const paneId of COMPARE_PANES) {
            const pane = panes[paneId];
            allSnapshots[paneId] = pane ? pane.snapshot() : null;
        }
        const snapshot = allSnapshots[activePaneId] || null;
        // 兩窗格全數銷燬：狀態已進快照交主線程回存/恢復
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
        ratioApplied = false;
        if (v) v.set_visible(false);
        if (typeof onExit === 'function' && snapshot) {
            // await：回存/單圖恢復完成後 exit 才 resolve（main.js 的退出封裝據此收回 blob URL）
            await onExit(snapshot, allSnapshots);
        }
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
     * 清空路由到活動窗格（橡皮清空滑块等全局「清空笔迹」入口在對照模式下
     * 必須被對照吸收——否則會清掉旁路中的單圖歷史、污染回存記錄）。
     * @returns {boolean} 是否已處理（對照模式下恆 true，除非無活動窗格）
     */
    function handle_clear() {
        if (destroyed || !active) return false;
        const pane = get_active_pane();
        if (!pane) return false;
        pane.clear_strokes();
        return true;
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
     * 打開某窗格圖片（右側窗格文件選擇器 / 左側重新打開 / 側邊欄拖入）。
     * @param {'left'|'right'} id
     * @param {string|null} src 直載 src（null → 走 openImage 文件選擇器）
     * @param {Object|null} [meta] 來源元數據（{ imageIndex, sourceId }；隨快照帶出供退出回存）
     * @returns {Promise<boolean>} 是否載入成功
     */
    async function load_pane_image(id, src, meta = null) {
        if (destroyed || !active || !panes[id]) return false;
        if (src) {
            panes[id].load_image(src, meta || null);
            seed_pane_strokes(id, meta);
            set_active(id);
            return true;
        }
        if (typeof openImage !== 'function') return false;
        const picked = await openImage(id);
        if (!picked) return false;
        // openImage 兼容兩種返回：string（純 blob URL，舊行為）或 { src, meta }
        // （主線程已把圖片加入 imageList，meta 帶 { imageIndex, sourceId }）
        const pickedSrc = (typeof picked === 'string') ? picked : ((picked && picked.src) || null);
        const pickedMeta = (picked && typeof picked === 'object') ? (picked.meta || null) : null;
        if (!pickedSrc) return false;
        // 存活複查：文件對話框掛起期間可能已退出/銷毀對照 → 過期 no-op
        // （此時返回 true 語義不准：窗格已不存在，加載並未發生）
        if (destroyed || !active || !panes[id]) return false;
        panes[id].load_image(pickedSrc, pickedMeta);
        seed_pane_strokes(id, pickedMeta);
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
        /**
         * 退出是否需要確認：恆 false。退出時兩窗格批注都會經 onExit 回存到
         * 對應圖片（不再丟棄非活動窗格），故不存在「退出後丢失」的確認場景。
         * 保留 getter 僅作 API 兼容。
         */
        get needs_exit_confirmation() { return false; },
        get destroyed() { return destroyed; },

        enter,
        exit,
        toggle,
        set_active,
        get_active_pane,
        route_stroke,
        handle_undo,
        handle_redo,
        handle_clear,
        handle_photo,
        load_pane_image,
        set_split_ratio(next) { apply_ratio(next, 'api'); },
        reset_split_ratio() { apply_ratio(SPLIT_DEFAULT_RATIO, 'reset'); },
        has_unsaved_changes,
        stats,
        destroy,
    };
}