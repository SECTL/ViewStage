/**
 * 對照窗格 —— 雙圖對照的「一屏一圖」單元
 *
 * 職責（每窗格一份，彼此完全隔離）：
 *   - 自身圖片層（<img>）與 wrapper（CSS transform 容器，transform-origin 0 0）；
 *   - 自身視圖狀態 view = { scale, canvasX, canvasY, canvasW, canvasH, dpr }；
 *   - 自身筆跡歷史（create_pane_history，撤銷/重做棧私有）；
 *   - 自身渲染後端調度器實例（create_render_backend_scheduler，惰性創建）
 *     ——容器指向本窗格 wrapper，getState/getStrokes 指向本窗格，與主路徑的
 *     調度器零共享（webgpu 優先、不可用自動 sticky 回退 canvas2d）；
 *   - 自身實時預覽 stage（create_preview_stage，惰性創建，space='canvas'，
 *     視圖約定與主窗口預覽橋一致：平移/縮放由 wrapper CSS transform 獨家承擔）；
 *   - 自身 Canvas2D 回退表面（窗格自帶 2D 畫布，由 stroke-renderer
 *     renderStrokesToContext 柵格化，不新建並行渲染算法）；
 *   - 自身 InputSource / 拖拽 / 捏合實例（只讀復用 gesture 模塊，每窗格各一份）。
 *
 * 與主路徑的關係：對照模式下主路徑 state / 渲染路徑旁路不拆除，退出時原樣恢復
 * （對調度由 compare/index.js 的 onExit 回調完成，本模塊不感知主路徑）。
 */

import { create_pane_history } from './compare-history.js';
import { ZoomWallDamper } from '../gesture/zoom-wall-damper.js';

/** 默認柵格化：舊算法全量復用（stroke-renderer，只讀依賴） */
async function _default_rasterize(ctx, strokes, options = {}) {
    const mod = await import('../canvas/stroke-renderer.js');
    return mod.renderStrokesToContext(ctx, strokes, options || {});
}

/** 默認調度器工廠：真實渲染後端調度器（每窗格一個實例） */
async function _default_scheduler_factory(opts) {
    const mod = await import('../canvas/render-backend/index.js');
    return mod.create_render_backend_scheduler(opts);
}

/** 默認預覽 stage 工廠：wgpu-annotation-layer 的 create_preview_stage */
async function _default_preview_factory(opts) {
    const mod = await import('../canvas/wgpu/wgpu-annotation-layer.js');
    return mod.create_preview_stage(opts);
}

/** 默認輸入源工廠：gesture 模塊 InputSource（只讀復用） */
function _default_input_factory(element) {
    // 同步路徑不可動態 import；管理器默認注入同步工廠（gesture 模塊在主線程
    // 已加載），此處僅在未注入時給出明確錯誤而非靜默失敗。
    throw new Error('compare-pane: 未注入 inputSourceFactory（主線程應傳入 gesture InputSource）');
}

/** 最小移動閾值（畫布座標平方），與主路徑 inputMove 的 1px 判定同語義 */
const MIN_SEGMENT_DIST_SQ = 1;

/**
 * 滾輪縮放 settle 防抖（ms）：與主路徑 main_handle_wheel 的 wheel_smooth_timer
 * 同窗口。縮放進行中僅 wrapper CSS transform 承擔視覺；停穩後才一次性更新
 * 回退表面 DPR / 同步調度器視圖 / 重柵格化筆跡（見 _finish_zoom）。
 */
const ZOOM_SETTLE_DEBOUNCE_MS = 150;

/**
 * 創建一個對照窗格。
 * @param {Object} options
 * @param {'left'|'right'} options.id 窗格標識
 * @param {HTMLElement} options.element 窗格根元素（高亮/隱藏容器）
 * @param {HTMLElement} [options.root] 對照視圖根（座標參考系；缺省退化为 element.parentNode / 0,0）
 * @param {HTMLElement} options.wrapper 筆觸容器（CSS transform 承擔平移/縮放）
 * @param {HTMLImageElement} options.image 圖片元素
 * @param {HTMLElement} [options.hint] 空窗格提示元素
 * @param {() => Object} [options.getConfig] 讀全局配置（畫筆參數全局面板共用）
 * @param {() => string} [options.getDrawMode] 讀當前工具（活動窗格共用全局工具）
 * @param {(key:string, params?:Object) => string} [options.t] i18n
 * @param {(opts:Object) => Object|Promise<Object>} [options.schedulerFactory]
 * @param {(opts:Object) => Object|Promise<Object>} [options.previewStageFactory]
 * @param {(element:HTMLElement) => Object} [options.inputSourceFactory]
 * @param {(input:Object) => Object} [options.createDragSource]
 * @param {(input:Object) => Object} [options.createPinchSource]
 * @param {(ctx:Object, strokes:Array, opts?:Object) => Promise<void>} [options.rasterizeStrokes]
 * @param {() => HTMLCanvasElement} [options.fallbackCanvasFactory]
 * @param {() => void} [options.onActivateRequest] 落筆時請求成為活動窗格
 * @param {() => void} [options.onHistoryChange] 筆跡變化通知（加筆/撤銷/重做/清空後；
 *        調度層據此同步撤銷按鈕狀態——單圖歷史棧在对照模式不可用）
 * @param {Object} [options.logger]
 * @returns {Object} 窗格句柄
 */
export function create_compare_pane(options = {}) {
    const {
        id,
        element = null,
        root = null,
        wrapper = null,
        image = null,
        hint = null,
        getConfig = () => ({}),
        getDrawMode = () => 'move',
        t = (k) => k,
        schedulerFactory = _default_scheduler_factory,
        previewStageFactory = _default_preview_factory,
        inputSourceFactory = _default_input_factory,
        createDragSource = null,
        createPinchSource = null,
        rasterizeStrokes = _default_rasterize,
        fallbackCanvasFactory = null,
        onActivateRequest = null,
        onHistoryChange = null,
        penManager = null,
        exportImage = null,
        readbackPng = null,
        defaultViewScale = 1,
        createWebgpuBackend = null,
        logger = console,
    } = options;

    /** 筆跡變化通知（异常不得影响窗格自身操作） */
    function _notify_history_change() {
        if (typeof onHistoryChange !== 'function') return;
        try { onHistoryChange(); } catch { /* 通知失敗忽略 */ }
    }

    /**
     * 對照視圖根元素：view.canvasX/canvasY 的座標參考系。
     * 分隔線拖動改窗格邊界（pane rect），wrapper 本地 transform 以
     * (view.canvasX/Y - paneOffset) 補償：窗格變窄時內容在 root 座標系中固定
     * 不動（只多裁切）；窗格變寬至畫布邊緣抵達分隔線時，sync_layout 會平移
     * 畫布讓內容隨分隔線一起移動（縮放不隨佈局變化，與主路徑 resize 行為一致）。
     */
    const rootElement = root || (element && element.parentNode) || null;

    /** 本窗格私有視圖狀態（與主路徑 state 零共享；canvasX/Y 為 root 座標） */
    const view = {
        scale: 1,
        canvasX: 0,
        canvasY: 0,
        canvasW: Number(getConfig().canvasW) || 1000,
        canvasH: Number(getConfig().canvasH) || 600,
        dpr: 1,
    };

    /** 本窗格私有筆跡歷史 */
    const history = create_pane_history();

    let scheduler = null;
    let schedulerPromise = null;
    let previewStage = null;
    let previewPromise = null;
    let input = null;
    let dragSource = null;
    let pinchSource = null;
    let fallbackCanvas = null;
    let fallbackCtx = null;
    let active = false;
    let destroyed = false;
    let savedCount = 0;          // 上次保存時的筆跡數（未保存判定基準）
    let seededFromRecord = false; // 本窗格會話是否從源記錄播種過既有筆跡（退出回存替換語義標記）
    let loadFailed = false;      // 最近一次圖片加載失敗（同 src 重試不被冪等跳過）
    let imageMeta = null;        // 圖片來源元數據（{ imageIndex, sourceId } 等；退出回存用）
    let strokePointerId = null;
    let currentStroke = null;
    let previewing = false;      // 本筆是否正由預覽 stage 承載
    let wheelTarget = null;      // 滾輪監聽目標（pane 根元素；缺省退化 wrapper）
    let uiEventBlocker = null;    // 窗格內按鈕 pointer/touch 捕獲攔截器（防 tap 點筆跡）
    let dragActive = false;      // 本次拖拽是否由本窗格接管
    let dragHasStart = false;    // 是否已記錄拖拽起點（顯式旗標，避免 0 值哨兵誤判）
    let dragStartX = 0;
    let dragStartY = 0;
    let pinchActive = false;     // 本窗格是否正在 pinch（防止與拖拽/筆畫疊加）
    let pinchStartScale = 1;
    let pinchStartX = 0;
    let pinchStartY = 0;
    let pinchStartMidCX = 0;     // V2：起始中點對應的畫布座標
    let pinchStartMidCY = 0;
    /** 每窗格獨立縮放邊界阻尼器（絕不與主路徑或對側窗格共享） */
    const zoomDamper = new ZoomWallDamper();
    let zooming = false;          // 縮放進行中（滾輪事件流未 settle；視覺僅由 CSS transform 承擔）
    let zoomSettleTimer = null;   // 滾輪 settle 防抖計時器（pinch 接管/銷燬時取消）
    let resizeRenderPending = false;
    let previewPendingItems = [];
    let previewSubmitRafId = null;

    // ---------- 內部：表面與變換 ----------

    /** 量測元素 rect（無 getBoundingClientRect 時退化 0 矩形） */
    function _rect_of(el) {
        if (el && typeof el.getBoundingClientRect === 'function') {
            const r = el.getBoundingClientRect();
            if (r) return r;
        }
        return { left: 0, top: 0, width: 0, height: 0 };
    }

    /** 對照視圖根 rect（root 座標原點） */
    function _root_rect() {
        return _rect_of(rootElement);
    }

    /** 窗格 rect（屏幕座標） */
    function _pane_rect() {
        return _rect_of(element);
    }

    /** 窗格左上角在 root 座標系中的偏移 */
    function _pane_offset() {
        const pr = _pane_rect();
        const rr = _root_rect();
        return {
            x: (Number(pr.left) || 0) - (Number(rr.left) || 0),
            y: (Number(pr.top) || 0) - (Number(rr.top) || 0),
        };
    }

    /**
     * 同步 wrapper CSS 盒尺寸為邏輯畫布尺寸（與主路徑 canvasWrapper 同約定）。
     * wrapper 子節點全為 position:absolute，若不顯式定尺寸會 shrink-to-fit 成
     * 0×0，配合 CSS contain:paint 把圖片/批注表面全部裁掉不可見。
     */
    function _sync_wrapper_size() {
        if (!wrapper || !wrapper.style) return;
        wrapper.style.width = view.canvasW + 'px';
        wrapper.style.height = view.canvasH + 'px';
    }

    /** 量測窗格視口尺寸（元素 rect 優先，退化到 clientWidth/Height 與配置/畫布默認） */
    function _pane_viewport() {
        const el = element;
        let vw = 0;
        let vh = 0;
        if (el && typeof el.getBoundingClientRect === 'function') {
            const r = el.getBoundingClientRect();
            if (r) {
                if (Number(r.width) > 0) vw = Number(r.width);
                if (Number(r.height) > 0) vh = Number(r.height);
            }
        }
        if (!(vw > 0) && el && Number(el.clientWidth) > 0) vw = Number(el.clientWidth);
        if (!(vh > 0) && el && Number(el.clientHeight) > 0) vh = Number(el.clientHeight);
        if (!(vw > 0)) {
            const cfg = getConfig() || {};
            const sw = Number(cfg.screenW) / 2;
            vw = (sw > 0) ? sw : (view.canvasW / 2);
        }
        if (!(vh > 0)) {
            const cfg = getConfig() || {};
            const sh = Number(cfg.screenH);
            vh = (sh > 0) ? sh : view.canvasH;
        }
        return { vw, vh };
    }

    /**
     * 視圖重置為「邏輯畫布 defaultViewScale 倍居中於本窗格」（座標空間不變，
     * 僅 wrapper 的 CSS transform 承擔縮放與居中平移）。
     * defaultViewScale 由主線程按「主畫布默認縮放的倍數」注入（當前 0.5）；
     * 窗格大於畫布顯示尺寸時允許留白（與主界面畫布居中於屏幕同構），窗格
     * 小於畫布顯示尺寸時居中即裁切、由夾緊保證畫布覆蓋窗格。
     */
    function _fit_view_to_pane() {
        const cw = Math.max(1, Number(view.canvasW) || 1);
        const ch = Math.max(1, Number(view.canvasH) || 1);
        const { vw, vh } = _pane_viewport();
        view.scale = Math.max(0.001, Number(defaultViewScale) || 1);
        if (!(vw > 0) || !(vh > 0)) {
            const fallbackOffset = _pane_offset();
            view.canvasX = fallbackOffset.x;
            view.canvasY = fallbackOffset.y;
            _apply_transform();
            return;
        }
        const offset = _pane_offset();
        // root 座標系：窗格內按 view.scale 居中（畫布顯示尺寸大於窗格時居中即裁切）
        view.canvasX = offset.x + (vw - cw * view.scale) / 2;
        view.canvasY = offset.y + (vh - ch * view.scale) / 2;
        _apply_transform();
    }

    function _create_fallback_canvas() {
        if (fallbackCanvas || !wrapper) return fallbackCanvas;
        if (typeof fallbackCanvasFactory === 'function') {
            fallbackCanvas = fallbackCanvasFactory();
        } else if (typeof document !== 'undefined' && typeof document.createElement === 'function') {
            fallbackCanvas = document.createElement('canvas');
            fallbackCanvas.className = 'compare-pane-canvas';
            fallbackCanvas.style.position = 'absolute';
            fallbackCanvas.style.left = '0px';
            fallbackCanvas.style.top = '0px';
            fallbackCanvas.style.pointerEvents = 'none';
        }
        if (fallbackCanvas && wrapper.appendChild) wrapper.appendChild(fallbackCanvas);
        _size_fallback_canvas();
        return fallbackCanvas;
    }

    /**
     * 回退表面目標 DPR —— 與主路徑同公式的量化版（tile-renderer._calc_target_dpr /
     * wgpu-integration.calc_annotation_dpr）：向上取整到 dprStep（缺省 0.25）整步，
     * 再夾在 [1, dprLimit]（保留本窗格既有上下限約束）。
     *
     * 向上取整保證 DPR 恆不低於理想值 scale×baseDpr，筆跡清晰度不回歸；量化保證
     * 縮放過程中位圖尺寸只在跨步時更新——canvas.width/height 賦值會清空整個位圖
     * （隨後必須全量重柵格化所有筆跡），連續 DPR 下滾輪/捏合幾乎每個事件都要
     * 重寫位圖並全量重柵格化，是對照模式縮放卡頓的主要來源。
     */
    function _calc_fallback_dpr(scale) {
        const cfg = getConfig() || {};
        const base = (typeof cfg.baseDpr === 'number' && cfg.baseDpr > 0) ? cfg.baseDpr : 1;
        const limit = Number(cfg.dprLimit) > 0 ? Number(cfg.dprLimit) : 2;
        const step = (Number(cfg.dprStep) > 0) ? Number(cfg.dprStep) : 0.25;
        let dpr = (Number.isFinite(scale) ? Number(scale) : 1) * base;
        dpr = Math.ceil(dpr / step) * step;
        return Math.min(Math.max(dpr, 1), limit);
    }

    function _size_fallback_canvas() {
        if (!fallbackCanvas) return;
        const nextDpr = _calc_fallback_dpr(view.scale);
        const nextW = Math.max(1, Math.round(view.canvasW * nextDpr));
        const nextH = Math.max(1, Math.round(view.canvasH * nextDpr));
        const changed = nextDpr !== view.dpr
            || fallbackCanvas.width !== nextW
            || fallbackCanvas.height !== nextH;
        view.dpr = nextDpr;
        // 僅在像素尺寸/dpr 實際變化時重寫 width/height：賦值會清空整個位圖，
        // wheel/pinch 在 dpr 未變時不應無謂清空回退畫布
        if (changed) {
            fallbackCanvas.width = nextW;
            fallbackCanvas.height = nextH;
        }
        _sync_fallback_canvas_css_size();
        fallbackCtx = (typeof fallbackCanvas.getContext === 'function')
            ? fallbackCanvas.getContext('2d') : null;
    }

    function _sync_fallback_canvas_css_size() {
        if (!fallbackCanvas || !fallbackCanvas.style) return;
        const cssW = view.canvasW + 'px';
        const cssH = view.canvasH + 'px';
        if (fallbackCanvas.style.width !== cssW) fallbackCanvas.style.width = cssW;
        if (fallbackCanvas.style.height !== cssH) fallbackCanvas.style.height = cssH;
    }

    /**
     * 平移/縮放由 wrapper CSS transform 獨家承擔（視圖約定，見文件頭）。
     * view.canvasX/Y 是 root 座標；wrapper 位於 pane 內，本地 translate 需減去
     * 窗格相對 root 的偏移，使內容在屏幕/root 座標系中的位置保持不變。
     */
    function _apply_transform() {
        if (!wrapper || !wrapper.style) return;
        const offset = _pane_offset();
        const localX = view.canvasX - offset.x;
        const localY = view.canvasY - offset.y;
        const transform = `translate3d(${localX}px, ${localY}px, 0) scale(${view.scale})`;
        if (wrapper.style.transform !== transform) {
            wrapper.style.transform = transform;
        }
    }

    /**
     * 佈局變化（如分隔線拖動改變窗格邊界）後同步本窗格：
     *   1) 縮放不隨佈局變化（與主路徑一致：resize 不改 scale）；僅夾緊平移——
     *      畫布顯示尺寸 ≥ 窗格時貼邊跟隨分隔線移動；窗格大於畫布顯示尺寸時
     *      重新居中（夾緊範圍倒置退化為居中，與主路徑 resize 行為同構）。
     *   2) 只刷新 wrapper 補償變換；不重新 fit 未越界的縮放/平移。
     * @param {{deferRender?: boolean}} [options] deferRender=true 時僅標記待更新，
     *   表面尺寸/DPR 與筆跡重繪由拖動收尾的 finish_resize() 一次性完成。
     */
    function sync_layout(options = {}) {
        if (destroyed) return;
        const beforeScale = view.scale;
        const beforeX = view.canvasX;
        const beforeY = view.canvasY;
        const { vw, vh } = _pane_viewport();
        if (vw > 0 && vh > 0) {
            // 縮放不隨佈局變化（與主路徑一致）：僅夾緊平移——畫布 ≥ 窗格時貼邊
            // 隨分隔線移動；窗格大於畫布顯示尺寸時夾緊範圍倒置退化為重新居中
            _clamp_view_to_pane();
        }
        _apply_transform();
        const changed = view.scale !== beforeScale
            || view.canvasX !== beforeX
            || view.canvasY !== beforeY;
        if (!changed) return;
        if (options.deferRender === true) {
            // 仅平移（画布随分隔线移动）无需重建表面/重绘：canvas 坐标空间渲染
            // 由 wrapper transform 独家承担位移；只有 scale 变化才影响 dpr/笔迹精度。
            if (view.scale !== beforeScale) resizeRenderPending = true;
            return;
        }
        resizeRenderPending = false;
        _size_fallback_canvas();
        _sync_view();
        schedule_render();
    }

    /**
     * 縮放上下限（與主路徑同款）。
     * 下限 = config.minScale：視圖基準為 1x 居中，窗格允許留白（與主界面
     * 畫布居中於屏幕同構），不再以 cover 為硬下限。上限對齊主路徑
     * maxScaleImage，保留 cfg.maxScale 回退。
     */
    function _zoom_bounds() {
        const cfg = getConfig() || {};
        const min = Math.max(0.001, Number(cfg.minScale) || 0.5);
        const cfgMax = Number(cfg.maxScaleImage) || Number(cfg.maxScale) || 4;
        const max = Math.max(min, cfgMax);
        return { min, max };
    }

    /**
     * 把 view.canvasX/Y 夾在「畫布仍然完全覆蓋窗格」的範圍內：
     * sw = cw*scale、sh = ch*scale，在 root 座標系中
     *   canvasX ∈ [off.x + vw - sw, off.x]，canvasY ∈ [off.y + vh - sh, off.y]。
     * 若因尚未重新 fit 導致 sw < vw（範圍倒置），退化為居中而不產生 NaN/反向夾緊。
     * 注意：僅在縮放/平移後調用；分隔線拖動 sync_layout() / resize 的
     * handle_resize() 也經由本函數夾緊（範圍倒置時退化為居中）。
     */
    function _clamp_view_to_pane() {
        const cw = Math.max(1, Number(view.canvasW) || 1);
        const ch = Math.max(1, Number(view.canvasH) || 1);
        const scale = Math.max(0.001, Number(view.scale) || 1);
        const { vw, vh } = _pane_viewport();
        if (!(vw > 0) || !(vh > 0)) return;
        const off = _pane_offset();
        const sw = cw * scale;
        const sh = ch * scale;
        const minX = off.x + vw - sw;
        const maxX = off.x;
        const minY = off.y + vh - sh;
        const maxY = off.y;
        if (!Number.isFinite(view.canvasX)) {
            view.canvasX = minX <= maxX ? (minX + maxX) / 2 : off.x + (vw - sw) / 2;
        } else if (minX <= maxX) {
            view.canvasX = Math.min(Math.max(view.canvasX, minX), maxX);
        } else {
            view.canvasX = off.x + (vw - sw) / 2;
        }
        if (!Number.isFinite(view.canvasY)) {
            view.canvasY = minY <= maxY ? (minY + maxY) / 2 : off.y + (vh - sh) / 2;
        } else if (minY <= maxY) {
            view.canvasY = Math.min(Math.max(view.canvasY, minY), maxY);
        } else {
            view.canvasY = off.y + (vh - sh) / 2;
        }
    }

    /**
     * 窗口/窗格尺寸變化（或配置畫布尺寸變化）後重新對齊本窗格：
     * 讀取最新 config 畫布尺寸 → 同步 wrapper 盒尺寸 → 重排圖片 →
     * 縮放不變，僅夾緊平移（畫布 ≥ 窗格時貼邊、窗格大於畫布時居中），
     * 最後刷新 transform。連續 resize 時可延後表面尺寸更新與筆跡
     * 重繪，待管理器防抖收尾時調用 finish_resize() 一次性完成。
     * 不觸碰對側窗格與單圖主路徑 state。
     * @param {{deferRender?: boolean}} [options]
     */
    function handle_resize(options = {}) {
        if (destroyed) return;
        const cfg = getConfig() || {};
        const nextW = Number(cfg.canvasW);
        const nextH = Number(cfg.canvasH);
        let canvasChanged = false;
        if (nextW > 0 && nextW !== view.canvasW) { view.canvasW = nextW; canvasChanged = true; }
        if (nextH > 0 && nextH !== view.canvasH) { view.canvasH = nextH; canvasChanged = true; }
        if (canvasChanged) _sync_wrapper_size();
        const { vw, vh } = _pane_viewport();
        if (vw > 0 && vh > 0) {
            // 縮放不隨佈局變化（與主路徑一致）：僅夾緊平移——畫布 ≥ 窗格時貼邊
            // 隨分隔線移動；窗格大於畫布顯示尺寸時夾緊範圍倒置退化為重新居中
            _clamp_view_to_pane();
        }
        _layout_image();
        _apply_transform();
        if (options.deferRender === true) {
            _sync_fallback_canvas_css_size();
            resizeRenderPending = true;
            return;
        }
        resizeRenderPending = false;
        _size_fallback_canvas();
        _sync_view();
        schedule_render();
    }

    function finish_resize() {
        if (destroyed || !resizeRenderPending) return;
        resizeRenderPending = false;
        _size_fallback_canvas();
        _sync_view();
        schedule_render();
    }

    // ---------- 內部：調度器 / 預覽 stage（每窗格獨立實例，惰性創建） ----------

    function get_scheduler() {
        if (destroyed) return Promise.resolve(null);
        if (!schedulerPromise) {
            const opts = {
                container: () => wrapper,
                getConfig,
                getState: () => view,
                getStrokes: () => history.strokes,
                hooks: {
                    // Canvas2D 路徑：本窗格筆跡柵格化到窗格自帶 2D 畫布
                    // （復用 stroke-renderer 舊算法，不新建並行渲染算法）
                    renderAllStrokes: (bounds) => rasterize_own_surface(history.strokes, bounds),
                    updateTileDpr: () => { _size_fallback_canvas(); },
                    updateOverlayDpr: () => { _size_fallback_canvas(); },
                    onFallback: () => { _size_fallback_canvas(); rasterize_own_surface(history.strokes); },
                },
            };
            if (typeof exportImage === 'function') opts.exportImage = exportImage;
            if (typeof readbackPng === 'function') opts.readbackPng = readbackPng;
            if (typeof createWebgpuBackend === 'function') opts.createWebgpuBackend = createWebgpuBackend;
            schedulerPromise = Promise.resolve(schedulerFactory(opts))
                .then((inst) => { scheduler = inst; return inst; })
                .catch((err) => {
                    schedulerPromise = null;
                    throw err;
                });
        }
        return schedulerPromise;
    }

    function get_preview_stage() {
        if (destroyed) return Promise.resolve(null);
        if (!previewPromise) {
            const opts = {
                container: () => wrapper,
                getConfig,
                getState: () => view,
                getStrokes: () => history.strokes,
                // 視圖約定：預覽畫布與窗格 wrapper 同在 CSS transform 容器內，
                // 平移/縮放由 transform 獨家承擔，著色器按畫布座標系輸出
                space: 'canvas',
                // 預覽表面只覆蓋本窗格可見畫布區域（高縮放下保持螢幕級清晰度）
                getViewportRect: () => {
                    const off = _pane_offset();
                    const { vw, vh } = _pane_viewport();
                    const s = Math.max(0.001, Number(view.scale) || 1);
                    return {
                        x: (off.x - view.canvasX) / s,
                        y: (off.y - view.canvasY) / s,
                        w: vw / s,
                        h: vh / s,
                    };
                },
                hooks: { onInactive: () => { previewing = false; } },
            };
            previewPromise = Promise.resolve(previewStageFactory(opts))
                .then((inst) => { previewStage = inst; return inst; })
                .catch((err) => {
                    previewPromise = null;
                    throw err;
                });
        }
        return previewPromise;
    }

    /** 把筆跡柵格化到窗格自帶 2D 畫布（Canvas2D 回退路徑 / 回退補繪） */
    async function rasterize_own_surface(strokes, _bounds) {
        const list = Array.isArray(strokes) ? strokes : [];
        if (list.length === 0) {
            if (fallbackCtx && fallbackCanvas) {
                fallbackCtx.setTransform(view.dpr, 0, 0, view.dpr, 0, 0);
                fallbackCtx.clearRect(0, 0, view.canvasW, view.canvasH);
            }
            return false;
        }
        _create_fallback_canvas();
        if (!fallbackCtx) return false;
        fallbackCtx.setTransform(view.dpr, 0, 0, view.dpr, 0, 0);
        fallbackCtx.clearRect(0, 0, view.canvasW, view.canvasH);
        await rasterizeStrokes(fallbackCtx, list, { penManager });
        return true;
    }

    // ---------- 筆跡入口（活動窗格路由） ----------

    /**
     * 播種既有筆跡（進對照時由調度層調用）：把該圖片在單圖模式的筆跡
     * （主線程已深拷貝的 strokeHistory）導入本窗格歷史，窗格內顯示分屏前筆跡。
     * 播種後 seededFromRecord=true——退出回存時快照筆跡=播種+新增的全量列表，
     * 主線程按「替換」語義合併（而非追加），避免舊筆跡重複。
     * @param {Array<Object>} strokes 既有筆跡列表（與主路徑 strokeHistory 同形）
     */
    /** 視圖重置為 defaultViewScale 倍居中（攝像頭窗格進入模式時由主線程調用：
     *  空窗格的 wrapper 變換可能停留在陳舊值，與畫布座標擺位的鏡像視頻對不上） */
    function fit_view() {
        if (destroyed) return;
        _fit_view_to_pane();
        schedule_render();
    }

    function import_strokes(strokes) {
        if (destroyed || !Array.isArray(strokes)) return 0;
        let count = 0;
        for (const stroke of strokes) {
            if (!stroke) continue;
            history.push(stroke);
            count += 1;
        }
        if (count > 0) {
            seededFromRecord = true;
            schedule_render();
            _notify_history_change();
        }
        return count;
    }

    /**
     * 追加一筆到本窗格歷史（由調度層 route_stroke 調用；對側窗口不可達）。
     * @param {Object} stroke 與主路徑 strokeHistory 同形
     */
    function add_stroke(stroke) {
        if (destroyed || !stroke) return null;
        const pushed = history.push(stroke);
        schedule_render();
        _notify_history_change();
        return pushed;
    }

    /** 撤銷/重做：只動本窗格棧 */
    function undo() {
        if (destroyed) return null;
        const stroke = history.undo();
        if (stroke) {
            schedule_render();
            _notify_history_change();
        }
        return stroke;
    }

    function redo() {
        if (destroyed) return null;
        const stroke = history.redo();
        if (stroke) {
            schedule_render();
            _notify_history_change();
        }
        return stroke;
    }

    function clear_strokes() {
        if (destroyed) return;
        history.clear();
        // 清空即不再有播種內容：重置替換語義標記（殘留 true 會讓之後的回存
        // 以「替換」處理非全量列表，吞掉源記錄既有批注）
        seededFromRecord = false;
        schedule_render();
        _notify_history_change();
    }

    /**
     * 渲染調度：異步、**按幀合併**（一幀最多一次渲染，幀內多次調用共享同一幀，
     * 以最近一次的視圖為準）。rAF 為幀界；無 rAF 環境（Node 測試）退化為微任務
     * 合併（舊版語義）。配合縮放 settle：滾輪/捏合期間不觸發渲染，高頻筆劃段
     * （Canvas2D 預覽不可用時的逐段 schedule_render）同幀也只全量重柵格化一次。
     */
    let renderPending = false;
    let renderRafId = null;
    function schedule_render() {
        if (destroyed || renderPending) return;
        renderPending = true;
        const onFailure = (err) => {
            if (logger && typeof logger.warn === 'function') {
                logger.warn(`[compare] 窗格 ${id} 渲染失敗：`, err);
            }
        };
        if (typeof requestAnimationFrame === 'function') {
            renderRafId = requestAnimationFrame(() => {
                renderRafId = null;
                renderPending = false;
                render_strokes().catch(onFailure);
            });
        } else {
            Promise.resolve().then(() => {
                renderPending = false;
                return render_strokes();
            }).catch(onFailure);
        }
    }

    /**
     * 全量渲染本窗格筆跡（走自身調度器；含正在進行的預覽筆）。
     * @returns {Promise<boolean>}
     */
    async function render_strokes() {
        if (destroyed) return false;
        const sched = await get_scheduler().catch(() => null);
        if (!sched) return false;
        const list = currentStroke
            ? history.strokes.concat([currentStroke])
            : history.strokes;
        await sched.init().catch(() => false);
        return sched.render_strokes(list, {
            canvasX: view.canvasX,
            canvasY: view.canvasY,
            scale: view.scale,
            space: 'canvas',
        });
    }

    /**
     * 導出本窗格筆跡 PNG（拍照合成 / 歷史復用）。
     * @returns {Promise<string|null>}
     */
    async function export_image(opts = {}) {
        if (destroyed) return null;
        const sched = await get_scheduler().catch(() => null);
        if (!sched) return null;
        return sched.export_image(opts);
    }

    // ---------- 圖片層 ----------

    function has_image() {
        return !!(image && image.src && !loadFailed);
    }

    /** src 摘要（日誌用；blob/data URL 可能極長，截斷可讀） */
    function _src_digest(src) {
        const s = String(src == null ? '' : src);
        return s.length > 96 ? `${s.slice(0, 96)}…` : s;
    }

    /**
     * 加載窗格圖片。
     *
     * 語義（重新打開 = 全新開始）：
     *   - 同步部分清空舊狀態：筆跡歷史 / 視圖（scale/canvasX/canvasY 恢復構造初值）/
     *     未保存基準（savedCount）/ 回退畫布像素——否則舊筆跡殘留蓋新圖、視圖不重置、
     *     needs_save 基準錯亂（退出確認誤報）；
     *   - has-image class 仍提前加（成功路徑閃爍最小化）；加載失敗（onerror：blob 失效/
     *     文件損壞）移除之 → hint 恢復、窗格空白、可重新拖入/點開；
     *   - 冪等：同 src 且已有圖 → 直接 return（避免重複清空重繪）；加載失敗後同 src
     *     重試不被冪等跳過（重新嘗試加載）。
     *
     * meta（可選）：圖片來源元數據（如 { imageIndex, sourceId }），僅存儲轉發
     * （快照經 snapshot() 帶出，退出回存時 main.js 用它匹配 side imageList 條目）；
     * 同 src 冪等分支也更新 meta（來源信息可能後到）。
     * @param {string} src
     * @param {Object|null} [meta]
     */
    function load_image(src, meta = null) {
        if (destroyed || !image || !src) return;
        // 冪等：image.src 為絕對化屬性，字符串相等比較即可（meta 仍刷新）
        if (has_image() && image.src === src && !loadFailed) {
            imageMeta = meta ? Object.assign({}, meta) : null;
            return;
        }
        // ---------- 同步清空舊狀態（重新打開語義） ----------
        history.clear();
        savedCount = 0;
        seededFromRecord = false;
        loadFailed = false;
        imageMeta = meta ? Object.assign({}, meta) : null;
        _notify_history_change();   // 换图清空笔迹：撤销按钮状态需同步
        _sync_wrapper_size();
        // 視圖重置為主路徑同款 1x 居中（canvasW/canvasH/dpr 來自配置，不動）
        _fit_view_to_pane();
        // 回退表面清空：復用既有收口點——canvas2d 路徑 rasterize_own_surface([]) 同步清
        // 本窗格 2D 畫布；wgpu 路徑經 schedule_render → render_all(空) → teardown。
        rasterize_own_surface([]);
        schedule_render();
        // 加載失敗：移除 has-image（hint 恢復），窗格空白可重試；其餘狀態不再改動
        // （history 已清、view 已重置——失敗即「空白窗格」語義）
        image.onerror = () => {
            loadFailed = true;
            // src 一并摘除：不清的话 img 停留在 error 状态，Chromium 会在窗格
            // 左上角渲染破损图片图标（hint 已恢复但 broken icon 挂屏，很难看）。
            // 清空后窗格完全空白，语义与「空白窗格」一致（destroy 同款清理）。
            image.onload = null;
            image.onerror = null;
            image.removeAttribute('src');
            if (element && element.classList) {
                element.classList.remove('compare-pane-has-image');
            }
            if (logger && typeof logger.warn === 'function') {
                logger.warn(`[compare] 窗格 ${id} 圖片加載失敗：${_src_digest(src)}`);
            }
        };
        // 加載完成後重新佈局（與主路徑主圖一致）並重繪筆跡
        image.onload = () => {
            _layout_image();
            render_strokes().catch(() => false);
        };
        // ---------- 換圖（先掛 handler 再賦 src，避免緩存/同步 onerror 競態） ----------
        image.src = src;
        // 空窗格提示隨圖片到/離場（.compare-pane-has-image）
        if (element && element.classList) {
            element.classList.add('compare-pane-has-image');
        }
        if (image.complete && image.naturalWidth) {
            _layout_image();
            render_strokes().catch(() => false);
        }
    }

    /**
     * 圖片擺放：與單圖主路徑 main_render_image_centered 同公式（畫布座標系）。
     *   baseW = screenW（screenH 同理）
     *   圖片 contain 適配 baseW×baseH，再居中放入邏輯畫布 canvasW×canvasH。
     * 測試/無 screenW/H 配置時回退 canvasW/H（舊 fixture 仍可運行）。
     * 這樣退出對照恢復單圖時圖片座標/大小與主路徑一致，批注不會錯位。
     */
    function _layout_image() {
        if (!image || !image.naturalWidth || !image.naturalHeight) return;
        const cfg = getConfig() || {};
        const screenW = Number(cfg.screenW) > 0 ? Number(cfg.screenW) : view.canvasW;
        const screenH = Number(cfg.screenH) > 0 ? Number(cfg.screenH) : view.canvasH;
        const baseW = screenW;
        const baseH = screenH;
        const safeBaseW = Math.max(1, baseW);
        const safeBaseH = Math.max(1, baseH);
        const imgRatio = image.naturalWidth / image.naturalHeight;
        const baseRatio = safeBaseW / safeBaseH;
        let drawW;
        let drawH;
        if (imgRatio > baseRatio) {
            drawW = safeBaseW;
            drawH = safeBaseW / imgRatio;
        } else {
            drawH = safeBaseH;
            drawW = safeBaseH * imgRatio;
        }
        const w = Math.round(drawW);
        const h = Math.round(drawH);
        image.style.left = `${Math.round((view.canvasW - w) / 2)}px`;
        image.style.top = `${Math.round((view.canvasH - h) / 2)}px`;
        image.style.width = `${w}px`;
        image.style.height = `${h}px`;
    }

    /** 圖片在畫布座標系中的擺放（拍照合成讀取，與主路徑 imageElement.style 同語義） */
    function image_rect() {
        const left = image && image.style ? parseFloat(image.style.left) || 0 : 0;
        const top = image && image.style ? parseFloat(image.style.top) || 0 : 0;
        const width = image && image.style ? parseFloat(image.style.width) || view.canvasW : view.canvasW;
        const height = image && image.style ? parseFloat(image.style.height) || view.canvasH : view.canvasH;
        return { left, top, width, height };
    }

    // ---------- 活動窗格 ----------

    function set_active(next) {
        if (destroyed || active === next) return;
        active = next;
        if (element && element.classList) {
            element.classList.toggle('compare-pane-active', active);
        }
    }

    // ---------- 輸入 / 手勢（每窗格獨立實例） ----------

    /**
     * client → 邏輯畫布座標。即時讀取 wrapper rect 與當前 view.scale：
     * 筆畫進行中若 wheel 改變視圖，後續落點仍與當前視圖一致（不依賴起始快照）。
     */
    function _to_canvas(clientX, clientY) {
        const rect = (wrapper && typeof wrapper.getBoundingClientRect === 'function')
            ? wrapper.getBoundingClientRect() : { left: 0, top: 0 };
        const inv = 1 / Math.max(0.001, view.scale);
        return {
            x: (Number(clientX) - (Number(rect.left) || 0)) * inv,
            y: (Number(clientY) - (Number(rect.top) || 0)) * inv,
        };
    }

    /** 落點是否在邏輯畫布範圍 [0, canvasW] × [0, canvasH] 內（安全網；邊界留極小容差） */
    function _in_canvas(p) {
        if (!p || !Number.isFinite(p.x) || !Number.isFinite(p.y)) return false;
        const eps = 0.01;
        return p.x >= -eps && p.y >= -eps
            && p.x <= view.canvasW + eps && p.y <= view.canvasH + eps;
    }

    /** 本窗格當前活動指針數（測試替身無 activeCount 時按 0 處理） */
    function _active_count() {
        if (!input) return 0;
        const n = Number(input.activeCount);
        return Number.isFinite(n) ? n : 0;
    }

    function _stroke_item(x0, y0, x1, y1) {
        const cfg = getConfig();
        const isErase = getDrawMode() === 'eraser';
        return {
            type: isErase ? 'erase' : 'draw',
            fromX: x0, fromY: y0, toX: x1, toY: y1,
            color: cfg.penColor,
            lineWidth: isErase ? (cfg.eraserSize || 15) : (cfg.penWidth || 5),
        };
    }

    async function _flush_preview_items() {
        previewSubmitRafId = null;
        if (!previewing || !previewStage || previewStage.destroyed || previewStage.unavailable) return;
        if (previewPendingItems.length === 0) return;
        const items = previewPendingItems;
        previewPendingItems = [];
        try {
            const ok = await previewStage.submit_segments(items);
            if (!ok) {
                previewing = false;
                schedule_render();
            }
        } catch {
            previewing = false;
            schedule_render();
        }
    }

    function _schedule_preview_submit() {
        if (!previewing) return;
        if (previewSubmitRafId !== null) return;
        if (typeof requestAnimationFrame === 'function') {
            previewSubmitRafId = requestAnimationFrame(() => {
                previewSubmitRafId = null;
                _flush_preview_items().catch(() => { previewing = false; });
            });
        } else {
            Promise.resolve().then(() => _flush_preview_items().catch(() => { previewing = false; }));
        }
    }

    async function _begin_stroke(clientX, clientY) {
        // 落筆即成為活動窗格（調度層接管高亮與路由）
        if (typeof onActivateRequest === 'function') onActivateRequest();
        if (getDrawMode() === 'move') return;
        const p = _to_canvas(clientX, clientY);
        // 畫布外落筆（letterbox 空白 / 縮放平移露出區域）忽略，不產生不可見筆跡
        if (!_in_canvas(p)) return;
        const cfg = getConfig();
        const isErase = getDrawMode() === 'eraser';
        currentStroke = {
            type: isErase ? 'erase' : 'draw',
            color: cfg.penColor,
            lineWidth: isErase ? (cfg.eraserSize || 15) : (cfg.penWidth || 5),
            points: [{ fromX: p.x, fromY: p.y, toX: p.x, toY: p.y }],
            storedWidths: [isErase ? (cfg.eraserSize || 15) : (cfg.penWidth || 5)],
        };
        // 預覽 stage（WebGPU 接管時走到；不可用時隨後續全量渲染兜底）
        try {
            const stage = await get_preview_stage();
            if (stage && !stage.destroyed && !stage.unavailable) {
                const ok = await stage.begin(history.strokes);
                previewing = !!ok;
            }
        } catch { previewing = false; }
        schedule_render();
    }

    async function _move_stroke(clientX, clientY) {
        if (!currentStroke) return;
        const p = _to_canvas(clientX, clientY);
        const last = currentStroke.points[currentStroke.points.length - 1];
        const dx = p.x - last.toX;
        const dy = p.y - last.toY;
        if (dx * dx + dy * dy <= MIN_SEGMENT_DIST_SQ) return;
        const item = _stroke_item(last.toX, last.toY, p.x, p.y);
        currentStroke.points.push({ fromX: item.fromX, fromY: item.fromY, toX: item.toX, toY: item.toY });
        currentStroke.storedWidths.push(item.lineWidth);
        if (previewing && previewStage && !previewStage.destroyed && !previewStage.unavailable) {
            previewPendingItems.push(item);
            _schedule_preview_submit();
            return;
        }
        schedule_render();
    }

    async function _end_stroke(clientX, clientY) {
        if (!currentStroke) return;
        const hasPos = Number.isFinite(Number(clientX)) && Number.isFinite(Number(clientY));
        let item = null;
        if (hasPos) {
            const p = _to_canvas(clientX, clientY);
            const last = currentStroke.points[currentStroke.points.length - 1];
            item = _stroke_item(last.toX, last.toY, p.x, p.y);
        }
        // 先落历史（真值最早確定），再收尾預覽表面，最後全量重繪
        const stroke = currentStroke;
        currentStroke = null;
        history.push(stroke);
        if (previewing && previewStage && !previewStage.destroyed && !previewStage.unavailable) {
            if (previewSubmitRafId !== null && typeof cancelAnimationFrame === 'function') {
                cancelAnimationFrame(previewSubmitRafId);
                previewSubmitRafId = null;
            }
            await _flush_preview_items();
            try { await previewStage.end(item ? [item] : []); } catch { /* 全量渲染兜底 */ }
            previewing = false;
        }
        await render_strokes();
    }

    function _on_down(ev) {
        if (destroyed) return;
        const e = ev.originEvent || ev;
        const pos = ev.position || { x: (e && e.clientX) || 0, y: (e && e.clientY) || 0 };
        // 已有進行中筆畫或第二指落下：不得覆寫舊筆畫（第二指交給 pinch）
        if (currentStroke || _active_count() >= 2) return;
        if (getDrawMode() === 'move') {
            _begin_stroke(pos.x, pos.y).catch(() => false);
            return;
        }
        // 畫布外落筆忽略（不切換活動窗格、不記 pointerId、不開筆）
        if (!_in_canvas(_to_canvas(pos.x, pos.y))) return;
        strokePointerId = ev.id;
        _begin_stroke(pos.x, pos.y).catch(() => false);
    }

    function _on_move(ev) {
        if (destroyed) return;
        const pos = ev.position || {};
        if (currentStroke && strokePointerId !== null && ev.id !== strokePointerId) return;
        _move_stroke(pos.x, pos.y).catch(() => false);
    }

    function _on_up(ev) {
        if (destroyed) return;
        // 僅當前筆畫所屬指針抬起才結束筆畫；其它指針抬起不影響
        if (strokePointerId === null || ev.id !== strokePointerId) return;
        const pos = ev.position || {};
        _end_stroke(pos.x, pos.y).catch(() => false);
        strokePointerId = null;
    }

    /**
     * 是否為 PinchZoomSourceV2（增量語義）：V2 具備 setPointerFilter/setDeadBand 等
     * 注入面（V1 沒有），或用構造名兜底。無標記的簡單替身按 V1 累積語義處理。
     */
    function _is_pinch_v2(src) {
        if (!src) return false;
        if (typeof src.setPointerFilter === 'function' || typeof src.setDeadBand === 'function') return true;
        const name = src.constructor && src.constructor.name;
        return name === 'PinchZoomSourceV2';
    }

    // ---------- 內部：縮放 settle（滾輪延後 / pinch 收尾共用收口） ----------

    /** 取消滾輪 settle 防抖（pinch 接管縮放、銷燬時調用） */
    function _cancel_zoom_settle() {
        if (zoomSettleTimer !== null) {
            clearTimeout(zoomSettleTimer);
            zoomSettleTimer = null;
        }
    }

    /**
     * 縮放收尾（settle）：縮放進行中僅 wrapper CSS transform 承擔視覺（主路徑
     * state.isZooming 同語義）；停穩後才一次性更新回退表面（量化 DPR，僅跨步才
     * 重寫位圖）→ 同步調度器視圖（WebGPU 按量化 DPR 去重，Canvas2D 經 dpr 鉤子）
     * → 全量重柵格化一次。避免每個滾輪事件都清空位圖 + 全量重柵格化（卡頓源）。
     */
    function _finish_zoom() {
        if (destroyed || !zooming) return;
        zooming = false;
        _size_fallback_canvas();
        _sync_view();
        schedule_render();
    }

    /** 滾輪事件：重置 settle 防抖（連續滾動只由最後一個事件觸發收尾） */
    function _schedule_zoom_settle() {
        _cancel_zoom_settle();
        zoomSettleTimer = setTimeout(() => {
            zoomSettleTimer = null;
            _finish_zoom();
        }, ZOOM_SETTLE_DEBOUNCE_MS);
    }

    /** 滾輪 / 觸控板縮放（以指針為錨點，只改本窗格 view） */
    function _on_wheel(ev) {
        if (destroyed || !ev) return;
        if (typeof ev.preventDefault === 'function') ev.preventDefault();
        if (typeof ev.stopPropagation === 'function') ev.stopPropagation();
        const dy = Number(ev.deltaY) || 0;
        if (dy === 0) return;
        // 步長沿用主路徑 main_handle_wheel 公式
        const step = Math.min(0.1, Math.max(0.01, Math.abs(dy) * 0.001));
        const delta = dy > 0 ? -step : step;
        const { min, max } = _zoom_bounds();
        const next = Math.min(Math.max(view.scale + delta, min), max);
        const rr = _root_rect();
        const anchorX = (Number(ev.clientX) || 0) - (Number(rr.left) || 0);
        const anchorY = (Number(ev.clientY) || 0) - (Number(rr.top) || 0);
        const ratio = next / Math.max(0.001, view.scale);
        view.canvasX = anchorX - (anchorX - view.canvasX) * ratio;
        view.canvasY = anchorY - (anchorY - view.canvasY) * ratio;
        view.scale = next;
        _clamp_view_to_pane();
        _apply_transform();
        // 縮放進行中：回退表面 resize / 調度器同步 / 筆跡重柵格化全部延後到
        // settle 防抖收口（_finish_zoom）一次性執行——舊實現每個事件都做
        // _size_fallback_canvas + schedule_render，連續 DPR 幾乎每個事件都清空
        // 位圖並全量重柵格化所有筆跡，即滾輪縮放卡頓的主因。
        zooming = true;
        _schedule_zoom_settle();
    }

    /** 掛載本窗格輸入與手勢（幂等；可卸載） */
    function attach_input() {
        if (destroyed || input) return input;
        // 綁定窗格根元素：letterbox 空白 / 縮放平移露出的窗格區域也能接收輸入
        input = inputSourceFactory(element || wrapper);
        if (input && typeof input.attach === 'function') input.attach();
        if (input && typeof input.on === 'function') {
            input.on('inputDown', _on_down);
            input.on('inputMove', _on_move);
            input.on('inputUp', _on_up);
        }
        // 桌面滾輪 / 觸控板捏合（ctrl+wheel）：掛在本窗格根元素，不冒泡到主路徑
        const target = element || wrapper;
        if (target && typeof target.addEventListener === 'function') {
            wheelTarget = target;
            wheelTarget.addEventListener('wheel', _on_wheel, { passive: false });
        }
        // 窗格內按鈕不產生筆跡：按鈕（打開攝像頭/提示）上的 pointer/touch 事件會
        // 冒泡到窗格根元素，被 InputSource 當作一次 tap 提交一個點筆跡——點
        // 「打開攝像頭」的瞬間窗格 stroke_count 變 1，播種檢查 stroke_count===0
        // 恆假，cam 批注被擋（真機日志實錘：窗格筆跡 1、imageSrc 無、鏡像 3 筆）。
        // 捕獲階段攔截按下/抬起（capture 先於 InputSource 的冒泡監聽），
        // stopPropagation 不影響按鈕自身 click 事件與處理器。
        if (target && typeof target.addEventListener === 'function') {
            uiEventBlocker = (ev) => {
                const t = ev.target;
                if (t && typeof t.closest === 'function' && t.closest('button')) {
                    ev.stopPropagation();
                }
            };
            for (const type of ['pointerdown', 'pointerup', 'touchstart', 'touchend']) {
                target.addEventListener(type, uiEventBlocker, true);
            }
        }
        // 拖拽平移（移動模式）：事件座標為 client 座標，view.canvasX/Y 為 root 座標
        if (typeof createDragSource === 'function') {
            dragSource = createDragSource(input);
            if (dragSource) {
                dragSource.onDragStarted = () => {
                    // pinch 進行中 / 多指 / 畫筆中不得啟動拖拽，避免與 pinch 疊加改 view
                    if (pinchActive || _active_count() >= 2 || getDrawMode() !== 'move' || currentStroke) {
                        dragActive = false;
                        return;
                    }
                    dragActive = true;
                    dragHasStart = false;
                    dragStartX = 0;
                    dragStartY = 0;
                };
                dragSource.onDragDelta = (ev) => {
                    if (!dragActive) return;
                    if (pinchActive || _active_count() >= 2) return;
                    const pos = ev.position || { x: 0, y: 0 };
                    const rr = _root_rect();
                    const rx = (Number(pos.x) || 0) - (Number(rr.left) || 0);
                    const ry = (Number(pos.y) || 0) - (Number(rr.top) || 0);
                    if (!dragHasStart) {
                        dragStartX = rx - view.canvasX;
                        dragStartY = ry - view.canvasY;
                        dragHasStart = true;
                    }
                    view.canvasX = rx - dragStartX;
                    view.canvasY = ry - dragStartY;
                    _clamp_view_to_pane();
                    _apply_transform();
                };
                dragSource.onDragCompleted = () => {
                    dragActive = false;
                    dragHasStart = false;
                    _sync_view();
                };
            }
        }
        // 兩指捏合縮放
        if (typeof createPinchSource === 'function') {
            pinchSource = createPinchSource(input);
            if (pinchSource) {
                const useV2 = _is_pinch_v2(pinchSource);
                pinchSource.onPinchStarted = (ev) => {
                    pinchActive = true;
                    // 滾輪 settle 防抖未觸發即被 pinch 接管：取消之，收尾點改由
                    // onPinchCompleted 承擔（避免防抖在捏合中途清空回退位圖）
                    _cancel_zoom_settle();
                    // 主路徑語義：pinch 開始先 flush 進行中筆畫（保留已畫內容不丟失）
                    if (currentStroke) {
                        const f0 = ev && ev.finger0;
                        strokePointerId = null;
                        _end_stroke(f0 ? f0.x : null, f0 ? f0.y : null).catch(() => false);
                    }
                    // 取消單指拖拽跟蹤，防止 pinch 期間拖拽回調疊加改 view
                    dragActive = false;
                    dragHasStart = false;
                    if (dragSource && typeof dragSource.cancelDrag === 'function') {
                        try { dragSource.cancelDrag(); } catch { /* 替身無此事實 */ }
                    }
                    pinchStartScale = view.scale;
                    pinchStartX = view.canvasX;
                    pinchStartY = view.canvasY;
                    const { min, max } = _zoom_bounds();
                    if (useV2) {
                        zoomDamper.reset(view.scale, min, max);
                        const rr = _root_rect();
                        const hasCenter = ev && Number.isFinite(Number(ev.centerX))
                            && Number.isFinite(Number(ev.centerY));
                        // 起始中點（root 座標）對應的畫布點；缺省以 root 原點為錨
                        const cx = hasCenter ? (Number(ev.centerX) - (Number(rr.left) || 0))
                            : -(Number(rr.left) || 0);
                        const cy = hasCenter ? (Number(ev.centerY) - (Number(rr.top) || 0))
                            : -(Number(rr.top) || 0);
                        const s = Math.max(0.001, view.scale);
                        pinchStartMidCX = (cx - view.canvasX) / s;
                        pinchStartMidCY = (cy - view.canvasY) / s;
                    }
                };
                pinchSource.onPinchDelta = (ev) => {
                    const { min, max } = _zoom_bounds();
                    const actualEv = ev || {};
                    if (useV2) {
                        // V2：增量比经本窗格阻尼器累积（贴墙吸收噪声），再夹紧并更新锚点
                        const ratio = Number(actualEv.scale) || 1;
                        const next = Math.min(Math.max(zoomDamper.update(ratio), min), max);
                        const rr = _root_rect();
                        const curX = (Number(actualEv.centerX) || 0) - (Number(rr.left) || 0);
                        const curY = (Number(actualEv.centerY) || 0) - (Number(rr.top) || 0);
                        view.scale = next;
                        view.canvasX = curX - pinchStartMidCX * next;
                        view.canvasY = curY - pinchStartMidCY * next;
                        _clamp_view_to_pane();
                    } else {
                        // V1：ev.scale 為相對 pinch 起始的累積比
                        const ratio = Number(actualEv.scale) || 1;
                        const unclamped = pinchStartScale * ratio;
                        const next = Math.min(Math.max(unclamped, min), max);
                        const rr = _root_rect();
                        const anchorX = (Number(actualEv.centerX) || 0) - (Number(rr.left) || 0);
                        const anchorY = (Number(actualEv.centerY) || 0) - (Number(rr.top) || 0);
                        const k = next / Math.max(0.001, pinchStartScale);
                        view.scale = next;
                        view.canvasX = anchorX - (anchorX - pinchStartX) * k;
                        view.canvasY = anchorY - (anchorY - pinchStartY) * k;
                        _clamp_view_to_pane();
                        if (next !== unclamped) {
                            // 到邊界：重置源參考距離（若提供）並更新本地起點，避免反向死區
                            const f0 = actualEv.finger0;
                            const f1 = actualEv.finger1;
                            if (f0 && f1 && typeof pinchSource.resetScaleReference === 'function') {
                                const fdx = Number(f0.x) - Number(f1.x);
                                const fdy = Number(f0.y) - Number(f1.y);
                                const dist = Math.sqrt(fdx * fdx + fdy * fdy);
                                if (Number.isFinite(dist) && dist > 0) {
                                    try { pinchSource.resetScaleReference(dist); } catch { /* 替身容錯 */ }
                                }
                            }
                            pinchStartScale = view.scale;
                            pinchStartX = view.canvasX;
                            pinchStartY = view.canvasY;
                        }
                    }
                    _apply_transform();
                };
                pinchSource.onPinchCompleted = () => {
                    pinchActive = false;
                    // pinch 同為縮放：滾輪防抖（若有）已由 onPinchStarted 取消，
                    // 此處即收尾點——量化 DPR 更新位圖 + 同步視圖 + 一次性重柵格化
                    _cancel_zoom_settle();
                    zooming = false;
                    _size_fallback_canvas();
                    _sync_view();
                    schedule_render();
                };
            }
        }
        return input;
    }

    function _sync_view() {
        if (scheduler && typeof scheduler.sync_view === 'function') {
            Promise.resolve(scheduler.sync_view({
                canvasX: view.canvasX,
                canvasY: view.canvasY,
                scale: view.scale,
                space: 'canvas',
            })).catch(() => false);
        }
    }

    function detach_input() {
        if (input && typeof input.off === 'function') {
            input.off('inputDown', _on_down);
            input.off('inputMove', _on_move);
            input.off('inputUp', _on_up);
        }
        if (input && typeof input.detach === 'function') {
            try { input.detach(); } catch { /* 替身無此事實 */ }
        }
        if (wheelTarget && typeof wheelTarget.removeEventListener === 'function') {
            try { wheelTarget.removeEventListener('wheel', _on_wheel, { passive: false }); }
            catch { wheelTarget.removeEventListener('wheel', _on_wheel); }
        }
        if (uiEventBlocker && wheelTarget && typeof wheelTarget.removeEventListener === 'function') {
            for (const type of ['pointerdown', 'pointerup', 'touchstart', 'touchend']) {
                try { wheelTarget.removeEventListener(type, uiEventBlocker, true); } catch { /* 幂等清理 */ }
            }
        }
        uiEventBlocker = null;
        wheelTarget = null;
        input = null;
        dragSource = null;
        pinchSource = null;
        dragActive = false;
        dragHasStart = false;
        pinchActive = false;
        strokePointerId = null;
    }

    // ---------- 保存語義 / 快照 / 銷燬 ----------

    /** 標記已保存（拍照後調用；未保存判定基準） */
    function mark_saved() {
        savedCount = history.size;
    }

    /** 本窗格是否有未保存筆跡（拍照/保存尚未覆蓋） */
    function needs_save() {
        return history.size > savedCount;
    }

    /** 退出對照時的窗格快照（圖片 + 筆跡 + 來源元數據；回存到對應圖片用） */
    function snapshot() {
        return {
            paneId: id,
            imageSrc: image ? image.src : null,
            strokes: history.strokes.slice(),
            imageMeta: imageMeta ? Object.assign({}, imageMeta) : null,
            view: Object.assign({}, view),
            seededFromRecord,
        };
    }

    /** 銷燬：幂等。釋放調度器/預覽 stage/輸入/回退表面，丟棄本窗格狀態 */
    function destroy() {
        if (destroyed) return;
        destroyed = true;
        // 取消縮放 settle 防抖與待執行渲染幀（銷燬後回調不得再觸達窗格狀態）
        _cancel_zoom_settle();
        if (previewSubmitRafId !== null && typeof cancelAnimationFrame === 'function') {
            try { cancelAnimationFrame(previewSubmitRafId); } catch { /* 替身可能無此事實 */ }
        }
        previewSubmitRafId = null;
        previewPendingItems = [];
        if (renderRafId !== null && typeof cancelAnimationFrame === 'function') {
            try { cancelAnimationFrame(renderRafId); } catch { /* 替身可能無此事實 */ }
            renderRafId = null;
        }
        renderPending = false;
        detach_input();
        if (previewStage && typeof previewStage.destroy === 'function') {
            try { previewStage.destroy(); } catch { /* 設備可能已失效 */ }
        }
        previewStage = null;
        previewPromise = null;
        if (scheduler && typeof scheduler.destroy === 'function') {
            try { scheduler.destroy(); } catch { /* 設備可能已失效 */ }
        }
        scheduler = null;
        schedulerPromise = null;
        history.clear();
        if (fallbackCanvas && fallbackCanvas.parentNode && fallbackCanvas.parentNode.removeChild) {
            try { fallbackCanvas.parentNode.removeChild(fallbackCanvas); } catch { /* 節點可能已移除 */ }
        }
        fallbackCanvas = null;
        fallbackCtx = null;
        currentStroke = null;
        previewing = false;
        if (wrapper && wrapper.style) wrapper.style.transform = '';
        if (element && element.classList) element.classList.remove('compare-pane-active');
        // 展示狀態一併清空（新會話乾淨開始）：compare 視圖骨架是靜態常駐的
        // （exit 只隱藏 #compareView，不刪節點），下次進入復用同一 <img> 建窗格。
        // 不清 src 的話，右窗格（enter 只 load 左窗格）會殘留上次會話的圖；
        // has-image 類不清則 hint 不會恢復。窗格攝像頭類同樣摘除（鏡像 <video>
        // 由 main.js 的 close_all_camera_panes 移除，此處只兜底類名）。
        if (image) {
            image.onload = null;
            image.onerror = null;
            image.removeAttribute('src');
        }
        loadFailed = false;
        if (element && element.classList) {
            element.classList.remove('compare-pane-has-image', 'compare-pane-camera');
        }
    }

    // 創建即同步 wrapper 盒尺寸（避免 contain:paint 下 0×0 裁剪）
    _sync_wrapper_size();

    return {
        id,
        get element() { return element; },
        get wrapper() { return wrapper; },
        get image() { return image; },
        get view() { return view; },
        get history() { return history; },
        get scheduler() { return scheduler; },
        get preview_stage() { return previewStage; },
        get input() { return input; },
        get active() { return active; },
        get destroyed() { return destroyed; },
        get can_undo() { return history.can_undo; },
        get can_redo() { return history.can_redo; },
        get needs_save() { return needs_save(); },
        get has_image() { return has_image(); },
        get stroke_count() { return history.size; },

        get_scheduler,
        get_preview_stage,
        rasterize_own_surface,
        render_strokes,
        schedule_render,
        fit_view,
        export_image,
        add_stroke,
        import_strokes,
        undo,
        redo,
        clear_strokes,
        load_image,
        image_rect,
        sync_layout,
        handle_resize,
        finish_resize,
        set_active,
        attach_input,
        detach_input,
        mark_saved,
        snapshot,
        destroy,

        get stats() {
            return {
                pane: id,
                active,
                strokes: history.size,
                needsSave: needs_save(),
                scale: view.scale,
                canvasX: view.canvasX,
                canvasY: view.canvasY,
                dpr: view.dpr,
                scheduler: scheduler ? scheduler.active_backend : null,
                preview: previewStage ? previewStage.stats : null,
                destroyed,
            };
        },
    };
}