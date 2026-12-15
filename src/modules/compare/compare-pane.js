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
 * 創建一個對照窗格。
 * @param {Object} options
 * @param {'left'|'right'} options.id 窗格標識
 * @param {HTMLElement} options.element 窗格根元素（高亮/隱藏容器）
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
 * @param {Object} [options.logger]
 * @returns {Object} 窗格句柄
 */
export function create_compare_pane(options = {}) {
    const {
        id,
        element = null,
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
        logger = console,
    } = options;

    /** 本窗格私有視圖狀態（與主路徑 state 零共享） */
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
    let strokePointerId = null;
    let currentStroke = null;
    let strokeRect = null;
    let previewing = false;      // 本筆是否正由預覽 stage 承載

    // ---------- 內部：表面與變換 ----------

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

    function _size_fallback_canvas() {
        if (!fallbackCanvas) return;
        const cfg = getConfig();
        const base = (typeof cfg.baseDpr === 'number' && cfg.baseDpr > 0) ? cfg.baseDpr : 1;
        const limit = Number(cfg.dprLimit) > 0 ? Number(cfg.dprLimit) : 2;
        view.dpr = Math.min(Math.max(view.scale * base, 1), limit);
        fallbackCanvas.width = Math.max(1, Math.round(view.canvasW * view.dpr));
        fallbackCanvas.height = Math.max(1, Math.round(view.canvasH * view.dpr));
        fallbackCanvas.style.width = view.canvasW + 'px';
        fallbackCanvas.style.height = view.canvasH + 'px';
        fallbackCtx = (typeof fallbackCanvas.getContext === 'function')
            ? fallbackCanvas.getContext('2d') : null;
    }

    /** 平移/縮放由 wrapper CSS transform 獨家承擔（視圖約定，見文件頭） */
    function _apply_transform() {
        if (!wrapper || !wrapper.style) return;
        wrapper.style.transform =
            `translate3d(${view.canvasX}px, ${view.canvasY}px, 0) scale(${view.scale})`;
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
        await rasterizeStrokes(fallbackCtx, list, {});
        return true;
    }

    // ---------- 筆跡入口（活動窗格路由） ----------

    /**
     * 追加一筆到本窗格歷史（由調度層 route_stroke 調用；對側窗口不可達）。
     * @param {Object} stroke 與主路徑 strokeHistory 同形
     */
    function add_stroke(stroke) {
        if (destroyed || !stroke) return null;
        const pushed = history.push(stroke);
        schedule_render();
        return pushed;
    }

    /** 撤銷/重做：只動本窗格棧 */
    function undo() {
        if (destroyed) return null;
        const stroke = history.undo();
        if (stroke) schedule_render();
        return stroke;
    }

    function redo() {
        if (destroyed) return null;
        const stroke = history.redo();
        if (stroke) schedule_render();
        return stroke;
    }

    function clear_strokes() {
        if (destroyed) return;
        history.clear();
        schedule_render();
    }

    /** 渲染調度：異步、連續調用合併（最近一次贏） */
    let renderPending = false;
    function schedule_render() {
        if (destroyed || renderPending) return;
        renderPending = true;
        Promise.resolve().then(() => {
            renderPending = false;
            return render_strokes();
        }).catch((err) => {
            if (logger && typeof logger.warn === 'function') {
                logger.warn(`[compare] 窗格 ${id} 渲染失敗：`, err);
            }
        });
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
        return !!(image && image.src);
    }

    function load_image(src) {
        if (destroyed || !image || !src) return;
        image.src = src;
        // 空窗格提示隨圖片到/離場（.compare-pane-has-image）
        if (element && element.classList) {
            element.classList.add('compare-pane-has-image');
        }
        if (image.complete && image.naturalWidth) {
            _layout_image();
            render_strokes().catch(() => false);
        }
        // 加載完成後重新佈局（contain 適配）並重繪筆跡
        image.onload = () => {
            _layout_image();
            render_strokes().catch(() => false);
        };
    }

    /** contain 適配：圖片居中放入窗格畫布座標系 */
    function _layout_image() {
        if (!image || !image.naturalWidth || !image.naturalHeight) return;
        const scale = Math.min(view.canvasW / image.naturalWidth, view.canvasH / image.naturalHeight);
        const w = Math.round(image.naturalWidth * scale);
        const h = Math.round(image.naturalHeight * scale);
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

    function _to_canvas(clientX, clientY) {
        const rect = strokeRect || (wrapper && wrapper.getBoundingClientRect
            ? wrapper.getBoundingClientRect() : { left: 0, top: 0 });
        const inv = 1 / Math.max(0.001, view.scale);
        return {
            x: (clientX - (rect.left || 0)) * inv,
            y: (clientY - (rect.top || 0)) * inv,
        };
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

    async function _begin_stroke(clientX, clientY) {
        // 落筆即成為活動窗格（調度層接管高亮與路由）
        if (typeof onActivateRequest === 'function') onActivateRequest();
        if (getDrawMode() === 'move') return;
        strokeRect = (wrapper && wrapper.getBoundingClientRect)
            ? wrapper.getBoundingClientRect() : { left: 0, top: 0 };
        const p = _to_canvas(clientX, clientY);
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
            try {
                const ok = await previewStage.submit_segments([item]);
                if (!ok) previewing = false;
            } catch { previewing = false; }
        }
        if (!previewing) schedule_render();
    }

    async function _end_stroke(clientX, clientY) {
        if (!currentStroke) return;
        const p = _to_canvas(clientX, clientY);
        const last = currentStroke.points[currentStroke.points.length - 1];
        const item = _stroke_item(last.toX, last.toY, p.x, p.y);
        // 先落历史（真值最早確定），再收尾預覽表面，最後全量重繪
        const stroke = currentStroke;
        currentStroke = null;
        history.push(stroke);
        if (previewing && previewStage && !previewStage.destroyed && !previewStage.unavailable) {
            try { await previewStage.end([item]); } catch { /* 全量渲染兜底 */ }
            previewing = false;
        }
        await render_strokes();
    }

    function _on_down(ev) {
        if (destroyed) return;
        const e = ev.originEvent || ev;
        const pos = ev.position || { x: (e && e.clientX) || 0, y: (e && e.clientY) || 0 };
        if (getDrawMode() !== 'move') strokePointerId = ev.id;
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
        const pos = ev.position || {};
        _end_stroke(pos.x, pos.y).catch(() => false);
        strokePointerId = null;
    }

    /** 掛載本窗格輸入與手勢（幂等；可卸載） */
    function attach_input() {
        if (destroyed || input) return input;
        input = inputSourceFactory(wrapper);
        if (input && typeof input.attach === 'function') input.attach();
        if (input && typeof input.on === 'function') {
            input.on('inputDown', _on_down);
            input.on('inputMove', _on_move);
            input.on('inputUp', _on_up);
        }
        // 拖拽平移（移動模式）
        if (typeof createDragSource === 'function') {
            dragSource = createDragSource(input);
            if (dragSource) {
                dragSource.onDragStarted = () => {
                    if (getDrawMode() !== 'move' || currentStroke) return;
                    view._dragStartX = 0; view._dragStartY = 0;
                    view._dragging = true;
                };
                dragSource.onDragDelta = (ev) => {
                    if (!view._dragging) return;
                    const pos = ev.position || { x: 0, y: 0 };
                    if (!view._dragStartX && !view._dragStartY) {
                        view._dragStartX = pos.x - view.canvasX;
                        view._dragStartY = pos.y - view.canvasY;
                    }
                    view.canvasX = pos.x - view._dragStartX;
                    view.canvasY = pos.y - view._dragStartY;
                    _apply_transform();
                };
                dragSource.onDragCompleted = () => { view._dragging = false; _sync_view(); };
            }
        }
        // 兩指捏合縮放
        if (typeof createPinchSource === 'function') {
            pinchSource = createPinchSource(input);
            if (pinchSource) {
                pinchSource.onPinchStarted = () => {
                    view._pinchStartScale = view.scale;
                    view._pinchStartX = view.canvasX;
                    view._pinchStartY = view.canvasY;
                };
                pinchSource.onPinchDelta = (ev) => {
                    const cfg = getConfig();
                    const min = Number(cfg.minScale) || 0.5;
                    const max = Number(cfg.maxScale) || 3;
                    const ratio = Number(ev.scale) || 1;
                    const next = Math.min(Math.max(view._pinchStartScale * ratio, min), max);
                    const anchorX = Number(ev.centerX) || 0;
                    const anchorY = Number(ev.centerY) || 0;
                    const k = next / Math.max(0.001, view._pinchStartScale);
                    view.scale = next;
                    view.canvasX = anchorX - (anchorX - view._pinchStartX) * k;
                    view.canvasY = anchorY - (anchorY - view._pinchStartY) * k;
                    _apply_transform();
                };
                pinchSource.onPinchCompleted = () => {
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
        input = null;
        dragSource = null;
        pinchSource = null;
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

    /** 退出對照時的活動窗格快照（圖片 + 筆跡） */
    function snapshot() {
        return {
            paneId: id,
            imageSrc: image ? image.src : null,
            strokes: history.strokes.slice(),
            view: Object.assign({}, view),
        };
    }

    /** 銷燬：幂等。釋放調度器/預覽 stage/輸入/回退表面，丟棄本窗格狀態 */
    function destroy() {
        if (destroyed) return;
        destroyed = true;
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
    }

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
        export_image,
        add_stroke,
        undo,
        redo,
        clear_strokes,
        load_image,
        image_rect,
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