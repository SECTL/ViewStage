/**
 * WebGPU 批注渲染 — 接入层（分块瓦片版，对齐 Canvas2D tile renderer）
 *
 * 职责：
 *  - 4x4 WebGPU 瓦片画布：lazy 创建并 append 到 container（canvasWrapper），
 *    每个瓦片独立 canvas + renderer（共享同一 GPU device/pipelines）。
 *  - 高缩放优化（照搬 Canvas2D）：按可见瓦片渲染/同步 DPR；非可见瓦片延后升级、
 *    空闲降级；按脏边界/可见性决定重建范围；stroke bounds + tile rect 裁剪。
 *  - 启用条件：getConfig().annotationBackend === 'webgpu' 且 navigator.gpu 存在。
 *  - 任一异常 → console.warn + 自动回退 Canvas2D（销毁瓦片表面、置 failed）。
 *
 * 视图约定（「哪一层负责偏移」的唯一权威说明，改动前必读）：
 *  wgpu 批注表面一律挂在带 CSS transform 的容器（canvasWrapper / bb_wrapper）内：
 *   - 画布 CSS 盒尺寸 = 画布逻辑尺寸（canvasW × canvasH）；
 *   - 容器 transform = `translate3d(canvasX, canvasY, 0) scale(scale)`（transform-origin: 0 0）。
 *  ⇒ 平移/缩放由容器 CSS transform 独家承担；着色器按画布坐标系输出。
 *  ⇒ 分块模式下每个瓦片使用 tile-local offset（offsetX=-tile.x, offsetY=-tile.y, scale=1），
 *    等价于 Canvas2D setTransform(dpr,0,0,dpr,-rect.x*dpr,-rect.y*dpr)，不会与 CSS transform 叠加两次。
 *  仅当表面不在该容器内（自带 transform 的贴屏/离屏表面）才按屏幕坐标系着色：VIEW_SPACE_SCREEN。
 */
import { create_wgpu_renderer } from './wgpu-renderer.js';
import {
    probe_count,
    probe_enabled,
    probe_frame_begin,
    probe_frame_end,
    probe_mark,
    probe_measure_async,
} from './wgpu-perf-probe.js';

const CANVAS_CLASS = 'wgpu-annotation-canvas';
const DEFAULT_TILE_COLS = 4;
const DEFAULT_TILE_ROWS = 4;
const TILE_UPGRADE_BATCH = 3;
const DPR_SETTLE_MS = 300;
const IDLE_SHRINK_MS = 2000;

function _normalize_tile_count(v, fallback) {
    const n = Number(v);
    if (!Number.isFinite(n)) return fallback;
    return Math.max(1, Math.min(16, Math.floor(n)));
}

function _resolve_tile_grid(options = {}, cfg = {}) {
    let cols = options.tileCols ?? cfg.wgpuTileCols ?? cfg.annotationTileCols;
    let rows = options.tileRows ?? cfg.wgpuTileRows ?? cfg.annotationTileRows;
    const count = options.tileCount ?? cfg.wgpuTileCount ?? cfg.annotationTileCount;
    if ((!Number.isFinite(Number(cols)) || !Number.isFinite(Number(rows))) && Number.isFinite(Number(count))) {
        const n = _normalize_tile_count(count, DEFAULT_TILE_COLS * DEFAULT_TILE_ROWS);
        cols = Math.ceil(Math.sqrt(n));
        rows = Math.ceil(n / cols);
    }
    return {
        cols: _normalize_tile_count(cols, DEFAULT_TILE_COLS),
        rows: _normalize_tile_count(rows, DEFAULT_TILE_ROWS),
    };
}

export const VIEW_SPACE_CANVAS = 'canvas';
export const VIEW_SPACE_SCREEN = 'screen';

function _zero_stats() {
    return { drawCalls: 0, eraseCalls: 0, compositeCalls: 0, triangles: 0, vertices: 0, runs: 0, strokes: 0, lastFrameMs: 0 };
}

export function split_stroke_runs(strokes) {
    const runs = [];
    if (!Array.isArray(strokes)) return runs;
    let current = null;
    let currentKind = null;
    for (const stroke of strokes) {
        if (!stroke || typeof stroke !== 'object') continue;
        const kind = stroke.type === 'erase' ? 'erase' : 'draw';
        if (!current || kind !== currentKind) {
            currentKind = kind;
            current = { kind, strokes: [] };
            runs.push(current);
        }
        current.strokes.push(stroke);
    }
    return runs;
}

export function calc_annotation_dpr(scale, cfg = {}) {
    if (cfg.dynamicDprEnabled === false) return cfg.dpr || 1;
    const baseDpr = cfg.baseDpr
        || (typeof window !== 'undefined' ? window.devicePixelRatio : 0)
        || 1;
    const minDpr = cfg.dprMin || 1;
    const maxDpr = (cfg.wgpuDprMax != null) ? Math.min((cfg.dprMax || 4), cfg.wgpuDprMax) : (cfg.dprMax || 4);
    const step = cfg.dprStep || 0.25;
    let dpr = (Number.isFinite(scale) ? scale : 1) * baseDpr;
    dpr = Math.ceil(dpr / step) * step;
    return Math.max(minDpr, Math.min(maxDpr, dpr));
}

function _now() {
    return (typeof performance !== 'undefined' && performance.now) ? performance.now() : Date.now();
}
function _elapsed(t0) {
    return Math.max(0, _now() - t0);
}
const PERF_DEBUG = () => (typeof globalThis !== 'undefined' && !!globalThis.__VIEWSTAGE_WGPU_DEBUG_PERF__);
function _perf_log(label, ms, extra) {
    if (PERF_DEBUG() || ms > 16) {
        try { console.info(`[wgpu-perf] ${label} ${ms.toFixed(2)}ms`, extra || ''); } catch { /* noop */ }
    }
}

function _tile_key(c, r) { return `${c}_${r}`; }

function _stroke_bounds(stroke, opts) {
    const pts = Array.isArray(stroke?.points) ? stroke.points : [];
    let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
    for (let i = 0; i < pts.length; i++) {
        const p = pts[i]; if (!p) continue;
        const xs = [p.fromX, p.toX]; const ys = [p.fromY, p.toY];
        for (let k = 0; k < 2; k++) {
            const x = xs[k], y = ys[k];
            if (!Number.isFinite(x) || !Number.isFinite(y)) continue;
            if (x < minX) minX = x; if (x > maxX) maxX = x; if (y < minY) minY = y; if (y > maxY) maxY = y;
        }
    }
    if (!(minX <= maxX)) return null;
    let half = Math.max(Number(stroke.lineWidth) || 0, Number(stroke.eraserSize) || 0,
        Number(opts?.penWidth) || 0, Number(opts?.eraserSize) || 0) / 2;
    const widths = Array.isArray(stroke.storedWidths) ? stroke.storedWidths : (Array.isArray(stroke.variableWidths) ? stroke.variableWidths : null);
    if (widths) for (let i = 0; i < widths.length; i++) { const w = widths[i]; if (Number.isFinite(w) && w / 2 > half) half = w / 2; }
    const pad = half + 2;
    return { minX: minX - pad, minY: minY - pad, maxX: maxX + pad, maxY: maxY + pad };
}

function _rects_overlap(a, b) {
    if (!a || !b) return false;
    return a.minX <= b.maxX && a.maxX >= b.minX && a.minY <= b.maxY && a.maxY >= b.minY;
}

export function create_wgpu_integration(options = {}) {
    const {
        container = null,
        getConfig = () => ({}),
        getState = () => ({}),
        getStrokes = () => [],
        onRuntimeFailure = null,
    } = options;

    const _initialGrid = _resolve_tile_grid(options, getConfig() || {});
    let tileCols = _initialGrid.cols;
    let tileRows = _initialGrid.rows;

    let destroyed = false;
    let failed = false;
    let failReason = '';
    let lastStats = _zero_stats();
    let lastGoodScale = 1;

    // shared GPU resources (can be injected to reuse device/pipelines across surfaces)
    const getSharedGpuResources = typeof options.getSharedGpuResources === 'function' ? options.getSharedGpuResources : null;
    let sharedDevice = options.sharedDevice || null;
    let sharedPipelines = options.sharedPipelines || null;
    let sharedMaxTexDim = Number(options.sharedMaxTexDim) || 0;
    function _resolve_external_shared() {
        if (sharedDevice) return;
        const ext = getSharedGpuResources ? (getSharedGpuResources() || null) : null;
        if (ext && ext.device) {
            sharedDevice = ext.device;
            sharedPipelines = sharedPipelines || ext.pipelines || null;
            sharedMaxTexDim = sharedMaxTexDim || Number(ext.maxTexDim) || 0;
        }
    }

    // tile state
    const tileInfos = [];
    const tileMap = new Map();
    let allDirty = true;
    let dprSettleTimerId = null;
    let idleShrinkTimerId = null;
    let upgradeRafId = null;
    let upgradeQueue = null;
    let upgradeTargetDpr = null;
    let upgradeToken = 0;
    let lastDprScale = 0;
    const queuedUpgradeKeys = new Set();
    let renderChain = Promise.resolve();
    let cachedRenderOrder = [];

    function _serialize_render(task) {
        const run = renderChain.then(task, task);
        renderChain = run.catch(() => {});
        return run;
    }

    function _build_tile_infos() {
        tileInfos.length = 0;
        tileMap.clear();
        for (let r = 0; r < tileRows; r++) {
            for (let c = 0; c < tileCols; c++) {
                const info = { col: c, row: r, key: _tile_key(c, r), rect: null, canvas: null, renderer: null, dpr: 1, ready: false, dirty: true };
                tileInfos.push(info);
                tileMap.set(info.key, info);
            }
        }
        cachedRenderOrder = tileInfos.slice().sort((a, b) => (a.key === '0_0' ? 1 : b.key === '0_0' ? -1 : 0));
        allDirty = true;
    }
    _build_tile_infos();

    function _sync_tile_grid_from_config() {
        const next = _resolve_tile_grid(options, getConfig() || {});
        if (next.cols === tileCols && next.rows === tileRows) return false;
        // remove old tile surfaces but keep shared GPU device/pipelines
        for (const info of tileInfos) {
            try { info.renderer?.destroy?.(); } catch { /* noop */ }
            if (info.canvas && info.canvas.parentNode) {
                try { info.canvas.parentNode.removeChild(info.canvas); } catch { /* noop */ }
            }
        }
        tileCols = next.cols;
        tileRows = next.rows;
        _build_tile_infos();
        return true;
    }

    function _warn(...args) { try { console.warn(...args); } catch { /* noop */ } }

    function is_enabled() {
        if (destroyed) return false;
        const cfg = getConfig() || {};
        if (cfg.annotationBackend !== 'webgpu') return false;
        const gpu = (typeof navigator !== 'undefined' && navigator) ? navigator.gpu : undefined;
        return !!gpu;
    }

    function _get_dims() {
        const cfg = getConfig() || {};
        return { w: Math.max(1, Number(cfg.canvasW) || 1), h: Math.max(1, Number(cfg.canvasH) || 1) };
    }

    function _tile_dimensions() {
        const { w, h } = _get_dims();
        return { tw: Math.max(1, Math.ceil(w / tileCols)), th: Math.max(1, Math.ceil(h / tileRows)), w, h };
    }

    function _tile_rect(col, row) {
        const { tw, th, w, h } = _tile_dimensions();
        return { x: col * tw, y: row * th, width: Math.min(tw, w - col * tw), height: Math.min(th, h - row * th), minX: col * tw, minY: row * th, maxX: Math.min(tw, w - col * tw) + col * tw, maxY: Math.min(th, h - row * th) + row * th };
    }

    function _visible_keys(view) {
        const vr = view && view.visibleRect;
        const { tw, th, w, h } = _tile_dimensions();
        const keys = new Set();
        if (!vr || !Number.isFinite(vr.x) || !Number.isFinite(vr.y) || !Number.isFinite(vr.width) || !Number.isFinite(vr.height)) {
            for (const info of tileInfos) keys.add(info.key);
            return keys;
        }
        const pad = 10;
        const x0 = Math.max(0, vr.x - pad);
        const y0 = Math.max(0, vr.y - pad);
        const x1 = Math.min(w, vr.x + vr.width + pad);
        const y1 = Math.min(h, vr.y + vr.height + pad);
        const sc = Math.max(0, Math.floor(x0 / tw));
        const ec = Math.min(tileCols - 1, Math.floor((x1 - 1) / tw));
        const sr = Math.max(0, Math.floor(y0 / th));
        const er = Math.min(tileRows - 1, Math.floor((y1 - 1) / th));
        for (let r = sr; r <= er; r++) for (let c = sc; c <= ec; c++) keys.add(_tile_key(c, r));
        return keys;
    }

    function _ensure_tile_rects() {
        for (const info of tileInfos) info.rect = _tile_rect(info.col, info.row);
    }

    function _ensure_tile_canvas(info) {
        if (info.canvas) return info.canvas;
        if (!container || typeof container.appendChild !== 'function') throw new Error('批注容器不可用（container 缺失）');
        if (typeof document === 'undefined') throw new Error('document 不可用');
        const el = document.createElement('canvas');
        el.className = CANVAS_CLASS;
        if (el.dataset) el.dataset.tileKey = info.key;
        else el.tileKey = info.key;
        el.style = el.style || {};
        if (el.style) {
            el.style.position = 'absolute';
            el.style.left = info.rect.x + 'px';
            el.style.top = info.rect.y + 'px';
            el.style.width = info.rect.width + 'px';
            el.style.height = info.rect.height + 'px';
            el.style.pointerEvents = 'none';
            el.style.zIndex = '3';
            el.style.backgroundColor = 'transparent';
        }
        container.appendChild(el);
        info.canvas = el;
        return el;
    }

    function _capture_shared(renderer) {
        if (!renderer) return;
        if (!sharedDevice && typeof renderer._device === 'function') sharedDevice = renderer._device();
        if (!sharedPipelines && typeof renderer._pipelines === 'function') sharedPipelines = renderer._pipelines();
        if (!sharedMaxTexDim && typeof renderer._max_tex_dim === 'function') sharedMaxTexDim = renderer._max_tex_dim() || 0;
    }

    async function _ensure_tile_renderer(info, dpr) {
        _resolve_external_shared();
        _ensure_tile_rects();
        _ensure_tile_canvas(info);
        if (!info.renderer) {
            info.renderer = create_wgpu_renderer(info.canvas, {
                sharedDevice,
                sharedPipelines,
                sharedMaxTexDim,
            });
        }
        const ok = await info.renderer.init();
        if (!ok) {
            const err = info.renderer.init_error;
            const cause = err ? `：${err.message || err}` : '';
            throw new Error(`document 渲染失败${cause}`);
        }
        _capture_shared(info.renderer);
        const needResize = !info.ready || info.dpr !== dpr || info.canvas.width !== Math.max(1, Math.round(info.rect.width * dpr)) || info.canvas.height !== Math.max(1, Math.round(info.rect.height * dpr));
        // Always enforce tile placement/size (防止样式丢失导致 tile 堆叠在 0,0 造成错位)
        info.canvas.style.position = 'absolute';
        info.canvas.style.left = info.rect.x + 'px';
        info.canvas.style.top = info.rect.y + 'px';
        info.canvas.style.width = info.rect.width + 'px';
        info.canvas.style.height = info.rect.height + 'px';
        info.canvas.style.pointerEvents = 'none';
        info.canvas.style.zIndex = '3';
        info.canvas.style.backgroundColor = 'transparent';
        if (needResize) {
            info.renderer.resize(info.rect.width, info.rect.height, dpr);
            info.dpr = dpr;
            info.ready = true;
            info.dirty = true;
        }
        return info.renderer;
    }

    function _mark_all_dirty() { allDirty = true; for (const info of tileInfos) info.dirty = true; }
    function _mark_keys_dirty(keys) { for (const key of keys) { const info = tileMap.get(key); if (info) info.dirty = true; } }

    function _mark_bounds_dirty(bounds, padding = 0) {
        if (!bounds) { _mark_all_dirty(); return; }
        const { tw, th, w, h } = _tile_dimensions();
        const minX = Math.max(0, (bounds.minX ?? bounds.x ?? 0) - padding);
        const minY = Math.max(0, (bounds.minY ?? bounds.y ?? 0) - padding);
        const maxX = Math.min(w, (bounds.maxX ?? ((bounds.x ?? 0) + (bounds.width ?? 0))) + padding);
        const maxY = Math.min(h, (bounds.maxY ?? ((bounds.y ?? 0) + (bounds.height ?? 0))) + padding);
        const sc = Math.max(0, Math.floor(minX / tw));
        const ec = Math.min(tileCols - 1, Math.floor((maxX - 1) / tw));
        const sr = Math.max(0, Math.floor(minY / th));
        const er = Math.min(tileRows - 1, Math.floor((maxY - 1) / th));
        for (let r = sr; r <= er; r++) for (let c = sc; c <= ec; c++) { const info = tileMap.get(_tile_key(c, r)); if (info) info.dirty = true; }
    }

    function _stroke_intersects_tile(stroke, tileRect, opts, precomputedBounds) {
        const b = precomputedBounds === undefined ? _stroke_bounds(stroke, opts) : precomputedBounds;
        if (!b) return false;
        return _rects_overlap(b, tileRect);
    }

    function _geometry_options(cfg) {
        return {
            penEffectMode: cfg.penEffectMode,
            penMinWidthRatio: cfg.penMinWidthRatio,
            penWidth: cfg.penWidth,
            eraserSize: cfg.eraserSize,
            penColor: cfg.penColor,
            ellipseStrokeEnabled: cfg.ellipseStrokeEnabled === true,
        };
    }

    function _cancel_idle_shrink() {
        if (idleShrinkTimerId != null) { clearTimeout(idleShrinkTimerId); idleShrinkTimerId = null; }
    }

    function _schedule_idle_shrink() {
        _cancel_idle_shrink();
        idleShrinkTimerId = setTimeout(() => {
            idleShrinkTimerId = null;
            for (const info of tileInfos) {
                if (info.renderer && info.dpr > 1 && info.ready) {
                    // downgrade non-visible tiles lazily by marking; actual resize happens on next use
                }
            }
        }, IDLE_SHRINK_MS);
    }

    function teardown() {
        _cancel_idle_shrink();
        if (dprSettleTimerId != null) { clearTimeout(dprSettleTimerId); dprSettleTimerId = null; }
        if (upgradeRafId != null) { cancelAnimationFrame(upgradeRafId); upgradeRafId = null; }
        upgradeToken++;
        upgradeQueue = null;
        queuedUpgradeKeys.clear();
        for (const info of tileInfos) {
            try { info.renderer?.destroy?.(); } catch { /* noop */ }
            info.renderer = null;
            if (info.canvas && info.canvas.parentNode) {
                try { info.canvas.parentNode.removeChild(info.canvas); } catch { /* noop */ }
            }
            info.canvas = null;
            info.ready = false;
            info.dirty = true;
            info.dpr = 1;
        }
        allDirty = true;
        sharedDevice = null;
        sharedPipelines = null;
        sharedMaxTexDim = 0;
    }

    function _tile_render_opts(info, view, opts) {
        const canvasSpace = !!(view && view.space === VIEW_SPACE_CANVAS);
        const viewScale = canvasSpace ? 1 : ((view && Number.isFinite(view.scale)) ? view.scale : 1);
        const viewOffsetX = canvasSpace ? 0 : ((view && Number.isFinite(view.canvasX)) ? view.canvasX : 0);
        const viewOffsetY = canvasSpace ? 0 : ((view && Number.isFinite(view.canvasY)) ? view.canvasY : 0);
        const tileX = info.rect ? info.rect.x : (info.col * _tile_dimensions().tw);
        const tileY = info.rect ? info.rect.y : (info.row * _tile_dimensions().th);
        const ox = -tileX * viewScale + viewOffsetX;
        const oy = -tileY * viewScale + viewOffsetY;
        return Object.assign({}, opts, {
            scale: viewScale,
            offsetX: ox === 0 ? 0 : ox,
            offsetY: oy === 0 ? 0 : oy,
            // 全局坐标裁剪（world-space）：避免 renderer 默认按本地 tile 画布(0..w,0..h)误裁掉全局坐标笔画
            cullToViewport: true,
            cullSpace: 'world',
            visibleRect: { x: tileX, y: tileY, width: info.rect.width, height: info.rect.height, padding: 0 },
        });
    }

    async function _render_tile(info, strokes, view, opts, dpr, precomputedBounds) {
        const t0 = _now();
        const r = await _ensure_tile_renderer(info, dpr);
        const tEnsure = _now();
        const renderOpts = _tile_render_opts(info, view, opts);
        // 裁剪到当前瓦片：renderer 的 _canvas_rect() 是 tile-local(0..w,0..h)，
        // 但笔画坐标是全局 canvas 坐标；不能把全局 tile rect 交给 renderer 去与 local full 求交。
        const tileStrokes = [];
        for (let i = 0; i < strokes.length; i++) {
            const s = strokes[i];
            const sb = precomputedBounds ? precomputedBounds[i] : undefined;
            if (sb === null) continue; // cheap reject: no bounds
            if (sb !== undefined && sb !== null && !_rects_overlap(sb, info.rect)) continue; // cheap AABB reject
            if (_stroke_intersects_tile(s, info.rect, opts, sb === undefined ? undefined : sb)) tileStrokes.push(s);
        }
        const tFilter = _now();
        const ok = await r.render_document(tileStrokes, renderOpts);
        const tRender = _now();
        if (!ok) {
            const cause = r.init_error ? `：${r.init_error.message || r.init_error}` : (r.destroyed ? '：渲染器已销毁' : '');
            throw new Error(`document 渲染失败${cause}`);
        }
        info.dirty = false;
        _perf_log(`render_tile tile=${info.key} strokes=${tileStrokes.length}/${strokes.length} dpr=${dpr}`, tRender - t0, {
            tile: info.key, strokes: tileStrokes.length, total: strokes.length, dpr,
            ensureMs: +(tEnsure - t0).toFixed(2), filterMs: +(tFilter - tEnsure).toFixed(2), renderMs: +(tRender - tFilter).toFixed(2),
            rect: info.rect ? { w: info.rect.width, h: info.rect.height } : null,
        });
        return r.last_frame || null;
    }

    async function add_stroke(stroke, view = {}) {
            return _serialize_render(async () => {
            if (destroyed) return false;
            if (!is_enabled()) { teardown(); return false; }
            if (failed) return false;
            if (!stroke || typeof stroke !== 'object') return false;
            _sync_tile_grid_from_config();

            const cfg = getConfig() || {};
            const st = getState() || {};
            const scale = (view && Number.isFinite(view.scale)) ? view.scale : (Number.isFinite(st.scale) ? st.scale : 1);
            lastGoodScale = scale;
            const dpr = (view && Number.isFinite(view.dpr) && view.dpr > 0) ? view.dpr : calc_annotation_dpr(scale, cfg);
            const opts = _geometry_options(cfg);
            const t0 = _now();

            _ensure_tile_rects();
            const visible = _visible_keys(view);
            const strokeBounds = _stroke_bounds(stroke, opts);
            const affected = [];
            if (strokeBounds) {
                for (const info of tileInfos) {
                    // Cheap AABB reject before any heavier per-tile work.
                    if (!_rects_overlap(strokeBounds, info.rect)) continue;
                    if (_stroke_intersects_tile(stroke, info.rect, opts, strokeBounds)) affected.push(info);
                }
            }
            if (affected.length === 0) {
                lastStats = Object.assign(_zero_stats(), { strokes: 1, runs: 1, lastFrameMs: _elapsed(t0), tilesRendered: 0 });
                return true;
            }

            // Mark offscreen affected tiles dirty and bail early if nothing visible is affected.
            let hasVisibleAffected = false;
            for (const info of affected) {
                if (visible.has(info.key)) { hasVisibleAffected = true; }
                else { info.dirty = true; }
            }
            if (!hasVisibleAffected) {
                if (allDirty) allDirty = tileInfos.some((t) => t.dirty);
                lastStats = Object.assign(_zero_stats(), { strokes: 1, runs: 1, tilesRendered: 0, lastFrameMs: _elapsed(t0) });
                return true;
            }

            try {
                let renderedTiles = 0;
                let list = null;
                let listBounds = null;
                const ensureListAndBounds = () => {
                    if (list) return;
                    list = Array.isArray(getStrokes?.()) ? getStrokes() : [];
                    listBounds = new Array(list.length);
                    for (let i = 0; i < list.length; i++) listBounds[i] = _stroke_bounds(list[i], opts);
                };
                for (const info of affected) {
                    const isVisible = visible.has(info.key);
                    if (!isVisible) {
                        // 不可见瓦片保持 dirty，进入视野时由完整渲染补齐
                        info.dirty = true;
                        continue;
                    }
                    const canAppend = info.ready && !info.dirty && info.dpr === dpr && info.renderer;
                    const tTile = _now();
                    if (canAppend) {
                        if (info.canvas) {
                            info.canvas.style.visibility = '';
                            info.canvas.style.position = 'absolute';
                            info.canvas.style.left = info.rect.x + 'px';
                            info.canvas.style.top = info.rect.y + 'px';
                            info.canvas.style.width = info.rect.width + 'px';
                            info.canvas.style.height = info.rect.height + 'px';
                        }
                        const renderOpts = _tile_render_opts(info, view, opts);
                        const ok = await info.renderer.render_strokes([stroke], renderOpts);
                        if (!ok) {
                            const cause = info.renderer.init_error ? `：${info.renderer.init_error.message || info.renderer.init_error}` : '';
                            throw new Error(`增量渲染失败${cause}`);
                        }
                        renderedTiles++;
                        _perf_log(`add_stroke.append tile=${info.key} dpr=${dpr}`, _now() - tTile, { tile: info.key, dpr, append: true });
                    } else {
                        // 瓦片未就绪/脏/需升降 DPR：回退到该瓦片的文档级渲染（仅受影响瓦片）
                        ensureListAndBounds();
                        if (info.canvas) {
                            info.canvas.style.visibility = '';
                            info.canvas.style.position = 'absolute';
                            info.canvas.style.left = info.rect.x + 'px';
                            info.canvas.style.top = info.rect.y + 'px';
                            info.canvas.style.width = info.rect.width + 'px';
                            info.canvas.style.height = info.rect.height + 'px';
                        }
                        await _render_tile(info, list, view, opts, dpr, listBounds);
                        renderedTiles++;
                        _perf_log(`add_stroke.rebuild tile=${info.key} dpr=${dpr}`, _now() - tTile, { tile: info.key, dpr, append: false, dirty: info.dirty, ready: info.ready });
                    }
                }
                const totalMs = _elapsed(t0);
                if (allDirty) allDirty = tileInfos.some((t) => t.dirty);
                lastStats = Object.assign(_zero_stats(), {
                    strokes: 1,
                    runs: 1,
                    tilesRendered: renderedTiles,
                    lastFrameMs: totalMs,
                });
                _perf_log(`add_stroke.total affected=${affected.length} rendered=${renderedTiles}`, totalMs, { affected: affected.length, rendered: renderedTiles, dpr, scale, allDirty });
                return true;
            } catch (err) {
                _warn('[wgpu-integration] WebGPU 增量渲染失败，回退 Canvas2D 渲染：', err);
                failed = true;
                failReason = err && err.message ? err.message : String(err);
                teardown();
                lastStats = Object.assign(_zero_stats(), { lastFrameMs: _elapsed(t0) });
                if (typeof onRuntimeFailure === 'function') {
                    try { onRuntimeFailure(failReason); } catch { /* noop */ }
                }
                return false;
            }
            });
        }

    async function render_all(strokes, view = {}) {
        return _serialize_render(async () => {
        if (destroyed) return false;
        if (!is_enabled()) { teardown(); return false; }
        if (failed) return false;
        _sync_tile_grid_from_config();

        if (probe_enabled()) probe_frame_begin();
        const cfg = getConfig() || {};
        const st = getState() || {};
        const scale = (view && Number.isFinite(view.scale)) ? view.scale : (Number.isFinite(st.scale) ? st.scale : 1);
        lastGoodScale = scale;
        const dpr = (view && Number.isFinite(view.dpr) && view.dpr > 0) ? view.dpr : calc_annotation_dpr(scale, cfg);
        const list = Array.isArray(strokes) ? strokes : [];
        const t0 = (typeof performance !== 'undefined' && performance.now) ? performance.now() : Date.now();
        if (probe_enabled()) probe_mark('integration:resolve_view');

        _ensure_tile_rects();
        const visible = _visible_keys(view);
        const bounds = view && view.bounds ? view.bounds : null;
        if (bounds) {
            // Bounds-limited render: only mark intersecting tiles dirty; keep others as-is.
            allDirty = false;
            _mark_bounds_dirty(bounds, 2);
        } else if (!view || view._tileDirtyOnly !== true) {
            // 无 bounds = 全量重绘（与 Canvas2D render_all() 语义一致）
            _mark_all_dirty();
        }
        // _tileDirtyOnly: sync_view 已按 DPR/可见性标记 dirty，不强制全脏
        if (allDirty) for (const info of tileInfos) info.dirty = true;

        if (list.length === 0) {
            for (const info of tileInfos) {
                if (info.renderer) { try { info.renderer.reset_surface(); } catch { /* noop */ } }
                if (info.canvas) info.canvas.style.visibility = 'hidden';
                info.dirty = true;
            }
            allDirty = true;
            lastStats = Object.assign(_zero_stats(), { lastFrameMs: _elapsed(t0) });
            if (probe_enabled()) { probe_count('render_all_calls'); probe_count('render_all_empty'); probe_frame_end(); }
            return true;
        }

        try {
            const opts = _geometry_options(cfg);
            if (probe_enabled()) probe_mark('integration:split_runs');
            const agg = _zero_stats();
            let runCount = 0;
            let prevKind = null;
            for (let i = 0; i < list.length; i++) {
                const s = list[i];
                if (!s || typeof s !== 'object') continue;
                const kind = s.type === 'erase' ? 'erase' : 'draw';
                if (kind !== prevKind) { runCount++; prevKind = kind; }
            }
            agg.runs = runCount;
            agg.strokes = list.length;
            if (probe_enabled()) { probe_count('runs', runCount); probe_count('strokes', list.length); }

            // Precompute stroke bounds once for cheap tile filtering.
            const strokeBoundsList = new Array(list.length);
            for (let i = 0; i < list.length; i++) strokeBoundsList[i] = _stroke_bounds(list[i], opts);

            let renderedTiles = 0;
            const renderOrder = cachedRenderOrder.length === tileInfos.length ? cachedRenderOrder : tileInfos;
            const renderTiles = async () => {
                for (const info of renderOrder) {
                    const isVisible = visible.has(info.key);
                    const wasDirty = allDirty || info.dirty;
                    // Skip non-visible tiles early (defer until visible).
                    if (!isVisible) continue;
                    // When bounds are provided, skip non-intersecting tiles early.
                    if (bounds) {
                        const pad = 2;
                        const b = {
                            minX: (bounds.minX ?? bounds.x ?? 0) - pad,
                            minY: (bounds.minY ?? bounds.y ?? 0) - pad,
                            maxX: (bounds.maxX ?? ((bounds.x ?? 0) + (bounds.width ?? 0))) + pad,
                            maxY: (bounds.maxY ?? ((bounds.y ?? 0) + (bounds.height ?? 0))) + pad,
                        };
                        if (!_rects_overlap(info.rect, b)) continue;
                    }
                    // Skip non-visible/non-dirty tiles (already handled by visibility + dirty checks).
                    if (!wasDirty && info.ready && info.dpr === dpr) continue;
                    if (info.canvas) {
                        info.canvas.style.visibility = '';
                        info.canvas.style.position = 'absolute';
                        info.canvas.style.left = info.rect.x + 'px';
                        info.canvas.style.top = info.rect.y + 'px';
                        info.canvas.style.width = info.rect.width + 'px';
                        info.canvas.style.height = info.rect.height + 'px';
                    }
                    const frame = await _render_tile(info, list, view, opts, dpr, strokeBoundsList);
                    renderedTiles++;
                    if (probe_enabled()) probe_count('render_calls');
                    if (frame) {
                        agg.drawCalls += frame.drawCalls || 0;
                        agg.eraseCalls += frame.eraseCalls || 0;
                        agg.compositeCalls += frame.compositeCalls || 0;
                        agg.triangles += frame.triangles || 0;
                        agg.vertices += frame.vertices || 0;
                    }
                }
            };

            if (probe_enabled()) probe_mark('integration:stats');
            // renderer.render_document() opens its own frame; wrapping the whole tile loop
            // records integration:render_document into the decision frame (same as old single-surface).
            await probe_measure_async('integration:render_document', renderTiles);

            // schedule deferred DPR upgrades for non-visible tiles
            upgradeQueue = [];
            for (const info of tileInfos) {
                if (!visible.has(info.key) && info.ready && info.dpr !== dpr) {
                    upgradeQueue.push(info);
                    queuedUpgradeKeys.add(info.key);
                }
            }
            upgradeTargetDpr = dpr;
            const token = ++upgradeToken;
            if (upgradeQueue.length > 0) {
                if (upgradeRafId != null) cancelAnimationFrame(upgradeRafId);
                const pump = async () => {
                    upgradeRafId = null;
                    if (token !== upgradeToken || destroyed || failed) { upgradeQueue = null; queuedUpgradeKeys.clear(); return; }
                    if (upgradeTargetDpr !== dpr) { upgradeQueue = null; queuedUpgradeKeys.clear(); return; }
                    let budget = TILE_UPGRADE_BATCH;
                    while (budget-- > 0 && upgradeQueue && upgradeQueue.length > 0) {
                        const info = upgradeQueue.shift();
                        queuedUpgradeKeys.delete(info.key);
                        if (!info || destroyed || failed) continue;
                        if (token !== upgradeToken) continue;
                        if (upgradeTargetDpr !== dpr || info.dpr === dpr) continue;
                        if (_visible_keys(view).has(info.key)) continue;
                        try {
                            if (info.canvas) info.canvas.style.visibility = '';
                            await _render_tile(info, Array.isArray(getStrokes?.()) ? getStrokes() : list, view, opts, upgradeTargetDpr || dpr);
                        } catch { /* skip deferred tile */ }
                    }
                    if (token === upgradeToken && upgradeQueue && upgradeQueue.length > 0) upgradeRafId = requestAnimationFrame(() => { pump().catch(() => {}); });
                    else if (!upgradeQueue || upgradeQueue.length === 0) { queuedUpgradeKeys.clear(); }
                };
                upgradeRafId = requestAnimationFrame(() => { pump().catch(() => {}); });
            } else {
                queuedUpgradeKeys.clear();
            }

            allDirty = false;
            agg.lastFrameMs = _elapsed(t0);
            agg.tilesRendered = renderedTiles;
            lastStats = agg;
            _perf_log(`render_all.total tilesRendered=${renderedTiles}/${tileInfos.length} strokes=${list.length} dpr=${dpr}`, agg.lastFrameMs, {
                tilesRendered: renderedTiles, tileCount: tileInfos.length, strokes: list.length, dpr, scale,
                visible: visible.size, bounds: bounds ? { ...bounds } : null,
            });
            if (probe_enabled()) { probe_count('render_all_calls'); probe_count('tiles_rendered', renderedTiles); probe_frame_end(); }
            return true;
        } catch (err) {
            _warn('[wgpu-integration] WebGPU 批注渲染失败，回退 Canvas2D 渲染：', err);
            if (probe_enabled()) probe_frame_end();
            failed = true;
            failReason = err && err.message ? err.message : String(err);
            teardown();
            lastStats = Object.assign(_zero_stats(), { lastFrameMs: _elapsed(t0) });
            if (typeof onRuntimeFailure === 'function') {
                try { onRuntimeFailure(failReason); } catch { /* noop */ }
            }
            return false;
        }
        });
    }

    function sync_view(view = {}) {
        if (destroyed || failed || !is_enabled()) return false;
        const anyReady = tileInfos.some((t) => t.ready || t.canvas);
        if (!anyReady) return false;
        if (probe_enabled()) { probe_frame_begin(); probe_count('sync_view_calls'); }
        const cfg = getConfig() || {};
        const st = getState() || {};
        const scale = (view && Number.isFinite(view.scale)) ? view.scale : (Number.isFinite(st.scale) ? st.scale : 1);
        const dpr = (view && Number.isFinite(view.dpr) && view.dpr > 0) ? view.dpr : calc_annotation_dpr(scale, cfg);
        _ensure_tile_rects();
        const visible = _visible_keys(view);
        let need = false;
        for (const info of tileInfos) {
            if (!info.ready) { if (visible.has(info.key)) need = true; continue; }
            if (info.dpr !== dpr && visible.has(info.key)) { need = true; break; }
            if (info.dirty && visible.has(info.key)) { need = true; break; }
        }
        // DPR 变化才需要按新分辨率重绘（同 DPR 仅缩放由 CSS transform 处理）
        // DPR change: resize/recreate visible tiles immediately; keep offscreen deferred.
        let dprChangedVisible = false;
        for (const info of tileInfos) {
            if (!info.ready || info.dpr === dpr) continue;
            if (visible.has(info.key)) {
                info.dirty = true;
                dprChangedVisible = true;
            }
            // Offscreen DPR mismatch is handled by render_all deferred upgrade queue.
        }
        if (dprChangedVisible) need = true;
        lastDprScale = scale;
        if (!need) { if (probe_enabled()) { probe_count('sync_view_dedup'); probe_frame_end(); } return true; }
        if (probe_enabled()) probe_frame_end();
        const strokes = Array.isArray(getStrokes?.()) ? getStrokes() : [];
        const v2 = Object.assign({}, view, { _tileDirtyOnly: true });
        render_all(strokes, v2).catch(() => { /* handled inside */ });
        return true;
    }

    async function prewarm(view = {}) {
        if (destroyed || failed || !is_enabled()) return false;
        _sync_tile_grid_from_config();
        return probe_measure_async('prewarm:total', async () => {
            try {
                const cfg = getConfig() || {};
                const st = getState() || {};
                const scale = (view && Number.isFinite(view.scale)) ? view.scale : (Number.isFinite(st.scale) ? st.scale : 1);
                const dpr = (view && Number.isFinite(view.dpr) && view.dpr > 0) ? view.dpr : calc_annotation_dpr(scale, cfg);
                _ensure_tile_rects();
                // Pre-create renderers for currently visible tiles (or first tile) at current DPR.
                // If no visibleRect is provided, avoid prewarming all tiles; use the first tile.
                const visible = (view && view.visibleRect) ? _visible_keys(view) : new Set([tileInfos[0]?.key].filter(Boolean));
                const targets = tileInfos.filter((info) => visible.has(info.key));
                const list = targets.length > 0 ? targets : (tileInfos[0] ? [tileInfos[0]] : []);
                let first = true;
                for (const info of list) {
                    if (!info) continue;
                    const ensure = () => _ensure_tile_renderer(info, dpr);
                    if (first) {
                        await probe_measure_async('prewarm:surface', ensure);
                        first = false;
                    } else {
                        await ensure();
                    }
                }
                // Do not mark tiles dirty incorrectly: _ensure_tile_renderer marks dirty only when
                // a tile is newly created/resized. Existing clean tiles remain clean.
                return true;
            } catch (err) {
                _warn('[wgpu-integration] GPU 预热失败（首笔渲染时重试）：', err);
                teardown();
                return false;
            }
        });
    }

    function destroy() {
        if (destroyed) return;
        destroyed = true;
        teardown();
    }

    const api = {
        get enabled() { return is_enabled(); },
        get available() { return is_enabled() && !failed; },
        get failed() { return failed; },
        get fail_reason() { return failReason; },
        get destroyed() { return destroyed; },
        get canvas() { return tileInfos.find((t) => t.canvas)?.canvas || null; },
        get canvases() { return tileInfos.map((t) => t.canvas).filter(Boolean); },
        get backend() { return 'webgpu'; },
        get_shared_gpu_resources() {
            // return live resources (captured from first initialized tile) for reuse by other surfaces
            return {
                device: sharedDevice || null,
                pipelines: sharedPipelines || null,
                maxTexDim: sharedMaxTexDim || 0,
            };
        },
        get stats() {
            const readyTile = tileInfos.find((t) => t.ready) || tileInfos[0];
            const appliedW = readyTile?.ready ? _get_dims().w : 0;
            const appliedH = readyTile?.ready ? _get_dims().h : 0;
            const appliedDpr = readyTile?.ready ? (readyTile.dpr || 0) : 0;
            return Object.assign({}, lastStats, {
                failed,
                tiled: true,
                tileCount: tileInfos.length,
                tileCols,
                tileRows,
                surface: { w: appliedW, h: appliedH, dpr: appliedDpr },
            });
        },
        set_tile_grid(cols, rows) {
            const next = _resolve_tile_grid({ tileCols: cols, tileRows: rows }, {});
            if (next.cols === tileCols && next.rows === tileRows) return false;
            for (const info of tileInfos) {
                try { info.renderer?.destroy?.(); } catch { /* noop */ }
                if (info.canvas && info.canvas.parentNode) {
                    try { info.canvas.parentNode.removeChild(info.canvas); } catch { /* noop */ }
                }
            }
            tileCols = next.cols;
            tileRows = next.rows;
            _build_tile_infos();
            return true;
        },
        add_stroke,
        render_all,
        sync_view,
        prewarm,
        destroy,
    };
    return api;
}
