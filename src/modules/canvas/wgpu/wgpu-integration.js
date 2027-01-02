/**
 * WebGPU 批注渲染 — 接入层（分块瓦片版，对齐 Canvas2D tile renderer）
 *
 * 职责：
 *  - 4x4 WebGPU 瓦片画布：lazy 创建并 append 到 container（canvasWrapper），
 *    每个瓦片独立 canvas + renderer（共享同一 GPU device/pipelines）。
 *  - 高缩放优化（照搬 Canvas2D）：只渲染可见瓦片，离屏瓦片进入视口时再升级 DPR；
 *    按脏边界/可见性决定重建范围；增量 stroke bounds 索引 + 边缘呈现子矩形。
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

/** 缩放中途触发降 DPR 缓冲的过冲倍率：已存 DPR ≥ 目标 DPR × 该倍率才降档 */
export const ZOOM_DPR_DECAY_RATIO = 1.5;

/**
 * 缩放中途的“降 DPR 缓冲”档位。
 *
 * 不在每次滚轮/捏合 tick 都跟随目标 DPR 重建瓦片（那会在 D3D12 上逐帧
 * ResizeBuffers，并对可见瓦片造成重建闪烁）。仅当已存瓦片 DPR 相对当前
 * 目标 DPR 过冲 ≥ ZOOM_DPR_DECAY_RATIO 时，降到 max(目标, 当前 / 2) 并按
 * dprStep 向上取整的中间缓冲档：
 *   - 视口面积每扩大约 2.25 倍才降一次档，旧瓦片表面积同步缩小约 2.25 倍，
 *     新进入视口瓦片的显存增量被旧瓦片释放抵消，缩放中总显存近似恒定；
 *   - 已存 DPR 不高于目标时原样返回，缩放中途永不升级（清晰度升级留给缩放收尾）。
 *
 * @param {number} targetDpr 当前缩放对应的目标 DPR
 * @param {number} currentDpr 瓦片当前已存 DPR
 * @param {Object} [cfg] 配置（dprStep / dprMin）
 * @returns {number} 降档后的 DPR；未触发时返回 currentDpr
 */
export function calc_zoom_buffer_dpr(targetDpr, currentDpr, cfg = {}) {
    const cur = Number(currentDpr);
    const target = Number(targetDpr);
    if (!(cur > 0) || !Number.isFinite(cur)) return currentDpr;
    if (!Number.isFinite(target) || !(cur > target)) return cur;
    // 诊断/AB 开关：置 false 可关闭缩放中途降档（用于探针对比降档带来的显存收益与重建开销）
    if (cfg && cfg.wgpuZoomDprBuffer === false) return cur;
    if (cur < target * ZOOM_DPR_DECAY_RATIO) return cur;
    const step = Number(cfg && cfg.dprStep) > 0 ? Number(cfg.dprStep) : 0.25;
    const minDpr = Number(cfg && cfg.dprMin) > 0 ? Number(cfg.dprMin) : 1;
    let next = Math.max(target, cur / 2);
    next = Math.ceil(next / step - 1e-9) * step;
    if (next < minDpr) next = Math.max(minDpr, target);
    if (!(next < cur)) return cur;
    return next;
}

/**
 * 高缩放「视口窗口表面」阈值：瓦片整块离屏表面物理像素超过该值才启用窗口。
 * 4K 画布 4×4 瓦片在 4x DPR 下每块 3840×2160 ≈ 8.3M px（33MB），而视口仅
 * 1280×800 ≈ 1M px（4MB）——整块分配约 8 倍浪费；小表面（测试/低缩放）开窗
 * 无收益，保持整块瓦片语义不变。
 */
export const WINDOW_MIN_SURFACE_PX = 1024 * 1024;
/** 窗口相对可见交集的余量（按交集尺寸的每边比例扩展）：平移在余量内零重绘 */
const WINDOW_MARGIN = 0.2;
/**
 * 窗口物理尺寸档位（相对「视口物理尺寸」= 屏幕尺寸 × baseDpr 的倍数）。
 * 以物理像素（而非瓦片逻辑比例）定档：缩放中目标 DPR 变化时窗口逻辑尺寸随之
 * 换算、物理纹理尺寸保持不变 → 降档不触发纹理重建/交换链 Resize，只重绘。
 */
const WINDOW_REF_FACTORS = [1.25, 1.75, 2.5, 3.5, 5, 7, 10];
/** 可见交集占瓦片面积达到该比例时不启用窗口（整块基本可见，开窗无收益） */
const WINDOW_SKIP_FRACTION = 0.65;
/** 窗口沿瓦片内可滑动余量的量化格数（平移每跨过 1/4 余量才重定位一次窗口） */
const WINDOW_SLIDE_STEPS = 4;
/** 每帧瓦片渲染时间预算（ms）：新建/补齐多块瓦片时分帧渲染，避免单帧长卡顿；<=0 关闭 */
const DEFAULT_FRAME_BUDGET_MS = 12;

function _now() {
    return (typeof performance !== 'undefined' && performance.now) ? performance.now() : Date.now();
}

/** 让出当前帧（缩略：浏览器 rAF；无 rAF 的测试环境退回 setTimeout 0） */
function _yield_frame() {
    if (typeof requestAnimationFrame === 'function') {
        return new Promise((resolve) => { requestAnimationFrame(() => resolve()); });
    }
    return new Promise((resolve) => setTimeout(resolve, 0));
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
    // 渲染代次：新视图/新渲染请求递增，分帧渲染据此让出并中止过期排队任务
    let renderEpoch = 0;
    // 交互代次：笔迹追加（add_stroke）递增，分帧渲染遇笔迹请求立即中止并安排补绘
    let interactiveEpoch = 0;
    let _lastView = null;
    let _compactTimer = null;
    let _dirtyFlushTimer = null;

    // shared GPU resources (can be injected to reuse device/pipelines across surfaces)
    const getSharedGpuResources = typeof options.getSharedGpuResources === 'function' ? options.getSharedGpuResources : null;
    const strokeBoundsCache = new WeakMap();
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
    let renderChain = Promise.resolve();
    let cachedRenderOrder = [];
    const strokeSpatialIndex = {
        source: null,
        configKey: '',
        entries: [],
        bounds: [],
        buckets: new Map(),
        runCount: 0,
        lastKind: null,
    };

    function _serialize_render(task) {
        const run = renderChain.then(task, task);
        renderChain = run.catch(() => {});
        return run;
    }

    function _build_tile_infos() {
        tileInfos.length = 0;
        tileMap.clear();
        _reset_stroke_index();
        for (let r = 0; r < tileRows; r++) {
            for (let c = 0; c < tileCols; c++) {
                const info = {
                    col: c, row: r, key: _tile_key(c, r), rect: null, canvas: null, renderer: null,
                    dpr: 1, ready: false, dirty: true, surfaceWidth: 0, surfaceHeight: 0,
                    surfaceLogicalWidth: 0, surfaceLogicalHeight: 0,
                    pixelScaleX: 1, pixelScaleY: 1, presentRect: undefined,
                    // 表面覆盖的画布矩形（整瓦片或高缩放视口窗口）与上次实际渲染时的键
                    surfaceRect: null, renderedSurfaceKey: '',
                    strokeScratch: [],
                };
                tileInfos.push(info);
                tileMap.set(info.key, info);
            }
        }
        cachedRenderOrder = tileInfos.slice().sort((a, b) => (a.key === '0_0' ? 1 : b.key === '0_0' ? -1 : 0));
        allDirty = true;
    }
    _build_tile_infos();

    /** 释放单块瓦片的 GPU 资源与 DOM，保留 tileInfos 槽位（可按需重建） */
    function _release_tile(info) {
        try { info.renderer?.destroy?.(); } catch { /* noop */ }
        info.renderer = null;
        if (info.canvas && info.canvas.parentNode) {
            try { info.canvas.parentNode.removeChild(info.canvas); } catch { /* noop */ }
        }
        info.canvas = null;
        info.ready = false;
        info.dirty = true;
        info.dpr = 1;
        info.surfaceWidth = 0;
        info.surfaceHeight = 0;
        info.surfaceLogicalWidth = 0;
        info.surfaceLogicalHeight = 0;
        info.pixelScaleX = 1;
        info.pixelScaleY = 1;
        info.presentRect = undefined;
        info.surfaceRect = null;
        info.renderedSurfaceKey = '';
        info.strokeScratch.length = 0;
    }

    /**
     * 缩放收尾时释放视口外残留的高 DPR 瓦片（dpr > 当前目标 DPR）。
     * 高缩放平移时每块 4K@4x 离屏纹理即 33MB，缩放收尾若只升级可见瓦片，
     * 这些高分辨率表面会永久滞留在视口外。同 DPR 离屏瓦片保留以便平移复用。
     */
    function _evict_offscreen_tiles(visible, dpr) {
        for (const info of tileInfos) {
            if (info.ready && !visible.has(info.key) && info.dpr > dpr) {
                _release_tile(info);
                if (probe_enabled()) probe_count('settle_offscreen_evicted');
            }
        }
    }

    /**
     * 缩放中途（deferDpr）释放视口外、DPR 已显著过冲目标的高 DPR 瓦片。
     * 与可见瓦片共用同一 1.5x 过冲阈值，避免每个 tick 抖动；离屏瓦片不参与
     * 本帧呈现，直接释放无空白风险，且它们正是缩放中途显存峰值的主要来源。
     */
    function _evict_zoom_overshoot_offscreen(visible, dpr, cfg) {
        for (const info of tileInfos) {
            if (!info.ready || visible.has(info.key)) continue;
            if (calc_zoom_buffer_dpr(dpr, info.dpr, cfg) < info.dpr) {
                _release_tile(info);
                if (probe_enabled()) probe_count('zoom_offscreen_evicted');
            }
        }
    }

    function _sync_tile_grid_from_config() {
        const next = _resolve_tile_grid(options, getConfig() || {});
        if (next.cols === tileCols && next.rows === tileRows) return false;
        // remove old tile surfaces but keep shared GPU device/pipelines
        for (const info of tileInfos) _release_tile(info);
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

    /**
     * 推导画布空间的可见矩形：优先显式 visibleRect；否则按 canvasX/Y/scale +
     * screenW/H 推导（与 main_fetch_visible_rect 同源）。无屏幕信息时返回 null，
     * 由 _visible_keys 退化为全瓦片（兼容无 screenW/H 的测试/调用点）。
     */
    function _infer_visible_rect(view) {
        const vr = view && view.visibleRect;
        if (vr && [vr.x, vr.y, vr.width, vr.height].every(Number.isFinite)) return vr;
        const cfg = getConfig() || {};
        const st = getState() || {};
        const sw = Number(cfg.screenW);
        const sh = Number(cfg.screenH);
        if (!(sw > 0 && sh > 0)) return null;
        const rawScale = (view && Number.isFinite(view.scale)) ? view.scale : (Number.isFinite(st.scale) ? st.scale : 1);
        const s = Math.max(0.01, rawScale);
        const cx = (view && Number.isFinite(view.canvasX)) ? view.canvasX : (Number.isFinite(st.canvasX) ? st.canvasX : 0);
        const cy = (view && Number.isFinite(view.canvasY)) ? view.canvasY : (Number.isFinite(st.canvasY) ? st.canvasY : 0);
        const { w, h } = _get_dims();
        return {
            x: Math.max(0, -cx / s),
            y: Math.max(0, -cy / s),
            width: Math.min(w, sw / s),
            height: Math.min(h, sh / s),
        };
    }

    function _visible_keys(view) {
        const vr = _infer_visible_rect(view);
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
        for (const info of tileInfos) {
            info.rect = _tile_rect(info.col, info.row);
            if (!info.surfaceRect) {
                info.surfaceRect = { x: info.rect.x, y: info.rect.y, width: info.rect.width, height: info.rect.height };
            }
        }
    }

    /** 瓦片当前表面矩形（整瓦片或高缩放视口窗口） */
    function _surface_rect_of(info) {
        return info.surfaceRect || info.rect;
    }

    /** 表面是否处于高缩放窗口模式（小于整块瓦片） */
    function _is_windowed(info) {
        const sr = _surface_rect_of(info);
        return sr.width < info.rect.width - 1e-6 || sr.height < info.rect.height - 1e-6;
    }

    /**
     * 计算瓦片离屏表面覆盖的画布矩形（整瓦片或高缩放视口窗口）。
     *  - 整块表面物理像素不大（<= WINDOW_MIN_SURFACE_PX）或可见交集已占瓦片
     *    大部分（>= WINDOW_SKIP_FRACTION）→ 整块瓦片（旧行为）；
     *  - 否则取「可见交集 + 每边 25% 余量」，再从粗粒度档位（瓦片尺寸的同一比例）
     *    中选最小可容纳档位；位置沿可滑动余量按 1/4 量化。档位粗 → 缩放中窗口
     *    尺寸/位置变化次数少（每次变化才重建纹理与整窗重绘），平移在余量内零重绘。
     */
    function _planned_surface_rect(info, view, dpr, cfg) {
        const tile = info.rect;
        const full = { x: tile.x, y: tile.y, width: tile.width, height: tile.height };
        if (cfg && cfg.wgpuTileWindow === false) return full;
        const tilePxW = Math.max(1, Math.ceil(tile.width * dpr));
        const tilePxH = Math.max(1, Math.ceil(tile.height * dpr));
        if (!(tilePxW * tilePxH > WINDOW_MIN_SURFACE_PX)) return full;
        const vr = _infer_visible_rect(view);
        if (!vr) return full;
        const ix0 = Math.max(tile.x, vr.x);
        const iy0 = Math.max(tile.y, vr.y);
        const ix1 = Math.min(tile.x + tile.width, vr.x + vr.width);
        const iy1 = Math.min(tile.y + tile.height, vr.y + vr.height);
        if (!(ix1 > ix0) || !(iy1 > iy0)) return full;
        const iw = ix1 - ix0;
        const ih = iy1 - iy0;
        if (iw * ih >= tile.width * tile.height * WINDOW_SKIP_FRACTION) return full;
        // 参考视口物理尺寸（与缩放无关）：屏幕尺寸 × baseDpr
        const base = Number(cfg && cfg.baseDpr) > 0 ? Number(cfg.baseDpr) : 1;
        const refPxW = Math.max(1, (Number(cfg && cfg.screenW) > 0 ? Number(cfg.screenW) : vr.width) * base);
        const refPxH = Math.max(1, (Number(cfg && cfg.screenH) > 0 ? Number(cfg.screenH) : vr.height) * base);
        // 需求物理尺寸（交集 + 余量）
        const needPxW = Math.min(tilePxW, Math.ceil(iw * (1 + 2 * WINDOW_MARGIN) * dpr));
        const needPxH = Math.min(tilePxH, Math.ceil(ih * (1 + 2 * WINDOW_MARGIN) * dpr));
        const bucketPx = (needPx, tilePx, refPx) => {
            if (needPx >= tilePx) return tilePx;
            let f = WINDOW_REF_FACTORS[WINDOW_REF_FACTORS.length - 1];
            for (const cand of WINDOW_REF_FACTORS) {
                if (cand * refPx >= needPx) { f = cand; break; }
            }
            return Math.min(tilePx, Math.ceil(f * refPx));
        };
        let winPxW = bucketPx(needPxW, tilePxW, refPxW);
        let winPxH = bucketPx(needPxH, tilePxH, refPxH);
        // 滞回：当前窗口（逻辑）仍覆盖交集，且物理尺寸不过大（≤2.2×需求）→
        // 沿用当前物理尺寸（DPR 变化时逻辑尺寸随之换算，纹理物理尺寸不变 → 不重建）
        const cur = info.surfaceRect;
        if (cur && cur.width > 0 && cur.height > 0
            && (cur.width < tile.width - 1e-6 || cur.height < tile.height - 1e-6)) {
            const covers = cur.x <= ix0 + 1e-6 && cur.y <= iy0 + 1e-6
                && cur.x + cur.width >= ix1 - 1e-6 && cur.y + cur.height >= iy1 - 1e-6;
            const curPxW = Math.round((info.ready ? info.surfaceWidth : cur.width * dpr) || 0);
            const curPxH = Math.round((info.ready ? info.surfaceHeight : cur.height * dpr) || 0);
            if (covers && curPxW > 0 && curPxH > 0
                && curPxW <= needPxW * 2.2 + 2 && curPxH <= needPxH * 2.2 + 2) {
                winPxW = Math.min(tilePxW, curPxW);
                winPxH = Math.min(tilePxH, curPxH);
            }
        }
        if (winPxW >= tilePxW && winPxH >= tilePxH) return full;
        const width = winPxW / dpr;
        const height = winPxH / dpr;
        const slackX = Math.max(0, tile.width - width);
        const slackY = Math.max(0, tile.height - height);
        const snap = (slack, want) => {
            if (!(slack > 0)) return 0;
            const step = slack / WINDOW_SLIDE_STEPS;
            const k = Math.round(want / step);
            return Math.max(0, Math.min(WINDOW_SLIDE_STEPS, k)) * step;
        };
        const x = tile.x + snap(slackX, (ix0 + ix1) / 2 - width / 2 - tile.x);
        const y = tile.y + snap(slackY, (iy0 + iy1) / 2 - height / 2 - tile.y);
        return { x, y, width, height };
    }

    /** 把规划后的表面矩形应用到瓦片；发生变化时标脏并要求整窗重绘 */
    function _apply_surface_rect(info, view, dpr, cfg) {
        _ensure_tile_rects();
        const next = _planned_surface_rect(info, view, dpr, cfg);
        const cur = info.surfaceRect;
        if (cur && cur.x === next.x && cur.y === next.y
            && cur.width === next.width && cur.height === next.height) return false;
        info.surfaceRect = next;
        info.dirty = true;
        if (probe_enabled()) {
            probe_count(next.width < info.rect.width - 1e-6 || next.height < info.rect.height - 1e-6
                ? 'window_enter' : 'window_exit');
        }
        return true;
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
        const sr = _surface_rect_of(info);
        if (el.style) {
            el.style.position = 'absolute';
            el.style.left = sr.x + 'px';
            el.style.top = sr.y + 'px';
            el.style.width = sr.width + 'px';
            el.style.height = sr.height + 'px';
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

    async function _ensure_tile_renderer(info, dpr, view) {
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
        const sr = _surface_rect_of(info);
        const needResize = !info.ready || info.dpr !== dpr
            || info.surfaceLogicalWidth !== sr.width
            || info.surfaceLogicalHeight !== sr.height;
        // Always enforce tile placement/size (防止样式丢失导致 tile 堆叠在 0,0 造成错位)
        info.canvas.style.position = 'absolute';
        info.canvas.style.left = sr.x + 'px';
        info.canvas.style.top = sr.y + 'px';
        info.canvas.style.width = sr.width + 'px';
        info.canvas.style.height = sr.height + 'px';
        info.canvas.style.pointerEvents = 'none';
        info.canvas.style.zIndex = '3';
        info.canvas.style.backgroundColor = 'transparent';
        if (needResize) {
            // 一次 resize 直接带目标呈现矩形：旧流程先 set_present_rect(null) 把
            // 交换链设成整块瓦片（3840×2160），随后再收缩到视口——新建/降档瓦片
            // 每块多一次巨额 ResizeBuffers。
            const pw = Math.max(1, Math.ceil(sr.width * dpr));
            const ph = Math.max(1, Math.ceil(sr.height * dpr));
            const want = _present_rect_math(sr, _is_windowed(info), dpr, dpr, pw, ph, view);
            const res = info.renderer.resize(sr.width, sr.height, dpr, want.applicable ? want.rect : null);
            info.dpr = dpr;
            info.ready = true;
            info.dirty = true;
            // 表面物理尺寸取 resize 返回值（含纹理上限钳制），不再依赖交换链尺寸推导
            info.surfaceWidth = res.width;
            info.surfaceHeight = res.height;
            info.surfaceLogicalWidth = sr.width;
            info.surfaceLogicalHeight = sr.height;
            info.pixelScaleX = res.width / sr.width;
            info.pixelScaleY = res.height / sr.height;
            info.presentRect = res.presentRect;
            _apply_present_style(info);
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
        };
    }

    function teardown() {
        for (const info of tileInfos) _release_tile(info);
        allDirty = true;
        _reset_stroke_index();
        sharedDevice = null;
        sharedPipelines = null;
        sharedMaxTexDim = 0;
    }

    function _tile_render_opts(info, view, opts) {
        const canvasSpace = !!(view && view.space === VIEW_SPACE_CANVAS);
        const viewScale = canvasSpace ? 1 : ((view && Number.isFinite(view.scale)) ? view.scale : 1);
        const viewOffsetX = canvasSpace ? 0 : ((view && Number.isFinite(view.canvasX)) ? view.canvasX : 0);
        const viewOffsetY = canvasSpace ? 0 : ((view && Number.isFinite(view.canvasY)) ? view.canvasY : 0);
        const sr = info.rect ? _surface_rect_of(info) : null;
        const tileX = sr ? sr.x : (info.col * _tile_dimensions().tw);
        const tileY = sr ? sr.y : (info.row * _tile_dimensions().th);
        const surfW = sr ? sr.width : _tile_dimensions().tw;
        const surfH = sr ? sr.height : _tile_dimensions().th;
        const ox = -tileX * viewScale + viewOffsetX;
        const oy = -tileY * viewScale + viewOffsetY;
        return Object.assign({}, opts, {
            scale: viewScale,
            offsetX: ox === 0 ? 0 : ox,
            offsetY: oy === 0 ? 0 : oy,
            // 全局坐标裁剪（world-space）：避免 renderer 默认按本地 tile 画布(0..w,0..h)误裁掉全局坐标笔画
            cullToViewport: true,
            cullSpace: 'world',
            // 裁剪到表面矩形（整瓦片或高缩放窗口）：窗口外的笔画不参与本表面绘制
            visibleRect: { x: tileX, y: tileY, width: surfW, height: surfH, padding: 0 },
        });
    }

    function _cached_stroke_bounds(stroke, opts, cacheable) {
        if (!cacheable || !stroke || typeof stroke !== 'object') return _stroke_bounds(stroke, opts);
        const penWidth = Number(opts?.penWidth) || 0;
        const eraserSize = Number(opts?.eraserSize) || 0;
        const cached = strokeBoundsCache.get(stroke);
        if (cached && cached.penWidth === penWidth && cached.eraserSize === eraserSize) return cached.bounds;
        const bounds = _stroke_bounds(stroke, opts);
        strokeBoundsCache.set(stroke, { penWidth, eraserSize, bounds });
        return bounds;
    }

    function _reset_stroke_index(configKey = '') {
        strokeSpatialIndex.source = null;
        strokeSpatialIndex.configKey = configKey;
        strokeSpatialIndex.entries.length = 0;
        strokeSpatialIndex.bounds.length = 0;
        strokeSpatialIndex.buckets.clear();
        strokeSpatialIndex.runCount = 0;
        strokeSpatialIndex.lastKind = null;
    }

    function _tile_keys_for_bounds(bounds) {
        if (!bounds) return [];
        const { tw, th, w, h } = _tile_dimensions();
        if (bounds.minX > w || bounds.minY > h || bounds.maxX < 0 || bounds.maxY < 0) return [];
        const minX = Math.max(0, bounds.minX);
        const minY = Math.max(0, bounds.minY);
        const maxX = Math.min(w, bounds.maxX);
        const maxY = Math.min(h, bounds.maxY);
        const startCol = Math.max(0, Math.ceil(minX / tw) - 1);
        const endCol = Math.min(tileCols - 1, Math.floor(maxX / tw));
        const startRow = Math.max(0, Math.ceil(minY / th) - 1);
        const endRow = Math.min(tileRows - 1, Math.floor(maxY / th));
        const keys = [];
        for (let row = startRow; row <= endRow; row++) {
            for (let col = startCol; col <= endCol; col++) keys.push(_tile_key(col, row));
        }
        return keys;
    }

    function _remove_stroke_index_suffix(start) {
        while (strokeSpatialIndex.entries.length > start) {
            const entry = strokeSpatialIndex.entries.pop();
            strokeSpatialIndex.bounds.pop();
            for (const key of entry.keys) {
                const bucket = strokeSpatialIndex.buckets.get(key);
                if (!bucket) continue;
                if (bucket[bucket.length - 1] === entry) bucket.pop();
                else {
                    const position = bucket.lastIndexOf(entry);
                    if (position >= 0) bucket.splice(position, 1);
                }
                if (bucket.length === 0) strokeSpatialIndex.buckets.delete(key);
            }
        }
        const last = strokeSpatialIndex.entries[strokeSpatialIndex.entries.length - 1];
        strokeSpatialIndex.runCount = last ? last.runCountAfter : 0;
        strokeSpatialIndex.lastKind = last ? last.lastKindAfter : null;
    }

    function _append_stroke_index_entry(strokes, index, opts) {
        const stroke = strokes[index];
        const bounds = _cached_stroke_bounds(stroke, opts, index < strokes.length - 1);
        const keys = _tile_keys_for_bounds(bounds);
        const kind = stroke && typeof stroke === 'object'
            ? (stroke.type === 'erase' ? 'erase' : 'draw')
            : null;
        let runCountAfter = strokeSpatialIndex.runCount;
        if (kind && kind !== strokeSpatialIndex.lastKind) runCountAfter++;
        const lastKindAfter = kind || strokeSpatialIndex.lastKind;
        const entry = { stroke, bounds, keys, kind, runCountAfter, lastKindAfter };
        strokeSpatialIndex.entries.push(entry);
        strokeSpatialIndex.bounds.push(bounds);
        strokeSpatialIndex.runCount = runCountAfter;
        strokeSpatialIndex.lastKind = lastKindAfter;
        for (const key of keys) {
            let bucket = strokeSpatialIndex.buckets.get(key);
            if (!bucket) strokeSpatialIndex.buckets.set(key, bucket = []);
            bucket.push(entry);
        }
    }

    function _sync_stroke_index(strokes, opts) {
        const { w, h } = _tile_dimensions();
        const configKey = [w, h, tileCols, tileRows, Number(opts?.penWidth) || 0, Number(opts?.eraserSize) || 0].join(':');
        if (strokeSpatialIndex.configKey !== configKey) _reset_stroke_index(configKey);

        let start;
        if (strokeSpatialIndex.source === strokes) {
            start = Math.max(0, Math.min(strokes.length, strokeSpatialIndex.entries.length) - 1);
        } else {
            const common = Math.min(strokes.length, strokeSpatialIndex.entries.length);
            let prefix = 0;
            while (prefix < common && strokeSpatialIndex.entries[prefix].stroke === strokes[prefix]) prefix++;
            start = Math.max(0, prefix - 1);
        }
        _remove_stroke_index_suffix(start);
        for (let i = start; i < strokes.length; i++) _append_stroke_index_entry(strokes, i, opts);
        strokeSpatialIndex.source = strokes;
        return strokeSpatialIndex;
    }

    function _same_present_rect(a, b) {
        if (a === undefined) return false;
        if (a === null || b === null) return a === b;
        return a.x === b.x && a.y === b.y && a.w === b.w && a.h === b.h;
    }

    /**
     * 呈现矩形数学（物理像素，相对表面）。
     *  - 窗口表面（高缩放）：整窗作为交换链（presentRect=null）——窗口尺寸按档位
     *    稳定，缩放/平移中不逐帧 ResizeBuffers；
     *  - 整块瓦片表面：交换链只覆盖与视口的交集（presentRect），缩放进行中按
     *    64 物理像素网格向外放宽避免逐帧 ResizeBuffers。
     * @returns {{applicable:boolean, rect:({x:number,y:number,w:number,h:number}|null)}}
     */
    function _present_rect_math(surfaceRect, windowed, sx, sy, sw, sh, view) {
        if (windowed) return { applicable: true, rect: null };
        const vr = view && view.visibleRect;
        if (!vr || ![vr.x, vr.y, vr.width, vr.height].every(Number.isFinite)) {
            return { applicable: true, rect: null };
        }
        const x0 = Math.max(surfaceRect.x, vr.x);
        const y0 = Math.max(surfaceRect.y, vr.y);
        const x1 = Math.min(surfaceRect.x + surfaceRect.width, vr.x + vr.width);
        const y1 = Math.min(surfaceRect.y + surfaceRect.height, vr.y + vr.height);
        if (x1 <= x0 || y1 <= y0) return { applicable: false, rect: null };
        if (x0 === surfaceRect.x && y0 === surfaceRect.y
            && x1 === surfaceRect.x + surfaceRect.width && y1 === surfaceRect.y + surfaceRect.height) {
            return { applicable: true, rect: null };
        }
        let px = Math.max(0, Math.min(sw - 1, Math.round((x0 - surfaceRect.x) * sx)));
        let py = Math.max(0, Math.min(sh - 1, Math.round((y0 - surfaceRect.y) * sy)));
        let pw = Math.max(1, Math.min(sw - px, Math.round((x1 - x0) * sx)));
        let ph = Math.max(1, Math.min(sh - py, Math.round((y1 - y0) * sy)));
        if (view && view._deferredPresent) {
            // 缩放进行中：按 64 物理像素网格向外放宽，保证新视口完全覆盖且
            // 避免逐帧 ResizeBuffers（D3D12 上 ResizeBuffers 需等在途 Present）。
            const q = 64;
            const right = Math.min(sw, Math.ceil((px + pw) / q) * q);
            const bottom = Math.min(sh, Math.ceil((py + ph) / q) * q);
            px = Math.floor(px / q) * q;
            py = Math.floor(py / q) * q;
            pw = Math.max(1, right - px);
            ph = Math.max(1, bottom - py);
        }
        if (px === 0 && py === 0 && pw === sw && ph === sh) {
            return { applicable: true, rect: null };
        }
        return {
            applicable: true,
            rect: { x: px, y: py, w: pw, h: ph },
        };
    }

    function _desired_present_rect(info, view) {
        const sr = _surface_rect_of(info);
        const out = _present_rect_math(sr, _is_windowed(info),
            info.pixelScaleX || info.dpr || 1, info.pixelScaleY || info.dpr || 1,
            info.surfaceWidth, info.surfaceHeight, view);
        if (!(view && view._deferredPresent) || _is_windowed(info)) return out;
        if (out.rect === null) return out;
        const cur = info.presentRect;
        // 缩放中：交换链尺寸只增不减、按 1.25× 几何档增长，避免逐帧 ResizeBuffers
        if (cur === null || cur === undefined) return { applicable: true, rect: null };
        let w = out.rect.w;
        let h = out.rect.h;
        if (w <= cur.w && h <= cur.h) {
            w = cur.w;
            h = cur.h;
        } else {
            w = Math.min(info.surfaceWidth, Math.max(w, Math.ceil(cur.w * 1.25 / 64) * 64));
            h = Math.min(info.surfaceHeight, Math.max(h, Math.ceil(cur.h * 1.25 / 64) * 64));
        }
        if (w === out.rect.w && h === out.rect.h) return out;
        const x = Math.max(0, Math.min(info.surfaceWidth - w, out.rect.x));
        const y = Math.max(0, Math.min(info.surfaceHeight - h, out.rect.y));
        if (x === 0 && y === 0 && w === info.surfaceWidth && h === info.surfaceHeight) {
            return { applicable: true, rect: null };
        }
        return { applicable: true, rect: { x, y, w, h } };
    }

    function _apply_present_style(info) {
        if (!info.canvas || !info.rect) return;
        const sr = _surface_rect_of(info);
        const rect = info.presentRect;
        const sx = info.pixelScaleX || info.dpr || 1;
        const sy = info.pixelScaleY || info.dpr || 1;
        info.canvas.style.left = (sr.x + (rect ? rect.x / sx : 0)) + 'px';
        info.canvas.style.top = (sr.y + (rect ? rect.y / sy : 0)) + 'px';
        info.canvas.style.width = (rect ? rect.w / sx : sr.width) + 'px';
        info.canvas.style.height = (rect ? rect.h / sy : sr.height) + 'px';
    }

    function _apply_tile_present_rect(info, view) {
        const desired = _desired_present_rect(info, view);
        if (!desired.applicable) return false;
        let changed = false;
        if (!_same_present_rect(info.presentRect, desired.rect)) {
            info.presentRect = info.renderer.set_present_rect(desired.rect);
            changed = true;
        }
        _apply_present_style(info);
        return changed;
    }

    async function _render_tile(info, strokes, view, opts, dpr, precomputedBounds, indexedStrokeEntries) {
        const t0 = _now();
        _apply_surface_rect(info, view, dpr, getConfig() || {});
        const sr = _surface_rect_of(info);
        const surfaceKey = `${sr.x},${sr.y},${sr.width},${sr.height}@${dpr}`;
        const canTrustStablePrefix = !!(info.ready && info.renderer);
        const r = await _ensure_tile_renderer(info, dpr, view);
        const presentRectChanged = _apply_tile_present_rect(info, view);
        const tEnsure = _now();
        const renderOpts = _tile_render_opts(info, view, opts);
        // 表面窗口移动（等高缩放平移）后旧像素位置失效：必须整窗清空重绘（不重镶嵌/上传）
        if (info.renderedSurfaceKey !== surfaceKey) renderOpts.forceFull = true;
        // 裁剪到当前瓦片：renderer 的 _canvas_rect() 是 tile-local(0..w,0..h)，
        // 但笔画坐标是全局 canvas 坐标；不能把全局 tile rect 交给 renderer 去与 local full 求交。
        const tileStrokes = info.strokeScratch;
        const previousCount = tileStrokes.length;
        let candidateCount = 0;
        let stablePrefixCount = 0;
        let prefixMatches = true;
        const appendCandidate = (stroke) => {
            if (prefixMatches && candidateCount < previousCount && tileStrokes[candidateCount] === stroke) {
                stablePrefixCount++;
            } else {
                prefixMatches = false;
            }
            tileStrokes[candidateCount++] = stroke;
        };
        // 跨瓦片复用提示：仅落在多块瓦片的笔画几何会被邻块再次请求，交给共享缓存层保留；
        // 单瓦片笔画只镶嵌一次，不占紧缺的共享缓存（否则跨块笔画会被 LRU 冲掉重复镶嵌）
        const reusableStrokes = new Set();
        if (indexedStrokeEntries) {
            for (const entry of indexedStrokeEntries) {
                appendCandidate(entry.stroke);
                if (entry.keys && entry.keys.length > 1) reusableStrokes.add(entry.stroke);
            }
        } else {
            for (let i = 0; i < strokes.length; i++) {
                const s = strokes[i];
                const sb = precomputedBounds ? precomputedBounds[i] : undefined;
                if (sb === null) continue; // cheap reject: no bounds
                if (sb !== undefined && sb !== null && !_rects_overlap(sb, info.rect)) continue; // cheap AABB reject
                const bounds = sb === undefined ? _stroke_bounds(s, opts) : sb;
                if (_stroke_intersects_tile(s, info.rect, opts, bounds)) {
                    appendCandidate(s);
                    if (bounds && _tile_keys_for_bounds(bounds).length > 1) reusableStrokes.add(s);
                }
            }
        }
        tileStrokes.length = candidateCount;
        // 历史笔画提交后不可变；候选数组按引用核对前缀，尾笔始终保留签名校验。
        stablePrefixCount = canTrustStablePrefix
            ? Math.min(stablePrefixCount, Math.max(0, Math.min(previousCount, candidateCount) - 1))
            : 0;
        const tFilter = _now();
        const ok = await r.render_document(tileStrokes, renderOpts, { stablePrefixCount, reusableStrokes });
        if (ok) info.renderedSurfaceKey = surfaceKey;
        if (ok && presentRectChanged && !(r.last_frame?.compositeCalls > 0)) {
            if (!(await r.present_surface())) throw new Error('呈现驻留表面失败');
        }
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

    function add_stroke(stroke, view = {}) {
        interactiveEpoch++;
        return _serialize_render(async () => {
            if (destroyed) return false;
            if (!is_enabled()) { teardown(); return false; }
            if (failed) return false;
            if (!stroke || typeof stroke !== 'object') return false;
            _sync_tile_grid_from_config();
            _cancel_resident_compact();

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
                const ensureListAndBounds = () => {
                    if (list) return;
                    list = Array.isArray(getStrokes?.()) ? getStrokes() : [];
                    _sync_stroke_index(list, opts);
                };
                for (const info of affected) {
                    const isVisible = visible.has(info.key);
                    if (!isVisible) {
                        // 不可见瓦片保持 dirty，进入视野时由完整渲染补齐
                        info.dirty = true;
                        continue;
                    }
                    if (info.ready) _apply_surface_rect(info, view, dpr, cfg);
                    const canAppend = info.ready && !info.dirty && info.dpr === dpr && info.renderer;
                    const tTile = _now();
                    if (canAppend) {
                        if (info.canvas) info.canvas.style.visibility = '';
                        _apply_tile_present_rect(info, view);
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
                        if (info.canvas) info.canvas.style.visibility = '';
                        await _render_tile(info, list, view, opts, dpr,
                            strokeSpatialIndex.bounds, strokeSpatialIndex.buckets.get(info.key) || []);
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

    function render_all(strokes, view = {}) {
        // 新的渲染请求取代排队中/分帧中的旧请求
        const myEpoch = ++renderEpoch;
        const myInteractive = interactiveEpoch;
        _lastView = view;
        return _serialize_render(async () => {
        if (destroyed) return false;
        if (!is_enabled()) { teardown(); return false; }
        if (failed) return false;
        _sync_tile_grid_from_config();
        _cancel_resident_compact();

        if (probe_enabled()) {
            probe_frame_begin();
            if (view && view._deferDpr) probe_count('deferred_render_calls');
            else if (view && view._tileDirtyOnly) probe_count('settle_render_calls');
        }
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
            _reset_stroke_index();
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
            _sync_stroke_index(list, opts);
            agg.runs = strokeSpatialIndex.runCount;
            agg.strokes = list.length;
            if (probe_enabled()) { probe_count('runs', agg.runs); probe_count('strokes', list.length); }

            let renderedTiles = 0;
            const renderOrder = cachedRenderOrder.length === tileInfos.length ? cachedRenderOrder : tileInfos;
            const budgetMs = (cfg.wgpuFrameBudgetMs != null) ? Number(cfg.wgpuFrameBudgetMs) : DEFAULT_FRAME_BUDGET_MS;
            let sliceStart = _now();
            let aborted = false;
            const renderTiles = async () => {
                for (const info of renderOrder) {
                    if (myEpoch !== renderEpoch || myInteractive !== interactiveEpoch) {
                        // 被更新的视图/笔迹请求取代：剩余瓦片保持 dirty，由新请求或后台补绘接管
                        aborted = true;
                        break;
                    }
                    const isVisible = visible.has(info.key);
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
                    // 缩放中（_deferDpr）：已有瓦片仅在 DPR 过冲达缓冲阈值时降档，
                    // 新瓦片按目标 DPR 创建；非缩放路径一律按目标 DPR。
                    const effectiveDpr = (view && view._deferDpr && info.ready && info.dpr > 0)
                        ? calc_zoom_buffer_dpr(dpr, info.dpr, cfg)
                        : dpr;
                    // 高缩放视口窗口：表面矩形随视口变化（变化即标脏并要求整窗重绘）
                    _apply_surface_rect(info, view, effectiveDpr, cfg);
                    // Skip non-visible/non-dirty tiles (already handled by visibility + dirty checks).
                    if (!(allDirty || info.dirty) && info.ready && info.dpr === effectiveDpr) continue;
                    if (info.canvas) info.canvas.style.visibility = '';
                    const frame = await _render_tile(info, list, view, opts, effectiveDpr,
                        strokeSpatialIndex.bounds,
                        strokeSpatialIndex.buckets.get(info.key) || []);
                    renderedTiles++;
                    if (budgetMs > 0 && _now() - sliceStart >= budgetMs) {
                        // 分帧：让出一帧后再继续剩余瓦片（新建/补齐多瓦片不单帧卡死）
                        await _yield_frame();
                        sliceStart = _now();
                    }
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

            allDirty = false;
            agg.lastFrameMs = _elapsed(t0);
            agg.tilesRendered = renderedTiles;
            lastStats = agg;
            _perf_log(`render_all.total tilesRendered=${renderedTiles}/${tileInfos.length} strokes=${list.length} dpr=${dpr}`, agg.lastFrameMs, {
                tilesRendered: renderedTiles, tileCount: tileInfos.length, strokes: list.length, dpr, scale,
                visible: visible.size, bounds: bounds ? { ...bounds } : null,
            });
            if (aborted) {
                // 被更新的请求中断：剩余 dirty 瓦片后台补绘（新请求已接管的会去重）
                if (probe_enabled()) probe_count('render_aborted');
                _schedule_dirty_flush();
            } else if (!(view && view._deferDpr)) {
                // 非缩放中途（收尾/常规渲染）完成后延迟压缩驻留缓冲余量
                _schedule_resident_compact();
            }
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

    /**
     * 视图同步（缩放/平移收尾，或缩放中即时补齐）。
     * @param {Object} view - { canvasX, canvasY, scale, visibleRect?, dpr?, space? }
     * @param {Object} [opts]
     * @param {boolean} [opts.deferDpr=false] - 缩放进行中模式：新进入视口的瓦片按
     *        目标 DPR 创建；已有瓦片的 presentRect 量化放宽到新可见交集；DPR 过冲达
     *        缓冲阈值（1.5x）时降到中间缓冲档（calc_zoom_buffer_dpr），视口外过冲瓦片
     *        直接释放；分辨率升级留待缩放收尾。未过冲的已有瓦片沿用当前 DPR。
     */
    function sync_view(view = {}, opts = {}) {
        if (destroyed || failed || !is_enabled()) return false;
        const anyReady = tileInfos.some((t) => t.ready || t.canvas);
        if (!anyReady) return false;
        if (probe_enabled()) { probe_frame_begin(); probe_count('sync_view_calls'); probe_mark('sync_scan'); }
        renderEpoch++;
        _lastView = view;
        _cancel_resident_compact();
        const cfg = getConfig() || {};
        const st = getState() || {};
        const deferDpr = !!(opts && opts.deferDpr);
        const scale = (view && Number.isFinite(view.scale)) ? view.scale : (Number.isFinite(st.scale) ? st.scale : 1);
        const dpr = (view && Number.isFinite(view.dpr) && view.dpr > 0) ? view.dpr : calc_annotation_dpr(scale, cfg);
        _ensure_tile_rects();
        const visible = _visible_keys(view);
        if (!deferDpr) _evict_offscreen_tiles(visible, dpr);
        else _evict_zoom_overshoot_offscreen(visible, dpr, cfg);
        const presentView = deferDpr ? Object.assign({}, view, { _deferredPresent: true }) : view;
        let need = false;
        for (const info of tileInfos) {
            // 不可见瓦片不参与呈现同步（旧循环对它们的全部判定恒为假）
            if (!visible.has(info.key)) continue;
            const effDpr = (deferDpr && info.ready && info.dpr > 0)
                ? calc_zoom_buffer_dpr(dpr, info.dpr, cfg)
                : dpr;
            // 高缩放视口窗口：视口变化即重定位/换档，标脏并需要重绘
            _apply_surface_rect(info, view, effDpr, cfg);
            if (!info.ready) {
                need = true;
                if (probe_enabled()) probe_count('sync_new_tiles');
                continue;
            }
            if (!deferDpr && info.dpr !== dpr) need = true;
            if (deferDpr && calc_zoom_buffer_dpr(dpr, info.dpr, cfg) < info.dpr) {
                // 缩放中途 DPR 过冲达缓冲阈值：标脏，由 render_all 按降档后的 DPR 重建。
                info.dirty = true;
                need = true;
                if (probe_enabled()) probe_count('zoom_dpr_downgrades');
            }
            if (info.dirty) need = true;
            const present = _desired_present_rect(info, presentView);
            if (present.applicable && !_same_present_rect(info.presentRect, present.rect)) {
                info.dirty = true;
                need = true;
                if (probe_enabled()) probe_count('sync_present_changes');
            }
        }
        if (!deferDpr) {
            // DPR 变化才需要按新分辨率重绘（同 DPR 仅缩放由 CSS transform 处理）；
            // 仅限可见瓦片，离屏瓦片留在旧 DPR，进入视口时再升级。
            let dprChangedVisible = false;
            for (const info of tileInfos) {
                if (!info.ready || info.dpr === dpr) continue;
                if (visible.has(info.key)) {
                    info.dirty = true;
                    dprChangedVisible = true;
                }
            }
            if (dprChangedVisible) need = true;
        }
        if (!need) { if (probe_enabled()) { probe_count('sync_view_dedup'); probe_frame_end(); } return true; }
        if (probe_enabled()) probe_frame_end();
        const strokes = Array.isArray(getStrokes?.()) ? getStrokes() : [];
        const v2 = Object.assign({}, view, { _tileDirtyOnly: true });
        if (deferDpr) {
            v2._deferDpr = true;
            v2._deferredPresent = true;
        }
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
                    _apply_surface_rect(info, view, dpr, cfg);
                    const ensure = () => _ensure_tile_renderer(info, dpr, view);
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
        if (_compactTimer !== null) { clearTimeout(_compactTimer); _compactTimer = null; }
        if (_dirtyFlushTimer !== null) { clearTimeout(_dirtyFlushTimer); _dirtyFlushTimer = null; }
        teardown();
    }

    function _cancel_resident_compact() {
        if (_compactTimer !== null) {
            clearTimeout(_compactTimer);
            _compactTimer = null;
        }
    }

    /**
     * 收尾后延迟压缩驻留缓冲余量（批量预分配最多留下 1.5× 余量；16 瓦片合计 ~15MB）。
     * 延迟到手势结束之后执行，避开滚动/书写首帧；期间有新渲染会取消，避免与写入争用。
     */
    function _schedule_resident_compact() {
        if (_compactTimer !== null || destroyed || failed) return;
        const cfg = getConfig() || {};
        const raw = (cfg.wgpuCompactDelayMs != null) ? Number(cfg.wgpuCompactDelayMs) : 400;
        const delay = (Number.isFinite(raw) && raw >= 0) ? raw : 400;
        _compactTimer = setTimeout(() => {
            _compactTimer = null;
            if (destroyed || failed) return;
            for (const info of tileInfos) {
                if (!info.ready || !info.renderer) continue;
                try { info.renderer.compact_resident?.(); } catch { /* noop */ }
            }
        }, delay);
        if (_compactTimer && typeof _compactTimer.unref === 'function') _compactTimer.unref();
    }

    /** 最近视口下是否仍有未完成的可见瓦片（dirty 或尚未就绪） */
    function _has_pending_visible() {
        if (!_lastView) return false;
        const visible = _visible_keys(_lastView);
        for (const key of visible) {
            const info = tileMap.get(key);
            if (info && (info.dirty || !info.ready)) return true;
        }
        return false;
    }

    /** 渲染被更新的请求中断后，后台补绘剩余 dirty 的可见瓦片（按 dirty 标记去重） */
    function _schedule_dirty_flush() {
        if (_dirtyFlushTimer !== null || destroyed || failed) return;
        if (!_has_pending_visible()) return;
        _dirtyFlushTimer = setTimeout(() => {
            _dirtyFlushTimer = null;
            if (destroyed || failed) return;
            if (!_has_pending_visible()) return;
            const strokes = Array.isArray(getStrokes?.()) ? getStrokes() : [];
            const v = Object.assign({}, _lastView || {}, { _tileDirtyOnly: true });
            render_all(strokes, v).catch(() => { /* handled inside */ });
        }, 0);
        if (_dirtyFlushTimer && typeof _dirtyFlushTimer.unref === 'function') _dirtyFlushTimer.unref();
    }

    /**
     * 显存/内存估算快照（探针与开发面板用，不走热路径）。
     * 说明：
     *  - tileBytes = 各就绪瓦片离屏纹理估算（逻辑尺寸 × dpr，RGBA8 = 4B/px）；
     *  - swapchainBytes = 各瓦片交换链估算（canvas.width × height × 4，实际由浏览器
     *    管理、通常有 2~3 帧缓冲，这里只作相对比较基准，不是精确显存值）；
     *  - residentBytes = 各瓦片渲染器驻留 CPU/GPU 缓冲容量（逐个累加）；
     *  - geometryCacheBytes 是模块级跨瓦片共享缓存，只计一次；
     *  - readbackPoolBytes 每个实例独立，逐个累加。
     */
    function memory_stats() {
        const tiles = [];
        let tileBytes = 0;
        let swapchainBytes = 0;
        let residentBytes = 0;
        let readbackPoolBytes = 0;
        let geometryCacheBytes = 0;
        for (const info of tileInfos) {
            if (!info.ready) continue;
            const bytes = Math.max(0, (info.surfaceWidth | 0) * (info.surfaceHeight | 0) * 4);
            let swap = 0;
            if (info.canvas) {
                const cw = Number(info.canvas.width) || 0;
                const ch = Number(info.canvas.height) || 0;
                swap = Math.max(0, cw * ch * 4);
            }
            let doc = null;
            try {
                doc = info.renderer && typeof info.renderer.document_stats === 'function'
                    ? info.renderer.document_stats() : null;
            } catch { doc = null; }
            const res = doc ? Math.max(0, doc.residentBytes || 0) : 0;
            const rb = doc ? Math.max(0, doc.readbackPoolBytes || 0) : 0;
            if (doc && (doc.geometryCacheBytes || 0) > geometryCacheBytes) geometryCacheBytes = doc.geometryCacheBytes || 0;
            tileBytes += bytes;
            swapchainBytes += swap;
            residentBytes += res;
            readbackPoolBytes += rb;
            const sr = _surface_rect_of(info);
            const windowed = _is_windowed(info);
            tiles.push({
                key: info.key,
                dpr: info.dpr,
                bytes,
                swapchainBytes: swap,
                residentBytes: res,
                windowed,
                surfaceRect: sr ? { x: sr.x, y: sr.y, width: sr.width, height: sr.height } : null,
                presentRect: info.presentRect ? { ...info.presentRect } : null,
            });
        }
        return {
            tiles,
            readyTiles: tiles.length,
            windowedTiles: tiles.filter((t) => t.windowed).length,
            tileBytes,
            swapchainBytes,
            residentBytes,
            readbackPoolBytes,
            geometryCacheBytes,
            totalBytes: tileBytes + swapchainBytes + residentBytes + readbackPoolBytes + geometryCacheBytes,
        };
    }

    /** 等待当前排队中的渲染链完成（探针/测试用；无待办时立即 resolve） */
    function when_idle() {
        return renderChain.then(() => undefined, () => undefined);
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
            for (const info of tileInfos) _release_tile(info);
            tileCols = next.cols;
            tileRows = next.rows;
            _build_tile_infos();
            return true;
        },
        add_stroke,
        render_all,
        sync_view,
        prewarm,
        when_idle,
        memory_stats,
        destroy,
    };
    return api;
}
