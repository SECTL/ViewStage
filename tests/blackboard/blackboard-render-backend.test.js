/**
 * tests/blackboard/blackboard-render-backend.test.js
 *
 * 黑板（blackboard）渲染后端调度接線測試 —— 全量遷移序列·黑板項。
 *
 * 覆蓋（與主窗口 main.js 範式對齊）：
 *   1. 調度器接線：複用 render-backend/index.js（不新建並行實現）、注入項與鉤子精確委派；
 *   2. bypass 判據：未決策 / 接管 / 整體回退三態，且惰性取用零副作用；
 *   3. 隔離不变量：接管時黑板瓦片管線不再向同一表面繪製；回退時先銷 GPU 表面再交棒；
 *   4. DPR/縮放同步：收尾點調度 sync_view；回退路徑維持既有 update_visible_tile_dpr 行為；
 *   5. 多頁：getStrokes 指向當前頁 stroke_history（切頁後跟隨新頁）；
 *   6. 銷毀冪等；既有調用點不回歸。
 *
 * 本目錄私有，不觸及 tests/helpers 既有基建；另一代理併發修改 tests/canvas/wgpu，勿碰。
 */

import { test, describe, beforeEach, afterEach } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

import './blackboard-browser-stub.js'; // 必須先於業務模組求值
import { makeElement } from './blackboard-browser-stub.js';
import { installNavigator } from '../helpers/env.js';
import { create_render_backend_scheduler } from '../../src/modules/canvas/render-backend/index.js';
import blackboardManager from '../../src/modules/blackboard/blackboard.js';

const here = dirname(fileURLToPath(import.meta.url));
const repoRoot = join(here, '..', '..');
const readSource = (rel) => readFileSync(join(repoRoot, rel), 'utf8');

const bb = blackboardManager;

// ===== 單一事件時間線（跨「調度器 / 兩個後端 / 瓦片管線」統一排序） =====
let log = [];
const count = (name) => log.filter((e) => e[0] === name).length;
const timelineIndex = (name) => log.findIndex((e) => e[0] === name);
const lastEvent = (name) => {
    for (let i = log.length - 1; i >= 0; i--) if (log[i][0] === name) return log[i];
    return null;
};

// ===== 瓦片渲染器替身（只記錄，不繪製） =====
function createFakeTileRenderer() {
    const calls = [];
    let initTilesCount = 0;
    let hasSurfaces = true;
    const makeInfo = () => ({
        key: '0_0',
        rect: { x: 0, y: 0, width: 250, height: 150 },
        dpr: 1,
        get canvas() { return hasSurfaces ? { width: 250, height: 150 } : null; },
        ctx: {
            putImageData(snap, x, y) { calls.push(['ctx.putImageData', snap, x, y]); },
            getImageData(x, y, w, h) { calls.push(['ctx.getImageData', x, y, w, h]); return { width: w, height: h }; },
            save() {}, restore() {}, setTransform() {},
        },
    });
    const api = {
        calls,
        dirty: new Set(),
        tileInfos: [makeInfo()],
        _strokeHistoryRef: null,
        update_visible_tile_dpr(scale, a, b) {
            calls.push(['update_visible_tile_dpr', scale, a, b]);
            log.push(['tile.update_visible_tile_dpr', scale]);
        },
        mark_strokes_changed() { calls.push(['mark_strokes_changed']); },
        mark_all() { calls.push(['mark_all']); },
        infos_for_segment(x1, y1, x2, y2, padding) {
            calls.push(['infos_for_segment', x1, y1, x2, y2, padding]);
            return api.tileInfos;
        },
        rebuild_all() {
            calls.push(['rebuild_all', window.state ? window.state.scale : null]);
            log.push(['tile.rebuild_all']);
        },
        add_stroke(stroke) { calls.push(['add_stroke', stroke]); log.push(['tile.add_stroke']); },
        init_tiles(wrapper, initialScale) {
            calls.push(['init_tiles', wrapper, initialScale]);
            log.push(['tile.init_tiles']);
            initTilesCount += 1;
            hasSurfaces = true;
        },
        get init_tiles_count() { return initTilesCount; },
        /** 模擬「接管期間瓦片表面缺失」：回退時需先補表面再交棒 */
        drop_surfaces() { hasSurfaces = false; },
        destroy() { calls.push(['destroy']); log.push(['tile.destroy']); },
        cancel_idle_shrink() {},
    };
    return api;
}

// ===== Canvas2D 回退後端替身（與真實 canvas2d-backend 的鉤子語義一致） =====
function createFakeCanvas2dBackend(schedulerOptions, options = {}) {
    const { renderResult = true } = options;
    let destroyed = false;
    const calls = [];
    const hooks = schedulerOptions.hooks;
    const getState = schedulerOptions.getState;
    return {
        name: 'canvas2d',
        calls,
        get available() { return !destroyed; },
        get destroyed() { return destroyed; },
        get failed() { return false; },
        get fail_reason() { return ''; },
        init() { calls.push(['init']); log.push(['canvas2d.init']); return true; },
        async render_strokes(strokes, view = {}) {
            calls.push(['render_strokes', strokes, view]);
            log.push(['canvas2d.render_strokes']);
            if (destroyed) return false;
            if (!renderResult) return false;
            const bounds = view && view.bounds ? view.bounds : undefined;
            log.push(['hook:renderAllStrokes', bounds]);
            await hooks.renderAllStrokes(bounds);
            return true;
        },
        sync_view() {
            calls.push(['sync_view']);
            if (destroyed) return false;
            const scale = Number(getState().scale) || 1;
            if (typeof hooks.updateTileDpr === 'function') hooks.updateTileDpr(scale);
            if (typeof hooks.updateOverlayDpr === 'function') hooks.updateOverlayDpr(scale);
            log.push(['canvas2d.sync_view']);
            return true;
        },
        async export_image() { return 'data:image/png;base64,CANVAS2D'; },
        destroy() {
            if (destroyed) return;
            destroyed = true;
            calls.push(['destroy']);
            log.push(['canvas2d.destroy']);
        },
        get stats() { return { backend: 'canvas2d', destroyed }; },
    };
}

// ===== WebGPU 後端替身（絕不加載任何 wgpu 模組） =====
function createFakeWebgpuBackend(options = {}) {
    const {
        initResult = true, renderResult = true, syncResult = true,
        failOnRender = false, failOnSync = false,
    } = options;
    let destroyed = false;
    let failed = false;
    let integration = null;
    const calls = [];
    return {
        name: 'webgpu',
        calls,
        get available() { return !destroyed && !failed && initResult; },
        get destroyed() { return destroyed; },
        get failed() { return failed; },
        get fail_reason() { return 'fake: WebGPU 不可用'; },
        async init() {
            calls.push(['init']);
            log.push(['webgpu.init']);
            if (!initResult) { failed = true; return false; }
            integration = { label: 'fake-integration' };
            return true;
        },
        async render_strokes(strokes, view = {}) {
            calls.push(['render_strokes', strokes, view]);
            log.push(['webgpu.render_strokes', strokes, view]);
            if (destroyed || failed) return false;
            if (failOnRender) { failed = true; return false; }
            return renderResult;
        },
        sync_view(view = {}) {
            calls.push(['sync_view', view]);
            log.push(['webgpu.sync_view', view]);
            if (destroyed || failed || !integration) return false;
            if (failOnSync) { failed = true; return false; }
            return syncResult;
        },
        destroy() {
            if (destroyed) return;
            destroyed = true;
            integration = null;
            calls.push(['destroy']);
            log.push(['webgpu.destroy']);
        },
        get stats() { return { backend: 'webgpu', destroyed, failed }; },
    };
}

// ===== 環境裝配 =====
let nav = null;

/**
 * 裝一套「真實調度器 + 兩個替身後端」的測試環境。
 * @param {Object} [options]
 * @param {'canvas2d'|'webgpu'} [options.backend='canvas2d']
 * @param {Object} [options.webgpuOptions] - 傳給 WebGPU 替身的選項
 * @param {boolean} [options.dropTileSurfaces=false] - 模擬接管期間瓦片表面缺失
 */
function installFakes(options = {}) {
    const { backend = 'canvas2d', webgpuOptions = {}, dropTileSurfaces = false } = options;

    log = [];
    const webgpu = createFakeWebgpuBackend(webgpuOptions);
    const canvas2dRef = { current: null };
    const factoryCalls = [];
    const schedulerOptionsRef = { current: null };

    window.DRAW_CONFIG.annotationBackend = backend;

    bb._render_backend = null;
    bb._scheduler_factory = (schedulerOptions) => {
        factoryCalls.push(schedulerOptions);
        schedulerOptionsRef.current = schedulerOptions;
        const c2d = createFakeCanvas2dBackend(schedulerOptions);
        canvas2dRef.current = c2d;
        return create_render_backend_scheduler({
            ...schedulerOptions,
            createCanvas2dBackend: () => c2d,
            createWebgpuBackend: () => webgpu,
            logger: { info() {}, warn() {} },
        });
    };

    const tile = createFakeTileRenderer();
    if (dropTileSurfaces) tile.drop_surfaces();
    bb.tile_renderer = tile;

    return {
        webgpu,
        canvas2d: canvas2dRef,
        factoryCalls,
        schedulerOptions: schedulerOptionsRef,
        tile,
    };
}

/** 讓黑板調度器完成一次 init（決策後端）並返回接管後端名 */
async function decide() {
    const sched = bb._get_render_backend();
    await sched.init();
    return sched.active_backend;
}

/** 用「有 GPU」的 navigator 重新裝一套接管環境 */
function withGpu() {
    nav.restore();
    nav = installNavigator({ gpu: {} });
}

beforeEach(() => {
    nav = installNavigator({ gpu: undefined }); // 默認：本機無 navigator.gpu
    window.DRAW_CONFIG = {
        annotationBackend: 'canvas2d',
        canvasW: 1000,
        canvasH: 600,
        dynamicDprEnabled: true,
        baseDpr: 1,
        dprMin: 1,
        dprMax: 4,
        dprStep: 0.25,
    };
    window.state = { scale: 1, canvasX: 0, canvasY: 0, strokeHistory: [] };
    window.dom = {
        blackboardCanvasWrap: makeElement('div'),
        blackboardPanel: makeElement('div'),
        canvasContainer: makeElement('div'),
    };
    window.main_reset_context_state = () => log.push(['main_reset_context_state']);
    window.main_render_strokes_to_context = (ctx, strokes) => {
        log.push(['main_render_strokes_to_context', strokes]);
        return true;
    };

    bb._render_backend = null;
    bb._scheduler_factory = null;
    bb.bb_wrapper = makeElement('div');
    bb.bb_state.canvas_x = 0;
    bb.bb_state.canvas_y = 0;
    bb.bb_state.scale = 1;
    bb.bb_state.last_transform = { x: null, y: null, scale: null };
    bb.bb_state.is_zooming = false;
    bb._zoom_complete_timer_id = null;
    bb._animate_timer_id = null;
    bb._last_loaded_index = -1;
    bb.drawing_engine = {
        batch_draw: { update_overlay_dpr: (s) => log.push(['batch_draw.update_overlay_dpr', s]) },
        destroy() {},
    };
    bb.page_manager.init();
    log = [];
});

afterEach(() => { nav.restore(); });

// =====================================================================
describe('調度器接線（複用同一實現，不新建並行）', () => {
    test('惰性創建並復用同一實例；惰性取用不初始化 GPU', async () => {
        const env = installFakes({ backend: 'webgpu' });
        const a = bb._get_render_backend();
        const b = bb._get_render_backend();
        assert.equal(a, b, '同一 BlackboardManager 只持有一個調度器');
        assert.equal(a, bb._render_backend);
        assert.equal(a.initialized, false, '未 init 前不應已決策');
        assert.equal(count('webgpu.init'), 0, '惰性取用不得觸達 GPU');
        assert.equal(env.factoryCalls.length, 1, '工廠只被調用一次');
    });

    test('注入項：container=bb_wrapper、getConfig=DRAW_CONFIG、getState 主窗口同形狀', () => {
        const env = installFakes();
        bb._get_render_backend();
        const opts = env.schedulerOptions.current;
        assert.equal(opts.container(), bb.bb_wrapper);
        assert.equal(opts.getConfig(), window.DRAW_CONFIG);
        bb.bb_state.scale = 1.5;
        bb.bb_state.canvas_x = -13;
        bb.bb_state.canvas_y = -7;
        assert.deepEqual(opts.getState(), { scale: 1.5, canvasX: -13, canvasY: -7 });
        assert.equal(opts.getStrokes(), bb.page_manager.get_current_page().stroke_history);
    });

    test('getStrokes 指向當前頁 stroke_history（頁面切換後即時跟隨新頁）', () => {
        installFakes();
        const sched = bb._get_render_backend();
        bb.page_manager.add_page();
        const page1 = bb.page_manager.pages_list[0];
        const page2 = bb.page_manager.pages_list[1];
        page1.stroke_history.push({ id: 'p1' });
        page2.stroke_history.push({ id: 'p2a' }, { id: 'p2b' });
        assert.equal(sched.stats.strokes, 2, '當前頁（頁 2）筆畫數');
        bb.page_manager.switch_page(0);
        assert.equal(bb._get_render_backend().stats.strokes, 1, '切回頁 1 後跟隨新頁');
    });

    test('renderAllStrokes 鉤子精確委派既有瓦片管線一次（bounds 原樣透傳）', async () => {
        installFakes();
        const bounds = { minX: 10, minY: 20, maxX: 30, maxY: 40 };
        await bb._render_all_strokes(bounds);
        assert.deepEqual(
            log.filter((e) => e[0] === 'hook:renderAllStrokes').map((e) => e[1]),
            [bounds], '局部髒矩形必須原樣透傳給瓦片管線'
        );
        assert.equal(count('tile.rebuild_all'), 1, '全量重繪恰好一次（不雙繪）');
        assert.equal(bb.tile_renderer.calls.filter((c) => c[0] === 'mark_strokes_changed').length, 1);
    });

    test('updateTileDpr / updateOverlayDpr 鉤子維持黑板既有調用形狀', async () => {
        installFakes();
        await bb._render_all_strokes();      // 先讓 Canvas2D 後端被創建（惰性）
        const sched = bb._get_render_backend();
        // Canvas2D 後端 sync_view 由鉤子驅動（與真實 canvas2d-backend 同語義）
        sched.backends.canvas2d.sync_view();
        assert.deepEqual(
            bb.tile_renderer.calls.filter((c) => c[0] === 'update_visible_tile_dpr'),
            [['update_visible_tile_dpr', 1, false, true]],
            '回退路徑必須維持 update_visible_tile_dpr(scale, false, true) 既有形狀'
        );
        assert.equal(count('batch_draw.update_overlay_dpr'), 1);
    });

    test('靜態隔離：只復用 render-backend/index.js，不靜態導入任何 wgpu 模組', () => {
        const src = readSource('src/modules/blackboard/blackboard.js');
        assert.match(src, /from '\.\.\/canvas\/render-backend\/index\.js'/);
        const statements = src.match(/^\s*import\s[^;]*;\s*$/gm) || [];
        assert.ok(statements.length > 0);
        for (const stmt of statements) {
            assert.ok(!/wgpu\//.test(stmt), `發現靜態 wgpu 導入（破壞隔離）：${stmt.trim()}`);
        }
        assert.ok(!/create_wgpu_integration|create_wgpu_renderer/.test(src),
            '黑板不得自建 WebGPU 接入層（避免並行實現）');
    });

    test('靜態接線：DPR 設置變更時黑板 GPU 表面跟進 sync_view（main.js 黑板調用點）', () => {
        const src = readSource('src/main.js');
        assert.match(src, /window\.blackboardManager\?\._wgpu_sync_view\?\.\(\)/,
            'main.js 必須在 DPR 相關設置變更點調度黑板 GPU 表面 sync_view（Canvas2D 為空路徑）');
        // 該調用點必須緊隨黑板 overlay DPR 同步（與主窗口瓦片 DPR 更新同點觸發）
        assert.match(src, /window\.sync_all_overlay_dpr\?\.\(\);[\s\S]{0,400}?blackboardManager\?\._wgpu_sync_view/);
    });

    test('靜態不变量：舊瓦片管線只可經「調度器鉤子 + 接管判否後的顯式回退」觸達', () => {
        const src = readSource('src/modules/blackboard/blackboard.js');
        // _render_all_strokes_tiles = 舊 _render_all_strokes 主體（逐字保留）
        const refs = src.match(/_render_all_strokes_tiles/g) || [];
        assert.equal(refs.length, 3,
            '舊瓦片全量重繪必須只有三處觸達：定義、調度器 renderAllStrokes 鉤子、公開入口的回退分支');
        // bypass 判據只有一個入口（與主窗口 main_wgpu_bypasses_tiles 同形狀）
        assert.equal((src.match(/_wgpu_bypasses_tiles\(\)/g) || []).length >= 8, true,
            '各繪製路徑都必須經過同一個 bypass 判據');
        assert.match(src, /_wgpu_bypasses_tiles\(\)\s*\{\s*return this\._get_render_backend\(\)\.active_backend === 'webgpu';/,
            'bypass 判據必須是「已決策為 webgpu」的純判斷（零副作用）');
        // 銷毀順序：先銷燬調度器（GPU 表面），再拆瓦片 / DOM
        assert.ok(src.indexOf('this._render_backend.destroy()') < src.indexOf('this.tile_renderer.destroy()'),
            '銷燬必須先後端（GPU 表面）再瓦片，避免回退/銷燬路徑殘留 GPU 表面');
    });
});

// =====================================================================
describe('bypass 判據（與主窗口 main_wgpu_bypasses_tiles 同語義）', () => {
    test('未決策時為 false 且零副作用', () => {
        installFakes({ backend: 'webgpu' });
        assert.equal(bb._wgpu_bypasses_tiles(), false);
        assert.equal(count('webgpu.init'), 0);
        assert.equal(count('webgpu.render_strokes'), 0);
    });

    test('決策 webgpu 後為 true', async () => {
        installFakes({ backend: 'webgpu' });
        withGpu();
        assert.equal(await decide(), 'webgpu');
        assert.equal(bb._wgpu_bypasses_tiles(), true);
    });

    test('init 失敗整體回退後為 false（瓦片管線恢復）', async () => {
        installFakes({ backend: 'webgpu', webgpuOptions: { initResult: false } });
        withGpu();
        assert.equal(await decide(), 'canvas2d');
        assert.equal(bb._wgpu_bypasses_tiles(), false);
    });

    test('開關關閉（canvas2d）時為 false，不觸達 GPU', async () => {
        installFakes({ backend: 'canvas2d' });
        withGpu(); // 即使本機有 GPU，開關關閉也不得走 webgpu
        assert.equal(await decide(), 'canvas2d');
        assert.equal(bb._wgpu_bypasses_tiles(), false);
        assert.equal(count('webgpu.init'), 0, '開關關閉不得創建/初始化 WebGPU 後端');
    });
});

// =====================================================================
describe('渲染入口 _render_all_strokes（雙路徑，不雙繪）', () => {
    test('Canvas2D：調度器委派瓦片管線一次，bounds 透傳', async () => {
        installFakes({ backend: 'canvas2d' });
        const bounds = { minX: 1, minY: 2, maxX: 3, maxY: 4 };
        await bb._render_all_strokes(bounds);
        assert.deepEqual(names(), [
            'canvas2d.render_strokes', 'hook:renderAllStrokes',
            'main_reset_context_state', 'tile.rebuild_all',
        ]);
    });

    test('WebGPU 接管：GPU 全量渲染，瓦片管線完全不觸達', async () => {
        const env = installFakes({ backend: 'webgpu' });
        withGpu();
        const page = bb.page_manager.get_current_page();
        page.stroke_history.push({ type: 'draw' }, { type: 'erase' });
        const bounds = { minX: 5, minY: 6, maxX: 7, maxY: 8 };
        await bb._render_all_strokes(bounds);

        assert.equal(count('webgpu.render_strokes'), 1, 'GPU 渲染一次');
        const [, strokes, view] = log.find((e) => e[0] === 'webgpu.render_strokes');
        assert.equal(strokes, page.stroke_history, 'GPU 提交當前頁筆畫歷史');
        assert.equal(view.canvasX, 0);
        assert.equal(view.canvasY, 0);
        assert.equal(view.scale, 1);
        assert.equal(view.bounds, bounds);
        assert.equal(
            env.tile.calls.filter((c) => ['rebuild_all', 'mark_all', 'mark_strokes_changed', 'add_stroke']
                .includes(c[0])).length,
            0, '接管期間瓦片渲染器不得繪製同一表面'
        );
        assert.equal(count('hook:renderAllStrokes'), 0);
        assert.equal(count('tile.update_visible_tile_dpr'), 0);
    });

    test('Canvas2D 路徑：同一請求不會被繪製兩次（既不丟失也不雙繪）', async () => {
        const env = installFakes({ backend: 'canvas2d' });
        await bb._render_all_strokes();
        assert.equal(count('tile.rebuild_all'), 1, '瓦片全量重繪恰好一次');
        assert.equal(count('webgpu.render_strokes'), 0);
        assert.equal(env.tile.calls.filter((c) => c[0] === 'rebuild_all').length, 1);
    });

    test('_render_all_strokes_tiles 保持既有瓦片主體行為（不含 bounds 的全量重繪）', async () => {
        installFakes();
        const page = bb.page_manager.get_current_page();
        bb.bb_state.scale = 2;
        window.state.scale = 9;                     // 改造前：臨時借 state.scale 傳遞縮放
        await bb._render_all_strokes_tiles();
        assert.equal(window.state.scale, 9, 'finally 必須還原 state.scale');
        const rebuild = bb.tile_renderer.calls.find((c) => c[0] === 'rebuild_all');
        assert.equal(rebuild[1], 2, '重建期間 state.scale 必須等於黑板縮放');
        assert.equal(bb.tile_renderer._strokeHistoryRef, page.stroke_history);
        assert.equal(page.snapshot_dirty, true);
        assert.equal(bb.tile_renderer.calls.filter((c) => c[0] === 'mark_all').length, 1);
        assert.equal(bb.tile_renderer.calls.filter((c) => c[0] === 'rebuild_all').length, 1);
    });
});

// =====================================================================
describe('隔離不变量：回退時先銷 GPU 表面再交棒 Canvas2D', () => {
    test('運行期失敗：webgpu.destroy 早於瓦片管線接手，兩者不同時繪製', async () => {
        installFakes({ backend: 'webgpu', webgpuOptions: { failOnRender: true } });
        withGpu();
        await bb._render_all_strokes();

        const destroyAt = timelineIndex('webgpu.destroy');
        const handoffAt = timelineIndex('hook:renderAllStrokes');
        const tileDrawAt = timelineIndex('tile.rebuild_all');
        assert.ok(destroyAt >= 0 && handoffAt >= 0, '必須先銷毀後再交棒');
        assert.ok(destroyAt < handoffAt, 'GPU 表面銷燬必須早於 Canvas2D 管線接手');
        assert.ok(handoffAt < tileDrawAt, '交棒（鉤子）必須早於瓦片實際繪製');
        assert.equal(bb._wgpu_bypasses_tiles(), false, '回退後 bypass 判據歸位');
        assert.equal(count('tile.rebuild_all'), 1, '回退後 Canvas2D 補繪一次');
    });

    test('onFallback 鉤子：瓦片表面缺失時 init_tiles 補表面（只補表面不繪製）', async () => {
        const env = installFakes({
            backend: 'webgpu', webgpuOptions: { failOnRender: true }, dropTileSurfaces: true,
        });
        withGpu();
        await bb._render_all_strokes();
        assert.equal(env.tile.init_tiles_count, 1, '缺少瓦片表面時應由 onFallback 補建');
        assert.ok(timelineIndex('tile.init_tiles') < timelineIndex('tile.rebuild_all'),
            '補表面必須早於補繪');
        assert.equal(count('tile.rebuild_all'), 1, '補繪由調度器統一委派，恰好一次');
    });

    test('onFallback 鉤子：瓦片表面已存在時不重複創建（冪等）', async () => {
        const env = installFakes({ backend: 'webgpu', webgpuOptions: { failOnRender: true } });
        withGpu();
        await bb._render_all_strokes();
        assert.equal(env.tile.init_tiles_count, 0, '表面已存在不得重複 init_tiles');
    });

    test('sticky 回退：同會話不再嘗試 WebGPU，且 GPU 表面只銷燬一次', async () => {
        const env = installFakes({ backend: 'webgpu', webgpuOptions: { failOnRender: true } });
        withGpu();
        await bb._render_all_strokes();
        log = [];
        await bb._render_all_strokes();      // 第二次：直接走 Canvas2D
        assert.equal(count('webgpu.render_strokes'), 0, '回退後不再渲染 WebGPU');
        assert.equal(count('canvas2d.render_strokes'), 1);
        assert.equal(count('tile.rebuild_all'), 1);
        assert.equal(env.webgpu.calls.filter((c) => c[0] === 'destroy').length, 1,
            'GPU 表面銷燬必須冪等（總計一次）');
    });

    test('sync_view 運行期失敗同樣整體回退（銷毀後交棒，收尾不等異步補繪）', async () => {
        installFakes({ backend: 'webgpu', webgpuOptions: { failOnSync: true } });
        withGpu();
        await bb._wgpu_render_all();
        log = [];
        assert.equal(bb._wgpu_sync_view(), false, '失敗的 sync_view 不冒充成功');
        assert.ok(timelineIndex('webgpu.destroy') >= 0, 'sync_view 失敗必須銷燬 GPU 表面');
        assert.equal(bb._wgpu_bypasses_tiles(), false, '回退後 bypass 判據歸位');
        assert.equal(count('tile.rebuild_all'), 0, '同步收尾路徑不等待異步補繪');
        await new Promise((r) => setTimeout(r, 0));   // 沖洗衣調度器內部補繪鏈
        assert.equal(count('tile.rebuild_all'), 1, '回退後由 Canvas2D 補繪一次');
        assert.equal(count('webgpu.render_strokes'), 0, '回退後不再渲染 WebGPU');
    });

    test('回退後收尾點回到既有瓦片 DPR 路徑（與接管前逐字一致）', async () => {
        installFakes({ backend: 'webgpu', webgpuOptions: { failOnRender: true } });
        withGpu();
        await bb._render_all_strokes();      // 觸發整體回退
        assert.equal(bb._wgpu_bypasses_tiles(), false);
        log = [];
        bb._sync_annotation_dpr();
        assert.deepEqual(
            bb.tile_renderer.calls.filter((c) => c[0] === 'update_visible_tile_dpr'),
            [['update_visible_tile_dpr', 1, false, true]],
            '回退路徑必須維持 update_visible_tile_dpr(scale, false, true) 既有形狀'
        );
        assert.equal(count('webgpu.sync_view'), 0, '回退後不得再調度 sync_view');
    });
});

// =====================================================================
describe('DPR / 縮放同步收尾點', () => {
    test('Canvas2D 路徑：縮放收尾維持既有 update_visible_tile_dpr(scale,false,true)', async () => {
        installFakes();
        bb._sync_annotation_dpr();
        assert.deepEqual(
            bb.tile_renderer.calls.filter((c) => c[0] === 'update_visible_tile_dpr'),
            [['update_visible_tile_dpr', 1, false, true]]
        );
        assert.equal(count('webgpu.sync_view'), 0, 'Canvas2D 路徑不得調度 sync_view');
    });

    test('WebGPU 接管：收尾點調度 sync_view，瓦片 DPR 更新不再觸達', async () => {
        installFakes({ backend: 'webgpu' });
        withGpu();
        await bb._wgpu_render_all();          // 決策並完成一次渲染
        log = [];
        bb.bb_state.scale = 2;
        bb._sync_annotation_dpr();
        assert.equal(count('webgpu.sync_view'), 1);
        assert.equal(lastEvent('webgpu.sync_view')[1].scale, 2,
            'sync_view 必須帶當前縮放（DPR 由接入層按 scale 推導）');
        assert.equal(count('tile.update_visible_tile_dpr'), 0, '接管期間不得再更新瓦片 DPR');
    });

    test('_wgpu_sync_view 在非接管時為空路徑（false 且不觸達 sync_view）', () => {
        installFakes();
        assert.equal(bb._wgpu_sync_view(), false);
        assert.equal(count('webgpu.sync_view'), 0);
    });

    test('既有調用點不回歸：transform 收尾 / 縮放 debounce 收尾 / smooth 收尾', async () => {
        installFakes();
        bb.bb_state.canvas_x = 5;
        bb._sync_bb_transform();                                   // 1) transform 收尾
        const origSetTimeout = globalThis.setTimeout;
        let captured = null;
        globalThis.setTimeout = (fn, ms) => { captured = { fn, ms }; return 1; };
        try {
            bb._set_zooming();                                     // 2) 縮放 debounce 300ms
            assert.equal(captured.ms, 300, '縮放 debounce 間隔保持 300ms');
            captured.fn();
        } finally {
            globalThis.setTimeout = origSetTimeout;
        }
        bb.bb_state.canvas_x = 0;
        bb._sync_bb_transform_smooth(20, 30, 1.25, 0);              // 3) smooth 收尾
        assert.equal(
            bb.tile_renderer.calls.filter((c) => c[0] === 'update_visible_tile_dpr').length, 3,
            '三個收尾點都必須維持既有瓦片 DPR 更新（一次不多一次不少）'
        );
        assert.equal(count('webgpu.sync_view'), 0);
    });

    test('WebGPU 接管：三個收尾點都改走 sync_view（瓦片零觸達）', async () => {
        installFakes({ backend: 'webgpu' });
        withGpu();
        await bb._wgpu_render_all();
        log = [];
        bb.bb_state.canvas_x = 5;
        bb._sync_bb_transform();
        const origSetTimeout = globalThis.setTimeout;
        let captured = null;
        globalThis.setTimeout = (fn) => { captured = fn; return 1; };
        try {
            bb._set_zooming();
            captured();
        } finally {
            globalThis.setTimeout = origSetTimeout;
        }
        bb._sync_bb_transform_smooth(20, 30, 1.5, 0);
        assert.equal(count('webgpu.sync_view'), 3, '三個收尾點都調度 sync_view');
        assert.equal(count('tile.update_visible_tile_dpr'), 0);
    });
});

// =====================================================================
describe('多頁：切頁後筆畫歷史切換', () => {
    test('WebGPU 接管：切頁重建走 GPU 全量渲染，提交的是新頁歷史', async () => {
        installFakes({ backend: 'webgpu' });
        withGpu();
        await bb._wgpu_render_all();          // 先決策：WebGPU 接管
        bb.page_manager.add_page();
        const page1 = bb.page_manager.pages_list[0];
        const page2 = bb.page_manager.pages_list[1];
        page1.stroke_history.push({ id: 'p1' });
        page2.stroke_history.push({ id: 'p2a' }, { id: 'p2b' });
        bb.page_manager.switch_page(1);
        log = [];
        await bb._rebuild_from_history(page2);
        assert.equal(lastEvent('webgpu.render_strokes')[2].scale, 1);
        const [, strokes] = lastEvent('webgpu.render_strokes');
        assert.equal(strokes, page2.stroke_history, 'GPU 提交新頁（頁 2）筆畫');
        assert.equal(page2.snapshot_dirty, true, '接管期間瓦片快照標記為臟');
        assert.equal(count('tile.rebuild_all'), 0, '接管期間瓦片不重建');

        bb.page_manager.switch_page(0);
        await bb._rebuild_from_history(page1);
        assert.equal(lastEvent('webgpu.render_strokes')[1], page1.stroke_history,
            '再切回頁 1 跟隨頁 1 筆畫');
    });

    test('WebGPU 接管：_load_page_strokes 不寫回瓦片快照（不向同一表面繪製）', async () => {
        const env = installFakes({ backend: 'webgpu' });
        withGpu();
        await bb._wgpu_render_all();          // 先決策：WebGPU 接管
        log = [];
        bb.page_manager.add_page();
        const page = bb.page_manager.get_current_page();
        page.stroke_history.push({ id: 'a' });
        page.snapshot_dirty = false;                 // 快照「乾淨」也不得被採用
        page.tile_snapshots = [{ width: 250, height: 150 }];
        let restored = false;
        const origRestore = bb._restore_page_tile_snapshots.bind(bb);
        bb._restore_page_tile_snapshots = (p) => { restored = true; return origRestore(p); };
        await bb._load_page_strokes(bb.page_manager.current_index);
        assert.equal(restored, false, '接管期間不得從快照恢復（putImageData 會畫瓦片）');
        assert.equal(count('webgpu.render_strokes'), 1, '改由 GPU 全量重繪');
        assert.equal(page.snapshot_dirty, true, '接管期間不快照瓦片像素，頁面保持髒標記');
        assert.equal(env.tile.calls.filter((c) => c[0] === 'rebuild_all').length, 0);
    });

    test('Canvas2D 路徑：快照乾淨時仍走既有快照恢復（不回歸）', async () => {
        const env = installFakes();
        const page = bb.page_manager.get_current_page();
        page.snapshot_dirty = false;
        page.tile_snapshots = [{ width: 250, height: 150 }];
        let restored = false;
        const orig = bb._restore_page_tile_snapshots.bind(bb);
        bb._restore_page_tile_snapshots = (p) => { restored = true; return orig(p); };
        await bb._load_page_strokes(0);
        assert.equal(restored, true, 'Canvas2D 路徑保持既有快照恢復語義');
        assert.equal(env.tile.calls.filter((c) => c[0] === 'rebuild_all').length, 0);
    });

    test('WebGPU 接管：_save_tile_snapshots 返回 null（不緩存無效瓦片像素）', async () => {
        installFakes({ backend: 'webgpu' });
        withGpu();
        await bb._wgpu_render_all();
        assert.equal(bb._save_tile_snapshots(), null);
    });
});

// =====================================================================
describe('增量提交 / resize / 銷毀', () => {
    test('on_stroke_finalized：接管時走 GPU 全量提交，瓦片 add_stroke 不再觸達', async () => {
        const env = installFakes({ backend: 'webgpu' });
        withGpu();
        await bb._wgpu_render_all();
        log = [];
        const stroke = { id: 's1', points: [] };
        await bb._on_stroke_finalized(stroke);
        assert.equal(count('webgpu.render_strokes'), 1);
        assert.equal(env.tile.calls.filter((c) => c[0] === 'add_stroke').length, 0,
            '接管期間不得向瓦片增量繪製');
    });

    test('on_stroke_finalized：Canvas2D 路徑維持既有瓦片增量 add_stroke', async () => {
        const env = installFakes();
        const page = bb.page_manager.get_current_page();
        const stroke = { id: 's1', points: [] };
        page.stroke_history.push(stroke);
        await bb._on_stroke_finalized(stroke);
        assert.deepEqual(env.tile.calls.filter((c) => c[0] === 'add_stroke'), [['add_stroke', stroke]]);
        assert.equal(bb.tile_renderer._strokeHistoryRef, page.stroke_history);
        assert.equal(count('webgpu.render_strokes'), 0);
    });

    test('resize：接管時走 GPU 全量重繪，瓦片不重建', async () => {
        const env = installFakes({ backend: 'webgpu' });
        withGpu();
        await bb._wgpu_render_all();          // 先決策：WebGPU 接管
        log = [];
        await bb.resize(800, 600);
        assert.equal(count('webgpu.render_strokes'), 1, 'resize 後 GPU 全量重繪');
        assert.equal(
            env.tile.calls.filter((c) => ['rebuild_all', 'mark_all'].includes(c[0])).length, 0);
    });

    test('resize：Canvas2D 路徑維持既有瓦片重建行為', async () => {
        const env = installFakes();
        await bb.resize(800, 600);
        assert.equal(env.tile.calls.filter((c) => c[0] === 'mark_all').length, 1);
        assert.equal(env.tile.calls.filter((c) => c[0] === 'rebuild_all').length, 1);
        assert.equal(count('webgpu.render_strokes'), 0);
    });

    test('destroy：銷燬調度器冪等，銷燬後渲染/同步均為空路徑', async () => {
        const env = installFakes({ backend: 'webgpu' });
        withGpu();
        await bb._wgpu_render_all();
        const rendersBefore = count('webgpu.render_strokes');
        bb.destroy();
        bb.destroy(); // 冪等
        assert.equal(env.webgpu.calls.filter((c) => c[0] === 'destroy').length, 1,
            '第二次銷燬不得重複銷燬 GPU 表面');
        // 銷燬後端必須全部为空路径，且不得把 GPU 表面重新拉起來（惰性重建被已銷燬句柄阻斷）
        const initsBefore = count('webgpu.init');
        assert.equal(await bb._wgpu_render_all(), false, '銷燬後渲染為空路徑');
        assert.equal(bb._wgpu_sync_view(), false, '銷燬後視圖同步為空路徑');
        assert.equal(count('webgpu.render_strokes'), rendersBefore, '銷燬後不再渲染');
        assert.equal(count('webgpu.init'), initsBefore, '銷燬後不得重新初始化 WebGPU 表面');
        assert.equal(env.webgpu.calls.filter((c) => c[0] === 'destroy').length, 1,
            '銷燬後的渲染嘗試同樣不得重複銷燬');
    });
});

// 供上方 describe 使用的時間線名稱列表（保持可讀性，避免魔法字符串散落）
function names() { return log.map((e) => e[0]); }
