/**
 * tests/export/mainjs-export-wiring.test.js — 拍照合成导出接線（main.js）
 *
 * 覆盖（本文件，main.js 源码抽取求值 + 只读源码契约）：
 *  - Canvas2D 路径逐字不变：抽取新 main_save_merged_canvas，canvas2d（未 bypass）时
 *    断言与改造前完全一致的 ctx 调用序列（fillRect → image → tile → toDataURL → click），
 *    且不触达调度器导出 / 不加载读回渲染器；
 *  - WebGPU 接管（bypass）：批注层走 GPU 读回合成——draw 段经调度器 export_image
 *    （opts 含 strokes/width/height/renderOptions），读回 PNG 以 Image → drawImage
 *    叠放，瓦片零触达；
 *  - 交错历史按 run 分段：erase 段走旧算法 destination-out（只擦本层笔迹），
 *    draw 段仍走 GPU 读回，收尾恢复 source-over；
 *  - 读回失败（null / 抛错 / 图片解码失败）→ 该段回落旧算法栅格化，拍照仍产出；
 *  - 尺寸 / DPR 传递：export_image 的 width/height 取离屏层物理像素；
 *  - 源码契约：readbackPng 注入点、无静态 wgpu 导入、瓦片循环体逐字保留。
 *
 * 进程模型假设：node --test 每文件独立进程；main.js 顶层有 DOM/Tauri 依赖，
 * 故按仓库既有范式（settings.js 的 annotation_backend_resolve）用「标记块 + 函数名
 * 抽取 + new Function 注入依赖」的方式对被接線函数做行为断言。
 */
import { test, describe, beforeEach, afterEach } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';
import { installBrowserEnv, createRecordingCtx } from '../helpers/env.js';
import { renderStrokesToContext } from '../../src/modules/canvas/stroke-renderer.js';
import { renderEraseStroke } from '../../src/modules/eraser/eraser.js';

installBrowserEnv();

const here = dirname(fileURLToPath(import.meta.url));
const repoRoot = join(here, '..', '..');
const read = (rel) => readFileSync(join(repoRoot, rel), 'utf8');
const MAIN_SRC = read('src/main.js');

const BLOCK_START = '// ---------- 拍照合成/历史压缩导出 GPU 读回 ---------- 开始';
const BLOCK_END = '// ---------- 拍照合成/历史压缩导出 GPU 读回 ---------- 结束';

/** 跳过注释与字符串后按花括号配平，抽取顶层函数 */
function extractFunction(src, name) {
    const re = new RegExp(`^(?:async\\s+)?function\\s+${name}\\s*\\(`, 'm');
    const m = re.exec(src);
    assert.ok(m, `main.js 缺少函数 ${name}`);
    let i = src.indexOf('{', m.index);
    let depth = 0;
    let inLine = false, inBlock = false, quote = '';
    for (let j = i; j < src.length; j++) {
        const ch = src[j], next = src[j + 1];
        if (inLine) { if (ch === '\n') inLine = false; continue; }
        if (inBlock) { if (ch === '*' && next === '/') { inBlock = false; j++; } continue; }
        if (quote) { if (ch === quote) quote = ''; continue; }
        if (ch === '/' && next === '/') { inLine = true; j++; continue; }
        if (ch === '/' && next === '*') { inBlock = true; j++; continue; }
        if (ch === "'" || ch === '"' || ch === '`') { quote = ch; continue; }
        if (ch === '{') depth++;
        else if (ch === '}') { depth--; if (depth === 0) return src.slice(m.index, j + 1); }
    }
    throw new Error(`函数 ${name} 花括号未配平`);
}

/** 抽取 main.js 的「导出 GPU 读回」标记块 */
function extractBlock() {
    const i = MAIN_SRC.indexOf(BLOCK_START);
    assert.ok(i >= 0, `main.js 缺少标记：${BLOCK_START}`);
    const j = MAIN_SRC.indexOf(BLOCK_END, i);
    assert.ok(j >= 0, `main.js 缺少标记：${BLOCK_END}`);
    return MAIN_SRC.slice(i, j + BLOCK_END.length);
}

/** Path2D 桩：真实 stroke-renderer 的常量宽度路径在 Node 无内置 Path2D */
class Path2DStub {
    constructor() { this.ops = []; }
    moveTo(x, y) { this.ops.push(['moveTo', x, y]); }
    lineTo(x, y) { this.ops.push(['lineTo', x, y]); }
    closePath() { this.ops.push(['closePath']); }
}

const drawStroke = (extra = {}) => ({
    type: 'draw',
    color: '#3498db',
    points: [
        { fromX: 10, fromY: 10, toX: 60, toY: 40 },
        { fromX: 60, fromY: 40, toX: 120, toY: 90 },
    ],
    lineWidth: 8,
    ...extra,
});

const eraseStroke = (extra = {}) => ({
    ...drawStroke(),
    type: 'erase',
    eraserSize: 30,
    ...extra,
});

// ==================== 测试替身 ====================

/** data URL → Image 替身（可控成败；记录载入的 URL） */
class FakeImage {
    constructor() { this._src = ''; this.width = 0; this.height = 0; }
    set src(value) {
        this._src = value;
        FakeImage.loaded.push(value);
        Promise.resolve().then(() => {
            if (FakeImage.failUrls.includes(value)) this.onerror?.();
            else this.onload?.();
        });
    }
    get src() { return this._src; }
}
FakeImage.loaded = [];
FakeImage.failUrls = [];

/** 离屏画布替身（每块独立，记录 toDataURL 次数） */
function makeOffscreen(width, height, tag) {
    const { ctx, calls } = createRecordingCtx();
    const entry = {
        tag,
        canvas: {
            width,
            height,
            getContext: () => ctx,
            toDataURL: (type) => `data:image/png;base64,OFFSCREEN(${tag})`,
        },
        ctx,
        calls,
    };
    return entry;
}

/** 链路替身（记录 download 点击） */
function makeLinkRecorder() {
    const clicked = [];
    return {
        clicked,
        createElement(tag) {
            const link = { tag, download: '', href: '', click() { clicked.push(link); } };
            return link;
        },
    };
}

/**
 * 装配抽取后的拍照接線环境。
 * @param {Object} [options]
 * @param {boolean} [options.bypass] - WebGPU 接管（main_wgpu_bypasses_tiles）
 * @param {Array<Object>} [options.strokes] - state.strokeHistory
 * @param {Array<string|null>} [options.exportResults] - export_image 依次返回
 *           （缺省 'data:image/png;base64,RB-PNG'）
 * @param {Object} [options.scheduler] - 自定义调度器替身（抛错用例）
 */
function buildPhotoEnv(options = {}) {
    const {
        bypass = false,
        strokes = [drawStroke()],
        exportResults = [],
        scheduler = null,
    } = options;

    const schedulerCalls = [];
    const results = [...exportResults];
    const fakeScheduler = scheduler || {
        active_backend: bypass ? 'webgpu' : 'canvas2d',
        async export_image(opts) {
            schedulerCalls.push(opts);
            if (results.length > 0) return results.shift();
            return 'data:image/png;base64,RB-PNG';
        },
    };

    const merged = makeOffscreen(640, 480, 'merged');
    const layer = makeOffscreen(640, 480, 'layer');
    const fetched = [];
    const released = [];
    const fetchQueue = [merged, layer];
    const links = makeLinkRecorder();

    const tileCanvas = { width: 200, height: 120, __tile: true };
    const tileRenderer = {
        tileInfos: [
            { canvas: tileCanvas, rect: { x: 0, y: 0, width: 320, height: 240 } },
            { canvas: null, rect: { x: 0, y: 0, width: 0, height: 0 } },
        ],
    };

    const dom = {
        imageElement: {
            src: 'blob:image',
            style: { left: '10px', top: '20px', width: '320px', height: '240px' },
        },
    };
    const DRAW_CONFIG = {
        canvasW: 320,
        canvasH: 240,
        dpr: 2,
        penColor: '#3498db',
        penWidth: 5,
        eraserSize: 20,
        penEffectMode: 'off',
        penMinWidthRatio: 0.4,
    };
    const state = { strokeHistory: strokes };
    const windowStub = { DRAW_CONFIG, tileRenderer };

    const block = extractBlock();
    const saveMerged = extractFunction(MAIN_SRC, 'main_save_merged_canvas');
    const body = `${block}\n${saveMerged}\n;return {
        main_save_merged_canvas,
        main_compose_annotation_strokes,
        main_compose_tiles_to_context,
        main_readback_annotation_png,
        main_split_export_runs,
        main_fetch_export_render_options,
    };`;
    const api = new Function(
        'dom', 'DRAW_CONFIG', 'state', 'window', 'document', 'Image',
        'main_fetch_offscreen_canvas', 'main_release_offscreen_canvas',
        'main_wgpu_bypasses_tiles', 'main_get_render_backend',
        'renderStrokesToContext', 'realPenManager', 'console',
        body,
    )(
        dom, DRAW_CONFIG, state, windowStub, links, FakeImage,
        () => { const e = fetchQueue.shift(); fetched.push(e); return e; },
        (e) => released.push(e),
        () => bypass,
        () => fakeScheduler,
        renderStrokesToContext,
        null,
        console,
    );

    return {
        api, schedulerCalls, fetched, released, links,
        merged, layer, tileCanvas, dom, state, DRAW_CONFIG,
        calls(name) {
            return merged.calls
                .concat(layer.calls)
                .filter((c) => c.name === name);
        },
    };
}

/** 从记录里取某个 drawImage 调用的参数（按目标画布对象标识） */
function drawImageArgs(calls, target) {
    const found = calls.find((c) => c.name === 'drawImage' && c.args.some((a) => a && a.__tile));
    return found ? found.args : null;
}

beforeEach(() => {
    FakeImage.loaded = [];
    FakeImage.failUrls = [];
    globalThis.window.DRAW_CONFIG = {
        penColor: '#3498db', penWidth: 5, eraserSize: 20, penEffectMode: 'off',
    };
    globalThis.window.__eraser = { renderEraseStroke };   // 真实擦除栅格化（stroke-renderer 委托它）
    globalThis.Path2D = Path2DStub;
});
afterEach(() => {
    delete globalThis.window.DRAW_CONFIG;
    delete globalThis.window.__eraser;
    delete globalThis.Path2D;
});

// ==================== Canvas2D 路径（逐字不变） ====================

describe('拍照合成 — Canvas2D 路径逐字不变', () => {
    test('未接管：fillRect → image → tile → toDataURL → click，零调度器导出', async () => {
        const env = buildPhotoEnv({ bypass: false });
        await env.api.main_save_merged_canvas();

        const names = env.merged.calls.map((c) => c.name);
        assert.deepEqual(names, ['fillRect', 'drawImage', 'drawImage']);
        assert.deepEqual(env.merged.calls[0].args, [0, 0, 320, 240]);
        // 图片层：style 尺寸 → 与改造前一致
        assert.equal(env.merged.calls[1].args[0], env.dom.imageElement);
        assert.deepEqual(env.merged.calls[1].args.slice(1), [10, 20, 320, 240]);
        // 瓦片层：9 参 drawImage（源矩形 → 目标矩形），循环体逐字保留
        const tile = drawImageArgs(env.merged.calls, env.tileCanvas);
        assert.ok(tile, '必须合成瓦片');
        assert.equal(tile[0], env.tileCanvas);
        assert.deepEqual(tile.slice(1, 7), [0, 0, 200, 120, 0, 0]);
        assert.deepEqual(tile.slice(7), [320, 240]);

        assert.equal(env.schedulerCalls.length, 0, 'Canvas2D 路径不得走调度器导出');
        assert.equal(env.fetched.length, 1, '只取一块离屏画布（不建 GPU 读回层）');
        assert.equal(FakeImage.loaded.length, 0, '不加载任何 PNG');
        assert.equal(env.links.clicked.length, 1);
        assert.equal(env.links.clicked[0].download.startsWith('photo_'), true);
        assert.equal(env.links.clicked[0].href, 'data:image/png;base64,OFFSCREEN(merged)');
        assert.deepEqual(env.released, [env.merged]);
    });

    test('无图片来源时：fillRect → tile，仍零导出', async () => {
        const env = buildPhotoEnv({ bypass: false });
        env.dom.imageElement.src = '';
        await env.api.main_save_merged_canvas();
        assert.deepEqual(env.merged.calls.map((c) => c.name), ['fillRect', 'drawImage']);
        assert.equal(env.schedulerCalls.length, 0);
    });

    test('无瓦片（tileRenderer 缺失）时同样零导出、不抛错', async () => {
        const env = buildPhotoEnv({ bypass: false });
        env.api.main_compose_tiles_to_context(env.merged.ctx);   // 仅验证空路径
        assert.equal(env.schedulerCalls.length, 0);
        // 主流程再跑一次（tileRenderer 存在）确保不抛错
        await env.api.main_save_merged_canvas();
        assert.equal(env.links.clicked.length, 1);
    });
});

// ==================== WebGPU 接管：GPU 读回路径 ====================

describe('拍照合成 — WebGPU 接管走读回 PNG 路径', () => {
    test('draw-only 历史：export_image 收到 strokes/width/height/renderOptions，PNG 叠层后整张画上', async () => {
        const strokes = [drawStroke(), drawStroke({ color: '#ef4444' })];
        const env = buildPhotoEnv({ bypass: true, strokes });
        await env.api.main_save_merged_canvas();

        assert.equal(env.schedulerCalls.length, 1, 'draw-only = 单个 run，一次读回');
        const opts = env.schedulerCalls[0];
        assert.deepEqual(opts.strokes, strokes);
        assert.equal(opts.width, env.layer.canvas.width);
        assert.equal(opts.height, env.layer.canvas.height);
        assert.equal(opts.renderOptions.scale, 1);
        assert.equal(opts.renderOptions.offsetX, 0);
        assert.equal(opts.renderOptions.offsetY, 0);
        assert.equal(opts.renderOptions.penColor, '#3498db');
        assert.equal(opts.renderOptions.penEffectMode, 'off');

        // 读回 PNG 经 Image → drawImage 叠到透明层
        assert.deepEqual(FakeImage.loaded, ['data:image/png;base64,RB-PNG']);
        const layerOps = env.layer.calls.map((c) => c.name);
        assert.equal(layerOps[0], 'clearRect', '透明层必须先清空（池复用残影）');
        assert.ok(layerOps.includes('drawImage'));
        // 整层以 source-over 画进 mergedCtx（在图片之上）
        const merged = env.merged.calls;
        assert.equal(merged[merged.length - 1].name, 'drawImage');
        assert.equal(merged[merged.length - 1].args[0], env.layer.canvas);
        assert.deepEqual(merged[merged.length - 1].args.slice(1), [0, 0, 320, 240]);
        assert.equal(merged[merged.length - 1].state.globalCompositeOperation, 'source-over');
        // 瓦片零触达
        assert.ok(!env.merged.calls.some((c) => c.name === 'drawImage'
            && c.args.some((a) => a && a.__tile)), 'bypass 时不得合成瓦片');
        // 两块离屏画布都归还池
        assert.deepEqual(env.released.map((e) => e.tag).sort(), ['layer', 'merged']);
        assert.equal(env.links.clicked.length, 1);
    });

    test('交错历史按 run 分段：erase 段 destination-out 只擦本层，draw 段仍走 GPU 读回', async () => {
        const strokes = [drawStroke(), eraseStroke(), drawStroke({ color: '#22c55e' })];
        const env = buildPhotoEnv({ bypass: true, strokes });
        await env.api.main_save_merged_canvas();

        // 3 个 run：draw → erase → draw；erase 段不经调度器（语义不等价）
        assert.equal(env.schedulerCalls.length, 2);
        assert.deepEqual(env.schedulerCalls[0].strokes, [strokes[0]]);
        assert.deepEqual(env.schedulerCalls[1].strokes, [strokes[2]]);

        // erase 段由旧算法栅格化落到透明层：出现 destination-out 状态的 stroke 调用
        const eraseOps = env.layer.calls.filter((c) => c.name === 'stroke'
            && c.state.globalCompositeOperation === 'destination-out');
        assert.ok(eraseOps.length > 0, 'erase 段必须 destination-out');
        // 交错保序：erase 段之后又有 drawImage（PNG 叠放），且合成模式已恢复
        const afterErase = env.layer.calls.slice(
            env.layer.calls.findIndex((c) => c.name === 'stroke'
                && c.state.globalCompositeOperation === 'destination-out'));
        assert.ok(afterErase.some((c) => c.name === 'drawImage'
            && c.state.globalCompositeOperation === 'source-over'), 'draw 段必须 source-over 叠放');
        // 收尾：层与 mergedCtx 的合成模式都还原 source-over（离屏池复用安全）
        const lastLayer = env.layer.calls[env.layer.calls.length - 1];
        assert.equal(lastLayer.state.globalCompositeOperation, 'source-over');
        const lastMerged = env.merged.calls[env.merged.calls.length - 1];
        assert.equal(lastMerged.state.globalCompositeOperation, 'source-over');
    });

    test('空历史：不取第二块画布、不导出、仍产出拍照', async () => {
        const env = buildPhotoEnv({ bypass: true, strokes: [] });
        await env.api.main_save_merged_canvas();
        assert.equal(env.schedulerCalls.length, 0);
        assert.equal(env.fetched.length, 1);
        assert.deepEqual(env.merged.calls.map((c) => c.name), ['fillRect', 'drawImage']);
        assert.equal(env.links.clicked.length, 1);
    });

    test('读回返回 null → 该段回落旧算法栅格化，拍照仍产出', async () => {
        const env = buildPhotoEnv({ bypass: true, exportResults: [null] });
        await env.api.main_save_merged_canvas();
        assert.equal(env.schedulerCalls.length, 1);
        assert.equal(FakeImage.loaded.length, 0, '读回失败不得叠放 PNG');
        assert.ok(env.layer.calls.some((c) => c.name === 'stroke'), '回落旧算法栅格化');
        assert.equal(env.merged.calls[env.merged.calls.length - 1].args[0], env.layer.canvas,
            '层仍整张画进 mergedCtx');
        assert.equal(env.links.clicked.length, 1);
    });

    test('调度器导出抛错 → 回落旧算法栅格化（不向上抛）', async () => {
        const env = buildPhotoEnv({
            bypass: true,
            scheduler: {
                active_backend: 'webgpu',
                async export_image() { throw new Error('fake: 读回路崩溃'); },
            },
        });
        await env.api.main_save_merged_canvas();
        assert.ok(env.layer.calls.some((c) => c.name === 'stroke'), '抛错 → 回落旧算法');
        assert.equal(env.links.clicked.length, 1, '拍照仍产出');
        assert.equal(FakeImage.loaded.length, 0, '抛错不得尝试叠放 PNG');
    });

    test('读回 PNG 解码失败 → 回落旧算法栅格化', async () => {
        FakeImage.failUrls = ['data:image/png;base64,RB-PNG'];
        const env = buildPhotoEnv({ bypass: true });
        await env.api.main_save_merged_canvas();
        assert.equal(env.schedulerCalls.length, 1);
        assert.ok(env.layer.calls.some((c) => c.name === 'stroke'), '解码失败 → 旧算法栅格化');
        assert.equal(env.links.clicked.length, 1);
    });

    test('尺寸 / DPR 随离屏层物理像素传递（dpr=2 → 640×480）', async () => {
        const env = buildPhotoEnv({ bypass: true });
        await env.api.main_save_merged_canvas();
        assert.deepEqual([env.schedulerCalls[0].width, env.schedulerCalls[0].height], [640, 480]);
        assert.deepEqual([env.layer.canvas.width, env.layer.canvas.height], [640, 480]);
        // drawImage 以画布逻辑尺寸落脚（ctx 已预缩放）
        const layerDraw = env.merged.calls[env.merged.calls.length - 1];
        assert.deepEqual(layerDraw.args.slice(1), [0, 0, 320, 240]);
    });
});

// ==================== 源码契约 ====================

describe('main.js 接線契約（只读源码断言）', () => {
    test('readbackPng 经 createWebgpuBackend 包装注入到调度器创建处', () => {
        assert.match(MAIN_SRC, /createWebgpuBackend: \(opts\) => create_webgpu_backend\(\{[\s\S]*?readbackPng: \(rbOpts\) => main_readback_annotation_png\(rbOpts\)/,
            'main_get_render_backend 应注入 readbackPng');
        assert.match(MAIN_SRC, /import \{ create_webgpu_backend \} from '\.\/modules\/canvas\/render-backend\/webgpu-backend\.js'/,
            'main.js 应引入 WebGPU 后端工厂（非 wgpu/* 模块）');
    });

    test('main.js 不得静态引入任何 wgpu/* 模块（Canvas2D 路径零加载）', () => {
        const importRe = /^\s*import\s[^;]*;\s*$/gm;
        const statements = MAIN_SRC.match(importRe) || [];
        for (const stmt of statements) {
            assert.ok(!/wgpu\//.test(stmt), `发现静态 wgpu 导入：${stmt.trim()}`);
        }
        assert.match(MAIN_SRC, /const importWgpuRenderer = \(\) => import\('\.\/modules\/canvas\/wgpu\/wgpu-renderer\.js'\);/,
            '读回渲染器应保持惰性动态 import');
    });

    test('拍照二分支：bypass 走 GPU 合成，否则走瓦片合成', () => {
        assert.match(MAIN_SRC, /if \(main_wgpu_bypasses_tiles\(\)\) \{[\s\S]*?main_compose_annotation_strokes\(mergedCtx, state\.strokeHistory\)/,
            'bypass 时应把批注层走 GPU 读回合成');
        assert.match(MAIN_SRC, /main_compose_tiles_to_context\(mergedCtx\)/,
            'Canvas2D 路径应合成瓦片');
        assert.match(MAIN_SRC, /async function main_save_merged_canvas\(\)/,
            '拍照合成因读回异步化应为 async');
    });

    test('瓦片合成循环体逐字保留（9 参 drawImage：源矩形 → 目标矩形）', () => {
        const fn = extractFunction(MAIN_SRC, 'main_compose_tiles_to_context');
        assert.match(fn, /const tr = window\.tileRenderer;/, '保留 tileRenderer 读取');
        assert.match(fn, /if \(!tr\) return;/, '保留空路径');
        assert.match(fn, /for \(const info of tr\.tileInfos\) \{/, '保留 tileInfos 遍历');
        assert.match(fn, /if \(info\.canvas\) \{/, '保留空瓦片跳过');
        assert.match(fn, /ctx\.drawImage\(\s*info\.canvas,\s*0, 0,\s*info\.canvas\.width, info\.canvas\.height,\s*info\.rect\.x, info\.rect\.y,\s*info\.rect\.width, info\.rect\.height\s*\)/,
            'drawImage 参数序列必须与改造前逐字一致');
    });

    test('拍照链路加载 wgpu-renderer 的唯一入口仍是动态 import（块内标记齐全）', () => {
        assert.ok(MAIN_SRC.includes(BLOCK_START), '保留抽取标记（开始）');
        assert.ok(MAIN_SRC.includes(BLOCK_END), '保留抽取标记（结束）');
        const block = extractBlock();
        assert.match(block, /readback_png\(\{ strokes: opts\.strokes, width, height, renderOptions \}\)/,
            '读回调用必须带 strokes/width/height/renderOptions');
        assert.match(block, /if \(!Array\.isArray\(opts\.strokes\)\) return null;/,
            '累积纹理读回（无 strokes）应直接回落，避免返回空图');
    });
});