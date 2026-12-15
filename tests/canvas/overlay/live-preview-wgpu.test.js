/**
 * canvas/overlay/live-preview-wgpu.test.js — 实时预览 overlay 迁移 WGPU（全量迁移序列·overlay 项）
 *
 * 覆盖：
 *  A. 预览 stage（wgpu-annotation-layer.create_preview_stage）：
 *     - 可用性探测（开关 / navigator.gpu，零副作用）；
 *     - begin：自建表面 + 历史同帧合成 + 每笔重置离屏（不残留上一笔预览）；
 *     - submit_segments：增量追加（draw/erase 分组与全量路径一致）、串行化、
 *       历史不被重绘（双绘防线）、预览不写历史、视图整笔固定；
 *     - end：末段收尾 + 预览表面销毁；提交后主表面全量渲染不重不漏；
 *     - 运行期失败 → sticky 不可用 + onInactive 回调（调用方回退 Canvas2D overlay）；
 *     - destroy 幂等。
 *  B. batch-draw sink 接管/回退：
 *     - 无 sink 时 overlay 行为逐字不变（既有测试守住，此处补关键不变量）；
 *     - 有 sink 时不碰 overlay/瓦片、增量提交（前导节点保证 ribbon 连续）；
 *     - init_start 隐藏/恢复 overlay；handle_end 走 sink 分支（末段收尾 + 卸载 + 不清 overlay）；
 *     - 原样回放（rawWidth 不做笔效重算）。
 *  C. 源码契约：main.js 接线（动态 import 工厂 / 两点安装 / 失败回退回放）与
 *     batch-draw 的 sink 旁路守卫。
 *
 * 进程模型假设：node --test 每文件独立进程；全局桩互不影响。
 */
import { test, describe, beforeEach, afterEach } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';
import {
    installBrowserEnv,
    installNavigator,
    installRafQueue,
    createRecordingCtx,
} from '../../helpers/env.js';
import { createFakeAnnotationCanvas, createFakeGpu } from '../../helpers/fake-gpu.js';
import { create_preview_stage } from '../../../src/modules/canvas/wgpu/wgpu-annotation-layer.js';
import { create_wgpu_integration } from '../../../src/modules/canvas/wgpu/wgpu-integration.js';
import '../../helpers/browser-prelude.js'; // 必须早于 batch-draw 安装 window/document
import '../../../src/modules/canvas/batch-draw.js';

installBrowserEnv(); // window = globalThis，供 DRAW_CONFIG / state 读写

const here = dirname(fileURLToPath(import.meta.url));
const repoRoot = join(here, '..', '..', '..');
const read = (rel) => readFileSync(join(repoRoot, rel), 'utf8');

// ==================== 测试替身 ====================

/** 容器替身：记录 appendChild / removeChild */
function makeContainer() {
    const children = [];
    return {
        children,
        get childCount() { return children.length; },
        appendChild(el) { children.push(el); el.parentNode = this; return el; },
        removeChild(el) {
            const i = children.indexOf(el);
            if (i >= 0) children.splice(i, 1);
            el.parentNode = null;
            return el;
        },
    };
}

/** 包装 queue.writeBuffer 捕获 uniform 浮点内容（fake 只记录 byteLength） */
function captureUniform(fake) {
    const snapshots = [];
    const dev = fake.device;
    const orig = dev.queue.writeBuffer;
    dev.queue.writeBuffer = function (buffer, offset, data) {
        orig.call(this, buffer, offset, data);
        if (buffer.label === 'wgpu-annotation-uniform' && data && data.length >= 8) {
            snapshots.push(Array.from(data.slice(0, 8)));
        }
    };
    return snapshots;
}

/** 最简 draw 段（与 main.js 中 stroke 点结构同构） */
const seg = (fromX, fromY, toX, toY, extra = {}) => ({
    type: 'draw', color: '#ff0000', lineWidth: 6,
    fromX, fromY, toX, toY, ...extra,
});

/** 历史笔画 fixture（committed 形状） */
const drawStroke = (extra = {}) => ({
    type: 'draw',
    color: '#3498db',
    points: [
        { fromX: 0, fromY: 0, toX: 30, toY: 0 },
        { fromX: 30, fromY: 0, toX: 60, toY: 40 },
    ],
    lineWidth: 8,
    ...extra,
});

const eraseStroke = (extra = {}) => ({
    type: 'erase',
    color: '#000000',
    eraserSize: 24,
    points: drawStroke().points,
    ...extra,
});

const logCount = (log, name) => log.filter((e) => e[0] === name).length;

// ==================== 环境 ====================

/** document.createElement('canvas') 替身：复用 fake-gpu 画布（带 webgpu context 记录） */
function installDocumentStub(log) {
    const created = [];
    globalThis.document = {
        createElement(tag) {
            const canvas = createFakeAnnotationCanvas('webgpu', log);
            canvas.tag = tag;
            canvas.className = '';
            canvas.parentNode = null;
            created.push(canvas);
            return canvas;
        },
    };
    return { created };
}

const savedDocument = globalThis.document;

let fake = null;
let container = null;
let created = [];
let uniforms = [];

function baseConfig(extra = {}) {
    globalThis.window.DRAW_CONFIG = {
        annotationBackend: 'webgpu',
        canvasW: 200,
        canvasH: 100,
        baseDpr: 2,
        dprMin: 1,
        dprMax: 4,
        dprStep: 0.25,
        dynamicDprEnabled: true,
        penColor: '#3498db',
        penWidth: 5,
        eraserSize: 20,
        penEffectMode: 'off',
        ...extra,
    };
    globalThis.window.state = { scale: 1, canvasX: 0, canvasY: 0 };
    globalThis.window.strokeHistory = [];
}

function makeStage(extra = {}) {
    return create_preview_stage({
        container,
        getConfig: () => globalThis.window.DRAW_CONFIG,
        getState: () => globalThis.window.state,
        getStrokes: () => globalThis.window.strokeHistory || [],
        ...extra,
    });
}

beforeEach(() => {
    baseConfig();
    fake = createFakeGpu();
    installNavigator({ gpu: fake.gpu });
    const doc = installDocumentStub(fake.log);
    created = doc.created;
    container = makeContainer();
    uniforms = captureUniform(fake);
});

afterEach(() => {
    delete globalThis.window.DRAW_CONFIG;
    delete globalThis.window.state;
    delete globalThis.window.strokeHistory;
    delete globalThis.window.get_pen_effect_mode;
    delete globalThis.window.__eraser;
    delete globalThis.window.tileRenderer;
    Object.defineProperty(globalThis, 'document', {
        value: savedDocument, configurable: true, writable: true,
    });
});

// ==================== A. 预览 stage ====================

describe('预览 stage — 可用性探测（零副作用）', () => {
    test('开关非 webgpu：available=false 且不创建画布 / 不触达 GPU', () => {
        baseConfig({ annotationBackend: 'canvas2d' });
        const stage = makeStage();
        assert.equal(stage.available, false);
        assert.equal(stage.active, false);
        assert.equal(created.length, 0, '不得创建任何 DOM');
        assert.equal(logCount(fake.log, 'configure'), 0, '不得配置 GPU 上下文');
    });

    test('webgpu + navigator.gpu：available=true（仍不创建画布——惰性）', () => {
        const stage = makeStage();
        assert.equal(stage.available, true);
        assert.equal(stage.active, false);
        assert.equal(created.length, 0, 'available 探测不得产生副作用');
        assert.equal(logCount(fake.log, 'configure'), 0);
    });

    test('webgpu 但无 navigator.gpu：available=false', () => {
        installNavigator();
        const stage = makeStage();
        assert.equal(stage.available, false);
    });
});

describe('预览 stage — begin（自建表面 + 历史同帧合成 + 每笔重置）', () => {
    test('begin：画布入容器、CSS=画布尺寸、设备像素=尺寸×DPR、z-index 压过 GPU 批注画布、可见', async () => {
        const stage = makeStage();
        const ok = await stage.begin([]);
        assert.equal(ok, true);
        assert.equal(stage.active, true);
        assert.equal(container.childCount, 1, '预览画布应入容器');
        const c = stage.canvas;
        assert.equal(c.tag, 'canvas');
        assert.equal(c.className, 'wgpu-preview-canvas');
        assert.equal(c.style.width, '200px');
        assert.equal(c.style.height, '100px');
        assert.equal(c.style.zIndex, '4', 'z-index 4：与 draw-overlay 同级、压过 GPU 批注画布（3）');
        assert.equal(c.style.pointerEvents, 'none');
        assert.equal(c.style.visibility, '', '预览进行中应可见');
        // 设备像素：200×calc_preview_dpr(scale=1, baseDpr=2) = 200×2
        assert.equal(c.width, 400);
        assert.equal(c.height, 200);
        assert.equal(stage.view.dpr, 2);
    });

    test('begin：历史全量合成（configure + 累积 pass + draw + composite，一次提交）', async () => {
        const history = [drawStroke()];
        const stage = makeStage();
        const ok = await stage.begin(history);
        assert.equal(ok, true);
        const log = fake.log;
        assert.ok(log.some((e) => e[0] === 'configure' && e[1] === 'bgra8unorm' && e[2] === 'premultiplied'));
        assert.equal(logCount(log, 'submit'), 1, '历史一次提交');
        const pipelines = log.filter((e) => e[0] === 'setPipeline').map((e) => e[1]);
        assert.deepEqual(pipelines, ['wgpu-annotation-draw', 'wgpu-annotation-composite']);
        assert.equal(logCount(log, 'drawIndexed'), 1, '历史 draw 一次索引绘制');
        assert.ok(log.some((e) => e[0] === 'draw' && e[1] === 3), '合成为全屏三角形');
        // 首帧离屏新建 → clear（历史从零合成，无残留）
        const passes = log.filter((e) => e[0] === 'beginRenderPass');
        assert.equal(passes.length, 2);
        assert.equal(passes[0][1], 'clear');
    });

    test('begin：draw/erase 交错历史保序提交（同 pass 内先 draw 后 erase，一次合成）', async () => {
        const stage = makeStage();
        await stage.begin([drawStroke(), eraseStroke()]);
        const pipelines = fake.log.filter((e) => e[0] === 'setPipeline').map((e) => e[1]);
        // 文档级渲染：一个累积 pass 内按区间顺序切换管线，随后一次全屏合成
        assert.deepEqual(pipelines, [
            'wgpu-annotation-draw', 'wgpu-annotation-erase', 'wgpu-annotation-composite',
        ]);
        assert.equal(logCount(fake.log, 'submit'), 1, '整份历史一次提交');
    });

    test('每笔 begin 重置离屏表面：第二条笔画的累积 pass 首帧 clear（不残留上一笔预览）', async () => {
        const stage = makeStage();
        await stage.begin([drawStroke()]);
        await stage.end([]);
        const submitsAfterFirst = logCount(fake.log, 'submit');
        await stage.begin([drawStroke()]);
        // 第二笔的历史提交同样从 clear 开始（离屏纹理已随核心重建重置）
        const passes = fake.log.filter((e) => e[0] === 'beginRenderPass');
        assert.equal(passes.length, 4, '两笔各一次累积 + 合成');
        assert.equal(passes[2][1], 'clear', '第二笔首帧必须 clear（否则上一笔预览残留 → 双绘/残影）');
        assert.equal(logCount(fake.log, 'submit'), submitsAfterFirst + 1);
    });

    test('空历史：begin 直接激活（无提交，离屏留待增量首帧 clear）', async () => {
        const stage = makeStage();
        const ok = await stage.begin([]);
        assert.equal(ok, true);
        assert.equal(stage.active, true);
        assert.equal(logCount(fake.log, 'submit'), 0);
        assert.equal(stage.stats.begins, 1);
    });
});

describe('预览 stage — submit_segments（增量追加 / 不双绘）', () => {
    test('draw 增量段作为一条普通 stroke 提交（points/storedWidths 逐段宽度与实时预览一致）', async () => {
        const stage = makeStage();
        await stage.begin([drawStroke()]);
        const submitsBefore = logCount(fake.log, 'submit');
        const drawIndexedBefore = logCount(fake.log, 'drawIndexed');

        const ok = await stage.submit_segments([seg(0, 0, 10, 0), seg(10, 0, 20, 5, { lineWidth: 4 })]);
        assert.equal(ok, true);
        assert.equal(stage.active, true);

        const submit = stage.last_submit;
        assert.equal(submit.items.length, 2);
        assert.equal(submit.stroke.type, 'draw');
        assert.equal(submit.stroke.color, '#ff0000');
        assert.deepEqual(submit.stroke.points, [
            { fromX: 0, fromY: 0, toX: 10, toY: 0 },
            { fromX: 10, fromY: 0, toX: 20, toY: 5 },
        ]);
        assert.deepEqual(submit.stroke.storedWidths, [6, 4], '逐段宽度原样进入 storedWidths');

        // 双绘防线：本帧只画增量——历史几何未被重绘
        assert.equal(logCount(fake.log, 'submit'), submitsBefore + 1);
        assert.equal(logCount(fake.log, 'drawIndexed'), drawIndexedBefore + 1, '只追加一次 draw 绘制（历史不重绘）');
        assert.deepEqual(
            fake.log.filter((e) => e[0] === 'setPipeline').slice(-2).map((e) => e[1]),
            ['wgpu-annotation-draw', 'wgpu-annotation-composite'],
        );
        assert.equal(stage.stats.segments, 2);
        assert.equal(stage.stats.strokes, 1);
    });

    test('erase 增量段走 erase 管线（destination-out 对预览表面的历史副本生效）', async () => {
        const stage = makeStage();
        await stage.begin([drawStroke()]);
        const ok = await stage.submit_segments([seg(0, 0, 10, 0, { type: 'erase', color: '#000000', lineWidth: 24 })]);
        assert.equal(ok, true);
        const submit = stage.last_submit;
        assert.equal(submit.stroke.type, 'erase');
        assert.equal(submit.stroke.eraserSize, 24, '擦除基宽取段宽度（与 _resolve_base_width 语义一致）');
        const pipelines = fake.log.filter((e) => e[0] === 'setPipeline').map((e) => e[1]);
        assert.deepEqual(pipelines.slice(-2), ['wgpu-annotation-erase', 'wgpu-annotation-composite']);
    });

    test('连续提交串行化：第二段追加时累积 pass load（保留既有内容，不重绘、不覆盖）', async () => {
        const stage = makeStage();
        await stage.begin([drawStroke()]);
        const p1 = stage.submit_segments([seg(0, 0, 10, 0)]);
        const p2 = stage.submit_segments([seg(10, 0, 20, 5)]);   // 不 await 第一次：乱序调用
        assert.equal(await p1, true);
        assert.equal(await p2, true);
        // 每帧两个 pass：偶数下标 = 离屏累积、奇数下标 = 合成（合成恒 clear 交换链）
        const passes = fake.log.filter((e) => e[0] === 'beginRenderPass');
        const accumulate = passes.filter((_, i) => i % 2 === 0).map((e) => e[1]);
        // 帧1（历史）clear、帧2（增量1）load、帧3（增量2）load
        assert.deepEqual(accumulate, ['clear', 'load', 'load'], '既有内容跨提交保留（增量模型）');
        assert.equal(logCount(fake.log, 'drawIndexed'), 3, '一次历史 + 两次增量，各画一次');
    });

    test('未激活（begin 前 / end 后）提交一律 false，不触达 GPU', async () => {
        const stage = makeStage();
        assert.equal(await stage.submit_segments([seg(0, 0, 10, 0)]), false);
        assert.equal(logCount(fake.log, 'submit'), 0);
        await stage.begin([]);
        await stage.end([]);
        assert.equal(stage.active, false);
        assert.equal(await stage.submit_segments([seg(0, 0, 10, 0)]), false);
    });

    test('预览不写历史：begin/submit 全程不改动传入的笔画表', async () => {
        const history = [drawStroke()];
        globalThis.window.strokeHistory = history;
        const stage = makeStage();
        await stage.begin(history);
        await stage.submit_segments([seg(0, 0, 10, 0)]);
        assert.equal(history.length, 1, '预览笔迹不得进入历史（提交由主路径负责）');
        assert.equal(globalThis.window.strokeHistory.length, 1);
    });

    test('空段表提交：true 且不提交（与 stroke-renderer 空列表早退一致）', async () => {
        const stage = makeStage();
        await stage.begin([]);
        assert.equal(await stage.submit_segments([]), true);
        assert.equal(await stage.submit_segments(null), true);
        assert.equal(logCount(fake.log, 'submit'), 0);
    });
});

describe('预览 stage — 视图语义（DPR/缩放与主路径一致）', () => {
    test('view 透传 uniform：scale/offset 与主批注路径同一份 state（预览与提交笔迹同基准）', async () => {
        globalThis.window.state = { scale: 1.5, canvasX: 7, canvasY: 9 };
        const stage = makeStage();
        await stage.begin([drawStroke()]);
        await stage.submit_segments([seg(0, 0, 10, 0)]);
        // uniform: [resolution.x, resolution.y, dpr, scale, offsetX, offsetY, ...]
        const last = uniforms[uniforms.length - 1];
        assert.equal(last[2], 3, 'dpr = ceil(1.5*2/0.25)*0.25 = 3（与 calc_annotation_dpr 同公式）');
        assert.equal(last[3], 1.5, 'scale 透传');
        assert.equal(last[4], 7, 'offsetX = canvasX');
        assert.equal(last[5], 9, 'offsetY = canvasY');
        const c = stage.canvas;
        // 首段提交后交换链收缩到笔画包络盒（合成面积 ∝ 笔画而不是整屏）；
        // 离屏表面仍是整幅画布，笔画 uniform 的分辨率/视图不受影响。
        assert.ok(c.width > 0 && c.width < 200 * 3, '交换链收缩为子矩形');
        assert.ok(c.height > 0 && c.height < 100 * 3, '交换链收缩为子矩形');
        assert.equal(c.width, Math.round(parseFloat(c.style.width) * 3), '物理尺寸 = CSS 盒 × dpr');
        assert.equal(c.height, Math.round(parseFloat(c.style.height) * 3));
        assert.ok(parseFloat(c.style.left) >= 0 && parseFloat(c.style.top) >= 0, '画布定位在包络盒原点');
    });

    test('预览表面与主批注表面同几何：CSS 盒、设备像素、DPR 完全一致', async () => {
        globalThis.window.state = { scale: 2, canvasX: 0, canvasY: 0 };
        const fakeMain = createFakeGpu();
        installNavigator({ gpu: fakeMain.gpu });
        installDocumentStub(fakeMain.log);
        const mainContainer = makeContainer();
        const integration = create_wgpu_integration({
            container: mainContainer,
            getConfig: () => globalThis.window.DRAW_CONFIG,
            getState: () => globalThis.window.state,
            getStrokes: () => [],
        });
        await integration.render_all([drawStroke()], { canvasX: 0, canvasY: 0, scale: 2 });
        const mainCanvas = integration.canvas;
        assert.ok(mainCanvas, '主批注表面应已创建');

        const stage = makeStage();
        await stage.begin([drawStroke()]);
        const previewCanvas = stage.canvas;

        assert.notEqual(previewCanvas, mainCanvas, '预览表面必须自建（与主批注表面物理隔离）');
        assert.equal(previewCanvas.style.width, mainCanvas.style.width, 'CSS 盒与主表面同基准');
        assert.equal(previewCanvas.style.height, mainCanvas.style.height);
        assert.equal(previewCanvas.width, mainCanvas.width, '设备像素一致 → 缩放/DPR 下预览与提交笔迹同基准');
        assert.equal(previewCanvas.height, mainCanvas.height);
        assert.equal(previewCanvas.style.zIndex, '4');
        assert.equal(mainCanvas.style.zIndex, '3');
    });

    test('视图整笔固定：笔画中途缩放不重映射已画像素（提交后由主表面 sync_view 统一处理）', async () => {
        const stage = makeStage();
        await stage.begin([drawStroke()]);
        const scaleAtBegin = stage.view.scale;
        globalThis.window.state.scale = 3;
        await stage.submit_segments([seg(0, 0, 10, 0)]);
        assert.equal(stage.view.scale, scaleAtBegin, '视图在 begin 时冻结');
        assert.equal(uniforms[uniforms.length - 1][3], scaleAtBegin, '增量提交仍用 begin 时视图');
        // 交换链尺寸由笔画包络盒 × 冻结的 dpr 决定，不随中途缩放变动
        const c = stage.canvas;
        assert.equal(c.width, Math.round(parseFloat(c.style.width) * stage.view.dpr));
        assert.equal(c.height, Math.round(parseFloat(c.style.height) * stage.view.dpr));
    });
});

describe('预览 stage — end / destroy（表面销毁 / 幂等）', () => {
    test('end：先提交末段收尾（3 段节点覆盖 [lastMid, lastTo]），再复位预览表面（保留核心）', async () => {
        const stage = makeStage();
        await stage.begin([drawStroke()]);
        await stage.submit_segments([seg(0, 0, 10, 0)]);
        const submitsBefore = logCount(fake.log, 'submit');
        const devicesBefore = logCount(fake.log, 'destroyDevice');

        const tail = [seg(5, 0, 5, 0), seg(5, 0, 10, 0), seg(10, 0, 10, 0)];
        assert.equal(await stage.end(tail), true);

        assert.equal(logCount(fake.log, 'submit'), submitsBefore + 1, '末段收尾应有一次提交');
        const submit = stage.last_submit;
        assert.deepEqual(submit.stroke.points.map((p) => [p.fromX, p.toX]), [[5, 5], [5, 10], [10, 10]]);
        assert.equal(stage.active, false, '预览表面随即复位');
        assert.equal(stage.canvas.style.visibility, 'hidden', '复位后隐藏（不残留预览像素）');
        assert.equal(logCount(fake.log, 'destroyDevice'), devicesBefore, '核心跨笔复用（不逐笔重建 device）');
    });

    test('end 后不得再提交；再次 begin 重新激活（画布复用、核心重建）', async () => {
        const stage = makeStage();
        await stage.begin([]);
        await stage.end([]);
        assert.equal(await stage.submit_segments([seg(0, 0, 10, 0)]), false);

        const ok = await stage.begin([drawStroke()]);
        assert.equal(ok, true);
        assert.equal(stage.active, true);
        assert.equal(container.childCount, 1, '画布跨笔画复用（不逐笔重建 DOM）');
        assert.equal(created.length, 1, '第二条笔画不创建新画布');
        assert.equal(await stage.submit_segments([seg(0, 0, 10, 0)]), true);
    });

    test('end 不传尾段：只销毁表面，无多余提交', async () => {
        const stage = makeStage();
        await stage.begin([]);
        const submits = logCount(fake.log, 'submit');
        await stage.end();
        assert.equal(logCount(fake.log, 'submit'), submits);
        assert.equal(stage.active, false);
    });

    test('destroy 幂等：两次调用只毁一次，画布移出容器，之后全空路径', async () => {
        const stage = makeStage();
        await stage.begin([drawStroke()]);
        const devices = logCount(fake.log, 'destroyDevice');
        stage.destroy();
        stage.destroy();
        assert.equal(stage.destroyed, true);
        assert.equal(logCount(fake.log, 'destroyDevice'), devices + 1);
        assert.equal(container.childCount, 0);
        assert.equal(await stage.begin([]), false);
        assert.equal(await stage.submit_segments([seg(0, 0, 10, 0)]), false);
        assert.equal(await stage.end([]), false);
    });

    test('提交后不双绘：预览增量只进预览表面，主表面提交序列不被污染', async () => {
        const stage = makeStage();
        const history = [drawStroke()];
        globalThis.window.strokeHistory = history;

        await stage.begin(history);
        const stageSubmits = stage.stats.submits;
        // 增量提交的形状必须只含本批段——历史几何不随预览重绘
        await stage.submit_segments([seg(0, 0, 10, 0), seg(10, 0, 20, 0)]);
        assert.equal(stage.stats.submits, stageSubmits + 1);
        assert.equal(stage.last_submit.items.length, 2, '本批只含增量（历史不在增量提交里）');
        assert.equal(stage.last_submit.stroke.points.length, 2);

        await stage.end([]);
        assert.equal(stage.active, false);
        // 表面已销毁：预览无法再向任何表面绘制（提交后的全量渲染只在主表面进行）
        const submitsAfterEnd = logCount(fake.log, 'submit');
        assert.equal(await stage.submit_segments([seg(0, 0, 10, 0)]), false);
        assert.equal(logCount(fake.log, 'submit'), submitsAfterEnd, '销毁后零提交');

        // 主表面全量渲染（committed 路径的入口语义）：笔数=历史长度、与预览增量无关
        const mainContainer = makeContainer();
        const integration = create_wgpu_integration({
            container: mainContainer,
            getConfig: () => globalThis.window.DRAW_CONFIG,
            getState: () => globalThis.window.state,
            getStrokes: () => globalThis.window.strokeHistory,
        });
        await integration.render_all(history, { canvasX: 0, canvasY: 0, scale: 1 });
        assert.equal(integration.stats.strokes, history.length, '主表面渲染全量历史');
        assert.equal(integration.stats.compositeCalls, 1, '主表面一次合成');
        assert.notEqual(integration.canvas, stage.canvas, '两表面物理隔离');
        assert.equal(mainContainer.children[0].style.zIndex, '3');
        assert.equal(stage.canvas.style.zIndex, '4');
    });
});

describe('预览 stage — 运行期失败与 sticky 回退', () => {
    test('begin 失败（requestDevice 拒绝）：返回 false + sticky + onInactive 回调 + 画布清理', async () => {
        const bad = createFakeGpu({ failDevice: true });
        installNavigator({ gpu: bad.gpu });
        const doc = installDocumentStub(bad.log);
        const badCreated = doc.created;
        const badContainer = makeContainer();
        const inactive = [];
        const stage = create_preview_stage({
            container: badContainer,
            getConfig: () => globalThis.window.DRAW_CONFIG,
            getState: () => globalThis.window.state,
            getStrokes: () => [],
            hooks: { onInactive: (reason) => inactive.push(reason) },
        });

        const ok = await stage.begin([drawStroke()]);
        assert.equal(ok, false);
        assert.equal(stage.active, false);
        assert.equal(stage.unavailable, true, 'sticky：本会话不再尝试');
        assert.equal(inactive.length, 1, 'onInactive 回调一次（调用方回退 overlay）');
        assert.equal(badContainer.childCount, 0, '失败后画布移出容器（无半初始化表面）');

        // sticky：后续 begin 不再创建资源
        const devicesBefore = logCount(bad.log, 'destroyDevice');
        await stage.begin([drawStroke()]);
        assert.equal(badCreated.length, 1, '不得重复创建画布');
        assert.equal(logCount(bad.log, 'destroyDevice'), devicesBefore);
    });

    test('运行期失败（设备丢失）导致增量提交失败：sticky 回退 + onInactive', async () => {
        const inactive = [];
        const stage = create_preview_stage({
            container,
            getConfig: () => globalThis.window.DRAW_CONFIG,
            getState: () => globalThis.window.state,
            getStrokes: () => [],
            hooks: { onInactive: (reason) => inactive.push(reason) },
        });
        assert.equal(await stage.begin([drawStroke()]), true);

        // 模拟设备丢失：writeBuffer 抛错（uniform/顶点每次提交必经）→ renderer.render_strokes 抛 →
        // 批注层回退 canvas2d（webgpu 画布取不到 2d 上下文 → false）→ 提交失败
        fake.device.queue.writeBuffer = () => { throw new Error('设备丢失'); };
        const ok = await stage.submit_segments([seg(0, 0, 10, 0)]);
        assert.equal(ok, false);
        assert.equal(stage.unavailable, true);
        assert.equal(inactive.length, 1);
        assert.equal(inactive[0], 'render_strokes 返回失败');
        // 之后不再尝试
        const submits = logCount(fake.log, 'submit');
        assert.equal(await stage.submit_segments([seg(0, 0, 10, 0)]), false);
        assert.equal(logCount(fake.log, 'submit'), submits);
    });

    test('容器缺失：begin 失败且回退（不抛到调用方）', async () => {
        const stage = create_preview_stage({
            container: null,
            getConfig: () => globalThis.window.DRAW_CONFIG,
            getState: () => globalThis.window.state,
            getStrokes: () => [],
            hooks: { onInactive: () => {} },
        });
        assert.equal(await stage.begin([drawStroke()]), false);
        assert.equal(stage.unavailable, true);
    });

    test('stats 记账：begins/submits/strokes/segments 与 surface 视图', async () => {
        const stage = makeStage();
        await stage.begin([drawStroke()]);
        await stage.submit_segments([seg(0, 0, 10, 0), seg(10, 0, 20, 0)]);
        const s = stage.stats;
        assert.equal(s.begins, 1);
        assert.equal(s.submits, 1);
        assert.equal(s.strokes, 1);
        assert.equal(s.segments, 2);
        assert.deepEqual(s.surface, { w: 200, h: 100, dpr: 2 });
    });
});

// ==================== B. batch-draw sink 接管 / 回退 ====================

describe('batch-draw — sink 接管与回退', () => {
    let m;
    let ctx;
    let calls;
    let raf;

    beforeEach(() => {
        m = globalThis.window.batchDrawManager;
        m.set_preview_sink(null);
        m.drawTimes.length = 0;
        m.commandCounts.length = 0;
        m.currentFps = 60;
        m.drawInterval = 1000 / 60;
        m.lastAdjustTime = -1e9;
        m._totalSegments = 0;
        const rec = createRecordingCtx();
        ctx = rec.ctx;
        calls = rec.calls;
        m._overlayCanvas = { width: 800, height: 600, style: { visibility: '' } };
        m._overlayCtx = ctx;
        m._overlayDpr = 1;
        m._overlayTransformScale = 0;
        m._overlayTransformX = 0;
        m._overlayTransformY = 0;
        raf = installRafQueue();
        globalThis.window.state = { scale: 1, canvasX: 0, canvasY: 0 };
    });

    /** 创建命令并驱动一次 flush（强制走 RAF 队列，保证批量确定） */
    function draw(list) {
        m.lastDrawTime = performance.now();
        for (const c of list) {
            m.batch_draw_create_command(c.type, c.fromX, c.fromY, c.toX, c.toY, c.color, c.lineWidth);
        }
        raf.flush();
    }

    function makeSink() {
        return {
            submits: [],
            ends: [],
            submit_segments(items) { this.submits.push(items); return Promise.resolve(true); },
            end(tail) { this.ends.push(tail); return Promise.resolve(true); },
        };
    }

    test('无 sink：flush 照常画 overlay（既有行为不变量）', () => {
        m.batch_draw_init_start();
        draw([seg(0, 0, 10, 0)]);
        assert.ok(calls.some((c) => c.name === 'stroke'), 'overlay 应绘制');
        assert.equal(m._overlayCanvas.style.visibility, '', '无 sink 时 overlay 显示');
    });

    test('有 sink：flush 不碰 overlay ctx、不碰瓦片，增量段提交给 sink', () => {
        const eraserCalls = [];
        // 瓦片替身用独立 recording ctx——本断言只针对 overlay ctx
        const tileCtx = createRecordingCtx().ctx;
        globalThis.window.__eraser = { renderEraseSegment: (...a) => eraserCalls.push(a) };
        globalThis.window.tileRenderer = {
            get_visible_keys: () => new Set(['t']),
            tileInfos: [{ key: 't', ctx: tileCtx, dpr: 1, rect: { x: 0, y: 0, width: 100, height: 100 } }],
            infos_for_segment: () => [{ key: 't', ctx: tileCtx, dpr: 1, rect: { x: 0, y: 0, width: 100, height: 100 } }],
        };
        const sink = makeSink();
        m.set_preview_sink(sink);
        m.batch_draw_init_start();
        draw([seg(0, 0, 10, 0, { lineWidth: 6 })]);

        assert.equal(calls.length, 0, 'sink 接管：overlay 一律不触碰（无 sync/无 stroke）');
        assert.equal(eraserCalls.length, 0, 'sink 接管：擦除不写瓦片');
        assert.equal(sink.submits.length, 1);
        assert.equal(sink.submits[0].length, 1, '首批无前导节点');
        assert.equal(sink.submits[0][0].lineWidth, 6, '提交含笔效计算后的宽度');
        assert.equal(sink.submits[0][0].type, 'draw');
        assert.equal(sink.submits[0][0].color, '#ff0000');
    });

    test('增量语义：第二批 = 前导节点 + 新段（ribbon 跨批连续，不重绘全量）', () => {
        const sink = makeSink();
        m.set_preview_sink(sink);
        m.batch_draw_init_start();
        draw([seg(0, 0, 10, 0)]);
        draw([seg(10, 0, 20, 0)]);
        assert.equal(sink.submits.length, 2);
        const second = sink.submits[1];
        assert.equal(second.length, 2, '前导节点（上一批末段）+ 本批新段');
        assert.deepEqual([second[0].fromX, second[0].toX], [0, 10]);
        assert.deepEqual([second[1].fromX, second[1].toX], [10, 20]);
        assert.equal(second[1].lineWidth, 6);
    });

    test('擦除段的 sink 提交：type=erase、宽度来自命令；瓦片 eraser 零调用', () => {
        const eraserCalls = [];
        const tileCtx = createRecordingCtx().ctx;
        globalThis.window.__eraser = { renderEraseSegment: (...a) => eraserCalls.push(a) };
        globalThis.window.tileRenderer = {
            get_visible_keys: () => new Set(['t']),
            tileInfos: [{ key: 't', ctx: tileCtx, dpr: 1, rect: { x: 0, y: 0, width: 100, height: 100 } }],
            infos_for_segment: () => [{ key: 't', ctx: tileCtx, dpr: 1, rect: { x: 0, y: 0, width: 100, height: 100 } }],
        };
        const sink = makeSink();
        m.set_preview_sink(sink);
        m.batch_draw_init_start();
        draw([seg(0, 0, 10, 0, { type: 'erase', color: '#000000', lineWidth: 20 })]);
        assert.equal(eraserCalls.length, 0);
        assert.equal(sink.submits[0][0].type, 'erase');
        assert.equal(sink.submits[0][0].lineWidth, 20);
    });

    test('init_start：有 sink 隐藏 overlay、无 sink 显示 overlay', () => {
        const sink = makeSink();
        m._overlayCanvas.style.visibility = '';
        m.set_preview_sink(sink);
        m.batch_draw_init_start();
        assert.equal(m._overlayCanvas.style.visibility, 'hidden', '接管期 overlay 隐藏（防与预览表面叠显同一笔）');
        m.set_preview_sink(null);
        m.batch_draw_init_start();
        assert.equal(m._previewSink, null);
        assert.equal(m._overlayCanvas.style.visibility, '');
    });

    test('handle_end（sink 分支）：末段收尾 3 段提交 + 卸载 + overlay 恢复 + 不清 overlay', async () => {
        const sink = makeSink();
        m.set_preview_sink(sink);
        m.batch_draw_init_start();
        draw([seg(0, 0, 10, 0), seg(10, 0, 20, 0)]);

        const ret = m.batch_draw_handle_end();
        assert.ok(ret && typeof ret.then === 'function', 'sink 分支返回可等待的收尾 Promise');
        await ret;

        assert.equal(sink.ends.length, 1);
        const tail = sink.ends[0];
        assert.equal(tail.length, 3, '末段收尾 = [mid,mid]→[mid,to]→[to,to]');
        assert.equal(tail[0].fromX, tail[0].toX);
        assert.equal(tail[0].fromX, m._lastMidX, '起于 lastMid');
        assert.equal(tail[2].fromX, m._lastToX, '终于 lastTo');
        assert.equal(tail[2].toX, m._lastToX);
        assert.equal(m._previewSink, null, 'sink 已卸载（本笔完结）');
        assert.equal(m._overlayCanvas.style.visibility, '', 'overlay 恢复可见');
        assert.ok(!calls.some((c) => c.name === 'clearRect'), 'sink 路径不得清 overlay（本就没画过）');
        assert.ok(!calls.some((c) => c.name === 'stroke'), 'sink 路径不画 overlay 尾笔');
    });

    test('handle_end（sink 分支）：limited 模式末段宽度与 _calc_tail_width 一致', async () => {
        const sink = makeSink();
        globalThis.window.get_pen_effect_mode = () => 'limited';
        m.set_preview_sink(sink);
        m.batch_draw_init_start();
        draw([seg(0, 0, 10, 0), seg(10, 0, 20, 0)]);
        draw([seg(20, 0, 30, 0)]);
        await m.batch_draw_handle_end();
        const tail = sink.ends[0];
        assert.ok(m._segmentTimes.length >= 2, 'limited 模式应记录段时间');
        assert.equal(tail[2].lineWidth, m._limitedTailWidth, '末段宽度 = _calc_tail_width（与 overlay 尾笔同一真值）');
        assert.ok(tail[2].lineWidth > 0);
    });

    test('卸载后 flush 回到 overlay 绘制（回退路径逐字一致）', () => {
        const sink = makeSink();
        m.set_preview_sink(sink);
        m.batch_draw_init_start();
        m.set_preview_sink(null);   // 模拟运行期失败卸载
        draw([seg(0, 0, 10, 0)]);
        assert.ok(calls.some((c) => c.name === 'stroke'), '卸载后 overlay 恢复绘制');
        assert.equal(sink.submits.length, 0);
    });

    test('原样回放：batch_draw_submit_raw_commands 不做笔效宽度重算且画上 overlay', () => {
        globalThis.window.get_pen_effect_mode = () => 'full';   // full 模式本会重算 + 起笔渐变
        m.set_preview_sink(null);
        m.batch_draw_init_start();
        const n = m.batch_draw_submit_raw_commands([
            seg(0, 0, 10, 0, { lineWidth: 6 }),
            seg(10, 0, 20, 0, { lineWidth: 6 }),
        ]);
        assert.equal(n, 2);
        m.batch_draw_handle_flush();
        const strokes = calls.filter((c) => c.name === 'stroke');
        assert.ok(strokes.length > 0, '回放段画到 overlay');
        assert.ok(strokes.some((s) => Math.abs(s.state.lineWidth - 6) < 1e-9),
            'rawWidth 段不得被笔效重算（起笔渐变会把 6 改小）');
    });

    test('原样回放入队计数与 pendingCount 一致（可被后续 flush 消费）', () => {
        m.set_preview_sink(null);
        m.batch_draw_init_start();
        m.batch_draw_submit_raw_commands([seg(0, 0, 10, 0), seg(10, 0, 20, 0), seg(20, 0, 30, 0)]);
        assert.equal(m.pendingCount, 3);
        m.batch_draw_handle_flush();
        assert.equal(m.pendingCount, 0);
        // 普通命令池复用后 rawWidth 复位（不得泄漏到后续正常命令）
        draw([seg(30, 0, 40, 0)]);
        assert.ok(calls.some((c) => c.name === 'stroke'));
    });

    test('清空：batch_draw_delete_all 后 sink 卸载、overlay 清空', () => {
        const sink = makeSink();
        m.set_preview_sink(sink);
        m.batch_draw_init_start();
        m.batch_draw_delete_all();
        assert.equal(m._previewSink, null);
        assert.ok(calls.some((c) => c.name === 'clearRect'), 'delete_all 清 overlay（既有行为）');
    });
});

// ==================== C. 源码契约 ====================

describe('源码契约 — main.js 接线与双绘防线', () => {
    const mainSrc = read('src/main.js');
    const bdSrc = read('src/modules/canvas/batch-draw.js');
    const layerSrc = read('src/modules/canvas/wgpu/wgpu-annotation-layer.js');

    test('main.js：两处笔画起点安装预览接管（draw 主路径 + 手掌擦除）', () => {
        const count = (mainSrc.match(/main_install_preview_sink\(\);/g) || []).length;
        assert.equal(count, 2, 'main_start_stroke 与手掌擦除 onSessionStart 各一处');
        assert.ok(/batchDrawManager\.eraserShape = state\.currentStroke\.eraserShape;[\s\S]{0,200}main_install_preview_sink/.test(mainSrc),
            '安装必须先于 batch_draw_init_start（init_start 据此隐藏 overlay）');
    });

    test('main.js：预览 stage 工厂动态 import（Canvas2D 路径零 wgpu 模块加载，与调度器同策略）', () => {
        assert.ok(/import\('\.\/modules\/canvas\/wgpu\/wgpu-annotation-layer\.js'\)/.test(mainSrc),
            '工厂必须动态 import');
        assert.ok(!/^import[\s\S]*?from\s*'\.\/modules\/canvas\/wgpu\/wgpu-annotation-layer\.js'/m.test(mainSrc),
            '不得静态引入 wgpu 批注层（否则 Canvas2D 路径也加载 wgpu 代码）');
    });

    test('main.js：预览失败回退 Canvas2D overlay 并原样回放已提交段', () => {
        assert.ok(/bdm\.set_preview_sink\(null\);/.test(mainSrc));
        assert.ok(/bdm\.show_overlay\(\);/.test(mainSrc));
        assert.ok(/bdm\.batch_draw_submit_raw_commands\(recorded\)/.test(mainSrc), '回放已提交段');
    });

    test('main.js：接管判定尊重调度器状态机（回退后不再接管、未决策乐观接管）', () => {
        assert.ok(/function main_wgpu_preview_takes_over\(\)/.test(mainSrc));
        assert.ok(/backend\.initialized[\s\S]{0,120}active_backend === 'webgpu'/.test(mainSrc));
        // 860dedd：preferred_backend 是只读 getter（属性访问），不得再当函数调用
        assert.ok(/backend\.preferred_backend === 'webgpu'/.test(mainSrc));
        assert.ok(!/backend\.preferred_backend\(\)/.test(mainSrc), '不得把 getter 当函数调用');
    });

    test('batch-draw：sink 活动时 overlay/瓦片绘制分支全部旁路', () => {
        assert.ok(/if \(!sink\) this\._sync_overlay_transform\(\);/.test(bdSrc));
        assert.ok(/\} else if \(!sink && this\._overlayCtx\) \{/.test(bdSrc), 'draw 分支旁路');
        assert.ok(/\(!sink\) \? \(this\._tileRenderer \|\| window\.tileRenderer\) : null/.test(bdSrc), 'erase 分支旁路');
        assert.ok(/if \(!sink && !this\.ellipseMode && this\._overlayCtx && !batchFirst\)/.test(bdSrc), '末批 stroke 旁路');
        assert.ok(/if \(!sink && this\.ellipseMode && this\._overlayCtx && ellipseGroups\)/.test(bdSrc), '椭圆轮廓旁路');
        assert.ok(/if \(this\._overlayCtx && !sink\) \{/.test(bdSrc), '上下文状态设置旁路');
    });

    test('batch-draw：sink 分支在 handle_end 销毁预览表面（提交后不双绘）', () => {
        assert.ok(/sink\.end\(tail\)/.test(bdSrc));
        assert.ok(/const sink = this\._previewSink;\s*\n\s*if \(sink\) \{/.test(bdSrc), 'end 优先走 sink 分支并提前 return');
        assert.ok(/this\.set_preview_sink\(null\);\s*\n\s*this\.show_overlay\(\);/.test(bdSrc), '卸载并恢复 overlay');
    });

    test('批注层：预览 stage 自建画布且核心按笔画重建（与主表面物理隔离）', () => {
        assert.ok(/const el = document\.createElement\('canvas'\);/.test(layerSrc));
        assert.ok(/reset_layer\(\);/.test(layerSrc));
        assert.ok(/layer\.destroy\(\);/.test(bdSrc) === false, 'batch-draw 不得触达批注层');
        assert.ok(/export function create_preview_stage/.test(layerSrc));
        assert.ok(/layer\.render_document\(list, opts\)/.test(layerSrc), '历史经文档级渲染一次铺底（顺序语义由驻留管线保持）');
    });
});