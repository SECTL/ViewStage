/**
 * canvas/overlay/live-preview-wgpu.test.js — 实时预览 overlay 迁移 WGPU（全量迁移序列·overlay 项）
 *
 * 覆盖：
 *  A. 预览 stage（wgpu-annotation-layer.create_preview_stage）：
 *     - 可用性探测（开关 / navigator.gpu，零副作用）；
 *     - begin 懒化：只记录状态，零 GPU 工作，画布保持隐藏；
 *     - 首批提交才建表面：首帧即呈现子矩形（不再整屏 present）；
 *     - draw 跳过历史铺底、按增量脏区追加（首帧 clear，后续 load 保留既有像素）；
 *       erase 按包络盒铺历史（scissor=子矩形）并在包络盒增长时整表重建；
 *     - submit_segments：draw 每批只画本批增量段、items 累积完整段表；
 *       erase 仍按整笔重建；串行化、历史不被重绘（双绘防线）、
 *       预览不写历史、视图整笔固定；
 *     - end：整笔几何已含终点收尾（不追加合成尾段）+ 预览表面复位；
 *       提交后主表面全量渲染不重不漏；
 *     - 运行期失败 → sticky 不可用 + onInactive 回调（调用方回退 Canvas2D overlay）；
 *     - destroy 幂等。
 *  B. batch-draw sink 接管/回退：
 *     - 无 sink 时 overlay 行为逐字不变（既有测试守住，此处补关键不变量）；
 *     - 有 sink 时不碰 overlay/瓦片、每段只提交一次（不补前导节点）；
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

describe('预览 stage — begin 懒化（只记录状态）与首批提交建立表面', () => {
    test('begin：不建画布、不触达 GPU；只记录历史/视图并置会话进行中', async () => {
        const stage = makeStage();
        const ok = await stage.begin([drawStroke()]);
        assert.equal(ok, true);
        assert.equal(stage.active, true, '会话进行中（表面尚未建立）');
        assert.equal(stage.canvas, null, 'begin 不得创建画布');
        assert.equal(container.childCount, 0);
        assert.equal(fake.log.length, 0, '零 GPU 日志：无 configure / pass / submit / writeBuffer');
        assert.equal(stage.view.dpr, 2, '视图在 begin 解析并冻结');
        assert.equal(stage.last_submit, null);
    });

    test('begin 后无任何提交：end 空末段整笔零 GPU 工作、画布仍隐藏', async () => {
        const stage = makeStage();
        await stage.begin([drawStroke()]);
        assert.equal(await stage.end(), true);
        assert.equal(stage.active, false);
        assert.equal(fake.log.length, 0, '整笔未触达 GPU（懒化：不需要表面就绝不建立）');
        assert.equal(container.childCount, 0);
    });

    test('首批提交建立表面：画布入容器、CSS=包络盒子矩形、设备像素=CSS×DPR、z-index、可见', async () => {
        const stage = makeStage();
        await stage.begin([drawStroke()]);
        assert.equal(await stage.submit_segments([seg(0, 0, 10, 0)]), true);
        assert.equal(container.childCount, 1, '预览画布在首批提交时才入容器');
        const c = stage.canvas;
        assert.equal(c.tag, 'canvas');
        assert.equal(c.className, 'wgpu-preview-canvas');
        assert.equal(c.style.zIndex, '4', 'z-index 4：与 draw-overlay 同级、压过 GPU 批注画布（3）');
        assert.equal(c.style.pointerEvents, 'none');
        assert.equal(c.style.visibility, '', '首次呈现后可见');
        assert.ok(parseFloat(c.style.width) > 0 && parseFloat(c.style.width) < 200, 'CSS 盒 = 子矩形');
        assert.ok(parseFloat(c.style.height) > 0 && parseFloat(c.style.height) < 100);
        assert.equal(c.width, Math.round(parseFloat(c.style.width) * 2), '设备像素 = CSS × dpr');
        assert.equal(c.height, Math.round(parseFloat(c.style.height) * 2));
        assert.equal(stage.view.dpr, 2);
    });

    test('首次呈现即子矩形：第一次 submit 时交换链已是包络盒尺寸（不是整屏）', async () => {
        const stage = makeStage();
        await stage.begin([drawStroke()]);
        const submitted = [];
        const orig = fake.device.queue.submit;
        fake.device.queue.submit = function (cmds) {
            submitted.push({ w: stage.canvas.width, h: stage.canvas.height });
            return orig.call(this, cmds);
        };
        await stage.submit_segments([seg(0, 0, 10, 0)]);
        assert.equal(submitted.length, 1);
        assert.ok(submitted[0].w < 200 * 2 && submitted[0].h < 100 * 2,
            '第一次提交前已应用呈现子矩形（旧路径 begin 会先整屏 present）');
        assert.equal(submitted[0].w, Math.round(parseFloat(stage.canvas.style.width) * 2));
        assert.equal(submitted[0].h, Math.round(parseFloat(stage.canvas.style.height) * 2));
    });

    test('end 传入 tail 不再追加提交：整笔累积几何已含终点收尾（与最终提交一致）', async () => {
        const stage = makeStage();
        await stage.begin([drawStroke()]);
        const submits = logCount(fake.log, 'submit');
        assert.equal(await stage.end([seg(0, 0, 10, 0)]), true);
        assert.equal(logCount(fake.log, 'submit'), submits, 'end 不追加合成尾段；无增量段时零 GPU 工作');
        assert.equal(stage.active, false);
        assert.equal(container.childCount, 0, '整笔未提交过增量 → 不建表面');
    });

    test('跨笔复位：第二笔首批的累积 pass 首帧 clear（不残留上一笔预览）', async () => {
        const stage = makeStage();
        await stage.begin([drawStroke()]);
        await stage.submit_segments([seg(0, 0, 10, 0)]);
        await stage.end([]);
        await stage.begin([drawStroke()]);
        await stage.submit_segments([seg(20, 10, 30, 10)]);
        const passes = fake.log.filter((e) => e[0] === 'beginRenderPass');
        const accumulate = passes.filter((_, i) => i % 2 === 0).map((e) => e[1]);
        assert.deepEqual(accumulate, ['clear', 'clear'],
            '第二笔首帧必须 clear（否则上一笔预览残留 → 双绘/残影）');
    });
});

describe('预览 stage — draw 跳过历史铺底 / erase 按包络盒铺底', () => {
    test('draw 首段不铺历史：历史（含 erase）不进离屏，只有本段一次 draw', async () => {
        const stage = makeStage();
        await stage.begin([drawStroke(), eraseStroke()]);
        await stage.submit_segments([seg(0, 0, 10, 0)]);
        const pipelines = fake.log.filter((e) => e[0] === 'setPipeline').map((e) => e[1]);
        assert.deepEqual(pipelines, ['wgpu-annotation-draw', 'wgpu-annotation-composite'],
            '历史若铺底会先出现 draw/erase 区间管线（source-over 可结合：只画自己即等价）');
        assert.equal(logCount(fake.log, 'drawIndexed'), 1, '只有本段几何');
        const passes = fake.log.filter((e) => e[0] === 'beginRenderPass');
        assert.equal(passes.length, 2, '本段累积 + 呈现');
        assert.equal(passes[0][1], 'clear', '首帧 clear（不残留上一笔）');
    });

    test('erase 首段：先按包络盒铺历史（scissor ⊇ 呈现子矩形），再提交擦除段', async () => {
        const stage = makeStage();
        await stage.begin([drawStroke()]);
        await stage.submit_segments([seg(0, 0, 10, 0, { type: 'erase', color: '#000000', lineWidth: 24 })]);
        const pipelines = fake.log.filter((e) => e[0] === 'setPipeline').map((e) => e[1]);
        assert.deepEqual(pipelines, [
            'wgpu-annotation-draw', 'wgpu-annotation-composite',   // 历史铺底 + 呈现
            'wgpu-annotation-erase', 'wgpu-annotation-composite',  // 本段擦除 + 呈现
        ]);
        const scissor = fake.log.find((e) => e[0] === 'setScissorRect');
        assert.ok(scissor, '历史铺底必须带 scissor（只铺进历史矩形）');
        const c = stage.canvas;
        const [, sx, sy, sw, sh] = scissor;
        assert.ok(sx === 0 && sy === 0 && sw >= c.width && sh >= c.height,
            '历史矩形覆盖呈现子矩形（摊销余量），盒外永远不呈现');
        assert.ok(sw <= 200 * 2 && sh <= 100 * 2, '夹取到离屏表面范围');
    });

    test('draw 包络盒增长：首帧 clear + 后续 load 增量脏区（保留既有像素）', async () => {
        const stage = makeStage();
        await stage.begin([drawStroke()]);
        await stage.submit_segments([seg(0, 0, 10, 0)]);
        const passesBefore = logCount(fake.log, 'beginRenderPass');
        const drawsBefore = logCount(fake.log, 'drawIndexed');
        assert.equal(await stage.submit_segments([seg(10, 0, 150, 0)]), true);
        const passes = fake.log.filter((e) => e[0] === 'beginRenderPass');
        assert.equal(passes.length, passesBefore + 2, '增量帧：累积（load 脏区）+ 呈现');
        assert.deepEqual(passes.slice(-2).map((e) => e[1]), ['load', 'clear']);
        assert.equal(logCount(fake.log, 'drawIndexed'), drawsBefore + 1,
            '只画新增段（历史与前段不重绘）');
        const stroke = stage.last_submit.stroke;
        assert.equal(stroke.points.length, 1, 'last_submit.stroke 为本批增量段');
        assert.deepEqual(stroke.points[0], { fromX: 10, fromY: 0, toX: 150, toY: 0 });
        assert.equal(stage.last_submit.items.length, 2, 'items 累积全部段（含前批）');
        assert.equal(stroke.noTail, undefined, '不禁止几何层 tail：与提交后最终笔画同一几何');
    });

    test('多批 6 段增量脏区追加：每批只画本批段、items 累积完整且无重复', async () => {
        const stage = makeStage();
        await stage.begin([drawStroke()]);
        const batches = [
            [seg(0, 0, 10, 0), seg(10, 0, 20, 5)],
            [seg(20, 5, 30, 8), seg(30, 8, 40, 6)],
            [seg(40, 6, 50, 2), seg(50, 2, 60, 0)],
        ];
        for (const batch of batches) {
            const drawsBefore = logCount(fake.log, 'drawIndexed');
            assert.equal(await stage.submit_segments(batch), true);
            assert.equal(logCount(fake.log, 'drawIndexed'), drawsBefore + 1,
                '每次提交只画本批增量段（不叠前导段）');
        }
        assert.equal(stage.last_submit.strokes.length, 1, '连续同色 draw 合并为单条 stroke');
        assert.equal(stage.last_submit.stroke.points.length, 2, '末批增量含 2 段');
        assert.equal(stage.last_submit.items.length, 6, '段表累积 6 段、无重复前导节点');
        const expected = [
            [0, 0, 10, 0], [10, 0, 20, 5], [20, 5, 30, 8],
            [30, 8, 40, 6], [40, 6, 50, 2], [50, 2, 60, 0],
        ];
        for (let i = 0; i < expected.length; i++) {
            assert.deepEqual(
                [stage.last_submit.items[i].fromX, stage.last_submit.items[i].fromY,
                 stage.last_submit.items[i].toX, stage.last_submit.items[i].toY],
                expected[i], `第 ${i} 段顺序与坐标保持原样`);
        }
        assert.equal(stage.last_submit.stroke.noTail, undefined, '与最终提交同走几何 tail 路径');
    });

    // 增长/重放语义需要「历史矩形（512px 摊销余量）装不下新包络盒」的画布，
    // 200×100 的小画布一次铺底就夹满整幅，无法观察增长。
    const largeStage = () => {
        baseConfig({ canvasW: 1200, canvasH: 800 });
        return makeStage();
    };

    test('erase 包络盒增长：一次整表复位 → 重建历史 + 完整擦除笔画（新 scissor 更大）', async () => {
        const stage = largeStage();
        await stage.begin([drawStroke()]);
        await stage.submit_segments([seg(0, 0, 10, 0, { type: 'erase', lineWidth: 24 })]);
        const scissorsBefore = fake.log.filter((e) => e[0] === 'setScissorRect').length;
        const drawsBefore = logCount(fake.log, 'drawIndexed');
        assert.equal(await stage.submit_segments([seg(10, 0, 900, 0, { type: 'erase', lineWidth: 24 })]), true);
        const scissors = fake.log.filter((e) => e[0] === 'setScissorRect');
        assert.equal(scissors.length, scissorsBefore + 2, '重放 pass + 整笔累积重建各一次 scissor');
        assert.ok(scissors[scissors.length - 2][3] > scissors[0][3], '新历史矩形比旧盒宽');
        // 重放帧：历史 + 已渲染预览笔画（均按当前文档全量重绘）；随后本段整体重绘：历史 + 新完整笔画
        assert.equal(logCount(fake.log, 'drawIndexed'), drawsBefore + 4);
        const pipelines = fake.log.filter((e) => e[0] === 'setPipeline').map((e) => e[1]);
        assert.deepEqual(pipelines.slice(-6), [
            'wgpu-annotation-draw', 'wgpu-annotation-erase', 'wgpu-annotation-composite',
            'wgpu-annotation-draw', 'wgpu-annotation-erase', 'wgpu-annotation-composite',
        ], '重放 = 历史 + 预览笔画同 pass；随后提交帧整体重建历史 + 完整预览笔画');
    });

    test('erase 重放走 forceFull：驻留几何不重新镶嵌/上传（只传本段）', async () => {
        const stage = largeStage();
        const writes = [];
        const q = fake.device.queue;
        const orig = q.writeBuffer.bind(q);
        q.writeBuffer = (buffer, offset, data) => {
            if (String(buffer.label || '').includes('resident')) {
                writes.push({ label: buffer.label, bytes: data ? data.byteLength : 0 });
            }
            return orig(buffer, offset, data);
        };
        const history = Array.from({ length: 30 }, (_, k) => ({
            type: 'draw', color: '#3498db', lineWidth: 8,
            points: [{ fromX: k * 10, fromY: 100, toX: k * 10 + 8, toY: 120 }],
        }));
        await stage.begin(history);
        await stage.submit_segments([seg(0, 0, 10, 0, { type: 'erase', lineWidth: 24 })]);
        const historyBytes = writes.reduce((s, w) => s + w.bytes, 0);   // 历史铺底 + 首段
        assert.ok(historyBytes > 0);
        const replaysBefore = stage.stats.replays;
        writes.length = 0;
        await stage.submit_segments([seg(10, 0, 900, 0, { type: 'erase', lineWidth: 24 })]);  // 触发重放
        assert.equal(stage.stats.replays, replaysBefore + 1, '确实发生了一次重放');
        const replayBytes = writes.reduce((s, w) => s + w.bytes, 0);
        assert.ok(replayBytes > 0, '本段仍作为纯追加上传');
        assert.ok(replayBytes < historyBytes / 5,
            `重放不重传历史（重放轮 ${replayBytes}B « 历史铺底 ${historyBytes}B）`);
    });

    test('erase 增长落在历史矩形内：不再重放（只扩呈现矩形 + 本段绘制）', async () => {
        const stage = largeStage();
        await stage.begin([drawStroke()]);
        await stage.submit_segments([seg(0, 0, 10, 0, { type: 'erase', lineWidth: 24 })]);
        await stage.submit_segments([seg(10, 0, 900, 0, { type: 'erase', lineWidth: 24 })]);   // 超出历史矩形 → 重放
        const replays = stage.stats.replays;
        const scissors = fake.log.filter((e) => e[0] === 'setScissorRect').length;
        const draws = logCount(fake.log, 'drawIndexed');
        await stage.submit_segments([seg(900, 0, 950, 0, { type: 'erase', lineWidth: 24 })]);    // 落在摊销后的历史矩形内
        assert.equal(stage.stats.replays, replays, '零重放');
        assert.equal(fake.log.filter((e) => e[0] === 'setScissorRect').length, scissors + 1,
            '只有重绘文档的 scissor（无额外重放 pass）');
        assert.equal(logCount(fake.log, 'drawIndexed'), draws + 2,
            '整份文档重绘：历史 + 完整擦除笔画（几何驻留，仅重画）');
    });

    test('呈现盒增长有界（回归）：连续越界不再复利膨胀到整幅画布', async () => {
        const stage = largeStage();
        await stage.begin([drawStroke()]);
        // 在同一小块区域里来回画 40 段：旧实现每次越界两侧各扩 25%（1.5×/次），
        // 约 9 次就吃满 2400×1600 的物理表面；新实现盒收敛到「内容 + 固定余量」。
        let x = 200;
        for (let i = 0; i < 40; i++) {
            const nx = 200 + (i % 2 === 0 ? 40 : 0);
            await stage.submit_segments([seg(x, 200, nx, 220, { lineWidth: 8 })]);
            x = nx;
        }
        const c = stage.canvas;
        assert.ok(c.width > 0 && c.width < 1200 * 2, `呈现宽 ${c.width} 应远小于表面宽`);
        assert.ok(c.height > 0 && c.height < 800 * 2, `呈现高 ${c.height} 应远小于表面高`);
        assert.ok(parseFloat(c.style.width) < 1200 && parseFloat(c.style.height) < 800,
            'CSS 盒同样有界（≤ 内容 + 余量）');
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
        assert.equal(pipelines[0], 'wgpu-annotation-draw', '擦除前先铺历史（destination-out 需要历史像素）');
        assert.deepEqual(pipelines.slice(-2), ['wgpu-annotation-erase', 'wgpu-annotation-composite']);
    });

    test('连续提交串行化：首帧 clear + 后续 load 增量脏区，批边界不叠加不双绘', async () => {
        const stage = makeStage();
        await stage.begin([drawStroke()]);
        const p1 = stage.submit_segments([seg(0, 0, 10, 0)]);
        const p2 = stage.submit_segments([seg(10, 0, 20, 5)]);   // 不 await 第一次：乱序调用
        assert.equal(await p1, true);
        assert.equal(await p2, true);
        // 每帧两个 pass：偶数下标 = 离屏累积、奇数下标 = 合成（合成恒 clear 交换链）
        const passes = fake.log.filter((e) => e[0] === 'beginRenderPass');
        const accumulate = passes.filter((_, i) => i % 2 === 0).map((e) => e[1]);
        assert.deepEqual(accumulate, ['clear', 'load'], '首帧 clear 建表面、次帧 load 增量追加');
        assert.equal(logCount(fake.log, 'drawIndexed'), 2, '两次提交各画本批增量段（无历史/前导叠加）');
        assert.equal(stage.last_submit.stroke.points.length, 1, '第二次提交只含增量段');
        assert.equal(stage.last_submit.items.length, 2, '段表累积两批全部段');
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

    test('预览表面与主批注表面同几何：离屏表面 = 逻辑尺寸 × 同一 DPR（呈现只覆盖子矩形）', async () => {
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
        await stage.submit_segments([seg(0, 0, 10, 0)]);
        const previewCanvas = stage.canvas;

        assert.notEqual(previewCanvas, mainCanvas, '预览表面必须自建（与主批注表面物理隔离）');
        // 离屏表面（坐标空间）= 画布逻辑尺寸 × 同一 DPR：与主表面同基准
        assert.deepEqual(stage.stats.surface, { w: 200, h: 100, dpr: 4 });
        // 分块主表面：每个瓦片 backing = tileLogical * DPR（瓦片总覆盖仍为画布逻辑尺寸）
        assert.ok(mainCanvas.width > 0, '主表面 tile backing 已按 DPR 分配');
        assert.equal(previewCanvas.width, Math.round(parseFloat(previewCanvas.style.width) * 4),
            '预览交换链 = 子矩形 CSS × 同一 DPR');
        assert.equal(previewCanvas.height, Math.round(parseFloat(previewCanvas.style.height) * 4));
        assert.ok(parseFloat(previewCanvas.style.width) < 200, '呈现只覆盖笔画包络盒');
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
    test('end：整笔几何已含终点收尾，不追加末段提交；只复位预览表面（保留核心）', async () => {
        const stage = makeStage();
        await stage.begin([drawStroke()]);
        await stage.submit_segments([seg(0, 0, 10, 0)]);
        const submitsBefore = logCount(fake.log, 'submit');
        const devicesBefore = logCount(fake.log, 'destroyDevice');

        const tail = [seg(5, 0, 5, 0), seg(5, 0, 10, 0), seg(10, 0, 10, 0)];
        assert.equal(await stage.end(tail), true);

        assert.equal(logCount(fake.log, 'submit'), submitsBefore, '不再追加合成尾段（否则末端多叠一段且与最终不一致）');
        assert.equal(stage.last_submit.stroke.points.length, 1, '最近提交仍是完整预览笔画');
        assert.equal(stage.active, false, '预览表面随即复位');
        assert.equal(stage.canvas.style.visibility, 'hidden', '复位后隐藏（不残留预览像素）');
        assert.equal(logCount(fake.log, 'destroyDevice'), devicesBefore, '核心跨笔复用（不逐笔重建 device）');
    });

    test('end 后不得再提交；再次 begin 重新激活（画布跨笔复用）', async () => {
        const stage = makeStage();
        await stage.begin([]);
        await stage.submit_segments([seg(0, 0, 10, 0)]);
        await stage.end([]);
        assert.equal(await stage.submit_segments([seg(0, 0, 10, 0)]), false);

        const ok = await stage.begin([drawStroke()]);
        assert.equal(ok, true);
        assert.equal(stage.active, true);
        assert.equal(stage.canvas, created[0], 'begin 不重建画布（复用上一笔）');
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
        await stage.submit_segments([seg(0, 0, 10, 0)]);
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
        assert.ok((integration.stats.compositeCalls || 0) >= 1, '主表面至少一次合成（分块时每瓦片一次）');
        assert.notEqual(integration.canvas, stage.canvas, '两表面物理隔离');
        assert.equal(mainContainer.children[0].style.zIndex, '3');
        assert.equal(stage.canvas.style.zIndex, '4');
    });
});

describe('预览 stage — 运行期失败与 sticky 回退', () => {
    test('首批提交失败（requestDevice 拒绝）：sticky 回退 + onInactive + 画布清理', async () => {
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

        assert.equal(await stage.begin([drawStroke()]), true, 'begin 只记录状态，不触达设备');
        const ok = await stage.submit_segments([seg(0, 0, 10, 0)]);
        assert.equal(ok, false);
        assert.equal(stage.active, false);
        assert.equal(stage.unavailable, true, 'sticky：本会话不再尝试');
        assert.equal(inactive.length, 1, 'onInactive 回调一次（调用方回退 overlay）');
        assert.equal(badContainer.childCount, 0, '失败后画布移出容器（无半初始化表面）');

        // sticky：后续 begin/submit 不再创建资源
        const devicesBefore = logCount(bad.log, 'destroyDevice');
        assert.equal(await stage.begin([drawStroke()]), false);
        assert.equal(await stage.submit_segments([seg(0, 0, 10, 0)]), false);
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
        assert.equal(inactive[0], 'document 提交失败');
        // 之后不再尝试
        const submits = logCount(fake.log, 'submit');
        assert.equal(await stage.submit_segments([seg(0, 0, 10, 0)]), false);
        assert.equal(logCount(fake.log, 'submit'), submits);
    });

    test('容器缺失：begin 只记录成功，首批提交失败且回退（不抛到调用方）', async () => {
        const stage = create_preview_stage({
            container: null,
            getConfig: () => globalThis.window.DRAW_CONFIG,
            getState: () => globalThis.window.state,
            getStrokes: () => [],
            hooks: { onInactive: () => {} },
        });
        assert.equal(await stage.begin([drawStroke()]), true, 'begin 不建画布 → 不接触容器');
        assert.equal(await stage.submit_segments([seg(0, 0, 10, 0)]), false);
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

    test('有 sink + 未初始化瓦片（WGPU 模式）：init_start 不抛错、增量段仍进 GPU 预览', () => {
        // WebGPU 批注模式下 init.js 跳过 init_tiles：tileInfos 有条目但 ctx 为空。
        // 旧实现 _each_visible_tile 直接 ctx.save() → 首个 pointerdown 抛
        // TypeError、该笔丢失（用户观感即卡死）。
        globalThis.window.tileRenderer = {
            get_visible_keys: () => new Set(['0_0']),
            tileInfos: [{ key: '0_0', col: 0, row: 0, dpr: 1 }],   // 无 ctx
            infos_for_segment: () => [],
        };
        const sink = makeSink();
        m.set_preview_sink(sink);
        assert.doesNotThrow(() => m.batch_draw_init_start(), '未初始化瓦片不得抛错');
        draw([seg(0, 0, 10, 0)]);
        assert.equal(sink.submits.length, 1, '首个增量段仍提交给 GPU 预览');
    });

    test('增量语义：第二批只交新增段（不补前导节点，预览 stage 按整笔累积重建几何）', () => {
        const sink = makeSink();
        m.set_preview_sink(sink);
        m.batch_draw_init_start();
        draw([seg(0, 0, 10, 0)]);
        draw([seg(10, 0, 20, 0)]);
        assert.equal(sink.submits.length, 2);
        const second = sink.submits[1];
        assert.equal(second.length, 1, '只含本批新段（无前导重复）');
        assert.deepEqual([second[0].fromX, second[0].toX], [10, 20]);
        assert.equal(second[0].lineWidth, 6);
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
    const sinkSrc = read('src/modules/canvas/preview-sink.js');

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

    test('预览桥：失败回退 Canvas2D overlay 并原样回放已提交段', () => {
        assert.ok(/bdm\.set_preview_sink\(null\);/.test(sinkSrc));
        assert.ok(/bdm\.show_overlay\(\);/.test(sinkSrc));
        assert.ok(/bdm\.batch_draw_submit_raw_commands\(replay\)/.test(sinkSrc), '回放已提交段');
    });

    test('main.js：接管判定尊重调度器状态机（回退后不再接管、未决策乐观接管）', () => {
        assert.ok(/function main_wgpu_preview_takes_over\(\)/.test(mainSrc));
        assert.ok(/backend\.initialized[\s\S]{0,120}active_backend === 'webgpu'/.test(mainSrc));
        // 860dedd：preferred_backend 是只读 getter（属性访问），不得再当函数调用
        assert.ok(/backend\.preferred_backend === 'webgpu'/.test(mainSrc));
        assert.ok(!/backend\.preferred_backend\(\)/.test(mainSrc), '不得把 getter 当函数调用');
    });

    test('main.js：启动期首个源接管不得清空已画的首笔（摄像头异步就绪竞态）', () => {
        // 摄像头连接不阻塞启动（启动屏先隐藏）：用户在它就绪前可能已落笔。
        // 旧路径 main_update_source('cam') 走「保存旧源→加载新源」，新源分支
        // 直接 strokeHistory = []（并 delete draw canvas）→ 首笔非确定性丢失。
        const at = mainSrc.indexOf('async function main_update_source(');
        assert.ok(at >= 0, 'main_update_source 存在');
        const nextFn = mainSrc.indexOf('\nfunction ', at + 10);
        const body = mainSrc.slice(at, nextFn > at ? nextFn : at + 2000);
        assert.ok(/if \(!currentSourceId\)[\s\S]{0,200}currentSourceId = newSourceId;/.test(body),
            '首个源直接登记 id，保留现有笔画');
        assert.ok(body.indexOf('currentSourceId = newSourceId') < body.indexOf('main_load_source_data('),
            '接管发生在切换路径之前');
    });

    test('main.js：收笔（inputUp）结束本笔并清理 isDrawing/strokePointerId', () => {
        // 缺这一步时 isDrawing 永远为真：下一次 inputDown 被早退挡掉，
        // 用户观感即「画一笔后整个程序卡死」（与后端无关，canvas2d 同样复现）。
        const upAt = mainSrc.indexOf("input.on('inputUp'");
        assert.ok(upAt >= 0, 'inputUp 处理器存在');
        const nextHandlerAt = mainSrc.indexOf('// ------- 拖拽手势', upAt);
        const body = mainSrc.slice(upAt, nextHandlerAt > upAt ? nextHandlerAt : upAt + 2000);
        assert.ok(/state\.isDrawing = false/.test(body), '收笔必须结束本笔');
        assert.ok(/state\.strokePointerId = null/.test(body), '收笔必须清指针归属');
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

    test('批注层：预览 stage 懒建表面、自建画布、erase 历史带 scissor（与主表面物理隔离）', () => {
        assert.ok(/const el = document\.createElement\('canvas'\);/.test(layerSrc));
        // begin 体内不得有渲染/提交调用（懒化契约：只记录状态）
        const beginAt = layerSrc.indexOf('async function begin(');
        const submitAt = layerSrc.indexOf('async function submit_segments(');
        assert.ok(beginAt >= 0 && submitAt > beginAt, 'begin/submit_segments 顺序');
        const beginBody = layerSrc.slice(beginAt, submitAt);
        assert.ok(!/render_(document|strokes)/.test(beginBody), 'begin 只记录状态，不渲染');
        assert.ok(/reset_layer\(\);/.test(layerSrc));
        assert.ok(/render_document\(baseHistory, \{/.test(layerSrc), 'erase 按包络盒铺历史');
        assert.ok(/scissor: historyPx/.test(layerSrc), '铺底 scissor = 历史矩形（呈现盒 + 摊销余量）');
        assert.ok(/forceFull: true/.test(layerSrc), '增长重放用 forceFull（不重新镶嵌历史）');
        assert.ok(/_replay_erase\(historyPx\)/.test(layerSrc), '增长重放到摊销后的历史矩形');
        assert.ok(/layer\.destroy\(\);/.test(bdSrc) === false, 'batch-draw 不得触达批注层');
        assert.ok(/export function create_preview_stage/.test(layerSrc));
    });
});

// ==================== E. prewarm（进入对照时的预热） ====================

describe('预览 stage — prewarm（进入对照时预热，首笔零初始化）', () => {
    /** requestDevice 计数桩（断言首笔复用预热核心、不重付设备请求） */
    function countDeviceRequests() {
        let n = 0;
        const orig = fake.adapter.requestDevice.bind(fake.adapter);
        fake.adapter.requestDevice = async (desc) => { n += 1; return orig(desc); };
        return () => n;
    }

    test('webgpu：预热成功 → 画布已建但隐藏、设备+管线完成、零提交', async () => {
        const devices = countDeviceRequests();
        const stage = makeStage();
        assert.equal(await stage.prewarm(), true);
        assert.equal(created.length, 1, '画布应入容器');
        assert.equal(stage.canvas.style.visibility, 'hidden', '预热期间画布保持隐藏');
        assert.equal(stage.active, false, '预热不开始笔画会话');
        assert.ok(devices() >= 1, '设备初始化应在预热期完成');
        assert.ok(logCount(fake.log, 'createRenderPipeline') >= 1, '管线应在预热期编译');
        // 预热含一次 1x1 隐藏空文档渲染以走通真实管线路径，画布保持 hidden 且随后 reset
        assert.equal(logCount(fake.log, 'submit'), 1, '预热只做一次隐藏空渲染，不呈现可见像素');
    });

    test('首笔复用预热核心：begin/submit 成功且不重付 requestDevice', async () => {
        const devices = countDeviceRequests();
        const stage = makeStage();
        assert.equal(await stage.prewarm(), true);
        const afterPrewarm = devices();

        assert.equal(await stage.begin([]), true);
        assert.equal(await stage.submit_segments([seg(0, 0, 30, 20)]), true);
        assert.equal(await stage.end([]), true);

        assert.equal(devices(), afterPrewarm, '预热后首笔不得重付设备请求');
        assert.equal(stage.unavailable, false);
        assert.ok(logCount(fake.log, 'submit') >= 1, '首笔应真实提交');
    });

    test('非 webgpu：prewarm 返回 false 且零副作用', async () => {
        baseConfig({ annotationBackend: 'canvas2d' });
        const stage = makeStage();
        assert.equal(await stage.prewarm(), false);
        assert.equal(created.length, 0, '不得创建任何 DOM');
        assert.equal(fake.log.length, 0, '不得触碰 GPU');
    });

    test('failDevice：预热失败静默——false、不 sticky、不触发 onInactive', async () => {
        const inactiveReasons = [];
        fake = createFakeGpu({ failDevice: true });
        installNavigator({ gpu: fake.gpu });
        const stage = makeStage({ hooks: { onInactive: (r) => inactiveReasons.push(r) } });
        assert.equal(await stage.prewarm(), false);
        assert.equal(stage.unavailable, false, '瞬时失败不 sticky（首笔走既有惰性路径）');
        assert.equal(inactiveReasons.length, 0, '预热失败不得触发 onInactive 回退钩子');
    });

    test('destroyed 后 prewarm 恒 false（零副作用）', async () => {
        const stage = makeStage();
        stage.destroy();
        assert.equal(await stage.prewarm(), false);
        assert.equal(created.length, 0);
        assert.equal(fake.log.length, 0);
    });
});