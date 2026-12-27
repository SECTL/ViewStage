/**
 * canvas/wgpu — O1「尾部包含」后缀重建：输出逐字节一致对拍
 *
 * 锁定 O1 改动的核心契约（perf 规格 §1.4）：同一历史下，「两笔生命周期（第 2 笔
 * 首提交走 O1 分支）」与「fresh 渲染器一次性 render_document(同表)」的 fake 提交
 * 形状一致——drawIndexed（indexStart/indexCount 序列）+ setPipeline 序列 + loadOp
 * 逐项 deepEqual。O1 分支与整表重建的终态快照/绘制命令序列/GPU 缓冲终态一致，
 * 唯一可观测差异 = writeBuffer 调用次数/字节数（上传量差异，非输出差异）——
 * 故本文件**不断言上传字节**（规格 §1.4 第 5 条）。
 *
 * 两层对拍：
 *  A. 渲染器级（外科手术式）：render_document([a,b1,b2,b3])（预览段入快照）→
 *     render_document([a,B])（O1 分支）vs fresh render_document([a,B])。
 *  B. stage 级（端到端，生产稳态复现）：create_preview_stage 两笔完整生命周期——
 *     第 1 笔 begin + N×submit_segments + end（预览段逐条入快照），第 2 笔
 *     begin(hist+[B]) + 首提交（LCP 停在历史之后、lcp === next.length-1 命中
 *     O1）——其铺史帧形状 vs fresh 一次性全量渲染。
 *
 * 注：stage 级对拍不含 scissor/交换链维度——呈现窗口是 stage 侧调用方契约
 * （历史只铺进摊销矩形），与 O1 分支无关；对拍维度按规格限定为提交形状。
 */
import { test, describe } from 'node:test';
import assert from 'node:assert/strict';
import { installBrowserEnv, installNavigator } from '../../helpers/env.js';
import { createFakeAnnotationCanvas, createFakeGpu } from '../../helpers/fake-gpu.js';
import { create_wgpu_renderer } from '../../../src/modules/canvas/wgpu/wgpu-renderer.js';
import { create_preview_stage } from '../../../src/modules/canvas/wgpu/wgpu-annotation-layer.js';

installBrowserEnv(); // window = globalThis

const CW = 1920, CH = 1080;

// ==================== fixture（与生产 committedStroke / bench scenarioC 同构） ====================

/** 历史笔画（确定性，全部落在画布内） */
const histStroke = (k) => ({
    type: 'draw', color: '#3498db', lineWidth: 4 + (k % 5),
    points: Array.from({ length: 30 }, (_, i) => {
        const ox = 60 + k * 120, oy = 80 + k * 60;
        const px = ox + i * 3 + 6 * Math.sin(i * 0.4 + k);
        const py = oy + i * 3 + 6 * Math.cos(i * 0.35 + k);
        return { fromX: px, fromY: py, toX: px + 3, toY: py + 3 };
    }),
});

/** 预览增量段（一段 = count 个 polyline 点，向 +x 递进 14px） */
function previewItems(count, x0, y0, kind) {
    const items = [];
    for (let i = 0; i < count; i++) {
        const x = x0 + i * 14;
        const y = y0 + 8 * Math.sin(i * 0.3);
        items.push({
            type: kind, fromX: x, fromY: y, toX: x + 14, toY: y + 2,
            color: kind === 'erase' ? '#000000' : '#3498db', lineWidth: kind === 'erase' ? 20 : 5,
        });
    }
    return items;
}

/** 预览段的「整笔提交」形态（与生产 committed stroke 同构：链式点 + 逐段宽度） */
function committedStroke(kind, itemsAll) {
    const points = itemsAll.map((it) => ({ fromX: it.fromX, fromY: it.fromY, toX: it.toX, toY: it.toY }));
    const stroke = {
        type: kind, color: kind === 'erase' ? '#000000' : '#3498db',
        lineWidth: kind === 'erase' ? 20 : 5,
        points, storedWidths: itemsAll.map((it) => it.lineWidth),
    };
    if (kind === 'erase') stroke.eraserSize = 20;
    return stroke;
}

/** 渲染选项（与 stage render_options(view) / geometry_options 同源同值） */
function renderOpts() {
    return {
        penEffectMode: 'off', penWidth: 5, eraserSize: 20, penColor: '#3498db',
        scale: 1, offsetX: 0, offsetY: 0,
    };
}

// ==================== 测试替身 ====================

/** fake 提交的 pass 记录捕获（与 wgpu-resident-document.test.js 同款） */
function capturePasses(fake) {
    const records = [];
    const orig = fake.device.createCommandEncoder.bind(fake.device);
    fake.device.createCommandEncoder = (desc) => {
        const enc = orig(desc);
        const fin = enc.finish.bind(enc);
        enc.finish = () => {
            const cmds = fin();
            if (cmds && Array.isArray(cmds.__fakeCommands)) records.push(...cmds.__fakeCommands);
            return cmds;
        };
        return enc;
    };
    return records;
}

/**
 * 提交形状签名（规格 §1.5 对拍维度）：loadOp + setPipeline 序列 +
 * drawIndexed(indexStart/indexCount) 序列。scissor/上传字节不在对拍维度
 * （前者是调用方契约、后者是 O1 唯一可观测差异但非输出差异）。
 */
function passShape(rec) {
    return {
        loadOp: rec.loadOp,
        pipelines: rec.pipelines.map((p) => p && p.label),
        draws: rec.draws.map((d) => (d.type === 'drawIndexed'
            ? { t: 'drawIndexed', count: d.count, firstIndex: d.firstIndex }
            : { t: d.type, count: d.count })),
    };
}

/** fresh 渲染器（同尺寸 fake GPU） */
async function freshRenderer() {
    const fake = createFakeGpu();
    installNavigator({ gpu: fake.gpu, devicePixelRatio: 1 });
    const canvas = createFakeAnnotationCanvas('webgpu', fake.log);
    const renderer = create_wgpu_renderer(canvas);
    if (!(await renderer.init())) throw new Error('renderer.init() 失败');
    renderer.resize(CW, CH, 1);
    return { fake, renderer };
}

// ==================== A. 渲染器级对拍 ====================

describe('O1 尾部包含 — 渲染器级提交形状对拍', () => {
    test('O1 帧（尾部包含）形状 === fresh 一次性全量渲染形状', async () => {
        const a = histStroke(0);
        // 预览稳态快照：长前缀 a + 首笔期间的预览段 b1..b3（x 向首尾相接）
        const b1 = { type: 'erase', eraserSize: 20, points: previewStrokePoints(0, 4) };
        const b2 = { type: 'erase', eraserSize: 20, points: previewStrokePoints(16, 4) };
        const b3 = { type: 'erase', eraserSize: 20, points: previewStrokePoints(32, 4) };
        // committed 完整笔（b1..b3 的合并形态：同一 48px 跨度、链式点）
        const B = { type: 'erase', eraserSize: 20, points: previewStrokePoints(0, 12) };

        const { fake, renderer } = await freshRenderer();
        const passes = capturePasses(fake);
        await renderer.render_document([a, b1, b2, b3], renderOpts());
        const base = passes.length;

        // 第 2 次提交：尾部包含 → O1 分支（truncate 丢弃预览段尾 + 只镶嵌 B）
        assert.equal(await renderer.render_document([a, B], renderOpts()), true);
        assert.equal(renderer.document_stats().lastDelta, 'rebuild');
        const o1Accumulate = passes[base];          // 累积 pass（present 之前）
        assert.equal(o1Accumulate.loadOp, 'clear', 'rebuild 必须清空重绘');
        renderer.destroy();

        // 对照：fresh 渲染器一次性渲染同表（整表重建的参照终态）
        const ref = await freshRenderer();
        const refPasses = capturePasses(ref.fake);
        assert.equal(await ref.renderer.render_document([a, B], renderOpts()), true);
        ref.renderer.destroy();

        assert.deepEqual(passShape(o1Accumulate), passShape(refPasses[0]),
            'O1 帧与一次性全量渲染的提交形状逐字节一致');
        // 形状非退化的保险断言（防止「两边都空」的假阳性）：
        // 表 = draw 前缀 a + erase 尾笔 B → draw/erase 两管线按区间顺序切换
        assert.ok(passShape(refPasses[0]).draws.some((d) => d.t === 'drawIndexed' && d.count > 0));
        assert.deepEqual(passShape(refPasses[0]).pipelines,
            ['wgpu-annotation-draw', 'wgpu-annotation-erase']);
    });

    test('反向：真中段改写（lcp <= next.length-2）不命中 O1，形状仍 = 一次性全量', async () => {
        const a = histStroke(0);
        const mid = { type: 'erase', eraserSize: 20, points: previewStrokePoints(60, 4) };
        const tail = { type: 'erase', eraserSize: 20, points: previewStrokePoints(80, 4) };

        const { fake, renderer } = await freshRenderer();
        const passes = capturePasses(fake);
        await renderer.render_document([a, mid, tail], renderOpts());
        const base = passes.length;

        // 中段被替换（新对象）→ lcp=1 ≤ next.length-2=1？next=[a,mid',tail'] 长 3 →
        // next.length-1=2，lcp=1 < 2 → 不命中 O1 → 整表重建
        const mid2 = { type: 'erase', eraserSize: 20, points: previewStrokePoints(60, 4, 1) };
        assert.equal(await renderer.render_document([a, mid2, tail], renderOpts()), true);
        assert.equal(renderer.document_stats().lastDelta, 'rebuild');
        const rebuildAccumulate = passes[base];
        renderer.destroy();

        const ref = await freshRenderer();
        const refPasses = capturePasses(ref.fake);
        assert.equal(await ref.renderer.render_document([a, mid2, tail], renderOpts()), true);
        ref.renderer.destroy();

        assert.deepEqual(passShape(rebuildAccumulate), passShape(refPasses[0]),
            '真中段改写的整表重建帧形状同样 = 一次性全量（O1 不改变该路径）');
    });
});

/** 水平 erase 段点列（n 段 × 4px，x0 起点；jitter 参数区分同跨度不同几何） */
function previewStrokePoints(x0, n, jitter = 0) {
    return Array.from({ length: n }, (_, i) => ({
        fromX: x0 + i * 4, fromY: 500 + jitter, toX: x0 + (i + 1) * 4, toY: 500 + jitter,
    }));
}

// ==================== B. stage 级对拍（两笔生命周期） ====================

describe('O1 尾部包含 — 预览 stage 两笔生命周期对拍', () => {
    test('第 2 笔首提交（O1 铺史帧）形状 === fresh 一次性全量渲染形状', async () => {
        // ---- 环境 A：预览 stage（fake GPU + document 桩 + 容器桩） ----
        const fake = createFakeGpu();
        installNavigator({ gpu: fake.gpu, devicePixelRatio: 1 });
        globalThis.document = {
            createElement(tag) {
                const canvas = createFakeAnnotationCanvas('webgpu', fake.log);
                canvas.tag = tag;
                canvas.className = '';
                canvas.parentNode = null;
                return canvas;
            },
        };
        const container = {
            children: [],
            appendChild(el) { this.children.push(el); el.parentNode = this; return el; },
            removeChild(el) {
                const i = this.children.indexOf(el);
                if (i >= 0) this.children.splice(i, 1);
                el.parentNode = null;
            },
        };
        globalThis.window.DRAW_CONFIG = {
            annotationBackend: 'webgpu', canvasW: CW, canvasH: CH,
            baseDpr: 1, dprMin: 1, dprMax: 4, dprStep: 0.25, dynamicDprEnabled: false, dpr: 1,
            penColor: '#3498db', penWidth: 5, eraserSize: 20, penEffectMode: 'off',
        };
        globalThis.window.state = { scale: 1, canvasX: 0, canvasY: 0 };

        const passes = capturePasses(fake);
        const hist = [histStroke(0), histStroke(1), histStroke(2)];
        const stage = create_preview_stage({
            container,
            getConfig: () => globalThis.window.DRAW_CONFIG,
            getState: () => globalThis.window.state,
            getStrokes: () => hist,
            space: 'canvas',
        });

        // 第 1 笔：begin + 3×submit + end(tail) —— 预览段逐条入驻留快照
        assert.equal(await stage.begin(hist), true);
        const allItems = [];
        for (let i = 0; i < 3; i++) {
            const items = previewItems(4, 400 + i * 56, 500, 'erase');
            allItems.push(...items);
            assert.equal(await stage.submit_segments(items), true);
        }
        const tail = previewItems(3, 400 + 3 * 56, 500, 'erase');
        allItems.push(...tail);
        assert.equal(await stage.end(tail), true);   // end → reset：快照保留（hist + 4 预览段）

        // 第 2 笔：begin(hist + [B])，B = 预览段合并的 committed 完整笔
        const B = committedStroke('erase', allItems);
        const hist2 = [...hist, B];
        const base = passes.length;
        assert.equal(await stage.begin(hist2), true);
        const firstItems = previewItems(4, 700, 500, 'erase');
        assert.equal(await stage.submit_segments(firstItems), true);
        // 第 2 笔首提交产生 4 个 pass：铺史帧（O1：ensure_surface 内 render_document）
        // + 本段帧（append）。O1 帧 = 第 1 个累积 pass。
        const o1Accumulate = passes[base];
        assert.equal(o1Accumulate.loadOp, 'clear', 'O1 铺史帧必须清空重绘');
        stage.destroy();

        // ---- 环境 B：fresh 渲染器一次性渲染同表（参照终态） ----
        const ref = await freshRenderer();
        const refPasses = capturePasses(ref.fake);
        assert.equal(await ref.renderer.render_document(hist2, renderOpts()), true);
        ref.renderer.destroy();

        assert.deepEqual(passShape(o1Accumulate), passShape(refPasses[0]),
            '两笔生命周期的 O1 铺史帧与一次性全量渲染的提交形状逐字节一致');
        assert.ok(passShape(refPasses[0]).draws.some((d) => d.t === 'drawIndexed' && d.count > 0),
            '对拍非退化（存在实际绘制）');
        // 表 = 3 条 draw 历史 + erase 尾笔 B → draw/erase 两管线（交错顺序保持）
        assert.deepEqual(passShape(refPasses[0]).pipelines,
            ['wgpu-annotation-draw', 'wgpu-annotation-erase']);
    });
});
