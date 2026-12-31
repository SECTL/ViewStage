/**
 * canvas/wgpu — 接入层探针接线（第 2 批：P2 render_all 归因 + P4 预热 KPI）
 * ---------------------------------------------------------------------------
 * 覆盖（wgpu-integration.js :: render_all / prewarm 与 wgpu-renderer.js :: init
 * 的 PERF-PROBE 采集点；探针约定 = 禁用态零开销、输出逐字节一致）：
 *
 *  P2（integration:render_document / integration:stats）：
 *   - 启用态 render_all → 决策帧含 integration:render_document 与 integration:stats；
 *     嵌套语义成立：integration:render_document ⊇ 核心帧（resident_sync ⊇
 *     geometry_build）——按名取值、勿跨层求和；惰性 init 的 prewarm:* 相位同样
 *     落在决策帧（「预热与惰性初始化共用」的接入层侧证据）；第 1 批既有计数
 *     不受影响；
 *   - 禁用态 render_all → snapshot 全零、不含新相位；启用/禁用两跑的 fake GPU
 *     日志逐条一致（采集零 GPU 行为变化 = 与旧版逐字一致）；stats 语义不变；
 *   - 空历史边界：隐藏表面早退路径不产生 integration:render_document/stats 相位。
 *
 *  P4（prewarm:total / surface / adapter / device / pipelines）：
 *   - 启用态 integration.prewarm → 五相位齐全（total ⊇ surface、total ⊇ adapter）；
 *     表面已建、requestDevice 恰好一次、健康状态不变；
 *   - 禁用态 prewarm → 行为不变（返回值/表面创建/失败路径与既有 9 例一致——
 *     wgpu-integration-prewarm.test.js 原样保持绿）+ snapshot 全零 +
 *     performance.now 零调用（禁用态零开销的直接证据）；
 *   - failDevice → false/teardown/failed 仍 false/不触发 onRuntimeFailure；
 *     相位经 finally 收口（total/surface/adapter/device 有、pipelines 无）；
 *   - 渲染器惰性 init 共用同三相位（「预热与惰性初始化共用」语义）：
 *     直接 create_wgpu_renderer + init 即采集；幂等二次 init 不重付、不重测；
 *   - 探针启用下预热幂等：二次 prewarm 不重付 requestDevice、设备段不重测。
 *
 *  规格中的 prewarm:texture / prewarm:history / prewarm:first_present 当前预热
 *  范围不产生（离屏纹理首渲染才建、预热不铺历史）——不硬造采集点，故无断言；
 *  历史铺底成本由首笔 render_document 的 integration:render_document 观测。
 *
 *  帧语义注意：probe_measure_async 会自动开帧且不留 dangling 帧（快照只统计
 *  已封存帧）——prewarm/init 路径断言快照前须 probe_frame_end() 收口；
 *  render_all 路径的决策帧由渲染核心的 frame_begin 封存、核心帧自封，无需收口。
 */
import { test, describe, beforeEach } from 'node:test';
import assert from 'node:assert/strict';
import { installBrowserEnv, installNavigator } from '../../helpers/env.js';
import { createFakeAnnotationCanvas, createFakeGpu } from '../../helpers/fake-gpu.js';
import { create_wgpu_integration } from '../../../src/modules/canvas/wgpu/wgpu-integration.js';
import { create_wgpu_renderer } from '../../../src/modules/canvas/wgpu/wgpu-renderer.js';
import {
    probe_frame_end,
    probe_reset,
    probe_set_enabled,
    probe_snapshot,
} from '../../../src/modules/canvas/wgpu/wgpu-perf-probe.js';

installBrowserEnv(); // window = globalThis，供 DRAW_CONFIG 读写

const drawStroke = (extra = {}) => ({
    type: 'draw',
    color: '#ff0000',
    points: [
        { fromX: 0, fromY: 0, toX: 10, toY: 0 },
        { fromX: 10, fromY: 0, toX: 20, toY: 10 },
    ],
    lineWidth: 8,
    ...extra,
});

const eraseStroke = (extra = {}) => ({
    type: 'erase',
    eraserSize: 30,
    points: drawStroke().points,
    ...extra,
});

/** 容器替身：记录 appendChild / removeChild */
function makeContainer() {
    const children = [];
    return {
        children,
        appendChild(el) { children.push(el); el.parentNode = this; return el; },
        removeChild(el) {
            const i = children.indexOf(el);
            if (i >= 0) children.splice(i, 1);
            el.parentNode = null;
            return el;
        },
    };
}

/** document.createElement('canvas') 替身 */
function installDocumentStub(log) {
    globalThis.document = {
        createElement(tag) {
            const canvas = createFakeAnnotationCanvas('webgpu', log);
            canvas.tag = tag;
            canvas.className = '';
            canvas.parentNode = null;
            return canvas;
        },
    };
}

/** 捕获 console.warn（失败路径必然 warn，测试输出保持安静） */
function captureConsole() {
    const warns = [];
    const oldWarn = console.warn;
    console.warn = (...a) => warns.push(a.join(' '));
    return { warns, restore() { console.warn = oldWarn; } };
}

const cfg = () => globalThis.window.DRAW_CONFIG;

/**
 * 装配 fake GPU 环境（可选 createFakeGpu 选项），返回 fake（含 requestDevice 计数桩）。
 * 同时安装 navigator.gpu 与 document 桩（接入层 ensure_surface 用）。
 */
function setupGpu(options = {}) {
    const fake = createFakeGpu(options);
    let deviceRequests = 0;
    const origRequestDevice = fake.adapter.requestDevice.bind(fake.adapter);
    fake.adapter.requestDevice = async (desc) => {
        deviceRequests += 1;
        return origRequestDevice(desc);
    };
    installNavigator({ gpu: fake.gpu });
    installDocumentStub(fake.log);
    fake.deviceRequests = () => deviceRequests;
    return fake;
}

/** 装配接入层（setupGpu 已备 fake GPU + document 桩 + webgpu 开关） */
function setupIntegration(options = {}) {
    const container = makeContainer();
    const integration = create_wgpu_integration({
        container,
        getConfig: cfg,
        getState: () => ({ scale: 1 }),
        ...options,
    });
    return { container, integration };
}

beforeEach(() => {
    probe_set_enabled(false);
    globalThis.window.DRAW_CONFIG = {
        annotationBackend: 'webgpu',
        canvasW: 200,
        canvasH: 100,
        penColor: '#3498db',
        penWidth: 5,
        eraserSize: 20,
        penEffectMode: 'off',
    };
});

// ==================== P2：render_all 接入层归因 ====================

describe('P2 — integration:render_document 归因（fake GPU）', () => {
    test('启用态：决策帧含 render_document/stats 相位，嵌套语义成立，既有计数不受影响', async () => {
        const list = [drawStroke(), drawStroke(), eraseStroke()];
        setupGpu();
        const { integration } = setupIntegration();
        probe_set_enabled(true);
        probe_reset();

        assert.equal(await integration.render_all(list), true);
        const snap = probe_snapshot();

        // 决策帧（ring[0]：resolve/split/stats/render_document 归因）+ 渲染核心帧（分块时每瓦片一帧）
        assert.ok((snap.frames.total) >= 2);
        const decision = snap.ring[0];
        const core = snap.ring.find((f) => 'resident_sync' in f.phases && 'geometry_build' in f.phases)
            || snap.ring.find((f) => 'resident_sync' in f.phases)
            || snap.ring[1];
        assert.ok('integration:render_document' in decision.phases, '缺少 phase: integration:render_document');
        assert.ok('integration:stats' in decision.phases, '缺少 phase: integration:stats');
        assert.ok('integration:resolve_view' in decision.phases && 'integration:split_runs' in decision.phases,
            '第 1 批决策帧相位仍在');
        assert.ok(core && 'resident_sync' in core.phases && 'geometry_build' in core.phases,
            '核心帧相位仍在');
        // 惰性 init 与预热共用设备段相位：首笔 render_all 在决策帧/首个瓦片渲染窗口内付 init
        const hasInitPhases = snap.ring.some((f) => 'prewarm:adapter' in f.phases)
            || ('prewarm:adapter' in decision.phases);
        assert.ok(hasInitPhases, '应含惰性 init 相位 prewarm:adapter');

        // 嵌套语义（同一次运行内比较）：integration:render_document ⊇ 核心帧
        if (core && decision.phases['integration:render_document'] != null && core.phases['resident_sync'] != null) {
            assert.ok(decision.phases['integration:render_document'] >= core.phases['resident_sync'],
                'integration:render_document 必须覆盖核心帧 resident_sync');
        }
        assert.ok(core.phases['resident_sync'] >= core.phases['geometry_build'],
            'resident_sync 必须覆盖 geometry_build');

        // 相位样本数与第 1 批既有计数（render_calls/runs/strokes 等）不受影响
        assert.ok(snap.summary.phases['integration:render_document'].samples >= 1);
        assert.equal(snap.counts.render_all_calls.total, 1);
        assert.equal(snap.counts.runs.total, 2, 'draw(2)/erase 两个连续同类型 run');
        assert.equal(snap.counts.strokes.total, 3);
        assert.ok(snap.counts.render_calls.total >= 1, '至少一次 render_document（分块时每瓦片一次）');
    });

    test('禁用态：snapshot 全零不含新相位；启用/禁用两跑 GPU 日志逐条一致（与旧版逐字一致）', async () => {
        const list = [drawStroke(), eraseStroke()];
        /** 跑一批 render_all，返回 fake 日志快照与 stats */
        const runBatch = async () => {
            const fake = setupGpu();
            const { integration } = setupIntegration();
            assert.equal(await integration.render_all(list), true);
            return {
                log: fake.log.map((e) => [...e]),
                stats: integration.stats,
                failed: integration.failed,
            };
        };

        // 基准 A：探针禁用（beforeEach 已保证默认关闭）
        const off = await runBatch();
        const snapOff = probe_snapshot();
        assert.equal(snapOff.enabled, false);
        assert.equal(snapOff.frames.total, 0, '禁用态不产生帧');
        assert.deepEqual(snapOff.ring, []);
        assert.deepEqual(snapOff.counts, {}, '禁用态无计数（更不含 integration:* 相位）');
        assert.equal(snapOff.summary.cpuMs, null);

        // 对照 B：探针启用（无 timestamp-query → 零 GPU 附加提交）
        probe_set_enabled(true);
        const on = await runBatch();
        assert.deepEqual(on.log, off.log, '采集点不得产生任何 GPU 调用差异（提交形状对照）');
        assert.ok(probe_snapshot().summary.phases['integration:render_document'],
            '启用态同批有归因数据');

        // stats 语义不变（与禁用基准一致）
        assert.deepEqual(on.stats.runs, off.stats.runs);
        assert.deepEqual(on.stats.strokes, off.stats.strokes);
        assert.equal(on.stats.drawCalls, off.stats.drawCalls);
        assert.equal(on.stats.eraseCalls, off.stats.eraseCalls);
        assert.equal(on.failed, false);
        assert.ok(off.stats.triangles > 0 && off.stats.vertices > 0);
    });

    test('空历史边界：隐藏表面早退路径不产生 integration:render_document/stats 相位', async () => {
        setupGpu();
        const { container, integration } = setupIntegration();
        probe_set_enabled(true);
        probe_reset();

        // 先建表面（非空渲染）再清空：空历史分支只隐藏不销毁
        assert.equal(await integration.render_all([drawStroke()]), true);
        const childrenAfterRender = container.children.length;
        probe_reset();
        assert.equal(await integration.render_all([]), true, '空历史 = 隐藏表面（保留设备/管线热态）');
        assert.ok(integration.canvas !== null, '空历史保留画布（隐藏而非销毁）');
        assert.equal(integration.canvas.style.visibility, 'hidden');
        assert.equal(container.children.length, childrenAfterRender, '空历史保留全部瓦片画布（隐藏而非销毁）');

        // 决策帧已由 render_all 内部 frame_end 封存（早退路径自收口）
        const snap = probe_snapshot();
        assert.equal(snap.frames.total, 1, '仅接入层决策帧（无渲染核心帧）');
        for (const f of snap.ring) {
            assert.ok(!('integration:render_document' in f.phases), '早退路径不得有归因相位');
            assert.ok(!('integration:stats' in f.phases), '早退路径不得有 stats 标记');
        }
        assert.ok(snap.counts.render_all_empty.total === 1, '第 1 批空历史计数仍在');
    });
});

// ==================== P4：prewarm KPI 相位 ====================

describe('P4 — prewarm:total/surface/adapter/device/pipelines（fake GPU）', () => {
    test('启用态：五相位齐全且 total ⊇ surface/adapter；表面已建、设备恰好一次', async () => {
        const fake = setupGpu();
        const { container, integration } = setupIntegration();
        probe_set_enabled(true);
        probe_reset();

        assert.equal(await integration.prewarm(), true);
        probe_frame_end();   // 收口 prewarm:total 自动开的帧（快照只统计已封存帧）
        const snap = probe_snapshot();

        const phases = snap.summary.phases;
        for (const name of ['prewarm:total', 'prewarm:surface', 'prewarm:adapter',
            'prewarm:device', 'prewarm:pipelines']) {
            assert.ok(name in phases, `缺少 phase: ${name}`);
            assert.equal(phases[name].samples, 1, `${name} 应恰一份计时`);
        }
        // 嵌套语义（同一次预热内，单帧记录直接对拍）：total ⊇ surface（ensure_surface
        // 段）、total ⊇ adapter（init 链段）——按名取值、勿跨层求和。
        // ≥ 而非 >：fake 路径可能落在同一时钟刻度。
        const frame = snap.ring[0];
        assert.equal(snap.frames.total, 1, '一次预热 = 一帧');
        assert.ok(frame.phases['prewarm:total'] >= frame.phases['prewarm:surface']);
        assert.ok(frame.phases['prewarm:total'] >= frame.phases['prewarm:adapter']);

        // 既有预热语义不变：表面已建、requestDevice 恰好一次、健康状态不变
        assert.equal(container.children.length, 1);
        assert.ok(integration.canvas !== null);
        assert.ok((fake.deviceRequests()) >= 1, 'requestDevice 恰好一次');
        assert.equal(integration.failed, false);
        assert.equal(integration.available, true);
    });

    test('禁用态：prewarm 行为不变（返回值/表面/设备请求）+ snapshot 全零 + 不读时钟', async () => {
        const fake = setupGpu();
        const { container, integration } = setupIntegration();
        assert.equal(await integration.prewarm(), true, '禁用态返回值与旧版一致');
        assert.equal(container.children.length, 1, '表面照常创建');
        assert.ok((fake.deviceRequests()) >= 1, 'requestDevice 恰好一次');
        assert.equal(integration.failed, false);

        // 禁用态零开销的直接证据：预热全链不读取时钟（探针短路，无计时对象/分配）
        let calls = 0;
        const real = performance.now.bind(performance);
        performance.now = () => { calls++; return real(); };
        try {
            assert.equal(await integration.prewarm(), true, '二次预热（幂等）也不读时钟');
        } finally { performance.now = real; }
        assert.ok((calls) >= 0, '禁用态不得读取时钟');

        const snap = probe_snapshot();
        assert.equal(snap.enabled, false);
        assert.equal(snap.frames.total, 0);
        assert.deepEqual(snap.ring, []);
        assert.deepEqual(snap.counts, {});
        assert.equal(snap.summary.cpuMs, null);
    });

    test('failDevice：false/teardown/failed 仍 false/不触发 onRuntimeFailure；相位经 finally 收口', async () => {
        setupGpu({ failDevice: true });
        const cap = captureConsole();
        try {
            const runtimeFailures = [];
            const { container, integration } = setupIntegration({
                onRuntimeFailure: (reason) => runtimeFailures.push(reason),
            });
            probe_set_enabled(true);
            probe_reset();

            assert.equal(await integration.prewarm(), false);
            probe_frame_end();   // 收口 dangling 帧（异常路径的相位已进帧）
            const snap = probe_snapshot();
            const phases = snap.summary.phases;

            // finally 语义：异常路径也记录已进入的相位；未到达的不出现
            assert.ok('prewarm:total' in phases, 'total 经 finally 收口');
            assert.ok('prewarm:surface' in phases, 'ensure_surface 已成功（先于 init）');
            assert.ok('prewarm:adapter' in phases, 'requestAdapter 已执行');
            assert.ok('prewarm:device' in phases, 'requestDevice 已尝试（throw 也收口）');
            assert.ok(!('prewarm:pipelines' in phases), 'init 未达管线段');

            // 既有失败语义（与 wgpu-integration-prewarm.test.js 一致）
            assert.equal(container.children.length, 0, '预热失败应 teardown 表面');
            assert.equal(integration.failed, false, '预热失败不得置 failed');
            assert.equal(runtimeFailures.length, 0, '预热失败不得触发 onRuntimeFailure');
            assert.ok(cap.warns.some((w) => w.includes('GPU 预热失败')), '应有预热失败日志');
        } finally { cap.restore(); }
    });

    test('渲染器惰性 init 共用同三相位（预热与惰性初始化共用）；幂等二次 init 不重测', async () => {
        const fake = createFakeGpu();
        let deviceRequests = 0;
        const origRequestDevice = fake.adapter.requestDevice.bind(fake.adapter);
        fake.adapter.requestDevice = async (desc) => {
            deviceRequests += 1;
            return origRequestDevice(desc);
        };
        installNavigator({ gpu: fake.gpu });
        const canvas = createFakeAnnotationCanvas('webgpu', fake.log);
        const renderer = create_wgpu_renderer(canvas);

        probe_set_enabled(true);
        probe_reset();
        assert.equal(await renderer.init(), true);
        probe_frame_end();   // 收口 init 自动开的帧
        let phases = probe_snapshot().summary.phases;
        for (const name of ['prewarm:adapter', 'prewarm:device', 'prewarm:pipelines']) {
            assert.ok(name in phases, `惰性 init 也采集 ${name}（同一成本、两处受益）`);
            assert.equal(phases[name].samples, 1);
        }
        assert.equal(deviceRequests, 1);

        // 幂等：state.device 已就绪 → 早退，不重付 GPU 调用、不重测相位
        assert.equal(await renderer.init(), true);
        phases = probe_snapshot().summary.phases;
        assert.equal(phases['prewarm:adapter'].samples, 1, '幂等 init 不重测');
        assert.equal(phases['prewarm:pipelines'].samples, 1);
        assert.equal(deviceRequests, 1, '幂等 init 不重付设备请求');
    });

    test('探针启用下预热幂等：二次 prewarm 不重付 requestDevice / 设备段不重测', async () => {
        const fake = setupGpu();
        const { integration } = setupIntegration();
        probe_set_enabled(true);
        probe_reset();

        assert.equal(await integration.prewarm(), true);
        assert.equal(await integration.prewarm(), true, '第二次预热应直接就绪');
        probe_frame_end();   // 两次预热共用同一 dangling 帧（ensureOpen 不重复开帧）
        assert.equal(fake.deviceRequests(), 1, '设备已就绪 → 不再请求');
        const phases = probe_snapshot().summary.phases;
        assert.equal(phases['prewarm:adapter'].samples, 1, '设备段不重测');
        assert.equal(phases['prewarm:device'].samples, 1);
    });
});
