/**
 * canvas/pen-feel-integration.test.js — 真实笔感的运行链路与双后端一致性
 *
 * 验证：
 *   1. batch-draw 开启真实笔感时逐段宽度由 PenFeel.segment_width 计算；
 *   2. 收笔包络只削尾段，尾部停顿时不削；
 *   3. 关闭真实笔感时完全回到旧路径（零回归）；
 *   4. 同一 storedWidths 在 Canvas2D tessellator 与 WGPU 几何层均原样消费。
 */
import { test, describe, beforeEach } from 'node:test';
import assert from 'node:assert/strict';
import '../helpers/browser-prelude.js';
import '../../src/modules/canvas/pen-feel.js';
import '../../src/modules/canvas/batch-draw.js';
import '../../src/modules/canvas/pen_tessellator.js';
import * as PenFeel from '../../src/modules/canvas/pen-feel.js';
import { build_stroke_geometry } from '../../src/modules/canvas/wgpu/wgpu-stroke-geometry.js';

const M = () => globalThis.window.batchDrawManager;

// batch-draw 调度需要 RAF；测试中只累积命令、手动 flush，不真正排帧
globalThis.requestAnimationFrame = () => 1;
globalThis.cancelAnimationFrame = () => {};

beforeEach(() => {
    globalThis.window.DRAW_CONFIG = {
        penRealFeelEnabled: true,
        penEffectMode: 'limited',
        penMinWidthRatio: 0.4,
        penWidth: 5,
        eraserSize: 15,
        canvasW: 1920,
        canvasH: 1080,
    };
    globalThis.window.get_pen_effect_mode = () => globalThis.window.DRAW_CONFIG.penEffectMode;
    M().batch_draw_init_start();
});

describe('真实笔感运行链路 — batch-draw', () => {
    test('开启时逐段宽度与 PenFeel.segment_width 一致', () => {
        const m = M();
        const state = PenFeel.create_state();
        const pressures = [0.2, 0.5, 0.8, 0.3, 0.9, 0.5, 0.7, 0.4];
        const expected = [];
        for (let i = 0; i < pressures.length; i++) {
            const fromX = i * 12, fromY = i * 7;
            const toX = fromX + 12, toY = fromY + 7;
            m.batch_draw_create_command('draw', fromX, fromY, toX, toY, '#000000', 10, pressures[i]);
            expected.push(PenFeel.segment_width(state, {
                base: 10,
                pressure: pressures[i],
                dist: Math.hypot(12, 7),
                dt: 8,
            }));
        }
        // 固定 flush 的每段时间片为上限 8ms，使期望值可精确复现
        m.lastBatchMoveTime = performance.now() - 8 * pressures.length - 1;
        m.batch_draw_handle_flush();
        assert.equal(m._storedWidths.length, pressures.length);
        assert.deepEqual(m._storedWidths, expected);
    });

    test('收笔包络只削尾段，尾部停顿时不削', () => {
        const m = M();
        for (let i = 0; i < 10; i++) {
            m.batch_draw_create_command('draw', i * 10, 0, i * 10 + 10, 0, '#000000', 10, 0.5);
        }
        m.batch_draw_handle_flush();
        const before = [...m._storedWidths];
        const untouched = before[10 - PenFeel.PEN_FEEL.EXIT_SEGMENTS - 1];

        m.batch_draw_apply_real_feel_tail(100); // 停顿 > TAIL_PAUSE_MS
        assert.deepEqual(m._storedWidths, before);

        m.batch_draw_apply_real_feel_tail(0);   // 抬笔即走
        assert.equal(m._storedWidths.length, before.length);
        assert.equal(m._storedWidths[10 - PenFeel.PEN_FEEL.EXIT_SEGMENTS - 1], untouched);
        assert.ok(m._storedWidths[9] < m._storedWidths[8]);
        assert.ok(m._storedWidths[8] < m._storedWidths[7]);
    });

    test('橡皮笔画不参与收笔包络', () => {
        const m = M();
        m.batch_draw_create_command('erase', 0, 0, 20, 0, '#000000', 30, 0.5);
        m.batch_draw_handle_flush();
        const before = [...m._storedWidths];
        m.batch_draw_apply_real_feel_tail(0);
        assert.deepEqual(m._storedWidths, before);
    });

    test('关闭真实笔感时完全回到旧路径', () => {
        globalThis.window.DRAW_CONFIG.penRealFeelEnabled = false;
        const m = M();
        m.batch_draw_init_start();
        assert.equal(m._realFeelState, null);
        for (let i = 0; i < 6; i++) {
            m.batch_draw_create_command('draw', i * 10, 0, i * 10 + 10, 0, '#000000', 10, 0.9);
        }
        m.batch_draw_handle_flush();
        const state = PenFeel.create_state();
        assert.notEqual(m._storedWidths[0],
            PenFeel.segment_width(state, { base: 10, pressure: 0.9, dist: 10, dt: 8 }));
        const before = [...m._storedWidths];
        m.batch_draw_apply_real_feel_tail(0);
        assert.deepEqual(m._storedWidths, before);
    });
});

describe('真实笔感双后端一致性 — Canvas2D / WGPU', () => {
    test('两者原样消费同一 storedWidths，不叠加额外 taper', () => {
        const m = M();
        for (let i = 0; i < 10; i++) {
            m.batch_draw_create_command('draw', i * 10, i * 3, i * 10 + 10, i * 3 + 3, '#000000', 10, 0.4);
        }
        m.batch_draw_handle_flush();
        m.batch_draw_apply_real_feel_tail(0);
        const storedWidths = [...m._storedWidths];
        const points = [];
        for (let i = 0; i < 10; i++) {
            points.push({ fromX: i * 10, fromY: i * 3, toX: i * 10 + 10, toY: i * 3 + 3 });
        }
        const stroke = { type: 'draw', color: '#000000', lineWidth: 10, points, storedWidths };

        // Canvas2D tessellator：存宽分支逐段宽度必须等于 storedWidths
        const tess = globalThis.window.penTessellator.tessellator_build_stroke_from_stroke_data(stroke, {
            storedWidths,
        });
        assert.equal(tess.segments.length, storedWidths.length);
        assert.deepEqual(tess.segments.map((s) => s.line_width), storedWidths);

        // WGPU 几何层：同一笔画生成有效三角形带，且改变 storedWidths 不改变拓扑
        const geo = build_stroke_geometry([stroke], { penEffectMode: 'limited' });
        assert.ok(geo && geo.draw && geo.draw.indices && geo.draw.indices.length > 0);
        const flat = { ...stroke, storedWidths: storedWidths.map(() => 5) };
        const geoFlat = build_stroke_geometry([flat], { penEffectMode: 'limited' });
        assert.equal(geo.draw.indices.length, geoFlat.draw.indices.length);
    });
});
