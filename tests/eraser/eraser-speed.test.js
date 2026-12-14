/**
 * eraser/eraser_speed.js — 速度自适应橡皮擦半径单元测试
 *
 * 公式：width = min(minSize + avgSpeed(px/ms) · factor · 100, maxSize)
 * avgSpeed 来自 5 样本滑动平均。
 */
import { test, describe, beforeEach } from 'node:test';
import assert from 'node:assert/strict';
import { installBrowserEnv, installFakeClock } from '../helpers/env.js';
import {
    eraser_speed_create_state,
    eraser_speed_build_config,
    eraser_speed_update,
} from '../../src/modules/eraser/eraser_speed.js';

installBrowserEnv();

const clock = installFakeClock(1000);

const STROKE = {
    lineWidth: 15,
    eraserSpeedMinSize: 5,
    eraserSpeedMaxSize: 120,
    eraserSpeedFactor: 0.3,
};

describe('eraser_speed_create_state', () => {
    test('创建含 5 槽环形缓冲的初始状态', () => {
        const s = eraser_speed_create_state();
        assert.equal(s.buffer.length, 5);
        assert.ok(s.buffer instanceof Float32Array);
        assert.equal(s.bufferIdx, 0);
        assert.equal(s.bufferCount, 0);
        assert.equal(s.bufferSum, 0);
        assert.equal(s.lastDrawTime, 0);
        assert.equal(s.hasLast, false);
    });

    test('两个实例互不共享缓冲', () => {
        const a = eraser_speed_create_state();
        const b = eraser_speed_create_state();
        a.bufferSum = 99;
        assert.equal(b.bufferSum, 0);
    });
});

describe('eraser_speed_build_config', () => {
    test('按 invScale 缩放尺寸并透传开关与系数', () => {
        const cfg = eraser_speed_build_config({
            eraserSpeedEnabled: true,
            eraserSpeedMinSize: 5,
            eraserSpeedMaxSize: 120,
            eraserSpeedFactor: 0.3,
        }, 2);
        assert.equal(cfg.eraserSpeedEnabled, true);
        assert.equal(cfg.eraserSpeedMinSize, 10);
        assert.equal(cfg.eraserSpeedMaxSize, 240);
        assert.equal(cfg.eraserSpeedSizeRange, 230);
        assert.equal(cfg.eraserSpeedFactor, 0.3);
    });

    test('invScale=1 时保持原值；range = max-min', () => {
        const cfg = eraser_speed_build_config({
            eraserSpeedEnabled: false,
            eraserSpeedMinSize: 5,
            eraserSpeedMaxSize: 120,
            eraserSpeedFactor: 0.3,
        }, 1);
        assert.equal(cfg.eraserSpeedEnabled, false);
        assert.equal(cfg.eraserSpeedMinSize, 5);
        assert.equal(cfg.eraserSpeedMaxSize, 120);
        assert.equal(cfg.eraserSpeedSizeRange, 115);
    });

    test('最小等于最大时 range 为 0', () => {
        const cfg = eraser_speed_build_config({
            eraserSpeedEnabled: true, eraserSpeedMinSize: 20, eraserSpeedMaxSize: 20, eraserSpeedFactor: 1,
        }, 1);
        assert.equal(cfg.eraserSpeedSizeRange, 0);
    });
});

describe('eraser_speed_update', () => {
    beforeEach(() => clock.set(1000));

    test('首次调用只记录锚点，返回 stroke.lineWidth', () => {
        const s = eraser_speed_create_state();
        assert.equal(eraser_speed_update(s, STROKE, 10, 10), 15);
        assert.equal(s.hasLast, true);
        assert.equal(s.lastDrawX, 10);
        assert.equal(s.lastDrawY, 10);
    });

    test('dt<=0（同一时刻）返回 lineWidth 且不采样', () => {
        const s = eraser_speed_create_state();
        eraser_speed_update(s, STROKE, 0, 0); // t=1000 锚点
        assert.equal(eraser_speed_update(s, STROKE, 50, 0), 15); // t 仍 1000 → dt=0
        assert.equal(s.bufferCount, 0);
        assert.equal(s.lastDrawX, 50, '位置仍应更新');
    });

    test('匀速 1px/ms → width = minSize + 1·0.3·100 = 35', () => {
        const s = eraser_speed_create_state();
        eraser_speed_update(s, STROKE, 0, 0);
        clock.advance(10);
        assert.equal(eraser_speed_update(s, STROKE, 10, 0), 35);
    });

    test('高速被钳制到 maxSize', () => {
        const s = eraser_speed_create_state();
        eraser_speed_update(s, STROKE, 0, 0);
        clock.advance(1);
        // 100px/ms → avg 100 → 5 + 100·0.3·100 = 3005 → 钳到 120
        assert.equal(eraser_speed_update(s, STROKE, 100, 0), 120);
    });

    test('极慢速度趋近 minSize', () => {
        const s = eraser_speed_create_state();
        eraser_speed_update(s, STROKE, 0, 0);
        clock.advance(1000);
        const w = eraser_speed_update(s, STROKE, 0.001, 0); // 0.000001 px/ms → ≈5
        assert.ok(Math.abs(w - 5) < 1e-3, `期望≈5，实际 ${w}`);
    });

    test('5 样本滑动平均：缓冲区填满后旧样本被环形替换', () => {
        const s0 = eraser_speed_create_state();
        eraser_speed_update(s0, STROKE, 0, 0); // t=1000 锚点
        // 注入 4 个 1px/ms 样本（首次 update 不计入缓冲）
        for (let i = 0; i < 4; i++) {
            clock.advance(10);
            eraser_speed_update(s0, STROKE, (i + 1) * 10, 0); // 10px / 10ms
        }
        assert.equal(s0.bufferCount, 4);
        assert.ok(Math.abs(s0.bufferSum - 4) < 1e-6);
        // 第 5 个样本 6px/ms：avg = (1+1+1+1+6)/5 = 2 → width = 5 + 2·0.3·100 = 65
        clock.advance(10);
        assert.equal(eraser_speed_update(s0, STROKE, 100, 0), 65); // (100-40)/10 = 6
        assert.equal(s0.bufferCount, 5);
        // 第 6 个样本 10px/ms：替换最旧的 1 → sum = 4+6-1+10 = 19 → avg 3.8 → 5+114 = 119
        clock.advance(10);
        const w2 = eraser_speed_update(s0, STROKE, 200, 0); // (200-100)/10 = 10
        assert.ok(Math.abs(w2 - 119) < 1e-6, `期望 119，实际 ${w2}`);
        assert.equal(s0.bufferCount, 5, '计数封顶 5');
    });

    test('对角移动按欧氏距离计速', () => {
        const s = eraser_speed_create_state();
        eraser_speed_update(s, STROKE, 0, 0);
        clock.advance(10);
        // (3,4) → 长度 5px / 10ms = 0.5px/ms → 5 + 0.5·30 = 20
        assert.equal(eraser_speed_update(s, STROKE, 3, 4), 20);
    });

    test('零位移（悬停）→ speed 0 → width = minSize', () => {
        const s = eraser_speed_create_state();
        eraser_speed_update(s, STROKE, 7, 7);
        clock.advance(50);
        assert.equal(eraser_speed_update(s, STROKE, 7, 7), 5);
    });
});