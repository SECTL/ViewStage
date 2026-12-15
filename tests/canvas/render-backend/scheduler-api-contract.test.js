/**
 * 调度器 API 形态契约测试（真实模块，非 mock）
 *
 * 背景：main.js 的 main_wgpu_preview_takes_over 曾把调度器的只读 getter
 * `preferred_backend` 当函数调用（backend.preferred_backend()）——mock 调度器
 * 声明为函数，44 例 mock 测试全绿，真机首笔落笔即 TypeError 崩溃。
 * 本组用例锁定真实 create_render_backend_scheduler 暴露出的形态，防止 mock
 * 形态与真实模块再次漂移。
 *
 * 运行：node --test tests/canvas/render-backend/
 */

import { test, describe } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { installBrowserEnv } from '../../helpers/env.js';
import { create_render_backend_scheduler } from '../../../src/modules/canvas/render-backend/index.js';

installBrowserEnv();

describe('真实调度器 API 形态契约', () => {
    test('preferred_backend 是 getter 字符串而非函数', () => {
        const sched = create_render_backend_scheduler({ getConfig: () => ({}) });
        assert.equal(typeof sched.preferred_backend, 'string', 'preferred_backend 必须是只读字符串属性');
        assert.notEqual(typeof sched.preferred_backend, 'function', 'preferred_backend() 调用形态正是崩溃根因，必须不是函数');
    });

    test('只读诊断字段均为属性访问形态（非函数）', () => {
        const sched = create_render_backend_scheduler({ getConfig: () => ({}) });
        for (const key of ['initialized', 'active_backend', 'preferred_backend', 'requested_backend', 'fell_back', 'fallback_reason', 'webgpu_attempted']) {
            assert.equal(sched[key] === undefined || typeof sched[key] !== 'function', true,
                `${key} 不应是函数形态`);
        }
    });

    test('接口方法均为函数形态', () => {
        const sched = create_render_backend_scheduler({ getConfig: () => ({}) });
        for (const key of ['init', 'render_strokes', 'sync_view', 'export_image', 'fallback_to_canvas2d', 'destroy']) {
            assert.equal(typeof sched[key], 'function', `${key} 必须是函数`);
        }
    });

    test('main.js 消费点使用属性形态（源码契约，防回退）', () => {
        const src = readFileSync('src/main.js', 'utf8');
        assert.ok(src.includes('backend.preferred_backend ==='), 'main.js 必须以属性形态消费 preferred_backend');
        assert.ok(!/backend\.preferred_backend\(\)/.test(src), 'main.js 不得出现 preferred_backend() 函数式调用');
    });
});