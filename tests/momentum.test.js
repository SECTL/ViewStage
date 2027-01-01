/**
 * 惯性移动 1:1 移植自 ViewPDF 的数值与接线契约测试。
 * 覆盖：常量/档位、速度采样与停顿判定、矢量钳制、帧率无关衰减、边界碰撞、双指分别采样。
 */
import { test, describe } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import {
    MOMENTUM_MAX_SPEED,
    MOMENTUM_FRICTION,
    momentum_friction_base,
    momentum_clamp_factor,
} from '../src/modules/gesture/momentum.js';

const MAIN = readFileSync('src/main.js', 'utf8');
const BB = readFileSync('src/modules/blackboard/blackboard.js', 'utf8');

/** 按大括号配对从源码抽取指定函数体并求值 */
function extractFn(src, name) {
    const sig = new RegExp(`function\\s+${name}\\s*\\(`);
    const m = sig.exec(src);
    assert.ok(m, `找不到函数 ${name}`);
    let i = src.indexOf('{', m.index);
    assert.ok(i >= 0);
    let depth = 0, inStr = null, escaped = false;
    for (; i < src.length; i++) {
        const c = src[i];
        if (inStr) {
            if (escaped) { escaped = false; continue; }
            if (c === '\\') { escaped = true; continue; }
            if (c === inStr) inStr = null;
            continue;
        }
        if (c === '"' || c === "'" || c === '`') { inStr = c; continue; }
        if (c === '{') depth++;
        else if (c === '}') {
            depth--;
            if (depth === 0) return src.slice(m.index, i + 1);
        }
    }
    throw new Error(`函数 ${name} 大括号未闭合`);
}

/** 抽取类方法并求值，返回可直接以 this 调用的函数 */
function extractMethod(src, method, ctx = {}) {
    const m = new RegExp(`^\\s{4}${method}\\s*\\(`, 'm').exec(src);
    assert.ok(m, `找不到方法 ${method}`);
    let i = src.indexOf('{', m.index);
    let depth = 0, inStr = null, escaped = false;
    for (; i < src.length; i++) {
        const c = src[i];
        if (inStr) {
            if (escaped) { escaped = false; continue; }
            if (c === '\\') { escaped = true; continue; }
            if (c === inStr) inStr = null;
            continue;
        }
        if (c === '"' || c === "'" || c === '`') { inStr = c; continue; }
        if (c === '{') depth++;
        else if (c === '}') {
            depth--;
            if (depth === 0) {
                const body = src.slice(m.index, i + 1).replace(/^\s+/, '');
                const deps = ['window', 'performance', 'requestAnimationFrame', 'momentum_friction_base', 'momentum_clamp_factor', 'MOMENTUM_MAX_SPEED'];
                return new Function(...deps, `return (function ${body})`)(...deps.map(k => ctx[k]));
            }
        }
    }
    throw new Error(`方法 ${method} 大括号未闭合`);
}

/** 构造主窗口惯性函数沙箱 */
function makeMainSandbox(drawConfig = {}) {
    let now = 1000;
    const rafQueue = [];
    const calls = { smooth: [], raf: 0, cancelSmooth: 0 };
    const state = {
        canvasX: 0, canvasY: 0, scale: 1, drawMode: 'move',
        _gestureVx: 0, _gestureVy: 0, _lastCanvasX: 0, _lastCanvasY: 0,
        _multiTouchActive: false, _lastMoveTime: null, _momentumLastTs: null,
        _momentumRaf: null, _pinchLast0: null, _pinchLast1: null,
        _pinchV0x: 0, _pinchV0y: 0, _pinchV1x: 0, _pinchV1y: 0,
    };
    const DRAW_CONFIG = { momentumEnabled: true, pinchMomentumEnabled: false, momentumLevel: 'normal', ...drawConfig };
    const env = {
        state,
        DRAW_CONFIG,
        window: { DRAW_CONFIG },
        performance: { now: () => now },
        requestAnimationFrame: (fn) => { calls.raf++; rafQueue.push(fn); return rafQueue.length; },
        cancelAnimationFrame: () => {},
        main_cancel_smooth_transform: () => { calls.cancelSmooth++; },
        main_cancel_momentum: () => {},
        main_update_move_bound: () => {},
        main_update_canvas_position: () => {},
        main_update_canvas_transform: () => {},
        main_wgpu_sync_view: () => {},
        main_update_canvas_transform_smooth: (x, y, s, d) => calls.smooth.push({ x, y, s, d }),
        MOMENTUM_MAX_SPEED,
        MOMENTUM_STOP_THRESHOLD: 0.5,
        momentum_friction_base,
        momentum_clamp_factor,
        advance: (ms) => { now += ms; },
        flushRaf: () => { const fn = rafQueue.shift(); if (fn) fn(); return !!fn; },
        calls,
    };
    const body = [
        'main_cancel_momentum', 'main_start_momentum', 'main_momentum_tick',
        'main_update_gesture_velocity', 'main_update_pinch_velocity',
    ].map(n => extractFn(MAIN, n)).join('\n');
    const factories = new Function(...Object.keys(env), `${body}\nreturn { main_cancel_momentum, main_start_momentum, main_momentum_tick, main_update_gesture_velocity, main_update_pinch_velocity };`);
    Object.assign(env, factories(...Object.values(env)));
    return env;
}

describe('惯性常量（1:1 ViewPDF motion.js）', () => {
    test('速度上限与四档衰减常数逐项一致', () => {
        assert.equal(MOMENTUM_MAX_SPEED, 60);
        assert.deepEqual(MOMENTUM_FRICTION, { slow: 0.90, normal: 0.94, fast: 0.96, ultra: 0.98 });
    });

    test('非法档位回退 normal', () => {
        assert.equal(momentum_friction_base('slow'), 0.90);
        assert.equal(momentum_friction_base('ultra'), 0.98);
        assert.equal(momentum_friction_base(undefined), 0.94);
        assert.equal(momentum_friction_base('bogus'), 0.94);
    });

    test('矢量钳制保持方向、只压速度', () => {
        assert.equal(momentum_clamp_factor(80, 60), 0.6);   // hypot=100 → 60/100
        assert.equal(momentum_clamp_factor(30, 40), 1);      // hypot=50 < 60
        assert.equal(momentum_clamp_factor(0, 120), 0.5);
    });
});

describe('主窗口速度采样（1:1 ViewPDF _dr_update_gesture_velocity / _dr_update_pinch_velocity）', () => {
    test('单指：dt 归一化 + alpha 0.5 EMA，与事件频率无关', () => {
        const s = makeMainSandbox();
        s.state._lastMoveTime = 1000;
        s.state.canvasX = 10; s.state._lastCanvasX = 0;
        s.advance(16.7);
        s.main_update_gesture_velocity();
        assert.ok(Math.abs(s.state._gestureVx - 5) < 1e-9); // 10 * (16.7/16.7) * 0.5
        assert.equal(s.state._lastCanvasX, 10);
        assert.equal(s.state._lastMoveTime, 1016.7);
    });

    test('单指：停顿 >200ms 旧速度作废', () => {
        const s = makeMainSandbox();
        s.state._lastMoveTime = 1000;
        s.state._gestureVx = 30;
        s.state.canvasX = 100;
        s.advance(201);
        s.main_update_gesture_velocity();
        assert.equal(s.state._gestureVx, 0);
        assert.equal(s.state._gestureVy, 0);
    });

    test('双指：分别取样再平均，纯缩放反向张开互相抵消', () => {
        const s = makeMainSandbox();
        s.state._lastMoveTime = 1000;
        s.state._pinchLast0 = { x: 100, y: 50 };
        s.state._pinchLast1 = { x: 200, y: 50 };
        s.advance(16.7);
        s.main_update_pinch_velocity({ x: 90, y: 50 }, { x: 210, y: 50 });
        assert.ok(Math.abs(s.state._gestureVx) < 1e-9);
        assert.ok(Math.abs(s.state._pinchV0x + 5) < 1e-9);
        assert.ok(Math.abs(s.state._pinchV1x - 5) < 1e-9);
    });

    test('双指：同向平移平均为平移速度，一指静止时为中心速度', () => {
        const s = makeMainSandbox();
        s.state._lastMoveTime = 1000;
        s.state._pinchLast0 = { x: 0, y: 0 };
        s.state._pinchLast1 = { x: 100, y: 0 };
        s.advance(16.7);
        s.main_update_pinch_velocity({ x: 6, y: 0 }, { x: 106, y: 0 });
        assert.ok(Math.abs(s.state._gestureVx - 3) < 1e-9); // 两指各 3 → 平均 3
        assert.ok(Math.abs(s.state._gestureVy) < 1e-9);
    });
});

describe('主窗口启动与逐帧（1:1 ViewPDF _dr_start_momentum / _dr_momentum_tick）', () => {
    test('开关关闭或停顿 >120ms 不启动惯性', () => {
        const off = makeMainSandbox({ momentumEnabled: false });
        off.state._gestureVx = 20;
        assert.equal(off.main_start_momentum('xy'), false);

        const s = makeMainSandbox();
        s.state._gestureVx = 20;
        s.state._lastMoveTime = 1000;
        s.advance(121);
        assert.equal(s.main_start_momentum('xy'), false);
        assert.equal(s.state._gestureVx, 0);
        assert.equal(s.calls.raf, 0);
    });

    test('双指门控：批注模式默认关闭，pinchMomentumEnabled 开启后放行', () => {
        const s = makeMainSandbox();
        s.state.drawMode = 'comment';
        s.state._multiTouchActive = true;
        s.state._gestureVx = 20;
        assert.equal(s.main_start_momentum('xy'), false);
        s.DRAW_CONFIG.pinchMomentumEnabled = true;
        assert.equal(s.main_start_momentum('xy'), true);
    });

    test('起步矢量钳制到 60 且保持方向', () => {
        const s = makeMainSandbox();
        s.state._gestureVx = 80;
        s.state._gestureVy = 60;
        assert.equal(s.main_start_momentum('xy'), true);
        assert.equal(s.state._gestureVx, 48);
        assert.equal(s.state._gestureVy, 36);
    });

    test('首帧按 16.7ms 参考帧长、0.94 指数衰减与 dt 缩放位移', () => {
        const s = makeMainSandbox();
        s.state._gestureVx = 40;
        s.state._gestureVy = 0;
        s.main_start_momentum('xy');
        s.flushRaf();
        assert.ok(Math.abs(s.state._gestureVx - 40 * 0.94) < 1e-9);
        assert.ok(Math.abs(s.state.canvasX - 40 * 0.94) < 1e-9);
        // 下一帧 dt=33.4ms → pow(0.94, 2)，step=2
        s.advance(33.4);
        s.flushRaf();
        assert.ok(Math.abs(s.state._gestureVx - 40 * Math.pow(0.94, 3)) < 1e-9);
        assert.ok(Math.abs(s.state.canvasX - (40 * 0.94 + 40 * Math.pow(0.94, 3) * 2)) < 1e-9);
    });

    test('momentumLevel 四档影响衰减，ultra 滑行最远', () => {
        const run = (level) => {
            const s = makeMainSandbox({ momentumLevel: level });
            s.state._gestureVx = 40;
            s.main_start_momentum('xy');
            s.flushRaf();
            return s.state.canvasX;
        };
        assert.equal(run('slow'), 40 * 0.90);
        assert.equal(run('normal'), 40 * 0.94);
        assert.equal(run('fast'), 40 * 0.96);
        assert.equal(run('ultra'), 40 * 0.98);
    });

    test('速度低于 0.5 停止并做 150ms 缓动收尾', () => {
        const s = makeMainSandbox();
        s.state._gestureVx = 0.4;
        s.main_start_momentum('xy');
        s.flushRaf();
        assert.equal(s.state._momentumRaf, null);
        assert.deepEqual(s.calls.smooth, [{ x: 0.376, y: 0, s: 1, d: 150 }]);
    });
});

describe('小黑板与源码接线契约', () => {
    test('主窗口与小黑板共用 momentum.js，旧自适应摩擦公式已移除', () => {
        assert.ok(MAIN.includes("from './modules/gesture/momentum.js'"));
        assert.ok(BB.includes("from '../gesture/momentum.js'"));
        assert.ok(!MAIN.includes('main_calc_adaptive_friction'));
        assert.ok(!BB.includes('0.85 - 0.20 * Math.exp'));
    });

    test('黑板惯性逐帧：帧率无关衰减 + 速度上限 + 四档速率', () => {
        const now = { t: 1000 };
        const raf = [];
        const smooth = [];
        const ctx = {
            _gesture_vx: 100, _gesture_vy: 0, _momentum_last_ts: null, _momentum_raf: 1,
            bb_state: { canvas_x: 0, canvas_y: 0, scale: 1, last_transform: { x: 0, y: 0, scale: 1 } },
            _update_move_bound: () => {}, _update_canvas_position: () => {},
            _sync_bb_transform: () => {},
            _sync_bb_transform_smooth: (x, y, s, d) => smooth.push({ x, y, s, d }),
            performance: { now: () => now.t },
            requestAnimationFrame: (fn) => { raf.push(fn); return raf.length; },
            window: { DRAW_CONFIG: { momentumLevel: 'normal' } },
            momentum_friction_base, momentum_clamp_factor, MOMENTUM_MAX_SPEED,
        };
        const _momentum_tick = extractMethod(BB, '_momentum_tick', ctx);
        _momentum_tick.call(ctx);
        // 100 先衰减到 94，再被每帧矢量钳制压回 60（ViewPDF 逐帧再钳一次），step=1
        assert.ok(Math.abs(ctx._gesture_vx - 60) < 1e-9);
        assert.ok(Math.abs(ctx.bb_state.canvas_x - 60) < 1e-9);
        assert.equal(raf.length, 1);
    });

    test('黑板速度采样：停顿 >200ms 归零 + dt 归一化', () => {
        let t = 1000;
        const ctx = {
            _gesture_vx: 0, _gesture_vy: 0, _last_canvas_x: 0, _last_canvas_y: 0, _last_move_time: 1000,
            bb_state: { canvas_x: 20, canvas_y: 0 },
            performance: { now: () => t },
        };
        const _update_bb_gesture_velocity = extractMethod(BB, '_update_bb_gesture_velocity', ctx);
        t += 16.7;
        _update_bb_gesture_velocity.call(ctx);
        assert.ok(Math.abs(ctx._gesture_vx - 10) < 1e-9);
        t += 201;
        _update_bb_gesture_velocity.call(ctx);
        assert.equal(ctx._gesture_vx, 0);
    });

    test('默认配置与 ViewPDF 一致：momentumEnabled 开、pinchMomentumEnabled 关、normal 档', () => {
        assert.ok(/momentumEnabled:\s*true,/.test(MAIN));
        assert.ok(/pinchMomentumEnabled:\s*false,/.test(MAIN));
        assert.ok(/momentumLevel:\s*'normal',/.test(MAIN));
    });
});

describe('设置项 / 配置 / 九语言闭环（1:1 ViewPDF）', () => {
    const SETTINGS_HTML = readFileSync('src/settings.html', 'utf8');
    const SETTINGS_JS = readFileSync('src/settings.js', 'utf8');
    const INIT_JS = readFileSync('src/init.js', 'utf8');
    const LIB_RS = readFileSync('src-tauri/src/lib.rs', 'utf8');
    const STUB = readFileSync('tools/ui-sweep/tauri-stub.js', 'utf8');
    const LOCALES = ['zh-CN', 'zh-TW', 'en-US', 'ja-JP', 'ko-KR', 'fr-FR', 'de-DE', 'es-ES', 'ru-RU'];
    const KEYS = ['momentum', 'momentumHint', 'pinchMomentum', 'pinchMomentumHint',
        'momentumLevel', 'momentumLevelHint', 'momentumLevelSlow',
        'momentumLevelNormal', 'momentumLevelFast', 'momentumLevelUltra'];

    test('设置面板含双指惯性开关与四档速率下拉', () => {
        assert.ok(SETTINGS_HTML.includes('id="momentumToggle"'));
        assert.ok(SETTINGS_HTML.includes('id="pinchMomentumToggle"'));
        assert.ok(SETTINGS_HTML.includes('id="momentumLevelSelect"'));
        for (const v of ['slow', 'normal', 'fast', 'ultra']) {
            assert.ok(SETTINGS_HTML.includes(`data-value="${v}"`));
        }
    });

    test('settings.js 回显与保存三键，init.js 回放三键', () => {
        assert.ok(SETTINGS_JS.includes('momentumEnabled !== undefined ? settings.momentumEnabled : true'));
        assert.ok(SETTINGS_JS.includes('momentumLevelOptions.querySelectorAll'));
        assert.ok(SETTINGS_JS.includes('settings_save_all_local({ momentumEnabled: value })'));
        assert.ok(SETTINGS_JS.includes('settings_save_all_local({ pinchMomentumEnabled: value })'));
        assert.ok(SETTINGS_JS.includes('settings_save_all_local({ momentumLevel: value })'));
        assert.ok(INIT_JS.includes('DRAW_CONFIG.pinchMomentumEnabled = !!settings.pinchMomentumEnabled'));
        assert.ok(INIT_JS.includes('DRAW_CONFIG.momentumLevel = settings.momentumLevel'));
    });

    test('Rust 默认配置、档位白名单与 ui-sweep 桩一致', () => {
        assert.ok(LIB_RS.includes('"momentumEnabled": true,'));
        assert.ok(LIB_RS.includes('"pinchMomentumEnabled": false,'));
        assert.ok(LIB_RS.includes('"momentumLevel": "normal",'));
        assert.ok(LIB_RS.includes('matches!(value.as_str(), Some("slow") | Some("normal") | Some("fast") | Some("ultra"))'));
        assert.ok(STUB.includes('momentumEnabled: true'));
        assert.ok(STUB.includes("pinchMomentumEnabled: false"));
        assert.ok(STUB.includes("momentumLevel: 'normal'"));
    });

    test('9 个语言的 10 个惯性文案键与 ViewPDF 1:1 一致', () => {
        for (const loc of LOCALES) {
            const ours = JSON.parse(readFileSync(`src/locales/${loc}.json`, 'utf8')).settings;
            const theirs = JSON.parse(readFileSync(`D:/code/tauri/ViewPDF/src/locales/${loc}.json`, 'utf8')).settings;
            for (const key of KEYS) {
                assert.equal(ours[key], theirs[key], `${loc}.settings.${key}`);
            }
        }
    });
});
