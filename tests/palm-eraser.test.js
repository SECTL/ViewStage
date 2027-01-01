/**
 * palm-eraser/palm-eraser.js — 手掌识别与手掌擦除会话单元测试
 */
import { test, describe, beforeEach } from 'node:test';
import assert from 'node:assert/strict';
import {
    PALM_CONFIG,
    reset_finger_baseline,
    is_palm_by_pointer,
    compute_palm_eraser_size_from_pointer,
    is_palm_by_touch_count,
    get_palm_center,
    is_palm_by_positions,
    get_palm_center_from_positions,
    PalmEraserSession,
} from '../src/modules/palm-eraser/palm-eraser.js';

beforeEach(() => reset_finger_baseline());

describe('PALM_CONFIG', () => {
    test('关键阈值与实现一致（手掌长边 70 / 面积 4200 / 学习上限 85×5000 / 倍数 1.8 / EMA 0.2）', () => {
        assert.equal(PALM_CONFIG.minPalmWidth, 70);
        assert.equal(PALM_CONFIG.minPalmArea, 4200);
        assert.equal(PALM_CONFIG.fingerLearnMax, 85);
        assert.equal(PALM_CONFIG.fingerLearnAreaMax, 5000);
        assert.equal(PALM_CONFIG.palmRatio, 1.8);
        assert.equal(PALM_CONFIG.fingerBaselineAlpha, 0.2);
        assert.equal(PALM_CONFIG.palmSizeMultiplier, 1.2);
        assert.equal(PALM_CONFIG.eraserSizeK, 1.0);
        assert.equal(PALM_CONFIG.fallbackTouchCount, 4);
        assert.equal(PALM_CONFIG.fallbackSpread, 300);
    });
});

describe('is_palm_by_pointer', () => {
    test('非触摸指针（鼠标/笔）直接判定非手掌', () => {
        assert.deepEqual(is_palm_by_pointer({ pointerType: 'mouse', width: 200, height: 200 }), { isPalm: false, width: 0, height: 0 });
        assert.deepEqual(is_palm_by_pointer({ pointerType: 'pen', width: 200, height: 200 }), { isPalm: false, width: 0, height: 0 });
    });

    test('触点为 0 或非法时安全判定非手掌', () => {
        assert.equal(is_palm_by_pointer({ width: 0, height: 100 }).isPalm, false);
        assert.equal(is_palm_by_pointer({ width: 100, height: 0 }).isPalm, false);
        assert.equal(is_palm_by_pointer({}).isPalm, false);
        assert.equal(is_palm_by_pointer(null).isPalm, false);
        assert.equal(is_palm_by_pointer({ width: 'abc', height: 'def' }).isPalm, false);
        assert.equal(is_palm_by_pointer({ width: -5, height: -5 }).isPalm, false);
    });

    test('无基准时保守判定：100×80 大手指不误判，130×100 明显超绝对下限才判手掌', () => {
        const r = is_palm_by_pointer({ width: 100, height: 80 });
        assert.equal(r.isPalm, false, '首次落下的大手指不应被当作手掌擦掉笔迹');
        const palm = is_palm_by_pointer({ width: 130, height: 100 });
        assert.equal(palm.isPalm, true, '130 ≥ 70×1.8=126 且面积 13000 ≥ 4200');
        assert.equal(palm.width, 130);
        assert.equal(palm.height, 100);
    });

    test('长边达到 70 但面积不足 4200 判定非手掌', () => {
        // 70×59 = 4130 < 4200
        assert.equal(is_palm_by_pointer({ width: 70, height: 59 }).isPalm, false);
    });

    test('面积足够但长边不足 70 判定非手掌', () => {
        // 65×65 = 4225 ≥ 4200，但长边 65 < 70
        assert.equal(is_palm_by_pointer({ width: 65, height: 65 }).isPalm, false);
    });

    test('触点长边 69（差 1px）判定非手掌', () => {
        // 69×60：长边 69 < 70，面积 4140 < 4200 → 双重不满足
        assert.equal(is_palm_by_pointer({ width: 69, height: 60 }).isPalm, false);
        // 建立细手指基准 40 后，69×80 长边 80 ≥ 70、面积 5520 ≥ 4200、80 ≥ 40×1.8 → 手掌（长边取 max）
        reset_finger_baseline();
        is_palm_by_pointer({ width: 40, height: 40 });
        assert.equal(is_palm_by_pointer({ width: 69, height: 80 }).isPalm, true);
    });

    test('小于学习上限的触点用于学习手指基准，不触发手掌', () => {
        const r = is_palm_by_pointer({ width: 30, height: 40 }); // 长边 40
        assert.equal(r.isPalm, false);
        // 基准已学为 40：60×80 长边 80、面积 4800 → 双门槛均满足，且 80 ≥ 40×1.8 → 手掌
        assert.equal(is_palm_by_pointer({ width: 60, height: 80 }).isPalm, true);
    });

    test('手指基准 EMA：首样本播种，随后 0.8/0.2 混合', () => {
        is_palm_by_pointer({ width: 50, height: 50 });  // 基准 = 50
        is_palm_by_pointer({ width: 40, height: 40 });  // 基准 = 50*0.8 + 40*0.2 = 48
        // 长边 80、面积 4800：bigEnough ✓；相对 48*1.8=86.4 → 80 < 86.4 → 非手掌并学习到 54.4
        assert.equal(is_palm_by_pointer({ width: 80, height: 60 }).isPalm, false);
        // 基准 54.4 → 阈值 97.92；长边 100 → 手掌
        assert.equal(is_palm_by_pointer({ width: 100, height: 60 }).isPalm, true);
    });

    test('基准 threshold 边界：dim >= baseline*1.8 判定手掌', () => {
        is_palm_by_pointer({ width: 50, height: 50 }); // 基准 50 → 阈值 90
        assert.equal(is_palm_by_pointer({ width: 89, height: 89 }).isPalm, false);
        assert.equal(is_palm_by_pointer({ width: 90, height: 90 }).isPalm, true);
    });

    test('手掌接触不会抬高手指基准（>=60 不参与学习）', () => {
        is_palm_by_pointer({ width: 50, height: 50 }); // 基准 50
        is_palm_by_pointer({ width: 200, height: 200 }); // 手掌，不应学习
        // 基准仍是 50：90×90 → 90 ≥ 90 → 手掌 ✓（若基准被抬高到 200 则非手掌）
        assert.equal(is_palm_by_pointer({ width: 90, height: 90 }).isPalm, true);
    });

    test('reset_finger_baseline 清空学习基准', () => {
        is_palm_by_pointer({ width: 50, height: 50 });
        reset_finger_baseline();
        assert.equal(is_palm_by_pointer({ width: 100, height: 80 }).isPalm, false, '清空后回到保守判定');
        assert.equal(is_palm_by_pointer({ width: 130, height: 100 }).isPalm, true);
    });

    test('高 DPI 大屏手指（80×60）建立基准后不误判，真手掌仍触发', () => {
        assert.equal(is_palm_by_pointer({ width: 80, height: 60 }).isPalm, false);
        assert.equal(is_palm_by_pointer({ width: 80, height: 60 }).isPalm, false);
        assert.equal(is_palm_by_pointer({ width: 85, height: 60 }).isPalm, false);
        assert.equal(is_palm_by_pointer({ width: 150, height: 110 }).isPalm, true);
    });

    test('接近手掌的大触点不参与基准学习，避免抬高阈值导致漏判', () => {
        is_palm_by_pointer({ width: 50, height: 50 }); // 基准 50 → 阈值 90
        assert.equal(is_palm_by_pointer({ width: 89, height: 89 }).isPalm, false);
        assert.equal(is_palm_by_pointer({ width: 90, height: 90 }).isPalm, true, '基准未被 89×89 抬高');
    });

    test('无 pointerType 且无宽高（裸对象）判定非手掌', () => {
        assert.equal(is_palm_by_pointer({}).isPalm, false);
    });
});

describe('compute_palm_eraser_size_from_pointer', () => {
    test('按长边 ×1.2 并钳制到 [40,150]', () => {
        assert.equal(compute_palm_eraser_size_from_pointer(100, 80), 120);
        assert.equal(compute_palm_eraser_size_from_pointer(50, 40), 60);
    });

    test('下限 40：小触点被钳到 40', () => {
        assert.equal(compute_palm_eraser_size_from_pointer(30, 30), 40);
        assert.equal(compute_palm_eraser_size_from_pointer(10, 20), 40);
    });

    test('上限 150：大触点被钳到 150', () => {
        assert.equal(compute_palm_eraser_size_from_pointer(200, 200), 150);
        assert.equal(compute_palm_eraser_size_from_pointer(200, 100), 150);
    });

    test('横竖取向取长边（max）', () => {
        assert.equal(compute_palm_eraser_size_from_pointer(80, 100), 120);
        assert.equal(compute_palm_eraser_size_from_pointer(100, 80), 120);
    });
});

describe('is_palm_by_positions / is_palm_by_touch_count', () => {
    test('少于 4 个触点不构成手掌', () => {
        const touches = [
            { clientX: 0, clientY: 0 }, { clientX: 1, clientY: 1 }, { clientX: 2, clientY: 2 },
        ];
        assert.equal(is_palm_by_touch_count(touches), false);
        assert.equal(is_palm_by_positions(touches), false);
    });

    test('4 个聚集触点（spread < 300）判定手掌', () => {
        const touches = [
            { clientX: 100, clientY: 100 }, { clientX: 120, clientY: 105 },
            { clientX: 110, clientY: 130 }, { clientX: 140, clientY: 120 },
        ];
        assert.equal(is_palm_by_touch_count(touches), true);
        assert.equal(is_palm_by_positions(touches), true);
    });

    test('4 个分散触点（spread ≥ 300）判定非手掌', () => {
        const touches = [
            { clientX: 0, clientY: 0 }, { clientX: 0, clientY: 400 },
            { clientX: 400, clientY: 0 }, { clientX: 400, clientY: 400 },
        ];
        assert.equal(is_palm_by_touch_count(touches), false);
    });

    test('自定义 spreadThreshold 生效', () => {
        const points = [
            { x: 0, y: 0 }, { x: 50, y: 0 }, { x: 0, y: 50 }, { x: 50, y: 50 },
        ];
        assert.equal(is_palm_by_positions(points, 'x', 'y', 60), true);
        assert.equal(is_palm_by_positions(points, 'x', 'y', 40), false);
    });

    test('key 缺省回退 x/y', () => {
        const points = [
            { x: 0, y: 0 }, { x: 10, y: 0 }, { x: 0, y: 10 }, { x: 10, y: 10 },
        ];
        assert.equal(is_palm_by_positions(points, 'clientX', 'clientY'), true, '缺失 key 时回退 x/y');
    });

    test('get_palm_center 按 clientX/clientY 平均', () => {
        assert.deepEqual(get_palm_center([
            { clientX: 0, clientY: 0 }, { clientX: 10, clientY: 20 },
            { clientX: 20, clientY: 40 }, { clientX: 30, clientY: 60 },
        ]), { x: 15, y: 30 });
    });

    test('get_palm_center 空数组返回 NaN（调用方保证非空）', () => {
        const c = get_palm_center([]);
        assert.ok(Number.isNaN(c.x) && Number.isNaN(c.y));
    });

    test('get_palm_center_from_positions 与 x/y 键', () => {
        assert.deepEqual(get_palm_center_from_positions([
            { x: 0, y: 0 }, { x: 10, y: 20 }, { x: 20, y: 40 }, { x: 30, y: 60 },
        ]), { x: 15, y: 30 });
        assert.deepEqual(get_palm_center_from_positions([
            { clientX: 0, clientY: 0 }, { clientX: 10, clientY: 20 },
            { clientX: 20, clientY: 40 }, { clientX: 30, clientY: 60 },
        ], 'clientX', 'clientY'), { x: 15, y: 30 });
    });
});

describe('PalmEraserSession', () => {
    function makeHost(overrides = {}) {
        const calls = [];
        return {
            calls,
            getCanvasRect: () => ({ left: 100, top: 50 }),
            getScale: () => 2,
            defaultEraserSize: 80,
            showHint: () => calls.push('showHint'),
            updateHint: (x, y, s) => calls.push({ name: 'updateHint', x, y, size: s }),
            hideHint: () => calls.push('hideHint'),
            saveStrokePoint: (fx, fy, tx, ty, p) => calls.push({ name: 'saveStrokePoint', fx, fy, tx, ty, p }),
            createCommand: (fx, fy, tx, ty) => calls.push({ name: 'createCommand', fx, fy, tx, ty }),
            submitStroke: async () => { calls.push('submitStroke'); },
            onSessionStart: (stroke, session) => calls.push({ name: 'sessionStart', stroke, session }),
            onSessionEnd: () => calls.push('sessionEnd'),
            ...overrides,
        };
    }

    test('start 将客户端坐标换算为画布坐标并构建擦除笔画', () => {
        const host = makeHost();
        const session = new PalmEraserSession(host);
        const stroke = session.start(200, 150, 60);
        // rect.left=100, scale=2 → inv=0.5 → lastX=(200-100)*0.5=50, lastY=(150-50)*0.5=50
        assert.deepEqual({ x: session.lastX, y: session.lastY }, { x: 50, y: 50 });
        assert.equal(stroke.type, 'erase');
        assert.equal(stroke.color, '#000000');
        assert.equal(stroke.lineWidth, 30); // 60 * 0.5
        assert.equal(stroke.eraserSize, 30);
        assert.equal(stroke.eraserSizeRaw, 60);
        assert.equal(stroke.eraserShape, 'square');
        assert.equal(stroke.eraserSpeedEnabled, false);
        assert.equal(stroke.scale, 2);
        assert.deepEqual(stroke.points, []);
        assert.deepEqual(stroke.bounds, { minX: Infinity, minY: Infinity, maxX: -Infinity, maxY: -Infinity });
        assert.deepEqual(stroke.variableWidths, []);
        assert.deepEqual(host.calls.map(c => c.name || c), ['showHint', 'updateHint', 'sessionStart']);
        const hint = host.calls.find(c => c.name === 'updateHint');
        assert.deepEqual([hint.x, hint.y, hint.size], [200, 150, 60]);
        const started = host.calls.find(c => c.name === 'sessionStart');
        assert.equal(started.stroke, stroke);
        assert.equal(started.session, session);
    });

    test('重复 start 返回 null 且不重置会话', () => {
        const host = makeHost();
        const session = new PalmEraserSession(host);
        session.start(200, 150, 60);
        const again = session.start(300, 300, 90);
        assert.equal(again, null);
        assert.equal(session.isErasing, true);
        assert.equal(session.palmEraserSize, 60, '尺寸不应被第二次 start 改变');
    });

    test('eraserWidth 缺省时回退 host.defaultEraserSize，再回退 60', () => {
        const host1 = makeHost();
        const s1 = new PalmEraserSession(host1);
        s1.start(0, 0, undefined);
        assert.equal(s1.palmEraserSize, 80);

        const host2 = makeHost({ defaultEraserSize: undefined });
        const s2 = new PalmEraserSession(host2);
        s2.start(0, 0, 0);
        assert.equal(s2.palmEraserSize, 60);
    });

    test('scale 为 0 时使用 0.001 下限避免除零', () => {
        const host = makeHost({ getScale: () => 0 });
        const session = new PalmEraserSession(host);
        const stroke = session.start(100, 50, 60);
        // inv = 1/0.001 = 1000 → lastX = (100-100)*1000 = 0
        assert.equal(session.lastX, 0);
        assert.equal(stroke.lineWidth, 60000);
        assert.equal(Number.isFinite(stroke.lineWidth), true);
    });

    test('update 在发生位移时提交笔画点（pressure=0.5）并推进 lastX/Y', () => {
        const host = makeHost();
        const session = new PalmEraserSession(host);
        session.start(200, 150, 60); // last = (50,50)
        host.calls.length = 0;
        session.update(210, 160); // → (55,55)
        const save = host.calls.find(c => c.name === 'saveStrokePoint');
        assert.ok(save);
        assert.deepEqual([save.fx, save.fy, save.tx, save.ty, save.p], [50, 50, 55, 55, 0.5]);
        assert.equal(session.lastX, 55);
        assert.equal(session.lastY, 55);
        assert.ok(host.calls.some(c => c.name === 'createCommand'));
        assert.ok(host.calls.some(c => c.name === 'updateHint'));
    });

    test('update 无位移时不提交点（悬停）', () => {
        const host = makeHost();
        const session = new PalmEraserSession(host);
        session.start(200, 150, 60);
        host.calls.length = 0;
        session.update(200, 150);
        assert.ok(!host.calls.some(c => c.name === 'saveStrokePoint'));
        assert.ok(host.calls.some(c => c.name === 'updateHint'));
    });

    test('未开始时 update/end 为空操作', async () => {
        const host = makeHost();
        const session = new PalmEraserSession(host);
        session.update(10, 10);
        await session.end();
        assert.deepEqual(host.calls, []);
        assert.equal(session.isErasing, false);
    });

    test('end 提交笔画并在 finally 中触发 onSessionEnd', async () => {
        const host = makeHost();
        const session = new PalmEraserSession(host);
        session.start(200, 150, 60);
        host.calls.length = 0;
        await session.end();
        assert.deepEqual(host.calls, ['hideHint', 'submitStroke', 'sessionEnd']);
        assert.equal(session.isErasing, false);
    });

    test('submitStroke 抛错时被捕获且 onSessionEnd 仍触发（不中断擦除会话收尾）', async () => {
        const host = makeHost({ submitStroke: async () => { throw new Error('submit failed'); } });
        const session = new PalmEraserSession(host);
        session.start(200, 150, 60);
        host.calls.length = 0;
        const originalError = console.error;
        console.error = () => {};
        try {
            await session.end();
        } finally {
            console.error = originalError;
        }
        assert.ok(host.calls.includes('sessionEnd'), 'finally 必须触发 onSessionEnd');
    });

    test('可选 host 回调缺失时安全运行', async () => {
        const host = {
            getCanvasRect: () => ({ left: 0, top: 0 }),
            getScale: () => 1,
            saveStrokePoint: () => {},
            submitStroke: async () => {},
        };
        const session = new PalmEraserSession(host);
        const stroke = session.start(10, 10, 50);
        assert.ok(stroke);
        session.update(20, 20);
        await session.end();
        assert.equal(session.isErasing, false);
    });

    test('start 记录 sourceIds，getSourceCenter 只取触发手掌的触点中心并复用对象', () => {
        const host = makeHost();
        const session = new PalmEraserSession(host);
        session.start(200, 150, 60, [7, 8]);
        assert.deepEqual([...session.sourceIds], [7, 8]);
        const events = [
            { id: 7, position: { x: 100, y: 200 } },
            { id: 99, position: { x: 900, y: 900 } }, // 非手掌触点（如另一只手的笔）
            { id: 8, position: { x: 200, y: 300 } },
        ];
        const c1 = session.getSourceCenter(events);
        assert.deepEqual({ x: c1.x, y: c1.y }, { x: 150, y: 250 });
        assert.equal(session.getSourceCenter(events), c1, '复用中心对象，避免每帧 GC');
    });

    test('仅触发手掌的源触点全部离场才结束，非源触点抬起或离场不影响', () => {
        const host = makeHost();
        const session = new PalmEraserSession(host);
        session.start(200, 150, 60, [7, 8]);
        assert.equal(session.hasActiveSource([7, 8, 99]), true);
        assert.equal(session.hasActiveSource([8, 99]), true, '一指抬起但手掌仍压在屏上');
        assert.equal(session.hasActiveSource([99]), false, '源触点全部离场');
        assert.equal(session.getSourceCenter([{ id: 99, position: { x: 0, y: 0 } }]), null);
    });

    test('未指定 sourceIds 时兼容旧调用', () => {
        const host = makeHost();
        const session = new PalmEraserSession(host);
        session.start(200, 150, 60);
        assert.equal(session.sourceIds, null);
        assert.equal(session.hasActiveSource([]), true);
        assert.equal(session.getSourceCenter([{ id: 1, position: { x: 0, y: 0 } }]), null);
    });

    test('end 清空 sourceIds', async () => {
        const host = makeHost();
        const session = new PalmEraserSession(host);
        session.start(200, 150, 60, [7]);
        await session.end();
        assert.equal(session.sourceIds, null);
    });

    test('getStableCenter 锁定锚点触点，部分手指脱离或移动不改变擦除中心', () => {
        const host = makeHost();
        const session = new PalmEraserSession(host);
        session.start(200, 150, 60, [7, 8, 9]);
        const evs = [
            { id: 7, position: { x: 200, y: 150 } },
            { id: 8, position: { x: 400, y: 350 } },
            { id: 9, position: { x: 600, y: 550 } },
        ];
        const c0 = session.getStableCenter(evs);
        assert.deepEqual({ x: c0.x, y: c0.y }, { x: 200, y: 150 });
        assert.equal(session.anchorId, 7, '选择离初始中心最近的触点作为锚点');

        // 其余手指脱离，锚点仍在 → 中心保持不动，不因分母变化跳变
        const c1 = session.getStableCenter([evs[0]]);
        assert.deepEqual({ x: c1.x, y: c1.y }, { x: 200, y: 150 });

        // 锚点自身移动 → 中心平滑跟随
        evs[0].position.x = 240;
        evs[0].position.y = 190;
        const c2 = session.getStableCenter(evs);
        assert.deepEqual({ x: c2.x, y: c2.y }, { x: 240, y: 190 });
        assert.equal(session.getStableCenter(evs), c2, '复用中心对象，避免每帧 GC');
    });

    test('锚点离场时切换至最近源触点且跳过跨点擦除线段', () => {
        const host = makeHost();
        const session = new PalmEraserSession(host);
        session.start(200, 150, 60, [7, 8, 9]);
        const anchor = { id: 7, position: { x: 200, y: 150 } };
        const near = { id: 8, position: { x: 230, y: 160 } };
        const far = { id: 9, position: { x: 800, y: 900 } };
        session.getStableCenter([anchor, near, far]);
        host.calls.length = 0;

        const c1 = session.getStableCenter([near, far]);
        assert.equal(session.anchorId, 8, '切换到离当前擦除位置最近的源触点');
        assert.deepEqual({ x: c1.x, y: c1.y }, { x: 230, y: 160 });
        session.update(c1.x, c1.y);
        assert.deepEqual({ x: session.lastX, y: session.lastY }, { x: 65, y: 55 });
        assert.ok(!host.calls.some(c => c.name === 'saveStrokePoint'), '切换瞬间不拉出跨点斜线');
        assert.ok(!host.calls.some(c => c.name === 'createCommand'));
        assert.ok(host.calls.some(c => c.name === 'updateHint'), '提示圈仍跟随新锚点');

        // 后续正常移动从新锚点起算
        host.calls.length = 0;
        near.position.x = 250;
        near.position.y = 180;
        const c2 = session.getStableCenter([near, far]);
        session.update(c2.x, c2.y);
        const save = host.calls.find(c => c.name === 'saveStrokePoint');
        assert.ok(save);
        assert.deepEqual([save.fx, save.fy, save.tx, save.ty], [65, 55, 75, 65]);
    });

    test('无源触点时 getStableCenter 返回 null，end 重置锚点状态', async () => {
        const host = makeHost();
        const session = new PalmEraserSession(host);
        session.start(200, 150, 60, [7]);
        session.getStableCenter([{ id: 7, position: { x: 200, y: 150 } }]);
        assert.equal(session.getStableCenter([{ id: 99, position: { x: 0, y: 0 } }]), null);
        await session.end();
        assert.equal(session.anchorId, null);
        assert.equal(session._skipNextSegment, false);
    });
});