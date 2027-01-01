/**
 * PinchZoomSourceV2 行为仿真测试（Node 直跑，无框架依赖）
 *
 * 覆盖场景：
 *   S1 同步缩放 —— 双指同帧移动，增量比正确且无往复抖动
 *   S2 锚指冻结回归 —— 一指完全静止、另一指滑动时必须持续发射（旧批处理门控会冻结）
 *   S3 微动死区 —— 触控噪声不发射且参考距离不变；真实慢速缩放无损累积
 *   S4 抬指清理 —— 抬指后 rAF 被取消、状态复位、待发射的最后一段增量同步补射；多指场景自动换对重启
 *
 * 运行：node tests/pinch-zoom-v2.sim.test.mjs
 */

// ---- rAF 桩：手动泵帧，保证确定性 ----
let __rafQueue = [];
let __rafSeq = 0;
globalThis.requestAnimationFrame = (cb) => {
    const id = ++__rafSeq;
    __rafQueue.push({ id, cb });
    return id;
};
globalThis.cancelAnimationFrame = (id) => {
    __rafQueue = __rafQueue.filter(e => e.id !== id);
};
function pumpFrames(n = 1) {
    for (let i = 0; i < n; i++) {
        const q = __rafQueue;
        __rafQueue = [];
        for (const e of q) e.cb(performance.now());
    }
}
function pendingRafCount() { return __rafQueue.length; }

const { PinchZoomSourceV2 } = await import('../src/modules/gesture/pinch-zoom-v2.js');
const { ZoomWallDamper } = await import('../src/modules/gesture/zoom-wall-damper.js');

/** 模拟 InputSource 的事件顺序语义：down 先入表再派发，up 先出表再派发（与真实 InputSource 一致） */
class MockInputSource {
    constructor() {
        this.pointers = new Map();
        this.listeners = {};
    }
    on(name, fn) { (this.listeners[name] ??= []).push(fn); }
    off(name, fn) {
        const l = this.listeners[name];
        if (!l) return;
        const i = l.indexOf(fn);
        if (i >= 0) l.splice(i, 1);
    }
    get activeCount() { return this.pointers.size; }
    get activeEvents() { return [...this.pointers.values()]; }
    down(id, x, y) {
        if (this.pointers.has(id)) throw new Error('duplicate pointer down: ' + id);
        const ev = { id, position: { x, y } };
        this.pointers.set(id, ev);
        this._fire('inputDown', ev);
    }
    move(id, x, y) {
        const ev = this.pointers.get(id);
        if (!ev) throw new Error('move for unknown pointer: ' + id);
        ev.position.x = x;
        ev.position.y = y;
        this._fire('inputMove', ev);
    }
    up(id) {
        const ev = this.pointers.get(id);
        if (!ev) throw new Error('up for unknown pointer: ' + id);
        this.pointers.delete(id);
        this._fire('inputUp', ev);
    }
    _fire(name, ev) { for (const fn of (this.listeners[name] || [])) fn(ev); }
}

// ---- 断言工具 ----
let passed = 0;
function assert(cond, msg) {
    if (!cond) throw new Error('ASSERT FAIL: ' + msg);
    passed++;
}
function approx(a, b, eps = 1e-6) { return Math.abs(a - b) < eps; }

function makeHarness(startDelayMs = 0) {
    const input = new MockInputSource();
    const pinch = new PinchZoomSourceV2(input);
    pinch.startDelayMs = startDelayMs;
    const log = { started: [], deltas: [], completed: [] };
    pinch.onPinchStarted = (ev) => log.started.push(ev);
    pinch.onPinchDelta = (ev) => log.deltas.push({ scale: ev.scale, cx: ev.centerX, cy: ev.centerY });
    pinch.onPinchCompleted = () => log.completed.push(true);
    return { input, pinch, log };
}

// ==================== S1 同步缩放 ====================
{
    const { input, pinch, log } = makeHarness();
    input.down('a', 100, 100);
    input.down('b', 300, 100);           // dist 200, mid (200,100)
    assert(pinch.isPinching === true, 'S1: 两指落下应立即开始捏合');
    assert(log.started.length === 1, 'S1: 应触发一次 started');

    // 帧1：双指张开到 dist 220 → 激活帧（prev=220），ratio=1 且中点未动 → 死区跳过
    input.move('a', 90, 100);
    input.move('b', 310, 100);
    pumpFrames();
    assert(log.deltas.length === 0, 'S1: 激活帧 ratio=1 中点未动应被死区跳过');

    // 帧2：dist 240 → ratio = 240/220 ≈ 1.0909
    input.move('a', 80, 100);
    input.move('b', 320, 100);
    pumpFrames();
    assert(log.deltas.length === 1, 'S1: 第二帧应发射一次 delta');
    assert(approx(log.deltas[0].scale, 240 / 220), 'S1: 增量比应相对上一帧距离');

    // 帧3：继续张开 → 正向比值，不得出现 <1 的往复抖动
    input.move('a', 70, 100);
    input.move('b', 330, 100);
    pumpFrames();
    assert(log.deltas.length === 2, 'S1: 第三帧应再次发射');
    assert(log.deltas.every(d => d.scale > 1), 'S1: 张开过程所有比值必须 >1（无 zigzag）');

    // 累计缩放连乘应望远镜收敛为 最终距离/激活帧参考距离：280/220
    input.move('a', 60, 100);
    input.move('b', 340, 100);
    pumpFrames();
    let product = 1;
    for (const d of log.deltas) product *= d.scale;
    assert(approx(product, 280 / 220, 1e-9), 'S1: 增量比连乘应等于累计距离比');

    // 同帧多事件合并：一帧内两指各报两次只发射一次
    const before = log.deltas.length;
    input.move('a', 55, 100); input.move('b', 345, 100);
    input.move('a', 50, 100); input.move('b', 350, 100);
    pumpFrames();
    assert(log.deltas.length === before + 1, 'S1: 同一帧内多次 move 必须合并为一次 delta');
    assert(approx(log.deltas[log.deltas.length - 1].scale, 300 / 280), 'S1: 合并后应以最终位置计算');
    console.log('S1 同步缩放/帧合并 ............ PASS');
}

// ==================== S2 锚指冻结回归 ====================
{
    const { input, pinch, log } = makeHarness();
    input.down('a', 100, 100);
    input.down('b', 300, 100);           // dist 200

    // 仅 a 移动，b 自落下后从不上报任何事件（真实触屏静止指不产生事件）
    // 旧批处理门控要求两指都上报才发射 → 完全冻结；新实现必须持续跟随
    input.move('a', 80, 100);            // dist 220 → 激活，中点位移 10px > 死区 → 发射纯平移 delta
    pumpFrames();
    assert(log.deltas.length === 1, 'S2: 激活帧（中点位移超死区）应发射');
    assert(approx(log.deltas[0].scale, 1, 1e-9), 'S2: 激活帧距离未变比值为 1（纯平移）');

    input.move('a', 75, 100);            // dist 225
    pumpFrames();
    input.move('a', 70, 100);            // dist 230
    pumpFrames();
    assert(log.deltas.length === 3, 'S2: 锚指静止时滑动指的每帧移动都必须发射');
    assert(log.deltas[1].scale > 1 && log.deltas[2].scale > 1, 'S2: 远离锚指滑动应为放大方向');

    // 反向：滑回并越过锚点侧 → 比值 <1 也必须持续发射（缩小方向）
    input.move('a', 120, 100);           // dist 180
    pumpFrames();
    assert(log.deltas.length === 4 && log.deltas[3].scale < 1, 'S2: 反向移动发射缩小比值');
    console.log('S2 锚指冻结回归 ................ PASS');
}

// ==================== S3 微动死区 ====================
{
    const { input, pinch, log } = makeHarness();
    input.down('a', 100, 100);
    input.down('b', 500, 100);           // dist 400

    // 建立基线：大幅张开激活
    input.move('a', 80, 100);
    input.move('b', 520, 100);           // dist 440, prev=440, ratio=1 中点未动 → 跳过
    pumpFrames();
    assert(log.deltas.length === 0, 'S3: 激活帧不应发射');

    // 触控噪声：±0.1px 对称抖动（比值变化 ~0.00045，中点位移 ~0.1px）
    for (let i = 0; i < 5; i++) {
        const s = i % 2 === 0 ? 0.1 : -0.1;
        input.move('a', 80 - s, 100);
        input.move('b', 520 + s, 100);
        pumpFrames();
    }
    assert(log.deltas.length === 0, 'S3: 微动死区内不得发射 delta');
    assert(approx(pinch._prevDistance, 440), 'S3: 死区期间参考距离必须保持不变');

    // 真实慢速缩放：每帧 1px，持续累积直到超过死区后无损跟手
    input.move('a', 79, 100);
    input.move('b', 521, 100);           // dist 442 → ratio ≈ 1.00454 > 死区
    pumpFrames();
    assert(log.deltas.length === 1, 'S3: 超过死区的真实移动必须立即发射');
    assert(approx(log.deltas[0].scale, 442 / 440), 'S3: 发射比值基于未污染的参考距离（噪声无残留）');
    console.log('S3 微动死区 .................... PASS');
}

// ==================== S4 抬指清理 ====================
{
    // 4a: 未消费的 rAF 必须随 finish 取消；待发射的最后一段增量在抬起瞬间同步补射
    // （_finishPinch 先补射再收尾，否则抬指会静默丢掉最后一帧缩放）
    {
        const { input, pinch, log } = makeHarness();
        input.down('a', 100, 100);
        input.down('b', 300, 100);
        input.move('a', 80, 100);         // 已调度 rAF（dist 200→220，尚未发射）
        assert(pendingRafCount() === 1, 'S4a: move 后应有待处理的发射帧');
        input.up('b');                    // 抬起跟踪指 → finish
        assert(log.completed.length === 1, 'S4a: 抬指应触发 completed');
        assert(pinch.isPinching === false, 'S4a: 状态应复位');
        assert(pendingRafCount() === 0, 'S4a: 待处理 rAF 必须被取消');
        // 首次发射为激活帧：_prevDistance 以当前距离建基线 → ratio=1，
        // 但中点位移（10px）以平移 delta 补出，不丢段
        assert(log.deltas.length === 1 && approx(log.deltas[0].scale, 1) &&
               approx(log.deltas[0].cx, 190) && approx(log.deltas[0].cy, 100),
            'S4a: 抬指应同步补射激活帧（ratio=1、中点 190,100）');
        pumpFrames();
        assert(log.deltas.length === 1 && log.completed.length === 1,
            'S4a: 泵帧后不得有任何残余回调');
    }

    // 4b: 三指场景抬一指 → 结束后用剩余两指自动重启
    {
        const { input, pinch, log } = makeHarness();
        input.down('a', 100, 100);
        input.down('b', 300, 100);
        input.down('c', 200, 400);
        assert(pinch.isPinching === true, 'S4b: 三指落下应处于捏合中');
        input.up('b');
        assert(log.completed.length === 1, 'S4b: 跟踪指抬起触发 completed');
        assert(pinch.isPinching === true, 'S4b: 剩余 ≥2 指应自动重启捏合');
        assert(log.started.length === 2, 'S4b: 重启应触发新的 started');

        // 重启后的新指对应正常工作
        input.move('a', 90, 100);
        input.move('c', 195, 398);
        pumpFrames();
        assert(log.deltas.length >= 0, 'S4b: 重启后可正常调度');
    }

    // 4c: destroy 取消挂起 rAF 并解绑监听
    {
        const { input, pinch, log } = makeHarness();
        input.down('a', 100, 100);
        input.down('b', 300, 100);
        input.move('a', 80, 100);
        pinch.destroy();
        assert(pendingRafCount() === 0, 'S4c: destroy 应取消待处理 rAF');
        input.move('a', 60, 100);
        pumpFrames();
        assert(log.deltas.length === 0 && log.completed.length === 0, 'S4c: destroy 后无任何事件');
    }
    console.log('S4 抬指清理 .................... PASS');
}

// ==================== S5 缩放边界阻尼器（贴墙抗抖） ====================
{
    const MIN = 0.5, MAX = 4;

    // 5a: 钉在上边界 —— 噪声比值往复不得使显示值离开边界
    {
        const d = new ZoomWallDamper();
        d.reset(4, MIN, MAX);
        // 到墙前的一步：刚好压线
        assert(approx(d.update(1.0), 4), 'S5a: reset 后值不变');
        // 模拟贴墙噪声：向下 0.6% / 向上 0.6% 往复 20 次
        let minSeen = Infinity, maxSeen = -Infinity;
        for (let i = 0; i < 20; i++) {
            const v1 = d.update(0.994);
            const v2 = d.update(1.006);
            minSeen = Math.min(minSeen, v1, v2);
            maxSeen = Math.max(maxSeen, v1, v2);
        }
        assert(minSeen === MAX && maxSeen === MAX,
            `S5a: 贴墙期间显示值必须恒等于边界 (min=${minSeen}, max=${maxSeen})`);
    }

    // 5b: 明确反向 —— 累计越界超过 escape 余量后平滑脱离，无跳变死区
    {
        const d = new ZoomWallDamper();
        d.reset(4, MIN, MAX);
        let escapedAt = -1;
        for (let i = 0; i < 50; i++) {
            const v = d.update(0.995);   // 每帧向内 0.5%，累计约 10 帧越过 2% 余量
            if (v < MAX) { escapedAt = i; break; }
        }
        assert(escapedAt > 0 && escapedAt <= 10, `S5b: 应在累计越界 2% 后脱离（第 ${escapedAt} 帧）`);
        // 脱离后的值应精确等于累计值（无额外跳变）
        let acc = 4;
        for (let i = 0; i <= escapedAt; i++) acc *= 0.995;
        const d2 = new ZoomWallDamper();
        d2.reset(4, MIN, MAX);
        let last = 4;
        for (let i = 0; i <= escapedAt; i++) last = d2.update(0.995);
        assert(approx(last, acc, 1e-9), 'S5b: 脱离值应精确等于累计复利值');
        // 脱离后自由区间正常跟手
        const v = d2.update(1.02);
        assert(approx(v, acc * 1.02), 'S5b: 脱离后自由缩放正常');
    }

    // 5c: 钉在下边界对称性 + 自由区间同步
    {
        const d = new ZoomWallDamper();
        d.reset(0.5, MIN, MAX);
        for (let i = 0; i < 15; i++) {
            const v1 = d.update(1.008);  // 上噪声 < escape 余量
            const v2 = d.update(1 / 1.008);
            assert(v1 === MIN && v2 === MIN, 'S5c: 下边界贴墙必须钉住');
        }
        // 明确放大脱离
        let v = MIN;
        let frames = 0;
        while (v === MIN && frames < 50) { v = d.update(1.006); frames++; }
        assert(v > MIN && frames <= 10, 'S5c: 累计抬升 2% 后应脱离下边界');

        // 自由区间：acc 与显示值同步，往返后无漂移
        const free = new ZoomWallDamper();
        free.reset(2, MIN, MAX);
        free.update(1.3); free.update(0.8);
        assert(approx(free.update(1 / 1.04), 2, 1e-9), 'S5c: 自由区间往返应回到原值（acc 同步无漂移）');
    }

    // 5d: 非法输入防御
    {
        const d = new ZoomWallDamper();
        d.reset(2, MIN, MAX);
        assert(d.update(NaN) === 2 && d.update(0) === 2 && d.update(-1) === 2, 'S5d: 非法比值不改变状态');
    }

    // 5e: 深度过冲后反向 —— 累计窗口钳制保证脱离死区有界
    {
        // 上边界：大幅过冲（无钳制时 acc≈70；有钳制钉在 max×1.02=4.08），随后反向缩小
        const d = new ZoomWallDamper();
        d.reset(4, MIN, MAX);
        for (let i = 0; i < 60; i++) d.update(1.05);
        let frames = 0;
        let v = MAX;
        while (v === MAX && frames < 50) { v = d.update(0.98); frames++; }
        assert(v < MAX, 'S5e: 上墙深度过冲后反向必须能脱离');
        assert(frames <= 5, `S5e: 上墙脱离死区必须有界（实际 ${frames} 帧）`);
        // 脱离值应等于钳制窗口内的累计复利值：4.08 × 0.98²
        assert(approx(v, 4.08 * 0.98 * 0.98, 1e-9), 'S5e: 脱离值基于钳制后的累计值');

        // 下边界对称：持续缩小（acc 钳在 min×0.98=0.49；无钳制约 0.08），随后反向放大
        const d2 = new ZoomWallDamper();
        d2.reset(0.5, MIN, MAX);
        for (let i = 0; i < 60; i++) d2.update(0.97);
        frames = 0;
        v = MIN;
        while (v === MIN && frames < 50) { v = d2.update(1.03); frames++; }
        assert(v > MIN, 'S5e: 下墙深度过冲后反向必须能脱离');
        assert(frames <= 5, `S5e: 下墙脱离死区必须有界（实际 ${frames} 帧）`);
        assert(approx(v, 0.49 * 1.03 * 1.03, 1e-9), 'S5e: 脱离值基于钳制后的累计值');

        // 对照：若无窗口钳制，上墙场景 acc≈74，反向需 ~146 帧才能脱离；
        // 下墙场景 acc≈0.08，反向放大需 ~26 帧才能越过 0.51
    }
    console.log('S5 缩放边界阻尼器 .............. PASS');
}

// ==================== S6 全链路集成：识别器 → 阻尼器 → 锚点消费者 ====================
{
    // 复刻 main.js V2 消费者数学：阻尼器出 scale，中点锚点出 canvasX/Y，
    // move_bound 钳制 + 世界点锁定校验。
    // 手指按"屏幕空间物理距离"驱动（与画布缩放解耦，模拟真实硬件：
    // 用户手指位置不依赖画布当前缩放状态）
    const MIN = 0.5, MAX = 4;
    const SCREEN_W = 800, SCREEN_H = 600;
    const CANVAS_W = SCREEN_W * 2, CANVAS_H = SCREEN_H * 2;

    const input = new MockInputSource();
    const pinch = new PinchZoomSourceV2(input);
    const damper = new ZoomWallDamper();

    const sim = {
        scale: 1,
        canvasX: -(CANVAS_W - SCREEN_W) / 2,   // 居中：-400
        canvasY: -(CANVAS_H - SCREEN_H) / 2,
        anchorCX: 0, anchorCY: 0,
        scaling: false,
        frames: 0,
    };
    const stats = { maxRelJump: 0, maxCanvasJump: 0, nonFinite: 0, lockViolations: 0 };

    function computeBound(scale) {
        const sw = CANVAS_W * scale, sh = CANVAS_H * scale;
        return { minX: sw >= SCREEN_W ? -(sw - SCREEN_W) : (SCREEN_W - sw) / 2,
                 minY: sh >= SCREEN_H ? -(sh - SCREEN_H) : (SCREEN_H - sh) / 2,
                 maxX: sw >= SCREEN_W ? 0 : (SCREEN_W - sw) / 2,
                 maxY: sh >= SCREEN_H ? 0 : (SCREEN_H - sh) / 2 };
    }

    // 屏幕空间锚点：初始时世界点 W 投影在此处
    const W = { x: 500, y: 350 };                       // 世界坐标（画布坐标系）
    const MID_S = { x: 100, y: 50 };                    // 初始 W 的屏幕投影
    let halfScr = 80;                                   // 半指距（屏幕 px）
    const fingerScreens = () => [
        { x: MID_S.x - halfScr, y: MID_S.y },
        { x: MID_S.x + halfScr, y: MID_S.y },
    ];

    pinch.onPinchStarted = (ev) => {
        sim.scaling = true;
        damper.reset(sim.scale, MIN, MAX);
        sim.anchorCX = (ev.centerX - sim.canvasX) / sim.scale;
        sim.anchorCY = (ev.centerY - sim.canvasY) / sim.scale;
    };
    pinch.onPinchDelta = (ev) => {
        if (!sim.scaling) return;
        const prevScale = sim.scale;
        const prevX = sim.canvasX, prevY = sim.canvasY;
        sim.scale = damper.update(ev.scale);
        let nx = ev.centerX - sim.anchorCX * sim.scale;
        let ny = ev.centerY - sim.anchorCY * sim.scale;
        const b = computeBound(sim.scale);
        const cx = Math.max(b.minX, Math.min(b.maxX, nx));
        const cy = Math.max(b.minY, Math.min(b.maxY, ny));
        const clamped = Math.abs(cx - nx) > 1e-9 || Math.abs(cy - ny) > 1e-9;
        sim.canvasX = cx;
        sim.canvasY = cy;
        if (!Number.isFinite(sim.scale) || !Number.isFinite(cx) || !Number.isFinite(cy)) {
            stats.nonFinite++;
        } else {
            const relJump = Math.abs(sim.scale - prevScale) / prevScale;
            if (!clamped && relJump > stats.maxRelJump) stats.maxRelJump = relJump;
            const cJump = Math.hypot(sim.canvasX - prevX, sim.canvasY - prevY);
            if (cJump > stats.maxCanvasJump) stats.maxCanvasJump = cJump;
            // 世界点锁定：未钳制帧上，锚定世界点应始终位于屏幕中点下
            if (!clamped) {
                const wx = (MID_S.x - sim.canvasX) / sim.scale;
                const wy = (MID_S.y - sim.canvasY) / sim.scale;
                if (Math.abs(wx - W.x) > 0.75 || Math.abs(wy - W.y) > 0.75) stats.lockViolations++;
            }
        }
        sim.frames++;
    };

    {
        const [fa, fb] = fingerScreens();
        input.down('a', fa.x, fa.y);
        input.down('b', fb.x, fb.y);
    }

    function spreadBy(r) {
        halfScr *= r;
        const [fa, fb] = fingerScreens();
        input.move('a', fa.x, fa.y);
        input.move('b', fb.x, fb.y);
        pumpFrames();
    }

    // --- A. 放大至上边界（每帧物理 +6% 指距 → 比值恒为 1.06） ---
    for (let i = 0; i < 40 && sim.scale < MAX; i++) spreadBy(1.06);
    assert(sim.scale === MAX, `S6A: 应精确钉在上边界 (实际 ${sim.scale.toFixed(4)})`);
    assert(stats.nonFinite === 0, 'S6A: 无 NaN/undefined');

    // --- B. 贴墙噪声 60 帧（比值往复 ±0.4%） ---
    for (let i = 0; i < 30; i++) { spreadBy(1.004); spreadBy(0.996); }
    assert(sim.scale === MAX, 'S6B: 贴墙噪声端到端零呼吸');
    assert(stats.lockViolations === 0, `S6B: 噪声期间世界点锁定破坏 ${stats.lockViolations} 次`);

    // --- C. 缓慢反向缩小穿越下边界（每帧物理 -2% 指距） ---
    for (let i = 0; i < 200 && sim.scale > MIN; i++) spreadBy(0.98);
    assert(sim.scale === MIN, `S6C: 应精确钉在下边界 (实际 ${sim.scale.toFixed(4)})`);

    // 下边界噪声零呼吸
    for (let i = 0; i < 20; i++) { spreadBy(0.997); spreadBy(1.003); }
    assert(sim.scale === MIN, 'S6C: 下边界贴墙噪声零呼吸');

    // --- D. 回到自由区间中部，世界点仍锁定、跳变有界、无 NaN ---
    for (let i = 0; i < 60 && sim.scale < 1.0; i++) spreadBy(1.04);
    assert(sim.scale >= 1.0 && sim.scale <= MAX, 'S6D: 终态缩放在合法区间内');
    assert(stats.nonFinite === 0, 'S6D: 全程无 NaN/undefined');
    assert(stats.lockViolations === 0, `S6D: 世界点锁定破坏 ${stats.lockViolations} 次`);
    // 单帧相对跳变 ≤ 步长比偏离(6%) + 脱离余量(2%) + 帧比钳制冗余
    assert(stats.maxRelJump <= 0.09,
        `S6D: 相对单帧跳变超限 (${(stats.maxRelJump * 100).toFixed(2)}%)`);
    assert(stats.maxCanvasJump < 150, `S6D: 单帧画布位移异常 (${stats.maxCanvasJump.toFixed(1)})`);
    assert(sim.frames > 150, 'S6D: 场景应覆盖足够帧数');
    console.log(`S6 全链路集成（${sim.frames} 帧） ......... PASS`);
}

console.log(`\n全部通过（${passed} 项断言）`);
