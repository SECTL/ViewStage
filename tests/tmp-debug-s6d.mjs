// 临时调试：S6 跳变上下文追踪（复刻测试逻辑 + 软断言）
globalThis.requestAnimationFrame = (cb) => { __q.push(cb); return __q.length; };
globalThis.cancelAnimationFrame = () => {};
let __q = [];
function pumpFrames(n = 1) { for (let i = 0; i < n; i++) { const q = __q; __q = []; for (const cb of q) cb(performance.now()); } }

const { PinchZoomSourceV2 } = await import('../src/modules/gesture/pinch-zoom-v2.js');
const { ZoomWallDamper } = await import('../src/modules/gesture/zoom-wall-damper.js');

class MockInputSource {
    constructor() { this.pointers = new Map(); this.listeners = {}; }
    on(n, fn) { (this.listeners[n] ??= []).push(fn); }
    get activeCount() { return this.pointers.size; }
    get activeEvents() { return [...this.pointers.values()]; }
    down(id, x, y) { const ev = { id, position: { x, y } }; this.pointers.set(id, ev); this._f('inputDown', ev); }
    move(id, x, y) { const ev = this.pointers.get(id); ev.position.x = x; ev.position.y = y; this._f('inputMove', ev); }
    _f(n, ev) { for (const fn of (this.listeners[n] || [])) fn(ev); }
}

const MIN = 0.5, MAX = 4;
const SCREEN_W = 800, SCREEN_H = 600;
const CANVAS_W = SCREEN_W * 2, CANVAS_H = SCREEN_H * 2;

const input = new MockInputSource();
const pinch = new PinchZoomSourceV2(input);
const damper = new ZoomWallDamper();

const sim = { scale: 1, canvasX: -(CANVAS_W - SCREEN_W) / 2, canvasY: -(CANVAS_H - SCREEN_H) / 2, anchorCX: 0, anchorCY: 0, scaling: false, frames: 0 };
const jumpLog = [];

function computeBound(scale) {
    const sw = CANVAS_W * scale, sh = CANVAS_H * scale;
    return { minX: sw >= SCREEN_W ? -(sw - SCREEN_W) : (SCREEN_W - sw) / 2,
             minY: sh >= SCREEN_H ? -(sh - SCREEN_H) : (SCREEN_H - sh) / 2,
             maxX: sw >= SCREEN_W ? 0 : (SCREEN_W - sw) / 2,
             maxY: sh >= SCREEN_H ? 0 : (SCREEN_H - sh) / 2 };
}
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
    nx = Math.max(b.minX, Math.min(b.maxX, nx));
    ny = Math.max(b.minY, Math.min(b.maxY, ny));
    sim.canvasX = nx; sim.canvasY = ny;
    const j = Math.abs(sim.scale - prevScale);
    if (j > 0.12) jumpLog.push({ prev: prevScale.toFixed(3), now: sim.scale.toFixed(3), ratio: ev.scale.toFixed(3), frame: sim.frames });
    sim.frames++;
};

const W = { x: 500, y: 350 };
let halfWorld = 80;
const fingerScreens = () => {
    const s = sim.scale;
    const wx = W.x * s + sim.canvasX, wy = W.y * s + sim.canvasY;
    return [{ x: wx - halfWorld * s, y: wy }, { x: wx + halfWorld * s, y: wy }];
};
{ const [fa, fb] = fingerScreens(); input.down('a', fa.x, fa.y); input.down('b', fb.x, fb.y); }
function step(r, jit) {
    halfWorld *= r;
    const [fa, fb] = fingerScreens();
    let ax = fa.x, ay = fa.y, bx = fb.x, by = fb.y;
    if (jit) { ax += jit; bx += jit; }
    input.move('a', ax, ay); input.move('b', bx, by);
    pumpFrames();
}

for (let i = 0; i < 40 && sim.scale < MAX; i++) step(1.06, 0);
console.log(`A done scale=${sim.scale.toFixed(4)} jumps=${jumpLog.length}`);
if (jumpLog.length) console.log(JSON.stringify(jumpLog));

for (let i = 0; i < 30; i++) { step(1.004, 0.4); step(0.996, -0.4); }
console.log(`B done scale=${sim.scale.toFixed(4)} jumps=${jumpLog.length}`);

for (let i = 0; i < 120 && sim.scale > MIN; i++) step(0.98, 0);
console.log(`C done scale=${sim.scale.toFixed(4)} jumps=${jumpLog.length}`);
if (jumpLog.length) console.log(JSON.stringify(jumpLog));

for (let i = 0; i < 20; i++) { step(0.997, 0.3); step(1.003, -0.3); }
console.log(`C2 done scale=${sim.scale.toFixed(4)} jumps=${jumpLog.length}`);

let dFrames = 0;
for (let i = 0; i < 30 && sim.scale < 1.0; i++) { step(1.04, 0); dFrames++; }
console.log(`D done scale=${sim.scale.toFixed(4)} jumps=${jumpLog.length} dFrames=${dFrames}`);
if (jumpLog.length) console.log('JUMP-DETAIL ' + JSON.stringify(jumpLog, null, 1));
