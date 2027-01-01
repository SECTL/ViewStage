/**
 * WebGPU 批注渲染管线 — 性能探针（零依赖，默认关闭）
 * ---------------------------------------------------------------------------
 * 职责：为后续深度优化提供**可测数据**——在不改变渲染行为的前提下，采集
 *   - 每帧各 phase 的 CPU 耗时（geometry_build / accumulate / composite / submit …）；
 *   - 事件计数（上传字节、新建 buffer、管线创建、draw 调用、submit 次数 …）；
 *   - 真机延展：WebGPU timestamp-query 特性可用时采集 GPU pass 时延（gpuMs）。
 *
 * 零开销原则（硬性）：
 *   - 全局开关 probe_set_enabled(false) 为默认值；禁用态下每个采集函数的第一行
 *     都是 `if (!enabled) return …` 级的布尔短路——不读取时钟、不建对象、
 *     不动环形缓存、不改任何模块状态（probe_set_enabled(false) 顺带清空已采集
 *     数据，语义 = 「停止并清空」，需要保留读数请先 probe_snapshot()）。
 *   - 因此接线侧（wgpu-renderer / wgpu-integration）的采集点全部是「一行守卫」
 *     或「同一表达式外层包裹」，禁用态下与原逻辑逐字节等价。
 *
 * 帧语义（重要，读数前必读）：
 *   - probe_frame_begin() / probe_frame_end() 圈定一「帧」（渲染核心里 = 一次
 *     render_strokes 提交；接入层里 = 一次 render_all/sync_view 决策）。
 *     帧未显式关闭时，下一次 probe_frame_begin() 会先把 dangling 帧封存——
 *     接入层的「决策帧」正是这样被渲染核心的第一帧 begin 收口的。
 *   - probe_mark(name) 是**起点标记**（stopwatch）：记录时刻点，下一标记（或
 *     frame_end）把经过的时间计入上一标记名下的 phase。
 *   - probe_measure(name, fn, …) 是**区间计时**：直接按名累加 ms，与 mark 语义
 *     兼容（都写入帧的 phases[name] += ms）。
 *   - probe_count(name, n) 只累加计数：进全时段总量，帧打开时同步进帧明细
 *     （count 不会自动开帧）。
 *
 * 环与统计：
 *   - 最近 RING_CAPACITY=120 帧明细保留在环形缓存；快照另给窗口内
 *     min/avg/p50/p95/max（cpuMs / 各 phase / gpuMs）与全时段 cpuMs 汇总、
 *     计数总量。百分位数定义 = 排序后线性插值（与 numpy 'linear' 一致）。
 *
 * 无 DOM 环境（Node 测试）安全：probe_install_overlay 直接返回 null；
 * window.__VIEWSTAGE_PERF__ 暴露幂等且不覆盖同名——模块加载即尝试，加载时
 * window 尚不可用（Node 测试后装 window）时由 set_enabled / snapshot 兜底重试。
 */

/** 环形缓存容量：最近 N 帧明细 */
export const PROBE_RING_CAPACITY = 120;

/** GPU 时间戳：每帧最多 4 个 pass（8 个时间戳）；真机 timestamp-query 特性可用时启用 */
const GPU_MAX_PASSES = 4;
const GPU_TIMESTAMP_FEATURE = 'timestamp-query';
/** GPUBufferUsage / GPUMapMode 字面量回退（Node 无全局常量；数值与规范一致） */
const GPU_BUFFER_USAGE = globalThis.GPUBufferUsage || {
    MAP_READ: 0x0001, COPY_DST: 0x0008, COPY_SRC: 0x0004, QUERY_RESOLVE: 0x0200,
};
const GPU_MAP_MODE_READ = (typeof GPUMapMode !== 'undefined' && GPUMapMode.READ) || 1;

/** 全局开关：默认 false（禁用态零行为变化、零分配） */
let enabled = false;

function probe_should_auto_enable() {
    try {
        if (typeof window === 'undefined' || !window) return false;
        if (window.localStorage && window.localStorage.getItem('viewstage.perfProbe') === '1') return true;
        if (window.localStorage && window.localStorage.getItem('viewstage.perfProbe') === '0') return false;
        if (window.location && /(?:[?&])perfProbe=1(?:&|$)/.test(window.location.search || '')) return true;
    } catch { /* ignore */ }
    return false;
}

/** 当前打开中的帧（null = 无）。字段：atMs / phases / counts / lastMark / lastTs / gpuMs / gpuTsQuality */
let cur = null;
/**
 * 上一帧的 GPU pass 读数（P6 stale-suspect 判据：与上一帧完全相同的非零读数 =
 * 疑似读到同一陈旧值）。仅 _gpuCollect 内写入（禁用态不可达）；probe_reset 清空。
 */
let lastGpuPasses = null;
/** 已封存帧的环形缓存（旧 → 新，封存记录形状见 seal()） */
const ring = [];
/** 全时段计数总量（name → n） */
let totals = Object.create(null);
/** 全时段 cpuMs 汇总（O(1) 维护；百分位只对窗口计算） */
let allTime = { count: 0, sum: 0, min: Infinity, max: -Infinity };
/** 封存帧序号（从 1 开始，用于帧标识与统计口径） */
let seq = 0;

/** 时钟：优先 performance.now（测试可经 installFakeClock 替换），回退 Date.now */
function nowMs() {
    return (typeof performance !== 'undefined' && performance.now) ? performance.now() : Date.now();
}

// ==================== 开关 ====================

/** 开/关探针。关闭时顺带清空已采集数据（= probe_reset + 关闭）。 */
export function probe_set_enabled(value) {
    exposeOnce();   // 兜底暴露（模块加载时 window 尚不可用的环境，如 Node 测试后装 window）
    enabled = !!value;
    if (!enabled) probe_reset();
}

/** 当前开关态（接线侧守卫以此短路） */
export function probe_enabled() {
    return enabled;
}

// ==================== 帧圈定 ====================

/** 打开新帧（先封存 dangling 帧）；返回帧记录（禁用态 null） */
export function probe_frame_begin() {
    if (!enabled) return null;
    if (cur) seal();
    cur = {
        atMs: nowMs(),
        phases: Object.create(null),
        counts: Object.create(null),
        lastMark: null,
        lastTs: 0,
        gpuMs: null,
        gpuTsQuality: null,
    };
    if (gpu.active) { gpu.slotCount = 0; gpu.slots.length = 0; }
    return cur;
}

/** 封存当前帧并入环；无打开帧（或禁用态）返回 null */
export function probe_frame_end() {
    if (!enabled) return null;
    if (!cur) return null;
    return seal();
}

/** 封存 cur 并推入环（内部）。返回封存记录。 */
function seal() {
    const f = cur;
    cur = null;
    const now = nowMs();
    if (f.lastMark !== null) {
        f.phases[f.lastMark] = (f.phases[f.lastMark] || 0) + Math.max(0, now - f.lastTs);
    }
    seq++;
    const record = {
        index: seq,
        atMs: f.atMs,
        cpuMs: Math.max(0, now - f.atMs),
        gpuMs: f.gpuMs || null,
        // P6：帧级 GPU 读数质量标记（'ok' | 'zero' | 'stale-suspect' | null=无 GPU 数据）
        gpuTsQuality: f.gpuTsQuality || null,
        phases: f.phases,
        counts: f.counts,
    };
    ring.push(record);
    if (ring.length > PROBE_RING_CAPACITY) ring.splice(0, ring.length - PROBE_RING_CAPACITY);
    allTime.count++;
    allTime.sum += record.cpuMs;
    if (record.cpuMs < allTime.min) allTime.min = record.cpuMs;
    if (record.cpuMs > allTime.max) allTime.max = record.cpuMs;
    return record;
}

/** 取当前帧，无则自动开一帧（mark / measure 的数据目的地） */
function ensureOpen() {
    if (!cur) {
        cur = {
            atMs: nowMs(),
            phases: Object.create(null),
            counts: Object.create(null),
            lastMark: null,
            lastTs: 0,
            gpuMs: null,
            gpuTsQuality: null,
        };
    }
    return cur;
}

// ==================== 标记 / 区间 / 计数 ====================

/**
 * 起点标记：把「上一标记 → 现在」的时间累入上一标记名下的 phase，
 * 然后把现在记为 name 的起点。frame_end 会收口最后一个标记。
 */
export function probe_mark(name) {
    if (!enabled) return;
    if (typeof name !== 'string' || name.length === 0) return;
    const f = ensureOpen();
    const now = nowMs();
    if (f.lastMark !== null) {
        f.phases[f.lastMark] = (f.phases[f.lastMark] || 0) + Math.max(0, now - f.lastTs);
    }
    f.lastMark = name;
    f.lastTs = now;
}

/**
 * 区间计时（同步）：禁用态原样调用并返回 fn(a, b) 的结果（不计时、无分配）；
 * 启用态按 name 累加 ms 到当前帧 phases（自动开帧）。最多透传两个参数。
 */
export function probe_measure(name, fn, a, b, c) {
    const hasThirdArgument = c !== undefined;
    if (!enabled) return hasThirdArgument ? fn(a, b, c) : fn(a, b);
    if (typeof fn !== 'function' || typeof name !== 'string' || name.length === 0) {
        return hasThirdArgument ? fn(a, b, c) : fn(a, b);
    }
    const f = ensureOpen();
    const t0 = nowMs();
    try {
        return hasThirdArgument ? fn(a, b, c) : fn(a, b);
    } finally {
        f.phases[name] = (f.phases[name] || 0) + Math.max(0, nowMs() - t0);
    }
}

/**
 * 区间计时（异步）：禁用态直接返回 fn(a, b)（不包 Promise、不计时、无分配）；
 * 启用态 await 执行并按 name 累加 ms（异常也收口，finally 语义）。
 */
export function probe_measure_async(name, fn, a, b) {
    if (!enabled) return fn(a, b);
    if (typeof fn !== 'function' || typeof name !== 'string' || name.length === 0) return fn(a, b);
    return _measureAsync(name, fn, a, b);
}

async function _measureAsync(name, fn, a, b) {
    const f = ensureOpen();
    const t0 = nowMs();
    try {
        return await fn(a, b);
    } finally {
        f.phases[name] = (f.phases[name] || 0) + Math.max(0, nowMs() - t0);
    }
}

/** 计数器：全时段总量 +n；当前有打开帧时同步进帧明细（不会自动开帧）。 */
export function probe_count(name, n = 1) {
    if (!enabled) return;
    if (typeof name !== 'string' || name.length === 0) return;
    if (!Number.isFinite(n)) return;
    totals[name] = (totals[name] || 0) + n;
    if (cur) cur.counts[name] = (cur.counts[name] || 0) + n;
}

// ==================== 快照 / 复位 ====================

/** 可 JSON 序列化的诊断对象（禁用态返回全零形状，不触碰已采集数据之外的任何状态） */
export function probe_snapshot() {
    exposeOnce();   // 兜底暴露（见 exposeOnce 注释；一个布尔短路，零分配）
    const atMs = nowMs();
    const skeleton = {
        schema: 'viewstage-perf-probe/1',
        enabled,
        atMs,
        capacity: PROBE_RING_CAPACITY,
        frames: { total: 0, window: 0, capacity: PROBE_RING_CAPACITY, open: false },
        summary: { cpuMs: null, gpuMs: null, phases: {}, allTime: null },
        counts: {},
        ring: [],
    };
    if (!enabled) return skeleton;

    const recent = ring.map(cloneRecord);
    const phases = Object.create(null);
    for (const f of recent) {
        for (const k in f.phases) {
            (phases[k] || (phases[k] = [])).push(f.phases[k]);
        }
    }
    const phaseStats = {};
    for (const k in phases) phaseStats[k] = stats(phases[k]);

    skeleton.frames = { total: seq, window: recent.length, capacity: PROBE_RING_CAPACITY, open: cur !== null };
    skeleton.summary = {
        cpuMs: stats(recent.map((f) => f.cpuMs)),
        gpuMs: stats(recent.filter((f) => f.gpuMs).map((f) => f.gpuMs.total)),
        phases: phaseStats,
        allTime: allTime.count
            ? {
                frames: allTime.count,
                cpuMsSum: allTime.sum,
                cpuMsAvg: allTime.sum / allTime.count,
                cpuMsMin: allTime.min,
                cpuMsMax: allTime.max,
            }
            : null,
    };
    const counts = {};
    for (const k in totals) {
        counts[k] = { total: totals[k], perFrame: seq ? totals[k] / seq : 0 };
    }
    skeleton.counts = counts;
    skeleton.ring = recent;
    return skeleton;
}

/** 深拷贝封存帧记录（快照与运行态解耦；纯数字字段，浅拷即可） */
function cloneRecord(f) {
    const phases = {};
    for (const k in f.phases) phases[k] = f.phases[k];
    const counts = {};
    for (const k in f.counts) counts[k] = f.counts[k];
    return {
        index: f.index,
        atMs: f.atMs,
        cpuMs: f.cpuMs,
        gpuMs: f.gpuMs ? { total: f.gpuMs.total, passes: { ...f.gpuMs.passes } } : null,
        gpuTsQuality: f.gpuTsQuality || null,   // P6：帧级 GPU 读数质量标记
        phases,
        counts,
    };
}

/** 统计：min/avg/p50/p95/max（百分位 = 排序后线性插值）；空数组返回 null */
function stats(values) {
    if (!values.length) return null;
    const s = values.slice().sort((a, b) => a - b);
    let sum = 0;
    for (const v of s) sum += v;
    return {
        samples: s.length,
        min: s[0],
        max: s[s.length - 1],
        avg: sum / s.length,
        p50: percentile(s, 0.5),
        p95: percentile(s, 0.95),
    };
}

/** 百分位（线性插值，p ∈ [0,1]；与 numpy 'linear' / Excel PERCENTILE.INC 一致） */
function percentile(sorted, p) {
    const n = sorted.length;
    if (n === 0) return 0;
    if (n === 1) return sorted[0];
    const idx = p * (n - 1);
    const lo = Math.floor(idx);
    const hi = Math.ceil(idx);
    return sorted[lo] + (sorted[hi] - sorted[lo]) * (idx - lo);
}

/** 清空全部采集数据（保留 enabled 开关）；顺带解绑 GPU 计时 */
export function probe_reset() {
    cur = null;
    ring.length = 0;
    totals = Object.create(null);
    allTime = { count: 0, sum: 0, min: Infinity, max: -Infinity };
    seq = 0;
    lastGpuPasses = null;   // P6：stale-suspect 判据的上一帧读数一并清空
    probe_gpu_unbind();
}

// ==================== 真机延展：GPU timestamp-query ====================

/** GPU 计时态（特性不可用 / 未绑定时全部路径静默跳过，绝不抛错） */
const gpu = {
    device: null,
    active: false,
    querySet: null,
    resolve: null,     // QUERY_RESOLVE | COPY_SRC
    readback: null,    // MAP_READ | COPY_DST
    slots: [],         // 本帧 pass 槽位 [{ name, begin, end }]
    slotCount: 0,
};

/** GPU 计时是否活跃（接线侧据此决定是否 await 回收） */
export function probe_gpu_active() {
    return enabled && gpu.active;
}

/**
 * 绑定 device 并探测 timestamp-query 特性（幂等同 device；特性/方法缺失或
 * 任何异常 → active=false 静默降级）。绑定失败不抛错，调用方无需 try。
 */
export function probe_gpu_bind(device) {
    if (!enabled || !device) return false;
    if (gpu.device === device) return gpu.active;
    probe_gpu_unbind();
    gpu.device = device;
    try {
        const features = device.features;
        const supported = !!features && typeof features.has === 'function'
            && features.has(GPU_TIMESTAMP_FEATURE)
            && typeof device.createQuerySet === 'function'
            && typeof device.createBuffer === 'function';
        if (!supported) { gpu.active = false; return false; }
        const count = GPU_MAX_PASSES * 2;
        gpu.querySet = device.createQuerySet({ type: 'timestamp', count, label: 'viewstage-perf-probe-query' });
        const size = count * 8;
        gpu.resolve = device.createBuffer({
            size, usage: GPU_BUFFER_USAGE.QUERY_RESOLVE | GPU_BUFFER_USAGE.COPY_SRC,
            label: 'viewstage-perf-probe-resolve',
        });
        gpu.readback = device.createBuffer({
            size, usage: GPU_BUFFER_USAGE.MAP_READ | GPU_BUFFER_USAGE.COPY_DST,
            label: 'viewstage-perf-probe-readback',
        });
        gpu.active = true;
        gpu.slotCount = 0;
        gpu.slots.length = 0;
        return true;
    } catch (err) {
        gpu.active = false;
        return false;
    }
}

/** 解绑并销毁探针自建 GPU 资源（best effort；幂等） */
export function probe_gpu_unbind() {
    const resolve = gpu.resolve;
    const readback = gpu.readback;
    gpu.device = null;
    gpu.active = false;
    gpu.querySet = null;
    gpu.resolve = null;
    gpu.readback = null;
    gpu.slots.length = 0;
    gpu.slotCount = 0;
    try { if (resolve && typeof resolve.destroy === 'function') resolve.destroy(); } catch { /* 设备可能已失效 */ }
    try { if (readback && typeof readback.destroy === 'function') readback.destroy(); } catch { /* 设备可能已失效 */ }
}

/**
 * 为一个 render pass 申请时间戳槽位，返回可直接合入 pass descriptor 的
 * timestampWrites；禁用态 / 特性不可用 / 槽位用尽 → undefined（调用方原样用
 * 原 descriptor，行为零变化）。
 */
export function probe_gpu_pass_stamp(name) {
    if (!enabled || !gpu.active) return undefined;
    if (gpu.slotCount + 2 > GPU_MAX_PASSES * 2) return undefined;
    const begin = gpu.slotCount;
    const end = gpu.slotCount + 1;
    gpu.slotCount += 2;
    gpu.slots.push({ name, begin, end });
    return { querySet: gpu.querySet, beginningOfPassWriteIndex: begin, endOfPassWriteIndex: end };
}

/**
 * 回收本帧 GPU pass 时延（resolve → copy → map → BigInt64 解析），写入当前帧的
 * gpuMs。仅 GPU 计时活跃时有意义；否则同步返回 null（调用方在守卫内使用）。
 * 任何失败（驱动/权限/映射）静默返回 null，不影响渲染主路径。
 */
export function probe_gpu_collect(device) {
    if (!enabled || !gpu.active || gpu.device !== device || gpu.slots.length === 0 || !cur) return null;
    return _gpuCollect(device);
}

async function _gpuCollect(device) {
    try {
        // Intel/D3D12 + Dawn（真机实测）：紧接帧提交的 resolve 可能读到时间戳写入
        // 之前的查询堆（整帧读数为 0 或上一次的陈旧值）。先等待本帧提交完成再
        // resolve；fake GPU 无该 API 时跳过（测试不受影响）。
        if (device.queue && typeof device.queue.onSubmittedWorkDone === 'function') {
            await device.queue.onSubmittedWorkDone();
        }
        const encoder = device.createCommandEncoder({ label: 'viewstage-perf-probe-resolve' });
        encoder.resolveQuerySet(gpu.querySet, 0, gpu.slotCount, gpu.resolve, 0);
        encoder.copyBufferToBuffer(gpu.resolve, 0, gpu.readback, 0, gpu.slotCount * 8);
        device.queue.submit([encoder.finish()]);
        await gpu.readback.mapAsync(GPU_MAP_MODE_READ);
        const view = new BigInt64Array(gpu.readback.getMappedRange());
        const passes = {};
        let total = 0;
        let anyZero = false;
        for (const slot of gpu.slots) {
            const ns = Number(view[slot.end] - view[slot.begin]);
            const ms = ns > 0 ? ns / 1e6 : 0;
            if (ms === 0) {
                anyZero = true;
                // PERF-PROBE(P6)：时间戳读数为 0（Intel/D3D12+Dawn 已知：紧接提交的
                // resolve 可能读到 timestamp 写入之前的查询堆；本机 gpuMs 不可靠，
                // 见 tools/gpu-bench/README.md——消费方按帧质量标记剔除后再报分位）
                if (probe_enabled()) probe_count('gpu_ts_zero');
            }
            passes[slot.name] = ms;
            total += ms;
        }
        // PERF-PROBE(P6)：帧级读数质量标记
        //  - 'zero'：任一读数为 0（本帧 GPU 数据不可用，汇总时应剔除）；
        //  - 'stale-suspect'：全部非零且与上一帧读数逐元素相同（疑似同一陈旧值，
        //    accumulate 读数重复性 ±50%、尖峰 25× 的极端情形）；
        //  - 'ok'：其余。
        let quality = 'ok';
        if (anyZero) quality = 'zero';
        else if (_gpuPassesIdentical(passes, lastGpuPasses)) quality = 'stale-suspect';
        lastGpuPasses = passes;
        if (cur) {
            cur.gpuMs = { total, passes };
            cur.gpuTsQuality = quality;
        }
        try { gpu.readback.unmap(); } catch { /* 已失效的映射忽略 */ }
        return { total, passes, quality };
    } catch (err) {
        return null;
    }
}

/**
 * 两帧 GPU pass 读数是否逐元素相同且全部非零（P6 stale-suspect 判据）。
 * 任一侧缺失 / 空 / 键集不同 / 存在非正值 → false。
 */
function _gpuPassesIdentical(a, b) {
    if (!a || !b) return false;
    const ak = Object.keys(a);
    if (ak.length === 0 || ak.length !== Object.keys(b).length) return false;
    for (const k of ak) {
        const v = a[k];
        if (!(v > 0) || v !== b[k]) return false;
    }
    return true;
}

// ==================== dev 浮層（仅 DOM 可用且 enabled） ====================

/** 浮層句柄 { el, timer, host }（null = 未安装） */
let overlay = null;

/**
 * 注入轻量 DOM 浮層（ devtools 之外的实时读数）。
 *  - 仅 enabled 时创建；无 DOM 环境（Node）安全返回 null；
 *  - 幂等：重复安装返回同一元素，不产生第二个定时器；
 *  - 容器缺省回退 document.body。
 * @returns {HTMLElement|null} 浮层元素（或 null）
 */
export function probe_install_overlay(container) {
    if (!enabled) return null;
    if (typeof document === 'undefined' || typeof document.createElement !== 'function') return null;
    if (overlay) return overlay.el;
    const host = (container && typeof container.appendChild === 'function')
        ? container
        : (document.body || null);
    if (!host) return null;
    try {
        const el = document.createElement('div');
        el.className = 'viewstage-perf-overlay';
        if (typeof el.setAttribute === 'function') el.setAttribute('data-viewstage-perf', 'overlay');
        if (el.style) {
            el.style.cssText = 'position:fixed;right:12px;bottom:12px;z-index:2147483647;'
                + 'font:11px/1.5 Consolas,Menlo,monospace;color:#e8e8e8;background:rgba(20,22,26,0.92);'
                + 'border:1px solid #3a3f47;border-radius:6px;padding:8px 10px;max-width:340px;'
                + 'pointer-events:none;white-space:pre;overflow:hidden;';
        }
        host.appendChild(el);
        const timer = setInterval(() => paintOverlay(el), 500);
        if (timer && typeof timer.unref === 'function') timer.unref();  // Node 下不阻止进程退出
        overlay = { el, timer, host };
        paintOverlay(el);
        return el;
    } catch (err) {
        return null;
    }
}

/** 移除浮層（幂等）；無浮層返回 false。不受 enabled 限制（清理路径始终可用）。 */
export function probe_remove_overlay() {
    if (!overlay) return false;
    const { el, timer, host } = overlay;
    overlay = null;
    try { if (timer) clearInterval(timer); } catch { /* 定时器可能已失效 */ }
    try {
        if (el && el.parentNode && typeof el.parentNode.removeChild === 'function') {
            el.parentNode.removeChild(el);
        } else if (host && typeof host.removeChild === 'function') {
            host.removeChild(el);
        }
    } catch { /* 节点可能已移除 */ }
    return true;
}

/** 刷新浮層文本（p50/p95 CPU ms + 相位拆解 + 计数，禁用态显示空数据） */
function paintOverlay(el) {
    if (!el) return;
    const snap = probe_snapshot();
    const s = snap.summary;
    const cpu = s.cpuMs;
    const lines = [];
    lines.push(`__VIEWSTAGE_PERF__  frames=${snap.frames.total}`
        + ` (win ${snap.frames.window}/${snap.frames.capacity})${snap.frames.open ? ' …open' : ''}`);
    lines.push(cpu
        ? `CPU ms  p50=${fmt(cpu.p50)}  p95=${fmt(cpu.p95)}  avg=${fmt(cpu.avg)}  min=${fmt(cpu.min)}  max=${fmt(cpu.max)}`
        : 'CPU ms  （无帧数据）');
    if (s.gpuMs) lines.push(`GPU ms  p50=${fmt(s.gpuMs.p50)}  p95=${fmt(s.gpuMs.p95)}  samples=${s.gpuMs.samples}`);
    const names = Object.keys(s.phases).sort((a, b) => (s.phases[b].p95 || 0) - (s.phases[a].p95 || 0));
    for (const k of names.slice(0, 6)) {
        lines.push(`  ${pad(k, 18)} p50=${fmt(s.phases[k].p50)}  p95=${fmt(s.phases[k].p95)}`);
    }
    const countNames = Object.keys(snap.counts).sort((a, b) => snap.counts[b].total - snap.counts[a].total);
    lines.push(countNames.length
        ? countNames.slice(0, 8).map((k) => `${k}=${snap.counts[k].total}`).join('  ')
        : '（无计数）');
    const text = lines.join('\n');
    if (typeof el.textContent === 'string' || 'textContent' in el) el.textContent = text;
    else el.innerText = text;
}

function fmt(v) {
    return typeof v === 'number' && Number.isFinite(v) ? v.toFixed(2) : '-';
}

function pad(s, n) {
    return s.length >= n ? s : s + ' '.repeat(n - s.length);
}

// ==================== devtools 暴露 ====================

/**
 * window.__VIEWSTAGE_PERF__：devtools 控制台实时读数。
 *  - 幂等赋值：同名对象已存在时绝不覆盖；
 *  - 模块加载即尝试一次（浏览器/WebView2 import 时 window 必然可用）；
 *  - 加载时 window 尚不可用（如 Node 测试后装 window）不锁定状态——
 *    由 probe_set_enabled / probe_snapshot 兜底重试（各一次布尔判断）。
 */
let exposed = false;
function exposeOnce() {
    if (exposed) return;
    if (typeof window === 'undefined' || !window) return;
    if (!window.__VIEWSTAGE_PERF__) {
        window.__VIEWSTAGE_PERF__ = {
            enabled: probe_enabled,
            set_enabled: probe_set_enabled,
            mark: probe_mark,
            measure: probe_measure,
            measure_async: probe_measure_async,
            count: probe_count,
            frame_begin: probe_frame_begin,
            frame_end: probe_frame_end,
            snapshot: probe_snapshot,
            reset: probe_reset,
            install_overlay: probe_install_overlay,
            remove_overlay: probe_remove_overlay,
            gpu: {
                active: probe_gpu_active,
                bind: probe_gpu_bind,
                unbind: probe_gpu_unbind,
                pass_stamp: probe_gpu_pass_stamp,
                collect: probe_gpu_collect,
            },
        };
    }
    exposed = true;
}

exposeOnce();
if (probe_should_auto_enable()) {
    probe_set_enabled(true);
    console.info('[wgpu-perf-probe] auto-enabled via viewstage.perfProbe=1; use window.__VIEWSTAGE_PERF__.snapshot()');
}