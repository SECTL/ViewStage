/**
 * WebGPU 批注渲染核心 — 几何层（纯函数，零依赖）
 *
 * 将现有 Canvas2D 批注渲染管线的「笔宽计算 + 折线采样」按现有算法移植为
 * GPU 顶点数据（中心线 + 法线 + 线宽 + 边侧 +  packed 颜色），三角带展开
 * 由顶点着色器完成（见 wgpu-shaders.js）。
 *
 * 算法来源（逐字移植，均注明）：
 *  - 笔宽：pen_tessellator.js `_tessellator_build_segments`（速度重算 / 起笔 taper）
 *          batch-draw.js `_calc_pen_line_width` / `_apply_start_taper`（同公式）
 *  - 采样：pen_tessellator.js `tessellator_render_stroke`（二次贝塞尔中点 + 8 细分 + 4 步收尾）
 *  - 分支：stroke-renderer.js `renderStrokesToContext`（stored/variable 宽度优先、擦除分组）
 *          main.js `RealPenManager.build_tessellated_stroke`（pen effect 开启时的存储宽度 /
 *          节点过滤 / limited 常量宽度分支）
 *
 * 本模块不触碰 window / document / GPU，可在 Node 中直接单测。
 *
 * 圆头线帽 / 圆角连接（options.lineCap / options.lineJoin === 'round'，Canvas2D 对齐）：
 *  - 端帽：在几何层为端点追加 capSegments 个「同位置 + 旋转法线」的零长采样点，
 *    法线从端点切线法线连续旋转 180°（起点帽 +π / 终点帽 -π；单点笔画两端帽
 *     superimpose 于同一点，叠加成直径为 line_width 的整圆，与 Canvas2D 对零长
 *    线段 + round cap 的行为一致）；帽半径 = 端点 line_width/2（变宽条带用端点
 *    宽度，与 Canvas2D round cap 语义一致）；帽的首个扇形与条带末端共享端点弦，
 *    索引链连续，无裂缝。
 *  - 圆角连接：在每个内部拐角外侧补扇形，法线从 -n_(i-1) 经 -n_i（外侧楔形的
 *    角平分方向）旋转到 -n_(i+1)，半径 = 拐点 line_width/2；扇形之后追加一个
 *    条带采样点副本，使原 quad Q_i（副本 → 采样 i+1）逐字节保留——扇形链路只
 *    增不改，故圆头结果 ⊇ 平头结果（只增不改，见测试的覆盖单调性用例）。扇形
 *    终点不可直接衔接下一条带采样（法线旋转 180° 的 quad 两三角互相重叠、遗留
 *    楔形空洞，该破面已由数值覆盖测试锁定）。与端帽同一契约：非有限拐点不插扇形。
 *  - R1 性能守卫：外楔形扇区面积 sweep·r²/2 < JOIN_MIN_GAP_AREA(0.01px²) 的近平直
 *    顶点跳过扇形（缺口深度 ≤ r·sweep/2 < 0.01/r px，远在 1px AA 容差内；常规
 *    r≥1px 笔画实测最坏 ~0.01px）。平滑笔画因此不再逐点放大 ~4 采样（每点 4 个
 *    零长扇形采样），拐角可见处（扇区面积 ≥ 阈值）扇形与覆盖行为不变。
 *  - 与 Canvas2D 的差异：Canvas2D 为真圆弧，本实现用 K 段外切弦扇形近似，最大
 *    欠覆盖 r·(1 - cos(π/2K))（K=12 时约为半径的 0.86%：r=10px ≈ 0.09px、
 *    r=30px ≈ 0.26px，亚像素级，测试以 0.985r / 1.02r 双阈值锁定）；帽/连接
 *    扇形与条带重叠区为同色重复覆盖（draw 的 source-over 幂等；erase 的 AA 过渡
 *    带存在极轻二次衰减，仅见于擦除笔画帽/条带交界约 1px 内，人工验证清单已列）。
 *
 * R2 性能优化（**输出逐字节不变**：顶点/索引数量、每个 Float32 的位模式、每段
 * 宽度与采样点位置与优化前完全一致；对拍 / 基准 / 复用缓冲契约见
 * tests/canvas/wgpu/wgpu-geometry-perf.test.js 与 wgpu-stroke-geometry.test.js）：
 *  1) 原实现每笔临时对象数组（seqX/seqY/seqW/seqNX/seqNY）+ 每采样点 {x,y,w}
 *     对象 + 每节点 {x,y} 对象 + 每切线/旋转 {x,y} 对象 → 改为**模块级可复用
 *     Float64Array scratch**（按 2× 增长）：采样点（x/y/w）、法线、折线节点、
 *     每段宽度、扇形决策（角度 + 步数）全部落在共享缓冲上。契约：不返回任何
 *     基于 scratch 的视图（返回的一律是新分配的**定长** typed array），读取严格
 *     限于本轮写入的区间 → 连续两次调用互不污染（测试逐字节锁定）。
 *  2) 帽扇形旋转的 sin/cos **查表**（CAP_SEGMENTS ≤ 64，按 K 缓存一份）：表项
 *     就是 `Math.cos(j * (Math.PI / K))` / `Math.sin(...)` 的同一表达式，逐位
 *     相同（测试对 K=1..64 全表断言「与直接计算差 0」）。
 *  3) 端帽扇形 / 三角带索引 / 边侧 由逐元素 JS 循环改为**缓存的模式表
 *     TypedArray.prototype.set**（本机 memmove）；颜色由逐元素写改为 fill。
 *     索引模式表与 cap 查表都在模块级按需增长，跨笔复用。
 *  4) `_tangent_at` / `_rotate_normal` / `_raw_nodes` / `__filter_nodes` /
 *     `_sanitize_*` 的逐点临时对象全部内联进循环（零对象分配），`widths_from_nodes`
 *     的中间数组改为写入 scratch。
 *  5) expand 拆成「规划趟」（`_plan_strip`：中心线法线 + 扇形决策 + 采样数计数，
 *     不分配输出）与「发射趟」（`_emit_strip`：写进给定 sink），中间 seq 数组整体消失。
 *  6) `build_stroke_geometry` 同样两趟：趟 1 逐笔只取采样数 → 一次分配 draw / erase
 *     两组的定长 buffer；趟 2 逐笔**直接发射进合并 buffer**（旧实现先给每笔分配定长
 *     数组再整体 memcpy 合并，等于把同一批顶点数据写两遍）。每笔边界仍少 1 个 quad
 *     （索引恒等式不变），结果与旧实现逐字节一致（对拍 + 基准见 perf 测试）。
 */

// ---- 常量（与现有实现逐字一致） ----
const TAPER_SEGMENTS = 4;     // pen_tessellator.js：起笔渐变的段数
const SUBDIVISIONS = 8;       // pen_tessellator.js：每段二次贝塞尔细分数
const TAIL_STEPS = 4;         // pen_tessellator.js：末段收尾步数
const DEFAULT_PEN_MIN_WIDTH_RATIO = 0.4;  // window.DRAW_CONFIG?.penMinWidthRatio ?? 0.4
const DEFAULT_PEN_WIDTH = 5;  // stroke.lineWidth || DRAW_CONFIG.penWidth
const DEFAULT_ERASER_SIZE = 20;  // batch-draw.js：lineWidth || 20
const NORMAL_EPSILON = 1e-12; // 法线退化判据（重复点 / 零长段）
const DEGENERATE_NORMAL = { x: 1, y: 0 };  // 退化时的任意单位法线

// ---- 圆头常量（Canvas2D lineCap/lineJoin='round' 扇形近似） ----
const CAP_SEGMENTS = 12;      // 端帽细分数：每 180° 半圆 K 段外切弦（角步长 π/K = 15°，join 扇形共用）
const CAP_SEGMENTS_MAX = 64;  // capSegments 入参钳制上限（防爆内存）
const JOIN_MIN_SWEEP = 1e-9;  // 拐角扫掠角下限：≤ 该值视为直线，不插 join 扇形
const JOIN_MAX_SWEEP = Math.PI * 2 - 1e-6;  // 拐角扫掠角上限：≥ 2π（病态折返）跳过 join
// R1 性能：近平直顶点的外楔形扇区面积下限（px²）。扇形面积 ≈ sweep·r²/2（r = 拐点
// 线宽/2）；低于该值的「近似直线」顶点其真实楔形缺口还要小三个量级（缺口 ≈
// r²·θ³/48，三次方），扇形 99.999% 是无效覆盖。跳过判据是扇区面积（缺口面积的保守
// 上界），故不会在可視纹理上越过 1px AA 容差：缺口内任意点到已覆盖几何（扇形顶点
// C = 拐点 + r·外侧法线）的距离 ≤ r·sweep/2 < 阈值/r；实测最坏 ≈0.06px（仅见于
// w≈0.1px 的发丝线，其本身整笔已亚像素），常规笔画（r≥1px）≤0.01px（详见测试）。
const JOIN_MIN_GAP_AREA = 0.01;

export const WGPU_GEOMETRY_DEFAULTS = {
    penMinWidthRatio: DEFAULT_PEN_MIN_WIDTH_RATIO,
    penWidth: DEFAULT_PEN_WIDTH,
    eraserSize: DEFAULT_ERASER_SIZE,
    penColor: '#3498db',
    penEffectMode: 'off',
    // 线帽 / 连接默认保持平直（既有行为）；Canvas2D 对齐的圆头由调用方显式开启
    // （wgpu-renderer 默认下发 'round'，与 Canvas2D 管线一致）
    lineCap: 'butt',
    lineJoin: 'bevel',
};

// ---- 颜色解析（纯函数）：输出 packed RGBA8（R 在低位，WGSL unpack4x8unorm 对应） ----

// R2：颜色按「原始字符串 + fallback」缓存（parse_color 是纯函数 → 缓存命中与重新
// 解析逐字节相同；上千笔同色笔画不再重复跑 hex/rgb 正则）。上限 1024 项后整表
// 清空重建，避免长会话无界增长。
const COLOR_CACHE = new Map();
const COLOR_CACHE_MAX = 1024;

/**
 * 把颜色字符串 / 数字解析为 packed RGBA8 整数（R 在最低字节，对应 WGSL unpack4x8unorm 的 .x=R）。
 * 支持：#rgb / #rgba / #rrggbb / #rrggbbaa / rgb() / rgba() / transparent / 基础颜色名。
 * 无法解析时返回 fallback（默认不透写黑）。
 * @param {string|number} value
 * @param {number} [fallback] - packed RGBA8（默认不透写黑）
 * @returns {number}
 */
export function parse_color(value, fallback = 0xff000000) {
    if (typeof value === 'number' && Number.isFinite(value)) return value >>> 0;
    if (typeof value !== 'string') return fallback >>> 0;
    const key = value + '\u0000' + (typeof fallback) + ':' + String(fallback);
    const hit = COLOR_CACHE.get(key);
    if (hit !== undefined) return hit;
    const result = _parse_color_uncached(value, fallback);
    if (COLOR_CACHE.size >= COLOR_CACHE_MAX) COLOR_CACHE.clear();
    COLOR_CACHE.set(key, result);
    return result;
}

/** parse_color 的实际解析（R2 拆分：纯函数本体，供缓存包装复用） */
function _parse_color_uncached(value, fallback) {
    const s = value.trim().toLowerCase();
    if (s === 'transparent') return 0x00000000;
    if (s === 'black') return 0xff000000;
    if (s === 'white') return 0xffffffff;
    if (s === 'red') return 0xff0000ff;
    if (s === 'green') return 0xff00ff00;
    if (s === 'blue') return 0xffff0000;
    let m;
    if (s.charCodeAt(0) === 35 /* # */) {
        const hex = s.slice(1);
        if (!/^[0-9a-f]+$/.test(hex)) return fallback >>> 0;
        if (hex.length === 3 || hex.length === 4) {
            const r = parseInt(hex[0] + hex[0], 16);
            const g = parseInt(hex[1] + hex[1], 16);
            const b = parseInt(hex[2] + hex[2], 16);
            const a = hex.length === 4 ? parseInt(hex[3] + hex[3], 16) : 255;
            return ((r | (g << 8) | (b << 16) | (a << 24)) >>> 0);
        }
        if (hex.length === 6 || hex.length === 8) {
            const v = parseInt(hex.slice(0, 6), 16);
            const a = hex.length === 8 ? parseInt(hex.slice(6, 8), 16) : 255;
            // 视觉 hex 是 R 在高字节；打包约定 R 在最低字节 → 重排
            const r = (v >>> 16) & 0xff, g = (v >>> 8) & 0xff, b = v & 0xff;
            return ((r | (g << 8) | (b << 16) | (a << 24)) >>> 0);
        }
        return fallback >>> 0;
    }
    m = /^rgba?\(([^)]*)\)$/.exec(s);
    if (m) {
        const inside = m[1].trim();
        const parts = inside.indexOf(',') >= 0
            ? inside.split(',')
            : inside.split(/[\s/]+/).filter(p => p.length > 0);
        if (parts.length < 3) return fallback >>> 0;
        const chan = (p) => {
            const t = p.trim();
            const v = t.endsWith('%') ? (parseFloat(t) / 100) * 255 : parseFloat(t);
            if (!Number.isFinite(v)) return 0;
            return Math.max(0, Math.min(255, Math.round(v)));
        };
        const aRaw = parts.length >= 4 ? parts[3].trim() : '1';
        let a255;
        if (aRaw.endsWith('%')) {
            const pv = parseFloat(aRaw) / 100;
            a255 = Number.isFinite(pv) ? Math.max(0, Math.min(255, Math.round(pv * 255))) : 255;
        } else {
            const av = parseFloat(aRaw);
            a255 = Number.isFinite(av) ? Math.max(0, Math.min(255, Math.round(av * 255))) : 255;
        }
        const r = chan(parts[0]);
        const g = chan(parts[1]);
        const b = chan(parts[2]);
        return ((r | (g << 8) | (b << 16) | (a255 << 24)) >>> 0);
    }
    return fallback >>> 0;
}

/** packed RGBA8 → [r, g, b, a]（各 0..255），测试与调试用 */
export function unpack_rgba8(value) {
    const v = value >>> 0;
    return [v & 0xff, (v >>> 8) & 0xff, (v >>> 16) & 0xff, (v >>> 24) & 0xff];
}

// ---- 模块级可复用 scratch（R2） ----
// 契约（重要）：所有 scratch 仅在本轮调用内读写，读取严格限于本轮写入的区间；本模块
// 不返回任何基于 scratch 的视图（返回的一律是新分配的定长 typed array）。因此同一
// 进程内连续两次调用结果互不污染——由 wgpu-geometry-perf.test.js 的
// 「复用缓冲契约」用例逐字节断言（先长后短再长 / 交错不同输入 / 返回数组保留后再调用）。
// 增长策略：按 2× 扩容（单次扩容后长期命中，均摊 O(1)）。
let _nodeCap = 0;
let _nodeX = new Float64Array(0), _nodeY = new Float64Array(0);  // 折线节点（raw / 过滤 / 消毒后复用）
let _widthW = new Float64Array(0);                                // 每段宽度（消毒后）

function _ensure_node_scratch(need) {
    if (need <= _nodeCap) return;
    let cap = _nodeCap > 0 ? _nodeCap : 64;
    while (cap < need) cap *= 2;
    _nodeCap = cap;
    _nodeX = new Float64Array(cap);
    _nodeY = new Float64Array(cap);
    _widthW = new Float64Array(cap);
}

// ---- 笔宽计算（pen_tessellator._tessellator_build_segments 逐字移植） ----

/** 点序列 → raw 折线节点写入 scratch（首点 from + 每点 to），返回节点数；与 pen_tessellator 一致 */
function _raw_nodes_into(points) {
    const count = points.length + 1;
    _ensure_node_scratch(count);
    _nodeX[0] = points[0].fromX;
    _nodeY[0] = points[0].fromY;
    for (let i = 0; i < points.length; i++) {
        _nodeX[i + 1] = points[i].toX;
        _nodeY[i + 1] = points[i].toY;
    }
    return count;
}

/**
 * 核心笔宽算法：折线节点（scratch `_nodeX/_nodeY`，共 `nodeCount` 个）→ 每段宽度写入
 * scratch `_widthW`（共 `nodeCount - 1` 个）。
 * 与 pen_tessellator._tessellator_build_segments 结果一致（含 storedWidths 真值抑制
 * 起笔渐变的现状行为、长度失配静默回退）；算术表达式与原实现逐字相同。
 */
function _widths_into(nodeCount, base_width, options) {
    const storedWidths = options.storedWidths ?? null;
    const noStartTaper = options.noStartTaper === true;
    const minRatio = options.penMinWidthRatio ?? DEFAULT_PEN_MIN_WIDTH_RATIO;
    const segCount = nodeCount - 1;
    _ensure_node_scratch(nodeCount);
    // 注意：起笔 taper 的抑制条件是「传了 storedWidths」（而非「长度匹配」）——长度
    // 失配时静默回退重算但 taper 仍被抑制（与 pen_tessellator 的现状一致，见测试
    // 「storedWidths 长度失配」用例）。
    const hasStoredWidths = storedWidths != null;

    if (storedWidths && storedWidths.length === segCount) {
        // 使用实时存储宽度，跳过速度重算
        for (let i = 0; i < segCount; i++) _widthW[i] = storedWidths[i];
    } else {
        // 无存储宽度：从速度重算（兼容模式，如子笔画）
        const speedScale = Math.max(0.4, Math.min(2.5, base_width / 4));
        const maxSpeed = 2.5 * speedScale;
        const minSpeed = 0.2 * speedScale;
        let last_line_width = base_width;

        for (let i = 1; i < nodeCount; i++) {
            const dx = _nodeX[i] - _nodeX[i - 1];
            const dy = _nodeY[i] - _nodeY[i - 1];
            const dist = Math.sqrt(dx * dx + dy * dy);

            const safeDist = Math.max(dist, 0.01);
            const speed = safeDist * 0.125;
            const clamped = Math.max(0, Math.min(1, (speed - minSpeed) / (maxSpeed - minSpeed)));

            let line_width;
            if (clamped >= 1) {
                line_width = base_width * minRatio;
            } else if (clamped <= 0) {
                line_width = base_width;
            } else {
                const eased = clamped * clamped * (3 - 2 * clamped);
                line_width = base_width - eased * (base_width * minRatio);
            }

            const blend = Math.max(0.3, Math.min(0.85, 1 - dist / (base_width * 3)));
            line_width = line_width * (1 - blend) + last_line_width * blend;

            const maxDelta = base_width * 0.12;
            line_width = Math.min(last_line_width + maxDelta, Math.max(last_line_width - maxDelta, line_width));
            last_line_width = line_width;

            _widthW[i - 1] = line_width;
        }
    }

    for (let i = 0; i < segCount; i++) {
        if (!noStartTaper && i < TAPER_SEGMENTS) {
            // 存储宽度已包含实时计算的起笔渐变，此处不再叠加
            if (!hasStoredWidths) {
                const taperT = (i + 1) / TAPER_SEGMENTS;
                const eased = taperT * taperT * (3 - 2 * taperT);
                const minStart = base_width * 0.2;
                _widthW[i] = minStart + (_widthW[i] - minStart) * eased;
            }
        }
    }
    return segCount;
}

/**
 * 核心笔宽算法：输入折线节点 → 每段宽度数组。
 * 与 pen_tessellator._tessellator_build_segments 结果一致（含 storedWidths
 * 真值抑制起笔渐变的现状行为、长度失配静默回退）。
 * @param {Array<{x:number,y:number}>} nodes - 折线节点（长度 ≥ 2）
 * @param {number} base_width - 基础笔宽
 * @param {Object} [options] - { storedWidths, noStartTaper, penMinWidthRatio }
 * @returns {{nodes: Array, widths: number[]}|null}
 */
export function widths_from_nodes(nodes, base_width, options = {}) {
    if (!nodes || nodes.length < 2) return null;
    // 公开 API：先把节点拷进 scratch 复用同一实现，再把结果拷回普通数组（调用方契约不变）
    _ensure_node_scratch(nodes.length);
    for (let i = 0; i < nodes.length; i++) {
        _nodeX[i] = nodes[i].x;
        _nodeY[i] = nodes[i].y;
    }
    const segCount = _widths_into(nodes.length, base_width, options);
    if (segCount !== nodes.length - 1) return null;
    const line_widths = new Array(segCount);
    for (let i = 0; i < segCount; i++) line_widths[i] = _widthW[i];
    return { nodes, widths: line_widths };
}

/**
 * 笔画点序列 → 每段宽度（对拍 / 外部使用的薄封装）。
 * @param {Array<{fromX:number,fromY:number,toX:number,toY:number}>} points
 * @param {number} base_width
 * @param {Object} [options] - { storedWidths, noStartTaper, penMinWidthRatio }
 * @returns {{nodes: Array, widths: number[]}|null}
 */
export function compute_line_widths(points, base_width, options = {}) {
    if (!points || points.length < 1) return null;
    const nodeCount = _raw_nodes_into(points);
    if (nodeCount < 2) return null;
    const segCount = _widths_into(nodeCount, base_width, options);
    if (segCount !== nodeCount - 1) return null;
    const widths = new Array(segCount);
    for (let i = 0; i < segCount; i++) widths[i] = _widthW[i];
    const nodes = new Array(nodeCount);
    for (let i = 0; i < nodeCount; i++) nodes[i] = { x: _nodeX[i], y: _nodeY[i] };
    return { nodes, widths };
}

// ---- 折线采样（pen_tessellator.tessellator_render_stroke 的 pts 构建逐字移植） ----

// 採樣輸出 scratch（条带中心线 + 宽度），与 _stripX/_stripY/_stripW 共用同一组缓冲
// （expand 直接复用采样结果，不再复制一层）
let _stripCap = 0;
let _stripX = new Float64Array(0), _stripY = new Float64Array(0), _stripW = new Float64Array(0);
let _stripNX = new Float64Array(0), _stripNY = new Float64Array(0);  // 条带法线（expand 内部）
let _fanHas = new Uint8Array(0);      // 内部拐点是否插扇形
let _fanA1 = new Float64Array(0), _fanA2 = new Float64Array(0);  // 扇形两半的有向角
let _fanN1 = new Int32Array(0), _fanN2 = new Int32Array(0);     // 扇形两半的步数（0 = 该半不插）

function _ensure_strip_scratch(need) {
    if (need <= _stripCap) return;
    let cap = _stripCap > 0 ? _stripCap : 64;
    while (cap < need) cap *= 2;
    _stripCap = cap;
    _stripX = new Float64Array(cap);
    _stripY = new Float64Array(cap);
    _stripW = new Float64Array(cap);
    _stripNX = new Float64Array(cap);
    _stripNY = new Float64Array(cap);
    _fanHas = new Uint8Array(cap);
    _fanA1 = new Float64Array(cap);
    _fanA2 = new Float64Array(cap);
    _fanN1 = new Int32Array(cap);
    _fanN2 = new Int32Array(cap);
}

/**
 * 折线节点 + 每段宽度 → 采样点序列写入 scratch `_stripX/_stripY/_stripW`，返回采样点数。
 * 与 pen_tessellator.tessellator_render_stroke 内部构建的 pts 逐点一致：
 * 首段从起点线性到中点，后续段以前段中点/本段 from 为控制点二次贝塞尔到本段中点，
 * 末段追加 4 步直线收尾到线段终点。算术表达式与原实现逐字相同。
 * @param {number} nodeCount - 折线节点数（≥ 2，scratch `_nodeX/_nodeY` 内）
 * @param {number} segCount - 每段宽度数（scrust `_widthW` 内，≥ 1）
 * @param {Object} [options] - { scaleRatio=1, subdivisions=8, tail=true }
 * @returns {number} 采样点数
 */
function _sample_ribbon_into(nodeCount, segCount, options = {}) {
    const scaleRatio = options.scaleRatio ?? 1;
    const subdivisions = options.subdivisions ?? SUBDIVISIONS;
    const tail = options.tail !== false;
    if (nodeCount < 2 || segCount < 1) return 0;
    // 最大可能采样数：1 + subdivisions × segCount(+ tail 4)，按此一次性备好 scratch
    _ensure_strip_scratch(1 + subdivisions * segCount + (tail ? TAIL_STEPS : 0));

    const nx = _nodeX, ny = _nodeY, wd = _widthW;
    const sx = _stripX, sy = _stripY, sw = _stripW;
    const len = segCount;
    let out = 0;

    for (let i = 0; i < len; i++) {
        const prevW = i > 0 ? wd[i - 1] * scaleRatio : wd[i] * scaleRatio;
        const curW = wd[i] * scaleRatio;

        let s0x, s0y, cx, cy, ex, ey;
        if (i === 0) {
            s0x = nx[0]; s0y = ny[0];
            ex = (nx[0] + nx[1]) / 2; ey = (ny[0] + ny[1]) / 2;
            cx = s0x; cy = s0y;
            sx[out] = s0x; sy[out] = s0y; sw[out] = curW;
            out++;
        } else {
            s0x = (nx[i - 1] + nx[i]) / 2; s0y = (ny[i - 1] + ny[i]) / 2;
            ex = (nx[i] + nx[i + 1]) / 2; ey = (ny[i] + ny[i + 1]) / 2;
            cx = nx[i]; cy = ny[i];
        }

        for (let j = 1; j <= subdivisions; j++) {
            const t = j / subdivisions;
            const w = prevW + (curW - prevW) * t;
            let px, py;
            if (i === 0) {
                px = s0x + (ex - s0x) * t;
                py = s0y + (ey - s0y) * t;
            } else {
                const omt = 1 - t;
                px = omt * omt * s0x + 2 * omt * t * cx + t * t * ex;
                py = omt * omt * s0y + 2 * omt * t * cy + t * t * ey;
            }
            sx[out] = px; sy[out] = py; sw[out] = w;
            out++;
        }

        if (tail && i === len - 1) {
            const mx = ex, my = ey;
            const tx = nx[len], ty = ny[len];
            for (let j = 1; j <= TAIL_STEPS; j++) {
                const t = j / TAIL_STEPS;
                sx[out] = mx + (tx - mx) * t; sy[out] = my + (ty - my) * t; sw[out] = curW;
                out++;
            }
        }
    }

    return out;
}

/**
 * 折线节点 + 每段宽度 → 采样点序列（x, y, w）。
 * 与 pen_tessellator.tessellator_render_stroke 内部构建的 pts 逐点一致：
 * 首段从起点线性到中点，后续段以前段中点/本段 from 为控制点二次贝塞尔到本段中点，
 * 末段追加 4 步直线收尾到线段终点。
 * @param {Array<{x:number,y:number}>} nodes
 * @param {number[]} widths - 每段宽度（长度 = nodes.length - 1）
 * @param {Object} [options] - { scaleRatio=1, subdivisions=8, tail=true }
 * @returns {Array<{x:number,y:number,w:number}>}
 */
export function sample_ribbon_points(nodes, widths, options = {}) {
    const scaleRatio = options.scaleRatio ?? 1;
    const subdivisions = options.subdivisions ?? SUBDIVISIONS;
    const tail = options.tail !== false;
    const len = widths.length;
    if (!nodes || nodes.length < 2 || len < 1) return [];

    // 与原实现一致：内层循环越界读 nodes[i+1] → TypeError（这里显式复现同一访问，
    // 使公开 API 在「widths 比 nodes-1 长」的病态输入下仍抛同样的错）
    if (len > nodes.length - 1) void nodes[len].x;

    _ensure_node_scratch(nodes.length);
    for (let i = 0; i < nodes.length; i++) {
        _nodeX[i] = nodes[i].x;
        _nodeY[i] = nodes[i].y;
    }
    for (let i = 0; i < len; i++) _widthW[i] = widths[i];
    const count = _sample_ribbon_into(nodes.length, len, { scaleRatio, subdivisions, tail });
    const pts = new Array(count);
    for (let i = 0; i < count; i++) pts[i] = { x: _stripX[i], y: _stripY[i], w: _stripW[i] };
    return pts;
}

// ---- 三角带展开 ----

/** 端帽细分数解析：非有限 / <1 → 默认；>CAP_SEGMENTS_MAX → 钳制 */
function _resolve_cap_segments(value) {
    const n = Number(value);
    if (!Number.isFinite(n) || n < 1) return CAP_SEGMENTS;
    return Math.min(CAP_SEGMENTS_MAX, Math.floor(n));
}

// ---- R2：帽扇形 sin/cos 查表（按 K = capSegments 缓存一份） ----
// 表项就是原实现的**同一表达式**（不做任何等价改写，故与直接调用 Math.cos/Math.sin
// **逐位相同**；测试对 K = 1..64 全表断言「差异 0」）：
//   起点帽 _CAP_COS[j] = Math.cos(+j*(π/K))，_CAP_SIN[j] = Math.sin(+j*(π/K))
//   终点帽 _CAP_COSN[j] = Math.cos(-j*(π/K))，_CAP_SINN[j] = Math.sin(-j*(π/K))
// K 只会取 1..CAP_SEGMENTS_MAX，故表固定缓存、不随笔画数量增长。
const _CAP_COS = new Float64Array(CAP_SEGMENTS_MAX + 1);
const _CAP_SIN = new Float64Array(CAP_SEGMENTS_MAX + 1);
const _CAP_COSN = new Float64Array(CAP_SEGMENTS_MAX + 1);
const _CAP_SINN = new Float64Array(CAP_SEGMENTS_MAX + 1);
let _capTrigK = -1;
function _ensure_cap_trig(k) {
    if (_capTrigK === k) return;
    const step = Math.PI / k;
    for (let j = 1; j <= k; j++) {
        const pos = j * step, neg = -j * step;
        _CAP_COS[j] = Math.cos(pos); _CAP_SIN[j] = Math.sin(pos);
        _CAP_COSN[j] = Math.cos(neg); _CAP_SINN[j] = Math.sin(neg);
    }
    _capTrigK = k;
}

// ---- R2：边侧 / 三角带索引模式表（与采样数无关的常量模式，跨笔 / 跨调用复用） ----
// quad 索引模式：段 i（采样点 i → i+1）→ (2i, 2i+1, 2i+2) (2i+1, 2i+3, 2i+2)
let _sidePat = new Float32Array(0);
let _sidePatLen = 0;
function _ensure_side_pattern(len) {
    if (len <= _sidePatLen) return;
    let cap = _sidePatLen > 0 ? _sidePatLen : 256;
    while (cap < len) cap *= 2;
    const arr = new Float32Array(cap);
    for (let i = 0; i < cap; i += 2) { arr[i] = -1; arr[i + 1] = 1; }
    _sidePat = arr;
    _sidePatLen = cap;
}

let _idxPat = new Uint32Array(0);
let _idxPatSegs = 0;
function _ensure_index_pattern(segs) {
    if (segs <= _idxPatSegs) return;
    let cap = _idxPatSegs > 0 ? _idxPatSegs : 64;
    while (cap < segs) cap *= 2;
    const arr = new Uint32Array(cap * 6);
    for (let i = 0; i < cap; i++) {
        const a = i * 2, o = i * 6;
        arr[o] = a; arr[o + 1] = a + 1; arr[o + 2] = a + 2;
        arr[o + 3] = a + 1; arr[o + 4] = a + 3; arr[o + 5] = a + 2;
    }
    _idxPat = arr;
    _idxPatSegs = cap;
}

/** 端点可加帽判据：坐标与线宽均有限（NaN 不得进入 GPU buffer） */
function _cap_endpoint(i) {
    return Number.isFinite(_stripX[i]) && Number.isFinite(_stripY[i]) && Number.isFinite(_stripW[i]);
}

/**
 * 采样点序列 → 三角带顶点 / 索引数据（展开由着色器完成，这里只给中心线数据）。
 * 每个采样点产出 2 个顶点（法线 ± 侧），索引按 (2i,2i+1,2i+2) (2i+1,2i+3,2i+2) 组合。
 *
 * R2 实现说明（**输出与旧实现逐字节一致**）：旧实现先构建 5 个 JS 数组（seqX..seqNY）
 * 再逐元素发射；本实现把同一条链路拆成「法线 + 扇形决策」pass 与「发射」pass，中间
 * 结果全部落在模块级 scratch（`_stripNX/_stripNY`、`_fanHas/_fanA1/_fanA2/_fanN1/_fanN2`），
 * 发射前一次算出总采样数即可分配定长输出，JS 数组与逐点临时对象全部消失。
 *
 * options.lineCap === 'round' 时在两端追加零长扇形帽（半径 = 端点 line_width/2）；
 * options.lineJoin === 'round' 时在内部拐角外侧补扇形（R1：外楔形扇区面积
 * sweep·r²/2 < JOIN_MIN_GAP_AREA 的近平直顶点跳过，缺口远小于 1px AA 容差，
 * 见测试「R1 — 近平直顶点跳过 join 扇形」）。帽 / 连接只追加采样点，
 * 不改动条带采样点的 position/normal/width/side/color（默认 butt/bevel 与旧行为
 * 逐字节一致）。options.capSegments 可调端帽细分数（默认 CAP_SEGMENTS）。
 * @param {Array<{x:number,y:number,w:number}>} points
 * @param {number} colorU32 - packed RGBA8
 * @param {Object} [options] - { lineCap, lineJoin, capSegments }
 * @returns {Object|null} 顶点数据；points.length < 2 时返回 null
 */
export function expand_triangle_strip(points, colorU32, options = {}) {
    const n = points.length;
    if (n < 2) return null;
    _ensure_strip_scratch(n);
    for (let i = 0; i < n; i++) {
        const p = points[i];
        _stripX[i] = p.x; _stripY[i] = p.y; _stripW[i] = p.w;
    }
    const total = _plan_strip(n, options);
    if (total < 2) return null;

    const positions = new Float32Array(total * 4);
    const normals = new Float32Array(total * 4);
    const lineWidths = new Float32Array(total * 2);
    const sides = new Float32Array(total * 2);
    const colors = new Uint32Array(total * 2);
    const indices = new Uint32Array((total - 1) * 6);
    _emit_strip(n, total, colorU32, options, {
        positions, normals, lineWidths, sides, colors, indices,
        vertexOffset: 0, indexOffset: 0,
    });

    return {
        positions,
        normals,
        lineWidths,
        sides,
        colors,
        indices,
        vertexCount: total * 2,
        indexCount: indices.length,
        sampleCount: total,
        triangleCount: (total - 1) * 2,
        lineCap: options.lineCap === 'round' ? 'round' : 'butt',
        lineJoin: options.lineJoin === 'round' ? 'round' : 'bevel',
        erase: false,
    };
}

/** 发射 sink：顶点 / 索引数据（合并组的 6 个 buffer）+ 当前笔的顶点 / 索引偏移 + 容量上界 */
function _make_sink(group) {
    return {
        group,
        positions: group.positions,
        normals: group.normals,
        lineWidths: group.lineWidths,
        sides: group.sides,
        colors: group.colors,
        indices: group.indices,
        vertexOffset: 0,
        indexOffset: 0,
        vertexLimit: group.vertexCount,
        indexLimit: group.indexCount,
    };
}

/**
 * 条带规划趟：输入为 scratch `_stripX/_stripY/_stripW` 内的 n 个采样点。
 * 计算条带法线（`_stripNX/_stripNY`）与内部拐角扇形决策（`_fanHas/_fanA1/_fanA2/
 * _fanN1/_fanN2`），返回总采样数（条带 + 两端帽 + 扇形）。不分配 / 不写输出数组，
 * 供 build_stroke_geometry 的「计数趟」与展开前定长分配共用。
 */
function _plan_strip(n, options) {
    const roundCap = options.lineCap === 'round';
    const roundJoin = options.lineJoin === 'round';
    const capSegments = _resolve_cap_segments(options.capSegments);
    const capStep = Math.PI / capSegments;

    const sx = _stripX, sy = _stripY, sw = _stripW;
    const cnx = _stripNX, cny = _stripNY;

    // ---- 1) 条带：逐采样点中心线 + 法线（与平头实现逐字节一致） ----
    // 法线先于帽 / 连接采样插入之前计算 → 条带部分不受插入影响。
    // `_tangent_at` 内联（中心差分；退化时回退 DEGENERATE_NORMAL=(1,0)）
    for (let i = 0; i < n; i++) {
        let dx, dy;
        if (i === 0) {
            dx = sx[1] - sx[0];
            dy = sy[1] - sy[0];
        } else if (i === n - 1) {
            dx = sx[i] - sx[i - 1];
            dy = sy[i] - sy[i - 1];
        } else {
            dx = sx[i + 1] - sx[i - 1];
            dy = sy[i + 1] - sy[i - 1];
        }
        const len2 = dx * dx + dy * dy;
        let tx, ty;
        if (!Number.isFinite(len2) || len2 < NORMAL_EPSILON) {
            // 退化：切线回退 DEGENERATE_NORMAL=(1,0) → 法线 = (-t.y, t.x)
            // （注意 -0：与原实现逐位一致，-0 与 +0 的 Float32 位模式不同）
            tx = DEGENERATE_NORMAL.x; ty = DEGENERATE_NORMAL.y;
        } else {
            const inv = 1 / Math.sqrt(len2);
            tx = dx * inv; ty = dy * inv;
        }
        cnx[i] = -ty; cny[i] = tx;
    }

    // ---- 2) 内部拐角外侧扇形决策（-n_(i-1) 经 -n_i 旋转至 -n_(i+1)） ----
    // 一次算完写入 scratch，供「计数」与「发射」共用 → 两趟之间不会出现判据分歧。
    let fanSamples = 0;
    if (roundJoin) {
        // 端点（0 / n-1）永不插扇形：显式清零（scratch 跨调用复用，区间外不得残留旧值）
        _fanHas[0] = 0;
        _fanHas[n - 1] = 0;
        for (let i = 1; i < n - 1; i++) {
            _fanHas[i] = 0;
            // 与端帽同一契约：非有限拐点不插扇形（扇形采样会复制该拐点的位置 / 宽度，
            // 否则 NaN 会被复制多份进 GPU buffer；生产路径已由 _sanitize_* 保证有限）
            if (!_cap_endpoint(i)) continue;
            const ax = -cnx[i - 1], ay = -cny[i - 1];  // A = -n_(i-1)：外侧楔形扇形起点
            const mx = -cnx[i], my = -cny[i];          // M = -n_i：外侧楔形角平分方向
            const bx = -cnx[i + 1], by = -cny[i + 1];  // B = -n_(i+1)：外侧楔形扇形终点
            const a1 = Math.atan2(ax * my - ay * mx, ax * mx + ay * my);
            const a2 = Math.atan2(mx * by - my * bx, mx * bx + my * by);
            const total = Math.abs(a1) + Math.abs(a2);
            // 直线（无扫掠）或病态折返（≥2π 自重叠全盘扫掠）→ 不插扇形
            if (!(total > JOIN_MIN_SWEEP) || total >= JOIN_MAX_SWEEP) continue;
            // R1：近平直顶点——外楔形扇区面积 sweep·r²/2 低于阈值时缺口远小于 1px AA
            // 容差（缺口面积是三次方量级、深度 ≤ r·sweep/2 < 0.01/r px），跳过扇形以
            // 避免「每点 4 个零长扇形采样」把平滑笔画的采样 / 三角形放大一个量级。
            // 半径取拐点线宽/2（扇形半径本身）；判据随 r² 缩放，发丝线/粗线各自自洽。
            const cornerRadius = sw[i] * 0.5;
            if (total * cornerRadius * cornerRadius * 0.5 < JOIN_MIN_GAP_AREA) continue;
            // 扇形采样：显式推送起点 A 与终点 B，中间点按 a1/a2 精确等分（末点精确落在
            // M / B，无累积误差）；步长 ≤ capStep → 每个扇形 quad 的旋转角小，三角形
            // 切片完整铺满楔形。N=0 表示「该半不插」（a2 ≤ eps 时显式补 B）。
            const n1 = Math.abs(a1) > JOIN_MIN_SWEEP ? Math.max(1, Math.ceil(Math.abs(a1) / capStep)) : 0;
            const n2 = Math.abs(a2) > JOIN_MIN_SWEEP ? Math.max(1, Math.ceil(Math.abs(a2) / capStep)) : 0;
            _fanHas[i] = 1;
            _fanA1[i] = a1; _fanA2[i] = a2;
            _fanN1[i] = n1; _fanN2[i] = n2;
            fanSamples += 2 + n1 + (n2 > 0 ? n2 : 1);
        }
    }

    // ---- 3) 计数：条带 + 两端帽 + 扇形 ----
    const capStart = (roundCap && _cap_endpoint(0)) ? capSegments : 0;
    const capEnd = (roundCap && _cap_endpoint(n - 1)) ? capSegments : 0;
    return n + capStart + capEnd + fanSamples;
}

/**
 * 条带发射趟：把 `_plan_strip` 已规划的条带写进 sink（sink.vertexOffset / indexOffset
 * 为该笔在合并组内的偏移，单笔展开为 0）。
 * @param {number} n - 条带采样点数（scratch `_stripX/_stripY/_stripW` 内）
 * @param {number} total - `_plan_strip` 返回的本笔总采样数（条带 + 两端帽 + 扇形）
 */
function _emit_strip(n, total, colorU32, options, sink) {
    const roundCap = options.lineCap === 'round';
    const roundJoin = options.lineJoin === 'round';
    const capSegments = _resolve_cap_segments(options.capSegments);

    const sx = _stripX, sy = _stripY, sw = _stripW;
    const cnx = _stripNX, cny = _stripNY;
    const positions = sink.positions, normals = sink.normals, lineWidths = sink.lineWidths;

    const capStart = (roundCap && _cap_endpoint(0)) ? capSegments : 0;
    const capEnd = (roundCap && _cap_endpoint(n - 1)) ? capSegments : 0;

    const vBase = sink.vertexOffset;   // 顶点基偏移（= 组内已发射采样数 × 2）
    const iBase = sink.indexOffset;    // 索引基偏移

    // 防御：发射趟的 total 必须与计数趟一致（同一实现的两次运行）。不一致时 buffer
    // 会越界截断（typed array 越界写被静默丢弃），故这里立刻抛错而不是写坏数据。
    if (vBase + total * 2 > sink.vertexLimit || iBase + (total - 1) * 6 > sink.indexLimit) {
        throw new Error('wgpu-stroke-geometry: 发射趟与计数趟采样数不一致（合并 buffer 越界）');
    }

    // 边侧：常量交替模式（-1, +1, -1, +1, ...）→ 模式表 set（本机 memmove）
    _ensure_side_pattern(total * 2);
    sink.sides.set(_sidePat.subarray(0, total * 2), vBase);
    // 颜色：每采样点两顶点同色 → 区间 fill
    sink.colors.fill(colorU32, vBase, vBase + total * 2);

    // ---- 顶点发射（每采样点 2 顶点；quad = 2 三角，链式连续） ----
    // 顺序：起点帽（K 个，法线 n0+j·π 递减至 n0+δ）→ 条带 + 内部拐角扇形 → 终点帽
    let s = 0;  // 采样点游标（本笔内 0 起）

    // 4a) 起点帽：前置 capSegments 个采样，法线自 n0+π 递减至 n0+δ；
    //     与条带首采样的 quad 覆盖 [0, δ] 扇形 → 合计 [0, π]，零裂缝
    if (capStart > 0) {
        _ensure_cap_trig(capSegments);
        const px = sx[0], py = sy[0], pw = sw[0];
        const nx0 = cnx[0], ny0 = cny[0];
        for (let j = capSegments; j >= 1; j--) {
            const c = _CAP_COS[j], sn = _CAP_SIN[j];
            _emit_sample(positions, normals, lineWidths, vBase + s * 2, px, py,
                nx0 * c - ny0 * sn, nx0 * sn + ny0 * c, pw);
            s++;
        }
    }

    // 4b) 条带 + 内部拐角外侧扇形
    for (let i = 0; i < n; i++) {
        // 条带采样：position / normal / width 全部来自 scratch（发射内联，避免逐点
        // 函数调用的 double→HeapNumber 装箱开销）
        {
            const px = sx[i], py = sy[i], nx = cnx[i], ny = cny[i], pw = sw[i];
            const v = vBase + s * 2, o4 = v * 2;
            positions[o4] = px; positions[o4 + 1] = py; positions[o4 + 2] = px; positions[o4 + 3] = py;
            normals[o4] = nx; normals[o4 + 1] = ny; normals[o4 + 2] = nx; normals[o4 + 3] = ny;
            lineWidths[v] = pw; lineWidths[v + 1] = pw;
            s++;
        }
        // roundJoin 关闭时不读 _fanHas（该 scratch 本轮未写入，不得依赖旧值）
        if (!roundJoin || i === 0 || i === n - 1 || !_fanHas[i]) continue;
        const px = sx[i], py = sy[i], pw = sw[i];
        const ax = -cnx[i - 1], ay = -cny[i - 1];
        const mx = -cnx[i], my = -cny[i];
        const bx = -cnx[i + 1], by = -cny[i + 1];
        const a1 = _fanA1[i], a2 = _fanA2[i];
        const n1 = _fanN1[i], n2 = _fanN2[i];
        // A
        _emit_sample(positions, normals, lineWidths, vBase + s * 2, px, py, ax, ay, pw);
        s++;
        if (n1 > 0) {
            for (let j = 1; j <= n1; j++) {
                const ang = a1 * (j / n1);
                const c = Math.cos(ang), sn = Math.sin(ang);
                _emit_sample(positions, normals, lineWidths, vBase + s * 2, px, py,
                    ax * c - ay * sn, ax * sn + ay * c, pw);
                s++;
            }
        }
        if (n2 > 0) {
            for (let j = 1; j <= n2; j++) {
                const ang = a2 * (j / n2);
                const c = Math.cos(ang), sn = Math.sin(ang);
                _emit_sample(positions, normals, lineWidths, vBase + s * 2, px, py,
                    mx * c - my * sn, mx * sn + my * c, pw);
                s++;
            }
        } else {
            _emit_sample(positions, normals, lineWidths, vBase + s * 2, px, py, bx, by, pw);
            s++;
        }
        // 条带采样点 i 的副本：使 Q_i（副本 → 采样 i+1）逐字节保留。
        // 注意不可让扇形终点 B(-n_(i+1)) 直接接采样 i+1(n_(i+1))——法线旋转 180° 的
        // quad 两三角会互相重叠并遗留空洞（数值验证过的破面）；经副本回转后所有
        // 零长 quad 旋转 < π，且原条带 quad 一个不少 → 圆头结果 ⊇ 平头结果。
        _emit_sample(positions, normals, lineWidths, vBase + s * 2, px, py, cnx[i], cny[i], pw);
        s++;
    }

    // 4c) 终点帽：追加 capSegments 个采样，法线自 n_end-δ 递减至 n_end-π
    if (capEnd > 0) {
        _ensure_cap_trig(capSegments);
        const last = n - 1;
        const px = sx[last], py = sy[last], pw = sw[last];
        const nxE = cnx[last], nyE = cny[last];
        for (let j = 1; j <= capSegments; j++) {
            const c = _CAP_COSN[j], sn = _CAP_SINN[j];
            _emit_sample(positions, normals, lineWidths, vBase + s * 2, px, py,
                nxE * c - nyE * sn, nxE * sn + nyE * c, pw);
            s++;
        }
    }

    // ---- 索引：quad 链（每 quad 2 三角，链式连续；基偏移 = 组内顶点偏移） ----
    // quad q 的 6 个索引 = (a, a+1, a+2, a+1, a+3, a+2)，a = vBase + 2q
    const indices = sink.indices;
    let ii = iBase;
    const quads = total - 1;
    for (let q = 0; q < quads; q++) {
        const a = vBase + q * 2;
        indices[ii] = a; indices[ii + 1] = a + 1; indices[ii + 2] = a + 2;
        indices[ii + 3] = a + 1; indices[ii + 4] = a + 3; indices[ii + 5] = a + 2;
        ii += 6;
    }

    // 推进 sink 游标（供同一组内下一笔继续追加）
    sink.vertexOffset = vBase + total * 2;
    sink.indexOffset = iBase + quads * 6;
    return total;
}

/** 发射一个采样点的 2 个顶点（± 侧）：position / normal / line_width；side 与 color 已批量填充 */
function _emit_sample(positions, normals, lineWidths, v, px, py, nx, ny, w) {
    const o4 = v * 2;
    positions[o4] = px; positions[o4 + 1] = py; positions[o4 + 2] = px; positions[o4 + 3] = py;
    normals[o4] = nx; normals[o4 + 1] = ny; normals[o4 + 2] = nx; normals[o4 + 3] = ny;
    lineWidths[v] = w; lineWidths[v + 1] = w;
}

// ---- 单笔画 → 顶点数据 ----

/** 非有限坐标用最近一个有限坐标兜底（新增防御：GPU buffer 不接受 NaN）；就地消毒 scratch */
// ---- ellipse outline geometry (Canvas2D parity) ----

function _ellipse_fuzzy_contains(r1, r2, percent) {
    if (!r1 || !r2) return null;
    const vals = [r1.x, r1.y, r1.w, r1.h, r2.x, r2.y, r2.w, r2.h, percent];
    for (let i = 0; i < vals.length; i++) {
        if (!Number.isFinite(vals[i])) return null;
    }
    const ix = Math.max(r1.x, r2.x);
    const iy = Math.max(r1.y, r2.y);
    const ix2 = Math.min(r1.x + r1.w, r2.x + r2.w);
    const iy2 = Math.min(r1.y + r1.h, r2.y + r2.h);
    const iw = Math.max(0, ix2 - ix);
    const ih = Math.max(0, iy2 - iy);
    if (iw === 0 || ih === 0) return null;
    const a1 = r1.w * r1.h;
    const a2 = r2.w * r2.h;
    const minA = Math.min(a1, a2);
    if (!(minA > 0)) return null;
    if ((iw * ih) / minA * 100 < percent) return null;
    return a1 >= a2 ? 'r1cr2' : 'r2cr1';
}

function _ellipse_finite_number(value) {
    return typeof value === 'number' && Number.isFinite(value);
}

function _ellipse_valid_segment(seg) {
    return !!seg
        && _ellipse_finite_number(seg.fromX)
        && _ellipse_finite_number(seg.fromY)
        && _ellipse_finite_number(seg.toX)
        && _ellipse_finite_number(seg.toY)
        && _ellipse_finite_number(seg.lineWidth);
}

function _ellipse_push_vertex(out, x, y, w, colorU32) {
    const v = out.vertexCount; // current vertex index
    const o4 = v * 2;           // positions/normals float offset (2 floats per vertex)
    out.positions[o4] = x;
    out.positions[o4 + 1] = y;
    out.positions[o4 + 2] = x;
    out.positions[o4 + 3] = y;
    out.normals[o4] = 0;
    out.normals[o4 + 1] = 0;
    out.normals[o4 + 2] = 0;
    out.normals[o4 + 3] = 0;
    out.lineWidths[v] = w;
    out.lineWidths[v + 1] = w;
    out.sides[v] = 0;
    out.sides[v + 1] = 0;
    out.colors[v] = colorU32;
    out.colors[v + 1] = colorU32;
    out.vertexCount = v + 2;
    return v; // vertex index of first vertex in sample pair
}

function _ellipse_push_tri(out, a, b, c) {
    const o = out.indexCount;
    out.indices[o] = a;
    out.indices[o + 1] = b;
    out.indices[o + 2] = c;
    out.indexCount = o + 3;
}

function _ellipse_push_quad(out, a, b, c, d) {
    _ellipse_push_tri(out, a, b, c);
    _ellipse_push_tri(out, a, c, d);
}

function _ellipse_circle_geometry(cx, cy, radius, colorU32, segments = 24) {
    const r = Math.max(0.5, radius);
    const segs = Math.max(8, segments | 0);
    const vertexCount = (1 + segs) * 2;
    const indexCount = segs * 3;
    const out = {
        positions: new Float32Array(vertexCount * 2),
        normals: new Float32Array(vertexCount * 2),
        lineWidths: new Float32Array(vertexCount),
        sides: new Float32Array(vertexCount),
        colors: new Uint32Array(vertexCount),
        indices: new Uint32Array(indexCount),
        vertexCount: 0,
        indexCount: 0,
        sampleCount: 1 + segs,
        triangleCount: segs,
    };
    // Filled circle: width encodes diameter so shader halfWidth (lineWidth*0.5) = radius.
    // side=0 and normal=0 => no expansion.
    const w = r * 2;
    const center = _ellipse_push_vertex(out, cx, cy, w, colorU32);
    let firstRing = -1;
    let prevRing = -1;
    for (let i = 0; i < segs; i++) {
        const a = (i / segs) * Math.PI * 2;
        const ring = _ellipse_push_vertex(out, cx + Math.cos(a) * r, cy + Math.sin(a) * r, w, colorU32);
        if (firstRing < 0) firstRing = ring;
        if (prevRing >= 0) {
            _ellipse_push_tri(out, center, prevRing, ring);
        }
        prevRing = ring;
    }
    _ellipse_push_tri(out, center, prevRing, firstRing);
    return out;
}

function _ellipse_outline_geometry_from_segments(segments, colorU32) {
    if (!Array.isArray(segments) || segments.length === 0) return null;

    // FuzzyContains node filtering (Canvas2D parity)
    const filtered = [];
    let prevRect = null;
    for (let i = 0; i < segments.length; i++) {
        const s = segments[i];
        if (!_ellipse_valid_segment(s)) continue;
        const hw = Math.max(0.5, s.lineWidth) / 2;
        const rect = {
            x: Math.min(s.fromX, s.toX) - hw,
            y: Math.min(s.fromY, s.toY) - hw,
            w: Math.abs(s.toX - s.fromX) + hw * 2,
            h: Math.abs(s.toY - s.fromY) + hw * 2,
        };
        const fc = prevRect ? _ellipse_fuzzy_contains(prevRect, rect, 95) : null;
        if (fc === 'r1cr2') continue;
        if (fc === 'r2cr1') filtered.pop();
        filtered.push(s);
        prevRect = rect;
    }

    const nSeg = filtered.length;
    if (nSeg === 0) return null;

    // Build nodes (Canvas2D parity)
    let nodes;
    if (nSeg < 3) {
        nodes = [];
        for (let i = 0; i < nSeg; i++) {
            if (i === 0) nodes.push({ x: filtered[i].fromX, y: filtered[i].fromY, w: filtered[i].lineWidth });
            nodes.push({ x: filtered[i].toX, y: filtered[i].toY, w: filtered[i].lineWidth });
        }
    } else {
        const raw = filtered.map((s) => ({
            x: (s.fromX + s.toX) / 2,
            y: (s.fromY + s.toY) / 2,
            w: s.lineWidth,
        }));
        raw[0] = { x: filtered[0].fromX, y: filtered[0].fromY, w: filtered[0].lineWidth };
        raw[raw.length - 1] = {
            x: filtered[filtered.length - 1].toX,
            y: filtered[filtered.length - 1].toY,
            w: filtered[filtered.length - 1].lineWidth,
        };
        const smoothPts = [];
        for (let i = 0; i < raw.length - 1; i++) {
            const p0 = raw[Math.max(0, i - 1)];
            const p1 = raw[i];
            const p2 = raw[i + 1];
            const p3 = raw[Math.min(raw.length - 1, i + 2)];
            const c1 = { x: p1.x + (p2.x - p0.x) / 6, y: p1.y + (p2.y - p0.y) / 6 };
            const c2 = { x: p2.x - (p3.x - p1.x) / 6, y: p2.y - (p3.y - p1.y) / 6 };
            const mx = (p1.x + 3 * c1.x + 3 * c2.x + p2.x) / 8;
            const my = (p1.y + 3 * c1.y + 3 * c2.y + p2.y) / 8;
            const mw = p1.w * 0.75 + p2.w * 0.25;
            if (i === 0) {
                smoothPts.push({ x: p1.x, y: p1.y, w: p1.w });
                smoothPts.push({ x: mx, y: my, w: mw });
            } else {
                smoothPts.push({ x: mx, y: my, w: mw });
            }
        }
        smoothPts.push({ x: raw[raw.length - 1].x, y: raw[raw.length - 1].y, w: raw[raw.length - 1].w });
        nodes = smoothPts;
    }

    const m = nodes.length;
    if (m < 2) {
        if (m === 1) {
            const n0 = nodes[0];
            if (!_ellipse_finite_number(n0.x) || !_ellipse_finite_number(n0.y) || !_ellipse_finite_number(n0.w)) return null;
            return _ellipse_circle_geometry(n0.x, n0.y, Math.max(0.5, n0.w) / 2, colorU32);
        }
        return null;
    }

    // Build outer tangent quads (Canvas2D parity)
    const segs = [];
    for (let i = 0; i < m - 1; i++) {
        const n0 = nodes[i];
        const n1 = nodes[i + 1];
        const dx = n1.x - n0.x;
        const dy = n1.y - n0.y;
        const len = Math.hypot(dx, dy);
        if (!Number.isFinite(len) || len < 0.5) continue;
        const r0 = Math.max(0.5, n0.w) / 2;
        const r1 = Math.max(0.5, n1.w) / 2;

        const Vx = dx / len;
        const Vy = dy / len;
        const Px = -Vy;
        const Py = Vx;

        const dr = r1 - r0;
        const drSqOverL = (dr * dr) / (len * len);
        let t1x;
        let t1y;
        let t2x;
        let t2y;
        if (drSqOverL < 1) {
            const k = Math.sqrt(1 - drSqOverL);
            const pComp = -(dr / len);
            t1x = Vx * pComp + Px * k;
            t1y = Vy * pComp + Py * k;
            t2x = Vx * pComp - Px * k;
            t2y = Vy * pComp - Py * k;
        } else {
            t1x = Px; t1y = Py;
            t2x = -Px; t2y = -Py;
        }

        segs.push({
            A: { x: n0.x + t1x * r0, y: n0.y + t1y * r0 },
            B: { x: n1.x + t1x * r1, y: n1.y + t1y * r1 },
            C: { x: n1.x + t2x * r1, y: n1.y + t2y * r1 },
            D: { x: n0.x + t2x * r0, y: n0.y + t2y * r0 },
            w0: r0 * 2,
            w1: r1 * 2,
        });
    }

    const k = segs.length;
    if (k === 0) {
        // No valid quads: for a single-node/dot input (one degenerate segment), return a circle mesh.
        // For fully filtered/invalid input or degenerate zero-length multi-segment strokes, return null.
        if (nSeg === 1 && m >= 1) {
            const s0 = filtered[0];
            const isDot = s0.fromX === s0.toX && s0.fromY === s0.toY;
            if (isDot) {
                const n0 = nodes[0];
                if (_ellipse_finite_number(n0.x) && _ellipse_finite_number(n0.y) && _ellipse_finite_number(n0.w)) {
                    return _ellipse_circle_geometry(n0.x, n0.y, Math.max(0.5, n0.w) / 2, colorU32);
                }
            }
        }
        return null;
    }

    // Allocate: 4 samples per quad + (1+circleSegs) per node circle
    const circleSegs = 24;
    const quadSamples = k * 4;
    const circleSamplesPerNode = 1 + circleSegs;
    const nodeCountForCircles = m;
    const totalSamples = quadSamples + nodeCountForCircles * circleSamplesPerNode;
    const totalTris = k * 2 + Math.max(0, k - 1) * 2 + nodeCountForCircles * circleSegs;
    const out = {
        positions: new Float32Array(totalSamples * 4),
        normals: new Float32Array(totalSamples * 4),
        lineWidths: new Float32Array(totalSamples * 2),
        sides: new Float32Array(totalSamples * 2),
        colors: new Uint32Array(totalSamples * 2),
        indices: new Uint32Array(totalTris * 3),
        vertexCount: 0,
        indexCount: 0,
        sampleCount: totalSamples,
        triangleCount: totalTris,
    };

    // Emit quads as polygon decomposition: quad i + join i->i+1
    const quadBase = [];
    for (let i = 0; i < k; i++) {
        const s = segs[i];
        const A = _ellipse_push_vertex(out, s.A.x, s.A.y, s.w0, colorU32);
        const B = _ellipse_push_vertex(out, s.B.x, s.B.y, s.w1, colorU32);
        const C = _ellipse_push_vertex(out, s.C.x, s.C.y, s.w1, colorU32);
        const D = _ellipse_push_vertex(out, s.D.x, s.D.y, s.w0, colorU32);
        quadBase.push({ A, B, C, D });
        _ellipse_push_quad(out, A, B, C, D);
    }
    for (let i = 0; i < k - 1; i++) {
        const q0 = quadBase[i];
        const q1 = quadBase[i + 1];
        // Join quad (B_i, A_{i+1}, D_{i+1}, C_i)
        _ellipse_push_quad(out, q0.B, q1.A, q1.D, q0.C);
    }

    // Node circles (all nodes) to avoid gaps, matching Canvas2D
    for (let i = 0; i < m; i++) {
        const n = nodes[i];
        if (!_ellipse_finite_number(n.x) || !_ellipse_finite_number(n.y) || !_ellipse_finite_number(n.w)) continue;
        const r = Math.max(0.5, n.w) / 2;
        const w = r * 2;
        const center = _ellipse_push_vertex(out, n.x, n.y, w, colorU32);
        let firstRing = -1;
        let prevRing = -1;
        for (let j = 0; j < circleSegs; j++) {
            const a = (j / circleSegs) * Math.PI * 2;
            const ring = _ellipse_push_vertex(out, n.x + Math.cos(a) * r, n.y + Math.sin(a) * r, w, colorU32);
            if (firstRing < 0) firstRing = ring;
            if (prevRing >= 0) _ellipse_push_tri(out, center, prevRing, ring);
            prevRing = ring;
        }
        if (prevRing >= 0 && firstRing >= 0) _ellipse_push_tri(out, center, prevRing, firstRing);
    }

    // Trim if we over-allocated due to skipped invalid nodes
    if (out.vertexCount !== totalSamples * 2 || out.indexCount !== totalTris * 3) {
        out.positions = out.positions.slice(0, out.vertexCount * 2);
        out.normals = out.normals.slice(0, out.vertexCount * 2);
        out.lineWidths = out.lineWidths.slice(0, out.vertexCount);
        out.sides = out.sides.slice(0, out.vertexCount);
        out.colors = out.colors.slice(0, out.vertexCount);
        out.indices = out.indices.slice(0, out.indexCount);
        out.sampleCount = out.vertexCount / 2;
        out.triangleCount = out.indexCount / 3;
    }

    return out;
}

function _ellipse_segments_for_stroke(stroke, baseWidth) {
    const pts = stroke.points;
    if (!Array.isArray(pts) || pts.length < 1) return null;
    const hasStored = Array.isArray(stroke.storedWidths) && stroke.storedWidths.length > 0;
    const hasVariable = Array.isArray(stroke.variableWidths) && stroke.variableWidths.length > 0;
    const segs = [];
    for (let i = 0; i < pts.length; i++) {
        const p = pts[i];
        if (!p) continue;
        let lw;
        if (hasStored && stroke.storedWidths[i] !== undefined) lw = stroke.storedWidths[i];
        else if (hasVariable && stroke.variableWidths[i] !== undefined) lw = stroke.variableWidths[i];
        else lw = baseWidth;
        segs.push({ fromX: p.fromX, fromY: p.fromY, toX: p.toX, toY: p.toY, lineWidth: lw });
    }
    return segs;
}

function _build_ellipse_outline_geometry(stroke, options) {
    const baseWidth = _resolve_base_width(stroke, options);
    const segs = _ellipse_segments_for_stroke(stroke, baseWidth);
    if (!segs || segs.length === 0) return null;
    const color = parse_color(stroke.color || options.penColor || WGPU_GEOMETRY_DEFAULTS.penColor);
    return _ellipse_outline_geometry_from_segments(segs, color);
}

function _sanitize_nodes_inplace(count) {
    let lx = 0, ly = 0, hasPrev = false;
    for (let i = 0; i < count; i++) {
        let x = _nodeX[i], y = _nodeY[i];
        if (!Number.isFinite(x) || !Number.isFinite(y)) {
            if (hasPrev) { x = lx; y = ly; } else { x = 0; y = 0; }
        } else {
            lx = x; ly = y; hasPrev = true;
        }
        _nodeX[i] = x; _nodeY[i] = y;
    }
}

/** 非有限宽度用前一个有限宽度兜底，负宽度钳为 0；就地消毒 scratch */
function _sanitize_widths_inplace(count, base) {
    let last = Number.isFinite(base) ? base : 0;
    for (let i = 0; i < count; i++) {
        let v = _widthW[i];
        if (!Number.isFinite(v)) v = last; else last = v;
        _widthW[i] = v < 0 ? 0 : v;
    }
}

/** RealPenManager.build_tessellated_stroke 的 dist²≥1 节点过滤（就地，返回保留节点数） */
function _filter_nodes_inplace(count) {
    let keep = 1;  // 写入游标：_nodeX[0] 恒保留
    for (let i = 1; i < count; i++) {
        const dx = _nodeX[i] - _nodeX[keep - 1];
        const dy = _nodeY[i] - _nodeY[keep - 1];
        if (dx * dx + dy * dy >= 1) {
            _nodeX[keep] = _nodeX[i];
            _nodeY[keep] = _nodeY[i];
            keep++;
        }
    }
    return keep;
}

/** stroke-renderer 的 baseLineWidth 计算（|| 链，逐字一致） */
function _resolve_base_width(stroke, options) {
    if (stroke.type === 'erase') {
        return stroke.eraserSize
            || (stroke.eraserSizeRaw / (stroke.scale || 1))
            || options.eraserSize
            || DEFAULT_ERASER_SIZE;
    }
    return stroke.lineWidth || options.penWidth || DEFAULT_PEN_WIDTH;
}

/** renderEraseStroke / 可变宽度分支的逐点宽度（stored → variable → base）写入 scratch */
function _per_point_widths_into(stroke, base, count) {
    const sw = stroke.storedWidths;
    const vw = stroke.variableWidths;
    const hasS = Array.isArray(sw) && sw.length > 0;
    const hasV = Array.isArray(vw) && vw.length > 0;
    for (let i = 0; i < count; i++) {
        if (hasS && sw[i] !== undefined) _widthW[i] = sw[i];
        else if (hasV && vw[i] !== undefined) _widthW[i] = vw[i];
        else _widthW[i] = base;
    }
    return count;
}

// ---- 合并组（draw / erase 各一个）----
// R2：合并组改为「一次分配 + 逐笔直接发射」（旧实现先给每笔分配定长数组再整体
// memcpy 合并，等于把同一批顶点数据写两遍）。逐笔采样数由趟 1 先算出来 →
// 偏移已知 → 直接写进合并 buffer；每笔边界同样少 1 个 quad（索引恒等式不变）。
let _planCap = 0;
let _planSamples = new Int32Array(0);   // 每笔的采样点数（0 = 无效笔画，跳过发射）

function _ensure_plan_scratch(count) {
    if (count <= _planCap) return;
    let cap = _planCap > 0 ? _planCap : 64;
    while (cap < count) cap *= 2;
    _planCap = cap;
    _planSamples = new Int32Array(cap);
}

/** 分配一个空的合并组（buffer 定长；content 由发射趟填充） */
function _alloc_group(samples, indexCount, triangleCount, strokeCount, isErase, options) {
    const group = {
        positions: new Float32Array(samples * 4),
        normals: new Float32Array(samples * 4),
        lineWidths: new Float32Array(samples * 2),
        sides: new Float32Array(samples * 2),
        colors: new Uint32Array(samples * 2),
        indices: new Uint32Array(indexCount),
        vertexCount: samples * 2,
        indexCount,
        sampleCount: samples,
        strokeCount,
        triangleCount,
        lineCap: options.lineCap === 'round' ? 'round' : 'butt',
        lineJoin: options.lineJoin === 'round' ? 'round' : 'bevel',
        erase: isErase === true,
    };
    if (isErase) {
        // 擦除组：标注 erase 与 eraserSize（同组可能多尺寸，取最大并保留逐笔数组）
        group.eraserSizes = [];
        group.eraserSize = 0;
    }
    return group;
}

/**
 * 单笔画流水线：折线分支（pen effect / 逐点宽度 / 常量宽度）→ 消毒 → 采样 → 规划 / 发射。
 * 分支顺序与 stroke-renderer.renderStrokesToContext + RealPenManager 一致：
 *   1) draw 且 penEffectMode≠off  → tessellator 路径（存储宽度 / 过滤+重算 / limited 常量）
 *   2) storedWidths|variableWidths → 逐点宽度（无收尾）
 *   3) 否则                       → 常量宽度（无收尾）
 * 擦除 stroke 恒走逐点宽度路径（eraser.renderEraseStroke）。
 *
 * R2：`sink === null` 为**计数趟**（只算采样点数，不分配 / 不写输出）；`sink !== null`
 * 为**发射趟**（把顶点直接写进合并组）。两趟跑同一实现、同一输入 → 计数必然一致。
 * @param {Object} stroke
 * @param {Object} options - build_stroke_geometry 的同款 options
 * @param {Object|null} sink - 发射目标（合并组 + 偏移游标）；null = 仅计数
 * @returns {number} 本笔采样点数（0 = 无效笔画）
 */
function _stroke_geometry(stroke, options, sink) {
    const pts = stroke.points;
    const base = _resolve_base_width(stroke, options);
    const isErase = stroke.type === 'erase';
    const penMode = options.penEffectMode || 'off';

    let nodeCount = 0;
    let segCount = 0;
    let tail = false;

    if (!isErase && penMode !== 'off') {
        // ---- tessellator 路径（stroke-renderer.js:234 的提前分支） ----
        const stored = Array.isArray(stroke.storedWidths) ? stroke.storedWidths : null;
        if (stored && stored.length === pts.length) {
            // RealPenManager：存储宽度分支，raw 节点原样使用，无 taper、无重算
            nodeCount = _raw_nodes_into(pts);
            for (let i = 0; i < stored.length; i++) _widthW[i] = stored[i];
            segCount = stored.length;
            tail = stroke.noTail !== true;
        } else {
            // RealPenManager：先按 dist²≥1 过滤，再 full 重算 / limited 常量宽
            const filtered = _filter_nodes_inplace(_raw_nodes_into(pts));
            if (filtered >= 2) {
                if (penMode === 'limited') {
                    nodeCount = filtered;
                    for (let i = 0; i < filtered - 1; i++) _widthW[i] = base;
                    segCount = filtered - 1;
                    tail = stroke.noTail !== true;
                } else {
                    nodeCount = filtered;
                    segCount = _widths_into(filtered, base, {
                        noStartTaper: stroke.noStartTaper === true,
                        penMinWidthRatio: options.penMinWidthRatio,
                    });
                    tail = stroke.noTail !== true;
                }
            }
            // 过滤后不足 2 节点：回落到 stroke-renderer 的普通分支
        }
    }

    if (nodeCount === 0) {
        // ---- stroke-renderer 普通分支 ----
        const hasS = Array.isArray(stroke.storedWidths) && stroke.storedWidths.length > 0;
        const hasV = Array.isArray(stroke.variableWidths) && stroke.variableWidths.length > 0;
        nodeCount = _raw_nodes_into(pts);
        if (hasS || hasV) {
            segCount = _per_point_widths_into(stroke, base, pts.length);
        } else {
            for (let i = 0; i < nodeCount - 1; i++) _widthW[i] = base;
            segCount = nodeCount - 1;
        }
        tail = false;
    }

    _sanitize_nodes_inplace(nodeCount);
    _sanitize_widths_inplace(segCount, base);
    if (segCount !== nodeCount - 1) return 0;

    const stripCount = _sample_ribbon_into(nodeCount, segCount, { tail });
    if (stripCount < 2) return 0;

    const stripOptions = {
        lineCap: options.lineCap,
        lineJoin: options.lineJoin,
        capSegments: options.capSegments,
    };
    const total = _plan_strip(stripCount, stripOptions);

    if (sink === null) return total;   // 计数趟：到此为止

    const color = isErase
        ? 0xff000000  // destination-out 不使用颜色，固定不透写黑
        : parse_color(stroke.color || options.penColor || WGPU_GEOMETRY_DEFAULTS.penColor);

    // 发射趟：scratch 内是本笔刚算出的条带 + 规划决策 → 直接写进合并组
    _emit_strip(stripCount, total, color, stripOptions, sink);
    if (isErase) {
        sink.group.eraserSizes.push(base);
        if (base > sink.group.eraserSize) sink.group.eraserSize = base;
    }
    return total;
}

/**
 * strokes 列表 → GPU 顶点数据（draw / erase 两组，分别一次 pipeline batch）。
 * R2：两趟结构
 *   趟 1（计数）：逐笔跑同一流水线但只取采样点数 → draw / erase 两组的总采样数 / quad 数；
 *   趟 2（发射）：一次分配两组的定长 buffer，逐笔直接发射（无逐笔临时数组、无二次拷贝）。
 * @param {Array<Object>} strokes - 笔画数组（与 renderStrokesToContext 同构）
 * @param {Object} [options]
 * @param {string} [options.penEffectMode='off'] - 'off' | 'limited' | 'full'
 * @param {number} [options.penMinWidthRatio=0.4]
 * @param {number} [options.penWidth=5]
 * @param {number} [options.eraserSize=20]
 * @param {string} [options.penColor='#3498db']
 * @returns {{draw: Object|null, erase: Object|null, total: Object}|null}
 *          无有效笔画时返回 null
 */
export function build_stroke_geometry(strokes, options = {}) {
    if (!Array.isArray(strokes) || strokes.length === 0) return null;
    const opts = { ...WGPU_GEOMETRY_DEFAULTS, ...options };
    _ensure_plan_scratch(strokes.length);

    const ellipseMode = opts.ellipseStrokeEnabled === true;
    const ellipsePlans = new Array(strokes.length).fill(null);

    // ---- pass 1: plan (and prebuild ellipse geometries) ----
    let strokesSeen = 0;
    let drawSamples = 0, eraseSamples = 0;
    let drawIndexCount = 0, eraseIndexCount = 0;
    let drawTriCount = 0, eraseTriCount = 0;
    let drawCount = 0, eraseCount = 0;
    for (let i = 0; i < strokes.length; i++) {
        const stroke = strokes[i];
        if (!stroke || !Array.isArray(stroke.points) || stroke.points.length < 1) {
            _planSamples[i] = 0;
            ellipsePlans[i] = null;
            continue;
        }
        strokesSeen++;

        if (ellipseMode && stroke.type !== 'erase') {
            const g = _build_ellipse_outline_geometry(stroke, opts);
            ellipsePlans[i] = g;
            _planSamples[i] = 0;
            if (g && g.vertexCount > 0 && g.indexCount > 0) {
                drawSamples += g.sampleCount;
                drawIndexCount += g.indexCount;
                drawTriCount += g.triangleCount;
                drawCount++;
            } else {
                ellipsePlans[i] = null;
            }
            continue;
        }

        const n = _stroke_geometry(stroke, opts, null);
        _planSamples[i] = n;
        if (n <= 0) continue;
        if (stroke.type === 'erase') {
            eraseSamples += n;
            eraseIndexCount += (n - 1) * 6;
            eraseTriCount += (n - 1) * 2;
            eraseCount++;
        } else {
            drawSamples += n;
            drawIndexCount += (n - 1) * 6;
            drawTriCount += (n - 1) * 2;
            drawCount++;
        }
    }

    if (strokesSeen === 0) return null;

    const draw = drawCount > 0 ? _alloc_group(drawSamples, drawIndexCount, drawTriCount, drawCount, false, opts) : null;
    const erase = eraseCount > 0 ? _alloc_group(eraseSamples, eraseIndexCount, eraseTriCount, eraseCount, true, opts) : null;
    if (!draw && !erase) return null;

    const drawSink = draw ? _make_sink(draw) : null;
    const eraseSink = erase ? _make_sink(erase) : null;
    if (drawSink) drawSink.group = draw;
    if (eraseSink) eraseSink.group = erase;

    // ---- pass 2: emit ----
    for (let i = 0; i < strokes.length; i++) {
        const stroke = strokes[i];
        const eg = ellipsePlans[i];
        if (eg && drawSink) {
            // Copy ellipse geometry buffers and advance sink offsets.
            drawSink.positions.set(eg.positions, drawSink.vertexOffset * 2);
            drawSink.normals.set(eg.normals, drawSink.vertexOffset * 2);
            drawSink.lineWidths.set(eg.lineWidths, drawSink.vertexOffset);
            drawSink.sides.set(eg.sides, drawSink.vertexOffset);
            drawSink.colors.set(eg.colors, drawSink.vertexOffset);
            for (let j = 0; j < eg.indexCount; j++) {
                drawSink.indices[drawSink.indexOffset + j] = eg.indices[j] + drawSink.vertexOffset;
            }
            drawSink.vertexOffset += eg.vertexCount;
            drawSink.indexOffset += eg.indexCount;
            continue;
        }
        if (_planSamples[i] <= 0) continue;
        if (stroke.type === 'erase') _stroke_geometry(stroke, opts, eraseSink);
        else _stroke_geometry(stroke, opts, drawSink);
    }

    return {
        draw,
        erase,
        total: {
            strokes: strokesSeen,
            samples: (draw ? draw.sampleCount : 0) + (erase ? erase.sampleCount : 0),
            vertices: (draw ? draw.vertexCount : 0) + (erase ? erase.vertexCount : 0),
            triangles: (draw ? draw.triangleCount : 0) + (erase ? erase.triangleCount : 0),
        },
    };
}
