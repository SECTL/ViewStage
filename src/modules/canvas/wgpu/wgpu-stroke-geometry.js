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

// ---- 笔宽计算（pen_tessellator._tessellator_build_segments 逐字移植） ----

/** 点序列 → raw 折线节点（首点 from + 每点 to），与 pen_tessellator 一致 */
function _raw_nodes(points) {
    const nodes = [{ x: points[0].fromX, y: points[0].fromY }];
    for (let i = 0; i < points.length; i++) {
        nodes.push({ x: points[i].toX, y: points[i].toY });
    }
    return nodes;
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
    const storedWidths = options.storedWidths ?? null;
    const noStartTaper = options.noStartTaper === true;
    const minRatio = options.penMinWidthRatio ?? DEFAULT_PEN_MIN_WIDTH_RATIO;

    const line_widths = [];

    if (storedWidths && storedWidths.length === nodes.length - 1) {
        // 使用实时存储宽度，跳过速度重算
        for (let i = 0; i < storedWidths.length; i++) {
            line_widths.push(storedWidths[i]);
        }
    } else {
        // 无存储宽度：从速度重算（兼容模式，如子笔画）
        const speedScale = Math.max(0.4, Math.min(2.5, base_width / 4));
        const maxSpeed = 2.5 * speedScale;
        const minSpeed = 0.2 * speedScale;
        let last_line_width = base_width;

        for (let i = 1; i < nodes.length; i++) {
            const prev = nodes[i - 1];
            const curr = nodes[i];

            const dx = curr.x - prev.x;
            const dy = curr.y - prev.y;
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

            line_widths.push(line_width);
        }
    }

    const totalSegments = line_widths.length;

    for (let i = 0; i < totalSegments; i++) {
        if (!noStartTaper && i < TAPER_SEGMENTS) {
            // 存储宽度已包含实时计算的起笔渐变，此处不再叠加
            if (!storedWidths) {
                const taperT = (i + 1) / TAPER_SEGMENTS;
                const eased = taperT * taperT * (3 - 2 * taperT);
                const minStart = base_width * 0.2;
                line_widths[i] = minStart + (line_widths[i] - minStart) * eased;
            }
        }
    }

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
    const nodes = _raw_nodes(points);
    if (nodes.length < 2) return null;
    return widths_from_nodes(nodes, base_width, options);
}

// ---- 折线采样（pen_tessellator.tessellator_render_stroke 的 pts 构建逐字移植） ----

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

    const pts = [];

    for (let i = 0; i < len; i++) {
        const prevW = i > 0 ? widths[i - 1] * scaleRatio : widths[i] * scaleRatio;
        const curW = widths[i] * scaleRatio;

        let sx, sy, cx, cy, ex, ey;
        if (i === 0) {
            sx = nodes[0].x; sy = nodes[0].y;
            ex = (nodes[0].x + nodes[1].x) / 2; ey = (nodes[0].y + nodes[1].y) / 2;
            cx = sx; cy = sy;
            pts.push({ x: sx, y: sy, w: curW });
        } else {
            sx = (nodes[i - 1].x + nodes[i].x) / 2; sy = (nodes[i - 1].y + nodes[i].y) / 2;
            ex = (nodes[i].x + nodes[i + 1].x) / 2; ey = (nodes[i].y + nodes[i + 1].y) / 2;
            cx = nodes[i].x; cy = nodes[i].y;
        }

        for (let j = 1; j <= subdivisions; j++) {
            const t = j / subdivisions;
            const w = prevW + (curW - prevW) * t;
            let px, py;
            if (i === 0) {
                px = sx + (ex - sx) * t;
                py = sy + (ey - sy) * t;
            } else {
                const omt = 1 - t;
                px = omt * omt * sx + 2 * omt * t * cx + t * t * ex;
                py = omt * omt * sy + 2 * omt * t * cy + t * t * ey;
            }
            pts.push({ x: px, y: py, w });
        }

        if (tail && i === len - 1) {
            const mx = ex, my = ey;
            const tx = nodes[len].x, ty = nodes[len].y;
            for (let j = 1; j <= TAIL_STEPS; j++) {
                const t = j / TAIL_STEPS;
                pts.push({ x: mx + (tx - mx) * t, y: my + (ty - my) * t, w: curW });
            }
        }
    }

    return pts;
}

// ---- 三角带展开 ----

/** 采样点 i 处的切线（中心差分），退化时回退任意单位向量 */
function _tangent_at(points, i, n) {
    let dx, dy;
    if (n < 2) return { x: DEGENERATE_NORMAL.x, y: DEGENERATE_NORMAL.y };
    if (i === 0) {
        dx = points[1].x - points[0].x;
        dy = points[1].y - points[0].y;
    } else if (i === n - 1) {
        dx = points[i].x - points[i - 1].x;
        dy = points[i].y - points[i - 1].y;
    } else {
        dx = points[i + 1].x - points[i - 1].x;
        dy = points[i + 1].y - points[i - 1].y;
    }
    const len2 = dx * dx + dy * dy;
    if (!Number.isFinite(len2) || len2 < NORMAL_EPSILON) {
        return { x: DEGENERATE_NORMAL.x, y: DEGENERATE_NORMAL.y };
    }
    const inv = 1 / Math.sqrt(len2);
    return { x: dx * inv, y: dy * inv };
}

/** 端帽细分数解析：非有限 / <1 → 默认；>CAP_SEGMENTS_MAX → 钳制 */
function _resolve_cap_segments(value) {
    const n = Number(value);
    if (!Number.isFinite(n) || n < 1) return CAP_SEGMENTS;
    return Math.min(CAP_SEGMENTS_MAX, Math.floor(n));
}

/** 端点可加帽判据：坐标与线宽均有限（NaN 不得进入 GPU buffer） */
function _cap_endpoint(cx, cy, cw, i) {
    return Number.isFinite(cx[i]) && Number.isFinite(cy[i]) && Number.isFinite(cw[i]);
}

/** 单位法线 (nx,ny) 旋转 angle 弧度（绕采样点） */
function _rotate_normal(nx, ny, angle) {
    const c = Math.cos(angle), s = Math.sin(angle);
    return { x: nx * c - ny * s, y: nx * s + ny * c };
}

/** 从法线 n 到 m 的有向角（(-π, π]），用于拐角外侧扇形扫掠方向 */
function _angle_between(nx, ny, mx, my) {
    return Math.atan2(nx * my - ny * mx, nx * mx + ny * my);
}

/**
 * 采样点序列 → 三角带顶点 / 索引数据（展开由着色器完成，这里只给中心线数据）。
 * 每个采样点产出 2 个顶点（法线 ± 侧），索引按 (2i,2i+1,2i+2) (2i+1,2i+3,2i+2) 组合。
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

    const roundCap = options.lineCap === 'round';
    const roundJoin = options.lineJoin === 'round';
    const capSegments = _resolve_cap_segments(options.capSegments);
    const capStep = Math.PI / capSegments;

    // ---- 1) 条带：逐采样点中心线 + 法线（与平头实现逐字节一致） ----
    // 法线先于帽 / 连接采样插入之前计算 → 条带部分不受插入影响
    const cx = new Float64Array(n), cy = new Float64Array(n), cw = new Float64Array(n);
    const cnx = new Float64Array(n), cny = new Float64Array(n);
    for (let i = 0; i < n; i++) {
        const p = points[i];
        const t = _tangent_at(points, i, n);
        cx[i] = p.x; cy[i] = p.y; cw[i] = p.w;
        cnx[i] = -t.y; cny[i] = t.x;
    }

    // ---- 2) 组合采样序列（帽 / 连接只增不改；链式顺序，索引跨样本连续） ----
    const seqX = [], seqY = [], seqW = [], seqNX = [], seqNY = [];

    // 2a) 起点帽：前置 capSegments 个采样，法线自 n0+π 递减至 n0+δ；
    //     与条带首采样的 quad 覆盖 [0, δ] 扇形 → 合计 [0, π]，零裂缝
    if (roundCap && _cap_endpoint(cx, cy, cw, 0)) {
        for (let j = capSegments; j >= 1; j--) {
            const r = _rotate_normal(cnx[0], cny[0], j * capStep);
            seqX.push(cx[0]); seqY.push(cy[0]); seqW.push(cw[0]); seqNX.push(r.x); seqNY.push(r.y);
        }
    }

    // 2b) 条带 + 内部拐角外侧扇形（-n_(i-1) 经 -n_i 旋转至 -n_(i+1)）
    for (let i = 0; i < n; i++) {
        seqX.push(cx[i]); seqY.push(cy[i]); seqW.push(cw[i]); seqNX.push(cnx[i]); seqNY.push(cny[i]);
        if (!roundJoin || i === 0 || i === n - 1) continue;
        // 与端帽同一契约：非有限拐点不插扇形（扇形采样会复制该拐点的位置/宽度，
        // 否则 NaN 会被复制多份进 GPU buffer；生产路径已由 _sanitize_* 保证有限）
        if (!_cap_endpoint(cx, cy, cw, i)) continue;
        const ax = -cnx[i - 1], ay = -cny[i - 1];  // A = -n_(i-1)：外侧楔形扇形起点
        const mx = -cnx[i], my = -cny[i];          // M = -n_i：外侧楔形角平分方向
        const bx = -cnx[i + 1], by = -cny[i + 1];  // B = -n_(i+1)：外侧楔形扇形终点
        const a1 = _angle_between(ax, ay, mx, my);
        const a2 = _angle_between(mx, my, bx, by);
        const total = Math.abs(a1) + Math.abs(a2);
        // 直线（无扫掠）或病态折返（≥2π 自重叠全盘扫掠）→ 不插扇形
        if (!(total > JOIN_MIN_SWEEP) || total >= JOIN_MAX_SWEEP) continue;
        // R1：近平直顶点——外楔形扇区面积 sweep·r²/2 低于阈值时缺口远小于 1px AA
        // 容差（缺口面积是三次方量级、深度 ≤ r·sweep/2 < 0.01/r px），跳过扇形以
        // 避免「每点 4 个零长扇形采样」把平滑笔画的采样/三角形放大一个量级。
        // 半径取拐点线宽/2（扇形半径本身）；判据随 r² 缩放，发丝线/粗线各自自洽。
        const cornerRadius = cw[i] * 0.5;
        if (total * cornerRadius * cornerRadius * 0.5 < JOIN_MIN_GAP_AREA) continue;
        // 扇形采样：显式推送起点 A 与终点 B，中间点按 a1/a2 精确等分（末点精确落在 M / B，
        // 无累积误差）；步长 ≤ capStep → 每个扇形 quad 的旋转角小，三角形切片完整铺满楔形。
        seqX.push(cx[i]); seqY.push(cy[i]); seqW.push(cw[i]); seqNX.push(ax); seqNY.push(ay);
        if (Math.abs(a1) > JOIN_MIN_SWEEP) {
            const steps = Math.max(1, Math.ceil(Math.abs(a1) / capStep));
            for (let j = 1; j <= steps; j++) {
                const r = _rotate_normal(ax, ay, a1 * (j / steps));
                seqX.push(cx[i]); seqY.push(cy[i]); seqW.push(cw[i]); seqNX.push(r.x); seqNY.push(r.y);
            }
        }
        if (Math.abs(a2) > JOIN_MIN_SWEEP) {
            const steps = Math.max(1, Math.ceil(Math.abs(a2) / capStep));
            for (let j = 1; j <= steps; j++) {
                const r = _rotate_normal(mx, my, a2 * (j / steps));
                seqX.push(cx[i]); seqY.push(cy[i]); seqW.push(cw[i]); seqNX.push(r.x); seqNY.push(r.y);
            }
        } else {
            seqX.push(cx[i]); seqY.push(cy[i]); seqW.push(cw[i]); seqNX.push(bx); seqNY.push(by);
        }
        // 条带采样点 i 的副本：使 Q_i（副本 → 采样 i+1）逐字节保留。
        // 注意不可让扇形终点 B(-n_(i+1)) 直接接采样 i+1(n_(i+1))——法线旋转 180° 的
        // quad 两三角会互相重叠并遗留空洞（数值验证过的破面）；经副本回转后所有
        // 零长 quad 旋转 < π，且原条带 quad 一个不少 → 圆头结果 ⊇ 平头结果。
        seqX.push(cx[i]); seqY.push(cy[i]); seqW.push(cw[i]); seqNX.push(cnx[i]); seqNY.push(cny[i]);
    }

    // 2c) 终点帽：追加 capSegments 个采样，法线自 n_end-δ 递减至 n_end-π
    if (roundCap && _cap_endpoint(cx, cy, cw, n - 1)) {
        for (let j = 1; j <= capSegments; j++) {
            const r = _rotate_normal(cnx[n - 1], cny[n - 1], -j * capStep);
            seqX.push(cx[n - 1]); seqY.push(cy[n - 1]); seqW.push(cw[n - 1]); seqNX.push(r.x); seqNY.push(r.y);
        }
    }

    // ---- 3) 顶点 / 索引发射（每采样点 2 顶点；quad = 2 三角，链式连续） ----
    const total = seqX.length;
    const positions = new Float32Array(total * 4);
    const normals = new Float32Array(total * 4);
    const lineWidths = new Float32Array(total * 2);
    const sides = new Float32Array(total * 2);
    const colors = new Uint32Array(total * 2);
    const indices = new Uint32Array((total - 1) * 6);

    for (let i = 0; i < total; i++) {
        // 顶点 2i：-1 侧；顶点 2i+1：+1 侧
        positions[i * 4 + 0] = seqX[i]; positions[i * 4 + 1] = seqY[i];
        positions[i * 4 + 2] = seqX[i]; positions[i * 4 + 3] = seqY[i];
        normals[i * 4 + 0] = seqNX[i]; normals[i * 4 + 1] = seqNY[i];
        normals[i * 4 + 2] = seqNX[i]; normals[i * 4 + 3] = seqNY[i];
        lineWidths[i * 2 + 0] = seqW[i]; lineWidths[i * 2 + 1] = seqW[i];
        sides[i * 2 + 0] = -1; sides[i * 2 + 1] = 1;
        colors[i * 2 + 0] = colorU32; colors[i * 2 + 1] = colorU32;
    }

    let idx = 0;
    for (let i = 0; i < total - 1; i++) {
        const a = i * 2, b = i * 2 + 1, c = i * 2 + 2, d = i * 2 + 3;
        indices[idx++] = a; indices[idx++] = b; indices[idx++] = c;
        indices[idx++] = b; indices[idx++] = d; indices[idx++] = c;
    }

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
        lineCap: roundCap ? 'round' : 'butt',
        lineJoin: roundJoin ? 'round' : 'bevel',
        erase: false,
    };
}

// ---- 单笔画 → 顶点数据 ----

/** 非有限坐标用最近一个有限坐标兜底（新增防御：GPU buffer 不接受 NaN） */
function _sanitize_nodes(nodes) {
    const out = [];
    let lx = 0, ly = 0, hasPrev = false;
    for (const nd of nodes) {
        let x = nd.x, y = nd.y;
        if (!Number.isFinite(x) || !Number.isFinite(y)) {
            if (hasPrev) { x = lx; y = ly; } else { x = 0; y = 0; }
        } else {
            lx = x; ly = y; hasPrev = true;
        }
        out.push({ x, y });
    }
    return out;
}

/** 非有限宽度用前一个有限宽度兜底，负宽度钳为 0 */
function _sanitize_widths(widths, base) {
    const out = [];
    let last = Number.isFinite(base) ? base : 0;
    for (const w of widths) {
        let v = w;
        if (!Number.isFinite(v)) v = last; else last = v;
        out.push(v < 0 ? 0 : v);
    }
    return out;
}

/** RealPenManager.build_tessellated_stroke 的 dist²≥1 节点过滤 */
function _filter_nodes(nodes) {
    const filtered = [nodes[0]];
    for (let i = 1; i < nodes.length; i++) {
        const prev = filtered[filtered.length - 1];
        const curr = nodes[i];
        const dx = curr.x - prev.x;
        const dy = curr.y - prev.y;
        if (dx * dx + dy * dy >= 1) {
            filtered.push(curr);
        }
    }
    return filtered;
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

/** renderEraseStroke / 可变宽度分支的逐点宽度（stored → variable → base） */
function _per_point_widths(stroke, base) {
    const sw = stroke.storedWidths;
    const vw = stroke.variableWidths;
    const hasS = Array.isArray(sw) && sw.length > 0;
    const hasV = Array.isArray(vw) && vw.length > 0;
    const pts = stroke.points;
    const out = [];
    for (let i = 0; i < pts.length; i++) {
        if (hasS && sw[i] !== undefined) out.push(sw[i]);
        else if (hasV && vw[i] !== undefined) out.push(vw[i]);
        else out.push(base);
    }
    return out;
}

/**
 * 单条 stroke → 顶点数据组（含组元信息）。
 * 分支顺序与 stroke-renderer.renderStrokesToContext + RealPenManager 一致：
 *   1) draw 且 penEffectMode≠off  → tessellator 路径（存储宽度 / 过滤+重算 / limited 常量）
 *   2) storedWidths|variableWidths → 逐点宽度（无收尾）
 *   3) 否则                       → 常量宽度（无收尾）
 * 擦除 stroke 恒走逐点宽度路径（eraser.renderEraseStroke）。
 * @param {Object} stroke
 * @param {Object} options - build_stroke_geometry 的同款 options
 * @returns {Object|null}
 */
function _stroke_to_group(stroke, options) {
    const pts = stroke.points;
    const base = _resolve_base_width(stroke, options);
    const isErase = stroke.type === 'erase';
    const penMode = options.penEffectMode || 'off';

    let nodes = null;
    let widths = null;
    let tail = false;

    if (!isErase && penMode !== 'off') {
        // ---- tessellator 路径（stroke-renderer.js:234 的提前分支） ----
        const stored = Array.isArray(stroke.storedWidths) ? stroke.storedWidths : null;
        if (stored && stored.length === pts.length) {
            // RealPenManager：存储宽度分支，raw 节点原样使用，无 taper、无重算
            nodes = _raw_nodes(pts);
            widths = stored.slice();
            tail = true;
        } else {
            // RealPenManager：先按 dist²≥1 过滤，再 full 重算 / limited 常量宽
            const filtered = _filter_nodes(_raw_nodes(pts));
            if (filtered.length >= 2) {
                if (penMode === 'limited') {
                    nodes = filtered;
                    widths = new Array(filtered.length - 1).fill(base);
                    tail = true;
                } else {
                    const r = widths_from_nodes(filtered, base, {
                        noStartTaper: stroke.noStartTaper === true,
                        penMinWidthRatio: options.penMinWidthRatio,
                    });
                    if (r) {
                        nodes = r.nodes;
                        widths = r.widths;
                        tail = true;
                    }
                }
            }
            // 过滤后不足 2 节点：回落到 stroke-renderer 的普通分支
        }
    }

    if (nodes === null) {
        // ---- stroke-renderer 普通分支 ----
        const hasS = Array.isArray(stroke.storedWidths) && stroke.storedWidths.length > 0;
        const hasV = Array.isArray(stroke.variableWidths) && stroke.variableWidths.length > 0;
        nodes = _raw_nodes(pts);
        if (hasS || hasV) {
            widths = _per_point_widths(stroke, base);
        } else {
            widths = new Array(nodes.length - 1).fill(base);
        }
        tail = false;
    }

    nodes = _sanitize_nodes(nodes);
    widths = _sanitize_widths(widths, base);
    if (widths.length !== nodes.length - 1) return null;

    const pts2 = sample_ribbon_points(nodes, widths, { tail });
    if (pts2.length < 2) return null;

    const color = isErase
        ? 0xff000000  // destination-out 不使用颜色，固定不透写黑
        : parse_color(stroke.color || options.penColor || WGPU_GEOMETRY_DEFAULTS.penColor);

    const group = expand_triangle_strip(pts2, color, {
        lineCap: options.lineCap,
        lineJoin: options.lineJoin,
        capSegments: options.capSegments,
    });
    if (!group) return null;

    group.strokeCount = 1;
    if (isErase) {
        group.erase = true;
        group.eraserSize = base;
    }
    return group;
}

function _merge_groups(entries) {
    if (!entries || entries.length === 0) return null;
    let samples = 0;
    for (const g of entries) samples += g.sampleCount;
    const positions = new Float32Array(samples * 4);
    const normals = new Float32Array(samples * 4);
    const lineWidths = new Float32Array(samples * 2);
    const sides = new Float32Array(samples * 2);
    const colors = new Uint32Array(samples * 2);
    const indices = new Uint32Array(entries.reduce((a, g) => a + g.indexCount, 0));

    let vOff = 0;
    let iOff = 0;
    for (const g of entries) {
        positions.set(g.positions, vOff * 2);
        normals.set(g.normals, vOff * 2);
        lineWidths.set(g.lineWidths, vOff);
        sides.set(g.sides, vOff);
        colors.set(g.colors, vOff);
        for (let i = 0; i < g.indexCount; i++) indices[iOff + i] = g.indices[i] + vOff;
        vOff += g.vertexCount;
        iOff += g.indexCount;
    }

    const vertexCount = vOff;
    const out = {
        positions,
        normals,
        lineWidths,
        sides,
        colors,
        indices,
        vertexCount,
        indexCount: iOff,
        sampleCount: samples,
        strokeCount: entries.length,
        triangleCount: iOff / 3,
        lineCap: entries[0].lineCap,
        lineJoin: entries[0].lineJoin,
        erase: entries[0].erase === true,
    };
    if (out.erase) {
        // 擦除组：标注 erase 与 eraserSize（同组可能多尺寸，取最大并保留逐笔数组）
        out.eraserSizes = entries.map(e => e.eraserSize);
        out.eraserSize = out.eraserSizes.reduce((a, b) => Math.max(a, b), 0);
    }
    return out;
}

/**
 * strokes 列表 → GPU 顶点数据（draw / erase 两组，分别一次 pipeline batch）。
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

    const drawGroups = [];
    const eraseGroups = [];
    let strokesSeen = 0;

    for (const stroke of strokes) {
        if (!stroke || !Array.isArray(stroke.points) || stroke.points.length < 1) continue;
        strokesSeen++;
        const g = _stroke_to_group(stroke, opts);
        if (!g) continue;
        if (g.erase) eraseGroups.push(g);
        else drawGroups.push(g);
    }

    if (strokesSeen === 0) return null;

    const draw = _merge_groups(drawGroups);
    const erase = _merge_groups(eraseGroups);
    if (!draw && !erase) return null;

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