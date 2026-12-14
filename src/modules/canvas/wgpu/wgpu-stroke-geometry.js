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

export const WGPU_GEOMETRY_DEFAULTS = {
    penMinWidthRatio: DEFAULT_PEN_MIN_WIDTH_RATIO,
    penWidth: DEFAULT_PEN_WIDTH,
    eraserSize: DEFAULT_ERASER_SIZE,
    penColor: '#3498db',
    penEffectMode: 'off',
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

/**
 * 采样点序列 → 三角带顶点 / 索引数据（展开由着色器完成，这里只给中心线数据）。
 * 每个采样点产出 2 个顶点（法线 ± 侧），索引按 (2i,2i+1,2i+2) (2i+1,2i+3,2i+2) 组合。
 * @param {Array<{x:number,y:number,w:number}>} points
 * @param {number} colorU32 - packed RGBA8
 * @returns {Object|null} 顶点数据；points.length < 2 时返回 null
 */
export function expand_triangle_strip(points, colorU32) {
    const n = points.length;
    if (n < 2) return null;

    // 每采样点 2 个顶点：position/normal 2 分量×2，width/side/color 每顶点 1 个
    const positions = new Float32Array(n * 4);
    const normals = new Float32Array(n * 4);
    const lineWidths = new Float32Array(n * 2);
    const sides = new Float32Array(n * 2);
    const colors = new Uint32Array(n * 2);
    const indices = new Uint32Array((n - 1) * 6);

    let idx = 0;
    for (let i = 0; i < n; i++) {
        const p = points[i];
        const t = _tangent_at(points, i, n);
        const nx = -t.y, ny = t.x;
        // 顶点 2i：-1 侧；顶点 2i+1：+1 侧
        positions[i * 4 + 0] = p.x; positions[i * 4 + 1] = p.y;
        positions[i * 4 + 2] = p.x; positions[i * 4 + 3] = p.y;
        normals[i * 4 + 0] = nx; normals[i * 4 + 1] = ny;
        normals[i * 4 + 2] = nx; normals[i * 4 + 3] = ny;
        lineWidths[i * 2 + 0] = p.w; lineWidths[i * 2 + 1] = p.w;
        sides[i * 2 + 0] = -1; sides[i * 2 + 1] = 1;
        colors[i * 2 + 0] = colorU32; colors[i * 2 + 1] = colorU32;
    }

    for (let i = 0; i < n - 1; i++) {
        const a = i * 2, b = i * 2 + 1, c = i * 2 + 2, d = i * 2 + 3;
        indices[idx++] = a; indices[idx++] = b; indices[idx++] = c;
        indices[idx++] = b; indices[idx++] = d; indices[idx++] = c;
    }

    const vertexCount = n * 2;
    return {
        positions,
        normals,
        lineWidths,
        sides,
        colors,
        indices,
        vertexCount,
        indexCount: indices.length,
        sampleCount: n,
        triangleCount: (n - 1) * 2,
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

    const group = expand_triangle_strip(pts2, color);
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