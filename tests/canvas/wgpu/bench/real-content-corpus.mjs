/**
 * tests/canvas/wgpu/bench/real-content-corpus.mjs
 *
 * 确定性「真实内容」语料库：12 个类别 × 9 个用例 = 108 个批注场景。
 *
 * 目的：给 WebGPU 批注管线优化提供**每用例基线**。每个用例是一段真实使用时
 * 会出现的笔画历史（签名、下划线、圈注、300/800 笔笔记页、荧光笔、橡皮混用、
 * 变宽笔迹、点阵、4K 画布、箭头折线、2000 点马拉松笔画）外加一个「事件」
 * （追加 / 撤销 / 擦除 / 视图重绘）——事件在历史之上再渲染一次，正是当前
 * 管线每帧全量重算的场景。
 *
 * 纯数据、零依赖、零 DOM：用 LCG 生成，同一 seed 在任何机器 / 引擎上产出
 * 逐位相同的数据。bench-node.mjs 消费本模块；测试也可直接 import。
 *
 * 笔画格式与 stroke-renderer 同构：
 *   { type:'draw'|'erase', color, lineWidth|eraserSize,
 *     points:[{fromX,fromY,toX,toY}], storedWidths?, variableWidths? }
 * 用例格式：
 *   { id, category, canvas:{w,h}, scale, strokes:[...],
 *     action:{kind:'append'|'undo'|'erase'|'view', stroke?}, config? }
 */

// ==================== 确定性 PRNG ====================

/** 线性同余（数值与 wgpu-geometry-perf.test.js 相同）：返回 [0,1) */
function lcg(seed) {
    let s = seed >>> 0;
    return () => { s = (Math.imul(s, 1664525) + 1013904223) >>> 0; return s / 4294967296; };
}

/** 每个（类别, 用例）独立的 seed：与遍历顺序无关，单独建某用例也一致 */
const seedFor = (categoryIndex, caseIndex) =>
    ((categoryIndex + 1) * 100003 + (caseIndex + 1) * 7919) >>> 0;

// ==================== 画布尺寸 / 缩放 / 调色板 ====================

/** 真实使用中的画布尺寸（CSS 像素） */
export const CANVAS_SIZES = Object.freeze([
    { w: 800, h: 600 },
    { w: 1280, h: 720 },
    { w: 1920, h: 1080 },
    { w: 2560, h: 1440 },
    { w: 3840, h: 2160 },
]);

/** 缩放档位：0.5 .. 3（PDF 页面缩放到 4K 屏的常见范围） */
const SCALES = [0.5, 0.75, 1, 1.25, 1.5, 2, 2.5, 3];

/** 墨水颜色（签字笔 / 圆珠笔 / 红笔 / 蓝笔 / 绿色 / 紫色 / 橙色） */
const INK_COLORS = ['#111111', '#1a1a1a', '#222222', '#0d47a1', '#b71c1c', '#1b5e20', '#4a148c', '#e65100'];
/** 荧光笔：半透明宽笔 */
const HIGHLIGHT_COLORS = [
    'rgba(255, 214, 0, 0.35)',
    'rgba(0, 200, 255, 0.30)',
    'rgba(0, 230, 118, 0.30)',
    'rgba(255, 105, 180, 0.28)',
];

const pick = (rng, list) => list[Math.min(list.length - 1, Math.floor(rng() * list.length))];
const between = (rng, a, b) => a + (b - a) * rng();

// ==================== 笔画构造 ====================

/**
 * 折线点序列 → 笔画（每段一个 {fromX,fromY,toX,toY}）。
 * 单点序列补成零长段（点/顿笔），与真实输入一致。
 */
function polyline(points, { type = 'draw', color = '#111111', lineWidth = 2, ...extra } = {}) {
    const pts = points.length === 1 ? [points[0], points[0]] : points;
    const segments = [];
    for (let i = 0; i < pts.length - 1; i++) {
        segments.push({
            fromX: pts[i].x, fromY: pts[i].y,
            toX: pts[i + 1].x, toY: pts[i + 1].y,
        });
    }
    const stroke = { type, color, lineWidth, points: segments, ...extra };
    if (type === 'erase') delete stroke.color;
    return stroke;
}

/** 单点（顿笔 / 点阵） */
function dot(x, y, { color = '#111111', lineWidth = 2 } = {}) {
    return {
        type: 'draw', color, lineWidth,
        points: [{ fromX: x, fromY: y, toX: x, toY: y }],
    };
}

/** 给笔画逐段补 storedWidths（模拟 pen effect 的实时压感宽度） */
function withStoredWidths(stroke, widthAt) {
    const widths = stroke.points.map((_, i) => widthAt(i));
    return { ...stroke, storedWidths: widths };
}

// ==================== 内容原语 ====================

/**
 * 手写路径：沿基线的一笔，带正弦起伏、手抖，可选草书回环。
 * @returns {Array<{x:number,y:number}>}
 */
function handPath(rng, { x0, y0, len, size = 10, wobble = 0.5, loops = 0 }) {
    const n = Math.max(5, Math.round(len / Math.max(1.5, size * 0.55)));
    const pts = [];
    for (let i = 0; i < n; i++) {
        const t = i / (n - 1);
        const x = x0 + t * len;
        const y = y0 + Math.sin(t * Math.PI * 2 * (1 + loops)) * size * wobble
            + (rng() - 0.5) * size * 0.3;
        pts.push({ x, y });
        if (loops > 0 && i > 0 && i < n - 1 && rng() < 0.08) {
            // 草书回环：一个小圈后回到当前点
            const r = size * (0.35 + rng() * 0.3);
            for (let k = 1; k <= 4; k++) {
                const a = -Math.PI * 0.5 + (k / 4) * Math.PI * 1.6;
                pts.push({ x: x + Math.cos(a) * r, y: y + Math.sin(a) * r });
            }
        }
    }
    return pts;
}

/** 一个「词」：若干随手写笔画（词内可能抬笔） */
function writeWord(rng, { x0, y0, len, size, ink, width }) {
    const strokes = [];
    let x = x0;
    const end = x0 + len;
    while (x < end - size * 0.4) {
        const segLen = Math.min(end - x, size * (1.4 + rng() * 2.6));
        const pts = handPath(rng, {
            x0: x, y0, len: segLen, size,
            wobble: 0.35 + rng() * 0.45,
            loops: rng() < 0.35 ? 1 : 0,
        });
        strokes.push(polyline(pts, { color: ink, lineWidth: width }));
        x += segLen + size * (0.15 + rng() * 0.45);
    }
    if (strokes.length === 0) {
        strokes.push(polyline(handPath(rng, { x0, y0, len: size * 2, size }), { color: ink, lineWidth: width }));
    }
    return strokes;
}

/** 整页手写：逐行逐词写到目标笔画数（笔记页 / 密集笔记） */
function writePage(rng, canvas, { strokeTarget, size, lineGap, margin, ink, width, dots = true }) {
    const strokes = [];
    const lineHeight = size * lineGap;
    let line = 0;
    while (strokes.length < strokeTarget) {
        const y = margin + line * lineHeight;
        let x = margin + rng() * margin;
        while (x < canvas.w - margin && strokes.length < strokeTarget) {
            const wordLen = size * (2 + rng() * 6);
            const wordY = y + (rng() - 0.5) * size * 0.3;
            const wordInk = typeof ink === 'function' ? ink(rng) : ink;
            for (const s of writeWord(rng, { x0: x, y0: wordY, len: wordLen, size, ink: wordInk, width })) {
                if (strokes.length < strokeTarget) strokes.push(s);
            }
            x += wordLen + size * (0.5 + rng() * 0.9);
            if (dots && rng() < 0.12 && strokes.length < strokeTarget) {
                strokes.push(dot(x, y + size * 0.6, { color: wordInk, lineWidth: width }));
            }
        }
        line++;
        if (margin + line * lineHeight > canvas.h - margin) line = 0;
    }
    return strokes;
}

/** 闭合圈注：绕文本框一圈多一点（椭圆 + 半径抖动），可多圈 */
function ellipseLoop(rng, { cx, cy, rx, ry, turns = 1.12 }) {
    const n = Math.max(16, Math.round(28 * turns));
    const pts = [];
    for (let i = 0; i <= n; i++) {
        const t = i / n;
        const a = t * Math.PI * 2 * turns - Math.PI * 0.35;
        const wob = 1 + (rng() - 0.5) * 0.05;
        pts.push({ x: cx + Math.cos(a) * rx * wob, y: cy + Math.sin(a) * ry * wob });
    }
    return pts;
}

/** 马拉松笔画：2000 个点，向画布中心回拉的随机游走（长时间连续书写） */
function marathonPath(rng, canvas, n = 2000) {
    const pts = [];
    let x = canvas.w * 0.5;
    let y = canvas.h * 0.5;
    let angle = rng() * Math.PI * 2;
    for (let i = 0; i < n; i++) {
        angle += (rng() - 0.5) * 0.7;
        const dx = canvas.w * 0.5 - x;
        const dy = canvas.h * 0.5 - y;
        angle = angle * 0.93 + Math.atan2(dy, dx) * 0.07;
        x += Math.cos(angle) * 9;
        y += Math.sin(angle) * 9;
        pts.push({ x, y });
    }
    return pts;
}

// ==================== 事件（action）====================

/** 追加事件：一笔普通手写（短，不喧宾夺主） */
function drawAction(rng, canvas) {
    const pts = handPath(rng, {
        x0: between(rng, canvas.w * 0.2, canvas.w * 0.6),
        y0: between(rng, canvas.h * 0.2, canvas.h * 0.8),
        len: between(rng, 40, 160),
        size: between(rng, 7, 14),
        wobble: 0.5,
        loops: rng() < 0.4 ? 1 : 0,
    });
    return polyline(pts, { color: pick(rng, INK_COLORS), lineWidth: 1.5 + rng() * 2.5 });
}

/** 擦除事件：一笔横穿画布的橡皮 */
function eraseAction(rng, canvas) {
    const x0 = between(rng, canvas.w * 0.15, canvas.w * 0.45);
    const y0 = between(rng, canvas.h * 0.2, canvas.h * 0.8);
    const pts = [
        { x: x0, y: y0 },
        { x: x0 + between(rng, 40, 120), y: y0 + between(rng, -30, 30) },
        { x: x0 + between(rng, 90, 220), y: y0 + between(rng, -50, 50) },
    ];
    return polyline(pts, { type: 'erase', eraserSize: 10 + rng() * 22 });
}

/** 按 kind 生成事件；undo / view 无笔画 */
function makeAction(kind, rng, canvas) {
    if (kind === 'undo' || kind === 'view') return { kind };
    if (kind === 'erase') return { kind, stroke: eraseAction(rng, canvas) };
    return { kind: 'append', stroke: drawAction(rng, canvas) };
}

// ==================== 12 个类别 ====================

/** 1. 签名：长草书一笔 + 花体 + 点 */
function buildSignature(rng, canvas) {
    const strokes = [];
    const ink = pick(rng, ['#111111', '#0d47a1', '#b71c1c']);
    const width = 1.4 + rng() * 1.6;
    const y0 = canvas.h * (0.42 + rng() * 0.16);
    const x0 = canvas.w * (0.1 + rng() * 0.08);
    // 主签名：长草书（多段，模拟抬笔）
    const segments = 2 + Math.floor(rng() * 3);
    let x = x0;
    for (let s = 0; s < segments; s++) {
        const len = canvas.w * (0.12 + rng() * 0.16);
        const pts = handPath(rng, {
            x0: x, y0: y0 + (rng() - 0.5) * 20,
            len, size: 18 + rng() * 26, wobble: 0.8, loops: 1,
        });
        strokes.push(polyline(pts, { color: ink, lineWidth: width * (1 + rng() * 0.5) }));
        x += len * (0.75 + rng() * 0.2);
    }
    // 收笔花体：一个上扬的弧
    strokes.push(polyline([
        { x, y: y0 },
        { x: x + 30, y: y0 - 24 },
        { x: x + 70, y: y0 - 10 },
        { x: x + 40, y: y0 + 8 },
    ], { color: ink, lineWidth: width }));
    // 末尾一点
    strokes.push(dot(x + 90, y0 + 2, { color: ink, lineWidth: width * 1.5 }));
    return { strokes };
}

/** 2. 下划线 / 标注线：短直线、波浪线、重点线 */
function buildUnderline(rng, canvas) {
    const strokes = [];
    const ink = pick(rng, ['#b71c1c', '#0d47a1', '#111111']);
    const width = 1.5 + rng() * 2.5;
    const count = 3 + Math.floor(rng() * 6);
    for (let i = 0; i < count; i++) {
        const y = canvas.h * (0.15 + rng() * 0.7);
        const x0 = canvas.w * (0.08 + rng() * 0.2);
        const len = canvas.w * (0.15 + rng() * 0.45);
        const style = rng();
        let pts;
        if (style < 0.5) {
            pts = [{ x: x0, y }, { x: x0 + len, y }];
        } else if (style < 0.8) {
            pts = Array.from({ length: 12 }, (_, k) => ({
                x: x0 + (k / 11) * len,
                y: y + Math.sin(k * 0.9) * 1.6,
            }));
        } else {
            // 双划线
            pts = [{ x: x0, y }, { x: x0 + len, y }, { x: x0 + len, y: y + 4 }, { x: x0, y: y + 4 }];
        }
        strokes.push(polyline(pts, { color: ink, lineWidth: width }));
    }
    return { strokes };
}

/** 3. 圈注：绕着文字块的闭合环（可多圈 / 多个块） */
function buildCircleAnnotation(rng, canvas) {
    const strokes = [];
    const ink = pick(rng, ['#b71c1c', '#e65100', '#0d47a1']);
    const blocks = 1 + Math.floor(rng() * 3);
    for (let b = 0; b < blocks; b++) {
        const cx = canvas.w * (0.2 + rng() * 0.6);
        const cy = canvas.h * (0.2 + rng() * 0.6);
        const rx = canvas.w * (0.06 + rng() * 0.1);
        const ry = canvas.h * (0.04 + rng() * 0.08);
        // 外圈 + 内圈（学生常见的双圈）
        const loops = rng() < 0.4 ? 2 : 1;
        for (let l = 0; l < loops; l++) {
            strokes.push(polyline(
                ellipseLoop(rng, { cx, cy, rx: rx * (1 + l * 0.08), ry: ry * (1 + l * 0.1), turns: 1.05 + rng() * 0.2 }),
                { color: ink, lineWidth: 1.5 + rng() * 2 },
            ));
        }
        // 旁边的短批注线
        if (rng() < 0.5) {
            strokes.push(polyline([
                { x: cx + rx + 8, y: cy - 6 }, { x: cx + rx + 8 + 30, y: cy - 6 },
            ], { color: ink, lineWidth: 1.2 }));
        }
    }
    return { strokes };
}

/** 4. 笔记页：恰好 300 笔。 */
function buildNotesPage(rng, canvas) {
    const size = between(rng, 9, 15);
    const ink = pick(rng, INK_COLORS);
    const strokes = writePage(rng, canvas, {
        strokeTarget: 300, size, lineGap: 2.1, margin: 40,
        ink: (r) => (r() < 0.85 ? ink : pick(r, INK_COLORS)),
        width: 1.2 + rng() * 1.8,
    });
    return { strokes };
}

/** 5. 密集笔记：恰好 800 笔（更小的字、更密的行）。 */
function buildDenseNotes(rng, canvas) {
    const size = between(rng, 7, 11);
    const ink = pick(rng, INK_COLORS);
    const strokes = writePage(rng, canvas, {
        strokeTarget: 800, size, lineGap: 1.55, margin: 28,
        ink: (r) => (r() < 0.9 ? ink : pick(r, INK_COLORS)),
        width: 1 + rng() * 1.6,
    });
    return { strokes };
}

/** 6. 荧光笔：半透明宽笔扫过文本行（可叠多层）。 */
function buildHighlight(rng, canvas) {
    const strokes = [];
    const count = 1 + Math.floor(rng() * 4);
    for (let i = 0; i < count; i++) {
        const y = canvas.h * (0.12 + (i + rng()) * 0.18);
        const x0 = canvas.w * (0.06 + rng() * 0.1);
        const len = canvas.w * (0.35 + rng() * 0.5);
        const pts = Array.from({ length: 10 }, (_, k) => ({
            x: x0 + (k / 9) * len,
            y: y + Math.sin(k * 1.1 + i) * 2.5,
        }));
        strokes.push(polyline(pts, {
            color: pick(rng, HIGHLIGHT_COLORS),
            lineWidth: 14 + rng() * 16,
        }));
    }
    // 少量钢笔批注压在上面
    if (rng() < 0.7) {
        strokes.push(polyline(handPath(rng, {
            x0: canvas.w * 0.2, y0: canvas.h * 0.75,
            len: canvas.w * 0.2, size: 10, wobble: 0.5,
        }), { color: '#111111', lineWidth: 1.5 }));
    }
    return { strokes };
}

/** 7. 橡皮混用：draw / erase 交错（run 数与笔数同阶，保持在探针环容量内）。 */
function buildEraserMix(rng, canvas) {
    const strokes = [];
    const ink = pick(rng, INK_COLORS);
    const width = 1.5 + rng() * 2;
    const scribbles = 24 + Math.floor(rng() * 16);
    for (let i = 0; i < scribbles; i++) {
        const pts = handPath(rng, {
            x0: canvas.w * (0.08 + rng() * 0.55),
            y0: canvas.h * (0.12 + rng() * 0.65),
            len: between(rng, 60, 260),
            size: between(rng, 8, 18),
            wobble: 0.6,
            loops: rng() < 0.4 ? 1 : 0,
        });
        strokes.push(polyline(pts, { color: ink, lineWidth: width }));
        // 每两笔擦一次：擦除位置覆盖刚写的区域
        if (i % 2 === 1) {
            const mid = pts[Math.floor(pts.length / 2)];
            strokes.push(polyline([
                { x: mid.x - 45, y: mid.y - 18 },
                { x: mid.x + 5, y: mid.y + 28 },
                { x: mid.x + 55, y: mid.y - 12 },
            ], { type: 'erase', eraserSize: 10 + rng() * 20 }));
        }
    }
    return { strokes };
}

/** 8. 变宽笔迹：storedWidths / variableWidths 逐点变化（pen effect）。 */
function buildVariableWidth(rng, canvas, index) {
    const strokes = [];
    const ink = pick(rng, INK_COLORS);
    const count = 4 + Math.floor(rng() * 8);
    for (let k = 0; k < count; k++) {
        const base = polyline(handPath(rng, {
            x0: canvas.w * (0.08 + rng() * 0.45),
            y0: canvas.h * (0.1 + rng() * 0.75),
            len: between(rng, 120, 420),
            size: between(rng, 10, 22),
            wobble: 0.7,
            loops: rng() < 0.5 ? 1 : 0,
        }), { color: ink, lineWidth: 8 });
        const phase = rng() * Math.PI * 2;
        // 每 3 个用例换一种逐点宽度来源，覆盖 stored / variable / 常量
        if (index % 3 === 0) {
            strokes.push(withStoredWidths(base, (i) => 1.5 + 11 * Math.abs(Math.sin(i * 0.17 + phase))));
        } else if (index % 3 === 1) {
            strokes.push({
                ...base,
                variableWidths: base.points.map((_, i) => 2 + 9 * Math.abs(Math.cos(i * 0.21 + phase))),
            });
        } else {
            strokes.push(withStoredWidths(base, (i) => 2 + 6 * Math.abs(Math.sin(i * 0.09 + phase))));
        }
    }
    // storedWidths 走 tessellator 存储宽度分支需要 penEffectMode != 'off'
    return { strokes, config: { penEffectMode: index % 3 === 2 ? 'limited' : 'full' } };
}

/** 9. 点阵 / 勾选：单点顿笔与短勾，数量多、每笔极短。 */
function buildDotsTicks(rng, canvas) {
    const strokes = [];
    const count = 60 + Math.floor(rng() * 100);
    for (let i = 0; i < count; i++) {
        const x = canvas.w * (0.05 + rng() * 0.9);
        const y = canvas.h * (0.05 + rng() * 0.9);
        const color = pick(rng, INK_COLORS);
        if (rng() < 0.55) {
            strokes.push(dot(x, y, { color, lineWidth: 1.5 + rng() * 2.5 }));
        } else {
            // 勾 / 短划
            strokes.push(polyline([
                { x, y },
                { x: x + between(rng, 3, 10), y: y + between(rng, 3, 12) },
                { x: x + between(rng, 10, 22), y: y - between(rng, 2, 10) },
            ], { color, lineWidth: 1.2 + rng() * 2 }));
        }
    }
    return { strokes };
}

/** 10. 4K 画布：3840×2160 上分布的多块笔记 + 圈注 + 荧光笔。 */
function buildHuge4k(rng, canvas) {
    const strokes = [];
    for (let block = 0; block < 4; block++) {
        const x0 = canvas.w * (0.06 + (block % 2) * 0.47);
        const y0 = canvas.h * (0.1 + Math.floor(block / 2) * 0.45);
        const ink = pick(rng, INK_COLORS);
        const width = 1.5 + rng() * 2.5;
        for (let line = 0; line < 3; line++) {
            let x = x0;
            while (x < x0 + canvas.w * 0.34) {
                const len = between(rng, 40, 120);
                for (const s of writeWord(rng, {
                    x0: x, y0: y0 + line * 40, len, size: between(rng, 11, 17), ink, width,
                })) strokes.push(s);
                x += len + 14;
            }
        }
        // 每块一个圈注 / 荧光笔
        if (block % 2 === 0) {
            strokes.push(polyline(ellipseLoop(rng, {
                cx: x0 + canvas.w * 0.15, cy: y0 + 40,
                rx: canvas.w * 0.08, ry: 46,
            }), { color: '#b71c1c', lineWidth: 2.5 }));
        } else {
            strokes.push(polyline([
                { x: x0, y: y0 + 90 }, { x: x0 + canvas.w * 0.3, y: y0 + 92 },
            ], { color: pick(rng, HIGHLIGHT_COLORS), lineWidth: 22 }));
        }
    }
    return { strokes };
}

/** 11. 箭头 / 折线：带尖角的折线 + 箭头两翼。 */
function buildArrowsZigzag(rng, canvas) {
    const strokes = [];
    const count = 1 + Math.floor(rng() * 3);
    for (let a = 0; a < count; a++) {
        const x0 = canvas.w * (0.1 + rng() * 0.3);
        const y0 = canvas.h * (0.2 + rng() * 0.5);
        const zig = 4 + Math.floor(rng() * 8);
        const pts = [{ x: x0, y: y0 }];
        let x = x0, y = y0;
        for (let i = 0; i < zig; i++) {
            x += between(rng, 12, 40) * (rng() < 0.5 ? 1 : -0.4);
            y += between(rng, -26, 26);
            pts.push({ x, y });
        }
        const color = pick(rng, INK_COLORS);
        const width = 1.5 + rng() * 2;
        strokes.push(polyline(pts, { color, lineWidth: width }));
        // 箭头两翼
        const tip = pts[pts.length - 1];
        const prev = pts[pts.length - 2];
        const ang = Math.atan2(tip.y - prev.y, tip.x - prev.x);
        for (const side of [-1, 1]) {
            const wa = ang + Math.PI + side * 0.45;
            strokes.push(polyline([
                { x: tip.x, y: tip.y },
                { x: tip.x + Math.cos(wa) * 16, y: tip.y + Math.sin(wa) * 16 },
            ], { color, lineWidth: width }));
        }
    }
    return { strokes };
}

/** 12. 马拉松：单笔 2000 个点段（2001 个路径点）的连续书写。 */
function buildMarathon(rng, canvas) {
    const stroke = polyline(marathonPath(rng, canvas, 2001), {
        color: pick(rng, INK_COLORS),
        lineWidth: 1.5 + rng() * 2,
    });
    return { strokes: [stroke] };
}

// ==================== 类别表 ====================

/**
 * 12 个类别。sizes 是 CANVAS_SIZES 的下标轮换表；build 返回
 * { strokes, config? }。事件模式见 ACTION_PATTERN。
 */
const SCENE_BUILDERS = [
    { id: 'signature', label: '签名（长草书）', sizes: [0, 1, 2], build: buildSignature },
    { id: 'underline-markup', label: '下划线 / 标注线', sizes: [0, 1, 2], build: buildUnderline },
    { id: 'circle-annotation', label: '圈注（闭合环）', sizes: [1, 2, 3], build: buildCircleAnnotation },
    { id: 'notes-page', label: '笔记页（300 笔）', sizes: [1, 2, 3], build: buildNotesPage },
    { id: 'dense-notes', label: '密集笔记（800 笔）', sizes: [2, 3], build: buildDenseNotes },
    { id: 'highlight', label: '荧光笔（宽半透明）', sizes: [1, 2], build: buildHighlight },
    { id: 'eraser-mix', label: '橡皮混用（交错）', sizes: [1, 2], build: buildEraserMix },
    { id: 'variable-width', label: '变宽笔迹（storedWidths）', sizes: [0, 1, 2], build: buildVariableWidth },
    { id: 'dots-ticks', label: '点阵 / 勾选', sizes: [0, 1], build: buildDotsTicks },
    { id: 'huge-4k', label: '4K 画布（3840×2160）', sizes: [4], build: buildHuge4k },
    { id: 'arrows-zigzag', label: '箭头 / 折线', sizes: [1, 2], build: buildArrowsZigzag },
    { id: 'marathon', label: '马拉松（单笔 2000 点）', sizes: [2, 3, 4], build: buildMarathon },
];

/** 类别元数据（不含生成器）：id / 中文标签 / 用例数 */
export const CATEGORIES = Object.freeze(SCENE_BUILDERS.map(({ id, label }) => ({
    id,
    label,
    cases: 9,
})));

/** 事件模式：大多数追加，少数撤销 / 擦除 / 视图重绘（覆盖四种 action）。 */
const ACTION_PATTERN = ['append', 'append', 'append', 'append', 'append', 'append', 'undo', 'erase', 'view'];

// ==================== 组装 ====================

/**
 * 构建全部用例（缓存：纯数据、确定性，重复调用返回同一数组）。
 * @returns {Array<Object>} 12 类 × 9 = 108 个用例
 */
export function buildCorpus() {
    if (_cache) return _cache;
    const cases = [];
    SCENE_BUILDERS.forEach((def, ci) => {
        for (let i = 0; i < 9; i++) {
            const rng = lcg(seedFor(ci, i));
            const canvas = CANVAS_SIZES[def.sizes[i % def.sizes.length]];
            const scale = SCALES[(ci * 3 + i) % SCALES.length];
            const scene = def.build(rng, canvas, i);
            let kind = ACTION_PATTERN[i % ACTION_PATTERN.length];
            // 历史只有一笔时撤销会清空画布（不是有效渲染事件）→ 改为视图重绘
            if (kind === 'undo' && scene.strokes.length <= 1) kind = 'view';
            const action = makeAction(kind, rng, canvas);
            const c = {
                id: `${def.id}-${String(i + 1).padStart(2, '0')}`,
                category: def.id,
                canvas: { w: canvas.w, h: canvas.h },
                scale,
                strokes: scene.strokes,
                action,
            };
            if (scene.config) c.config = scene.config;
            cases.push(c);
        }
    });
    _cache = cases;
    return cases;
}

let _cache = null;

export default buildCorpus;
