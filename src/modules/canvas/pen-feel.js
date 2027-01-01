/**
 * 真实笔感（settings.penRealFeelEnabled）的宽度模型。
 *
 * 与现有「钢笔效果」完全隔离：不读它的参数，也不共享平滑状态；只在开关
 * 开启时由 batch-draw 调用。开关关闭时本模块不参与任何计算。
 *
 * 模型：
 *   width = base × pressureFactor × speedFactor × entryEnvelope
 *   收笔时再乘 exitEnvelope（末 EXIT_SEGMENTS 段）。
 *   各段缓动统一使用 width_ease：中间变化慢、两端变化快。
 *
 * 所有函数都是纯函数（state 由调用方持有），可以逐项单测。
 */

export const PEN_FEEL = {
    PRESSURE_MIN: 0.6,       // 压力动态范围：最轻
    PRESSURE_MAX: 1.4,       // 最重（p=0.5 → 1.0 中性，鼠标不受影响）
    SPEED_MIN_RATIO: 0.35,   // 最快时的宽度下限
    SPEED_SMOOTH: 0.35,      // 速度 EMA 权重
    ENTRY_SEGMENTS: 4,       // 起笔包络段数
    ENTRY_MIN: 0.3,          // 起笔最细
    EXIT_SEGMENTS: 6,        // 收笔包络段数
    EXIT_MIN: 0.15,          // 收笔最细
    TAIL_PAUSE_MS: 20,       // 尾部停顿判定：超过它就不做强制收笔
};

const clamp01 = (v) => Math.max(0, Math.min(1, Number(v) || 0));

/**
 * 宽度缓动曲线：对称三次贝塞尔，控制点 (1/3, 0.7)、(2/3, 0.3)。
 * 由于 x 控制点为 1/3、2/3，x(t) = t 恒等，直接对 y 求值即可：
 *   f(0)=0、f(1)=1、f(0.5)=0.5、单调递增；
 *   两端斜率 2.1，中点斜率 0.45 —— 两端变化快、中间变化慢。
 * （原 smoothstep t*t*(3-2t) 的斜率分布正好相反：两端 0、中点 1.5。）
 */
export function width_ease(t) {
    const x = clamp01(t);
    const inv = 1 - x;
    return 3 * inv * inv * x * 0.7
        + 3 * inv * x * x * 0.3
        + x * x * x;
}

/** 压力因子：0..1 经 width_ease 映射到 0.6..1.4；0.5 恰好为 1（鼠标/无压感中性） */
export function pressure_factor(pressure) {
    const eased = width_ease(clamp01(pressure));
    return PEN_FEEL.PRESSURE_MIN
        + eased * (PEN_FEEL.PRESSURE_MAX - PEN_FEEL.PRESSURE_MIN);
}

/**
 * 速度因子：1 → SPEED_MIN_RATIO。
 * 速度区间按 baseWidth 缩放（与旧模型同量纲），但上限更低，正常书写速度
 * 就能接近下限，而不是只有飞快才变细。
 */
export function speed_factor(speed, baseWidth) {
    const speedScale = Math.max(0.4, Math.min(2.5, (Number(baseWidth) || 5) / 4));
    const maxSpeed = 1.5 * speedScale;
    const minSpeed = 0.15 * speedScale;
    const v = Number(speed) || 0;
    if (!(v > minSpeed)) return 1;
    if (v >= maxSpeed) return PEN_FEEL.SPEED_MIN_RATIO;
    const t = (v - minSpeed) / (maxSpeed - minSpeed);
    const eased = width_ease(t);
    return 1 - (1 - PEN_FEEL.SPEED_MIN_RATIO) * eased;
}

/** 起笔包络：前 ENTRY_SEGMENTS 段从 ENTRY_MIN 平滑到 1 */
export function entry_factor(index) {
    const i = Math.max(0, index | 0);
    if (i >= PEN_FEEL.ENTRY_SEGMENTS) return 1;
    const t = (i + 1) / PEN_FEEL.ENTRY_SEGMENTS;
    const eased = width_ease(t);
    return PEN_FEEL.ENTRY_MIN + (1 - PEN_FEEL.ENTRY_MIN) * eased;
}

/** 新建一份笔感状态（每条笔画一份） */
export function create_state() {
    return { speed: 0, segments: 0 };
}

/**
 * 单段宽度（含速度平滑与起笔包络；收笔包络在 apply_exit 里统一处理）。
 * @param {object} state - create_state() 的返回值
 * @param {{base:number, pressure:number, dist:number, dt:number}} seg
 * @returns {number}
 */
export function segment_width(state, { base, pressure, dist, dt }) {
    const b = Math.max(0.5, Number(base) || 5);
    const speed = (Number(dist) || 0) / Math.max(1, Number(dt) || 1);
    state.speed = state.speed > 0
        ? state.speed + (speed - state.speed) * PEN_FEEL.SPEED_SMOOTH
        : speed;
    const w = b * pressure_factor(pressure) * speed_factor(state.speed, b)
        * entry_factor(state.segments);
    state.segments++;
    return Math.max(0.5, w);
}

/**
 * 收笔：对末尾 EXIT_SEGMENTS 段乘收笔包络（原地修改并返回同一个数组）。
 * @param {{paused?:boolean}} [opts] paused=true 表示尾部有明显停顿
 *   （抬笔前最后一次移动距今 > TAIL_PAUSE_MS）：此时不做强制收尾，
 *   保留自然宽度，与实时预览一致。
 */
export function apply_exit(widths, opts = {}) {
    if (opts.paused === true) return widths;
    if (!Array.isArray(widths) || widths.length < 2) return widths;
    const n = widths.length;
    const span = Math.min(PEN_FEEL.EXIT_SEGMENTS, n);
    for (let i = n - span; i < n; i++) {
        const fromEnd = n - 1 - i;             // 0 = 最后一段
        const t = span <= 1 ? 1 : fromEnd / (span - 1);
        const eased = width_ease(t);
        widths[i] *= PEN_FEEL.EXIT_MIN + (1 - PEN_FEEL.EXIT_MIN) * eased;
    }
    return widths;
}

// 全局入口：batch-draw 通过 window.PenFeel 调用（与 ResolutionController 同一模式）。
// 缺失说明加载顺序被破坏，调用方降级为旧路径并报错；Node 测试环境没有 window，
// 静默跳过即可（测试直接 import 本模块的函数）。
try {
    window.PenFeel = {
        PEN_FEEL, width_ease, pressure_factor, speed_factor, entry_factor,
        create_state, segment_width, apply_exit,
    };
} catch (_) {}
