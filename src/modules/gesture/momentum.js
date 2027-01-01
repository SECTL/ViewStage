/**
 * 惯性移动常量与纯函数 —— 1:1 移植自 ViewPDF src/modules/pdf/reader/motion.js。
 * 主窗口与小黑板共用，保证两处手感、速度上限与速率档位完全一致。
 */

/**
 * 惯性速度上限（单位与 _gestureVx/vy 相同：每 16.7ms 的像素）。
 *
 * 60 ≈ 3600 px/s。摩擦每帧保留 0.94，几何级数下总滑行距离约
 * `60 / (1 - 0.94) ≈ 1000px`，正好一屏 1080p 的高度：再快就会一甩跳过
 * 一整屏，用户会丢失阅读位置。正常手速甩动（20~40）完全不受影响；
 * 滚轮缩放按画布平移估速时单帧可达数百，全靠这道上限收敛。
 * 钳制是矢量的（等比缩放），只压速度、不改方向。
 */
export const MOMENTUM_MAX_SPEED = 60;

/**
 * 惯性滑行的基础衰减（每 16.7ms 的速度保留比例）。
 *
 * 设置 `momentumLevel` 选档：slow / normal / fast / ultra。值越大阻力越小、
 * 松手后滑得越远；normal = 0.94 与历史行为一致。缺省/非法值一律按 normal。
 */
export const MOMENTUM_FRICTION = { slow: 0.90, normal: 0.94, fast: 0.96, ultra: 0.98 };

/** 按 momentumLevel 取基础衰减；非法值回退 normal */
export function momentum_friction_base(level) {
    return MOMENTUM_FRICTION[level] || MOMENTUM_FRICTION.normal;
}

/** 矢量钳制系数：等比缩放保持方向，只压速度；零内存分配 */
export function momentum_clamp_factor(vx, vy, maxSpeed = MOMENTUM_MAX_SPEED) {
    const speed = Math.hypot(vx, vy);
    return speed > maxSpeed ? maxSpeed / speed : 1;
}
