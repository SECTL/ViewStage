import { DeviceType } from './types.js';

/**
 * 设备感知容差配置（单位: px）
 *   DragTolerance    = { Mouse: 1.0, Touch: 16.0, Stylus: 4.0 }  — 拖拽触发阈值
 *   HitTestTolerance = { Mouse: 3.0, Touch: 10.0, Stylus: 5.0 }  — 命中测试阈值
 *   DragLight        = { Mouse: 1.0, Touch: 4.0,  Stylus: 2.0 }  — 轻度拖拽阈值
 */
export const TOLERANCE = Object.freeze({
    DRAG:                         { mouse: 1,  touch: 16, stylus: 4  },
    DRAG_LIGHT:                   { mouse: 1,  touch: 4,  stylus: 2  },
    HIT_TEST:                     { mouse: 3,  touch: 10, stylus: 5  },
    PINCH:                        { mouse: 1,  touch: 8,  stylus: 4  },
});

/**
 * 两指最小有效距离（px）：低于此值冻结缩放更新（不发射 delta、不更新参考距离），
 * 防止两指并拢/交叉时增量比或缩放比爆炸导致画布瞬移
 */
export const PINCH_MIN_DISTANCE = 20;

/** 单帧增量比上下限，防御指针事件丢失/跳变导致的异常大步长 */
export const PINCH_FRAME_RATIO_MAX = 3;
export const PINCH_FRAME_RATIO_MIN = 1 / 3;

/**
 * 批注模式的「缩放启动距离」（px）：两指间距相对初始值变化不足该距离时，
 * 只发射平移（缩放比恒为 1），不缩放。移动模式不启用（置 0）。
 * 目的：书写时扶屏/误触的手指轻微张合不该改变页面缩放，只跟随中点移动。
 */
export const PINCH_ANNOTATE_SCALE_ARM_PX = 40;

/**
 * 起笔超过该时长后新落下的手指一律视为误触（掌托）：
 * 不缩放、不打断笔画、不参与 pinch 配对，直到它抬起。
 * 100ms 内的第二指仍按双指手势处理 —— 此时笔画最多是一个点，取消的代价可忽略。
 * 由消费者（阅读器 / 展台批注）在 inputDown 里标记、pinch 的
 * blockStart/pointerFilter 里生效。
 */
export const PINCH_IGNORE_NEW_FINGER_AFTER_MS = 100;

/**
 * 获取指定设备类型的容差值
 * @param {{ mouse: number, touch: number, stylus: number }} toleranceSet
 * @param {string} deviceType - DeviceType 的值
 * @returns {number}
 */
export function getTolerance(toleranceSet, deviceType) {
    if (deviceType === DeviceType.Touch) return toleranceSet.touch;
    if (deviceType === DeviceType.Stylus) return toleranceSet.stylus;
    return toleranceSet.mouse;
}

/**
 * 从 PointerEvent 或 TouchEvent 中检测设备类型
 * @param {PointerEvent|TouchEvent|MouseEvent} event
 * @returns {string} DeviceType 中的值
 */
export function detectDeviceType(event) {
    if (event.pointerType) {
        if (event.pointerType === 'touch') return DeviceType.Touch;
        if (event.pointerType === 'pen') return DeviceType.Stylus;
        return DeviceType.Mouse;
    }

    if (event instanceof TouchEvent || window.TouchEvent && event instanceof TouchEvent) {
        return DeviceType.Touch;
    }

    return DeviceType.Mouse;
}

/**
 * 设备分类辅助：detectDeviceType 供 InputSource 归一化指针来源。
 * （原 isRealMouse 判定函数无任何调用方，已移除）
 */
