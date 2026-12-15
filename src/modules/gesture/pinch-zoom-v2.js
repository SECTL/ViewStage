import { DeviceType, VirtualDeviceType, DeviceInputEvent, DeviceInputStartingEvent, DeviceInputStartedEvent, DeviceInputCompletedEvent } from './types.js';
import { getTolerance, TOLERANCE, detectDeviceType, PINCH_MIN_DISTANCE, PINCH_FRAME_RATIO_MAX, PINCH_FRAME_RATIO_MIN } from './tolerance.js';

/** 微动死区：比值变化低于该阈值视为触控噪声 */
const EMIT_DEAD_BAND_RATIO = 0.001;
/** 微动死区：中点位移平方低于该阈值视为触控噪声（0.75px） */
const EMIT_DEAD_BAND_MID_SQ = 0.75 * 0.75;

/**
 * 两指捏合识别器 V2 — 增量式缩放 + 中点锚点 + 帧对齐发射
 *
 * 与 V1 的区别：
 * - ev.scale 为增量比（每帧相对于上一帧的距离比），非累积比
 * - 无缩放死区：到达边界后反向操作立即生效，无需 resetScaleReference
 * - centerX/Y 始终为两指中点（V1 由消费者自行用 finger0 计算锚点）
 *
 * 发射模型：inputMove 仅做调度，实际计算在 requestAnimationFrame 回调中以
 * 两指最新位置执行 —— 同一显示帧内的多个事件合并为一次 delta：
 * - 配对始终为帧内最新值，消除逐事件发射的新旧配对交替抖动
 * - 单指静止（锚指+滑动指手势）时直接复用其存储位置，不会冻结
 * - 发射频率与屏幕刷新对齐，消费者 DOM 写入天然合并
 */
export class PinchZoomSourceV2 {
    /**
     * @param {InputSource} inputSource - 已绑定的 InputSource 实例
     * @param {object} [options]
     * @param {object} [options.toleranceSet] - 容差配置，默认 TOLERANCE.PINCH
     * @note V2 不在模块内钳制缩放边界（由 ZoomWallDamper 在消费侧统一处理），
     *       minScale/maxScale 入参仅作占位、不再存储（原字段为死代码，已移除；
     *       与 ViewPDF 同期版本保持一致：该处字段在 PDF 侧也从未被读取）
     */
    constructor(inputSource, options = {}) {
        this._input = inputSource;
        this._toleranceSet = options.toleranceSet || TOLERANCE.PINCH;
        // 发射死区可配：批注模式放大，防止手指轻微移动/扶屏误触发缩放
        this._emitDeadBandRatio = EMIT_DEAD_BAND_RATIO;
        this._emitDeadBandMidSq = EMIT_DEAD_BAND_MID_SQ;

        // 缩放启动距离（px）：批注模式下间距变化未达该值前只发射平移。
        // _scaleArmed 一旦置真在本轮 pinch 内保持，避免在阈值附近来回抖。
        this._scaleArmDistance = 0;
        this._scaleArmed = false;

        // 多指过滤 / 起手拦截（由消费者注入）：
        // - _pointerFilter(id)：返回 false 的指针不参与 pinch 配对（被忽略的误触手指）
        // - blockStart()：返回 true 时不启动 pinch（批注进行中超过 100ms 的误触）
        this._pointerFilter = null;
        this.blockStart = null;
        this._eligibleCache = [];
        // 过滤结果的缓存版本：与 InputSource.activeVersion 对齐，只有指针集合
        // 增删（或过滤器本身变化）才重算，而不是每个 move 都全表过滤一遍
        this._eligibleVersion = -1;

        this._isPinching = false;
        this._pinchIds = [];
        this._prevDistance = 0;
        this._initialDistance = 0;
        this._startMidX = 0;
        this._startMidY = 0;
        this._toleranceSq = 0;
        this._beyondTolerance = false;

        this._startDelayMs = 0;
        this._firstFingerTime = 0;

        this._isPending = false;
        this._pendingPinchIds = [];
        this._pendingStartPos0 = { x: 0, y: 0 };
        this._pendingStartPos1 = { x: 0, y: 0 };

        // 帧对齐发射状态
        this._emitRafId = null;
        this._lastEmitMidX = 0;
        this._lastEmitMidY = 0;

        this._finger0 = { x: 0, y: 0 };
        this._finger1 = { x: 0, y: 0 };
        this._deltaPayload = {
            scale: 1, centerX: 0, centerY: 0,
            originScale: 1, deltaScale: 0,
            startMidX: 0, startMidY: 0,
            finger0: this._finger0, finger1: this._finger1,
        };

        this.onPinchStarted = null;
        this.onPinchDelta = null;
        this.onPinchCompleted = null;

        this._onInputDown = this._onInputDown.bind(this);
        this._onInputMove = this._onInputMove.bind(this);
        this._onInputUp = this._onInputUp.bind(this);
        // rAF 回调只绑定一次：此前每帧新建箭头函数
        this._boundEmitPinchFrame = this._emit_pinch_frame.bind(this);

        inputSource.on('inputDown', this._onInputDown);
        inputSource.on('inputMove', this._onInputMove);
        inputSource.on('inputUp', this._onInputUp);
    }

    get isPinching() {
        return this._isPinching;
    }

    cancelPinch() {
        if (this._isPinching) {
            this._finishPinch(VirtualDeviceType.LostCapture);
        }
    }

    get startDelayMs() {
        return this._startDelayMs;
    }
    set startDelayMs(v) {
        this._startDelayMs = Math.max(0, v);
    }

    /** 切换容差集（批注模式用更大 touch 阈值；传 null 恢复默认 PINCH） */
    setToleranceSet(set) {
        this._toleranceSet = set || TOLERANCE.PINCH;
    }

    /**
     * 设置发射死区（批注模式放大）：单帧距离比偏离 1 低于 ratio、
     * 且中点位移低于 midPx 时视为触控噪声，不发射缩放 delta。
     */
    setDeadBand(ratio, midPx) {
        this._emitDeadBandRatio = Math.max(0, ratio);
        const m = Math.max(0, midPx);
        this._emitDeadBandMidSq = m * m;
    }

    /** 恢复默认死区（移动模式：一移动手指就缩放） */
    resetDeadBand() {
        this._emitDeadBandRatio = EMIT_DEAD_BAND_RATIO;
        this._emitDeadBandMidSq = EMIT_DEAD_BAND_MID_SQ;
    }

    /**
     * 缩放启动距离（px）：两指间距相对初始值的变化未达该值前，缩小/放大比恒为 1，
     * 只按中点平移；达到后从当前间距平滑开始缩放。0 表示不启用（移动模式）。
     */
    get scaleArmDistance() {
        return this._scaleArmDistance;
    }
    set scaleArmDistance(v) {
        this._scaleArmDistance = Math.max(0, v || 0);
    }

    /**
     * 过滤参与 pinch 的指针：返回 false 的指针（被忽略的误触手指）不参与配对。
     * 传 null 恢复「全部参与」。
     */
    setPointerFilter(fn) {
        this._pointerFilter = typeof fn === 'function' ? fn : null;
        this._eligibleVersion = -1;
    }

    /** 当前可参与 pinch 的活跃指针（无过滤时直接复用 InputSource 的缓存数组） */
    _eligibleEvents() {
        const events = this._input.activeEvents;
        if (!this._pointerFilter) return events;
        // 指针集合未变且过滤器未换：直接复用上次过滤结果
        const version = this._input.activeVersion;
        if (version !== undefined && version === this._eligibleVersion) {
            return this._eligibleCache;
        }
        const out = this._eligibleCache;
        let n = 0;
        for (let i = 0; i < events.length; i++) {
            if (this._pointerFilter(events[i].id)) out[n++] = events[i];
        }
        out.length = n;
        this._eligibleVersion = version;
        return out;
    }

    destroy() {
        this._input.off('inputDown', this._onInputDown);
        this._input.off('inputMove', this._onInputMove);
        this._input.off('inputUp', this._onInputUp);
        this._cancel_pinch_emit();
        this._isPinching = false;
        this._isPending = false;
        this._pendingPinchIds = [];
        this._pointerFilter = null;
        this.blockStart = null;
    }

    _onInputDown(ev) {
        if (this._isPinching || this._isPending) return;

        const count = this._input.activeCount;

        if (count === 1) {
            this._firstFingerTime = performance.now();
            return;
        }

        if (count < 2) return;

        // 消费者可以整体拦下这次多指：批注进行中超过 100ms 后落下的手指一律
        // 视为误触（掌托），既不缩放也不打断笔画。
        if (this.blockStart && this.blockStart()) return;

        const events = this._eligibleEvents();
        if (events.length < 2) return;

        if (this._startDelayMs > 0) {
            const elapsed = performance.now() - this._firstFingerTime;
            if (elapsed > this._startDelayMs) {
                this._isPending = true;
                this._pendingPinchIds = [events[0].id, events[1].id];
                this._pendingStartPos0.x = events[0].position.x;
                this._pendingStartPos0.y = events[0].position.y;
                this._pendingStartPos1.x = events[1].position.x;
                this._pendingStartPos1.y = events[1].position.y;
                return;
            }
        }

        this._pinchIds = [events[0].id, events[1].id];
        this._startPinch(events[0].position, events[1].position);
    }

    _startPinch(pos0, pos1) {
        const dx = pos0.x - pos1.x;
        const dy = pos0.y - pos1.y;
        this._initialDistance = Math.sqrt(dx * dx + dy * dy);
        this._prevDistance = this._initialDistance;
        this._startMidX = (pos0.x + pos1.x) / 2;
        this._startMidY = (pos0.y + pos1.y) / 2;
        this._lastEmitMidX = this._startMidX;
        this._lastEmitMidY = this._startMidY;
        this._beyondTolerance = false;
        this._scaleArmed = false;

        const tol = getTolerance(this._toleranceSet, DeviceType.Touch);
        this._toleranceSq = tol * tol;

        this._isPinching = true;

        if (this.onPinchStarted) {
            this.onPinchStarted({
                scale: 1,
                centerX: this._startMidX,
                centerY: this._startMidY,
                originScale: 1,
                deltaScale: 0,
                finger0: { x: pos0.x, y: pos0.y },
                finger1: { x: pos1.x, y: pos1.y },
            });
        }
    }

    _onInputMove(ev) {
        if (this._isPending) {
            // 等待期间笔画已超过 100ms：误触手指不再有机会升级成 pinch
            if (this.blockStart && this.blockStart()) {
                this._isPending = false;
                this._pendingPinchIds = [];
                return;
            }
            const events = this._eligibleEvents();
            let f0 = null, f1 = null;
            for (let i = 0; i < events.length; i++) {
                const e = events[i];
                if (e.id === this._pendingPinchIds[0]) f0 = e;
                if (e.id === this._pendingPinchIds[1]) f1 = e;
            }
            if (!f0 || !f1) {
                this._isPending = false;
                this._pendingPinchIds = [];
                return;
            }

            const tol = getTolerance(this._toleranceSet, DeviceType.Touch);
            // BOTH 语义：两指都超过容差才激活缩放。
            // 防止批注模式下一指书写、另一指搭扶时，书写指的移动误触发缩放切断笔画
            const f0Moved = Math.abs(f0.position.x - this._pendingStartPos0.x) > tol ||
                Math.abs(f0.position.y - this._pendingStartPos0.y) > tol;
            const f1Moved = Math.abs(f1.position.x - this._pendingStartPos1.x) > tol ||
                Math.abs(f1.position.y - this._pendingStartPos1.y) > tol;
            if (f0Moved && f1Moved) {
                this._isPending = false;
                this._pendingPinchIds = [];
                this._pinchIds = [f0.id, f1.id];
                this._startPinch(f0.position, f1.position);
            }
            return;
        }

        if (!this._isPinching) return;
        if (this._input.activeCount < 2) {
            this._finishPinch(VirtualDeviceType.Device);
            return;
        }

        // 每个 move 都记下两指的最新位置：抬起手指时 inputUp 会先把指针从
        // activeEvents 删掉，而这一帧的 rAF 可能还没跑。_finishPinch 补射时
        // 只能靠这里存下的位置还原最后一帧的增量。
        const moves = this._input.activeEvents;
        for (let i = 0; i < moves.length; i++) {
            const e = moves[i];
            if (e.id === this._pinchIds[0]) {
                this._finger0.x = e.position.x;
                this._finger0.y = e.position.y;
            } else if (e.id === this._pinchIds[1]) {
                this._finger1.x = e.position.x;
                this._finger1.y = e.position.y;
            }
        }

        // 帧对齐发射：本帧稍后用两指最新位置统一计算
        this._schedule_pinch_emit();
    }

    _cancel_pinch_emit() {
        if (this._emitRafId !== null) {
            cancelAnimationFrame(this._emitRafId);
            this._emitRafId = null;
        }
    }

    _schedule_pinch_emit() {
        if (this._emitRafId !== null) return;
        this._emitRafId = requestAnimationFrame(this._boundEmitPinchFrame);
    }

    _emit_pinch_frame() {
        this._emitRafId = null;
        if (!this._isPinching) return;

        const events = this._eligibleEvents();
        let f0Ev = null, f1Ev = null;
        for (let i = 0; i < events.length; i++) {
            const e = events[i];
            if (e.id === this._pinchIds[0]) f0Ev = e;
            else if (e.id === this._pinchIds[1]) f1Ev = e;
        }
        // 抬起手指时 activeEvents 已删掉那根手指，但最后一帧的 move 可能还没发射。
        // 用上一帧存下的位置补射；若两指都还没记录过（距离 0），下面的最小距离守卫会跳过。
        const pos0 = f0Ev ? f0Ev.position : this._finger0;
        const pos1 = f1Ev ? f1Ev.position : this._finger1;
        if (f0Ev) { this._finger0.x = pos0.x; this._finger0.y = pos0.y; }
        if (f1Ev) { this._finger1.x = pos1.x; this._finger1.y = pos1.y; }

        const dx = pos0.x - pos1.x;
        const dy = pos0.y - pos1.y;
        const currentDist = Math.sqrt(dx * dx + dy * dy);
        const midX = (pos0.x + pos1.x) / 2;
        const midY = (pos0.y + pos1.y) / 2;

        // 最小距离冻结：两指几乎并拢/交叉时距离不可信（微小抖动即产生巨大增量比），
        // 冻结期间不发射 delta、不更新参考距离，跨越该区间后自动恢复链式一致。
        // 注：prevDistance===0（起始即并拢）无需特判——下方激活分支会以当前距离
        // 重建参考值实现自愈；比值分母的 Math.max(prev, MIN) 已保证无除零
        if (currentDist < PINCH_MIN_DISTANCE) return;

        if (!this._beyondTolerance) {
            // 用初始距离和初始中点判断是否超过容差
            const distFromInitial = Math.abs(currentDist - this._initialDistance);
            const midDxFromStart = midX - this._startMidX;
            const midDyFromStart = midY - this._startMidY;
            const midMoveSq = midDxFromStart * midDxFromStart + midDyFromStart * midDyFromStart;
            if (distFromInitial < getTolerance(this._toleranceSet, DeviceType.Touch) &&
                midMoveSq < this._toleranceSq) {
                return;
            }
            this._beyondTolerance = true;
            // 首次超过容差，将 prevDistance 设为当前距离，后续帧用增量比
            this._prevDistance = currentDist;
        }

        // V2 核心：增量式缩放，每帧相对于上一帧。
        // 参考距离钳制下限：起始即并拢时（prevDistance < MIN）防止除以极小值；
        // 单帧比值夹取上下限，防御指针事件丢失/跳变导致的异常大步长
        let incrementalRatio = currentDist / Math.max(this._prevDistance, PINCH_MIN_DISTANCE);
        if (incrementalRatio > PINCH_FRAME_RATIO_MAX) incrementalRatio = PINCH_FRAME_RATIO_MAX;
        else if (incrementalRatio < PINCH_FRAME_RATIO_MIN) incrementalRatio = PINCH_FRAME_RATIO_MIN;

        // 缩放启动距离（批注模式）：间距变化不足时只平移 —— 比值恒为 1，
        // 但参考距离照常跟随当前值。这样真正启动的那一帧是从当前间距平滑开始，
        // 而不会把之前攒下的比值一次性兑现（否则一过阈值页面猛跳一下）。
        if (this._scaleArmDistance > 0 && !this._scaleArmed) {
            if (Math.abs(currentDist - this._initialDistance) < this._scaleArmDistance) {
                this._prevDistance = Math.max(currentDist, PINCH_MIN_DISTANCE);
                incrementalRatio = 1;
            } else {
                this._scaleArmed = true;
            }
        }

        // 微动死区：比值变化与中点位移同时低于阈值视为触控噪声，跳过本次发射。
        // 不更新 prevDistance —— 真实慢速缩放无损累积，往复噪声相互抵消
        const emitMidDx = midX - this._lastEmitMidX;
        const emitMidDy = midY - this._lastEmitMidY;
        if (Math.abs(incrementalRatio - 1) < this._emitDeadBandRatio &&
            emitMidDx * emitMidDx + emitMidDy * emitMidDy < this._emitDeadBandMidSq) {
            return;
        }

        // 更新参考距离。同样钳制下限，保证下一帧分母不会是极小值
        this._prevDistance = Math.max(currentDist, PINCH_MIN_DISTANCE);
        this._lastEmitMidX = midX;
        this._lastEmitMidY = midY;

        if (this.onPinchDelta) {
            const p = this._deltaPayload;
            p.scale = incrementalRatio;
            p.centerX = midX;
            p.centerY = midY;
            p.originScale = incrementalRatio;
            p.deltaScale = incrementalRatio - 1.0;
            p.startMidX = this._startMidX;
            p.startMidY = this._startMidY;
            this.onPinchDelta(p);
        }
    }

    _onInputUp(ev) {
        if (this._isPending && this._pendingPinchIds.indexOf(ev.id) !== -1) {
            this._isPending = false;
            this._pendingPinchIds = [];
            return;
        }

        if (!this._isPinching && this._input.activeCount === 1) {
            this._firstFingerTime = performance.now();
        }

        if (!this._isPinching) return;

        if (this._pinchIds.indexOf(ev.id) !== -1) {
            this._finishPinch(VirtualDeviceType.Device);
            const events = this._eligibleEvents();
            if (events.length >= 2) {
                this._pinchIds = [events[0].id, events[1].id];
                this._startPinch(events[0].position, events[1].position);
            }
        }
    }

    _finishPinch(virtualType) {
        if (!this._isPinching) return;
        // 最后一帧 move 只是调度了 rAF，手指抬起时 inputUp 已把指针从
        // activeEvents 删掉。先把待发射的增量补射出去（用存下的手指位置），
        // 再收尾；否则 _cancel_pinch_emit 会静默丢掉最后一段缩放。
        if (this._emitRafId !== null) {
            cancelAnimationFrame(this._emitRafId);
            this._emitRafId = null;
            this._emit_pinch_frame();
        }
        this._isPinching = false;
        this._pinchIds = [];
        this._cancel_pinch_emit();

        if (this.onPinchCompleted) {
            this.onPinchCompleted({
                scale: 1,
                centerX: this._startMidX,
                centerY: this._startMidY,
                originScale: 1,
                virtualType: virtualType,
            });
        }
    }
}