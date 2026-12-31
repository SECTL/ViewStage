/**
 * 实时预览 sink — WGPU 预览表面的会话状态机（自 main.js 抽出，便于单元测试）
 *
 * 协议（batch-draw 调用方视角）：
 *   - begin()            一条笔画开始：确保 stage 就绪，并把当前历史记录进预览会话；
 *   - submit_segments(s) 一次 flush 的增量段：stage 就绪后直接转发，否则缓存补放；
 *   - end(tail)          一条笔画结束：复位预览表面（tail 记入回放快照；预览
 *                        stage 按整笔累积重建，几何已含终点收尾，不再追加）；
 *   - batching           K 段合并提交能力（batch-draw 据此攒批）；0 = 不合并；
 *   - unavailable        sticky 不可用（调用方据此卸载 sink、回退 Canvas2D overlay）。
 *
 * 会话状态机不变量（本模块存在的理由，对应审计 P1-4）：
 *   1. **end 排在 in-flight begin 之后**：end 不直接调用 stage.end，而是等当前
 *      begin（含其缓存补放）收口后再入队，保证「begin → 增量提交 → tail → end」
 *      的次序。旧实现 end 立即入队，begin 的补放循环随后把段提交到已结束的
 *      stage 上（被 activeFlag=false 丢弃），并把 forwarding 覆盖回 true。
 *   2. **begin 的收尾不覆盖 end**：end 之后 begin 不得再置 forwarding=true。
 *   3. **不跨笔复用旧 begin**：上一笔 begin 未收口时再次 begin 会开启新会话
 *      （旧会话的补放按代数作废），而不是返回旧 Promise 共享同一会话。
 *   4. **失败即回退一次**：stage 创建/开始/提交失败 → sticky 不可用，并把本笔
 *      已提交段原样回放 Canvas2D overlay（绝不与 overlay 同绘）。
 *
 * 本模块不 import 任何 wgpu 模块：stage 由调用方以 load_stage 注入
 * （main.js 里是动态 import，Canvas2D 路径因此零 wgpu 代码加载）。
 */

export function create_preview_sink(options = {}) {
    const {
        load_stage = null,              // async () => stage（动态 import + create_preview_stage）
        get_strokes = () => [],
        get_batch_manager = () => null,
        batching = 0,
        logger = null,
    } = options;

    let stage = null;        // 预览 stage（跨笔复用；表面按笔复位）
    let beginPromise = null; // 当前会话 begin 的收口 Promise（end 排在它之后）
    let session = 0;         // 会话代数：每次 begin 推进；旧异步续作据此作废
    let beginning = false;   // 当前会话的 begin 尚未收口
    let ending = false;      // 当前会话已请求收尾（begin 不得再置 forwarding）
    let forwarding = false;  // stage 就绪：后续段直接转发
    let unavailable = false; // sticky：本会话不再尝试 WebGPU 预览
    const recorded = [];     // 本笔已提交的段（失败时原样回放 overlay）
    const pending = [];      // stage 就绪前缓存的 flush 批次（就绪后按序补放）

    function _log(level, message, extra) {
        const fn = logger && typeof logger[level] === 'function'
            ? logger[level]
            : (typeof console !== 'undefined' && console && typeof console[level] === 'function'
                ? console[level] : null);
        if (!fn) return;
        try { extra === undefined ? fn.call(console, message) : fn.call(console, message, extra); }
        catch { /* 日志不影响主流程 */ }
    }

    /**
     * sticky 失败：卸载 sink、恢复 overlay，并把本笔已提交段（含 batch-draw 里
     * 尚未提交的残留）按原序回放，预览连续、不丢段。
     * @param {string} reason
     */
    function _deactivate(reason) {
        if (unavailable) return;
        unavailable = true;
        session++;          // 作废 in-flight begin 的补放与 forwarding 置位
        beginning = false;
        ending = false;
        forwarding = false;
        stage = null;
        const bdm = get_batch_manager();
        if (bdm) {
            try { bdm.set_preview_sink(null); } catch { /* 管理器可能已销毁 */ }
            try { bdm.show_overlay(); } catch { /* 同上 */ }
            const replay = recorded.splice(0);
            pending.length = 0;
            if (replay.length > 0 && typeof bdm.batch_draw_submit_raw_commands === 'function') {
                // 原样回放（宽度即实时预览真值）——预览连续、不丢段
                bdm.batch_draw_submit_raw_commands(replay);
            }
            // 合并模式下 batch-draw 缓冲里可能还有未提交的残留段（晚于已提交段）：
            // 取出并按序追加回放 —— recorded + 残留 = 本笔全量，次序不乱
            if (typeof bdm.take_sink_pending === 'function') {
                const stranded = bdm.take_sink_pending();
                if (stranded.length > 0 && typeof bdm.batch_draw_submit_raw_commands === 'function') {
                    bdm.batch_draw_submit_raw_commands(stranded);
                }
            }
        }
        _log('info', `[preview] WebGPU 实时预览不可用（${reason}），本笔剩余预览回退 Canvas2D overlay`);
    }

    /**
     * 一条笔画开始：开启新会话并异步让 stage 就绪。
     * 旧会话（begin 未收口）按代数作废，不共享 Promise。
     * @returns {Promise<boolean>} true=stage 已就绪；false=不可用/失败
     */
    function begin() {
        if (unavailable) return Promise.resolve(false);
        const my = ++session;
        beginning = true;
        ending = false;
        forwarding = false;
        recorded.length = 0;
        pending.length = 0;

        const p = (async () => {
            if (!stage) {
                if (typeof load_stage !== 'function') return false;
                stage = await load_stage();
            }
            if (my !== session) return false;      // 已被新 begin 作废
            if (!stage) return false;
            const ok = await stage.begin(get_strokes());
            if (my !== session) return false;
            if (!ok) {
                _deactivate('stage.begin 失败');
                return false;
            }
            // 历史已记录：把 begin 之前缓存的批次按序补放（一笔开头几帧）
            while (pending.length > 0 && my === session) {
                const items = pending.shift();
                if (!(await stage.submit_segments(items))) return false;
            }
            // end 已请求收尾：不得把 forwarding 覆盖回 true（P1-4 的第二个缺陷）
            if (my !== session || ending) return false;
            forwarding = true;
            return true;
        })().catch((err) => {
            _deactivate(err && err.message ? err.message : String(err));
            return false;
        }).finally(() => {
            if (my === session) beginning = false;
            if (beginPromise === p) beginPromise = null;
        });
        beginPromise = p;
        return p;
    }

    /**
     * 一次 flush 的增量段。
     * @returns {Promise<boolean>|null} 已转发时的提交 Promise；缓存/未激活时 null
     */
    function submit_segments(segments) {
        if (unavailable) return null;
        const items = Array.isArray(segments) ? segments : [];
        if (items.length === 0) return null;
        recorded.push(...items);
        if (forwarding && stage) {
            const p = stage.submit_segments(items);
            return (p && typeof p.catch === 'function') ? p.catch(() => false) : p;
        }
        if (!beginning) begin();   // 防御：未被 begin 过
        pending.push(items);       // stage 未就绪：缓存，就绪后按序补放
        return null;
    }

    /**
     * 一条笔画结束：复位预览表面（tail 仅记入回放快照，stage 已含完整几何收尾）。
     * 等 in-flight begin（含补放）收口后再调用 stage.end；若期间已有新的一笔
     * begin 接管，则放弃收尾（新会话会重新 begin 表面）。
     * @param {Array<Object>} [tail]
     * @returns {Promise<boolean|void>}
     */
    function end(tail = []) {
        ending = true;
        forwarding = false;
        const my = session;
        const tailItems = Array.isArray(tail) ? tail : [];
        if (tailItems.length > 0) recorded.push(...tailItems);
        const st = stage;
        const wait = beginPromise ? beginPromise.catch(() => {}) : Promise.resolve();
        return wait.then(() => {
            if (my !== session) return false;   // 新的一笔已接管
            if (!st) {
                recorded.length = 0;
                pending.length = 0;
                return false;
            }
            return Promise.resolve(st.end(tailItems))
                .catch((err) => {
                    _log('warn', '[preview] 预览表面收尾异常：', err);
                    return false;
                })
                .finally(() => {
                    recorded.length = 0;
                    pending.length = 0;
                });
        });
    }

    /** 销毁（幂等）：不再触达 stage */
    function destroy() {
        unavailable = true;
        session++;
        beginning = false;
        ending = false;
        forwarding = false;
        stage = null;
        pending.length = 0;
        recorded.length = 0;
    }

    return {
        batching,
        get ready() { return forwarding && !!stage; },
        get unavailable() { return unavailable; },
        get beginning() { return beginning; },
        get forwarding() { return forwarding; },
        begin,
        submit_segments,
        end,
        destroy,
        _deactivate,
    };
}
