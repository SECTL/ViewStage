/**
 * 历史压缩器 —— 把可压缩笔画烘进底图（快照命令），或在 WGPU 接管下合并检查点
 *
 * 两条压缩路径（2026-12-14 导出项 + 2027-01-02 1000 笔性能优化）：
 *  - WGPU 接管 + 待压缩子集全为 draw：走 CheckpointCommand 轻量合并。笔画几何
 *    已常驻 GPU 缓冲，追加 O(1)，无需 PNG 底图/读回/全历史深拷贝；同时避免
 *    「压缩裁剪 strokeHistory 后，后续全量重绘不画 baseImageObj 导致丢笔画」的
 *    架构缺陷。检查点撤销时批量移除这批笔画，重做时按原序加回，语义等价。
 *  - 其余（Canvas2D 回退 / 子集含 erase / 未注入 CheckpointCommand）：沿用底图
 *    压缩，draw-only 子集 + 活体层在 WebGPU 时走 GPU 一次性读回；含 erase 时
 *    必须走 Canvas2D 旧算法（destination-out 要擦到底图，语义见下）。
 *
 * 为什么含 erase 的子集不走 GPU 一次性读回：压缩快照会成为新的 baseImageURL，
 * 「已擦掉底图」的洞必须烘进去，否则撤销恢复时底图会被补回（数据丢失）。Canvas2D
 * 旧语义是「子集画在已含底图的画布上」——erase 段 destination-out 会擦到底图；
 * 而 GPU 一次性路径是透明底，erase 无对象可擦（把读回 PNG 叠到底图上也同样擦不掉
 * 底图），两者语义不等价。draw-only 子集无此问题（只有 source-over）。
 * 另外，Canvas2D 回退后端上也保持旧算法：调度器的 Canvas2D 导出助手不透传
 * penManager，而 DRAW_CONFIG.penEffectMode 默认 'limited'（笔锋参与栅格化），
 * 默认后端上的子集因此也必须走旧路径才能逐字不变。
 *
 * 自锁修复：SnapshotCommand / CheckpointCommand 是先前压缩的产物，永久留在
 * undo 栈首且 can_compact() === false。若用整条 undo 栈（或含栈首的子集）判定
 * 不可压缩，第一次压缩后压缩会永久停摆，1000 笔几乎全堆在 strokeHistory。
 * 这里仅把真正的阻断命令（ClearCommand 等）视为不可压缩，旧快照允许被新快照替换。
 */
import { renderStrokesToContext } from './stroke-renderer.js';

let _compactIdleId = null;
let _compacting = false;

function _is_blocking_command(cmd) {
    if (!cmd || typeof cmd.can_compact !== 'function') return false;
    if (cmd.type === 'snapshot' || cmd.type === 'checkpoint') return false;
    return !cmd.can_compact();
}

/** data URL → HTMLImageElement（GPU 读回层叠放用）；解码失败 resolve(null) 回落旧算法 */
function load_image(src) {
    return new Promise((resolve) => {
        const img = new Image();
        img.onload = () => resolve(img);
        img.onerror = () => resolve(null);
        img.src = src;
    });
}

/**
 * 创建历史压缩器
 * @param {Object} deps
 * @param {Object} deps.state - 全局状态
 * @param {number} [deps.compactBatchMin=1] - 积压至少多少条待压缩命令才排 idle 压缩
 *        （默认 1 保持既有调用语义；主窗口注入 25，避免每笔都编码整张底图）
 * @param {Function} [deps.CheckpointCommand] - 注入 CheckpointCommand 时 WGPU 走轻量检查点合并
 * @param {Function} deps.cloneStrokeDeep
 * @param {Function} deps.fetchOffscreenCanvas
 * @param {Function} deps.releaseOffscreenCanvas
 * @param {Function} deps.exportCompactImage - (opts:{strokes,width,height}) => Promise<string|null>
 *        压缩子集位图导出（渲染后端调度器 export_image；WebGPU 接管 = GPU 读回）
 * @param {Function} deps.wgpuBypassesTiles - () => boolean 活体批注层是否在 WebGPU 上
 *        （未决策 / 已回退均为 false → 走旧算法，与主窗口 bypass 判定同一范式）
 * @param {Function} deps.renderAllStrokes
 * @param {Function} deps.loadBaseImage
 * @param {Function} deps.safeScaleFn
 * @param {Function} deps.penManager
 * @param {Function} deps.historyValidateCompact
 * @param {Function} deps.historyFetchUndoStack
 * @param {Function} deps.historyFetchCommandsToCompact
 * @param {Function} deps.historyFormatCompact
 * @param {Function} deps.SnapshotCommand
 * @returns {{ initCompaction(), handleCompactStrokes(), cancelCompaction(), compactIdleId, compacting }}
 */
export function createHistoryCompactor(deps) {
    return {
        get compactIdleId() { return _compactIdleId; },
        get compacting() { return _compacting; },

        initCompaction() {
            if (window.__HISTORY_ISOLATED) return;
            if (_compacting || _compactIdleId !== null) return;
            if (!deps.historyValidateCompact()) return;

            const batchMin = Number.isFinite(deps.compactBatchMin) ? Math.max(1, deps.compactBatchMin) : 1;
            const commandsToCompact = deps.historyFetchCommandsToCompact();
            if (commandsToCompact.length < batchMin) return;
            if (commandsToCompact.some(_is_blocking_command)) {
                console.log('待压缩命令含不可压缩的操作，跳过压缩');
                return;
            }

            _compactIdleId = requestIdleCallback(() => {
                _compactIdleId = null;
                this.handleCompactStrokes();
            }, { timeout: 2000 });
        },

        async handleCompactStrokes() {
            if (window.__HISTORY_ISOLATED) return;
            if (_compacting) return;
            if (!deps.historyValidateCompact()) return;

            const commandsToCompact = deps.historyFetchCommandsToCompact();
            if (commandsToCompact.length === 0) return;
            if (commandsToCompact.some(_is_blocking_command)) {
                console.log('压缩执行前检测到不可压缩的操作，取消压缩');
                return;
            }

            const state = deps.state;
            const compactTargetCount = commandsToCompact.length;

            // WGPU 轻量检查点合并：零 PNG 编码、零 GPU 读回、strokeHistory 保持完整。
            // 待压缩子集里若含旧检查点，按原序展开其下的 DrawCommand，使新检查点的
            // undo/redo 语义与逐条撤销完全一致；含底图快照（Canvas2D 回退遗留）则
            // 回退下方底图压缩路径。
            const canCheckpoint = deps.CheckpointCommand && deps.wgpuBypassesTiles()
                && commandsToCompact.every(cmd => cmd && (cmd.type === 'draw'
                    || (cmd.type === 'checkpoint' && Array.isArray(cmd.commands))));
            if (canCheckpoint) {
                const flatCommands = [];
                for (const cmd of commandsToCompact) {
                    if (cmd.type === 'checkpoint') flatCommands.push(...cmd.commands);
                    else flatCommands.push(cmd);
                }
                _compacting = true;
                try {
                    const checkpointCmd = new deps.CheckpointCommand({
                        commands: flatCommands,
                        strokeHistoryRef: state.strokeHistory,
                        redrawFn: () => deps.renderAllStrokes(),
                    });
                    deps.historyFormatCompact(checkpointCmd, compactTargetCount);
                } finally {
                    _compacting = false;
                }
                console.log('笔画已异步压缩（WGPU 检查点），保留最近', deps.historyFetchUndoStack().length, '步可撤销');
                return;
            }

            _compacting = true;
            try {
                const loadId = ++state.baseImageLoadId;
                state.compactSnapshotId = (state.compactSnapshotId || 0) + 1;
                const compactSnapshotId = state.compactSnapshotId;

                const frozenImageURL = state.baseImageURL;

                const strokesToCompactSet = new Set();
                commandsToCompact.forEach(cmd => {
                    if (cmd.stroke) strokesToCompactSet.add(cmd.stroke);
                });
                const strokesToCompact = Array.from(strokesToCompactSet);

                // 历史笔画一经提交即不可变；只深拷贝真正要烘进底图的笔画，
                // 其余笔画与 beforeStrokes 共享引用，把 O(N) 深拷贝降为 O(压缩批量)。
                const beforeStrokes = state.strokeHistory.map(s =>
                    strokesToCompactSet.has(s) ? deps.cloneStrokeDeep([s])[0] : s);

                if (!deps.historyValidateCompact()) {
                    console.log('压缩期间撤销栈已变化，取消压缩');
                    return;
                }

                const offscreen = deps.fetchOffscreenCanvas();
                const tempCtx = offscreen.ctx;
                const DRAW_CONFIG = window.DRAW_CONFIG;

                if (state.baseImageObj) {
                    tempCtx.drawImage(state.baseImageObj, 0, 0, DRAW_CONFIG.canvasW, DRAW_CONFIG.canvasH);
                }

                // draw-only 子集 + 活体层在 WebGPU → GPU 一次性读回（透明底无擦除语义问题）；
                // 其余情况回落下方旧算法（erase 段 destination-out 才能擦到底图，见头部注释）
                const hasEraseStroke = strokesToCompact.some(s => s && s.type === 'erase');
                let layerImageURL = null;
                if (!hasEraseStroke && deps.wgpuBypassesTiles()) {
                    layerImageURL = await deps.exportCompactImage({
                        strokes: strokesToCompact,
                        width: offscreen.canvas.width,
                        height: offscreen.canvas.height,
                    });
                }

                if (loadId !== state.baseImageLoadId) {
                    deps.releaseOffscreenCanvas(offscreen);
                    return;
                }
                if (compactSnapshotId !== state.compactSnapshotId) {
                    console.log('压缩快照已过期,取消操作');
                    deps.releaseOffscreenCanvas(offscreen);
                    return;
                }

                const layer = layerImageURL ? await load_image(layerImageURL) : null;
                if (layer) {
                    tempCtx.drawImage(layer, 0, 0, DRAW_CONFIG.canvasW, DRAW_CONFIG.canvasH);
                } else {
                    await renderStrokesToContext(tempCtx, strokesToCompact, {
                        renderScale: deps.safeScaleFn(),
                        penManager: deps.penManager()
                    });
                }

                const afterImageURL = offscreen.canvas.toDataURL('image/png');

                const remainingStrokes = state.strokeHistory.filter(s => !strokesToCompactSet.has(s));
                state.strokeHistory.length = 0;
                remainingStrokes.forEach(s => state.strokeHistory.push(s));

                const afterStrokes = [...state.strokeHistory];

                const snapshotCmd = new deps.SnapshotCommand({
                    beforeImageURL: frozenImageURL,
                    afterImageURL,
                    beforeStrokes,
                    afterStrokes,
                    strokeHistoryRef: state.strokeHistory,
                    baseImageURLRef: { get value() { return state.baseImageURL; }, set value(v) { state.baseImageURL = v; } },
                    baseImageObjRef: { get value() { return state.baseImageObj; }, set value(v) { state.baseImageObj = v; } },
                    redrawFn: () => deps.renderAllStrokes(),
                    loadBaseImageFn: (url) => deps.loadBaseImage(url)
                });

                deps.historyFormatCompact(snapshotCmd, compactTargetCount);

                state.baseImageURL = afterImageURL;
                state.baseImageObj = null;
                const img = new Image();
                img.onload = () => {
                    if (loadId === state.baseImageLoadId) {
                        state.baseImageObj = img;
                        if (window.tileRenderer) window.tileRenderer.mark_all();
                    }
                    deps.releaseOffscreenCanvas(offscreen);
                };
                img.onerror = () => deps.releaseOffscreenCanvas(offscreen);
                img.src = afterImageURL;

                console.log('笔画已异步压缩，保留最近', deps.historyFetchUndoStack().length, '步可撤销');
            } finally {
                _compacting = false;
            }
        },

        cancelCompaction() {
            if (_compactIdleId !== null) {
                cancelIdleCallback(_compactIdleId);
                _compactIdleId = null;
            }
        }
    };
}
