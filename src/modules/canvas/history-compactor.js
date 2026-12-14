/**
 * 历史压缩器 —— 把可压缩笔画烘进底图（快照命令）
 *
 * 压缩子集位图的两条路径（语义决策，2026-12-14 全量迁移·导出项）：
 *  - draw-only 子集 + 活体批注层在 WebGPU：走调度器 export_image → wgpu-renderer
 *    一次性 GPU 读回（透明底、目标物理尺寸），PNG 叠到「已含底图」的离屏画布之上；
 *  - 其余情况（子集含 erase / Canvas2D 回退后端 / GPU 读回或图片解码失败）：
 *    继续走旧算法 renderStrokesToContext 栅格化，逐字保留。
 *
 * 为什么含 erase 的子集不走 GPU 一次性读回：压缩快照会成为新的 baseImageURL，
 * 「已擦掉底图」的洞必须烘进去，否则撤销恢复时底图会被补回（数据丢失）。Canvas2D
 * 旧语义是「子集画在已含底图的画布上」——erase 段 destination-out 会擦到底图；
 * 而 GPU 一次性路径是透明底，erase 无对象可擦（把读回 PNG 叠到底图上也同样擦不掉
 * 底图），两者语义不等价。draw-only 子集无此问题（只有 source-over）。
 * 另外，Canvas2D 回退后端上也保持旧算法：调度器的 Canvas2D 导出助手不透传
 * penManager，而 DRAW_CONFIG.penEffectMode 默认 'limited'（笔锋参与栅格化），
 * 默认后端上的子集因此也必须走旧路径才能逐字不变。
 */
import { renderStrokesToContext } from './stroke-renderer.js';

let _compactIdleId = null;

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
 * @returns {{ initCompaction(), handleCompactStrokes(), cancelCompaction(), compactIdleId }}
 */
export function createHistoryCompactor(deps) {
    return {
        get compactIdleId() { return _compactIdleId; },

        initCompaction() {
            if (window.__HISTORY_ISOLATED) return;
            if (!deps.historyValidateCompact()) return;
            if (_compactIdleId !== null) return;

            const undoStack = deps.historyFetchUndoStack();
            if (undoStack.some(cmd => cmd.can_compact && !cmd.can_compact())) {
                console.log('检测到不可压缩的操作，跳过压缩');
                return;
            }

            _compactIdleId = requestIdleCallback(() => {
                _compactIdleId = null;
                this.handleCompactStrokes();
            }, { timeout: 2000 });
        },

        async handleCompactStrokes() {
            if (window.__HISTORY_ISOLATED) return;
            if (!deps.historyValidateCompact()) return;

            const undoStack = deps.historyFetchUndoStack();
            if (undoStack.some(cmd => cmd.can_compact && !cmd.can_compact())) {
                console.log('压缩执行前检测到不可压缩的操作，取消压缩');
                return;
            }

            const commandsToCompact = deps.historyFetchCommandsToCompact();
            if (commandsToCompact.length === 0) return;
            const compactTargetCount = commandsToCompact.length;

            const state = deps.state;
            const loadId = ++state.baseImageLoadId;
            state.compactSnapshotId = (state.compactSnapshotId || 0) + 1;
            const compactSnapshotId = state.compactSnapshotId;

            const beforeStrokes = deps.cloneStrokeDeep(state.strokeHistory);
            const frozenImageURL = state.baseImageURL;

            const strokesToCompactSet = new Set();
            commandsToCompact.forEach(cmd => {
                if (cmd.stroke) strokesToCompactSet.add(cmd.stroke);
            });
            const strokesToCompact = Array.from(strokesToCompactSet);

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
        },

        cancelCompaction() {
            if (_compactIdleId !== null) {
                cancelIdleCallback(_compactIdleId);
                _compactIdleId = null;
            }
        }
    };
}
