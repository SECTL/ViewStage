/**
 * 對照窗格筆跡歷史 —— 每窗格獨立的 strokeHistory / 撤銷 / 重做棧
 *
 * 隔離承諾（雙圖對照規格硬性要求）：
 *   - 兩個窗格各持有一個 create_pane_history() 實例，互不共享任何引用；
 *   - 筆跡只進「活動窗格」的歷史：調度層（compare/index.js）在 route_stroke
 *     時只寫入活動窗格，對側歷史的 push/undo/redo 一律不可達；
 *   - 撤銷只彈活動窗格自己的棧：左窗格撤銷不可能動到右窗格的筆跡。
 *
 * 形狀契約：stroke 與主路徑 state.strokeHistory 的元素同形
 * （{ type: 'draw'|'erase', color, lineWidth, points:[{fromX,fromY,toX,toY}], ... }），
 * 因此可直接交給 stroke-renderer.renderStrokesToContext 與渲染後端調度器，
 * 無需為對照模式另造一種筆跡格式。
 */

/**
 * 創建一個窗格的獨立筆跡歷史。
 * @returns {Object} 歷史句柄
 */
export function create_pane_history() {
    /** @type {Array<Object>} */
    const strokes = [];
    /** @type {Array<Object>} 撤銷後待重做的筆跡（本窗格私有） */
    const redoStack = [];

    return {
        /** 筆跡數組（只讀引用，勿直接改寫） */
        get strokes() { return strokes; },
        get size() { return strokes.length; },
        get can_undo() { return strokes.length > 0; },
        get can_redo() { return redoStack.length > 0; },

        /**
         * 追加一筆（只應由活動窗格的路由入口調用）。
         * 新筆跡會清空重做棧（與主路徑 history.js 的語義一致）。
         */
        push(stroke) {
            strokes.push(stroke);
            redoStack.length = 0;
            return stroke;
        },

        /**
         * 撤銷一筆：移到本窗格的重做棧。
         * @returns {Object|null} 被撤銷的筆跡；無筆跡時 null
         */
        undo() {
            if (strokes.length === 0) return null;
            const stroke = strokes.pop();
            redoStack.push(stroke);
            return stroke;
        },

        /**
         * 重做一筆：从重做棧移回筆跡數組。
         * @returns {Object|null} 被重做的筆跡；無可重做時 null
         */
        redo() {
            if (redoStack.length === 0) return null;
            const stroke = redoStack.pop();
            strokes.push(stroke);
            return stroke;
        },

        /** 整窗格清空（筆跡 + 重做棧） */
        clear() {
            strokes.length = 0;
            redoStack.length = 0;
        },
    };
}