/**
 * 撤销/重做系统 - 命令模式实现
 * 管理 undo/redo 栈，支持命令压缩快照
 */
export const MAX_HISTORY_STEPS = 50;

let history_state = {
    undo_list: [],
    redo_list: [],
    is_executing: false,
    on_state_change: null
};

/**
 * 初始化历史管理器
 * @param {Object} [options] - 配置项，on_state_change: 状态变化回调
 */
export function history_init_manager(options = {}) {
    history_state.undo_list = [];
    history_state.redo_list = [];
    history_state.is_executing = false;
    history_state.on_state_change = options.on_state_change || null;
}

// 命令基类，定义 execute/undo/redo 接口
class Command {
    constructor(type) {
        this.type = type;
        this.timestamp = Date.now();
    }

    execute() {
        throw new Error('Command.execute() must be implemented');
    }

    undo() {
        throw new Error('Command.undo() must be implemented');
    }

    redo() {
        return this.execute();
    }

    can_compact() {
        return true;
    }
}

// 绘制命令：向 strokeHistory 添加或移除一笔
export class DrawCommand extends Command {
    constructor(options) {
        super('draw');
        this.stroke = options.stroke;
        this.strokeHistoryRef = options.strokeHistoryRef;
        this.redrawFn = options.redrawFn;
    }

    async execute(needRedraw = true) {
        if (!this.strokeHistoryRef.includes(this.stroke)) {
            this.strokeHistoryRef.push(this.stroke);
        }
        if (needRedraw && this.redrawFn) await this.redrawFn();
    }

    async undo() {
        const index = this.strokeHistoryRef.indexOf(this.stroke);
        if (index > -1) {
            this.strokeHistoryRef.splice(index, 1);
        }
        if (this.redrawFn) await this.redrawFn();
    }

    async redo() {
        await this.execute(true);
    }

    can_compact() {
        return true;
    }
}

// 清空命令：记录清空前全部笔画和底图，可一键恢复
export class ClearCommand extends Command {
    constructor(options) {
        super('clear');
        this.savedStrokeHistory = options.savedStrokeHistory || [];
        this.savedBaseImageURL = options.savedBaseImageURL || null;
        this.strokeHistoryRef = options.strokeHistoryRef;
        this.baseImageURLRef = options.baseImageURLRef;
        this.baseImageObjRef = options.baseImageObjRef;
        this.redrawFn = options.redrawFn;
        this.loadBaseImageFn = options.loadBaseImageFn;
    }

    async execute() {
        this.strokeHistoryRef.length = 0;
        this.baseImageURLRef.value = null;
        this.baseImageObjRef.value = null;
        if (this.redrawFn) await this.redrawFn();
    }

    async undo() {
        this.strokeHistoryRef.length = 0;
        this.savedStrokeHistory.forEach(s => this.strokeHistoryRef.push(s));

        this.baseImageURLRef.value = this.savedBaseImageURL;
        this.baseImageObjRef.value = null;

        if (this.savedBaseImageURL && this.loadBaseImageFn) {
            await this.loadBaseImageFn(this.savedBaseImageURL);
        } else if (this.redrawFn) {
            await this.redrawFn();
        }
    }

    async redo() {
        await this.execute();
    }

    can_compact() {
        return false;
    }
}

// 快照命令：用于压缩历史时的状态快照，记录压缩前后的状态
export class SnapshotCommand extends Command {
    constructor(options) {
        super('snapshot');
        this.beforeImageURL = options.beforeImageURL;
        this.afterImageURL = options.afterImageURL;
        this.beforeStrokes = options.beforeStrokes || [];
        this.afterStrokes = options.afterStrokes || [];
        this.strokeHistoryRef = options.strokeHistoryRef;
        this.baseImageURLRef = options.baseImageURLRef;
        this.baseImageObjRef = options.baseImageObjRef;
        this.redrawFn = options.redrawFn;
        this.loadBaseImageFn = options.loadBaseImageFn;
    }

    async execute() {
        this.strokeHistoryRef.length = 0;
        this.afterStrokes.forEach(s => this.strokeHistoryRef.push(s));
        this.baseImageURLRef.value = this.afterImageURL;
        this.baseImageObjRef.value = null;
        if (this.afterImageURL && this.loadBaseImageFn) {
            await this.loadBaseImageFn(this.afterImageURL);
        }
        if (this.redrawFn) await this.redrawFn();
    }

    async undo() {
        this.strokeHistoryRef.length = 0;
        this.beforeStrokes.forEach(s => this.strokeHistoryRef.push(s));
        this.baseImageURLRef.value = this.beforeImageURL;
        this.baseImageObjRef.value = null;
        if (this.beforeImageURL && this.loadBaseImageFn) {
            await this.loadBaseImageFn(this.beforeImageURL);
        }
        if (this.redrawFn) await this.redrawFn();
    }

    async redo() {
        await this.execute();
    }

    can_compact() {
        return false;
    }
}

/**
 * 检查点命令：WGPU 驻留管线下的轻量历史压缩。
 *
 * WGPU 接管时笔画几何已常驻 GPU 缓冲，追加成本 O(1)，不需要把旧笔画烘进
 * PNG 底图（既贵，又会让「后来的全量重绘只画 strokeHistory」丢掉已烘笔画）。
 * 这里只把 undo 栈里连续的可压缩 DrawCommand 合并成一条命令：笔画本身保留在
 * strokeHistory / 驻留缓冲中，撤销时按原序批量移除、重做时按原序批量加回，
 * 语义等价于逐条撤销/重做，但只占一次 undo 步数、零 PNG 编码与零深拷贝。
 */
export class CheckpointCommand extends Command {
    constructor(options) {
        super('checkpoint');
        this.commands = options.commands || [];
        this.strokeHistoryRef = options.strokeHistoryRef;
        this.redrawFn = options.redrawFn;
    }

    execute() {
        // 检查点创建时笔画已在 strokeHistory 中，执行为 no-op
    }

    undo() {
        for (const cmd of this.commands) {
            const stroke = cmd && cmd.stroke;
            if (!stroke) continue;
            const index = this.strokeHistoryRef.indexOf(stroke);
            if (index > -1) this.strokeHistoryRef.splice(index, 1);
        }
        if (this.redrawFn) return this.redrawFn();
    }

    redo() {
        for (const cmd of this.commands) {
            const stroke = cmd && cmd.stroke;
            if (!stroke) continue;
            if (!this.strokeHistoryRef.includes(stroke)) this.strokeHistoryRef.push(stroke);
        }
        if (this.redrawFn) return this.redrawFn();
    }

    can_compact() {
        return false;
    }
}

const _history_pending_queue = [];

/**
 * 执行命令并压入 undo 栈，清空 redo 栈
 * 当 undo 栈超过硬性上限（MAX_HISTORY_STEPS * 2）时强制裁剪
 * @param {Command} command - 待执行命令
 * @param {boolean} [needRedraw=true] - 是否需要重绘
 */
export async function history_execute_command(command, needRedraw = true) {
    if (history_state.is_executing) {
        _history_pending_queue.push({ command, needRedraw });
        return;
    }

    history_state.is_executing = true;
    try {
        await command.execute(needRedraw);
        history_state.undo_list.push(command);
        history_state.redo_list = [];

        const HARD_LIMIT = MAX_HISTORY_STEPS * 2;
        if (history_state.undo_list.length > HARD_LIMIT) {
            console.warn(`undoStack 超过硬性上限(${HARD_LIMIT}), 强制裁剪`);
            const excessCount = history_state.undo_list.length - MAX_HISTORY_STEPS;
            history_state.undo_list.splice(0, excessCount);
        }
    } finally {
        history_state.is_executing = false;
    }

    history_handle_state_change();

    if (_history_pending_queue.length > 0) {
        const next = _history_pending_queue.shift();
        await history_execute_command(next.command, next.needRedraw);
    }
}

/**
 * 检查是否可以撤销
 * @returns {boolean}
 */
export function history_validate_undo() {
    return history_state.undo_list.length > 0;
}

/**
 * 检查是否可以重做
 * @returns {boolean}
 */
export function history_validate_redo() {
    return history_state.redo_list.length > 0;
}

/**
 * 执行撤销：弹出 undo 栈顶命令并调用 undo()
 * @returns {Promise<Command|null>} 被撤销的命令，无命令可撤销时返回 null
 */
export async function history_handle_undo() {
    if (history_state.is_executing || history_state.undo_list.length === 0) return null;

    history_state.is_executing = true;
    let command;
    try {
        command = history_state.undo_list.pop();
        history_state.redo_list.push(command);
        await command.undo();
    } finally {
        history_state.is_executing = false;
    }

    history_handle_state_change();
    return command;
}

/**
 * 清空 undo/redo 栈
 */
export function history_delete_all() {
    history_state.undo_list = [];
    history_state.redo_list = [];
    history_handle_state_change();
}

/**
 * 获取 undo 栈引用
 * @returns {Array}
 */
export function history_fetch_undo_stack() {
    return history_state.undo_list;
}

export function history_handle_state_change() {
    if (history_state.on_state_change) {
        history_state.on_state_change({
            can_undo: history_validate_undo(),
            can_redo: history_validate_redo(),
            undoCount: history_state.undo_list.length,
            redoCount: history_state.redo_list.length
        });
    }
}

/**
 * 检查是否需要压缩（undo 栈超过 MAX_HISTORY_STEPS）
 * @returns {boolean}
 */
export function history_validate_compact() {
    return history_state.undo_list.length > MAX_HISTORY_STEPS;
}

/**
 * 获取需压缩的旧命令列表（超出 MAX_HISTORY_STEPS 的部分）
 * @returns {Array<Command>}
 */
export function history_fetch_commands_to_compact() {
    if (history_state.undo_list.length <= MAX_HISTORY_STEPS) {
        return [];
    }

    const compactCount = history_state.undo_list.length - MAX_HISTORY_STEPS;
    return history_state.undo_list.slice(0, compactCount);
}

/**
 * 将前 N 条旧命令替换为一条快照命令，完成压缩
 * @param {SnapshotCommand} snapshotCommand - 替换用的快照命令
 * @param {number} [explicitCount] - 显式指定压缩条数，不传则自动计算
 * @returns {boolean} 是否成功压缩
 */
export function history_format_compact(snapshotCommand, explicitCount) {
    const compactCount = explicitCount ?? (history_state.undo_list.length - MAX_HISTORY_STEPS);
    if (compactCount <= 0) return false;

    history_state.undo_list = [
        snapshotCommand,
        ...history_state.undo_list.slice(compactCount)
    ];

    history_handle_state_change();
    return true;
}

/**
 * 安全地重置执行锁定状态
 * 外部模块（如 blackboard 切换页面）需解锁时调用此方法而非直接修改 history_state
 */
export function history_reset_executing() {
    history_state.is_executing = false;
}

/**
 * 裁剪 undo 栈首部 N 条记录（用于文档阅读器限制历史步数）
 * @param {number} maxSteps - 保留的最大步数
 */
export function history_trim_undo_front(maxSteps) {
    while (history_state.undo_list.length > maxSteps) {
        history_state.undo_list.shift();
    }
}

/**
 * 获取 undo 栈顶部命令（不移除）
 * @returns {Command|undefined}
 */
export function history_peek_undo() {
    return history_state.undo_list[history_state.undo_list.length - 1];
}

export { history_state };
