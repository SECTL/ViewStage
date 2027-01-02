/**
 * modules/history.js — 撤销/重做命令引擎单元测试
 */
import { test, describe, beforeEach } from 'node:test';
import assert from 'node:assert/strict';
import {
    MAX_HISTORY_STEPS,
    history_init_manager,
    history_execute_command,
    history_validate_undo,
    history_validate_redo,
    history_handle_undo,
    history_delete_all,
    history_fetch_undo_stack,
    history_handle_state_change,
    history_validate_compact,
    history_fetch_commands_to_compact,
    history_format_compact,
    history_reset_executing,
    history_trim_undo_front,
    history_peek_undo,
    DrawCommand,
    ClearCommand,
    SnapshotCommand,
    CheckpointCommand,
    history_state,
} from '../src/modules/history.js';

/** 记录 execute/undo 调用的可观测命令 */
class ProbeCommand {
    constructor(type = 'probe', opts = {}) {
        this.type = type;
        this.timestamp = Date.now();
        this.calls = [];
        this.failUndo = opts.failUndo || false;
        this.redrawCalls = 0;
    }
    async execute(needRedraw = true) {
        this.calls.push({ fn: 'execute', needRedraw });
        if (needRedraw) this.redrawCalls++;
    }
    async undo() {
        if (this.failUndo) throw new Error('undo failed');
        this.calls.push({ fn: 'undo' });
    }
    can_compact() { return this.compactable !== false; }
}

beforeEach(() => {
    history_init_manager({ on_state_change: null });
});

describe('history_init_manager', () => {
    test('重置双栈、执行锁与回调', () => {
        history_state.undo_list = [new ProbeCommand()];
        history_state.redo_list = [new ProbeCommand()];
        history_state.is_executing = true;
        history_init_manager({ on_state_change: () => {} });
        assert.deepEqual(history_state.undo_list, []);
        assert.deepEqual(history_state.redo_list, []);
        assert.equal(history_state.is_executing, false);
        assert.equal(typeof history_state.on_state_change, 'function');
    });

    test('MAX_HISTORY_STEPS = 50（软上限，硬上限 ×2）', () => {
        assert.equal(MAX_HISTORY_STEPS, 50);
    });
});

describe('history_execute_command — 基础', () => {
    test('执行并入栈、清空 redo、触发状态变化', async () => {
        let changed = 0;
        history_init_manager({ on_state_change: () => changed++ });
        const cmd = new ProbeCommand();
        await history_execute_command(cmd);
        assert.deepEqual(cmd.calls, [{ fn: 'execute', needRedraw: true }]);
        assert.equal(history_state.undo_list.length, 1);
        assert.equal(history_state.undo_list[0], cmd);
        assert.equal(history_state.redo_list.length, 0);
        assert.equal(changed, 1, '每次执行触发一次状态变化');
    });

    test('needRedraw=false 透传给 execute', async () => {
        const cmd = new ProbeCommand();
        await history_execute_command(cmd, false);
        assert.deepEqual(cmd.calls, [{ fn: 'execute', needRedraw: false }]);
        assert.equal(cmd.redrawCalls, 0);
    });

    test('新动作清空 redo 栈', async () => {
        const first = new ProbeCommand();
        await history_execute_command(first);
        await history_handle_undo();
        assert.equal(history_state.redo_list.length, 1);
        const second = new ProbeCommand();
        await history_execute_command(second);
        assert.equal(history_state.redo_list.length, 0, '新动作必须清空 redo');
    });

    test('初始状态不可撤销/重做', () => {
        assert.equal(history_validate_undo(), false);
        assert.equal(history_validate_redo(), false);
        assert.equal(history_peek_undo(), undefined);
    });
});

describe('history_execute_command — 硬上限与裁剪', () => {
    test('超过 100（50×2）时强制裁剪到 50', async () => {
        const originalWarn = console.warn;
        console.warn = () => {};
        try {
            for (let i = 0; i < 101; i++) {
                await history_execute_command(new ProbeCommand());
            }
        } finally {
            console.warn = originalWarn;
        }
        assert.equal(history_state.undo_list.length, 50);
        // 裁剪丢弃最旧的
        assert.equal(history_validate_compact(), false, '裁剪到 50 后不再需要压缩');
    });

    test('恰好 100 条不触发裁剪', async () => {
        const originalWarn = console.warn;
        let warned = false;
        console.warn = (...a) => { if (String(a[0]).includes('undoStack')) warned = true; };
        try {
            for (let i = 0; i < 100; i++) await history_execute_command(new ProbeCommand());
        } finally {
            console.warn = originalWarn;
        }
        assert.equal(history_state.undo_list.length, 100);
        assert.equal(warned, false);
    });
});

describe('history_handle_undo', () => {
    test('弹出栈顶 → 压入 redo → 调用 undo', async () => {
        const cmd = new ProbeCommand();
        await history_execute_command(cmd);
        const undone = await history_handle_undo();
        assert.equal(undone, cmd);
        assert.equal(history_state.undo_list.length, 0);
        assert.equal(history_state.redo_list.length, 1);
        assert.deepEqual(cmd.calls, [{ fn: 'execute', needRedraw: true }, { fn: 'undo' }]);
        assert.equal(history_validate_undo(), false);
        assert.equal(history_validate_redo(), true);
    });

    test('多次撤销按 LIFO 顺序', async () => {
        const a = new ProbeCommand();
        const b = new ProbeCommand();
        await history_execute_command(a);
        await history_execute_command(b);
        assert.equal(await history_handle_undo(), b);
        assert.equal(await history_handle_undo(), a);
        assert.equal(history_state.redo_list.length, 2);
        assert.equal(history_validate_undo(), false);
    });

    test('空栈撤销返回 null 且不动状态', async () => {
        assert.equal(await history_handle_undo(), null);
        assert.equal(history_state.is_executing, false);
    });

    test('undo 抛错时命令留在 redo 栈，finally 释放执行锁', async () => {
        const originalWarn = console.warn;
        console.warn = () => {};
        const cmd = new ProbeCommand('probe', { failUndo: true });
        await history_execute_command(cmd);
        await assert.rejects(() => history_handle_undo(), /undo failed/);
        assert.equal(history_state.reddo_len ?? history_state.redo_list.length, 1, '失败的 undo 命令仍在 redo 栈');
        assert.equal(history_state.is_executing, false, '执行锁必须被释放');
        console.warn = originalWarn;
    });
});

describe('执行锁与重入队列', () => {
    test('执行期间的新命令排队，之后逐个 drain', async () => {
        const slow = new ProbeCommand();
        let release;
        slow.execute = () => new Promise((r) => { release = r; });
        const p = history_execute_command(slow);
        const queued = new ProbeCommand();
        await history_execute_command(queued); // 应排队并立即返回
        assert.deepEqual(queued.calls, [], '排队期间不得执行');
        release();
        await p;
        assert.deepEqual(queued.calls, [{ fn: 'execute', needRedraw: true }]);
        assert.equal(history_state.undo_list.length, 2);
    });

    test('history_reset_executing 可解除卡死的锁', async () => {
        const cmd = new ProbeCommand();
        let release;
        cmd.execute = () => new Promise((r) => { release = r; });
        const p = history_execute_command(cmd);
        history_reset_executing();
        assert.equal(history_state.is_executing, false);
        release();
        await p;
    });
});

describe('history_delete_all / 查询 API', () => {
    test('清空双栈并触发状态变化', async () => {
        let lastState = null;
        history_init_manager({ on_state_change: (s) => { lastState = s; } });
        await history_execute_command(new ProbeCommand());
        await history_handle_undo();
        history_delete_all();
        assert.equal(history_state.undo_list.length, 0);
        assert.equal(history_state.redo_list.length, 0);
        assert.equal(lastState.can_undo, false);
        assert.equal(lastState.can_redo, false);
    });

    test('history_fetch_undo_stack 返回活引用', async () => {
        await history_execute_command(new ProbeCommand());
        const stack = history_fetch_undo_stack();
        assert.equal(stack, history_state.undo_list);
        assert.equal(stack.length, 1);
    });

    test('history_handle_state_change 回调参数结构', async () => {
        let payload = null;
        history_init_manager({ on_state_change: (s) => { payload = s; } });
        await history_execute_command(new ProbeCommand());
        await history_handle_undo();
        assert.deepEqual(Object.keys(payload).sort(), ['can_redo', 'can_undo', 'redoCount', 'undoCount']);
        assert.equal(payload.undoCount, 0);
        assert.equal(payload.redoCount, 1);
    });

    test('未设置回调时状态变化安全无操作', async () => {
        history_init_manager();
        assert.doesNotThrow(async () => {
            await history_execute_command(new ProbeCommand());
            await history_handle_undo();
            history_delete_all();
        });
    });
});

describe('压缩（compaction）', () => {
    test('50 条以内不需压缩', async () => {
        for (let i = 0; i < 50; i++) await history_execute_command(new ProbeCommand());
        assert.equal(history_validate_compact(), false);
        assert.deepEqual(history_fetch_commands_to_compact(), []);
    });

    test('超过 50 条时返回最旧的 N 条', async () => {
        const commands = [];
        for (let i = 0; i < 55; i++) {
            const c = new ProbeCommand();
            commands.push(c);
            await history_execute_command(c);
        }
        assert.equal(history_validate_compact(), true);
        const toCompact = history_fetch_commands_to_compact();
        assert.equal(toCompact.length, 5);
        assert.equal(toCompact[0], commands[0], '应取最旧的 5 条');
        assert.equal(toCompact.at(-1), commands[4]);
    });

    test('history_format_compact 用快照替换前 N 条', async () => {
        const commands = [];
        for (let i = 0; i < 55; i++) {
            const c = new ProbeCommand();
            commands.push(c);
            await history_execute_command(c);
        }
        const snapshot = new SnapshotCommand({
            beforeImageURL: null, afterImageURL: 'data:image/png;base64,xxx',
            beforeStrokes: [], afterStrokes: [],
            strokeHistoryRef: [], baseImageURLRef: { value: null }, baseImageObjRef: { value: null },
            redrawFn: null, loadBaseImageFn: null,
        });
        const ok = history_format_compact(snapshot, 5);
        assert.equal(ok, true);
        assert.equal(history_state.undo_list.length, 51, '55 - 5 + 1');
        assert.equal(history_state.undo_list[0], snapshot);
        assert.equal(history_state.undo_list[1], commands[5]);
    });

    test('compactCount <= 0 时返回 false 不动栈', async () => {
        await history_execute_command(new ProbeCommand());
        const snapshot = new SnapshotCommand({ strokeHistoryRef: [], baseImageURLRef: { value: null }, baseImageObjRef: { value: null } });
        assert.equal(history_format_compact(snapshot, 0), false);
        assert.equal(history_state.undo_list.length, 1);
    });

    test('compactCount 缺省时按超出 50 的条数计算', async () => {
        for (let i = 0; i < 52; i++) await history_execute_command(new ProbeCommand());
        const snapshot = new SnapshotCommand({ strokeHistoryRef: [], baseImageURLRef: { value: null }, baseImageObjRef: { value: null } });
        assert.equal(history_format_compact(snapshot), true);
        assert.equal(history_state.undo_list.length, 51);
    });

    test('history_trim_undo_front 从头部裁剪到上限', async () => {
        const commands = [];
        for (let i = 0; i < 10; i++) {
            const c = new ProbeCommand();
            commands.push(c);
            await history_execute_command(c);
        }
        history_trim_undo_front(3);
        assert.equal(history_state.undo_list.length, 3);
        assert.equal(history_state.undo_list[0], commands[7], '保留最新 3 条');
    });
});

describe('DrawCommand', () => {
    function makeDraw(stroke, strokeHistory = []) {
        let redraw = 0;
        const cmd = new DrawCommand({
            stroke, strokeHistoryRef: strokeHistory,
            redrawFn: async () => { redraw++; },
        });
        return { cmd, strokeHistory, getRedraw: () => redraw };
    }

    test('execute 追加笔画；重复 execute 不重复入列', async () => {
        const { cmd, strokeHistory, getRedraw } = makeDraw({ id: 's1' });
        await cmd.execute();
        await cmd.execute();
        assert.equal(strokeHistory.length, 1);
        assert.equal(getRedraw(), 2);
    });

    test('undo 移除笔画并重绘', async () => {
        const { cmd, strokeHistory, getRedraw } = makeDraw({ id: 's1' });
        await cmd.execute();
        await cmd.undo();
        assert.equal(strokeHistory.length, 0);
        assert.equal(getRedraw(), 2);
    });

    test('execute(needRedraw=false) 跳过重绘', async () => {
        const { cmd, getRedraw } = makeDraw({ id: 's1' });
        await cmd.execute(false);
        assert.equal(getRedraw(), 0);
    });

    test('undo 不存在的笔画安全无操作', async () => {
        const { cmd, strokeHistory } = makeDraw({ id: 's1' }, []);
        await cmd.undo();
        assert.equal(strokeHistory.length, 0);
    });

    test('can_compact 为 true（可参与压缩）', () => {
        const { cmd } = makeDraw({});
        assert.equal(cmd.can_compact(), true);
    });

    test('redo → execute', async () => {
        const { cmd, strokeHistory, getRedraw } = makeDraw({ id: 's1' });
        await cmd.execute();
        await cmd.undo();
        await cmd.redo();
        assert.equal(strokeHistory.length, 1);
        assert.equal(getRedraw(), 3);
    });

    test('通过 history_execute_command 集成：执行→撤销→（无 redo API）', async () => {
        const strokeHistory = [];
        const cmd = new DrawCommand({ stroke: { id: 'x' }, strokeHistoryRef: strokeHistory });
        await history_execute_command(cmd);
        assert.equal(strokeHistory.length, 1);
        await history_handle_undo();
        assert.equal(strokeHistory.length, 0);
        assert.equal(history_validate_redo(), true);
    });
});

describe('ClearCommand', () => {
    function makeClear(strokes, baseURL) {
        const strokeHistory = [...strokes];
        const baseImageURLRef = { value: baseURL };
        const baseImageObjRef = { value: null };
        const loaded = [];
        const cmd = new ClearCommand({
            savedStrokeHistory: [...strokes],
            savedBaseImageURL: baseURL,
            strokeHistoryRef: strokeHistory,
            baseImageURLRef,
            baseImageObjRef,
            redrawFn: async () => {},
            loadBaseImageFn: async (url) => { loaded.push(url); },
        });
        return { cmd, strokeHistory, baseImageURLRef, baseImageObjRef, loaded };
    }

    test('execute 清空笔画与底图引用', async () => {
        const { cmd, strokeHistory, baseImageURLRef, baseImageObjRef } = makeClear([{ a: 1 }, { b: 2 }], 'img://before');
        await cmd.execute();
        assert.equal(strokeHistory.length, 0);
        assert.equal(baseImageURLRef.value, null);
        assert.equal(baseImageObjRef.value, null);
    });

    test('undo 恢复全部笔画与底图', async () => {
        const { cmd, strokeHistory, baseImageURLRef, loaded } = makeClear([{ a: 1 }, { b: 2 }], 'img://before');
        await cmd.execute();
        await cmd.undo();
        assert.equal(strokeHistory.length, 2);
        assert.equal(baseImageURLRef.value, 'img://before');
        assert.deepEqual(loaded, ['img://before']);
    });

    test('无底图时 undo 走 redraw 路径（execute 也重绘）', async () => {
        let redraw = 0;
        const cmd = new ClearCommand({
            savedStrokeHistory: [{ a: 1 }],
            savedBaseImageURL: null,
            strokeHistoryRef: [],
            baseImageURLRef: { value: null },
            baseImageObjRef: { value: null },
            redrawFn: async () => { redraw++; },
            loadBaseImageFn: async () => {},
        });
        await cmd.execute();
        assert.equal(redraw, 1);
        await cmd.undo();
        assert.equal(redraw, 2, '无 savedBaseImageURL 时 undo 走 redrawFn');
    });

    test('can_compact 为 false（不可压缩）', () => {
        const { cmd } = makeClear([], null);
        assert.equal(cmd.can_compact(), false);
    });

    test('默认 savedStrokeHistory/savedBaseImageURL 缺省安全', () => {
        const cmd = new ClearCommand({
            strokeHistoryRef: [],
            baseImageURLRef: { value: null },
            baseImageObjRef: { value: null },
        });
        assert.deepEqual(cmd.savedStrokeHistory, []);
        assert.equal(cmd.savedBaseImageURL, null);
        assert.equal(cmd.can_compact(), false);
    });
});

describe('SnapshotCommand', () => {
    function makeSnapshot() {
        const strokeHistory = [{ keep: true }];
        const baseImageURLRef = { value: 'data:before' };
        const baseImageObjRef = { value: null };
        const loaded = [];
        const cmd = new SnapshotCommand({
            beforeImageURL: 'data:before',
            afterImageURL: 'data:after',
            beforeStrokes: [{ b1: 1 }],
            afterStrokes: [{ a1: 1 }, { a2: 2 }],
            strokeHistoryRef: strokeHistory,
            baseImageURLRef,
            baseImageObjRef,
            redrawFn: async () => {},
            loadBaseImageFn: async (url) => { loaded.push(url); },
        });
        return { cmd, strokeHistory, baseImageURLRef, loaded };
    }

    test('execute 恢复 after 状态', async () => {
        const { cmd, strokeHistory, baseImageURLRef, loaded } = makeSnapshot();
        await cmd.execute();
        assert.equal(strokeHistory.length, 2);
        assert.equal(strokeHistory[0].a1, 1);
        assert.equal(baseImageURLRef.value, 'data:after');
        assert.deepEqual(loaded, ['data:after']);
    });

    test('undo 恢复 before 状态', async () => {
        const { cmd, strokeHistory, baseImageURLRef, loaded } = makeSnapshot();
        await cmd.execute();
        await cmd.undo();
        assert.equal(strokeHistory.length, 1);
        assert.equal(strokeHistory[0].b1, 1);
        assert.equal(baseImageURLRef.value, 'data:before');
        assert.deepEqual(loaded, ['data:after', 'data:before']);
    });

    test('can_compact 为 false', () => {
        const { cmd } = makeSnapshot();
        assert.equal(cmd.can_compact(), false);
    });

    test('数组缺省为空数组', () => {
        const cmd = new SnapshotCommand({
            strokeHistoryRef: [],
            baseImageURLRef: { value: null },
            baseImageObjRef: { value: null },
        });
        assert.deepEqual(cmd.beforeStrokes, []);
        assert.deepEqual(cmd.afterStrokes, []);
    });
});

describe('CheckpointCommand（WGPU 轻量压缩）', () => {
    function makeCheckpoint(n = 3) {
        const strokeHistory = [];
        const cmds = [];
        let redraws = 0;
        for (let i = 0; i < n; i++) {
            const stroke = { i };
            strokeHistory.push(stroke);
            cmds.push(new DrawCommand({
                stroke,
                strokeHistoryRef: strokeHistory,
                redrawFn: async () => { redraws++; },
            }));
        }
        const cp = new CheckpointCommand({
            commands: cmds,
            strokeHistoryRef: strokeHistory,
            redrawFn: async () => { redraws++; },
        });
        return { cp, cmds, strokeHistory, get redraws() { return redraws; } };
    }

    test('can_compact 为 false（自身不可再压缩）', () => {
        assert.equal(makeCheckpoint().cp.can_compact(), false);
    });

    test('undo 批量移除合并的笔画，redo 按原序加回，各只重绘一次', async () => {
        const env = makeCheckpoint();
        await env.cp.undo();
        assert.deepEqual(env.strokeHistory, []);
        assert.equal(env.redraws, 1, '批量撤销只重绘一次');
        await env.cp.redo();
        assert.deepEqual(env.strokeHistory, env.cmds.map(c => c.stroke), '按原序恢复');
        assert.equal(env.redraws, 2, '批量重做只重绘一次');
    });

    test('通过 history_execute_command / history_handle_undo 与正常命令栈协同', async () => {
        history_init_manager();
        const env = makeCheckpoint(2);
        await history_execute_command(env.cp, false);
        assert.equal(history_validate_undo(), true);
        await history_handle_undo();
        assert.deepEqual(env.strokeHistory, []);
        assert.equal(history_validate_redo(), true, '撤销后进入 redo 栈');
    });
});