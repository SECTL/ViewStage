/**
 * 对照管理器测试 —— 模式进出生命周期 / 活动窗格路由 / 分隔线 / 拍照 / 退出确认
 */
import { test, describe } from 'node:test';
import assert from 'node:assert/strict';
import { create_compare_manager } from '../../src/modules/compare/index.js';
import { createCompareFixture, makeStroke } from './helpers.js';

function makeManager(extra = {}) {
    const fixture = createCompareFixture(extra);
    const manager = create_compare_manager(fixture.options);
    return { manager, fixture };
}

describe('进入 / 退出生命周期', () => {
    test('进入：两窗格 + 各一调度器，左窗格活动，视图可见', async () => {
        const { manager, fixture } = makeManager();
        const r = await manager.enter();
        assert.deepEqual(r, { entered: true, activePaneId: 'left' });
        assert.equal(manager.is_active, true);
        assert.equal(manager.pane_count, 2);
        assert.equal(manager.scheduler_count, 2, '每窗格一个调度器实例');
        assert.equal(fixture.scheduler.instances.length, 2);
        assert.equal(fixture.domElements.compareView.hidden, false);
        assert.equal(fixture.domElements.comparePaneLeft.classList.contains('compare-pane-active'), true);
        assert.equal(fixture.domElements.comparePaneRight.classList.contains('compare-pane-active'), false);
    });

    test('进入携带当前单图到左窗格', async () => {
        const { manager, fixture } = makeManager();
        await manager.enter();
        assert.equal(fixture.domElements.comparePaneLeftImage.src, 'blob:single');
    });

    test('进入可指定右窗格为活动窗格', async () => {
        const { manager } = makeManager();
        const r = await manager.enter({ activePaneId: 'right' });
        assert.equal(r.activePaneId, 'right');
        assert.equal(manager.active_pane_id, 'right');
    });

    test('重复进入幂等（不重复创建窗格/调度器）', async () => {
        const { manager, fixture } = makeManager();
        await manager.enter();
        await manager.enter({ activePaneId: 'right' });
        assert.equal(manager.pane_count, 2);
        assert.equal(fixture.scheduler.instances.length, 2);
        assert.equal(manager.active_pane_id, 'right', '仅刷新活动窗格');
    });

    test('toggle 进入后再 toggle 退出', async () => {
        const { manager } = makeManager();
        await manager.toggle();
        assert.equal(manager.is_active, true);
        const r = await manager.toggle();
        assert.equal(r.exited, true);
        assert.equal(manager.is_active, false);
    });

    test('退出：非活動窗格與活動窗格調度器全銷燬、視圖隱藏、單圖回調攜帶活動快照', async () => {
        const exits = [];
        const { manager, fixture } = makeManager({ onExit: (snap) => exits.push(snap) });
        await manager.enter();
        manager.route_stroke(makeStroke({ color: '#111111' }));
        await manager.set_active('right');
        manager.route_stroke(makeStroke({ color: '#222222' }));
        const r = await manager.exit();
        assert.equal(r.exited, true);
        assert.equal(manager.is_active, false);
        assert.equal(manager.scheduler_count, 0, '窗格全數銷燬');
        assert.equal(fixture.scheduler.calls.filter((c) => c[0] === 'destroy').length, 2);
        assert.equal(fixture.domElements.compareView.hidden, true);
        assert.equal(exits.length, 1);
        assert.equal(exits[0].paneId, 'right', '快照來自退出時的活動窗格');
        assert.equal(exits[0].strokes.length, 1);
        assert.equal(exits[0].strokes[0].color, '#222222');
    });

    test('退出後另一窗格狀態丟棄（不可再路由/撤銷）', async () => {
        const { manager } = makeManager();
        await manager.enter();
        manager.route_stroke(makeStroke());
        await manager.exit();
        assert.equal(manager.route_stroke(makeStroke()), null);
        assert.equal(manager.handle_undo(), false);
        assert.equal(manager.handle_redo(), false);
        assert.equal(await manager.handle_photo(), false);
    });

    test('退出幂等：第二次为无操作，onExit 只调一次', async () => {
        let count = 0;
        const { manager } = makeManager({ onExit: () => { count += 1; } });
        await manager.enter();
        await manager.exit();
        const r = await manager.exit();
        assert.deepEqual(r, { exited: false, cancelled: false });
        assert.equal(count, 1);
    });

    test('销毁幂等（含未进入路径）', async () => {
        const { manager } = makeManager();
        await manager.destroy();
        await manager.destroy();
        await manager.enter();
        manager.route_stroke(makeStroke());
        await manager.destroy();
        assert.equal(manager.is_active, false);
        assert.equal(manager.destroyed, true);
        assert.equal(manager.scheduler_count, 0);
    });
});

describe('活动窗格路由', () => {
    test('一笔只进活动窗格；切换后进另一窗格', async () => {
        const { manager } = makeManager();
        await manager.enter();
        manager.route_stroke(makeStroke({ color: '#111111' }));
        assert.equal(manager.panes.left.stroke_count, 1);
        assert.equal(manager.panes.right.stroke_count, 0);
        manager.set_active('right');
        manager.route_stroke(makeStroke({ color: '#222222' }));
        assert.equal(manager.panes.left.stroke_count, 1);
        assert.equal(manager.panes.right.stroke_count, 1);
    });

    test('撤銷/重做路由到活动窗格且互不越界', async () => {
        const { manager } = makeManager();
        await manager.enter();
        manager.route_stroke(makeStroke());
        manager.set_active('right');
        manager.route_stroke(makeStroke());
        assert.equal(manager.handle_undo(), true, '撤销活动（右）窗格');
        assert.equal(manager.panes.right.stroke_count, 0);
        assert.equal(manager.panes.left.stroke_count, 1, '左窗格不受影响');
        assert.equal(manager.handle_redo(), true);
        assert.equal(manager.panes.right.stroke_count, 1);
    });

    test('活动切换触发 onActiveChange 并刷新高亮', async () => {
        const seen = [];
        const { manager, fixture } = makeManager({ onActiveChange: (id) => seen.push(id) });
        await manager.enter();               // none → left 记为一次变化
        manager.set_active('right');         // left → right
        manager.set_active('right');         // 重复设置不再触发
        assert.deepEqual(seen, ['left', 'right']);
        assert.equal(fixture.domElements.comparePaneRight.classList.contains('compare-pane-active'), true);
        assert.equal(fixture.domElements.comparePaneLeft.classList.contains('compare-pane-active'), false);
    });

    test('落笔（inputDown）即切换活动窗格', async () => {
        const { manager, fixture } = makeManager();
        await manager.enter();
        manager.set_active('left');
        // 右窗格输入源由管理器挂载；驱动其完整一笔
        const rightInput = fixture.inputs.instances.find((i) => i.element === fixture.domElements.comparePaneRightWrapper);
        rightInput.emit('inputDown', { id: 1, position: { x: 10, y: 10 } });
        assert.equal(manager.active_pane_id, 'right', '右窗格落笔 → 成为活动窗格');
        rightInput.emit('inputMove', { id: 1, position: { x: 40, y: 40 } });
        rightInput.emit('inputUp', { id: 1, position: { x: 60, y: 60 } });
        // 该笔落入右窗格历史，左窗格为零
        assert.equal(manager.panes.right.stroke_count, 1);
        assert.equal(manager.panes.left.stroke_count, 0);
    });

    test('每窗格各自挂载输入源（两实例）', async () => {
        const { manager, fixture } = makeManager();
        await manager.enter();
        assert.equal(fixture.inputs.instances.length, 2);
        const elements = fixture.inputs.instances.map((i) => i.element);
        assert.ok(elements.includes(fixture.domElements.comparePaneLeftWrapper));
        assert.ok(elements.includes(fixture.domElements.comparePaneRightWrapper));
    });
});

describe('拍照路由到活动窗格', () => {
    test('合成活动窗格 + 下载 + 标记已保存', async () => {
        const downloads = [];
        const { manager, fixture } = makeManager({ downloadPhoto: (url, name) => downloads.push({ url, name }) });
        await manager.enter();
        manager.route_stroke(makeStroke());
        assert.equal(manager.panes.left.needs_save, true);
        const handled = await manager.handle_photo();
        assert.equal(handled, true);
        assert.equal(downloads.length, 1);
        assert.ok(downloads[0].name.startsWith('compare_left_'));
        assert.equal(downloads[0].url, 'data:image/png;base64,PHOTO');
        assert.equal(manager.panes.left.needs_save, false, '拍照后标记已保存');
        assert.equal(fixture.offscreen.created.length, 1, '只合成活动窗格');
    });

    test('非活动窗格笔迹不进本次合成', async () => {
        const { manager, fixture } = makeManager();
        await manager.enter();
        manager.route_stroke(makeStroke());          // 左（活动）
        manager.set_active('right');
        manager.route_stroke(makeStroke({ color: '#222222' })); // 右（活动）
        await manager.handle_photo();
        const drawn = fixture.offscreen.created[0].entry.ctx._draws.length;
        assert.ok(drawn >= 1);
        // 活动窗格（右）笔迹数 1；左窗格历史未被动
        assert.equal(manager.panes.right.stroke_count, 1);
        assert.equal(manager.panes.left.stroke_count, 1);
    });
});

describe('分隔线比例', () => {
    test('set_split_ratio 夹紧 15%~85%', async () => {
        const { manager } = makeManager();
        await manager.enter();
        manager.set_split_ratio(0.05);
        assert.equal(manager.split_ratio, 0.15);
        manager.set_split_ratio(0.95);
        assert.equal(manager.split_ratio, 0.85);
        manager.set_split_ratio(0.3);
        assert.equal(manager.split_ratio, 0.3);
    });

    test('reset_split_ratio 复位 50/50', async () => {
        const { manager } = makeManager();
        await manager.enter();
        manager.set_split_ratio(0.8);
        manager.reset_split_ratio();
        assert.equal(manager.split_ratio, 0.5);
    });

    test('進入時建立 split controller 並應用 flex 比例', async () => {
        const { manager, fixture } = makeManager();
        await manager.enter();
        assert.ok(manager.splitter, '分隔線控制器已掛載');
        assert.equal(fixture.domElements.comparePaneLeft.style.flexBasis, '50.0000%');
        assert.equal(fixture.domElements.comparePaneRight.style.flexBasis, '50.0000%');
        manager.set_split_ratio(0.25);
        assert.equal(fixture.domElements.comparePaneLeft.style.flexBasis, '25.0000%');
        assert.equal(fixture.domElements.comparePaneRight.style.flexBasis, '75.0000%');
    });
});

describe('退出确认与窗格打开', () => {
    test('非活动窗格有未保存笔迹 → 需要确认', async () => {
        const { manager } = makeManager();
        await manager.enter();
        manager.route_stroke(makeStroke());
        manager.set_active('right');
        assert.equal(manager.needs_exit_confirmation, true);
        manager.panes.left.mark_saved();
        assert.equal(manager.needs_exit_confirmation, false);
    });

    test('用户取消确认 → 退出被中止（模式保持）', async () => {
        let asked = 0;
        const { manager } = makeManager({ confirmExit: async () => { asked += 1; return false; } });
        await manager.enter();
        manager.route_stroke(makeStroke());
        manager.set_active('right');
        const r = await manager.exit();
        assert.equal(r.cancelled, true);
        assert.equal(r.exited, false);
        assert.equal(asked, 1, '确认提示只弹一次');
        assert.equal(manager.is_active, true, '模式保持，可继续对照');
        assert.equal(manager.scheduler_count, 2, '窗格未銷燬');
    });

    test('活动窗格自身未保存不弹确认（只有它会随单图保留）', async () => {
        let asked = 0;
        const { manager } = makeManager({ confirmExit: async () => { asked += 1; return true; } });
        await manager.enter();
        manager.route_stroke(makeStroke());
        assert.equal(manager.needs_exit_confirmation, false, '左=活动窗格，无需确认');
        await manager.exit();
        assert.equal(asked, 0);
    });

    test('經文件選擇器打開右側窗格並切為活動', async () => {
        const picked = [];
        const { manager, fixture } = makeManager({ openImage: async (id) => { picked.push(id); return 'blob:picked'; } });
        await manager.enter();
        const ok = await manager.load_pane_image('right', null);
        assert.equal(ok, true);
        assert.deepEqual(picked, ['right']);
        assert.equal(fixture.domElements.comparePaneRightImage.src, 'blob:picked');
        assert.equal(manager.active_pane_id, 'right');
    });

    test('左側窗格也可重新打開（leftSrc 直載）', async () => {
        const { manager, fixture } = makeManager();
        await manager.enter();
        await manager.load_pane_image('left', 'blob:other');
        assert.equal(fixture.domElements.comparePaneLeftImage.src, 'blob:other');
    });

    test('取消選擇（openImage 解析 null）不改變窗格', async () => {
        const { manager, fixture } = makeManager({ openImage: async () => null });
        await manager.enter();
        const ok = await manager.load_pane_image('right', null);
        assert.equal(ok, false);
        assert.equal(fixture.domElements.comparePaneRightImage.src, '');
        assert.equal(manager.active_pane_id, 'left');
    });
});