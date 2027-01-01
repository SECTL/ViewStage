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
    test('进入：两窗格就绪，空窗格不提前创建调度器', async () => {
        const { manager, fixture } = makeManager();
        const r = await manager.enter();
        assert.deepEqual(r, { entered: true, activePaneId: 'left' });
        assert.equal(manager.is_active, true);
        assert.equal(manager.pane_count, 2);
        assert.equal(manager.scheduler_count, 2, '两窗格句柄均已就绪');
        assert.equal(fixture.scheduler.instances.length, 1, '左侧已有图片，右侧按需创建调度器');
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
        assert.equal(fixture.scheduler.instances.length, 2, '切换到右侧后按需创建右侧调度器');
        assert.equal(manager.active_pane_id, 'right', '仅刷新活动窗格');
    });

    test('进入时只预热活动窗格：非活动窗格的预览 stage 按需创建', async () => {
        const { manager, fixture } = makeManager();
        await manager.enter();
        await new Promise((r) => setTimeout(r, 0));   // 排空 fire-and-forget 微任务链
        assert.equal(fixture.scheduler.instances.length, 1, '左窗格需渲染当前图片，空右窗格不提前建调度器');
        assert.equal(fixture.scheduler.instances[0].initialized, true);
        assert.equal(fixture.scheduler.instances[0].prewarmCalls, 1);
        assert.equal(fixture.preview.instances.length, 1, '仅活动窗格创建预览 stage');
        assert.equal(fixture.preview.instances[0].prewarmCalls, 1);
        const inactiveStage = await manager.panes.right.get_preview_stage();
        assert.ok(inactiveStage, '非活动窗格首次需要时仍可创建预览 stage');
        assert.equal(fixture.preview.instances.length, 2);
        assert.equal(fixture.preview.instances[1].prewarmCalls || 0, 0);
    });

    test('指定右窗格为活动窗格时预热右侧预览 stage', async () => {
        const { manager, fixture } = makeManager();
        await manager.enter({ activePaneId: 'right' });
        await new Promise((r) => setTimeout(r, 0));
        assert.equal(manager.active_pane_id, 'right');
        assert.equal(fixture.preview.instances.length, 1);
        assert.equal(fixture.preview.instances[0].prewarmCalls, 1);
    });

    test('切换活动窗格后立即按需预热新活动窗格', async () => {
        const { manager, fixture } = makeManager();
        await manager.enter();
        await new Promise((r) => setTimeout(r, 0));
        assert.equal(fixture.scheduler.instances.length, 1);
        assert.equal(fixture.preview.instances.length, 1);

        manager.set_active('right');
        await new Promise((r) => setTimeout(r, 0));
        assert.equal(fixture.scheduler.instances.length, 2);
        assert.equal(fixture.scheduler.instances[1].initialized, true);
        assert.equal(fixture.scheduler.instances[1].prewarmCalls, 1);
        assert.equal(fixture.preview.instances.length, 2);
        assert.equal(fixture.preview.instances[1].prewarmCalls, 1);

        manager.set_active('left');
        await new Promise((r) => setTimeout(r, 0));
        assert.equal(fixture.scheduler.instances.length, 2, '切回已预热窗格不重复创建');
        assert.equal(fixture.preview.instances.length, 2);
    });

    test('预热失败静默：调度器/预览 stage 预热抛错不影响进入结果', async () => {
        const { manager } = makeManager({
            schedulerFactory: () => ({
                init: async () => { throw new Error('init boom'); },
                prewarm: async () => { throw new Error('prewarm boom'); },
                destroy: () => {},
            }),
            previewStageFactory: () => ({
                prewarm: async () => { throw new Error('stage boom'); },
                destroy: () => {},
            }),
        });
        const r = await manager.enter();
        assert.equal(r.entered, true);
        await new Promise((r2) => setTimeout(r2, 0));   // 排空预热链（全部吞错）
        assert.equal(manager.is_active, true, '预热失败不得影响已进入状态');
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
        assert.equal(
            fixture.scheduler.calls.filter((c) => c[0] === 'destroy').length,
            fixture.scheduler.instances.length,
            '只销毁实际创建的调度器',
        );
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

    test('清空路由到活动窗格（对照吸收全局清空入口，不触碰单图历史）', async () => {
        const { manager } = makeManager();
        await manager.enter();
        manager.route_stroke(makeStroke({ color: '#111111' }));   // 左（活动）
        await manager.set_active('right');
        manager.route_stroke(makeStroke({ color: '#222222' }));   // 右（活动）
        assert.equal(manager.handle_clear(), true);
        assert.equal(manager.panes.right.stroke_count, 0, '活动（右）窗格被清空');
        assert.equal(manager.panes.left.stroke_count, 1, '非活动窗格不受影响');
        await manager.set_active('left');
        manager.handle_clear();
        assert.equal(manager.panes.left.stroke_count, 0);
    });

    test('未进入对照时 handle_clear 返回 false（无副作用）', async () => {
        const { manager } = makeManager();
        assert.equal(manager.handle_clear(), false);
    });

    test('onHistoryChange 通知贯穿：enter/活动切换/加笔/撤销/重做/清空', async () => {
        let changes = 0;
        const { manager } = makeManager({ onHistoryChange: () => { changes += 1; } });
        await manager.enter();                       // load_image 清空 + set_active → ≥1
        assert.ok(changes >= 1, 'enter 即通知（按钮跟随活动窗格）');
        const base = changes;
        manager.route_stroke(makeStroke());          // pane.add_stroke → +1
        assert.equal(changes, base + 1);
        manager.handle_undo();
        assert.equal(changes, base + 2);
        manager.handle_redo();
        assert.equal(changes, base + 3);
        await manager.set_active('right');           // 活动切换 → +1
        assert.equal(changes, base + 4);
        manager.handle_clear();                      // 活动窗格清空 → +1
        assert.equal(changes, base + 5);
        // 未变更的操作不重复通知（空栈撤销）
        manager.handle_undo();
        assert.equal(changes, base + 5);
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
        // 右窗格输入源由管理器挂载（绑定窗格根元素）；驱动其完整一笔
        const rightInput = fixture.inputs.instances.find((i) => i.element === fixture.domElements.comparePaneRight);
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
        assert.ok(elements.includes(fixture.domElements.comparePaneLeft), '绑定窗格根元素（非仅 wrapper）');
        assert.ok(elements.includes(fixture.domElements.comparePaneRight));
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

    test('P0-1 布局不溢出：两窗格可收缩吸收 12px 分隔线，真实 flex 宽度等于总宽-12 按比例分配', async () => {
        const { manager, fixture } = makeManager();
        await manager.enter();
        const leftStyle = fixture.domElements.comparePaneLeft.style;
        const rightStyle = fixture.domElements.comparePaneRight.style;
        assert.notEqual(leftStyle.flexShrink, '0', '左窗格不得禁止收缩（否则总宽 100% + 12px 溢出）');
        assert.notEqual(rightStyle.flexShrink, '0', '右窗格不得禁止收缩');
        assert.equal(leftStyle.flexShrink, '1');
        assert.equal(rightStyle.flexShrink, '1');
        assert.equal(leftStyle.flexGrow, '0');
        assert.equal(rightStyle.flexGrow, '0');
        // 按 CSS flex 规则模拟：容器 1600，分隔线 12，两 pane basis 合计 100% + shrink 1
        // → 溢出 12px 按 basis 比例分摊，窗格宽 = ratio * (1600 - 12)
        const container = 1600;
        const divider = 12;
        const basisPct = (s) => parseFloat(s) / 100;
        for (const ratio of [0.5, 0.25, 0.75, 0.15, 0.85]) {
            manager.set_split_ratio(ratio);
            const bL = basisPct(leftStyle.flexBasis) * container;
            const bR = basisPct(rightStyle.flexBasis) * container;
            const shrinkL = parseFloat(leftStyle.flexShrink) || 0;
            const shrinkR = parseFloat(rightStyle.flexShrink) || 0;
            const overflow = bL + bR + divider - container;
            const scaledL = shrinkL * bL;
            const scaledR = shrinkR * bR;
            const wL = bL - (scaledL / (scaledL + scaledR)) * overflow;
            const wR = bR - (scaledR / (scaledL + scaledR)) * overflow;
            assert.ok(Math.abs(wL + wR + divider - container) < 1e-9, `ratio=${ratio} 不溢出`);
            assert.ok(Math.abs(wL - (container - divider) * ratio) < 1e-6, `ratio=${ratio} 左宽比例正确`);
            assert.ok(Math.abs(wR - (container - divider) * (1 - ratio)) < 1e-6, `ratio=${ratio} 右宽比例正确`);
        }
    });

    test('同一比例重复应用无布局变化时跳过 sync_layout、不触发重绘', async () => {
        const { manager, fixture } = makeManager();
        await manager.enter();
        await new Promise((r) => setTimeout(r, 0));
        const left = manager.panes.left;
        const right = manager.panes.right;
        let leftSync = 0;
        let rightSync = 0;
        const origLeft = left.sync_layout;
        const origRight = right.sync_layout;
        left.sync_layout = () => { leftSync += 1; return origLeft(); };
        right.sync_layout = () => { rightSync += 1; return origRight(); };
        const rendersBefore = fixture.scheduler.instances.map((i) => i.renderCalls.length);
        // 同比例（pointermove 每帧重复调用）：无实际变化 → 跳过
        manager.set_split_ratio(0.5);
        manager.set_split_ratio(0.5);
        assert.equal(leftSync, 0, '比例未变不重复 sync_layout');
        assert.equal(rightSync, 0);
        // 比例变化：只同步布局补偿，不重绘笔迹
        manager.set_split_ratio(0.3);
        assert.equal(leftSync, 0, '左窗格原点不变，不重复同步 transform');
        assert.equal(rightSync, 1);
        await new Promise((r) => setTimeout(r, 0));
        assert.deepEqual(
            fixture.scheduler.instances.map((i) => i.renderCalls.length),
            rendersBefore,
            '仅裁剪边界变化不触发 schedule_render（内容/scale/dpr 未变）',
        );
    });
});

describe('分隔线拖动：内容屏幕位置不变，只裁剪窗格', () => {
    /** 解析 wrapper 本地 transform 字符串 */
    function parseTransform(str) {
        const m = /^translate3d\((-?[\d.]+)px, (-?[\d.]+)px, 0\) scale\((-?[\d.]+)\)$/.exec(str || '');
        if (!m) return null;
        return { x: Number(m[1]), y: Number(m[2]), scale: Number(m[3]) };
    }

    /** 模拟真实布局：root 1600 宽 + 12px 分隔线，按比例更新左右窗格矩形 */
    function simulateLayout(dom, ratio) {
        const total = 1600;
        const gap = 12;
        const usable = total - gap;
        const lw = usable * ratio;
        const rw = usable - lw;
        dom.comparePaneLeft._rect = { left: 0, top: 0, width: lw, height: 600 };
        dom.comparePaneRight._rect = { left: lw + gap, top: 0, width: rw, height: 600 };
    }

    /** wrapper 在 root 坐标系中的屏幕位置（scale 前的平移原点） */
    function wrapperScreenOrigin(dom, rootRect, paneEl, wrapperEl) {
        const t = parseTransform(wrapperEl.style.transform);
        const pr = paneEl.getBoundingClientRect();
        return {
            x: (rootRect.left) + ((pr.left - rootRect.left) + t.x),
            y: (rootRect.top) + ((pr.top - rootRect.top) + t.y),
            t,
        };
    }

    test('拖动分隔线：两窗格 view / 图片摆位不变，wrapper 补偿使屏幕位置恒定', async () => {
        const { manager, fixture } = makeManager();
        const dom = fixture.domElements;
        dom.compareView._rect = { left: 0, top: 0, width: 1600, height: 600 };
        simulateLayout(dom, 0.5);
        dom.comparePaneLeftWrapper._rect = { left: 0, top: 0, width: 794, height: 600 };
        dom.comparePaneRightWrapper._rect = { left: 806, top: 0, width: 794, height: 600 };
        // 两张图都带自然尺寸，load_image 时完成图片摆位
        dom.comparePaneLeftImage.naturalWidth = 1000;
        dom.comparePaneLeftImage.naturalHeight = 600;
        dom.comparePaneLeftImage.complete = true;
        dom.comparePaneRightImage.naturalWidth = 1000;
        dom.comparePaneRightImage.naturalHeight = 600;
        dom.comparePaneRightImage.complete = true;

        await manager.enter();
        await manager.load_pane_image('right', 'blob:right');
        // cover fit：窗格 794×600，画布 1000×600 → scale=max(0.794,1)=1，
        // 右窗格 root 坐标 canvasX = 806 + (794-1000)/2 = 703
        const leftView0 = Object.assign({}, manager.panes.left.view);
        const rightView0 = Object.assign({}, manager.panes.right.view);
        assert.ok(Math.abs(rightView0.scale - 1) < 1e-9, `右窗格 scale=${rightView0.scale}`);
        assert.ok(Math.abs(rightView0.canvasX - 703) < 1e-9, `右窗格 canvasX=${rightView0.canvasX}`);
        assert.ok(Math.abs(rightView0.canvasY - 0) < 1e-9, `右窗格 canvasY=${rightView0.canvasY}`);
        const leftImg0 = Object.assign({}, dom.comparePaneLeftImage.style);
        const rightImg0 = Object.assign({}, dom.comparePaneRightImage.style);
        const leftScreen0 = wrapperScreenOrigin(dom, dom.compareView._rect, dom.comparePaneLeft, dom.comparePaneLeftWrapper);
        const rightScreen0 = wrapperScreenOrigin(dom, dom.compareView._rect, dom.comparePaneRight, dom.comparePaneRightWrapper);
        // 屏幕位置应等于 root 坐标 canvasX/Y
        assert.ok(Math.abs(leftScreen0.x - leftView0.canvasX) < 1e-9);
        assert.ok(Math.abs(rightScreen0.x - rightView0.canvasX) < 1e-9);
        assert.deepEqual(leftScreen0.t.scale, leftView0.scale);

        for (const ratio of [0.25, 0.75, 0.15, 0.85]) {
            // 模拟浏览器布局：flexBasis 生效后窗格矩形变化（getBoundingClientRect 同步布局）
            simulateLayout(dom, ratio);
            manager.set_split_ratio(ratio);
            assert.equal(manager.split_ratio, ratio);
            // 两窗格 view 完全不变（不重新 fit / 不平移 / 不缩放）
            assert.deepEqual(manager.panes.left.view, leftView0, `ratio=${ratio} 左 view 不变`);
            assert.deepEqual(manager.panes.right.view, rightView0, `ratio=${ratio} 右 view 不变`);
            // 图片摆位不变
            assert.deepEqual(dom.comparePaneLeftImage.style, leftImg0, `ratio=${ratio} 左图摆位不变`);
            assert.deepEqual(dom.comparePaneRightImage.style, rightImg0, `ratio=${ratio} 右图摆位不变`);
            // 屏幕位置恒定（仅窗格裁剪边界变化）
            const ls = wrapperScreenOrigin(dom, dom.compareView._rect, dom.comparePaneLeft, dom.comparePaneLeftWrapper);
            const rs = wrapperScreenOrigin(dom, dom.compareView._rect, dom.comparePaneRight, dom.comparePaneRightWrapper);
            assert.ok(Math.abs(ls.x - leftScreen0.x) < 1e-9, `ratio=${ratio} 左屏幕 x 不变`);
            assert.ok(Math.abs(ls.y - leftScreen0.y) < 1e-9);
            assert.ok(Math.abs(ls.t.scale - leftScreen0.t.scale) < 1e-9);
            assert.ok(Math.abs(rs.x - rightScreen0.x) < 1e-9, `ratio=${ratio} 右屏幕 x 不变`);
            assert.ok(Math.abs(rs.y - rightScreen0.y) < 1e-9);
            assert.ok(Math.abs(rs.t.scale - rightScreen0.t.scale) < 1e-9);
        }
    });

    test('分隔线移动后右窗格落笔坐标仍正确（wrapper 补偿 rect 下）', async () => {
        const { manager, fixture } = makeManager();
        const dom = fixture.domElements;
        dom.compareView._rect = { left: 0, top: 0, width: 1600, height: 600 };
        simulateLayout(dom, 0.5);
        dom.comparePaneLeftWrapper._rect = { left: 0, top: 0, width: 794, height: 600 };
        dom.comparePaneRightWrapper._rect = { left: 806, top: 0, width: 794, height: 600 };
        await manager.enter();
        await manager.load_pane_image('right', 'blob:right');
        // 拖到 25%：右窗格左边界 409，view.canvasX 仍为 703，本地 translateX = 703 - 409 = 294
        simulateLayout(dom, 0.25);
        manager.set_split_ratio(0.25);
        const right = manager.panes.right;
        const rightPane = dom.comparePaneRight;
        const rightWrap = dom.comparePaneRightWrapper;
        const t = parseTransform(rightWrap.style.transform);
        assert.equal(t.x, right.view.canvasX - 409, '本地 translateX 补偿窗格偏移');
        // 真实浏览器 wrapper rect 已含 transform：left = pane.left + localX，
        // top = pane.top + localY，尺寸 = canvasW*scale × canvasH*scale
        const screenLeft = rightPane._rect.left + t.x;
        const screenTop = rightPane._rect.top + t.y;
        const sc = right.view.scale;
        rightWrap._rect = {
            left: screenLeft,
            top: screenTop,
            width: right.view.canvasW * sc,
            height: right.view.canvasH * sc,
        };
        const rightInput = fixture.inputs.instances.find((i) => i.element === rightPane);
        const targetX = 250;
        const targetY = 180;
        const clientX = screenLeft + targetX * sc;
        const clientY = screenTop + targetY * sc;
        rightInput.emit('inputDown', { id: 1, position: { x: clientX, y: clientY } });
        rightInput.emit('inputUp', { id: 1, position: { x: clientX, y: clientY } });
        assert.equal(right.stroke_count, 1);
        const p = right.history.strokes[0].points[0];
        assert.ok(Math.abs(p.fromX - targetX) < 1e-9, `落笔画布 x=${p.fromX}`);
        assert.ok(Math.abs(p.fromY - targetY) < 1e-9, `落笔画布 y=${p.fromY}`);
        assert.equal(manager.panes.left.stroke_count, 0, '左窗格零笔迹');
    });

    test('拖动分隔线不改动单图全局 state', async () => {
        const state = { baseImageURL: 'blob:single', scale: 1.5, canvasX: 12, canvasY: -8 };
        const { manager, fixture } = makeManager({ getState: () => state });
        fixture.domElements.compareView._rect = { left: 0, top: 0, width: 1600, height: 600 };
        simulateLayout(fixture.domElements, 0.5);
        await manager.enter();
        manager.set_split_ratio(0.3);
        simulateLayout(fixture.domElements, 0.7);
        manager.set_split_ratio(0.7);
        assert.equal(state.scale, 1.5);
        assert.equal(state.canvasX, 12);
        assert.equal(state.canvasY, -8);
    });
});

describe('窗口尺寸变化（resize 保持 cover 覆盖，退出移除监听）', () => {
    function makeResizeTarget() {
        const listeners = new Map();
        const added = [];
        const removed = [];
        return {
            added,
            removed,
            addEventListener(type, fn) {
                added.push(type);
                if (!listeners.has(type)) listeners.set(type, new Set());
                listeners.get(type).add(fn);
            },
            removeEventListener(type, fn) {
                removed.push(type);
                listeners.get(type)?.delete(fn);
            },
            emit(type, ev = {}) {
                for (const fn of [...(listeners.get(type) || [])]) fn(ev);
            },
            listenerCount(type) { return (listeners.get(type) || new Set()).size; },
        };
    }

    test('resize 防抖收尾时尺寸未变则跳过第二次窗格重排', async () => {
        const resizeTarget = makeResizeTarget();
        const fixture = createCompareFixture();
        fixture.doc.defaultView = resizeTarget;
        const manager = create_compare_manager(fixture.options);
        await manager.enter();
        const calls = { left: 0, right: 0 };
        const finishes = { left: 0, right: 0 };
        for (const id of ['left', 'right']) {
            const pane = manager.panes[id];
            const original = pane.handle_resize;
            const originalFinish = pane.finish_resize;
            pane.handle_resize = () => {
                calls[id] += 1;
                return original({ deferRender: true });
            };
            pane.finish_resize = () => { finishes[id] += 1; return originalFinish(); };
        }
        resizeTarget.emit('resize');
        await new Promise((resolve) => setTimeout(resolve, 250));
        assert.deepEqual(calls, { left: 1, right: 1 }, '即时处理后延迟收尾不重复重排');
        assert.deepEqual(finishes, { left: 1, right: 1 }, '防抖收尾执行窗格 surface 更新与重绘');
        await manager.exit();
    });

    test('enter 挂 window resize，窗格变大后 cover 提升、两窗格独立；exit 移除监听', async () => {
        const resizeTarget = makeResizeTarget();
        const cfg = {
            canvasW: 3200, canvasH: 1800, screenW: 1600, screenH: 900,
            dprLimit: 2, baseDpr: 1,
            penColor: '#ff0000', penWidth: 5, eraserSize: 15,
            minScale: 0.5, maxScale: 3, annotationBackend: 'canvas2d',
        };
        const fixture = createCompareFixture({
            getConfig: () => cfg,
            getDrawMode: () => 'move',
        });
        fixture.doc.defaultView = resizeTarget;
        const dom = fixture.domElements;
        dom.compareView._rect = { left: 0, top: 0, width: 1600, height: 900 };
        dom.comparePaneLeft._rect = { left: 0, top: 0, width: 800, height: 900 };
        dom.comparePaneRight._rect = { left: 800, top: 0, width: 800, height: 900 };
        const manager = create_compare_manager(fixture.options);
        await manager.enter();
        await manager.load_pane_image('right', 'blob:right');
        const left = manager.panes.left;
        const right = manager.panes.right;
        assert.equal(resizeTarget.listenerCount('resize'), 1, 'enter 挂载 resize 监听');
        // 初始 cover = max(800/3200, 900/1800)=0.5
        assert.ok(Math.abs(left.view.scale - 0.5) < 1e-9);
        assert.ok(Math.abs(right.view.scale - 0.5) < 1e-9);
        assert.ok(Math.abs(right.view.canvasX - 400) < 1e-9, '右窗格 canvasX=800+(800-1600)/2=400');

        // 模拟窗口变大：两窗格都变为 1600×900（保持 root 宽 3200）
        dom.compareView._rect = { left: 0, top: 0, width: 3200, height: 900 };
        dom.comparePaneLeft._rect = { left: 0, top: 0, width: 1600, height: 900 };
        dom.comparePaneRight._rect = { left: 1600, top: 0, width: 1600, height: 900 };
        resizeTarget.emit('resize');
        // 新 cover = max(1600/3200, 900/1800)=0.5；scale 已等于 cover，只需重新居中/夹紧
        assert.ok(Math.abs(left.view.scale - 0.5) < 1e-9);
        assert.ok(Math.abs(left.view.canvasX - 0) < 1e-9, '左窗格重新居中 canvasX=0');
        assert.ok(Math.abs(right.view.canvasX - 1600) < 1e-9, '右窗格重新居中 canvasX=1600');

        // 窗格进一步变高变宽 → 新 cover 超过旧 scale，必须提升并保持覆盖
        dom.comparePaneLeft._rect = { left: 0, top: 0, width: 2400, height: 1350 };
        dom.comparePaneRight._rect = { left: 2400, top: 0, width: 800, height: 900 };
        resizeTarget.emit('resize');
        const leftCover = Math.max(2400 / 3200, 1350 / 1800);
        assert.ok(Math.abs(left.view.scale - leftCover) < 1e-9, '左窗格 scale 提升到新 cover');
        const leftSw = left.view.canvasW * left.view.scale;
        const leftSh = left.view.canvasH * left.view.scale;
        assert.ok(left.view.canvasX <= 0 + 1e-9 && left.view.canvasX + leftSw >= 2400 - 1e-9, '左画布横向覆盖窗格');
        assert.ok(left.view.canvasY <= 0 + 1e-9 && left.view.canvasY + leftSh >= 1350 - 1e-9, '左画布纵向覆盖窗格');
        // 右窗格独立：只按自己的新视口计算，未受左窗格 scale 提升影响
        assert.ok(Math.abs(right.view.scale - 0.5) < 1e-9, '右窗格独立保持自身 cover scale');
        const rightSw = right.view.canvasW * right.view.scale;
        const rightSh = right.view.canvasH * right.view.scale;
        assert.ok(right.view.canvasX <= 2400 + 1e-9 && right.view.canvasX + rightSw >= 3200 - 1e-9,
            '右画布仍横向覆盖自身窗格');
        assert.ok(right.view.canvasY <= 0 + 1e-9 && right.view.canvasY + rightSh >= 900 - 1e-9,
            '右画布仍纵向覆盖自身窗格');

        await manager.exit();
        assert.equal(resizeTarget.listenerCount('resize'), 0, 'exit 移除 resize 监听');
        assert.deepEqual(resizeTarget.removed, ['resize']);
    });

    test('resize 后配置画布尺寸变化：同步 wrapper 尺寸与图片摆位，画布仍覆盖', async () => {
        const resizeTarget = makeResizeTarget();
        const cfg = {
            canvasW: 3200, canvasH: 1800, screenW: 1600, screenH: 900,
            dprLimit: 2, baseDpr: 1,
            penColor: '#ff0000', penWidth: 5, eraserSize: 15,
            minScale: 0.5, maxScale: 3, annotationBackend: 'canvas2d',
        };
        const fixture = createCompareFixture({ getConfig: () => cfg });
        fixture.doc.defaultView = resizeTarget;
        const dom = fixture.domElements;
        dom.compareView._rect = { left: 0, top: 0, width: 1600, height: 900 };
        dom.comparePaneLeft._rect = { left: 0, top: 0, width: 800, height: 900 };
        dom.comparePaneLeftImage.naturalWidth = 1600;
        dom.comparePaneLeftImage.naturalHeight = 900;
        dom.comparePaneLeftImage.complete = true;
        const manager = create_compare_manager(fixture.options);
        await manager.enter();
        const left = manager.panes.left;
        assert.equal(dom.comparePaneLeftWrapper.style.width, '3200px');
        assert.equal(dom.comparePaneLeftImage.style.width, '1600px');
        // 模拟主路径 resize 防抖后更新 DRAW_CONFIG：画布变为 3840×2160 屏 1920×1080
        cfg.screenW = 1920;
        cfg.screenH = 1080;
        cfg.canvasW = 3840;
        cfg.canvasH = 2160;
        dom.comparePaneLeft._rect = { left: 0, top: 0, width: 960, height: 1080 };
        resizeTarget.emit('resize');
        assert.equal(left.view.canvasW, 3840);
        assert.equal(left.view.canvasH, 2160);
        assert.equal(dom.comparePaneLeftWrapper.style.width, '3840px', 'wrapper 同步新画布宽');
        assert.equal(dom.comparePaneLeftWrapper.style.height, '2160px');
        // 新 cover = max(960/3840, 1080/2160)=0.5；图片按新 canvas 居中尺寸 1920×1080 → 摆位 (960,540)
        assert.equal(dom.comparePaneLeftImage.style.left, '960px');
        assert.equal(dom.comparePaneLeftImage.style.top, '540px');
        assert.equal(dom.comparePaneLeftImage.style.width, '1920px');
        assert.equal(dom.comparePaneLeftImage.style.height, '1080px');
        const sw = left.view.canvasW * left.view.scale;
        const sh = left.view.canvasH * left.view.scale;
        assert.ok(left.view.canvasX <= 0 + 1e-9 && left.view.canvasX + sw >= 960 - 1e-9);
        assert.ok(left.view.canvasY <= 0 + 1e-9 && left.view.canvasY + sh >= 1080 - 1e-9);
        await manager.exit();
    });
});

describe('退出回存与窗格打开', () => {
    test('退出：onExit 携带两窗格快照（第一参=活动快照，第二参={left,right}）', async () => {
        const calls = [];
        const { manager } = makeManager({ onExit: (snap, all) => calls.push({ snap, all }) });
        await manager.enter();
        manager.route_stroke(makeStroke({ color: '#111111' }));   // 左（活动）
        await manager.set_active('right');
        manager.route_stroke(makeStroke({ color: '#222222' }));   // 右
        await manager.load_pane_image('right', 'blob:right-x');   // 换图会清空右笔迹
        manager.route_stroke(makeStroke({ color: '#333333' }));
        const r = await manager.exit();
        assert.equal(r.exited, true);
        assert.equal(calls.length, 1);
        const { snap, all } = calls[0];
        assert.equal(snap.paneId, 'right', '第一参=活动窗格快照');
        assert.equal(all.left.paneId, 'left');
        assert.equal(all.right.paneId, 'right');
        assert.equal(all.left.strokes.length, 1, '非活动窗格批注也进快照（回存用）');
        assert.equal(all.left.strokes[0].color, '#111111');
        assert.equal(all.right.strokes[0].color, '#333333');
        assert.equal(all.right.imageSrc, 'blob:right-x');
    });

    test('退出不再弹「将丢失」确认：confirmExit 不被依赖，needs_exit_confirmation 恒 false', async () => {
        let asked = 0;
        const { manager } = makeManager({ confirmExit: async () => { asked += 1; return false; } });
        await manager.enter();
        manager.route_stroke(makeStroke());
        await manager.set_active('right');
        // 非活动（左）窗格有未保存笔迹：新语义下也直接退出（批注回存，不丢失）
        assert.equal(manager.needs_exit_confirmation, false, 'needs_exit_confirmation 恒 false');
        const r = await manager.exit();
        assert.equal(r.exited, true);
        assert.equal(r.cancelled, false);
        assert.equal(asked, 0, 'confirmExit 不再被调用');
    });

    test('exit await 异步 onExit：回存/单图恢复完成后 exit 才 resolve', async () => {
        let restoreDone = false;
        const { manager } = makeManager({
            onExit: async () => {
                await new Promise((r) => setTimeout(r, 10));
                restoreDone = true;
            },
        });
        await manager.enter();
        await manager.exit();
        assert.equal(restoreDone, true, 'exit resolve 前 onExit（回存）已完成');
    });

    test('enter 传入 leftMeta：随左窗格快照带出（退出回存匹配 imageList 条目用）', async () => {
        const calls = [];
        const { manager } = makeManager({ onExit: (snap, all) => calls.push({ snap, all }) });
        await manager.enter({
            leftSrc: 'blob:left-meta',
            leftMeta: { imageIndex: 3, sourceId: 'pic-3' },
        });
        await manager.exit();
        const left = calls[0].all.left;
        assert.equal(left.imageSrc, 'blob:left-meta');
        assert.deepEqual(left.imageMeta, { imageIndex: 3, sourceId: 'pic-3' });
    });

    test('拖拽路径 meta 随快照带出：load_pane_image(paneId, src, meta)', async () => {
        const calls = [];
        const { manager } = makeManager({ onExit: (snap, all) => calls.push({ snap, all }) });
        await manager.enter();
        const ok = await manager.load_pane_image('right', 'blob:dragged', {
            imageIndex: 1, sourceId: 'pic-1',
        });
        assert.equal(ok, true);
        await manager.exit();
        assert.deepEqual(calls[0].all.right.imageMeta, { imageIndex: 1, sourceId: 'pic-1' });
        assert.equal(calls[0].all.left.imageMeta, null, '未带 meta 的窗格 imageMeta 为 null');
    });

    test('openImage 返回 {src, meta} 对象：加载并随快照带出（主线程已建 imageList 条目）', async () => {
        const calls = [];
        const { manager, fixture } = makeManager({
            openImage: async () => ({ src: 'blob:picked-listed', meta: { imageIndex: 0, sourceId: 'pic-9' } }),
            onExit: (snap, all) => calls.push({ snap, all }),
        });
        await manager.enter();
        const ok = await manager.load_pane_image('right', null);
        assert.equal(ok, true);
        assert.equal(fixture.domElements.comparePaneRightImage.src, 'blob:picked-listed');
        assert.equal(manager.active_pane_id, 'right');
        await manager.exit();
        assert.deepEqual(calls[0].all.right.imageMeta, { imageIndex: 0, sourceId: 'pic-9' });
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

    test('拖拽路径：load_pane_image(paneId, src) 加载+激活+清空旧笔迹', async () => {
        const { manager, fixture } = makeManager();
        await manager.enter();
        manager.route_stroke(makeStroke({ color: '#111111' }));   // 左（活动）窗格留有旧笔迹
        const ok = await manager.load_pane_image('left', 'blob:dragged');
        assert.equal(ok, true);
        assert.equal(fixture.domElements.comparePaneLeftImage.src, 'blob:dragged');
        assert.equal(manager.active_pane_id, 'left');
        assert.equal(manager.panes.left.stroke_count, 0, '旧笔迹随新图清空');
        assert.equal(manager.panes.left.needs_save, false, '未保存基准重置');
        // 侧边栏拖到右窗格：加载并切为活动
        const ok2 = await manager.load_pane_image('right', 'blob:right-dragged');
        assert.equal(ok2, true);
        assert.equal(fixture.domElements.comparePaneRightImage.src, 'blob:right-dragged');
        assert.equal(manager.active_pane_id, 'right', '落点窗格成为活动窗格');
    });

    test('openImage 挂起（文件对话框）期间退出对照 → 存活复查返回 false', async () => {
        let resolvePicker = null;
        const { manager, fixture } = makeManager({
            openImage: () => new Promise((resolve) => { resolvePicker = resolve; }),
        });
        await manager.enter();
        const pending = manager.load_pane_image('right', null);   // 对话框挂起
        await manager.exit();                                      // 对话框期间用户退出对照
        assert.equal(manager.is_active, false);
        resolvePicker('blob:late');                                // 对话框迟到返回
        const ok = await pending;
        assert.equal(ok, false, '过期 no-op：退出后返回 false（窗格已销毁，语义不准）');
        assert.equal(fixture.domElements.comparePaneRightImage.src, '', '迟到结果不写入窗格');
    });
});