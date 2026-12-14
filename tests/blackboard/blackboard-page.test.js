/**
 * blackboard/blackboard-page.js — 多页管理器单元测试（纯数据管理）
 */
import { test, describe, beforeEach } from 'node:test';
import assert from 'node:assert/strict';
import { BlackboardPageManager } from '../../src/modules/blackboard/blackboard-page.js';

let pm;
beforeEach(() => { pm = new BlackboardPageManager(); });

describe('构造与 init', () => {
    test('初始无页面，current_index = -1', () => {
        assert.equal(pm.get_page_count(), 0);
        assert.equal(pm.get_current_page(), null);
        assert.equal(pm.current_index, -1);
    });

    test('init 创建首个页面并定位到它', () => {
        pm.init();
        assert.equal(pm.get_page_count(), 1);
        assert.equal(pm.current_index, 0);
        assert.ok(pm.get_current_page());
    });

    test('init 可重复调用（重置）', () => {
        pm.init();
        pm.add_page();
        pm.init();
        assert.equal(pm.get_page_count(), 1);
        assert.equal(pm.current_index, 0);
    });
});

describe('add_page', () => {
    test('新页结构字段完整', () => {
        pm.init();
        const idx = pm.add_page();
        assert.equal(idx, 1);
        const page = pm.pages_list[1];
        assert.deepEqual(Object.keys(page).sort(), ['redo_list', 'snapshot_dirty', 'stroke_history', 'tile_snapshots', 'undo_list']);
        assert.deepEqual(page.stroke_history, []);
        assert.deepEqual(page.undo_list, []);
        assert.deepEqual(page.redo_list, []);
        assert.equal(page.tile_snapshots, null);
        assert.equal(page.snapshot_dirty, true);
    });

    test('追加页后当前页指向新页', () => {
        pm.init();
        pm.add_page();
        pm.add_page();
        assert.equal(pm.get_page_count(), 3);
        assert.equal(pm.current_index, 2);
        assert.equal(pm.get_current_page(), pm.pages_list[2]);
    });
});

describe('switch_page / nav', () => {
    test('switch_page 越界返回 false 且不改索引', () => {
        pm.init();
        assert.equal(pm.switch_page(-1), false);
        assert.equal(pm.switch_page(5), false);
        assert.equal(pm.current_index, 0);
    });

    test('switch_page 指向当前页返回 false', () => {
        pm.init();
        pm.add_page();
        assert.equal(pm.switch_page(1), false);
        assert.equal(pm.current_index, 1);
    });

    test('switch_page 合法切换返回 true', () => {
        pm.init();
        pm.add_page();
        assert.equal(pm.switch_page(0), true);
        assert.equal(pm.current_index, 0);
    });

    test('nav_prev 到首页后不再返回 true', () => {
        pm.init();
        pm.add_page();
        pm.switch_page(1);
        assert.equal(pm.nav_prev(), true);
        assert.equal(pm.current_index, 0);
        assert.equal(pm.nav_prev(), false, '首页继续 prev 应失败');
    });

    test('nav_next 到末页后不再返回 true', () => {
        pm.init();
        pm.add_page();
        pm.switch_page(0);
        assert.equal(pm.nav_next(), true);
        assert.equal(pm.current_index, 1);
        assert.equal(pm.nav_next(), false, '末页继续 next 应失败');
        assert.equal(pm.current_index, 1);
    });

    test('单页时 nav_prev / nav_next 均失败', () => {
        pm.init();
        assert.equal(pm.nav_prev(), false);
        assert.equal(pm.nav_next(), false);
        assert.equal(pm.current_index, 0);
    });
});

describe('delete_page', () => {
    test('删除中间页且不影响当前索引', () => {
        pm.init();
        pm.add_page();
        pm.add_page();
        pm.switch_page(0);
        assert.equal(pm.delete_page(1), true);
        assert.equal(pm.get_page_count(), 2);
        assert.equal(pm.current_index, 0);
    });

    test('删除当前页后索引回 clamped 到末页', () => {
        pm.init();
        pm.add_page();
        pm.add_page(); // current_index = 2
        assert.equal(pm.delete_page(2), true);
        assert.equal(pm.current_index, 1, '当前页被删后应回退到新的末页');
    });

    test('删除越界索引返回 false', () => {
        pm.init();
        pm.add_page();
        assert.equal(pm.delete_page(9), false);
        assert.equal(pm.delete_page(-1), false);
        assert.equal(pm.get_page_count(), 2);
    });

    test('仅剩一页时禁止删除（黑板至少保留一页）', () => {
        pm.init();
        assert.equal(pm.delete_page(0), false);
        assert.equal(pm.get_page_count(), 1);
    });
});

describe('get_current_page / destroy', () => {
    test('destroy 清空全部页面', () => {
        pm.init();
        pm.add_page();
        pm.destroy();
        assert.equal(pm.get_page_count(), 0);
        assert.equal(pm.current_index, -1);
        assert.equal(pm.get_current_page(), null);
    });

    test('get_current_page 对异常索引安全返回 null', () => {
        pm.init();
        pm.current_index = 99;
        assert.equal(pm.get_current_page(), null);
        pm.current_index = -1;
        assert.equal(pm.get_current_page(), null);
    });

    test('页面间笔画历史相互独立', () => {
        pm.init();
        pm.add_page();
        pm.get_current_page().stroke_history.push({ id: 'stroke-on-page-2' });
        pm.switch_page(0);
        assert.equal(pm.get_current_page().stroke_history.length, 0);
        pm.switch_page(1);
        assert.equal(pm.get_current_page().stroke_history.length, 1);
    });
});