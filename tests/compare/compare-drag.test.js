/**
 * 侧边栏图片 → 对照窗格拖拽控制器测试（compare-drag.js）
 *
 * hit_test_pane 纯函数（左右命中 / 排除区优先 / 界外 / null rects）+
 * 控制器行为契约（ isEnabled 惰性 / 容差=tap / 拖影 / 高亮切换 / drop /
 * 取消路径 / click 抑制 / attach-detach 幂等 / dragstart 拦截）。
 *
 * 桩风格与 helpers.js 一致（可编程元素 + doc 替身）；本文件补充事件委托所需的
 * doc（addEventListener/removeEventListener/emit/createElement/body）与
 * closest/setPointerCapture，不改 helpers.js。
 */
import { test, describe } from 'node:test';
import assert from 'node:assert/strict';
import {
    create_sidebar_image_drag,
    hit_test_pane,
} from '../../src/modules/compare/compare-drag.js';
import { makeElement } from './helpers.js';

/**
 * 宿主替身补 parentNode 语义（真实 DOM appendChild 会设置 child.parentNode；
 * helpers.js 的 makeElement 没有——控制器清理拖影走 parentNode.removeChild，
 * 与 compare-pane.js destroy 同款模式，桩必须支持）。
 */
function trackParent(host) {
    const append = host.appendChild.bind(host);
    const remove = host.removeChild.bind(host);
    host.appendChild = (child) => { child.parentNode = host; return append(child); };
    host.removeChild = (child) => { child.parentNode = null; return remove(child); };
    return host;
}

/** 最小 document 替身：事件委托（addEventListener/emit）+ createElement + body */
function makeDragDoc() {
    const listeners = new Map();
    return {
        body: trackParent(makeElement('body')),
        documentElement: trackParent(makeElement('html')),
        createElement: (tag) => makeElement(tag),
        addEventListener(type, fn) {
            if (!listeners.has(type)) listeners.set(type, new Set());
            listeners.get(type).add(fn);
        },
        removeEventListener(type, fn) { listeners.get(type)?.delete(fn); },
        emit(type, ev = {}) {
            for (const fn of [...(listeners.get(type) || [])]) fn(ev);
        },
        listener_count(type) { return (listeners.get(type) || new Set()).size; },
    };
}

/** 侧边栏图片项替身：.sidebar-image-item + .sidebar-thumbnail（含显示矩形与 src） */
function makeSidebarItem(doc, src = 'blob:thumb', rect = { left: 0, top: 0, width: 160, height: 90 }) {
    const item = makeElement('div');
    item.classList.add('sidebar-image-item');
    item.closest = (sel) => (sel === '.sidebar-image-item' ? item : null);
    const thumb = makeElement('img', rect);
    thumb.classList.add('sidebar-thumbnail');
    thumb.src = src;
    thumb.closest = (sel) => (sel === '.sidebar-image-item' ? item : null);
    item._query = (sel) => (sel === '.sidebar-thumbnail' ? thumb : null);
    item.appendChild(thumb);
    return item;
}

/** 指针事件替身（带 preventDefault 记录） */
function makePointerEv(type, x, y, extra = {}) {
    const ev = {
        pointerId: 1,
        pointerType: 'mouse',
        button: 0,
        clientX: x,
        clientY: y,
        defaultPrevented: false,
        preventDefault() { ev.defaultPrevented = true; },
    };
    return Object.assign(ev, extra);
}

/** 窗格矩形：左 0-500、右 500-1000；侧边栏（排除区）900-1000 盖在右窗格之上 */
const PANE_RECTS = {
    left: { left: 0, top: 0, width: 500, height: 600 },
    right: { left: 500, top: 0, width: 500, height: 600 },
};
const SIDEBAR_RECT = { left: 900, top: 0, width: 100, height: 600 };

/** 控制器测试夹具：doc + 两个侧边栏项 + 记录型 onDrop + 窗格元素 */
function makeDragFixture(overrides = {}) {
    const doc = makeDragDoc();
    const items = [
        makeSidebarItem(doc, 'blob:img-0'),
        makeSidebarItem(doc, 'blob:img-1'),
    ];
    const drops = [];
    const paneEls = { left: makeElement('div'), right: makeElement('div') };
    const options = {
        doc,
        isEnabled: () => true,
        getItems: () => items,
        getPayload: (el, index) => {
            const thumb = el.querySelector('.sidebar-thumbnail');
            return thumb ? { src: thumb.src, index } : null;
        },
        getDropRects: () => ({
            left: Object.assign({}, PANE_RECTS.left),
            right: Object.assign({}, PANE_RECTS.right),
        }),
        getExcludeRect: () => Object.assign({}, SIDEBAR_RECT),
        getPaneElement: (id) => paneEls[id] || null,
        onDrop: (paneId, payload) => drops.push({ paneId, payload }),
    };
    const merged = Object.assign(options, overrides);
    // 允许测试显式置 undefined 的回调回到「未提供」语义
    for (const k of Object.keys(merged)) if (merged[k] === undefined) delete merged[k];
    const drag = create_sidebar_image_drag(merged);
    drag.attach();
    return { drag, doc, items, drops, paneEls, options: merged };
}

/** 按下→拖出容差（进入拖拽态）的便捷序列 */
function startDrag(f, item, from = { x: 50, y: 50 }, to = { x: 200, y: 300 }) {
    f.doc.emit('pointerdown', makePointerEv('pointerdown', from.x, from.y, { target: item }));
    f.doc.emit('pointermove', makePointerEv('pointermove', to.x, to.y, { target: item }));
}

describe('hit_test_pane 纯函数', () => {
    const rects = {
        left: { left: 0, top: 0, width: 500, height: 600 },
        right: { left: 500, top: 0, width: 500, height: 600 },
    };
    const exclude = { left: 900, top: 0, width: 100, height: 600 };

    test('左/右窗格命中', () => {
        assert.equal(hit_test_pane(100, 300, rects, exclude), 'left');
        assert.equal(hit_test_pane(700, 300, rects, exclude), 'right');
    });

    test('排除区优先：指针在侧边栏内（与右窗格矩形重叠）→ null', () => {
        assert.equal(hit_test_pane(950, 300, rects, exclude), null);
    });

    test('界外 → null', () => {
        assert.equal(hit_test_pane(1200, 300, rects, exclude), null);
        assert.equal(hit_test_pane(-10, 300, rects, exclude), null);
        assert.equal(hit_test_pane(300, 900, rects, exclude), null);
    });

    test('rects 为 null → null；excludeRect 为 null 不影响命中', () => {
        assert.equal(hit_test_pane(100, 300, null, exclude), null);
        assert.equal(hit_test_pane(950, 300, rects, null), 'right');
    });

    test('单侧窗格缺失（rect=null）→ 只命中存在的一侧', () => {
        const onlyRight = { left: null, right: rects.right };
        assert.equal(hit_test_pane(100, 300, onlyRight, exclude), null);
        assert.equal(hit_test_pane(700, 300, onlyRight, exclude), 'right');
    });

    test('边界（闭区间）命中', () => {
        assert.equal(hit_test_pane(0, 0, rects, exclude), 'left');
        assert.equal(hit_test_pane(500, 300, rects, exclude), 'left');
    });
});

describe('控制器：挂卸与惰性', () => {
    test('attach 幂等（监听不重复挂）；detach 幂等并移除全部监听', () => {
        const f = makeDragFixture();
        assert.equal(f.doc.listener_count('pointerdown'), 1);
        f.drag.attach();
        f.drag.attach();
        assert.equal(f.doc.listener_count('pointerdown'), 1);
        assert.equal(f.doc.listener_count('pointermove'), 1);
        assert.equal(f.doc.listener_count('pointerup'), 1);
        assert.equal(f.doc.listener_count('pointercancel'), 1);
        assert.equal(f.doc.listener_count('dragstart'), 1);
        f.drag.detach();
        f.drag.detach();
        for (const t of ['pointerdown', 'pointermove', 'pointerup', 'pointercancel', 'dragstart', 'keydown']) {
            assert.equal(f.doc.listener_count(t), 0, `${t} 未移除`);
        }
        // detach 后事件被忽略（零副作用）
        f.doc.emit('pointerdown', makePointerEv('pointerdown', 50, 50, { target: f.items[0] }));
        f.doc.emit('pointermove', makePointerEv('pointermove', 400, 400, { target: f.items[0] }));
        assert.equal(f.drag.dragging, false);
        assert.equal(f.doc.body.children.length, 0);
    });

    test('isEnabled=false → pointerdown 直接忽略（零副作用）', () => {
        const f = makeDragFixture({ isEnabled: () => false });
        const item = f.items[0];
        f.doc.emit('pointerdown', makePointerEv('pointerdown', 50, 50, { target: item }));
        f.doc.emit('pointermove', makePointerEv('pointermove', 400, 400, { target: item }));
        assert.equal(f.drag.dragging, false);
        assert.equal(item.classList.contains('sidebar-image-item-dragging'), false);
        assert.equal(f.doc.body.children.length, 0, '不创建拖影');
        f.doc.emit('pointerup', makePointerEv('pointerup', 400, 400, { target: item }));
        assert.equal(f.drops.length, 0);
        assert.equal(f.drag.consumeSuppressedClick(), false);
    });

    test('指针未落在侧边栏图片项上 → 忽略', () => {
        const f = makeDragFixture();
        const other = makeElement('div');   // 无 closest → 委托不命中
        f.doc.emit('pointerdown', makePointerEv('pointerdown', 50, 50, { target: other }));
        f.doc.emit('pointermove', makePointerEv('pointermove', 400, 400, { target: other }));
        assert.equal(f.drag.dragging, false);
        assert.equal(f.doc.body.children.length, 0);
    });

    test('getPayload 返回 null → 不启动手势', () => {
        const f = makeDragFixture({ getPayload: () => null });
        const item = f.items[0];
        f.doc.emit('pointerdown', makePointerEv('pointerdown', 50, 50, { target: item }));
        f.doc.emit('pointermove', makePointerEv('pointermove', 400, 400, { target: item }));
        assert.equal(f.drag.dragging, false);
        assert.equal(f.doc.body.children.length, 0);
    });

    test('destroy 幂等且永久失效（之后再 attach 无效）', () => {
        const f = makeDragFixture();
        f.drag.destroy();
        f.drag.destroy();
        assert.equal(f.doc.listener_count('pointerdown'), 0);
        f.drag.attach();
        assert.equal(f.doc.listener_count('pointerdown'), 0, 'destroy 后 attach 不再挂监听');
    });

    test('拖拽进行中 detach → 进行中清理（拖影/类移除）', () => {
        const f = makeDragFixture();
        const item = f.items[0];
        startDrag(f, item);
        assert.equal(f.drag.dragging, true);
        f.drag.detach();
        assert.equal(f.drag.dragging, false);
        assert.equal(f.doc.body.children.length, 0, '拖影移除');
        assert.equal(item.classList.contains('sidebar-image-item-dragging'), false);
        assert.equal(f.paneEls.left.classList.contains('compare-pane-drop-target'), false);
    });
});

describe('控制器：容差与 tap', () => {
    test('容差内位移 = tap：无拖拽类/无拖影/不消费 click', () => {
        const f = makeDragFixture();
        const item = f.items[0];
        f.doc.emit('pointerdown', makePointerEv('pointerdown', 50, 50, { target: item, pointerType: 'mouse' }));
        f.doc.emit('pointermove', makePointerEv('pointermove', 53, 52, { target: item }));   // √(3²+2²) < 4
        assert.equal(f.drag.dragging, false);
        assert.equal(item.classList.contains('sidebar-image-item-dragging'), false);
        assert.equal(f.doc.body.children.length, 0);
        f.doc.emit('pointerup', makePointerEv('pointerup', 53, 52, { target: item }));
        assert.equal(f.drops.length, 0);
        assert.equal(f.drag.consumeSuppressedClick(), false, 'tap 不抑制 click（现有切换逻辑不受影响）');
    });

    test('鼠标容差 4px：位移恰达阈值（≥）进入拖拽态', () => {
        const f = makeDragFixture();
        const item = f.items[0];
        f.doc.emit('pointerdown', makePointerEv('pointerdown', 50, 50, { target: item, pointerType: 'mouse' }));
        f.doc.emit('pointermove', makePointerEv('pointermove', 54, 50, { target: item }));   // dx=4 = 阈值
        assert.equal(f.drag.dragging, true);
    });

    test('触摸容差 16px：10px 不启动，17px 启动', () => {
        const f = makeDragFixture();
        const item = f.items[0];
        f.doc.emit('pointerdown', makePointerEv('pointerdown', 50, 50, { target: item, pointerType: 'touch' }));
        f.doc.emit('pointermove', makePointerEv('pointermove', 60, 50, { target: item }));
        assert.equal(f.drag.dragging, false);
        f.doc.emit('pointermove', makePointerEv('pointermove', 67, 50, { target: item }));   // dx=17 ≥ 16
        assert.equal(f.drag.dragging, true);
    });

    test('自定义容差生效', () => {
        const f = makeDragFixture({ toleranceMouse: 50 });
        const item = f.items[0];
        f.doc.emit('pointerdown', makePointerEv('pointerdown', 50, 50, { target: item, pointerType: 'mouse' }));
        f.doc.emit('pointermove', makePointerEv('pointermove', 90, 50, { target: item }));   // dx=40 < 50
        assert.equal(f.drag.dragging, false);
        f.doc.emit('pointermove', makePointerEv('pointermove', 101, 50, { target: item }));  // dx=51 ≥ 50
        assert.equal(f.drag.dragging, true);
    });

    test('右键（button≠0）pointerdown 不启动拖拽', () => {
        const f = makeDragFixture();
        const item = f.items[0];
        f.doc.emit('pointerdown', makePointerEv('pointerdown', 50, 50, { target: item, button: 2 }));
        f.doc.emit('pointermove', makePointerEv('pointermove', 400, 400, { target: item }));
        assert.equal(f.drag.dragging, false);
        assert.equal(f.doc.body.children.length, 0);
    });
});

describe('控制器：拖拽态（类 / 拖影 / 跟随 / preventDefault）', () => {
    test('超容差 → 拖拽类 + 拖影创建（克隆缩略图 src / 显示尺寸）挂 doc.body', () => {
        const f = makeDragFixture();
        const item = f.items[0];
        startDrag(f, item);
        assert.equal(f.drag.dragging, true);
        assert.equal(item.classList.contains('sidebar-image-item-dragging'), true);
        const ghost = f.doc.body.children[0];
        assert.ok(ghost, '拖影挂到 doc.body');
        assert.equal(ghost.classList.contains('compare-drag-ghost'), true);
        const img = ghost.children[0];
        assert.equal(img.tag, 'img');
        assert.equal(img.src, 'blob:img-0', '克隆 .sidebar-thumbnail 的 img src');
        assert.equal(ghost.style.width, '160px', '宽 = 缩略图显示宽');
        assert.equal(ghost.style.height, '90px');
    });

    test('拖影跟随指针（transform: translate3d）', () => {
        const f = makeDragFixture();
        const item = f.items[0];
        startDrag(f, item, { x: 50, y: 50 }, { x: 200, y: 250 });
        const ghost = f.doc.body.children[0];
        assert.equal(ghost.style.transform, 'translate3d(200px, 250px, 0)');
        f.doc.emit('pointermove', makePointerEv('pointermove', 300, 350, { target: item }));
        assert.equal(ghost.style.transform, 'translate3d(300px, 350px, 0)');
    });

    test('拖拽态 pointermove 调用 preventDefault（防滚动/选区）', () => {
        const f = makeDragFixture();
        const item = f.items[0];
        f.doc.emit('pointerdown', makePointerEv('pointerdown', 50, 50, { target: item }));
        const ev = makePointerEv('pointermove', 200, 250, { target: item });
        f.doc.emit('pointermove', ev);
        assert.equal(ev.defaultPrevented, true);
    });

    test('无 body 时拖影挂 documentElement', () => {
        const doc = makeDragDoc();
        doc.body = null;
        const item = makeSidebarItem(doc, 'blob:x');
        const drag = create_sidebar_image_drag({
            doc,
            isEnabled: () => true,
            getItems: () => [item],
            getPayload: () => ({ src: 'blob:x', index: 0 }),
            getDropRects: () => ({ left: null, right: null }),
            onDrop: () => {},
        });
        drag.attach();
        doc.emit('pointerdown', makePointerEv('pointerdown', 10, 10, { target: item }));
        doc.emit('pointermove', makePointerEv('pointermove', 200, 200, { target: item }));
        assert.equal(doc.documentElement.children.length, 1, '拖影挂 documentElement');
        drag.destroy();
    });

    test('缩略图矩形不可得时拖影回落 16:9 默认尺寸', () => {
        const doc = makeDragDoc();
        const item = makeElement('div');
        item.classList.add('sidebar-image-item');
        item.closest = (sel) => (sel === '.sidebar-image-item' ? item : null);
        item._query = () => null;   // 无缩略图
        const drag = create_sidebar_image_drag({
            doc,
            isEnabled: () => true,
            getItems: () => [item],
            getPayload: () => ({ src: 'blob:x', index: 0 }),
            getDropRects: () => ({ left: null, right: null }),
            onDrop: () => {},
        });
        drag.attach();
        doc.emit('pointerdown', makePointerEv('pointerdown', 10, 10, { target: item }));
        doc.emit('pointermove', makePointerEv('pointermove', 200, 200, { target: item }));
        const ghost = doc.body.children[0];
        assert.equal(ghost.style.width, '160px');
        assert.equal(ghost.style.height, '90px');
        drag.destroy();
    });
});

describe('控制器：落点高亮', () => {
    test('高亮类随命中窗格切换（getPaneElement 提供时）', () => {
        const f = makeDragFixture();
        const item = f.items[0];
        const { left, right } = f.paneEls;
        startDrag(f, item, { x: 50, y: 50 }, { x: 200, y: 300 });          // 左窗格
        assert.equal(left.classList.contains('compare-pane-drop-target'), true);
        assert.equal(right.classList.contains('compare-pane-drop-target'), false);
        f.doc.emit('pointermove', makePointerEv('pointermove', 700, 300, { target: item }));   // 换右窗格
        assert.equal(left.classList.contains('compare-pane-drop-target'), false, '旧高亮移除');
        assert.equal(right.classList.contains('compare-pane-drop-target'), true);
        f.doc.emit('pointermove', makePointerEv('pointermove', 950, 300, { target: item }));   // 回排除区
        assert.equal(right.classList.contains('compare-pane-drop-target'), false, '排除区无高亮');
        f.doc.emit('pointermove', makePointerEv('pointermove', 2000, 300, { target: item }));  // 界外
        assert.equal(left.classList.contains('compare-pane-drop-target'), false);
        assert.equal(right.classList.contains('compare-pane-drop-target'), false);
    });

    test('getPaneElement 缺省 → 跳过高亮但拖拽/drop 正常', () => {
        const f = makeDragFixture({ getPaneElement: undefined });
        const item = f.items[0];
        startDrag(f, item, { x: 50, y: 50 }, { x: 200, y: 300 });
        assert.equal(f.drag.dragging, true);
        f.doc.emit('pointerup', makePointerEv('pointerup', 200, 300, { target: item }));
        assert.equal(f.drops.length, 1);
        assert.equal(f.drops[0].paneId, 'left');
    });
});

describe('控制器：drop', () => {
    test('命中窗格 pointerup → onDrop(paneId, payload) 一次，清理完整，click 抑制恰好一次', () => {
        const f = makeDragFixture();
        const item = f.items[0];
        startDrag(f, item, { x: 50, y: 50 }, { x: 200, y: 300 });
        f.doc.emit('pointerup', makePointerEv('pointerup', 200, 300, { target: item }));
        assert.equal(f.drops.length, 1);
        assert.equal(f.drops[0].paneId, 'left');
        assert.deepEqual(f.drops[0].payload, { src: 'blob:img-0', index: 0 });
        // 清理
        assert.equal(f.drag.dragging, false);
        assert.equal(item.classList.contains('sidebar-image-item-dragging'), false);
        assert.equal(f.doc.body.children.length, 0, '拖影移除');
        assert.equal(f.paneEls.left.classList.contains('compare-pane-drop-target'), false, '高亮移除');
        // consumeSuppressedClick 恰好一次
        assert.equal(f.drag.consumeSuppressedClick(), true);
        assert.equal(f.drag.consumeSuppressedClick(), false);
    });

    test('拖到右窗格释放 → onDrop 收到 right 与该 item 的 payload', () => {
        const f = makeDragFixture();
        const item = f.items[1];
        startDrag(f, item, { x: 50, y: 50 }, { x: 700, y: 300 });
        f.doc.emit('pointerup', makePointerEv('pointerup', 700, 300, { target: item }));
        assert.equal(f.drops.length, 1);
        assert.equal(f.drops[0].paneId, 'right');
        assert.deepEqual(f.drops[0].payload, { src: 'blob:img-1', index: 1 });
    });

    test('拖回排除区（侧边栏）松手 → 无 onDrop，click 抑制', () => {
        const f = makeDragFixture();
        const item = f.items[0];
        startDrag(f, item, { x: 950, y: 300 }, { x: 200, y: 300 });   // 先拖出侧边栏
        f.doc.emit('pointermove', makePointerEv('pointermove', 950, 300, { target: item }));   // 拖回侧边栏
        f.doc.emit('pointerup', makePointerEv('pointerup', 950, 300, { target: item }));
        assert.equal(f.drops.length, 0, '排除区不落点');
        assert.equal(f.drag.consumeSuppressedClick(), true, '手势已消费');
        assert.equal(f.doc.body.children.length, 0);
        assert.equal(item.classList.contains('sidebar-image-item-dragging'), false);
    });

    test('窗格外释放 → 无 onDrop，但拖拽手势仍消费 click', () => {
        const f = makeDragFixture();
        const item = f.items[0];
        startDrag(f, item, { x: 50, y: 50 }, { x: 2000, y: 2000 });
        f.doc.emit('pointerup', makePointerEv('pointerup', 2000, 2000, { target: item }));
        assert.equal(f.drops.length, 0);
        assert.equal(f.drag.consumeSuppressedClick(), true);
    });

    test('拖拽结束后新手势 pointerdown 重置过期抑制标志（防误伤后续 tap）', () => {
        const f = makeDragFixture();
        const item = f.items[0];
        startDrag(f, item, { x: 50, y: 50 }, { x: 200, y: 300 });
        f.doc.emit('pointerup', makePointerEv('pointerup', 200, 300, { target: item }));
        // click 未来得及消费（标志仍 true）→ 新手势 pointerdown 应重置
        f.doc.emit('pointerdown', makePointerEv('pointerdown', 50, 50, { target: item }));
        f.doc.emit('pointermove', makePointerEv('pointermove', 52, 52, { target: item }));   // 容差内 = tap
        f.doc.emit('pointerup', makePointerEv('pointerup', 52, 52, { target: item }));
        assert.equal(f.drag.consumeSuppressedClick(), false, '新 tap 的 click 不被过期标志误伤');
    });
});

describe('控制器：取消路径', () => {
    test('pointercancel → 清理、无 onDrop、click 抑制恰好一次', () => {
        const f = makeDragFixture();
        const item = f.items[0];
        startDrag(f, item, { x: 50, y: 50 }, { x: 200, y: 300 });
        f.doc.emit('pointercancel', makePointerEv('pointercancel', 200, 300, { target: item }));
        assert.equal(f.drops.length, 0);
        assert.equal(f.drag.dragging, false);
        assert.equal(item.classList.contains('sidebar-image-item-dragging'), false);
        assert.equal(f.doc.body.children.length, 0);
        assert.equal(f.paneEls.left.classList.contains('compare-pane-drop-target'), false);
        assert.equal(f.drag.consumeSuppressedClick(), true);
        assert.equal(f.drag.consumeSuppressedClick(), false);
    });

    test('Escape（拖拽态挂 keydown）→ 取消、无 onDrop、keydown 摘除', () => {
        const f = makeDragFixture();
        const item = f.items[0];
        startDrag(f, item, { x: 50, y: 50 }, { x: 200, y: 300 });
        assert.equal(f.doc.listener_count('keydown'), 1, '拖拽态挂 keydown');
        f.doc.emit('keydown', { key: 'Escape' });
        assert.equal(f.drops.length, 0);
        assert.equal(f.drag.dragging, false);
        assert.equal(f.doc.body.children.length, 0);
        assert.equal(item.classList.contains('sidebar-image-item-dragging'), false);
        assert.equal(f.paneEls.left.classList.contains('compare-pane-drop-target'), false);
        assert.equal(f.doc.listener_count('keydown'), 0, '清理后 keydown 摘除');
        assert.equal(f.drag.consumeSuppressedClick(), true);
    });

    test('非 Escape 键不打断拖拽', () => {
        const f = makeDragFixture();
        const item = f.items[0];
        startDrag(f, item, { x: 50, y: 50 }, { x: 200, y: 300 });
        f.doc.emit('keydown', { key: 'Enter' });
        assert.equal(f.drag.dragging, true);
        f.doc.emit('keydown', { key: 'a' });
        assert.equal(f.drag.dragging, true);
    });

    test('未达阈值时 pointercancel → 同样按取消路径处理（清理 + 抑制，契约字面语义）', () => {
        const f = makeDragFixture();
        const item = f.items[0];
        f.doc.emit('pointerdown', makePointerEv('pointerdown', 50, 50, { target: item }));
        f.doc.emit('pointercancel', makePointerEv('pointercancel', 50, 50, { target: item }));
        assert.equal(f.drag.dragging, false);
        assert.equal(f.doc.body.children.length, 0);
        assert.equal(item.classList.contains('sidebar-image-item-dragging'), false);
        // pointercancel 后浏览器不再派发 click，抑制为防御性（新手势 pointerdown 会重置）
        assert.equal(f.drag.consumeSuppressedClick(), true);
    });
});

describe('控制器：指针捕获与多指', () => {
    test('pointerdown 对 item setPointerCapture（try/catch 安全），清理时释放', () => {
        const f = makeDragFixture();
        const item = f.items[0];
        const captured = [];
        const released = [];
        item.setPointerCapture = (id) => captured.push(id);
        item.releasePointerCapture = (id) => released.push(id);
        f.doc.emit('pointerdown', makePointerEv('pointerdown', 50, 50, { target: item, pointerId: 7 }));
        assert.deepEqual(captured, [7]);
        f.doc.emit('pointermove', makePointerEv('pointermove', 200, 300, { target: item, pointerId: 7 }));
        assert.equal(f.drag.dragging, true);
        f.doc.emit('pointerup', makePointerEv('pointerup', 200, 300, { target: item, pointerId: 7 }));
        assert.equal(f.drops.length, 1);
        assert.deepEqual(released, [7], '清理时释放捕获');
    });

    test('setPointerCapture 抛错不阻断手势（替身/失效指针容错）', () => {
        const f = makeDragFixture();
        const item = f.items[0];
        item.setPointerCapture = () => { throw new Error('InvalidPointerId'); };
        f.doc.emit('pointerdown', makePointerEv('pointerdown', 50, 50, { target: item }));
        f.doc.emit('pointermove', makePointerEv('pointermove', 200, 300, { target: item }));
        assert.equal(f.drag.dragging, true, '捕获失败仍进入拖拽态');
        f.doc.emit('pointerup', makePointerEv('pointerup', 200, 300, { target: item }));
        assert.equal(f.drops.length, 1);
    });

    test('第二指针的 move/up 不混入第一指针手势', () => {
        const f = makeDragFixture();
        const item = f.items[0];
        f.doc.emit('pointerdown', makePointerEv('pointerdown', 50, 50, { target: item, pointerId: 1 }));
        f.doc.emit('pointerdown', makePointerEv('pointerdown', 60, 60, { target: f.items[1], pointerId: 2 }));  // 手势进行中 → 忽略
        f.doc.emit('pointermove', makePointerEv('pointermove', 400, 400, { target: item, pointerId: 2 }));       // id 不符 → 忽略
        assert.equal(f.drag.dragging, false, '第二指针 move 不触发拖拽');
        f.doc.emit('pointermove', makePointerEv('pointermove', 200, 300, { target: item, pointerId: 1 }));
        assert.equal(f.drag.dragging, true);
        f.doc.emit('pointerup', makePointerEv('pointerup', 200, 300, { target: item, pointerId: 2 }));           // id 不符 → 忽略
        assert.equal(f.drops.length, 0);
        f.doc.emit('pointerup', makePointerEv('pointerup', 200, 300, { target: item, pointerId: 1 }));
        assert.equal(f.drops.length, 1);
    });
});

describe('控制器：原生拖拽防范', () => {
    test('dragstart 被 preventDefault（防原生图片拖拽干扰，双保险）', () => {
        const f = makeDragFixture();
        const ev = {
            target: f.items[0],
            defaultPrevented: false,
            preventDefault() { ev.defaultPrevented = true; },
        };
        f.doc.emit('dragstart', ev);
        assert.equal(ev.defaultPrevented, true);
    });

    test('未挂接（未 attach）时 dragstart 不被本控制器拦截', () => {
        const f = makeDragFixture();
        f.drag.detach();
        const ev = { target: f.items[0], defaultPrevented: false, preventDefault() { ev.defaultPrevented = true; } };
        f.doc.emit('dragstart', ev);
        assert.equal(ev.defaultPrevented, false);
    });
});
