/**
 * 对照视图 DOM 测试 —— 骨架结构 / 初始隐藏 / id 契约 / i18n 文案取用
 */
import { test, describe } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import {
    create_compare_view,
    find_compare_dom,
    COMPARE_DOM_IDS,
} from '../../src/modules/compare/compare-dom.js';
import { makeDocument, makeElement } from './helpers.js';

describe('程序化创建对照骨架', () => {
    test('分屏提示适配窄窗格，键盘焦点可见', () => {
        const css = readFileSync(new URL('../../src/css/main/06-compare.css', import.meta.url), 'utf8');
        assert.match(css, /\.compare-pane-hint\s*\{[^}]*max-width:\s*calc\(100% - 32px\)[^}]*overflow-wrap:\s*anywhere/);
        assert.match(css, /\.compare-divider:focus-visible\s*\{[^}]*outline:\s*2px solid var\(--color-brand-accent\)/);
        assert.ok(!css.includes('.compare-exit-btn'), '退出按钮样式已移除');
        assert.match(css, /@media \(max-width: 520px\)\s*\{[\s\S]*?\.compare-pane-hint/);
    });

    test('初始隐藏：hidden=true 且带 compare-hidden 类', () => {
        const dom = create_compare_view({ doc: makeDocument(), container: makeElement('div') });
        assert.equal(dom.root.hidden, true);
        assert.equal(dom.root.classList.contains('compare-hidden'), true);
        assert.equal(dom.root.classList.contains('compare-visible'), false);
        assert.equal(dom.is_visible(), false);
    });

    test('两个窗格 + 分隔线齐备', () => {
        const dom = create_compare_view({ doc: makeDocument(), container: makeElement('div') });
        for (const side of [dom.left, dom.right]) {
            assert.ok(side.pane, 'pane');
            assert.ok(side.wrapper, 'wrapper');
            assert.ok(side.image, 'image');
            assert.ok(side.hint, 'hint');
        }
        assert.ok(dom.divider);
        assert.ok(dom.grip);
        assert.ok(dom.left.cameraBtn && dom.right.cameraBtn, '两侧摄像头按钮');
        assert.equal(dom.exitButton, undefined, '退出按钮已移除');
        // 子节点挂在 wrapper 内（GPU 画布/preview 亦将挂这里）
        assert.equal(dom.left.wrapper.children[0], dom.left.image);
        // 分隔线在左右窗格之间（DOM 顺序）
        const order = dom.root.children.map((c) => c.id || c.className);
        assert.deepEqual(order, [
            COMPARE_DOM_IDS.left.pane,
            COMPARE_DOM_IDS.divider,
            COMPARE_DOM_IDS.right.pane,
        ]);
        // 摄像头按钮挂在各自窗格内（wrapper → hint → cameraBtn）
        assert.equal(dom.left.pane.children[2], dom.left.cameraBtn);
        assert.equal(dom.right.pane.children[2], dom.right.cameraBtn);
    });

    test('id 与静态契约一致（程序化路径可无缝替换静态骨架）', () => {
        const dom = create_compare_view({ doc: makeDocument(), container: makeElement('div') });
        assert.equal(dom.left.pane.id, 'comparePaneLeft');
        assert.equal(dom.left.wrapper.id, 'comparePaneLeftWrapper');
        assert.equal(dom.left.image.id, 'comparePaneLeftImage');
        assert.equal(dom.left.hint.id, 'comparePaneLeftHint');
        assert.equal(dom.divider.id, 'compareDivider');
        assert.equal(dom.right.pane.id, 'comparePaneRight');
        assert.equal(dom.left.cameraBtn.id, 'compareCameraBtnLeft');
        assert.equal(dom.right.cameraBtn.id, 'compareCameraBtnRight');
        assert.equal(dom.left.cameraBtn.getAttribute('data-pane'), 'left');
        assert.equal(dom.right.cameraBtn.getAttribute('data-pane'), 'right');
    });

    test('分隔線無障礙屬性：role=separator + aria-label + tabindex', () => {
        const dom = create_compare_view({ doc: makeDocument(), container: makeElement('div') });
        assert.equal(dom.divider.getAttribute('role'), 'separator');
        assert.equal(dom.divider.getAttribute('aria-orientation'), 'vertical');
        assert.equal(dom.divider.getAttribute('tabindex'), '0');
        assert.ok(dom.divider.getAttribute('aria-label'));
        assert.ok(dom.divider.title);
    });

    test('提示文案来自注入的 i18n', () => {
        const seen = [];
        const dom = create_compare_view({
            doc: makeDocument(), container: makeElement('div'),
            t: (k) => { seen.push(k); return `T:${k}`; },
        });
        assert.equal(dom.left.hint.textContent, 'T:compare.openLeft');
        assert.equal(dom.right.hint.textContent, 'T:compare.openRight');
        assert.ok(seen.includes('compare.dividerHint'));
        assert.ok(seen.includes('compare.openCamera'));
        // 桩元素不聚合 textContent：从子节点（span 标签）取文案断言（两侧都有）
        for (const btn of [dom.left.cameraBtn, dom.right.cameraBtn]) {
            const cameraLabel = btn.children.find((c) => c.tag === 'span');
            assert.equal(cameraLabel.textContent, 'T:compare.openCamera');
        }
    });

    test('set_visible 切换 hidden / 类，且 is_visible 同步', () => {
        const dom = create_compare_view({ doc: makeDocument(), container: makeElement('div') });
        dom.set_visible(true);
        assert.equal(dom.root.hidden, false);
        assert.equal(dom.root.classList.contains('compare-visible'), true);
        assert.equal(dom.root.classList.contains('compare-fade-start'), false,
            '无 rAF 环境：淡入起始帧同步清理，无类残留');
        assert.equal(dom.is_visible(), true);
        dom.set_visible(false);
        assert.equal(dom.root.hidden, true);
        assert.equal(dom.is_visible(), false);
    });

    test('淡入起始帧：有 rAF 时置 compare-fade-start 并于帧回调移除', async () => {
        const queued = [];
        globalThis.requestAnimationFrame = (cb) => { queued.push(cb); return queued.length; };
        try {
            const dom = create_compare_view({ doc: makeDocument(), container: makeElement('div') });
            dom.root.offsetHeight = 100;   // 浏览器形态：offsetHeight 可读 → 走 reflow+rAF 分支
            dom.set_visible(true);
            assert.equal(dom.root.classList.contains('compare-fade-start'), true, '显示时置淡入起始帧');
            assert.equal(queued.length, 1, '注册一帧回调');
            queued[0]();
            assert.equal(dom.root.classList.contains('compare-fade-start'), false, '帧回调移除起始帧');
        } finally {
            delete globalThis.requestAnimationFrame;
        }
    });

    test('挂载到宿主容器', () => {
        const container = makeElement('div');
        const dom = create_compare_view({ doc: makeDocument(), container });
        assert.equal(container.children[0], dom.root);
    });
});

describe('静态骨架查找', () => {
    test('从 document 替身解析静态 id 表', () => {
        const elements = {
            compareView: makeElement('div'),
            compareDivider: makeElement('div'),
            comparePaneLeft: makeElement('div'),
            comparePaneLeftWrapper: makeElement('div'),
            comparePaneLeftImage: makeElement('img'),
            comparePaneLeftHint: makeElement('div'),
            comparePaneRight: makeElement('div'),
            comparePaneRightWrapper: makeElement('div'),
            comparePaneRightImage: makeElement('img'),
            comparePaneRightHint: makeElement('div'),
        };
        const dom = find_compare_dom(makeDocument(elements));
        assert.ok(dom);
        assert.equal(dom.left.pane, elements.comparePaneLeft);
        assert.equal(dom.right.image, elements.comparePaneRightImage);
        assert.equal(dom.divider, elements.compareDivider);
    });

    test('骨架缺失返回 null（管理器随后走程序化创建）', () => {
        assert.equal(find_compare_dom(makeDocument()), null);
        assert.equal(find_compare_dom(null), null);
    });

    test('骨架不完整（缺 wrapper）返回 null', () => {
        const elements = {
            compareView: makeElement('div'),
            comparePaneLeft: makeElement('div'),
            comparePaneLeftImage: makeElement('img'),
            comparePaneRight: makeElement('div'),
            comparePaneRightImage: makeElement('img'),
        };
        assert.equal(find_compare_dom(makeDocument(elements)), null);
    });

    test('静态骨架 set_visible 与程序化路径行为一致', () => {
        const root = makeElement('div');
        const dom = find_compare_dom(makeDocument({ compareView: root, comparePaneLeft: makeElement('div'), comparePaneLeftWrapper: makeElement('div'), comparePaneLeftImage: makeElement('img'), comparePaneRight: makeElement('div'), comparePaneRightWrapper: makeElement('div'), comparePaneRightImage: makeElement('img') }));
        dom.set_visible(true);
        assert.equal(root.hidden, false);
        assert.equal(root.classList.contains('compare-visible'), true);
        assert.ok(!root.getAttribute('hidden'), '显示时移除 hidden 属性');
        dom.set_visible(false);
        assert.equal(root.hidden, true);
        assert.equal(root.getAttribute('hidden'), '');
    });
});