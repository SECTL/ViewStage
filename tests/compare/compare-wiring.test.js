/**
 * 对照 wiring 契约测试 —— index.html DOM / main.js 接线 / i18n 9 语言闭环 / 样式
 *
 * 这一组锁定「單圖路徑零影響」的結構性證據：
 *   - 對照按鈕在 toolbar-right 且與 btnExpand 並排；
 *   - 對照視圖初始隱藏；
 *   - main.js 只在新對照區掛線（手勢構造區零改動的形態證據）。
 */
import { test, describe } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';

const here = dirname(fileURLToPath(import.meta.url));
const root = join(here, '..', '..');
const read = (rel) => readFileSync(join(root, rel), 'utf8');

const HTML = read('src/index.html');
const MAIN = read('src/main.js');
const CSS = read('src/styles.css');
const LOCALES = ['zh-CN', 'zh-TW', 'en-US', 'ja-JP', 'ko-KR', 'fr-FR', 'de-DE', 'es-ES', 'ru-RU']
    .map((l) => [l, JSON.parse(read(`src/locales/${l}.json`))]);

/** 取 toolbar-right 段（按钮归属断言用） */
const toolbarRight = HTML.slice(
    HTML.indexOf('<div class="toolbar-right">'),
    HTML.indexOf('</div>', HTML.indexOf('<div class="toolbar-right">')) + 6
);

describe('index.html：对照入口与视图 DOM', () => {
    test('btnCompare 位于 toolbar-right，与 btnExpand 并排（在前）', () => {
        assert.ok(toolbarRight.includes('id="btnCompare"'), 'toolbar-right 内含 btnCompare');
        assert.ok(toolbarRight.includes('id="btnExpand"'), 'toolbar-right 内含 btnExpand');
        assert.ok(toolbarRight.indexOf('id="btnCompare"') < toolbarRight.indexOf('id="btnExpand"'),
            'btnCompare 与 btnExpand 并排（规格：放在右侧 toolbar 上）');
    });

    test('btnCompare 带 i18n 标题键与可见文案键', () => {
        assert.ok(HTML.includes('data-i18n-title="compare.enterTitle"'));
        assert.ok(HTML.includes('data-i18n="compare.label"'));
    });

    test('对照视图骨架齐备：两窗格（wrapper+image+hint）+ 分隔线 + 退出控件', () => {
        for (const id of [
            'compareView', 'compareExitBtn', 'compareDivider',
            'comparePaneLeft', 'comparePaneLeftWrapper', 'comparePaneLeftImage', 'comparePaneLeftHint',
            'comparePaneRight', 'comparePaneRightWrapper', 'comparePaneRightImage', 'comparePaneRightHint',
        ]) {
            assert.ok(HTML.includes(`id="${id}"`), `缺少 #${id}`);
        }
        assert.ok(HTML.includes('class="compare-divider-grip"'), '分隔线把手');
    });

    test('对照视图初始隐藏（hidden 属性 + compare-hidden 类）', () => {
        assert.ok(/id="compareView"[^>]*hidden/.test(HTML) || /compare-view compare-hidden" id="compareView" hidden/.test(HTML),
            'compareView 初始隐藏');
    });

    test('分隔线无障碍属性：role=separator + aria-orientation + tabindex + i18n 提示', () => {
        assert.ok(HTML.includes('id="compareDivider" role="separator" aria-orientation="vertical" tabindex="0"'));
        assert.ok(HTML.includes('data-i18n-title="compare.dividerHint"'));
    });

    test('退出控件带 i18n 标题', () => {
        assert.ok(HTML.includes('id="compareExitBtn"'));
        assert.ok(HTML.includes('data-i18n-title="compare.exitTitle"'));
    });

    test('窗格提示引用 i18n 键（右侧打开 / 左侧重新打开）', () => {
        assert.ok(HTML.includes('id="comparePaneLeftHint" data-i18n="compare.openLeft"'));
        assert.ok(HTML.includes('id="comparePaneRightHint" data-i18n="compare.openRight"'));
    });
});

describe('main.js：对照接线且手势区零影响', () => {
    test('导入对照管理器模块', () => {
        assert.ok(MAIN.includes("from './modules/compare/index.js'"), 'main.js 导入 compare 模块');
    });

    test('main_setup_compare_events 在 main_setup_all_events 中注册', () => {
        assert.ok(/function main_setup_all_events\(\)[\s\S]*?main_setup_compare_events\(\);/.test(MAIN));
    });

    test('撤销/拍照路由守卫存在（对照模式优先）', () => {
        assert.ok(/async function main_handle_undo\(\) \{\s*\/\/ 双图对照模式/.test(MAIN));
        assert.ok(/function main_save_photo\(\) \{\s*\/\/ 双图对照模式/.test(MAIN));
        assert.ok(MAIN.includes('main_compare_active()'));
    });

    test('手势构造区零改动：单图手势函数体内 InputSource 仍只构造一次', () => {
        const start = MAIN.indexOf('function main_setup_gesture_system()');
        const end = MAIN.indexOf('\n}', start);
        const gestureBody = MAIN.slice(start, end);
        assert.equal((gestureBody.match(/new InputSource\(/g) || []).length, 1,
            'InputSource 在 main_setup_gesture_system 内只构造一次');
        assert.ok(gestureBody.includes("new DragTapSource(input"), '单图路径拖拽构造保留');
    });

    test('每窗格手势经注入工厂复用 gesture 模块（对照区集中一处）', () => {
        const compareSection = MAIN.slice(MAIN.indexOf('// ===== 雙圖對照（Compare）'));
        assert.ok(compareSection.includes('inputSourceFactory: (element) => new InputSource(element)'));
        assert.ok(compareSection.includes('createDragSource:'));
        assert.ok(compareSection.includes('createPinchSource:'));
        // 对照区不得自行复刻单图的 input.on('inputDown' ...) 处理器（窗格内部自行挂载）
        assert.ok(!/input\.on\('inputDown'/.test(compareSection), '对照区不重接输入处理器');
        // 全文件输入源构造共两处：单图手势函数 + 对照工厂
        assert.equal((MAIN.match(/new InputSource\(/g) || []).length, 2);
    });

    test('单图渲染/拍照函数保持存在（未被对照取代）', () => {
        assert.ok(MAIN.includes('async function main_save_merged_canvas()'));
        assert.ok(MAIN.includes('async function main_render_all_strokes('));
        assert.ok(MAIN.includes('function main_get_render_backend()'));
    });

    test('退出恢复回调接回单图路径（load_base_image + strokeHistory + 重绘）', () => {
        assert.ok(/async function main_compare_restore_single\(snapshot\)/.test(MAIN));
        assert.ok(MAIN.includes('state.strokeHistory.push(...strokes)'));
        assert.ok(/await main_render_all_strokes\(\);/.test(MAIN));
    });

    test('窗口导出：对照切换/状态查询挂到 window', () => {
        assert.ok(MAIN.includes('window.main_toggle_compare = main_toggle_compare;'));
        assert.ok(MAIN.includes('window.main_compare_active = main_compare_active;'));
    });
});

describe('i18n：9 语言 compare 键闭环', () => {
    const reference = LOCALES[0][1].compare;

    test('9 种语言都含 compare 命名空间', () => {
        for (const [locale, json] of LOCALES) {
            assert.ok(json.compare, `${locale} 缺少 compare 命名空间`);
        }
    });

    test('compare 键集合 9 语言完全一致（以 zh-CN 为基准）', () => {
        const refKeys = Object.keys(reference).sort();
        for (const [locale, json] of LOCALES) {
            assert.deepEqual(Object.keys(json.compare).sort(), refKeys, `${locale} compare 键集合不一致`);
        }
    });

    test('所有 compare 值为非空字符串', () => {
        for (const [locale, json] of LOCALES) {
            for (const [k, v] of Object.entries(json.compare)) {
                assert.equal(typeof v, 'string', `${locale}.compare.${k} 不是字符串`);
                assert.notEqual(v.trim(), '', `${locale}.compare.${k} 为空`);
            }
        }
    });

    test('规格要求的五类键齐备', () => {
        for (const key of ['enterTitle', 'openRight', 'activePane', 'dividerHint', 'exitTitle']) {
            assert.ok(key in reference, `zh-CN 缺少 compare.${key}`);
        }
        // 退出确认（UX 建议）与左侧重开
        assert.ok('unsavedNotice' in reference);
        assert.ok('openLeft' in reference);
    });

    test('zh-CN 与 en-US 的对照文案不完全相同（防复制未翻译）', () => {
        const en = LOCALES.find(([l]) => l === 'en-US')[1].compare;
        let identical = 0;
        for (const k of Object.keys(reference)) if (reference[k] === en[k]) identical += 1;
        assert.ok(identical < Object.keys(reference).length, '中英对照键疑似未翻译');
    });

    test('HTML/i18n 引用的 compare.* 键均存在于 zh-CN', () => {
        const used = [...HTML.matchAll(/data-i18n(?:-title)?="(compare\.[a-zA-Z]+)"/g)].map((m) => m[1]);
        assert.ok(used.length >= 5);
        for (const key of used) {
            const leaf = key.split('.')[1];
            assert.ok(leaf in reference, `HTML 引用的 ${key} 在 zh-CN compare 中缺失`);
        }
    });
});

describe('styles.css：对照布局与活动高亮', () => {
    test('对照视图 / 窗格 / wrapper / 活动高亮样式存在', () => {
        assert.ok(CSS.includes('.compare-view'));
        assert.ok(CSS.includes('.compare-view.compare-hidden'));
        assert.ok(CSS.includes('.compare-pane {'));
        assert.ok(CSS.includes('.compare-pane-wrapper'));
        assert.ok(CSS.includes('.compare-pane.compare-pane-active'));
    });

    test('分隔线明显：粗线 + 把手 + 对比色 + 悬停热区', () => {
        assert.ok(CSS.includes('.compare-divider {'));
        assert.ok(CSS.includes('.compare-divider-grip'));
        assert.ok(CSS.includes('col-resize'), '拖拽光标');
        assert.ok(CSS.includes('.compare-divider:hover .compare-divider-grip'));
        assert.ok(CSS.includes('.compare-divider.compare-divider-dragging'));
    });

    test('wrapper 使用 transform-origin 0 0（视图约定：CSS transform 独家承担平移/缩放）', () => {
        const block = CSS.slice(CSS.indexOf('.compare-pane-wrapper'), CSS.indexOf('}', CSS.indexOf('.compare-pane-wrapper')));
        assert.ok(block.includes('transform-origin: 0 0'));
    });

    test('退出按钮样式存在', () => {
        assert.ok(CSS.includes('.compare-exit-btn'));
    });
});