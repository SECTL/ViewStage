/**
 * 对照 wiring 契约测试 —— index.html DOM / main.js 接线 / i18n 9 语言闭环 / 样式
 *
 * 这一组锁定「單圖路徑零影響」的結構性證據：
 *   - 對照按鈕在 toolbar-right 且與 btnExpand 並排；
 *   - 對照視圖初始隱藏；
 *   - main.js 只在新對照區掛線（手勢構造區零改動的形態證據）；
 *   - 分屏接线契约（排查报告 C）：空窗格点击开选择器（窗格根元素，非 hint）、
 *     侧边栏图片拖拽（compare-drag 消费 + click 抑制收口）、leftSrc 取真实源、
 *     文件选择器 cancel 兜底与 blob URL 登记/收回。
 */
import { test, describe } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, readdirSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';

const here = dirname(fileURLToPath(import.meta.url));
const root = join(here, '..', '..');
const read = (rel) => readFileSync(join(root, rel), 'utf8');

const HTML = read('src/index.html');
const MAIN = read('src/main.js');
// 样式已按模块拆分到 src/css/：契约断言对全部模块拼接结果生效
const listCss = (dir) => readdirSync(dir, { withFileTypes: true }).flatMap((ent) => {
    const full = join(dir, ent.name);
    return ent.isDirectory() ? listCss(full) : (ent.name.endsWith('.css') ? [full] : []);
});
const CSS = listCss(join(root, 'src', 'css')).sort()
    .map((f) => readFileSync(f, 'utf8')).join('\n');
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

    test('btnCompare 图标为内联 SVG（Table Split 旋转 90°，与兄弟按钮 18px/ink 色对齐）', () => {
        const at = HTML.indexOf('id="btnCompare"');
        assert.ok(at >= 0);
        const btn = HTML.slice(at, HTML.indexOf('</button>', at));
        assert.ok(!btn.includes('data-icon'), '内联图标不得带 data-icon（避免主题图标同步给 <svg> 写 src）');
        assert.ok(!btn.includes('<img'), '旧 <img data-icon="file-earmark-break"> 已移除');
        assert.ok(btn.includes('<svg') && btn.includes('width="18"') && btn.includes('height="18"'), '18×18 声明');
        assert.ok(btn.includes('viewBox="0 0 20 20"'), 'Fluent Table Split 20 网格');
        assert.ok(btn.includes('fill="currentColor"'), 'currentColor 继承 CSS color 设定');
        assert.ok(btn.includes('transform="rotate(90 10 10)"'), '绕 viewBox 中心顺时针旋转 90°');
        assert.ok(btn.includes('stroke-width="0.25"'), '补线宽对齐 24 网格兄弟图标的视觉重量');
        assert.ok(btn.includes('aria-hidden="true"'), '装饰性图标对辅助技术隐藏');
        // 实际显示：18×18（与 .toolbar-btn img 一致）+ ink 色（复刻 <img> 黑/反白管线）
        const cssAt = CSS.indexOf('.toolbar-btn#btnCompare svg');
        assert.ok(cssAt >= 0, 'css 模块有 #btnCompare svg 样式块');
        const cssBlock = CSS.slice(cssAt, CSS.indexOf('}', cssAt));
        assert.ok(cssBlock.includes('width: 18px') && cssBlock.includes('height: 18px'), '锁定 18×18');
        assert.ok(cssBlock.includes('color: var(--color-ink)'), 'ink 色对齐兄弟图标（浅色近黑/深色纯白）');
        // 高亮态跟随通用规则（与批注/移动/橡皮的 .primary-btn 同值）：不自绘实心品牌色底，
        // 图标不随文字变强调色（与 <img> 兄弟图标同态）
        assert.ok(!CSS.includes('.toolbar-btn#btnCompare.active'), '不自绘激活态，复用通用 .toolbar-btn.active');
        const themeCss = read('src/css/main/08-toolbar.css');
        const activeBlock = themeCss.slice(themeCss.indexOf('.toolbar-btn.active {'), themeCss.indexOf('}', themeCss.indexOf('.toolbar-btn.active {')));
        const primaryBlock = themeCss.slice(themeCss.indexOf('.toolbar-btn.primary-btn {'), themeCss.indexOf('}', themeCss.indexOf('.toolbar-btn.primary-btn {')));
        assert.ok(/background: rgb\(var\(--color-brand-accent-rgb\) \/ var\(--tint-accent-bg\)\)/.test(activeBlock), '高亮为品牌色淡底');
        assert.ok(activeBlock.replace('.toolbar-btn.active', '') === primaryBlock.replace('.toolbar-btn.primary-btn', ''), '高亮态与批注 .primary-btn 完全一致');
    });

    test('对照视图骨架齐备：两窗格（wrapper+image+hint）+ 分隔线 + 退出控件', () => {
        for (const id of [
            'compareView', 'compareDivider',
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

    test('退出控件已移除（再次点击 btnCompare 退出对照）', () => {
        assert.ok(!HTML.includes('compareExitBtn'), 'index.html 不再含退出按钮');
        assert.ok(!HTML.includes('compare-exit-btn'), 'index.html 不再含退出按钮样式类');
    });

    test('窗格提示引用 i18n 键（右侧打开 / 左侧重新打开）', () => {
        // hint 已改为 <button type="button">（可点击打开文件选择器）
        assert.ok(HTML.includes('id="comparePaneLeftHint" type="button" data-i18n="compare.openLeft"'));
        assert.ok(HTML.includes('id="comparePaneRightHint" type="button" data-i18n="compare.openRight"'));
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

    test('退出恢复：restore_single 只回存数据，主视图恢复权威在 toggle（从哪来回哪去）', () => {
        assert.ok(/async function main_compare_restore_single\(snapshot, paneSnapshots = null\)/.test(MAIN));
        // 回存：先落盘 live 源 → 两窗格快照合并进 sourceDataStore
        assert.ok(MAIN.includes('function main_compare_persist_pane_snapshots('));
        assert.ok(MAIN.includes('if (currentSourceId) main_save_current_source_data();'));
        assert.ok(MAIN.includes('merge_pane_strokes_record('), '按既有记录追加合并（不覆盖既有批注）');
        assert.ok(MAIN.includes('sourceDataStore[entry.sourceId] = record;'));
        // restore_single 不再恢复主视图（此前激活活动窗格图会覆盖主视图——
        // 摄像头来源会话退出后变成导入图片的根因）
        const at = MAIN.indexOf('async function main_compare_restore_single(');
        const body = MAIN.slice(at, MAIN.indexOf('\n}', at));
        assert.ok(!body.includes('main_compare_activate_image_entry'), 'restore_single 不激活图片');
        // 主视图恢复唯一权威：toggle 退出分支消费 main_compareSession（从哪来回哪去）
        assert.ok(MAIN.includes('let main_compareSession = null;'),
            '会话上下文单一权威（打开采集/退出消费）');
        const tAt = MAIN.indexOf('async function main_toggle_compare(');
        const tBody = MAIN.slice(tAt, MAIN.indexOf('\n}', tAt));
        assert.ok(tBody.includes('main_compare_session_restore()'), 'toggle 退出经会话恢复函数');
        const rAt = MAIN.indexOf('async function main_compare_session_restore(');
        assert.ok(rAt >= 0, '会话恢复函数存在');
        const rBody = MAIN.slice(rAt, MAIN.indexOf('\n}', rAt));
        assert.ok(rBody.includes("origin.type === 'camera'"), '摄像头来源重开摄像头');
        assert.ok(rBody.includes("origin.type === 'image'"), '图片来源重新激活进入图');
        assert.ok(rBody.includes('main_compare_activate_image_entry'), '图片来源激活进入图');
        assert.ok(rBody.includes('main_compare_restore_view_snapshot'), '退出后视图回位');
        assert.ok(rBody.includes('main_compareSession = null;'), '会话先消费再恢复');
        // 激活工具仍存在（供 origin 图激活使用）
        assert.ok(MAIN.includes('function main_compare_activate_image_entry('));
        assert.ok(MAIN.includes('main_render_image_centered(img)'));
        assert.ok(MAIN.includes('main_load_source_data(entry.sourceId)'));
        assert.ok(/await main_render_all_strokes\(\);/.test(MAIN));
    });

    test('窗口导出：对照切换/状态查询挂到 window', () => {
        assert.ok(MAIN.includes('window.main_toggle_compare = main_toggle_compare;'));
        assert.ok(MAIN.includes('window.main_compare_active = main_compare_active;'));
    });

    test('退出对照后收回 btnCompare 高亮（退出封装 finally 刷新状态）', () => {
        const at = MAIN.indexOf('async function main_compare_exit_with_revoke()');
        assert.ok(at >= 0, '退出公共封装存在');
        const body = MAIN.slice(at, MAIN.indexOf('\n}', at));
        // manager.exit 置 active=false 但不回调 onActiveChange，若不显式刷新按钮
        // 状态，btnCompare 的 .active 高亮会在退出后一直停留
        assert.ok(body.includes('} finally {'), '退出封装带 finally');
        assert.ok(body.includes('main_compare_update_button_state();'), 'finally 刷新按钮状态');
        const stateAt = MAIN.indexOf('function main_compare_update_button_state()');
        const stateBody = MAIN.slice(stateAt, MAIN.indexOf('\n}', stateAt));
        assert.ok(/btn\.classList\.toggle\('active', inCompare\)/.test(stateBody),
            '高亮随进出对照切换');
    });
});

describe('main.js：分屏接线契约（排查报告 C — D1/D2/D5/D6 + 拖拽）', () => {
    /** main_toggle_compare 函数体（首个顶格 \n} 即函数收尾） */
    const toggleBody = (() => {
        const at = MAIN.indexOf('async function main_toggle_compare(');
        assert.ok(at >= 0, 'main_toggle_compare 存在');
        const end = MAIN.indexOf('\n}', at);
        return MAIN.slice(at, end > at ? end : at + 2000);
    })();

    test('D1 空窗格点击：绑窗格根元素 click（hint 纯装饰不再单独绑定）', () => {
        assert.ok(MAIN.includes("bindPaneClick('left', 'comparePaneLeft')"), '左窗格根元素绑定');
        assert.ok(MAIN.includes("bindPaneClick('right', 'comparePaneRight')"), '右窗格根元素绑定');
        // hint 元素 pointer-events:none 永远收不到点击，不得再被取来绑 click（死代码）
        assert.ok(!MAIN.includes("getElementById('comparePaneLeftHint')"), '左 hint 不再被绑定');
        assert.ok(!MAIN.includes("getElementById('comparePaneRightHint')"), '右 hint 不再被绑定');
        // 有图窗格不拦截（点击让位窗格手势/批注）；空窗格走 load_pane_image(null) 开选择器
        assert.ok(/if \(pane && pane\.has_image\) return;/.test(MAIN), '有图窗格不拦截点击');
        assert.ok(MAIN.includes('compareManager.load_pane_image(paneId, null)'), '空窗格点击打开选择器');
        assert.ok(/if \(!main_compare_active\(\)\) return;/.test(MAIN), '非对照模式点击零副作用');
    });

    test('D2 进入对照 leftSrc 取 imageList[].full（baseImageURL 仅兜底）', () => {
        const at = MAIN.indexOf('async function main_compare_session_begin(');
        assert.ok(at >= 0, '会话采集函数存在');
        const body = MAIN.slice(at, MAIN.indexOf('\n}', at));
        assert.ok(body.includes('state.imageList[state.currentImageIndex]?.full || state.baseImageURL || null'),
            'leftSrc 优先取当前图片真实来源 imageList[].full');
        assert.ok(body.includes('if (state.isCameraOpen) await main_update_camera_state(false);'),
            '打开分屏先收敛摄像头（leftSrc 在 close 恢复图片之后读取）');
        assert.ok(body.includes('if (currentSourceId) main_save_current_source_data();'),
            '打开分屏先落盘 live 源（播种拿得到分屏前批注）');
    });

    test('D5 文件选择器 cancel 兜底：focus 回来且无文件视为取消（防 Promise 永挂）', () => {
        assert.ok(/window\.addEventListener\('focus', onWindowFocus\)/.test(MAIN), 'focus 兜底监听已挂');
        assert.ok(/window\.removeEventListener\('focus', onWindowFocus\)/.test(MAIN), 'settle 时清理监听');
        assert.ok(/input\.oncancel = \(\) => settle\(null\);/.test(MAIN), 'oncancel 走单次收口 settle');
        assert.ok(/let settled = false;/.test(MAIN) && /if \(settled\) return;/.test(MAIN), 'settle 互斥防重复 resolve');
    });

    test('D6 blob URL 登记 + 退出收回（两退出路径共用 helper，接管 URL 不误收）', () => {
        assert.ok(MAIN.includes('compareBlobUrls.add(url)'), 'createObjectURL 后登记');
        assert.ok(/function main_compare_revoke_blob_urls\(\)/.test(MAIN), '收回 helper 存在');
        assert.ok(MAIN.includes('URL.revokeObjectURL(url)'), 'revoke 全部登记 URL');
        assert.ok(/function main_compare_exit_with_revoke\(\)/.test(MAIN), '退出公共封装存在');
        assert.ok(/result && result\.exited/.test(MAIN) && MAIN.includes('main_compare_revoke_blob_urls();'),
            '仅成功退出时收回');
        // 两条退出路径（工具栏按钮 / 退出控件）都经公共封装
        assert.ok(toggleBody.includes('main_compare_exit_with_revoke()'), 'main_toggle_compare 退出经公共封装');
        assert.ok(!MAIN.includes('compareExitBtn'), '退出按钮事件绑定已移除');
        // 成功加入 imageList 的 URL 即转交所有权：移出登记，退出收回跳过
        // （此前 restore_single 激活活动窗格图时的 delete(src) 已随主视图恢复
        // 权威化一并移除）
        assert.ok(MAIN.includes('compareBlobUrls.delete(url)'), '接管 URL 移出登记');
    });

    test('拖拽接线：create_sidebar_image_drag 惰性创建 + 幂等 attach + enter 分支调用', () => {
        assert.ok(MAIN.includes("from './modules/compare/compare-drag.js'"), '导入 compare-drag 模块');
        assert.ok(/function main_get_sidebar_image_drag\(\)/.test(MAIN), '惰性创建入口存在');
        assert.ok(MAIN.includes('sidebarImageDrag.attach();'), 'attach 幂等（创建即挂载）');
        assert.ok(/result\.entered[\s\S]*main_get_sidebar_image_drag\(\);/.test(toggleBody),
            'main_toggle_compare enter 成功分支调用（幂等 attach）');
        // 契约注入点齐备（getPaneElement 必须注入：缺省则拖拽悬停无落点遮罩高亮）
        for (const key of ['isEnabled:', 'getItems:', 'getPayload:', 'getDropRects:', 'getExcludeRect:', 'getPaneElement:', 'onDrop:']) {
            assert.ok(MAIN.includes(key), `拖拽契约注入缺 ${key}`);
        }
        assert.ok(MAIN.includes('.sidebar-image-item'), 'getItems 实时取侧边栏项（委托式，无需逐项重绑）');
    });

    test('click 抑制收口：main_update_image_selection 入口消费 consumeSuppressedClick', () => {
        assert.ok(MAIN.includes('sidebarImageDrag.consumeSuppressedClick()'), '抑制标志消费存在');
        const at = MAIN.indexOf('async function main_update_image_selection(');
        assert.ok(at >= 0, 'main_update_image_selection 存在');
        const head = MAIN.slice(at, at + 400);
        assert.ok(head.indexOf('consumeSuppressedClick') < head.indexOf('state.imageList.length'),
            '抑制消费在函数最开头（单一收口覆盖两处逐项绑定）');
    });

    test('侧边栏缩略图模板禁原生图片拖拽（draggable="false"，两处模板）', () => {
        const count = (MAIN.match(/class="sidebar-thumbnail"[^>]*draggable="false"/g) || []).length;
        assert.ok(count >= 2, `main_show_sidebar 与 main_update_sidebar_content 两处模板都应禁原生拖拽，实际 ${count} 处`);
    });
});

describe('main.js：退出回存接线契约（两窗格批注 → 相应图片）', () => {
    const IDX = read('src/modules/compare/index.js');
    const PANE = read('src/modules/compare/compare-pane.js');
    const toggleBody = (() => {
        const at = MAIN.indexOf('async function main_toggle_compare(');
        assert.ok(at >= 0, 'main_toggle_compare 存在');
        const end = MAIN.indexOf('\n}', at);
        return MAIN.slice(at, end > at ? end : at + 2000);
    })();

    test('回存纯函数模块已导入（compare-persist.js）', () => {
        assert.ok(MAIN.includes("from './modules/compare/compare-persist.js'"),
            'main.js 导入 resolve_pane_image_entry / merge_pane_strokes_record');
    });

    test('onExit 接两参：活动快照 + 两窗格快照（回存与恢复的数据源）', () => {
        assert.ok(MAIN.includes('onExit: (snapshot, paneSnapshots) => main_compare_restore_single(snapshot, paneSnapshots)'));
        assert.ok(IDX.includes('await onExit(snapshot, allSnapshots);'), 'manager.exit await 回存完成');
    });

    test('进入对照传 leftMeta；拖拽传 meta（快照可匹配回 imageList 条目）', () => {
        assert.ok(toggleBody.includes('manager.enter({ leftSrc, leftMeta })'),
            'enter 传 leftMeta（{ imageIndex, sourceId }）');
        assert.ok(MAIN.includes('sourceId: d.sourceId || null'), '拖拽 payload 带 sourceId');
        assert.ok(MAIN.includes('imageIndex: payload.index,'), 'onDrop 传 meta.imageIndex');
    });

    test('窗格 load_image 收 meta 并随 snapshot 带出 imageMeta', () => {
        assert.ok(/function load_image\(src, meta = null\)/.test(PANE), 'load_image 签名带 meta');
        assert.ok(/imageMeta: imageMeta \? Object\.assign\(\{\}, imageMeta\) : null/.test(PANE),
            'snapshot 带出 imageMeta');
        assert.ok(IDX.includes("panes[id].load_image(src, meta || null);"), 'load_pane_image 透传 meta');
        assert.ok(IDX.includes('panes.left.load_image(leftSrc, params.leftMeta || null);'), 'enter 透传 leftMeta');
    });

    test('文件选择器图片加入 imageList（可回存），blob 所有权转交后退出收回跳过', () => {
        // 分派器：Tauri 原生对话框优先，非 Tauri / 失败回退 input 方式
        const at = MAIN.indexOf('function main_compare_open_image(paneId)');
        assert.ok(at >= 0);
        const dispatch = MAIN.slice(at, MAIN.indexOf('\n}', at));
        assert.ok(dispatch.includes('if (window.__TAURI__)'), '按环境分派');
        assert.ok(dispatch.includes('main_compare_open_image_native(paneId)'), 'Tauri → 原生对话框');
        assert.ok(dispatch.includes('main_compare_open_image_via_input(paneId)'), '回退 input 方式');
        // 共用登记：探测宽高 → 建条目（sourceId）→ 侧边栏刷新
        const regAt = MAIN.indexOf('async function main_compare_register_picked_image(');
        assert.ok(regAt >= 0, '共用登记函数存在');
        const reg = MAIN.slice(regAt, MAIN.indexOf('\n}', regAt));
        assert.ok(reg.includes('state.imageList.push(imgData);'), '选中的图片加入侧边栏列表');
        assert.ok(reg.includes('sourceId: main_create_source_id(\'pic\')'), '新条目分配 sourceId');
        assert.ok(reg.includes('main_update_sidebar_content();'), '侧边栏即时刷新');
        // input 回退路径：blob 登记 → 所有权转交 → settle({src, meta})
        const inAt = MAIN.indexOf('function main_compare_open_image_via_input(');
        assert.ok(inAt >= 0);
        const inBody = MAIN.slice(inAt, inAt + 4000);
        assert.ok(inBody.includes('compareBlobUrls.add(url);'), 'blob URL 先登记');
        assert.ok(inBody.includes('compareBlobUrls.delete(url);'), '所有权转交 imageList（退出收回跳过）');
        assert.ok(inBody.includes('settle({ src: url, meta });'), '返回 { src, meta } 供窗格快照携带');
    });

    test('manager 退出不再依赖 confirmExit（两窗格批注回存，无丢失场景）', () => {
        assert.ok(!IDX.includes('confirmExit'), 'manager 不再调用/依赖 confirmExit');
        assert.ok(!MAIN.includes('confirmExit'), 'main.js 不再注入 confirmExit');
        assert.ok(IDX.includes('get needs_exit_confirmation() { return false; }'), 'needs_exit_confirmation 恒 false');
    });
});

describe('main.js：对照模式吸收全局入口（笔画回流防护）', () => {
    test('撤销：对照模式完全由管理器吸收，不得穿透到单图历史', () => {
        const at = MAIN.indexOf('async function main_handle_undo()');
        assert.ok(at >= 0);
        const body = MAIN.slice(at, MAIN.indexOf('\n}', at));
        // 守卫必须在 history_handle_undo 之前，且以 main_compare_active() 判断
        //（不能用 handle_undo() 返回值穿透：活动窗格无可撤销笔画时会误落单图历史）
        const guardAt = body.indexOf('if (main_compare_active())');
        const fallThroughAt = body.indexOf('history_handle_undo()');
        assert.ok(guardAt >= 0, 'main_handle_undo 有 main_compare_active 守卫');
        assert.ok(guardAt < fallThroughAt, '守卫在单图历史撤销之前');
        assert.ok(body.includes('compareManager.handle_undo();'), '对照撤销交给管理器');
    });

    test('橡皮清空滑块：对照模式路由到活动窗格，不落 main_delete_all_drawings', () => {
        const at = MAIN.indexOf("const clearSlider = document.getElementById('eraserClearSlider')");
        assert.ok(at >= 0, '清空滑块绑定存在');
        const body = MAIN.slice(at, at + 1600);
        const guardAt = body.indexOf('if (main_compare_active())');
        const deleteAt = body.indexOf('main_delete_all_drawings()');
        assert.ok(guardAt >= 0, '清空滑块有对照守卫');
        assert.ok(guardAt < deleteAt, '对照分支在 main_delete_all_drawings 之前');
        assert.ok(body.includes('compareManager.handle_clear();'), '对照清空交给管理器');
    });

    test('manager 提供 handle_clear（清空路由到活动窗格）', () => {
        const IDX = read('src/modules/compare/index.js');
        assert.ok(/function handle_clear\(\)/.test(IDX), 'handle_clear 存在');
        assert.ok(IDX.includes('pane.clear_strokes();'), '清空作用于活动窗格');
        assert.ok(IDX.includes('handle_clear,'), 'handle_clear 已导出');
    });

    test('落点遮罩是覆盖层（::after 高层级遮罩，窗格底色/outline 会被 wrapper 盖住）', () => {
        assert.ok(CSS.includes('.compare-pane-drop-target::after'), '遮罩用 ::after 覆盖层');
        const block = CSS.slice(CSS.indexOf('.compare-pane-drop-target::after'),
            CSS.indexOf('}', CSS.indexOf('.compare-pane-drop-target::after')));
        assert.ok(block.includes('z-index: 6'), '层级高于窗格内容（image z2/canvas z3/hint z5）');
        assert.ok(block.includes('pointer-events: none'), '遮罩不拦截落点事件');
        assert.ok(block.includes('position: absolute') && block.includes('inset: 0'), '覆盖整个窗格');
    });
});

describe('main.js：按图片编号严格隔离（回流防护）+ 每图缩放还原', () => {
    test('源记录还原用 Number.isFinite（canvasX/Y 恰为 0 的合法坐标不被 falsy 丢弃）', () => {
        const at = MAIN.indexOf('function main_load_source_data(');
        assert.ok(at >= 0);
        const body = MAIN.slice(at, MAIN.indexOf('\n}', at));
        assert.ok(body.includes('Number.isFinite(savedScale)'), 'scale 用 Number.isFinite 判定');
        assert.ok(body.includes('Number.isFinite(Number(data.canvasX))'), 'canvasX 用 Number.isFinite 判定');
        assert.ok(body.includes('Number.isFinite(Number(data.canvasY))'), 'canvasY 用 Number.isFinite 判定');
        assert.ok(!body.includes('data.canvasX ||'), '不得用 || 回退（0 是合法坐标）');
        assert.ok(body.includes('main_default_scale()'), 'scale 缺失时回退 main_default_scale');
    });

    test('点当前图片返回摄像头：不得置空 currentSourceId（防图片笔画泄漏进摄像头源）', () => {
        const at = MAIN.indexOf('if (index === state.currentImageIndex && state.currentImage)');
        assert.ok(at >= 0);
        const body = MAIN.slice(at, at + 1800);
        assert.ok(!body.includes('currentSourceId = null;'),
            '置空会落入首源接管分支（保留现有笔画）→ 图片批注泄漏进 record[cam]');
        assert.ok(body.includes("await main_update_source('cam');"), '走正常切换分支加载摄像头源记录');
    });

    test('删除图片同时删除其源记录（孤儿数据不残留）', () => {
        const at = MAIN.indexOf('function main_delete_image(index)');
        assert.ok(at >= 0);
        const body = MAIN.slice(at, at + 1400);
        assert.ok(body.includes('delete sourceDataStore[imgData.sourceId];'), '按 sourceId 删除源记录');
    });

    test('撤销按钮对照模式跟随活动窗格（onHistoryChange 注入 + 退出 finally 恢复）', () => {
        assert.ok(MAIN.includes('onHistoryChange: () => main_compare_update_undo_button()'),
            'manager 注入 onHistoryChange');
        assert.ok(MAIN.includes('function main_compare_update_undo_button()'));
        assert.ok(MAIN.includes('dom.btnUndo.disabled = !canUndo;'), '按钮状态=活动窗格 can_undo');
        const at = MAIN.indexOf('async function main_compare_restore_single(');
        const body = MAIN.slice(at, MAIN.indexOf('\n}', at));
        assert.ok(body.includes('} finally {'), 'restore_single 有 finally');
        assert.ok(body.includes('if (!main_compare_active()) main_update_history_button_status();'),
            '退出后按钮恢复单图历史状态');
    });

    test('pane/manager 历史变化通知链路（compare-pane → compare/index → main.js）', () => {
        const PANE = read('src/modules/compare/compare-pane.js');
        const IDX = read('src/modules/compare/index.js');
        assert.ok(PANE.includes('function _notify_history_change()'), 'pane 有通知助手');
        assert.ok((PANE.match(/_notify_history_change\(\);/g) || []).length >= 4,
            '加笔/撤销/重做/清空/换图均通知');
        assert.ok(IDX.includes('onHistoryChange,'), 'manager 透传给窗格');
        assert.ok(IDX.includes('try { onHistoryChange(); } catch'), '活动切换也通知');
    });
});

describe('导入/窗格选图：Tauri 原生对话框优先（WebView2 input[file] 抑制规避）', () => {
    const LIB_RS = read('src-tauri/src/lib.rs');
    const IMG_PROC = read('src-tauri/src/image_processing.rs');
    const CAPS = JSON.parse(read('src-tauri/capabilities/default.json'));

    test('原生对话框 IPC：plugin:dialog|open + options（camelCase multiple/filters）', () => {
        assert.ok(MAIN.includes("invoke('plugin:dialog|open', { options })"), 'dialog 插件命令经 invoke 调用');
        assert.ok(MAIN.includes('multiple: opts.multiple === true'), 'multiple 显式布尔');
        assert.ok(MAIN.includes('IMAGE_DIALOG_FILTERS'), '有图片过滤器常量');
    });

    test('Rust 侧 image_read_data_url 命令：魔数检测 MIME + base64 data URL + 大小上限', () => {
        assert.ok(LIB_RS.includes('image_read_data_url'), 'lib.rs 导入并注册命令');
        assert.ok(/invoke_handler\([\s\S]*?image_read_data_url,/.test(LIB_RS), '已登记进 invoke_handler');
        assert.ok(IMG_PROC.includes('#[tauri::command]') && IMG_PROC.includes('pub fn image_read_data_url'),
            '命令定义存在');
        assert.ok(IMG_PROC.includes('image_detect_mime'), '魔数检测 MIME');
        assert.ok(IMG_PROC.includes('MAX_IMAGE_SIZE'), '沿用 50MB 上限');
    });

    test('capabilities 已含 dialog:allow-open（插件命令授权）', () => {
        assert.ok(CAPS.permissions.includes('dialog:allow-open'), 'dialog:allow-open 权限在列');
    });

    test('main_load_image：Tauri 原生优先，取消/失败均有收口，回退 input 方式', () => {
        const at = MAIN.indexOf('async function main_load_image()');
        assert.ok(at >= 0);
        const body = MAIN.slice(at, MAIN.indexOf('\n}', at));
        assert.ok(body.includes('if (window.__TAURI__)'), '按环境分派');
        assert.ok(body.includes('main_open_native_file_dialog'), '原生对话框');
        assert.ok(body.includes('main_read_image_data_url'), '路径 → data URL');
        assert.ok(body.includes('main_import_images(items)'), '进入共享导入管线');
        assert.ok(body.includes("console.log('[导入] 用户取消')"), '取消有日志收口');
        assert.ok(body.includes('main_load_image_via_input()'), '非 Tauri/失败回退 input');
    });

    test('共享导入管线 main_import_images：错误边界 + 遮罩 finally 收回', () => {
        const at = MAIN.indexOf('async function main_import_images(items)');
        assert.ok(at >= 0);
        const body = MAIN.slice(at, MAIN.indexOf('\n}', at));
        assert.ok(body.includes('main_show_loading_overlay'), '多文件/大图有遮罩');
        assert.ok(body.includes('main_hide_loading_overlay();'), 'finally 收回遮罩');
        assert.ok(body.includes('main_show_error_dialog'), '错误对话框边界');
        // 只入库不自动打开：不切 currentImageIndex/currentSourceId、不清画布
        assert.ok(!body.includes('currentSourceId = newImgData.sourceId;'), '不重绑当前源');
        assert.ok(!body.includes('currentImageIndex = state.imageList.length - 1;'), '不切当前图');
        assert.ok(body.includes('main_update_sidebar_content();'), '刷新侧边栏列表');
    });

    test('input 回退路径保留（浏览器 dev / 原生失败）：挂载式 input + focus 取消兜底', () => {
        assert.ok(MAIN.includes('function main_load_image_via_input()'));
        assert.ok(MAIN.includes('function main_compare_open_image_via_input('));
        assert.ok((MAIN.match(/input\.style\.display = 'none';/g) || []).length >= 2, '两处挂载式 input');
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

describe('css：对照布局与活动高亮', () => {
    test('对照视图 / 窗格 / wrapper / 活动高亮样式存在', () => {
        assert.ok(CSS.includes('.compare-view'));
        assert.ok(CSS.includes('.compare-view.compare-hidden'));
        assert.ok(CSS.includes('.compare-pane {'));
        assert.ok(CSS.includes('.compare-pane-wrapper'));
        assert.ok(CSS.includes('.compare-pane.compare-pane-active'));
    });

    test('活动窗格高亮为短暂闪烁（非常驻）：动画驱动 + 末帧透明 + reduced-motion 关闭', () => {
        const at = CSS.indexOf('.compare-pane.compare-pane-active');
        assert.ok(at >= 0);
        const block = CSS.slice(at, CSS.indexOf('}', at));
        assert.ok(block.includes('animation: compare-pane-active-flash'), '类切换驱动闪烁动画');
        assert.ok(!block.includes('outline-color') && !block.includes('box-shadow'), '规则本体不得常驻描边/投影');
        assert.ok(CSS.includes('@keyframes compare-pane-active-flash'), 'keyframes 存在');
        const kfAt = CSS.indexOf('@keyframes compare-pane-active-flash');
        const kf = CSS.slice(kfAt, CSS.indexOf('\n}', kfAt));
        assert.ok(kf.includes('outline-color: transparent'), '首末帧透明（闪烁后不残留高亮）');
        assert.ok(kf.includes('var(--color-brand-accent)'), '闪烁色走品牌 token');
        assert.ok(/@media \(prefers-reduced-motion: reduce\)[\s\S]{0,160}?compare-pane-active/.test(CSS),
            'reduced-motion 下关闭闪烁');
    });

    test('分隔线：12px 热区 + 品牌色把手 + 悬停/拖动态（中性轨道精致化后契约不变）', () => {
        assert.ok(CSS.includes('.compare-divider {'));
        assert.ok(CSS.includes('.compare-divider-grip'));
        assert.ok(CSS.includes('col-resize'), '拖拽光标');
        assert.ok(CSS.includes('.compare-divider:hover .compare-divider-grip'));
        assert.ok(CSS.includes('.compare-divider.compare-divider-dragging'));
    });

    test('样式 token 一致性：对照区块无硬编码蓝/深色（跟随强调色与深浅模式）', () => {
        const start = CSS.indexOf('===== 双图对照（Compare） =====');
        const end = CSS.indexOf('===== 小黑板面板');
        assert.ok(start >= 0 && end > start, '对照区块可定位');
        const block = CSS.slice(start, end);
        assert.ok(!block.includes('rgba(59, 130, 246'), '不得硬编码品牌蓝');
        assert.ok(!block.includes('#3b82f6'), '不得硬编码品牌蓝 hex');
        assert.ok(!block.includes('rgba(26, 26, 26'), '浮层底色走 --blur-bg，不得硬编码深色');
        assert.ok(block.includes('--color-brand-accent-rgb'), '品牌色透明度走 accent-rgb token');
        assert.ok(block.includes('--blur-bg'), '毛玻璃底色走 --blur-bg（浅色/深色自适应）');
        assert.ok(block.includes('--tint-accent-'), '透明度走 tint token');
    });

    test('进入淡入：fade-start 起始帧 + opacity 过渡 + reduced-motion 禁用', () => {
        assert.ok(CSS.includes('.compare-view.compare-fade-start'), '淡入起始帧类');
        const viewBlock = CSS.slice(CSS.indexOf('.compare-view {'), CSS.indexOf('}', CSS.indexOf('.compare-view {')));
        assert.ok(viewBlock.includes('transition: opacity'), '视图容器 opacity 过渡');
        assert.ok(CSS.includes('prefers-reduced-motion'), 'reduced-motion 下禁用过渡');
        const DOM = read('src/modules/compare/compare-dom.js');
        assert.ok(DOM.includes('compare-fade-start'), 'set_visible 置/清淡入起始帧');
        assert.ok(/requestAnimationFrame/.test(DOM), 'rAF 后移除起始帧');
    });

    test('布局契约：pane 默认 flex 允许收缩，分隔线占 12px，内联 flexShrink 覆盖样式表', () => {
        const paneBlock = CSS.slice(CSS.indexOf('.compare-pane {'), CSS.indexOf('}', CSS.indexOf('.compare-pane {')));
        assert.ok(paneBlock.includes('flex: 1 1 50%'), '.compare-pane 默认 flex-shrink=1');
        const dividerBlock = CSS.slice(CSS.indexOf('.compare-divider {'), CSS.indexOf('}', CSS.indexOf('.compare-divider {')));
        assert.ok(dividerBlock.includes('flex: 0 0 12px'), '分隔线固定 12px 占位');
        // index.js 以 inline style 设置 flexBasis/flexGrow/flexShrink（inline 优先级高于样式表）
        const IDX = read('src/modules/compare/index.js');
        assert.ok(IDX.includes("el.style.flexShrink = '1'"), 'apply_ratio 显式允许收缩');
    });

    test('wrapper 使用 transform-origin 0 0（视图约定：CSS transform 独家承担平移/缩放）', () => {
        const block = CSS.slice(CSS.indexOf('.compare-pane-wrapper'), CSS.indexOf('}', CSS.indexOf('.compare-pane-wrapper')));
        assert.ok(block.includes('transform-origin: 0 0'));
    });

    test('空窗格隐藏 img（WebView2 加载失败破损图标不残留，与 hint 同一类驱动）', () => {
        const at = CSS.indexOf('.compare-pane:not(.compare-pane-has-image) .compare-pane-image {');
        assert.ok(at >= 0, '空窗格 img 隐藏规则存在');
        assert.ok(CSS.slice(at, at + 160).includes('display: none'),
            '无 has-image 类时 img 不渲染（杜绝 broken icon 挂屏）');
    });

    test('退出按钮样式已移除', () => {
        assert.ok(!CSS.includes('.compare-exit-btn'));
    });

    test('拖拽视觉反馈样式已落地（落点窗格高亮 + 拖影；compare-drag.js 契约类名）', () => {
        assert.ok(CSS.includes('.compare-pane-drop-target'), '落点窗格高亮类');
        assert.ok(CSS.includes('.compare-drag-ghost'), '拖影类');
    });
});