/**
 * renderMarkdown.js — 经典脚本（无 ESM export）通过源码隔离求值测试
 * 锁定转义行为与已知渲染缺陷（列表错配、#### 非标题、URL scheme 不过滤）。
 *
 * 注意：期望值中的 HTML 实体通过拼接构造，避免源码中出现实体字面量。
 */
import { test, describe } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';

const here = dirname(fileURLToPath(import.meta.url));
const src = readFileSync(join(here, '..', 'src', 'modules', 'renderMarkdown.js'), 'utf8');

// 经典脚本无 export：在隔离函数作用域内求值后取出内部函数
const { escapeHtml, renderInline, renderMarkdownSimple } =
    new Function(`${src}\n;return { escapeHtml, renderInline, renderMarkdownSimple };`)();

// HTML 实体字面量（拼接构造）
const A = '&';
const LT = A + 'lt;';
const GT = A + 'gt;';
const QUOT = A + 'quot;';
const AMP = A + 'amp;';

describe('escapeHtml', () => {
    test('转义 & < > " 四类字符', () => {
        assert.equal(escapeHtml('<script>alert(1)</script>'), LT + 'script' + GT + 'alert(1)' + LT + '/script' + GT);
        assert.equal(escapeHtml('a & b'), 'a ' + AMP + ' b');
        assert.equal(escapeHtml('"q"'), QUOT + 'q' + QUOT);
    });

    test('空值返回空串（不抛错）', () => {
        assert.equal(escapeHtml(''), '');
        assert.equal(escapeHtml(null), '');
        assert.equal(escapeHtml(undefined), '');
    });
});

describe('renderInline', () => {
    test('粗体 / 行内代码 / 链接', () => {
        assert.equal(renderInline('**加粗**'), '<strong>加粗</strong>');
        assert.equal(renderInline('`code`'), '<code>code</code>');
        assert.equal(renderInline('[官网](https://example.com)'), '<a href="https://example.com" target="_blank" rel="noopener">官网</a>');
    });

    test('先转义再渲染：HTML 注入被阻断', () => {
        const out = renderInline('<img src=x onerror=alert(1)>');
        assert.ok(!out.includes('<img'), '不得出现原始 img 标签');
        assert.ok(out.includes(LT + 'img src=x'), '应以转义形式保留');
    });

    test('引号转义防止属性逃逸', () => {
        const out = renderInline('" onload="alert(1)');
        assert.ok(!out.includes('"'), '引号必须被转义');
        assert.ok(out.includes(QUOT), '应以实体形式保留');
    });

    test('已知缺陷：data: URL scheme 未校验，原样进入 href', () => {
        const out = renderInline('[x](data:text/html;base64,PHNjcmlwdD4=)');
        assert.ok(out.startsWith('<a href="data:text/html;base64,'));
    });

    test('已知缺陷：javascript: 伪协议被非贪婪匹配截断后仍进入 href', () => {
        const out = renderInline('[y](javascript:alert(1))');
        assert.ok(out.includes('href="javascript:alert(1'), out);
    });

    test('普通文本原样（转义后）', () => {
        assert.equal(renderInline('普通文本'), '普通文本');
    });
});

describe('renderMarkdownSimple — 结构', () => {
    test('空输入返回占位段落', () => {
        assert.equal(renderMarkdownSimple(''), '<p class="changelog-empty">' + '暂无更新说明</p>');
        assert.equal(renderMarkdownSimple(null), '<p class="changelog-empty">' + '暂无更新说明</p>');
        assert.equal(renderMarkdownSimple(undefined), '<p class="changelog-empty">' + '暂无更新说明</p>');
    });

    test('# ~ ### 映射到 h3/h4', () => {
        assert.equal(renderMarkdownSimple('# 标题'), '<h3>标题</h3>\n');
        assert.equal(renderMarkdownSimple('## 标题'), '<h3>标题</h3>\n');
        assert.equal(renderMarkdownSimple('### 标题'), '<h4>标题</h4>\n');
    });

    test('已知缺陷：#### 四级标题降级为普通段落', () => {
        assert.equal(renderMarkdownSimple('#### 标题'), '<p>#### 标题</p>\n');
    });

    test('无序列表 - 与 *', () => {
        assert.equal(renderMarkdownSimple('- a\n- b'), '<ul>\n<li>a</li>\n<li>b</li>\n</ul>\n');
        assert.equal(renderMarkdownSimple('* a\n* b'), '<ul>\n<li>a</li>\n<li>b</li>\n</ul>\n');
    });

    test('有序列表 1. 与 1)', () => {
        assert.equal(renderMarkdownSimple('1. a\n2. b'), '<ol>\n<li>a</li>\n<li>b</li>\n</ol>\n');
        assert.equal(renderMarkdownSimple('1) a\n2) b'), '<ol>\n<li>a</li>\n<li>b</li>\n</ol>\n');
    });

    test('空行闭合列表', () => {
        assert.equal(renderMarkdownSimple('- a\n\n正文'), '<ul>\n<li>a</li>\n</ul>\n<p>正文</p>\n');
    });

    test('普通行输出为段落', () => {
        assert.equal(renderMarkdownSimple('正文'), '<p>正文</p>\n');
    });

    test('已知缺陷：ul→ol 切换时 ul 被 </ol> 闭合（错配标签）', () => {
        const out = renderMarkdownSimple('- a\n1. b');
        assert.equal(out, '<ul>\n<li>a</li>\n</ol>\n<ol>\n<li>b</li>\n</ol>\n');
    });

    test('已知缺陷：ol→ul 切换时 ol 被 </ul> 闭合（错配标签）', () => {
        const out = renderMarkdownSimple('1. a\n- b');
        assert.equal(out, '<ol>\n<li>a</li>\n</ul>\n<ul>\n<li>b</li>\n</ul>\n');
    });

    test('行内格式在标题/列表/段落中同样生效', () => {
        assert.equal(renderMarkdownSimple('# **粗标题**'), '<h3><strong>粗标题</strong></h3>\n');
        assert.equal(renderMarkdownSimple('- `代码`'), '<ul>\n<li><code>代码</code></li>\n</ul>\n');
    });

    test('行尾空白被裁剪（trimEnd）', () => {
        assert.equal(renderMarkdownSimple('正文   '), '<p>正文</p>\n');
    });

    test('列表后文件结束（无尾随空行）仍闭合', () => {
        const out = renderMarkdownSimple('- a\n- b');
        assert.ok(out.endsWith('</ul>\n'), out);
    });

    test('多行混合：标题 + 列表 + 段落', () => {
        const md = '# 更新说明\n\n- 修复 A\n- 新增 B\n\n详见文档';
        const out = renderMarkdownSimple(md);
        assert.ok(out.startsWith('<h3>更新说明</h3>\n'));
        assert.ok(out.includes('<ul>\n<li>修复 A</li>\n<li>新增 B</li>\n</ul>\n'));
        assert.ok(out.endsWith('<p>详见文档</p>\n'));
    });

    test('CRLF 行尾可处理', () => {
        assert.equal(renderMarkdownSimple('正文\r'), '<p>正文</p>\n');
    });

    test('XSS：整个 changelog 中的脚本/标签被转义', () => {
        const md = '# <script>alert(1)</script>\n- <img src=x onerror=alert(2)>';
        const out = renderMarkdownSimple(md);
        assert.ok(!out.includes('<script>'), '不得出现原始 script 开标签');
        assert.ok(!out.includes('<img'), '不得出现原始 img 开标签');
        assert.ok(out.includes(LT + 'script'), '应保留转义文本');
        assert.ok(out.includes(LT + 'img'), '应保留转义文本');
    });
});