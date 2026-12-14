/**
 * 批注渲染后端默认值一致性测试（canvas2d → webgpu 默认切换）
 *
 * 覆盖：
 *  - annotation_backend_resolve：settings.js 私有函数的归一语义（源码提取求值，
 *    因为该函数无 export，直接 ESM import 取不到句柄 —— 与 wgpu-integration.test.js
 *    对 settings.js 其余函数的做法一致）；
 *  - Rust 侧 config_fetch_default 的 `"annotationBackend": "webgpu"`（读源文件断言）；
 *  - 前端 main.js DRAW_CONFIG 的 `annotationBackend: 'webgpu'`（读源文件断言）；
 *  - 9 个 locale 的 webgpuAnnotationCanvas2dHint / webgpuAnnotationHint 双键齐全。
 */
import { test, describe } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, readdirSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';

const here = dirname(fileURLToPath(import.meta.url));
const repoRoot = join(here, '..', '..');
const read = (rel) => readFileSync(join(repoRoot, rel), 'utf8');

const EXPECTED_LOCALES = ['zh-CN', 'zh-TW', 'en-US', 'ja-JP', 'ko-KR', 'fr-FR', 'de-DE', 'es-ES', 'ru-RU'];

// ==================== annotation_backend_resolve ====================

/**
 * settings.js 的 annotation_backend_resolve 为模块私有函数（无 export）：
 * 直接从 ESM import 只能得到空命名空间，故按标记注释提取源码片段求值。
 * （settings.js 顶层有 DOMContentLoaded 监听，浏览器桩基建可用于完整 import，
 *   但取不到函数句柄；提取法只求值目标片段，不引入任何副作用。）
 */
const settingsSrc = read('src/settings.js');

function extractResolve() {
    const startMarker = '// ---------- 批注渲染后端默认值解析 ---------- 开始';
    const endMarker = '// ---------- 批注渲染后端默认值解析 ---------- 结束';
    const i = settingsSrc.indexOf(startMarker);
    assert.ok(i >= 0, `settings.js 缺少标记：${startMarker}`);
    const j = settingsSrc.indexOf(endMarker, i);
    assert.ok(j >= 0, `settings.js 缺少标记：${endMarker}`);
    // 片段以注释行开头，可直接作为语句求值
    return settingsSrc.slice(i, j + endMarker.length);
}

const RESOLVE_SRC = extractResolve();
const annotation_backend_resolve = new Function(`${RESOLVE_SRC}\n;return annotation_backend_resolve;`)();

describe('annotation_backend_resolve — 归一语义', () => {
    test('函数存在且可调用', () => {
        assert.equal(typeof annotation_backend_resolve, 'function');
    });

    test("显式 'canvas2d' / 'webgpu' 原样保留（用户主动选择）", () => {
        assert.equal(annotation_backend_resolve('canvas2d'), 'canvas2d');
        assert.equal(annotation_backend_resolve('webgpu'), 'webgpu');
    });

    test("无键 / null / 空串 / 非字符串 → 新默认 'webgpu'（无键 ≠ canvas2d）", () => {
        for (const value of [undefined, null, '', 'auto', 'canvas', 'CANVAS2D', 'WebGPU', 0, 1, {}, [], true, false]) {
            assert.equal(annotation_backend_resolve(value), 'webgpu', `输入 ${JSON.stringify(value)} 应归一为 webgpu`);
        }
    });

    test('返回值恒为 canonical 二者之一', () => {
        const inputs = [undefined, null, '', 'canvas2d', 'webgpu', 'auto', 42];
        for (const value of inputs) {
            assert.ok(['webgpu', 'canvas2d'].includes(annotation_backend_resolve(value)));
        }
    });

    test('Canvas2D 一键回退路径保留：显式 canvas2d 不会被误归一', () => {
        // 回退路径的前提：解析层不得把显式 canvas2d 改写成 webgpu
        assert.notEqual(annotation_backend_resolve('canvas2d'), 'webgpu');
    });

    test('源码片段确实包含归一逻辑而非桩', () => {
        assert.match(RESOLVE_SRC, /function annotation_backend_resolve/);
        assert.match(RESOLVE_SRC, /return 'webgpu'/);
        assert.match(RESOLVE_SRC, /return value/);
    });
});

// ==================== Rust config_fetch_default ====================

describe('config_fetch_default — Rust 侧默认值', () => {
    const libRs = read('src-tauri/src/lib.rs');

    test('含 `"annotationBackend": "webgpu"`', () => {
        assert.match(libRs, /"annotationBackend":\s*"webgpu"/);
    });

    test('默认值位于 config_fetch_default 内（而非别处）', () => {
        const fnIdx = libRs.indexOf('fn config_fetch_default()');
        assert.ok(fnIdx >= 0, 'config_fetch_default 未找到');
        const nextFn = libRs.indexOf('\nfn ', fnIdx + 1);
        const fnBody = libRs.slice(fnIdx, nextFn === -1 ? undefined : nextFn);
        assert.match(fnBody, /"annotationBackend":\s*"webgpu"/);
    });

    test('不再含 canvas2d 作为默认值', () => {
        assert.doesNotMatch(libRs, /"annotationBackend":\s*"canvas2d"/);
    });
});

// ==================== main.js DRAW_CONFIG ====================

describe('DRAW_CONFIG — 前端渲染后端默认值', () => {
    const mainSrc = read('src/main.js');

    test("DRAW_CONFIG 内 annotationBackend 默认为 'webgpu'", () => {
        const start = mainSrc.indexOf('const DRAW_CONFIG = {');
        assert.ok(start >= 0, 'DRAW_CONFIG 未找到');
        const lit = mainSrc.slice(start, mainSrc.indexOf('};', start));
        assert.match(lit, /annotationBackend:\s*'webgpu'/);
    });

    test('DRAW_CONFIG 不含 canvas2d 默认值残留', () => {
        const start = mainSrc.indexOf('const DRAW_CONFIG = {');
        const lit = mainSrc.slice(start, mainSrc.indexOf('};', start));
        assert.doesNotMatch(lit, /annotationBackend:\s*'canvas2d'/);
    });

    test('行尾注释说明 webgpu 为默认且 Canvas2D 作回退', () => {
        const line = mainSrc.split(/\r?\n/).find((l) => /annotationBackend:\s*'webgpu'/.test(l));
        assert.ok(line && line.includes('webgpu'), '注释应提及 webgpu');
        assert.ok(line && line.includes('Canvas2D'), '注释应提及 Canvas2D 回退');
        assert.ok(line && line.includes('回退'), '注释应说明回退语义');
    });
});

// ==================== locale 键完整性 ====================

describe('locale — WebGPU 批注提示键', () => {
    test('9 个语言文件均含 webgpuAnnotationCanvas2dHint 与 webgpuAnnotationHint', () => {
        for (const locale of EXPECTED_LOCALES) {
            const json = JSON.parse(read(join('src', 'locales', `${locale}.json`)));
            for (const key of ['webgpuAnnotationCanvas2dHint', 'webgpuAnnotationHint']) {
                const value = json.settings[key];
                assert.equal(typeof value, 'string', `${locale}:settings.${key} 不是字符串`);
                assert.ok(value.length > 0, `${locale}:settings.${key} 为空串`);
                assert.deepEqual(
                    [...value.matchAll(/\{(\w+)\}/g)].map((m) => m[1]), [],
                    `${locale}:settings.${key} 不得含 {} 占位符`,
                );
            }
        }
    });

    test('三个补齐语言的 Canvas2D 提示为非空且已本地化（不同于键名）', () => {
        for (const locale of ['en-US', 'zh-TW', 'ru-RU']) {
            const json = JSON.parse(read(join('src', 'locales', `${locale}.json`)));
            const value = json.settings.webgpuAnnotationCanvas2dHint;
            assert.ok(value && value !== 'webgpuAnnotationCanvas2dHint', `${locale} 提示应为实际译文`);
        }
    });

    test('恰好 9 个 locale 文件，无多余文件', () => {
        const files = readdirSync(join(repoRoot, 'src', 'locales')).filter((f) => f.endsWith('.json'));
        assert.deepEqual(files.map((f) => f.replace('.json', '')).sort(), [...EXPECTED_LOCALES].sort());
    });
});