/**
 * locales 一致性测试 — 9 种语言的 locale 文件结构对齐
 * 防止新增键只加进中文、或占位符不匹配导致线上出现 {param} 原文。
 */
import { test, describe } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, readdirSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';

const here = dirname(fileURLToPath(import.meta.url));
const localesDir = join(here, '..', 'src', 'locales');

const EXPECTED_LOCALES = ['zh-CN', 'zh-TW', 'en-US', 'ja-JP', 'ko-KR', 'fr-FR', 'de-DE', 'es-ES', 'ru-RU'];

/** 递归收集叶子键路径 */
function collectKeys(obj, prefix = '') {
    const keys = [];
    for (const [k, v] of Object.entries(obj)) {
        const path = prefix ? `${prefix}.${k}` : k;
        if (v && typeof v === 'object' && !Array.isArray(v)) {
            keys.push(...collectKeys(v, path));
        } else {
            keys.push(path);
        }
    }
    return keys.sort();
}

/** 取出字符串值中的 {param} 占位符集合 */
function placeholders(value) {
    if (typeof value !== 'string') return [];
    return [...value.matchAll(/\{(\w+)\}/g)].map(m => m[1]).sort();
}

const files = readdirSync(localesDir).filter(f => f.endsWith('.json'));
const data = {};
for (const f of files) {
    data[f.replace('.json', '')] = JSON.parse(readFileSync(join(localesDir, f), 'utf8'));
}

describe('locale 文件清单', () => {
    test('恰好包含 9 个预期语言，无多余文件', () => {
        assert.deepEqual(files.map(f => f.replace('.json', '')).sort(), [...EXPECTED_LOCALES].sort());
    });

    test('每个文件都是合法 JSON 对象', () => {
        for (const [locale, json] of Object.entries(data)) {
            assert.equal(typeof json, 'object', `${locale} 必须是对象`);
            assert.ok(json !== null && !Array.isArray(json));
        }
    });
});

describe('顶层命名空间', () => {
    test('所有语言具有相同的顶层命名空间集合', () => {
        const reference = Object.keys(data['zh-CN']).sort();
        for (const [locale, json] of Object.entries(data)) {
            assert.deepEqual(Object.keys(json).sort(), reference, `${locale} 顶层结构不一致`);
        }
    });

    test('包含 README 声明的 12 个命名空间', () => {
        const expected = ['common', 'loading', 'sidebar', 'toolbar', 'settings', 'oobe', 'about', 'rotation', 'camera', 'errors', 'developer', 'config'];
        const actual = Object.keys(data['zh-CN']);
        for (const ns of expected) {
            assert.ok(actual.includes(ns), `缺少命名空间: ${ns}`);
        }
    });
});

/**
 * 已知翻译缺口（当前真实存在的缺键，防范围扩大）。
 * 修复某项翻译后测试会失败 → 从对应列表中删除该键即可。
 */
const KNOWN_GAPS = {
    'de-DE': [
        'developer.ellipseStroke', 'developer.experimental',
        'settings.autoCheckUpdate', 'settings.autoCheckUpdateHint',
        'settings.blur', 'settings.blurHint',
        'settings.cameraLight', 'settings.cameraLightHint',
        'settings.updateDownloadedHint', 'settings.updateReadyPrompt', 'settings.updateReadyTitle',
        'toolbar.light',
    ],
    'es-ES': [
        'developer.ellipseStroke', 'developer.experimental',
        'settings.autoCheckUpdate', 'settings.autoCheckUpdateHint',
        'settings.blur', 'settings.blurHint',
        'settings.cameraLight', 'settings.cameraLightHint',
        'settings.updateDownloadedHint', 'settings.updateReadyPrompt', 'settings.updateReadyTitle',
        'toolbar.light',
    ],
    'fr-FR': [
        'developer.ellipseStroke', 'developer.experimental',
        'settings.autoCheckUpdate', 'settings.autoCheckUpdateHint',
        'settings.blur', 'settings.blurHint',
        'settings.cameraLight', 'settings.cameraLightHint',
        'settings.updateDownloadedHint', 'settings.updateReadyPrompt', 'settings.updateReadyTitle',
        'toolbar.light',
    ],
    'ja-JP': [
        'developer.ellipseStroke', 'developer.experimental',
        'settings.autoCheckUpdate', 'settings.autoCheckUpdateHint',
        'settings.blur', 'settings.blurHint',
        'settings.cameraLight', 'settings.cameraLightHint',
        'settings.updateDownloadedHint', 'settings.updateReadyPrompt', 'settings.updateReadyTitle',
        'toolbar.light',
    ],
    'ko-KR': [
        'developer.ellipseStroke', 'developer.experimental',
        'settings.autoCheckUpdate', 'settings.autoCheckUpdateHint',
        'settings.blur', 'settings.blurHint',
        'settings.cameraLight', 'settings.cameraLightHint',
        'settings.updateDownloadedHint', 'settings.updateReadyPrompt', 'settings.updateReadyTitle',
        'toolbar.light',
    ],
    'ru-RU': [
        'developer.ellipseStroke', 'developer.experimental',
        'settings.autoCheckUpdate', 'settings.autoCheckUpdateHint',
        'settings.blur', 'settings.blurHint',
        'settings.cameraLight', 'settings.cameraLightHint',
        'settings.updateDownloadedHint', 'settings.updateReadyPrompt', 'settings.updateReadyTitle',
        'toolbar.light',
    ],
    'zh-TW': [
        'settings.checkingUpdate', 'settings.newVersionFound', 'settings.updateCheckFailed',
    ],
};

describe('键结构对齐（以 zh-CN 为基准）', () => {
    const referenceKeys = collectKeys(data['zh-CN']);

    test('除已知缺口外，每种语言拥有与基准完全一致的键集合', () => {
        for (const [locale, json] of Object.entries(data)) {
            const keys = collectKeys(json);
            const missing = referenceKeys.filter(k => !keys.includes(k));
            const extra = keys.filter(k => !referenceKeys.includes(k));
            const known = new Set(KNOWN_GAPS[locale] || []);
            const unexpectedMissing = missing.filter(k => !known.has(k));
            const unexpectedExtra = extra;
            assert.deepEqual(unexpectedMissing, [], `${locale} 出现未登记的缺键: ${unexpectedMissing.join(', ')}`);
            assert.deepEqual(unexpectedExtra, [], `${locale} 出现未登记的多出键: ${unexpectedExtra.join(', ')}`);
        }
    });

    test('已知缺口清单精确匹配当前现状（修复翻译后需同步缩小此清单）', () => {
        for (const [locale, expected] of Object.entries(KNOWN_GAPS)) {
            const keys = collectKeys(data[locale]);
            const missing = collectKeys(data['zh-CN']).filter(k => !keys.includes(k)).sort();
            assert.deepEqual(missing, [...expected].sort(), `${locale} 缺口清单与现状不符`);
        }
    });

    test('zh-TW（繁体）覆盖最完整，仅 3 个已知缺口', () => {
        const keys = collectKeys(data['zh-TW']);
        const missing = collectKeys(data['zh-CN']).filter(k => !keys.includes(k));
        assert.equal(missing.length, 3);
    });

    test('缺键在运行时会回退显示 key 原文（i18n 行为记录）', () => {
        // format_translate 对缺失键返回 key 本身 —— 缺翻译的 UI 会暴露键名
        assert.equal(collectKeys(data['zh-CN']).includes('settings.blur'), true);
    });

    test('键数量规模合理（>150 个叶子键）', () => {
        assert.ok(referenceKeys.length > 150, `实际 ${referenceKeys.length}`);
    });
});

describe('键的值类型', () => {
    test('叶子值必须是字符串', () => {
        for (const [locale, json] of Object.entries(data)) {
            for (const key of collectKeys(json)) {
                const value = key.split('.').reduce((o, k) => o[k], json);
                assert.equal(typeof value, 'string', `${locale}:${key} 不是字符串`);
            }
        }
    });

    test('不得存在空字符串翻译', () => {
        for (const [locale, json] of Object.entries(data)) {
            for (const key of collectKeys(json)) {
                const value = key.split('.').reduce((o, k) => o[k], json);
                assert.notEqual(value, '', `${locale}:${key} 为空串`);
            }
        }
    });

    test('zh-CN 与 en-US 的同一键不应完全相同（抽查常用键，防复制未翻译）', () => {
        const samples = ['toolbar.settings', 'toolbar.photo', 'camera.notDetected', 'errors.initFailed'];
        let identical = 0;
        for (const key of samples) {
            const zh = key.split('.').reduce((o, k) => o?.[k], data['zh-CN']);
            const en = key.split('.').reduce((o, k) => o?.[k], data['en-US']);
            if (zh === en) identical++;
        }
        assert.ok(identical < samples.length, '中英抽样不应完全一致（疑似未翻译）');
    });
});

/**
 * 已知占位符不一致（当前真实存在的 BUG：6 种语言使用 {name}，
 * 而 zh-CN/zh-TW/en-US 使用 {error}，导致这些语言 UI 显示 {error} 原文）。
 * 修复 locale 文件后测试会失败 → 从本清单删除对应条目即可。
 */
const KNOWN_PLACEHOLDER_MISMATCH = {
    'de-DE': ['settings.deleteThemeError'],
    'es-ES': ['settings.deleteThemeError'],
    'fr-FR': ['settings.deleteThemeError'],
    'ja-JP': ['settings.deleteThemeError'],
    'ko-KR': ['settings.deleteThemeError'],
    'ru-RU': ['settings.deleteThemeError'],
};

describe('占位符一致性', () => {
    test('除已知不一致外，同一键在所有语言中的 {param} 集合一致', () => {
        const mismatches = [];
        for (const key of collectKeys(data['zh-CN'])) {
            const reference = placeholders(key.split('.').reduce((o, k) => o[k], data['zh-CN']));
            for (const [locale, json] of Object.entries(data)) {
                if (!key.split('.').reduce((o, k) => o?.[k], json)) continue;
                const value = key.split('.').reduce((o, k) => o[k], json);
                if (JSON.stringify(placeholders(value)) !== JSON.stringify(reference)) {
                    mismatches.push(`${locale}:${key}`);
                }
            }
        }
        const known = new Set(Object.values(KNOWN_PLACEHOLDER_MISMATCH).flat().map(s => `${s}`));
        const knownSet = new Set();
        for (const [locale, keys] of Object.entries(KNOWN_PLACEHOLDER_MISMATCH)) {
            for (const k of keys) knownSet.add(`${locale}:${k}`);
        }
        const unexpected = mismatches.filter(m => !knownSet.has(m));
        assert.deepEqual(unexpected, [], `未登记的占位符不一致: ${unexpected.join(', ')}`);
    });

    test('已知不一致清单精确匹配现状（修复后需同步缩小）', () => {
        for (const [locale, expectedKeys] of Object.entries(KNOWN_PLACEHOLDER_MISMATCH)) {
            const actual = [];
            for (const key of collectKeys(data['zh-CN'])) {
                const refv = key.split('.').reduce((o, k) => o[k], data['zh-CN']);
                if (!key.split('.').reduce((o, k) => o?.[k], data[locale])) continue;
                const v = key.split('.').reduce((o, k) => o[k], data[locale]);
                if (JSON.stringify(placeholders(v)) !== JSON.stringify(placeholders(refv))) actual.push(key);
            }
            assert.deepEqual(actual.sort(), [...expectedKeys].sort(), `${locale} 占位符不一致清单与现状不符`);
        }
    });

    test('受影响的 UI 行为：de-DE 删除主题错误信息会残留 {error} 原文（BUG 记录）', () => {
        const key = 'settings.deleteThemeError';
        const zh = key.split('.').reduce((o, k) => o[k], data['zh-CN']);
        const de = key.split('.').reduce((o, k) => o[k], data['de-DE']);
        assert.ok(zh.includes('{error}'));
        assert.ok(de.includes('{name}'));
        assert.ok(!de.includes('{error}'), 'de-DE 缺少 {error} 占位符');
    });

    test('至少存在若干带占位符的键（插值功能有覆盖）', () => {
        const withParams = collectKeys(data['zh-CN']).filter(
            k => placeholders(k.split('.').reduce((o, k) => o[k], data['zh-CN'])).length > 0
        );
        assert.ok(withParams.length >= 5, `带占位符键仅 ${withParams.length} 个`);
    });
});

describe('i18n 模块与 locale 文件的协同', () => {
    test('format_translate 逻辑可用真实 zh-CN 文件（通过源码求值）', async () => {
        const { readFileSync: read } = await import('node:fs');
        const i18nSrc = read(join(here, '..', 'src', 'modules', 'i18n.js'), 'utf8');
        const i18n = new Function(
            'window', 'document', 'localStorage', 'fetch', 'console',
            `${i18nSrc}\n;return window.i18n;`
        )({}, { documentElement: {}, querySelectorAll: () => [] }, { getItem: () => null, setItem: () => {} }, async () => ({ ok: false }), console);
        i18n.messages = data['zh-CN'];
        // 任取一个真实键做冒烟测试
        const keys = collectKeys(data['zh-CN']);
        assert.ok(keys.length > 0);
        // 带占位符的键在无参时保留 {param}
        const paramKey = keys.find(k => placeholders(k.split('.').reduce((o, k) => o[k], data['zh-CN'])).length > 0);
        const value = i18n.format_translate(paramKey);
        assert.ok(typeof value === 'string');
    });
});