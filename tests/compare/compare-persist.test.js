/**
 * 对照回存纯函数测试 —— 窗格快照 → imageList 条目 / sourceDataStore 记录
 * （退出对照时两窗格批注分别回存到相应图片的核心匹配/合并逻辑）
 */
import { test, describe } from 'node:test';
import assert from 'node:assert/strict';
import { resolve_pane_image_entry, merge_pane_strokes_record } from '../../src/modules/compare/compare-persist.js';

describe('resolve_pane_image_entry：快照 → imageList 条目匹配', () => {
    const list = [
        { full: 'blob:a', sourceId: 'pic-1' },
        { full: 'blob:b', sourceId: 'pic-2' },
        { full: 'blob:dup', sourceId: 'pic-3' },
        { full: 'blob:dup', sourceId: 'pic-4' },   // 同 src 第二条目（消歧用）
    ];

    test('按 imageSrc === entry.full 精确匹配', () => {
        const r = resolve_pane_image_entry(list, { imageSrc: 'blob:b' });
        assert.equal(r.index, 1);
        assert.equal(r.entry.sourceId, 'pic-2');
    });

    test('无 imageSrc（空窗格）→ null', () => {
        assert.equal(resolve_pane_image_entry(list, { imageSrc: null }), null);
        assert.equal(resolve_pane_image_entry(list, { imageSrc: '' }), null);
        assert.equal(resolve_pane_image_entry(list, null), null);
        assert.equal(resolve_pane_image_entry(list, {}), null);
    });

    test('src 匹配不到任何条目 → null（绝不写入 src 不一致的条目）', () => {
        assert.equal(resolve_pane_image_entry(list, { imageSrc: 'blob:missing' }), null);
        // meta 指向存在的条目但 src 不一致：不得误写
        const r = resolve_pane_image_entry(list, {
            imageSrc: 'blob:unknown',
            imageMeta: { imageIndex: 1, sourceId: 'pic-2' },
        });
        assert.equal(r, null);
    });

    test('同 src 多条目：imageMeta.sourceId 优先消歧', () => {
        const r = resolve_pane_image_entry(list, {
            imageSrc: 'blob:dup',
            imageMeta: { imageIndex: 2, sourceId: 'pic-4' },
        });
        assert.equal(r.index, 3);
        assert.equal(r.entry.sourceId, 'pic-4');
    });

    test('同 src 多条目：sourceId 不中时用 imageMeta.imageIndex 消歧', () => {
        const r = resolve_pane_image_entry(list, {
            imageSrc: 'blob:dup',
            imageMeta: { imageIndex: 2, sourceId: 'pic-nope' },
        });
        assert.equal(r.index, 2);
        assert.equal(r.entry.sourceId, 'pic-3');
    });

    test('同 src 多条目且 meta 缺失/无效 → 取第一个候选', () => {
        assert.equal(resolve_pane_image_entry(list, { imageSrc: 'blob:dup' }).index, 2);
        const r = resolve_pane_image_entry(list, {
            imageSrc: 'blob:dup',
            imageMeta: { imageIndex: -5, sourceId: null },
        });
        assert.equal(r.index, 2);
    });

    test('imageList 非数组/元素缺失 → null（防御）', () => {
        assert.equal(resolve_pane_image_entry(null, { imageSrc: 'blob:a' }), null);
        assert.equal(resolve_pane_image_entry([null, undefined], { imageSrc: 'blob:a' }), null);
    });

    test('不修改入参（imageList / snapshot 只读）', () => {
        const snap = { imageSrc: 'blob:b', imageMeta: { imageIndex: 1, sourceId: 'pic-2' }, strokes: [] };
        const snapJson = JSON.stringify(snap);
        const listJson = JSON.stringify(list);
        resolve_pane_image_entry(list, snap);
        assert.equal(JSON.stringify(snap), snapJson);
        assert.equal(JSON.stringify(list), listJson);
    });
});

describe('merge_pane_strokes_record：窗格笔迹合并进源记录', () => {
    const fallback = { scale: 0.5, canvasX: -960, canvasY: -540, baseImageURL: null };

    test('既有记录：保留视图字段，笔迹按「既有 + 窗格」顺序追加', () => {
        const existing = {
            scale: 1.25, canvasX: 10, canvasY: -20,
            strokeHistory: [{ type: 'draw', color: '#old' }],
            baseImageURL: 'blob:old',
            timestamp: 1,
        };
        const strokes = [{ type: 'draw', color: '#new' }];
        const r = merge_pane_strokes_record(existing, strokes, fallback);
        assert.equal(r.scale, 1.25, '既有 scale 保留（不被 fallback 覆盖）');
        assert.equal(r.canvasX, 10);
        assert.equal(r.canvasY, -20);
        assert.equal(r.baseImageURL, 'blob:old', '既有 baseImageURL 保留');
        assert.deepEqual(r.strokeHistory, [
            { type: 'draw', color: '#old' },
            { type: 'draw', color: '#new' },
        ]);
        assert.ok(r.timestamp > 1, 'timestamp 更新');
    });

    test('既有记录为 null（该源从未保存）：用 fallback 默认值 + 窗格笔迹', () => {
        const strokes = [{ type: 'draw', color: '#a' }];
        const r = merge_pane_strokes_record(null, strokes, fallback);
        assert.equal(r.scale, 0.5);
        assert.equal(r.canvasX, -960);
        assert.equal(r.canvasY, -540);
        assert.equal(r.baseImageURL, null);
        assert.deepEqual(r.strokeHistory, strokes);
    });

    test('seeded=true（窗格已播种既有笔迹）：strokeHistory 用快照全量列表替换', () => {
        const existing = {
            scale: 1.25, canvasX: 10, canvasY: -20,
            strokeHistory: [{ type: 'draw', color: '#old1' }, { type: 'draw', color: '#old2' }],
            baseImageURL: 'blob:old',
            timestamp: 1,
        };
        // 窗格快照 = 播种的旧笔迹 + 新增笔迹的全量列表
        const strokes = [{ type: 'draw', color: '#old1' }, { type: 'draw', color: '#old2' }, { type: 'draw', color: '#new' }];
        const r = merge_pane_strokes_record(existing, strokes, fallback, true);
        assert.deepEqual(r.strokeHistory, strokes, '替换：不做拼接，避免旧笔迹重复');
        assert.notEqual(r.strokeHistory, strokes, '返回新数组');
        assert.equal(r.scale, 1.25, '视图字段语义不变');
    });

    test('seeded=false（默认）：保持追加语义', () => {
        const existing = { strokeHistory: [{ type: 'draw', color: '#old' }] };
        const r = merge_pane_strokes_record(existing, [{ type: 'draw', color: '#new' }], fallback);
        assert.equal(r.strokeHistory.length, 2);
        assert.equal(r.strokeHistory[0].color, '#old');
    });

    test('不修改入参：existing / strokes / 返回的 strokeHistory 都是新数组语义', () => {
        const existing = { scale: 1, strokeHistory: [{ type: 'draw', color: '#old' }] };
        const existingJson = JSON.stringify(existing);
        const strokes = [{ type: 'draw', color: '#new' }];
        const strokesJson = JSON.stringify(strokes);
        const r = merge_pane_strokes_record(existing, strokes, fallback);
        assert.notEqual(r.strokeHistory, existing.strokeHistory, '返回新数组（不共享引用）');
        assert.equal(existing.strokeHistory.length, 1, '既有数组未被改写');
        assert.equal(JSON.stringify(existing), existingJson);
        assert.equal(JSON.stringify(strokes), strokesJson);
        // 元素保持原引用（深拷贝由 main.js 负责）
        assert.equal(r.strokeHistory[0], existing.strokeHistory[0]);
        assert.equal(r.strokeHistory[1], strokes[0]);
    });

    test('空笔迹 / 非数组笔迹：只保留既有笔迹（回存幂等安全）', () => {
        const existing = { scale: 2, strokeHistory: [{ type: 'draw', color: '#old' }] };
        assert.equal(merge_pane_strokes_record(existing, [], fallback).strokeHistory.length, 1);
        assert.equal(merge_pane_strokes_record(existing, null, fallback).strokeHistory.length, 1);
        assert.equal(merge_pane_strokes_record(existing, undefined, fallback).strokeHistory.length, 1);
    });

    test('既有记录字段非法（NaN/缺字段）：回退 fallback，不产生 NaN', () => {
        const existing = { scale: 'x', canvasX: NaN, strokeHistory: 'nope' };
        const r = merge_pane_strokes_record(existing, [{ type: 'draw' }], fallback);
        assert.equal(r.scale, 0.5);
        assert.equal(r.canvasX, -960);
        assert.equal(r.canvasY, -540);
        assert.deepEqual(r.strokeHistory, [{ type: 'draw' }]);
    });

    test('同一图片两窗格顺序合并：第二次以第一次结果为基底', () => {
        const leftStrokes = [{ type: 'draw', color: '#left' }];
        const rightStrokes = [{ type: 'draw', color: '#right' }];
        const first = merge_pane_strokes_record(null, leftStrokes, fallback);
        const second = merge_pane_strokes_record(first, rightStrokes, fallback);
        assert.deepEqual(second.strokeHistory.map((s) => s.color), ['#left', '#right']);
    });
});
