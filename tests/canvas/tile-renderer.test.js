/**
 * canvas/tile-renderer.js — 瓦片网格几何 / DPR / 脏矩形单元测试
 *
 * tile-renderer.js 无 ESM export，仅挂载 window.tileRenderer / window.TileRenderer。
 * 本测试覆盖纯几何与 DPR 计算，不触碰 DOM。
 */
import { test, describe, beforeEach } from 'node:test';
import assert from 'node:assert/strict';
import { installRafQueue } from '../helpers/env.js';
import '../helpers/browser-prelude.js'; // 必须早于 tile-renderer 安装 window
import '../../src/modules/canvas/tile-renderer.js';

const raf = installRafQueue();

const TileRenderer = globalThis.window.TileRenderer;

const CFG = {
    canvasW: 1920, canvasH: 1080,
    dpr: 2, baseDpr: 2, dprMin: 1, dprMax: 4, dprStep: 0.5,
    dynamicDprEnabled: true,
};

function setConfig(overrides = {}) {
    globalThis.window.DRAW_CONFIG = { ...CFG, ...overrides };
}

/** 默认可见区域：整个画布 */
function makeRenderer(options = {}, visibleRect = { x: 0, y: 0, width: CFG.canvasW, height: CFG.canvasH }) {
    return new TileRenderer({
        canvasW: options.canvasW ?? CFG.canvasW,
        canvasH: options.canvasH ?? CFG.canvasH,
        getVisibleRect: () => visibleRect,
    });
}

beforeEach(() => {
    setConfig();
    raf.reset();
    globalThis.window.state = { strokeHistory: [], baseImageObj: null, baseImageLoadId: 0 };
});

describe('瓦片网格几何', () => {
    test('4×4 网格：1920×1080 → 480×270', () => {
        const tr = makeRenderer();
        assert.deepEqual(tr.get_tile_dimensions(), { w: 480, h: 270 });
    });

    test('非整除尺寸向上取整（ceil）', () => {
        const tr = makeRenderer({ canvasW: 1000, canvasH: 700 });
        assert.deepEqual(tr.get_tile_dimensions(), { w: 250, h: 175 });
        const tr2 = makeRenderer({ canvasW: 999, canvasH: 999 });
        assert.deepEqual(tr2.get_tile_dimensions(), { w: 250, h: 250 });
    });

    test('极端小画布下限为 1px 瓦片', () => {
        const tr = makeRenderer({ canvasW: 1, canvasH: 1 });
        assert.deepEqual(tr.get_tile_dimensions(), { w: 1, h: 1 });
    });

    test('零/非法画布尺寸兜底为 1（防 NaN）', () => {
        const tr = makeRenderer({ canvasW: 0, canvasH: 0 });
        const dims = tr.get_tile_dimensions();
        assert.ok(dims.w >= 1 && dims.h >= 1);
    });

    test('tile_key 格式 col_row', () => {
        const tr = makeRenderer();
        assert.equal(tr.tile_key(0, 0), '0_0');
        assert.equal(tr.tile_key(3, 2), '3_2');
        assert.equal(tr.tile_key(2, 3), '2_3');
    });

    test('get_tile_rect：常规行列', () => {
        const tr = makeRenderer();
        const r = tr.get_tile_rect(1, 2);
        assert.deepEqual(r, { x: 480, y: 540, width: 480, height: 270 });
    });

    test('get_tile_rect：右下角瓦片被钳制，网格不超出画布', () => {
        const tr = makeRenderer({ canvasW: 1000, canvasH: 700 });
        const dims = tr.get_tile_dimensions(); // 250×175
        const r = tr.get_tile_rect(3, 3);
        assert.equal(r.x, 750);
        assert.equal(r.y, 525);
        assert.equal(r.width, 250);  // min(250, 1000-750)
        assert.equal(r.height, 175); // min(175, 700-525)
    });

    test('非整除画布的末行列都被钳制且总量守恒', () => {
        const tr = makeRenderer({ canvasW: 999, canvasH: 999 });
        const dims = tr.get_tile_dimensions(); // 250×250
        const totalW = [0, 1, 2, 3].reduce((s, c) => s + tr.get_tile_rect(c, 0).width, 0);
        const totalH = [0, 1, 2, 3].reduce((s, r) => s + tr.get_tile_rect(0, r).height, 0);
        assert.equal(totalW, 999);
        assert.equal(totalH, 999);
    });

    test('16 个 tileInfos 覆盖全部行列', () => {
        const tr = makeRenderer();
        assert.equal(tr.tileInfos.length, 16);
        assert.deepEqual(
            tr.tileInfos.map(i => i.key).sort(),
            ['0_0', '0_1', '0_2', '0_3', '1_0', '1_1', '1_2', '1_3',
                '2_0', '2_1', '2_2', '2_3', '3_0', '3_1', '3_2', '3_3'].sort()
        );
    });

    test('未初始化瓦片（无 ctx/rect）：rebuild_tile 与 add_stroke 安全跳过', () => {
        // WebGPU 批注模式：init.js 跳过 init_tiles，tileInfos 有条目但无表面。
        // 旧实现 ctx.save()/rect.x 直接抛 TypeError（首个批注笔画被中断）。
        const tr = makeRenderer();
        assert.doesNotThrow(() => tr.rebuild_tile(tr.tileInfos[0]));
        assert.doesNotThrow(() => tr.add_stroke({
            type: 'draw', lineWidth: 5,
            points: [{ fromX: 0, fromY: 0, toX: 10, toY: 10 }, { fromX: 10, fromY: 10, toX: 20, toY: 0 }],
            bounds: { minX: 0, minY: 0, maxX: 20, maxY: 10 },
        }));
    });
});

describe('可见瓦片计算', () => {
    test('全画布可见 → 16 键', () => {
        const tr = makeRenderer();
        assert.equal(tr.get_visible_keys().size, 16);
    });

    test('左上角视口 → 1 键', () => {
        const tr = makeRenderer({}, { x: 0, y: 0, width: 480, height: 270 });
        assert.deepEqual([...tr.get_visible_keys()], ['0_0']);
    });

    test('跨瓦片视口 → 2×2 键', () => {
        const tr = makeRenderer({}, { x: 480, y: 540, width: 960, height: 540 });
        assert.deepEqual([...tr.get_visible_keys()].sort(), ['1_2', '1_3', '2_2', '2_3']);
    });

    test('已知行为：完全越界的视口返回空集（起始索引未与结束索引互相钳制）', () => {
        const tr = makeRenderer({}, { x: 100000, y: 100000, width: 200, height: 200 });
        assert.deepEqual([...tr.get_visible_keys()], []);
    });

    test('已知行为：负坐标视口同样返回空集（结束索引可为负）', () => {
        const tr = makeRenderer({}, { x: -500, y: -500, width: 200, height: 200 });
        assert.deepEqual([...tr.get_visible_keys()], []);
    });

    test('部分越界视口仍返回交集内的瓦片', () => {
        const tr = makeRenderer({}, { x: 1500, y: 800, width: 1200, height: 600 });
        // 视口右/下越界：x∈[1500,2700] → col 3；y∈[800,1400] → row 2..3
        assert.deepEqual([...tr.get_visible_keys()].sort(), ['3_2', '3_3']);
    });

    test('未注入 getVisibleRect 时回退 window.main_fetch_visible_rect', () => {
        const tr = new TileRenderer({ canvasW: CFG.canvasW, canvasH: CFG.canvasH });
        globalThis.window.main_fetch_visible_rect = () => ({ x: 0, y: 0, width: 480, height: 270 });
        assert.deepEqual([...tr.get_visible_keys()], ['0_0']);
    });
});

describe('info_for_point / infos_for_segment', () => {
    test('info_for_point 定位正确瓦片', () => {
        const tr = makeRenderer();
        assert.equal(tr.info_for_point(0, 0).key, '0_0');
        assert.equal(tr.info_for_point(479, 269).key, '0_0');
        assert.equal(tr.info_for_point(480, 0).key, '1_0');
        assert.equal(tr.info_for_point(1919, 1079).key, '3_3');
    });

    test('info_for_point 越界钳制到边缘瓦片', () => {
        const tr = makeRenderer();
        assert.equal(tr.info_for_point(-100, -100).key, '0_0');
        assert.equal(tr.info_for_point(99999, 99999).key, '3_3');
    });

    test('infos_for_segment 覆盖 AABB 内所有瓦片（含边界终点所在瓦片）', () => {
        const tr = makeRenderer();
        // 0..960/540：边界值 960 落在第 2 列起点、540 落在第 2 行起点 → 3×3
        const infos = tr.infos_for_segment(0, 0, 960, 540);
        assert.deepEqual(infos.map(i => i.key).sort(),
            ['0_0', '0_1', '0_2', '1_0', '1_1', '1_2', '2_0', '2_1', '2_2']);
    });

    test('infos_for_segment padding 扩展覆盖', () => {
        const tr = makeRenderer();
        const noPad = tr.infos_for_segment(480, 540, 490, 550, 0);
        assert.deepEqual(noPad.map(i => i.key), ['1_2']);
        const padded = tr.infos_for_segment(480, 540, 490, 550, 200);
        assert.ok(padded.length > 1, 'padding 应扩展覆盖');
    });

    test('infos_for_segment 方向无关（反向坐标）', () => {
        const tr = makeRenderer();
        const a = tr.infos_for_segment(0, 0, 960, 540).map(i => i.key).sort();
        const b = tr.infos_for_segment(960, 540, 0, 0).map(i => i.key).sort();
        assert.deepEqual(a, b);
    });

    test('单点段返回一个瓦片', () => {
        const tr = makeRenderer();
        const infos = tr.infos_for_segment(100, 100, 100, 100);
        assert.deepEqual(infos.map(i => i.key), ['0_0']);
    });
});

describe('DPR 计算', () => {
    test('ceil 量化 + [dprMin, dprMax] 钳制', () => {
        const tr = makeRenderer();
        assert.equal(tr._calc_target_dpr(1), 2);     // 2×1 = 2 → ceil(2/0.5)×0.5 = 2
        assert.equal(tr._calc_target_dpr(1.4), 3);   // 2×1.4 = 2.8 → ceil(2.8/0.5)×0.5 = 3（向上取整防模糊）
        assert.equal(tr._calc_target_dpr(1.25), 2.5); // 2.5 → 恰好命中步进
    });

    test('缩放低于 dprMin 时钳到 dprMin', () => {
        setConfig({ dprMin: 1.5 });
        const tr = makeRenderer();
        assert.equal(tr._calc_target_dpr(0.5), 1.5);
    });

    test('缩放高于 dprMax 时钳到 dprMax', () => {
        setConfig({ dprMax: 4 });
        const tr = makeRenderer();
        assert.equal(tr._calc_target_dpr(10), 4);
    });

    test('dynamicDprEnabled=false → 固定返回 cfg.dpr', () => {
        setConfig({ dynamicDprEnabled: false, dpr: 2 });
        const tr = makeRenderer();
        assert.equal(tr._calc_target_dpr(5), 2);
        assert.equal(tr._calc_target_dpr(0.2), 2);
    });

    test('baseDpr 缺省回退 devicePixelRatio', () => {
        setConfig({ baseDpr: undefined });
        const tr = makeRenderer();
        globalThis.window.devicePixelRatio = 1;
        const d1 = tr._calc_target_dpr(1);
        globalThis.window.devicePixelRatio = 2;
        const d2 = tr._calc_target_dpr(1);
        assert.ok(d2 > d1, 'devicePixelRatio 提高应提高目标 DPR');
    });

    test('dprStep 量化步进可调', () => {
        setConfig({ dprStep: 0.25, dprMax: 8 });
        const tr = makeRenderer();
        // baseDpr 2 × 1.1 = 2.2 → ceil(2.2/0.25)*0.25 = 2.25
        assert.equal(tr._calc_target_dpr(1.1), 2.25);
        setConfig({ dprStep: 0.5, dprMax: 8 });
        assert.equal(makeRenderer()._calc_target_dpr(1.1), 2.5);
    });
});

describe('脏标记与版本', () => {
    test('mark_all / mark_visible 分别标记全部/可见', () => {
        const tr = makeRenderer();
        tr.mark_all();
        assert.equal(tr.dirty.size, 16);
        tr.dirty.clear();
        tr.mark_visible();
        assert.equal(tr.dirty.size, 16); // 默认全画布可见
        tr.dirty.clear();
        const tr2 = makeRenderer({}, { x: 0, y: 0, width: 480, height: 270 });
        tr2.mark_visible();
        assert.deepEqual([...tr2.dirty], ['0_0']);
    });

    test('mark_strokes_changed 递增笔画版本（缓存失效）', () => {
        const tr = makeRenderer();
        const v0 = tr._strokeVersion;
        tr.mark_strokes_changed();
        assert.equal(tr._strokeVersion, v0 + 1);
    });

    test('invalidate_base_cache 清空底图缓存', () => {
        const tr = makeRenderer();
        tr._baseCaches.set('0_0', { canvas: {}, ctx: {} });
        tr.invalidate_base_cache();
        assert.equal(tr._baseCaches.size, 0);
    });
});

describe('add_stroke 守卫', () => {
    test('点数为 1 的笔画被忽略（无法构成段）', () => {
        const tr = makeRenderer();
        assert.doesNotThrow(() => {
            tr.add_stroke({ points: [{ fromX: 0, fromY: 0, toX: 0, toY: 0 }], bounds: { minX: 0, minY: 0, maxX: 0, maxY: 0 } });
        });
    });

    test('null 笔画安全忽略', () => {
        const tr = makeRenderer();
        assert.doesNotThrow(() => tr.add_stroke(null));
        assert.doesNotThrow(() => tr.add_stroke({}));
    });
});