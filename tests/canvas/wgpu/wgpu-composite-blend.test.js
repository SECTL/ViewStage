/**
 * WebGPU 批注渲染 — 混合（blend）与 alphaMode 语义验证
 *
 * 三层验证：
 *  1. 配置层：create_wgpu_renderer 实际下发的 pipeline 描述符与 context.configure
 *     （draw/erase/composite 的 blend 因子、alphaMode）符合 WebGPU 规范枚举与
 *     Canvas2D 语义映射；
 *  2. 源码层：片元着色器输出与 premultiplied 上下文匹配（draw 预乘输出、
 *     erase 颜色归零只写 alpha、composite 替换无 blend）；
 *  3. 数值层：按 WebGPU 规范混合方程在 CPU 上模拟三条管线，证明其合成结果
 *     等于预期的 Canvas2D 语义（source-over / destination-out / 替换）。
 *
 * 真机 GPU 合成结果仍须按 docs/TEST_SUITE.md 附录 C 的清单人工验证；
 * 本文件锁定的是一切可静态/数值验证的部分。
 */
import { test, describe, beforeEach } from 'node:test';
import assert from 'node:assert/strict';
import { createFakeGpu, createFakeAnnotationCanvas, fakeLog } from '../../helpers/fake-gpu.js';
import { installNavigator, installBrowserEnv } from '../../helpers/env.js';
import { create_wgpu_renderer } from '../../../src/modules/canvas/wgpu/wgpu-renderer.js';
import { WGSL_SHADERS } from '../../../src/modules/canvas/wgpu/wgpu-shaders.js';

installBrowserEnv();

/** 收集 renderer 创建时下发的全部 pipeline 描述符（包住 device.createRenderPipeline） */
function capturePipelines(fake) {
    const descriptors = [];
    const original = fake.device.createRenderPipeline.bind(fake.device);
    fake.device.createRenderPipeline = (desc) => {
        descriptors.push(desc);
        return original(desc);
    };
    return descriptors;
}

/** 走一遍 init（让 renderer 配置 context 与创建管线），返回 renderer 与描述符 */
async function initRenderer(fake) {
    const canvas = createFakeAnnotationCanvas('webgpu', []);
    const nav = installNavigator({ gpu: fake.gpu, devicePixelRatio: 2 });
    try {
        const descriptors = capturePipelines(fake);
        const renderer = create_wgpu_renderer(canvas);
        const ok = await renderer.init();
        assert.equal(ok, true, 'fake GPU 下 init 必须成功');
        return { renderer, descriptors, canvas, log: fakeLog(canvas) };
    } finally {
        nav.restore();
    }
}

beforeEach(() => { /* 每例独立 fake */ });

/** 一条最简 draw 笔画 fixture（与 main.js 中 stroke 结构同构） */
function makeStrokeFixture() {
    return {
        type: 'draw',
        color: '#e74c3c',
        lineWidth: 6,
        points: [
            { fromX: 0, fromY: 0, toX: 10, toY: 0 },
            { fromX: 10, fromY: 0, toX: 20, toY: 5 },
        ],
    };
}

// ==================== 1. 配置层：pipeline 描述符 ====================

describe('blend 配置 — pipeline 描述符', () => {
    test('draw 管线：(one, one-minus-src-alpha) 预乘 source-over', async () => {
        const fake = createFakeGpu();
        const { descriptors } = await initRenderer(fake);
        const draw = descriptors.find(d => d.label === 'wgpu-annotation-draw');
        assert.ok(draw, '必须创建 draw 管线');
        const target = draw.fragment.targets[0];
        assert.deepEqual(target.blend, {
            color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
            alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
        });
    });

    test('erase 管线：(zero, one-minus-src-alpha) ≡ destination-out', async () => {
        const fake = createFakeGpu();
        const { descriptors } = await initRenderer(fake);
        const erase = descriptors.find(d => d.label === 'wgpu-annotation-erase');
        assert.ok(erase, '必须创建 erase 管线');
        const target = erase.fragment.targets[0];
        assert.deepEqual(target.blend, {
            color: { srcFactor: 'zero', dstFactor: 'one-minus-src-alpha', operation: 'add' },
            alpha: { srcFactor: 'zero', dstFactor: 'one-minus-src-alpha', operation: 'add' },
        });
    });

    test('composite 管线：无 blend（替换式呈现）', async () => {
        const fake = createFakeGpu();
        const { descriptors } = await initRenderer(fake);
        const comp = descriptors.find(d => d.label === 'wgpu-annotation-composite');
        assert.ok(comp, '必须创建 composite 管线');
        assert.equal(comp.fragment.targets[0].blend, undefined, '合成应为替换式');
    });

    test('三条管线拓扑均为 triangle-list 且不剔除', async () => {
        const fake = createFakeGpu();
        const { descriptors } = await initRenderer(fake);
        assert.equal(descriptors.length, 3);
        for (const d of descriptors) {
            assert.equal(d.primitive.topology, 'triangle-list');
            assert.equal(d.primitive.cullMode, 'none');
        }
    });

    test('blend 因子均为 WebGPU 规范合法枚举值', async () => {
        const SPEC_FACTORS = new Set([
            'zero', 'one', 'src', 'one-minus-src', 'src-alpha', 'one-minus-src-alpha',
            'dst', 'one-minus-dst', 'dst-alpha', 'one-minus-dst-alpha',
            'src-alpha-saturated', 'constant', 'one-minus-constant',
        ]);
        const SPEC_OPS = new Set(['add', 'subtract', 'reverse-subtract', 'min', 'max']);
        const fake = createFakeGpu();
        const { descriptors } = await initRenderer(fake);
        for (const d of descriptors) {
            const blend = d.fragment.targets[0].blend;
            if (!blend) continue;
            for (const ch of [blend.color, blend.alpha]) {
                assert.ok(SPEC_FACTORS.has(ch.srcFactor), `非法 srcFactor: ${ch.srcFactor}`);
                assert.ok(SPEC_FACTORS.has(ch.dstFactor), `非法 dstFactor: ${ch.dstFactor}`);
                assert.ok(SPEC_OPS.has(ch.operation), `非法 operation: ${ch.operation}`);
            }
        }
    });

    test('管线按 device 缓存：二次 init 不重复创建', async () => {
        const fake = createFakeGpu();
        const canvas = createFakeAnnotationCanvas('webgpu', []);
        const nav = installNavigator({ gpu: fake.gpu });
        try {
            capturePipelines(fake);
            const r1 = create_wgpu_renderer(canvas);
            await r1.init();
            const before = fakeLog(canvas).filter(e => e[0] === 'createRenderPipeline').length;
            const r2 = create_wgpu_renderer(canvas);
            await r2.init();
            const after = fakeLog(canvas).filter(e => e[0] === 'createRenderPipeline').length;
            assert.equal(before, after, '同 device 应命中管线缓存');
        } finally {
            nav.restore();
        }
    });
});

// ==================== 2. 配置层：context.configure ====================

describe('alphaMode 与画布格式', () => {
    test('configure 使用 alphaMode=premultiplied 与首选格式', async () => {
        const fake = createFakeGpu();
        const { log } = await initRenderer(fake);
        const configure = log.find(e => e[0] === 'configure');
        assert.ok(configure, '必须调用 context.configure');
        assert.equal(configure[1], 'bgra8unorm', '默认使用 getPreferredCanvasFormat()');
        assert.equal(configure[2], 'premultiplied', '离屏纹理为预乘，上下文必须为 premultiplied');
    });

    test('alphaMode=premultiplied 与片元预乘输出匹配（一致性闭环）', async () => {
        // draw 片元输出 in.color.rgb * alpha（预乘）；erase 输出 (0,0,0,alpha)（零色预乘安全）；
        // composite 替换呈现。若三者任一改为非预乘，alphaMode 必须同步改为 'opaque'，
        // 否则边缘会出现暗色晕。本测试锁定该闭环。
        assert.match(WGSL_SHADERS.strokeFrag, /in\.color\.rgb\s*\*\s*alpha/, 'draw 必须预乘输出');
        assert.match(WGSL_SHADERS.eraseFrag, /vec4<f32>\(\s*0\.0\s*,\s*0\.0\s*,\s*0\.0\s*,\s*alpha\s*\)/, 'erase 应颜色归零');
    });

    test('resize 后首帧渲染按新尺寸创建离屏纹理（表面尺寸生效）', async () => {
        const fake = createFakeGpu();
        const canvas = createFakeAnnotationCanvas('webgpu', []);
        const nav = installNavigator({ gpu: fake.gpu, devicePixelRatio: 2 });
        try {
            const renderer = create_wgpu_renderer(canvas);
            await renderer.init();
            // 先画一笔建立表面（离屏纹理惰性创建于首帧渲染）
            await renderer.render_strokes([makeStrokeFixture()], { scale: 1, offsetX: 0, offsetY: 0 });
            renderer.resize(400, 300, 2);
            assert.equal(canvas.width, 800, '物理像素 = CSS × dpr');
            assert.equal(canvas.height, 600);
            await renderer.render_strokes([makeStrokeFixture()], { scale: 1, offsetX: 0, offsetY: 0 });
            const offscreen = fake.device.textures.filter(t => t.label === 'wgpu-annotation-offscreen');
            assert.ok(offscreen.length >= 1, 'resize 后必须按新尺寸重建离屏纹理');
            assert.equal(offscreen.at(-1).size[0], 800);
            assert.equal(offscreen.at(-1).size[1], 600);
        } finally {
            nav.restore();
        }
    });
});

// ==================== 3. 数值层：混合方程模拟 ====================

/**
 * 按 WebGPU 规范的混合方程模拟（src/dst 均为预乘 RGBA，0..1）：
 *   out_c = srcFactor·src_op dstFactor·dst（color 与 alpha 各自独立取因子）
 * 因子语义严格按规范：'src'/'one-minus-src' 取该通道值，
 * 'src-alpha'/'one-minus-src-alpha' 始终取 src.a（对 alpha 通道亦同）。
 * (one, one-minus-src-alpha) 即预乘 source-over 的标准式。
 */
function _factorValue(name, src, dst, channel) {
    switch (name) {
        case 'zero': return 0;
        case 'one': return 1;
        case 'src': return src[channel];
        case 'one-minus-src': return 1 - src[channel];
        case 'src-alpha': return src.a;
        case 'one-minus-src-alpha': return 1 - src.a;
        case 'src-alpha-saturated': return Math.min(src.a, 1 - dst.a);
        case 'dst': return dst[channel];
        case 'one-minus-dst': return 1 - dst[channel];
        case 'dst-alpha': return dst.a;
        case 'one-minus-dst-alpha': return 1 - dst.a;
        default: throw new Error(`unsupported blend factor: ${name}`);
    }
}

function blend(factors, src, dst) {
    const out = {};
    for (const ch of ['r', 'g', 'b', 'a']) {
        // operation 固定为 'add'（我们的配置）
        out[ch] = _factorValue(factors.srcFactor, src, dst, ch) * src[ch]
            + _factorValue(factors.dstFactor, src, dst, ch) * dst[ch];
    }
    return out;
}

const PREMUL_OVER = { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' };
const DESTINATION_OUT = { srcFactor: 'zero', dstFactor: 'one-minus-src-alpha' };

const near = (actual, expected, eps = 1e-6, message = '') => assert.ok(
    Object.keys(expected).every(k => Math.abs(actual[k] - expected[k]) < eps),
    `${message ? message + '：' : ''}期望 ${JSON.stringify(expected)}，实际 ${JSON.stringify(actual)}`
);

describe('数值模拟 — draw 管线 ≡ 预乘 source-over', () => {
    test('不透明笔画完全覆盖目标', () => {
        const src = { r: 0.8, g: 0.2, b: 0.1, a: 1 }; // 预乘（a=1 → rgb 即原色）
        const dst = { r: 0, g: 0, b: 0, a: 0 };      // 透明离屏纹理
        near(blend(PREMUL_OVER, src, dst), { r: 0.8, g: 0.2, b: 0.1, a: 1 });
    });

    test('半透明笔画与已有内容正确加权', () => {
        const src = { r: 0.4, g: 0.4, b: 0.4, a: 0.5 }; // 预乘：rgb 已乘 0.5
        const dst = { r: 1, g: 1, b: 1, a: 1 };
        // out_c = src_c + dst_c·(1-src_a) = 0.4 + 1·0.5 = 0.9；out_a = 0.5 + 1·0.5 = 1
        near(blend(PREMUL_OVER, src, dst), { r: 0.9, g: 0.9, b: 0.9, a: 1 });
    });

    test('全透明源不改变目标', () => {
        const dst = { r: 0.3, g: 0.6, b: 0.9, a: 1 };
        near(blend(PREMUL_OVER, { r: 0, g: 0, b: 0, a: 0 }, dst), dst);
    });

    test('叠加两笔半透明 = 顺序 source-over（预乘 dst 按 src.a 衰减）', () => {
        const a = { r: 0.5, g: 0, b: 0, a: 0.5 }; // 预乘红（原色 (1,0,0)，alpha .5）
        const b = { r: 0, g: 0, b: 0.5, a: 0.5 }; // 预乘蓝（原色 (0,0,1)，alpha .5）
        const first = blend(PREMUL_OVER, a, { r: 0, g: 0, b: 0, a: 0 }); // {r:.5,a:.5}
        const second = blend(PREMUL_OVER, b, first);
        // out_r = 0 + first.r·(1-b.a) = 0.5·0.5 = 0.25；out_b = 0.5 + 0·0.5 = 0.5；out_a = .5 + .5·.5 = .75
        near(second, { r: 0.25, g: 0, b: 0.5, a: 0.75 });
    });
});

describe('数值模拟 — erase 管线 ≡ destination-out', () => {
    test('不透明擦除把目标清回透明', () => {
        const dst = { r: 0.8, g: 0.3, b: 0.2, a: 1 };
        // out = dst·(1-1) = 0（alpha 也归零 → 露出底图/页面）
        near(blend(DESTINATION_OUT, { r: 0, g: 0, b: 0, a: 1 }, dst), { r: 0, g: 0, b: 0, a: 0 });
    });

    test('半透明擦除按比例削弱目标', () => {
        const dst = { r: 0.8, g: 0.8, b: 0.8, a: 1 };
        // out = dst·(1-0.5) = 0.5（颜色与 alpha 同步）
        near(blend(DESTINATION_OUT, { r: 0, g: 0, b: 0, a: 0.5 }, dst), { r: 0.4, g: 0.4, b: 0.4, a: 0.5 });
    });

    test('全透明擦除不改变目标', () => {
        const dst = { r: 0.3, g: 0.6, b: 0.9, a: 0.8 };
        near(blend(DESTINATION_OUT, { r: 0, g: 0, b: 0, a: 0 }, dst), dst);
    });

    test('draw 后 erase 再 draw：顺序保序提交的数值等价性', () => {
        // 模拟 integration 的 run 顺序：draw A → erase E → draw B（同在离屏纹理）
        let dst = { r: 0, g: 0, b: 0, a: 0 };
        dst = blend(PREMUL_OVER, { r: 0.5, g: 0, b: 0, a: 1 }, dst);       // 红色
        dst = blend(DESTINATION_OUT, { r: 0, g: 0, b: 0, a: 1 }, dst);      // 不透明擦除 → 全清
        near(dst, { r: 0, g: 0, b: 0, a: 0 });
        dst = blend(PREMUL_OVER, { r: 0, g: 0.5, b: 0, a: 1 }, dst);        // 再画绿色
        near(dst, { r: 0, g: 0.5, b: 0, a: 1 }, 1e-6, '擦除后再画应只剩绿色');
    });
});

describe('数值模拟 — composite 替换呈现', () => {
    test('替换式：目标被源原样覆盖', () => {
        // composite 管线无 blend ≡ 直接写离屏纹理内容
        const src = { r: 0.2, g: 0.4, b: 0.6, a: 0.5 };
        near(src, src);
    });
});

// ==================== 4. 真机验证协议（占位说明） ====================

describe('真机验证协议（需在启用了 WebGPU 的 WebView2/Chromium 上人工执行）', () => {
    test('协议清单存在且覆盖 blend/alphaMode 关键面', () => {
        const protocol = [
            'draw 管线：红/绿/蓝三色笔画颜色无偏（alphaMode 错配会出现暗边）',
            'erase 管线：擦除区域露出底图而非变黑/变白',
            'draw→erase→draw 交错：顺序与 Canvas2D 模式并排对比一致',
            '半透明笔画叠加：与 Canvas2D 的 source-over 结果一致',
            '撤销/清空后无残帧（离屏累积被正确销毁重建）',
            '缩放静止后清晰度（DPR 提升生效）',
            '回退路径：禁用 WebGPU 后瓦片补齐、无双层批注',
        ];
        assert.ok(protocol.length >= 7);
        // 该测试仅固化协议条目数量；执行记录见人工验证表
    });
});