/**
 * canvas/wgpu — render_document 裁剪矩形（scissor）的尺寸契约：相对**离屏表面**，
 * 不得相对交换链。
 *
 * 背景：clamp_scissor 与脏矩形裁剪的 pw/ph 契约（wgpu-renderer.js「物理像素裁剪
 * 矩形归一化（相对离屏表面）」注释）是离屏表面物理尺寸（surfacePixelSize）。
 * 主窗口两者恒等（交换链 = 表面）；预览 stage 的交换链 = 笔画包络盒
 * （set_present_rect 缩小 canvas.width/height）——若用交换链尺寸夹取：
 *  - 显式 scissor（历史铺底 historyPx）会被错夹到包络盒 → 历史带丢失；
 *  - 增量帧脏矩形会被错夹/夹退化到包络盒 → 超出盒的新增像素画不进离屏表面
 *    （包络盒扩展呈现后露白）。
 *
 * 修复后两处夹取一律用 surfacePixelSize()；主窗口行为逐字不变（两值恒等）。
 */
import { test, describe } from 'node:test';
import assert from 'node:assert/strict';
import { installBrowserEnv, installNavigator } from '../../helpers/env.js';
import { createFakeAnnotationCanvas, createFakeGpu } from '../../helpers/fake-gpu.js';
import { create_wgpu_renderer } from '../../../src/modules/canvas/wgpu/wgpu-renderer.js';

installBrowserEnv(); // window = globalThis

/** 水平笔画（n 段，链式 from/to） */
const line = (n, x0 = 0, y0 = 0, step = 4) => ({
    type: 'draw', color: '#3498db', lineWidth: 6,
    points: Array.from({ length: n }, (_, i) => ({
        fromX: x0 + i * step, fromY: y0, toX: x0 + (i + 1) * step, toY: y0,
    })),
});

/** 装配：表面 200×100（dpr1），呈现包络盒 60×40（交换链 60×40 < 表面 200×100） */
function setupEnvelope() {
    const fake = createFakeGpu();
    installNavigator({ gpu: fake.gpu, devicePixelRatio: 1 });
    const canvas = createFakeAnnotationCanvas('webgpu', fake.log);
    const renderer = create_wgpu_renderer(canvas);
    renderer.resize(200, 100, 1);
    const applied = renderer.set_present_rect({ x: 0, y: 0, w: 60, h: 40 });
    assert.deepEqual(applied, { x: 0, y: 0, w: 60, h: 40 }, '前提：包络盒生效');
    assert.equal(canvas.width, 60, '前提：交换链 = 包络盒');
    assert.equal(canvas.height, 40);
    return { fake, canvas, renderer };
}

/** fake 提交的 pass 记录（encoder.finish 暴露 __fakeCommands） */
function capturePasses(fake) {
    const records = [];
    const orig = fake.device.createCommandEncoder.bind(fake.device);
    fake.device.createCommandEncoder = (desc) => {
        const enc = orig(desc);
        const fin = enc.finish.bind(enc);
        enc.finish = () => {
            const cmds = fin();
            if (cmds && Array.isArray(cmds.__fakeCommands)) records.push(...cmds.__fakeCommands);
            return cmds;
        };
        return enc;
    };
    return records;
}

describe('显式 scissor：夹取到表面尺寸（非包络盒）', () => {
    test('表面 200×100 > 交换链 60×40：整幅显式矩形按表面夹取（不被错夹到包络盒）', async () => {
        const { fake, renderer } = setupEnvelope();
        const hist = line(6);
        await renderer.render_document([hist], {});   // 首帧（历史）
        const passes = capturePasses(fake);
        // 追加帧（同一历史引用 → LCP append）+ 显式 scissor 覆盖整幅表面（模拟预览层 historyPx）
        await renderer.render_document([hist, line(6, 0, 50, 4)], {
            scissor: { x: 0, y: 0, w: 200, h: 100 },
        });
        assert.deepEqual(passes[0].scissors, [{ x: 0, y: 0, w: 200, h: 100 }],
            '显式裁剪必须按离屏表面（200×100）夹取；按包络盒（60×40）会丢历史带');
        assert.deepEqual(passes[1].scissors, [], '合成 pass 不裁剪');
    });

    test('越界显式矩形仍夹取到表面范围（包络盒不参与夹取）', async () => {
        const { fake, renderer } = setupEnvelope();
        const passes = capturePasses(fake);
        await renderer.render_document([line(6)], {
            scissor: { x: 30, y: 20, w: 500, h: 500 },
        });
        // 表面夹取：x1=min(200, 530)=200 → w=170；y1=min(100, 520)=100 → h=80
        assert.deepEqual(passes[0].scissors, [{ x: 30, y: 20, w: 170, h: 80 }]);
    });
});

describe('增量帧脏矩形：按表面尺寸夹取（超出包络盒的新增像素可绘制）', () => {
    test('新增笔画在包络盒外、表面内 → scissor 存在且越出包络盒（旧行为会夹退化丢失）', async () => {
        const { fake, renderer } = setupEnvelope();
        // 首帧：历史在包络盒内（x:0..24）。追加必须复用同一笔画引用（LCP 命中 → append）
        const hist = line(6, 0, 0, 4);
        await renderer.render_document([hist], {});
        const passes = capturePasses(fake);
        // 追加：新笔画 x:80..104（包络盒宽 60 之外，表面 200 之内）→ 增量帧
        await renderer.render_document([hist, line(6, 80, 0, 4)], {});
        const scissors = passes[0].scissors;
        assert.equal(scissors.length, 1, '增量帧应设置脏矩形 scissor');
        const sc = scissors[0];
        // 旧行为：按交换链宽 60 夹取 → x0(74) > x1(60) → 退化 → 无 scissor（新像素画不进表面）
        assert.ok(sc.x >= 60, `裁剪区必须能越出包络盒（表面语义），实际 x=${sc.x}`);
        assert.ok(sc.x + sc.w <= 200 && sc.y + sc.h <= 100, '仍须夹取到表面范围');
        // 脏矩形应覆盖新增笔画（含 1px 余量）：x 约 74..110
        assert.ok(sc.x <= 80 && sc.x + sc.w >= 104,
            `裁剪区应覆盖新增笔画 x:80..104，实际 {x:${sc.x}, w:${sc.w}}`);
    });

    test('分块瓦片增量帧：脏矩形按 tile-local 坐标裁剪（世界坐标先经 scale/offset 平移）', async () => {
        const fake = createFakeGpu();
        installNavigator({ gpu: fake.gpu, devicePixelRatio: 1 });
        const canvas = createFakeAnnotationCanvas('webgpu', fake.log);
        const renderer = create_wgpu_renderer(canvas);
        renderer.resize(200, 100, 1);
        // 瓦片局部表面 200×100，世界原点在 x=100 → offsetX=-100，世界可见区 [100..300]
        const opts = {
            scale: 1, offsetX: -100, offsetY: 0,
            cullToViewport: true, cullSpace: 'world',
            visibleRect: { x: 100, y: 0, width: 200, height: 100, padding: 0 },
        };
        const first = line(4, 110, 10, 4);              // 世界 x 110..126 → 局部 10..26
        await renderer.render_document([first], opts);
        const passes = capturePasses(fake);
        // 追加跨瓦片笔画：世界 x 20..220 → 局部 -80..120（瓦片内应覆盖局部 0..120）
        const appended = line(50, 20, 40, 4);
        await renderer.render_document([first, appended], opts);
        const scissors = passes[0].scissors;
        assert.equal(scissors.length, 1, '增量帧应设置脏矩形 scissor');
        const sc = scissors[0];
        // 旧实现直接把世界坐标当局部像素：x0≈14, x1 夹到 200 → 丢掉局部 0..14（跨瓦片笔画左侧被截断）
        assert.equal(sc.x, 0, `脏矩形必须换算到 tile-local 坐标（从局部 0 起），实际 x=${sc.x}`);
        assert.ok(sc.x + sc.w >= 121, `裁剪区应覆盖局部 0..120，实际 x+w=${sc.x + sc.w}`);
    });

    test('主窗口（交换链 = 表面）：脏矩形裁剪行为不变（两值恒等 → 逐字不变）', async () => {
        const fake = createFakeGpu();
        installNavigator({ gpu: fake.gpu, devicePixelRatio: 1 });
        const canvas = createFakeAnnotationCanvas('webgpu', fake.log);
        const renderer = create_wgpu_renderer(canvas);
        renderer.resize(200, 100, 1);   // 无 present rect：交换链 = 表面 200×100
        assert.equal(canvas.width, 200);
        const hist = line(6, 0, 0, 4);
        await renderer.render_document([hist], {});
        const passes = capturePasses(fake);
        await renderer.render_document([hist, line(6, 80, 0, 4)], {});
        const scissors = passes[0].scissors;
        assert.equal(scissors.length, 1);
        const sc = scissors[0];
        // 与包络盒用例同参数：表面语义下结果一致（x:74, w:36, y:0, h:6）
        assert.deepEqual(sc, { x: 74, y: 0, w: 36, h: 6 });
    });
});
