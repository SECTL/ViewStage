/**
 * canvas/wgpu — 纹理尺寸上限（maxTextureDimension2D）钳制测试
 *
 * 背景（真机事故）：requestDevice 未传 requiredLimits → 设备默认 maxTextureDimension2D=8192，
 * 而适配器实际支持 16384；表面物理尺寸 = 逻辑画布 × dpr（dpr 随缩放至 4）→ 超限 →
 * WebGPU 校验错误**异步上报、不抛 JS 异常** → submit 报 Invalid CommandBuffer →
 * render_document 照样返回 true（静默失败，笔画全丢）。
 *
 * 修复契约（wgpu-renderer.js）：
 *  1. adapter.limits.maxTextureDimension2D 为有限正数 → requestDevice 显式传
 *     requiredLimits{maxTextureDimension2D}；否则不传（保持旧行为）；
 *  2. device 创建后学得上限（device 优先、adapter 兜底；0 = 未知 → 不钳制）；
 *  3. resize 单点钳制 dpr（表面两边都 ≤ 上限）；init 学到上限后再幂等钳一次，
 *     且必须在 getContext/configure 之前完成（交换链尺寸随钳制同步）；
 *  4. 上限未知（fake 默认 limits={}）→ 不传 requiredLimits、不钳制（旧行为逐字不变，
 *     保证性能基准语义不被扰动）。
 */
import { test, describe } from 'node:test';
import assert from 'node:assert/strict';
import { installBrowserEnv, installNavigator } from '../../helpers/env.js';
import { createFakeAnnotationCanvas, createFakeGpu } from '../../helpers/fake-gpu.js';
import { create_wgpu_renderer } from '../../../src/modules/canvas/wgpu/wgpu-renderer.js';

installBrowserEnv(); // window = globalThis

const LIMIT = 8192;   // 测试用上限（与真机默认值一致）

/** 简单水平笔画 fixture */
const line = (n, x0 = 0, y0 = 0, step = 4) => ({
    type: 'draw', color: '#3498db', lineWidth: 6,
    points: Array.from({ length: n }, (_, i) => ({
        fromX: x0 + i * step, fromY: y0, toX: x0 + (i + 1) * step, toY: y0,
    })),
});

/** 捕获 queue.writeBuffer 的真实数据（fake 只记录 byteLength） */
function captureUploads(fake) {
    const uploads = [];
    const original = fake.device.queue.writeBuffer.bind(fake.device.queue);
    fake.device.queue.writeBuffer = (buffer, offset, data) => {
        uploads.push({ label: buffer.label, offset, data });
        return original(buffer, offset, data);
    };
    return uploads;
}

/** 离屏累积纹理的 createTexture 日志条目（[kind, label, w, h]） */
function offscreenTextureEntries(fake) {
    return fake.log.filter((e) => e[0] === 'createTexture' && e[1] === 'wgpu-annotation-offscreen');
}

/** uniform 写入数据（d[0..1]=resolution、d[2]=dpr_scale） */
function uniformWrite(uploads) {
    const u = uploads.find((x) => x.label === 'wgpu-annotation-uniform');
    assert.ok(u, '应有一次 uniform 写入');
    return u.data;
}

// ==================== 1. 有上限：requiredLimits + 钳制 ====================

describe('纹理上限已知（adapter/device limits.maxTextureDimension2D=8192）', () => {
    test('requestDevice 收到 requiredLimits{maxTextureDimension2D:8192}，且超限 resize 被钳制', async () => {
        const fake = createFakeGpu({
            adapterLimits: { maxTextureDimension2D: LIMIT },
            deviceLimits: { maxTextureDimension2D: LIMIT },
        });
        installNavigator({ gpu: fake.gpu });
        const canvas = createFakeAnnotationCanvas('webgpu', fake.log);
        const renderer = create_wgpu_renderer(canvas);

        // 用户事故场景：7680×4320 逻辑画布 @dpr2 → 表面 15360×8640 > 8192
        renderer.resize(7680, 4320, 2);
        const uploads = captureUploads(fake);
        assert.equal(await renderer.render_document([line(6)], {}), true);

        // 1) requiredLimits 显式传递（设备默认 8192 不够，必须显式申请适配器上限）
        assert.deepEqual(fake.lastRequestDeviceDesc,
            { requiredLimits: { maxTextureDimension2D: LIMIT } });

        // 2) 离屏纹理尺寸 ≤ 上限（钳制后 dpr = 8192/7680 → 表面 8192×4608）
        const tex = offscreenTextureEntries(fake);
        assert.equal(tex.length, 1, '离屏纹理只建一次');
        assert.ok(tex[0][2] <= LIMIT && tex[0][3] <= LIMIT,
            `createTexture 尺寸必须 ≤ ${LIMIT}，实际 ${tex[0][2]}×${tex[0][3]}`);
        assert.equal(tex[0][2], LIMIT, '较长边应恰好钳到上限');

        // 3) uniform 的 resolution / dpr_scale 与钳制值一致（全链读同一 state.dpr）。
        //    注意 uniformData 是 Float32Array：dpr 写入后按 float32 舍入，容差 1e-6。
        const d = uniformWrite(uploads);
        assert.equal(d[0], LIMIT, 'resolution.x = 钳制后表面宽');
        assert.equal(d[1], 4608, 'resolution.y = 4320 × 钳制后 dpr');
        assert.ok(Math.abs(d[2] - LIMIT / 7680) < 1e-6,
            `dpr_scale 应为钳制值 ${LIMIT / 7680}，实际 ${d[2]}`);

        // 4) 交换链尺寸同步钳制（set_present_rect 由表面尺寸推导）
        assert.equal(canvas.width, LIMIT);
        assert.equal(canvas.height, 4608);
    });

    test('resize 先于 init（当时上限未知）→ init 学到上限后 configure 前交换链已钳制', async () => {
        const fake = createFakeGpu({ adapterLimits: { maxTextureDimension2D: LIMIT } });
        // device.limits 缺省 {} → 上限走 adapter 兜底
        installNavigator({ gpu: fake.gpu });
        const canvas = createFakeAnnotationCanvas('webgpu', fake.log);
        // 记录 configure 时刻的交换链尺寸（钳制必须先于 configure 完成）
        const origGetContext = canvas.getContext.bind(canvas);
        let atConfigure = null;
        canvas.getContext = (type) => {
            const ctx = origGetContext(type);
            if (type === 'webgpu' && ctx && !ctx.__wrapped) {
                ctx.__wrapped = true;
                const origConfigure = ctx.configure.bind(ctx);
                ctx.configure = (opts) => {
                    atConfigure = { w: canvas.width, h: canvas.height };
                    return origConfigure(opts);
                };
            }
            return ctx;
        };
        const renderer = create_wgpu_renderer(canvas);

        // resize 时上限未知（init 未跑）→ 不钳制：交换链 = 15360×8640（旧行为）
        renderer.resize(7680, 4320, 2);
        assert.equal(canvas.width, 15360, '上限未知时不得钳制（旧行为）');

        assert.equal(await renderer.init(), true);
        assert.ok(atConfigure, 'configure 应已被调用');
        assert.ok(atConfigure.w <= LIMIT && atConfigure.h <= LIMIT,
            `configure 时交换链必须已钳制到 ≤ ${LIMIT}，实际 ${atConfigure.w}×${atConfigure.h}`);
        assert.equal(canvas.width, LIMIT, 'init 后再钳一次：交换链同步到钳制值');
        assert.deepEqual(fake.lastRequestDeviceDesc,
            { requiredLimits: { maxTextureDimension2D: LIMIT } }, 'adapter 上限同样触发 requiredLimits');
    });

    test('device 授予值优先于 adapter（实际 granted 可能低于请求）', async () => {
        const fake = createFakeGpu({
            adapterLimits: { maxTextureDimension2D: 16384 },
            deviceLimits: { maxTextureDimension2D: LIMIT },
        });
        installNavigator({ gpu: fake.gpu });
        const canvas = createFakeAnnotationCanvas('webgpu', fake.log);
        const renderer = create_wgpu_renderer(canvas);
        renderer.resize(7680, 4320, 2);
        assert.equal(await renderer.render_document([line(6)], {}), true);
        // 申请按 adapter（16384），钳制按 device 实际授予（8192）
        assert.deepEqual(fake.lastRequestDeviceDesc,
            { requiredLimits: { maxTextureDimension2D: 16384 } });
        const tex = offscreenTextureEntries(fake);
        assert.ok(tex[0][2] <= LIMIT && tex[0][3] <= LIMIT,
            `钳制必须按 device 授予值 ${LIMIT}，实际 ${tex[0][2]}×${tex[0][3]}`);
    });

    test('dpr 未超限时零钳制（钳制只削超限，不放大）', async () => {
        const fake = createFakeGpu({
            adapterLimits: { maxTextureDimension2D: LIMIT },
            deviceLimits: { maxTextureDimension2D: LIMIT },
        });
        installNavigator({ gpu: fake.gpu });
        const canvas = createFakeAnnotationCanvas('webgpu', fake.log);
        const renderer = create_wgpu_renderer(canvas);
        renderer.resize(1000, 500, 2);   // 表面 2000×1000 ≤ 8192
        const uploads = captureUploads(fake);
        assert.equal(await renderer.render_document([line(6)], {}), true);
        const d = uniformWrite(uploads);
        assert.equal(d[2], 2, 'dpr 不得被改动');
        assert.equal(d[0], 2000);
        assert.equal(d[1], 1000);
        const tex = offscreenTextureEntries(fake);
        assert.equal(tex[0][2], 2000);
        assert.equal(tex[0][3], 1000);
    });

    test('重复 resize 钳制幂等：同参数二次 resize 不再动交换链', async () => {
        const fake = createFakeGpu({
            adapterLimits: { maxTextureDimension2D: LIMIT },
            deviceLimits: { maxTextureDimension2D: LIMIT },
        });
        installNavigator({ gpu: fake.gpu });
        const canvas = createFakeAnnotationCanvas('webgpu', fake.log);
        const renderer = create_wgpu_renderer(canvas);
        renderer.resize(7680, 4320, 2);
        await renderer.init();
        assert.equal(canvas.width, LIMIT);
        // 二次 resize 同参数：钳制值不变 → changed=false → 不动交换链（无 ResizeBuffers）
        renderer.resize(7680, 4320, 2);
        assert.equal(canvas.width, LIMIT);
        assert.equal(offscreenTextureEntries(fake).length, 0, '未渲染前不得建纹理');
    });
});

// ==================== 2. 上限未知：旧行为逐字不变（对照组） ====================

describe('纹理上限未知（fake 默认 limits={}）', () => {
    test('不传 requiredLimits、不钳制（对照旧行为，性能基准语义不被扰动）', async () => {
        const fake = createFakeGpu();   // adapter.limits = device.limits = {}
        installNavigator({ gpu: fake.gpu });
        const canvas = createFakeAnnotationCanvas('webgpu', fake.log);
        const renderer = create_wgpu_renderer(canvas);
        renderer.resize(7680, 4320, 2);
        const uploads = captureUploads(fake);
        assert.equal(await renderer.render_document([line(6)], {}), true);

        // 1) requestDevice 不带实参（旧行为：不传 requiredLimits）
        assert.equal(fake.lastRequestDeviceDesc, null);
        // 2) 不钳制：表面 = 15360×8640（旧行为逐字不变）
        const tex = offscreenTextureEntries(fake);
        assert.equal(tex[0][2], 15360);
        assert.equal(tex[0][3], 8640);
        const d = uniformWrite(uploads);
        assert.equal(d[2], 2, 'dpr 保持请求值');
        assert.equal(d[0], 15360);
        assert.equal(d[1], 8640);
        assert.equal(canvas.width, 15360);
    });

    test('上限为非有限正数（0 / NaN / 负数 / Infinity）→ 一律视为未知', async () => {
        for (const bad of [0, -1, NaN, Infinity, -Infinity]) {
            const fake = createFakeGpu({ adapterLimits: { maxTextureDimension2D: bad } });
            installNavigator({ gpu: fake.gpu });
            const canvas = createFakeAnnotationCanvas('webgpu', fake.log);
            const renderer = create_wgpu_renderer(canvas);
            renderer.resize(7680, 4320, 2);
            assert.equal(await renderer.render_document([line(6)], {}), true, `bad=${bad}`);
            assert.equal(fake.lastRequestDeviceDesc, null, `bad=${bad} 不得传 requiredLimits`);
            const tex = offscreenTextureEntries(fake);
            assert.equal(tex[0][2], 15360, `bad=${bad} 不得钳制`);
        }
    });

    test('uncapturederror 诊断监听须守卫（fake device 无 addEventListener 不抛错）', async () => {
        const fake = createFakeGpu({ adapterLimits: { maxTextureDimension2D: LIMIT } });
        installNavigator({ gpu: fake.gpu });
        const canvas = createFakeAnnotationCanvas('webgpu', fake.log);
        const renderer = create_wgpu_renderer(canvas);
        // fake device 没有 addEventListener：init 不得因此抛错
        assert.equal(await renderer.init(), true);
        assert.equal(typeof fake.device.addEventListener, 'undefined', '前提：fake 无该 API');
        renderer.destroy();
    });
});
