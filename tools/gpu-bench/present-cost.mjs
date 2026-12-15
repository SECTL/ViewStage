/**
 * tools/gpu-bench/present-cost.mjs
 *
 * 真机 GPU 成本曲面（pass 内时间戳，渲染目标为普通纹理）：
 *  - present：离屏纹理 → 目标纹理的全屏合成（真实 WGSL 合成管线）；
 *  - accumulate：真实笔迹几何绘制到离屏纹理（真实 WGSL 笔画管线）；
 * 按 DPR（1/2/3/4 → 物理分辨率）与笔迹规模分别测量。
 *
 * 为什么不用交换链：本机 Intel/D3D12 + Dawn 对「目标为交换链图像」的 pass
 * 时间戳返回 0 或陈旧值（已在 tools/gpu-bench 的 smoke 诊断中确认）；普通纹理
 * 的时间戳可靠，而 pass 的 GPU 成本与目标是否为交换链无关。
 *
 * 判定口径：gpuUtilPct = gpuMs / 16.667 * 100（60Hz 帧预算占比）。
 */

const FRAME_BUDGET_MS = 1000 / 60;

function make_strokes(count, width = 1280, height = 720) {
    const palette = ['#3498db', '#e74c3c', '#2ecc71', '#f1c40f', '#9b59b6', '#1abc9c', '#e67e22', '#ecf0f1'];
    const strokes = [];
    for (let i = 0; i < count; i++) {
        const points = [];
        const segments = 14;
        let x = 40 + ((i * 37) % Math.max(1, width - 120));
        let y = 40 + ((i * 53) % Math.max(1, height - 120));
        for (let k = 0; k < segments; k++) {
            const nextX = x + 18;
            const nextY = y + Math.sin((k + i) * 0.5) * 12;
            points.push({ fromX: x, fromY: y, toX: nextX, toY: nextY });
            x = nextX;
            y = nextY;
        }
        strokes.push({ type: 'draw', points, lineWidth: 3 + (i % 5), color: palette[i % palette.length] });
    }
    return strokes;
}

/** 一轮带时间戳的 pass；返回探针汇总的 gpuMs（多帧中位数） */
async function measure(probe, device, rounds, encode) {
    const totals = [];
    for (let i = 0; i < rounds; i++) {
        probe.probe_frame_begin();
        const encoder = device.createCommandEncoder();
        encode(encoder);
        device.queue.submit([encoder.finish()]);
        const collected = await probe.probe_gpu_collect(device);
        probe.probe_frame_end();
        if (collected) totals.push(collected.total);
    }
    totals.sort((a, b) => a - b);
    return totals.length ? totals[Math.floor(totals.length / 2)] : null;
}

/**
 * uv 窗口正确性（真机逐像素）：把 uv 渐变的源纹理用窗口 (0.5,0.25,0.25,0.5)
 * 合成到 50×50 目标并读回，四角/中心颜色必须等于窗口内的对应坐标。
 * 这是子矩形呈现最关键的失效模式（错位 → 预览笔迹整块偏移）。
 */
async function uv_window_check(device, compPipeline, sampler, format) {
  const errors = [];
  try { device.addEventListener('uncapturederror', (e) => errors.push(String(e.error && e.error.message))); } catch { device.onuncapturederror = (e) => errors.push(String(e.error && e.error.message)); }
  const srcW = 200, srcH = 100;
  const src = device.createTexture({
    size: [srcW, srcH], format,
    usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
  });
  const srcView = src.createView();
  // 源内容 = uv 渐变（r=u, g=v）
  const gradModule = device.createShaderModule({
    code: `
      @vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
        var p = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
        return vec4f(p[i], 0.0, 1.0);
      }
      @fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
        return vec4f(pos.x / ${srcW}.0, pos.y / ${srcH}.0, 0.0, 1.0);
      }`,
  });
  const gradPipeline = device.createRenderPipeline({
    layout: 'auto',
    vertex: { module: gradModule, entryPoint: 'vs' },
    fragment: { module: gradModule, entryPoint: 'fs', targets: [{ format }] },
    primitive: { topology: 'triangle-list' },
  });
  {
    const enc = device.createCommandEncoder();
    const pass = enc.beginRenderPass({ colorAttachments: [{ view: srcView, loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 } }] });
    pass.setPipeline(gradPipeline);
    pass.draw(3);
    pass.end();
    device.queue.submit([enc.finish()]);
  }
  // 目标 50×50，窗口 = (0.5, 0.25) 尺寸 (0.25, 0.5)
  const W = 50, H = 50;
  const target = device.createTexture({ size: [W, H], format, usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
  const uvBuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(uvBuf, 0, new Float32Array([0.5, 0.25, 0.25, 0.5]));
  const bind = device.createBindGroup({
    layout: compPipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: srcView },
      { binding: 1, resource: sampler },
      { binding: 2, resource: { buffer: uvBuf } },
    ],
  });
  const readback = device.createBuffer({
    size: 256 * H, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
  });
  {
    const enc = device.createCommandEncoder();
    const pass = enc.beginRenderPass({ colorAttachments: [{ view: target.createView(), loadOp: 'clear', storeOp: 'store', clearValue: { r: 1, g: 0, b: 0, a: 1 } }] });
    pass.setPipeline(compPipeline);
    pass.setBindGroup(0, bind);
    pass.draw(3);
    pass.end();
    enc.copyTextureToBuffer({ texture: target }, { buffer: readback, bytesPerRow: 256 }, [W, H]);
    device.queue.submit([enc.finish()]);
  }
  await readback.mapAsync(GPUMapMode.READ);
  const mapped = readback.getMappedRange();
  const data = new Uint8Array(mapped);
  const diag = { mappedBytes: mapped.byteLength, firstBytes: Array.from(data.slice(0, 16)) };
  const px = (x, y) => {
    const o = y * 256 + x * 4;
    // bgra8unorm 时 R 在高字节；rgba8unorm 时 R 在低字节
    return format === 'bgra8unorm' ? [data[o + 2] / 255, data[o + 1] / 255] : [data[o] / 255, data[o + 1] / 255];
  };
  // 目标像素 (x,y) 对应源 uv = window.xy + ((x+0.5)/W, (y+0.5)/H) * window.zw
  // 必须在 unmap 之前取样：unmap 会让映射视图失效。
  const at = (x, y) => {
    const c = px(x, y);
    const expect = [0.5 + ((x + 0.5) / W) * 0.25, 0.25 + ((y + 0.5) / H) * 0.5];
    return { got: c.map((v) => Math.round(v * 1000) / 1000), expect: expect.map((v) => Math.round(v * 1000) / 1000) };
  };
  const samples = { topLeft: at(0, 0), center: at(25, 25), bottomRight: at(W - 1, H - 1) };
  let maxErr = 0;
  for (const s of Object.values(samples)) {
    maxErr = Math.max(maxErr, Math.abs(s.got[0] - s.expect[0]), Math.abs(s.got[1] - s.expect[1]));
  }
  readback.unmap();
  readback.destroy();
  uvBuf.destroy();
  target.destroy();
  src.destroy();
  return { samples, maxErr, pass: maxErr <= 0.01, diag, errors };
}

export async function run_present_cost({ adapter }) {
    const probe = await import('/src/modules/canvas/wgpu/wgpu-perf-probe.js');
    const { build_stroke_geometry } = await import('/src/modules/canvas/wgpu/wgpu-stroke-geometry.js');
    const { WGSL_STROKE_VERT, WGSL_STROKE_FRAG, WGSL_COMPOSITE_VERT, WGSL_COMPOSITE_FRAG } =
        await import('/src/modules/canvas/wgpu/wgpu-shaders.js');

    const device = await adapter.requestDevice({ requiredFeatures: ['timestamp-query'] });
    probe.probe_set_enabled(true);
    probe.probe_gpu_bind(device);

    const format = navigator.gpu.getPreferredCanvasFormat();
    const W = 1280, H = 720;
    const strokeCounts = [20, 200];

    // ---- 合成管线（真实 WGSL） ----
    const compModuleV = device.createShaderModule({ code: WGSL_COMPOSITE_VERT });
    const compModuleF = device.createShaderModule({ code: WGSL_COMPOSITE_FRAG });
    const compPipeline = device.createRenderPipeline({
        layout: 'auto',
        vertex: { module: compModuleV, entryPoint: 'vs_main' },
        fragment: { module: compModuleF, entryPoint: 'fs_main', targets: [{ format }] },
        primitive: { topology: 'triangle-list' },
    });
    const sampler = device.createSampler({ magFilter: 'linear', minFilter: 'linear' });

    // ---- 笔画管线（真实 WGSL + 真实几何） ----
    const strokeModuleV = device.createShaderModule({ code: WGSL_STROKE_VERT });
    const strokeModuleF = device.createShaderModule({ code: WGSL_STROKE_FRAG });
    const VBL = [
        { arrayStride: 8, attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x2' }] },
        { arrayStride: 8, attributes: [{ shaderLocation: 1, offset: 0, format: 'float32x2' }] },
        { arrayStride: 4, attributes: [{ shaderLocation: 2, offset: 0, format: 'float32' }] },
        { arrayStride: 4, attributes: [{ shaderLocation: 3, offset: 0, format: 'float32' }] },
        { arrayStride: 4, attributes: [{ shaderLocation: 4, offset: 0, format: 'uint32' }] },
    ];
    const strokePipeline = device.createRenderPipeline({
        layout: 'auto',
        vertex: { module: strokeModuleV, entryPoint: 'vs_main', buffers: VBL },
        fragment: {
            module: strokeModuleF, entryPoint: 'fs_main',
            targets: [{
                format,
                blend: {
                    color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
                    alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
                },
            }],
        },
        primitive: { topology: 'triangle-list', cullMode: 'none' },
    });
    const uniform = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const uniformBind = device.createBindGroup({
        layout: strokePipeline.getBindGroupLayout(0),
        entries: [{ binding: 0, resource: { buffer: uniform } }],
    });
    device.queue.writeBuffer(uniform, 0, new Float32Array([W, H, 1, 1, 0, 0, 0, 0]));

    const results = [];
    for (const dpr of [1, 2, 3, 4]) {
        const pw = Math.ceil(W * dpr), ph = Math.ceil(H * dpr);
        const offscreen = device.createTexture({
            size: [pw, ph], format,
            usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
        });
        const target = device.createTexture({
            size: [pw, ph], format, usage: GPUTextureUsage.RENDER_ATTACHMENT,
        });
        const offView = offscreen.createView();
        const targetView = target.createView();
        const compBind = device.createBindGroup({
            layout: compPipeline.getBindGroupLayout(0),
            entries: [{ binding: 0, resource: offView }, { binding: 1, resource: sampler }],
        });

        // present：全屏采样合成（与 wgpu-renderer 的 present pass 同管线同尺寸）
        const presentMs = await measure(probe, device, 5, (encoder) => {
            const pass = encoder.beginRenderPass({
                colorAttachments: [{ view: targetView, loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 0 } }],
                timestampWrites: probe.probe_gpu_pass_stamp('present'),
            });
            pass.setPipeline(compPipeline);
            pass.setBindGroup(0, compBind);
            pass.draw(3);
            pass.end();
        });

        // present-bbox：实时预览的子矩形呈现（交换链 = 笔画包络盒，uv 窗口采样离屏子区间）
        const bw = Math.ceil(300 * dpr), bh = Math.ceil(180 * dpr);
        const bboxTarget = device.createTexture({
            size: [bw, bh], format, usage: GPUTextureUsage.RENDER_ATTACHMENT,
        });
        const bboxUv = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        device.queue.writeBuffer(bboxUv, 0, new Float32Array([0.2, 0.3, bw / pw, bh / ph]));
        const bboxBind = device.createBindGroup({
            layout: compPipeline.getBindGroupLayout(0),
            entries: [
                { binding: 0, resource: offView },
                { binding: 1, resource: sampler },
                { binding: 2, resource: { buffer: bboxUv } },
            ],
        });
        const bboxView = bboxTarget.createView();
        const bboxMs = await measure(probe, device, 5, (encoder) => {
            const pass = encoder.beginRenderPass({
                colorAttachments: [{ view: bboxView, loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 0 } }],
                timestampWrites: probe.probe_gpu_pass_stamp('present-bbox'),
            });
            pass.setPipeline(compPipeline);
            pass.setBindGroup(0, bboxBind);
            pass.draw(3);
            pass.end();
        });
        bboxTarget.destroy();
        bboxUv.destroy();

        const row = {
            dpr, physical: `${pw}x${ph}`, pixels: pw * ph, presentMs, bboxPresentMs: bboxMs,
            bboxPixels: bw * bh, accumulate: {},
        };
        // accumulate：真实几何（按 dpr 缩放由 uniform 完成，这里只测光栅成本）
        for (const count of strokeCounts) {
            const strokes = make_strokes(count, W, H);
            const geometry = build_stroke_geometry(strokes, { lineCap: 'round', lineJoin: 'round', penEffectMode: 'off' });
            const group = geometry && geometry.draw;
            if (!group) { row.accumulate[count] = null; continue; }
            const mk = (name, bytes, usage) => {
                const buffer = device.createBuffer({ size: bytes, usage: usage | GPUBufferUsage.COPY_DST });
                device.queue.writeBuffer(buffer, 0, group[name]);
                return buffer;
            };
            const bufs = [
                mk('positions', group.positions.byteLength, GPUBufferUsage.VERTEX),
                mk('normals', group.normals.byteLength, GPUBufferUsage.VERTEX),
                mk('lineWidths', group.lineWidths.byteLength, GPUBufferUsage.VERTEX),
                mk('sides', group.sides.byteLength, GPUBufferUsage.VERTEX),
                mk('colors', group.colors.byteLength, GPUBufferUsage.VERTEX),
                mk('indices', group.indices.byteLength, GPUBufferUsage.INDEX),
            ];
            row.accumulate[count] = await measure(probe, device, 5, (encoder) => {
                const pass = encoder.beginRenderPass({
                    colorAttachments: [{ view: offView, loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 0 } }],
                    timestampWrites: probe.probe_gpu_pass_stamp('accumulate'),
                });
                pass.setPipeline(strokePipeline);
                pass.setBindGroup(0, uniformBind);
                pass.setVertexBuffer(0, bufs[0]);
                pass.setVertexBuffer(1, bufs[1]);
                pass.setVertexBuffer(2, bufs[2]);
                pass.setVertexBuffer(3, bufs[3]);
                pass.setVertexBuffer(4, bufs[4]);
                pass.setIndexBuffer(bufs[5], 'uint32');
                pass.drawIndexed(group.indexCount);
                pass.end();
            });
            for (const b of bufs) b.destroy();
        }
        row.presentUtilPct = presentMs === null ? null : (presentMs / FRAME_BUDGET_MS) * 100;
        results.push(row);
        offscreen.destroy();
        target.destroy();
    }
    const uvCheck = await uv_window_check(device, compPipeline, sampler, format);
    device.destroy();
    return { viewport: { width: W, height: H }, results, uvCheck, frameBudgetMs: FRAME_BUDGET_MS };
}
