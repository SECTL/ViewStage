/**
 * tests/helpers/fake-gpu.js — WebGPU 最小桩（新增 helper，不改动现有 helper 导出）
 *
 * 提供 navigator.gpu / GPUDevice / GPUCanvasContext 的最小可录制替身，
 * 使 wgpu-renderer 与 wgpu-annotation-layer 的「提交形状」可被断言：
 * configure / pipeline / bindGroup / beginRenderPass 次数 / drawIndexed / submit。
 *
 * 用法：
 *   const fake = createFakeGpu();                       // 正常桩
 *   const bad = createFakeGpu({ failDevice: true });    // requestDevice 拒绝
 *   installNavigator({ gpu: fake.gpu });                // 注入全局 navigator
 *   const canvas = createFakeAnnotationCanvas('webgpu');
 *
 * 可选 options（向后兼容扩展，缺省时行为逐字不变）：
 *   adapterLimits / deviceLimits —— limits 桩（如 { maxTextureDimension2D: 16384 }），
 *   分别注入 adapter.limits / device.limits；缺省均为 {}（上限未知）。
 *   fake.lastRequestDeviceDesc —— 最近一次 requestDevice 的实参（无实参 = null），
 *   供 requiredLimits 断言。
 */

/** 记录型 GPUDevice 替身 */
function createFakeDevice(log, options = {}) {
    const buffers = [];
    const textures = [];
    return {
        label: 'fake-device',
        features: new Set(),
        limits: { ...(options.deviceLimits || {}) },
        buffers,
        textures,
        queue: {
            writeBuffer(buffer, offset, data) {
                buffer.writes.push({ offset, bytes: data ? data.byteLength : 0 });
                log.push(['writeBuffer', buffer.label || '', offset, buffer.writes.length]);
            },
            submit(cmds) {
                log.push(['submit', Array.isArray(cmds) ? cmds.length : 0]);
            },
        },
        createBuffer(desc) {
            const buf = { label: desc.label || '', size: desc.size, usage: desc.usage, writes: [], destroyed: false };
            buf.destroy = () => { buf.destroyed = true; log.push(['destroyBuffer', buf.label]); };
            buffers.push(buf);
            log.push(['createBuffer', buf.label, buf.size, buf.usage]);
            return buf;
        },
        createShaderModule(desc) {
            log.push(['createShaderModule', desc.label || '', desc.code ? desc.code.length : 0]);
            return {
                label: desc.label || '',
                code: desc.code || '',
                getCompilationInfo: async () => ({ messages: [] }),
            };
        },
        createRenderPipeline(desc) {
            log.push(['createRenderPipeline', desc.label || '']);
            return {
                label: desc.label || '',
                desc,
                getBindGroupLayout(i) {
                    return { __fakeLayout: i, pipelineLabel: desc.label || '' };
                },
            };
        },
        createBindGroup(desc) {
            log.push(['createBindGroup', (desc.layout && desc.layout.pipelineLabel) || '', desc.entries.length]);
            return { layout: desc.layout, entries: desc.entries };
        },
        createTexture(desc) {
            const tex = {
                ...desc,
                views: [],
                createView() {
                    const v = { __fakeView: true, texture: tex };
                    tex.views.push(v);
                    return v;
                },
                destroy() { log.push(['destroyTexture', desc.label || '']); },
            };
            textures.push(tex);
            log.push(['createTexture', desc.label || '', desc.size[0], desc.size[1]]);
            return tex;
        },
        createSampler(desc) {
            log.push(['createSampler', desc && desc.magFilter ? desc.magFilter : '']);
            return { ...desc };
        },
        createCommandEncoder(desc) {
            log.push(['createCommandEncoder']);
            const passes = [];
            return {
                beginRenderPass(rpDesc) {
                    const att = rpDesc.colorAttachments[0];
                    log.push(['beginRenderPass', att.loadOp]);
                    const rec = {
                        loadOp: att.loadOp,
                        pipelines: [],
                        bindGroups: [],
                        vertexBuffers: [],
                        draws: [],
                        scissors: [],
                        ended: false,
                    };
                    passes.push(rec);
                    return {
                        setPipeline(p) { rec.pipelines.push(p); log.push(['setPipeline', p && p.label ? p.label : '']); },
                        setBindGroup(i, g) { rec.bindGroups[i] = g; log.push(['setBindGroup', i]); },
                        setVertexBuffer(slot, buf) { rec.vertexBuffers[slot] = buf; log.push(['setVertexBuffer', slot, buf && buf.label ? buf.label : '']); },
                        setIndexBuffer(buf, fmt) { rec.indexBuffer = buf; rec.indexFormat = fmt; log.push(['setIndexBuffer', buf && buf.label ? buf.label : '', fmt]); },
                        draw(n) { rec.draws.push({ type: 'draw', count: n }); log.push(['draw', n]); },
                        drawIndexed(n, instances, firstIndex, baseVertex, firstInstance) {
                            rec.draws.push({ type: 'drawIndexed', count: n, instances, firstIndex, baseVertex, firstInstance });
                            log.push(['drawIndexed', n]);
                        },
                        setScissorRect(x, y, w, h) {
                            rec.scissors.push({ x, y, w, h });
                            log.push(['setScissorRect', x, y, w, h]);
                        },
                        end() { rec.ended = true; log.push(['endPass']); },
                    };
                },
                finish() { log.push(['finish', passes.length]); return { __fakeCommands: passes }; },
            };
        },
        destroy() { log.push(['destroyDevice']); },
        ...(options.failDevice ? {} : {}),
    };
}

/**
 * 创建 WebGPU 桩族。
 * @param {Object} [options]
 * @param {boolean} [options.failDevice] - requestDevice 拒绝（用于回退测试）
 * @param {boolean} [options.noAdapter] - requestAdapter 返回 null
 * @param {Object} [options.adapterLimits] - adapter.limits 桩（如 { maxTextureDimension2D: 16384 }）；缺省 {}
 * @param {Object} [options.deviceLimits] - device.limits 桩；缺省 {}
 */
export function createFakeGpu(options = {}) {
    const log = [];
    const device = createFakeDevice(log, options);
    let lastRequestDeviceDesc = null;   // 最近一次 requestDevice 的实参（无实参 = null）
    const adapter = {
        features: new Set(),
        limits: { ...(options.adapterLimits || {}) },
        isFallbackAdapter: false,
        requestDevice: async (desc) => {
            if (options.failDevice) throw new Error('fake: requestDevice 失败');
            lastRequestDeviceDesc = desc ?? null;
            return device;
        },
    };
    const gpu = {
        requestAdapter: async () => (options.noAdapter ? null : adapter),
        getPreferredCanvasFormat: () => 'bgra8unorm',
    };
    return {
        gpu, adapter, device, log,
        get lastRequestDeviceDesc() { return lastRequestDeviceDesc; },
    };
}

/** 记录型 WebGPU canvas context 替身 */
function createFakeWebgpuContext(log) {
    let configured = null;
    return {
        configure(opts) {
            configured = opts;
            log.push(['configure', opts.format, opts.alphaMode]);
        },
        unconfigure() {
            configured = null;
            log.push(['unconfigure']);
        },
        get configured() { return configured; },
        getCurrentTexture() {
            log.push(['getCurrentTexture']);
            return {
                width: 0,
                height: 0,
                createView: () => ({ __fakeTextureView: true }),
            };
        },
    };
}

/**
 * 创建带 WebGPU / Canvas2D 双上下文的最小 canvas 替身。
 * @param {'webgpu'|'canvas2d'|'both'} kind
 * @param {Array} [log] - 记录数组（默认新数组）
 */
export function createFakeAnnotationCanvas(kind = 'webgpu', log = []) {
    return {
        width: 0,
        height: 0,
        style: {},
        _log: log,
        get webgpuContext() { return this._webgpuCtx || null; },
        getContext(type) {
            if (type === 'webgpu' && (kind === 'webgpu' || kind === 'both')) {
                if (!this._webgpuCtx) this._webgpuCtx = createFakeWebgpuContext(this._log);
                return this._webgpuCtx;
            }
            if (type === '2d' && (kind === 'canvas2d' || kind === 'both')) {
                // 2d 上下文由调用方（测试）自行注入 recording ctx
                return this._ctx2d || null;
            }
            return null;
        },
    };
}

/** 直接取 context 记录数组（便捷方法） */
export function fakeLog(fakeOrCanvas) {
    return fakeOrCanvas.log || fakeOrCanvas._log || [];
}