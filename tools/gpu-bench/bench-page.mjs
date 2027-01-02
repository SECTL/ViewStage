/**
 * ViewStage GPU benchmark page (runs inside Edge, driven by run-edge.mjs).
 *
 * It imports the real renderer + perf probe from src/ over HTTP, renders a
 * synthetic stroke workload, and publishes a JSON-serializable result on
 * window.__BENCH_RESULT__. The CDP driver polls that global.
 *
 * No src/ changes are needed to get GPU timings: the probe only activates
 * timestamp-query when the device exposes it, and the renderer requests its
 * device without features. We therefore wrap requestDevice at the page level
 * (this file only) to add requiredFeatures: ['timestamp-query'] when the
 * adapter supports it.
 */

const params = new URLSearchParams(location.search);
const workloadName = params.get('workload') || 'smoke';
const statusEl = document.getElementById('status');
const steps = [];

function note(message) {
    steps.push(String(message));
    if (statusEl) statusEl.textContent = steps.join('\n');
    console.log('[bench]', message);
}

function publish(result) {
    window.__BENCH_RESULT__ = result;
}

// ---------------- helpers ----------------

function feature_list(features) {
    if (!features) return [];
    if (typeof features[Symbol.iterator] === 'function') return [...features];
    const out = [];
    if (typeof features.forEach === 'function') features.forEach((f) => out.push(f));
    return out;
}

async function read_adapter_info(adapter) {
    const info = {};
    let source = adapter.info || null;
    if (!source && typeof adapter.requestAdapterInfo === 'function') {
        try { source = await adapter.requestAdapterInfo(); } catch { source = null; }
    }
    if (source) {
        for (const key of ['vendor', 'architecture', 'device', 'description', 'subgroupMinSize', 'subgroupMaxSize']) {
            if (source[key] !== undefined && source[key] !== null) info[key] = source[key];
        }
    }
    const limits = {};
    if (adapter.limits) {
        for (const key of ['maxTextureDimension2D', 'maxBufferSize', 'maxStorageBufferBindingSize',
            'maxVertexBuffers', 'maxVertexAttributes']) {
            try { if (adapter.limits[key] !== undefined) limits[key] = adapter.limits[key]; } catch { /* unsupported */ }
        }
    }
    info.features = feature_list(adapter.features);
    info.limits = limits;
    info.isFallbackAdapter = adapter.isFallbackAdapter ?? null;
    return info;
}

function with_required_features(desc, features) {
    const base = desc || {};
    const required = new Set(Array.isArray(base.requiredFeatures) ? base.requiredFeatures : []);
    for (const feature of features) required.add(feature);
    return { ...base, requiredFeatures: [...required] };
}

function patch_request_device(target, features) {
    try {
        const original = target.requestDevice;
        if (typeof original !== 'function') return false;
        const wrapped = function requestDevice(desc = {}) {
            return original.call(this, with_required_features(desc, features));
        };
        Object.defineProperty(target, 'requestDevice', { value: wrapped, configurable: true, writable: true });
        return target.requestDevice === wrapped;
    } catch {
        return false;
    }
}

/**
 * Make every adapter in this realm request `features` on requestDevice.
 * Patches the adapter prototype first (the renderer requests its own adapter
 * later), falling back to the instance plus caching it for requestAdapter.
 */
function request_extra_features(adapter, features) {
    if (!features.length) return false;
    const proto = Object.getPrototypeOf(adapter);
    if (proto && patch_request_device(proto, features)) return true;
    if (patch_request_device(adapter, features)) {
        try {
            const gpu = navigator.gpu;
            gpu.requestAdapter = async () => adapter;
            return true;
        } catch {
            return false;
        }
    }
    return false;
}

function round(value) {
    return typeof value === 'number' && Number.isFinite(value) ? Math.round(value * 1e6) / 1e6 : value;
}

function round_map(object) {
    const out = {};
    for (const key in object || {}) out[key] = round(object[key]);
    return out;
}

function round_stats(stats) {
    if (!stats) return null;
    const out = { ...stats };
    for (const key of ['samples', 'min', 'max', 'avg', 'p50', 'p95']) {
        if (key in out) out[key] = round(out[key]);
    }
    return out;
}

function median(values) {
    if (!values.length) return null;
    const sorted = values.slice().sort((a, b) => a - b);
    const mid = sorted.length >> 1;
    return sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
}

// ---------------- workloads ----------------

const VIEW_WIDTH = 1280;
const VIEW_HEIGHT = 720;

/** ~count synthetic polyline strokes: chains of {fromX,fromY,toX,toY}. */
function make_strokes(count) {
    const palette = ['#3498db', '#e74c3c', '#2ecc71', '#f1c40f', '#9b59b6', '#1abc9c', '#e67e22', '#ecf0f1'];
    const strokes = [];
    for (let i = 0; i < count; i++) {
        const points = [];
        const segments = 14;
        let x = 60 + (i % 5) * 180;
        let y = 90 + Math.floor(i / 5) * 150;
        for (let k = 0; k < segments; k++) {
            const nextX = x + 26;
            const nextY = y + Math.sin((k + i * 2) * 0.55) * 22 + Math.cos(k * 0.3 + i) * 6;
            points.push({ fromX: x, fromY: y, toX: nextX, toY: nextY });
            x = nextX;
            y = nextY;
        }
        strokes.push({ type: 'draw', points, lineWidth: 3 + (i % 6), color: palette[i % palette.length] });
    }
    return strokes;
}

/**
 * Page-only workaround for a timestamp-query quirk on this machine:
 * when a submission contains a pass targeting the canvas swapchain texture,
 * Intel/D3D12 timestamps for the whole submission come back as zeros (or
 * stale values). We keep the canvas context configured, but hand the renderer
 * an ordinary RENDER_ATTACHMENT texture of the same size/format instead of the
 * swapchain image, so the composite pass still runs while timestamps work.
 * Nothing under src/ is changed.
 */
function detach_swapchain() {
    const proto = GPUCanvasContext.prototype;
    const originalConfigure = proto.configure;
    const originalGetCurrentTexture = proto.getCurrentTexture;
    proto.configure = function configure(descriptor) {
        this.__benchDevice = descriptor && descriptor.device;
        this.__benchFormat = descriptor && descriptor.format;
        this.__benchTexture = null;
        return originalConfigure.call(this, descriptor);
    };
    proto.getCurrentTexture = function getCurrentTexture() {
        window.__BENCH_SWAPCHAIN_CALLS__ = (window.__BENCH_SWAPCHAIN_CALLS__ || 0) + 1;
        const device = this.__benchDevice;
        if (!device) return originalGetCurrentTexture.call(this);
        const canvas = this.canvas;
        const width = Math.max(1, canvas.width || 1);
        const height = Math.max(1, canvas.height || 1);
        let texture = this.__benchTexture;
        if (!texture || texture.width !== width || texture.height !== height) {
            texture?.destroy?.();
            texture = device.createTexture({
                size: [width, height],
                format: this.__benchFormat || navigator.gpu.getPreferredCanvasFormat(),
                usage: GPUTextureUsage.RENDER_ATTACHMENT,
            });
            this.__benchTexture = texture;
        }
        return texture;
    };
}

async function run_smoke({ adapter, timestampQueryAvailable }) {
    const { create_wgpu_renderer } = await import('/src/modules/canvas/wgpu/wgpu-renderer.js');
    const probe = await import('/src/modules/canvas/wgpu/wgpu-perf-probe.js');
    note('renderer + probe modules imported');

    const canvas = document.getElementById('stage');
    if (!canvas) throw new Error('missing #stage canvas');
    canvas.width = VIEW_WIDTH;
    canvas.height = VIEW_HEIGHT;
    detach_swapchain();

    // TEMP variant: use a fake canvas whose context only hands out plain textures.
    let fakeDevice = null;
    let fakeFormat = null;
    let fakeTexture = null;
    const useFakeCanvas = params.get('canvas') === 'fake';
    if (useFakeCanvas) {
        const fakeContext = {
            configure(descriptor) {
                fakeDevice = descriptor.device;
                fakeFormat = descriptor.format;
            },
            getCurrentTexture() {
                if (!fakeTexture) {
                    fakeTexture = fakeDevice.createTexture({
                        size: [VIEW_WIDTH, VIEW_HEIGHT],
                        format: fakeFormat,
                        usage: GPUTextureUsage.RENDER_ATTACHMENT,
                    });
                }
                return fakeTexture;
            },
            unconfigure() {},
        };
        // eslint-disable-next-line no-global-assign
        canvas.getContext = () => fakeContext;
    }

    // TEMP diagnostic: capture pass descriptors.
    const passDescs = [];
    const originalBeginRenderPass = GPUCommandEncoder.prototype.beginRenderPass;
    GPUCommandEncoder.prototype.beginRenderPass = function (desc) {
        passDescs.push({
            label: desc && desc.label,
            hasTimestampWrites: !!(desc && desc.timestampWrites),
            beginning: desc && desc.timestampWrites ? desc.timestampWrites.beginningOfPassWriteIndex : null,
            end: desc && desc.timestampWrites ? desc.timestampWrites.endOfPassWriteIndex : null,
        });
        return originalBeginRenderPass.call(this, desc);
    };

    const renderer = create_wgpu_renderer(canvas, {});
    if (!renderer.available) throw new Error(`WebGPU renderer unavailable: ${renderer.reason || 'unknown reason'}`);
    // TEMP diagnostic: capture the device the renderer actually creates.
    const createdDevices = [];
    const adapterProto = Object.getPrototypeOf(adapter);
    const previousRequestDevice = adapterProto.requestDevice;
    adapterProto.requestDevice = function (desc) {
        const promise = previousRequestDevice.call(this, desc);
        promise.then((device) => createdDevices.push(device));
        return promise;
    };
    renderer.resize(VIEW_WIDTH, VIEW_HEIGHT, 1);
    const initialized = await renderer.init();
    if (!initialized) throw new Error(`WebGPU renderer init failed: ${renderer.init_error?.message || 'unknown error'}`);
    note('renderer initialized');

    probe.probe_set_enabled(true);
    const strokeCount = Math.max(1, Number(params.get('strokes') || 20));
    const strokes = make_strokes(strokeCount);
    const frameWallMs = [];
    const FRAME_COUNT = 8;
    for (let frame = 0; frame < FRAME_COUNT; frame++) {
        const started = performance.now();
        const ok = await renderer.render_strokes(strokes, {});
        frameWallMs.push(performance.now() - started);
        if (!ok) throw new Error(`render_strokes returned false on frame ${frame}`);
    }
    note(`rendered ${FRAME_COUNT} frames`);

    // TEMP diagnostic: run one probe-stamped frame on the renderer's own device.
    const capturedDevice = createdDevices[0] || null;
    let postCheck = null;
    let capturedHasTimestamp = null;
    if (capturedDevice) {
        capturedHasTimestamp = capturedDevice.features.has('timestamp-query');
        probe.probe_frame_begin();
        const encoder = capturedDevice.createCommandEncoder();
        const texture = capturedDevice.createTexture({
            size: [64, 64], format: navigator.gpu.getPreferredCanvasFormat(),
            usage: GPUTextureUsage.RENDER_ATTACHMENT,
        });
        const stamp = probe.probe_gpu_pass_stamp('post-check');
        const desc = { colorAttachments: [{ view: texture.createView(), loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 } }] };
        const pass = encoder.beginRenderPass(stamp ? { ...desc, timestampWrites: stamp } : desc);
        pass.end();
        capturedDevice.queue.submit([encoder.finish()]);
        postCheck = await probe.probe_gpu_collect(capturedDevice);
        probe.probe_frame_end();
        texture.destroy();
    }

    const snapshot = probe.probe_snapshot();
    const timestampQuery = probe.probe_gpu_active();
    const frames = snapshot.ring.map((frame) => ({
        index: frame.index,
        cpuMs: round(frame.cpuMs),
        gpuMs: frame.gpuMs ? round(frame.gpuMs.total) : null,
        passes: frame.gpuMs ? round_map(frame.gpuMs.passes) : null,
        phases: round_map(frame.phases),
    }));

    const gpuValues = frames.map((f) => f.gpuMs).filter((v) => typeof v === 'number' && v > 0);
    const cpuValues = frames.map((f) => f.cpuMs).filter((v) => typeof v === 'number' && Number.isFinite(v));
    const gpuMs = median(gpuValues) ?? 0;
    const cpuMs = median(cpuValues) ?? 0;

    renderer.destroy();

    return {
        gpuMs,
        cpuMs,
        // Convention: share of a 60 Hz frame budget (16.667 ms) spent on the GPU.
        gpuUtilPct: round((gpuMs / (1000 / 60)) * 100),
        timestampQuery,
        timestampQueryAvailable,
        viewport: { width: VIEW_WIDTH, height: VIEW_HEIGHT, dpr: 1 },
        frameCount: FRAME_COUNT,
        frames,
        wallMs: { median: round(median(frameWallMs) ?? 0), all: frameWallMs.map(round) },
        passDescs: passDescs.slice(0, 8),
        swapchainCalls: window.__BENCH_SWAPCHAIN_CALLS__ || 0,
        postCheck,
        capturedHasTimestamp,
        probe: {
            frames: snapshot.frames,
            summary: {
                gpuMs: round_stats(snapshot.summary.gpuMs),
                cpuMs: round_stats(snapshot.summary.cpuMs),
                phases: Object.fromEntries(
                    Object.entries(snapshot.summary.phases || {}).map(([key, stats]) => [key, round_stats(stats)]),
                ),
            },
            counts: snapshot.counts,
        },
    };
}

async function run_timestamp_probe({ adapter, timestampQueryAvailable }) {
    if (!timestampQueryAvailable) throw new Error('timestamp-query is not available on this adapter');
    const device = await adapter.requestDevice({ requiredFeatures: ['timestamp-query'] });
    const querySet = device.createQuerySet({ type: 'timestamp', count: 4 });
    const resolve = device.createBuffer({
        size: 32, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
    });
    const readback = device.createBuffer({
        size: 32, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
    const texture = device.createTexture({
        size: [64, 64], format: 'rgba8unorm', usage: GPUTextureUsage.RENDER_ATTACHMENT,
    });
    const view = texture.createView();
    const encoder = device.createCommandEncoder();
    for (let i = 0; i < 2; i++) {
        const pass = encoder.beginRenderPass({
            colorAttachments: [{ view, loadOp: 'clear', storeOp: 'store', clearValue: { r: i, g: 0, b: 0, a: 1 } }],
            timestampWrites: { querySet, beginningOfPassWriteIndex: i * 2, endOfPassWriteIndex: i * 2 + 1 },
        });
        pass.end();
    }
    encoder.resolveQuerySet(querySet, 0, 4, resolve, 0);
    encoder.copyBufferToBuffer(resolve, 0, readback, 0, 32);
    device.queue.submit([encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    const timestamps = new BigInt64Array(readback.getMappedRange());
    const raw = [0, 1, 2, 3].map((i) => Number(timestamps[i]));
    readback.unmap();
    readback.destroy();
    resolve.destroy();
    texture.destroy();
    device.destroy();
    return {
        raw,
        diffs: [raw[1] - raw[0], raw[3] - raw[2]],
        timestampPeriod: adapter.info ? adapter.info.timestampPeriod : undefined,
    };
}

async function run_probe_debug({ adapter }) {
    const probe = await import('/src/modules/canvas/wgpu/wgpu-perf-probe.js');
    const device = await adapter.requestDevice({ requiredFeatures: ['timestamp-query'] });
    probe.probe_set_enabled(true);
    const bound = probe.probe_gpu_bind(device);
    const texture = device.createTexture({
        size: [256, 256], format: 'rgba8unorm', usage: GPUTextureUsage.RENDER_ATTACHMENT,
    });
    const view = texture.createView();
    const module = device.createShaderModule({
        code: `
            @vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
                var p = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
                return vec4f(p[i], 0.0, 1.0);
            }
            @fragment fn fs() -> @location(0) vec4f {
                var acc = 0.0;
                for (var i = 0u; i < 500u; i++) { acc += sin(f32(i) * 0.001); }
                return vec4f(acc, 0.0, 0.0, 1.0);
            }`,
    });
    const pipeline = device.createRenderPipeline({
        layout: 'auto',
        vertex: { module, entryPoint: 'vs' },
        fragment: { module, entryPoint: 'fs', targets: [{ format: 'rgba8unorm' }] },
        primitive: { topology: 'triangle-list' },
    });
    const results = [];
    for (let i = 0; i < 3; i++) {
        probe.probe_frame_begin();
        const encoder = device.createCommandEncoder();
        const desc = { colorAttachments: [{ view, loadOp: 'clear', storeOp: 'store', clearValue: { r: 1, g: 0, b: 0, a: 1 } }] };
        const stamp = probe.probe_gpu_pass_stamp('test');
        const pass = encoder.beginRenderPass(stamp ? { ...desc, timestampWrites: stamp } : desc);
        if (i > 0) {
            pass.setPipeline(pipeline);
            pass.draw(3);
        }
        pass.end();
        device.queue.submit([encoder.finish()]);
        results.push(await probe.probe_gpu_collect(device));
        probe.probe_frame_end();
    }
    const snapshot = probe.probe_snapshot();
    texture.destroy();
    device.destroy();
    return { bound, results, gpuSummary: snapshot.summary.gpuMs, frames: snapshot.ring.map((f) => f.gpuMs) };
}

async function run_probe_debug2({ adapter }) {
    const probe = await import('/src/modules/canvas/wgpu/wgpu-perf-probe.js');
    const device = await adapter.requestDevice({ requiredFeatures: ['timestamp-query'] });
    const canvas = document.getElementById('stage');
    canvas.width = 1280;
    canvas.height = 720;
    const context = canvas.getContext('webgpu');
    const format = navigator.gpu.getPreferredCanvasFormat();
    context.configure({ device, format, alphaMode: 'premultiplied' });
    probe.probe_set_enabled(true);
    probe.probe_gpu_bind(device);

    const makeTarget = () => device.createTexture({
        size: [1280, 720], format, usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    const offscreen = makeTarget();
    const plain = makeTarget();
    const module = device.createShaderModule({
        code: `
            @vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
                var p = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
                return vec4f(p[i], 0.0, 1.0);
            }
            @fragment fn fs() -> @location(0) vec4f { return vec4f(0.25, 0.5, 0.75, 1.0); }`,
    });
    const pipeline = device.createRenderPipeline({
        layout: 'auto',
        vertex: { module, entryPoint: 'vs' },
        fragment: { module, entryPoint: 'fs', targets: [{ format }] },
        primitive: { topology: 'triangle-list' },
    });

    const uniformBuffer = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const bigVertexBuffer = device.createBuffer({ size: 21000 * 8, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(bigVertexBuffer, 0, new Float32Array(21000 * 2));
    device.queue.writeBuffer(uniformBuffer, 0, new Float32Array(8));

    const variants = {};
    const runVariant = async (label, targets, { writeBuffer = false, heavyDraw = false } = {}) => {
        const totals = [];
        for (let frame = 0; frame < 2; frame++) {
            probe.probe_frame_begin();
            if (writeBuffer) device.queue.writeBuffer(uniformBuffer, 0, new Float32Array(8));
            const encoder = device.createCommandEncoder();
            for (const [name, view] of targets) {
                const stamp = probe.probe_gpu_pass_stamp(name);
                const desc = { colorAttachments: [{ view, loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 0 } }] };
                const pass = encoder.beginRenderPass(stamp ? { ...desc, timestampWrites: stamp } : desc);
                pass.setPipeline(pipeline);
                if (heavyDraw) {
                    pass.setVertexBuffer(0, bigVertexBuffer);
                    pass.draw(20000);
                } else {
                    pass.draw(3);
                }
                pass.end();
            }
            device.queue.submit([encoder.finish()]);
            const collected = await probe.probe_gpu_collect(device);
            probe.probe_frame_end();
            totals.push(collected);
        }
        variants[label] = totals;
    };

    await runVariant('both-plain', [['accumulate', offscreen.createView()], ['present', plain.createView()]]);
    await runVariant('both-plain-writebuffer', [['accumulate', offscreen.createView()], ['present', plain.createView()]], { writeBuffer: true });
    await runVariant('both-plain-heavy', [['accumulate', offscreen.createView()], ['present', plain.createView()]], { heavyDraw: true });
    await runVariant('both-plain-heavy-write', [['accumulate', offscreen.createView()], ['present', plain.createView()]], { heavyDraw: true, writeBuffer: true });
    offscreen.destroy();
    plain.destroy();
    bigVertexBuffer.destroy();
    uniformBuffer.destroy();
    device.destroy();
    return { format, variants };
}

async function run_probe_debug3({ adapter }) {
    const probe = await import('/src/modules/canvas/wgpu/wgpu-perf-probe.js');
    const { build_stroke_geometry } = await import('/src/modules/canvas/wgpu/wgpu-stroke-geometry.js');
    const { WGSL_STROKE_VERT, WGSL_STROKE_FRAG, WGSL_COMPOSITE_VERT, WGSL_COMPOSITE_FRAG } = await import('/src/modules/canvas/wgpu/wgpu-shaders.js');
    const device = await adapter.requestDevice({ requiredFeatures: ['timestamp-query'] });
    const format = navigator.gpu.getPreferredCanvasFormat();
    probe.probe_set_enabled(true);
    probe.probe_gpu_bind(device);

    const W = 1280, H = 720;
    const VBL = [
        { arrayStride: 8, attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x2' }] },
        { arrayStride: 8, attributes: [{ shaderLocation: 1, offset: 0, format: 'float32x2' }] },
        { arrayStride: 4, attributes: [{ shaderLocation: 2, offset: 0, format: 'float32' }] },
        { arrayStride: 4, attributes: [{ shaderLocation: 3, offset: 0, format: 'float32' }] },
        { arrayStride: 4, attributes: [{ shaderLocation: 4, offset: 0, format: 'uint32' }] },
    ];
    const BLEND = {
        color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
        alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
    };
    const strokeVert = device.createShaderModule({ code: WGSL_STROKE_VERT });
    const strokeFrag = device.createShaderModule({ code: WGSL_STROKE_FRAG });
    const compVert = device.createShaderModule({ code: WGSL_COMPOSITE_VERT });
    const compFrag = device.createShaderModule({ code: WGSL_COMPOSITE_FRAG });
    const drawPipeline = device.createRenderPipeline({
        layout: 'auto',
        vertex: { module: strokeVert, entryPoint: 'vs_main', buffers: VBL },
        fragment: { module: strokeFrag, entryPoint: 'fs_main', targets: [{ format, blend: BLEND }] },
        primitive: { topology: 'triangle-list', cullMode: 'none' },
    });
    const compPipeline = device.createRenderPipeline({
        layout: 'auto',
        vertex: { module: compVert, entryPoint: 'vs_main' },
        fragment: { module: compFrag, entryPoint: 'fs_main', targets: [{ format }] },
        primitive: { topology: 'triangle-list', cullMode: 'none' },
    });

    const off = device.createTexture({ size: [W, H], format, usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC });
    const offView = off.createView();
    const presentTex = device.createTexture({ size: [W, H], format, usage: GPUTextureUsage.RENDER_ATTACHMENT });
    const presentView = presentTex.createView();
    const uniform = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const sampler = device.createSampler({ magFilter: 'linear', minFilter: 'linear' });
    const drawBind = device.createBindGroup({ layout: drawPipeline.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uniform } }] });
    const compBind = device.createBindGroup({ layout: compPipeline.getBindGroupLayout(0), entries: [{ binding: 0, resource: offView }, { binding: 1, resource: sampler }] });

    const geometry = build_stroke_geometry(make_strokes(20), { lineCap: 'round', lineJoin: 'round' });
    const group = geometry.draw;
    const makeBuffer = (data, usage) => {
        const size = Math.max(4, Math.ceil(data.byteLength / 4) * 4);
        const buffer = device.createBuffer({ size, usage: usage | GPUBufferUsage.COPY_DST });
        device.queue.writeBuffer(buffer, 0, data);
        return buffer;
    };
    const buffers = {
        positions: makeBuffer(group.positions, GPUBufferUsage.VERTEX),
        normals: makeBuffer(group.normals, GPUBufferUsage.VERTEX),
        widths: makeBuffer(group.lineWidths, GPUBufferUsage.VERTEX),
        sides: makeBuffer(group.sides, GPUBufferUsage.VERTEX),
        colors: makeBuffer(group.colors, GPUBufferUsage.VERTEX),
        indices: makeBuffer(group.indices, GPUBufferUsage.INDEX),
    };
    const simpleModule = device.createShaderModule({
        code: `
            @vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
                var p = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
                return vec4f(p[i], 0.0, 1.0);
            }
            @fragment fn fs() -> @location(0) vec4f { return vec4f(0.2, 0.4, 0.6, 1.0); }`,
    });
    const simplePipeline = device.createRenderPipeline({
        layout: 'auto',
        vertex: { module: simpleModule, entryPoint: 'vs' },
        fragment: { module: simpleModule, entryPoint: 'fs', targets: [{ format }] },
        primitive: { topology: 'triangle-list' },
    });

    const variants = {};
    const off2 = device.createTexture({ size: [W, H], format, usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING });
    const off2View = off2.createView();
    const compBindOther = device.createBindGroup({
        layout: compPipeline.getBindGroupLayout(0),
        entries: [{ binding: 0, resource: off2View }, { binding: 1, resource: sampler }],
    });
    const sampleModule = device.createShaderModule({
        code: `
            @group(0) @binding(0) var t : texture_2d<f32>;
            @group(0) @binding(1) var s : sampler;
            @vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
                var p = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
                return vec4f(p[i], 0.0, 1.0);
            }
            @fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
                return textureSample(t, s, pos.xy / vec2f(${W}.0, ${H}.0));
            }`,
    });
    const samplePipeline = device.createRenderPipeline({
        layout: 'auto',
        vertex: { module: sampleModule, entryPoint: 'vs' },
        fragment: { module: sampleModule, entryPoint: 'fs', targets: [{ format }] },
        primitive: { topology: 'triangle-list' },
    });
    const sampleBind = device.createBindGroup({
        layout: samplePipeline.getBindGroupLayout(0),
        entries: [{ binding: 0, resource: offView }, { binding: 1, resource: sampler }],
    });
    const makeCompVariant = (label, fragmentCode) => {
        const module = device.createShaderModule({
            code: WGSL_COMPOSITE_VERT + '\n' + fragmentCode,
        });
        const pipeline = device.createRenderPipeline({
            layout: 'auto',
            vertex: { module, entryPoint: 'vs_main' },
            fragment: { module, entryPoint: 'fs_main', targets: [{ format }] },
            primitive: { topology: 'triangle-list', cullMode: 'none' },
        });
        const bind = device.createBindGroup({
            layout: pipeline.getBindGroupLayout(0),
            entries: [{ binding: 0, resource: offView }, { binding: 1, resource: sampler }],
        });
        return { label, pipeline, bind };
    };
    const compVariants = [
        makeCompVariant('comp-sample', `
            @group(0) @binding(0) var comp_tex : texture_2d<f32>;
            @group(0) @binding(1) var comp_samp : sampler;
            @fragment fn fs_main(in : CompositeOut) -> @location(0) vec4<f32> {
                return textureSample(comp_tex, comp_samp, in.uv);
            }`),
        makeCompVariant('comp-sample-level', `
            @group(0) @binding(0) var comp_tex : texture_2d<f32>;
            @group(0) @binding(1) var comp_samp : sampler;
            @fragment fn fs_main(in : CompositeOut) -> @location(0) vec4<f32> {
                return textureSampleLevel(comp_tex, comp_samp, in.uv, 0.0);
            }`),
        makeCompVariant('comp-uv', `
            @fragment fn fs_main(in : CompositeOut) -> @location(0) vec4<f32> {
                return vec4<f32>(in.uv, 0.0, 1.0);
            }`),
        makeCompVariant('comp-const', `
            @fragment fn fs_main(in : CompositeOut) -> @location(0) vec4<f32> {
                return vec4<f32>(0.1, 0.2, 0.3, 1.0);
            }`),
    ];
    const runPipelineVariant = async (label, pipeline, bind) => {
        const results = [];
        for (let frame = 0; frame < 2; frame++) {
            probe.probe_frame_begin();
            const encoder = device.createCommandEncoder();
            const stampA = probe.probe_gpu_pass_stamp('accumulate');
            const passA = encoder.beginRenderPass({
                colorAttachments: [{ view: offView, loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 0 } }],
                ...(stampA ? { timestampWrites: stampA } : {}),
            });
            passA.setPipeline(drawPipeline);
            passA.setBindGroup(0, drawBind);
            passA.setVertexBuffer(0, buffers.positions);
            passA.setVertexBuffer(1, buffers.normals);
            passA.setVertexBuffer(2, buffers.widths);
            passA.setVertexBuffer(3, buffers.sides);
            passA.setVertexBuffer(4, buffers.colors);
            passA.setIndexBuffer(buffers.indices, 'uint32');
            passA.drawIndexed(group.indexCount);
            passA.end();
            const stampB = probe.probe_gpu_pass_stamp('present');
            const passB = encoder.beginRenderPass({
                colorAttachments: [{ view: presentView, loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 0 } }],
                ...(stampB ? { timestampWrites: stampB } : {}),
            });
            passB.setPipeline(pipeline);
            passB.setBindGroup(0, bind);
            passB.draw(3);
            passB.end();
            device.queue.submit([encoder.finish()]);
            results.push(await probe.probe_gpu_collect(device));
            probe.probe_frame_end();
        }
        variants[label] = (variants[label] || []).concat(results);
    };
    for (let round = 0; round < 2; round++) {
        for (const variant of compVariants) {
            await runPipelineVariant(variant.label, variant.pipeline, variant.bind);
        }
    }
    const snapshot = probe.probe_snapshot();
    off.destroy();
    off2.destroy();
    presentTex.destroy();
    device.destroy();
    return { indexCount: group.indexCount, variants, summary: snapshot.summary.gpuMs };
}

const WORKLOADS = {
    smoke: run_smoke,
    'timestamp-probe': run_timestamp_probe,
    'probe-debug': run_probe_debug,
    'probe-debug2': run_probe_debug2,
    'probe-debug3': run_probe_debug3,
    throughput: async ({ adapter }) => (await import('./throughput.mjs')).run_throughput({ adapter, params }),
    'present-cost': async ({ adapter }) => (await import('./present-cost.mjs')).run_present_cost({ adapter }),
    corpus: async ({ adapter }) => (await import('/tests/canvas/wgpu/bench/gpu-workload.mjs')).run_gpu_corpus({
        filter: params.get('filter') || null,
        repeat: Number(params.get('repeat') || 1),
    }),
    preview: async () => (await import('/tests/canvas/wgpu/bench/gpu-workload.mjs')).run_preview_probe({
        canvasW: Number(params.get('w') || 1280),
        canvasH: Number(params.get('h') || 720),
        dpr: Number(params.get('dpr') || 1),
        historyCount: Number(params.get('history') || 50),
        segments: Number(params.get('segments') || 20),
        segmentType: params.get('kind') === 'erase' ? 'erase' : 'draw',
    }),
    'zoom-buffer': async () => (await import('/tests/canvas/wgpu/bench/gpu-workload.mjs')).run_zoom_buffer_probe({
        canvasW: Number(params.get('w') || 3840),
        canvasH: Number(params.get('h') || 2160),
        strokes: Number(params.get('strokes') || 1000),
        frames: Number(params.get('frames') || 20),
        scaleFrom: Number(params.get('from') || 4),
        scaleTo: Number(params.get('to') || 0.5),
        buffer: params.get('buffer') !== 'off',
    }),
};

// ---------------- main ----------------

(async () => {
    try {
        if (!navigator.gpu) {
            publish({ workload: workloadName, error: 'navigator.gpu is not available in this browser context' });
            return;
        }
        const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
        if (!adapter) {
            publish({ workload: workloadName, error: 'navigator.gpu.requestAdapter() returned null' });
            return;
        }
        const adapterInfo = await read_adapter_info(adapter);
        const adapterFeatures = feature_list(adapter.features);
        const timestampQueryAvailable = adapterFeatures.includes('timestamp-query');
        if (timestampQueryAvailable) {
            const extras = ['timestamp-query'];
            if (adapterFeatures.includes('chromium-experimental-timestamp-query-inside-passes')) {
                extras.push('chromium-experimental-timestamp-query-inside-passes');
            }
            const patched = request_extra_features(adapter, extras);
            note(`timestamp features ${extras.join(', ')}; requestDevice patch installed: ${patched}`);
        } else {
            note('timestamp-query is not supported by this adapter; GPU timings will be unavailable');
        }

        const run = WORKLOADS[workloadName];
        if (!run) throw new Error(`unknown workload "${workloadName}" (available: ${Object.keys(WORKLOADS).join(', ')})`);
        const outcome = await run({ adapter, timestampQueryAvailable });
        publish({ adapter: adapterInfo, workload: workloadName, ...outcome, steps });
    } catch (err) {
        publish({
            workload: workloadName,
            error: err && err.stack ? String(err.stack) : String(err),
            steps,
        });
    }
})();
