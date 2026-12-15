/**
 * tools/gpu-bench/throughput.mjs
 *
 * GPU 吞吐测量（不依赖 timestamp-query）：把**真实渲染器编码出的命令缓冲**
 * 重复提交 N 次，等待 queue.onSubmittedWorkDone()，用墙钟差值得到每帧 GPU 时间。
 *
 * 为什么需要它：本机 Intel/D3D12 + Dawn 的 pass 内时间戳存在可见性问题
 * （整帧读 0 或读到上一次的陈旧值），timestamp-query 只能作为辅助读数。
 * 重放法只依赖「队列全部工作完成」这一不可伪造的时刻，且 CPU 侧只付一次编码：
 * 同一命令缓冲提交 N 次 → wall/N 即每帧 GPU 执行时间（含呈现 pass）。
 *
 * 判定口径：gpuUtilPct = gpuMsPerFrame / 16.667 * 100（60Hz 帧预算占比）。
 */

/** 合成折线笔画（与 bench-page 的 smoke fixture 同形） */
function make_strokes(count, seed = 1) {
    const palette = ['#3498db', '#e74c3c', '#2ecc71', '#f1c40f', '#9b59b6', '#1abc9c', '#e67e22', '#ecf0f1'];
    const strokes = [];
    for (let i = 0; i < count; i++) {
        const points = [];
        const segments = 14;
        let x = 60 + (i % 5) * 180;
        let y = 90 + Math.floor(i / 5) * 150;
        for (let k = 0; k < segments; k++) {
            const nextX = x + 26;
            const nextY = y + Math.sin((k + i * 2 + seed) * 0.55) * 22 + Math.cos(k * 0.3 + i) * 6;
            points.push({ fromX: x, fromY: y, toX: nextX, toY: nextY });
            x = nextX;
            y = nextY;
        }
        strokes.push({ type: 'draw', points, lineWidth: 3 + (i % 6), color: palette[i % palette.length] });
    }
    return strokes;
}

/**
 * 让画布上下文交出普通纹理而不是交换链图像（页面级 workaround）：
 * 交换链图像只能呈现一次，捕获的命令缓冲重放时后续提交会被 Dawn 丢弃；
 * 普通纹理可以反复渲染。尺寸/格式与交换链一致，GPU 成本同量级。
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
        const device = this.__benchDevice;
        if (!device) return originalGetCurrentTexture.call(this);
        const width = Math.max(1, this.canvas.width || 1);
        const height = Math.max(1, this.canvas.height || 1);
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

/**
 * @param {Object} ctx
 * @param {GPUAdapter} ctx.adapter
 * @param {URLSearchParams} ctx.params - w/h/dpr/strokes/frames
 */
export async function run_throughput({ adapter, params }) {
    detach_swapchain();
    const { create_wgpu_renderer } = await import('/src/modules/canvas/wgpu/wgpu-renderer.js');
    const W = Number(params.get('w') || 1280);
    const H = Number(params.get('h') || 720);
    const DPR = Number(params.get('dpr') || 1);
    const STROKES = Number(params.get('strokes') || 20);
    const N = Math.max(2, Number(params.get('frames') || 30));

    // 捕获 renderer 内部 requestDevice 产出的设备（只在本页面内包裹）。
    const devices = [];
    try {
        const proto = Object.getPrototypeOf(adapter);
        const original = proto.requestDevice;
        proto.requestDevice = function requestDevice(desc) {
            const promise = original.call(this, desc);
            promise.then((device) => devices.push(device));
            return promise;
        };
    } catch { /* 捕获失败则退化为纯墙钟 */ }

    const canvas = document.getElementById('stage');
    const renderer = create_wgpu_renderer(canvas, {});
    if (!renderer.available) throw new Error('renderer unavailable');
    if (!(await renderer.init())) throw new Error('renderer init failed');
    renderer.resize(W, H, DPR);
    const strokes = make_strokes(STROKES);

    // warmup（管线编译 / 缓冲分配不进测量窗口）+ 捕获真实命令缓冲
    const device = devices[0] || null;
    // 捕获两个**不同**的命令缓冲：Dawn 对连续重复提交同一命令缓冲会去重
    // （实测 N 次提交总时长与 1 次相同），交替提交才能让每次都被真正执行。
    const capturedA = [];
    const capturedB = [];
    if (device) {
        const queue = device.queue;
        const originalSubmit = queue.submit.bind(queue);
        let phase = 0;
        queue.submit = (commandBuffers) => {
            if (phase === 0) { capturedA.length = 0; capturedA.push(...commandBuffers); }
            else if (phase === 1) { capturedB.length = 0; capturedB.push(...commandBuffers); }
            return originalSubmit(commandBuffers);
        };
        const strokesB = make_strokes(STROKES, 7);
        for (let i = 0; i < 2; i++) {
            phase = 0;
            await renderer.render_strokes(strokes, {});
            phase = 1;
            await renderer.render_strokes(strokesB, {});
        }
        queue.submit = originalSubmit;
    } else {
        for (let i = 0; i < 3; i++) await renderer.render_strokes(strokes, {});
    }
    const captured = capturedA.length ? capturedA : [];

    let replay = null;
    if (device && capturedA.length > 0 && capturedB.length > 0) {
        const queue = device.queue;
        const batch = [];
        for (let i = 0; i < N; i++) batch.push(i % 2 === 0 ? capturedA[0] : capturedB[0]);
        // 预热一次重放（驱动内部缓存 / 时钟升频）
        queue.submit(batch.slice(0, 2));
        await queue.onSubmittedWorkDone();
        const t0 = performance.now();
        queue.submit(batch);
        await queue.onSubmittedWorkDone();
        const totalMs = performance.now() - t0;
        replay = {
            frames: N,
            totalMs,
            gpuMsPerFrame: totalMs / N,
            gpuUtilPct: ((totalMs / N) / (1000 / 60)) * 100,
        };
    }

    // 事件式（提交 → 空闲）参考：单帧墙钟（CPU 提交 + GPU 执行）
    const t0 = performance.now();
    await renderer.render_strokes(strokes, {});
    const singleMs = performance.now() - t0;
    renderer.destroy();

    return {
        viewport: { width: Math.ceil(W * DPR), height: Math.ceil(H * DPR), dpr: DPR },
        strokes: STROKES,
        // 重放法：纯 GPU 每帧时间（同一命令缓冲 ×N，CPU 只付一次编码）
        replay,
        // 事件式单帧墙钟（含 CPU 编码；无重放时的参考值）
        singleEventMs: singleMs,
        method: replay ? 'command-buffer replay + onSubmittedWorkDone' : 'wall-clock only (device not captured)',
    };
}
