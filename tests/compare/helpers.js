/**
 * tests/compare/helpers.js — 对照模块测试共用桩（不依赖 jsdom / package.json）
 *
 * 提供：可编程元素替身、document 替身（getElementById 表）、记录型调度器 /
 * 预览 stage / 输入源 / 拖拽 / 捏合工厂、离屏画布桩、栅格化记录器。
 * 与 tests/blackboard/blackboard-browser-stub.js 同风格（只读参考，未改动它）。
 */

/** 可编程元素替身（记录子节点 / 类名 / 事件监听 / 布局矩形） */
export function makeElement(tag = 'div', rect = { left: 0, top: 0, width: 800, height: 600 }) {
    const children = [];
    const classes = new Set();
    const listeners = new Map();
    const el = {
        tag,
        style: {},
        className: '',
        hidden: false,
        children,
        title: '',
        alt: '',
        src: '',
        type: '',
        naturalWidth: 0,
        naturalHeight: 0,
        complete: false,
        _classes: classes,
        _listeners: listeners,
        _rect: rect,
        classList: {
            add: (...c) => c.forEach((x) => classes.add(x)),
            remove: (...c) => c.forEach((x) => classes.delete(x)),
            toggle: (c, force) => {
                const on = force === undefined ? !classes.has(c) : !!force;
                if (on) classes.add(c); else classes.delete(c);
                return on;
            },
            contains: (c) => classes.has(c),
        },
        appendChild(child) { children.push(child); return child; },
        removeChild(child) {
            const i = children.indexOf(child);
            if (i >= 0) children.splice(i, 1);
            return child;
        },
        addEventListener(type, fn) {
            if (!listeners.has(type)) listeners.set(type, new Set());
            listeners.get(type).add(fn);
        },
        removeEventListener(type, fn) { listeners.get(type)?.delete(fn); },
        /** 测试驱动：派发一个事件 */
        emit(type, ev = {}) {
            for (const fn of [...(listeners.get(type) || [])]) fn(ev);
        },
        getBoundingClientRect() { return Object.assign({}, el._rect); },
        setAttribute(k, v) { el[`attr_${k}`] = v; },
        getAttribute(k) { return el[`attr_${k}`]; },
        removeAttribute(k) { delete el[`attr_${k}`]; },
        querySelector(sel) { return el._query ? el._query(sel) : null; },
        querySelectorAll(sel) { el._queries = el._queries || []; el._queries.push(sel); return []; },
    };
    // img 替身：src property 与 attr_src 联动（真实 DOM 中 img.src 反映 src
    // attribute，removeAttribute('src') 后 .src 为空——compare-pane destroy
    // 清展示状态、load_image 幂等比较都依赖此语义）
    if (tag === 'img') {
        Object.defineProperty(el, 'src', {
            configurable: true,
            get() { return el.attr_src || ''; },
            set(v) {
                if (v == null || v === '') delete el.attr_src;
                else el.attr_src = String(v);
            },
        });
    }
    return el;
}

/** 带 2D 上下文的画布替身（窗格回退表面断言用） */
export function makeCanvasElement() {
    const draws = [];
    const ctx = {
        _draws: draws,
        setTransform: (...a) => draws.push(['setTransform', ...a]),
        clearRect: (...a) => draws.push(['clearRect', ...a]),
        fillRect: (...a) => draws.push(['fillRect', ...a]),
        drawImage: (...a) => draws.push(['drawImage', ...a]),
    };
    const el = makeElement('canvas');
    el.getContext = (type) => (type === '2d' ? ctx : null);
    el.toDataURL = () => 'data:image/png;base64,PANEFALLBACK';
    return el;
}

/** document 替身：createElement 造可编程元素，getElementById 查表 */
export function makeDocument(elements = {}) {
    return {
        createElement: (tag) => makeElement(tag),
        getElementById: (id) => elements[id] || null,
        querySelector: () => null,
        querySelectorAll: () => [],
    };
}

/** 记录型调度器工厂（返回 { factory, instances, calls }） */
export function createRecordingSchedulerFactory() {
    const instances = [];
    const calls = [];
    const factory = (opts) => {
        const inst = {
            opts,
            initialized: false,
            destroyed: false,
            renderCalls: [],
            syncCalls: [],
            exportCalls: [],
            init: async () => { inst.initialized = true; calls.push(['init']); return false; },
            prewarm: async () => { inst.prewarmCalls = (inst.prewarmCalls || 0) + 1; calls.push(['prewarm']); return true; },
            render_strokes: async (strokes, view) => {
                inst.renderCalls.push({ strokes, view });
                calls.push(['render_strokes', strokes ? strokes.length : 0]);
                return true;
            },
            sync_view: (view) => { inst.syncCalls.push(view); return false; },
            export_image: async (o) => {
                inst.exportCalls.push(o);
                calls.push(['export_image']);
                return 'data:image/png;base64,FAKESCHED';
            },
            destroy: () => { inst.destroyed = true; calls.push(['destroy']); },
            get active_backend() { return 'canvas2d'; },
            get stats() { return { backend: 'fake-scheduler' }; },
        };
        instances.push(inst);
        calls.push(['create']);
        return inst;
    };
    return { factory, instances, calls };
}

/** 记录型预览 stage 工厂 */
export function createRecordingPreviewFactory() {
    const instances = [];
    const factory = (opts) => {
        const inst = {
            opts,
            destroyed: false,
            unavailable: false,
            beginCalls: [],
            submitCalls: [],
            endCalls: 0,
            begin: async (strokes) => { inst.beginCalls.push(strokes); return true; },
            submit_segments: async (items) => { inst.submitCalls.push(items); return true; },
            end: async (tail) => { inst.endCalls += 1; inst.lastTail = tail; return true; },
            prewarm: async () => { inst.prewarmCalls = (inst.prewarmCalls || 0) + 1; return true; },
            destroy: () => { inst.destroyed = true; },
            get active() { return true; },
            get stats() { return { begins: inst.beginCalls.length, submits: inst.submitCalls.length }; },
        };
        instances.push(inst);
        return inst;
    };
    return { factory, instances };
}

/** 记录型输入源（模拟 InputSource 的 on/off/attach/detach 与事件派发） */
export function createRecordingInputFactory() {
    const instances = [];
    const factory = (element) => {
        const handlers = new Map();
        const inst = {
            element,
            attached: false,
            detached: false,
            on(type, fn) { if (!handlers.has(type)) handlers.set(type, new Set()); handlers.get(type).add(fn); },
            off(type, fn) { handlers.get(type)?.delete(fn); },
            attach() { inst.attached = true; },
            detach() { inst.detached = true; },
            emit(type, ev) { for (const fn of [...(handlers.get(type) || [])]) fn(ev); },
            get handler_types() { return [...handlers.keys()]; },
        };
        instances.push(inst);
        return inst;
    };
    return { factory, instances };
}

/** 记录型栅格化器（Canvas2D 回退路径断言用） */
export function createRecordingRasterizer() {
    const calls = [];
    return {
        calls,
        rasterize: async (ctx, strokes, opts) => { calls.push({ ctx, strokes, opts }); },
    };
}

/** 离屏画布桩（拍照合成断言用） */
export function createRecordingOffscreen() {
    const created = [];
    const released = [];
    let lastDataUrl = 'data:image/png;base64,PHOTO';
    return {
        created,
        released,
        set_data_url(url) { lastDataUrl = url; },
        fetch: (w, h) => {
            const draws = [];
            const ctx = {
                fillStyle: '',
                globalCompositeOperation: '',
                fillRect: (...a) => draws.push(['fillRect', ...a]),
                drawImage: (...a) => draws.push(['drawImage', ...a]),
                setTransform: (...a) => draws.push(['setTransform', ...a]),
                clearRect: (...a) => draws.push(['clearRect', ...a]),
                _draws: draws,
            };
            const canvas = {
                width: w, height: h,
                toDataURL: () => lastDataUrl,
            };
            const entry = { canvas, ctx };
            created.push({ entry, w, h });
            return entry;
        },
        release: (entry) => { released.push(entry); },
    };
}

/** 依賴注入匯總：一次性造出對照管理器測試所需的全部假件 */
export function createCompareFixture(extra = {}) {
    const scheduler = createRecordingSchedulerFactory();
    const preview = createRecordingPreviewFactory();
    const inputs = createRecordingInputFactory();
    const rasterizer = createRecordingRasterizer();
    const offscreen = createRecordingOffscreen();

    const domElements = {
        compareView: makeElement('div'),
        compareDivider: makeElement('div'),
        comparePaneLeft: makeElement('div'),
        comparePaneLeftWrapper: makeElement('div'),
        comparePaneLeftImage: makeElement('img'),
        comparePaneLeftHint: makeElement('div'),
        comparePaneRight: makeElement('div'),
        comparePaneRightWrapper: makeElement('div'),
        comparePaneRightImage: makeElement('img'),
        comparePaneRightHint: makeElement('div'),
    };
    const doc = makeDocument(domElements);

    const options = Object.assign({
        doc,
        container: makeElement('div'),
        getConfig: () => ({
            canvasW: 1000, canvasH: 600, dprLimit: 2, baseDpr: 1,
            penColor: '#ff0000', penWidth: 5, eraserSize: 15,
            minScale: 0.5, maxScale: 3, annotationBackend: 'canvas2d',
        }),
        getState: () => ({ baseImageURL: 'blob:single' }),
        getDrawMode: () => 'comment',
        t: (k) => k,
        schedulerFactory: scheduler.factory,
        previewStageFactory: preview.factory,
        inputSourceFactory: inputs.factory,
        rasterizeStrokes: rasterizer.rasterize,
        fetchOffscreen: offscreen.fetch,
        releaseOffscreen: offscreen.release,
        loadImage: async (url) => ({ src: url }),
        downloadPhoto: () => {},
        openImage: async () => 'blob:picked',
        confirmExit: async () => true,
        onExit: () => {},
        onActiveChange: () => {},
    }, extra);

    return { options, scheduler, preview, inputs, rasterizer, offscreen, domElements, doc };
}

/** 一條與主路徑 strokeHistory 同形的測試筆跡 */
export function makeStroke(overrides = {}) {
    return Object.assign({
        type: 'draw',
        color: '#ff0000',
        lineWidth: 5,
        points: [{ fromX: 0, fromY: 0, toX: 10, toY: 10 }],
    }, overrides);
}