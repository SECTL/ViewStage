#!/usr/bin/env node
/**
 * tools/ui-sweep/sweep.mjs
 *
 * 无头浏览器端到端巡检：在 headless Edge（真实 WebGPU / 真实 GPU）里加载**真实页面**
 * （src/index.html 等），注入 Tauri IPC 桩，用 CDP 驱动真实 DOM / 指针事件，
 * 逐步断言功能并捕获控制台异常与主线程卡死。
 *
 * 与单元测试的分工：单测验证模块契约；本巡检验证「整页能启动、按钮能点、
 * 笔画能画、GPU 表面能出帧、无异常无卡死」。
 *
 * 用法：
 *   node tools/ui-sweep/sweep.mjs [--page index|settings|oobe] [--headed] [--port 9334]
 *   node tools/ui-sweep/sweep.mjs --json out.json
 */
import { readFile } from 'node:fs/promises';
import path from 'node:path';
import { parseArgs } from 'node:util';
import { start_static_server, repo_root } from '../gpu-bench/server.mjs';
import {
    CdpClient,
    DEFAULT_DEBUG_PORT,
    create_temp_profile,
    is_cdp_endpoint_up,
    kill_process_tree,
    launch_edge,
    wait_for_cdp_endpoint,
} from '../gpu-bench/cdp.mjs';

const { values: args } = parseArgs({
    options: {
        page: { type: 'string', default: 'index' },
        headed: { type: 'boolean', default: false },
        port: { type: 'string' },
        json: { type: 'string' },
        timeout: { type: 'string', default: '20000' },
    },
});

const PAGES = {
    index: '/index.html',
    settings: '/settings.html',
    oobe: '/oobe.html',
};
const pagePath = PAGES[args.page];
if (!pagePath) {
    console.error(`unknown --page "${args.page}" (available: ${Object.keys(PAGES).join(', ')})`);
    process.exit(1);
}

const port = Number(args.port || process.env.CDP_PORT || DEFAULT_DEBUG_PORT + 1);
const stepTimeoutMs = Number(args.timeout);

// 前端按「项目根」组织相对路径（themes/、modules/…），所以把 src/ 本身作为站点根
const root = path.join(repo_root(), 'src');
const server = await start_static_server({ root });
let edge = null;
let cdp = null;
let targetId = null;
let sessionId = null;
let profileDir = null;
const consoleEvents = [];
const result = { page: args.page, url: null, steps: [], errors: [], unknown_invokes: [], ok: false };

const cleanup = async () => {
    try { if (cdp && targetId) await cdp.close_target(targetId); } catch { /* ignore */ }
    try { if (cdp) { await cdp.close_browser(); cdp.close(); } } catch { /* ignore */ }
    if (edge) kill_process_tree(edge.proc);
    if (profileDir) {
        try { (await import('node:fs/promises')).rm(profileDir, { recursive: true, force: true, maxRetries: 15, retryDelay: 200 }); }
        catch { /* Edge 子进程可能仍持有文件 */ }
    }
    await server.close();
};

/** 记录一步并打印 */
function step(name, ok, detail, ms) {
    result.steps.push({ name, ok, detail: detail === undefined ? null : detail, ms });
    const mark = ok ? 'PASS' : 'FAIL';
    console.log(`[${mark}] ${name}${detail ? ` — ${typeof detail === 'string' ? detail : JSON.stringify(detail)}` : ''}${ms !== undefined ? ` (${ms.toFixed(0)}ms)` : ''}`);
}

/** 带超时的求值：超时 = 主线程卡死（这是本巡检最重要的失败模式） */
async function evalStep(name, expression, { timeoutMs = stepTimeoutMs, setup = false } = {}) {
    const t0 = Date.now();
    try {
        const value = await withTimeout(
            cdp.evaluate(expression, { sessionId, awaitPromise: true }),
            timeoutMs,
            `主线程 ${timeoutMs}ms 无响应（卡死）`,
        );
        step(name, true, value, Date.now() - t0);
        return value;
    } catch (err) {
        const msg = err && err.message ? err.message : String(err);
        if (/卡死|timed out/.test(msg)) result.errors.push({ type: 'hang', step: name, message: msg });
        else result.errors.push({ type: 'exception', step: name, message: msg });
        step(name, false, msg, Date.now() - t0);
        if (setup) throw err;
        return undefined;
    }
}

function withTimeout(promise, ms, message) {
    let timer;
    const timeout = new Promise((_, reject) => {
        timer = setTimeout(() => reject(new Error(message)), ms);
    });
    return Promise.race([promise, timeout]).finally(() => clearTimeout(timer));
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

try {
    // 上一次运行的 Edge 可能还在退出中：等端口释放（最多 10s）再判定占用
    for (let i = 0; i < 50 && await is_cdp_endpoint_up(port); i++) await sleep(200);
    if (await is_cdp_endpoint_up(port)) throw new Error(`CDP 端口 ${port} 已被占用（另一个 Edge 或上次运行的残留进程）`);
    profileDir = await create_temp_profile('viewstage-ui-sweep-');
    edge = launch_edge({
        port,
        user_data_dir: profileDir,
        headless: !args.headed,
        extra_args: [
            '--use-fake-device-for-media-stream',
            '--use-fake-ui-for-media-stream',
            '--autoplay-policy=no-user-gesture-required',
            '--window-size=1280,720',
        ],
    });
    const version = await wait_for_cdp_endpoint(port, { launched: edge, timeoutMs: 20000 });
    cdp = await CdpClient.connect(version.webSocketDebuggerUrl);
    cdp.on_event = (method, params) => {
        if (method === 'Runtime.consoleAPICalled') {
            const type = params.type;
            const text = (params.args || []).map((a) => (a.value !== undefined ? String(a.value) : (a.description || a.type))).join(' ');
            if (type === 'error' || type === 'warning') consoleEvents.push({ type, text });
        } else if (method === 'Runtime.exceptionThrown') {
            const d = params.exceptionDetails || {};
            consoleEvents.push({ type: 'exception', text: d.exception?.description || d.text || 'uncaught' });
        }
    };

    const target = await cdp.create_target('about:blank');
    targetId = target.targetId;
    const attached = await cdp.attach_to_target(targetId);
    sessionId = attached.sessionId;

    await cdp.send('Runtime.enable', {}, sessionId);
    await cdp.send('Page.enable', {}, sessionId);
    await cdp.send('Log.enable', {}, sessionId).catch(() => {});
    // 桩必须先于页面脚本安装
    const stub = await readFile(new URL('./tauri-stub.js', import.meta.url), 'utf8');
    await cdp.send('Page.addScriptToEvaluateOnNewDocument', { source: stub }, sessionId);

    result.url = `${server.url}${pagePath}`;
    await cdp.send('Page.navigate', { url: result.url }, sessionId);

    // ---- 启动 ----
    const bootExpr = args.page === 'index'
        ? "!!(window.dom && window.dom.btnMove && window.DRAW_CONFIG && window.DRAW_CONFIG.canvasW > 0 && window.state)"
        : "document.readyState === 'complete'";
    await cdp.wait_for_expression(bootExpr, { sessionId, timeoutMs: 30000, pollMs: 150 });
    step('boot', true, '页面启动完成');

    if (args.page === 'index') {
        // 巡检用的页面内助手（真实 DOM / 真实指针事件）
        await evalStep('install-helpers', `(() => {
            window.__sweep = {
                unhandled: [],
                frame() { return new Promise(r => requestAnimationFrame(() => setTimeout(r, 0))); },
                center() {
                    const el = document.getElementById('canvasWrapper');
                    const r = el.getBoundingClientRect();
                    return { x: Math.round(r.left + r.width / 2), y: Math.round(r.top + r.height / 2) };
                },
                click(id) {
                    const el = document.getElementById(id);
                    if (!el) throw new Error('missing #' + id);
                    el.click();
                    return true;
                },
                pointer(type, x, y, extra = {}) {
                    const el = document.getElementById('canvasWrapper');
                    const ev = new PointerEvent(type, {
                        bubbles: true, cancelable: true, composed: true,
                        pointerId: 7, pointerType: 'pen', isPrimary: true,
                        clientX: x, clientY: y,
                        pressure: type === 'pointerup' ? 0 : 0.5,
                        buttons: type === 'pointerup' ? 0 : 1,
                        ...extra,
                    });
                    el.dispatchEvent(ev);
                    return ev.defaultPrevented;
                },
                async stroke(n = 8, dx = 6, dy = 3) {
                    const c = this.center();
                    this.pointer('pointerdown', c.x, c.y);
                    await this.frame();
                    for (let i = 1; i <= n; i++) {
                        this.pointer('pointermove', c.x + i * dx, c.y + Math.sin(i * 0.6) * dy * i);
                        await this.frame();
                    }
                    this.pointer('pointerup', c.x + n * dx, c.y + Math.sin(n * 0.6) * dy * n);
                    await this.frame();
                    return true;
                },
                wheel(deltaY) {
                    const c = this.center();
                    const el = document.getElementById('canvasWrapper');
                    el.dispatchEvent(new WheelEvent('wheel', { bubbles: true, cancelable: true, deltaY, clientX: c.x, clientY: c.y }));
                    return true;
                },
            };
            window.addEventListener('unhandledrejection', (e) => {
                window.__sweep.unhandled.push(String((e.reason && (e.reason.stack || e.reason.message)) || e.reason));
            });
            window.addEventListener('error', (e) => {
                window.__sweep.unhandled.push(String(e.error && (e.error.stack || e.error.message) || e.message));
            });
            return 'helpers installed';
        })()`, { setup: true });

        // ---- 移动模式：滚轮缩放 ----
        await evalStep('wheel-zoom', `(async () => {
            const before = window.state.scale;
            window.__sweep.wheel(-240);
            await window.__sweep.frame(); await window.__sweep.frame();
            await new Promise(r => setTimeout(r, 400));
            return { before, after: window.state.scale, changed: window.state.scale !== before };
        })()`);

        // ---- 进入批注模式（等异步切换完成） ----
        await evalStep('enter-annotation', `(async () => {
            let err = null;
            const t0 = performance.now();
            try {
                // 直接调用真实入口（按钮 click 走同一函数），异常显式捕获
                await window.main_update_mode('comment');
            } catch (e) {
                err = String((e && e.stack) || e);
            }
            return {
                mode: state.drawMode,
                drawingClass: document.getElementById('canvasWrapper').classList.contains('drawing'),
                elapsedMs: Math.round(performance.now() - t0),
                err,
                tileRenderer: window.tileRenderer ? { tileInfos: window.tileRenderer.tileInfos ? window.tileRenderer.tileInfos.length : null } : null,
                backend: window.DRAW_CONFIG.annotationBackend,
            };
        })()`);

        // ---- 画一笔（真实指针事件 → 历史 + GPU 表面） ----
        await evalStep('draw-stroke', `(async () => {
            const before = window.state.strokeHistory.length;
            const errs0 = window.__sweep.unhandled.length;
            await window.__sweep.stroke(10);
            await new Promise(r => setTimeout(r, 1200));
            const first = {
                after: window.state.strokeHistory.length,
                isDrawing: window.state.isDrawing,
                strokePointerId: window.state.strokePointerId,
                activeCount: window._gestureInput ? window._gestureInput.activeCount : null,
                isPalmErasing: window.state.isPalmErasing,
                curStrokePoints: window.state.currentStroke ? window.state.currentStroke.points.length : null,
                batchActive: !!(window.batchDrawManager && window.batchDrawManager._strokeActive),
            };
            // 第二笔：验证「第一笔之后输入是否被锁死」（本次修复的核心回归）
            await window.__sweep.stroke(10, -5, 2);
            await new Promise(r => setTimeout(r, 1200));
            const canvas = document.querySelector('.wgpu-annotation-canvas');
            return {
                before, first, after: window.state.strokeHistory.length,
                secondIsDrawing: window.state.isDrawing,
                newErrors: window.__sweep.unhandled.slice(errs0).map(s => s.split('\\n')[0]),
                gpuCanvas: !!canvas,
                backing: canvas ? canvas.width + 'x' + canvas.height : null,
            };
        })()`);

        // ---- 橡皮 ----
        await evalStep('erase-stroke', `(async () => {
            window.__sweep.click('btnEraser');
            await window.__sweep.frame();
            const before = window.state.strokeHistory.length;
            await window.__sweep.stroke(6, 8, 1);
            await new Promise(r => setTimeout(r, 200));
            const hist = window.state.strokeHistory;
            return { mode: window.state.drawMode, before, after: hist.length, lastType: hist.length ? hist[hist.length - 1].type : null };
        })()`);

        // ---- 撤销 ----
        await evalStep('undo', `(async () => {
            const before = window.state.strokeHistory.length;
            window.__sweep.click('btnUndo');
            await window.__sweep.frame();
            await new Promise(r => setTimeout(r, 100));
            return { before, after: window.state.strokeHistory.length };
        })()`);

        // ---- 黑板（轮询状态，不用固定 sleep） ----
        const pollOpen = (target) => `(async () => {
            window.__sweep.click('${target === true ? 'btnBlackboard' : 'bbClose'}');
            const t0 = performance.now();
            let open = !!(window.blackboardManager && window.blackboardManager.is_open);
            while (open !== ${target} && performance.now() - t0 < 3000) {
                await window.__sweep.frame();
                open = !!(window.blackboardManager && window.blackboardManager.is_open);
            }
            const panel = document.getElementById('blackboardPanel');
            const cs = panel ? getComputedStyle(panel) : null;
            return {
                open,
                panel: panel ? { display: cs.display, visibility: cs.visibility, active: panel.classList.contains('active') } : null,
                elapsedMs: Math.round(performance.now() - t0),
            };
        })()`;
        await evalStep('blackboard-open', pollOpen(true));
        await evalStep('blackboard-close', pollOpen(false));

        // ---- 双图对照 ----
        await evalStep('compare-enter', `(async () => {
            const btn = document.getElementById('btnCompare');
            return { button: !!btn };
        })()`);

        // ---- 设置按钮（IPC 桩记录） ----
        await evalStep('settings-button', `(async () => {
            window.__sweep.click('btnSettings');
            await window.__sweep.frame();
            const calls = window.__UI_SWEEP__.calls.map(c => c.command);
            return { invoked: calls.includes('window_show_settings'), calls: calls.slice(-5) };
        })()`);

        await evalStep('unhandled-errors', `(() => {
            return { count: window.__sweep.unhandled.length, list: window.__sweep.unhandled.slice(0, 6) };
        })()`);

        // ---- GPU 状态 ----
        await evalStep('gpu-state', `(() => {
            return {
                hasGpu: !!navigator.gpu,
                backend: window.DRAW_CONFIG.annotationBackend,
                dpr: window.DRAW_CONFIG.dpr,
                scale: window.state.scale,
                canvas: window.DRAW_CONFIG.canvasW + 'x' + window.DRAW_CONFIG.canvasH,
            };
        })()`);
    }

    if (args.page === 'settings') {
        // 元素上已挂的事件类型（DOMDebugger.getEventListeners 需要 objectId）
        const eventListenerTypes = async (id) => {
            const evalRes = await cdp.send('Runtime.evaluate', {
                expression: `document.getElementById(${JSON.stringify(id)})`,
                returnByValue: false,
            }, sessionId);
            const objectId = evalRes.result && evalRes.result.objectId;
            if (!objectId) return [];
            const listeners = await cdp.send('DOMDebugger.getEventListeners', { objectId }, sessionId);
            return (listeners.listeners || []).map((l) => l.type);
        };
        // settings.js 的 DOMContentLoaded 处理器是 async 的（首个 await 是 i18n.init_start），
        // readyState=complete 时控件监听可能还没绑定。等真正的 change 监听出现后再驱动，
        // 避免把「驱动过早」误报成「监听存在但不保存」。
        const waitForChangeListener = async (id, deadlineMs = 10000) => {
            const deadline = Date.now() + deadlineMs;
            let types = [];
            do {
                types = await eventListenerTypes(id);
                if (types.includes('change')) return types;
                await sleep(50);
            } while (Date.now() < deadline);
            return types;
        };
        await evalStep('settings-dom', `(() => {
            const ids = ['webgpuAnnotationToggle', 'themeGrid'];
            const missing = ids.filter(id => !document.getElementById(id));
            return { missing, themeCards: document.querySelectorAll('#themeGrid .theme-card').length };
        })()`);
        const appListenerTypes = await waitForChangeListener('webgpuAnnotationToggle');
        await evalStep('settings-toggle-annotation', `(async () => {
            const el = document.getElementById('webgpuAnnotationToggle');
            if (!el) return { skipped: 'no toggle' };
            const appListenerTypes = ${JSON.stringify(appListenerTypes)};
            const before = el.checked;
            let ownFired = 0;
            el.addEventListener('change', () => { ownFired++; });
            el.checked = !before;
            el.dispatchEvent(new Event('change', { bubbles: true }));
            const t0 = performance.now();
            let calls = [];
            while (performance.now() - t0 < 3000) {
                calls = window.__UI_SWEEP__.calls.filter(c => c.command === 'settings_save_all');
                if (calls.length) break;
                await new Promise(r => setTimeout(r, 50));
            }
            const cached = await window.getSettings();
            // 对照：同一区域更早绑定的 palmEraserToggle 是否保存（判断绑定代码是否执行到位）
            const palm = document.getElementById('palmEraserToggle');
            let palmSaved = 0;
            if (palm) {
                palm.checked = !palm.checked;
                palm.dispatchEvent(new Event('change', { bubbles: true }));
                await new Promise(r => setTimeout(r, 300));
                palmSaved = window.__UI_SWEEP__.calls.filter(c => c.command === 'settings_save_all').length;
            }
            const detail = {
                appListenerTypes, before, after: el.checked, ownFired, savedCalls: calls.length,
                lastSave: calls.length ? calls[calls.length - 1].args : null,
                palmSaved,
                cachedBackend: cached && cached.settings ? cached.settings.annotationBackend : null,
            };
            if (!calls.length) throw new Error('webgpuAnnotationToggle change 未触发 settings_save_all：' + JSON.stringify(detail));
            return detail;
        })()`);
        await evalStep('settings-theme-select', `(async () => {
            const cards = document.querySelectorAll('#themeGrid .theme-card');
            if (!cards.length) return { skipped: 'no theme cards' };
            cards[cards.length - 1].click();
            await new Promise(r => setTimeout(r, 250));
            return { cards: cards.length, selected: document.querySelectorAll('#themeGrid .theme-card.selected').length };
        })()`);
        await evalStep('settings-page-errors', `(() => ({
            errors: window.__UI_SWEEP__.errors.slice(0, 8),
            initFn: typeof window.settings_init_all_selects,
            lastCalls: window.__UI_SWEEP__.calls.map((c) => c.command).slice(-12),
        }))()`);
        // 精确诊断：该元素上到底挂了哪些监听（DOMDebugger.getEventListeners 需 objectId）
        try {
            const types = await eventListenerTypes('webgpuAnnotationToggle');
            const dupes = await cdp.evaluate("document.querySelectorAll('#webgpuAnnotationToggle').length", { sessionId });
            step('settings-toggle-listeners', types.includes('change'), { types, dupes });
        } catch (err) {
            step('settings-toggle-listeners', false, String(err && err.message ? err.message : err));
        }
    }

    // ---- 环境侧错误汇总 ----
    await sleep(300);
    const unknown = await cdp.evaluate('window.__UI_SWEEP__ ? window.__UI_SWEEP__.unknown.slice() : []', { sessionId }).catch(() => []);
    result.unknown_invokes = unknown || [];
    result.console = consoleEvents.slice(-40);
    result.ok = result.steps.every((s) => s.ok)
        && !result.errors.some((e) => e.type === 'hang')
        && !consoleEvents.some((e) => e.type === 'exception');
} catch (err) {
    result.errors.push({ type: 'fatal', message: err && err.stack ? err.stack : String(err) });
} finally {
    await cleanup();
}

console.log('\n===== 巡检汇总 =====');
console.log(`page=${result.page} ok=${result.ok}`);
console.log(`steps: ${result.steps.filter((s) => s.ok).length}/${result.steps.length} pass`);
if (result.unknown_invokes.length) console.log(`未模拟的 IPC 命令（桩默认返回 null）：${result.unknown_invokes.join(', ')}`);
const exceptions = (result.console || []).filter((e) => e.type === 'exception' || e.type === 'error');
if (exceptions.length) {
    console.log('页面异常/错误：');
    for (const e of exceptions.slice(0, 20)) console.log(`  [${e.type}] ${String(e.text).slice(0, 500)}`);
}
const warnings = (result.console || []).filter((e) => e.type === 'warning');
if (warnings.length) {
    console.log('页面警告（含 InputSource 吞掉的 handler 异常）：');
    for (const e of warnings.slice(0, 20)) console.log(`  [warn] ${String(e.text).slice(0, 600)}`);
}
if (result.errors.length) {
    console.log('巡检错误：');
    for (const e of result.errors) console.log(`  [${e.type}] ${String(e.message).slice(0, 800)}`);
}
const json = JSON.stringify(result, null, 2);
if (args.json) {
    const { writeFile, mkdir } = await import('node:fs/promises');
    await mkdir(path.dirname(path.resolve(args.json)), { recursive: true });
    await writeFile(path.resolve(args.json), json + '\n', 'utf8');
    console.log(`JSON 已写入：${path.resolve(args.json)}`);
}
process.exit(result.ok ? 0 : 1);
