/**
 * Reusable Chrome DevTools Protocol client for launching and driving headless
 * Edge (Windows) without any npm dependencies.
 *
 * Why CDP instead of `--dump-dom`: Edge is a GUI-subsystem executable, so from
 * PowerShell its stdout is detached and lost. The DevTools endpoint is the
 * reliable channel: launch Edge with --remote-debugging-port, poll
 * http://127.0.0.1:<port>/json/version for the WebSocket URL, then speak CDP
 * over Node's built-in WebSocket (Node >= 22).
 *
 * Exports:
 *   DEFAULT_EDGE_PATH, DEFAULT_DEBUG_PORT
 *   is_cdp_endpoint_up(port, ...)
 *   wait_for_cdp_endpoint(port, { timeoutMs, launched })
 *   launch_edge({ edge_path, port, user_data_dir, extra_args, headless })
 *   kill_process_tree(proc)
 *   create_temp_profile(prefix)
 *   CdpClient (connect / send / evaluate / wait_for_expression / target helpers)
 */
import { spawn, spawnSync } from 'node:child_process';
import { mkdtemp } from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { setTimeout as sleep } from 'node:timers/promises';

export const DEFAULT_EDGE_PATH = process.env.VIEWSTAGE_EDGE_PATH
    || 'C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe';
export const DEFAULT_DEBUG_PORT = 9333;

/** True when something answers /json/version on the port. */
export async function is_cdp_endpoint_up(port, { host = '127.0.0.1', timeoutMs = 1000 } = {}) {
    try {
        const res = await fetch(`http://${host}:${port}/json/version`, { signal: AbortSignal.timeout(timeoutMs) });
        return res.ok;
    } catch {
        return false;
    }
}

/**
 * Poll /json/version until Edge is up.
 * `launched` (optional result of launch_edge) aborts early only on a real
 * spawn error. Note: on Windows the msedge.exe process we spawn is a launcher
 * that exits almost immediately while the actual browser runs in a child
 * process, so a non-null exit code is NOT treated as fatal.
 * @returns {Promise<{Browser: string, webSocketDebuggerUrl: string, [key: string]: any}>}
 */
export async function wait_for_cdp_endpoint(port, { host = '127.0.0.1', timeoutMs = 20000, pollMs = 100, launched = null } = {}) {
    const deadline = Date.now() + timeoutMs;
    while (Date.now() < deadline) {
        if (launched && launched.exitError) {
            throw new Error(`Edge failed to launch: ${launched.exitError.message}`);
        }
        try {
            const res = await fetch(`http://${host}:${port}/json/version`, { signal: AbortSignal.timeout(1000) });
            if (res.ok) return await res.json();
        } catch {
            // not up yet
        }
        await sleep(pollMs);
    }
    const exitNote = launched && launched.proc.exitCode !== null
        ? ` (launcher process exited with code ${launched.proc.exitCode})`
        : '';
    throw new Error(`CDP endpoint http://${host}:${port}/json/version did not come up within ${timeoutMs}ms${exitNote}`);
}

/**
 * Launch Edge in headless mode with a dedicated profile and debug port.
 * @returns {{proc: import('node:child_process').ChildProcess, args: string[], exitError: Error|null, kill: () => boolean}}
 */
export function launch_edge({
    edge_path = DEFAULT_EDGE_PATH,
    port = DEFAULT_DEBUG_PORT,
    user_data_dir,
    extra_args = [],
    headless = true,
} = {}) {
    if (!user_data_dir) throw new Error('launch_edge: user_data_dir is required (keep profiles isolated per run)');
    const args = [
        ...(headless ? ['--headless=new'] : []),
        `--remote-debugging-port=${port}`,
        `--user-data-dir=${user_data_dir}`,
        '--no-first-run',
        '--no-default-browser-check',
        '--no-proxy-server',
        '--enable-unsafe-webgpu',
        '--enable-webgpu-developer-features',
        ...extra_args,
        'about:blank',
    ];
    const proc = spawn(edge_path, args, { stdio: 'ignore', windowsHide: true });
    const launched = {
        proc,
        args,
        exitError: null,
        kill: () => kill_process_tree(proc),
    };
    proc.on('error', (err) => { launched.exitError = err; });
    return launched;
}

/**
 * Kill a process and its children. On Windows taskkill /T is the reliable way
 * to take down Edge's whole process tree (browser + GPU/renderer children).
 */
export function kill_process_tree(proc) {
    if (!proc || !proc.pid) return false;
    if (process.platform === 'win32') {
        try {
            const result = spawnSync('taskkill', ['/PID', String(proc.pid), '/T', '/F'], {
                stdio: 'ignore',
                windowsHide: true,
            });
            return result.status === 0;
        } catch {
            return false;
        }
    }
    try {
        process.kill(-proc.pid, 'SIGKILL');
        return true;
    } catch {
        try {
            proc.kill('SIGKILL');
            return true;
        } catch {
            return false;
        }
    }
}

/** Create an isolated temporary browser profile directory. */
export function create_temp_profile(prefix = 'viewstage-gpu-bench-') {
    return mkdtemp(path.join(os.tmpdir(), prefix));
}

/** One CDP connection (browser-level, with optional flattened sessions). */
export class CdpClient {
    constructor(ws) {
        this.ws = ws;
        this.nextId = 1;
        this.pending = new Map();
        /** Optional (method, params, sessionId) => void for Runtime/Log events. */
        this.on_event = null;
        ws.addEventListener('message', (event) => this._on_message(event.data));
        ws.addEventListener('close', () => this._fail_all(new Error('CDP WebSocket closed')));
        ws.addEventListener('error', () => this._fail_all(new Error('CDP WebSocket error')));
    }

    /** Connect to a webSocketDebuggerUrl. */
    static async connect(ws_url, { timeoutMs = 15000 } = {}) {
        const ws = new WebSocket(ws_url);
        await new Promise((resolve, reject) => {
            const timer = setTimeout(() => reject(new Error(`WebSocket connect timed out after ${timeoutMs}ms`)), timeoutMs);
            ws.addEventListener('open', () => { clearTimeout(timer); resolve(); }, { once: true });
            ws.addEventListener('error', (event) => {
                clearTimeout(timer);
                reject(new Error(`WebSocket connect failed: ${event?.message || 'error'}`));
            }, { once: true });
        });
        return new CdpClient(ws);
    }

    _on_message(data) {
        let msg;
        try {
            msg = JSON.parse(typeof data === 'string' ? data : Buffer.from(data).toString('utf8'));
        } catch {
            return;
        }
        if (msg.id !== undefined && this.pending.has(msg.id)) {
            const entry = this.pending.get(msg.id);
            this.pending.delete(msg.id);
            clearTimeout(entry.timer);
            if (msg.error) {
                entry.reject(new Error(`CDP ${entry.method} failed: ${msg.error.message || JSON.stringify(msg.error)}`));
            } else {
                entry.resolve(msg.result);
            }
            return;
        }
        if (msg.method && typeof this.on_event === 'function') {
            try {
                this.on_event(msg.method, msg.params || {}, msg.sessionId);
            } catch {
                // listener errors must not break the protocol loop
            }
        }
    }

    _fail_all(err) {
        for (const entry of this.pending.values()) {
            clearTimeout(entry.timer);
            entry.reject(err);
        }
        this.pending.clear();
    }

    /** Send one CDP command; attaches sessionId when given. */
    send(method, params = {}, sessionId, { timeoutMs = 30000 } = {}) {
        const id = this.nextId++;
        const payload = { id, method, params };
        if (sessionId) payload.sessionId = sessionId;
        return new Promise((resolve, reject) => {
            const timer = setTimeout(() => {
                this.pending.delete(id);
                reject(new Error(`CDP ${method} timed out after ${timeoutMs}ms`));
            }, timeoutMs);
            this.pending.set(id, { resolve, reject, timer, method });
            try {
                this.ws.send(JSON.stringify(payload));
            } catch (err) {
                clearTimeout(timer);
                this.pending.delete(id);
                reject(err);
            }
        });
    }

    /** Runtime.evaluate with returnByValue; rejects on page exceptions. */
    async evaluate(expression, { sessionId, awaitPromise = false } = {}) {
        const result = await this.send('Runtime.evaluate', {
            expression,
            returnByValue: true,
            awaitPromise,
            userGesture: true,
        }, sessionId);
        if (result.exceptionDetails) {
            const details = result.exceptionDetails;
            const text = details.exception?.description || details.text || 'evaluation failed';
            throw new Error(text);
        }
        return result.result ? result.result.value : undefined;
    }

    /**
     * Poll an expression until it returns a truthy value.
     * @returns {Promise<any>} the first truthy value
     */
    async wait_for_expression(expression, { sessionId, timeoutMs = 60000, pollMs = 100 } = {}) {
        const deadline = Date.now() + timeoutMs;
        let last_error = null;
        while (Date.now() < deadline) {
            try {
                const value = await this.evaluate(expression, { sessionId });
                if (value) return value;
            } catch (err) {
                last_error = err;
            }
            await sleep(pollMs);
        }
        throw new Error(`wait_for_expression timed out after ${timeoutMs}ms`
            + (last_error ? ` (last error: ${last_error.message})` : ''));
    }

    create_target(url) {
        return this.send('Target.createTarget', { url });
    }

    attach_to_target(targetId) {
        return this.send('Target.attachToTarget', { targetId, flatten: true });
    }

    async close_target(targetId) {
        try {
            await this.send('Target.closeTarget', { targetId }, undefined, { timeoutMs: 5000 });
        } catch {
            // best effort: the browser may already be gone
        }
    }

    /**
     * Ask the browser to shut down via CDP (Browser.close). This is the only
     * reliable way to stop Edge here: the spawned msedge.exe is a launcher and
     * the real browser process is its child. Best effort.
     */
    async close_browser() {
        try {
            await this.send('Browser.close', {}, undefined, { timeoutMs: 5000 });
        } catch {
            // already closed / socket dropped while closing
        }
    }

    close() {
        try {
            this.ws.close();
        } catch {
            // already closed
        }
        this._fail_all(new Error('CDP client closed'));
        this.on_event = null;
    }
}
