#!/usr/bin/env node
/**
 * Headless Edge runner for scripts/wgpu-perf-probe.html.
 *
 * Usage:
 *   node scripts/run-wgpu-perf-probe.mjs <wsDebuggerUrl> <targetUrl>
 *   node scripts/run-wgpu-perf-probe.mjs <targetUrl>
 *
 * - If a ws:// debugger URL is provided, connects to it (existing Edge/Chromium).
 * - If only a target URL is provided, launches headless Edge on a fixed CDP port,
 *   opens the page, collects the result, then closes Edge.
 *
 * Prints the probe RESULT JSON to stdout. Exit code 0 on success, 1 on failure.
 */

import { spawn } from 'node:child_process';
import { setTimeout as delay } from 'node:timers/promises';

const EDGE_PATH = 'C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe';
const DEFAULT_PORT = 9228;

function usage() {
  console.error('Usage: node scripts/run-wgpu-perf-probe.mjs <wsDebuggerUrl> <targetUrl>');
  console.error('   or: node scripts/run-wgpu-perf-probe.mjs <targetUrl>');
}

function parseArgs(argv) {
  const args = argv.slice(2);
  if (args.length === 0) {
    usage();
    process.exit(2);
  }
  if (args[0].startsWith('ws://') || args[0].startsWith('wss://')) {
    if (!args[1]) {
      usage();
      process.exit(2);
    }
    return { wsUrl: args[0], targetUrl: args[1], launch: false };
  }
  if (args[0].startsWith('http://') || args[0].startsWith('https://') || args[0].startsWith('file://')) {
    return { wsUrl: null, targetUrl: args[0], launch: true, port: Number(args[1]) || DEFAULT_PORT };
  }
  usage();
  process.exit(2);
}

async function fetchJson(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`HTTP ${res.status} for ${url}`);
  return await res.json();
}

async function waitForCdp(port, timeoutMs = 15000) {
  const deadline = Date.now() + timeoutMs;
  let lastErr;
  while (Date.now() < deadline) {
    try {
      const ver = await fetchJson(`http://127.0.0.1:${port}/json/version`);
      if (ver && ver.webSocketDebuggerUrl) return ver.webSocketDebuggerUrl;
    } catch (e) {
      lastErr = e;
    }
    await delay(200);
  }
  throw new Error(`Timed out waiting for CDP on port ${port}: ${lastErr && lastErr.message ? lastErr.message : lastErr}`);
}

function launchEdge(port) {
  const args = [
    '--headless=new',
    '--disable-gpu-sandbox',
    '--enable-unsafe-webgpu',
    '--enable-features=Vulkan',
    '--no-first-run',
    '--no-default-browser-check',
    `--remote-debugging-port=${port}`,
    '--user-data-dir=' + process.env.TEMP + `\\viewstage-wgpu-probe-${port}`,
    'about:blank',
  ];
  const child = spawn(EDGE_PATH, args, {
    stdio: ['ignore', 'pipe', 'pipe'],
    windowsHide: true,
  });
  child.on('error', (e) => {
    console.error('[runner] failed to launch Edge:', e && e.message ? e.message : e);
  });
  return child;
}

class CdpClient {
  constructor(wsUrl) {
    this.wsUrl = wsUrl;
    this.ws = null;
    this.id = 0;
    this.pending = new Map();
    this.listeners = new Set();
  }

  async connect() {
    const ws = new WebSocket(this.wsUrl);
    this.ws = ws;
    await new Promise((resolve, reject) => {
      ws.addEventListener('open', resolve, { once: true });
      ws.addEventListener('error', (e) => reject(new Error('WebSocket error: ' + (e && e.message ? e.message : 'unknown'))), { once: true });
    });
    ws.addEventListener('message', (ev) => {
      let msg;
      try { msg = JSON.parse(typeof ev.data === 'string' ? ev.data : String(ev.data)); } catch { return; }
      if (msg.id && this.pending.has(msg.id)) {
        const { resolve, reject } = this.pending.get(msg.id);
        this.pending.delete(msg.id);
        if (msg.error) reject(new Error(msg.error.message || JSON.stringify(msg.error)));
        else resolve(msg.result);
      } else {
        for (const fn of this.listeners) {
          try { fn(msg); } catch { /* ignore listener errors */ }
        }
      }
    });
    ws.addEventListener('close', () => {
      for (const [id, p] of this.pending) p.reject(new Error('WebSocket closed'));
      this.pending.clear();
    });
  }

  send(method, params = {}, sessionId) {
    const id = ++this.id;
    const payload = { id, method, params };
    if (sessionId) payload.sessionId = sessionId;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      try {
        this.ws.send(JSON.stringify(payload));
      } catch (e) {
        this.pending.delete(id);
        reject(e);
      }
    });
  }

  on(fn) { this.listeners.add(fn); return () => this.listeners.delete(fn); }

  async close() {
    try { this.ws?.close(); } catch { /* ignore */ }
  }
}

async function run() {
  const opts = parseArgs(process.argv);
  let edgeProc = null;
  let wsUrl = opts.wsUrl;

  if (opts.launch) {
    console.error(`[runner] launching Edge on port ${opts.port}...`);
    edgeProc = launchEdge(opts.port);
    wsUrl = await waitForCdp(opts.port);
    console.error(`[runner] CDP ready: ${wsUrl}`);
  }

  const client = new CdpClient(wsUrl);
  await client.connect();
  console.error('[runner] connected to CDP');

  const consoleMessages = [];
  let targetId = null;
  let sessionId = null;

  try {
    // Create a dedicated target so we don't disturb existing pages.
    const created = await client.send('Target.createTarget', { url: 'about:blank' });
    targetId = created.targetId;
    const attached = await client.send('Target.attachToTarget', { targetId, flatten: true });
    sessionId = attached.sessionId;

    client.on((msg) => {
      if (msg.sessionId !== sessionId) return;
      if (msg.method === 'Runtime.consoleAPICalled') {
        const text = (msg.params.args || []).map((a) => {
          if (a.value !== undefined) return String(a.value);
          if (a.description !== undefined) return String(a.description);
          return a.type || '';
        }).join(' ');
        consoleMessages.push({ type: msg.params.type, text });
        if (text.includes('RESULT=') || msg.params.type === 'error') {
          console.error(`[page:${msg.params.type}] ${text.slice(0, 500)}`);
        }
      }
      if (msg.method === 'Runtime.exceptionThrown') {
        const d = msg.params.exceptionDetails || {};
        const text = d.text || (d.exception && d.exception.description) || 'exception';
        consoleMessages.push({ type: 'exception', text });
        console.error(`[page:exception] ${text.slice(0, 500)}`);
      }
    });

    await client.send('Runtime.enable', {}, sessionId);
    await client.send('Page.enable', {}, sessionId);

    console.error(`[runner] navigating to ${opts.targetUrl}`);
    await client.send('Page.navigate', { url: opts.targetUrl }, sessionId);

    // Poll for completion.
    const deadline = Date.now() + 120000;
    let done = false;
    let lastTitle = '';
    while (Date.now() < deadline) {
      const evalRes = await client.send('Runtime.evaluate', {
        expression: 'document.title',
        returnByValue: true,
      }, sessionId);
      lastTitle = evalRes?.result?.value;
      if (lastTitle === 'done') { done = true; break; }
      await delay(250);
    }

    if (!done) {
      console.error(`[runner] timeout waiting for title=done (last title: ${lastTitle})`);
    }

    // Capture result from DOM/global.
    const resultRes = await client.send('Runtime.evaluate', {
      expression: `(() => {
        const json = window.__WGPU_PERF_RESULT_JSON__;
        if (typeof json === 'string') return json;
        const r = window.__WGPU_PERF_RESULT__;
        if (r) return JSON.stringify(r);
        // Fallback: scrape RESULT= line from log
        const pre = document.getElementById('log');
        const text = pre ? pre.textContent || '' : '';
        const m = text.match(/RESULT=(\{[\s\S]*\})\s*$/m);
        return m ? m[1] : JSON.stringify({ error: 'no result found', title: document.title, status: (document.getElementById('status')||{}).textContent });
      })()`,
      returnByValue: true,
      awaitPromise: false,
    }, sessionId);

    const resultJson = resultRes?.result?.value;
    if (typeof resultJson === 'string') {
      console.log(resultJson);
    } else {
      console.log(JSON.stringify({ error: 'failed to read result', consoleMessages: consoleMessages.slice(-20) }));
    }

    // Print a small human-readable summary to stderr.
    try {
      const parsed = JSON.parse(resultJson);
      if (parsed && parsed.scenarios) {
        console.error('[runner] scenarios: ' + Object.keys(parsed.scenarios).join(', '));
      }
      if (parsed && parsed.errors && parsed.errors.length) {
        console.error('[runner] errors: ' + parsed.errors.join(' | '));
      }
    } catch { /* ignore */ }

    // Cleanup target.
    try { await client.send('Target.closeTarget', { targetId }); } catch { /* ignore */ }
  } finally {
    await client.close();
    if (edgeProc) {
      try { edgeProc.kill(); } catch { /* ignore */ }
    }
  }
}

run().catch((e) => {
  console.error('[runner] fatal:', e && e.stack ? e.stack : e);
  process.exit(1);
});
