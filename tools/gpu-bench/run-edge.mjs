#!/usr/bin/env node
/**
 * GPU benchmark driver: static server -> headless Edge -> CDP -> benchmark page.
 *
 *   node tools/gpu-bench/run-edge.mjs [--workload <name>] [--out <file>]
 *                                    [--port <n>] [--timeout <ms>] [--edge <path>] [--headed]
 *
 * Prints the JSON result (window.__BENCH_RESULT__ from the page), optionally
 * writes it to --out, then always tears down: closes the target, kills the
 * Edge process tree and stops the HTTP server. Exits non-zero on timeout or
 * when the page reports an error.
 */
import { parseArgs } from 'node:util';
import { mkdir, rm, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { setTimeout as sleep } from 'node:timers/promises';
import {
    CdpClient,
    DEFAULT_DEBUG_PORT,
    create_temp_profile,
    is_cdp_endpoint_up,
    launch_edge,
    wait_for_cdp_endpoint,
} from './cdp.mjs';
import { repo_root, start_static_server } from './server.mjs';

const { values } = parseArgs({
    options: {
        workload: { type: 'string', default: 'smoke' },
        strokes: { type: 'string' },
        query: { type: 'string', multiple: true },
        out: { type: 'string' },
        port: { type: 'string' },
        timeout: { type: 'string' },
        edge: { type: 'string' },
        headed: { type: 'boolean', default: false },
    },
});

function format_console_event(params) {
    const args = (params.args || [])
        .map((arg) => (arg.value !== undefined ? String(arg.value) : (arg.description || arg.type)))
        .join(' ');
    return `[page:${params.type}] ${args}`;
}

function format_exception_event(params) {
    const details = params.exceptionDetails || {};
    return `[page:exception] ${details.exception?.description || details.text || 'uncaught exception'}`;
}

/** Retry profile deletion: Edge children may still hold files briefly. */
async function remove_profile(dir) {
    if (!dir) return;
    for (let attempt = 0; attempt < 15; attempt++) {
        try {
            await rm(dir, { recursive: true, force: true });
            return;
        } catch {
            await sleep(200);
        }
    }
    console.error(`warning: could not fully remove temp profile ${dir}`);
}

async function main() {
    const root = repo_root();
    const port = Number(values.port || process.env.CDP_PORT || DEFAULT_DEBUG_PORT);
    const timeoutMs = Number(values.timeout || 120000);
    const workload = values.workload || 'smoke';

    const server = await start_static_server({ root });
    let edge = null;
    let cdp = null;
    let targetId = null;
    let profileDir = null;

    const cleanup = async () => {
        if (cdp) {
            if (targetId) await cdp.close_target(targetId);
            // Browser.close stops the whole Edge process tree; edge.kill() below
            // only reaches the launcher process, which is already gone.
            await cdp.close_browser();
            cdp.close();
        }
        if (edge) edge.kill();
        await remove_profile(profileDir);
        await server.close();
    };

    // Ctrl+C / termination still must not leave Edge or the server behind.
    const emergency = () => { try { edge?.kill(); } catch { /* ignore */ } };
    process.once('SIGINT', () => { emergency(); process.exit(130); });
    process.once('SIGTERM', () => { emergency(); process.exit(143); });

    try {
        if (Number.isNaN(port) || port < 1 || port > 65535) throw new Error(`invalid --port: ${values.port}`);
        if (await is_cdp_endpoint_up(port)) {
            throw new Error(`CDP port ${port} is already in use; pass --port <n> or close the other browser`);
        }

        profileDir = await create_temp_profile();
        edge = launch_edge({
            edge_path: values.edge,
            port,
            user_data_dir: profileDir,
            headless: !values.headed,
        });
        console.error(`launching Edge (debug port ${port})...`);

        const version = await wait_for_cdp_endpoint(port, { timeoutMs: 20000, launched: edge });
        console.error(`connected to ${version.Browser || 'Edge'}`);

        cdp = await CdpClient.connect(version.webSocketDebuggerUrl);
        cdp.on_event = (method, params) => {
            if (method === 'Runtime.consoleAPICalled') console.error(format_console_event(params));
            else if (method === 'Runtime.exceptionThrown') console.error(format_exception_event(params));
        };

        const pageQuery = new URLSearchParams({ workload });
        if (values.strokes) pageQuery.set('strokes', values.strokes);
        for (const pair of values.query || []) {
            const eq = pair.indexOf('=');
            if (eq < 0) pageQuery.set(pair, '1');
            else pageQuery.set(pair.slice(0, eq), pair.slice(eq + 1));
        }
        const pageUrl = `${server.url}/tools/gpu-bench/index.html?${pageQuery}`;
        console.error(`opening ${pageUrl}`);
        const target = await cdp.create_target(pageUrl);
        targetId = target.targetId;
        const attached = await cdp.attach_to_target(targetId);
        const sessionId = attached.sessionId;

        await cdp.send('Runtime.enable', {}, sessionId);
        await cdp.send('Log.enable', {}, sessionId);

        const raw = await cdp.wait_for_expression(
            'window.__BENCH_RESULT__ ? JSON.stringify(window.__BENCH_RESULT__) : null',
            { sessionId, timeoutMs },
        );
        const result = JSON.parse(raw);
        const text = JSON.stringify(result, null, 2);
        console.log(text);

        if (values.out) {
            const outPath = path.resolve(values.out);
            await mkdir(path.dirname(outPath), { recursive: true });
            await writeFile(outPath, text + '\n', 'utf8');
            console.error(`wrote ${outPath}`);
        }

        if (result && result.error) {
            console.error(`benchmark error: ${result.error}`);
            process.exitCode = 1;
        }
    } finally {
        await cleanup();
    }
}

main().catch((err) => {
    console.error(err && err.stack ? err.stack : String(err));
    process.exitCode = 1;
});
