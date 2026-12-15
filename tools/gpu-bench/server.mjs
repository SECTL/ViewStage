/**
 * Minimal static HTTP file server for the ViewStage repo root.
 *
 * The benchmark page imports ES modules straight from `src/`, which browsers
 * refuse to do over `file://` (CORS / opaque origin). Serving the repo over
 * HTTP on 127.0.0.1 fixes that without adding a bundler.
 *
 * Usage (standalone):
 *   node tools/gpu-bench/server.mjs
 *   -> prints http://127.0.0.1:<ephemeral-port>
 *
 * As a library (used by run-edge.mjs):
 *   const { url, close } = await start_static_server({ root });
 */
import { createServer } from 'node:http';
import { readFile, stat } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const MIME_TYPES = new Map([
    ['.html', 'text/html; charset=utf-8'],
    ['.htm', 'text/html; charset=utf-8'],
    ['.js', 'text/javascript; charset=utf-8'],
    ['.mjs', 'text/javascript; charset=utf-8'],
    ['.json', 'application/json; charset=utf-8'],
    ['.wgsl', 'text/plain; charset=utf-8'],
    ['.css', 'text/css; charset=utf-8'],
    ['.svg', 'image/svg+xml'],
    ['.png', 'image/png'],
    ['.ico', 'image/x-icon'],
    ['.map', 'application/json; charset=utf-8'],
]);

/** Absolute path of the repository root (this file lives in tools/gpu-bench/). */
export function repo_root() {
    return path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
}

/** Content type for a file path (falls back to octet-stream). */
export function mime_type(file) {
    return MIME_TYPES.get(path.extname(file).toLowerCase()) || 'application/octet-stream';
}

/**
 * Resolve a request URL to a file inside `root`, or null when it escapes.
 * Guards against `..` segments, encoded separators and drive-letter tricks by
 * normalizing first and then requiring the result to stay under root.
 */
export function safe_resolve(root, request_url) {
    let pathname;
    try {
        pathname = decodeURIComponent(new URL(request_url || '/', 'http://localhost').pathname);
    } catch {
        return null;
    }
    if (pathname.includes('\0')) return null;
    const resolved = path.resolve(root, '.' + pathname);
    const rel = path.relative(root, resolved);
    if (rel === '') return resolved;
    if (rel.startsWith('..') || path.isAbsolute(rel)) return null;
    return resolved;
}

/** Create the HTTP server (not listening yet). */
export function create_static_server(root) {
    const resolved_root = path.resolve(root);
    return createServer(async (req, res) => {
        try {
            if (req.method !== 'GET' && req.method !== 'HEAD') {
                res.writeHead(405, { Allow: 'GET, HEAD' });
                res.end('Method Not Allowed');
                return;
            }
            let file = safe_resolve(resolved_root, req.url);
            if (!file) {
                res.writeHead(403);
                res.end('Forbidden');
                return;
            }
            const info = await stat(file);
            if (info.isDirectory()) file = path.join(file, 'index.html');
            const body = await readFile(file);
            res.writeHead(200, {
                'Content-Type': mime_type(file),
                'Content-Length': body.length,
                'Cache-Control': 'no-store',
            });
            if (req.method === 'HEAD') res.end();
            else res.end(body);
        } catch (err) {
            if (err && (err.code === 'ENOENT' || err.code === 'ENOTDIR')) {
                res.writeHead(404);
                res.end('Not Found');
            } else {
                res.writeHead(500);
                res.end('Internal Server Error');
            }
        }
    });
}

/**
 * Start the server on an ephemeral port.
 * @returns {Promise<{server: import('node:http').Server, url: string, port: number, host: string, close: () => Promise<void>}>}
 */
export async function start_static_server({ root = repo_root(), port = 0, host = '127.0.0.1' } = {}) {
    const server = create_static_server(root);
    await new Promise((resolve, reject) => {
        const on_error = (err) => reject(err);
        server.once('error', on_error);
        server.listen(port, host, () => {
            server.off('error', on_error);
            resolve();
        });
    });
    const address = server.address();
    const actual_port = typeof address === 'object' && address ? address.port : port;
    return {
        server,
        host,
        port: actual_port,
        url: `http://${host}:${actual_port}`,
        close: () => new Promise((resolve) => server.close(() => resolve())),
    };
}

// Standalone entry: print the URL and keep serving until Ctrl+C.
if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
    const { url } = await start_static_server({ root: repo_root() });
    console.log(url);
}
