# GPU benchmark harness (`tools/gpu-bench`)

Dependency-free (Node builtins only) harness that drives the real ViewStage
WebGPU renderer inside headless Microsoft Edge and collects timings from the
in-repo perf probe (`src/modules/canvas/wgpu/wgpu-perf-probe.js`).

Nothing under `src/` is modified. The benchmark page imports the renderer and
the probe straight from `src/` over HTTP and (page-only) wraps
`GPUAdapter.prototype.requestDevice` to request `timestamp-query` when the
adapter supports it.

## Files

| File | Purpose |
| --- | --- |
| `server.mjs` | Tiny static HTTP server for the repo root (safe path resolution, MIME types for `.html/.js/.mjs/.json/.wgsl`, ephemeral port). Needed because `file://` blocks ES module imports. |
| `cdp.mjs` | Reusable Chrome DevTools Protocol client: launch Edge, poll `/json/version`, send commands (with flattened sessions), poll expressions, close the browser, kill the process tree. |
| `run-edge.mjs` | CLI driver: starts the server, launches headless Edge, opens `index.html?workload=…`, waits for `window.__BENCH_RESULT__`, prints/writes JSON, cleans everything up. |
| `index.html` | Host page with a 1280x720 canvas and a status overlay. |
| `bench-page.mjs` | Workload runner: adapter info, feature patching, synthetic strokes, renderer + probe wiring, result publication. |
| `README.md` | This file. |

## Requirements

- Windows with Microsoft Edge installed
  (default `C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe`,
  override with `--edge <path>` or `VIEWSTAGE_EDGE_PATH`).
- Node.js with global `fetch`/`WebSocket` (Node >= 22; developed on Node 26).
- A WebGPU-capable GPU. This machine: Intel(R) UHD Graphics 630, adapter
  `intel / gen-9`, device `0x9bc8`.

## Usage

From the repo root:

```powershell
# Run the smoke workload and print the JSON result
node tools/gpu-bench/run-edge.mjs --workload smoke

# Write the result to a file
node tools/gpu-bench/run-edge.mjs --workload smoke --out bench-smoke.json

# Other options
node tools/gpu-bench/run-edge.mjs --workload smoke --port 9333 --timeout 120000
node tools/gpu-bench/run-edge.mjs --workload smoke --strokes 200 --query canvas=fake
node tools/gpu-bench/run-edge.mjs --workload smoke --headed   # visible Edge window
```

Standalone static server (prints the URL, keeps serving until Ctrl+C):

```powershell
node tools/gpu-bench/server.mjs
```

Exit code is non-zero on timeout, launch failure, or when the page publishes a
result containing `error`.

### Driver options

- `--workload <name>` – page workload (default `smoke`).
- `--out <file>` – also write the JSON result there (parent dirs created).
- `--port <n>` – CDP debug port (default `9333`; must be free).
- `--timeout <ms>` – wait limit for `window.__BENCH_RESULT__` (default `120000`).
- `--edge <path>` – Edge executable.
- `--headed` – run a normal window instead of `--headless=new`.
- `--strokes <n>` – stroke count for the smoke workload (default 20).
- `--query key=value` – extra page query parameter (repeatable).

## How it works

1. `run-edge.mjs` starts the static server on `127.0.0.1:<ephemeral>`.
2. Edge is launched with an isolated temp profile and
   `--headless=new --remote-debugging-port=<port> --enable-unsafe-webgpu
   --enable-webgpu-developer-features`.
3. `cdp.mjs` polls `http://127.0.0.1:<port>/json/version` for the WebSocket URL.
4. Over one flattened CDP session it calls `Target.createTarget` with the page
   URL, `Target.attachToTarget`, `Runtime.enable`/`Log.enable`, then polls
   `Runtime.evaluate` for `window.__BENCH_RESULT__`.
5. The page runs the workload and publishes a JSON-serializable result.
6. Cleanup always runs: close target, `Browser.close`, kill the Edge process
   tree, delete the temp profile, stop the server.

The page-side setup:

- collects adapter info (`vendor/architecture/device/description`, features,
  limits),
- wraps `requestDevice` to add `requiredFeatures: ['timestamp-query']` when the
  adapter exposes it (page-only patch; `src/` untouched),
- creates the real `create_wgpu_renderer` on a 1280x720 canvas (dpr 1),
- builds 20 synthetic polyline strokes (chains of `{fromX,fromY,toX,toY}`),
- enables the probe (`probe_set_enabled(true)`), renders 8 frames, then reads
  `probe_snapshot()`.

## Result shape (smoke)

```json
{
  "adapter": { "vendor": "intel", "architecture": "gen-9", "device": "0x9bc8",
                "description": "Intel(R) UHD Graphics 630", "features": ["..."], "limits": {} },
  "workload": "smoke",
  "gpuMs": 0,
  "cpuMs": 12.55,
  "gpuUtilPct": 0,
  "timestampQuery": true,
  "viewport": { "width": 1280, "height": 720, "dpr": 1 },
  "frames": [ { "index": 1, "cpuMs": 550.9, "gpuMs": 0,
                "passes": { "accumulate": 0, "present": 0 }, "phases": {} } ],
  "probe": { "frames": {}, "summary": {}, "counts": {} }
}
```

`gpuMs` is the median of per-frame GPU pass totals (only frames with a value
> 0 are considered); `cpuMs` is the median per-frame CPU time from the probe.

## The 7% GPU target convention

The GPU budget convention used with these numbers is the share of a 60 Hz
frame (16.667 ms) spent on the GPU:

```
gpu_util_pct = gpuMs / 16.667 * 100
```

So a "7% GPU target" means `gpu_util_pct ≈ 7`, i.e. about **1.167 ms of GPU
work per frame**. `gpuUtilPct` in the result uses exactly this formula.

## Limitations and the timestamp caveat

- Headless Edge on this machine (Intel UHD 630, Dawn/D3D12). Numbers are not
  representative of other GPUs/backends.
- **`gpuMs` is currently unreliable on this machine.** `timestamp-query` is
  advertised by the adapter and enabled on the device, and
  `timestampWrites` does reach both render passes, but the resolved values are
  frequently literal zeros or stale repeats of earlier values. A standalone
  pass can return fresh values (~0.00008 ms for an empty pass, ~0.3–0.8 ms for
  real 1280x720 passes), so the probe and the query set themselves work; the
  resolve seems to observe the query heap before/without this submission's
  writes for the renderer's frames. Treat `gpuMs`/`gpuUtilPct` as best-effort
  diagnostics, and use `cpuMs`/`wallMs`/probe phases as the reliable numbers
  until this is resolved.
- GPU timestamps measure pass time only (accumulate + present), not full
  present latency, CPU geometry build, or display latency.
- The page bypasses the real swapchain present in some diagnostic modes; the
  smoke workload keeps the canvas present path (unless `--query canvas=fake`).
- Headless rendering has no vsync, so "GPU utilization" is a derived
  convention, not a measured duty cycle.

## Workloads

- `smoke` – the real renderer, 20 synthetic strokes, 8 frames, probe snapshot.
  Optional query params: `strokes=<n>`, `canvas=fake`.
- `timestamp-probe` – standalone raw timestamp query (2 empty passes), returns
  raw values and deltas. Diagnostic.
- `probe-debug` – probe around a standalone pass with/without a draw.
  Diagnostic.
- `probe-debug2` – probe around mini passes (offscreen/present/plain,
  writeBuffer, heavy draw). Diagnostic.
- `probe-debug3` – probe around renderer-like passes using the real shaders and
  geometry, for timestamp bisection. Diagnostic.

The `probe-debug*` workloads are ad-hoc diagnostics kept for investigating the
timestamp behaviour above; they are not part of the stable benchmark surface.
