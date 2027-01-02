/**
 * 對照拍照合成 —— 對「活動窗格」單獨保存（複用現有拍照合成路徑）
 *
 * 路徑設計（與主路徑 main_save_merged_canvas 同構，但不觸達主路徑任何狀態）：
 *   1) 離屏畫布（經注入的 fetchOffscreen 取用，主窗口即 main.js 的離屏池）；
 *   2) 背景填充 + 窗格圖片按自身擺放（image_rect）繪製；
 *   3) 筆跡按 draw/erase 分段：draw 段優先走本窗格調度器的 export_image
 *      （WebGPU 讀回 / Canvas2D 柵格化），失敗或 erase 段回退
 *      stroke-renderer.renderStrokesToContext 舊算法 destination-out；
 *   4) 產出 PNG data URL 交注入的 downloadPhoto（主窗口即 a[download]）。
 *
 * 每窗格一張：調用方只傳活動窗格句柄，另一窗格的像素/筆跡不進本次合成。
 */

/** 按 draw/erase 分離連續段（與主路徑 main_split_export_runs 同語義） */
export function split_photo_runs(strokes) {
    const runs = [];
    let current = null;
    for (const stroke of (Array.isArray(strokes) ? strokes : [])) {
        if (!stroke || !stroke.points || stroke.points.length < 1) continue;
        const kind = stroke.type === 'erase' ? 'erase' : 'draw';
        if (!current || current.kind !== kind) {
            current = { kind, strokes: [] };
            runs.push(current);
        }
        current.strokes.push(stroke);
    }
    return runs;
}

/**
 * 合成單窗格照片。
 * @param {Object} pane 窗格句柄（compare-pane）
 * @param {Object} options
 * @param {(width:number, height:number) => {canvas:HTMLCanvasElement, ctx:CanvasRenderingContext2D}} options.fetchOffscreen
 * @param {(entry:Object) => void} [options.releaseOffscreen]
 * @param {string} [options.bgColor]
 * @param {(dataUrl:string) => Promise<HTMLImageElement>} [options.loadImage]
 * @param {(ctx:Object, strokes:Array, opts?:Object) => Promise<void>} [options.rasterizeStrokes]
 * @param {{video:HTMLVideoElement, mirrored?:boolean, box?:{left:number, top:number, width:number, height:number}}} [options.videoFrame] 攝像頭窗格底圖（即時幀，優先於窗格圖片）。box=畫布座標繪製矩形（與窗格內顯示幾何一致，由主線程按 _video_box 同公式計算）；缺省 contain 適配 W×H 居中
 * @param {Object} [options.logger]
 * @returns {Promise<string|null>} PNG data URL；無內容/失敗時 null
 */
export async function compose_pane_photo(pane, options = {}) {
    const {
        fetchOffscreen = null,
        releaseOffscreen = null,
        bgColor = '#3a3a3a',
        loadImage = null,
        rasterizeStrokes = null,
        videoFrame = null,
        logger = console,
    } = options;

    if (!pane || pane.destroyed || typeof fetchOffscreen !== 'function') return null;

    const view = pane.view || {};
    const W = Number(view.canvasW) || 1000;
    const H = Number(view.canvasH) || 600;

    const offscreen = fetchOffscreen(W, H);
    if (!offscreen || !offscreen.ctx) return null;
    const ctx = offscreen.ctx;

    ctx.fillStyle = bgColor;
    ctx.fillRect(0, 0, W, H);

    if (videoFrame && videoFrame.video && videoFrame.video.videoWidth) {
        // 攝像頭窗格底圖：按窗格內顯示幾何繪製（box=畫布座標矩形，與
        // main_compare_layout_mirror_video 的 _video_box 同公式），保證導出 PNG
        // 中視頻與批注的相對位置和屏幕一致；無 box 時 contain 適配 W×H 居中。
        // 鏡像態按 scaleX(-1) 繪製。
        const v = videoFrame.video;
        const vw = Number(v.videoWidth) || 1;
        const vh = Number(v.videoHeight) || 1;
        let dx;
        let dy;
        let dw;
        let dh;
        if (videoFrame.box
            && [videoFrame.box.left, videoFrame.box.top, videoFrame.box.width, videoFrame.box.height]
                .every((n) => Number.isFinite(Number(n)))) {
            dx = Number(videoFrame.box.left);
            dy = Number(videoFrame.box.top);
            dw = Number(videoFrame.box.width);
            dh = Number(videoFrame.box.height);
        } else {
            const scale = Math.min(W / vw, H / vh);
            dw = vw * scale;
            dh = vh * scale;
            dx = (W - dw) / 2;
            dy = (H - dh) / 2;
        }
        if (videoFrame.mirrored) {
            ctx.save();
            ctx.translate(dx + dw, dy);
            ctx.scale(-1, 1);
            ctx.drawImage(v, 0, 0, dw, dh);
            ctx.restore();
        } else {
            ctx.drawImage(v, dx, dy, dw, dh);
        }
    } else if (pane.image && pane.image.src && pane.image.naturalWidth) {
        const rect = typeof pane.image_rect === 'function'
            ? pane.image_rect()
            : { left: 0, top: 0, width: W, height: H };
        ctx.drawImage(pane.image, rect.left, rect.top, rect.width, rect.height);
    }

    const strokes = (pane.history && pane.history.strokes) || [];
    const runs = split_photo_runs(strokes);
    for (const run of runs) {
        if (run.kind === 'erase') {
            // erase 段：destination-out 擦掉已疊上的筆跡（與主路徑同構）
            if (typeof rasterizeStrokes === 'function') {
                await rasterizeStrokes(ctx, run.strokes, {});
            }
            continue;
        }
        let url = null;
        try {
            url = await pane.export_image({
                strokes: run.strokes,
                width: W,
                height: H,
            });
        } catch (err) { url = null; }
        const img = (url && typeof loadImage === 'function') ? await loadImage(url).catch(() => null) : null;
        if (img) {
            ctx.globalCompositeOperation = 'source-over';
            ctx.drawImage(img, 0, 0, W, H);
        } else if (typeof rasterizeStrokes === 'function') {
            await rasterizeStrokes(ctx, run.strokes, {});
        }
    }
    ctx.globalCompositeOperation = 'source-over';

    const dataUrl = (offscreen.canvas && typeof offscreen.canvas.toDataURL === 'function')
        ? offscreen.canvas.toDataURL('image/png')
        : null;
    if (typeof releaseOffscreen === 'function') releaseOffscreen(offscreen);
    if (!dataUrl && logger && typeof logger.warn === 'function') {
        logger.warn('[compare] 窗格拍照合成失敗：離屏畫布不可用');
    }
    return dataUrl;
}