/**
 * 對照回存 —— 窗格快照 → 單圖源緩存（sourceDataStore）記錄的純函數助手
 *
 * 退出雙圖對照時，兩個窗格的批注都要分別回存到各自對應的圖片：
 *   1) resolve_pane_image_entry：把窗格快照（imageSrc/imageMeta）匹配到
 *      state.imageList 條目（entry.full 精確相等；同 src 多條目時用 meta 消歧）；
 *   2) merge_pane_strokes_record：把窗格筆跡追加合併進該圖片既有的源記錄
 *      （視圖字段保留原記錄，缺失時用主路徑「新源默認」回退；不修改入參）。
 *
 * 本模塊零 DOM / 零全局依賴，main.js 負責接線 sourceDataStore / imageList /
 * 深拷贝（main_main_stroke_clone_deep）與 live 狀態恢復。
 */

/**
 * 在圖片列表中查找窗格快照對應的條目。
 * 規則：快照 imageSrc 與 entry.full 精確相等（src 不一致绝不寫入其它條目）；
 * 同一 src 存在多條目時，依次用 imageMeta.sourceId / imageMeta.imageIndex 消歧，
 * 都不命中則取第一個。無 imageSrc（空窗格）→ null。
 * @param {Array<Object>} imageList state.imageList（只讀）
 * @param {Object} snapshot 窗格快照（compare-pane snapshot() 形狀：{ imageSrc, imageMeta, strokes, ... }）
 * @returns {{ index:number, entry:Object }|null}
 */
export function resolve_pane_image_entry(imageList, snapshot) {
    const list = Array.isArray(imageList) ? imageList : [];
    const src = (snapshot && snapshot.imageSrc != null && snapshot.imageSrc !== '')
        ? String(snapshot.imageSrc) : null;
    if (!src) return null;
    const meta = (snapshot && snapshot.imageMeta && typeof snapshot.imageMeta === 'object')
        ? snapshot.imageMeta : null;
    const candidates = [];
    for (let i = 0; i < list.length; i++) {
        const e = list[i];
        if (e && String(e.full || '') === src) candidates.push(i);
    }
    if (candidates.length === 0) return null;
    if (candidates.length === 1) {
        const i = candidates[0];
        return { index: i, entry: list[i] };
    }
    if (meta) {
        if (meta.sourceId != null) {
            const hit = candidates.find((i) => list[i].sourceId === meta.sourceId);
            if (hit !== undefined) return { index: hit, entry: list[hit] };
        }
        const n = Number(meta.imageIndex);
        if (Number.isInteger(n) && n >= 0 && candidates.indexOf(n) !== -1) {
            return { index: n, entry: list[n] };
        }
    }
    const i = candidates[0];
    return { index: i, entry: list[i] };
}

/**
 * 把窗格筆跡合併進單圖源記錄（sourceDataStore 記錄形狀），返回**新對象**：
 *   - 視圖字段（scale/canvasX/canvasY/baseImageURL）：優先保留原記錄的值，
 *     原記錄缺失/非法時回退 fallback（與 main_load_source_data 新源默認一致）；
 *   - strokeHistory：原記錄筆跡 + 窗格筆跡（拼接；元素保持原引用，
 *     是否深拷貝由調用方決定——main.js 用 main_main_stroke_clone_deep）；
 *     seeded=true 時改為替換語義（快照為全量列表，見參數說明）；
 *   - timestamp：寫入時間（Date.now()）。
 * @param {Object|null} existing 原 sourceDataStore 記錄（null = 該源從未保存過）
 * @param {Array<Object>} strokes 窗格筆跡（snapshot.strokes）
 * @param {Object} [fallback] 默認記錄 { scale, canvasX, canvasY, baseImageURL }
 * @param {boolean} [seeded] 快照窗格是否已從源記錄播種既有筆跡（seededFromRecord）。
 *        true 時 strokeHistory 用「替換」語義（快照=播種+新增的全量列表，直接覆蓋），
 *        避免 append 造成舊筆跡重複；false 維持追加合併。
 * @returns {Object} 新記錄（strokeHistory 一定是新數組；不修改 existing / strokes）
 */
export function merge_pane_strokes_record(existing, strokes, fallback = {}, seeded = false) {
    const base = (existing && typeof existing === 'object') ? existing : {};
    const fb = (fallback && typeof fallback === 'object') ? fallback : {};
    const prevStrokes = Array.isArray(base.strokeHistory) ? base.strokeHistory : [];
    const nextStrokes = Array.isArray(strokes) ? strokes : [];
    const num = (v, d) => (Number.isFinite(Number(v)) ? Number(v) : d);
    const strokeHistory = seeded ? nextStrokes.slice() : prevStrokes.concat(nextStrokes);
    return {
        scale: num(base.scale, num(fb.scale, 1)),
        canvasX: num(base.canvasX, num(fb.canvasX, 0)),
        canvasY: num(base.canvasY, num(fb.canvasY, 0)),
        strokeHistory,
        baseImageURL: (base.baseImageURL != null)
            ? base.baseImageURL
            : (fb.baseImageURL != null ? fb.baseImageURL : null),
        timestamp: Date.now(),
    };
}
