/**
 * 對照視圖 DOM —— 骨架查找 / 程序化創建 / 顯隱切換
 *
 * 唯一事實源：index.html 的靜態骨架（#compareView + 兩個窗格 + 分隔線，初始
 * 隱藏）。本模塊負責把它解析為「管理器可直接操作的句柄」；
 * 若靜態骨架缺失（其它頁面 / 測試環境），退化为程序化創建同一組 id 的節點，
 * 兩條路徑產出的結構與 id 完全一致，行為無分歧。
 */

/** 靜態骨架的 id 契約（index.html 與本文件共同遵守） */
export const COMPARE_DOM_IDS = Object.freeze({
    root: 'compareView',
    divider: 'compareDivider',
    cameraBtn: { left: 'compareCameraBtnLeft', right: 'compareCameraBtnRight' },
    left: {
        pane: 'comparePaneLeft',
        wrapper: 'comparePaneLeftWrapper',
        image: 'comparePaneLeftImage',
        hint: 'comparePaneLeftHint',
    },
    right: {
        pane: 'comparePaneRight',
        wrapper: 'comparePaneRightWrapper',
        image: 'comparePaneRightImage',
        hint: 'comparePaneRightHint',
    },
});

/**
 * 顯隱切換（兩條骨架路徑共用）：
 *  - 顯示：先置 compare-fade-start（opacity:0 起始幀）→ 強制 reflow 提交起始幀
 *    → 下一 rAF 移除 → opacity 0→1 過渡（CSS .compare-view transition）。
 *    環境無 requestAnimationFrame（測試）時同步移除，類状态無殘留。
 *  - 隱藏：直接清理淡入幀（display:none 接管，無過渡殘留）。
 * @param {Object} root compare-view 根節點
 * @param {boolean} on
 */
function apply_visible(root, on) {
    root.hidden = !on;
    if (root.classList) {
        root.classList.toggle('compare-visible', on);
        root.classList.toggle('compare-hidden', !on);
        if (on) {
            root.classList.add('compare-fade-start');
            if (typeof requestAnimationFrame === 'function' && typeof root.offsetHeight === 'number') {
                void root.offsetHeight;   // 強制 reflow：提交 opacity:0 起始幀
                requestAnimationFrame(() => root.classList.remove('compare-fade-start'));
            } else {
                root.classList.remove('compare-fade-start');
            }
        } else {
            root.classList.remove('compare-fade-start');
        }
    }
    if (on && root.removeAttribute) root.removeAttribute('hidden');
    else if (!on && root.setAttribute) root.setAttribute('hidden', '');
}

/**
 * 從文檔中查找靜態對照骨架。
 * @param {Document} doc
 * @returns {Object|null} 句柄；骨架不完整時 null
 */
export function find_compare_dom(doc) {
    if (!doc || typeof doc.getElementById !== 'function') return null;
    const root = doc.getElementById(COMPARE_DOM_IDS.root);
    if (!root) return null;

    const pick = (side) => {
        const ids = COMPARE_DOM_IDS[side];
        return {
            pane: doc.getElementById(ids.pane),
            wrapper: doc.getElementById(ids.wrapper),
            image: doc.getElementById(ids.image),
            hint: doc.getElementById(ids.hint),
            cameraBtn: doc.getElementById(ids.cameraBtn),
        };
    };

    const left = pick('left');
    const right = pick('right');
    const divider = doc.getElementById(COMPARE_DOM_IDS.divider);
    if (!left.pane || !left.wrapper || !left.image || !right.pane || !right.wrapper || !right.image) return null;

    return {
        root,
        left,
        right,
        divider,
        grip: divider ? divider.querySelector ? divider.querySelector('.compare-divider-grip') : null : null,
        set_visible(visible) {
            apply_visible(root, !!visible);
        },
        is_visible() {
            return root.hidden === false || (root.classList && root.classList.contains('compare-visible'));
        },
    };
}

/**
 * 程序化創建對照骨架（靜態骨架缺失時的後備；id 與靜態契約一致）。
 * @param {Object} options
 * @param {Document} options.doc
 * @param {HTMLElement} options.container 宿主（canvasContainer）
 * @param {(key:string) => string} [options.t] i18n 取值（用於 aria/title）
 * @returns {Object} 同 find_compare_dom 的句柄形狀
 */
export function create_compare_view(options = {}) {
    const { doc = null, container = null, t = (k) => k } = options;
    if (!doc || typeof doc.createElement !== 'function') {
        throw new Error('compare-dom: 缺少可用的 document');
    }
    const el = (tag, className, id) => {
        const node = doc.createElement(tag);
        if (className) node.className = className;
        if (id) node.id = id;
        return node;
    };

    const make_pane = (side, ids) => {
        const pane = el('div', `compare-pane compare-pane-${side}`, ids.pane);
        const wrapper = el('div', 'compare-pane-wrapper', ids.wrapper);
        const image = el('img', 'compare-pane-image', ids.image);
        image.alt = '';
        wrapper.appendChild(image);
        const hint = el('button', 'compare-pane-hint', ids.hint);
        hint.type = 'button';
        hint.textContent = t(`compare.open${side === 'left' ? 'Left' : 'Right'}`);
        // 打开摄像头按钮：窗格内显示摄像头画面（不退出对照）。空窗格提示下方，
        // 随窗格空/有图/摄像头模式显隐（CSS .compare-pane-has-image /
        // .compare-pane-camera）；图标经 theme.js data-icon 同步、文案走 i18n。
        const cameraBtn = el('button', 'compare-camera-btn', COMPARE_DOM_IDS.cameraBtn[side]);
        cameraBtn.type = 'button';
        cameraBtn.setAttribute('data-pane', side);
        cameraBtn.setAttribute('data-i18n', 'compare.openCamera');
        const cameraIcon = doc.createElement('img');
        cameraIcon.setAttribute('data-icon', 'camera');
        cameraIcon.setAttribute('width', '16');
        cameraIcon.setAttribute('height', '16');
        cameraIcon.alt = '';
        cameraBtn.appendChild(cameraIcon);
        const cameraLabel = doc.createElement('span');
        cameraLabel.setAttribute('data-i18n', 'compare.openCamera');
        cameraLabel.textContent = t('compare.openCamera');
        cameraBtn.appendChild(cameraLabel);
        pane.appendChild(wrapper);
        pane.appendChild(hint);
        pane.appendChild(cameraBtn);
        return { pane, wrapper, image, hint, cameraBtn };
    };

    const root = el('div', 'compare-view', COMPARE_DOM_IDS.root);
    root.hidden = true;
    root.classList.add('compare-hidden');

    const left = make_pane('left', COMPARE_DOM_IDS.left);
    const divider = el('div', 'compare-divider', COMPARE_DOM_IDS.divider);
    divider.setAttribute('role', 'separator');
    divider.setAttribute('aria-orientation', 'vertical');
    divider.setAttribute('tabindex', '0');
    divider.setAttribute('aria-label', t('compare.dividerHint'));
    divider.title = t('compare.dividerHint');
    const grip = el('div', 'compare-divider-grip');
    divider.appendChild(grip);
    const right = make_pane('right', COMPARE_DOM_IDS.right);

    root.appendChild(left.pane);
    root.appendChild(divider);
    root.appendChild(right.pane);
    if (container && typeof container.appendChild === 'function') {
        container.appendChild(root);
    }

    return {
        root, left, right, divider, grip,
        set_visible(visible) {
            apply_visible(root, !!visible);
        },
        is_visible() { return root.hidden === false; },
    };
}