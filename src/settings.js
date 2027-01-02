import { sanitize_trapezoid_profiles, is_trapezoid_active, get_trapezoid_profile, set_trapezoid_profile, remove_trapezoid_profile } from './modules/camera/trapezoid-config.js';
/**
 * ViewStage 设置窗口脚本
 * 
 * 功能模块：
 * - 应用设置：语言、主题、启动选项
 * - Canvas调节：画布尺寸、帧率
 * - 信号源调节：摄像头选择、分辨率、镜像
 * - 关于：版本信息、检查更新
 */

import { checkForUpdate, startDownload, installDownload, onProgress, offProgress } from './modules/update/update.js';
import { probe_supported_resolutions } from './modules/camera/camera-resolution.js';
import { CAMERA_USB_VID, match_camera_model, list_trapezoid_supported_devices } from './modules/camera/trapezoid-params.js';

// ==================== 批注渲染后端默认值解析 ====================

/**
 * 批注渲染后端（canvas2d / webgpu）取值归一。
 *
 * 2026-12-14 起默认值由 canvas2d 切换为 webgpu：
 *  - 无此键 / null / 空串 / 非字符串 / 旧值（如 'auto'）→ 一律按新默认 'webgpu' 解析
 *    （"无键 ≠ canvas2d"：老用户 config.json 从未写过此键时走 WebGPU 优先，
 *    navigator.gpu 缺失或初始化/运行失败由调度器自动 sticky 回退 Canvas2D）；
 *  - 显式 'webgpu' / 'canvas2d' 为用户主动选择，原样保留
 *    （Canvas2D 算法全量保留，仍可一键回退）。
 *
 * @param {*} value config.json / settings 对象中的 annotationBackend 原值
 * @returns {'webgpu'|'canvas2d'} 归一后的后端标识
 */
// ---------- 批注渲染后端默认值解析 ---------- 开始
function annotation_backend_resolve(value) {
    if (value === 'canvas2d' || value === 'webgpu') return value;
    return 'webgpu';
}
// ---------- 批注渲染后端默认值解析 ---------- 结束

document.addEventListener('DOMContentLoaded', async () => {
    await i18n.init_start();

    // 标记设置窗口处于打开状态：主窗口的自动更新在下载完成后据此决定
    // 是弹安装确认，还是交给本页更新界面显示「立即安装」。
    try { localStorage.setItem('viewstage.settingsWindowOpenedAt', String(Date.now())); } catch (_) {}
    window.addEventListener('beforeunload', () => {
        try { localStorage.removeItem('viewstage.settingsWindowOpenedAt'); } catch (_) {}
    });

    // ==================== 自定义弹窗函数 ====================
    function settings_show_dialog(title, message, type = 'info') {
        const existing = document.getElementById('settingsDialog');
        if (existing) existing.remove();
        
        const dialog = document.createElement('div');
        dialog.id = 'settingsDialog';
        dialog.className = 'settings-dialog-overlay';
        
        const icon = type === 'error' ? '❌' : type === 'success' ? '✅' : 'ℹ️';
        
        dialog.innerHTML = `
            <div class="settings-dialog">
                <div class="settings-dialog-icon">${icon}</div>
                <div class="settings-dialog-title">${title}</div>
                <div class="settings-dialog-message">${message}</div>
                <button class="settings-dialog-btn" id="settingsDialogClose">${window.i18n?.format_translate('common.confirm') || '确定'}</button>
            </div>
        `;
        document.body.appendChild(dialog);
        
        const closeBtn = document.getElementById('settingsDialogClose');
        closeBtn?.addEventListener('click', () => dialog.remove());
        dialog.addEventListener('click', (e) => {
            if (e.target === dialog) dialog.remove();
        });
    }
    
    // ==================== DOM 元素引用 ====================
    const btnClose = document.getElementById('btnClose');
    const auroraBg = document.getElementById('auroraBg');
    
    // ==================== 版本信息加载 ====================
    /**
     * 加载应用版本号、构建身份和版权年份
     */
    async function settings_load_version() {
        if (window.__TAURI__) {
            try {
                const { invoke } = window.__TAURI__.core;
                let buildInfo = null;
                try {
                    buildInfo = await invoke('app_fetch_build_info');
                } catch (_) {
                    // 兼容旧后端：回退到仅版本号
                }

                const version = buildInfo?.version || await invoke('app_fetch_version');
                const displayVersion = buildInfo?.prerelease ? (buildInfo.tag || `v${version}`) : version;

                const versionNumber = document.getElementById('versionNumber');
                const versionBuildInfo = document.getElementById('versionBuildInfo');
                const prereleaseBanner = document.getElementById('prereleaseBanner');
                const prereleaseBannerTag = document.getElementById('prereleaseBannerTag');
                const currentVersion = document.getElementById('currentVersion');
                const latestVersion = document.getElementById('latestVersion');

                if (versionNumber) versionNumber.textContent = displayVersion;
                const updateStatusVersion = document.getElementById('updateStatusVersion');
                if (updateStatusVersion) updateStatusVersion.textContent = displayVersion;
                if (versionBuildInfo) {
                    versionBuildInfo.textContent = buildInfo?.prerelease ? (buildInfo.semver || version) : '';
                    versionBuildInfo.style.display = buildInfo?.prerelease ? '' : 'none';
                }
                if (prereleaseBanner) {
                    prereleaseBanner.style.display = buildInfo?.prerelease ? 'flex' : 'none';
                }
                if (prereleaseBannerTag) {
                    prereleaseBannerTag.textContent = buildInfo?.prerelease ? (buildInfo.tag || '') : '';
                }
                if (currentVersion) currentVersion.textContent = version;
                if (latestVersion) latestVersion.textContent = version;
            } catch (error) {
                console.error('获取版本号失败:', error);
            }
        }
        
        const copyrightYear = document.getElementById('copyrightYear');
        if (copyrightYear) {
            copyrightYear.textContent = new Date().getFullYear();
        }

        // 初始显示当前版本（检查结果由更新页流程填充）
        settings_render_update_state_view({
            hasUpdate: false,
            latestVersion: '',
            currentVersion: document.getElementById('versionNumber')?.textContent || '',
            notes: '',
        });
    }
    
    // ==================== 摄像头设置禁用 ====================
    /**
     * @param {boolean} showPermissionBtn - 是否显示权限请求按钮（无权限时 true，无设备时 false）
     */
    function settings_hide_camera() {
        const cameraSettingItems = [
            document.querySelector('#cameraSelect')?.closest('.setting-item'),
            document.querySelector('#cameraResolutionSelect')?.closest('.setting-item'),
            document.querySelector('#mirrorToggle')?.closest('.setting-item'),
        ];
        
        cameraSettingItems.forEach(item => {
            if (item) {
                item.classList.add('disabled');
            }
        });
    }

    function settings_show_camera() {
        const cameraSettingItems = [
            document.querySelector('#cameraSelect')?.closest('.setting-item'),
            document.querySelector('#cameraResolutionSelect')?.closest('.setting-item'),
            document.querySelector('#mirrorToggle')?.closest('.setting-item'),
        ];
        
        cameraSettingItems.forEach(item => {
            if (item) {
                item.classList.remove('disabled');
            }
        });
    }

    async function settings_populate_camera_devices(selectedDeviceId) {
        const cameraSelected = document.getElementById('cameraSelected');
        const cameraOptionsContainer = document.getElementById('cameraOptions');
        const cameraResolutionSelected = document.getElementById('cameraResolutionSelected');
        if (!cameraSelected || !cameraOptionsContainer) return;

        const devices = await navigator.mediaDevices.enumerateDevices();
        const videoDevices = devices.filter(device => device.kind === 'videoinput');

        cameraOptionsContainer.innerHTML = '';

        if (videoDevices.length === 0) {
            cameraSelected.textContent = window.i18n?.format_translate('settings.noCameraDetected') || '未检测到摄像头';
            cameraResolutionSelected.textContent = '-';
            settings_hide_camera(false);
            return;
        }

        videoDevices.forEach((device, index) => {
            const option = document.createElement('div');
            option.className = 'select-option';
            option.dataset.value = device.deviceId;
            
            const cameraText = window.i18n?.format_translate('camera.camera') || '摄像头';
            let label = device.label || `${cameraText} ${index + 1}`;
            if (label.includes('back') || label.includes('后置') || label.includes('rear')) {
                label = `${window.i18n?.format_translate('camera.rearCamera') || '后置'}: ${label}`;
            } else if (label.includes('front') || label.includes('前置') || label.includes('user')) {
                label = `${window.i18n?.format_translate('camera.frontCamera') || '前置'}: ${label}`;
            }
            
            option.textContent = label;
            cameraOptionsContainer.appendChild(option);
        });

        if (selectedDeviceId) {
            const cameraOptions = cameraOptionsContainer.querySelectorAll('.select-option');
            cameraOptions.forEach(option => {
                if (option.dataset.value === selectedDeviceId) {
                    option.classList.add('selected');
                    cameraSelected.textContent = option.textContent;
                }
            });
        }

        const firstSelected = cameraOptionsContainer.querySelector('.select-option.selected');
        if (!firstSelected && cameraOptionsContainer.firstElementChild) {
            cameraOptionsContainer.firstElementChild.classList.add('selected');
            cameraSelected.textContent = cameraOptionsContainer.firstElementChild.textContent;
        }
    }
    
    // ==================== 设置加载 ====================
    /**
     * 从后端加载设置并更新UI
     */
    async function settings_load_all() {
        if (window.__TAURI__) {
            try {
                const { invoke } = window.__TAURI__.core;
                const result = await window.getSettings();
                // ---------- 批注渲染后端默认值归一（无键/旧值/非法值 → webgpu） ---------- 开始
                // 取出配置副本（避免污染 getSettings 的共享缓存），并把 annotationBackend
                // 归一为 canonical 值：老用户 config.json 无此键时按新默认 webgpu 解析。
                const settings = Object.assign(
                    {},
                    (result && typeof result === 'object' && result.settings) ? result.settings : {},
                );
                settings.annotationBackend = annotation_backend_resolve(settings.annotationBackend);
                // ---------- 批注渲染后端默认值归一（无键/旧值/非法值 → webgpu） ---------- 结束
                
                const selectSelected = document.getElementById('selectSelected');
                const languageOptions = document.querySelectorAll('#selectOptions .select-option');
                
                if (settings.language && selectSelected) {
                    languageOptions.forEach(option => {
                        if (option.dataset.value === settings.language) {
                            selectSelected.textContent = option.textContent;
                            option.classList.add('selected');
                        } else {
                            option.classList.remove('selected');
                        }
                    });
                }
                
                const cameraSelected = document.getElementById('cameraSelected');
                const cameraOptionsContainer = document.getElementById('cameraOptions');
                const cameraResolutionSelected = document.getElementById('cameraResolutionSelected');
                
                if (cameraSelected && cameraOptionsContainer) {
                    try {
                        settings_show_camera();
                        await settings_populate_camera_devices(settings.defaultCamera);
                    } catch (error) {
                        console.error('获取摄像头列表失败:', error);
                        cameraSelected.textContent = window.i18n?.format_translate('settings.getFailed') || '获取失败';
                        cameraResolutionSelected.textContent = '-';
                        settings_hide_camera();
                    }
                }
                
                const cameraResolutionOptionsContainer = document.getElementById('cameraResolutionOptions');
                
                if (cameraResolutionSelected && cameraResolutionOptionsContainer) {
                    const selectedCameraOption = cameraOptionsContainer.querySelector('.select-option.selected');
                    const selectedCameraId = selectedCameraOption ? selectedCameraOption.dataset.value : null;
                    try {
                        await settings_update_camera_resolution_options(selectedCameraId, settings.cameraWidth, settings.cameraHeight);
                    } catch (e) {
                        console.error('初始化分辨率选择失败:', e);
                    }
                }
                
                const overlayDprSelected = document.getElementById('overlayDprSelected');
                const overlayDprOptionsContainer = document.getElementById('overlayDprOptions');
                if (overlayDprSelected && overlayDprOptionsContainer) {
                    const savedOverlayDpr = settings.overlayDpr !== undefined ? settings.overlayDpr : 0;
                    const overlayDprOptions = overlayDprOptionsContainer.querySelectorAll('.select-option');
                    overlayDprOptions.forEach(option => {
                        if (parseFloat(option.dataset.value) === savedOverlayDpr) {
                            overlayDprSelected.textContent = option.textContent;
                            option.classList.add('selected');
                        } else {
                            option.classList.remove('selected');
                        }
                    });
                }

                const momentumEnabled = settings.momentumEnabled !== undefined ? settings.momentumEnabled : true;
                const momentumToggle = document.getElementById('momentumToggle');
                if (momentumToggle) {
                    momentumToggle.checked = momentumEnabled;
                }
                if (window.DRAW_CONFIG) window.DRAW_CONFIG.momentumEnabled = momentumEnabled;

                const pinchMomentumEnabled = settings.pinchMomentumEnabled !== undefined ? settings.pinchMomentumEnabled : false;
                const pinchMomentumToggle = document.getElementById('pinchMomentumToggle');
                if (pinchMomentumToggle) {
                    pinchMomentumToggle.checked = pinchMomentumEnabled;
                }
                if (window.DRAW_CONFIG) window.DRAW_CONFIG.pinchMomentumEnabled = pinchMomentumEnabled;

                const momentumLevel = settings.momentumLevel || 'normal';
                if (window.DRAW_CONFIG) window.DRAW_CONFIG.momentumLevel = momentumLevel;
                const momentumLevelSelected = document.getElementById('momentumLevelSelected');
                const momentumLevelOptions = document.getElementById('momentumLevelOptions');
                if (momentumLevelSelected && momentumLevelOptions) {
                    momentumLevelOptions.querySelectorAll('.select-option').forEach(opt => {
                        const on = opt.dataset.value === momentumLevel;
                        opt.classList.toggle('selected', on);
                        if (on) momentumLevelSelected.textContent = opt.textContent;
                    });
                }
                const palmEraserEnabled = settings.palmEraserEnabled !== undefined ? settings.palmEraserEnabled : (window.DRAW_CONFIG?.palmEraserEnabled ?? false);
                const palmEraserToggle = document.getElementById('palmEraserToggle');
                if (palmEraserToggle) {
                    palmEraserToggle.checked = palmEraserEnabled;
                }
                if (window.DRAW_CONFIG) {
                    window.DRAW_CONFIG.palmEraserEnabled = palmEraserEnabled;
                }
                // WebGPU 批注渲染（实验）开关回显 —— 开始
                const webgpuAnnotationEnabled = settings.annotationBackend === 'webgpu';
                const webgpuAnnotationToggle = document.getElementById('webgpuAnnotationToggle');
                if (webgpuAnnotationToggle) {
                    webgpuAnnotationToggle.checked = webgpuAnnotationEnabled;
                }
                if (window.DRAW_CONFIG) {
                    window.DRAW_CONFIG.annotationBackend = webgpuAnnotationEnabled ? 'webgpu' : 'canvas2d';
                }
                // WebGPU 批注渲染（实验）开关回显 —— 结束
                // 梯形校正 WebGL 渲染开关回显
                const trapezoidWebGLToggle = document.getElementById('trapezoidWebGLToggle');
                if (trapezoidWebGLToggle) {
                    trapezoidWebGLToggle.checked = settings.trapezoidWebGL === true;
                }
                function settings_load_dpr_select(id, key, defaultVal) {
                    const selSelected = document.getElementById(id.replace('Select', 'Selected'));
                    const selOptions = document.getElementById(id.replace('Select', 'Options'));
                    if (selSelected && selOptions) {
                        const saved = settings[key] !== undefined ? parseFloat(settings[key]) : defaultVal;
                        selOptions.querySelectorAll('.select-option').forEach(opt => {
                            if (parseFloat(opt.dataset.value) === saved) {
                                selSelected.textContent = opt.textContent;
                                opt.classList.add('selected');
                            } else {
                                opt.classList.remove('selected');
                            }
        });
    }
}

                settings_load_dpr_select('dprMinSelect', 'dprMin', 1);
                settings_load_dpr_select('dprMaxSelect', 'dprMax', 4);

                const DEFAULT_COLORS = [
                    '#ef4444', '#f97316', '#eab308', '#22c55e', '#06b6d4',
                    '#3b82f6', '#6366f1', '#a855f7', '#ec4899', '#f43f5e',
                    '#14b8a6', '#64748b', '#1e293b', '#000000', '#ffffff'
                ];
                const savedColors = settings.penColors || DEFAULT_COLORS;
                
                // 颜色格式转换函数
                function settings_calc_color_to_hex(color) {
                    if (typeof color === 'string') {
                        return color;
                    }
                    if (typeof color === 'object' && color.r !== undefined) {
                        return settings_calc_rgb_to_hex(color.r, color.g, color.b);
                    }
                    return '#000000';
                }
                
                function settings_calc_rgb_to_hex(r, g, b) {
                    return '#' + [r, g, b].map(x => {
                        const hex = x.toString(16);
                        return hex.length === 1 ? '0' + hex : hex;
                    }).join('');
                }
                
                for (let i = 1; i <= 15; i++) {
                    const colorBtn = document.querySelector(`.color-edit-item[data-index="${i - 1}"] .color-edit-btn`);
                    if (colorBtn) {
                        const color = savedColors[i - 1] || DEFAULT_COLORS[i - 1];
                        const hexColor = settings_calc_color_to_hex(color);
                        colorBtn.style.backgroundColor = hexColor;
                        colorBtn.dataset.color = hexColor;
                    }
                }
                
                const DEFAULT_PRESETS = [2, 5, 10, 15, 21];
                const savedPresets = settings.penSizePresets || DEFAULT_PRESETS;
                for (let i = 0; i < 5; i++) {
                    const input = document.getElementById('penPreset' + i);
                    if (input) {
                        input.value = savedPresets[i] !== undefined ? savedPresets[i] : DEFAULT_PRESETS[i];
                    }
                }

                const DEFAULT_ERASER_PRESETS = [5, 15, 25, 38, 50];
                const savedEraserPresets = settings.eraserSizePresets || DEFAULT_ERASER_PRESETS;
                for (let i = 0; i < 5; i++) {
                    const input = document.getElementById('eraserPreset' + i);
                    if (input) {
                        input.value = savedEraserPresets[i] !== undefined ? savedEraserPresets[i] : DEFAULT_ERASER_PRESETS[i];
                    }
                }

                function settings_update_default_dots(group) {
                    const saved = group === 'pen'
                        ? (settings.penWidth !== undefined ? settings.penWidth : 5)
                        : (settings.eraserSize !== undefined ? settings.eraserSize : 15);
                    document.querySelectorAll(`.preset-default-dot[data-default="${group}"]`).forEach(dot => {
                        const idx = parseInt(dot.dataset.index);
                        const input = document.getElementById((group === 'pen' ? 'penPreset' : 'eraserPreset') + idx);
                        const val = input ? parseInt(input.value) : 0;
                        dot.classList.toggle('active', val === saved);
                    });
                }
                settings_update_default_dots('pen');
                settings_update_default_dots('eraser');

                const mirrorToggle = document.getElementById('mirrorToggle');
                if (mirrorToggle) {
                    try {
                        const isMirrored = await invoke('mirror_fetch_state');
                        mirrorToggle.checked = isMirrored;
                    } catch (error) {
                        console.error('获取镜像状态失败:', error);
                        mirrorToggle.checked = false;
                    }
                }

                const frameRateModeGroup = document.getElementById('frameRateModeGroup');
                if (frameRateModeGroup) {
                    const mode = settings.frameRateMode || 'adaptive';
                    frameRateModeGroup.dataset.active = mode;
                    const buttons = frameRateModeGroup.querySelectorAll('.option-btn');
                    buttons.forEach(btn => {
                        btn.classList.toggle('active', btn.dataset.value === mode);
                    });
                    if (window.batchDrawManager) {
                        window.batchDrawManager.batch_draw_update_frame_rate(mode);
                    }
                }
                
                // 真实笔感：独立开关，开启时接管钢笔效果（旧选择保留）。
                const penRealFeelToggle = document.getElementById('penRealFeelToggle');
                if (penRealFeelToggle) {
                    const on = settings.penRealFeelEnabled === true;
                    penRealFeelToggle.checked = on;
                    if (window.DRAW_CONFIG) window.DRAW_CONFIG.penRealFeelEnabled = on;
                }

                const penEffectModeGroup = document.getElementById('penEffectModeGroup');
                if (penEffectModeGroup) {
                    const mode = settings.penEffectMode || 'limited';
                    penEffectModeGroup.dataset.active = mode;
                    const buttons = penEffectModeGroup.querySelectorAll('.option-btn');
                    buttons.forEach(btn => {
                        btn.classList.toggle('active', btn.dataset.value === mode);
                    });
                    if (window.DRAW_CONFIG) {
                        window.DRAW_CONFIG.penEffectMode = mode;
                        if (window.realPenManager) {
                            window.realPenManager.invalidate_cache();
                        }
                    }
                }

                // 外观（显示模式 / 强调色）：统一走 ThemeManager，并回填控件。
                // 配置键缺失时按 Rust 默认值（light / blue / #3b82f6）解析。
                const appearance = {
                    themeMode: THEME_MODE_KEYS.includes(settings.themeMode) ? settings.themeMode : APPEARANCE_DEFAULTS.themeMode,
                    themeAccent: typeof settings.themeAccent === 'string' && settings.themeAccent ? settings.themeAccent : APPEARANCE_DEFAULTS.themeAccent,
                    themeAccentCustom: window.ThemeManager?.theme_normalize_hex?.(settings.themeAccentCustom) || APPEARANCE_DEFAULTS.themeAccentCustom,
                };
                window.ThemeManager?.theme_apply_settings?.({
                    ...appearance,
                    showToolbarText: settings.showToolbarText === true,
                });
                settings_saved_appearance = settings_capture_appearance();
                settings_update_appearance_ui();
                
                const defaultRotationSelected = document.getElementById('defaultRotationSelected');
                const defaultRotationOptionsContainer = document.getElementById('defaultRotationOptions');
                if (defaultRotationSelected && defaultRotationOptionsContainer) {
                    const savedRotation = settings.defaultRotation || 0;
                    const rotationOptions = defaultRotationOptionsContainer.querySelectorAll('.select-option');
                    rotationOptions.forEach(option => {
                        if (parseInt(option.dataset.value) === savedRotation) {
                            defaultRotationSelected.textContent = option.textContent;
                            option.classList.add('selected');
                        } else {
                            option.classList.remove('selected');
                        }
                    });
                }
                
                const autoClearCacheDays = settings.autoClearCacheDays ?? 15;
                const autoClearCacheSelected = document.getElementById('autoClearCacheSelected');
                const autoClearCacheOptions = document.getElementById('autoClearCacheOptions');
                if (autoClearCacheSelected && autoClearCacheOptions) {
                    const options = autoClearCacheOptions.querySelectorAll('.select-option');
                    options.forEach(opt => {
                        if (parseInt(opt.dataset.value) === autoClearCacheDays) {
                            autoClearCacheSelected.textContent = opt.textContent;
                            opt.classList.add('selected');
                        }
                    });
                }

                const blackboardEnabled = settings.blackboardEnabled !== false;
                const blackboardToggle = document.getElementById('blackboardEnabledToggle');
                if (blackboardToggle) {
                    blackboardToggle.checked = blackboardEnabled;
                }

                const telemetryEnabled = settings.telemetryEnabled !== false;
                const telemetryToggle = document.getElementById('telemetryToggle');
                if (telemetryToggle) {
                    telemetryToggle.checked = telemetryEnabled;
                }

                // 自动检查更新：默认开启，只有显式 false 才回显为关。
                const autoCheckUpdateToggle = document.getElementById('autoCheckUpdateToggle');
                const autoDownloadUpdateToggle = document.getElementById('autoDownloadUpdateToggle');
                const autoCheckOn = settings.autoCheckUpdate !== false;
                const autoDownloadOn = settings.autoDownloadUpdate !== false;
                if (autoCheckUpdateToggle) {
                    autoCheckUpdateToggle.checked = autoCheckOn;
                }
                if (autoDownloadUpdateToggle) {
                    autoDownloadUpdateToggle.checked = autoDownloadOn;
                    autoDownloadUpdateToggle.disabled = !autoCheckOn;
                    const dlItem = document.getElementById('autoDownloadUpdateItem');
                    if (dlItem) dlItem.classList.toggle('disabled', !autoCheckOn);
                }

                const updateChannel = settings.updateChannel === 'prerelease' ? 'prerelease' : 'stable';
                const updateChannelSelected = document.getElementById('updateChannelSelected');
                const updateChannelOptions = document.getElementById('updateChannelOptions');
                if (updateChannelSelected && updateChannelOptions) {
                    updateChannelOptions.querySelectorAll('.select-option').forEach(opt => {
                        const on = opt.dataset.value === updateChannel;
                        opt.classList.toggle('selected', on);
                        if (on) updateChannelSelected.textContent = opt.textContent;
                    });
                }

                const blurEnabled = settings.blurEnabled === true;
                const blurToggle = document.getElementById('blurToggle');
                if (blurToggle) {
                    blurToggle.checked = blurEnabled;
                }
                document.body.classList.toggle('blur-enabled', blurEnabled);

                return settings;
            } catch (error) {
                console.error('加载设置失败:', error);
                return {};
            }
        }
        return {};
    }
    
    async function settings_save_all_local(settings) {
        if (window.__TAURI__) {
            try {
                const { invoke } = window.__TAURI__.core;
                const { emit } = window.__TAURI__.event;
                await invoke('settings_save_all', { settings });
                
                await emit('settings-changed', settings);
                
                return true;
            } catch (error) {
                console.error('保存设置失败:', error);
                return false;
            }
        }
        return false;
    }

    // ==================== 外观（显示模式 / 强调色） ====================
    // 主题包机制已退役：模式与强调色全部由 ThemeManager 写到 <html> 上，
    // 本页只负责控件回显、即时预览与增量保存（settings_save_all 按 key 合并）。
    const THEME_MODE_KEYS = ['light', 'dark', 'system'];
    const ACCENT_PRESET_KEYS = ['blue', 'green', 'orange', 'red', 'violet', 'cyan', 'pink', 'slate'];
    const APPEARANCE_DEFAULTS = { themeMode: 'light', themeAccent: 'blue', themeAccentCustom: '#3b82f6' };

    /** 最近一次「已落盘」的外观：保存失败时回滚到它。 */
    let settings_saved_appearance = { ...APPEARANCE_DEFAULTS };

    function settings_capture_appearance() {
        const tm = window.ThemeManager;
        return {
            themeMode: tm?.theme_fetch_mode?.() || APPEARANCE_DEFAULTS.themeMode,
            themeAccent: tm?.theme_fetch_accent?.() || APPEARANCE_DEFAULTS.themeAccent,
            themeAccentCustom: tm?.theme_fetch_accent_hex?.() || APPEARANCE_DEFAULTS.themeAccentCustom,
        };
    }

    /** 控件回填：模式按钮 / 色块选中态 / 自定义色输入行。 */
    function settings_update_appearance_ui() {
        const appearance = settings_capture_appearance();

        const modeGroup = document.getElementById('themeModeGroup');
        if (modeGroup) {
            modeGroup.dataset.active = appearance.themeMode;
            modeGroup.querySelectorAll('.option-btn').forEach(btn => {
                const active = btn.dataset.value === appearance.themeMode;
                btn.classList.toggle('active', active);
                btn.setAttribute('aria-pressed', active ? 'true' : 'false');
            });
        }

        const accentPicker = document.getElementById('accentPicker');
        if (accentPicker) {
            accentPicker.querySelectorAll('.accent-swatch').forEach(swatch => {
                const active = swatch.dataset.accent === appearance.themeAccent;
                swatch.classList.toggle('active', active);
                swatch.setAttribute('aria-checked', active ? 'true' : 'false');
            });
        }

        const customItem = document.getElementById('accentCustomItem');
        if (customItem) customItem.hidden = appearance.themeAccent !== 'custom';

        const colorInput = document.getElementById('accentColorInput');
        if (colorInput && colorInput.value !== appearance.themeAccentCustom) {
            colorInput.value = appearance.themeAccentCustom;
        }
        const hexInput = document.getElementById('accentHexInput');
        if (hexInput) hexInput.value = appearance.themeAccentCustom;
    }

    /** 只做即时预览，不落盘。 */
    function settings_preview_mode(mode) {
        window.ThemeManager?.theme_apply_mode?.(mode);
        settings_update_appearance_ui();
    }

    function settings_preview_accent(accent, hex) {
        window.ThemeManager?.theme_apply_accent?.(accent, hex);
        settings_update_appearance_ui();
    }

    /**
     * 落盘外观补丁；失败时回滚到最近一次已保存状态并报错。
     * 保存成功后才更新回滚基准（预览值不会污染它）。
     */
    async function settings_save_appearance(patch) {
        const rollbackTo = { ...settings_saved_appearance };
        const saved = await settings_save_all_local(patch);
        if (saved) {
            settings_saved_appearance = settings_capture_appearance();
            settings_update_appearance_ui();
            return true;
        }
        window.ThemeManager?.theme_apply_settings?.(rollbackTo);
        settings_update_appearance_ui();
        settings_show_dialog(
            window.i18n?.format_translate('settings.saveFailed') || '保存失败',
            window.i18n?.format_translate('settings.saveFailedRetry') || '保存设置失败，请重试',
            'error'
        );
        return false;
    }

    // 按设备缓存已验证的分辨率列表 + 并发去重：同一摄像头在设置窗生命周期内只 getUserMedia 一次
    const _cameraResolutionsCache = new Map();
    const _cameraResolutionsInflight = new Map();

    async function settings_fetch_supported_resolutions(deviceId) {
        const key = deviceId || '__default__';
        if (_cameraResolutionsCache.has(key)) return _cameraResolutionsCache.get(key);
        if (_cameraResolutionsInflight.has(key)) return _cameraResolutionsInflight.get(key);

        const task = (async () => {
            let stream = null;
            try {
                const constraints = deviceId
                    ? { video: { deviceId: { exact: deviceId } }, audio: false }
                    : { video: true, audio: false };
                stream = await navigator.mediaDevices.getUserMedia(constraints);
                const track = stream.getVideoTracks()[0];
                if (!track) return [];
                let caps = {};
                try { caps = track.getCapabilities?.() || {}; } catch (_) {}
                // 只保留 applyConstraints 真实验证通过的档位；旧实现把 width.max 与
                // height.max 独立拼出「最大分辨率」，经常选中设备根本不支持的组合
                return await probe_supported_resolutions(track, caps);
            } catch (error) {
                console.error('检测摄像头分辨率失败:', error);
                return [];
            } finally {
                if (stream) stream.getTracks().forEach(t => t.stop());
            }
        })();
        _cameraResolutionsInflight.set(key, task);
        try {
            const res = await task;
            if (res.length) _cameraResolutionsCache.set(key, res);
            return res;
        } finally {
            _cameraResolutionsInflight.delete(key);
        }
    }
    
    async function settings_update_camera_resolution_options(deviceId, savedWidth, savedHeight) {
        const cameraResolutionOptionsContainer = document.getElementById('cameraResolutionOptions');
        const cameraResolutionSelected = document.getElementById('cameraResolutionSelected');
        
        if (!cameraResolutionOptionsContainer || !cameraResolutionSelected) return false;
        
        cameraResolutionOptionsContainer.innerHTML = '';
        
        const resolutions = await settings_fetch_supported_resolutions(deviceId);
        
        if (resolutions.length === 0) {
            cameraResolutionSelected.textContent = window.i18n?.format_translate('settings.cannotGet') || '无法获取';
            return false;
        }
        
        resolutions.forEach(res => {
            const option = document.createElement('div');
            option.className = 'select-option';
            option.dataset.width = res.w;
            option.dataset.height = res.h;
            option.dataset.value = `${res.w}x${res.h}`;
            option.textContent = res.label;
            cameraResolutionOptionsContainer.appendChild(option);
        });
        
        const targetWidth = savedWidth || (resolutions[0]?.w || 0);
        const targetHeight = savedHeight || (resolutions[0]?.h || 0);
        const targetRes = `${targetWidth}x${targetHeight}`;
        
        const resOptions = cameraResolutionOptionsContainer.querySelectorAll('.select-option');
        let found = false;
        
        resOptions.forEach(option => {
            if (option.dataset.value === targetRes) {
                cameraResolutionSelected.textContent = option.textContent;
                option.classList.add('selected');
                found = true;
            }
        });
        
        if (!found && resOptions.length > 0) {
            const defaultOption = resOptions[0];
            cameraResolutionSelected.textContent = defaultOption.textContent;
            defaultOption.classList.add('selected');
            // 已保存的分辨率不在设备实际支持列表里：回写最高有效档，避免主窗口继续降级
            if (savedWidth || savedHeight) {
                const w = parseInt(defaultOption.dataset.width);
                const h = parseInt(defaultOption.dataset.height);
                if (w && h) await settings_save_all_local({ cameraWidth: w, cameraHeight: h });
            }
        }
        
        return true;
    }
    
    // === 梯形校正开关与标定入口 ===
    let settings_sync_trapezoid_ui = null;

    function settings_current_camera_id() {
        return document.querySelector('#cameraOptions .select-option.selected')?.dataset.value
            || document.querySelector('#cameraOptions .select-option')?.dataset.value
            || null;
    }

    async function settings_init_trapezoid_ui() {
        const toggle = document.getElementById('trapezoidToggle');
        const btn = document.getElementById('btnTrapezoidCalibrate');
        const resetBtn = document.getElementById('btnTrapezoidReset');
        if (!toggle || !btn || !resetBtn) return;
        const sync = async () => {
            try {
                const res = await window.getSettings?.();
                const profiles = sanitize_trapezoid_profiles(res?.settings?.trapezoidProfiles);
                const deviceId = settings_current_camera_id() || res?.settings?.defaultCamera || null;
                toggle.checked = is_trapezoid_active(profiles, deviceId);
                // 当前摄像头没有标定记录时禁用「重置校正」
                resetBtn.disabled = !get_trapezoid_profile(profiles, deviceId);
            } catch (_) {}
        };
        settings_sync_trapezoid_ui = sync;
        await sync();

        toggle.addEventListener('change', async () => {
            const res = await window.getSettings?.();
            const profiles = sanitize_trapezoid_profiles(res?.settings?.trapezoidProfiles) || {};
            const deviceId = settings_current_camera_id() || res?.settings?.defaultCamera || null;
            const existing = get_trapezoid_profile(profiles, deviceId);
            if (toggle.checked && !existing?.corners) {
                // 尚未标定四角：打开主窗口向导而不是启用空配置
                toggle.checked = false;
                btn.click();
                return;
            }
            const next = set_trapezoid_profile(profiles, deviceId, { enabled: toggle.checked });
            await settings_save_all_local({ trapezoidProfiles: next });
        });

        btn.addEventListener('click', async () => {
            try {
                await window.__TAURI__?.event?.emit('trapezoid-auto-calibrate-request');
                await window.__TAURI__?.window?.getCurrentWindow?.()?.minimize?.();
            } catch (e) {
                console.error('打开梯形校正失败:', e);
            }
        });

        resetBtn.addEventListener('click', async () => {
            try {
                const res = await window.getSettings?.();
                const profiles = sanitize_trapezoid_profiles(res?.settings?.trapezoidProfiles) || {};
                const deviceId = settings_current_camera_id() || res?.settings?.defaultCamera || null;
                if (!get_trapezoid_profile(profiles, deviceId)) return;
                // 清除当前摄像头的标定记录；settings-changed 会同步主窗口与本页开关
                await settings_save_all_local({ trapezoidProfiles: remove_trapezoid_profile(profiles, deviceId) });
            } catch (e) {
                console.error('重置校正失败:', e);
            }
        });

        try {
            await window.__TAURI__?.event?.listen('settings-changed', (e) => {
                if (e.payload?.trapezoidProfiles !== undefined) void sync();
            });
        } catch (_) {}
    }

    /**
     * 支持自动校正的设备表格（梯形校正页）：数据由 trapezoid-params 真相源渲染；
     * 当前连接的展台用 HID PID 识别机型（与主窗口 main_ensure_camera_model 同源），命中行高亮。
     */
    async function settings_refresh_trapezoid_devices() {
        const tbody = document.getElementById('trapezoidDeviceRows');
        if (!tbody) return;
        const translate = (key, fallback) => {
            const value = window.i18n?.format_translate?.(key);
            return value && value !== key ? value : fallback;
        };
        let currentModel = null;
        try {
            const hidPid = await window.__TAURI__?.core?.invoke('camera_light_pid');
            if (hidPid) currentModel = match_camera_model({ vid: CAMERA_USB_VID, pid: hidPid });
        } catch (_) {}
        tbody.textContent = '';
        for (const device of list_trapezoid_supported_devices()) {
            const isCurrent = device.name === currentModel;
            const tr = document.createElement('tr');
            if (isCurrent) tr.classList.add('device-current');

            const tdModel = document.createElement('td');
            const modelName = document.createElement('span');
            modelName.className = 'device-model';
            modelName.textContent = device.name;
            tdModel.appendChild(modelName);
            if (isCurrent) {
                const badge = document.createElement('span');
                badge.className = 'trapezoid-device-badge';
                badge.textContent = translate('settings.trapezoidCurrentDevice', '当前设备');
                tdModel.appendChild(badge);
            }

            const tdRes = document.createElement('td');
            for (const res of device.resolutions) {
                const line = document.createElement('div');
                line.textContent = res;
                tdRes.appendChild(line);
            }

            tr.append(tdModel, tdRes);
            tbody.appendChild(tr);
        }
    }

    settings_load_version();
    settings_load_all().then(settings => {
        if (settings.developerMode) {
            developer_options_activate();
        }
        void settings_init_trapezoid_ui();
    });
    
    // 统一接管所有自定义下拉框的展开/关闭（stopPropagation 防止事件冲突）
    function settings_init_all_selects() {
        function closeOneSelect(s) {
            s.classList.remove('open');
            const opts = document.querySelector('body > .select-options[data-owner="' + s.dataset.selectId + '"]');
            if (opts) {
                opts.style.opacity = '0';
                opts.style.visibility = 'hidden';
                setTimeout(() => {
                    if (!s.classList.contains('open')) {
                        s.appendChild(opts);
                        opts.classList.remove('up');
                        opts.style.position = '';
                        opts.style.left = '';
                        opts.style.top = '';
                        opts.style.bottom = '';
                        opts.style.minWidth = '';
                        opts.style.transform = '';
                    }
                }, 200);
            }
        }
        function closeAllSelects() {
            document.querySelectorAll('.custom-select.open').forEach(s => closeOneSelect(s));
        }
        document.addEventListener('click', closeAllSelects);
        let selectId = 0;
        document.querySelectorAll('.custom-select').forEach(select => {
            const selected = select.querySelector('.select-selected');
            if (!selected || select.dataset.selectInitialized) return;
            select.dataset.selectInitialized = 'true';
            const id = 'sel_' + (selectId++);
            select.dataset.selectId = id;
            const opts = select.querySelector('.select-options');
            if (opts) opts.dataset.owner = id;
            selected.addEventListener('click', (e) => {
                e.stopPropagation();
                document.querySelectorAll('.custom-select.open').forEach(s => {
                    if (s !== select) closeOneSelect(s);
                });
                const isOpen = select.classList.toggle('open');
                if (opts) {
                    if (isOpen) {
                        const rect = selected.getBoundingClientRect();
                        if (opts.parentNode !== document.body) {
                            document.body.appendChild(opts);
                        }
                        opts.style.visibility = 'hidden';
                        opts.style.opacity = '1';
                        void opts.offsetHeight;
                        const spaceBelow = window.innerHeight - rect.bottom;
                        const spaceAbove = rect.top;
                        const needed = opts.scrollHeight || 180;
                        const showUp = spaceBelow < needed && spaceAbove > spaceBelow;
                        opts.classList.toggle('up', showUp);
                        opts.style.position = 'fixed';
                        opts.style.left = rect.left + 'px';
                        if (showUp) {
                            opts.style.top = '';
                            opts.style.bottom = (window.innerHeight - rect.top + 4) + 'px';
                        } else {
                            opts.style.top = (rect.bottom + 4) + 'px';
                            opts.style.bottom = '';
                        }
                        opts.style.minWidth = rect.width + 'px';
                        opts.style.opacity = '1';
                        opts.style.visibility = 'visible';
                        opts.style.transform = 'translateY(0)';
                    } else {
                        if (opts.parentNode !== select) {
                            select.appendChild(opts);
                        }
                        opts.classList.remove('up');
                        opts.style.position = '';
                        opts.style.left = '';
                        opts.style.top = '';
                        opts.style.bottom = '';
                        opts.style.minWidth = '';
                        opts.style.opacity = '';
                        opts.style.visibility = '';
                        opts.style.transform = '';
                    }
                }
            });
        });
    }
    window.settings_init_all_selects = settings_init_all_selects;
    settings_init_all_selects();

    // 辅助函数：关闭下拉框并归位 portal 元素
    function closeSelect(selectEl) {
        selectEl.classList.remove('open');
        const opts = selectEl.querySelector('.select-options') || document.querySelector('body > .select-options[data-owner="' + selectEl.dataset.selectId + '"]');
        if (opts && opts.parentNode !== selectEl) {
            selectEl.appendChild(opts);
        }
        if (opts) {
            opts.classList.remove('up');
            opts.style.position = '';
            opts.style.left = '';
            opts.style.top = '';
            opts.style.bottom = '';
            opts.style.minWidth = '';
            opts.style.opacity = '';
            opts.style.visibility = '';
            opts.style.transform = '';
        }
    }

    // 语言选择
    const languageSelect = document.getElementById('languageSelect');
    const selectSelected = document.getElementById('selectSelected');
    const languageOptions = document.querySelectorAll('#selectOptions .select-option');
    if (languageSelect && selectSelected) {
        languageOptions.forEach(option => {
            option.addEventListener('click', async () => {
                const value = option.dataset.value;
                selectSelected.textContent = option.textContent;
                languageOptions.forEach(opt => opt.classList.remove('selected'));
                option.classList.add('selected');
                closeSelect(languageSelect);
                const saved = await settings_save_all_local({ language: value });
                if (saved) {
                    if (window.i18n) {
                        await window.i18n.load_messages(value);
                        window.i18n.render_page_texts();
                    }
                    const restartModal = document.getElementById('restartModal');
                    if (restartModal) restartModal.classList.add('active');
                } else {
                    settings_show_dialog(window.i18n?.format_translate('settings.saveFailed') || '保存失败', window.i18n?.format_translate('settings.saveFailedRetry') || '保存设置失败，请重试', 'error');
                }
            });
        });
    }
    
    // 摄像头选择
    const cameraSelect = document.getElementById('cameraSelect');
    const cameraSelected = document.getElementById('cameraSelected');
    const cameraOptions = document.getElementById('cameraOptions');
    if (cameraSelect && cameraSelected && cameraOptions) {
        cameraOptions.addEventListener('click', async (e) => {
            const option = e.target.closest('.select-option');
            if (!option) return;
            const value = option.dataset.value;
            cameraSelected.textContent = option.textContent;
            cameraOptions.querySelectorAll('.select-option').forEach(opt => opt.classList.remove('selected'));
            option.classList.add('selected');
            closeSelect(cameraSelect);
            try {
                const saved = await settings_save_all_local({ defaultCamera: value });
                if (saved) {
                    const currentResolutionOption = document.querySelector('#cameraResolutionOptions .select-option.selected');
                    const currentWidth = currentResolutionOption ? parseInt(currentResolutionOption.dataset.width) : null;
                    const currentHeight = currentResolutionOption ? parseInt(currentResolutionOption.dataset.height) : null;
                    const success = await settings_update_camera_resolution_options(value, currentWidth, currentHeight);
                    void settings_sync_trapezoid_ui?.();
                    if (success) {
                        const newResolutionOption = document.querySelector('#cameraResolutionOptions .select-option.selected');
                        if (newResolutionOption) {
                            const newWidth = parseInt(newResolutionOption.dataset.width);
                            const newHeight = parseInt(newResolutionOption.dataset.height);
                            if (newWidth && newHeight) {
                                await settings_save_all_local({ cameraWidth: newWidth, cameraHeight: newHeight });
                            }
                        }
                    }
                } else {
                    settings_show_dialog(window.i18n?.format_translate('settings.saveFailed') || '保存失败', window.i18n?.format_translate('settings.saveFailedRetry') || '保存设置失败，请重试', 'error');
                }
            } catch (error) {
                console.error('切换摄像头失败:', error);
                settings_show_dialog(window.i18n?.format_translate('settings.saveFailed') || '保存失败', String(error), 'error');
            }
        });
    }
    
    // 摄像头分辨率选择
    const cameraResolutionSelect = document.getElementById('cameraResolutionSelect');
    const cameraResolutionSelected = document.getElementById('cameraResolutionSelected');
    const cameraResolutionOptions = document.getElementById('cameraResolutionOptions');
    if (cameraResolutionSelect && cameraResolutionSelected && cameraResolutionOptions) {
        cameraResolutionOptions.addEventListener('click', async (e) => {
            const option = e.target.closest('.select-option');
            if (!option) return;
            const width = parseInt(option.dataset.width);
            const height = parseInt(option.dataset.height);
            cameraResolutionSelected.textContent = option.textContent;
            cameraResolutionOptions.querySelectorAll('.select-option').forEach(opt => opt.classList.remove('selected'));
            option.classList.add('selected');
            closeSelect(cameraResolutionSelect);
            try {
                await settings_save_all_local({ cameraWidth: width, cameraHeight: height, cameraResolutionAuto: false });
            } catch (error) {
                console.error('保存分辨率设置失败:', error);
            }
        });
    }
    
    // 通用选择保存（dprMin / dprMax）
    function settings_bind_select_save(id, settingsKey) {
        const sel = document.getElementById(id);
        const selSelected = document.getElementById(id.replace('Select', 'Selected'));
        const selOptions = document.getElementById(id.replace('Select', 'Options'));
        if (!sel || !selSelected || !selOptions) return;
        selOptions.addEventListener('click', async (e) => {
            const option = e.target.closest('.select-option');
            if (!option) return;
            const value = parseFloat(option.dataset.value);
            selSelected.textContent = option.textContent;
            selOptions.querySelectorAll('.select-option').forEach(opt => opt.classList.remove('selected'));
            option.classList.add('selected');
            closeSelect(sel);
            await settings_save_all_local({ [settingsKey]: value });
        });
    }
    settings_bind_select_save('dprMinSelect', 'dprMin');
    settings_bind_select_save('dprMaxSelect', 'dprMax');

    const updateChannelSelect = document.getElementById('updateChannelSelect');
    const updateChannelSelected = document.getElementById('updateChannelSelected');
    const updateChannelOptions = document.getElementById('updateChannelOptions');
    if (updateChannelSelect && updateChannelSelected && updateChannelOptions) {
        updateChannelOptions.addEventListener('click', async (e) => {
            const option = e.target.closest('.select-option');
            if (!option) return;
            const value = option.dataset.value || 'stable';
            updateChannelSelected.textContent = option.textContent;
            updateChannelOptions.querySelectorAll('.select-option').forEach(opt => opt.classList.remove('selected'));
            option.classList.add('selected');
            closeSelect(updateChannelSelect);
            await settings_save_all_local({ updateChannel: value });
            // 通道变化后下次进入更新页重新检查
            _updateChecked = false;
            _updateResult = null;
            _latestRelease = null;
            _downloadFilePath = null;
            _updateDownloadInProgress = false;
        });
    }

    const overlayDprSel = document.getElementById('overlayDprSelect');
    const overlayDprSelectedEl = document.getElementById('overlayDprSelected');
    const overlayDprOpts = document.getElementById('overlayDprOptions');
    if (overlayDprSel && overlayDprSelectedEl && overlayDprOpts) {
        overlayDprOpts.addEventListener('click', async (e) => {
            const option = e.target.closest('.select-option');
            if (!option) return;
            const value = parseFloat(option.dataset.value);
            overlayDprSelectedEl.textContent = option.textContent;
            overlayDprOpts.querySelectorAll('.select-option').forEach(opt => opt.classList.remove('selected'));
            option.classList.add('selected');
            closeSelect(overlayDprSel);
            if (window.DRAW_CONFIG) {
                window.DRAW_CONFIG.overlayDpr = value;
            }
            await settings_save_all_local({ overlayDpr: value });
            window.sync_all_overlay_dpr?.();
        });
    }

    const momentumToggle = document.getElementById('momentumToggle');
    if (momentumToggle) {
        momentumToggle.addEventListener('change', async () => {
            const value = momentumToggle.checked;
            if (window.DRAW_CONFIG) window.DRAW_CONFIG.momentumEnabled = value;
            await settings_save_all_local({ momentumEnabled: value });
        });
    }

    const pinchMomentumToggle = document.getElementById('pinchMomentumToggle');
    if (pinchMomentumToggle) {
        pinchMomentumToggle.addEventListener('change', async () => {
            const value = pinchMomentumToggle.checked;
            if (window.DRAW_CONFIG) window.DRAW_CONFIG.pinchMomentumEnabled = value;
            await settings_save_all_local({ pinchMomentumEnabled: value });
        });
    }

    const momentumLevelSelect = document.getElementById('momentumLevelSelect');
    const momentumLevelSelected = document.getElementById('momentumLevelSelected');
    const momentumLevelOptions = document.getElementById('momentumLevelOptions');
    if (momentumLevelSelect && momentumLevelSelected && momentumLevelOptions) {
        momentumLevelOptions.addEventListener('click', async (e) => {
            const option = e.target.closest('.select-option');
            if (!option) return;
            const value = option.dataset.value;
            momentumLevelSelected.textContent = option.textContent;
            momentumLevelOptions.querySelectorAll('.select-option').forEach(opt => opt.classList.remove('selected'));
            option.classList.add('selected');
            closeSelect(momentumLevelSelect);
            if (window.DRAW_CONFIG) window.DRAW_CONFIG.momentumLevel = value;
            await settings_save_all_local({ momentumLevel: value });
        });
    }


    const palmEraserToggle = document.getElementById('palmEraserToggle');
    if (palmEraserToggle) {
        palmEraserToggle.addEventListener('change', async () => {
            await settings_save_all_local({ palmEraserEnabled: palmEraserToggle.checked });
            const restartModal = document.getElementById('restartModal');
            const modalMessage = restartModal?.querySelector('.modal-message');
            if (modalMessage) {
                modalMessage.textContent = window.i18n?.format_translate('settings.languageChanged') || '需要重启应用才能生效。';
            }
            if (restartModal) restartModal.classList.add('active');
        });
    }

    // WebGPU 批注渲染（实验）开关保存 —— 开始
    const webgpuAnnotationToggle = document.getElementById('webgpuAnnotationToggle');
    if (webgpuAnnotationToggle) {
        webgpuAnnotationToggle.addEventListener('change', async () => {
            await settings_save_all_local({ annotationBackend: webgpuAnnotationToggle.checked ? 'webgpu' : 'canvas2d' });
            const restartModal = document.getElementById('restartModal');
            const modalMessage = restartModal?.querySelector('.modal-message');
            if (modalMessage) {
                modalMessage.textContent = window.i18n?.format_translate('settings.languageChanged') || '需要重启应用才能生效。';
            }
            if (restartModal) restartModal.classList.add('active');
        });
    }
    // WebGPU 批注渲染（实验）开关保存 —— 结束
    // 梯形校正 WebGL 渲染开关保存（即时生效，无需重启）
    const trapezoidWebGLToggle = document.getElementById('trapezoidWebGLToggle');
    if (trapezoidWebGLToggle) {
        trapezoidWebGLToggle.addEventListener('change', async () => {
            await settings_save_all_local({ trapezoidWebGL: trapezoidWebGLToggle.checked });
        });
    }
    
    // 自定义颜色选择器
    const colorPickerPopup = document.getElementById('colorPickerPopup');
    const colorPickerSV = document.getElementById('colorPickerSV');
    const colorPickerSVCursor = document.getElementById('colorPickerSVCursor');
    const colorPickerHue = document.getElementById('colorPickerHue');
    const colorPickerHueCursor = document.getElementById('colorPickerHueCursor');
    const colorPickerPresets = document.getElementById('colorPickerPresets');
    const colorPickerPreview = document.getElementById('colorPickerPreview');
    const colorPickerInput = document.getElementById('colorPickerInput');
    const colorPickerConfirm = document.getElementById('colorPickerConfirm');
    const colorPickerCancel = document.getElementById('colorPickerCancel');
    
    let current_color_index = 0;
    let current_hue = 0;
    let current_saturation = 100;
    let current_value = 100;
    let color_picker_overlay = null;
    
    const PRESET_COLORS = [
        '#e74c3c', '#e91e63', '#9b59b6', '#673ab7',
        '#3498db', '#00bcd4', '#1abc9c', '#2ecc71',
        '#8bc34a', '#f39c12', '#ff5722', '#795548',
        '#34495e', '#000000', '#ffffff'
    ];
    
    function settings_init_color_picker_presets() {
        if (!colorPickerPresets) return;
        colorPickerPresets.innerHTML = '';
        PRESET_COLORS.forEach(color => {
            const preset = document.createElement('div');
            preset.className = 'color-picker-preset';
            preset.style.backgroundColor = color;
            preset.addEventListener('click', () => {
                const rgb = settings_calc_hex_to_rgb(color);
                if (rgb) {
                    const hsv = settings_calc_rgb_to_hsv(rgb.r, rgb.g, rgb.b);
                    current_hue = hsv.h;
                    current_saturation = hsv.s;
                    current_value = hsv.v;
                    settings_update_color_picker_ui();
                }
            });
            colorPickerPresets.appendChild(preset);
        });
    }
    
    function settings_calc_hsv_to_rgb(h, s, v) {
        s /= 100;
        v /= 100;
        const c = v * s;
        const x = c * (1 - Math.abs((h / 60) % 2 - 1));
        const m = v - c;
        let r = 0, g = 0, b = 0;
        if (h < 60) { r = c; g = x; b = 0; }
        else if (h < 120) { r = x; g = c; b = 0; }
        else if (h < 180) { r = 0; g = c; b = x; }
        else if (h < 240) { r = 0; g = x; b = c; }
        else if (h < 300) { r = x; g = 0; b = c; }
        else { r = c; g = 0; b = x; }
        return {
            r: Math.round((r + m) * 255),
            g: Math.round((g + m) * 255),
            b: Math.round((b + m) * 255)
        };
    }
    
    function settings_calc_rgb_to_hsv(r, g, b) {
        r /= 255; g /= 255; b /= 255;
        const max = Math.max(r, g, b), min = Math.min(r, g, b);
        let h = 0, s = max === 0 ? 0 : (max - min) / max, v = max;
        if (max !== min) {
            const d = max - min;
            if (max === r) h = ((g - b) / d + (g < b ? 6 : 0)) * 60;
            else if (max === g) h = ((b - r) / d + 2) * 60;
            else h = ((r - g) / d + 4) * 60;
        }
        return { h, s: s * 100, v: v * 100 };
    }
    
    function settings_calc_rgb_to_hex(r, g, b) {
        return '#' + [r, g, b].map(x => {
            const hex = x.toString(16);
            return hex.length === 1 ? '0' + hex : hex;
        }).join('');
    }
    
    function settings_calc_hex_to_rgb(hex) {
        const result = /^#?([a-f\d]{2})([a-f\d]{2})([a-f\d]{2})$/i.exec(hex);
        return result ? {
            r: parseInt(result[1], 16),
            g: parseInt(result[2], 16),
            b: parseInt(result[3], 16)
        } : null;
    }
    
    function settings_calc_current_hex_color() {
        const rgb = settings_calc_hsv_to_rgb(current_hue, current_saturation, current_value);
        return settings_calc_rgb_to_hex(rgb.r, rgb.g, rgb.b);
    }
    
    function settings_update_color_picker_ui() {
        const rgb = settings_calc_hsv_to_rgb(current_hue, current_saturation, current_value);
        const hex = settings_calc_rgb_to_hex(rgb.r, rgb.g, rgb.b);
        
        if (colorPickerSVCursor) {
            const x = (current_saturation / 100) * 240;
            const y = (1 - current_value / 100) * 180;
            colorPickerSVCursor.style.left = x + 'px';
            colorPickerSVCursor.style.top = y + 'px';
        }
        
        if (colorPickerHueCursor) {
            const hueX = (current_hue / 360) * 240;
            colorPickerHueCursor.style.left = hueX + 'px';
        }
        
        if (colorPickerSV) {
            const hueRgb = settings_calc_hsv_to_rgb(current_hue, 100, 100);
            const hueHex = settings_calc_rgb_to_hex(hueRgb.r, hueRgb.g, hueRgb.b);
            colorPickerSV.style.backgroundColor = hueHex;
        }
        
        if (colorPickerPreview) {
            colorPickerPreview.style.backgroundColor = hex;
        }
        
        if (colorPickerInput) {
            colorPickerInput.value = hex;
        }
    }
    
    function settings_show_color_picker(index) {
        current_color_index = index;
        const colorBtn = document.querySelector(`.color-edit-item[data-index="${index}"] .color-edit-btn`);
        if (colorBtn) {
            const hex = colorBtn.dataset.color || '#3498db';
            const rgb = settings_calc_hex_to_rgb(hex);
            if (rgb) {
                const hsv = settings_calc_rgb_to_hsv(rgb.r, rgb.g, rgb.b);
                current_hue = hsv.h;
                current_saturation = hsv.s;
                current_value = hsv.v;
            }
        }
        
        settings_update_color_picker_ui();
        settings_init_color_picker_presets();
        
        if (colorPickerPopup) {
            colorPickerPopup.classList.add('active');
        }
        
        if (!color_picker_overlay) {
            color_picker_overlay = document.createElement('div');
            color_picker_overlay.className = 'color-picker-overlay';
            color_picker_overlay.addEventListener('click', settings_hide_color_picker);
            document.body.appendChild(color_picker_overlay);
        }
        color_picker_overlay.style.display = 'block';
    }
    
    function settings_hide_color_picker() {
        if (colorPickerPopup) {
            colorPickerPopup.classList.remove('active');
        }
        if (color_picker_overlay) {
            color_picker_overlay.style.display = 'none';
        }
    }
    
    function settings_handle_sv_drag(e) {
        if (!colorPickerSV) return;
        const rect = colorPickerSV.getBoundingClientRect();
        const clientX = e.touches ? e.touches[0].clientX : e.clientX;
        const clientY = e.touches ? e.touches[0].clientY : e.clientY;
        let x = Math.max(0, Math.min(clientX - rect.left, rect.width));
        let y = Math.max(0, Math.min(clientY - rect.top, rect.height));
        current_saturation = (x / rect.width) * 100;
        current_value = (1 - y / rect.height) * 100;
        settings_update_color_picker_ui();
    }
    
    function settings_handle_hue_drag(e) {
        if (!colorPickerHue) return;
        const rect = colorPickerHue.getBoundingClientRect();
        const clientX = e.touches ? e.touches[0].clientX : e.clientX;
        let x = Math.max(0, Math.min(clientX - rect.left, rect.width));
        current_hue = (x / rect.width) * 360;
        settings_update_color_picker_ui();
    }
    
    if (colorPickerSV) {
        let is_sv_dragging = false;
        colorPickerSV.addEventListener('mousedown', (e) => { is_sv_dragging = true; settings_handle_sv_drag(e); });
        colorPickerSV.addEventListener('touchstart', (e) => { is_sv_dragging = true; settings_handle_sv_drag(e); }, { passive: true });
        document.addEventListener('mousemove', (e) => { if (is_sv_dragging) settings_handle_sv_drag(e); });
        document.addEventListener('touchmove', (e) => { if (is_sv_dragging) settings_handle_sv_drag(e); }, { passive: true });
        document.addEventListener('mouseup', () => { is_sv_dragging = false; });
        document.addEventListener('touchend', () => { is_sv_dragging = false; });
    }
    
    if (colorPickerHue) {
        let is_hue_dragging = false;
        colorPickerHue.addEventListener('mousedown', (e) => { is_hue_dragging = true; settings_handle_hue_drag(e); });
        colorPickerHue.addEventListener('touchstart', (e) => { is_hue_dragging = true; settings_handle_hue_drag(e); }, { passive: true });
        document.addEventListener('mousemove', (e) => { if (is_hue_dragging) settings_handle_hue_drag(e); });
        document.addEventListener('touchmove', (e) => { if (is_hue_dragging) settings_handle_hue_drag(e); }, { passive: true });
        document.addEventListener('mouseup', () => { is_hue_dragging = false; });
        document.addEventListener('touchend', () => { is_hue_dragging = false; });
    }
    
    if (colorPickerInput) {
        colorPickerInput.addEventListener('input', () => {
            const hex = colorPickerInput.value;
            if (/^#[0-9A-Fa-f]{6}$/.test(hex)) {
                const rgb = settings_calc_hex_to_rgb(hex);
                if (rgb) {
                    const hsv = settings_calc_rgb_to_hsv(rgb.r, rgb.g, rgb.b);
                    current_hue = hsv.h;
                    current_saturation = hsv.s;
                    current_value = hsv.v;
                    settings_update_color_picker_ui();
                }
            }
        });
    }
    
    if (colorPickerConfirm) {
        colorPickerConfirm.addEventListener('click', async () => {
            const hex = settings_calc_current_hex_color();
            const colorBtn = document.querySelector(`.color-edit-item[data-index="${current_color_index}"] .color-edit-btn`);
            if (colorBtn) {
                colorBtn.style.backgroundColor = hex;
                colorBtn.dataset.color = hex;
            }
            
            const colors = [];
            for (let i = 0; i < 15; i++) {
                const btn = document.querySelector(`.color-edit-item[data-index="${i}"] .color-edit-btn`);
                const hexColor = btn ? btn.dataset.color : '#000000';
                const rgb = settings_calc_hex_to_rgb(hexColor);
                colors.push(rgb || { r: 0, g: 0, b: 0 });
            }
            await settings_save_all_local({ penColors: colors });
            
            settings_hide_color_picker();
        });
    }
    
    if (colorPickerCancel) {
        colorPickerCancel.addEventListener('click', settings_hide_color_picker);
    }
    
    document.querySelectorAll('.color-edit-btn').forEach(btn => {
        btn.addEventListener('click', () => {
            const item = btn.closest('.color-edit-item');
            if (item) {
                const index = parseInt(item.dataset.index);
                settings_show_color_picker(index);
            }
        });
    });
    
    // 默认粗细选择点
    document.querySelectorAll('.preset-default-dot').forEach(dot => {
        dot.addEventListener('click', async () => {
            const group = dot.dataset.default;
            const idx = parseInt(dot.dataset.index);
            const input = document.getElementById((group === 'pen' ? 'penPreset' : 'eraserPreset') + idx);
            if (!input) return;
            const val = parseInt(input.value);
            if (isNaN(val)) return;
            const key = group === 'pen' ? 'penWidth' : 'eraserSize';
            document.querySelectorAll(`.preset-default-dot[data-default="${group}"]`).forEach(d => d.classList.remove('active'));
            dot.classList.add('active');
            await settings_save_all_local({ [key]: val });
        });
    });

    // 画笔预设粗细
    const DEFAULT_PRESETS_BIND = [2, 5, 10, 15, 21];
    function settings_read_presets_from_ui() {
        const values = [];
        for (let i = 0; i < 5; i++) {
            const input = document.getElementById('penPreset' + i);
            values.push(input ? parseInt(input.value) || DEFAULT_PRESETS_BIND[i] : DEFAULT_PRESETS_BIND[i]);
        }
        return values;
    }
    for (let i = 0; i < 5; i++) {
        const input = document.getElementById('penPreset' + i);
        if (input) {
            input.addEventListener('change', async () => {
                let val = parseInt(input.value);
                if (isNaN(val) || val < 0) val = 0;
                if (val > 100) val = 100;
                input.value = val;
                const presets = settings_read_presets_from_ui();
                await settings_save_all_local({ penSizePresets: presets });
                settings_update_default_dots('pen');
            });
        }
    }
    const presetRestore = document.getElementById('penPresetRestore');
    if (presetRestore) {
        presetRestore.addEventListener('click', async () => {
            const defaults = DEFAULT_PRESETS_BIND;
            for (let i = 0; i < 5; i++) {
                const input = document.getElementById('penPreset' + i);
                if (input) input.value = defaults[i];
            }
            await settings_save_all_local({ penSizePresets: defaults });
            settings_update_default_dots('pen');
        });
    }

    // 橡皮擦预设粗细
    const DEFAULT_ERASER_PRESETS_BIND = [5, 15, 25, 38, 50];
    function settings_read_eraser_presets_from_ui() {
        const values = [];
        for (let i = 0; i < 5; i++) {
            const input = document.getElementById('eraserPreset' + i);
            values.push(input ? parseInt(input.value) || DEFAULT_ERASER_PRESETS_BIND[i] : DEFAULT_ERASER_PRESETS_BIND[i]);
        }
        return values;
    }
    for (let i = 0; i < 5; i++) {
        const input = document.getElementById('eraserPreset' + i);
        if (input) {
            input.addEventListener('change', async () => {
                let val = parseInt(input.value);
                if (isNaN(val) || val < 0) val = 0;
                if (val > 200) val = 200;
                input.value = val;
                const presets = settings_read_eraser_presets_from_ui();
                await settings_save_all_local({ eraserSizePresets: presets });
                settings_update_default_dots('eraser');
            });
        }
    }
    const eraserPresetRestore = document.getElementById('eraserPresetRestore');
    if (eraserPresetRestore) {
        eraserPresetRestore.addEventListener('click', async () => {
            const defaults = DEFAULT_ERASER_PRESETS_BIND;
            for (let i = 0; i < 5; i++) {
                const input = document.getElementById('eraserPreset' + i);
                if (input) input.value = defaults[i];
            }
            await settings_save_all_local({ eraserSizePresets: defaults });
            settings_update_default_dots('eraser');
        });
    }

    // 镜像开关
    const mirrorToggle = document.getElementById('mirrorToggle');
    if (mirrorToggle) {
        mirrorToggle.addEventListener('change', async () => {
            try {
                const { invoke } = window.__TAURI__.core;
                await invoke('mirror_update_state', { enabled: mirrorToggle.checked });
            } catch (error) {
                console.error('设置镜像状态失败:', error);
            }
        });
    }

    // 展台灯开关
    const cameraLightToggle = document.getElementById('cameraLightToggle');
    const cameraLightItem = document.getElementById('cameraLightItem');
    if (cameraLightToggle && cameraLightItem) {
        (async () => {
            try {
                const { invoke } = window.__TAURI__.core;
                const cameraDetected = await invoke('camera_light_detect_and_save');
                if (!cameraDetected) return;
                cameraLightItem.style.display = '';
                try {
                    const [isOn] = await invoke('camera_light_get_state');
                    cameraLightToggle.checked = isOn === true;
                } catch (_) {}
            } catch (_) {}
        })();
        // 监听其它窗口的灯状态变更，保持 toggle 同步
        if (window.__TAURI__) {
            try {
                window.__TAURI__.event.listen('camera-light-changed', (event) => {
                    const isOn = event.payload?.isOn;
                    if (isOn !== undefined) cameraLightToggle.checked = isOn;
                });
            } catch (_) {}
        }
        cameraLightToggle.addEventListener('change', async () => {
            try {
                const { invoke } = window.__TAURI__.core;
                const [isOn] = cameraLightToggle.checked
                    ? await invoke('camera_light_on')
                    : await invoke('camera_light_off');
                cameraLightToggle.checked = isOn === true;
            } catch (error) {
                console.error('展台灯控制失败:', error);
                cameraLightToggle.checked = !cameraLightToggle.checked;
            }
        });
    }

    // 帧率模式选择
    const frameRateModeGroup = document.getElementById('frameRateModeGroup');
    if (frameRateModeGroup) {
        const buttons = frameRateModeGroup.querySelectorAll('.option-btn');
        buttons.forEach(btn => {
            btn.addEventListener('click', async () => {
                const mode = btn.dataset.value;
                frameRateModeGroup.dataset.active = mode;
                buttons.forEach(b => b.classList.toggle('active', b === btn));
                await settings_save_all_local({ frameRateMode: mode });
                if (window.batchDrawManager) {
                    window.batchDrawManager.batch_draw_update_frame_rate(mode);
                }
            });
        });
    }
    
    // 真实笔感开关
    const penRealFeelToggle = document.getElementById('penRealFeelToggle');
    if (penRealFeelToggle) {
        penRealFeelToggle.addEventListener('change', async () => {
            const value = penRealFeelToggle.checked;
            if (window.DRAW_CONFIG) window.DRAW_CONFIG.penRealFeelEnabled = value;
            await settings_save_all_local({ penRealFeelEnabled: value });
        });
    }

    // 钢笔效果模式选择
    const penEffectModeGroup = document.getElementById('penEffectModeGroup');
    if (penEffectModeGroup) {
        const buttons = penEffectModeGroup.querySelectorAll('.option-btn');
        buttons.forEach(btn => {
            btn.addEventListener('click', async () => {
                const mode = btn.dataset.value;
                penEffectModeGroup.dataset.active = mode;
                buttons.forEach(b => b.classList.toggle('active', b === btn));
                await settings_save_all_local({ penEffectMode: mode });
                if (window.DRAW_CONFIG) {
                    window.DRAW_CONFIG.penEffectMode = mode;
                    if (window.realPenManager) {
                        window.realPenManager.invalidate_cache();
                    }
                }
            });
        });
    }

    // 外观：显示模式（点击立即生效，再增量保存）
    const themeModeGroup = document.getElementById('themeModeGroup');
    if (themeModeGroup) {
        themeModeGroup.querySelectorAll('.option-btn').forEach(btn => {
            btn.addEventListener('click', async () => {
                const mode = btn.dataset.value;
                if (!THEME_MODE_KEYS.includes(mode)) return;
                if (window.ThemeManager?.theme_fetch_mode?.() === mode) return;
                settings_preview_mode(mode);
                await settings_save_appearance({ themeMode: mode });
            });
        });
    }

    // 外观：强调色色块（自定义色块只展开输入行，落盘交给输入框 change）
    const accentPicker = document.getElementById('accentPicker');
    if (accentPicker) {
        accentPicker.addEventListener('click', async (e) => {
            const swatch = e.target.closest('.accent-swatch');
            if (!swatch) return;
            const key = swatch.dataset.accent;
            if (key === 'custom') {
                const hexInput = document.getElementById('accentHexInput');
                const hex = window.ThemeManager?.theme_normalize_hex?.(hexInput?.value)
                    || settings_saved_appearance.themeAccentCustom;
                settings_preview_accent('custom', hex);
                return;
            }
            if (!ACCENT_PRESET_KEYS.includes(key)) return;
            if (window.ThemeManager?.theme_fetch_accent?.() === key) return;
            settings_preview_accent(key);
            await settings_save_appearance({ themeAccent: key });
        });
        accentPicker.addEventListener('keydown', (e) => {
            if (!['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(e.key)) return;
            const swatches = Array.from(accentPicker.querySelectorAll('.accent-swatch'));
            if (!swatches.length) return;
            const current = swatches.indexOf(document.activeElement);
            if (current < 0) return;
            e.preventDefault();
            let next = current;
            if (e.key === 'ArrowLeft') next = (current - 1 + swatches.length) % swatches.length;
            if (e.key === 'ArrowRight') next = (current + 1) % swatches.length;
            if (e.key === 'Home') next = 0;
            if (e.key === 'End') next = swatches.length - 1;
            swatches[next].focus();
        });
    }

    // 外观：自定义强调色（input 只预览，change 才落盘；非法 Hex 还原不保存）
    const accentColorInput = document.getElementById('accentColorInput');
    const accentHexInput = document.getElementById('accentHexInput');

    function settings_sync_custom_accent_inputs(hex) {
        if (accentColorInput && accentColorInput.value !== hex) accentColorInput.value = hex;
        if (accentHexInput && accentHexInput.value !== hex) accentHexInput.value = hex;
    }

    function settings_preview_custom_accent(hex) {
        if (!hex) return;
        settings_sync_custom_accent_inputs(hex);
        settings_preview_accent('custom', hex);
    }

    if (accentColorInput) {
        accentColorInput.addEventListener('input', () => {
            settings_preview_custom_accent(window.ThemeManager?.theme_normalize_hex?.(accentColorInput.value));
        });
        accentColorInput.addEventListener('change', async () => {
            const hex = window.ThemeManager?.theme_normalize_hex?.(accentColorInput.value);
            if (!hex) return;
            await settings_save_appearance({ themeAccent: 'custom', themeAccentCustom: hex });
        });
    }

    if (accentHexInput) {
        accentHexInput.addEventListener('input', () => {
            settings_preview_custom_accent(window.ThemeManager?.theme_normalize_hex?.(accentHexInput.value));
        });
        accentHexInput.addEventListener('change', async () => {
            const hex = window.ThemeManager?.theme_normalize_hex?.(accentHexInput.value);
            if (!hex) {
                settings_sync_custom_accent_inputs(settings_capture_appearance().themeAccentCustom);
                return;
            }
            await settings_save_appearance({ themeAccent: 'custom', themeAccentCustom: hex });
        });
    }
    
    // 默认旋转角度选择
    const defaultRotationSelect = document.getElementById('defaultRotationSelect');
    const defaultRotationSelected = document.getElementById('defaultRotationSelected');
    if (defaultRotationSelect && defaultRotationSelected) {
        document.querySelectorAll('#defaultRotationOptions .select-option').forEach(option => {
            option.addEventListener('click', async () => {
                const value = parseInt(option.dataset.value);
                defaultRotationSelected.textContent = option.textContent;
                document.querySelectorAll('#defaultRotationOptions .select-option').forEach(opt => opt.classList.remove('selected'));
                option.classList.add('selected');
                closeSelect(defaultRotationSelect);
                await settings_save_all_local({ defaultRotation: value });
            });
        });
    }
    
    const btnReset = document.getElementById('btnReset');
    const modalOverlay = document.getElementById('modalOverlay');
    const modalCancel = document.getElementById('modalCancel');
    const modalConfirm = document.getElementById('modalConfirm');
    
    // 导出设置
    const btnExportSettings = document.getElementById('btnExportSettings');
    if (btnExportSettings && window.__TAURI__) {
        btnExportSettings.addEventListener('click', async () => {
            try {
                const { invoke } = window.__TAURI__.core;
                const { save } = window.__TAURI__.dialog;
                const { writeTextFile } = window.__TAURI__.fs;
                
                const result = await window.getSettings();
                const jsonStr = JSON.stringify(result.settings, null, 2);
                
                const filePath = await save({
                    defaultPath: 'viewstage-settings.json',
                    filters: [{ name: 'JSON', extensions: ['json'] }]
                });
                
                if (filePath) {
                    await writeTextFile(filePath, jsonStr);
                    console.log('设置已导出:', filePath);
                }
            } catch (error) {
                console.error('导出设置失败:', error);
                settings_show_dialog(window.i18n?.format_translate('settings.exportFailed') || '导出失败', String(error), 'error');
            }
        });
    }
    
    // 导入设置
    const btnImportSettings = document.getElementById('btnImportSettings');
    if (btnImportSettings && window.__TAURI__) {
        btnImportSettings.addEventListener('click', async () => {
            try {
                const { invoke } = window.__TAURI__.core;
                const { open } = window.__TAURI__.dialog;
                const { readTextFile } = window.__TAURI__.fs;
                
                const filePath = await open({
                    filters: [{ name: 'JSON', extensions: ['json'] }]
                });
                
                if (filePath) {
                    const jsonStr = await readTextFile(filePath);
                    const settings = JSON.parse(jsonStr);
                    
                await invoke('settings_save_all', { settings });
                    console.log('设置已导入:', filePath);
                    
                    // 重新加载页面以应用新设置
                    location.reload();
                }
            } catch (error) {
                console.error('导入设置失败:', error);
                settings_show_dialog(window.i18n?.format_translate('settings.importFailed') || '导入失败', String(error), 'error');
            }
        });
    }

    if (btnReset && modalOverlay && window.__TAURI__) {
        btnReset.addEventListener('click', () => {
            const modalTitle = modalOverlay.querySelector('.modal-title');
            const modalMessage = modalOverlay.querySelector('.modal-message');
            if (modalTitle && modalMessage) {
                modalTitle.textContent = window.i18n?.format_translate('settings.confirmReset') || '确认重置';
                modalMessage.textContent = window.i18n?.format_translate('settings.resetWarning') || '确定要重置应用吗？这将删除所有设置并重启应用。';
            }
            modalConfirm.dataset.action = 'reset';
            modalOverlay.classList.add('active');
        });
        
        modalCancel.addEventListener('click', () => {
            modalOverlay.classList.remove('active');
            delete modalConfirm.dataset.action;
        });
        
        modalOverlay.addEventListener('click', (e) => {
            if (e.target === modalOverlay) {
                modalOverlay.classList.remove('active');
                delete modalConfirm.dataset.action;
            }
        });
        
        modalConfirm.addEventListener('click', async () => {
            try {
                const { invoke } = window.__TAURI__.core;
                const { getCurrentWebview } = window.__TAURI__.webview;
                const webview = getCurrentWebview();
                await webview.clearAllBrowsingData();
                await invoke('settings_delete_all');
            } catch (error) {
                console.error('重置失败:', error);
                settings_show_dialog(window.i18n?.format_translate('settings.saveFailed') || '保存失败', String(error), 'error');
                modalOverlay.classList.remove('active');
            }
        });
    }
    
    // 缓存管理
    const cacheSizeEl = document.getElementById('cacheSize');
    const btnClearCache = document.getElementById('btnClearCache');
    
    async function settings_update_cache_size() {
        if (!window.__TAURI__) return;
        try {
            const { invoke } = window.__TAURI__.core;
            const size = await invoke('cache_fetch_size');
            if (cacheSizeEl) {
                if (size === 0) {
                    cacheSizeEl.textContent = '(0 B)';
                } else if (size < 1024) {
                    cacheSizeEl.textContent = `(${size} B)`;
                } else if (size < 1024 * 1024) {
                    cacheSizeEl.textContent = `(${(size / 1024).toFixed(1)} KB)`;
                } else if (size < 1024 * 1024 * 1024) {
                    cacheSizeEl.textContent = `(${(size / 1024 / 1024).toFixed(1)} MB)`;
                } else {
                    cacheSizeEl.textContent = `(${(size / 1024 / 1024 / 1024).toFixed(2)} GB)`;
                }
            }
        } catch (error) {
            console.error('获取缓存大小失败:', error);
        }
    }
    
    settings_update_cache_size();
    
    if (btnClearCache && window.__TAURI__) {
        btnClearCache.addEventListener('click', async () => {
            try {
                const { invoke } = window.__TAURI__.core;
                const result = await invoke('cache_delete_all');
                settings_show_dialog(window.i18n?.format_translate('settings.clearComplete') || '清除完成', result, 'success');
                settings_update_cache_size();
            } catch (error) {
                console.error('清除缓存失败:', error);
                settings_show_dialog(window.i18n?.format_translate('settings.clearFailed') || '清除失败', String(error), 'error');
            }
        });
    }
    
    // 自动清除缓存设置
    const autoClearCacheSelect = document.getElementById('autoClearCacheSelect');
    const autoClearCacheSelected = document.getElementById('autoClearCacheSelected');
    const autoClearCacheOptions = document.getElementById('autoClearCacheOptions');
    
    if (autoClearCacheSelect && autoClearCacheSelected && autoClearCacheOptions && window.__TAURI__) {
        autoClearCacheOptions.querySelectorAll('.select-option').forEach(option => {
            option.addEventListener('click', async () => {
                const days = parseInt(option.dataset.value);
                autoClearCacheSelected.textContent = option.textContent;
                closeSelect(autoClearCacheSelect);
                
                if (days === 0) {
                    settings_show_dialog(window.i18n?.format_translate('common.warning') || '警告', window.i18n?.format_translate('errors.autoClearWarning') || '若关闭自动清理可能导致C盘异常，强烈建议打开自动清理功能', 'error');
                }
                await settings_save_all_local({ autoClearCacheDays: days });
            });
        });
    }
    
    // 打开日志目录
    const btnOpenLogDir = document.getElementById('btnOpenLogDir');

    // 小黑板开关
    const blackboardToggle = document.getElementById('blackboardEnabledToggle');
    if (blackboardToggle) {
        blackboardToggle.addEventListener('change', async () => {
            await settings_save_all_local({ blackboardEnabled: blackboardToggle.checked });
            const restartModal = document.getElementById('restartModal');
            const modalMessage = restartModal?.querySelector('.modal-message');
            if (modalMessage) {
                modalMessage.textContent = window.i18n?.format_translate('settings.languageChanged') || '需要重启应用才能生效。';
            }
            if (restartModal) restartModal.classList.add('active');
        });
    }

    // 遥测功能开关
    const telemetryToggle = document.getElementById('telemetryToggle');
    if (telemetryToggle) {
        telemetryToggle.addEventListener('change', async () => {
            await settings_save_all_local({ telemetryEnabled: telemetryToggle.checked });
        });
    }

    // 自动检查更新开关：保存后由 settings-changed 通知主窗口的控制器。
    const autoCheckUpdateToggle = document.getElementById('autoCheckUpdateToggle');
    const autoDownloadUpdateToggle = document.getElementById('autoDownloadUpdateToggle');
    if (autoCheckUpdateToggle) {
        autoCheckUpdateToggle.addEventListener('change', async () => {
            const enabled = autoCheckUpdateToggle.checked;
            if (autoDownloadUpdateToggle) {
                autoDownloadUpdateToggle.disabled = !enabled;
                const dlItem = document.getElementById('autoDownloadUpdateItem');
                if (dlItem) dlItem.classList.toggle('disabled', !enabled);
            }
            await settings_save_all_local({ autoCheckUpdate: enabled });
        });
    }
    if (autoDownloadUpdateToggle) {
        autoDownloadUpdateToggle.addEventListener('change', async () => {
            await settings_save_all_local({ autoDownloadUpdate: autoDownloadUpdateToggle.checked });
        });
    }

    // 界面模糊效果开关
    const blurToggle = document.getElementById('blurToggle');
    if (blurToggle) {
        blurToggle.addEventListener('change', async () => {
            document.body.classList.toggle('blur-enabled', blurToggle.checked);
            await settings_save_all_local({ blurEnabled: blurToggle.checked });
        });
    }

    if (btnOpenLogDir && window.__TAURI__) {
        btnOpenLogDir.addEventListener('click', async () => {
            try {
                const { invoke } = window.__TAURI__.core;
                const { openPath } = window.__TAURI__.opener;
                
                const logDir = await invoke('dir_fetch_log');
                
                await openPath(logDir);
            } catch (error) {
                console.error('打开日志目录失败:', error);
                settings_show_dialog(window.i18n?.format_translate('common.error') || '错误', window.i18n?.format_translate('settings.openLogDirFailed') || '打开日志目录失败', 'error');
            }
        });
    }
    
    const restartModal = document.getElementById('restartModal');
    const restartLater = document.getElementById('restartLater');
    const restartNow = document.getElementById('restartNow');
    
    if (restartModal && window.__TAURI__) {
        restartLater.addEventListener('click', () => {
            restartModal.classList.remove('active');
        });
        
        restartModal.addEventListener('click', (e) => {
            if (e.target === restartModal) {
                restartModal.classList.remove('active');
            }
        });
        
        restartNow.addEventListener('click', async () => {
            try {
                const { invoke } = window.__TAURI__.core;
                await invoke('app_restart_process');
            } catch (error) {
                console.error('重启失败:', error);
                settings_show_dialog(window.i18n?.format_translate('settings.saveFailed') || '保存失败', String(error), 'error');
            }
        });
    }
    
    let blobs = [];
    let animationId = null;
    let lastFrameTime = 0;
    const frameInterval = 33; // ~30 FPS
    
    function settings_calc_random_color() {
        const hue = Math.floor(Math.random() * 360);
        const saturation = 55 + Math.floor(Math.random() * 25);
        const lightness = 45 + Math.floor(Math.random() * 20);
        return `hsla(${hue}, ${saturation}%, ${lightness}%, 0.6)`;
    }
    
    function settings_create_blobs() {
        if (!auroraBg) return;
        
        auroraBg.innerHTML = '';
        blobs = [];
        
        const blobCount = 5;
        const width = window.innerWidth;
        const height = window.innerHeight;
        
        for (let i = 0; i < blobCount; i++) {
            const blob = document.createElement('div');
            blob.className = 'aurora-blob';
            
            const size = 400 + Math.random() * 300;
            blob.style.width = size + 'px';
            blob.style.height = size + 'px';
            blob.style.background = settings_calc_random_color();
            
            auroraBg.appendChild(blob);
            
            const x = Math.random() * width;
            const y = Math.random() * height;
            const angle = Math.random() * Math.PI * 2;
            const speed = 0.5 + Math.random() * 1.5;
            
            blobs.push({
                element: blob,
                x: x,
                y: y,
                vx: Math.cos(angle) * speed,
                vy: Math.sin(angle) * speed,
                speed: speed
            });
        }
    }
    
    function settings_update_blobs(currentTime) {
        if (currentTime - lastFrameTime < frameInterval) {
            animationId = requestAnimationFrame(settings_update_blobs);
            return;
        }
        lastFrameTime = currentTime;
        
        const width = window.innerWidth;
        const height = window.innerHeight;
        
        blobs.forEach(blob => {
            blob.x += blob.vx;
            blob.y += blob.vy;
            
            // 边界反弹
            if (blob.x < -200 || blob.x > width + 200) {
                blob.vx = -blob.vx;
                blob.x = Math.max(-200, Math.min(width + 200, blob.x));
            }
            if (blob.y < -200 || blob.y > height + 200) {
                blob.vy = -blob.vy;
                blob.y = Math.max(-200, Math.min(height + 200, blob.y));
            }
            
            blob.element.style.transform = `translate(${blob.x}px, ${blob.y}px)`;
        });
        
        animationId = requestAnimationFrame(settings_update_blobs);
    }
    
    function settings_start_aurora() {
        if (blobs.length === 0) {
            settings_create_blobs();
        }
        if (!animationId) {
            lastFrameTime = 0;
            settings_update_blobs(performance.now());
        }
    }
    
    function settings_hide_aurora() {
        if (animationId) {
            cancelAnimationFrame(animationId);
            animationId = null;
        }
    }
    
    if (btnClose) {
        btnClose.addEventListener('click', async () => {
            if (window.__TAURI__) {
                try {
                    const { getCurrentWindow } = window.__TAURI__.window;
                    const appWindow = getCurrentWindow();
                    await appWindow.close();
                } catch (error) {
                    console.error('关闭窗口失败:', error);
                }
            }
        });
    }

    // macOS 风格红绿灯：红=关闭，黄=最小化
    const btnMin = document.getElementById('btnMin');
    if (btnMin) {
        btnMin.addEventListener('click', async () => {
            try {
                if (window.__TAURI__?.window?.getCurrentWindow) {
                    await window.__TAURI__.window.getCurrentWindow().minimize();
                }
            } catch (e) {
                console.warn('[settings] 最小化失败:', e);
            }
        });
    }


    const sidebarBtns = document.querySelectorAll('.sidebar-btn');
    const pages = document.querySelectorAll('.page');
    
    function settings_show_page(pageId) {
        pages.forEach(page => page.classList.remove('active'));
        const targetPage = document.getElementById(pageId);
        if (targetPage) {
            targetPage.classList.add('active');
        }
        
        if (auroraBg) {
            const showAurora = window.ThemeManager?.theme_fetch_aurora_effect?.() ?? true;
            if ((pageId === 'pageAbout' || pageId === 'pageUpdate') && showAurora) {
                settings_start_aurora();
                auroraBg.classList.add('active');
            } else {
                auroraBg.classList.remove('active');
                settings_hide_aurora();
            }
        }

        if (pageId === 'pageUpdate') {
            setupCheckUpdate();
        }
    }

    sidebarBtns.forEach(btn => {
        btn.addEventListener('click', () => {
            sidebarBtns.forEach(b => b.classList.remove('active'));
            btn.classList.add('active');
            
            const pageMap = {
                'btnApp': 'pageApp',
                'btnSource': 'pageSource',
                'btnRender': 'pageRender',
                'btnAnnotation': 'pageAnnotation',
                'btnCanvas': 'pageCanvas',
                'btnTheme': 'pageTheme',
                'btnStorage': 'pageStorage',
                'btnUpdatePage': 'pageUpdate',
                'btnAbout': 'pageAbout'
            };
            
            const pageId = pageMap[btn.id];
            if (pageId) {
                settings_show_page(pageId);
            }
        });
    });

    const btnUpdate = document.getElementById('btnUpdate');
    if (btnUpdate) {
        btnUpdate.addEventListener('click', () => {
            document.querySelectorAll('.sidebar-btn').forEach(b => b.classList.remove('active'));
            document.getElementById('btnUpdatePage')?.classList.add('active');
            settings_show_page('pageUpdate');
        });
    }

    const entryUpdateOptions = document.getElementById('entryUpdateOptions');
    if (entryUpdateOptions) {
        const openUpdateOptions = () => {
            document.querySelectorAll('.sidebar-btn').forEach(b => b.classList.remove('active'));
            document.getElementById('btnUpdatePage')?.classList.add('active');
            settings_show_page('pageUpdateOptions');
        };
        entryUpdateOptions.addEventListener('click', openUpdateOptions);
        entryUpdateOptions.addEventListener('keydown', (e) => {
            if (e.key === 'Enter' || e.key === ' ') {
                e.preventDefault();
                openUpdateOptions();
            }
        });
    }

    const btnUpdateOptionsBack = document.getElementById('btnUpdateOptionsBack');
    if (btnUpdateOptionsBack) {
        btnUpdateOptionsBack.addEventListener('click', () => {
            document.querySelectorAll('.sidebar-btn').forEach(b => b.classList.remove('active'));
            document.getElementById('btnUpdatePage')?.classList.add('active');
            settings_show_page('pageUpdate');
        });
    }

    // 梯形校正独立页面：摄像头设置页留入口，侧边栏仍高亮「摄像头设置」
    const entryTrapezoid = document.getElementById('entryTrapezoid');
    if (entryTrapezoid) {
        const openTrapezoidPage = () => {
            document.querySelectorAll('.sidebar-btn').forEach(b => b.classList.remove('active'));
            document.getElementById('btnSource')?.classList.add('active');
            settings_show_page('pageTrapezoid');
            void settings_refresh_trapezoid_devices();
        };
        entryTrapezoid.addEventListener('click', openTrapezoidPage);
        entryTrapezoid.addEventListener('keydown', (e) => {
            if (e.key === 'Enter' || e.key === ' ') {
                e.preventDefault();
                openTrapezoidPage();
            }
        });
    }

    const btnTrapezoidBack = document.getElementById('btnTrapezoidBack');
    if (btnTrapezoidBack) {
        btnTrapezoidBack.addEventListener('click', () => {
            document.querySelectorAll('.sidebar-btn').forEach(b => b.classList.remove('active'));
            document.getElementById('btnSource')?.classList.add('active');
            settings_show_page('pageSource');
        });
    }

    const updateNotesToggle = document.getElementById('updateNotesToggle');
    if (updateNotesToggle) {
        updateNotesToggle.addEventListener('click', () => {
            const notes = document.getElementById('updateNotesBody');
            if (!notes) return;
            const expanded = updateNotesToggle.dataset.expanded === '1';
            if (expanded) {
                notes.classList.add('is-collapsed');
                updateNotesToggle.dataset.expanded = '0';
                updateNotesToggle.textContent = window.i18n?.format_translate('settings.showMore') || '展开';
            } else {
                notes.classList.remove('is-collapsed');
                updateNotesToggle.dataset.expanded = '1';
                updateNotesToggle.textContent = window.i18n?.format_translate('settings.showLess') || '收起';
            }
        });
    }

    // ==================== 更新功能（OOBE 风格） ====================

    let _latestRelease = null;
    let _updateDownloadInProgress = false;
    let _downloadFilePath = null;
    let _downloadCancelled = false;
    let _updateChecked = false;
    let _updateResult = null;

    const _upd = {
        banner: document.getElementById('updateBanner'),
        notes: document.getElementById('updateNotes'),
        status: document.getElementById('updateStatus'),
        progress: document.getElementById('updateDownloadProgress'),
        progressBar: document.getElementById('updateProgressBar'),
        progressText: document.getElementById('updateProgressText'),
        btnDownload: document.getElementById('btnUpdateDownload'),
        appInfo: document.getElementById('updateAppInfo'),
    };

    // 自动更新由主窗口的控制器负责；这里通过事件 / localStorage 同步它的状态。
    let _autoReadyPath = null;

    function _update_text(key, fallback) {
        const value = window.i18n?.format_translate(key);
        return (value && value !== key) ? value : fallback;
    }

    function _read_auto_state() {
        try {
            return JSON.parse(localStorage.getItem('viewstage.autoUpdate.state') || 'null');
        } catch (_) {
            return null;
        }
    }

    /** 把自动更新控制器的状态反映到更新页（下载中 / 已就绪 / 回到可下载）。 */
    function _apply_auto_update_state(state) {
        if (!state || !_upd.status) return;
        if (state.phase === 'downloading') {
            _upd.status.innerHTML = '';
            _upd.banner.style.display = 'none';
            _upd.progress.style.display = '';
            _upd.progressBar.style.width = (state.progress || 0) + '%';
            _upd.progressText.textContent = Math.round(state.progress || 0) + '%';
            _upd.btnDownload.style.display = 'none';
            return;
        }
        if (state.phase === 'ready' && state.filePath) {
            _autoReadyPath = state.filePath;
            _downloadFilePath = state.filePath;
            _upd.status.innerHTML = '';
            _upd.progress.style.display = 'none';
            _upd.btnDownload.style.display = '';
            _upd.btnDownload.disabled = false;
            _upd.btnDownload.textContent = _update_text('settings.installNow', '立即安装');
            _upd.banner.className = 'update-banner banner-latest';
            _upd.banner.textContent = _update_text('settings.updateDownloadedHint', '新版本已下载完成，点击「立即安装」重启后生效');
            _upd.banner.style.display = '';
            return;
        }
        // 其它阶段：只回收来自自动更新的「立即安装」，不清掉手动下载的包。
        if (_autoReadyPath && _downloadFilePath === _autoReadyPath) {
            _autoReadyPath = null;
            _downloadFilePath = null;
            _upd.progress.style.display = 'none';
            if (_upd.btnDownload.textContent === _update_text('settings.installNow', '立即安装')) {
                _upd.btnDownload.textContent = _update_text('settings.downloadUpdate', '下载更新');
            }
        }
    }

    function _init_auto_update_listener() {
        const listen = window.__TAURI__?.event?.listen;
        if (!listen) return;
        listen('auto-update-state', (event) => {
            _apply_auto_update_state(event.payload);
        }).catch((e) => console.warn('[settings] auto update state listen failed:', e));
    }
    _init_auto_update_listener();

    // 注：原 _resetUpdateUI / _startDownload 为死代码——真实下载 flow 由
    // addEventListener 绑定（见下方 _upd.btnDownload 监听），onclick 属性路径
    // 与其目标函数均不可达，已移除。

    function settings_set_update_button_progress(percent, label) {
        const bar = document.getElementById('btnUpdateActionProgress');
        const text = document.getElementById('btnUpdateActionText');
        if (bar) bar.style.width = Math.max(0, Math.min(100, Number(percent) || 0)) + '%';
        if (text && label) text.textContent = label;
    }

    function settings_render_update_state_view(state) {
        const latest = document.getElementById('updateStateLatest');
        const avail = document.getElementById('updateStateAvailable');
        if (!latest || !avail) return;
        if (state && state.hasUpdate) {
            latest.style.display = 'none';
            avail.style.display = '';
            const eyebrow = avail.querySelector('.update-status-eyebrow');
            if (eyebrow) eyebrow.textContent = window.i18n?.format_translate('settings.updateAvailable') || '有新版本可用';
            const newV = document.getElementById('updateNewVersion');
            if (newV) newV.textContent = state.latestVersion || '';
            const cur = document.getElementById('updateCurrentVersionHint');
            const prefix = window.i18n?.format_translate('settings.currentVersionPrefix') || '当前版本';
            if (cur) cur.textContent = prefix + (state.currentVersion ? ' ' + state.currentVersion : '');
            const notes = document.getElementById('updateNotesBody');
            const card = document.getElementById('updateNotesCard');
            const toggle = document.getElementById('updateNotesToggle');
            if (notes && card) {
                if (state.notes) {
                    if (typeof renderMarkdownSimple === 'function') {
                        notes.innerHTML = renderMarkdownSimple(state.notes);
                    } else {
                        notes.textContent = state.notes;
                    }
                    card.style.display = '';
                    // 超过 5 行则折叠
                    notes.classList.remove('is-collapsed');
                    if (toggle) { toggle.style.display = 'none'; toggle.dataset.expanded = '0'; }
                    requestAnimationFrame(() => {
                        const lineHeight = parseFloat(getComputedStyle(notes).lineHeight) || 22;
                        const maxH = lineHeight * 5;
                        if (notes.scrollHeight > maxH + 2) {
                            notes.classList.add('is-collapsed');
                            if (toggle) {
                                toggle.style.display = '';
                                toggle.dataset.expanded = '0';
                                toggle.textContent = window.i18n?.format_translate('settings.showMore') || '展开';
                            }
                        }
                    });
                } else {
                    card.style.display = 'none';
                    notes.innerHTML = '';
                    notes.classList.remove('is-collapsed');
                    if (toggle) toggle.style.display = 'none';
                }
            }
            const btn = document.getElementById('btnUpdateAction');
            if (btn) btn.disabled = false;
            if (typeof state.progress === 'number') {
                const pct = Math.max(0, Math.min(100, state.progress));
                settings_set_update_button_progress(pct, (state.progressLabel || (window.i18n?.format_translate('settings.downloadingUpdate') || '下载中')) + ' ' + Math.round(pct) + '%');
            } else {
                settings_set_update_button_progress(0, state.actionLabel || (window.i18n?.format_translate('settings.downloadAndInstall') || '下载并安装'));
            }
        } else {
            latest.style.display = '';
            avail.style.display = 'none';
        }
    }

    async function setupCheckUpdate() {
        if (_updateDownloadInProgress) return;
        if (_updateChecked) {
            _showUpdateResult(_updateResult);
            return;
        }
        const cur = document.getElementById('versionNumber')?.textContent || '';
        settings_render_update_state_view({ hasUpdate: false, currentVersion: cur, latestVersion: '', notes: '' });
        const statusText = document.getElementById('updateStatusText');
        if (statusText) statusText.textContent = window.i18n?.format_translate('settings.checkingForUpdates') || '正在检查更新...';
        await _doCheckUpdate();
    }

    async function _doCheckUpdate() {
        const channel = document.getElementById('updateChannelSelect')?.querySelector('.select-option.selected')?.dataset.value
            || (await window.getSettings?.().then(r => r?.settings?.updateChannel).catch(() => null))
            || 'stable';
        try {
            const { result } = await checkForUpdate(channel);
            _updateChecked = true;
            _updateResult = result;
            _showUpdateResult(result);
        } catch (err) {
            console.warn('Update check failed:', err);
            _updateChecked = true;
            _updateResult = null;
            _latestRelease = null;
            settings_render_update_state_view({
                hasUpdate: true,
                currentVersion: document.getElementById('versionNumber')?.textContent || '',
                latestVersion: '',
                notes: '',
                actionLabel: window.i18n?.format_translate('settings.retry') || '重试',
            });
            const hint = document.getElementById('updateCurrentVersionHint');
            if (hint) hint.textContent = window.i18n?.format_translate('settings.updateCheckFailedDetail') || '检查更新失败，请稍后重试';
            const eyebrow = document.querySelector('#updateStateAvailable .update-status-eyebrow');
            if (eyebrow) eyebrow.textContent = window.i18n?.format_translate('settings.updateCheckFailed') || '检查更新失败';
            const newV = document.getElementById('updateNewVersion');
            if (newV) newV.textContent = '';
        }
    }

    function _showUpdateResult(result) {
        const currentVersion = result?.current_version || document.getElementById('versionNumber')?.textContent || '';
        if (!result) {
            settings_render_update_state_view({ hasUpdate: false, currentVersion, latestVersion: '', notes: '' });
            const statusText = document.getElementById('updateStatusText');
            if (statusText) statusText.textContent = window.i18n?.format_translate('settings.updateCheckFailedDetail') || '检查更新失败，请稍后重试';
            return;
        }

        if (result.has_update) {
            _latestRelease = result.release || null;
            settings_render_update_state_view({
                hasUpdate: true,
                currentVersion,
                latestVersion: result.latest_version ? ('v' + String(result.latest_version).replace(/^v/, '')) : '',
                notes: result.release?.body || '',
                actionLabel: window.i18n?.format_translate('settings.downloadAndInstall') || '下载并安装',
            });
            return;
        }

        _latestRelease = null;
        settings_render_update_state_view({
            hasUpdate: false,
            currentVersion,
            latestVersion: result.latest_version || '',
            notes: '',
        });
        const statusText = document.getElementById('updateStatusText');
        if (statusText) statusText.textContent = window.i18n?.format_translate('settings.upToDate') || '已是最新版本';
    }

    const btnUpdateAction = document.getElementById('btnUpdateAction');
    if (btnUpdateAction) {
        btnUpdateAction.addEventListener('click', async () => {
            try {
                if (_downloadFilePath) {
                    await _startInstall();
                    return;
                }

                if (!_latestRelease) {
                    // 无可用更新时重新检查
                    _updateChecked = false;
                    _updateResult = null;
                    btnUpdateAction.disabled = true;
                    await setupCheckUpdate();
                    btnUpdateAction.disabled = false;
                    return;
                }

                if (!_latestRelease.assets?.length) return;

                const platform = await window.__TAURI__.core.invoke('app_fetch_platform');
                _updateDownloadInProgress = true;
                btnUpdateAction.disabled = true;
                settings_set_update_button_progress(0, (window.i18n?.format_translate('settings.downloadingUpdate') || '下载中') + ' 0%');

                offProgress();
                await onProgress((p) => {
                    if (_downloadCancelled) return;
                    const pct = Math.max(0, Math.min(100, Number(p) || 0));
                    settings_set_update_button_progress(pct, (window.i18n?.format_translate('settings.downloadingUpdate') || '下载中') + ' ' + Math.round(pct) + '%');
                });

                _downloadFilePath = await startDownload(_latestRelease, platform, '');
                offProgress();
                _updateDownloadInProgress = false;
                btnUpdateAction.disabled = false;
                settings_set_update_button_progress(100, window.i18n?.format_translate('settings.installNow') || '立即安装');
            } catch (err) {
                console.error('Update action failed:', err);
                offProgress();
                _updateDownloadInProgress = false;
                btnUpdateAction.disabled = false;
                settings_set_update_button_progress(0, window.i18n?.format_translate('settings.retry') || '重试');
            }
        });
    }

    async function _startInstall() {
        if (!_downloadFilePath) return;
        const btn = document.getElementById('btnUpdateAction');
        try {
            if (btn) {
                btn.disabled = true;
            }
            settings_set_update_button_progress(100, window.i18n?.format_translate('settings.installing') || '正在安装...');
            await installDownload(_downloadFilePath);
        } catch (error) {
            console.error('Install failed:', error);
            if (btn) btn.disabled = false;
            settings_set_update_button_progress(100, window.i18n?.format_translate('settings.installNow') || '立即安装');
        }
    }

    function _apply_auto_update_state(state) {
        if (!state || !_upd.status) return;
        if (state.phase === 'downloading') {
            _upd.status.innerHTML = '';
            _upd.banner.style.display = 'none';
            _upd.progress.style.display = '';
            _upd.progressBar.style.width = (state.progress || 0) + '%';
            _upd.progressText.textContent = Math.round(state.progress || 0) + '%';
            _upd.btnDownload.style.display = 'none';
            return;
        }
        if (state.phase === 'ready' && state.filePath) {
            _autoReadyPath = state.filePath;
            _downloadFilePath = state.filePath;
            _upd.status.innerHTML = '';
            _upd.progress.style.display = 'none';
            _upd.btnDownload.style.display = '';
            _upd.btnDownload.disabled = false;
            _upd.btnDownload.textContent = _update_text('settings.installNow', '立即安装');
            _upd.banner.className = 'update-banner banner-latest';
            _upd.banner.textContent = _update_text('settings.updateDownloadedHint', '新版本已下载完成，点击「立即安装」重启后生效');
            _upd.banner.style.display = '';
            return;
        }
        // 其它阶段：只回收来自自动更新的「立即安装」，不清掉手动下载的包。
        if (_autoReadyPath && _downloadFilePath === _autoReadyPath) {
            _autoReadyPath = null;
            _downloadFilePath = null;
            _upd.progress.style.display = 'none';
            if (_upd.btnDownload.textContent === _update_text('settings.installNow', '立即安装')) {
                _upd.btnDownload.textContent = _update_text('settings.downloadUpdate', '下载更新');
            }
        }
    }

    function _init_auto_update_listener() {
        const listen = window.__TAURI__?.event?.listen;
        if (!listen) return;
        listen('auto-update-state', (event) => {
            _apply_auto_update_state(event.payload);
        }).catch((e) => console.warn('[settings] auto update state listen failed:', e));
    }
    _init_auto_update_listener();

    // 注：原 _resetUpdateUI / _startDownload 为死代码——真实下载 flow 由
    // addEventListener 绑定（见下方 _upd.btnDownload 监听），onclick 属性路径
    // 与其目标函数均不可达，已移除。

    async function setupCheckUpdate() {
        if (_updateDownloadInProgress) return;
        if (_updateChecked) {
            _showUpdateResult(_updateResult);
            return;
        }
        const cur = document.getElementById('versionNumber')?.textContent || '';
        settings_render_update_state_view({ hasUpdate: false, currentVersion: cur, latestVersion: '', notes: '' });
        const statusText = document.getElementById('updateStatusText');
        if (statusText) statusText.textContent = window.i18n?.format_translate('settings.checkingForUpdates') || '正在检查更新...';
        await _doCheckUpdate();
    }

    async function _doCheckUpdate() {
        const channel = document.getElementById('updateChannelSelect')?.querySelector('.select-option.selected')?.dataset.value
            || (await window.getSettings?.().then(r => r?.settings?.updateChannel).catch(() => null))
            || 'stable';
        try {
            const { result } = await checkForUpdate(channel);
            _updateChecked = true;
            _updateResult = result;
            _showUpdateResult(result);
        } catch (err) {
            console.warn('Update check failed:', err);
            _updateChecked = true;
            _updateResult = null;
            _latestRelease = null;
            settings_render_update_state_view({
                hasUpdate: true,
                currentVersion: document.getElementById('versionNumber')?.textContent || '',
                latestVersion: '',
                notes: '',
                actionLabel: window.i18n?.format_translate('settings.retry') || '重试',
            });
            const hint = document.getElementById('updateCurrentVersionHint');
            if (hint) hint.textContent = window.i18n?.format_translate('settings.updateCheckFailedDetail') || '检查更新失败，请稍后重试';
            const eyebrow = document.querySelector('#updateStateAvailable .update-status-eyebrow');
            if (eyebrow) eyebrow.textContent = window.i18n?.format_translate('settings.updateCheckFailed') || '检查更新失败';
            const newV = document.getElementById('updateNewVersion');
            if (newV) newV.textContent = '';
        }
    }

    function _showUpdateResult(result) {
        const currentVersion = result?.current_version || document.getElementById('versionNumber')?.textContent || '';
        if (!result) {
            settings_render_update_state_view({ hasUpdate: false, currentVersion, latestVersion: '', notes: '' });
            const statusText = document.getElementById('updateStatusText');
            if (statusText) statusText.textContent = window.i18n?.format_translate('settings.updateCheckFailedDetail') || '检查更新失败，请稍后重试';
            return;
        }

        if (result.has_update) {
            _latestRelease = result.release || null;
            settings_render_update_state_view({
                hasUpdate: true,
                currentVersion,
                latestVersion: result.latest_version ? ('v' + String(result.latest_version).replace(/^v/, '')) : '',
                notes: result.release?.body || '',
                actionLabel: window.i18n?.format_translate('settings.downloadAndInstall') || '下载并安装',
            });
            return;
        }

        _latestRelease = null;
        settings_render_update_state_view({
            hasUpdate: false,
            currentVersion,
            latestVersion: result.latest_version || '',
            notes: '',
        });
        const statusText = document.getElementById('updateStatusText');
        if (statusText) statusText.textContent = window.i18n?.format_translate('settings.upToDate') || '已是最新版本';
    }

    const linkGithub = document.getElementById('linkGithub');
    if (linkGithub && window.__TAURI__) {
        linkGithub.addEventListener('click', (e) => {
            e.preventDefault();
            window.__TAURI__.opener.openUrl('https://github.com/ospneam/ViewStage');
        });
    }

    const linkLicense = document.getElementById('linkLicense');
    if (linkLicense && window.__TAURI__) {
        linkLicense.addEventListener('click', (e) => {
            e.preventDefault();
            window.__TAURI__.opener.openUrl('https://github.com/ospneam/ViewStage?tab=Apache-2.0-1-ov-file');
        });
    }

    // ==================== 开发者选项 ====================
    let dev_loaded = false;

    function developer_options_activate(navigate) {
        if (dev_loaded) return;
        dev_loaded = true;

        const devBtn = document.getElementById('btnDevOptions');
        const devPage = document.getElementById('pageDevOptions');
        if (!devBtn || !devPage) return;

        devBtn.style.display = '';

        devBtn.addEventListener('click', () => {
            sidebarBtns.forEach(b => b.classList.remove('active'));
            devBtn.classList.add('active');
            settings_show_page('pageDevOptions');
        });

        const script = document.createElement('script');
        script.src = './modules/developer/developer-options.js';
        script.onload = () => {
            if (typeof developer_options_init === 'function') {
                developer_options_init();
            }
            if (navigate) {
                devBtn.click();
            }
        };
        document.body.appendChild(script);
    }

    // 点击关于页图标5次打开
    let dev_click_count = 0;
    const logoIcon = document.querySelector('.logo-icon');
    if (logoIcon) {
        logoIcon.style.cursor = 'pointer';
        logoIcon.addEventListener('click', () => {
            dev_click_count++;
            if (dev_click_count >= 5) {
                dev_click_count = 0;
                developer_options_activate(true);
                settings_save_all_local({ developerMode: true });
            }
        });
    }

    settings_show_page('pageApp');
    document.getElementById('btnApp')?.classList.add('active');
});
