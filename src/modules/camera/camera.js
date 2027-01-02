import { negotiate_camera_resolution } from './camera-resolution.js';
import { can_reuse_camera_stream, stream_track_info } from './camera-stream.js';
export class CameraManager {
    constructor(deps) {
        this.d = deps;
        this._lastVideoStyleCache = {
            drawW: 0, drawH: 0, offsetX: 0, offsetY: 0,
            rotation: -1, isMirrored: null
        };
        this._deferred_camera_setup = false;
        // 系统深浅色切换（system 模式）时重刷无摄像头文案：样式由 mode 派生
        try {
            deps.ThemeManager?.theme_on_mode_change?.(() => this.refreshNoCameraMessageStyle());
        } catch (_) { /* 主题模块不可用时保持默认样式 */ }
    }

    // === 摄像头开启/关闭 ===

    /**
     * 解析目标设备并尽可能复用已有流。
     * 返回 { targetDeviceId, stream }；stream 为 null 时调用方需 getUserMedia。
     */
    async _resolve_camera_stream() {
        const { state } = this.d;
        let targetDeviceId = state.defaultCameraId;
        let stream = null;

        // 已打开的同一设备流：直接复用，不重复获取
        if (targetDeviceId && can_reuse_camera_stream(state.cameraStream, targetDeviceId)) {
            return { targetDeviceId, stream: state.cameraStream };
        }

        if (!targetDeviceId) {
            try {
                let devices = await navigator.mediaDevices.enumerateDevices();
                let videoDevices = devices.filter(d => d.kind === 'videoinput');
                if (videoDevices.length > 0 && !videoDevices[0].label) {
                    // 已有存活流可用来换取权限枚举，不额外打开一次摄像头
                    stream = (state.cameraStream && stream_track_info(state.cameraStream).live)
                        ? state.cameraStream
                        : await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
                    devices = await navigator.mediaDevices.enumerateDevices();
                    videoDevices = devices.filter(d => d.kind === 'videoinput');
                }
                for (const d of videoDevices) {
                    // 展台摄像头设备标签匹配：OS 上报的设备名含厂牌名，此处按原文匹配（必要设备名，保留）
                    if (d.label.toLowerCase().includes('seewo')) {
                        targetDeviceId = d.deviceId;
                        break;
                    }
                }
                // 只有一个视频设备时直接锁定它，切前后摄像头不再重复打开同一硬件
                if (!targetDeviceId && videoDevices.length === 1) {
                    targetDeviceId = videoDevices[0].deviceId || stream_track_info(stream).deviceId || null;
                }
            } catch (_) {
                if (stream && stream !== state.cameraStream) stream.getTracks().forEach(t => t.stop());
                stream = null;
            }
        }

        // 临时权限流不是目标设备则丢弃（不误停正在使用的 state.cameraStream）
        if (stream && targetDeviceId) {
            const curId = stream_track_info(stream).deviceId;
            if (curId && curId !== targetDeviceId) {
                if (stream !== state.cameraStream) stream.getTracks().forEach(t => t.stop());
                stream = null;
            }
        }
        return { targetDeviceId, stream };
    }

    _apply_mirror_from_track(videoTrack) {
        if (!videoTrack) return;
        const { state } = this.d;
        const settings = videoTrack.getSettings?.() || {};
        const label = (videoTrack.label || '').toLowerCase();
        state.isMirrored = label.includes('front') || label.includes('user') || label.includes('前置')
            || settings.facingMode === 'user';
    }

    async open() {
        const { state } = this.d;
        if (state.isCameraOpen) return;

        this.d.saveCurrentSourceData();

        // 1-2. 确定目标设备并获取流：同一设备直接复用已有流 / 权限临时流，不重复 getUserMedia
        const { targetDeviceId, stream: acquired } = await this._resolve_camera_stream();
        let stream = acquired;
        if (!stream) {
            // 不带分辨率约束，避免无效组合触发 OverconstrainedError 后直接落到 640×480
            const videoConstraints = targetDeviceId
                ? { deviceId: { exact: targetDeviceId } }
                : { facingMode: state.useFrontCamera ? 'user' : 'environment' };
            try {
                stream = await navigator.mediaDevices.getUserMedia({ video: videoConstraints, audio: false });
            } catch (err) {
                if (targetDeviceId && (err?.name === 'OverconstrainedError' || err?.name === 'NotFoundError')) {
                    // 指定设备失效：退回默认设备，但不放弃后续分辨率协商
                    try {
                        stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
                    } catch (_) { throw err; }
                } else {
                    throw err;
                }
            }
        }

        const videoTrack = stream.getVideoTracks()[0];
        if (!videoTrack) {
            stream.getTracks().forEach(t => t.stop());
            throw new Error('摄像头未返回视频轨道');
        }

        // 3. 分辨率协商：自动模式忽略默认 1280×720，取设备实际支持的最高档；
        //    手动模式优先命中用户选择，失败再降级到最高有效档
        const auto = state.cameraResolutionAuto !== false;
        let negotiated;
        try {
            negotiated = await negotiate_camera_resolution(videoTrack, {
                targetWidth: state.cameraWidth,
                targetHeight: state.cameraHeight,
                auto,
            });
        } catch (err) {
            stream.getTracks().forEach(t => t.stop());
            throw err;
        }
        state.cameraStream = stream;
        state.cameraActualWidth = negotiated.width || null;
        state.cameraActualHeight = negotiated.height || null;

        // 自动协商拿到更高/不同分辨率时写回配置，防止下次启动再用偏低的默认档重复降级
        if (auto && negotiated.width && negotiated.height
            && (negotiated.width !== state.cameraWidth || negotiated.height !== state.cameraHeight)) {
            state.cameraWidth = negotiated.width;
            state.cameraHeight = negotiated.height;
            try {
                await this.d.saveCameraResolution?.(negotiated.width, negotiated.height);
            } catch (err) {
                console.warn('保存摄像头实际分辨率失败:', err);
            }
        }

        if (targetDeviceId && !state.defaultCameraId) {
            state.defaultCameraId = targetDeviceId;
        }
        state.isCameraOpen = true;
        state.cameraAvailable = true;
        this.d.updateSettingsControlsState();
        await this.d.updateSource('cam');

        state.currentImageIndex = -1;

        this.hideNoCameraMessage();

        const videoTrack = state.cameraStream.getVideoTracks()[0];
        const settings = videoTrack.getSettings();
        const label = videoTrack.label.toLowerCase();
        state.isMirrored = label.includes('front') || label.includes('user') || label.includes('前置') || settings.facingMode === 'user';

        this._createVideo();
        this.d.updatePhotoButtonState();
        this.d.deleteSidebarSelection();
        if (window.__lightAvailable && this.d.dom.btnLight) {
            this.d.dom.btnLight.style.display = '';
            if (window.__savedLightState) {
                try {
                    // 等待 HID 写入成功后再更新 UI；失败则回滚状态，
                    // 避免下次开摄像头误恢复一盏实际没开的灯
                    await window.__TAURI__.core.invoke('camera_light_on');
                    window.__lightOn = true;
                    this.d.dom.btnLight.classList.add('active');
                    const img = this.d.dom.btnLight.querySelector('img');
                    if (img) img.src = this.d.ThemeManager.theme_fetch_icon_path('light');
                } catch (e) {
                    console.error('展台灯自动开启失败:', e);
                    window.__lightOn = false;
                    window.__savedLightState = false;
                    this.d.dom.btnLight.classList.remove('active');
                    const img = this.d.dom.btnLight.querySelector('img');
                    if (img) img.src = this.d.ThemeManager.theme_fetch_icon_path('light-off');
                }
            }
        }

        console.log('摄像头已打开:', videoTrack.label || '未知设备', '分辨率:', settings.width, 'x', settings.height);
    }

    async close() {
        const { state, dom } = this.d;
        if (state.cameraStream) {
            state.cameraStream.getTracks().forEach(track => track.stop());
            state.cameraStream = null;
        }
        state.isCameraOpen = false;
        state.isCameraReady = false;
        this.d.updateSettingsControlsState();
        if (dom.cameraVideo) {
            dom.cameraVideo.style.display = 'none';
            dom.cameraVideo.srcObject = null;
        }
        this.d.updatePhotoButtonState();
        this.d.saveCurrentSourceData();

        if (state.currentImage && state.currentImageIndex >= 0) {
            const imgData = state.imageList[state.currentImageIndex];
            if (imgData?.sourceId) await this.d.updateSource(imgData.sourceId);
            this.d.renderImageCentered(state.currentImage);
        } else {
            this.d.deleteImageLayer();
            this.d.deleteDrawCanvas();
            state.strokeHistory = [];
            this.d.historyDeleteAll();
            this.d.resetSourceId();
            // WGPU 常驻画布：deleteDrawCanvas 对 GPU 表面无效，须经全量渲染入口
            // 以空历史隐藏表面（保留设备/管线热态；无表面时零开销 no-op）；
            // 未注入该依赖时跳过
            if (typeof this.d.renderAllStrokes === 'function') await this.d.renderAllStrokes();
        }
        if (dom.btnLight) dom.btnLight.style.display = 'none';
        console.log('摄像头已关闭');
    }

    async toggle() {
        const { state } = this.d;
        if (state.isCameraOpen) {
            await this.close();
        } else {
            await this.open();
        }
    }

    async switchCamera() {
        const { state } = this.d;
        state.useFrontCamera = !state.useFrontCamera;
        if (state.isCameraOpen) {
            const { targetDeviceId } = await this._resolve_camera_stream();
            const curId = stream_track_info(state.cameraStream).deviceId;
            if (targetDeviceId && curId && targetDeviceId === curId) {
                // 同一摄像头：复用现有流，只同步镜像与显示样式，不 stop / 不重新打开
                this._apply_mirror_from_track(stream_track_info(state.cameraStream).track);
                this.updateVideoStyle();
                this.d.updateSettingsControlsState();
            } else {
                await this.close();
                await this.open();
            }
        }
        console.log(state.useFrontCamera ? '已切换到前置摄像头' : '已切换到后置摄像头');
    }

    // === 延迟初始化 ===

    setupDeferred() {
        if (this._deferred_camera_setup) return;
        this._deferred_camera_setup = true;

        const retry = async () => {
            document.removeEventListener('click', retry);
            document.removeEventListener('touchstart', retry);
            this._deferred_camera_setup = false;
            try {
                if (!this.d.state.isCameraOpen) await this.open();
            } catch (error) {
                const err_name = error?.name || '';
                if (err_name === 'NotAllowedError' || err_name === 'PermissionDeniedError') {
                    this.showNoCameraMessage(window.i18n?.format_translate('camera.noPermission') || '无摄像头权限');
                } else if (err_name === 'NotFoundError' || err_name === 'DevicesNotFoundError') {
                    this.showNoCameraMessage(window.i18n?.format_translate('camera.notDetected') || '未检测到摄像头');
                } else {
                    console.warn('[deferred-camera] 摄像头初始化失败:', err_name, error?.message);
                }
            }
        };
        document.addEventListener('click', retry, { once: true });
        document.addEventListener('touchstart', retry, { once: true });
    }

    async initWithoutCamera(message) {
        const { state, dom } = this.d;
        try {
            state.isCameraOpen = false;
            state.isCameraReady = false;
            state.cameraAvailable = false;
            state.cameraStream = null;
            this.d.updateSettingsControlsState();
            if (dom.cameraVideo) {
                dom.cameraVideo.style.display = 'none';
                dom.cameraVideo.srcObject = null;
            }
            const bgColor = this._getThemeBgColor();
            this.d.updateCanvasBgColor(bgColor);
            await this.d.updateSource('cam');
            this.d.updateCanvasTransform();
            this.d.updateMoveBound();
            this.d.updateCanvasPosition();
            this.d.updatePhotoButtonState();
            if (dom.btnLight) dom.btnLight.style.display = 'none';
            this.showNoCameraMessage(message);
            console.log('无摄像头模式初始化完成');
        } catch (error) {
            console.error('无摄像头模式初始化失败:', error);
            this.d.updateCanvasBgColor(this._getThemeBgColor());
            this.showNoCameraMessage(message || '摄像头不可用');
        }
    }

    // === 视频渲染 ===

    _createVideo() {
        const { state, dom } = this.d;
        const video = dom.cameraVideo;
        if (!video) { console.error('找不到 video 元素素'); return; }
        video.srcObject = state.cameraStream;
        video.play();
        video.onloadedmetadata = () => {
            state.isCameraReady = true;
            console.log('摄像头视频就绪:', video.videoWidth, 'x', video.videoHeight);
            this.updateVideoStyle();
            video.style.display = 'block';
        };
    }

    updateVideoStyle() {
        const { state, dom, DRAW_CONFIG } = this.d;
        const video = dom.cameraVideo;
        if (!video) return;
        const videoW = video.videoWidth;
        const videoH = video.videoHeight;
        if (!videoW || !videoH) return;

        const rotation = state.cameraRotation;
        const videoRatio = videoW / videoH;
        const baseW = DRAW_CONFIG.screenW;
        const baseH = DRAW_CONFIG.screenH;
        const baseRatio = baseW / baseH;

        let drawW, drawH;
        if (videoRatio > baseRatio) {
            drawW = baseW;
            drawH = baseW / videoRatio;
        } else {
            drawH = baseH;
            drawW = baseH * videoRatio;
        }
        const offsetX = (DRAW_CONFIG.canvasW - drawW) / 2;
        const offsetY = (DRAW_CONFIG.canvasH - drawH) / 2;

        const cache = this._lastVideoStyleCache;
        if (cache.drawW === drawW && cache.drawH === drawH && cache.offsetX === offsetX &&
            cache.offsetY === offsetY && cache.rotation === rotation && cache.isMirrored === state.isMirrored &&
            cache.screenW === DRAW_CONFIG.screenW &&
            cache.screenH === DRAW_CONFIG.screenH) return;
        // 缓存键包含屏幕/画布尺寸：最小化恢复后若只比较绘制尺寸，
        // 尺寸碰巧相同（如 16:9 → 16:9 的另一分辨率）会跳过重排（#15-3）
        this._lastVideoStyleCache = {
            drawW, drawH, offsetX, offsetY, rotation, isMirrored: state.isMirrored,
            screenW: DRAW_CONFIG.screenW, screenH: DRAW_CONFIG.screenH
        };

        const transforms = [];
        if (rotation !== 0) transforms.push(`rotate(${rotation}deg)`);
        if (state.isMirrored) transforms.push('scaleX(-1)');

        video.style.width = `${drawW}px`;
        video.style.height = `${drawH}px`;
        video.style.left = `${offsetX}px`;
        video.style.top = `${offsetY}px`;
        video.style.transform = transforms.join(' ');
        video.style.transformOrigin = 'center center';
        video.style.display = 'block';
        this.applyFilters();
    }

    applyFilters() {
        const { state, dom } = this.d;
        const video = dom.cameraVideo;
        const img = dom.imageElement;
        if (!video && !img) return;

        if (img && state.currentImageIndex >= 0 && state.currentImageIndex < state.imageList.length) {
            const curData = state.imageList[state.currentImageIndex];
            if (curData?.captureFilter) {
                if (video) video.style.filter = curData.captureFilter;
                return;
            }
        }

        const b = state.camera_brightness ?? 10;
        const c = state.camera_contrast ?? 1.4;
        const g = state.camera_grayscale ?? 0;
        const filterStr = `brightness(${Math.max(0, 1 + b / 100)}) contrast(${Math.max(0, c)}) grayscale(${Math.max(0, Math.min(1, g))})`;
        if (video) video.style.filter = filterStr;
        if (img) img.style.filter = filterStr;
    }

    // === 拍照 ===

    async saveImage() {
        const { state } = this.d;
        const video = document.getElementById('cameraVideo');
        if (!video) { console.error('找不到视频元素'); return; }
        if (!state.isCameraReady) {
            this.d.showErrorDialog(
                window.i18n?.format_translate('camera.notReady') || '摄像头未就绪',
                window.i18n?.format_translate('camera.notReadyDesc') || '摄像头尚未就绪，请稍后再试'
            );
            return;
        }
        const videoW = video.videoWidth;
        const videoH = video.videoHeight;
        if (!videoW || !videoH) {
            this.d.showErrorDialog(
                window.i18n?.format_translate('camera.notReady') || '摄像头未就绪',
                window.i18n?.format_translate('camera.notReadyDesc') || '摄像头尚未就绪，请稍后再试'
            );
            return;
        }

        this.d.saveCurrentSourceData();

        const tempCanvas = document.createElement('canvas');
        const tempCtx = tempCanvas.getContext('2d');
        const rotation = state.cameraRotation || 0;
        if (rotation % 180 === 0) {
            tempCanvas.width = videoW;
            tempCanvas.height = videoH;
        } else {
            tempCanvas.width = videoH;
            tempCanvas.height = videoW;
        }
        tempCtx.save();
        tempCtx.translate(tempCanvas.width / 2, tempCanvas.height / 2);
        if (rotation !== 0) tempCtx.rotate(rotation * Math.PI / 180);
        if (state.isMirrored) tempCtx.scale(-1, 1);
        tempCtx.drawImage(video, -videoW / 2, -videoH / 2);
        tempCtx.restore();

        const b = state.camera_brightness ?? 10;
        const c = state.camera_contrast ?? 1.4;
        const g = state.camera_grayscale ?? 0;
        const captureFilter = `brightness(${Math.max(0, 1 + b / 100)}) contrast(${Math.max(0, c)}) grayscale(${Math.max(0, Math.min(1, g))})`;
        const rawDataUrl = tempCanvas.toDataURL('image/png');

        if (window.__TAURI__) {
            try {
                const { invoke } = window.__TAURI__.core;
                const bakeCanvas = document.createElement('canvas');
                bakeCanvas.width = tempCanvas.width;
                bakeCanvas.height = tempCanvas.height;
                const bakeCtx = bakeCanvas.getContext('2d');
                bakeCtx.filter = captureFilter;
                bakeCtx.drawImage(tempCanvas, 0, 0);
                const bakeBlob = await new Promise((resolve, reject) => {
                    bakeCanvas.toBlob(b2 => { if (b2) resolve(b2); else reject(new Error('Failed to create blob')); }, 'image/png');
                });
                const bakeDataUrl = await camera_format_blob_to_data_url(bakeBlob);
                const result = await invoke('image_save_file', { imageData: bakeDataUrl, prefix: 'photo' });
                console.log('图片已保存:', result.path);
            } catch (error) {
                console.error('保存图片失败:', error);
            }
        }

        const img = new Image();
        img.src = rawDataUrl;
        img.onload = () => {
            const photoName = window.i18n?.format_translate('camera.photoName', { n: state.imageList.length + 1 }) || `拍摄${state.imageList.length + 1}`;
            this.d.saveImageToList(img, photoName, captureFilter);
            this.d.showSidebarIfHidden();
            console.log('已捕获摄像头画面并保存到图片列表');
        };
        img.onerror = () => console.error('加载拍摄的图片失败');
    }

    updateFrameRate(idealFps) {
        const { state } = this.d;
        if (!state.cameraStream) return;
        const track = state.cameraStream.getVideoTracks()[0];
        if (!track) return;
        const constraints = idealFps !== null
            ? { frameRate: { ideal: idealFps } }
            : { frameRate: { ideal: 30 } };
        track.applyConstraints(constraints).catch(e => console.warn('摄像头帧率约束设置失败:', e));
    }

    // === UI ===

    showNoCameraMessage(message) {
        const { dom } = this.d;
        if (!dom.canvasWrapper) return;

        let msgElement = document.getElementById('noCameraMessage');
        if (!msgElement) {
            msgElement = document.createElement('div');
            msgElement.id = 'noCameraMessage';
            dom.canvasWrapper.appendChild(msgElement);
        }

        this._renderNoCameraMessage(msgElement, message);
    }

    /** 无摄像头提示样式随 mode 变化时重刷（仅当提示可见）。 */
    refreshNoCameraMessageStyle() {
        const msgElement = document.getElementById('noCameraMessage');
        if (!msgElement || msgElement.style.display === 'none') return;
        this._renderNoCameraMessage(msgElement, msgElement.dataset.message || '');
    }

    _renderNoCameraMessage(msgElement, message) {
        const { DRAW_CONFIG, ThemeManager } = this.d;

        let style = { textColor: '#ffffff', secondaryTextColor: 'rgba(255,255,255,0.8)', tertiaryTextColor: 'rgba(255,255,255,0.5)', textShadow: '0 1px 3px rgba(0,0,0,0.5)' };
        try {
            const themeStyle = ThemeManager.theme_fetch_no_camera_style();
            if (themeStyle) style = themeStyle;
        } catch (_) {}

        msgElement.style.cssText = `position:absolute;top:0;left:0;width:${DRAW_CONFIG.canvasW}px;height:${DRAW_CONFIG.canvasH}px;display:flex;flex-direction:column;align-items:center;justify-content:center;z-index:1;pointer-events:none;`;
        msgElement.dataset.message = message || '';
        msgElement.innerHTML = `
            <div style="font-size:4vw;color:${style.textColor};margin-bottom:3vh;text-shadow:${style.textShadow}">( $ _ $ )</div>
            <div style="font-size:1.8vw;color:${style.secondaryTextColor};margin-bottom:1.5vh;text-shadow:${style.textShadow}">${window.i18n?.format_translate('camera.deviceNotFound') || '找不到展台设备'}</div>
            <div style="font-size:1.2vw;color:${style.tertiaryTextColor};text-shadow:${style.textShadow}">${message}</div>
        `;
    }

    hideNoCameraMessage() {
        const msgElement = document.getElementById('noCameraMessage');
        if (msgElement) msgElement.style.display = 'none';
    }

    updatePhotoButtonState() {
        const { state, dom, ThemeManager } = this.d;
        const btnPhoto = dom.btnPhoto;
        if (!state.cameraAvailable) {
            if (btnPhoto) btnPhoto.style.display = 'none';
            return;
        }
        if (btnPhoto) btnPhoto.style.display = '';
        if (!btnPhoto) return;

        const showText = ThemeManager.theme_fetch_toolbar_text();
        let newState, html, title;
        const photoText = window.i18n?.format_translate('toolbar.photo') || '拍照';
        const switchToCameraText = window.i18n?.format_translate('camera.switchToCamera') || '切换到摄像头';

        if (state.isCameraOpen) {
            newState = 'camera';
            html = `${ThemeManager.theme_fetch_icon('camera', { alt: photoText })}${showText ? photoText : ''}`;
            title = window.i18n?.format_translate('camera.captureFrame') || '捕获摄像头画面';
        } else if (state.currentImageIndex >= 0 && state.imageList.length > 0) {
            newState = 'switch';
            html = `${ThemeManager.theme_fetch_icon('camera-fill', { alt: switchToCameraText })}${showText ? switchToCameraText : ''}`;
            title = window.i18n?.format_translate('camera.switchToCamera') || '返回摄像头';
        } else {
            newState = 'save';
            html = `${ThemeManager.theme_fetch_icon('camera', { alt: photoText })}${showText ? photoText : ''}`;
            title = window.i18n?.format_translate('camera.saveScreenshot') || '保存画布截图';
        }

        if (this._lastPhotoButtonState === newState) return;
        this._lastPhotoButtonState = newState;
        btnPhoto.innerHTML = html;
        btnPhoto.title = title;
    }

    // === 工具 ===

    _getThemeBgColor() {
        try {
            const c = this.d.ThemeManager.theme_fetch_canvas_bg_color();
            if (c && typeof c === 'string' && c.match(/^#[0-9a-fA-F]{6}$/)) return c;
        } catch (_) {}
        return '#2a2a2a';
    }
}

export function camera_format_blob_to_data_url(blob) {
    return new Promise((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = () => resolve(reader.result);
        reader.onerror = reject;
        reader.readAsDataURL(blob);
    });
}
