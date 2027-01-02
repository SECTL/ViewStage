import { negotiate_camera_resolution } from './camera-resolution.js';
import { can_reuse_camera_stream, stream_track_info } from './camera-stream.js';
import { create_trapezoid_renderer } from './trapezoid-renderer.js';
import { effective_trapezoid_homography, get_trapezoid_profile } from './trapezoid-config.js';
import { compute_zero_copy_trapezoid, css_matrix3d_string, trapezoid_display_box, TRAPEZOID_COMPOSITOR_PADDING_RGB } from './trapezoid-compositor.js';
import { rectified_output_size, DEFAULT_TRAPEZOID_ASPECT } from './trapezoid-math.js';

export class CameraManager {
    constructor(deps) {
        this.d = deps;
        this._lastVideoStyleCache = {
            drawW: 0, drawH: 0, offsetX: 0, offsetY: 0,
            rotation: -1, isMirrored: null
        };
        this._deferred_camera_setup = false;
        this._trapezoidRenderer = null;
        this._trapezoidMode = null;
        this._trapezoidRaf = 0;
        this._trapezoidVfc = 0;
        this._trapezoidLastMediaTime = -1;
        this._trapezoidVfcFallback = 0;
        this._trapezoidOutputSize = null;
        this._trapezoidPreviewSize = null;
        this._trapezoidActiveKey = null;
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
        // 開攝像頭必清圖片層（互斥收口）：任何路徑（退出對照重開/拍照返回等）
        // 殘留的圖片層都會遮擋視頻畫面——此前只有部分調用方手動刪，退出分屏
        // 重開路徑漏刪導致「退出後變成導入的圖片」
        this.d.deleteImageLayer?.();
        state.currentImage = null;
        state.baseImageObj = null;

        this.hideNoCameraMessage();

        const settings = videoTrack.getSettings();
        this._apply_mirror_from_track(videoTrack);

        this._createVideo();
        this.applyTrapezoid();
        this.d.updatePhotoButtonState();
        this.d.deleteSidebarSelection();
        if (window.__lightAvailable && this.d.dom.btnLight) {
            this.d.dom.btnLight.style.display = '';
            try {
                // 先查询硬件真实状态：设备端已关闭时不再按旧缓存盲目开灯
                const [isOn] = await window.__TAURI__.core.invoke('camera_light_get_state');
                let actualOn = isOn === true;
                if (window.__savedLightState && !actualOn) {
                    const [confirmed] = await window.__TAURI__.core.invoke('camera_light_on');
                    actualOn = confirmed === true;
                }
                window.__lightOn = actualOn;
                window.__savedLightState = actualOn;
                this.d.dom.btnLight.classList.toggle('active', actualOn);
                const img = this.d.dom.btnLight.querySelector('img');
                if (img) img.src = this.d.ThemeManager.theme_fetch_icon_path(actualOn ? 'light' : 'light-off');
            } catch (e) {
                console.error('展台灯状态恢复失败:', e);
                window.__lightOn = false;
                window.__savedLightState = false;
                this.d.dom.btnLight.classList.remove('active');
                const img = this.d.dom.btnLight.querySelector('img');
                if (img) img.src = this.d.ThemeManager.theme_fetch_icon_path('light-off');
            }
        }

        // 展台按 PID 判定需校正机型，首次未标定时提示（非支持设备静默跳过）
        this.d.promptTrapezoidCalibration?.();

        console.log('摄像头已打开:', videoTrack.label || '未知设备', '分辨率:', settings.width, 'x', settings.height,
            auto ? '(自动最高可用)' : '(手动选择)');
    }

    async close() {
        const { state, dom } = this.d;
        this._disableTrapezoidView();
        if (dom.trapezoidView) dom.trapezoidView.style.display = 'none';
        this.d.closeTrapezoidCalibration?.();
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
            // 視圖變更收尾統一刷高亮（此前恢復圖片不刷，側邊欄停留攝像頭態）
            this.d.updateSidebarSelection?.();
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

    _ensureTrapezoidRenderer() {
        const canvas = this.d.dom?.trapezoidCanvas;
        if (!canvas) return null;
        if (!this._trapezoidRenderer) this._trapezoidRenderer = create_trapezoid_renderer(canvas);
        return this._trapezoidRenderer;
    }

    _stopTrapezoidLoop() {
        if (this._trapezoidRaf) {
            if (typeof cancelAnimationFrame === 'function') cancelAnimationFrame(this._trapezoidRaf);
            this._trapezoidRaf = 0;
        }
        if (this._trapezoidVfc) {
            if (typeof cancelVideoFrameCallback === 'function') {
                try { cancelVideoFrameCallback(this._trapezoidVfc); } catch (_) {}
            }
            this._trapezoidVfc = 0;
        }
        this._trapezoidLastMediaTime = -1;
        if (this._trapezoidVfcFallback) {
            clearTimeout(this._trapezoidVfcFallback);
            this._trapezoidVfcFallback = 0;
        }
    }

    /** WebGL 模式帧同步：优先 rVFC，抑制或不支持时降级 RAF + currentTime 去重 */
    _startTrapezoidLoop(forceRaf = false) {
        const { state, dom } = this.d;
        const video = dom?.cameraVideo;
        if (!video || !state.isCameraOpen || dom?.trapezoidCanvas?.style.display !== 'block') return;
        this._stopTrapezoidLoop();
        const isActive = () => this.d.state.isCameraOpen
            && this.d.dom?.trapezoidCanvas?.style.display === 'block'
            && this.d.state.trapezoidWebGL === true;

        if (!forceRaf && typeof video.requestVideoFrameCallback === 'function') {
            let gotFrame = false;
            const onFrame = () => {
                this._trapezoidVfc = 0;
                if (!isActive()) return;
                gotFrame = true;
                this._trapezoidRenderer?.render(video);
                this._trapezoidVfc = video.requestVideoFrameCallback(onFrame);
            };
            this._trapezoidVfc = video.requestVideoFrameCallback(onFrame);
            this._trapezoidVfcFallback = setTimeout(() => {
                this._trapezoidVfcFallback = 0;
                if (!gotFrame && isActive()) this._startTrapezoidLoop(true);
            }, 250);
            if (typeof this._trapezoidVfcFallback?.unref === 'function') this._trapezoidVfcFallback.unref();
            return;
        }
        if (typeof requestAnimationFrame !== 'function') return;
        const tick = () => {
            this._trapezoidRaf = 0;
            if (!isActive()) return;
            const t = video.currentTime;
            if (t !== this._trapezoidLastMediaTime) {
                this._trapezoidLastMediaTime = t;
                this._trapezoidRenderer?.render(video);
            }
            this._trapezoidRaf = requestAnimationFrame(tick);
        };
        this._trapezoidRaf = requestAnimationFrame(tick);
    }

    /** WebGL 预览画布按统一显示框 × dpr 分配，宽高比与 CSS 合成框严格一致 */
    _trapezoid_preview_size(outputSize, displayBox) {
        const dpr = Math.min(Math.max(1, globalThis.devicePixelRatio || 1), 2);
        const baseW = displayBox?.width || outputSize?.width || 1000;
        const baseH = displayBox?.height || outputSize?.height || 700;
        let w = Math.max(1, Math.round(baseW * dpr));
        let h = Math.max(1, Math.round(baseH * dpr));
        if (outputSize) {
            const k = Math.min(1, outputSize.width / w, outputSize.height / h);
            if (k < 1) {
                w = Math.max(1, Math.round(w * k));
                h = Math.max(1, Math.round(h * k));
            }
        }
        return { width: w, height: h };
    }

    /** 统一输出显示框：CSS 合成与 WebGL 预览共用，保证尺寸、位置、比例一致 */
    _trapezoid_display_box(outputSize) {
        return trapezoid_display_box(outputSize, this.d.DRAW_CONFIG);
    }

    /**
     * 两条路径共用的外层容器布局：padding 灰、overflow 裁剪、旋转/镜像、显示框。
     * 把灰边放在容器而非 WebGL canvas，滤镜只作用于视频像素，CSS/WebGL 表现一致。
     */
    _layout_trapezoid_view({ view, video, canvas, box, displayBox, transform, mode, videoTransform = '' }) {
        view.classList.add('trapezoid-active');
        view.style.display = 'block';
        view.style.width = `${displayBox.width}px`;
        view.style.height = `${displayBox.height}px`;
        view.style.left = `${displayBox.left}px`;
        view.style.top = `${displayBox.top}px`;
        view.style.transform = transform;
        view.style.transformOrigin = 'center center';
        view.style.backgroundColor = `rgb(${TRAPEZOID_COMPOSITOR_PADDING_RGB.join(',')})`;
        if (mode === 'compositor') {
            video.style.width = `${box.drawW}px`;
            video.style.height = `${box.drawH}px`;
            video.style.transformOrigin = '0 0';
            video.style.transform = videoTransform;
        } else {
            video.style.width = '100%';
            video.style.height = '100%';
            video.style.transformOrigin = 'center center';
            video.style.transform = '';
        }
        video.style.left = '0px';
        video.style.top = '0px';
        video.style.visibility = mode === 'webgl' ? 'hidden' : '';
        video.style.display = 'block';
        if (canvas) {
            if (mode === 'webgl') {
                canvas.style.width = `${displayBox.width}px`;
                canvas.style.height = `${displayBox.height}px`;
                canvas.style.left = '0px';
                canvas.style.top = '0px';
                canvas.style.transform = '';
                canvas.style.transformOrigin = 'center center';
                canvas.style.display = 'block';
            } else {
                canvas.style.display = 'none';
            }
        }
    }

    _video_transforms() {
        const { state } = this.d;
        const transforms = [];
        if (state.cameraRotation !== 0) transforms.push(`rotate(${state.cameraRotation}deg)`);
        if (state.isMirrored) transforms.push('scaleX(-1)');
        return transforms.join(' ');
    }

    /** 计算视频在画布中的等比绘制框；缓存命中时仍返回当前框 */
    _video_box() {
        const { state, dom, DRAW_CONFIG } = this.d;
        const video = dom?.cameraVideo;
        if (!video) return null;
        const videoW = video.videoWidth;
        const videoH = video.videoHeight;
        if (!videoW || !videoH) return null;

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
            cache.screenH === DRAW_CONFIG.screenH) return cache;
        // 缓存键包含屏幕/画布尺寸：最小化恢复后若只比较绘制尺寸，
        // 尺寸碰巧相同（如 16:9 → 16:9 的另一分辨率）会跳过重排（#15-3）
        this._lastVideoStyleCache = {
            drawW, drawH, offsetX, offsetY, rotation, isMirrored: state.isMirrored,
            screenW: DRAW_CONFIG.screenW, screenH: DRAW_CONFIG.screenH
        };
        return this._lastVideoStyleCache;
    }

    updateVideoStyle() {
        const { dom } = this.d;
        const box = this._video_box();
        if (!box) return;
        if (this._trapezoidMode) {
            // 校正态的显示框由 applyTrapezoid() 按输出 aspect 统一计算
            this.applyTrapezoid();
            return;
        }
        const transform = this._video_transforms();
        const view = dom.trapezoidView;
        if (view) {
            view.style.display = 'block';
            view.style.width = `${box.drawW}px`;
            view.style.height = `${box.drawH}px`;
            view.style.left = `${box.offsetX}px`;
            view.style.top = `${box.offsetY}px`;
            view.style.transform = transform;
            view.style.transformOrigin = 'center center';
        }
        const video = dom.cameraVideo;
        if (video) {
            video.style.width = '100%';
            video.style.height = '100%';
            video.style.left = '0px';
            video.style.top = '0px';
            video.style.transform = '';
            video.style.transformOrigin = 'center center';
        }
        if (dom.trapezoidCanvas) {
            dom.trapezoidCanvas.style.width = `${box.drawW}px`;
            dom.trapezoidCanvas.style.height = `${box.drawH}px`;
            dom.trapezoidCanvas.style.left = `${box.offsetX}px`;
            dom.trapezoidCanvas.style.top = `${box.offsetY}px`;
            dom.trapezoidCanvas.style.transform = transform;
            dom.trapezoidCanvas.style.transformOrigin = 'center center';
        }
        this.applyFilters();
    }

    /** 关闭零拷贝校正，恢复原生视频显示 */
    _disableTrapezoidView() {
        const { dom } = this.d;
        this._stopTrapezoidLoop();
        this._trapezoidMode = null;
        this._trapezoidActiveKey = null;
        this._trapezoidOutputSize = null;
        this._trapezoidPreviewSize = null;
        this._trapezoidRenderer?.setPaddingAlpha(1);
        this._trapezoidRenderer?.releaseTexture();
        const view = dom?.trapezoidView;
        if (view) {
            view.classList.remove('trapezoid-active');
            view.style.backgroundColor = '';
        }
        const video = dom?.cameraVideo;
        if (video) {
            video.style.transform = '';
            video.style.transformOrigin = 'center center';
            video.style.visibility = '';
        }
        if (dom?.trapezoidCanvas) dom.trapezoidCanvas.style.display = 'none';
        this.updateVideoStyle();
    }

    /**
     * 启用/关闭零拷贝梯形校正。
     * 预览只写一次 CSS matrix3d，合成器直接透视映射硬件解码的 video 纹理，
     * 无逐帧 JS 回调、无纹理上传；拍照时才按需用 WebGL 抓一帧高分辨率图像。
     */
    /**
     * 启用/关闭梯形校正。
     * state.trapezoidWebGL=false（默认）：零拷贝 CSS matrix3d 合成，预览无逐帧 JS 与纹理上传；
     * state.trapezoidWebGL=true：WebGL 渲染器 + rVFC/RAF 帧同步，兼容性优先。
     */
    applyTrapezoid() {
        const { state, dom } = this.d;
        const view = dom?.trapezoidView;
        const video = dom?.cameraVideo;
        if (!view || !video) return false;
        const box = this._video_box();
        if (!box) {
            this._disableTrapezoidView();
            return false;
        }
        const track = state.cameraStream?.getVideoTracks?.()?.[0];
        const deviceId = track?.getSettings?.()?.deviceId || state.defaultCameraId;
        const profile = state.isCameraOpen ? get_trapezoid_profile(state.trapezoidProfiles, deviceId) : null;
        const H = state.isCameraOpen ? effective_trapezoid_homography(state.trapezoidProfiles, deviceId) : null;
        if (!H || !profile?.corners) {
            this._disableTrapezoidView();
            return false;
        }
        if (state.trapezoidWebGL === true) {
            return this._applyTrapezoidWebGL({ profile, H, box, video, canvas: dom.trapezoidCanvas, view });
        }
        return this._applyTrapezoidCompositor({ profile, H, box, video, canvas: dom.trapezoidCanvas, view });
    }

    /** 零拷贝合成：只写一次 CSS matrix3d，由合成器直接透视映射硬件解码的 video 纹理 */
    _applyTrapezoidCompositor({ profile, H, box, video, canvas, view }) {
        const { state } = this.d;
        if (!view || !video) return false;
        const srcW = video.videoWidth || state.cameraActualWidth || 1920;
        const srcH = video.videoHeight || state.cameraActualHeight || 1080;
        const size = rectified_output_size(profile.corners, srcW, srcH, profile.aspect);
        const displayBox = this._trapezoid_display_box(size);
        if (!displayBox) {
            this._disableTrapezoidView();
            return false;
        }
        const plan = compute_zero_copy_trapezoid({
            corners: profile.corners,
            aspect: profile.aspect,
            sourceW: srcW,
            sourceH: srcH,
            drawW: box.drawW,
            drawH: box.drawH,
            displaySize: displayBox,
        });
        if (!plan) {
            this._disableTrapezoidView();
            return false;
        }
        const out = plan.outputSize;
        const matrixStr = css_matrix3d_string(plan.matrix3d);
        const transform = this._video_transforms();
        const activeKey = `compositor:${out.width}x${out.height}@${displayBox.width}x${displayBox.height}@${transform}@${matrixStr}`;
        if (this._trapezoidMode === 'compositor' && this._trapezoidActiveKey === activeKey) return true;
        this._stopTrapezoidLoop();
        if (this._trapezoidMode === 'webgl') this._trapezoidRenderer?.releaseTexture();
        this._trapezoidRenderer?.setPaddingAlpha(1);
        this._layout_trapezoid_view({ view, video, canvas, box, displayBox, transform, mode: 'compositor', videoTransform: matrixStr });
        this._trapezoidMode = 'compositor';
        this._trapezoidOutputSize = out;
        this._trapezoidPreviewSize = null;
        this._trapezoidActiveKey = activeKey;
        this.applyFilters();
        return true;
    }

    /** WebGL 模式：与 CSS 共用显示框 + aspect 缩放，超界透明由容器显示 padding 灰 */
    _applyTrapezoidWebGL({ profile, H, box, video, canvas, view }) {
        const { state } = this.d;
        if (!canvas || !view || !video) return false;
        const renderer = this._ensureTrapezoidRenderer();
        if (!renderer?.isAvailable()) return this._applyTrapezoidCompositor({ profile, H, box, video, canvas, view });
        const srcW = video.videoWidth || state.cameraActualWidth || 1920;
        const srcH = video.videoHeight || state.cameraActualHeight || 1080;
        const size = rectified_output_size(profile.corners, srcW, srcH, profile.aspect);
        const displayBox = this._trapezoid_display_box(size);
        if (!displayBox) {
            this._disableTrapezoidView();
            return false;
        }
        const preview = this._trapezoid_preview_size(size, displayBox);
        const transform = this._video_transforms();
        const activeKey = `webgl:${preview.width}x${preview.height}@${displayBox.width}x${displayBox.height}@${transform}@${H.join(',')}`;
        if (this._trapezoidMode === 'webgl' && this._trapezoidActiveKey === activeKey) return true;
        this._stopTrapezoidLoop();
        this._layout_trapezoid_view({ view, video, canvas, box, displayBox, transform, mode: 'webgl' });
        renderer.resize(preview.width, preview.height);
        renderer.setHomography(H, profile.aspect);
        renderer.setPaddingAlpha(0);
        renderer.render(video);
        this._trapezoidMode = 'webgl';
        this._trapezoidOutputSize = size;
        this._trapezoidPreviewSize = preview;
        this._trapezoidActiveKey = activeKey;
        this.applyFilters();
        this._startTrapezoidLoop();
        return true;
    }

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
            this.applyTrapezoid();
            video.style.display = 'block';
        };
        // 运行中摄像头自动降档/换档时同步重排显示尺寸，避免画面比例与实际分辨率脱节
        if (!video._vsResolutionListener) {
            video._vsResolutionListener = () => {
                this.updateVideoStyle();
                this.applyTrapezoid();
            };
            video.addEventListener('resize', video._vsResolutionListener);
        }
    }

    applyFilters() {
        const { state, dom } = this.d;
        const video = dom.cameraVideo;
        const img = dom.imageElement;
        if (!video && !img) return;

        const canvas = dom.trapezoidCanvas;
        if (img && state.currentImageIndex >= 0 && state.currentImageIndex < state.imageList.length) {
            const curData = state.imageList[state.currentImageIndex];
            if (curData?.captureFilter) {
                if (video) video.style.filter = curData.captureFilter;
                if (canvas) canvas.style.filter = this._trapezoidMode === 'webgl' ? curData.captureFilter : '';
                return;
            }
        }

        const b = state.camera_brightness ?? 10;
        const c = state.camera_contrast ?? 1.4;
        const g = state.camera_grayscale ?? 0;
        const filterStr = `brightness(${Math.max(0, 1 + b / 100)}) contrast(${Math.max(0, c)}) grayscale(${Math.max(0, Math.min(1, g))})`;
        if (video) video.style.filter = filterStr;
        if (img) img.style.filter = filterStr;
        // 零拷贝路径由视频元素承载滤镜；WebGL 路径由校正画布承载
        if (canvas) canvas.style.filter = this._trapezoidMode === 'webgl' ? filterStr : '';
    }

    // === 拍照 ===

    async saveImage() {
        const { state } = this.d;
        const dom = this.d.dom;
        const video = dom?.cameraVideo || document.getElementById('cameraVideo');
        if (!video) { console.error('找不到视频元素'); return; }
        // 零拷贝模式拍照按需 WebGL 抓帧；WebGL 模式拍照临时切高分辨率后恢复预览尺寸
        if (!state.isCameraReady) {
            this.d.showErrorDialog(
                window.i18n?.format_translate('camera.notReady') || '摄像头未就绪',
                window.i18n?.format_translate('camera.notReadyDesc') || '摄像头尚未就绪，请稍后再试'
            );
            return;
        }
        const previewTrapezoid = Boolean(this._trapezoidMode);
        let sourceEl = video;
        let captureRenderer = null;
        let restorePreview = null;
        if (previewTrapezoid && this._trapezoidOutputSize) {
            const track = state.cameraStream?.getVideoTracks?.()?.[0];
            const deviceId = track?.getSettings?.()?.deviceId || state.defaultCameraId;
            const captureH = effective_trapezoid_homography(state.trapezoidProfiles, deviceId);
            const captureProfile = get_trapezoid_profile(state.trapezoidProfiles, deviceId);
            const renderer = captureH ? this._ensureTrapezoidRenderer() : null;
            if (renderer?.isAvailable()) {
                renderer.resize(this._trapezoidOutputSize.width, this._trapezoidOutputSize.height);
                renderer.setHomography(captureH, captureProfile?.aspect ?? DEFAULT_TRAPEZOID_ASPECT);
                renderer.render(video);
                renderer.capture();
                sourceEl = dom.trapezoidCanvas;
                captureRenderer = renderer;
                if (this._trapezoidMode === 'webgl' && this._trapezoidPreviewSize) {
                    const p = this._trapezoidPreviewSize;
                    restorePreview = () => { renderer.resize(p.width, p.height); renderer.render(video); };
                }
            }
        }
        const useTrapezoid = sourceEl !== video;
        const videoW = useTrapezoid ? sourceEl.width : video.videoWidth;
        const videoH = useTrapezoid ? sourceEl.height : video.videoHeight;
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
        try {
            tempCtx.drawImage(sourceEl, -videoW / 2, -videoH / 2);
        } finally {
            if (restorePreview) restorePreview();
            else captureRenderer?.releaseTexture();
        }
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
