/**
 * WebGL 实时梯形校正渲染器（性能对齐原生 <video> 显示）
 *
 * 优化要点：
 * 1. 单应性矩阵在顶点着色器只对 4 个顶点计算一次，片元着色器仅做一次除法 + 采样；
 *    gl_Position.w 恒为 1，varying 线性插值在数学上等价于逐像素矩阵乘。
 * 2. texSubImage2D 复用已分配纹理，只在视频分辨率变化时重新 texImage2D。
 * 3. preserveDrawingBuffer 默认关闭，避免每帧多一次全屏缓冲拷贝；capture() 同步重绘一帧。
 * 4. 关闭校正时 releaseTexture() 释放视频纹理显存，与未开启时内存占用一致。
 *
 * 超界区域输出透明，由外层 .trapezoid-view 统一承载 padding 灰 (51,51,51)，
 * 保证 CSS 合成与 WebGL 两条路径的灰边不被 CSS filter 改写；拍照 capture() 时
 * 临时切到不透明灰底，输出与预览一致的完整画面。
 */

import { PADDING_RGB } from './trapezoid-params.js';

/** caliconfig.ini [padding]：padding_R/G/B = 51/51/51 */
export const TRAPEZOID_PADDING_RGB = PADDING_RGB;

const VERTEX_SHADER = `
attribute vec2 aPos;
uniform mat3 uH;
varying vec3 vS;
void main() {
    vec2 outXY = vec2(aPos.x, 1.0 - aPos.y);
    vS = uH * vec3(outXY, 1.0);
    gl_Position = vec4(aPos * 2.0 - 1.0, 0.0, 1.0);
}
`;

const FRAGMENT_SHADER = `
#ifdef GL_FRAGMENT_PRECISION_HIGH
precision highp float;
#else
precision mediump float;
#endif
uniform sampler2D uVideo;
uniform vec3 uPadding;
uniform float uPaddingAlpha;
varying vec3 vS;
void main() {
    if (vS.z <= 0.0001) {
        gl_FragColor = vec4(uPadding, uPaddingAlpha);
        return;
    }
    vec2 srcXY = vS.xy / vS.z;
    if (srcXY.x < 0.0 || srcXY.x > 1.0 || srcXY.y < 0.0 || srcXY.y > 1.0) {
        gl_FragColor = vec4(uPadding, uPaddingAlpha);
        return;
    }
    gl_FragColor = texture2D(uVideo, vec2(srcXY.x, 1.0 - srcXY.y));
}
`;

/**
 * 行主序 3×3 矩阵 → WebGL mat3 所需的列主序 Float32Array。
 * H 的输出坐标域为 [0,aspect]×[0,1]，顶点着色器输入归一化 [0,1]²；
 * 左乘 diag(aspect,1,1) 使两者严格等价，消除 WebGL 预览的水平拉伸。
 */
export function homography_to_gl_mat3(H, aspect = 1) {
    if (!H || H.length !== 9) return null;
    const a = Number.isFinite(aspect) && aspect > 0 ? aspect : 1;
    return new Float32Array([
        H[0] * a, H[3] * a, H[6] * a,
        H[1],     H[4],     H[7],
        H[2],     H[5],     H[8],
    ]);
}

/** 供单测验证顶点着色器线性插值与逐像素 apply_homography 等价 */
export function homography_vertex_values(H, x, y) {
    if (!H || H.length !== 9) return null;
    return [
        H[0] * x + H[1] * y + H[2],
        H[3] * x + H[4] * y + H[5],
        H[6] * x + H[7] * y + H[8],
    ];
}

function _compile(gl, type, source) {
    const shader = gl.createShader(type);
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
        const log = gl.getShaderInfoLog(shader);
        gl.deleteShader(shader);
        throw new Error('trapezoid shader compile failed: ' + log);
    }
    return shader;
}

/**
 * 创建绑定在 canvas 上的校正渲染器；WebGL 不可用时返回 null。
 * options.preserveDrawingBuffer 默认 false；仅拍照等场景需要同步抓帧时用 capture()。
 */
export function create_trapezoid_renderer(canvas, options = {}) {
    if (!canvas || typeof canvas.getContext !== 'function') return null;
    let gl = null;
    const attrs = {
        alpha: true,
        antialias: false,
        depth: false,
        stencil: false,
        preserveDrawingBuffer: Boolean(options.preserveDrawingBuffer),
        powerPreference: 'low-power',
    };
    try {
        gl = canvas.getContext('webgl', attrs) || canvas.getContext('experimental-webgl', attrs);
    } catch (_) {
        return null;
    }
    if (!gl) return null;

    let program, buffer, aPos, uH, uVideo, uPadding, uPaddingAlpha;
    try {
        const vs = _compile(gl, gl.VERTEX_SHADER, VERTEX_SHADER);
        const fs = _compile(gl, gl.FRAGMENT_SHADER, FRAGMENT_SHADER);
        program = gl.createProgram();
        gl.attachShader(program, vs);
        gl.attachShader(program, fs);
        gl.linkProgram(program);
        gl.deleteShader(vs);
        gl.deleteShader(fs);
        if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
            throw new Error('trapezoid shader link failed: ' + gl.getProgramInfoLog(program));
        }
    } catch (_) {
        return null;
    }

    aPos = gl.getAttribLocation(program, 'aPos');
    uH = gl.getUniformLocation(program, 'uH');
    uVideo = gl.getUniformLocation(program, 'uVideo');
    uPadding = gl.getUniformLocation(program, 'uPadding');
    uPaddingAlpha = gl.getUniformLocation(program, 'uPaddingAlpha');
    buffer = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([0, 0, 1, 0, 0, 1, 1, 1]), gl.STATIC_DRAW);

    let texture = null;
    let texW = 0;
    let texH = 0;
    let viewW = 0;
    let viewH = 0;
    let currentH = null;
    let lastVideo = null;
    let paddingAlpha = 1;
    let destroyed = false;

    gl.useProgram(program);
    gl.uniform1i(uVideo, 0);
    gl.uniform3f(uPadding, TRAPEZOID_PADDING_RGB[0] / 255, TRAPEZOID_PADDING_RGB[1] / 255, TRAPEZOID_PADDING_RGB[2] / 255);
    gl.uniform1f(uPaddingAlpha, 1);
    gl.clearColor(0, 0, 0, 0);
    gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
    gl.enableVertexAttribArray(aPos);
    gl.vertexAttribPointer(aPos, 2, gl.FLOAT, false, 0, 0);

    const _init_texture = () => {
        texture = gl.createTexture();
        gl.bindTexture(gl.TEXTURE_2D, texture);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
        gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, true);
        texW = 0;
        texH = 0;
    };

    const releaseTexture = () => {
        if (destroyed || !texture) return;
        try { gl.deleteTexture(texture); } catch (_) {}
        texture = null;
        texW = 0;
        texH = 0;
    };

    const resize = (width, height) => {
        const w = Math.max(1, Math.round(width));
        const h = Math.max(1, Math.round(height));
        if (canvas.width !== w) canvas.width = w;
        if (canvas.height !== h) canvas.height = h;
        if (viewW !== w || viewH !== h) {
            viewW = w;
            viewH = h;
            gl.viewport(0, 0, w, h);
        }
    };

    return {
        isAvailable: () => !destroyed,
        setHomography(H, aspect = 1) {
            currentH = homography_to_gl_mat3(H, aspect);
        },
        /** 预览时置 0 让外层容器统一显示 padding 灰；拍照抓帧时置 1 烘进图像 */
        setPaddingAlpha(alpha) {
            paddingAlpha = Number.isFinite(alpha) ? Math.max(0, Math.min(1, alpha)) : 1;
            if (!destroyed) gl.uniform1f(uPaddingAlpha, paddingAlpha);
        },
        resize,
        releaseTexture,
        render(video) {
            if (destroyed || !currentH || !video || video.readyState < 2 || !video.videoWidth || !video.videoHeight) return false;
            lastVideo = video;
            resize(canvas.width || video.videoWidth, canvas.height || video.videoHeight);
            gl.useProgram(program);
            gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
            gl.enableVertexAttribArray(aPos);
            gl.vertexAttribPointer(aPos, 2, gl.FLOAT, false, 0, 0);
            if (!texture) _init_texture();
            gl.activeTexture(gl.TEXTURE0);
            gl.bindTexture(gl.TEXTURE_2D, texture);
            const vw = video.videoWidth;
            const vh = video.videoHeight;
            try {
                if (texW !== vw || texH !== vh) {
                    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, vw, vh, 0, gl.RGBA, gl.UNSIGNED_BYTE, video);
                    texW = vw;
                    texH = vh;
                } else {
                    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, gl.RGBA, gl.UNSIGNED_BYTE, video);
                }
            } catch (_) {
                texW = 0;
                texH = 0;
                return false;
            }
            gl.uniformMatrix3fv(uH, false, currentH);
            gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
            return true;
        },
        capture() {
            if (destroyed) return null;
            // preserveDrawingBuffer=false：同一 JS 任务内重绘，保证 drawImage/toDataURL 可读
            const prev = paddingAlpha;
            paddingAlpha = 1;
            if (!destroyed) gl.uniform1f(uPaddingAlpha, 1);
            try {
                if (lastVideo) this.render(lastVideo);
            } finally {
                paddingAlpha = prev;
                if (!destroyed) gl.uniform1f(uPaddingAlpha, prev);
            }
            return canvas;
        },
        destroy() {
            if (destroyed) return;
            destroyed = true;
            releaseTexture();
            try {
                gl.deleteBuffer(buffer);
                gl.deleteProgram(program);
                const lose = gl.getExtension('WEBGL_lose_context');
                lose?.loseContext?.();
            } catch (_) {}
        },
    };
}
