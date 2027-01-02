import { test, describe } from 'node:test';
import assert from 'node:assert/strict';
import {
    TRAPEZOID_PADDING_RGB,
    homography_to_gl_mat3,
    homography_vertex_values,
    create_trapezoid_renderer,
} from '../../src/modules/camera/trapezoid-renderer.js';
import { apply_homography, rectify_homography } from '../../src/modules/camera/trapezoid-math.js';

function makeGL() {
    const calls = [];
    const shaders = [];
    const uniforms = {};
    const gl = {
        VERTEX_SHADER: 1, FRAGMENT_SHADER: 2, COMPILE_STATUS: 3, LINK_STATUS: 4,
        ARRAY_BUFFER: 5, STATIC_DRAW: 6, FLOAT: 7,
        TEXTURE_2D: 8, TEXTURE_WRAP_S: 9, TEXTURE_WRAP_T: 10, CLAMP_TO_EDGE: 11,
        TEXTURE_MIN_FILTER: 12, TEXTURE_MAG_FILTER: 13, LINEAR: 14,
        UNPACK_FLIP_Y_WEBGL: 15, RGBA: 16, UNSIGNED_BYTE: 17, TEXTURE0: 18,
        TRIANGLE_STRIP: 19,
        createShader: (type) => ({ type, source: '' }),
        shaderSource: (s, src) => { s.source = src; shaders.push(src); },
        compileShader() {},
        getShaderParameter: () => true,
        deleteShader() {},
        createProgram: () => ({}),
        attachShader() {},
        linkProgram() {},
        getProgramParameter: () => true,
        getAttribLocation: () => 0,
        getUniformLocation: (_p, name) => name,
        createBuffer: () => ({}),
        bindBuffer() {},
        bufferData() {},
        createTexture: () => ({ tag: calls.push('createTexture') }),
        bindTexture() {},
        texParameteri() {},
        pixelStorei() {},
        clearColor: (...a) => calls.push(['clearColor', ...a]),
        useProgram() {},
        enableVertexAttribArray() {},
        vertexAttribPointer() {},
        activeTexture() {},
        texImage2D: () => calls.push('texImage2D'),
        texSubImage2D: () => calls.push('texSubImage2D'),
        deleteTexture: () => calls.push('deleteTexture'),
        viewport: (...a) => calls.push(['viewport', ...a]),
        uniform1i() {},
        uniform3f: (name, ...v) => { uniforms[name] = v; },
        uniform1f: (name, v) => { uniforms[name] = v; },
        uniformMatrix3fv() {},
        drawArrays: () => calls.push('drawArrays'),
        getExtension: () => null,
    };
    let attrs = null;
    const canvas = {
        width: 0,
        height: 0,
        getContext: (_type, options) => { attrs = options; return gl; },
    };
    return { gl, calls, shaders, canvas, uniforms, getAttrs: () => attrs };
}

function makeVideo(w = 1920, h = 1080) {
    return { readyState: 2, videoWidth: w, videoHeight: h };
}

describe('梯形校正 WebGL 渲染器', () => {
    test('行主序矩阵转换为列主序 GLSL mat3', () => {
        const H = [1, 2, 3, 4, 5, 6, 7, 8, 9];
        assert.deepEqual([...homography_to_gl_mat3(H)], [1, 4, 7, 2, 5, 8, 3, 6, 9]);
        assert.equal(homography_to_gl_mat3(null), null);
    });

    test('填充色与标定配置真相源一致', () => {
        assert.deepEqual(TRAPEZOID_PADDING_RGB, [51, 51, 51]);
    });

    test('aspect 缩放左乘消除 WebGL 预览水平拉伸', () => {
        const H = rectify_homography([[0.08, 0.1], [0.94, 0.12], [0.9, 0.92], [0.12, 0.88]], 1.435);
        const aspect = 1.435;
        const m = homography_to_gl_mat3(H, aspect);
        // WebGL 列主序 mat3 * vec3(u,v,1) 应等于 H * vec3(aspect*u, v, 1)
        for (const [u, v] of [[0, 0], [1, 0], [1, 1], [0, 1], [0.37, 0.63]]) {
            const x = m[0] * u + m[3] * v + m[6];
            const y = m[1] * u + m[4] * v + m[7];
            const z = m[2] * u + m[5] * v + m[8];
            const expected = apply_homography(H, aspect * u, v);
            const w = H[6] * aspect * u + H[7] * v + H[8];
            assert.ok(Math.abs(x / z - expected.x) < 1e-6);
            assert.ok(Math.abs(y / z - expected.y) < 1e-6);
            assert.ok(Math.abs(z - w) < 1e-6);
        }
    });

    test('缺少 WebGL 上下文时安全返回 null', () => {
        assert.equal(create_trapezoid_renderer(null), null);
        assert.equal(create_trapezoid_renderer({ getContext: () => null }), null);
        assert.equal(create_trapezoid_renderer({}), null);
    });

    test('单应性变换下沉到顶点着色器，片元只做除法与采样', () => {
        const harness = makeGL();
        const renderer = create_trapezoid_renderer(harness.canvas);
        assert.ok(renderer);
        const [vs, fs] = harness.shaders;
        assert.match(vs, /uniform mat3 uH/);
        assert.match(vs, /vS = uH \* vec3\(outXY, 1\.0\)/);
        assert.equal(fs.includes('uH'), false, '片元着色器不再逐像素做 3×3 矩阵乘');
        assert.match(fs, /vS\.xy \/ vS\.z/);
        assert.match(fs, /precision highp float/);
        assert.match(fs, /vec4\(uPadding, uPaddingAlpha\)/);
    });

    test('顶点线性插值与逐像素 apply_homography 数学等价', () => {
        const H = rectify_homography([[0.08, 0.1], [0.94, 0.12], [0.9, 0.92], [0.12, 0.88]]);
        assert.ok(H);
        const a = [0, 0];
        const b = [1.435, 1];
        const va = homography_vertex_values(H, a[0], a[1]);
        const vb = homography_vertex_values(H, b[0], b[1]);
        for (const t of [0, 0.13, 0.37, 0.5, 0.79, 1]) {
            const x = a[0] + (b[0] - a[0]) * t;
            const y = a[1] + (b[1] - a[1]) * t;
            const sv = [0, 1, 2].map(i => va[i] + (vb[i] - va[i]) * t);
            const expected = apply_homography(H, x, y);
            assert.ok(Math.abs(sv[0] / sv[2] - expected.x) < 1e-9);
            assert.ok(Math.abs(sv[1] / sv[2] - expected.y) < 1e-9);
        }
    });

    test('默认关闭 preserveDrawingBuffer，并复用纹理降低每帧上传开销', () => {
        const h = makeGL();
        const renderer = create_trapezoid_renderer(h.canvas);
        assert.equal(h.getAttrs().preserveDrawingBuffer, false);
        assert.equal(h.getAttrs().alpha, true, '透明画布让外层容器统一显示 padding 灰');
        assert.deepEqual(h.calls[0], ['clearColor', 0, 0, 0, 0]);
        assert.equal(h.uniforms.uPaddingAlpha, 1);
        assert.equal(create_trapezoid_renderer({ getContext: () => null }, { preserveDrawingBuffer: true }), null);

        renderer.setHomography([1, 0, 0, 0, 1, 0, 0, 0, 1]);
        renderer.resize(1280, 900);
        h.calls.length = 0;
        const video = makeVideo();
        assert.equal(renderer.render(video), true);
        assert.deepEqual(h.calls, ['createTexture', 'texImage2D', 'drawArrays']);

        h.calls.length = 0;
        renderer.render(video);
        assert.deepEqual(h.calls, ['texSubImage2D', 'drawArrays'], '同分辨率帧只做 texSubImage2D');
        assert.equal(h.calls.includes('texImage2D'), false);

        h.calls.length = 0;
        renderer.render(makeVideo(3840, 2160));
        assert.deepEqual(h.calls, ['texImage2D', 'drawArrays'], '视频换档时重新分配纹理');
    });

    test('resize 尺寸未变化时跳过 gl.viewport，capture 同步重绘一帧', () => {
        const h = makeGL();
        const renderer = create_trapezoid_renderer(h.canvas);
        renderer.setHomography([1, 0, 0, 0, 1, 0, 0, 0, 1]);
        renderer.resize(1280, 900);
        h.calls.length = 0;
        renderer.resize(1280, 900);
        assert.deepEqual(h.calls, [], '重复 resize 完全 no-op');
        renderer.render(makeVideo());
        h.calls.length = 0;
        assert.equal(renderer.capture(), h.canvas);
        assert.deepEqual(h.calls, ['texSubImage2D', 'drawArrays'], 'capture 同步重绘保证抓帧可读');
    });

    test('预览透明超界，拍照 capture 临时烘入不透明灰底后恢复', () => {
        const h = makeGL();
        const renderer = create_trapezoid_renderer(h.canvas);
        renderer.setHomography([1, 0, 0, 0, 1, 0, 0, 0, 1], 1.435);
        renderer.setPaddingAlpha(0);
        assert.equal(h.uniforms.uPaddingAlpha, 0);
        renderer.render(makeVideo());
        renderer.capture();
        assert.equal(h.uniforms.uPaddingAlpha, 0, 'capture 后恢复预览透明设置');
        renderer.setPaddingAlpha(1);
        assert.equal(h.uniforms.uPaddingAlpha, 1);
        renderer.destroy();
    });

    test('关闭校正时释放纹理显存，重新开启时重建纹理', () => {
        const h = makeGL();
        const renderer = create_trapezoid_renderer(h.canvas);
        renderer.setHomography([1, 0, 0, 0, 1, 0, 0, 0, 1]);
        renderer.render(makeVideo());
        h.calls.length = 0;
        renderer.releaseTexture();
        assert.deepEqual(h.calls, ['deleteTexture']);
        renderer.releaseTexture();
        assert.deepEqual(h.calls, ['deleteTexture'], '重复释放 no-op');
        assert.equal(renderer.render(makeVideo()), true);
        assert.equal(h.calls.includes('createTexture'), true);
        renderer.destroy();
    });
});
