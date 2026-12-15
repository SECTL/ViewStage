/**
 * canvas/wgpu/wgpu-shaders.js — WGSL 着色器源码单元测试
 *
 * 不依赖真实 GPU：断言必需的 binding / entry point / 关键词 / 结构自包含性，
 * 并做括号配对的静态语法检查（完整 WGSL 解析需可运行环境，超出本阶段范围）。
 */
import { test, describe } from 'node:test';
import assert from 'node:assert/strict';
import {
    WGSL_COMPOSITE_FRAG,
    WGSL_COMPOSITE_VERT,
    WGSL_ERASE_FRAG,
    WGSL_SHADERS,
    WGSL_STROKE_FRAG,
    WGSL_STROKE_VERT,
} from '../../../src/modules/canvas/wgpu/wgpu-shaders.js';

/** 所有源码统一收集 */
const ALL = () => Object.entries(WGSL_SHADERS);

describe('导出结构', () => {
    test('WGSL_SHADERS 含 5 个非空源码项', () => {
        assert.deepEqual(Object.keys(WGSL_SHADERS).sort(), [
            'compositeFrag', 'compositeVert', 'eraseFrag', 'strokeFrag', 'strokeVert',
        ]);
        for (const [name, src] of ALL()) {
            assert.equal(typeof src, 'string', `${name} 应为字符串`);
            assert.ok(src.length > 50, `${name} 不应为空`);
            assert.ok(!src.includes('undefined'), `${name} 不应包含未解析占位`);
        }
    });

    test('各命名导出与 WGSL_SHADERS 表项一致', () => {
        assert.equal(WGSL_SHADERS.strokeVert, WGSL_STROKE_VERT);
        assert.equal(WGSL_SHADERS.strokeFrag, WGSL_STROKE_FRAG);
        assert.equal(WGSL_SHADERS.eraseFrag, WGSL_ERASE_FRAG);
        assert.equal(WGSL_SHADERS.compositeVert, WGSL_COMPOSITE_VERT);
        assert.equal(WGSL_SHADERS.compositeFrag, WGSL_COMPOSITE_FRAG);
    });
});

describe('笔画顶点 / 片元着色器', () => {
    test('顶点着色器：@vertex 入口 + 5 个 attribute location', () => {
        assert.match(WGSL_STROKE_VERT, /@vertex\s+fn\s+vs_main/);
        for (const loc of [0, 1, 2, 3, 4]) {
            assert.ok(WGSL_STROKE_VERT.includes(`@location(${loc})`), `缺少 @location(${loc})`);
        }
        assert.ok(WGSL_STROKE_VERT.includes('position'));
        assert.ok(WGSL_STROKE_VERT.includes('normal'));
        assert.ok(WGSL_STROKE_VERT.includes('line_width'));
        assert.ok(WGSL_STROKE_VERT.includes('side'));
        assert.ok(WGSL_STROKE_VERT.includes('color'));
    });

    test('顶点着色器：uniform 绑定（group 0 binding 0）与字段', () => {
        assert.match(WGSL_STROKE_VERT, /@group\(0\)\s*@binding\(0\)\s*var<uniform>/);
        for (const field of ['resolution', 'dpr_scale', 'offset']) {
            assert.ok(WGSL_STROKE_VERT.includes(field), `Uniforms 缺少 ${field}`);
        }
    });

    test('顶点着色器：按 line_width × 0.5 × dpr × scale 在屏幕空间展开三角带', () => {
        assert.match(WGSL_STROKE_VERT, /line_width\s*\*\s*0\.5/);
        assert.ok(WGSL_STROKE_VERT.includes('dpr_scale.y'), '需乘 render scale');
        assert.ok(WGSL_STROKE_VERT.includes('dpr_scale.x'), '需乘 dpr');
        assert.match(WGSL_STROKE_VERT, /normal\s*\*\s*\(half\s*\*\s*side\)/, '沿法线 ±half 展开');
    });

    test('draw 片元：@fragment 入口 + antialias（fwidth / smoothstep）', () => {
        assert.match(WGSL_STROKE_FRAG, /@fragment\s+fn\s+fs_main/);
        assert.ok(WGSL_STROKE_FRAG.includes('fwidth'), '需屏幕空间导数做 AA');
        assert.ok(WGSL_STROKE_FRAG.includes('smoothstep'));
        assert.ok(WGSL_STROKE_FRAG.includes('@location(0)'), '片元须输出 location 0');
    });

    test('erase 片元：destination-out 等价（零颜色 + alpha 输出）', () => {
        assert.match(WGSL_ERASE_FRAG, /@fragment\s+fn\s+fs_main/);
        assert.ok(WGSL_ERASE_FRAG.toLowerCase().includes('erase'), '须标识 erase 变体');
        assert.ok(WGSL_ERASE_FRAG.includes('destination-out'), '须说明混合语义');
        assert.match(WGSL_ERASE_FRAG, /vec4<f32>\(0\.0,\s*0\.0,\s*0\.0,\s*alpha\)/, '颜色归零只写 alpha');
    });

    test('erase 与 draw 片元不同源，但共用同一顶点模块', () => {
        assert.notEqual(WGSL_ERASE_FRAG, WGSL_STROKE_FRAG);
        // 两片元都引用同一顶点输出结构（各模块自含声明）
        assert.ok(WGSL_STROKE_VERT.includes('struct StrokeVertexOut'));
        assert.ok(WGSL_STROKE_FRAG.includes('struct StrokeVertexOut'));
        assert.ok(WGSL_ERASE_FRAG.includes('struct StrokeVertexOut'));
    });

    test('draw / erase 片元 AA 公式一致（同一软化参数）', () => {
        const aa = /clamp\(fwidth\([^)]*\)\s*\*\s*1\.5,\s*0\.02,\s*0\.9\)/;
        assert.match(WGSL_STROKE_FRAG, aa);
        assert.match(WGSL_ERASE_FRAG, aa);
    });
});

describe('合成（离屏 → 交换链）着色器', () => {
    test('合成顶点：全屏三角形 + uv', () => {
        assert.match(WGSL_COMPOSITE_VERT, /@vertex\s+fn\s+vs_main/);
        assert.ok(WGSL_COMPOSITE_VERT.includes('@builtin(vertex_index)'));
        assert.ok(WGSL_COMPOSITE_VERT.includes('array<vec2<f32>, 3>'), '3 顶点覆盖屏幕');
        assert.ok(WGSL_COMPOSITE_VERT.includes('uv'));
    });

    test('合成片元自含 CompositeOut 声明（模块独立编译，不得引用顶点模块的声明）', () => {
        assert.ok(WGSL_COMPOSITE_FRAG.includes('struct CompositeOut'),
            '片元模块必须自带结构声明（真机编译要求；fake GPU 不校验）');
        assert.ok(!/struct\s+CompositeOut[\s\S]*struct\s+CompositeOut/.test(WGSL_COMPOSITE_FRAG), '不得重复声明');
    });

    test('合成片元：texture 绑定 0 / sampler 绑定 1 / uv 窗口 uniform 绑定 2 + textureSample', () => {
        assert.match(WGSL_COMPOSITE_FRAG, /@group\(0\)\s*@binding\(0\)\s*var\s+comp_tex\s*:\s*texture_2d<f32>/);
        assert.match(WGSL_COMPOSITE_FRAG, /@group\(0\)\s*@binding\(1\)\s*var\s+comp_samp\s*:\s*sampler/);
        assert.match(WGSL_COMPOSITE_FRAG, /@group\(0\)\s*@binding\(2\)\s*var<uniform>\s+comp_uv\s*:\s*vec4<f32>/);
        assert.match(WGSL_COMPOSITE_FRAG, /@fragment\s+fn\s+fs_main/);
        assert.ok(WGSL_COMPOSITE_FRAG.includes('comp_uv.xy + in.uv * comp_uv.zw'), 'uv 窗口映射（呈现子矩形）');
        assert.ok(WGSL_COMPOSITE_FRAG.includes('textureSample(comp_tex, comp_samp, uv)'));
    });

    test('合成片元为替换式呈现（无混合状态关键词残留）', () => {
        assert.ok(!WGSL_COMPOSITE_FRAG.includes('blend'));
        assert.ok(!WGSL_COMPOSITE_FRAG.includes('smoothstep'), '合成不参与 AA');
    });
});

describe('静态检查', () => {
    test('所有源码无 TODO / FIXME / XXX', () => {
        for (const [name, src] of ALL()) {
            assert.ok(!/\bTODO\b/.test(src), `${name} 含 TODO`);
            assert.ok(!/\bFIXME\b/.test(src), `${name} 含 FIXME`);
            assert.ok(!/\bXXX\b/.test(src), `${name} 含 XXX`);
        }
    });

    test('括号 / 花括号配对平衡（粗略语法健全性）', () => {
        for (const [name, src] of ALL()) {
            for (const [open, close] of [['{', '}'], ['(', ')'], ['[', ']']]) {
                const opens = src.split(open).length - 1;
                const closes = src.split(close).length - 1;
                assert.equal(opens, closes, `${name} 的 ${open}${close} 不平衡（${opens} vs ${closes}）`);
            }
        }
    });

    test('行尾无 CR / 无全角空格污染', () => {
        for (const [name, src] of ALL()) {
            assert.ok(!src.includes('\r'), `${name} 含 CR`);
            assert.ok(!src.includes('\u3000'), `${name} 含全角空格`);
        }
    });

    test('每个 entry point 唯一（每模块一个 vs_main / fs_main）', () => {
        for (const [name, src] of ALL()) {
            const verts = src.match(/@vertex/g) || [];
            const frags = src.match(/@fragment/g) || [];
            assert.equal(verts.length + frags.length, 1, `${name} 应有且仅有一个 entry point 属性`);
        }
    });

    test('WGSL 函数定义均带显式返回类型（含多行参数列表）', () => {
        for (const [name, src] of ALL()) {
            const fnCount = (src.match(/\bfn\s+\w+\s*\(/g) || []).length;
            const typedCount = (src.match(/fn\s+\w+\s*\([\s\S]*?\)\s*->/g) || []).length;
            assert.ok(fnCount >= 1, `${name} 应至少定义一个函数`);
            assert.equal(fnCount, typedCount, `${name} 所有函数须有返回类型`);
        }
    });
});