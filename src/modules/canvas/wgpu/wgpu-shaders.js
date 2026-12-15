/**
 * WebGPU 批注渲染核心 — WGSL 着色器源码
 *
 * 三角带在顶点着色器展开：几何层只提供中心线采样点（position / normal /
 * lineWidth / side / packed color），顶点着色器按 uniform 的 dpr 与 render
 * scale 把 ±halfWidth 偏移成屏幕空间物理像素，等价于 Canvas2D 的
 * lineWidth × setTransform(scale*dpr, ...)。
 *
 * 混合语义（对应 Canvas2D）：
 *  - draw 管线：预乘 alpha 输出 + blend (one, one-minus-src-alpha) ≡ source-over
 *  - erase 管线：blend (zero, one-minus-src-alpha) ≡ destination-out
 *               （JS 侧 blend 状态，本文件只提供 alpha 输出）
 *  - composite 管线：离屏纹理直接拷贝到交换链（替换式，无混合）
 */

/** uniform：物理分辨率 + dpr/scale + 偏移（32 字节，16 字节对齐友好） */
const WGSL_UNIFORM_BLOCK = /* wgsl */ `
struct Uniforms {
    resolution : vec2<f32>,   // 物理像素（canvas.width / height）
    dpr_scale  : vec2<f32>,   // x = devicePixelRatio, y = render scale
    offset     : vec2<f32>,   // 画布坐标系偏移（state.canvasX / canvasY）
    _pad       : vec2<f32>,
};
@group(0) @binding(0) var<uniform> uni : Uniforms;
`;

/** 顶点 / 片元交界的结构（WGSL 模块需各自自含，故 draw / erase 片元都重复声明） */
const WGSL_STROKE_IO_STRUCT = /* wgsl */ `
struct StrokeVertexOut {
    @builtin(position) position : vec4<f32>,
    @location(0) ribbon : f32,          // ±1：距中心线的半宽偏移侧，片元做 AA
    @location(1) color  : vec4<f32>,    // 解包后的颜色（0..1）
};
`;

/**
 * 笔画顶点着色器。
 * attribute：@location(0) position 中心线点（画布坐标）
 *            @location(1) normal 单位法线（CPU 端计算，退化时回退 (1,0)）
 *            @location(2) line_width 线宽（画布坐标单位）
 *            @location(3) side -1 / +1（中心线两侧）
 *            @location(4) color packed RGBA8（unpack4x8unorm → 0..1）
 */
export const WGSL_STROKE_VERT = /* wgsl */ `
${WGSL_UNIFORM_BLOCK}

${WGSL_STROKE_IO_STRUCT}

@vertex
fn vs_main(
    @location(0) position   : vec2<f32>,
    @location(1) normal     : vec2<f32>,
    @location(2) line_width : f32,
    @location(3) side       : f32,
    @location(4) color      : u32,
) -> StrokeVertexOut {
    // 线宽按 dpr × render scale 展开为物理像素（等价 Canvas2D lineWidth × transform）
    let half = line_width * 0.5 * uni.dpr_scale.y * uni.dpr_scale.x;
    let center = vec2<f32>(
        position.x * uni.dpr_scale.y + uni.offset.x,
        position.y * uni.dpr_scale.y + uni.offset.y,
    ) * uni.dpr_scale.x;
    let world = center + normal * (half * side);

    var out : StrokeVertexOut;
    // WebGPU NDC y 向上；画布 y 向下 → 翻转 y
    out.position = vec4<f32>(
        world.x / uni.resolution.x * 2.0 - 1.0,
        1.0 - world.y / uni.resolution.y * 2.0,
        0.0,
        1.0,
    );
    out.ribbon = side;
    out.color = unpack4x8unorm(color);
    return out;
}
`;

/** draw 片元：预乘 alpha 输出（配合 blend one / one-minus-src-alpha ≡ source-over） */
export const WGSL_STROKE_FRAG = /* wgsl */ `
${WGSL_STROKE_IO_STRUCT}

@fragment
fn fs_main(in : StrokeVertexOut) -> @location(0) vec4<f32> {
    // 边缘软化：|ribbon| 从 0（中心）到 1（边缘），用屏幕空间导数做约 1px 过渡
    let d = abs(in.ribbon);
    let aa = clamp(fwidth(in.ribbon) * 1.5, 0.02, 0.9);
    let alpha = 1.0 - smoothstep(1.0 - aa, 1.0, d);
    // 预乘输出，source-over 由管线 blend 状态完成
    return vec4<f32>(in.color.rgb * alpha, alpha);
}
`;

/** erase 片元：destination-out 等价（JS 侧 blend zero / one-minus-src-alpha） */
export const WGSL_ERASE_FRAG = /* wgsl */ `
${WGSL_STROKE_IO_STRUCT}

// erase 变体：颜色归零，只写 alpha（半宽内的覆盖度），
// 与管线 blend {src:'zero', dst:'one-minus-src-alpha'} 组合实现 destination-out
@fragment
fn fs_main(in : StrokeVertexOut) -> @location(0) vec4<f32> {
    let d = abs(in.ribbon);
    let aa = clamp(fwidth(in.ribbon) * 1.5, 0.02, 0.9);
    let alpha = 1.0 - smoothstep(1.0 - aa, 1.0, d);
    return vec4<f32>(0.0, 0.0, 0.0, alpha);
}
`;

/** 合成（离屏 → 交换链）顶点：全屏三角形，uv 左上原点 */
export const WGSL_COMPOSITE_VERT = /* wgsl */ `
struct CompositeOut {
    @builtin(position) position : vec4<f32>,
    @location(0) uv : vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vi : u32) -> CompositeOut {
    // 单个覆盖屏幕的大三角形：(-1,-1) (3,-1) (-1,3)
    var corners = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    let pos = corners[vi];
    var out : CompositeOut;
    out.position = vec4<f32>(pos, 0.0, 1.0);
    // framebuffer uv 左上原点 → y 翻转
    out.uv = vec2<f32>((pos.x + 1.0) * 0.5, (1.0 - pos.y) * 0.5);
    return out;
}
`;

/**
 * 合成片元：采样离屏纹理（替换式呈现，无混合）。
 *
 * uv 窗口（present 子矩形）：canvas 元素可以只覆盖离屏表面的一个子矩形
 * （实时预览按笔画包络盒定位），此时把 0..1 的屏幕 uv 映射回离屏纹理的
 * 对应子区间。`comp_uv = (offsetX, offsetY, scaleX, scaleY)`，默认 (0,0,1,1)
 * 与整屏呈现逐字节等价。
 */
export const WGSL_COMPOSITE_FRAG = /* wgsl */ `
// 顶点/片元交界结构必须各模块自含声明（与 WGSL_STROKE_IO_STRUCT 同一约定）：
// 片元模块单独编译，引用顶点模块里的声明在真机上就是编译错误
// （fake GPU 不校验着色器，故此缺陷只在真机暴露）。
struct CompositeOut {
    @builtin(position) position : vec4<f32>,
    @location(0) uv : vec2<f32>,
};

@group(0) @binding(0) var comp_tex : texture_2d<f32>;
@group(0) @binding(1) var comp_samp : sampler;
@group(0) @binding(2) var<uniform> comp_uv : vec4<f32>;

@fragment
fn fs_main(in : CompositeOut) -> @location(0) vec4<f32> {
    let uv = comp_uv.xy + in.uv * comp_uv.zw;
    return textureSample(comp_tex, comp_samp, uv);
}
`;

/** 便于遍历 / 断言的源码表 */
export const WGSL_SHADERS = {
    strokeVert: WGSL_STROKE_VERT,
    strokeFrag: WGSL_STROKE_FRAG,
    eraseFrag: WGSL_ERASE_FRAG,
    compositeVert: WGSL_COMPOSITE_VERT,
    compositeFrag: WGSL_COMPOSITE_FRAG,
};