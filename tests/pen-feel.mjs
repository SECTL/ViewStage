/**
 * pen-feel.mjs
 *
 * 守卫：「真实笔感」的宽度模型与隔离边界（从 ViewPDF 1:1 移植，适配 ViewStage 路径）。
 *
 * 背景：旧「钢笔效果」只有笔头有强制收缩（下限 0.2×），中段被平滑和每段限幅
 * 吃掉，笔尾不收。真实笔感是**另一套完全隔离**的模型（压力 0.6–1.4 + 速度曲线
 * + 首尾包络），只在 settings.penRealFeelEnabled 开启时接管，旧链路一行不改。
 *
 * 本文件执行真实模块的纯函数，并检查隔离边界与 Canvas2D / WGPU 双后端一致性：
 *   1. 压力因子 0.6–1.4、p=0.5 中性、单调；
 *   2. 速度因子 1 → 下限、单调；
 *   3. 起笔包络端点与单调；
 *   4. segment_width 组合结果与状态推进；
 *   5. 收笔包络只削尾巴、不动前段、不改长度；
 *   6. 接线：batch-draw 优先走新模型、index.html 先加载模块、压力被传入命令；
 *   7. 开关关闭时旧分支仍在（零回归）；
 *   8. Canvas2D tessellator 与 WGPU 几何都原样消费 storedWidths。
 *
 * 用法：node tests/pen-feel.mjs
 */
import fs from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';

const ROOT = process.cwd();
const PF = await import(pathToFileURL(path.join(ROOT, 'src/modules/canvas/pen-feel.js')).href
    + '?v=' + Date.now());

let pass = 0, fail = 0;
function ok(label, cond, extra = '') {
    if (cond) { pass++; console.log('PASS  ' + label); }
    else { fail++; console.log('FAIL  ' + label + (extra ? '  ' + extra : '')); }
}
const eq = (label, got, want) => ok(
    label + '  got=' + JSON.stringify(got) + ' want=' + JSON.stringify(want),
    Object.is(got, want));
const near = (a, b, eps = 1e-9) => Math.abs(a - b) <= eps;
function eqNear(label, got, want, eps = 1e-9) {
    ok(label + '  got=' + got + ' want≈' + want, near(got, want, eps));
}

/* ══════════ 1. 压力因子 ══════════ */
console.log('=== 1. 压力因子 ===');
{
    const C = PF.PEN_FEEL;
    eqNear('最轻 = 下限', PF.pressure_factor(0), C.PRESSURE_MIN);
    eqNear('最重 = 上限', PF.pressure_factor(1), C.PRESSURE_MAX);
    eqNear('p=0.5 中性 = 1', PF.pressure_factor(0.5), 1);
    ok('单调递增', PF.pressure_factor(0.2) < PF.pressure_factor(0.4)
        && PF.pressure_factor(0.6) < PF.pressure_factor(0.8));
    eqNear('越界按端点夹取（负）', PF.pressure_factor(-1), C.PRESSURE_MIN);
    eqNear('越界按端点夹取（超 1）', PF.pressure_factor(5), C.PRESSURE_MAX);
}

/* ══════════ 2. 速度因子 ══════════ */
console.log('\n=== 2. 速度因子 ===');
{
    const C = PF.PEN_FEEL;
    eqNear('静止 = 1', PF.speed_factor(0, 5), 1);
    eqNear('极快 = 下限', PF.speed_factor(999, 5), C.SPEED_MIN_RATIO);
    const a = PF.speed_factor(1, 5);
    const b = PF.speed_factor(2, 5);
    const c = PF.speed_factor(3, 5);
    ok('随速度单调不增', a >= b && b >= c, `${a},${b},${c}`);
    ok('速度区间随 baseWidth 缩放（粗笔更难变细）',
        PF.speed_factor(2, 10) > PF.speed_factor(2, 5));
}

/* ══════════ 3. 起笔包络 ══════════ */
console.log('\n=== 3. 起笔包络 ===');
{
    const C = PF.PEN_FEEL;
    ok('首段最细且高于 0', PF.entry_factor(0) > 0 && PF.entry_factor(0) < PF.entry_factor(1));
    ok('段内单调递增', PF.entry_factor(0) < PF.entry_factor(1)
        && PF.entry_factor(1) < PF.entry_factor(2)
        && PF.entry_factor(2) < PF.entry_factor(3));
    eqNear('包络末段 = 1', PF.entry_factor(C.ENTRY_SEGMENTS - 1), 1);
    eqNear('包络之外 = 1', PF.entry_factor(C.ENTRY_SEGMENTS + 10), 1);
}

/* ══════════ 3b. 宽度缓动曲线形状 ══════════ */
console.log('\n=== 3b. 宽度缓动曲线形状 ===');
{
    const E = PF.width_ease;
    ok('width_ease 已导出', typeof E === 'function');
    eqNear('端点 f(0) = 0', E(0), 0);
    eqNear('端点 f(1) = 1', E(1), 1);
    eqNear('中点 f(0.5) = 0.5', E(0.5), 0.5);
    const inc = (a, b) => E(b) - E(a);
    ok('两端变化快、中间变化慢（两端增量 > 中间增量）',
        inc(0, 0.1) > inc(0.45, 0.55) && inc(0.9, 1) > inc(0.45, 0.55),
        `ends=${inc(0, 0.1).toFixed(4)},${inc(0.9, 1).toFixed(4)} mid=${inc(0.45, 0.55).toFixed(4)}`);
    ok('中心对称 f(1-t)=1-f(t)', Math.abs(E(0.25) - (1 - E(0.75))) < 1e-12);
    ok('全段单调递增', E(0) < E(0.25) && E(0.25) < E(0.5)
        && E(0.5) < E(0.75) && E(0.75) < E(1));
}

/* ══════════ 4. 单段宽度与状态 ══════════ */
console.log('\n=== 4. 单段宽度 ===');
{
    const s1 = PF.create_state();
    const w = PF.segment_width(s1, { base: 10, pressure: 0.5, dist: 0, dt: 8 });
    eqNear('首段 = base × 起笔包络', w, 10 * PF.entry_factor(0));
    eq('状态推进一段', s1.segments, 1);

    const s2 = PF.create_state();
    PF.segment_width(s2, { base: 10, pressure: 0.5, dist: 1, dt: 16 });
    const v0 = s2.speed;
    PF.segment_width(s2, { base: 10, pressure: 0.5, dist: 40, dt: 16 });
    ok('速度状态随快速段上升（EMA）', s2.speed > v0, `${s2.speed} > ${v0}`);

    const s3 = PF.create_state();
    const light = PF.segment_width(s3, { base: 10, pressure: 0.2, dist: 1, dt: 16 });
    const s4 = PF.create_state();
    const heavy = PF.segment_width(s4, { base: 10, pressure: 0.9, dist: 1, dt: 16 });
    ok('重写更粗', heavy > light, `${heavy} > ${light}`);
    ok('宽度永不为 0', PF.segment_width(PF.create_state(),
        { base: 0.1, pressure: 0, dist: 0, dt: 1 }) >= 0.5);
}

/* ══════════ 5. 收笔包络 ══════════ */
console.log('\n=== 5. 收笔包络 ===');
{
    const C = PF.PEN_FEEL;
    const widths = new Array(10).fill(10);
    const ret = PF.apply_exit(widths);
    eq('原地返回同一个数组', ret === widths, true);
    eq('长度不变', widths.length, 10);
    eqNear('前段完全不动', widths[10 - C.EXIT_SEGMENTS - 1], 10);
    eqNear('最后一段 = 10 × 收笔下限', widths[9], 10 * C.EXIT_MIN);
    ok('尾部单调递减', widths[9] < widths[8] && widths[8] < widths[7]);
    ok('短笔画不越界', PF.apply_exit([5]).length === 1);

    // 尾部有明显停顿：不做强制收尾，宽度原样保留
    const paused = new Array(10).fill(10);
    PF.apply_exit(paused, { paused: true });
    eq('尾部停顿不强收', paused.join(','), new Array(10).fill(10).join(','));
}

/* ══════════ 6. 接线与隔离边界 ══════════ */
console.log('\n=== 6. 接线与隔离 ===');
{
    const read = (p) => fs.readFileSync(path.join(ROOT, p), 'utf8');
    const strip = (s) => s.replace(/\/\*[\s\S]*?\*\//g, '').replace(/(^|[^:])\/\/.*$/gm, '$1');

    const bd = strip(read('src/modules/canvas/batch-draw.js'));
    ok('batch-draw 接入新模型', /window\.PenFeel\.segment_width\(/.test(bd));
    ok('batch-draw 收笔应用包络', /window\.PenFeel\.apply_exit\(/.test(bd));
    ok('真实笔感优先于钢笔效果',
        bd.indexOf("this._realFeelState && cmd.type === 'draw'") >= 0 &&
        bd.indexOf("this._realFeelState && cmd.type === 'draw'")
            < bd.indexOf("this._penEffectMode === 'full'"));
    ok('旧分支仍在（开关关闭时零回归）', /_penEffectMode === 'full'/.test(bd));
    ok('橡皮不参与收笔包络', /_realFeelAllDraw = false/.test(bd));

    const html = read('src/index.html');
    ok('index.html 在 main.js（静态导入 batch-draw）之前加载 pen-feel',
        html.indexOf('pen-feel.js') >= 0 && html.indexOf('pen-feel.js') < html.indexOf("import('./main.js')"));

    const main = strip(read('src/main.js'));
    ok('主窗口把压感传给命令',
        /batch_draw_create_command\([\s\S]{0,260}state\.currentPressure/.test(main));
    ok('尾部停顿判定来自最后一次移动时刻',
        /TAIL_PAUSE_MS/.test(bd) && /_last_point_time/.test(bd));
    ok('真实笔感开启时不叠 limited 尾部重算',
        /penMode === 'limited' && !batchDrawManager\._realFeelState/.test(main));
    ok('主窗口在接管 storedWidths 之前应用收笔包络',
        main.indexOf('batch_draw_apply_real_feel_tail') >= 0 &&
        main.indexOf('batch_draw_apply_real_feel_tail') < main.indexOf('state.currentStroke.storedWidths ='));

    const blackboard = strip(read('src/modules/blackboard/drawing-engine.js'));
    ok('黑板在接管 storedWidths 之前应用收笔包络',
        blackboard.indexOf('batch_draw_apply_real_feel_tail') >= 0 &&
        blackboard.indexOf('batch_draw_apply_real_feel_tail') < blackboard.indexOf('this.current_stroke.storedWidths ='));
    ok('真实笔感不因极低配置被关闭', /penRealFeelEnabled === true && window\.__extremeLowSpecMode/.test(bd) === false);

    const init = strip(read('src/init.js'));
    ok('启动时回放真实笔感设置',
        /DRAW_CONFIG\.penRealFeelEnabled\s*=\s*settings\.penRealFeelEnabled/.test(init));
    const panel = read('src/settings.html');
    ok('设置页有独立开关', panel.includes('id="penRealFeelToggle"'));
    ok('真实笔感标注实验性',
        /<span class="setting-label">\s*<span data-i18n="settings\.penRealFeel">[^<]*<\/span>\s*<span class="experimental-badge" data-i18n="settings\.experimentalBadge">[^<]*<\/span>\s*<\/span>/.test(panel));
    ok('Rust 默认值含 penRealFeelEnabled=false',
        /"penRealFeelEnabled":\s*false/.test(read('src-tauri/src/lib.rs')));

    const localeDir = path.join(ROOT, 'src/locales');
    const missing = fs.readdirSync(localeDir).filter((f) => f.endsWith('.json')).filter((f) => {
        const j = JSON.parse(fs.readFileSync(path.join(localeDir, f), 'utf8'));
        return !(j.settings?.penRealFeel && j.settings?.penRealFeelHint && j.settings?.experimentalBadge);
    });
    eq('9 个语言包都有真实笔感文案', missing.join(','), '');
}

/* ══════════ 7. Canvas2D / WGPU 双后端一致性 ══════════ */
console.log('\n=== 7. 双后端 storedWidths 消费 ===');
{
    const read = (p) => fs.readFileSync(path.join(ROOT, p), 'utf8');
    const strip = (s) => s.replace(/\/\*[\s\S]*?\*\//g, '').replace(/(^|[^:])\/\/.*$/gm, '$1');

    const wgpu = strip(read('src/modules/canvas/wgpu/wgpu-stroke-geometry.js'));
    const tess = strip(read('src/modules/canvas/pen_tessellator.js'));
    ok('WGPU 后端原样消费 storedWidths（无 taper / 无重算）',
        /stored && stored\.length === pts\.length/.test(wgpu) &&
        /_widthW\[i\] = stored\[i\]/.test(wgpu));
    ok('Canvas2D 后端原样消费 storedWidths（无 taper / 无重算）',
        /storedWidths && storedWidths\.length === raw\.length - 1/.test(tess) &&
        /line_widths\.push\(storedWidths\[i\]\)/.test(tess));
    ok('Canvas2D 存宽时不叠加起笔渐变', /if \(!storedWidths\) \{/.test(tess));
    ok('WGPU 预览 sink 从逐段宽度构造 storedWidths',
        /storedWidths: items\.map\(\(c\) => c\.lineWidth\)/.test(read('src/modules/canvas/wgpu/wgpu-annotation-layer.js')));
}

console.log('');
console.log('==== ' + pass + ' passed, ' + fail + ' failed ====');
if (fail) process.exitCode = 1;
