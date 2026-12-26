# ViewStage 主题系统重构规格（REFACTOR_SPEC）

> 状态：规格（只读盘点阶段产物，未改任何源码）
> 参照实现：`E:\ViewPDF`（2026-12 已重构完成）
> 适用仓库：`E:\ViewStage`（Tauri v2 + 原生 ES Module，无 bundler）
> 盘点日期：2026-12-16

---

## 0. 摘要与关键实测数字

### 0.1 结论先行

1. ViewStage 当前是「主题包」模型：2 个内置包（dark / simplify）+ 用户 `.vst` 包，切换主题 = 运行时 `appendChild(<link>)`。每次保存主题设置都会再追加一个 `<link>`（`settings-changed` 回放），与 ViewPDF 重构前的缺陷同类。
2. 两个内置主题包 **97% 相同**：`theme.css` 各 1567/1569 行（34.4 KB），仅 59 行插入 / 57 行删除的差异；`settings.css` 各 529 行，仅 45 行差异。差异几乎全是颜色，少量是布局漂移（侧栏宽度 270 vs 288）。
3. 图标 **零真差异**：4 个主题包各 33 个 SVG（共 132 个文件），按内容去重后只有 33 个；换行符归一后两两完全相同（ViewPDF 的共享目录里也有这 33 个同名同内容文件）。唯一需要保留的是「代码名 → 文件名」的 26 条别名表。
4. 前端 CSS 共出现 **74 个不同的自定义属性名**；其中主题包定义了 **51 个**。主 `styles.css` 引用 36 个，35 个来自主题包，1 个（`--fill`）由 JS 运行时写入。
5. Rust 侧有 **5 个主题命令**、`ThemeInfo` 结构、`zip` 依赖、asset protocol scope。配置里只有单个 `theme: String` 键；`AGENTS.md` 所说的「config version 迁移系统（migrate_config/get_migrations）」**在代码中并不存在**，实际只有 `config_migrate_pinch_zoom_v2`（lib.rs:1372）这种一次性迁移函数。
6. 迁移到新模型后：主题包目录、用户主题导入、5 个 Rust 命令、`zip` 依赖、主题网格 UI、14 个 i18n key（13 个主题 key + 已无引用的 `settings.selectTheme`）都可删除；`theme` 键一次性迁移为 `themeMode` + `themeAccent`。

### 0.2 参照实现（ViewPDF）模型摘要（实测）

| 文件 | 规模 | 要点 |
|---|---|---|
| `E:\ViewPDF\src\themes\theme.js` | 353 行 / 14.8 KB | 三维度 `mode` / `accent` / `toolbar-pos` 写 `<html>` dataset；`ACCENT_PRESETS` 8 色 × {hex,rgb,light}；`ICON_ALIASES` 18 条；模块加载即套默认值 |
| `E:\ViewPDF\src\themes\theme.css` | 2403 行 / 59.0 KB | 唯一样式表；`:root` 放浅色值，`:root[data-mode="dark"]` 只写差异；8 个 `:root[data-accent="…"]` 块；`settings.css` 的职责也在这一个文件里（`.sp-*` 组件） |
| `E:\ViewPDF\src\themes\icons\` | 39 个 SVG | 全库唯一图标目录，路径 `themes/icons/${name}.svg` |
| `E:\ViewPDF\src-tauri\src\lib.rs` | 迁移在 2096-2116 | `theme` → `themeMode`（`contains("dark")` 则 dark，否则 light），迁移后删除旧键；默认值 themeMode=light / themeAccent=blue / themeAccentCustom=#3b82f6（1903-1906） |

ViewPDF 的 `index.html` 在 `<html>` 上静态写 `data-mode="light" data-accent="blue" data-toolbar-pos="right-bottom"`，`theme.css` 静态 `<link>` 在 `styles.css` 之后（index.html:2、10、14）。

---

## 1. 目标模型定义

### 1.1 维度表

| 维度 | ViewPDF | ViewStage 是否采用 | ViewStage 的落地方式 |
|---|---|---|---|
| `data-mode="light\|dark"` | 采用；`system` 由 `matchMedia` 解析成实色 | **采用** | `<html data-mode>`；配置键 `themeMode`（light/dark/system） |
| `data-accent="blue\|…\|custom"` | 采用；custom 由 JS 写 inline 变量 | **采用** | `<html data-accent>`；配置键 `themeAccent` + `themeAccentCustom` |
| `data-toolbar-pos` | 阅读器工具栏位置 | **不采用** | ViewStage 没有阅读器工具栏；主窗口底部工具栏是固定三段式（left/center/right），没有位置可配。若未来做工具栏布局，再加第三个维度，当前不加空维度。 |
| 主题包（theme package） | 已删除 | **删除** | 不再有 `com.viewstage.theme.*` 包、`.vst` 导入、用户主题目录运行时加载 |

替代 `toolbar-pos` 的现有正交设置：`blurEnabled`（毛玻璃，独立布尔键）与 `showToolbarText`（工具栏文字，独立布尔键）。二者保持独立配置键，不塞进主题维度。

### 1.2 最终配置键（Rust 默认值）

```json
"themeMode": "light",          // light | dark | system
"themeAccent": "blue",         // blue|green|orange|red|violet|cyan|pink|slate|custom
"themeAccentCustom": "#3b82f6",
"showToolbarText": false       // 保持现网外观：两个旧主题包 theme.json 都是 false
```

删除 `"theme": "com.viewstage.theme.simplify"`。

> 注：`system` 只记录用户偏好，`<html data-mode>` 永远写解析后的实色（light/dark）；系统主题变化由 `matchMedia('(prefers-color-scheme: dark)')` 监听重写。

### 1.3 与 ViewPDF 的 1:1 对齐矩阵

| 能力 | ViewPDF | ViewStage 规格 | 说明 |
|---|---|---|---|
| 属性驱动 | ✅ | ✅ 1:1 | `data-mode` / `data-accent` |
| 单一样式表静态引入 | ✅ | ✅ 1:1 | `src/themes/theme.css` |
| 不再 append `<link>` | ✅ | ✅ 1:1 | 删除 `load_theme()` 注入逻辑 |
| 8 个预设强调色 + custom | ✅ | ✅ 1:1 | 同一组 hex/rgb/light |
| 图标共享目录 + 别名表 | ✅（18 条） | ✅（26 条） | 别名更多，见 §4 |
| 画布底色按 mode | ✅ | ✅ 1:1 | `{light:'#ffffff', dark:'#1a1a1a'}` |
| 极光背景常量 | ✅ false | ✅ false | 旧两个包都是 `showAuroraEffect:false` |
| `toolbar-pos` | ✅ | ❌ 省略 | 无对应 UI；不引入空维度 |
| 无摄像头文案样式 | 无此概念 | 由 mode 派生 | `NO_CAMERA_STYLE_BY_MODE` 常量 |
| 设置窗口独立样式表 | 无（设置是主窗口内面板） | **有独立 settings.html** | 见 §2.7 的类名冲突处理 |

---

## 2. CSS 自定义属性清单与映射

### 2.1 现状盘点（全部实测）

| 文件 | 行数 | 定义的自定义属性 | 引用的自定义属性 |
|---|---:|---:|---:|
| `src/themes/com.viewstage.theme.dark/theme.css` | 1567 | 50 | 35 |
| `src/themes/com.viewstage.theme.simplify/theme.css` | 1569 | 50 | 35 |
| `src/themes/com.viewstage.theme.dark/settings.css` | 529 | 45 | 15 |
| `src/themes/com.viewstage.theme.simplify/settings.css` | 529 | 45 | 15 |
| `src/styles.css`（主窗口基础） | 1170 | 41 | 36 |
| `src/settings.css`（设置窗口） | 2667 | 2 | 44 |
| `src/oobe.css` | 930 | 15 | 30 |
| `src/blackboard.css` | 99 | 0 | 4 |

- 主题包变量并集：**51 个**（50 个来自 theme.css + `--icon-filter` 只在 settings.css）。
- 全前端出现过的自定义属性名并集：**74 个**。
- 引用关系：
  - `styles.css` 36 个引用 → 35 个由主题包定义，1 个 `--fill` 由 main.js 运行时 `setProperty`（`@property --fill` 在 styles.css:265）。
  - `settings.css` 44 个引用 → 38 个由主题包定义，2 个本地定义（`--primary`、`--secondary-container`），**4 个没有任何定义**：`--color-body-secondary`（有 fallback）、`--color-danger`（有 fallback）、`--rounded-full`（有 fallback）、`--color-text-primary`（**无 fallback**，settings.css:693）。
  - `oobe.css` 30 个引用 → 16 个由主题包定义，12 个 oobe 本地定义，**2 个未定义**：`--color-surface-hover`、`--color-text-primary`（均无 fallback，oobe.css:315、352）。
  - `blackboard.css` 4 个引用 → 4 个全部由主题包定义。
  - `theme.css`（主题包）自身 35 个引用里有 3 个未定义：`--color-border`（真 bug）、`--dot-color` / `--dot-size`（运行时变量）。

> 结论：新 `theme.css` 必须覆盖主题包的 51 个名字；组件 CSS 里 6 个历史未定义引用 + 主题包自身的 `--color-border` 要顺手修掉（见 §2.6）。

### 2.2 新 `src/themes/theme.css` 的结构

沿用 ViewPDF 的四段式：

```css
/* 1. 设计令牌（浅色基准） */
:root { color-scheme: light; --color-…; … }

/* 2. 强调色（只写 brand-accent 三件套） */
:root[data-accent="blue"] { … } … :root[data-accent="slate"] { … }

/* 3. 组件样式（合并旧 theme.css + settings.css 的全部选择器） */
…

/* 4. 深色令牌（只写差异） */
:root[data-mode="dark"] { color-scheme: dark; … }
```

加载顺序（每个 HTML）：
- `index.html`：`styles.css` → `blackboard.css` → `themes/theme.css`
- `settings.html`：`settings.css` → `themes/theme.css`（保持现状：主题包样式原本就最后注入）
- `oobe.html`：`oobe.css` → `themes/theme.css`

### 2.3 基础 token 映射（51 个，名称全部保留）

下表是旧主题包变量 → 新 `theme.css` 的同名 token。`浅色` 取 simplify 包，`深色` 取 dark 包（实测值）。

| 旧变量（=新变量） | 浅色 | 深色 | 是否随 mode 变化 |
|---|---|---|---|
| `--color-canvas` | `#ffffff` | `#1a1a1a` | ✅ |
| `--color-canvas-gradient-start` | `#ffffff` | `#1a1a1a` | ✅ |
| `--color-canvas-gradient-end` | `#f8f9fa` | `#2a2a2a` | ✅ |
| `--color-primary` | `#111111` | `#ffffff` | ✅ |
| `--color-primary-active` | `#242424` | `#e5e5e5` | ✅ |
| `--color-brand-accent` | `#3b82f6` | `#3b82f6` | ❌ 由 accent 维决定 |
| `--color-surface-soft` | `#f8f9fa` | `#2a2a2a` | ✅ |
| `--color-surface-card` | `#f5f5f5` | `#2a2a2a` | ✅ |
| `--color-surface-strong` | `#e5e7eb` | `#3a3a3a` | ✅ |
| `--color-surface-elevated` | `#ffffff` | `#3a3a3a` | ✅ |
| `--color-hairline` | `#e5e7eb` | `rgba(255,255,255,.1)` | ✅ |
| `--color-hairline-soft` | `#f3f4f6` | `rgba(255,255,255,.05)` | ✅ |
| `--color-ink` | `#111111` | `#ffffff` | ✅ |
| `--color-body` | `#374151` | `#e5e5e5` | ✅ |
| `--color-muted` | `#6b7280` | `rgba(255,255,255,.6)` | ✅ |
| `--color-muted-soft` | `#898989` | `rgba(255,255,255,.5)` | ✅ |
| `--color-on-primary` | `#ffffff` | `#111111` | ✅ |
| `--color-success` | `#10b981` | 同左 | ❌ |
| `--color-warning` | `#f59e0b` | 同左 | ❌ |
| `--color-error` | `#ef4444` | 同左 | ❌ |
| `--color-badge-orange` | `#fb923c` | 同左 | ❌ |
| `--color-badge-pink` | `#ec4899` | 同左 | ❌ |
| `--color-badge-violet` | `#8b5cf6` | 同左 | ❌ |
| `--color-badge-emerald` | `#34d399` | 同左 | ❌ |
| `--rounded-xs…pill`（6 个） | 4/6/8/12/16/9999px | 同左 | ❌ |
| `--spacing-xxs…xxl`（7 个） | 4/8/12/16/24/32/48px | 同左 | ❌ |
| `--font-display` / `--font-body` | Inter 栈 | 同左 | ❌ |
| `--shadow-sm/md/lg` | 0 1px 2px / 0 4px 12px / 0 8px 32px | 同左 | ❌ |
| `--blur-bg` | `rgba(255,255,255,.6)` | `rgba(26,26,26,.7)` | ✅ |
| `--blur-surface` | `rgba(245,245,245,.6)` | `rgba(42,42,42,.7)` | ✅ |
| `--btn-height` / `-sm` / `-lg` | 40 / 32 / 48px | 同左 | ❌ |
| `--scrollbar-track` | `rgba(0,0,0,.05)` | `rgba(255,255,255,.05)` | ✅ |
| `--scrollbar-thumb` | `rgba(0,0,0,.2)` | `rgba(255,255,255,.2)` | ✅ |
| `--scrollbar-thumb-hover` | `rgba(0,0,0,.3)` | `rgba(255,255,255,.3)` | ✅ |
| `--icon-filter` | `none` | `invert(1)` | ✅ |

统计：50 个 `:root` token 中 **21 个随 mode 变化、29 个不变**；`--icon-filter` 是第 51 个（只在 settings.css 定义，深色 invert）。

新增（与 ViewPDF 对齐）：
- `--color-brand-accent-rgb`（accent 三件套之一）
- `--color-brand-accent-light`
- `--color-error-rgb: 239 68 68`

### 2.4 模式差异 token（把旧包里写死的 alpha/阴影收敛）

旧包之间的差异除 21 个 `:root` 变量外，还有约 30 处写死的 rgba/hex。下表给每个新 token 的浅/深取值（浅色取 simplify，深色取 dark）：

| 新 token | 浅色 | 深色 | 替代的旧写法（出现处） |
|---|---|---|---|
| `--tint-accent-bg` | `0.1` | `0.15` | `.btn-action` 底、`.sidebar-btn.active` 底、`.sp-btn-action` 底 |
| `--tint-accent-border` | `0.2` | `0.3` | 同上描边 |
| `--tint-accent-bg-hover` | `0.15` | `0.25` | `.btn-action:hover` |
| `--tint-accent-border-hover` | `0.3` | `0.5` | `.btn-action:hover` |
| `--tint-accent-bg-hover-soft` | `0.2` | `0.25` | `.sp-btn-action:hover` |
| `--tint-accent-border-hover-soft` | `0.4` | `0.5` | `.sp-btn-action:hover` |
| `--tint-accent-soft` | `0.1` | `0.12` | `.settings-slider-val` 底 |
| `--tint-accent-ring` | `0.2` | `0.3` | `.sidebar-image-item.active` 外圈 |
| `--tint-error-bg` | `0.1` | `0.15` | `.btn-reset`、`.btn-clear-cache:hover`、`.sp-btn-action.delete`、`.sp-btn-reset` |
| `--tint-error-border` | `0.2` | `0.3` | 同上 |
| `--tint-error-bg-hover` | `0.15` | `0.25` | `.btn-reset:hover` 等 |
| `--tint-error-border-hover` | `0.3` | `0.5` | 同上 |
| `--tint-error-bg-hover-soft` | `0.2` | `0.25` | `.sp-btn-action.delete:hover` 等 |
| `--tint-error-border-hover-soft` | `0.4` | `0.5` | 同上 |
| `--tint-error-confirm-bg` | `0.15` | `0.2` | `.sp-modal-btn-confirm` |
| `--tint-error-confirm-border` | `0.25` | `0.35` | 同上 |
| `--tint-error-confirm-bg-hover` | `0.25` | `0.3` | `.sp-modal-btn-confirm:hover` |
| `--tint-error-confirm-border-hover` | `0.45` | `0.55` | 同上 |
| `--control-primary-active-bg` | `#000000` | `#d4d4d4` | `.btn-primary:active` |
| `--control-label-on-container` | `#000000` | `var(--color-body)` | `.option-btn.active`、`.sp-setting-reset-btn` |
| `--slider-hover-overlay` | `rgba(0,0,0,.05)` | `rgba(255,255,255,.05)` | range `:focus` 底色 |
| `--overlay-scrim` | `rgba(255,255,255,.9)` | `rgba(26,26,26,.9)` | `.loading-overlay` |
| `--shadow-popover` | `0 8px 32px rgba(0,0,0,.12), 0 2px 8px rgba(0,0,0,.06)` | `0 8px 32px rgba(0,0,0,.4), 0 2px 8px rgba(0,0,0,.2)` | `.settings-panel` |
| `--shadow-card` | `0 1px 4px rgba(0,0,0,.08)` | `0 1px 4px rgba(0,0,0,.15)` | `.settings-btn:hover` |
| `--shadow-slider-thumb` | `0 2px 8px rgba(0,0,0,.12), 0 1px 3px rgba(0,0,0,.08)` | `0 2px 10px rgba(0,0,0,.35), 0 0 0 1px rgba(255,255,255,.06)` | range thumb |
| `--shadow-slider-thumb-hover` | `0 3px 12px rgba(0,0,0,.18), 0 2px 4px rgba(0,0,0,.1)` | `0 3px 14px rgba(0,0,0,.45), 0 0 0 1px rgba(255,255,255,.08)` | range thumb:hover |
| `--shadow-slider-thumb-active` | `0 1px 4px rgba(0,0,0,.1)` | `0 1px 5px rgba(0,0,0,.25)` | range thumb:active |
| `--option-indicator-bg` | `var(--color-surface-elevated)` | `var(--color-primary)` | `.option-group::before` |
| `--option-label-active` | `#111111` | `var(--color-on-primary)` | `.option-btn.active` |
| `--slider-thumb-bg` | `#ffffff` | `var(--color-primary)` | range thumb 底色 |
| `--toggle-active-track` | `var(--color-primary)` | `var(--color-brand-accent)` | `.toggle-switch input:checked + .toggle-slider`（旧包语义确实不同） |
| `--sidebar-width` | `288px` | `288px` | 旧 dark 是 270px、simplify 288px；统一 288（见风险 §10） |

合计 **32 个新 token**。加上基础 51 个与新增的 `--color-brand-accent-rgb` / `--color-brand-accent-light` / `--color-error-rgb`，新 `theme.css` 的 token 总数约 **86**（ViewPDF 约 100，因为它还含阅读器专属 token）。

> 说明：`.toggle-switch` 的选中色在旧两包里一个是 accent、一个是 primary，属于真实的语义分歧。规格选择 `--toggle-active-track` 按 mode 给值，保持两边现状；若要统一成 accent，需要产品确认（见 §10 决策点）。

### 2.5 强调色取值表（accent）

与 ViewPDF 完全一致，8 个预设 + custom：

| key | `--color-brand-accent` | `--color-brand-accent-rgb` | `--color-brand-accent-light` |
|---|---|---|---|
| blue | `#3b82f6` | `59 130 246` | `#6bb3ff` |
| green | `#10b981` | `16 185 129` | `#4ade80` |
| orange | `#f59e0b` | `245 158 11` | `#fbbf24` |
| red | `#ef4444` | `239 68 68` | `#f87171` |
| violet | `#8b5cf6` | `139 92 246` | `#a78bfa` |
| cyan | `#06b6d4` | `6 182 212` | `#22d3ee` |
| pink | `#ec4899` | `236 72 153` | `#f472b6` |
| slate | `#64748b` | `100 116 139` | `#94a3b8` |
| custom | JS inline 写入 | JS inline 写入 | `color-mix(in srgb, <hex> 65%, white)` |

CSS 写法（每个预设一行，与 ViewPDF 相同）：

```css
:root[data-accent="blue"] { --color-brand-accent: #3b82f6; --color-brand-accent-rgb: 59 130 246; --color-brand-accent-light: #6bb3ff; }
```

custom 时 JS 在 `<html>` 上写 inline style，并设 `data-accent="custom"`；切回预设时 `removeProperty` 三个变量。`ACCENT_PRESETS` 与 CSS 的对应关系由测试锁定。

### 2.6 组件 CSS 未定义引用修复清单（零遗漏）

| 文件:行 | 引用 | 处理 |
|---|---|---|
| `src/settings.css:693` | `--color-text-primary`（无 fallback） | 改为 `--color-ink` |
| `src/settings.css:1010` | `--color-body-secondary`（fallback #888） | 改为 `--color-muted` |
| `src/settings.css:1985-1986` | `--color-danger`（fallback #ef4444） | 改为 `--color-error` |
| `src/settings.css:214 / 2168` | `--rounded-full`（fallback 50%） | 改为 `--rounded-pill` |
| `src/oobe.css:315 / 352` | `--color-text-primary`（无 fallback） | 改为 `--color-ink` |
| `src/oobe.css:350` | `--color-surface-hover`（无 fallback、无定义） | 改为 `--color-surface-card` |
| 主题包 `theme.css:1370`（`.settings-reset-btn:hover`） | `--color-border` 无定义 | 合并时改为 `--color-hairline` |

另外，以下 4 个是**运行时变量**，不算遗漏，但要在规格里登记：
- `--fill`（styles.css `@property` + main.js:2513/2522/2530/2534）
- `--dot-size`（main.js:2429/2460 + index.html 内联）
- `--dot-color`（main.js:2586，有 fallback `var(--color-muted)`）
- `--swatch`（settings.html 主题色块内联）

### 2.7 合并时的类名冲突（重要）

设置窗口复用主窗口的类名。实测 `theme.css` 的选择器与 `settings.html` 有 **26 个类名冲突**，其中 `.sidebar` 是结构性冲突：

| 来源 | `.sidebar` 规则 |
|---|---|
| 旧 `theme.css`（主窗口运行期侧栏，main.js:3756 动态加类） | `position:absolute; right:10px; top:10px; width:270/288px; height:calc(100vh - 80px); animation: sidebarExpand …` |
| 旧主题包 `settings.css`（设置窗口） | 只覆盖 `background: var(--color-canvas)` |
| 主 `settings.css:357`（设置窗口） | `width:160px; height:91vh; position:absolute; left:1vh; top:8vh; animation…` |

若单一样式表在 settings.html 里排在 `settings.css` 之后（保持现状级联），主窗口侧栏规则会覆盖设置窗口布局。

**规格决定**：
1. 主窗口专属的布局规则用 `html[data-window="main"]` 作用域包起来（三个页面各加 `data-window="main|settings|oobe"`）。必须作用域化的最小集合：`.sidebar` 的定位/尺寸/动画、`.toolbar`、`.canvas-*`、`.settings-panel`、`.pen-control-panel`。
2. 其余 25 个共享组件选择器逐个做声明级对比：颜色统一走 token；布局属性只保留设置窗口 `settings.css` 的版本（因为 settings.html 的样式表最后加载）。
3. 验收：`settings.html` 在 500×520（oobe）与 600×600（settings）下的布局不得变化（截图基线）。

### 2.8 硬编码颜色收敛清单（数量）

| 文件 | hex 字面量 | rgba() 字面量 |
|---|---:|---:|
| dark/theme.css | 26 | 39 |
| simplify/theme.css | 31 | 35 |
| dark/settings.css | 17 | 32 |
| simplify/settings.css | 21 | 28 |
| styles.css（主） | — | —（`rgb(59,130,246)` ×10、`rgb(239,68,68)` ×7） |
| settings.css（主） | — | —（`rgb(59,130,246)` ×11、`rgb(239,68,68)` ×21） |

规则：
- 所有 `rgba(59, 130, 246, α)` → `rgb(var(--color-brand-accent-rgb) / var(--tint-accent-…))`。
- 所有 `rgba(239, 68, 68, α)` → `rgb(var(--color-error-rgb) / var(--tint-error-…))`。
- `filter: invert(1) !important` → `filter: var(--icon-filter) !important`（dark 包共 7 处：theme.css 4、settings.css 3；simplify 包 0 处。主 settings.css:443 已有 fallback 写法）。

### 2.9 验收口径

- 新旧选择器集合差 = 0（旧两个 theme.css + 两个 settings.css 的选择器并集 ⊆ 新 theme.css）。
- 74 个属性名中，除 §2.6 登记的运行时变量和组件本地变量外，全部有定义。
- `grep -c "rgba(59, 130, 246" src/themes/theme.css` = 0（accent 相关）。
- 深/浅两套截图逐页对比（主窗口、设置、OOBE）。

---

## 3. JS API 面

### 3.1 旧 API 与调用点（实测）

`src/themes/theme.js`（317 行）的公开成员：

| 成员 | 行 | 调用点 |
|---|---:|---|
| `init(themeName)` | 12 | oobe.js:1093 |
| `theme_fetch_saved()` | 26 | theme.js 内部 |
| `theme_update_active(name)` | 43 | init.js:256、main.js:1264、settings.js:503、oobe.js:498、theme.js:309/313 |
| `theme_validate_user(dir)` | 106 | theme.js 内部 |
| `theme_load_user(dir,name)` | 121 | theme.js 内部 |
| `theme_fetch_current()` | 197 | tests/theme.test.js:280/307 |
| `theme_fetch_toolbar_text()` | 205 | main.js:3813/4021、camera.js:469 |
| `theme_fetch_canvas_bg_color()` | 216 | init.js:264、main.js:1265、camera.js:498 |
| `theme_fetch_no_camera_style()` | 227 | main.js:1271、camera.js:441 |
| `theme_fetch_aurora_effect()` | 243 | settings.js:2189 |
| `theme_update_toolbar_text_visibility()` | 254 | theme.js 内部 |
| `theme_fetch_icon_path(name)` | 271 | main.js:2215/2218/2320/2325/2342、camera.js:125/132 |
| `theme_fetch_icon(name, opts)` | 288 | main.js:2257/2261/3789/3815/4023、camera.js:476/480/484 |
| `theme_load_icons()` | 297 | settings.js:2214、theme.js 内部 |
| 属性 `currentTheme` / `currentThemeModule` / `userThemePath` / `isSettingsPage` | 3-6 | theme.js 内部、tests |

合计生产代码调用点：**约 30 处**（main.js 15、camera.js 8、settings.js 3、oobe.js 2、init.js 2）。

### 3.2 新 API 方法表（`src/themes/theme.js`）

| 方法 | 签名 | 说明 |
|---|---|---|
| `theme_resolve_mode(mode)` | `'light'\|'dark'\|'system'` → `'light'\|'dark'` | system 用 matchMedia；无 matchMedia 回落 light |
| `theme_apply_mode(mode)` | → resolved | 写 `document.documentElement.dataset.mode`，维护 matchMedia 监听，emit |
| `theme_on_mode_change(fn)` | — | 模式变化监听（画布底色需要重刷） |
| `theme_fetch_mode()` | → raw mode | light/dark/system |
| `theme_fetch_resolved_mode()` | → light/dark | |
| `theme_normalize_hex(v)` | `'#3b82f6'\|'3b82f6'\|bad` → `'#3b82f6'\|''` | |
| `theme_hex_to_rgb(hex)` | → `'59 130 246'` | |
| `theme_apply_accent(accent, customHex)` | → accent key | 预设写 dataset；custom 写 inline 三变量 |
| `theme_fetch_accent()` | → key | |
| `theme_fetch_accent_hex()` | → hex | |
| `theme_set_show_toolbar_text(show)` | — | 用户级开关 |
| `theme_fetch_toolbar_text()` | → bool | 默认 false（保持现网） |
| `theme_update_toolbar_text_visibility()` | — | 只写有变化的 DOM |
| `theme_fetch_icon_path(name)` | → `themes/icons/x.svg` | 别名表 |
| `theme_fetch_icon(name, opts)` | → `<img …>` | |
| `theme_load_icons()` | — | 只改 src 有变化的 img |
| `theme_fetch_canvas_bg_color()` | → hex | `{light:'#ffffff', dark:'#1a1a1a'}` |
| `theme_fetch_no_camera_style()` | → 4 字段对象 | 由 mode 派生 |
| `theme_fetch_aurora_effect()` | → false | 常量 |
| `theme_fetch_current()` | → resolved mode | 兼容旧调用（旧返回包名） |
| `theme_apply_settings(settings)` | → summary | 统一入口；缺省键沿用上次值 |

模块常量导出：`THEME_MODES`、`ACCENT_PRESETS`、`ICON_ALIASES`（供设置页/OOBE/测试）。

### 3.3 旧 API → 新 API 对照与 shim

| 旧 API | 新 API | shim 策略 |
|---|---|---|
| `init(themeName)` | 删除 | 无需 shim；调用方改为 `theme_apply_settings(await getSettings())` |
| `theme_fetch_saved()` | 删除 | 调用方直接用 `getSettings()` |
| `theme_update_active(name)` | `theme_apply_settings({themeMode, themeAccent, …})` | **保留一个发布周期的 shim**：`com.viewstage.theme.dark`→dark，`…simplify`→light，其它→light；`console.warn` 一次；Phase 9 删除 |
| `theme_validate_user` / `theme_load_user` | 删除 | 不做 shim（用户主题机制整体退役） |
| `theme_fetch_current()` | 返回 resolved mode | shim 保留（tests 使用） |
| `theme_fetch_toolbar_text()` | 同名 | 语义不变，默认值从 true 改为 false |
| `theme_fetch_canvas_bg_color()` | 同名 | 语义不变 |
| `theme_fetch_no_camera_style()` | 同名 | 语义不变，按 mode 派生 |
| `theme_fetch_aurora_effect()` | 同名 | 恒 false |
| `theme_fetch_icon_path/icon` | 同名 | 路径从主题包改为共享目录 |
| `theme_load_icons()` | 同名 | 只写变化的 src |

### 3.4 初始化时序（防闪烁）

1. HTML 静态默认：`<html lang="zh-CN" data-mode="light" data-accent="blue" data-window="…">`（三个页面一致）。
2. `<head>` 最前面放一段**同步内联脚本**（不依赖模块），从 `localStorage['viewstage.theme.last']` 读取上次外观并立即写 dataset + custom accent 三变量：

```html
<script>
(function () {
  try {
    var t = JSON.parse(localStorage.getItem('viewstage.theme.last') || 'null') || {};
    var root = document.documentElement;
    root.dataset.mode = (t.mode === 'dark') ? 'dark' : 'light';
    root.dataset.accent = t.accent || 'blue';
    if (t.accent === 'custom' && /^#[0-9a-fA-F]{6}$/.test(t.custom || '')) {
      root.style.setProperty('--color-brand-accent', t.custom);
      var n = t.custom.slice(1);
      root.style.setProperty('--color-brand-accent-rgb',
        [0,2,4].map(function (i) { return parseInt(n.slice(i, i+2), 16); }).join(' '));
    }
  } catch (_) {}
})();
</script>
```

3. `<link rel="stylesheet" href="themes/theme.css">`（在页面 CSS 之后/之前见 §2.2）。
4. `themes/theme.js` 模块加载：只在缺失时补齐（`if (!root.dataset.mode) theme_apply_mode('light')`、`if (!root.dataset.accent) theme_apply_accent('blue','')`），`theme_set_show_toolbar_text(false)`。**不得无条件重置**，否则会覆盖第 2 步引导脚本写入的深色。 
5. `init.js` / `settings.js` / `oobe.js` 拿到 `getSettings()` 后调用 `theme_apply_settings(settings)`，并把解析结果写回 localStorage（单一入口写，避免多窗口各写一份）。

> system 模式的闪烁无法完全消除（同步脚本拿不到 matchMedia 的最终值也无所谓：可先按缓存写实色，模块加载后再监听）。缓存只保存 **resolved** mode。

### 3.5 `settings-changed` 响应

- 主窗口（main.js:1171 监听）：`if (settings.themeMode !== undefined || settings.themeAccent !== undefined || settings.themeAccentCustom !== undefined || settings.showToolbarText !== undefined) ThemeManager.theme_apply_settings(settings);`
- 设置窗口：保存后本地立即 `theme_apply_settings`（不再依赖回放；当前实现点击「应用」后设置窗口自身外观不刷新）。
- `theme_apply_settings` 必须幂等：dataset 相同不写、inline 变量相同不写、图标 src 相同不写，避免每次保存都触发全文档扫描（ViewPDF 注释中的同类问题）。注意 ViewStage 的 `settings-changed` payload 目前是**变更键的子集**（settings.js:580 `emit('settings-changed', settings)`），而 ViewPDF 是全量；入口必须同时容忍两种（缺省键沿用上次值）。
- 全量 payload 中其它键（摄像头、笔宽等）不得再走进主题分支。

---

## 4. 图标策略

### 4.1 现状实测

- 内置 dark 包：33 个 SVG；simplify 包：33 个。
- 两个包按 SHA-256 对比：33/33 文件字节不同 → **按换行归一（CRLF→LF）后 33/33 完全相同**，即差异只是 line ending，不是真差异。
- 用户主题包（theme-outboard）的 2 个包也各 33 个，内容与内置包归一后 0 差异。
- 4 个包合计 132 个图标文件、**去重后 33 个**。
- ViewPDF 共享目录 39 个：包含 ViewStage 的全部 33 个同名文件（内容归一后一致），多出 6 个是 PDF 专属（`arrow-clockwise`、`file-earmark-word-fill`、`fullscreen`、`fullscreen-exit`、`move-cursor`、`pdf`）。
- `theme.json` 的 icons 映射：每个包 26 条；映射目标 24 个不同文件名；其中 `scan` 在 icons 目录中**不存在**（死映射，当前无引用）。
- 代码实际引用：30 个图标名（`data-icon`、`theme_fetch_icon('…')`、`theme_fetch_icon_path('…')` 三种写法），经别名解析后需要 **28 个不同文件**。
- 目录中静态未被引用的文件 5 个：`arrow-left-short`、`File`、`file-earmark`、`file-earmark-image-fill`、`gear-wide-connected`。其中 `arrow-left-short` 是动态引用（settings.js:2203 `setAttribute('data-icon','arrow-left-short')` 后调用 `theme_load_icons`），必须保留；真正死文件 4 个。

### 4.2 目标布局

```
src/themes/
├── theme.css
├── theme.js
└── icons/            ← 唯一图标目录（33 个 SVG，复制现有内容）
    ├── add.svg
    └── …
```

路径拼接：`themes/icons/${name}.svg`（相对于页面根；ViewStage 所有 HTML 都在 `src/` 根，安全）。

### 4.3 别名表（26 条，来自旧 theme.json，原样保留）

```js
const ICON_ALIASES = {
  menu: 'justify',
  minimize: 'box-arrow-in-down-left',
  move: 'move',
  pen: 'pen',
  eraser: 'eraser',
  undo: 'reply',
  clear: 'file-earmark-break',
  camera: 'camera',
  'camera-fill': 'camera-fill',
  settings: 'gear',
  image: 'file-earmark-medical',
  file: 'File',
  folder: 'folder',
  close: 'arrow-bar-left',
  collapse: 'caret-down-fill',
  addFile: 'file-earmark',
  scan: 'scan',                 // ← 目标文件不存在；保留条目（无引用）或删除，二选一并写测试
  'app-settings': 'gear',
  'doc-scan': 'file-earmark',
  canvas: 'shapes',
  source: 'video',
  'theme-icon': 'color',
  about: 'info',
  github: 'github',
  'file-text': 'file-text',
  update: 'arrow-repeat'
};
```

ViewStage 没有「移动工具光标图标」开关，`move → move-cursor` 重定向**不采用**（ViewPDF 特有；`move-cursor.svg` 也不在 ViewStage 图标集中）。

### 4.4 清理

- 删除 4 个主题包的 `icons/` 目录（132 个文件）。
- 保留 33 个到 `src/themes/icons/`。
- `scan` 死映射：建议删除该条；若保留，测试必须允许「映射目标可以不存在，但不得被引用」。

---

## 5. 配置与迁移

### 5.1 旧键 → 新键

| 旧值 `theme` | 新 `themeMode` | 新 `themeAccent` | 说明 |
|---|---|---|---|
| `com.viewstage.theme.dark` | `dark` | `blue` | 旧包 accent 就是 #3b82f6 |
| `com.viewstage.theme.simplify` | `light` | `blue` | |
| `com.viewstage.theme.custom.dark`（用户） | 读用户包 `canvasBgColor` 亮度 → dark/light | 读用户包 theme.css 的 `--color-brand-accent` → `custom` + hex | 尽力而为，见 §5.4 |
| 其它/不存在 | `light` | `blue` | 与 Rust 默认值一致 |

`themeAccentCustom` 默认 `#3b82f6`。

### 5.2 迁移实现（Rust，建议）

在 `settings_fetch_all` 的 `config_validate_and_merge` 之前、以及 `settings_save_all` 读存量配置之后各调用一次（与 `config_migrate_pinch_zoom_v2` 的位置一致：lib.rs:1519-1523 / 1582-1584）：

```rust
/// 2026-12 主题重构：旧 theme（主题包名）→ themeMode + themeAccent(+Custom)。
/// 必须在读路径与写路径都执行：否则「迁移前保存一次设置」会把旧键带回来。
fn config_migrate_theme(config: &mut serde_json::Value, themes_dir: &std::path::Path) {
    let old = match config.get("theme").and_then(|v| v.as_str()) {
        Some(s) => s.to_string(),
        None => return,
    };
    let Some(obj) = config.as_object_mut() else { return };
    if !obj.contains_key("themeMode") {
        let (mode, accent, custom) = theme_legacy_to_appearance(&old, themes_dir);
        obj.insert("themeMode".into(), serde_json::json!(mode));
        obj.insert("themeAccent".into(), serde_json::json!(accent));
        obj.insert("themeAccentCustom".into(), serde_json::json!(custom));
        log::info!("配置迁移: theme={} → themeMode={}, themeAccent={}", old, mode, accent);
    }
    obj.remove("theme");
}
```

`theme_legacy_to_appearance`：
1. `name` 含 `dark` → dark；含 `simplify` → light。
2. 否则当作目录名：**先做路径校验**（拒绝含 `/`、`\`、`..` 的名字；canonicalize 后必须以 themes_dir 为前缀，参照 `theme_delete` lib.rs:504-513 的写法）。
3. 读 `<dir>/theme.json` 的 `canvasBgColor`：解析 #RRGGBB，相对亮度 `< 0.5` → dark，否则 light。
4. 读 `<dir>/theme.css`：正则 `--color-brand-accent\s*:\s*(#[0-9a-fA-F]{6})`；命中 → accent=`custom`、custom=该 hex；否则 blue。
5. 任何读取失败 → `light` / `blue`。

`config_sanitize_value` 增加：
```rust
"themeMode" => matches!(value.as_str(), Some("light" | "dark" | "system")),
"themeAccent" => matches!(value.as_str(), Some("blue"|"green"|"orange"|"red"|"violet"|"cyan"|"pink"|"slate"|"custom")),
"themeAccentCustom" => value.as_str().is_some_and(|s| s.len() == 7 && s.starts_with('#') && s[1..].chars().all(|c| c.is_ascii_hexdigit())),
```

### 5.3 关于「config 版本迁移系统」的事实更正

`AGENTS.md:24` 声称存在 `migrate_config` / `get_migrations` 的版本化迁移系统。全仓 grep **不存在**这两个符号。现状是：
- `config_fetch_default()`（lib.rs:1305）给默认表；
- `config_validate_and_merge()`（1382）做类型校验并补默认值；
- `config_migrate_pinch_zoom_v2()`（1372）是一次性迁移函数，靠 `pinchZoomV2Migrated` 标志位。
本规格沿用第三种模式（一次性函数 + 旧键是否存在作为标志），**不引入**版本号系统。若要做版本号，属于独立任务。

### 5.4 旧用户自定义主题（theme-outboard）的处理建议

**建议：退役主题包机制，做一次性尽力而为的导入，但绝不删除用户磁盘上的主题目录。**

理由：
1. 主题包能表达的能力（整份 CSS）无法完整映射到 mode+accent，保留「用户主题机制」意味着继续维护 5 个 Rust 命令、`.vst` 校验、asset protocol、路径遍历防护和约 400 行测试，只为极少数用户（仓库里的 outboard 只是分发模板，不是用户数据）。
2. ViewPDF 已经做了同样的取舍（彻底删除用户主题命令 + zip 依赖），两产品保持一致的模型，文档/测试/支持成本减半。
3. 用户最可见的差异（深浅色 + 强调色）可以自动导入；真正的自定义 CSS 本来就没法在新模型里生效，保留旧目录只会让用户以为是 bug。

落地方式：
- 迁移时读取用户主题的 `canvasBgColor` 与 `--color-brand-accent`，写入新键（§5.2）。
- 迁移后把旧目录原样留在 `%APPDATA%/SECTL/ViewStage/themes/`，不做 `remove_dir_all`。
- 设置页（可选）显示一次性提示：`settings.legacyThemeMigrated`（「旧主题已转换为深浅色+强调色，原文件仍保留在主题目录」）。
- `theme-outboard/` 与 `pack-themes.ps1`：建议在最后一个阶段删除（需 owner 确认）；若不删，加 `README.md` 标注「legacy，不再被应用加载」。

**备选方案（不推荐）**：保留用户主题机制，只把内置主题改成 mode/accent。代价：`load_theme()` 的 `<link>` 注入仍在，样式叠加问题无法根除；两套并存会让 `data-mode` 与主题包 CSS 互相覆盖。

### 5.5 默认值

| 键 | 默认 | 依据 |
|---|---|---|
| `themeMode` | `light` | 旧默认 simplify；与 ViewPDF 相同 |
| `themeAccent` | `blue` | 旧包唯一 accent |
| `themeAccentCustom` | `#3b82f6` | 与 blue 一致 |
| `showToolbarText` | `false` | 两个旧包 theme.json 都是 false |
| `blurEnabled` | `false` | 现状不变 |

---

## 6. Rust 后端影响

### 6.1 命令/结构清单（`src-tauri/src/lib.rs`）

| 项 | 行号 | 建议 | 理由 |
|---|---|---|---|
| `AppPaths.themes_dir` | 52、71 | **保留字段**（迁移读取用户主题用），或迁移时临时拼接 | 见 §5.4 |
| `dir_fetch_theme` | 362-373 | **删除** | 无 UI 后无调用方 |
| `ThemeInfo` | 375-381 | **删除** | 只服务用户主题 |
| `theme_list_user` | 383-482 | **删除** | 设置页主题网格删除后无调用方 |
| `theme_delete` | 484-525 | **删除** | 同上 |
| `zip_find_entry` / `zip_read_text` | 527-550 | **删除** | 只服务 `.vst` |
| `theme_import_vst` | 552-761 | **删除**（推荐）或改造 | `.vst` 机制退役；若保留需重新定义包格式 |
| `theme_get_preview` | 761-775 | **删除** | 预览图 UI 删除 |
| `invoke_handler` 注册 | 2893-2897 | 删除 5 行 | |
| `config_fetch_default` 的 `theme` | 1345 | **改为** `themeMode/themeAccent/themeAccentCustom/showToolbarText` | |
| `config_migrate_theme` | 新增（建议紧邻 1372） | 新增 | 见 §5.2 |
| `settings_fetch_all` 迁移点 | 1519 前 | 插入调用 | |
| `settings_save_all` 迁移点 | 1584 旁 | 插入调用 | |
| 测试 `default_config_has_expected_values` | 3083 | 改为断言新键 | |
| 测试 `sanitize_unknown_keys_pass` | 3208 | `theme` 改为 `themeMode`/`themeAccent` | |
| 测试 `merge_accepts_matching_types` | 3231 | 改为 `themeMode` 默认 light | |
| 测试 `apply_settings_overlays_without_type_check` | 3331 | 同上 | |
| 新增测试 | — | `config_migrate_theme` 的 5 条：dark→dark、simplify→light、未知→light、已有 themeMode 不覆盖、旧键被删除 | |

### 6.2 依赖、权限、asset scope

| 项 | 位置 | 建议 |
|---|---|---|
| `zip = "2"` | `src-tauri/Cargo.toml:36` | 删除（`theme_import_vst` 是唯一使用方） |
| asset protocol scope `$APPDATA/themes/**/*` | `src-tauri/tauri.conf.json:38` | 删除（`convertFileSrc` 全仓只在 theme.js 使用） |
| `protocol-asset` feature | `Cargo.toml:21` | 可保留（其它功能未来可能用）或删除；本规格建议先保留，减少变量 |
| `fs` 插件权限 | `capabilities/default.json:29-50` | **保留**：oobe 导入配置（oobe.js:1030）与设置导入/导出（settings.js:1676/1704）仍用 |

### 6.3 要不要保留旧命令做兼容？

不建议保留。旧命令的唯一消费者是前端；前端在同一次发布里改完就没有调用方。保留只会留下可被任意 WebView 调用的文件系统入口（`theme_delete` 会删目录），是纯安全面。若需要「旧主题导入」能力，应作为一次性迁移函数在 Rust 内完成（§5.2），而不是保留 IPC。

---

## 7. UI 影响

### 7.1 设置页（`settings.html` / `settings.js` / `settings.css`）

现状（`pageTheme`，settings.html:475-492）：
- `themeGrid` 卡片网格（预览图 + 应用/删除按钮）；
- 「界面模糊效果」开关（保留）；
- 「导入主题」按钮 + `.vst` 文件选择。

目标：
```
主题 / 外观
├─ 深浅色模式： [浅色] [深色] [跟随系统]      ← option-group，data-mode 立即生效
├─ 强调色：      ● ● ● ● ● ● ● ● [自定义]   ← 色块 + 自定义颜色/Hex 输入行
├─ 工具栏文字：  [开关]（可选，默认关）
└─ 界面模糊效果：[开关]（现有，保留）
```
交互规格：
- 点击模式按钮：立即 `theme_apply_settings({themeMode})`（不等待保存），再 `settings_save_all_local({themeMode})`。
- 点击预设色块：同上，写 `{themeAccent: key}`。
- 自定义：展开颜色输入 + Hex；`input` 事件只做预览（`theme_apply_accent('custom', hex)`），`change` 事件才落盘 `{themeAccent:'custom', themeAccentCustom: hex}`（避免每次拖动都全量保存，参照 ViewPDF settings.js:1813-1831 的注释）。
- 非法 Hex：还原为当前生效值，不落盘。
- 保存失败：`settings_show_dialog` 报错并回滚选中态。
- 设置窗口自身外观必须随点击立即变化（现状不会）。
- 删除：主题网格、预览、应用/删除、导入按钮及其事件（settings.js:1591-1646、1728-1846、591-690）。
- 保留：`theme_load_icons()`（页面切换时图标刷新）、模糊开关。

### 7.2 OOBE（`oobe.js` / `oobe.css`）

现状：第 1 步（theme）是深色/浅色两张卡片（oobe.js:300-315），点击调用 `theme_update_active`。

目标（对齐 ViewPDF `oobe-appearance.mjs` 的模型）：
- 第 1 步改名为「外观」：3 张模式卡（浅色/深色/跟随系统）+ 8 个强调色块（+ 可选自定义）。
- 点击立即 `theme_apply_settings`，向导自身背景即时变化（不再依赖主题包 canvasBgColor）。
- `state` 默认值从 `theme: 'com.viewstage.theme.simplify'` 改为 `themeMode:'light'`、`themeAccent:'blue'`（oobe.js:14）。
- `gatherStepData` 从 `.card.selected[data-theme]` 改为分别读 mode 卡与 accent 色块（oobe.js:241-245）。
- `mergeSettings` 写新键（oobe.js:1060-1085），删除 `theme`。
- 导入既有配置时：若导入的 settings 还是旧格式（含 `theme`），在前端做一次同样的映射（与 Rust 迁移保持一致，避免 OOBE 场景下 Rust 还没跑迁移）。

### 7.3 i18n（9 个语言文件）

现状：每个语言 17 个与主题相关的 key（共 153 条字符串）。

**删除（13）**：
`settings.themeDark`、`settings.themeSimplify`、`settings.importTheme`、`settings.importThemeBtn`、`settings.installedThemes`、`settings.themeOverwriteConfirm`、`settings.themeImportSuccess`、`settings.themeImportFailed`、`settings.themeChanged`、`settings.themeBuiltinSuffix`、`settings.deleteTheme`、`settings.deleteThemeError`、`settings.deleteThemeConfirm`
（另：`settings.selectTheme` 已在代码中无引用，可一并删除。）

**重命名/替换（2）**：
`oobe.selectTheme` → `oobe.selectAppearance`；`oobe.selectThemeDesc` → `oobe.selectAppearanceDesc`。

**新增（16）**：
`settings.appearanceHint`、`settings.themeMode`、`settings.themeModeLight`、`settings.themeModeDark`、`settings.themeModeSystem`、`settings.accentColor`、`settings.accentColorHint`、`settings.accentBlue`、`settings.accentGreen`、`settings.accentOrange`、`settings.accentRed`、`settings.accentViolet`、`settings.accentCyan`、`settings.accentPink`、`settings.accentSlate`、`settings.accentCustom`（hint 类可按是否展示取舍）。

**保留**：`settings.theme`（侧栏/页面标题）、`oobe.*` 其余。

要求：9 个语言文件 key 集合一致（`tests/locales.test.js` 已有结构对齐测试，需同步更新其已知缺口清单）。`settings.deleteThemeError` 的 `{name}`/`{error}` 占位符不一致问题随 key 删除而消失（docs/TEST_SUITE.md:1064 的遗留项可关闭）。

---

## 8. 测试与文档影响

### 8.1 `tests/theme.test.js`（现有 30 例）

全部重写。旧测试围绕主题包模块（`DarkTheme`/`SimplifyTheme` 的 `load_theme`、`fetch_base_path`、theme.json/config.json 清单、用户主题合并）——这些对象在新模型中不存在。

建议的新文件结构（约 28-32 例）：

| describe | 用例 |
|---|---|
| 常量 | `THEME_MODES` 三值；`ACCENT_PRESETS` 8 键且 hex/rgb/light 与 theme.css 的 `[data-accent]` 一一对应；`ICON_ALIASES ≥ 26` |
| mode | 默认 light；`theme_apply_mode('dark')` 写 dataset；`'system'` 由 matchMedia 解析；无 matchMedia 回落 light；`theme_on_mode_change` 回调；非法值回落 light |
| accent | 预设写 dataset 且清除 inline；custom 写三个 inline 变量；`theme_normalize_hex` 合法/非法；`theme_hex_to_rgb`；`theme_fetch_accent_hex` |
| 工具栏文字 | 默认 false；true/false 的 span display 与 `.hide-text`；重复调用不重复写 DOM |
| 图标 | `theme_fetch_icon_path('undo') = themes/icons/reply.svg`；未登记名透传；`theme_fetch_icon` img 标签；`theme_load_icons` 只对 src 变化的元素赋值；**图标引用解析测试**（扫描 src/ 的三种引用写法 → 别名 → 文件存在） |
| 画布/其它 | `theme_fetch_canvas_bg_color` light/dark；`theme_fetch_no_camera_style` 四字段；aurora 恒 false；`theme_fetch_current` 返回 resolved mode |
| `theme_apply_settings` | 缺省键不重置；全量 payload 幂等；返回 summary |
| 兼容 shim（若保留） | `theme_update_active('com.viewstage.theme.dark')` → dark |

### 8.2 新增测试点（跨文件）

1. **CSS 变量闭合测试**（新，`tests/theme-css.test.js` 或并入）：
   - 扫描 `theme.css` 定义集合与 `styles.css`/`settings.css`/`oobe.css`/`blackboard.css` 引用集合；
   - 除白名单（运行时变量 + 组件本地变量）外 `refs - defs = ∅`；
   - `[data-accent]` 的 key 集合 = `ACCENT_PRESETS` 的 key 集合；
   - `[data-mode="dark"]` 覆盖的 token 数 ≥ 基础 `:root` token 的 1/3（防漏）。
2. **图标引用解析测试**（移植 ViewPDF `tests/icon-refs-resolve.mjs`）：`data-icon="X"`、`theme_fetch_icon('X')`、`theme_fetch_icon_path('X')` → 别名 → `src/themes/icons/X.svg` 必须存在。
3. **配置迁移测试**（Rust inline）：§6.1 的 5 条。
4. **无重复 link 测试**：在 stub document 下连续调用 `theme_apply_settings` 10 次，`head.appendChild` 调用次数 = 0。
5. **OOBE 外观步骤测试**（可选，移植 ViewPDF `tests/oobe-appearance.mjs`）：gather/merge/default 与 Rust 默认值一致。
6. **locales 测试**：更新 `tests/locales.test.js` 的已知缺口清单。

### 8.3 文档

| 文档 | 行 | 修改 |
|---|---|---|
| `tests/README.md` | 36 | `theme.test.js` 描述改为「主题常量 + ThemeManager + 图标引用」 |
| `docs/TEST_SUITE.md` | 46-51（VS-1-003） | OOBE 主题步骤 → 外观步骤（mode+accent） |
| 同上 | 155-156 | 设置保存 → 新键 `themeMode/themeAccent`，不再重新注入 CSS |
| 同上 | 160-163 | 「不存在的主题包」用例 → 「非法 themeMode/themeAccent 回落默认」 |
| 同上 | 167-170、174 | `.vst` 导入正常/异常用例 → 删除（或改为「旧主题一次性迁移」） |
| 同上 | 182、187-188 | 用户主题删除 / 路径遍历用例 → 删除（命令已删） |
| 同上 | 196、201-202 | 工具栏文字 / 图标别名用例保留并更新路径 |
| 同上 | 691 | 默认值清单 theme=simplify → themeMode=light、themeAccent=blue |
| 同上 | 1042 | `theme.test.js` 用例数更新 |
| 同上 | 1088 | 「tolerance to real mouse」表的 theme 模块名更新（`theme_validate_builtin` 已不存在） |
| `AGENTS.md` | 24 | 更正「config version migration system」的描述；主题说明改为单表 + mode/accent |

---

## 9. 分阶段实施计划（文件所有权不重叠）

> 每个阶段交给一个代理；同一阶段内文件互不重叠。`⟶` 表示依赖。

| 阶段 | 负责范围（文件） | 依赖 | 验收标准 |
|---|---|---|---|
| P0 基线 | 无源码改动；截图主窗口/设置/OOBE 的 light+dark，记录 `node --test` 与 `cargo test` 基线 | — | 基线截图与测试计数存档 |
| P1 主题核心 CSS | **新建** `src/themes/theme.css`、`src/themes/icons/**`（33 个） | P0 | §2.9 全部通过；旧 4 个 CSS 的选择器并集 ⊆ 新文件；无 `rgba(59,130,246` |
| P2 主题核心 JS | `src/themes/theme.js` | P1（token 名已定） | §8.1 的 mode/accent/icon 用例通过；API 表全部实现 |
| P3 HTML 接入（主窗口） | `src/index.html` | P1、P2 | 静态 `<link>` + `data-window="main"` + 引导脚本；无运行时 `<link>` 注入 |
| P4 主窗口消费方 | `src/main.js`、`src/init.js`、`src/modules/camera/camera.js` | P2、P3 | 主窗口无 `theme_update_active` 调用；settings-changed 只走 `theme_apply_settings`；画布底色/无摄像头文案随 mode |
| P5 设置页 UI | `src/settings.html`、`src/settings.js`、`src/settings.css` | P1、P2 | 模式/强调色控件即时生效；主题网格/导入/删除代码清零；`.sidebar` 布局不变 |
| P6 OOBE UI | `src/oobe.html`、`src/oobe.js`、`src/oobe.css` | P1、P2 | 外观步骤实时预览；`mergeSettings` 写新键 |
| P7 Rust | `src-tauri/src/lib.rs`、`src-tauri/Cargo.toml`、`src-tauri/tauri.conf.json` | 规格 §5/§6 冻结 | `cargo test` 通过；旧 `theme` 键迁移；5 个命令与 zip 依赖删除 |
| P8 i18n | `src/locales/*.json`（9 个） | P5、P6 的 key 清单 | 9 语言 key 集合一致；locales 测试通过 |
| P9 测试/工具/文档 | `tests/theme.test.js`、`tests/locales.test.js`（若需）、`tests/README.md`、`docs/TEST_SUITE.md`、`tools/ui-sweep/tauri-stub.js`、`AGENTS.md` | P1-P8 | `node --test tests/` 全绿；`cargo test` 全绿 |
| P10 清理 | 删除 `src/themes/com.viewstage.theme.dark/**`、`…simplify/**`、`theme-outboard/**`（需 owner 确认） | P9 | `rg com.viewstage.theme src/` 只剩迁移注释；构建通过 |
| P11 终验 | 无源码改动；`cargo tauri build` + 手工巡检 | P10 | 安装包可运行；三窗口无闪烁；旧 config 自动迁移 |

可并行组：
- P1（CSS）与 P7（Rust）在规格冻结后可并行。
- P5 与 P6 可并行（文件不重叠）。
- P4 与 P5/P6 文件不重叠，可并行。
- P8 必须等 P5/P6 的最终 key 清单。

---

## 10. 风险与回退

| 风险 | 触发条件 | 缓解 | 回退 |
|---|---|---|---|
| 图标 404（空白且无报错） | 共享目录缺文件、别名错、页面路径变化 | icon-refs-resolve 测试；保留 33 个文件全集 | 把缺失 SVG 从旧主题包拷回 |
| 变量遗漏（某处变透明/继承黑） | 合并时漏 selector 或 token | §2.9 的闭合测试 + 逐页截图 | 从旧主题包按选择器 diff 补 |
| 主题闪烁（FOUC） | 模块异步加载、缓存未命中 | 静态 dataset 默认 + localStorage 同步引导；窗口 `visible:false` | 暂时把默认改为用户上次 mode |
| 设置窗口布局被主窗口规则覆盖 | `.sidebar` 等 26 个类名冲突 | `data-window` 作用域 + 冲突审计 | 该规则退回 settings.css 专属 |
| 用户自定义主题「丢失」 | 迁移无法还原整份 CSS | 只迁移 mode/accent；**不删除**用户目录；一次性提示 | 用户可通过迁移提示找回原目录 |
| 旧 `theme` 键复活 | 迁移只在 fetch 路径执行，随后 save | fetch + save 双路径迁移（同 pinchZoom 注释） | 下次启动再次迁移 |
| 打包脚本失效 | `pack-themes.ps1` 产出的 `.vst` 不再能导入 | 删除脚本或 README 标注 legacy | 保留脚本但明确「仅出包，不供应用导入」 |
| 深色对比度回归 | `--icon-filter`、tint alpha 收敛错误 | 暗色截图逐项对比旧主题包 | 按 §2.4 表恢复旧 alpha |
| 主窗口侧栏宽度变化 | dark 270 → 统一 288 | 截图确认；如产品要求保留 270 则做成 `--sidebar-width` 按 mode 给值 | — |
| `.toggle-switch` 选中色语义变化 | 旧 dark=accent、light=primary | 规格默认保留差异（token 按 mode）；如产品要统一需确认 | — |
| OOBE 默认值与 Rust 默认值漂移 | 两边各写一份 | 测试交叉断言（ViewPDF `oobe-appearance.mjs` 的做法） | — |
| settings-changed 全量 payload 造成卡顿 | 每次保存都全文档扫描图标 | `theme_apply_settings` 幂等 + 只在相关键变化时调用 | — |

### 需产品/owner 决策的点

1. 是否保留 `.vst` 导入能力（本规格推荐删除）。
2. `theme-outboard/` 与 `pack-themes.ps1` 是否删除（涉及仓库文件删除）。
3. 工具栏文字开关是否暴露到设置页（默认 false）。
4. `.toggle-switch` 选中色统一为 accent 还是保留 mode 差异。
5. dark 侧栏宽度 270 还是统一 288。

---

## 附录 A：关键数字来源（可复现）

```powershell
# 主题包 CSS 规模
Get-ChildItem src/themes/com.viewstage.theme.*/theme.css | % { [IO.File]::ReadAllLines($_.FullName).Count }
# 图标去重（换行归一后）
Get-ChildItem src/themes/com.viewstage.theme.dark/icons/*.svg | % { (Get-Content $_.FullName -Raw) -replace "`r`n","`n" }
# 变量并集
Select-String -Path src/themes/com.viewstage.theme.dark/*.css -Pattern '(?m)^\s*(--[a-zA-Z0-9-]+)\s*:'
# 两包差异行数
git diff --no-index --numstat src/themes/com.viewstage.theme.dark/theme.css src/themes/com.viewstage.theme.simplify/theme.css
# Rust 主题命令
Select-String -Path src-tauri/src/lib.rs -Pattern 'fn theme_|dir_fetch_theme|ThemeInfo'
```

## 附录 B：本规格涉及的文件所有权索引

| 阶段 | 文件 |
|---|---|
| P1 | `src/themes/theme.css`（新）、`src/themes/icons/**`（新、33 个） |
| P2 | `src/themes/theme.js` |
| P3 | `src/index.html` |
| P4 | `src/main.js`、`src/init.js`、`src/modules/camera/camera.js` |
| P5 | `src/settings.html`、`src/settings.js`、`src/settings.css` |
| P6 | `src/oobe.html`、`src/oobe.js`、`src/oobe.css` |
| P7 | `src-tauri/src/lib.rs`、`src-tauri/Cargo.toml`、`src-tauri/tauri.conf.json` |
| P8 | `src/locales/*.json` |
| P9 | `tests/theme.test.js`、`tests/locales.test.js`、`tests/README.md`、`docs/TEST_SUITE.md`、`tools/ui-sweep/tauri-stub.js`、`AGENTS.md` |
| P10 | 删除：`src/themes/com.viewstage.theme.dark/**`、`src/themes/com.viewstage.theme.simplify/**`、`theme-outboard/**` |
