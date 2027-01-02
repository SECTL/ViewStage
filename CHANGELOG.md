# Changelog

## Unreleased — 2027-01-02

本批次围绕「分屏（双图对照）模式与摄像头联动」与「摄像头批注持久化」共 6 个提交。

### feat(compare): 分屏内摄像头窗格（a8b0441）

- 双窗格各配「打开摄像头」按钮：程序化骨架 + 静态骨架双路径同步、CSS 显隐规则、9 语言 i18n（`compare.openCamera`）；窗格提示 hint 由 div 改为 button，inline-block 收缩点击区。
- 窗格摄像头模式：主路径 MediaStream 镜像进窗格 video（不重建流），画面按 `_video_box` 同源几何公式 contain 摆位，与主界面一致留白、不铺满。
- 播种：进入窗格摄像头模式时空窗格从即时镜像播种 cam 批注；窗格已有图片批注 → 先按 `imageMeta.sourceId` 回存图片源、清空后再播种（无法解析则保留现有批注不播种）；resolve 失败与未播种均有诊断日志。
- 回存：关闭窗格/退出分屏时批注回存 cam 源（seeded → 替换语义）。退出回存改用销毁前快照（`manager.exit` 先 snapshot 再 destroy，destroy 会 `history.clear()`，读 live 必空导致批注必丢）；无图窗格批注同样回存 cam 源，镜像与 store 双写。
- 拍照：`compose_pane_photo` 的 videoFrame 改按画布坐标 box 绘制（布局与合成共用几何），导出与屏幕所见一致。
- 交互：窗格按钮点击 `stopPropagation` 防误弹文件选择器；摄像头窗格点击早退防批注误开选择器；侧边栏拖图入窗格自动退出该窗格摄像头模式；compare-pane 捕获阶段拦截按钮上的 pointer/touch 事件——点「打开摄像头」不再被输入层当作 tap 画出一个点笔迹挡住播种。
- 进分屏：关摄像头恢复图片、读 leftMeta 前先落盘 live 批注，保证分屏前批注可播种。

### feat(camera): 摄像头批注持久化重构 v2（0ed4251）

- 即时镜像 `cameraStrokeMirror` + `main_sync_camera_stroke_mirror`：主路径每条历史命令完成即同步（`init.js` on_state_change 回调，非摄像头源 no-op），同步时深拷贝 live → `sourceDataStore['cam']`，镜像与 store 恒一致；读取方只认镜像，不再依赖切源保存时机。
- `main_update_source` 首源接管分支：登记 id 后若 store 有该源记录且 live 为空，接回记录笔迹与视图（摄像头重开批注不再「消失」，且不再被空 live 覆盖成永久丢失）；接回后无条件全量重绘（Canvas2D 瓦片已被 close 销毁）。
- `main_save_photo` 返回摄像头流程补全量重绘（open() 渲染后 delete_draw_canvas 不再吞掉已渲染瓦片）。
- `main_update_camera_state(open=true)` 后镜像对齐 live。

### feat(compare): 分屏视图模型对齐主界面（0a00c9a）

- 窗格视图模型由 cover 适配改为与主界面同款「defaultViewScale 倍居中 + 夹紧平移」：分屏画布默认缩放为主画布 0.5 倍居中，缩放上下限走配置。
- compare-pane 新增 `import_strokes`（播种，seededFromRecord=true 替换语义）与 `fit_view` 暴露；snapshot 带出 seededFromRecord。
- `clear_strokes` 重置 seededFromRecord（残留 true 会以替换语义吞掉源记录批注）。
- manager 选项透传 `defaultViewScale` / `loadStrokesFor`；`seed_pane_strokes` 按 `meta.sourceId` 从源记录播种。
- 测试同步重写（cover→1x 断言）并新增播种/替换/缩放用例。

### feat(window): 最小化恢复分屏摄像头 + loading 遮罩（9dbacde）

- 最小化关摄像头前记录开启中的分屏窗格摄像头模式；恢复重开摄像头后逐窗格自动重新进入（挂镜像 video + 播种 cam 批注），不再退回空窗格。
- 恢复全程显示 loading 遮罩（9 语言 i18n `loading.restoreCamera`），分屏恢复阶段更新文案，成功/失败均收起，避免误认为卡死。

### fix(wgpu): 驻留缓冲容量保障（183025d）

- 修复 `_resident_sync`「尾笔改写/尾部包含」分支缺 `_ensure_resident_cpu` 导致的 `RangeError` 崩溃（erase 提交大尾笔在低余量下越界，WebGPU 回退 Canvas2D）；该分支改为先镶嵌 → 扩容 → 再写入，与其余两条写入路径对齐。
- 新增回归测试：小前缀+预览段稳态下提交远超剩余容量的大尾笔，修复前稳定复现。
