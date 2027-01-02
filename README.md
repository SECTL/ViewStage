<div align="center">
   <img src="https://github.com/ospneam/ViewStage/blob/main/src-tauri/icons/Square1024x1024Logo.png" width=15%>
   <h1>ViewStage</h1>
   <p>基于 <strong>Tauri v2</strong> 构建的桌面实物展台与演示批注应用，适用于教学、会议、产品展示等多种场景。</p>
   <p>无需 Node.js 构建前端 — 原生 ES Module 直接加载，零 bundler 依赖。</p>
</div>

<p align="center">
    <img src="https://img.shields.io/github/v/release/SECTL/ViewStage" alt="版本">
    <img src="https://img.shields.io/badge/Tauri-2-ffc131.svg" alt="Tauri v2">
    <img src="https://img.shields.io/github/license/SECTL/ViewStage" alt="许可证">
</p>


## 功能概览

只有视频展台和批注(●'◡'●)

## 技术栈

| 层级 | 技术 |
|------|------|
| **前端** | Vanilla HTML5 + CSS3 + JavaScript (ES Module) |
| **后端** | Rust |
| **桌面框架** | Tauri v2 |
| **日志** | simplelog |

## 运行条件

### 系统要求

- **操作系统**：Windows 10 或更高版本、Linux（x86_64）
- **运行时**：WebView2（[下载地址](https://developer.microsoft.com/en-us/microsoft-edge/webview2/#download-section)）

### 硬件要求

- **摄像头**：用于展台功能
- **内存**：建议 4GB 以上
- **存储**：约 100MB（含运行时）

## 开发环境要求

- **Rust**（稳定版，[安装](https://rustup.rs/)）
- **Tauri CLI**：`cargo install tauri-cli --locked`
- **Cargo**（随 Rust 一起安装）

## 构建与运行

```bash
# 开发模式（热重载）
cargo tauri dev

# 生产构建
cargo tauri build
```

CI 触发器：推送 `v*` 标签或手动触发。

## 许可证

本项目采用开源许可证，详见 [LICENSE](LICENSE) 文件。使用本仓库代码构建的应用也必须开源。

## 致谢

### 核心框架

- [Tauri](https://tauri.app/) — 构建更安全、更轻量的桌面应用
- [Tokio](https://tokio.rs/) — Rust 异步运行时

### Rust 库

- [image](https://github.com/image-rs/image) — 图像编解码与处理
- [imageproc](https://github.com/image-rs/imageproc) — 图像处理算法
- [serde](https://serde.rs/) — 序列化框架
- [rayon](https://github.com/rayon-rs/rayon) — 数据并行计算
- [chrono](https://github.com/chronotope/chrono) — 日期时间库
- [reqwest](https://github.com/seanmonstar/reqwest) — HTTP 客户端
- [winreg](https://github.com/gentoo90/winreg-rs) — Windows 注册表操作
- [simplelog](https://github.com/dermesser/simplelog) — 日志记录
- [hidapi](https://github.com/ruabmbua/hidapi-rs) — USB HID 设备通信（展台灯控制）
- [sysinfo](https://github.com/GuillaumeGomez/sysinfo) — 系统信息获取

### Tauri 插件

- [tauri-plugin-opener](https://github.com/tauri-apps/plugins-workspace) — 文件打开
- [tauri-plugin-fs](https://github.com/tauri-apps/plugins-workspace) — 文件系统
- [tauri-plugin-dialog](https://github.com/tauri-apps/plugins-workspace) — 对话框
- [tauri-plugin-single-instance](https://github.com/tauri-apps/plugins-workspace) — 单实例

感谢所有开源社区的贡献！

## 更新日志

完整更新日志请查看 [GitHub Releases](https://github.com/SECTL/ViewStage/releases)。
