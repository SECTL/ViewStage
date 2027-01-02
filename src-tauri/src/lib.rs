// lib.rs — ViewStage Rust 后端
// Tauri IPC 命令注册入口，集成了图像处理、设置管理、文件转换、更新检测等核心模块
// （image_read_data_url：原生文件对话框导入路径——路径 → data URL，见 image_processing.rs）

use tauri::{Manager, Emitter};

use std::io::Write;

mod image_processing;
#[cfg(target_os = "windows")]
mod camera_light;

use image_processing::{
    image_fetch_base64_data,
    image_update_rotation,
    image_read_data_url,
};

#[cfg(target_os = "windows")]
use std::os::windows::process::CommandExt;

#[cfg(target_os = "windows")]
const CREATE_NO_WINDOW: u32 = 0x08000000;





use serde::{Deserialize, Serialize};
use std::path::PathBuf;



// ==================== 数据结构 ====================

/// Tauri IPC 返回的图片保存结果
#[derive(Debug, Clone, Serialize)]
pub struct ImageSaveResult {
    pub path: String,
}

// ==================== 系统目录 ====================

/// 集中管理应用所有存储路径
struct AppPaths {
    config_dir: std::path::PathBuf,
    cache_dir: std::path::PathBuf,
    log_dir: std::path::PathBuf,
    /// 旧用户主题目录：主题包机制已退役，仅保留给 config_migrate_theme 只读迁移
    themes_dir: std::path::PathBuf,
    updates_dir: std::path::PathBuf,
    config_path: std::path::PathBuf,
    device_path: std::path::PathBuf,
    identity_path: std::path::PathBuf,
}

impl AppPaths {
    /// 构造所有路径，按需创建目录
    fn new(app: &tauri::AppHandle) -> Result<Self, String> {
        let config_dir = app.path().app_config_dir()
            .map_err(|e| format!("Failed to get config dir: {}", e))?;
        let cache_dir = app.path().app_cache_dir()
            .map_err(|e| format!("Failed to get cache dir: {}", e))?;
        let data_dir = app.path().app_data_dir()
            .map_err(|e| format!("Failed to get data dir: {}", e))?;

        Ok(Self {
            log_dir: config_dir.join("log"),
            themes_dir: config_dir.join("themes"),
            updates_dir: data_dir.join("updates"),
            config_path: config_dir.join("config.json"),
            device_path: config_dir.join("device.json"),
            identity_path: config_dir.join("identity.json"),
            config_dir,
            cache_dir,
        })
    }
}

/// Tauri IPC 命令：获取应用缓存目录，不存在则创建
#[tauri::command]
fn dir_fetch_cache(app: tauri::AppHandle) -> Result<String, String> {
    let paths = AppPaths::new(&app)?;
    
    if !paths.cache_dir.exists() {
        std::fs::create_dir_all(&paths.cache_dir)
            .map_err(|e| format!("Failed to create cache dir: {}", e))?;
    }
    
    Ok(paths.cache_dir.to_string_lossy().to_string())
}

/// Tauri IPC 命令：获取缓存目录总字节数
#[tauri::command]
fn cache_fetch_size(app: tauri::AppHandle) -> Result<u64, String> {
    let paths = AppPaths::new(&app)?;
    
    if !paths.cache_dir.exists() {
        return Ok(0);
    }
    
    fn directory_calc_size(path: &std::path::Path) -> u64 {
        let mut size = 0;
        if path.is_dir() {
            if let Ok(entries) = std::fs::read_dir(path) {
                for entry in entries.flatten() {
                    let path = entry.path();
                    if path.is_dir() {
                        size += directory_calc_size(&path);
                    } else {
                        size += entry.metadata().map(|m| m.len()).unwrap_or(0);
                    }
                }
            }
        }
        size
    }
    
    Ok(directory_calc_size(&paths.cache_dir))
}

/// Tauri IPC 命令：清空缓存目录所有文件
#[tauri::command]
fn cache_delete_all(app: tauri::AppHandle) -> Result<String, String> {
    let paths = AppPaths::new(&app)?;
    
    if !paths.cache_dir.exists() {
        return Ok("缓存目录不存在".to_string());
    }
    
    fn directory_delete_contents(path: &std::path::Path) -> (u64, u32) {
        let mut size = 0u64;
        let mut count = 0u32;
        
        if let Ok(entries) = std::fs::read_dir(path) {
            for entry in entries.flatten() {
                let entry_path = entry.path();
                if entry_path.is_dir() {
                    let (s, c) = directory_delete_contents(&entry_path);
                    size += s;
                    count += c;
                    let _ = std::fs::remove_dir(&entry_path);
                } else {
                    size += entry.metadata().map(|m| m.len()).unwrap_or(0);
                    if std::fs::remove_file(&entry_path).is_ok() {
                        count += 1;
                    }
                }
            }
        }
        (size, count)
    }
    
    let (cleared_size, cleared_files) = directory_delete_contents(&paths.cache_dir);
    
    log::info!("清除缓存: {} 字节, {} 个文件", cleared_size, cleared_files);
    
    Ok(format!("已清除 {} 个文件，共 {:.2} MB", cleared_files, cleared_size as f64 / 1024.0 / 1024.0))
}

/// Tauri IPC 命令：检查是否达到自动清理缓存的间隔，若达到则执行清理
#[tauri::command]
fn cache_validate_auto_clear(app: tauri::AppHandle) -> Result<bool, String> {
    let paths = AppPaths::new(&app)?;
    let config_file = &paths.config_path;
    
    if !config_file.exists() {
        return Ok(false);
    }
    
    let config_content = match std::fs::read_to_string(&config_file) {
        Ok(c) => c,
        Err(e) => {
            log::warn!("cache_validate_auto_clear 读取配置文件失败: {}，跳过自动清除", e);
            return Ok(false);
        }
    };
    
    let config: serde_json::Value = match serde_json::from_str(&config_content) {
        Ok(v) => v,
        Err(e) => {
            log::warn!("cache_validate_auto_clear 解析配置文件失败: {}，跳过自动清除", e);
            return Ok(false);
        }
    };
    
    let auto_clear_days = config.get("autoClearCacheDays")
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    
    if auto_clear_days == 0 {
        log::info!("自动清除缓存已关闭");
        return Ok(false);
    }
    
    let last_clear_date = config.get("lastCacheClearDate")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    
    let today = chrono::Local::now().format("%Y-%m-%d").to_string();
    
    if last_clear_date == today {
        log::info!("今日已执行过自动清除缓存");
        return Ok(false);
    }
    
    if last_clear_date.is_empty() {
        let mut updated_config = config.clone();
        updated_config["lastCacheClearDate"] = serde_json::json!(today);
        let temp_path = config_file.with_extension("json.tmp");
        write_atomic(&temp_path, &config_file, &updated_config)?;
        log::info!("首次设置自动清除缓存日期");
        return Ok(false);
    }
    
    let last_date = chrono::NaiveDate::parse_from_str(last_clear_date, "%Y-%m-%d")
        .map_err(|e| format!("Failed to parse last clear date: {}", e))?;
    let today_date = chrono::Local::now().date_naive();
    
    let days_since_last_clear = (today_date - last_date).num_days();
    
    if days_since_last_clear >= auto_clear_days as i64 {
        log::info!("执行自动清除缓存，距上次清除 {} 天", days_since_last_clear);
        
        let cache_dir = &paths.cache_dir;
        
        if cache_dir.exists() {
            // 清理缓存目录
            fn directory_delete_contents(path: &std::path::Path) {
                if let Ok(entries) = std::fs::read_dir(path) {
                    for entry in entries.flatten() {
                        let entry_path = entry.path();
                        if entry_path.is_dir() {
                            directory_delete_contents(&entry_path);
                            let _ = std::fs::remove_dir(&entry_path);
                        } else {
                            let _ = std::fs::remove_file(&entry_path);
                        }
                    }
                }
            }
            directory_delete_contents(&cache_dir);
        }
        
        // 清理 config_dir/doc_state 中超过 15 天未打开的文档状态
        let doc_state_dir = paths.config_dir.join("doc_state");
        if doc_state_dir.exists() {
            let today_date = chrono::Local::now().date_naive();
            if let Ok(entries) = std::fs::read_dir(&doc_state_dir) {
                for entry in entries.flatten() {
                    let path = entry.path();
                    if !path.is_file() {
                        continue;
                    }
                    let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                        continue;
                    };
                    if !name.starts_with("doc_annotations_") || !name.ends_with(".json") {
                        continue;
                    }
                    // 读取文件检查 last_open_date
                    if let Ok(content) = std::fs::read_to_string(&path) {
                        if let Ok(data) = serde_json::from_str::<serde_json::Value>(&content) {
                            let last_open = data.get("last_open_date")
                                .and_then(|v| v.as_str())
                                .unwrap_or("");
                            if !last_open.is_empty() {
                                if let Ok(open_date) = chrono::NaiveDate::parse_from_str(last_open, "%Y-%m-%d") {
                                    let days = (today_date - open_date).num_days();
                                    if days >= 15 {
                                        let _ = std::fs::remove_file(&path);
                                        log::info!("清理超过 {} 天未打开的文档状态: {}", days, name);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        
        let mut updated_config = config.clone();
        updated_config["lastCacheClearDate"] = serde_json::json!(today);
        
        // 清理超过 15 天未打开的文档状态记录
        if let Some(last_doc) = config.get("lastOpenDoc") {
            if last_doc.is_object() && !last_doc.is_null() {
                let last_open_date = last_doc.get("last_open_date")
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                
                if !last_open_date.is_empty() {
                    if let Ok(doc_date) = chrono::NaiveDate::parse_from_str(last_open_date, "%Y-%m-%d") {
                        let days_since_open = (today_date - doc_date).num_days();
                        if days_since_open >= 15 {
                            log::info!("清理超过 {} 天未打开的文档状态记录", days_since_open);
                            updated_config["lastOpenDoc"] = serde_json::Value::Null;
                        }
                    }
                }
            }
        }
        
        let temp_path = config_file.with_extension("json.tmp");
        write_atomic(&temp_path, &config_file, &updated_config)?;
        
        log::info!("自动清除缓存完成");
        return Ok(true);
    }
    
    Ok(false)
}

/// Tauri IPC 命令：获取应用配置目录，不存在则创建
#[tauri::command]
fn dir_fetch_config(app: tauri::AppHandle) -> Result<String, String> {
    let paths = AppPaths::new(&app)?;
    
    if !paths.config_dir.exists() {
        std::fs::create_dir_all(&paths.config_dir)
            .map_err(|e| format!("Failed to create config dir: {}", e))?;
    }
    
    let config_dir_str = paths.config_dir.to_string_lossy().to_string();
    if config_dir_str.is_empty() {
        return Err("配置目录路径为空".to_string());
    }
    Ok(config_dir_str)
}

/// Tauri IPC 命令：获取日志目录
#[tauri::command]
fn dir_fetch_log(app: tauri::AppHandle) -> Result<String, String> {
    let paths = AppPaths::new(&app)?;
    
    if !paths.log_dir.exists() {
        std::fs::create_dir_all(&paths.log_dir)
            .map_err(|e| format!("Failed to create log dir: {}", e))?;
    }
    
    Ok(paths.log_dir.to_string_lossy().to_string())
}

/// Tauri IPC 命令：获取图片保存目录 ~/Pictures/ViewStage
#[tauri::command]
fn dir_fetch_pictures_viewstage() -> Result<String, String> {
    let pictures_dir = dirs::picture_dir()
        .unwrap_or_else(|| std::path::PathBuf::from("."));
    
    let cds_dir = pictures_dir.join("ViewStage");
    
    if !cds_dir.exists() {
        std::fs::create_dir_all(&cds_dir)
            .map_err(|e| format!("Failed to create ViewStage dir: {}", e))?;
    }
    
    Ok(cds_dir.to_string_lossy().to_string())
}

// ==================== 图片保存 ====================

/// 按日期生成保存路径，格式：YYYY-MM-DD/{prefix}_HH-MM-SS-SSS.{extension}
fn path_calc_save(base_dir: &str, prefix: &str, extension: &str) -> Result<(PathBuf, String), String> {
    use std::time::{SystemTime, UNIX_EPOCH};
    
    let now = chrono::Local::now();
    let date_str = now.format("%Y-%m-%d").to_string();
    let time_str = now.format("%H-%M-%S").to_string();
    
    let date_dir = PathBuf::from(base_dir).join(&date_str);
    
    if !date_dir.exists() {
        std::fs::create_dir_all(&date_dir)
            .map_err(|e| format!("Failed to create date directory: {}", e))?;
    }
    
    let timestamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|e| format!("Failed to get timestamp: {}", e))?
        .subsec_millis();
    
    let file_name = format!("{}_{}-{:03}.{}", prefix, time_str, timestamp, extension);
    let file_path = date_dir.join(&file_name);
    
    Ok((file_path, file_name))
}

/// 过滤前缀字符串，只保留字母数字下划线和中划线，为空则回退 "photo"
fn string_format_prefix(prefix: &str) -> String {
    let sanitized: String = prefix
        .chars()
        .filter(|c| c.is_alphanumeric() || *c == '_' || *c == '-')
        .collect();
    if sanitized.is_empty() { "photo".to_string() } else { sanitized }
}

/// Tauri IPC 命令：将 base64 编码的图片保存到 ~/Pictures/ViewStage
///
/// # 参数
/// * `image_data` — 含 data:image 前缀的 base64 图片数据
/// * `prefix` — 文件名前缀，为空则使用 "photo"
///
/// # 返回值
/// * `Ok(ImageSaveResult)` — 包含保存路径的结果
///
/// # 异常
/// * base64 解码失败
/// * 目录创建失败
/// * 文件写入失败
#[tauri::command]
fn image_save_file(image_data: String, prefix: Option<String>) -> Result<ImageSaveResult, String> {
    let base_dir = dir_fetch_pictures_viewstage()?;
    let prefix_str = string_format_prefix(&prefix.unwrap_or_else(|| "photo".to_string()));

    let decoded = image_fetch_base64_data(&image_data)?;

    let extension = if image_data.contains("image/png") {
        "png"
    } else if image_data.contains("image/jpeg") || image_data.contains("image/jpg") {
        "jpg"
    } else {
        "png"
    };

    let (file_path, _file_name) = path_calc_save(&base_dir, &prefix_str, extension)?;
    
    std::fs::write(&file_path, &decoded)
        .map_err(|e| format!("Failed to write image file: {}", e))?;
    
    Ok(ImageSaveResult {
        path: file_path.to_string_lossy().to_string(),
    })
}

// ==================== WebView2 摄像头/麦克风权限 ====================

/// 为 WebView2 注册 PermissionRequested 事件处理，自动允许摄像头和麦克风权限
#[cfg(target_os = "windows")]
fn register_webview_permission_handler(webview: &tauri::Webview) {
    use webview2_com::{Microsoft::Web::WebView2::Win32::*, PermissionRequestedEventHandler};
    let _ = webview.with_webview(|pwv| unsafe {
        let controller = pwv.controller();
        let core_webview = match controller.CoreWebView2() {
            Ok(w) => w,
            Err(_) => return,
        };
        let mut token: i64 = 0;
        let _ = core_webview.add_PermissionRequested(
            &PermissionRequestedEventHandler::create(Box::new(|_webview, args| {
                if let Some(args) = args {
                    let mut kind = COREWEBVIEW2_PERMISSION_KIND::default();
                    let _ = args.PermissionKind(&mut kind);
                    match kind {
                        COREWEBVIEW2_PERMISSION_KIND_CAMERA
                        | COREWEBVIEW2_PERMISSION_KIND_MICROPHONE => {
                            let _ = args.SetState(COREWEBVIEW2_PERMISSION_STATE_ALLOW);
                        }
                        _ => {}
                    }
                }
                Ok(())
            })),
            &mut token,
        );
    });
}

#[cfg(not(target_os = "windows"))]
fn register_webview_permission_handler(_webview: &tauri::Webview) {}

// ==================== 全局状态 ====================

use std::sync::atomic::{AtomicBool, Ordering};

static MIRROR_STATE: AtomicBool = AtomicBool::new(false);
static OOBE_ACTIVE: AtomicBool = AtomicBool::new(false);
static MAIN_SCRIPT_LOADED: AtomicBool = AtomicBool::new(false);
// 注：原 DOWNLOAD_CANCELLED 取消标志与 update_download_cancel 命令已移除——
// 前端无取消入口（更新页无取消按钮、JS 无调用方），属端到端死代码

// ==================== 设置窗口 ====================

/// Tauri IPC 命令：打开或聚焦设置窗口（600×600，无边框，置顶）
#[tauri::command]
async fn window_show_settings(app: tauri::AppHandle) -> Result<(), String> {
    use tauri::WebviewWindowBuilder;
    
    if let Some(window) = app.get_webview_window("settings") {
        // 已打开但可能被最小化或隐藏：仅 set_focus() 在 Windows 上不会恢复最小化窗口
        window.unminimize().map_err(|e| format!("Failed to unminimize settings window: {}", e))?;
        window.show().map_err(|e| format!("Failed to show settings window: {}", e))?;
        // 显式置顶，确保提到主窗口（全屏）之上
        window.set_always_on_top(true).map_err(|e| format!("Failed to bring settings window to front: {}", e))?;
        window.set_focus().map_err(|e| format!("Failed to focus settings window: {}", e))?;
        return Ok(());
    }
    
    let window = WebviewWindowBuilder::new(
        &app,
        "settings",
        tauri::WebviewUrl::App("settings.html".into())
    )
    .title("设置")
    .inner_size(960.0, 540.0)
    .resizable(false)
    .decorations(false)
    .always_on_top(true)
    .center()
    .build()
    .map_err(|e| format!("Failed to create settings window: {}", e))?;

    register_webview_permission_handler(window.as_ref());
    
    window.set_focus().map_err(|e| format!("Failed to focus new settings window: {}", e))?;

    Ok(())
}

/// Tauri IPC 命令：更新镜像状态并通知前端
#[tauri::command]
async fn mirror_update_state(enabled: bool, app: tauri::AppHandle) -> Result<(), String> {
    MIRROR_STATE.store(enabled, Ordering::SeqCst);
    let _ = app.emit("mirror-changed", enabled);
    Ok(())
}

/// Tauri IPC 命令：获取当前镜像状态
#[tauri::command]
async fn mirror_fetch_state() -> Result<bool, String> {
    Ok(MIRROR_STATE.load(Ordering::SeqCst))
}

/// Tauri IPC 命令：获取应用版本号（编译时注入）
#[tauri::command]
fn app_fetch_version() -> String {
    env!("CARGO_PKG_VERSION").to_string()
}

/// 构建身份：编译期注入的版本号 + release tag
#[derive(Debug, Clone, Serialize, Deserialize)]
struct AppBuildInfo {
    version: String,
    tag: String,
    semver: String,
    prerelease: bool,
}

#[tauri::command]
fn app_fetch_build_info() -> AppBuildInfo {
    let version = env!("CARGO_PKG_VERSION").to_string();
    let tag = option_env!("VIEWSTAGE_BUILD_TAG")
        .unwrap_or("")
        .trim()
        .to_string();
    let tag = if tag.is_empty() {
        format!("v{}", version)
    } else {
        tag
    };
    let semver = version_strip_tag_prefix(&tag);
    let prerelease = version_has_prerelease(&semver);
    AppBuildInfo {
        version,
        tag,
        semver,
        prerelease,
    }
}

fn version_strip_tag_prefix(tag: &str) -> String {
    tag.trim().trim_start_matches(['v', 'V']).to_string()
}

fn version_has_prerelease(semver: &str) -> bool {
    if let Some((_, rest)) = semver.split_once('-') {
        return !rest.is_empty();
    }
    match semver.split('.').nth(2) {
        Some(patch) => patch.chars().any(|c| c.is_ascii_alphabetic()),
        None => false,
    }
}

/// Tauri IPC 命令：获取当前操作系统平台标识
#[tauri::command]
fn app_fetch_platform() -> String {
    #[cfg(target_os = "windows")]
    { "windows".to_string() }
    #[cfg(target_os = "linux")]
    { "linux".to_string() }
    #[cfg(target_os = "macos")]
    { "macos".to_string() }
    #[cfg(not(any(target_os = "windows", target_os = "linux", target_os = "macos")))]
    { "unknown".to_string() }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct GitHubAsset {
    name: String,
    browser_download_url: String,
    size: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct GitHubRelease {
    tag_name: String,
    name: Option<String>,
    html_url: String,
    body: Option<String>,
    assets: Vec<GitHubAsset>,
}

/// SECTL latest-tag API 响应（只声明实际读取的字段，其余 JSON 字段由 serde 忽略）
#[derive(Debug, Deserialize)]
struct SectlLatestTagResponse {
    success: bool,
    latest: Option<SectlLatestRelease>,
    tag: Option<String>,
    error_description: Option<String>,
}

#[derive(Debug, Deserialize)]
struct SectlLatestRelease {
    name: Option<String>,
    html_url: Option<String>,
}

/// 版本检测结果
#[derive(Debug, Clone, Serialize, Deserialize)]
struct UpdateCheckResult {
    has_update: bool,
    current_version: String,
    latest_version: String,
    release: Option<GitHubRelease>,
    current_release: Option<GitHubRelease>,
}

/// 解析语义化版本字符串为三元组，忽略前导 'v'
fn version_calc_parse(version: &str) -> Option<(u32, u32, u32)> {
    let version = version.trim_start_matches('v');
    let parts: Vec<&str> = version.split('.').collect();
    
    if parts.len() >= 3 {
        let major = parts[0].parse::<u32>().ok()?;
        let minor = parts[1].parse::<u32>().ok()?;
        let patch = parts[2].parse::<u32>().ok()?;
        return Some((major, minor, patch));
    }
    None
}

/// 比较两个版本号，判断 latest 是否比 current 更新
fn version_validate_newer(current: &str, latest: &str) -> bool {
    let current_ver = version_calc_parse(current);
    let latest_ver = version_calc_parse(latest);
    
    match (current_ver, latest_ver) {
        (Some(c), Some(l)) => l > c,
        _ => false,
    }
}

/// 校验 URL 是否为合法的 GitHub 域名，支持 gh-proxy.com / ghproxy.sectl.cn 等镜像前缀
fn url_validate_github(url: &str) -> Result<(), String> {
    let known_mirror_prefixes = [
        "https://gh-proxy.com/",
        "https://ghproxy.sectl.cn/",
    ];

    for prefix in &known_mirror_prefixes {
        if url.starts_with(prefix) {
            let original_url = url.strip_prefix(prefix).unwrap_or(url);
            let parsed = url::Url::parse(original_url).map_err(|e| format!("Invalid URL: {}", e))?;
            let host = parsed.host_str().unwrap_or("");
            let valid_domains = ["github.com", "www.github.com", "api.github.com"];
            if !valid_domains.contains(&host) {
                return Err(format!("Invalid GitHub URL: unexpected domain {}", host));
            }
            return Ok(());
        }
    }

    let parsed = url::Url::parse(url).map_err(|e| format!("Invalid URL: {}", e))?;
    
    let valid_domains = ["github.com", "www.github.com", "api.github.com"];
    let host = parsed.host_str().unwrap_or("");
    
    if !valid_domains.contains(&host) {
        return Err(format!("Invalid GitHub URL: unexpected domain {}", host));
    }
    
    Ok(())
}

/// Tauri IPC 命令：检查是否有新版本
///
/// 通过 SECTL API 获取最新 Tag 并与当前编译版本比较，
/// 有更新时再从 GitHub 拉取具体 Release 数据（已确认版本，非匿名探测）
#[tauri::command]
async fn update_fetch_check(channel: Option<String>) -> Result<UpdateCheckResult, String> {
    let current_version = env!("CARGO_PKG_VERSION");
    
    let client = reqwest::Client::builder()
        .user_agent("ViewStage")
        .timeout(std::time::Duration::from_secs(10))
        .https_only(true)
        .build()
        .map_err(|e| e.to_string())?;
    
    // 1. 通过 SECTL 获取最新 Tag
    let api_url = {
        let ch = channel.as_deref().unwrap_or("stable");
        if ch == "prerelease" {
            "https://appwrite.sectl.cn/api/software/latest-tag?projectSlug=ViewStage&channel=prerelease".to_string()
        } else {
            "https://appwrite.sectl.cn/api/software/latest-tag?projectSlug=ViewStage".to_string()
        }
    };
    let response = client
        .get(api_url)
        .send()
        .await
        .map_err(|e| format!("Network error: {}", e))?;
    
    if !response.status().is_success() {
        return Err(format!("SECTL API error: {}", response.status()));
    }
    
    let sectl: SectlLatestTagResponse = response
        .json()
        .await
        .map_err(|e| format!("Failed to parse SECTL response: {}", e))?;
    
    if !sectl.success {
        let desc = sectl.error_description.unwrap_or_default();
        return Err(format!("SECTL API error: {}", desc));
    }
    
    let latest_tag = sectl.tag.ok_or("Missing tag in SECTL response")?;
    if latest_tag.is_empty() {
        return Err("Invalid SECTL response: empty tag".to_string());
    }
    
    let latest_version = latest_tag.trim_start_matches('v');
    let has_update = version_validate_newer(current_version, latest_version);
    
    // 2. 有更新时获取该 Release 的详细数据（GitHub，已知版本）
    let release = if has_update {
        let github_url = format!(
            "https://api.github.com/repos/ospneam/ViewStage/releases/tags/{}",
            latest_tag
        );
        match client.get(&github_url).send().await {
            Ok(resp) if resp.status().is_success() => resp.json::<GitHubRelease>().await.ok(),
            _ => {
                // 降级：用 SECTL 数据构建最小 release
                let sectl_latest = sectl.latest.as_ref();
                Some(GitHubRelease {
                    tag_name: latest_tag.clone(),
                    name: sectl_latest.and_then(|l| l.name.clone()),
                    html_url: sectl_latest
                        .and_then(|l| l.html_url.clone())
                        .unwrap_or_default(),
                    body: None,
                    assets: vec![],
                })
            }
        }
    } else {
        None
    };
    
    // 3. 尝试获取当前版本的 Release 信息（GitHub，已知版本）
    let current_tag = format!("v{}", current_version);
    let current_release = match client
        .get(&format!(
            "https://api.github.com/repos/ospneam/ViewStage/releases/tags/{}",
            current_tag
        ))
        .send()
        .await
    {
        Ok(resp) if resp.status().is_success() => resp.json::<GitHubRelease>().await.ok(),
        _ => None,
    };
    
    Ok(UpdateCheckResult {
        has_update,
        current_version: current_version.to_string(),
        latest_version: latest_version.to_string(),
        release,
        current_release,
    })
}

/// 遥测 HTTP POST 请求（绕过 CORS）
#[tauri::command]
async fn telemetry_http_post(url: String, body: String) -> Result<String, String> {
    let client = reqwest::Client::builder()
        .user_agent("ViewStage")
        .timeout(std::time::Duration::from_secs(10))
        .build()
        .map_err(|e| e.to_string())?;

    let response = client
        .post(&url)
        .header("Content-Type", "application/json")
        .body(body)
        .send()
        .await
        .map_err(|e| format!("Network error: {}", e))?;

    let status = response.status();
    let text = response
        .text()
        .await
        .map_err(|e| format!("Failed to read response: {}", e))?;

    if !status.is_success() {
        log::warn!("Telemetry POST failed: status={}, body={}", status, text);
        return Err(format!("HTTP error: {} - {}", status, text));
    }

    Ok(text)
}

/// 遥测 HTTP GET 请求（绕过 CORS）
#[tauri::command]
async fn telemetry_http_get(url: String) -> Result<String, String> {
    let client = reqwest::Client::builder()
        .user_agent("ViewStage")
        .timeout(std::time::Duration::from_secs(5))
        .build()
        .map_err(|e| e.to_string())?;

    let response = client
        .get(&url)
        .send()
        .await
        .map_err(|e| format!("Network error: {}", e))?;

    if !response.status().is_success() {
        return Err(format!("HTTP error: {}", response.status()));
    }

    let text = response
        .text()
        .await
        .map_err(|e| format!("Failed to read response: {}", e))?;

    Ok(text)
}

/// 获取 CPU 和 GPU 信息
#[tauri::command]
async fn telemetry_fetch_cpu_gpu() -> Result<String, String> {
    let mut result = String::new();

    // 获取 CPU 信息
    let sys = sysinfo::System::new_all();
    let cpus = sys.cpus();
    if !cpus.is_empty() {
        let cpu_brand = cpus[0].brand().trim();
        if !cpu_brand.is_empty() {
            result.push_str(cpu_brand);
        }
    }

    // 获取 GPU 信息（Windows）
    #[cfg(windows)]
    {
        use std::process::Command;
        let output = Command::new("wmic")
            .args(["path", "win32_VideoController", "get", "name"])
            .output();

        if let Ok(output) = output {
            let stdout = String::from_utf8_lossy(&output.stdout);
            let lines: Vec<&str> = stdout.lines().collect();
            // 跳过第一行 "Name"，获取所有 GPU
            let gpus: Vec<&str> = lines
                .iter()
                .skip(1)
                .map(|l| l.trim())
                .filter(|l| !l.is_empty())
                .collect();

            if !gpus.is_empty() {
                if !result.is_empty() {
                    result.push_str(" | ");
                }
                result.push_str(&gpus.join(", "));
            }
        }
    }

    if result.is_empty() {
        result = "Unknown".to_string();
    }

    Ok(result)
}

/// 备份损坏的配置文件，文件名带时间戳
fn config_backup_corrupted(config_path: &std::path::Path) {
    let parent = config_path.parent().unwrap_or_else(|| std::path::Path::new("."));
    let timestamp = chrono::Local::now().format("%Y%m%d_%H%M%S");
    let backup_name = format!("config.json.corrupted_{}", timestamp);
    let backup_path = parent.join(&backup_name);
    if let Err(e) = std::fs::copy(config_path, &backup_path) {
        log::warn!("备份损坏的配置文件失败: {}", e);
    } else {
        log::info!("损坏的配置文件已备份到: {:?}", backup_path);
    }
}

/// 生成默认配置（各字段均设初始值）
fn config_fetch_default() -> serde_json::Value {
    // annotationBackend: 批注渲染后端，'webgpu'（默认）| 'canvas2d'（一键回退）。
    // 2026-12-14 起默认值由 canvas2d 切换为 webgpu：老用户 config.json 未写过此键时，
    // config_validate_and_merge 会按这里的默认值补齐 → webgpu（“无键 ≠ canvas2d”）；
    // 显式写过 'canvas2d' 的用户选择原样保留（Canvas2D 算法全量保留作回退）。
    serde_json::json!({
        "annotationBackend": "webgpu",
        "language": "zh-CN",
        "defaultCamera": "",
        "cameraWidth": 1280,
        "cameraHeight": 720,
        // 默认自动协商设备真正支持的最高分辨率；用户在设置里显式选档后置 false
        "cameraResolutionAuto": true,
        // 梯形校正渲染后端：false 默认零拷贝 CSS 合成，true 使用 WebGL 渲染
        "trapezoidWebGL": false,
        "frameRateMode": "adaptive",
        "defaultRotation": 0,
        "dprLimit": 2,
        "dprMin": 1,
        "dprMax": 4,
        "dprStep": 0.5,
        "penSizePresets": [2, 5, 10, 15, 21],
        "penColors": [
            {"r": 52, "g": 152, "b": 219},
            {"r": 46, "g": 204, "b": 113},
            {"r": 231, "g": 76, "b": 60},
            {"r": 243, "g": 156, "b": 18},
            {"r": 155, "g": 89, "b": 182},
            {"r": 26, "g": 188, "b": 156},
            {"r": 52, "g": 73, "b": 94},
            {"r": 233, "g": 30, "b": 99},
            {"r": 0, "g": 188, "b": 212},
            {"r": 139, "g": 195, "b": 74},
            {"r": 255, "g": 87, "b": 34},
            {"r": 103, "g": 58, "b": 183},
            {"r": 121, "g": 85, "b": 72},
            {"r": 0, "g": 0, "b": 0},
            {"r": 255, "g": 255, "b": 255}
        ],
        "autoClearCacheDays": 15,
        "lastCacheClearDate": "",
        // 2026-12 主题重构：三维度改为 mode + accent（旧 "theme" 键由 config_migrate_theme 迁移）
        "themeMode": "light",
        "themeAccent": "blue",
        "themeAccentCustom": "#3b82f6",
        "showToolbarText": false,
        "eraserSizePresets": [5, 15, 25, 38, 50],
        "penEffectMode": "limited",
        "penRealFeelEnabled": false,
        "momentumEnabled": true,
        "pinchMomentumEnabled": false,
        "momentumLevel": "normal",
        "developerMode": false,
        "penMinWidthRatio": 0.2,
        "blurEnabled": false,
        "pinchZoomV2": true,
        "pinchZoomV2Migrated": false
    })
}

/// JSON 值的类型名称（用于类型校验）
fn json_type_name(v: &serde_json::Value) -> &'static str {
    match v {
        serde_json::Value::Null => "null",
        serde_json::Value::Bool(_) => "bool",
        serde_json::Value::Number(_) => "number",
        serde_json::Value::String(_) => "string",
        serde_json::Value::Array(_) => "array",
        serde_json::Value::Object(_) => "object",
    }
}

/// 一次性迁移：捏合缩放 V2 从实验性开发者选项转为默认开启。
/// 必须在读取路径（fetch）与写入路径（save 应用传入设置之前）都执行，
/// 否则"首会话内显式关闭"会被下次启动的迁移覆盖
fn config_migrate_pinch_zoom_v2(config: &mut serde_json::Value) {
    if config.get("pinchZoomV2Migrated").and_then(|v| v.as_bool()) == Some(false) {
        if let Some(obj) = config.as_object_mut() {
            obj.insert("pinchZoomV2".to_string(), serde_json::Value::Bool(true));
            obj.insert("pinchZoomV2Migrated".to_string(), serde_json::Value::Bool(true));
        }
    }
}

// ==================== 主题配置迁移（2026-12 重构） ====================

/// 解析 `#RRGGBB` / `RRGGBB` 形式的颜色为 (r, g, b)，非法输入返回 None
fn theme_legacy_parse_hex(value: &str) -> Option<(u8, u8, u8)> {
    let mut chars = value.trim().trim_start_matches('#').chars();
    let mut rgb = [0u8; 3];
    for byte in rgb.iter_mut() {
        let mut pair = String::with_capacity(2);
        for _ in 0..2 {
            let c = chars.next()?;
            if !c.is_ascii_hexdigit() {
                return None;
            }
            pair.push(c);
        }
        *byte = u8::from_str_radix(&pair, 16).ok()?;
    }
    Some((rgb[0], rgb[1], rgb[2]))
}

/// WCAG 相对亮度（0 = 全黑，1 = 全白），用于判断旧主题画布底色是深还是浅
fn theme_legacy_luminance((r, g, b): (u8, u8, u8)) -> f64 {
    fn channel(c: u8) -> f64 {
        let c = c as f64 / 255.0;
        if c <= 0.03928 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
    }
    0.2126 * channel(r) + 0.7152 * channel(g) + 0.0722 * channel(b)
}

/// 从旧主题 CSS 中提取 `--color-brand-accent: #RRGGBB`。
/// 跳过 `--color-brand-accent-rgb` / `-light` 变体与非颜色值（如 var()）。
fn theme_legacy_find_accent(css: &str) -> Option<String> {
    const PROPERTY: &str = "--color-brand-accent";
    let mut rest = css;
    while let Some(idx) = rest.find(PROPERTY) {
        let after = &rest[idx + PROPERTY.len()..];
        if let Some(value) = after.trim_start().strip_prefix(':') {
            if let Some((r, g, b)) = theme_legacy_parse_hex(value.trim_start()) {
                return Some(format!("#{:02x}{:02x}{:02x}", r, g, b));
            }
        }
        rest = after;
    }
    None
}

/// 解析旧用户主题目录：拒绝路径遍历，且 canonicalize 后必须位于 themes_dir 之下
fn theme_legacy_resolve_dir(
    name: &str,
    themes_dir: &std::path::Path,
) -> Option<std::path::PathBuf> {
    if name.is_empty() || name.contains('/') || name.contains('\\') || name.contains("..") {
        return None;
    }
    let base = std::fs::canonicalize(themes_dir).ok()?;
    let dir = std::fs::canonicalize(base.join(name)).ok()?;
    if dir.starts_with(&base) { Some(dir) } else { None }
}

/// 旧 `theme`（主题包名）→ (themeMode, themeAccent, themeAccentCustom)。
///
/// 名字含 dark / simplify 的内置包直接映射；其它名字按用户主题目录尽力而为：
/// theme.json 的 canvasBgColor 相对亮度决定深浅，theme.css 的 --color-brand-accent
/// 决定自定义强调色。任何读取失败都回退 light / blue。只读，不删除用户主题目录。
fn theme_legacy_to_appearance(
    old: &str,
    themes_dir: &std::path::Path,
) -> (String, String, String) {
    let lowered = old.to_ascii_lowercase();
    if lowered.contains("dark") {
        return ("dark".to_string(), "blue".to_string(), "#3b82f6".to_string());
    }
    if lowered.contains("simplify") {
        return ("light".to_string(), "blue".to_string(), "#3b82f6".to_string());
    }

    let Some(theme_dir) = theme_legacy_resolve_dir(old, themes_dir) else {
        return ("light".to_string(), "blue".to_string(), "#3b82f6".to_string());
    };

    let mode = std::fs::read_to_string(theme_dir.join("theme.json"))
        .ok()
        .and_then(|content| serde_json::from_str::<serde_json::Value>(&content).ok())
        .and_then(|json| {
            json.get("canvasBgColor")
                .and_then(|v| v.as_str())
                .and_then(theme_legacy_parse_hex)
        })
        .map(|rgb| if theme_legacy_luminance(rgb) < 0.5 { "dark" } else { "light" })
        .unwrap_or("light");

    match std::fs::read_to_string(theme_dir.join("theme.css"))
        .ok()
        .and_then(|css| theme_legacy_find_accent(&css))
    {
        Some(hex) => (mode.to_string(), "custom".to_string(), hex),
        None => (mode.to_string(), "blue".to_string(), "#3b82f6".to_string()),
    }
}

/// 2026-12 主题重构：旧 `theme`（主题包名）→ themeMode + themeAccent(+themeAccentCustom)。
///
/// 必须在读取路径（settings_fetch_all）与写入路径（settings_save_all 叠加传入设置之前）
/// 都执行，否则"迁移前保存一次设置"会把旧键带回来。
/// 返回是否处理了旧键，调用方据此决定是否回写配置文件。
/// 迁移只读用户主题目录，绝不删除磁盘上的自定义主题。
fn config_migrate_theme(config: &mut serde_json::Value, themes_dir: &std::path::Path) -> bool {
    let old = match config.get("theme").and_then(|v| v.as_str()) {
        Some(s) => s.to_string(),
        None => return false,
    };

    let Some(obj) = config.as_object_mut() else { return false };

    if !obj.contains_key("themeMode") {
        let (mode, accent, custom) = theme_legacy_to_appearance(&old, themes_dir);
        obj.insert("themeMode".to_string(), serde_json::json!(mode));
        obj.insert("themeAccent".to_string(), serde_json::json!(accent));
        obj.insert("themeAccentCustom".to_string(), serde_json::json!(custom));
        log::info!("配置迁移: theme={} → themeMode={}, themeAccent={}", old, mode, accent);
    }
    obj.remove("theme");
    true
}

/// 校验并合并配置：类型不匹配的字段跳过现有值，保留默认值，并将字段名加入 recovered
fn config_validate_and_merge(
    existing: &serde_json::Value,
    defaults: &serde_json::Value,
    recovered: &mut Vec<String>,
) -> serde_json::Value {
    if let (Some(existing_obj), Some(defaults_obj)) = (existing.as_object(), defaults.as_object()) {
        let mut merged = serde_json::Map::new();
        
        for (key, value) in defaults_obj {
            merged.insert(key.clone(), value.clone());
        }
        
        for (key, value) in existing_obj {
            if let Some(default_val) = defaults_obj.get(key) {
                if json_type_name(value) == json_type_name(default_val) {
                    if !config_sanitize_value(key, value) {
                        log::warn!(
                            "配置项 '{}' 数值异常 ({}), 已恢复默认值",
                            key, value
                        );
                        recovered.push(key.clone());
                    } else {
                        merged.insert(key.clone(), value.clone());
                    }
                } else {
                    log::warn!(
                        "配置项 '{}' 类型异常 (期望 {}, 实际 {})，已恢复默认值",
                        key, json_type_name(default_val), json_type_name(value)
                    );
                    recovered.push(key.clone());
                }
            } else {
                merged.insert(key.clone(), value.clone());
            }
        }
        
        return serde_json::Value::Object(merged);
    }
    
    defaults.clone()
}

/// 对特定配置字段做数值范围检测。返回 true 表示数值在合理范围内，false 表示异常。
fn config_sanitize_value(key: &str, value: &serde_json::Value) -> bool {
    match key {
        "cameraWidth" | "cameraHeight" => {
            value.as_f64().is_some_and(|n| n >= 16.0 && n <= 7680.0)
        }
        "cameraResolutionAuto" => value.as_bool().is_some(),
        "trapezoidWebGL" => value.as_bool().is_some(),
        "trapezoidProfiles" => value.is_null() || value.is_object(),
        "dprLimit" | "dprMin" | "dprMax" => {
            value.as_f64().is_some_and(|n| n >= 0.5 && n <= 16.0)
        }
        "dprStep" => {
            value.as_f64().is_some_and(|n| n >= 0.1 && n <= 4.0)
        }
        "overlayDpr" => {
            value.as_f64().is_some_and(|n| n >= 0.25 && n <= 8.0)
        }
        // 惯性速率：只接受四档之一（映射在 gesture/momentum.js 的 MOMENTUM_FRICTION）
        "momentumLevel" => {
            matches!(value.as_str(), Some("slow") | Some("normal") | Some("fast") | Some("ultra"))
        }
        "defaultRotation" => {
            value.as_f64().is_some_and(|n| {
                let n = n as i64;
                n >= 0 && n <= 360
            })
        }
        "autoClearCacheDays" => {
            value.as_f64().is_some_and(|n| n >= 0.0 && n <= 3650.0)
        }
        "penMinWidthRatio" => {
            value.as_f64().is_some_and(|n| n >= 0.0 && n <= 1.0)
        }
        "penWidth" | "eraserSize" => {
            value.as_f64().is_some_and(|n| n >= 0.5 && n <= 500.0)
        }
        "maxScaleImage" => {
            value.as_f64().is_some_and(|n| n >= 1.0 && n <= 20.0)
        }
        "gestureFrameDelta" => {
            value.as_f64().is_some_and(|n| n >= 1.0 && n <= 500.0)
        }
        "penTailDuration" => {
            value.as_f64().is_some_and(|n| n >= 0.0 && n <= 2000.0)
        }
        "themeMode" => matches!(value.as_str(), Some("light" | "dark" | "system")),
        "themeAccent" => matches!(
            value.as_str(),
            Some("blue" | "green" | "orange" | "red" | "violet" | "cyan" | "pink" | "slate" | "custom")
        ),
        "themeAccentCustom" => value.as_str().is_some_and(|s| {
            s.len() == 7 && s.starts_with('#') && s[1..].chars().all(|c| c.is_ascii_hexdigit())
        }),
        _ => true,
    }
}

/// settings_fetch_all 命令的返回结构

/// settings_fetch_all 命令的返回结构
#[derive(Serialize)]
struct SettingsResult {
    settings: serde_json::Value,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    recovered: Vec<String>,
}

/// Tauri IPC 命令：读取配置文件，校验并合并后返回完整配置。
///
/// 配置文件不存在时返回默认配置；读取/解析失败时备份损坏文件并返回默认配置；
/// 字段类型异常时自动恢复为默认值并记录到 recovered 列表。
#[tauri::command]
async fn settings_fetch_all(app: tauri::AppHandle) -> Result<SettingsResult, String> {
    let paths = AppPaths::new(&app)?;
    let config_path = &paths.config_path;
    
    // 确保配置目录存在（首次启动或异常删除后防御）
    if !paths.config_dir.exists() {
        if let Err(e) = std::fs::create_dir_all(&paths.config_dir) {
            log::warn!("创建配置目录失败: {}", e);
        }
    }
    
    let default_config = config_fetch_default();
    
    if !config_path.exists() {
        log::info!("配置文件不存在，使用默认配置");
        return Ok(SettingsResult { settings: default_config, recovered: Vec::new() });
    }
    
    let config_content = match std::fs::read_to_string(&config_path) {
        Ok(c) => c,
        Err(e) => {
            log::warn!("读取配置文件失败: {}，使用默认配置", e);
            config_backup_corrupted(&config_path);
            return Ok(SettingsResult { settings: default_config, recovered: Vec::new() });
        }
    };
    
    let mut existing_config = match serde_json::from_str::<serde_json::Value>(&config_content) {
        Ok(v) => v,
        Err(e) => {
            log::warn!("解析配置文件失败: {}，使用默认配置", e);
            config_backup_corrupted(&config_path);
            return Ok(SettingsResult { settings: default_config, recovered: Vec::new() });
        }
    };
    
    let mut recovered: Vec<String> = Vec::new();
    // 一次性迁移：旧 theme（主题包名）→ themeMode/themeAccent/themeAccentCustom。
    // 必须在合并默认值之前执行；保存路径同样执行（见 settings_save_all）。
    let theme_migrated = config_migrate_theme(&mut existing_config, &paths.themes_dir);
    let mut merged_config = config_validate_and_merge(&existing_config, &default_config, &mut recovered);

    // 一次性迁移：旧配置中已固化的 pinchZoomV2:false 强制翻转为 true，
    // 用户之后仍可在 Canvas 设置页手动切回经典算法
    config_migrate_pinch_zoom_v2(&mut merged_config);
    
    if theme_migrated || merged_config != existing_config {
        let merged_str = serde_json::to_string_pretty(&merged_config)
            .map_err(|e| format!("序列化配置失败: {}", e))?;
        std::fs::write(&config_path, merged_str)
            .map_err(|e| format!("保存配置失败: {}", e))?;
    }
    
    if !recovered.is_empty() {
        let timestamp = chrono::Local::now().format("%Y%m%d_%H%M%S");
        let backup_name = format!("config.json.before_recovery_{}", timestamp);
        if let Some(parent_dir) = config_path.parent() {
            let backup_path = parent_dir.join(&backup_name);
            let _ = std::fs::write(&backup_path, &config_content);
            log::info!("恢复前的配置已备份到: {:?}", backup_path);
        } else {
            log::warn!("配置路径无父目录，跳过备份: {:?}", config_path);
        }
    }
    
    Ok(SettingsResult { settings: merged_config, recovered })
}

/// 将传入的 settings 合并到默认配置中（无类型校验，用于文件损坏的紧急恢复）
fn config_apply_settings_to_defaults(defaults: &serde_json::Value, settings: &serde_json::Value) -> serde_json::Value {
    let mut merged = defaults.clone();
    if let Some(obj) = merged.as_object_mut() {
        if let Some(new_obj) = settings.as_object() {
            for (key, value) in new_obj {
                obj.insert(key.clone(), value.clone());
            }
        }
    }
    merged
}

/// Tauri IPC 命令：增量保存配置（用原子写入避免文件损坏）
///
/// 现有配置与传入设置按 key 合并，先写临时文件再 rename 实现原子替换。
/// 写入前校验传入值类型，类型不匹配的字段将被跳过。
/// 配置文件损坏时备份并回退默认配置。
#[tauri::command]
async fn settings_save_all(app: tauri::AppHandle, settings: serde_json::Value) -> Result<(), String> {
    let paths = AppPaths::new(&app)?;
    
    if !paths.config_dir.exists() {
        std::fs::create_dir_all(&paths.config_dir).map_err(|e| e.to_string())?;
    }
    
    let config_path = &paths.config_path;
    let temp_path = config_path.with_extension("json.tmp");
    
    let default_config = config_fetch_default();
    
    let existing_settings: serde_json::Value = match std::fs::read_to_string(&config_path) {
        Ok(content) => {
            match serde_json::from_str::<serde_json::Value>(&content) {
                Ok(mut existing) => {
                    // 先对存量配置执行一次性迁移，再叠加传入设置：
                    // - 主题迁移必须在这里做，否则传入设置会把旧 theme 键带回来
                    // - 保证"首会话内显式关闭 V2"不会被迁移覆盖
                    config_migrate_theme(&mut existing, &paths.themes_dir);
                    config_migrate_pinch_zoom_v2(&mut existing);
                    if let Some(obj) = existing.as_object_mut() {
                        if let Some(new_obj) = settings.as_object() {
                            for (key, value) in new_obj {
                                if let Some(default_val) = default_config.get(key) {
                                    if json_type_name(value) == json_type_name(default_val) {
                                        obj.insert(key.clone(), value.clone());
                                    } else {
                                        log::warn!(
                                            "保存配置时跳过字段 '{}'：类型不匹配 (期望 {}, 实际 {})",
                                            key, json_type_name(default_val), json_type_name(value)
                                        );
                                    }
                                } else {
                                    obj.insert(key.clone(), value.clone());
                                }
                            }
                        }
                    }
                    existing
                }
                Err(e) => {
                    log::warn!("保存时解析配置文件失败: {}，使用默认配置", e);
                    config_backup_corrupted(&config_path);
                    return write_atomic(&temp_path, &config_path, &config_apply_settings_to_defaults(&default_config, &settings));
                }
            }
        }
        Err(e) => {
            if config_path.exists() {
                log::warn!("保存时读取配置文件失败: {}，使用默认配置", e);
                config_backup_corrupted(&config_path);
            }
            return write_atomic(&temp_path, &config_path, &config_apply_settings_to_defaults(&default_config, &settings));
        }
    };
    
    write_atomic(&temp_path, &config_path, &existing_settings)
}

/// 原子写入 JSON 到文件（临时文件 + rename）
fn write_atomic(temp_path: &std::path::Path, config_path: &std::path::Path, value: &serde_json::Value) -> Result<(), String> {
    let config_str = serde_json::to_string_pretty(value).map_err(|e| e.to_string())?;
    std::fs::write(&temp_path, &config_str).map_err(|e| e.to_string())?;
    std::fs::rename(&temp_path, &config_path).map_err(|e| {
        let _ = std::fs::remove_file(&temp_path);
        format!("Failed to rename config file: {}", e)
    })?;
    Ok(())
}

/// 重启当前应用
fn app_restart(app: &tauri::AppHandle) {
    app.restart();
}

/// Tauri IPC 命令：删除整个配置目录后重启应用
#[tauri::command]
async fn settings_delete_all(app: tauri::AppHandle) -> Result<(), String> {
    let paths = AppPaths::new(&app)?;
    
    if paths.config_dir.exists() {
        std::fs::remove_dir_all(&paths.config_dir).map_err(|e| e.to_string())?;
        
        if paths.config_dir.exists() {
            return Err("配置目录删除失败".to_string());
        }
    }
    
    app_restart(&app);
    
    Ok(())
}

/// Tauri IPC 命令：重启应用进程
#[tauri::command]
async fn app_restart_process(app: tauri::AppHandle) -> Result<(), String> {
    app_restart(&app);
    
    Ok(())
}

/// Tauri IPC 命令：取消正在进行的更新下载
// 注：原 update_download_cancel 命令已移除（前端无调用方，见上方标志说明）

/// 通过 SECTL 分发接口下载文件
///
/// 调用 /api/software/download 获取 302 跳转，然后下载目标文件。
async fn download_from_sectl(
    app: &tauri::AppHandle,
    file_path: &std::path::Path,
    tag: &str,
    file_name: &str,
) -> Result<(), String> {
    let client = reqwest::Client::builder()
        .user_agent("ViewStage")
        .timeout(std::time::Duration::from_secs(300))
        .https_only(true)
        .redirect(reqwest::redirect::Policy::none())
        .build()
        .map_err(|e| format!("Failed to build client: {}", e))?;

    let params = [
        ("projectSlug", "ViewStage"),
        ("tag", tag),
        ("fileName", file_name),
        ("source", "server"),
    ];
    let sectl_url = url::Url::parse_with_params(
        "https://appwrite.sectl.cn/api/software/download",
        &params,
    )
    .map_err(|e| format!("Failed to build SECTL URL: {}", e))?
    .to_string();
    log::info!("SECTL 下载请求: {}", sectl_url);

    let response = client
        .get(&sectl_url)
        .send()
        .await
        .map_err(|e| format!("SECTL request failed: {}", e))?;

    let status = response.status();

    if !status.is_success() && status != reqwest::StatusCode::FOUND
        && status != reqwest::StatusCode::MOVED_PERMANENTLY
    {
        let body = response.text().await.unwrap_or_default();
        return Err(format!("SECTL download failed (HTTP {}): {}", status, body));
    }

    let dl_url = if status == reqwest::StatusCode::FOUND
        || status == reqwest::StatusCode::MOVED_PERMANENTLY
    {
        let location = response
            .headers()
            .get(reqwest::header::LOCATION)
            .and_then(|v| v.to_str().ok())
            .ok_or_else(|| "SECTL 302 missing Location header".to_string())?
            .to_string();
        log::info!("SECTL 重定向到: {}", location);
        location
    } else {
        log::info!("SECTL 直接返回文件内容 (HTTP {})", status);
        sectl_url.clone()
    };

    let dl_response = if dl_url == sectl_url {
        response
    } else {
        let download_client = reqwest::Client::builder()
            .user_agent("ViewStage")
            .timeout(std::time::Duration::from_secs(300))
            .build()
            .map_err(|e| format!("Failed to build download client: {}", e))?;
        download_client
            .get(&dl_url)
            .send()
            .await
            .map_err(|e| format!("SECTL redirect download failed: {}", e))?
    };

    if !dl_response.status().is_success() {
        return Err(format!(
            "SECTL download HTTP {}",
            dl_response.status()
        ));
    }

    let total_size = dl_response.content_length().unwrap_or(0);
    let mut file = std::fs::File::create(file_path)
        .map_err(|e| format!("Failed to create file: {}", e))?;

    let mut downloaded: u64 = 0;
    let mut stream = dl_response.bytes_stream();
    use futures_util::stream::StreamExt;
    let mut last_reported: u32 = 0;

    while let Some(chunk) = stream.next().await {
        let data = chunk.map_err(|e| format!("Read chunk error: {}", e))?;
        file.write_all(&data)
            .map_err(|e| format!("Write file error: {}", e))?;
        downloaded += data.len() as u64;
        if total_size > 0 {
            let pct = (downloaded as f64 / total_size as f64 * 100.0) as u32;
            if pct != last_reported {
                last_reported = pct;
                let _ = app.emit("update-download-progress", pct);
            }
        }
    }

    if total_size == 0 || last_reported < 100 {
        let _ = app.emit("update-download-progress", 100);
    }

    file.flush().map_err(|e| format!("Flush file error: {}", e))?;
    log::info!("SECTL 下载完成: {:?}", file_path);
    Ok(())
}

/// Tauri IPC 命令：下载更新文件
///
/// 优先使用 SECTL 分发接口下载，失败时回退到 GitHub 镜像加速。
#[tauri::command]
async fn update_download_file(
    app: tauri::AppHandle,
    url: String,
    file_name: String,
    mirror_url: Option<String>,
    version_tag: Option<String>,
) -> Result<String, String> {
    // （原 DOWNLOAD_CANCELLED 复位：取消机制已随死代码一并移除）
    log::info!("开始下载更新，文件: {}, 镜像: {:?}", file_name, mirror_url);

    let paths = AppPaths::new(&app)?;
    let updates_dir = &paths.updates_dir;
    std::fs::create_dir_all(updates_dir)
        .map_err(|e| format!("Failed to create updates dir: {}", e))?;

    let file_path = updates_dir.join(&file_name);
    log::info!("保存路径: {:?}", file_path);

    // 1. 尝试 SECTL 分发下载
    if let Some(tag) = &version_tag {
        match download_from_sectl(&app, &file_path, tag, &file_name).await {
            Ok(()) => return Ok(file_path.to_string_lossy().to_string()),
            Err(e) => {
                log::warn!("SECTL 下载失败，回退到 GitHub: {}", e);
            }
        }
    }

    // 2. 回退：GitHub 镜像加速
    log::info!("使用 GitHub 镜像回退下载: {}", file_name);
    url_validate_github(&url)?;

    let use_mirror = mirror_url.as_ref().map_or(false, |m| !m.is_empty());
    let fallback_urls: Vec<String> = if use_mirror {
        let mirror = mirror_url.as_ref().unwrap();
        let proxy_url = format!("{}/{}", mirror.trim_end_matches('/'), &url);
        log::info!("镜像 URL: {}", proxy_url);
        vec![proxy_url, url]
    } else {
        log::info!("使用原始地址下载: {}", url);
        vec![url]
    };

    let client = reqwest::Client::builder()
        .user_agent("ViewStage")
        .timeout(std::time::Duration::from_secs(300))
        .build()
        .map_err(|e| {
            log::error!("创建 HTTP 客户端失败: {}", e);
            e.to_string()
        })?;

    // 逐个尝试 URL，直到成功或全部失败
    let mut last_error = String::new();
    let mut succeeded = false;

    for (attempt_idx, download_url) in fallback_urls.iter().enumerate() {
        if attempt_idx > 0 {
            log::info!("镜像下载失败，尝试回退到原始地址: {}", download_url);
            app.emit("update-download-progress", 0).unwrap_or(());
        }

        log::info!("正在发起下载请求...");
        let response = match client.get(download_url).send().await {
            Ok(r) if r.status().is_success() => r,
            Ok(r) => {
                let status = r.status();
                let msg = format!("Download error: {} (HTTP {})", download_url, status);
                log::error!("{}", msg);
                last_error = msg;
                continue;
            }
            Err(e) => {
                let msg = format!("Network error for {}: {}", download_url, e);
                log::error!("{}", msg);
                last_error = msg;
                continue;
            }
        };

        let total_size = response.content_length().unwrap_or(0);
        log::info!("文件大小: {} bytes ({:.2} MB)", total_size, total_size as f64 / 1024.0 / 1024.0);

        let mut file = std::fs::File::create(&file_path)
            .map_err(|e| {
                log::error!("创建文件失败: {}", e);
                format!("Failed to create file: {}", e)
            })?;

        let mut downloaded: u64 = 0;
        let mut stream = response.bytes_stream();
        use futures_util::stream::StreamExt;

        let mut last_reported_progress: u32 = 0;

        log::info!("开始接收数据...");
        let mut stream_error = None;
        while let Some(chunk) = stream.next().await {
            match chunk {
                Ok(data) => {
                    if let Err(e) = file.write_all(&data) {
                        log::error!("写入文件失败: {}", e);
                        stream_error = Some(format!("Failed to write file: {}", e));
                        break;
                    }
                    downloaded += data.len() as u64;

                    if total_size > 0 {
                        let progress = (downloaded as f64 / total_size as f64) * 100.0;
                        let current_progress = progress as u32;
                        if current_progress != last_reported_progress {
                            last_reported_progress = current_progress;
                            log::debug!("下载进度: {}%", current_progress);
                            app.emit("update-download-progress", current_progress).unwrap_or(());
                        }
                    }
                }
                Err(e) => {
                    log::error!("读取数据块失败: {}", e);
                    stream_error = Some(format!("Failed to read chunk: {}", e));
                    break;
                }
            }
        }

        if let Some(err) = stream_error {
            last_error = err;
            let _ = std::fs::remove_file(&file_path);
            continue;
        }

        // 确保最终到达 100%
        if total_size == 0 || last_reported_progress < 100 {
            app.emit("update-download-progress", 100).unwrap_or(());
        }

        file.flush().map_err(|e| {
            log::error!("刷新文件失败: {}", e);
            format!("Failed to flush file: {}", e)
        })?;

        log::info!("下载完成，已保存到: {:?}", file_path);
        succeeded = true;
        break;
    }

    if succeeded {
        Ok(file_path.to_string_lossy().to_string())
    } else {
        Err(last_error)
    }
}

/// Tauri IPC 命令：启动已下载的更新安装包并退出应用
///
/// 启动安装程序后自动退出当前应用，由安装程序接管后续流程
#[tauri::command]
async fn update_install_release(app: tauri::AppHandle, file_path: String) -> Result<(), String> {
    let path = std::path::Path::new(&file_path);
    if !path.exists() {
        log::error!("安装文件不存在: {}", file_path);
        return Err(format!("安装文件不存在: {}", file_path));
    }

    log::info!("启动安装程序: {:?}", path);

    #[cfg(target_os = "windows")]
    {
        let exe_path = path.to_string_lossy().to_string();
        std::process::Command::new("cmd")
            .arg("/c")
            .arg("start")
            .arg("")
            .arg(&exe_path)
            .spawn()
            .map_err(|e| {
                log::error!("启动安装程序失败: {}", e);
                format!("启动安装程序失败: {}", e)
            })?;
    }

    #[cfg(not(target_os = "windows"))]
    {
        std::process::Command::new("open")
            .arg(path)
            .spawn()
            .map_err(|e| {
                log::error!("启动安装程序失败: {}", e);
                format!("启动安装程序失败: {}", e)
            })?;
    }

    // 延迟退出以确保 IPC 响应返回前端
    let app_clone = app.clone();
    tokio::spawn(async move {
        tokio::time::sleep(std::time::Duration::from_millis(500)).await;
        app_clone.exit(0);
    });

    Ok(())
}

/// Tauri IPC 命令：隐藏启动画面，显示并聚焦主窗口
#[tauri::command]
async fn window_hide_splashscreen(app: tauri::AppHandle) -> Result<(), String> {
    if let Some(splashscreen) = app.get_webview_window("splashscreen") {
        let _ = splashscreen.close();
    }
    if let Some(main_window) = app.get_webview_window("main") {
        let _ = main_window.show();
        let _ = main_window.set_focus();
    }
    Ok(())
}

/// Tauri IPC 命令：完成 OOBE 引导后重启应用
#[tauri::command]
async fn oobe_submit_complete(app: tauri::AppHandle) -> Result<(), String> {
    OOBE_ACTIVE.store(false, Ordering::SeqCst);
    
    app_restart(&app);
    
    Ok(())
}

/// Tauri IPC 命令：检测 OOBE 是否处于激活状态
#[tauri::command]
fn oobe_check_active() -> bool {
    OOBE_ACTIVE.load(Ordering::SeqCst)
}

/// Tauri IPC 命令：标记前端主脚本已加载完成
#[tauri::command]
fn main_signal_loaded() {
    MAIN_SCRIPT_LOADED.store(true, Ordering::SeqCst);
}

/// Tauri IPC 命令：查询前端主脚本是否已加载完成
#[tauri::command]
fn main_check_loaded() -> bool {
    MAIN_SCRIPT_LOADED.load(Ordering::SeqCst)
}

/// Tauri IPC 命令：退出应用进程
#[tauri::command]
fn app_submit_exit() {
    std::process::exit(0);
}

// ==================== 设备信息检测 ====================

/// 聚合的设备信息，包含 Windows 版本、CPU、GPU、内存、磁盘、触屏等
#[derive(Debug, Clone, Serialize)]
pub struct DeviceInfo {
    pub windows_version: String,
    pub windows_build: u32,
    pub windows_display_version: String,
    pub cpu_name: String,
    pub cpu_cores: usize,
    pub cpu_arch: String,
    pub gpu_name: String,
    pub gpu_driver_version: String,
    pub gpu_driver_date: String,
    pub gpu_dedicated_memory_mb: u64,
    pub total_ram_mb: u64,
    pub system_type: String,
    pub disk_total_gb: u64,
    pub disk_type: String,
    pub has_touchscreen: bool,
}

/// Tauri IPC 命令：检测设备信息并写入 device.json
#[tauri::command]
async fn device_detect_all(app: tauri::AppHandle) -> Result<DeviceInfo, String> {
    let device_info = device_collect_info();
    let paths = AppPaths::new(&app)?;

    if !paths.config_dir.exists() {
        std::fs::create_dir_all(&paths.config_dir).map_err(|e| e.to_string())?;
    }

    let json = serde_json::to_string_pretty(&device_info).map_err(|e| e.to_string())?;
    std::fs::write(&paths.device_path, &json).map_err(|e| format!("保存设备信息失败: {}", e))?;

    log::info!("设备信息已保存到: {:?}", paths.device_path);

    Ok(device_info)
}

/// Tauri IPC 命令：读取或生成本机设备 UUID，持久化到 identity.json
/// 确保设备重置（清空 localStorage / 重装）后 UUID 不变
#[tauri::command]
fn get_device_uuid(app: tauri::AppHandle) -> Result<String, String> {
    let paths = AppPaths::new(&app)?;

    if paths.identity_path.exists() {
        if let Ok(content) = std::fs::read_to_string(&paths.identity_path) {
            if let Ok(val) = serde_json::from_str::<serde_json::Value>(&content) {
                if let Some(uuid) = val.get("device_uuid").and_then(|v| v.as_str()) {
                    if !uuid.is_empty() {
                        return Ok(uuid.to_string());
                    }
                }
            }
        }
    }

    let uuid = uuid::Uuid::new_v4().to_string();
    let data = serde_json::json!({ "device_uuid": uuid });

    if let Some(parent) = paths.identity_path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    std::fs::write(&paths.identity_path, serde_json::to_string_pretty(&data).map_err(|e| e.to_string())?)
        .map_err(|e| format!("保存设备身份失败: {}", e))?;

    log::info!("设备 UUID 已生成/读取: {}", uuid);
    Ok(uuid)
}

/// 聚合所有子检测函数的设备信息
fn device_collect_info() -> DeviceInfo {
    let (win_ver, win_build, win_display) = device_detect_windows_version();
    let (cpu_name, cpu_cores, cpu_arch) = device_detect_cpu();
    let (gpu_name, gpu_driver, gpu_driver_date, gpu_mem) = device_detect_gpu();
    let (total_ram_mb, system_type) = device_detect_system();
    let (disk_total_gb, disk_type) = device_detect_disk();
    let has_touchscreen = device_detect_touchscreen();

    DeviceInfo {
        windows_version: win_ver,
        windows_build: win_build,
        windows_display_version: win_display,
        cpu_name,
        cpu_cores,
        cpu_arch,
        gpu_name,
        gpu_driver_version: gpu_driver,
        gpu_driver_date: gpu_driver_date,
        gpu_dedicated_memory_mb: gpu_mem,
        total_ram_mb,
        system_type,
        disk_total_gb,
        disk_type,
        has_touchscreen,
    }
}

/// 检测操作系统版本信息，跨平台返回 (名称, 构建号, 显示版本)
fn device_detect_windows_version() -> (String, u32, String) {
    #[cfg(target_os = "windows")]
    {
        use winreg::RegKey;
        use winreg::enums::*;

        if let Ok(hklm) = RegKey::predef(HKEY_LOCAL_MACHINE).open_subkey(r"SOFTWARE\Microsoft\Windows NT\CurrentVersion") {
            let product_name: String = hklm.get_value("ProductName").unwrap_or_else(|_| "Windows".to_string());
            let current_build: String = hklm.get_value("CurrentBuild").unwrap_or_else(|_| "0".to_string());
            let display_version: String = hklm.get_value("DisplayVersion").unwrap_or_default();
            let release_id: String = hklm.get_value("ReleaseId").unwrap_or_default();
            let _edition_id: String = hklm.get_value("EditionID").unwrap_or_default();

            let build_number: u32 = current_build.parse().unwrap_or(0);
            let version_str = if !display_version.is_empty() {
                format!("{} {} (Build {})", product_name.trim(), display_version, current_build)
            } else if !release_id.is_empty() {
                format!("{} {} (Build {})", product_name.trim(), release_id, current_build)
            } else {
                format!("{} (Build {})", product_name.trim(), current_build)
            };

            return (version_str, build_number, display_version);
        }
    }

    #[cfg(target_os = "linux")]
    {
        let name = std::fs::read_to_string("/etc/os-release")
            .ok()
            .and_then(|content| {
                for line in content.lines() {
                    if line.starts_with("PRETTY_NAME=") {
                        let val = line.trim_start_matches("PRETTY_NAME=");
                        let trimmed = val.trim_matches('"').trim().to_string();
                        return Some(trimmed);
                    }
                }
                None
            })
            .unwrap_or_else(|| "Linux".to_string());

        let kernel = std::fs::read_to_string("/proc/version")
            .ok()
            .and_then(|content| {
                content.split_whitespace().nth(2).map(|s| s.to_string())
            })
            .unwrap_or_default();

        let build: u32 = kernel.split('.').next().and_then(|s| s.parse().ok()).unwrap_or(0);
        return (name, build, kernel);
    }

    #[cfg(not(target_os = "linux"))]
    {
        ("Unknown".to_string(), 0, String::new())
    }
}

/// 检测 CPU 型号、逻辑核心数、架构
fn device_detect_cpu() -> (String, usize, String) {
    let cpu_name: String;

    #[cfg(target_os = "windows")]
    {
        use winreg::RegKey;
        use winreg::enums::*;

        if let Ok(hklm) = RegKey::predef(HKEY_LOCAL_MACHINE).open_subkey(r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") {
            cpu_name = hklm.get_value("ProcessorNameString").unwrap_or_else(|_| "Unknown".to_string());
        } else {
            cpu_name = "Unknown".to_string();
        }
    }

    #[cfg(target_os = "linux")]
    {
        cpu_name = std::fs::read_to_string("/proc/cpuinfo")
            .ok()
            .and_then(|content| {
                for line in content.lines() {
                    if line.starts_with("model name") {
                        return line.split(':').nth(1).map(|s| s.trim().to_string());
                    }
                }
                None
            })
            .unwrap_or_else(|| "Unknown".to_string());
    }

    #[cfg(not(any(target_os = "windows", target_os = "linux")))]
    {
        cpu_name = "Unknown".to_string();
    }

    let cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);

    let arch = if cfg!(target_arch = "x86_64") { "x64".to_string() }
               else if cfg!(target_arch = "x86") { "x86".to_string() }
               else if cfg!(target_arch = "aarch64") { "ARM64".to_string() }
               else { "Unknown".to_string() };

    (cpu_name.trim().to_string(), cores, arch)
}

/// 检测 GPU 名称、驱动版本、驱动日期、显存大小（MB）
fn device_detect_gpu() -> (String, String, String, u64) {
    #[cfg(target_os = "windows")]
    {
        let output = std::process::Command::new("powershell")
            .args([
                "-NoProfile", "-NonInteractive", "-Command",
                "Get-CimInstance -ClassName Win32_VideoController | Select-Object -First 1 Name, DriverVersion, DriverDate, AdapterRAM | ConvertTo-Json -Compress"
            ])
            .creation_flags(CREATE_NO_WINDOW)
            .output();

        if let Ok(output) = output {
            if output.status.success() {
                let stdout = String::from_utf8_lossy(&output.stdout);
                if let Ok(json) = serde_json::from_str::<serde_json::Value>(&stdout) {
                    let name = json.get("Name").and_then(|v| v.as_str()).unwrap_or("Unknown").to_string();
                    let driver = json.get("DriverVersion").and_then(|v| v.as_str()).unwrap_or_default().to_string();
                    let driver_date = json.get("DriverDate").and_then(|v| v.as_str()).unwrap_or_default().to_string();
                    let ram = json.get("AdapterRAM").and_then(|v| v.as_u64()).unwrap_or(0);
                    return (name, driver, driver_date, ram / (1024 * 1024));
                }
            }
        }
    }

    #[cfg(target_os = "linux")]
    {
        if let Ok(output) = std::process::Command::new("lspci")
            .args(["-mm"])
            .output()
        {
            let stdout = String::from_utf8_lossy(&output.stdout);
            for line in stdout.lines() {
                if line.contains("VGA") || line.contains("3D") || line.contains("Display") {
                    let parts: Vec<&str> = line.split('"').collect();
                    if parts.len() >= 3 {
                        let name = parts[1].trim().to_string();
                        if !name.is_empty() {
                            // Try to get VRAM from sysfs
                            let vram = std::fs::read_to_string("/sys/class/drm/card0/device/mem_info_vram_total")
                                .ok()
                                .and_then(|s| s.trim().parse::<u64>().ok())
                                .map(|b| b / (1024 * 1024))
                                .unwrap_or(0);
                            return (name, String::new(), String::new(), vram);
                        }
                    }
                }
            }
        }

        // Fallback: read from /sys/class/drm
        if let Ok(entries) = std::fs::read_dir("/sys/class/drm") {
            for entry in entries.flatten() {
                let name = entry.file_name().to_string_lossy().to_string();
                if name.starts_with("card") && !name.contains('-') {
                    let device_path = entry.path().join("device");
                    let gpu_name = std::fs::read_to_string(device_path.join("uevent"))
                        .ok()
                        .and_then(|c| {
                            for l in c.lines() {
                                if l.starts_with("DRIVER=") {
                                    return l.split('=').nth(1).map(|s| s.to_string());
                                }
                            }
                            None
                        })
                        .unwrap_or_else(|| "Unknown".to_string());
                    return (gpu_name, String::new(), String::new(), 0);
                }
            }
        }
    }

    ("Unknown".to_string(), String::new(), String::new(), 0)
}

/// 检测总物理内存（MB）和系统类型（Desktop/Laptop/Tablet 等）
fn device_detect_system() -> (u64, String) {
    #[cfg(target_os = "windows")]
    {
        let output = std::process::Command::new("powershell")
            .args([
                "-NoProfile", "-NonInteractive", "-Command",
                "Get-CimInstance -ClassName Win32_ComputerSystem | Select-Object TotalPhysicalMemory, PCSystemType | ConvertTo-Json -Compress"
            ])
            .creation_flags(CREATE_NO_WINDOW)
            .output();

        if let Ok(output) = output {
            if output.status.success() {
                let stdout = String::from_utf8_lossy(&output.stdout);
                if let Ok(json) = serde_json::from_str::<serde_json::Value>(&stdout) {
                    let ram = json.get("TotalPhysicalMemory").and_then(|v| v.as_u64()).unwrap_or(0);
                    let sys_type = json.get("PCSystemType").and_then(|v| v.as_u64()).unwrap_or(0);
                    let type_str = match sys_type {
                        1 => "Desktop".to_string(),
                        2 => "Laptop".to_string(),
                        3 => "Workstation".to_string(),
                        4 => "Enterprise Server".to_string(),
                        5 => "Tablet".to_string(),
                        _ => "Unknown".to_string(),
                    };
                    return (ram / (1024 * 1024), type_str);
                }
            }
        }
    }

    #[cfg(target_os = "linux")]
    {
        // Read total RAM from /proc/meminfo
        let total_ram_mb = std::fs::read_to_string("/proc/meminfo")
            .ok()
            .and_then(|content| {
                for line in content.lines() {
                    if line.starts_with("MemTotal:") {
                        let parts: Vec<&str> = line.split_whitespace().collect();
                        if parts.len() >= 2 {
                            return parts[1].parse::<u64>().ok().map(|kb| kb / 1024);
                        }
                    }
                }
                None
            })
            .unwrap_or(0);

        // Detect system type from DMI chassis type
        let system_type = std::fs::read_to_string("/sys/class/dmi/id/chassis_type")
            .ok()
            .and_then(|content| {
                match content.trim() {
                    "3" | "4" | "5" | "6" | "7" | "15" | "16" => Some("Desktop"),
                    "8" | "9" | "10" | "11" | "12" => Some("Laptop"),
                    "14" => Some("Notebook"),
                    "17" | "19" | "29" | "30" => Some("Tablet"),
                    "21" | "22" | "23" => Some("Server"),
                    _ => None,
                }
            })
            .map(|s| s.to_string())
            .unwrap_or_else(|| "Unknown".to_string());

        return (total_ram_mb, system_type);
    }

    #[cfg(not(target_os = "linux"))]
    {
        (0, "Unknown".to_string())
    }
}

/// 检测系统盘总容量（GB）和类型（SSD/HDD）
fn device_detect_disk() -> (u64, String) {
    #[cfg(target_os = "windows")]
    {
        let disk_size = {
            let output = std::process::Command::new("powershell")
                .args([
                    "-NoProfile", "-NonInteractive", "-Command",
                    "Get-CimInstance -ClassName Win32_LogicalDisk -Filter \"DriveType=3\" | Select-Object -First 1 Size | ConvertTo-Json -Compress"
                ])
                .creation_flags(CREATE_NO_WINDOW)
                .output();

            match output {
                Ok(o) if o.status.success() => {
                    let stdout = String::from_utf8_lossy(&o.stdout);
                    serde_json::from_str::<serde_json::Value>(&stdout)
                        .ok()
                        .and_then(|v| v.get("Size").and_then(|s| s.as_u64()))
                        .unwrap_or(0)
                }
                _ => 0,
            }
        };

        let disk_type = if disk_size > 0 {
            let output = std::process::Command::new("powershell")
                .args([
                    "-NoProfile", "-NonInteractive", "-Command",
                    "Get-CimInstance -ClassName Win32_DiskDrive | Select-Object -First 1 @{N='RPM';E={if ($_.RotationsPerMinute -eq $null -or $_.RotationsPerMinute -eq 0) {'SSD'} else {'HDD'}}} | ConvertTo-Json -Compress"
                ])
                .creation_flags(CREATE_NO_WINDOW)
                .output();

            match output {
                Ok(o) if o.status.success() => {
                    let stdout = String::from_utf8_lossy(&o.stdout);
                    match serde_json::from_str::<serde_json::Value>(&stdout) {
                        Ok(ref v) => v.get("RPM")
                            .and_then(|m| m.as_str())
                            .unwrap_or("Unknown")
                            .to_string(),
                        Err(_) => "Unknown".to_string(),
                    }
                }
                _ => "Unknown".to_string(),
            }
        } else {
            "Unknown".to_string()
        };

        return (disk_size / (1024 * 1024 * 1024), disk_type);
    }

    #[cfg(target_os = "linux")]
    {
        // Get total disk size for root filesystem using df
        let disk_size_gb = std::process::Command::new("df")
            .args(["-B1", "--output=size", "/"])
            .output()
            .ok()
            .and_then(|output| {
                if output.status.success() {
                    let stdout = String::from_utf8_lossy(&output.stdout);
                    stdout.lines().nth(1)
                        .and_then(|line| line.trim().parse::<u64>().ok())
                        .map(|bytes| bytes / (1024 * 1024 * 1024))
                } else {
                    None
                }
            })
            .unwrap_or(0);

        // Detect disk type (SSD/HDD) from rotational flag
        let disk_type = std::fs::read_dir("/sys/block")
            .ok()
            .and_then(|entries| {
                for entry in entries.flatten() {
                    let name = entry.file_name().to_string_lossy().to_string();
                    if name.starts_with("sd") || name.starts_with("nvme") || name.starts_with("vd") || name.starts_with("mmcblk") {
                        let rotational_path = entry.path().join("queue").join("rotational");
                        if let Ok(content) = std::fs::read_to_string(&rotational_path) {
                            let val = content.trim();
                            return Some(if val == "0" { "SSD".to_string() } else { "HDD".to_string() });
                        }
                    }
                }
                None
            })
            .unwrap_or_else(|| "Unknown".to_string());

        return (disk_size_gb, disk_type);
    }

    #[cfg(not(any(target_os = "windows", target_os = "linux")))]
    { (0, "Unknown".to_string()) }
}

/// 检测设备是否支持触摸屏
fn device_detect_touchscreen() -> bool {
    #[cfg(target_os = "windows")]
    {
        let output = std::process::Command::new("powershell")
            .args([
                "-NoProfile", "-NonInteractive", "-Command",
                "Add-Type -AssemblyName System.Windows.Forms; [System.Windows.Forms.SystemInformation]::IsTouchEnabled"
            ])
            .creation_flags(CREATE_NO_WINDOW)
            .output();

        if let Ok(output) = output {
            if output.status.success() {
                let stdout = String::from_utf8_lossy(&output.stdout).trim().to_lowercase();
                return stdout == "true" || stdout == "True";
            }
        }
    }

    #[cfg(target_os = "linux")]
    {
        if let Ok(content) = std::fs::read_to_string("/proc/bus/input/devices") {
            let low = content.to_lowercase();
            if low.contains("touchscreen") || low.contains("touch screen") {
                return true;
            }
        }
        // Also check /dev/input for event devices with touchscreen in name
        if let Ok(entries) = std::fs::read_dir("/dev/input") {
            for entry in entries.flatten() {
                let name = entry.file_name().to_string_lossy().to_lowercase();
                if name.contains("touch") {
                    return true;
                }
            }
        }
        // Check through sysfs
        if let Ok(entries) = std::fs::read_dir("/sys/bus/input/devices") {
            for entry in entries.flatten() {
                let path = entry.path().join("capabilities");
                let abs_path = path.join("abs");
                if abs_path.exists() {
                    if let Ok(entries2) = std::fs::read_dir(entry.path()) {
                        for e2 in entries2.flatten() {
                            let name = e2.file_name().to_string_lossy().to_lowercase();
                            if name.contains("touch") {
                                return true;
                            }
                        }
                    }
                }
            }
        }
    }

    false
}

/// 卸载时清理文件关联：删除注册的 ProgID、OpenWithProgids、UserChoice
#[cfg(target_os = "windows")]
pub fn filetype_delete_icons_windows_sync() -> Result<(), String> {
    use winreg::RegKey;
    use winreg::enums::*;

    let hkcu = RegKey::predef(HKEY_CURRENT_USER);
    let classes_path = "Software\\Classes";
    let classes_key = hkcu.create_subkey(classes_path)
        .map_err(|e| format!("打开 Classes 失败: {}", e))?.0;

    let app_id = "SECTL.ViewStage";
    let exts = [".pdf", ".docx", ".doc"];
    let prog_ids: Vec<String> = exts.iter().map(|ext| format!("{}{}", app_id, ext)).collect();

    // 删除 UserChoice (FileExts\.{ext}\UserChoice)
    for ext in &exts {
        let user_choice_path = format!(
            "Software\\Microsoft\\Windows\\CurrentVersion\\Explorer\\FileExts\\{}\\UserChoice",
            ext
        );
        match hkcu.delete_subkey_all(&user_choice_path) {
            Ok(_) => log::info!("卸载清理: 已删除 {}\\UserChoice", ext),
            Err(ref e) if e.kind() == std::io::ErrorKind::NotFound => {},
            Err(e) => log::warn!("卸载清理: 删除 {}\\UserChoice 失败: {}", ext, e),
        }
    }

    // 删除 ProgID 和 OpenWithProgids 条目
    for (ext, prog_id) in exts.iter().zip(prog_ids.iter()) {
        // 从 OpenWithProgids 中移除引用
        let openwith_path = format!("{}{}\\OpenWithProgids", classes_path, ext);
        match classes_key.open_subkey_with_flags(&openwith_path, KEY_SET_VALUE) {
            Ok(key) => {
                let _ = key.delete_value(prog_id);
                log::info!("卸载清理: 已从 {}\\OpenWithProgids 移除 {}", ext, prog_id);
            }
            Err(ref e) if e.kind() == std::io::ErrorKind::NotFound => {},
            Err(e) => log::warn!("卸载清理: 无法访问 {}\\OpenWithProgids: {}", ext, e),
        }

        // 删除 ProgID 本身
        match hkcu.delete_subkey_all(&format!("{}\\{}", classes_path, prog_id)) {
            Ok(_) => log::info!("卸载清理: 已删除 ProgID {}", prog_id),
            Err(ref e) if e.kind() == std::io::ErrorKind::NotFound => {},
            Err(e) => log::warn!("卸载清理: 删除 ProgID {} 失败: {}", prog_id, e),
        }
    }

    // 刷新图标缓存
    let _ = std::process::Command::new("powershell")
        .args(["-NoProfile", "-NonInteractive", "-Command", r#"
            Add-Type -MemberDefinition '[DllImport("shell32.dll")] public static extern void SHChangeNotify(int,int,System.IntPtr,System.IntPtr);' -Name Shell -Namespace WinAPI
            [WinAPI.Shell]::SHChangeNotify(0x8000000,0x1000,[IntPtr]::Zero,[IntPtr]::Zero)
        "#])
        .creation_flags(CREATE_NO_WINDOW)
        .output();

    log::info!("卸载清理: 文件关联清理完成");
    Ok(())
}

/// 卸载清理：移除文件关联、计划任务、注册表残留
///
/// 如果检测到 ViewStage-upgrading 标记文件（正在升级中）则跳过，
/// 标记超过 5 分钟视为升级中断残留，仍执行清理。
#[cfg(target_os = "windows")]
pub fn uninstall_cleanup_perform() -> i32 {
    use std::process::Command;

    // ── 升级标记检测 ──────────────────────────────────────
    let marker = std::env::temp_dir().join("ViewStage-upgrading");
    if marker.exists() {
        let fresh = std::fs::metadata(&marker)
            .ok()
            .and_then(|m| m.modified().ok())
            .and_then(|t| t.elapsed().ok())
            .is_some_and(|d| d.as_secs() < 300);
        if fresh {
            log::info!("卸载清理: 检测到升级标记（5分钟内），跳过");
            let _ = std::fs::remove_file(&marker);
            return 0;
        }
        log::info!("卸载清理: 升级标记已过期（>5分钟），视为中断残留，继续清理");
        let _ = std::fs::remove_file(&marker);
    }

    // ── 计划任务清理 ──────────────────────────────────────
    for name in &["ViewStage_MemClean", "memreduct-viewstageTask"] {
        log::info!("卸载清理: 尝试删除计划任务 {}", name);
        let output = Command::new("schtasks")
            .args(["/delete", "/f", "/tn", name])
            .creation_flags(CREATE_NO_WINDOW)
            .output();
        match output {
            Ok(o) if o.status.success() => log::info!("卸载清理: 计划任务 {} 已删除", name),
            Ok(o) => {
                let stderr = String::from_utf8_lossy(&o.stderr);
                log::info!("卸载清理: 计划任务 {} 不存在或已删除 ({})", name, stderr.trim());
            }
            Err(e) => log::warn!("卸载清理: 无法执行 schtasks 删除 {}: {}", name, e),
        }
    }

    // ── 文件关联清理 ──────────────────────────────────────
    log::info!("卸载清理: 开始清理文件关联注册表");
    if let Err(e) = filetype_delete_icons_windows_sync() {
        log::warn!("卸载清理: 文件关联清理失败: {}", e);
    } else {
        log::info!("卸载清理: 文件关联清理完成");
    }

    // ── 应用数据目录清理 ──────────────────────────────────
    if let Some(appdata) = dirs_data_dir() {
        let config_path = appdata.join("config.json");
        if config_path.exists() {
            log::info!("卸载清理: 删除配置文件 {}", config_path.display());
            let _ = std::fs::remove_file(&config_path);
        }
        let log_dir = appdata.join("log");
        if log_dir.exists() {
            log::info!("卸载清理: 删除日志目录 {}", log_dir.display());
            let _ = std::fs::remove_dir_all(&log_dir);
        }
        let models_dir = appdata.join("models");
        if models_dir.exists() {
            log::info!("卸载清理: 删除模型目录 {}", models_dir.display());
            let _ = std::fs::remove_dir_all(&models_dir);
        }
    }

    log::info!("卸载清理: 完成");
    0
}

/// 获取应用数据目录（%APPDATA%/SECTL/ViewStage）
#[cfg(target_os = "windows")]
fn dirs_data_dir() -> Option<std::path::PathBuf> {
    std::env::var("APPDATA").ok().map(|a| {
        let p = std::path::PathBuf::from(a).join("SECTL").join("ViewStage");
        log::info!("应用数据目录: {}", p.display());
        p
    })
}





// ==================== 梯形校正标定态命令 ====================

#[cfg(target_os = "windows")]
#[tauri::command]
fn camera_calibrate_prepare(app: tauri::AppHandle) -> Result<(), String> {
    camera_light::camera_calibrate_prepare(&app)?;
    Ok(())
}

#[cfg(not(target_os = "windows"))]
#[tauri::command]
fn camera_calibrate_prepare(_app: tauri::AppHandle) -> Result<(), String> {
    Err("梯形校正标定仅支持 Windows".to_string())
}

#[cfg(target_os = "windows")]
#[tauri::command]
fn camera_calibrate_finish(app: tauri::AppHandle) -> Result<(), String> {
    camera_light::camera_calibrate_finish(&app)?;
    Ok(())
}

#[cfg(not(target_os = "windows"))]
#[tauri::command]
fn camera_calibrate_finish(_app: tauri::AppHandle) -> Result<(), String> {
    Err("梯形校正标定仅支持 Windows".to_string())
}

#[cfg(target_os = "windows")]
#[tauri::command]
fn camera_light_pid() -> Option<u16> {
    camera_light::camera_light_pid()
}

#[cfg(not(target_os = "windows"))]
#[tauri::command]
fn camera_light_pid() -> Option<u16> {
    None
}
// ==================== 展台灯控制命令 ====================

#[cfg(target_os = "windows")]
#[tauri::command]
fn camera_light_on(app: tauri::AppHandle) -> Result<(bool, u8), String> {
    camera_light::camera_light_set_on(&app)
}

#[cfg(not(target_os = "windows"))]
#[tauri::command]
fn camera_light_on(_app: tauri::AppHandle) -> Result<(bool, u8), String> {
    Err("展台灯控制仅支持 Windows".to_string())
}

#[cfg(target_os = "windows")]
#[tauri::command]
fn camera_light_off(app: tauri::AppHandle) -> Result<(bool, u8), String> {
    camera_light::camera_light_set_off(&app)
}

#[cfg(not(target_os = "windows"))]
#[tauri::command]
fn camera_light_off(_app: tauri::AppHandle) -> Result<(bool, u8), String> {
    Err("展台灯控制仅支持 Windows".to_string())
}

#[cfg(target_os = "windows")]
#[tauri::command]
fn camera_light_get_state(app: tauri::AppHandle) -> Result<(bool, u8), String> {
    camera_light::camera_light_get_state(&app)
}

#[cfg(not(target_os = "windows"))]
#[tauri::command]
fn camera_light_get_state(_app: tauri::AppHandle) -> Result<(bool, u8), String> {
    Err("展台灯控制仅支持 Windows".to_string())
}

#[tauri::command]
async fn camera_light_detect_and_save(app: tauri::AppHandle) -> bool {
    #[cfg(target_os = "windows")]
    {
        let config_dir = app.path().app_config_dir().unwrap_or_default();
        let device_path = config_dir.join("device.json");

        if device_path.exists() {
            if let Ok(content) = std::fs::read_to_string(&device_path) {
                if let Ok(val) = serde_json::from_str::<serde_json::Value>(&content) {
                    if val.get("cameraDetected").and_then(|v| v.as_bool()) == Some(true) {
                        return true;
                    }
                }
            }
            // cameraDetected 非 true（设备曾未检测到），重新检测以应对热插拔
        }

        let detected = camera_light::camera_light_detect();
        let data = serde_json::json!({ "cameraDetected": detected });
        if let Some(parent) = device_path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let _ = std::fs::write(&device_path, serde_json::to_string_pretty(&data).unwrap_or_default());
        detected
    }
    #[cfg(not(target_os = "windows"))]
    {
        false
    }
}

/// 应用入口函数
///
/// 初始化日志、注册 Tauri 插件和 IPC 命令，配置 OOBE/主窗口启动流程。
/// 首次运行打开 OOBE 引导窗口，非首次运行读取配置设置窗口尺寸并全屏显示。
#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn app_init_run() {
    use simplelog::{CombinedLogger, WriteLogger, LevelFilter, Config, TermLogger, TerminalMode, ColorChoice};
    use std::fs::File;
    
    let config_dir = dirs::config_dir()
        .unwrap_or_else(|| std::path::PathBuf::from("."))
        .join("SECTL.ViewStage");
    let log_dir = config_dir.join("log");
    
    if let Err(e) = std::fs::create_dir_all(&log_dir) {
        eprintln!("无法创建日志目录: {}", e);
    }
    
    let log_file = log_dir.join(format!("viewstage_{}.log", chrono::Local::now().format("%Y%m%d")));
    
    if let Ok(file) = File::create(&log_file) {
        let _ = CombinedLogger::init(vec![
            WriteLogger::new(LevelFilter::Info, Config::default(), file),
            TermLogger::new(LevelFilter::Info, Config::default(), TerminalMode::Mixed, ColorChoice::Auto),
        ]);
        log::info!("日志系统初始化成功");
    }

    tauri::Builder::default()
        .plugin(tauri_plugin_opener::init())
        .plugin(tauri_plugin_fs::init())
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_single_instance::init(|app, _args, _cwd| {
            if let Some(window) = app.get_webview_window("main") {
                let _ = window.set_focus();
                let _ = window.unminimize();
            }
        }))
        .setup(|app| {
            #[cfg(target_os = "windows")]
            camera_light::init_app(app.handle());
            let window = match app.get_webview_window("main") {
                Some(w) => w,
                None => {
                    log::error!("启动失败: 无法获取主窗口");
                    return Err("无法获取主窗口".into());
                }
            };
            
            let _ = window.set_decorations(false);
            register_webview_permission_handler(window.as_ref());
            
            let config_dir = match app.path().app_config_dir() {
                Ok(d) => d,
                Err(e) => {
                    log::error!("启动失败: 无法获取配置目录: {}", e);
                    return Err(format!("无法获取配置目录: {}", e).into());
                }
            };
            let config_path = config_dir.join("config.json");
            
            let is_first_run = !config_path.exists();
            
            if is_first_run {
                println!("首次运行，打开 OOBE 界面");
                
                OOBE_ACTIVE.store(true, Ordering::SeqCst);
                
                use tauri::WebviewWindowBuilder;
                
                let oobe_window = match WebviewWindowBuilder::new(
                    app,
                    "oobe",
                    tauri::WebviewUrl::App("oobe.html".into())
                )
                .title("欢迎使用 ViewStage")
                .inner_size(960.0, 540.0)
                .resizable(false)
                .decorations(false)
                .center()
                .build() {
                    Ok(w) => w,
                    Err(e) => {
                        log::error!("启动失败: 无法创建 OOBE 窗口: {}", e);
                        return Err(format!("无法创建 OOBE 窗口: {}", e).into());
                    }
                };
                
                let _ = oobe_window.set_focus();
                register_webview_permission_handler(oobe_window.as_ref());
                
                if let Some(splashscreen) = app.get_webview_window("splashscreen") {
                    let _ = splashscreen.close();
                }
            } else {
                let _ = window.set_fullscreen(true);
            }

            Ok(())
        })
        // 注册所有 Tauri IPC 命令
        .invoke_handler(tauri::generate_handler![
            dir_fetch_cache, 
            cache_fetch_size,
            cache_delete_all,
            cache_validate_auto_clear,
            dir_fetch_config, 
            dir_fetch_log,
            dir_fetch_pictures_viewstage,
            image_update_rotation,
            image_save_file,
            image_read_data_url,
            window_show_settings,
            mirror_update_state,
            mirror_fetch_state,
            app_fetch_version,
            app_fetch_build_info,
            app_fetch_platform,
            update_fetch_check,
            update_download_file,
            // 注：update_download_cancel 已随死代码移除（前端无调用方）
            update_install_release,
            settings_fetch_all,
            settings_save_all,
            settings_delete_all,
            app_restart_process,
            window_hide_splashscreen,
            oobe_submit_complete,
            oobe_check_active,
            main_signal_loaded,
            main_check_loaded,
            app_submit_exit,
            device_detect_all,
            get_device_uuid,
            telemetry_http_post,
            telemetry_http_get,
            telemetry_fetch_cpu_gpu,
            camera_light_on,
            camera_light_off,
            camera_light_get_state,
            camera_light_detect_and_save,
            camera_calibrate_prepare,
            camera_calibrate_finish,
            camera_light_pid
        ])
        .run(tauri::generate_context!())
        .unwrap_or_else(|e| {
            log::error!("应用运行失败: {}", e);
            eprintln!("应用运行失败: {}", e);
        });
}

// ==================== 单元测试 ====================
//
// 覆盖 lib.rs 中不依赖 Tauri AppHandle 的纯函数：
// 版本解析/比较、URL 白名单、配置默认值/迁移/校验合并/消毒、前缀清洗、原子写入。

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    // ---------- version_calc_parse ----------

    #[test]
    fn version_parse_basic() {
        assert_eq!(version_calc_parse("1.2.3"), Some((1, 2, 3)));
        assert_eq!(version_calc_parse("0.23.1"), Some((0, 23, 1)));
        assert_eq!(version_calc_parse("10.20.30"), Some((10, 20, 30)));
    }

    #[test]
    fn version_parse_strips_leading_v() {
        assert_eq!(version_calc_parse("v1.2.3"), Some((1, 2, 3)));
        assert_eq!(version_calc_parse("v0.23.1"), Some((0, 23, 1)));
    }

    #[test]
    fn version_parse_takes_first_three_parts() {
        assert_eq!(version_calc_parse("1.2.3.4"), Some((1, 2, 3)));
        assert_eq!(version_calc_parse("1.2.3.4-beta+build"), Some((1, 2, 3)));
    }

    #[test]
    fn version_parse_rejects_non_numeric_patch_segment() {
        // 已知行为：第三段必须是纯数字，预发布标签使解析失败（调用方据此视为"无更新"）
        assert_eq!(version_calc_parse("1.2.3-beta"), None);
        assert_eq!(version_calc_parse("1.2.3rc1"), None);
        assert_eq!(version_calc_parse("1.2.beta"), None);
    }

    #[test]
    fn version_parse_rejects_bad_input() {
        assert_eq!(version_calc_parse(""), None);
        assert_eq!(version_calc_parse("1"), None);
        assert_eq!(version_calc_parse("1.2"), None);
        assert_eq!(version_calc_parse("abc"), None);
        assert_eq!(version_calc_parse("1.x.3"), None);
        assert_eq!(version_calc_parse("-1.2.3"), None);
        assert_eq!(version_calc_parse("1.2.99999999999999"), None);
    }

    // ---------- version_validate_newer ----------

    #[test]
    fn version_newer_comparison() {
        assert!(version_validate_newer("0.23.1", "0.23.2"));
        assert!(version_validate_newer("0.23.1", "0.24.0"));
        assert!(version_validate_newer("0.23.1", "1.0.0"));
        assert!(version_validate_newer("0.23.1", "v0.23.2"));
    }

    #[test]
    fn version_same_or_older_is_not_newer() {
        assert!(!version_validate_newer("0.23.1", "0.23.1"));
        assert!(!version_validate_newer("0.23.2", "0.23.1"));
        assert!(!version_validate_newer("1.0.0", "0.99.99"));
    }

    #[test]
    fn version_invalid_inputs_are_not_newer() {
        assert!(!version_validate_newer("", "1.0.0"));
        assert!(!version_validate_newer("1.0.0", ""));
        assert!(!version_validate_newer("abc", "1.0.0"));
        assert!(!version_validate_newer("1.0.0", "abc"));
        assert!(!version_validate_newer("1.0", "1.0.0"));
        // 已知行为：预发布标签 "1.0.0-beta" 第三段含非数字 → 解析失败 → 不视为更新
        assert!(!version_validate_newer("0.9.0", "1.0.0-beta"));
    }

    // ---------- url_validate_github ----------

    #[test]
    fn url_github_accepts_allowlisted_hosts() {
        assert!(url_validate_github("https://github.com/ospneam/ViewStage").is_ok());
        assert!(url_validate_github("https://www.github.com/ospneam/ViewStage/releases").is_ok());
        assert!(url_validate_github("https://api.github.com/repos/ospneam/ViewStage/releases").is_ok());
    }

    #[test]
    fn url_github_rejects_other_hosts() {
        assert!(url_validate_github("https://evil.com/x").is_err());
        assert!(url_validate_github("https://github.com.evil.com/").is_err());
        assert!(url_validate_github("https://notgithub.com/").is_err());
    }

    #[test]
    fn url_github_rejects_userinfo_spoof() {
        // 解析后 host 为 evil.com：必须拒绝（防前缀伪装）
        assert!(url_validate_github("https://github.com@evil.com/").is_err());
    }

    #[test]
    fn url_github_mirror_prefixes() {
        assert!(url_validate_github("https://gh-proxy.com/https://github.com/ospneam/ViewStage").is_ok());
        assert!(url_validate_github("https://ghproxy.sectl.cn/https://github.com/ospneam/ViewStage").is_ok());
        // 镜像前缀包裹非 GitHub 目标：拒绝
        assert!(url_validate_github("https://gh-proxy.com/https://evil.com/x").is_err());
    }

    #[test]
    fn url_github_rejects_malformed() {
        assert!(url_validate_github("not a url").is_err());
        assert!(url_validate_github("").is_err());
        assert!(url_validate_github("github.com/x").is_err());
    }

    // ---------- json_type_name ----------

    #[test]
    fn json_type_names() {
        assert_eq!(json_type_name(&json!(null)), "null");
        assert_eq!(json_type_name(&json!(true)), "bool");
        assert_eq!(json_type_name(&json!(1)), "number");
        assert_eq!(json_type_name(&json!(1.5)), "number");
        assert_eq!(json_type_name(&json!("s")), "string");
        assert_eq!(json_type_name(&json!([])), "array");
        assert_eq!(json_type_name(&json!({})), "object");
    }

    // ---------- config_fetch_default ----------

    #[test]
    fn default_config_has_expected_values() {
        let d = config_fetch_default();
        assert_eq!(d["language"], "zh-CN");
        assert_eq!(d["cameraWidth"], 1280);
        assert_eq!(d["cameraHeight"], 720);
        assert_eq!(d["cameraResolutionAuto"], true);
        assert_eq!(d["trapezoidWebGL"], false);
        assert_eq!(d["dprLimit"], 2);
        assert_eq!(d["dprMin"], 1);
        assert_eq!(d["dprMax"], 4);
        assert_eq!(d["dprStep"], 0.5);
        assert!(d.get("canvasFill2x").is_none());
        assert_eq!(d["frameRateMode"], "adaptive");
        assert_eq!(d["defaultRotation"], 0);
        assert_eq!(d["autoClearCacheDays"], 15);
        assert_eq!(d["lastCacheClearDate"], "");
        // 2026-12 主题重构：旧 "theme" 键已删除
        assert!(d.get("theme").is_none());
        assert_eq!(d["themeMode"], "light");
        assert_eq!(d["themeAccent"], "blue");
        assert_eq!(d["themeAccentCustom"], "#3b82f6");
        assert_eq!(d["showToolbarText"], false);
        assert_eq!(d["penEffectMode"], "limited");
        assert_eq!(d["penRealFeelEnabled"], false);
        assert_eq!(d["momentumEnabled"], true);
        assert_eq!(d["pinchMomentumEnabled"], false);
        assert_eq!(d["momentumLevel"], "normal");
        assert_eq!(d["developerMode"], false);
        assert_eq!(d["penMinWidthRatio"], 0.2);
        assert_eq!(d["blurEnabled"], false);
        assert_eq!(d["pinchZoomV2"], true);
        assert_eq!(d["pinchZoomV2Migrated"], false);
        assert_eq!(d["defaultCamera"], "");
        assert_eq!(d["penSizePresets"].as_array().unwrap().len(), 5);
        assert_eq!(d["eraserSizePresets"].as_array().unwrap().len(), 5);
        assert_eq!(d["penColors"].as_array().unwrap().len(), 15);
    }

    #[test]
    fn default_config_pen_colors_are_rgb_objects() {
        let d = config_fetch_default();
        let colors = d["penColors"].as_array().unwrap();
        for c in colors {
            assert!(c["r"].is_number() && c["g"].is_number() && c["b"].is_number());
            assert!((0..=255).contains(&c["r"].as_i64().unwrap()));
        }
    }

    // ---------- config_migrate_pinch_zoom_v2 ----------

    #[test]
    fn pinch_migration_flips_flag_when_unmigrated() {
        let mut cfg = json!({ "pinchZoomV2": false, "pinchZoomV2Migrated": false });
        config_migrate_pinch_zoom_v2(&mut cfg);
        assert_eq!(cfg["pinchZoomV2"], true);
        assert_eq!(cfg["pinchZoomV2Migrated"], true);
    }

    #[test]
    fn pinch_migration_noop_when_already_migrated() {
        let mut cfg = json!({ "pinchZoomV2": false, "pinchZoomV2Migrated": true });
        config_migrate_pinch_zoom_v2(&mut cfg);
        assert_eq!(cfg["pinchZoomV2"], false, "已迁移配置不得被覆盖");
    }

    #[test]
    fn pinch_migration_noop_when_flag_absent() {
        let mut cfg = json!({ "pinchZoomV2": false });
        config_migrate_pinch_zoom_v2(&mut cfg);
        assert_eq!(cfg["pinchZoomV2"], false, "缺少迁移标记时不动存量值");
        assert!(cfg.get("pinchZoomV2Migrated").is_none());
    }

    #[test]
    fn pinch_migration_noop_on_non_object() {
        let mut cfg = json!("string");
        config_migrate_pinch_zoom_v2(&mut cfg);
        assert_eq!(cfg, json!("string"));
    }

    #[test]
    fn pinch_migration_idempotent() {
        let mut cfg = json!({ "pinchZoomV2": false, "pinchZoomV2Migrated": false });
        config_migrate_pinch_zoom_v2(&mut cfg);
        config_migrate_pinch_zoom_v2(&mut cfg);
        assert_eq!(cfg["pinchZoomV2"], true);
        assert_eq!(cfg["pinchZoomV2Migrated"], true);
    }

    // ---------- config_migrate_theme ----------

    /// 每个测试用独立的临时主题目录，避免并行测试互相干扰
    fn theme_test_dir(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("vst_theme_{}_{}", tag, std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn theme_migration_maps_dark_package() {
        let mut cfg = json!({ "theme": "com.viewstage.theme.dark" });
        assert!(config_migrate_theme(&mut cfg, std::path::Path::new(".")));
        assert_eq!(cfg["themeMode"], "dark");
        assert_eq!(cfg["themeAccent"], "blue");
        assert_eq!(cfg["themeAccentCustom"], "#3b82f6");
        assert!(cfg.get("theme").is_none(), "旧键迁移后必须删除");
    }

    #[test]
    fn theme_migration_maps_simplify_package() {
        let mut cfg = json!({ "theme": "com.viewstage.theme.simplify" });
        assert!(config_migrate_theme(&mut cfg, std::path::Path::new(".")));
        assert_eq!(cfg["themeMode"], "light");
        assert_eq!(cfg["themeAccent"], "blue");
        assert!(cfg.get("theme").is_none());
    }

    #[test]
    fn theme_migration_unknown_value_defaults() {
        let base = theme_test_dir("unknown");
        let mut cfg = json!({ "theme": "com.example.not-installed" });
        assert!(config_migrate_theme(&mut cfg, &base));
        assert_eq!(cfg["themeMode"], "light");
        assert_eq!(cfg["themeAccent"], "blue");
        assert_eq!(cfg["themeAccentCustom"], "#3b82f6");
        assert!(cfg.get("theme").is_none());
        std::fs::remove_dir_all(&base).ok();
    }

    #[test]
    fn theme_migration_missing_key_is_noop() {
        let base = theme_test_dir("noop");
        let mut cfg = json!({ "themeMode": "dark", "themeAccent": "green" });
        assert!(!config_migrate_theme(&mut cfg, &base));
        assert_eq!(cfg, json!({ "themeMode": "dark", "themeAccent": "green" }));
        std::fs::remove_dir_all(&base).ok();
    }

    #[test]
    fn theme_migration_keeps_existing_theme_mode() {
        let base = theme_test_dir("existing");
        let mut cfg = json!({
            "theme": "com.viewstage.theme.dark",
            "themeMode": "system",
            "themeAccent": "violet",
            "themeAccentCustom": "#8b5cf6"
        });
        assert!(config_migrate_theme(&mut cfg, &base));
        assert_eq!(cfg["themeMode"], "system", "已有新键不得被旧键覆盖");
        assert_eq!(cfg["themeAccent"], "violet");
        assert_eq!(cfg["themeAccentCustom"], "#8b5cf6");
        assert!(cfg.get("theme").is_none());
        std::fs::remove_dir_all(&base).ok();
    }

    #[test]
    fn theme_migration_idempotent() {
        let base = theme_test_dir("idem");
        let mut cfg = json!({ "theme": "com.viewstage.theme.dark" });
        assert!(config_migrate_theme(&mut cfg, &base));
        let once = cfg.clone();
        // 第二次：旧键已不存在，不得再改动任何值
        assert!(!config_migrate_theme(&mut cfg, &base));
        assert_eq!(cfg, once);
        std::fs::remove_dir_all(&base).ok();
    }

    #[test]
    fn theme_migration_non_string_legacy_value_is_ignored() {
        let base = theme_test_dir("nonstr");
        let mut cfg = json!({ "theme": 42 });
        assert!(!config_migrate_theme(&mut cfg, &base));
        assert_eq!(cfg, json!({ "theme": 42 }));
        std::fs::remove_dir_all(&base).ok();
    }

    #[test]
    fn theme_migration_reads_custom_package() {
        let base = theme_test_dir("custom");
        let dir = base.join("com.example.fancy");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("theme.json"),
            r##"{"canvasBgColor": "#1a1a1a", "showToolbarText": false}"##,
        ).unwrap();
        std::fs::write(
            dir.join("theme.css"),
            ":root { --color-brand-accent: #FF5500; --color-brand-accent-rgb: 255 85 0; }",
        ).unwrap();

        let mut cfg = json!({ "theme": "com.example.fancy" });
        assert!(config_migrate_theme(&mut cfg, &base));
        assert_eq!(cfg["themeMode"], "dark", "深色画布底色应映射为 dark");
        assert_eq!(cfg["themeAccent"], "custom");
        assert_eq!(cfg["themeAccentCustom"], "#ff5500", "强调色统一为小写");
        // 迁移只读：用户主题目录必须保留
        assert!(dir.join("theme.json").exists());
        assert!(dir.join("theme.css").exists());
        std::fs::remove_dir_all(&base).ok();
    }

    #[test]
    fn theme_migration_custom_package_light_canvas_without_accent() {
        let base = theme_test_dir("customlight");
        let dir = base.join("com.example.light");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("theme.json"), r##"{"canvasBgColor": "#ffffff"}"##).unwrap();
        std::fs::write(dir.join("theme.css"), ":root { --color-primary: #111111; }").unwrap();

        let mut cfg = json!({ "theme": "com.example.light" });
        config_migrate_theme(&mut cfg, &base);
        assert_eq!(cfg["themeMode"], "light");
        assert_eq!(cfg["themeAccent"], "blue", "无强调色时回退 blue");
        assert_eq!(cfg["themeAccentCustom"], "#3b82f6");
        std::fs::remove_dir_all(&base).ok();
    }

    #[test]
    fn theme_migration_rejects_path_traversal() {
        let base = theme_test_dir("traversal");
        // themes_dir 之外的同级目录
        let outside = base.parent().unwrap().join(format!("vst_theme_outside_{}", std::process::id()));
        std::fs::create_dir_all(&outside).unwrap();
        std::fs::write(outside.join("theme.json"), r##"{"canvasBgColor": "#000000"}"##).unwrap();

        for name in ["../".to_string() + outside.file_name().unwrap().to_str().unwrap(), "..\\x".to_string()] {
            let mut cfg = json!({ "theme": name });
            config_migrate_theme(&mut cfg, &base);
            assert_eq!(cfg["themeMode"], "light", "路径遍历必须被拒绝");
            assert_eq!(cfg["themeAccent"], "blue");
        }
        std::fs::remove_dir_all(&base).ok();
        std::fs::remove_dir_all(&outside).ok();
    }

    #[test]
    fn theme_migration_fetch_path_is_idempotent() {
        // 模拟读路径：迁移 → 合并默认值 → 再次迁移，结果必须稳定
        let base = theme_test_dir("fetchpath");
        let mut existing = json!({ "theme": "com.viewstage.theme.dark", "pinchZoomV2Migrated": true });
        config_migrate_theme(&mut existing, &base);
        let defaults = config_fetch_default();
        let mut recovered = Vec::new();
        let merged = config_validate_and_merge(&existing, &defaults, &mut recovered);
        assert!(recovered.is_empty());
        assert_eq!(merged["themeMode"], "dark");
        assert!(merged.get("theme").is_none());
        // 再次经过迁移函数必须无变化（幂等）
        let before = merged.clone();
        let mut again = merged.clone();
        assert!(!config_migrate_theme(&mut again, &base));
        assert_eq!(again, before);
        std::fs::remove_dir_all(&base).ok();
    }

    // ---------- config_sanitize_value ----------

    #[test]
    fn sanitize_range_checks() {
        assert!(config_sanitize_value("cameraWidth", &json!(1280)));
        assert!(!config_sanitize_value("cameraWidth", &json!(8)));
        assert!(!config_sanitize_value("cameraWidth", &json!(8000)));
        assert!(config_sanitize_value("cameraHeight", &json!(720)));
        assert!(config_sanitize_value("cameraResolutionAuto", &json!(true)));
        assert!(!config_sanitize_value("cameraResolutionAuto", &json!("yes")));
        assert!(config_sanitize_value("trapezoidProfiles", &json!({})));
        assert!(!config_sanitize_value("trapezoidProfiles", &json!("bad")));
        assert!(config_sanitize_value("trapezoidWebGL", &json!(true)));
        assert!(!config_sanitize_value("trapezoidWebGL", &json!("yes")));

        assert!(config_sanitize_value("dprLimit", &json!(2)));
        assert!(!config_sanitize_value("dprLimit", &json!(0.1)));
        assert!(!config_sanitize_value("dprLimit", &json!(20)));
        assert!(config_sanitize_value("dprMin", &json!(0.5)));
        assert!(!config_sanitize_value("dprMin", &json!(0.4)));
        assert!(config_sanitize_value("dprMax", &json!(16)));
        assert!(!config_sanitize_value("dprMax", &json!(17)));

        assert!(config_sanitize_value("dprStep", &json!(0.5)));
        assert!(!config_sanitize_value("dprStep", &json!(0.05)));
        assert!(!config_sanitize_value("dprStep", &json!(5)));

        assert!(config_sanitize_value("overlayDpr", &json!(0.25)));
        assert!(!config_sanitize_value("overlayDpr", &json!(0.2)));
        assert!(!config_sanitize_value("overlayDpr", &json!(9)));

        assert!(config_sanitize_value("defaultRotation", &json!(0)));
        assert!(config_sanitize_value("defaultRotation", &json!(360)));
        assert!(!config_sanitize_value("defaultRotation", &json!(361)));
        assert!(!config_sanitize_value("defaultRotation", &json!(-1)));

        assert!(config_sanitize_value("autoClearCacheDays", &json!(15)));
        assert!(config_sanitize_value("autoClearCacheDays", &json!(0)));
        assert!(!config_sanitize_value("autoClearCacheDays", &json!(3651)));

        assert!(config_sanitize_value("penMinWidthRatio", &json!(0.2)));
        assert!(!config_sanitize_value("penMinWidthRatio", &json!(1.5)));
        assert!(config_sanitize_value("penMinWidthRatio", &json!(0)));

        assert!(config_sanitize_value("penWidth", &json!(5)));
        assert!(!config_sanitize_value("penWidth", &json!(0.4)));
        assert!(!config_sanitize_value("penWidth", &json!(501)));
        assert!(config_sanitize_value("eraserSize", &json!(15)));

        assert!(config_sanitize_value("maxScaleImage", &json!(4)));
        assert!(!config_sanitize_value("maxScaleImage", &json!(0.5)));
        assert!(config_sanitize_value("maxScaleImage", &json!(20)));

        assert!(config_sanitize_value("gestureFrameDelta", &json!(60)));
        assert!(!config_sanitize_value("gestureFrameDelta", &json!(0)));
        assert!(!config_sanitize_value("gestureFrameDelta", &json!(501)));

        assert!(config_sanitize_value("penTailDuration", &json!(30)));
        assert!(!config_sanitize_value("penTailDuration", &json!(-1)));
        assert!(!config_sanitize_value("penTailDuration", &json!(2001)));
    }

    #[test]
    fn sanitize_unknown_keys_pass() {
        assert!(config_sanitize_value("someUnknownKey", &json!("whatever")));
        assert!(config_sanitize_value("language", &json!("en-US")));
        assert!(config_sanitize_value("penColors", &json!([])));
    }

    #[test]
    fn sanitize_theme_values() {
        assert!(config_sanitize_value("themeMode", &json!("light")));
        assert!(config_sanitize_value("themeMode", &json!("dark")));
        assert!(config_sanitize_value("themeMode", &json!("system")));
        assert!(!config_sanitize_value("themeMode", &json!("auto")));
        assert!(!config_sanitize_value("themeMode", &json!(1)));

        assert!(config_sanitize_value("themeAccent", &json!("slate")));
        assert!(config_sanitize_value("themeAccent", &json!("custom")));
        assert!(!config_sanitize_value("themeAccent", &json!("magenta")));

        assert!(config_sanitize_value("themeAccentCustom", &json!("#3b82f6")));
        assert!(config_sanitize_value("themeAccentCustom", &json!("#A1B2C3")));
        assert!(!config_sanitize_value("themeAccentCustom", &json!("#12345")));
        assert!(!config_sanitize_value("themeAccentCustom", &json!("3b82f6")));
        assert!(!config_sanitize_value("themeAccentCustom", &json!("#zzzzzz")));
    }

    #[test]
    fn sanitize_non_numeric_values_fail_for_numeric_keys() {
        assert!(!config_sanitize_value("cameraWidth", &json!("1280")));
        assert!(!config_sanitize_value("dprLimit", &json!(null)));
        assert!(!config_sanitize_value("dprLimit", &json!("high")));
    }

    // ---------- config_validate_and_merge ----------

    #[test]
    fn merge_accepts_matching_types() {
        let defaults = config_fetch_default();
        let existing = json!({ "language": "en-US", "cameraWidth": 1920, "blurEnabled": true });
        let mut recovered = Vec::new();
        let merged = config_validate_and_merge(&existing, &defaults, &mut recovered);
        assert_eq!(merged["language"], "en-US");
        assert_eq!(merged["cameraWidth"], 1920);
        assert_eq!(merged["blurEnabled"], true);
        // 未提供的字段回退默认
        assert_eq!(merged["themeMode"], "light");
        assert_eq!(merged["themeAccent"], "blue");
        assert!(recovered.is_empty());
    }

    #[test]
    fn merge_recovers_type_mismatch_to_default() {
        let defaults = config_fetch_default();
        let existing = json!({ "cameraWidth": "1920", "blurEnabled": "yes" });
        let mut recovered = Vec::new();
        let merged = config_validate_and_merge(&existing, &defaults, &mut recovered);
        assert_eq!(merged["cameraWidth"], 1280);
        assert_eq!(merged["blurEnabled"], false);
        assert_eq!(recovered.len(), 2);
        assert!(recovered.contains(&"cameraWidth".to_string()));
        assert!(recovered.contains(&"blurEnabled".to_string()));
    }

    #[test]
    fn merge_recovers_out_of_range_values() {
        let defaults = config_fetch_default();
        let existing = json!({ "cameraWidth": 99999, "dprStep": 100 });
        let mut recovered = Vec::new();
        let merged = config_validate_and_merge(&existing, &defaults, &mut recovered);
        assert_eq!(merged["cameraWidth"], 1280);
        assert_eq!(merged["dprStep"], 0.5);
        assert_eq!(recovered.len(), 2);
    }

    #[test]
    fn merge_recovers_invalid_momentum_level() {
        let defaults = config_fetch_default();
        let existing = json!({ "momentumLevel": "turbo", "momentumEnabled": false });
        let mut recovered = Vec::new();
        let merged = config_validate_and_merge(&existing, &defaults, &mut recovered);
        assert_eq!(merged["momentumLevel"], "normal");
        assert_eq!(merged["momentumEnabled"], false);
        assert_eq!(recovered, vec!["momentumLevel".to_string()]);
    }

    #[test]
    fn merge_keeps_unknown_keys_as_is() {
        let defaults = config_fetch_default();
        let existing = json!({ "telemetryEnabled": false, "customThing": { "a": 1 } });
        let mut recovered = Vec::new();
        let merged = config_validate_and_merge(&existing, &defaults, &mut recovered);
        assert_eq!(merged["telemetryEnabled"], false);
        assert_eq!(merged["customThing"], json!({ "a": 1 }));
        assert!(recovered.is_empty(), "默认表中不存在的键不参与恢复");
    }

    #[test]
    fn merge_non_object_existing_falls_back_to_defaults() {
        let defaults = config_fetch_default();
        let mut recovered = Vec::new();
        let merged = config_validate_and_merge(&json!("garbage"), &defaults, &mut recovered);
        assert_eq!(merged, defaults);
        let merged2 = config_validate_and_merge(&json!(null), &defaults, &mut recovered);
        assert_eq!(merged2, defaults);
    }

    #[test]
    fn merge_preserves_all_default_keys() {
        let defaults = config_fetch_default();
        let existing = json!({ "language": "ja-JP" });
        let mut recovered = Vec::new();
        let merged = config_validate_and_merge(&existing, &defaults, &mut recovered);
        for key in defaults.as_object().unwrap().keys() {
            assert!(merged.get(key).is_some(), "合并结果必须包含默认键 {}", key);
        }
        assert_eq!(merged.as_object().unwrap().len(), defaults.as_object().unwrap().len() + 0);
    }

    // ---------- string_format_prefix ----------

    #[test]
    fn prefix_sanitizer_keeps_alnum_underscore_dash() {
        assert_eq!(string_format_prefix("photo"), "photo");
        assert_eq!(string_format_prefix("my_photo-01"), "my_photo-01");
        assert_eq!(string_format_prefix("A1_b-2"), "A1_b-2");
    }

    #[test]
    fn prefix_sanitizer_strips_everything_else() {
        assert_eq!(string_format_prefix("my photo!/2024"), "myphoto2024");
        assert_eq!(string_format_prefix("../../etc/passwd"), "etcpasswd");
        assert_eq!(string_format_prefix("a b\tc"), "abc");
    }

    #[test]
    fn prefix_sanitizer_falls_back_to_photo() {
        assert_eq!(string_format_prefix(""), "photo");
        assert_eq!(string_format_prefix("!!!"), "photo");
        assert_eq!(string_format_prefix("../.."), "photo");
        assert_eq!(string_format_prefix("///"), "photo");
    }

    #[test]
    fn prefix_sanitizer_keeps_unicode_alnum() {
        // Rust 的 is_alphanumeric 对 CJK 同样为真
        assert_eq!(string_format_prefix("照片1"), "照片1");
    }

    // ---------- config_apply_settings_to_defaults ----------

    #[test]
    fn apply_settings_overlays_without_type_check() {
        let defaults = config_fetch_default();
        let settings = json!({ "language": "ko-KR", "cameraWidth": "not-a-number" });
        let merged = config_apply_settings_to_defaults(&defaults, &settings);
        assert_eq!(merged["language"], "ko-KR");
        assert_eq!(merged["cameraWidth"], "not-a-number", "紧急恢复路径不做类型校验");
        assert_eq!(merged["themeMode"], "light");
    }

    #[test]
    fn apply_settings_adds_new_keys() {
        let defaults = config_fetch_default();
        let merged = config_apply_settings_to_defaults(&defaults, &json!({ "telemetryEnabled": false }));
        assert_eq!(merged["telemetryEnabled"], false);
    }

    #[test]
    fn apply_settings_handles_non_object() {
        let defaults = config_fetch_default();
        let merged = config_apply_settings_to_defaults(&defaults, &json!("garbage"));
        assert_eq!(merged, defaults);
        let merged2 = config_apply_settings_to_defaults(&defaults, &json!(null));
        assert_eq!(merged2, defaults);
    }

    // ---------- write_atomic ----------

    #[test]
    fn write_atomic_creates_file_and_leaves_no_temp() {
        let dir = std::env::temp_dir().join(format!("vst_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let final_path = dir.join("config.json");
        let temp_path = final_path.with_extension("json.tmp");
        let value = json!({ "a": 1, "b": [1, 2, 3] });

        write_atomic(&temp_path, &final_path, &value).unwrap();

        assert!(final_path.exists());
        assert!(!temp_path.exists(), "临时文件必须被 rename 移走");
        let content = std::fs::read_to_string(&final_path).unwrap();
        let parsed: serde_json::Value = serde_json::from_str(&content).unwrap();
        assert_eq!(parsed, value);
        // 美化输出（缩进）
        assert!(content.contains("\n  "));

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn write_atomic_overwrites_existing() {
        let dir = std::env::temp_dir().join(format!("vst_test_ow_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let final_path = dir.join("config.json");
        let temp_path = final_path.with_extension("json.tmp");

        write_atomic(&temp_path, &final_path, &json!({ "v": 1 })).unwrap();
        write_atomic(&temp_path, &final_path, &json!({ "v": 2 })).unwrap();

        let content: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&final_path).unwrap()).unwrap();
        assert_eq!(content["v"], 2);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn write_atomic_reports_error_when_temp_dir_missing() {
        let dir = std::env::temp_dir().join(format!("vst_test_missing_{}", std::process::id()));
        std::fs::remove_dir_all(&dir).ok();
        let final_path = dir.join("config.json");
        let temp_path = final_path.with_extension("json.tmp");
        let result = write_atomic(&temp_path, &final_path, &json!({ "a": 1 }));
        assert!(result.is_err());
    }

    // ---------- config_backup_corrupted ----------

    #[test]
    fn backup_corrupted_copies_with_timestamped_name() {
        let dir = std::env::temp_dir().join(format!("vst_test_bak_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let config_path = dir.join("config.json");
        std::fs::write(&config_path, "{ broken json").unwrap();

        config_backup_corrupted(&config_path);

        let backups: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .map(|e| e.file_name().to_string_lossy().to_string())
            .filter(|n| n.starts_with("config.json.corrupted_"))
            .collect();
        assert_eq!(backups.len(), 1);
        let backup_content = std::fs::read_to_string(dir.join(&backups[0])).unwrap();
        assert_eq!(backup_content, "{ broken json");
        std::fs::remove_dir_all(&dir).ok();
    }
}
