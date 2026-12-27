// image_processing.rs — 图像编解码与旋转处理
// 提供 base64 图像数据加载、解码及 Tauri IPC 旋转命令

use image::DynamicImage;
use base64::{Engine as _, engine::general_purpose};

/// 单次加载的图像最大字节数（50MB）
const MAX_IMAGE_SIZE: usize = 50 * 1024 * 1024;

/// 从 base64 数据加载图像
///
/// # 参数
/// * `image_data` — 含 data:image 前缀或纯 base64 的图片数据
///
/// # 返回值
/// * `Ok(DynamicImage)` — 解码后的图像对象
///
/// # 异常
/// * base64 解析失败
/// * 图像格式不支持或数据损坏
/// * 分辨率宽高为零
pub fn image_load_base64(image_data: &str) -> Result<DynamicImage, String> {
    let base64_data = if image_data.starts_with("data:image") {
        image_data.split(',')
            .nth(1)
            .ok_or("Invalid base64 image data")?
            .to_string()
    } else {
        image_data.to_string()
    };
    
    if base64_data.len() > MAX_IMAGE_SIZE * 4 / 3 {
        return Err("Image data too large (max 50MB)".to_string());
    }
    
    let decoded = general_purpose::STANDARD
        .decode(&base64_data)
        .map_err(|e| format!("Failed to decode base64: {}", e))?;
    
    let img = image::load_from_memory(&decoded)
        .map_err(|e| format!("Failed to load image: {}", e))?;
    
    if img.width() == 0 || img.height() == 0 {
        return Err("Invalid image dimensions: width or height is zero".to_string());
    }
    
    Ok(img)
}

/// 从 base64 数据提取原始字节
///
/// # 参数
/// * `image_data` — 含 data:image 前缀或纯 base64 的图片数据
///
/// # 返回值
/// * `Ok(Vec<u8>)` — 解码后的原始图像字节
///
/// # 异常
/// * base64 解析失败
pub fn image_fetch_base64_data(image_data: &str) -> Result<Vec<u8>, String> {
    let base64_data = if image_data.starts_with("data:image") {
        image_data.split(',')
            .nth(1)
            .ok_or("Invalid base64 image data")?
    } else {
        image_data
    };
    
    general_purpose::STANDARD
        .decode(base64_data)
        .map_err(|e| format!("Failed to decode base64: {}", e))
}

/// 按魔数字节检测图片 MIME（识别失败时按扩展名回退）
///
/// # 参数
/// * `bytes` — 文件原始字节
/// * `path` — 文件路径（扩展名回退用，可缺省）
///
/// # 返回值
/// * MIME 字符串（如 "image/png"）；魔数与扩展名都无法识别时默认 "image/jpeg"
pub fn image_detect_mime(bytes: &[u8], path: Option<&std::path::Path>) -> &'static str {
    // 魔数优先（改过扩展名的文件也能正确归类）
    if bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
        return "image/jpeg";
    }
    if bytes.starts_with(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]) {
        return "image/png";
    }
    if bytes.starts_with(b"GIF8") {
        return "image/gif";
    }
    if bytes.starts_with(b"BM") {
        return "image/bmp";
    }
    if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        return "image/webp";
    }
    if bytes.starts_with(b"II*\0") || bytes.starts_with(b"MM\0*") {
        return "image/tiff";
    }
    // 扩展名回退
    let ext = path
        .and_then(|p| p.extension())
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    match ext.as_str() {
        "jpg" | "jpeg" => "image/jpeg",
        "png" => "image/png",
        "gif" => "image/gif",
        "bmp" => "image/bmp",
        "webp" => "image/webp",
        "tif" | "tiff" => "image/tiff",
        _ => "image/jpeg",
    }
}

/// 读取图片文件并编码为 data URL（原生文件对话框导入路径用）
///
/// 背景：部分 WebView2 版本对 `input[type=file].click()` 静默抑制（前端日志正常
/// 但对话框不弹出，参见 chromium#330663542 同类问题）。改用 tauri-plugin-dialog
/// 的原生对话框取得路径后，由 Rust 侧把文件读成 data URL——前端后续流程
/// （Image 探测、imageList 条目、侧边栏）与 blob URL 完全等价。
///
/// # 参数
/// * `path` — 图片文件绝对路径（原生对话框返回）
///
/// # 返回值
/// * `Ok(String)` — `data:<mime>;base64,<数据>`
///
/// # 异常
/// * 文件不存在 / 无法读取
/// * 文件超过 MAX_IMAGE_SIZE（50MB，与 image_load_base64 同上限）
pub fn image_read_file_as_data_url(path: &str) -> Result<String, String> {
    let p = std::path::Path::new(path);
    let meta = std::fs::metadata(p)
        .map_err(|e| format!("无法读取文件信息: {}", e))?;
    if meta.len() as usize > MAX_IMAGE_SIZE {
        return Err(format!(
            "图片文件过大（{} MB，上限 {} MB）",
            meta.len() / (1024 * 1024),
            MAX_IMAGE_SIZE / (1024 * 1024)
        ));
    }
    let bytes = std::fs::read(p)
        .map_err(|e| format!("读取文件失败: {}", e))?;
    let mime = image_detect_mime(&bytes, Some(p));
    Ok(format!(
        "data:{};base64,{}",
        mime,
        general_purpose::STANDARD.encode(&bytes)
    ))
}

/// Tauri IPC 命令：读取图片文件 → data URL（原生对话框导入路径，见 image_read_file_as_data_url）
///
/// # 参数
/// * `path` — 图片文件绝对路径
///
/// # 返回值
/// * `Ok(String)` — `data:<mime>;base64,<数据>`
#[tauri::command]
pub fn image_read_data_url(path: String) -> Result<String, String> {
    image_read_file_as_data_url(&path)
}

/// Tauri IPC 命令：将图像按方向旋转
///
/// # 参数
/// * `image_data` — base64 编码的图片数据（含 data:image 前缀）
/// * `direction` — 旋转方向，"left" 为逆时针 270 度，其他值为顺时针 90 度
///
/// # 返回值
/// * `Ok(String)` — 旋转后的 base64 编码 PNG 图片数据
///
/// # 异常
/// * base64 解析失败
/// * 图像格式不支持
#[tauri::command]
pub fn image_update_rotation(image_data: String, direction: String) -> Result<String, String> {
    let img = image_load_base64(&image_data)?;
    
    let rotated = if direction == "left" {
        img.rotate270()
    } else {
        img.rotate90()
    };
    
    let mut buffer = Vec::new();
    rotated
        .write_to(&mut std::io::Cursor::new(&mut buffer), image::ImageFormat::Png)
        .map_err(|e| format!("Failed to encode rotated image: {}", e))?;
    
    let result = format!("data:image/png;base64,{}", general_purpose::STANDARD.encode(&buffer));
    
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use base64::engine::general_purpose;
    use image::GenericImageView;

    /// 生成一张 width×height 的 RGB 测试图（带渐变像素，保证旋转前后可区分）
    fn make_test_png(width: u32, height: u32) -> Vec<u8> {
        let mut img = image::RgbImage::new(width, height);
        for (x, y, pixel) in img.enumerate_pixels_mut() {
            let r = (x * 255 / width.max(1)) as u8;
            let g = (y * 255 / height.max(1)) as u8;
            *pixel = image::Rgb([r, g, 128]);
        }
        let dynamic = DynamicImage::ImageRgb8(img);
        let mut buf = Vec::new();
        dynamic
            .write_to(&mut std::io::Cursor::new(&mut buf), image::ImageFormat::Png)
            .unwrap();
        buf
    }

    fn png_data_uri(width: u32, height: u32) -> String {
        format!(
            "data:image/png;base64,{}",
            general_purpose::STANDARD.encode(make_test_png(width, height))
        )
    }

    fn png_raw_base64(width: u32, height: u32) -> String {
        general_purpose::STANDARD.encode(make_test_png(width, height))
    }

    // ==================== image_load_base64 ====================

    #[test]
    fn load_base64_accepts_data_uri_prefixed_png() {
        let uri = png_data_uri(4, 2);
        let img = image_load_base64(&uri).expect("data URI PNG should decode");
        assert_eq!((img.width(), img.height()), (4, 2));
    }

    #[test]
    fn load_base64_accepts_bare_base64_without_prefix() {
        let raw = png_raw_base64(3, 3);
        let img = image_load_base64(&raw).expect("bare base64 PNG should decode");
        assert_eq!((img.width(), img.height()), (3, 3));
    }

    #[test]
    fn load_base64_rejects_garbage_bytes() {
        let err = image_load_base64("data:image/png;base64,aGVsbG8=").unwrap_err();
        assert!(
            err.contains("Failed to load image") || err.contains("Failed to decode base64"),
            "unexpected error: {}",
            err
        );
    }

    #[test]
    fn load_base64_rejects_invalid_base64_payload() {
        let err = image_load_base64("data:image/png;base64,!!!not base64!!!").unwrap_err();
        assert!(err.contains("Failed to decode base64"), "got: {}", err);
    }

    #[test]
    fn load_base64_rejects_non_image_base64() {
        // 合法 base64，但不是图片
        let payload = general_purpose::STANDARD.encode(b"plain text, definitely not an image");
        let err = image_load_base64(&format!("data:image/png;base64,{}", payload)).unwrap_err();
        assert!(err.contains("Failed to load image"), "got: {}", err);
    }

    #[test]
    fn load_base64_empty_input_is_error() {
        let err = image_load_base64("").unwrap_err();
        assert!(!err.is_empty());
    }

    #[test]
    fn load_base64_rejects_oversized_payload() {
        // 超过 50MB 上限的伪 base64（远超 MAX_IMAGE_SIZE * 4 / 3）
        let huge = "A".repeat(80 * 1024 * 1024);
        let err = image_load_base64(&huge).unwrap_err();
        assert!(err.contains("too large"), "got: {}", err);
    }

    #[test]
    fn load_base64_accepts_maximum_sized_boundary_payload() {
        // 略小于上限的长度应通过大小检查（随后因内容无效在解码/解析阶段失败）
        let near_limit = "A".repeat(MAX_IMAGE_SIZE * 4 / 3 - 100);
        let err = image_load_base64(&near_limit).unwrap_err();
        assert!(
            !err.contains("too large"),
            "payload just under the limit must pass the size gate, got: {}",
            err
        );
    }

    #[test]
    fn load_base64_jpeg_data_uri_decodes() {
        // 用 image crate 生成 JPEG data URI，验证非 PNG 格式也可加载
        let mut jpeg_buf = Vec::new();
        DynamicImage::ImageRgb8(image::RgbImage::new(5, 5))
            .write_to(&mut std::io::Cursor::new(&mut jpeg_buf), image::ImageFormat::Jpeg)
            .unwrap();
        let uri = format!(
            "data:image/jpeg;base64,{}",
            general_purpose::STANDARD.encode(&jpeg_buf)
        );
        let img = image_load_base64(&uri).expect("JPEG data URI should decode");
        assert_eq!((img.width(), img.height()), (5, 5));
    }

    // ==================== image_fetch_base64_data ====================

    #[test]
    fn fetch_base64_data_strips_data_uri_prefix() {
        let png = make_test_png(2, 2);
        let uri = format!("data:image/png;base64,{}", general_purpose::STANDARD.encode(&png));
        let bytes = image_fetch_base64_data(&uri).expect("should decode");
        assert_eq!(bytes, png);
    }

    #[test]
    fn fetch_base64_data_accepts_bare_base64() {
        let png = make_test_png(2, 1);
        let raw = general_purpose::STANDARD.encode(&png);
        let bytes = image_fetch_base64_data(&raw).expect("should decode");
        assert_eq!(bytes, png);
    }

    #[test]
    fn fetch_base64_data_rejects_invalid_base64() {
        let err = image_fetch_base64_data("###").unwrap_err();
        assert!(err.contains("Failed to decode base64"), "got: {}", err);
    }

    #[test]
    fn fetch_base64_data_handles_empty_payload() {
        let bytes = image_fetch_base64_data("").expect("empty base64 should decode to empty vec");
        assert!(bytes.is_empty());
    }

    #[test]
    fn fetch_base64_data_url_safe_after_data_prefix_with_commas_in_payload() {
        // split(',').nth(1) 只取第一段：验证含多个逗号的畸形 data URI 不会 panic
        let result = image_fetch_base64_data("data:image/png;base64,AAAA,BBBB");
        // "AAAA" 是合法 base64 -> Ok，多出的逗号被忽略
        assert!(result.is_ok());
    }

    // ==================== image_update_rotation ====================

    #[test]
    fn rotate_right_swaps_dimensions_and_keeps_png_data_uri() {
        let uri = png_data_uri(6, 3);
        let result = image_update_rotation(uri, "right".to_string()).unwrap();
        assert!(result.starts_with("data:image/png;base64,"), "got: {}", &result[..30.min(result.len())]);
        let img = image_load_base64(&result).unwrap();
        assert_eq!((img.width(), img.height()), (3, 6), "rotate90 must swap w/h");
    }

    #[test]
    fn rotate_default_direction_is_right() {
        // 任意非 "left" 的方向均按顺时针 90 度处理
        for direction in ["right", "up", "", "LEFT", "clockwise"] {
            let uri = png_data_uri(6, 3);
            let result = image_update_rotation(uri, direction.to_string()).unwrap();
            let img = image_load_base64(&result).unwrap();
            assert_eq!((img.width(), img.height()), (3, 6), "direction {:?} should behave like rotate90", direction);
        }
    }

    #[test]
    fn rotate_left_swaps_dimensions() {
        let uri = png_data_uri(6, 3);
        let result = image_update_rotation(uri, "left".to_string()).unwrap();
        let img = image_load_base64(&result).unwrap();
        assert_eq!((img.width(), img.height()), (3, 6), "rotate270 must swap w/h");
    }

    #[test]
    fn rotate_left_and_right_produce_different_pixels() {
        let uri = png_data_uri(8, 4);
        let left = image_update_rotation(uri.clone(), "left".to_string()).unwrap();
        let right = image_update_rotation(uri, "right".to_string()).unwrap();
        assert_ne!(left, right, "left and right rotations must differ on a non-square image");

        let left_img = image_load_base64(&left).unwrap();
        let right_img = image_load_base64(&right).unwrap();
        // 左上角像素应不同（渐变图）
        let lp = left_img.get_pixel(0, 0).0;
        let rp = right_img.get_pixel(0, 0).0;
        assert_ne!(lp, rp, "top-left pixel must differ between left/right rotation");
    }

    #[test]
    fn rotate_square_image_keeps_dimensions() {
        let uri = png_data_uri(4, 4);
        let result = image_update_rotation(uri, "left".to_string()).unwrap();
        let img = image_load_base64(&result).unwrap();
        assert_eq!((img.width(), img.height()), (4, 4));
    }

    #[test]
    fn rotate_one_pixel_wide_image() {
        let uri = png_data_uri(1, 5);
        let result = image_update_rotation(uri, "right".to_string()).unwrap();
        let img = image_load_base64(&result).unwrap();
        assert_eq!((img.width(), img.height()), (5, 1));
    }

    #[test]
    fn rotate_returns_valid_png_for_all_direction_inputs() {
        for direction in ["left", "right", "up", "down", "", "任意字符串"] {
            let uri = png_data_uri(3, 2);
            let result = image_update_rotation(uri, direction.to_string())
                .unwrap_or_else(|e| panic!("direction {:?} failed: {}", direction, e));
            assert!(result.starts_with("data:image/png;base64,"));
            let img = image_load_base64(&result).unwrap();
            assert_eq!((img.width(), img.height()), (2, 3));
        }
    }

    #[test]
    fn rotate_invalid_image_returns_error() {
        let err = image_update_rotation("data:image/png;base64,@@@".to_string(), "left".to_string()).unwrap_err();
        assert!(
            err.contains("decode") || err.contains("load"),
            "got: {}",
            err
        );
    }

    // ==================== image_detect_mime ====================

    #[test]
    fn detect_mime_from_magic_bytes() {
        let png = [0x89u8, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
        assert_eq!(image_detect_mime(&png, None), "image/png");
        let jpg = [0xFFu8, 0xD8, 0xFF, 0xE0];
        assert_eq!(image_detect_mime(&jpg, None), "image/jpeg");
        assert_eq!(image_detect_mime(b"GIF89a....", None), "image/gif");
        assert_eq!(image_detect_mime(b"BM....", None), "image/bmp");
        assert_eq!(image_detect_mime(b"RIFF....WEBPxxxx", None), "image/webp");
        assert_eq!(image_detect_mime(b"II*\0....", None), "image/tiff");
        assert_eq!(image_detect_mime(b"MM\0*....", None), "image/tiff");
        // RIFF 但不是 WEBP → 不命中 webp 魔数
        assert_ne!(image_detect_mime(b"RIFF....AVI xxxx", None), "image/webp");
    }

    #[test]
    fn detect_mime_extension_fallback() {
        let unknown = b"not-an-image-format-at-all";
        assert_eq!(
            image_detect_mime(unknown, Some(std::path::Path::new("a.png"))),
            "image/png"
        );
        // 扩展名大小写不敏感
        assert_eq!(
            image_detect_mime(unknown, Some(std::path::Path::new("a.JPG"))),
            "image/jpeg"
        );
        // 魔数与扩展名都无法识别 → 默认 jpeg
        assert_eq!(image_detect_mime(unknown, None), "image/jpeg");
        assert_eq!(
            image_detect_mime(unknown, Some(std::path::Path::new("a.xyz"))),
            "image/jpeg"
        );
    }

    // ==================== image_read_file_as_data_url ====================

    #[test]
    fn read_file_as_data_url_missing_file_is_error() {
        let missing = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("definitely-missing-file.png");
        let err = image_read_file_as_data_url(missing.to_str().unwrap()).unwrap_err();
        assert!(
            err.contains("无法读取文件信息") || err.contains("读取文件失败"),
            "got: {}",
            err
        );
    }

    #[test]
    fn read_file_as_data_url_roundtrip() {
        // 写真实 PNG 到临时文件 → 读回 data URL → 解码后字节一致
        let png_bytes = general_purpose::STANDARD
            .decode(png_raw_base64(2, 2))
            .unwrap();
        let mut tmp = std::env::temp_dir();
        tmp.push(format!(
            "viewstage_test_{}_{}.png",
            std::process::id(),
            line!()
        ));
        std::fs::write(&tmp, &png_bytes).unwrap();
        let result = image_read_file_as_data_url(tmp.to_str().unwrap()).unwrap();
        assert!(
            result.starts_with("data:image/png;base64,"),
            "got: {}",
            &result[..30.min(result.len())]
        );
        let back = image_fetch_base64_data(&result).unwrap();
        assert_eq!(back, png_bytes, "roundtrip bytes must match");
        std::fs::remove_file(&tmp).ok();
    }

    #[test]
    fn read_file_as_data_url_detects_jpeg_by_magic_not_extension() {
        // 扩展名是 .png 但内容是 JPEG 魔数 → 按魔数归类为 jpeg
        let jpg = [0xFFu8, 0xD8, 0xFF, 0xE0, 0x00, 0x01];
        let mut tmp = std::env::temp_dir();
        tmp.push(format!(
            "viewstage_test_mime_{}_{}.png",
            std::process::id(),
            line!()
        ));
        std::fs::write(&tmp, &jpg).unwrap();
        let result = image_read_file_as_data_url(tmp.to_str().unwrap()).unwrap();
        assert!(result.starts_with("data:image/jpeg;base64,"), "got: {}", &result[..30.min(result.len())]);
        std::fs::remove_file(&tmp).ok();
    }
}
