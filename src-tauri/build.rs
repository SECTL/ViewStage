use std::path::PathBuf;

/// 构建身份声明（`src-tauri/build-info.json`）
///
/// ```json
/// { "prerelease": false, "beta": 0 }
/// ```
///
/// `prerelease: false` = 正式版，tag 固定 `v{CARGO_PKG_VERSION}`；
/// `prerelease: true` = 预发布版，`beta` 指明第几个，tag 为
/// `v{CARGO_PKG_VERSION}-Beta{beta}`。
fn emit_build_tag() {
    let manifest_dir =
        PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR 未设置"));
    let decl_path = manifest_dir.join("build-info.json");

    println!("cargo:rerun-if-changed={}", decl_path.display());
    println!("cargo:rerun-if-env-changed=VIEWSTAGE_BUILD_TAG");

    // 1) CI / 临时覆盖优先
    if let Ok(tag) = std::env::var("VIEWSTAGE_BUILD_TAG") {
        let tag = tag.trim().to_string();
        if !tag.is_empty() {
            println!("cargo:rustc-env=VIEWSTAGE_BUILD_TAG={}", tag);
            return;
        }
    }

    let version = env!("CARGO_PKG_VERSION");
    let fallback = format!("v{}", version);

    let raw = std::fs::read_to_string(&decl_path).unwrap_or_else(|e| {
        panic!(
            "读不到构建身份声明 {}：{}\n\
             请在 src-tauri/ 下创建 build-info.json，内容如 {{\"prerelease\": false, \"beta\": 0}}",
            decl_path.display(),
            e
        )
    });

    let json: serde_json::Value = serde_json::from_str(&raw).unwrap_or_else(|e| {
        panic!(
            "build-info.json 解析失败：{}\n\
             合法内容如 {{\"prerelease\": false, \"beta\": 0}}",
            e
        )
    });

    let prerelease = json
        .get("prerelease")
        .and_then(|v| v.as_bool())
        .unwrap_or_else(|| {
            panic!(
                "build-info.json 的 `prerelease` 必须是布尔值（true = 预发布版，false = 正式版）"
            )
        });

    let tag = if prerelease {
        let beta = json
            .get("beta")
            .and_then(|v| v.as_u64())
            .unwrap_or_else(|| {
                panic!(
                    "build-info.json 声明了 prerelease: true，就必须给出 `beta`（第几个预发布）"
                )
            });
        assert!(
            beta >= 1,
            "build-info.json 的 `beta` 是第几个预发布，必须 >= 1；\
             想发正式版请把 prerelease 改成 false"
        );
        format!("v{}-Beta{}", version, beta)
    } else {
        fallback
    };

    println!("cargo:rustc-env=VIEWSTAGE_BUILD_TAG={}", tag);
}

fn main() {
    emit_build_tag();
    tauri_build::build()
}
