/**
 * 更新模块 — 版本检查、下载、安装
 */

let _unlistenProgress = null;

export const PLATFORM_PATTERNS = {
  windows: /\.(exe|msi)$/i,
  linux: /\.(deb|AppImage)$/i,
  macos: /\.dmg$/i,
};

export function getPlatformPattern(platform) {
  return PLATFORM_PATTERNS[platform] || /\.(exe|msi|deb|AppImage|dmg)$/i;
}

// 注：原 formatFileSize 无任何调用方（界面未展示下载体积），已移除

export function findAsset(release, platform) {
  if (!release || !release.assets || !release.assets.length) return null;
  const pattern = getPlatformPattern(platform);
  return release.assets.find(a => pattern.test(a.name)) || release.assets[0];
}

export async function checkForUpdate(channel = 'stable') {
  const { invoke } = window.__TAURI__.core;
  const currentVersion = await invoke('app_fetch_version');
  const result = await invoke('update_fetch_check', { channel });
  return { currentVersion, result };
}

export async function startDownload(release, platform, mirrorUrl = '') {
  const { invoke } = window.__TAURI__.core;
  const asset = findAsset(release, platform);
  if (!asset) throw new Error('No matching asset found for platform');
  return await invoke('update_download_file', {
    url: asset.browser_download_url,
    fileName: asset.name,
    mirrorUrl,
    versionTag: release.tag_name,
  });
}

export async function installDownload(filePath) {
  const { invoke } = window.__TAURI__.core;
  await invoke('update_install_release', { filePath });
}

// 注：原 cancelDownload 无调用方（取消由 Rust 侧 DOWNLOAD_CANCELLED 与 JS 侧
// 直接 invoke('update_download_cancel') 完成），已移除

export async function onProgress(callback) {
  if (_unlistenProgress) _unlistenProgress();
  const { listen } = window.__TAURI__.event;
  _unlistenProgress = await listen('update-download-progress', (event) => {
    callback(event.payload);
  });
}

export function offProgress() {
  if (_unlistenProgress) {
    _unlistenProgress();
    _unlistenProgress = null;
  }
}
