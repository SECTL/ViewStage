/**
 * 摄像头流复用判定（主窗口 / 设置窗 / OOBE 共用）
 *
 * 同一摄像头反复 getUserMedia 会触发硬件重开、指示灯闪烁和数百毫秒延迟，
 * 还可能让另一窗口的流被抢占。这里统一按轨道实际 deviceId 判定能否复用已有流。
 */

/** 读取视频轨道及其实际设备 ID、存活状态 */
export function stream_track_info(stream) {
    const track = stream?.getVideoTracks?.()?.[0] || null;
    if (!track) return { track: null, deviceId: null, live: false };
    let deviceId = null;
    try { deviceId = track.getSettings?.()?.deviceId || null; } catch (_) {}
    return {
        track,
        deviceId,
        live: track.readyState !== 'ended',
    };
}

/** 读取轨道当前实际分辨率 */
export function stream_resolution(stream) {
    const { track } = stream_track_info(stream);
    const s = track?.getSettings?.() || {};
    const w = Number(s.width);
    const h = Number(s.height);
    return (Number.isFinite(w) && w > 0 && Number.isFinite(h) && h > 0) ? { w, h } : null;
}

/**
 * 已有流能否直接复用于目标设备。
 * - 目标设备为空：任意存活流都可复用（默认设备场景）；
 * - 目标设备非空：必须能读到实际 deviceId 且与目标一致，读不到时保守地不复用。
 */
export function can_reuse_camera_stream(stream, targetDeviceId) {
    const { track, deviceId, live } = stream_track_info(stream);
    if (!track || !live) return false;
    if (!targetDeviceId) return true;
    return Boolean(deviceId) && deviceId === targetDeviceId;
}
