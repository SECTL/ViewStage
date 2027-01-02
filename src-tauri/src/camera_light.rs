use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, LazyLock, Mutex, OnceLock};
use std::thread;
use std::time::{Duration, Instant};
use tauri::Emitter;

// 支持的展台文档摄像头 USB VID / PID 列表
const CAMERA_VID: u16 = 0x1FF7;
const CAMERA_PIDS: &[u16] = &[
    0x0F16, 0x0F18, 0x0F6E, 0x0F56,
    0x0F59, 0x0F63, 0x0F6F, 0x0F81,
    0x0F05, 0x0F51, 0x0F4E, 0x0F64,
];

// 展台补光灯开命令（8B）+ 默认亮度 50(0x32)
const CMD_LIGHT_ON: [u8; 9] = [0xAA, 0xBB, 0xCC, 0x02, 0x02, 0x02, 0x00, 0x01, 0x32];
// 展台补光灯关命令
const CMD_LIGHT_OFF: [u8; 9] = [0xAA, 0xBB, 0xCC, 0x02, 0x02, 0x02, 0x00, 0x00, 0x00];
// 展台补光灯状态查询命令
const CMD_GET_LIGHT_STATE: [u8; 4] = [0xAA, 0xBB, 0xCC, 0x02];
// 标定态准备 / 标定完成命令，应答 MainCmd(Data[2]) == 8
const CMD_PREPARE_CALIBRATE: [u8; 8] = [0xAA, 0xBB, 0xCC, 0x08, 0x00, 0x01, 0x00, 0x00];
const CMD_CALIBRATE_FINISH: [u8; 5] = [0xAA, 0xBB, 0xCC, 0x08, 0x02];
const CALIBRATE_RESPONSE_TIMEOUT: Duration = Duration::from_secs(5);

/// HID 读取超时（毫秒）：避免阻塞读导致无法响应退出标志与周期轮询
const LIGHT_READ_TIMEOUT_MS: i32 = 200;
/// 主动轮询硬件灯状态的间隔：兜底物理按键不主动上报或上报丢失的情况
const LIGHT_POLL_INTERVAL: Duration = Duration::from_millis(1000);
/// 等待单次 HID 状态应答的超时
const LIGHT_STATE_TIMEOUT: Duration = Duration::from_millis(600);

const REPORT_HEADER: [u8; 2] = [0xBB, 0xCC];
const MAIN_CMD_LIGHT: u8 = 0x02;
const MAIN_CMD_LIGHT_NOTIFY: u8 = 0x05;
const MAIN_CMD_CALIBRATE: u8 = 0x08;

static APP_HANDLE: OnceLock<tauri::AppHandle> = OnceLock::new();

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct LightState {
    is_on: bool,
    level: u8,
}

struct Monitor {
    running: Arc<AtomicBool>,
    calibrating: Arc<AtomicBool>,
    state: Arc<Mutex<LightState>>,
    signal: Arc<(Mutex<u64>, Condvar)>,
    pid: u16,
    _thread: thread::JoinHandle<()>,
}

static MONITOR: LazyLock<Mutex<Option<Monitor>>> = LazyLock::new(|| Mutex::new(None));
static CALIBRATE_SIGNAL: LazyLock<(Mutex<u64>, Condvar)> = LazyLock::new(|| (Mutex::new(0), Condvar::new()));

/// 应用启动时初始化 AppHandle，保证任何路径下监控线程都能向前端广播状态
pub fn init_app(app: &tauri::AppHandle) {
    let _ = APP_HANDLE.set(app.clone());
}

fn notify_calibrate_response() {
    let (mutex, cvar) = &*CALIBRATE_SIGNAL;
    if let Ok(mut count) = mutex.lock() {
        *count += 1;
        cvar.notify_all();
    }
}

fn calibrate_signal_count() -> Result<u64, String> {
    let (mutex, _) = &*CALIBRATE_SIGNAL;
    mutex.lock().map(|c| *c).map_err(|e| format!("Lock failure: {}", e))
}

fn wait_calibrate_response(before: u64, timeout: Duration) -> Result<(), String> {
    let (mutex, cvar) = &*CALIBRATE_SIGNAL;
    let count = mutex.lock().map_err(|e| format!("Lock failure: {}", e))?;
    let (count, _) = cvar.wait_timeout_while(count, timeout, |c| *c <= before)
        .map_err(|e| format!("Lock failure: {}", e))?;
    if *count > before { Ok(()) } else { Err("Calibrate response timeout".to_string()) }
}

/// 解析 HID 上报头，返回 (有效数据起始偏移, MainCmd)。
/// 兼容带 1 字节 Report ID 前缀的报告（部分 hidapi 后端会保留该字节）。
fn parse_report(buf: &[u8]) -> Option<(usize, u8)> {
    for offset in 0..=1 {
        // offset=1 时排除以 0xAA 开头的命令回显（AA BB CC ...）
        if buf.len() >= offset + 3
            && buf[offset] == REPORT_HEADER[0]
            && buf[offset + 1] == REPORT_HEADER[1]
            && (offset == 0 || buf[0] != 0xAA)
        {
            return Some((offset, buf[offset + 2]));
        }
    }
    None
}

/// 解析补光灯状态：MainCmd 后第 4 字节 (offset+6) 为开关，0x00=关、0x01=开。
/// 非法值返回 None，避免误判。
fn parse_light_state(buf: &[u8], offset: usize) -> Option<LightState> {
    if buf.len() < offset + 7 {
        return None;
    }
    let is_on = match buf[offset + 6] {
        0x00 => false,
        0x01 => true,
        _ => return None,
    };
    let level = buf.get(offset + 7).copied().unwrap_or(0);
    Some(LightState { is_on, level })
}

fn is_light_state_cmd(cmd: u8) -> bool {
    matches!(cmd, MAIN_CMD_LIGHT | MAIN_CMD_LIGHT_NOTIFY)
}

fn update_light_state(state: &Arc<Mutex<LightState>>, next: LightState) -> bool {
    match state.lock() {
        Ok(mut s) => {
            let changed = *s != next;
            *s = next;
            changed
        }
        Err(_) => false,
    }
}

fn notify_light_signal(signal: &Arc<(Mutex<u64>, Condvar)>) {
    let (mutex, cvar) = &**signal;
    if let Ok(mut count) = mutex.lock() {
        *count += 1;
        cvar.notify_all();
    }
}

fn signal_count(signal: &Arc<(Mutex<u64>, Condvar)>) -> u64 {
    let (mutex, _) = &**signal;
    mutex.lock().map(|c| *c).unwrap_or(0)
}

fn wait_light_signal(signal: &Arc<(Mutex<u64>, Condvar)>, before: u64, timeout: Duration) -> bool {
    let (mutex, cvar) = &**signal;
    let Ok(count) = mutex.lock() else { return false; };
    match cvar.wait_timeout_while(count, timeout, |c| *c <= before) {
        Ok((count, _)) => *count > before,
        Err(_) => false,
    }
}

fn emit_light_changed(is_on: bool) {
    if let Some(app) = APP_HANDLE.get() {
        let _ = app.emit("camera-light-changed", serde_json::json!({"isOn": is_on}));
    } else {
        log::warn!("[camera-light] AppHandle not initialized, skip state event");
    }
}

/// 查找并打开第一个匹配的展台 HID 设备，返回 (device, pid)
fn device_find_and_open() -> Result<(hidapi::HidDevice, u16), String> {
    let api = hidapi::HidApi::new().map_err(|e| format!("HID init failure: {}", e))?;
    for &pid in CAMERA_PIDS {
        if let Ok(device) = api.open(CAMERA_VID, pid) {
            return Ok((device, pid));
        }
    }
    Err("No supported camera found".to_string())
}

fn with_monitor<T>(f: impl FnOnce(&Monitor) -> T) -> Result<T, String> {
    let guard = MONITOR.lock().map_err(|e| format!("Lock failure: {}", e))?;
    let m = guard.as_ref().ok_or("Monitor not started")?;
    if !m.running.load(Ordering::Relaxed) {
        return Err("Monitor thread stopped".to_string());
    }
    Ok(f(m))
}

fn cached_state(state: &Arc<Mutex<LightState>>) -> Result<(bool, u8), String> {
    let s = state.lock().map_err(|e| format!("Lock failure: {}", e))?;
    Ok((s.is_on, s.level))
}

/// 后台监控线程：读取 HID 上报、周期主动查询、解析灯状态并广播
fn monitor_thread_loop(
    device: hidapi::HidDevice,
    running: Arc<AtomicBool>,
    calibrating: Arc<AtomicBool>,
    state: Arc<Mutex<LightState>>,
    signal: Arc<(Mutex<u64>, Condvar)>,
) {
    let mut buf = [0u8; 64];
    // 启动后立即主动查询一次，避免被动等待硬件上报导致初始状态未知
    let mut last_poll = Instant::now() - LIGHT_POLL_INTERVAL;
    let result: Result<(), hidapi::HidError> = loop {
        if !running.load(Ordering::Relaxed) {
            break Ok(());
        }
        if !calibrating.load(Ordering::Relaxed) && last_poll.elapsed() >= LIGHT_POLL_INTERVAL {
            if let Err(e) = device.write(&CMD_GET_LIGHT_STATE) {
                break Err(e);
            }
            last_poll = Instant::now();
        }
        match device.read_timeout(&mut buf, LIGHT_READ_TIMEOUT_MS) {
            Ok(0) => continue,
            Ok(n) => {
                if let Some((offset, cmd)) = parse_report(&buf[..n]) {
                    if is_light_state_cmd(cmd) {
                        if let Some(next) = parse_light_state(&buf[..n], offset) {
                            let changed = update_light_state(&state, next);
                            notify_light_signal(&signal);
                            if changed {
                                log::debug!("[camera-light] state changed: isOn={}, level={}", next.is_on, next.level);
                                emit_light_changed(next.is_on);
                            }
                        }
                    } else if cmd == MAIN_CMD_CALIBRATE {
                        notify_calibrate_response();
                    }
                }
            }
            Err(e) => break Err(e),
        }
    };

    // 标记线程已退出，使 camera_light_start() 能检测到并重建
    running.store(false, Ordering::Relaxed);
    if result.is_err() {
        log::warn!("[camera-light] monitor thread exited due to read error");
    }
}

fn write_command(pid: u16, cmd: &[u8]) -> Result<(), String> {
    let api = hidapi::HidApi::new().map_err(|e| format!("HID init failure: {}", e))?;
    let device = api
        .open(CAMERA_VID, pid)
        .map_err(|e| format!("Open device for write failed: {}", e))?;
    device.write(cmd).map_err(|e| format!("Write failed: {}", e))?;
    Ok(())
}

/// 发送 HID 命令（临时打开设备）；若设备重插导致 PID 变化则用新 PID 重试
fn send_raw_command(cmd: &[u8]) -> Result<(), String> {
    let pid = with_monitor(|m| m.pid)?;
    match write_command(pid, cmd) {
        Ok(()) => Ok(()),
        Err(e) => {
            if let Ok((_, new_pid)) = device_find_and_open() {
                if new_pid != pid {
                    return write_command(new_pid, cmd);
                }
            }
            Err(e)
        }
    }
}

/// 启动后台监控（自动检测设备），监控线程启动后立即主动查询初始状态
fn camera_light_start() -> Result<(), String> {
    let mut guard = MONITOR.lock().map_err(|e| format!("Lock failure: {}", e))?;

    // 检查现有监控线程是否存活
    if let Some(ref m) = *guard {
        if m.running.load(Ordering::Relaxed) {
            return Ok(()); // 监控线程存活，无需重建
        }
        // 线程已死，清理旧 Monitor
        *guard = None;
    }

    let (device, pid) = device_find_and_open()?;
    let running = Arc::new(AtomicBool::new(true));
    let calibrating = Arc::new(AtomicBool::new(false));
    let state = Arc::new(Mutex::new(LightState { is_on: false, level: 0 }));
    let signal = Arc::new((Mutex::new(0u64), Condvar::new()));

    let t_running = running.clone();
    let t_calibrating = calibrating.clone();
    let t_state = state.clone();
    let t_signal = signal.clone();
    let thread = thread::Builder::new()
        .name("camera-light-monitor".into())
        .spawn(move || {
            monitor_thread_loop(device, t_running, t_calibrating, t_state, t_signal);
        })
        .map_err(|e| format!("Thread spawn failed: {}", e))?;

    *guard = Some(Monitor {
        running,
        calibrating,
        state,
        signal,
        pid,
        _thread: thread,
    });
    Ok(())
}

/// 主动查询一次硬件灯状态并等待应答；超时则返回最近一次缓存状态。
/// 无论是否启动过监控线程，都返回当前可得的真实状态。
fn camera_light_query_state() -> Result<(bool, u8), String> {
    camera_light_start()?;
    let (signal, state) = with_monitor(|m| (m.signal.clone(), m.state.clone()))?;
    let before = signal_count(&signal);
    send_raw_command(&CMD_GET_LIGHT_STATE)?;
    let _ = wait_light_signal(&signal, before, LIGHT_STATE_TIMEOUT);
    cached_state(&state)
}

fn camera_light_set(app: &tauri::AppHandle, on: bool) -> Result<(bool, u8), String> {
    init_app(app);
    camera_light_start()?;
    let (signal, state) = with_monitor(|m| (m.signal.clone(), m.state.clone()))?;
    let prev_on = cached_state(&state)?.0;
    let before = signal_count(&signal);
    let cmd = if on { &CMD_LIGHT_ON } else { &CMD_LIGHT_OFF };
    send_raw_command(cmd)?;

    // 等待设备对该命令的状态应答；未应答时主动补查一次
    if !wait_light_signal(&signal, before, LIGHT_STATE_TIMEOUT) {
        let before = signal_count(&signal);
        let _ = send_raw_command(&CMD_GET_LIGHT_STATE);
        let _ = wait_light_signal(&signal, before, LIGHT_STATE_TIMEOUT);
    }

    let (is_on, level) = cached_state(&state)?;
    // 硬件实际状态与期望不一致且监控线程未感知到变化时，补发事件纠正 UI
    if is_on != on && is_on == prev_on {
        emit_light_changed(is_on);
    }
    Ok((is_on, level))
}

/// 开灯，返回设备确认后的 (isOn, level)
pub fn camera_light_set_on(app: &tauri::AppHandle) -> Result<(bool, u8), String> {
    camera_light_set(app, true)
}

/// 关灯，返回设备确认后的 (isOn, level)
pub fn camera_light_set_off(app: &tauri::AppHandle) -> Result<(bool, u8), String> {
    camera_light_set(app, false)
}

/// 获取当前补光灯状态：启动监控并主动查询硬件，返回真实 (isOn, level)
pub fn camera_light_get_state(app: &tauri::AppHandle) -> Result<(bool, u8), String> {
    init_app(app);
    camera_light_query_state()
}

/// 发送标定态命令并等待设备应答（Data[2] == 8，与设备 DataReport 判定一致）
fn send_calibrate_command(cmd: &[u8]) -> Result<(), String> {
    let calibrating = with_monitor(|m| m.calibrating.clone())?;
    // 标定期间暂停主动轮询，避免干扰标定画面
    calibrating.store(true, Ordering::Relaxed);
    let before = calibrate_signal_count()?;
    let res = send_raw_command(cmd)
        .and_then(|_| wait_calibrate_response(before, CALIBRATE_RESPONSE_TIMEOUT));
    calibrating.store(false, Ordering::Relaxed);
    res
}

/// 让展台进入梯形标定状态（输出标定画面）
pub fn camera_calibrate_prepare(app: &tauri::AppHandle) -> Result<(), String> {
    init_app(app);
    camera_light_start()?;
    send_calibrate_command(&CMD_PREPARE_CALIBRATE)
}

/// 通知展台标定完成，退出标定状态
pub fn camera_calibrate_finish(app: &tauri::AppHandle) -> Result<(), String> {
    init_app(app);
    camera_light_start()?;
    send_calibrate_command(&CMD_CALIBRATE_FINISH)
}

/// 检测设备是否存在
pub fn camera_light_detect() -> bool {
    camera_light_pid().is_some()
}

/// 返回当前展台 HID 的 PID
pub fn camera_light_pid() -> Option<u16> {
    if let Ok(guard) = MONITOR.lock() {
        if let Some(ref m) = *guard {
            if m.running.load(Ordering::Relaxed) {
                return Some(m.pid);
            }
        }
    }
    if let Ok(api) = hidapi::HidApi::new() {
        for d in api.device_list() {
            if d.vendor_id() == CAMERA_VID && CAMERA_PIDS.contains(&d.product_id()) {
                return Some(d.product_id());
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn calibrate_commands_match_device_protocol() {
        assert_eq!(CMD_GET_LIGHT_STATE, [0xAA, 0xBB, 0xCC, 0x02]);
        assert_eq!(CMD_LIGHT_ON, [0xAA, 0xBB, 0xCC, 0x02, 0x02, 0x02, 0x00, 0x01, 0x32]);
        assert_eq!(CMD_LIGHT_OFF, [0xAA, 0xBB, 0xCC, 0x02, 0x02, 0x02, 0x00, 0x00, 0x00]);
        assert_eq!(CMD_PREPARE_CALIBRATE, [0xAA, 0xBB, 0xCC, 0x08, 0x00, 0x01, 0x00, 0x00]);
        assert_eq!(CMD_CALIBRATE_FINISH, [0xAA, 0xBB, 0xCC, 0x08, 0x02]);
        assert_eq!(CALIBRATE_RESPONSE_TIMEOUT.as_millis(), 5000);
    }

    #[test]
    fn parse_report_finds_header_at_offset_zero_or_one() {
        let plain = [0xBB, 0xCC, 0x02, 0x00, 0x00, 0x00, 0x01, 0x32];
        assert_eq!(parse_report(&plain), Some((0, 0x02)));
        let with_report_id = [0x00, 0xBB, 0xCC, 0x05, 0x00, 0x00, 0x00, 0x00, 0x00];
        assert_eq!(parse_report(&with_report_id), Some((1, 0x05)));
        assert_eq!(parse_report(&[0xAA, 0xBB, 0xCC, 0x02]), None);
        assert_eq!(parse_report(&[0xBB, 0xCC]), None);
    }

    #[test]
    fn parse_light_state_recognizes_on_off_and_rejects_invalid() {
        let on = [0xBB, 0xCC, 0x02, 0x00, 0x00, 0x00, 0x01, 0x32];
        assert_eq!(parse_light_state(&on, 0), Some(LightState { is_on: true, level: 0x32 }));
        let off = [0xBB, 0xCC, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00];
        assert_eq!(parse_light_state(&off, 0), Some(LightState { is_on: false, level: 0x00 }));
        let off_notify = [0x00, 0xBB, 0xCC, 0x05, 0x00, 0x00, 0x00, 0x00, 0x00];
        assert_eq!(parse_light_state(&off_notify, 1), Some(LightState { is_on: false, level: 0x00 }));
        // 7 字节上报缺少亮度字段，仍应识别开关状态
        let short_off = [0xBB, 0xCC, 0x05, 0x00, 0x00, 0x00, 0x00];
        assert_eq!(parse_light_state(&short_off, 0), Some(LightState { is_on: false, level: 0 }));
        let invalid = [0xBB, 0xCC, 0x02, 0x00, 0x00, 0x00, 0xFF, 0x00];
        assert_eq!(parse_light_state(&invalid, 0), None);
        assert_eq!(parse_light_state(&on[..6], 0), None);
    }

    #[test]
    fn update_light_state_emits_only_on_change() {
        let state = Arc::new(Mutex::new(LightState { is_on: false, level: 0 }));
        assert!(!update_light_state(&state, LightState { is_on: false, level: 0 }));
        assert!(update_light_state(&state, LightState { is_on: true, level: 50 }));
        assert!(!update_light_state(&state, LightState { is_on: true, level: 50 }));
        assert!(update_light_state(&state, LightState { is_on: false, level: 0 }));
    }

    #[test]
    fn light_main_cmds_include_response_and_notification() {
        assert!(is_light_state_cmd(MAIN_CMD_LIGHT));
        assert!(is_light_state_cmd(MAIN_CMD_LIGHT_NOTIFY));
        assert!(!is_light_state_cmd(MAIN_CMD_CALIBRATE));
    }
}
