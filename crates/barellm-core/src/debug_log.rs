//! Plain-text debug log.
//!
//! `BARELLM_DEBUG` writes `barellm.log` in the current directory.
//! `BARELLM_LOG=/path/to/file` writes that path instead, even without
//! `BARELLM_DEBUG`. Each line is flushed, so a `tail -f` still shows the
//! last step when a token is sitting inside one block.

use std::fs::OpenOptions;
use std::io::Write;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

static OPEN_ANNOUNCED: AtomicBool = AtomicBool::new(false);
static LOG_FILE: Mutex<Option<std::fs::File>> = Mutex::new(None);
static LOG_PATH: Mutex<Option<String>> = Mutex::new(None);

/// Path of the debug log for this process, if one should be written.
pub fn log_path() -> Option<String> {
    if let Some(path) = std::env::var_os("BARELLM_LOG") {
        let path = path.to_string_lossy().trim().to_string();
        if !path.is_empty() {
            return Some(path);
        }
    }
    if std::env::var_os("BARELLM_DEBUG").is_some() {
        return Some("barellm.log".to_string());
    }
    None
}

/// Append one plain line. No color codes. Does nothing when neither
/// `BARELLM_DEBUG` nor `BARELLM_LOG` is set.
pub fn file_line(line: &str) {
    let Some(path) = log_path() else {
        return;
    };
    let line = line.trim_end_matches(['\r', '\n']);
    if line.is_empty() {
        return;
    }
    let mut slot = LOG_FILE.lock().unwrap_or_else(|e| e.into_inner());
    let mut cached = LOG_PATH.lock().unwrap_or_else(|e| e.into_inner());
    if cached.as_deref() != Some(path.as_str()) {
        match OpenOptions::new().create(true).append(true).open(&path) {
            Ok(file) => {
                *slot = Some(file);
                *cached = Some(path.clone());
                if !OPEN_ANNOUNCED.swap(true, Ordering::Relaxed) {
                    eprintln!("barellm: debug log {path}");
                }
            }
            Err(e) => {
                *slot = None;
                *cached = None;
                if !OPEN_ANNOUNCED.swap(true, Ordering::Relaxed) {
                    eprintln!("barellm: debug log {path} failed to open: {e}");
                }
                return;
            }
        }
    }
    drop(cached);
    let Some(file) = slot.as_mut() else {
        return;
    };
    let stamp = stamp_hms_millis();
    let _ = writeln!(file, "{stamp} {line}");
    let _ = file.flush();
}

fn stamp_hms_millis() -> String {
    use std::time::{SystemTime, UNIX_EPOCH};
    let ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);
    let secs = (ms / 1000) as i64;
    let millis = (ms % 1000) as u32;
    // Local time via the same libc call the CLI status line uses. A failure
    // falls back to a millisecond count so the file still gets a line.
    #[repr(C)]
    struct Tm {
        tm_sec: i32,
        tm_min: i32,
        tm_hour: i32,
        tm_mday: i32,
        tm_mon: i32,
        tm_year: i32,
        tm_wday: i32,
        tm_yday: i32,
        tm_isdst: i32,
        tm_gmtoff: i64,
        tm_zone: *const std::ffi::c_char,
    }
    unsafe extern "C" {
        fn localtime_r(timep: *const i64, result: *mut Tm) -> *mut Tm;
    }
    let mut tm = Tm {
        tm_sec: 0,
        tm_min: 0,
        tm_hour: 0,
        tm_mday: 0,
        tm_mon: 0,
        tm_year: 0,
        tm_wday: 0,
        tm_yday: 0,
        tm_isdst: 0,
        tm_gmtoff: 0,
        tm_zone: std::ptr::null(),
    };
    if unsafe { localtime_r(&secs, &mut tm) }.is_null() {
        return format!("{ms}");
    }
    format!(
        "{:02}:{:02}:{:02}.{:03}",
        tm.tm_hour, tm.tm_min, tm.tm_sec, millis
    )
}

#[cfg(test)]
mod tests {
    use super::file_line;

    #[test]
    fn debug_log_appends_a_stamped_line() {
        let path = std::env::temp_dir().join(format!(
            "barellm-debug-log-{}-{}.log",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let prev_log = std::env::var_os("BARELLM_LOG");
        let prev_dbg = std::env::var_os("BARELLM_DEBUG");
        // Safety: tests in this process do not run this function concurrently
        // with another writer. The env var is restored before return.
        unsafe {
            std::env::set_var("BARELLM_LOG", &path);
            std::env::remove_var("BARELLM_DEBUG");
        }
        file_line("debug-log-probe-token");
        unsafe {
            match &prev_log {
                Some(v) => std::env::set_var("BARELLM_LOG", v),
                None => std::env::remove_var("BARELLM_LOG"),
            }
            match &prev_dbg {
                Some(v) => std::env::set_var("BARELLM_DEBUG", v),
                None => std::env::remove_var("BARELLM_DEBUG"),
            }
        }
        let text = std::fs::read_to_string(&path).expect("log file");
        let _ = std::fs::remove_file(&path);
        assert!(text.contains("debug-log-probe-token"), "{text}");
        assert!(
            text.contains(':') && text.contains('.'),
            "expected a timestamp, got {text}"
        );
    }
}
