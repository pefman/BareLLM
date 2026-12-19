//! Local-time prefix for startup lines. A serve load runs for tens of
//! seconds; the clock on each line is what shows which step is which.
//!
//! When stderr is a terminal, the stamp is dim and the message is colored
//! by role (errors red, ready green, held clients yellow, GPU plan cyan,
//! token progress green). `NO_COLOR` or a pipe turns the color off, so
//! bench parsers still see the plain text.

use std::ffi::c_char;
use std::io::Write;

/// Print `msg` to stderr, one local timestamp per line.
pub fn status(msg: &str) {
    let stamp = local_stamp();
    let color = color_enabled();
    for line in msg.split('\n') {
        let line = line.trim_end_matches('\r');
        if line.is_empty() {
            continue;
        }
        eprintln!("{}", render_status_line(&stamp, line, color));
        // Plain copy, flushed. The terminal line keeps its color.
        barellm_core::debug_log::file_line(line);
    }
}

/// Draw `line` over the current stderr row. No newline and no debug-log
/// append: a per-token meter must not become a new timestamped line.
pub fn redraw(line: &str) {
    let stamp = local_stamp();
    let rendered = render_status_line(&stamp, line, color_enabled());
    eprint!("\r{rendered}\x1b[K");
    let _ = std::io::stderr().flush();
}

/// Finish the current redrawn row so the next log line starts on its own.
pub fn end_redraw() {
    eprintln!();
}

/// ANSI on stderr. Off when `NO_COLOR` is set, or when stderr is not a
/// terminal (a pipe, a file, the bench harness).
fn color_enabled() -> bool {
    if std::env::var_os("NO_COLOR").is_some() {
        return false;
    }
    stderr_is_tty()
}

fn stderr_is_tty() -> bool {
    unsafe extern "C" {
        fn isatty(fd: i32) -> i32;
    }
    unsafe { isatty(2) == 1 }
}

/// SGR code for `line`, or `None` when the line stays the terminal default.
fn ansi_code(line: &str) -> Option<&'static str> {
    let lower = line.to_ascii_lowercase();
    if lower.contains("error") || lower.contains("failed") || lower.contains("falling back") {
        Some("1;31")
    } else if lower.contains("holding") {
        Some("33")
    } else if lower.contains("[progress]") {
        Some("32")
    } else if lower.contains("ready for incoming")
        || lower.contains("kernels ready")
        || lower.contains("resident weights in vram")
        || lower.contains("preload done")
        || lower.contains("ram tier loaded")
        || lower.contains("decode enabled")
    {
        Some("1;32")
    } else if lower.contains("barellm gpu:")
        || lower.contains("context window")
        || line.starts_with(' ')
        || line.starts_with("host ")
        || line.starts_with("gpu ")
    {
        Some("36")
    } else {
        None
    }
}

/// One log line. `color` wraps the stamp and, when the line has a role,
/// the message. The message text itself is unchanged, so a parser that
/// searches for `[progress]` or `io-accounting` still matches.
fn render_status_line(stamp: &str, line: &str, color: bool) -> String {
    if !color {
        return format!("{stamp} {line}");
    }
    match ansi_code(line) {
        Some(code) => format!("\x1b[90m{stamp}\x1b[0m \x1b[{code}m{line}\x1b[0m"),
        None => format!("\x1b[90m{stamp}\x1b[0m {line}"),
    }
}

/// `HH:MM:SS.mmm` in the local timezone.
fn local_stamp() -> String {
    // glibc/musl `struct timespec` and the POSIX prefix of `struct tm`
    // on this x86_64 box. Only the hour/minute/second fields are read.
    #[repr(C)]
    struct Timespec {
        tv_sec: i64,
        tv_nsec: i64,
    }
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
        tm_zone: *const c_char,
    }
    unsafe extern "C" {
        fn clock_gettime(clk_id: i32, tp: *mut Timespec) -> i32;
        fn localtime_r(timep: *const i64, result: *mut Tm) -> *mut Tm;
    }

    let mut ts = Timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // CLOCK_REALTIME = 0
    if unsafe { clock_gettime(0, &mut ts) } != 0 {
        return "??:??:??.???".to_string();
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
    if unsafe { localtime_r(&ts.tv_sec, &mut tm) }.is_null() {
        return "??:??:??.???".to_string();
    }
    let ms = (ts.tv_nsec / 1_000_000) as u32;
    format!(
        "{:02}:{:02}:{:02}.{:03}",
        tm.tm_hour, tm.tm_min, tm.tm_sec, ms
    )
}

#[cfg(test)]
mod tests {
    use super::local_stamp;

    #[test]
    fn local_stamp_matches_date() {
        let stamp = local_stamp();
        let date = std::process::Command::new("date")
            .args(["+%T"])
            .output()
            .expect("date");
        let date = String::from_utf8(date.stdout).expect("utf8");
        let date = date.trim();
        assert_eq!(stamp.len(), 12, "{stamp}");
        assert_eq!(&stamp[2..3], ":");
        assert_eq!(&stamp[5..6], ":");
        assert_eq!(&stamp[8..9], ".");
        // Same minute. A stamp taken just before the clock ticks can
        // disagree with `date` by one second; the hour:minute still matches
        // except across a minute boundary, which this check allows.
        let stamp_hm = &stamp[..5];
        let date_hm = &date[..5];
        let stamp_secs: u32 = stamp[6..8].parse().unwrap();
        let date_secs: u32 = date[6..8].parse().unwrap();
        let same_minute = stamp_hm == date_hm;
        let wrapped = stamp_secs == 59 && date_secs == 0 || stamp_secs == 0 && date_secs == 59;
        assert!(same_minute || wrapped, "stamp {stamp} vs date {date}");
    }

    #[test]
    fn status_color_codes_follow_the_line_and_plain_mode_stays_bare() {
        let plain = super::render_status_line(
            "00:00:00.000",
            "barellm serve: connection error: Broken pipe",
            false,
        );
        assert_eq!(
            plain,
            "00:00:00.000 barellm serve: connection error: Broken pipe"
        );
        assert!(!plain.contains('\x1b'));

        let err = super::render_status_line(
            "00:00:00.000",
            "barellm serve: connection error: Broken pipe",
            true,
        );
        assert!(err.contains("\x1b[1;31m"), "{err}");
        assert!(err.contains("connection error: Broken pipe"), "{err}");

        let ready = super::render_status_line(
            "00:00:00.000",
            "barellm serve: ready for incoming connections on http://127.0.0.1:8080/v1",
            true,
        );
        assert!(ready.contains("\x1b[1;32m"), "{ready}");

        let hold = super::render_status_line(
            "00:00:00.000",
            "barellm serve: holding a connection until the model is ready",
            true,
        );
        assert!(hold.contains("\x1b[33m"), "{hold}");
        assert!(!hold.contains("\x1b[1;32m"), "holding must not look ready: {hold}");

        let gpu = super::render_status_line(
            "00:00:00.000",
            "  max context: 65536 tokens",
            true,
        );
        assert!(gpu.contains("\x1b[36m"), "{gpu}");

        let progress = super::render_status_line(
            "00:00:00.000",
            "[progress] 5/64 tokens (0.50 tok/s, 10.000s elapsed)",
            true,
        );
        assert!(progress.contains("\x1b[32m"), "{progress}");
        assert!(
            progress.contains("[progress] 5/64 tokens (0.50 tok/s, 10.000s elapsed)"),
            "{progress}"
        );
    }
}
