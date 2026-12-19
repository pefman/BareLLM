//! Model naming and default-model resolution.
//!
//! * `convert` names its output after the source model
//!   (`<name>.barellm`, e.g. `Qwen4-35B-A3B-NVFP4.barellm`) under `./models/`.
//! * After a successful conversion the absolute output path is recorded in
//!   `$XDG_CONFIG_HOME/barellm/config.toml` (default `~/.config/barellm/config.toml`).
//! * `serve`, `gen` and `bench` use that model when no path is given; failing
//!   that they scan `./models/` and `./` for `*.barellm` (newest wins).

use std::fs;
use std::path::{Path, PathBuf};

/// Directory (relative to the working directory) where `convert` writes by default.
pub const DEFAULT_MODELS_DIR: &str = "models";

/// Why a model path was chosen (logged so the user can see it).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Source {
    Explicit,
    LastConversion(PathBuf),
    Scan(PathBuf),
}

impl Source {
    pub fn describe(&self) -> String {
        match self {
            Source::Explicit => "path given on the command line".into(),
            Source::LastConversion(cfg) => format!("last conversion, recorded in {}", cfg.display()),
            Source::Scan(dir) => format!("newest *.barellm found in {}", dir.display()),
        }
    }
}

/// Model name for a converted checkpoint directory.
///
/// Order: an HF hub cache path component (`models--org--Name`), the
/// `_name_or_path` in config.json, the README `base_model` (plus the
/// quantization from hf_quant_config.json, e.g. `-NVFP4`), then the directory name.
pub fn model_name_for(input_dir: &Path) -> String {
    let abs = input_dir.canonicalize().unwrap_or_else(|_| input_dir.to_path_buf());
    for comp in abs.components().rev() {
        let c = comp.as_os_str().to_string_lossy();
        if let Some(rest) = c.strip_prefix("models--") {
            if let Some(name) = rest.rsplit("--").next().filter(|s| !s.is_empty()) {
                return sanitize(name);
            }
        }
    }
    if let Ok(txt) = fs::read_to_string(abs.join("config.json")) {
        if let Ok(v) = serde_json::from_str::<serde_json::Value>(&txt) {
            if let Some(n) = v.get("_name_or_path").and_then(|n| n.as_str()) {
                if let Some(last) = n.trim_end_matches('/').rsplit('/').next().filter(|s| !s.is_empty()) {
                    return sanitize(last);
                }
            }
        }
    }
    if let Ok(readme) = fs::read_to_string(abs.join("README.md")) {
        if let Some(base) = readme_base_model(&readme) {
            let quant = fs::read_to_string(abs.join("hf_quant_config.json")).ok().and_then(|q| quant_suffix(&q));
            let mut name = base;
            if let Some(q) = quant {
                if !name.to_ascii_uppercase().ends_with(&q) {
                    name = format!("{name}-{q}");
                }
            }
            return sanitize(&name);
        }
    }
    abs.file_name().map(|s| sanitize(&s.to_string_lossy())).filter(|s| !s.is_empty()).unwrap_or_else(|| "model".into())
}

/// First `base_model` entry in a README's YAML front matter (last path segment).
pub fn readme_base_model(readme: &str) -> Option<String> {
    let mut lines = readme.lines();
    if lines.next()?.trim() != "---" {
        return None;
    }
    let mut in_base = false;
    for line in lines {
        let t = line.trim();
        if t == "---" {
            break;
        }
        if let Some(v) = t.strip_prefix("base_model:") {
            let v = v.trim().trim_matches('"');
            if !v.is_empty() {
                return v.rsplit('/').next().map(str::to_string);
            }
            in_base = true;
            continue;
        }
        if in_base {
            if let Some(v) = t.strip_prefix("- ") {
                return v.trim().trim_matches('"').rsplit('/').next().map(str::to_string);
            }
            in_base = false;
        }
    }
    None
}

fn quant_suffix(hf_quant_config: &str) -> Option<String> {
    let up = hf_quant_config.to_ascii_uppercase();
    ["NVFP4", "FP8", "MXFP4"].iter().find(|q| up.contains(&format!("\"{q}\""))).map(|q| q.to_string())
}

fn sanitize(s: &str) -> String {
    s.chars().map(|c| if c.is_ascii_alphanumeric() || "-_.".contains(c) { c } else { '-' }).collect()
}

/// Default `convert` output: `./models/<name>.barellm`.
pub fn default_output_path(input_dir: &Path) -> PathBuf {
    PathBuf::from(DEFAULT_MODELS_DIR).join(format!("{}.barellm", model_name_for(input_dir)))
}

/// `$XDG_CONFIG_HOME/barellm/config.toml` (falls back to `$HOME/.config`).
pub fn config_path() -> Option<PathBuf> {
    let base = std::env::var_os("XDG_CONFIG_HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".config")))?;
    Some(base.join("barellm").join("config.toml"))
}

fn toml_escape(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"")
}

pub fn render_config(model: &Path) -> String {
    format!(
        "# Written by barellm convert. serve/gen/bench use this model when no path is given.\nmodel = \"{}\"\n",
        toml_escape(&model.to_string_lossy())
    )
}

pub fn parse_config_model(text: &str) -> Option<PathBuf> {
    for line in text.lines() {
        let t = line.trim();
        if let Some(rest) = t.strip_prefix("model") {
            let rest = rest.trim_start();
            if let Some(v) = rest.strip_prefix('=') {
                let v = v.trim();
                let inner = v.strip_prefix('"')?.strip_suffix('"')?;
                return Some(PathBuf::from(inner.replace("\\\"", "\"").replace("\\\\", "\\")));
            }
        }
    }
    None
}

/// Record `model` (made absolute) as the default model in `cfg`.
pub fn record_model_at(cfg: &Path, model: &Path) -> std::io::Result<PathBuf> {
    let abs = model.canonicalize()?;
    if let Some(dir) = cfg.parent() {
        fs::create_dir_all(dir)?;
    }
    fs::write(cfg, render_config(&abs))?;
    Ok(abs)
}

/// Newest `*.barellm` file directly inside `dir`.
pub fn newest_barellm_in(dir: &Path) -> Option<PathBuf> {
    let mut best: Option<(std::time::SystemTime, PathBuf)> = None;
    for e in fs::read_dir(dir).ok()?.flatten() {
        let p = e.path();
        if p.extension().and_then(|x| x.to_str()) != Some("barellm") || !p.is_file() {
            continue;
        }
        let t = e.metadata().and_then(|m| m.modified()).unwrap_or(std::time::UNIX_EPOCH);
        if best.as_ref().is_none_or(|(bt, _)| t > *bt) {
            best = Some((t, p));
        }
    }
    best.map(|(_, p)| p)
}

/// Resolve the model path: explicit > recorded last conversion > scan.
pub fn resolve_with(explicit: Option<&str>, cfg: Option<&Path>, scan_dirs: &[PathBuf]) -> Result<(PathBuf, Source), String> {
    if let Some(p) = explicit {
        return Ok((PathBuf::from(p), Source::Explicit));
    }
    if let Some(cfg) = cfg {
        if let Some(m) = fs::read_to_string(cfg).ok().and_then(|t| parse_config_model(&t)) {
            if m.is_file() {
                return Ok((m, Source::LastConversion(cfg.to_path_buf())));
            }
            eprintln!(
                "barellm: recorded model {} (in {}) no longer exists; scanning instead",
                m.display(),
                cfg.display()
            );
        }
    }
    for d in scan_dirs {
        if let Some(p) = newest_barellm_in(d) {
            return Ok((p, Source::Scan(d.clone())));
        }
    }
    Err(format!(
        "no model found. Convert one first:\n  barellm convert <checkpoint_dir>      (writes ./models/<name>.barellm and remembers it)\nor pass a path:\n  barellm serve path/to/model.barellm\n(looked in {} and {})",
        cfg.map(|c| c.display().to_string()).unwrap_or_else(|| "<no config dir>".into()),
        scan_dirs.iter().map(|d| format!("{}/", d.display())).collect::<Vec<_>>().join(", ")
    ))
}

/// Resolve with the real config file and `./models`, `./`; logs the choice.
pub fn resolve(cmd: &str, explicit: Option<&str>) -> Result<PathBuf, String> {
    let cfg = config_path();
    let dirs = [PathBuf::from(DEFAULT_MODELS_DIR), PathBuf::from(".")];
    let (p, src) = resolve_with(explicit, cfg.as_deref(), &dirs)?;
    crate::status_log::status(&format!("barellm {cmd}: model {} ({})", p.display(), src.describe()));
    Ok(p)
}

/// Does this argument look like a model path (rather than prompt text)?
pub fn looks_like_model_path(arg: &str) -> bool {
    arg.ends_with(".barellm") || arg.ends_with(".gguf") || Path::new(arg).is_file()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("barellm-ms-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn name_from_readme_base_model_plus_quant() {
        let d = tmp("readme");
        fs::write(d.join("README.md"), "---\npipeline_tag: text-generation\nbase_model:\n- Qwen/Qwen4-35B-A3B\n---\n# x\n").unwrap();
        fs::write(d.join("hf_quant_config.json"), r#"{"quantization":{"quant_algo":"NVFP4"}}"#).unwrap();
        assert_eq!(model_name_for(&d), "Qwen4-35B-A3B-NVFP4");
        assert_eq!(default_output_path(&d), PathBuf::from("models/Qwen4-35B-A3B-NVFP4.barellm"));
    }

    #[test]
    fn name_from_hf_cache_and_config_and_dirname() {
        let d = tmp("hub").join("models--nvidia--Qwen4-35B-A3B-NVFP4").join("snapshots").join("abc");
        fs::create_dir_all(&d).unwrap();
        assert_eq!(model_name_for(&d), "Qwen4-35B-A3B-NVFP4");
        let c = tmp("cfg");
        fs::write(c.join("config.json"), r#"{"_name_or_path":"org/My-Model"}"#).unwrap();
        assert_eq!(model_name_for(&c), "My-Model");
        let plain = tmp("plain-dir");
        assert!(model_name_for(&plain).starts_with("barellm-ms-plain-dir"));
    }

    #[test]
    fn config_roundtrip_with_quotes() {
        let p = Path::new("/a b/\"q\"/m.barellm");
        assert_eq!(parse_config_model(&render_config(p)).unwrap(), p);
        assert_eq!(parse_config_model("# c\nmodel = \"/x.barellm\"\n").unwrap(), PathBuf::from("/x.barellm"));
        assert!(parse_config_model("other = 1").is_none());
    }

    #[test]
    fn resolve_order() {
        let d = tmp("resolve");
        let cfg = d.join("cfg").join("config.toml");
        let scan = d.join("models");
        fs::create_dir_all(&scan).unwrap();
        let e = resolve_with(None, Some(&cfg), &[scan.clone()]).unwrap_err();
        assert!(e.contains("barellm convert"), "{e}");
        let scanned = scan.join("A.barellm");
        fs::write(&scanned, b"x").unwrap();
        fs::write(scan.join("notes.txt"), b"x").unwrap();
        let (p, s) = resolve_with(None, Some(&cfg), &[scan.clone()]).unwrap();
        assert_eq!(p, scanned);
        assert_eq!(s, Source::Scan(scan.clone()));
        let rec = d.join("B.barellm");
        fs::write(&rec, b"x").unwrap();
        let abs = record_model_at(&cfg, &rec).unwrap();
        let (p, s) = resolve_with(None, Some(&cfg), &[scan.clone()]).unwrap();
        assert_eq!(p, abs);
        assert_eq!(s, Source::LastConversion(cfg.clone()));
        fs::remove_file(&rec).unwrap();
        assert_eq!(resolve_with(None, Some(&cfg), &[scan.clone()]).unwrap().0, scanned);
        let (p, s) = resolve_with(Some("/explicit.barellm"), Some(&cfg), &[scan]).unwrap();
        assert_eq!((p, s), (PathBuf::from("/explicit.barellm"), Source::Explicit));
    }

    #[test]
    fn model_path_heuristic() {
        assert!(looks_like_model_path("x.barellm"));
        assert!(looks_like_model_path("x.gguf"));
        assert!(!looks_like_model_path("Hello world"));
    }
}
