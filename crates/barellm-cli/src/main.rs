//! `barellm` CLI — GGUF model inspection and the generation entrypoint.
//!
//! Loads a GGUF container via `barellm-gguf::reader` and prints a summary:
//! container info, metadata KV pairs, and the tensor table. The generation
//! loop (Qwen4Exp forward pass) builds on this entrypoint in a later phase.

use std::env;
use std::fs;

use barellm_gguf::reader::{GgufValue, Reader};

const HELP: &str = "\
barellm — from-scratch Rust inference engine for Qwen4-35B-A3B

Usage: barellm <model.gguf>

Options:
  -h, --help       Print this help
  -V, --version    Print version

(currently prints GGUF inspection; the inference loop comes in a later phase)
";

/// GGML type ID → display name. IDs verified against constants.py
/// (GGMLQuantizationType, line 7714) — note the reference spelling F8_E4M3.
fn ggml_type_name(ty: u32) -> String {
    match ty {
        0 => "F32",
        1 => "F16",
        2 => "Q4_0",
        3 => "Q4_1",
        6 => "Q5_0",
        7 => "Q5_1",
        8 => "Q8_0",
        12 => "Q4_K",
        13 => "Q5_K",
        14 => "Q6_K",
        30 => "BF16",
        39 => "MXFP4",
        40 => "NVFP4",
        43 => "F8_E4M3",
        other => return format!("type{other}"),
    }
    .to_string()
}

/// GGUF KV value type ID → name (constants.py @7819). Safe fallback for
/// unknown IDs (unlike `GgufValueType::from`, which panics on unknown ids).
fn gguf_type_name(ty: u32) -> &'static str {
    match ty {
        0 => "u8",
        1 => "i8",
        2 => "u16",
        3 => "i16",
        4 => "u32",
        5 => "i32",
        6 => "f32",
        7 => "bool",
        8 => "str",
        9 => "array",
        10 => "u64",
        11 => "i64",
        12 => "f64",
        _ => "unknown",
    }
}

fn format_dims(dims: &[u64]) -> String {
    dims.iter()
        .map(|d| d.to_string())
        .collect::<Vec<_>>()
        .join("x")
}

fn format_value(v: &GgufValue) -> String {
    match v {
        GgufValue::U8(x) => x.to_string(),
        GgufValue::I8(x) => x.to_string(),
        GgufValue::U16(x) => x.to_string(),
        GgufValue::I16(x) => x.to_string(),
        GgufValue::U32(x) => x.to_string(),
        GgufValue::I32(x) => x.to_string(),
        GgufValue::F32(x) => x.to_string(),
        GgufValue::Bool(b) => b.to_string(),
        GgufValue::Str(b) => {
            let s = String::from_utf8_lossy(b);
            let s = s.as_ref();
            if s.chars().count() > 80 {
                let short: String = s.chars().take(80).collect();
                format!("{short:?}…")
            } else {
                format!("{s:?}")
            }
        }
        GgufValue::Array(ty, elems) => {
            let head: Vec<String> = elems.iter().take(4).map(format_value).collect();
            if elems.len() > 4 {
                format!(
                    "[{} len={}] {} … +{} more",
                    gguf_type_name(*ty),
                    elems.len(),
                    head.join(", "),
                    elems.len() - 4
                )
            } else {
                format!(
                    "[{} len={}] {}",
                    gguf_type_name(*ty),
                    elems.len(),
                    head.join(", ")
                )
            }
        }
        GgufValue::U64(x) => x.to_string(),
        GgufValue::I64(x) => x.to_string(),
        GgufValue::F64(x) => x.to_string(),
    }
}

/// Build the container summary. Pure so unit tests can call it.
fn format_summary(path: &str, reader: &Reader<'_>) -> String {
    let mut out = String::new();
    out.push_str("[info]\n");
    out.push_str(&format!("  file        : {path}\n"));
    out.push_str(&format!("  version     : v{}\n", reader.info.version));
    out.push_str(&format!("  alignment   : {}\n", reader.info.alignment));
    out.push_str(&format!("  data offset : {} bytes\n", reader.info.data_offset));
    out.push_str(&format!("  file size   : {} bytes\n", reader.info.nbytes));
    out.push_str(&format!("  tensors     : {}\n", reader.tensors.len()));
    out.push_str(&format!("  kv pairs    : {}\n", reader.fields.len()));

    out.push_str("\n[metadata]\n");
    for f in &reader.fields {
        let key = String::from_utf8_lossy(&f.key);
        out.push_str(&format!("  {key} = {}\n", format_value(&f.value)));
    }

    out.push_str("\n[tensors]\n");
    for t in &reader.tensors {
        let name = String::from_utf8_lossy(&t.name);
        out.push_str(&format!(
            "  {name}  {}  {}  data offset {}  {} bytes\n",
            ggml_type_name(t.ggml_type),
            format_dims(&t.dims),
            t.start_offs,
            t.data.len(),
        ));
    }
    out
}

fn inspect(path: &str, rest: &[String]) -> i32 {
    if !rest.is_empty() {
        eprintln!("barellm: unexpected argument '{}' (try --help)", rest[0]);
        eprint!("{HELP}");
        return 1;
    }
    let bytes = match fs::read(path) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("barellm: cannot read '{path}': {e}");
            return 1;
        }
    };
    let reader = match Reader::new(&bytes) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("barellm: not a valid GGUF file: {e}");
            return 1;
        }
    };
    print!("{}", format_summary(path, &reader));
    0
}

/// Pure argument handling so tests can call it without spawning the process.
pub fn run(args: &[String]) -> i32 {
    match args.first().map(String::as_str) {
        None | Some("--help") | Some("-h") | Some("help") => {
            print!("{HELP}");
            0
        }
        Some("--version") | Some("-V") | Some("version") => {
            println!("barellm {}", env!("CARGO_PKG_VERSION"));
            0
        }
        Some(arg) if arg.starts_with('-') => {
            eprintln!("barellm: unknown option '{arg}' (try --help)");
            eprint!("{HELP}");
            1
        }
        Some(path) => inspect(path, &args[1..]),
    }
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let code = run(&args);
    std::process::exit(code);
}

#[cfg(test)]
mod tests {
    use super::*;
    use barellm_gguf::{Field, Info, TensorInfo};

    fn arg(s: &str) -> Vec<String> {
        vec![s.to_string()]
    }

    #[test]
    fn no_args_prints_help_exit_zero() {
        assert_eq!(run(&[]), 0);
    }

    #[test]
    fn help_variants_exit_zero() {
        assert_eq!(run(&arg("--help")), 0);
        assert_eq!(run(&arg("-h")), 0);
        assert_eq!(run(&arg("help")), 0);
    }

    #[test]
    fn version_variants_exit_zero() {
        assert_eq!(run(&arg("--version")), 0);
        assert_eq!(run(&arg("-V")), 0);
        assert_eq!(run(&arg("version")), 0);
    }

    #[test]
    fn unknown_flag_exits_one() {
        assert_eq!(run(&arg("--nope")), 1);
        assert_eq!(run(&arg("-x")), 1);
    }

    #[test]
    fn missing_model_file_exits_one() {
        assert_eq!(run(&arg("bogus-model.gguf")), 1);
    }

    #[test]
    fn extra_args_exit_one() {
        let args = vec!["model.gguf".to_string(), "--junk".to_string()];
        assert_eq!(run(&args), 1);
    }

    #[test]
    fn ggml_type_name_maps_known_ids() {
        assert_eq!(ggml_type_name(0), "F32");
        assert_eq!(ggml_type_name(8), "Q8_0");
        assert_eq!(ggml_type_name(12), "Q4_K");
        assert_eq!(ggml_type_name(43), "F8_E4M3");
        assert!(ggml_type_name(77).starts_with("type"));
    }

    #[test]
    fn format_dims_joins_with_x() {
        assert_eq!(format_dims(&[32, 32]), "32x32");
        assert_eq!(format_dims(&[8, 2048, 4]), "8x2048x4");
    }

    #[test]
    fn format_value_scalars_strings_and_arrays() {
        assert_eq!(format_value(&GgufValue::U32(7)), "7");
        assert_eq!(format_value(&GgufValue::Bool(true)), "true");
        assert_eq!(
            format_value(&GgufValue::Str(b"qwen4exp".to_vec())),
            "\"qwen4exp\""
        );
        let arr = GgufValue::Array(
            4,
            vec![
                GgufValue::U32(1),
                GgufValue::U32(2),
                GgufValue::U32(3),
            ],
        );
        let s = format_value(&arr);
        assert!(s.contains("u32"), "got {s}");
        assert!(s.contains("1, 2, 3"), "got {s}");
    }

    #[test]
    fn summary_lists_kv_pairs_and_tensors() {
        let field = Field {
            key: b"general.architecture".to_vec(),
            value: GgufValue::Str(b"qwen4exp".to_vec()),
        };
        let tensor = TensorInfo {
            name: b"tok_embd".to_vec(),
            n_dims: 2,
            dims: vec![32, 32],
            ggml_type: 8,
            offset: 448,
            start_offs: 448,
            data: vec![0xAB; 1088],
        };
        let reader = Reader {
            bytes: &[],
            info: Info {
                version: 3,
                alignment: 32,
                data_offset: 448,
                nbytes: 1536,
            },
            fields: vec![field],
            tensors: vec![tensor],
        };
        let s = format_summary("toy.gguf", &reader);
        assert!(s.contains("general.architecture"), "got {s}");
        assert!(s.contains("qwen4exp"), "got {s}");
        assert!(s.contains("tok_embd"), "got {s}");
        assert!(s.contains("Q8_0"), "got {s}");
        assert!(s.contains("32x32"), "got {s}");
        assert!(s.contains("v3"), "got {s}");
        assert!(s.contains("1088 bytes"), "got {s}");
    }
}