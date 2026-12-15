//! `barellm` CLI — GGUF model inspection, tokenizer subcommands, and the
//! generation entrypoint.
//!
//! Loads a GGUF container via `barellm-gguf::reader` and prints a summary:
//! container info, metadata KV pairs, and the tensor table. The `tok`
//! subcommand family (encode/decode/vocab/checktok) streams the container's
//! GGUF KV section with the OOM-safe streaming parser
//! (`barellm_gguf::read_kv_file`, no full-file read) and builds the Qwen4
//! BPE vocab via `barellm-tok`. The generation loop (Qwen4Exp forward pass)
//! builds on this entrypoint in a later phase.

mod json;

use std::env;
use std::fs;
use std::path::Path;

use barellm_gguf::read_kv_file;
use barellm_gguf::reader::{GgufValue, Reader};
use barellm_tok::gguf_kv::vocab_from_kv;
use barellm_tok::vocab::Vocab;

const HELP: &str = "\
barellm — from-scratch Rust inference engine for Qwen4-35B-A3B

Usage: barellm <model.gguf>
       barellm tok <command> [args]

Commands:
  <model.gguf>        Print container info, metadata and tensor table
  tok encode <model.gguf> <text...>     Tokenize text → space-separated ids
  tok decode <model.gguf> <id...>       Decode ids → text
  tok vocab <model.gguf>                Print vocabulary size
  tok checktok <model.gguf> <fixture.json>
                                       Cross-check tokenizer against a fixture

Options:
  -h, --help       Print this help
  -V, --version    Print version

Note: a first argument of `tok` selects the tokenizer subcommands even if a
file named `tok` exists (inference loop comes in a later phase).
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
    out.push_str(&format!(
        "  data offset : {} bytes\n",
        reader.info.data_offset
    ));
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

// ---------------------------------------------------------------------------
// `tok` subcommand family: encode / decode / vocab / checktok
// ---------------------------------------------------------------------------

const TOK_USAGE: &str = "\
usage: barellm tok <command> [args]

Commands:
  tok encode <model.gguf> <text...>    Tokenize text (ids joined with spaces)
  tok decode <model.gguf> <id...>      Decode token ids to text
  tok vocab <model.gguf>               Print vocabulary size
  tok checktok <model.gguf> <fixture.json>
                                       Cross-check the tokenizer vs a fixture
";

fn tok_err(msg: &str) -> i32 {
    eprintln!("barellm tok: {msg}");
    1
}

/// Stream the KV section (streaming parser, no whole-file read — the real
/// shards are 36–41 GB) and build the Qwen4 BPE vocab from it.
fn load_vocab(path: &str) -> Result<Vocab, String> {
    let kv = read_kv_file(Path::new(path))
        .map_err(|e| format!("cannot read tokenizer KV from '{path}': {e}"))?;
    vocab_from_kv(&kv).map_err(|e| format!("bad tokenizer in '{path}': {e}"))
}

fn tok_cmd(args: &[String]) -> i32 {
    match args.first().map(String::as_str) {
        Some("encode") => encode_cmd(&args[1..]),
        Some("decode") => decode_cmd(&args[1..]),
        Some("vocab") => vocab_cmd(&args[1..]),
        Some("checktok") => checktok_cmd(&args[1..]),
        other => {
            match other {
                Some(name) => eprintln!("barellm tok: unknown command '{name}'"),
                None => eprintln!("barellm tok: missing command"),
            };
            eprint!("{TOK_USAGE}");
            1
        }
    }
}

fn encode_ids_line(vocab: &Vocab, text: &str) -> String {
    vocab
        .encode(text)
        .iter()
        .map(|id| id.to_string())
        .collect::<Vec<_>>()
        .join(" ")
}

/// `tok encode <model.gguf> <text...>` — multiple text args are joined with
/// a single space before tokenizing.
fn encode_cmd(args: &[String]) -> i32 {
    let Some((path, text)) = args.split_first() else {
        tok_err("encode needs <model.gguf> <text...>");
        eprint!("{TOK_USAGE}");
        return 1;
    };
    if text.is_empty() {
        tok_err("encode needs at least one text argument");
        eprint!("{TOK_USAGE}");
        return 1;
    }
    let joined = text.join(" ");
    let vocab = match load_vocab(path) {
        Ok(v) => v,
        Err(e) => return tok_err(&e),
    };
    println!("{}", encode_ids_line(&vocab, &joined));
    0
}

/// `tok decode <model.gguf> <id...>` — each id must parse as i32.
fn decode_cmd(args: &[String]) -> i32 {
    let Some((path, ids)) = args.split_first() else {
        tok_err("decode needs <model.gguf> <id...>");
        eprint!("{TOK_USAGE}");
        return 1;
    };
    let mut parsed = Vec::with_capacity(ids.len());
    for s in ids {
        match s.trim().parse::<i32>() {
            Ok(id) => parsed.push(id),
            Err(_) => return tok_err(&format!("bad token id '{s}'")),
        }
    }
    let vocab = match load_vocab(path) {
        Ok(v) => v,
        Err(e) => return tok_err(&e),
    };
    println!("{}", vocab.decode(&parsed));
    0
}

/// `tok vocab <model.gguf>` — print the vocabulary size.
fn vocab_cmd(args: &[String]) -> i32 {
    let Some((path, rest)) = args.split_first() else {
        tok_err("vocab needs <model.gguf>");
        eprint!("{TOK_USAGE}");
        return 1;
    };
    if let Some(extra) = rest.first() {
        return tok_err(&format!("unexpected argument '{extra}'"));
    }
    let vocab = match load_vocab(path) {
        Ok(v) => v,
        Err(e) => return tok_err(&e),
    };
    println!("{}", vocab.n_tokens());
    0
}

/// `tok checktok <model.gguf> <fixture.json>` — cross-check the tokenizer
/// against a golden fixture (the M1 gate: must print `FAILURES: 0`).
fn checktok_cmd(args: &[String]) -> i32 {
    let Some((path, rest)) = args.split_first() else {
        tok_err("checktok needs <model.gguf> <fixture.json>");
        eprint!("{TOK_USAGE}");
        return 1;
    };
    let [fixture] = rest else {
        return tok_err(&format!(
            "checktok takes <model.gguf> and <fixture.json> (got {} extra arg(s))",
            rest.len()
        ));
    };
    let vocab = match load_vocab(path) {
        Ok(v) => v,
        Err(e) => return tok_err(&e),
    };
    let text = match fs::read_to_string(fixture) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("barellm tok: cannot read fixture '{fixture}': {e}");
            return 1;
        }
    };
    match checktok_report(&vocab, &text) {
        Ok((failures, report)) => {
            print!("{report}");
            println!("FAILURES: {failures}");
            if failures == 0 { 0 } else { 1 }
        }
        Err(e) => tok_err(&e),
    }
}

/// Pure fixture cross-check: encode each case's `text` and decode each
/// case's `ids`, comparing against the goldens. Returns (failures, report).
fn checktok_report(vocab: &Vocab, fixture_text: &str) -> Result<(usize, String), String> {
    let root = json::parse(fixture_text).map_err(|e| format!("bad fixture: {e}"))?;
    let cases = root
        .get("cases")
        .and_then(|c| c.as_arr())
        .ok_or("fixture has no 'cases' array")?;
    let mut out = String::new();
    let mut failures = 0usize;
    for (i, case) in cases.iter().enumerate() {
        let text = match case.get("text").and_then(|t| t.as_str()) {
            Some(t) => t,
            None => {
                failures += 1;
                out.push_str(&format!("case {:>3}  FAIL  missing 'text'\n", i + 1));
                continue;
            }
        };
        let expected_ids = match case.get("ids") {
            Some(j) => match j.i32_array() {
                Some(v) => v,
                None => {
                    failures += 1;
                    out.push_str(&format!(
                        "case {:>3}  FAIL  'ids' is not an array of int32\n",
                        i + 1
                    ));
                    continue;
                }
            },
            None => {
                failures += 1;
                out.push_str(&format!("case {:>3}  FAIL  missing 'ids'\n", i + 1));
                continue;
            }
        };
        let expected_dec = match case.get("decoded").and_then(|d| d.as_str()) {
            Some(d) => d,
            None => {
                failures += 1;
                out.push_str(&format!("case {:>3}  FAIL  missing 'decoded'\n", i + 1));
                continue;
            }
        };
        let got_ids = vocab.encode(text);
        let got_dec = vocab.decode(&expected_ids);
        if got_ids == expected_ids && got_dec == expected_dec {
            out.push_str(&format!("case {:>3}  {:?}  ok\n", i + 1, text));
        } else {
            failures += 1;
            out.push_str(&format!("case {:>3}  {:?}  FAIL\n", i + 1, text));
            if got_ids != expected_ids {
                out.push_str(&format!(
                    "  encode: expected {:?}, got {:?}\n",
                    expected_ids, got_ids
                ));
            }
            if got_dec != expected_dec {
                out.push_str(&format!(
                    "  decode: expected {:?}, got {:?}\n",
                    expected_dec, got_dec
                ));
            }
        }
    }
    out.push_str(&format!(
        "\nn_tokens: {}  cases: {}  failures: {failures}\n",
        vocab.n_tokens(),
        cases.len()
    ));
    Ok((failures, out))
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
        // `tok` shadows a file named `tok` — documented in HELP.
        Some("tok") => tok_cmd(&args[1..]),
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
    use std::io::Write;

    fn arg(s: &str) -> Vec<String> {
        vec![s.to_string()]
    }

    // -- tok helpers: build minimal tokenizer-bearing GGUF blobs ------------

    fn put_u32(b: &mut Vec<u8>, v: u32) {
        b.extend_from_slice(&v.to_le_bytes());
    }
    fn put_u64(b: &mut Vec<u8>, v: u64) {
        b.extend_from_slice(&v.to_le_bytes());
    }
    fn put_str(b: &mut Vec<u8>, s: &str) {
        put_u64(b, s.len() as u64);
        b.extend_from_slice(s.as_bytes());
    }

    fn blob_bytes(tokens: &[&str], types: &[i32], merges: &[&str]) -> Vec<u8> {
        let mut b = Vec::new();
        // Header: magic, version 3, 0 tensors, 5 kv pairs.
        put_u32(&mut b, 0x4655_4747);
        put_u32(&mut b, 3);
        put_u64(&mut b, 0);
        put_u64(&mut b, 5);
        put_str(&mut b, "tokenizer.ggml.model");
        put_u32(&mut b, 8); // str
        put_str(&mut b, "gpt2");
        put_str(&mut b, "tokenizer.ggml.pre");
        put_u32(&mut b, 8);
        put_str(&mut b, "qwen4");
        put_str(&mut b, "tokenizer.ggml.tokens");
        put_u32(&mut b, 9); // array
        put_u32(&mut b, 8); // element: str
        put_u64(&mut b, tokens.len() as u64);
        for t in tokens {
            put_str(&mut b, t);
        }
        put_str(&mut b, "tokenizer.ggml.token_type");
        put_u32(&mut b, 9);
        put_u32(&mut b, 5); // element: i32
        put_u64(&mut b, types.len() as u64);
        for t in types {
            put_u32(&mut b, *t as u32);
        }
        put_str(&mut b, "tokenizer.ggml.merges");
        put_u32(&mut b, 9);
        put_u32(&mut b, 8);
        put_u64(&mut b, merges.len() as u64);
        for m in merges {
            put_str(&mut b, m);
        }
        b
    }

    fn tmp_blob_path(name: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!("barellm-cli-{name}-{}.gguf", std::process::id()))
    }

    /// 5-token vocab: ids 0..4 = t, h, th, Ġt, <|endoftext|>;
    /// merges: "t h" → th (rank 0), "Ġ t" → Ġt (rank 1).
    fn write_blob(name: &str) -> String {
        let path = tmp_blob_path(name);
        let bytes = blob_bytes(
            &["t", "h", "th", "Ġt", "<|endoftext|>"],
            &[1, 1, 1, 1, 3],
            &["t h", "Ġ t"],
        );
        let mut f = fs::File::create(&path).expect("create blob");
        f.write_all(&bytes).expect("write blob");
        path.to_string_lossy().into_owned()
    }

    fn tmp_fixture_path(name: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!("barellm-cli-{name}-{}.json", std::process::id()))
    }

    fn write_fixture(name: &str, text: &str) -> String {
        let path = tmp_fixture_path(name);
        fs::write(&path, text).expect("write fixture");
        path.to_string_lossy().into_owned()
    }

    fn args(parts: &[&str]) -> Vec<String> {
        parts.iter().map(|s| s.to_string()).collect()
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
            vec![GgufValue::U32(1), GgufValue::U32(2), GgufValue::U32(3)],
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

    // -- tok subcommand tests -----------------------------------------------

    #[test]
    fn tok_subcommand_missing_or_unknown_exits_one() {
        assert_eq!(run(&arg("tok")), 1);
        assert_eq!(run(&args(&["tok", "bogus"])), 1);
    }

    #[test]
    fn tok_encode_decode_roundtrip_on_blob() {
        let blob = write_blob("roundtrip");
        let vocab = load_vocab(&blob).expect("vocab from blob");
        // "th" merges via "t h" → id 2; " t" byte-encodes to Ġ+t, merges via
        // "Ġ t" → "Ġt" → id 3. Decode inverts the byte-glyph form back:
        // "th" → 74 68, "Ġt" → 20 74 → "th t".
        assert_eq!(encode_ids_line(&vocab, "th t"), "2 3");
        assert_eq!(vocab.decode(&[2, 3]), "th t");
        assert_eq!(run(&args(&["tok", "encode", &blob, "th", "t"])), 0);
        assert_eq!(run(&args(&["tok", "decode", &blob, "2", "3"])), 0);
        assert_eq!(run(&args(&["tok", "vocab", &blob])), 0);
        fs::remove_file(&blob).ok();
    }

    #[test]
    fn tok_encode_decode_arg_errors() {
        let blob = write_blob("argerr");
        assert_eq!(run(&args(&["tok", "encode"])), 1); // no path
        assert_eq!(run(&args(&["tok", "encode", &blob])), 1); // no text
        assert_eq!(run(&args(&["tok", "decode"])), 1);
        assert_eq!(run(&args(&["tok", "decode", &blob, "x"])), 1); // bad id
        assert_eq!(run(&args(&["tok", "vocab"])), 1);
        assert_eq!(run(&args(&["tok", "vocab", &blob, "extra"])), 1);
        fs::remove_file(&blob).ok();
    }

    #[test]
    fn tok_checktok_pure_pass_and_fail() {
        let blob = write_blob("pure");
        let vocab = load_vocab(&blob).expect("vocab from blob");
        let good = r#"{"n_vocab": 5, "cases": [
            {"text": "th", "ids": [2], "decoded": "th"},
            {"text": " t", "ids": [3], "decoded": " t"}]}"#;
        let (failures, report) = checktok_report(&vocab, good).unwrap();
        assert_eq!(failures, 0, "report:\n{report}");
        assert!(report.contains("case   1"), "got {report}");
        assert!(report.contains("failures: 0"), "got {report}");

        let bad = r#"{"cases": [{"text": "th", "ids": [99], "decoded": "th"}]}"#;
        let (failures, report) = checktok_report(&vocab, bad).unwrap();
        assert_eq!(failures, 1, "report:\n{report}");
        assert!(report.contains("FAIL"), "got {report}");

        assert!(checktok_report(&vocab, r#"{"cases": 5}"#).is_err());
        assert!(checktok_report(&vocab, "not json").is_err());
        fs::remove_file(&blob).ok();
    }

    #[test]
    fn tok_checktok_exit_codes() {
        let blob = write_blob("checktok");
        let good = write_fixture(
            "checktok-good",
            r#"{"cases": [{"text": "th", "ids": [2], "decoded": "th"}]}"#,
        );
        let bad = write_fixture(
            "checktok-bad",
            r#"{"cases": [{"text": "th", "ids": [99], "decoded": "th"}]}"#,
        );
        assert_eq!(run(&args(&["tok", "checktok", &blob, &good])), 0);
        assert_eq!(run(&args(&["tok", "checktok", &blob, &bad])), 1);
        assert_eq!(run(&args(&["tok", "checktok", &blob])), 1); // no fixture arg
        assert_eq!(run(&args(&["tok", "checktok", &blob, &good, "extra"])), 1);
        fs::remove_file(&blob).ok();
        fs::remove_file(&good).ok();
        fs::remove_file(&bad).ok();
    }
}
