//! `barellm` CLI (Phase A stub: `--help` / `--version` / arg-error handling).
//!
//! Phase B: model path argument, GGUF load, and the generation loop driven by
//! `barellm-core` + `barellm-gguf` + `barellm-tok` + `barellm-hf`.

use std::env;

const HELP: &str = "\
barellm — from-scratch Rust inference engine for Qwen4-35B-A3B

Usage: barellm <model.gguf> [options]

(currently a Phase A stub — no inference yet)

Options:
  -h, --help       Print this help
  -V, --version    Print version
";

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
        Some(other) => {
            eprintln!("barellm: unknown option '{other}' (try --help)");
            eprint!("{HELP}");
            1
        }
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
    fn unknown_arg_exits_one() {
        assert_eq!(run(&arg("bogus")), 1);
    }
}