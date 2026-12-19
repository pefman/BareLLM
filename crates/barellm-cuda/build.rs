//! Build script for `barellm-cuda`: locate the CUDA toolkit and emit link flags.
//!
//! Design rule (Stage 3, see plan + AGENTS.md): the repo keeps ZERO external
//! crate dependencies and builds offline. So instead of pulling a CUDA wrapper
//! crate (e.g. `cudarc`), we declare the CUDA Driver / Runtime entry points as
//! raw `extern "C"` FFI and link them the same way llama.cpp/basalt does — link
//! the toolkit directly. This script is the whole "integration": it finds the
//! toolkit and tells `rustc` where `-lcudart` / `-lcuda` live.
//!
//! Library search order (first hit wins):
//!   1. `$CUDA_HOME` / `$CUDA_PATH` (explicit override)
//!   2. `/opt/cuda` (this dev box — CUDA 13.5 lives here)
//!   3. `/usr/local/cuda` (conventional symlink)
//!
//! We link `cudart` (the runtime: `cudaMalloc`, `cudaMemcpy`, kernels) always,
//! and only add the Driver API (`cuda`, i.e. `libcuda.so.1`) when the loader
//! library is present on the system — the driver ships with the GPU driver, not
//! the toolkit, and is required for any real run.
//!
//! `CUDA_HOME`/`CUDA_PATH`/`BARELLM_CUDA_HOME` let a caller override discovery
//! (useful in CI or non-standard installs). All paths are opt-in; defaults are
//! the standard locations. No network access, no crate registry.

use std::path::{Path, PathBuf};

/// Candidate toolkit roots, in priority order.
fn toolkit_roots() -> Vec<PathBuf> {
    let mut roots = Vec::new();
    for var in ["BARELLM_CUDA_HOME", "CUDA_HOME", "CUDA_PATH"] {
        if let Ok(v) = std::env::var(var) {
            if !v.is_empty() {
                roots.push(PathBuf::from(v));
            }
        }
    }
    // Conventional locations (this dev box: /opt/cuda).
    roots.push(PathBuf::from("/opt/cuda"));
    roots.push(PathBuf::from("/usr/local/cuda"));
    roots
}

/// Find the directory holding `libcudart.so` (or `.dylib`/`.lib`).
fn cudart_lib_dir(root: &Path) -> Option<PathBuf> {
    // The toolkit keeps runtime libs under lib64 (64-bit Linux) or lib.
    for sub in ["lib64", "lib"] {
        let dir = root.join(sub);
        if dir.join("libcudart.so").exists() || dir.join("libcudart.dylib").exists() {
            return Some(dir);
        }
    }
    None
}

/// Find the system directory holding the CUDA driver loader `libcuda.so.1`.
/// Returns `None` if not found (e.g. a build host without an NVIDIA driver).
fn driver_lib_dir() -> Option<PathBuf> {
    // Standard multiarch + lib locations for libcuda.so.1.
    for cand in [
        "/usr/lib",
        "/usr/lib64",
        "/usr/lib/x86_64-linux-gnu",
        "/usr/lib32",
        "/usr/local/lib",
    ] {
        let p = Path::new(cand);
        if p.join("libcuda.so").exists() || p.join("libcuda.so.1").exists() {
            return Some(p.to_path_buf());
        }
    }
    // Also check next to the toolkit (some installs symlink the driver there).
    for root in toolkit_roots() {
        for sub in ["lib64", "lib"] {
            let dir = root.join(sub);
            if dir.join("libcuda.so").exists() || dir.join("libcuda.so.1").exists() {
                return Some(dir);
            }
        }
    }
    None
}

fn main() {
    // Re-run if the caller changes the override env vars.
    for var in ["BARELLM_CUDA_HOME", "CUDA_HOME", "CUDA_PATH"] {
        println!("cargo:rerun-if-env-changed={var}");
    }
    println!("cargo:rerun-if-changed=build.rs");

    let root = toolkit_roots().into_iter().find(|r| r.join("include").join("cuda_runtime.h").exists());
    let root = match root {
        Some(r) => r,
        None => {
            // No toolkit found. Emit a clear, non-fatal notice and skip link
            // flags so `cargo build` still succeeds on machines without CUDA
            // (e.g. CI building only the CPU crates). Real CUDA use will fail
            // at runtime with a helpful message rather than at build time.
            println!(
                "cargo:warning=barellm-cuda: no CUDA toolkit found (set BARELLM_CUDA_HOME/CUDA_HOME); \
                 building without CUDA link flags"
            );
            return;
        }
    };

    println!("cargo:info=using CUDA toolkit at {}", root.display());

    // Link search paths for the toolkit libs.
    if let Some(lib_dir) = cudart_lib_dir(&root) {
        println!("cargo:rustc-link-search=native={}", lib_dir.display());
        // Runtime API: cudaMalloc, cudaMemcpy, kernel launch host stubs, etc.
        println!("cargo:rustc-link-lib=dylib=cudart");
        // NVRTC: runtime compilation of kernel source strings to PTX. Lives in
        // the same toolkit lib dir as cudart.
        println!("cargo:rustc-link-lib=dylib=nvrtc");
        println!("cargo:rustc-link-lib=dylib=cublas");
    } else {
        println!(
            "cargo:warning=barellm-cuda: found toolkit at {} but no libcudart.so under lib64/lib",
            root.display()
        );
    }

    // The Driver API loader (libcuda.so.1) ships with the NVIDIA driver.
    match driver_lib_dir() {
        Some(dir) => {
            println!("cargo:rustc-link-search=native={}", dir.display());
            println!("cargo:rustc-link-lib=dylib=cuda");
        }
        None => {
            println!(
                "cargo:warning=barellm-cuda: libcuda.so.1 (driver) not found; \
                 GPU runs will fail until the NVIDIA driver is installed"
            );
        }
    }

    // We declare the handful of CUDA entry points we need as raw `extern "C"`
    // in src/sys.rs, so we don't need the toolkit headers on the include path
    // (no nvcc, no -I). The `root` is still validated above via cuda_runtime.h.
    let _ = root;
}