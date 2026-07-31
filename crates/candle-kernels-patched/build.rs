//! Blazen nvcc-optional fork of `candle-kernels` 0.10.2's `build.rs`.
//!
//! Upstream unconditionally drives `cudaforge` (nvcc) to compile the CUDA
//! kernels to PTX + a `libmoe.a`, and emits `cargo:rustc-link-lib=cudart`.
//! That makes `candle-core/cuda` — and therefore `cargo --workspace
//! --all-features` — impossible to compile on any host without the CUDA
//! toolkit (e.g. the `macos-latest` `lint-macos` CI lane).
//!
//! This fork keeps the upstream path BYTE-IDENTICAL when a toolkit is present
//! (so the CUDA/nvidia lanes are unaffected), and adds a `stub_build()`
//! fallback for nvcc-less hosts:
//!   * writes a `ptx.rs` whose 11 PTX consts are empty `&'static str`s (the
//!     only symbols `src/lib.rs` consumes from `OUT_DIR/ptx.rs`), and
//!   * compiles a tiny C `libmoe.a` defining the three `moe_gemm_*` symbols
//!     (referenced by `candle-nn`/`candle-transformers` under `cuda`) as
//!     `abort()` stubs — link names only, never invoked on a non-CUDA host.
//! No `nvcc`, no `cudart`, no `stdc++` are required in stub mode.
//!
//! Stub mode triggers automatically when `cudaforge` cannot find a toolkit
//! (`NvccNotFound`/`CudaToolkitNotFound`), or explicitly when
//! `BLAZEN_CANDLE_KERNELS_NO_CUDA` is set — the latter lets a CUDA-equipped
//! workstation build/validate the portable (CPU/Metal) surface without
//! recompiling kernels.
//!
//! Re-vendor contract: on a candle bump, re-copy `candle-kernels`'s source and
//! re-apply this single `build.rs` divergence (`real_build()` is the verbatim
//! upstream body).

use cudaforge::{Error, KernelBuilder, Result};
use std::env;
use std::path::PathBuf;

fn main() -> Result<()> {
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rerun-if-changed=src/compatibility.cuh");
    println!("cargo::rerun-if-changed=src/cuda_utils.cuh");
    println!("cargo::rerun-if-changed=src/binary_op_macros.cuh");
    println!("cargo::rerun-if-env-changed=BLAZEN_CANDLE_KERNELS_NO_CUDA");
    println!("cargo::rerun-if-env-changed=BLAZEN_NO_CUDA");

    // `BLAZEN_NO_CUDA` is the unified workspace-wide switch (also honored by
    // the cudarc patch); `BLAZEN_CANDLE_KERNELS_NO_CUDA` stays as a crate-local
    // override.
    if env::var_os("BLAZEN_NO_CUDA").is_some()
        || env::var_os("BLAZEN_CANDLE_KERNELS_NO_CUDA").is_some()
    {
        return stub_build();
    }

    match real_build() {
        Ok(()) => Ok(()),
        // No CUDA toolkit on this host (e.g. macOS) — fall back to inert stubs
        // so `candle-core/cuda` still compiles + links. Any other error
        // (CompilationFailed, LinkingFailed, …) means a toolkit IS present and
        // genuinely broke, so it propagates.
        Err(Error::NvccNotFound(_)) | Err(Error::CudaToolkitNotFound(_)) => stub_build(),
        Err(e) => Err(e),
    }
}

/// Verbatim upstream `candle-kernels` 0.10.2 build body — runs only when a CUDA
/// toolkit is available. Do not diverge from upstream here; re-copy on bumps.
fn real_build() -> Result<()> {
    // Build for PTX
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let ptx_path = out_dir.join("ptx.rs");
    let bindings = KernelBuilder::new()
        .source_dir("src") // Scan src/ for .cu files
        .exclude(&["moe_*.cu"]) // Exclude moe kernels for ptx build
        .arg("--expt-relaxed-constexpr")
        .arg("-std=c++17")
        .arg("-O3")
        .build_ptx()?;

    bindings.write(&ptx_path)?;

    let mut moe_builder = KernelBuilder::default()
        .source_files(vec![
            "src/moe/moe_gguf.cu",
            "src/moe/moe_wmma.cu",
            "src/moe/moe_wmma_gguf.cu",
        ])
        .arg("--expt-relaxed-constexpr")
        .arg("-std=c++17")
        .arg("-O3");

    // Disable bf16 WMMA kernels on GPUs older than sm_80 (Ampere).
    // bf16 WMMA fragments require compute capability >= 8.0.
    let compute_cap = cudaforge::detect_compute_cap()
        .map(|arch| arch.base())
        .unwrap_or(80);
    if compute_cap < 80 {
        moe_builder = moe_builder.arg("-DNO_BF16_KERNEL");
    }

    let mut is_target_msvc = false;
    if let Ok(target) = std::env::var("TARGET") {
        if target.contains("msvc") {
            is_target_msvc = true;
            moe_builder = moe_builder.arg("-D_USE_MATH_DEFINES");
        }
    }

    if !is_target_msvc {
        moe_builder = moe_builder.arg("-Xcompiler").arg("-fPIC");
    }

    moe_builder.build_lib(out_dir.join("libmoe.a"))?;
    println!("cargo:rustc-link-search={}", out_dir.display());
    println!("cargo:rustc-link-lib=moe");
    println!("cargo:rustc-link-lib=dylib=cudart");
    if !is_target_msvc {
        println!("cargo:rustc-link-lib=stdc++");
    }
    Ok(())
}

/// nvcc-less fallback: emit empty PTX consts + a stub `libmoe.a` so every
/// `candle-*/cuda` crate compiles and links on a host without a CUDA toolkit.
fn stub_build() -> Result<()> {
    println!("cargo:warning=candle-kernels (Blazen patch): no CUDA toolkit detected — building inert stub kernels (PTX empty, moe symbols abort). CUDA is unavailable in this build.");

    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());

    // 1. Stub `ptx.rs`: the 11 consts `src/lib.rs` includes via the `ptx`
    //    module. Empty PTX is a valid `&'static str`; candle-core only loads
    //    these strings at runtime (cudarc dlopen), which never happens without
    //    a CUDA device, so empty bodies are inert.
    let consts = [
        "AFFINE",
        "BINARY",
        "CAST",
        "CONV",
        "FILL",
        "INDEXING",
        "QUANTIZED",
        "REDUCE",
        "SORT",
        "TERNARY",
        "UNARY",
    ];
    let mut ptx_rs = String::new();
    for name in consts {
        ptx_rs.push_str(&format!("pub const {name}: &str = \"\";\n"));
    }
    let ptx_path = out_dir.join("ptx.rs");
    std::fs::write(&ptx_path, ptx_rs)?;

    // 2. Stub `libmoe.a`: define the three `moe_gemm_*` symbols that
    //    `candle-nn`/`candle-transformers` reference under `cuda`. Compiled
    //    with the host C compiler — no nvcc, no cudart. They `abort()`; they
    //    are never reached on a host with no CUDA device.
    let moe_c = out_dir.join("blazen_moe_stub.c");
    std::fs::write(
        &moe_c,
        "#include <stdlib.h>\n\
         void moe_gemm_wmma(void) { abort(); }\n\
         void moe_gemm_gguf(void) { abort(); }\n\
         void moe_gemm_gguf_prefill(void) { abort(); }\n",
    )?;
    println!("cargo:rerun-if-changed={}", moe_c.display());

    cc::Build::new().file(&moe_c).compile("moe"); // emits libmoe.a + the rustc-link-search/-lib=static=moe
    Ok(())
}
