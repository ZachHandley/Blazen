// Forked from upstream whisper-rs-sys 0.15.0 — keep clippy quiet on
// upstream patterns the Blazen workspace's lint policy normally flags.
#![allow(clippy::all)]

extern crate bindgen;
extern crate semver;

use cmake::Config;
use std::env;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::PathBuf;

fn cmd_ok(cmd: &str, arg: &str) -> bool {
    std::process::Command::new(cmd)
        .arg(arg)
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}
fn any_env_dir(vars: &[&str]) -> bool {
    vars.iter().any(|v| {
        std::env::var(v)
            .map(|p| !p.is_empty() && std::path::Path::new(&p).exists())
            .unwrap_or(false)
    })
}
fn cuda_present() -> bool {
    cmd_ok("nvcc", "--version") || any_env_dir(&["CUDA_PATH", "CUDA_HOME", "CUDA_TOOLKIT_ROOT_DIR"])
}
fn rocm_present() -> bool {
    cmd_ok("hipcc", "--version")
        || any_env_dir(&["HIP_PATH", "ROCM_PATH"])
        || std::path::Path::new("/opt/rocm").exists()
}
fn vulkan_present() -> bool {
    any_env_dir(&["VULKAN_SDK"]) || cmd_ok("glslc", "--version")
}

fn main() {
    let target = env::var("TARGET").unwrap();
    // Link C++ standard library
    if let Some(cpp_stdlib) = get_cpp_link_stdlib(&target) {
        println!("cargo:rustc-link-lib=dylib={}", cpp_stdlib);
    }
    // Link macOS Accelerate framework for matrix calculations
    if target.contains("apple") {
        println!("cargo:rustc-link-lib=framework=Accelerate");
        #[cfg(feature = "coreml")]
        {
            println!("cargo:rustc-link-lib=framework=Foundation");
            println!("cargo:rustc-link-lib=framework=CoreML");
        }
        #[cfg(feature = "metal")]
        {
            println!("cargo:rustc-link-lib=framework=Foundation");
            println!("cargo:rustc-link-lib=framework=Metal");
            println!("cargo:rustc-link-lib=framework=MetalKit");
        }
    }

    #[cfg(feature = "coreml")]
    println!("cargo:rustc-link-lib=static=whisper.coreml");

    #[cfg(feature = "openblas")]
    if env::var("BLAS_INCLUDE_DIRS").is_err() {
        println!("cargo:warning=feature `openblas` enabled but BLAS_INCLUDE_DIRS not set — skipping OpenBLAS backend.");
    } else {
        if let Ok(openblas_path) = env::var("OPENBLAS_PATH") {
            println!(
                "cargo::rustc-link-search={}",
                PathBuf::from(openblas_path).join("lib").display()
            );
        }
        if cfg!(windows) {
            println!("cargo:rustc-link-lib=libopenblas");
        } else {
            println!("cargo:rustc-link-lib=openblas");
        }
    }
    #[cfg(feature = "cuda")]
    if cuda_present() {
        println!("cargo:rustc-link-lib=cublas");
        println!("cargo:rustc-link-lib=cudart");
        println!("cargo:rustc-link-lib=cublasLt");
        println!("cargo:rustc-link-lib=cuda");
        cfg_if::cfg_if! {
            if #[cfg(target_os = "windows")] {
                let cuda_path = PathBuf::from(env::var("CUDA_PATH").unwrap()).join("lib/x64");
                println!("cargo:rustc-link-search={}", cuda_path.display());
            } else {
                println!("cargo:rustc-link-lib=culibos");
                println!("cargo:rustc-link-search=/usr/local/cuda/lib64");
                println!("cargo:rustc-link-search=/usr/local/cuda/lib64/stubs");
                println!("cargo:rustc-link-search=/opt/cuda/lib64");
                println!("cargo:rustc-link-search=/opt/cuda/lib64/stubs");
            }
        }
    } else {
        println!("cargo:warning=feature `cuda` enabled but CUDA toolkit not detected — skipping CUDA backend.");
    }
    #[cfg(feature = "hipblas")]
    if !rocm_present() {
        println!("cargo:warning=feature `hipblas` enabled but ROCm/HIP toolchain not detected — skipping HIP backend.");
    } else {
        cfg_if::cfg_if! {
            if #[cfg(target_os = "windows")] {
                println!("cargo:warning=feature `hipblas` enabled but ROCm 5.7 cannot be compiled on windows (https://github.com/ggerganov/whisper.cpp/issues/2202) — skipping HIP backend.");
            } else {
                println!("cargo:rustc-link-lib=hipblas");
                println!("cargo:rustc-link-lib=rocblas");
                println!("cargo:rustc-link-lib=amdhip64");

                println!("cargo:rerun-if-env-changed=HIP_PATH");

                let hip_path = match env::var("HIP_PATH") {
                    Ok(path) =>PathBuf::from(path),
                    Err(_) => PathBuf::from("/opt/rocm"),
                };
                let hip_lib_path = hip_path.join("lib");

                println!("cargo:rustc-link-search={}",hip_lib_path.display());
            }
        }
    }

    #[cfg(feature = "openmp")]
    {
        if target.contains("gnu") {
            println!("cargo:rustc-link-lib=gomp");
        } else if target.contains("apple") {
            println!("cargo:rustc-link-lib=omp");
            println!("cargo:rustc-link-search=/opt/homebrew/opt/libomp/lib");
        }
    }

    println!("cargo:rerun-if-changed=wrapper.h");

    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    let whisper_root = out.join("whisper.cpp");

    if !whisper_root.exists() {
        std::fs::create_dir_all(&whisper_root).unwrap();
        fs_extra::dir::copy("./whisper.cpp", &out, &Default::default()).unwrap_or_else(|e| {
            panic!(
                "Failed to copy whisper sources into {}: {}",
                whisper_root.display(),
                e
            )
        });
    }

    if env::var("WHISPER_DONT_GENERATE_BINDINGS").is_ok() {
        let _: u64 = std::fs::copy("src/bindings.rs", out.join("bindings.rs"))
            .expect("Failed to copy bindings.rs");
    } else {
        // https://github.com/rust-lang/rust-bindgen/issues/2691
        // https://github.com/rust-lang/rust-bindgen/issues/3264
        // https://gitlab.freedesktop.org/gstreamer/gst-plugins-rs/-/issues/779
        let package_msrv = match option_env!("CARGO_PKG_RUST_VERSION") {
            Some(v) if !v.is_empty() => {
                let v = semver::Version::parse(v).expect("Invalid CARGO_PKG_RUST_VERSION");
                bindgen::RustTarget::stable(v.minor, v.patch)
            }
            // as_chunks in utilities.rs requires 1.88+
            _ => bindgen::RustTarget::stable(88, 0),
        }
        .map_err(|v| v.to_string())
        .unwrap();

        let bindings = bindgen::Builder::default()
            .rust_edition(bindgen::RustEdition::Edition2021)
            .rust_target(package_msrv)
            .header("wrapper.h");

        #[cfg(feature = "metal")]
        {
            bindings = bindings.header("whisper.cpp/ggml/include/ggml-metal.h");
        }
        #[cfg(feature = "vulkan")]
        {
            bindings = bindings
                .header("whisper.cpp/ggml/include/ggml-vulkan.h")
                .clang_arg("-DGGML_USE_VULKAN=1");
        }

        let bindings = bindings
            .clang_arg("-I./whisper.cpp/")
            .clang_arg("-I./whisper.cpp/include")
            .clang_arg("-I./whisper.cpp/ggml/include")
            .parse_callbacks(Box::new(bindgen::CargoCallbacks::new()))
            .generate();

        match bindings {
            Ok(b) => {
                let out_path = PathBuf::from(env::var("OUT_DIR").unwrap());
                b.write_to_file(out_path.join("bindings.rs"))
                    .expect("Couldn't write bindings!");
            }
            Err(e) => {
                println!("cargo:warning=Unable to generate bindings: {}", e);
                println!("cargo:warning=Using bundled bindings.rs, which may be out of date");
                // copy src/bindings.rs to OUT_DIR
                std::fs::copy("src/bindings.rs", out.join("bindings.rs"))
                    .expect("Unable to copy bindings.rs");
            }
        }
    };

    // stop if we're on docs.rs
    if env::var("DOCS_RS").is_ok() {
        return;
    }

    let mut config = Config::new(&whisper_root);

    config
        .profile("Release")
        .define("BUILD_SHARED_LIBS", "OFF")
        .define("WHISPER_ALL_WARNINGS", "OFF")
        .define("WHISPER_ALL_WARNINGS_3RD_PARTY", "OFF")
        .define("WHISPER_BUILD_TESTS", "OFF")
        .define("WHISPER_BUILD_EXAMPLES", "OFF")
        .very_verbose(true)
        .pic(true);

    // Blazen fork: route ggml through blazen-ggml-sys when the
    // `system-ggml` cargo feature is on. The upstream whisper.cpp cmake
    // already exposes WHISPER_USE_SYSTEM_GGML which makes its build call
    // `find_package(ggml REQUIRED)` instead of compiling its in-tree
    // ggml. We point that find_package at the blazen-ggml-sys install
    // prefix via CMAKE_PREFIX_PATH (DEP_GGML_PREFIX is set by cargo because
    // blazen-ggml-sys declares `links = "ggml"`).
    #[cfg(feature = "system-ggml")]
    {
        let ggml_prefix = env::var("DEP_GGML_PREFIX")
            .expect("DEP_GGML_PREFIX must be set when `system-ggml` feature is on (provided by blazen-ggml-sys via its `links = \"ggml\"` Cargo manifest entry)");
        println!("cargo:warning=blazen-whisper-sys: routing ggml via blazen-ggml-sys at {ggml_prefix}");
        config.define("WHISPER_USE_SYSTEM_GGML", "ON");
        config.define("CMAKE_PREFIX_PATH", &ggml_prefix);
        println!("cargo:rerun-if-env-changed=DEP_GGML_PREFIX");
    }

    if cfg!(target_os = "windows") {
        config.cxxflag("/utf-8");
        println!("cargo:rustc-link-lib=advapi32");
    }

    if target.contains("msvc") {
        // Force the dynamic CRT (/MD). The ort-sys prebuilt and Rust's cdylib
        // default are /MD; whisper.cpp otherwise builds /MT, which collides at
        // link time (LNK2038 RuntimeLibrary mismatch + LNK2005 duplicate
        // std::locale symbols in whisper.obj). CMP0091=NEW is required because
        // whisper.cpp's CMakeLists predates the abstraction and would otherwise
        // ignore CMAKE_MSVC_RUNTIME_LIBRARY.
        config.define("CMAKE_POLICY_DEFAULT_CMP0091", "NEW");
        config.define("CMAKE_MSVC_RUNTIME_LIBRARY", "MultiThreadedDLL");
        config.static_crt(false);
    }

    if cfg!(feature = "coreml") {
        config.define("WHISPER_COREML", "ON");
        config.define("WHISPER_COREML_ALLOW_FALLBACK", "1");
    }

    if cfg!(feature = "cuda") {
        if cuda_present() {
            config.define("GGML_CUDA", "ON");
            config.define("CMAKE_POSITION_INDEPENDENT_CODE", "ON");
            config.define("CMAKE_CUDA_FLAGS", "-Xcompiler=-fPIC");
        } else {
            println!("cargo:warning=feature `cuda` enabled but CUDA toolkit not detected — skipping CUDA backend.");
        }
    }

    if cfg!(feature = "hipblas") {
        if rocm_present() && !cfg!(windows) {
            config.define("GGML_HIP", "ON");
            config.define("CMAKE_C_COMPILER", "hipcc");
            config.define("CMAKE_CXX_COMPILER", "hipcc");
            println!("cargo:rerun-if-env-changed=AMDGPU_TARGETS");
            if let Ok(gpu_targets) = env::var("AMDGPU_TARGETS") {
                config.define("AMDGPU_TARGETS", gpu_targets);
            }
        } else if cfg!(windows) {
            println!("cargo:warning=feature `hipblas` enabled but ROCm 5.7 cannot be compiled on windows (https://github.com/ggerganov/whisper.cpp/issues/2202) — skipping HIP backend.");
        } else {
            println!("cargo:warning=feature `hipblas` enabled but ROCm/HIP toolchain not detected — skipping HIP backend.");
        }
    }

    if cfg!(feature = "vulkan") {
        if !vulkan_present() {
            println!("cargo:warning=feature `vulkan` enabled but Vulkan SDK not detected — skipping Vulkan backend.");
        } else {
            config.define("GGML_VULKAN", "ON");
            if cfg!(windows) {
                println!("cargo:rerun-if-env-changed=VULKAN_SDK");
                println!("cargo:rustc-link-lib=vulkan-1");
                let vulkan_path = match env::var("VULKAN_SDK") {
                    Ok(path) => PathBuf::from(path),
                    Err(_) => panic!(
                        "Please install Vulkan SDK and ensure that VULKAN_SDK env variable is set"
                    ),
                };
                let vulkan_lib_path = vulkan_path.join("Lib");
                println!("cargo:rustc-link-search={}", vulkan_lib_path.display());
            } else if cfg!(target_os = "macos") {
                println!("cargo:rerun-if-env-changed=VULKAN_SDK");
                println!("cargo:rustc-link-lib=vulkan");
                let vulkan_path = match env::var("VULKAN_SDK") {
                    Ok(path) => PathBuf::from(path),
                    Err(_) => panic!(
                        "Please install Vulkan SDK and ensure that VULKAN_SDK env variable is set"
                    ),
                };
                let vulkan_lib_path = vulkan_path.join("lib");
                println!("cargo:rustc-link-search={}", vulkan_lib_path.display());
            } else {
                println!("cargo:rustc-link-lib=vulkan");
            }
        }
    }

    if cfg!(feature = "openblas") {
        if env::var("BLAS_INCLUDE_DIRS").is_err() {
            println!("cargo:warning=feature `openblas` enabled but BLAS_INCLUDE_DIRS not set — skipping OpenBLAS backend.");
        } else {
            config.define("GGML_BLAS", "ON");
            config.define("GGML_BLAS_VENDOR", "OpenBLAS");
            config.define("BLAS_INCLUDE_DIRS", env::var("BLAS_INCLUDE_DIRS").unwrap());
            println!("cargo:rerun-if-env-changed=BLAS_INCLUDE_DIRS");
        }
    }

    if cfg!(feature = "metal") {
        config.define("GGML_METAL", "ON");
        config.define("GGML_METAL_NDEBUG", "ON");
        config.define("GGML_METAL_EMBED_LIBRARY", "ON");
    } else {
        // Metal is enabled by default, so we need to explicitly disable it
        config.define("GGML_METAL", "OFF");
    }

    if cfg!(debug_assertions) || cfg!(feature = "force-debug") {
        // debug builds are too slow to even remotely be usable,
        // so we build with optimizations even in debug mode
        config.define("CMAKE_BUILD_TYPE", "RelWithDebInfo");
        config.cxxflag("-DWHISPER_DEBUG");
    } else {
        // we're in release mode, explicitly set to release mode
        // see also https://codeberg.org/tazz4843/whisper-rs/issues/226
        config.define("CMAKE_BUILD_TYPE", "Release");
    }

    // Allow passing any WHISPER or CMAKE compile flags
    for (key, value) in env::vars() {
        let is_whisper_flag =
            key.starts_with("WHISPER_") && key != "WHISPER_DONT_GENERATE_BINDINGS";
        let is_ggml_flag = key.starts_with("GGML_");
        let is_cmake_flag = key.starts_with("CMAKE_");
        if is_whisper_flag || is_ggml_flag || is_cmake_flag {
            config.define(&key, &value);
        }
    }

    if cfg!(not(feature = "openmp")) {
        config.define("GGML_OPENMP", "OFF");
    }

    if cfg!(feature = "intel-sycl") {
        config.define("BUILD_SHARED_LIBS", "ON");
        config.define("GGML_SYCL", "ON");
        config.define("GGML_SYCL_TARGET", "INTEL");
        config.define("CMAKE_C_COMPILER", "icx");
        config.define("CMAKE_CXX_COMPILER", "icpx");
    }

    let destination = config.build();

    add_link_search_path(&out.join("build")).unwrap();

    println!("cargo:rustc-link-search=native={}", destination.display());
    // When the `system-ggml` Blazen fork feature is on, ggml comes from
    // blazen-ggml-sys (which already emitted its own
    // `cargo:rustc-link-lib=static=ggml{,-base,-cpu}` lines from its
    // build.rs). Re-emitting them here would either no-op or, worse,
    // produce duplicate-symbol errors at link time — exactly the failure
    // mode this fork is meant to eliminate. So skip them in that mode.
    if cfg!(feature = "intel-sycl") {
        println!("cargo:rustc-link-lib=whisper");
        #[cfg(not(feature = "system-ggml"))]
        {
            println!("cargo:rustc-link-lib=ggml");
            println!("cargo:rustc-link-lib=ggml-base");
            println!("cargo:rustc-link-lib=ggml-cpu");
        }
    } else {
        println!("cargo:rustc-link-lib=static=whisper");
        #[cfg(not(feature = "system-ggml"))]
        {
            println!("cargo:rustc-link-lib=static=ggml");
            println!("cargo:rustc-link-lib=static=ggml-base");
            println!("cargo:rustc-link-lib=static=ggml-cpu");
        }
    }
    if cfg!(target_os = "macos")
        || (cfg!(feature = "openblas") && env::var("BLAS_INCLUDE_DIRS").is_ok())
    {
        println!("cargo:rustc-link-lib=static=ggml-blas");
    }
    if cfg!(feature = "vulkan") && vulkan_present() {
        if cfg!(feature = "intel-sycl") {
            println!("cargo:rustc-link-lib=ggml-vulkan");
        } else {
            println!("cargo:rustc-link-lib=static=ggml-vulkan");
        }
    }

    if cfg!(feature = "hipblas") && rocm_present() && !cfg!(windows) {
        println!("cargo:rustc-link-lib=static=ggml-hip");
    }

    // Under system-ggml the metal backend is part of the shared
    // blazen-ggml-sys archive and is force-loaded exactly once by
    // llama-cpp-sys-2's system-ggml branch — re-emitting it here would
    // double-load libggml-metal.a (duplicate symbols), the very failure the
    // system-ggml fork exists to avoid (mirrors the ggml{,-base,-cpu} skip
    // above). For the in-tree build, whole-archive,-bundle so the registry's
    // ggml_backend_metal_reg member isn't dropped by the linker.
    #[cfg(all(feature = "metal", not(feature = "system-ggml")))]
    println!("cargo:rustc-link-lib=static:+whole-archive,-bundle=ggml-metal");

    if cfg!(feature = "cuda") && cuda_present() {
        println!("cargo:rustc-link-lib=static=ggml-cuda");
    }

    if cfg!(feature = "openblas") && env::var("BLAS_INCLUDE_DIRS").is_ok() {
        println!("cargo:rustc-link-lib=static=ggml-blas");
    }

    if cfg!(feature = "intel-sycl") {
        println!("cargo:rustc-link-lib=ggml-sycl");
    }

    println!(
        "cargo:WHISPER_CPP_VERSION={}",
        get_whisper_cpp_version(&whisper_root)
            .expect("Failed to read whisper.cpp CMake config")
            .expect("Could not find whisper.cpp version declaration"),
    );

    // for whatever reason this file is generated during build and triggers cargo complaining
    _ = std::fs::remove_file("bindings/javascript/package.json");
}

// From https://github.com/alexcrichton/cc-rs/blob/fba7feded71ee4f63cfe885673ead6d7b4f2f454/src/lib.rs#L2462
fn get_cpp_link_stdlib(target: &str) -> Option<&'static str> {
    if target.contains("msvc") {
        None
    } else if target.contains("apple") || target.contains("freebsd") || target.contains("openbsd") {
        Some("c++")
    } else if target.contains("android") {
        Some("c++_shared")
    } else {
        Some("stdc++")
    }
}

fn add_link_search_path(dir: &std::path::Path) -> std::io::Result<()> {
    if dir.is_dir() {
        println!("cargo:rustc-link-search={}", dir.display());
        for entry in std::fs::read_dir(dir)? {
            add_link_search_path(&entry?.path())?;
        }
    }
    Ok(())
}

fn get_whisper_cpp_version(whisper_root: &std::path::Path) -> std::io::Result<Option<String>> {
    let cmake_lists = BufReader::new(File::open(whisper_root.join("CMakeLists.txt"))?);

    for line in cmake_lists.lines() {
        let line = line?;

        if let Some(suffix) = line.strip_prefix(r#"project("whisper.cpp" VERSION "#) {
            let whisper_cpp_version = suffix.trim_end_matches(')');
            return Ok(Some(whisper_cpp_version.into()));
        }
    }

    Ok(None)
}
