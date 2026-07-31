# blazen-ggml-sys

Vendored [ggml](https://github.com/ggml-org/ggml) C library, built **once** and
reused by Blazen's GGUF `-sys` forks (`llama-cpp-sys-2`, `whisper-rs-sys`,
`diffusion-rs-sys`) via Cargo's `links = "ggml"` mechanism.

## Why this crate exists

Upstream `llama-cpp-sys-2`, `whisper-rs-sys`, and `diffusion-rs-sys` each vendor
and compile their **own** copy of ggml. In a binary that enables more than one
engine (e.g. local LLM + whisper STT + stable-diffusion) that means **three**
copies of ggml's symbols in the link — historically papered over with
`-Wl,--allow-multiple-definition` (see `.cargo/config.toml` and
`bindings/go/cgo_link.go`).

`blazen-ggml-sys` builds ggml exactly once and exports its install prefix via the
`DEP_GGML_PREFIX` build-script variable. The three `-sys` forks each gained a
`system-ggml` cargo feature whose `build.rs` reads `DEP_GGML_PREFIX`, passes it as
`CMAKE_PREFIX_PATH`, and toggles each engine's `*_USE_SYSTEM_GGML=ON` cmake flag so
they `find_package(ggml)` against this single install instead of compiling their
own. That eliminates all three duplications and the multiple-definition band-aid.

> `system-ggml` is **opt-in**. Consumers that don't enable it still compile each
> engine's bundled ggml (self-contained, but duplicated). Blazen's `dedup-ggml`
> feature on `blazen-llm-llamacpp` is the on-switch.

## Scope

CPU + Apple Metal only. CUDA / HIP / Vulkan are deliberately **not** exposed as
cargo features here (`build.rs` forces `GGML_CUDA=OFF`, `GGML_HIP=OFF`,
`GGML_VULKAN=OFF`); accelerator backends are selected in each consuming engine.

## Provenance & publishing

The vendored tree at `vendor/ggml/` is upstream `ggml-org/ggml` pinned to the
commit shipped with `llama-cpp-sys-2 0.1.146`. Re-sync with
`scripts/revendor.sh ggml`; pins live in `scripts/fork-pins.toml`.

Published to the private **zreg** registry (`registry.blackleafdigital.com/cargo`).
The `-sys` forks pin an exact `blazen-ggml-sys` version (`ggml_fork_ver` in
`scripts/fork-pins.toml`) because `links = "ggml"` requires a single shared copy in
any dependency graph — bump it for all three forks together, never one.
