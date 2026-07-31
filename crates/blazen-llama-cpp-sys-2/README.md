# llama-cpp-sys-2 (Blazen fork)

Low-level bindings to [llama.cpp](https://github.com/ggml-org/llama.cpp). Blazen
fork of [`llama-cpp-sys-2`](https://github.com/utilityai/llama-cpp-rs) `0.1.146`.
The safe high-level API lives in `llama-cpp-2` (consumed unmodified from crates.io).

## What Blazen changed

Upstream already exposes a `system-ggml` cargo feature that sets
`LLAMA_USE_SYSTEM_GGML=ON`, but it does **not** wire `CMAKE_PREFIX_PATH` from a
`DEP_GGML_PREFIX` env var, so cmake can't find an externally-built ggml. This fork
adds three lines to `build.rs` (around the existing `system-ggml` branch) that read
`DEP_GGML_PREFIX` and pass it as `CMAKE_PREFIX_PATH` alongside
`LLAMA_USE_SYSTEM_GGML=ON`, plus a `Cargo.toml` edge so `system-ggml` pulls in
`dep:blazen-ggml-sys`. This lets llama.cpp link against the single shared
[`blazen-ggml-sys`](../blazen-ggml-sys) build instead of its own bundled ggml —
the third of three ggml duplications eliminated. See that crate's README for the
full rationale.

`system-ggml` is opt-in; with default features this crate still compiles its own
in-tree ggml and is fully self-contained.

## Publishing & re-sync

Published to the private **zreg** registry under the **same name and version as
upstream** (`llama-cpp-sys-2 = 0.1.146`); zreg is a separate index from crates.io,
and consumers route to the fork via a `[patch.crates-io]` registry patch:

```toml
[patch.crates-io]
llama-cpp-sys-2 = { version = "=0.1.146", registry = "zreg" }
```

Re-sync upstream with `scripts/revendor.sh llama`; pins live in
`scripts/fork-pins.toml` (upstream sha `4afdaf0…`).
