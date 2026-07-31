# whisper-rs-sys (Blazen fork)

Low-level bindings to [whisper.cpp](https://github.com/ggml-org/whisper.cpp).
Blazen fork of [`whisper-rs-sys`](https://codeberg.org/tazz4843/whisper-rs)
`0.15.0`. The safe high-level API lives in `whisper-rs` (consumed unmodified).

## What Blazen changed

Adds a `system-ggml` cargo feature. When enabled, the fork's `build.rs` sets
`WHISPER_USE_SYSTEM_GGML=ON` and `CMAKE_PREFIX_PATH=$DEP_GGML_PREFIX` so
whisper.cpp's cmake calls `find_package(ggml REQUIRED)` against the single shared
[`blazen-ggml-sys`](../blazen-ggml-sys) build instead of compiling its own in-tree
ggml. The dependency is declared at **both** `[dependencies]` and
`[build-dependencies]` (build.rs needs the `DEP_GGML_PREFIX` link var; the lib link
needs the resolved ggml). This kills one of the three ggml duplications that the
`-Wl,--allow-multiple-definition` band-aid papered over — see the `blazen-ggml-sys`
README for the full rationale.

`system-ggml` is opt-in; with default features this crate compiles its own in-tree
ggml and is fully self-contained.

## Publishing & re-sync

Published to the private **zreg** registry under the **same name and version as
upstream** (`whisper-rs-sys = 0.15.0`). Consumers route to the fork via:

```toml
[patch.crates-io]
whisper-rs-sys = { version = "=0.15.0", registry = "zreg" }
```

Re-sync upstream with `scripts/revendor.sh whisper`; pins live in
`scripts/fork-pins.toml` (upstream sha `7558e1b…`).
