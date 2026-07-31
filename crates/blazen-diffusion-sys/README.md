# diffusion-rs-sys (Blazen fork)

Low-level bindings to
[stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp). Blazen fork
of [`diffusion-rs-sys`](https://github.com/newfla/diffusion-rs) `0.1.19`. The safe
high-level API lives in `diffusion-rs` (consumed unmodified).

## What Blazen changed

Same surgery as the `whisper-rs-sys` / `llama-cpp-sys-2` forks: adds a
`system-ggml` cargo feature whose `build.rs` sets `SD_USE_SYSTEM_GGML=ON` and
`CMAKE_PREFIX_PATH=$DEP_GGML_PREFIX`, and skips the historic
`cargo:rustc-link-lib=static=ggml*` emit, so stable-diffusion.cpp's cmake links the
single shared [`blazen-ggml-sys`](../blazen-ggml-sys) build instead of its own
in-tree ggml — the second of three ggml duplications eliminated. See the
`blazen-ggml-sys` README for the full rationale.

`system-ggml` is opt-in; with default features this crate compiles its own in-tree
ggml and is fully self-contained.

## Maintainer note (crate size)

The vendored `stable-diffusion.cpp/` tree is large (~140 MB on disk, dominated by
`src/vocab/*.hpp` tokenizer tables that are `#include`d by the text encoders). The
packaged `.crate` gzips to ~14 MB. The in-tree `ggml/**` is needed for the default
(non-`system-ggml`) build, so it is **not** trimmable from `include` without
breaking that path.

## Publishing & re-sync

Published to the private **zreg** registry under the **same name and version as
upstream** (`diffusion-rs-sys = 0.1.19`). Consumers route to the fork via:

```toml
[patch.crates-io]
diffusion-rs-sys = { version = "=0.1.19", registry = "zreg" }
```

Re-sync upstream with `scripts/revendor.sh diffusion`; pins live in
`scripts/fork-pins.toml` (upstream sha `ca460be…`).
