<!--
================================================================================
BLAZEN FORK — esaxx-rs 0.1.10 with the hardcoded /MT static-CRT removed
================================================================================
Blazen patch of esaxx-rs 0.1.10 (upstream github.com/Narsil/esaxx-rs, sha
dacdea3…). Upstream's build.rs hardcodes `.static_crt(true)` (/MT) on the
linux+windows and macOS arms. Rust's MSVC default for cdylib targets is /MD, as
is the pyke ort-sys prebuilt and every cmake-driven -sys crate. The hardcoded /MT
produced LNK2038 'RuntimeLibrary' mismatch on Windows MSVC for every cdylib
consumer of tokenizers' `esaxx_fast` feature (transitively via
ct2rs / fastembed-rs / candle-core's tokenizers default-features). The patch
drops the `.static_crt(true)` calls so cc-rs honors CARGO_CFG_TARGET_FEATURE
crt-static like every other cc-rs crate. See build.rs.

Published to the private zreg registry as `esaxx-rs = 0.1.10`; consumed via
`[patch.crates-io] esaxx-rs = { version = "=0.1.10", registry = "zreg" }`.
Re-sync with `scripts/revendor.sh esaxx` (pins in scripts/fork-pins.toml).
================================================================================
-->

![](https://github.com/Narsil/esaxx-rs/workflows/build/badge.svg)

# esaxx-rs

This code implements a fast suffix tree / suffix array.

This code is taken from ![sentencepiece](https://github.com/google/sentencepiece) 
and to be used by ![hugging face](https://github.com/huggingface/tokenizers/).


Small wrapper around sentencepiece's esaxx suffix array C++ library.
Usage

```rust
let string = "abracadabra";
let suffix = esaxx_rs::suffix(string).unwrap();
let chars: Vec<_> = string.chars().collect();
let mut iter = suffix.iter();
assert_eq!(iter.next().unwrap(), (&chars[..4], 2)); // abra
assert_eq!(iter.next(), Some((&chars[..1], 5))); // a
assert_eq!(iter.next(), Some((&chars[1..4], 2))); // bra
assert_eq!(iter.next(), Some((&chars[2..4], 2))); // ra
assert_eq!(iter.next(), Some((&chars[..0], 11))); // ''
assert_eq!(iter.next(), None);
```
