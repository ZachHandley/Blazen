//! Stub generator for the Blazen Python bindings.
//!
//! Collects type metadata registered by `#[gen_stub_pyclass]` /
//! `#[gen_stub_pymethods]` annotations across the entire `blazen-py` crate
//! and writes `blazen.pyi` next to `pyproject.toml`.
//!
//! Run with:
//!
//! ```sh
//! cargo run --example stub_gen -p blazen-py
//! ```
//!
//! This is an `example` rather than a `bin` so that
//! `cargo build --workspace --all-features` (which enables
//! `extension-module`) does NOT try to link it against libpython.
//! Examples are only built when explicitly requested.
//!
//! The body is gated on `not(feature = "extension-module")` so that
//! `cargo test --no-run --workspace --all-features` (which is what
//! `cargo nextest run --workspace --all-features` invokes under the hood)
//! does not try to link an unusable example binary against a libpython
//! whose symbols have been stripped by `pyo3/extension-module`.
//! When that feature is on, the example is a no-op stub.

#[cfg(feature = "extension-module")]
fn main() {
    eprintln!(
        "stub_gen is disabled when the `extension-module` feature is on; \
         re-run without that feature: `cargo run --example stub_gen -p blazen-py`"
    );
    std::process::exit(2);
}

#[cfg(not(feature = "extension-module"))]
use std::fs;

#[cfg(not(feature = "extension-module"))]
fn main() {
    let stub = blazen::stub_info().expect("failed to gather stub info");
    stub.generate().expect("failed to generate blazen.pyi");

    // Post-process: convert Coroutine return types to async def syntax.
    //
    // pyo3-stub-gen 0.22.0 only marks methods as `async` when the Rust
    // function uses the `async fn` keyword. Our `future_into_py` methods
    // are synchronous Rust functions, so we annotate them with
    // `#[gen_stub(override_return_type(type_repr = "typing.Coroutine[...]"))]`
    // and then rewrite the stubs here for readability:
    //
    //   def foo(...) -> typing.Coroutine[typing.Any, typing.Any, T]:
    //     →  async def foo(...) -> T:
    let pyi_path = stub
        .pyproject_dir
        .expect("pyproject_dir not set")
        .join("blazen.pyi");
    let content = fs::read_to_string(&pyi_path).expect("failed to read blazen.pyi");
    let processed = rewrite_coroutine_to_async(&content);
    let processed = inject_exception_stubs(&processed);
    let processed = inject_module_aliases(&processed);
    let processed = inject_step_typevar(&processed);
    fs::write(&pyi_path, &processed).expect("failed to write blazen.pyi");

    assert_no_bodyless_defs(&processed);
}

/// Fail loudly if any `def` / `async def` in the generated stub is missing a body.
///
/// pyo3-stub-gen emits one of three valid forms for a method declaration:
///   1. `def foo(...) -> T: ...`                     (inline body)
///   2. `def foo(...) -> T:` + indented docstring    (docstring acts as body)
///   3. `def foo(...) -> T:` + indented statement(s) (real body)
///
/// Our post-processor must preserve the body. A regression in
/// [`try_rewrite_line`] previously dropped form-1's `...`, producing a bodyless
/// `async def` that mypy rejected as a syntax error. This check converts that
/// silent failure into a build-time panic so it never ships again.
#[cfg(not(feature = "extension-module"))]
fn assert_no_bodyless_defs(content: &str) {
    let lines: Vec<&str> = content.lines().collect();
    let mut errors: Vec<String> = Vec::new();

    for (idx, line) in lines.iter().enumerate() {
        let trimmed = line.trim_start();
        let is_def = trimmed.starts_with("def ") || trimmed.starts_with("async def ");
        if !is_def {
            continue;
        }
        // Inline body — already valid.
        if line.trim_end().ends_with(": ...") {
            continue;
        }
        // Must end with a colon to be a function header at all.
        if !line.trim_end().ends_with(':') {
            continue;
        }

        let def_indent = line.len() - trimmed.len();
        // Walk forward to the next non-blank, non-comment line.
        let mut next_meaningful: Option<&str> = None;
        for follow in &lines[idx + 1..] {
            let f_trim = follow.trim_start();
            if f_trim.is_empty() || f_trim.starts_with('#') {
                continue;
            }
            next_meaningful = Some(*follow);
            break;
        }
        let Some(next) = next_meaningful else {
            errors.push(format!(
                "line {}: bodyless def at EOF: {}",
                idx + 1,
                line.trim_end()
            ));
            continue;
        };
        let next_trimmed = next.trim_start();
        let next_indent = next.len() - next_trimmed.len();
        if next_indent > def_indent {
            // Properly indented body or docstring — valid.
            continue;
        }
        errors.push(format!(
            "line {}: bodyless def followed by sibling `{}` (no `...`, no docstring, no indented body):\n  {}",
            idx + 1,
            next_trimmed.split_whitespace().next().unwrap_or(""),
            line.trim_end()
        ));
    }

    if !errors.is_empty() {
        eprintln!("blazen.pyi has {} bodyless def(s):", errors.len());
        for err in &errors {
            eprintln!("  {err}");
        }
        panic!(
            "Generated blazen.pyi contains bodyless function declarations — this is a Python \
             syntax error. Fix the stub generator (likely `try_rewrite_line` in stub_gen.rs)."
        );
    }
}

/// Inject module-level type aliases that mirror Rust `pub type` aliases.
///
/// `pyo3-stub-gen` only emits classes registered via `#[gen_stub_pyclass]`
/// — it does not see runtime aliases registered with `m.add("Name", ...)`.
/// Each entry here corresponds to a `m.add(<alias>, py.get_type::<Py...>())`
/// call in `src/lib.rs`. Aliases are written as `Name = Target` near the
/// end of the file and added to `__all__` so re-exports work.
#[cfg(not(feature = "extension-module"))]
fn inject_module_aliases(content: &str) -> String {
    // (alias_name, target_class_name)
    const ALIASES: &[(&str, &str)] = &[("MediaSource", "ImageSource")];

    let alias_names: Vec<&str> = ALIASES.iter().map(|(n, _)| *n).collect();
    let with_all = inject_into_all(content, &alias_names);

    let mut block = String::from(
        "\n\n# --- Module-level type aliases -----------------------------------------\n",
    );
    block.push_str("# Mirror `pub type Foo = Bar;` declarations from the Rust crate so\n");
    block.push_str("# `from blazen import Foo` resolves at type-check time.\n\n");
    for (alias, target) in ALIASES {
        use std::fmt::Write as _;
        let _ = writeln!(block, "{alias} = {target}");
    }

    format!("{}{}", with_all.trim_end(), block)
}

/// Inject the `E` step `TypeVar` bound to the `Event` base class.
///
/// `pyo3-stub-gen` has no notion of generic `TypeVar`s, so the module-level
/// `E = typing.TypeVar("E", bound="Event")` declaration used by the typed
/// step/handler signatures must be injected by hand. It is inserted directly
/// after the generated `import typing` line in the header imports block
/// (import builtins / import enum / import os / import pathlib / import typing).
///
/// The bound is a quoted forward reference (`"Event"`) so the `TypeVar` can be
/// declared before the `Event` class is defined — class-definition ordering in
/// the generated stub is therefore irrelevant. The `TypeVar` is intentionally
/// NOT added to `__all__`: `TypeVars` are implementation detail of the typed
/// signatures, not re-exported public symbols.
#[cfg(not(feature = "extension-module"))]
fn inject_step_typevar(content: &str) -> String {
    const IMPORT_TYPING: &str = "import typing\n";
    const TYPEVAR_DECL: &str = "E = typing.TypeVar(\"E\", bound=\"Event\")\n";

    let Some(pos) = content.find(IMPORT_TYPING) else {
        return content.to_string();
    };
    let insert_at = pos + IMPORT_TYPING.len();

    let mut result = String::with_capacity(content.len() + TYPEVAR_DECL.len());
    result.push_str(&content[..insert_at]);
    result.push_str(TYPEVAR_DECL);
    result.push_str(&content[insert_at..]);
    result
}

/// Inject stub declarations for the 10 Blazen exception classes.
///
/// `pyo3::create_exception!` produces runtime-only Python exception classes
/// that are invisible to `pyo3-stub-gen`. Without this injection step, the
/// generated `blazen.pyi` would not declare `BlazenError`, `AuthError`,
/// `ProviderError`, etc., which breaks IDE autocompletion and type checking
/// for any code that does `except ProviderError as e: e.status`.
///
/// This function:
/// 1. Inserts a hand-written block of class declarations AFTER the
///    `__all__ = [...]` list, mirroring the hierarchy from
///    `crates/blazen-py/src/error.rs`.
/// 2. Adds the exception class names into `__all__` alphabetically.
///
/// `ProviderError` attributes (`provider`, `status`, etc.) are set on the
/// exception instance via `setattr` in the Rust mapper, but declared in
/// the stub with their typed signatures so IDE completion and type
/// checkers understand them.
#[cfg(not(feature = "extension-module"))]
// Body is dominated by a single hand-written Python-stub string literal;
// splitting it to satisfy the line threshold would only hurt readability.
#[allow(clippy::too_many_lines)]
fn inject_exception_stubs(content: &str) -> String {
    const EXCEPTION_STUBS: &str = r#"

# --- Exception hierarchy ---------------------------------------------------
# create_exception!-produced types are invisible to pyo3-stub-gen, so they
# are hand-declared here. Inheritance mirrors src/error.rs:
#   BlazenError <- builtins.Exception
#   AuthError / RateLimitError / TimeoutError / ValidationError /
#   ContentPolicyError / ProviderError / UnsupportedError /
#   ComputeError / MediaError  <- BlazenError
#
# Plus 9 per-backend subclasses of ProviderError (LlamaCppError,
# CandleLlmError, CandleEmbedError, MistralRsError, WhisperError,
# TtsError, DiffusionError, FastEmbedError, TractError) that are
# feature-gated at runtime in src/error.rs but always declared here for
# static type-checking.

class BlazenError(builtins.Exception):
    """Base class for all Blazen runtime errors."""
    ...

class AuthError(BlazenError):
    """Authentication failed (invalid / missing API key)."""
    ...

class RateLimitError(BlazenError):
    """Provider rate-limited the request."""
    ...

class TimeoutError(BlazenError):
    """The operation timed out."""
    ...

class ValidationError(BlazenError):
    """Invalid input rejected before the provider round-trip."""
    ...

class ContentPolicyError(BlazenError):
    """Provider rejected the request for policy reasons."""
    ...

class ProviderError(BlazenError):
    """Provider-side error. For HTTP failures, structured attributes are
    populated via `setattr` on the exception instance:
    - `provider`: str (e.g. "fal", "openrouter")
    - `status`: int | None (HTTP status, None for non-HTTP provider errors)
    - `endpoint`: str | None (request URL)
    - `request_id`: str | None (x-fal-request-id / x-request-id if present)
    - `detail`: str | None (parsed from JSON error body)
    - `raw_body`: str | None (response body, capped at 4 KiB)
    - `retry_after_ms`: int | None (parsed Retry-After header)
    """
    provider: str
    status: typing.Optional[int]
    endpoint: typing.Optional[str]
    request_id: typing.Optional[str]
    detail: typing.Optional[str]
    raw_body: typing.Optional[str]
    retry_after_ms: typing.Optional[int]

class UnsupportedError(BlazenError):
    """Requested capability is not supported by this provider / backend."""
    ...

class ComputeError(BlazenError):
    """Compute job error (cancelled, quota exceeded, etc)."""
    ...

class MediaError(BlazenError):
    """Media handling error (invalid input, size exceeded, etc)."""
    ...

# Per-backend ProviderError subclasses. Mirrors src/error.rs feature-gated
# create_exception! invocations (LlamaCppError, MistralRsError, etc.).
# Whether the class is actually registered at runtime depends on the
# corresponding Cargo feature being enabled (llamacpp, candle-llm, etc.),
# but they are always declared in the stub for static type-checking.

class LlamaCppError(ProviderError):
    """llama.cpp local-inference backend error (feature: `llamacpp`)."""
    ...

class CandleLlmError(ProviderError):
    """Candle local-LLM backend error (feature: `candle-llm`)."""
    ...

class CandleEmbedError(ProviderError):
    """Candle local-embedding backend error (feature: `candle-embed`)."""
    ...

class MistralRsError(ProviderError):
    """mistral.rs local-inference backend error (feature: `mistralrs`)."""
    ...

class WhisperError(ProviderError):
    """whisper.cpp transcription backend error (feature: `whispercpp`)."""
    ...

class TtsError(ProviderError):
    """Local any-tts backend error (feature: `tts`)."""
    ...

class DiffusionError(ProviderError):
    """Diffusion image-generation backend error (feature: `diffusion`)."""
    ...

class FastEmbedError(ProviderError):
    """fastembed embedding backend error (feature: `embed`, non-musl only)."""
    ...

class TractError(ProviderError):
    """Tract ONNX embedding backend error (feature: `tract`)."""
    ...

class MusicGenError(ProviderError):
    """Music / SFX generation backend error (features:
    `audio-music-musicgen`, `audio-music-audiogen`)."""
    ...

class RvcError(ProviderError):
    """RVC voice-conversion backend error (feature: `audio-vc-rvc`)."""
    ...
"#;

    // Insert exception names into __all__ alphabetically. Existing __all__
    // entries come from pyo3-stub-gen and are already sorted.
    const EXTRA_ALL_NAMES: &[&str] = &[
        "AuthError",
        "BlazenError",
        "CandleEmbedError",
        "CandleLlmError",
        "ComputeError",
        "ContentPolicyError",
        "DiffusionError",
        "FastEmbedError",
        "LlamaCppError",
        "MediaError",
        "MistralRsError",
        "MusicGenError",
        "ProviderError",
        "RateLimitError",
        "RvcError",
        "TimeoutError",
        "TractError",
        "TtsError",
        "UnsupportedError",
        "ValidationError",
        "WhisperError",
    ];

    let with_all = inject_into_all(content, EXTRA_ALL_NAMES);

    // Append the class-stub block at the end of the file.
    format!("{}{}", with_all.trim_end(), EXCEPTION_STUBS)
}

/// Insert `extras` into the existing `__all__ = [...]` block, keeping the
/// list alphabetically sorted. Each name is wrapped in double quotes and
/// matched case-sensitively.
#[cfg(not(feature = "extension-module"))]
fn inject_into_all(content: &str, extras: &[&str]) -> String {
    let Some(start) = content.find("__all__ = [") else {
        return content.to_string();
    };
    let Some(end_rel) = content[start..].find(']') else {
        return content.to_string();
    };
    let end = start + end_rel;

    let block = &content[start..end];
    // Extract existing quoted names.
    let mut names: Vec<String> = Vec::new();
    for piece in block.split(',') {
        let trimmed = piece.trim().trim_matches(|c: char| c == '[' || c == ']');
        let trimmed = trimmed
            .trim_start_matches("__all__")
            .trim_start_matches(" = [");
        let trimmed = trimmed.trim();
        if trimmed.starts_with('"') && trimmed.len() >= 2 {
            let inner = &trimmed[1..trimmed.len() - 1];
            if !inner.is_empty() {
                names.push(inner.to_string());
            }
        }
    }

    for extra in extras {
        if !names.iter().any(|n| n == extra) {
            names.push((*extra).to_string());
        }
    }
    names.sort();

    // Rebuild the __all__ block with 4-space indentation matching the
    // existing format.
    let mut rebuilt = String::from("__all__ = [\n");
    for n in &names {
        use std::fmt::Write as _;
        let _ = writeln!(rebuilt, "    \"{n}\",");
    }
    rebuilt.push(']');

    let mut result = String::with_capacity(content.len() + 256);
    result.push_str(&content[..start]);
    result.push_str(&rebuilt);
    result.push_str(&content[end + 1..]);
    result
}

/// Rewrite `def method(...) -> typing.Coroutine[typing.Any, typing.Any, T]:`
/// into `async def method(...) -> T:`.
#[cfg(not(feature = "extension-module"))]
fn rewrite_coroutine_to_async(content: &str) -> String {
    let mut result = String::with_capacity(content.len());
    for line in content.lines() {
        if let Some(rewritten) = try_rewrite_line(line) {
            result.push_str(&rewritten);
        } else {
            result.push_str(line);
        }
        result.push('\n');
    }
    result
}

#[cfg(not(feature = "extension-module"))]
fn try_rewrite_line(line: &str) -> Option<String> {
    // Match lines like:
    //   "    def foo(...) -> typing.Coroutine[typing.Any, typing.Any, SomeType]:"
    //   "    def foo(...) -> typing.Coroutine[typing.Any, typing.Any, None]:"
    let trimmed = line.trim_start();

    // Must start with "def " (not already "async def")
    if !trimmed.starts_with("def ") {
        return None;
    }

    // Find the return type annotation
    let arrow = line.rfind(") -> ")?;
    let after_arrow = &line[arrow + 5..]; // skip ") -> "

    // Check for the Coroutine pattern
    let prefix = "typing.Coroutine[typing.Any, typing.Any, ";
    if !after_arrow.starts_with(prefix) {
        return None;
    }

    // Extract the inner type (everything between the last comma+space and the trailing "]:")
    // and preserve whatever tail follows the "]:" (typically "" when a docstring follows
    // on the next line, or " ..." when pyo3-stub-gen emitted an inline body marker).
    // Dropping that tail produces a bodyless `async def`, which is a Python syntax error
    // unless a docstring happens to follow.
    let inner_start = arrow + 5 + prefix.len();
    let rest = &line[inner_start..];
    let end = rest.rfind("]:")?;
    let inner_type = &rest[..end];
    let trailing = &rest[end + 2..];

    // Reconstruct: replace "def " with "async def " and use the inner type
    let indent = &line[..line.len() - trimmed.len()];
    let sig = &trimmed[4..]; // skip "def "
    let paren_end = sig.find(") -> ")?;
    let method_sig = &sig[..=paren_end]; // "method_name(...)"

    Some(format!(
        "{indent}async def {method_sig} -> {inner_type}:{trailing}"
    ))
}
