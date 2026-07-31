//! Workflow opaque objects: `WorkflowBuilder` and `Workflow`. Each async
//! method exposes both a `_blocking` C entry point and a future-returning
//! variant.
//!
//! ## Ownership conventions
//!
//! - `blazen_workflow_builder_new` returns a caller-owned `*mut BlazenWorkflowBuilder`.
//!   Free with [`blazen_workflow_builder_free`] unless it has been consumed
//!   by [`blazen_workflow_builder_build`], which transfers ownership of the
//!   inner builder into the resulting `Workflow` (the original handle stays
//!   alive but its inner builder slot is empty — subsequent method calls on
//!   the same handle will fail with `Validation`).
//! - `blazen_workflow_builder_build` writes a caller-owned `*mut BlazenWorkflow`
//!   into `out_workflow` on success. Free that with [`blazen_workflow_free`].
//! - The `*_blocking` and future-returning `_run` wrappers both produce
//!   caller-owned values. `_blocking` writes a `*mut BlazenWorkflowResult` into
//!   `out_result`; the future variant hands the result through
//!   [`blazen_future_take_workflow_result`].
//! - String accessors that produce `*mut c_char` (e.g.
//!   [`blazen_workflow_step_names_get`]) return caller-owned heap strings;
//!   free with [`crate::string::blazen_string_free`].
//! - Errors flow through `*mut *mut BlazenError` out-params on fallible calls;
//!   the future-returning variants instead funnel the error through
//!   `blazen_future_take_*`.
//!
//! `WorkflowBuilder::step` requires the `StepHandler` callback trampoline and
//! is deferred to Phase R5 (see the doc comment at the bottom of this file).

use std::ffi::c_char;
use std::sync::Arc;

use blazen_uniffi::errors::BlazenError as InnerError;
use blazen_uniffi::llm::TokenUsage as InnerTokenUsage;
use blazen_uniffi::workflow::{
    Event as InnerEvent, InputResponse as InnerInputResponse, Workflow as InnerWorkflow,
    WorkflowBuilder as InnerWorkflowBuilder, WorkflowEventSink,
    WorkflowHandler as InnerWorkflowHandler, WorkflowResult as InnerWorkflowResult,
};

use crate::bot::{BlazenWorkflowEventSinkVTable, CWorkflowEventSink};
use crate::error::BlazenError;
use crate::future::BlazenFuture;
use crate::llm_records::BlazenTokenUsage;
use crate::runtime::runtime;
use crate::string::{alloc_cstring, cstr_to_str};
use crate::workflow_records::BlazenWorkflowResult;

// ---------------------------------------------------------------------------
// Shared error-out helpers
// ---------------------------------------------------------------------------

/// Writes `e` to the out-param if non-null and returns `-1`. Centralises the
/// fallible-call epilogue so the per-method bodies stay focused on the happy
/// path.
///
/// # Safety
///
/// `out_err` must be null OR a valid destination for a single
/// `*mut BlazenError` write (typically a caller's stack-local
/// `*mut BlazenError` initialised to null).
unsafe fn write_error(out_err: *mut *mut BlazenError, e: InnerError) -> i32 {
    if !out_err.is_null() {
        // SAFETY: caller-supplied out-param; per the function-level contract
        // it's either null (handled above) or a valid destination for a
        // single pointer-sized write.
        unsafe {
            *out_err = BlazenError::from(e).into_ptr();
        }
    }
    -1
}

/// Writes a synthesised `Internal` error to the out-param and returns `-1`.
/// Used for null-pointer / UTF-8 input failures where there isn't an
/// originating `InnerError`.
///
/// # Safety
///
/// Same contract as [`write_error`]: `out_err` is null OR points at a single
/// writable `*mut BlazenError` slot.
unsafe fn write_internal_error(out_err: *mut *mut BlazenError, msg: &str) -> i32 {
    // SAFETY: forwarded to `write_error`; caller upholds the same contract.
    unsafe {
        write_error(
            out_err,
            InnerError::Internal {
                message: msg.into(),
            },
        )
    }
}

// ---------------------------------------------------------------------------
// BlazenWorkflowBuilder
// ---------------------------------------------------------------------------

/// Opaque wrapper around `blazen_uniffi::workflow::WorkflowBuilder`.
///
/// The inner `Arc` matches the `self: Arc<Self>` shape of the underlying
/// builder methods — the methods reach through an internal `Mutex<Option<_>>`
/// to consume + replace the in-progress core builder, so cloning the `Arc`
/// here is sound and lets each C entry point hand a fresh ref into the
/// inner method.
pub struct BlazenWorkflowBuilder(pub(crate) Arc<InnerWorkflowBuilder>);

/// Construct a new builder with the given UTF-8 `name`. Returns null on a
/// null pointer or non-UTF-8 input.
///
/// # Ownership
///
/// Returned pointer is caller-owned. Free with
/// [`blazen_workflow_builder_free`] unless it has been consumed by
/// [`blazen_workflow_builder_build`].
///
/// # Safety
///
/// `name` must be null OR a valid NUL-terminated UTF-8 buffer that remains
/// live for the duration of the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn blazen_workflow_builder_new(
    name: *const c_char,
) -> *mut BlazenWorkflowBuilder {
    // SAFETY: caller upholds the NUL-termination + lifetime contract.
    let Some(name) = (unsafe { cstr_to_str(name) }) else {
        return std::ptr::null_mut();
    };
    let inner = InnerWorkflowBuilder::new(name.to_owned());
    Box::into_raw(Box::new(BlazenWorkflowBuilder(inner)))
}

/// Sets the per-step timeout in milliseconds. Returns `0` on success or `-1`
/// on failure (writing the inner error to `out_err`).
///
/// # Safety
///
/// `builder` must be a valid pointer to a `BlazenWorkflowBuilder` previously
/// produced by [`blazen_workflow_builder_new`] (and not yet freed). `out_err`
/// is null OR a valid destination for one `*mut BlazenError` write.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn blazen_workflow_builder_step_timeout_ms(
    builder: *mut BlazenWorkflowBuilder,
    millis: u64,
    out_err: *mut *mut BlazenError,
) -> i32 {
    if builder.is_null() {
        // SAFETY: `out_err` upholds the function-level contract.
        return unsafe { write_internal_error(out_err, "null builder pointer") };
    }
    // SAFETY: caller has guaranteed `builder` is a live pointer.
    let builder = unsafe { &*builder };
    let inner = Arc::clone(&builder.0);
    match inner.step_timeout_ms(millis) {
        Ok(_) => 0,
        // SAFETY: `out_err` upholds the function-level contract.
        Err(e) => unsafe { write_error(out_err, e) },
    }
}

/// Sets the workflow-wide timeout in milliseconds. Returns `0` on success or
/// `-1` on failure (writing the inner error to `out_err`).
///
/// # Safety
///
/// Same as [`blazen_workflow_builder_step_timeout_ms`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn blazen_workflow_builder_timeout_ms(
    builder: *mut BlazenWorkflowBuilder,
    millis: u64,
    out_err: *mut *mut BlazenError,
) -> i32 {
    if builder.is_null() {
        // SAFETY: `out_err` upholds the function-level contract.
        return unsafe { write_internal_error(out_err, "null builder pointer") };
    }
    // SAFETY: caller has guaranteed `builder` is a live pointer.
    let builder = unsafe { &*builder };
    let inner = Arc::clone(&builder.0);
    match inner.timeout_ms(millis) {
        Ok(_) => 0,
        // SAFETY: `out_err` upholds the function-level contract.
        Err(e) => unsafe { write_error(out_err, e) },
    }
}

/// Disables the wall-clock execution timeout — the workflow runs until a
/// `StopEvent` (or an idle timeout / cost budget trips). Returns `0` on success
/// or `-1` on failure (writing the inner error to `out_err`). Mirrors
/// [`blazen_core::WorkflowBuilder::no_timeout`]; without it (and without
/// `timeout_ms`/`live`) the run inherits the core builder's default cap.
///
/// # Safety
///
/// Same as [`blazen_workflow_builder_step_timeout_ms`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn blazen_workflow_builder_no_timeout(
    builder: *mut BlazenWorkflowBuilder,
    out_err: *mut *mut BlazenError,
) -> i32 {
    if builder.is_null() {
        // SAFETY: `out_err` upholds the function-level contract.
        return unsafe { write_internal_error(out_err, "null builder pointer") };
    }
    // SAFETY: caller has guaranteed `builder` is a live pointer.
    let builder = unsafe { &*builder };
    let inner = Arc::clone(&builder.0);
    match inner.no_timeout() {
        Ok(_) => 0,
        // SAFETY: `out_err` upholds the function-level contract.
        Err(e) => unsafe { write_error(out_err, e) },
    }
}

/// Consumes the in-progress builder and produces a runnable `Workflow`,
/// writing the caller-owned `*mut BlazenWorkflow` into `out_workflow` on
/// success. Returns `0` on success or `-1` on failure.
///
/// On the success path the `BlazenWorkflowBuilder` handle remains live but
/// its internal builder slot is now empty; subsequent calls on the same
/// handle will fail with a `Validation` error. The handle itself must still
/// be released with [`blazen_workflow_builder_free`].
///
/// # Safety
///
/// `builder` must be a valid pointer to a `BlazenWorkflowBuilder` previously
/// produced by [`blazen_workflow_builder_new`] (and not yet freed).
/// `out_workflow` is null OR a valid destination for one `*mut BlazenWorkflow`
/// write. `out_err` is null OR a valid destination for one `*mut BlazenError`
/// write.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn blazen_workflow_builder_build(
    builder: *mut BlazenWorkflowBuilder,
    out_workflow: *mut *mut BlazenWorkflow,
    out_err: *mut *mut BlazenError,
) -> i32 {
    if builder.is_null() {
        // SAFETY: `out_err` upholds the function-level contract.
        return unsafe { write_internal_error(out_err, "null builder pointer") };
    }
    // SAFETY: caller has guaranteed `builder` is a live pointer.
    let builder = unsafe { &*builder };
    let inner = Arc::clone(&builder.0);
    match inner.build() {
        Ok(workflow) => {
            if !out_workflow.is_null() {
                // SAFETY: caller-supplied out-param; per the function-level
                // contract it's either null (handled above) or a valid
                // destination for a single pointer-sized write.
                unsafe {
                    *out_workflow = Box::into_raw(Box::new(BlazenWorkflow(workflow)));
                }
            }
            0
        }
        // SAFETY: `out_err` upholds the function-level contract.
        Err(e) => unsafe { write_error(out_err, e) },
    }
}

/// Frees a `BlazenWorkflowBuilder` handle previously produced by the cabi
/// surface. No-op on a null pointer.
///
/// # Safety
///
/// `builder` must be null OR a pointer previously produced by
/// [`blazen_workflow_builder_new`]. Calling this twice on the same non-null
/// pointer is a double-free.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn blazen_workflow_builder_free(builder: *mut BlazenWorkflowBuilder) {
    if builder.is_null() {
        return;
    }
    // SAFETY: caller upholds the `Box::into_raw` provenance contract.
    drop(unsafe { Box::from_raw(builder) });
}

// ---------------------------------------------------------------------------
// BlazenWorkflow
// ---------------------------------------------------------------------------

/// Opaque wrapper around `blazen_uniffi::workflow::Workflow`. The inner `Arc`
/// supports `self: Arc<Self>` async methods on the inner type.
pub struct BlazenWorkflow(pub(crate) Arc<InnerWorkflow>);

/// Synchronously runs the workflow with the given JSON `input_json` payload.
/// Blocks the calling thread on the cabi tokio runtime. Returns `0` on
/// success (writing a caller-owned `*mut BlazenWorkflowResult` to
/// `out_result`) or `-1` on failure (writing the inner error to `out_err`).
///
/// # Safety
///
/// `wf` must be a valid pointer to a `BlazenWorkflow`. `input_json` must be a
/// valid NUL-terminated UTF-8 buffer. `out_result` is null OR a valid
/// destination for one `*mut BlazenWorkflowResult` write. `out_err` is null
/// OR a valid destination for one `*mut BlazenError` write.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn blazen_workflow_run_blocking(
    wf: *const BlazenWorkflow,
    input_json: *const c_char,
    out_result: *mut *mut BlazenWorkflowResult,
    out_err: *mut *mut BlazenError,
) -> i32 {
    if wf.is_null() || input_json.is_null() {
        // SAFETY: `out_err` upholds the function-level contract.
        return unsafe { write_internal_error(out_err, "null pointer argument") };
    }
    // SAFETY: caller has guaranteed `wf` is a live pointer.
    let wf = unsafe { &*wf };
    // SAFETY: caller upholds the NUL-termination + lifetime contract on `input_json`.
    let input = match unsafe { cstr_to_str(input_json) } {
        Some(s) => s.to_owned(),
        // SAFETY: `out_err` upholds the function-level contract.
        None => return unsafe { write_internal_error(out_err, "input_json not valid UTF-8") },
    };
    let inner = Arc::clone(&wf.0);
    match runtime().block_on(async move { inner.run(input).await }) {
        Ok(result) => {
            if !out_result.is_null() {
                // SAFETY: caller-supplied out-param; per the function-level
                // contract it's either null (handled above) or a valid
                // destination for a single pointer-sized write.
                unsafe {
                    *out_result = BlazenWorkflowResult::from(result).into_ptr();
                }
            }
            0
        }
        // SAFETY: `out_err` upholds the function-level contract.
        Err(e) => unsafe { write_error(out_err, e) },
    }
}

/// Runs the workflow asynchronously, returning an opaque future handle
/// immediately. The caller waits via `blazen_future_wait` / `blazen_future_fd`
/// / `blazen_future_poll`, then takes the result via
/// [`blazen_future_take_workflow_result`].
///
/// Returns null if `wf` or `input_json` is null, or if `input_json` is not
/// valid UTF-8. Errors that surface during the async run are delivered
/// through `blazen_future_take_workflow_result`'s `err` out-param.
///
/// # Safety
///
/// `wf` must be a valid pointer to a `BlazenWorkflow`. `input_json` must be a
/// valid NUL-terminated UTF-8 buffer that remains valid for the duration of
/// this call (the buffer is copied before this function returns).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn blazen_workflow_run(
    wf: *const BlazenWorkflow,
    input_json: *const c_char,
) -> *mut BlazenFuture {
    if wf.is_null() || input_json.is_null() {
        return std::ptr::null_mut();
    }
    // SAFETY: caller has guaranteed `wf` is a live pointer.
    let wf = unsafe { &*wf };
    // SAFETY: caller upholds the NUL-termination + lifetime contract on `input_json`.
    let input = match unsafe { cstr_to_str(input_json) } {
        Some(s) => s.to_owned(),
        None => return std::ptr::null_mut(),
    };
    let inner = Arc::clone(&wf.0);
    BlazenFuture::spawn(async move { inner.run(input).await })
}

/// Synchronously launches the workflow and returns a live
/// [`BlazenWorkflowHandler`] instead of blocking for the final result. Blocks
/// the calling thread on the cabi tokio runtime only while the workflow is
/// launched; the workflow keeps running on the shared runtime afterwards.
///
/// Returns `0` on success (writing a caller-owned `*mut BlazenWorkflowHandler`
/// to `out_handler`) or `-1` on failure (writing the inner error to `out_err`).
///
/// # Safety
///
/// `wf` must be a valid pointer to a `BlazenWorkflow`. `input_json` must be a
/// valid NUL-terminated UTF-8 buffer. `out_handler` is null OR a valid
/// destination for one `*mut BlazenWorkflowHandler` write. `out_err` is null OR
/// a valid destination for one `*mut BlazenError` write.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn blazen_workflow_run_with_handler_blocking(
    wf: *const BlazenWorkflow,
    input_json: *const c_char,
    out_handler: *mut *mut BlazenWorkflowHandler,
    out_err: *mut *mut BlazenError,
) -> i32 {
    if wf.is_null() || input_json.is_null() {
        // SAFETY: `out_err` upholds the function-level contract.
        return unsafe { write_internal_error(out_err, "null pointer argument") };
    }
    // SAFETY: caller has guaranteed `wf` is a live pointer.
    let wf = unsafe { &*wf };
    // SAFETY: caller upholds the NUL-termination + lifetime contract on `input_json`.
    let input = match unsafe { cstr_to_str(input_json) } {
        Some(s) => s.to_owned(),
        // SAFETY: `out_err` upholds the function-level contract.
        None => return unsafe { write_internal_error(out_err, "input_json not valid UTF-8") },
    };
    let inner = Arc::clone(&wf.0);
    match runtime().block_on(async move { inner.run_with_handler(input).await }) {
        Ok(handler) => {
            if !out_handler.is_null() {
                // SAFETY: caller-supplied out-param; per the function-level
                // contract it's either null (handled above) or a valid
                // destination for a single pointer-sized write.
                unsafe {
                    *out_handler = BlazenWorkflowHandler(handler).into_ptr();
                }
            }
            0
        }
        // SAFETY: `out_err` upholds the function-level contract.
        Err(e) => unsafe { write_error(out_err, e) },
    }
}

/// Async variant of [`blazen_workflow_run_with_handler_blocking`]. Returns an
/// opaque future handle immediately; pop the resulting handler with
/// [`blazen_future_take_workflow_handler`].
///
/// Returns null if `wf` or `input_json` is null, or if `input_json` is not
/// valid UTF-8.
///
/// # Safety
///
/// `wf` must be a valid pointer to a `BlazenWorkflow`. `input_json` must be a
/// valid NUL-terminated UTF-8 buffer that remains valid for the duration of
/// this call (the buffer is copied before this function returns).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn blazen_workflow_run_with_handler(
    wf: *const BlazenWorkflow,
    input_json: *const c_char,
) -> *mut BlazenFuture {
    if wf.is_null() || input_json.is_null() {
        return std::ptr::null_mut();
    }
    // SAFETY: caller has guaranteed `wf` is a live pointer.
    let wf = unsafe { &*wf };
    // SAFETY: caller upholds the NUL-termination + lifetime contract on `input_json`.
    let input = match unsafe { cstr_to_str(input_json) } {
        Some(s) => s.to_owned(),
        None => return std::ptr::null_mut(),
    };
    let inner = Arc::clone(&wf.0);
    BlazenFuture::spawn::<Arc<InnerWorkflowHandler>, _>(async move {
        inner.run_with_handler(input).await
    })
}

/// Returns the number of registered steps in this workflow. Returns `0` if
/// `wf` is null.
///
/// Used together with [`blazen_workflow_step_names_get`] to iterate step
/// names without round-tripping a heap-allocated array across the FFI.
///
/// # Safety
///
/// `wf` must be null OR a valid pointer to a `BlazenWorkflow` previously
/// produced by the cabi surface.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn blazen_workflow_step_names_count(wf: *const BlazenWorkflow) -> usize {
    if wf.is_null() {
        return 0;
    }
    // SAFETY: caller has guaranteed `wf` is a live pointer.
    let wf = unsafe { &*wf };
    Arc::clone(&wf.0).step_names().len()
}

/// Returns the step name at position `idx` as a heap-allocated NUL-terminated
/// UTF-8 C string. Returns null if `wf` is null or `idx` is out of bounds.
///
/// # Ownership
///
/// Caller frees with [`crate::string::blazen_string_free`].
///
/// # Safety
///
/// `wf` must be null OR a valid pointer to a `BlazenWorkflow` previously
/// produced by the cabi surface.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn blazen_workflow_step_names_get(
    wf: *const BlazenWorkflow,
    idx: usize,
) -> *mut c_char {
    if wf.is_null() {
        return std::ptr::null_mut();
    }
    // SAFETY: caller has guaranteed `wf` is a live pointer.
    let wf = unsafe { &*wf };
    Arc::clone(&wf.0)
        .step_names()
        .get(idx)
        .map_or(std::ptr::null_mut(), |name| alloc_cstring(name))
}

/// Frees a `BlazenWorkflow` handle previously produced by the cabi surface.
/// No-op on a null pointer.
///
/// # Safety
///
/// `wf` must be null OR a pointer previously produced by
/// [`blazen_workflow_builder_build`] (or any other cabi function documenting
/// `BlazenWorkflow` ownership-transfer-to-caller semantics). Calling this
/// twice on the same non-null pointer is a double-free.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn blazen_workflow_free(wf: *mut BlazenWorkflow) {
    if wf.is_null() {
        return;
    }
    // SAFETY: caller upholds the `Box::into_raw` provenance contract.
    drop(unsafe { Box::from_raw(wf) });
}

// ---------------------------------------------------------------------------
// Typed future-take for WorkflowResult
// ---------------------------------------------------------------------------

/// Pops the `WorkflowResult` out of a future produced by any of the
/// workflow-result-returning cabi async wrappers (`blazen_workflow_run`,
/// `blazen_pipeline_run`, and — once R5 lands — `blazen_peer_client_run_remote_workflow`).
/// Returns `0` on success or `-1` on error.
///
/// On success, `out` receives a caller-owned `*mut BlazenWorkflowResult` (free
/// with [`crate::workflow_records::blazen_workflow_result_free`]). On error,
/// `err` receives a caller-owned `*mut BlazenError` (free with
/// [`crate::error::blazen_error_free`]).
///
/// # Safety
///
/// All three pointers must follow the cabi-future contract: `fut` is a live
/// future produced by `blazen_workflow_run` / `blazen_pipeline_run` /
/// `blazen_peer_client_run_remote_workflow`, observed completed via
/// `blazen_future_poll` / `_wait` / `_fd`. `out` and `err` are valid
/// destinations for a single `*mut` write (typically stack `*mut BlazenX`
/// locals — can be null to discard).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn blazen_future_take_workflow_result(
    fut: *mut BlazenFuture,
    out: *mut *mut BlazenWorkflowResult,
    err: *mut *mut BlazenError,
) -> i32 {
    // SAFETY: caller upholds the future-pointer contract documented above.
    match unsafe { BlazenFuture::take_typed::<InnerWorkflowResult>(fut) } {
        Ok(result) => {
            if !out.is_null() {
                // SAFETY: caller-supplied out-param; per the contract above
                // it's either null (handled) or a valid destination for a
                // single pointer-sized write.
                unsafe {
                    *out = BlazenWorkflowResult::from(result).into_ptr();
                }
            }
            0
        }
        Err(e) => {
            if !err.is_null() {
                // SAFETY: caller-supplied out-param; same contract as `out`.
                unsafe {
                    *err = BlazenError::from(e).into_ptr();
                }
            }
            -1
        }
    }
}

/// Pops a `Result<Arc<WorkflowHandler>, _>` future produced by
/// [`blazen_workflow_run_with_handler`], writing a caller-owned
/// `*mut BlazenWorkflowHandler` into `*out` on success. Returns `0` on success
/// or `-1` on failure (writes `*err`).
///
/// # Safety
///
/// `fut` is null OR a live future produced by
/// [`blazen_workflow_run_with_handler`], observed completed. `out` and `err`
/// are each null OR a valid destination for a single `*mut` write.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn blazen_future_take_workflow_handler(
    fut: *mut BlazenFuture,
    out: *mut *mut BlazenWorkflowHandler,
    err: *mut *mut BlazenError,
) -> i32 {
    // SAFETY: caller upholds the future-pointer contract documented above.
    match unsafe { BlazenFuture::take_typed::<Arc<InnerWorkflowHandler>>(fut) } {
        Ok(handler) => {
            if !out.is_null() {
                // SAFETY: out-param contract.
                unsafe {
                    *out = BlazenWorkflowHandler(handler).into_ptr();
                }
            }
            0
        }
        Err(e) => {
            if !err.is_null() {
                // SAFETY: out-param contract.
                unsafe {
                    *err = BlazenError::from(e).into_ptr();
                }
            }
            -1
        }
    }
}

// ===========================================================================
// BlazenWorkflowHandler — live control surface over a running workflow
// ===========================================================================

/// Opaque wrapper around `Arc<blazen_uniffi::workflow::WorkflowHandler>`.
///
/// Produced by [`blazen_workflow_run_with_handler`] /
/// [`blazen_workflow_run_with_handler_blocking`]. Exposes the full control
/// surface the uniffi `WorkflowHandler` provides: `emit`, `result`,
/// `stream_events`, `pause` / `resume`, `snapshot`, `respond_to_input`,
/// `abort`, plus running `usage_total` / `cost_total_usd`. Every async method
/// has a `_blocking` variant and a future-returning variant, matching the cabi
/// convention.
///
/// The inner `Arc` matches the `self: Arc<Self>` shape of the underlying uniffi
/// methods; each C entry point clones the `Arc` and hands the fresh ref into
/// the inner async method. The uniffi handler internally tracks its own
/// consumed-by-`result()` state behind an `AsyncMutex<Option<_>>`, so cloning
/// the outer `Arc` here is sound and the "already consumed" error flows back
/// through the normal error channel.
pub struct BlazenWorkflowHandler(pub(crate) Arc<InnerWorkflowHandler>);

impl BlazenWorkflowHandler {
    pub(crate) fn into_ptr(self) -> *mut BlazenWorkflowHandler {
        Box::into_raw(Box::new(self))
    }
}

impl From<Arc<InnerWorkflowHandler>> for BlazenWorkflowHandler {
    fn from(inner: Arc<InnerWorkflowHandler>) -> Self {
        Self(inner)
    }
}

/// Injects an external `Event` into a running (live-mode) workflow, routed to
/// whichever steps accept its type. Synchronous: blocks the calling thread on
/// the cabi runtime. Returns `0` on success or `-1` on failure (writing
/// `out_err`).
///
/// # Safety
///
/// `handler` must be null OR a live `BlazenWorkflowHandler`. `event_type` /
/// `payload_json` must be valid NUL-terminated UTF-8 buffers. `out_err` is null
/// OR a writable single-pointer slot.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn blazen_workflow_handler_emit(
    handler: *const BlazenWorkflowHandler,
    event_type: *const c_char,
    payload_json: *const c_char,
    out_err: *mut *mut BlazenError,
) -> i32 {
    if handler.is_null() {
        // SAFETY: `out_err` upholds the function-level contract.
        return unsafe {
            write_internal_error(out_err, "blazen_workflow_handler_emit: null handler")
        };
    }
    // SAFETY: caller upholds the NUL-termination + UTF-8 contract on `event_type`.
    let Some(event_type) = (unsafe { cstr_to_str(event_type) }) else {
        // SAFETY: `out_err` upholds the function-level contract.
        return unsafe { write_internal_error(out_err, "event_type not valid UTF-8") };
    };
    // SAFETY: caller upholds the NUL-termination + UTF-8 contract on `payload_json`.
    let Some(payload_json) = (unsafe { cstr_to_str(payload_json) }) else {
        // SAFETY: `out_err` upholds the function-level contract.
        return unsafe { write_internal_error(out_err, "payload_json not valid UTF-8") };
    };
    // SAFETY: caller has guaranteed `handler` is a live pointer.
    let inner = Arc::clone(&unsafe { &*handler }.0);
    let event = InnerEvent {
        event_type: event_type.to_owned(),
        data_json: payload_json.to_owned(),
    };
    match runtime().block_on(async move { inner.emit(event).await }) {
        Ok(()) => 0,
        // SAFETY: `out_err` upholds the function-level contract.
        Err(e) => unsafe { write_error(out_err, e) },
    }
}

/// Synchronously awaits the final workflow result, consuming the handler's
/// internal run state. Blocks the calling thread on the cabi runtime. Returns
/// `0` on success (writing a caller-owned `*mut BlazenWorkflowResult` into
/// `out_result`) or `-1` on failure (writing `out_err`).
///
/// # Safety
///
/// `handler` must be null OR a live `BlazenWorkflowHandler`. `out_result` /
/// `out_err` are each null OR a writable single-pointer slot.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn blazen_workflow_handler_result_blocking(
    handler: *const BlazenWorkflowHandler,
    out_result: *mut *mut BlazenWorkflowResult,
    out_err: *mut *mut BlazenError,
) -> i32 {
    if handler.is_null() {
        // SAFETY: `out_err` upholds the function-level contract.
        return unsafe {
            write_internal_error(out_err, "blazen_workflow_handler_result: null handler")
        };
    }
    // SAFETY: caller has guaranteed `handler` is a live pointer.
    let inner = Arc::clone(&unsafe { &*handler }.0);
    match runtime().block_on(async move { inner.result().await }) {
        Ok(result) => {
            if !out_result.is_null() {
                // SAFETY: out-param contract.
                unsafe {
                    *out_result = BlazenWorkflowResult::from(result).into_ptr();
                }
            }
            0
        }
        // SAFETY: `out_err` upholds the function-level contract.
        Err(e) => unsafe { write_error(out_err, e) },
    }
}

/// Async variant of [`blazen_workflow_handler_result_blocking`]. Returns a
/// `*mut BlazenFuture` (or null on a null handler); pop the result with
/// [`blazen_future_take_workflow_result`].
///
/// # Safety
///
/// `handler` must be null OR a live `BlazenWorkflowHandler`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn blazen_workflow_handler_result(
    handler: *const BlazenWorkflowHandler,
) -> *mut BlazenFuture {
    if handler.is_null() {
        return std::ptr::null_mut();
    }
    // SAFETY: caller has guaranteed `handler` is a live pointer.
    let inner = Arc::clone(&unsafe { &*handler }.0);
    BlazenFuture::spawn::<InnerWorkflowResult, _>(async move { inner.result().await })
}

/// Subscribes `sink` to the handler's intermediate-event stream until the
/// workflow completes. Returns immediately; the pump runs on the shared Tokio
/// runtime. The first call consumes the pre-subscribed initial stream so no
/// events are lost between `run_with_handler` and this call.
///
/// Each event is marshalled into a caller-owned `*mut BlazenEvent` and
/// delivered via `sink.on_event`; exactly one `sink.on_close` fires when the
/// stream ends, after which the sink (and its `user_data`) drops.
///
/// Returns `0` on success or `-1` on failure (writing `out_err`). The `sink`
/// `user_data` is CONSUMED regardless of the return value.
///
/// # Safety
///
/// `handler` must be null OR a live `BlazenWorkflowHandler`. `sink` satisfies
/// the [`BlazenWorkflowEventSinkVTable`] contract; its `user_data` is consumed.
/// `out_err` is null OR a writable single-pointer slot.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn blazen_workflow_handler_stream_events(
    handler: *const BlazenWorkflowHandler,
    sink: BlazenWorkflowEventSinkVTable,
    out_err: *mut *mut BlazenError,
) -> i32 {
    if handler.is_null() {
        (sink.drop_user_data)(sink.user_data);
        // SAFETY: `out_err` upholds the function-level contract.
        return unsafe {
            write_internal_error(
                out_err,
                "blazen_workflow_handler_stream_events: null handler",
            )
        };
    }
    // SAFETY: caller has guaranteed `handler` is a live pointer.
    let inner = Arc::clone(&unsafe { &*handler }.0);
    let sink_arc: Arc<dyn WorkflowEventSink> = Arc::new(CWorkflowEventSink::from_vtable(sink));
    match runtime().block_on(async move { inner.stream_events(sink_arc).await }) {
        Ok(()) => 0,
        // SAFETY: `out_err` upholds the function-level contract.
        Err(e) => unsafe { write_error(out_err, e) },
    }
}

/// Synchronously parks the event loop after the current step. Returns `0` on
/// success or `-1` on failure (writing `out_err`).
///
/// # Safety
///
/// `handler` must be null OR a live `BlazenWorkflowHandler`. `out_err` is null
/// OR a writable single-pointer slot.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn blazen_workflow_handler_pause(
    handler: *const BlazenWorkflowHandler,
    out_err: *mut *mut BlazenError,
) -> i32 {
    if handler.is_null() {
        // SAFETY: `out_err` upholds the function-level contract.
        return unsafe {
            write_internal_error(out_err, "blazen_workflow_handler_pause: null handler")
        };
    }
    // SAFETY: caller has guaranteed `handler` is a live pointer.
    let inner = Arc::clone(&unsafe { &*handler }.0);
    match runtime().block_on(async move { inner.pause().await }) {
        Ok(()) => 0,
        // SAFETY: `out_err` upholds the function-level contract.
        Err(e) => unsafe { write_error(out_err, e) },
    }
}

/// Synchronously resumes a parked event loop. Returns `0` on success or `-1`
/// on failure (writing `out_err`).
///
/// # Safety
///
/// `handler` must be null OR a live `BlazenWorkflowHandler`. `out_err` is null
/// OR a writable single-pointer slot.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn blazen_workflow_handler_resume(
    handler: *const BlazenWorkflowHandler,
    out_err: *mut *mut BlazenError,
) -> i32 {
    if handler.is_null() {
        // SAFETY: `out_err` upholds the function-level contract.
        return unsafe {
            write_internal_error(out_err, "blazen_workflow_handler_resume: null handler")
        };
    }
    // SAFETY: caller has guaranteed `handler` is a live pointer.
    let inner = Arc::clone(&unsafe { &*handler }.0);
    match runtime().block_on(async move { inner.resume_in_place().await }) {
        Ok(()) => 0,
        // SAFETY: `out_err` upholds the function-level contract.
        Err(e) => unsafe { write_error(out_err, e) },
    }
}

/// Synchronously captures a resumable snapshot of the current workflow state,
/// encoded as a JSON string. For a quiescent snapshot, call
/// [`blazen_workflow_handler_pause`] first. Returns `0` on success (writing a
/// caller-owned NUL-terminated UTF-8 C string into `out_json`, freed with
/// [`crate::string::blazen_string_free`]) or `-1` on failure (writing
/// `out_err`).
///
/// # Safety
///
/// `handler` must be null OR a live `BlazenWorkflowHandler`. `out_json` /
/// `out_err` are each null OR a writable single-pointer slot.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn blazen_workflow_handler_snapshot_blocking(
    handler: *const BlazenWorkflowHandler,
    out_json: *mut *mut c_char,
    out_err: *mut *mut BlazenError,
) -> i32 {
    if handler.is_null() {
        // SAFETY: `out_err` upholds the function-level contract.
        return unsafe {
            write_internal_error(out_err, "blazen_workflow_handler_snapshot: null handler")
        };
    }
    // SAFETY: caller has guaranteed `handler` is a live pointer.
    let inner = Arc::clone(&unsafe { &*handler }.0);
    match runtime().block_on(async move { inner.snapshot().await }) {
        Ok(json) => {
            if !out_json.is_null() {
                // SAFETY: out-param contract.
                unsafe {
                    *out_json = alloc_cstring(&json);
                }
            }
            0
        }
        // SAFETY: `out_err` upholds the function-level contract.
        Err(e) => unsafe { write_error(out_err, e) },
    }
}

/// Async variant of [`blazen_workflow_handler_snapshot_blocking`]. Returns a
/// `*mut BlazenFuture` (or null on a null handler); pop the JSON string with
/// [`crate::future::blazen_future_take_string`].
///
/// # Safety
///
/// `handler` must be null OR a live `BlazenWorkflowHandler`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn blazen_workflow_handler_snapshot(
    handler: *const BlazenWorkflowHandler,
) -> *mut BlazenFuture {
    if handler.is_null() {
        return std::ptr::null_mut();
    }
    // SAFETY: caller has guaranteed `handler` is a live pointer.
    let inner = Arc::clone(&unsafe { &*handler }.0);
    BlazenFuture::spawn::<String, _>(async move { inner.snapshot().await })
}

/// Synchronously delivers a human-in-the-loop response to a workflow that
/// auto-parked on an `InputRequestEvent`. `request_id` must match the parked
/// request; `response_json` is the JSON-encoded answer. Returns `0` on success
/// or `-1` on failure (writing `out_err`).
///
/// # Safety
///
/// `handler` must be null OR a live `BlazenWorkflowHandler`. `request_id` /
/// `response_json` must be valid NUL-terminated UTF-8 buffers. `out_err` is
/// null OR a writable single-pointer slot.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn blazen_workflow_handler_respond_to_input(
    handler: *const BlazenWorkflowHandler,
    request_id: *const c_char,
    response_json: *const c_char,
    out_err: *mut *mut BlazenError,
) -> i32 {
    if handler.is_null() {
        // SAFETY: `out_err` upholds the function-level contract.
        return unsafe {
            write_internal_error(
                out_err,
                "blazen_workflow_handler_respond_to_input: null handler",
            )
        };
    }
    // SAFETY: caller upholds the NUL-termination + UTF-8 contract on `request_id`.
    let Some(request_id) = (unsafe { cstr_to_str(request_id) }) else {
        // SAFETY: `out_err` upholds the function-level contract.
        return unsafe { write_internal_error(out_err, "request_id not valid UTF-8") };
    };
    // SAFETY: caller upholds the NUL-termination + UTF-8 contract on `response_json`.
    let Some(response_json) = (unsafe { cstr_to_str(response_json) }) else {
        // SAFETY: `out_err` upholds the function-level contract.
        return unsafe { write_internal_error(out_err, "response_json not valid UTF-8") };
    };
    // SAFETY: caller has guaranteed `handler` is a live pointer.
    let inner = Arc::clone(&unsafe { &*handler }.0);
    let response = InnerInputResponse {
        request_id: request_id.to_owned(),
        response_json: response_json.to_owned(),
    };
    match runtime().block_on(async move { inner.respond_to_input(response).await }) {
        Ok(()) => 0,
        // SAFETY: `out_err` upholds the function-level contract.
        Err(e) => unsafe { write_error(out_err, e) },
    }
}

/// Synchronously tears down the event loop. Any pending `result()` resolves
/// with a workflow error. Returns `0` on success or `-1` on failure (writing
/// `out_err`).
///
/// # Safety
///
/// `handler` must be null OR a live `BlazenWorkflowHandler`. `out_err` is null
/// OR a writable single-pointer slot.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn blazen_workflow_handler_abort(
    handler: *const BlazenWorkflowHandler,
    out_err: *mut *mut BlazenError,
) -> i32 {
    if handler.is_null() {
        // SAFETY: `out_err` upholds the function-level contract.
        return unsafe {
            write_internal_error(out_err, "blazen_workflow_handler_abort: null handler")
        };
    }
    // SAFETY: caller has guaranteed `handler` is a live pointer.
    let inner = Arc::clone(&unsafe { &*handler }.0);
    match runtime().block_on(async move { inner.abort().await }) {
        Ok(()) => 0,
        // SAFETY: `out_err` upholds the function-level contract.
        Err(e) => unsafe { write_error(out_err, e) },
    }
}

/// Synchronously snapshots the running aggregate token usage for this run.
/// Returns `0` on success (writing a caller-owned `*mut BlazenTokenUsage` into
/// `out_usage`, freed with [`crate::llm_records::blazen_token_usage_free`]) or
/// `-1` on failure (writing `out_err`).
///
/// # Safety
///
/// `handler` must be null OR a live `BlazenWorkflowHandler`. `out_usage` /
/// `out_err` are each null OR a writable single-pointer slot.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn blazen_workflow_handler_usage_total_blocking(
    handler: *const BlazenWorkflowHandler,
    out_usage: *mut *mut BlazenTokenUsage,
    out_err: *mut *mut BlazenError,
) -> i32 {
    if handler.is_null() {
        // SAFETY: `out_err` upholds the function-level contract.
        return unsafe {
            write_internal_error(out_err, "blazen_workflow_handler_usage_total: null handler")
        };
    }
    // SAFETY: caller has guaranteed `handler` is a live pointer.
    let inner = Arc::clone(&unsafe { &*handler }.0);
    match runtime().block_on(async move { inner.usage_total().await }) {
        Ok(usage) => {
            if !out_usage.is_null() {
                // SAFETY: out-param contract.
                unsafe {
                    *out_usage = BlazenTokenUsage::from(usage).into_ptr();
                }
            }
            0
        }
        // SAFETY: `out_err` upholds the function-level contract.
        Err(e) => unsafe { write_error(out_err, e) },
    }
}

/// Async variant of [`blazen_workflow_handler_usage_total_blocking`]. Returns a
/// `*mut BlazenFuture` (or null on a null handler); pop the usage with
/// [`blazen_future_take_token_usage`].
///
/// # Safety
///
/// `handler` must be null OR a live `BlazenWorkflowHandler`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn blazen_workflow_handler_usage_total(
    handler: *const BlazenWorkflowHandler,
) -> *mut BlazenFuture {
    if handler.is_null() {
        return std::ptr::null_mut();
    }
    // SAFETY: caller has guaranteed `handler` is a live pointer.
    let inner = Arc::clone(&unsafe { &*handler }.0);
    BlazenFuture::spawn::<InnerTokenUsage, _>(async move { inner.usage_total().await })
}

/// Synchronously snapshots the running aggregate cost in USD for this run.
/// Returns `0` on success (writing the cost into `out_cost`) or `-1` on failure
/// (writing `out_err`).
///
/// # Safety
///
/// `handler` must be null OR a live `BlazenWorkflowHandler`. `out_cost` is null
/// OR a valid destination for one `f64` write. `out_err` is null OR a writable
/// single-pointer slot.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn blazen_workflow_handler_cost_total_usd_blocking(
    handler: *const BlazenWorkflowHandler,
    out_cost: *mut f64,
    out_err: *mut *mut BlazenError,
) -> i32 {
    if handler.is_null() {
        // SAFETY: `out_err` upholds the function-level contract.
        return unsafe {
            write_internal_error(
                out_err,
                "blazen_workflow_handler_cost_total_usd: null handler",
            )
        };
    }
    // SAFETY: caller has guaranteed `handler` is a live pointer.
    let inner = Arc::clone(&unsafe { &*handler }.0);
    match runtime().block_on(async move { inner.cost_total_usd().await }) {
        Ok(cost) => {
            if !out_cost.is_null() {
                // SAFETY: out-param contract.
                unsafe {
                    *out_cost = cost;
                }
            }
            0
        }
        // SAFETY: `out_err` upholds the function-level contract.
        Err(e) => unsafe { write_error(out_err, e) },
    }
}

/// Async variant of [`blazen_workflow_handler_cost_total_usd_blocking`].
/// Returns a `*mut BlazenFuture` (or null on a null handler); pop the cost with
/// [`blazen_future_take_f64`].
///
/// # Safety
///
/// `handler` must be null OR a live `BlazenWorkflowHandler`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn blazen_workflow_handler_cost_total_usd(
    handler: *const BlazenWorkflowHandler,
) -> *mut BlazenFuture {
    if handler.is_null() {
        return std::ptr::null_mut();
    }
    // SAFETY: caller has guaranteed `handler` is a live pointer.
    let inner = Arc::clone(&unsafe { &*handler }.0);
    BlazenFuture::spawn::<f64, _>(async move { inner.cost_total_usd().await })
}

/// Frees a [`BlazenWorkflowHandler`] handle previously produced by the cabi
/// surface. No-op on a null pointer. Dropping the handler does NOT abort the
/// workflow — call [`blazen_workflow_handler_abort`] first for a clean
/// teardown.
///
/// # Safety
///
/// `handler` must be null OR a pointer previously produced by
/// [`blazen_workflow_run_with_handler`] /
/// [`blazen_workflow_run_with_handler_blocking`] /
/// [`blazen_future_take_workflow_handler`]. Double-free is undefined behavior.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn blazen_workflow_handler_free(handler: *mut BlazenWorkflowHandler) {
    if handler.is_null() {
        return;
    }
    // SAFETY: caller upholds the `Box::into_raw` provenance contract.
    drop(unsafe { Box::from_raw(handler) });
}

// ---------------------------------------------------------------------------
// Typed future-takers used by the handler's async cost / usage methods.
// ---------------------------------------------------------------------------

/// Pops a `Result<f64, _>` future, writing the value into `*out` on success.
/// Returns `0` on success or `-1` on failure (writes `*err`). Used by
/// [`blazen_workflow_handler_cost_total_usd`].
///
/// # Safety
///
/// `fut` is null OR a live cabi-produced future whose `Ok` type is `f64`. `out`
/// and `err` are each null OR a single-writer destination.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn blazen_future_take_f64(
    fut: *mut BlazenFuture,
    out: *mut f64,
    err: *mut *mut BlazenError,
) -> i32 {
    // SAFETY: caller upholds the future-pointer contract.
    match unsafe { BlazenFuture::take_typed::<f64>(fut) } {
        Ok(v) => {
            if !out.is_null() {
                // SAFETY: out-param contract.
                unsafe {
                    *out = v;
                }
            }
            0
        }
        Err(e) => {
            if !err.is_null() {
                // SAFETY: out-param contract.
                unsafe {
                    *err = BlazenError::from(e).into_ptr();
                }
            }
            -1
        }
    }
}

/// Pops a `Result<TokenUsage, _>` future, writing a caller-owned
/// `*mut BlazenTokenUsage` into `*out` on success (free with
/// [`crate::llm_records::blazen_token_usage_free`]). Returns `0` on success or
/// `-1` on failure (writes `*err`). Used by
/// [`blazen_workflow_handler_usage_total`].
///
/// # Safety
///
/// `fut` is null OR a live cabi-produced future whose `Ok` type is
/// `blazen_uniffi::llm::TokenUsage`. `out` and `err` are each null OR a
/// single-writer destination.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn blazen_future_take_token_usage(
    fut: *mut BlazenFuture,
    out: *mut *mut BlazenTokenUsage,
    err: *mut *mut BlazenError,
) -> i32 {
    // SAFETY: caller upholds the future-pointer contract.
    match unsafe { BlazenFuture::take_typed::<InnerTokenUsage>(fut) } {
        Ok(usage) => {
            if !out.is_null() {
                // SAFETY: out-param contract.
                unsafe {
                    *out = BlazenTokenUsage::from(usage).into_ptr();
                }
            }
            0
        }
        Err(e) => {
            if !err.is_null() {
                // SAFETY: out-param contract.
                unsafe {
                    *err = BlazenError::from(e).into_ptr();
                }
            }
            -1
        }
    }
}
