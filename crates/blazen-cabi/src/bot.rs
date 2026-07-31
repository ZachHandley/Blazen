//! Always-on conversational [`Bot`] over the C ABI.
//!
//! Wraps `blazen_uniffi::bot::{BotBuilder, Bot}` so FFI hosts (Ruby today,
//! future Dart / Crystal / Lua / PHP) get the same persistent, event-driven
//! agent the Rust / `UniFFI` APIs expose: configure via [`BlazenBotBuilder`],
//! [`build`](blazen_bot_builder_build) it into a running [`BlazenBot`], drive
//! it with [`send`](blazen_bot_send), consume replies via
//! [`responses`](blazen_bot_responses), and tear it down with
//! [`shutdown`](blazen_bot_shutdown).
//!
//! ## Tools
//!
//! Tools are registered exactly as the agent surface does
//! ([`crate::tool_handler::blazen_agent_new`]): a `*mut BlazenTool` array of
//! definitions plus a single [`BlazenToolHandlerVTable`] dispatcher. The
//! [`crate::tool_handler::CToolHandler`] trampoline is reused verbatim — the
//! foreign side fills out one vtable for both Agent and Bot.
//!
//! ## Streaming replies
//!
//! [`blazen_bot_responses`] follows the foreign-sink pattern: the caller
//! supplies a [`BlazenWorkflowEventSinkVTable`] (`on_event` / `on_close` plus
//! `user_data` + `drop_user_data`). The cabi wraps it in a Rust
//! [`crate::bot::CWorkflowEventSink`] that implements
//! `blazen_uniffi::workflow::WorkflowEventSink`, then hands it to the uniffi
//! `Bot::responses` pump. Each [`blazen_uniffi::workflow::Event`] reply is
//! marshalled into a caller-owned `*mut BlazenEvent` and delivered through
//! `on_event`; exactly one `on_close` fires when the stream ends, after which
//! the sink (and its `user_data`) drops.

// `into_ptr` is consumed by sibling modules; the flat extern fns are
// linker-preserved regardless, but the `pub(crate)` helpers fire dead-code
// without this.
#![allow(dead_code)]

use std::ffi::{c_char, c_void};
use std::sync::Arc;

use blazen_uniffi::agent::ToolHandler;
use blazen_uniffi::bot::{Bot as InnerBot, BotBuilder as InnerBotBuilder};
use blazen_uniffi::errors::BlazenError as InnerError;
use blazen_uniffi::workflow::{Event as InnerEvent, WorkflowEventSink};

use crate::error::BlazenError;
use crate::future::BlazenFuture;
use crate::llm_provider::BlazenLlmProvider;
use crate::llm_records::BlazenTool;
use crate::string::cstr_to_opt_string;
use crate::tool_handler::{BlazenToolHandlerVTable, CToolHandler};
use crate::workflow_records::BlazenEvent;

// ---------------------------------------------------------------------------
// Error-out helpers (module-private; mirror tool_handler.rs / cache.rs)
// ---------------------------------------------------------------------------

/// Writes `e` to the out-param if non-null and returns `-1`.
///
/// # Safety
///
/// `out_err` must be null OR a valid destination for a single
/// `*mut BlazenError` write.
unsafe fn write_error(out_err: *mut *mut BlazenError, e: InnerError) -> i32 {
    if !out_err.is_null() {
        // SAFETY: per the function-level contract `out_err` is either null
        // (handled above) or a valid destination for one pointer-sized write.
        unsafe {
            *out_err = BlazenError::from(e).into_ptr();
        }
    }
    -1
}

/// Writes a synthesised `Internal` error to the out-param and returns `-1`.
///
/// # Safety
///
/// Same contract as [`write_error`].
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

// ===========================================================================
// WorkflowEventSink vtable + trampoline (for `responses`)
// ===========================================================================

/// Function-pointer vtable a foreign caller fills out to receive a [`BlazenBot`]'s
/// reply events across the C ABI.
///
/// Both callbacks plus `drop_user_data` are required (no nullable function
/// pointers). The vtable is consumed by [`blazen_bot_responses`], which takes
/// ownership of `user_data` for the lifetime of the streaming subscription.
/// `drop_user_data` runs exactly once when the wrapping
/// [`CWorkflowEventSink`] drops — i.e. after the pump fires `on_close` and the
/// `Arc<dyn WorkflowEventSink>` reference count reaches zero.
///
/// ## Callback contracts
///
/// - `on_event` receives a caller-owned `*mut BlazenEvent`. The callback MUST
///   free it via [`crate::workflow_records::blazen_event_free`] (or consume it
///   into a derivative structure) before returning.
/// - `on_close` fires exactly once when the reply stream ends.
///
/// ## Thread safety
///
/// The pump runs on the shared Tokio runtime; callbacks are invoked from a
/// worker thread that differs from the one that registered the sink. The
/// foreign side guarantees `user_data` and the function pointers are safe to
/// invoke from any thread (Ruby's `ffi` gem reacquires the GVL automatically
/// for declared `FFI::Function`s; native hosts opt into thread-safety in their
/// own runtime model).
#[repr(C)]
pub struct BlazenWorkflowEventSinkVTable {
    /// Opaque foreign-side context handed back to each callback. Owned by this
    /// vtable struct; released via `drop_user_data` when the wrapper drops.
    pub user_data: *mut c_void,

    /// Invoked exactly once when the wrapping `CWorkflowEventSink` drops.
    /// Implementations should reclaim and release `user_data`.
    pub drop_user_data: extern "C" fn(user_data: *mut c_void),

    /// One reply event arrived. `event` is caller-owned; the callback MUST
    /// free it via `blazen_event_free` (or consume it into a derivative
    /// structure).
    pub on_event: extern "C" fn(user_data: *mut c_void, event: *mut BlazenEvent),

    /// The reply stream ended (the bot shut down or the subscription was
    /// dropped). Fires exactly once.
    pub on_close: extern "C" fn(user_data: *mut c_void),
}

// SAFETY: the foreign side guarantees thread-safety of `user_data` and the
// function pointers, as documented above (same contract as the other cabi
// vtables).
unsafe impl Send for BlazenWorkflowEventSinkVTable {}
// SAFETY: see the `Send` impl above.
unsafe impl Sync for BlazenWorkflowEventSinkVTable {}

/// Rust-side trampoline wrapping a foreign [`BlazenWorkflowEventSinkVTable`].
/// Implements [`WorkflowEventSink`] by dispatching through the vtable.
///
/// Owns the vtable's `user_data` — drops it via `drop_user_data` exactly once
/// when this wrapper drops.
pub(crate) struct CWorkflowEventSink {
    vtable: BlazenWorkflowEventSinkVTable,
}

impl CWorkflowEventSink {
    /// Wrap a foreign [`BlazenWorkflowEventSinkVTable`], taking ownership of its
    /// `user_data` for the lifetime of the streaming subscription.
    pub(crate) fn from_vtable(vtable: BlazenWorkflowEventSinkVTable) -> Self {
        Self { vtable }
    }
}

impl Drop for CWorkflowEventSink {
    fn drop(&mut self) {
        // SAFETY: by the vtable contract, `drop_user_data` is the foreign
        // side's release thunk for `user_data` and is safe to call exactly
        // once when the wrapper is destroyed. No other path invokes it after
        // a `CWorkflowEventSink` is constructed.
        (self.vtable.drop_user_data)(self.vtable.user_data);
    }
}

impl WorkflowEventSink for CWorkflowEventSink {
    fn on_event(&self, event: InnerEvent) {
        let event_ptr = BlazenEvent::from(event).into_ptr();
        (self.vtable.on_event)(self.vtable.user_data, event_ptr);
    }

    fn on_close(&self) {
        (self.vtable.on_close)(self.vtable.user_data);
    }
}

// ===========================================================================
// BlazenBotBuilder
// ===========================================================================

/// Opaque wrapper around `Arc<blazen_uniffi::bot::BotBuilder>`.
///
/// Construct with [`blazen_bot_builder_new`] (all knobs supplied up front,
/// mirroring the agent constructor), then [`blazen_bot_builder_build`] /
/// `_blocking` to wire the live workflow and start its event loop.
pub struct BlazenBotBuilder(pub(crate) Arc<InnerBotBuilder>);

impl BlazenBotBuilder {
    pub(crate) fn into_ptr(self) -> *mut BlazenBotBuilder {
        Box::into_raw(Box::new(self))
    }
}

/// Constructs a [`BlazenBotBuilder`] with all configuration supplied up front.
///
/// On success returns `0` and writes a fresh `*mut BlazenBotBuilder` into
/// `*out_builder`. On failure returns `-1` and writes `*out_err`.
///
/// ## Ownership
///
/// - `provider` is BORROWED — its inner `Arc<dyn LlmProvider>` is cloned into
///   the builder. The caller retains and still frees its `BlazenLlmProvider`.
/// - `system_prompt` is BORROWED for the duration of the call (copied before
///   it returns); a null pointer means "no system prompt".
/// - Each `*mut BlazenTool` element of `tools` is CONSUMED — moved into the
///   builder's tool vec; callers must NOT free the individual tool handles
///   afterwards (the array itself stays caller-owned).
/// - `tool_handler` is CONSUMED — ownership of `user_data` transfers to the
///   constructed [`CToolHandler`], released via `drop_user_data` when the
///   builder (and any `Bot` built from it) drops. Early-return error paths
///   still invoke `drop_user_data`.
/// - `idle_timeout_ms` / `cost_budget_usd`: pass a negative value to leave the
///   corresponding guard disabled (`None`). `idle_timeout_ms` is interpreted
///   as `u64` milliseconds when non-negative; `cost_budget_usd` as USD when
///   non-negative.
///
/// # Safety
///
/// `provider` must be null OR a live `BlazenLlmProvider`. `system_prompt` must
/// be null OR a NUL-terminated UTF-8 buffer valid for the call. When
/// `tools_count > 0`, `tools` must point to an array of exactly `tools_count`
/// valid `*mut BlazenTool` entries; ownership of each transfers in.
/// `tool_handler` satisfies the [`BlazenToolHandlerVTable`] contract.
/// `out_builder` / `out_err` are each null OR a writable single-pointer slot.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn blazen_bot_builder_new(
    provider: *const BlazenLlmProvider,
    system_prompt: *const c_char,
    tools: *const *mut BlazenTool,
    tools_count: usize,
    tool_handler: BlazenToolHandlerVTable,
    max_iterations: u32,
    history_tokens: u32,
    idle_timeout_ms: i64,
    cost_budget_usd: f64,
    inject_time: bool,
    summarize: bool,
    out_builder: *mut *mut BlazenBotBuilder,
    out_err: *mut *mut BlazenError,
) -> i32 {
    if provider.is_null() {
        (tool_handler.drop_user_data)(tool_handler.user_data);
        // SAFETY: `out_err` upholds the function-level contract.
        return unsafe { write_internal_error(out_err, "blazen_bot_builder_new: null provider") };
    }
    if tools_count > 0 && tools.is_null() {
        (tool_handler.drop_user_data)(tool_handler.user_data);
        // SAFETY: `out_err` upholds the function-level contract.
        return unsafe {
            write_internal_error(out_err, "blazen_bot_builder_new: null tools array")
        };
    }

    // Reclaim each tool pointer into a Box first so a later validation failure
    // drops them via RAII rather than leaking.
    let mut tool_boxes: Vec<Box<BlazenTool>> = Vec::with_capacity(tools_count);
    for i in 0..tools_count {
        // SAFETY: caller guarantees `tools` indexes `tools_count` valid
        // pointer-sized slots when `tools_count > 0`.
        let ptr = unsafe { *tools.add(i) };
        if ptr.is_null() {
            (tool_handler.drop_user_data)(tool_handler.user_data);
            // SAFETY: `out_err` upholds the function-level contract.
            return unsafe {
                write_internal_error(
                    out_err,
                    "blazen_bot_builder_new: null tool pointer in array",
                )
            };
        }
        // SAFETY: per the function-level contract each element is a live
        // `BlazenTool` produced by the cabi surface; ownership transfers in.
        tool_boxes.push(unsafe { Box::from_raw(ptr) });
    }

    // SAFETY: caller has guaranteed `provider` is a live `BlazenLlmProvider`.
    let provider_arc = Arc::clone(&unsafe { &*provider }.provider);
    // SAFETY: caller upholds the NUL-terminated UTF-8 contract on
    // `system_prompt` (null becomes `None`).
    let system_prompt_opt = unsafe { cstr_to_opt_string(system_prompt) };
    let inner_tools: Vec<_> = tool_boxes.into_iter().map(|b| b.0).collect();

    let handler: Arc<dyn ToolHandler> = Arc::new(CToolHandler::from_vtable(tool_handler));
    // `tool_handler` is now owned by the `CToolHandler` inside `handler` — any
    // subsequent early-return MUST NOT call `drop_user_data` again.

    let idle = if idle_timeout_ms < 0 {
        None
    } else {
        Some(u64::try_from(idle_timeout_ms).unwrap_or(u64::MAX))
    };
    let budget = if cost_budget_usd < 0.0 {
        None
    } else {
        Some(cost_budget_usd)
    };

    let builder = InnerBotBuilder::new(
        provider_arc,
        system_prompt_opt,
        inner_tools,
        handler,
        max_iterations,
        history_tokens,
        idle,
        budget,
        inject_time,
        summarize,
    );

    let raw = BlazenBotBuilder(builder).into_ptr();
    if out_builder.is_null() {
        // No out slot — caller discarded the handle. Free it rather than leak.
        // SAFETY: `raw` was just produced by `Box::into_raw` in `into_ptr`.
        drop(unsafe { Box::from_raw(raw) });
    } else {
        // SAFETY: `out_builder` upholds the function-level contract.
        unsafe {
            *out_builder = raw;
        }
    }
    0
}

/// Synchronously builds the bot from `builder`: wires the live workflow and
/// starts its event loop. Writes a caller-owned `*mut BlazenBot` into
/// `out_bot` on success (return `0`) or a `*mut BlazenError` into `out_err`
/// on failure (return `-1`).
///
/// The `builder` handle is BORROWED — its inner `Arc<BotBuilder>` is cloned
/// for the build, so the handle stays usable afterwards. Free it with
/// [`blazen_bot_builder_free`] when done.
///
/// # Safety
///
/// `builder` must be null OR a live `BlazenBotBuilder`. `out_bot` / `out_err`
/// are each null OR a writable single-pointer slot.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn blazen_bot_builder_build_blocking(
    builder: *const BlazenBotBuilder,
    out_bot: *mut *mut BlazenBot,
    out_err: *mut *mut BlazenError,
) -> i32 {
    if builder.is_null() {
        // SAFETY: `out_err` upholds the function-level contract.
        return unsafe { write_internal_error(out_err, "blazen_bot_builder_build: null builder") };
    }
    // SAFETY: caller has guaranteed `builder` is a live `BlazenBotBuilder`.
    let builder_arc = Arc::clone(&unsafe { &*builder }.0);
    match crate::runtime::runtime().block_on(async move { builder_arc.build().await }) {
        Ok(bot) => {
            if !out_bot.is_null() {
                // SAFETY: `out_bot` upholds the function-level contract.
                unsafe {
                    *out_bot = BlazenBot(bot).into_ptr();
                }
            }
            0
        }
        // SAFETY: `out_err` upholds the function-level contract.
        Err(e) => unsafe { write_error(out_err, e) },
    }
}

/// Async variant of [`blazen_bot_builder_build_blocking`]. Returns a
/// `*mut BlazenFuture` (or null on a null builder). Pop the result with
/// [`blazen_future_take_bot`].
///
/// # Safety
///
/// `builder` must be null OR a live `BlazenBotBuilder`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn blazen_bot_builder_build(
    builder: *const BlazenBotBuilder,
) -> *mut BlazenFuture {
    if builder.is_null() {
        return std::ptr::null_mut();
    }
    // SAFETY: caller has guaranteed `builder` is a live `BlazenBotBuilder`.
    let builder_arc = Arc::clone(&unsafe { &*builder }.0);
    BlazenFuture::spawn::<Arc<InnerBot>, _>(async move { builder_arc.build().await })
}

/// Frees a [`BlazenBotBuilder`]. No-op on a null pointer. Note: freeing the
/// builder does NOT shut down any `Bot` already built from it (the `Bot` holds
/// its own reference to the live event loop).
///
/// # Safety
///
/// `builder` must be null OR a pointer previously produced by
/// [`blazen_bot_builder_new`]. Double-free is undefined behavior.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn blazen_bot_builder_free(builder: *mut BlazenBotBuilder) {
    if builder.is_null() {
        return;
    }
    // SAFETY: per the contract, `builder` came from `Box::into_raw`.
    drop(unsafe { Box::from_raw(builder) });
}

// ===========================================================================
// BlazenBot
// ===========================================================================

/// Opaque wrapper around `Arc<blazen_uniffi::bot::Bot>` — a running, always-on
/// conversational agent. Created via [`blazen_bot_builder_build`]. Drive it
/// with [`blazen_bot_send`], consume replies via [`blazen_bot_responses`], and
/// tear it down with [`blazen_bot_shutdown`].
pub struct BlazenBot(pub(crate) Arc<InnerBot>);

impl BlazenBot {
    pub(crate) fn into_ptr(self) -> *mut BlazenBot {
        Box::into_raw(Box::new(self))
    }
}

impl From<Arc<InnerBot>> for BlazenBot {
    fn from(inner: Arc<InnerBot>) -> Self {
        Self(inner)
    }
}

/// Sends a message into the bot, driving one agentic turn. Non-blocking: the
/// turn runs on the bot's event loop and its reply arrives on the
/// [`blazen_bot_responses`] stream. Returns `0` on success or `-1` on failure
/// (e.g. the loop already exited via shutdown / idle-timeout / cost-budget),
/// writing `out_err`.
///
/// # Safety
///
/// `bot` must be null OR a live `BlazenBot`. `text` must be a valid
/// NUL-terminated UTF-8 buffer. `out_err` is null OR a writable single-pointer
/// slot.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn blazen_bot_send(
    bot: *const BlazenBot,
    text: *const c_char,
    out_err: *mut *mut BlazenError,
) -> i32 {
    if bot.is_null() {
        // SAFETY: `out_err` upholds the function-level contract.
        return unsafe { write_internal_error(out_err, "blazen_bot_send: null bot") };
    }
    // SAFETY: caller upholds the NUL-termination + UTF-8 contract on `text`.
    let Some(text) = (unsafe { crate::string::cstr_to_str(text) }) else {
        // SAFETY: `out_err` upholds the function-level contract.
        return unsafe { write_internal_error(out_err, "blazen_bot_send: text not valid UTF-8") };
    };
    // SAFETY: caller has guaranteed `bot` is a live `BlazenBot`.
    let b = unsafe { &*bot };
    match b.0.send(text.to_owned()) {
        Ok(()) => 0,
        // SAFETY: `out_err` upholds the function-level contract.
        Err(e) => unsafe { write_error(out_err, e) },
    }
}

/// Subscribes `sink` to the bot's reply stream until the bot shuts down.
/// Returns immediately; the pump runs on the shared Tokio runtime. Each reply
/// is marshalled into a caller-owned `*mut BlazenEvent`
/// (`event_type = "blazen::BotResponse"`, `data_json = {"text": ...}`) and
/// delivered via `sink.on_event`; exactly one `sink.on_close` fires when the
/// stream ends, after which the sink (and its `user_data`) drops.
///
/// Subscribe BEFORE sending the first message — each call subscribes from the
/// current point in time, so replies emitted before this call are not
/// replayed.
///
/// Returns `0` on success or `-1` on failure (writing `out_err`). The `sink`
/// `user_data` is CONSUMED regardless of the return value.
///
/// # Safety
///
/// `bot` must be null OR a live `BlazenBot`. `sink` satisfies the
/// [`BlazenWorkflowEventSinkVTable`] contract; its `user_data` is consumed.
/// `out_err` is null OR a writable single-pointer slot.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn blazen_bot_responses(
    bot: *const BlazenBot,
    sink: BlazenWorkflowEventSinkVTable,
    out_err: *mut *mut BlazenError,
) -> i32 {
    if bot.is_null() {
        (sink.drop_user_data)(sink.user_data);
        // SAFETY: `out_err` upholds the function-level contract.
        return unsafe { write_internal_error(out_err, "blazen_bot_responses: null bot") };
    }
    // SAFETY: caller has guaranteed `bot` is a live `BlazenBot`.
    let bot_arc = Arc::clone(&unsafe { &*bot }.0);
    let sink_arc: Arc<dyn WorkflowEventSink> = Arc::new(CWorkflowEventSink::from_vtable(sink));
    match crate::runtime::runtime().block_on(async move { bot_arc.responses(sink_arc).await }) {
        Ok(()) => 0,
        // SAFETY: `out_err` upholds the function-level contract.
        Err(e) => unsafe { write_error(out_err, e) },
    }
}

/// Shuts the bot down: terminates the live event loop. After this,
/// [`blazen_bot_send`] fails. Returns `0` on success or `-1` on failure
/// (e.g. the loop already exited), writing `out_err`.
///
/// # Safety
///
/// `bot` must be null OR a live `BlazenBot`. `out_err` is null OR a writable
/// single-pointer slot.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn blazen_bot_shutdown(
    bot: *const BlazenBot,
    out_err: *mut *mut BlazenError,
) -> i32 {
    if bot.is_null() {
        // SAFETY: `out_err` upholds the function-level contract.
        return unsafe { write_internal_error(out_err, "blazen_bot_shutdown: null bot") };
    }
    // SAFETY: caller has guaranteed `bot` is a live `BlazenBot`.
    let b = unsafe { &*bot };
    match b.0.shutdown() {
        Ok(()) => 0,
        // SAFETY: `out_err` upholds the function-level contract.
        Err(e) => unsafe { write_error(out_err, e) },
    }
}

/// Frees a [`BlazenBot`] handle. No-op on a null pointer. Dropping the last
/// `BlazenBot` reference does NOT implicitly shut down the event loop — call
/// [`blazen_bot_shutdown`] first for a clean teardown.
///
/// # Safety
///
/// `bot` must be null OR a pointer previously produced by the cabi bot
/// surface. Double-free is undefined behavior.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn blazen_bot_free(bot: *mut BlazenBot) {
    if bot.is_null() {
        return;
    }
    // SAFETY: per the contract, `bot` came from `Box::into_raw`.
    drop(unsafe { Box::from_raw(bot) });
}

// ===========================================================================
// Typed future-take wrapper
// ===========================================================================

/// Pops a `Result<Arc<Bot>, _>` future, writing a caller-owned `*mut BlazenBot`
/// into `*out` on success. Returns `0` on success or `-1` on failure (writes
/// `*err`).
///
/// # Safety
///
/// `fut` is null OR a live future produced by [`blazen_bot_builder_build`].
/// `out` and `err` are each null OR a single-writer destination.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn blazen_future_take_bot(
    fut: *mut BlazenFuture,
    out: *mut *mut BlazenBot,
    err: *mut *mut BlazenError,
) -> i32 {
    // SAFETY: caller upholds the future-pointer contract.
    match unsafe { BlazenFuture::take_typed::<Arc<InnerBot>>(fut) } {
        Ok(bot) => {
            if !out.is_null() {
                // SAFETY: out-param contract.
                unsafe {
                    *out = BlazenBot::from(bot).into_ptr();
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
