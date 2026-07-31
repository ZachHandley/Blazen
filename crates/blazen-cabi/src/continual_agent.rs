//! Always-on, event-driven [`ContinualAgent`] over the C ABI.
//!
//! Wraps `blazen_uniffi::continual_agent::{ContinualAgent, BotConfig,
//! TimeConfig, TickConfig, ContextProvider}` so FFI hosts (Ruby today, future
//! Dart / Crystal / Lua / PHP) get the same persistent, event-driven agent the
//! Rust / `UniFFI` APIs expose: a long-lived agent that subscribes to an
//! arbitrary set of event types, reacts to each either with a full LLM + tool
//! agentic turn (the default) or a caller-supplied custom reaction, remembers
//! the conversation across turns, and can self-wake on an interval or cron
//! schedule.
//!
//! ## Shape
//!
//! The uniffi `ContinualAgent` is a single shared `Arc` object (unlike the
//! builder→bot split [`crate::bot`] uses): all configuration is supplied up
//! front to [`blazen_continual_agent_new`], and a separate async
//! [`build`](blazen_continual_agent_build) (or
//! [`resume`](blazen_continual_agent_resume)) wires the live workflow and
//! starts its loop, mutating the same handle in place. Subsequent calls to
//! [`send`](blazen_continual_agent_send) /
//! [`emit_event`](blazen_continual_agent_emit_event) /
//! [`responses`](blazen_continual_agent_responses) /
//! [`snapshot`](blazen_continual_agent_snapshot) /
//! [`shutdown`](blazen_continual_agent_shutdown) drive the built agent.
//!
//! ## Foreign callback surfaces
//!
//! - **Tools** are registered exactly as the Agent / Bot surfaces do: a
//!   `*mut BlazenTool` array of definitions plus a single
//!   [`BlazenToolHandlerVTable`] dispatcher. The
//!   [`crate::tool_handler::CToolHandler`] trampoline is reused verbatim.
//! - **Per-turn context** is supplied via an optional
//!   [`BlazenContextProviderVTable`] — a flat, async, String-JSON in/out hook
//!   bridged into the uniffi [`InnerContextProvider`] by [`CContextProvider`]
//!   using the exact `spawn_blocking` async-over-C technique
//!   [`crate::tool_handler::CToolHandler`] uses.
//! - **Custom reactions** reuse the existing
//!   [`BlazenStepHandlerVTable`] + [`crate::step_handler::CStepHandler`]
//!   trampoline — one per custom-reacted event type, supplied as parallel
//!   arrays of `(event_type, vtable)`.
//!
//! ## Streaming replies
//!
//! [`blazen_continual_agent_responses`] follows the foreign-sink pattern: the
//! caller supplies a [`BlazenWorkflowEventSinkVTable`] (reused from
//! [`crate::bot`]) wrapped in [`crate::bot::CWorkflowEventSink`]. Each reply is
//! marshalled into a caller-owned `*mut BlazenEvent`
//! (`event_type = "blazen::BotResponse"`, `data_json = {"text": ...}`) and
//! delivered through `on_event`; exactly one `on_close` fires when the stream
//! ends.

// The flat extern fns are linker-preserved regardless, but the `pub(crate)`
// helpers (`into_ptr`, `from_vtable`) fire dead-code without this.
#![allow(dead_code)]

use std::collections::HashMap;
use std::ffi::{CString, c_char, c_void};
use std::sync::Arc;

use async_trait::async_trait;
use blazen_uniffi::agent::ToolHandler;
use blazen_uniffi::continual_agent::{
    BotConfig as InnerBotConfig, ContextProvider as InnerContextProvider,
    ContinualAgent as InnerContinualAgent, TickConfig as InnerTickConfig,
    TimeConfig as InnerTimeConfig,
};
use blazen_uniffi::errors::BlazenError as InnerError;
use blazen_uniffi::workflow::{StepHandler, WorkflowEventSink};

use crate::bot::{BlazenWorkflowEventSinkVTable, CWorkflowEventSink};
use crate::error::BlazenError;
use crate::future::BlazenFuture;
use crate::llm_provider::BlazenLlmProvider;
use crate::llm_records::BlazenTool;
use crate::step_handler::{BlazenStepHandlerVTable, CStepHandler};
use crate::string::{alloc_cstring, cstr_to_opt_string, cstr_to_str};
use crate::tool_handler::{BlazenToolHandlerVTable, CToolHandler};

/// Sentinel for the `time_fixed_epoch_ms` parameter meaning "no fixed clock".
///
/// `i64::MIN` is used rather than a negative-value convention because a fixed
/// epoch can legitimately be negative (instants before the Unix epoch).
pub const BLAZEN_CONTINUAL_AGENT_NO_FIXED_EPOCH: i64 = i64::MIN;

// ---------------------------------------------------------------------------
// Error-out helpers (module-private; mirror bot.rs / tool_handler.rs)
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
// ContextProvider vtable + trampoline
// ===========================================================================

/// Function-pointer vtable a foreign caller fills out to implement the per-turn
/// [`InnerContextProvider`] hook across the C ABI.
///
/// `provide` is invoked once at the start of each agentic turn with the
/// triggering event marshalled as a JSON string. The returned string is
/// injected into the turn's system prompt — return an empty string to inject
/// nothing.
///
/// ## `provide` contract
///
/// - `event_json` is a caller-owned NUL-terminated UTF-8 C string that remains
///   valid for the duration of the call. The callback MUST NOT free it.
/// - The callback returns a heap-allocated NUL-terminated UTF-8 string. The
///   string must have been allocated in a way compatible with
///   [`crate::string::blazen_string_free`] (i.e. `CString::into_raw` on the
///   Rust side, or [`crate::string::blazen_string_alloc`] from the foreign
///   side). The cabi reclaims and frees it. Returning null is treated as an
///   empty context string.
///
/// ## `drop_user_data` contract
///
/// Called exactly once when the wrapping [`CContextProvider`] drops — i.e.
/// when the [`InnerContinualAgent`] referencing it (and any `Arc` clones held
/// during a build) drops. The foreign side releases `user_data` here.
///
/// ## Thread safety
///
/// `provide` is invoked from a Tokio blocking-pool thread (the trampoline
/// dispatches through `spawn_blocking`), which differs from the thread that
/// registered the vtable. The foreign side guarantees `user_data` and the
/// function pointers are safe to invoke from any thread (Ruby's `ffi` gem
/// reacquires the GVL automatically; native hosts opt into thread-safety in
/// their own runtime model).
#[repr(C)]
pub struct BlazenContextProviderVTable {
    /// Opaque foreign-side context handed back to `provide` and
    /// `drop_user_data` unchanged. Owned by this vtable struct; released via
    /// `drop_user_data` when the wrapper drops.
    pub user_data: *mut c_void,

    /// Invoked exactly once when the wrapping `CContextProvider` drops. The
    /// foreign side releases `user_data` here.
    pub drop_user_data: extern "C" fn(user_data: *mut c_void),

    /// Produce the per-turn context string for the JSON-encoded `event_json`.
    /// See the struct-level docs for the ownership contract on the inputs and
    /// the returned string.
    ///
    /// A null function pointer (`None`) signals an OMITTED context provider:
    /// the agent runs without a per-turn context hook, and the vtable's
    /// `user_data` / `drop_user_data` are left untouched (the foreign side is
    /// expected to pass a null `user_data` and a no-op `drop_user_data` in that
    /// case). cbindgen renders this as a plain (nullable) C function pointer.
    pub provide:
        Option<extern "C" fn(user_data: *mut c_void, event_json: *const c_char) -> *mut c_char>,
}

// SAFETY: the foreign side guarantees thread-safety of `user_data` and the
// function pointers, as documented above (same contract as the other cabi
// vtables).
unsafe impl Send for BlazenContextProviderVTable {}
// SAFETY: see the `Send` impl above.
unsafe impl Sync for BlazenContextProviderVTable {}

/// Rust-side trampoline wrapping a foreign [`BlazenContextProviderVTable`].
/// Implements the uniffi [`InnerContextProvider`] trait by dispatching through
/// the vtable's `provide` function pointer.
///
/// Owns the vtable's `user_data` — drops it via `drop_user_data` exactly once
/// when this wrapper drops. Mirrors [`crate::tool_handler::CToolHandler`].
pub(crate) struct CContextProvider {
    vtable: BlazenContextProviderVTable,
}

impl CContextProvider {
    /// Wrap a caller-supplied vtable, taking ownership of its `user_data` for
    /// the lifetime of the provider.
    pub(crate) fn from_vtable(vtable: BlazenContextProviderVTable) -> Self {
        Self { vtable }
    }
}

impl Drop for CContextProvider {
    fn drop(&mut self) {
        // SAFETY: by the vtable contract, `drop_user_data` is the foreign
        // side's release thunk for `user_data` and is safe to call exactly
        // once when the wrapper is destroyed. No other path invokes it after
        // a `CContextProvider` is constructed.
        (self.vtable.drop_user_data)(self.vtable.user_data);
    }
}

#[async_trait]
impl InnerContextProvider for CContextProvider {
    async fn provide(&self, event_json: String) -> String {
        // Capture the pointer + fn-pointer as primitives so the spawn_blocking
        // closure doesn't need to borrow `self` (which is `&CContextProvider`,
        // not `'static`).
        let user_data_addr = self.vtable.user_data as usize;
        // A `CContextProvider` is only ever constructed for a present provider
        // (the omit path never wraps a vtable), so `provide` is always `Some`.
        let Some(provide_fn) = self.vtable.provide else {
            return String::new();
        };

        let join = tokio::task::spawn_blocking(move || -> String {
            // `CString::new` fails on interior NUL bytes — an empty context is
            // the safe degradation (the event JSON is producer-controlled and
            // shouldn't contain NULs, but never panic the runtime over it).
            let Ok(event_c) = CString::new(event_json) else {
                return String::new();
            };
            let user_data = user_data_addr as *mut c_void;

            let ret = provide_fn(user_data, event_c.as_ptr());
            if ret.is_null() {
                // Null return is documented as "inject nothing".
                return String::new();
            }
            // Reclaim the foreign-side result string. By the vtable contract
            // this is a `CString::into_raw`-compatible allocation; taking it
            // back here matches how the cabi would otherwise free it via
            // `blazen_string_free`.
            //
            // SAFETY: per the `provide` contract, `ret` is a heap
            // NUL-terminated UTF-8 buffer allocated such that
            // `CString::from_raw` is sound. The foreign side has transferred
            // ownership to us.
            let owned = unsafe { CString::from_raw(ret) };
            owned.to_string_lossy().into_owned()
        })
        .await;

        // A panic in the blocking task degrades to an empty context rather
        // than poisoning the agent turn — `provide` is infallible on the
        // uniffi side (returns `String`, not `Result`).
        join.unwrap_or_default()
    }
}

// ===========================================================================
// BlazenContinualAgent
// ===========================================================================

/// Opaque wrapper around `Arc<blazen_uniffi::continual_agent::ContinualAgent>`.
///
/// Construct with [`blazen_continual_agent_new`] (all knobs supplied up front),
/// then [`blazen_continual_agent_build`] / `_blocking` (or
/// [`blazen_continual_agent_resume`] / `_blocking`) to wire the live workflow
/// and start its event loop. Drive it with
/// [`blazen_continual_agent_send`] / [`blazen_continual_agent_emit_event`],
/// consume replies via [`blazen_continual_agent_responses`], snapshot it with
/// [`blazen_continual_agent_snapshot`], and tear it down with
/// [`blazen_continual_agent_shutdown`].
pub struct BlazenContinualAgent(pub(crate) Arc<InnerContinualAgent>);

impl BlazenContinualAgent {
    pub(crate) fn into_ptr(self) -> *mut BlazenContinualAgent {
        Box::into_raw(Box::new(self))
    }
}

impl From<Arc<InnerContinualAgent>> for BlazenContinualAgent {
    fn from(inner: Arc<InnerContinualAgent>) -> Self {
        Self(inner)
    }
}

/// Constructs a [`BlazenContinualAgent`] with all configuration supplied up
/// front. The agent is **not** running yet — call
/// [`blazen_continual_agent_build`] / `_blocking` (or `..._resume`) to wire
/// the live workflow and start its loop.
///
/// On success returns `0` and writes a fresh `*mut BlazenContinualAgent` into
/// `*out_agent`. On failure returns `-1` and writes `*out_err`.
///
/// ## `BotConfig` parameters
///
/// - `system_prompt` (`*const c_char`, null = none): base system prompt.
/// - `max_iterations` (`u32`): cap on agentic tool-call rounds per turn.
/// - `history_tokens` (`u64`): conversation-memory token budget.
/// - `idle_timeout_ms` (`i64`, negative = none): shut the loop down after this
///   much idle wall-time (milliseconds when non-negative).
/// - `cost_budget_usd` (`f64`, negative = none): abort once accumulated LLM
///   cost exceeds this USD ceiling (when non-negative).
/// - `summarize` (`bool`): compact older history before each turn.
/// - `time_enabled` (`bool`): prepend a current-time note and register the
///   time tool each turn.
/// - `time_timezone` (`*const c_char`, null = `"UTC"`): IANA timezone the time
///   is rendered in.
/// - `time_fixed_epoch_ms` (`i64`): freeze the clock at this epoch-ms;
///   [`BLAZEN_CONTINUAL_AGENT_NO_FIXED_EPOCH`] (`i64::MIN`) means "live clock".
/// - `tick_interval_ms` (`i64`, negative = none): self-wake on this fixed
///   wall-clock interval (milliseconds when non-negative).
/// - `tick_cron` (`*const c_char`, null = none): self-wake on this cron
///   expression.
/// - `tick_use_time_timezone` (`bool`): evaluate the cron schedule in
///   `time_timezone` (otherwise UTC).
/// - `subscriptions` (`*const *const c_char` + `subscriptions_count`): event
///   type identifiers this agent subscribes to.
/// - `stream_agent_events` (`bool`): surface intermediate agent-step events on
///   the response stream during each turn.
///
/// ## Live-config parameters
///
/// - `provider`: the LLM provider to drive (BORROWED — its inner `Arc` is
///   cloned).
/// - `tools` / `tools_count`: tool definitions. Each `*mut BlazenTool` is
///   CONSUMED.
/// - `tool_handler`: the foreign tool executor (CONSUMED; its `user_data` is
///   released via `drop_user_data` when the agent drops).
/// - `context_provider`: optional per-turn context hook. Pass a null
///   `context_provider.provide` (and a null `drop_user_data`) to omit it; any
///   non-null vtable is CONSUMED.
/// - `reaction_event_types` / `reaction_handlers` / `reactions_count`:
///   parallel arrays mapping each custom-reacted event type to a
///   [`BlazenStepHandlerVTable`]. Each handler vtable is CONSUMED.
///
/// ## Ownership on early-return error paths
///
/// Every CONSUMED foreign vtable (`tool_handler`, the optional
/// `context_provider`, each reaction handler) has its `drop_user_data` invoked
/// before this function returns, on ALL paths — success and failure alike — so
/// the foreign side never leaks even when validation fails.
///
/// # Safety
///
/// `provider` must be null OR a live `BlazenLlmProvider`. All `*const c_char`
/// arguments must be null OR NUL-terminated UTF-8 buffers valid for the call.
/// When `tools_count > 0`, `tools` must point to an array of exactly
/// `tools_count` valid `*mut BlazenTool` entries; ownership of each transfers
/// in. When `subscriptions_count > 0`, `subscriptions` must point to an array
/// of that many valid NUL-terminated UTF-8 buffers. When `reactions_count > 0`,
/// both `reaction_event_types` (NUL-terminated UTF-8 buffers) and
/// `reaction_handlers` (`BlazenStepHandlerVTable` values, read by value /
/// consumed) must point to arrays of that many entries. The
/// `tool_handler` / `context_provider` / reaction vtables satisfy their
/// respective contracts. `out_agent` / `out_err` are each null OR a writable
/// single-pointer slot.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn blazen_continual_agent_new(
    // --- live config ---
    provider: *const BlazenLlmProvider,
    tools: *const *mut BlazenTool,
    tools_count: usize,
    tool_handler: BlazenToolHandlerVTable,
    context_provider: BlazenContextProviderVTable,
    reaction_event_types: *const *const c_char,
    reaction_handlers: *const BlazenStepHandlerVTable,
    reactions_count: usize,
    // --- BotConfig ---
    system_prompt: *const c_char,
    max_iterations: u32,
    history_tokens: u64,
    idle_timeout_ms: i64,
    cost_budget_usd: f64,
    summarize: bool,
    time_enabled: bool,
    time_timezone: *const c_char,
    time_fixed_epoch_ms: i64,
    tick_interval_ms: i64,
    tick_cron: *const c_char,
    tick_use_time_timezone: bool,
    subscriptions: *const *const c_char,
    subscriptions_count: usize,
    stream_agent_events: bool,
    // --- out ---
    out_agent: *mut *mut BlazenContinualAgent,
    out_err: *mut *mut BlazenError,
) -> i32 {
    // Wrap the consumed callback surfaces into their RAII trampolines FIRST, so
    // that every early-return below drains their `user_data` via `Drop` for
    // free (no manual `drop_user_data` plumbing on each error path).
    let handler: Arc<dyn ToolHandler> = Arc::new(CToolHandler::from_vtable(tool_handler));
    // The optional context provider is signalled by a null `provide` thunk; an
    // omitted provider is NOT consumed (its `user_data`/`drop_user_data` are
    // left untouched per the vtable contract).
    let ctx_provider: Option<Arc<dyn InnerContextProvider>> = context_provider
        .provide
        .is_some()
        .then(|| Arc::new(CContextProvider::from_vtable(context_provider)) as Arc<_>);

    // Reclaim the reaction vtables into RAII wrappers up front (each is now
    // drained on any early return via the map's `Drop`).
    // SAFETY: caller upholds the reaction parallel-array shape contract.
    let Some(reactions) =
        (unsafe { reclaim_reactions(reaction_event_types, reaction_handlers, reactions_count) })
    else {
        // SAFETY: `out_err` upholds the function-level contract.
        return unsafe {
            write_internal_error(
                out_err,
                "blazen_continual_agent_new: null reaction array or non-UTF-8 event type",
            )
        };
    };

    if provider.is_null() {
        // SAFETY: `out_err` upholds the function-level contract.
        return unsafe {
            write_internal_error(out_err, "blazen_continual_agent_new: null provider")
        };
    }

    // SAFETY: caller upholds the tools-array shape contract; each live element
    // is consumed (the helper drops already-reclaimed tools via RAII on a bad
    // pointer).
    let Some(inner_tools) = (unsafe { reclaim_tools(tools, tools_count) }) else {
        // SAFETY: `out_err` upholds the function-level contract.
        return unsafe {
            write_internal_error(
                out_err,
                "blazen_continual_agent_new: null tools array or null tool pointer",
            )
        };
    };

    // SAFETY: caller upholds the subscriptions-array shape contract.
    let Some(subscriptions_vec) =
        (unsafe { cstr_array_to_vec_string(subscriptions, subscriptions_count) })
    else {
        // SAFETY: `out_err` upholds the function-level contract.
        return unsafe {
            write_internal_error(
                out_err,
                "blazen_continual_agent_new: null or non-UTF-8 subscription entry",
            )
        };
    };

    // --- Marshal the remaining scalar inputs + assemble the BotConfig -------
    // SAFETY: caller has guaranteed `provider` is a live `BlazenLlmProvider`.
    let provider_arc = Arc::clone(&unsafe { &*provider }.provider);
    // SAFETY: caller upholds the NUL-terminated UTF-8 contracts (null → None /
    // "UTC" default as documented).
    let (system_prompt_opt, timezone, cron) = unsafe {
        (
            cstr_to_opt_string(system_prompt),
            cstr_to_opt_string(time_timezone).unwrap_or_else(|| "UTC".to_owned()),
            cstr_to_opt_string(tick_cron),
        )
    };

    let config = build_bot_config(BotConfigParts {
        system_prompt: system_prompt_opt,
        max_iterations,
        history_tokens,
        idle_timeout_ms,
        cost_budget_usd,
        summarize,
        time: build_time_config(time_enabled, timezone, time_fixed_epoch_ms),
        tick: build_tick_config(tick_interval_ms, cron, tick_use_time_timezone),
        subscriptions: subscriptions_vec,
        stream_agent_events,
    });

    // --- Construct the (unbuilt) uniffi agent -------------------------------
    let inner = InnerContinualAgent::new(
        config,
        provider_arc,
        inner_tools,
        handler,
        ctx_provider,
        reactions,
    );

    let raw = BlazenContinualAgent::from(inner).into_ptr();
    if out_agent.is_null() {
        // No out slot — caller discarded the handle. Free it rather than leak.
        // SAFETY: `raw` was just produced by `Box::into_raw` in `into_ptr`.
        drop(unsafe { Box::from_raw(raw) });
    } else {
        // SAFETY: `out_agent` upholds the function-level contract.
        unsafe {
            *out_agent = raw;
        }
    }
    0
}

/// Reclaims a `*mut BlazenTool` array into a `Vec<Tool>`, consuming each
/// element. Returns `None` if the array pointer is null with a non-zero count,
/// or any element is null — already-reclaimed tools drop via the `Vec`'s RAII.
///
/// # Safety
///
/// When `count > 0`, `tools` must point to an array of `count` valid
/// `*mut BlazenTool` entries; ownership of each transfers in.
unsafe fn reclaim_tools(
    tools: *const *mut BlazenTool,
    count: usize,
) -> Option<Vec<blazen_uniffi::llm::Tool>> {
    if count == 0 {
        return Some(Vec::new());
    }
    if tools.is_null() {
        return None;
    }
    let mut boxes: Vec<Box<BlazenTool>> = Vec::with_capacity(count);
    for i in 0..count {
        // SAFETY: caller guarantees `tools` indexes `count` valid slots.
        let ptr = unsafe { *tools.add(i) };
        if ptr.is_null() {
            return None; // `boxes` drops here, freeing the reclaimed tools.
        }
        // SAFETY: each element is a live `BlazenTool`; ownership transfers in.
        boxes.push(unsafe { Box::from_raw(ptr) });
    }
    Some(boxes.into_iter().map(|b| b.0).collect())
}

/// Reclaims the parallel `(event_type, vtable)` reaction arrays into a
/// `HashMap<String, Arc<dyn StepHandler>>`, wrapping each vtable in a
/// `CStepHandler` (RAII). Returns `None` if the arrays are mis-shaped or any
/// event type is null / non-UTF-8 — already-wrapped handlers drop via the map's
/// RAII, and the not-yet-read tail is drained via [`drop_reaction_handlers`].
///
/// # Safety
///
/// When `count > 0`, both `types` (NUL-terminated UTF-8 buffers) and `handlers`
/// (`BlazenStepHandlerVTable` values, read by value / consumed exactly once)
/// must point to arrays of `count` valid entries.
unsafe fn reclaim_reactions(
    types: *const *const c_char,
    handlers: *const BlazenStepHandlerVTable,
    count: usize,
) -> Option<HashMap<String, Arc<dyn StepHandler>>> {
    if count == 0 {
        return Some(HashMap::new());
    }
    if types.is_null() || handlers.is_null() {
        // SAFETY: drain whichever handler array is non-null.
        unsafe { drop_reaction_handlers(handlers, count) };
        return None;
    }
    let mut map: HashMap<String, Arc<dyn StepHandler>> = HashMap::with_capacity(count);
    for i in 0..count {
        // SAFETY: shape validated; index in range. Reading the vtable by value
        // consumes it once.
        let vtable = unsafe { std::ptr::read(handlers.add(i)) };
        let wrapper: Arc<dyn StepHandler> = Arc::new(CStepHandler::from_vtable(vtable));
        // SAFETY: shape validated; index in range.
        let type_ptr = unsafe { *types.add(i) };
        // SAFETY: caller-supplied NUL-terminated UTF-8 buffer (or null).
        let Some(type_id) = (unsafe { cstr_to_opt_string(type_ptr) }) else {
            // `wrapper` drops here (slot `i`); `map` drops on return (slots
            // `< i`); drain the unread tail (slots `> i`) manually.
            drop(wrapper);
            // SAFETY: drain reaction slots `> i` that were never read.
            unsafe { drop_reaction_handlers(handlers.add(i + 1), count - i - 1) };
            return None;
        };
        map.insert(type_id, wrapper);
    }
    Some(map)
}

/// Already-marshalled `BotConfig` scalar inputs handed to [`build_bot_config`].
///
/// The bool-bearing time/tick policy is pre-assembled into its uniffi
/// sub-records by the caller (keeping this struct's bool count low and the
/// constructor under the line cap); the remaining sentinel→`Option`
/// normalisation (negative = `None`) happens inside [`build_bot_config`].
struct BotConfigParts {
    system_prompt: Option<String>,
    max_iterations: u32,
    history_tokens: u64,
    idle_timeout_ms: i64,
    cost_budget_usd: f64,
    summarize: bool,
    time: InnerTimeConfig,
    tick: InnerTickConfig,
    subscriptions: Vec<String>,
    stream_agent_events: bool,
}

/// Normalises the negative-sentinel `None` conventions for `idle_timeout_ms`
/// and `cost_budget_usd` and assembles the uniffi [`InnerBotConfig`] record
/// from the pre-built time/tick sub-records.
fn build_bot_config(p: BotConfigParts) -> InnerBotConfig {
    let idle = if p.idle_timeout_ms < 0 {
        None
    } else {
        Some(u64::try_from(p.idle_timeout_ms).unwrap_or(u64::MAX))
    };
    let budget = if p.cost_budget_usd < 0.0 {
        None
    } else {
        Some(p.cost_budget_usd)
    };

    InnerBotConfig {
        system_prompt: p.system_prompt,
        max_iterations: p.max_iterations,
        history_tokens: p.history_tokens,
        idle_timeout_ms: idle,
        cost_budget_usd: budget,
        summarize: p.summarize,
        time: p.time,
        tick: p.tick,
        subscriptions: p.subscriptions,
        stream_agent_events: p.stream_agent_events,
    }
}

/// Assembles the uniffi [`InnerTimeConfig`] from the flat C time params,
/// normalising the [`BLAZEN_CONTINUAL_AGENT_NO_FIXED_EPOCH`] sentinel.
fn build_time_config(enabled: bool, timezone: String, fixed_epoch_ms: i64) -> InnerTimeConfig {
    InnerTimeConfig {
        enabled,
        timezone,
        fixed_epoch_ms: (fixed_epoch_ms != BLAZEN_CONTINUAL_AGENT_NO_FIXED_EPOCH)
            .then_some(fixed_epoch_ms),
    }
}

/// Assembles the uniffi [`InnerTickConfig`] from the flat C tick params,
/// normalising the negative-`interval_ms`-is-`None` sentinel.
fn build_tick_config(
    interval_ms: i64,
    cron: Option<String>,
    use_time_timezone: bool,
) -> InnerTickConfig {
    let interval = if interval_ms < 0 {
        None
    } else {
        Some(u64::try_from(interval_ms).unwrap_or(u64::MAX))
    };
    InnerTickConfig {
        interval_ms: interval,
        cron,
        use_time_timezone,
    }
}

/// Drains every reaction-handler vtable's `user_data` on an early-return error
/// path (before they were reclaimed into `CStepHandler` wrappers). No-op when
/// `handlers` is null or `count` is 0.
///
/// # Safety
///
/// `handlers` must be null OR point to an array of `count` valid
/// `BlazenStepHandlerVTable` values, each of which is read by value (consumed)
/// exactly once.
unsafe fn drop_reaction_handlers(handlers: *const BlazenStepHandlerVTable, count: usize) {
    if handlers.is_null() {
        return;
    }
    for i in 0..count {
        // SAFETY: caller has guaranteed `handlers` indexes `count` valid
        // vtable slots; reading each by value consumes it exactly once.
        let vt = unsafe { std::ptr::read(handlers.add(i)) };
        (vt.drop_user_data)(vt.user_data);
    }
}

/// Converts a C array of NUL-terminated UTF-8 pointers into a `Vec<String>`.
/// Returns `None` if any element pointer is null or non-UTF-8. A null `ptrs`
/// with `count == 0` yields an empty `Vec`. Mirrors the helper in
/// [`crate::step_handler`].
///
/// # Safety
///
/// `ptrs` must be null OR point to an array of `count` `*const c_char` values,
/// each null OR a valid NUL-terminated UTF-8 buffer live for the call.
unsafe fn cstr_array_to_vec_string(
    ptrs: *const *const c_char,
    count: usize,
) -> Option<Vec<String>> {
    if count == 0 {
        return Some(Vec::new());
    }
    if ptrs.is_null() {
        return None;
    }
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        // SAFETY: caller guarantees `ptrs` indexes `count` valid slots.
        let item = unsafe { *ptrs.add(i) };
        // SAFETY: caller-supplied item pointer (NUL-terminated or null).
        let s = unsafe { cstr_to_str(item) }?;
        out.push(s.to_owned());
    }
    Some(out)
}

// ===========================================================================
// build / resume (async)
// ===========================================================================

/// Synchronously builds the agent: wires the live workflow and starts its
/// event loop, mutating `agent` in place. Returns `0` on success or `-1` on
/// failure (writing `out_err`).
///
/// The `agent` handle is BORROWED — it stays usable afterwards and must still
/// be freed with [`blazen_continual_agent_free`].
///
/// # Safety
///
/// `agent` must be null OR a live `BlazenContinualAgent`. `out_err` is null OR
/// a writable single-pointer slot.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn blazen_continual_agent_build_blocking(
    agent: *const BlazenContinualAgent,
    out_err: *mut *mut BlazenError,
) -> i32 {
    if agent.is_null() {
        // SAFETY: `out_err` upholds the function-level contract.
        return unsafe {
            write_internal_error(out_err, "blazen_continual_agent_build: null agent")
        };
    }
    // SAFETY: caller has guaranteed `agent` is a live `BlazenContinualAgent`.
    let agent_arc = Arc::clone(&unsafe { &*agent }.0);
    match crate::runtime::runtime().block_on(async move { agent_arc.build().await }) {
        Ok(()) => 0,
        // SAFETY: `out_err` upholds the function-level contract.
        Err(e) => unsafe { write_error(out_err, e) },
    }
}

/// Async variant of [`blazen_continual_agent_build_blocking`]. Returns a
/// `*mut BlazenFuture` (or null on a null agent). Pop the result with
/// [`crate::future::blazen_future_take_unit`].
///
/// # Safety
///
/// `agent` must be null OR a live `BlazenContinualAgent`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn blazen_continual_agent_build(
    agent: *const BlazenContinualAgent,
) -> *mut BlazenFuture {
    if agent.is_null() {
        return std::ptr::null_mut();
    }
    // SAFETY: caller has guaranteed `agent` is a live `BlazenContinualAgent`.
    let agent_arc = Arc::clone(&unsafe { &*agent }.0);
    BlazenFuture::spawn::<(), _>(async move { agent_arc.build().await })
}

/// Synchronously resumes the agent from a previously captured snapshot,
/// rebuilding the same steps and live configuration against the restored state,
/// and starts its loop. `snapshot_json` is the JSON string produced by
/// [`blazen_continual_agent_snapshot`]. Returns `0` on success or `-1` on
/// failure (writing `out_err`).
///
/// The configuration captured by [`blazen_continual_agent_new`] must match the
/// configuration the snapshot was taken under (same subscriptions, tools,
/// reactions). The `agent` handle is BORROWED.
///
/// # Safety
///
/// `agent` must be null OR a live `BlazenContinualAgent`. `snapshot_json` must
/// be a valid NUL-terminated UTF-8 buffer. `out_err` is null OR a writable
/// single-pointer slot.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn blazen_continual_agent_resume_blocking(
    agent: *const BlazenContinualAgent,
    snapshot_json: *const c_char,
    out_err: *mut *mut BlazenError,
) -> i32 {
    if agent.is_null() {
        // SAFETY: `out_err` upholds the function-level contract.
        return unsafe {
            write_internal_error(out_err, "blazen_continual_agent_resume: null agent")
        };
    }
    // SAFETY: caller upholds the NUL-termination + UTF-8 contract.
    let Some(snapshot) = (unsafe { cstr_to_str(snapshot_json) }) else {
        // SAFETY: `out_err` upholds the function-level contract.
        return unsafe {
            write_internal_error(
                out_err,
                "blazen_continual_agent_resume: snapshot_json not valid UTF-8",
            )
        };
    };
    let snapshot = snapshot.to_owned();
    // SAFETY: caller has guaranteed `agent` is a live `BlazenContinualAgent`.
    let agent_arc = Arc::clone(&unsafe { &*agent }.0);
    match crate::runtime::runtime().block_on(async move { agent_arc.resume(snapshot).await }) {
        Ok(()) => 0,
        // SAFETY: `out_err` upholds the function-level contract.
        Err(e) => unsafe { write_error(out_err, e) },
    }
}

/// Async variant of [`blazen_continual_agent_resume_blocking`]. Returns a
/// `*mut BlazenFuture` (or null on a null agent / non-UTF-8 snapshot). Pop the
/// result with [`crate::future::blazen_future_take_unit`].
///
/// # Safety
///
/// `agent` must be null OR a live `BlazenContinualAgent`. `snapshot_json` must
/// be null OR a valid NUL-terminated UTF-8 buffer valid for this call (it is
/// copied before the future is spawned).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn blazen_continual_agent_resume(
    agent: *const BlazenContinualAgent,
    snapshot_json: *const c_char,
) -> *mut BlazenFuture {
    if agent.is_null() {
        return std::ptr::null_mut();
    }
    // SAFETY: caller upholds the NUL-termination + UTF-8 contract.
    let Some(snapshot) = (unsafe { cstr_to_str(snapshot_json) }) else {
        return std::ptr::null_mut();
    };
    let snapshot = snapshot.to_owned();
    // SAFETY: caller has guaranteed `agent` is a live `BlazenContinualAgent`.
    let agent_arc = Arc::clone(&unsafe { &*agent }.0);
    BlazenFuture::spawn::<(), _>(async move { agent_arc.resume(snapshot).await })
}

// ===========================================================================
// send / emit_event / shutdown (sync)
// ===========================================================================

/// Sends a plain-text message into the agent, driving one agentic turn.
/// Non-blocking: the turn runs on the agent's event loop and its reply arrives
/// on the [`blazen_continual_agent_responses`] stream. Returns `0` on success
/// or `-1` on failure (e.g. not built yet, or the loop already exited via
/// shutdown / idle-timeout / cost-budget), writing `out_err`.
///
/// # Safety
///
/// `agent` must be null OR a live `BlazenContinualAgent`. `text` must be a
/// valid NUL-terminated UTF-8 buffer. `out_err` is null OR a writable
/// single-pointer slot.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn blazen_continual_agent_send(
    agent: *const BlazenContinualAgent,
    text: *const c_char,
    out_err: *mut *mut BlazenError,
) -> i32 {
    if agent.is_null() {
        // SAFETY: `out_err` upholds the function-level contract.
        return unsafe { write_internal_error(out_err, "blazen_continual_agent_send: null agent") };
    }
    // SAFETY: caller upholds the NUL-termination + UTF-8 contract on `text`.
    let Some(text) = (unsafe { cstr_to_str(text) }) else {
        // SAFETY: `out_err` upholds the function-level contract.
        return unsafe {
            write_internal_error(out_err, "blazen_continual_agent_send: text not valid UTF-8")
        };
    };
    // SAFETY: caller has guaranteed `agent` is a live `BlazenContinualAgent`.
    let a = unsafe { &*agent };
    match a.0.send(text.to_owned()) {
        Ok(()) => 0,
        // SAFETY: `out_err` upholds the function-level contract.
        Err(e) => unsafe { write_error(out_err, e) },
    }
}

/// Emits an arbitrary event into the agent's loop. `event_type` names the event
/// class (must appear in the configured subscriptions to be reacted to) and
/// `payload_json` is its JSON-encoded payload. Returns `0` on success or `-1`
/// on failure (not built yet, invalid JSON, or the loop already exited),
/// writing `out_err`.
///
/// # Safety
///
/// `agent` must be null OR a live `BlazenContinualAgent`. `event_type` and
/// `payload_json` must each be valid NUL-terminated UTF-8 buffers. `out_err`
/// is null OR a writable single-pointer slot.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn blazen_continual_agent_emit_event(
    agent: *const BlazenContinualAgent,
    event_type: *const c_char,
    payload_json: *const c_char,
    out_err: *mut *mut BlazenError,
) -> i32 {
    if agent.is_null() {
        // SAFETY: `out_err` upholds the function-level contract.
        return unsafe {
            write_internal_error(out_err, "blazen_continual_agent_emit_event: null agent")
        };
    }
    // SAFETY: caller upholds the NUL-termination + UTF-8 contract.
    let Some(event_type) = (unsafe { cstr_to_str(event_type) }) else {
        // SAFETY: `out_err` upholds the function-level contract.
        return unsafe {
            write_internal_error(
                out_err,
                "blazen_continual_agent_emit_event: event_type not valid UTF-8",
            )
        };
    };
    // SAFETY: caller upholds the NUL-termination + UTF-8 contract.
    let Some(payload_json) = (unsafe { cstr_to_str(payload_json) }) else {
        // SAFETY: `out_err` upholds the function-level contract.
        return unsafe {
            write_internal_error(
                out_err,
                "blazen_continual_agent_emit_event: payload_json not valid UTF-8",
            )
        };
    };
    // SAFETY: caller has guaranteed `agent` is a live `BlazenContinualAgent`.
    let a = unsafe { &*agent };
    match a
        .0
        .emit_event(event_type.to_owned(), payload_json.to_owned())
    {
        Ok(()) => 0,
        // SAFETY: `out_err` upholds the function-level contract.
        Err(e) => unsafe { write_error(out_err, e) },
    }
}

/// Shuts the agent down: terminates the live event loop. After this,
/// [`blazen_continual_agent_send`] / [`blazen_continual_agent_emit_event`]
/// fail. Returns `0` on success or `-1` on failure (e.g. not built yet, or the
/// loop already exited), writing `out_err`.
///
/// # Safety
///
/// `agent` must be null OR a live `BlazenContinualAgent`. `out_err` is null OR
/// a writable single-pointer slot.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn blazen_continual_agent_shutdown(
    agent: *const BlazenContinualAgent,
    out_err: *mut *mut BlazenError,
) -> i32 {
    if agent.is_null() {
        // SAFETY: `out_err` upholds the function-level contract.
        return unsafe {
            write_internal_error(out_err, "blazen_continual_agent_shutdown: null agent")
        };
    }
    // SAFETY: caller has guaranteed `agent` is a live `BlazenContinualAgent`.
    let a = unsafe { &*agent };
    match a.0.shutdown() {
        Ok(()) => 0,
        // SAFETY: `out_err` upholds the function-level contract.
        Err(e) => unsafe { write_error(out_err, e) },
    }
}

// ===========================================================================
// responses (streaming sink)
// ===========================================================================

/// Subscribes `sink` to the agent's reply stream until the agent shuts down.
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
/// `agent` must be null OR a live `BlazenContinualAgent`. `sink` satisfies the
/// [`BlazenWorkflowEventSinkVTable`] contract; its `user_data` is consumed.
/// `out_err` is null OR a writable single-pointer slot.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn blazen_continual_agent_responses(
    agent: *const BlazenContinualAgent,
    sink: BlazenWorkflowEventSinkVTable,
    out_err: *mut *mut BlazenError,
) -> i32 {
    if agent.is_null() {
        (sink.drop_user_data)(sink.user_data);
        // SAFETY: `out_err` upholds the function-level contract.
        return unsafe {
            write_internal_error(out_err, "blazen_continual_agent_responses: null agent")
        };
    }
    // SAFETY: caller has guaranteed `agent` is a live `BlazenContinualAgent`.
    let agent_arc = Arc::clone(&unsafe { &*agent }.0);
    let sink_arc: Arc<dyn WorkflowEventSink> = Arc::new(CWorkflowEventSink::from_vtable(sink));
    match crate::runtime::runtime().block_on(async move { agent_arc.responses(sink_arc).await }) {
        Ok(()) => 0,
        // SAFETY: `out_err` upholds the function-level contract.
        Err(e) => unsafe { write_error(out_err, e) },
    }
}

// ===========================================================================
// snapshot (async, returns JSON string)
// ===========================================================================

/// Synchronously captures a resumable snapshot of the agent's current state,
/// encoded as a JSON string, without stopping the loop. Feed the result back to
/// a fresh agent's [`blazen_continual_agent_resume`]. Writes a caller-owned
/// NUL-terminated UTF-8 C string into `*out_json` (free with
/// [`crate::string::blazen_string_free`]) on success (return `0`) or a
/// `*mut BlazenError` into `out_err` on failure (return `-1`).
///
/// # Safety
///
/// `agent` must be null OR a live `BlazenContinualAgent`. `out_json` / `out_err`
/// are each null OR a writable single-pointer slot.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn blazen_continual_agent_snapshot_blocking(
    agent: *const BlazenContinualAgent,
    out_json: *mut *mut c_char,
    out_err: *mut *mut BlazenError,
) -> i32 {
    if agent.is_null() {
        // SAFETY: `out_err` upholds the function-level contract.
        return unsafe {
            write_internal_error(out_err, "blazen_continual_agent_snapshot: null agent")
        };
    }
    // SAFETY: caller has guaranteed `agent` is a live `BlazenContinualAgent`.
    let agent_arc = Arc::clone(&unsafe { &*agent }.0);
    match crate::runtime::runtime().block_on(async move { agent_arc.snapshot().await }) {
        Ok(json) => {
            if !out_json.is_null() {
                // SAFETY: `out_json` upholds the function-level contract.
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

/// Async variant of [`blazen_continual_agent_snapshot_blocking`]. Returns a
/// `*mut BlazenFuture` (or null on a null agent). Pop the JSON string with
/// [`crate::future::blazen_future_take_string`].
///
/// # Safety
///
/// `agent` must be null OR a live `BlazenContinualAgent`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn blazen_continual_agent_snapshot(
    agent: *const BlazenContinualAgent,
) -> *mut BlazenFuture {
    if agent.is_null() {
        return std::ptr::null_mut();
    }
    // SAFETY: caller has guaranteed `agent` is a live `BlazenContinualAgent`.
    let agent_arc = Arc::clone(&unsafe { &*agent }.0);
    BlazenFuture::spawn::<String, _>(async move { agent_arc.snapshot().await })
}

// ===========================================================================
// free + typed future-take
// ===========================================================================

/// Frees a [`BlazenContinualAgent`] handle. No-op on a null pointer. Dropping
/// the last reference does NOT implicitly shut down the event loop — call
/// [`blazen_continual_agent_shutdown`] first for a clean teardown.
///
/// # Safety
///
/// `agent` must be null OR a pointer previously produced by the cabi continual-
/// agent surface. Double-free is undefined behavior.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn blazen_continual_agent_free(agent: *mut BlazenContinualAgent) {
    if agent.is_null() {
        return;
    }
    // SAFETY: per the contract, `agent` came from `Box::into_raw`.
    drop(unsafe { Box::from_raw(agent) });
}

/// Pops a `Result<Arc<ContinualAgent>, _>` future, writing a caller-owned
/// `*mut BlazenContinualAgent` into `*out` on success. Returns `0` on success
/// or `-1` on failure (writes `*err`).
///
/// This is the typed taker for futures that yield a built/resumed agent
/// handle. Note that the `build` / `resume` futures here yield `()`, not the
/// agent (the agent is mutated in place and stays reachable through the
/// original `BlazenContinualAgent*`); use
/// [`crate::future::blazen_future_take_unit`] for those. This taker is provided
/// for symmetry with [`crate::bot::blazen_future_take_bot`] and any future
/// surface that hands back a fresh agent handle by value.
///
/// # Safety
///
/// `fut` is null OR a live future whose `Ok` type is `Arc<ContinualAgent>`.
/// `out` and `err` are each null OR a single-writer destination.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn blazen_future_take_continual_agent(
    fut: *mut BlazenFuture,
    out: *mut *mut BlazenContinualAgent,
    err: *mut *mut BlazenError,
) -> i32 {
    // SAFETY: caller upholds the future-pointer contract.
    match unsafe { BlazenFuture::take_typed::<Arc<InnerContinualAgent>>(fut) } {
        Ok(agent) => {
            if !out.is_null() {
                // SAFETY: out-param contract.
                unsafe {
                    *out = BlazenContinualAgent::from(agent).into_ptr();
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
